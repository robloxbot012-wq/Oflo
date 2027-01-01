//! Zero-Alloc Speculative & Chunked-Prefill MoE Expert-Union Coalescer (`U_eff(m)`).
//!
//! Coalesces `(token_idx, k_slot, weight)` routing assignments across both speculative
//! verification batches (`M = 1..=8`) and chunked prefill batches (`M = 16..=2048`) for
//! `256`-expert (`Qwen4`) and `384`-expert (`DeepSeek`) MoE layers:
//! - Reusable zero-heap-allocation scratch (`UnionBatchScratch`) performing linear-time
//!   radix counting sort + bitset prefix-sum (`O(M * k + E / 64)`) in canonical strictly
//!   ascending `expert_id` order (`< 5 us` for `M <= 8`, `< 40 us` for `M = 512`).
//! - Contiguous per-expert token-gather CSR tables (`gather_entries`, `expert_offsets`)
//!   guaranteeing every expert weight slab is read AT MOST ONCE per batch while preserving
//!   canonical ascending `expert_id` FP32 accumulation order.
//! - Separate sorted VRAM-hit vs DDR5/NVMe-miss partitions (`vram_hits`, `all_misses`,
//!   `ddr5_cpu_direct`, `ddr5_gpu_promote_dma`, `nvme_misses`) plus zero-alloc
//!   `(expert_id, batch_hit_count)` hit vectors and `AdmissionCandidate` weights feeding
//!   `MoeExpertCache`'s anti-thrash admission filter (`crf > 1.15 * victim || batch_hits >= 2`).

use crate::moe_cache::MoeExpertCache;
use crate::ram_pcie_split::OnlineSplitController;
use oflo_tensor::{should_admit_vram_promotion, CacheSlotId, ExpertKey, ExpertResidency};

/// Maximum speculative / decode batch tokens supported by the fixed-width `CoalescedExpertWork` mask/weights.
pub const MAX_UNION_BATCH_TOKENS: usize = 8;

/// Default maximum chunked prefill batch tokens pre-reserved by `UnionBatchScratch`.
pub const MAX_PREFILL_BATCH_TOKENS: usize = 2048;

/// Standard `Qwen4-35B-A3B` MoE expert count per layer.
pub const QWEN4_NUM_EXPERTS: usize = 256;

/// Standard `DeepSeek-V4.1` MoE expert count per layer.
pub const DEEPSEEK_NUM_EXPERTS: usize = 384;

/// Default top-K experts routed per token (`Qwen4` / `DeepSeek` = 8).
pub const DEFAULT_MAX_TOP_K: usize = 8;

const DEFAULT_NVME_MISS: ExpertResidency = ExpertResidency::NvmeDirectIo {
    file_id: 0,
    sector_offset_4k: 0,
    aligned_len: 0,
    exact_len: 0,
};

/// Single `(token_idx, k_slot, weight)` assignment inside a contiguous per-expert token-gather table.
///
/// 8 bytes total (8 entries per 64 B cache line). Within each expert's slice, entries are ordered
/// in monotonically ascending `(token_idx, k_slot)` order for sequential activation gathers.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertTokenAssignment {
    /// Batch-local token index (`0..batch_m`).
    pub token_idx: u16,
    /// Top-K routing slot index for this token (`0..e_act`).
    pub k_slot: u16,
    /// Normalized router weight for `(token_idx, expert_id)`.
    pub weight: f32,
}

impl ExpertTokenAssignment {
    pub const ZERO: Self = Self {
        token_idx: 0,
        k_slot: 0,
        weight: 0.0,
    };
}

/// Execution partition assigned to a coalesced MoE expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertPartition {
    /// Resident in `VramStatic`, `VramCached`, or `InFlightRamToVram` (single-launch GPU grouped MoE).
    VramHit,
    /// Tier-2 `PinnedRam` expert executed in-place on Zen 5 AVX-512 (Zero-PCIe-Bounce).
    Ddr5CpuDirect,
    /// Tier-2 `PinnedRam` expert routed over PCIe Gen5 H2D DMA for GPU compute / VRAM promotion.
    Ddr5GpuPromoteDma,
    /// Tier-3 `NvmeDirectIo`, `InFlightNvmeToRam`, or `RemoteRpc` cold miss requiring I/O fetch.
    NvmeMiss,
}

/// Coalesced metadata for one unique active MoE expert in canonical ascending `expert_id` order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoalescedExpertEntry {
    pub key: ExpertKey,
    /// Start index in `CoalescedBatchView::gather_entries`.
    pub gather_offset: u32,
    /// Contiguous entry count in `CoalescedBatchView::gather_entries`.
    pub gather_len: u32,
    /// Distinct tokens in this batch hitting this expert (`>= 1`).
    /// Feeds directly into `MoeExpertCache::record_routing_hits` and anti-thrash admission.
    pub batch_hit_count: u32,
    /// Exact token bitmask when `batch_m <= 64` (`bit t = 1` iff token `t` routes here);
    /// `0` when `batch_m > 64` (use `gather_entries[gather_offset..gather_offset + gather_len]`).
    pub token_mask: u64,
    /// Sum of router weights across all assignments hitting this expert in this batch.
    pub total_weight: f32,
    pub residency: ExpertResidency,
    pub partition: ExpertPartition,
}

/// Cold-miss admission candidate feeding `MoeExpertCache`'s anti-thrash VRAM promotion filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmissionCandidate {
    pub key: ExpertKey,
    /// Distinct tokens hitting this expert in the current batch (`>= 2` bypasses 1.15x CRF gate).
    pub batch_hit_count: u32,
    /// Sum of router weights across all tokens hitting this expert in this batch.
    pub total_weight: f32,
    /// Snapshot of the expert's current `crf_score` (`0.0` for Tier-3 NVMe misses).
    pub crf_score: f32,
    /// True iff `batch_hit_count >= 2` (fast-track admission eligible regardless of CRF ratio).
    pub fast_track_admit: bool,
    pub residency: ExpertResidency,
}

impl AdmissionCandidate {
    /// Evaluates `oflo_tensor::should_admit_vram_promotion` against a candidate victim's CRF score.
    #[inline]
    pub fn would_admit_over(&self, victim_crf: f32) -> bool {
        should_admit_vram_promotion(self.crf_score, victim_crf, self.batch_hit_count)
    }

    /// True when this candidate already resides in Tier-2 `PinnedRam` and can promote via H2D DMA.
    #[inline]
    pub const fn is_ram_resident(&self) -> bool {
        matches!(self.residency, ExpertResidency::PinnedRam { .. })
    }
}

/// Empirical `U_eff(m)` union reduction and VRAM hit-rate statistics for a coalesced layer batch.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UnionBatchStats {
    pub layer: u16,
    pub batch_m: usize,
    pub e_act: usize,
    pub total_assignments: usize,
    pub unique_experts: usize,
    pub vram_hit_experts: usize,
    pub miss_experts: usize,
    pub vram_hit_assignments: usize,
    pub miss_assignments: usize,
    /// Effective union multiplier `U_eff(m) = unique_experts / e_act` (`1.0` at `m=1`, sub-linear for `m>1`).
    pub u_eff_ratio: f32,
    /// Fraction of redundant expert weight loads eliminated (`1.0 - unique / total_assignments`).
    pub load_savings_fraction: f32,
    /// Fraction of unique active experts hitting VRAM (`vram_hit_experts / unique_experts`).
    pub vram_expert_hit_rate: f32,
    /// Fraction of token-expert assignments hitting VRAM (`vram_hit_assignments / total_assignments`).
    pub vram_assignment_hit_rate: f32,
    /// True when every routed expert in this batch hits VRAM (enables zero-host-wake GPU fast path).
    pub is_zero_miss: bool,
}

/// Lock-free O(1) per-layer VRAM cache directory view (`[E] -> slot_idx | miss_sentinel`)
/// for sub-microsecond residency lookup without `FxHashMap` hashing.
#[derive(Debug, Clone, Copy)]
pub struct VramDirectoryView<'a> {
    pub slot_table: &'a [u32],
    pub miss_sentinel: u32,
    pub device_id: u8,
    pub vram_base_dev_ptr: u64,
    pub vram_slot_stride_bytes: u64,
    pub default_miss_residency: ExpertResidency,
}

impl<'a> VramDirectoryView<'a> {
    /// Resolves `expert_id` in O(1) from the flat device directory mirror.
    #[inline]
    pub fn lookup(&self, expert_id: u16) -> ExpertResidency {
        if let Some(&slot_idx) = self.slot_table.get(expert_id as usize) {
            if slot_idx != self.miss_sentinel {
                return ExpertResidency::VramCached {
                    device_id: self.device_id,
                    slot: CacheSlotId::new(slot_idx, 0),
                    dev_ptr: self.vram_base_dev_ptr
                        + (slot_idx as u64) * self.vram_slot_stride_bytes,
                    crf_score: 0.0,
                    last_step: 0,
                    pin_count: 0,
                };
            }
        }
        self.default_miss_residency
    }
}

/// Zero-copy borrowed view over `UnionBatchScratch` containing contiguous per-expert token-gather
/// tables, sorted VRAM-hit vs DDR5/NVMe-miss partitions, and `moe_cache` admission weights.
///
/// Every expert slice preserves **strictly ascending canonical `expert_id` order** for
/// deterministic FP32 accumulation and guarantees every expert slab is scheduled ONCE per batch.
#[derive(Debug, Clone, Copy)]
pub struct CoalescedBatchView<'a> {
    pub stats: UnionBatchStats,
    /// Contiguous per-expert token-gather table grouped by canonical ascending `expert_id`.
    pub gather_entries: &'a [ExpertTokenAssignment],
    /// CSR offsets into `gather_entries` (`len == stats.unique_experts + 1`).
    pub expert_offsets: &'a [u32],
    /// All unique active experts in strictly ascending `expert_id` order.
    pub all_active: &'a [CoalescedExpertEntry],
    /// VRAM-resident hit partition (`VramStatic | VramCached | InFlightRamToVram`), ascending `expert_id`.
    pub vram_hits: &'a [CoalescedExpertEntry],
    /// Combined DDR5 + NVMe cold-miss partition (`all_active \ vram_hits`), ascending `expert_id`.
    pub all_misses: &'a [CoalescedExpertEntry],
    /// Tier-2 `PinnedRam` experts routed to Zero-PCIe-Bounce Zen 5 AVX-512, ascending `expert_id`.
    pub ddr5_cpu_direct: &'a [CoalescedExpertEntry],
    /// Tier-2 `PinnedRam` experts routed over PCIe Gen5 H2D DMA / GPU promotion, ascending `expert_id`.
    pub ddr5_gpu_promote_dma: &'a [CoalescedExpertEntry],
    /// Tier-3 `NvmeDirectIo | InFlightNvmeToRam | RemoteRpc` misses, ascending `expert_id`.
    pub nvme_misses: &'a [CoalescedExpertEntry],
    /// Contiguous `(expert_id, batch_hit_count)` pairs ready for `MoeExpertCache::record_routing_hits`.
    pub routing_hit_counts: &'a [(u16, u32)],
    /// Cold-miss admission candidates with `batch_hit_count` weights for `moe_cache` hysteresis filter.
    pub admission_candidates: &'a [AdmissionCandidate],
}

impl<'a> CoalescedBatchView<'a> {
    /// Returns the contiguous `(token_idx, k_slot, weight)` slice for a coalesced expert entry.
    #[inline]
    pub fn expert_tokens(&self, entry: &CoalescedExpertEntry) -> &'a [ExpertTokenAssignment] {
        let start = entry.gather_offset as usize;
        let end = start + entry.gather_len as usize;
        &self.gather_entries[start..end]
    }

    /// Returns the contiguous `(token_idx, k_slot, weight)` slice for active index `i` via CSR offsets.
    #[inline]
    pub fn active_expert_tokens(&self, active_idx: usize) -> &'a [ExpertTokenAssignment] {
        let start = self.expert_offsets[active_idx] as usize;
        let end = self.expert_offsets[active_idx + 1] as usize;
        &self.gather_entries[start..end]
    }

    /// True iff all routed experts hit VRAM (enables zero-host-wake GPU bypass).
    #[inline]
    pub const fn is_zero_miss(&self) -> bool {
        self.stats.is_zero_miss
    }

    /// Packs VRAM-hit experts for speculative batches (`M <= MAX_UNION_BATCH_TOKENS`) into
    /// `OfloMoeExpertDesc`-compatible contiguous host/device staging arrays with zero allocation.
    ///
    /// Returns the number of packed VRAM-hit experts (`<= self.vram_hits.len()`).
    pub fn pack_spec_vram_hit_descriptors(
        &self,
        hit_expert_ids: &mut [u32],
        hit_slot_ids: &mut [u32],
        hit_token_masks: &mut [u32],
        hit_weights: &mut [f32],
    ) -> usize {
        let cap = self
            .vram_hits
            .len()
            .min(hit_expert_ids.len())
            .min(hit_slot_ids.len())
            .min(hit_token_masks.len())
            .min(hit_weights.len() / MAX_UNION_BATCH_TOKENS);

        for (i, entry) in self.vram_hits.iter().take(cap).enumerate() {
            hit_expert_ids[i] = entry.key.expert_id as u32;
            hit_slot_ids[i] = match entry.residency {
                ExpertResidency::VramCached { slot, .. } => slot.index,
                ExpertResidency::InFlightRamToVram { target_slot, .. } => target_slot.index,
                ExpertResidency::VramStatic { .. } => entry.key.expert_id as u32,
                _ => u32::MAX,
            };
            hit_token_masks[i] = entry.token_mask as u32;
            let w_slice =
                &mut hit_weights[i * MAX_UNION_BATCH_TOKENS..(i + 1) * MAX_UNION_BATCH_TOKENS];
            w_slice.fill(0.0);
            for a in self.expert_tokens(entry) {
                let t = a.token_idx as usize;
                if t < MAX_UNION_BATCH_TOKENS {
                    w_slice[t] += a.weight;
                }
            }
        }
        cap
    }

    /// Materializes a legacy `UnionBatchPlan` (for speculative `M <= MAX_UNION_BATCH_TOKENS` callers).
    pub fn to_legacy_plan(&self) -> UnionBatchPlan {
        let to_work = |entry: &CoalescedExpertEntry| -> CoalescedExpertWork {
            let mut router_weights = [0.0f32; MAX_UNION_BATCH_TOKENS];
            for a in self.expert_tokens(entry) {
                let t = a.token_idx as usize;
                if t < MAX_UNION_BATCH_TOKENS {
                    router_weights[t] += a.weight;
                }
            }
            CoalescedExpertWork {
                key: entry.key,
                token_mask: entry.token_mask,
                router_weights,
                batch_hit_count: entry.batch_hit_count,
                residency: entry.residency,
            }
        };

        UnionBatchPlan {
            layer: self.stats.layer,
            batch_m: self.stats.batch_m.min(MAX_UNION_BATCH_TOKENS),
            e_act: self.stats.e_act,
            unique_experts: self.stats.unique_experts,
            u_eff_ratio: self.stats.u_eff_ratio,
            load_savings_fraction: self.stats.load_savings_fraction,
            gpu_hot: self.vram_hits.iter().map(to_work).collect(),
            gpu_promote_dma: self.ddr5_gpu_promote_dma.iter().map(to_work).collect(),
            cpu_direct_zero_bounce: self.ddr5_cpu_direct.iter().map(to_work).collect(),
            nvme_miss: self.nvme_misses.iter().map(to_work).collect(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ActiveBucket {
    expert_id: u16,
    gather_offset: u32,
    gather_len: u32,
}

/// Reusable zero-heap-allocation scratch buffer for linear-time MoE expert-union coalescing.
///
/// Uses a `u64` active-expert bitset (`TZCNT` + `BLSR`) paired with a 2-pass radix counting sort
/// (`O(M * k + E / 64)`), resetting dirty counters in-place during the prefix-sum scan so no
/// `O(E)` memset occurs between layers or decode steps.
#[derive(Debug)]
pub struct UnionBatchScratch {
    max_experts: usize,
    counts: Vec<u32>,
    active_bits: Vec<u64>,
    cursors: Vec<u32>,
    active_buckets: Vec<ActiveBucket>,
    gather_entries: Vec<ExpertTokenAssignment>,
    gather_len: usize,
    expert_offsets: Vec<u32>,
    all_active: Vec<CoalescedExpertEntry>,
    vram_hits: Vec<CoalescedExpertEntry>,
    all_misses: Vec<CoalescedExpertEntry>,
    ddr5_cpu_direct: Vec<CoalescedExpertEntry>,
    ddr5_gpu_promote_dma: Vec<CoalescedExpertEntry>,
    nvme_misses: Vec<CoalescedExpertEntry>,
    routing_hit_counts: Vec<(u16, u32)>,
    admission_candidates: Vec<AdmissionCandidate>,
    // Pre-allocated scratch for O(P) prefill `PinnedRam` CPU/DMA partitioning.
    pinned_refs: Vec<(u32, u32)>, // (index_in_all_active, index_in_all_misses)
    partition_order: Vec<(u32, u32)>, // (batch_hit_count, index_in_pinned_refs)
    cpu_select_bits: Vec<u64>,
}

impl UnionBatchScratch {
    /// Creates a pre-allocated reusable coalescer scratch supporting up to `max_experts` experts
    /// and `max_tokens * max_top_k` routing assignments with zero heap allocations on reuse.
    pub fn new(max_experts: usize, max_tokens: usize, max_top_k: usize) -> Self {
        let cap_experts = max_experts.max(64);
        let bit_words = cap_experts.div_ceil(64);
        let cap_assignments = max_tokens.saturating_mul(max_top_k).max(64);

        Self {
            max_experts: cap_experts,
            counts: vec![0u32; cap_experts],
            active_bits: vec![0u64; bit_words],
            cursors: vec![0u32; cap_experts],
            active_buckets: Vec::with_capacity(cap_experts),
            gather_entries: vec![ExpertTokenAssignment::ZERO; cap_assignments],
            gather_len: 0,
            expert_offsets: Vec::with_capacity(cap_experts + 1),
            all_active: Vec::with_capacity(cap_experts),
            vram_hits: Vec::with_capacity(cap_experts),
            all_misses: Vec::with_capacity(cap_experts),
            ddr5_cpu_direct: Vec::with_capacity(cap_experts),
            ddr5_gpu_promote_dma: Vec::with_capacity(cap_experts),
            nvme_misses: Vec::with_capacity(cap_experts),
            routing_hit_counts: Vec::with_capacity(cap_experts),
            admission_candidates: Vec::with_capacity(cap_experts),
            pinned_refs: Vec::with_capacity(cap_experts),
            partition_order: Vec::with_capacity(cap_experts),
            cpu_select_bits: vec![0u64; bit_words],
        }
    }

    /// Pre-sized scratch for `Qwen4-35B-A3B` (`256` experts, up to `2048` tokens, `top_k = 8`).
    pub fn for_qwen4() -> Self {
        Self::new(QWEN4_NUM_EXPERTS, MAX_PREFILL_BATCH_TOKENS, DEFAULT_MAX_TOP_K)
    }

    /// Pre-sized scratch for `DeepSeek-V4.1` (`384` experts, up to `2048` tokens, `top_k = 8`).
    pub fn for_deepseek() -> Self {
        Self::new(
            DEEPSEEK_NUM_EXPERTS,
            MAX_PREFILL_BATCH_TOKENS,
            DEFAULT_MAX_TOP_K,
        )
    }

    /// Pre-sized compact scratch for speculative verification batches (`M <= 8`).
    pub fn for_speculative(max_experts: usize) -> Self {
        Self::new(max_experts, MAX_UNION_BATCH_TOKENS, DEFAULT_MAX_TOP_K)
    }

    #[inline]
    pub fn max_experts(&self) -> usize {
        self.max_experts
    }

    #[inline]
    pub fn max_assignments(&self) -> usize {
        self.gather_entries.len()
    }

    /// Ensures internal buffers can accommodate at least `min_experts` and `min_tokens * min_top_k`
    /// assignments without reallocating during subsequent `coalesce_*` calls.
    pub fn reserve(&mut self, min_experts: usize, min_tokens: usize, min_top_k: usize) {
        if min_experts > self.max_experts {
            self.grow_experts(min_experts);
        }
        let min_assign = min_tokens.saturating_mul(min_top_k);
        if min_assign > self.gather_entries.len() {
            self.grow_assignments(min_assign);
        }
    }

    #[cold]
    fn grow_experts(&mut self, min_experts: usize) {
        let new_cap = min_experts.max(self.max_experts * 2).next_multiple_of(64);
        let new_words = new_cap.div_ceil(64);
        self.max_experts = new_cap;
        self.counts.resize(new_cap, 0);
        self.active_bits.resize(new_words, 0);
        self.cursors.resize(new_cap, 0);
        self.cpu_select_bits.resize(new_words, 0);

        fn reserve_cap<T>(v: &mut Vec<T>, target: usize) {
            if v.capacity() < target {
                v.reserve(target - v.len());
            }
        }
        reserve_cap(&mut self.active_buckets, new_cap);
        reserve_cap(&mut self.expert_offsets, new_cap + 1);
        reserve_cap(&mut self.all_active, new_cap);
        reserve_cap(&mut self.vram_hits, new_cap);
        reserve_cap(&mut self.all_misses, new_cap);
        reserve_cap(&mut self.ddr5_cpu_direct, new_cap);
        reserve_cap(&mut self.ddr5_gpu_promote_dma, new_cap);
        reserve_cap(&mut self.nvme_misses, new_cap);
        reserve_cap(&mut self.routing_hit_counts, new_cap);
        reserve_cap(&mut self.admission_candidates, new_cap);
        reserve_cap(&mut self.pinned_refs, new_cap);
        reserve_cap(&mut self.partition_order, new_cap);
    }

    #[cold]
    fn grow_assignments(&mut self, min_assignments: usize) {
        let new_cap = min_assignments.max(self.gather_entries.len() * 2);
        self.gather_entries
            .resize(new_cap, ExpertTokenAssignment::ZERO);
    }

    /// Coalesces a flat row-major `[batch_m, e_act]` batch (`expert_ids`, `router_weights`)
    /// using `MoeExpertCache` residency metadata and `OnlineSplitController` cold partitioning.
    #[allow(clippy::too_many_arguments)]
    pub fn coalesce_flat<'a>(
        &'a mut self,
        layer: u16,
        batch_m: usize,
        e_act: usize,
        expert_ids: &[u16],
        router_weights: &[f32],
        cache: &MoeExpertCache,
        split_ctrl: &OnlineSplitController,
    ) -> CoalescedBatchView<'a> {
        self.coalesce_flat_with_residency(
            layer,
            batch_m,
            e_act,
            expert_ids,
            router_weights,
            split_ctrl,
            |eid| {
                cache
                    .residency(ExpertKey::new(layer, eid))
                    .unwrap_or(DEFAULT_NVME_MISS)
            },
        )
    }

    /// Coalesces a flat row-major `[batch_m, e_act]` batch using a lock-free O(1)
    /// `VramDirectoryView` (`[E] -> slot_idx | miss_sentinel`) for minimal lookup latency.
    #[allow(clippy::too_many_arguments)]
    pub fn coalesce_flat_with_directory<'a>(
        &'a mut self,
        layer: u16,
        batch_m: usize,
        e_act: usize,
        expert_ids: &[u16],
        router_weights: &[f32],
        directory: &VramDirectoryView<'_>,
        split_ctrl: &OnlineSplitController,
    ) -> CoalescedBatchView<'a> {
        self.coalesce_flat_with_residency(
            layer,
            batch_m,
            e_act,
            expert_ids,
            router_weights,
            split_ctrl,
            |eid| directory.lookup(eid),
        )
    }

    /// Coalesces a flat row-major `[batch_m, e_act]` batch with a custom O(1) residency resolver.
    ///
    /// Performs zero heap allocations once `max_experts` and `batch_m * e_act` fit in scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn coalesce_flat_with_residency<'a, F>(
        &'a mut self,
        layer: u16,
        batch_m: usize,
        e_act: usize,
        expert_ids: &[u16],
        router_weights: &[f32],
        split_ctrl: &OnlineSplitController,
        lookup_residency: F,
    ) -> CoalescedBatchView<'a>
    where
        F: FnMut(u16) -> ExpertResidency,
    {
        if batch_m == 0 || e_act == 0 {
            return self.emit_empty(layer, batch_m, e_act);
        }
        let max_tokens_avail = expert_ids.len().min(router_weights.len()) / e_act;
        let actual_m = batch_m.min(max_tokens_avail);
        if actual_m == 0 {
            return self.emit_empty(layer, 0, e_act);
        }
        assert!(
            actual_m <= (u16::MAX as usize) + 1 && e_act <= (u16::MAX as usize) + 1,
            "union_batch supports up to 65536 tokens and 65536 top-k slots"
        );

        let total_assignments = actual_m * e_act;
        let eids = &expert_ids[..total_assignments];
        let weights = &router_weights[..total_assignments];

        if total_assignments > self.gather_entries.len() {
            self.grow_assignments(total_assignments);
        }

        // Pass 1: Linear-time radix histogram + active-expert bitset mark (`O(M * k)`).
        let mut idx = 0usize;
        while idx < eids.len() {
            let counts = self.counts.as_mut_slice();
            let active_bits = self.active_bits.as_mut_slice();
            let limit = counts.len();
            assert!(active_bits.len() >= limit.div_ceil(64));
            let mut overflow_eid = None;
            while idx < eids.len() {
                let eid = eids[idx] as usize;
                if eid >= limit {
                    overflow_eid = Some(eid);
                    break;
                }
                counts[eid] += 1;
                active_bits[eid >> 6] |= 1u64 << (eid & 63);
                idx += 1;
            }
            if let Some(eid) = overflow_eid {
                self.grow_experts(eid + 1);
            }
        }

        // Pass 2: Canonical ascending bitset prefix-sum (`O(E / 64 + U)`), resetting dirty state in-place.
        self.run_bitset_prefix_sum();

        // Pass 3: Linear-time scatter of `(token_idx, k_slot, weight)` into contiguous gather table.
        self.gather_len = total_assignments;
        {
            let cursors = self.cursors.as_mut_slice();
            let gather_out = &mut self.gather_entries[..total_assignments];
            for (token_idx, (eid_row, w_row)) in eids
                .chunks_exact(e_act)
                .zip(weights.chunks_exact(e_act))
                .enumerate()
            {
                let tok_u16 = token_idx as u16;
                for (k_slot, (&eid_u16, &weight)) in eid_row.iter().zip(w_row.iter()).enumerate() {
                    let c = &mut cursors[eid_u16 as usize];
                    let pos = *c as usize;
                    *c = (pos + 1) as u32;
                    gather_out[pos] = ExpertTokenAssignment {
                        token_idx: tok_u16,
                        k_slot: k_slot as u16,
                        weight,
                    };
                }
            }
        }

        // Pass 4: Partition into canonical ascending VRAM-hit / DDR5-CPU / DDR5-DMA / NVMe-miss views.
        self.finalize_partitions(
            layer,
            actual_m,
            e_act,
            total_assignments,
            split_ctrl,
            lookup_residency,
        )
    }

    /// Coalesces a slice-of-slices batch (`routes_per_token[t] = &[(expert_id, weight)]`)
    /// using `MoeExpertCache` residency metadata and `OnlineSplitController`.
    pub fn coalesce_routes<'a>(
        &'a mut self,
        layer: u16,
        routes_per_token: &[&[(u16, f32)]],
        cache: &MoeExpertCache,
        split_ctrl: &OnlineSplitController,
    ) -> CoalescedBatchView<'a> {
        self.coalesce_routes_with_residency(layer, routes_per_token, split_ctrl, |eid| {
            cache
                .residency(ExpertKey::new(layer, eid))
                .unwrap_or(DEFAULT_NVME_MISS)
        })
    }

    /// Coalesces a slice-of-slices batch (`routes_per_token[t] = &[(expert_id, weight)]`)
    /// with a custom residency lookup closure and zero heap allocations on steady-state reuse.
    pub fn coalesce_routes_with_residency<'a, F>(
        &'a mut self,
        layer: u16,
        routes_per_token: &[&[(u16, f32)]],
        split_ctrl: &OnlineSplitController,
        lookup_residency: F,
    ) -> CoalescedBatchView<'a>
    where
        F: FnMut(u16) -> ExpertResidency,
    {
        let batch_m = routes_per_token.len();
        let e_act = routes_per_token.first().map(|r| r.len()).unwrap_or(0);
        if batch_m == 0 {
            return self.emit_empty(layer, 0, 0);
        }
        assert!(
            batch_m <= (u16::MAX as usize) + 1,
            "union_batch supports up to 65536 tokens"
        );

        let mut total_assignments = 0usize;
        for token_routes in routes_per_token {
            total_assignments += token_routes.len();
        }
        if total_assignments == 0 {
            return self.emit_empty(layer, batch_m, e_act);
        }
        if total_assignments > self.gather_entries.len() {
            self.grow_assignments(total_assignments);
        }

        // Pass 1: Linear-time radix histogram + active-expert bitset mark.
        for token_routes in routes_per_token {
            let mut idx = 0usize;
            while idx < token_routes.len() {
                let counts = self.counts.as_mut_slice();
                let active_bits = self.active_bits.as_mut_slice();
                let limit = counts.len();
                assert!(active_bits.len() >= limit.div_ceil(64));
                let mut overflow_eid = None;
                while idx < token_routes.len() {
                    let eid = token_routes[idx].0 as usize;
                    if eid >= limit {
                        overflow_eid = Some(eid);
                        break;
                    }
                    counts[eid] += 1;
                    active_bits[eid >> 6] |= 1u64 << (eid & 63);
                    idx += 1;
                }
                if let Some(eid) = overflow_eid {
                    self.grow_experts(eid + 1);
                }
            }
        }

        // Pass 2: Canonical ascending bitset prefix-sum.
        self.run_bitset_prefix_sum();

        // Pass 3: Scatter `(token_idx, k_slot, weight)` into contiguous gather table.
        self.gather_len = total_assignments;
        {
            let cursors = self.cursors.as_mut_slice();
            let gather_out = &mut self.gather_entries[..total_assignments];
            for (token_idx, token_routes) in routes_per_token.iter().enumerate() {
                let tok_u16 = token_idx as u16;
                assert!(
                    token_routes.len() <= (u16::MAX as usize) + 1,
                    "union_batch supports up to 65536 top-k slots per token"
                );
                for (k_slot, &(eid_u16, weight)) in token_routes.iter().enumerate() {
                    let c = &mut cursors[eid_u16 as usize];
                    let pos = *c as usize;
                    *c = (pos + 1) as u32;
                    gather_out[pos] = ExpertTokenAssignment {
                        token_idx: tok_u16,
                        k_slot: k_slot as u16,
                        weight,
                    };
                }
            }
        }

        // Pass 4: Partition & emit views.
        self.finalize_partitions(
            layer,
            batch_m,
            e_act,
            total_assignments,
            split_ctrl,
            lookup_residency,
        )
    }

    #[inline]
    fn run_bitset_prefix_sum(&mut self) {
        self.active_buckets.clear();
        self.expert_offsets.clear();

        let counts = self.counts.as_mut_slice();
        let active_bits = self.active_bits.as_mut_slice();
        let cursors = self.cursors.as_mut_slice();
        let mut running_offset = 0u32;

        for (word_idx, word_ref) in active_bits.iter_mut().enumerate() {
            let mut word = *word_ref;
            if word == 0 {
                continue;
            }
            // Clear bitset word in-place so the next batch needs zero separate memset.
            *word_ref = 0;
            let base = word_idx << 6;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let eid = base + bit;
                let cnt = counts[eid];
                counts[eid] = 0;
                cursors[eid] = running_offset;
                self.expert_offsets.push(running_offset);
                self.active_buckets.push(ActiveBucket {
                    expert_id: eid as u16,
                    gather_offset: running_offset,
                    gather_len: cnt,
                });
                running_offset += cnt;
            }
        }
        self.expert_offsets.push(running_offset);
    }

    fn finalize_partitions<'a, F>(
        &'a mut self,
        layer: u16,
        batch_m: usize,
        e_act: usize,
        total_assignments: usize,
        split_ctrl: &OnlineSplitController,
        mut lookup_residency: F,
    ) -> CoalescedBatchView<'a>
    where
        F: FnMut(u16) -> ExpertResidency,
    {
        self.all_active.clear();
        self.vram_hits.clear();
        self.all_misses.clear();
        self.ddr5_cpu_direct.clear();
        self.ddr5_gpu_promote_dma.clear();
        self.nvme_misses.clear();
        self.routing_hit_counts.clear();
        self.admission_candidates.clear();
        self.pinned_refs.clear();

        let compute_mask = batch_m <= 64;
        let gather_slice = &self.gather_entries[..self.gather_len];
        let mut vram_hit_assignments = 0usize;
        let mut miss_assignments = 0usize;

        for bucket in &self.active_buckets {
            let eid = bucket.expert_id;
            let start = bucket.gather_offset as usize;
            let end = start + bucket.gather_len as usize;
            let entries = &gather_slice[start..end];

            let (batch_hit_count, token_mask, total_weight) = if compute_mask {
                let mut mask = 0u64;
                let mut w_sum = 0.0f32;
                for a in entries {
                    mask |= 1u64 << (a.token_idx as u32);
                    w_sum += a.weight;
                }
                (mask.count_ones(), mask, w_sum)
            } else {
                let mut w_sum = 0.0f32;
                let mut last_tok = u32::MAX;
                let mut distinct = 0u32;
                for a in entries {
                    w_sum += a.weight;
                    let t = a.token_idx as u32;
                    distinct += u32::from(t != last_tok);
                    last_tok = t;
                }
                (distinct, 0u64, w_sum)
            };

            let key = ExpertKey::new(layer, eid);
            let residency = lookup_residency(eid);
            self.routing_hit_counts.push((eid, batch_hit_count));

            let initial_partition = match residency {
                ExpertResidency::VramStatic { .. }
                | ExpertResidency::VramCached { .. }
                | ExpertResidency::InFlightRamToVram { .. } => ExpertPartition::VramHit,
                ExpertResidency::PinnedRam { .. } => ExpertPartition::Ddr5GpuPromoteDma,
                ExpertResidency::NvmeDirectIo { .. }
                | ExpertResidency::InFlightNvmeToRam { .. }
                | ExpertResidency::RemoteRpc { .. } => ExpertPartition::NvmeMiss,
            };

            let entry = CoalescedExpertEntry {
                key,
                gather_offset: bucket.gather_offset,
                gather_len: bucket.gather_len,
                batch_hit_count,
                token_mask,
                total_weight,
                residency,
                partition: initial_partition,
            };

            let active_idx = self.all_active.len() as u32;
            self.all_active.push(entry);

            match residency {
                ExpertResidency::VramStatic { .. }
                | ExpertResidency::VramCached { .. }
                | ExpertResidency::InFlightRamToVram { .. } => {
                    vram_hit_assignments += bucket.gather_len as usize;
                    self.vram_hits.push(entry);
                }
                ExpertResidency::PinnedRam { crf_score, .. } => {
                    miss_assignments += bucket.gather_len as usize;
                    let miss_idx = self.all_misses.len() as u32;
                    self.all_misses.push(entry);
                    self.pinned_refs.push((active_idx, miss_idx));
                    self.admission_candidates.push(AdmissionCandidate {
                        key,
                        batch_hit_count,
                        total_weight,
                        crf_score,
                        fast_track_admit: batch_hit_count >= 2,
                        residency,
                    });
                }
                ExpertResidency::NvmeDirectIo { .. }
                | ExpertResidency::InFlightNvmeToRam { .. }
                | ExpertResidency::RemoteRpc { .. } => {
                    miss_assignments += bucket.gather_len as usize;
                    self.all_misses.push(entry);
                    self.nvme_misses.push(entry);
                    self.admission_candidates.push(AdmissionCandidate {
                        key,
                        batch_hit_count,
                        total_weight,
                        crf_score: 0.0,
                        fast_track_admit: batch_hit_count >= 2,
                        residency,
                    });
                }
            }
        }

        // Partition Tier-2 `PinnedRam` experts between Zero-PCIe-Bounce Zen 5 AVX-512 (`ddr5_cpu_direct`)
        // and PCIe Gen5 H2D DMA (`ddr5_gpu_promote_dma`) while keeping BOTH strictly ascending by `expert_id`.
        let num_pinned = self.pinned_refs.len();
        if num_pinned > 0 {
            let (cpu_quota, _pcie_quota) = split_ctrl.partition_cold_count(num_pinned);
            if cpu_quota == 0 {
                for &(active_idx, miss_idx) in &self.pinned_refs {
                    let a_i = active_idx as usize;
                    let m_i = miss_idx as usize;
                    self.all_active[a_i].partition = ExpertPartition::Ddr5GpuPromoteDma;
                    self.all_misses[m_i].partition = ExpertPartition::Ddr5GpuPromoteDma;
                    self.ddr5_gpu_promote_dma.push(self.all_active[a_i]);
                }
            } else if batch_m <= MAX_UNION_BATCH_TOKENS {
                // Speculative decode (`M = 1..=8`): route single-hit cold experts to Zero-PCIe-Bounce
                // CPU up to `cpu_quota`, while multi-hit (`batch_hit_count >= 2`) experts prefer GPU DMA
                // to amortize PCIe transfer across multiple tokens and trigger VRAM promotion.
                let mut remaining_cpu = cpu_quota;
                for &(active_idx, miss_idx) in &self.pinned_refs {
                    let a_i = active_idx as usize;
                    let m_i = miss_idx as usize;
                    let part = if self.all_active[a_i].batch_hit_count == 1 && remaining_cpu > 0 {
                        remaining_cpu -= 1;
                        ExpertPartition::Ddr5CpuDirect
                    } else {
                        ExpertPartition::Ddr5GpuPromoteDma
                    };
                    self.all_active[a_i].partition = part;
                    self.all_misses[m_i].partition = part;
                    match part {
                        ExpertPartition::Ddr5CpuDirect => {
                            self.ddr5_cpu_direct.push(self.all_active[a_i]);
                        }
                        _ => {
                            self.ddr5_gpu_promote_dma.push(self.all_active[a_i]);
                        }
                    }
                }
            } else if cpu_quota >= num_pinned {
                for &(active_idx, miss_idx) in &self.pinned_refs {
                    let a_i = active_idx as usize;
                    let m_i = miss_idx as usize;
                    self.all_active[a_i].partition = ExpertPartition::Ddr5CpuDirect;
                    self.all_misses[m_i].partition = ExpertPartition::Ddr5CpuDirect;
                    self.ddr5_cpu_direct.push(self.all_active[a_i]);
                }
            } else {
                // Chunked prefill (`M > 8`, e.g. `16..=2048`): assign the `cpu_quota` lowest-hit-count
                // cold experts to L2-resident Zen 5 AVX-512 and the highest-hit-count cold experts to
                // GPU PCIe DMA (maximizing Tensor Core reuse + VRAM admission value), then emit both
                // partitions in strictly ascending canonical `expert_id` order via O(P) bitmask sweep.
                self.partition_order.clear();
                for (p_idx, &(active_idx, _)) in self.pinned_refs.iter().enumerate() {
                    let hits = self.all_active[active_idx as usize].batch_hit_count;
                    self.partition_order.push((hits, p_idx as u32));
                }
                self.partition_order.select_nth_unstable(cpu_quota);

                let words_needed = num_pinned.div_ceil(64);
                let sel_bits = &mut self.cpu_select_bits[..words_needed];
                sel_bits.fill(0);
                for &(_, p_idx) in &self.partition_order[..cpu_quota] {
                    let idx = p_idx as usize;
                    sel_bits[idx >> 6] |= 1u64 << (idx & 63);
                }

                for (p_idx, &(active_idx, miss_idx)) in self.pinned_refs.iter().enumerate() {
                    let a_i = active_idx as usize;
                    let m_i = miss_idx as usize;
                    let is_cpu = (sel_bits[p_idx >> 6] & (1u64 << (p_idx & 63))) != 0;
                    let part = if is_cpu {
                        ExpertPartition::Ddr5CpuDirect
                    } else {
                        ExpertPartition::Ddr5GpuPromoteDma
                    };
                    self.all_active[a_i].partition = part;
                    self.all_misses[m_i].partition = part;
                    if is_cpu {
                        self.ddr5_cpu_direct.push(self.all_active[a_i]);
                    } else {
                        self.ddr5_gpu_promote_dma.push(self.all_active[a_i]);
                    }
                }
            }
        }

        let unique_experts = self.all_active.len();
        let vram_hit_experts = self.vram_hits.len();
        let miss_experts = self.all_misses.len();
        let u_eff_ratio = if e_act > 0 {
            (unique_experts as f32) / (e_act as f32)
        } else {
            0.0
        };
        let load_savings_fraction = if total_assignments > 0 {
            1.0 - (unique_experts as f32) / (total_assignments as f32)
        } else {
            0.0
        };
        let vram_expert_hit_rate = if unique_experts > 0 {
            (vram_hit_experts as f32) / (unique_experts as f32)
        } else {
            1.0
        };
        let vram_assignment_hit_rate = if total_assignments > 0 {
            (vram_hit_assignments as f32) / (total_assignments as f32)
        } else {
            1.0
        };

        CoalescedBatchView {
            stats: UnionBatchStats {
                layer,
                batch_m,
                e_act,
                total_assignments,
                unique_experts,
                vram_hit_experts,
                miss_experts,
                vram_hit_assignments,
                miss_assignments,
                u_eff_ratio,
                load_savings_fraction,
                vram_expert_hit_rate,
                vram_assignment_hit_rate,
                is_zero_miss: miss_experts == 0,
            },
            gather_entries: &self.gather_entries[..self.gather_len],
            expert_offsets: &self.expert_offsets,
            all_active: &self.all_active,
            vram_hits: &self.vram_hits,
            all_misses: &self.all_misses,
            ddr5_cpu_direct: &self.ddr5_cpu_direct,
            ddr5_gpu_promote_dma: &self.ddr5_gpu_promote_dma,
            nvme_misses: &self.nvme_misses,
            routing_hit_counts: &self.routing_hit_counts,
            admission_candidates: &self.admission_candidates,
        }
    }

    fn emit_empty(&mut self, layer: u16, batch_m: usize, e_act: usize) -> CoalescedBatchView<'_> {
        self.gather_len = 0;
        self.expert_offsets.clear();
        self.expert_offsets.push(0);
        self.all_active.clear();
        self.vram_hits.clear();
        self.all_misses.clear();
        self.ddr5_cpu_direct.clear();
        self.ddr5_gpu_promote_dma.clear();
        self.nvme_misses.clear();
        self.routing_hit_counts.clear();
        self.admission_candidates.clear();

        CoalescedBatchView {
            stats: UnionBatchStats {
                layer,
                batch_m,
                e_act,
                total_assignments: 0,
                unique_experts: 0,
                vram_hit_experts: 0,
                miss_experts: 0,
                vram_hit_assignments: 0,
                miss_assignments: 0,
                u_eff_ratio: 0.0,
                load_savings_fraction: 0.0,
                vram_expert_hit_rate: 1.0,
                vram_assignment_hit_rate: 1.0,
                is_zero_miss: true,
            },
            gather_entries: &[],
            expert_offsets: &self.expert_offsets,
            all_active: &[],
            vram_hits: &[],
            all_misses: &[],
            ddr5_cpu_direct: &[],
            ddr5_gpu_promote_dma: &[],
            nvme_misses: &[],
            routing_hit_counts: &[],
            admission_candidates: &[],
        }
    }
}

/// Coalesced work descriptor for one unique MoE expert across a speculative batch of `m` tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct CoalescedExpertWork {
    pub key: ExpertKey,
    /// Bitmask of active tokens (`bit t = 1` iff token `t` routes to this expert).
    pub token_mask: u64,
    /// Per-token router weights indexed by `token_idx` (`0.0` if token not in `token_mask`).
    pub router_weights: [f32; MAX_UNION_BATCH_TOKENS],
    /// Number of tokens in this batch hitting this expert (`token_mask.count_ones()`).
    pub batch_hit_count: u32,
    pub residency: ExpertResidency,
}

/// Partitioned hybrid MoE execution plan for one layer across `m` tokens.
/// All buckets preserve strictly ascending `expert_id` order for deterministic FP32 accumulation.
#[derive(Debug, Clone)]
pub struct UnionBatchPlan {
    pub layer: u16,
    pub batch_m: usize,
    pub e_act: usize,
    pub unique_experts: usize,
    /// Effective union multiplier `U_eff(m) = unique_experts / e_act` (1.0 at `m=1`, sub-linear for `m>1`).
    pub u_eff_ratio: f32,
    /// Fraction of redundant expert weight loads eliminated (`1.0 - unique / (m * e_act)`).
    pub load_savings_fraction: f32,
    /// Experts already resident in `VramStatic` / `VramCached` (single-launch GPU grouped MoE).
    pub gpu_hot: Vec<CoalescedExpertWork>,
    /// Tier-2 `PinnedRam` experts routed over PCIe H2D DMA for GPU compute / promotion.
    pub gpu_promote_dma: Vec<CoalescedExpertWork>,
    /// Tier-2 `PinnedRam` experts executed in-place on Zen 5 AVX-512 (Zero-PCIe-Bounce!).
    pub cpu_direct_zero_bounce: Vec<CoalescedExpertWork>,
    /// Cold Tier-3 `NvmeDirectIo` / `InFlightNvmeToRam` misses requiring NVMe DirectIO fetch.
    pub nvme_miss: Vec<CoalescedExpertWork>,
}

/// Coalesces routing decisions for `batch_m` tokens (`routes_per_token[t]` = `&[(expert_id, weight)]`)
/// and splits experts cleanly across GPU-hot, GPU-DMA, Zero-PCIe-Bounce CPU, and NVMe-miss buckets.
///
/// Uses a stack-allocated linear sort (zero `BTreeMap` heap nodes) for standard speculative batches
/// (`<= 128` total token-expert assignments), preserving strictly ascending canonical `expert_id` order.
pub fn build_union_batch_plan(
    layer: u16,
    routes_per_token: &[&[(u16, f32)]],
    cache: &MoeExpertCache,
    split_ctrl: &OnlineSplitController,
) -> UnionBatchPlan {
    let batch_m = routes_per_token.len().min(MAX_UNION_BATCH_TOKENS);
    let e_act = routes_per_token.first().map(|r| r.len()).unwrap_or(0);

    // Collect `(expert_id, token_idx, weight)` onto the stack (covers up to `8 * 16 = 128` tuples
    // with zero intermediate heap allocation; spills cleanly to a Vec only for unusually large `k`).
    const STACK_CAP: usize = 128;
    let total_tuples: usize = routes_per_token.iter().take(batch_m).map(|r| r.len()).sum();

    let mut stack_buf = [(0u16, 0u8, 0.0f32); STACK_CAP];
    let mut spill_buf: Vec<(u16, u8, f32)>;
    let items: &mut [(u16, u8, f32)] = if total_tuples <= STACK_CAP {
        let mut n = 0usize;
        for (t, token_routes) in routes_per_token.iter().take(batch_m).enumerate() {
            let t_u8 = t as u8;
            for &(expert_id, weight) in *token_routes {
                stack_buf[n] = (expert_id, t_u8, weight);
                n += 1;
            }
        }
        &mut stack_buf[..n]
    } else {
        spill_buf = Vec::with_capacity(total_tuples);
        for (t, token_routes) in routes_per_token.iter().take(batch_m).enumerate() {
            let t_u8 = t as u8;
            for &(expert_id, weight) in *token_routes {
                spill_buf.push((expert_id, t_u8, weight));
            }
        }
        &mut spill_buf[..]
    };

    // Sort by `(expert_id, token_idx)` to guarantee strictly ascending canonical `expert_id`
    // and deterministic FP32 weight summation within each expert.
    items.sort_unstable_by_key(|&(eid, t, _)| ((eid as u32) << 8) | (t as u32));

    let mut gpu_hot = Vec::new();
    let mut pinned_ram = Vec::new();
    let mut nvme_miss = Vec::new();
    let mut unique_experts = 0usize;

    let mut i = 0usize;
    while i < items.len() {
        let expert_id = items[i].0;
        let mut token_mask = 0u64;
        let mut router_weights = [0.0f32; MAX_UNION_BATCH_TOKENS];
        while i < items.len() && items[i].0 == expert_id {
            let t = items[i].1 as usize;
            token_mask |= 1u64 << t;
            router_weights[t] += items[i].2;
            i += 1;
        }
        unique_experts += 1;

        let key = ExpertKey::new(layer, expert_id);
        let residency = cache.residency(key).unwrap_or(DEFAULT_NVME_MISS);
        let work = CoalescedExpertWork {
            key,
            token_mask,
            router_weights,
            batch_hit_count: token_mask.count_ones(),
            residency,
        };
        match residency {
            ExpertResidency::VramStatic { .. }
            | ExpertResidency::VramCached { .. }
            | ExpertResidency::InFlightRamToVram { .. } => gpu_hot.push(work),
            ExpertResidency::PinnedRam { .. } => pinned_ram.push(work),
            ExpertResidency::NvmeDirectIo { .. }
            | ExpertResidency::InFlightNvmeToRam { .. }
            | ExpertResidency::RemoteRpc { .. } => nvme_miss.push(work),
        }
    }

    let u_eff_ratio = if e_act > 0 {
        (unique_experts as f32) / (e_act as f32)
    } else {
        0.0
    };
    let naive_loads = batch_m * e_act;
    let load_savings_fraction = if naive_loads > 0 {
        1.0 - (unique_experts as f32) / (naive_loads as f32)
    } else {
        0.0
    };

    // Partition Tier-2 PinnedRam experts between Zero-PCIe-Bounce Zen 5 AVX-512 and PCIe H2D DMA:
    // High batch-hit experts (`batch_hit_count >= 2`) prefer GPU promotion/DMA (amortized across
    // multiple tokens), while single-hit cold experts fill the CPU `c*` DDR5 quota!
    let (cpu_quota, _pcie_quota) = split_ctrl.partition_cold_count(pinned_ram.len());
    let mut cpu_direct_zero_bounce = Vec::with_capacity(cpu_quota);
    let mut gpu_promote_dma = Vec::with_capacity(pinned_ram.len().saturating_sub(cpu_quota));

    let mut remaining_cpu = cpu_quota;
    for w in pinned_ram {
        if w.batch_hit_count == 1 && remaining_cpu > 0 {
            remaining_cpu -= 1;
            cpu_direct_zero_bounce.push(w);
        } else {
            gpu_promote_dma.push(w);
        }
    }
    // If CPU still has spare quota and all experts were multi-hit, rebalance from the tail
    // only when `batch_m == 1` (at `m > 1` GPU Tensor Cores crush CPU on multi-hit reuse).
    if batch_m <= 1 && remaining_cpu > 0 {
        while remaining_cpu > 0 && !gpu_promote_dma.is_empty() {
            if let Some(item) = gpu_promote_dma.pop() {
                cpu_direct_zero_bounce.push(item);
                remaining_cpu -= 1;
            }
        }
        cpu_direct_zero_bounce.sort_by_key(|w| w.key);
    }

    UnionBatchPlan {
        layer,
        batch_m,
        e_act,
        unique_experts,
        u_eff_ratio,
        load_savings_fraction,
        gpu_hot,
        gpu_promote_dma,
        cpu_direct_zero_bounce,
        nvme_miss,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe_cache::MoeCacheConfig;
    use std::collections::BTreeMap;
    use std::hint::black_box;
    use std::time::Instant;

    fn make_test_cache(num_experts: u16, vram_hot_count: u16, nvme_tail: u16) -> MoeExpertCache {
        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 2,
            num_experts_per_layer: num_experts,
            total_vram_slots: vram_hot_count as u32 + 4,
            vram_base_dev_ptr: 0x2000_0000,
            vram_slot_stride_bytes: 65536,
            crf_half_life_steps: 32.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 100,
        });
        let nvme_start = num_experts.saturating_sub(nvme_tail);
        for e in 0..num_experts {
            let key = ExpertKey::new(0, e);
            if e < vram_hot_count {
                cache.register_vram_static_expert(key, 0x1000_0000 + (e as u64) * 4096, 4096);
            } else if e < nvme_start {
                cache.register_pinned_ram_expert(
                    key,
                    0,
                    (e as u64) * 4096,
                    4096,
                    1.0 + (e as f32) * 0.01,
                );
            } else {
                cache.register_nvme_expert(key, 0, (e as u64) * 4096, 4096, 4096);
            }
        }
        cache
    }

    /// Deterministic xorshift64 Zipf-like generator producing `batch_m * top_k` unsorted routes
    /// with distinct `expert_id`s per token across `0..num_experts`.
    fn generate_zipf_batch(
        num_experts: u16,
        batch_m: usize,
        top_k: usize,
        seed: u64,
    ) -> (Vec<u16>, Vec<f32>) {
        let mut state = seed.max(1);
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let mut eids = Vec::with_capacity(batch_m * top_k);
        let mut weights = Vec::with_capacity(batch_m * top_k);
        let mut used = vec![0u32; num_experts as usize];

        for t in 0..batch_m {
            let stamp = (t + 1) as u32;
            let mut row_sum = 0.0f32;
            let start = weights.len();
            for _ in 0..top_k {
                // Realistic Zipf MoE skew: ~80% concentrate in top 24 hot experts, ~20% tail across all E.
                let mut eid = loop {
                    let r = next_u64();
                    let candidate = if (r & 0xFF) < 205 {
                        let hot_span = 24usize.min(num_experts as usize).max(top_k + 1);
                        let u = ((r >> 8) as f64) / ((1u64 << 56) as f64);
                        ((u * u) * (hot_span as f64)) as usize % hot_span
                    } else {
                        ((r >> 8) as usize) % (num_experts as usize)
                    };
                    if used[candidate] != stamp {
                        used[candidate] = stamp;
                        break candidate as u16;
                    }
                };
                // Keep output intentionally unsorted (like raw router top-k output before canonical sort).
                eid %= num_experts;
                let w = 0.05 + (((next_u64() & 0xFFFF) as f32) / 65535.0);
                eids.push(eid);
                weights.push(w);
                row_sum += w;
            }
            for w in &mut weights[start..start + top_k] {
                *w /= row_sum;
            }
        }
        (eids, weights)
    }

    fn verify_view_invariants(
        view: &CoalescedBatchView<'_>,
        batch_m: usize,
        e_act: usize,
        eids: &[u16],
        weights: &[f32],
    ) {
        // 1. Build independent BTreeMap reference oracle.
        let mut oracle: BTreeMap<u16, Vec<ExpertTokenAssignment>> = BTreeMap::new();
        for t in 0..batch_m {
            for k in 0..e_act {
                let idx = t * e_act + k;
                oracle
                    .entry(eids[idx])
                    .or_default()
                    .push(ExpertTokenAssignment {
                        token_idx: t as u16,
                        k_slot: k as u16,
                        weight: weights[idx],
                    });
            }
        }

        assert_eq!(view.stats.unique_experts, oracle.len());
        assert_eq!(view.all_active.len(), oracle.len());
        assert_eq!(view.expert_offsets.len(), oracle.len() + 1);
        assert_eq!(view.expert_offsets[0], 0);
        assert_eq!(
            *view.expert_offsets.last().unwrap() as usize,
            view.gather_entries.len()
        );
        assert_eq!(view.gather_entries.len(), batch_m * e_act);
        assert_eq!(view.routing_hit_counts.len(), oracle.len());

        // 2. Verify every expert appears ONCE in strictly ascending order with exact gather table.
        for (i, ((&expected_eid, expected_list), entry)) in
            oracle.iter().zip(view.all_active.iter()).enumerate()
        {
            assert_eq!(entry.key.expert_id, expected_eid);
            assert_eq!(view.routing_hit_counts[i], (expected_eid, entry.batch_hit_count));

            let got = view.expert_tokens(entry);
            let got_csr = view.active_expert_tokens(i);
            assert_eq!(got, got_csr);
            assert_eq!(got, expected_list.as_slice());

            let expected_sum: f32 = expected_list.iter().map(|a| a.weight).sum();
            assert!((entry.total_weight - expected_sum).abs() <= 1e-5);

            if batch_m <= 64 {
                let mut expected_mask = 0u64;
                for a in expected_list {
                    expected_mask |= 1u64 << a.token_idx;
                }
                assert_eq!(entry.token_mask, expected_mask);
                assert_eq!(entry.batch_hit_count, expected_mask.count_ones());
            } else {
                assert_eq!(entry.token_mask, 0);
            }
        }

        // 3. Verify strictly ascending canonical expert_id order in EVERY partition.
        for bucket in [
            view.all_active,
            view.vram_hits,
            view.all_misses,
            view.ddr5_cpu_direct,
            view.ddr5_gpu_promote_dma,
            view.nvme_misses,
        ] {
            for win in bucket.windows(2) {
                assert!(
                    win[0].key < win[1].key,
                    "partition not strictly ascending: {:?} vs {:?}",
                    win[0].key,
                    win[1].key
                );
            }
        }

        // 4. Verify exact disjoint partitions:
        //    all_active == vram_hits ⊔ all_misses
        //    all_misses == ddr5_cpu_direct ⊔ ddr5_gpu_promote_dma ⊔ nvme_misses
        assert_eq!(
            view.vram_hits.len() + view.all_misses.len(),
            view.all_active.len()
        );
        assert_eq!(
            view.ddr5_cpu_direct.len() + view.ddr5_gpu_promote_dma.len() + view.nvme_misses.len(),
            view.all_misses.len()
        );
        assert_eq!(view.admission_candidates.len(), view.all_misses.len());
        assert_eq!(view.is_zero_miss(), view.all_misses.is_empty());

        let mut active_set: Vec<u16> = view
            .vram_hits
            .iter()
            .chain(view.ddr5_cpu_direct.iter())
            .chain(view.ddr5_gpu_promote_dma.iter())
            .chain(view.nvme_misses.iter())
            .map(|e| e.key.expert_id)
            .collect();
        active_set.sort_unstable();
        let expected_eids: Vec<u16> = oracle.keys().copied().collect();
        assert_eq!(active_set, expected_eids);
    }

    #[test]
    fn test_union_batch_coalescing_and_canonical_order() {
        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 1,
            num_experts_per_layer: 64,
            total_vram_slots: 4,
            vram_base_dev_ptr: 0x2000_0000,
            vram_slot_stride_bytes: 65536,
            crf_half_life_steps: 32.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 100,
        });
        cache.register_vram_static_expert(ExpertKey::new(0, 5), 0x1000, 4096);
        for e in [10u16, 12, 20, 30] {
            cache.register_pinned_ram_expert(ExpertKey::new(0, e), 0, (e as u64) * 4096, 4096, 1.0);
        }
        cache.register_nvme_expert(ExpertKey::new(0, 55), 0, 4096, 4096, 4096);

        let split = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * 1024 * 1024 * 1024, 24 * 1024 * 1024 * 1024);
        // 3 speculative tokens with overlapping experts (unsorted input order!)
        let t0 = [(20u16, 0.5f32), (5, 0.3), (10, 0.2)];
        let t1 = [(5u16, 0.6f32), (12, 0.25), (20, 0.15)];
        let t2 = [(55u16, 0.4f32), (30, 0.4), (5, 0.2)];

        let plan = build_union_batch_plan(0, &[&t0, &t1, &t2], &cache, &split);
        assert_eq!(plan.batch_m, 3);
        assert_eq!(plan.e_act, 3);
        assert_eq!(plan.unique_experts, 6); // {5, 10, 12, 20, 30, 55} instead of 9!
        assert!((plan.u_eff_ratio - 2.0).abs() < 1e-6);
        assert!((plan.load_savings_fraction - (1.0 / 3.0)).abs() < 1e-6);

        // Expert 5 is GPU hot with all 3 tokens set
        assert_eq!(plan.gpu_hot.len(), 1);
        assert_eq!(plan.gpu_hot[0].key.expert_id, 5);
        assert_eq!(plan.gpu_hot[0].token_mask, 0b111);
        assert_eq!(plan.gpu_hot[0].batch_hit_count, 3);

        // Expert 20 hit twice -> routed to gpu_promote_dma; single-hit 10,12,30 split to CPU/DMA
        assert!(plan.gpu_promote_dma.iter().any(|w| w.key.expert_id == 20));
        assert!(!plan.cpu_direct_zero_bounce.is_empty());
        assert_eq!(plan.nvme_miss.len(), 1);
        assert_eq!(plan.nvme_miss[0].key.expert_id, 55);

        // Verify strictly ascending canonical expert_id order in every bucket
        for bucket in [
            &plan.gpu_hot,
            &plan.gpu_promote_dma,
            &plan.cpu_direct_zero_bounce,
            &plan.nvme_miss,
        ] {
            for win in bucket.windows(2) {
                assert!(win[0].key < win[1].key);
            }
        }

        // Verify UnionBatchScratch produces identical legacy plan!
        let mut scratch = UnionBatchScratch::for_speculative(64);
        let view = scratch.coalesce_routes(0, &[&t0, &t1, &t2], &cache, &split);
        let via_scratch = view.to_legacy_plan();
        assert_eq!(via_scratch.gpu_hot, plan.gpu_hot);
        assert_eq!(via_scratch.gpu_promote_dma, plan.gpu_promote_dma);
        assert_eq!(
            via_scratch.cpu_direct_zero_bounce,
            plan.cpu_direct_zero_bounce
        );
        assert_eq!(via_scratch.nvme_miss, plan.nvme_miss);
    }

    #[test]
    fn test_zero_alloc_radix_coalescer_speculative_and_prefill_256_384() {
        let split = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * 1024 * 1024 * 1024, 24 * 1024 * 1024 * 1024);

        for (num_experts, vram_hot, nvme_tail, mut scratch) in [
            (
                QWEN4_NUM_EXPERTS as u16,
                188u16,
                8u16,
                UnionBatchScratch::for_qwen4(),
            ),
            (
                DEEPSEEK_NUM_EXPERTS as u16,
                220u16,
                16u16,
                UnionBatchScratch::for_deepseek(),
            ),
        ] {
            let cache = make_test_cache(num_experts, vram_hot, nvme_tail);

            // Snapshot every internal buffer pointer & capacity BEFORE coalescing to prove 0 heap allocs!
            let snapshot_ptrs = |s: &UnionBatchScratch| -> [usize; 17] {
                [
                    s.counts.as_ptr() as usize,
                    s.active_bits.as_ptr() as usize,
                    s.cursors.as_ptr() as usize,
                    s.active_buckets.as_ptr() as usize,
                    s.gather_entries.as_ptr() as usize,
                    s.expert_offsets.as_ptr() as usize,
                    s.all_active.as_ptr() as usize,
                    s.vram_hits.as_ptr() as usize,
                    s.all_misses.as_ptr() as usize,
                    s.ddr5_cpu_direct.as_ptr() as usize,
                    s.ddr5_gpu_promote_dma.as_ptr() as usize,
                    s.nvme_misses.as_ptr() as usize,
                    s.routing_hit_counts.as_ptr() as usize,
                    s.admission_candidates.as_ptr() as usize,
                    s.pinned_refs.as_ptr() as usize,
                    s.partition_order.as_ptr() as usize,
                    s.cpu_select_bits.as_ptr() as usize,
                ]
            };
            let ptrs_before = snapshot_ptrs(&scratch);

            for &m in &[1usize, 2, 4, 8, 16, 64, 512, 2048] {
                let (eids, weights) =
                    generate_zipf_batch(num_experts, m, 8, 0xCAFE_BABE ^ (m as u64));
                let view = scratch.coalesce_flat(0, m, 8, &eids, &weights, &cache, &split);
                verify_view_invariants(&view, m, 8, &eids, &weights);

                if m > 1 {
                    assert!(
                        view.stats.load_savings_fraction > 0.0,
                        "expected union load savings at M={m}, E={num_experts}"
                    );
                    assert!(view.stats.u_eff_ratio < m as f32);
                }

                // For chunked prefill (`M >= 16`), verify lowest-hit PinnedRam experts went to CPU
                // and highest-hit PinnedRam experts went to GPU DMA.
                if m >= 16
                    && !view.ddr5_cpu_direct.is_empty()
                    && !view.ddr5_gpu_promote_dma.is_empty()
                {
                    let max_cpu_hits = view
                        .ddr5_cpu_direct
                        .iter()
                        .map(|e| e.batch_hit_count)
                        .max()
                        .unwrap();
                    let min_dma_hits = view
                        .ddr5_gpu_promote_dma
                        .iter()
                        .map(|e| e.batch_hit_count)
                        .min()
                        .unwrap();
                    assert!(
                        max_cpu_hits <= min_dma_hits,
                        "expected CPU cold experts to have <= hits than GPU DMA at M={m}: cpu_max={max_cpu_hits}, dma_min={min_dma_hits}"
                    );
                }
            }

            let ptrs_after = snapshot_ptrs(&scratch);
            assert_eq!(
                ptrs_before, ptrs_after,
                "UnionBatchScratch reallocated during steady-state coalescing!"
            );
        }
    }

    #[test]
    fn test_canonical_fp32_accumulation_permutation_invariance() {
        // Prove that permuting top-k order inside every token produces BIT-IDENTICAL FP32 outputs
        // when accumulating per-expert results in `view.all_active` canonical ascending order.
        let cache = make_test_cache(256, 180, 4);
        let split = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * 1024 * 1024 * 1024, 24 * 1024 * 1024 * 1024);
        let (eids_a, weights_a) = generate_zipf_batch(256, 64, 8, 0x1234_5678);

        // Reverse each token's 8 top-k entries to create a maximally different input order.
        let mut eids_b = eids_a.clone();
        let mut weights_b = weights_a.clone();
        for t in 0..64 {
            eids_b[t * 8..(t + 1) * 8].reverse();
            weights_b[t * 8..(t + 1) * 8].reverse();
        }

        let simulate_fp32_accum = |eids: &[u16], weights: &[f32]| -> Vec<f32> {
            let mut scratch = UnionBatchScratch::for_qwen4();
            let view = scratch.coalesce_flat(0, 64, 8, eids, weights, &cache, &split);
            let mut out = vec![0.0f32; 64];
            for entry in view.all_active {
                let eid_f = (entry.key.expert_id as f32) * 0.137 + 1.0;
                for a in view.expert_tokens(entry) {
                    let x = (a.token_idx as f32) * 0.031 - 0.5;
                    out[a.token_idx as usize] += a.weight * (x * eid_f + 0.01 * eid_f * eid_f);
                }
            }
            out
        };

        let out_a = simulate_fp32_accum(&eids_a, &weights_a);
        let out_b = simulate_fp32_accum(&eids_b, &weights_b);
        for t in 0..64 {
            assert_eq!(
                out_a[t].to_bits(),
                out_b[t].to_bits(),
                "non-deterministic FP32 accumulation at token {t}: {} vs {}",
                out_a[t],
                out_b[t]
            );
        }
    }

    #[test]
    fn test_moe_cache_anti_thrash_admission_and_zero_miss_fast_path() {
        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 1,
            num_experts_per_layer: 32,
            total_vram_slots: 1,
            vram_base_dev_ptr: 0x4000_0000,
            vram_slot_stride_bytes: 65536,
            crf_half_life_steps: 64.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 100,
        });
        let e_hot = ExpertKey::new(0, 2);
        let e_cold_single = ExpertKey::new(0, 9);
        let e_cold_multi = ExpertKey::new(0, 15);
        cache.register_pinned_ram_expert(e_hot, 0, 0, 4096, 10.0);
        cache.register_pinned_ram_expert(e_cold_single, 0, 4096, 4096, 10.5); // 1.05x < 1.15x
        cache.register_pinned_ram_expert(e_cold_multi, 0, 8192, 4096, 4.0); // low CRF, but hit 2x!

        // Promote e_hot into the sole VRAM slot.
        let p0 = cache
            .begin_ram_to_vram_promotion(e_hot, 1, 1)
            .unwrap()
            .unwrap();
        cache
            .complete_ram_to_vram(e_hot, p0.target_slot, 10.0)
            .unwrap();

        let split = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * 1024 * 1024 * 1024, 24 * 1024 * 1024 * 1024);
        let mut scratch = UnionBatchScratch::for_speculative(32);

        // 1. Zero-miss fast path: all tokens hit e_hot in VRAM!
        let eids_hit = [2u16, 2];
        let weights_hit = [1.0f32, 1.0];
        let view_hit = scratch.coalesce_flat(0, 2, 1, &eids_hit, &weights_hit, &cache, &split);
        assert!(view_hit.is_zero_miss());
        assert_eq!(view_hit.vram_hits.len(), 1);
        assert!(view_hit.all_misses.is_empty());

        // Pack OfloMoeExpertDesc-compatible arrays with zero allocation.
        let mut h_eids = [0u32; 4];
        let mut h_slots = [0u32; 4];
        let mut h_masks = [0u32; 4];
        let mut h_weights = [0.0f32; 4 * MAX_UNION_BATCH_TOKENS];
        let packed = view_hit.pack_spec_vram_hit_descriptors(
            &mut h_eids,
            &mut h_slots,
            &mut h_masks,
            &mut h_weights,
        );
        assert_eq!(packed, 1);
        assert_eq!(h_eids[0], 2);
        assert_eq!(h_slots[0], 0);
        assert_eq!(h_masks[0], 0b11);
        assert!((h_weights[0] - 1.0).abs() < 1e-6);
        assert!((h_weights[1] - 1.0).abs() < 1e-6);

        // 2. Mixed batch: e_cold_single hit 1x (rejected by 1.15x hysteresis), e_cold_multi hit 2x (admitted!).
        let eids_mix = [15u16, 9, 2, 15];
        let weights_mix = [0.6f32, 0.4, 0.5, 0.5];
        let view_mix = scratch.coalesce_flat(0, 2, 2, &eids_mix, &weights_mix, &cache, &split);
        assert!(!view_mix.is_zero_miss());
        assert_eq!(view_mix.admission_candidates.len(), 2);

        // Feed routing hits directly to moe_cache while view_mix is still alive (zero borrow conflict!).
        cache.record_routing_hits(0, view_mix.routing_hit_counts);

        let cand_single = view_mix
            .admission_candidates
            .iter()
            .find(|c| c.key == e_cold_single)
            .unwrap();
        let cand_multi = view_mix
            .admission_candidates
            .iter()
            .find(|c| c.key == e_cold_multi)
            .unwrap();
        assert!(!cand_single.fast_track_admit);
        assert!(!cand_single.would_admit_over(10.0));
        assert!(cand_multi.fast_track_admit);
        assert!(cand_multi.would_admit_over(10.0));

        // Verify moe_cache rejects single-hit 1.05x CRF and admits batch_hit_count == 2!
        assert!(cache
            .begin_ram_to_vram_promotion(cand_single.key, 2, cand_single.batch_hit_count)
            .unwrap()
            .is_none());
        let p1 = cache
            .begin_ram_to_vram_promotion(cand_multi.key, 3, cand_multi.batch_hit_count)
            .unwrap()
            .expect("batch_hit_count == 2 must bypass CRF hysteresis");
        assert_eq!(p1.evicted_victim, Some(e_hot));
    }

    #[test]
    fn test_edge_cases_empty_duplicates_directory_and_dynamic_growth() {
        let split = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * 1024 * 1024 * 1024, 24 * 1024 * 1024 * 1024);
        let cache = make_test_cache(64, 32, 4);
        let mut scratch = UnionBatchScratch::for_speculative(64);

        // Empty batch
        let empty = scratch.coalesce_flat(0, 0, 8, &[], &[], &cache, &split);
        assert_eq!(empty.stats.unique_experts, 0);
        assert!(empty.is_zero_miss());
        assert_eq!(empty.expert_offsets, &[0]);

        // Duplicate expert within the same token: gather_len=2, distinct batch_hit_count=1, weights summed.
        let dup_eids = [7u16, 7, 12, 7];
        let dup_weights = [0.25f32, 0.35, 0.40, 1.0];
        let dup_view = scratch.coalesce_flat(0, 2, 2, &dup_eids, &dup_weights, &cache, &split);
        assert_eq!(dup_view.stats.unique_experts, 2);
        let e7 = dup_view.all_active[0];
        assert_eq!(e7.key.expert_id, 7);
        assert_eq!(e7.gather_len, 3); // 2 entries from tok 0 + 1 entry from tok 1
        assert_eq!(e7.batch_hit_count, 2); // 2 distinct tokens (tok 0 and tok 1)
        assert_eq!(e7.token_mask, 0b11);
        assert!((e7.total_weight - 1.60).abs() < 1e-6);

        // O(1) VramDirectoryView lookup + dynamic growth from 64 -> 384 experts.
        let mut dir_table = vec![u32::MAX; DEEPSEEK_NUM_EXPERTS];
        for (e, slot) in dir_table.iter_mut().enumerate().take(240) {
            *slot = e as u32;
        }
        let dir = VramDirectoryView {
            slot_table: &dir_table,
            miss_sentinel: u32::MAX,
            device_id: 0,
            vram_base_dev_ptr: 0x8000_0000,
            vram_slot_stride_bytes: 1_048_576,
            default_miss_residency: ExpertResidency::PinnedRam {
                arena_id: 0,
                offset: 0,
                byte_len: 1_048_576,
                crf_score: 1.0,
                last_step: 0,
            },
        };
        let (eids_ds, weights_ds) = generate_zipf_batch(384, 32, 8, 0xDEAD_BEEF);
        let view_ds = scratch.coalesce_flat_with_directory(
            1,
            32,
            8,
            &eids_ds,
            &weights_ds,
            &dir,
            &split,
        );
        verify_view_invariants(&view_ds, 32, 8, &eids_ds, &weights_ds);
        assert!(view_ds.nvme_misses.is_empty());
        assert!(
            view_ds
                .vram_hits
                .iter()
                .all(|e| (e.key.expert_id as usize) < 240)
        );
        assert!(scratch.max_experts() >= 384);
    }

    #[test]
    fn test_coalescing_latency_targets_speculative_and_prefill() {
        let split = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * 1024 * 1024 * 1024, 24 * 1024 * 1024 * 1024);
        let cache_256 = make_test_cache(256, 188, 4);
        let cache_384 = make_test_cache(384, 240, 8);

        let mut dir_384 = vec![u32::MAX; 384];
        for (e, slot) in dir_384.iter_mut().enumerate().take(240) {
            *slot = e as u32;
        }
        let dir_view_384 = VramDirectoryView {
            slot_table: &dir_384,
            miss_sentinel: u32::MAX,
            device_id: 0,
            vram_base_dev_ptr: 0x8000_0000,
            vram_slot_stride_bytes: 1_048_576,
            default_miss_residency: ExpertResidency::PinnedRam {
                arena_id: 0,
                offset: 0,
                byte_len: 1_048_576,
                crf_score: 1.0,
                last_step: 0,
            },
        };

        let mut scratch = UnionBatchScratch::for_deepseek();

        let bench_cache = |scratch: &mut UnionBatchScratch,
                           cache: &MoeExpertCache,
                           num_e: u16,
                           m: usize,
                           iters: usize|
         -> (f64, usize, f32) {
            let (eids, weights) = generate_zipf_batch(num_e, m, 8, 0x9E37_79B9 ^ (m as u64));
            // Warmup
            for _ in 0..32 {
                let v = scratch.coalesce_flat(0, m, 8, &eids, &weights, cache, &split);
                black_box(v.stats.unique_experts);
            }
            let t0 = Instant::now();
            let mut last_u = 0usize;
            let mut last_ueff = 0.0f32;
            for _ in 0..iters {
                let v = scratch.coalesce_flat(
                    0,
                    m,
                    8,
                    black_box(&eids),
                    black_box(&weights),
                    cache,
                    &split,
                );
                last_u = v.stats.unique_experts;
                last_ueff = v.stats.u_eff_ratio;
                black_box(v.gather_entries.len());
            }
            let us = (t0.elapsed().as_nanos() as f64) / (iters as f64) / 1000.0;
            (us, last_u, last_ueff)
        };

        let bench_dir = |scratch: &mut UnionBatchScratch,
                         dir: &VramDirectoryView<'_>,
                         num_e: u16,
                         m: usize,
                         iters: usize|
         -> f64 {
            let (eids, weights) = generate_zipf_batch(num_e, m, 8, 0x9E37_79B9 ^ (m as u64));
            for _ in 0..32 {
                let v =
                    scratch.coalesce_flat_with_directory(0, m, 8, &eids, &weights, dir, &split);
                black_box(v.stats.unique_experts);
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                let v = scratch.coalesce_flat_with_directory(
                    0,
                    m,
                    8,
                    black_box(&eids),
                    black_box(&weights),
                    dir,
                    &split,
                );
                black_box(v.gather_entries.len());
            }
            (t0.elapsed().as_nanos() as f64) / (iters as f64) / 1000.0
        };

        let (m4_256_us, u4, ueff4) = bench_cache(&mut scratch, &cache_256, 256, 4, 5_000);
        let (m8_256_us, u8, ueff8) = bench_cache(&mut scratch, &cache_256, 256, 8, 5_000);
        let (m8_384_us, _, _) = bench_cache(&mut scratch, &cache_384, 384, 8, 5_000);
        let (m512_256_us, _, _) = bench_cache(&mut scratch, &cache_256, 256, 512, 500);
        let (m512_384_us, _, _) = bench_cache(&mut scratch, &cache_384, 384, 512, 500);
        let (m2048_384_us, _, _) = bench_cache(&mut scratch, &cache_384, 384, 2048, 200);
        let m8_dir_us = bench_dir(&mut scratch, &dir_view_384, 384, 8, 5_000);
        let m512_dir_us = bench_dir(&mut scratch, &dir_view_384, 384, 512, 500);

        eprintln!(
            "[W3-S03 union_batch] Qwen4-256: M=4 {m4_256_us:.2}us (U={u4}, U_eff={ueff4:.2}), M=8 {m8_256_us:.2}us (U={u8}, U_eff={ueff8:.2}), M=512 {m512_256_us:.2}us | \
             DeepSeek-384 (cache): M=8 {m8_384_us:.2}us, M=512 {m512_384_us:.2}us, M=2048 {m2048_384_us:.2}us | \
             DeepSeek-384 (O(1) dir): M=8 {m8_dir_us:.2}us, M=512 {m512_dir_us:.2}us"
        );

        #[cfg(not(debug_assertions))]
        {
            assert!(
                m8_256_us < 5.0 && m8_384_us < 5.0 && m8_dir_us < 5.0,
                "expected < 5 us for M <= 8, got Qwen4={m8_256_us:.2}us DeepSeek={m8_384_us:.2}us dir={m8_dir_us:.2}us"
            );
            assert!(
                m512_256_us < 40.0 && m512_384_us < 40.0 && m512_dir_us < 40.0,
                "expected < 40 us for M = 512, got Qwen4={m512_256_us:.2}us DeepSeek={m512_384_us:.2}us dir={m512_dir_us:.2}us"
            );
        }
    }
}
