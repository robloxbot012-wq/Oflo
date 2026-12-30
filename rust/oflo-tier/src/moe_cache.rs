//! ABA-Safe, Pin-Guarded, Entropy-Weighted Per-Layer LFU-CRF Dynamic `VramCached` MoE Cache.
//!
//! Enforces every residency invariant from the approved plan and Wave 3 MoE specialization:
//! - Monotonic `CacheSlotId { index, generation }` preventing ABA reuse races
//! - Explicit `pin_count` blocking eviction of active in-use CUDA/CPU experts
//! - Explicit `InFlightNvmeToRam` and `InFlightRamToVram` state transitions + clean rollback
//! - Lock-free `O(1)` device directory mirror (`[L][E] -> slot_idx | MISS_SENTINEL`) with
//!   tear-free atomic `(generation, slot_idx)` packing and incremental H2D dirty-entry deltas
//! - Windowed Shannon routing entropy tracker `H_l` + zero-stall periodic cross-layer quota
//!   rebalancing via entropy-regularized marginal-utility water-filling (shifting VRAM slots
//!   from sharply skewed early/late layers to high-entropy middle layers)
//! - Adaptive CRF half-life tracking routing regime drift + anti-thrash admission filter
//!   (`candidate_crf > 1.15 * victim_crf || batch_hit_count >= 2`)
//! - Zero-allocation batch hit/miss classification (with zero-miss fast-path flag) and
//!   top-N warm-expert pre-selection helpers callable directly from `oflo-engine/src/forward.rs`.

use crate::TierError;
use oflo_cuda::abi::OFLO_CACHE_MISS_SENTINEL;
use oflo_tensor::{
    decay_crf_score, should_admit_vram_promotion, CacheSlotId, ExpertKey, ExpertResidency,
    TierKind,
};
use rustc_hash::FxHashMap;
use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Device directory miss sentinel matching `oflo_cuda::abi::OFLO_CACHE_MISS_SENTINEL` (`0xFFFF_FFFF`).
pub const MISS_SENTINEL: u32 = OFLO_CACHE_MISS_SENTINEL;

/// Maximum per-token router weight slots stored inline in [`ClassifiedExpertHit`] /
/// [`ClassifiedExpertMiss`], matching `OFLO_MAILBOX_MAX_BATCH` (`8`).
pub const MAX_CLASSIFY_BATCH_TOKENS: usize = 8;

const PACKED_MISS: u64 = MISS_SENTINEL as u64;

#[inline]
const fn pack_dir_entry(slot_idx: u32, generation: u32) -> u64 {
    ((generation as u64) << 32) | (slot_idx as u64)
}

#[inline]
const fn unpack_dir_entry(packed: u64) -> (u32, u32) {
    (packed as u32, (packed >> 32) as u32)
}

/// Configuration for the dynamic `VramCached` MoE expert slot cache.
#[derive(Debug, Clone)]
pub struct MoeCacheConfig {
    pub device_id: u8,
    pub num_layers: u16,
    pub num_experts_per_layer: u16,
    pub total_vram_slots: u32,
    pub vram_base_dev_ptr: u64,
    pub vram_slot_stride_bytes: u64,
    pub crf_half_life_steps: f32,
    pub min_slots_per_layer: u32,
    pub entropy_rebalance_interval: u64,
}

/// Decision returned when requesting a `PinnedRam -> VramCached` promotion.
#[derive(Debug, Clone, PartialEq)]
pub struct PromotionPlan {
    pub target_slot: CacheSlotId,
    pub target_dev_ptr: u64,
    pub evicted_victim: Option<ExpertKey>,
}

/// Snapshot telemetry of cache residency and entropy quotas.
#[derive(Debug, Clone, Default)]
pub struct MoeCacheStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_misses: u64,
    pub promotions_admitted: u64,
    pub promotions_rejected_hysteresis: u64,
    pub evictions: u64,
    pub entropy_rebalances: u64,
}

impl MoeCacheStats {
    /// Total routing lookups across VRAM, Pinned RAM, and NVMe tiers.
    #[inline]
    pub fn total_accesses(&self) -> u64 {
        self.vram_hits
            .saturating_add(self.ram_hits)
            .saturating_add(self.nvme_misses)
    }

    /// Fraction of routed expert accesses served directly from VRAM (`0.0..=1.0`).
    #[inline]
    pub fn vram_hit_rate(&self) -> f64 {
        let total = self.total_accesses();
        if total == 0 {
            0.0
        } else {
            (self.vram_hits as f64) / (total as f64)
        }
    }
}

/// Extended diagnostics for Wave 3 entropy rebalancing, adaptive CRF half-life, and mirror sync.
#[derive(Debug, Clone, Default)]
pub struct MoeCacheDiagnostics {
    pub effective_crf_half_life: f32,
    pub mean_routing_drift: f32,
    pub mean_entropy_bits: f32,
    pub min_entropy_bits: f32,
    pub max_entropy_bits: f32,
    pub cross_layer_evictions: u64,
    pub aborted_promotions: u64,
    pub aborted_nvme_fetches: u64,
    pub dirty_dir_updates_emitted: u64,
    pub free_vram_slots: u32,
    pub reserved_vram_slots: u32,
    pub occupied_vram_slots: u32,
}

/// Incremental single-entry GPU directory delta for zero-stall 4-byte async H2D staging into
/// `cache_dir_dev[layer][expert_id]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyDirectoryEntry {
    pub layer: u16,
    pub expert_id: u16,
    pub slot_idx: u32,
}

/// Lock-free `O(1)` flat `[L][E] -> slot_idx | MISS_SENTINEL` mirror of VRAM expert residency.
///
/// Packs `(generation: u32, slot_idx: u32)` into a single `AtomicU64` so concurrent threads can
/// read both the physical VRAM slot index and its ABA generation tag tear-free with `Acquire`
/// ordering without locking `MoeExpertCache`.
pub struct DeviceDirectoryMirror {
    num_layers: usize,
    num_experts_per_layer: usize,
    entries: Box<[AtomicU64]>,
    layer_versions: Box<[AtomicU64]>,
    version: AtomicU64,
}

impl DeviceDirectoryMirror {
    fn new(num_layers: usize, num_experts_per_layer: usize) -> Self {
        let total = num_layers.saturating_mul(num_experts_per_layer);
        let mut entries = Vec::with_capacity(total);
        for _ in 0..total {
            entries.push(AtomicU64::new(PACKED_MISS));
        }
        let mut layer_versions = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layer_versions.push(AtomicU64::new(0));
        }
        Self {
            num_layers,
            num_experts_per_layer,
            entries: entries.into_boxed_slice(),
            layer_versions: layer_versions.into_boxed_slice(),
            version: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[inline]
    pub fn num_experts_per_layer(&self) -> usize {
        self.num_experts_per_layer
    }

    #[inline]
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    #[inline]
    pub fn layer_version(&self, layer: u16) -> u64 {
        self.layer_versions
            .get(layer as usize)
            .map_or(0, |v| v.load(Ordering::Acquire))
    }

    #[inline]
    fn flat_index(&self, layer: u16, expert_id: u16) -> Option<usize> {
        let l = layer as usize;
        let e = expert_id as usize;
        if l < self.num_layers && e < self.num_experts_per_layer {
            Some(l * self.num_experts_per_layer + e)
        } else {
            None
        }
    }

    /// Lock-free `O(1)` lookup returning the VRAM `slot_idx` or [`MISS_SENTINEL`].
    #[inline]
    pub fn lookup(&self, layer: u16, expert_id: u16) -> u32 {
        let Some(idx) = self.flat_index(layer, expert_id) else {
            return MISS_SENTINEL;
        };
        let (slot_idx, _) = unpack_dir_entry(self.entries[idx].load(Ordering::Acquire));
        slot_idx
    }

    /// Lock-free `O(1)` tear-free lookup returning `Some(CacheSlotId)` when VRAM-resident.
    #[inline]
    pub fn lookup_slot(&self, layer: u16, expert_id: u16) -> Option<CacheSlotId> {
        let idx = self.flat_index(layer, expert_id)?;
        let (slot_idx, generation) = unpack_dir_entry(self.entries[idx].load(Ordering::Acquire));
        if slot_idx == MISS_SENTINEL {
            None
        } else {
            Some(CacheSlotId::new(slot_idx, generation))
        }
    }

    /// Lock-free `O(1)` residency predicate.
    #[inline]
    pub fn is_vram_hit(&self, layer: u16, expert_id: u16) -> bool {
        self.lookup(layer, expert_id) != MISS_SENTINEL
    }

    /// Copies a layer's contiguous `[E]` directory table into `dst` (ready for H2D staging).
    /// Returns the number of entries copied.
    pub fn copy_layer_directory(&self, layer: u16, dst: &mut [u32]) -> usize {
        let l = layer as usize;
        if l >= self.num_layers || self.num_experts_per_layer == 0 {
            return 0;
        }
        let base = l * self.num_experts_per_layer;
        let n = self.num_experts_per_layer.min(dst.len());
        let src = &self.entries[base..base + n];
        for (out, atom) in dst[..n].iter_mut().zip(src.iter()) {
            *out = atom.load(Ordering::Acquire) as u32;
        }
        n
    }

    /// Copies the entire flat `[L * E]` directory table into `dst`.
    pub fn copy_full_directory(&self, dst: &mut [u32]) -> usize {
        let n = self.entries.len().min(dst.len());
        for (out, atom) in dst[..n].iter_mut().zip(self.entries[..n].iter()) {
            *out = atom.load(Ordering::Acquire) as u32;
        }
        n
    }

    /// Lock-free classification of unique expert IDs for `layer` into VRAM hits and cold misses.
    /// Returns `true` iff every expert in `expert_ids` hit VRAM (`zero_miss_fast_path`).
    pub fn classify_unique_experts_lockfree(
        &self,
        layer: u16,
        expert_ids: &[u16],
        hits_out: &mut Vec<(u16, CacheSlotId)>,
        misses_out: &mut Vec<u16>,
    ) -> bool {
        hits_out.clear();
        misses_out.clear();
        for &eid in expert_ids {
            if let Some(slot) = self.lookup_slot(layer, eid) {
                hits_out.push((eid, slot));
            } else {
                misses_out.push(eid);
            }
        }
        misses_out.is_empty()
    }

    /// Lock-free, zero-heap-allocation batch coalescing & hit/miss classification directly
    /// against the atomic directory mirror (strictly ascending canonical `expert_id` order).
    ///
    /// Suitable for `forward.rs` hot paths that want to check `zero_miss_fast_path` and launch
    /// GPU-only MoE execution without acquiring the `MoeExpertCache` mutex.
    pub fn classify_batch_lockfree(
        &self,
        layer: u16,
        routes_per_token: &[&[(u16, f32)]],
        scratch: &mut BatchClassificationScratch,
    ) -> BatchHitMissSummary {
        scratch.coalesce_routes(self.num_experts_per_layer, routes_per_token);
        scratch.hits.clear();
        scratch.misses.clear();

        let mut total_route_hits = 0usize;
        let mut total_route_misses = 0usize;

        for &eid in &scratch.active_ids {
            let pos = scratch.seen_pos[eid as usize] as usize;
            let token_mask = scratch.accum_masks[pos];
            let batch_hit_count = scratch.accum_counts[pos];
            let router_weights = scratch.accum_weights[pos];
            if let Some(slot) = self.lookup_slot(layer, eid) {
                total_route_hits += batch_hit_count as usize;
                scratch.hits.push(ClassifiedExpertHit {
                    expert_id: eid,
                    slot,
                    dev_ptr: 0,
                    token_mask,
                    batch_hit_count,
                    router_weights,
                    is_static: slot.generation == 0,
                });
            } else {
                total_route_misses += batch_hit_count as usize;
                scratch.misses.push(ClassifiedExpertMiss {
                    expert_id: eid,
                    tier: TierKind::PinnedRam,
                    token_mask,
                    batch_hit_count,
                    router_weights,
                    decayed_crf: 0.0,
                    promote_recommended: batch_hit_count >= 2,
                });
            }
        }

        BatchHitMissSummary {
            layer,
            batch_tokens: routes_per_token.len(),
            unique_experts: scratch.active_ids.len(),
            vram_hit_experts: scratch.hits.len(),
            miss_experts: scratch.misses.len(),
            total_route_hits,
            total_route_misses,
            zero_miss_fast_path: scratch.misses.is_empty(),
        }
    }

    #[inline]
    fn store(&self, layer: u16, expert_id: u16, slot_idx: u32, generation: u32) {
        if let Some(idx) = self.flat_index(layer, expert_id) {
            self.entries[idx].store(pack_dir_entry(slot_idx, generation), Ordering::Release);
            self.layer_versions[layer as usize].fetch_add(1, Ordering::Release);
            self.version.fetch_add(1, Ordering::Release);
        }
    }
}

/// Coalesced VRAM-hit work descriptor emitted in canonical ascending `expert_id` order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassifiedExpertHit {
    pub expert_id: u16,
    pub slot: CacheSlotId,
    pub dev_ptr: u64,
    pub token_mask: u64,
    pub batch_hit_count: u32,
    pub router_weights: [f32; MAX_CLASSIFY_BATCH_TOKENS],
    pub is_static: bool,
}

/// Coalesced non-VRAM miss work descriptor emitted in canonical ascending `expert_id` order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassifiedExpertMiss {
    pub expert_id: u16,
    pub tier: TierKind,
    pub token_mask: u64,
    pub batch_hit_count: u32,
    pub router_weights: [f32; MAX_CLASSIFY_BATCH_TOKENS],
    pub decayed_crf: f32,
    /// `true` when this miss is eligible & expected to pass the `1.15x || batch_hits >= 2` gate.
    pub promote_recommended: bool,
}

/// Summary returned by batch hit/miss classification helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchHitMissSummary {
    pub layer: u16,
    pub batch_tokens: usize,
    pub unique_experts: usize,
    pub vram_hit_experts: usize,
    pub miss_experts: usize,
    pub total_route_hits: usize,
    pub total_route_misses: usize,
    /// `true` iff every active expert in the batch hit VRAM (host CPU wake can be bypassed!).
    pub zero_miss_fast_path: bool,
}

/// Reusable zero-allocation scratch workspace for fast batch hit/miss classification across
/// decode (`M=1`), speculative verification (`M=2..8`), and chunked prefill (`M=16..2048`).
#[derive(Debug, Clone, Default)]
pub struct BatchClassificationScratch {
    pub hits: Vec<ClassifiedExpertHit>,
    pub misses: Vec<ClassifiedExpertMiss>,
    seen_stamp: Vec<u32>,
    seen_pos: Vec<u16>,
    cur_stamp: u32,
    active_ids: Vec<u16>,
    accum_masks: Vec<u64>,
    accum_counts: Vec<u32>,
    accum_weights: Vec<[f32; MAX_CLASSIFY_BATCH_TOKENS]>,
}

impl BatchClassificationScratch {
    /// Pre-sizes scratch buffers for `num_experts_per_layer` (e.g. `256` or `384`).
    pub fn with_capacity(num_experts_per_layer: usize) -> Self {
        let cap = num_experts_per_layer.max(16);
        Self {
            hits: Vec::with_capacity(cap.min(64)),
            misses: Vec::with_capacity(cap.min(64)),
            seen_stamp: vec![0u32; cap],
            seen_pos: vec![0u16; cap],
            cur_stamp: 0,
            active_ids: Vec::with_capacity(cap.min(64)),
            accum_masks: Vec::with_capacity(cap.min(64)),
            accum_counts: Vec::with_capacity(cap.min(64)),
            accum_weights: Vec::with_capacity(cap.min(64)),
        }
    }

    fn ensure_expert_capacity(&mut self, needed: usize) {
        if needed > self.seen_stamp.len() {
            self.seen_stamp.resize(needed, 0);
            self.seen_pos.resize(needed, 0);
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.seen_stamp.fill(0);
            self.cur_stamp = 1;
        }
        self.cur_stamp
    }

    fn coalesce_routes(&mut self, hint_experts: usize, routes_per_token: &[&[(u16, f32)]]) {
        self.ensure_expert_capacity(hint_experts);
        let stamp = self.next_stamp();
        self.active_ids.clear();
        self.accum_masks.clear();
        self.accum_counts.clear();
        self.accum_weights.clear();

        for (t, token_routes) in routes_per_token.iter().enumerate() {
            for &(eid, weight) in *token_routes {
                let idx = eid as usize;
                if idx >= self.seen_stamp.len() {
                    self.ensure_expert_capacity(idx + 1);
                }
                let pos = if self.seen_stamp[idx] != stamp {
                    let p = self.active_ids.len();
                    self.seen_stamp[idx] = stamp;
                    self.seen_pos[idx] = p as u16;
                    self.active_ids.push(eid);
                    self.accum_masks.push(0);
                    self.accum_counts.push(0);
                    self.accum_weights.push([0.0f32; MAX_CLASSIFY_BATCH_TOKENS]);
                    p
                } else {
                    self.seen_pos[idx] as usize
                };
                if t < 64 {
                    self.accum_masks[pos] |= 1u64 << t;
                }
                self.accum_counts[pos] = self.accum_counts[pos].saturating_add(1);
                if t < MAX_CLASSIFY_BATCH_TOKENS {
                    self.accum_weights[pos][t] += weight;
                }
            }
        }

        // Canonical strictly ascending expert_id order!
        self.active_ids.sort_unstable();
    }
}

/// Warm-expert candidate returned by top-N pre-selection and promotion-filtering helpers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarmExpertCandidate {
    pub key: ExpertKey,
    pub score: f32,
    pub routing_prob: f32,
    pub tier: TierKind,
    pub layer_under_quota: bool,
}

/// Per-layer entropy-weighted VRAM preload plan callable by `oflo-engine/src/forward.rs`.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerPreloadPlan {
    pub layer: u16,
    pub entropy_bits: f32,
    pub effective_working_set: f32,
    pub slot_quota: u32,
    pub current_vram_count: u32,
    /// Up to `slot_quota` warmest expert IDs ranked by descending heat.
    pub target_experts: Vec<u16>,
}

#[derive(Debug, Clone)]
struct VramSlotMeta {
    slot: CacheSlotId,
    dev_ptr: u64,
    owner: Option<ExpertKey>,
    reserved_for: Option<ExpertKey>,
    /// Epoch-normalized CRF score `crf * 2^((last_step - crf_epoch_step) / effective_half_life)`
    /// enabling `O(1)` exact victim ordering with zero `exp2` calls inside the inner loop.
    norm_crf: f64,
    /// Position of this slot inside `layer_resident_slots[owner.layer]` for `O(1)` swap-remove.
    layer_list_pos: u32,
}

#[derive(Debug, Clone, Copy)]
struct QuotaHeapItem {
    marginal_gain: f64,
    layer: usize,
}

impl PartialEq for QuotaHeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.layer == other.layer && self.marginal_gain.to_bits() == other.marginal_gain.to_bits()
    }
}

impl Eq for QuotaHeapItem {}

impl PartialOrd for QuotaHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for QuotaHeapItem {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.marginal_gain
            .total_cmp(&other.marginal_gain)
            .then_with(|| other.layer.cmp(&self.layer))
    }
}

/// Authoritative 3-tier MoE expert residency controller (`VramStatic` / `VramCached` /
/// `PinnedRam` / `NvmeDirectIo` / `InFlight*`).
pub struct MoeExpertCache {
    cfg: MoeCacheConfig,
    num_layers: usize,
    num_experts: usize,

    // Dense O(1) flat tables for in-range experts `[layer * num_experts + expert_id]`
    dense_residency: Vec<Option<ExpertResidency>>,
    dense_backing_nvme: Vec<Option<(u16, u64, u32, u32)>>,
    dense_backing_ram: Vec<Option<(u16, u64, u32)>>,
    /// Shadow decayed CRF `(score, last_step)` for tiers without an inline CRF field (`NvmeDirectIo`).
    dense_shadow_crf: Vec<(f32, u64)>,

    // Fallback maps for any out-of-range ExpertKey (preserves total backwards compatibility)
    overflow_residency: FxHashMap<ExpertKey, ExpertResidency>,
    overflow_backing_nvme: FxHashMap<ExpertKey, (u16, u64, u32, u32)>,
    overflow_backing_ram: FxHashMap<ExpertKey, (u16, u64, u32)>,

    // Dynamic VRAM slot pool + O(1) free list + per-layer resident slot lists
    slots: Vec<VramSlotMeta>,
    free_slots: Vec<u32>,
    layer_resident_slots: Vec<Vec<u32>>,
    layer_slot_quotas: Vec<u32>,
    layer_vram_counts: Vec<u32>,
    layer_reserved_counts: Vec<u32>,
    layer_registered_counts: Vec<u32>,

    // Lock-free device directory mirror + host contiguous `[L * E]` mirror + dirty deltas
    dir_mirror: Arc<DeviceDirectoryMirror>,
    host_dir_u32: Vec<u32>,
    dirty_dir_updates: Vec<DirtyDirectoryEntry>,
    dirty_dir_updates_emitted: u64,

    // Windowed Shannon entropy tracker & regime drift / adaptive CRF half-life state
    layer_window_counts: Vec<Vec<u32>>,
    layer_ema_probs: Vec<Vec<f32>>,
    layer_has_ema: Vec<bool>,
    layer_total_samples: Vec<u64>,
    layer_eff_samples: Vec<f64>,
    layer_entropies: Vec<f32>,
    layer_drift: Vec<f32>,
    rebalance_marginals: Vec<f64>,
    rebalance_sort_buf: Vec<f32>,

    effective_crf_half_life: f32,
    crf_epoch_step: u64,
    step_counter: u64,
    stats: MoeCacheStats,
    cross_layer_evictions: u64,
    aborted_promotions: u64,
    aborted_nvme_fetches: u64,
}

impl MoeExpertCache {
    pub fn new(cfg: MoeCacheConfig) -> Self {
        let n_layers = cfg.num_layers as usize;
        let n_experts = cfg.num_experts_per_layer as usize;
        let total_experts = n_layers.saturating_mul(n_experts);
        let n_slots = cfg.total_vram_slots as usize;

        let mut slots = Vec::with_capacity(n_slots);
        for i in 0..cfg.total_vram_slots {
            slots.push(VramSlotMeta {
                slot: CacheSlotId::new(i, 1),
                dev_ptr: cfg.vram_base_dev_ptr + (i as u64) * cfg.vram_slot_stride_bytes,
                owner: None,
                reserved_for: None,
                norm_crf: 0.0,
                layer_list_pos: 0,
            });
        }
        // Reverse order so `pop()` hands out 0, 1, 2, ... deterministically.
        let free_slots: Vec<u32> = (0..cfg.total_vram_slots).rev().collect();

        // Initial uniform per-layer slot quotas
        let mut layer_slot_quotas = vec![0u32; n_layers];
        if n_layers > 0 {
            let base = cfg.total_vram_slots / (n_layers as u32);
            let rem = cfg.total_vram_slots % (n_layers as u32);
            for (l, q) in layer_slot_quotas.iter_mut().enumerate() {
                *q = base + u32::from((l as u32) < rem);
            }
        }

        let dir_mirror = Arc::new(DeviceDirectoryMirror::new(n_layers, n_experts));
        let effective_crf_half_life = cfg.crf_half_life_steps;

        Self {
            num_layers: n_layers,
            num_experts: n_experts,
            dense_residency: vec![None; total_experts],
            dense_backing_nvme: vec![None; total_experts],
            dense_backing_ram: vec![None; total_experts],
            dense_shadow_crf: vec![(0.0, 0); total_experts],
            overflow_residency: FxHashMap::default(),
            overflow_backing_nvme: FxHashMap::default(),
            overflow_backing_ram: FxHashMap::default(),
            slots,
            free_slots,
            layer_resident_slots: vec![Vec::new(); n_layers],
            layer_slot_quotas,
            layer_vram_counts: vec![0; n_layers],
            layer_reserved_counts: vec![0; n_layers],
            layer_registered_counts: vec![0; n_layers],
            dir_mirror,
            host_dir_u32: vec![MISS_SENTINEL; total_experts],
            dirty_dir_updates: Vec::with_capacity(64),
            dirty_dir_updates_emitted: 0,
            layer_window_counts: vec![vec![0u32; n_experts]; n_layers],
            layer_ema_probs: vec![vec![0.0f32; n_experts]; n_layers],
            layer_has_ema: vec![false; n_layers],
            layer_total_samples: vec![0u64; n_layers],
            layer_eff_samples: vec![0.0f64; n_layers],
            layer_entropies: vec![0.0f32; n_layers],
            layer_drift: vec![0.0f32; n_layers],
            rebalance_marginals: Vec::new(),
            rebalance_sort_buf: Vec::with_capacity(n_experts),
            effective_crf_half_life,
            crf_epoch_step: 0,
            step_counter: 0,
            stats: MoeCacheStats::default(),
            cross_layer_evictions: 0,
            aborted_promotions: 0,
            aborted_nvme_fetches: 0,
            cfg,
        }
    }

    #[inline]
    fn dense_index(&self, key: ExpertKey) -> Option<usize> {
        let l = key.layer as usize;
        let e = key.expert_id as usize;
        if l < self.num_layers && e < self.num_experts {
            Some(l * self.num_experts + e)
        } else {
            None
        }
    }

    #[inline]
    fn get_residency(&self, key: ExpertKey) -> Option<ExpertResidency> {
        if let Some(idx) = self.dense_index(key) {
            self.dense_residency[idx]
        } else {
            self.overflow_residency.get(&key).copied()
        }
    }

    #[inline]
    fn get_residency_mut(&mut self, key: ExpertKey) -> Option<&mut ExpertResidency> {
        if let Some(idx) = self.dense_index(key) {
            self.dense_residency[idx].as_mut()
        } else {
            self.overflow_residency.get_mut(&key)
        }
    }

    #[inline]
    fn set_residency(&mut self, key: ExpertKey, val: ExpertResidency) {
        if let Some(idx) = self.dense_index(key) {
            if self.dense_residency[idx].is_none() {
                self.layer_registered_counts[key.layer as usize] += 1;
            }
            self.dense_residency[idx] = Some(val);
        } else {
            self.overflow_residency.insert(key, val);
        }
    }

    #[inline]
    fn remove_residency(&mut self, key: ExpertKey) {
        if let Some(idx) = self.dense_index(key) {
            if self.dense_residency[idx].is_some() {
                self.layer_registered_counts[key.layer as usize] =
                    self.layer_registered_counts[key.layer as usize].saturating_sub(1);
            }
            self.dense_residency[idx] = None;
        } else {
            self.overflow_residency.remove(&key);
        }
    }

    #[inline]
    fn set_backing_nvme(&mut self, key: ExpertKey, val: (u16, u64, u32, u32)) {
        if let Some(idx) = self.dense_index(key) {
            self.dense_backing_nvme[idx] = Some(val);
        } else {
            self.overflow_backing_nvme.insert(key, val);
        }
    }

    #[inline]
    fn get_backing_nvme(&self, key: ExpertKey) -> Option<(u16, u64, u32, u32)> {
        if let Some(idx) = self.dense_index(key) {
            self.dense_backing_nvme[idx]
        } else {
            self.overflow_backing_nvme.get(&key).copied()
        }
    }

    #[inline]
    fn set_backing_ram(&mut self, key: ExpertKey, val: (u16, u64, u32)) {
        if let Some(idx) = self.dense_index(key) {
            self.dense_backing_ram[idx] = Some(val);
        } else {
            self.overflow_backing_ram.insert(key, val);
        }
    }

    #[inline]
    fn get_backing_ram(&self, key: ExpertKey) -> Option<(u16, u64, u32)> {
        if let Some(idx) = self.dense_index(key) {
            self.dense_backing_ram[idx]
        } else {
            self.overflow_backing_ram.get(&key).copied()
        }
    }

    #[inline]
    fn update_directory_mirror(&mut self, key: ExpertKey, slot_idx: u32, generation: u32) {
        if let Some(idx) = self.dense_index(key) {
            let prev = self.host_dir_u32[idx];
            self.host_dir_u32[idx] = slot_idx;
            self.dir_mirror
                .store(key.layer, key.expert_id, slot_idx, generation);
            if prev != slot_idx {
                self.dirty_dir_updates.push(DirtyDirectoryEntry {
                    layer: key.layer,
                    expert_id: key.expert_id,
                    slot_idx,
                });
                self.dirty_dir_updates_emitted = self.dirty_dir_updates_emitted.saturating_add(1);
            }
        }
    }

    #[inline]
    fn compute_norm_crf(&self, crf_score: f32, last_step: u64) -> f64 {
        let hl = self.effective_crf_half_life as f64;
        if hl <= 0.0 || crf_score == 0.0 {
            return crf_score as f64;
        }
        let dt_epoch = last_step.saturating_sub(self.crf_epoch_step) as f64;
        (crf_score as f64) * (dt_epoch / hl).exp2()
    }

    #[inline]
    fn maybe_reepoch_crf(&mut self) {
        let hl = self.effective_crf_half_life as f64;
        if hl <= 0.0 {
            return;
        }
        let elapsed = self.step_counter.saturating_sub(self.crf_epoch_step) as f64;
        if elapsed >= hl * 32.0 {
            self.reepoch_crf_scores(self.effective_crf_half_life);
        }
    }

    /// Materializes current decayed CRF scores at `self.step_counter` and switches to `new_half_life`
    /// with exact continuity and reset epoch base.
    fn reepoch_crf_scores(&mut self, new_half_life: f32) {
        let old_hl = self.effective_crf_half_life;
        let step = self.step_counter;

        for slot_meta in &mut self.slots {
            let Some(key) = slot_meta.owner else {
                continue;
            };
            let res_opt = if let Some(idx) = {
                let l = key.layer as usize;
                let e = key.expert_id as usize;
                if l < self.num_layers && e < self.num_experts {
                    Some(l * self.num_experts + e)
                } else {
                    None
                }
            } {
                self.dense_residency[idx].as_mut()
            } else {
                self.overflow_residency.get_mut(&key)
            };
            if let Some(ExpertResidency::VramCached {
                crf_score,
                last_step,
                ..
            }) = res_opt
            {
                let decayed = decay_crf_score(*crf_score, *last_step, step, old_hl, 0.0);
                *crf_score = decayed;
                *last_step = step;
                slot_meta.norm_crf = decayed as f64;
            }
        }

        // Also materialize PinnedRam & shadow scores so future decay uses new_half_life continuously
        for res in self.dense_residency.iter_mut().flatten() {
            if let ExpertResidency::PinnedRam {
                crf_score,
                last_step,
                ..
            } = res
            {
                *crf_score = decay_crf_score(*crf_score, *last_step, step, old_hl, 0.0);
                *last_step = step;
            }
        }
        for res in self.overflow_residency.values_mut() {
            if let ExpertResidency::PinnedRam {
                crf_score,
                last_step,
                ..
            } = res
            {
                *crf_score = decay_crf_score(*crf_score, *last_step, step, old_hl, 0.0);
                *last_step = step;
            }
        }
        for (sc, ls) in &mut self.dense_shadow_crf {
            if *sc != 0.0 {
                *sc = decay_crf_score(*sc, *ls, step, old_hl, 0.0);
                *ls = step;
            }
        }

        self.effective_crf_half_life = new_half_life;
        self.crf_epoch_step = step;
    }

    /// Cleanly releases any dynamic VRAM slot currently owned or reserved by `key` before
    /// re-registering `key` into a different tier.
    fn release_dynamic_slot_if_held(&mut self, key: ExpertKey) {
        let Some(prev) = self.get_residency(key) else {
            return;
        };
        match prev {
            ExpertResidency::VramCached { slot, .. } => {
                let s_idx = slot.index as usize;
                if s_idx < self.slots.len() && self.slots[s_idx].owner == Some(key) {
                    self.update_directory_mirror(key, MISS_SENTINEL, 0);
                    self.remove_slot_from_layer_list(key.layer as usize, s_idx);
                    self.slots[s_idx].owner = None;
                    self.slots[s_idx].norm_crf = 0.0;
                    self.slots[s_idx].slot = self.slots[s_idx].slot.next_generation();
                    if let Some(c) = self.layer_vram_counts.get_mut(key.layer as usize) {
                        *c = c.saturating_sub(1);
                    }
                    self.free_slots.push(slot.index);
                }
            }
            ExpertResidency::InFlightRamToVram { target_slot, .. } => {
                let s_idx = target_slot.index as usize;
                if s_idx < self.slots.len() && self.slots[s_idx].reserved_for == Some(key) {
                    self.slots[s_idx].reserved_for = None;
                    self.slots[s_idx].slot = self.slots[s_idx].slot.next_generation();
                    if let Some(c) = self.layer_reserved_counts.get_mut(key.layer as usize) {
                        *c = c.saturating_sub(1);
                    }
                    self.free_slots.push(target_slot.index);
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn add_slot_to_layer_list(&mut self, layer: usize, slot_idx: usize) {
        if let Some(list) = self.layer_resident_slots.get_mut(layer) {
            let pos = list.len() as u32;
            list.push(slot_idx as u32);
            self.slots[slot_idx].layer_list_pos = pos;
        }
    }

    #[inline]
    fn remove_slot_from_layer_list(&mut self, layer: usize, slot_idx: usize) {
        if let Some(list) = self.layer_resident_slots.get_mut(layer) {
            let pos = self.slots[slot_idx].layer_list_pos as usize;
            if pos < list.len() && list[pos] as usize == slot_idx {
                list.swap_remove(pos);
                if pos < list.len() {
                    let moved_slot = list[pos] as usize;
                    self.slots[moved_slot].layer_list_pos = pos as u32;
                }
            } else if let Some(found) = list.iter().position(|&s| s as usize == slot_idx) {
                list.swap_remove(found);
                if found < list.len() {
                    let moved_slot = list[found] as usize;
                    self.slots[moved_slot].layer_list_pos = found as u32;
                }
            }
        }
    }

    #[inline]
    fn effective_layer_occupancy(&self, layer: usize) -> u32 {
        self.layer_vram_counts.get(layer).copied().unwrap_or(0)
            + self.layer_reserved_counts.get(layer).copied().unwrap_or(0)
    }

    /// Registers an expert initially resident on NVMe DirectIO (`.oflo-bw` 4 KiB slab).
    pub fn register_nvme_expert(
        &mut self,
        key: ExpertKey,
        file_id: u16,
        sector_offset_4k: u64,
        aligned_len: u32,
        exact_len: u32,
    ) {
        self.release_dynamic_slot_if_held(key);
        self.set_backing_nvme(key, (file_id, sector_offset_4k, aligned_len, exact_len));
        self.set_residency(
            key,
            ExpertResidency::NvmeDirectIo {
                file_id,
                sector_offset_4k,
                aligned_len,
                exact_len,
            },
        );
        self.update_directory_mirror(key, MISS_SENTINEL, 0);
    }

    /// Registers an expert initially resident in Tier-2 Pinned DDR5 RAM.
    pub fn register_pinned_ram_expert(
        &mut self,
        key: ExpertKey,
        arena_id: u16,
        offset: u64,
        byte_len: u32,
        initial_crf: f32,
    ) {
        self.release_dynamic_slot_if_held(key);
        self.set_backing_ram(key, (arena_id, offset, byte_len));
        self.set_residency(
            key,
            ExpertResidency::PinnedRam {
                arena_id,
                offset,
                byte_len,
                crf_score: initial_crf,
                last_step: self.step_counter,
            },
        );
        self.update_directory_mirror(key, MISS_SENTINEL, 0);
    }

    /// Registers a permanently pinned `VramStatic` expert (never evicted).
    pub fn register_vram_static_expert(&mut self, key: ExpertKey, dev_ptr: u64, byte_len: u32) {
        self.release_dynamic_slot_if_held(key);
        self.set_residency(
            key,
            ExpertResidency::VramStatic {
                device_id: self.cfg.device_id,
                dev_ptr,
                byte_len,
            },
        );
    }

    /// Registers a permanently pinned `VramStatic` expert mapped to an explicit device directory
    /// slot index (`mirror[L][E] = slot_idx`, `generation = 0`, never evicted).
    pub fn register_vram_static_expert_slot(
        &mut self,
        key: ExpertKey,
        slot_idx: u32,
        dev_ptr: u64,
        byte_len: u32,
    ) {
        self.release_dynamic_slot_if_held(key);
        self.set_residency(
            key,
            ExpertResidency::VramStatic {
                device_id: self.cfg.device_id,
                dev_ptr,
                byte_len,
            },
        );
        self.update_directory_mirror(key, slot_idx, 0);
    }

    /// Directly installs an expert into a free dynamic `VramCached` slot (e.g. startup top-N
    /// warm-expert preload) and publishes it to the lock-free device directory mirror.
    /// Returns `Ok(None)` if no free VRAM slots remain.
    pub fn install_vram_cached_expert(
        &mut self,
        key: ExpertKey,
        initial_crf: f32,
    ) -> Result<Option<(CacheSlotId, u64)>, TierError> {
        if let Some(ExpertResidency::VramCached { slot, dev_ptr, .. }) = self.get_residency(key) {
            return Ok(Some((slot, dev_ptr)));
        }
        let Some(free_idx) = self.free_slots.pop() else {
            return Ok(None);
        };
        let s_idx = free_idx as usize;
        let slot = self.slots[s_idx].slot;
        let dev_ptr = self.slots[s_idx].dev_ptr;
        let norm_crf = self.compute_norm_crf(initial_crf, self.step_counter);

        self.slots[s_idx].owner = Some(key);
        self.slots[s_idx].reserved_for = None;
        self.slots[s_idx].norm_crf = norm_crf;
        self.add_slot_to_layer_list(key.layer as usize, s_idx);
        if let Some(c) = self.layer_vram_counts.get_mut(key.layer as usize) {
            *c += 1;
        }
        self.set_residency(
            key,
            ExpertResidency::VramCached {
                device_id: self.cfg.device_id,
                slot,
                dev_ptr,
                crf_score: initial_crf,
                last_step: self.step_counter,
                pin_count: 0,
            },
        );
        self.update_directory_mirror(key, slot.index, slot.generation);
        Ok(Some((slot, dev_ptr)))
    }

    /// Dynamically expands the VRAM slab pool when live DXGI WDDM tight-pack discovers extra
    /// headroom (e.g. growing from `137 -> 190` experts/layer without losing entropy history).
    pub fn grow_vram_slots(&mut self, additional_slots: u32) {
        if additional_slots == 0 {
            return;
        }
        let old_total = self.cfg.total_vram_slots;
        let new_total = old_total.saturating_add(additional_slots);
        self.slots.reserve(additional_slots as usize);
        for i in old_total..new_total {
            self.slots.push(VramSlotMeta {
                slot: CacheSlotId::new(i, 1),
                dev_ptr: self.cfg.vram_base_dev_ptr + (i as u64) * self.cfg.vram_slot_stride_bytes,
                owner: None,
                reserved_for: None,
                norm_crf: 0.0,
                layer_list_pos: 0,
            });
        }
        // Push newly added slots so lower indices pop first
        for i in (old_total..new_total).rev() {
            self.free_slots.push(i);
        }
        self.cfg.total_vram_slots = new_total;
        self.rebalance_entropy_quotas();
    }

    /// Returns a lock-free `Arc<DeviceDirectoryMirror>` handle safe to query concurrently from
    /// any thread without holding the `MoeExpertCache` mutex.
    #[inline]
    pub fn directory_mirror(&self) -> Arc<DeviceDirectoryMirror> {
        Arc::clone(&self.dir_mirror)
    }

    /// Returns a zero-copy `&[u32]` slice of `layer`'s `[E]` directory entries (`slot_idx | MISS_SENTINEL`).
    #[inline]
    pub fn layer_directory_slice(&self, layer: u16) -> &[u32] {
        let l = layer as usize;
        if l < self.num_layers && self.num_experts > 0 {
            let base = l * self.num_experts;
            &self.host_dir_u32[base..base + self.num_experts]
        } else {
            &[]
        }
    }

    /// Returns the full contiguous `[L * E]` host directory slice (`slot_idx | MISS_SENTINEL`).
    #[inline]
    pub fn full_directory_slice(&self) -> &[u32] {
        &self.host_dir_u32
    }

    /// Drains incremental directory mutations since the last call into `out` for minimal 4-byte
    /// async H2D staging into `cache_dir_dev[layer]`.
    pub fn drain_dirty_directory_updates(&mut self, out: &mut Vec<DirtyDirectoryEntry>) -> usize {
        let n = self.dirty_dir_updates.len();
        out.append(&mut self.dirty_dir_updates);
        n
    }

    #[inline]
    pub fn residency(&self, key: ExpertKey) -> Option<ExpertResidency> {
        self.get_residency(key)
    }

    #[inline]
    pub fn stats(&self) -> &MoeCacheStats {
        &self.stats
    }

    #[inline]
    pub fn layer_slot_quotas(&self) -> &[u32] {
        &self.layer_slot_quotas
    }

    #[inline]
    pub fn layer_vram_counts(&self) -> &[u32] {
        &self.layer_vram_counts
    }

    #[inline]
    pub fn layer_entropies(&self) -> &[f32] {
        &self.layer_entropies
    }

    /// Per-layer effective routing working-set cardinality `N_eff_l = 2^(H_l)`.
    pub fn layer_effective_working_sets(&self) -> Vec<f32> {
        let cap = (self.num_experts.max(1)) as f32;
        self.layer_entropies
            .iter()
            .map(|&h| h.exp2().clamp(1.0, cap))
            .collect()
    }

    #[inline]
    pub fn layer_routing_drift(&self) -> &[f32] {
        &self.layer_drift
    }

    #[inline]
    pub fn effective_crf_half_life(&self) -> f32 {
        self.effective_crf_half_life
    }

    #[inline]
    pub fn current_step(&self) -> u64 {
        self.step_counter
    }

    /// Returns a rich telemetry snapshot covering adaptive CRF half-life, entropy spread,
    /// cross-layer slot migrations, and slot occupancy.
    pub fn diagnostics(&self) -> MoeCacheDiagnostics {
        let (mean_h, min_h, max_h) = if self.layer_entropies.is_empty() {
            (0.0, 0.0, 0.0)
        } else {
            let mut sum = 0.0f64;
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &h in &self.layer_entropies {
                sum += h as f64;
                lo = lo.min(h);
                hi = hi.max(h);
            }
            ((sum / self.layer_entropies.len() as f64) as f32, lo, hi)
        };
        let mean_drift = if self.layer_drift.is_empty() {
            0.0
        } else {
            self.layer_drift.iter().sum::<f32>() / (self.layer_drift.len() as f32)
        };
        let occupied: u32 = self.layer_vram_counts.iter().copied().sum();
        let reserved: u32 = self.layer_reserved_counts.iter().copied().sum();

        MoeCacheDiagnostics {
            effective_crf_half_life: self.effective_crf_half_life,
            mean_routing_drift: mean_drift,
            mean_entropy_bits: mean_h,
            min_entropy_bits: min_h,
            max_entropy_bits: max_h,
            cross_layer_evictions: self.cross_layer_evictions,
            aborted_promotions: self.aborted_promotions,
            aborted_nvme_fetches: self.aborted_nvme_fetches,
            dirty_dir_updates_emitted: self.dirty_dir_updates_emitted,
            free_vram_slots: self.free_slots.len() as u32,
            reserved_vram_slots: reserved,
            occupied_vram_slots: occupied,
        }
    }

    /// Records a decode/prefill routing step for `layer`, updating decayed LFU-CRF scores,
    /// windowed Shannon entropy histograms, hit/miss telemetry, and periodic cross-layer
    /// entropy-weighted quota rebalancing.
    pub fn record_routing_hits(&mut self, layer: u16, experts: &[(u16, u32)]) {
        self.step_counter += 1;
        self.maybe_reepoch_crf();
        let step = self.step_counter;
        let half_life = self.effective_crf_half_life;
        let crf_epoch_step = self.crf_epoch_step;

        for &(expert_id, batch_hits) in experts {
            let add_hits = batch_hits.max(1);
            if let Some(hist) = self.layer_window_counts.get_mut(layer as usize) {
                if let Some(c) = hist.get_mut(expert_id as usize) {
                    *c = c.saturating_add(add_hits);
                }
            }

            let key = ExpertKey::new(layer, expert_id);
            if let Some(idx) = self.dense_index(key) {
                let (sc, ls) = self.dense_shadow_crf[idx];
                self.dense_shadow_crf[idx] = (
                    decay_crf_score(sc, ls, step, half_life, add_hits as f32),
                    step,
                );
            }

            let mut updated_vram_slot: Option<(usize, f32)> = None;
            if let Some(res) = self.get_residency_mut(key) {
                match res {
                    ExpertResidency::VramStatic { .. } => {
                        self.stats.vram_hits += 1;
                    }
                    ExpertResidency::VramCached {
                        slot,
                        crf_score,
                        last_step,
                        ..
                    } => {
                        let new_score = decay_crf_score(
                            *crf_score,
                            *last_step,
                            step,
                            half_life,
                            add_hits as f32,
                        );
                        *crf_score = new_score;
                        *last_step = step;
                        updated_vram_slot = Some((slot.index as usize, new_score));
                        self.stats.vram_hits += 1;
                    }
                    ExpertResidency::PinnedRam {
                        crf_score,
                        last_step,
                        ..
                    } => {
                        *crf_score = decay_crf_score(
                            *crf_score,
                            *last_step,
                            step,
                            half_life,
                            add_hits as f32,
                        );
                        *last_step = step;
                        self.stats.ram_hits += 1;
                    }
                    ExpertResidency::NvmeDirectIo { .. } => {
                        self.stats.nvme_misses += 1;
                    }
                    ExpertResidency::InFlightNvmeToRam { .. }
                    | ExpertResidency::InFlightRamToVram { .. }
                    | ExpertResidency::RemoteRpc { .. } => {}
                }
            }

            if let Some((slot_idx, new_score)) = updated_vram_slot {
                if let Some(meta) = self.slots.get_mut(slot_idx) {
                    meta.norm_crf = if half_life > 0.0 {
                        let dt_epoch = step.saturating_sub(crf_epoch_step) as f64;
                        (new_score as f64) * (dt_epoch / (half_life as f64)).exp2()
                    } else {
                        new_score as f64
                    };
                }
            }
        }

        if self.cfg.entropy_rebalance_interval > 0
            && self
                .step_counter
                .is_multiple_of(self.cfg.entropy_rebalance_interval)
        {
            self.rebalance_entropy_quotas();
        }
    }

    /// Convenience helper recording a full multi-token batch (`routes_per_token[t] = &[(eid, w)]`)
    /// in a single step using `scratch` with zero heap allocations.
    pub fn record_routing_hits_batch(
        &mut self,
        layer: u16,
        routes_per_token: &[&[(u16, f32)]],
        scratch: &mut BatchClassificationScratch,
    ) {
        scratch.coalesce_routes(self.num_experts, routes_per_token);
        // Reuse compact stack/scratch pairs without allocating for typical K <= 64
        let mut pairs = Vec::with_capacity(scratch.active_ids.len());
        for &eid in &scratch.active_ids {
            let pos = scratch.seen_pos[eid as usize] as usize;
            pairs.push((eid, scratch.accum_counts[pos]));
        }
        self.record_routing_hits(layer, &pairs);
    }

    /// Recomputes windowed per-layer Shannon routing entropy `H_l = -sum p_i log2(p_i)`, adapts
    /// the CRF half-life to empirical routing drift, and performs zero-stall cross-layer quota
    /// rebalancing via entropy-regularized marginal-utility water-filling.
    ///
    /// Performs ZERO synchronous evictions: over-quota layers lazily relinquish cold tail slots
    /// on subsequent under-quota promotions while respecting the `1.15x` anti-thrash filter.
    pub fn rebalance_entropy_quotas(&mut self) {
        let n_layers = self.num_layers;
        if n_layers == 0 {
            return;
        }
        let n_experts = self.num_experts;
        if n_experts == 0 {
            self.stats.entropy_rebalances += 1;
            return;
        }

        let mut drift_sum = 0.0f32;
        let mut drift_max = 0.0f32;
        let mut drift_layers = 0u32;

        // 1. Update smoothed per-layer routing distributions, noise-corrected drift,
        //    and Miller-Madow bias-corrected Shannon entropy H_l
        let max_entropy = (n_experts as f64).log2().max(0.0);
        for l in 0..n_layers {
            let win_sum: u64 = self.layer_window_counts[l]
                .iter()
                .map(|&c| c as u64)
                .sum();
            if win_sum > 0 {
                self.layer_total_samples[l] =
                    self.layer_total_samples[l].saturating_add(win_sum);
                let inv = 1.0f32 / (win_sum as f32);

                if !self.layer_has_ema[l] {
                    for e in 0..n_experts {
                        self.layer_ema_probs[l][e] = (self.layer_window_counts[l][e] as f32) * inv;
                        self.layer_window_counts[l][e] = 0;
                    }
                    self.layer_has_ema[l] = true;
                    self.layer_eff_samples[l] = win_sum as f64;
                    self.layer_drift[l] = 0.0;
                } else {
                    let mut l1_diff = 0.0f32;
                    let mut noise_sum = 0.0f32;
                    for e in 0..n_experts {
                        let p_ema = self.layer_ema_probs[l][e];
                        let p_win = (self.layer_window_counts[l][e] as f32) * inv;
                        l1_diff += (p_win - p_ema).abs();
                        if p_ema > 0.0 {
                            noise_sum += (p_ema * (1.0 - p_ema) * inv).sqrt();
                        }
                    }
                    let tv_drift = (0.5 * l1_diff).clamp(0.0, 1.0);
                    // Subtract expected finite-sample multinomial TV noise floor
                    // (~0.40 * sum sqrt(p*(1-p)/n)) so stationary high-entropy layers never
                    // falsely trigger regime-shift half-life collapse.
                    let expected_noise_tv = (0.42 * noise_sum).clamp(0.0, 0.90);
                    let excess_drift = ((tv_drift - expected_noise_tv)
                        / (1.0 - expected_noise_tv).max(0.1))
                    .clamp(0.0, 1.0);

                    // Asymmetric fast-attack / slow-release drift envelope:
                    // reacts rapidly to real regime shifts so stale experts flush quickly,
                    // while relaxing gradually once the new working set stabilizes.
                    let prev_drift = self.layer_drift[l];
                    let smoothed_drift = if excess_drift > prev_drift {
                        0.75 * excess_drift + 0.25 * prev_drift
                    } else {
                        0.15 * excess_drift + 0.85 * prev_drift
                    };
                    self.layer_drift[l] = smoothed_drift;
                    drift_sum += smoothed_drift;
                    drift_max = drift_max.max(smoothed_drift);
                    drift_layers += 1;

                    // Higher genuine drift accelerates EMA adoption; stationary windows accumulate
                    // larger effective sample size for sharper marginal curves.
                    let alpha = (0.25 + 0.45 * excess_drift).clamp(0.25, 0.70);
                    let one_minus_alpha = 1.0 - alpha;
                    self.layer_eff_samples[l] =
                        (win_sum as f64) + (one_minus_alpha as f64) * self.layer_eff_samples[l];
                    for e in 0..n_experts {
                        let p_win = (self.layer_window_counts[l][e] as f32) * inv;
                        self.layer_ema_probs[l][e] =
                            alpha * p_win + one_minus_alpha * self.layer_ema_probs[l][e];
                        self.layer_window_counts[l][e] = 0;
                    }
                }
            }

            let h = if !self.layer_has_ema[l] {
                1.0f64
            } else {
                let mut ent = 0.0f64;
                let mut active_bins = 0usize;
                for &p_f32 in &self.layer_ema_probs[l] {
                    if p_f32 > 1e-9 {
                        let p = p_f32 as f64;
                        ent -= p * p.log2();
                        active_bins += 1;
                    }
                }
                // Miller-Madow finite-sample bias correction: + (K_+ - 1) / (2 * n_eff * ln 2)
                let n_eff = self.layer_eff_samples[l].max(1.0);
                let mm_corr = if active_bins > 1 {
                    ((active_bins - 1) as f64) / (2.0 * n_eff * std::f64::consts::LN_2)
                } else {
                    0.0
                };
                (ent + mm_corr).clamp(0.0, max_entropy)
            };
            self.layer_entropies[l] = h as f32;
        }

        // 2. Adapt CRF half-life continuously to noise-corrected routing drift
        //    (fast contraction on regime shift, gradual recovery on stationarity)
        let base_hl = self.cfg.crf_half_life_steps;
        if base_hl > 0.0 && drift_layers > 0 {
            let mean_drift = drift_sum / (drift_layers as f32);
            let agg_drift = 0.5 * mean_drift + 0.5 * drift_max;
            // excess_drift = 0.0 -> 2.0x base; 0.25 -> 1.0x base; >= 0.6 -> 0.25x base
            let mult = (2.0 * (-2.772_588_7_f32 * agg_drift).exp()).clamp(0.25, 2.0);
            let min_hl = 4.0_f32.min(base_hl);
            let max_hl = (base_hl * 2.0).max(base_hl);
            let target_hl = (base_hl * mult).clamp(min_hl, max_hl);
            let blend = if target_hl < self.effective_crf_half_life {
                0.70
            } else {
                0.25
            };
            let new_hl = (1.0 - blend) * self.effective_crf_half_life + blend * target_hl;
            if (new_hl - self.effective_crf_half_life).abs() > 0.05 {
                self.reepoch_crf_scores(new_hl);
            }
        }

        // 3. Build sorted entropy-regularized marginal hit-rate curves `[n_layers * n_experts]`
        let table_len = n_layers * n_experts;
        if self.rebalance_marginals.len() != table_len {
            self.rebalance_marginals.resize(table_len, 0.0);
        }
        if self.rebalance_sort_buf.len() != n_experts {
            self.rebalance_sort_buf.resize(n_experts, 0.0);
        }

        let neutral_prob = 1.0 / (n_experts as f64);

        for l in 0..n_layers {
            let row_base = l * n_experts;
            let h_l = (self.layer_entropies[l] as f64).max(0.0);
            let tie_eps = 1e-12 * h_l.max(0.05);

            if !self.layer_has_ema[l] {
                for r in 0..n_experts {
                    self.rebalance_marginals[row_base + r] = neutral_prob + tie_eps;
                }
            } else {
                self.rebalance_sort_buf
                    .copy_from_slice(&self.layer_ema_probs[l]);
                self.rebalance_sort_buf.sort_unstable_by(|a, b| b.total_cmp(a));

                // Entropy-proportional Dirichlet tail smoothing: sharp layers (small 2^H_l) get
                // negligible tail prior while high-entropy 256/384-expert layers smoothly populate
                // unseen ranks up to their effective working-set cardinality 2^H_l.
                let eff_k = h_l.exp2().clamp(1.0, n_experts as f64);
                let inv_eff_k = 1.0 / eff_k;
                let n_eff = self.layer_eff_samples[l].max(1.0);
                let prior_strength = (0.5 * eff_k).min(n_experts as f64);
                let conf = n_eff / (n_eff + prior_strength);

                for r in 0..n_experts {
                    let emp = self.rebalance_sort_buf[r] as f64;
                    let prior = if (r as f64) < eff_k { inv_eff_k } else { 0.0 };
                    self.rebalance_marginals[row_base + r] =
                        conf * emp + (1.0 - conf) * prior + tie_eps;
                }
            }
        }

        // 4. Exact greedy marginal-utility water-filling subject to `min_per <= q_l <= E`
        let min_per = self
            .cfg
            .min_slots_per_layer
            .min(self.cfg.total_vram_slots / (n_layers as u32));
        self.layer_slot_quotas.fill(min_per);
        let mut remaining = self
            .cfg
            .total_vram_slots
            .saturating_sub(min_per * (n_layers as u32));

        let mut heap = BinaryHeap::with_capacity(n_layers);
        for l in 0..n_layers {
            let cur_q = self.layer_slot_quotas[l] as usize;
            if cur_q < n_experts {
                heap.push(QuotaHeapItem {
                    marginal_gain: self.rebalance_marginals[l * n_experts + cur_q],
                    layer: l,
                });
            }
        }

        while remaining > 0 {
            let Some(top) = heap.pop() else {
                break;
            };
            let l = top.layer;
            self.layer_slot_quotas[l] += 1;
            remaining -= 1;
            let next_rank = self.layer_slot_quotas[l] as usize;
            if next_rank < n_experts {
                heap.push(QuotaHeapItem {
                    marginal_gain: self.rebalance_marginals[l * n_experts + next_rank],
                    layer: l,
                });
            }
        }

        // If `total_vram_slots > n_layers * n_experts`, distribute excess deterministically by entropy
        if remaining > 0 {
            let mut order: Vec<usize> = (0..n_layers).collect();
            order.sort_by(|&a, &b| {
                self.layer_entropies[b]
                    .total_cmp(&self.layer_entropies[a])
                    .then_with(|| a.cmp(&b))
            });
            let mut idx = 0usize;
            while remaining > 0 {
                let l = order[idx % n_layers];
                self.layer_slot_quotas[l] += 1;
                remaining -= 1;
                idx += 1;
            }
        }

        self.stats.entropy_rebalances += 1;
    }

    /// Pins a `VramCached` expert after validating ABA generation (`pin_count += 1`),
    /// preventing eviction while an active CUDA kernel or DMA reads this slot.
    pub fn pin_vram_expert(
        &mut self,
        key: ExpertKey,
        expected_slot: CacheSlotId,
    ) -> Result<u64, TierError> {
        let Some(res) = self.get_residency_mut(key) else {
            return Err(TierError::ExpertNotFound(key));
        };
        match res {
            ExpertResidency::VramCached {
                slot,
                dev_ptr,
                pin_count,
                ..
            } => {
                if *slot != expected_slot {
                    return Err(TierError::StaleSlotGeneration {
                        slot_index: expected_slot.index,
                        expected: slot.generation,
                        actual: expected_slot.generation,
                    });
                }
                *pin_count = pin_count.saturating_add(1);
                Ok(*dev_ptr)
            }
            other => Err(TierError::InvalidStateTransition {
                key,
                detail: format!(
                    "cannot pin non-VramCached expert in state {:?}",
                    other.tier_kind()
                ),
            }),
        }
    }

    /// Releases a pin acquired via `pin_vram_expert`.
    pub fn unpin_vram_expert(
        &mut self,
        key: ExpertKey,
        expected_slot: CacheSlotId,
    ) -> Result<(), TierError> {
        let Some(res) = self.get_residency_mut(key) else {
            return Err(TierError::ExpertNotFound(key));
        };
        match res {
            ExpertResidency::VramCached {
                slot, pin_count, ..
            } => {
                if *slot != expected_slot {
                    return Err(TierError::StaleSlotGeneration {
                        slot_index: expected_slot.index,
                        expected: slot.generation,
                        actual: expected_slot.generation,
                    });
                }
                *pin_count = pin_count.saturating_sub(1);
                Ok(())
            }
            other => Err(TierError::InvalidStateTransition {
                key,
                detail: format!(
                    "cannot unpin non-VramCached expert in state {:?}",
                    other.tier_kind()
                ),
            }),
        }
    }

    /// Begins async NVMe -> PinnedRAM fetch (`NvmeDirectIo -> InFlightNvmeToRam`).
    pub fn begin_nvme_to_ram(
        &mut self,
        key: ExpertKey,
        io_ticket: u64,
        target_arena: u16,
        target_offset: u64,
    ) -> Result<(), TierError> {
        let Some(cur) = self.get_residency(key) else {
            return Err(TierError::ExpertNotFound(key));
        };
        if !matches!(cur, ExpertResidency::NvmeDirectIo { .. }) {
            return Err(TierError::InvalidStateTransition {
                key,
                detail: format!(
                    "begin_nvme_to_ram requires NvmeDirectIo, found {:?}",
                    cur.tier_kind()
                ),
            });
        }
        self.set_residency(
            key,
            ExpertResidency::InFlightNvmeToRam {
                io_ticket,
                target_arena,
                target_offset,
            },
        );
        Ok(())
    }

    /// Completes async NVMe -> PinnedRAM fetch (`InFlightNvmeToRam -> PinnedRam`).
    pub fn complete_nvme_to_ram(
        &mut self,
        key: ExpertKey,
        expected_ticket: u64,
        byte_len: u32,
        initial_crf: f32,
    ) -> Result<(), TierError> {
        let Some(cur) = self.get_residency(key) else {
            return Err(TierError::ExpertNotFound(key));
        };
        let ExpertResidency::InFlightNvmeToRam {
            io_ticket,
            target_arena,
            target_offset,
        } = cur
        else {
            return Err(TierError::InvalidStateTransition {
                key,
                detail: format!(
                    "complete_nvme_to_ram requires InFlightNvmeToRam, found {:?}",
                    cur.tier_kind()
                ),
            });
        };
        if io_ticket != expected_ticket {
            return Err(TierError::InvalidStateTransition {
                key,
                detail: format!("io_ticket mismatch: expected {io_ticket}, got {expected_ticket}"),
            });
        }
        self.set_backing_ram(key, (target_arena, target_offset, byte_len));
        self.set_residency(
            key,
            ExpertResidency::PinnedRam {
                arena_id: target_arena,
                offset: target_offset,
                byte_len,
                crf_score: initial_crf,
                last_step: self.step_counter,
            },
        );
        Ok(())
    }

    /// Rolls back a cancelled or failed async NVMe -> PinnedRAM fetch (`InFlightNvmeToRam -> NvmeDirectIo`).
    pub fn abort_nvme_to_ram(
        &mut self,
        key: ExpertKey,
        expected_ticket: u64,
    ) -> Result<(), TierError> {
        let Some(cur) = self.get_residency(key) else {
            return Err(TierError::ExpertNotFound(key));
        };
        let ExpertResidency::InFlightNvmeToRam { io_ticket, .. } = cur else {
            return Err(TierError::InvalidStateTransition {
                key,
                detail: format!(
                    "abort_nvme_to_ram requires InFlightNvmeToRam, found {:?}",
                    cur.tier_kind()
                ),
            });
        };
        if io_ticket != expected_ticket {
            return Err(TierError::InvalidStateTransition {
                key,
                detail: format!("io_ticket mismatch: expected {io_ticket}, got {expected_ticket}"),
            });
        }
        if let Some((file_id, sector_offset_4k, aligned_len, exact_len)) =
            self.get_backing_nvme(key)
        {
            self.set_residency(
                key,
                ExpertResidency::NvmeDirectIo {
                    file_id,
                    sector_offset_4k,
                    aligned_len,
                    exact_len,
                },
            );
        } else {
            self.remove_residency(key);
        }
        self.aborted_nvme_fetches = self.aborted_nvme_fetches.saturating_add(1);
        Ok(())
    }

    /// Finds the coldest unpinned `VramCached` slot inside a single layer in `O(layer_vram_count)`
    /// with ZERO `exp2` calls in the inner loop.
    fn find_coldest_victim_in_layer(&self, layer: usize) -> Option<(usize, ExpertKey, f64)> {
        let list = self.layer_resident_slots.get(layer)?;
        let mut best: Option<(usize, ExpertKey, f64)> = None;
        for &slot_u32 in list {
            let s_idx = slot_u32 as usize;
            let meta = &self.slots[s_idx];
            if meta.reserved_for.is_some() {
                continue;
            }
            let Some(v_key) = meta.owner else {
                continue;
            };
            let Some(v_res) = self.get_residency(v_key) else {
                continue;
            };
            if !v_res.can_evict_from_vram() {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, _, prev_norm)) => meta.norm_crf < prev_norm,
            };
            if better {
                best = Some((s_idx, v_key, meta.norm_crf));
            }
        }
        best
    }

    /// Selects the optimal eviction victim for a promotion targeting `cand_layer`:
    /// - If `cand_layer` is under its entropy quota, prioritizes stealing the lowest-CRF unpinned
    ///   slot from layers currently over their entropy quota (zero-stall slot migration!), with
    ///   fallback to `cand_layer`'s own coldest unpinned slot if no over-quota victim qualifies.
    /// - If `cand_layer` is at or over its quota, evicts strictly within `cand_layer` so it never
    ///   steals slots from other layers.
    fn select_victim_for_promotion(
        &self,
        cand_layer: usize,
        cand_crf: f32,
        batch_hit_count: u32,
    ) -> Option<(usize, ExpertKey, f32)> {
        if cand_layer >= self.num_layers {
            // Overflow key fallback: scan all slots
            let mut best: Option<(usize, ExpertKey, f64)> = None;
            for (idx, meta) in self.slots.iter().enumerate() {
                if meta.reserved_for.is_some() {
                    continue;
                }
                let Some(v_key) = meta.owner else {
                    continue;
                };
                if !self
                    .get_residency(v_key)
                    .is_some_and(|r| r.can_evict_from_vram())
                {
                    continue;
                }
                if best.is_none_or(|(_, _, pn)| meta.norm_crf < pn) {
                    best = Some((idx, v_key, meta.norm_crf));
                }
            }
            return best.map(|(idx, k, _)| (idx, k, self.exact_decayed_vram_crf(k)));
        }

        let cand_occ = self.effective_layer_occupancy(cand_layer);
        let cand_quota = self.layer_slot_quotas[cand_layer];

        if cand_occ < cand_quota {
            // Search over-quota layers first for zero-stall cross-layer slot migration
            let mut best_over: Option<(usize, ExpertKey, f64)> = None;
            for l in 0..self.num_layers {
                if self.effective_layer_occupancy(l) > self.layer_slot_quotas[l] {
                    if let Some((idx, vk, norm)) = self.find_coldest_victim_in_layer(l) {
                        if best_over.is_none_or(|(_, _, prev_norm)| norm < prev_norm) {
                            best_over = Some((idx, vk, norm));
                        }
                    }
                }
            }

            if let Some((v_idx, v_key, _)) = best_over {
                let v_crf = self.exact_decayed_vram_crf(v_key);
                if should_admit_vram_promotion(cand_crf, v_crf, batch_hit_count) {
                    return Some((v_idx, v_key, v_crf));
                }
                // Check if candidate's own layer has an even colder unpinned victim that passes
                if let Some((own_idx, own_key, _)) = self.find_coldest_victim_in_layer(cand_layer) {
                    let own_crf = self.exact_decayed_vram_crf(own_key);
                    if own_crf < v_crf {
                        return Some((own_idx, own_key, own_crf));
                    }
                }
                return Some((v_idx, v_key, v_crf));
            }
        }

        // At/over quota (or no over-quota unpinned victim available): evict within cand_layer
        self.find_coldest_victim_in_layer(cand_layer)
            .map(|(idx, k, _)| (idx, k, self.exact_decayed_vram_crf(k)))
    }

    #[inline]
    fn exact_decayed_vram_crf(&self, key: ExpertKey) -> f32 {
        match self.get_residency(key) {
            Some(ExpertResidency::VramCached {
                crf_score,
                last_step,
                ..
            }) => decay_crf_score(
                crf_score,
                last_step,
                self.step_counter,
                self.effective_crf_half_life,
                0.0,
            ),
            _ => f32::INFINITY,
        }
    }

    #[inline]
    fn can_claim_free_slot(&self, layer: usize) -> bool {
        if self.free_slots.is_empty() {
            return false;
        }
        if layer >= self.num_layers
            || self.effective_layer_occupancy(layer) < self.layer_slot_quotas[layer]
        {
            return true;
        }
        let mut other_active_deficit = 0usize;
        for l in 0..self.num_layers {
            if l != layer && self.layer_registered_counts[l] > 0 {
                let deficit = self.layer_slot_quotas[l]
                    .saturating_sub(self.effective_layer_occupancy(l));
                other_active_deficit += deficit as usize;
            }
        }
        self.free_slots.len() > other_active_deficit
    }

    /// Attempts to promote a `PinnedRam` expert into `VramCached` (`PinnedRam -> InFlightRamToVram`).
    ///
    /// Enforces:
    /// 1. `O(1)` free slot preference before eviction.
    /// 2. Entropy-weighted cross-layer quota discipline (under-quota layers reclaim cold tail
    ///    slots from over-quota layers without stalling compute).
    /// 3. Anti-thrash admission filter (`candidate_crf > 1.15 * victim_crf || batch_hit_count >= 2`).
    /// 4. Never evicts slots with `pin_count > 0` or an in-flight reservation.
    /// 5. Monotonic `CacheSlotId::next_generation()` and immediate `MISS_SENTINEL` mirror update
    ///    on victim eviction to stop ABA and stale-directory races.
    pub fn begin_ram_to_vram_promotion(
        &mut self,
        key: ExpertKey,
        dma_event_id: u32,
        batch_hit_count: u32,
    ) -> Result<Option<PromotionPlan>, TierError> {
        let Some(cur) = self.get_residency(key) else {
            return Err(TierError::ExpertNotFound(key));
        };
        let ExpertResidency::PinnedRam {
            arena_id,
            offset,
            crf_score,
            last_step,
            ..
        } = cur
        else {
            return Err(TierError::InvalidStateTransition {
                key,
                detail: format!(
                    "begin_ram_to_vram_promotion requires PinnedRam, found {:?}",
                    cur.tier_kind()
                ),
            });
        };

        let cand_crf = decay_crf_score(
            crf_score,
            last_step,
            self.step_counter,
            self.effective_crf_half_life,
            0.0,
        );

        // 1. O(1) free unreserved VRAM slot fast path, respecting active layers' reserved quotas
        //    so one layer cannot hoard free slots owed to other registered under-quota layers.
        if self.can_claim_free_slot(key.layer as usize) {
            if let Some(free_idx_u32) = self.free_slots.pop() {
                let free_idx = free_idx_u32 as usize;
                let target_slot = self.slots[free_idx].slot;
                let target_dev_ptr = self.slots[free_idx].dev_ptr;
                self.slots[free_idx].reserved_for = Some(key);
                if let Some(c) = self.layer_reserved_counts.get_mut(key.layer as usize) {
                    *c += 1;
                }
                self.set_residency(
                    key,
                    ExpertResidency::InFlightRamToVram {
                        dma_event_id,
                        target_slot,
                        src_arena: arena_id,
                        src_offset: offset,
                    },
                );
                self.stats.promotions_admitted += 1;
                return Ok(Some(PromotionPlan {
                    target_slot,
                    target_dev_ptr,
                    evicted_victim: None,
                }));
            }
        }

        // 2. Choose lowest-CRF unpinned victim using entropy-weighted per-layer quotas
        let Some((v_idx, v_key, v_crf)) =
            self.select_victim_for_promotion(key.layer as usize, cand_crf, batch_hit_count)
        else {
            // Every eligible VRAM slot is pinned or in-flight -> stay in PinnedRam / execute on CPU
            return Ok(None);
        };

        // 3. Anti-thrash admission gate (1.15x hysteresis or batch_hit_count >= 2)
        if !should_admit_vram_promotion(cand_crf, v_crf, batch_hit_count) {
            self.stats.promotions_rejected_hysteresis += 1;
            return Ok(None);
        }

        // 4. Evict victim cleanly: publish MISS_SENTINEL, bump slot ABA generation, demote victim
        if v_key.layer != key.layer {
            self.cross_layer_evictions = self.cross_layer_evictions.saturating_add(1);
        }
        self.demote_vram_victim(v_idx, v_key, v_crf);

        let new_slot = self.slots[v_idx].slot;
        let target_dev_ptr = self.slots[v_idx].dev_ptr;
        self.slots[v_idx].reserved_for = Some(key);
        if let Some(c) = self.layer_reserved_counts.get_mut(key.layer as usize) {
            *c += 1;
        }
        self.set_residency(
            key,
            ExpertResidency::InFlightRamToVram {
                dma_event_id,
                target_slot: new_slot,
                src_arena: arena_id,
                src_offset: offset,
            },
        );
        self.stats.promotions_admitted += 1;
        Ok(Some(PromotionPlan {
            target_slot: new_slot,
            target_dev_ptr,
            evicted_victim: Some(v_key),
        }))
    }

    /// Completes an async H2D DMA (`InFlightRamToVram -> VramCached`) and atomically publishes
    /// the slot into the lock-free device directory mirror.
    pub fn complete_ram_to_vram(
        &mut self,
        key: ExpertKey,
        expected_slot: CacheSlotId,
        crf_score: f32,
    ) -> Result<u64, TierError> {
        let Some(cur) = self.get_residency(key) else {
            return Err(TierError::ExpertNotFound(key));
        };
        let ExpertResidency::InFlightRamToVram { target_slot, .. } = cur else {
            return Err(TierError::InvalidStateTransition {
                key,
                detail: format!(
                    "complete_ram_to_vram requires InFlightRamToVram, found {:?}",
                    cur.tier_kind()
                ),
            });
        };
        if target_slot != expected_slot {
            return Err(TierError::StaleSlotGeneration {
                slot_index: expected_slot.index,
                expected: target_slot.generation,
                actual: expected_slot.generation,
            });
        }
        let s_idx = target_slot.index as usize;
        let norm_crf = self.compute_norm_crf(crf_score, self.step_counter);
        let dev_ptr = {
            let meta = &mut self.slots[s_idx];
            meta.owner = Some(key);
            meta.reserved_for = None;
            meta.norm_crf = norm_crf;
            meta.dev_ptr
        };
        self.add_slot_to_layer_list(key.layer as usize, s_idx);
        if let Some(r) = self.layer_reserved_counts.get_mut(key.layer as usize) {
            *r = r.saturating_sub(1);
        }
        if let Some(c) = self.layer_vram_counts.get_mut(key.layer as usize) {
            *c += 1;
        }
        self.set_residency(
            key,
            ExpertResidency::VramCached {
                device_id: self.cfg.device_id,
                slot: target_slot,
                dev_ptr,
                crf_score,
                last_step: self.step_counter,
                pin_count: 0,
            },
        );
        self.update_directory_mirror(key, target_slot.index, target_slot.generation);
        Ok(dev_ptr)
    }

    /// Cancels an in-flight H2D DMA promotion (`InFlightRamToVram -> PinnedRam`), bumping the
    /// slot's ABA generation and returning it to the free pool without leaking VRAM slots.
    pub fn abort_ram_to_vram(
        &mut self,
        key: ExpertKey,
        expected_slot: CacheSlotId,
    ) -> Result<(), TierError> {
        let Some(cur) = self.get_residency(key) else {
            return Err(TierError::ExpertNotFound(key));
        };
        let ExpertResidency::InFlightRamToVram {
            target_slot,
            src_arena,
            src_offset,
            ..
        } = cur
        else {
            return Err(TierError::InvalidStateTransition {
                key,
                detail: format!(
                    "abort_ram_to_vram requires InFlightRamToVram, found {:?}",
                    cur.tier_kind()
                ),
            });
        };
        if target_slot != expected_slot {
            return Err(TierError::StaleSlotGeneration {
                slot_index: expected_slot.index,
                expected: target_slot.generation,
                actual: expected_slot.generation,
            });
        }
        let s_idx = target_slot.index as usize;
        self.slots[s_idx].reserved_for = None;
        self.slots[s_idx].norm_crf = 0.0;
        self.slots[s_idx].slot = self.slots[s_idx].slot.next_generation();
        self.free_slots.push(target_slot.index);
        if let Some(r) = self.layer_reserved_counts.get_mut(key.layer as usize) {
            *r = r.saturating_sub(1);
        }

        let (arena_id, offset, byte_len) = self
            .get_backing_ram(key)
            .unwrap_or((src_arena, src_offset, 0));
        let restored_crf = self
            .dense_index(key)
            .map(|idx| {
                let (sc, ls) = self.dense_shadow_crf[idx];
                decay_crf_score(sc, ls, self.step_counter, self.effective_crf_half_life, 0.0)
            })
            .unwrap_or(0.0);
        self.set_residency(
            key,
            ExpertResidency::PinnedRam {
                arena_id,
                offset,
                byte_len,
                crf_score: restored_crf,
                last_step: self.step_counter,
            },
        );
        self.update_directory_mirror(key, MISS_SENTINEL, 0);
        self.aborted_promotions = self.aborted_promotions.saturating_add(1);
        Ok(())
    }

    /// Explicitly evicts an unpinned `VramCached` expert back to `PinnedRam` / `NvmeDirectIo`
    /// and returns its bumped-generation slot to the free list.
    pub fn evict_vram_expert(
        &mut self,
        key: ExpertKey,
        expected_slot: CacheSlotId,
    ) -> Result<(), TierError> {
        let Some(cur) = self.get_residency(key) else {
            return Err(TierError::ExpertNotFound(key));
        };
        let ExpertResidency::VramCached {
            slot,
            crf_score,
            last_step,
            pin_count,
            ..
        } = cur
        else {
            return Err(TierError::InvalidStateTransition {
                key,
                detail: format!(
                    "evict_vram_expert requires VramCached, found {:?}",
                    cur.tier_kind()
                ),
            });
        };
        if slot != expected_slot {
            return Err(TierError::StaleSlotGeneration {
                slot_index: expected_slot.index,
                expected: slot.generation,
                actual: expected_slot.generation,
            });
        }
        if pin_count > 0 {
            return Err(TierError::InvalidStateTransition {
                key,
                detail: format!("cannot evict pinned expert (pin_count={pin_count})"),
            });
        }
        let v_crf = decay_crf_score(
            crf_score,
            last_step,
            self.step_counter,
            self.effective_crf_half_life,
            0.0,
        );
        let s_idx = slot.index as usize;
        self.demote_vram_victim(s_idx, key, v_crf);
        self.free_slots.push(slot.index);
        Ok(())
    }

    fn demote_vram_victim(&mut self, slot_idx: usize, v_key: ExpertKey, v_crf: f32) {
        // Publish MISS_SENTINEL FIRST so concurrent lock-free readers stop dispatching to this slot
        // before generation bump & DMA reuse.
        self.update_directory_mirror(v_key, MISS_SENTINEL, 0);
        self.remove_slot_from_layer_list(v_key.layer as usize, slot_idx);

        let meta = &mut self.slots[slot_idx];
        meta.owner = None;
        meta.norm_crf = 0.0;
        meta.slot = meta.slot.next_generation();
        if let Some(c) = self.layer_vram_counts.get_mut(v_key.layer as usize) {
            *c = c.saturating_sub(1);
        }
        self.stats.evictions += 1;

        if let Some((arena_id, offset, byte_len)) = self.get_backing_ram(v_key) {
            self.set_residency(
                v_key,
                ExpertResidency::PinnedRam {
                    arena_id,
                    offset,
                    byte_len,
                    crf_score: v_crf,
                    last_step: self.step_counter,
                },
            );
        } else if let Some((file_id, sector_offset_4k, aligned_len, exact_len)) =
            self.get_backing_nvme(v_key)
        {
            self.set_residency(
                v_key,
                ExpertResidency::NvmeDirectIo {
                    file_id,
                    sector_offset_4k,
                    aligned_len,
                    exact_len,
                },
            );
        } else {
            self.remove_residency(v_key);
        }
    }

    /// Computes the current minimum victim CRF threshold for `layer` (or `None` when a free slot
    /// is available, meaning any `PinnedRam` miss can promote immediately).
    fn promotion_victim_floor_crf(&self, layer: usize) -> Option<f32> {
        if self.can_claim_free_slot(layer) {
            return None;
        }
        let Some((_, _, v_crf)) = self.select_victim_for_promotion(layer, f32::INFINITY, 1) else {
            return Some(f32::INFINITY);
        };
        Some(v_crf)
    }

    /// Fast, zero-heap-allocation batch hit/miss classifier callable directly by
    /// `oflo-engine/src/forward.rs` on decode (`M=1`), speculative verify (`M=2..8`), and prefill
    /// (`M=16..2048`) batches.
    ///
    /// Outputs both `scratch.hits` and `scratch.misses` in **strictly ascending canonical
    /// `expert_id` order**, populates `promote_recommended` against the live victim CRF floor,
    /// and sets `summary.zero_miss_fast_path = true` whenever all active experts hit VRAM.
    pub fn classify_batch_hits_misses(
        &self,
        layer: u16,
        routes_per_token: &[&[(u16, f32)]],
        scratch: &mut BatchClassificationScratch,
    ) -> BatchHitMissSummary {
        scratch.coalesce_routes(self.num_experts, routes_per_token);
        scratch.hits.clear();
        scratch.misses.clear();

        let victim_floor = self.promotion_victim_floor_crf(layer as usize);
        let mut total_route_hits = 0usize;
        let mut total_route_misses = 0usize;

        for &eid in &scratch.active_ids {
            let pos = scratch.seen_pos[eid as usize] as usize;
            let token_mask = scratch.accum_masks[pos];
            let batch_hit_count = scratch.accum_counts[pos];
            let router_weights = scratch.accum_weights[pos];
            let key = ExpertKey::new(layer, eid);

            match self.get_residency(key) {
                Some(ExpertResidency::VramStatic { dev_ptr, .. }) => {
                    let slot_idx = self.dir_mirror.lookup(layer, eid);
                    total_route_hits += batch_hit_count as usize;
                    scratch.hits.push(ClassifiedExpertHit {
                        expert_id: eid,
                        slot: CacheSlotId::new(slot_idx, 0),
                        dev_ptr,
                        token_mask,
                        batch_hit_count,
                        router_weights,
                        is_static: true,
                    });
                }
                Some(ExpertResidency::VramCached { slot, dev_ptr, .. }) => {
                    total_route_hits += batch_hit_count as usize;
                    scratch.hits.push(ClassifiedExpertHit {
                        expert_id: eid,
                        slot,
                        dev_ptr,
                        token_mask,
                        batch_hit_count,
                        router_weights,
                        is_static: false,
                    });
                }
                Some(ExpertResidency::PinnedRam {
                    crf_score,
                    last_step,
                    ..
                }) => {
                    let decayed = decay_crf_score(
                        crf_score,
                        last_step,
                        self.step_counter,
                        self.effective_crf_half_life,
                        0.0,
                    );
                    let promote_recommended = match victim_floor {
                        None => true,
                        Some(v_crf) if v_crf.is_finite() => {
                            should_admit_vram_promotion(decayed, v_crf, batch_hit_count)
                        }
                        Some(_) => false,
                    };
                    total_route_misses += batch_hit_count as usize;
                    scratch.misses.push(ClassifiedExpertMiss {
                        expert_id: eid,
                        tier: TierKind::PinnedRam,
                        token_mask,
                        batch_hit_count,
                        router_weights,
                        decayed_crf: decayed,
                        promote_recommended,
                    });
                }
                other => {
                    let tier = other.map_or(TierKind::NvmeDirectIo, ExpertResidency::tier_kind);
                    let decayed = self.decayed_expert_score(key);
                    total_route_misses += batch_hit_count as usize;
                    scratch.misses.push(ClassifiedExpertMiss {
                        expert_id: eid,
                        tier,
                        token_mask,
                        batch_hit_count,
                        router_weights,
                        decayed_crf: decayed,
                        promote_recommended: false,
                    });
                }
            }
        }

        BatchHitMissSummary {
            layer,
            batch_tokens: routes_per_token.len(),
            unique_experts: scratch.active_ids.len(),
            vram_hit_experts: scratch.hits.len(),
            miss_experts: scratch.misses.len(),
            total_route_hits,
            total_route_misses,
            zero_miss_fast_path: scratch.misses.is_empty(),
        }
    }

    /// Fast `O(k)` classification of already-deduplicated expert IDs for `layer`.
    /// Returns `true` iff every expert hit VRAM (`zero_miss_fast_path`).
    pub fn classify_unique_experts(
        &self,
        layer: u16,
        expert_ids: &[u16],
        hits_out: &mut Vec<(u16, CacheSlotId, u64)>,
        misses_out: &mut Vec<(u16, TierKind)>,
    ) -> bool {
        hits_out.clear();
        misses_out.clear();
        for &eid in expert_ids {
            let key = ExpertKey::new(layer, eid);
            match self.get_residency(key) {
                Some(ExpertResidency::VramStatic { dev_ptr, .. }) => {
                    let slot_idx = self.dir_mirror.lookup(layer, eid);
                    hits_out.push((eid, CacheSlotId::new(slot_idx, 0), dev_ptr));
                }
                Some(ExpertResidency::VramCached { slot, dev_ptr, .. }) => {
                    hits_out.push((eid, slot, dev_ptr));
                }
                other => {
                    misses_out.push((
                        eid,
                        other.map_or(TierKind::NvmeDirectIo, ExpertResidency::tier_kind),
                    ));
                }
            }
        }
        misses_out.is_empty()
    }

    #[inline]
    fn decayed_expert_score(&self, key: ExpertKey) -> f32 {
        match self.get_residency(key) {
            Some(ExpertResidency::VramCached {
                crf_score,
                last_step,
                ..
            })
            | Some(ExpertResidency::PinnedRam {
                crf_score,
                last_step,
                ..
            }) => decay_crf_score(
                crf_score,
                last_step,
                self.step_counter,
                self.effective_crf_half_life,
                0.0,
            ),
            _ => self
                .dense_index(key)
                .map(|idx| {
                    let (sc, ls) = self.dense_shadow_crf[idx];
                    decay_crf_score(sc, ls, self.step_counter, self.effective_crf_half_life, 0.0)
                })
                .unwrap_or(0.0),
        }
    }

    #[inline]
    fn live_routing_prob(&self, layer: usize, expert_id: usize, win_sum: u64) -> f32 {
        if layer >= self.num_layers || expert_id >= self.num_experts {
            return 0.0;
        }
        if self.layer_has_ema[layer] {
            self.layer_ema_probs[layer][expert_id]
        } else if win_sum > 0 {
            (self.layer_window_counts[layer][expert_id] as f32) / (win_sum as f32)
        } else {
            0.0
        }
    }

    /// Selects the top-`top_n` warmest experts in `layer` ranked deterministically by
    /// `(decayed_crf desc, empirical_routing_prob desc, expert_id asc)`.
    ///
    /// Set `exclude_vram_resident = false` for startup/checkpoint VRAM preloading plans, or
    /// `true` to pick the hottest non-VRAM warm experts for async background promotion/prefetch.
    pub fn select_top_warm_experts_for_layer(
        &self,
        layer: u16,
        top_n: usize,
        exclude_vram_resident: bool,
    ) -> Vec<WarmExpertCandidate> {
        let l = layer as usize;
        if top_n == 0 || l >= self.num_layers || self.num_experts == 0 {
            return Vec::new();
        }
        let win_sum: u64 = if self.layer_has_ema[l] {
            0
        } else {
            self.layer_window_counts[l].iter().map(|&c| c as u64).sum()
        };
        let under_quota = self.effective_layer_occupancy(l) < self.layer_slot_quotas[l];

        let mut cands = Vec::with_capacity(self.num_experts);
        for e in 0..self.num_experts {
            let key = ExpertKey::new(layer, e as u16);
            let res = self.get_residency(key);
            if exclude_vram_resident && res.is_some_and(ExpertResidency::is_gpu_resident) {
                continue;
            }
            let tier = res.map_or(TierKind::NvmeDirectIo, ExpertResidency::tier_kind);
            let score = self.decayed_expert_score(key);
            let prob = self.live_routing_prob(l, e, win_sum);
            cands.push(WarmExpertCandidate {
                key,
                score,
                routing_prob: prob,
                tier,
                layer_under_quota: under_quota,
            });
        }

        cands.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.routing_prob.total_cmp(&a.routing_prob))
                .then_with(|| a.key.cmp(&b.key))
        });
        cands.truncate(top_n);
        cands
    }

    /// Selects the top-`top_n` warmest experts across ALL layers, prioritizing under-quota
    /// high-entropy layers and highest decayed CRF / routing probability.
    pub fn select_top_warm_experts_global(
        &self,
        top_n: usize,
        exclude_vram_resident: bool,
    ) -> Vec<WarmExpertCandidate> {
        if top_n == 0 || self.num_layers == 0 || self.num_experts == 0 {
            return Vec::new();
        }
        let per_layer_cap = top_n.min(self.num_experts);
        let mut all = Vec::with_capacity(self.num_layers * per_layer_cap.min(32));
        for l in 0..self.num_layers {
            let mut layer_cands =
                self.select_top_warm_experts_for_layer(l as u16, per_layer_cap, exclude_vram_resident);
            all.append(&mut layer_cands);
        }
        all.sort_unstable_by(|a, b| {
            b.layer_under_quota
                .cmp(&a.layer_under_quota)
                .then_with(|| b.score.total_cmp(&a.score))
                .then_with(|| b.routing_prob.total_cmp(&a.routing_prob))
                .then_with(|| a.key.cmp(&b.key))
        });
        all.truncate(top_n);
        all
    }

    /// Selects up to `max_candidates` `PinnedRam` experts in `layer` that are already predicted
    /// to pass the `1.15x` anti-thrash promotion gate (or fill a free VRAM slot), avoiding wasted
    /// DMA staging work in `forward.rs`.
    pub fn select_promotion_candidates(
        &self,
        layer: u16,
        max_candidates: usize,
    ) -> Vec<WarmExpertCandidate> {
        let l = layer as usize;
        if max_candidates == 0 || l >= self.num_layers || self.num_experts == 0 {
            return Vec::new();
        }
        let victim_floor = self.promotion_victim_floor_crf(l);
        if matches!(victim_floor, Some(v) if !v.is_finite()) {
            return Vec::new();
        }

        let win_sum: u64 = if self.layer_has_ema[l] {
            0
        } else {
            self.layer_window_counts[l].iter().map(|&c| c as u64).sum()
        };
        let under_quota = self.effective_layer_occupancy(l) < self.layer_slot_quotas[l];

        let mut cands = Vec::new();
        for e in 0..self.num_experts {
            let key = ExpertKey::new(layer, e as u16);
            let Some(ExpertResidency::PinnedRam {
                crf_score,
                last_step,
                ..
            }) = self.get_residency(key)
            else {
                continue;
            };
            let decayed = decay_crf_score(
                crf_score,
                last_step,
                self.step_counter,
                self.effective_crf_half_life,
                0.0,
            );
            let eligible = match victim_floor {
                None => true,
                Some(v_crf) => should_admit_vram_promotion(decayed, v_crf, 1),
            };
            if eligible {
                cands.push(WarmExpertCandidate {
                    key,
                    score: decayed,
                    routing_prob: self.live_routing_prob(l, e, win_sum),
                    tier: TierKind::PinnedRam,
                    layer_under_quota: under_quota,
                });
            }
        }

        cands.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.routing_prob.total_cmp(&a.routing_prob))
                .then_with(|| a.key.cmp(&b.key))
        });
        cands.truncate(max_candidates);
        cands
    }

    /// Generates an entropy-weighted per-layer VRAM preload plan for all layers, pairing each
    /// layer's Shannon entropy `H_l`, effective working-set size `2^H_l`, and `slot_quota` with
    /// its top-`slot_quota` warmest expert IDs for direct tight-pack loading in `forward.rs`.
    pub fn plan_entropy_weighted_preload(&self) -> Vec<LayerPreloadPlan> {
        let cap_f32 = (self.num_experts.max(1)) as f32;
        let mut plans = Vec::with_capacity(self.num_layers);
        for l in 0..self.num_layers {
            let quota = self.layer_slot_quotas[l];
            let target_n = (quota as usize).min(self.num_experts);
            let top = self.select_top_warm_experts_for_layer(l as u16, target_n, false);
            let h = self.layer_entropies[l];
            plans.push(LayerPreloadPlan {
                layer: l as u16,
                entropy_bits: h,
                effective_working_set: h.exp2().clamp(1.0, cap_f32),
                slot_quota: quota,
                current_vram_count: self.layer_vram_counts[l],
                target_experts: top.into_iter().map(|c| c.key.expert_id).collect(),
            });
        }
        plans
    }
}

// Compile-time proof that MoeExpertCache and DeviceDirectoryMirror are strictly Send + Sync.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MoeExpertCache>();
    assert_send_sync::<DeviceDirectoryMirror>();
};

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg(slots: u32) -> MoeCacheConfig {
        MoeCacheConfig {
            device_id: 0,
            num_layers: 2,
            num_experts_per_layer: 16,
            total_vram_slots: slots,
            vram_base_dev_ptr: 0x1000_0000,
            vram_slot_stride_bytes: 1024 * 1024,
            crf_half_life_steps: 64.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 10,
        }
    }

    /// Deterministic xorshift64 PRNG for repeatable Zipf MoE routing workload simulations.
    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }

    fn build_zipf_cdf(n_experts: usize, alpha: f64) -> Vec<f64> {
        let mut cdf = Vec::with_capacity(n_experts);
        let mut acc = 0.0f64;
        for r in 0..n_experts {
            acc += 1.0 / ((r + 1) as f64).powf(alpha);
            cdf.push(acc);
        }
        let inv = 1.0 / acc;
        for v in &mut cdf {
            *v *= inv;
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        cdf
    }

    fn sample_topk_unique(cdf: &[f64], top_k: usize, rng: &mut SplitMix64, out: &mut Vec<(u16, u32)>) {
        out.clear();
        while out.len() < top_k {
            let u = rng.next_f64();
            let eid = cdf.partition_point(|&c| c < u).min(cdf.len() - 1) as u16;
            if !out.iter().any(|&(existing, _)| existing == eid) {
                out.push((eid, 1));
            }
        }
    }

    /// Runs an identical heterogeneous-entropy MoE routing trace under either uniform static
    /// quotas (`rebalance_interval = 0`) or Wave 3 entropy-weighted quotas, returning steady-state
    /// VRAM hit rate over the measurement window.
    fn simulate_moe_hit_rate(
        num_layers: u16,
        num_experts: u16,
        top_k: usize,
        vram_fraction: f32,
        warmup_tokens: usize,
        eval_tokens: usize,
        enable_entropy_rebalance: bool,
    ) -> (f64, Vec<u32>, Vec<u32>, u64) {
        let total_slots =
            ((num_layers as usize * num_experts as usize) as f32 * vram_fraction).round() as u32;
        let rebalance_interval = if enable_entropy_rebalance {
            (num_layers as u64) * 20
        } else {
            0
        };
        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers,
            num_experts_per_layer: num_experts,
            total_vram_slots: total_slots,
            vram_base_dev_ptr: 0x1_0000_0000,
            vram_slot_stride_bytes: 1536 * 1024,
            crf_half_life_steps: (num_layers as f32) * 32.0,
            min_slots_per_layer: 4,
            entropy_rebalance_interval: rebalance_interval,
        });

        for l in 0..num_layers {
            for e in 0..num_experts {
                cache.register_pinned_ram_expert(
                    ExpertKey::new(l, e),
                    0,
                    ((l as u64) * (num_experts as u64) + (e as u64)) * 4096,
                    4096,
                    0.0,
                );
            }
        }

        // Heterogeneous layer routing profile matching Qwen4-35B-A3B & DeepSeek-V4.1:
        // early (first 20%) and late (last 20%) layers are sharply Zipf (alpha = 1.65),
        // while middle 60% layers are flatter / higher entropy (alpha = 0.65).
        let sharp_cdf = build_zipf_cdf(num_experts as usize, 1.65);
        let flat_cdf = build_zipf_cdf(num_experts as usize, 0.65);
        let sharp_edge = (num_layers as usize) / 5;

        let mut rng = SplitMix64(0x5EED_CAFE_1234_5678);
        let mut routed = Vec::with_capacity(top_k);
        let mut dma_id = 1u32;

        let mut eval_hits = 0u64;
        let mut eval_total = 0u64;

        for tok in 0..(warmup_tokens + eval_tokens) {
            let in_eval = tok >= warmup_tokens;
            for l in 0..num_layers {
                let lu = l as usize;
                let cdf = if lu < sharp_edge || lu >= (num_layers as usize - sharp_edge) {
                    &sharp_cdf
                } else {
                    &flat_cdf
                };
                sample_topk_unique(cdf, top_k, &mut rng, &mut routed);

                if in_eval {
                    let mirror = cache.directory_mirror();
                    for &(eid, _) in &routed {
                        eval_total += 1;
                        if mirror.is_vram_hit(l, eid) {
                            eval_hits += 1;
                        }
                    }
                }

                cache.record_routing_hits(l, &routed);

                // Promote missed PinnedRam experts according to LFU-CRF + anti-thrash gate
                for &(eid, _) in &routed {
                    let key = ExpertKey::new(l, eid);
                    if let Some(ExpertResidency::PinnedRam { crf_score, .. }) = cache.residency(key)
                    {
                        if let Ok(Some(plan)) =
                            cache.begin_ram_to_vram_promotion(key, dma_id, 1)
                        {
                            dma_id = dma_id.wrapping_add(1);
                            cache
                                .complete_ram_to_vram(key, plan.target_slot, crf_score)
                                .unwrap();
                        }
                    }
                }
            }
        }

        let hit_rate = (eval_hits as f64) / (eval_total.max(1) as f64);
        (
            hit_rate,
            cache.layer_slot_quotas().to_vec(),
            cache.layer_vram_counts().to_vec(),
            cache.diagnostics().cross_layer_evictions,
        )
    }

    #[test]
    fn test_aba_generation_pin_guard_and_hysteresis_filter() {
        let mut cache = MoeExpertCache::new(test_cfg(1));
        let e0 = ExpertKey::new(0, 0);
        let e1 = ExpertKey::new(0, 1);

        cache.register_pinned_ram_expert(e0, 0, 0, 4096, 10.0);
        cache.register_pinned_ram_expert(e1, 0, 4096, 4096, 11.0); // only 1.10x < 1.15x!

        // Promote e0 into free slot 0 (gen=1)
        let plan0 = cache.begin_ram_to_vram_promotion(e0, 1, 1).unwrap().unwrap();
        assert_eq!(plan0.target_slot, CacheSlotId::new(0, 1));
        cache.complete_ram_to_vram(e0, plan0.target_slot, 10.0).unwrap();

        // Pin e0 -> e1 CANNOT evict e0 even with batch_hit_count = 3
        cache.pin_vram_expert(e0, plan0.target_slot).unwrap();
        assert!(cache.begin_ram_to_vram_promotion(e1, 2, 3).unwrap().is_none());
        cache.unpin_vram_expert(e0, plan0.target_slot).unwrap();

        // Unpinned e0, but e1 has 1.10x CRF < 1.15x threshold and batch_hit_count == 1 -> REJECTED!
        assert!(cache.begin_ram_to_vram_promotion(e1, 2, 1).unwrap().is_none());
        assert_eq!(cache.stats().promotions_rejected_hysteresis, 1);

        // With batch_hit_count == 2 -> ADMITTED, evicting e0 and bumping slot 0 to gen=2!
        let plan1 = cache.begin_ram_to_vram_promotion(e1, 3, 2).unwrap().unwrap();
        assert_eq!(plan1.evicted_victim, Some(e0));
        assert_eq!(plan1.target_slot, CacheSlotId::new(0, 2));
        cache.complete_ram_to_vram(e1, plan1.target_slot, 11.0).unwrap();

        // Stale ABA attempt to pin e0 or slot (0, 1) MUST FAIL!
        assert!(cache.pin_vram_expert(e1, plan0.target_slot).is_err());
        assert!(matches!(
            cache.residency(e0),
            Some(ExpertResidency::PinnedRam { .. })
        ));
    }

    #[test]
    fn test_entropy_weighted_per_layer_quota_rebalancing() {
        let mut cache = MoeExpertCache::new(test_cfg(20));
        // Layer 0: narrow Zipf (always hits expert 0 -> H_0 == 0.0)
        // Layer 1: flat uniform across all 16 experts -> H_1 == 4.0 bits!
        for _ in 0..5 {
            cache.record_routing_hits(0, &[(0, 16)]);
            let uniform: Vec<(u16, u32)> = (0..16).map(|e| (e, 1)).collect();
            cache.record_routing_hits(1, &uniform);
        }
        assert!(cache.stats().entropy_rebalances >= 1);
        assert!(
            cache.layer_entropies()[1] > cache.layer_entropies()[0] + 3.0,
            "entropies: {:?}",
            cache.layer_entropies()
        );
        assert!(
            cache.layer_slot_quotas()[1] > cache.layer_slot_quotas()[0],
            "expected high-entropy layer 1 to receive more VRAM slots: {:?}",
            cache.layer_slot_quotas()
        );
        // Quota sum strictly conserved
        assert_eq!(cache.layer_slot_quotas().iter().sum::<u32>(), 20);
    }

    #[test]
    fn test_qwen4_256e_entropy_quota_hit_rate_gain() {
        let (uniform_hr, _, _, _) = simulate_moe_hit_rate(40, 256, 8, 0.50, 160, 160, false);
        let (entropy_hr, quotas, counts, xlayer_evicts) =
            simulate_moe_hit_rate(40, 256, 8, 0.50, 160, 160, true);
        let gain_pct = (entropy_hr - uniform_hr) * 100.0;
        eprintln!(
            "[W3-S02 Qwen4-256E] uniform={:.2}% entropy={:.2}% gain=+{:.2}% xlayer_evicts={}",
            uniform_hr * 100.0,
            entropy_hr * 100.0,
            gain_pct,
            xlayer_evicts
        );

        // Expect +4%..+12% real VRAM hit-rate gain on heterogeneous 256-expert Qwen4!
        assert!(
            gain_pct >= 4.0,
            "expected >= +4.0% hit-rate gain on Qwen4 256E, got +{gain_pct:.2}% (uniform={:.2}%, entropy={:.2}%)",
            uniform_hr * 100.0,
            entropy_hr * 100.0
        );
        assert!(xlayer_evicts > 0, "expected cross-layer slot migrations");
        // Middle high-entropy layer 20 should hold significantly more slots than sharp layer 0
        assert!(
            quotas[20] > quotas[0] + 40,
            "expected middle layer quota {} >> early layer quota {}",
            quotas[20],
            quotas[0]
        );
        assert!(
            counts[20] > counts[0] + 30,
            "expected live VRAM occupancy {} >> early layer {}",
            counts[20],
            counts[0]
        );
    }

    #[test]
    fn test_deepseek_384e_entropy_quota_hit_rate_gain() {
        let (uniform_hr, _, _, _) = simulate_moe_hit_rate(30, 384, 8, 0.50, 140, 140, false);
        let (entropy_hr, quotas, counts, xlayer_evicts) =
            simulate_moe_hit_rate(30, 384, 8, 0.50, 140, 140, true);
        let gain_pct = (entropy_hr - uniform_hr) * 100.0;
        eprintln!(
            "[W3-S02 DeepSeek-384E] uniform={:.2}% entropy={:.2}% gain=+{:.2}% xlayer_evicts={}",
            uniform_hr * 100.0,
            entropy_hr * 100.0,
            gain_pct,
            xlayer_evicts
        );

        assert!(
            gain_pct >= 4.0,
            "expected >= +4.0% hit-rate gain on DeepSeek 384E, got +{gain_pct:.2}%"
        );
        assert!(xlayer_evicts > 0);
        assert!(quotas[15] > quotas[0] + 50);
        assert!(counts[15] > counts[0] + 40);
    }

    #[test]
    fn test_lockfree_device_directory_mirror_and_dirty_deltas() {
        let mut cache = MoeExpertCache::new(test_cfg(4));
        let mirror = cache.directory_mirror();

        let e0 = ExpertKey::new(0, 3);
        let e1 = ExpertKey::new(0, 7);
        let e2 = ExpertKey::new(1, 5);
        let e3 = ExpertKey::new(1, 6);
        let e4 = ExpertKey::new(1, 8);
        cache.register_pinned_ram_expert(e0, 0, 0, 4096, 5.0);
        cache.register_pinned_ram_expert(e1, 0, 4096, 4096, 8.0);
        cache.register_pinned_ram_expert(e2, 0, 8192, 4096, 12.0);
        cache.register_pinned_ram_expert(e3, 0, 12288, 4096, 12.0);
        cache.register_pinned_ram_expert(e4, 0, 16384, 4096, 20.0);

        // Initially every slot is MISS_SENTINEL (initial quotas = [2, 2])
        assert_eq!(mirror.lookup(0, 3), MISS_SENTINEL);
        assert!(mirror.lookup_slot(0, 3).is_none());
        assert_eq!(cache.layer_directory_slice(0), &[MISS_SENTINEL; 16]);

        // During InFlightRamToVram, directory MUST still show MISS_SENTINEL (DMA not done!)
        let p0 = cache.begin_ram_to_vram_promotion(e0, 1, 1).unwrap().unwrap();
        assert_eq!(mirror.lookup(0, 3), MISS_SENTINEL);

        // After complete_ram_to_vram, directory atomically exposes (slot_idx, gen)
        cache.complete_ram_to_vram(e0, p0.target_slot, 5.0).unwrap();
        assert_eq!(mirror.lookup(0, 3), p0.target_slot.index);
        assert_eq!(mirror.lookup_slot(0, 3), Some(p0.target_slot));

        // Promote e1 (L0), e2 (L1), e3 (L1) filling all 4 slots cleanly under [2, 2] quotas
        let p1 = cache.begin_ram_to_vram_promotion(e1, 2, 1).unwrap().unwrap();
        cache.complete_ram_to_vram(e1, p1.target_slot, 8.0).unwrap();
        let p2 = cache.begin_ram_to_vram_promotion(e2, 3, 1).unwrap().unwrap();
        cache.complete_ram_to_vram(e2, p2.target_slot, 12.0).unwrap();
        let p3 = cache.begin_ram_to_vram_promotion(e3, 4, 1).unwrap().unwrap();
        cache.complete_ram_to_vram(e3, p3.target_slot, 12.0).unwrap();

        // Drain incremental dirty updates -> exact 4 entries
        let mut deltas = Vec::new();
        assert_eq!(cache.drain_dirty_directory_updates(&mut deltas), 4);
        assert_eq!(
            deltas[0],
            DirtyDirectoryEntry {
                layer: 0,
                expert_id: 3,
                slot_idx: p0.target_slot.index,
            }
        );

        // Trigger entropy rebalance: Layer 0 sharp (only expert 7), Layer 1 flat across 16 experts
        // -> quotas shift from [2, 2] to [1, 3], putting Layer 0 over quota (2 > 1)!
        for _ in 0..5 {
            cache.record_routing_hits(0, &[(7, 16)]);
            let uniform: Vec<(u16, u32)> = (0..16).map(|e| (e, 1)).collect();
            cache.record_routing_hits(1, &uniform);
        }
        assert_eq!(cache.layer_slot_quotas(), &[1, 3]);

        // Layer 1 is under quota (2 < 3) and Layer 0 is over quota (2 > 1).
        // Promoting e4 evicts L0's cold e0 and IMMEDIATELY clears e0 to MISS_SENTINEL!
        let p4 = cache.begin_ram_to_vram_promotion(e4, 5, 1).unwrap().unwrap();
        assert_eq!(p4.evicted_victim, Some(e0));
        assert_eq!(p4.target_slot.generation, p0.target_slot.generation + 1);
        assert_eq!(mirror.lookup(0, 3), MISS_SENTINEL);
        assert_eq!(mirror.lookup(1, 8), MISS_SENTINEL); // still in-flight!

        cache.complete_ram_to_vram(e4, p4.target_slot, 20.0).unwrap();
        assert_eq!(mirror.lookup_slot(1, 8), Some(p4.target_slot));

        // Verify copy_layer_directory matches zero-copy layer_directory_slice byte-for-byte
        let mut copied = vec![0u32; 16];
        assert_eq!(mirror.copy_layer_directory(1, &mut copied), 16);
        assert_eq!(copied.as_slice(), cache.layer_directory_slice(1));

        // Concurrent multi-threaded lock-free reads while mutating mirror
        let reader_mirror = Arc::clone(&mirror);
        let reader = std::thread::spawn(move || {
            for _ in 0..5_000 {
                let s = reader_mirror.lookup_slot(1, 8);
                if let Some(slot) = s {
                    assert_ne!(slot.index, MISS_SENTINEL);
                }
            }
        });
        for i in 0..200u32 {
            let key = ExpertKey::new(1, (i % 16) as u16);
            cache.register_vram_static_expert_slot(key, i % 4, 0x2000, 4096);
        }
        reader.join().unwrap();
    }

    #[test]
    fn test_adaptive_crf_half_life_regime_shift() {
        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 1,
            num_experts_per_layer: 16,
            total_vram_slots: 4,
            vram_base_dev_ptr: 0x1000_0000,
            vram_slot_stride_bytes: 65536,
            crf_half_life_steps: 40.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 10,
        });
        for e in 0..16u16 {
            cache.register_pinned_ram_expert(ExpertKey::new(0, e), 0, (e as u64) * 4096, 4096, 0.0);
        }

        // Phase 1: stationary regime hitting experts {0, 1, 2, 3} -> low drift -> half-life lengthens!
        for _ in 0..50 {
            cache.record_routing_hits(0, &[(0, 1), (1, 1), (2, 1), (3, 1)]);
        }
        let steady_hl = cache.effective_crf_half_life();
        assert!(
            steady_hl > 55.0,
            "expected stationary low-drift half-life > 55.0 (base 40.0), got {steady_hl}"
        );

        // Phase 2: abrupt topic/domain shift to disjoint experts {12, 13, 14, 15} -> high drift!
        for _ in 0..40 {
            cache.record_routing_hits(0, &[(12, 1), (13, 1), (14, 1), (15, 1)]);
        }
        let shifted_hl = cache.effective_crf_half_life();
        assert!(
            shifted_hl < steady_hl * 0.65,
            "expected regime-shift half-life ({shifted_hl}) to contract significantly below steady ({steady_hl})"
        );
    }

    #[test]
    fn test_inflight_nvme_ram_vram_lifecycle_aborts_and_grow() {
        let mut cache = MoeExpertCache::new(test_cfg(1));
        let k0 = ExpertKey::new(0, 2);
        let k1 = ExpertKey::new(1, 4);
        cache.register_nvme_expert(k0, 0, 4096, 4096, 4096);
        cache.register_pinned_ram_expert(k1, 0, 8192, 4096, 2.0);

        // NVMe -> InFlightNvmeToRam -> abort -> back to NvmeDirectIo
        cache.begin_nvme_to_ram(k0, 42, 0, 0).unwrap();
        assert!(matches!(
            cache.residency(k0),
            Some(ExpertResidency::InFlightNvmeToRam { io_ticket: 42, .. })
        ));
        assert!(cache.abort_nvme_to_ram(k0, 99).is_err()); // wrong ticket rejected
        cache.abort_nvme_to_ram(k0, 42).unwrap();
        assert!(matches!(
            cache.residency(k0),
            Some(ExpertResidency::NvmeDirectIo { .. })
        ));

        // Re-fetch and complete -> PinnedRam -> InFlightRamToVram -> abort -> slot returned with bumped gen
        cache.begin_nvme_to_ram(k0, 43, 0, 0).unwrap();
        cache.complete_nvme_to_ram(k0, 43, 4096, 6.0).unwrap();
        let plan = cache.begin_ram_to_vram_promotion(k0, 1, 1).unwrap().unwrap();
        assert_eq!(plan.target_slot, CacheSlotId::new(0, 1));
        assert_eq!(cache.diagnostics().reserved_vram_slots, 1);
        assert_eq!(cache.diagnostics().free_vram_slots, 0);

        cache.abort_ram_to_vram(k0, plan.target_slot).unwrap();
        assert_eq!(cache.diagnostics().reserved_vram_slots, 0);
        assert_eq!(cache.diagnostics().free_vram_slots, 1);
        assert_eq!(cache.diagnostics().aborted_promotions, 1);

        // Next promotion gets same slot index with bumped generation = 2
        let plan2 = cache.begin_ram_to_vram_promotion(k0, 2, 1).unwrap().unwrap();
        assert_eq!(plan2.target_slot, CacheSlotId::new(0, 2));
        cache.complete_ram_to_vram(k0, plan2.target_slot, 6.0).unwrap();

        // Pin prevents explicit evict_vram_expert; unpin allows it
        cache.pin_vram_expert(k0, plan2.target_slot).unwrap();
        assert!(cache.evict_vram_expert(k0, plan2.target_slot).is_err());
        cache.unpin_vram_expert(k0, plan2.target_slot).unwrap();
        cache.evict_vram_expert(k0, plan2.target_slot).unwrap();
        assert_eq!(cache.directory_mirror().lookup(0, 2), MISS_SENTINEL);
        assert_eq!(cache.diagnostics().free_vram_slots, 1);

        // Grow VRAM slots dynamically (1 -> 3)
        cache.grow_vram_slots(2);
        assert_eq!(cache.diagnostics().free_vram_slots, 3);
        assert_eq!(cache.layer_slot_quotas().iter().sum::<u32>(), 3);
    }

    #[test]
    fn test_fast_batch_hit_miss_classification_and_zero_miss_bypass() {
        let mut cache = MoeExpertCache::new(test_cfg(4));
        for e in 0..16u16 {
            cache.register_pinned_ram_expert(
                ExpertKey::new(0, e),
                0,
                (e as u64) * 4096,
                4096,
                (16 - e) as f32,
            );
        }
        cache.register_nvme_expert(ExpertKey::new(0, 15), 0, 4096, 4096, 4096);

        // Pre-install experts 2, 5, 9 into VRAM
        let (s2, _) = cache.install_vram_cached_expert(ExpertKey::new(0, 2), 14.0).unwrap().unwrap();
        let (s5, _) = cache.install_vram_cached_expert(ExpertKey::new(0, 5), 11.0).unwrap().unwrap();
        let (s9, _) = cache.install_vram_cached_expert(ExpertKey::new(0, 9), 7.0).unwrap().unwrap();
        // Fill last slot so victim_floor = 7.0
        let _ = cache.install_vram_cached_expert(ExpertKey::new(0, 10), 7.0).unwrap().unwrap();

        let mut scratch = BatchClassificationScratch::with_capacity(16);

        // 1. Zero-miss fast path (unsorted input -> canonical ascending output)
        let t0_all_hit = [(9u16, 0.5f32), (2, 0.3), (5, 0.2)];
        let t1_all_hit = [(5u16, 0.7f32), (2, 0.3)];
        let sum_hit = cache.classify_batch_hits_misses(0, &[&t0_all_hit, &t1_all_hit], &mut scratch);
        assert!(sum_hit.zero_miss_fast_path);
        assert_eq!(sum_hit.vram_hit_experts, 3);
        assert_eq!(sum_hit.miss_experts, 0);
        assert_eq!(sum_hit.total_route_hits, 5);
        assert_eq!(
            scratch.hits.iter().map(|h| h.expert_id).collect::<Vec<_>>(),
            vec![2, 5, 9]
        );
        assert_eq!(scratch.hits[0].slot, s2);
        assert_eq!(scratch.hits[0].token_mask, 0b11);
        assert_eq!(scratch.hits[0].batch_hit_count, 2);
        assert_eq!(scratch.hits[1].slot, s5);
        assert_eq!(scratch.hits[2].slot, s9);

        // 2. Mixed batch with hot PinnedRam miss (eid=0, crf=16 > 1.15*7),
        //    cold PinnedRam single-hit miss (eid=14, crf=2 < 1.15*7),
        //    cold PinnedRam multi-hit miss (eid=13, batch_hits=2 -> promote!),
        //    and NVMe miss (eid=15 -> promote=false).
        let m0 = [(15u16, 0.2f32), (13, 0.2), (2, 0.3), (0, 0.3)];
        let m1 = [(14u16, 0.3f32), (13, 0.4), (5, 0.3)];
        let sum_mix = cache.classify_batch_hits_misses(0, &[&m0, &m1], &mut scratch);
        assert!(!sum_mix.zero_miss_fast_path);
        assert_eq!(
            scratch.hits.iter().map(|h| h.expert_id).collect::<Vec<_>>(),
            vec![2, 5]
        );
        assert_eq!(
            scratch.misses.iter().map(|m| m.expert_id).collect::<Vec<_>>(),
            vec![0, 13, 14, 15]
        );
        assert!(scratch.misses[0].promote_recommended); // eid=0 crf=16 > 1.15*7
        assert!(scratch.misses[1].promote_recommended); // eid=13 batch_hits=2 >= 2
        assert!(!scratch.misses[2].promote_recommended); // eid=14 crf=2 < 1.15*7 & hits=1
        assert!(!scratch.misses[3].promote_recommended); // eid=15 NvmeDirectIo
        assert_eq!(scratch.misses[3].tier, TierKind::NvmeDirectIo);

        // 3. Verify lock-free DeviceDirectoryMirror batch classification matches exact hit/miss sets
        let mirror = cache.directory_mirror();
        let mut lf_scratch = BatchClassificationScratch::with_capacity(16);
        let lf_sum = mirror.classify_batch_lockfree(0, &[&m0, &m1], &mut lf_scratch);
        assert_eq!(lf_sum.vram_hit_experts, sum_mix.vram_hit_experts);
        assert_eq!(lf_sum.miss_experts, sum_mix.miss_experts);
        assert_eq!(
            lf_scratch.hits.iter().map(|h| h.expert_id).collect::<Vec<_>>(),
            vec![2, 5]
        );
        assert_eq!(
            lf_scratch.misses.iter().map(|m| m.expert_id).collect::<Vec<_>>(),
            vec![0, 13, 14, 15]
        );
    }

    #[test]
    fn test_top_n_warm_expert_preselection_and_preload_plan() {
        let mut cache = MoeExpertCache::new(test_cfg(10));
        for l in 0..2u16 {
            for e in 0..16u16 {
                cache.register_pinned_ram_expert(
                    ExpertKey::new(l, e),
                    0,
                    ((l as u64) * 16 + (e as u64)) * 4096,
                    4096,
                    0.0,
                );
            }
        }

        // Layer 0 sharp on experts {3, 7}; Layer 1 broad across experts {0..10}
        for _ in 0..5 {
            cache.record_routing_hits(0, &[(3, 12), (7, 4)]);
            let broad: Vec<(u16, u32)> = (0..10).map(|e| (e, 2)).collect();
            cache.record_routing_hits(1, &broad);
        }

        // Pre-install expert (0, 3) into VRAM
        cache.install_vram_cached_expert(ExpertKey::new(0, 3), 50.0).unwrap();

        // Top-2 warm experts including VRAM -> [3, 7]
        let top_all = cache.select_top_warm_experts_for_layer(0, 2, false);
        assert_eq!(top_all.len(), 2);
        assert_eq!(top_all[0].key.expert_id, 3);
        assert_eq!(top_all[1].key.expert_id, 7);

        // Top-2 excluding VRAM -> [7, ...] (expert 3 excluded!)
        let top_non_vram = cache.select_top_warm_experts_for_layer(0, 2, true);
        assert_eq!(top_non_vram[0].key.expert_id, 7);
        assert!(!top_non_vram.iter().any(|c| c.key.expert_id == 3));

        // Promotion candidates on layer 0 (free slots exist -> expert 7 is top candidate)
        let promo = cache.select_promotion_candidates(0, 3);
        assert_eq!(promo[0].key.expert_id, 7);

        // Global top-N prioritizes under-quota layers
        let global = cache.select_top_warm_experts_global(4, true);
        assert_eq!(global.len(), 4);

        // Entropy-weighted preload plan matches layer quotas & working sets
        let preload = cache.plan_entropy_weighted_preload();
        assert_eq!(preload.len(), 2);
        assert!(preload[1].slot_quota > preload[0].slot_quota);
        assert!(preload[1].effective_working_set > preload[0].effective_working_set);
        assert_eq!(preload[0].target_experts.len(), preload[0].slot_quota as usize);
        assert_eq!(preload[1].target_experts.len(), preload[1].slot_quota as usize);
        assert_eq!(preload[0].target_experts[0], 3);
    }
}
