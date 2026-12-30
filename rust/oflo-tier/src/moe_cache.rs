//! ABA-Safe, Pin-Guarded, Entropy-Weighted Per-Layer LFU-CRF Dynamic `VramCached` MoE Cache.
//!
//! Enforces every residency invariant from the approved plan:
//! - Monotonic `CacheSlotId { index, generation }` preventing ABA reuse races
//! - Explicit `pin_count` blocking eviction of active in-use CUDA/CPU experts
//! - Explicit `InFlightNvmeToRam` and `InFlightRamToVram` state transitions
//! - Anti-thrash promotion filter (`candidate_crf > 1.15 * victim_crf || batch_hit_count >= 2`)
//! - Empirical per-layer routing Shannon entropy `H_l` reallocating VRAM slots away from
//!   low-entropy narrow-Zipf layers toward high-entropy flat layers.

use crate::TierError;
use oflo_tensor::{
    decay_crf_score, should_admit_vram_promotion, CacheSlotId, ExpertKey, ExpertResidency,
};
use rustc_hash::FxHashMap;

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

#[derive(Debug, Clone)]
struct VramSlotMeta {
    slot: CacheSlotId,
    dev_ptr: u64,
    owner: Option<ExpertKey>,
    reserved_for: Option<ExpertKey>,
}

/// Authoritative 3-tier MoE expert residency controller (`VramStatic` / `VramCached` /
/// `PinnedRam` / `NvmeDirectIo` / `InFlight*`).
pub struct MoeExpertCache {
    cfg: MoeCacheConfig,
    residency: FxHashMap<ExpertKey, ExpertResidency>,
    backing_nvme: FxHashMap<ExpertKey, (u16, u64, u32, u32)>, // (file_id, offset_4k, aligned, exact)
    backing_ram: FxHashMap<ExpertKey, (u16, u64, u32)>,       // (arena_id, offset, byte_len)
    slots: Vec<VramSlotMeta>,
    layer_slot_quotas: Vec<u32>,
    layer_vram_counts: Vec<u32>,
    layer_routing_hist: Vec<Vec<u32>>,
    layer_entropies: Vec<f32>,
    step_counter: u64,
    stats: MoeCacheStats,
}

impl MoeExpertCache {
    pub fn new(cfg: MoeCacheConfig) -> Self {
        let n_layers = cfg.num_layers as usize;
        let n_experts = cfg.num_experts_per_layer as usize;

        let mut slots = Vec::with_capacity(cfg.total_vram_slots as usize);
        for i in 0..cfg.total_vram_slots {
            slots.push(VramSlotMeta {
                slot: CacheSlotId::new(i, 1),
                dev_ptr: cfg.vram_base_dev_ptr + (i as u64) * cfg.vram_slot_stride_bytes,
                owner: None,
                reserved_for: None,
            });
        }

        // Initial uniform per-layer slot quotas
        let mut layer_slot_quotas = vec![0u32; n_layers];
        if n_layers > 0 {
            let base = cfg.total_vram_slots / (n_layers as u32);
            let rem = cfg.total_vram_slots % (n_layers as u32);
            for (l, q) in layer_slot_quotas.iter_mut().enumerate() {
                *q = base + u32::from((l as u32) < rem);
            }
        }

        Self {
            residency: FxHashMap::default(),
            backing_nvme: FxHashMap::default(),
            backing_ram: FxHashMap::default(),
            slots,
            layer_slot_quotas,
            layer_vram_counts: vec![0; n_layers],
            layer_routing_hist: vec![vec![0u32; n_experts]; n_layers],
            layer_entropies: vec![0.0f32; n_layers],
            step_counter: 0,
            stats: MoeCacheStats::default(),
            cfg,
        }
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
        self.backing_nvme
            .insert(key, (file_id, sector_offset_4k, aligned_len, exact_len));
        self.residency.insert(
            key,
            ExpertResidency::NvmeDirectIo {
                file_id,
                sector_offset_4k,
                aligned_len,
                exact_len,
            },
        );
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
        self.backing_ram.insert(key, (arena_id, offset, byte_len));
        self.residency.insert(
            key,
            ExpertResidency::PinnedRam {
                arena_id,
                offset,
                byte_len,
                crf_score: initial_crf,
                last_step: self.step_counter,
            },
        );
    }

    /// Registers a permanently pinned `VramStatic` expert (never evicted).
    pub fn register_vram_static_expert(&mut self, key: ExpertKey, dev_ptr: u64, byte_len: u32) {
        self.residency.insert(
            key,
            ExpertResidency::VramStatic {
                device_id: self.cfg.device_id,
                dev_ptr,
                byte_len,
            },
        );
    }

    #[inline]
    pub fn residency(&self, key: ExpertKey) -> Option<ExpertResidency> {
        self.residency.get(&key).copied()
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
    pub fn layer_entropies(&self) -> &[f32] {
        &self.layer_entropies
    }

    #[inline]
    pub fn current_step(&self) -> u64 {
        self.step_counter
    }

    /// Records a decode/prefill routing step for `layer`, updating decayed LFU-CRF scores,
    /// hit/miss telemetry, and periodic Entropy-Weighted Per-Layer slot rebalancing.
    pub fn record_routing_hits(&mut self, layer: u16, experts: &[(u16, u32)]) {
        self.step_counter += 1;
        let step = self.step_counter;
        let half_life = self.cfg.crf_half_life_steps;

        for &(expert_id, batch_hits) in experts {
            if let Some(hist) = self.layer_routing_hist.get_mut(layer as usize) {
                if let Some(c) = hist.get_mut(expert_id as usize) {
                    *c = c.saturating_add(batch_hits.max(1));
                }
            }

            let key = ExpertKey::new(layer, expert_id);
            if let Some(res) = self.residency.get_mut(&key) {
                match res {
                    ExpertResidency::VramStatic { .. } => {
                        self.stats.vram_hits += 1;
                    }
                    ExpertResidency::VramCached {
                        crf_score,
                        last_step,
                        ..
                    } => {
                        *crf_score = decay_crf_score(
                            *crf_score,
                            *last_step,
                            step,
                            half_life,
                            batch_hits.max(1) as f32,
                        );
                        *last_step = step;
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
                            batch_hits.max(1) as f32,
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
        }

        if self.cfg.entropy_rebalance_interval > 0
            && self.step_counter.is_multiple_of(self.cfg.entropy_rebalance_interval)
        {
            self.rebalance_entropy_quotas();
        }
    }

    /// Recomputes per-layer routing Shannon entropy `H_l = -sum p_i log2(p_i)` and shifts
    /// `VramCached` slot quotas proportionally toward high-entropy layers.
    pub fn rebalance_entropy_quotas(&mut self) {
        let n_layers = self.layer_routing_hist.len();
        if n_layers == 0 {
            return;
        }

        let mut weights = vec![0.0f64; n_layers];
        let mut total_w = 0.0f64;
        for (l, hist) in self.layer_routing_hist.iter().enumerate() {
            let sum: u64 = hist.iter().map(|&c| c as u64).sum();
            let h = if sum == 0 {
                1.0f64
            } else {
                let inv = 1.0 / (sum as f64);
                let mut ent = 0.0f64;
                for &c in hist {
                    if c > 0 {
                        let p = (c as f64) * inv;
                        ent -= p * p.log2();
                    }
                }
                ent
            };
            self.layer_entropies[l] = h as f32;
            let w = h.max(0.05);
            weights[l] = w;
            total_w += w;
        }

        let min_per = self
            .cfg
            .min_slots_per_layer
            .min(self.cfg.total_vram_slots / (n_layers as u32));
        let reserved_floor = min_per * (n_layers as u32);
        let distributable = self.cfg.total_vram_slots.saturating_sub(reserved_floor);

        let mut assigned = 0u32;
        for (l, q) in self.layer_slot_quotas.iter_mut().enumerate() {
            let extra = if total_w > 0.0 {
                ((weights[l] / total_w) * (distributable as f64)).floor() as u32
            } else {
                0
            };
            *q = min_per + extra;
            assigned += *q;
        }

        // Distribute rounding remainder to highest-entropy layers
        let mut rem = self.cfg.total_vram_slots.saturating_sub(assigned);
        let mut order: Vec<usize> = (0..n_layers).collect();
        order.sort_by(|&a, &b| {
            weights[b]
                .partial_cmp(&weights[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for &l in &order {
            if rem == 0 {
                break;
            }
            self.layer_slot_quotas[l] += 1;
            rem -= 1;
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
        let Some(res) = self.residency.get_mut(&key) else {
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
                detail: format!("cannot pin non-VramCached expert in state {:?}", other.tier_kind()),
            }),
        }
    }

    /// Releases a pin acquired via `pin_vram_expert`.
    pub fn unpin_vram_expert(
        &mut self,
        key: ExpertKey,
        expected_slot: CacheSlotId,
    ) -> Result<(), TierError> {
        let Some(res) = self.residency.get_mut(&key) else {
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
        let Some(cur) = self.residency.get(&key).copied() else {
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
        self.residency.insert(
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
        let Some(cur) = self.residency.get(&key).copied() else {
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
                detail: format!(
                    "io_ticket mismatch: expected {io_ticket}, got {expected_ticket}"
                ),
            });
        }
        self.backing_ram.insert(key, (target_arena, target_offset, byte_len));
        self.residency.insert(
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

    /// Attempts to promote a `PinnedRam` expert into `VramCached` (`PinnedRam -> InFlightRamToVram`).
    ///
    /// Enforces:
    /// 1. Free slot preference before eviction.
    /// 2. Anti-thrash admission filter (`candidate_crf > 1.15 * victim_crf || batch_hit_count >= 2`).
    /// 3. Never evicts slots with `pin_count > 0` or an in-flight reservation.
    /// 4. Monotonic `CacheSlotId::next_generation()` on victim eviction to stop ABA races.
    pub fn begin_ram_to_vram_promotion(
        &mut self,
        key: ExpertKey,
        dma_event_id: u32,
        batch_hit_count: u32,
    ) -> Result<Option<PromotionPlan>, TierError> {
        let Some(cur) = self.residency.get(&key).copied() else {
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
            self.cfg.crf_half_life_steps,
            0.0,
        );

        // 1. Prefer any completely free unreserved VRAM slot
        if let Some(free_idx) = self
            .slots
            .iter()
            .position(|s| s.owner.is_none() && s.reserved_for.is_none())
        {
            let target_slot = self.slots[free_idx].slot;
            let target_dev_ptr = self.slots[free_idx].dev_ptr;
            self.slots[free_idx].reserved_for = Some(key);
            self.residency.insert(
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

        // 2. Choose lowest-CRF unpinned victim, preferring layers currently over their entropy quota
        let mut best_victim: Option<(usize, ExpertKey, f32, bool)> = None;
        for (idx, meta) in self.slots.iter().enumerate() {
            if meta.reserved_for.is_some() {
                continue;
            }
            let Some(v_key) = meta.owner else { continue };
            let Some(v_res) = self.residency.get(&v_key).copied() else {
                continue;
            };
            if !v_res.can_evict_from_vram() {
                continue; // pin_count > 0!
            }
            let ExpertResidency::VramCached {
                crf_score: v_crf_raw,
                last_step: v_step,
                ..
            } = v_res
            else {
                continue;
            };
            let v_crf = decay_crf_score(
                v_crf_raw,
                v_step,
                self.step_counter,
                self.cfg.crf_half_life_steps,
                0.0,
            );
            let vl = v_key.layer as usize;
            let over_quota = self.layer_vram_counts.get(vl).copied().unwrap_or(0)
                > self.layer_slot_quotas.get(vl).copied().unwrap_or(u32::MAX);

            let better = match best_victim {
                None => true,
                Some((_, _, prev_crf, prev_over)) => {
                    (over_quota && !prev_over) || (over_quota == prev_over && v_crf < prev_crf)
                }
            };
            if better {
                best_victim = Some((idx, v_key, v_crf, over_quota));
            }
        }

        let Some((v_idx, v_key, v_crf, _)) = best_victim else {
            // Every VRAM slot is pinned or in-flight right now -> stay in PinnedRam / execute on CPU!
            return Ok(None);
        };

        // 3. Anti-thrash admission gate (1.15x hysteresis or batch_hit_count >= 2)
        if !should_admit_vram_promotion(cand_crf, v_crf, batch_hit_count) {
            self.stats.promotions_rejected_hysteresis += 1;
            return Ok(None);
        }

        // 4. Evict victim cleanly: bump slot ABA generation, demote victim to PinnedRam or Nvme
        self.demote_vram_victim(v_idx, v_key, v_crf);

        let new_slot = self.slots[v_idx].slot;
        let target_dev_ptr = self.slots[v_idx].dev_ptr;
        self.slots[v_idx].reserved_for = Some(key);
        self.residency.insert(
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

    /// Completes an async H2D DMA (`InFlightRamToVram -> VramCached`).
    pub fn complete_ram_to_vram(
        &mut self,
        key: ExpertKey,
        expected_slot: CacheSlotId,
        crf_score: f32,
    ) -> Result<u64, TierError> {
        let Some(cur) = self.residency.get(&key).copied() else {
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
        let meta = &mut self.slots[target_slot.index as usize];
        meta.owner = Some(key);
        meta.reserved_for = None;
        let dev_ptr = meta.dev_ptr;
        if let Some(c) = self.layer_vram_counts.get_mut(key.layer as usize) {
            *c += 1;
        }
        self.residency.insert(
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
        Ok(dev_ptr)
    }

    fn demote_vram_victim(&mut self, slot_idx: usize, v_key: ExpertKey, v_crf: f32) {
        let meta = &mut self.slots[slot_idx];
        meta.owner = None;
        meta.slot = meta.slot.next_generation();
        if let Some(c) = self.layer_vram_counts.get_mut(v_key.layer as usize) {
            *c = c.saturating_sub(1);
        }
        self.stats.evictions += 1;

        if let Some(&(arena_id, offset, byte_len)) = self.backing_ram.get(&v_key) {
            self.residency.insert(
                v_key,
                ExpertResidency::PinnedRam {
                    arena_id,
                    offset,
                    byte_len,
                    crf_score: v_crf,
                    last_step: self.step_counter,
                },
            );
        } else if let Some(&(file_id, sector_offset_4k, aligned_len, exact_len)) =
            self.backing_nvme.get(&v_key)
        {
            self.residency.insert(
                v_key,
                ExpertResidency::NvmeDirectIo {
                    file_id,
                    sector_offset_4k,
                    aligned_len,
                    exact_len,
                },
            );
        } else {
            self.residency.remove(&v_key);
        }
    }
}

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
    }
}
