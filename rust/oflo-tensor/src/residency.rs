//! Safe, ABA-guarded, `Send + Sync` 3-Tier Expert Residency state machine.
//!
//! Zero raw pointers: host RAM arenas are addressed via `(arena_id, offset)` and VRAM cache
//! slots carry a monotonic generation tag (`CacheSlotId { index, generation }`) preventing ABA
//! races during concurrent eviction/promotion.

use serde::{Deserialize, Serialize};

/// Canonical key for a routed MoE expert. Derived `Ord` orders strictly by `(layer, expert_id)`
/// for deterministic ascending-`expert_id` FP32 hybrid accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert_id: u16,
}

impl ExpertKey {
    #[inline]
    pub const fn new(layer: u16, expert_id: u16) -> Self {
        Self { layer, expert_id }
    }
}

/// ABA-safe generation-tagged handle to a dynamic VRAM expert cache slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CacheSlotId {
    pub index: u32,
    pub generation: u32,
}

impl CacheSlotId {
    #[inline]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    #[inline]
    pub const fn next_generation(self) -> Self {
        Self {
            index: self.index,
            generation: self.generation.wrapping_add(1),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TierKind {
    VramStatic,
    VramCached,
    PinnedRam,
    NvmeDirectIo,
    InFlight,
    RemoteRpc,
}

/// Authoritative physical residency state of every routed MoE expert slab (`[gate, up, down]`).
/// Strictly `Send + Sync + Copy` with zero raw pointers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ExpertResidency {
    VramStatic {
        device_id: u8,
        dev_ptr: u64,
        byte_len: u32,
    },
    VramCached {
        device_id: u8,
        slot: CacheSlotId,
        dev_ptr: u64,
        crf_score: f32,
        last_step: u64,
        pin_count: u16,
    },
    PinnedRam {
        arena_id: u16,
        offset: u64,
        byte_len: u32,
        crf_score: f32,
        last_step: u64,
    },
    NvmeDirectIo {
        file_id: u16,
        sector_offset_4k: u64,
        aligned_len: u32,
        exact_len: u32,
    },
    InFlightNvmeToRam {
        io_ticket: u64,
        target_arena: u16,
        target_offset: u64,
    },
    InFlightRamToVram {
        dma_event_id: u32,
        target_slot: CacheSlotId,
        src_arena: u16,
        src_offset: u64,
    },
    RemoteRpc {
        node_id: u16,
        stage_id: u16,
        byte_len: u32,
    },
}

impl ExpertResidency {
    pub const fn tier_kind(self) -> TierKind {
        match self {
            Self::VramStatic { .. } => TierKind::VramStatic,
            Self::VramCached { .. } => TierKind::VramCached,
            Self::PinnedRam { .. } => TierKind::PinnedRam,
            Self::NvmeDirectIo { .. } => TierKind::NvmeDirectIo,
            Self::InFlightNvmeToRam { .. } | Self::InFlightRamToVram { .. } => TierKind::InFlight,
            Self::RemoteRpc { .. } => TierKind::RemoteRpc,
        }
    }

    pub const fn is_gpu_resident(self) -> bool {
        matches!(self, Self::VramStatic { .. } | Self::VramCached { .. })
    }

    pub const fn is_in_flight(self) -> bool {
        matches!(
            self,
            Self::InFlightNvmeToRam { .. } | Self::InFlightRamToVram { .. }
        )
    }

    pub const fn can_evict_from_vram(self) -> bool {
        matches!(self, Self::VramCached { pin_count: 0, .. })
    }

    pub const fn vram_dev_ptr(self) -> Option<u64> {
        match self {
            Self::VramStatic { dev_ptr, .. } | Self::VramCached { dev_ptr, .. } => Some(dev_ptr),
            _ => None,
        }
    }
}

/// Anti-thrash LFU-CRF promotion filter from the approved plan:
/// promote a Tier-2/3 expert into `VramCached` ONLY when `candidate_crf > 1.15 * victim_crf`
/// OR when the current speculative batch hits that expert at least twice (`batch_hit_count >= 2`).
pub const CRF_ADMISSION_HYSTERESIS: f32 = 1.15;

#[inline]
pub fn should_admit_vram_promotion(
    candidate_crf: f32,
    victim_crf: f32,
    batch_hit_count: u32,
) -> bool {
    batch_hit_count >= 2 || candidate_crf > victim_crf * CRF_ADMISSION_HYSTERESIS
}

/// Decayed CRF update: `S_new = S_old * 2^(-(step - last_step) / half_life) + weight`.
#[inline]
pub fn decay_crf_score(old_score: f32, last_step: u64, current_step: u64, half_life: f32, add: f32) -> f32 {
    let dt = current_step.saturating_sub(last_step) as f32;
    let decay = if half_life > 0.0 {
        (-dt / half_life).exp2()
    } else {
        1.0
    };
    old_score * decay + add
}

// Compile-time proof that ExpertResidency is strictly Send + Sync (zero raw pointers).
const _: () = {
    const fn assert_send_sync<T: Send + Sync + Copy>() {}
    assert_send_sync::<ExpertResidency>();
    assert_send_sync::<CacheSlotId>();
    assert_send_sync::<ExpertKey>();
};
