//! `oflo-tier`: 3-Tier VRAM / Pinned-DDR5 / NVMe Residency Manager for Oflo v8.
//!
//! Combines:
//! - Live Windows DXGI `IDXGIAdapter3::QueryVideoMemoryInfo` WDDM zero-spill VRAM budget guard
//! - ABA-safe page-locked DDR5 slab pool (`CU_MEMHOSTALLOC_DEVICEMAP` cached or host `VirtualAlloc`)
//! - Entropy-Weighted Per-Layer LFU-CRF dynamic `VramCached` MoE cache with pin & in-flight guards
//! - Speculative batch expert-union coalescer (`U_eff(m)`) in canonical ascending `expert_id` order
//! - Lossless cross-layer shadow-router lookahead predictor
//! - Online `c*` DDR5-AVX512 vs PCIe-Gen5-DMA split controller
//! - Batched DirectIO / Win11 `IoRing` NVMe -> PinnedRAM prefetch coordinator.

pub mod moe_cache;
pub mod moe_lookahead;
pub mod pinned_pool;
pub mod prefetch;
pub mod ram_pcie_split;
pub mod union_batch;
pub mod wddm_budget;

pub use moe_cache::{MoeCacheConfig, MoeCacheStats, MoeExpertCache, PromotionPlan};
pub use moe_lookahead::{LookaheadPrefetchRequest, LookaheadTelemetry, ShadowRouterLookahead};
pub use pinned_pool::{PinnedArenaKind, PinnedRamPool, PinnedSlabHandle};
pub use prefetch::{PrefetchedExpertSlab, TierPrefetchCoordinator};
pub use ram_pcie_split::{
    ColdPartitionDecision, OnlineSplitController, SplitControllerConfig, SplitTelemetrySnapshot,
    StepSplitTelemetry,
};
pub use union_batch::{
    build_union_batch_plan, CoalescedExpertWork, UnionBatchPlan, MAX_UNION_BATCH_TOKENS,
};
pub use wddm_budget::{
    compute_dynamic_usable_vram, dynamic_wddm_reserve_floor, query_primary_dxgi_memory_info,
    DxgiPollTelemetry, DxgiVideoMemorySample, ElasticWddmPolicy, ModelVramPlan, VramPressureAction,
    VramPressureLevel, WddmBudgetGuard, WddmVramGuard, DYNAMIC_WDDM_EXTRA_MARGIN_BYTES,
    DYNAMIC_WDDM_MAX_RESERVE_BYTES, DYNAMIC_WDDM_MIN_RESERVE_BYTES, MIB, NVIDIA_VENDOR_ID,
};

use oflo_tensor::{BudgetError, ExpertKey};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TierError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("oflo-bw error: {0}")]
    Bw(#[from] oflo_bw::BwError),
    #[error("oflo-cuda error: {0}")]
    Cuda(#[from] oflo_cuda::CudaError),
    #[error("WDDM VRAM budget error: {0}")]
    Budget(#[from] BudgetError),
    #[error("DXGI error: {0}")]
    Dxgi(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("pinned DDR5 pool exhausted (arena {arena_id}, capacity {capacity} slabs)")]
    PinnedPoolExhausted { arena_id: u16, capacity: usize },
    #[error("expert {0:?} not registered in MoeExpertCache")]
    ExpertNotFound(ExpertKey),
    #[error("stale ABA generation on slot {slot_index}: expected {expected}, got {actual}")]
    StaleSlotGeneration {
        slot_index: u32,
        expected: u32,
        actual: u32,
    },
    #[error("invalid residency transition for {key:?}: {detail}")]
    InvalidStateTransition { key: ExpertKey, detail: String },
}

#[cfg(test)]
mod tests {
    use super::*;
    use oflo_bw::{
        NvmeDirectReader, OfloBwCache, OfloBwCacheConfig, SyntheticExpertInput, TargetSmTrack,
    };
    use oflo_tensor::{ExpertResidency, QuantFormat};

    #[test]
    fn test_end_to_end_3tier_nvme_to_pinned_ram_to_vram_lifecycle() {
        // 1. Build a real atomic .oflo-bw file with 2 MoE experts (IQ3_S gate/up, IQ4_XS down)
        let dir = tempfile::tempdir().expect("tempdir");
        let bw_cfg = OfloBwCacheConfig::new(dir.path(), TargetSmTrack::Sm120GeForce);
        let ffn_dim = 256usize;
        let hidden_dim = 256usize;
        let gu_len = QuantFormat::IQ3S.raw_matrix_bytes(ffn_dim as u64, hidden_dim as u64) as usize;
        let dn_len = QuantFormat::IQ4XS.raw_matrix_bytes(hidden_dim as u64, ffn_dim as u64) as usize;

        let experts = vec![
            SyntheticExpertInput {
                layer_idx: 0,
                expert_idx: 3,
                hidden_dim,
                ffn_dim,
                gate_up_quant: QuantFormat::IQ3S,
                down_quant: QuantFormat::IQ4XS,
                gate_raw: vec![0x11; gu_len],
                up_raw: vec![0x22; gu_len],
                down_raw: vec![0x33; dn_len],
            },
            SyntheticExpertInput {
                layer_idx: 0,
                expert_idx: 9,
                hidden_dim,
                ffn_dim,
                gate_up_quant: QuantFormat::IQ3S,
                down_quant: QuantFormat::IQ4XS,
                gate_raw: vec![0x44; gu_len],
                up_raw: vec![0x55; gu_len],
                down_raw: vec![0x66; dn_len],
            },
        ];
        let bw_file =
            OfloBwCache::build_synthetic(&bw_cfg, [0x77; 32], &[], &experts, Vec::new()).unwrap();

        // 2. Register both experts initially in Tier-3 NvmeDirectIo
        let e3 = ExpertKey::new(0, 3);
        let e9 = ExpertKey::new(0, 9);
        let s3 = bw_file.expert(e3).unwrap();
        let s9 = bw_file.expert(e9).unwrap();

        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 1,
            num_experts_per_layer: 16,
            total_vram_slots: 1,
            vram_base_dev_ptr: 0x8000_0000,
            vram_slot_stride_bytes: s3.slab.aligned_4k_bytes as u64,
            crf_half_life_steps: 32.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 50,
        });
        cache.register_nvme_expert(
            e3,
            0,
            s3.file_offset_4k,
            s3.slab.aligned_4k_bytes,
            s3.slab.exact_bytes,
        );
        cache.register_nvme_expert(
            e9,
            0,
            s9.file_offset_4k,
            s9.slab.aligned_4k_bytes,
            s9.slab.exact_bytes,
        );

        // 3. DirectIO prefetch both experts from .oflo-bw into Tier-2 PinnedRamPool
        let reader = NvmeDirectReader::open(bw_file.path(), 32).expect("DirectIO open .oflo-bw");
        let mut ram_pool =
            PinnedRamPool::new_host(0, 4, s3.slab.aligned_4k_bytes as usize).unwrap();
        let coordinator = TierPrefetchCoordinator::new();
        let reqs = vec![
            LookaheadPrefetchRequest {
                key: e3,
                predicted_score: 5.0,
                rank: 0,
            },
            LookaheadPrefetchRequest {
                key: e9,
                predicted_score: 8.0,
                rank: 1,
            },
        ];
        let fetched = coordinator
            .prefetch_cold_experts_to_pinned_ram(&reqs, &bw_file, &reader, &mut ram_pool, &mut cache)
            .expect("DirectIO prefetch -> PinnedRam");
        assert_eq!(fetched.len(), 2);
        assert!(matches!(
            cache.residency(e3),
            Some(ExpertResidency::PinnedRam { .. })
        ));
        assert!(matches!(
            cache.residency(e9),
            Some(ExpertResidency::PinnedRam { .. })
        ));

        // Verify slab bytes in PinnedRamPool match .oflo-bw verbatim!
        let ref_slab3 = bw_file.read_expert_slab(e3, true).unwrap();
        assert_eq!(
            &ram_pool.slab_slice(fetched[0].handle).unwrap()[..ref_slab3.len()],
            ref_slab3.as_slice()
        );

        // 4. Promote e3 into Tier-1 VramCached, then evict with e9 (> 1.15x CRF) -> ABA gen bumps!
        let p3 = cache.begin_ram_to_vram_promotion(e3, 1, 1).unwrap().unwrap();
        assert!(matches!(
            cache.residency(e3),
            Some(ExpertResidency::InFlightRamToVram { .. })
        ));
        let ptr3 = cache.complete_ram_to_vram(e3, p3.target_slot, 5.0).unwrap();
        assert_eq!(ptr3, 0x8000_0000);

        // e9 has CRF 8.0 > 1.15 * 5.0 -> admitted, evicting e3 back to PinnedRam!
        let p9 = cache.begin_ram_to_vram_promotion(e9, 2, 1).unwrap().unwrap();
        assert_eq!(p9.evicted_victim, Some(e3));
        assert_eq!(p9.target_slot.generation, p3.target_slot.generation + 1);
        cache.complete_ram_to_vram(e9, p9.target_slot, 8.0).unwrap();
        assert!(matches!(
            cache.residency(e9),
            Some(ExpertResidency::VramCached { .. })
        ));
        assert!(matches!(
            cache.residency(e3),
            Some(ExpertResidency::PinnedRam { .. })
        ));
    }
}
