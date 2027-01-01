//! Oflo v8 Core Tensor Domain Types (`oflo-tensor`).
//!
//! Strictly leaf crate (zero internal workspace dependencies) shared across `oflo-gguf`,
//! `oflo-bw`, `oflo-cuda`, `oflo-cpu`, `oflo-kv`, `oflo-tier`, `oflo-rpc`, and `oflo-engine`.

pub mod arch;
pub mod budget;
pub mod dtype;
pub mod residency;
pub mod span;

pub use arch::{ArchFamily, DeviceCaps, FfnBlockKind, HyperConnSpec, LayerBlockKind, ModelArchKind};
pub use budget::{BudgetError, VramAllocationKind, WddmVramBudget};
pub use dtype::{
    ActivationDtype, KvDtype, QuantCapabilityMask, QuantFormat, RepackLayout, RoPeMode,
    RopePairing, RopeScalingKind, OFLO_TILE128_K_128, OFLO_TILE128_K_256, OFLO_TILE128_ROWS,
};
pub use residency::{
    decay_crf_score, should_admit_vram_promotion, CacheSlotId, ExpertKey, ExpertResidency,
    TierKind, CRF_ADMISSION_HYSTERESIS,
};
pub use span::{
    align_down_4k, align_up_4k, DirectIoSpan, ExpertSlabLayout, TensorFileSpan, SECTOR_SIZE_4K,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dual_track_blackwell_tmem_invariant() {
        // Consumer/Workstation Blackwell MUST NEVER report TMEM
        let sm120 = DeviceCaps::new(ArchFamily::BlackwellSm120, 0, 84, 16 * 1024 * 1024 * 1024, 40 * 1024 * 1024);
        assert!(!sm120.has_tmem);
        assert!(sm120.has_mxfp4_mma);
        assert!(sm120.has_tma);

        let sm121 = DeviceCaps::new(ArchFamily::BlackwellSm121, 0, 48, 128 * 1024 * 1024 * 1024, 0);
        assert!(!sm121.has_tmem);
        assert!(sm121.has_mxfp4_mma);

        // Datacenter Blackwell B100/B200/B300 MUST report TMEM
        let sm100 = DeviceCaps::new(ArchFamily::BlackwellSm100, 0, 148, 192 * 1024 * 1024 * 1024, 0);
        assert!(sm100.has_tmem);
        let sm103 = DeviceCaps::new(ArchFamily::BlackwellSm103, 0, 160, 288 * 1024 * 1024 * 1024, 0);
        assert!(sm103.has_tmem);

        // Ampere/Ada fallback
        let sm89 = DeviceCaps::new(ArchFamily::AdaSm89, 0, 128, 24 * 1024 * 1024 * 1024, 0);
        assert!(!sm89.has_tmem);
        assert!(!sm89.has_mxfp4_mma);
        assert!(sm89.has_fp8_mma);
    }

    #[test]
    fn test_quant_discriminants_and_zero_bloat_tile128() {
        assert_eq!(QuantFormat::F32 as u16, 0);
        assert_eq!(QuantFormat::F16 as u16, 1);
        assert_eq!(QuantFormat::Q8_0 as u16, 8);
        assert_eq!(QuantFormat::Q4K as u16, 12);
        assert_eq!(QuantFormat::Q5K as u16, 13);
        assert_eq!(QuantFormat::Q6K as u16, 14);
        assert_eq!(QuantFormat::IQ2XXS as u16, 16);
        assert_eq!(QuantFormat::IQ2XS as u16, 17);
        assert_eq!(QuantFormat::IQ3XXS as u16, 18);
        assert_eq!(QuantFormat::IQ1S as u16, 19);
        assert_eq!(QuantFormat::IQ4NL as u16, 20);
        assert_eq!(QuantFormat::IQ3S as u16, 21);
        assert_eq!(QuantFormat::IQ2S as u16, 22);
        assert_eq!(QuantFormat::IQ4XS as u16, 23);
        assert_eq!(QuantFormat::IQ1M as u16, 29);
        assert_eq!(QuantFormat::BF16 as u16, 30);
        assert_eq!(QuantFormat::MXFP4 as u16, 39);
        assert_eq!(QuantFormat::NVFP4 as u16, 40);
        assert_eq!(QuantFormat::FP8E4M3 as u16, 43);
        assert_eq!(QuantFormat::from_ggml_type(40), Some(QuantFormat::NVFP4));
        assert_eq!(QuantFormat::from_ggml_type(43), Some(QuantFormat::FP8E4M3));
        assert_eq!(QuantFormat::from_ggml_type(41), None);
        assert_eq!(QuantFormat::from_ggml_type(42), None);
        assert_eq!(QuantFormat::NVFP4.block_elems(), 64);
        assert_eq!(QuantFormat::NVFP4.block_bytes(), 36);
        assert_eq!(QuantFormat::NVFP4.tile128_k(), 128);
        assert_eq!(QuantFormat::NVFP4.tile128_bytes(), 2304);
        assert_eq!(QuantFormat::FP8E4M3.block_elems(), 1);
        assert_eq!(QuantFormat::FP8E4M3.block_bytes(), 1);
        assert!(!QuantFormat::FP8E4M3.is_quantized());
        assert!(QuantFormat::NVFP4.is_quantized());

        // Verify 0.0% byte bloat for every quantized format at 32-row aligned shapes
        for &q in QuantFormat::ALL {
            assert_eq!(QuantFormat::from_ggml_type(q as u32), Some(q));
            if q.is_quantized() {
                let raw = q.raw_matrix_bytes(512, 2048);
                let tile128 = q.tile128_matrix_bytes(512, 2048);
                assert_eq!(raw, tile128, "expected 0% byte bloat for {q:?}");
                assert_eq!(q.tile128_bytes() % 64, 0, "Tile128 must be 64B aligned for {q:?}");
            }
        }
    }

    #[test]
    fn test_wddm_vram_budget_rtx5080_qwen4_exact_plan() {
        let mib = 1024u64 * 1024;
        let mut budget = WddmVramBudget::new(0, 16_303 * mib, 1_403 * mib);
        assert_eq!(budget.hard_ceiling_bytes(), 14_900 * mib);

        budget.try_reserve(VramAllocationKind::StaticWeights, (2_658 + 566) * mib).unwrap();
        budget.try_reserve(VramAllocationKind::KvAndSsmState, 670 * mib).unwrap();
        budget.try_reserve(VramAllocationKind::GraphWorkspace, 512 * mib).unwrap();
        assert_eq!(budget.available_for_moe_cache(), 10_494 * mib);

        // Attempting to over-commit beyond WDDM ceiling MUST fail cleanly
        let err = budget.try_reserve(VramAllocationKind::MoeExpertCache, 10_495 * mib);
        assert!(matches!(err, Err(BudgetError::VramBudgetExceeded { .. })));

        budget.try_reserve(VramAllocationKind::MoeExpertCache, 10_494 * mib).unwrap();
        assert_eq!(budget.remaining_bytes(), 0);
    }

    #[test]
    fn test_residency_aba_crf_and_direct_io_span() {
        let s0 = CacheSlotId::new(7, 1);
        let s1 = s0.next_generation();
        assert_ne!(s0, s1);

        let pinned = ExpertResidency::VramCached {
            device_id: 0,
            slot: s0,
            dev_ptr: 0x1000,
            crf_score: 5.0,
            last_step: 10,
            pin_count: 1,
        };
        assert!(!pinned.can_evict_from_vram());
        assert!(pinned.is_gpu_resident());

        assert!(!should_admit_vram_promotion(1.10, 1.0, 1));
        assert!(should_admit_vram_promotion(1.20, 1.0, 1));
        assert!(should_admit_vram_promotion(0.50, 1.0, 2));

        let span = TensorFileSpan::new(0, 5000, 10000).to_direct_io_span();
        assert_eq!(span.sector_offset_4k, 4096);
        assert_eq!(span.lead_pad, 904);
        assert_eq!(span.aligned_len % 4096, 0);
        assert!(span.lead_pad as u64 + span.exact_len <= span.aligned_len);

        let slab = ExpertSlabLayout::from_part_sizes(450_560, 450_560, 557_056);
        assert_eq!(slab.aligned_4k_bytes as u64 % 4096, 0);
        assert_eq!(slab.up_offset % 64, 0);
        assert_eq!(slab.down_offset % 64, 0);
    }

    #[test]
    fn test_dynamic_wddm_headroom_scales_across_8gb_to_96gb_gpus() {
        let mib = 1024u64 * 1024;
        for &vram_gb in &[8u64, 12, 16, 24, 32, 48, 96] {
            let total = vram_gb * 1024 * mib;
            let budget = WddmVramBudget::new_dynamic(0, total);
            assert!(budget.wddm_headroom_bytes >= 384 * mib);
            assert!(budget.wddm_headroom_bytes <= 2048 * mib);
            assert!(budget.hard_ceiling_bytes() < total);
            assert!(budget.hard_ceiling_bytes() > total - 2049 * mib);
        }
    }
}
