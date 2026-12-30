//! Speculative Batch Expert-Union Coalescer (`U_eff(m)`).
//!
//! Coalesces `(token_idx, expert_id, router_weight)` routing assignments across `m = k + 1`
//! tokens (standard decode `m = 1` or MTP/speculative verify `m = 2..=8`) into canonical
//! strictly ascending `expert_id` order, tracking empirical `U_eff(m)` union reduction and
//! splitting cold experts between Zero-PCIe-Bounce Zen 5 AVX-512 and PCIe H2D DMA.

use crate::moe_cache::MoeExpertCache;
use crate::ram_pcie_split::OnlineSplitController;
use oflo_tensor::{ExpertKey, ExpertResidency};
use std::collections::BTreeMap;

pub const MAX_UNION_BATCH_TOKENS: usize = 8;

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
pub fn build_union_batch_plan(
    layer: u16,
    routes_per_token: &[&[(u16, f32)]],
    cache: &MoeExpertCache,
    split_ctrl: &OnlineSplitController,
) -> UnionBatchPlan {
    let batch_m = routes_per_token.len().min(MAX_UNION_BATCH_TOKENS);
    let e_act = routes_per_token.first().map(|r| r.len()).unwrap_or(0);

    // BTreeMap guarantees strictly ascending canonical expert_id order!
    let mut coalesced: BTreeMap<u16, (u64, [f32; MAX_UNION_BATCH_TOKENS])> = BTreeMap::new();
    for (t, token_routes) in routes_per_token.iter().take(batch_m).enumerate() {
        for &(expert_id, weight) in *token_routes {
            let entry = coalesced
                .entry(expert_id)
                .or_insert((0u64, [0.0f32; MAX_UNION_BATCH_TOKENS]));
            entry.0 |= 1u64 << t;
            entry.1[t] += weight;
        }
    }

    let unique_experts = coalesced.len();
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

    let mut gpu_hot = Vec::new();
    let mut pinned_ram = Vec::new();
    let mut nvme_miss = Vec::new();

    for (expert_id, (token_mask, router_weights)) in coalesced {
        let key = ExpertKey::new(layer, expert_id);
        let residency = cache
            .residency(key)
            .unwrap_or(ExpertResidency::NvmeDirectIo {
                file_id: 0,
                sector_offset_4k: 0,
                aligned_len: 0,
                exact_len: 0,
            });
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

    // Partition Tier-2 PinnedRam experts between Zero-PCIe-Bounce Zen 5 AVX-512 and PCIe H2D DMA:
    // High batch-hit experts (`batch_hit_count >= 2`) prefer GPU promotion/DMA (amortized across
    // multiple tokens), while single-hit cold experts fill the CPU `c*` DDR5 quota!
    let (cpu_quota, _pcie_quota) = split_ctrl.partition_cold_count(pinned_ram.len());
    let mut cpu_direct_zero_bounce = Vec::new();
    let mut gpu_promote_dma = Vec::new();

    // First route single-hit experts to Zero-PCIe-Bounce CPU up to cpu_quota,
    // and multi-hit experts (`batch_hit_count >= 2`) to GPU promotion DMA.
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
            let item = gpu_promote_dma.pop().unwrap();
            cpu_direct_zero_bounce.push(item);
            remaining_cpu -= 1;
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

        let split = OnlineSplitController::new_rtx5080_zen5();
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
    }
}
