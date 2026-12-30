//! Lossless Cross-Layer Shadow-Router Lookahead Predictor.
//!
//! Runs layer `L + 1`'s lightweight router weights (`[n_experts, hidden_dim]`) on layer `L`'s
//! pre-FFN residual vector `x_l` to predict top-K cold experts one layer ahead, emitting
//! `LookaheadPrefetchRequest`s exclusively for cold (`NvmeDirectIo`) experts.
//!
//! Strictly **lossless**: actual layer `L + 1` routing always executes on the exact post-layer-`L`
//! hidden state; any mispredicted prefetched expert is simply ignored or left warm in Tier-2
//! with zero numerical perturbation.

use crate::moe_cache::MoeExpertCache;
use oflo_tensor::{ExpertKey, ExpertResidency};

/// Single cold expert prefetch request generated 1 layer ahead by the shadow router.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookaheadPrefetchRequest {
    pub key: ExpertKey,
    pub predicted_score: f32,
    pub rank: u8,
}

/// Precision/recall telemetry tracking lookahead prediction quality over live inference.
#[derive(Debug, Clone, Default)]
pub struct LookaheadTelemetry {
    pub total_predictions: u64,
    pub total_hits: u64,
    pub total_actual_experts: u64,
    pub total_cold_prefetches_emitted: u64,
}

impl LookaheadTelemetry {
    pub fn precision(&self) -> f32 {
        if self.total_predictions == 0 {
            0.0
        } else {
            (self.total_hits as f32) / (self.total_predictions as f32)
        }
    }

    pub fn recall(&self) -> f32 {
        if self.total_actual_experts == 0 {
            0.0
        } else {
            (self.total_hits as f32) / (self.total_actual_experts as f32)
        }
    }
}

/// Lossless shadow-router lookahead predictor for MoE layers `L -> L + 1`.
#[derive(Debug, Default)]
pub struct ShadowRouterLookahead {
    last_predicted: Vec<(u16, Vec<u16>)>, // (target_layer, predicted expert ids)
    telemetry: LookaheadTelemetry,
}

impl ShadowRouterLookahead {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn telemetry(&self) -> &LookaheadTelemetry {
        &self.telemetry
    }

    /// Evaluates layer `target_layer`'s router weights (`router_w_f32`, row-major
    /// `[n_experts, hidden_dim]`) against layer `target_layer - 1`'s pre-FFN residual `x_prev`,
    /// selects top-`top_k` predicted experts, and emits prefetch requests ONLY for those
    /// currently resident in Tier-3 (`NvmeDirectIo`).
    pub fn predict_next_layer_cold_experts(
        &mut self,
        target_layer: u16,
        x_prev: &[f32],
        router_w_f32: &[f32],
        n_experts: usize,
        top_k: usize,
        cache: &MoeExpertCache,
    ) -> Vec<LookaheadPrefetchRequest> {
        let hidden = x_prev.len();
        if hidden == 0 || n_experts == 0 || top_k == 0 || router_w_f32.len() < n_experts * hidden {
            return Vec::new();
        }

        let mut scores: Vec<(u16, f32)> = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let row = &router_w_f32[e * hidden..(e + 1) * hidden];
            let mut dot = 0.0f32;
            for (&w, &x) in row.iter().zip(x_prev.iter()) {
                dot += w * x;
            }
            scores.push((e as u16, dot));
        }

        // Partial sort top-k descending by logit score (stable tie-break by lower expert_id)
        let k = top_k.min(n_experts);
        scores.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let predicted_ids: Vec<u16> = scores.iter().take(k).map(|&(e, _)| e).collect();
        self.last_predicted.retain(|(l, _)| *l != target_layer);
        self.last_predicted.push((target_layer, predicted_ids));

        let mut requests = Vec::new();
        for (rank, &(expert_id, score)) in scores.iter().take(k).enumerate() {
            let key = ExpertKey::new(target_layer, expert_id);
            if matches!(
                cache.residency(key),
                Some(ExpertResidency::NvmeDirectIo { .. })
            ) {
                requests.push(LookaheadPrefetchRequest {
                    key,
                    predicted_score: score,
                    rank: rank as u8,
                });
            }
        }
        self.telemetry.total_cold_prefetches_emitted += requests.len() as u64;
        requests
    }

    /// Records the true post-residual routed expert IDs for `target_layer` to track empirical
    /// shadow-router precision & recall without ever altering the actual routing decision.
    pub fn record_actual_routing(&mut self, target_layer: u16, actual_experts: &[u16]) {
        self.telemetry.total_actual_experts += actual_experts.len() as u64;
        if let Some(pos) = self.last_predicted.iter().position(|(l, _)| *l == target_layer) {
            let (_, predicted) = self.last_predicted.remove(pos);
            self.telemetry.total_predictions += predicted.len() as u64;
            for p in &predicted {
                if actual_experts.contains(p) {
                    self.telemetry.total_hits += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe_cache::MoeCacheConfig;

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
    }
}
