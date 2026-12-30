//! Dynamic Idle-KV-to-MoE-Cache VRAM Rebalancer.
//!
//! Shifts idle KV page slabs (up to `+512..2048 MiB` on short turns) into `oflo-tier`'s
//! MoE Hot-Expert VRAM cache when MoE misses are active, while reclaiming VRAM immediately
//! before long-context prefill bursts or Windows WDDM desktop VRAM pressure.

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
    /// Tuned RTX 5080 16 GB preset for `Qwen4-35B-A3B` (~11.5 GiB shared KV+MoE pool).
    pub const fn rtx5080_qwen4_default(total_shared_pool_bytes: u64) -> Self {
        const MIB: u64 = 1024 * 1024;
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

/// Hysteresis-guarded dynamic KV-vs-MoE VRAM rebalancer.
pub struct VramBalancer {
    config: VramBalanceConfig,
    effective_pool_bytes: u64,
    initial_moe_budget_bytes: u64,
    kv_budget_bytes: u64,
    moe_budget_bytes: u64,
    last_rebalance_step: Option<u64>,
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
            effective_pool_bytes: config.total_shared_pool_bytes,
            initial_moe_budget_bytes: moe,
            kv_budget_bytes: clamped_kv,
            moe_budget_bytes: moe,
            last_rebalance_step: None,
            metrics: VramBalancerMetrics {
                kv_budget_bytes: clamped_kv,
                moe_budget_bytes: moe,
                effective_pool_bytes: config.total_shared_pool_bytes,
                ..Default::default()
            },
        }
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
    pub fn metrics(&self) -> VramBalancerMetrics {
        self.metrics
    }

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

    /// Evaluates live KV + MoE + DXGI telemetry and transitions budgets atomically.
    ///
    /// Strict invariant enforced on every return:
    /// `self.kv_budget_bytes + self.moe_budget_bytes <= self.effective_pool_bytes`.
    pub fn evaluate(&mut self, sample: VramTelemetrySample) -> RebalanceAction {
        // 1. Highest priority: DXGI WDDM pressure shrink (never allow shared GPU memory spill!)
        if sample.wddm_available_delta_bytes < 0 {
            let deficit = sample.wddm_available_delta_bytes.unsigned_abs();
            let shrink_total = self.align_up_slab(deficit).min(self.effective_pool_bytes);
            // Shed MoE cache first, then free KV pages if needed
            let moe_shed = shrink_total.min(self.moe_budget_bytes);
            let rem = shrink_total.saturating_sub(moe_shed);
            let kv_shed = rem.min(self.kv_budget_bytes.saturating_sub(sample.kv_active_bytes));

            self.moe_budget_bytes -= moe_shed;
            self.kv_budget_bytes -= kv_shed;
            self.effective_pool_bytes = self.kv_budget_bytes + self.moe_budget_bytes;
            self.last_rebalance_step = Some(sample.step);
            self.metrics.wddm_shrink_count += 1;
            self.sync_metrics();
            return RebalanceAction::ShrinkForWddm {
                kv_shrink_bytes: kv_shed,
                moe_shrink_bytes: moe_shed,
            };
        } else if sample.wddm_available_delta_bytes > 0
            && self.effective_pool_bytes < self.config.total_shared_pool_bytes
        {
            let restore = (sample.wddm_available_delta_bytes as u64)
                .min(self.config.total_shared_pool_bytes - self.effective_pool_bytes);
            let aligned = self.align_down_slab(restore);
            if aligned > 0 {
                self.effective_pool_bytes += aligned;
                self.moe_budget_bytes += aligned;
                self.sync_metrics();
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

        // 2. Urgent KV protection (bypasses cooldown immediately to avoid KV OOM or prefill stall)
        if desired_kv_min > self.kv_budget_bytes {
            let need = self.align_up_slab(desired_kv_min - self.kv_budget_bytes);
            let max_from_moe = self
                .moe_budget_bytes
                .saturating_sub(self.config.min_moe_bytes);
            let transfer = self.align_down_slab(need.min(max_from_moe));
            if transfer > 0 {
                let urgent = urgent_kv_need > self.kv_budget_bytes;
                let in_cooldown = self
                    .last_rebalance_step
                    .is_some_and(|last| sample.step.saturating_sub(last) < self.config.cooldown_steps);
                if urgent || (!in_cooldown && transfer >= self.config.min_transfer_bytes) {
                    self.moe_budget_bytes -= transfer;
                    self.kv_budget_bytes += transfer;
                    self.last_rebalance_step = Some(sample.step);
                    self.metrics.total_moe_to_kv_bytes += transfer;
                    self.metrics.rebalance_count += 1;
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
                return RebalanceAction::Hold;
            }
        }

        // 4. Opportunistic idle-KV-to-MoE donation on short turns when MoE misses are non-trivial
        if sample.moe_miss_rate >= self.config.moe_miss_donate_threshold {
            // Keep radix prefix pages unless MoE miss rate crosses high threshold
            let protected_radix = if sample.moe_miss_rate >= self.config.moe_miss_evict_radix_threshold
            {
                0
            } else {
                sample.kv_radix_cached_bytes
            };
            let keep_kv = desired_kv_min.saturating_add(protected_radix);
            if self.kv_budget_bytes > keep_kv {
                let surplus = self.kv_budget_bytes - keep_kv;
                let transfer = self.align_down_slab(surplus);
                if transfer >= self.config.min_transfer_bytes {
                    let evict_radix = transfer.saturating_sub(sample.kv_free_bytes);
                    self.kv_budget_bytes -= transfer;
                    self.moe_budget_bytes += transfer;
                    self.last_rebalance_step = Some(sample.step);
                    self.metrics.total_kv_to_moe_bytes += transfer;
                    self.metrics.rebalance_count += 1;
                    if self.moe_budget_bytes > self.initial_moe_budget_bytes {
                        let bonus = self.moe_budget_bytes - self.initial_moe_budget_bytes;
                        if bonus > self.metrics.peak_moe_bonus_bytes {
                            self.metrics.peak_moe_bonus_bytes = bonus;
                        }
                    }
                    self.sync_metrics();
                    return RebalanceAction::ShiftKvToMoe {
                        bytes: transfer,
                        evict_radix_bytes: evict_radix.min(sample.kv_radix_cached_bytes),
                    };
                }
            }
        }

        RebalanceAction::Hold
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

    const MIB: u64 = 1024 * 1024;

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
}
