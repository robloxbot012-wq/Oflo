//! Adaptive Multi-Token Prediction (`blk.40` MTP) speculative controller (`spec_mtp`).
//!
//! Dynamically adapts draft horizon `k in 1..=5` based on observed EMA token acceptance rate
//! `alpha` so speculative verification maximizes `E[tokens] / batch_time` across coding prompts
//! (high `alpha` -> `k=4..5`) and high-entropy creative text (lower `alpha` -> `k=1..2`), while
//! tracking Prometheus-compatible per-position acceptance counters.

use crate::sampler::DraftTokenDist;
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum MTP lookahead depth supported by adaptive scheduling.
pub const MAX_MTP_K: usize = 5;

/// Configuration for [`AdaptiveMtpController`].
#[derive(Debug, Clone, Copy)]
pub struct MtpConfig {
    pub enabled: bool,
    pub min_k: usize,
    pub max_k: usize,
    pub initial_k: usize,
    /// Exponential moving average smoothing factor for acceptance rate `alpha`.
    pub ema_beta: f64,
    /// Minimum EMA acceptance rate below which MTP backs off to `min_k` (or 0 if disabled).
    pub disable_below_alpha: f64,
}

impl Default for MtpConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_k: 1,
            max_k: 5,
            initial_k: 3,
            ema_beta: 0.15,
            disable_below_alpha: 0.12,
        }
    }
}

/// Atomic telemetry matching both `oflo:spec_decode_*` and `llamacpp:spec_decode_*` counters.
#[derive(Debug, Default)]
pub struct SpecDecodeMetrics {
    pub num_drafts_total: AtomicU64,
    pub num_draft_tokens_total: AtomicU64,
    pub num_accepted_tokens_total: AtomicU64,
    pub accepted_per_pos: [AtomicU64; MAX_MTP_K],
}

impl SpecDecodeMetrics {
    pub fn record_step(&self, drafted: usize, accepted: usize) {
        self.num_drafts_total.fetch_add(1, Ordering::Relaxed);
        self.num_draft_tokens_total
            .fetch_add(drafted as u64, Ordering::Relaxed);
        self.num_accepted_tokens_total
            .fetch_add(accepted as u64, Ordering::Relaxed);
        for pos in 0..accepted.min(MAX_MTP_K) {
            self.accepted_per_pos[pos].fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn snapshot(&self) -> SpecDecodeSnapshot {
        let mut per_pos = [0u64; MAX_MTP_K];
        for (i, c) in self.accepted_per_pos.iter().enumerate() {
            per_pos[i] = c.load(Ordering::Relaxed);
        }
        SpecDecodeSnapshot {
            num_drafts_total: self.num_drafts_total.load(Ordering::Relaxed),
            num_draft_tokens_total: self.num_draft_tokens_total.load(Ordering::Relaxed),
            num_accepted_tokens_total: self.num_accepted_tokens_total.load(Ordering::Relaxed),
            accepted_per_pos: per_pos,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SpecDecodeSnapshot {
    pub num_drafts_total: u64,
    pub num_draft_tokens_total: u64,
    pub num_accepted_tokens_total: u64,
    pub accepted_per_pos: [u64; MAX_MTP_K],
}

/// Output of an MTP draft head invocation (`blk.40` on `qwen4exp` or `DeepSeek` MTP module).
#[derive(Debug, Clone)]
pub struct MtpDraftChain {
    pub tokens: Vec<u32>,
    pub dists: Vec<DraftTokenDist>,
}

/// Adaptive horizon controller for Multi-Token Prediction (`k in 1..=5`).
#[derive(Debug, Clone)]
pub struct AdaptiveMtpController {
    cfg: MtpConfig,
    current_k: usize,
    ema_alpha: f64,
    cooldown_steps: usize,
}

impl AdaptiveMtpController {
    pub fn new(cfg: MtpConfig) -> Self {
        let clamped_max = cfg.max_k.clamp(1, MAX_MTP_K);
        let clamped_min = cfg.min_k.clamp(1, clamped_max);
        let init_k = cfg.initial_k.clamp(clamped_min, clamped_max);
        Self {
            cfg: MtpConfig {
                min_k: clamped_min,
                max_k: clamped_max,
                initial_k: init_k,
                ..cfg
            },
            current_k: init_k,
            ema_alpha: 0.65,
            cooldown_steps: 0,
        }
    }

    /// Returns the draft length `k` to propose on the next decode step (`0` when temporarily
    /// paused due to very low acceptance).
    pub fn next_draft_k(&mut self) -> usize {
        if !self.cfg.enabled {
            return 0;
        }
        if self.cooldown_steps > 0 {
            self.cooldown_steps -= 1;
            return 0;
        }
        self.current_k
    }

    pub fn current_k(&self) -> usize {
        self.current_k
    }

    pub fn ema_alpha(&self) -> f64 {
        self.ema_alpha
    }

    /// Feeds back exact verification results `(drafted, accepted)` and updates `k` + metrics.
    pub fn observe_outcome(
        &mut self,
        drafted: usize,
        accepted: usize,
        metrics: Option<&SpecDecodeMetrics>,
    ) {
        if drafted == 0 {
            return;
        }
        if let Some(m) = metrics {
            m.record_step(drafted, accepted);
        }
        let step_alpha = (accepted as f64) / (drafted as f64);
        self.ema_alpha =
            (1.0 - self.cfg.ema_beta) * self.ema_alpha + self.cfg.ema_beta * step_alpha;

        if self.ema_alpha < self.cfg.disable_below_alpha {
            self.current_k = self.cfg.min_k;
            self.cooldown_steps = 4;
            return;
        }

        // Map EMA acceptance rate smoothly to optimal speculative depth k in [min_k, max_k].
        let target_k = if self.ema_alpha >= 0.85 {
            5
        } else if self.ema_alpha >= 0.72 {
            4
        } else if self.ema_alpha >= 0.55 {
            3
        } else if self.ema_alpha >= 0.35 {
            2
        } else {
            1
        };
        self.current_k = target_k.clamp(self.cfg.min_k, self.cfg.max_k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_mtp_scales_up_on_high_acceptance_and_down_on_low() {
        let metrics = SpecDecodeMetrics::default();
        let mut ctrl = AdaptiveMtpController::new(MtpConfig::default());
        assert_eq!(ctrl.current_k(), 3);

        for _ in 0..20 {
            let k = ctrl.next_draft_k();
            ctrl.observe_outcome(k, k, Some(&metrics));
        }
        assert_eq!(ctrl.current_k(), 5);
        let snap = metrics.snapshot();
        assert_eq!(snap.num_drafts_total, 20);
        assert!(snap.accepted_per_pos[0] == 20);

        for _ in 0..25 {
            let k = ctrl.next_draft_k().max(1);
            ctrl.observe_outcome(k, 0, Some(&metrics));
        }
        assert_eq!(ctrl.current_k(), 1);
    }
}
