//! Adaptive Multi-Token Prediction (`blk.40` MTP) speculative controller (`spec_mtp`).
//!
//! Dynamically adapts draft horizon `k in 1..=5` based on both per-position EMA token
//! acceptance rates `alpha_pos[0..k]` and live draft/verify latency telemetry so speculative
//! verification maximizes `E[tokens] / E[step_ms]` across coding prompts (high `alpha` ->
//! deeper horizon) and high-entropy creative text (lower `alpha` -> `k=1..2`), while
//! tracking Prometheus-compatible per-position acceptance counters and reusable zero-alloc
//! verification scratch buffers.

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
    /// Minimum EMA acceptance rate below which MTP backs off to `min_k` (or pauses briefly).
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

/// Which speculative drafter produced the current verification batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSource {
    None,
    Blk40Mtp,
    Ngram,
}

/// Zero-allocation reusable scratch buffers for hot speculative decode loops.
#[derive(Debug, Default)]
pub struct MtpVerifyScratch {
    pub draft_tokens: Vec<u32>,
    pub draft_dists: Vec<DraftTokenDist>,
    pub verify_batch: Vec<u32>,
}

impl MtpVerifyScratch {
    pub fn with_max_k(max_k: usize) -> Self {
        let cap = max_k.clamp(1, 8);
        Self {
            draft_tokens: Vec::with_capacity(cap),
            draft_dists: Vec::with_capacity(cap),
            verify_batch: Vec::with_capacity(cap + 1),
        }
    }

    #[inline]
    pub fn clear_step(&mut self) {
        self.draft_tokens.clear();
        self.draft_dists.clear();
        self.verify_batch.clear();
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

impl SpecDecodeSnapshot {
    /// Mean acceptance rate across all drafted tokens (`accepted / drafted`).
    pub fn acceptance_rate(&self) -> f64 {
        if self.num_draft_tokens_total == 0 {
            0.0
        } else {
            (self.num_accepted_tokens_total as f64) / (self.num_draft_tokens_total as f64)
        }
    }

    /// Mean committed tokens per speculative verification step (`1 + accepted / drafts`).
    pub fn tokens_per_step(&self) -> f64 {
        if self.num_drafts_total == 0 {
            1.0
        } else {
            1.0 + (self.num_accepted_tokens_total as f64) / (self.num_drafts_total as f64)
        }
    }
}

/// Output of an MTP draft head invocation (`blk.40` on `qwen4exp` or `DeepSeek` MTP module).
#[derive(Debug, Clone)]
pub struct MtpDraftChain {
    pub tokens: Vec<u32>,
    pub dists: Vec<DraftTokenDist>,
}

/// Adaptive horizon controller for Multi-Token Prediction (`k in 1..=5`).
///
/// Tracks:
/// - Overall EMA acceptance rate `ema_alpha`
/// - Per-position conditional acceptance rates `alpha_pos[0..MAX_MTP_K]`
/// - Live EMA per-draft latency (`ema_draft_ms_per_tok`) and verification batch slope
///   (`ema_verify_slope`) so [`Self::observe_outcome_timed`] chooses the exact `k*` that
///   maximizes `E[committed_tokens(k)] / E[step_time_ms(k)]`!
#[derive(Debug, Clone)]
pub struct AdaptiveMtpController {
    cfg: MtpConfig,
    current_k: usize,
    ema_alpha: f64,
    alpha_pos: [f64; MAX_MTP_K],
    ema_draft_ms_per_tok: f64,
    ema_verify_base_ms: f64,
    ema_verify_slope: f64,
    observed_steps: u64,
    timed_steps: u64,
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
            // Decaying prior for conditional per-position acceptance P(accept i | accepted 0..i-1).
            alpha_pos: [0.72, 0.45, 0.30, 0.22, 0.18],
            ema_draft_ms_per_tok: 0.55,
            ema_verify_base_ms: 14.0,
            ema_verify_slope: 0.25,
            observed_steps: 0,
            timed_steps: 0,
            cooldown_steps: 0,
        }
    }

    /// Resets per-sequence EMA state while preserving configured bounds.
    pub fn reset_sequence(&mut self) {
        self.current_k = self.cfg.initial_k;
        self.ema_alpha = 0.65;
        self.alpha_pos = [0.72, 0.45, 0.30, 0.22, 0.18];
        self.observed_steps = 0;
        self.timed_steps = 0;
        self.cooldown_steps = 0;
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

    pub fn alpha_pos(&self) -> &[f64; MAX_MTP_K] {
        &self.alpha_pos
    }

    /// Expected total committed tokens (`1 + E[accepted]`) for drafting `k` tokens under the
    /// current per-position conditional acceptance model.
    pub fn expected_tokens_for_k(&self, k: usize) -> f64 {
        let k_clamped = k.min(MAX_MTP_K);
        let mut expected = 1.0_f64;
        let mut survive_prob = 1.0_f64;
        for pos in 0..k_clamped {
            survive_prob *= self.alpha_pos[pos].clamp(0.0, 1.0);
            expected += survive_prob;
        }
        expected
    }

    /// Estimated speedup vs `m=1` decode for candidate horizon `k` given current latency EMAs.
    pub fn estimated_speedup_for_k(&self, k: usize) -> f64 {
        if k == 0 {
            return 1.0;
        }
        let base = self.ema_verify_base_ms.max(0.25);
        let draft_cost = (k as f64) * self.ema_draft_ms_per_tok.max(0.0);
        let verify_cost = base * (1.0 + (k as f64) * self.ema_verify_slope.clamp(0.02, 1.25));
        let step_ms = (draft_cost + verify_cost).max(0.05);
        let expected_toks = self.expected_tokens_for_k(k);
        (expected_toks / step_ms) * base
    }

    fn update_per_pos_alpha(&mut self, drafted: usize, accepted: usize) {
        let beta = if self.observed_steps <= 12 {
            self.cfg.ema_beta.max(0.28)
        } else {
            self.cfg.ema_beta
        };
        let max_obs = drafted.min(MAX_MTP_K);
        // Position `pos < accepted` succeeded; position `pos == accepted` (if `< drafted`) failed.
        // Positions strictly beyond the first rejection are unobserved in sequential verification.
        for pos in 0..max_obs {
            if pos < accepted {
                self.alpha_pos[pos] = (1.0 - beta) * self.alpha_pos[pos] + beta * 1.0;
            } else {
                self.alpha_pos[pos] *= 1.0 - beta;
                break;
            }
        }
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
        self.observed_steps = self.observed_steps.saturating_add(1);
        let step_alpha = (accepted.min(drafted) as f64) / (drafted as f64);
        self.ema_alpha =
            (1.0 - self.cfg.ema_beta) * self.ema_alpha + self.cfg.ema_beta * step_alpha;
        self.update_per_pos_alpha(drafted, accepted);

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

    /// Latency-aware outcome feedback maximizing `E[committed_tokens(k)] / E[step_time_ms(k)]`.
    ///
    /// - `draft_ms`: total wall time spent proposing `drafted` draft tokens
    /// - `verify_ms`: wall time spent verifying the `M = drafted + 1` batch (including rollback)
    /// - `baseline_m1_ms`: optional observed `m=1` decode step time in ms (if known)
    pub fn observe_outcome_timed(
        &mut self,
        drafted: usize,
        accepted: usize,
        draft_ms: f64,
        verify_ms: f64,
        baseline_m1_ms: Option<f64>,
        metrics: Option<&SpecDecodeMetrics>,
    ) {
        if drafted == 0 {
            return;
        }
        if let Some(m) = metrics {
            m.record_step(drafted, accepted);
        }
        self.observed_steps = self.observed_steps.saturating_add(1);
        self.timed_steps = self.timed_steps.saturating_add(1);

        let beta = self.cfg.ema_beta;
        let step_alpha = (accepted.min(drafted) as f64) / (drafted as f64);
        self.ema_alpha = (1.0 - beta) * self.ema_alpha + beta * step_alpha;
        self.update_per_pos_alpha(drafted, accepted);

        let per_draft = (draft_ms.max(0.0)) / (drafted as f64);
        let is_capture_outlier =
            self.timed_steps >= 2 && verify_ms > 2.5 * self.ema_verify_base_ms.max(1.0);
        if self.timed_steps == 1 {
            self.ema_draft_ms_per_tok = per_draft.min(4.0);
            if let Some(m1) = baseline_m1_ms.filter(|&v| v > 0.05) {
                self.ema_verify_base_ms = m1;
            } else if verify_ms > 0.05 {
                // Initial estimate assuming ~25% marginal cost per extra verified token.
                self.ema_verify_base_ms = verify_ms / (1.0 + 0.25 * (drafted as f64));
            }
        } else if !is_capture_outlier {
            self.ema_draft_ms_per_tok = (1.0 - beta) * self.ema_draft_ms_per_tok + beta * per_draft;
            if let Some(m1) = baseline_m1_ms.filter(|&v| v > 0.05) {
                self.ema_verify_base_ms = (1.0 - beta) * self.ema_verify_base_ms + beta * m1;
            }
        }
        if !is_capture_outlier && verify_ms > 0.05 && self.ema_verify_base_ms > 0.05 {
            let implied_slope = ((verify_ms / self.ema_verify_base_ms) - 1.0) / (drafted as f64);
            let clamped_slope = implied_slope.clamp(0.02, 1.25);
            if self.timed_steps == 1 {
                self.ema_verify_slope = clamped_slope;
            } else {
                self.ema_verify_slope =
                    (1.0 - beta) * self.ema_verify_slope + beta * clamped_slope;
            }
        }

        if self.ema_alpha < self.cfg.disable_below_alpha && self.observed_steps >= 4 {
            self.current_k = self.cfg.min_k;
            self.cooldown_steps = 4;
            return;
        }

        // Choose `k*` in `[min_k, max_k]` maximizing estimated speedup `E[tokens(k)] / E[step_ms(k)]`.
        let mut best_k = self.cfg.min_k;
        let mut best_speedup = self.estimated_speedup_for_k(best_k);
        for k in (self.cfg.min_k + 1)..=self.cfg.max_k {
            let sp = self.estimated_speedup_for_k(k);
            // Require a small 1.5% margin before increasing horizon so variance stays tight.
            if sp > best_speedup * 1.015 {
                best_speedup = sp;
                best_k = k;
            }
        }
        self.current_k = best_k;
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
        assert_eq!(snap.accepted_per_pos[0], 20);
        assert!(snap.acceptance_rate() > 0.99);
        assert!(snap.tokens_per_step() > 4.0);

        for _ in 0..25 {
            let k = ctrl.next_draft_k().max(1);
            ctrl.observe_outcome(k, 0, Some(&metrics));
        }
        assert_eq!(ctrl.current_k(), 1);
    }

    #[test]
    fn latency_aware_governor_picks_optimal_k_under_per_position_decay() {
        let cfg = MtpConfig {
            enabled: true,
            min_k: 1,
            max_k: 4,
            initial_k: 2,
            ema_beta: 0.25,
            disable_below_alpha: 0.10,
        };
        let mut ctrl = AdaptiveMtpController::new(cfg);
        // Simulate fast GPU draft (0.5 ms/tok), cheap batched verify (base 12ms, +15%/tok),
        // where pos 0 accepts reliably (100%) and pos 1 fails (0%) -> optimal k* == 1!
        for _ in 0..20 {
            ctrl.observe_outcome_timed(2, 1, 1.0, 15.6, Some(12.0), None);
        }
        assert_eq!(ctrl.current_k(), 1);
        assert!(ctrl.alpha_pos()[0] > 0.95);
        assert!(ctrl.alpha_pos()[1] < 0.05);

        // Now simulate high multi-token acceptance (all 3 accepted) -> scales up to k >= 3!
        for _ in 0..20 {
            ctrl.observe_outcome_timed(3, 3, 1.5, 16.5, Some(12.0), None);
        }
        assert!(ctrl.current_k() >= 3);
        assert!(ctrl.estimated_speedup_for_k(ctrl.current_k()) > 2.0);
    }
}
