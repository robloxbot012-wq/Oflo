use crate::cluster::roofline::{
    expected_tokens_per_step, HELPER_TIMEOUT_MAX_MS, HELPER_TIMEOUT_MIN_MS,
    HELPER_TIMEOUT_VERIFY_FRACTION,
};
use rustc_hash::FxHashMap;
use std::time::{Duration, Instant};

/// Computes the adaptive Helper RPC timeout:
/// `clamp(0.85 * ema_verify_ms, 25ms, 120ms)`.
pub fn adaptive_helper_timeout_ms(ema_verify_ms: f64) -> u64 {
    if !ema_verify_ms.is_finite() || ema_verify_ms <= 0.0 {
        return 45;
    }
    (ema_verify_ms * HELPER_TIMEOUT_VERIFY_FRACTION)
        .clamp(HELPER_TIMEOUT_MIN_MS, HELPER_TIMEOUT_MAX_MS)
        .round() as u64
}

/// Online EWMA controller dynamically tuning speculative depth `k*` across entropy shifts,
/// verify-step latency changes, and active Elastic Helper availability.
#[derive(Debug, Clone)]
pub struct OnlineKController {
    ewma_weight: f64,
    ema_acceptance_alpha: f64,
    ema_verify_ms: f64,
    ema_draft_ms_per_tok: f64,
    current_k: usize,
    min_k: usize,
    max_k: usize,
    steps_observed: u64,
}

impl OnlineKController {
    pub fn new(initial_k: usize, max_k: usize) -> Self {
        let clamped_max = max_k.clamp(1, 16);
        let init_k = initial_k.clamp(1, clamped_max);
        Self {
            ewma_weight: 0.25,
            ema_acceptance_alpha: 0.78,
            ema_verify_ms: 40.0,
            ema_draft_ms_per_tok: 2.5,
            current_k: init_k,
            min_k: 1,
            max_k: clamped_max,
            steps_observed: 0,
        }
    }

    pub fn ema_acceptance_alpha(&self) -> f64 {
        self.ema_acceptance_alpha
    }

    pub fn ema_verify_ms(&self) -> f64 {
        self.ema_verify_ms
    }

    pub fn helper_timeout_ms(&self) -> u64 {
        adaptive_helper_timeout_ms(self.ema_verify_ms)
    }

    pub fn current_k(&self) -> usize {
        self.current_k
    }

    /// Updates online EWMA metrics after a verification step completes.
    pub fn observe_step(
        &mut self,
        drafted_k: usize,
        accepted_len: usize,
        verify_ms: f64,
        draft_ms: f64,
        prespec_hit: bool,
    ) {
        self.steps_observed += 1;
        let w = if self.steps_observed <= 2 {
            0.5
        } else {
            self.ewma_weight
        };

        if verify_ms.is_finite() && verify_ms > 0.0 {
            self.ema_verify_ms = (1.0 - w) * self.ema_verify_ms + w * verify_ms;
        }
        if drafted_k > 0 {
            let step_alpha = (accepted_len as f64 / drafted_k as f64).clamp(0.0, 1.0);
            self.ema_acceptance_alpha = (1.0 - w) * self.ema_acceptance_alpha + w * step_alpha;

            if !prespec_hit && draft_ms.is_finite() && draft_ms > 0.0 {
                let per_tok = (draft_ms / drafted_k as f64).clamp(0.1, 50.0);
                self.ema_draft_ms_per_tok = (1.0 - w) * self.ema_draft_ms_per_tok + w * per_tok;
            }
        }
    }

    /// Computes the next speculative draft depth `k*` balancing expected accepted tokens against
    /// verification batch dilution and helper availability.
    pub fn recommend_k(&mut self, active_drafters: usize, manual_k: Option<usize>) -> usize {
        if active_drafters == 0 {
            self.current_k = 0;
            return 0;
        }
        if let Some(mk) = manual_k {
            self.current_k = mk.min(self.max_k);
            return self.current_k;
        }

        // If acceptance rate has collapsed (very high entropy), reduce k sharply to avoid wasted work.
        if self.ema_acceptance_alpha < 0.15 {
            self.current_k = self.min_k;
            return self.current_k;
        }

        // Evaluate expected throughput score across candidate k in min_k..=max_k.
        // Accounts for fixed RPC + verify base latency plus sublinear marginal per-token cost
        // (~0.06*k) so high acceptance keeps k=6..10 instead of collapsing to k=1.
        let mut best_k = self.min_k;
        let mut best_score = 0.0_f64;
        for k in self.min_k..=self.max_k {
            let e_tok = expected_tokens_per_step(k, self.ema_acceptance_alpha);
            let dilution_factor = 1.0 + 0.06 * (k as f64);
            let est_step_ms =
                self.ema_verify_ms * dilution_factor + 0.25 * (k as f64) * self.ema_draft_ms_per_tok;
            let score = e_tok / est_step_ms.max(0.5);
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }

        // Smooth step transitions (max +/- 2 per step) to avoid oscillation.
        let target_k = if best_k > self.current_k + 2 {
            self.current_k + 2
        } else if best_k + 2 < self.current_k {
            self.current_k - 2
        } else {
            best_k
        };
        self.current_k = target_k.clamp(self.min_k, self.max_k);
        self.current_k
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitState {
    Closed,
    Open { opened_at: Instant },
    HalfOpen,
}

#[derive(Debug, Clone)]
struct HelperBreakerEntry {
    state: CircuitState,
    consecutive_failures: u32,
    trip_count: u64,
    timeout_count: u64,
}

/// Per-helper circuit breaker ensuring a dead, jittery, or disconnected Wi-Fi Elastic Helper
/// trips open cleanly and fails over to surviving Helpers or `LocalNgramDraftBackend` with zero
/// caller-visible errors.
#[derive(Debug, Clone)]
pub struct HelperCircuitBreaker {
    failure_threshold: u32,
    cooldown: Duration,
    entries: FxHashMap<String, HelperBreakerEntry>,
}

impl HelperCircuitBreaker {
    pub fn new(failure_threshold: u32, cooldown: Duration) -> Self {
        Self {
            failure_threshold: failure_threshold.max(1),
            cooldown,
            entries: FxHashMap::default(),
        }
    }

    pub fn allow_request(&mut self, helper_id: &str, now: Instant) -> bool {
        let Some(entry) = self.entries.get_mut(helper_id) else {
            return true;
        };
        match entry.state {
            CircuitState::Closed | CircuitState::HalfOpen => true,
            CircuitState::Open { opened_at } => {
                if now.saturating_duration_since(opened_at) >= self.cooldown {
                    entry.state = CircuitState::HalfOpen;
                    true
                } else {
                    false
                }
            }
        }
    }

    pub fn record_success(&mut self, helper_id: &str) {
        let entry = self
            .entries
            .entry(helper_id.to_string())
            .or_insert(HelperBreakerEntry {
                state: CircuitState::Closed,
                consecutive_failures: 0,
                trip_count: 0,
                timeout_count: 0,
            });
        entry.state = CircuitState::Closed;
        entry.consecutive_failures = 0;
    }

    /// Records a failure or timeout for `helper_id`. Returns `true` if the circuit transitioned
    /// into the `Open` state on this call.
    pub fn record_failure(&mut self, helper_id: &str, is_timeout: bool, now: Instant) -> bool {
        let entry = self
            .entries
            .entry(helper_id.to_string())
            .or_insert(HelperBreakerEntry {
                state: CircuitState::Closed,
                consecutive_failures: 0,
                trip_count: 0,
                timeout_count: 0,
            });
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        if is_timeout {
            entry.timeout_count = entry.timeout_count.saturating_add(1);
        }
        let was_open = matches!(entry.state, CircuitState::Open { .. });
        if entry.consecutive_failures >= self.failure_threshold
            || matches!(entry.state, CircuitState::HalfOpen)
        {
            entry.state = CircuitState::Open { opened_at: now };
            if !was_open {
                entry.trip_count = entry.trip_count.saturating_add(1);
                return true;
            }
        }
        false
    }

    pub fn state_of(&self, helper_id: &str) -> CircuitState {
        self.entries
            .get(helper_id)
            .map(|e| e.state)
            .unwrap_or(CircuitState::Closed)
    }

    pub fn total_trips(&self) -> u64 {
        self.entries.values().map(|e| e.trip_count).sum()
    }

    pub fn total_timeouts(&self) -> u64 {
        self.entries.values().map(|e| e.timeout_count).sum()
    }
}

impl Default for HelperCircuitBreaker {
    fn default() -> Self {
        Self::new(2, Duration::from_secs(5))
    }
}
