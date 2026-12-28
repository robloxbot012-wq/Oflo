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
    HalfOpen { probe_in_flight: bool },
}

const DEFAULT_MAX_BREAKER_ENTRIES: usize = 128;
const MAX_BACKOFF_EXP: u32 = 5;
const MAX_BREAKER_COOLDOWN: Duration = Duration::from_secs(60);

#[derive(Debug, Clone)]
struct HelperBreakerEntry {
    state: CircuitState,
    consecutive_failures: u32,
    consecutive_trips: u32,
    trip_count: u64,
    timeout_count: u64,
    last_touched: Instant,
}

/// Per-helper circuit breaker ensuring a dead, jittery, or disconnected Wi-Fi Elastic Helper
/// trips open cleanly and fails over to surviving Helpers or `LocalNgramDraftBackend` with zero
/// caller-visible errors.
#[derive(Debug, Clone)]
pub struct HelperCircuitBreaker {
    failure_threshold: u32,
    cooldown: Duration,
    max_cooldown: Duration,
    max_entries: usize,
    entries: FxHashMap<String, HelperBreakerEntry>,
}

impl HelperCircuitBreaker {
    pub fn new(failure_threshold: u32, cooldown: Duration) -> Self {
        let max_cooldown = cooldown
            .saturating_mul(16)
            .min(MAX_BREAKER_COOLDOWN)
            .max(cooldown);
        Self {
            failure_threshold: failure_threshold.max(1),
            cooldown,
            max_cooldown,
            max_entries: DEFAULT_MAX_BREAKER_ENTRIES,
            entries: FxHashMap::default(),
        }
    }

    pub fn with_limits(mut self, max_cooldown: Duration, max_entries: usize) -> Self {
        self.max_cooldown = max_cooldown.max(self.cooldown);
        self.max_entries = max_entries.max(1);
        self
    }

    fn cooldown_for_trips(&self, consecutive_trips: u32) -> Duration {
        let shift = consecutive_trips.saturating_sub(1).min(MAX_BACKOFF_EXP);
        let mult = 1u32 << shift;
        self.cooldown.saturating_mul(mult).min(self.max_cooldown)
    }

    fn evict_if_full(&mut self, helper_id: &str) {
        if self.entries.contains_key(helper_id) || self.entries.len() < self.max_entries {
            return;
        }
        // Prefer evicting the oldest Closed entry; fall back to overall stalest entry.
        let victim = self
            .entries
            .iter()
            .filter(|(_, e)| matches!(e.state, CircuitState::Closed))
            .min_by_key(|(_, e)| e.last_touched)
            .or_else(|| self.entries.iter().min_by_key(|(_, e)| e.last_touched))
            .map(|(k, _)| k.clone());
        if let Some(key) = victim {
            self.entries.remove(&key);
        }
    }

    /// Read-only availability check for candidate selection without consuming a HalfOpen probe slot.
    pub fn can_attempt(&self, helper_id: &str, now: Instant) -> bool {
        let Some(entry) = self.entries.get(helper_id) else {
            return true;
        };
        match entry.state {
            CircuitState::Closed => true,
            CircuitState::HalfOpen { probe_in_flight } => !probe_in_flight,
            CircuitState::Open { opened_at } => {
                let effective = self.cooldown_for_trips(entry.consecutive_trips);
                now.saturating_duration_since(opened_at) >= effective
            }
        }
    }

    pub fn allow_request(&mut self, helper_id: &str, now: Instant) -> bool {
        let cooldown = self
            .entries
            .get(helper_id)
            .map(|e| self.cooldown_for_trips(e.consecutive_trips))
            .unwrap_or(self.cooldown);
        let Some(entry) = self.entries.get_mut(helper_id) else {
            return true;
        };
        entry.last_touched = now;
        match entry.state {
            CircuitState::Closed => true,
            CircuitState::HalfOpen { probe_in_flight } => {
                if probe_in_flight {
                    false
                } else {
                    entry.state = CircuitState::HalfOpen {
                        probe_in_flight: true,
                    };
                    true
                }
            }
            CircuitState::Open { opened_at } => {
                if now.saturating_duration_since(opened_at) >= cooldown {
                    entry.state = CircuitState::HalfOpen {
                        probe_in_flight: true,
                    };
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Releases an in-flight HalfOpen probe slot if the caller cancelled/aborted the request
    /// before observing either success or failure.
    pub fn cancel_probe(&mut self, helper_id: &str) {
        if let Some(entry) = self.entries.get_mut(helper_id) {
            if matches!(
                entry.state,
                CircuitState::HalfOpen {
                    probe_in_flight: true
                }
            ) {
                entry.state = CircuitState::HalfOpen {
                    probe_in_flight: false,
                };
            }
        }
    }

    pub fn record_success(&mut self, helper_id: &str) {
        let now = Instant::now();
        self.evict_if_full(helper_id);
        let entry = self
            .entries
            .entry(helper_id.to_string())
            .or_insert(HelperBreakerEntry {
                state: CircuitState::Closed,
                consecutive_failures: 0,
                consecutive_trips: 0,
                trip_count: 0,
                timeout_count: 0,
                last_touched: now,
            });
        entry.state = CircuitState::Closed;
        entry.consecutive_failures = 0;
        entry.consecutive_trips = 0;
        entry.last_touched = now;
    }

    /// Records a failure or timeout for `helper_id`. Returns `true` if the circuit transitioned
    /// into the `Open` state on this call.
    pub fn record_failure(&mut self, helper_id: &str, is_timeout: bool, now: Instant) -> bool {
        self.evict_if_full(helper_id);
        let entry = self
            .entries
            .entry(helper_id.to_string())
            .or_insert(HelperBreakerEntry {
                state: CircuitState::Closed,
                consecutive_failures: 0,
                consecutive_trips: 0,
                trip_count: 0,
                timeout_count: 0,
                last_touched: now,
            });
        entry.last_touched = now;
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        if is_timeout {
            entry.timeout_count = entry.timeout_count.saturating_add(1);
        }
        let was_open = matches!(entry.state, CircuitState::Open { .. });
        let was_half_open = matches!(entry.state, CircuitState::HalfOpen { .. });
        if entry.consecutive_failures >= self.failure_threshold || was_half_open {
            entry.state = CircuitState::Open { opened_at: now };
            if !was_open {
                entry.trip_count = entry.trip_count.saturating_add(1);
                entry.consecutive_trips = entry.consecutive_trips.saturating_add(1);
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

    pub fn effective_cooldown_for(&self, helper_id: &str) -> Duration {
        self.entries
            .get(helper_id)
            .map(|e| self.cooldown_for_trips(e.consecutive_trips))
            .unwrap_or(self.cooldown)
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circuit_breaker_single_probe_half_open_backoff_and_bounded_eviction() {
        let base = Duration::from_millis(100);
        let max_cd = Duration::from_millis(400);
        let mut breaker = HelperCircuitBreaker::new(2, base).with_limits(max_cd, 3);
        let t0 = Instant::now();

        // 2 failures trip Open with 1x cooldown (100ms).
        assert!(!breaker.record_failure("h1", false, t0));
        assert!(breaker.record_failure("h1", true, t0));
        assert!(matches!(breaker.state_of("h1"), CircuitState::Open { .. }));
        assert_eq!(breaker.effective_cooldown_for("h1"), Duration::from_millis(100));
        assert!(!breaker.allow_request("h1", t0 + Duration::from_millis(50)));

        // After cooldown, ONLY ONE probe is admitted in HalfOpen { probe_in_flight: true }.
        let t1 = t0 + Duration::from_millis(110);
        assert!(breaker.can_attempt("h1", t1));
        assert!(breaker.allow_request("h1", t1));
        assert_eq!(
            breaker.state_of("h1"),
            CircuitState::HalfOpen {
                probe_in_flight: true
            }
        );
        assert!(!breaker.can_attempt("h1", t1));
        assert!(!breaker.allow_request("h1", t1));

        // Failing the HalfOpen probe re-opens with exponential backoff (2x = 200ms).
        assert!(breaker.record_failure("h1", true, t1));
        assert_eq!(breaker.effective_cooldown_for("h1"), Duration::from_millis(200));
        assert!(!breaker.allow_request("h1", t1 + Duration::from_millis(150)));
        assert!(breaker.allow_request("h1", t1 + Duration::from_millis(210)));

        // Another failed probe doubles to 400ms (cap).
        let t2 = t1 + Duration::from_millis(210);
        assert!(breaker.record_failure("h1", false, t2));
        assert_eq!(breaker.effective_cooldown_for("h1"), max_cd);

        // Success closes circuit and resets backoff back to base.
        breaker.record_success("h1");
        assert_eq!(breaker.state_of("h1"), CircuitState::Closed);
        assert_eq!(breaker.effective_cooldown_for("h1"), base);

        // Bounded entry table eviction caps at max_entries == 3.
        breaker.record_success("h2");
        breaker.record_success("h3");
        breaker.record_success("h4");
        assert_eq!(breaker.entry_count(), 3);
    }
}
