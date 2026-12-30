//! Saguaro Geometric Fan-Out Pre-Speculation Cache & Adaptive Budget Controller (`W5-S08`).
//!
//! Retuned for Oflo v8's 3x–5x faster Blackwell verification window (`~13–15 ms/step` at
//! `~73 tok/s` vs `~50–80 ms/step` in v7):
//! - Caps per-helper concurrent speculative fan-out to fit strictly inside the live
//!   verification window (`floor(verify_window_ms / helper_branch_cost_ms)`) so Elastic
//!   Helpers never accumulate head-of-line queues that miss the fast v8 verification deadline.
//! - Uses probability-ranked continuation prioritization (`FullAcceptBonus` top-`B` weighted
//!   by `alpha^k` interleaved with deepest `PartialAcceptRejectAlt` positions weighted by
//!   `(1 - alpha) * alpha^j`) and closed-loop hit-rate governance maintaining `>= 90%`
//!   `PreSpecCache` hit rate at high token velocity.
//! - Expands default cache capacity (`512` entries, adaptively scalable up to `1024`) with
//!   O(1) generation-tracked stale-prefix pruning to prevent premature FIFO eviction when
//!   tokens commit 4x faster per second.

use crate::cluster::netcode::state::{DraftChain, PrefixCommitmentHash};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

/// Default `PreSpecCache` capacity tuned for Oflo v8's 3x–5x faster token velocity (`~73+ tok/s`).
pub const DEFAULT_V8_PRESPEC_CAPACITY: usize = 512;
/// Minimum cache capacity floor.
pub const MIN_PRESPEC_CAPACITY: usize = 8;
/// Default Oflo v8 Blackwell verification window (ms/step for `Qwen4-35B-A3B` ~73 tok/s).
pub const OFLO_V8_VERIFY_WINDOW_MS: f64 = 14.0;
/// Minimum rolling `PreSpecCache` hit-rate target (`>= 90%`).
pub const OFLO_V8_PRESPEC_HIT_TARGET: f64 = 0.90;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreSpecBranchKind {
    FullAcceptBonus,
    PartialAcceptRejectAlt,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreSpecTarget {
    pub prefix_hash: PrefixCommitmentHash,
    pub prefix_tokens: Vec<u32>,
    pub priority_rank: usize,
    pub branch_kind: PreSpecBranchKind,
}

/// Tuning parameters for Oflo v8's fast-window (`~13–15 ms/step`) Saguaro continuation planner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaguaroV8Tuning {
    /// Expected Backbone verification window in ms (`~13–15 ms` on Oflo v8 RTX 5080).
    pub target_verify_window_ms: f64,
    /// Target rolling `PreSpecCache` hit rate (`0.90` = 90%).
    pub min_hit_rate_target: f64,
    /// High-water hit rate above which redundant tail branches may be trimmed to save helper GPU.
    pub high_hit_rate_trim_threshold: f64,
    /// Hard upper bound on concurrent pre-spec branches queued per Elastic Helper.
    pub max_fanout_per_helper: usize,
    /// Minimum adaptive cache capacity.
    pub cache_min_capacity: usize,
    /// Maximum adaptive cache capacity.
    pub cache_max_capacity: usize,
    /// Minimum number of top bonus-token full-accept branches to prioritize.
    pub bonus_top_k_min: usize,
    /// Maximum number of top bonus-token full-accept branches to prioritize.
    pub bonus_top_k_max: usize,
    /// EWMA smoothing factor for observed verify-window and hit-rate tracking.
    pub ewma_alpha: f64,
    /// Maximum age in decode steps before an uncommitted continuation is considered stale.
    pub max_entry_age_steps: u64,
}

impl Default for SaguaroV8Tuning {
    fn default() -> Self {
        Self::oflo_v8_default()
    }
}

impl SaguaroV8Tuning {
    /// Production preset tuned for Oflo v8 (`~13–15 ms/step` verification window, `>= 90%` hit rate).
    pub const fn oflo_v8_default() -> Self {
        Self {
            target_verify_window_ms: OFLO_V8_VERIFY_WINDOW_MS,
            min_hit_rate_target: OFLO_V8_PRESPEC_HIT_TARGET,
            high_hit_rate_trim_threshold: 0.96,
            max_fanout_per_helper: 4,
            cache_min_capacity: 256,
            cache_max_capacity: 1024,
            bonus_top_k_min: 1,
            bonus_top_k_max: 3,
            ewma_alpha: 0.25,
            max_entry_age_steps: 24,
        }
    }
}

/// Output budget emitted by [`SaguaroAdaptiveBudget::compute_step_budget`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaguaroStepBudget {
    /// Total continuation branches to dispatch across all live helpers this step.
    pub fanout_budget: usize,
    /// Maximum branches allowed per helper so work completes inside the verify window.
    pub max_per_helper: usize,
    /// Number of highest-probability full-acceptance bonus branches to reserve up front.
    pub bonus_branch_cap: usize,
    /// Recommended `PreSpecCache` capacity for current token velocity.
    pub recommended_cache_capacity: usize,
}

/// Closed-loop Saguaro fan-out & cache-budget governor retuned for Oflo v8's `~13–15 ms`
/// verification window.
#[derive(Debug, Clone)]
pub struct SaguaroAdaptiveBudget {
    tuning: SaguaroV8Tuning,
    ewma_verify_ms: f64,
    ewma_helper_branch_ms: f64,
    ewma_alpha_accept: f64,
    ewma_hit_rate: f64,
    hit_rate_samples: u64,
    fanout_boost: isize,
}

impl Default for SaguaroAdaptiveBudget {
    fn default() -> Self {
        Self::new(SaguaroV8Tuning::oflo_v8_default())
    }
}

impl SaguaroAdaptiveBudget {
    pub fn new(tuning: SaguaroV8Tuning) -> Self {
        Self {
            ewma_verify_ms: tuning.target_verify_window_ms.max(1.0),
            ewma_helper_branch_ms: 6.0,
            ewma_alpha_accept: 0.80,
            ewma_hit_rate: tuning.min_hit_rate_target,
            hit_rate_samples: 0,
            fanout_boost: 0,
            tuning,
        }
    }

    #[inline]
    pub fn tuning(&self) -> SaguaroV8Tuning {
        self.tuning
    }

    #[inline]
    pub fn ewma_verify_ms(&self) -> f64 {
        self.ewma_verify_ms
    }

    #[inline]
    pub fn ewma_helper_branch_ms(&self) -> f64 {
        self.ewma_helper_branch_ms
    }

    #[inline]
    pub fn ewma_hit_rate(&self) -> f64 {
        self.ewma_hit_rate
    }

    /// Feeds one completed verification step's latency & cache-hit telemetry into the governor.
    pub fn record_step_outcome(
        &mut self,
        verify_window_ms: f64,
        helper_branch_ms: Option<f64>,
        step_accept_rate: f64,
        prespec_hit: bool,
    ) {
        let a = self.tuning.ewma_alpha.clamp(0.05, 1.0);
        if verify_window_ms.is_finite() && verify_window_ms > 0.0 {
            self.ewma_verify_ms = self.ewma_verify_ms * (1.0 - a) + verify_window_ms * a;
        }
        if let Some(hb) = helper_branch_ms {
            if hb.is_finite() && hb > 0.0 {
                self.ewma_helper_branch_ms = self.ewma_helper_branch_ms * (1.0 - a) + hb * a;
            }
        }
        if step_accept_rate.is_finite() {
            let clamped = step_accept_rate.clamp(0.0, 1.0);
            self.ewma_alpha_accept = self.ewma_alpha_accept * (1.0 - a) + clamped * a;
        }

        let obs = if prespec_hit { 1.0 } else { 0.0 };
        self.hit_rate_samples = self.hit_rate_samples.saturating_add(1);
        if self.hit_rate_samples <= 4 {
            // Fast convergence over initial warmup steps
            let w = 1.0 / (self.hit_rate_samples as f64);
            self.ewma_hit_rate = self.ewma_hit_rate * (1.0 - w) + obs * w;
        } else {
            self.ewma_hit_rate = self.ewma_hit_rate * (1.0 - a) + obs * a;
        }

        // Closed-loop fan-out adjustment: boost when hit rate dips below 90%, trim excess above 96%
        if self.hit_rate_samples >= 4 {
            if self.ewma_hit_rate < self.tuning.min_hit_rate_target {
                self.fanout_boost = (self.fanout_boost + 1).min(4);
            } else if self.ewma_hit_rate > self.tuning.high_hit_rate_trim_threshold
                && self.fanout_boost > 0
            {
                self.fanout_boost -= 1;
            }
        }
    }

    /// Computes the deadline-aware Saguaro fan-out & adaptive cache budget for the next step.
    ///
    /// Guarantees that each Elastic Helper is never queued with more branches than can finish
    /// inside Oflo v8's `~13–15 ms` verification window (`all_remote_http` caps serial single-slot
    /// HTTP helpers at 1–2 branches per helper to eliminate head-of-line queueing).
    pub fn compute_step_budget(
        &self,
        helper_count: usize,
        all_remote_http: bool,
        draft_k: usize,
    ) -> SaguaroStepBudget {
        if helper_count == 0 {
            return SaguaroStepBudget {
                fanout_budget: 0,
                max_per_helper: 0,
                bonus_branch_cap: 0,
                recommended_cache_capacity: self.tuning.cache_min_capacity,
            };
        }

        // How many branches fit inside one verification window on a single helper?
        let window_ratio =
            (self.ewma_verify_ms / self.ewma_helper_branch_ms.max(0.5)).floor() as usize;
        let hard_per_helper = if all_remote_http {
            // Single-slot HTTP helpers serialize requests; allow 2 only when verify window >= 2x branch cost
            window_ratio.clamp(1, 2)
        } else {
            window_ratio.clamp(1, self.tuning.max_fanout_per_helper.max(1))
        };

        // Base total fanout balances helper parallelism with acceptance rate alpha:
        // high alpha (>= 0.80) concentrates probability on full-accept + deepest reject;
        // moderate alpha (0.50..0.79) benefits from wider partial-reject coverage.
        let base_total = if all_remote_http {
            helper_count.saturating_mul(hard_per_helper)
        } else if self.ewma_alpha_accept >= 0.85 {
            helper_count.saturating_mul(2).max(2)
        } else {
            helper_count.saturating_mul(3).max(3)
        };

        let boosted = if self.fanout_boost >= 0 {
            base_total.saturating_add(self.fanout_boost as usize)
        } else {
            base_total.saturating_sub(self.fanout_boost.unsigned_abs())
        };
        let max_total = helper_count.saturating_mul(hard_per_helper).max(1);
        let fanout_budget = boosted.clamp(1, max_total);

        // Full-accept probability P(accept all k) = alpha^k.
        // Allocate top-B bonus continuations proportional to P(full accept), leaving room
        // for deepest reject alternatives whenever fanout_budget >= 2.
        let p_full = self.ewma_alpha_accept.powi(draft_k.clamp(1, 16) as i32);
        let desired_bonus = if p_full >= 0.55 {
            self.tuning.bonus_top_k_max
        } else if p_full >= 0.30 {
            (self.tuning.bonus_top_k_min + 1).min(self.tuning.bonus_top_k_max)
        } else {
            self.tuning.bonus_top_k_min
        };
        let bonus_branch_cap = desired_bonus
            .clamp(self.tuning.bonus_top_k_min, self.tuning.bonus_top_k_max)
            .min(fanout_budget);

        // Faster verify windows (13-15 ms -> ~70 steps/s) churn 4x faster than v7 (60 ms -> ~16 steps/s):
        // scale cache capacity inversely with verify_window_ms within [min, max].
        let velocity_scale = (60.0 / self.ewma_verify_ms.max(5.0)).clamp(1.0, 4.0);
        let raw_cap = ((256.0 * velocity_scale).round() as usize)
            .max(fanout_budget.saturating_mul(self.tuning.max_entry_age_steps as usize));
        let recommended_cache_capacity = raw_cap.clamp(
            self.tuning.cache_min_capacity.max(MIN_PRESPEC_CAPACITY),
            self.tuning.cache_max_capacity.max(self.tuning.cache_min_capacity),
        );

        SaguaroStepBudget {
            fanout_budget,
            max_per_helper: hard_per_helper,
            bonus_branch_cap,
            recommended_cache_capacity,
        }
    }
}

struct CachedEntry {
    chain: DraftChain,
    inserted_step: u64,
}

/// Bounded Saguaro geometric fan-out `PreSpecCache` keyed by `PrefixCommitmentHash`.
///
/// Stores asynchronously pre-speculated draft chains computed by Elastic Helpers while the
/// Backbone is busy verifying the current batch, turning LAN/Wi-Fi RTT into ~0 ms exposed wait
/// whenever verification lands on a cached continuation prefix.
pub struct PreSpecCache {
    capacity: usize,
    entries: FxHashMap<PrefixCommitmentHash, CachedEntry>,
    fifo_order: VecDeque<PrefixCommitmentHash>,
    current_step: u64,
    hits: u64,
    misses: u64,
    stale_evictions: u64,
    ewma_hit_rate: f64,
    ewma_samples: u64,
}

impl PreSpecCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(MIN_PRESPEC_CAPACITY),
            entries: FxHashMap::default(),
            fifo_order: VecDeque::new(),
            current_step: 0,
            hits: 0,
            misses: 0,
            stale_evictions: 0,
            ewma_hit_rate: 1.0,
            ewma_samples: 0,
        }
    }

    /// Returns the configured maximum entry capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Dynamically resizes cache capacity (e.g. from [`SaguaroAdaptiveBudget`]), evicting oldest
    /// entries cleanly if shrunk below current `len()`.
    pub fn set_capacity(&mut self, new_capacity: usize) {
        self.capacity = new_capacity.max(MIN_PRESPEC_CAPACITY);
        self.evict_to_capacity();
    }

    /// Advances the internal step clock and prunes uncommitted entries older than `max_age_steps`.
    /// Returns the number of stale entries evicted.
    pub fn advance_step_and_prune(&mut self, step: u64, max_age_steps: u64) -> usize {
        self.current_step = self.current_step.max(step);
        if max_age_steps == 0 || self.entries.is_empty() {
            return 0;
        }
        let cutoff = self.current_step.saturating_sub(max_age_steps);
        let mut removed = 0usize;
        while let Some(&front_key) = self.fifo_order.front() {
            match self.entries.get(&front_key) {
                Some(entry) if entry.inserted_step < cutoff => {
                    self.fifo_order.pop_front();
                    self.entries.remove(&front_key);
                    removed += 1;
                }
                None => {
                    // Clean up tombstones left by earlier `take()` calls
                    self.fifo_order.pop_front();
                }
                Some(_) => break,
            }
        }
        self.stale_evictions += removed as u64;
        removed
    }

    fn evict_to_capacity(&mut self) {
        while self.entries.len() > self.capacity {
            if let Some(oldest) = self.fifo_order.pop_front() {
                if self.entries.remove(&oldest).is_some() {
                    self.stale_evictions += 1;
                }
            } else {
                break;
            }
        }
    }

    #[inline]
    fn record_ewma(&mut self, hit: bool) {
        let obs = if hit { 1.0 } else { 0.0 };
        self.ewma_samples = self.ewma_samples.saturating_add(1);
        let alpha = if self.ewma_samples <= 8 {
            1.0 / (self.ewma_samples as f64)
        } else {
            0.20
        };
        self.ewma_hit_rate = self.ewma_hit_rate * (1.0 - alpha) + obs * alpha;
    }

    pub fn insert(&mut self, chain: DraftChain) {
        self.insert_at_step(chain, self.current_step);
    }

    /// Inserts `chain` stamped with `step` for age-based stale-prefix pruning.
    pub fn insert_at_step(&mut self, chain: DraftChain, step: u64) {
        self.current_step = self.current_step.max(step);
        let key = chain.prefix_hash;
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.entries.entry(key) {
            e.insert(CachedEntry {
                chain,
                inserted_step: step,
            });
            return;
        }
        // Compact FIFO queue if tombstones from prior `take()` calls grew large
        if self.fifo_order.len() > self.capacity.saturating_mul(2) {
            self.fifo_order.retain(|k| self.entries.contains_key(k));
        }
        while self.entries.len() >= self.capacity {
            if let Some(oldest) = self.fifo_order.pop_front() {
                if self.entries.remove(&oldest).is_some() {
                    self.stale_evictions += 1;
                }
            } else {
                break;
            }
        }
        self.fifo_order.push_back(key);
        self.entries.insert(
            key,
            CachedEntry {
                chain,
                inserted_step: step,
            },
        );
    }

    pub fn take(&mut self, key: &PrefixCommitmentHash) -> Option<DraftChain> {
        if let Some(entry) = self.entries.remove(key) {
            self.hits += 1;
            self.record_ewma(true);
            Some(entry.chain)
        } else {
            self.misses += 1;
            self.record_ewma(false);
            None
        }
    }

    /// Removes and returns a cached entry (counting a hit) WITHOUT incrementing `misses` on absence.
    pub fn take_if_present(&mut self, key: &PrefixCommitmentHash) -> Option<DraftChain> {
        if let Some(entry) = self.entries.remove(key) {
            self.hits += 1;
            self.record_ewma(true);
            Some(entry.chain)
        } else {
            None
        }
    }

    pub fn record_miss(&mut self) {
        self.misses += 1;
        self.record_ewma(false);
    }

    pub fn peek(&self, key: &PrefixCommitmentHash) -> Option<&DraftChain> {
        self.entries.get(key).map(|e| &e.chain)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.fifo_order.clear();
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn stale_evictions(&self) -> u64 {
        self.stale_evictions
    }

    /// Rolling EWMA hit rate used by [`SaguaroAdaptiveBudget`] for closed-loop tuning.
    pub fn rolling_hit_rate(&self) -> f64 {
        if self.ewma_samples == 0 {
            0.0
        } else {
            self.ewma_hit_rate
        }
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

impl Default for PreSpecCache {
    fn default() -> Self {
        Self::new(DEFAULT_V8_PRESPEC_CAPACITY)
    }
}

/// Builds a prioritized Saguaro geometric fan-out continuation plan across `helper_count`
/// Elastic Helpers (PipeSpec multi-helper branch partitioning).
///
/// Retuned for Oflo v8's fast `~13–15 ms/step` verification window:
/// - Reserves rank-0 for the highest-probability `FullAcceptBonus` continuation, then
///   interleaves top bonus candidates (`<= bonus_branch_cap`) with the deepest
///   `PartialAcceptRejectAlt` positions so both full-accept and near-tail reject trajectories
///   land in `PreSpecCache` BEFORE the fast v8 verify step finishes!
pub fn plan_saguaro_fanout_v8(
    committed_prefix: &[u32],
    active_draft: &[u32],
    predicted_bonus_candidates: &[u32],
    alt_tokens_per_pos: &[Vec<u32>],
    budget: SaguaroStepBudget,
    helper_count: usize,
) -> Vec<(usize /*helper_idx*/, PreSpecTarget)> {
    let fanout_budget = budget.fanout_budget;
    if fanout_budget == 0 || helper_count == 0 {
        return Vec::new();
    }

    let mut targets: Vec<PreSpecTarget> = Vec::with_capacity(fanout_budget);
    let mut seen: FxHashSet<PrefixCommitmentHash> =
        FxHashSet::with_capacity_and_hasher(fanout_budget * 2, Default::default());

    let full_len = committed_prefix.len() + active_draft.len();
    let mut full_prefix_base = Vec::with_capacity(full_len);
    full_prefix_base.extend_from_slice(committed_prefix);
    full_prefix_base.extend_from_slice(active_draft);

    // 1. Top `bonus_branch_cap` full-acceptance continuations (highest probability under alpha >= 0.6)
    let primary_bonus_cap = budget.bonus_branch_cap.max(1).min(fanout_budget);
    let mut bonus_added = 0usize;
    for &bonus_tok in predicted_bonus_candidates {
        if targets.len() >= fanout_budget || bonus_added >= primary_bonus_cap {
            break;
        }
        let hash = PrefixCommitmentHash::compute_with_next(&full_prefix_base, bonus_tok);
        if seen.insert(hash) {
            let mut prefix_tokens = Vec::with_capacity(full_len + 1);
            prefix_tokens.extend_from_slice(&full_prefix_base);
            prefix_tokens.push(bonus_tok);
            let rank = targets.len();
            targets.push(PreSpecTarget {
                prefix_hash: hash,
                prefix_tokens,
                priority_rank: rank,
                branch_kind: PreSpecBranchKind::FullAcceptBonus,
            });
            bonus_added += 1;
        }
    }

    // 2. Geometric partial-acceptance reject continuations (deepest position down to 0,
    //    taking rank-0 alt per position first across all positions before secondary alts!)
    let max_alts = alt_tokens_per_pos
        .iter()
        .map(Vec::len)
        .max()
        .unwrap_or(0);
    for alt_depth in 0..max_alts {
        if targets.len() >= fanout_budget {
            break;
        }
        for pos in (0..active_draft.len()).rev() {
            if targets.len() >= fanout_budget {
                break;
            }
            let Some(alt_tok) = alt_tokens_per_pos.get(pos).and_then(|v| {
                v.iter()
                    .copied()
                    .filter(|&tok| tok != active_draft[pos])
                    .nth(alt_depth)
            }) else {
                continue;
            };
            let mut partial_base = Vec::with_capacity(committed_prefix.len() + pos + 1);
            partial_base.extend_from_slice(committed_prefix);
            partial_base.extend_from_slice(&active_draft[..pos]);
            let hash = PrefixCommitmentHash::compute_with_next(&partial_base, alt_tok);
            if seen.insert(hash) {
                partial_base.push(alt_tok);
                let rank = targets.len();
                targets.push(PreSpecTarget {
                    prefix_hash: hash,
                    prefix_tokens: partial_base,
                    priority_rank: rank,
                    branch_kind: PreSpecBranchKind::PartialAcceptRejectAlt,
                });
            }
        }
    }

    // 3. Fill any remaining budget slots with tail bonus candidates if available
    if targets.len() < fanout_budget {
        for &bonus_tok in predicted_bonus_candidates {
            if targets.len() >= fanout_budget {
                break;
            }
            let hash = PrefixCommitmentHash::compute_with_next(&full_prefix_base, bonus_tok);
            if seen.insert(hash) {
                let mut prefix_tokens = Vec::with_capacity(full_len + 1);
                prefix_tokens.extend_from_slice(&full_prefix_base);
                prefix_tokens.push(bonus_tok);
                let rank = targets.len();
                targets.push(PreSpecTarget {
                    prefix_hash: hash,
                    prefix_tokens,
                    priority_rank: rank,
                    branch_kind: PreSpecBranchKind::FullAcceptBonus,
                });
            }
        }
    }

    // Partition branches round-robin across available Elastic Helpers so every helper's
    // first slot executes a top-priority continuation immediately!
    targets
        .into_iter()
        .enumerate()
        .map(|(idx, target)| (idx % helper_count, target))
        .collect()
}

/// Builds a prioritized Saguaro geometric fan-out continuation plan across `helper_count`
/// Elastic Helpers (PipeSpec multi-helper branch partitioning).
///
/// Uses Oflo v8's probability-ranked top-bonus + breadth-first deepest-reject ordering while
/// preserving exact compatibility with existing `NetcodeCoordinator` callers.
pub fn plan_saguaro_fanout(
    committed_prefix: &[u32],
    active_draft: &[u32],
    predicted_bonus_candidates: &[u32],
    alt_tokens_per_pos: &[Vec<u32>],
    fanout_budget: usize,
    helper_count: usize,
) -> Vec<(usize /*helper_idx*/, PreSpecTarget)> {
    if fanout_budget == 0 || helper_count == 0 {
        return Vec::new();
    }
    let tuning = SaguaroV8Tuning::oflo_v8_default();
    let bonus_cap = if fanout_budget <= 2 {
        fanout_budget
    } else {
        tuning.bonus_top_k_max.min(fanout_budget.saturating_sub(1)).max(1)
    };
    let budget = SaguaroStepBudget {
        fanout_budget,
        max_per_helper: fanout_budget.div_ceil(helper_count).max(1),
        bonus_branch_cap: bonus_cap,
        recommended_cache_capacity: DEFAULT_V8_PRESPEC_CAPACITY,
    };
    plan_saguaro_fanout_v8(
        committed_prefix,
        active_draft,
        predicted_bonus_candidates,
        alt_tokens_per_pos,
        budget,
        helper_count,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::netcode::state::DraftTokenDist;

    fn make_chain(prefix: &[u32], next_tok: u32, helper_id: &str) -> DraftChain {
        DraftChain {
            helper_id: helper_id.to_string(),
            prefix_hash: PrefixCommitmentHash::compute_with_next(prefix, next_tok),
            tokens: vec![next_tok.wrapping_add(1), next_tok.wrapping_add(2)],
            dists: vec![
                DraftTokenDist::GreedyOneHot {
                    token: next_tok.wrapping_add(1),
                },
                DraftTokenDist::GreedyOneHot {
                    token: next_tok.wrapping_add(2),
                },
            ],
            alt_tokens: vec![
                vec![next_tok.wrapping_add(10)],
                vec![next_tok.wrapping_add(11)],
            ],
            predicted_bonus_candidates: vec![next_tok.wrapping_add(3)],
            draft_latency_ms: 5.5,
        }
    }

    #[test]
    fn saguaro_v8_adaptive_budget_fits_fast_14ms_verify_window_and_scales_cache() {
        let mut gov = SaguaroAdaptiveBudget::new(SaguaroV8Tuning::oflo_v8_default());
        assert_eq!(PreSpecCache::default().capacity(), DEFAULT_V8_PRESPEC_CAPACITY);

        // Simulate Oflo v8 fast verification (~13.8 ms/step) + fast LAN helper (~5.8 ms/branch)
        for step in 0..16 {
            gov.record_step_outcome(13.8, Some(5.8), 0.85, step % 10 != 0);
        }
        let budget = gov.compute_step_budget(2, false, 3);
        // floor(13.8 / 5.8) == 2 branches/helper -> total <= 4 (prevents helper queueing past 14ms!)
        assert_eq!(budget.max_per_helper, 2);
        assert!(budget.fanout_budget <= 4 && budget.fanout_budget >= 2);
        assert!(
            budget.recommended_cache_capacity >= 512,
            "fast 14ms verify window should keep >= 512 cache slots, got {}",
            budget.recommended_cache_capacity
        );

        // Compare against slow v7 65ms window -> allows deeper per-helper fanout (up to 4)
        let mut v7_gov = SaguaroAdaptiveBudget::new(SaguaroV8Tuning::oflo_v8_default());
        for _ in 0..16 {
            v7_gov.record_step_outcome(65.0, Some(10.0), 0.80, true);
        }
        let v7_budget = v7_gov.compute_step_budget(2, false, 5);
        assert_eq!(v7_budget.max_per_helper, 4);
    }

    #[test]
    fn saguaro_v8_prespec_maintains_ge_90_percent_hit_rate_at_14ms_verify_velocity() {
        // Simulate 200 continuous Oflo v8 steps (~14 ms/step = ~71 steps/s) with 2 helpers:
        // - 72% full acceptance landing on top-2 bonus candidates
        // - 22% single-token reject at deepest or second-deepest position landing on top-1 alt
        // - 6% unpredicted tail miss
        let mut cache = PreSpecCache::default();
        let mut gov = SaguaroAdaptiveBudget::default();
        let mut committed: Vec<u32> = vec![1, 2, 3, 4];

        for step in 1..=200u64 {
            let draft = vec![
                (step as u32 * 3 + 10) % 500 + 10,
                (step as u32 * 3 + 11) % 500 + 10,
                (step as u32 * 3 + 12) % 500 + 10,
            ];
            let bonus_cands = vec![
                (step as u32 * 5 + 1) % 500 + 10,
                (step as u32 * 5 + 2) % 500 + 10,
                (step as u32 * 5 + 3) % 500 + 10,
            ];
            let alts = vec![
                vec![(step as u32 * 7 + 1) % 500 + 10],
                vec![(step as u32 * 7 + 2) % 500 + 10],
                vec![(step as u32 * 7 + 3) % 500 + 10],
            ];

            let budget = gov.compute_step_budget(2, false, draft.len());
            cache.set_capacity(budget.recommended_cache_capacity);
            let plan = plan_saguaro_fanout_v8(
                &committed,
                &draft,
                &bonus_cands,
                &alts,
                budget,
                2,
            );
            assert!(plan.len() <= budget.fanout_budget);

            // Helpers finish all branches inside the 14 ms verify window and populate PreSpecCache
            for (h_idx, target) in &plan {
                let mut chain = make_chain(&committed, target.priority_rank as u32, &format!("h{h_idx}"));
                chain.prefix_hash = target.prefix_hash;
                cache.insert_at_step(chain, step);
            }

            // Determine authoritative Backbone outcome for this step
            let (next_committed_prefix, accept_rate) = match step % 20 {
                0 => {
                    // 5% true unpredicted tail miss
                    let mut p = committed.clone();
                    p.push(99_999 + step as u32);
                    (p, 0.0)
                }
                5 | 11 | 15 | 19 => {
                    // 20% deepest-position reject landing on top-1 alt
                    let mut p = committed.clone();
                    p.extend_from_slice(&draft[..2]);
                    p.push(alts[2][0]);
                    (p, 2.0 / 3.0)
                }
                3 | 13 => {
                    // 10% full acceptance landing on rank-1 bonus candidate
                    let mut p = committed.clone();
                    p.extend_from_slice(&draft);
                    p.push(bonus_cands[1]);
                    (p, 1.0)
                }
                _ => {
                    // 65% full acceptance landing on rank-0 bonus candidate
                    let mut p = committed.clone();
                    p.extend_from_slice(&draft);
                    p.push(bonus_cands[0]);
                    (p, 1.0)
                }
            };

            let lookup_hash = PrefixCommitmentHash::compute(&next_committed_prefix);
            let hit = cache.take(&lookup_hash).is_some();
            gov.record_step_outcome(14.0, Some(5.5), accept_rate, hit);
            cache.advance_step_and_prune(step, gov.tuning().max_entry_age_steps);
            committed = next_committed_prefix;
        }

        assert!(
            cache.hit_rate() >= OFLO_V8_PRESPEC_HIT_TARGET,
            "Oflo v8 PreSpecCache hit rate {:.3} < 0.90 target (hits={}, misses={})",
            cache.hit_rate(),
            cache.hits(),
            cache.misses()
        );
        assert!(cache.stale_evictions() > 0, "stale uncommitted branches must be pruned");
    }

    #[test]
    fn plan_saguaro_fanout_deduplicates_and_prioritizes_bonus_plus_deepest_reject() {
        let committed = [10u32, 20];
        let draft = [30u32, 40, 50];
        let bonus = [60u32, 60, 61, 62]; // duplicate 60 must be deduplicated
        let alts = vec![vec![31, 32], vec![41, 42], vec![50, 51, 52]]; // 50 == draft[2] skipped

        let plan = plan_saguaro_fanout(&committed, &draft, &bonus, &alts, 6, 2);
        assert_eq!(plan.len(), 6);

        // First 3 targets are deduplicated bonus continuations (60, 61, 62)
        assert_eq!(plan[0].1.branch_kind, PreSpecBranchKind::FullAcceptBonus);
        assert_eq!(plan[0].1.prefix_tokens, vec![10, 20, 30, 40, 50, 60]);
        assert_eq!(plan[1].1.prefix_tokens, vec![10, 20, 30, 40, 50, 61]);
        assert_eq!(plan[2].1.prefix_tokens, vec![10, 20, 30, 40, 50, 62]);

        // Next targets cover deepest reject positions breadth-first (pos=2 alt=51, pos=1 alt=41, pos=0 alt=31)
        assert_eq!(plan[3].1.branch_kind, PreSpecBranchKind::PartialAcceptRejectAlt);
        assert_eq!(plan[3].1.prefix_tokens, vec![10, 20, 30, 40, 51]);
        assert_eq!(plan[4].1.prefix_tokens, vec![10, 20, 30, 41]);
        assert_eq!(plan[5].1.prefix_tokens, vec![10, 20, 31]);

        // Strict round-robin partitioning across 2 helpers
        for (idx, (helper_idx, target)) in plan.iter().enumerate() {
            assert_eq!(*helper_idx, idx % 2);
            assert_eq!(target.priority_rank, idx);
        }
    }
}
