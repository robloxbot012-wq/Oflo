//! Strictly lossless full-vocabulary sampling & Leviathan/Chen speculative verification.
//!
//! Guarantees:
//! - Greedy (`temperature <= 0.0` or non-finite): exact argmax with deterministic lowest-token-ID
//!   tie-breaking (NaNs ignored).
//! - Unbounded vocabulary (`top_k == 0`): zero silent top-M truncation.
//! - Speculative rejection: exact `f64` residual `r(v) = max(0, p(v) - q(v)) / Z` over the entire
//!   vocabulary, with `q == 0` guard and unrepresented top-M tail guard (`tail_mass > 1e-5`).
//! - Reusable [`SamplerScratch`] avoids per-token heap allocations in hot decode loops.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

fn default_one_f32() -> f32 {
    1.0
}

fn default_repeat_last_n() -> usize {
    64
}

fn default_seed() -> u64 {
    0x517c_c1b7_2722_0a95
}

/// Lossless sampling configuration matching `llama.cpp` and `oflo-verifyd` semantics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SamplerConfig {
    #[serde(default)]
    pub temperature: f32,
    /// `0` means unbounded full vocabulary (never silently clamped).
    #[serde(default, alias = "top_k")]
    pub top_k: usize,
    #[serde(default = "default_one_f32", alias = "top_p")]
    pub top_p: f32,
    #[serde(default, alias = "min_p")]
    pub min_p: f32,
    #[serde(default = "default_one_f32", alias = "repeat_penalty")]
    pub repeat_penalty: f32,
    #[serde(default = "default_repeat_last_n", alias = "repeat_last_n")]
    pub repeat_last_n: usize,
    #[serde(default, alias = "frequency_penalty")]
    pub frequency_penalty: f32,
    #[serde(default, alias = "presence_penalty")]
    pub presence_penalty: f32,
    #[serde(default, alias = "eog_tokens", alias = "stop_tokens")]
    pub eog_tokens: Vec<u32>,
    #[serde(default, alias = "stop_sequences")]
    pub stop_sequences: Vec<Vec<u32>>,
    #[serde(default, alias = "stop_strings")]
    pub stop_strings: Vec<String>,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            eog_tokens: Vec::new(),
            stop_sequences: Vec::new(),
            stop_strings: Vec::new(),
            seed: default_seed(),
        }
    }
}

impl SamplerConfig {
    pub fn greedy() -> Self {
        Self::default()
    }

    pub fn is_greedy(&self) -> bool {
        !self.temperature.is_finite() || self.temperature <= 0.0
    }

    pub fn has_penalties(&self) -> bool {
        self.repeat_last_n > 0
            && ((self.repeat_penalty - 1.0).abs() > 1e-6
                || self.frequency_penalty.abs() > 1e-6
                || self.presence_penalty.abs() > 1e-6)
    }
}

/// Sliding-window token history for exact intra-chunk repetition/frequency/presence penalties
/// and stop-sequence matching.
#[derive(Debug, Clone)]
pub struct ActiveSamplerState {
    window_limit: usize,
    recent: VecDeque<u32>,
    counts: FxHashMap<u32, u32>,
    full_tail: Vec<u32>,
    max_stop_seq_len: usize,
}

impl ActiveSamplerState {
    pub fn new(window_limit: usize, initial_history: &[u32], stop_sequences: &[Vec<u32>]) -> Self {
        let max_stop_seq_len = stop_sequences.iter().map(Vec::len).max().unwrap_or(0);
        let mut state = Self {
            window_limit,
            recent: VecDeque::with_capacity(window_limit.min(initial_history.len().max(16))),
            counts: FxHashMap::default(),
            full_tail: Vec::with_capacity(max_stop_seq_len.max(8)),
            max_stop_seq_len,
        };
        if window_limit > 0 {
            let start = initial_history.len().saturating_sub(window_limit);
            for &tok in &initial_history[start..] {
                state.push_window_only(tok);
            }
        }
        if max_stop_seq_len > 0 {
            let start = initial_history.len().saturating_sub(max_stop_seq_len);
            state.full_tail.extend_from_slice(&initial_history[start..]);
        }
        state
    }

    fn push_window_only(&mut self, token: u32) {
        if self.window_limit == 0 {
            return;
        }
        if self.recent.len() == self.window_limit {
            if let Some(evicted) = self.recent.pop_front() {
                if let Some(cnt) = self.counts.get_mut(&evicted) {
                    if *cnt <= 1 {
                        self.counts.remove(&evicted);
                    } else {
                        *cnt -= 1;
                    }
                }
            }
        }
        self.recent.push_back(token);
        *self.counts.entry(token).or_insert(0) += 1;
    }

    pub fn push_token(&mut self, token: u32) {
        self.push_window_only(token);
        if self.max_stop_seq_len > 0 {
            if self.full_tail.len() == self.max_stop_seq_len {
                self.full_tail.remove(0);
            }
            self.full_tail.push(token);
        }
    }

    pub fn apply_penalties(&self, logits: &mut [f32], cfg: &SamplerConfig) {
        if !cfg.has_penalties() || self.counts.is_empty() {
            return;
        }
        let has_repeat = (cfg.repeat_penalty - 1.0).abs() > 1e-6;
        let has_freq = cfg.frequency_penalty.abs() > 1e-6;
        let has_pres = cfg.presence_penalty.abs() > 1e-6;
        for (&tok, &count) in &self.counts {
            if let Some(l) = logits.get_mut(tok as usize) {
                if !l.is_finite() {
                    continue;
                }
                if has_repeat {
                    if *l <= 0.0 {
                        *l *= cfg.repeat_penalty;
                    } else {
                        *l /= cfg.repeat_penalty;
                    }
                }
                if has_freq {
                    *l -= cfg.frequency_penalty * (count as f32);
                }
                if has_pres {
                    *l -= cfg.presence_penalty;
                }
            }
        }
    }

    pub fn check_stop_after_push(&self, cfg: &SamplerConfig, new_token: u32) -> bool {
        if cfg.eog_tokens.contains(&new_token) {
            return true;
        }
        for seq in &cfg.stop_sequences {
            if !seq.is_empty() && self.full_tail.ends_with(seq.as_slice()) {
                return true;
            }
        }
        false
    }
}

/// Draft token probability distribution reported by MTP, N-gram, or an Elastic Helper.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum DraftTokenDist {
    Full { probs: Vec<f32> },
    SparseTopM {
        entries: Vec<(u32, f32)>,
        #[serde(default)]
        tail_mass: f32,
    },
    GreedyOneHot { token: u32 },
}

impl DraftTokenDist {
    pub fn prob_of(&self, token_id: u32) -> f32 {
        match self {
            Self::Full { probs } => probs.get(token_id as usize).copied().unwrap_or(0.0),
            Self::SparseTopM { entries, .. } => entries
                .iter()
                .find(|(id, _)| *id == token_id)
                .map(|(_, p)| *p)
                .unwrap_or(0.0),
            Self::GreedyOneHot { token } => {
                if *token == token_id {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    pub fn has_unrepresented_tail(&self) -> bool {
        match self {
            Self::Full { .. } | Self::GreedyOneHot { .. } => false,
            Self::SparseTopM { entries, tail_mass } => {
                let sum: f64 = entries.iter().map(|(_, p)| *p as f64).sum();
                !tail_mass.is_finite()
                    || *tail_mass > 1e-5
                    || !sum.is_finite()
                    || (1.0 - sum).abs() > 1e-3
            }
        }
    }

    pub fn is_well_formed(&self) -> bool {
        match self {
            Self::Full { probs } => {
                if probs.is_empty() || !probs.iter().all(|p| p.is_finite() && *p >= 0.0) {
                    return false;
                }
                let sum: f64 = probs.iter().map(|&p| p as f64).sum();
                sum.is_finite() && (sum - 1.0).abs() <= 1e-2
            }
            Self::SparseTopM { entries, tail_mass } => {
                tail_mass.is_finite()
                    && *tail_mass >= 0.0
                    && entries.iter().all(|(_, p)| p.is_finite() && *p >= 0.0)
            }
            Self::GreedyOneHot { .. } => true,
        }
    }
}

/// Reusable scratch buffers eliminating per-token allocations across 151K+ vocabularies.
#[derive(Debug, Default)]
pub struct SamplerScratch {
    pub logits_buf: Vec<f32>,
    pub indexed_buf: Vec<(usize, f64)>,
    pub probs_buf: Vec<f32>,
    pub residual_buf: Vec<f64>,
}

impl SamplerScratch {
    pub fn with_vocab(vocab_size: usize) -> Self {
        Self {
            logits_buf: Vec::with_capacity(vocab_size),
            indexed_buf: Vec::with_capacity(vocab_size),
            probs_buf: Vec::with_capacity(vocab_size),
            residual_buf: Vec::with_capacity(vocab_size),
        }
    }
}

/// Deterministic greedy argmax over logits (lowest token ID wins ties; NaNs ignored).
#[inline]
pub fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_id = idx;
        }
    }
    best_id as u32
}

/// Computes exact full-vocabulary target probabilities into `scratch.probs_buf` in `f64` precision.
pub fn compute_target_probs_into(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    scratch: &mut SamplerScratch,
) {
    let vocab = raw_logits.len();
    scratch.probs_buf.clear();
    if vocab == 0 {
        return;
    }

    scratch.logits_buf.clear();
    scratch.logits_buf.extend_from_slice(raw_logits);
    state.apply_penalties(&mut scratch.logits_buf, cfg);

    if cfg.is_greedy() {
        let best = greedy_argmax(&scratch.logits_buf) as usize;
        scratch.probs_buf.resize(vocab, 0.0);
        scratch.probs_buf[best] = 1.0;
        return;
    }

    let inv_temp = 1.0_f64 / (cfg.temperature as f64);
    scratch.indexed_buf.clear();
    scratch.indexed_buf.reserve(vocab);
    for (i, &l) in scratch.logits_buf.iter().enumerate() {
        let scaled = if l.is_finite() {
            (l as f64) * inv_temp
        } else {
            f64::NEG_INFINITY
        };
        scratch.indexed_buf.push((i, scaled));
    }

    let need_sort = (cfg.top_k > 0 && cfg.top_k < vocab)
        || (cfg.top_p > 0.0 && cfg.top_p < 1.0)
        || cfg.min_p > 0.0;

    if need_sort {
        scratch.indexed_buf.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
    }

    if cfg.top_k > 0 && cfg.top_k < scratch.indexed_buf.len() {
        scratch.indexed_buf.truncate(cfg.top_k);
    }

    let max_logit = scratch
        .indexed_buf
        .iter()
        .map(|(_, l)| *l)
        .fold(f64::NEG_INFINITY, f64::max);

    if !max_logit.is_finite() {
        let uniform = 1.0_f32 / (vocab as f32);
        scratch.probs_buf.resize(vocab, uniform);
        return;
    }

    let mut sum_exp = 0.0_f64;
    for (_, val) in &mut scratch.indexed_buf {
        let e = if val.is_finite() {
            (*val - max_logit).exp()
        } else {
            0.0
        };
        *val = e;
        sum_exp += e;
    }

    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        let best = greedy_argmax(&scratch.logits_buf) as usize;
        scratch.probs_buf.resize(vocab, 0.0);
        scratch.probs_buf[best] = 1.0;
        return;
    }

    let inv_sum = 1.0_f64 / sum_exp;
    for (_, e) in &mut scratch.indexed_buf {
        *e *= inv_sum;
    }

    if cfg.min_p > 0.0 && cfg.min_p < 1.0 {
        let max_p = scratch.indexed_buf[0].1;
        let threshold = max_p * (cfg.min_p as f64);
        let keep = scratch
            .indexed_buf
            .iter()
            .position(|(_, p)| *p < threshold)
            .unwrap_or(scratch.indexed_buf.len())
            .max(1);
        scratch.indexed_buf.truncate(keep);
    }

    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0_f64;
        let mut keep = scratch.indexed_buf.len();
        for (idx, (_, p)) in scratch.indexed_buf.iter().enumerate() {
            cum += *p;
            if cum >= cfg.top_p as f64 {
                keep = idx + 1;
                break;
            }
        }
        scratch.indexed_buf.truncate(keep.max(1));
    }

    let final_sum: f64 = scratch.indexed_buf.iter().map(|(_, p)| *p).sum();
    scratch.probs_buf.resize(vocab, 0.0);
    if final_sum > 0.0 && final_sum.is_finite() {
        let inv_final = 1.0_f64 / final_sum;
        for &(idx, p) in &scratch.indexed_buf {
            scratch.probs_buf[idx] = (p * inv_final) as f32;
        }
    } else {
        let best = greedy_argmax(&scratch.logits_buf) as usize;
        scratch.probs_buf[best] = 1.0;
    }
}

/// Samples a single token deterministically (greedy) or via exact `f64` inverse-CDF.
pub fn sample_token_with_scratch<R: Rng + ?Sized>(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    rng: &mut R,
    scratch: &mut SamplerScratch,
) -> u32 {
    if cfg.is_greedy() && !cfg.has_penalties() {
        return greedy_argmax(raw_logits);
    }
    compute_target_probs_into(raw_logits, state, cfg, scratch);
    if cfg.is_greedy() {
        return greedy_argmax(&scratch.probs_buf);
    }
    sample_categorical_f32(&scratch.probs_buf, rng)
}

pub fn sample_categorical_f32<R: Rng + ?Sized>(probs: &[f32], rng: &mut R) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let total: f64 = probs
        .iter()
        .filter(|p| p.is_finite() && **p > 0.0)
        .map(|&p| p as f64)
        .sum();
    if total <= 0.0 || !total.is_finite() {
        return greedy_argmax(probs);
    }
    let target = rng.gen::<f64>() * total;
    let mut acc = 0.0_f64;
    let mut last_pos = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            last_pos = idx;
            acc += p as f64;
            if target < acc {
                return idx as u32;
            }
        }
    }
    last_pos as u32
}

pub fn sample_categorical_f64<R: Rng + ?Sized>(weights: &[f64], rng: &mut R) -> u32 {
    if weights.is_empty() {
        return 0;
    }
    let total: f64 = weights
        .iter()
        .filter(|w| w.is_finite() && **w > 0.0)
        .copied()
        .sum();
    if total <= 0.0 || !total.is_finite() {
        return 0;
    }
    let target = rng.gen::<f64>() * total;
    let mut acc = 0.0_f64;
    let mut last_pos = 0usize;
    for (idx, &w) in weights.iter().enumerate() {
        if w.is_finite() && w > 0.0 {
            last_pos = idx;
            acc += w;
            if target < acc {
                return idx as u32;
            }
        }
    }
    last_pos as u32
}

/// Top-N token IDs ordered descending by probability (lowest ID wins ties).
pub fn top_candidates_from_probs(probs: &[f32], limit: usize) -> Vec<u32> {
    let mut pairs: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_finite() && **p > 0.0)
        .map(|(i, &p)| (i, p))
        .collect();
    pairs.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    pairs
        .into_iter()
        .take(limit)
        .map(|(i, _)| i as u32)
        .collect()
}

/// Outcome of lossless verification over a speculative draft chunk `[d_0, ..., d_{k-1}]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkVerifyOutcome {
    pub accepted_len: usize,
    pub bonus_token: Option<u32>,
    pub committed_delta: Vec<u32>,
    pub rolled_back: bool,
    pub eog_hit: bool,
    pub next_top_candidates: Vec<u32>,
}

/// Single-position lossless Leviathan/Chen rejection + exact full-vocab `f64` residual sampler.
pub fn verify_single_stochastic_step<R: Rng + ?Sized>(
    target_probs: &[f32],
    draft_token: u32,
    draft_dist: &DraftTokenDist,
    rng: &mut R,
    residual_buf: &mut Vec<f64>,
) -> (bool, u32) {
    if !draft_dist.is_well_formed() || draft_dist.has_unrepresented_tail() {
        return (false, sample_categorical_f32(target_probs, rng));
    }

    let q_x = draft_dist.prob_of(draft_token) as f64;
    if !q_x.is_finite() || q_x <= 0.0 {
        return (false, sample_categorical_f32(target_probs, rng));
    }

    let p_x = target_probs
        .get(draft_token as usize)
        .copied()
        .unwrap_or(0.0) as f64;
    let accept_prob = if p_x <= 0.0 || !p_x.is_finite() {
        0.0
    } else {
        (p_x / q_x).min(1.0)
    };

    if rng.gen::<f64>() < accept_prob {
        return (true, draft_token);
    }

    // Exact residual r(v) = max(0, p(v) - q(v)) in f64 across the full vocabulary.
    residual_buf.clear();
    residual_buf.resize(target_probs.len(), 0.0);
    let mut z = 0.0_f64;
    match draft_dist {
        DraftTokenDist::Full { probs: q_probs } => {
            for (v, &p_v) in target_probs.iter().enumerate() {
                let q_v = q_probs.get(v).copied().unwrap_or(0.0) as f64;
                let diff = (p_v as f64 - q_v).max(0.0);
                residual_buf[v] = diff;
                z += diff;
            }
        }
        DraftTokenDist::SparseTopM { entries, .. } => {
            for (v, &p_v) in target_probs.iter().enumerate() {
                residual_buf[v] = p_v as f64;
            }
            for &(v, q_v) in entries {
                if let Some(slot) = residual_buf.get_mut(v as usize) {
                    *slot = (*slot - q_v as f64).max(0.0);
                }
            }
            z = residual_buf.iter().sum();
        }
        DraftTokenDist::GreedyOneHot { token } => {
            for (v, &p_v) in target_probs.iter().enumerate() {
                let q_v = if v as u32 == *token { 1.0 } else { 0.0 };
                let diff = (p_v as f64 - q_v).max(0.0);
                residual_buf[v] = diff;
                z += diff;
            }
        }
    }

    if z <= 0.0 || !z.is_finite() {
        (false, sample_categorical_f32(target_probs, rng))
    } else {
        (false, sample_categorical_f64(residual_buf, rng))
    }
}

/// Verifies a speculative batch `[anchor, d_0, ..., d_{k-1}]` given `k + 1` rows of full-vocab
/// FP32 target logits (`logits_rows.len() == draft_tokens.len() + 1`).
///
/// Maintains strict lossless equivalence with single-token autoregressive decoding and reports
/// whether KV/SSM rollback is required.
pub fn verify_speculative_chunk(
    logits_rows: &[&[f32]],
    draft_tokens: &[u32],
    draft_dists: &[DraftTokenDist],
    state: &mut ActiveSamplerState,
    cfg: &SamplerConfig,
    seed: u64,
    scratch: &mut SamplerScratch,
) -> ChunkVerifyOutcome {
    let k = draft_tokens.len();
    debug_assert!(logits_rows.len() > k);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut accepted_len = 0usize;
    let mut committed_delta = Vec::with_capacity(k + 1);

    for i in 0..k {
        let row = logits_rows[i];
        compute_target_probs_into(row, state, cfg, scratch);
        let d_tok = draft_tokens[i];
        let (accepted, emitted) = if cfg.is_greedy() {
            let best = greedy_argmax(&scratch.probs_buf);
            (best == d_tok, best)
        } else {
            let dist = draft_dists
                .get(i)
                .cloned()
                .unwrap_or(DraftTokenDist::GreedyOneHot { token: d_tok });
            // Move probs out briefly to avoid simultaneous borrow with residual_buf.
            let mut residual = std::mem::take(&mut scratch.residual_buf);
            let res = verify_single_stochastic_step(
                &scratch.probs_buf,
                d_tok,
                &dist,
                &mut rng,
                &mut residual,
            );
            scratch.residual_buf = residual;
            res
        };

        committed_delta.push(emitted);
        state.push_token(emitted);
        let stopped = state.check_stop_after_push(cfg, emitted);

        if accepted {
            accepted_len += 1;
            if stopped {
                // Truncating before remaining draft positions requires rolling back unconsumed KV.
                let rolled_back = accepted_len < k;
                let top = top_candidates_from_probs(&scratch.probs_buf, 8);
                return ChunkVerifyOutcome {
                    accepted_len,
                    bonus_token: None,
                    committed_delta,
                    rolled_back,
                    eog_hit: true,
                    next_top_candidates: top,
                };
            }
        } else {
            let top = top_candidates_from_probs(&scratch.probs_buf, 8);
            return ChunkVerifyOutcome {
                accepted_len,
                bonus_token: Some(emitted),
                committed_delta,
                rolled_back: true,
                eog_hit: stopped,
                next_top_candidates: top,
            };
        }
    }

    // All k draft tokens were accepted -> emit bonus token from row k!
    let final_row = logits_rows[k];
    compute_target_probs_into(final_row, state, cfg, scratch);
    let bonus = if cfg.is_greedy() {
        greedy_argmax(&scratch.probs_buf)
    } else {
        sample_categorical_f32(&scratch.probs_buf, &mut rng)
    };
    committed_delta.push(bonus);
    state.push_token(bonus);
    let eog_hit = state.check_stop_after_push(cfg, bonus);
    let top = top_candidates_from_probs(&scratch.probs_buf, 8);

    ChunkVerifyOutcome {
        accepted_len,
        bonus_token: Some(bonus),
        committed_delta,
        rolled_back: false,
        eog_hit,
        next_top_candidates: top,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_argmax_deterministic_lowest_id_and_ignores_nan() {
        let logits = [f32::NAN, 2.5, 2.5, 1.0, f32::NEG_INFINITY];
        assert_eq!(greedy_argmax(&logits), 1);
    }

    #[test]
    fn residual_rejection_preserves_exact_target_distribution() {
        // Target p = [0.1, 0.6, 0.2, 0.1], Draft q = [0.4, 0.2, 0.2, 0.2].
        // By Leviathan et al. Theorem 1, marginal emitted distribution MUST equal p identically!
        let p = [0.1_f32, 0.6, 0.2, 0.1];
        let q = [0.4_f32, 0.2, 0.2, 0.2];
        let dist = DraftTokenDist::Full { probs: q.to_vec() };
        let mut rng = StdRng::seed_from_u64(42);
        let mut residual = Vec::new();
        let mut counts = [0u64; 4];
        let n = 100_000u64;
        for _ in 0..n {
            let d = sample_categorical_f32(&q, &mut rng);
            let (_, tok) = verify_single_stochastic_step(&p, d, &dist, &mut rng, &mut residual);
            counts[tok as usize] += 1;
        }
        for i in 0..4 {
            let emp = (counts[i] as f64) / (n as f64);
            assert!(
                (emp - p[i] as f64).abs() < 0.01,
                "token {i}: empirical {emp:.4} vs target {:.4}",
                p[i]
            );
        }
    }

    #[test]
    fn speculative_chunk_greedy_accept_and_reject_match_exact_rows() {
        let r0 = [0.1_f32, 5.0, 0.2, 0.0]; // argmax = 1
        let r1 = [0.1_f32, 0.2, 6.0, 0.0]; // argmax = 2
        let r2 = [0.1_f32, 0.2, 0.3, 7.0]; // argmax = 3
        let rows: Vec<&[f32]> = vec![&r0, &r1, &r2];
        let cfg = SamplerConfig::greedy();
        let mut scratch = SamplerScratch::with_vocab(4);

        // Full accept: drafts [1, 2] -> commits [1, 2, 3], rolled_back=false.
        let mut st = ActiveSamplerState::new(64, &[], &[]);
        let out = verify_speculative_chunk(&rows, &[1, 2], &[], &mut st, &cfg, 1, &mut scratch);
        assert_eq!(out.accepted_len, 2);
        assert_eq!(out.bonus_token, Some(3));
        assert_eq!(out.committed_delta, vec![1, 2, 3]);
        assert!(!out.rolled_back);

        // Rejection at index 1: drafts [1, 0] -> accepts 1, rejects 0 -> commits [1, 2], rolled_back=true.
        let mut st2 = ActiveSamplerState::new(64, &[], &[]);
        let out2 = verify_speculative_chunk(&rows, &[1, 0], &[], &mut st2, &cfg, 1, &mut scratch);
        assert_eq!(out2.accepted_len, 1);
        assert_eq!(out2.bonus_token, Some(2));
        assert_eq!(out2.committed_delta, vec![1, 2]);
        assert!(out2.rolled_back);
    }
}
