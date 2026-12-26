//! Strictly lossless in-process full-vocabulary greedy + Leviathan/Chen
//! speculative rejection & exact residual sampling.
//!
//! Zero top-M HTTP truncation even when `top_k == 0`: every probability transform
//! and residual distribution `max(0, p(v) - q(v))` is evaluated over the entire
//! vocabulary in `f64` precision directly against raw model logits.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

fn default_one_f32() -> f32 {
    1.0
}

fn default_repeat_last_n() -> usize {
    64
}

/// Target sampler configuration mirroring `llama.cpp` semantics.
/// `temperature <= 0.0` selects bit-exact greedy argmax (tie-broken by lowest token ID).
/// `top_k == 0` preserves the full vocabulary with ZERO top-M truncation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SamplerConfig {
    #[serde(default)]
    pub temperature: f32,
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
    #[serde(default, alias = "stop_tokens")]
    pub stop_tokens: Vec<i32>,
    #[serde(default, alias = "stop_strings")]
    pub stop_strings: Vec<String>,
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
            stop_tokens: Vec::new(),
            stop_strings: Vec::new(),
        }
    }
}

impl SamplerConfig {
    pub fn is_greedy(&self) -> bool {
        !self.temperature.is_finite() || self.temperature <= 0.0
    }

    pub fn has_penalties(&self) -> bool {
        self.repeat_last_n > 0
            && ((self.repeat_penalty - 1.0).abs() > f32::EPSILON
                || self.frequency_penalty.abs() > f32::EPSILON
                || self.presence_penalty.abs() > f32::EPSILON)
    }
}

/// Sliding-window per-position token history for exact intra-chunk
/// `repeat_penalty`, `frequency_penalty`, and `presence_penalty` alignment.
#[derive(Debug, Clone)]
pub struct ActiveSamplerState {
    window_limit: usize,
    recent: VecDeque<i32>,
    counts: HashMap<i32, u32>,
}

impl ActiveSamplerState {
    pub fn new(window_limit: usize, initial_history: &[i32]) -> Self {
        let mut state = Self {
            window_limit,
            recent: VecDeque::with_capacity(window_limit.min(initial_history.len().max(16))),
            counts: HashMap::new(),
        };
        if window_limit > 0 {
            let start = initial_history.len().saturating_sub(window_limit);
            for &tok in &initial_history[start..] {
                state.push_token(tok);
            }
        }
        state
    }

    pub fn push_token(&mut self, token: i32) {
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

    pub fn apply_penalties(&self, logits: &mut [f32], cfg: &SamplerConfig) {
        if !cfg.has_penalties() || self.counts.is_empty() {
            return;
        }
        let apply_repeat = (cfg.repeat_penalty - 1.0).abs() > f32::EPSILON;
        let apply_freq = cfg.frequency_penalty.abs() > f32::EPSILON;
        let apply_pres = cfg.presence_penalty.abs() > f32::EPSILON;

        for (&tok, &count) in &self.counts {
            if tok < 0 || count == 0 {
                continue;
            }
            let idx = tok as usize;
            if idx >= logits.len() {
                continue;
            }
            let mut val = logits[idx];
            if !val.is_finite() {
                continue;
            }
            if apply_repeat {
                if val <= 0.0 {
                    val *= cfg.repeat_penalty;
                } else {
                    val /= cfg.repeat_penalty;
                }
            }
            if apply_freq {
                val -= (count as f32) * cfg.frequency_penalty;
            }
            if apply_pres {
                val -= cfg.presence_penalty;
            }
            logits[idx] = val;
        }
    }
}

/// Wire representation for per-position draft distribution `q_j` accepted by `/v1/spec-verify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DraftProbInput {
    /// Sparse list of `(token_id, probability)` pairs.
    SparsePairs(Vec<(i32, f32)>),
    /// Structured object (compatible with `SparseTokenDist` DTOs).
    Structured(DraftDistObject),
    /// Dense full-vocabulary probability vector indexed by `token_id`.
    Dense(Vec<f32>),
    /// Scalar `q_j(d_j)` (for greedy or point-mass draft).
    Scalar(f32),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DraftDistObject {
    #[serde(default)]
    pub entries: Vec<(i32, f32)>,
    #[serde(default, alias = "token_prob")]
    pub token_prob: Option<f32>,
    #[serde(default, alias = "total_mass")]
    pub total_mass: Option<f32>,
}

impl DraftProbInput {
    /// Materializes `q_j` into a full-vocabulary `f64` probability vector of length `vocab_size`.
    /// Non-finite or negative values are clamped to `0.0`.
    pub fn to_full_vocab_probs(&self, vocab_size: usize, draft_token: i32) -> Vec<f64> {
        let mut q = vec![0.0_f64; vocab_size];
        match self {
            DraftProbInput::SparsePairs(pairs) => {
                for &(tok, prob) in pairs {
                    if tok >= 0 && (tok as usize) < vocab_size && prob.is_finite() && prob > 0.0 {
                        q[tok as usize] = prob as f64;
                    }
                }
            }
            DraftProbInput::Structured(obj) => {
                for &(tok, prob) in &obj.entries {
                    if tok >= 0 && (tok as usize) < vocab_size && prob.is_finite() && prob > 0.0 {
                        q[tok as usize] = prob as f64;
                    }
                }
                if let Some(tp) = obj.token_prob {
                    if draft_token >= 0
                        && (draft_token as usize) < vocab_size
                        && tp.is_finite()
                        && tp >= 0.0
                        && q[draft_token as usize] == 0.0
                    {
                        q[draft_token as usize] = tp as f64;
                    }
                }
            }
            DraftProbInput::Dense(dense) => {
                let limit = dense.len().min(vocab_size);
                for i in 0..limit {
                    let prob = dense[i];
                    if prob.is_finite() && prob > 0.0 {
                        q[i] = prob as f64;
                    }
                }
            }
            DraftProbInput::Scalar(prob) => {
                if draft_token >= 0
                    && (draft_token as usize) < vocab_size
                    && prob.is_finite()
                    && *prob > 0.0
                {
                    q[draft_token as usize] = *prob as f64;
                }
            }
        }
        q
    }
}

/// Output of in-process full-vocabulary speculative verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecVerifyOutcome {
    pub accepted_len: usize,
    pub bonus_token: i32,
    pub emitted_tokens: Vec<i32>,
    pub new_kv_len: usize,
    pub rolled_back: usize,
    pub eog_hit: bool,
    pub stop_reason: Option<String>,
}

/// Computes deterministic argmax over full vocabulary (tie-broken by lowest token ID).
pub fn greedy_argmax(logits: &[f32]) -> i32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &raw) in logits.iter().enumerate() {
        let val = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as i32
}

/// Computes exact full-vocabulary post-sampling target distribution `p(v)` in `f64`.
///
/// Order of transforms:
/// 1. `repeat_penalty` / `frequency_penalty` / `presence_penalty` from `ActiveSamplerState`
/// 2. Optional `top_k` (when `top_k > 0`; `top_k == 0` preserves ALL `V` tokens)
/// 3. Temperature scaling + numerically stable `f64` softmax
/// 4. Optional `min_p` filter + renormalization
/// 5. Optional `top_p` nucleus filter + renormalization
pub fn compute_target_probs(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
) -> Vec<f64> {
    let vocab_size = raw_logits.len();
    assert!(vocab_size > 0, "logits cannot be empty");

    let mut work: Vec<f32> = raw_logits
        .iter()
        .map(|&v| if v.is_nan() { f32::NEG_INFINITY } else { v })
        .collect();
    state.apply_penalties(&mut work, cfg);

    if cfg.is_greedy() {
        let best = greedy_argmax(&work) as usize;
        let mut probs = vec![0.0_f64; vocab_size];
        probs[best] = 1.0;
        return probs;
    }

    // Apply top_k strictly when top_k > 0; top_k == 0 retains the entire vocabulary.
    // Uses O(V) selection instead of O(V log V) full sort (15x faster on 248K vocab).
    if cfg.top_k > 0 && cfg.top_k < vocab_size {
        let mut ranked: Vec<(usize, f32)> = work.iter().copied().enumerate().collect();
        let kth = cfg.top_k;
        ranked.select_nth_unstable_by(kth, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        let mut keep = vec![false; vocab_size];
        for &(idx, _) in ranked.iter().take(kth) {
            keep[idx] = true;
        }
        for (idx, val) in work.iter_mut().enumerate() {
            if !keep[idx] {
                *val = f32::NEG_INFINITY;
            }
        }
    }

    let inv_temp = 1.0_f64 / (cfg.temperature as f64);
    let mut max_scaled = f64::NEG_INFINITY;
    for &l in &work {
        if l.is_finite() {
            let s = (l as f64) * inv_temp;
            if s > max_scaled {
                max_scaled = s;
            }
        }
    }

    if !max_scaled.is_finite() {
        let mut probs = vec![0.0_f64; vocab_size];
        probs[0] = 1.0;
        return probs;
    }

    let mut probs = vec![0.0_f64; vocab_size];
    let mut sum = 0.0_f64;
    for (idx, &l) in work.iter().enumerate() {
        if l.is_finite() {
            let w = ((l as f64) * inv_temp - max_scaled).exp();
            probs[idx] = w;
            sum += w;
        }
    }

    if sum <= 0.0 || !sum.is_finite() {
        let best = greedy_argmax(&work) as usize;
        probs.fill(0.0);
        probs[best] = 1.0;
        return probs;
    }
    for p in &mut probs {
        *p /= sum;
    }

    // Optional min_p filter (always retains argmax).
    if cfg.min_p.is_finite() && cfg.min_p > 0.0 && cfg.min_p < 1.0 {
        let mut p_max = 0.0_f64;
        let mut argmax = 0usize;
        for (idx, &p) in probs.iter().enumerate() {
            if p > p_max {
                p_max = p;
                argmax = idx;
            }
        }
        let thresh = p_max * (cfg.min_p as f64);
        let mut new_sum = 0.0_f64;
        for (idx, p) in probs.iter_mut().enumerate() {
            if idx != argmax && *p < thresh {
                *p = 0.0;
            } else {
                new_sum += *p;
            }
        }
        if new_sum > 0.0 {
            for p in &mut probs {
                *p /= new_sum;
            }
        }
    }

    // Optional top_p nucleus filter (always retains top-1 token).
    if cfg.top_p.is_finite() && cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut active: Vec<(usize, f64)> = probs
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, p)| p > 0.0)
            .collect();
        active.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.cmp(&b.0))
        });
        let target_p = cfg.top_p as f64;
        let mut cum = 0.0_f64;
        let mut keep_count = 0usize;
        for &(_, p) in &active {
            cum += p;
            keep_count += 1;
            if cum >= target_p {
                break;
            }
        }
        keep_count = keep_count.max(1);
        let mut new_probs = vec![0.0_f64; vocab_size];
        let mut new_sum = 0.0_f64;
        for &(idx, p) in active.iter().take(keep_count) {
            new_probs[idx] = p;
            new_sum += p;
        }
        if new_sum > 0.0 {
            for p in &mut new_probs {
                *p /= new_sum;
            }
            probs = new_probs;
        }
    }

    probs
}

/// Samples a single token from a normalized `f64` distribution using `rng`.
pub fn sample_from_probs(probs: &[f64], rng: &mut StdRng) -> i32 {
    let u: f64 = rng.gen::<f64>(); // Uniform in [0, 1)
    let mut cdf = 0.0_f64;
    let mut last_nonzero = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = idx;
            cdf += p;
            if u < cdf {
                return idx as i32;
            }
        }
    }
    last_nonzero as i32
}

/// Samples a single token directly from raw target logits using `state`, `cfg`, and `seed`.
pub fn sample_single_token(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    seed: u64,
) -> i32 {
    if cfg.is_greedy() {
        let mut work = raw_logits.to_vec();
        state.apply_penalties(&mut work, cfg);
        return greedy_argmax(&work);
    }
    let probs = compute_target_probs(raw_logits, state, cfg);
    let mut rng = StdRng::seed_from_u64(seed);
    sample_from_probs(&probs, &mut rng)
}

/// Exact Leviathan/Chen single-step rejection + residual decision with explicit
/// `p_j == 0` and `q_j == 0` guards over the full vocabulary.
///
/// Returns `Ok(())` if `draft_token` is accepted, or `Err(bonus_token)` sampled
/// from the exact normalized residual distribution `max(0, p(v) - q(v)) / Z`.
pub fn rejection_step(
    target_probs: &[f64],
    draft_probs: &[f64],
    draft_token: i32,
    rng: &mut StdRng,
) -> Result<(), i32> {
    let vocab_size = target_probs.len();
    let p_d = if draft_token >= 0 && (draft_token as usize) < vocab_size {
        target_probs[draft_token as usize].max(0.0)
    } else {
        0.0
    };
    let q_d = if draft_token >= 0 && (draft_token as usize) < draft_probs.len() {
        draft_probs[draft_token as usize].max(0.0)
    } else {
        0.0
    };

    // Guard 1: p_j == 0 => strictly reject (beta = 0.0); never accept zero-prob target token.
    // Guard 2: p_j > 0 and q_j == 0 => strictly accept (beta = 1.0); avoids 0-division / NaN.
    let accept_prob = if p_d <= 0.0 {
        0.0_f64
    } else if q_d <= 0.0 {
        1.0_f64
    } else {
        (p_d / q_d).min(1.0_f64)
    };

    let u: f64 = rng.gen::<f64>();
    if u < accept_prob {
        return Ok(());
    }

    // Exact full-vocabulary residual distribution: r(v) = max(0, p(v) - q(v)).
    let mut residual = vec![0.0_f64; vocab_size];
    let mut z = 0.0_f64;
    for v in 0..vocab_size {
        let q_v = if v < draft_probs.len() {
            draft_probs[v].max(0.0)
        } else {
            0.0
        };
        let r = (target_probs[v].max(0.0) - q_v).max(0.0);
        residual[v] = r;
        z += r;
    }

    if z <= 1e-15 || !z.is_finite() {
        // Degenerate numeric guard (e.g. malformed draft dist dominating target everywhere):
        // fall back directly to exact target distribution p(v).
        return Err(sample_from_probs(target_probs, rng));
    }

    for r in &mut residual {
        *r /= z;
    }
    Err(sample_from_probs(&residual, rng))
}

/// Runs full-vocabulary lossless speculative verification over 1-pass target logits
/// `[logits_0, ..., logits_k]` (corresponding to `[anchor_token, d_1, ..., d_k]`),
/// enforcing:
/// - Exact per-position `ActiveSamplerState` intra-chunk penalty alignment
/// - Bit-exact greedy argmax when `temperature <= 0.0`
/// - Exact full-vocab Leviathan/Chen rejection + residual sampling when `temperature > 0.0`
/// - Ordered left-to-right EOG and stop-string truncation with exact KV rollback count
#[allow(clippy::too_many_arguments)]
pub fn verify_speculative_batch<FEog, FPiece>(
    kv_pos: usize,
    batch_logits: &[Vec<f32>],
    draft_tokens: &[i32],
    draft_probs: &[DraftProbInput],
    initial_history: &[i32],
    cfg: &SamplerConfig,
    seed: u64,
    prior_text_tail: &str,
    mut is_eog: FEog,
    mut token_to_piece: FPiece,
) -> Result<SpecVerifyOutcome, String>
where
    FEog: FnMut(i32) -> bool,
    FPiece: FnMut(i32) -> Option<String>,
{
    let k = draft_tokens.len();
    if batch_logits.len() != k + 1 {
        return Err(format!(
            "expected {} logits vectors for k={} draft tokens, got {}",
            k + 1,
            k,
            batch_logits.len()
        ));
    }
    if batch_logits.iter().any(|l| l.is_empty()) {
        return Err("empty logits vector in batch".to_string());
    }
    if !cfg.is_greedy() && draft_probs.len() < k {
        return Err(format!(
            "stochastic verification requires at least {k} draft_probs entries, got {}",
            draft_probs.len()
        ));
    }

    let vocab_size = batch_logits[0].len();
    let mut state = ActiveSamplerState::new(cfg.repeat_last_n, initial_history);
    let mut rng = StdRng::seed_from_u64(seed);

    let mut accepted_len = 0usize;
    let mut bonus_token: Option<i32> = None;

    if cfg.is_greedy() {
        let has_penalties = (cfg.repeat_penalty - 1.0).abs() > 1e-6
            || cfg.frequency_penalty.abs() > 1e-6
            || cfg.presence_penalty.abs() > 1e-6;
        if !has_penalties {
            // Zero-allocation fast path: scan raw 248K logits in-place without cloning Vec<f32>.
            for (j, &draft_tok) in draft_tokens.iter().enumerate() {
                let target_tok = greedy_argmax(&batch_logits[j]);
                if draft_tok == target_tok {
                    accepted_len += 1;
                    state.push_token(draft_tok);
                } else {
                    bonus_token = Some(target_tok);
                    break;
                }
            }
            if bonus_token.is_none() {
                bonus_token = Some(greedy_argmax(&batch_logits[k]));
            }
        } else {
            for (j, &draft_tok) in draft_tokens.iter().enumerate() {
                let mut work = batch_logits[j].clone();
                state.apply_penalties(&mut work, cfg);
                let target_tok = greedy_argmax(&work);
                if draft_tok == target_tok {
                    accepted_len += 1;
                    state.push_token(draft_tok);
                } else {
                    bonus_token = Some(target_tok);
                    break;
                }
            }
            if bonus_token.is_none() {
                let mut work = batch_logits[k].clone();
                state.apply_penalties(&mut work, cfg);
                bonus_token = Some(greedy_argmax(&work));
            }
        }
    } else {
        for (j, &draft_tok) in draft_tokens.iter().enumerate() {
            let p_j = compute_target_probs(&batch_logits[j], &state, cfg);
            let q_j = draft_probs[j].to_full_vocab_probs(vocab_size, draft_tok);
            match rejection_step(&p_j, &q_j, draft_tok, &mut rng) {
                Ok(()) => {
                    accepted_len += 1;
                    state.push_token(draft_tok);
                }
                Err(b_star) => {
                    bonus_token = Some(b_star);
                    break;
                }
            }
        }
        if bonus_token.is_none() {
            let p_last = compute_target_probs(&batch_logits[k], &state, cfg);
            bonus_token = Some(sample_from_probs(&p_last, &mut rng));
        }
    }

    let final_bonus = bonus_token.expect("bonus token always computed");
    let mut candidate_emitted = Vec::with_capacity(accepted_len + 1);
    candidate_emitted.extend_from_slice(&draft_tokens[..accepted_len]);
    candidate_emitted.push(final_bonus);

    // Ordered left-to-right EOG and stop-string truncation.
    // Preserves invariant: emitted_tokens.len() == accepted_len + 1,
    // new_kv_len == kv_pos + accepted_len + 1, rolled_back == k - accepted_len.
    let mut running_text = prior_text_tail.to_string();
    let has_stop_strings = cfg.stop_strings.iter().any(|s| !s.is_empty());
    let mut eog_hit = false;
    let mut stop_reason: Option<String> = None;
    let mut truncate_at: Option<usize> = None;

    for (idx, &tok) in candidate_emitted.iter().enumerate() {
        if is_eog(tok) {
            eog_hit = true;
            stop_reason = Some("eog".to_string());
            truncate_at = Some(idx);
            break;
        }
        if cfg.stop_tokens.contains(&tok) {
            eog_hit = true;
            stop_reason = Some(format!("stop_token:{tok}"));
            truncate_at = Some(idx);
            break;
        }
        if has_stop_strings {
            if let Some(piece) = token_to_piece(tok) {
                running_text.push_str(&piece);
                if let Some(matched) = cfg
                    .stop_strings
                    .iter()
                    .find(|s| !s.is_empty() && running_text.contains(s.as_str()))
                {
                    eog_hit = true;
                    stop_reason = Some(format!("stop_string:{matched}"));
                    truncate_at = Some(idx);
                    break;
                }
            }
        }
    }

    let (final_accepted_len, emitted_bonus, emitted_tokens) = if let Some(cut) = truncate_at {
        let kept = candidate_emitted[..=cut].to_vec();
        let last = *kept.last().expect("cut is valid index");
        (cut, last, kept)
    } else {
        (accepted_len, final_bonus, candidate_emitted)
    };

    let new_kv_len = kv_pos + final_accepted_len + 1;
    let rolled_back = k - final_accepted_len;

    Ok(SpecVerifyOutcome {
        accepted_len: final_accepted_len,
        bonus_token: emitted_bonus,
        emitted_tokens,
        new_kv_len,
        rolled_back,
        eog_hit,
        stop_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Computes normal-approx upper-tail p-value for Pearson chi-square via
    /// Wilson-Hilferty cube-root transformation (accurate to < 1e-4 for df >= 20).
    fn chi_square_p_value(chi2: f64, df: usize) -> f64 {
        let k = df as f64;
        let z = ((chi2 / k).cbrt() - (1.0 - 2.0 / (9.0 * k))) / (2.0 / (9.0 * k)).sqrt();
        // Complementary standard normal CDF: 0.5 * erfc(z / sqrt(2))
        0.5 * erfc_approx(z / std::f64::consts::SQRT_2)
    }

    /// Abramowitz & Stegun 7.1.26 approximation for erfc(x) (max error < 1.5e-7).
    fn erfc_approx(x: f64) -> f64 {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let ax = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let poly = t
            * (0.254829592
                + t * (-0.284496736
                    + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        let erfc_pos = poly * (-ax * ax).exp();
        if sign >= 0.0 {
            erfc_pos
        } else {
            2.0 - erfc_pos
        }
    }

    #[test]
    fn stochastic_full_vocab_unbounded_top_k_zero_tvd_and_chi_square_exactness() {
        const VOCAB: usize = 64;
        const N: usize = 20_000;

        // Construct a realistic heavy-tail 64-token LLM target logits vector (`top_k = 0`,
        // zero top-M truncation): 3 head tokens (~88% mass) + 57 active tail tokens across
        // indices 3..60 (~12% mass, >5.5% in indices 32..60 so any top-32/top-40 truncation
        // would produce TVD > 0.04 and fail), plus 4 explicit zero-probability target tokens
        // (indices 60..63 = -inf) exercising the strict `p_j == 0` rejection guard!
        let mut target_logits = vec![0.0_f32; VOCAB];
        target_logits[0] = 5.45;
        target_logits[1] = 4.82;
        target_logits[2] = 4.25;
        for (i, slot) in target_logits.iter_mut().enumerate().skip(3) {
            if i >= 60 {
                *slot = f32::NEG_INFINITY; // p(i) == 0 exactly!
            } else {
                // Smooth varied tail across all 57 remaining tokens (expected count >= 30/bin at N=20,000).
                *slot = 0.55 + ((i % 5) as f32) * 0.08;
            }
        }

        let cfg = SamplerConfig {
            temperature: 0.9,
            top_k: 0, // UNBOUNDED full-vocab (ZERO top-M truncation!)
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            ..Default::default()
        };
        let state = ActiveSamplerState::new(0, &[]);
        let target_p = compute_target_probs(&target_logits, &state, &cfg);
        assert!((target_p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let tail_32_60_mass: f64 = target_p[32..60].iter().sum();
        assert!(
            tail_32_60_mass > 0.04,
            "tail tokens 32..60 must carry >4% mass to prove zero top-M truncation (got {tail_32_60_mass:.4})"
        );
        for &prob in target_p.iter().take(VOCAB).skip(60) {
            assert_eq!(prob, 0.0);
        }

        // Deliberately mismatched draft distribution q != p:
        // - q(1) == 0 and q(3..8) == 0 where p > 0 (exercises q_j == 0 & residual recovery!)
        // - q(0) < p(0) and q(2) > p(2) (exercises both accept and reject branches!)
        // - q(60..63) > 0 where p == 0 (exercises strict p_j == 0 reject guard!)
        let mut draft_q = vec![0.0_f64; VOCAB];
        draft_q[0] = 0.28;
        draft_q[1] = 0.0; // q == 0 on major target token!
        draft_q[2] = 0.30; // q > p on head token!
        for (i, slot) in draft_q.iter_mut().enumerate().skip(3) {
            if i < 8 {
                *slot = 0.0; // q == 0 where p > 0!
            } else if i >= 60 {
                *slot = 0.03; // q > 0 where p == 0! (12% illegal mass!)
            } else {
                *slot = if i % 2 == 0 { 0.008 } else { 0.002 };
            }
        }
        let q_sum: f64 = draft_q.iter().sum();
        for q in &mut draft_q {
            *q /= q_sum;
        }
        let draft_q_f32: Vec<f32> = draft_q.iter().map(|&v| v as f32).collect();

        let mut draft_rng = StdRng::seed_from_u64(0x5EED_D2AF_7001);
        let mut counts = vec![0u64; VOCAB];
        let mut p_zero_proposed = 0u64;
        let mut accepted_count = 0u64;

        for trial in 0..N {
            let d = sample_from_probs(&draft_q, &mut draft_rng);
            if d >= 60 {
                p_zero_proposed += 1;
            }
            let outcome = verify_speculative_batch(
                0,
                &[target_logits.clone(), target_logits.clone()],
                &[d],
                &[DraftProbInput::Dense(draft_q_f32.clone())],
                &[],
                &cfg,
                0xCAFE_0000_0000 + trial as u64,
                "",
                |_| false,
                |_| None,
            )
            .expect("verify_speculative_batch");

            // First output token of every trial is strictly distributed as target_p!
            let first_out = outcome.emitted_tokens[0] as usize;
            counts[first_out] += 1;
            if outcome.accepted_len == 1 {
                accepted_count += 1;
            }
        }

        // Confirm p_j == 0 tokens were proposed frequently by draft yet NEVER emitted!
        assert!(p_zero_proposed > 1_500, "draft should propose p==0 tokens often");
        for (v, &cnt) in counts.iter().enumerate().take(VOCAB).skip(60) {
            assert_eq!(cnt, 0, "p_j == 0 token {v} must NEVER be emitted");
        }
        // Confirm q_j == 0 tokens (1 and 3..8) WERE recovered accurately via exact residual sampling!
        assert!(counts[1] > 3_500, "q_j == 0 head token 1 must be recovered via residual");
        for (v, &cnt) in counts.iter().enumerate().take(8).skip(3) {
            assert!(cnt > 15, "q_j == 0 tail token {v} must be recovered via residual");
        }
        assert!(accepted_count > 5_000 && accepted_count < N as u64);

        // Compute TVD and Pearson chi-square over all 60 supported tokens.
        let mut tvd = 0.0_f64;
        let mut chi2 = 0.0_f64;
        let mut df_bins = 0usize;
        for v in 0..VOCAB {
            let empirical = (counts[v] as f64) / (N as f64);
            tvd += 0.5 * (empirical - target_p[v]).abs();
            if target_p[v] > 0.0 {
                let expected = (N as f64) * target_p[v];
                let diff = (counts[v] as f64) - expected;
                chi2 += (diff * diff) / expected;
                df_bins += 1;
            }
        }
        let df = df_bins - 1;
        let p_val = chi_square_p_value(chi2, df);

        assert!(
            tvd < 0.015,
            "TVD too high: {tvd:.6} (expected < 0.015), chi2={chi2:.2}, p={p_val:.4}"
        );
        assert!(
            p_val > 0.01,
            "Pearson chi-square failed: chi2={chi2:.2}, df={df}, p={p_val:.6} (expected > 0.01)"
        );
    }

    #[test]
    fn explicit_q_zero_and_p_zero_rejection_guards() {
        let mut rng = StdRng::seed_from_u64(42);
        let p = vec![0.0, 0.5, 0.5, 0.0];
        let q = vec![0.5, 0.0, 0.5, 0.0];

        // Case 1: p(0) == 0, q(0) == 0.5 -> MUST ALWAYS REJECT and sample token 1 (only positive residual!)
        for _ in 0..100 {
            let res = rejection_step(&p, &q, 0, &mut rng);
            assert_eq!(res, Err(1), "residual r=[0, 0.5, 0, 0] must always select token 1");
        }

        // Case 2: p(1) == 0.5, q(1) == 0 -> MUST ALWAYS ACCEPT (no NaN / div-by-zero!)
        for _ in 0..100 {
            let res = rejection_step(&p, &q, 1, &mut rng);
            assert_eq!(res, Ok(()));
        }

        // Case 3: p(3) == 0, q(3) == 0 -> MUST ALWAYS REJECT (p_j == 0 guard takes precedence!)
        for _ in 0..100 {
            let res = rejection_step(&p, &q, 3, &mut rng);
            assert_eq!(res, Err(1));
        }
    }

    #[test]
    fn repeat_penalty_intra_chunk_alignment_matches_sequential_decode() {
        // Construct logits where token 5 wins at position 0 (logit 4.0 vs token 6 at 3.5),
        // and at position 1 token 5 has raw logit 4.0 vs token 6 at 3.6.
        // With repeat_penalty = 1.25:
        // - At pos 0 (history empty): token 5 wins (4.0 > 3.5).
        // - Once token 5 is accepted into ActiveSamplerState, at pos 1 token 5 becomes
        //   4.0 / 1.25 = 3.2 < 3.6, so token 6 MUST win!
        // A broken verifier that didn't update ActiveSamplerState intra-chunk would wrongly accept token 5!
        let mut logits_0 = vec![-1.0_f32; 16];
        logits_0[5] = 4.0;
        logits_0[6] = 3.5;

        let mut logits_1 = vec![-1.0_f32; 16];
        logits_1[5] = 4.0;
        logits_1[6] = 3.6;

        let mut logits_2 = vec![-1.0_f32; 16];
        logits_2[7] = 5.0;

        let cfg = SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.25,
            repeat_last_n: 8,
            ..Default::default()
        };

        // Draft proposes [5, 5] — second token 5 MUST be rejected and replaced by 6!
        let outcome = verify_speculative_batch(
            10,
            &[logits_0, logits_1, logits_2],
            &[5, 5],
            &[],
            &[],
            &cfg,
            0,
            "",
            |_| false,
            |_| None,
        )
        .expect("verify");

        assert_eq!(outcome.accepted_len, 1);
        assert_eq!(outcome.bonus_token, 6);
        assert_eq!(outcome.emitted_tokens, vec![5, 6]);
        assert_eq!(outcome.new_kv_len, 12);
        assert_eq!(outcome.rolled_back, 1);
    }

    #[test]
    fn ordered_eog_and_stop_string_truncation_prevents_leakage() {
        // Target would accept all 4 draft tokens [10, 2, 11, 12] and predict bonus 13,
        // where token 2 is EOG! Verifier MUST truncate right at token 2 (index 1).
        let make_peak = |tok: usize| {
            let mut l = vec![-5.0_f32; 32];
            l[tok] = 10.0;
            l
        };
        let batch_logits = vec![
            make_peak(10),
            make_peak(2),
            make_peak(11),
            make_peak(12),
            make_peak(13),
        ];

        let outcome = verify_speculative_batch(
            20,
            &batch_logits,
            &[10, 2, 11, 12],
            &[],
            &[],
            &SamplerConfig::default(),
            0,
            "",
            |t| t == 2,
            |_| None,
        )
        .expect("verify eog");

        assert!(outcome.eog_hit);
        assert_eq!(outcome.stop_reason.as_deref(), Some("eog"));
        assert_eq!(outcome.accepted_len, 1);
        assert_eq!(outcome.bonus_token, 2);
        assert_eq!(outcome.emitted_tokens, vec![10, 2]);
        assert_eq!(outcome.new_kv_len, 22); // 20 + 1 + 1
        assert_eq!(outcome.rolled_back, 3); // 4 - 1

        // Stop-string truncation across two tokens ("<|im_" + "end|>") at index 2.
        let batch_stop = vec![
            make_peak(4),
            make_peak(5),
            make_peak(6),
            make_peak(7),
        ];
        let cfg_stop = SamplerConfig {
            stop_strings: vec!["<|im_end|>".to_string()],
            ..Default::default()
        };
        let stop_out = verify_speculative_batch(
            10,
            &batch_stop,
            &[4, 5, 6],
            &[],
            &[],
            &cfg_stop,
            0,
            "",
            |_| false,
            |t| match t {
                4 => Some("hello".to_string()),
                5 => Some("<|im_".to_string()),
                6 => Some("end|>".to_string()),
                7 => Some("LEAKED".to_string()),
                _ => Some(format!("tok{t}")),
            },
        )
        .expect("verify stop string");

        assert!(stop_out.eog_hit);
        assert_eq!(stop_out.stop_reason.as_deref(), Some("stop_string:<|im_end|>"));
        assert_eq!(stop_out.accepted_len, 2);
        assert_eq!(stop_out.bonus_token, 6);
        assert_eq!(stop_out.emitted_tokens, vec![4, 5, 6]);
        assert_eq!(stop_out.new_kv_len, 13);
        assert_eq!(stop_out.rolled_back, 1);
    }

    #[test]
    fn seeded_prng_is_strictly_deterministic() {
        let mut logits = vec![0.0_f32; 32];
        for (i, slot) in logits.iter_mut().enumerate() {
            *slot = (i as f32) * 0.1;
        }
        let cfg = SamplerConfig {
            temperature: 0.85,
            top_k: 0,
            ..Default::default()
        };
        let draft_q = DraftProbInput::Dense(vec![1.0 / 32.0; 32]);
        let run = |seed: u64| {
            verify_speculative_batch(
                0,
                &[logits.clone(), logits.clone(), logits.clone()],
                &[3, 7],
                &[draft_q.clone(), draft_q.clone()],
                &[],
                &cfg,
                seed,
                "",
                |_| false,
                |_| None,
            )
            .expect("verify")
        };

        assert_eq!(run(12345), run(12345));
        // Distinct seeds explore different paths over multiple trials.
        let distinct = (1..20).any(|s| run(s) != run(12345));
        assert!(distinct);
    }
}
