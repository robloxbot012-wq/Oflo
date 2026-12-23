use crate::cluster::netcode::state::{ActiveSamplerState, DraftTokenDist, SamplerConfig};
use rand::Rng;

/// Exact deterministic argmax over a logit slice (lowest token ID wins ties; NaNs ignored).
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

/// Applies exact `ActiveSamplerState` penalties, temperature, `top_k` (only when `top_k > 0`;
/// never silently clamps when `top_k == 0`), `min_p`, and `top_p` to produce the exact target
/// probability distribution `p` over the full vocabulary.
pub fn compute_target_probs(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
) -> Vec<f32> {
    let vocab = raw_logits.len();
    if vocab == 0 {
        return Vec::new();
    }

    let mut logits = raw_logits.to_vec();
    state.apply_penalties(&mut logits, cfg);

    if cfg.is_greedy() {
        let best = greedy_argmax(&logits) as usize;
        let mut one_hot = vec![0.0_f32; vocab];
        one_hot[best] = 1.0;
        return one_hot;
    }

    let inv_temp = 1.0_f64 / (cfg.temperature as f64);
    let mut indexed: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            if l.is_finite() {
                (i, (l as f64) * inv_temp)
            } else {
                (i, f64::NEG_INFINITY)
            }
        })
        .collect();

    // Sort descending by logit with deterministic lowest-ID tie-break whenever top_k or top_p apply.
    let need_sort = (cfg.top_k > 0 && cfg.top_k < vocab)
        || (cfg.top_p > 0.0 && cfg.top_p < 1.0)
        || cfg.min_p > 0.0;

    if need_sort {
        indexed.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
    }

    if cfg.top_k > 0 && cfg.top_k < indexed.len() {
        indexed.truncate(cfg.top_k);
    }

    let max_logit = indexed
        .iter()
        .map(|(_, l)| *l)
        .fold(f64::NEG_INFINITY, f64::max);

    if !max_logit.is_finite() {
        let uniform = 1.0 / (vocab as f32);
        return vec![uniform; vocab];
    }

    let mut exp_pairs: Vec<(usize, f64)> = indexed
        .into_iter()
        .map(|(i, l)| {
            let e = if l.is_finite() {
                (l - max_logit).exp()
            } else {
                0.0
            };
            (i, e)
        })
        .collect();

    let sum_exp: f64 = exp_pairs.iter().map(|(_, e)| *e).sum();
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        let mut fallback = vec![0.0_f32; vocab];
        fallback[greedy_argmax(&logits) as usize] = 1.0;
        return fallback;
    }

    for (_, e) in &mut exp_pairs {
        *e /= sum_exp;
    }

    // Apply min_p (keeps tokens with p >= min_p * max_p, always retaining at least 1 token).
    if cfg.min_p > 0.0 && cfg.min_p < 1.0 {
        let max_p = exp_pairs[0].1;
        let threshold = max_p * (cfg.min_p as f64);
        let keep = exp_pairs
            .iter()
            .position(|(_, p)| *p < threshold)
            .unwrap_or(exp_pairs.len())
            .max(1);
        exp_pairs.truncate(keep);
    }

    // Apply top_p nucleus filter (always retaining at least 1 token).
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0_f64;
        let mut keep = exp_pairs.len();
        for (idx, (_, p)) in exp_pairs.iter().enumerate() {
            cum += *p;
            if cum >= cfg.top_p as f64 {
                keep = idx + 1;
                break;
            }
        }
        exp_pairs.truncate(keep.max(1));
    }

    // Renormalize in f64 onto full vocabulary slice.
    let final_sum: f64 = exp_pairs.iter().map(|(_, p)| *p).sum();
    let mut probs = vec![0.0_f32; vocab];
    if final_sum > 0.0 && final_sum.is_finite() {
        for (idx, p) in exp_pairs {
            probs[idx] = (p / final_sum) as f32;
        }
    } else {
        probs[greedy_argmax(&logits) as usize] = 1.0;
    }
    probs
}

/// Top-N token IDs ordered descending by probability (deterministic lowest-ID tie-break).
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

/// Exact inverse-CDF categorical sampling from an `f32` probability distribution.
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
    let mut last_positive = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            last_positive = idx;
            acc += p as f64;
            if target < acc {
                return idx as u32;
            }
        }
    }
    last_positive as u32
}

/// Exact inverse-CDF categorical sampling from an unnormalized non-negative `f64` weight vector.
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
    let mut last_positive = 0usize;
    for (idx, &w) in weights.iter().enumerate() {
        if w.is_finite() && w > 0.0 {
            last_positive = idx;
            acc += w;
            if target < acc {
                return idx as u32;
            }
        }
    }
    last_positive as u32
}

/// Result of lossless verification over a speculative draft chunk `[d_1, ..., d_k]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkVerificationOutcome {
    /// Number of draft tokens accepted (`0..=draft_tokens.len()`).
    pub accepted_len: usize,
    /// Bonus or rejection-corrected token (`None` only when EOG/stop occurred inside an accepted draft token).
    pub bonus_token: Option<u32>,
    /// Exact ordered tokens emitted by this verification step (truncated at first EOG/stop).
    pub committed_delta: Vec<u32>,
    /// True if any draft token was rejected or truncated early, requiring KV rollback.
    pub rolled_back: bool,
    /// True if an EOG token or stop sequence was hit.
    pub eog_hit: bool,
    /// Top candidate tokens from the final active target distribution (for Saguaro pre-speculation).
    pub next_top_candidates: Vec<u32>,
}

/// Strictly lossless single-position Leviathan/Chen rejection + exact residual sampler.
///
/// Guards:
/// - `q == 0` guard: if `draft_dist.prob_of(draft_token) <= 0.0`, rejects safely without `p/0`
///   division and draws directly from exact target `p`.
/// - Top-M tail guard: if `draft_dist.has_unrepresented_tail()` is true (`tail_mass > 1e-5`),
///   rejects unverified tail drafts and draws directly from exact target `p` so residual sampling
///   can never suffer top-M bias.
/// - Exact residual: `r(v) = max(0, p(v) - q(v)) / sum_w max(0, p(w) - q(w))` across full vocab.
pub fn verify_single_stochastic_step<R: Rng + ?Sized>(
    target_probs: &[f32],
    draft_token: u32,
    draft_dist: &DraftTokenDist,
    rng: &mut R,
) -> (bool /*accepted*/, u32 /*emitted_token*/) {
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

    let u: f64 = rng.gen::<f64>();
    if u < accept_prob {
        return (true, draft_token);
    }

    // Exact residual sampling: r(v) = max(0, p(v) - q(v)) over the FULL vocabulary.
    let mut residual = vec![0.0_f64; target_probs.len()];
    let mut z = 0.0_f64;
    match draft_dist {
        DraftTokenDist::Full { probs: q_probs } => {
            for (v, &p_v) in target_probs.iter().enumerate() {
                let q_v = q_probs.get(v).copied().unwrap_or(0.0) as f64;
                let diff = (p_v as f64 - q_v).max(0.0);
                residual[v] = diff;
                z += diff;
            }
        }
        DraftTokenDist::SparseTopM { entries, .. } => {
            for (v, &p_v) in target_probs.iter().enumerate() {
                residual[v] = p_v as f64;
            }
            for &(v, q_v) in entries {
                if let Some(slot) = residual.get_mut(v as usize) {
                    *slot = (*slot - q_v as f64).max(0.0);
                }
            }
            z = residual.iter().sum();
        }
        DraftTokenDist::GreedyOneHot { token } => {
            for (v, &p_v) in target_probs.iter().enumerate() {
                let q_v = if v as u32 == *token { 1.0 } else { 0.0 };
                let diff = (p_v as f64 - q_v).max(0.0);
                residual[v] = diff;
                z += diff;
            }
        }
    }

    let corrected = if z > 1e-12 && z.is_finite() {
        sample_categorical_f64(&residual, rng)
    } else {
        sample_categorical_f32(target_probs, rng)
    };
    (false, corrected)
}

/// Runs strictly lossless verification over a speculative draft chunk `draft_tokens[0..k]`
/// given Backbone target logits `step_logits[0..=k]`, maintaining exact per-position
/// `ActiveSamplerState` penalty updates and ordered EOG/stop truncation.
///
/// `step_logits[j]` is the target logit vector predicting `draft_tokens[j]` (after feeding
/// `[anchor, d_1..d_j]`), and `step_logits[k]` is the bonus logit vector after feeding `d_k`.
pub fn verify_chunk_lossless<R: Rng + ?Sized>(
    step_logits: &[Vec<f32>],
    draft_tokens: &[u32],
    draft_dists: &[DraftTokenDist],
    initial_state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    rng: &mut R,
) -> ChunkVerificationOutcome {
    let k = draft_tokens.len();
    assert!(
        step_logits.len() >= k + 1,
        "verify_chunk_lossless requires k + 1 logit vectors (got {}, k={})",
        step_logits.len(),
        k
    );

    let mut sim_state = initial_state.clone();
    let mut committed_delta = Vec::with_capacity(k + 1);
    let mut accepted_len = 0usize;

    for j in 0..k {
        let p_j = compute_target_probs(&step_logits[j], &sim_state, cfg);
        let d_j = draft_tokens[j];

        let (accepted, emitted) = if cfg.is_greedy() {
            let target_tok = greedy_argmax(&p_j);
            (d_j == target_tok, target_tok)
        } else {
            let dist_j = draft_dists
                .get(j)
                .cloned()
                .unwrap_or(DraftTokenDist::SparseTopM {
                    entries: Vec::new(),
                    tail_mass: 1.0,
                });
            verify_single_stochastic_step(&p_j, d_j, &dist_j, rng)
        };

        if accepted {
            accepted_len += 1;
            committed_delta.push(d_j);
            sim_state.push(d_j);
            if sim_state.check_stop_after_push(cfg, d_j) {
                return ChunkVerificationOutcome {
                    accepted_len,
                    bonus_token: None,
                    committed_delta,
                    rolled_back: accepted_len < k,
                    eog_hit: true,
                    next_top_candidates: Vec::new(),
                };
            }
        } else {
            committed_delta.push(emitted);
            sim_state.push(emitted);
            let eog_hit = sim_state.check_stop_after_push(cfg, emitted);
            return ChunkVerificationOutcome {
                accepted_len,
                bonus_token: Some(emitted),
                committed_delta,
                rolled_back: true,
                eog_hit,
                next_top_candidates: top_candidates_from_probs(&p_j, 4),
            };
        }
    }

    // All k draft tokens were accepted without hitting EOG -> sample bonus token from step_logits[k].
    let p_bonus = compute_target_probs(&step_logits[k], &sim_state, cfg);
    let bonus = if cfg.is_greedy() {
        greedy_argmax(&p_bonus)
    } else {
        sample_categorical_f32(&p_bonus, rng)
    };
    committed_delta.push(bonus);
    sim_state.push(bonus);
    let eog_hit = sim_state.check_stop_after_push(cfg, bonus);

    ChunkVerificationOutcome {
        accepted_len: k,
        bonus_token: Some(bonus),
        committed_delta,
        rolled_back: false,
        eog_hit,
        next_top_candidates: top_candidates_from_probs(&p_bonus, 4),
    }
}
