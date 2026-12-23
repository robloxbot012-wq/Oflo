use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Cryptographic SHA-256 commitment over an exact token prefix, used to key Saguaro `PreSpecCache`
/// entries so stale or diverged speculative branches can never collide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PrefixCommitmentHash(pub [u8; 32]);

impl PrefixCommitmentHash {
    pub fn compute(tokens: &[u32]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update((tokens.len() as u64).to_le_bytes());
        for &tok in tokens {
            hasher.update(tok.to_le_bytes());
        }
        let digest = hasher.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        Self(out)
    }

    pub fn compute_with_next(tokens: &[u32], next_token: u32) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(((tokens.len() + 1) as u64).to_le_bytes());
        for &tok in tokens {
            hasher.update(tok.to_le_bytes());
        }
        hasher.update(next_token.to_le_bytes());
        let digest = hasher.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        Self(out)
    }

    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }
}

/// Lossless sampling configuration shared between `NetcodeCoordinator` and `oflo-verifyd`.
/// Never silently clamps `top_k == 0` (0 strictly means full unbounded vocabulary).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SamplerConfig {
    #[serde(default)]
    pub temperature: f32,
    /// `0` means unbounded full vocabulary (never silently clamped).
    #[serde(default)]
    pub top_k: usize,
    #[serde(default = "default_one")]
    pub top_p: f32,
    #[serde(default)]
    pub min_p: f32,
    #[serde(default = "default_one")]
    pub repeat_penalty: f32,
    #[serde(default = "default_repeat_last_n")]
    pub repeat_last_n: usize,
    #[serde(default)]
    pub frequency_penalty: f32,
    #[serde(default)]
    pub presence_penalty: f32,
    #[serde(default)]
    pub eog_tokens: Vec<u32>,
    #[serde(default)]
    pub stop_sequences: Vec<Vec<u32>>,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_one() -> f32 {
    1.0
}

fn default_repeat_last_n() -> usize {
    64
}

fn default_seed() -> u64 {
    0x517c_c1b7_2722_0a95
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
            seed: default_seed(),
        }
    }
}

impl SamplerConfig {
    pub fn greedy() -> Self {
        Self::default()
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
}

/// Per-position token history for exact repeat / frequency / presence penalty calculation and
/// ordered EOG/stop-sequence detection during multi-token speculative chunk verification.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ActiveSamplerState {
    history: Vec<u32>,
}

impl ActiveSamplerState {
    pub fn from_tokens(tokens: &[u32]) -> Self {
        Self {
            history: tokens.to_vec(),
        }
    }

    pub fn push(&mut self, token: u32) {
        self.history.push(token);
    }

    pub fn extend_from_slice(&mut self, tokens: &[u32]) {
        self.history.extend_from_slice(tokens);
    }

    pub fn len(&self) -> usize {
        self.history.len()
    }

    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    pub fn tokens(&self) -> &[u32] {
        &self.history
    }

    /// Applies exact llama.cpp-compatible repeat, frequency, and presence penalties in-place
    /// using the rolling window of the most recent `cfg.repeat_last_n` tokens.
    pub fn apply_penalties(&self, logits: &mut [f32], cfg: &SamplerConfig) {
        let has_repeat = (cfg.repeat_penalty - 1.0).abs() > 1e-6;
        let has_freq = cfg.frequency_penalty.abs() > 1e-6;
        let has_pres = cfg.presence_penalty.abs() > 1e-6;
        if (!has_repeat && !has_freq && !has_pres) || cfg.repeat_last_n == 0 || self.history.is_empty()
        {
            return;
        }

        let start = self.history.len().saturating_sub(cfg.repeat_last_n);
        let window = &self.history[start..];

        // Count occurrences only for tokens within the vocabulary range.
        let mut counts: rustc_hash::FxHashMap<u32, u32> = rustc_hash::FxHashMap::default();
        for &tok in window {
            if (tok as usize) < logits.len() {
                *counts.entry(tok).or_insert(0) += 1;
            }
        }

        for (tok, count) in counts {
            let l = &mut logits[tok as usize];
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

    /// Returns true if `new_token` is an EOG token or completes any configured stop sequence
    /// (assuming `new_token` has ALREADY been pushed onto `self.history`).
    pub fn check_stop_after_push(&self, cfg: &SamplerConfig, new_token: u32) -> bool {
        if cfg.eog_tokens.contains(&new_token) {
            return true;
        }
        for seq in &cfg.stop_sequences {
            if !seq.is_empty() && self.history.ends_with(seq.as_slice()) {
                return true;
            }
        }
        false
    }
}

/// Probability distribution reported by a Draft Helper for a single speculative position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum DraftTokenDist {
    /// Complete probability vector over the entire vocabulary (`sum == 1.0`).
    #[serde(rename_all = "camelCase")]
    Full { probs: Vec<f32> },
    /// Sparse top-M probability map. `tail_mass` is `1.0 - sum(entries)` from the drafter's true
    /// sampling distribution. If `tail_mass > 1e-5`, the top-M tail guard rejects unverified tail
    /// drafts to preserve strict zero-TVD exactness.
    #[serde(rename_all = "camelCase")]
    SparseTopM {
        entries: Vec<(u32, f32)>,
        #[serde(default)]
        tail_mass: f32,
    },
    /// Deterministic greedy (1-hot) proposal with exact support `{ token: 1.0 }`.
    #[serde(rename_all = "camelCase")]
    GreedyOneHot { token: u32 },
}

impl DraftTokenDist {
    pub fn prob_of(&self, token_id: u32) -> f32 {
        match self {
            DraftTokenDist::Full { probs } => {
                probs.get(token_id as usize).copied().unwrap_or(0.0)
            }
            DraftTokenDist::SparseTopM { entries, .. } => entries
                .iter()
                .find(|(id, _)| *id == token_id)
                .map(|(_, p)| *p)
                .unwrap_or(0.0),
            DraftTokenDist::GreedyOneHot { token } => {
                if *token == token_id {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    /// True when the drafter sampled from a larger support than the probabilities transmitted over
    /// the wire (`tail_mass > 1e-5` OR `entries` do not sum to 1.0), which would bias residual
    /// sampling if left unguarded.
    pub fn has_unrepresented_tail(&self) -> bool {
        match self {
            DraftTokenDist::Full { .. } | DraftTokenDist::GreedyOneHot { .. } => false,
            DraftTokenDist::SparseTopM { entries, tail_mass } => {
                let sum: f64 = entries.iter().map(|(_, p)| *p as f64).sum();
                !tail_mass.is_finite()
                    || *tail_mass > 1e-5
                    || !sum.is_finite()
                    || (1.0 - sum).abs() > 1e-3
            }
        }
    }

    /// Validates that the distribution sums cleanly and has no NaN/negative entries.
    pub fn is_well_formed(&self) -> bool {
        match self {
            DraftTokenDist::Full { probs } => {
                if probs.is_empty() || !probs.iter().all(|p| p.is_finite() && *p >= 0.0) {
                    return false;
                }
                let sum: f64 = probs.iter().map(|&p| p as f64).sum();
                sum.is_finite() && (sum - 1.0).abs() <= 1e-2
            }
            DraftTokenDist::SparseTopM { entries, tail_mass } => {
                tail_mass.is_finite()
                    && *tail_mass >= 0.0
                    && entries.iter().all(|(_, p)| p.is_finite() && *p >= 0.0)
            }
            DraftTokenDist::GreedyOneHot { .. } => true,
        }
    }
}

/// A speculative draft chain returned by an Elastic Helper (or `LocalNgramDraftBackend`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DraftChain {
    pub helper_id: String,
    pub prefix_hash: PrefixCommitmentHash,
    pub tokens: Vec<u32>,
    pub dists: Vec<DraftTokenDist>,
    /// Optional runner-up tokens at each draft position for Saguaro reject-branch pre-speculation.
    #[serde(default)]
    pub alt_tokens: Vec<Vec<u32>>,
    /// Predicted top continuation tokens after the end of `tokens` for accept-branch pre-speculation.
    #[serde(default)]
    pub predicted_bonus_candidates: Vec<u32>,
    #[serde(default)]
    pub draft_latency_ms: f64,
}

/// Outcome of a single 1-pass batched verification step on the Backbone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyVerdict {
    pub accepted_len: usize,
    pub bonus_token: Option<u32>,
    /// Exact ordered tokens committed in this step (already truncated at first EOG/stop).
    pub committed_delta: Vec<u32>,
    pub new_kv_len: usize,
    pub rolled_back: bool,
    pub eog_hit: bool,
    #[serde(default)]
    pub verify_latency_ms: f64,
    #[serde(default)]
    pub next_top_candidates: Vec<u32>,
}
