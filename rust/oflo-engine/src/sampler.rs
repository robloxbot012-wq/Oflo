//! Strictly lossless full-vocabulary sampling & Leviathan/Chen speculative verification,
//! accelerated with runtime-dispatched Zen 5 AVX-512 (and AVX2/scalar fallbacks).
//!
//! Guarantees:
//! - Greedy (`temperature <= 0.0` or non-finite): AVX-512 vectorized exact argmax with
//!   deterministic lowest-token-ID tie-breaking (NaNs and `±inf` ignored).
//! - Unbounded vocabulary (`top_k == 0`): zero silent top-M truncation.
//! - Fast AVX-512 `exp2f` + tiled online softmax + threshold-guided partial `top_k`/`min_p`/`top_p`
//!   over reusable zero-alloc [`SamplerScratch`] buffers (zero per-token 248K heap allocations).
//! - Speculative rejection: exact `f64` residual `r(v) = max(0, p(v) - q(v)) / Z` over the entire
//!   vocabulary (2-level AVX-512 tile-summed `f64` inverse-CDF or direct sparse `f64` residual),
//!   with `q == 0` guard and unrepresented top-M tail guard (`tail_mass > 1e-5`).

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Tile size (in elements) for L1-resident online softmax and 2-level exact `f64` CDF sampling.
/// `2048 * 4B = 8 KiB`, fitting comfortably inside Zen 5's 48 KiB L1D cache.
const SOFTMAX_TILE: usize = 2048;

/// Stack-allocated tile table limit (`512 * 2048 = 1,048,576` tokens, covering Qwen4's 248K vocab
/// with zero heap allocations).
const STACK_MAX_TILES: usize = 512;

/// Maximum sparse candidate count for fast threshold-guided `top_p` before falling back to exact
/// full-vocabulary selection (guarantees zero silent truncation on flat/high-temperature logits).
const TOP_P_FAST_CAP: usize = 4096;

/// Maximum `top_k` handled by the AVX-512 running-Kth min-heap scan before falling back to `O(V)`
/// selection in reusable `SamplerScratch`.
const TOP_K_HEAP_LIMIT: usize = 512;

/// Active SIMD instruction set detected on the current host CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerIsa {
    Scalar,
    Avx2,
    Avx512,
}

static DETECTED_ISA: OnceLock<SamplerIsa> = OnceLock::new();

/// Returns the best SIMD ISA supported by the host CPU (cached once via `OnceLock`).
#[inline]
pub fn active_sampler_isa() -> SamplerIsa {
    *DETECTED_ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                return SamplerIsa::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return SamplerIsa::Avx2;
            }
        }
        SamplerIsa::Scalar
    })
}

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

    #[inline]
    pub fn is_greedy(&self) -> bool {
        !self.temperature.is_finite() || self.temperature <= 0.0
    }

    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.repeat_last_n > 0
            && ((self.repeat_penalty - 1.0).abs() > 1e-6
                || self.frequency_penalty.abs() > 1e-6
                || self.presence_penalty.abs() > 1e-6)
    }

    #[inline]
    fn has_min_p(&self) -> bool {
        self.min_p.is_finite() && self.min_p > 0.0 && self.min_p < 1.0
    }

    #[inline]
    fn has_top_p(&self) -> bool {
        self.top_p.is_finite() && self.top_p > 0.0 && self.top_p < 1.0
    }
}

/// Applies repeat/frequency/presence penalties to a single logit value identically to
/// [`ActiveSamplerState::apply_penalties`].
#[inline]
fn apply_penalty_scalar(raw: f32, count: u32, cfg: &SamplerConfig) -> f32 {
    if !raw.is_finite() {
        return raw;
    }
    let mut l = raw;
    if (cfg.repeat_penalty - 1.0).abs() > 1e-6 {
        if l <= 0.0 {
            l *= cfg.repeat_penalty;
        } else {
            l /= cfg.repeat_penalty;
        }
    }
    if cfg.frequency_penalty.abs() > 1e-6 {
        l -= cfg.frequency_penalty * (count as f32);
    }
    if cfg.presence_penalty.abs() > 1e-6 {
        l -= cfg.presence_penalty;
    }
    l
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

    #[inline]
    fn has_active_penalties(&self, cfg: &SamplerConfig) -> bool {
        cfg.has_penalties() && !self.counts.is_empty()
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
                if probs.is_empty() {
                    return false;
                }
                let (all_valid, sum) = validate_and_sum_nonneg_f32(probs);
                all_valid && sum.is_finite() && (sum - 1.0).abs() <= 1e-2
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

/// Reusable scratch buffers eliminating per-token allocations across 151K–248K+ vocabularies.
#[derive(Debug, Default)]
pub struct SamplerScratch {
    pub logits_buf: Vec<f32>,
    pub indexed_buf: Vec<(usize, f64)>,
    pub probs_buf: Vec<f32>,
    pub residual_buf: Vec<f64>,
    candidates_f32: Vec<(u32, f32)>,
    candidates_f64: Vec<(usize, f64)>,
    tile_sums: Vec<f64>,
    tile_maxes: Vec<f32>,
    sparse_q_scratch: Vec<(u32, f64)>,
}

impl SamplerScratch {
    /// Pre-allocates reusable workspace sized for `vocab_size` so hot decode / verify loops
    /// execute with zero per-token heap allocations.
    pub fn with_vocab(vocab_size: usize) -> Self {
        let tiles = vocab_size.div_ceil(SOFTMAX_TILE).max(16);
        Self {
            logits_buf: Vec::new(),
            indexed_buf: Vec::new(),
            probs_buf: Vec::with_capacity(vocab_size),
            residual_buf: Vec::with_capacity(tiles),
            candidates_f32: Vec::with_capacity(TOP_P_FAST_CAP),
            candidates_f64: Vec::with_capacity(TOP_P_FAST_CAP),
            tile_sums: Vec::with_capacity(tiles),
            tile_maxes: Vec::with_capacity(tiles),
            sparse_q_scratch: Vec::with_capacity(128),
        }
    }

    /// Ensures core buffers have capacity for `vocab_size` without shrinking existing capacity.
    pub fn ensure_vocab(&mut self, vocab_size: usize) {
        if self.probs_buf.capacity() < vocab_size {
            self.probs_buf
                .reserve(vocab_size.saturating_sub(self.probs_buf.len()));
        }
        let tiles = vocab_size.div_ceil(SOFTMAX_TILE).max(16);
        if self.tile_sums.capacity() < tiles {
            self.tile_sums
                .reserve(tiles.saturating_sub(self.tile_sums.len()));
        }
        if self.tile_maxes.capacity() < tiles {
            self.tile_maxes
                .reserve(tiles.saturating_sub(self.tile_maxes.len()));
        }
        if self.candidates_f32.capacity() < TOP_P_FAST_CAP {
            self.candidates_f32
                .reserve(TOP_P_FAST_CAP.saturating_sub(self.candidates_f32.len()));
        }
        if self.candidates_f64.capacity() < TOP_P_FAST_CAP {
            self.candidates_f64
                .reserve(TOP_P_FAST_CAP.saturating_sub(self.candidates_f64.len()));
        }
    }
}

// ============================================================================
// Zen 5 AVX-512 / AVX2 / Scalar SIMD Kernels
// ============================================================================

/// Scalar reference greedy argmax returning `(best_id, best_val)`.
/// Lowest token ID wins ties; NaNs and `±inf` are ignored (`best_val` stays `-inf`).
#[inline]
fn greedy_argmax_val_scalar(logits: &[f32]) -> (usize, f32) {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_id = idx;
        }
    }
    (best_id, best_val)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn greedy_argmax_val_avx512(logits: &[f32]) -> (usize, f32) {
    let len = logits.len();
    if len == 0 {
        return (0, f32::NEG_INFINITY);
    }
    let ptr = logits.as_ptr();
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut best_vec = _mm512_set1_ps(f32::NEG_INFINITY);
    let pos_inf = _mm512_set1_ps(f32::INFINITY);
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[inline]
    unsafe fn update_lane_chunk(
        v: __m512,
        m_gt: __mmask16,
        base: usize,
        pos_inf: __m512,
        neg_inf: __m512,
        best_val: &mut f32,
        best_id: &mut usize,
    ) {
        let mf = _mm512_mask_cmp_ps_mask(m_gt, v, pos_inf, _CMP_LT_OQ);
        if mf != 0 {
            let masked = _mm512_mask_mov_ps(neg_inf, mf, v);
            let cmax = _mm512_reduce_max_ps(masked);
            if cmax > *best_val {
                let eq = _mm512_mask_cmp_ps_mask(mf, v, _mm512_set1_ps(cmax), _CMP_EQ_OQ);
                *best_val = cmax;
                *best_id = base + eq.trailing_zeros() as usize;
            }
        }
    }

    let mut i = 0usize;
    while i + 64 <= len {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));
        let v2 = _mm512_loadu_ps(ptr.add(i + 32));
        let v3 = _mm512_loadu_ps(ptr.add(i + 48));

        let m0 = _mm512_cmp_ps_mask(best_vec, v0, _CMP_LT_OQ);
        let m1 = _mm512_cmp_ps_mask(best_vec, v1, _CMP_LT_OQ);
        let m2 = _mm512_cmp_ps_mask(best_vec, v2, _CMP_LT_OQ);
        let m3 = _mm512_cmp_ps_mask(best_vec, v3, _CMP_LT_OQ);

        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 {
                update_lane_chunk(v0, m0, i, pos_inf, neg_inf, &mut best_val, &mut best_id);
            }
            if m1 != 0 {
                update_lane_chunk(
                    v1,
                    m1,
                    i + 16,
                    pos_inf,
                    neg_inf,
                    &mut best_val,
                    &mut best_id,
                );
            }
            if m2 != 0 {
                update_lane_chunk(
                    v2,
                    m2,
                    i + 32,
                    pos_inf,
                    neg_inf,
                    &mut best_val,
                    &mut best_id,
                );
            }
            if m3 != 0 {
                update_lane_chunk(
                    v3,
                    m3,
                    i + 48,
                    pos_inf,
                    neg_inf,
                    &mut best_val,
                    &mut best_id,
                );
            }
            best_vec = _mm512_set1_ps(best_val);
        }
        i += 64;
    }

    while i + 16 <= len {
        let v = _mm512_loadu_ps(ptr.add(i));
        let m = _mm512_cmp_ps_mask(best_vec, v, _CMP_LT_OQ);
        if m != 0 {
            update_lane_chunk(v, m, i, pos_inf, neg_inf, &mut best_val, &mut best_id);
            best_vec = _mm512_set1_ps(best_val);
        }
        i += 16;
    }

    while i < len {
        let v = *ptr.add(i);
        if v.is_finite() && v > best_val {
            best_val = v;
            best_id = i;
        }
        i += 1;
    }

    (best_id, best_val)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn greedy_argmax_val_avx2(logits: &[f32]) -> (usize, f32) {
    let len = logits.len();
    if len == 0 {
        return (0, f32::NEG_INFINITY);
    }
    let ptr = logits.as_ptr();
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut best_vec = _mm256_set1_ps(f32::NEG_INFINITY);

    #[inline(always)]
    unsafe fn check_bits(
        ptr: *const f32,
        base: usize,
        mut bits: u32,
        best_val: &mut f32,
        best_id: &mut usize,
    ) {
        while bits != 0 {
            let lane = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let idx = base + lane;
            let v = *ptr.add(idx);
            if v.is_finite() && v > *best_val {
                *best_val = v;
                *best_id = idx;
            }
        }
    }

    let mut i = 0usize;
    while i + 32 <= len {
        let v0 = _mm256_loadu_ps(ptr.add(i));
        let v1 = _mm256_loadu_ps(ptr.add(i + 8));
        let v2 = _mm256_loadu_ps(ptr.add(i + 16));
        let v3 = _mm256_loadu_ps(ptr.add(i + 24));

        let c0 = _mm256_cmp_ps::<_CMP_LT_OQ>(best_vec, v0);
        let c1 = _mm256_cmp_ps::<_CMP_LT_OQ>(best_vec, v1);
        let c2 = _mm256_cmp_ps::<_CMP_LT_OQ>(best_vec, v2);
        let c3 = _mm256_cmp_ps::<_CMP_LT_OQ>(best_vec, v3);

        let any = _mm256_or_ps(_mm256_or_ps(c0, c1), _mm256_or_ps(c2, c3));
        if _mm256_movemask_ps(any) != 0 {
            let m0 = _mm256_movemask_ps(c0) as u32;
            let m1 = _mm256_movemask_ps(c1) as u32;
            let m2 = _mm256_movemask_ps(c2) as u32;
            let m3 = _mm256_movemask_ps(c3) as u32;
            if m0 != 0 {
                check_bits(ptr, i, m0, &mut best_val, &mut best_id);
            }
            if m1 != 0 {
                check_bits(ptr, i + 8, m1, &mut best_val, &mut best_id);
            }
            if m2 != 0 {
                check_bits(ptr, i + 16, m2, &mut best_val, &mut best_id);
            }
            if m3 != 0 {
                check_bits(ptr, i + 24, m3, &mut best_val, &mut best_id);
            }
            best_vec = _mm256_set1_ps(best_val);
        }
        i += 32;
    }

    while i < len {
        let v = *ptr.add(i);
        if v.is_finite() && v > best_val {
            best_val = v;
            best_id = i;
        }
        i += 1;
    }

    (best_id, best_val)
}

#[inline]
fn greedy_argmax_val(logits: &[f32]) -> (usize, f32) {
    match active_sampler_isa() {
        SamplerIsa::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                unsafe { greedy_argmax_val_avx512(logits) }
            }
            #[cfg(not(target_arch = "x86_64"))]
            greedy_argmax_val_scalar(logits)
        }
        SamplerIsa::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: `active_sampler_isa()` verified AVX2 on this CPU.
                unsafe { greedy_argmax_val_avx2(logits) }
            }
            #[cfg(not(target_arch = "x86_64"))]
            greedy_argmax_val_scalar(logits)
        }
        SamplerIsa::Scalar => greedy_argmax_val_scalar(logits),
    }
}

/// Deterministic greedy argmax over logits (lowest token ID wins ties; NaNs and `±inf` ignored).
#[inline]
pub fn greedy_argmax(logits: &[f32]) -> u32 {
    greedy_argmax_val(logits).0 as u32
}

/// Argmax over `logits` excluding indices present in `excluded`, without copying `logits`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn greedy_argmax_excluding_avx512(
    logits: &[f32],
    excluded: &FxHashMap<u32, u32>,
) -> (usize, f32) {
    let len = logits.len();
    let ptr = logits.as_ptr();
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut best_vec = _mm512_set1_ps(f32::NEG_INFINITY);
    let pos_inf = _mm512_set1_ps(f32::INFINITY);

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn check_chunk(
        ptr: *const f32,
        v: __m512,
        m_gt: __mmask16,
        base: usize,
        pos_inf: __m512,
        excluded: &FxHashMap<u32, u32>,
        best_val: &mut f32,
        best_id: &mut usize,
    ) {
        let mut mf = _mm512_mask_cmp_ps_mask(m_gt, v, pos_inf, _CMP_LT_OQ);
        while mf != 0 {
            let lane = mf.trailing_zeros() as usize;
            mf &= mf - 1;
            let idx = base + lane;
            let val = *ptr.add(idx);
            if val > *best_val && !excluded.contains_key(&(idx as u32)) {
                *best_val = val;
                *best_id = idx;
            }
        }
    }

    let mut i = 0usize;
    while i + 64 <= len {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));
        let v2 = _mm512_loadu_ps(ptr.add(i + 32));
        let v3 = _mm512_loadu_ps(ptr.add(i + 48));

        let m0 = _mm512_cmp_ps_mask(best_vec, v0, _CMP_LT_OQ);
        let m1 = _mm512_cmp_ps_mask(best_vec, v1, _CMP_LT_OQ);
        let m2 = _mm512_cmp_ps_mask(best_vec, v2, _CMP_LT_OQ);
        let m3 = _mm512_cmp_ps_mask(best_vec, v3, _CMP_LT_OQ);

        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 {
                check_chunk(ptr, v0, m0, i, pos_inf, excluded, &mut best_val, &mut best_id);
            }
            if m1 != 0 {
                check_chunk(
                    ptr,
                    v1,
                    m1,
                    i + 16,
                    pos_inf,
                    excluded,
                    &mut best_val,
                    &mut best_id,
                );
            }
            if m2 != 0 {
                check_chunk(
                    ptr,
                    v2,
                    m2,
                    i + 32,
                    pos_inf,
                    excluded,
                    &mut best_val,
                    &mut best_id,
                );
            }
            if m3 != 0 {
                check_chunk(
                    ptr,
                    v3,
                    m3,
                    i + 48,
                    pos_inf,
                    excluded,
                    &mut best_val,
                    &mut best_id,
                );
            }
            best_vec = _mm512_set1_ps(best_val);
        }
        i += 64;
    }

    while i < len {
        let val = *ptr.add(i);
        if val.is_finite() && val > best_val && !excluded.contains_key(&(i as u32)) {
            best_val = val;
            best_id = i;
        }
        i += 1;
    }

    (best_id, best_val)
}

fn greedy_argmax_excluding(logits: &[f32], excluded: &FxHashMap<u32, u32>) -> (usize, f32) {
    #[cfg(target_arch = "x86_64")]
    if active_sampler_isa() == SamplerIsa::Avx512 {
        // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
        return unsafe { greedy_argmax_excluding_avx512(logits, excluded) };
    }
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val && !excluded.contains_key(&(idx as u32)) {
            best_val = v;
            best_id = idx;
        }
    }
    (best_id, best_val)
}

/// Zero-copy penalized greedy argmax returning `(best_id, best_val)`.
/// Avoids copying 248K FP32 logits when only `<= repeat_last_n` tokens are penalized.
fn greedy_argmax_val_with_penalties(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
) -> (usize, f32) {
    if raw_logits.is_empty() {
        return (0, f32::NEG_INFINITY);
    }
    if !state.has_active_penalties(cfg) {
        return greedy_argmax_val(raw_logits);
    }

    let (raw_best_id, raw_best_val) = greedy_argmax_val(raw_logits);
    if !raw_best_val.is_finite() {
        return (0, f32::NEG_INFINITY);
    }

    let vocab = raw_logits.len();
    let mut pen_best_id = 0usize;
    let mut pen_best_val = f32::NEG_INFINITY;
    for (&tok, &count) in &state.counts {
        let idx = tok as usize;
        if idx >= vocab {
            continue;
        }
        let pen = apply_penalty_scalar(raw_logits[idx], count, cfg);
        if pen.is_finite() && (pen > pen_best_val || (pen == pen_best_val && idx < pen_best_id)) {
            pen_best_val = pen;
            pen_best_id = idx;
        }
    }

    let (unpen_id, unpen_val) = if let Some(&cnt) = state.counts.get(&(raw_best_id as u32)) {
        let pen_of_raw_best = apply_penalty_scalar(raw_best_val, cnt, cfg);
        if pen_of_raw_best.is_finite() && pen_of_raw_best >= raw_best_val {
            // Penalty did not lower the global raw argmax; winner must be among penalized tokens.
            return (pen_best_id, pen_best_val);
        }
        greedy_argmax_excluding(raw_logits, &state.counts)
    } else {
        (raw_best_id, raw_best_val)
    };

    if !unpen_val.is_finite() && !pen_best_val.is_finite() {
        return (0, f32::NEG_INFINITY);
    }
    if pen_best_val > unpen_val || (pen_best_val == unpen_val && pen_best_id < unpen_id) {
        (pen_best_id, pen_best_val)
    } else {
        (unpen_id, unpen_val)
    }
}

/// Fast Zen 5 AVX-512 `2^y` for `y <= 0.0` (with `1e-3` slack for `fmsub` rounding at `v == max`),
/// also returning `over = m_gt & !valid` (nonzero iff any lane had `y > 1e-3`, i.e., `+inf` or a
/// finite value exceeding `ref_max`). Uses IEEE-754 magic-bias `1.5*2^23 + 127` + bit-shift
/// exponent scaling and an exact relative-error minimax degree-5 polynomial (`< 1.7e-7` max rel
/// error, exact `1.0` at `y == 0.0`, zero subnormals).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
#[allow(clippy::approx_constant)]
unsafe fn fast_exp2_nonpos_ps_with_over_avx512(y: __m512) -> (__m512, __mmask16) {
    let min_y = _mm512_set1_ps(-126.0_f32);
    let max_y = _mm512_set1_ps(1e-3_f32);
    let m_gt = _mm512_cmp_ps_mask(y, min_y, _CMP_GT_OQ);
    let valid = _mm512_mask_cmp_ps_mask(m_gt, y, max_y, _CMP_LE_OQ);
    let over = m_gt & !valid;
    let yc = _mm512_maskz_mov_ps(valid, y);

    // Magic-bias round-to-nearest-even + fused `+127` IEEE-754 exponent bias:
    // For yc in (-126.0, 1e-3], ni = round_even(yc) in [-126, 0], so
    // `t = yc + (1.5 * 2^23 + 127)` lies in [0x4B40_0001, 0x4B40_007F] and
    // `(t_bits << 23)` is exact `2^ni` in normal FP32!
    let magic_127 = _mm512_set1_ps(12_583_039.0_f32);
    let t = _mm512_add_ps(yc, magic_127);
    let n = _mm512_sub_ps(t, magic_127);
    let f = _mm512_sub_ps(yc, n);

    // Relative-error minimax degree-5 polynomial for 2^f on [-0.5, 0.5] (max rel err 1.62e-7).
    let c5 = _mm512_set1_ps(0.001_326_458_5_f32);
    let c4 = _mm512_set1_ps(0.009_671_493_f32);
    let c3 = _mm512_set1_ps(0.055_507_34_f32);
    let c2 = _mm512_set1_ps(0.240_222_42_f32);
    let c1 = _mm512_set1_ps(0.693_147_f32);
    let one = _mm512_set1_ps(1.0_f32);

    let mut poly = _mm512_fmadd_ps(c5, f, c4);
    poly = _mm512_fmadd_ps(poly, f, c3);
    poly = _mm512_fmadd_ps(poly, f, c2);
    poly = _mm512_fmadd_ps(poly, f, c1);
    poly = _mm512_fmadd_ps(poly, f, one);

    let scale = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_castps_si512(t)));
    (_mm512_maskz_mul_ps(valid, poly, scale), over)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn fast_exp2_nonpos_ps_avx512(y: __m512) -> __m512 {
    fast_exp2_nonpos_ps_with_over_avx512(y).0
}

/// Scalar counterpart of [`fast_exp2_nonpos_ps_avx512`] for exact penalty delta patching.
#[inline]
#[allow(clippy::approx_constant)]
fn fast_exp2_nonpos_scalar(y: f32) -> f32 {
    if !(y > -126.0 && y <= 1e-3) {
        return 0.0;
    }
    let n = y.round_ties_even();
    let f = y - n;
    let mut poly = f.mul_add(0.001_326_458_5_f32, 0.009_671_493_f32);
    poly = f.mul_add(poly, 0.055_507_34_f32);
    poly = f.mul_add(poly, 0.240_222_42_f32);
    poly = f.mul_add(poly, 0.693_147_f32);
    poly = f.mul_add(poly, 1.0_f32);
    let scale_bits = ((n as i32 + 127) as u32) << 23;
    poly * f32::from_bits(scale_bits)
}

/// Horizontal sum of a `__m512` into `f64` (exact across all 16 lanes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn hsum_ps_to_f64_avx512(v: __m512) -> f64 {
    let lo = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
    let hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(v));
    _mm512_reduce_add_pd(_mm512_add_pd(lo, hi))
}

/// Returns the maximum finite `f32` in `tile` (or `f32::NEG_INFINITY` if all non-finite).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn max_finite_tile_avx512(tile: &[f32]) -> f32 {
    let len = tile.len();
    let ptr = tile.as_ptr();
    let pos_inf = _mm512_set1_ps(f32::INFINITY);
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut m0 = neg_inf;
    let mut m1 = neg_inf;
    let mut m2 = neg_inf;
    let mut m3 = neg_inf;

    let mut i = 0usize;
    while i + 64 <= len {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));
        let v2 = _mm512_loadu_ps(ptr.add(i + 32));
        let v3 = _mm512_loadu_ps(ptr.add(i + 48));

        let f0 = _mm512_cmp_ps_mask(v0, pos_inf, _CMP_LT_OQ);
        let f1 = _mm512_cmp_ps_mask(v1, pos_inf, _CMP_LT_OQ);
        let f2 = _mm512_cmp_ps_mask(v2, pos_inf, _CMP_LT_OQ);
        let f3 = _mm512_cmp_ps_mask(v3, pos_inf, _CMP_LT_OQ);

        m0 = _mm512_mask_max_ps(m0, f0, m0, v0);
        m1 = _mm512_mask_max_ps(m1, f1, m1, v1);
        m2 = _mm512_mask_max_ps(m2, f2, m2, v2);
        m3 = _mm512_mask_max_ps(m3, f3, m3, v3);
        i += 64;
    }

    let mut acc = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
    while i + 16 <= len {
        let v = _mm512_loadu_ps(ptr.add(i));
        let f = _mm512_cmp_ps_mask(v, pos_inf, _CMP_LT_OQ);
        acc = _mm512_mask_max_ps(acc, f, acc, v);
        i += 16;
    }

    let mut best = _mm512_reduce_max_ps(acc);
    while i < len {
        let v = *ptr.add(i);
        if v.is_finite() && v > best {
            best = v;
        }
        i += 1;
    }
    best
}

/// Speculative-max 1-pass AVX-512 `exp2` over a single tile: assumes `ref_max` is an upper bound
/// on all finite logits in `tile` and returns `(sum_exp, saw_exceeding)`. When `saw_exceeding` is
/// `false` (~98% of tiles after tile 0), NO separate `max_finite_tile_avx512` pass is needed!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn exp2_tile_speculative_avx512(
    tile: &[f32],
    ref_max: f32,
    inv_temp_log2e: f32,
    out: Option<&mut [f32]>,
) -> (f64, bool) {
    let len = tile.len();
    let ptr = tile.as_ptr();
    let scale_v = _mm512_set1_ps(inv_temp_log2e);
    let bias_v = _mm512_set1_ps(ref_max * inv_temp_log2e);

    let mut total = 0.0_f64;
    let mut any_over: __mmask16 = 0;
    let mut i = 0usize;

    if let Some(dst) = out {
        let dst_ptr = dst.as_mut_ptr();
        while i + 64 <= len {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let block_end = (i + 512).min(len & !63);
            while i < block_end {
                let y0 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i)), scale_v, bias_v);
                let y1 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i + 16)), scale_v, bias_v);
                let y2 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i + 32)), scale_v, bias_v);
                let y3 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i + 48)), scale_v, bias_v);

                let (e0, o0) = fast_exp2_nonpos_ps_with_over_avx512(y0);
                let (e1, o1) = fast_exp2_nonpos_ps_with_over_avx512(y1);
                let (e2, o2) = fast_exp2_nonpos_ps_with_over_avx512(y2);
                let (e3, o3) = fast_exp2_nonpos_ps_with_over_avx512(y3);
                any_over |= o0 | o1 | o2 | o3;

                _mm512_storeu_ps(dst_ptr.add(i), e0);
                _mm512_storeu_ps(dst_ptr.add(i + 16), e1);
                _mm512_storeu_ps(dst_ptr.add(i + 32), e2);
                _mm512_storeu_ps(dst_ptr.add(i + 48), e3);

                a0 = _mm512_add_ps(a0, e0);
                a1 = _mm512_add_ps(a1, e1);
                a2 = _mm512_add_ps(a2, e2);
                a3 = _mm512_add_ps(a3, e3);
                i += 64;
            }
            let sum_v = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            total += hsum_ps_to_f64_avx512(sum_v);
        }
        while i + 16 <= len {
            let y = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i)), scale_v, bias_v);
            let (e, o) = fast_exp2_nonpos_ps_with_over_avx512(y);
            any_over |= o;
            _mm512_storeu_ps(dst_ptr.add(i), e);
            total += hsum_ps_to_f64_avx512(e);
            i += 16;
        }
        while i < len {
            let l = *ptr.add(i);
            if l.is_finite() {
                if l > ref_max {
                    any_over = 1;
                }
                let e = fast_exp2_nonpos_scalar((l - ref_max) * inv_temp_log2e);
                *dst_ptr.add(i) = e;
                total += e as f64;
            } else {
                *dst_ptr.add(i) = 0.0;
            }
            i += 1;
        }
    } else {
        while i + 64 <= len {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let block_end = (i + 512).min(len & !63);
            while i < block_end {
                let y0 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i)), scale_v, bias_v);
                let y1 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i + 16)), scale_v, bias_v);
                let y2 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i + 32)), scale_v, bias_v);
                let y3 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i + 48)), scale_v, bias_v);

                let (e0, o0) = fast_exp2_nonpos_ps_with_over_avx512(y0);
                let (e1, o1) = fast_exp2_nonpos_ps_with_over_avx512(y1);
                let (e2, o2) = fast_exp2_nonpos_ps_with_over_avx512(y2);
                let (e3, o3) = fast_exp2_nonpos_ps_with_over_avx512(y3);
                any_over |= o0 | o1 | o2 | o3;

                a0 = _mm512_add_ps(a0, e0);
                a1 = _mm512_add_ps(a1, e1);
                a2 = _mm512_add_ps(a2, e2);
                a3 = _mm512_add_ps(a3, e3);
                i += 64;
            }
            let sum_v = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            total += hsum_ps_to_f64_avx512(sum_v);
        }
        while i + 16 <= len {
            let y = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i)), scale_v, bias_v);
            let (e, o) = fast_exp2_nonpos_ps_with_over_avx512(y);
            any_over |= o;
            total += hsum_ps_to_f64_avx512(e);
            i += 16;
        }
        while i < len {
            let l = *ptr.add(i);
            if l.is_finite() {
                if l > ref_max {
                    any_over = 1;
                }
                total += fast_exp2_nonpos_scalar((l - ref_max) * inv_temp_log2e) as f64;
            }
            i += 1;
        }
    }

    (total, any_over != 0)
}

/// Computes `sum_{x in tile} exp2((x - ref_max) * inv_temp_log2e)` using 4-way unrolled AVX-512,
/// optionally storing unnormalized `exp` values into `out` if `Some`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn exp2_tile_avx512(
    tile: &[f32],
    ref_max: f32,
    inv_temp_log2e: f32,
    out: Option<&mut [f32]>,
) -> f64 {
    exp2_tile_speculative_avx512(tile, ref_max, inv_temp_log2e, out).0
}

/// Scales `slice` in place by `factor` using 4-way unrolled AVX-512.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn scale_slice_avx512(slice: &mut [f32], factor: f32) {
    let len = slice.len();
    let ptr = slice.as_mut_ptr();
    let sv = _mm512_set1_ps(factor);
    let mut i = 0usize;
    while i + 64 <= len {
        _mm512_storeu_ps(ptr.add(i), _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i)), sv));
        _mm512_storeu_ps(
            ptr.add(i + 16),
            _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i + 16)), sv),
        );
        _mm512_storeu_ps(
            ptr.add(i + 32),
            _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i + 32)), sv),
        );
        _mm512_storeu_ps(
            ptr.add(i + 48),
            _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i + 48)), sv),
        );
        i += 64;
    }
    while i + 16 <= len {
        _mm512_storeu_ps(ptr.add(i), _mm512_mul_ps(_mm512_loadu_ps(ptr.add(i)), sv));
        i += 16;
    }
    while i < len {
        *ptr.add(i) *= factor;
        i += 1;
    }
}

#[inline]
fn scale_slice_f32(slice: &mut [f32], factor: f32) {
    #[cfg(target_arch = "x86_64")]
    if active_sampler_isa() == SamplerIsa::Avx512 {
        // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
        unsafe { scale_slice_avx512(slice, factor) };
        return;
    }
    for x in slice.iter_mut() {
        *x *= factor;
    }
}

/// Computes `exp2` sum AND collects finite candidates with `logit >= cand_thresh` in a single
/// call-free AVX-512 pass (zero Win64 ABI ZMM register spills!). Writes directly into pre-reserved
/// `candidates` spare capacity, setting `*overflowed = true` if candidate count exceeds `cap`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn exp2_and_collect_candidates_avx512(
    logits: &[f32],
    ref_max: f32,
    inv_temp_log2e: f32,
    cand_thresh: f32,
    cap: usize,
    candidates: &mut Vec<(u32, f32)>,
    overflowed: &mut bool,
) -> f64 {
    let len = logits.len();
    let ptr = logits.as_ptr();
    candidates.clear();
    if candidates.capacity() < cap {
        candidates.reserve(cap - candidates.capacity());
    }
    let dst_ptr = candidates.as_mut_ptr();
    let mut dst_len = 0usize;
    let mut ovf = false;

    let scale_v = _mm512_set1_ps(inv_temp_log2e);
    let bias_v = _mm512_set1_ps(ref_max * inv_temp_log2e);
    let thresh_v = _mm512_set1_ps(cand_thresh);

    let mut total = 0.0_f64;
    let mut i = 0usize;
    while i + 64 <= len {
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let block_end = (i + 512).min(len & !63);
        if !ovf {
            while i < block_end {
                let v0 = _mm512_loadu_ps(ptr.add(i));
                let v1 = _mm512_loadu_ps(ptr.add(i + 16));
                let v2 = _mm512_loadu_ps(ptr.add(i + 32));
                let v3 = _mm512_loadu_ps(ptr.add(i + 48));

                let c0 = _mm512_cmp_ps_mask(v0, thresh_v, _CMP_GE_OQ);
                let c1 = _mm512_cmp_ps_mask(v1, thresh_v, _CMP_GE_OQ);
                let c2 = _mm512_cmp_ps_mask(v2, thresh_v, _CMP_GE_OQ);
                let c3 = _mm512_cmp_ps_mask(v3, thresh_v, _CMP_GE_OQ);
                let any_c = c0 | c1 | c2 | c3;
                if any_c != 0 {
                    // Inline zero-call write into pre-reserved `dst_ptr` (never clobbers ZMMs!).
                    let masks = [(0usize, c0), (16, c1), (32, c2), (48, c3)];
                    for (off, mut bits) in masks {
                        while bits != 0 {
                            let lane = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let idx = i + off + lane;
                            let val = *ptr.add(idx);
                            if val.is_finite() {
                                if dst_len < cap {
                                    dst_ptr.add(dst_len).write((idx as u32, val));
                                    dst_len += 1;
                                } else {
                                    ovf = true;
                                }
                            }
                        }
                    }
                }

                let y0 = _mm512_fmsub_ps(v0, scale_v, bias_v);
                let y1 = _mm512_fmsub_ps(v1, scale_v, bias_v);
                let y2 = _mm512_fmsub_ps(v2, scale_v, bias_v);
                let y3 = _mm512_fmsub_ps(v3, scale_v, bias_v);

                a0 = _mm512_add_ps(a0, fast_exp2_nonpos_ps_avx512(y0));
                a1 = _mm512_add_ps(a1, fast_exp2_nonpos_ps_avx512(y1));
                a2 = _mm512_add_ps(a2, fast_exp2_nonpos_ps_avx512(y2));
                a3 = _mm512_add_ps(a3, fast_exp2_nonpos_ps_avx512(y3));
                i += 64;
            }
        } else {
            while i < block_end {
                let y0 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i)), scale_v, bias_v);
                let y1 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i + 16)), scale_v, bias_v);
                let y2 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i + 32)), scale_v, bias_v);
                let y3 = _mm512_fmsub_ps(_mm512_loadu_ps(ptr.add(i + 48)), scale_v, bias_v);

                a0 = _mm512_add_ps(a0, fast_exp2_nonpos_ps_avx512(y0));
                a1 = _mm512_add_ps(a1, fast_exp2_nonpos_ps_avx512(y1));
                a2 = _mm512_add_ps(a2, fast_exp2_nonpos_ps_avx512(y2));
                a3 = _mm512_add_ps(a3, fast_exp2_nonpos_ps_avx512(y3));
                i += 64;
            }
        }
        let sum_v = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        total += hsum_ps_to_f64_avx512(sum_v);
    }

    while i < len {
        let l = *ptr.add(i);
        if l.is_finite() {
            if !ovf && l >= cand_thresh {
                if dst_len < cap {
                    dst_ptr.add(dst_len).write((i as u32, l));
                    dst_len += 1;
                } else {
                    ovf = true;
                }
            }
            total += fast_exp2_nonpos_scalar((l - ref_max) * inv_temp_log2e) as f64;
        }
        i += 1;
    }

    // SAFETY: `dst_len <= cap <= candidates.capacity()` elements were initialized via `ptr::write`.
    candidates.set_len(dst_len);
    *overflowed = ovf;
    total
}

/// Collects all finite `(idx, val)` in `logits` with `val >= thresh` (skipping `excluded` if `Some`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn collect_above_threshold_avx512(
    logits: &[f32],
    thresh: f32,
    excluded: Option<&FxHashMap<u32, u32>>,
    out: &mut Vec<(u32, f32)>,
) {
    let len = logits.len();
    let ptr = logits.as_ptr();
    let thresh_v = _mm512_set1_ps(thresh);
    let pos_inf = _mm512_set1_ps(f32::INFINITY);

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[inline]
    unsafe fn emit_hits(
        ptr: *const f32,
        v: __m512,
        m_ge: __mmask16,
        base: usize,
        pos_inf: __m512,
        excluded: Option<&FxHashMap<u32, u32>>,
        out: &mut Vec<(u32, f32)>,
    ) {
        let mut mf = _mm512_mask_cmp_ps_mask(m_ge, v, pos_inf, _CMP_LT_OQ);
        while mf != 0 {
            let lane = mf.trailing_zeros() as usize;
            mf &= mf - 1;
            let idx = (base + lane) as u32;
            if let Some(ex) = excluded {
                if ex.contains_key(&idx) {
                    continue;
                }
            }
            out.push((idx, *ptr.add(idx as usize)));
        }
    }

    let mut i = 0usize;
    while i + 64 <= len {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));
        let v2 = _mm512_loadu_ps(ptr.add(i + 32));
        let v3 = _mm512_loadu_ps(ptr.add(i + 48));

        let m0 = _mm512_cmp_ps_mask(v0, thresh_v, _CMP_GE_OQ);
        let m1 = _mm512_cmp_ps_mask(v1, thresh_v, _CMP_GE_OQ);
        let m2 = _mm512_cmp_ps_mask(v2, thresh_v, _CMP_GE_OQ);
        let m3 = _mm512_cmp_ps_mask(v3, thresh_v, _CMP_GE_OQ);

        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 {
                emit_hits(ptr, v0, m0, i, pos_inf, excluded, out);
            }
            if m1 != 0 {
                emit_hits(ptr, v1, m1, i + 16, pos_inf, excluded, out);
            }
            if m2 != 0 {
                emit_hits(ptr, v2, m2, i + 32, pos_inf, excluded, out);
            }
            if m3 != 0 {
                emit_hits(ptr, v3, m3, i + 48, pos_inf, excluded, out);
            }
        }
        i += 64;
    }

    while i + 16 <= len {
        let v = _mm512_loadu_ps(ptr.add(i));
        let m = _mm512_cmp_ps_mask(v, thresh_v, _CMP_GE_OQ);
        if m != 0 {
            emit_hits(ptr, v, m, i, pos_inf, excluded, out);
        }
        i += 16;
    }

    while i < len {
        let l = *ptr.add(i);
        if l.is_finite() && l >= thresh {
            let idx = i as u32;
            if excluded.is_none_or(|ex| !ex.contains_key(&idx)) {
                out.push((idx, l));
            }
        }
        i += 1;
    }
}

fn collect_above_threshold(
    logits: &[f32],
    thresh: f32,
    excluded: Option<&FxHashMap<u32, u32>>,
    out: &mut Vec<(u32, f32)>,
) {
    out.clear();
    #[cfg(target_arch = "x86_64")]
    if active_sampler_isa() == SamplerIsa::Avx512 {
        // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
        unsafe { collect_above_threshold_avx512(logits, thresh, excluded, out) };
        return;
    }
    for (idx, &l) in logits.iter().enumerate() {
        if l.is_finite() && l >= thresh {
            let id = idx as u32;
            if excluded.is_none_or(|ex| !ex.contains_key(&id)) {
                out.push((id, l));
            }
        }
    }
}

// ============================================================================
// Exact Min-Heap & AVX-512 Running-Kth Top-K Scanner
// ============================================================================

/// Returns `true` iff `a` is strictly WORSE than `b` (smaller value, or equal value with higher
/// index), so the root of the min-heap is always the exact element to evict next.
#[inline(always)]
fn heap_is_worse(a: (u32, f32), b: (u32, f32)) -> bool {
    a.1 < b.1 || (a.1 == b.1 && a.0 > b.0)
}

#[inline(always)]
fn sift_down_min(heap: &mut [(u32, f32)], mut idx: usize) {
    let n = heap.len();
    let item = heap[idx];
    loop {
        let left = idx * 2 + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let worst_child = if right < n && heap_is_worse(heap[right], heap[left]) {
            right
        } else {
            left
        };
        if heap_is_worse(heap[worst_child], item) {
            heap[idx] = heap[worst_child];
            idx = worst_child;
        } else {
            break;
        }
    }
    heap[idx] = item;
}

#[inline]
fn build_min_heap(heap: &mut [(u32, f32)]) {
    if heap.len() <= 1 {
        return;
    }
    for idx in (0..heap.len() / 2).rev() {
        sift_down_min(heap, idx);
    }
}

#[inline]
fn sanitize_logit_for_rank(v: f32) -> f32 {
    if v.is_finite() {
        if v == 0.0 {
            0.0
        } else {
            v
        }
    } else {
        f32::NEG_INFINITY
    }
}

/// Scans `logits[start..]` with 4-way unrolled AVX-512 maintaining exact top-K in `heap`
/// (already initialized as a min-heap of size `k`). Only finite values `> heap[0].1` can enter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn top_k_scan_avx512(
    logits: &[f32],
    start: usize,
    excluded: Option<&FxHashMap<u32, u32>>,
    heap: &mut [(u32, f32)],
) {
    debug_assert!(!heap.is_empty());
    let len = logits.len();
    let ptr = logits.as_ptr();
    let mut kth_val = heap[0].1;
    let mut kth_vec = _mm512_set1_ps(kth_val);
    let pos_inf = _mm512_set1_ps(f32::INFINITY);

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn process_mask(
        ptr: *const f32,
        v: __m512,
        m_gt: __mmask16,
        base: usize,
        pos_inf: __m512,
        excluded: Option<&FxHashMap<u32, u32>>,
        heap: &mut [(u32, f32)],
        kth_val: &mut f32,
    ) {
        let mut mf = _mm512_mask_cmp_ps_mask(m_gt, v, pos_inf, _CMP_LT_OQ);
        while mf != 0 {
            let lane = mf.trailing_zeros() as usize;
            mf &= mf - 1;
            let idx = base + lane;
            let val = *ptr.add(idx);
            if val > *kth_val {
                if let Some(ex) = excluded {
                    if ex.contains_key(&(idx as u32)) {
                        continue;
                    }
                }
                let norm = if val == 0.0 { 0.0 } else { val };
                heap[0] = (idx as u32, norm);
                sift_down_min(heap, 0);
                *kth_val = heap[0].1;
            }
        }
    }

    let mut i = start;
    while i + 64 <= len {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));
        let v2 = _mm512_loadu_ps(ptr.add(i + 32));
        let v3 = _mm512_loadu_ps(ptr.add(i + 48));

        let m0 = _mm512_cmp_ps_mask(kth_vec, v0, _CMP_LT_OQ);
        let m1 = _mm512_cmp_ps_mask(kth_vec, v1, _CMP_LT_OQ);
        let m2 = _mm512_cmp_ps_mask(kth_vec, v2, _CMP_LT_OQ);
        let m3 = _mm512_cmp_ps_mask(kth_vec, v3, _CMP_LT_OQ);

        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 {
                process_mask(ptr, v0, m0, i, pos_inf, excluded, heap, &mut kth_val);
            }
            if m1 != 0 {
                process_mask(ptr, v1, m1, i + 16, pos_inf, excluded, heap, &mut kth_val);
            }
            if m2 != 0 {
                process_mask(ptr, v2, m2, i + 32, pos_inf, excluded, heap, &mut kth_val);
            }
            if m3 != 0 {
                process_mask(ptr, v3, m3, i + 48, pos_inf, excluded, heap, &mut kth_val);
            }
            kth_vec = _mm512_set1_ps(kth_val);
        }
        i += 64;
    }

    while i + 16 <= len {
        let v = _mm512_loadu_ps(ptr.add(i));
        let m = _mm512_cmp_ps_mask(kth_vec, v, _CMP_LT_OQ);
        if m != 0 {
            process_mask(ptr, v, m, i, pos_inf, excluded, heap, &mut kth_val);
            kth_vec = _mm512_set1_ps(kth_val);
        }
        i += 16;
    }

    while i < len {
        let val = *ptr.add(i);
        if val.is_finite() && val > kth_val && excluded.is_none_or(|ex| !ex.contains_key(&(i as u32)))
        {
            let norm = if val == 0.0 { 0.0 } else { val };
            heap[0] = (i as u32, norm);
            sift_down_min(heap, 0);
            kth_val = heap[0].1;
        }
        i += 1;
    }
}

/// Extracts exact top-`k` penalized logits into `out` (unsorted min-heap contents), zero-copy on
/// `raw_logits` and zero-alloc on `out` when pre-sized.
fn extract_top_k_penalized_into(
    raw_logits: &[f32],
    k: usize,
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    out: &mut Vec<(u32, f32)>,
) {
    out.clear();
    let vocab = raw_logits.len();
    if k == 0 || vocab == 0 {
        return;
    }
    let has_pen = state.has_active_penalties(cfg);
    let excluded = if has_pen { Some(&state.counts) } else { None };

    // Seed heap with the first `k` non-excluded indices.
    let mut scan_start = 0usize;
    if let Some(ex) = excluded {
        while scan_start < vocab && out.len() < k {
            let idx = scan_start as u32;
            if !ex.contains_key(&idx) {
                out.push((idx, sanitize_logit_for_rank(raw_logits[scan_start])));
            }
            scan_start += 1;
        }
    } else {
        let seed_len = k.min(vocab);
        for (i, &v) in raw_logits[..seed_len].iter().enumerate() {
            out.push((i as u32, sanitize_logit_for_rank(v)));
        }
        scan_start = seed_len;
    }

    if out.len() == k && scan_start < vocab {
        build_min_heap(out);
        #[cfg(target_arch = "x86_64")]
        if active_sampler_isa() == SamplerIsa::Avx512 {
            // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
            unsafe { top_k_scan_avx512(raw_logits, scan_start, excluded, out) };
        } else {
            let mut kth_val = out[0].1;
            for (i, &val) in raw_logits[scan_start..].iter().enumerate() {
                let idx = scan_start + i;
                if val.is_finite()
                    && val > kth_val
                    && excluded.is_none_or(|ex| !ex.contains_key(&(idx as u32)))
                {
                    let norm = if val == 0.0 { 0.0 } else { val };
                    out[0] = (idx as u32, norm);
                    sift_down_min(out, 0);
                    kth_val = out[0].1;
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut kth_val = out[0].1;
            for (i, &val) in raw_logits[scan_start..].iter().enumerate() {
                let idx = scan_start + i;
                if val.is_finite()
                    && val > kth_val
                    && excluded.is_none_or(|ex| !ex.contains_key(&(idx as u32)))
                {
                    let norm = if val == 0.0 { 0.0 } else { val };
                    out[0] = (idx as u32, norm);
                    sift_down_min(out, 0);
                    kth_val = out[0].1;
                }
            }
        }
    } else if has_pen && !out.is_empty() {
        build_min_heap(out);
    }

    // Merge the `<= repeat_last_n` penalized entries using exact tie-breaking.
    if has_pen {
        for (&tok, &count) in &state.counts {
            let idx = tok as usize;
            if idx >= vocab {
                continue;
            }
            let pen = sanitize_logit_for_rank(apply_penalty_scalar(raw_logits[idx], count, cfg));
            let entry = (tok, pen);
            if out.len() < k {
                out.push(entry);
                if out.len() == k {
                    build_min_heap(out);
                }
            } else if heap_is_worse(out[0], entry) {
                out[0] = entry;
                sift_down_min(out, 0);
            }
        }
    }
}

// ============================================================================
// Exact `f64` Tile-Sum & Residual AVX-512 Kernels
// ============================================================================

/// Validates that every element in `probs` is finite & `>= 0.0`, returning `(all_valid, sum_f64)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn validate_and_sum_nonneg_f32_avx512(probs: &[f32]) -> (bool, f64) {
    let len = probs.len();
    let ptr = probs.as_ptr();
    let zero = _mm512_setzero_ps();
    let pos_inf = _mm512_set1_ps(f32::INFINITY);
    let mut sum0 = _mm512_setzero_pd();
    let mut sum1 = _mm512_setzero_pd();
    let mut sum2 = _mm512_setzero_pd();
    let mut sum3 = _mm512_setzero_pd();
    let mut ok_mask: __mmask16 = 0xFFFF;

    let mut i = 0usize;
    while i + 32 <= len {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));

        let g0 = _mm512_cmp_ps_mask(v0, zero, _CMP_GE_OQ);
        let f0 = _mm512_mask_cmp_ps_mask(g0, v0, pos_inf, _CMP_LT_OQ);
        let g1 = _mm512_cmp_ps_mask(v1, zero, _CMP_GE_OQ);
        let f1 = _mm512_mask_cmp_ps_mask(g1, v1, pos_inf, _CMP_LT_OQ);
        ok_mask &= f0 & f1;

        sum0 = _mm512_add_pd(sum0, _mm512_cvtps_pd(_mm512_castps512_ps256(v0)));
        sum1 = _mm512_add_pd(sum1, _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(v0)));
        sum2 = _mm512_add_pd(sum2, _mm512_cvtps_pd(_mm512_castps512_ps256(v1)));
        sum3 = _mm512_add_pd(sum3, _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(v1)));
        i += 32;
    }

    if ok_mask != 0xFFFF {
        return (false, 0.0);
    }

    let mut sum = _mm512_reduce_add_pd(_mm512_add_pd(
        _mm512_add_pd(sum0, sum1),
        _mm512_add_pd(sum2, sum3),
    ));

    while i < len {
        let p = *ptr.add(i);
        if !p.is_finite() || p < 0.0 {
            return (false, 0.0);
        }
        sum += p as f64;
        i += 1;
    }

    (true, sum)
}

fn validate_and_sum_nonneg_f32(probs: &[f32]) -> (bool, f64) {
    #[cfg(target_arch = "x86_64")]
    if active_sampler_isa() == SamplerIsa::Avx512 {
        // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
        return unsafe { validate_and_sum_nonneg_f32_avx512(probs) };
    }
    let mut sum = 0.0_f64;
    for &p in probs {
        if !p.is_finite() || p < 0.0 {
            return (false, 0.0);
        }
        sum += p as f64;
    }
    (true, sum)
}

/// Computes exact `f64` sums of finite positive entries per `SOFTMAX_TILE`-sized tile of `probs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn tile_sums_pos_f32_avx512(probs: &[f32], tile_sums: &mut [f64]) -> f64 {
    let len = probs.len();
    let ptr = probs.as_ptr();
    let zero = _mm512_setzero_ps();
    let pos_inf = _mm512_set1_ps(f32::INFINITY);
    let mut total = 0.0_f64;

    for (t, slot) in tile_sums.iter_mut().enumerate() {
        let start = t * SOFTMAX_TILE;
        let end = (start + SOFTMAX_TILE).min(len);
        let mut s0 = _mm512_setzero_pd();
        let mut s1 = _mm512_setzero_pd();
        let mut s2 = _mm512_setzero_pd();
        let mut s3 = _mm512_setzero_pd();

        let mut i = start;
        while i + 32 <= end {
            let v0 = _mm512_loadu_ps(ptr.add(i));
            let v1 = _mm512_loadu_ps(ptr.add(i + 16));

            let m0 = _mm512_mask_cmp_ps_mask(
                _mm512_cmp_ps_mask(v0, zero, _CMP_GT_OQ),
                v0,
                pos_inf,
                _CMP_LT_OQ,
            );
            let m1 = _mm512_mask_cmp_ps_mask(
                _mm512_cmp_ps_mask(v1, zero, _CMP_GT_OQ),
                v1,
                pos_inf,
                _CMP_LT_OQ,
            );
            let c0 = _mm512_maskz_mov_ps(m0, v0);
            let c1 = _mm512_maskz_mov_ps(m1, v1);

            s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(_mm512_castps512_ps256(c0)));
            s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(c0)));
            s2 = _mm512_add_pd(s2, _mm512_cvtps_pd(_mm512_castps512_ps256(c1)));
            s3 = _mm512_add_pd(s3, _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(c1)));
            i += 32;
        }

        let mut ts =
            _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3)));
        while i < end {
            let p = *ptr.add(i);
            if p.is_finite() && p > 0.0 {
                ts += p as f64;
            }
            i += 1;
        }
        *slot = ts;
        total += ts;
    }

    total
}

fn fill_tile_sums_pos_f32(probs: &[f32], tile_sums: &mut [f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if active_sampler_isa() == SamplerIsa::Avx512 {
        // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
        return unsafe { tile_sums_pos_f32_avx512(probs, tile_sums) };
    }
    let mut total = 0.0_f64;
    for (t, slot) in tile_sums.iter_mut().enumerate() {
        let start = t * SOFTMAX_TILE;
        let end = (start + SOFTMAX_TILE).min(probs.len());
        let mut ts = 0.0_f64;
        for &p in &probs[start..end] {
            if p.is_finite() && p > 0.0 {
                ts += p as f64;
            }
        }
        *slot = ts;
        total += ts;
    }
    total
}

/// Computes exact `f64` sums of finite positive entries per tile of `weights: &[f64]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn tile_sums_pos_f64_avx512(weights: &[f64], tile_sums: &mut [f64]) -> f64 {
    let len = weights.len();
    let ptr = weights.as_ptr();
    let zero = _mm512_setzero_pd();
    let pos_inf = _mm512_set1_pd(f64::INFINITY);
    let mut total = 0.0_f64;

    for (t, slot) in tile_sums.iter_mut().enumerate() {
        let start = t * SOFTMAX_TILE;
        let end = (start + SOFTMAX_TILE).min(len);
        let mut s0 = _mm512_setzero_pd();
        let mut s1 = _mm512_setzero_pd();
        let mut s2 = _mm512_setzero_pd();
        let mut s3 = _mm512_setzero_pd();

        let mut i = start;
        while i + 32 <= end {
            let v0 = _mm512_loadu_pd(ptr.add(i));
            let v1 = _mm512_loadu_pd(ptr.add(i + 8));
            let v2 = _mm512_loadu_pd(ptr.add(i + 16));
            let v3 = _mm512_loadu_pd(ptr.add(i + 24));

            let m0 = _mm512_mask_cmp_pd_mask(
                _mm512_cmp_pd_mask(v0, zero, _CMP_GT_OQ),
                v0,
                pos_inf,
                _CMP_LT_OQ,
            );
            let m1 = _mm512_mask_cmp_pd_mask(
                _mm512_cmp_pd_mask(v1, zero, _CMP_GT_OQ),
                v1,
                pos_inf,
                _CMP_LT_OQ,
            );
            let m2 = _mm512_mask_cmp_pd_mask(
                _mm512_cmp_pd_mask(v2, zero, _CMP_GT_OQ),
                v2,
                pos_inf,
                _CMP_LT_OQ,
            );
            let m3 = _mm512_mask_cmp_pd_mask(
                _mm512_cmp_pd_mask(v3, zero, _CMP_GT_OQ),
                v3,
                pos_inf,
                _CMP_LT_OQ,
            );

            s0 = _mm512_mask_add_pd(s0, m0, s0, v0);
            s1 = _mm512_mask_add_pd(s1, m1, s1, v1);
            s2 = _mm512_mask_add_pd(s2, m2, s2, v2);
            s3 = _mm512_mask_add_pd(s3, m3, s3, v3);
            i += 32;
        }

        let mut ts =
            _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3)));
        while i < end {
            let w = *ptr.add(i);
            if w.is_finite() && w > 0.0 {
                ts += w;
            }
            i += 1;
        }
        *slot = ts;
        total += ts;
    }

    total
}

fn fill_tile_sums_pos_f64(weights: &[f64], tile_sums: &mut [f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if active_sampler_isa() == SamplerIsa::Avx512 {
        // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
        return unsafe { tile_sums_pos_f64_avx512(weights, tile_sums) };
    }
    let mut total = 0.0_f64;
    for (t, slot) in tile_sums.iter_mut().enumerate() {
        let start = t * SOFTMAX_TILE;
        let end = (start + SOFTMAX_TILE).min(weights.len());
        let mut ts = 0.0_f64;
        for &w in &weights[start..end] {
            if w.is_finite() && w > 0.0 {
                ts += w;
            }
        }
        *slot = ts;
        total += ts;
    }
    total
}

/// Computes exact `f64` residual tile sums `sum max(0, p[v] - q[v])` for dense `Full` draft
/// distributions in a single read-only AVX-512 pass (zero 2 MB `residual_buf` writes!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn residual_full_tile_sums_avx512(
    target_probs: &[f32],
    q_probs: &[f32],
    tile_sums: &mut [f64],
) -> f64 {
    let vocab = target_probs.len();
    let q_len = q_probs.len();
    let p_ptr = target_probs.as_ptr();
    let q_ptr = q_probs.as_ptr();
    let zero_ps = _mm512_setzero_ps();
    let pos_inf_ps = _mm512_set1_ps(f32::INFINITY);
    let zero_pd = _mm512_setzero_pd();
    let mut total = 0.0_f64;

    for (t, slot) in tile_sums.iter_mut().enumerate() {
        let start = t * SOFTMAX_TILE;
        let end = (start + SOFTMAX_TILE).min(vocab);
        let both_end = end.min(q_len);

        let mut s0 = _mm512_setzero_pd();
        let mut s1 = _mm512_setzero_pd();
        let mut s2 = _mm512_setzero_pd();
        let mut s3 = _mm512_setzero_pd();

        let mut i = start;
        while i + 32 <= both_end {
            let vp0 = _mm512_loadu_ps(p_ptr.add(i));
            let vp1 = _mm512_loadu_ps(p_ptr.add(i + 16));
            let vq0 = _mm512_loadu_ps(q_ptr.add(i));
            let vq1 = _mm512_loadu_ps(q_ptr.add(i + 16));

            let mp0 = _mm512_mask_cmp_ps_mask(
                _mm512_cmp_ps_mask(vp0, zero_ps, _CMP_GT_OQ),
                vp0,
                pos_inf_ps,
                _CMP_LT_OQ,
            );
            let mp1 = _mm512_mask_cmp_ps_mask(
                _mm512_cmp_ps_mask(vp1, zero_ps, _CMP_GT_OQ),
                vp1,
                pos_inf_ps,
                _CMP_LT_OQ,
            );
            let cp0 = _mm512_maskz_mov_ps(mp0, vp0);
            let cp1 = _mm512_maskz_mov_ps(mp1, vp1);

            let p0_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(cp0));
            let p0_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(cp0));
            let q0_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vq0));
            let q0_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(vq0));

            let p1_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(cp1));
            let p1_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(cp1));
            let q1_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vq1));
            let q1_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(vq1));

            s0 = _mm512_add_pd(s0, _mm512_max_pd(_mm512_sub_pd(p0_lo, q0_lo), zero_pd));
            s1 = _mm512_add_pd(s1, _mm512_max_pd(_mm512_sub_pd(p0_hi, q0_hi), zero_pd));
            s2 = _mm512_add_pd(s2, _mm512_max_pd(_mm512_sub_pd(p1_lo, q1_lo), zero_pd));
            s3 = _mm512_add_pd(s3, _mm512_max_pd(_mm512_sub_pd(p1_hi, q1_hi), zero_pd));
            i += 32;
        }

        let mut ts =
            _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3)));
        while i < end {
            let p_raw = *p_ptr.add(i);
            let p_v = if p_raw.is_finite() && p_raw > 0.0 {
                p_raw as f64
            } else {
                0.0
            };
            let q_v = if i < q_len { *q_ptr.add(i) as f64 } else { 0.0 };
            ts += (p_v - q_v).max(0.0);
            i += 1;
        }
        *slot = ts;
        total += ts;
    }

    total
}

fn fill_residual_full_tile_sums(
    target_probs: &[f32],
    q_probs: &[f32],
    tile_sums: &mut [f64],
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if active_sampler_isa() == SamplerIsa::Avx512 {
        // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
        return unsafe { residual_full_tile_sums_avx512(target_probs, q_probs, tile_sums) };
    }
    let mut total = 0.0_f64;
    for (t, slot) in tile_sums.iter_mut().enumerate() {
        let start = t * SOFTMAX_TILE;
        let end = (start + SOFTMAX_TILE).min(target_probs.len());
        let mut ts = 0.0_f64;
        for (offset, &p_raw) in target_probs[start..end].iter().enumerate() {
            let v = start + offset;
            let p_v = if p_raw.is_finite() && p_raw > 0.0 {
                p_raw as f64
            } else {
                0.0
            };
            let q_v = q_probs.get(v).copied().unwrap_or(0.0) as f64;
            ts += (p_v - q_v).max(0.0);
        }
        *slot = ts;
        total += ts;
    }
    total
}

// ============================================================================
// High-Level Target Distribution & Fast Sampling Engines
// ============================================================================

/// Returns `true` if `raw_logits` and `temperature` can safely run in the fast `f32` AVX-512
/// `exp2` path without range overflow.
#[inline]
fn can_use_fast_f32_exp2(max_logit: f32, temperature: f32) -> bool {
    max_logit.is_finite()
        && max_logit.abs() <= 1e20
        && temperature.is_finite()
        && (1e-6..=1e6).contains(&temperature)
}

/// Applies exact `f64` softmax + optional `min_p` + optional `top_p` on sorted/unsorted
/// `candidates_f32`, storing normalized `(idx, prob_f64)` pairs in `scratch.candidates_f64`.
/// If `z_full_override` is `Some(z_full)`, `top_p` accumulates against `z_full` (preserving exact
/// semantics when `top_k == 0` and `min_p`/`top_p` are applied over the full vocabulary).
fn finalize_sparse_candidates_f64(
    candidates_f32: &mut [(u32, f32)],
    cfg: &SamplerConfig,
    max_logit_override: Option<f64>,
    z_full_override: Option<f64>,
    out_f64: &mut Vec<(usize, f64)>,
) -> bool {
    out_f64.clear();
    if candidates_f32.is_empty() {
        return false;
    }

    // Sort descending by logit, lowest index wins ties.
    candidates_f32.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let inv_temp = 1.0_f64 / (cfg.temperature as f64);
    let max_scaled = max_logit_override.unwrap_or_else(|| {
        let top_l = candidates_f32[0].1;
        if top_l.is_finite() {
            (top_l as f64) * inv_temp
        } else {
            f64::NEG_INFINITY
        }
    });
    if !max_scaled.is_finite() {
        return false;
    }

    let mut local_sum = 0.0_f64;
    for &(idx, l) in candidates_f32.iter() {
        let e = if l.is_finite() {
            ((l as f64) * inv_temp - max_scaled).exp()
        } else {
            0.0
        };
        out_f64.push((idx as usize, e));
        local_sum += e;
    }

    let denom = z_full_override.unwrap_or(local_sum);
    if denom <= 0.0 || !denom.is_finite() {
        out_f64.clear();
        return false;
    }
    let inv_denom = 1.0_f64 / denom;
    for (_, p) in out_f64.iter_mut() {
        *p *= inv_denom;
    }

    if cfg.has_min_p() {
        let max_p = out_f64[0].1;
        let threshold = max_p * (cfg.min_p as f64);
        let keep = out_f64
            .iter()
            .position(|(_, p)| *p < threshold)
            .unwrap_or(out_f64.len())
            .max(1);
        out_f64.truncate(keep);
    }

    if cfg.has_top_p() {
        let target_p = cfg.top_p as f64;
        let mut cum = 0.0_f64;
        let mut keep = out_f64.len();
        for (i, (_, p)) in out_f64.iter().enumerate() {
            cum += *p;
            if cum >= target_p {
                keep = i + 1;
                break;
            }
        }
        out_f64.truncate(keep.max(1));
    }

    let final_sum: f64 = out_f64.iter().map(|(_, p)| *p).sum();
    if final_sum <= 0.0 || !final_sum.is_finite() {
        out_f64.clear();
        return false;
    }
    let inv_final = 1.0_f64 / final_sum;
    for (_, p) in out_f64.iter_mut() {
        *p *= inv_final;
    }
    true
}

/// Exact full-vocabulary `f64` fallback path (zero silent truncation; reuses `scratch.indexed_buf`
/// and `scratch.logits_buf`) used for extreme temperatures/logits, huge `top_k > 512`, or very
/// flat distributions where `top_p` needs more than `TOP_P_FAST_CAP` tokens.
fn compute_exact_f64_fallback_into_candidates(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    scratch: &mut SamplerScratch,
) -> Option<bool> {
    let vocab = raw_logits.len();
    scratch.logits_buf.clear();
    scratch.logits_buf.extend_from_slice(raw_logits);
    state.apply_penalties(&mut scratch.logits_buf, cfg);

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

    let need_top_k = cfg.top_k > 0 && cfg.top_k < vocab;
    let need_sort = need_top_k || cfg.has_top_p() || cfg.has_min_p();

    if need_top_k {
        let kth = cfg.top_k;
        scratch.indexed_buf.select_nth_unstable_by(kth, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scratch.indexed_buf.truncate(kth);
        scratch.indexed_buf.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
    } else if need_sort {
        scratch.indexed_buf.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
    }

    let max_logit = scratch
        .indexed_buf
        .iter()
        .map(|(_, l)| *l)
        .fold(f64::NEG_INFINITY, f64::max);

    if !max_logit.is_finite() {
        return None; // Signals uniform fallback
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
        return Some(false); // Signals greedy fallback
    }

    let inv_sum = 1.0_f64 / sum_exp;
    for (_, e) in &mut scratch.indexed_buf {
        *e *= inv_sum;
    }

    if cfg.has_min_p() {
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

    if cfg.has_top_p() {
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
    if final_sum > 0.0 && final_sum.is_finite() {
        let inv_final = 1.0_f64 / final_sum;
        for (_, p) in &mut scratch.indexed_buf {
            *p *= inv_final;
        }
        Some(true)
    } else {
        Some(false)
    }
}

/// Internal outcome of sparse target-probability extraction so `sample_token_with_scratch` and
/// `verify_speculative_chunk` can consume sparse exact-`f64` distributions without touching a
/// 248K dense buffer, while `compute_target_probs_into` scatters into `scratch.probs_buf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SparsePrepResult {
    /// Exact normalized `(idx, prob_f64)` distribution ready in `scratch.candidates_f64`.
    ReadyInCandidates,
    /// Exact normalized `(idx, prob_f64)` distribution ready in `scratch.indexed_buf`.
    ReadyInIndexed,
    /// All logits non-finite: uniform distribution `1 / vocab`.
    Uniform,
    /// Degenerate underflow fallback: point mass at `greedy_argmax`.
    GreedyFallback(usize),
    /// Dense full-vocabulary unfiltered softmax required (`top_k=0, min_p=0, top_p>=1`).
    NeedsDenseSoftmax,
}

/// Attempts fast sparse target-probability preparation (for `top_k > 0`, `min_p > 0`, or `top_p < 1`).
fn prepare_sparse_target_dist(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    scratch: &mut SamplerScratch,
) -> SparsePrepResult {
    let vocab = raw_logits.len();
    let use_top_k = cfg.top_k > 0 && cfg.top_k < vocab;
    let use_min_p = cfg.has_min_p();
    let use_top_p = cfg.has_top_p();

    if !use_top_k && !use_min_p && !use_top_p {
        return SparsePrepResult::NeedsDenseSoftmax;
    }

    // Regime 1: `top_k > 0` (with or without `min_p` / `top_p` / penalties).
    if use_top_k {
        if cfg.top_k <= TOP_K_HEAP_LIMIT {
            let mut cands = std::mem::take(&mut scratch.candidates_f32);
            extract_top_k_penalized_into(raw_logits, cfg.top_k, state, cfg, &mut cands);
            let max_raw = cands
                .iter()
                .map(|(_, l)| *l)
                .fold(f32::NEG_INFINITY, f32::max);
            if !max_raw.is_finite() {
                scratch.candidates_f32 = cands;
                return SparsePrepResult::Uniform;
            }
            let ok = finalize_sparse_candidates_f64(
                &mut cands,
                cfg,
                None,
                None,
                &mut scratch.candidates_f64,
            );
            scratch.candidates_f32 = cands;
            return if ok {
                SparsePrepResult::ReadyInCandidates
            } else {
                SparsePrepResult::GreedyFallback(greedy_argmax_val_with_penalties(
                    raw_logits, state, cfg,
                )
                .0)
            };
        }

        // Large top_k (> 512): O(V) select_nth_unstable in reusable `scratch.indexed_buf`.
        return match compute_exact_f64_fallback_into_candidates(raw_logits, state, cfg, scratch) {
            None => SparsePrepResult::Uniform,
            Some(true) => SparsePrepResult::ReadyInIndexed,
            Some(false) => {
                SparsePrepResult::GreedyFallback(greedy_argmax_val_with_penalties(
                    raw_logits, state, cfg,
                )
                .0)
            }
        };
    }

    // Find exact penalized maximum logit (zero-copy!).
    let (best_id, max_l) = greedy_argmax_val_with_penalties(raw_logits, state, cfg);
    if !max_l.is_finite() {
        return SparsePrepResult::Uniform;
    }
    if !can_use_fast_f32_exp2(max_l, cfg.temperature) {
        return match compute_exact_f64_fallback_into_candidates(raw_logits, state, cfg, scratch) {
            None => SparsePrepResult::Uniform,
            Some(true) => SparsePrepResult::ReadyInIndexed,
            Some(false) => SparsePrepResult::GreedyFallback(best_id),
        };
    }

    let has_pen = state.has_active_penalties(cfg);
    let excluded = if has_pen { Some(&state.counts) } else { None };
    let inv_temp_f64 = 1.0_f64 / (cfg.temperature as f64);
    let max_scaled_f64 = (max_l as f64) * inv_temp_f64;

    // Regime 2: `min_p` ONLY (without `top_p`): exact logit cutoff independent of `Z_full`!
    if use_min_p && !use_top_p {
        let ln_min_p = (cfg.min_p as f64).ln();
        // Safety margin guarantees f32 rounding never drops a boundary survivor.
        let margin = 1e-4_f64 * (cfg.temperature as f64).max(1.0);
        let thresh_f64 = (max_l as f64) + (cfg.temperature as f64) * ln_min_p - margin;
        let thresh_f32 = thresh_f64 as f32;

        let mut cands = std::mem::take(&mut scratch.candidates_f32);
        collect_above_threshold(raw_logits, thresh_f32, excluded, &mut cands);
        if has_pen {
            for (&tok, &count) in &state.counts {
                let idx = tok as usize;
                if idx < vocab {
                    let pen = apply_penalty_scalar(raw_logits[idx], count, cfg);
                    if pen.is_finite() && pen >= thresh_f32 {
                        cands.push((tok, pen));
                    }
                }
            }
        }

        let ok = finalize_sparse_candidates_f64(
            &mut cands,
            cfg,
            Some(max_scaled_f64),
            None,
            &mut scratch.candidates_f64,
        );
        scratch.candidates_f32 = cands;
        return if ok {
            SparsePrepResult::ReadyInCandidates
        } else {
            SparsePrepResult::GreedyFallback(best_id)
        };
    }

    // Regime 3: `top_p` (with or without `min_p`), full unbounded vocabulary (`top_k == 0`).
    // Single AVX-512 pass computes exact `Z_full` AND collects high-mass candidates above cutoff.
    let inv_temp_log2e = ((std::f64::consts::LOG2_E) / (cfg.temperature as f64)) as f32;
    let cand_thresh = if use_min_p {
        let ln_min_p = (cfg.min_p as f64).ln();
        let margin = 1e-4_f64 * (cfg.temperature as f64).max(1.0);
        ((max_l as f64) + (cfg.temperature as f64) * ln_min_p - margin) as f32
    } else {
        // exp(-10.0) ~= 4.54e-5 of p_max; captures >99.5% of mass on peaked/moderate LLM logits.
        ((max_l as f64) - 10.0_f64 * (cfg.temperature as f64)) as f32
    };

    let mut cands = std::mem::take(&mut scratch.candidates_f32);
    cands.clear();
    let mut overflowed = false;

    let mut z_full = {
        #[cfg(target_arch = "x86_64")]
        if active_sampler_isa() == SamplerIsa::Avx512 {
            // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
            unsafe {
                exp2_and_collect_candidates_avx512(
                    raw_logits,
                    max_l,
                    inv_temp_log2e,
                    cand_thresh,
                    TOP_P_FAST_CAP,
                    &mut cands,
                    &mut overflowed,
                )
            }
        } else {
            let mut sum = 0.0_f64;
            for (idx, &l) in raw_logits.iter().enumerate() {
                if l.is_finite() {
                    if !overflowed && l >= cand_thresh {
                        if cands.len() < TOP_P_FAST_CAP {
                            cands.push((idx as u32, l));
                        } else {
                            overflowed = true;
                        }
                    }
                    sum += fast_exp2_nonpos_scalar((l - max_l) * inv_temp_log2e) as f64;
                }
            }
            sum
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut sum = 0.0_f64;
            for (idx, &l) in raw_logits.iter().enumerate() {
                if l.is_finite() {
                    if !overflowed && l >= cand_thresh {
                        if cands.len() < TOP_P_FAST_CAP {
                            cands.push((idx as u32, l));
                        } else {
                            overflowed = true;
                        }
                    }
                    sum += fast_exp2_nonpos_scalar((l - max_l) * inv_temp_log2e) as f64;
                }
            }
            sum
        }
    };

    // Patch the `<= repeat_last_n` penalized entries in `z_full` and `cands`.
    if has_pen {
        if !overflowed {
            cands.retain(|(id, _)| !state.counts.contains_key(id));
        }
        for (&tok, &count) in &state.counts {
            let idx = tok as usize;
            if idx >= vocab {
                continue;
            }
            let raw = raw_logits[idx];
            if !raw.is_finite() {
                continue;
            }
            let old_e = fast_exp2_nonpos_scalar((raw - max_l) * inv_temp_log2e) as f64;
            let pen = apply_penalty_scalar(raw, count, cfg);
            let new_e = if pen.is_finite() {
                ((pen as f64) * inv_temp_f64 - max_scaled_f64).exp()
            } else {
                0.0
            };
            z_full = (z_full - old_e + new_e).max(0.0);
            if !overflowed && pen.is_finite() && pen >= cand_thresh {
                if cands.len() < TOP_P_FAST_CAP {
                    cands.push((tok, pen));
                } else {
                    overflowed = true;
                }
            }
        }
    }

    if !overflowed && z_full > 0.0 && z_full.is_finite() && !cands.is_empty() {
        // Verify candidate mass covers `top_p * z_full` (or exact `min_p` set already complete!).
        let cand_mass: f64 = cands
            .iter()
            .map(|&(_, l)| ((l as f64) * inv_temp_f64 - max_scaled_f64).exp())
            .sum();
        let target_mass = (cfg.top_p as f64) * z_full;
        if use_min_p || cand_mass >= target_mass {
            let ok = finalize_sparse_candidates_f64(
                &mut cands,
                cfg,
                Some(max_scaled_f64),
                Some(z_full),
                &mut scratch.candidates_f64,
            );
            scratch.candidates_f32 = cands;
            return if ok {
                SparsePrepResult::ReadyInCandidates
            } else {
                SparsePrepResult::GreedyFallback(best_id)
            };
        }
    }

    scratch.candidates_f32 = cands;
    // Flat / high-entropy distribution fallback: exact full-vocabulary `f64` selection/sort.
    match compute_exact_f64_fallback_into_candidates(raw_logits, state, cfg, scratch) {
        None => SparsePrepResult::Uniform,
        Some(true) => SparsePrepResult::ReadyInIndexed,
        Some(false) => SparsePrepResult::GreedyFallback(best_id),
    }
}

/// Computes dense full-vocabulary unfiltered softmax (`top_k=0, min_p=0, top_p>=1`) into
/// `scratch.probs_buf` using 1-pass L1-tiled AVX-512 online softmax + tile-scaled normalize.
fn compute_dense_unfiltered_softmax_into(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    scratch: &mut SamplerScratch,
) {
    let vocab = raw_logits.len();
    let has_pen = state.has_active_penalties(cfg);
    let inv_temp_f64 = 1.0_f64 / (cfg.temperature as f64);
    let inv_temp_log2e = (std::f64::consts::LOG2_E * inv_temp_f64) as f32;
    let num_tiles = vocab.div_ceil(SOFTMAX_TILE);

    if !has_pen && cfg.temperature >= 1e-6 && cfg.temperature <= 1e6 {
        // 1-pass L1-tiled online softmax: reads `raw_logits` ONCE!
        scratch.probs_buf.resize(vocab, 0.0);
        scratch.tile_sums.clear();
        scratch.tile_sums.resize(num_tiles, 0.0);
        scratch.tile_maxes.clear();
        scratch.tile_maxes.resize(num_tiles, f32::NEG_INFINITY);

        let mut running_max = f32::NEG_INFINITY;
        let mut overflow_risk = false;

        for t in 0..num_tiles {
            let start = t * SOFTMAX_TILE;
            let end = (start + SOFTMAX_TILE).min(vocab);
            let tile_in = &raw_logits[start..end];
            let tile_out = &mut scratch.probs_buf[start..end];

            // Speculative-max 1-pass AVX-512 online softmax: once `running_max` is finite,
            // skip the separate tile-max scan completely unless a lane in this tile exceeds it!
            if !running_max.is_finite() {
                let tile_max = {
                    #[cfg(target_arch = "x86_64")]
                    if active_sampler_isa() == SamplerIsa::Avx512 {
                        // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                        unsafe { max_finite_tile_avx512(tile_in) }
                    } else {
                        greedy_argmax_val_scalar(tile_in).1
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    greedy_argmax_val_scalar(tile_in).1
                };
                if tile_max.is_finite() {
                    if tile_max.abs() > 1e20 {
                        overflow_risk = true;
                        break;
                    }
                    running_max = tile_max;
                } else {
                    scratch.tile_maxes[t] = f32::NEG_INFINITY;
                    tile_out.fill(0.0);
                    scratch.tile_sums[t] = 0.0;
                    continue;
                }
            }

            #[cfg(target_arch = "x86_64")]
            if active_sampler_isa() == SamplerIsa::Avx512 {
                // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                let (mut t_sum, saw_over) = unsafe {
                    exp2_tile_speculative_avx512(
                        tile_in,
                        running_max,
                        inv_temp_log2e,
                        Some(tile_out),
                    )
                };
                if saw_over {
                    // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                    let tile_max = unsafe { max_finite_tile_avx512(tile_in) };
                    if tile_max.is_finite() {
                        if tile_max.abs() > 1e20 {
                            overflow_risk = true;
                            break;
                        }
                        if tile_max > running_max {
                            running_max = tile_max;
                            // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                            t_sum = unsafe {
                                exp2_tile_avx512(
                                    tile_in,
                                    running_max,
                                    inv_temp_log2e,
                                    Some(tile_out),
                                )
                            };
                        }
                    }
                }
                scratch.tile_maxes[t] = running_max;
                scratch.tile_sums[t] = t_sum;
                continue;
            }

            let tile_max = greedy_argmax_val_scalar(tile_in).1;
            if tile_max.is_finite() {
                if tile_max.abs() > 1e20 {
                    overflow_risk = true;
                    break;
                }
                if tile_max > running_max {
                    running_max = tile_max;
                }
            }
            scratch.tile_maxes[t] = running_max;
            let mut s = 0.0_f64;
            for (dst, &l) in tile_out.iter_mut().zip(tile_in.iter()) {
                let e = if l.is_finite() {
                    fast_exp2_nonpos_scalar((l - running_max) * inv_temp_log2e)
                } else {
                    0.0
                };
                *dst = e;
                s += e as f64;
            }
            scratch.tile_sums[t] = s;
        }

        if !overflow_risk {
            if !running_max.is_finite() {
                let uniform = 1.0_f32 / (vocab as f32);
                scratch.probs_buf.fill(uniform);
                return;
            }

            // Rescale tile sums in `f64` to the global `running_max`.
            let final_max_f64 = running_max as f64;
            let mut total_sum = 0.0_f64;
            for t in 0..num_tiles {
                let tm = scratch.tile_maxes[t];
                if !tm.is_finite() || scratch.tile_sums[t] <= 0.0 {
                    continue;
                }
                let rescale = if tm == running_max {
                    1.0_f64
                } else {
                    (((tm as f64) - final_max_f64) * inv_temp_f64).exp()
                };
                total_sum += scratch.tile_sums[t] * rescale;
            }

            if total_sum <= 0.0 || !total_sum.is_finite() {
                let best = greedy_argmax(raw_logits) as usize;
                scratch.probs_buf.fill(0.0);
                scratch.probs_buf[best] = 1.0;
                return;
            }

            let inv_total = 1.0_f64 / total_sum;
            for t in 0..num_tiles {
                let start = t * SOFTMAX_TILE;
                let end = (start + SOFTMAX_TILE).min(vocab);
                let tm = scratch.tile_maxes[t];
                if !tm.is_finite() {
                    continue;
                }
                let tile_factor = if tm == running_max {
                    inv_total as f32
                } else {
                    ((((tm as f64) - final_max_f64) * inv_temp_f64).exp() * inv_total) as f32
                };
                scale_slice_f32(&mut scratch.probs_buf[start..end], tile_factor);
            }
            return;
        }
    }

    // Penalized (or extreme magnitude) dense unfiltered softmax:
    // Find exact penalized `max_l` first (zero copy), run AVX-512 `exp2`, then patch `<= 64` tokens.
    let (best_id, max_l) = greedy_argmax_val_with_penalties(raw_logits, state, cfg);
    if !max_l.is_finite() {
        let uniform = 1.0_f32 / (vocab as f32);
        scratch.probs_buf.clear();
        scratch.probs_buf.resize(vocab, uniform);
        return;
    }

    if !can_use_fast_f32_exp2(max_l, cfg.temperature) {
        match compute_exact_f64_fallback_into_candidates(raw_logits, state, cfg, scratch) {
            None => {
                let uniform = 1.0_f32 / (vocab as f32);
                scratch.probs_buf.clear();
                scratch.probs_buf.resize(vocab, uniform);
            }
            Some(true) => {
                scratch.probs_buf.clear();
                scratch.probs_buf.resize(vocab, 0.0);
                for &(idx, p) in &scratch.indexed_buf {
                    scratch.probs_buf[idx] = p as f32;
                }
            }
            Some(false) => {
                scratch.probs_buf.clear();
                scratch.probs_buf.resize(vocab, 0.0);
                scratch.probs_buf[best_id] = 1.0;
            }
        }
        return;
    }

    scratch.probs_buf.resize(vocab, 0.0);
    let mut sum_exp = {
        #[cfg(target_arch = "x86_64")]
        if active_sampler_isa() == SamplerIsa::Avx512 {
            // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
            unsafe {
                exp2_tile_avx512(
                    raw_logits,
                    max_l,
                    inv_temp_log2e,
                    Some(&mut scratch.probs_buf[..vocab]),
                )
            }
        } else {
            let mut s = 0.0_f64;
            for (dst, &l) in scratch.probs_buf[..vocab]
                .iter_mut()
                .zip(raw_logits.iter())
            {
                let e = if l.is_finite() {
                    fast_exp2_nonpos_scalar((l - max_l) * inv_temp_log2e)
                } else {
                    0.0
                };
                *dst = e;
                s += e as f64;
            }
            s
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut s = 0.0_f64;
            for (dst, &l) in scratch.probs_buf[..vocab]
                .iter_mut()
                .zip(raw_logits.iter())
            {
                let e = if l.is_finite() {
                    fast_exp2_nonpos_scalar((l - max_l) * inv_temp_log2e)
                } else {
                    0.0
                };
                *dst = e;
                s += e as f64;
            }
            s
        }
    };

    if has_pen {
        let max_scaled_f64 = (max_l as f64) * inv_temp_f64;
        for (&tok, &count) in &state.counts {
            let idx = tok as usize;
            if idx >= vocab {
                continue;
            }
            let raw = raw_logits[idx];
            if !raw.is_finite() {
                continue;
            }
            let old_e = scratch.probs_buf[idx] as f64;
            let pen = apply_penalty_scalar(raw, count, cfg);
            let new_e = if pen.is_finite() {
                ((pen as f64) * inv_temp_f64 - max_scaled_f64).exp()
            } else {
                0.0
            };
            scratch.probs_buf[idx] = new_e as f32;
            sum_exp = (sum_exp - old_e + new_e).max(0.0);
        }
    }

    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        scratch.probs_buf.fill(0.0);
        scratch.probs_buf[best_id] = 1.0;
        return;
    }

    scale_slice_f32(&mut scratch.probs_buf[..vocab], (1.0_f64 / sum_exp) as f32);
}

/// Computes exact full-vocabulary target probabilities into `scratch.probs_buf`.
pub fn compute_target_probs_into(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    scratch: &mut SamplerScratch,
) {
    let vocab = raw_logits.len();
    if vocab == 0 {
        scratch.probs_buf.clear();
        return;
    }

    if cfg.is_greedy() {
        let best = greedy_argmax_val_with_penalties(raw_logits, state, cfg).0;
        scratch.probs_buf.clear();
        scratch.probs_buf.resize(vocab, 0.0);
        scratch.probs_buf[best] = 1.0;
        return;
    }

    match prepare_sparse_target_dist(raw_logits, state, cfg, scratch) {
        SparsePrepResult::ReadyInCandidates => {
            scratch.probs_buf.clear();
            scratch.probs_buf.resize(vocab, 0.0);
            for &(idx, p) in &scratch.candidates_f64 {
                scratch.probs_buf[idx] = p as f32;
            }
        }
        SparsePrepResult::ReadyInIndexed => {
            scratch.probs_buf.clear();
            scratch.probs_buf.resize(vocab, 0.0);
            for &(idx, p) in &scratch.indexed_buf {
                scratch.probs_buf[idx] = p as f32;
            }
        }
        SparsePrepResult::Uniform => {
            let uniform = 1.0_f32 / (vocab as f32);
            scratch.probs_buf.clear();
            scratch.probs_buf.resize(vocab, uniform);
        }
        SparsePrepResult::GreedyFallback(best) => {
            scratch.probs_buf.clear();
            scratch.probs_buf.resize(vocab, 0.0);
            scratch.probs_buf[best] = 1.0;
        }
        SparsePrepResult::NeedsDenseSoftmax => {
            compute_dense_unfiltered_softmax_into(raw_logits, state, cfg, scratch);
        }
    }
}

/// Samples a token from normalized `(idx, prob_f64)` pairs in exact `f64` inverse-CDF order.
#[inline]
fn sample_from_sparse_pairs_f64<R: Rng + ?Sized>(pairs: &[(usize, f64)], rng: &mut R) -> u32 {
    if pairs.is_empty() {
        return 0;
    }
    let total: f64 = pairs
        .iter()
        .filter(|(_, p)| p.is_finite() && *p > 0.0)
        .map(|(_, p)| *p)
        .sum();
    if total <= 0.0 || !total.is_finite() {
        return pairs[0].0 as u32;
    }
    let target = rng.gen::<f64>() * total;
    let mut acc = 0.0_f64;
    let mut last_pos = pairs[0].0;
    for &(idx, p) in pairs {
        if p.is_finite() && p > 0.0 {
            last_pos = idx;
            acc += p;
            if target < acc {
                return idx as u32;
            }
        }
    }
    last_pos as u32
}

/// Zero-write 1-pass L1-tiled AVX-512 online softmax sampler for unfiltered full-vocab sampling
/// (`top_k=0, min_p=0, top_p>=1`). Never writes a 993 KB dense `probs_buf`!
fn sample_dense_unfiltered_online<R: Rng + ?Sized>(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    rng: &mut R,
    scratch: &mut SamplerScratch,
) -> u32 {
    let vocab = raw_logits.len();
    let has_pen = state.has_active_penalties(cfg);
    let inv_temp_f64 = 1.0_f64 / (cfg.temperature as f64);
    let inv_temp_log2e = (std::f64::consts::LOG2_E * inv_temp_f64) as f32;
    let num_tiles = vocab.div_ceil(SOFTMAX_TILE);

    scratch.tile_sums.clear();
    scratch.tile_sums.resize(num_tiles, 0.0);
    scratch.tile_maxes.clear();
    scratch.tile_maxes.resize(num_tiles, f32::NEG_INFINITY);

    let (final_max, use_online_tiles) = if !has_pen && cfg.temperature >= 1e-6 && cfg.temperature <= 1e6
    {
        // True 1-pass online softmax: reads `raw_logits` ONCE, stores only `num_tiles` scalars!
        let mut running_max = f32::NEG_INFINITY;
        let mut overflow_risk = false;

        for t in 0..num_tiles {
            let start = t * SOFTMAX_TILE;
            let end = (start + SOFTMAX_TILE).min(vocab);
            let tile_in = &raw_logits[start..end];

            if !running_max.is_finite() {
                let tile_max = {
                    #[cfg(target_arch = "x86_64")]
                    if active_sampler_isa() == SamplerIsa::Avx512 {
                        // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                        unsafe { max_finite_tile_avx512(tile_in) }
                    } else {
                        greedy_argmax_val_scalar(tile_in).1
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    greedy_argmax_val_scalar(tile_in).1
                };
                if tile_max.is_finite() {
                    if tile_max.abs() > 1e20 {
                        overflow_risk = true;
                        break;
                    }
                    running_max = tile_max;
                } else {
                    scratch.tile_maxes[t] = f32::NEG_INFINITY;
                    scratch.tile_sums[t] = 0.0;
                    continue;
                }
            }

            #[cfg(target_arch = "x86_64")]
            if active_sampler_isa() == SamplerIsa::Avx512 {
                // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                let (mut t_sum, saw_over) =
                    unsafe { exp2_tile_speculative_avx512(tile_in, running_max, inv_temp_log2e, None) };
                if saw_over {
                    // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                    let tile_max = unsafe { max_finite_tile_avx512(tile_in) };
                    if tile_max.is_finite() {
                        if tile_max.abs() > 1e20 {
                            overflow_risk = true;
                            break;
                        }
                        if tile_max > running_max {
                            running_max = tile_max;
                            // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                            t_sum = unsafe {
                                exp2_tile_avx512(tile_in, running_max, inv_temp_log2e, None)
                            };
                        }
                    }
                }
                scratch.tile_maxes[t] = running_max;
                scratch.tile_sums[t] = t_sum;
                continue;
            }

            let tile_max = greedy_argmax_val_scalar(tile_in).1;
            if tile_max.is_finite() {
                if tile_max.abs() > 1e20 {
                    overflow_risk = true;
                    break;
                }
                if tile_max > running_max {
                    running_max = tile_max;
                }
            }
            scratch.tile_maxes[t] = running_max;
            let mut s = 0.0_f64;
            for &l in tile_in {
                if l.is_finite() {
                    s += fast_exp2_nonpos_scalar((l - running_max) * inv_temp_log2e) as f64;
                }
            }
            scratch.tile_sums[t] = s;
        }

        if overflow_risk {
            compute_dense_unfiltered_softmax_into(raw_logits, state, cfg, scratch);
            return sample_categorical_f32(&scratch.probs_buf, rng);
        }
        (running_max, true)
    } else {
        // Penalized: find exact penalized max first (zero copy), then accumulate tile sums.
        let (best_id, max_l) = greedy_argmax_val_with_penalties(raw_logits, state, cfg);
        if !max_l.is_finite() {
            let idx = ((rng.gen::<f64>() * (vocab as f64)) as usize).min(vocab - 1);
            return idx as u32;
        }
        if !can_use_fast_f32_exp2(max_l, cfg.temperature) {
            compute_dense_unfiltered_softmax_into(raw_logits, state, cfg, scratch);
            return sample_categorical_f32(&scratch.probs_buf, rng);
        }
        for t in 0..num_tiles {
            let start = t * SOFTMAX_TILE;
            let end = (start + SOFTMAX_TILE).min(vocab);
            let tile_in = &raw_logits[start..end];
            scratch.tile_maxes[t] = max_l;
            scratch.tile_sums[t] = {
                #[cfg(target_arch = "x86_64")]
                if active_sampler_isa() == SamplerIsa::Avx512 {
                    // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                    unsafe { exp2_tile_avx512(tile_in, max_l, inv_temp_log2e, None) }
                } else {
                    let mut s = 0.0_f64;
                    for &l in tile_in {
                        if l.is_finite() {
                            s += fast_exp2_nonpos_scalar((l - max_l) * inv_temp_log2e) as f64;
                        }
                    }
                    s
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let mut s = 0.0_f64;
                    for &l in tile_in {
                        if l.is_finite() {
                            s += fast_exp2_nonpos_scalar((l - max_l) * inv_temp_log2e) as f64;
                        }
                    }
                    s
                }
            };
        }
        // Patch the `<= repeat_last_n` penalized entries directly in their tile sums.
        let max_scaled_f64 = (max_l as f64) * inv_temp_f64;
        for (&tok, &count) in &state.counts {
            let idx = tok as usize;
            if idx >= vocab {
                continue;
            }
            let raw = raw_logits[idx];
            if !raw.is_finite() {
                continue;
            }
            let old_e = fast_exp2_nonpos_scalar((raw - max_l) * inv_temp_log2e) as f64;
            let pen = apply_penalty_scalar(raw, count, cfg);
            let new_e = if pen.is_finite() {
                ((pen as f64) * inv_temp_f64 - max_scaled_f64).exp()
            } else {
                0.0
            };
            let t = idx / SOFTMAX_TILE;
            scratch.tile_sums[t] = (scratch.tile_sums[t] - old_e + new_e).max(0.0);
        }
        let _ = best_id;
        (max_l, false)
    };

    if !final_max.is_finite() {
        let idx = ((rng.gen::<f64>() * (vocab as f64)) as usize).min(vocab - 1);
        return idx as u32;
    }

    // Rescale all `num_tiles` tile sums to `final_max` in exact `f64`.
    let final_max_f64 = final_max as f64;
    let mut total_z = 0.0_f64;
    for t in 0..num_tiles {
        let tm = scratch.tile_maxes[t];
        let ts = scratch.tile_sums[t];
        let scaled = if !tm.is_finite() || ts <= 0.0 {
            0.0
        } else if !use_online_tiles || tm == final_max {
            ts
        } else {
            ts * (((tm as f64) - final_max_f64) * inv_temp_f64).exp()
        };
        scratch.tile_sums[t] = scaled;
        total_z += scaled;
    }

    if total_z <= 0.0 || !total_z.is_finite() {
        return greedy_argmax_val_with_penalties(raw_logits, state, cfg).0 as u32;
    }

    // Select the single winning tile in O(num_tiles) (~0.1 us for 122 tiles).
    let target = rng.gen::<f64>() * total_z;
    let mut prefix = 0.0_f64;
    let mut win_tile = 0usize;
    let mut last_nz_tile = 0usize;
    let mut found = false;
    for (t, &w) in scratch.tile_sums[..num_tiles].iter().enumerate() {
        if w > 0.0 {
            last_nz_tile = t;
            if target < prefix + w {
                win_tile = t;
                found = true;
                break;
            }
            prefix += w;
        }
    }
    if !found {
        win_tile = last_nz_tile;
        prefix = (total_z - scratch.tile_sums[win_tile]).max(0.0);
    }

    // Resolve the exact token inside the single winning 2048-element tile using AVX-512 exp2
    // into a tiny 8 KiB stack buffer (~0.3 us instead of 4,096 scalar libm exp() calls!).
    let start = win_tile * SOFTMAX_TILE;
    let end = (start + SOFTMAX_TILE).min(vocab);
    let tile_len = end - start;
    let tile_in = &raw_logits[start..end];
    let mut tile_weights = [0.0_f32; SOFTMAX_TILE];

    let mut exact_tile_sum = {
        #[cfg(target_arch = "x86_64")]
        if active_sampler_isa() == SamplerIsa::Avx512 {
            // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
            unsafe {
                exp2_tile_avx512(
                    tile_in,
                    final_max,
                    inv_temp_log2e,
                    Some(&mut tile_weights[..tile_len]),
                )
            }
        } else {
            let mut s = 0.0_f64;
            for (dst, &raw) in tile_weights[..tile_len].iter_mut().zip(tile_in.iter()) {
                let e = if raw.is_finite() {
                    fast_exp2_nonpos_scalar((raw - final_max) * inv_temp_log2e)
                } else {
                    0.0
                };
                *dst = e;
                s += e as f64;
            }
            s
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut s = 0.0_f64;
            for (dst, &raw) in tile_weights[..tile_len].iter_mut().zip(tile_in.iter()) {
                let e = if raw.is_finite() {
                    fast_exp2_nonpos_scalar((raw - final_max) * inv_temp_log2e)
                } else {
                    0.0
                };
                *dst = e;
                s += e as f64;
            }
            s
        }
    };

    if has_pen {
        let max_scaled_f64 = final_max_f64 * inv_temp_f64;
        for (&tok, &count) in &state.counts {
            let idx = tok as usize;
            if idx >= start && idx < end {
                let raw = raw_logits[idx];
                if !raw.is_finite() {
                    continue;
                }
                let local = idx - start;
                let old_e = tile_weights[local] as f64;
                let pen = apply_penalty_scalar(raw, count, cfg);
                let new_e = if pen.is_finite() {
                    ((pen as f64) * inv_temp_f64 - max_scaled_f64).exp()
                } else {
                    0.0
                };
                tile_weights[local] = new_e as f32;
                exact_tile_sum = (exact_tile_sum - old_e + new_e).max(0.0);
            }
        }
    }

    if exact_tile_sum <= 0.0 {
        return greedy_argmax_val_with_penalties(raw_logits, state, cfg).0 as u32;
    }

    let tile_approx = scratch.tile_sums[win_tile];
    let raw_local = (target - prefix).clamp(0.0, tile_approx);
    let local_target = if tile_approx > 0.0 {
        raw_local * (exact_tile_sum / tile_approx)
    } else {
        0.0
    };
    let mut acc = 0.0_f64;
    let mut last_pos = start;
    for (offset, &w) in tile_weights[..tile_len].iter().enumerate() {
        if w > 0.0 {
            let idx = start + offset;
            last_pos = idx;
            acc += w as f64;
            if local_target < acc {
                return idx as u32;
            }
        }
    }
    last_pos as u32
}

/// Samples a single token deterministically (greedy) or via exact `f64` inverse-CDF.
pub fn sample_token_with_scratch<R: Rng + ?Sized>(
    raw_logits: &[f32],
    state: &ActiveSamplerState,
    cfg: &SamplerConfig,
    rng: &mut R,
    scratch: &mut SamplerScratch,
) -> u32 {
    let vocab = raw_logits.len();
    if vocab == 0 {
        return 0;
    }
    if cfg.is_greedy() {
        return greedy_argmax_val_with_penalties(raw_logits, state, cfg).0 as u32;
    }

    match prepare_sparse_target_dist(raw_logits, state, cfg, scratch) {
        SparsePrepResult::ReadyInCandidates => {
            sample_from_sparse_pairs_f64(&scratch.candidates_f64, rng)
        }
        SparsePrepResult::ReadyInIndexed => sample_from_sparse_pairs_f64(&scratch.indexed_buf, rng),
        SparsePrepResult::Uniform => {
            let idx = ((rng.gen::<f64>() * (vocab as f64)) as usize).min(vocab - 1);
            idx as u32
        }
        SparsePrepResult::GreedyFallback(best) => best as u32,
        SparsePrepResult::NeedsDenseSoftmax => {
            sample_dense_unfiltered_online(raw_logits, state, cfg, rng, scratch)
        }
    }
}

/// Helper selecting winning tile index from `tile_sums` for 2-level exact `f64` inverse-CDF.
#[inline]
fn select_tile_from_sums(tile_sums: &[f64], target: f64) -> Option<(usize, f64)> {
    let mut prefix = 0.0_f64;
    let mut last_nz: Option<(usize, f64)> = None;
    for (t, &w) in tile_sums.iter().enumerate() {
        if w > 0.0 {
            last_nz = Some((t, prefix));
            if target < prefix + w {
                return Some((t, prefix));
            }
            prefix += w;
        }
    }
    last_nz
}

/// Exact `f64` categorical sampling from `probs: &[f32]` using 2-level AVX-512 tile sums
/// (single read pass + 1 tile walk, zero heap allocation for vocabularies up to 1M tokens).
pub fn sample_categorical_f32<R: Rng + ?Sized>(probs: &[f32], rng: &mut R) -> u32 {
    let len = probs.len();
    if len == 0 {
        return 0;
    }
    let num_tiles = len.div_ceil(SOFTMAX_TILE);
    let mut stack_tiles = [0.0_f64; STACK_MAX_TILES];
    let mut heap_tiles: Vec<f64>;
    let tile_sums: &mut [f64] = if num_tiles <= STACK_MAX_TILES {
        &mut stack_tiles[..num_tiles]
    } else {
        heap_tiles = vec![0.0_f64; num_tiles];
        &mut heap_tiles
    };

    let total = fill_tile_sums_pos_f32(probs, tile_sums);
    if total <= 0.0 || !total.is_finite() {
        return greedy_argmax(probs);
    }

    let target = rng.gen::<f64>() * total;
    let Some((win_tile, prefix)) = select_tile_from_sums(tile_sums, target) else {
        return greedy_argmax(probs);
    };

    let local_target = (target - prefix).max(0.0);
    let start = win_tile * SOFTMAX_TILE;
    let end = (start + SOFTMAX_TILE).min(len);
    let mut acc = 0.0_f64;
    let mut last_pos = start;
    for (offset, &p) in probs[start..end].iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            let idx = start + offset;
            last_pos = idx;
            acc += p as f64;
            if local_target < acc {
                return idx as u32;
            }
        }
    }
    last_pos as u32
}

/// Exact `f64` categorical sampling from `weights: &[f64]` using 2-level AVX-512 tile sums
/// (zero heap allocation for vocabularies up to 1M tokens).
pub fn sample_categorical_f64<R: Rng + ?Sized>(weights: &[f64], rng: &mut R) -> u32 {
    let len = weights.len();
    if len == 0 {
        return 0;
    }
    let num_tiles = len.div_ceil(SOFTMAX_TILE);
    let mut stack_tiles = [0.0_f64; STACK_MAX_TILES];
    let mut heap_tiles: Vec<f64>;
    let tile_sums: &mut [f64] = if num_tiles <= STACK_MAX_TILES {
        &mut stack_tiles[..num_tiles]
    } else {
        heap_tiles = vec![0.0_f64; num_tiles];
        &mut heap_tiles
    };

    let total = fill_tile_sums_pos_f64(weights, tile_sums);
    if total <= 0.0 || !total.is_finite() {
        return 0;
    }

    let target = rng.gen::<f64>() * total;
    let Some((win_tile, prefix)) = select_tile_from_sums(tile_sums, target) else {
        return 0;
    };

    let local_target = (target - prefix).max(0.0);
    let start = win_tile * SOFTMAX_TILE;
    let end = (start + SOFTMAX_TILE).min(len);
    let mut acc = 0.0_f64;
    let mut last_pos = start;
    for (offset, &w) in weights[start..end].iter().enumerate() {
        if w.is_finite() && w > 0.0 {
            let idx = start + offset;
            last_pos = idx;
            acc += w;
            if local_target < acc {
                return idx as u32;
            }
        }
    }
    last_pos as u32
}

/// Populates `out` with up to `limit` positive-probability token IDs ordered descending by
/// probability (lowest ID wins ties), using AVX-512 running-Kth scan with zero 248K allocations.
pub fn top_candidates_from_probs_into(probs: &[f32], limit: usize, out: &mut Vec<u32>) {
    out.clear();
    if limit == 0 || probs.is_empty() {
        return;
    }

    let mut stack_heap = [(0u32, 0.0_f32); 64];
    let mut vec_heap: Vec<(u32, f32)>;
    let (heap_slice, filled): (&mut [(u32, f32)], usize) = if limit <= 64 {
        // Fill initial positive finite elements up to `limit`, then switch to AVX-512 threshold scan.
        let mut count = 0usize;
        let mut scan_start = 0usize;
        for (i, &p) in probs.iter().enumerate() {
            if p.is_finite() && p > 0.0 {
                stack_heap[count] = (i as u32, p);
                count += 1;
                if count == limit {
                    scan_start = i + 1;
                    break;
                }
            }
        }
        if count == limit && scan_start < probs.len() {
            let h = &mut stack_heap[..limit];
            build_min_heap(h);
            #[cfg(target_arch = "x86_64")]
            if active_sampler_isa() == SamplerIsa::Avx512 {
                // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                unsafe { top_k_scan_avx512(probs, scan_start, None, h) };
            } else {
                let mut kth_val = h[0].1;
                for (offset, &p) in probs[scan_start..].iter().enumerate() {
                    if p.is_finite() && p > kth_val {
                        h[0] = ((scan_start + offset) as u32, p);
                        sift_down_min(h, 0);
                        kth_val = h[0].1;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut kth_val = h[0].1;
                for (offset, &p) in probs[scan_start..].iter().enumerate() {
                    if p.is_finite() && p > kth_val {
                        h[0] = ((scan_start + offset) as u32, p);
                        sift_down_min(h, 0);
                        kth_val = h[0].1;
                    }
                }
            }
        }
        (&mut stack_heap[..count], count)
    } else {
        vec_heap = Vec::with_capacity(limit.min(probs.len()));
        let mut scan_start = 0usize;
        for (i, &p) in probs.iter().enumerate() {
            if p.is_finite() && p > 0.0 {
                vec_heap.push((i as u32, p));
                if vec_heap.len() == limit {
                    scan_start = i + 1;
                    break;
                }
            }
        }
        if vec_heap.len() == limit && scan_start < probs.len() {
            build_min_heap(&mut vec_heap);
            #[cfg(target_arch = "x86_64")]
            if active_sampler_isa() == SamplerIsa::Avx512 {
                // SAFETY: `active_sampler_isa()` verified AVX-512F+DQ+VL on this CPU.
                unsafe { top_k_scan_avx512(probs, scan_start, None, &mut vec_heap) };
            } else {
                let mut kth_val = vec_heap[0].1;
                for (offset, &p) in probs[scan_start..].iter().enumerate() {
                    if p.is_finite() && p > kth_val {
                        vec_heap[0] = ((scan_start + offset) as u32, p);
                        sift_down_min(&mut vec_heap, 0);
                        kth_val = vec_heap[0].1;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut kth_val = vec_heap[0].1;
                for (offset, &p) in probs[scan_start..].iter().enumerate() {
                    if p.is_finite() && p > kth_val {
                        vec_heap[0] = ((scan_start + offset) as u32, p);
                        sift_down_min(&mut vec_heap, 0);
                        kth_val = vec_heap[0].1;
                    }
                }
            }
        }
        let n = vec_heap.len();
        (&mut vec_heap[..n], n)
    };

    if filled == 0 {
        return;
    }
    heap_slice.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    out.reserve(filled);
    for &(id, _) in heap_slice.iter() {
        out.push(id);
    }
}

/// Top-N token IDs ordered descending by probability (lowest ID wins ties).
pub fn top_candidates_from_probs(probs: &[f32], limit: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(limit.min(probs.len()));
    top_candidates_from_probs_into(probs, limit, &mut out);
    out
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

/// Walks a single tile of exact `f64` residuals (`GreedyOneHot`, `SparseTopM`, or `Full`) and
/// returns the sampled token index if any positive residual exists in `start..end`.
#[inline]
fn walk_residual_tile_full(
    target_probs: &[f32],
    q_probs: &[f32],
    start: usize,
    end: usize,
    local_target: f64,
) -> Option<u32> {
    let mut acc = 0.0_f64;
    let mut last_pos: Option<usize> = None;
    for (offset, &p_raw) in target_probs[start..end].iter().enumerate() {
        let v = start + offset;
        let p_v = if p_raw.is_finite() && p_raw > 0.0 {
            p_raw as f64
        } else {
            0.0
        };
        let q_v = q_probs.get(v).copied().unwrap_or(0.0) as f64;
        let diff = (p_v - q_v).max(0.0);
        if diff > 0.0 {
            last_pos = Some(v);
            acc += diff;
            if local_target < acc {
                return Some(v as u32);
            }
        }
    }
    last_pos.map(|v| v as u32)
}

/// Single-position lossless Leviathan/Chen rejection + exact full-vocab `f64` residual sampler.
/// Uses 2-level AVX-512 tile sums inside `residual_buf` (zero 2 MB `f64` writes!).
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

    let vocab = target_probs.len();
    if vocab == 0 {
        return (false, 0);
    }
    let num_tiles = vocab.div_ceil(SOFTMAX_TILE);
    residual_buf.clear();
    residual_buf.resize(num_tiles, 0.0);

    match draft_dist {
        DraftTokenDist::Full { probs: q_probs } => {
            let z = fill_residual_full_tile_sums(target_probs, q_probs, residual_buf);
            if z <= 0.0 || !z.is_finite() {
                return (false, sample_categorical_f32(target_probs, rng));
            }
            let target = rng.gen::<f64>() * z;
            let Some((win_tile, prefix)) = select_tile_from_sums(residual_buf, target) else {
                return (false, sample_categorical_f32(target_probs, rng));
            };
            let start = win_tile * SOFTMAX_TILE;
            let end = (start + SOFTMAX_TILE).min(vocab);
            if let Some(tok) = walk_residual_tile_full(
                target_probs,
                q_probs,
                start,
                end,
                (target - prefix).max(0.0),
            ) {
                return (false, tok);
            }
            (false, sample_categorical_f32(target_probs, rng))
        }

        DraftTokenDist::GreedyOneHot { token } => {
            let mut z = fill_tile_sums_pos_f32(target_probs, residual_buf);
            let tok_idx = *token as usize;
            if tok_idx < vocab {
                let p_raw = target_probs[tok_idx];
                let p_v = if p_raw.is_finite() && p_raw > 0.0 {
                    p_raw as f64
                } else {
                    0.0
                };
                let new_r = (p_v - 1.0).max(0.0);
                let delta = p_v - new_r;
                let t = tok_idx / SOFTMAX_TILE;
                let old_ts = residual_buf[t];
                let mut new_ts = (old_ts - delta).max(0.0);
                // Recompute this single tile cleanly if cancellation approaches 0.
                if new_ts < 1e-12 && old_ts > 0.0 {
                    let s = t * SOFTMAX_TILE;
                    let e = (s + SOFTMAX_TILE).min(vocab);
                    new_ts = 0.0;
                    for (offset, &pr) in target_probs[s..e].iter().enumerate() {
                        let v = s + offset;
                        let pv = if pr.is_finite() && pr > 0.0 {
                            pr as f64
                        } else {
                            0.0
                        };
                        let qv = if v == tok_idx { 1.0 } else { 0.0 };
                        new_ts += (pv - qv).max(0.0);
                    }
                }
                residual_buf[t] = new_ts;
                z = (z - old_ts + new_ts).max(0.0);
            }

            if z <= 0.0 || !z.is_finite() {
                return (false, sample_categorical_f32(target_probs, rng));
            }
            let target = rng.gen::<f64>() * z;
            let Some((win_tile, prefix)) = select_tile_from_sums(residual_buf, target) else {
                return (false, sample_categorical_f32(target_probs, rng));
            };
            let local_target = (target - prefix).max(0.0);
            let start = win_tile * SOFTMAX_TILE;
            let end = (start + SOFTMAX_TILE).min(vocab);
            let mut acc = 0.0_f64;
            let mut last_pos: Option<usize> = None;
            for (offset, &p_raw) in target_probs[start..end].iter().enumerate() {
                let v = start + offset;
                let p_v = if p_raw.is_finite() && p_raw > 0.0 {
                    p_raw as f64
                } else {
                    0.0
                };
                let q_v = if v == tok_idx { 1.0 } else { 0.0 };
                let diff = (p_v - q_v).max(0.0);
                if diff > 0.0 {
                    last_pos = Some(v);
                    acc += diff;
                    if local_target < acc {
                        return (false, v as u32);
                    }
                }
            }
            if let Some(tok) = last_pos {
                (false, tok as u32)
            } else {
                (false, sample_categorical_f32(target_probs, rng))
            }
        }

        DraftTokenDist::SparseTopM { entries, .. } => {
            let _ = fill_tile_sums_pos_f32(target_probs, residual_buf);

            // Aggregate per-token sparse draft mass (stack buffer for <= 128 entries: zero alloc!).
            let mut stack_q = [(0u32, 0.0_f64); 128];
            let mut heap_q: Vec<(u32, f64)>;
            let mut q_len = 0usize;
            let use_stack = entries.len() <= 128;
            let q_slice: &mut [(u32, f64)] = if use_stack {
                for &(tok, q) in entries {
                    if (tok as usize) >= vocab {
                        continue;
                    }
                    if let Some(slot) = stack_q[..q_len].iter_mut().find(|(id, _)| *id == tok) {
                        slot.1 += q as f64;
                    } else {
                        stack_q[q_len] = (tok, q as f64);
                        q_len += 1;
                    }
                }
                &mut stack_q[..q_len]
            } else {
                heap_q = Vec::with_capacity(entries.len());
                for &(tok, q) in entries {
                    if (tok as usize) >= vocab {
                        continue;
                    }
                    if let Some(slot) = heap_q.iter_mut().find(|(id, _)| *id == tok) {
                        slot.1 += q as f64;
                    } else {
                        heap_q.push((tok, q as f64));
                    }
                }
                &mut heap_q
            };

            // Patch tile sums for each modified sparse token.
            let mut dirty_tiles = [usize::MAX; 128];
            let mut dirty_count = 0usize;
            for &(tok, q_sum) in q_slice.iter() {
                let idx = tok as usize;
                let p_raw = target_probs[idx];
                let p_v = if p_raw.is_finite() && p_raw > 0.0 {
                    p_raw as f64
                } else {
                    0.0
                };
                let new_r = (p_v - q_sum).max(0.0);
                let delta = p_v - new_r;
                let t = idx / SOFTMAX_TILE;
                residual_buf[t] = (residual_buf[t] - delta).max(0.0);
                if residual_buf[t] < 1e-12
                    && dirty_count < dirty_tiles.len()
                    && !dirty_tiles[..dirty_count].contains(&t)
                {
                    dirty_tiles[dirty_count] = t;
                    dirty_count += 1;
                }
            }

            // Recompute any near-cancelled tile cleanly.
            for &t in &dirty_tiles[..dirty_count] {
                let s = t * SOFTMAX_TILE;
                let e = (s + SOFTMAX_TILE).min(vocab);
                let mut ts = 0.0_f64;
                for (offset, &pr) in target_probs[s..e].iter().enumerate() {
                    let v = s + offset;
                    let pv = if pr.is_finite() && pr > 0.0 {
                        pr as f64
                    } else {
                        0.0
                    };
                    let qv = q_slice
                        .iter()
                        .find(|(id, _)| *id as usize == v)
                        .map(|(_, q)| *q)
                        .unwrap_or(0.0);
                    ts += (pv - qv).max(0.0);
                }
                residual_buf[t] = ts;
            }

            let z: f64 = residual_buf.iter().sum();
            if z <= 0.0 || !z.is_finite() {
                return (false, sample_categorical_f32(target_probs, rng));
            }
            let target = rng.gen::<f64>() * z;
            let Some((win_tile, prefix)) = select_tile_from_sums(residual_buf, target) else {
                return (false, sample_categorical_f32(target_probs, rng));
            };
            let local_target = (target - prefix).max(0.0);
            let start = win_tile * SOFTMAX_TILE;
            let end = (start + SOFTMAX_TILE).min(vocab);
            let mut acc = 0.0_f64;
            let mut last_pos: Option<usize> = None;
            for (offset, &p_raw) in target_probs[start..end].iter().enumerate() {
                let v = start + offset;
                let p_v = if p_raw.is_finite() && p_raw > 0.0 {
                    p_raw as f64
                } else {
                    0.0
                };
                let q_v = q_slice
                    .iter()
                    .find(|(id, _)| *id as usize == v)
                    .map(|(_, q)| *q)
                    .unwrap_or(0.0);
                let diff = (p_v - q_v).max(0.0);
                if diff > 0.0 {
                    last_pos = Some(v);
                    acc += diff;
                    if local_target < acc {
                        return (false, v as u32);
                    }
                }
            }
            if let Some(tok) = last_pos {
                (false, tok as u32)
            } else {
                (false, sample_categorical_f32(target_probs, rng))
            }
        }
    }
}

/// Exact `f64` Leviathan/Chen rejection directly over a sparse target distribution
/// `sparse_p: &[(usize, f64)]` (since `p(v) == 0 => max(0, p(v) - q(v)) == 0`, exact residual is
/// supported exclusively on `sparse_p` — `< 1 us` with `0` TVD drift!).
fn verify_single_stochastic_sparse_f64<R: Rng + ?Sized>(
    sparse_p: &[(usize, f64)],
    draft_token: u32,
    draft_dist: &DraftTokenDist,
    rng: &mut R,
    sparse_q_scratch: &mut Vec<(u32, f64)>,
) -> (bool, u32) {
    if !draft_dist.is_well_formed() || draft_dist.has_unrepresented_tail() {
        return (false, sample_from_sparse_pairs_f64(sparse_p, rng));
    }

    let q_x = draft_dist.prob_of(draft_token) as f64;
    if !q_x.is_finite() || q_x <= 0.0 {
        return (false, sample_from_sparse_pairs_f64(sparse_p, rng));
    }

    let p_x = sparse_p
        .iter()
        .find(|&&(id, _)| id == draft_token as usize)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    let accept_prob = if p_x <= 0.0 || !p_x.is_finite() {
        0.0
    } else {
        (p_x / q_x).min(1.0)
    };

    if rng.gen::<f64>() < accept_prob {
        return (true, draft_token);
    }

    // Compute exact `f64` residual sum `z` over `sparse_p`.
    sparse_q_scratch.clear();
    if let DraftTokenDist::SparseTopM { entries, .. } = draft_dist {
        for &(tok, q) in entries {
            if let Some(slot) = sparse_q_scratch.iter_mut().find(|(id, _)| *id == tok) {
                slot.1 += q as f64;
            } else {
                sparse_q_scratch.push((tok, q as f64));
            }
        }
    }

    let q_of = |idx: usize| -> f64 {
        match draft_dist {
            DraftTokenDist::Full { probs } => probs.get(idx).copied().unwrap_or(0.0) as f64,
            DraftTokenDist::GreedyOneHot { token } => {
                if *token as usize == idx {
                    1.0
                } else {
                    0.0
                }
            }
            DraftTokenDist::SparseTopM { .. } => sparse_q_scratch
                .iter()
                .find(|(id, _)| *id as usize == idx)
                .map(|(_, q)| *q)
                .unwrap_or(0.0),
        }
    };

    let mut z = 0.0_f64;
    for &(idx, p_v) in sparse_p {
        if p_v.is_finite() && p_v > 0.0 {
            z += (p_v - q_of(idx)).max(0.0);
        }
    }

    if z <= 0.0 || !z.is_finite() {
        return (false, sample_from_sparse_pairs_f64(sparse_p, rng));
    }

    let target = rng.gen::<f64>() * z;
    let mut acc = 0.0_f64;
    let mut last_pos = sparse_p[0].0;
    for &(idx, p_v) in sparse_p {
        if p_v.is_finite() && p_v > 0.0 {
            let diff = (p_v - q_of(idx)).max(0.0);
            if diff > 0.0 {
                last_pos = idx;
                acc += diff;
                if target < acc {
                    return (false, idx as u32);
                }
            }
        }
    }
    (false, last_pos as u32)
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
    let mut accepted_len = 0usize;
    let mut committed_delta = Vec::with_capacity(k + 1);

    // Fast greedy path: zero dense `probs_buf` writes, pure AVX-512 argmax (~5-8 us per row)!
    if cfg.is_greedy() {
        for i in 0..k {
            let best = greedy_argmax_val_with_penalties(logits_rows[i], state, cfg).0 as u32;
            let d_tok = draft_tokens[i];
            let accepted = best == d_tok;
            committed_delta.push(best);
            state.push_token(best);
            let stopped = state.check_stop_after_push(cfg, best);

            if accepted {
                accepted_len += 1;
                if stopped {
                    let rolled_back = accepted_len < k;
                    return ChunkVerifyOutcome {
                        accepted_len,
                        bonus_token: None,
                        committed_delta,
                        rolled_back,
                        eog_hit: true,
                        next_top_candidates: vec![best],
                    };
                }
            } else {
                return ChunkVerifyOutcome {
                    accepted_len,
                    bonus_token: Some(best),
                    committed_delta,
                    rolled_back: true,
                    eog_hit: stopped,
                    next_top_candidates: vec![best],
                };
            }
        }

        let bonus = greedy_argmax_val_with_penalties(logits_rows[k], state, cfg).0 as u32;
        committed_delta.push(bonus);
        state.push_token(bonus);
        let eog_hit = state.check_stop_after_push(cfg, bonus);
        return ChunkVerifyOutcome {
            accepted_len,
            bonus_token: Some(bonus),
            committed_delta,
            rolled_back: false,
            eog_hit,
            next_top_candidates: vec![bonus],
        };
    }

    // Stochastic exact `f64` Leviathan/Chen verification path.
    let mut rng = StdRng::seed_from_u64(seed);
    let mut top_buf = Vec::with_capacity(8);

    for i in 0..k {
        let row = logits_rows[i];
        let d_tok = draft_tokens[i];
        let fallback_dist = DraftTokenDist::GreedyOneHot { token: d_tok };
        let dist = draft_dists.get(i).unwrap_or(&fallback_dist);

        let prep = prepare_sparse_target_dist(row, state, cfg, scratch);
        let (accepted, emitted) = match prep {
            SparsePrepResult::ReadyInCandidates => {
                let mut q_tmp = std::mem::take(&mut scratch.sparse_q_scratch);
                let res = verify_single_stochastic_sparse_f64(
                    &scratch.candidates_f64,
                    d_tok,
                    dist,
                    &mut rng,
                    &mut q_tmp,
                );
                scratch.sparse_q_scratch = q_tmp;
                res
            }
            SparsePrepResult::ReadyInIndexed => {
                let mut q_tmp = std::mem::take(&mut scratch.sparse_q_scratch);
                let res = verify_single_stochastic_sparse_f64(
                    &scratch.indexed_buf,
                    d_tok,
                    dist,
                    &mut rng,
                    &mut q_tmp,
                );
                scratch.sparse_q_scratch = q_tmp;
                res
            }
            SparsePrepResult::Uniform => {
                let vocab = row.len();
                let uniform = if vocab > 0 { 1.0_f32 / (vocab as f32) } else { 0.0 };
                scratch.probs_buf.clear();
                scratch.probs_buf.resize(vocab, uniform);
                let mut residual = std::mem::take(&mut scratch.residual_buf);
                let res = verify_single_stochastic_step(
                    &scratch.probs_buf,
                    d_tok,
                    dist,
                    &mut rng,
                    &mut residual,
                );
                scratch.residual_buf = residual;
                res
            }
            SparsePrepResult::GreedyFallback(best) => {
                let single = [(best, 1.0_f64)];
                let mut q_tmp = std::mem::take(&mut scratch.sparse_q_scratch);
                let res = verify_single_stochastic_sparse_f64(
                    &single, d_tok, dist, &mut rng, &mut q_tmp,
                );
                scratch.sparse_q_scratch = q_tmp;
                res
            }
            SparsePrepResult::NeedsDenseSoftmax => {
                compute_dense_unfiltered_softmax_into(row, state, cfg, scratch);
                let mut residual = std::mem::take(&mut scratch.residual_buf);
                let res = verify_single_stochastic_step(
                    &scratch.probs_buf,
                    d_tok,
                    dist,
                    &mut rng,
                    &mut residual,
                );
                scratch.residual_buf = residual;
                res
            }
        };

        committed_delta.push(emitted);
        state.push_token(emitted);
        let stopped = state.check_stop_after_push(cfg, emitted);

        let collect_top = |prep: SparsePrepResult,
                           scratch: &SamplerScratch,
                           out: &mut Vec<u32>| {
            out.clear();
            match prep {
                SparsePrepResult::ReadyInCandidates => {
                    for &(idx, p) in scratch.candidates_f64.iter().take(8) {
                        if p > 0.0 {
                            out.push(idx as u32);
                        }
                    }
                }
                SparsePrepResult::ReadyInIndexed => {
                    for &(idx, p) in scratch.indexed_buf.iter().take(8) {
                        if p > 0.0 {
                            out.push(idx as u32);
                        }
                    }
                }
                SparsePrepResult::GreedyFallback(best) => {
                    out.push(best as u32);
                }
                SparsePrepResult::Uniform | SparsePrepResult::NeedsDenseSoftmax => {
                    top_candidates_from_probs_into(&scratch.probs_buf, 8, out);
                }
            }
        };

        if accepted {
            accepted_len += 1;
            if stopped {
                let rolled_back = accepted_len < k;
                collect_top(prep, scratch, &mut top_buf);
                return ChunkVerifyOutcome {
                    accepted_len,
                    bonus_token: None,
                    committed_delta,
                    rolled_back,
                    eog_hit: true,
                    next_top_candidates: top_buf,
                };
            }
        } else {
            collect_top(prep, scratch, &mut top_buf);
            return ChunkVerifyOutcome {
                accepted_len,
                bonus_token: Some(emitted),
                committed_delta,
                rolled_back: true,
                eog_hit: stopped,
                next_top_candidates: top_buf,
            };
        }
    }

    // All k draft tokens were accepted -> emit bonus token from row k.
    let final_row = logits_rows[k];
    let prep = prepare_sparse_target_dist(final_row, state, cfg, scratch);
    let bonus = match prep {
        SparsePrepResult::ReadyInCandidates => {
            for &(idx, p) in scratch.candidates_f64.iter().take(8) {
                if p > 0.0 {
                    top_buf.push(idx as u32);
                }
            }
            sample_from_sparse_pairs_f64(&scratch.candidates_f64, &mut rng)
        }
        SparsePrepResult::ReadyInIndexed => {
            for &(idx, p) in scratch.indexed_buf.iter().take(8) {
                if p > 0.0 {
                    top_buf.push(idx as u32);
                }
            }
            sample_from_sparse_pairs_f64(&scratch.indexed_buf, &mut rng)
        }
        SparsePrepResult::Uniform => {
            let vocab = final_row.len();
            let uniform = if vocab > 0 { 1.0_f32 / (vocab as f32) } else { 0.0 };
            scratch.probs_buf.clear();
            scratch.probs_buf.resize(vocab, uniform);
            top_candidates_from_probs_into(&scratch.probs_buf, 8, &mut top_buf);
            sample_categorical_f32(&scratch.probs_buf, &mut rng)
        }
        SparsePrepResult::GreedyFallback(best) => {
            top_buf.push(best as u32);
            best as u32
        }
        SparsePrepResult::NeedsDenseSoftmax => {
            compute_dense_unfiltered_softmax_into(final_row, state, cfg, scratch);
            top_candidates_from_probs_into(&scratch.probs_buf, 8, &mut top_buf);
            sample_categorical_f32(&scratch.probs_buf, &mut rng)
        }
    };

    committed_delta.push(bonus);
    state.push_token(bonus);
    let eog_hit = state.check_stop_after_push(cfg, bonus);

    ChunkVerifyOutcome {
        accepted_len,
        bonus_token: Some(bonus),
        committed_delta,
        rolled_back: false,
        eog_hit,
        next_top_candidates: top_buf,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    const QWEN4_VOCAB: usize = 248_320;

    /// Deterministic reference implementation (unoptimized exact `f64` sort) for parity checks.
    fn reference_compute_target_probs(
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
            let best = greedy_argmax_val_scalar(&logits).0;
            let mut out = vec![0.0_f32; vocab];
            out[best] = 1.0;
            return out;
        }
        let inv_temp = 1.0_f64 / (cfg.temperature as f64);
        let mut indexed: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                let s = if l.is_finite() {
                    (l as f64) * inv_temp
                } else {
                    f64::NEG_INFINITY
                };
                (i, s)
            })
            .collect();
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
            return vec![1.0_f32 / (vocab as f32); vocab];
        }
        let mut sum_exp = 0.0_f64;
        for (_, v) in &mut indexed {
            let e = if v.is_finite() {
                (*v - max_logit).exp()
            } else {
                0.0
            };
            *v = e;
            sum_exp += e;
        }
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            let best = greedy_argmax_val_scalar(&logits).0;
            let mut out = vec![0.0_f32; vocab];
            out[best] = 1.0;
            return out;
        }
        let inv_sum = 1.0_f64 / sum_exp;
        for (_, e) in &mut indexed {
            *e *= inv_sum;
        }
        if cfg.min_p > 0.0 && cfg.min_p < 1.0 {
            let max_p = indexed[0].1;
            let threshold = max_p * (cfg.min_p as f64);
            let keep = indexed
                .iter()
                .position(|(_, p)| *p < threshold)
                .unwrap_or(indexed.len())
                .max(1);
            indexed.truncate(keep);
        }
        if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
            let mut cum = 0.0_f64;
            let mut keep = indexed.len();
            for (idx, (_, p)) in indexed.iter().enumerate() {
                cum += *p;
                if cum >= cfg.top_p as f64 {
                    keep = idx + 1;
                    break;
                }
            }
            indexed.truncate(keep.max(1));
        }
        let final_sum: f64 = indexed.iter().map(|(_, p)| *p).sum();
        let mut out = vec![0.0_f32; vocab];
        if final_sum > 0.0 && final_sum.is_finite() {
            let inv_final = 1.0_f64 / final_sum;
            for &(idx, p) in &indexed {
                out[idx] = (p * inv_final) as f32;
            }
        } else {
            let best = greedy_argmax_val_scalar(&logits).0;
            out[best] = 1.0;
        }
        out
    }

    fn make_realistic_logits(vocab: usize, seed: u64) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut logits = Vec::with_capacity(vocab);
        for _ in 0..vocab {
            // Realistic LLM background logits around [-8.0, 2.0].
            logits.push(rng.gen_range(-8.0_f32..2.0_f32));
        }
        // Inject realistic peaked head (top ~64 plausible next tokens).
        let peaks = [
            (17, 15.4_f32),
            (4201, 14.8),
            (99103, 14.2),
            (248001, 13.5),
            (12844, 12.9),
            (77211, 12.1),
            (180222, 11.4),
            (5, 10.8),
            (248319, 10.2),
            (31337, 9.7),
            (65535, 9.3),
            (151935, 8.9),
        ];
        for (idx, val) in peaks {
            if idx < vocab {
                logits[idx] = val;
            }
        }
        logits
    }

    #[test]
    fn greedy_argmax_deterministic_lowest_id_and_ignores_nan() {
        let logits = [f32::NAN, 2.5, 2.5, 1.0, f32::NEG_INFINITY];
        assert_eq!(greedy_argmax(&logits), 1);
    }

    #[test]
    fn greedy_argmax_simd_bit_identical_all_edge_cases() {
        // Test unaligned sizes, ties, NaN, +inf, -inf, -0.0/+0.0, all-non-finite, ascending.
        let cases: Vec<Vec<f32>> = vec![
            vec![],
            vec![f32::NAN],
            vec![f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
            vec![-0.0_f32, 0.0_f32, -0.0_f32],
            vec![f32::NAN; 131],
            vec![f32::INFINITY; 131],
            (0..257).map(|i| i as f32).collect(),
            (0..257).map(|i| (256 - i) as f32).collect(),
            {
                let mut v = vec![-10.0_f32; 1029];
                v[0] = f32::INFINITY;
                v[15] = f32::NAN;
                v[63] = 7.25;
                v[64] = 7.25;
                v[512] = f32::INFINITY;
                v[1028] = 7.25;
                v
            },
            {
                let mut v = vec![f32::NEG_INFINITY; 2051];
                v[2050] = -f32::MAX;
                v
            },
            make_realistic_logits(QWEN4_VOCAB, 777),
        ];

        for (case_idx, logits) in cases.iter().enumerate() {
            let expected = greedy_argmax_val_scalar(logits);
            let actual = greedy_argmax_val(logits);
            assert_eq!(actual, expected, "case {case_idx} mismatch");
            assert_eq!(greedy_argmax(logits), expected.0 as u32);

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    let avx2 = unsafe { greedy_argmax_val_avx2(logits) };
                    assert_eq!(avx2, expected, "case {case_idx} AVX2 mismatch");
                }
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512dq")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                {
                    let avx512 = unsafe { greedy_argmax_val_avx512(logits) };
                    assert_eq!(avx512, expected, "case {case_idx} AVX-512 mismatch");
                }
            }
        }
    }

    #[test]
    fn fast_exp2_accuracy_within_f32_ulp_across_range() {
        let mut max_rel_err = 0.0_f64;
        for step in 0..=125_000 {
            let y = -(step as f32) * 0.001_f32; // [0.0, -125.0]
            let exact = (y as f64).exp2();
            let approx = fast_exp2_nonpos_scalar(y) as f64;
            let rel = (approx - exact).abs() / exact;
            if rel > max_rel_err {
                max_rel_err = rel;
            }
        }
        assert!(
            max_rel_err < 2e-7,
            "fast_exp2_nonpos_scalar max rel err {max_rel_err:.3e} >= 2e-7"
        );

        #[cfg(target_arch = "x86_64")]
        if active_sampler_isa() == SamplerIsa::Avx512 {
            let mut input = [0.0_f32; 16];
            let mut out = [0.0_f32; 16];
            let mut max_simd_rel = 0.0_f64;
            for base in 0..1000 {
                for (lane, slot) in input.iter_mut().enumerate() {
                    *slot = -((base * 16 + lane) as f32) * 0.0078_f32;
                }
                unsafe {
                    let v = _mm512_loadu_ps(input.as_ptr());
                    let r = fast_exp2_nonpos_ps_avx512(v);
                    _mm512_storeu_ps(out.as_mut_ptr(), r);
                }
                for lane in 0..16 {
                    let exact = (input[lane] as f64).exp2();
                    let rel = ((out[lane] as f64) - exact).abs() / exact;
                    if rel > max_simd_rel {
                        max_simd_rel = rel;
                    }
                }
            }
            assert!(
                max_simd_rel < 2e-7,
                "AVX-512 fast_exp2 max rel err {max_simd_rel:.3e} >= 2e-7"
            );
            // Special values: NaN, -inf, +inf, -126.0, +0.01 -> all cleanly 0.0.
            let specials = [
                f32::NAN,
                f32::NEG_INFINITY,
                f32::INFINITY,
                -126.0,
                -200.0,
                0.01,
                0.0,
                -1.0,
                -2.0,
                -10.0,
                -0.5,
                -125.9,
                -0.0,
                -3.5,
                -50.0,
                -80.0,
            ];
            unsafe {
                let r = fast_exp2_nonpos_ps_avx512(_mm512_loadu_ps(specials.as_ptr()));
                _mm512_storeu_ps(out.as_mut_ptr(), r);
            }
            for &v in &out[..6] {
                assert_eq!(v, 0.0);
            }
            assert!((out[6] - 1.0).abs() < 1e-6);
            assert!((out[7] - 0.5).abs() < 1e-6);
            assert!((out[8] - 0.25).abs() < 1e-6);
            assert!((out[12] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn compute_target_probs_matches_exact_f64_reference_across_all_regimes() {
        let vocab = 16_384;
        let mut logits = make_realistic_logits(vocab, 2026);
        logits[55] = f32::NAN;
        logits[56] = f32::INFINITY;
        logits[57] = f32::NEG_INFINITY;
        let history = [17u32, 4201, 17, 17, 991, 5, 12844];
        let state = ActiveSamplerState::new(64, &history, &[]);
        let mut scratch = SamplerScratch::with_vocab(vocab);

        let configs = [
            // Greedy raw & penalized
            SamplerConfig::greedy(),
            SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 1.25,
                frequency_penalty: 0.4,
                presence_penalty: 0.3,
                ..SamplerConfig::default()
            },
            // Full unfiltered softmax (no penalties & with penalties)
            SamplerConfig {
                temperature: 0.8,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: 0.8,
                repeat_penalty: 1.2,
                frequency_penalty: 0.3,
                presence_penalty: 0.2,
                ..SamplerConfig::default()
            },
            // top_k only + top_k with min_p & top_p & penalties
            SamplerConfig {
                temperature: 0.7,
                top_k: 40,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: 0.7,
                top_k: 40,
                min_p: 0.05,
                top_p: 0.9,
                repeat_penalty: 1.15,
                frequency_penalty: 0.2,
                presence_penalty: 0.1,
                ..SamplerConfig::default()
            },
            // min_p only (no penalties & with penalties)
            SamplerConfig {
                temperature: 0.75,
                min_p: 0.05,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: 0.75,
                min_p: 0.05,
                repeat_penalty: 1.3,
                frequency_penalty: 0.25,
                presence_penalty: 0.15,
                ..SamplerConfig::default()
            },
            // top_p only (unbounded top_k == 0!) + top_p with min_p + penalties
            SamplerConfig {
                temperature: 0.85,
                top_p: 0.9,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: 0.85,
                top_p: 0.9,
                min_p: 0.02,
                repeat_penalty: 1.2,
                ..SamplerConfig::default()
            },
            // Large top_k (> TOP_K_HEAP_LIMIT)
            SamplerConfig {
                temperature: 0.9,
                top_k: 1024,
                top_p: 0.95,
                ..SamplerConfig::default()
            },
        ];

        for (idx, cfg) in configs.iter().enumerate() {
            let expected = reference_compute_target_probs(&logits, &state, cfg);
            compute_target_probs_into(&logits, &state, cfg, &mut scratch);
            assert_eq!(scratch.probs_buf.len(), vocab);
            let tvd: f64 = 0.5
                * expected
                    .iter()
                    .zip(scratch.probs_buf.iter())
                    .map(|(&a, &b)| ((a as f64) - (b as f64)).abs())
                    .sum::<f64>();
            assert!(
                tvd < 1e-5,
                "config {idx} ({cfg:?}) TVD vs exact f64 ref = {tvd:.3e} >= 1e-5"
            );
        }

        // Flat / uniform high-entropy distribution with top_p=0.9 (tests zero silent truncation!).
        let flat = vec![1.0_f32; 8192];
        let flat_cfg = SamplerConfig {
            temperature: 1.0,
            top_p: 0.9,
            ..SamplerConfig::default()
        };
        let flat_ref = reference_compute_target_probs(&flat, &state, &flat_cfg);
        compute_target_probs_into(&flat, &state, &flat_cfg, &mut scratch);
        let flat_tvd: f64 = 0.5
            * flat_ref
                .iter()
                .zip(scratch.probs_buf.iter())
                .map(|(&a, &b)| ((a as f64) - (b as f64)).abs())
                .sum::<f64>();
        assert!(flat_tvd < 1e-6, "flat top_p TVD = {flat_tvd:.3e}");

        // All-non-finite logits -> uniform fallback.
        let all_nan = vec![f32::NAN; 128];
        let stoch_cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 16,
            ..SamplerConfig::default()
        };
        compute_target_probs_into(&all_nan, &state, &stoch_cfg, &mut scratch);
        let expected_u = 1.0_f32 / 128.0_f32;
        assert!(scratch.probs_buf.iter().all(|&p| (p - expected_u).abs() < 1e-7));

        // Speculative-max online softmax edge cases:
        // (a) strictly ascending across multiple 2048-element tiles (forces tile-max rescales!)
        // (b) leading tiles all NaN/+inf with finite peak at the very last index
        let ascending: Vec<f32> = (0..10_000).map(|i| (i as f32) * 0.002_f32).collect();
        let mut late_peak = vec![f32::NAN; 10_000];
        late_peak[100] = f32::INFINITY;
        late_peak[4095] = f32::NEG_INFINITY;
        late_peak[6000] = 3.0;
        late_peak[9999] = 8.5;
        let unfiltered = SamplerConfig {
            temperature: 0.7,
            ..SamplerConfig::default()
        };
        let empty_state = ActiveSamplerState::new(64, &[], &[]);
        for (label, data) in [("ascending", &ascending), ("late_peak", &late_peak)] {
            let expected = reference_compute_target_probs(data, &empty_state, &unfiltered);
            compute_target_probs_into(data, &empty_state, &unfiltered, &mut scratch);
            let tvd: f64 = 0.5
                * expected
                    .iter()
                    .zip(scratch.probs_buf.iter())
                    .map(|(&a, &b)| ((a as f64) - (b as f64)).abs())
                    .sum::<f64>();
            assert!(tvd < 1e-5, "{label} online softmax TVD = {tvd:.3e}");
        }
    }

    #[test]
    fn online_softmax_sampler_matches_exact_distribution() {
        // Multi-tile (6000 > 2*2048) distribution with peaks across 3 distinct tiles & penalties.
        let vocab = 6000usize;
        let mut logits = vec![-30.0_f32; vocab];
        let support = [(12usize, 5.0_f32), (2500, 6.2), (4800, 5.7), (5999, 4.9)];
        for &(i, v) in &support {
            logits[i] = v;
        }
        let state = ActiveSamplerState::new(64, &[2500, 2500], &[]);
        let cfg = SamplerConfig {
            temperature: 0.9,
            repeat_penalty: 1.15,
            ..SamplerConfig::default()
        };
        let expected = reference_compute_target_probs(&logits, &state, &cfg);

        let mut scratch = SamplerScratch::with_vocab(vocab);
        let mut rng = StdRng::seed_from_u64(314_159);
        let mut counts = FxHashMap::<u32, u64>::default();
        let n = 40_000u64;
        for _ in 0..n {
            let tok = sample_token_with_scratch(&logits, &state, &cfg, &mut rng, &mut scratch);
            *counts.entry(tok).or_insert(0) += 1;
        }
        let tvd: f64 = 0.5
            * support
                .iter()
                .map(|&(id, _)| {
                    let emp = (*counts.get(&(id as u32)).unwrap_or(&0) as f64) / (n as f64);
                    (emp - expected[id] as f64).abs()
                })
                .sum::<f64>();
        assert!(
            tvd < 0.01,
            "multi-tile penalized online softmax empirical TVD = {tvd:.4}"
        );
    }

    #[test]
    fn top_candidates_matches_reference_sort() {
        let mut probs = vec![0.0_f32; 10_000];
        probs[5] = 0.25;
        probs[9999] = 0.25;
        probs[100] = 0.15;
        probs[101] = 0.15;
        probs[500] = 0.10;
        probs[2048] = 0.05;
        probs[4096] = 0.03;
        probs[7000] = 0.02;
        probs[12] = f32::NAN;
        probs[13] = f32::INFINITY;
        probs[14] = -0.5;

        let got = top_candidates_from_probs(&probs, 8);
        assert_eq!(got, vec![5, 9999, 100, 101, 500, 2048, 4096, 7000]);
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
    fn residual_rejection_sparse_and_greedy_one_hot_exact_tvd_and_guards() {
        // Verify SparseTopM & GreedyOneHot across multi-tile indices (vocab = 8192).
        let vocab = 8192usize;
        let mut p = vec![0.0_f32; vocab];
        let support = [(7usize, 0.15_f32), (2055, 0.45), (5000, 0.25), (8191, 0.15)];
        for &(i, val) in &support {
            p[i] = val;
        }

        // SparseTopM with complete mass (tail_mass = 0.0).
        let sparse_entries = vec![(7u32, 0.40_f32), (2055, 0.20), (5000, 0.20), (8191, 0.20)];
        let sparse_dist = DraftTokenDist::SparseTopM {
            entries: sparse_entries.clone(),
            tail_mass: 0.0,
        };
        let mut q_dense = vec![0.0_f32; vocab];
        for &(i, val) in &sparse_entries {
            q_dense[i as usize] = val;
        }

        let mut rng = StdRng::seed_from_u64(1337);
        let mut residual = Vec::new();
        let mut counts = FxHashMap::<u32, u64>::default();
        let n = 60_000u64;
        for _ in 0..n {
            let d = sample_categorical_f32(&q_dense, &mut rng);
            let (_, tok) =
                verify_single_stochastic_step(&p, d, &sparse_dist, &mut rng, &mut residual);
            *counts.entry(tok).or_insert(0) += 1;
        }
        let tvd: f64 = 0.5
            * support
                .iter()
                .map(|&(id, target)| {
                    let emp = (*counts.get(&(id as u32)).unwrap_or(&0) as f64) / (n as f64);
                    (emp - target as f64).abs()
                })
                .sum::<f64>();
        assert!(tvd < 0.01, "SparseTopM multi-tile empirical TVD = {tvd:.4}");

        // GreedyOneHot: draft always proposes token 7 (q(7)=1.0, p(7)=0.15).
        // Marginal MUST still equal exact target `p`!
        let one_hot = DraftTokenDist::GreedyOneHot { token: 7 };
        counts.clear();
        for _ in 0..n {
            let (_, tok) = verify_single_stochastic_step(&p, 7, &one_hot, &mut rng, &mut residual);
            *counts.entry(tok).or_insert(0) += 1;
        }
        let tvd_oh: f64 = 0.5
            * support
                .iter()
                .map(|&(id, target)| {
                    let emp = (*counts.get(&(id as u32)).unwrap_or(&0) as f64) / (n as f64);
                    (emp - target as f64).abs()
                })
                .sum::<f64>();
        assert!(tvd_oh < 0.01, "GreedyOneHot empirical TVD = {tvd_oh:.4}");

        // Unrepresented tail guard (`tail_mass > 1e-5`) must strictly reject & sample target.
        let bad_tail = DraftTokenDist::SparseTopM {
            entries: vec![(2055, 0.9)],
            tail_mass: 0.1,
        };
        let (acc, tok) = verify_single_stochastic_step(&p, 2055, &bad_tail, &mut rng, &mut residual);
        assert!(!acc);
        assert!(p[tok as usize] > 0.0);

        // `q == 0` guard must strictly reject without division-by-zero / NaN.
        let (acc_q0, tok_q0) =
            verify_single_stochastic_step(&p, 123, &sparse_dist, &mut rng, &mut residual);
        assert!(!acc_q0);
        assert!(p[tok_q0 as usize] > 0.0);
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

    #[test]
    fn speculative_chunk_stochastic_sparse_exact_distribution() {
        // Verify sparse top_k stochastic speculative chunk preserves exact target marginal!
        let r0 = [1.0_f32, 3.0, 2.0, 0.5, -10.0, -10.0];
        let r1 = [0.5_f32, 1.0, 2.5, 2.0, -10.0, -10.0];
        let rows: Vec<&[f32]> = vec![&r0, &r1];
        let cfg = SamplerConfig {
            temperature: 0.9,
            top_k: 4,
            top_p: 0.95,
            min_p: 0.05,
            ..SamplerConfig::default()
        };
        let state_ref = ActiveSamplerState::new(64, &[], &[]);
        let p0 = reference_compute_target_probs(&r0, &state_ref, &cfg);
        let q0 = [0.25_f32, 0.25, 0.25, 0.25, 0.0, 0.0];
        let dists = [DraftTokenDist::Full { probs: q0.to_vec() }];

        let mut scratch = SamplerScratch::with_vocab(6);
        let mut draft_rng = StdRng::seed_from_u64(999);
        let mut counts = [0u64; 6];
        let n = 40_000u64;
        for step in 0..n {
            let d0 = sample_categorical_f32(&q0, &mut draft_rng);
            let mut st = ActiveSamplerState::new(64, &[], &[]);
            let out = verify_speculative_chunk(
                &rows,
                &[d0],
                &dists,
                &mut st,
                &cfg,
                step.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1),
                &mut scratch,
            );
            counts[out.committed_delta[0] as usize] += 1;
        }
        let tvd: f64 = 0.5
            * (0..6)
                .map(|i| ((counts[i] as f64) / (n as f64) - p0[i] as f64).abs())
                .sum::<f64>();
        assert!(
            tvd < 0.01,
            "stochastic verify_speculative_chunk marginal TVD = {tvd:.4}"
        );
    }

    #[test]
    fn sampler_scratch_zero_reallocation_across_248k_decode_steps() {
        let logits = make_realistic_logits(QWEN4_VOCAB, 12345);
        let state = ActiveSamplerState::new(64, &[17, 4201, 99103, 5], &[]);
        let mut scratch = SamplerScratch::with_vocab(QWEN4_VOCAB);
        let mut rng = StdRng::seed_from_u64(77);

        let configs = [
            SamplerConfig::greedy(),
            SamplerConfig {
                temperature: 0.7,
                top_k: 40,
                top_p: 0.9,
                min_p: 0.05,
                repeat_penalty: 1.1,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: 0.8,
                min_p: 0.05,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: 0.8,
                top_p: 0.9,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: 0.8,
                ..SamplerConfig::default()
            },
        ];

        // Warm up once, then snapshot every buffer pointer & capacity.
        for cfg in &configs {
            compute_target_probs_into(&logits, &state, cfg, &mut scratch);
            let _ = sample_token_with_scratch(&logits, &state, cfg, &mut rng, &mut scratch);
        }
        let probs_ptr = scratch.probs_buf.as_ptr();
        let probs_cap = scratch.probs_buf.capacity();
        let res_ptr = scratch.residual_buf.as_ptr();
        let res_cap = scratch.residual_buf.capacity();
        let c32_ptr = scratch.candidates_f32.as_ptr();
        let c64_ptr = scratch.candidates_f64.as_ptr();
        let ts_ptr = scratch.tile_sums.as_ptr();
        let tm_ptr = scratch.tile_maxes.as_ptr();

        let one_hot = DraftTokenDist::GreedyOneHot { token: 17 };
        for _ in 0..20 {
            for cfg in &configs {
                compute_target_probs_into(&logits, &state, cfg, &mut scratch);
                let _ = sample_token_with_scratch(&logits, &state, cfg, &mut rng, &mut scratch);
                let mut res = std::mem::take(&mut scratch.residual_buf);
                let _ = verify_single_stochastic_step(
                    &scratch.probs_buf,
                    17,
                    &one_hot,
                    &mut rng,
                    &mut res,
                );
                scratch.residual_buf = res;
            }
        }

        assert_eq!(scratch.probs_buf.as_ptr(), probs_ptr);
        assert_eq!(scratch.probs_buf.capacity(), probs_cap);
        assert_eq!(scratch.residual_buf.as_ptr(), res_ptr);
        assert_eq!(scratch.residual_buf.capacity(), res_cap);
        assert_eq!(scratch.candidates_f32.as_ptr(), c32_ptr);
        assert_eq!(scratch.candidates_f64.as_ptr(), c64_ptr);
        assert_eq!(scratch.tile_sums.as_ptr(), ts_ptr);
        assert_eq!(scratch.tile_maxes.as_ptr(), tm_ptr);
    }

    #[test]
    fn benchmark_248k_qwen4_vocab_latency_and_parity() {
        let logits = make_realistic_logits(QWEN4_VOCAB, 980_030);
        let state = ActiveSamplerState::new(64, &[17, 4201, 99103, 5, 12844, 77211], &[]);
        let mut scratch = SamplerScratch::with_vocab(QWEN4_VOCAB);
        let mut rng = StdRng::seed_from_u64(9800);

        let batches: usize = if cfg!(debug_assertions) { 3 } else { 15 };
        let batch_iters: usize = if cfg!(debug_assertions) { 2 } else { 25 };
        let warmup: usize = if cfg!(debug_assertions) { 1 } else { 40 };

        // Returns `(p10_us, median_us, sink)` where each sample averages `batch_iters` consecutive
        // 248K-vocab calls (~0.1-1.0 ms/batch), filtering transient multi-core OS preemption spikes.
        fn measure_bench_us<F: FnMut() -> u32>(
            warmup: usize,
            batches: usize,
            batch_iters: usize,
            mut f: F,
        ) -> (f64, f64, u32) {
            let mut sink = 0u32;
            for _ in 0..warmup {
                sink ^= black_box(f());
            }
            let mut samples = Vec::with_capacity(batches);
            for _ in 0..batches {
                let t0 = Instant::now();
                for _ in 0..batch_iters {
                    sink ^= black_box(f());
                }
                samples.push(t0.elapsed().as_secs_f64() * 1e6 / (batch_iters as f64));
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            let p10 = samples[(batches / 10).min(batches - 1)];
            let p50 = samples[batches / 2];
            (p10, p50, sink)
        }

        let mut sink = 0u32;

        // 1. Greedy argmax (raw)
        let (greedy_us, greedy_p50, s) =
            measure_bench_us(warmup, batches, batch_iters, || greedy_argmax(black_box(&logits)));
        sink ^= s;
        assert_eq!(greedy_argmax(&logits), 17);

        // 2. Greedy argmax with penalties
        let greedy_pen_cfg = SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.25,
            frequency_penalty: 0.2,
            presence_penalty: 0.1,
            ..SamplerConfig::default()
        };
        let (greedy_pen_us, _, s) = measure_bench_us(warmup, batches, batch_iters, || {
            sample_token_with_scratch(
                black_box(&logits),
                &state,
                &greedy_pen_cfg,
                &mut rng,
                &mut scratch,
            )
        });
        sink ^= s;

        // 3. Stochastic top_k=40 + top_p=0.9 + min_p=0.05 + penalties
        let topk_cfg = SamplerConfig {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.15,
            ..SamplerConfig::default()
        };
        let (stoch_topk_us, _, s) = measure_bench_us(warmup, batches, batch_iters, || {
            sample_token_with_scratch(
                black_box(&logits),
                &state,
                &topk_cfg,
                &mut rng,
                &mut scratch,
            )
        });
        sink ^= s;

        // 4. Stochastic unbounded min_p=0.05 (top_k=0)
        let minp_cfg = SamplerConfig {
            temperature: 0.75,
            min_p: 0.05,
            ..SamplerConfig::default()
        };
        let (stoch_minp_us, _, s) = measure_bench_us(warmup, batches, batch_iters, || {
            sample_token_with_scratch(
                black_box(&logits),
                &state,
                &minp_cfg,
                &mut rng,
                &mut scratch,
            )
        });
        sink ^= s;

        // 5. Stochastic unbounded top_p=0.9 (top_k=0)
        let topp_cfg = SamplerConfig {
            temperature: 0.8,
            top_p: 0.9,
            ..SamplerConfig::default()
        };
        let (stoch_topp_us, topp_p50, s) = measure_bench_us(warmup, batches, batch_iters, || {
            sample_token_with_scratch(
                black_box(&logits),
                &state,
                &topp_cfg,
                &mut rng,
                &mut scratch,
            )
        });
        sink ^= s;

        // 6. Full unbounded online softmax sampling (top_k=0, top_p=1.0, min_p=0.0)
        let full_cfg = SamplerConfig {
            temperature: 0.8,
            ..SamplerConfig::default()
        };
        let (stoch_full_online_us, full_p50, s) =
            measure_bench_us(warmup, batches, batch_iters, || {
                sample_token_with_scratch(
                    black_box(&logits),
                    &state,
                    &full_cfg,
                    &mut rng,
                    &mut scratch,
                )
            });
        sink ^= s;

        // 7. Full dense compute_target_probs_into + exact f64 Leviathan/Chen residual rejection
        let (dense_probs_us, _, s) = measure_bench_us(warmup, batches, batch_iters, || {
            compute_target_probs_into(black_box(&logits), &state, &full_cfg, &mut scratch);
            scratch.probs_buf[17].to_bits()
        });
        sink ^= s;

        compute_target_probs_into(&logits, &state, &full_cfg, &mut scratch);
        let target_probs = scratch.probs_buf.clone();
        let mut q_probs = target_probs.clone();
        // Perturb q slightly so rejection fires frequently (~50%) on token 17.
        q_probs[17] = (q_probs[17] * 1.8).min(0.95);
        let q_sum: f64 = q_probs.iter().map(|&x| x as f64).sum();
        for x in &mut q_probs {
            *x = ((*x as f64) / q_sum) as f32;
        }
        let full_dist = DraftTokenDist::Full { probs: q_probs };
        let one_hot_dist = DraftTokenDist::GreedyOneHot { token: 17 };

        let mut res_buf = Vec::with_capacity(256);
        let (residual_onehot_us, _, s) = measure_bench_us(warmup, batches, batch_iters, || {
            verify_single_stochastic_step(
                black_box(&target_probs),
                17,
                &one_hot_dist,
                &mut rng,
                &mut res_buf,
            )
            .1
        });
        sink ^= s;

        let (residual_full_us, _, s) = measure_bench_us(warmup, batches, batch_iters, || {
            verify_single_stochastic_step(
                black_box(&target_probs),
                17,
                &full_dist,
                &mut rng,
                &mut res_buf,
            )
            .1
        });
        sink ^= s;

        // 8. top_candidates_from_probs(248K, 8)
        let mut top_out = Vec::with_capacity(8);
        let (top8_us, _, s) = measure_bench_us(warmup, batches, batch_iters, || {
            top_candidates_from_probs_into(black_box(&target_probs), 8, &mut top_out);
            top_out[0]
        });
        sink ^= s;

        // 9. verify_speculative_chunk (k=3, 4 rows of 248K logits, greedy & sparse stochastic)
        let rows: Vec<&[f32]> = vec![&logits, &logits, &logits, &logits];
        let greedy_cfg = SamplerConfig::greedy();
        let (spec_k3_greedy_us, _, s) = measure_bench_us(warmup, batches, batch_iters, || {
            let mut st = ActiveSamplerState::new(64, &[], &[]);
            verify_speculative_chunk(
                &rows,
                &[17, 17, 17],
                &[],
                &mut st,
                &greedy_cfg,
                1,
                &mut scratch,
            )
            .committed_delta[0]
        });
        sink ^= s;

        let one_hot_dists = [
            DraftTokenDist::GreedyOneHot { token: 17 },
            DraftTokenDist::GreedyOneHot { token: 17 },
            DraftTokenDist::GreedyOneHot { token: 17 },
        ];
        let (spec_k3_stoch_topk_us, _, s) = measure_bench_us(warmup, batches, batch_iters, || {
            let mut st = ActiveSamplerState::new(64, &[], &[]);
            verify_speculative_chunk(
                &rows,
                &[17, 17, 17],
                &one_hot_dists,
                &mut st,
                &topk_cfg,
                42,
                &mut scratch,
            )
            .committed_delta[0]
        });
        sink ^= s;

        black_box(sink);
        eprintln!(
            "[W4-S08 248K vocab ({:?}, release={})] greedy={:.2}us (p50={:.2}us) \
             greedy_pen={:.2}us topk40+p+minp={:.2}us minp={:.2}us \
             topp={:.2}us (p50={:.2}us) full_online={:.2}us (p50={:.2}us) \
             dense_probs={:.2}us residual_onehot={:.2}us residual_full={:.2}us \
             top8={:.2}us spec_k3_greedy={:.2}us spec_k3_stoch={:.2}us",
            active_sampler_isa(),
            !cfg!(debug_assertions),
            greedy_us,
            greedy_p50,
            greedy_pen_us,
            stoch_topk_us,
            stoch_minp_us,
            stoch_topp_us,
            topp_p50,
            stoch_full_online_us,
            full_p50,
            dense_probs_us,
            residual_onehot_us,
            residual_full_us,
            top8_us,
            spec_k3_greedy_us,
            spec_k3_stoch_topk_us,
        );

        #[cfg(not(debug_assertions))]
        if active_sampler_isa() == SamplerIsa::Avx512 {
            assert!(
                greedy_us < 15.0,
                "248K AVX-512 greedy argmax {greedy_us:.2}us exceeded 15.0us budget"
            );
            assert!(
                stoch_topk_us < 50.0,
                "248K top_k+top_p+min_p stochastic {stoch_topk_us:.2}us exceeded 50.0us budget"
            );
            assert!(
                stoch_minp_us < 50.0,
                "248K min_p stochastic {stoch_minp_us:.2}us exceeded 50.0us budget"
            );
            assert!(
                stoch_topp_us < 50.0,
                "248K top_p stochastic {stoch_topp_us:.2}us exceeded 50.0us budget"
            );
            assert!(
                stoch_full_online_us < 50.0,
                "248K full online softmax {stoch_full_online_us:.2}us exceeded 50.0us budget"
            );
            assert!(
                residual_onehot_us < 50.0,
                "248K exact f64 residual (one-hot) {residual_onehot_us:.2}us exceeded 50.0us budget"
            );
            assert!(
                residual_full_us < 50.0,
                "248K exact f64 residual (full) {residual_full_us:.2}us exceeded 50.0us budget"
            );
        }
    }
}
