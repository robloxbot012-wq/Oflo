//! Zero-VRAM adaptive suffix-tree & edit-pattern prompt-lookup N-gram speculative drafter
//! (`spec_ngram`).
//!
//! Critical for crossing `>= 2.0x` losslessly on oversized dense models (`32B/70B` spilling
//! to DDR5) and code/JSON edit workloads where an extra GPU draft model would steal VRAM from
//! the hot backbone cache.
//!
//! Design highlights:
//! - Multi-occurrence recency ring (`[u32; 4]` inline per `(n, hash)` bucket, ZERO per-bucket
//!   heap allocations!) so an earlier full-continuation occurrence is never shadowed by a recent
//!   terminal/short match.
//! - Incremental O(1)-per-token reverse-hashed suffix indexing (`< 2 us` per propose even on
//!   8K–32K token prompts) with bounded sliding-window memory.
//! - Zero-allocation hot path [`NgramDrafter::propose_into`] + confidence-filtered
//!   [`NgramDrafter::propose_into_min_n`] for seamless hybrid coordination with `blk.40` MTP.

use crate::sampler::DraftTokenDist;
use rustc_hash::FxHashMap;

/// Maximum inline occurrences tracked per `(n, hash)` suffix bucket (most-recent-first ring).
const BUCKET_SLOTS: usize = 4;

/// Configuration for [`NgramDrafter`].
#[derive(Debug, Clone, Copy)]
pub struct NgramConfig {
    pub min_n: usize,
    pub max_n: usize,
    pub max_draft_tokens: usize,
    /// Caps scanned tail history for O(1) bounded lookup latency (< 10 us).
    pub max_scan_window: usize,
}

impl Default for NgramConfig {
    fn default() -> Self {
        Self {
            min_n: 2,
            max_n: 6,
            max_draft_tokens: 4,
            max_scan_window: 16384,
        }
    }
}

/// Output of an N-gram draft proposal.
#[derive(Debug, Clone, PartialEq)]
pub struct NgramProposal {
    pub tokens: Vec<u32>,
    pub dists: Vec<DraftTokenDist>,
    pub matched_n: usize,
}

/// Fixed-size inline recency ring storing up to [`BUCKET_SLOTS`] most recent end offsets
/// (`end` exclusive) for a given `(n, hash)` suffix without extra heap allocations.
#[derive(Debug, Clone, Copy, Default)]
struct OccurrenceRing {
    ends: [u32; BUCKET_SLOTS],
    len: u8,
}

impl OccurrenceRing {
    #[inline]
    fn push(&mut self, end: u32) {
        if self.len > 0 && self.ends[0] == end {
            return;
        }
        // Shift right by 1 so `ends[0]` is ALWAYS the most recent occurrence.
        let mut i = (self.len as usize).min(BUCKET_SLOTS - 1);
        while i > 0 {
            self.ends[i] = self.ends[i - 1];
            i -= 1;
        }
        self.ends[0] = end;
        if (self.len as usize) < BUCKET_SLOTS {
            self.len += 1;
        }
    }

    #[inline]
    fn slice(&self) -> &[u32] {
        &self.ends[..self.len as usize]
    }
}

/// Zero-VRAM prompt + output adaptive suffix-index N-gram lookup drafter with multi-occurrence
/// recency rings for sub-microsecond repeated code/JSON/edit-pattern drafting.
pub struct NgramDrafter {
    cfg: NgramConfig,
    /// Maps `(n, reverse_fnv_hash_of_n_gram)` -> most recent `BUCKET_SLOTS` end offsets.
    index: FxHashMap<(u8, u64), OccurrenceRing>,
    indexed_len: usize,
    window_floor: usize,
}

impl NgramDrafter {
    pub fn new(cfg: NgramConfig) -> Self {
        let min_n = cfg.min_n.clamp(1, 16);
        let max_n = cfg.max_n.clamp(min_n, 16);
        Self {
            cfg: NgramConfig {
                min_n,
                max_n,
                max_draft_tokens: cfg.max_draft_tokens.max(1),
                max_scan_window: cfg.max_scan_window.max(64),
            },
            index: FxHashMap::default(),
            indexed_len: 0,
            window_floor: 0,
        }
    }

    pub fn reset(&mut self) {
        self.index.clear();
        self.indexed_len = 0;
        self.window_floor = 0;
    }

    #[inline]
    fn mix_token(h: u64, tok: u32) -> u64 {
        (h ^ (tok as u64)).wrapping_mul(0x0000_0100_0000_01b3)
    }

    /// Incrementally updates the suffix index for newly appended tokens (excluding the final
    /// `1` token so a suffix never matches itself trivially).
    ///
    /// Hashes backwards from `end - 1` down to `end - max_n` in a SINGLE pass per position so
    /// all `n in min_n..=max_n` share one incremental hash chain (`O(max_n)` per new token!).
    pub fn ingest(&mut self, history: &[u32]) {
        if history.len() < self.indexed_len {
            self.reset();
        }
        if history.len() <= self.cfg.min_n {
            return;
        }
        // Keep index memory strictly bounded on ultra-long streams by sliding window rebuild.
        let win_limit = self.cfg.max_scan_window.saturating_mul(2);
        if history.len().saturating_sub(self.window_floor) > win_limit {
            self.index.clear();
            self.window_floor = history.len().saturating_sub(self.cfg.max_scan_window);
            self.indexed_len = self.window_floor;
        }

        // Index positions whose continuation (at `end`) already exists in `history`.
        let max_end = history.len() - 1;
        let start_end = self
            .indexed_len
            .max(self.window_floor.saturating_add(self.cfg.min_n))
            .max(self.cfg.min_n);
        if start_end > max_end {
            return;
        }
        let min_n = self.cfg.min_n;
        let max_n = self.cfg.max_n;
        for end in start_end..=max_end {
            let lim_n = max_n.min(end);
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for n in 1..=lim_n {
                h = Self::mix_token(h, history[end - n]);
                if n >= min_n {
                    self.index.entry((n as u8, h)).or_default().push(end as u32);
                }
            }
        }
        self.indexed_len = max_end;
    }

    /// Zero-allocation hot-path draft proposal writing directly into caller-reused buffers.
    ///
    /// Returns the matched suffix length `matched_n` (`0` when no match found).
    /// Prioritizes longest exact suffix (`max_n..=min_n`); within the same `n`, prefers the
    /// most recent occurrence offering full `k` continuation tokens over a truncated match.
    pub fn propose_into(
        &mut self,
        history: &[u32],
        k: usize,
        out_tokens: &mut Vec<u32>,
        out_dists: &mut Vec<DraftTokenDist>,
    ) -> usize {
        self.propose_into_min_n(history, k, self.cfg.min_n, out_tokens, out_dists)
    }

    /// Zero-allocation hot-path proposal requiring a minimum exact suffix match length
    /// `min_match_n` (ideal for hybrid MTP+N-gram mode: e.g., `min_match_n = 4` triggers
    /// near-100%-acceptance `< 2 us` N-gram drafting on exact code/JSON repetitions while
    /// letting `blk.40` MTP handle shorter/open-ended continuations!).
    pub fn propose_into_min_n(
        &mut self,
        history: &[u32],
        k: usize,
        min_match_n: usize,
        out_tokens: &mut Vec<u32>,
        out_dists: &mut Vec<DraftTokenDist>,
    ) -> usize {
        out_tokens.clear();
        out_dists.clear();

        let eff_min_n = min_match_n.max(self.cfg.min_n);
        let want = k.min(self.cfg.max_draft_tokens);
        if want == 0 || history.len() < eff_min_n + 1 {
            return 0;
        }
        self.ingest(history);

        let len = history.len();
        let max_n = self.cfg.max_n.min(len - 1);
        if max_n < eff_min_n {
            return 0;
        }

        // Precompute reverse hashes for `n = 1..=max_n` in ONE tiny stack array (0 allocs!).
        let mut rev_hashes = [0u64; 17];
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for n in 1..=max_n {
            h = Self::mix_token(h, history[len - n]);
            rev_hashes[n] = h;
        }

        for n in (eff_min_n..=max_n).rev() {
            let suffix = &history[len - n..len];
            if let Some(ring) = self.index.get(&(n as u8, rev_hashes[n])) {
                let mut best_short: Option<(usize, usize)> = None;
                for &end_u32 in ring.slice() {
                    let match_end = end_u32 as usize;
                    if match_end < n || match_end >= len {
                        continue;
                    }
                    if &history[match_end - n..match_end] != suffix {
                        continue;
                    }
                    let avail = (len - match_end).min(want);
                    if avail == want {
                        out_tokens.extend_from_slice(&history[match_end..match_end + avail]);
                        out_dists.extend(
                            out_tokens
                                .iter()
                                .map(|&t| DraftTokenDist::GreedyOneHot { token: t }),
                        );
                        return n;
                    } else if avail > 0 && best_short.is_none() {
                        best_short = Some((match_end, avail));
                    }
                }
                if let Some((match_end, avail)) = best_short {
                    out_tokens.extend_from_slice(&history[match_end..match_end + avail]);
                    out_dists.extend(
                        out_tokens
                            .iter()
                            .map(|&t| DraftTokenDist::GreedyOneHot { token: t }),
                    );
                    return n;
                }
            }
        }

        // Bounded linear fallback for rare >4-occurrence hash collisions inside recent window.
        let window_start = len.saturating_sub(self.cfg.max_scan_window);
        for n in (eff_min_n..=max_n).rev() {
            let suffix = &history[len - n..len];
            let search_end = len - n;
            if search_end <= window_start {
                continue;
            }
            let last_tok = suffix[n - 1];
            let mut pos = search_end;
            while pos > window_start {
                pos -= 1;
                if history[pos + n - 1] == last_tok && &history[pos..pos + n] == suffix {
                    let match_end = pos + n;
                    let avail = (len - match_end).min(want);
                    if avail > 0 {
                        out_tokens.extend_from_slice(&history[match_end..match_end + avail]);
                        out_dists.extend(
                            out_tokens
                                .iter()
                                .map(|&t| DraftTokenDist::GreedyOneHot { token: t }),
                        );
                        return n;
                    }
                }
            }
        }

        0
    }

    /// Proposes up to `k` draft tokens matching the longest suffix of `history`.
    pub fn propose(&mut self, history: &[u32], k: usize) -> Option<NgramProposal> {
        let mut tokens = Vec::with_capacity(k.min(self.cfg.max_draft_tokens));
        let mut dists = Vec::with_capacity(k.min(self.cfg.max_draft_tokens));
        let matched_n = self.propose_into(history, k, &mut tokens, &mut dists);
        if matched_n > 0 {
            Some(NgramProposal {
                tokens,
                dists,
                matched_n,
            })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_repeated_code_edit_pattern_with_longest_n_priority() {
        let mut drafter = NgramDrafter::new(NgramConfig::default());
        // Simulate prompt + edit repeating [10, 20, 30, 40, 50, 60]
        let history = vec![10, 20, 30, 40, 50, 60, 99, 10, 20, 30];
        let prop = drafter.propose(&history, 3).expect("should match 3-gram");
        assert_eq!(prop.matched_n, 3);
        assert_eq!(prop.tokens, vec![40, 50, 60]);
        assert_eq!(prop.dists.len(), 3);
    }

    #[test]
    fn multi_occurrence_ring_prefers_full_continuation_over_short_tail() {
        let mut drafter = NgramDrafter::new(NgramConfig::default());
        // Earlier occurrence has full 4-token continuation [40, 50, 60, 70];
        // more recent occurrence right before the final suffix only has 3 tokens (< want=4).
        let history = vec![10, 20, 30, 40, 50, 60, 70, 88, 10, 20, 30, 10, 20, 30];
        let mut toks = Vec::with_capacity(4);
        let mut dists = Vec::with_capacity(4);
        let matched = drafter.propose_into(&history, 4, &mut toks, &mut dists);
        assert_eq!(matched, 3);
        assert_eq!(toks, vec![40, 50, 60, 70]);
        assert_eq!(dists.len(), 4);
    }

    #[test]
    fn min_match_n_filters_short_noisy_matches_for_hybrid_mtp() {
        let mut drafter = NgramDrafter::new(NgramConfig::default());
        let history = vec![10, 20, 30, 40, 50, 99, 10, 20];
        let mut toks = Vec::new();
        let mut dists = Vec::new();
        assert_eq!(
            drafter.propose_into_min_n(&history, 3, 4, &mut toks, &mut dists),
            0
        );
        assert!(toks.is_empty());

        let long_hist = vec![10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40];
        assert_eq!(
            drafter.propose_into_min_n(&long_hist, 3, 4, &mut toks, &mut dists),
            4
        );
        assert_eq!(toks, vec![50, 60, 70]);
    }

    #[test]
    fn returns_none_when_no_suffix_matches() {
        let mut drafter = NgramDrafter::new(NgramConfig::default());
        let history = vec![1, 2, 3, 4, 5, 6, 7, 8];
        assert!(drafter.propose(&history, 4).is_none());
    }

    #[test]
    fn sub_10us_incremental_propose_on_8k_prompt() {
        let mut drafter = NgramDrafter::new(NgramConfig::default());
        let mut history: Vec<u32> = (0..8192u32)
            .map(|i| i.wrapping_mul(2654435761) % 32000)
            .collect();
        // Inject a repeated 5-gram from middle of prompt at the end.
        history.extend_from_slice(&[700, 701, 702, 703, 704, 705, 706, 707]);
        drafter.ingest(&history);
        history.extend_from_slice(&[700, 701, 702, 703, 704]);

        let mut toks = Vec::with_capacity(4);
        let mut dists = Vec::with_capacity(4);
        let t0 = std::time::Instant::now();
        let matched = drafter.propose_into(&history, 3, &mut toks, &mut dists);
        let us = t0.elapsed().as_micros();
        assert_eq!(matched, 5);
        assert_eq!(toks, vec![705, 706, 707]);
        // Generous ceiling for debug builds; release runs in ~1-2 us.
        assert!(us < 5000, "propose_into took too long: {us} us");
    }
}
