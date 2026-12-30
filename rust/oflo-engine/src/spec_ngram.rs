//! Zero-VRAM edit-pattern & prompt-lookup N-gram speculative drafter (`spec_ngram`).
//!
//! Critical for crossing `>= 2.0x` losslessly on oversized dense models (`32B/70B` spilling
//! to DDR5) where an extra GPU draft model would steal VRAM from the hot backbone cache.
//! Matches the longest recent suffix (`n = max_n..=min_n`) in the prompt + generated stream
//! and proposes `k` deterministic greedy continuation tokens with `GreedyOneHot` distributions
//! verified losslessly in a single batched Tensor Core forward pass.

use crate::sampler::DraftTokenDist;
use rustc_hash::FxHashMap;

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
            max_n: 5,
            max_draft_tokens: 4,
            max_scan_window: 8192,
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

/// Zero-VRAM prompt + output N-gram lookup drafter with rolling hash index for sub-microsecond
/// repeated code/JSON/edit-pattern drafting.
pub struct NgramDrafter {
    cfg: NgramConfig,
    /// Maps `(n, fnv_hash_of_n_gram)` -> most recent end index (exclusive) in the token stream.
    index: FxHashMap<(u8, u64), usize>,
    indexed_len: usize,
}

impl NgramDrafter {
    pub fn new(cfg: NgramConfig) -> Self {
        Self {
            cfg,
            index: FxHashMap::default(),
            indexed_len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.index.clear();
        self.indexed_len = 0;
    }

    #[inline]
    fn hash_slice(tokens: &[u32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &t in tokens {
            h ^= t as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Incrementally updates the suffix index for newly appended tokens (excluding the final
    /// `1` token so a suffix never matches itself trivially).
    pub fn ingest(&mut self, history: &[u32]) {
        if history.len() < self.indexed_len {
            self.reset();
        }
        if history.len() <= self.cfg.min_n {
            return;
        }
        // Index positions whose continuation (at `end`) already exists in `history`.
        let max_end = history.len() - 1;
        let start_end = self.indexed_len.max(self.cfg.min_n);
        for end in start_end..=max_end {
            let max_n = self.cfg.max_n.min(end);
            for n in self.cfg.min_n..=max_n {
                let h = Self::hash_slice(&history[end - n..end]);
                self.index.insert((n as u8, h), end);
            }
        }
        self.indexed_len = max_end;
    }

    /// Proposes up to `k` draft tokens matching the longest suffix of `history`.
    pub fn propose(&mut self, history: &[u32], k: usize) -> Option<NgramProposal> {
        let want = k.min(self.cfg.max_draft_tokens);
        if want == 0 || history.len() < self.cfg.min_n + 1 {
            return None;
        }
        self.ingest(history);

        let len = history.len();
        let max_n = self.cfg.max_n.min(len - 1);
        for n in (self.cfg.min_n..=max_n).rev() {
            let suffix = &history[len - n..len];
            let h = Self::hash_slice(suffix);
            if let Some(&match_end) = self.index.get(&(n as u8, h)) {
                // Guard against hash collision and self-overlap.
                if match_end >= n
                    && match_end < len
                    && &history[match_end - n..match_end] == suffix
                {
                    let avail = (len - match_end).min(want);
                    if avail > 0 {
                        let tokens = history[match_end..match_end + avail].to_vec();
                        let dists = tokens
                            .iter()
                            .map(|&t| DraftTokenDist::GreedyOneHot { token: t })
                            .collect();
                        return Some(NgramProposal {
                            tokens,
                            dists,
                            matched_n: n,
                        });
                    }
                }
            }
        }

        // Bounded linear fallback for exact match in the recent scan window (catches earlier
        // occurrences overwritten in the single-slot hash map).
        let window_start = len.saturating_sub(self.cfg.max_scan_window);
        for n in (self.cfg.min_n..=max_n).rev() {
            let suffix = &history[len - n..len];
            let search_end = len - n;
            if search_end <= window_start {
                continue;
            }
            for pos in (window_start..search_end).rev() {
                if &history[pos..pos + n] == suffix {
                    let match_end = pos + n;
                    let avail = (len - match_end).min(want);
                    if avail > 0 {
                        let tokens = history[match_end..match_end + avail].to_vec();
                        let dists = tokens
                            .iter()
                            .map(|&t| DraftTokenDist::GreedyOneHot { token: t })
                            .collect();
                        return Some(NgramProposal {
                            tokens,
                            dists,
                            matched_n: n,
                        });
                    }
                }
            }
        }

        None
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
    fn returns_none_when_no_suffix_matches() {
        let mut drafter = NgramDrafter::new(NgramConfig::default());
        let history = vec![1, 2, 3, 4, 5, 6, 7, 8];
        assert!(drafter.propose(&history, 4).is_none());
    }
}
