use crate::cluster::netcode::state::{DraftChain, PrefixCommitmentHash};
use rustc_hash::FxHashMap;
use std::collections::VecDeque;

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

/// Bounded Saguaro geometric fan-out `PreSpecCache` keyed by `PrefixCommitmentHash`.
///
/// Stores asynchronously pre-speculated draft chains computed by Elastic Helpers while the
/// Backbone is busy verifying the current batch, turning LAN/Wi-Fi RTT into ~0 ms exposed wait
/// whenever verification lands on a cached continuation prefix.
pub struct PreSpecCache {
    capacity: usize,
    entries: FxHashMap<PrefixCommitmentHash, DraftChain>,
    fifo_order: VecDeque<PrefixCommitmentHash>,
    hits: u64,
    misses: u64,
}

impl PreSpecCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(8),
            entries: FxHashMap::default(),
            fifo_order: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn insert(&mut self, chain: DraftChain) {
        let key = chain.prefix_hash;
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.entries.entry(key) {
            e.insert(chain);
            return;
        }
        while self.entries.len() >= self.capacity {
            if let Some(oldest) = self.fifo_order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        self.fifo_order.push_back(key);
        self.entries.insert(key, chain);
    }

    pub fn take(&mut self, key: &PrefixCommitmentHash) -> Option<DraftChain> {
        if let Some(chain) = self.entries.remove(key) {
            self.hits += 1;
            Some(chain)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Removes and returns a cached entry (counting a hit) WITHOUT incrementing `misses` on absence.
    pub fn take_if_present(&mut self, key: &PrefixCommitmentHash) -> Option<DraftChain> {
        if let Some(chain) = self.entries.remove(key) {
            self.hits += 1;
            Some(chain)
        } else {
            None
        }
    }

    pub fn record_miss(&mut self) {
        self.misses += 1;
    }

    pub fn peek(&self, key: &PrefixCommitmentHash) -> Option<&DraftChain> {
        self.entries.get(key)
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
        Self::new(256)
    }
}

/// Builds a prioritized Saguaro geometric fan-out continuation plan across `helper_count`
/// Elastic Helpers (PipeSpec multi-helper branch partitioning).
///
/// Prioritizes:
/// 1. Full-acceptance continuations (`committed + active_draft + [bonus_candidate_i]`)
/// 2. Likely partial-acceptance reject continuations (`committed + active_draft[..j] + [alt_token]`)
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

    let mut targets: Vec<PreSpecTarget> = Vec::with_capacity(fanout_budget);
    let mut seen = rustc_hash::FxHashSet::default();

    // 1. Full-acceptance continuations (highest probability under alpha >= 0.6)
    let full_prefix_base: Vec<u32> = committed_prefix
        .iter()
        .chain(active_draft.iter())
        .copied()
        .collect();
    for &bonus_tok in predicted_bonus_candidates {
        if targets.len() >= fanout_budget {
            break;
        }
        let hash = PrefixCommitmentHash::compute_with_next(&full_prefix_base, bonus_tok);
        if seen.insert(hash) {
            let mut prefix_tokens = full_prefix_base.clone();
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

    // 2. Geometric partial-acceptance reject continuations (from deepest position down to 0)
    for pos in (0..active_draft.len()).rev() {
        if targets.len() >= fanout_budget {
            break;
        }
        let Some(alts) = alt_tokens_per_pos.get(pos) else {
            continue;
        };
        let mut partial_base = Vec::with_capacity(committed_prefix.len() + pos + 1);
        partial_base.extend_from_slice(committed_prefix);
        partial_base.extend_from_slice(&active_draft[..pos]);
        for &alt_tok in alts {
            if targets.len() >= fanout_budget {
                break;
            }
            if alt_tok == active_draft[pos] {
                continue;
            }
            let hash = PrefixCommitmentHash::compute_with_next(&partial_base, alt_tok);
            if seen.insert(hash) {
                let mut prefix_tokens = partial_base.clone();
                prefix_tokens.push(alt_tok);
                let rank = targets.len();
                targets.push(PreSpecTarget {
                    prefix_hash: hash,
                    prefix_tokens,
                    priority_rank: rank,
                    branch_kind: PreSpecBranchKind::PartialAcceptRejectAlt,
                });
            }
        }
    }

    // Partition branches round-robin across available Elastic Helpers.
    targets
        .into_iter()
        .enumerate()
        .map(|(idx, target)| (idx % helper_count, target))
        .collect()
}
