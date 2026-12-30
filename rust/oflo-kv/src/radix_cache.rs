//! Lock-Free Radix Prefix Tree sharing both 16-token KV pages AND Gated DeltaNet SSM
//! checkpoints across concurrent inference slots for `> 85%` warm-turn TTFT reduction.
//!
//! **Concurrency Design (Zero Locks on Lookup):**
//! - Fixed-capacity arena of [`RadixNode`] entries aligned to 16-token KV page blocks.
//! - Lock-free open-addressed edge index table `(parent_idx, chunk_hash) -> node_idx`.
//! - ABA-safe Dekker `SeqCst` pin protocol between readers (`match_prefix`) and LRU leaf
//!   eviction (`evict_lru_leaves`), plus exact 16-token verification eliminating hash-collision
//!   false positives.

use crate::paged_pool::{PageId, KV_PAGE_TOKENS};
use crate::ssm_snapshot::{SsmCheckpointId, SsmSlotId};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};

const STATE_EMPTY: u32 = 0;
const STATE_INSERTING: u32 = 1;
const STATE_LIVE: u32 = 2;
const STATE_EVICTING: u32 = 3;

const EDGE_EMPTY: u64 = 0;
const EDGE_TOMBSTONE: u64 = u64::MAX;

/// Handle to a pinned node in [`RadixPrefixTree`]; must be passed back to
/// [`RadixPrefixTree::release_match`] once pages are attached or discarded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadixNodeHandle {
    pub index: u32,
    pub generation: u32,
}

/// Deepest matched DeltaNet SSM checkpoint along a radix prefix match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadixSsmHit {
    pub token_offset: usize,
    pub checkpoint_id: SsmCheckpointId,
}

/// Result of a lock-free prefix lookup in [`RadixPrefixTree`].
#[derive(Debug, Clone)]
pub struct PrefixMatch {
    pub matched_pages: Vec<PageId>,
    pub matched_kv_tokens: usize,
    pub ssm_checkpoint: Option<RadixSsmHit>,
    pub pinned_nodes: Vec<RadixNodeHandle>,
}

impl PrefixMatch {
    /// Returns the number of prompt tokens whose prefill can be skipped cleanly.
    ///
    /// For pure Attention models (`requires_ssm == false`), every matched KV page is reusable.
    /// For hybrid Gated DeltaNet SSM models (`requires_ssm == true`, e.g. `qwen4exp`),
    /// prefix reuse stops at the deepest node carrying an exact [`SsmCheckpointId`].
    #[inline]
    pub fn reusable_prefix_tokens(&self, requires_ssm: bool) -> usize {
        if requires_ssm {
            self.ssm_checkpoint.map_or(0, |h| h.token_offset)
        } else {
            self.matched_kv_tokens
        }
    }

    /// Fraction of `prompt_len` tokens skipped (`0.0..=1.0`), directly approximating warm-turn
    /// TTFT reduction.
    #[inline]
    pub fn ttft_reduction_ratio(&self, prompt_len: usize, requires_ssm: bool) -> f64 {
        if prompt_len == 0 {
            return 0.0;
        }
        let reusable = self.reusable_prefix_tokens(requires_ssm).min(prompt_len);
        reusable as f64 / prompt_len as f64
    }
}

/// Resources released when a leaf node is evicted from [`RadixPrefixTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictedRadixEntry {
    pub page_id: PageId,
    pub ssm_checkpoint: Option<SsmCheckpointId>,
}

/// Live radix cache statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadixStats {
    pub capacity_nodes: usize,
    pub live_nodes: u64,
    pub total_lookups: u64,
    pub total_matched_pages: u64,
    pub total_evictions: u64,
}

#[inline]
const fn pack_state_gen(generation: u32, state: u32) -> u64 {
    ((generation as u64) << 32) | (state as u64)
}

#[inline]
const fn unpack_state_gen(v: u64) -> (u32, u32) {
    ((v >> 32) as u32, v as u32)
}

#[inline]
const fn pack_ssm_slot(slot: SsmSlotId) -> u64 {
    (1u64 << 63) | (((slot.generation & 0x7FFF_FFFF) as u64) << 32) | (slot.index as u64)
}

#[inline]
const fn unpack_ssm_slot(v: u64) -> Option<SsmSlotId> {
    if (v & (1u64 << 63)) == 0 {
        None
    } else {
        let gen = ((v >> 32) & 0x7FFF_FFFF) as u32;
        let idx = v as u32;
        Some(SsmSlotId {
            index: idx,
            generation: gen,
        })
    }
}

#[inline]
fn hash_chunk(chunk: &[i32; KV_PAGE_TOKENS]) -> u64 {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
    for &tok in chunk {
        h ^= (tok as u32) as u64;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
    }
    if h == 0 {
        1
    } else {
        h
    }
}

#[inline]
fn hash_prefix_step(parent_hash: u64, chunk_hash: u64) -> u64 {
    let mut h = parent_hash ^ chunk_hash.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^ (h >> 27)
}

#[inline]
fn edge_slot_hash(parent_idx: u32, chunk_hash: u64) -> (usize, u32) {
    let mut h = ((parent_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95)) ^ chunk_hash;
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    let mut tag = (h >> 32) as u32;
    if tag == 0 || tag == u32::MAX {
        tag = 1;
    }
    (h as usize, tag)
}

#[inline]
const fn pack_edge_entry(tag: u32, node_idx: u32) -> u64 {
    ((tag as u64) << 32) | (node_idx as u64)
}

#[inline]
const fn unpack_edge_entry(entry: u64) -> (u32, u32) {
    ((entry >> 32) as u32, entry as u32)
}

struct RadixNode {
    state_gen: AtomicU64,
    parent_idx: AtomicU32,
    parent_gen: AtomicU32,
    chunk_hash: AtomicU64,
    prefix_hash: AtomicU64,
    tokens: [AtomicI32; KV_PAGE_TOKENS],
    page_id: AtomicU32,
    ssm_slot_packed: AtomicU64,
    pin_count: AtomicU32,
    child_count: AtomicU32,
    last_access_tick: AtomicU64,
    token_depth: AtomicU32,
    edge_table_pos: AtomicU32,
}

impl RadixNode {
    fn new_empty() -> Self {
        Self {
            state_gen: AtomicU64::new(pack_state_gen(1, STATE_EMPTY)),
            parent_idx: AtomicU32::new(0),
            parent_gen: AtomicU32::new(0),
            chunk_hash: AtomicU64::new(0),
            prefix_hash: AtomicU64::new(0),
            tokens: std::array::from_fn(|_| AtomicI32::new(0)),
            page_id: AtomicU32::new(0),
            ssm_slot_packed: AtomicU64::new(0),
            pin_count: AtomicU32::new(0),
            child_count: AtomicU32::new(0),
            last_access_tick: AtomicU64::new(0),
            token_depth: AtomicU32::new(0),
            edge_table_pos: AtomicU32::new(u32::MAX),
        }
    }

    fn new_root() -> Self {
        let root = Self::new_empty();
        root.state_gen
            .store(pack_state_gen(1, STATE_LIVE), Ordering::Relaxed);
        root
    }
}

/// Lock-free Radix Prefix Tree sharing 16-token KV pages and DeltaNet SSM checkpoints.
pub struct RadixPrefixTree {
    nodes: Box<[RadixNode]>,
    edge_table: Box<[AtomicU64]>,
    edge_mask: usize,
    alloc_cursor: AtomicU64,
    access_clock: AtomicU64,
    live_nodes: AtomicU64,
    total_lookups: AtomicU64,
    total_matched_pages: AtomicU64,
    total_evictions: AtomicU64,
}

impl RadixPrefixTree {
    /// Creates a new lock-free radix tree with capacity for `max_nodes` 16-token prefix blocks
    /// (rounded up to at least 16, power-of-two edge table sized at 4x capacity for low load factor).
    pub fn new(max_nodes: usize) -> Self {
        let cap = max_nodes.max(16).next_power_of_two();
        let edge_cap = (cap * 4).next_power_of_two();

        let mut nodes_vec = Vec::with_capacity(cap);
        nodes_vec.push(RadixNode::new_root()); // Slot 0 = immutable ROOT
        for _ in 1..cap {
            nodes_vec.push(RadixNode::new_empty());
        }

        let mut edges_vec = Vec::with_capacity(edge_cap);
        for _ in 0..edge_cap {
            edges_vec.push(AtomicU64::new(EDGE_EMPTY));
        }

        Self {
            nodes: nodes_vec.into_boxed_slice(),
            edge_table: edges_vec.into_boxed_slice(),
            edge_mask: edge_cap - 1,
            alloc_cursor: AtomicU64::new(1),
            access_clock: AtomicU64::new(1),
            live_nodes: AtomicU64::new(0),
            total_lookups: AtomicU64::new(0),
            total_matched_pages: AtomicU64::new(0),
            total_evictions: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn stats(&self) -> RadixStats {
        RadixStats {
            capacity_nodes: self.nodes.len() - 1,
            live_nodes: self.live_nodes.load(Ordering::Relaxed),
            total_lookups: self.total_lookups.load(Ordering::Relaxed),
            total_matched_pages: self.total_matched_pages.load(Ordering::Relaxed),
            total_evictions: self.total_evictions.load(Ordering::Relaxed),
        }
    }

    /// Lock-free prefix lookup matching the longest sequence of full 16-token KV pages
    /// and deepest Gated DeltaNet SSM checkpoint.
    ///
    /// Pins every matched node via ABA-safe `SeqCst` Dekker handshaking so concurrent LRU
    /// evictions cannot reclaim matched pages until the caller invokes [`Self::release_match`].
    pub fn match_prefix(&self, tokens: &[i32]) -> PrefixMatch {
        self.total_lookups.fetch_add(1, Ordering::Relaxed);
        let tick = self.access_clock.fetch_add(1, Ordering::Relaxed);

        let mut matched_pages = Vec::new();
        let mut pinned_nodes = Vec::new();
        let mut ssm_checkpoint = None;

        let mut cur_idx: u32 = 0;
        let mut cur_gen: u32 = 1;

        for (block_idx, chunk) in tokens.as_chunks::<KV_PAGE_TOKENS>().0.iter().enumerate() {
            let ch = hash_chunk(chunk);

            let Some((child_idx, child_gen)) = self.find_and_pin_child(cur_idx, cur_gen, ch, chunk)
            else {
                break;
            };

            let node = &self.nodes[child_idx as usize];
            node.last_access_tick.store(tick, Ordering::Relaxed);

            let page = PageId(node.page_id.load(Ordering::Acquire));
            matched_pages.push(page);
            pinned_nodes.push(RadixNodeHandle {
                index: child_idx,
                generation: child_gen,
            });

            let ssm_packed = node.ssm_slot_packed.load(Ordering::Acquire);
            if let Some(slot) = unpack_ssm_slot(ssm_packed) {
                ssm_checkpoint = Some(RadixSsmHit {
                    token_offset: (block_idx + 1) * KV_PAGE_TOKENS,
                    checkpoint_id: SsmCheckpointId {
                        slot,
                        kv_len: (block_idx + 1) * KV_PAGE_TOKENS,
                        token_hash: node.prefix_hash.load(Ordering::Acquire),
                    },
                });
            }

            cur_idx = child_idx;
            cur_gen = child_gen;
        }

        let matched_kv_tokens = matched_pages.len() * KV_PAGE_TOKENS;
        if !matched_pages.is_empty() {
            self.total_matched_pages
                .fetch_add(matched_pages.len() as u64, Ordering::Relaxed);
        }

        PrefixMatch {
            matched_pages,
            matched_kv_tokens,
            ssm_checkpoint,
            pinned_nodes,
        }
    }

    /// Releases reader pins acquired by [`Self::match_prefix`].
    pub fn release_match(&self, matched: &PrefixMatch) {
        for handle in &matched.pinned_nodes {
            let node = &self.nodes[handle.index as usize];
            let prev = node.pin_count.fetch_sub(1, Ordering::Release);
            debug_assert!(prev > 0, "RadixPrefixTree pin_count underflow");
        }
    }

    /// Inserts a sequence of full 16-token KV pages (and optional DeltaNet SSM checkpoints
    /// keyed by exact token depth, e.g. `(256, ckpt)`) into the lock-free radix tree.
    ///
    /// Returns the number of newly inserted radix nodes (already-present prefix blocks are
    /// reused and may have SSM checkpoints attached atomically if previously absent).
    pub fn insert_prefix(
        &self,
        tokens: &[i32],
        pages: &[PageId],
        ssm_checkpoints: &[(usize, SsmCheckpointId)],
    ) -> usize {
        let num_blocks = (tokens.len() / KV_PAGE_TOKENS).min(pages.len());
        let tick = self.access_clock.fetch_add(1, Ordering::Relaxed);

        let mut cur_idx: u32 = 0;
        let mut cur_gen: u32 = 1;
        let mut running_prefix_hash: u64 = 0;
        let mut inserted_count = 0usize;
        let mut held_pins: Vec<u32> = Vec::with_capacity(num_blocks);

        for block_idx in 0..num_blocks {
            let chunk: &[i32; KV_PAGE_TOKENS] = tokens
                [block_idx * KV_PAGE_TOKENS..(block_idx + 1) * KV_PAGE_TOKENS]
                .try_into()
                .unwrap();
            let ch = hash_chunk(chunk);
            running_prefix_hash = hash_prefix_step(running_prefix_hash, ch);
            let depth_tokens = (block_idx + 1) * KV_PAGE_TOKENS;
            let ckpt_here = ssm_checkpoints
                .iter()
                .find(|&&(off, _)| off == depth_tokens)
                .map(|&(_, c)| c);

            // Fast path: check if child already exists
            if let Some((existing_idx, existing_gen)) =
                self.find_and_pin_child(cur_idx, cur_gen, ch, chunk)
            {
                let node = &self.nodes[existing_idx as usize];
                node.last_access_tick.store(tick, Ordering::Relaxed);
                if let Some(ckpt) = ckpt_here {
                    let _ = node.ssm_slot_packed.compare_exchange(
                        0,
                        pack_ssm_slot(ckpt.slot),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                }
                held_pins.push(existing_idx);
                cur_idx = existing_idx;
                cur_gen = existing_gen;
                continue;
            }

            // Allocate a free node slot via lock-free CAS (EMPTY -> INSERTING)
            let Some((new_idx, new_gen)) = self.claim_empty_node() else {
                break;
            };
            let node = &self.nodes[new_idx as usize];
            node.parent_idx.store(cur_idx, Ordering::Relaxed);
            node.parent_gen.store(cur_gen, Ordering::Relaxed);
            node.chunk_hash.store(ch, Ordering::Relaxed);
            node.prefix_hash
                .store(running_prefix_hash, Ordering::Relaxed);
            for (slot_tok, &tok) in node.tokens.iter().zip(chunk.iter()) {
                slot_tok.store(tok, Ordering::Relaxed);
            }
            node.page_id.store(pages[block_idx].0, Ordering::Relaxed);
            node.ssm_slot_packed.store(
                ckpt_here.map_or(0, |c| pack_ssm_slot(c.slot)),
                Ordering::Relaxed,
            );
            node.token_depth.store(depth_tokens as u32, Ordering::Relaxed);
            node.last_access_tick.store(tick, Ordering::Relaxed);
            node.child_count.store(0, Ordering::Relaxed);
            // Hold a pin while descending to children so evictor cannot reap this node mid-insert
            node.pin_count.store(1, Ordering::Relaxed);

            // Insert into edge table BEFORE publishing LIVE state
            let Some(edge_pos) = self.insert_edge(cur_idx, ch, new_idx) else {
                node.pin_count.store(0, Ordering::Relaxed);
                node.state_gen
                    .store(pack_state_gen(new_gen.wrapping_add(1).max(1), STATE_EMPTY), Ordering::Release);
                break;
            };
            node.edge_table_pos.store(edge_pos as u32, Ordering::Relaxed);

            // Increment parent's child_count before publishing LIVE
            self.nodes[cur_idx as usize]
                .child_count
                .fetch_add(1, Ordering::AcqRel);

            // Publish LIVE with Release ordering
            node.state_gen
                .store(pack_state_gen(new_gen, STATE_LIVE), Ordering::Release);
            self.live_nodes.fetch_add(1, Ordering::Relaxed);

            // Race check: if a concurrent inserter created an identical sibling, both are valid
            // or readers pick the first; keep descending from our newly pinned node.
            held_pins.push(new_idx);
            inserted_count += 1;
            cur_idx = new_idx;
            cur_gen = new_gen;
        }

        for idx in held_pins {
            self.nodes[idx as usize]
                .pin_count
                .fetch_sub(1, Ordering::Release);
        }

        inserted_count
    }

    /// Evicts up to `target_count` unpinned LRU leaf nodes from the radix tree using
    /// the ABA-safe `SeqCst` Dekker handshaking protocol.
    ///
    /// Returns evicted `(PageId, Option<SsmCheckpointId>)` entries for caller cleanup
    /// in `PagedKvPool` and `SsmSnapshotRing`.
    pub fn evict_lru_leaves(&self, target_count: usize) -> Vec<EvictedRadixEntry> {
        let mut evicted = Vec::with_capacity(target_count);
        if target_count == 0 {
            return evicted;
        }

        for _ in 0..target_count {
            // Find oldest unpinned LIVE leaf
            let mut best: Option<(u32, u32, u64)> = None;
            for idx in 1..self.nodes.len() {
                let node = &self.nodes[idx];
                let sg = node.state_gen.load(Ordering::Acquire);
                let (gen, state) = unpack_state_gen(sg);
                if state != STATE_LIVE {
                    continue;
                }
                if node.child_count.load(Ordering::Acquire) != 0
                    || node.pin_count.load(Ordering::Acquire) != 0
                {
                    continue;
                }
                let tick = node.last_access_tick.load(Ordering::Relaxed);
                if best.is_none_or(|(_, _, best_tick)| tick < best_tick) {
                    best = Some((idx as u32, gen, tick));
                }
            }

            let Some((victim_idx, victim_gen, _)) = best else {
                break;
            };
            if let Some(entry) = self.try_evict_node(victim_idx, victim_gen) {
                evicted.push(entry);
            }
        }

        evicted
    }

    fn try_evict_node(&self, idx: u32, expected_gen: u32) -> Option<EvictedRadixEntry> {
        let node = &self.nodes[idx as usize];
        // Step 1: SeqCst CAS LIVE -> EVICTING
        if node
            .state_gen
            .compare_exchange(
                pack_state_gen(expected_gen, STATE_LIVE),
                pack_state_gen(expected_gen, STATE_EVICTING),
                Ordering::SeqCst,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return None;
        }

        // Step 2: Dekker SeqCst verification that zero readers pinned and zero children exist
        if node.pin_count.load(Ordering::SeqCst) != 0
            || node.child_count.load(Ordering::SeqCst) != 0
        {
            // Abort eviction cleanly: restore LIVE
            node.state_gen.store(
                pack_state_gen(expected_gen, STATE_LIVE),
                Ordering::Release,
            );
            return None;
        }

        // Safe to reclaim: extract owned handles, tombstone edge, decrement parent child_count
        let page_id = PageId(node.page_id.load(Ordering::Relaxed));
        let ssm_packed = node.ssm_slot_packed.load(Ordering::Relaxed);
        let ssm_checkpoint = unpack_ssm_slot(ssm_packed).map(|slot| SsmCheckpointId {
            slot,
            kv_len: node.token_depth.load(Ordering::Relaxed) as usize,
            token_hash: node.prefix_hash.load(Ordering::Relaxed),
        });
        let parent_idx = node.parent_idx.load(Ordering::Relaxed);
        let edge_pos = node.edge_table_pos.load(Ordering::Relaxed) as usize;
        if edge_pos < self.edge_table.len() {
            self.edge_table[edge_pos].store(EDGE_TOMBSTONE, Ordering::Release);
        }
        self.nodes[parent_idx as usize]
            .child_count
            .fetch_sub(1, Ordering::AcqRel);

        let next_gen = expected_gen.wrapping_add(1).max(1);
        node.ssm_slot_packed.store(0, Ordering::Relaxed);
        node.state_gen
            .store(pack_state_gen(next_gen, STATE_EMPTY), Ordering::Release);
        self.live_nodes.fetch_sub(1, Ordering::Relaxed);
        self.total_evictions.fetch_add(1, Ordering::Relaxed);

        Some(EvictedRadixEntry {
            page_id,
            ssm_checkpoint,
        })
    }

    fn find_and_pin_child(
        &self,
        parent_idx: u32,
        parent_gen: u32,
        chunk_hash: u64,
        expected_tokens: &[i32; KV_PAGE_TOKENS],
    ) -> Option<(u32, u32)> {
        let (start_slot, tag) = edge_slot_hash(parent_idx, chunk_hash);
        let max_probes = self.edge_table.len().min(64);
        for probe in 0..max_probes {
            let slot = (start_slot + probe) & self.edge_mask;
            let entry = self.edge_table[slot].load(Ordering::Acquire);
            if entry == EDGE_EMPTY {
                return None;
            }
            if entry == EDGE_TOMBSTONE {
                continue;
            }
            let (entry_tag, node_idx) = unpack_edge_entry(entry);
            if entry_tag != tag || (node_idx as usize) >= self.nodes.len() || node_idx == 0 {
                continue;
            }

            let node = &self.nodes[node_idx as usize];
            let sg1 = node.state_gen.load(Ordering::Acquire);
            let (gen1, state1) = unpack_state_gen(sg1);
            if state1 != STATE_LIVE {
                continue;
            }

            // Dekker SeqCst pin BEFORE reading mutable node fields
            node.pin_count.fetch_add(1, Ordering::SeqCst);
            let sg2 = node.state_gen.load(Ordering::SeqCst);
            if sg2 != sg1 {
                node.pin_count.fetch_sub(1, Ordering::Release);
                continue;
            }

            // Node is now guaranteed LIVE & un-evictable while pinned
            if node.parent_idx.load(Ordering::Relaxed) == parent_idx
                && node.parent_gen.load(Ordering::Relaxed) == parent_gen
                && node.chunk_hash.load(Ordering::Relaxed) == chunk_hash
            {
                let mut exact = true;
                for (i, &tok) in expected_tokens.iter().enumerate() {
                    if node.tokens[i].load(Ordering::Relaxed) != tok {
                        exact = false;
                        break;
                    }
                }
                if exact {
                    return Some((node_idx, gen1));
                }
            }

            // Mismatch (hash collision): unpin and keep probing
            node.pin_count.fetch_sub(1, Ordering::Release);
        }
        None
    }

    fn claim_empty_node(&self) -> Option<(u32, u32)> {
        let n = self.nodes.len() - 1;
        let start = (self.alloc_cursor.fetch_add(1, Ordering::Relaxed) as usize) % n;
        for step in 0..n {
            let idx = 1 + ((start + step) % n);
            let node = &self.nodes[idx];
            let sg = node.state_gen.load(Ordering::Acquire);
            let (gen, state) = unpack_state_gen(sg);
            if state != STATE_EMPTY {
                continue;
            }
            if node
                .state_gen
                .compare_exchange(
                    pack_state_gen(gen, STATE_EMPTY),
                    pack_state_gen(gen, STATE_INSERTING),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return Some((idx as u32, gen));
            }
        }
        None
    }

    fn insert_edge(&self, parent_idx: u32, chunk_hash: u64, node_idx: u32) -> Option<usize> {
        let (start_slot, tag) = edge_slot_hash(parent_idx, chunk_hash);
        let packed = pack_edge_entry(tag, node_idx);
        let max_probes = self.edge_table.len().min(64);
        for probe in 0..max_probes {
            let slot = (start_slot + probe) & self.edge_mask;
            let cur = self.edge_table[slot].load(Ordering::Acquire);
            if (cur == EDGE_EMPTY || cur == EDGE_TOMBSTONE)
                && self.edge_table[slot]
                    .compare_exchange(cur, packed, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                return Some(slot);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn warm_turn_radix_reuse_exceeds_85_percent_for_kv_and_ssm() {
        let tree = RadixPrefixTree::new(512);
        // Simulate 2048-token coding harness prompt: 1856 shared prefix + 192 new user tokens
        let mut prompt1: Vec<i32> = (1..=2048).collect();
        let pages1: Vec<PageId> = (0..128).map(PageId).collect();
        let ckpt_1856 = SsmCheckpointId {
            slot: SsmSlotId {
                index: 3,
                generation: 1,
            },
            kv_len: 1856,
            token_hash: 0x1234,
        };

        let inserted = tree.insert_prefix(&prompt1, &pages1, &[(1856, ckpt_1856)]);
        assert_eq!(inserted, 128);

        // Warm turn 2: same 1856-token system+repo prefix, 192 brand-new user turn tokens
        for (i, slot) in prompt1.iter_mut().enumerate().skip(1856) {
            *slot = 90_000 + i as i32;
        }
        let hit = tree.match_prefix(&prompt1);
        assert_eq!(hit.matched_kv_tokens, 1856);
        assert_eq!(hit.matched_pages.len(), 116);
        assert_eq!(hit.reusable_prefix_tokens(true), 1856);
        assert!(
            hit.ttft_reduction_ratio(2048, true) > 0.85,
            "expected > 85% TTFT reduction, got {:.2}%",
            hit.ttft_reduction_ratio(2048, true) * 100.0
        );
        assert_eq!(hit.ssm_checkpoint.unwrap().checkpoint_id.slot.index, 3);
        tree.release_match(&hit);
    }

    #[test]
    fn lru_leaf_eviction_respects_pins_and_parent_child_hierarchy() {
        let tree = RadixPrefixTree::new(64);
        let tokens: Vec<i32> = (1..=48).collect(); // 3 blocks
        let pages = [PageId(10), PageId(11), PageId(12)];
        assert_eq!(tree.insert_prefix(&tokens, &pages, &[]), 3);

        // Pin all 3 nodes -> eviction must refuse to evict anything
        let m = tree.match_prefix(&tokens);
        assert_eq!(m.matched_pages, pages);
        assert!(tree.evict_lru_leaves(3).is_empty());
        tree.release_match(&m);

        // Unpinned -> evicting 1 leaf must evict block 2 (PageId(12)) first!
        let ev1 = tree.evict_lru_leaves(1);
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0].page_id, PageId(12));

        let m2 = tree.match_prefix(&tokens);
        assert_eq!(m2.matched_pages, [PageId(10), PageId(11)]);
        tree.release_match(&m2);
    }

    #[test]
    fn concurrent_lock_free_stress_eight_threads() {
        let tree = Arc::new(RadixPrefixTree::new(1024));
        let base_prefix: Vec<i32> = (100..228).collect(); // 8 blocks
        let base_pages: Vec<PageId> = (0..8).map(PageId).collect();
        tree.insert_prefix(&base_prefix, &base_pages, &[]);

        let mut handles = Vec::new();
        for tid in 0..8usize {
            let t = tree.clone();
            handles.push(thread::spawn(move || {
                for iter in 0..200usize {
                    let mut seq = (100..228).collect::<Vec<i32>>();
                    let branch_base = ((tid * 1000 + (iter % 16)) as i32) * 100;
                    for k in 0..32 {
                        seq.push(branch_base + k);
                    }
                    let pages: Vec<PageId> = (0..10).map(|i| PageId((tid * 32 + i) as u32)).collect();
                    let _ = t.insert_prefix(&seq, &pages, &[]);
                    let hit = t.match_prefix(&seq);
                    assert!(hit.matched_kv_tokens >= 128 || hit.matched_kv_tokens == 0);
                    t.release_match(&hit);
                    if tid == 0 && iter % 25 == 0 {
                        let _ = t.evict_lru_leaves(4);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(tree.stats().total_lookups >= 1600);
    }
}
