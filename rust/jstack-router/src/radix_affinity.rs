//! Lock-Free Exact Radix-KV and Hot-Expert Affinity Routing (`< 5 us` lookup).
//!
//! Replaces coarse string-similarity heuristics (`slotPromptSimilarity: 0.5`) with exact
//! 16-token KV page prefix matching (`KV_PAGE_TOKENS = 16`), CoW Gated DeltaNet SSM
//! checkpoint awareness, and O(1) 512-bit MoE hot-expert popcount affinity across local
//! engine slots and remote LAN cluster nodes.
//!
//! **Concurrency Architecture:**
//! - Wait-free / lock-free readers via a dual-buffered Left-Right state machine
//!   (`readers` + `reader_idx` + `active_buf` with cache-line-aligned atomic counters).
//!   Readers never acquire a `Mutex` or `RwLock`.
//! - Stack-allocated rolling 128-bit prefix hash buffer for prompts up to 8,192 tokens
//!   (`512` KV pages) using the same 4-lane parallel avalanche hash as `oflo-kv`.
//! - `O(log P)` binary search per candidate slot (`8` comparisons for a 4,096-token prompt)
//!   plus `O(1)` precomputed deepest CoW DeltaNet SSM checkpoint lookup and `O(1)` 8-word
//!   hardware `popcnt` expert overlap scoring.

use serde::{Deserialize, Serialize};
use std::cell::UnsafeCell;
use std::cmp::Ordering as CmpOrdering;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Number of tokens per paged KV cache block (matches `oflo_kv::paged_pool::KV_PAGE_TOKENS`).
pub const KV_PAGE_TOKENS: usize = 16;

/// Maximum number of MoE experts representable in [`ExpertAffinityBitmap`].
pub const MAX_EXPERTS: usize = 512;

/// Number of bytes per chunk in [`tokenize_text_fnv1a_fallback`].
pub const FNV1A_CHUNK_BYTES: usize = 4;

/// Maximum number of 16-token KV pages hashed purely on the stack during lookup (8,192 tokens).
const STACK_MAX_PAGES: usize = 512;

/// Rolling 128-bit prefix hash seed matching `oflo-kv/src/radix_cache.rs`.
const HASH_SEED: (u64, u64) = (0x243F_6A88_85A3_08D3, 0x1319_8A2E_0370_7344);

/// 32-bit FNV-1a offset basis.
const FNV1A_32_OFFSET: u32 = 0x811C_9DC5;
/// 32-bit FNV-1a prime.
const FNV1A_32_PRIME: u32 = 0x0100_0193;

/// 64-bit FNV-1a offset basis.
const FNV1A_64_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
/// 64-bit FNV-1a prime.
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Compact 512-bit bitset (`[u64; 8]`) representing resident or expected MoE experts.
///
/// Supports O(1) hardware `popcnt` overlap ratios across MoE models up to 512 experts
/// (e.g. Qwen3.5/Qwen4 128-512 experts, DeepSeek-V3/V4 256 experts, GLM/Mixtral).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
pub struct ExpertAffinityBitmap {
    words: [u64; 8],
}

impl ExpertAffinityBitmap {
    /// Maximum supported expert index plus one (`512`).
    pub const MAX_EXPERTS: usize = MAX_EXPERTS;

    /// Returns an empty bitmap with no experts set.
    #[inline]
    pub const fn empty() -> Self {
        Self { words: [0; 8] }
    }

    /// Constructs a bitmap directly from 8 raw 64-bit words.
    #[inline]
    pub const fn from_words(words: [u64; 8]) -> Self {
        Self { words }
    }

    /// Returns the underlying 8 raw 64-bit words.
    #[inline]
    pub const fn words(&self) -> &[u64; 8] {
        &self.words
    }

    /// Builds a bitmap from an iterator of expert indices (`0..512`).
    /// Out-of-range indices (`>= 512`) are ignored safely.
    pub fn from_experts<I: IntoIterator<Item = usize>>(experts: I) -> Self {
        let mut bm = Self::empty();
        for id in experts {
            bm.set(id);
        }
        bm
    }

    /// Marks `expert_id` as present (`0..512`). Indices `>= 512` are ignored.
    #[inline]
    pub fn set(&mut self, expert_id: usize) {
        if expert_id < MAX_EXPERTS {
            self.words[expert_id >> 6] |= 1u64 << (expert_id & 63);
        }
    }

    /// Clears `expert_id` (`0..512`). Indices `>= 512` are ignored.
    #[inline]
    pub fn clear(&mut self, expert_id: usize) {
        if expert_id < MAX_EXPERTS {
            self.words[expert_id >> 6] &= !(1u64 << (expert_id & 63));
        }
    }

    /// Returns `true` if `expert_id` is set in this bitmap.
    #[inline]
    pub const fn contains(&self, expert_id: usize) -> bool {
        if expert_id < MAX_EXPERTS {
            (self.words[expert_id >> 6] & (1u64 << (expert_id & 63))) != 0
        } else {
            false
        }
    }

    /// Returns `true` if no bits are set.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        (self.words[0]
            | self.words[1]
            | self.words[2]
            | self.words[3]
            | self.words[4]
            | self.words[5]
            | self.words[6]
            | self.words[7])
            == 0
    }

    /// Returns the total number of active experts in O(1) via `count_ones()`.
    #[inline]
    pub const fn count(&self) -> u32 {
        self.words[0].count_ones()
            + self.words[1].count_ones()
            + self.words[2].count_ones()
            + self.words[3].count_ones()
            + self.words[4].count_ones()
            + self.words[5].count_ones()
            + self.words[6].count_ones()
            + self.words[7].count_ones()
    }

    /// Returns the bitwise union (`self | other`) of two bitmaps.
    #[inline]
    pub const fn union(&self, other: &Self) -> Self {
        Self {
            words: [
                self.words[0] | other.words[0],
                self.words[1] | other.words[1],
                self.words[2] | other.words[2],
                self.words[3] | other.words[3],
                self.words[4] | other.words[4],
                self.words[5] | other.words[5],
                self.words[6] | other.words[6],
                self.words[7] | other.words[7],
            ],
        }
    }

    /// Returns the bitwise intersection (`self & other`) of two bitmaps.
    #[inline]
    pub const fn intersect(&self, other: &Self) -> Self {
        Self {
            words: [
                self.words[0] & other.words[0],
                self.words[1] & other.words[1],
                self.words[2] & other.words[2],
                self.words[3] & other.words[3],
                self.words[4] & other.words[4],
                self.words[5] & other.words[5],
                self.words[6] & other.words[6],
                self.words[7] & other.words[7],
            ],
        }
    }

    /// Returns the number of overlapping experts (`(self & other).count()`) in O(1).
    #[inline]
    pub const fn overlap_count(&self, other: &Self) -> u32 {
        (self.words[0] & other.words[0]).count_ones()
            + (self.words[1] & other.words[1]).count_ones()
            + (self.words[2] & other.words[2]).count_ones()
            + (self.words[3] & other.words[3]).count_ones()
            + (self.words[4] & other.words[4]).count_ones()
            + (self.words[5] & other.words[5]).count_ones()
            + (self.words[6] & other.words[6]).count_ones()
            + (self.words[7] & other.words[7]).count_ones()
    }

    /// Fraction of `expected` experts resident in `self` (`0.0..=1.0`), computed in O(1).
    /// Returns `0.0` if `expected` is empty.
    #[inline]
    pub fn overlap_ratio(&self, expected: &Self) -> f64 {
        let denom = expected.count();
        if denom == 0 {
            return 0.0;
        }
        self.overlap_count(expected) as f64 / denom as f64
    }

    /// Symmetric Jaccard similarity `|self & other| / |self | other|` (`0.0..=1.0`) in O(1).
    #[inline]
    pub fn jaccard_similarity(&self, other: &Self) -> f64 {
        let inter = self.overlap_count(other);
        let union = self.union(other).count();
        if union == 0 {
            return 0.0;
        }
        inter as f64 / union as f64
    }
}

/// 128-bit rolling prefix hash for a 16-token (`KV_PAGE_TOKENS`) KV cache page boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct PagePrefixHash {
    pub lo: u64,
    pub hi: u64,
}

/// 4-lane parallel 128-bit avalanche hash of a 16-token KV page block.
///
/// Bit-identical to `oflo-kv/src/radix_cache.rs::hash_chunk_128`.
#[inline(always)]
fn hash_page_chunk_128(chunk: &[u32; KV_PAGE_TOKENS]) -> (u64, u64) {
    let w0 = (chunk[0] as u64) | ((chunk[1] as u64) << 32);
    let w1 = (chunk[2] as u64) | ((chunk[3] as u64) << 32);
    let w2 = (chunk[4] as u64) | ((chunk[5] as u64) << 32);
    let w3 = (chunk[6] as u64) | ((chunk[7] as u64) << 32);
    let w4 = (chunk[8] as u64) | ((chunk[9] as u64) << 32);
    let w5 = (chunk[10] as u64) | ((chunk[11] as u64) << 32);
    let w6 = (chunk[12] as u64) | ((chunk[13] as u64) << 32);
    let w7 = (chunk[14] as u64) | ((chunk[15] as u64) << 32);

    const K0: u64 = 0x9E37_79B9_7F4A_7C15;
    const K1: u64 = 0xBF58_476D_1CE4_E5B9;
    const K2: u64 = 0x94D0_49BB_1331_11EB;
    const K3: u64 = 0xD6E8_FEB8_6659_FD93;

    let m0 = (w0.wrapping_add(K0) as u128).wrapping_mul(w4.wrapping_add(K1) as u128);
    let m1 = (w1.wrapping_add(K1) as u128).wrapping_mul(w5.wrapping_add(K2) as u128);
    let m2 = (w2.wrapping_add(K2) as u128).wrapping_mul(w6.wrapping_add(K3) as u128);
    let m3 = (w3.wrapping_add(K3) as u128).wrapping_mul(w7.wrapping_add(K0) as u128);

    let lo = (m0 as u64) ^ (m1 as u64) ^ (m2 as u64) ^ (m3 as u64);
    let hi = ((m0 >> 64) as u64)
        ^ ((m1 >> 64) as u64)
        ^ ((m2 >> 64) as u64)
        ^ ((m3 >> 64) as u64);
    (lo, hi)
}

/// Low-latency rolling 128-bit prefix accumulator step matching `oflo-kv/src/radix_cache.rs`.
#[inline(always)]
fn step_prefix_hash(prev: (u64, u64), chunk: (u64, u64)) -> (u64, u64) {
    let lo = prev.0.rotate_left(19) ^ chunk.0;
    let hi = prev.1.rotate_left(29).wrapping_add(chunk.1 ^ prev.0);
    (lo, hi)
}

/// Computes rolling 128-bit page prefix hashes into a caller-provided slice.
/// Returns the number of full 16-token pages written.
#[inline]
fn fill_page_prefix_hashes(tokens: &[u32], out: &mut [PagePrefixHash]) -> usize {
    let num_pages = (tokens.len() / KV_PAGE_TOKENS).min(out.len());
    let mut acc = HASH_SEED;
    for (idx, dst) in out[..num_pages].iter_mut().enumerate() {
        let base = idx * KV_PAGE_TOKENS;
        let chunk: &[u32; KV_PAGE_TOKENS] = tokens[base..base + KV_PAGE_TOKENS]
            .try_into()
            .expect("chunk length equals KV_PAGE_TOKENS");
        acc = step_prefix_hash(acc, hash_page_chunk_128(chunk));
        *dst = PagePrefixHash {
            lo: acc.0,
            hi: acc.1,
        };
    }
    num_pages
}

/// Computes 128-bit rolling prefix hashes for every full 16-token (`KV_PAGE_TOKENS`) page.
pub fn compute_page_prefix_hashes(tokens: &[u32]) -> Vec<PagePrefixHash> {
    let num_pages = tokens.len() / KV_PAGE_TOKENS;
    let mut out = vec![PagePrefixHash::default(); num_pages];
    fill_page_prefix_hashes(tokens, &mut out);
    out
}

/// Tokenizes a prompt using the live in-process [`oflo_engine::OfloEngine`] tokenizer so
/// routing prefix hashes align 1:1 with engine KV page boundaries (`KV_PAGE_TOKENS = 16`).
pub fn tokenize_for_affinity(engine: &oflo_engine::OfloEngine, prompt: &str) -> Vec<u32> {
    engine.tokenize_text(prompt, false)
}

/// Fast prefix-preserving FNV-1a text-chunk fallback producing pseudo-token IDs when
/// only raw prompt text is available (no live `OfloEngine` tokenizer).
///
/// Groups UTF-8 bytes into fixed 4-byte chunks (~1 average BPE token per chunk) so
/// shared text prefixes produce identical leading pseudo-tokens and identical 16-token
/// KV page prefix hashes.
pub fn tokenize_text_fnv1a_fallback(prompt: &str) -> Vec<u32> {
    let bytes = prompt.as_bytes();
    if bytes.is_empty() {
        return Vec::new();
    }
    let chunk_count = bytes.len().div_ceil(FNV1A_CHUNK_BYTES);
    let mut tokens = Vec::with_capacity(chunk_count);
    for chunk in bytes.chunks(FNV1A_CHUNK_BYTES) {
        let mut h = FNV1A_32_OFFSET;
        for &b in chunk {
            h ^= b as u32;
            h = h.wrapping_mul(FNV1A_32_PRIME);
        }
        tokens.push(h);
    }
    tokens
}

/// Tokenizes `prompt` with `engine` when available, otherwise falls back to
/// [`tokenize_text_fnv1a_fallback`].
pub fn tokenize_or_fallback(engine: Option<&oflo_engine::OfloEngine>, prompt: &str) -> Vec<u32> {
    match engine {
        Some(eng) => tokenize_for_affinity(eng, prompt),
        None => tokenize_text_fnv1a_fallback(prompt),
    }
}

/// Point-in-time snapshot of a slot's cached KV page prefixes, CoW DeltaNet SSM
/// checkpoint depths, and resident hot-expert bitmap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotKvSnapshot {
    /// Owning node identifier (e.g. `"local"` or `"lan-node-1"`).
    pub node_id: String,
    /// Slot identifier on that node (`id_slot`).
    pub slot_id: u32,
    /// Rolling 128-bit prefix hashes for each cached 16-token (`KV_PAGE_TOKENS`) page.
    /// `page_prefix_hashes[p]` represents prefix tokens `0..(p + 1) * KV_PAGE_TOKENS`.
    pub page_prefix_hashes: Vec<PagePrefixHash>,
    /// Sorted 1-indexed page depths where a CoW DeltaNet SSM checkpoint is resident.
    /// Example: page `4` represents an SSM checkpoint at token offset `4 * 16 = 64`.
    pub ssm_checkpoint_pages: Vec<u32>,
    /// Resident hot-expert bitmap for MoE weight affinity scoring.
    pub hot_experts: ExpertAffinityBitmap,
    /// Monotonic update generation assigned by [`RadixAffinityIndex`].
    pub generation: u64,
}

impl SlotKvSnapshot {
    /// Builds a snapshot from exact cached token IDs, CoW DeltaNet SSM checkpoint token
    /// offsets, and resident hot-expert bitmap.
    pub fn from_tokens(
        node_id: impl Into<String>,
        slot_id: u32,
        cached_tokens: &[u32],
        ssm_checkpoint_tokens: &[usize],
        hot_experts: ExpertAffinityBitmap,
    ) -> Self {
        let page_prefix_hashes = compute_page_prefix_hashes(cached_tokens);
        let max_page = page_prefix_hashes.len() as u32;
        let mut ssm_checkpoint_pages: Vec<u32> = ssm_checkpoint_tokens
            .iter()
            .filter_map(|&tok_offset| {
                let page = (tok_offset / KV_PAGE_TOKENS) as u32;
                if page >= 1 && page <= max_page {
                    Some(page)
                } else {
                    None
                }
            })
            .collect();
        ssm_checkpoint_pages.sort_unstable();
        ssm_checkpoint_pages.dedup();
        Self {
            node_id: node_id.into(),
            slot_id,
            page_prefix_hashes,
            ssm_checkpoint_pages,
            hot_experts,
            generation: 0,
        }
    }

    /// Builds a snapshot from raw cached text using [`tokenize_text_fnv1a_fallback`].
    pub fn from_text(
        node_id: impl Into<String>,
        slot_id: u32,
        cached_text: &str,
        ssm_checkpoint_tokens: &[usize],
        hot_experts: ExpertAffinityBitmap,
    ) -> Self {
        let tokens = tokenize_text_fnv1a_fallback(cached_text);
        Self::from_tokens(
            node_id,
            slot_id,
            &tokens,
            ssm_checkpoint_tokens,
            hot_experts,
        )
    }

    /// Number of full-page cached tokens represented by this snapshot.
    #[inline]
    pub fn cached_tokens(&self) -> usize {
        self.page_prefix_hashes.len() * KV_PAGE_TOKENS
    }
}

/// Computes a fast 64-bit FNV-1a key for `(node_id, slot_id)`.
#[inline]
fn slot_key_hash(node_id: &str, slot_id: u32) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    for &b in node_id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    h ^= 0xFF;
    h = h.wrapping_mul(FNV1A_64_PRIME);
    for b in slot_id.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    h
}

/// Internal read-optimized record stored inside [`RadixAffinityIndex`].
#[derive(Debug, Clone)]
struct SlotRecord {
    node_id: String,
    slot_id: u32,
    key_hash: u64,
    page_prefix_hashes: Vec<PagePrefixHash>,
    /// Precomputed O(1) lookup table: `nearest_ssm_page[p]` holds the deepest 1-indexed
    /// page `<= p + 1` carrying a CoW DeltaNet SSM checkpoint, or `0` if none exists.
    nearest_ssm_page: Vec<u32>,
    ssm_checkpoint_pages: Vec<u32>,
    hot_experts: ExpertAffinityBitmap,
    generation: u64,
}

impl SlotRecord {
    fn from_snapshot(mut snapshot: SlotKvSnapshot, generation: u64) -> Self {
        let num_pages = snapshot.page_prefix_hashes.len();
        snapshot.ssm_checkpoint_pages.sort_unstable();
        snapshot.ssm_checkpoint_pages.dedup();
        snapshot
            .ssm_checkpoint_pages
            .retain(|&p| p >= 1 && (p as usize) <= num_pages);

        let mut nearest_ssm_page = vec![0u32; num_pages];
        let mut ssm_cursor = 0usize;
        let mut deepest = 0u32;
        for (idx, dst) in nearest_ssm_page.iter_mut().enumerate() {
            let page_1based = (idx + 1) as u32;
            while ssm_cursor < snapshot.ssm_checkpoint_pages.len()
                && snapshot.ssm_checkpoint_pages[ssm_cursor] <= page_1based
            {
                deepest = snapshot.ssm_checkpoint_pages[ssm_cursor];
                ssm_cursor += 1;
            }
            *dst = deepest;
        }

        let key_hash = slot_key_hash(&snapshot.node_id, snapshot.slot_id);
        Self {
            node_id: snapshot.node_id,
            slot_id: snapshot.slot_id,
            key_hash,
            page_prefix_hashes: snapshot.page_prefix_hashes,
            nearest_ssm_page,
            ssm_checkpoint_pages: snapshot.ssm_checkpoint_pages,
            hot_experts: snapshot.hot_experts,
            generation,
        }
    }

    fn to_snapshot(&self) -> SlotKvSnapshot {
        SlotKvSnapshot {
            node_id: self.node_id.clone(),
            slot_id: self.slot_id,
            page_prefix_hashes: self.page_prefix_hashes.clone(),
            ssm_checkpoint_pages: self.ssm_checkpoint_pages.clone(),
            hot_experts: self.hot_experts,
            generation: self.generation,
        }
    }

    /// Exact `O(log P)` longest common prefix match in 16-token KV pages.
    #[inline]
    fn longest_matching_pages(&self, prompt_hashes: &[PagePrefixHash]) -> usize {
        let max_common = prompt_hashes.len().min(self.page_prefix_hashes.len());
        if max_common == 0 {
            return 0;
        }
        // Fast-path: check first page before binary search to exit in 1 comparison on cold miss.
        if prompt_hashes[0] != self.page_prefix_hashes[0] {
            return 0;
        }
        // Fast-path: check full match before binary search.
        if prompt_hashes[max_common - 1] == self.page_prefix_hashes[max_common - 1] {
            return max_common;
        }
        let mut lo = 1usize;
        let mut hi = max_common - 1;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if prompt_hashes[mid] == self.page_prefix_hashes[mid] {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// O(1) deepest CoW DeltaNet SSM checkpoint page `<= matched_pages` (1-indexed, `0` if none).
    #[inline]
    fn deepest_ssm_page(&self, matched_pages: usize) -> usize {
        if matched_pages == 0 {
            return 0;
        }
        let idx = (matched_pages - 1).min(self.nearest_ssm_page.len().saturating_sub(1));
        self.nearest_ssm_page
            .get(idx)
            .copied()
            .unwrap_or(0) as usize
    }
}

/// Tombstone-free open-addressed lookup table over a contiguous `Vec<SlotRecord>`.
#[derive(Debug, Clone)]
struct IndexTable {
    records: Vec<SlotRecord>,
    /// Power-of-two table storing `record_index + 1` (`0` = empty slot).
    buckets: Vec<u32>,
    mask: usize,
    next_generation: u64,
}

impl Default for IndexTable {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            buckets: vec![0; 16],
            mask: 15,
            next_generation: 1,
        }
    }
}

impl IndexTable {
    #[inline]
    fn find_index(&self, node_id: &str, slot_id: u32, key_hash: u64) -> Option<usize> {
        if self.records.is_empty() {
            return None;
        }
        let mut pos = (key_hash as usize) & self.mask;
        loop {
            let entry = self.buckets[pos];
            if entry == 0 {
                return None;
            }
            let idx = (entry - 1) as usize;
            let rec = &self.records[idx];
            if rec.key_hash == key_hash && rec.slot_id == slot_id && rec.node_id == node_id {
                return Some(idx);
            }
            pos = (pos + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, node_id: &str, slot_id: u32) -> Option<&SlotRecord> {
        let key_hash = slot_key_hash(node_id, slot_id);
        self.find_index(node_id, slot_id, key_hash)
            .map(|idx| &self.records[idx])
    }

    fn rebuild_buckets(&mut self) {
        let min_cap = (self.records.len().saturating_mul(2) + 1)
            .max(16)
            .next_power_of_two();
        self.buckets.clear();
        self.buckets.resize(min_cap, 0);
        self.mask = min_cap - 1;
        for (idx, rec) in self.records.iter().enumerate() {
            let mut pos = (rec.key_hash as usize) & self.mask;
            while self.buckets[pos] != 0 {
                pos = (pos + 1) & self.mask;
            }
            self.buckets[pos] = (idx + 1) as u32;
        }
    }

    fn upsert(&mut self, record: SlotRecord) {
        if let Some(existing_idx) =
            self.find_index(&record.node_id, record.slot_id, record.key_hash)
        {
            self.records[existing_idx] = record;
            return;
        }
        let new_idx = self.records.len();
        self.records.push(record);
        if self.records.len() * 2 >= self.buckets.len() {
            self.rebuild_buckets();
        } else {
            let key_hash = self.records[new_idx].key_hash;
            let mut pos = (key_hash as usize) & self.mask;
            while self.buckets[pos] != 0 {
                pos = (pos + 1) & self.mask;
            }
            self.buckets[pos] = (new_idx + 1) as u32;
        }
    }

    fn update_hot_experts(
        &mut self,
        node_id: &str,
        slot_id: u32,
        hot_experts: ExpertAffinityBitmap,
        generation: u64,
    ) -> bool {
        let key_hash = slot_key_hash(node_id, slot_id);
        if let Some(idx) = self.find_index(node_id, slot_id, key_hash) {
            self.records[idx].hot_experts = hot_experts;
            self.records[idx].generation = generation;
            true
        } else {
            false
        }
    }

    fn remove(&mut self, node_id: &str, slot_id: u32) -> bool {
        let key_hash = slot_key_hash(node_id, slot_id);
        if let Some(idx) = self.find_index(node_id, slot_id, key_hash) {
            self.records.swap_remove(idx);
            self.rebuild_buckets();
            true
        } else {
            false
        }
    }

    fn prune_node(&mut self, node_id: &str) -> usize {
        let before = self.records.len();
        self.records.retain(|rec| rec.node_id != node_id);
        let removed = before - self.records.len();
        if removed > 0 {
            self.rebuild_buckets();
        }
        removed
    }

    fn clear(&mut self) {
        self.records.clear();
        self.buckets.fill(0);
    }
}

/// Cache-line-padded atomic counter avoiding false sharing between Left-Right reader epochs.
#[repr(align(64))]
struct PaddedAtomicUsize(AtomicUsize);

/// RAII lock-free reader guard over [`RadixAffinityIndex`].
struct IndexReadGuard<'a> {
    index: &'a RadixAffinityIndex,
    reader_epoch: usize,
    table: &'a IndexTable,
}

impl Drop for IndexReadGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.index.readers[self.reader_epoch]
            .0
            .fetch_sub(1, Ordering::Release);
    }
}

/// Lock-free dual-buffered (Left-Right) index tracking per-slot and per-node KV page
/// prefix hashes, CoW DeltaNet SSM checkpoints, and resident hot-expert bitmaps.
///
/// Readers (`score_candidates`, `get_snapshot`, `len`) are strictly lock-free and wait-free.
/// Writers serialize exclusively against other writers without blocking concurrent readers.
pub struct RadixAffinityIndex {
    active_buf: AtomicUsize,
    reader_idx: AtomicUsize,
    readers: [PaddedAtomicUsize; 2],
    write_lock: Mutex<()>,
    bufs: [UnsafeCell<IndexTable>; 2],
}

// SAFETY: `IndexTable` is `Send + Sync`. Concurrent readers hold a counted Left-Right
// `IndexReadGuard` granting immutable `&IndexTable` access to `active_buf`, while writers
// hold `write_lock` and only mutate the inactive buffer after draining both reader epochs
// under `SeqCst` ordering.
unsafe impl Send for RadixAffinityIndex {}
unsafe impl Sync for RadixAffinityIndex {}

impl Default for RadixAffinityIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for RadixAffinityIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.read_guard();
        f.debug_struct("RadixAffinityIndex")
            .field("tracked_slots", &guard.table.records.len())
            .field("next_generation", &guard.table.next_generation)
            .finish()
    }
}

impl RadixAffinityIndex {
    /// Creates an empty lock-free [`RadixAffinityIndex`].
    pub fn new() -> Self {
        Self {
            active_buf: AtomicUsize::new(0),
            reader_idx: AtomicUsize::new(0),
            readers: [
                PaddedAtomicUsize(AtomicUsize::new(0)),
                PaddedAtomicUsize(AtomicUsize::new(0)),
            ],
            write_lock: Mutex::new(()),
            bufs: [
                UnsafeCell::new(IndexTable::default()),
                UnsafeCell::new(IndexTable::default()),
            ],
        }
    }

    /// Acquires a wait-free read guard to the currently published [`IndexTable`].
    #[inline]
    fn read_guard(&self) -> IndexReadGuard<'_> {
        let ri = self.reader_idx.load(Ordering::Acquire) & 1;
        self.readers[ri].0.fetch_add(1, Ordering::SeqCst);
        let bi = self.active_buf.load(Ordering::SeqCst) & 1;
        // SAFETY: `bi` is the active published buffer; writers will never mutate `bufs[bi]`
        // until after they publish `1 - bi` and observe `readers[ri] == 0`.
        let table = unsafe { &*self.bufs[bi].get() };
        IndexReadGuard {
            index: self,
            reader_epoch: ri,
            table,
        }
    }

    /// Applies an identical mutation to both Left-Right buffers without ever blocking readers.
    fn write_both<R>(&self, mut apply: impl FnMut(&mut IndexTable) -> R) -> R {
        let _writer_guard = self
            .write_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let cur_bi = self.active_buf.load(Ordering::Relaxed) & 1;
        let next_bi = 1 - cur_bi;

        // 1. Mutate inactive buffer (`next_bi` has zero readers from the prior cycle).
        // SAFETY: Writer lock held and previous publish drained all readers of `next_bi`.
        let result = unsafe { apply(&mut *self.bufs[next_bi].get()) };

        // 2. Publish `next_bi` as active.
        self.active_buf.store(next_bi, Ordering::SeqCst);

        // 3. Flip reader epoch and wait for all readers that could have observed `cur_bi`.
        let prev_ri = self.reader_idx.load(Ordering::Relaxed) & 1;
        let next_ri = 1 - prev_ri;
        while self.readers[next_ri].0.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
        self.reader_idx.store(next_ri, Ordering::SeqCst);
        while self.readers[prev_ri].0.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }

        // 4. Mirror identical mutation onto the now-drained `cur_bi` so both tables match.
        // SAFETY: Both reader epochs that could have observed `cur_bi` have drained to zero.
        let _ = unsafe { apply(&mut *self.bufs[cur_bi].get()) };
        result
    }

    /// Inserts or replaces a slot's KV prefix, SSM checkpoint, and hot-expert snapshot.
    pub fn upsert_snapshot(&self, snapshot: SlotKvSnapshot) {
        self.write_both(|table| {
            let gen = table.next_generation;
            table.next_generation = table.next_generation.wrapping_add(1);
            let record = SlotRecord::from_snapshot(snapshot.clone(), gen);
            table.upsert(record);
        });
    }

    /// Convenience helper building a [`SlotKvSnapshot`] from cached tokens and upserting it.
    pub fn update_slot_tokens(
        &self,
        node_id: impl Into<String>,
        slot_id: u32,
        cached_tokens: &[u32],
        ssm_checkpoint_tokens: &[usize],
        hot_experts: ExpertAffinityBitmap,
    ) {
        let snapshot = SlotKvSnapshot::from_tokens(
            node_id,
            slot_id,
            cached_tokens,
            ssm_checkpoint_tokens,
            hot_experts,
        );
        self.upsert_snapshot(snapshot);
    }

    /// Updates only the resident hot-expert bitmap of an already tracked slot.
    /// Returns `true` if the slot existed and was updated.
    pub fn update_hot_experts(
        &self,
        node_id: &str,
        slot_id: u32,
        hot_experts: ExpertAffinityBitmap,
    ) -> bool {
        self.write_both(|table| {
            let gen = table.next_generation;
            let updated = table.update_hot_experts(node_id, slot_id, hot_experts, gen);
            if updated {
                table.next_generation = table.next_generation.wrapping_add(1);
            }
            updated
        })
    }

    /// Removes a tracked `(node_id, slot_id)` entry. Returns `true` if present.
    pub fn remove_slot(&self, node_id: &str, slot_id: u32) -> bool {
        self.write_both(|table| table.remove(node_id, slot_id))
    }

    /// Removes all tracked slots belonging to `node_id` (e.g. when a LAN node disconnects).
    /// Returns the number of pruned slots.
    pub fn prune_node(&self, node_id: &str) -> usize {
        self.write_both(|table| table.prune_node(node_id))
    }

    /// Clears all tracked slot snapshots.
    pub fn clear(&self) {
        self.write_both(|table| table.clear());
    }

    /// Returns the number of currently tracked slots (lock-free).
    pub fn len(&self) -> usize {
        self.read_guard().table.records.len()
    }

    /// Returns `true` if no slots are tracked (lock-free).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns a cloned [`SlotKvSnapshot`] for `(node_id, slot_id)` if tracked (lock-free).
    pub fn get_snapshot(&self, node_id: &str, slot_id: u32) -> Option<SlotKvSnapshot> {
        let guard = self.read_guard();
        guard.table.get(node_id, slot_id).map(SlotRecord::to_snapshot)
    }
}

/// Candidate slot or LAN node evaluated by [`RadixAffinityRouter::score_candidates`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AffinityCandidate {
    /// Owning node identifier (`"local"` or LAN node ID).
    pub node_id: String,
    /// Slot identifier (`id_slot`) on that node.
    pub slot_id: u32,
    /// Whether this candidate resides on a remote LAN node rather than local GPU/engine.
    pub is_remote: bool,
    /// Measured network round-trip latency in milliseconds (`0.0` for local slots).
    pub rtt_ms: f64,
    /// Estimated prefill speed in tokens/sec (`<= 0.0` falls back to config default).
    pub prefill_tok_per_sec: f64,
    /// Current queued requests waiting on this slot (`0` = immediately available).
    pub queue_depth: u32,
}

impl AffinityCandidate {
    /// Creates a local in-process / localhost slot candidate with zero RTT.
    pub fn local(node_id: impl Into<String>, slot_id: u32) -> Self {
        Self {
            node_id: node_id.into(),
            slot_id,
            is_remote: false,
            rtt_ms: 0.0,
            prefill_tok_per_sec: 4_000.0,
            queue_depth: 0,
        }
    }

    /// Creates a remote LAN node slot candidate with the given RTT in milliseconds.
    pub fn remote(node_id: impl Into<String>, slot_id: u32, rtt_ms: f64) -> Self {
        Self {
            node_id: node_id.into(),
            slot_id,
            is_remote: true,
            rtt_ms,
            prefill_tok_per_sec: 2_500.0,
            queue_depth: 0,
        }
    }
}

/// Tunable weights and TTFT model parameters for [`RadixAffinityRouter`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AffinityScoringConfig {
    /// When `true` (hybrid Gated DeltaNet SSM models such as Qwen3.5/Qwen4), KV prefix
    /// prefill skip is bounded by the deepest resident CoW DeltaNet SSM checkpoint.
    pub requires_ssm_checkpoint: bool,
    /// Weight applied to reusable KV prefix ratio (`0.0..=1.0`).
    pub prefix_match_weight: f64,
    /// Bonus awarded when a CoW DeltaNet SSM checkpoint covers the matched prefix.
    pub ssm_checkpoint_bonus: f64,
    /// Additional tie-break bonus when an SSM checkpoint lies at the exact matched page.
    pub ssm_exact_depth_bonus: f64,
    /// Weight applied to MoE resident hot-expert overlap ratio (`0.0..=1.0`).
    pub expert_overlap_weight: f64,
    /// Score penalty per millisecond of network RTT.
    pub rtt_penalty_per_ms: f64,
    /// Score penalty per queued request on a busy slot.
    pub queue_depth_penalty: f64,
    /// Estimated cold-expert paging latency in milliseconds at 0% expert overlap.
    pub cold_expert_penalty_ms: f64,
    /// Fixed first-token scheduling + 1-step decode overhead in milliseconds.
    pub base_decode_overhead_ms: f64,
    /// Fallback prefill throughput (tokens/sec) when a candidate reports `<= 0.0`.
    pub default_prefill_tok_per_sec: f64,
}

impl Default for AffinityScoringConfig {
    fn default() -> Self {
        Self {
            requires_ssm_checkpoint: false,
            prefix_match_weight: 100.0,
            ssm_checkpoint_bonus: 15.0,
            ssm_exact_depth_bonus: 5.0,
            expert_overlap_weight: 12.0,
            rtt_penalty_per_ms: 0.25,
            queue_depth_penalty: 8.0,
            cold_expert_penalty_ms: 18.0,
            base_decode_overhead_ms: 4.0,
            default_prefill_tok_per_sec: 2_500.0,
        }
    }
}

impl AffinityScoringConfig {
    /// Preset for hybrid Gated DeltaNet SSM models (e.g. `qwen4exp`) where warm prefix
    /// prefill skip requires a matching CoW DeltaNet SSM checkpoint.
    pub fn hybrid_deltanet() -> Self {
        Self {
            requires_ssm_checkpoint: true,
            ..Self::default()
        }
    }
}

/// Ranked affinity evaluation for a single [`AffinityCandidate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotAffinityScore {
    /// Candidate node identifier.
    pub node_id: String,
    /// Candidate slot identifier (`id_slot`).
    pub slot_id: u32,
    /// Original index of this candidate in the input `candidates` slice.
    pub candidate_index: usize,
    /// Exact number of leading prompt tokens matching cached 16-token KV pages.
    pub exact_matched_tokens: usize,
    /// Deepest CoW DeltaNet SSM checkpoint token offset within `exact_matched_tokens`.
    pub ssm_checkpoint_tokens: usize,
    /// Whether a CoW DeltaNet SSM checkpoint is available along the matched prefix.
    pub has_ssm_checkpoint: bool,
    /// Resident MoE hot-expert overlap ratio (`0.0..=1.0`) against `expected_experts`.
    pub expert_overlap_ratio: f64,
    /// Composite routing score (higher is better).
    pub composite_score: f64,
    /// Estimated warm-turn time-to-first-token (TTFT) in milliseconds (lower is better).
    pub estimated_warm_ttft_ms: f64,
}

/// Lock-free router combining exact 16-token Radix-KV prefix matching, CoW DeltaNet SSM
/// checkpoint awareness, and 512-bit hot-expert bitmap affinity.
#[derive(Debug, Clone)]
pub struct RadixAffinityRouter {
    index: Arc<RadixAffinityIndex>,
    config: AffinityScoringConfig,
}

impl RadixAffinityRouter {
    /// Creates a router backed by `index` using default scoring weights.
    pub fn new(index: Arc<RadixAffinityIndex>) -> Self {
        Self {
            index,
            config: AffinityScoringConfig::default(),
        }
    }

    /// Creates a router backed by `index` with custom [`AffinityScoringConfig`].
    pub fn with_config(index: Arc<RadixAffinityIndex>, config: AffinityScoringConfig) -> Self {
        Self { index, config }
    }

    /// Returns a reference to the underlying lock-free [`RadixAffinityIndex`].
    #[inline]
    pub fn index(&self) -> &Arc<RadixAffinityIndex> {
        &self.index
    }

    /// Returns the active [`AffinityScoringConfig`].
    #[inline]
    pub fn config(&self) -> AffinityScoringConfig {
        self.config
    }

    /// Scores and ranks all `candidates` for `prompt_tokens` and optional `expected_experts`.
    ///
    /// Returned candidates are ordered best-first by `composite_score` (descending), breaking
    /// ties by `exact_matched_tokens`, `has_ssm_checkpoint`, `expert_overlap_ratio`, lower
    /// `estimated_warm_ttft_ms`, and deterministic `(node_id, slot_id)`.
    pub fn score_candidates(
        &self,
        prompt_tokens: &[u32],
        expected_experts: Option<&ExpertAffinityBitmap>,
        candidates: &[AffinityCandidate],
    ) -> Vec<SlotAffinityScore> {
        let mut out = Vec::with_capacity(candidates.len());
        self.score_candidates_into(prompt_tokens, expected_experts, candidates, &mut out);
        out
    }

    /// Scores and ranks `candidates` into a caller-owned `out` buffer, eliminating output
    /// vector reallocation on repeated hot-path routing calls.
    pub fn score_candidates_into(
        &self,
        prompt_tokens: &[u32],
        expected_experts: Option<&ExpertAffinityBitmap>,
        candidates: &[AffinityCandidate],
        out: &mut Vec<SlotAffinityScore>,
    ) {
        out.clear();
        if candidates.is_empty() {
            return;
        }
        out.reserve(candidates.len());

        let num_pages = prompt_tokens.len() / KV_PAGE_TOKENS;
        let mut stack_hashes = [PagePrefixHash::default(); STACK_MAX_PAGES];
        let mut heap_hashes = Vec::new();
        let prompt_hashes: &[PagePrefixHash] = if num_pages <= STACK_MAX_PAGES {
            let written = fill_page_prefix_hashes(prompt_tokens, &mut stack_hashes[..num_pages]);
            &stack_hashes[..written]
        } else {
            heap_hashes.resize(num_pages, PagePrefixHash::default());
            let written = fill_page_prefix_hashes(prompt_tokens, &mut heap_hashes);
            &heap_hashes[..written]
        };

        self.score_with_hashes(
            prompt_tokens.len(),
            prompt_hashes,
            expected_experts,
            candidates,
            out,
        );
    }

    /// Convenience wrapper that scores `candidates` directly from raw prompt text using
    /// [`tokenize_text_fnv1a_fallback`].
    pub fn score_text_candidates(
        &self,
        prompt_text: &str,
        expected_experts: Option<&ExpertAffinityBitmap>,
        candidates: &[AffinityCandidate],
    ) -> Vec<SlotAffinityScore> {
        let tokens = tokenize_text_fnv1a_fallback(prompt_text);
        self.score_candidates(&tokens, expected_experts, candidates)
    }

    /// Returns the highest-ranked candidate index and its key metrics without allocating
    /// a `Vec<SlotAffinityScore>` or cloning candidate `node_id` strings.
    ///
    /// Designed for ultra-low-latency (`< 1 us`) hot-path routing decisions.
    pub fn select_best_candidate_index(
        &self,
        prompt_tokens: &[u32],
        expected_experts: Option<&ExpertAffinityBitmap>,
        candidates: &[AffinityCandidate],
    ) -> Option<usize> {
        if candidates.is_empty() {
            return None;
        }

        let num_pages = prompt_tokens.len() / KV_PAGE_TOKENS;
        let mut stack_hashes = [PagePrefixHash::default(); STACK_MAX_PAGES];
        let mut heap_hashes = Vec::new();
        let prompt_hashes: &[PagePrefixHash] = if num_pages <= STACK_MAX_PAGES {
            let written = fill_page_prefix_hashes(prompt_tokens, &mut stack_hashes[..num_pages]);
            &stack_hashes[..written]
        } else {
            heap_hashes.resize(num_pages, PagePrefixHash::default());
            let written = fill_page_prefix_hashes(prompt_tokens, &mut heap_hashes);
            &heap_hashes[..written]
        };

        let guard = self.index.read_guard();
        let table = guard.table;
        let prompt_len = prompt_tokens.len();
        let has_expected_experts = expected_experts.is_some_and(|e| !e.is_empty());

        let mut best_idx = 0usize;
        let mut best_metrics: Option<RawCandidateMetrics> = None;

        for (candidate_index, candidate) in candidates.iter().enumerate() {
            let metrics = self.evaluate_candidate(
                table,
                prompt_len,
                prompt_hashes,
                expected_experts,
                has_expected_experts,
                candidate,
            );
            let is_better = match best_metrics {
                None => true,
                Some(prev) => compare_raw_metrics(
                    &metrics,
                    candidate,
                    &prev,
                    &candidates[best_idx],
                ) == CmpOrdering::Less,
            };
            if is_better {
                best_idx = candidate_index;
                best_metrics = Some(metrics);
            }
        }

        Some(best_idx)
    }

    fn score_with_hashes(
        &self,
        prompt_len: usize,
        prompt_hashes: &[PagePrefixHash],
        expected_experts: Option<&ExpertAffinityBitmap>,
        candidates: &[AffinityCandidate],
        out: &mut Vec<SlotAffinityScore>,
    ) {
        let guard = self.index.read_guard();
        let table = guard.table;
        let has_expected_experts = expected_experts.is_some_and(|e| !e.is_empty());

        for (candidate_index, candidate) in candidates.iter().enumerate() {
            let m = self.evaluate_candidate(
                table,
                prompt_len,
                prompt_hashes,
                expected_experts,
                has_expected_experts,
                candidate,
            );
            out.push(SlotAffinityScore {
                node_id: candidate.node_id.clone(),
                slot_id: candidate.slot_id,
                candidate_index,
                exact_matched_tokens: m.exact_matched_tokens,
                ssm_checkpoint_tokens: m.ssm_checkpoint_tokens,
                has_ssm_checkpoint: m.has_ssm_checkpoint,
                expert_overlap_ratio: m.expert_overlap_ratio,
                composite_score: m.composite_score,
                estimated_warm_ttft_ms: m.estimated_warm_ttft_ms,
            });
        }

        out.sort_by(compare_scores_descending);
    }

    #[inline]
    fn evaluate_candidate(
        &self,
        table: &IndexTable,
        prompt_len: usize,
        prompt_hashes: &[PagePrefixHash],
        expected_experts: Option<&ExpertAffinityBitmap>,
        has_expected_experts: bool,
        candidate: &AffinityCandidate,
    ) -> RawCandidateMetrics {
        let cfg = &self.config;
        let (matched_pages, deepest_ssm_page, expert_overlap_ratio) =
            if let Some(rec) = table.get(&candidate.node_id, candidate.slot_id) {
                let matched = rec.longest_matching_pages(prompt_hashes);
                let ssm_page = rec.deepest_ssm_page(matched);
                let overlap = match expected_experts {
                    Some(exp) => rec.hot_experts.overlap_ratio(exp),
                    None => 0.0,
                };
                (matched, ssm_page, overlap)
            } else {
                (0, 0, 0.0)
            };

        let exact_matched_tokens = matched_pages * KV_PAGE_TOKENS;
        let ssm_checkpoint_tokens = deepest_ssm_page * KV_PAGE_TOKENS;
        let has_ssm_checkpoint = deepest_ssm_page > 0;

        let reusable_tokens = if cfg.requires_ssm_checkpoint {
            ssm_checkpoint_tokens
        } else {
            exact_matched_tokens
        };

        let prefix_ratio = if prompt_len > 0 {
            (reusable_tokens.min(prompt_len) as f64) / (prompt_len as f64)
        } else {
            0.0
        };

        let ssm_score = if has_ssm_checkpoint && exact_matched_tokens > 0 {
            let coverage = ssm_checkpoint_tokens as f64 / exact_matched_tokens as f64;
            let exact_bonus = if deepest_ssm_page == matched_pages {
                cfg.ssm_exact_depth_bonus
            } else {
                0.0
            };
            cfg.ssm_checkpoint_bonus * coverage + exact_bonus
        } else {
            0.0
        };

        let rtt_ms = candidate.rtt_ms.max(0.0);
        let composite_score = prefix_ratio * cfg.prefix_match_weight
            + ssm_score
            + expert_overlap_ratio * cfg.expert_overlap_weight
            - rtt_ms * cfg.rtt_penalty_per_ms
            - (candidate.queue_depth as f64) * cfg.queue_depth_penalty;

        let uncached_tokens = prompt_len.saturating_sub(reusable_tokens);
        let prefill_rate = if candidate.prefill_tok_per_sec > 0.0 {
            candidate.prefill_tok_per_sec
        } else {
            cfg.default_prefill_tok_per_sec
        };
        let prefill_ms = (uncached_tokens as f64 / prefill_rate) * 1_000.0;
        let expert_fault_ms = if has_expected_experts {
            (1.0 - expert_overlap_ratio) * cfg.cold_expert_penalty_ms
        } else {
            0.0
        };
        let estimated_warm_ttft_ms =
            cfg.base_decode_overhead_ms + rtt_ms + prefill_ms + expert_fault_ms;

        RawCandidateMetrics {
            exact_matched_tokens,
            ssm_checkpoint_tokens,
            has_ssm_checkpoint,
            expert_overlap_ratio,
            composite_score,
            estimated_warm_ttft_ms,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RawCandidateMetrics {
    exact_matched_tokens: usize,
    ssm_checkpoint_tokens: usize,
    has_ssm_checkpoint: bool,
    expert_overlap_ratio: f64,
    composite_score: f64,
    estimated_warm_ttft_ms: f64,
}

#[inline]
fn compare_raw_metrics(
    a: &RawCandidateMetrics,
    cand_a: &AffinityCandidate,
    b: &RawCandidateMetrics,
    cand_b: &AffinityCandidate,
) -> CmpOrdering {
    b.composite_score
        .total_cmp(&a.composite_score)
        .then_with(|| b.exact_matched_tokens.cmp(&a.exact_matched_tokens))
        .then_with(|| b.has_ssm_checkpoint.cmp(&a.has_ssm_checkpoint))
        .then_with(|| b.ssm_checkpoint_tokens.cmp(&a.ssm_checkpoint_tokens))
        .then_with(|| b.expert_overlap_ratio.total_cmp(&a.expert_overlap_ratio))
        .then_with(|| a.estimated_warm_ttft_ms.total_cmp(&b.estimated_warm_ttft_ms))
        .then_with(|| cand_a.node_id.cmp(&cand_b.node_id))
        .then_with(|| cand_a.slot_id.cmp(&cand_b.slot_id))
}

#[inline]
fn compare_scores_descending(a: &SlotAffinityScore, b: &SlotAffinityScore) -> CmpOrdering {
    b.composite_score
        .total_cmp(&a.composite_score)
        .then_with(|| b.exact_matched_tokens.cmp(&a.exact_matched_tokens))
        .then_with(|| b.has_ssm_checkpoint.cmp(&a.has_ssm_checkpoint))
        .then_with(|| b.ssm_checkpoint_tokens.cmp(&a.ssm_checkpoint_tokens))
        .then_with(|| b.expert_overlap_ratio.total_cmp(&a.expert_overlap_ratio))
        .then_with(|| a.estimated_warm_ttft_ms.total_cmp(&b.estimated_warm_ttft_ms))
        .then_with(|| a.node_id.cmp(&b.node_id))
        .then_with(|| a.slot_id.cmp(&b.slot_id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use oflo_engine::{
        arch::{ModelArchKind, ModelHyperParams},
        compile_execution_plan, HardwareBudgetSpec, LoadPhase, OfloEngine, ReferenceCpuBackend,
        StartupProgress,
    };
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    fn make_prompt(len: usize, seed: u32) -> Vec<u32> {
        (0..len)
            .map(|i| seed.wrapping_mul(1_664_525).wrapping_add(i as u32 + 17))
            .collect()
    }

    fn make_diverging_prompt(base: &[u32], match_tokens: usize, tail_seed: u32) -> Vec<u32> {
        let mut out = base.to_vec();
        for (idx, tok) in out.iter_mut().enumerate().skip(match_tokens) {
            *tok = tail_seed
                .wrapping_mul(2_269_547)
                .wrapping_add(idx as u32 + 999);
        }
        out
    }

    fn synthetic_oflo_engine() -> OfloEngine {
        let hyper = ModelHyperParams {
            arch: ModelArchKind::Qwen4Exp,
            raw_arch_name: "qwen4exp".to_string(),
            model_name: "qwen4-affinity-test".to_string(),
            vocab_size: 64,
            block_count: 2,
            backbone_blocks: 2,
            nextn_predict_layers: 0,
            context_length: 512,
            embedding_length: 64,
            head_count: 4,
            head_count_kv: 2,
            key_length: 16,
            value_length: 16,
            feed_forward_length: 128,
            expert_count: 4,
            expert_used_count: 2,
            expert_ffn_length: 64,
            shared_ffn_length: 64,
            rope_dim: 16,
            rope_freq_base: 10_000.0,
            rope_sections: [4, 4, 4, 4],
            rms_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 16,
            ssm_group_count: 2,
            ssm_time_step_rank: 2,
            ssm_inner_size: 32,
            recurrent_layers: vec![true, false],
            full_attention_interval: 2,
            indexer_head_count: 0,
            indexer_key_length: 0,
            indexer_top_k: 0,
            compress_ratios: Vec::new(),
            kv_lora_rank: 0,
            q_lora_rank: 0,
            leading_dense_blocks: 0,
            hyper_connection: None,
            ple: None,
            engram: None,
        };
        let budget = HardwareBudgetSpec::default();
        let plan = compile_execution_plan(hyper, &budget, &[]);
        let backend = Arc::new(ReferenceCpuBackend::from_plan(&plan));
        let vocab: Vec<String> = (0..64)
            .map(|i| match i {
                0 => "<bos>".to_string(),
                1 => "<eos>".to_string(),
                2 => "system".to_string(),
                3 => " prompt".to_string(),
                4 => " radix".to_string(),
                5 => " cache".to_string(),
                _ => format!(" t{i}"),
            })
            .collect();
        let startup = Arc::new(StartupProgress::new());
        startup.set(LoadPhase::Ready);
        OfloEngine::with_backend(plan, backend, vocab, 0, 1, startup)
    }

    #[test]
    fn expert_bitmap_512_popcount_overlap_and_bounds() {
        let mut resident = ExpertAffinityBitmap::empty();
        assert!(resident.is_empty());
        assert_eq!(resident.count(), 0);

        for id in [0usize, 63, 64, 127, 255, 256, 384, 511, 512, 999] {
            resident.set(id);
        }
        // Out-of-range 512 and 999 must be ignored cleanly.
        assert_eq!(resident.count(), 8);
        assert!(resident.contains(0));
        assert!(resident.contains(511));
        assert!(!resident.contains(512));

        let expected = ExpertAffinityBitmap::from_experts([0, 64, 255, 511, 100, 200, 300, 400]);
        assert_eq!(resident.overlap_count(&expected), 4);
        assert!((resident.overlap_ratio(&expected) - 0.5).abs() < 1e-12);
        assert!((resident.jaccard_similarity(&expected) - (4.0 / 12.0)).abs() < 1e-12);

        resident.clear(511);
        assert!(!resident.contains(511));
        assert_eq!(resident.count(), 7);
        assert_eq!(resident.overlap_ratio(&ExpertAffinityBitmap::empty()), 0.0);
    }

    #[test]
    fn exact_longest_prefix_match_ranks_candidates_accurately() {
        let index = Arc::new(RadixAffinityIndex::new());
        let prompt = make_prompt(4_096, 42);

        // Slot 0: matches 512 tokens
        index.update_slot_tokens(
            "local",
            0,
            &make_diverging_prompt(&prompt, 512, 10),
            &[],
            ExpertAffinityBitmap::empty(),
        );
        // Slot 1: matches 3,072 tokens (longest exact prefix)
        index.update_slot_tokens(
            "local",
            1,
            &make_diverging_prompt(&prompt, 3_072, 20),
            &[],
            ExpertAffinityBitmap::empty(),
        );
        // Slot 2: matches 1,540 tokens -> 96 full 16-token pages = 1,536 exact tokens
        index.update_slot_tokens(
            "local",
            2,
            &make_diverging_prompt(&prompt, 1_540, 30),
            &[],
            ExpertAffinityBitmap::empty(),
        );
        // Slot 3: cold unrelated prompt
        index.update_slot_tokens(
            "local",
            3,
            &make_prompt(2_048, 777),
            &[],
            ExpertAffinityBitmap::empty(),
        );

        let candidates = vec![
            AffinityCandidate::local("local", 0),
            AffinityCandidate::local("local", 1),
            AffinityCandidate::local("local", 2),
            AffinityCandidate::local("local", 3),
        ];

        let router = RadixAffinityRouter::new(index);
        let ranked = router.score_candidates(&prompt, None, &candidates);

        assert_eq!(ranked.len(), 4);
        assert_eq!(ranked[0].slot_id, 1);
        assert_eq!(ranked[0].exact_matched_tokens, 3_072);
        assert_eq!(ranked[1].slot_id, 2);
        assert_eq!(ranked[1].exact_matched_tokens, 1_536);
        assert_eq!(ranked[2].slot_id, 0);
        assert_eq!(ranked[2].exact_matched_tokens, 512);
        assert_eq!(ranked[3].slot_id, 3);
        assert_eq!(ranked[3].exact_matched_tokens, 0);

        assert!(ranked[0].composite_score > ranked[1].composite_score);
        assert!(ranked[1].composite_score > ranked[2].composite_score);
        assert!(ranked[2].composite_score > ranked[3].composite_score);
        assert!(ranked[0].estimated_warm_ttft_ms < ranked[3].estimated_warm_ttft_ms);
    }

    #[test]
    fn cow_deltanet_ssm_checkpoint_breaks_equal_prefix_ties() {
        let index = Arc::new(RadixAffinityIndex::new());
        let prompt = make_prompt(2_048, 99);
        let shared_prefix = make_diverging_prompt(&prompt, 1_024, 500);

        // Slot 0: 1,024 matched tokens, NO SSM checkpoint
        index.update_slot_tokens("local", 0, &shared_prefix, &[], ExpertAffinityBitmap::empty());
        // Slot 1: 1,024 matched tokens, stale SSM checkpoint at 512 tokens
        index.update_slot_tokens(
            "local",
            1,
            &shared_prefix,
            &[512],
            ExpertAffinityBitmap::empty(),
        );
        // Slot 2: 1,024 matched tokens, exact-depth CoW DeltaNet SSM checkpoint at 1,024 tokens
        index.update_slot_tokens(
            "local",
            2,
            &shared_prefix,
            &[512, 1_024],
            ExpertAffinityBitmap::empty(),
        );
        // Slot 3: 1,024 matched tokens, checkpoint only at 1,536 (past divergence -> unusable!)
        index.update_slot_tokens(
            "local",
            3,
            &shared_prefix,
            &[1_536],
            ExpertAffinityBitmap::empty(),
        );

        let candidates = vec![
            AffinityCandidate::local("local", 0),
            AffinityCandidate::local("local", 1),
            AffinityCandidate::local("local", 2),
            AffinityCandidate::local("local", 3),
        ];

        // Default config: SSM tie-break strictly orders exact SSM > partial SSM > no usable SSM.
        let router = RadixAffinityRouter::new(Arc::clone(&index));
        let ranked = router.score_candidates(&prompt, None, &candidates);
        assert_eq!(ranked[0].slot_id, 2);
        assert!(ranked[0].has_ssm_checkpoint);
        assert_eq!(ranked[0].ssm_checkpoint_tokens, 1_024);

        assert_eq!(ranked[1].slot_id, 1);
        assert!(ranked[1].has_ssm_checkpoint);
        assert_eq!(ranked[1].ssm_checkpoint_tokens, 512);

        // Slot 3 had checkpoint only beyond divergence (1536 > 1024), so unusable.
        let slot3 = ranked.iter().find(|s| s.slot_id == 3).unwrap();
        assert!(!slot3.has_ssm_checkpoint);
        assert_eq!(slot3.ssm_checkpoint_tokens, 0);

        // Hybrid DeltaNet config: warm TTFT reflects exact reusable SSM depth.
        let hybrid_router =
            RadixAffinityRouter::with_config(index, AffinityScoringConfig::hybrid_deltanet());
        let hybrid_ranked = hybrid_router.score_candidates(&prompt, None, &candidates);
        assert_eq!(hybrid_ranked[0].slot_id, 2);
        assert!(hybrid_ranked[0].estimated_warm_ttft_ms < hybrid_ranked[1].estimated_warm_ttft_ms);
        assert!(hybrid_ranked[1].estimated_warm_ttft_ms < hybrid_ranked[2].estimated_warm_ttft_ms);
    }

    #[test]
    fn hot_expert_bitmap_preference_wins_on_equal_kv_state() {
        let index = Arc::new(RadixAffinityIndex::new());
        let prompt = make_prompt(1_024, 314);
        let prefix = make_diverging_prompt(&prompt, 512, 77);
        let expected = ExpertAffinityBitmap::from_experts([3, 19, 65, 130, 255, 390, 450, 511]);

        let hot_a = ExpertAffinityBitmap::from_experts([3, 19, 65, 130, 255, 390, 450]); // 7/8
        let hot_b = ExpertAffinityBitmap::from_experts([3, 19, 10, 20, 30, 40]); // 2/8
        let hot_c = ExpertAffinityBitmap::from_experts([1, 2, 4, 5]); // 0/8

        index.update_slot_tokens("local", 0, &prefix, &[512], hot_c);
        index.update_slot_tokens("local", 1, &prefix, &[512], hot_b);
        index.update_slot_tokens("local", 2, &prefix, &[512], hot_a);

        let candidates = vec![
            AffinityCandidate::local("local", 0),
            AffinityCandidate::local("local", 1),
            AffinityCandidate::local("local", 2),
        ];

        let router = RadixAffinityRouter::new(index);
        let ranked = router.score_candidates(&prompt, Some(&expected), &candidates);

        assert_eq!(ranked[0].slot_id, 2);
        assert!((ranked[0].expert_overlap_ratio - 0.875).abs() < 1e-12);
        assert_eq!(ranked[1].slot_id, 1);
        assert!((ranked[1].expert_overlap_ratio - 0.25).abs() < 1e-12);
        assert_eq!(ranked[2].slot_id, 0);
        assert_eq!(ranked[2].expert_overlap_ratio, 0.0);
        assert!(ranked[0].composite_score > ranked[1].composite_score);
        assert!(ranked[1].composite_score > ranked[2].composite_score);
        assert!(ranked[0].estimated_warm_ttft_ms < ranked[2].estimated_warm_ttft_ms);
    }

    #[test]
    fn tokenize_for_affinity_and_fnv1a_fallback_preserve_prefix_alignment() {
        let engine = synthetic_oflo_engine();
        let prefix = "system prompt radix cache";
        let full = "system prompt radix cache t10 t11";

        let t_prefix = tokenize_for_affinity(&engine, prefix);
        let t_full = tokenize_for_affinity(&engine, full);
        assert!(!t_prefix.is_empty());
        assert!(t_full.len() >= t_prefix.len());
        assert_eq!(&t_full[..t_prefix.len()], &t_prefix[..]);

        // FNV-1a raw text fallback must preserve shared 16-token (64-byte) page prefix hashes.
        let shared_text = "You are a helpful systems architect working on lock-free KV radix caches. ".repeat(4);
        let turn_a = format!("{shared_text}Question A: optimize prefill.");
        let turn_b = format!("{shared_text}Question B: measure latency.");

        let index = Arc::new(RadixAffinityIndex::new());
        index.upsert_snapshot(SlotKvSnapshot::from_text(
            "local",
            0,
            &turn_a,
            &[64],
            ExpertAffinityBitmap::empty(),
        ));
        let router = RadixAffinityRouter::new(index);
        let candidates = vec![AffinityCandidate::local("local", 0)];
        let scores = router.score_text_candidates(&turn_b, None, &candidates);
        assert_eq!(scores.len(), 1);
        assert!(
            scores[0].exact_matched_tokens >= 64,
            "expected shared raw text prefix to match >= 64 pseudo-tokens, got {}",
            scores[0].exact_matched_tokens
        );
        assert!(scores[0].has_ssm_checkpoint);
    }

    #[test]
    fn lock_free_concurrent_reads_and_writes_remain_consistent() {
        let index = Arc::new(RadixAffinityIndex::new());
        let prompt = make_prompt(512, 7);
        let half_match = make_diverging_prompt(&prompt, 256, 33);

        index.update_slot_tokens(
            "local",
            0,
            &half_match,
            &[256],
            ExpertAffinityBitmap::from_experts([1, 2, 3, 4]),
        );

        let done = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let idx = Arc::clone(&index);
            let p = prompt.clone();
            let stop = Arc::clone(&done);
            readers.push(std::thread::spawn(move || {
                let router = RadixAffinityRouter::new(idx);
                let cands = vec![AffinityCandidate::local("local", 0)];
                let expected = ExpertAffinityBitmap::from_experts([1, 2, 3, 4]);
                let mut out = Vec::with_capacity(1);
                while !stop.load(Ordering::Relaxed) {
                    router.score_candidates_into(&p, Some(&expected), &cands, &mut out);
                    assert_eq!(out.len(), 1);
                    // Must always observe a coherent snapshot (either 256 or 512 matched tokens).
                    assert!(
                        out[0].exact_matched_tokens == 256 || out[0].exact_matched_tokens == 512,
                        "torn read observed: {}",
                        out[0].exact_matched_tokens
                    );
                }
            }));
        }

        for iter in 0..200u32 {
            let toks = if iter % 2 == 0 { &prompt } else { &half_match };
            let ckpt = if iter % 2 == 0 { 512 } else { 256 };
            index.update_slot_tokens(
                "local",
                0,
                toks,
                &[ckpt],
                ExpertAffinityBitmap::from_experts([1, 2, 3, 4]),
            );
        }

        done.store(true, Ordering::Relaxed);
        for h in readers {
            h.join().expect("reader thread panicked");
        }

        assert_eq!(index.prune_node("local"), 1);
        assert!(index.is_empty());
    }

    #[test]
    fn sub_5us_median_lookup_on_4096_token_prompt_across_5_slots_and_4_lan_nodes() {
        let index = Arc::new(RadixAffinityIndex::new());
        let prompt_4k = make_prompt(4_096, 2026);
        let expected_experts =
            ExpertAffinityBitmap::from_experts([2, 17, 64, 128, 199, 255, 384, 511]);

        let mut candidates = Vec::with_capacity(9);

        // 5 local slots with varying prefix depths, SSM checkpoints, and expert overlap.
        let local_depths = [512usize, 1_536, 3_584, 2_048, 0];
        for (slot_id, &depth) in local_depths.iter().enumerate() {
            let cached = if depth == 0 {
                make_prompt(1_024, 9000 + slot_id as u32)
            } else {
                make_diverging_prompt(&prompt_4k, depth, 100 + slot_id as u32)
            };
            let ssm = if depth >= 1_024 {
                vec![depth / 2, depth]
            } else {
                Vec::new()
            };
            let hot = if slot_id == 2 {
                ExpertAffinityBitmap::from_experts([2, 17, 64, 128, 199, 255, 384])
            } else {
                ExpertAffinityBitmap::from_experts([2, 17])
            };
            index.update_slot_tokens("local", slot_id as u32, &cached, &ssm, hot);
            candidates.push(AffinityCandidate::local("local", slot_id as u32));
        }

        // 4 remote LAN nodes (slot 0 on each) with realistic LAN RTTs.
        let lan_specs = [
            ("lan-node-1", 1.2f64, 2_560usize, true),
            ("lan-node-2", 1.8f64, 3_840usize, true), // highest prefix hit across cluster
            ("lan-node-3", 2.5f64, 1_024usize, false),
            ("lan-node-4", 0.9f64, 0usize, false),
        ];
        for (idx, &(node_id, rtt_ms, depth, has_ssm)) in lan_specs.iter().enumerate() {
            let cached = if depth == 0 {
                make_prompt(512, 8000 + idx as u32)
            } else {
                make_diverging_prompt(&prompt_4k, depth, 300 + idx as u32)
            };
            let ssm = if has_ssm && depth > 0 {
                vec![depth]
            } else {
                Vec::new()
            };
            let hot = if idx == 1 {
                expected_experts
            } else {
                ExpertAffinityBitmap::from_experts([64, 128])
            };
            index.update_slot_tokens(node_id, 0, &cached, &ssm, hot);
            candidates.push(AffinityCandidate::remote(node_id, 0, rtt_ms));
        }

        assert_eq!(candidates.len(), 9);
        let router = RadixAffinityRouter::new(index);

        // Verify exact winner correctness first.
        let ranked = router.score_candidates(&prompt_4k, Some(&expected_experts), &candidates);
        assert_eq!(ranked.len(), 9);
        assert_eq!(ranked[0].node_id, "lan-node-2");
        assert_eq!(ranked[0].exact_matched_tokens, 3_840);
        assert!(ranked[0].has_ssm_checkpoint);
        assert!((ranked[0].expert_overlap_ratio - 1.0).abs() < 1e-12);
        assert_eq!(ranked[1].node_id, "local");
        assert_eq!(ranked[1].slot_id, 2);
        assert_eq!(ranked[1].exact_matched_tokens, 3_584);

        let best_idx = router
            .select_best_candidate_index(&prompt_4k, Some(&expected_experts), &candidates)
            .expect("non-empty candidates");
        assert_eq!(candidates[best_idx].node_id, "lan-node-2");

        // Measure median-of-9-batches latency for both full `score_candidates` and zero-alloc
        // `select_best_candidate_index` on 4,096 tokens x (5 local slots + 4 LAN nodes).
        let batches = if cfg!(debug_assertions) { 5usize } else { 9usize };
        let batch_iters = if cfg!(debug_assertions) { 32usize } else { 1_024usize };

        fn measure_median_us(batches: usize, batch_iters: usize, mut f: impl FnMut()) -> f64 {
            let mut samples = Vec::with_capacity(batches);
            for _ in 0..batches {
                let t0 = Instant::now();
                for _ in 0..batch_iters {
                    f();
                }
                samples.push(t0.elapsed().as_secs_f64() * 1e6 / batch_iters as f64);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[samples.len() / 2]
        }

        let mut reusable_out = Vec::with_capacity(candidates.len());
        let score_into_us = measure_median_us(batches, batch_iters, || {
            router.score_candidates_into(
                &prompt_4k,
                Some(&expected_experts),
                &candidates,
                &mut reusable_out,
            );
            std::hint::black_box(reusable_out[0].composite_score);
        });

        let score_vec_us = measure_median_us(batches, batch_iters, || {
            let res = router.score_candidates(&prompt_4k, Some(&expected_experts), &candidates);
            std::hint::black_box(res[0].composite_score);
        });

        let select_best_us = measure_median_us(batches, batch_iters, || {
            let idx = router.select_best_candidate_index(
                &prompt_4k,
                Some(&expected_experts),
                &candidates,
            );
            std::hint::black_box(idx);
        });

        eprintln!(
            "[radix_affinity bench 4096tok x 9cands] score_candidates={score_vec_us:.3} us | score_candidates_into={score_into_us:.3} us | select_best={select_best_us:.3} us"
        );

        if !cfg!(debug_assertions) {
            assert!(
                score_vec_us < 5.0,
                "score_candidates exceeded 5 us target: {score_vec_us:.3} us"
            );
            assert!(
                score_into_us < 5.0,
                "score_candidates_into exceeded 5 us target: {score_into_us:.3} us"
            );
            assert!(
                select_best_us < 5.0,
                "select_best_candidate_index exceeded 5 us target: {select_best_us:.3} us"
            );
        }
    }
}
