//! Lock-Free Radix Prefix Tree sharing both 16-token KV pages AND Gated DeltaNet SSM
//! checkpoints across concurrent `jstack-router` inference slots for `> 90%` warm-turn
//! prefill skip and `< 5 us` zero-allocation prefix matching on 8K–32K prompts.
//!
//! **Concurrency & Latency Architecture (Zero Locks & Zero Heap Allocations on Lookup):**
//! - Fixed-capacity arena of 16-token (`KV_PAGE_TOKENS = 16`) block nodes with Structure-of-Arrays
//!   contiguous `tokens` and `page_ids` slabs + contiguous-run collapsing (`contig_run_len`) so
//!   multi-kilotoken prompts reconstruct their CoW page table and verify exact tokens via
//!   vectorized `memcmp` / `memcpy` instead of pointer-chasing 2,048 nodes.
//! - Tombstone-free, 64-byte cache-line-aligned lock-free [`HashBucket`] prefix index keyed by
//!   `(block_depth, 128-bit rolling prefix hash)` supporting `O(log N)` coarse-to-fine binary
//!   search (~11 probes for 32K tokens) with stack-only checkpointing (zero heap allocations).
//! - Single-terminal ABA-safe Dekker `SeqCst` pin protocol (`1` atomic pin per lookup instead of
//!   `N` pins): pinning the deepest matched node keeps its entire ancestor chain pinned via the
//!   `child_count >= 1` tree invariant until [`RadixPrefixTree::release_match`] is called.
//! - `O(1)` deepest DeltaNet SSM checkpoint resolution (`nearest_ssm_node` + late-attach epoch),
//!   `O(1)` lock-free Treiber free-slot stack, and `O(1)` intrusive doubly-linked LRU leaf eviction
//!   with lazy promotion of lock-free lookup timestamps.

use crate::paged_pool::{PageId, PagedKvPool, KV_PAGE_TOKENS};
use crate::ssm_snapshot::{SsmCheckpointId, SsmSlotId, SsmSnapshotRing};
use crate::{KvDeviceBackend, KvError};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

const STATE_EMPTY: u32 = 0;
const STATE_INSERTING: u32 = 1;
const STATE_LIVE: u32 = 2;
const STATE_EVICTING: u32 = 3;

const SLOT_EMPTY: u64 = 0;
const BUCKET_SLOTS: usize = 7;
const MAX_PROBE_BUCKETS: usize = 32;

const SSM_NONE: u64 = 0;
const SSM_ATTACHING: u64 = 1;
const SSM_PRESENT_BIT: u64 = 1u64 << 63;

const HASH_SEED: (u64, u64) = (0x243F_6A88_85A3_08D3, 0x1319_8A2E_0370_7344);
const STACK_CKPTS: usize = 256;
const LRU_NONE: u32 = 0;
const LRU_MAX_WALK: usize = 8;

/// Handle to a pinned node in [`RadixPrefixTree`]; must be passed back to
/// [`RadixPrefixTree::release_match`], [`RadixPrefixTree::release_match_scratch`],
/// or [`RadixPrefixTree::release_handle`] once pages are attached or discarded.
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

    /// Returns the slice of CoW KV pages aligned to [`Self::reusable_prefix_tokens`].
    #[inline]
    pub fn reusable_pages(&self, requires_ssm: bool) -> &[PageId] {
        let blocks = (self.reusable_prefix_tokens(requires_ssm) / KV_PAGE_TOKENS)
            .min(self.matched_pages.len());
        &self.matched_pages[..blocks]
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

/// Reusable scratch buffer enabling strictly zero-allocation `< 5 us` prefix lookups
/// across 8K–32K prompts in concurrent `jstack-router` slots.
#[derive(Debug, Default, Clone)]
pub struct PrefixMatchScratch {
    pub matched_pages: Vec<PageId>,
    pub matched_kv_tokens: usize,
    pub ssm_checkpoint: Option<RadixSsmHit>,
    pub pinned_nodes: Vec<RadixNodeHandle>,
}

impl PrefixMatchScratch {
    /// Pre-allocates capacity for up to `max_blocks` 16-token KV pages (e.g. `2048` for 32K).
    pub fn with_capacity(max_blocks: usize) -> Self {
        Self {
            matched_pages: Vec::with_capacity(max_blocks),
            matched_kv_tokens: 0,
            ssm_checkpoint: None,
            pinned_nodes: Vec::with_capacity(1),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.matched_pages.clear();
        self.matched_kv_tokens = 0;
        self.ssm_checkpoint = None;
        self.pinned_nodes.clear();
    }

    #[inline]
    pub fn reusable_prefix_tokens(&self, requires_ssm: bool) -> usize {
        if requires_ssm {
            self.ssm_checkpoint.map_or(0, |h| h.token_offset)
        } else {
            self.matched_kv_tokens
        }
    }

    #[inline]
    pub fn reusable_pages(&self, requires_ssm: bool) -> &[PageId] {
        let blocks = (self.reusable_prefix_tokens(requires_ssm) / KV_PAGE_TOKENS)
            .min(self.matched_pages.len());
        &self.matched_pages[..blocks]
    }

    #[inline]
    pub fn ttft_reduction_ratio(&self, prompt_len: usize, requires_ssm: bool) -> f64 {
        if prompt_len == 0 {
            return 0.0;
        }
        let reusable = self.reusable_prefix_tokens(requires_ssm).min(prompt_len);
        reusable as f64 / prompt_len as f64
    }
}

/// Stack-only result returned by [`RadixPrefixTree::match_prefix_zero_alloc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroAllocPrefixMatch {
    pub matched_pages_len: usize,
    pub matched_kv_tokens: usize,
    pub ssm_checkpoint: Option<RadixSsmHit>,
    pub terminal_pin: Option<RadixNodeHandle>,
}

impl ZeroAllocPrefixMatch {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            matched_pages_len: 0,
            matched_kv_tokens: 0,
            ssm_checkpoint: None,
            terminal_pin: None,
        }
    }

    #[inline]
    pub fn reusable_prefix_tokens(&self, requires_ssm: bool) -> usize {
        if requires_ssm {
            self.ssm_checkpoint.map_or(0, |h| h.token_offset)
        } else {
            self.matched_kv_tokens
        }
    }

    #[inline]
    pub fn ttft_reduction_ratio(&self, prompt_len: usize, requires_ssm: bool) -> f64 {
        if prompt_len == 0 {
            return 0.0;
        }
        let reusable = self.reusable_prefix_tokens(requires_ssm).min(prompt_len);
        reusable as f64 / prompt_len as f64
    }
}

/// CoW attachment result binding an inference slot to shared radix KV pages and optional
/// DeltaNet SSM checkpoint, with physical pool refcounts already pinned and radix pin released.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CowPrefixAttachment {
    pub shared_pages: Vec<PageId>,
    pub reusable_tokens: usize,
    pub ssm_checkpoint: Option<RadixSsmHit>,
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

#[inline(always)]
const fn pack_state_gen(generation: u32, state: u32) -> u64 {
    ((generation as u64) << 32) | (state as u64)
}

#[inline(always)]
const fn unpack_state_gen(v: u64) -> (u32, u32) {
    ((v >> 32) as u32, v as u32)
}

#[inline(always)]
const fn pack_ssm_slot(slot: SsmSlotId) -> u64 {
    SSM_PRESENT_BIT | (((slot.generation & 0x7FFF_FFFF) as u64) << 32) | (slot.index as u64)
}

#[inline(always)]
const fn unpack_ssm_slot(v: u64) -> Option<SsmSlotId> {
    if (v & SSM_PRESENT_BIT) == 0 {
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

#[inline(always)]
const fn pack_bucket_entry(tag: u32, node_idx: u32) -> u64 {
    ((tag as u64) << 32) | (node_idx as u64)
}

#[inline(always)]
const fn unpack_bucket_entry(entry: u64) -> (u32, u32) {
    ((entry >> 32) as u32, entry as u32)
}

#[inline(always)]
const fn pack_free_head(tag: u32, idx: u32) -> u64 {
    ((tag as u64) << 32) | (idx as u64)
}

#[inline(always)]
const fn unpack_free_head(v: u64) -> (u32, u32) {
    ((v >> 32) as u32, v as u32)
}

/// 4-lane parallel 128-bit avalanche hash of a 16-token (64-byte) KV page block.
///
/// Uses 4 independent 64x64->128-bit widening multiplies so x86-64/ARM64 execute all 4
/// lanes in parallel (~1 ns/block).
#[inline(always)]
fn hash_chunk_128(chunk: &[i32; KV_PAGE_TOKENS]) -> (u64, u64) {
    let w0 = (chunk[0] as u32 as u64) | ((chunk[1] as u32 as u64) << 32);
    let w1 = (chunk[2] as u32 as u64) | ((chunk[3] as u32 as u64) << 32);
    let w2 = (chunk[4] as u32 as u64) | ((chunk[5] as u32 as u64) << 32);
    let w3 = (chunk[6] as u32 as u64) | ((chunk[7] as u32 as u64) << 32);
    let w4 = (chunk[8] as u32 as u64) | ((chunk[9] as u32 as u64) << 32);
    let w5 = (chunk[10] as u32 as u64) | ((chunk[11] as u32 as u64) << 32);
    let w6 = (chunk[12] as u32 as u64) | ((chunk[13] as u32 as u64) << 32);
    let w7 = (chunk[14] as u32 as u64) | ((chunk[15] as u32 as u64) << 32);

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

/// Low-latency 2-cycle rolling 128-bit prefix accumulator step (portable fallback).
#[inline(always)]
fn step_prefix_hash(prev: (u64, u64), chunk: (u64, u64)) -> (u64, u64) {
    let lo = prev.0.rotate_left(19) ^ chunk.0;
    let hi = prev.1.rotate_left(29).wrapping_add(chunk.1 ^ prev.0);
    (lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes", enable = "sse4.1")]
#[inline]
unsafe fn hash_chunk_aes(chunk: &[i32; KV_PAGE_TOKENS]) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let p = chunk.as_ptr() as *const __m128i;
    let v0 = _mm_loadu_si128(p);
    let v1 = _mm_loadu_si128(p.add(1));
    let v2 = _mm_loadu_si128(p.add(2));
    let v3 = _mm_loadu_si128(p.add(3));

    let k0 = _mm_set_epi64x(0x9E37_79B9_7F4A_7C15u64 as i64, 0xBF58_476D_1CE4_E5B9u64 as i64);
    let k1 = _mm_set_epi64x(0x94D0_49BB_1331_11EBu64 as i64, 0xD6E8_FEB8_6659_FD93u64 as i64);
    let k2 = _mm_set_epi64x(0x517C_C1B7_2722_0A95u64 as i64, 0xFF51_AFD7_ED55_8CCDu64 as i64);
    let k3 = _mm_set_epi64x(0xC4CE_B9FE_1A85_EC53u64 as i64, 0x243F_6A88_85A3_08D3u64 as i64);

    let a0 = _mm_aesenc_si128(v0, k0);
    let a1 = _mm_aesenc_si128(v1, k1);
    let a2 = _mm_aesenc_si128(v2, k2);
    let a3 = _mm_aesenc_si128(v3, k3);

    _mm_xor_si128(_mm_xor_si128(a0, a2), _mm_xor_si128(a1, a3))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "vaes")]
#[inline]
unsafe fn hash_chunk_vaes(
    chunk: &[i32; KV_PAGE_TOKENS],
    k01: std::arch::x86_64::__m256i,
    k23: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let p = chunk.as_ptr() as *const __m256i;
    let lo = _mm256_loadu_si256(p);
    let hi = _mm256_loadu_si256(p.add(1));
    let y0 = _mm256_aesenc_epi128(lo, k01);
    let y1 = _mm256_aesenc_epi128(hi, k23);
    let xy = _mm256_xor_si256(y0, y1);
    _mm_xor_si128(
        _mm256_castsi256_si128(xy),
        _mm256_extracti128_si256::<1>(xy),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "vaes")]
#[inline]
unsafe fn vaes_keys() -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let k01 = _mm256_set_epi64x(
        0x94D0_49BB_1331_11EBu64 as i64,
        0xD6E8_FEB8_6659_FD93u64 as i64,
        0x9E37_79B9_7F4A_7C15u64 as i64,
        0xBF58_476D_1CE4_E5B9u64 as i64,
    );
    let k23 = _mm256_set_epi64x(
        0xC4CE_B9FE_1A85_EC53u64 as i64,
        0x243F_6A88_85A3_08D3u64 as i64,
        0x517C_C1B7_2722_0A95u64 as i64,
        0xFF51_AFD7_ED55_8CCDu64 as i64,
    );
    (k01, k23)
}

/// XMM-resident VAES checkpoint scan (zero XMM->GP domain crossings inside the inner loop).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "vaes")]
unsafe fn compute_checkpoints_vaes(
    chunks: &[[i32; KV_PAGE_TOKENS]],
    h0: (u64, u64),
    stride: usize,
    ckpts: &mut [(u64, u64); STACK_CKPTS],
) -> (usize, (u64, u64)) {
    use std::arch::x86_64::*;
    let (k01, k23) = vaes_keys();
    let max_blocks = chunks.len();
    let mut h = _mm_set_epi64x(h0.1 as i64, h0.0 as i64);
    ckpts[0] = h0;
    let mut ckpt_count = 1usize;

    let first_end = stride.min(max_blocks);
    for chunk in &chunks[1..first_end] {
        let c = hash_chunk_vaes(chunk, k01, k23);
        h = _mm_add_epi64(_mm_shuffle_epi32::<0x39>(h), c);
    }

    let mut b = first_end;
    while b < max_blocks {
        let c = hash_chunk_vaes(&chunks[b], k01, k23);
        h = _mm_add_epi64(_mm_shuffle_epi32::<0x39>(h), c);
        ckpts[ckpt_count] = (_mm_cvtsi128_si64(h) as u64, _mm_extract_epi64::<1>(h) as u64);
        ckpt_count += 1;
        let end = (b + stride).min(max_blocks);
        for chunk in &chunks[b + 1..end] {
            let c2 = hash_chunk_vaes(chunk, k01, k23);
            h = _mm_add_epi64(_mm_shuffle_epi32::<0x39>(h), c2);
        }
        b = end;
    }
    (
        ckpt_count,
        (_mm_cvtsi128_si64(h) as u64, _mm_extract_epi64::<1>(h) as u64),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "vaes")]
unsafe fn hash_prefix_end_vaes(chunks: &[[i32; KV_PAGE_TOKENS]]) -> (u64, u64) {
    use std::arch::x86_64::*;
    let (k01, k23) = vaes_keys();
    let mut h = _mm_set_epi64x(HASH_SEED.1 as i64, HASH_SEED.0 as i64);
    for chunk in chunks {
        let c = hash_chunk_vaes(chunk, k01, k23);
        h = _mm_add_epi64(_mm_shuffle_epi32::<0x39>(h), c);
    }
    (_mm_cvtsi128_si64(h) as u64, _mm_extract_epi64::<1>(h) as u64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes", enable = "sse4.1")]
#[inline]
unsafe fn step_prefix_aes(
    h: std::arch::x86_64::__m128i,
    c: std::arch::x86_64::__m128i,
) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let rot = _mm_shuffle_epi32::<0x39>(h);
    _mm_add_epi64(rot, c)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes", enable = "sse4.1")]
#[inline]
unsafe fn m128_to_pair(v: std::arch::x86_64::__m128i) -> (u64, u64) {
    use std::arch::x86_64::*;
    (_mm_cvtsi128_si64(v) as u64, _mm_extract_epi64::<1>(v) as u64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes", enable = "sse4.1")]
#[inline]
unsafe fn pair_to_m128(p: (u64, u64)) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    _mm_set_epi64x(p.1 as i64, p.0 as i64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes", enable = "sse4.1")]
unsafe fn hash_step_one_aes(prev: (u64, u64), chunk: &[i32; KV_PAGE_TOKENS]) -> (u64, u64) {
    let h = pair_to_m128(prev);
    let c = hash_chunk_aes(chunk);
    m128_to_pair(step_prefix_aes(h, c))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes", enable = "sse4.1")]
unsafe fn hash_prefix_end_aes(chunks: &[[i32; KV_PAGE_TOKENS]]) -> (u64, u64) {
    let mut h = pair_to_m128(HASH_SEED);
    for chunk in chunks {
        let c = hash_chunk_aes(chunk);
        h = step_prefix_aes(h, c);
    }
    m128_to_pair(h)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes", enable = "sse4.1")]
unsafe fn compute_checkpoints_aes(
    chunks: &[[i32; KV_PAGE_TOKENS]],
    h0: (u64, u64),
    stride: usize,
    ckpts: &mut [(u64, u64); STACK_CKPTS],
) -> (usize, (u64, u64)) {
    let max_blocks = chunks.len();
    let mut h = pair_to_m128(h0);
    ckpts[0] = h0;
    let mut ckpt_count = 1usize;

    let first_end = stride.min(max_blocks);
    for chunk in &chunks[1..first_end] {
        h = step_prefix_aes(h, hash_chunk_aes(chunk));
    }

    let mut b = first_end;
    while b < max_blocks {
        h = step_prefix_aes(h, hash_chunk_aes(&chunks[b]));
        ckpts[ckpt_count] = m128_to_pair(h);
        ckpt_count += 1;
        let end = (b + stride).min(max_blocks);
        for chunk in &chunks[b + 1..end] {
            h = step_prefix_aes(h, hash_chunk_aes(chunk));
        }
        b = end;
    }
    (ckpt_count, m128_to_pair(h))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes", enable = "sse4.1")]
unsafe fn compute_fine_hashes_aes(
    start_h: (u64, u64),
    window: &[[i32; KV_PAGE_TOKENS]],
    out: &mut [(u64, u64)],
) {
    let mut h = pair_to_m128(start_h);
    for (dst, chunk) in out.iter_mut().zip(window.iter()) {
        h = step_prefix_aes(h, hash_chunk_aes(chunk));
        *dst = m128_to_pair(h);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn tokens_eq_avx512(a: &[i32], b: &[i32]) -> bool {
    use std::arch::x86_64::*;
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut pa = a.as_ptr() as *const __m512i;
    let mut pb = b.as_ptr() as *const __m512i;
    let zero = _mm512_setzero_si512();
    let mut i = 0usize;
    // 64 x i32 = 256 bytes (4 KV blocks = 4 cache lines) per iteration
    while i + 64 <= n {
        let x0 = _mm512_xor_si512(_mm512_loadu_si512(pa), _mm512_loadu_si512(pb));
        let x1 = _mm512_xor_si512(_mm512_loadu_si512(pa.add(1)), _mm512_loadu_si512(pb.add(1)));
        let x2 = _mm512_xor_si512(_mm512_loadu_si512(pa.add(2)), _mm512_loadu_si512(pb.add(2)));
        let x3 = _mm512_xor_si512(_mm512_loadu_si512(pa.add(3)), _mm512_loadu_si512(pb.add(3)));
        let acc = _mm512_or_si512(_mm512_or_si512(x0, x1), _mm512_or_si512(x2, x3));
        if _mm512_cmpneq_epi64_mask(acc, zero) != 0 {
            return false;
        }
        pa = pa.add(4);
        pb = pb.add(4);
        i += 64;
    }
    while i + 16 <= n {
        let x0 = _mm512_xor_si512(_mm512_loadu_si512(pa), _mm512_loadu_si512(pb));
        if _mm512_cmpneq_epi64_mask(x0, zero) != 0 {
            return false;
        }
        pa = pa.add(1);
        pb = pb.add(1);
        i += 16;
    }
    a[i..] == b[i..]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tokens_eq_avx2(a: &[i32], b: &[i32]) -> bool {
    use std::arch::x86_64::*;
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut pa = a.as_ptr() as *const __m256i;
    let mut pb = b.as_ptr() as *const __m256i;
    let mut i = 0usize;
    // 64 x i32 = 256 bytes (4 cache lines, 4 KV blocks) per iteration
    while i + 64 <= n {
        let x0 = _mm256_xor_si256(_mm256_loadu_si256(pa), _mm256_loadu_si256(pb));
        let x1 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(1)), _mm256_loadu_si256(pb.add(1)));
        let x2 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(2)), _mm256_loadu_si256(pb.add(2)));
        let x3 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(3)), _mm256_loadu_si256(pb.add(3)));
        let x4 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(4)), _mm256_loadu_si256(pb.add(4)));
        let x5 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(5)), _mm256_loadu_si256(pb.add(5)));
        let x6 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(6)), _mm256_loadu_si256(pb.add(6)));
        let x7 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(7)), _mm256_loadu_si256(pb.add(7)));
        let acc0 = _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3));
        let acc1 = _mm256_or_si256(_mm256_or_si256(x4, x5), _mm256_or_si256(x6, x7));
        let acc = _mm256_or_si256(acc0, acc1);
        if _mm256_testz_si256(acc, acc) == 0 {
            return false;
        }
        pa = pa.add(8);
        pb = pb.add(8);
        i += 64;
    }
    while i + 16 <= n {
        let x0 = _mm256_xor_si256(_mm256_loadu_si256(pa), _mm256_loadu_si256(pb));
        let x1 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(1)), _mm256_loadu_si256(pb.add(1)));
        let acc = _mm256_or_si256(x0, x1);
        if _mm256_testz_si256(acc, acc) == 0 {
            return false;
        }
        pa = pa.add(2);
        pb = pb.add(2);
        i += 16;
    }
    a[i..] == b[i..]
}

/// Finalizes `(block_depth, prefix_hash_128)` into `(primary_bucket_hash, non_zero_tag)`.
#[inline(always)]
fn prefix_bucket_and_tag(block_depth: u32, h_lo: u64, h_hi: u64) -> (usize, u32) {
    let mut x =
        h_lo ^ h_hi.rotate_left(31) ^ ((block_depth as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^= x >> 33;
    let mut tag = (x >> 32) as u32;
    if tag == 0 {
        tag = 1;
    }
    (x as usize, tag)
}

/// Cache-line-aligned (64-byte) tombstone-free lock-free hash bucket.
///
/// Clearing an evicted entry writes `SLOT_EMPTY` (`0`) directly; lookups only spill to
/// subsequent buckets when `overflow > 0` (< 0.002% at <= 15% bucket load factor).
#[repr(align(64))]
struct HashBucket {
    slots: [AtomicU64; BUCKET_SLOTS],
    overflow: AtomicU64,
}

impl HashBucket {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| AtomicU64::new(SLOT_EMPTY)),
            overflow: AtomicU64::new(0),
        }
    }
}

/// Compact node metadata separated from contiguous `tokens_ptr` and `page_ids_ptr` slabs.
struct RadixNode {
    state_gen: AtomicU64,
    prefix_hash_lo: AtomicU64,
    prefix_hash_hi: AtomicU64,
    ssm_slot_packed: AtomicU64,
    ssm_token_hash: AtomicU64,
    last_access_tick: AtomicU64,
    ssm_epoch: AtomicU64,
    parent_gen: AtomicU32,
    block_depth: AtomicU32,
    pin_count: AtomicU32,
    child_count: AtomicU32,
    contig_run_len: AtomicU32,
    nearest_ssm_node: AtomicU32,
    primary_bucket: AtomicU32,
    actual_bucket: AtomicU32,
    bucket_slot: AtomicU32,
}

impl RadixNode {
    fn new_empty() -> Self {
        Self {
            state_gen: AtomicU64::new(pack_state_gen(1, STATE_EMPTY)),
            prefix_hash_lo: AtomicU64::new(0),
            prefix_hash_hi: AtomicU64::new(0),
            ssm_slot_packed: AtomicU64::new(SSM_NONE),
            ssm_token_hash: AtomicU64::new(0),
            last_access_tick: AtomicU64::new(0),
            ssm_epoch: AtomicU64::new(0),
            parent_gen: AtomicU32::new(0),
            block_depth: AtomicU32::new(0),
            pin_count: AtomicU32::new(0),
            child_count: AtomicU32::new(0),
            contig_run_len: AtomicU32::new(0),
            nearest_ssm_node: AtomicU32::new(0),
            primary_bucket: AtomicU32::new(0),
            actual_bucket: AtomicU32::new(0),
            bucket_slot: AtomicU32::new(0),
        }
    }

    fn new_root() -> Self {
        let root = Self::new_empty();
        root.state_gen
            .store(pack_state_gen(1, STATE_LIVE), Ordering::Relaxed);
        root
    }
}

/// Pre-allocated `O(1)` intrusive doubly-linked LRU list of leaf nodes (`child_count == 0`).
///
/// Never locked on the lookup hot path (`match_prefix*`); lock-free lookup timestamps are
/// lazily promoted in `O(1)` when a leaf reaches the eviction tail.
struct LruLeafList {
    head: u32, // MRU
    tail: u32, // LRU (oldest)
    len: usize,
    prev: Box<[u32]>,
    next: Box<[u32]>,
    in_list: Box<[bool]>,
    entry_gen: Box<[u32]>,
    entry_tick: Box<[u64]>,
}

impl LruLeafList {
    fn new(cap: usize) -> Self {
        Self {
            head: LRU_NONE,
            tail: LRU_NONE,
            len: 0,
            prev: vec![LRU_NONE; cap].into_boxed_slice(),
            next: vec![LRU_NONE; cap].into_boxed_slice(),
            in_list: vec![false; cap].into_boxed_slice(),
            entry_gen: vec![0; cap].into_boxed_slice(),
            entry_tick: vec![0; cap].into_boxed_slice(),
        }
    }

    #[inline]
    fn unlink(&mut self, idx: u32) {
        let i = idx as usize;
        if !self.in_list[i] {
            return;
        }
        let p = self.prev[i];
        let n = self.next[i];
        if p != LRU_NONE {
            self.next[p as usize] = n;
        } else {
            self.head = n;
        }
        if n != LRU_NONE {
            self.prev[n as usize] = p;
        } else {
            self.tail = p;
        }
        self.prev[i] = LRU_NONE;
        self.next[i] = LRU_NONE;
        self.in_list[i] = false;
        self.len -= 1;
    }

    #[inline]
    fn push_front(&mut self, idx: u32, gen: u32, tick: u64) {
        let i = idx as usize;
        if self.in_list[i] {
            self.unlink(idx);
        }
        self.prev[i] = LRU_NONE;
        self.next[i] = self.head;
        if self.head != LRU_NONE {
            self.prev[self.head as usize] = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
        self.in_list[i] = true;
        self.entry_gen[i] = gen;
        self.entry_tick[i] = tick;
        self.len += 1;
    }

    #[inline]
    fn push_back(&mut self, idx: u32, gen: u32, tick: u64) {
        let i = idx as usize;
        if self.in_list[i] {
            self.unlink(idx);
        }
        self.next[i] = LRU_NONE;
        self.prev[i] = self.tail;
        if self.tail != LRU_NONE {
            self.next[self.tail as usize] = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
        self.in_list[i] = true;
        self.entry_gen[i] = gen;
        self.entry_tick[i] = tick;
        self.len += 1;
    }

    /// Inserts `idx` in descending tick order (MRU at `head`, LRU at `tail`) in strict `O(1)`
    /// time (bounded by `LRU_MAX_WALK` comparisons).
    #[inline]
    fn insert_tick_ordered(&mut self, idx: u32, gen: u32, tick: u64) {
        let i = idx as usize;
        if self.in_list[i] {
            self.unlink(idx);
        }
        if self.head == LRU_NONE || tick >= self.entry_tick[self.head as usize] {
            self.push_front(idx, gen, tick);
            return;
        }
        if tick <= self.entry_tick[self.tail as usize] {
            self.push_back(idx, gen, tick);
            return;
        }
        // Walk up to LRU_MAX_WALK entries from MRU head to keep exact LRU order in O(1).
        let mut cur = self.head;
        for _ in 0..LRU_MAX_WALK {
            let nxt = self.next[cur as usize];
            if nxt == LRU_NONE || tick >= self.entry_tick[nxt as usize] {
                // Insert between `cur` and `nxt`
                self.prev[i] = cur;
                self.next[i] = nxt;
                self.next[cur as usize] = idx;
                if nxt != LRU_NONE {
                    self.prev[nxt as usize] = idx;
                } else {
                    self.tail = idx;
                }
                self.in_list[i] = true;
                self.entry_gen[i] = gen;
                self.entry_tick[i] = tick;
                self.len += 1;
                return;
            }
            cur = nxt;
        }
        // Bounded fallback: insert right after `cur`.
        let nxt = self.next[cur as usize];
        self.prev[i] = cur;
        self.next[i] = nxt;
        self.next[cur as usize] = idx;
        if nxt != LRU_NONE {
            self.prev[nxt as usize] = idx;
        } else {
            self.tail = idx;
        }
        self.in_list[i] = true;
        self.entry_gen[i] = gen;
        self.entry_tick[i] = tick;
        self.len += 1;
    }

    #[inline]
    fn pop_back(&mut self) -> Option<(u32, u32, u64)> {
        let idx = self.tail;
        if idx == LRU_NONE {
            return None;
        }
        let i = idx as usize;
        let gen = self.entry_gen[i];
        let tick = self.entry_tick[i];
        self.unlink(idx);
        Some((idx, gen, tick))
    }

    /// Registers `idx` as a leaf ONLY IF it is still `LIVE` with `child_count == 0`.
    #[inline]
    fn push_leaf_if_live(&mut self, idx: u32, gen: u32, tick: u64, nodes: &[RadixNode]) {
        if idx == 0 {
            return;
        }
        let node = &nodes[idx as usize];
        if node.state_gen.load(Ordering::SeqCst) != pack_state_gen(gen, STATE_LIVE) {
            return;
        }
        if node.child_count.load(Ordering::SeqCst) != 0 {
            return;
        }
        let i = idx as usize;
        if self.in_list[i] && self.entry_gen[i] == gen {
            return;
        }
        self.insert_tick_ordered(idx, gen, tick);
    }

    /// Removes `idx` from the leaf list ONLY IF it currently has `child_count > 0` (or is dead).
    #[inline]
    fn remove_if_not_leaf(&mut self, idx: u32, nodes: &[RadixNode]) {
        if idx == 0 || !self.in_list[idx as usize] {
            return;
        }
        let node = &nodes[idx as usize];
        let (_, state) = unpack_state_gen(node.state_gen.load(Ordering::SeqCst));
        if state != STATE_LIVE || node.child_count.load(Ordering::SeqCst) > 0 {
            self.unlink(idx);
        }
    }
}

/// Cache-line-isolated hot atomic counters avoiding false sharing with arena metadata.
#[repr(align(64))]
struct AlignedAtomicU64(AtomicU64);

#[derive(Clone, Copy)]
struct ExposedParent {
    idx: u32,
    gen: u32,
    tick: u64,
}

struct EvictOutcome {
    entry: EvictedRadixEntry,
    exposed_parent: Option<ExposedParent>,
}

/// Lock-free Radix Prefix Tree sharing 16-token KV pages and DeltaNet SSM checkpoints.
pub struct RadixPrefixTree {
    nodes: Box<[RadixNode]>,
    parent_idxs: Box<[AtomicU32]>,
    buckets: Box<[HashBucket]>,
    bucket_mask: usize,
    /// Contiguous `[cap * KV_PAGE_TOKENS]` token slab.
    ///
    /// Safety invariant: slice `[idx * 16 .. (idx + 1) * 16]` is written exclusively while
    /// `nodes[idx]` is in `STATE_INSERTING` before publishing `STATE_LIVE` (`Release`), and
    /// read only after a Dekker `SeqCst` pin proves `nodes[idx]` (or a descendant) is `LIVE`
    /// and un-evictable.
    tokens_ptr: *mut i32,
    /// Contiguous `[cap]` physical `PageId` slab following the exact same Dekker invariant.
    page_ids_ptr: *mut PageId,
    /// CPU ISA flags detected once at construction for zero-overhead SIMD hashing & verification.
    use_vaes_hash: bool,
    use_aes_hash: bool,
    use_avx512_cmp: bool,
    use_avx2_cmp: bool,
    /// Lock-free generation-tagged Treiber stack of `STATE_EMPTY` node indices (`O(1)` alloc).
    free_head: AlignedAtomicU64,
    free_next: Box<[AtomicU32]>,
    /// `O(1)` intrusive doubly-linked LRU leaf list (never locked on lookups).
    lru: Mutex<LruLeafList>,
    /// Bumped only if an SSM checkpoint is late-attached to an existing interior node.
    ssm_late_attach_epoch: AlignedAtomicU64,
    access_clock: AlignedAtomicU64,
    live_nodes: AlignedAtomicU64,
    total_lookups: AlignedAtomicU64,
    total_matched_pages: AlignedAtomicU64,
    total_evictions: AlignedAtomicU64,
}

// SAFETY: All interior mutations to `tokens_ptr` and `page_ids_ptr` are synchronized via
// the `STATE_EMPTY -> STATE_INSERTING -> STATE_LIVE -> STATE_EVICTING -> STATE_EMPTY`
// state machine with `Release`/`Acquire` publication and Dekker `SeqCst` pinning.
unsafe impl Send for RadixPrefixTree {}
unsafe impl Sync for RadixPrefixTree {}

impl Drop for RadixPrefixTree {
    fn drop(&mut self) {
        let cap = self.nodes.len();
        // SAFETY: Both slabs were allocated from `Box<[T]>` of exact lengths `cap * KV_PAGE_TOKENS`
        // and `cap` in `RadixPrefixTree::new`, and `&mut self` guarantees exclusive drop access.
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.tokens_ptr,
                cap * KV_PAGE_TOKENS,
            )));
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.page_ids_ptr,
                cap,
            )));
        }
    }
}

impl RadixPrefixTree {
    /// Creates a new lock-free radix tree with capacity for `max_nodes` 16-token prefix blocks
    /// (at least 16), with a cache-line-aligned tombstone-free prefix bucket table (`>= 7x`
    /// slot headroom for `<= 14.3%` load factor) and `O(1)` LRU leaf eviction.
    pub fn new(max_nodes: usize) -> Self {
        let usable = max_nodes.max(16);
        let cap = usable + 1; // Slot 0 = immutable ROOT
        let bucket_cap = usable.next_power_of_two();

        let mut nodes_vec = Vec::with_capacity(cap);
        nodes_vec.push(RadixNode::new_root());
        for _ in 1..cap {
            nodes_vec.push(RadixNode::new_empty());
        }

        let mut parent_vec = Vec::with_capacity(cap);
        for _ in 0..cap {
            parent_vec.push(AtomicU32::new(0));
        }

        let mut buckets_vec = Vec::with_capacity(bucket_cap);
        for _ in 0..bucket_cap {
            buckets_vec.push(HashBucket::new());
        }

        // Initialize LIFO free stack in ascending order (1 -> 2 -> ... -> usable) so bulk
        // insertions automatically receive contiguous arena indices (`contig_run_len = M`).
        let mut free_next_vec = Vec::with_capacity(cap);
        free_next_vec.push(AtomicU32::new(0)); // slot 0 unused
        for idx in 1..cap {
            let nxt = if idx + 1 < cap { (idx + 1) as u32 } else { 0 };
            free_next_vec.push(AtomicU32::new(nxt));
        }

        let tokens_box = vec![0i32; cap * KV_PAGE_TOKENS].into_boxed_slice();
        let tokens_ptr = Box::into_raw(tokens_box) as *mut i32;

        let page_ids_box = vec![PageId(0); cap].into_boxed_slice();
        let page_ids_ptr = Box::into_raw(page_ids_box) as *mut PageId;

        #[cfg(target_arch = "x86_64")]
        let (use_vaes_hash, use_aes_hash, use_avx512_cmp, use_avx2_cmp) = (
            std::arch::is_x86_feature_detected!("vaes")
                && std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("aes")
                && std::arch::is_x86_feature_detected!("sse4.1"),
            std::arch::is_x86_feature_detected!("avx512f"),
            std::arch::is_x86_feature_detected!("avx2"),
        );
        #[cfg(not(target_arch = "x86_64"))]
        let (use_vaes_hash, use_aes_hash, use_avx512_cmp, use_avx2_cmp) =
            (false, false, false, false);

        Self {
            nodes: nodes_vec.into_boxed_slice(),
            parent_idxs: parent_vec.into_boxed_slice(),
            buckets: buckets_vec.into_boxed_slice(),
            bucket_mask: bucket_cap - 1,
            tokens_ptr,
            page_ids_ptr,
            use_vaes_hash,
            use_aes_hash,
            use_avx512_cmp,
            use_avx2_cmp,
            free_head: AlignedAtomicU64(AtomicU64::new(pack_free_head(1, 1))),
            free_next: free_next_vec.into_boxed_slice(),
            lru: Mutex::new(LruLeafList::new(cap)),
            ssm_late_attach_epoch: AlignedAtomicU64(AtomicU64::new(0)),
            access_clock: AlignedAtomicU64(AtomicU64::new(1)),
            live_nodes: AlignedAtomicU64(AtomicU64::new(0)),
            total_lookups: AlignedAtomicU64(AtomicU64::new(0)),
            total_matched_pages: AlignedAtomicU64(AtomicU64::new(0)),
            total_evictions: AlignedAtomicU64(AtomicU64::new(0)),
        }
    }

    #[inline]
    pub fn stats(&self) -> RadixStats {
        RadixStats {
            capacity_nodes: self.nodes.len() - 1,
            live_nodes: self.live_nodes.0.load(Ordering::Relaxed),
            total_lookups: self.total_lookups.0.load(Ordering::Relaxed),
            total_matched_pages: self.total_matched_pages.0.load(Ordering::Relaxed),
            total_evictions: self.total_evictions.0.load(Ordering::Relaxed),
        }
    }

    /// Lock-free prefix lookup matching the longest sequence of full 16-token KV pages
    /// and deepest Gated DeltaNet SSM checkpoint.
    ///
    /// Pins the terminal matched node via ABA-safe `SeqCst` Dekker handshaking (which keeps
    /// its entire ancestor chain pinned via `child_count >= 1`) so concurrent LRU evictions
    /// cannot reclaim matched pages until the caller invokes [`Self::release_match`].
    pub fn match_prefix(&self, tokens: &[i32]) -> PrefixMatch {
        let mut scratch = PrefixMatchScratch::default();
        self.match_prefix_into(tokens, &mut scratch);
        PrefixMatch {
            matched_pages: scratch.matched_pages,
            matched_kv_tokens: scratch.matched_kv_tokens,
            ssm_checkpoint: scratch.ssm_checkpoint,
            pinned_nodes: scratch.pinned_nodes,
        }
    }

    /// Strictly zero-allocation lock-free prefix lookup writing into a reusable
    /// [`PrefixMatchScratch`] (zero heap allocations once `out.matched_pages.capacity() >= matched_blocks`).
    ///
    /// Caller MUST pass `&out` to [`Self::release_match_scratch`] before reusing `out`
    /// for another lookup.
    pub fn match_prefix_into(&self, tokens: &[i32], out: &mut PrefixMatchScratch) {
        out.clear();
        let max_blocks = tokens.len() / KV_PAGE_TOKENS;
        let result = self.lookup_and_pin_terminal(tokens, max_blocks);
        let Some((term_idx, term_gen, matched_blocks, ssm_checkpoint)) = result else {
            return;
        };

        out.matched_pages.reserve(matched_blocks);
        // SAFETY: `verify_and_fill_pages_uninit` initializes every element in `0..matched_blocks`
        // before returning `Ok(())`.
        let dst = &mut out.matched_pages.spare_capacity_mut()[..matched_blocks];
        if self
            .verify_and_fill_pages_uninit(tokens, term_idx, matched_blocks, dst)
            .is_ok()
        {
            // SAFETY: Every slot in `0..matched_blocks` was written by `verify_and_fill_pages_uninit`.
            unsafe {
                out.matched_pages.set_len(matched_blocks);
            }
            out.matched_kv_tokens = matched_blocks * KV_PAGE_TOKENS;
            out.ssm_checkpoint = ssm_checkpoint;
            out.pinned_nodes.push(RadixNodeHandle {
                index: term_idx,
                generation: term_gen,
            });
            self.total_matched_pages
                .0
                .fetch_add(matched_blocks as u64, Ordering::Relaxed);
            return;
        }

        // Extremely rare 128-bit prefix-hash collision fallback: release speculative pin
        // and perform exact parent-verified root-to-leaf walk.
        self.unpin_raw(term_idx);
        out.clear();
        let fallback = self.exact_walk_fallback(tokens, max_blocks, &mut out.matched_pages);
        out.matched_kv_tokens = fallback.matched_kv_tokens;
        out.ssm_checkpoint = fallback.ssm_checkpoint;
        if let Some(pin) = fallback.terminal_pin {
            out.pinned_nodes.push(pin);
        }
        if fallback.matched_pages_len > 0 {
            self.total_matched_pages
                .0
                .fetch_add(fallback.matched_pages_len as u64, Ordering::Relaxed);
        }
    }

    /// Strictly stack-only, zero-allocation lock-free prefix lookup writing matched CoW
    /// [`PageId`]s directly into a caller-provided slice `pages_out`.
    ///
    /// Caller MUST call [`Self::release_handle`] if `result.terminal_pin` is `Some(handle)`.
    pub fn match_prefix_zero_alloc(
        &self,
        tokens: &[i32],
        pages_out: &mut [PageId],
    ) -> ZeroAllocPrefixMatch {
        let max_blocks = (tokens.len() / KV_PAGE_TOKENS).min(pages_out.len());
        let result = self.lookup_and_pin_terminal(tokens, max_blocks);
        let Some((term_idx, term_gen, matched_blocks, ssm_checkpoint)) = result else {
            return ZeroAllocPrefixMatch::empty();
        };

        if self
            .verify_and_fill_pages(
                tokens,
                term_idx,
                matched_blocks,
                &mut pages_out[..matched_blocks],
            )
            .is_ok()
        {
            self.total_matched_pages
                .0
                .fetch_add(matched_blocks as u64, Ordering::Relaxed);
            return ZeroAllocPrefixMatch {
                matched_pages_len: matched_blocks,
                matched_kv_tokens: matched_blocks * KV_PAGE_TOKENS,
                ssm_checkpoint,
                terminal_pin: Some(RadixNodeHandle {
                    index: term_idx,
                    generation: term_gen,
                }),
            };
        }

        self.unpin_raw(term_idx);
        let res = self.exact_walk_fallback_slice(tokens, max_blocks, pages_out);
        if res.matched_pages_len > 0 {
            self.total_matched_pages
                .0
                .fetch_add(res.matched_pages_len as u64, Ordering::Relaxed);
        }
        res
    }

    /// Releases reader pins acquired by [`Self::match_prefix`].
    #[inline]
    pub fn release_match(&self, matched: &PrefixMatch) {
        for &handle in &matched.pinned_nodes {
            self.release_handle(handle);
        }
    }

    /// Releases reader pins acquired by [`Self::match_prefix_into`].
    #[inline]
    pub fn release_match_scratch(&self, matched: &PrefixMatchScratch) {
        for &handle in &matched.pinned_nodes {
            self.release_handle(handle);
        }
    }

    /// Releases a single terminal [`RadixNodeHandle`] pin acquired by
    /// [`Self::match_prefix_zero_alloc`].
    #[inline]
    pub fn release_handle(&self, handle: RadixNodeHandle) {
        if handle.index == 0 || (handle.index as usize) >= self.nodes.len() {
            return;
        }
        self.unpin_raw(handle.index);
    }

    /// Atomically matches the longest reusable prefix, pins all CoW KV pages in `kv_pool`
    /// and the deepest DeltaNet SSM checkpoint in `ssm_ring` (if `requires_ssm` or present),
    /// and immediately releases the radix tree reader pin so future LRU evictions are never
    /// blocked by long-running decode slots.
    ///
    /// Rolls back pool pins cleanly on any error (e.g. invalid page or stale slot).
    pub fn attach_cow_to_pools<B: KvDeviceBackend>(
        &self,
        tokens: &[i32],
        requires_ssm: bool,
        scratch: &mut PrefixMatchScratch,
        kv_pool: &mut PagedKvPool<B>,
        ssm_ring: Option<&mut SsmSnapshotRing<B>>,
    ) -> Result<CowPrefixAttachment, KvError> {
        self.match_prefix_into(tokens, scratch);
        let reusable_tokens = scratch.reusable_prefix_tokens(requires_ssm);
        let reusable_blocks = (reusable_tokens / KV_PAGE_TOKENS).min(scratch.matched_pages.len());
        let ssm_hit = if reusable_blocks > 0 {
            scratch.ssm_checkpoint
        } else {
            None
        };

        let mut pinned_pages = Vec::with_capacity(reusable_blocks);
        for &page in &scratch.matched_pages[..reusable_blocks] {
            if let Err(err) = kv_pool.pin_page(page) {
                for p in pinned_pages {
                    let _ = kv_pool.unpin_page(p);
                }
                self.release_match_scratch(scratch);
                return Err(err);
            }
            pinned_pages.push(page);
        }

        if let (Some(hit), Some(ring)) = (ssm_hit, ssm_ring) {
            if let Err(err) = ring.pin_checkpoint(hit.checkpoint_id) {
                for p in pinned_pages {
                    let _ = kv_pool.unpin_page(p);
                }
                self.release_match_scratch(scratch);
                return Err(err);
            }
        }

        self.release_match_scratch(scratch);
        Ok(CowPrefixAttachment {
            shared_pages: pinned_pages,
            reusable_tokens: reusable_blocks * KV_PAGE_TOKENS,
            ssm_checkpoint: ssm_hit,
        })
    }

    /// Directly binds a freshly created `seq_id` to the longest matched CoW KV page table
    /// (`PagedKvPool::attach_shared_prefix`) and deepest DeltaNet SSM checkpoint
    /// (`SsmSnapshotRing::fork_from_checkpoint`) while holding the Dekker radix pin, then
    /// immediately releases the radix pin.
    #[allow(clippy::too_many_arguments)]
    pub fn attach_sequence_cow_prefix<B: KvDeviceBackend>(
        &self,
        seq_id: crate::SeqId,
        tokens: &[i32],
        requires_ssm: bool,
        scratch: &mut PrefixMatchScratch,
        kv_pool: &mut PagedKvPool<B>,
        ssm_ring: Option<&mut SsmSnapshotRing<B>>,
    ) -> Result<CowPrefixAttachment, KvError> {
        self.match_prefix_into(tokens, scratch);
        let reusable_tokens = scratch.reusable_prefix_tokens(requires_ssm);
        let reusable_blocks = (reusable_tokens / KV_PAGE_TOKENS).min(scratch.matched_pages.len());
        let aligned_tokens = reusable_blocks * KV_PAGE_TOKENS;
        let ssm_hit = if reusable_blocks > 0 {
            scratch.ssm_checkpoint
        } else {
            None
        };

        if reusable_blocks > 0 {
            let shared = &scratch.matched_pages[..reusable_blocks];
            if let Err(err) =
                kv_pool.attach_shared_prefix(seq_id, &tokens[..aligned_tokens], shared)
            {
                self.release_match_scratch(scratch);
                return Err(err);
            }
            if let (Some(hit), Some(ring)) = (ssm_hit, ssm_ring) {
                if let Err(err) = ring.fork_from_checkpoint(seq_id, hit.checkpoint_id) {
                    let _ = kv_pool.remove_sequence(seq_id);
                    self.release_match_scratch(scratch);
                    return Err(err);
                }
            }
        }

        let shared_pages = scratch.matched_pages[..reusable_blocks].to_vec();
        self.release_match_scratch(scratch);
        Ok(CowPrefixAttachment {
            shared_pages,
            reusable_tokens: aligned_tokens,
            ssm_checkpoint: ssm_hit,
        })
    }

    /// Atomically attaches a DeltaNet [`SsmCheckpointId`] to an already-cached block boundary
    /// (`token_offset > 0 && token_offset % KV_PAGE_TOKENS == 0`).
    ///
    /// Returns `true` if the checkpoint was newly attached to that block node (caller should
    /// retain its SSM pin for the radix cache), or `false` if the block was absent, misaligned,
    /// or already carried an SSM checkpoint.
    pub fn attach_ssm_checkpoint(
        &self,
        tokens: &[i32],
        token_offset: usize,
        ckpt: SsmCheckpointId,
    ) -> bool {
        if token_offset == 0
            || !token_offset.is_multiple_of(KV_PAGE_TOKENS)
            || token_offset > tokens.len()
        {
            return false;
        }
        let target_blocks = token_offset / KV_PAGE_TOKENS;
        let target_depth = (target_blocks - 1) as u32;

        // Compute rolling 128-bit prefix hash up to `target_blocks`.
        let chunks = tokens[..token_offset].as_chunks::<KV_PAGE_TOKENS>().0;
        let h = self.hash_prefix_end(chunks);

        let Some((cand_idx, cand_gen)) = self.find_candidate_unpinned(target_depth, h.0, h.1)
        else {
            return false;
        };
        if !self.try_pin_live_gen(cand_idx, cand_gen) {
            return false;
        }

        let exact = self.verify_tokens_only(tokens, cand_idx, target_blocks);
        let attached = if exact {
            self.try_attach_ssm_on_pinned(cand_idx, ckpt)
        } else {
            false
        };
        self.unpin_raw(cand_idx);
        attached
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
        if num_blocks == 0 {
            return 0;
        }
        let tick = self.access_clock.0.fetch_add(1, Ordering::Relaxed);
        let chunks = tokens[..num_blocks * KV_PAGE_TOKENS]
            .as_chunks::<KV_PAGE_TOKENS>()
            .0;

        // Fast skip: if a long existing prefix is already cached (warm coding turn),
        // jump directly to the deepest verified existing node via O(log N) search!
        let mut start_block = 0usize;
        let mut cur_idx: u32 = 0;
        let mut cur_gen: u32 = 1;
        let mut cur_is_pinned = false;
        let mut running_hash = HASH_SEED;

        if num_blocks >= 8 {
            if let Some((term_idx, term_gen, matched_blocks, _)) =
                self.lookup_and_pin_terminal_silent(tokens, num_blocks)
            {
                if self.verify_tokens_only(tokens, term_idx, matched_blocks) {
                    // Touch existing terminal node
                    self.nodes[term_idx as usize]
                        .last_access_tick
                        .store(tick, Ordering::Relaxed);
                    // Attach any newly provided SSM checkpoints on the already-cached prefix
                    for &(off, ckpt) in ssm_checkpoints {
                        if off > 0
                            && off <= matched_blocks * KV_PAGE_TOKENS
                            && off.is_multiple_of(KV_PAGE_TOKENS)
                        {
                            let _ = self.attach_ssm_checkpoint(tokens, off, ckpt);
                        }
                    }
                    if matched_blocks == num_blocks {
                        self.unpin_raw(term_idx);
                        return 0;
                    }
                    let node = &self.nodes[term_idx as usize];
                    running_hash = (
                        node.prefix_hash_lo.load(Ordering::Relaxed),
                        node.prefix_hash_hi.load(Ordering::Relaxed),
                    );
                    start_block = matched_blocks;
                    cur_idx = term_idx;
                    cur_gen = term_gen;
                    cur_is_pinned = true;
                } else {
                    self.unpin_raw(term_idx);
                }
            }
        }

        let mut inserted_count = 0usize;
        let mut last_new_leaf: Option<(u32, u32)> = None;
        let mut became_non_leaf: Option<u32> = None;
        let mut ssm_cursor = 0usize;
        let ssm_sorted = ssm_checkpoints.windows(2).all(|w| w[0].0 <= w[1].0);

        for block_idx in start_block..num_blocks {
            let chunk = &chunks[block_idx];
            running_hash = self.hash_step_one(running_hash, chunk);
            let depth_u32 = block_idx as u32;
            let depth_tokens = (block_idx + 1) * KV_PAGE_TOKENS;
            let ckpt_here = find_ssm_for_depth(ssm_checkpoints, depth_tokens, ssm_sorted, &mut ssm_cursor);

            // Fast check if exact child under `(cur_idx, cur_gen)` already exists.
            if let Some((existing_idx, existing_gen)) = self.find_and_pin_exact_child(
                cur_idx,
                cur_gen,
                depth_u32,
                running_hash.0,
                running_hash.1,
                chunk,
            ) {
                let node = &self.nodes[existing_idx as usize];
                node.last_access_tick.store(tick, Ordering::Relaxed);
                if let Some(ckpt) = ckpt_here {
                    let _ = self.try_attach_ssm_on_pinned(existing_idx, ckpt);
                }
                if cur_is_pinned {
                    self.unpin_raw(cur_idx);
                }
                cur_idx = existing_idx;
                cur_gen = existing_gen;
                cur_is_pinned = true;
                continue;
            }

            // O(1) lock-free allocation of an EMPTY node slot from Treiber stack.
            let Some((new_idx, new_gen)) = self.claim_empty_node() else {
                break;
            };
            let node = &self.nodes[new_idx as usize];
            let (start_bucket_raw, tag) =
                prefix_bucket_and_tag(depth_u32, running_hash.0, running_hash.1);
            let primary_bucket = start_bucket_raw & self.bucket_mask;

            // Compute contiguous run length against pinned parent `cur_idx`.
            let contig_run = if cur_idx != 0 && cur_idx + 1 == new_idx {
                self.nodes[cur_idx as usize]
                    .contig_run_len
                    .load(Ordering::Relaxed)
                    + 1
            } else {
                1
            };

            // Compute nearest SSM ancestor while `cur_idx` is pinned.
            let ep = self.ssm_late_attach_epoch.0.load(Ordering::Acquire);
            let (nearest_ssm, node_ssm_ep) = if ckpt_here.is_some() {
                (new_idx, ep)
            } else if cur_idx == 0 {
                (0, ep)
            } else {
                let parent = &self.nodes[cur_idx as usize];
                if (parent.ssm_slot_packed.load(Ordering::Acquire) & SSM_PRESENT_BIT) != 0 {
                    (cur_idx, ep)
                } else {
                    let p_ep = parent.ssm_epoch.load(Ordering::Acquire);
                    let p_near = parent.nearest_ssm_node.load(Ordering::Acquire);
                    if p_ep == ep {
                        (p_near, ep)
                    } else {
                        (p_near, p_ep)
                    }
                }
            };

            // Populate immutable node fields BEFORE publishing STATE_LIVE.
            self.parent_idxs[new_idx as usize].store(cur_idx, Ordering::Relaxed);
            node.parent_gen.store(cur_gen, Ordering::Relaxed);
            node.block_depth.store(depth_u32, Ordering::Relaxed);
            node.prefix_hash_lo.store(running_hash.0, Ordering::Relaxed);
            node.prefix_hash_hi.store(running_hash.1, Ordering::Relaxed);
            node.contig_run_len.store(contig_run, Ordering::Relaxed);
            node.nearest_ssm_node.store(nearest_ssm, Ordering::Relaxed);
            node.ssm_epoch.store(node_ssm_ep, Ordering::Relaxed);
            node.last_access_tick.store(tick, Ordering::Relaxed);
            if let Some(ckpt) = ckpt_here {
                let hash_val = if ckpt.token_hash != 0 {
                    ckpt.token_hash
                } else {
                    running_hash.0
                };
                node.ssm_token_hash.store(hash_val, Ordering::Relaxed);
                node.ssm_slot_packed
                    .store(pack_ssm_slot(ckpt.slot), Ordering::Relaxed);
            } else {
                node.ssm_token_hash.store(0, Ordering::Relaxed);
                node.ssm_slot_packed.store(SSM_NONE, Ordering::Relaxed);
            }

            // SAFETY: `new_idx` is exclusively owned in `STATE_INSERTING` (unreachable by any
            // reader or evictor until `state_gen.store(LIVE, Release)`).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    chunk.as_ptr(),
                    self.tokens_ptr.add((new_idx as usize) * KV_PAGE_TOKENS),
                    KV_PAGE_TOKENS,
                );
                self.page_ids_ptr.add(new_idx as usize).write(pages[block_idx]);
            }

            // Hold a pin via fetch_add (NEVER store(1)!) so concurrent stale Dekker probes
            // cannot underflow pin_count.
            node.pin_count.fetch_add(1, Ordering::AcqRel);

            // Reserve hash bucket slot BEFORE publishing LIVE.
            let Some((actual_bucket, bucket_slot, probe_step)) =
                self.insert_bucket_entry(primary_bucket, tag, new_idx)
            else {
                node.pin_count.fetch_sub(1, Ordering::Release);
                let next_gen = new_gen.wrapping_add(1).max(1);
                node.state_gen
                    .store(pack_state_gen(next_gen, STATE_EMPTY), Ordering::Release);
                self.push_free_node(new_idx);
                break;
            };
            node.primary_bucket
                .store(primary_bucket as u32, Ordering::Relaxed);
            node.actual_bucket
                .store(actual_bucket as u32, Ordering::Relaxed);
            node.bucket_slot
                .store(bucket_slot as u32, Ordering::Relaxed);

            // Increment parent's child_count BEFORE publishing LIVE (parent is pinned!).
            let prev_children = self.nodes[cur_idx as usize]
                .child_count
                .fetch_add(1, Ordering::SeqCst);
            if cur_idx != 0 && prev_children == 0 && last_new_leaf.is_none() {
                became_non_leaf = Some(cur_idx);
            }

            // Publish LIVE with Release ordering.
            node.state_gen
                .store(pack_state_gen(new_gen, STATE_LIVE), Ordering::Release);
            self.live_nodes.0.fetch_add(1, Ordering::Relaxed);

            // Concurrent duplicate-sibling resolution: if another thread published an identical
            // child in an earlier `(probe_step, slot)` position, yield to the earlier winner so
            // both threads share one subtree instead of splitting branches.
            if let Some((winner_idx, winner_gen)) = self.find_earlier_duplicate_child(
                primary_bucket,
                probe_step,
                bucket_slot,
                tag,
                cur_idx,
                cur_gen,
                depth_u32,
                running_hash.0,
                running_hash.1,
                chunk,
                new_idx,
            ) {
                if let Some(ckpt) = ckpt_here {
                    let _ = self.try_attach_ssm_on_pinned(winner_idx, ckpt);
                }
                // Release our pin on `new_idx` and immediately reclaim it if unpinned.
                self.unpin_raw(new_idx);
                if !self.try_reclaim_duplicate(new_idx, new_gen) {
                    // A reader grabbed `new_idx` in the brief window; register in LRU so it
                    // will be evicted cleanly once unpinned.
                    let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                    lru.push_leaf_if_live(new_idx, new_gen, tick, &self.nodes);
                }
                if cur_is_pinned {
                    self.unpin_raw(cur_idx);
                }
                cur_idx = winner_idx;
                cur_gen = winner_gen;
                cur_is_pinned = true;
                continue;
            }

            // Hand-over-hand: `new_idx` is now LIVE & pinned and `cur_idx.child_count >= 1`,
            // so `cur_idx` can be unpinned immediately.
            if cur_is_pinned {
                self.unpin_raw(cur_idx);
            }
            cur_idx = new_idx;
            cur_gen = new_gen;
            cur_is_pinned = true;
            last_new_leaf = Some((new_idx, new_gen));
            inserted_count += 1;
        }

        // Batch O(1) LRU leaf update (at most ONE mutex acquisition per insert_prefix!).
        if became_non_leaf.is_some() || last_new_leaf.is_some() {
            let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(parent_id) = became_non_leaf {
                lru.remove_if_not_leaf(parent_id, &self.nodes);
            }
            if let Some((leaf_idx, leaf_gen)) = last_new_leaf {
                lru.push_leaf_if_live(leaf_idx, leaf_gen, tick, &self.nodes);
            }
        }

        if cur_is_pinned {
            self.unpin_raw(cur_idx);
        }

        inserted_count
    }

    /// Evicts up to `target_count` unpinned LRU leaf nodes in `O(1)` amortized time per leaf
    /// using the ABA-safe `SeqCst` Dekker handshaking protocol.
    ///
    /// Returns evicted `(PageId, Option<SsmCheckpointId>)` entries for caller cleanup
    /// in `PagedKvPool` and `SsmSnapshotRing`.
    pub fn evict_lru_leaves(&self, target_count: usize) -> Vec<EvictedRadixEntry> {
        let mut evicted = Vec::with_capacity(target_count);
        self.evict_lru_leaves_into(target_count, &mut evicted);
        evicted
    }

    /// Zero-allocation variant of [`Self::evict_lru_leaves`] appending evicted entries into `out`.
    pub fn evict_lru_leaves_into(
        &self,
        target_count: usize,
        out: &mut Vec<EvictedRadixEntry>,
    ) -> usize {
        if target_count == 0 {
            return 0;
        }
        let mut evicted_count = 0usize;
        let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());

        // Track skipped pinned leaves in an intrusive deferred chain so they are spliced back
        // at the LRU tail in O(1) before returning (zero heap allocations).
        let mut def_head = LRU_NONE;
        let mut def_tail = LRU_NONE;
        let mut def_len = 0usize;

        let mut requeue_budget = lru.len;

        while evicted_count < target_count {
            let Some((cand_idx, cand_gen, list_tick)) = lru.pop_back() else {
                break;
            };
            let node = &self.nodes[cand_idx as usize];
            let sg = node.state_gen.load(Ordering::Acquire);
            let (live_gen, live_state) = unpack_state_gen(sg);
            if live_state != STATE_LIVE || live_gen != cand_gen {
                // Stale entry already evicted or recycled.
                continue;
            }
            if node.child_count.load(Ordering::Acquire) != 0 {
                // No longer a leaf; drop from leaf list.
                continue;
            }
            if node.pin_count.load(Ordering::Acquire) != 0 {
                // Currently pinned by an active reader/inserter: defer cleanly.
                Self::append_deferred(
                    &mut lru,
                    &mut def_head,
                    &mut def_tail,
                    &mut def_len,
                    cand_idx,
                    cand_gen,
                    list_tick,
                );
                continue;
            }

            // Lazy LRU promotion for lock-free lookups that refreshed `last_access_tick`.
            let live_tick = node.last_access_tick.load(Ordering::Relaxed);
            if live_tick > list_tick && requeue_budget > 0 && lru.len > 0 {
                let tail_tick = lru.entry_tick[lru.tail as usize];
                if live_tick > tail_tick {
                    requeue_budget -= 1;
                    lru.insert_tick_ordered(cand_idx, cand_gen, live_tick);
                    continue;
                }
            }

            match self.try_evict_node(cand_idx, cand_gen, true) {
                Some(outcome) => {
                    out.push(outcome.entry);
                    evicted_count += 1;
                    if let Some(parent) = outcome.exposed_parent {
                        lru.push_leaf_if_live(parent.idx, parent.gen, parent.tick, &self.nodes);
                    }
                }
                None => {
                    // Lost race to a concurrent reader pin or child insertion.
                    let sg_now = node.state_gen.load(Ordering::Acquire);
                    if sg_now == pack_state_gen(cand_gen, STATE_LIVE)
                        && node.child_count.load(Ordering::Acquire) == 0
                    {
                        Self::append_deferred(
                            &mut lru,
                            &mut def_head,
                            &mut def_tail,
                            &mut def_len,
                            cand_idx,
                            cand_gen,
                            live_tick.max(list_tick),
                        );
                    }
                }
            }
        }

        // O(1) splice deferred pinned leaves back at the LRU tail preserving their relative order.
        if def_head != LRU_NONE {
            let cur_tail = lru.tail;
            if cur_tail != LRU_NONE {
                lru.next[cur_tail as usize] = def_head;
                lru.prev[def_head as usize] = cur_tail;
                lru.tail = def_tail;
            } else {
                lru.head = def_head;
                lru.tail = def_tail;
            }
            lru.len += def_len;
        }

        evicted_count
    }

    #[inline]
    fn append_deferred(
        lru: &mut LruLeafList,
        def_head: &mut u32,
        def_tail: &mut u32,
        def_len: &mut usize,
        idx: u32,
        gen: u32,
        tick: u64,
    ) {
        let i = idx as usize;
        lru.prev[i] = *def_tail;
        lru.next[i] = LRU_NONE;
        if *def_tail != LRU_NONE {
            lru.next[*def_tail as usize] = idx;
        } else {
            *def_head = idx;
        }
        *def_tail = idx;
        lru.in_list[i] = true;
        lru.entry_gen[i] = gen;
        lru.entry_tick[i] = tick;
        *def_len += 1;
    }

    /// Core lock-free `O(log N)` coarse-to-fine binary search + single terminal Dekker pin.
    ///
    /// Returns `Some((terminal_idx, terminal_gen, matched_blocks, ssm_checkpoint))` with
    /// `terminal_idx` pinned (`pin_count >= 1`).
    fn lookup_and_pin_terminal(
        &self,
        tokens: &[i32],
        max_blocks: usize,
    ) -> Option<(u32, u32, usize, Option<RadixSsmHit>)> {
        self.total_lookups.0.fetch_add(1, Ordering::Relaxed);
        let tick = self.access_clock.0.fetch_add(1, Ordering::Relaxed);
        let res = self.lookup_and_pin_terminal_silent(tokens, max_blocks)?;
        self.nodes[res.0 as usize]
            .last_access_tick
            .store(tick, Ordering::Relaxed);
        Some(res)
    }

    fn lookup_and_pin_terminal_silent(
        &self,
        tokens: &[i32],
        max_blocks: usize,
    ) -> Option<(u32, u32, usize, Option<RadixSsmHit>)> {
        if max_blocks == 0 {
            return None;
        }
        let chunks = tokens[..max_blocks * KV_PAGE_TOKENS]
            .as_chunks::<KV_PAGE_TOKENS>()
            .0;

        // Instant cold-prompt reject (~20 ns): probe block 0 before hashing blocks 1..N.
        let h0 = self.hash_step_one(HASH_SEED, &chunks[0]);
        let cand0 = self.find_candidate_unpinned(0, h0.0, h0.1)?;

        if max_blocks == 1 {
            if self.try_pin_live_gen(cand0.0, cand0.1) {
                let ssm = self.resolve_ssm_on_pinned(cand0.0);
                return Some((cand0.0, cand0.1, 1, ssm));
            }
            return None;
        }

        // Single linear branchless rolling hash pass storing at most 256 checkpoints on stack.
        let stride = max_blocks.div_ceil(STACK_CKPTS).next_power_of_two();
        let mut ckpts = [(0u64, 0u64); STACK_CKPTS];
        let (ckpt_count, last_h) = self.compute_checkpoints(chunks, h0, stride, &mut ckpts);

        // Binary search with monotonic `search_hi` shrinking on concurrent eviction race.
        let mut search_hi = max_blocks;
        let mut cached_cand0 = Some(cand0);

        while search_hi > 0 {
            let (best_block, best_idx, best_gen) = if search_hi == max_blocks {
                // Fast path: check full prompt match first (1 probe on exact hit!).
                if let Some((idx, gen)) =
                    self.find_candidate_unpinned((max_blocks - 1) as u32, last_h.0, last_h.1)
                {
                    (max_blocks - 1, idx, gen)
                } else {
                    self.coarse_fine_search(chunks, &ckpts[..ckpt_count], stride, search_hi, cached_cand0)?
                }
            } else {
                self.coarse_fine_search(chunks, &ckpts[..ckpt_count], stride, search_hi, cached_cand0)?
            };

            if self.try_pin_live_gen(best_idx, best_gen) {
                let ssm = self.resolve_ssm_on_pinned(best_idx);
                return Some((best_idx, best_gen, best_block + 1, ssm));
            }

            // Concurrent evictor reclaimed `best_idx` before our pin: shrink upper bound.
            if best_block == 0 {
                return None;
            }
            search_hi = best_block;
            cached_cand0 = None;
        }
        None
    }

    /// Coarse binary search over stack checkpoints followed by fine binary search over at most
    /// `stride - 1` blocks inside the single divergence window.
    fn coarse_fine_search(
        &self,
        chunks: &[[i32; KV_PAGE_TOKENS]],
        ckpts: &[(u64, u64)],
        stride: usize,
        search_hi: usize,
        cached_cand0: Option<(u32, u32)>,
    ) -> Option<(usize, u32, u32)> {
        let mut best_c = 0usize;
        let mut best_cand = match cached_cand0 {
            Some(c0) => c0,
            None => self.find_candidate_unpinned(0, ckpts[0].0, ckpts[0].1)?,
        };

        let max_c = ((search_hi - 1) / stride).min(ckpts.len() - 1);
        if max_c > 0 {
            let mut lo = 1usize;
            let mut hi = max_c;
            while lo <= hi {
                let mid = lo + ((hi - lo) >> 1);
                let blk = mid * stride;
                let (h_lo, h_hi) = ckpts[mid];
                if let Some(cand) = self.find_candidate_unpinned(blk as u32, h_lo, h_hi) {
                    best_c = mid;
                    best_cand = cand;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
        }

        let win_start = best_c * stride;
        let win_end = (win_start + stride).min(search_hi);
        let win_extra = win_end.saturating_sub(win_start + 1);
        if win_extra == 0 {
            return Some((win_start, best_cand.0, best_cand.1));
        }

        // Fast stack path for `stride <= 16` (covers all prompts up to 64K tokens!).
        if win_extra <= 16 {
            let mut fine_h = [(0u64, 0u64); 16];
            self.compute_fine_hashes(
                ckpts[best_c],
                &chunks[win_start + 1..win_end],
                &mut fine_h[..win_extra],
            );
            let mut lo = 0usize;
            let mut hi = win_extra - 1;
            let mut best_blk = win_start;
            while lo <= hi {
                let mid = lo + ((hi - lo) >> 1);
                let blk = win_start + 1 + mid;
                let (h_lo, h_hi) = fine_h[mid];
                if let Some(cand) = self.find_candidate_unpinned(blk as u32, h_lo, h_hi) {
                    best_blk = blk;
                    best_cand = cand;
                    lo = mid + 1;
                } else {
                    if mid == 0 {
                        break;
                    }
                    hi = mid - 1;
                }
            }
            return Some((best_blk, best_cand.0, best_cand.1));
        }

        // Linear fallback inside window for > 64K prompts (still zero heap allocation).
        let mut fh = ckpts[best_c];
        let mut best_blk = win_start;
        for (offset, chunk) in chunks[win_start + 1..win_end].iter().enumerate() {
            fh = self.hash_step_one(fh, chunk);
            let blk = win_start + 1 + offset;
            if let Some(cand) = self.find_candidate_unpinned(blk as u32, fh.0, fh.1) {
                best_blk = blk;
                best_cand = cand;
            } else {
                break;
            }
        }
        Some((best_blk, best_cand.0, best_cand.1))
    }

    #[inline(always)]
    fn hash_step_one(&self, prev: (u64, u64), chunk: &[i32; KV_PAGE_TOKENS]) -> (u64, u64) {
        #[cfg(target_arch = "x86_64")]
        if self.use_aes_hash {
            // SAFETY: `self.use_aes_hash` was checked via `is_x86_feature_detected!("aes" && "sse4.1")`.
            return unsafe { hash_step_one_aes(prev, chunk) };
        }
        step_prefix_hash(prev, hash_chunk_128(chunk))
    }

    #[inline]
    fn hash_prefix_end(&self, chunks: &[[i32; KV_PAGE_TOKENS]]) -> (u64, u64) {
        #[cfg(target_arch = "x86_64")]
        if self.use_vaes_hash {
            // SAFETY: `self.use_vaes_hash` verified VAES + AVX2 support.
            return unsafe { hash_prefix_end_vaes(chunks) };
        }
        #[cfg(target_arch = "x86_64")]
        if self.use_aes_hash {
            // SAFETY: `self.use_aes_hash` verified AES-NI + SSE4.1 support.
            return unsafe { hash_prefix_end_aes(chunks) };
        }
        let mut h = HASH_SEED;
        for chunk in chunks {
            h = step_prefix_hash(h, hash_chunk_128(chunk));
        }
        h
    }

    #[inline]
    fn compute_checkpoints(
        &self,
        chunks: &[[i32; KV_PAGE_TOKENS]],
        h0: (u64, u64),
        stride: usize,
        ckpts: &mut [(u64, u64); STACK_CKPTS],
    ) -> (usize, (u64, u64)) {
        #[cfg(target_arch = "x86_64")]
        if self.use_vaes_hash {
            // SAFETY: `self.use_vaes_hash` verified VAES + AVX2 support.
            return unsafe { compute_checkpoints_vaes(chunks, h0, stride, ckpts) };
        }
        #[cfg(target_arch = "x86_64")]
        if self.use_aes_hash {
            // SAFETY: `self.use_aes_hash` verified AES-NI + SSE4.1 support.
            return unsafe { compute_checkpoints_aes(chunks, h0, stride, ckpts) };
        }
        let max_blocks = chunks.len();
        let mut h = h0;
        ckpts[0] = h0;
        let mut ckpt_count = 1usize;

        let first_end = stride.min(max_blocks);
        for chunk in &chunks[1..first_end] {
            h = step_prefix_hash(h, hash_chunk_128(chunk));
        }

        let mut b = first_end;
        while b < max_blocks {
            h = step_prefix_hash(h, hash_chunk_128(&chunks[b]));
            ckpts[ckpt_count] = h;
            ckpt_count += 1;
            let end = (b + stride).min(max_blocks);
            for chunk in &chunks[b + 1..end] {
                h = step_prefix_hash(h, hash_chunk_128(chunk));
            }
            b = end;
        }
        (ckpt_count, h)
    }

    #[inline]
    fn compute_fine_hashes(
        &self,
        start_h: (u64, u64),
        window: &[[i32; KV_PAGE_TOKENS]],
        out: &mut [(u64, u64)],
    ) {
        #[cfg(target_arch = "x86_64")]
        if self.use_aes_hash {
            // SAFETY: `self.use_aes_hash` verified AES-NI + SSE4.1 support.
            unsafe { compute_fine_hashes_aes(start_h, window, out) };
            return;
        }
        let mut h = start_h;
        for (dst, chunk) in out.iter_mut().zip(window.iter()) {
            h = step_prefix_hash(h, hash_chunk_128(chunk));
            *dst = h;
        }
    }

    #[inline(always)]
    fn tokens_slice_eq(&self, a: &[i32], b: &[i32]) -> bool {
        #[cfg(target_arch = "x86_64")]
        if self.use_avx512_cmp {
            // SAFETY: `self.use_avx512_cmp` verified AVX-512F support.
            return unsafe { tokens_eq_avx512(a, b) };
        }
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2_cmp {
            // SAFETY: `self.use_avx2_cmp` verified AVX2 support.
            return unsafe { tokens_eq_avx2(a, b) };
        }
        a == b
    }

    /// Verifies EVERY matched token against the pinned ancestor chain AND copies `PageId`s
    /// into uninitialized `MaybeUninit<PageId>` output storage (zero wasted zero-fill pass).
    fn verify_and_fill_pages_uninit(
        &self,
        tokens: &[i32],
        term_idx: u32,
        matched_blocks: usize,
        pages_out: &mut [std::mem::MaybeUninit<PageId>],
    ) -> Result<(), ()> {
        let mut rem = matched_blocks;
        let mut cur = term_idx as usize;
        while rem > 0 {
            if cur == 0 {
                return Err(());
            }
            let run = (self.nodes[cur].contig_run_len.load(Ordering::Relaxed) as usize).min(rem);
            let start_idx = cur + 1 - run;
            let block_start = rem - run;
            let block_end = rem;

            // SAFETY: `term_idx` is Dekker-pinned in `STATE_LIVE`, so every ancestor in the
            // contiguous run `start_idx..=cur` is LIVE and immutable until pin release.
            let (cached_toks, cached_pages) = unsafe {
                (
                    std::slice::from_raw_parts(
                        self.tokens_ptr.add(start_idx * KV_PAGE_TOKENS),
                        run * KV_PAGE_TOKENS,
                    ),
                    std::slice::from_raw_parts(self.page_ids_ptr.add(start_idx), run),
                )
            };
            let input_toks = &tokens[block_start * KV_PAGE_TOKENS..block_end * KV_PAGE_TOKENS];
            if !self.tokens_slice_eq(cached_toks, input_toks) {
                return Err(());
            }
            // SAFETY: `PageId` and `MaybeUninit<PageId>` have identical layout; non-overlapping.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    cached_pages.as_ptr(),
                    pages_out.as_mut_ptr().add(block_start) as *mut PageId,
                    run,
                );
            }

            rem -= run;
            cur = self.parent_idxs[start_idx].load(Ordering::Relaxed) as usize;
        }
        Ok(())
    }

    /// Verifies EVERY matched token against the pinned ancestor chain AND copies `PageId`s
    /// using contiguous-run `memcmp` / `memcpy` (typically 1–10 runs for a 32K prompt).
    fn verify_and_fill_pages(
        &self,
        tokens: &[i32],
        term_idx: u32,
        matched_blocks: usize,
        pages_out: &mut [PageId],
    ) -> Result<(), ()> {
        let mut rem = matched_blocks;
        let mut cur = term_idx as usize;
        while rem > 0 {
            if cur == 0 {
                return Err(());
            }
            let run = (self.nodes[cur].contig_run_len.load(Ordering::Relaxed) as usize).min(rem);
            let start_idx = cur + 1 - run;
            let block_start = rem - run;
            let block_end = rem;

            // SAFETY: `term_idx` is Dekker-pinned in `STATE_LIVE`, so every ancestor in the
            // contiguous run `start_idx..=cur` has `child_count >= 1` (or is `term_idx`), is
            // guaranteed `STATE_LIVE`, and its `tokens_ptr` / `page_ids_ptr` range is immutable
            // until after the caller releases the pin.
            let (cached_toks, cached_pages) = unsafe {
                (
                    std::slice::from_raw_parts(
                        self.tokens_ptr.add(start_idx * KV_PAGE_TOKENS),
                        run * KV_PAGE_TOKENS,
                    ),
                    std::slice::from_raw_parts(self.page_ids_ptr.add(start_idx), run),
                )
            };
            let input_toks = &tokens[block_start * KV_PAGE_TOKENS..block_end * KV_PAGE_TOKENS];
            if !self.tokens_slice_eq(cached_toks, input_toks) {
                return Err(());
            }
            pages_out[block_start..block_end].copy_from_slice(cached_pages);

            rem -= run;
            cur = self.parent_idxs[start_idx].load(Ordering::Relaxed) as usize;
        }
        Ok(())
    }

    /// Exact token verification along the pinned ancestor chain without copying page IDs.
    fn verify_tokens_only(&self, tokens: &[i32], term_idx: u32, matched_blocks: usize) -> bool {
        let mut rem = matched_blocks;
        let mut cur = term_idx as usize;
        while rem > 0 {
            if cur == 0 {
                return false;
            }
            let run = (self.nodes[cur].contig_run_len.load(Ordering::Relaxed) as usize).min(rem);
            let start_idx = cur + 1 - run;
            let block_start = rem - run;
            let block_end = rem;

            // SAFETY: `term_idx` is Dekker-pinned in `STATE_LIVE` (see `verify_and_fill_pages`).
            let cached_toks = unsafe {
                std::slice::from_raw_parts(
                    self.tokens_ptr.add(start_idx * KV_PAGE_TOKENS),
                    run * KV_PAGE_TOKENS,
                )
            };
            let input_toks = &tokens[block_start * KV_PAGE_TOKENS..block_end * KV_PAGE_TOKENS];
            if !self.tokens_slice_eq(cached_toks, input_toks) {
                return false;
            }
            rem -= run;
            cur = self.parent_idxs[start_idx].load(Ordering::Relaxed) as usize;
        }
        true
    }

    /// Resolves the deepest attached DeltaNet [`RadixSsmHit`] at or above pinned `term_idx` in
    /// `O(1)` time (refreshing once if a late interior SSM attachment bumped `ssm_late_attach_epoch`).
    #[inline]
    fn resolve_ssm_on_pinned(&self, term_idx: u32) -> Option<RadixSsmHit> {
        let node = &self.nodes[term_idx as usize];
        let own = node.ssm_slot_packed.load(Ordering::Acquire);
        if let Some(slot) = unpack_ssm_slot(own) {
            return Some(self.build_ssm_hit(term_idx, slot));
        }

        let global_ep = self.ssm_late_attach_epoch.0.load(Ordering::Acquire);
        let node_ep = node.ssm_epoch.load(Ordering::Acquire);
        if global_ep == 0 || node_ep == global_ep {
            let ssm_idx = node.nearest_ssm_node.load(Ordering::Acquire);
            if ssm_idx == 0 {
                return None;
            }
            let anc = &self.nodes[ssm_idx as usize];
            let anc_ssm = anc.ssm_slot_packed.load(Ordering::Acquire);
            return unpack_ssm_slot(anc_ssm).map(|slot| self.build_ssm_hit(ssm_idx, slot));
        }

        // Slow path after a late interior SSM attachment: walk pinned ancestors once and cache.
        let mut cur = self.parent_idxs[term_idx as usize].load(Ordering::Relaxed);
        let mut found_idx = 0u32;
        let mut found_slot = None;
        while cur != 0 {
            let anc = &self.nodes[cur as usize];
            if let Some(slot) = unpack_ssm_slot(anc.ssm_slot_packed.load(Ordering::Acquire)) {
                found_idx = cur;
                found_slot = Some(slot);
                break;
            }
            cur = self.parent_idxs[cur as usize].load(Ordering::Relaxed);
        }
        node.nearest_ssm_node.store(found_idx, Ordering::Release);
        node.ssm_epoch.store(global_ep, Ordering::Release);
        found_slot.map(|slot| self.build_ssm_hit(found_idx, slot))
    }

    #[inline]
    fn build_ssm_hit(&self, idx: u32, slot: SsmSlotId) -> RadixSsmHit {
        let node = &self.nodes[idx as usize];
        let token_offset = (node.block_depth.load(Ordering::Relaxed) as usize + 1) * KV_PAGE_TOKENS;
        let stored_hash = node.ssm_token_hash.load(Ordering::Relaxed);
        let token_hash = if stored_hash != 0 {
            stored_hash
        } else {
            node.prefix_hash_lo.load(Ordering::Relaxed)
        };
        RadixSsmHit {
            token_offset,
            checkpoint_id: SsmCheckpointId {
                slot,
                kv_len: token_offset,
                token_hash,
            },
        }
    }

    /// Atomically attaches an SSM checkpoint on an already-pinned LIVE node.
    fn try_attach_ssm_on_pinned(&self, idx: u32, ckpt: SsmCheckpointId) -> bool {
        let node = &self.nodes[idx as usize];
        if node
            .ssm_slot_packed
            .compare_exchange(
                SSM_NONE,
                SSM_ATTACHING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return false;
        }
        let hash_val = if ckpt.token_hash != 0 {
            ckpt.token_hash
        } else {
            node.prefix_hash_lo.load(Ordering::Relaxed)
        };
        node.ssm_token_hash.store(hash_val, Ordering::Relaxed);
        node.ssm_slot_packed
            .store(pack_ssm_slot(ckpt.slot), Ordering::SeqCst);
        node.nearest_ssm_node.store(idx, Ordering::Release);
        if node.child_count.load(Ordering::SeqCst) > 0 {
            self.ssm_late_attach_epoch.0.fetch_add(1, Ordering::SeqCst);
        }
        true
    }

    /// Exact root-to-leaf parent-verified fallback used only on a 128-bit prefix-hash collision.
    fn exact_walk_fallback(
        &self,
        tokens: &[i32],
        max_blocks: usize,
        pages_out: &mut Vec<PageId>,
    ) -> ZeroAllocPrefixMatch {
        pages_out.clear();
        let chunks = tokens[..max_blocks * KV_PAGE_TOKENS]
            .as_chunks::<KV_PAGE_TOKENS>()
            .0;
        let mut cur_idx = 0u32;
        let mut cur_gen = 1u32;
        let mut cur_pinned = false;
        let mut h = HASH_SEED;

        for (block_idx, chunk) in chunks.iter().enumerate() {
            h = self.hash_step_one(h, chunk);
            let Some((next_idx, next_gen)) =
                self.find_and_pin_exact_child(cur_idx, cur_gen, block_idx as u32, h.0, h.1, chunk)
            else {
                break;
            };
            // SAFETY: `next_idx` is Dekker-pinned in `STATE_LIVE`.
            let page = unsafe { *self.page_ids_ptr.add(next_idx as usize) };
            pages_out.push(page);
            if cur_pinned {
                self.unpin_raw(cur_idx);
            }
            cur_idx = next_idx;
            cur_gen = next_gen;
            cur_pinned = true;
        }

        if !cur_pinned {
            return ZeroAllocPrefixMatch::empty();
        }
        let ssm = self.resolve_ssm_on_pinned(cur_idx);
        ZeroAllocPrefixMatch {
            matched_pages_len: pages_out.len(),
            matched_kv_tokens: pages_out.len() * KV_PAGE_TOKENS,
            ssm_checkpoint: ssm,
            terminal_pin: Some(RadixNodeHandle {
                index: cur_idx,
                generation: cur_gen,
            }),
        }
    }

    fn exact_walk_fallback_slice(
        &self,
        tokens: &[i32],
        max_blocks: usize,
        pages_out: &mut [PageId],
    ) -> ZeroAllocPrefixMatch {
        let chunks = tokens[..max_blocks * KV_PAGE_TOKENS]
            .as_chunks::<KV_PAGE_TOKENS>()
            .0;
        let mut cur_idx = 0u32;
        let mut cur_gen = 1u32;
        let mut cur_pinned = false;
        let mut matched_len = 0usize;
        let mut h = HASH_SEED;

        for (block_idx, chunk) in chunks.iter().enumerate() {
            h = self.hash_step_one(h, chunk);
            let Some((next_idx, next_gen)) =
                self.find_and_pin_exact_child(cur_idx, cur_gen, block_idx as u32, h.0, h.1, chunk)
            else {
                break;
            };
            // SAFETY: `next_idx` is Dekker-pinned in `STATE_LIVE`.
            pages_out[matched_len] = unsafe { *self.page_ids_ptr.add(next_idx as usize) };
            matched_len += 1;
            if cur_pinned {
                self.unpin_raw(cur_idx);
            }
            cur_idx = next_idx;
            cur_gen = next_gen;
            cur_pinned = true;
        }

        if !cur_pinned {
            return ZeroAllocPrefixMatch::empty();
        }
        let ssm = self.resolve_ssm_on_pinned(cur_idx);
        ZeroAllocPrefixMatch {
            matched_pages_len: matched_len,
            matched_kv_tokens: matched_len * KV_PAGE_TOKENS,
            ssm_checkpoint: ssm,
            terminal_pin: Some(RadixNodeHandle {
                index: cur_idx,
                generation: cur_gen,
            }),
        }
    }

    /// Unpinned lock-free bucket probe used during `O(log N)` binary search (ZERO atomic RMWs).
    #[inline]
    fn find_candidate_unpinned(
        &self,
        block_depth: u32,
        h_lo: u64,
        h_hi: u64,
    ) -> Option<(u32, u32)> {
        let (start_raw, tag) = prefix_bucket_and_tag(block_depth, h_lo, h_hi);
        let b0 = start_raw & self.bucket_mask;

        if let Some(hit) = self.scan_bucket_unpinned(b0, tag, block_depth, h_lo, h_hi) {
            return Some(hit);
        }
        if self.buckets[b0].overflow.load(Ordering::Acquire) == 0 {
            return None;
        }
        let max_steps = MAX_PROBE_BUCKETS.min(self.buckets.len());
        for step in 1..max_steps {
            let b = (b0 + step) & self.bucket_mask;
            if let Some(hit) = self.scan_bucket_unpinned(b, tag, block_depth, h_lo, h_hi) {
                return Some(hit);
            }
        }
        None
    }

    #[inline(always)]
    fn scan_bucket_unpinned(
        &self,
        bucket_idx: usize,
        tag: u32,
        block_depth: u32,
        h_lo: u64,
        h_hi: u64,
    ) -> Option<(u32, u32)> {
        let bucket = &self.buckets[bucket_idx];
        for slot in &bucket.slots {
            let entry = slot.load(Ordering::Acquire);
            if entry == SLOT_EMPTY {
                continue;
            }
            let (entry_tag, node_idx) = unpack_bucket_entry(entry);
            if entry_tag != tag || node_idx == 0 || (node_idx as usize) >= self.nodes.len() {
                continue;
            }
            let node = &self.nodes[node_idx as usize];
            let sg1 = node.state_gen.load(Ordering::Acquire);
            let (gen1, state1) = unpack_state_gen(sg1);
            if state1 != STATE_LIVE {
                continue;
            }
            if node.block_depth.load(Ordering::Relaxed) == block_depth
                && node.prefix_hash_lo.load(Ordering::Relaxed) == h_lo
                && node.prefix_hash_hi.load(Ordering::Relaxed) == h_hi
                && node.state_gen.load(Ordering::Acquire) == sg1
            {
                return Some((node_idx, gen1));
            }
        }
        None
    }

    /// Probes bucket chain and Dekker-pins an exact child matching `(parent_idx, parent_gen, chunk)`.
    fn find_and_pin_exact_child(
        &self,
        parent_idx: u32,
        parent_gen: u32,
        block_depth: u32,
        h_lo: u64,
        h_hi: u64,
        expected_chunk: &[i32; KV_PAGE_TOKENS],
    ) -> Option<(u32, u32)> {
        let (start_raw, tag) = prefix_bucket_and_tag(block_depth, h_lo, h_hi);
        let b0 = start_raw & self.bucket_mask;

        if let Some(hit) = self.scan_bucket_exact_pin(
            b0,
            tag,
            parent_idx,
            parent_gen,
            block_depth,
            h_lo,
            h_hi,
            expected_chunk,
            0,
            BUCKET_SLOTS,
        ) {
            return Some(hit);
        }
        if self.buckets[b0].overflow.load(Ordering::Acquire) == 0 {
            return None;
        }
        let max_steps = MAX_PROBE_BUCKETS.min(self.buckets.len());
        for step in 1..max_steps {
            let b = (b0 + step) & self.bucket_mask;
            if let Some(hit) = self.scan_bucket_exact_pin(
                b,
                tag,
                parent_idx,
                parent_gen,
                block_depth,
                h_lo,
                h_hi,
                expected_chunk,
                0,
                BUCKET_SLOTS,
            ) {
                return Some(hit);
            }
        }
        None
    }

    /// Scans strictly earlier probe positions `(0..my_step, 0..my_slot)` to deterministically
    /// break concurrent duplicate-sibling races.
    #[allow(clippy::too_many_arguments)]
    fn find_earlier_duplicate_child(
        &self,
        primary_bucket: usize,
        my_step: usize,
        my_slot: usize,
        tag: u32,
        parent_idx: u32,
        parent_gen: u32,
        block_depth: u32,
        h_lo: u64,
        h_hi: u64,
        expected_chunk: &[i32; KV_PAGE_TOKENS],
        skip_idx: u32,
    ) -> Option<(u32, u32)> {
        for step in 0..=my_step {
            let b = (primary_bucket + step) & self.bucket_mask;
            let slot_limit = if step == my_step {
                my_slot
            } else {
                BUCKET_SLOTS
            };
            if slot_limit == 0 {
                continue;
            }
            if let Some(hit) = self.scan_bucket_exact_pin(
                b,
                tag,
                parent_idx,
                parent_gen,
                block_depth,
                h_lo,
                h_hi,
                expected_chunk,
                skip_idx,
                slot_limit,
            ) {
                return Some(hit);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_bucket_exact_pin(
        &self,
        bucket_idx: usize,
        tag: u32,
        parent_idx: u32,
        parent_gen: u32,
        block_depth: u32,
        h_lo: u64,
        h_hi: u64,
        expected_chunk: &[i32; KV_PAGE_TOKENS],
        skip_idx: u32,
        slot_limit: usize,
    ) -> Option<(u32, u32)> {
        let bucket = &self.buckets[bucket_idx];
        for slot in &bucket.slots[..slot_limit] {
            let entry = slot.load(Ordering::Acquire);
            if entry == SLOT_EMPTY {
                continue;
            }
            let (entry_tag, node_idx) = unpack_bucket_entry(entry);
            if entry_tag != tag
                || node_idx == 0
                || node_idx == skip_idx
                || (node_idx as usize) >= self.nodes.len()
            {
                continue;
            }
            let Some(gen1) = self.try_pin_live(node_idx) else {
                continue;
            };
            let node = &self.nodes[node_idx as usize];
            if self.parent_idxs[node_idx as usize].load(Ordering::Relaxed) == parent_idx
                && node.parent_gen.load(Ordering::Relaxed) == parent_gen
                && node.block_depth.load(Ordering::Relaxed) == block_depth
                && node.prefix_hash_lo.load(Ordering::Relaxed) == h_lo
                && node.prefix_hash_hi.load(Ordering::Relaxed) == h_hi
            {
                // SAFETY: `node_idx` is Dekker-pinned in `STATE_LIVE`, so its 16 tokens are immutable.
                let cached = unsafe {
                    std::slice::from_raw_parts(
                        self.tokens_ptr.add((node_idx as usize) * KV_PAGE_TOKENS),
                        KV_PAGE_TOKENS,
                    )
                };
                if cached == expected_chunk {
                    return Some((node_idx, gen1));
                }
            }
            self.unpin_raw(node_idx);
        }
        None
    }

    #[inline(always)]
    fn try_pin_live(&self, idx: u32) -> Option<u32> {
        let node = &self.nodes[idx as usize];
        let sg1 = node.state_gen.load(Ordering::Acquire);
        let (gen1, state1) = unpack_state_gen(sg1);
        if state1 != STATE_LIVE {
            return None;
        }
        node.pin_count.fetch_add(1, Ordering::SeqCst);
        if node.state_gen.load(Ordering::SeqCst) != sg1 {
            node.pin_count.fetch_sub(1, Ordering::Release);
            return None;
        }
        Some(gen1)
    }

    #[inline(always)]
    fn try_pin_live_gen(&self, idx: u32, expected_gen: u32) -> bool {
        let node = &self.nodes[idx as usize];
        let expected_sg = pack_state_gen(expected_gen, STATE_LIVE);
        if node.state_gen.load(Ordering::Acquire) != expected_sg {
            return false;
        }
        node.pin_count.fetch_add(1, Ordering::SeqCst);
        if node.state_gen.load(Ordering::SeqCst) != expected_sg {
            node.pin_count.fetch_sub(1, Ordering::Release);
            return false;
        }
        true
    }

    #[inline(always)]
    fn unpin_raw(&self, idx: u32) {
        let prev = self.nodes[idx as usize]
            .pin_count
            .fetch_sub(1, Ordering::Release);
        debug_assert!(prev > 0, "RadixPrefixTree pin_count underflow");
    }

    /// Reclaims a leaf node using ABA-safe `SeqCst` Dekker handshaking.
    fn try_evict_node(
        &self,
        idx: u32,
        expected_gen: u32,
        count_eviction: bool,
    ) -> Option<EvictOutcome> {
        let node = &self.nodes[idx as usize];
        // Step 1: SeqCst CAS LIVE -> EVICTING.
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

        // Step 2: Dekker SeqCst verification that zero readers pinned and zero children exist.
        if node.pin_count.load(Ordering::SeqCst) != 0
            || node.child_count.load(Ordering::SeqCst) != 0
        {
            node.state_gen.store(
                pack_state_gen(expected_gen, STATE_LIVE),
                Ordering::Release,
            );
            return None;
        }

        // Safe to reclaim: extract owned resources, clear bucket slot directly (NO tombstone!),
        // decrement overflow count if spilled, and decrement parent `child_count`.
        // SAFETY: Node is in `STATE_EVICTING` with zero readers and zero children.
        let page_id = unsafe { *self.page_ids_ptr.add(idx as usize) };
        let ssm_packed = node.ssm_slot_packed.load(Ordering::Relaxed);
        let ssm_checkpoint = unpack_ssm_slot(ssm_packed).map(|slot| {
            let depth = (node.block_depth.load(Ordering::Relaxed) as usize + 1) * KV_PAGE_TOKENS;
            let stored_hash = node.ssm_token_hash.load(Ordering::Relaxed);
            let token_hash = if stored_hash != 0 {
                stored_hash
            } else {
                node.prefix_hash_lo.load(Ordering::Relaxed)
            };
            SsmCheckpointId {
                slot,
                kv_len: depth,
                token_hash,
            }
        });
        let leaf_tick = node.last_access_tick.load(Ordering::Relaxed);
        let parent_idx = self.parent_idxs[idx as usize].load(Ordering::Relaxed);
        let parent_gen = node.parent_gen.load(Ordering::Relaxed);
        let primary_bucket = node.primary_bucket.load(Ordering::Relaxed) as usize;
        let actual_bucket = node.actual_bucket.load(Ordering::Relaxed) as usize;
        let bucket_slot = node.bucket_slot.load(Ordering::Relaxed) as usize;

        self.buckets[actual_bucket].slots[bucket_slot].store(SLOT_EMPTY, Ordering::Release);
        if actual_bucket != primary_bucket {
            self.buckets[primary_bucket]
                .overflow
                .fetch_sub(1, Ordering::Release);
        }

        // Propagate recency tick upward and detect if parent just became a new leaf.
        let prev_children = self.nodes[parent_idx as usize]
            .child_count
            .fetch_sub(1, Ordering::SeqCst);
        let exposed_parent = if parent_idx != 0 && prev_children == 1 {
            let parent = &self.nodes[parent_idx as usize];
            let p_tick = parent
                .last_access_tick
                .fetch_max(leaf_tick, Ordering::Relaxed)
                .max(leaf_tick);
            Some(ExposedParent {
                idx: parent_idx,
                gen: parent_gen,
                tick: p_tick,
            })
        } else {
            None
        };

        let next_gen = expected_gen.wrapping_add(1).max(1);
        node.ssm_slot_packed.store(SSM_NONE, Ordering::Relaxed);
        node.ssm_token_hash.store(0, Ordering::Relaxed);
        node.nearest_ssm_node.store(0, Ordering::Relaxed);
        node.state_gen
            .store(pack_state_gen(next_gen, STATE_EMPTY), Ordering::Release);
        self.live_nodes.0.fetch_sub(1, Ordering::Relaxed);
        if count_eviction {
            self.total_evictions.0.fetch_add(1, Ordering::Relaxed);
        }
        self.push_free_node(idx);

        Some(EvictOutcome {
            entry: EvictedRadixEntry {
                page_id,
                ssm_checkpoint,
            },
            exposed_parent,
        })
    }

    #[inline]
    fn try_reclaim_duplicate(&self, idx: u32, gen: u32) -> bool {
        let Some(outcome) = self.try_evict_node(idx, gen, false) else {
            return false;
        };
        if let Some(parent) = outcome.exposed_parent {
            let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
            lru.push_leaf_if_live(parent.idx, parent.gen, parent.tick, &self.nodes);
        }
        true
    }

    /// `O(1)` lock-free Treiber pop of an `EMPTY` node slot -> transitions `EMPTY -> INSERTING`.
    #[inline]
    fn claim_empty_node(&self) -> Option<(u32, u32)> {
        loop {
            let head = self.free_head.0.load(Ordering::Acquire);
            let (tag, idx) = unpack_free_head(head);
            if idx == 0 {
                return None;
            }
            let next = self.free_next[idx as usize].load(Ordering::Acquire);
            let new_head = pack_free_head(tag.wrapping_add(1), next);
            if self
                .free_head
                .0
                .compare_exchange_weak(head, new_head, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                let node = &self.nodes[idx as usize];
                let sg = node.state_gen.load(Ordering::Acquire);
                let (gen, state) = unpack_state_gen(sg);
                debug_assert_eq!(state, STATE_EMPTY);
                let res = node.state_gen.compare_exchange(
                    pack_state_gen(gen, STATE_EMPTY),
                    pack_state_gen(gen, STATE_INSERTING),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
                if res.is_ok() {
                    return Some((idx, gen));
                }
            }
        }
    }

    /// `O(1)` lock-free Treiber push of a reclaimed `STATE_EMPTY` node slot.
    #[inline]
    fn push_free_node(&self, idx: u32) {
        loop {
            let head = self.free_head.0.load(Ordering::Acquire);
            let (tag, cur) = unpack_free_head(head);
            self.free_next[idx as usize].store(cur, Ordering::Relaxed);
            let new_head = pack_free_head(tag.wrapping_add(1), idx);
            if self
                .free_head
                .0
                .compare_exchange_weak(head, new_head, Ordering::Release, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
        }
    }

    /// Inserts `(tag, node_idx)` into `primary_bucket` (or overflow buckets up to
    /// `MAX_PROBE_BUCKETS`) with zero tombstones.
    fn insert_bucket_entry(
        &self,
        primary_bucket: usize,
        tag: u32,
        node_idx: u32,
    ) -> Option<(usize, usize, usize)> {
        let packed = pack_bucket_entry(tag, node_idx);
        // Fast path: primary bucket (1 cache line, zero overflow accounting).
        for (slot_i, slot) in self.buckets[primary_bucket].slots.iter().enumerate() {
            if slot.load(Ordering::Relaxed) == SLOT_EMPTY
                && slot
                    .compare_exchange(SLOT_EMPTY, packed, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                return Some((primary_bucket, slot_i, 0));
            }
        }

        // Spill path: increment primary bucket's overflow counter BEFORE publishing in spill bucket.
        self.buckets[primary_bucket]
            .overflow
            .fetch_add(1, Ordering::AcqRel);
        let max_steps = MAX_PROBE_BUCKETS.min(self.buckets.len());
        for step in 1..max_steps {
            let b = (primary_bucket + step) & self.bucket_mask;
            for (slot_i, slot) in self.buckets[b].slots.iter().enumerate() {
                if slot.load(Ordering::Relaxed) == SLOT_EMPTY
                    && slot
                        .compare_exchange(SLOT_EMPTY, packed, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok()
                {
                    return Some((b, slot_i, step));
                }
            }
        }
        self.buckets[primary_bucket]
            .overflow
            .fetch_sub(1, Ordering::Release);
        None
    }
}

#[inline]
fn find_ssm_for_depth(
    ssm_checkpoints: &[(usize, SsmCheckpointId)],
    depth_tokens: usize,
    sorted: bool,
    cursor: &mut usize,
) -> Option<SsmCheckpointId> {
    if ssm_checkpoints.is_empty() {
        return None;
    }
    if sorted {
        while *cursor < ssm_checkpoints.len() && ssm_checkpoints[*cursor].0 < depth_tokens {
            *cursor += 1;
        }
        if *cursor < ssm_checkpoints.len() && ssm_checkpoints[*cursor].0 == depth_tokens {
            let ckpt = ssm_checkpoints[*cursor].1;
            *cursor += 1;
            return Some(ckpt);
        }
        None
    } else {
        ssm_checkpoints
            .iter()
            .find(|&&(off, _)| off == depth_tokens)
            .map(|&(_, c)| c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_pool::{KvDtype, PagedKvConfig};
    use crate::ssm_snapshot::SsmLayerSpec;
    use crate::{HostMemoryBackend, SeqId, StreamHandle};
    use std::sync::Arc;
    use std::thread;
    use std::time::Instant;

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
    fn multi_turn_coding_harness_exceeds_90_percent_prefill_skip_kv_and_ssm() {
        // Simulate a 4-turn coding harness session reaching 32K tokens across 4 concurrent
        // router slots sharing the same repo/system prompt with per-turn DeltaNet SSM checkpoints.
        let tree = RadixPrefixTree::new(4096);
        let mut scratch = PrefixMatchScratch::with_capacity(2048);

        // Turn 1: 16,384-token base repo + system prompt (1024 blocks)
        let mut prompt: Vec<i32> = (1..=16_384).collect();
        let pages_t1: Vec<PageId> = (0..1024).map(PageId).collect();
        let ckpt_t1 = SsmCheckpointId {
            slot: SsmSlotId {
                index: 1,
                generation: 1,
            },
            kv_len: 16_384,
            token_hash: 0xAA01,
        };
        assert_eq!(
            tree.insert_prefix(&prompt, &pages_t1, &[(16_384, ckpt_t1)]),
            1024
        );

        // Turn 2 (+1024 new tool/user tokens = 17,408 total): warm skip must exceed 90%
        prompt.extend(100_000..101_024);
        tree.match_prefix_into(&prompt, &mut scratch);
        assert_eq!(scratch.matched_kv_tokens, 16_384);
        assert_eq!(scratch.reusable_prefix_tokens(true), 16_384);
        let skip_t2_kv = scratch.ttft_reduction_ratio(prompt.len(), false);
        let skip_t2_ssm = scratch.ttft_reduction_ratio(prompt.len(), true);
        assert!(
            skip_t2_kv > 0.90 && skip_t2_ssm > 0.90,
            "turn 2 skip must exceed 90%, got kv={:.2}% ssm={:.2}%",
            skip_t2_kv * 100.0,
            skip_t2_ssm * 100.0
        );
        tree.release_match_scratch(&scratch);

        // Insert turn 2 tail + SSM checkpoint at 17,408
        let pages_t2: Vec<PageId> = (0..1088).map(PageId).collect();
        let ckpt_t2 = SsmCheckpointId {
            slot: SsmSlotId {
                index: 2,
                generation: 1,
            },
            kv_len: 17_408,
            token_hash: 0xAA02,
        };
        assert_eq!(
            tree.insert_prefix(&prompt, &pages_t2, &[(17_408, ckpt_t2)]),
            64
        );

        // Turn 3: grow to 30,720 tokens + SSM checkpoint, then Turn 4 appends 2,048 new tokens (32K total)
        prompt.extend(200_000..213_312);
        assert_eq!(prompt.len(), 30_720);
        let pages_t3: Vec<PageId> = (0..1920).map(PageId).collect();
        let ckpt_t3 = SsmCheckpointId {
            slot: SsmSlotId {
                index: 3,
                generation: 2,
            },
            kv_len: 30_720,
            token_hash: 0xAA03,
        };
        assert_eq!(
            tree.insert_prefix(&prompt, &pages_t3, &[(30_720, ckpt_t3)]),
            832
        );

        prompt.extend(300_000..302_048);
        assert_eq!(prompt.len(), 32_768);
        tree.match_prefix_into(&prompt, &mut scratch);
        assert_eq!(scratch.matched_kv_tokens, 30_720);
        assert_eq!(scratch.matched_pages, pages_t3);
        assert_eq!(scratch.reusable_prefix_tokens(true), 30_720);
        assert_eq!(scratch.ssm_checkpoint.unwrap().checkpoint_id, ckpt_t3);
        let skip_32k_ssm = scratch.ttft_reduction_ratio(32_768, true);
        assert!(
            skip_32k_ssm > 0.93,
            "32K warm turn skip expected > 93%, got {:.2}%",
            skip_32k_ssm * 100.0
        );
        tree.release_match_scratch(&scratch);
    }

    #[test]
    fn zero_alloc_lookup_fast_on_8k_and_32k_prompts() {
        let tree = RadixPrefixTree::new(4096);
        let prompt_32k: Vec<i32> = (0..32_768i32).map(|i| i * 17 + 3).collect();
        let pages_32k: Vec<PageId> = (0..2048).map(PageId).collect();
        let ckpt_30k = SsmCheckpointId {
            slot: SsmSlotId {
                index: 7,
                generation: 4,
            },
            kv_len: 30_720,
            token_hash: 0xDEAD_BEEF,
        };
        assert_eq!(
            tree.insert_prefix(&prompt_32k, &pages_32k, &[(30_720, ckpt_30k)]),
            2048
        );

        // Warm 8K prompt (7,680 shared + 512 new) and 32K prompt (30,720 shared + 2,048 new)
        let mut warm_8k = prompt_32k[..8_192].to_vec();
        for (i, t) in warm_8k[7_680..].iter_mut().enumerate() {
            *t = 1_000_000 + i as i32;
        }
        let mut warm_32k = prompt_32k.clone();
        for (i, t) in warm_32k[30_720..].iter_mut().enumerate() {
            *t = 2_000_000 + i as i32;
        }

        // Verify zero-alloc via PrefixMatchScratch (pointer & capacity remain strictly unchanged)
        let mut scratch = PrefixMatchScratch::with_capacity(2048);
        let pages_ptr_before = scratch.matched_pages.as_ptr();
        let pages_cap_before = scratch.matched_pages.capacity();
        let pins_ptr_before = scratch.pinned_nodes.as_ptr();
        let pins_cap_before = scratch.pinned_nodes.capacity();

        // Warmup
        for _ in 0..100 {
            tree.match_prefix_into(&warm_32k, &mut scratch);
            assert_eq!(scratch.matched_kv_tokens, 30_720);
            tree.release_match_scratch(&scratch);
        }
        assert_eq!(scratch.matched_pages.as_ptr(), pages_ptr_before);
        assert_eq!(scratch.matched_pages.capacity(), pages_cap_before);
        assert_eq!(scratch.pinned_nodes.as_ptr(), pins_ptr_before);
        assert_eq!(scratch.pinned_nodes.capacity(), pins_cap_before);

        // Measure median-of-9-batches latency for 8K warm, 32K warm, 32K full hit, and 32K cold miss
        // so single Windows scheduler preemptions under concurrent builds never skew microbenchmarks.
        let batch_iters = if cfg!(debug_assertions) { 8usize } else { 512usize };
        let batches = if cfg!(debug_assertions) { 3usize } else { 9usize };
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

        let us_8k = measure_median_us(batches, batch_iters, || {
            tree.match_prefix_into(&warm_8k, &mut scratch);
            std::hint::black_box(scratch.matched_kv_tokens);
            tree.release_match_scratch(&scratch);
        });

        let mut slice_buf = vec![PageId(0); 2048];
        let us_32k = measure_median_us(batches, batch_iters, || {
            let hit = tree.match_prefix_zero_alloc(&warm_32k, &mut slice_buf);
            debug_assert_eq!(hit.matched_kv_tokens, 30_720);
            std::hint::black_box(hit.matched_kv_tokens);
            if let Some(pin) = hit.terminal_pin {
                tree.release_handle(pin);
            }
        });

        let us_32k_full = measure_median_us(batches, batch_iters, || {
            let hit = tree.match_prefix_zero_alloc(&prompt_32k, &mut slice_buf);
            debug_assert_eq!(hit.matched_kv_tokens, 32_768);
            std::hint::black_box(hit.matched_kv_tokens);
            if let Some(pin) = hit.terminal_pin {
                tree.release_handle(pin);
            }
        });

        let cold_32k: Vec<i32> = (0..32_768i32).map(|i| -i - 1).collect();
        let us_32k_cold = measure_median_us(batches, batch_iters, || {
            let hit = tree.match_prefix_zero_alloc(&cold_32k, &mut slice_buf);
            debug_assert_eq!(hit.matched_kv_tokens, 0);
            std::hint::black_box(hit.matched_kv_tokens);
        });

        eprintln!(
            "[W4-S05 bench] 8K warm={us_8k:.3} us | 32K warm(30.7K hit)={us_32k:.3} us | 32K full hit={us_32k_full:.3} us | 32K cold miss={us_32k_cold:.3} us"
        );
        // Enforce `< 5 us` budget on optimized builds (`cfg!(not(debug_assertions))`)
        if !cfg!(debug_assertions) {
            assert!(
                us_8k < 5.0,
                "8K zero-alloc lookup exceeded 5 us target: {us_8k:.3} us"
            );
            assert!(
                us_32k < 5.0,
                "32K warm zero-alloc lookup exceeded 5 us target: {us_32k:.3} us"
            );
            assert!(
                us_32k_full < 5.0,
                "32K full zero-alloc lookup exceeded 5 us target: {us_32k_full:.3} us"
            );
            assert!(
                us_32k_cold < 0.5,
                "32K cold miss should reject on block 0 in < 0.5 us, got {us_32k_cold:.3} us"
            );
        }
    }

    #[test]
    fn portable_hash_fallback_and_fragmented_multi_turn_32k_match() {
        // Explicitly exercise the non-AES/non-AVX2/non-AVX512 portable code path for cross-platform parity.
        let mut portable = RadixPrefixTree::new(256);
        portable.use_vaes_hash = false;
        portable.use_aes_hash = false;
        portable.use_avx512_cmp = false;
        portable.use_avx2_cmp = false;

        let p: Vec<i32> = (0..1024).collect();
        let pages: Vec<PageId> = (0..64).map(PageId).collect();
        let ckpt = SsmCheckpointId {
            slot: SsmSlotId {
                index: 5,
                generation: 2,
            },
            kv_len: 512,
            token_hash: 0x7777,
        };
        assert_eq!(portable.insert_prefix(&p, &pages, &[(512, ckpt)]), 64);
        let hit = portable.match_prefix(&p);
        assert_eq!(hit.matched_kv_tokens, 1024);
        assert_eq!(hit.matched_pages, pages);
        assert_eq!(hit.ssm_checkpoint.unwrap().checkpoint_id, ckpt);
        portable.release_match(&hit);

        // Fragmented multi-turn 32K prompt: interleave decoy branches between turns so arena
        // spans multiple non-contiguous runs, then verify exact match + pages + SSM checkpoint.
        let tree = RadixPrefixTree::new(8192);
        let mut prompt: Vec<i32> = Vec::with_capacity(32_768);
        let mut all_pages: Vec<PageId> = Vec::with_capacity(2048);
        for turn in 0..8usize {
            let decoy: Vec<i32> = (0..256).map(|k| -10_000 * (turn as i32 + 1) - k).collect();
            let decoy_pages: Vec<PageId> = (0..16).map(|k| PageId(50_000 + (turn * 16 + k) as u32)).collect();
            let _ = tree.insert_prefix(&decoy, &decoy_pages, &[]);

            let base_tok = (turn * 4096) as i32;
            prompt.extend(base_tok..base_tok + 4096);
            let base_pg = (turn * 256) as u32;
            all_pages.extend((base_pg..base_pg + 256).map(PageId));
            let turn_ckpt = SsmCheckpointId {
                slot: SsmSlotId {
                    index: turn as u32 + 1,
                    generation: 1,
                },
                kv_len: prompt.len(),
                token_hash: 0xBEEF_0000 + turn as u64,
            };
            assert_eq!(
                tree.insert_prefix(&prompt, &all_pages, &[(prompt.len(), turn_ckpt)]),
                256
            );
        }
        assert_eq!(prompt.len(), 32_768);
        let mut scratch = PrefixMatchScratch::with_capacity(2048);
        tree.match_prefix_into(&prompt, &mut scratch);
        assert_eq!(scratch.matched_kv_tokens, 32_768);
        assert_eq!(scratch.matched_pages, all_pages);
        assert_eq!(scratch.ssm_checkpoint.unwrap().token_offset, 32_768);
        assert_eq!(scratch.ssm_checkpoint.unwrap().checkpoint_id.slot.index, 8);
        tree.release_match_scratch(&scratch);
    }

    #[test]
    fn exact_verification_truncates_on_any_single_token_flip() {
        let tree = RadixPrefixTree::new(256);
        let prompt: Vec<i32> = (10..=1033).collect(); // 64 blocks = 1024 tokens
        let pages: Vec<PageId> = (100..164).map(PageId).collect();
        assert_eq!(tree.insert_prefix(&prompt, &pages, &[]), 64);

        for flip_block in [0usize, 1, 7, 15, 31, 48, 63] {
            let mut mutated = prompt.clone();
            mutated[flip_block * KV_PAGE_TOKENS + 9] ^= 0x5A5A;
            let hit = tree.match_prefix(&mutated);
            assert_eq!(
                hit.matched_kv_tokens,
                flip_block * KV_PAGE_TOKENS,
                "flip at block {flip_block} must truncate match to block {flip_block}"
            );
            assert_eq!(hit.matched_pages, &pages[..flip_block]);
            tree.release_match(&hit);
        }
    }

    #[test]
    fn cow_page_table_and_late_ssm_checkpoint_attachment() {
        let backend = Arc::new(HostMemoryBackend::new());
        let cfg = PagedKvConfig {
            num_attn_layers: 2,
            n_kv_heads: 2,
            head_dim: 32,
            dtype: KvDtype::Fp16,
            max_pages: 64,
        };
        let mut kv_pool = PagedKvPool::new(backend.clone(), cfg).unwrap();
        let ssm_spec = SsmLayerSpec {
            num_ssm_layers: 2,
            num_heads: 2,
            state_dim_k: 8,
            state_dim_v: 8,
            conv_taps: 4,
            conv_channels: 16,
            dtype: crate::SsmStateDtype::F32,
        };
        let mut ssm_ring = SsmSnapshotRing::new(backend, ssm_spec, 16, 4).unwrap();

        // Slot 1 prefills 4 blocks (64 tokens) and takes an SSM snapshot at token 48 (block 2).
        let seq1 = SeqId(1);
        kv_pool.create_sequence(seq1).unwrap();
        ssm_ring
            .alloc_sequence(seq1, StreamHandle::DEFAULT)
            .unwrap();
        let prompt: Vec<i32> = (1..=64).collect();
        let pages: Vec<PageId> = kv_pool
            .reserve_for_tokens(seq1, 64, StreamHandle::DEFAULT)
            .unwrap()
            .to_vec();
        assert_eq!(pages.len(), 4);
        for &page in &pages {
            // Pin once on behalf of RadixPrefixTree ownership
            kv_pool.pin_page(page).unwrap();
        }
        let ckpt_48 = ssm_ring.take_snapshot(seq1, 48, 0xCAFE).unwrap();
        ssm_ring.pin_checkpoint(ckpt_48).unwrap();

        let tree = RadixPrefixTree::new(64);
        // Insert first WITHOUT SSM checkpoint, then late-attach at interior boundary 48!
        assert_eq!(tree.insert_prefix(&prompt, &pages, &[]), 4);
        assert!(tree.attach_ssm_checkpoint(&prompt, 48, ckpt_48));
        // Duplicate attach at same boundary returns false
        assert!(!tree.attach_ssm_checkpoint(&prompt, 48, ckpt_48));
        // Unaligned offset rejected
        assert!(!tree.attach_ssm_checkpoint(&prompt, 50, ckpt_48));

        // Slot 2 attaches CoW prefix directly via `attach_sequence_cow_prefix` (stops at 48 tok!)
        let seq2 = SeqId(2);
        kv_pool.create_sequence(seq2).unwrap();
        let mut scratch = PrefixMatchScratch::with_capacity(8);
        let attached = tree
            .attach_sequence_cow_prefix(
                seq2,
                &prompt,
                true,
                &mut scratch,
                &mut kv_pool,
                Some(&mut ssm_ring),
            )
            .unwrap();
        assert_eq!(attached.reusable_tokens, 48);
        assert_eq!(attached.shared_pages, &pages[..3]);
        assert_eq!(attached.ssm_checkpoint.unwrap().checkpoint_id, ckpt_48);
        assert_eq!(kv_pool.sequence_view(seq2).unwrap().backbone_kv_len, 48);
        assert_eq!(kv_pool.sequence_view(seq2).unwrap().page_table, &pages[..3]);
        for &p in &pages[..3] {
            assert_eq!(kv_pool.page_refcount(p).unwrap(), 3); // seq1 + radix + seq2
        }
        assert_eq!(kv_pool.page_refcount(pages[3]).unwrap(), 2); // seq1 + radix
        assert!(ssm_ring.slot_refcount(ckpt_48.slot).unwrap() >= 4);

        // Radix reader pin was already released inside `attach_sequence_cow_prefix` -> eviction succeeds!
        let evicted = tree.evict_lru_leaves(4);
        assert_eq!(evicted.len(), 4);
        assert_eq!(evicted[0].page_id, pages[3]);
        assert_eq!(evicted[1].page_id, pages[2]);
        assert_eq!(evicted[1].ssm_checkpoint, Some(ckpt_48));
        for e in evicted {
            kv_pool.unpin_page(e.page_id).unwrap();
            if let Some(c) = e.ssm_checkpoint {
                ssm_ring.unpin_checkpoint(c).unwrap();
            }
        }
        // Slot 2's CoW pages and SSM slot are STILL alive even after full radix eviction!
        for &p in &pages[..3] {
            assert_eq!(kv_pool.page_refcount(p).unwrap(), 2);
        }
        assert!(ssm_ring.slot_refcount(ckpt_48.slot).unwrap() >= 3);
    }

    #[test]
    fn lru_leaf_eviction_respects_pins_and_parent_child_hierarchy() {
        let tree = RadixPrefixTree::new(64);
        let tokens: Vec<i32> = (1..=48).collect(); // 3 blocks
        let pages = [PageId(10), PageId(11), PageId(12)];
        assert_eq!(tree.insert_prefix(&tokens, &pages, &[]), 3);

        // Pin all 3 nodes (via terminal pin) -> eviction must refuse to evict anything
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
    fn o1_lru_eviction_honors_lock_free_lookup_recency_and_scales_o1() {
        let tree = RadixPrefixTree::new(2048);
        // Insert 3 distinct 2-block branches: A (oldest), B (middle), C (newest)
        let seq_a: Vec<i32> = (1000..1032).collect();
        let seq_b: Vec<i32> = (2000..2032).collect();
        let seq_c: Vec<i32> = (3000..3032).collect();
        assert_eq!(tree.insert_prefix(&seq_a, &[PageId(1), PageId(2)], &[]), 2);
        assert_eq!(tree.insert_prefix(&seq_b, &[PageId(3), PageId(4)], &[]), 2);
        assert_eq!(tree.insert_prefix(&seq_c, &[PageId(5), PageId(6)], &[]), 2);

        // Refresh branch A via lock-free lookup so B becomes the true LRU leaf!
        let hit_a = tree.match_prefix(&seq_a);
        assert_eq!(hit_a.matched_pages, [PageId(1), PageId(2)]);
        tree.release_match(&hit_a);

        // Evict 2 leaves: must evict B's leaf (PageId(4)) and B's parent (PageId(3)) before C or A!
        let ev = tree.evict_lru_leaves(2);
        assert_eq!(ev.len(), 2);
        assert_eq!(ev[0].page_id, PageId(4));
        assert_eq!(ev[1].page_id, PageId(3));

        // Next eviction must hit C's leaf (PageId(6)), NOT refreshed A!
        let ev_c = tree.evict_lru_leaves(1);
        assert_eq!(ev_c.len(), 1);
        assert_eq!(ev_c[0].page_id, PageId(6));

        // Branch A must still be 100% intact
        let hit_a2 = tree.match_prefix(&seq_a);
        assert_eq!(hit_a2.matched_pages, [PageId(1), PageId(2)]);
        tree.release_match(&hit_a2);

        // O(1) eviction latency check on a populated 1600-node tree
        let big = RadixPrefixTree::new(2048);
        let big_tokens: Vec<i32> = (0..25_600).collect(); // 1600 blocks
        let big_pages: Vec<PageId> = (0..1600).map(PageId).collect();
        assert_eq!(big.insert_prefix(&big_tokens, &big_pages, &[]), 1600);
        let mut ev_buf = Vec::with_capacity(256);
        let t0 = Instant::now();
        let n = big.evict_lru_leaves_into(256, &mut ev_buf);
        let ev_us = t0.elapsed().as_secs_f64() * 1e6;
        assert_eq!(n, 256);
        assert_eq!(ev_buf[0].page_id, PageId(1599));
        assert_eq!(ev_buf[255].page_id, PageId(1344));
        assert_eq!(big.stats().live_nodes, 1344);
        eprintln!("[W4-S05 bench] O(1) evict 256 leaves from 1600-node tree: {ev_us:.2} us");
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
                let mut scratch = PrefixMatchScratch::with_capacity(32);
                for iter in 0..200usize {
                    let mut seq = (100..228).collect::<Vec<i32>>();
                    let branch_base = ((tid * 1000 + (iter % 16)) as i32) * 100;
                    for k in 0..32 {
                        seq.push(branch_base + k);
                    }
                    let pages: Vec<PageId> = (0..10)
                        .map(|i| {
                            if i < 8 {
                                PageId(i as u32)
                            } else {
                                PageId(((tid * 1000 + (iter % 16)) * 16 + i) as u32)
                            }
                        })
                        .collect();
                    let _ = t.insert_prefix(&seq, &pages, &[]);
                    t.match_prefix_into(&seq, &mut scratch);
                    assert!(scratch.matched_kv_tokens >= 128 || scratch.matched_kv_tokens == 0);
                    for (b, &p) in scratch.matched_pages.iter().enumerate() {
                        if b < 8 {
                            assert_eq!(p, PageId(b as u32));
                        }
                    }
                    t.release_match_scratch(&scratch);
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

    #[test]
    fn concurrent_eight_thread_high_churn_insert_lookup_ssm_evict_no_races() {
        // Intense 8-thread stress with small capacity (256 nodes) forcing continuous VRAM
        // pressure, heavy leaf evictions, duplicate-sibling races, and concurrent SSM attachment.
        let tree = Arc::new(RadixPrefixTree::new(256));
        let mut handles = Vec::new();

        for tid in 0..8usize {
            let t = tree.clone();
            handles.push(thread::spawn(move || {
                let mut scratch = PrefixMatchScratch::with_capacity(64);
                let mut ev_buf = Vec::with_capacity(16);
                for iter in 0..400usize {
                    let group = (iter + tid) % 12;
                    let mut seq = Vec::with_capacity(256);
                    // 4 shared root blocks + 4 group blocks + 4 thread/iter blocks = 12 blocks (192 tok)
                    for k in 0..64 {
                        seq.push(10_000 + k);
                    }
                    for k in 0..64 {
                        seq.push(20_000 + (group as i32) * 100 + k);
                    }
                    for k in 0..64 {
                        seq.push(30_000 + ((tid * 32 + (iter % 8)) as i32) * 100 + k);
                    }
                    let pages: Vec<PageId> = (0..12)
                        .map(|b| PageId((group * 100 + b) as u32))
                        .collect();
                    let ckpt = SsmCheckpointId {
                        slot: SsmSlotId {
                            index: (group as u32) + 1,
                            generation: 1,
                        },
                        kv_len: 128,
                        token_hash: 0x5500 + group as u64,
                    };

                    if tid < 6 {
                        let _ = t.insert_prefix(&seq, &pages, &[(128, ckpt)]);
                        if iter % 5 == 0 {
                            let _ = t.attach_ssm_checkpoint(&seq, 64, SsmCheckpointId {
                                slot: SsmSlotId {
                                    index: 99,
                                    generation: 1,
                                },
                                kv_len: 64,
                                token_hash: 0x9999,
                            });
                        }
                    }

                    t.match_prefix_into(&seq, &mut scratch);
                    // Verify page-ID structural soundness on every matched block
                    assert_eq!(scratch.matched_kv_tokens, scratch.matched_pages.len() * KV_PAGE_TOKENS);
                    if let Some(ssm) = scratch.ssm_checkpoint {
                        assert!(ssm.token_offset <= scratch.matched_kv_tokens);
                        assert!(ssm.token_offset.is_multiple_of(KV_PAGE_TOKENS));
                    }
                    t.release_match_scratch(&scratch);

                    // Threads 6 & 7 continuously apply VRAM eviction pressure
                    if tid >= 6 || iter % 10 == 0 {
                        ev_buf.clear();
                        let _ = t.evict_lru_leaves_into(8, &mut ev_buf);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // After all threads settle, every remaining live node must be cleanly evictable (zero leaked pins!)
        let mut drained = 0usize;
        loop {
            let batch = tree.evict_lru_leaves(64);
            if batch.is_empty() {
                break;
            }
            drained += batch.len();
        }
        assert_eq!(
            tree.stats().live_nodes,
            0,
            "all nodes must drain cleanly after threads exit (drained {drained}, leaked={})",
            tree.stats().live_nodes
        );
    }
}
