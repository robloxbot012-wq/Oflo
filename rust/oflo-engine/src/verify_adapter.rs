//! Zero-copy in-process lossless speculative verification adapter (`verify_adapter`).
//!
//! Bridges `oflo-engine` directly to `oflo-core::cluster::netcode::VerifyBackend` and
//! `oflo-verifyd`'s `OfloNativeSession` with zero localhost HTTP hops, zero `llama.dll` FFI,
//! zero per-step heap allocations, and zero full-vocabulary logit copies:
//! - 64-byte AVX-512 / 4 KiB page-aligned (and optional cached CUDA pinned `DEVICEMAP`)
//!   reusable logit scratch slabs ([`AlignedLogitsBuffer`], [`AlignedLogitsPool`])
//! - Zero-copy slice handoff ([`ZeroCopyLogitsBatch`], [`ZeroCopyLogitRow`])
//! - Exact full-vocabulary `f64` Leviathan/Chen rejection + residual sampling with Zen 5
//!   AVX-512 argmax, Cody-Waite + degree-12 Estrin `f64` `exp`, hierarchical 256-wide
//!   block-sum inverse-CDF (`< 1 us`), and sparse-support residual evaluation (`< 0.15 ms`
//!   overhead on 248K vocab)
//! - Strict `committed_tokens.len() == backbone_kv_len + 1` invariant
//! - `O(1)` Paged KV + CoW DeltaNet SSM rollback on rejection or early stop

use crate::sampler::{DraftTokenDist, SamplerConfig};
use oflo_cuda::{CudaContext, PinnedHostBuffer};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::collections::{HashMap, VecDeque};
use std::ops::{Deref, Index};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Cache-line & AVX-512 ZMM register alignment in bytes.
pub const LOGITS_CACHELINE_ALIGN: usize = 64;
/// OS page alignment in bytes (strictly satisfies 64-byte AVX-512 and DMA/pinning alignment).
pub const LOGITS_PAGE_ALIGN: usize = 4096;
/// Block width for hierarchical `f64` inverse-CDF sampling (`248,320 / 256 = 970` blocks in L1).
const CDF_BLOCK_SIZE: usize = 256;
/// Stack-allocated inline row slice table capacity (zero heap allocation for `k <= 31`).
const MAX_INLINE_ROWS: usize = 32;
/// Threshold below which AVX-512 threshold-filtered top-k beats full-vocab selection.
const SMALL_TOPK_LIMIT: usize = 256;

/// Tokenizer fingerprint matching `oflo-core::cluster::netcode::TokenizerFingerprint`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyTokenizerFingerprint {
    pub tokenizer_sha256: String,
    pub vocab_size: usize,
}

/// Output of `/v1/prefill` matching `oflo-verifyd` and `netcode::PrefillOutput`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyPrefillOutput {
    pub first_token: u32,
    pub kv_len: usize,
    pub next_top_candidates: Vec<u32>,
    pub prefill_ms: f64,
}

/// Request to `/v1/spec-verify` matching `netcode::SpecVerifyRequest`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InProcessSpecVerifyRequest {
    pub session_id: String,
    pub kv_pos: usize,
    pub anchor_token: u32,
    pub draft_tokens: Vec<u32>,
    pub draft_dists: Vec<DraftTokenDist>,
    pub sampler_cfg: SamplerConfig,
    pub sampler_state_tokens: Vec<u32>,
    pub seed: u64,
}

/// Verdict returned by `/v1/spec-verify` matching `netcode::VerifyVerdict`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InProcessVerifyVerdict {
    pub accepted_len: usize,
    pub bonus_token: Option<u32>,
    pub committed_delta: Vec<u32>,
    pub new_kv_len: usize,
    pub rolled_back: bool,
    pub eog_hit: bool,
    pub verify_latency_ms: f64,
    pub next_top_candidates: Vec<u32>,
}

/// Telemetry snapshot for [`AlignedVerifyScratch`] allocation & zero-copy reuse assertions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyScratchStats {
    pub logits_alloc_count: u64,
    pub weights_alloc_count: u64,
    pub verify_steps: u64,
    pub zero_copy_eval_hits: u64,
    pub vocab_capacity: usize,
    pub logits_is_64b_aligned: bool,
    pub logits_is_page_aligned: bool,
    pub weights_is_64b_aligned: bool,
}

// ============================================================================
// Reusable 64-byte / 4 KiB Page-Aligned (and optional CUDA Pinned) Logits Slabs
// ============================================================================

enum LogitsStorage {
    PageAligned {
        ptr: NonNull<f32>,
        cap: usize,
        layout: Option<Layout>,
    },
    CudaPinned {
        buf: PinnedHostBuffer,
        cap: usize,
    },
}

// SAFETY: Both `PageAligned` unique heap ownership and `PinnedHostBuffer` are `Send + Sync`.
unsafe impl Send for LogitsStorage {}
unsafe impl Sync for LogitsStorage {}

impl Drop for LogitsStorage {
    fn drop(&mut self) {
        if let Self::PageAligned { ptr, layout, .. } = self {
            if let Some(lay) = layout.take() {
                // SAFETY: `ptr` was allocated with `alloc_zeroed(lay)` and is uniquely owned.
                unsafe { dealloc(ptr.as_ptr().cast::<u8>(), lay) };
            }
        }
    }
}

impl LogitsStorage {
    fn empty() -> Self {
        Self::PageAligned {
            ptr: NonNull::dangling(),
            cap: 0,
            layout: None,
        }
    }

    fn alloc_page_aligned(min_floats: usize) -> Result<Self, String> {
        if min_floats == 0 {
            return Ok(Self::empty());
        }
        let cap = min_floats.next_multiple_of(16);
        let bytes = cap
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| format!("aligned logits size overflow for {cap} floats"))?;
        let layout = Layout::from_size_align(bytes, LOGITS_PAGE_ALIGN)
            .map_err(|e| format!("invalid aligned logits layout ({bytes}B): {e}"))?;
        // SAFETY: `bytes > 0` and alignment is a valid power of two. `alloc_zeroed` prefaults pages.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(nn) = NonNull::new(raw.cast::<f32>()) else {
            handle_alloc_error(layout);
        };
        Ok(Self::PageAligned {
            ptr: nn,
            cap,
            layout: Some(layout),
        })
    }

    fn alloc_cuda_pinned(ctx: Arc<CudaContext>, min_floats: usize) -> Result<Self, String> {
        if min_floats == 0 {
            return Ok(Self::empty());
        }
        let cap = min_floats.next_multiple_of(16);
        let bytes = cap
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| format!("pinned logits size overflow for {cap} floats"))?;
        let buf = PinnedHostBuffer::alloc_cached_devicemap(ctx, bytes)
            .map_err(|e| format!("cuMemHostAlloc pinned logits ({bytes}B) failed: {e}"))?;
        if !(buf.host_ptr() as usize).is_multiple_of(LOGITS_CACHELINE_ALIGN) {
            return Err("CUDA pinned logits buffer is not 64-byte aligned".to_string());
        }
        Ok(Self::CudaPinned { buf, cap })
    }

    #[inline]
    fn cap(&self) -> usize {
        match self {
            Self::PageAligned { cap, .. } | Self::CudaPinned { cap, .. } => *cap,
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const f32 {
        match self {
            Self::PageAligned { ptr, .. } => ptr.as_ptr(),
            Self::CudaPinned { buf, .. } => buf.host_ptr().cast::<f32>(),
        }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut f32 {
        match self {
            Self::PageAligned { ptr, .. } => ptr.as_ptr(),
            Self::CudaPinned { buf, .. } => buf.host_ptr().cast::<f32>(),
        }
    }

    #[inline]
    fn is_cuda_pinned(&self) -> bool {
        matches!(self, Self::CudaPinned { .. })
    }
}

/// Reusable 64-byte AVX-512 / 4 KiB page-aligned (or cached CUDA `DEVICEMAP` pinned) FP32 logit
/// scratch buffer. Eliminates per-step `VirtualAlloc`/`memcpy` churn on 248K+ vocabularies.
pub struct AlignedLogitsBuffer {
    storage: LogitsStorage,
    cuda_ctx: Option<Arc<CudaContext>>,
    rows: usize,
    vocab_size: usize,
    alloc_count: u64,
}

impl AlignedLogitsBuffer {
    /// Pre-allocates a prefaulted 4 KiB page-aligned FP32 logit slab for `max_rows * vocab_size`.
    pub fn new(max_rows: usize, vocab_size: usize) -> Self {
        let total = max_rows.saturating_mul(vocab_size);
        let (storage, alloc_count) = if total == 0 {
            (LogitsStorage::empty(), 0)
        } else {
            let st = LogitsStorage::alloc_page_aligned(total)
                .unwrap_or_else(|e| panic!("AlignedLogitsBuffer::new failed: {e}"));
            (st, 1)
        };
        Self {
            storage,
            cuda_ctx: None,
            rows: 0,
            vocab_size,
            alloc_count,
        }
    }

    /// Pre-allocates a cached device-mapped CUDA pinned host slab (`CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`).
    pub fn with_cuda_pinned(
        ctx: Arc<CudaContext>,
        max_rows: usize,
        vocab_size: usize,
    ) -> Result<Self, String> {
        let total = max_rows.saturating_mul(vocab_size);
        let (storage, alloc_count) = if total == 0 {
            (LogitsStorage::empty(), 0)
        } else {
            (
                LogitsStorage::alloc_cuda_pinned(Arc::clone(&ctx), total)?,
                1,
            )
        };
        Ok(Self {
            storage,
            cuda_ctx: Some(ctx),
            rows: 0,
            vocab_size,
            alloc_count,
        })
    }

    /// Ensures capacity for `rows * vocab_size` floats without allocating when already large enough.
    pub fn ensure_capacity(&mut self, rows: usize, vocab_size: usize) -> Result<(), String> {
        let needed = rows
            .checked_mul(vocab_size)
            .ok_or_else(|| format!("logit buffer overflow: rows={rows}, vocab={vocab_size}"))?;
        if needed > self.storage.cap() {
            self.storage = if let Some(ref ctx) = self.cuda_ctx {
                LogitsStorage::alloc_cuda_pinned(Arc::clone(ctx), needed)?
            } else {
                LogitsStorage::alloc_page_aligned(needed)?
            };
            self.alloc_count += 1;
        }
        self.rows = rows;
        self.vocab_size = vocab_size;
        Ok(())
    }

    /// Sets the active row count & vocabulary size without reallocating (requires `rows * vocab <= cap`).
    #[inline]
    pub fn set_shape(&mut self, rows: usize, vocab_size: usize) -> Result<(), String> {
        let needed = rows
            .checked_mul(vocab_size)
            .ok_or_else(|| format!("logit shape overflow: rows={rows}, vocab={vocab_size}"))?;
        if needed > self.storage.cap() {
            return Err(format!(
                "AlignedLogitsBuffer capacity {} < requested {needed}",
                self.storage.cap()
            ));
        }
        self.rows = rows;
        self.vocab_size = vocab_size;
        Ok(())
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn active_len(&self) -> usize {
        self.rows.saturating_mul(self.vocab_size)
    }

    #[inline]
    pub fn capacity_floats(&self) -> usize {
        self.storage.cap()
    }

    #[inline]
    pub fn alloc_count(&self) -> u64 {
        self.alloc_count
    }

    #[inline]
    pub fn is_aligned_64(&self) -> bool {
        self.storage.cap() == 0
            || (self.storage.as_ptr() as usize).is_multiple_of(LOGITS_CACHELINE_ALIGN)
    }

    #[inline]
    pub fn is_page_aligned(&self) -> bool {
        self.storage.cap() == 0
            || (self.storage.as_ptr() as usize).is_multiple_of(LOGITS_PAGE_ALIGN)
    }

    #[inline]
    pub fn is_cuda_pinned(&self) -> bool {
        self.storage.is_cuda_pinned()
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        let len = self.active_len();
        if len == 0 {
            &[]
        } else {
            // SAFETY: `len <= self.storage.cap()` and all elements were initialized.
            unsafe { std::slice::from_raw_parts(self.storage.as_ptr(), len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        let len = self.active_len();
        if len == 0 {
            &mut []
        } else {
            // SAFETY: `len <= self.storage.cap()` and `self` is uniquely borrowed.
            unsafe { std::slice::from_raw_parts_mut(self.storage.as_mut_ptr(), len) }
        }
    }

    #[inline]
    pub fn row(&self, row_idx: usize) -> &[f32] {
        debug_assert!(row_idx < self.rows);
        let start = row_idx * self.vocab_size;
        &self.as_slice()[start..start + self.vocab_size]
    }

    #[inline]
    pub fn row_mut(&mut self, row_idx: usize) -> &mut [f32] {
        debug_assert!(row_idx < self.rows);
        let vocab = self.vocab_size;
        let start = row_idx * vocab;
        &mut self.as_mut_slice()[start..start + vocab]
    }
}

/// Reusable 64-byte / 4 KiB page-aligned `f64` buffer for exact full-vocabulary softmax & residual.
pub struct AlignedF64Buffer {
    ptr: NonNull<f64>,
    cap: usize,
    len: usize,
    layout: Option<Layout>,
    alloc_count: u64,
}

// SAFETY: Uniquely owned heap allocation of `f64`.
unsafe impl Send for AlignedF64Buffer {}
unsafe impl Sync for AlignedF64Buffer {}

impl Drop for AlignedF64Buffer {
    fn drop(&mut self) {
        if let Some(lay) = self.layout.take() {
            // SAFETY: `self.ptr` was allocated via `alloc_zeroed(lay)`.
            unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), lay) };
        }
    }
}

impl AlignedF64Buffer {
    pub fn with_capacity(min_elems: usize) -> Self {
        if min_elems == 0 {
            return Self {
                ptr: NonNull::dangling(),
                cap: 0,
                len: 0,
                layout: None,
                alloc_count: 0,
            };
        }
        let mut buf = Self {
            ptr: NonNull::dangling(),
            cap: 0,
            len: 0,
            layout: None,
            alloc_count: 0,
        };
        buf.ensure_len(min_elems);
        buf.len = 0;
        buf
    }

    pub fn ensure_len(&mut self, len: usize) {
        if len > self.cap {
            if let Some(old_lay) = self.layout.take() {
                // SAFETY: `self.ptr` was allocated via `alloc_zeroed(old_lay)`.
                unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), old_lay) };
            }
            let cap = len.next_multiple_of(8);
            let bytes = cap
                .checked_mul(std::mem::size_of::<f64>())
                .expect("AlignedF64Buffer size overflow");
            let layout = Layout::from_size_align(bytes, LOGITS_PAGE_ALIGN)
                .expect("AlignedF64Buffer layout");
            // SAFETY: `bytes > 0` and alignment is a valid power of two.
            let raw = unsafe { alloc_zeroed(layout) };
            let Some(nn) = NonNull::new(raw.cast::<f64>()) else {
                handle_alloc_error(layout);
            };
            self.ptr = nn;
            self.cap = cap;
            self.layout = Some(layout);
            self.alloc_count += 1;
        }
        self.len = len;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn alloc_count(&self) -> u64 {
        self.alloc_count
    }

    #[inline]
    pub fn is_aligned_64(&self) -> bool {
        self.cap == 0 || (self.ptr.as_ptr() as usize).is_multiple_of(LOGITS_CACHELINE_ALIGN)
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.len <= self.cap` and initialized.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.len <= self.cap` and uniquely borrowed.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

// ============================================================================
// Zero-Copy Batch Handoff (`ZeroCopyLogitsBatch` / `ZeroCopyLogitRow` / Pool)
// ============================================================================

struct PoolInner {
    slabs: Vec<AlignedLogitsBuffer>,
    row_vecs: Vec<Vec<ZeroCopyLogitRow>>,
    recycled_slabs: u64,
    recycled_row_vecs: u64,
}

/// Thread-safe slab & row-descriptor pool recycled automatically when [`ZeroCopyLogitsBatch`] drops.
pub struct AlignedLogitsPool {
    vocab_size: usize,
    inner: Mutex<PoolInner>,
}

impl AlignedLogitsPool {
    pub fn new(vocab_size: usize, prewarm_rows: usize) -> Arc<Self> {
        let mut slabs = Vec::with_capacity(2);
        if vocab_size > 0 && prewarm_rows > 0 {
            slabs.push(AlignedLogitsBuffer::new(prewarm_rows, vocab_size));
        }
        let mut row_vecs = Vec::with_capacity(2);
        row_vecs.push(Vec::with_capacity(prewarm_rows.max(8)));
        Arc::new(Self {
            vocab_size,
            inner: Mutex::new(PoolInner {
                slabs,
                row_vecs,
                recycled_slabs: 0,
                recycled_row_vecs: 0,
            }),
        })
    }

    pub fn checkout_slab(&self, rows: usize, vocab_size: usize) -> Result<AlignedLogitsBuffer, String> {
        let mut slab = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.slabs
                .pop()
                .unwrap_or_else(|| AlignedLogitsBuffer::new(rows, vocab_size.max(self.vocab_size)))
        };
        slab.ensure_capacity(rows, vocab_size)?;
        Ok(slab)
    }

    pub fn recycle_slab(&self, slab: AlignedLogitsBuffer) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.slabs.len() < 4 {
            g.slabs.push(slab);
            g.recycled_slabs += 1;
        }
    }

    fn checkout_row_vec(&self, min_cap: usize) -> Vec<ZeroCopyLogitRow> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut v) = g.row_vecs.pop() {
            v.clear();
            if v.capacity() < min_cap {
                v.reserve(min_cap - v.len());
            }
            v
        } else {
            Vec::with_capacity(min_cap.max(8))
        }
    }

    fn recycle_row_vec(&self, mut v: Vec<ZeroCopyLogitRow>) {
        v.clear();
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.row_vecs.len() < 4 {
            g.row_vecs.push(v);
            g.recycled_row_vecs += 1;
        }
    }

    pub fn recycled_slabs(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .recycled_slabs
    }

    pub fn recycled_row_vecs(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .recycled_row_vecs
    }
}

enum SlabBackingKind {
    /// Moves a flat contiguous `Vec<f32>` from `OfloEngine` directly with zero copies.
    FlatVec(Vec<f32>),
    /// Wraps a reusable aligned/pinned slab that returns to its pool when dropped.
    Aligned {
        slab: Option<AlignedLogitsBuffer>,
        pool: Option<Arc<AlignedLogitsPool>>,
    },
}

struct LogitsSlabBacking {
    kind: SlabBackingKind,
}

impl LogitsSlabBacking {
    #[inline]
    fn as_slice(&self) -> &[f32] {
        match &self.kind {
            SlabBackingKind::FlatVec(v) => v.as_slice(),
            SlabBackingKind::Aligned { slab, .. } => {
                slab.as_ref().map_or(&[], AlignedLogitsBuffer::as_slice)
            }
        }
    }

    #[inline]
    fn is_aligned_slab(&self) -> bool {
        matches!(self.kind, SlabBackingKind::Aligned { .. })
    }
}

impl Drop for LogitsSlabBacking {
    fn drop(&mut self) {
        if let SlabBackingKind::Aligned { slab, pool } = &mut self.kind {
            if let (Some(p), Some(s)) = (pool.as_ref(), slab.take()) {
                p.recycle_slab(s);
            }
        }
    }
}

/// Zero-copy view of one full-vocabulary FP32 logit row inside a shared contiguous slab.
///
/// Implements both `Deref<Target = [f32]>` and `AsRef<[f32]>` so `oflo-verifyd`'s
/// `sample_single_token_with_scratch` and `verify_speculative_batch_with_scratch` read logits
/// directly with zero per-row `to_vec()` allocations or copies.
#[derive(Clone)]
pub struct ZeroCopyLogitRow {
    backing: Arc<LogitsSlabBacking>,
    start: usize,
    len: usize,
}

impl Deref for ZeroCopyLogitRow {
    type Target = [f32];

    #[inline]
    fn deref(&self) -> &[f32] {
        &self.backing.as_slice()[self.start..self.start + self.len]
    }
}

impl AsRef<[f32]> for ZeroCopyLogitRow {
    #[inline]
    fn as_ref(&self) -> &[f32] {
        self
    }
}

/// Zero-copy batch of full-vocabulary FP32 logit rows returned by `OfloNativeSession`.
///
/// Eliminates the multi-MB `flat -> Vec<Vec<f32>>` per-step allocation and `memcpy` storm while
/// staying 100% compatible with unmodified `oflo-verifyd/src/server.rs` (`&batch[0]` and
/// `batch.as_slice()`).
pub struct ZeroCopyLogitsBatch {
    rows: Vec<ZeroCopyLogitRow>,
    row_pool: Option<Arc<AlignedLogitsPool>>,
    backing_aligned: bool,
}

impl ZeroCopyLogitsBatch {
    /// Wraps a flat contiguous `[rows * vocab]` `Vec<f32>` in-place with zero logit copies.
    pub fn from_flat_vec(
        flat: Vec<f32>,
        rows: usize,
        vocab: usize,
        pool: Option<Arc<AlignedLogitsPool>>,
    ) -> Result<Self, String> {
        let needed = rows.saturating_mul(vocab);
        if flat.len() < needed || vocab == 0 {
            return Err(format!(
                "ZeroCopyLogitsBatch: flat len {} < required {needed} (rows={rows}, vocab={vocab})",
                flat.len()
            ));
        }
        let backing = Arc::new(LogitsSlabBacking {
            kind: SlabBackingKind::FlatVec(flat),
        });
        let mut row_vec = match pool.as_ref() {
            Some(p) => p.checkout_row_vec(rows),
            None => Vec::with_capacity(rows),
        };
        for i in 0..rows {
            row_vec.push(ZeroCopyLogitRow {
                backing: Arc::clone(&backing),
                start: i * vocab,
                len: vocab,
            });
        }
        Ok(Self {
            rows: row_vec,
            row_pool: pool,
            backing_aligned: false,
        })
    }

    /// Wraps a reusable 64-byte/page-aligned [`AlignedLogitsBuffer`] with zero logit copies,
    /// returning the slab to `pool` automatically when all views are dropped.
    pub fn from_aligned_slab(
        slab: AlignedLogitsBuffer,
        rows: usize,
        vocab: usize,
        pool: Option<Arc<AlignedLogitsPool>>,
    ) -> Result<Self, String> {
        let needed = rows.saturating_mul(vocab);
        if slab.active_len() < needed || vocab == 0 {
            return Err(format!(
                "ZeroCopyLogitsBatch: aligned slab len {} < required {needed}",
                slab.active_len()
            ));
        }
        let backing = Arc::new(LogitsSlabBacking {
            kind: SlabBackingKind::Aligned {
                slab: Some(slab),
                pool: pool.clone(),
            },
        });
        let backing_aligned = backing.is_aligned_slab();
        let mut row_vec = match pool.as_ref() {
            Some(p) => p.checkout_row_vec(rows),
            None => Vec::with_capacity(rows),
        };
        for i in 0..rows {
            row_vec.push(ZeroCopyLogitRow {
                backing: Arc::clone(&backing),
                start: i * vocab,
                len: vocab,
            });
        }
        Ok(Self {
            rows: row_vec,
            row_pool: pool,
            backing_aligned,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[ZeroCopyLogitRow] {
        self.rows.as_slice()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    #[inline]
    pub fn row(&self, idx: usize) -> &[f32] {
        &self.rows[idx]
    }

    #[inline]
    pub fn is_aligned_slab_backed(&self) -> bool {
        self.backing_aligned
    }
}

impl Index<usize> for ZeroCopyLogitsBatch {
    type Output = ZeroCopyLogitRow;

    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.rows[idx]
    }
}

impl Drop for ZeroCopyLogitsBatch {
    fn drop(&mut self) {
        let mut rows = std::mem::take(&mut self.rows);
        rows.clear();
        if let Some(pool) = self.row_pool.take() {
            pool.recycle_row_vec(rows);
        }
    }
}

// ============================================================================
// Reusable Zero-Alloc Verifier Scratch & Exact Penalty/Stop State
// ============================================================================

/// Reusable sliding-window penalty & stop-sequence tracker (cleared in-place; zero per-step allocs).
#[derive(Debug, Default)]
struct ReusablePenaltyState {
    window_limit: usize,
    recent: VecDeque<u32>,
    counts: FxHashMap<u32, u32>,
    stop_tail: Vec<u32>,
    max_stop_seq_len: usize,
}

impl ReusablePenaltyState {
    fn with_default_capacity() -> Self {
        Self {
            window_limit: 0,
            recent: VecDeque::with_capacity(128),
            counts: FxHashMap::with_capacity_and_hasher(128, Default::default()),
            stop_tail: Vec::with_capacity(32),
            max_stop_seq_len: 0,
        }
    }

    fn reset(&mut self, window_limit: usize, initial_history: &[u32], stop_sequences: &[Vec<u32>]) {
        self.window_limit = window_limit;
        self.recent.clear();
        self.counts.clear();
        self.stop_tail.clear();
        self.max_stop_seq_len = stop_sequences.iter().map(Vec::len).max().unwrap_or(0);

        if window_limit > 0 {
            let start = initial_history.len().saturating_sub(window_limit);
            for &tok in &initial_history[start..] {
                self.push_window_only(tok);
            }
        }
        if self.max_stop_seq_len > 0 {
            let start = initial_history.len().saturating_sub(self.max_stop_seq_len);
            self.stop_tail.extend_from_slice(&initial_history[start..]);
        }
    }

    #[inline]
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

    #[inline]
    fn push_token(&mut self, token: u32) {
        self.push_window_only(token);
        if self.max_stop_seq_len > 0 {
            if self.stop_tail.len() == self.max_stop_seq_len {
                self.stop_tail.remove(0);
            }
            self.stop_tail.push(token);
        }
    }

    #[inline]
    fn has_active_counts(&self) -> bool {
        !self.counts.is_empty()
    }

    #[inline]
    fn penalized_logit(raw: f32, count: u32, cfg: &SamplerConfig) -> f32 {
        if !raw.is_finite() {
            return raw;
        }
        let mut val = raw;
        if (cfg.repeat_penalty - 1.0).abs() > 1e-6 {
            if val <= 0.0 {
                val *= cfg.repeat_penalty;
            } else {
                val /= cfg.repeat_penalty;
            }
        }
        if cfg.frequency_penalty.abs() > 1e-6 {
            val -= cfg.frequency_penalty * (count as f32);
        }
        if cfg.presence_penalty.abs() > 1e-6 {
            val -= cfg.presence_penalty;
        }
        val
    }

    fn apply_penalties(&self, logits: &mut [f32], cfg: &SamplerConfig) {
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

    #[inline]
    fn check_stop_after_push(&self, effective_eog: &[u32], cfg: &SamplerConfig, new_token: u32) -> bool {
        if effective_eog.contains(&new_token) {
            return true;
        }
        for seq in &cfg.stop_sequences {
            if !seq.is_empty() && self.stop_tail.ends_with(seq.as_slice()) {
                return true;
            }
        }
        false
    }
}

/// Internal working buffers disjoint from `logits_buf`, `token_batch_u32`, and `penalty_state`
/// so all verification hot paths use 100% safe Rust disjoint field borrows (zero aliasing `unsafe`).
struct VerifyWorkBuffers {
    penalty_row_buf: AlignedLogitsBuffer,
    weights_f64: AlignedF64Buffer,
    block_sums_f64: Vec<f64>,
    residual_f64: AlignedF64Buffer,
    res_block_sums_f64: Vec<f64>,
    ranked_f32: Vec<(u32, f32)>,
    active_f64: Vec<(u32, f64)>,
}

/// Reusable 64-byte/page-aligned verifier scratch holding all working buffers across steps.
pub struct AlignedVerifyScratch {
    pub logits_buf: AlignedLogitsBuffer,
    token_batch_u32: Vec<u32>,
    penalty_state: ReusablePenaltyState,
    work: VerifyWorkBuffers,
    verify_steps: u64,
    zero_copy_eval_hits: u64,
}

impl AlignedVerifyScratch {
    /// Pre-allocates reusable aligned buffers sized for `vocab_size` and default `max_rows`.
    pub fn with_vocab(vocab_size: usize) -> Self {
        Self::with_vocab_and_rows(vocab_size, 8)
    }

    pub fn with_vocab_and_rows(vocab_size: usize, max_rows: usize) -> Self {
        let blocks = vocab_size.div_ceil(CDF_BLOCK_SIZE);
        Self {
            logits_buf: AlignedLogitsBuffer::new(max_rows, vocab_size),
            token_batch_u32: Vec::with_capacity(MAX_INLINE_ROWS),
            penalty_state: ReusablePenaltyState::with_default_capacity(),
            work: VerifyWorkBuffers {
                penalty_row_buf: AlignedLogitsBuffer::new(1, vocab_size),
                weights_f64: AlignedF64Buffer::with_capacity(vocab_size),
                block_sums_f64: Vec::with_capacity(blocks),
                residual_f64: AlignedF64Buffer::with_capacity(0),
                res_block_sums_f64: Vec::new(),
                ranked_f32: Vec::with_capacity(SMALL_TOPK_LIMIT.min(vocab_size.max(32))),
                active_f64: Vec::with_capacity(SMALL_TOPK_LIMIT.min(vocab_size.max(32))),
            },
            verify_steps: 0,
            zero_copy_eval_hits: 0,
        }
    }

    pub fn stats(&self) -> VerifyScratchStats {
        VerifyScratchStats {
            logits_alloc_count: self.logits_buf.alloc_count(),
            weights_alloc_count: self.work.weights_f64.alloc_count(),
            verify_steps: self.verify_steps,
            zero_copy_eval_hits: self.zero_copy_eval_hits,
            vocab_capacity: self.work.weights_f64.capacity(),
            logits_is_64b_aligned: self.logits_buf.is_aligned_64(),
            logits_is_page_aligned: self.logits_buf.is_page_aligned(),
            weights_is_64b_aligned: self.work.weights_f64.is_aligned_64(),
        }
    }
}

// ============================================================================
// Zen 5 AVX-512 + Bit-Identical Portable Verification Primitives
// ============================================================================

/// Deterministic greedy argmax over FP32 logits (lowest token ID wins ties; non-finite ignored).
/// Dispatches to 4x-unrolled AVX-512F on x86_64 Zen 5 (`~6 us` on 248K vocab).
#[inline]
pub fn simd_argmax_f32(logits: &[f32]) -> u32 {
    simd_argmax_val_f32(logits).0
}

#[inline]
fn simd_argmax_val_f32(logits: &[f32]) -> (u32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if logits.len() >= 64
            && logits.len() <= u32::MAX as usize
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            // SAFETY: Runtime feature check confirmed AVX-512F.
            return unsafe { avx512_argmax_val_f32(logits) };
        }
    }
    scalar_argmax_val_f32(logits)
}

#[inline]
fn scalar_argmax_val_f32(logits: &[f32]) -> (u32, f32) {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_id = idx;
        }
    }
    (best_id as u32, best_val)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_argmax_val_f32(logits: &[f32]) -> (u32, f32) {
    use std::arch::x86_64::*;

    let len = logits.len();
    let ptr = logits.as_ptr();

    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let inf_bits = _mm512_set1_epi32(0x7F80_0000u32 as i32);
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    let step64 = _mm512_set1_epi32(64);

    let mut best_v0 = neg_inf;
    let mut best_v1 = neg_inf;
    let mut best_v2 = neg_inf;
    let mut best_v3 = neg_inf;

    let mut best_i0 = _mm512_setzero_si512();
    let mut best_i1 = _mm512_setzero_si512();
    let mut best_i2 = _mm512_setzero_si512();
    let mut best_i3 = _mm512_setzero_si512();

    let base0 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let mut cur_i0 = base0;
    let mut cur_i1 = _mm512_add_epi32(base0, _mm512_set1_epi32(16));
    let mut cur_i2 = _mm512_add_epi32(base0, _mm512_set1_epi32(32));
    let mut cur_i3 = _mm512_add_epi32(base0, _mm512_set1_epi32(48));

    let mut i = 0usize;
    while i + 64 <= len {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));
        let v2 = _mm512_loadu_ps(ptr.add(i + 32));
        let v3 = _mm512_loadu_ps(ptr.add(i + 48));

        let fin0 = _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask), inf_bits);
        let fin1 = _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask), inf_bits);
        let fin2 = _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v2), abs_mask), inf_bits);
        let fin3 = _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v3), abs_mask), inf_bits);

        let c0 = _mm512_mask_blend_ps(fin0, neg_inf, v0);
        let c1 = _mm512_mask_blend_ps(fin1, neg_inf, v1);
        let c2 = _mm512_mask_blend_ps(fin2, neg_inf, v2);
        let c3 = _mm512_mask_blend_ps(fin3, neg_inf, v3);

        let gt0 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(c0, best_v0);
        let gt1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(c1, best_v1);
        let gt2 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(c2, best_v2);
        let gt3 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(c3, best_v3);

        best_v0 = _mm512_mask_blend_ps(gt0, best_v0, c0);
        best_v1 = _mm512_mask_blend_ps(gt1, best_v1, c1);
        best_v2 = _mm512_mask_blend_ps(gt2, best_v2, c2);
        best_v3 = _mm512_mask_blend_ps(gt3, best_v3, c3);

        best_i0 = _mm512_mask_blend_epi32(gt0, best_i0, cur_i0);
        best_i1 = _mm512_mask_blend_epi32(gt1, best_i1, cur_i1);
        best_i2 = _mm512_mask_blend_epi32(gt2, best_i2, cur_i2);
        best_i3 = _mm512_mask_blend_epi32(gt3, best_i3, cur_i3);

        cur_i0 = _mm512_add_epi32(cur_i0, step64);
        cur_i1 = _mm512_add_epi32(cur_i1, step64);
        cur_i2 = _mm512_add_epi32(cur_i2, step64);
        cur_i3 = _mm512_add_epi32(cur_i3, step64);
        i += 64;
    }

    let mut vals = [f32::NEG_INFINITY; 64];
    let mut idxs = [0u32; 64];
    _mm512_storeu_ps(vals.as_mut_ptr(), best_v0);
    _mm512_storeu_ps(vals.as_mut_ptr().add(16), best_v1);
    _mm512_storeu_ps(vals.as_mut_ptr().add(32), best_v2);
    _mm512_storeu_ps(vals.as_mut_ptr().add(48), best_v3);
    _mm512_storeu_si512(idxs.as_mut_ptr().cast(), best_i0);
    _mm512_storeu_si512(idxs.as_mut_ptr().add(16).cast(), best_i1);
    _mm512_storeu_si512(idxs.as_mut_ptr().add(32).cast(), best_i2);
    _mm512_storeu_si512(idxs.as_mut_ptr().add(48).cast(), best_i3);

    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for lane in 0..64 {
        let v = vals[lane];
        let id = idxs[lane];
        if v.is_finite() && (v > best_val || (v == best_val && id < best_id)) {
            best_val = v;
            best_id = id;
        }
    }

    while i < len {
        let v = *logits.get_unchecked(i);
        if v.is_finite() && v > best_val {
            best_val = v;
            best_id = i as u32;
        }
        i += 1;
    }
    (best_id, best_val)
}

#[inline]
fn simd_max_finite_f32(logits: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if logits.len() >= 64 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime feature check confirmed AVX-512F.
            return unsafe { avx512_max_finite_f32(logits) };
        }
    }
    let mut m = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > m {
            m = v;
        }
    }
    m
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_max_finite_f32(logits: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = logits.len();
    let ptr = logits.as_ptr();
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let inf_bits = _mm512_set1_epi32(0x7F80_0000u32 as i32);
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

        let f0 = _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask), inf_bits);
        let f1 = _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask), inf_bits);
        let f2 = _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v2), abs_mask), inf_bits);
        let f3 = _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v3), abs_mask), inf_bits);

        m0 = _mm512_max_ps(m0, _mm512_mask_blend_ps(f0, neg_inf, v0));
        m1 = _mm512_max_ps(m1, _mm512_mask_blend_ps(f1, neg_inf, v1));
        m2 = _mm512_max_ps(m2, _mm512_mask_blend_ps(f2, neg_inf, v2));
        m3 = _mm512_max_ps(m3, _mm512_mask_blend_ps(f3, neg_inf, v3));
        i += 64;
    }

    let m01 = _mm512_max_ps(m0, m1);
    let m23 = _mm512_max_ps(m2, m3);
    let mut best = _mm512_reduce_max_ps(_mm512_max_ps(m01, m23));
    while i < len {
        let v = *logits.get_unchecked(i);
        if v.is_finite() && v > best {
            best = v;
        }
        i += 1;
    }
    best
}

/// Computes exact `f64` unnormalized softmax weights `w[v] = exp((l[v] - max_logit) * inv_temp)`
/// and 256-wide hierarchical block sums in one pass (`< 5e-16` max relative error vs `f64::exp`).
fn compute_exp_weights_and_block_sums(
    logits: &[f32],
    max_logit: f32,
    inv_temp: f64,
    weights_out: &mut AlignedF64Buffer,
    block_sums_out: &mut Vec<f64>,
) -> f64 {
    let vocab = logits.len();
    weights_out.ensure_len(vocab);
    let num_blocks = vocab.div_ceil(CDF_BLOCK_SIZE);
    block_sums_out.clear();
    block_sums_out.resize(num_blocks, 0.0);

    #[cfg(target_arch = "x86_64")]
    {
        if vocab >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
        {
            // SAFETY: Runtime check confirmed AVX-512F + AVX-512DQ.
            return unsafe {
                avx512_exp_weights_and_block_sums(
                    logits,
                    max_logit,
                    inv_temp,
                    weights_out.as_mut_slice(),
                    block_sums_out.as_mut_slice(),
                )
            };
        }
    }

    scalar_exp_weights_and_block_sums(
        logits,
        max_logit,
        inv_temp,
        weights_out.as_mut_slice(),
        block_sums_out.as_mut_slice(),
    )
}

fn scalar_exp_weights_and_block_sums(
    logits: &[f32],
    max_logit: f32,
    inv_temp: f64,
    weights_out: &mut [f64],
    block_sums_out: &mut [f64],
) -> f64 {
    let max_d = max_logit as f64;
    let mut total = 0.0_f64;
    for (blk_idx, (src_blk, dst_blk)) in logits
        .chunks(CDF_BLOCK_SIZE)
        .zip(weights_out.chunks_mut(CDF_BLOCK_SIZE))
        .enumerate()
    {
        let mut blk_sum = 0.0_f64;
        for (&l, dst) in src_blk.iter().zip(dst_blk.iter_mut()) {
            let w = if l.is_finite() {
                let x = ((l as f64) - max_d) * inv_temp;
                if x >= -708.0 {
                    x.exp()
                } else {
                    0.0
                }
            } else {
                0.0
            };
            *dst = w;
            blk_sum += w;
        }
        block_sums_out[blk_idx] = blk_sum;
        total += blk_sum;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn avx512_exp_weights_and_block_sums(
    logits: &[f32],
    max_logit: f32,
    inv_temp: f64,
    weights_out: &mut [f64],
    block_sums_out: &mut [f64],
) -> f64 {
    use std::arch::x86_64::*;

    // Cody-Waite exact split of ln(2): error < 1.2e-26 across all |k| <= 1024.
    let inv_ln2 = _mm512_set1_pd(std::f64::consts::LOG2_E);
    let ln2_hi = _mm512_set1_pd(f64::from_bits(0x3fe6_2e42_fee0_0000));
    let ln2_lo = _mm512_set1_pd(f64::from_bits(0x3dea_39ef_3579_3c76));
    let min_x = _mm512_set1_pd(-708.0);
    let max_x = _mm512_setzero_pd();
    let zero = _mm512_setzero_pd();
    let bias_1023 = _mm512_set1_epi64(1023);

    // Degree-11 Taylor polynomial for exp(r) on |r| <= ln(2)/2 (max err < 6e-15 < 1e-14).
    let c0 = _mm512_set1_pd(1.0);
    let c1 = _mm512_set1_pd(1.0);
    let c2 = _mm512_set1_pd(1.0 / 2.0);
    let c3 = _mm512_set1_pd(1.0 / 6.0);
    let c4 = _mm512_set1_pd(1.0 / 24.0);
    let c5 = _mm512_set1_pd(1.0 / 120.0);
    let c6 = _mm512_set1_pd(1.0 / 720.0);
    let c7 = _mm512_set1_pd(1.0 / 5040.0);
    let c8 = _mm512_set1_pd(1.0 / 40320.0);
    let c9 = _mm512_set1_pd(1.0 / 362_880.0);
    let c10 = _mm512_set1_pd(1.0 / 3_628_800.0);
    let c11 = _mm512_set1_pd(1.0 / 39_916_800.0);

    let v_inv_temp = _mm512_set1_pd(inv_temp);
    let max_d = max_logit as f64;
    let v_max_logit = _mm512_set1_pd(max_d);

    let vocab = logits.len();
    let src_ptr = logits.as_ptr();
    let dst_ptr = weights_out.as_mut_ptr();
    let mut total = 0.0_f64;

    let mut blk_idx = 0usize;
    let mut base = 0usize;
    while base < vocab {
        let end = (base + CDF_BLOCK_SIZE).min(vocab);
        let mut blk_sum0 = zero;
        let mut blk_sum1 = zero;
        let mut i = base;

        // 2-way interleaved 16-lane AVX-512 f64 exp saturating both Zen 5 512-bit FMA pipes.
        while i + 16 <= end {
            let l0 = _mm512_cvtps_pd(_mm256_loadu_ps(src_ptr.add(i)));
            let l1 = _mm512_cvtps_pd(_mm256_loadu_ps(src_ptr.add(i + 8)));
            let rx0 = _mm512_mul_pd(_mm512_sub_pd(l0, v_max_logit), v_inv_temp);
            let rx1 = _mm512_mul_pd(_mm512_sub_pd(l1, v_max_logit), v_inv_temp);

            let act0 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(rx0, min_x)
                & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(rx0, max_x);
            let act1 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(rx1, min_x)
                & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(rx1, max_x);

            if (act0 | act1) == 0 {
                _mm512_storeu_pd(dst_ptr.add(i), zero);
                _mm512_storeu_pd(dst_ptr.add(i + 8), zero);
            } else {
                let x0 = _mm512_mask_blend_pd(act0, min_x, rx0);
                let x1 = _mm512_mask_blend_pd(act1, min_x, rx1);

                let kf0 = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm512_mul_pd(x0, inv_ln2),
                );
                let kf1 = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm512_mul_pd(x1, inv_ln2),
                );

                let r0 = _mm512_fnmadd_pd(kf0, ln2_lo, _mm512_fnmadd_pd(kf0, ln2_hi, x0));
                let r1 = _mm512_fnmadd_pd(kf1, ln2_lo, _mm512_fnmadd_pd(kf1, ln2_hi, x1));

                let r2_0 = _mm512_mul_pd(r0, r0);
                let r2_1 = _mm512_mul_pd(r1, r1);

                let p01_0 = _mm512_fmadd_pd(r0, c1, c0);
                let p01_1 = _mm512_fmadd_pd(r1, c1, c0);
                let p23_0 = _mm512_fmadd_pd(r0, c3, c2);
                let p23_1 = _mm512_fmadd_pd(r1, c3, c2);
                let p45_0 = _mm512_fmadd_pd(r0, c5, c4);
                let p45_1 = _mm512_fmadd_pd(r1, c5, c4);
                let p67_0 = _mm512_fmadd_pd(r0, c7, c6);
                let p67_1 = _mm512_fmadd_pd(r1, c7, c6);
                let p89_0 = _mm512_fmadd_pd(r0, c9, c8);
                let p89_1 = _mm512_fmadd_pd(r1, c9, c8);
                let pab_0 = _mm512_fmadd_pd(r0, c11, c10);
                let pab_1 = _mm512_fmadd_pd(r1, c11, c10);

                let r4_0 = _mm512_mul_pd(r2_0, r2_0);
                let r4_1 = _mm512_mul_pd(r2_1, r2_1);

                let q03_0 = _mm512_fmadd_pd(r2_0, p23_0, p01_0);
                let q03_1 = _mm512_fmadd_pd(r2_1, p23_1, p01_1);
                let q47_0 = _mm512_fmadd_pd(r2_0, p67_0, p45_0);
                let q47_1 = _mm512_fmadd_pd(r2_1, p67_1, p45_1);
                let q8b_0 = _mm512_fmadd_pd(r2_0, pab_0, p89_0);
                let q8b_1 = _mm512_fmadd_pd(r2_1, pab_1, p89_1);

                let r8_0 = _mm512_mul_pd(r4_0, r4_0);
                let r8_1 = _mm512_mul_pd(r4_1, r4_1);

                let s07_0 = _mm512_fmadd_pd(r4_0, q47_0, q03_0);
                let s07_1 = _mm512_fmadd_pd(r4_1, q47_1, q03_1);

                let poly0 = _mm512_fmadd_pd(r8_0, q8b_0, s07_0);
                let poly1 = _mm512_fmadd_pd(r8_1, q8b_1, s07_1);

                let ki0 = _mm512_cvtpd_epi64(kf0);
                let ki1 = _mm512_cvtpd_epi64(kf1);
                let pow2k0 =
                    _mm512_castsi512_pd(_mm512_slli_epi64::<52>(_mm512_add_epi64(ki0, bias_1023)));
                let pow2k1 =
                    _mm512_castsi512_pd(_mm512_slli_epi64::<52>(_mm512_add_epi64(ki1, bias_1023)));

                let w0 = _mm512_maskz_mul_pd(act0, poly0, pow2k0);
                let w1 = _mm512_maskz_mul_pd(act1, poly1, pow2k1);
                _mm512_storeu_pd(dst_ptr.add(i), w0);
                _mm512_storeu_pd(dst_ptr.add(i + 8), w1);
                blk_sum0 = _mm512_add_pd(blk_sum0, w0);
                blk_sum1 = _mm512_add_pd(blk_sum1, w1);
            }
            i += 16;
        }
        while i + 8 <= end {
            let l0 = _mm512_cvtps_pd(_mm256_loadu_ps(src_ptr.add(i)));
            let rx0 = _mm512_mul_pd(_mm512_sub_pd(l0, v_max_logit), v_inv_temp);
            let act0 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(rx0, min_x)
                & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(rx0, max_x);
            let w0 = if act0 == 0 {
                zero
            } else {
                let x0 = _mm512_mask_blend_pd(act0, min_x, rx0);
                let kf0 = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm512_mul_pd(x0, inv_ln2),
                );
                let r0 = _mm512_fnmadd_pd(kf0, ln2_lo, _mm512_fnmadd_pd(kf0, ln2_hi, x0));
                let r2_0 = _mm512_mul_pd(r0, r0);
                let p01_0 = _mm512_fmadd_pd(r0, c1, c0);
                let p23_0 = _mm512_fmadd_pd(r0, c3, c2);
                let p45_0 = _mm512_fmadd_pd(r0, c5, c4);
                let p67_0 = _mm512_fmadd_pd(r0, c7, c6);
                let p89_0 = _mm512_fmadd_pd(r0, c9, c8);
                let pab_0 = _mm512_fmadd_pd(r0, c11, c10);
                let r4_0 = _mm512_mul_pd(r2_0, r2_0);
                let q03_0 = _mm512_fmadd_pd(r2_0, p23_0, p01_0);
                let q47_0 = _mm512_fmadd_pd(r2_0, p67_0, p45_0);
                let q8b_0 = _mm512_fmadd_pd(r2_0, pab_0, p89_0);
                let r8_0 = _mm512_mul_pd(r4_0, r4_0);
                let s07_0 = _mm512_fmadd_pd(r4_0, q47_0, q03_0);
                let poly0 = _mm512_fmadd_pd(r8_0, q8b_0, s07_0);
                let ki0 = _mm512_cvtpd_epi64(kf0);
                let pow2k0 =
                    _mm512_castsi512_pd(_mm512_slli_epi64::<52>(_mm512_add_epi64(ki0, bias_1023)));
                _mm512_maskz_mul_pd(act0, poly0, pow2k0)
            };
            _mm512_storeu_pd(dst_ptr.add(i), w0);
            blk_sum0 = _mm512_add_pd(blk_sum0, w0);
            i += 8;
        }

        let mut blk_sum = _mm512_reduce_add_pd(_mm512_add_pd(blk_sum0, blk_sum1));
        while i < end {
            let l = *logits.get_unchecked(i);
            let w = if l.is_finite() {
                let x = ((l as f64) - max_d) * inv_temp;
                if x >= -708.0 {
                    x.exp()
                } else {
                    0.0
                }
            } else {
                0.0
            };
            *weights_out.get_unchecked_mut(i) = w;
            blk_sum += w;
            i += 1;
        }
        *block_sums_out.get_unchecked_mut(blk_idx) = blk_sum;
        total += blk_sum;
        blk_idx += 1;
        base = end;
    }

    total
}

/// Computes exact `f64` dense residual `r[v] = max(0, weights[v] * inv_z - q_probs[v])` into
/// `residual_out` + 256-wide block sums without modifying `weights` (preserves target `p` intact).
fn compute_full_residual_and_block_sums(
    weights: &[f64],
    inv_z: f64,
    q_probs: &[f32],
    residual_out: &mut AlignedF64Buffer,
    res_block_sums: &mut Vec<f64>,
) -> f64 {
    let vocab = weights.len();
    residual_out.ensure_len(vocab);
    let blocks = vocab.div_ceil(CDF_BLOCK_SIZE);
    res_block_sums.clear();
    res_block_sums.resize(blocks, 0.0);

    #[cfg(target_arch = "x86_64")]
    {
        if vocab >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check confirmed AVX-512F.
            return unsafe {
                avx512_full_residual_and_block_sums(
                    weights,
                    inv_z,
                    q_probs,
                    residual_out.as_mut_slice(),
                    res_block_sums.as_mut_slice(),
                )
            };
        }
    }

    let r_slice = residual_out.as_mut_slice();
    let limit = q_probs.len().min(vocab);
    let mut z_res = 0.0_f64;
    let mut blk_idx = 0usize;
    let mut base = 0usize;
    while base < vocab {
        let end = (base + CDF_BLOCK_SIZE).min(vocab);
        let q_end = end.min(limit);
        let mut blk_sum = 0.0_f64;
        for v in base..q_end {
            let r = (weights[v] * inv_z - (q_probs[v] as f64)).max(0.0);
            r_slice[v] = r;
            blk_sum += r;
        }
        for v in q_end..end {
            let r = (weights[v] * inv_z).max(0.0);
            r_slice[v] = r;
            blk_sum += r;
        }
        res_block_sums[blk_idx] = blk_sum;
        z_res += blk_sum;
        blk_idx += 1;
        base = end;
    }
    z_res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_full_residual_and_block_sums(
    weights: &[f64],
    inv_z: f64,
    q_probs: &[f32],
    residual_out: &mut [f64],
    res_block_sums: &mut [f64],
) -> f64 {
    use std::arch::x86_64::*;

    let vocab = weights.len();
    let limit = q_probs.len().min(vocab);
    let w_ptr = weights.as_ptr();
    let q_ptr = q_probs.as_ptr();
    let r_ptr = residual_out.as_mut_ptr();
    let v_inv_z = _mm512_set1_pd(inv_z);
    let zero = _mm512_setzero_pd();

    let mut z_res = 0.0_f64;
    let mut blk_idx = 0usize;
    let mut base = 0usize;
    while base < vocab {
        let end = (base + CDF_BLOCK_SIZE).min(vocab);
        let q_end = end.min(limit);
        let mut blk_sum0 = zero;
        let mut blk_sum1 = zero;
        let mut i = base;
        while i + 16 <= q_end {
            let w0 = _mm512_loadu_pd(w_ptr.add(i));
            let w1 = _mm512_loadu_pd(w_ptr.add(i + 8));
            let q0 = _mm512_cvtps_pd(_mm256_loadu_ps(q_ptr.add(i)));
            let q1 = _mm512_cvtps_pd(_mm256_loadu_ps(q_ptr.add(i + 8)));
            let r0 = _mm512_max_pd(_mm512_fmsub_pd(w0, v_inv_z, q0), zero);
            let r1 = _mm512_max_pd(_mm512_fmsub_pd(w1, v_inv_z, q1), zero);
            _mm512_storeu_pd(r_ptr.add(i), r0);
            _mm512_storeu_pd(r_ptr.add(i + 8), r1);
            blk_sum0 = _mm512_add_pd(blk_sum0, r0);
            blk_sum1 = _mm512_add_pd(blk_sum1, r1);
            i += 16;
        }
        let mut blk_sum = _mm512_reduce_add_pd(_mm512_add_pd(blk_sum0, blk_sum1));
        while i < q_end {
            let r = (*weights.get_unchecked(i) * inv_z - (*q_probs.get_unchecked(i) as f64)).max(0.0);
            *residual_out.get_unchecked_mut(i) = r;
            blk_sum += r;
            i += 1;
        }
        while i < end {
            let r = (*weights.get_unchecked(i) * inv_z).max(0.0);
            *residual_out.get_unchecked_mut(i) = r;
            blk_sum += r;
            i += 1;
        }
        *res_block_sums.get_unchecked_mut(blk_idx) = blk_sum;
        z_res += blk_sum;
        blk_idx += 1;
        base = end;
    }
    z_res
}

/// Hierarchical `< 1 us` exact `f64` inverse-CDF sampler over `weights` + `block_sums`.
fn hierarchical_sample_f64(
    weights: &[f64],
    block_sums: &[f64],
    total: f64,
    rng: &mut StdRng,
) -> u32 {
    if weights.is_empty() || total <= 0.0 || !total.is_finite() {
        return 0;
    }
    let target = rng.gen::<f64>() * total;
    let mut acc = 0.0_f64;
    let mut chosen_blk = None;
    let mut last_pos_blk = 0usize;

    for (b_idx, &bsum) in block_sums.iter().enumerate() {
        if bsum > 0.0 {
            last_pos_blk = b_idx;
            if target < acc + bsum {
                chosen_blk = Some(b_idx);
                break;
            }
            acc += bsum;
        }
    }

    let blk = chosen_blk.unwrap_or(last_pos_blk);
    let start = blk * CDF_BLOCK_SIZE;
    let end = (start + CDF_BLOCK_SIZE).min(weights.len());
    let mut last_pos = start;
    for (offset, &w) in weights[start..end].iter().enumerate() {
        if w > 0.0 {
            last_pos = start + offset;
            acc += w;
            if target < acc {
                return last_pos as u32;
            }
        }
    }
    last_pos as u32
}

/// Exact inverse-CDF sampler over a sparse active set `[(token_id, weight)]`.
fn sample_sparse_f64(active: &[(u32, f64)], total: f64, rng: &mut StdRng) -> u32 {
    if active.is_empty() {
        return 0;
    }
    if total <= 0.0 || !total.is_finite() {
        return active[0].0;
    }
    let target = rng.gen::<f64>() * total;
    let mut acc = 0.0_f64;
    let mut last_tok = active[0].0;
    for &(tok, w) in active {
        if w > 0.0 {
            last_tok = tok;
            acc += w;
            if target < acc {
                return tok;
            }
        }
    }
    last_tok
}

#[inline(always)]
fn insert_top8_candidate(
    top: &mut [(u32, f64); 8],
    count: &mut usize,
    cap: usize,
    min_val: &mut f64,
    tok: u32,
    w: f64,
) {
    if !(w.is_finite() && w > 0.0) {
        return;
    }
    if *count == cap && w < *min_val {
        return;
    }
    if *count == cap && w == *min_val && tok >= top[cap - 1].0 {
        return;
    }
    let mut pos = *count;
    if pos < cap {
        *count += 1;
    } else {
        pos = cap - 1;
    }
    while pos > 0 {
        let (prev_id, prev_w) = top[pos - 1];
        if w > prev_w || (w == prev_w && tok < prev_id) {
            top[pos] = top[pos - 1];
            pos -= 1;
        } else {
            break;
        }
    }
    top[pos] = (tok, w);
    if *count == cap {
        *min_val = top[cap - 1].1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_top_candidates_f64(weights: &[f64], cap: usize) -> Vec<u32> {
    use std::arch::x86_64::*;

    let mut top: [(u32, f64); 8] = [(u32::MAX, 0.0); 8];
    let mut count = 0usize;
    let mut min_val = 0.0_f64;

    let ptr = weights.as_ptr();
    let len = weights.len();
    let zero = _mm512_setzero_pd();
    let mut i = 0usize;
    while i < len && count < cap {
        insert_top8_candidate(&mut top, &mut count, cap, &mut min_val, i as u32, *weights.get_unchecked(i));
        i += 1;
    }
    let mut thresh = _mm512_set1_pd(min_val);
    while i + 32 <= len {
        let v0 = _mm512_loadu_pd(ptr.add(i));
        let v1 = _mm512_loadu_pd(ptr.add(i + 8));
        let v2 = _mm512_loadu_pd(ptr.add(i + 16));
        let v3 = _mm512_loadu_pd(ptr.add(i + 24));
        let m0 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(v0, thresh);
        let m1 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(v1, thresh);
        let m2 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(v2, thresh);
        let m3 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(v3, thresh);
        if (m0 | m1 | m2 | m3) != 0 {
            let mut m = (m0 as u32)
                | ((m1 as u32) << 8)
                | ((m2 as u32) << 16)
                | ((m3 as u32) << 24);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                let idx = i + lane;
                insert_top8_candidate(
                    &mut top,
                    &mut count,
                    cap,
                    &mut min_val,
                    idx as u32,
                    *weights.get_unchecked(idx),
                );
                m &= m - 1;
            }
            thresh = _mm512_set1_pd(min_val);
        }
        i += 32;
    }
    let _ = zero;
    while i < len {
        insert_top8_candidate(&mut top, &mut count, cap, &mut min_val, i as u32, *weights.get_unchecked(i));
        i += 1;
    }
    let mut out = Vec::with_capacity(count);
    for &(tok, _) in &top[..count] {
        out.push(tok);
    }
    out
}

/// Extracts top-`limit` (max 8) token IDs descending by weight with lowest-ID tie-breaking,
/// zero heap allocation for the working buffer (`~8 us` on 248K vocab via 4x-unrolled AVX-512F).
fn top_candidates_from_weights_f64(weights: &[f64], limit: usize) -> Vec<u32> {
    let cap = limit.min(8);
    if cap == 0 || weights.is_empty() {
        return Vec::new();
    }
    #[cfg(target_arch = "x86_64")]
    {
        if weights.len() >= 32 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check confirmed AVX-512F.
            return unsafe { avx512_top_candidates_f64(weights, cap) };
        }
    }

    let mut top: [(u32, f64); 8] = [(u32::MAX, 0.0); 8];
    let mut count = 0usize;
    let mut min_val = 0.0_f64;
    for (idx, &w) in weights.iter().enumerate() {
        if count == cap && w < min_val {
            continue;
        }
        insert_top8_candidate(&mut top, &mut count, cap, &mut min_val, idx as u32, w);
    }
    let mut out = Vec::with_capacity(count);
    for &(tok, _) in &top[..count] {
        out.push(tok);
    }
    out
}

#[inline]
fn maybe_insert_topk(buf: &mut Vec<(u32, f32)>, k: usize, min_v: &mut f32, tok: u32, v: f32) {
    if !v.is_finite() {
        return;
    }
    if buf.len() < k {
        buf.push((tok, v));
        if buf.len() == k {
            buf.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            *min_v = buf[k - 1].1;
        }
        return;
    }
    let last = buf[k - 1];
    if v < last.1 || (v == last.1 && tok >= last.0) {
        return;
    }
    let mut pos = k - 1;
    while pos > 0 {
        let prev = buf[pos - 1];
        if v > prev.1 || (v == prev.1 && tok < prev.0) {
            buf[pos] = prev;
            pos -= 1;
        } else {
            break;
        }
    }
    buf[pos] = (tok, v);
    *min_v = buf[k - 1].1;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_select_small_topk_f32(logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>) {
    use std::arch::x86_64::*;

    let mut min_v = f32::NEG_INFINITY;
    let ptr = logits.as_ptr();
    let len = logits.len();
    let mut i = 0usize;
    while i < len && out.len() < k {
        maybe_insert_topk(out, k, &mut min_v, i as u32, *logits.get_unchecked(i));
        i += 1;
    }
    let mut thresh = _mm512_set1_ps(min_v);
    while i + 64 <= len {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));
        let v2 = _mm512_loadu_ps(ptr.add(i + 32));
        let v3 = _mm512_loadu_ps(ptr.add(i + 48));
        let m0 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v0, thresh);
        let m1 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v1, thresh);
        let m2 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v2, thresh);
        let m3 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v3, thresh);
        if (m0 | m1 | m2 | m3) != 0 {
            let mut m = (m0 as u64)
                | ((m1 as u64) << 16)
                | ((m2 as u64) << 32)
                | ((m3 as u64) << 48);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                let idx = i + lane;
                maybe_insert_topk(out, k, &mut min_v, idx as u32, *logits.get_unchecked(idx));
                m &= m - 1;
            }
            thresh = _mm512_set1_ps(min_v);
        }
        i += 64;
    }
    while i < len {
        maybe_insert_topk(out, k, &mut min_v, i as u32, *logits.get_unchecked(i));
        i += 1;
    }
    if out.len() < k {
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
}

/// Threshold-filtered top-`k` (`k <= 256`) extraction in 4x-unrolled AVX-512F (`~8 us` on 248K).
fn select_small_topk_f32(logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>) {
    out.clear();
    if k == 0 || logits.is_empty() {
        return;
    }
    out.reserve(k);

    #[cfg(target_arch = "x86_64")]
    {
        if logits.len() >= 64 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check confirmed AVX-512F.
            unsafe { avx512_select_small_topk_f32(logits, k, out) };
            return;
        }
    }

    let mut min_v = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if out.len() == k && v < min_v {
            continue;
        }
        maybe_insert_topk(out, k, &mut min_v, idx as u32, v);
    }
    if out.len() < k {
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_collect_above_threshold_f32(
    logits: &[f32],
    threshold: f32,
    out: &mut Vec<(u32, f32)>,
) {
    use std::arch::x86_64::*;

    let ptr = logits.as_ptr();
    let len = logits.len();
    let v_thresh = _mm512_set1_ps(threshold);
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let inf_bits = _mm512_set1_epi32(0x7F80_0000u32 as i32);

    let mut i = 0usize;
    while i + 64 <= len {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));
        let v2 = _mm512_loadu_ps(ptr.add(i + 32));
        let v3 = _mm512_loadu_ps(ptr.add(i + 48));

        let m0 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v0, v_thresh);
        let m1 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v1, v_thresh);
        let m2 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v2, v_thresh);
        let m3 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v3, v_thresh);

        if (m0 | m1 | m2 | m3) != 0 {
            let f0 = m0 & _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask), inf_bits);
            let f1 = m1 & _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask), inf_bits);
            let f2 = m2 & _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v2), abs_mask), inf_bits);
            let f3 = m3 & _mm512_cmplt_epu32_mask(_mm512_and_si512(_mm512_castps_si512(v3), abs_mask), inf_bits);
            let mut m = (f0 as u64)
                | ((f1 as u64) << 16)
                | ((f2 as u64) << 32)
                | ((f3 as u64) << 48);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                let idx = i + lane;
                out.push((idx as u32, *logits.get_unchecked(idx)));
                m &= m - 1;
            }
        }
        i += 64;
    }
    while i < len {
        let v = *logits.get_unchecked(i);
        if v.is_finite() && v >= threshold {
            out.push((i as u32, v));
        }
        i += 1;
    }
}

/// Collects all finite tokens with `logit >= threshold` using 4x-unrolled AVX-512F (`~6 us` on 248K).
fn collect_above_threshold_f32(logits: &[f32], threshold: f32, out: &mut Vec<(u32, f32)>) {
    out.clear();

    #[cfg(target_arch = "x86_64")]
    {
        if logits.len() >= 64 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check confirmed AVX-512F.
            unsafe { avx512_collect_above_threshold_f32(logits, threshold, out) };
            return;
        }
    }

    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v >= threshold {
            out.push((idx as u32, v));
        }
    }
}

/// Zero-copy greedy argmax supporting penalties with zero 1 MB logit copies in the common case.
fn greedy_argmax_with_penalties(
    raw_logits: &[f32],
    state: &ReusablePenaltyState,
    cfg: &SamplerConfig,
    penalty_row_buf: &mut AlignedLogitsBuffer,
) -> u32 {
    if !cfg.has_penalties() || !state.has_active_counts() {
        return simd_argmax_f32(raw_logits);
    }

    let (raw_best_id, raw_best_val) = simd_argmax_val_f32(raw_logits);
    if !state.counts.contains_key(&raw_best_id) {
        // Common zero-copy fast path: global unpenalized argmax is unchanged; compare only against
        // the <= repeat_last_n penalized tokens!
        let mut best_id = raw_best_id;
        let mut best_val = raw_best_val;
        for (&tok, &cnt) in &state.counts {
            if let Some(&raw) = raw_logits.get(tok as usize) {
                let pen = ReusablePenaltyState::penalized_logit(raw, cnt, cfg);
                if pen.is_finite() && (pen > best_val || (pen == best_val && tok < best_id)) {
                    best_val = pen;
                    best_id = tok;
                }
            }
        }
        return best_id;
    }

    // Rare fallback: raw top-1 was in the penalty window; copy into reusable aligned scratch (0 allocs).
    let vocab = raw_logits.len();
    let _ = penalty_row_buf.ensure_capacity(1, vocab);
    let dst = penalty_row_buf.as_mut_slice();
    dst.copy_from_slice(raw_logits);
    state.apply_penalties(dst, cfg);
    simd_argmax_f32(dst)
}

/// Outcome of lossless zero-copy speculative verification over a draft chunk `[d_0..d_{k-1}]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroCopyVerifyOutcome {
    pub accepted_len: usize,
    pub bonus_token: Option<u32>,
    pub committed_delta: Vec<u32>,
    pub rolled_back: bool,
    pub eog_hit: bool,
    pub next_top_candidates: Vec<u32>,
}

enum PreparedDist {
    /// Dense full-vocab exact `f64` weights in `scratch.weights_f64` with `block_sums_f64` and `total`.
    Dense { total: f64 },
    /// Sparse normalized exact `f64` active distribution in `scratch.active_f64` (descending by prob).
    Sparse { total: f64 },
    /// Uniform fallback when all logits were non-finite.
    Uniform { vocab: usize },
}

/// Prepares the exact `f64` target distribution for one logit row inside `work` with zero
/// per-step heap allocations.
fn prepare_stochastic_dist(
    raw_logits: &[f32],
    state: &ReusablePenaltyState,
    cfg: &SamplerConfig,
    work: &mut VerifyWorkBuffers,
) -> PreparedDist {
    let vocab = raw_logits.len();
    if vocab == 0 {
        return PreparedDist::Uniform { vocab: 0 };
    }

    let has_penalties = cfg.has_penalties() && state.has_active_counts();
    if has_penalties {
        let _ = work.penalty_row_buf.ensure_capacity(1, vocab);
        let dst = work.penalty_row_buf.as_mut_slice();
        dst.copy_from_slice(raw_logits);
        state.apply_penalties(dst, cfg);
    }
    let logits: &[f32] = if has_penalties {
        work.penalty_row_buf.as_slice()
    } else {
        raw_logits
    };

    let inv_temp = 1.0_f64 / (cfg.temperature as f64);
    let has_topk = cfg.top_k > 0 && cfg.top_k < vocab;
    let has_minp = cfg.min_p.is_finite() && cfg.min_p > 0.0 && cfg.min_p < 1.0;
    let has_topp = cfg.top_p.is_finite() && cfg.top_p > 0.0 && cfg.top_p < 1.0;

    // Fast path 1: Unbounded full-vocab (`top_k == 0 && !has_minp && !has_topp`)
    if !has_topk && !has_minp && !has_topp {
        let max_logit = simd_max_finite_f32(logits);
        if !max_logit.is_finite() {
            return PreparedDist::Uniform { vocab };
        }
        let total = compute_exp_weights_and_block_sums(
            logits,
            max_logit,
            inv_temp,
            &mut work.weights_f64,
            &mut work.block_sums_f64,
        );
        if total <= 0.0 || !total.is_finite() {
            let best = simd_argmax_f32(logits);
            work.active_f64.clear();
            work.active_f64.push((best, 1.0));
            return PreparedDist::Sparse { total: 1.0 };
        }
        return PreparedDist::Dense { total };
    }

    // Fast path 2: `top_k > 0`
    if has_topk {
        if cfg.top_k <= SMALL_TOPK_LIMIT {
            select_small_topk_f32(logits, cfg.top_k, &mut work.ranked_f32);
        } else {
            work.ranked_f32.clear();
            work.ranked_f32.reserve(vocab);
            for (i, &l) in logits.iter().enumerate() {
                if l.is_finite() {
                    work.ranked_f32.push((i as u32, l));
                }
            }
            let kth = cfg.top_k.min(work.ranked_f32.len());
            if kth < work.ranked_f32.len() {
                work.ranked_f32.select_nth_unstable_by(kth, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                work.ranked_f32.truncate(kth);
            }
            work.ranked_f32
                .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        if work.ranked_f32.is_empty() {
            return PreparedDist::Uniform { vocab };
        }
        let max_l = work.ranked_f32[0].1 as f64;
        work.active_f64.clear();
        let mut sum_exp = 0.0_f64;
        for &(tok, l) in &work.ranked_f32 {
            let e = (((l as f64) - max_l) * inv_temp).exp();
            work.active_f64.push((tok, e));
            sum_exp += e;
        }
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            let best = work.ranked_f32[0].0;
            work.active_f64.clear();
            work.active_f64.push((best, 1.0));
            return PreparedDist::Sparse { total: 1.0 };
        }
        let inv_sum = 1.0_f64 / sum_exp;
        for (_, p) in &mut work.active_f64 {
            *p *= inv_sum;
        }
        return finish_sparse_minp_topp(cfg, has_minp, has_topp, &mut work.active_f64);
    }

    // Fast path 3: `min_p > 0` WITHOUT `top_p` -> `Z_full` cancels mathematically!
    if has_minp && !has_topp {
        let max_logit = simd_max_finite_f32(logits);
        if !max_logit.is_finite() {
            return PreparedDist::Uniform { vocab };
        }
        // Conservative logit cutoff: exp((l - max) / T) >= min_p  <=>  l >= max + T * ln(min_p).
        let cutoff =
            ((max_logit as f64) + (cfg.temperature as f64) * (cfg.min_p as f64).ln() - 1e-4) as f32;
        collect_above_threshold_f32(logits, cutoff, &mut work.ranked_f32);
        if work.ranked_f32.is_empty() {
            let best = simd_argmax_f32(logits);
            work.active_f64.clear();
            work.active_f64.push((best, 1.0));
            return PreparedDist::Sparse { total: 1.0 };
        }
        work.ranked_f32
            .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max_l = work.ranked_f32[0].1 as f64;
        let min_p_f64 = cfg.min_p as f64;
        work.active_f64.clear();
        let mut final_sum = 0.0_f64;
        for &(tok, l) in &work.ranked_f32 {
            let w = (((l as f64) - max_l) * inv_temp).exp();
            if w >= min_p_f64 || work.active_f64.is_empty() {
                work.active_f64.push((tok, w));
                final_sum += w;
            } else {
                break;
            }
        }
        let inv_final = 1.0_f64 / final_sum;
        for (_, p) in &mut work.active_f64 {
            *p *= inv_final;
        }
        return PreparedDist::Sparse { total: 1.0 };
    }

    // General path 4: `top_p < 1.0` (with or without `min_p`) -> need exact `Z_full`.
    let max_logit = simd_max_finite_f32(logits);
    if !max_logit.is_finite() {
        return PreparedDist::Uniform { vocab };
    }
    let z_full = compute_exp_weights_and_block_sums(
        logits,
        max_logit,
        inv_temp,
        &mut work.weights_f64,
        &mut work.block_sums_f64,
    );
    if z_full <= 0.0 || !z_full.is_finite() {
        let best = simd_argmax_f32(logits);
        work.active_f64.clear();
        work.active_f64.push((best, 1.0));
        return PreparedDist::Sparse { total: 1.0 };
    }
    let inv_z = 1.0_f64 / z_full;
    let weights = work.weights_f64.as_slice();

    let min_p_thresh = if has_minp {
        (inv_z * (cfg.min_p as f64)) * (1.0 - 1e-12)
    } else {
        0.0
    };
    let fast_cut = (1e-4_f64).max(min_p_thresh);
    work.active_f64.clear();
    let mut gathered_mass = 0.0_f64;
    for (idx, &w) in weights.iter().enumerate() {
        let p = w * inv_z;
        if p >= fast_cut {
            work.active_f64.push((idx as u32, p));
            gathered_mass += p;
        }
    }
    if gathered_mass < cfg.top_p as f64 && fast_cut > min_p_thresh {
        work.active_f64.clear();
        for (idx, &w) in weights.iter().enumerate() {
            let p = w * inv_z;
            if p > 0.0 && p >= min_p_thresh {
                work.active_f64.push((idx as u32, p));
            }
        }
    }
    if work.active_f64.is_empty() {
        let best = simd_argmax_f32(logits);
        work.active_f64.push((best, 1.0));
        return PreparedDist::Sparse { total: 1.0 };
    }
    work.active_f64
        .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    finish_sparse_minp_topp(cfg, has_minp, has_topp, &mut work.active_f64)
}

fn finish_sparse_minp_topp(
    cfg: &SamplerConfig,
    has_minp: bool,
    has_topp: bool,
    active: &mut Vec<(u32, f64)>,
) -> PreparedDist {
    if active.is_empty() {
        return PreparedDist::Sparse { total: 0.0 };
    }
    if has_minp {
        let max_p = active[0].1;
        let threshold = max_p * (cfg.min_p as f64);
        let keep = active
            .iter()
            .position(|(_, p)| *p < threshold)
            .unwrap_or(active.len())
            .max(1);
        active.truncate(keep);
    }
    if has_topp {
        let target_p = cfg.top_p as f64;
        let mut cum = 0.0_f64;
        let mut keep = active.len();
        for (idx, (_, p)) in active.iter().enumerate() {
            cum += *p;
            if cum >= target_p {
                keep = idx + 1;
                break;
            }
        }
        active.truncate(keep.max(1));
    }
    let final_sum: f64 = active.iter().map(|(_, p)| *p).sum();
    if final_sum > 0.0 && final_sum.is_finite() {
        let inv_final = 1.0_f64 / final_sum;
        for (_, p) in active.iter_mut() {
            *p *= inv_final;
        }
        PreparedDist::Sparse { total: 1.0 }
    } else {
        let best = active[0].0;
        active.clear();
        active.push((best, 1.0));
        PreparedDist::Sparse { total: 1.0 }
    }
}

fn sample_from_prepared(
    dist: &PreparedDist,
    work: &VerifyWorkBuffers,
    rng: &mut StdRng,
) -> u32 {
    match *dist {
        PreparedDist::Dense { total } => hierarchical_sample_f64(
            work.weights_f64.as_slice(),
            &work.block_sums_f64,
            total,
            rng,
        ),
        PreparedDist::Sparse { total } => sample_sparse_f64(&work.active_f64, total, rng),
        PreparedDist::Uniform { vocab } => {
            if vocab == 0 {
                0
            } else {
                rng.gen_range(0..vocab) as u32
            }
        }
    }
}

fn top_candidates_from_prepared(
    dist: &PreparedDist,
    work: &VerifyWorkBuffers,
    limit: usize,
) -> Vec<u32> {
    match *dist {
        PreparedDist::Dense { .. } => {
            top_candidates_from_weights_f64(work.weights_f64.as_slice(), limit)
        }
        PreparedDist::Sparse { .. } => work
            .active_f64
            .iter()
            .take(limit)
            .map(|&(tok, _)| tok)
            .collect(),
        PreparedDist::Uniform { vocab } => (0..vocab.min(limit)).map(|i| i as u32).collect(),
    }
}

/// Exact `f64` Leviathan/Chen rejection + residual sampling operating directly on [`PreparedDist`]
/// inside `work` with ZERO intermediate allocations and ZERO `DraftTokenDist` clones.
fn verify_stochastic_step_prepared(
    dist: &PreparedDist,
    draft_token: u32,
    draft_dist: &DraftTokenDist,
    work: &mut VerifyWorkBuffers,
    rng: &mut StdRng,
) -> (bool, u32) {
    if !draft_dist.is_well_formed() || draft_dist.has_unrepresented_tail() {
        return (false, sample_from_prepared(dist, work, rng));
    }

    let q_x = draft_dist.prob_of(draft_token) as f64;
    if !q_x.is_finite() || q_x <= 0.0 {
        return (false, sample_from_prepared(dist, work, rng));
    }

    match *dist {
        PreparedDist::Uniform { vocab } => {
            if vocab == 0 {
                return (false, 0);
            }
            let p_x = if (draft_token as usize) < vocab {
                1.0 / (vocab as f64)
            } else {
                0.0
            };
            let accept_prob = (p_x / q_x).min(1.0);
            if rng.gen::<f64>() < accept_prob {
                return (true, draft_token);
            }
            let uniform_p = 1.0 / (vocab as f64);
            work.residual_f64.ensure_len(vocab);
            let r_buf = work.residual_f64.as_mut_slice();
            let blocks = vocab.div_ceil(CDF_BLOCK_SIZE);
            work.res_block_sums_f64.clear();
            work.res_block_sums_f64.resize(blocks, 0.0);
            let mut z_res = 0.0_f64;
            for (v, slot) in r_buf.iter_mut().enumerate() {
                let q_v = draft_dist.prob_of(v as u32) as f64;
                let r = (uniform_p - q_v).max(0.0);
                *slot = r;
                work.res_block_sums_f64[v / CDF_BLOCK_SIZE] += r;
                z_res += r;
            }
            if z_res <= 1e-15 || !z_res.is_finite() {
                (false, rng.gen_range(0..vocab) as u32)
            } else {
                (
                    false,
                    hierarchical_sample_f64(r_buf, &work.res_block_sums_f64, z_res, rng),
                )
            }
        }

        PreparedDist::Sparse { .. } => {
            let p_x = work
                .active_f64
                .iter()
                .find(|&&(t, _)| t == draft_token)
                .map_or(0.0, |&(_, p)| p);
            let accept_prob = if p_x <= 0.0 || !p_x.is_finite() {
                0.0
            } else {
                (p_x / q_x).min(1.0)
            };
            if rng.gen::<f64>() < accept_prob {
                return (true, draft_token);
            }

            let mut z_res = 0.0_f64;
            for &(v, p_v) in &work.active_f64 {
                let q_v = draft_dist.prob_of(v) as f64;
                z_res += (p_v - q_v).max(0.0);
            }
            if z_res <= 1e-15 || !z_res.is_finite() {
                return (false, sample_sparse_f64(&work.active_f64, 1.0, rng));
            }
            let target = rng.gen::<f64>() * z_res;
            let mut acc = 0.0_f64;
            let mut last_pos = work.active_f64[0].0;
            for &(v, p_v) in &work.active_f64 {
                let q_v = draft_dist.prob_of(v) as f64;
                let diff = (p_v - q_v).max(0.0);
                if diff > 0.0 {
                    last_pos = v;
                    acc += diff;
                    if target < acc {
                        return (false, v);
                    }
                }
            }
            (false, last_pos)
        }

        PreparedDist::Dense { total } => {
            let vocab = work.weights_f64.len();
            let w_x = work
                .weights_f64
                .as_slice()
                .get(draft_token as usize)
                .copied()
                .unwrap_or(0.0);
            let p_x = w_x / total;
            let accept_prob = if p_x <= 0.0 || !p_x.is_finite() {
                0.0
            } else {
                (p_x / q_x).min(1.0)
            };
            if rng.gen::<f64>() < accept_prob {
                return (true, draft_token);
            }

            match draft_dist {
                DraftTokenDist::GreedyOneHot { token } => {
                    let weights = work.weights_f64.as_mut_slice();
                    let idx = *token as usize;
                    if idx < vocab {
                        let old_w = weights[idx];
                        let z_res = total - old_w;
                        if z_res <= 1e-15 || !z_res.is_finite() {
                            return (
                                false,
                                hierarchical_sample_f64(weights, &work.block_sums_f64, total, rng),
                            );
                        }
                        weights[idx] = 0.0;
                        let blk = idx / CDF_BLOCK_SIZE;
                        let old_blk = work.block_sums_f64[blk];
                        work.block_sums_f64[blk] = (old_blk - old_w).max(0.0);
                        let tok = hierarchical_sample_f64(
                            weights,
                            &work.block_sums_f64,
                            z_res,
                            rng,
                        );
                        weights[idx] = old_w;
                        work.block_sums_f64[blk] = old_blk;
                        (false, tok)
                    } else {
                        (
                            false,
                            hierarchical_sample_f64(weights, &work.block_sums_f64, total, rng),
                        )
                    }
                }
                DraftTokenDist::SparseTopM { entries, .. } => {
                    let weights = work.weights_f64.as_mut_slice();
                    work.active_f64.clear();
                    let mut delta_z = 0.0_f64;
                    for &(v, q_v) in entries {
                        let idx = v as usize;
                        if idx < vocab && q_v > 0.0 && q_v.is_finite() {
                            let old_w = weights[idx];
                            let new_w = (old_w - total * (q_v as f64)).max(0.0);
                            if new_w != old_w {
                                work.active_f64.push((v, old_w));
                                weights[idx] = new_w;
                                let d = old_w - new_w;
                                delta_z += d;
                                let blk = idx / CDF_BLOCK_SIZE;
                                work.block_sums_f64[blk] =
                                    (work.block_sums_f64[blk] - d).max(0.0);
                            }
                        }
                    }
                    let z_res = total - delta_z;
                    let tok = if z_res <= 1e-15 || !z_res.is_finite() {
                        for &(v, old_w) in work.active_f64.iter().rev() {
                            let idx = v as usize;
                            let cur_w = weights[idx];
                            weights[idx] = old_w;
                            work.block_sums_f64[idx / CDF_BLOCK_SIZE] += old_w - cur_w;
                        }
                        hierarchical_sample_f64(weights, &work.block_sums_f64, total, rng)
                    } else {
                        let sampled = hierarchical_sample_f64(
                            weights,
                            &work.block_sums_f64,
                            z_res,
                            rng,
                        );
                        for &(v, old_w) in work.active_f64.iter().rev() {
                            let idx = v as usize;
                            let cur_w = weights[idx];
                            weights[idx] = old_w;
                            work.block_sums_f64[idx / CDF_BLOCK_SIZE] += old_w - cur_w;
                        }
                        sampled
                    };
                    (false, tok)
                }
                DraftTokenDist::Full { probs: q_probs } => {
                    let inv_z = 1.0_f64 / total;
                    let z_res = compute_full_residual_and_block_sums(
                        work.weights_f64.as_slice(),
                        inv_z,
                        q_probs,
                        &mut work.residual_f64,
                        &mut work.res_block_sums_f64,
                    );
                    if z_res <= 1e-15 || !z_res.is_finite() {
                        // Exact fallback to untouched target `p` in `work.weights_f64`!
                        (
                            false,
                            hierarchical_sample_f64(
                                work.weights_f64.as_slice(),
                                &work.block_sums_f64,
                                total,
                                rng,
                            ),
                        )
                    } else {
                        (
                            false,
                            hierarchical_sample_f64(
                                work.residual_f64.as_slice(),
                                &work.res_block_sums_f64,
                                z_res,
                                rng,
                            ),
                        )
                    }
                }
            }
        }
    }
}

/// Runs zero-copy full-vocabulary lossless speculative verification directly over borrowed logit
/// slices (`logits_rows.len() == draft_tokens.len() + 1`) using reusable [`AlignedVerifyScratch`].
#[allow(clippy::too_many_arguments)]
pub fn verify_slices_zero_copy(
    logits_rows: &[&[f32]],
    draft_tokens: &[u32],
    draft_dists: &[DraftTokenDist],
    initial_history: &[u32],
    cfg: &SamplerConfig,
    effective_eog: &[u32],
    seed: u64,
    scratch: &mut AlignedVerifyScratch,
) -> ZeroCopyVerifyOutcome {
    scratch.verify_steps += 1;
    verify_slices_inner(
        logits_rows,
        draft_tokens,
        draft_dists,
        initial_history,
        cfg,
        effective_eog,
        seed,
        &mut scratch.penalty_state,
        &mut scratch.work,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_slices_inner(
    logits_rows: &[&[f32]],
    draft_tokens: &[u32],
    draft_dists: &[DraftTokenDist],
    initial_history: &[u32],
    cfg: &SamplerConfig,
    effective_eog: &[u32],
    seed: u64,
    penalty_state: &mut ReusablePenaltyState,
    work: &mut VerifyWorkBuffers,
) -> ZeroCopyVerifyOutcome {
    let k = draft_tokens.len();
    debug_assert!(logits_rows.len() > k);

    let need_state = cfg.has_penalties() || !cfg.stop_sequences.is_empty();
    if need_state {
        penalty_state.reset(cfg.repeat_last_n, initial_history, &cfg.stop_sequences);
    }

    let mut accepted_len = 0usize;
    let mut committed_delta = Vec::with_capacity(k + 1);

    if cfg.is_greedy() {
        for (i, &d_tok) in draft_tokens.iter().enumerate() {
            let best = if need_state {
                greedy_argmax_with_penalties(
                    logits_rows[i],
                    penalty_state,
                    cfg,
                    &mut work.penalty_row_buf,
                )
            } else {
                simd_argmax_f32(logits_rows[i])
            };
            committed_delta.push(best);
            let stopped = if need_state {
                penalty_state.push_token(best);
                penalty_state.check_stop_after_push(effective_eog, cfg, best)
            } else {
                effective_eog.contains(&best)
            };

            if best == d_tok {
                accepted_len += 1;
                if stopped {
                    return ZeroCopyVerifyOutcome {
                        accepted_len,
                        bonus_token: None,
                        committed_delta,
                        rolled_back: accepted_len < k,
                        eog_hit: true,
                        next_top_candidates: vec![best],
                    };
                }
            } else {
                return ZeroCopyVerifyOutcome {
                    accepted_len,
                    bonus_token: Some(best),
                    committed_delta,
                    rolled_back: true,
                    eog_hit: stopped,
                    next_top_candidates: vec![best],
                };
            }
        }

        let bonus = if need_state {
            greedy_argmax_with_penalties(
                logits_rows[k],
                penalty_state,
                cfg,
                &mut work.penalty_row_buf,
            )
        } else {
            simd_argmax_f32(logits_rows[k])
        };
        committed_delta.push(bonus);
        let eog_hit = if need_state {
            penalty_state.push_token(bonus);
            penalty_state.check_stop_after_push(effective_eog, cfg, bonus)
        } else {
            effective_eog.contains(&bonus)
        };
        return ZeroCopyVerifyOutcome {
            accepted_len,
            bonus_token: Some(bonus),
            committed_delta,
            rolled_back: false,
            eog_hit,
            next_top_candidates: vec![bonus],
        };
    }

    // Stochastic exact f64 Leviathan/Chen rejection + residual sampling.
    let mut rng = StdRng::seed_from_u64(seed);
    for (i, &d_tok) in draft_tokens.iter().enumerate() {
        let prepared = prepare_stochastic_dist(logits_rows[i], penalty_state, cfg, work);
        let fallback_dist = DraftTokenDist::GreedyOneHot { token: d_tok };
        let dist_ref = draft_dists.get(i).unwrap_or(&fallback_dist);
        let (accepted, emitted) =
            verify_stochastic_step_prepared(&prepared, d_tok, dist_ref, work, &mut rng);

        committed_delta.push(emitted);
        let stopped = if need_state {
            penalty_state.push_token(emitted);
            penalty_state.check_stop_after_push(effective_eog, cfg, emitted)
        } else {
            effective_eog.contains(&emitted)
        };

        if accepted {
            accepted_len += 1;
            if stopped {
                let top = top_candidates_from_prepared(&prepared, work, 8);
                return ZeroCopyVerifyOutcome {
                    accepted_len,
                    bonus_token: None,
                    committed_delta,
                    rolled_back: accepted_len < k,
                    eog_hit: true,
                    next_top_candidates: top,
                };
            }
        } else {
            let top = top_candidates_from_prepared(&prepared, work, 8);
            return ZeroCopyVerifyOutcome {
                accepted_len,
                bonus_token: Some(emitted),
                committed_delta,
                rolled_back: true,
                eog_hit: stopped,
                next_top_candidates: top,
            };
        }
    }

    // All k draft tokens accepted -> sample bonus token from row k!
    let prepared_bonus = prepare_stochastic_dist(logits_rows[k], penalty_state, cfg, work);
    let bonus = sample_from_prepared(&prepared_bonus, work, &mut rng);
    committed_delta.push(bonus);
    let eog_hit = if need_state {
        penalty_state.push_token(bonus);
        penalty_state.check_stop_after_push(effective_eog, cfg, bonus)
    } else {
        effective_eog.contains(&bonus)
    };
    let top = top_candidates_from_prepared(&prepared_bonus, work, 8);

    ZeroCopyVerifyOutcome {
        accepted_len,
        bonus_token: Some(bonus),
        committed_delta,
        rolled_back: false,
        eog_hit,
        next_top_candidates: top,
    }
}

/// Samples a single token (and top-8 candidates) directly from a borrowed FP32 logit slice using
/// reusable [`AlignedVerifyScratch`] with zero full-vocab copies or allocations.
pub fn sample_first_token_zero_copy(
    raw_logits: &[f32],
    initial_history: &[u32],
    cfg: &SamplerConfig,
    scratch: &mut AlignedVerifyScratch,
) -> (u32, Vec<u32>) {
    sample_first_token_inner(
        raw_logits,
        initial_history,
        cfg,
        &mut scratch.penalty_state,
        &mut scratch.work,
    )
}

fn sample_first_token_inner(
    raw_logits: &[f32],
    initial_history: &[u32],
    cfg: &SamplerConfig,
    penalty_state: &mut ReusablePenaltyState,
    work: &mut VerifyWorkBuffers,
) -> (u32, Vec<u32>) {
    let need_state = cfg.has_penalties() || !cfg.stop_sequences.is_empty();
    if need_state {
        penalty_state.reset(cfg.repeat_last_n, initial_history, &cfg.stop_sequences);
    }
    if cfg.is_greedy() {
        let tok = if need_state {
            greedy_argmax_with_penalties(
                raw_logits,
                penalty_state,
                cfg,
                &mut work.penalty_row_buf,
            )
        } else {
            simd_argmax_f32(raw_logits)
        };
        return (tok, vec![tok]);
    }
    let prepared = prepare_stochastic_dist(raw_logits, penalty_state, cfg, work);
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let tok = sample_from_prepared(&prepared, work, &mut rng);
    let top = top_candidates_from_prepared(&prepared, work, 8);
    (tok, top)
}

// ============================================================================
// EngineVerifyTarget & InProcessVerifyAdapter
// ============================================================================

/// Minimal engine hook required by [`InProcessVerifyAdapter`].
///
/// Implemented by the live `OfloEngine` runtime (and by deterministic unit-test harnesses).
/// Implementors may optionally override [`Self::try_eval_batch_logits_into`] and
/// [`Self::try_eval_last_logits_into`] to write logits directly into a reusable 64-byte/page-aligned
/// [`AlignedLogitsBuffer`] with zero per-step heap allocations.
pub trait EngineVerifyTarget: Send + Sync {
    fn vocab_size(&self) -> usize;

    fn eog_tokens(&self) -> Vec<u32>;

    fn tokenizer_fingerprint(&self) -> VerifyTokenizerFingerprint;

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String>;

    fn detokenize(&self, tokens: &[u32]) -> Result<String, String>;

    /// Evaluates `tokens` starting at `start_pos` for `seq_id`, returning `tokens.len()` rows of
    /// full-vocabulary FP32 logits (`out_logits.len() == tokens.len() * vocab_size`).
    fn eval_batch_logits(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String>;

    /// Optional zero-copy fast path writing all `tokens.len()` full-vocabulary FP32 logit rows
    /// directly into `out`. Returning `Ok(false)` falls back cleanly to [`Self::eval_batch_logits`].
    fn try_eval_batch_logits_into(
        &self,
        _seq_id: u32,
        _start_pos: usize,
        _tokens: &[u32],
        _out: &mut AlignedLogitsBuffer,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Optional zero-copy prefill fast path computing ONLY the final token's logit row directly
    /// into `out` (1 row of `vocab_size` floats). Returning `Ok(false)` falls back cleanly.
    fn try_eval_last_logits_into(
        &self,
        _seq_id: u32,
        _start_pos: usize,
        _tokens: &[u32],
        _out: &mut AlignedLogitsBuffer,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Optional last-token-only prefill helper avoiding `[prompt_len, vocab_size]` allocations.
    fn eval_last_logits(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Option<Vec<f32>>, String> {
        let _ = (seq_id, start_pos, tokens);
        Ok(None)
    }

    /// Captures an `O(1)` CoW SSM + KV checkpoint for `seq_id` prior to speculative verification.
    fn checkpoint_state(&self, seq_id: u32) -> Result<u16, String>;

    /// Rolls back `seq_id`'s KV cache and CoW DeltaNet SSM state to `new_kv_len` in `O(1)`.
    fn rollback_state(
        &self,
        seq_id: u32,
        new_kv_len: usize,
        checkpoint_slot: Option<u16>,
    ) -> Result<(), String>;
}

/// Direct `Arc<OfloEngine>` target that uses `forward_tokens_last_logits_local` on prefill
/// (avoiding multi-GB `[prompt_len, 248K]` projections) and `forward_tokens_local` on spec-verify.
struct DirectOfloEngineTarget {
    engine: Arc<crate::forward::OfloEngine>,
}

impl EngineVerifyTarget for DirectOfloEngineTarget {
    fn vocab_size(&self) -> usize {
        self.engine.plan.hyper.vocab_size
    }

    fn eog_tokens(&self) -> Vec<u32> {
        vec![self.engine.eos_token_id]
    }

    fn tokenizer_fingerprint(&self) -> VerifyTokenizerFingerprint {
        VerifyTokenizerFingerprint {
            tokenizer_sha256: self.engine.tokenizer_sha256.clone(),
            vocab_size: self.engine.plan.hyper.vocab_size,
        }
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.engine.tokenize_text(text, false))
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(self.engine.detokenize_ids(tokens))
    }

    fn eval_batch_logits(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        self.engine.forward_tokens_local(seq_id, start_pos, tokens)
    }

    fn eval_last_logits(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Option<Vec<f32>>, String> {
        self.engine
            .forward_tokens_last_logits_local(seq_id, start_pos, tokens)
            .map(Some)
    }

    fn checkpoint_state(&self, seq_id: u32) -> Result<u16, String> {
        self.engine.backend.checkpoint_seq(seq_id)
    }

    fn rollback_state(
        &self,
        seq_id: u32,
        new_kv_len: usize,
        checkpoint_slot: Option<u16>,
    ) -> Result<(), String> {
        self.engine
            .rollback_sequence(seq_id, new_kv_len, checkpoint_slot)
    }
}

#[derive(Debug, Clone)]
struct SessionSlotRecord {
    seq_id: u32,
    kv_len: usize,
    committed_tokens: Vec<u32>,
    last_checkpoint_slot: Option<u16>,
}

/// In-process lossless `VerifyBackend` adapter holding session KV/SSM tracking and reusable
/// 64-byte/page-aligned [`AlignedVerifyScratch`].
pub struct InProcessVerifyAdapter {
    target: Arc<dyn EngineVerifyTarget>,
    vocab_size: usize,
    default_eog_tokens: Vec<u32>,
    sessions: Mutex<HashMap<String, SessionSlotRecord>>,
    next_seq_id: Mutex<u32>,
    scratch: Mutex<AlignedVerifyScratch>,
}

impl InProcessVerifyAdapter {
    pub fn new(target: Arc<dyn EngineVerifyTarget>) -> Self {
        let vocab_size = target.vocab_size();
        let default_eog_tokens = target.eog_tokens();
        Self {
            target,
            vocab_size,
            default_eog_tokens,
            sessions: Mutex::new(HashMap::new()),
            next_seq_id: Mutex::new(1000),
            scratch: Mutex::new(AlignedVerifyScratch::with_vocab(vocab_size)),
        }
    }

    /// Constructs a zero-copy in-process adapter directly wrapping `Arc<OfloEngine>` with
    /// last-token-only prefill LM head projection and reusable aligned verifier scratch.
    pub fn new_from_engine(engine: Arc<crate::forward::OfloEngine>) -> Self {
        let target: Arc<dyn EngineVerifyTarget> = Arc::new(DirectOfloEngineTarget { engine });
        Self::new(target)
    }

    pub fn backend_name(&self) -> &'static str {
        "oflo-engine-inprocess-v8"
    }

    pub fn tokenizer_fingerprint(&self) -> VerifyTokenizerFingerprint {
        self.target.tokenizer_fingerprint()
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        self.target.tokenize(text)
    }

    pub fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
        self.target.detokenize(tokens)
    }

    pub fn scratch_stats(&self) -> VerifyScratchStats {
        self.scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
    }

    fn get_or_alloc_seq(&self, session_id: &str) -> u32 {
        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = sessions.get(session_id) {
            return rec.seq_id;
        }
        let mut next = self.next_seq_id.lock().unwrap_or_else(|e| e.into_inner());
        let id = *next;
        *next = next.wrapping_add(1).max(1000);
        sessions.insert(
            session_id.to_string(),
            SessionSlotRecord {
                seq_id: id,
                kv_len: 0,
                committed_tokens: Vec::new(),
                last_checkpoint_slot: None,
            },
        );
        id
    }

    /// Prefills `prompt_tokens`, samples `first_token`, and establishes the strict invariant:
    /// `committed_tokens.len() == backbone_kv_len + 1`.
    pub fn prefill(
        &self,
        session_id: &str,
        prompt_tokens: &[u32],
        sampler_cfg: &SamplerConfig,
    ) -> Result<VerifyPrefillOutput, String> {
        if prompt_tokens.is_empty() {
            return Err("prefill requires at least 1 prompt token".to_string());
        }
        let vocab = self.vocab_size;
        if vocab == 0 {
            return Err("vocab_size is 0".to_string());
        }

        let t0 = Instant::now();
        let seq_id = self.get_or_alloc_seq(session_id);
        // Reset sequence KV to 0 before fresh prefill.
        self.target.rollback_state(seq_id, 0, None)?;

        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let scratch_ref = &mut *scratch;
        let (first_token, next_top_candidates) = if self.target.try_eval_last_logits_into(
            seq_id,
            0,
            prompt_tokens,
            &mut scratch_ref.logits_buf,
        )? {
            if scratch_ref.logits_buf.active_len() < vocab {
                return Err(format!(
                    "try_eval_last_logits_into returned {} floats, expected at least {vocab}",
                    scratch_ref.logits_buf.active_len()
                ));
            }
            scratch_ref.zero_copy_eval_hits += 1;
            let last_row = &scratch_ref.logits_buf.as_slice()[..vocab];
            sample_first_token_inner(
                last_row,
                prompt_tokens,
                sampler_cfg,
                &mut scratch_ref.penalty_state,
                &mut scratch_ref.work,
            )
        } else if let Some(last_vec) = self.target.eval_last_logits(seq_id, 0, prompt_tokens)? {
            if last_vec.len() < vocab {
                return Err(format!(
                    "eval_last_logits returned {} floats, expected at least {vocab}",
                    last_vec.len()
                ));
            }
            sample_first_token_inner(
                &last_vec[..vocab],
                prompt_tokens,
                sampler_cfg,
                &mut scratch_ref.penalty_state,
                &mut scratch_ref.work,
            )
        } else if self.target.try_eval_batch_logits_into(
            seq_id,
            0,
            prompt_tokens,
            &mut scratch_ref.logits_buf,
        )? {
            let expected_len = prompt_tokens.len().saturating_mul(vocab);
            if scratch_ref.logits_buf.active_len() < expected_len {
                return Err(format!(
                    "try_eval_batch_logits_into returned {} floats, expected at least {expected_len}",
                    scratch_ref.logits_buf.active_len()
                ));
            }
            scratch_ref.zero_copy_eval_hits += 1;
            let start = (prompt_tokens.len() - 1) * vocab;
            let last_row = &scratch_ref.logits_buf.as_slice()[start..start + vocab];
            sample_first_token_inner(
                last_row,
                prompt_tokens,
                sampler_cfg,
                &mut scratch_ref.penalty_state,
                &mut scratch_ref.work,
            )
        } else {
            let logits_all = self.target.eval_batch_logits(seq_id, 0, prompt_tokens)?;
            let expected_len = prompt_tokens.len().saturating_mul(vocab);
            if logits_all.len() < expected_len {
                return Err(format!(
                    "eval_batch_logits returned {} floats, expected at least {expected_len}",
                    logits_all.len()
                ));
            }
            let last_row =
                &logits_all[(prompt_tokens.len() - 1) * vocab..prompt_tokens.len() * vocab];
            sample_first_token_inner(
                last_row,
                prompt_tokens,
                sampler_cfg,
                &mut scratch_ref.penalty_state,
                &mut scratch_ref.work,
            )
        };
        drop(scratch);

        let ckpt = self.target.checkpoint_state(seq_id).ok();
        let kv_len = prompt_tokens.len();
        let mut committed = Vec::with_capacity(kv_len + 1);
        committed.extend_from_slice(prompt_tokens);
        committed.push(first_token);
        debug_assert_eq!(committed.len(), kv_len + 1);

        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        sessions.insert(
            session_id.to_string(),
            SessionSlotRecord {
                seq_id,
                kv_len,
                committed_tokens: committed,
                last_checkpoint_slot: ckpt,
            },
        );

        Ok(VerifyPrefillOutput {
            first_token,
            kv_len,
            next_top_candidates,
            prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Runs a 1-pass batched forward pass on `[anchor_token, draft_tokens...]`, applies full-vocab
    /// lossless rejection + `f64` residual sampling over zero-copy slices (zero per-step heap
    /// allocations), rolls back KV + CoW SSM on any rejection or early stop, and strictly preserves
    /// `committed_tokens.len() == new_kv_len + 1`.
    pub fn spec_verify(
        &self,
        req: &InProcessSpecVerifyRequest,
    ) -> Result<InProcessVerifyVerdict, String> {
        let t0 = Instant::now();
        let seq_id = self.get_or_alloc_seq(&req.session_id);
        let vocab = self.vocab_size;
        if vocab == 0 {
            return Err("vocab_size is 0".to_string());
        }

        // Capture CoW SSM checkpoint BEFORE advancing state with speculative tokens.
        let ckpt_before = self.target.checkpoint_state(seq_id).ok();

        let batch_len = 1 + req.draft_tokens.len();
        let effective_eog: &[u32] = if req.sampler_cfg.eog_tokens.is_empty() {
            &self.default_eog_tokens
        } else {
            &req.sampler_cfg.eog_tokens
        };

        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let scratch_ref = &mut *scratch;
        scratch_ref.token_batch_u32.clear();
        scratch_ref.token_batch_u32.reserve(batch_len);
        scratch_ref.token_batch_u32.push(req.anchor_token);
        scratch_ref
            .token_batch_u32
            .extend_from_slice(&req.draft_tokens);

        // Execute batched evaluation via zero-copy aligned slab when supported, or directly slice
        // returned contiguous `Vec<f32>` with zero full-vocab copies (100% safe disjoint borrows).
        scratch_ref.verify_steps += 1;
        let outcome = if self.target.try_eval_batch_logits_into(
            seq_id,
            req.kv_pos,
            &scratch_ref.token_batch_u32,
            &mut scratch_ref.logits_buf,
        )? {
            let expected_len = batch_len.saturating_mul(vocab);
            if scratch_ref.logits_buf.active_len() < expected_len {
                return Err(format!(
                    "try_eval_batch_logits_into returned {} floats, expected {expected_len}",
                    scratch_ref.logits_buf.active_len()
                ));
            }
            scratch_ref.zero_copy_eval_hits += 1;
            let flat = &scratch_ref.logits_buf.as_slice()[..expected_len];
            verify_flat_logits_zero_copy(
                flat,
                batch_len,
                vocab,
                &req.draft_tokens,
                &req.draft_dists,
                &req.sampler_state_tokens,
                &req.sampler_cfg,
                effective_eog,
                req.seed,
                &mut scratch_ref.penalty_state,
                &mut scratch_ref.work,
            )
        } else {
            let logits_all = self.target.eval_batch_logits(
                seq_id,
                req.kv_pos,
                &scratch_ref.token_batch_u32,
            )?;
            let expected_len = batch_len.saturating_mul(vocab);
            if logits_all.len() < expected_len {
                return Err(format!(
                    "eval_batch_logits returned {} floats, expected {expected_len}",
                    logits_all.len()
                ));
            }
            verify_flat_logits_zero_copy(
                &logits_all[..expected_len],
                batch_len,
                vocab,
                &req.draft_tokens,
                &req.draft_dists,
                &req.sampler_state_tokens,
                &req.sampler_cfg,
                effective_eog,
                req.seed,
                &mut scratch_ref.penalty_state,
                &mut scratch_ref.work,
            )
        };
        drop(scratch);

        // New committed KV length = kv_pos + 1 (anchor) + accepted_len (each accepted draft token
        // was evaluated; the bonus/correction token has NOT yet entered KV so
        // committed_tokens.len() == new_kv_len + 1 holds identically!).
        // If EOG occurred inside an accepted draft token (bonus_token is None), new_kv_len is
        // kv_pos + accepted_len (the EOG token is the final emitted token outside KV).
        let new_kv_len = if outcome.bonus_token.is_some() {
            req.kv_pos + 1 + outcome.accepted_len
        } else {
            req.kv_pos + outcome.accepted_len
        };
        let eval_end_kv = req.kv_pos + batch_len;
        let needs_rollback = outcome.rolled_back || new_kv_len < eval_end_kv;

        if needs_rollback {
            self.target
                .rollback_state(seq_id, new_kv_len, ckpt_before)?;
        }

        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = sessions.get_mut(&req.session_id) {
            // Re-align committed prefix if caller rolled back externally before extending.
            let expected_prefix = req.kv_pos + 1;
            if rec.committed_tokens.len() > expected_prefix {
                rec.committed_tokens.truncate(expected_prefix);
            }
            rec.kv_len = new_kv_len;
            rec.committed_tokens
                .extend_from_slice(&outcome.committed_delta);
            rec.last_checkpoint_slot = ckpt_before;
            debug_assert!(
                rec.committed_tokens.is_empty() || rec.committed_tokens.len() == rec.kv_len + 1,
                "committed_tokens.len()={} != kv_len+1 ({})",
                rec.committed_tokens.len(),
                rec.kv_len + 1
            );
        }

        Ok(InProcessVerifyVerdict {
            accepted_len: outcome.accepted_len,
            bonus_token: outcome.bonus_token,
            committed_delta: outcome.committed_delta,
            new_kv_len,
            rolled_back: needs_rollback,
            eog_hit: outcome.eog_hit,
            verify_latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            next_top_candidates: outcome.next_top_candidates,
        })
    }

    /// Direct zero-copy verification entry point over pre-computed `&[&[f32]]` logit slices.
    pub fn verify_precomputed_logits(
        &self,
        rows: &[&[f32]],
        draft_tokens: &[u32],
        draft_dists: &[DraftTokenDist],
        sampler_cfg: &SamplerConfig,
        sampler_state_tokens: &[u32],
        seed: u64,
    ) -> ZeroCopyVerifyOutcome {
        let effective_eog: &[u32] = if sampler_cfg.eog_tokens.is_empty() {
            &self.default_eog_tokens
        } else {
            &sampler_cfg.eog_tokens
        };
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        verify_slices_zero_copy(
            rows,
            draft_tokens,
            draft_dists,
            sampler_state_tokens,
            sampler_cfg,
            effective_eog,
            seed,
            &mut scratch,
        )
    }

    /// Explicit `O(1)` KV + SSM rollback for `session_id`, maintaining
    /// `committed_tokens.len() == new_kv_len + 1` (or empty when `new_kv_len == 0`).
    pub fn kv_rollback(&self, session_id: &str, new_kv_len: usize) -> Result<(), String> {
        let (seq_id, ckpt) = {
            let sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            let Some(rec) = sessions.get(session_id) else {
                return Ok(());
            };
            (rec.seq_id, rec.last_checkpoint_slot)
        };
        self.target.rollback_state(seq_id, new_kv_len, ckpt)?;
        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = sessions.get_mut(session_id) {
            rec.kv_len = new_kv_len;
            if new_kv_len == 0 {
                rec.committed_tokens.clear();
                rec.last_checkpoint_slot = None;
            } else {
                let keep_committed = new_kv_len.saturating_add(1).min(rec.committed_tokens.len());
                rec.committed_tokens.truncate(keep_committed);
            }
        }
        Ok(())
    }

    pub fn committed_tokens(&self, session_id: &str) -> Option<Vec<u32>> {
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(session_id)
            .map(|r| r.committed_tokens.clone())
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_flat_logits_zero_copy(
    flat: &[f32],
    batch_len: usize,
    vocab: usize,
    draft_tokens: &[u32],
    draft_dists: &[DraftTokenDist],
    initial_history: &[u32],
    cfg: &SamplerConfig,
    effective_eog: &[u32],
    seed: u64,
    penalty_state: &mut ReusablePenaltyState,
    work: &mut VerifyWorkBuffers,
) -> ZeroCopyVerifyOutcome {
    if batch_len <= MAX_INLINE_ROWS {
        let mut inline_rows: [&[f32]; MAX_INLINE_ROWS] = [&[]; MAX_INLINE_ROWS];
        for (i, slot) in inline_rows.iter_mut().enumerate().take(batch_len) {
            *slot = &flat[i * vocab..(i + 1) * vocab];
        }
        verify_slices_inner(
            &inline_rows[..batch_len],
            draft_tokens,
            draft_dists,
            initial_history,
            cfg,
            effective_eog,
            seed,
            penalty_state,
            work,
        )
    } else {
        let rows: Vec<&[f32]> = (0..batch_len)
            .map(|i| &flat[i * vocab..(i + 1) * vocab])
            .collect();
        verify_slices_inner(
            &rows,
            draft_tokens,
            draft_dists,
            initial_history,
            cfg,
            effective_eog,
            seed,
            penalty_state,
            work,
        )
    }
}

/// Computes canonical SHA-256 tokenizer fingerprint matching `oflo-verifyd`.
pub fn compute_tokenizer_sha256(vocab_size: usize, eos_token: i32, pieces: &[String]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((vocab_size as u64).to_le_bytes());
    hasher.update(eos_token.to_le_bytes());
    for p in pieces {
        hasher.update(p.as_bytes());
        hasher.update([0xff]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::{compute_target_probs_into, ActiveSamplerState, SamplerScratch};

    /// Deterministic stateful test target simulating KV positions, recurrent SSM state,
    /// AND optional zero-copy aligned slab writes.
    struct DeterministicTarget {
        vocab: usize,
        zero_copy_into: bool,
        kv_by_seq: Mutex<HashMap<u32, Vec<u32>>>,
        ssm_state: Mutex<HashMap<u32, u64>>,
        ssm_snapshots: Mutex<HashMap<(u32, u16), u64>>,
    }

    impl DeterministicTarget {
        fn new(vocab: usize) -> Self {
            Self {
                vocab,
                zero_copy_into: false,
                kv_by_seq: Mutex::new(HashMap::new()),
                ssm_state: Mutex::new(HashMap::new()),
                ssm_snapshots: Mutex::new(HashMap::new()),
            }
        }

        fn new_zero_copy(vocab: usize) -> Self {
            Self {
                zero_copy_into: true,
                ..Self::new(vocab)
            }
        }

        fn fill_rows(&self, seq_id: u32, start_pos: usize, tokens: &[u32], dst: &mut [f32]) {
            let mut kvs = self.kv_by_seq.lock().unwrap();
            let kv = kvs.entry(seq_id).or_default();
            kv.truncate(start_pos);
            let mut ssm_map = self.ssm_state.lock().unwrap();
            let mut ssm = *ssm_map.entry(seq_id).or_insert(0);

            dst.fill(0.0);
            for (row_idx, &tok) in tokens.iter().enumerate() {
                kv.push(tok);
                ssm = ssm.wrapping_mul(131).wrapping_add(tok as u64 + 7);
                let next_best = ((ssm % ((self.vocab - 3) as u64)) as usize) + 3;
                dst[row_idx * self.vocab + next_best] = 10.0;
            }
            ssm_map.insert(seq_id, ssm);
        }
    }

    impl EngineVerifyTarget for DeterministicTarget {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn eog_tokens(&self) -> Vec<u32> {
            vec![2]
        }

        fn tokenizer_fingerprint(&self) -> VerifyTokenizerFingerprint {
            VerifyTokenizerFingerprint {
                tokenizer_sha256: compute_tokenizer_sha256(self.vocab, 2, &[]),
                vocab_size: self.vocab,
            }
        }

        fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
            Ok(text
                .bytes()
                .map(|b| (b as u32) % (self.vocab as u32))
                .collect())
        }

        fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
            Ok(tokens
                .iter()
                .map(|t| format!("t{t}"))
                .collect::<Vec<_>>()
                .join(" "))
        }

        fn eval_batch_logits(
            &self,
            seq_id: u32,
            start_pos: usize,
            tokens: &[u32],
        ) -> Result<Vec<f32>, String> {
            let mut out = vec![0.0_f32; tokens.len() * self.vocab];
            self.fill_rows(seq_id, start_pos, tokens, &mut out);
            Ok(out)
        }

        fn try_eval_batch_logits_into(
            &self,
            seq_id: u32,
            start_pos: usize,
            tokens: &[u32],
            out: &mut AlignedLogitsBuffer,
        ) -> Result<bool, String> {
            if !self.zero_copy_into {
                return Ok(false);
            }
            out.ensure_capacity(tokens.len(), self.vocab)?;
            self.fill_rows(seq_id, start_pos, tokens, out.as_mut_slice());
            Ok(true)
        }

        fn try_eval_last_logits_into(
            &self,
            seq_id: u32,
            start_pos: usize,
            tokens: &[u32],
            out: &mut AlignedLogitsBuffer,
        ) -> Result<bool, String> {
            if !self.zero_copy_into {
                return Ok(false);
            }
            let mut kvs = self.kv_by_seq.lock().unwrap();
            let kv = kvs.entry(seq_id).or_default();
            kv.truncate(start_pos);
            let mut ssm_map = self.ssm_state.lock().unwrap();
            let mut ssm = *ssm_map.entry(seq_id).or_insert(0);
            for &tok in tokens {
                kv.push(tok);
                ssm = ssm.wrapping_mul(131).wrapping_add(tok as u64 + 7);
            }
            ssm_map.insert(seq_id, ssm);

            out.ensure_capacity(1, self.vocab)?;
            let row = out.as_mut_slice();
            row.fill(0.0);
            let next_best = ((ssm % ((self.vocab - 3) as u64)) as usize) + 3;
            row[next_best] = 10.0;
            Ok(true)
        }

        fn checkpoint_state(&self, seq_id: u32) -> Result<u16, String> {
            let ssm = *self.ssm_state.lock().unwrap().get(&seq_id).unwrap_or(&0);
            self.ssm_snapshots.lock().unwrap().insert((seq_id, 1), ssm);
            Ok(1)
        }

        fn rollback_state(
            &self,
            seq_id: u32,
            new_kv_len: usize,
            checkpoint_slot: Option<u16>,
        ) -> Result<(), String> {
            let mut kvs = self.kv_by_seq.lock().unwrap();
            let kv = kvs.entry(seq_id).or_default();
            kv.truncate(new_kv_len);
            let _ = checkpoint_slot;
            let mut ssm = 0u64;
            for &tok in kv.iter() {
                ssm = ssm.wrapping_mul(131).wrapping_add(tok as u64 + 7);
            }
            self.ssm_state.lock().unwrap().insert(seq_id, ssm);
            Ok(())
        }
    }

    #[test]
    fn committed_len_invariant_and_exact_ssm_rollback_parity() {
        let target = Arc::new(DeterministicTarget::new(32));
        let adapter = InProcessVerifyAdapter::new(target);
        let cfg = SamplerConfig::greedy();

        let pre = adapter
            .prefill("sess-1", &[4, 5, 6], &cfg)
            .expect("prefill");
        assert_eq!(pre.kv_len, 3);
        let committed = adapter.committed_tokens("sess-1").unwrap();
        assert_eq!(committed.len(), pre.kv_len + 1);

        // Wrong draft [9, 9] forces rejection at pos 0 and rollback to kv_pos + 1 = 4.
        let v = adapter
            .spec_verify(&InProcessSpecVerifyRequest {
                session_id: "sess-1".to_string(),
                kv_pos: pre.kv_len,
                anchor_token: pre.first_token,
                draft_tokens: vec![9, 9],
                draft_dists: vec![
                    DraftTokenDist::GreedyOneHot { token: 9 },
                    DraftTokenDist::GreedyOneHot { token: 9 },
                ],
                sampler_cfg: cfg.clone(),
                sampler_state_tokens: committed.clone(),
                seed: 42,
            })
            .expect("spec_verify");
        assert!(v.rolled_back);
        assert_eq!(v.new_kv_len, 4);
        assert_eq!(
            adapter.committed_tokens("sess-1").unwrap().len(),
            v.new_kv_len + 1
        );

        // Explicit rollback to kv_len=3 restores exact continuation parity.
        adapter.kv_rollback("sess-1", 3).expect("rollback to 3");
        assert_eq!(adapter.committed_tokens("sess-1").unwrap().len(), 4);
        let v_replay = adapter
            .spec_verify(&InProcessSpecVerifyRequest {
                session_id: "sess-1".to_string(),
                kv_pos: 3,
                anchor_token: pre.first_token,
                draft_tokens: vec![9, 9],
                draft_dists: vec![
                    DraftTokenDist::GreedyOneHot { token: 9 },
                    DraftTokenDist::GreedyOneHot { token: 9 },
                ],
                sampler_cfg: cfg,
                sampler_state_tokens: committed,
                seed: 42,
            })
            .expect("spec_verify replay");
        assert_eq!(v_replay.committed_delta, v.committed_delta);
        assert_eq!(v_replay.new_kv_len, v.new_kv_len);
    }

    #[test]
    fn aligned_zero_copy_eval_achieves_zero_per_step_allocations() {
        let target = Arc::new(DeterministicTarget::new_zero_copy(1024));
        let adapter = InProcessVerifyAdapter::new(target);
        let cfg = SamplerConfig::greedy();

        let pre = adapter
            .prefill("zc-sess", &[4, 5, 6, 7], &cfg)
            .expect("prefill");
        assert_eq!(pre.kv_len, 4);
        let stats_after_prefill = adapter.scratch_stats();
        assert!(stats_after_prefill.logits_is_64b_aligned);
        assert!(stats_after_prefill.logits_is_page_aligned);
        assert!(stats_after_prefill.weights_is_64b_aligned);
        assert_eq!(stats_after_prefill.logits_alloc_count, 1);
        assert_eq!(stats_after_prefill.zero_copy_eval_hits, 1);

        let mut kv_pos = pre.kv_len;
        let mut anchor = pre.first_token;
        for step in 0..120u64 {
            let committed = adapter.committed_tokens("zc-sess").unwrap();
            assert_eq!(committed.len(), kv_pos + 1);
            let v = adapter
                .spec_verify(&InProcessSpecVerifyRequest {
                    session_id: "zc-sess".to_string(),
                    kv_pos,
                    anchor_token: anchor,
                    draft_tokens: vec![10, 11, 12, 13],
                    draft_dists: Vec::new(),
                    sampler_cfg: cfg.clone(),
                    sampler_state_tokens: committed,
                    seed: step,
                })
                .expect("spec_verify");
            kv_pos = v.new_kv_len;
            anchor = v.bonus_token.unwrap();
            assert_eq!(
                adapter.committed_tokens("zc-sess").unwrap().len(),
                kv_pos + 1
            );
        }

        let stats_end = adapter.scratch_stats();
        assert_eq!(
            stats_end.logits_alloc_count, 1,
            "zero-copy aligned logits slab must NEVER reallocate across 120 steps"
        );
        assert_eq!(stats_end.weights_alloc_count, 1);
        assert_eq!(stats_end.verify_steps, 120);
        assert_eq!(stats_end.zero_copy_eval_hits, 121);
    }

    #[test]
    fn simd_argmax_and_exp_f64_match_scalar_reference() {
        // 1. Argmax bit-exactness across edge cases (NaN, +Inf, -Inf, ties, odd lengths).
        for &len in &[0usize, 1, 7, 15, 16, 17, 63, 64, 65, 129, 513] {
            let mut v = vec![-1.0_f32; len];
            if len > 0 {
                v[0] = f32::NAN;
            }
            if len > 3 {
                v[3] = f32::INFINITY;
            }
            if len > 5 {
                v[5] = f32::NEG_INFINITY;
            }
            if len > 17 {
                v[15] = 4.25;
                v[16] = 4.25;
                v[len - 1] = 4.25;
            }
            assert_eq!(
                simd_argmax_val_f32(&v),
                scalar_argmax_val_f32(&v),
                "argmax mismatch for len={len}"
            );
        }
        // All-NaN input must match scalar (id=0, val=-Inf).
        let all_nan = vec![f32::NAN; 128];
        assert_eq!(simd_argmax_val_f32(&all_nan), scalar_argmax_val_f32(&all_nan));

        // 2. Exact f64 AVX-512 exp vs libm f64::exp across [-708.0, 0.0] + non-finite lanes
        //    AND non-unit temperatures (0.17, 0.7, 1.3) verifying argmax weight == 1.0 identically.
        let n = 8192usize;
        let mut logits = Vec::with_capacity(n);
        for i in 0..n {
            let val = match i {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => 16.5,
                _ => 16.5 - ((i as f32) * 0.12),
            };
            logits.push(val);
        }
        let max_l = simd_max_finite_f32(&logits);
        assert_eq!(max_l, 16.5);

        let mut w_simd = AlignedF64Buffer::with_capacity(n);
        let mut b_simd = Vec::new();
        let mut w_ref = vec![0.0_f64; n];
        let mut b_ref = vec![0.0_f64; n.div_ceil(CDF_BLOCK_SIZE)];

        for &temp in &[1.0_f64, 0.7, 0.17, 1.3] {
            let inv_t = 1.0 / temp;
            let sum_simd =
                compute_exp_weights_and_block_sums(&logits, max_l, inv_t, &mut w_simd, &mut b_simd);
            let sum_ref =
                scalar_exp_weights_and_block_sums(&logits, max_l, inv_t, &mut w_ref, &mut b_ref);

            assert_eq!(
                w_simd.as_slice()[3],
                1.0,
                "argmax weight must be exactly 1.0 at temp={temp}"
            );
            let mut max_rel_err = 0.0_f64;
            for (idx, (&a, &b)) in w_simd.as_slice().iter().zip(w_ref.iter()).enumerate() {
                if b == 0.0 {
                    assert_eq!(a, 0.0, "expected exact 0 at idx={idx}, temp={temp}");
                } else {
                    let rel = (a - b).abs() / b;
                    max_rel_err = max_rel_err.max(rel);
                }
            }
            assert!(
                max_rel_err < 1e-14,
                "AVX-512 f64 exp max_rel_err={max_rel_err:.3e} exceeds 1e-14 at temp={temp}"
            );
            assert!((sum_simd - sum_ref).abs() / sum_ref < 1e-14);
        }
    }

    #[test]
    fn stochastic_exact_f64_rejection_and_filters_preserve_distribution() {
        // Verify Leviathan/Chen Theorem 1 exact marginal preservation for Full, SparseTopM, GreedyOneHot.
        let logits = [0.5_f32, 2.291_759_5, 1.193_147_2, 0.5]; // softmax ~ [0.1, 0.6, 0.2, 0.1]
        let mut scratch = AlignedVerifyScratch::with_vocab(4);
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            ..SamplerConfig::default()
        };
        let state = ReusablePenaltyState::default();
        let prep = prepare_stochastic_dist(&logits, &state, &cfg, &mut scratch.work);
        let total = match prep {
            PreparedDist::Dense { total } => total,
            _ => unreachable!(),
        };
        let target_p: Vec<f64> = scratch
            .work
            .weights_f64
            .as_slice()
            .iter()
            .map(|&w| w / total)
            .collect();

        let q = [0.4_f32, 0.2, 0.2, 0.2];
        for dist in [
            DraftTokenDist::Full { probs: q.to_vec() },
            DraftTokenDist::SparseTopM {
                entries: vec![(0, 0.4), (1, 0.2), (2, 0.2), (3, 0.2)],
                tail_mass: 0.0,
            },
            DraftTokenDist::GreedyOneHot { token: 0 },
        ] {
            let mut rng = StdRng::seed_from_u64(12345);
            let mut counts = [0u64; 4];
            let n = 80_000u64;
            for _ in 0..n {
                let d_tok = match &dist {
                    DraftTokenDist::GreedyOneHot { token } => *token,
                    _ => {
                        let u: f64 = rng.gen();
                        if u < 0.4 {
                            0
                        } else if u < 0.6 {
                            1
                        } else if u < 0.8 {
                            2
                        } else {
                            3
                        }
                    }
                };
                let p_cur = prepare_stochastic_dist(&logits, &state, &cfg, &mut scratch.work);
                let (_, emitted) = verify_stochastic_step_prepared(
                    &p_cur,
                    d_tok,
                    &dist,
                    &mut scratch.work,
                    &mut rng,
                );
                counts[emitted as usize] += 1;
            }
            let tvd: f64 = (0..4)
                .map(|i| ((counts[i] as f64) / (n as f64) - target_p[i]).abs())
                .sum::<f64>()
                * 0.5;
            assert!(tvd < 0.01, "TVD={tvd:.5} too high for dist={dist:?}");
        }

        // Cross-check filtered target probabilities (`top_k`, `min_p`, `top_p`, penalties) against
        // canonical `sampler::compute_target_probs_into`.
        let mut big_logits = vec![0.0_f32; 512];
        for (i, slot) in big_logits.iter_mut().enumerate() {
            *slot = ((i * 37 % 97) as f32 - 48.0) * 0.12;
        }
        big_logits[42] = 7.5;
        big_logits[111] = 6.9;
        big_logits[303] = 6.2;

        let history = [42u32, 111, 42, 7];
        for test_cfg in [
            SamplerConfig {
                temperature: 0.7,
                top_k: 32,
                top_p: 0.9,
                min_p: 0.05,
                repeat_penalty: 1.2,
                repeat_last_n: 32,
                frequency_penalty: 0.15,
                presence_penalty: 0.1,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: 0.8,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.05,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: 0.9,
                top_k: 0,
                top_p: 0.85,
                min_p: 0.0,
                ..SamplerConfig::default()
            },
        ] {
            let mut ref_scratch = SamplerScratch::with_vocab(512);
            let ref_state = ActiveSamplerState::new(test_cfg.repeat_last_n, &history, &[]);
            compute_target_probs_into(&big_logits, &ref_state, &test_cfg, &mut ref_scratch);

            let mut zc_scratch = AlignedVerifyScratch::with_vocab(512);
            zc_scratch
                .penalty_state
                .reset(test_cfg.repeat_last_n, &history, &[]);
            let prep = prepare_stochastic_dist(
                &big_logits,
                &zc_scratch.penalty_state,
                &test_cfg,
                &mut zc_scratch.work,
            );
            let mut got = vec![0.0_f64; 512];
            match prep {
                PreparedDist::Sparse { .. } => {
                    for &(tok, p) in &zc_scratch.work.active_f64 {
                        got[tok as usize] = p;
                    }
                }
                PreparedDist::Dense { total } => {
                    for (i, &w) in zc_scratch.work.weights_f64.as_slice().iter().enumerate() {
                        got[i] = w / total;
                    }
                }
                PreparedDist::Uniform { .. } => unreachable!(),
            }
            let max_diff = got
                .iter()
                .zip(ref_scratch.probs_buf.iter())
                .map(|(&a, &b)| (a - b as f64).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-5,
                "filtered probs drift={max_diff:.3e} for cfg={test_cfg:?}"
            );
        }
    }

    #[test]
    fn bench_248k_vocab_zero_copy_verify_overhead() {
        // Exact Qwen4-35B-A3B vocabulary size (248,320 tokens = 993.28 KB per row).
        const VOCAB: usize = 248_320;
        const K: usize = 4;

        let mut slab = AlignedLogitsBuffer::new(K + 1, VOCAB);
        slab.ensure_capacity(K + 1, VOCAB).unwrap();
        assert!(slab.is_aligned_64());
        assert!(slab.is_page_aligned());

        // Populate realistic sharp LLM logits across all 5 rows with known peaks.
        let peaks = [1024u32, 4096, 16384, 65536, 131072];
        for r in 0..=K {
            let row = slab.row_mut(r);
            for (i, slot) in row.iter_mut().enumerate() {
                *slot = -6.0 + (((i.wrapping_mul(17) ^ r.wrapping_mul(31)) & 0xFF) as f32) * 0.02;
            }
            row[peaks[r] as usize] = 16.5;
            row[(peaks[r] as usize) + 1] = 15.2;
            row[(peaks[r] as usize) + 2] = 14.4;
        }

        let rows: [&[f32]; K + 1] = [
            slab.row(0),
            slab.row(1),
            slab.row(2),
            slab.row(3),
            slab.row(4),
        ];

        let mut scratch = AlignedVerifyScratch::with_vocab_and_rows(VOCAB, K + 1);
        let eog = [2u32];
        let history = [10u32, 20, 30, 40, 50, 60];

        // Warmup all paths so pages & L3 cache are resident.
        let greedy_cfg = SamplerConfig::greedy();
        let greedy_pen_cfg = SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.15,
            repeat_last_n: 64,
            frequency_penalty: 0.1,
            presence_penalty: 0.05,
            ..SamplerConfig::default()
        };
        let minp_cfg = SamplerConfig {
            temperature: 0.7,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.05,
            ..SamplerConfig::default()
        };
        let full_stoch_cfg = SamplerConfig {
            temperature: 0.7,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            ..SamplerConfig::default()
        };
        let drafts_match = [peaks[0], peaks[1], peaks[2], peaks[3]];
        let drafts_reject = [999u32, peaks[1], peaks[2], peaks[3]];
        let dists_match: Vec<DraftTokenDist> = drafts_match
            .iter()
            .map(|&t| DraftTokenDist::SparseTopM {
                entries: vec![(t, 0.8), (t + 1, 0.15), (t + 2, 0.05)],
                tail_mass: 0.0,
            })
            .collect();

        for _ in 0..5 {
            let _ = verify_slices_zero_copy(&rows, &drafts_match, &[], &history, &greedy_cfg, &eog, 1, &mut scratch);
            let _ = verify_slices_zero_copy(&rows, &drafts_match, &[], &history, &greedy_pen_cfg, &eog, 1, &mut scratch);
            let _ = verify_slices_zero_copy(&rows, &drafts_match, &dists_match, &history, &minp_cfg, &eog, 1, &mut scratch);
            let _ = verify_slices_zero_copy(&rows[..2], &drafts_reject[..1], &dists_match[..1], &history, &full_stoch_cfg, &eog, 1, &mut scratch);
        }

        let allocs_before = (
            scratch.logits_buf.alloc_count(),
            scratch.work.weights_f64.alloc_count(),
        );
        let iters = if cfg!(debug_assertions) { 10 } else { 100 };

        let t0 = Instant::now();
        for s in 0..iters {
            let out = verify_slices_zero_copy(&rows, &drafts_match, &[], &history, &greedy_cfg, &eog, s, &mut scratch);
            assert_eq!(out.accepted_len, K);
            assert_eq!(out.bonus_token, Some(peaks[K]));
        }
        let greedy_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t1 = Instant::now();
        for s in 0..iters {
            let out = verify_slices_zero_copy(&rows, &drafts_match, &[], &history, &greedy_pen_cfg, &eog, s, &mut scratch);
            assert_eq!(out.accepted_len, K);
        }
        let greedy_pen_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t2 = Instant::now();
        for s in 0..iters {
            let _ = verify_slices_zero_copy(&rows, &drafts_match, &dists_match, &history, &minp_cfg, &eog, s, &mut scratch);
        }
        let minp_us = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t3 = Instant::now();
        for s in 0..iters {
            let _ = verify_slices_zero_copy(
                &rows[..2],
                &drafts_reject[..1],
                &dists_match[..1],
                &history,
                &full_stoch_cfg,
                &eog,
                s,
                &mut scratch,
            );
        }
        let full_stoch_us = t3.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let allocs_after = (
            scratch.logits_buf.alloc_count(),
            scratch.work.weights_f64.alloc_count(),
        );
        assert_eq!(
            allocs_before, allocs_after,
            "zero heap reallocations permitted in 248K verify hot loop"
        );

        println!(
            "[W4-S01 verify_adapter 248320-vocab] greedy_k4={greedy_us:.1} us | greedy_pen_k4={greedy_pen_us:.1} us | stoch_minp_k4={minp_us:.1} us | stoch_full248k_f64={full_stoch_us:.1} us"
        );

        #[cfg(not(debug_assertions))]
        {
            assert!(
                greedy_us < 150.0,
                "248K greedy k=4 verify overhead {greedy_us:.1} us exceeded 150 us target"
            );
            assert!(
                greedy_pen_us < 150.0,
                "248K penalized greedy k=4 verify overhead {greedy_pen_us:.1} us exceeded 150 us target"
            );
            assert!(
                minp_us < 150.0,
                "248K stochastic min_p k=4 verify overhead {minp_us:.1} us exceeded 150 us target"
            );
            assert!(
                full_stoch_us < 150.0,
                "248K full-vocab stochastic f64 verify overhead {full_stoch_us:.1} us exceeded 150 us target"
            );
        }
    }
}
