//! Asynchronous High-QD `IoRing` Batched MoE Expert I/O Engine, Reusable 4 KiB-Aligned
//! Slab Buffer Pool, Zero-Repack Foreground Fast Path, Async Background `OfloTile128`
//! Repack Worker, and Foreground-Yielding Predictive Layer `L+1` Prefetcher.
//!
//! Designed to eliminate the cold MoE expert I/O & on-critical-path CPU-repack bottleneck
//! on PCIe Gen 4/Gen 5 NVMe + DDR5 workstations across **any** MoE architecture
//! (DeepSeek-V4.1, DeepSeek-V3, Qwen 3/4 MoE, Mixtral/Mistral MoE, GLM-4.5/5 MoE) with
//! zero hardcoded model geometry:
//! - [`ExpertSlabBufferPool`]: size-bucketed freelist of 4 KiB page-aligned
//!   [`AlignedIoBuffer`]s eliminating repeated `VirtualAlloc` + demand-zero page faults on
//!   cold expert misses.
//! - [`AsyncExpertIoEngine::read_expert_batch_fg`]: submits ONE parallel high-QD `IoRing`
//!   batch read (`IoRingPriority::FgCritical`) for all missing `(gate, up, down)` slices
//!   across all `top_k` routed experts of the active layer, handling arbitrary unaligned
//!   GGUF tensor offsets via 4 KiB sector expansion + lead-pad slice extraction.
//! - **Zero-Repack Foreground Fast Path + [`BackgroundRepackQueue`]**: serves newly read
//!   cold slices immediately as [`WeightLayout::RawGguf`] (zero CPU repack stall on token
//!   decode) while asynchronously repacking to [`WeightLayout::Tile128SoA`] on a bounded,
//!   low-priority worker thread that upgrades DDR5 cache entries in-place and triggers
//!   `.oflo-slab` persistence via callback.
//! - **Non-blocking Predictive Layer `L+1` Prefetch (`enqueue_bg_prefetch`)**: bounded
//!   ring queue drained at [`IoRingPriority::BgWarm`] that pauses immediately whenever
//!   `fg_inflight > 0` so background lookahead never steals NVMe bandwidth from active
//!   decode misses.

use crate::startup::{DiscoveredGgufModel, GgufTensorMeta};
use oflo_bw::nvme_ioring::{IoRingConfig, IoRingPriority, DEFAULT_IORING_QUEUE_DEPTH};
use oflo_bw::{
    ioring_is_available, repack_raw_gguf_to_tile128, AlignedIoBuffer, IoRingDirectIoReader,
    OverlappedDirectIoReader,
};
use oflo_cpu::WeightLayout;
use oflo_tensor::{align_up_4k, DirectIoSpan, QuantFormat, TensorFileSpan, SECTOR_SIZE_4K};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Granularity used when minting new pooled 4 KiB-aligned DMA buffers so straddling and
/// non-straddling slices of the same MoE expert tensor share the exact same size bucket.
const SLAB_POOL_BUCKET_GRANULARITY: usize = 64 * 1024;
/// Maximum spans submitted per background prefetch sub-batch before re-checking
/// `fg_inflight > 0` so foreground decode misses preempt lookahead immediately.
const BG_PREFETCH_SUBBATCH_SPANS: usize = 4;

/// Active NVMe I/O backend selected by [`AsyncExpertIoEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertIoBackendKind {
    /// Windows 11 `IoRing` multi-shard registered-handle zero-bounce DirectIO (`QD=32..64`).
    Win11IoRing,
    /// Pre-Win11-22H2 pooled `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` DirectIO.
    WinOverlappedDirectIo,
    /// Portable lock-free positioned file I/O (`seek_read` / `read_at`) fallback.
    PositionedFileFallback,
}

impl ExpertIoBackendKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Win11IoRing => "Win11-IoRing-MultiShard",
            Self::WinOverlappedDirectIo => "Win32-Overlapped-DirectIO",
            Self::PositionedFileFallback => "Positioned-FileIO-Fallback",
        }
    }
}

/// Descriptor for one cold MoE expert tensor slice inside a GGUF shard.
///
/// Works identically for 3D stacked MoE tensors `(cols, rows, n_experts)` and packed 2D
/// grouped tensors `(cols, rows * n_slices)` across any model architecture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertSliceSpan {
    pub tensor_name: String,
    pub expert_id: usize,
    pub shard_idx: usize,
    pub abs_offset: u64,
    pub exact_len: usize,
    pub rows: usize,
    pub cols: usize,
    pub quant: QuantFormat,
}

impl ExpertSliceSpan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tensor_name: impl Into<String>,
        expert_id: usize,
        shard_idx: usize,
        abs_offset: u64,
        exact_len: usize,
        rows: usize,
        cols: usize,
        quant: QuantFormat,
    ) -> Self {
        Self {
            tensor_name: tensor_name.into(),
            expert_id,
            shard_idx,
            abs_offset,
            exact_len,
            rows,
            cols,
            quant,
        }
    }

    /// Expands this arbitrary byte-offset slice into the minimal 4 KiB-aligned
    /// [`DirectIoSpan`] with `lead_pad` (`0..4095`) and `exact_len`.
    #[inline]
    pub const fn to_direct_io_span(&self) -> DirectIoSpan {
        TensorFileSpan::new(self.shard_idx as u16, self.abs_offset, self.exact_len as u64)
            .to_direct_io_span()
    }

    /// True when this slice can be losslessly repacked from `RawGguf` to single-copy
    /// `OfloTile128` SoA (`0 ULP`, `0.0%` bloat on 32-row aligned matrices).
    #[inline]
    pub const fn supports_tile128_repack(&self) -> bool {
        let tk = self.quant.tile128_k() as usize;
        self.quant.supports_tile128()
            && tk > 0
            && self.cols.is_multiple_of(tk)
            && self.rows > 0
            && self.exact_len > 0
    }

    /// Canonical DDR5 expert cache key `(tensor_name, expert_id)`.
    #[inline]
    pub fn cache_key(&self) -> (String, usize) {
        (self.tensor_name.clone(), self.expert_id)
    }
}

/// Builds an [`ExpertSliceSpan`] from GGUF shard/tensor metadata using exact quantization
/// block byte math (`shard_data_offset + meta.rel_offset + expert_id * slice_bytes`).
pub fn build_expert_slice_span(
    tensor_name: impl Into<String>,
    meta: &GgufTensorMeta,
    shard_data_offset: u64,
    expert_id: usize,
    rows: usize,
    quant: QuantFormat,
) -> Result<ExpertSliceSpan, String> {
    let name = tensor_name.into();
    let cols = meta.dims.first().copied().unwrap_or(0) as usize;
    let qk = quant.block_elems() as usize;
    if qk == 0 || !cols.is_multiple_of(qk) {
        return Err(format!(
            "MoE tensor '{name}' cols={cols} not divisible by {quant:?} block_elems={qk}"
        ));
    }
    let row_bytes = (cols / qk)
        .checked_mul(quant.block_bytes() as usize)
        .ok_or_else(|| format!("row_bytes overflow for MoE tensor '{name}'"))?;
    let slice_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("slice_bytes overflow for MoE tensor '{name}'"))?;
    let rel_byte_off = (expert_id as u64)
        .checked_mul(slice_bytes as u64)
        .ok_or_else(|| format!("expert byte offset overflow for '{name}' expert {expert_id}"))?;
    let abs_offset = shard_data_offset
        .checked_add(meta.rel_offset)
        .and_then(|v| v.checked_add(rel_byte_off))
        .ok_or_else(|| format!("absolute shard offset overflow for '{name}' expert {expert_id}"))?;

    Ok(ExpertSliceSpan {
        tensor_name: name,
        expert_id,
        shard_idx: meta.shard_idx,
        abs_offset,
        exact_len: slice_bytes,
        rows,
        cols,
        quant,
    })
}

/// Exact payload returned by [`AsyncExpertIoEngine::read_expert_batch_fg`] and background
/// layer-ahead prefetch completions.
#[derive(Debug, Clone)]
pub struct LoadedExpertRaw {
    pub span: ExpertSliceSpan,
    pub bytes: Arc<Vec<u8>>,
    pub layout: WeightLayout,
    pub dma_bytes_read: usize,
    pub repack_enqueued: bool,
}

impl LoadedExpertRaw {
    /// Converts into the `(Arc<Vec<u8>>, rows, cols, quant, layout)` tuple matching
    /// `GgufWeightStore::MatrixBytesEntry`.
    #[inline]
    pub fn into_matrix_bytes_entry(self) -> (Arc<Vec<u8>>, usize, usize, QuantFormat, WeightLayout) {
        (
            self.bytes,
            self.span.rows,
            self.span.cols,
            self.span.quant,
            self.layout,
        )
    }
}

/// Lock-free atomic observability counters for async MoE expert I/O & background repacking.
#[derive(Debug, Default)]
pub struct ExpertIoTelemetry {
    pub fg_ioring_batches: AtomicU64,
    pub fg_ioring_bytes: AtomicU64,
    pub bg_prefetch_bytes: AtomicU64,
    pub zero_repack_fast_serves: AtomicU64,
    pub bg_repack_completed: AtomicU64,
    pub slab_pool_reuses: AtomicU64,
    pub fallback_pread_bytes: AtomicU64,
}

/// Point-in-time copy of [`ExpertIoTelemetry`] suitable for metrics, logs, and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertIoTelemetrySnapshot {
    pub fg_ioring_batches: u64,
    pub fg_ioring_bytes: u64,
    pub bg_prefetch_bytes: u64,
    pub zero_repack_fast_serves: u64,
    pub bg_repack_completed: u64,
    pub slab_pool_reuses: u64,
    pub fallback_pread_bytes: u64,
}

impl ExpertIoTelemetry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&self) -> ExpertIoTelemetrySnapshot {
        ExpertIoTelemetrySnapshot {
            fg_ioring_batches: self.fg_ioring_batches.load(Ordering::Relaxed),
            fg_ioring_bytes: self.fg_ioring_bytes.load(Ordering::Relaxed),
            bg_prefetch_bytes: self.bg_prefetch_bytes.load(Ordering::Relaxed),
            zero_repack_fast_serves: self.zero_repack_fast_serves.load(Ordering::Relaxed),
            bg_repack_completed: self.bg_repack_completed.load(Ordering::Relaxed),
            slab_pool_reuses: self.slab_pool_reuses.load(Ordering::Relaxed),
            fallback_pread_bytes: self.fallback_pread_bytes.load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        self.fg_ioring_batches.store(0, Ordering::Relaxed);
        self.fg_ioring_bytes.store(0, Ordering::Relaxed);
        self.bg_prefetch_bytes.store(0, Ordering::Relaxed);
        self.zero_repack_fast_serves.store(0, Ordering::Relaxed);
        self.bg_repack_completed.store(0, Ordering::Relaxed);
        self.slab_pool_reuses.store(0, Ordering::Relaxed);
        self.fallback_pread_bytes.store(0, Ordering::Relaxed);
    }
}

/// Configuration for [`AsyncExpertIoEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertIoConfig {
    /// Target NVMe DirectIO queue depth (`1..=64`, default `64`).
    pub queue_depth: usize,
    /// Maximum resident bytes retained inside [`ExpertSlabBufferPool`] (default 256 MiB).
    pub max_pool_bytes: usize,
    /// Maximum number of 4 KiB-aligned buffers retained inside [`ExpertSlabBufferPool`].
    pub max_pool_buffers: usize,
    /// Bounded queue depth for [`BackgroundRepackQueue`].
    pub repack_queue_capacity: usize,
    /// Bounded ring queue depth for predictive layer `L+1` background prefetch batches.
    pub prefetch_queue_capacity: usize,
    /// Enable off-critical-path background `RawGguf -> Tile128SoA` repacking.
    pub enable_bg_repack: bool,
    /// Enable foreground-yielding background predictive layer prefetch worker.
    pub enable_bg_prefetch: bool,
    /// Prefer Windows 11 `IoRing` over `OverlappedDirectIoReader` when available.
    pub prefer_ioring: bool,
    /// Force positioned file read fallback (primarily for deterministic fallback testing).
    pub force_fallback_pread: bool,
}

impl Default for ExpertIoConfig {
    fn default() -> Self {
        Self {
            queue_depth: DEFAULT_IORING_QUEUE_DEPTH,
            max_pool_bytes: 256 * 1024 * 1024,
            max_pool_buffers: 128,
            repack_queue_capacity: 256,
            prefetch_queue_capacity: 128,
            enable_bg_repack: true,
            enable_bg_prefetch: true,
            prefer_ioring: true,
            force_fallback_pread: false,
        }
    }
}

// ============================================================================
// Reusable 4 KiB-Aligned Expert Slab Buffer Pool
// ============================================================================

#[inline]
const fn round_up_slab_bucket(min_bytes: usize) -> usize {
    let min_4k = align_up_4k(min_bytes as u64) as usize;
    let clamped = if min_4k < SECTOR_SIZE_4K as usize {
        SECTOR_SIZE_4K as usize
    } else {
        min_4k
    };
    let gran = SLAB_POOL_BUCKET_GRANULARITY;
    clamped.div_ceil(gran).saturating_mul(gran)
}

#[derive(Default)]
struct SlabPoolInner {
    buckets: BTreeMap<usize, Vec<AlignedIoBuffer>>,
    total_pooled_bytes: usize,
    total_pooled_count: usize,
}

/// Reusable 4 KiB page-aligned buffer freelist for cold MoE expert DirectIO reads.
///
/// Eliminates repeated multi-MiB `VirtualAlloc`/`VirtualFree` syscalls and Windows
/// demand-zero virtual-memory page faults on every cold expert cache miss while keeping
/// resident scratch memory strictly bounded.
pub struct ExpertSlabBufferPool {
    max_pool_bytes: usize,
    max_pool_buffers: usize,
    inner: Mutex<SlabPoolInner>,
    reuses: AtomicU64,
    allocs: AtomicU64,
    telemetry: Option<Arc<ExpertIoTelemetry>>,
}

impl ExpertSlabBufferPool {
    /// Creates a bounded reusable 4 KiB-aligned slab buffer pool.
    pub fn new(max_pool_bytes: usize, max_pool_buffers: usize) -> Arc<Self> {
        Arc::new(Self {
            max_pool_bytes,
            max_pool_buffers,
            inner: Mutex::new(SlabPoolInner::default()),
            reuses: AtomicU64::new(0),
            allocs: AtomicU64::new(0),
            telemetry: None,
        })
    }

    /// Creates a pool wired directly into [`ExpertIoTelemetry::slab_pool_reuses`].
    pub fn with_telemetry(
        max_pool_bytes: usize,
        max_pool_buffers: usize,
        telemetry: Arc<ExpertIoTelemetry>,
    ) -> Arc<Self> {
        Arc::new(Self {
            max_pool_bytes,
            max_pool_buffers,
            inner: Mutex::new(SlabPoolInner::default()),
            reuses: AtomicU64::new(0),
            allocs: AtomicU64::new(0),
            telemetry: Some(telemetry),
        })
    }

    /// Acquires a 4 KiB-aligned buffer of at least `min_bytes` (reusing a pre-faulted
    /// pooled buffer when available, allocating fresh outside the lock otherwise).
    pub fn acquire(self: &Arc<Self>, min_bytes: usize) -> Result<PooledSlabBuffer, String> {
        let need = align_up_4k(min_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
        let max_acceptable = need
            .saturating_add(need / 2)
            .max(need.saturating_add(256 * 1024));

        let reused = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut found_key = None;
            for (&cap, list) in guard.buckets.range(need..=max_acceptable) {
                if !list.is_empty() {
                    found_key = Some(cap);
                    break;
                }
            }
            if let Some(key) = found_key {
                let mut remove_bucket = false;
                let buf = guard.buckets.get_mut(&key).and_then(|list| {
                    let b = list.pop();
                    remove_bucket = list.is_empty();
                    b
                });
                if remove_bucket {
                    guard.buckets.remove(&key);
                }
                if let Some(b) = buf {
                    guard.total_pooled_bytes = guard.total_pooled_bytes.saturating_sub(b.len());
                    guard.total_pooled_count = guard.total_pooled_count.saturating_sub(1);
                    Some(b)
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some(buf) = reused {
            self.reuses.fetch_add(1, Ordering::Relaxed);
            if let Some(ref tel) = self.telemetry {
                tel.slab_pool_reuses.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(PooledSlabBuffer {
                pool: Arc::clone(self),
                buf: Some(buf),
            });
        }

        let alloc_bytes = round_up_slab_bucket(need);
        let buf = AlignedIoBuffer::alloc_4k(alloc_bytes)
            .map_err(|e| format!("ExpertSlabBufferPool::alloc_4k({alloc_bytes}): {e}"))?;
        self.allocs.fetch_add(1, Ordering::Relaxed);
        Ok(PooledSlabBuffer {
            pool: Arc::clone(self),
            buf: Some(buf),
        })
    }

    /// Acquires one 4 KiB-aligned pooled buffer for each requested minimum byte size.
    pub fn acquire_batch(
        self: &Arc<Self>,
        min_sizes: &[usize],
    ) -> Result<Vec<PooledSlabBuffer>, String> {
        let mut out = Vec::with_capacity(min_sizes.len());
        for &sz in min_sizes {
            out.push(self.acquire(sz)?);
        }
        Ok(out)
    }

    /// Pre-allocates and faults `count` 4 KiB-aligned buffers of size `min_bytes` into the
    /// freelist so the very first cold decode miss avoids OS page-fault latency.
    pub fn prewarm(self: &Arc<Self>, count: usize, min_bytes: usize) -> Result<usize, String> {
        let bucket_bytes = round_up_slab_bucket(min_bytes);
        let mut warmed = 0usize;
        for _ in 0..count {
            let fits = {
                let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                g.total_pooled_count < self.max_pool_buffers
                    && g.total_pooled_bytes.saturating_add(bucket_bytes) <= self.max_pool_bytes
            };
            if !fits {
                break;
            }
            let buf = AlignedIoBuffer::alloc_4k(bucket_bytes)
                .map_err(|e| format!("ExpertSlabBufferPool::prewarm({bucket_bytes}): {e}"))?;
            self.allocs.fetch_add(1, Ordering::Relaxed);
            self.return_buffer(buf);
            warmed += 1;
        }
        Ok(warmed)
    }

    /// Returns a raw [`AlignedIoBuffer`] to the pool (or drops it outside the lock if the
    /// pool capacity cap would be exceeded).
    pub fn return_buffer(&self, buf: AlignedIoBuffer) {
        let blen = buf.len();
        if blen == 0 || blen > self.max_pool_bytes || self.max_pool_buffers == 0 {
            return;
        }
        let mut overflow = None;
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.total_pooled_count < self.max_pool_buffers
                && guard.total_pooled_bytes.saturating_add(blen) <= self.max_pool_bytes
            {
                guard.total_pooled_bytes = guard.total_pooled_bytes.saturating_add(blen);
                guard.total_pooled_count += 1;
                guard.buckets.entry(blen).or_default().push(buf);
            } else {
                overflow = Some(buf);
            }
        }
        drop(overflow);
    }

    /// Releases all currently cached buffers back to the OS.
    pub fn clear(&self) {
        let drained = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.total_pooled_bytes = 0;
            guard.total_pooled_count = 0;
            std::mem::take(&mut guard.buckets)
        };
        drop(drained);
    }

    #[inline]
    pub fn pooled_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_pooled_bytes
    }

    #[inline]
    pub fn pooled_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_pooled_count
    }

    #[inline]
    pub fn reuse_count(&self) -> u64 {
        self.reuses.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn alloc_count(&self) -> u64 {
        self.allocs.load(Ordering::Relaxed)
    }
}

/// RAII handle owning a 4 KiB-aligned buffer checked out from [`ExpertSlabBufferPool`].
/// Automatically returns the buffer to the pool on [`Drop`].
pub struct PooledSlabBuffer {
    pool: Arc<ExpertSlabBufferPool>,
    buf: Option<AlignedIoBuffer>,
}

impl PooledSlabBuffer {
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.as_ref().map_or(0, AlignedIoBuffer::len)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.buf
            .as_ref()
            .map_or(std::ptr::null(), AlignedIoBuffer::as_ptr)
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.buf.as_ref().map_or(&[], AlignedIoBuffer::as_slice)
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buf
            .as_mut()
            .map_or(&mut [], AlignedIoBuffer::as_mut_slice)
    }

    /// Returns the exact logical unpadded byte sub-slice `[lead_pad .. lead_pad + exact_len]`.
    pub fn logical_slice(&self, lead_pad: usize, exact_len: usize) -> Result<&[u8], String> {
        let end = lead_pad
            .checked_add(exact_len)
            .ok_or_else(|| format!("logical slice overflow: lead_pad={lead_pad} len={exact_len}"))?;
        let slice = self.as_slice();
        if end > slice.len() {
            return Err(format!(
                "logical slice [{lead_pad}..{end}] exceeds pooled slab len {}",
                slice.len()
            ));
        }
        Ok(&slice[lead_pad..end])
    }

    /// Copies the exact logical byte range `[lead_pad .. lead_pad + exact_len]` into a
    /// freshly sized `Vec<u8>` without redundant zero-initialization before copy.
    pub fn extract_exact_vec(&self, lead_pad: usize, exact_len: usize) -> Result<Vec<u8>, String> {
        Ok(self.logical_slice(lead_pad, exact_len)?.to_vec())
    }

    /// Detaches the underlying [`AlignedIoBuffer`] (caller is responsible for returning it
    /// via [`ExpertSlabBufferPool::return_buffer`]).
    fn into_raw(mut self) -> Option<AlignedIoBuffer> {
        self.buf.take()
    }
}

impl Drop for PooledSlabBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.return_buffer(buf);
        }
    }
}

/// RAII guard ensuring raw [`AlignedIoBuffer`]s temporarily extracted for contiguous
/// `OverlappedDirectIoReader` batch slices are always returned to [`ExpertSlabBufferPool`].
struct RawBufferReturnGuard<'a> {
    pool: &'a ExpertSlabBufferPool,
    bufs: Vec<AlignedIoBuffer>,
}

impl Drop for RawBufferReturnGuard<'_> {
    fn drop(&mut self) {
        for buf in self.bufs.drain(..) {
            self.pool.return_buffer(buf);
        }
    }
}

// ============================================================================
// Foreground Priority Gate (Zero-Starvation Coordination)
// ============================================================================

struct FgPriorityGate {
    inflight: AtomicUsize,
    shutdown: AtomicBool,
    idle_mu: Mutex<()>,
    idle_cv: Condvar,
}

impl FgPriorityGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inflight: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            idle_mu: Mutex::new(()),
            idle_cv: Condvar::new(),
        })
    }

    #[inline]
    fn is_fg_active(&self) -> bool {
        self.inflight.load(Ordering::Acquire) > 0
    }

    #[inline]
    fn inflight_count(&self) -> usize {
        self.inflight.load(Ordering::Acquire)
    }

    fn wait_until_fg_idle(&self) {
        if !self.is_fg_active() || self.shutdown.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self.idle_mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.inflight.load(Ordering::Acquire) > 0 && !self.shutdown.load(Ordering::Acquire) {
            guard = self.idle_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn signal_shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        let _guard = self.idle_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.idle_cv.notify_all();
    }
}

/// RAII scope marking an active foreground decode miss so background prefetch pauses
/// immediately for the entire duration of the foreground batch.
pub struct FgInflightGuard {
    gate: Arc<FgPriorityGate>,
}

impl FgInflightGuard {
    fn enter(gate: &Arc<FgPriorityGate>) -> Self {
        gate.inflight.fetch_add(1, Ordering::AcqRel);
        Self {
            gate: Arc::clone(gate),
        }
    }
}

impl Drop for FgInflightGuard {
    fn drop(&mut self) {
        if self.gate.inflight.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = self.gate.idle_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.gate.idle_cv.notify_all();
        }
    }
}

// ============================================================================
// Low-Priority Bounded Background `OfloTile128` Repack Queue
// ============================================================================

/// Pending background `RawGguf -> Tile128SoA` repack job.
#[derive(Debug, Clone)]
pub struct RepackJob {
    pub tensor_name: String,
    pub expert_id: usize,
    pub rows: usize,
    pub cols: usize,
    pub quant: QuantFormat,
    pub raw_bytes: Arc<Vec<u8>>,
}

/// Repacked `Tile128SoA` payload delivered to the caller's DDR5 cache upgrade & `.oflo-slab`
/// persistence callback once background repacking completes.
#[derive(Debug, Clone)]
pub struct RepackedExpertReady {
    pub tensor_name: String,
    pub expert_id: usize,
    pub rows: usize,
    pub cols: usize,
    pub quant: QuantFormat,
    pub bytes: Arc<Vec<u8>>,
    pub layout: WeightLayout,
}

/// Callback invoked on the background repack worker thread to upgrade a cached DDR5 expert
/// entry from `RawGguf` to `Tile128SoA` in-place and enqueue `.oflo-slab` disk persistence.
pub type RepackUpgradeCallback = Arc<dyn Fn(RepackedExpertReady) + Send + Sync + 'static>;

/// Callback invoked when a background layer-ahead prefetch batch completes.
pub type PrefetchReadyCallback = Arc<dyn Fn(Vec<LoadedExpertRaw>) + Send + Sync + 'static>;

struct RepackQueueState {
    queue: VecDeque<RepackJob>,
    in_flight: HashSet<(String, usize)>,
    active_workers: usize,
    shutdown: bool,
}

struct RepackQueueShared {
    capacity: usize,
    state: Mutex<RepackQueueState>,
    work_cv: Condvar,
    idle_cv: Condvar,
    callback: RwLock<Option<RepackUpgradeCallback>>,
    telemetry: Arc<ExpertIoTelemetry>,
    fg_gate: Arc<FgPriorityGate>,
}

/// Bounded, low-priority background worker repacking newly loaded `RawGguf` cold expert
/// slices into single-copy `OfloTile128` SoA off the token decode critical path.
pub struct BackgroundRepackQueue {
    shared: Arc<RepackQueueShared>,
    worker: Option<JoinHandle<()>>,
}

impl BackgroundRepackQueue {
    fn spawn(
        capacity: usize,
        telemetry: Arc<ExpertIoTelemetry>,
        fg_gate: Arc<FgPriorityGate>,
        callback: Option<RepackUpgradeCallback>,
    ) -> Self {
        let cap = capacity.max(1);
        let shared = Arc::new(RepackQueueShared {
            capacity: cap,
            state: Mutex::new(RepackQueueState {
                queue: VecDeque::with_capacity(cap.min(256)),
                in_flight: HashSet::with_capacity(cap.min(256)),
                active_workers: 0,
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            idle_cv: Condvar::new(),
            callback: RwLock::new(callback),
            telemetry,
            fg_gate,
        });

        let bg = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("oflo-bg-repack".into())
            .spawn(move || {
                lower_current_thread_priority();
                repack_worker_loop(&bg);
            })
            .ok();

        Self { shared, worker }
    }

    /// Creates a standalone [`BackgroundRepackQueue`] (useful for unit tests or custom wiring).
    pub fn new(
        capacity: usize,
        telemetry: Arc<ExpertIoTelemetry>,
        callback: Option<RepackUpgradeCallback>,
    ) -> Self {
        Self::spawn(capacity, telemetry, FgPriorityGate::new(), callback)
    }

    /// Installs or replaces the DDR5 cache upgrade / `.oflo-slab` persistence callback.
    pub fn set_upgrade_callback(&self, callback: Option<RepackUpgradeCallback>) {
        *self
            .shared
            .callback
            .write()
            .unwrap_or_else(|e| e.into_inner()) = callback;
    }

    /// Non-blocking enqueue of a `RawGguf -> Tile128SoA` repack job.
    ///
    /// Returns `true` if queued, or `false` if already in-flight, unsupported, full, or shut down.
    pub fn try_enqueue(&self, job: RepackJob) -> bool {
        let tk = job.quant.tile128_k() as usize;
        if !job.quant.supports_tile128()
            || tk == 0
            || !job.cols.is_multiple_of(tk)
            || job.rows == 0
            || job.raw_bytes.is_empty()
        {
            return false;
        }
        let key = (job.tensor_name.clone(), job.expert_id);
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.shutdown || st.queue.len() >= self.shared.capacity || st.in_flight.contains(&key) {
            return false;
        }
        st.in_flight.insert(key);
        st.queue.push_back(job);
        self.shared.work_cv.notify_one();
        true
    }

    /// Number of jobs currently queued or actively being repacked.
    #[inline]
    pub fn pending_count(&self) -> usize {
        let st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        st.queue.len() + st.active_workers
    }

    /// Waits up to `timeout` until all currently queued repack jobs complete.
    pub fn drain_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while !st.queue.is_empty() || st.active_workers > 0 {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            let (guard, res) = self
                .shared
                .idle_cv
                .wait_timeout(st, rem)
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
            if res.timed_out() && (!st.queue.is_empty() || st.active_workers > 0) {
                return false;
            }
        }
        true
    }
}

impl Drop for BackgroundRepackQueue {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.queue.clear();
            st.in_flight.clear();
            self.shared.work_cv.notify_all();
            self.shared.idle_cv.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn repack_worker_loop(shared: &RepackQueueShared) {
    loop {
        let job = {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.queue.is_empty() && !st.shutdown {
                st = shared.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.shutdown {
                return;
            }
            let Some(j) = st.queue.pop_front() else {
                continue;
            };
            st.active_workers += 1;
            j
        };

        // Briefly yield CPU/DDR5 bandwidth if a foreground NVMe miss is actively landing.
        if shared.fg_gate.is_fg_active() {
            thread::yield_now();
        }

        if let Ok(repacked) =
            repack_raw_gguf_to_tile128(&job.raw_bytes, job.rows, job.cols, job.quant)
        {
            shared
                .telemetry
                .bg_repack_completed
                .fetch_add(1, Ordering::Relaxed);
            let cb = shared
                .callback
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(cb) = cb {
                cb(RepackedExpertReady {
                    tensor_name: job.tensor_name.clone(),
                    expert_id: job.expert_id,
                    rows: job.rows,
                    cols: job.cols,
                    quant: job.quant,
                    bytes: Arc::new(repacked),
                    layout: WeightLayout::Tile128SoA,
                });
            }
        }

        {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.in_flight.remove(&(job.tensor_name, job.expert_id));
            st.active_workers = st.active_workers.saturating_sub(1);
            if st.queue.is_empty() && st.active_workers == 0 {
                shared.idle_cv.notify_all();
            }
        }
    }
}

// ============================================================================
// Multi-Shard Backend Core & Predictive Layer `L+1` Prefetch Worker
// ============================================================================

/// Raw read outcome per span: `(exact logical slice bytes, aligned DMA bytes transferred)`.
type RawBatchItem = (Arc<Vec<u8>>, usize);

enum ExpertIoBackend {
    IoRingMulti(IoRingDirectIoReader),
    OverlappedPerShard(Vec<OverlappedDirectIoReader>),
    PositionedFallback,
}

struct SharedIoCore {
    backend: ExpertIoBackend,
    fallback_files: Vec<File>,
    shard_count: usize,
    slab_pool: Arc<ExpertSlabBufferPool>,
    telemetry: Arc<ExpertIoTelemetry>,
    fg_gate: Arc<FgPriorityGate>,
    config: ExpertIoConfig,
}

impl SharedIoCore {
    fn backend_kind(&self) -> ExpertIoBackendKind {
        match &self.backend {
            ExpertIoBackend::IoRingMulti(_) => ExpertIoBackendKind::Win11IoRing,
            ExpertIoBackend::OverlappedPerShard(_) => ExpertIoBackendKind::WinOverlappedDirectIo,
            ExpertIoBackend::PositionedFallback => ExpertIoBackendKind::PositionedFileFallback,
        }
    }

    fn validate_spans(&self, spans: &[ExpertSliceSpan]) -> Result<(), String> {
        for (i, sp) in spans.iter().enumerate() {
            if sp.shard_idx >= self.shard_count || sp.shard_idx > u16::MAX as usize {
                return Err(format!(
                    "span[{i}] ('{}' expert {}) invalid shard_idx {} (shard_count={})",
                    sp.tensor_name, sp.expert_id, sp.shard_idx, self.shard_count
                ));
            }
            if sp.abs_offset.checked_add(sp.exact_len as u64).is_none() {
                return Err(format!(
                    "span[{i}] ('{}' expert {}) offset overflow: {} + {}",
                    sp.tensor_name, sp.expert_id, sp.abs_offset, sp.exact_len
                ));
            }
        }
        Ok(())
    }

    /// Executes a single batched read across arbitrary shards & unaligned offsets using the
    /// active DirectIO backend (falling back cleanly to positioned reads if needed).
    fn execute_batch_read(
        &self,
        spans: &[ExpertSliceSpan],
        priority: IoRingPriority,
    ) -> Result<Vec<RawBatchItem>, String> {
        self.validate_spans(spans)?;
        if spans.is_empty() {
            return Ok(Vec::new());
        }

        // Partition non-empty spans so 0-byte edge cases never submit empty DirectIO ops.
        let mut non_empty_indices = Vec::with_capacity(spans.len());
        let mut dio_spans = Vec::with_capacity(spans.len());
        let mut min_sizes = Vec::with_capacity(spans.len());
        for (idx, sp) in spans.iter().enumerate() {
            if sp.exact_len > 0 {
                let dio = sp.to_direct_io_span();
                non_empty_indices.push(idx);
                min_sizes.push(dio.aligned_len as usize);
                dio_spans.push(dio);
            }
        }

        if non_empty_indices.is_empty() {
            return Ok(vec![(Arc::new(Vec::new()), 0); spans.len()]);
        }

        let extracted = match &self.backend {
            ExpertIoBackend::IoRingMulti(ring) => {
                match self.read_via_ioring(ring, spans, &non_empty_indices, &dio_spans, &min_sizes, priority) {
                    Ok(res) => res,
                    Err(_) => self.read_via_positioned_fallback(spans, &non_empty_indices, priority)?,
                }
            }
            ExpertIoBackend::OverlappedPerShard(readers) => {
                match self.read_via_overlapped(readers, spans, &non_empty_indices, &dio_spans, &min_sizes, priority) {
                    Ok(res) => res,
                    Err(_) => self.read_via_positioned_fallback(spans, &non_empty_indices, priority)?,
                }
            }
            ExpertIoBackend::PositionedFallback => {
                self.read_via_positioned_fallback(spans, &non_empty_indices, priority)?
            }
        };

        let mut results = vec![(Arc::new(Vec::new()), 0usize); spans.len()];
        for (&orig_idx, item) in non_empty_indices.iter().zip(extracted) {
            results[orig_idx] = item;
        }
        Ok(results)
    }

    fn read_via_ioring(
        &self,
        ring: &IoRingDirectIoReader,
        spans: &[ExpertSliceSpan],
        non_empty_indices: &[usize],
        dio_spans: &[DirectIoSpan],
        min_sizes: &[usize],
        priority: IoRingPriority,
    ) -> Result<Vec<RawBatchItem>, String> {
        let mut pooled_bufs = self.slab_pool.acquire_batch(min_sizes)?;
        let mut dst_slices: Vec<&mut [u8]> = pooled_bufs
            .iter_mut()
            .zip(dio_spans.iter())
            .map(|(buf, dio)| &mut buf.as_mut_slice()[..dio.aligned_len as usize])
            .collect();

        let bytes_read = ring
            .read_spans_into_slices_with_priority(dio_spans, &mut dst_slices, priority)
            .map_err(|e| format!("IoRing batched read failed: {e}"))?;
        drop(dst_slices);

        let mut total_dma_bytes = 0u64;
        let mut out = Vec::with_capacity(non_empty_indices.len());
        for (((&orig_idx, dio), buf), &n) in non_empty_indices
            .iter()
            .zip(dio_spans.iter())
            .zip(pooled_bufs.iter())
            .zip(bytes_read.iter())
        {
            let sp = &spans[orig_idx];
            let lead = dio.lead_pad as usize;
            let need_end = lead + sp.exact_len;
            if n < need_end {
                return Err(format!(
                    "short IoRing read for '{}' expert {}: got {n} B, needed >= {need_end} B",
                    sp.tensor_name, sp.expert_id
                ));
            }
            let exact = buf.extract_exact_vec(lead, sp.exact_len)?;
            total_dma_bytes = total_dma_bytes.saturating_add(n as u64);
            out.push((Arc::new(exact), n));
        }

        match priority {
            IoRingPriority::FgCritical => {
                self.telemetry
                    .fg_ioring_batches
                    .fetch_add(1, Ordering::Relaxed);
                self.telemetry
                    .fg_ioring_bytes
                    .fetch_add(total_dma_bytes, Ordering::Relaxed);
            }
            IoRingPriority::BgWarm => {
                self.telemetry
                    .bg_prefetch_bytes
                    .fetch_add(total_dma_bytes, Ordering::Relaxed);
            }
        }
        Ok(out)
    }

    fn read_via_overlapped(
        &self,
        readers: &[OverlappedDirectIoReader],
        spans: &[ExpertSliceSpan],
        non_empty_indices: &[usize],
        dio_spans: &[DirectIoSpan],
        min_sizes: &[usize],
        priority: IoRingPriority,
    ) -> Result<Vec<RawBatchItem>, String> {
        let mut by_shard: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (local_i, &orig_idx) in non_empty_indices.iter().enumerate() {
            by_shard
                .entry(spans[orig_idx].shard_idx)
                .or_default()
                .push(local_i);
        }

        let mut out: Vec<Option<(Arc<Vec<u8>>, usize)>> = vec![None; non_empty_indices.len()];
        let mut total_dma_bytes = 0u64;

        for (shard_idx, local_indices) in by_shard {
            if priority == IoRingPriority::BgWarm && self.fg_gate.is_fg_active() {
                self.fg_gate.wait_until_fg_idle();
            }
            let reader = readers
                .get(shard_idx)
                .ok_or_else(|| format!("missing OverlappedDirectIoReader for shard {shard_idx}"))?;

            let mut shard_dios = Vec::with_capacity(local_indices.len());
            let mut raw_bufs = Vec::with_capacity(local_indices.len());
            for &li in &local_indices {
                shard_dios.push(dio_spans[li]);
                let pooled = self.slab_pool.acquire(min_sizes[li])?;
                let raw = pooled
                    .into_raw()
                    .ok_or_else(|| "missing pooled AlignedIoBuffer".to_string())?;
                raw_bufs.push(raw);
            }

            let mut guard = RawBufferReturnGuard {
                pool: &self.slab_pool,
                bufs: raw_bufs,
            };
            let mut bytes_read = vec![0usize; shard_dios.len()];
            reader
                .read_spans_batch_into(&shard_dios, &mut guard.bufs, &mut bytes_read)
                .map_err(|e| format!("OverlappedDirectIoReader shard {shard_idx} failed: {e}"))?;

            for (((&li, dio), buf), &n) in local_indices
                .iter()
                .zip(shard_dios.iter())
                .zip(guard.bufs.iter())
                .zip(bytes_read.iter())
            {
                let sp = &spans[non_empty_indices[li]];
                let lead = dio.lead_pad as usize;
                let need_end = lead + sp.exact_len;
                if n < need_end {
                    return Err(format!(
                        "short Overlapped read for '{}' expert {}: got {n} B, needed >= {need_end} B",
                        sp.tensor_name, sp.expert_id
                    ));
                }
                let exact = buf.as_slice()[lead..need_end].to_vec();
                total_dma_bytes = total_dma_bytes.saturating_add(n as u64);
                out[li] = Some((Arc::new(exact), n));
            }
        }

        match priority {
            IoRingPriority::FgCritical => {
                self.telemetry
                    .fg_ioring_batches
                    .fetch_add(1, Ordering::Relaxed);
                self.telemetry
                    .fg_ioring_bytes
                    .fetch_add(total_dma_bytes, Ordering::Relaxed);
            }
            IoRingPriority::BgWarm => {
                self.telemetry
                    .bg_prefetch_bytes
                    .fetch_add(total_dma_bytes, Ordering::Relaxed);
            }
        }

        out.into_iter()
            .map(|opt| opt.ok_or_else(|| "missing overlapped batch entry".to_string()))
            .collect()
    }

    fn read_via_positioned_fallback(
        &self,
        spans: &[ExpertSliceSpan],
        non_empty_indices: &[usize],
        priority: IoRingPriority,
    ) -> Result<Vec<RawBatchItem>, String> {
        let mut total_bytes = 0u64;
        let mut out = Vec::with_capacity(non_empty_indices.len());
        for &orig_idx in non_empty_indices {
            let sp = &spans[orig_idx];
            let file = self
                .fallback_files
                .get(sp.shard_idx)
                .ok_or_else(|| format!("missing fallback shard handle {}", sp.shard_idx))?;
            // Reuse a pooled pre-faulted buffer as the positioned-read scratch to avoid
            // allocating & zero-filling multi-MiB Vecs before read_exact_at overwrites them.
            let mut pooled = self.slab_pool.acquire(sp.exact_len)?;
            let dst = &mut pooled.as_mut_slice()[..sp.exact_len];
            read_exact_at(file, sp.abs_offset, dst)?;
            let exact = dst.to_vec();
            total_bytes = total_bytes.saturating_add(sp.exact_len as u64);
            out.push((Arc::new(exact), sp.exact_len));
        }

        self.telemetry
            .fallback_pread_bytes
            .fetch_add(total_bytes, Ordering::Relaxed);
        if priority == IoRingPriority::BgWarm {
            self.telemetry
                .bg_prefetch_bytes
                .fetch_add(total_bytes, Ordering::Relaxed);
        }
        Ok(out)
    }
}

struct PrefetchBatch {
    spans: Vec<ExpertSliceSpan>,
    repack_after_load: bool,
}

struct PrefetchQueueState {
    ring: VecDeque<PrefetchBatch>,
    active_workers: usize,
    shutdown: bool,
}

struct PrefetchWorkerShared {
    capacity: usize,
    state: Mutex<PrefetchQueueState>,
    work_cv: Condvar,
    idle_cv: Condvar,
    core: Arc<SharedIoCore>,
    repack_queue: Option<Arc<BackgroundRepackQueue>>,
    callback: RwLock<Option<PrefetchReadyCallback>>,
}

struct BgPrefetchWorker {
    shared: Arc<PrefetchWorkerShared>,
    worker: Option<JoinHandle<()>>,
}

impl BgPrefetchWorker {
    fn spawn(
        capacity: usize,
        core: Arc<SharedIoCore>,
        repack_queue: Option<Arc<BackgroundRepackQueue>>,
        callback: Option<PrefetchReadyCallback>,
    ) -> Self {
        let cap = capacity.max(1);
        let shared = Arc::new(PrefetchWorkerShared {
            capacity: cap,
            state: Mutex::new(PrefetchQueueState {
                ring: VecDeque::with_capacity(cap.min(128)),
                active_workers: 0,
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            idle_cv: Condvar::new(),
            core,
            repack_queue,
            callback: RwLock::new(callback),
        });

        let bg = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("oflo-bg-prefetch".into())
            .spawn(move || {
                lower_current_thread_priority();
                prefetch_worker_loop(&bg);
            })
            .ok();

        Self { shared, worker }
    }

    fn set_ready_callback(&self, callback: Option<PrefetchReadyCallback>) {
        *self
            .shared
            .callback
            .write()
            .unwrap_or_else(|e| e.into_inner()) = callback;
    }

    /// Non-blocking bounded ring enqueue. If full, evicts the oldest stale prefetch batch
    /// so the worker always prioritizes the freshest upcoming layer `L+1`.
    fn enqueue(&self, spans: Vec<ExpertSliceSpan>, repack_after_load: bool) -> bool {
        if spans.is_empty() {
            return false;
        }
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.shutdown {
            return false;
        }
        while st.ring.len() >= self.shared.capacity {
            st.ring.pop_front();
        }
        st.ring.push_back(PrefetchBatch {
            spans,
            repack_after_load,
        });
        self.shared.work_cv.notify_one();
        true
    }

    fn pending_batches(&self) -> usize {
        let st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        st.ring.len() + st.active_workers
    }

    fn drain_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while !st.ring.is_empty() || st.active_workers > 0 {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            let (guard, res) = self
                .shared
                .idle_cv
                .wait_timeout(st, rem)
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
            if res.timed_out() && (!st.ring.is_empty() || st.active_workers > 0) {
                return false;
            }
        }
        true
    }
}

impl Drop for BgPrefetchWorker {
    fn drop(&mut self) {
        self.shared.core.fg_gate.signal_shutdown();
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.ring.clear();
            self.shared.work_cv.notify_all();
            self.shared.idle_cv.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn prefetch_worker_loop(shared: &PrefetchWorkerShared) {
    loop {
        let batch = {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.ring.is_empty() && !st.shutdown {
                st = shared.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.shutdown {
                return;
            }
            let Some(b) = st.ring.pop_front() else {
                continue;
            };
            st.active_workers += 1;
            b
        };

        let mut loaded_all = Vec::with_capacity(batch.spans.len());
        for sub_spans in batch.spans.chunks(BG_PREFETCH_SUBBATCH_SPANS) {
            // Pause immediately whenever any foreground decode miss is in flight so
            // background lookahead NEVER steals Gen 5 NVMe bandwidth!
            shared.core.fg_gate.wait_until_fg_idle();
            if shared.core.fg_gate.shutdown.load(Ordering::Acquire) {
                break;
            }

            if let Ok(raw_items) = shared
                .core
                .execute_batch_read(sub_spans, IoRingPriority::BgWarm)
            {
                for (span, (bytes, dma_bytes_read)) in sub_spans.iter().zip(raw_items) {
                    let mut repack_enqueued = false;
                    if batch.repack_after_load && span.supports_tile128_repack() {
                        if let Some(ref rq) = shared.repack_queue {
                            repack_enqueued = rq.try_enqueue(RepackJob {
                                tensor_name: span.tensor_name.clone(),
                                expert_id: span.expert_id,
                                rows: span.rows,
                                cols: span.cols,
                                quant: span.quant,
                                raw_bytes: Arc::clone(&bytes),
                            });
                        }
                    }
                    loaded_all.push(LoadedExpertRaw {
                        span: span.clone(),
                        bytes,
                        layout: WeightLayout::RawGguf,
                        dma_bytes_read,
                        repack_enqueued,
                    });
                }
            }
        }

        if !loaded_all.is_empty() {
            let cb = shared
                .callback
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(cb) = cb {
                cb(loaded_all);
            }
        }

        {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.active_workers = st.active_workers.saturating_sub(1);
            if st.ring.is_empty() && st.active_workers == 0 {
                shared.idle_cv.notify_all();
            }
        }
    }
}

// ============================================================================
// Public `AsyncExpertIoEngine` Facade
// ============================================================================

/// High-QD asynchronous MoE expert I/O engine unifying:
/// 1. Multi-shard Windows 11 `IoRing` (or `OverlappedDirectIoReader` / positioned fallback),
/// 2. Reusable 4 KiB-aligned [`ExpertSlabBufferPool`],
/// 3. Zero-repack foreground fast path (`WeightLayout::RawGguf`) paired with bounded
///    low-priority [`BackgroundRepackQueue`] (`RawGguf -> Tile128SoA`), and
/// 4. Foreground-yielding predictive layer `L+1` background prefetch (`IoRingPriority::BgWarm`).
pub struct AsyncExpertIoEngine {
    core: Arc<SharedIoCore>,
    repack_queue: Option<Arc<BackgroundRepackQueue>>,
    prefetch_worker: Option<BgPrefetchWorker>,
}

impl AsyncExpertIoEngine {
    /// Opens an [`AsyncExpertIoEngine`] over all GGUF shard paths with default callbacks.
    pub fn open(shard_paths: &[PathBuf], config: ExpertIoConfig) -> Result<Self, String> {
        Self::open_with_callbacks(shard_paths, config, None, None)
    }

    /// Opens an [`AsyncExpertIoEngine`] directly from a parsed [`DiscoveredGgufModel`].
    pub fn open_from_discovered(
        discovered: &DiscoveredGgufModel,
        config: ExpertIoConfig,
    ) -> Result<Self, String> {
        let paths: Vec<PathBuf> = discovered.shards.iter().map(|s| s.path.clone()).collect();
        Self::open(&paths, config)
    }

    /// Opens an [`AsyncExpertIoEngine`] with optional background repack upgrade and
    /// layer-ahead prefetch completion callbacks.
    pub fn open_with_callbacks(
        shard_paths: &[PathBuf],
        config: ExpertIoConfig,
        on_repack_ready: Option<RepackUpgradeCallback>,
        on_prefetch_ready: Option<PrefetchReadyCallback>,
    ) -> Result<Self, String> {
        if shard_paths.is_empty() {
            return Err("AsyncExpertIoEngine::open requires at least one shard path".into());
        }

        let mut fallback_files = Vec::with_capacity(shard_paths.len());
        let mut max_shard_len = 0u64;
        for p in shard_paths {
            let f = File::open(p)
                .map_err(|e| format!("open GGUF shard for expert I/O {}: {e}", p.display()))?;
            if let Ok(meta) = f.metadata() {
                max_shard_len = max_shard_len.max(meta.len());
            }
            fallback_files.push(f);
        }

        let backend = open_best_backend(shard_paths, max_shard_len, config);
        let telemetry = Arc::new(ExpertIoTelemetry::new());
        let slab_pool = ExpertSlabBufferPool::with_telemetry(
            config.max_pool_bytes,
            config.max_pool_buffers,
            Arc::clone(&telemetry),
        );
        let fg_gate = FgPriorityGate::new();

        let core = Arc::new(SharedIoCore {
            backend,
            fallback_files,
            shard_count: shard_paths.len(),
            slab_pool,
            telemetry,
            fg_gate: Arc::clone(&fg_gate),
            config,
        });

        let repack_queue = if config.enable_bg_repack {
            Some(Arc::new(BackgroundRepackQueue::spawn(
                config.repack_queue_capacity,
                Arc::clone(&core.telemetry),
                Arc::clone(&fg_gate),
                on_repack_ready,
            )))
        } else {
            None
        };

        let prefetch_worker = if config.enable_bg_prefetch {
            Some(BgPrefetchWorker::spawn(
                config.prefetch_queue_capacity,
                Arc::clone(&core),
                repack_queue.as_ref().map(Arc::clone),
                on_prefetch_ready,
            ))
        } else {
            None
        };

        Ok(Self {
            core,
            repack_queue,
            prefetch_worker,
        })
    }

    /// Active NVMe I/O backend selected at open time.
    #[inline]
    pub fn backend_kind(&self) -> ExpertIoBackendKind {
        self.core.backend_kind()
    }

    /// Lock-free telemetry counters reference.
    #[inline]
    pub fn telemetry(&self) -> &Arc<ExpertIoTelemetry> {
        &self.core.telemetry
    }

    /// Snapshot of all lock-free telemetry counters.
    #[inline]
    pub fn telemetry_snapshot(&self) -> ExpertIoTelemetrySnapshot {
        self.core.telemetry.snapshot()
    }

    /// Reusable 4 KiB-aligned DMA slab buffer pool.
    #[inline]
    pub fn slab_pool(&self) -> &Arc<ExpertSlabBufferPool> {
        &self.core.slab_pool
    }

    /// Number of foreground decode read batches currently in flight.
    #[inline]
    pub fn fg_inflight(&self) -> usize {
        self.core.fg_gate.inflight_count()
    }

    /// Acquires a foreground priority scope guard that immediately pauses background
    /// prefetch until dropped (automatically used by [`Self::read_expert_batch_fg`]).
    #[inline]
    pub fn enter_fg_scope(&self) -> FgInflightGuard {
        FgInflightGuard::enter(&self.core.fg_gate)
    }

    /// Installs or replaces the callback invoked when [`BackgroundRepackQueue`] finishes
    /// repacking a cold slice into [`WeightLayout::Tile128SoA`].
    pub fn set_repack_upgrade_callback(&self, callback: Option<RepackUpgradeCallback>) {
        if let Some(ref rq) = self.repack_queue {
            rq.set_upgrade_callback(callback);
        }
    }

    /// Installs or replaces the callback invoked when predictive layer `L+1` background
    /// prefetch completes a batch.
    pub fn set_prefetch_ready_callback(&self, callback: Option<PrefetchReadyCallback>) {
        if let Some(ref pw) = self.prefetch_worker {
            pw.set_ready_callback(callback);
        }
    }

    /// Issues ONE parallel high-QD `IoRing` batch read (`IoRingPriority::FgCritical`) for
    /// all missing `(gate, up, down)` slices across all `top_k` routed experts of the active
    /// layer, returning [`WeightLayout::RawGguf`] immediately (zero CPU repack stall on the
    /// token decode critical path) while asynchronously enqueuing `Tile128SoA` repacking on
    /// [`BackgroundRepackQueue`].
    pub fn read_expert_batch_fg(
        &self,
        spans: &[ExpertSliceSpan],
    ) -> Result<Vec<LoadedExpertRaw>, String> {
        if spans.is_empty() {
            return Ok(Vec::new());
        }

        let _fg_guard = FgInflightGuard::enter(&self.core.fg_gate);
        let raw_items = self
            .core
            .execute_batch_read(spans, IoRingPriority::FgCritical)?;

        let mut out = Vec::with_capacity(spans.len());
        let mut fast_serves = 0u64;
        for (span, (bytes, dma_bytes_read)) in spans.iter().zip(raw_items) {
            fast_serves += 1;
            let mut repack_enqueued = false;
            if self.core.config.enable_bg_repack && span.supports_tile128_repack() {
                if let Some(ref rq) = self.repack_queue {
                    repack_enqueued = rq.try_enqueue(RepackJob {
                        tensor_name: span.tensor_name.clone(),
                        expert_id: span.expert_id,
                        rows: span.rows,
                        cols: span.cols,
                        quant: span.quant,
                        raw_bytes: Arc::clone(&bytes),
                    });
                }
            }
            out.push(LoadedExpertRaw {
                span: span.clone(),
                bytes,
                layout: WeightLayout::RawGguf,
                dma_bytes_read,
                repack_enqueued,
            });
        }

        self.core
            .telemetry
            .zero_repack_fast_serves
            .fetch_add(fast_serves, Ordering::Relaxed);
        Ok(out)
    }

    /// Enqueues a raw buffer directly onto the bounded background `Tile128SoA` repack queue
    /// (non-blocking; returns `false` if disabled, full, unsupported, or already in-flight).
    pub fn enqueue_bg_repack(&self, job: RepackJob) -> bool {
        self.repack_queue
            .as_ref()
            .is_some_and(|rq| rq.try_enqueue(job))
    }

    /// Non-blocking enqueue of predictive layer `L+1` expert slices onto the bounded
    /// background prefetch ring queue (drained at [`IoRingPriority::BgWarm`], pausing
    /// immediately whenever `fg_inflight > 0`).
    pub fn enqueue_bg_prefetch(&self, spans: Vec<ExpertSliceSpan>) -> bool {
        self.prefetch_worker
            .as_ref()
            .is_some_and(|pw| pw.enqueue(spans, self.core.config.enable_bg_repack))
    }

    /// Pending background repack jobs (queued + active).
    #[inline]
    pub fn bg_repack_pending(&self) -> usize {
        self.repack_queue
            .as_ref()
            .map_or(0, |rq| rq.pending_count())
    }

    /// Pending predictive layer prefetch batches (queued + active).
    #[inline]
    pub fn bg_prefetch_pending(&self) -> usize {
        self.prefetch_worker
            .as_ref()
            .map_or(0, BgPrefetchWorker::pending_batches)
    }

    /// Waits up to `timeout` for all queued background repack jobs to finish.
    pub fn drain_bg_repack(&self, timeout: Duration) -> bool {
        self.repack_queue
            .as_ref()
            .is_none_or(|rq| rq.drain_idle(timeout))
    }

    /// Waits up to `timeout` for all queued background prefetch batches to finish.
    pub fn drain_bg_prefetch(&self, timeout: Duration) -> bool {
        self.prefetch_worker
            .as_ref()
            .is_none_or(|pw| pw.drain_idle(timeout))
    }
}

impl Drop for AsyncExpertIoEngine {
    fn drop(&mut self) {
        // Ensure prefetch worker exits before repack queue so any late prefetch-triggered
        // repack jobs finish cleanly without racing shutdown.
        self.core.fg_gate.signal_shutdown();
        self.prefetch_worker.take();
        self.repack_queue.take();
    }
}

// ============================================================================
// Platform & Backend Helpers
// ============================================================================

fn open_best_backend(
    shard_paths: &[PathBuf],
    max_shard_len: u64,
    config: ExpertIoConfig,
) -> ExpertIoBackend {
    if config.force_fallback_pread {
        return ExpertIoBackend::PositionedFallback;
    }

    let qd = config.queue_depth.clamp(1, 64);

    // Tier 1: Single multi-shard Windows 11 IoRing (BuildIoRingRegisterFileHandles across all shards).
    if config.prefer_ioring && ioring_is_available() {
        let mut ring_cfg = IoRingConfig::for_queue_depth(qd);
        if max_shard_len > 0 && max_shard_len < 16 * 1024 * 1024 {
            ring_cfg.slot_bytes = align_up_4k(max_shard_len).clamp(64 * 1024, 256 * 1024) as usize;
            ring_cfg.queue_depth = qd.min(16);
        }
        let path_refs: Vec<&Path> = shard_paths.iter().map(PathBuf::as_path).collect();
        if let Ok(ring) = IoRingDirectIoReader::open_multi(&path_refs, ring_cfg) {
            return ExpertIoBackend::IoRingMulti(ring);
        }
    }

    // Tier 2: Per-shard OverlappedDirectIoReader (pre-Win11-22H2 DirectIO fallback).
    let mut overlapped = Vec::with_capacity(shard_paths.len());
    let mut all_ok = true;
    for p in shard_paths {
        match OverlappedDirectIoReader::open(p, qd.min(32)) {
            Ok(r) => overlapped.push(r),
            Err(_) => {
                all_ok = false;
                break;
            }
        }
    }
    if all_ok && !overlapped.is_empty() {
        return ExpertIoBackend::OverlappedPerShard(overlapped);
    }

    // Tier 3: Lock-free positioned file reads.
    ExpertIoBackend::PositionedFallback
}

fn read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<(), String> {
    while !dst.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, dst, offset)
            .map_err(|e| format!("seek_read@{offset}: {e}"))?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, dst, offset)
            .map_err(|e| format!("read_at@{offset}: {e}"))?;
        #[cfg(not(any(windows, unix)))]
        let n = {
            let _ = (file, offset);
            return Err("positioned file reads unsupported on this target".into());
        };
        if n == 0 {
            return Err(format!("unexpected EOF reading expert slice at offset {offset}"));
        }
        offset = offset.saturating_add(n as u64);
        dst = &mut dst[n..];
    }
    Ok(())
}

#[cfg(windows)]
fn lower_current_thread_priority() {
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(h_thread: isize, n_priority: i32) -> i32;
    }
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

#[cfg(not(windows))]
fn lower_current_thread_priority() {}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::AtomicUsize;

    fn make_deterministic_file(dir: &Path, name: &str, len: usize, seed: usize) -> (PathBuf, Vec<u8>) {
        let path = dir.join(name);
        let mut data = vec![0u8; len];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131 + seed * 17) ^ (i >> 7).wrapping_mul(29 + seed)) & 0xFF) as u8;
        }
        let mut f = File::create(&path).expect("create shard");
        f.write_all(&data).expect("write shard");
        f.sync_all().expect("sync shard");
        (path, data)
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "oflo_expert_io_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir temp");
        dir
    }

    #[test]
    fn test_slab_buffer_pool_4k_alignment_reuse_and_bounds() {
        let tel = Arc::new(ExpertIoTelemetry::new());
        let pool = ExpertSlabBufferPool::with_telemetry(512 * 1024, 4, Arc::clone(&tel));

        let b1 = pool.acquire(13_337).expect("acquire b1");
        let b2 = pool.acquire(65_536).expect("acquire b2");
        assert!((b1.as_ptr() as usize).is_multiple_of(SECTOR_SIZE_4K as usize));
        assert!((b2.as_ptr() as usize).is_multiple_of(SECTOR_SIZE_4K as usize));
        assert_eq!(pool.alloc_count(), 2);
        assert_eq!(pool.reuse_count(), 0);
        drop(b1);
        drop(b2);
        assert_eq!(pool.pooled_count(), 2);

        let b3 = pool.acquire(4_096).expect("reuse b3");
        let b4 = pool.acquire(60_000).expect("reuse b4");
        assert_eq!(pool.alloc_count(), 2);
        assert_eq!(pool.reuse_count(), 2);
        assert_eq!(tel.snapshot().slab_pool_reuses, 2);
        drop(b3);
        drop(b4);

        // Exceeding max_pool_bytes must drop overflow buffers cleanly instead of growing unbounded.
        let mut hold = Vec::new();
        for _ in 0..6 {
            hold.push(pool.acquire(128 * 1024).expect("acquire 128k"));
        }
        drop(hold);
        assert!(pool.pooled_bytes() <= 512 * 1024);
        assert!(pool.pooled_count() <= 4);
    }

    #[test]
    fn test_fg_batch_multi_shard_unaligned_offsets_byte_exact_and_pool_reuse() {
        let dir = temp_test_dir("fg_batch");
        // Include non-4K-multiple tail length to exercise EOF sector handling.
        let (p0, d0) = make_deterministic_file(&dir, "shard0.gguf", 512 * 1024 + 1337, 1);
        let (p1, d1) = make_deterministic_file(&dir, "shard1.gguf", 512 * 1024 + 777, 2);
        let shards_data = [&d0, &d1];

        let cfg = ExpertIoConfig {
            enable_bg_repack: false,
            enable_bg_prefetch: false,
            ..ExpertIoConfig::default()
        };
        let engine = AsyncExpertIoEngine::open(&[p0, p1], cfg).expect("open engine");
        if ioring_is_available() {
            assert_eq!(engine.backend_kind(), ExpertIoBackendKind::Win11IoRing);
        }

        // Simulate top_k=6 experts x (gate, up, down) = 18 slices across 2 shards with
        // arbitrary unaligned offsets (straddling 4 KiB boundaries and near EOF).
        let test_cases: Vec<(usize, u64, usize)> = vec![
            (0, 0, 4096),
            (0, 17, 12_345),
            (0, 4095, 8_193),
            (0, 65_536 + 511, 24_576),
            (0, 131_072 + 1, 16_384),
            (0, 512 * 1024 - 100, 1437), // crosses 512 KiB into partial EOF sector!
            (1, 0, 8192),
            (1, 333, 19_001),
            (1, 4096, 4096),
            (1, 4097, 15_000),
            (1, 90_000, 32_768),
            (1, 200_003, 9_216),
            (0, 250_000, 18_432),
            (1, 300_011, 14_400),
            (0, 350_777, 7_777),
            (1, 400_000, 20_480),
            (0, 450_123, 11_111),
            (1, 512 * 1024 - 200, 977), // near EOF of shard 1!
        ];

        let spans: Vec<ExpertSliceSpan> = test_cases
            .iter()
            .enumerate()
            .map(|(i, &(shard_idx, off, len))| {
                ExpertSliceSpan::new(
                    format!("blk.0.ffn_part_{}.weight", i % 3),
                    i / 3,
                    shard_idx,
                    off,
                    len,
                    1,
                    len,
                    QuantFormat::FP8E4M3,
                )
            })
            .collect();

        // Batch 1 (warms slab pool)
        let res1 = engine.read_expert_batch_fg(&spans).expect("batch 1");
        assert_eq!(res1.len(), 18);
        for (item, &(shard_idx, off, len)) in res1.iter().zip(test_cases.iter()) {
            assert_eq!(item.layout, WeightLayout::RawGguf);
            assert_eq!(item.bytes.len(), len);
            let expected = &shards_data[shard_idx][off as usize..off as usize + len];
            assert_eq!(item.bytes.as_slice(), expected);
        }

        // Batch 2 (must reuse pooled 4 KiB-aligned buffers!)
        let res2 = engine.read_expert_batch_fg(&spans).expect("batch 2");
        assert_eq!(res2.len(), 18);
        for (a, b) in res1.iter().zip(res2.iter()) {
            assert_eq!(a.bytes.as_slice(), b.bytes.as_slice());
        }

        let snap = engine.telemetry_snapshot();
        assert_eq!(snap.zero_repack_fast_serves, 36);
        assert!(
            snap.slab_pool_reuses >= 18,
            "expected >= 18 slab pool reuses on second batch, got {}",
            snap.slab_pool_reuses
        );
        if engine.backend_kind() != ExpertIoBackendKind::PositionedFileFallback {
            assert_eq!(snap.fg_ioring_batches, 2);
            assert!(snap.fg_ioring_bytes > 0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_zero_repack_fast_path_and_async_bg_tile128_upgrade() {
        let dir = temp_test_dir("bg_repack");
        let (p0, d0) = make_deterministic_file(&dir, "q4k_shard.gguf", 128 * 1024, 7);

        let rows = 64usize;
        let cols = 256usize;
        let quant = QuantFormat::Q4K;
        let exact_len = quant.raw_matrix_bytes(rows as u64, cols as u64) as usize;
        let unaligned_off = 513u64;

        let upgrades: Arc<Mutex<Vec<RepackedExpertReady>>> = Arc::new(Mutex::new(Vec::new()));
        let upgrades_cb = Arc::clone(&upgrades);

        let cfg = ExpertIoConfig {
            enable_bg_repack: true,
            enable_bg_prefetch: false,
            ..ExpertIoConfig::default()
        };
        let engine = AsyncExpertIoEngine::open_with_callbacks(
            &[p0],
            cfg,
            Some(Arc::new(move |ready| {
                upgrades_cb.lock().unwrap().push(ready);
            })),
            None,
        )
        .expect("open engine");

        let span = ExpertSliceSpan::new(
            "blk.5.ffn_gate_exps.weight",
            42,
            0,
            unaligned_off,
            exact_len,
            rows,
            cols,
            quant,
        );
        let loaded = engine.read_expert_batch_fg(&[span]).expect("fg read");
        assert_eq!(loaded.len(), 1);
        // Zero-repack foreground fast path MUST return RawGguf immediately!
        assert_eq!(loaded[0].layout, WeightLayout::RawGguf);
        assert!(loaded[0].repack_enqueued);
        let expected_raw = &d0[unaligned_off as usize..unaligned_off as usize + exact_len];
        assert_eq!(loaded[0].bytes.as_slice(), expected_raw);

        assert!(
            engine.drain_bg_repack(Duration::from_secs(5)),
            "background repack queue did not drain in time"
        );

        let got = upgrades.lock().unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].tensor_name, "blk.5.ffn_gate_exps.weight");
        assert_eq!(got[0].expert_id, 42);
        assert_eq!(got[0].layout, WeightLayout::Tile128SoA);
        let expected_tile128 =
            repack_raw_gguf_to_tile128(expected_raw, rows, cols, quant).expect("ref repack");
        assert_eq!(got[0].bytes.as_slice(), expected_tile128.as_slice());

        let snap = engine.telemetry_snapshot();
        assert_eq!(snap.zero_repack_fast_serves, 1);
        assert_eq!(snap.bg_repack_completed, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bg_prefetch_pauses_during_fg_inflight_and_delivers_on_idle() {
        let dir = temp_test_dir("bg_prefetch");
        let (p0, d0) = make_deterministic_file(&dir, "prefetch_shard.gguf", 256 * 1024, 3);

        let delivered = Arc::new(AtomicUsize::new(0));
        let delivered_bytes: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let del_cnt = Arc::clone(&delivered);
        let del_bufs = Arc::clone(&delivered_bytes);

        let cfg = ExpertIoConfig {
            enable_bg_repack: false,
            enable_bg_prefetch: true,
            ..ExpertIoConfig::default()
        };
        let engine = AsyncExpertIoEngine::open_with_callbacks(
            &[p0],
            cfg,
            None,
            Some(Arc::new(move |batch| {
                let mut g = del_bufs.lock().unwrap();
                for item in batch {
                    g.push(item.bytes.as_ref().clone());
                    del_cnt.fetch_add(1, Ordering::Release);
                }
            })),
        )
        .expect("open engine");

        // Hold an active foreground scope: background prefetch MUST pause immediately!
        let fg_guard = engine.enter_fg_scope();
        assert_eq!(engine.fg_inflight(), 1);

        let spans = vec![
            ExpertSliceSpan::new("blk.1.ffn_gate_exps.weight", 0, 0, 123, 8192, 1, 8192, QuantFormat::FP8E4M3),
            ExpertSliceSpan::new("blk.1.ffn_up_exps.weight", 0, 0, 16_500, 8192, 1, 8192, QuantFormat::FP8E4M3),
        ];
        assert!(engine.enqueue_bg_prefetch(spans.clone()));

        thread::sleep(Duration::from_millis(30));
        assert_eq!(
            delivered.load(Ordering::Acquire),
            0,
            "bg prefetch must stay paused while fg_inflight > 0"
        );

        // Release foreground scope -> prefetch drains immediately.
        drop(fg_guard);
        assert_eq!(engine.fg_inflight(), 0);
        assert!(
            engine.drain_bg_prefetch(Duration::from_secs(5)),
            "bg prefetch did not drain after fg became idle"
        );
        assert_eq!(delivered.load(Ordering::Acquire), 2);
        let got = delivered_bytes.lock().unwrap();
        assert_eq!(got[0].as_slice(), &d0[123..123 + 8192]);
        assert_eq!(got[1].as_slice(), &d0[16_500..16_500 + 8192]);
        assert!(engine.telemetry_snapshot().bg_prefetch_bytes >= 16_384);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_fallback_pread_path_byte_exact_and_telemetry() {
        let dir = temp_test_dir("fallback_pread");
        let (p0, d0) = make_deterministic_file(&dir, "fb.gguf", 64 * 1024 + 555, 5);

        let cfg = ExpertIoConfig {
            enable_bg_repack: false,
            enable_bg_prefetch: false,
            force_fallback_pread: true,
            ..ExpertIoConfig::default()
        };
        let engine = AsyncExpertIoEngine::open(&[p0], cfg).expect("open fallback");
        assert_eq!(
            engine.backend_kind(),
            ExpertIoBackendKind::PositionedFileFallback
        );

        let sp = ExpertSliceSpan::new(
            "blk.2.ffn_down_exps.weight",
            3,
            0,
            7_777,
            12_345,
            1,
            12_345,
            QuantFormat::FP8E4M3,
        );
        let got = engine.read_expert_batch_fg(&[sp]).expect("fallback read");
        assert_eq!(got[0].bytes.as_slice(), &d0[7_777..7_777 + 12_345]);
        let snap = engine.telemetry_snapshot();
        assert_eq!(snap.fallback_pread_bytes, 12_345);
        assert_eq!(snap.fg_ioring_batches, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_overlapped_direct_io_tier_multi_shard_byte_exact() {
        let dir = temp_test_dir("overlapped_tier");
        let (p0, d0) = make_deterministic_file(&dir, "ov0.gguf", 128 * 1024 + 511, 11);
        let (p1, d1) = make_deterministic_file(&dir, "ov1.gguf", 128 * 1024 + 999, 13);

        let cfg = ExpertIoConfig {
            enable_bg_repack: false,
            enable_bg_prefetch: false,
            prefer_ioring: false,
            ..ExpertIoConfig::default()
        };
        let engine = AsyncExpertIoEngine::open(&[p0, p1], cfg).expect("open overlapped");
        assert_eq!(
            engine.backend_kind(),
            ExpertIoBackendKind::WinOverlappedDirectIo
        );

        let spans = vec![
            ExpertSliceSpan::new("blk.0.g", 0, 0, 777, 10_000, 1, 10_000, QuantFormat::FP8E4M3),
            ExpertSliceSpan::new("blk.0.u", 1, 1, 4_095, 12_345, 1, 12_345, QuantFormat::FP8E4M3),
            ExpertSliceSpan::new("blk.0.d", 2, 0, 128 * 1024 - 100, 611, 1, 611, QuantFormat::FP8E4M3),
        ];
        let res = engine.read_expert_batch_fg(&spans).expect("overlapped read");
        assert_eq!(res[0].bytes.as_slice(), &d0[777..10_777]);
        assert_eq!(res[1].bytes.as_slice(), &d1[4_095..4_095 + 12_345]);
        assert_eq!(res[2].bytes.as_slice(), &d0[128 * 1024 - 100..128 * 1024 + 511]);
        let snap = engine.telemetry_snapshot();
        assert_eq!(snap.fg_ioring_batches, 1);
        assert!(snap.fg_ioring_bytes > 0);
        assert_eq!(snap.fallback_pread_bytes, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_build_expert_slice_span_matches_gguf_math() {
        let meta = GgufTensorMeta {
            name: "blk.12.ffn_gate_exps.weight".into(),
            dims: vec![2048, 1024, 128],
            ggml_type: QuantFormat::Q4K as u32,
            rel_offset: 65_536,
            shard_idx: 2,
        };
        let shard_data_offset = 4_096u64;
        let expert_id = 7usize;
        let rows = 1024usize;
        let span = build_expert_slice_span(
            meta.name.clone(),
            &meta,
            shard_data_offset,
            expert_id,
            rows,
            QuantFormat::Q4K,
        )
        .expect("build span");

        // 2048 / 256 * 144 = 1152 B/row; 1024 rows = 1_179_648 B/expert
        let expected_len = (2048 / 256) * 144 * 1024;
        assert_eq!(span.exact_len, expected_len);
        assert_eq!(
            span.abs_offset,
            shard_data_offset + meta.rel_offset + (expert_id * expected_len) as u64
        );
        assert_eq!(span.shard_idx, 2);
        assert!(span.supports_tile128_repack());

        let dio = span.to_direct_io_span();
        assert!(dio.sector_offset_4k.is_multiple_of(SECTOR_SIZE_4K));
        assert!(dio.aligned_len.is_multiple_of(SECTOR_SIZE_4K));
        assert_eq!(dio.exact_len, expected_len as u64);
    }
}
