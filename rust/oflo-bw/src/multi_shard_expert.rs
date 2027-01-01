//! High-QD Multi-Shard Gen 5 NVMe Cold MoE Expert Reader (`IoRing` + `RegisteredSlabRing`).
//!
//! Designed for streaming batches of arbitrary unaligned multi-shard GGUF expert slices
//! `(shard_idx, byte_offset, byte_len)` at full PCIe Gen 5 NVMe queue depth (`QD = 32..64`)
//! with:
//! - One-time open & kernel file-handle pre-registration (`BuildIoRingRegisterFileHandles`)
//!   across all GGUF shards.
//! - Pre-faulted, 4 KiB page-aligned reusable multi-MiB slabs registered via
//!   `BuildIoRingRegisterBuffers` (`RegisteredSlabRing`, configurable 4 KiB ..= 16 MiB slabs ×
//!   ring slots with zero hardcoded model dimensions).
//! - Automatic 4 KiB sector alignment (`align_down_4k` / `align_up_4k`) and single high-QD
//!   batched submission (chunked safely when requests exceed ring depth or slab size).
//! - Zero-copy slab callback APIs ([`IoRingMultiShardExpertReader::with_registered_slab_batch`],
//!   [`IoRingMultiShardExpertReader::try_with_registered_slab_batch`], and
//!   [`IoRingMultiShardExpertReader::with_registered_slab_wave`]) so callers like `oflo-engine`
//!   can execute raw GEMV or `OfloTile128` repacking directly on the registered NVMe DMA slab
//!   with **zero DDR5 bounce copies**.
//! - Strict `FgCritical` over `BgWarm` priority preemption: foreground decode misses immediately
//!   preempt queued background warm waves and reserve >= 75% of the slab pool when
//!   `slab_count >= 4`, preventing jagged decode pauses.
//! - Clean fallback to multi-threaded `OverlappedDirectIoReader` (Windows pre-11) or lock-free
//!   multi-threaded positioned `pread` (Unix).

use crate::nvme_ioring::{
    self, bg_warm_qd_cap, IoRingConfig, IoRingDirectIoReader, IoRingPriority, IoRingStats,
    DEFAULT_IORING_QUEUE_DEPTH, DEFAULT_MIN_STRIPE_BYTES, DEFAULT_SPIN_POLL_ITERS,
    MAX_IORING_SLOT_BYTES,
};
#[cfg(windows)]
use crate::nvme_overlapped::OverlappedDirectIoReader;
use crate::nvme_overlapped::{AlignedIoBuffer, DirectIoBackendKind};
use crate::BwError;
use oflo_tensor::{align_down_4k, align_up_4k, DirectIoSpan, SECTOR_SIZE_4K};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

/// Default size of each reusable page-aligned slab in `RegisteredSlabRing` (8 MiB,
/// strictly within Windows `MAX_IORING_SLOT_BYTES` = 16 MiB).
pub const DEFAULT_EXPERT_SLAB_BYTES: usize = 8 * 1024 * 1024;
/// Default number of reusable page-aligned slabs in the `RegisteredSlabRing` pool (32 slots).
pub const DEFAULT_EXPERT_SLAB_COUNT: usize = 32;
/// Hard cap on ring slab slots matching `IoRingDirectIoReader` max queue depth.
pub const MAX_EXPERT_SLAB_COUNT: usize = 64;

/// An arbitrary unaligned byte-slice read request targeting one opened GGUF shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShardReadRequest {
    /// Zero-based index into the shard path list passed to [`IoRingMultiShardExpertReader::open`].
    pub shard_idx: usize,
    /// Arbitrary (unaligned) starting byte offset inside the shard file.
    pub byte_offset: u64,
    /// Exact logical byte length to read.
    pub byte_len: usize,
}

impl ShardReadRequest {
    #[inline]
    pub const fn new(shard_idx: usize, byte_offset: u64, byte_len: usize) -> Self {
        Self {
            shard_idx,
            byte_offset,
            byte_len,
        }
    }

    /// Computes the minimal 4 KiB-aligned [`DirectIoSpan`] covering this request, returning
    /// `(span, head_pad)` where the exact logical payload resides at
    /// `[head_pad .. head_pad + self.byte_len]`.
    pub fn to_aligned_span(self) -> Result<(DirectIoSpan, usize), BwError> {
        let file_id = u16::try_from(self.shard_idx).map_err(|_| {
            BwError::InvalidShape(format!(
                "shard_idx {} exceeds DirectIoSpan::file_id u16 limit",
                self.shard_idx
            ))
        })?;
        let end = self
            .byte_offset
            .checked_add(self.byte_len as u64)
            .ok_or_else(|| {
                BwError::InvalidShape(format!(
                    "ShardReadRequest offset={} + len={} overflow",
                    self.byte_offset, self.byte_len
                ))
            })?;
        let start_4k = align_down_4k(self.byte_offset);
        let head_pad = (self.byte_offset - start_4k) as usize;
        let aligned_len = if self.byte_len == 0 {
            0
        } else {
            let end_4k = align_up_4k(end);
            end_4k - start_4k
        };
        Ok((
            DirectIoSpan {
                file_id,
                sector_offset_4k: start_4k,
                aligned_len,
                lead_pad: head_pad as u32,
                exact_len: self.byte_len as u64,
            },
            head_pad,
        ))
    }
}

/// Configuration for [`IoRingMultiShardExpertReader`].
///
/// All parameters are dynamically configurable without hardcoded model or tensor sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiShardExpertReaderConfig {
    /// Target NVMe hardware queue depth (`1..=64`, default 64).
    pub queue_depth: usize,
    /// Byte capacity of each page-aligned reusable slab in `RegisteredSlabRing`
    /// (rounded up to 4 KiB and clamped to `4 KiB ..= 16 MiB`, default 8 MiB).
    pub slab_bytes: usize,
    /// Number of reusable page-aligned slabs in the pool (`1..=64`, default 32).
    pub slab_count: usize,
    /// Minimum stripe size (bytes, rounded up to 4 KiB) when striping large requests across
    /// multiple SQEs to saturate Gen 5 NVMe queue depth (default 128 KiB).
    pub min_stripe_bytes: u64,
    /// Bounded zero-syscall CQ spin-poll iterations before kernel wait (default 32_768).
    pub spin_poll_iters: u32,
    /// Prefer Windows 11 `IoRing` when available (default `true`; set `false` to force fallback).
    pub prefer_ioring: bool,
    /// Maximum worker threads for the fallback multi-threaded `OverlappedDirectIoReader` /
    /// positioned `pread` backend (`0` = auto-detect available parallelism, capped to 16).
    pub fallback_threads: usize,
}

impl Default for MultiShardExpertReaderConfig {
    fn default() -> Self {
        Self {
            queue_depth: DEFAULT_IORING_QUEUE_DEPTH,
            slab_bytes: DEFAULT_EXPERT_SLAB_BYTES,
            slab_count: DEFAULT_EXPERT_SLAB_COUNT,
            min_stripe_bytes: DEFAULT_MIN_STRIPE_BYTES,
            spin_poll_iters: DEFAULT_SPIN_POLL_ITERS,
            prefer_ioring: true,
            fallback_threads: 0,
        }
    }
}

impl MultiShardExpertReaderConfig {
    /// Creates a configuration with explicit queue depth and reusable `RegisteredSlabRing` geometry.
    pub const fn with_slab_layout(
        queue_depth: usize,
        slab_bytes: usize,
        slab_count: usize,
    ) -> Self {
        Self {
            queue_depth,
            slab_bytes,
            slab_count,
            min_stripe_bytes: DEFAULT_MIN_STRIPE_BYTES,
            spin_poll_iters: DEFAULT_SPIN_POLL_ITERS,
            prefer_ioring: true,
            fallback_threads: 0,
        }
    }

    fn normalized(self) -> Self {
        let queue_depth = self.queue_depth.clamp(1, MAX_EXPERT_SLAB_COUNT);
        let slab_bytes = align_up_4k(
            self.slab_bytes
                .clamp(SECTOR_SIZE_4K as usize, MAX_IORING_SLOT_BYTES) as u64,
        ) as usize;
        let slab_count = self.slab_count.clamp(1, MAX_EXPERT_SLAB_COUNT);
        let min_stripe_bytes = align_up_4k(self.min_stripe_bytes.max(SECTOR_SIZE_4K))
            .min(slab_bytes as u64);
        let fallback_threads = if self.fallback_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 16)
        } else {
            self.fallback_threads.clamp(1, 32)
        };
        Self {
            queue_depth,
            slab_bytes,
            slab_count,
            min_stripe_bytes,
            spin_poll_iters: self.spin_poll_iters,
            prefer_ioring: self.prefer_ioring,
            fallback_threads,
        }
    }
}

/// Per-batch execution telemetry returned by [`IoRingMultiShardExpertReader`] reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IoRingBatchStats {
    /// Number of logical [`ShardReadRequest`]s completed in this batch.
    pub request_count: usize,
    /// Total exact logical bytes delivered to the caller.
    pub logical_bytes: u64,
    /// Total 4 KiB-aligned physical bytes read from NVMe (including head/tail sector padding).
    pub aligned_bytes_read: u64,
    /// Number of submission waves executed (`1` when all requests fit in a single high-QD wave).
    pub waves_submitted: usize,
    /// Number of `SubmitIoRing` syscalls issued during this batch (`0` on fallback backend).
    pub submit_syscalls: u64,
    /// Number of physical NVMe SQEs submitted during this batch (`0` on fallback backend).
    pub physical_sqes_submitted: u64,
    /// Number of requests served directly via pre-registered `RegisteredSlabRing` slabs.
    pub registered_slab_hits: usize,
    /// Number of requests exceeding `slab_bytes` that used chunked or direct aligned DMA.
    pub oversized_requests: usize,
    /// Whether Windows 11 `IoRing` executed this batch (`false` = fallback backend).
    pub used_ioring: bool,
    /// Whether `RegisteredSlabRing` zero-bounce DMA was active on the `IoRing` backend.
    pub registered_slab_ring_active: bool,
    /// Priority class used to schedule this batch.
    pub priority: IoRingPriority,
    /// Elapsed wall-clock time for the batch in microseconds.
    pub elapsed_us: u64,
}

/// Priority-aware pool of reusable 4 KiB page-aligned slabs (`AlignedIoBuffer`s whose virtual
/// addresses remain fixed for the lifetime of the reader so `RegisteredSlabRing` MDLs stay valid).
struct LeaseState {
    /// Owned page-aligned slabs (`Some` while free in pool, `None` while exclusively leased).
    slots: Vec<Option<AlignedIoBuffer>>,
    /// Free slot indices ordered descending so `pop()` always yields the lowest index first,
    /// prioritizing slabs `0..registered_count` that are pinned in `RegisteredSlabRing`.
    free_indices: Vec<usize>,
    /// Active/queued foreground (`FgCritical`) callers. When `> 0`, `BgWarm` cannot start waves.
    fg_waiters: usize,
    /// Number of slabs currently leased by `BgWarm` callers (capped to `bg_slab_cap`).
    bg_leased: usize,
}

struct SlabLeasePool {
    slab_count: usize,
    slab_bytes: usize,
    registered_count: usize,
    bg_slab_cap: usize,
    inner: Mutex<LeaseState>,
    cvar: Condvar,
}

struct FgScopeGuard<'a> {
    pool: &'a SlabLeasePool,
}

impl Drop for FgScopeGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.pool.inner.lock().unwrap();
        st.fg_waiters = st.fg_waiters.saturating_sub(1);
        self.pool.cvar.notify_all();
    }
}

struct SlabLeases<'a> {
    pool: &'a SlabLeasePool,
    priority: IoRingPriority,
    leased: Vec<(usize, AlignedIoBuffer)>,
}

impl Drop for SlabLeases<'_> {
    fn drop(&mut self) {
        if self.leased.is_empty() {
            return;
        }
        let mut st = self.pool.inner.lock().unwrap();
        let count = self.leased.len();
        for (idx, buf) in self.leased.drain(..) {
            st.slots[idx] = Some(buf);
            st.free_indices.push(idx);
        }
        // Keep descending order so `pop()` always hands out registered slabs (0..registered_count) first.
        st.free_indices.sort_unstable_by(|a, b| b.cmp(a));
        if self.priority == IoRingPriority::BgWarm {
            st.bg_leased = st.bg_leased.saturating_sub(count);
        }
        self.pool.cvar.notify_all();
    }
}

impl SlabLeasePool {
    fn new(slabs: Vec<AlignedIoBuffer>, slab_bytes: usize, registered_count: usize) -> Self {
        let slab_count = slabs.len();
        let bg_slab_cap = bg_warm_qd_cap(slab_count);
        // Descending order so `pop()` returns index 0, 1, 2, ... (registered slabs first).
        let free_indices: Vec<usize> = (0..slab_count).rev().collect();
        let slots: Vec<Option<AlignedIoBuffer>> = slabs.into_iter().map(Some).collect();
        Self {
            slab_count,
            slab_bytes,
            registered_count,
            bg_slab_cap,
            inner: Mutex::new(LeaseState {
                slots,
                free_indices,
                fg_waiters: 0,
                bg_leased: 0,
            }),
            cvar: Condvar::new(),
        }
    }

    /// Registers an active `FgCritical` caller so `BgWarm` yields immediately until drop.
    fn enter_fg_critical(&self) -> FgScopeGuard<'_> {
        {
            let mut st = self.inner.lock().unwrap();
            st.fg_waiters += 1;
        }
        FgScopeGuard { pool: self }
    }

    /// Atomically leases `1..=desired` reusable slabs for one submission wave.
    ///
    /// - `FgCritical` immediately grabs up to all available slabs without waiting for `BgWarm`.
    /// - `BgWarm` sleeps on `Condvar` while any `FgCritical` caller is active (`fg_waiters > 0`)
    ///   and never holds more than `bg_slab_cap = (slab_count / 4).max(1)` slabs simultaneously.
    fn lease_wave(&self, desired: usize, priority: IoRingPriority) -> SlabLeases<'_> {
        let want = desired.clamp(1, self.slab_count);
        let mut st = self.inner.lock().unwrap();
        let take = match priority {
            IoRingPriority::FgCritical => {
                while st.free_indices.is_empty() {
                    st = self.cvar.wait(st).unwrap();
                }
                want.min(st.free_indices.len())
            }
            IoRingPriority::BgWarm => {
                while st.fg_waiters > 0
                    || st.bg_leased >= self.bg_slab_cap
                    || st.free_indices.is_empty()
                {
                    st = self.cvar.wait(st).unwrap();
                }
                let bg_room = self.bg_slab_cap - st.bg_leased;
                want.min(bg_room).min(st.free_indices.len())
            }
        };

        let mut leased = Vec::with_capacity(take);
        for _ in 0..take {
            let idx = st.free_indices.pop().expect("free_indices non-empty");
            let buf = st.slots[idx].take().expect("free slot occupied");
            leased.push((idx, buf));
        }
        if priority == IoRingPriority::BgWarm {
            st.bg_leased += take;
        }
        SlabLeases {
            pool: self,
            priority,
            leased,
        }
    }

    /// Waits on `Condvar` until no `FgCritical` caller is active (used by `BgWarm` before
    /// oversized/fallback I/O waves that don't lease standard slabs).
    fn wait_if_bg_preempted(&self, priority: IoRingPriority) {
        if priority != IoRingPriority::BgWarm {
            return;
        }
        let mut st = self.inner.lock().unwrap();
        while st.fg_waiters > 0 {
            st = self.cvar.wait(st).unwrap();
        }
    }
}

enum MultiShardBackend {
    IoRing(IoRingDirectIoReader),
    #[cfg(unix)]
    PosixPread(Vec<std::fs::File>),
    #[cfg(not(unix))]
    Overlapped(Vec<OverlappedDirectIoReader>),
}

/// High-QD multi-shard NVMe DirectIO reader backed by Windows 11 `IoRing` + `RegisteredSlabRing`
/// with strict `FgCritical` preemption and clean multi-threaded fallback.
///
/// **CRITICAL DROP ORDER**: `backend` is declared BEFORE `slab_pool` and `Drop::drop`
/// explicitly unregisters `RegisteredSlabRing` before `backend` closes `HIoRing` and before
/// `slab_pool` frees the slab memory, guaranteeing zero handle leaks, zero MDL leaks, and zero
/// use-after-free.
pub struct IoRingMultiShardExpertReader {
    backend: MultiShardBackend,
    slab_pool: SlabLeasePool,
    shard_lens: Vec<u64>,
    registered_slab_ranges: Vec<(usize, usize)>,
    config: MultiShardExpertReaderConfig,
    effective_qd: usize,
    total_fg_batches: AtomicU64,
    total_bg_batches: AtomicU64,
    total_logical_bytes: AtomicU64,
    total_aligned_bytes: AtomicU64,
}

impl Drop for IoRingMultiShardExpertReader {
    fn drop(&mut self) {
        if let MultiShardBackend::IoRing(ref reader) = self.backend {
            let _ = reader.unregister_slab_ring();
        }
        // Rust then drops `self.backend` (closing `HIoRing` & shard file handles) BEFORE
        // dropping `self.slab_pool` (freeing the 4 KiB-aligned slab buffers).
    }
}

/// Pre-faults every 4 KiB page of a newly allocated `AlignedIoBuffer` so kernel MDL registration
/// and hot-path NVMe DMAs incur zero demand-zero page faults.
fn prefault_aligned_buffer(buf: &mut AlignedIoBuffer) {
    let ptr = buf.as_mut_ptr();
    let len = buf.len();
    let mut off = 0usize;
    while off < len {
        unsafe {
            std::ptr::write_volatile(ptr.add(off), 0u8);
        }
        off += SECTOR_SIZE_4K as usize;
    }
}

impl IoRingMultiShardExpertReader {
    /// Opens all GGUF shard files ONCE using [`MultiShardExpertReaderConfig::default`]
    /// (`QD = 64`, `8 MiB` × `32` pre-faulted `RegisteredSlabRing` slabs).
    pub fn open<P: AsRef<Path>>(shard_paths: &[P]) -> Result<Self, BwError> {
        Self::open_with_config(shard_paths, MultiShardExpertReaderConfig::default())
    }

    /// Opens all GGUF shard files ONCE with explicit `config`, pre-registering all shard file
    /// handles and a reusable page-aligned `RegisteredSlabRing` on Windows 11 `IoRing` (with
    /// automatic fallback to multi-threaded `OverlappedDirectIoReader` / positioned `pread`).
    pub fn open_with_config<P: AsRef<Path>>(
        shard_paths: &[P],
        config: MultiShardExpertReaderConfig,
    ) -> Result<Self, BwError> {
        if shard_paths.is_empty() {
            return Err(BwError::InvalidShape(
                "IoRingMultiShardExpertReader requires at least one shard path".into(),
            ));
        }
        if u16::try_from(shard_paths.len().saturating_sub(1)).is_err() {
            return Err(BwError::InvalidShape(format!(
                "shard count {} exceeds DirectIoSpan u16 file_id limit",
                shard_paths.len()
            )));
        }

        let cfg = config.normalized();
        let path_refs: Vec<&Path> = shard_paths.iter().map(|p| p.as_ref()).collect();

        // Allocate pre-faulted 4 KiB-aligned reusable slabs once.
        let mut slabs = Vec::with_capacity(cfg.slab_count);
        for _ in 0..cfg.slab_count {
            let mut buf = AlignedIoBuffer::alloc_4k(cfg.slab_bytes)?;
            prefault_aligned_buffer(&mut buf);
            slabs.push(buf);
        }

        // Attempt primary Windows 11 `IoRing` multi-shard backend.
        if cfg.prefer_ioring && nvme_ioring::is_available() {
            // Keep the internal fallback `VirtualRingArena` tiny (4 x 64 KiB = 256 KiB) and
            // disable upfront arena registration so all OS pinned-MDL budget goes directly to
            // our multi-MiB `RegisteredSlabRing` slabs!
            let ring_cfg = IoRingConfig {
                queue_depth: cfg.queue_depth,
                slot_bytes: 64 * 1024,
                ring_slots: 4,
                coalesce_gap_bytes: 0,
                min_stripe_bytes: cfg.min_stripe_bytes,
                spin_poll_iters: cfg.spin_poll_iters,
                enable_registered_files: true,
                enable_registered_buffers: false,
            };

            if let Ok(ring_reader) = IoRingDirectIoReader::open_multi(&path_refs, ring_cfg) {
                let raw_slabs: Vec<(*mut u8, usize)> = slabs
                    .iter_mut()
                    .map(|b| (b.as_mut_ptr(), b.len()))
                    .collect();

                // Register as many slabs as the OS working-set / MDL quota allows (stepping down
                // cleanly if a huge pool exceeds OS limits, while keeping all slabs 4 KiB aligned).
                let mut registered_count = 0usize;
                let mut try_count = raw_slabs.len();
                while try_count > 0 {
                    match ring_reader.register_slab_ring(&raw_slabs[..try_count]) {
                        Ok(true) => {
                            registered_count = try_count;
                            break;
                        }
                        Ok(false) | Err(_) => {
                            if try_count == 1 {
                                break;
                            }
                            try_count /= 2;
                        }
                    }
                }

                let registered_slab_ranges: Vec<(usize, usize)> = raw_slabs[..registered_count]
                    .iter()
                    .map(|&(p, l)| (p as usize, l))
                    .collect();
                let shard_lens: Vec<u64> = (0..path_refs.len())
                    .map(|i| ring_reader.file_len_for(i).unwrap_or(0))
                    .collect();
                let effective_qd = ring_reader.queue_depth();

                return Ok(Self {
                    backend: MultiShardBackend::IoRing(ring_reader),
                    slab_pool: SlabLeasePool::new(slabs, cfg.slab_bytes, registered_count),
                    shard_lens,
                    registered_slab_ranges,
                    config: cfg,
                    effective_qd,
                    total_fg_batches: AtomicU64::new(0),
                    total_bg_batches: AtomicU64::new(0),
                    total_logical_bytes: AtomicU64::new(0),
                    total_aligned_bytes: AtomicU64::new(0),
                });
            }
        }

        // Fallback backend: multi-threaded `OverlappedDirectIoReader` (Windows) or positioned
        // `pread` (`std::os::unix::fs::FileExt::read_at` on Unix).
        #[cfg(unix)]
        let (backend, shard_lens, effective_qd) = {
            let mut files = Vec::with_capacity(path_refs.len());
            let mut lens = Vec::with_capacity(path_refs.len());
            for path in &path_refs {
                let f = std::fs::File::open(path)?;
                let len = f.metadata()?.len();
                files.push(f);
                lens.push(len);
            }
            (MultiShardBackend::PosixPread(files), lens, cfg.queue_depth)
        };

        #[cfg(not(unix))]
        let (backend, shard_lens, effective_qd) = {
            let mut readers = Vec::with_capacity(path_refs.len());
            let mut lens = Vec::with_capacity(path_refs.len());
            let mut min_qd = cfg.queue_depth;
            for path in &path_refs {
                let r = OverlappedDirectIoReader::open(path, cfg.queue_depth)?;
                lens.push(r.file_len());
                min_qd = min_qd.min(r.queue_depth());
                readers.push(r);
            }
            (
                MultiShardBackend::Overlapped(readers),
                lens,
                min_qd.max(1),
            )
        };

        Ok(Self {
            backend,
            slab_pool: SlabLeasePool::new(slabs, cfg.slab_bytes, 0),
            shard_lens,
            registered_slab_ranges: Vec::new(),
            config: cfg,
            effective_qd,
            total_fg_batches: AtomicU64::new(0),
            total_bg_batches: AtomicU64::new(0),
            total_logical_bytes: AtomicU64::new(0),
            total_aligned_bytes: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shard_lens.len()
    }

    #[inline]
    pub fn shard_len(&self, shard_idx: usize) -> Option<u64> {
        self.shard_lens.get(shard_idx).copied()
    }

    #[inline]
    pub fn queue_depth(&self) -> usize {
        self.effective_qd
    }

    #[inline]
    pub fn slab_bytes(&self) -> usize {
        self.slab_pool.slab_bytes
    }

    #[inline]
    pub fn slab_count(&self) -> usize {
        self.slab_pool.slab_count
    }

    #[inline]
    pub fn registered_slab_count(&self) -> usize {
        self.slab_pool.registered_count
    }

    #[inline]
    pub fn is_using_ioring(&self) -> bool {
        matches!(self.backend, MultiShardBackend::IoRing(_))
    }

    #[inline]
    pub fn has_registered_files(&self) -> bool {
        match &self.backend {
            MultiShardBackend::IoRing(r) => r.has_registered_files(),
            _ => false,
        }
    }

    #[inline]
    pub fn has_registered_slab_ring(&self) -> bool {
        match &self.backend {
            MultiShardBackend::IoRing(r) => {
                r.has_registered_slab_ring() && self.slab_pool.registered_count > 0
            }
            _ => false,
        }
    }

    #[inline]
    pub fn backend_kind(&self) -> DirectIoBackendKind {
        match &self.backend {
            MultiShardBackend::IoRing(_) => DirectIoBackendKind::Win11IoRing,
            #[cfg(unix)]
            MultiShardBackend::PosixPread(_) => DirectIoBackendKind::PortableFileIo,
            #[cfg(not(unix))]
            MultiShardBackend::Overlapped(_) => {
                #[cfg(windows)]
                {
                    DirectIoBackendKind::WinOverlappedDirectIo
                }
                #[cfg(not(windows))]
                {
                    DirectIoBackendKind::PortableFileIo
                }
            }
        }
    }

    #[inline]
    pub fn backend_name(&self) -> &'static str {
        match self.backend_kind() {
            DirectIoBackendKind::Win11IoRing => "Win11-IoRing-MultiShard-RegisteredSlabRing",
            DirectIoBackendKind::WinOverlappedDirectIo => "Win32-Overlapped-MultiShard-DirectIO",
            DirectIoBackendKind::PortableFileIo => "Posix-Pread-MultiShard-IO",
        }
    }

    #[inline]
    pub fn config(&self) -> MultiShardExpertReaderConfig {
        self.config
    }

    #[inline]
    pub fn ioring_stats(&self) -> Option<IoRingStats> {
        match &self.backend {
            MultiShardBackend::IoRing(r) => Some(r.stats()),
            _ => None,
        }
    }

    #[inline]
    pub fn total_fg_batches(&self) -> u64 {
        self.total_fg_batches.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn total_bg_batches(&self) -> u64 {
        self.total_bg_batches.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn total_logical_bytes_read(&self) -> u64 {
        self.total_logical_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn total_aligned_bytes_read(&self) -> u64 {
        self.total_aligned_bytes.load(Ordering::Relaxed)
    }

    /// Returns `true` if `[ptr, ptr + len)` lies strictly inside one of the pre-registered
    /// `RegisteredSlabRing` DMA slabs (useful for verifying zero-copy callbacks).
    #[inline]
    pub fn is_ptr_in_registered_slab(&self, ptr: *const u8, len: usize) -> bool {
        let addr = ptr as usize;
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        self.registered_slab_ranges
            .iter()
            .any(|&(base, cap)| addr >= base && end <= base.saturating_add(cap))
    }

    /// Validates all requests upfront before acquiring slabs or submitting NVMe I/O.
    fn validate_requests(
        &self,
        requests: &[ShardReadRequest],
    ) -> Result<Vec<(DirectIoSpan, usize)>, BwError> {
        let mut aligned = Vec::with_capacity(requests.len());
        for (i, &req) in requests.iter().enumerate() {
            let Some(&shard_len) = self.shard_lens.get(req.shard_idx) else {
                return Err(BwError::InvalidShape(format!(
                    "request[{i}] shard_idx {} out of range ({} opened shards)",
                    req.shard_idx,
                    self.shard_lens.len()
                )));
            };
            let end = req
                .byte_offset
                .checked_add(req.byte_len as u64)
                .ok_or_else(|| {
                    BwError::InvalidShape(format!(
                        "request[{i}] offset={} + len={} overflow",
                        req.byte_offset, req.byte_len
                    ))
                })?;
            if end > shard_len {
                return Err(BwError::InvalidShape(format!(
                    "request[{i}] range {}..{} exceeds shard {} length {}",
                    req.byte_offset, end, req.shard_idx, shard_len
                )));
            }
            aligned.push(req.to_aligned_span()?);
        }
        Ok(aligned)
    }

    /// Executes a single aligned wave directly into caller-provided 4 KiB-aligned buffers
    /// (used for oversized requests `aligned_len > slab_bytes`) and returns actual bytes read.
    fn execute_aligned_wave(
        &self,
        spans: &[DirectIoSpan],
        bufs: &mut [AlignedIoBuffer],
        priority: IoRingPriority,
    ) -> Result<Vec<usize>, BwError> {
        debug_assert_eq!(spans.len(), bufs.len());
        if spans.is_empty() {
            return Ok(Vec::new());
        }

        match &self.backend {
            MultiShardBackend::IoRing(reader) => {
                let mut slices: Vec<&mut [u8]> = bufs
                    .iter_mut()
                    .zip(spans.iter())
                    .map(|(b, s)| &mut b.as_mut_slice()[..s.aligned_len as usize])
                    .collect();
                reader.read_spans_into_slices_with_priority(spans, &mut slices, priority)
            }
            #[cfg(unix)]
            MultiShardBackend::PosixPread(files) => {
                use std::os::unix::fs::FileExt;
                let mut out = Vec::with_capacity(spans.len());
                for (&span, buf) in spans.iter().zip(bufs.iter_mut()) {
                    let file = &files[span.file_id as usize];
                    let target = &mut buf.as_mut_slice()[..span.aligned_len as usize];
                    let mut off = 0usize;
                    while off < target.len() {
                        let n =
                            file.read_at(&mut target[off..], span.sector_offset_4k + off as u64)?;
                        if n == 0 {
                            break;
                        }
                        off += n;
                    }
                    out.push(off);
                }
                Ok(out)
            }
            #[cfg(not(unix))]
            MultiShardBackend::Overlapped(readers) => {
                let mut out = Vec::with_capacity(spans.len());
                for (&span, buf) in spans.iter().zip(bufs.iter_mut()) {
                    out.push(readers[span.file_id as usize].read_span(span, buf)?);
                }
                Ok(out)
            }
        }
    }

    /// Zero-allocation high-QD wave execution directly on a `SlabLeases` guard.
    ///
    /// On Windows 11 `IoRing`, submits ALL spans in ONE high-QD `IoRing` batch directly into the
    /// leased `RegisteredSlabRing` slabs (`IoRingBufferRef::from_registered`).
    /// On Windows `OverlappedDirectIoReader` fallback, groups spans by shard and executes full
    /// high-QD `read_spans_batch_into` across all touched shards in parallel with zero allocations.
    /// On Unix, executes lock-free multi-threaded positioned `pread` (`FileExt::read_at`).
    fn execute_leased_wave(
        &self,
        spans: &[DirectIoSpan],
        leases: &mut SlabLeases<'_>,
        priority: IoRingPriority,
    ) -> Result<Vec<usize>, BwError> {
        debug_assert_eq!(spans.len(), leases.leased.len());
        if spans.is_empty() {
            return Ok(Vec::new());
        }

        match &self.backend {
            MultiShardBackend::IoRing(reader) => {
                let mut slices: Vec<&mut [u8]> = leases
                    .leased
                    .iter_mut()
                    .zip(spans.iter())
                    .map(|((_, b), s)| &mut b.as_mut_slice()[..s.aligned_len as usize])
                    .collect();
                reader.read_spans_into_slices_with_priority(spans, &mut slices, priority)
            }
            #[cfg(unix)]
            MultiShardBackend::PosixPread(files) => {
                use std::os::unix::fs::FileExt;
                let read_one =
                    |span: DirectIoSpan, buf: &mut AlignedIoBuffer| -> Result<usize, BwError> {
                        let file = &files[span.file_id as usize];
                        let target = &mut buf.as_mut_slice()[..span.aligned_len as usize];
                        let mut off = 0usize;
                        while off < target.len() {
                            let n = file
                                .read_at(&mut target[off..], span.sector_offset_4k + off as u64)?;
                            if n == 0 {
                                break;
                            }
                            off += n;
                        }
                        Ok(off)
                    };

                let n = spans.len();
                let workers = n.min(self.config.fallback_threads).max(1);
                if workers <= 1 {
                    let mut out = Vec::with_capacity(n);
                    for (&sp, (_, buf)) in spans.iter().zip(leases.leased.iter_mut()) {
                        out.push(read_one(sp, buf)?);
                    }
                    return Ok(out);
                }

                let chunk_size = n.div_ceil(workers);
                let mut results = vec![0usize; n];
                let mut first_err: Option<BwError> = None;
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for ((sp_chunk, lease_chunk), res_chunk) in spans
                        .chunks(chunk_size)
                        .zip(leases.leased.chunks_mut(chunk_size))
                        .zip(results.chunks_mut(chunk_size))
                    {
                        handles.push(scope.spawn(move || -> Result<(), BwError> {
                            for ((&sp, (_, buf)), out) in sp_chunk
                                .iter()
                                .zip(lease_chunk.iter_mut())
                                .zip(res_chunk.iter_mut())
                            {
                                *out = read_one(sp, buf)?;
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        match h.join() {
                            Ok(Ok(())) => {}
                            Ok(Err(e)) => {
                                if first_err.is_none() {
                                    first_err = Some(e);
                                }
                            }
                            Err(_) => {
                                if first_err.is_none() {
                                    first_err = Some(BwError::DirectIo(
                                        "fallback pread worker thread panicked".into(),
                                    ));
                                }
                            }
                        }
                    }
                });
                if let Some(err) = first_err {
                    return Err(err);
                }
                Ok(results)
            }
            #[cfg(not(unix))]
            MultiShardBackend::Overlapped(readers) => {
                struct ShardBucket {
                    shard_idx: usize,
                    orig_indices: Vec<usize>,
                    slot_ids: Vec<usize>,
                    spans: Vec<DirectIoSpan>,
                    bufs: Vec<AlignedIoBuffer>,
                }

                let n = spans.len();
                let mut buckets: Vec<ShardBucket> = Vec::new();
                let mut shard_to_bucket: Vec<Option<usize>> = vec![None; readers.len()];

                // Move leased `(slot_idx, AlignedIoBuffer)` directly out of `leases.leased` into
                // per-shard buckets with ZERO extra buffer allocations.
                for (i, (slot_idx, buf)) in leases.leased.drain(..).enumerate() {
                    let sp = spans[i];
                    let s_idx = sp.file_id as usize;
                    let b_idx = match shard_to_bucket[s_idx] {
                        Some(idx) => idx,
                        None => {
                            let idx = buckets.len();
                            shard_to_bucket[s_idx] = Some(idx);
                            buckets.push(ShardBucket {
                                shard_idx: s_idx,
                                orig_indices: Vec::new(),
                                slot_ids: Vec::new(),
                                spans: Vec::new(),
                                bufs: Vec::new(),
                            });
                            idx
                        }
                    };
                    buckets[b_idx].orig_indices.push(i);
                    buckets[b_idx].slot_ids.push(slot_idx);
                    buckets[b_idx].spans.push(sp);
                    buckets[b_idx].bufs.push(buf);
                }

                let mut bucket_results: Vec<Vec<usize>> = buckets
                    .iter()
                    .map(|b| vec![0usize; b.spans.len()])
                    .collect();
                let mut first_err: Option<BwError> = None;

                if buckets.len() == 1 {
                    let b = &mut buckets[0];
                    if let Err(e) = readers[b.shard_idx].read_spans_batch_into(
                        &b.spans,
                        &mut b.bufs,
                        &mut bucket_results[0],
                    ) {
                        first_err = Some(e);
                    }
                } else {
                    let max_workers = buckets.len().min(self.config.fallback_threads).max(1);
                    let chunk_len = buckets.len().div_ceil(max_workers);
                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(max_workers);
                        for (b_chunk, r_chunk) in buckets
                            .chunks_mut(chunk_len)
                            .zip(bucket_results.chunks_mut(chunk_len))
                        {
                            handles.push(scope.spawn(move || -> Result<(), BwError> {
                                for (bucket, out_vec) in b_chunk.iter_mut().zip(r_chunk.iter_mut())
                                {
                                    readers[bucket.shard_idx].read_spans_batch_into(
                                        &bucket.spans,
                                        &mut bucket.bufs,
                                        out_vec,
                                    )?;
                                }
                                Ok(())
                            }));
                        }
                        for h in handles {
                            match h.join() {
                                Ok(Ok(())) => {}
                                Ok(Err(e)) => {
                                    if first_err.is_none() {
                                        first_err = Some(e);
                                    }
                                }
                                Err(_) => {
                                    if first_err.is_none() {
                                        first_err = Some(BwError::DirectIo(
                                            "fallback overlapped worker thread panicked".into(),
                                        ));
                                    }
                                }
                            }
                        }
                    });
                }

                // Always restore EVERY `(slot_idx, AlignedIoBuffer)` back into `leases.leased` in
                // original wave order (even if an error occurred, so `SlabLeases::drop` returns them!).
                let mut restored: Vec<Option<(usize, AlignedIoBuffer)>> =
                    (0..n).map(|_| None).collect();
                let mut results = vec![0usize; n];
                for (bucket, out_vec) in buckets.into_iter().zip(bucket_results) {
                    for (((orig_i, slot_id), buf), bytes) in bucket
                        .orig_indices
                        .into_iter()
                        .zip(bucket.slot_ids)
                        .zip(bucket.bufs)
                        .zip(out_vec)
                    {
                        restored[orig_i] = Some((slot_id, buf));
                        results[orig_i] = bytes;
                    }
                }
                for item in restored {
                    leases.leased.push(item.expect("all leased slabs restored"));
                }

                if let Some(err) = first_err {
                    return Err(err);
                }
                Ok(results)
            }
        }
    }

    /// Reads a batch of arbitrary unaligned multi-shard expert slices into caller `outputs`,
    /// automatically aligning every `(shard_idx, byte_offset, byte_len)` to 4 KiB sector
    /// boundaries, submitting all requests in high-QD `IoRing` waves into `RegisteredSlabRing`
    /// slabs, and extracting `[head_pad .. head_pad + byte_len]` directly into `outputs[i]`.
    ///
    /// Enforces strict `FgCritical` priority over `BgWarm`.
    pub fn read_unaligned_batch(
        &self,
        requests: &[ShardReadRequest],
        priority: IoRingPriority,
        outputs: &mut [&mut [u8]],
    ) -> Result<IoRingBatchStats, BwError> {
        if requests.len() != outputs.len() {
            return Err(BwError::InvalidShape(format!(
                "read_unaligned_batch mismatch: {} requests vs {} output slices",
                requests.len(),
                outputs.len()
            )));
        }

        let start_time = Instant::now();
        let used_ioring = self.is_using_ioring();
        let registered_slab_ring_active = self.has_registered_slab_ring();
        if requests.is_empty() {
            return Ok(IoRingBatchStats {
                used_ioring,
                registered_slab_ring_active,
                priority,
                ..Default::default()
            });
        }

        for (i, (req, out)) in requests.iter().zip(outputs.iter()).enumerate() {
            if out.len() < req.byte_len {
                return Err(BwError::InvalidShape(format!(
                    "read_unaligned_batch outputs[{i}] len {} < request byte_len {}",
                    out.len(),
                    req.byte_len
                )));
            }
        }
        let aligned = self.validate_requests(requests)?;

        let _fg_guard = if priority == IoRingPriority::FgCritical {
            Some(self.slab_pool.enter_fg_critical())
        } else {
            None
        };

        let before_stats = self.ioring_stats();
        let slab_cap = self.slab_pool.slab_bytes as u64;

        // Expand every non-zero request into 1 (normal) or N (oversized > slab_bytes) 4 KiB-aligned
        // slab read tasks, so even multi-tens-of-MiB slices stream at full QD through registered slabs!
        struct SlabChunkTask {
            req_idx: usize,
            span: DirectIoSpan,
            src_off: usize,
            dst_off: usize,
            copy_len: usize,
            is_oversized: bool,
        }

        let mut tasks = Vec::with_capacity(requests.len());
        let mut oversized_requests = 0usize;
        let mut total_logical_bytes = 0u64;

        for (req_idx, (&req, &(span, head_pad))) in requests.iter().zip(aligned.iter()).enumerate() {
            if req.byte_len == 0 {
                continue;
            }
            total_logical_bytes += req.byte_len as u64;

            if span.aligned_len <= slab_cap {
                tasks.push(SlabChunkTask {
                    req_idx,
                    span,
                    src_off: head_pad,
                    dst_off: 0,
                    copy_len: req.byte_len,
                    is_oversized: false,
                });
            } else {
                oversized_requests += 1;
                let req_start = req.byte_offset;
                let req_end = req.byte_offset + req.byte_len as u64;
                let mut pos = span.sector_offset_4k;
                let aligned_end = span.sector_offset_4k + span.aligned_len;
                while pos < aligned_end {
                    let chunk_len = (aligned_end - pos).min(slab_cap);
                    let chunk_end = pos + chunk_len;
                    let ov_start = pos.max(req_start);
                    let ov_end = chunk_end.min(req_end);
                    let copy_len = (ov_end - ov_start) as usize;
                    tasks.push(SlabChunkTask {
                        req_idx,
                        span: DirectIoSpan {
                            file_id: span.file_id,
                            sector_offset_4k: pos,
                            aligned_len: chunk_len,
                            lead_pad: (ov_start - pos) as u32,
                            exact_len: copy_len as u64,
                        },
                        src_off: (ov_start - pos) as usize,
                        dst_off: (ov_start - req_start) as usize,
                        copy_len,
                        is_oversized: true,
                    });
                    pos = chunk_end;
                }
            }
        }

        let wave_qd_cap = match priority {
            IoRingPriority::FgCritical => self.effective_qd.min(self.slab_pool.slab_count).max(1),
            IoRingPriority::BgWarm => bg_warm_qd_cap(self.effective_qd)
                .min(self.slab_pool.bg_slab_cap)
                .max(1),
        };

        let mut waves_submitted = 0usize;
        let mut aligned_bytes_read = 0u64;
        let mut registered_slab_hits = 0usize;
        let mut cursor = 0usize;

        while cursor < tasks.len() {
            let remaining = tasks.len() - cursor;
            let desired = remaining.min(wave_qd_cap);
            let mut leases = self.slab_pool.lease_wave(desired, priority);
            let wave_len = leases.leased.len();
            let wave_tasks = &tasks[cursor..cursor + wave_len];

            let wave_spans: Vec<DirectIoSpan> = wave_tasks.iter().map(|t| t.span).collect();
            let bytes_read = self.execute_leased_wave(&wave_spans, &mut leases, priority)?;
            waves_submitted += 1;

            for ((task, (slot_idx, buf)), n_read) in wave_tasks
                .iter()
                .zip(leases.leased.iter())
                .zip(bytes_read)
            {
                aligned_bytes_read += n_read as u64;
                if *slot_idx < self.slab_pool.registered_count && !task.is_oversized {
                    registered_slab_hits += 1;
                }
                let need = task.src_off + task.copy_len;
                if n_read < need {
                    return Err(BwError::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!(
                            "short NVMe read for request[{}] shard {}: read {} bytes, needed >= {}",
                            task.req_idx, task.span.file_id, n_read, need
                        ),
                    )));
                }
                let src = &buf.as_slice()[task.src_off..need];
                outputs[task.req_idx][task.dst_off..task.dst_off + task.copy_len]
                    .copy_from_slice(src);
            }

            // Explicitly release slab leases at wave end before starting the next wave.
            drop(leases);
            cursor += wave_len;
        }

        let after_stats = self.ioring_stats();
        let (submit_syscalls, physical_sqes_submitted) = match (before_stats, after_stats) {
            (Some(b), Some(a)) => (
                a.submit_syscalls.saturating_sub(b.submit_syscalls),
                a.physical_sqes_submitted
                    .saturating_sub(b.physical_sqes_submitted),
            ),
            _ => (0, 0),
        };

        self.record_batch_counters(priority, total_logical_bytes, aligned_bytes_read);

        Ok(IoRingBatchStats {
            request_count: requests.len(),
            logical_bytes: total_logical_bytes,
            aligned_bytes_read,
            waves_submitted,
            submit_syscalls,
            physical_sqes_submitted,
            registered_slab_hits,
            oversized_requests,
            used_ioring,
            registered_slab_ring_active,
            priority,
            elapsed_us: start_time.elapsed().as_micros() as u64,
        })
    }

    /// Zero-copy streaming batch read directly from pre-registered `RegisteredSlabRing` slabs.
    ///
    /// Submits all requests in high-QD `IoRing` waves (QD up to 64, chunked safely when
    /// `requests.len() > ring_depth`) into `RegisteredSlabRing` slabs and invokes
    /// `on_slice(req_idx, exact_bytes)` directly on each slab's `[head_pad .. head_pad + byte_len]`
    /// slice with **zero DDR5 bounce copies**!
    ///
    /// Callbacks run in strict request order (`req_idx = 0..requests.len()`) AFTER the `IoRing`
    /// submission lock is released, so concurrent `FgCritical` reads are never blocked by `BgWarm`
    /// callback compute (e.g., GEMV or `OfloTile128` repack).
    pub fn with_registered_slab_batch<F>(
        &self,
        requests: &[ShardReadRequest],
        priority: IoRingPriority,
        mut on_slice: F,
    ) -> Result<IoRingBatchStats, BwError>
    where
        F: FnMut(usize, &[u8]),
    {
        self.try_with_registered_slab_wave(requests, priority, |wave| {
            for &(req_idx, bytes) in wave {
                on_slice(req_idx, bytes);
            }
            Ok(())
        })
    }

    /// Fallible variant of [`Self::with_registered_slab_batch`]. Returning `Err(e)` from
    /// `on_slice` cleanly aborts remaining waves and releases all slab leases immediately.
    pub fn try_with_registered_slab_batch<F>(
        &self,
        requests: &[ShardReadRequest],
        priority: IoRingPriority,
        mut on_slice: F,
    ) -> Result<IoRingBatchStats, BwError>
    where
        F: FnMut(usize, &[u8]) -> Result<(), BwError>,
    {
        self.try_with_registered_slab_wave(requests, priority, |wave| {
            for &(req_idx, bytes) in wave {
                on_slice(req_idx, bytes)?;
            }
            Ok(())
        })
    }

    /// Zero-copy wave callback delivering ALL completed slices of each high-QD wave
    /// simultaneously (`&[(req_idx, exact_bytes)]`) while pinned in `RegisteredSlabRing` slabs.
    ///
    /// Ideal for parallel multi-core GEMV or parallel `OfloTile128` repack across all cold MoE
    /// experts loaded in a wave with **zero DDR5 bounce copies**.
    pub fn with_registered_slab_wave<F>(
        &self,
        requests: &[ShardReadRequest],
        priority: IoRingPriority,
        mut on_wave: F,
    ) -> Result<IoRingBatchStats, BwError>
    where
        F: FnMut(&[(usize, &[u8])]),
    {
        self.try_with_registered_slab_wave(requests, priority, |wave| {
            on_wave(wave);
            Ok(())
        })
    }

    /// Fallible zero-copy wave callback delivering `&[(req_idx, exact_bytes)]` directly from
    /// `RegisteredSlabRing` slabs.
    pub fn try_with_registered_slab_wave<F>(
        &self,
        requests: &[ShardReadRequest],
        priority: IoRingPriority,
        mut on_wave: F,
    ) -> Result<IoRingBatchStats, BwError>
    where
        F: FnMut(&[(usize, &[u8])]) -> Result<(), BwError>,
    {
        let start_time = Instant::now();
        let used_ioring = self.is_using_ioring();
        let registered_slab_ring_active = self.has_registered_slab_ring();
        if requests.is_empty() {
            return Ok(IoRingBatchStats {
                used_ioring,
                registered_slab_ring_active,
                priority,
                ..Default::default()
            });
        }

        let aligned = self.validate_requests(requests)?;
        let _fg_guard = if priority == IoRingPriority::FgCritical {
            Some(self.slab_pool.enter_fg_critical())
        } else {
            None
        };

        let before_stats = self.ioring_stats();
        let slab_cap = self.slab_pool.slab_bytes as u64;
        let wave_qd_cap = match priority {
            IoRingPriority::FgCritical => self.effective_qd.min(self.slab_pool.slab_count).max(1),
            IoRingPriority::BgWarm => bg_warm_qd_cap(self.effective_qd)
                .min(self.slab_pool.bg_slab_cap)
                .max(1),
        };

        let mut waves_submitted = 0usize;
        let mut total_logical_bytes = 0u64;
        let mut aligned_bytes_read = 0u64;
        let mut registered_slab_hits = 0usize;
        let mut oversized_requests = 0usize;

        let mut cursor = 0usize;
        while cursor < requests.len() {
            // Deliver contiguous zero-length requests directly without leasing slabs.
            if requests[cursor].byte_len == 0 {
                let mut empty_wave = Vec::new();
                while cursor < requests.len() && requests[cursor].byte_len == 0 {
                    empty_wave.push((cursor, &[][..]));
                    cursor += 1;
                }
                on_wave(&empty_wave)?;
                continue;
            }

            // Oversized request (`aligned_len > slab_bytes`): allocate a 4 KiB-aligned direct DMA
            // buffer so we still deliver a single contiguous zero-bounce slice with no model-size cap!
            if aligned[cursor].0.aligned_len > slab_cap {
                self.slab_pool.wait_if_bg_preempted(priority);
                let req = requests[cursor];
                let (span, head_pad) = aligned[cursor];
                let mut big_buf = AlignedIoBuffer::alloc_4k(span.aligned_len as usize)?;
                let n_read = self.execute_aligned_wave(
                    &[span],
                    std::slice::from_mut(&mut big_buf),
                    priority,
                )?[0];
                waves_submitted += 1;
                oversized_requests += 1;
                total_logical_bytes += req.byte_len as u64;
                aligned_bytes_read += n_read as u64;
                let need = head_pad + req.byte_len;
                if n_read < need {
                    return Err(BwError::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!(
                            "short NVMe read for oversized request[{cursor}] shard {}: read {n_read}, needed >= {need}",
                            req.shard_idx
                        ),
                    )));
                }
                let slice = &big_buf.as_slice()[head_pad..need];
                on_wave(&[(cursor, slice)])?;
                cursor += 1;
                continue;
            }

            // Count contiguous standard-sized non-empty requests eligible for a single high-QD wave.
            let mut run_end = cursor;
            while run_end < requests.len()
                && (run_end - cursor) < wave_qd_cap
                && requests[run_end].byte_len > 0
                && aligned[run_end].0.aligned_len <= slab_cap
            {
                run_end += 1;
            }
            let desired = run_end - cursor;
            let mut leases = self.slab_pool.lease_wave(desired, priority);
            let wave_len = leases.leased.len();
            let wave_range = cursor..cursor + wave_len;

            let wave_spans: Vec<DirectIoSpan> =
                wave_range.clone().map(|i| aligned[i].0).collect();
            let bytes_read = self.execute_leased_wave(&wave_spans, &mut leases, priority)?;
            waves_submitted += 1;

            // Validate every completed slab in the wave and build zero-copy borrowed slices.
            let mut wave_slices: Vec<(usize, &[u8])> = Vec::with_capacity(wave_len);
            for ((req_idx, (slot_idx, buf)), n_read) in wave_range
                .clone()
                .zip(leases.leased.iter())
                .zip(bytes_read)
            {
                let req = requests[req_idx];
                let head_pad = aligned[req_idx].1;
                total_logical_bytes += req.byte_len as u64;
                aligned_bytes_read += n_read as u64;
                if *slot_idx < self.slab_pool.registered_count {
                    registered_slab_hits += 1;
                }
                let need = head_pad + req.byte_len;
                if n_read < need {
                    return Err(BwError::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!(
                            "short NVMe read for request[{req_idx}] shard {}: read {n_read}, needed >= {need}",
                            req.shard_idx
                        ),
                    )));
                }
                wave_slices.push((req_idx, &buf.as_slice()[head_pad..need]));
            }

            // Execute caller callback directly on the registered slabs (IoRing lock already released!).
            on_wave(&wave_slices)?;

            drop(leases);
            cursor += wave_len;
        }

        let after_stats = self.ioring_stats();
        let (submit_syscalls, physical_sqes_submitted) = match (before_stats, after_stats) {
            (Some(b), Some(a)) => (
                a.submit_syscalls.saturating_sub(b.submit_syscalls),
                a.physical_sqes_submitted
                    .saturating_sub(b.physical_sqes_submitted),
            ),
            _ => (0, 0),
        };

        self.record_batch_counters(priority, total_logical_bytes, aligned_bytes_read);

        Ok(IoRingBatchStats {
            request_count: requests.len(),
            logical_bytes: total_logical_bytes,
            aligned_bytes_read,
            waves_submitted,
            submit_syscalls,
            physical_sqes_submitted,
            registered_slab_hits,
            oversized_requests,
            used_ioring,
            registered_slab_ring_active,
            priority,
            elapsed_us: start_time.elapsed().as_micros() as u64,
        })
    }

    fn record_batch_counters(
        &self,
        priority: IoRingPriority,
        logical_bytes: u64,
        aligned_bytes: u64,
    ) {
        match priority {
            IoRingPriority::FgCritical => {
                self.total_fg_batches.fetch_add(1, Ordering::Relaxed);
            }
            IoRingPriority::BgWarm => {
                self.total_bg_batches.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.total_logical_bytes
            .fetch_add(logical_bytes, Ordering::Relaxed);
        self.total_aligned_bytes
            .fetch_add(aligned_bytes, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::Arc;
    use std::time::Duration;

    fn make_deterministic_shards(
        dir: &Path,
        sizes: &[usize],
    ) -> (Vec<std::path::PathBuf>, Vec<Vec<u8>>) {
        let mut paths = Vec::with_capacity(sizes.len());
        let mut payloads = Vec::with_capacity(sizes.len());
        for (s_idx, &len) in sizes.iter().enumerate() {
            let path = dir.join(format!("shard_{s_idx:02}.gguf"));
            let mut data = vec![0u8; len];
            for (i, b) in data.iter_mut().enumerate() {
                *b = ((i
                    .wrapping_mul(131)
                    .wrapping_add((i >> 8).wrapping_mul(17))
                    .wrapping_add(s_idx.wrapping_mul(53)))
                    & 0xFF) as u8;
            }
            let mut f = File::create(&path).expect("create shard");
            f.write_all(&data).expect("write shard");
            f.sync_all().expect("sync shard");
            paths.push(path);
            payloads.push(data);
        }
        (paths, payloads)
    }

    #[test]
    fn test_multi_shard_unaligned_batch_and_zero_copy_registered_slab_parity() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Mix of 4K-aligned and non-4K-aligned shard lengths (testing partial EOF sectors!).
        let sizes = [262_144, 199_111, 327_680, 135_791];
        let (paths, payloads) = make_deterministic_shards(dir.path(), &sizes);

        let cfg = MultiShardExpertReaderConfig::with_slab_layout(32, 64 * 1024, 16);
        let reader =
            IoRingMultiShardExpertReader::open_with_config(&paths, cfg).expect("open multi-shard");

        assert_eq!(reader.shard_count(), 4);
        for (i, &sz) in sizes.iter().enumerate() {
            assert_eq!(reader.shard_len(i), Some(sz as u64));
        }
        assert_eq!(reader.slab_bytes(), 64 * 1024);
        assert_eq!(reader.slab_count(), 16);

        // Build 12 unaligned requests spanning all 4 shards, including 0-byte, partial EOF,
        // overlapping, and cross-4K-boundary requests (all <= 16 slabs -> 1 wave!).
        let requests = vec![
            ShardReadRequest::new(0, 13, 5_000),
            ShardReadRequest::new(1, 199_111 - 777, 777), // exact partial EOF sector!
            ShardReadRequest::new(2, 4095, 12_345),       // starts 1 byte before 4K boundary
            ShardReadRequest::new(3, 0, 135_791 - 4096),  // oversized > 64 KiB slab!
            ShardReadRequest::new(0, 100_000, 0),         // zero-length request
            ShardReadRequest::new(2, 8192, 16_384),       // strictly 4K aligned
            ShardReadRequest::new(1, 4096 + 77, 33_333),
            ShardReadRequest::new(3, 135_791 - 1, 1),     // last single byte of shard 3
            ShardReadRequest::new(0, 13, 5_000),          // duplicate overlapping request
            ShardReadRequest::new(2, 300_000, 27_680),    // exact aligned EOF
        ];

        // 1. Verify `read_unaligned_batch` byte-exactness
        let mut owned_outs: Vec<Vec<u8>> = requests.iter().map(|r| vec![0u8; r.byte_len]).collect();
        let mut out_slices: Vec<&mut [u8]> =
            owned_outs.iter_mut().map(|v| v.as_mut_slice()).collect();
        let stats = reader
            .read_unaligned_batch(&requests, IoRingPriority::FgCritical, &mut out_slices)
            .expect("read_unaligned_batch");
        assert_eq!(stats.request_count, requests.len());
        assert_eq!(stats.oversized_requests, 1);
        assert_eq!(stats.priority, IoRingPriority::FgCritical);

        for (i, req) in requests.iter().enumerate() {
            let off = req.byte_offset as usize;
            let expected = &payloads[req.shard_idx][off..off + req.byte_len];
            assert_eq!(owned_outs[i].as_slice(), expected, "mismatch on req[{i}]");
        }

        // 2. Verify zero-copy `with_registered_slab_batch` byte-exactness AND slab pointer locality!
        let mut seen = vec![false; requests.len()];
        let mut registered_ptr_hits = 0usize;
        let zc_stats = reader
            .with_registered_slab_batch(&requests, IoRingPriority::FgCritical, |idx, bytes| {
                assert!(!seen[idx], "duplicate callback for idx {idx}");
                seen[idx] = true;
                let req = requests[idx];
                let off = req.byte_offset as usize;
                let expected = &payloads[req.shard_idx][off..off + req.byte_len];
                assert_eq!(bytes, expected, "zero-copy mismatch on req[{idx}]");
                if req.byte_len > 0 && reader.is_ptr_in_registered_slab(bytes.as_ptr(), bytes.len())
                {
                    registered_ptr_hits += 1;
                }
            })
            .expect("with_registered_slab_batch");

        assert!(seen.iter().all(|&s| s));
        assert_eq!(zc_stats.oversized_requests, 1);
        if reader.has_registered_slab_ring() {
            // All 8 non-empty standard-sized requests must have landed directly inside
            // RegisteredSlabRing slabs with ZERO DDR5 bounce copy!
            assert_eq!(registered_ptr_hits, 8);
            assert_eq!(zc_stats.registered_slab_hits, 8);
            assert!(zc_stats.used_ioring);
            assert!(zc_stats.registered_slab_ring_active);
        }

        // 3. Verify clean fallback backend (`prefer_ioring: false`) produces byte-exact parity!
        let mut fb_cfg = cfg;
        fb_cfg.prefer_ioring = false;
        let fb_reader =
            IoRingMultiShardExpertReader::open_with_config(&paths, fb_cfg).expect("open fallback");
        assert!(!fb_reader.is_using_ioring());

        let mut fb_outs: Vec<Vec<u8>> = requests.iter().map(|r| vec![0u8; r.byte_len]).collect();
        let mut fb_slices: Vec<&mut [u8]> = fb_outs.iter_mut().map(|v| v.as_mut_slice()).collect();
        let fb_stats = fb_reader
            .read_unaligned_batch(&requests, IoRingPriority::FgCritical, &mut fb_slices)
            .expect("fallback read_unaligned_batch");
        assert!(!fb_stats.used_ioring);
        for (i, req) in requests.iter().enumerate() {
            let off = req.byte_offset as usize;
            assert_eq!(
                fb_outs[i].as_slice(),
                &payloads[req.shard_idx][off..off + req.byte_len],
                "fallback mismatch on req[{i}]"
            );
        }
    }

    #[test]
    fn test_multi_shard_high_qd_single_wave_and_chunked_overflow() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sizes = [512 * 1024, 512 * 1024];
        let (paths, payloads) = make_deterministic_shards(dir.path(), &sizes);

        // Configure QD=64, 32 slabs of 32 KiB each.
        let cfg = MultiShardExpertReaderConfig::with_slab_layout(64, 32 * 1024, 32);
        let reader =
            IoRingMultiShardExpertReader::open_with_config(&paths, cfg).expect("open multi-shard");

        // Case A: 32 requests (== slab_count) -> MUST execute in ONE single high-QD wave!
        let single_wave_reqs: Vec<ShardReadRequest> = (0..32)
            .map(|i| ShardReadRequest::new(i % 2, (i as u64) * 12_347 + 19, 9_876))
            .collect();
        let mut wave_count = 0usize;
        let stats_single = reader
            .with_registered_slab_wave(&single_wave_reqs, IoRingPriority::FgCritical, |wave| {
                wave_count += 1;
                assert_eq!(wave.len(), 32);
                for &(idx, bytes) in wave {
                    let req = single_wave_reqs[idx];
                    let off = req.byte_offset as usize;
                    assert_eq!(bytes, &payloads[req.shard_idx][off..off + req.byte_len]);
                }
            })
            .expect("single high-QD wave");
        assert_eq!(wave_count, 1);
        assert_eq!(stats_single.waves_submitted, 1);

        // Case B: 80 requests (> slab_count=32) -> chunked cleanly into 3 waves (32 + 32 + 16)!
        let chunked_reqs: Vec<ShardReadRequest> = (0..80)
            .map(|i| ShardReadRequest::new(i % 2, ((i % 32) as u64) * 11_111 + 333, 7_777))
            .collect();
        let mut outs: Vec<Vec<u8>> = chunked_reqs
            .iter()
            .map(|r| vec![0u8; r.byte_len])
            .collect();
        let mut out_slices: Vec<&mut [u8]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
        let stats_chunked = reader
            .read_unaligned_batch(&chunked_reqs, IoRingPriority::FgCritical, &mut out_slices)
            .expect("chunked high-QD batch");
        assert_eq!(stats_chunked.waves_submitted, 3);
        for (i, req) in chunked_reqs.iter().enumerate() {
            let off = req.byte_offset as usize;
            assert_eq!(
                outs[i].as_slice(),
                &payloads[req.shard_idx][off..off + req.byte_len]
            );
        }
    }

    #[test]
    fn test_multi_shard_fg_critical_preempts_bg_warm_without_stalling() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sizes = [1024 * 1024, 1024 * 1024];
        let (paths, payloads) = make_deterministic_shards(dir.path(), &sizes);

        // 16 slabs -> BgWarm capped at 4 slabs, leaving >= 12 slabs free for FgCritical!
        let cfg = MultiShardExpertReaderConfig::with_slab_layout(32, 64 * 1024, 16);
        let reader = Arc::new(
            IoRingMultiShardExpertReader::open_with_config(&paths, cfg).expect("open multi-shard"),
        );

        let bg_reqs: Vec<ShardReadRequest> = (0..40)
            .map(|i| ShardReadRequest::new(i % 2, ((i % 16) as u64) * 40_000 + 77, 16_384))
            .collect();
        let fg_reqs: Vec<ShardReadRequest> = (0..8)
            .map(|i| ShardReadRequest::new(i % 2, (i as u64) * 65_536 + 511, 24_576))
            .collect();

        let bg_started = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::new(AtomicBool::new(false));
        let bg_waves_done = Arc::new(AtomicUsize::new(0));

        let reader_bg = Arc::clone(&reader);
        let bg_started_t = Arc::clone(&bg_started);
        let stop_bg_t = Arc::clone(&stop_bg);
        let bg_waves_done_t = Arc::clone(&bg_waves_done);

        let bg_handle = std::thread::spawn(move || {
            while !stop_bg_t.load(Ordering::Relaxed) {
                let res = reader_bg.with_registered_slab_wave(
                    &bg_reqs,
                    IoRingPriority::BgWarm,
                    |wave| {
                        // BgWarm must NEVER lease more than slab_count / 4 (= 4) slabs per wave!
                        assert!(
                            wave.len() <= 4,
                            "BgWarm exceeded QD/4 slab cap: got {} > 4",
                            wave.len()
                        );
                        bg_started_t.store(true, Ordering::Release);
                        bg_waves_done_t.fetch_add(1, Ordering::Relaxed);
                        // Simulate background Tier-2 repack/compute work on leased slabs:
                        // because IoRing lock is released and >= 12 slabs stay free, FgCritical
                        // must STILL complete immediately!
                        std::thread::sleep(Duration::from_millis(2));
                    },
                );
                res.expect("BgWarm batch");
            }
        });

        // Wait briefly for BgWarm to start holding its 4 slabs and sleeping inside callback.
        let wait_start = Instant::now();
        while !bg_started.load(Ordering::Acquire) && wait_start.elapsed() < Duration::from_secs(2) {
            std::thread::yield_now();
        }

        // Fire 10 FgCritical decode-miss bursts while BgWarm is active!
        for _ in 0..10 {
            let stats = reader
                .with_registered_slab_batch(&fg_reqs, IoRingPriority::FgCritical, |idx, bytes| {
                    let req = fg_reqs[idx];
                    let off = req.byte_offset as usize;
                    assert_eq!(bytes, &payloads[req.shard_idx][off..off + req.byte_len]);
                })
                .expect("FgCritical burst");
            // All 8 FgCritical requests fit inside the >= 12 free slabs in ONE wave!
            assert_eq!(stats.waves_submitted, 1);
            assert_eq!(stats.priority, IoRingPriority::FgCritical);
        }

        stop_bg.store(true, Ordering::Relaxed);
        bg_handle.join().expect("join bg");

        assert!(reader.total_fg_batches() >= 10);
        assert!(reader.total_bg_batches() >= 1);
    }

    #[test]
    fn test_multi_shard_8mib_registered_slabs_and_zero_handle_memory_leaks() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Single 1 MiB shard is enough to test opening & registering 8 MiB slabs without writing huge temp files.
        let sizes = [512 * 1024, 512 * 1024];
        let (paths, payloads) = make_deterministic_shards(dir.path(), &sizes);

        // Verify 8 MiB slab configuration registers cleanly on Win11 IoRing.
        let big_slab_cfg = MultiShardExpertReaderConfig::with_slab_layout(32, 8 * 1024 * 1024, 8);
        {
            let reader = IoRingMultiShardExpertReader::open_with_config(&paths, big_slab_cfg)
                .expect("open 8 MiB slab reader");
            assert_eq!(reader.slab_bytes(), 8 * 1024 * 1024);
            let reqs = [
                ShardReadRequest::new(0, 123, 250_000),
                ShardReadRequest::new(1, 50_001, 250_000),
            ];
            let stats = reader
                .with_registered_slab_batch(&reqs, IoRingPriority::FgCritical, |i, bytes| {
                    let r = reqs[i];
                    let off = r.byte_offset as usize;
                    assert_eq!(bytes, &payloads[r.shard_idx][off..off + r.byte_len]);
                })
                .expect("8 MiB slab read");
            assert_eq!(stats.waves_submitted, 1);
            if reader.is_using_ioring() {
                assert!(
                    reader.has_registered_slab_ring(),
                    "expected 8 MiB RegisteredSlabRing active on Win11 IoRing"
                );
                assert_eq!(stats.registered_slab_hits, 2);
            }
        }

        // Verify zero handle leaks across 25 repeated open/read/drop cycles!
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            extern "system" {
                fn GetCurrentProcess() -> isize;
                fn GetProcessHandleCount(hProcess: isize, pdwHandleCount: *mut u32) -> i32;
            }
            let get_handles = || -> u32 {
                let mut count = 0u32;
                let ok = unsafe { GetProcessHandleCount(GetCurrentProcess(), &mut count) };
                assert_ne!(ok, 0);
                count
            };

            let small_cfg = MultiShardExpertReaderConfig::with_slab_layout(16, 64 * 1024, 8);
            // Warm up once before measuring baseline handles.
            {
                let r = IoRingMultiShardExpertReader::open_with_config(&paths, small_cfg)
                    .expect("warmup");
                let _ = r.with_registered_slab_batch(
                    &[ShardReadRequest::new(0, 17, 8192)],
                    IoRingPriority::FgCritical,
                    |_, _| {},
                );
            }
            let before_handles = get_handles();
            for _ in 0..50 {
                let r = IoRingMultiShardExpertReader::open_with_config(&paths, small_cfg)
                    .expect("cycle open");
                r.with_registered_slab_batch(
                    &[
                        ShardReadRequest::new(0, 17, 8192),
                        ShardReadRequest::new(1, 4099, 8192),
                    ],
                    IoRingPriority::FgCritical,
                    |_, _| {},
                )
                .expect("cycle read");
            }
            let after_handles = get_handles();
            // Even a single leaked handle per cycle across 50 cycles (2 shards + 1 IoRing = 150
            // handles) produces >= 50 net handles, while parallel sibling test threads in the same
            // process can transiently open ~15-30 file/IoRing handles during the loop.
            let leaked = after_handles.saturating_sub(before_handles);
            assert!(
                leaked < 45,
                "possible handle leak across 50 multi-shard cycles: before={before_handles}, after={after_handles}"
            );
        }
    }

    #[test]
    fn test_multi_shard_bounds_and_error_validation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sizes = [8192];
        let (paths, _) = make_deterministic_shards(dir.path(), &sizes);

        // Empty paths error
        let empty: [&Path; 0] = [];
        assert!(IoRingMultiShardExpertReader::open(&empty).is_err());

        let cfg = MultiShardExpertReaderConfig::with_slab_layout(8, 16 * 1024, 4);
        let reader = IoRingMultiShardExpertReader::open_with_config(&paths, cfg).expect("open");

        // Out-of-range shard_idx
        let err = reader.with_registered_slab_batch(
            &[ShardReadRequest::new(1, 0, 16)],
            IoRingPriority::FgCritical,
            |_, _| {},
        );
        assert!(err.is_err());

        // Past EOF
        let err = reader.with_registered_slab_batch(
            &[ShardReadRequest::new(0, 8190, 16)],
            IoRingPriority::FgCritical,
            |_, _| {},
        );
        assert!(err.is_err());

        // Fallible callback early abort releases all slabs cleanly
        let abort_err = reader.try_with_registered_slab_batch(
            &[
                ShardReadRequest::new(0, 0, 100),
                ShardReadRequest::new(0, 100, 100),
            ],
            IoRingPriority::FgCritical,
            |idx, _| {
                if idx == 0 {
                    Err(BwError::InvalidShape("intentional abort".into()))
                } else {
                    Ok(())
                }
            },
        );
        assert!(abort_err.is_err());

        // Reader must still be completely usable with all 4 slabs returned!
        let stats = reader
            .with_registered_slab_batch(
                &[
                    ShardReadRequest::new(0, 0, 100),
                    ShardReadRequest::new(0, 100, 100),
                    ShardReadRequest::new(0, 200, 100),
                    ShardReadRequest::new(0, 300, 100),
                ],
                IoRingPriority::FgCritical,
                |_, _| {},
            )
            .expect("reader healthy after abort");
        assert_eq!(stats.waves_submitted, 1);
    }
}
