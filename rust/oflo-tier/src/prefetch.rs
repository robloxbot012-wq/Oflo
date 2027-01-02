//! Pre-Layer-0 Prompt PLE/Engram Prefetcher & Async Layer `L+1` NVMe -> PinnedRAM Coordinator.
//!
//! Wires `oflo-bw` (`OfloBwFile`, `NvmeDirectReader`, `PleEngramPrefetcher`, `AlignedBufferPool`)
//! directly into `PinnedRamPool` and `MoeExpertCache`:
//! - **Pre-Layer-0 Batch Prompt PLE/Engram Prefetch**: launches deduplicated, LBA-sorted 4 KiB
//!   `IoRing` / `PrefetchVirtualMemory` lookup batches before Layer 0 compute begins.
//! - **Synchronous & Asynchronous Layer `L+1` Cold-Expert Prefetch (`AsyncLayerPrefetcher`)**:
//!   dedicated non-blocking background NVMe I/O thread that coalesces contiguous 4 KiB-aligned
//!   `[gate, up, down]` expert slabs from `.oflo-bw` into Tier-2 `PinnedRamPool` while holding
//!   ZERO mutexes during NVMe I/O (`NvmeDirectIo -> InFlightNvmeToRam -> PinnedRam`), with full
//!   ABA generation validation, in-flight deduplication, stale-layer cancellation, and reusable
//!   4 KiB aligned I/O buffers.

use crate::moe_cache::MoeExpertCache;
use crate::moe_lookahead::LookaheadPrefetchRequest;
use crate::pinned_pool::{PinnedRamPool, PinnedSlabHandle};
use crate::TierError;
use oflo_bw::engram_ple::{
    prefetch_prompt_batch_ple_engram as bw_prefetch_prompt_batch_ple_engram, AlignedBufferPool,
    AsyncPromptPrefetchHandle, NgramHashScheme, PleEngramPrefetcher, PromptPleEngramBatch,
    PromptPrefetchConfig,
};
use oflo_bw::{BwError, NvmeDirectReader, OfloBwFile};
use oflo_tensor::{align_up_4k, DirectIoSpan, ExpertKey, ExpertResidency, SECTOR_SIZE_4K};
use rustc_hash::FxHashSet;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Completed NVMe -> PinnedRAM prefetch ticket holding the live `PinnedSlabHandle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefetchedExpertSlab {
    pub key: ExpertKey,
    pub io_ticket: u64,
    pub handle: PinnedSlabHandle,
    pub exact_bytes: u32,
}

/// Telemetry snapshot for synchronous coordinator operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoordinatorTelemetry {
    pub ple_batches_launched: u64,
    pub sync_expert_slabs_prefetched: u64,
    pub sync_coalesced_io_ops: u64,
    pub sync_nvme_bytes_read: u64,
    pub buffer_pool_allocs: u64,
    pub buffer_pool_reuses: u64,
}

/// Internal descriptor for one queued expert slab NVMe -> PinnedRAM transfer.
#[derive(Debug, Clone, Copy)]
struct PendingExpertJob {
    key: ExpertKey,
    io_ticket: u64,
    handle: PinnedSlabHandle,
    span: DirectIoSpan,
    exact_bytes: u32,
    initial_crf: f32,
    orig_index: usize,
}

/// A coalesced contiguous NVMe DirectIO read covering 1 or more adjacent expert slabs.
struct CoalescedExpertChunk {
    dio: DirectIoSpan,
    members: Vec<usize>, // indices into jobs slice
}

/// Sorts job indices ascending by `file_offset_4k` (LBA order) and coalesces contiguous slabs
/// up to `max_coalesce_bytes` to minimize NVMe IOPS while maximizing Win11 `IoRing` bandwidth.
fn coalesce_expert_jobs(
    jobs: &[PendingExpertJob],
    max_coalesce_bytes: u64,
) -> Vec<CoalescedExpertChunk> {
    if jobs.is_empty() {
        return Vec::new();
    }
    let max_win = align_up_4k(max_coalesce_bytes.max(SECTOR_SIZE_4K));
    let mut order: Vec<usize> = (0..jobs.len()).collect();
    order.sort_unstable_by_key(|&i| jobs[i].span.sector_offset_4k);

    let mut chunks: Vec<CoalescedExpertChunk> = Vec::new();
    for idx in order {
        let sp = jobs[idx].span;
        let start = sp.sector_offset_4k;
        let end = start + sp.aligned_len;

        if let Some(last) = chunks.last_mut() {
            let last_start = last.dio.sector_offset_4k;
            let last_end = last_start + last.dio.aligned_len;
            let merged_end = last_end.max(end);
            let merged_len = merged_end - last_start;
            if start == last_end && merged_len <= max_win {
                last.dio.aligned_len = merged_len;
                last.dio.exact_len = merged_len;
                last.members.push(idx);
                continue;
            }
        }

        chunks.push(CoalescedExpertChunk {
            dio: DirectIoSpan {
                file_id: sp.file_id,
                sector_offset_4k: start,
                aligned_len: sp.aligned_len,
                lead_pad: 0,
                exact_len: sp.aligned_len,
            },
            members: vec![idx],
        });
    }
    chunks
}

/// Coordinates Tier-3 NVMe DirectIO slab reads into Tier-2 `PinnedRamPool`, updates
/// `MoeExpertCache` residency transitions atomically, and dispatches pre-Layer-0 PLE/Engram
/// prompt batches.
pub struct TierPrefetchCoordinator {
    next_ticket: AtomicU64,
    buf_pool: AlignedBufferPool,
    ple_batches_launched: AtomicU64,
    sync_slabs_prefetched: AtomicU64,
    sync_coalesced_ops: AtomicU64,
    sync_nvme_bytes: AtomicU64,
}

impl Default for TierPrefetchCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl TierPrefetchCoordinator {
    pub fn new() -> Self {
        Self {
            next_ticket: AtomicU64::new(1),
            buf_pool: AlignedBufferPool::new(32, 64 * 1024 * 1024),
            ple_batches_launched: AtomicU64::new(0),
            sync_slabs_prefetched: AtomicU64::new(0),
            sync_coalesced_ops: AtomicU64::new(0),
            sync_nvme_bytes: AtomicU64::new(0),
        }
    }

    /// Snapshot telemetry for coordinator-driven prefetches.
    pub fn telemetry(&self) -> CoordinatorTelemetry {
        CoordinatorTelemetry {
            ple_batches_launched: self.ple_batches_launched.load(Ordering::Relaxed),
            sync_expert_slabs_prefetched: self.sync_slabs_prefetched.load(Ordering::Relaxed),
            sync_coalesced_io_ops: self.sync_coalesced_ops.load(Ordering::Relaxed),
            sync_nvme_bytes_read: self.sync_nvme_bytes.load(Ordering::Relaxed),
            buffer_pool_allocs: self.buf_pool.allocations(),
            buffer_pool_reuses: self.buf_pool.reuses(),
        }
    }

    /// Executes a synchronous coalesced pre-Layer-0 batch prompt PLE/Engram prefetch
    /// (deduplicated, LBA-sorted 4 KiB Win11 `IoRing` / `PrefetchVirtualMemory` + `HotNgramCache`).
    pub fn prefetch_prompt_batch_ple_engram(
        &self,
        ple_prefetcher: &PleEngramPrefetcher,
        prompt_tokens: &[u32],
        history_prefix: &[u32],
        scheme: &NgramHashScheme,
        cfg: &PromptPrefetchConfig,
    ) -> Result<PromptPleEngramBatch, BwError> {
        self.ple_batches_launched.fetch_add(1, Ordering::Relaxed);
        bw_prefetch_prompt_batch_ple_engram(ple_prefetcher, prompt_tokens, history_prefix, scheme, cfg)
    }

    /// Launches a NON-BLOCKING pre-Layer-0 async batch prompt PLE/Engram prefetch BEFORE Layer 0
    /// compute starts so NVMe `IoRing` / `PrefetchVirtualMemory` I/O overlaps with Layer 0.
    pub fn launch_pre_layer0_ple_engram_async(
        &self,
        ple_prefetcher: &PleEngramPrefetcher,
        prompt_tokens: &[u32],
        history_prefix: &[u32],
        scheme: &NgramHashScheme,
        cfg: &PromptPrefetchConfig,
    ) -> Result<AsyncPromptPrefetchHandle, BwError> {
        self.ple_batches_launched.fetch_add(1, Ordering::Relaxed);
        ple_prefetcher.prefetch_prompt_batch_ple_engram_async(
            prompt_tokens,
            history_prefix,
            scheme,
            cfg,
        )
    }

    /// Spawns a dedicated asynchronous non-blocking background thread for Layer `L+1` cold-expert
    /// NVMe -> PinnedRAM prefetching overlapped with Layer `L` GPU/CPU compute.
    pub fn spawn_async_layer_prefetcher(
        &self,
        bw_file: Arc<OfloBwFile>,
        nvme_reader: Arc<NvmeDirectReader>,
        ram_pool: Arc<Mutex<PinnedRamPool>>,
        cache: Arc<Mutex<MoeExpertCache>>,
        cfg: AsyncLayerPrefetchConfig,
    ) -> AsyncLayerPrefetcher {
        AsyncLayerPrefetcher::spawn(bw_file, nvme_reader, ram_pool, cache, cfg)
    }

    /// Executes a batched NVMe DirectIO prefetch for a set of cold lookahead experts from
    /// `.oflo-bw` into `PinnedRamPool`, advancing each expert strictly through:
    /// `NvmeDirectIo -> InFlightNvmeToRam -> PinnedRam`.
    ///
    /// Uses pooled 4 KiB-aligned DirectIO buffers (zero steady-state `VirtualAlloc` churn) and
    /// LBA-sorted contiguous slab coalescing while preserving caller request order in the output.
    pub fn prefetch_cold_experts_to_pinned_ram(
        &self,
        requests: &[LookaheadPrefetchRequest],
        bw_file: &OfloBwFile,
        nvme_reader: &NvmeDirectReader,
        ram_pool: &mut PinnedRamPool,
        cache: &mut MoeExpertCache,
    ) -> Result<Vec<PrefetchedExpertSlab>, TierError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }

        // 1. Reserve PinnedRam slabs and mark every eligible expert InFlightNvmeToRam
        let mut jobs = Vec::with_capacity(requests.len());
        for req in requests {
            let Some(slice_meta) = bw_file.expert(req.key) else {
                continue;
            };
            let handle = match ram_pool.alloc_slab() {
                Ok(h) => h,
                Err(TierError::PinnedPoolExhausted { .. }) => break,
                Err(e) => return Err(e),
            };
            if handle.byte_len < slice_meta.slab.aligned_4k_bytes {
                let _ = ram_pool.free_slab(handle);
                return Err(TierError::InvalidArgument(format!(
                    "pinned slab {} B < expert slab {} B",
                    handle.byte_len, slice_meta.slab.aligned_4k_bytes
                )));
            }

            let io_ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
            if cache
                .begin_nvme_to_ram(req.key, io_ticket, handle.arena_id, handle.offset)
                .is_err()
            {
                let _ = ram_pool.free_slab(handle);
                continue;
            }

            let orig_index = jobs.len();
            jobs.push(PendingExpertJob {
                key: req.key,
                io_ticket,
                handle,
                span: DirectIoSpan {
                    file_id: 0,
                    sector_offset_4k: slice_meta.file_offset_4k,
                    aligned_len: slice_meta.slab.aligned_4k_bytes as u64,
                    lead_pad: 0,
                    exact_len: slice_meta.slab.exact_bytes as u64,
                },
                exact_bytes: slice_meta.slab.exact_bytes,
                initial_crf: req.predicted_score.max(0.5),
                orig_index,
            });
        }

        if jobs.is_empty() {
            return Ok(Vec::new());
        }

        // 2. Coalesce adjacent slabs in ascending LBA order & read via pooled 4 KiB IoRing buffers
        let chunks = coalesce_expert_jobs(&jobs, 4 * 1024 * 1024);
        let dio_spans: Vec<DirectIoSpan> = chunks.iter().map(|c| c.dio).collect();
        let mut io_bufs = match self.buf_pool.acquire_for_spans(&dio_spans) {
            Ok(b) => b,
            Err(e) => {
                rollback_jobs(&jobs, ram_pool, cache);
                return Err(TierError::Bw(e));
            }
        };

        let transferred = match nvme_reader.read_spans_batch(&dio_spans, &mut io_bufs) {
            Ok(t) => t,
            Err(e) => {
                self.buf_pool.release_batch(io_bufs);
                rollback_jobs(&jobs, ram_pool, cache);
                return Err(TierError::Bw(e));
            }
        };

        // 3. Copy into pinned DDR5 slabs and transition InFlightNvmeToRam -> PinnedRam
        let mut completed_slots: Vec<Option<PrefetchedExpertSlab>> = vec![None; jobs.len()];
        let mut total_bytes_read = 0u64;
        let mut fail_err: Option<TierError> = None;

        for ((chunk, buf), &n_read) in chunks.iter().zip(io_bufs.iter()).zip(transferred.iter()) {
            total_bytes_read += n_read as u64;
            let chunk_base = chunk.dio.sector_offset_4k;
            let raw = buf.as_slice();
            for &job_idx in &chunk.members {
                let job = jobs[job_idx];
                let rel = (job.span.sector_offset_4k - chunk_base) as usize;
                let avail = n_read.saturating_sub(rel);
                if avail < job.exact_bytes as usize {
                    fail_err = Some(TierError::Bw(BwError::DirectIo(format!(
                        "short NVMe read for expert L{} E{}: got {avail} B, need >= {} B",
                        job.key.layer, job.key.expert_id, job.exact_bytes
                    ))));
                    break;
                }
                let copy_len = avail.min(job.span.aligned_len as usize);
                match ram_pool.slab_mut_slice(job.handle) {
                    Ok(dst) => {
                        dst[..copy_len].copy_from_slice(&raw[rel..rel + copy_len]);
                    }
                    Err(e) => {
                        fail_err = Some(e);
                        break;
                    }
                }
                if let Err(e) = cache.complete_nvme_to_ram(
                    job.key,
                    job.io_ticket,
                    job.exact_bytes,
                    job.initial_crf,
                ) {
                    fail_err = Some(e);
                    break;
                }
                completed_slots[job.orig_index] = Some(PrefetchedExpertSlab {
                    key: job.key,
                    io_ticket: job.io_ticket,
                    handle: job.handle,
                    exact_bytes: job.exact_bytes,
                });
            }
            if fail_err.is_some() {
                break;
            }
        }

        self.buf_pool.release_batch(io_bufs);

        if let Some(err) = fail_err {
            // Roll back any uncompleted jobs cleanly so zero slabs or InFlight states leak
            for (job, slot) in jobs.iter().zip(completed_slots.iter()) {
                if slot.is_none() {
                    let _ = ram_pool.free_slab(job.handle);
                    cache.register_nvme_expert(
                        job.key,
                        job.span.file_id,
                        job.span.sector_offset_4k,
                        job.span.aligned_len as u32,
                        job.exact_bytes,
                    );
                }
            }
            return Err(err);
        }

        let completed: Vec<PrefetchedExpertSlab> = completed_slots.into_iter().flatten().collect();
        self.sync_slabs_prefetched
            .fetch_add(completed.len() as u64, Ordering::Relaxed);
        self.sync_coalesced_ops
            .fetch_add(chunks.len() as u64, Ordering::Relaxed);
        self.sync_nvme_bytes
            .fetch_add(total_bytes_read, Ordering::Relaxed);

        Ok(completed)
    }
}

fn rollback_jobs(
    jobs: &[PendingExpertJob],
    ram_pool: &mut PinnedRamPool,
    cache: &mut MoeExpertCache,
) {
    for job in jobs {
        let _ = ram_pool.free_slab(job.handle);
        cache.register_nvme_expert(
            job.key,
            job.span.file_id,
            job.span.sector_offset_4k,
            job.span.aligned_len as u32,
            job.exact_bytes,
        );
    }
}

/// Configuration for the asynchronous non-blocking Layer `L+1` cold-expert NVMe -> RAM thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsyncLayerPrefetchConfig {
    /// Maximum contiguous `.oflo-bw` byte window coalesced per `IoRing` read (default `4 MiB`).
    pub max_coalesce_bytes: u64,
    /// Maximum pending lookahead layer batches queued concurrently (default `8`).
    pub max_queued_batches: usize,
    /// Brief spin iterations before parking on `Condvar` to cut worker wakeup jitter (default `256`).
    pub adaptive_spin_iters: u32,
    /// If true, queued batches targeting layers `< active_layer` are aborted & rolled back cleanly.
    pub drop_stale_layers: bool,
    /// Max pooled 4 KiB-aligned DirectIO buffers cached on the background thread (default `32`).
    pub io_pool_max_buffers: usize,
    /// Max total bytes of pooled DirectIO buffers on the background thread (default `64 MiB`).
    pub io_pool_max_bytes: usize,
}

impl Default for AsyncLayerPrefetchConfig {
    fn default() -> Self {
        Self {
            max_coalesce_bytes: 4 * 1024 * 1024,
            max_queued_batches: 8,
            adaptive_spin_iters: 256,
            drop_stale_layers: true,
            io_pool_max_buffers: 32,
            io_pool_max_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Completion summary for one asynchronous Layer `L+1` cold-expert NVMe -> PinnedRAM batch.
#[derive(Debug, Clone)]
pub struct LayerPrefetchReport {
    pub target_layer: u16,
    pub slabs: Vec<PrefetchedExpertSlab>,
    pub dedup_skipped: usize,
    pub dropped_stale: bool,
    pub coalesced_io_ops: usize,
    pub nvme_bytes_read: u64,
    pub nvme_io_us: u64,
    pub exposed_wait_us: u64,
    pub overlapped_fully: bool,
}

/// Cumulative telemetry snapshot for `AsyncLayerPrefetcher`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AsyncPrefetchTelemetry {
    pub batches_submitted: u64,
    pub batches_completed: u64,
    pub batches_overlapped_fully: u64,
    pub batches_dropped_stale: u64,
    pub slabs_prefetched: u64,
    pub slabs_dedup_skipped: u64,
    pub slabs_failed: u64,
    pub coalesced_io_ops: u64,
    pub nvme_bytes_read: u64,
    pub total_nvme_io_us: u64,
    pub total_exposed_wait_us: u64,
    pub buffer_pool_allocs: u64,
    pub buffer_pool_reuses: u64,
}

impl AsyncPrefetchTelemetry {
    #[inline]
    pub fn mean_exposed_wait_ms(&self) -> f64 {
        if self.batches_completed == 0 {
            0.0
        } else {
            (self.total_exposed_wait_us as f64) / 1_000.0 / (self.batches_completed as f64)
        }
    }

    #[inline]
    pub fn overlap_hit_rate(&self) -> f64 {
        if self.batches_completed == 0 {
            0.0
        } else {
            (self.batches_overlapped_fully as f64) / (self.batches_completed as f64)
        }
    }
}

struct TicketInner {
    ready: AtomicBool,
    result: Mutex<Option<Result<LayerPrefetchReport, TierError>>>,
    cvar: Condvar,
}

/// Non-blocking completion ticket returned immediately by `AsyncLayerPrefetcher::submit_layer_prefetch`.
pub struct LayerPrefetchTicket {
    inner: Arc<TicketInner>,
    metrics: Arc<AsyncPrefetchMetrics>,
    submit_overhead_us: u64,
}

impl LayerPrefetchTicket {
    /// Lock-free `Acquire` readiness poll (`~1 ns`).
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.inner.ready.load(Ordering::Acquire)
    }

    /// Wall time spent on the calling thread enqueueing this batch (microseconds).
    #[inline]
    pub fn submit_overhead_us(&self) -> u64 {
        self.submit_overhead_us
    }

    /// Non-blocking attempt to take the completed report if already ready.
    pub fn try_take(&self) -> Option<Result<LayerPrefetchReport, TierError>> {
        if !self.is_ready() {
            return None;
        }
        let mut guard = self.inner.result.lock().unwrap_or_else(|e| e.into_inner());
        let mut res = guard.take();
        if let Some(Ok(ref mut rep)) = res {
            rep.exposed_wait_us = 0;
            rep.overlapped_fully = true;
            self.metrics
                .batches_overlapped_fully
                .fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    /// Awaits completion of this Layer `L+1` batch, recording exact `exposed_wait_us`
    /// (`0 us` and `overlapped_fully == true` when NVMe finished during Layer `L` compute!).
    pub fn wait(self) -> Result<LayerPrefetchReport, TierError> {
        let already_ready = self.is_ready();
        let wait_t0 = Instant::now();
        let mut guard = self.inner.result.lock().unwrap_or_else(|e| e.into_inner());
        while guard.is_none() {
            guard = self.inner.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        let waited_us = if already_ready {
            0
        } else {
            wait_t0.elapsed().as_micros() as u64
        };
        let mut res = guard.take().unwrap_or_else(|| {
            Err(TierError::InvalidArgument(
                "LayerPrefetchTicket already consumed".into(),
            ))
        });
        if let Ok(ref mut rep) = res {
            rep.exposed_wait_us = waited_us;
            rep.overlapped_fully = already_ready;
            self.metrics
                .total_exposed_wait_us
                .fetch_add(waited_us, Ordering::Relaxed);
            if already_ready {
                self.metrics
                    .batches_overlapped_fully
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        res
    }

    /// Awaits completion up to `timeout`; returns `None` if NVMe I/O is still in flight.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
    ) -> Option<Result<LayerPrefetchReport, TierError>> {
        let already_ready = self.is_ready();
        let wait_t0 = Instant::now();
        let mut guard = self.inner.result.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + timeout;
        while guard.is_none() {
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (g, _) = self
                .inner
                .cvar
                .wait_timeout(guard, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
        let waited_us = if already_ready {
            0
        } else {
            wait_t0.elapsed().as_micros() as u64
        };
        let mut res = guard.take();
        if let Some(Ok(ref mut rep)) = res {
            rep.exposed_wait_us = waited_us;
            rep.overlapped_fully = already_ready;
            self.metrics
                .total_exposed_wait_us
                .fetch_add(waited_us, Ordering::Relaxed);
            if already_ready {
                self.metrics
                    .batches_overlapped_fully
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        res
    }
}

struct QueuedLayerBatch {
    target_layer: u16,
    jobs: Vec<PendingExpertJob>,
    dedup_skipped: usize,
    ticket: Arc<TicketInner>,
}

struct QueueState {
    pending: VecDeque<QueuedLayerBatch>,
    in_flight_keys: FxHashSet<ExpertKey>,
    shutdown: bool,
}

#[derive(Default)]
struct AsyncPrefetchMetrics {
    batches_submitted: AtomicU64,
    batches_completed: AtomicU64,
    batches_overlapped_fully: AtomicU64,
    batches_dropped_stale: AtomicU64,
    slabs_prefetched: AtomicU64,
    slabs_dedup_skipped: AtomicU64,
    slabs_failed: AtomicU64,
    coalesced_io_ops: AtomicU64,
    nvme_bytes_read: AtomicU64,
    total_nvme_io_us: AtomicU64,
    total_exposed_wait_us: AtomicU64,
}

struct WorkerShared {
    nvme_reader: Arc<NvmeDirectReader>,
    ram_pool: Arc<Mutex<PinnedRamPool>>,
    cache: Arc<Mutex<MoeExpertCache>>,
    buf_pool: Arc<AlignedBufferPool>,
    queue: Mutex<QueueState>,
    wake_cvar: Condvar,
    enqueue_gen: AtomicU64,
    active_layer: AtomicU16,
    metrics: Arc<AsyncPrefetchMetrics>,
    cfg: AsyncLayerPrefetchConfig,
}

/// Dedicated asynchronous non-blocking background NVMe -> PinnedRAM prefetcher for Layer `L+1`
/// cold MoE experts.
///
/// Lock hierarchy invariant (strictly acyclic -> deadlock-free):
/// `ram_pool` -> `cache` -> `queue`. ZERO locks are held while `nvme_reader.read_spans_batch`
/// runs on the background thread, allowing full overlap with Layer `L` GPU/CPU compute.
pub struct AsyncLayerPrefetcher {
    bw_file: Arc<OfloBwFile>,
    shared: Arc<WorkerShared>,
    next_ticket: AtomicU64,
    worker: Option<JoinHandle<()>>,
}

impl AsyncLayerPrefetcher {
    pub fn spawn(
        bw_file: Arc<OfloBwFile>,
        nvme_reader: Arc<NvmeDirectReader>,
        ram_pool: Arc<Mutex<PinnedRamPool>>,
        cache: Arc<Mutex<MoeExpertCache>>,
        cfg: AsyncLayerPrefetchConfig,
    ) -> Self {
        let buf_pool = Arc::new(AlignedBufferPool::new(
            cfg.io_pool_max_buffers,
            cfg.io_pool_max_bytes,
        ));
        let shared = Arc::new(WorkerShared {
            nvme_reader,
            ram_pool,
            cache,
            buf_pool,
            queue: Mutex::new(QueueState {
                pending: VecDeque::with_capacity(cfg.max_queued_batches.max(1)),
                in_flight_keys: FxHashSet::default(),
                shutdown: false,
            }),
            wake_cvar: Condvar::new(),
            enqueue_gen: AtomicU64::new(0),
            active_layer: AtomicU16::new(0),
            metrics: Arc::new(AsyncPrefetchMetrics::default()),
            cfg,
        });

        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("oflo-tier-l1-prefetch".into())
            .spawn(move || run_background_prefetch_worker(worker_shared))
            .expect("spawn oflo-tier-l1-prefetch worker thread");

        Self {
            bw_file,
            shared,
            next_ticket: AtomicU64::new(1),
            worker: Some(worker),
        }
    }

    /// Updates the currently executing inference layer so queued stale batches for layers
    /// `< active_layer` are aborted & rolled back without wasting NVMe bandwidth.
    #[inline]
    pub fn advance_active_layer(&self, active_layer: u16) {
        self.shared
            .active_layer
            .store(active_layer, Ordering::Release);
    }

    /// Resets the stale-layer watermark back to 0 at the start of a new forward pass / token.
    #[inline]
    pub fn reset_active_layer(&self) {
        self.shared.active_layer.store(0, Ordering::Release);
    }

    /// Number of distinct expert keys currently queued or undergoing async NVMe transfer.
    pub fn in_flight_count(&self) -> usize {
        self.shared
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .in_flight_keys
            .len()
    }

    /// Non-blocking submission of Layer `target_layer` (`L+1`) cold-expert lookahead requests.
    ///
    /// Reserves pinned DDR5 slabs, marks eligible `NvmeDirectIo` experts `InFlightNvmeToRam`,
    /// deduplicates already-in-flight experts, wakes the background `IoRing` thread, and returns
    /// immediately (`< 15 us`) so Layer `L` compute continues overlapped with NVMe I/O.
    pub fn submit_layer_prefetch(
        &self,
        target_layer: u16,
        requests: &[LookaheadPrefetchRequest],
    ) -> Result<LayerPrefetchTicket, TierError> {
        let submit_t0 = Instant::now();
        self.shared
            .metrics
            .batches_submitted
            .fetch_add(1, Ordering::Relaxed);

        let ticket_inner = Arc::new(TicketInner {
            ready: AtomicBool::new(false),
            result: Mutex::new(None),
            cvar: Condvar::new(),
        });

        if requests.is_empty() {
            complete_ticket(
                &ticket_inner,
                Ok(LayerPrefetchReport {
                    target_layer,
                    slabs: Vec::new(),
                    dedup_skipped: 0,
                    dropped_stale: false,
                    coalesced_io_ops: 0,
                    nvme_bytes_read: 0,
                    nvme_io_us: 0,
                    exposed_wait_us: 0,
                    overlapped_fully: true,
                }),
            );
            self.shared
                .metrics
                .batches_completed
                .fetch_add(1, Ordering::Relaxed);
            return Ok(LayerPrefetchTicket {
                inner: ticket_inner,
                metrics: Arc::clone(&self.shared.metrics),
                submit_overhead_us: submit_t0.elapsed().as_micros() as u64,
            });
        }

        // Strict lock order: ram_pool -> cache -> queue (held only for microseconds, zero I/O!)
        let mut jobs = Vec::with_capacity(requests.len());
        let mut dedup_skipped = 0usize;
        {
            let mut ram_pool = self
                .shared
                .ram_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut cache = self.shared.cache.lock().unwrap_or_else(|e| e.into_inner());
            let mut queue = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());

            if queue.shutdown || queue.pending.len() >= self.shared.cfg.max_queued_batches.max(1) {
                dedup_skipped = requests.len();
            } else {
                for req in requests {
                    if queue.in_flight_keys.contains(&req.key) {
                        dedup_skipped += 1;
                        continue;
                    }
                    if !matches!(
                        cache.residency(req.key),
                        Some(ExpertResidency::NvmeDirectIo { .. })
                    ) {
                        dedup_skipped += 1;
                        continue;
                    }
                    let Some(slice_meta) = self.bw_file.expert(req.key) else {
                        continue;
                    };
                    let handle = match ram_pool.alloc_slab() {
                        Ok(h) => h,
                        Err(TierError::PinnedPoolExhausted { .. }) => break,
                        Err(e) => {
                            rollback_queued_jobs(&jobs, &mut ram_pool, &mut cache, &mut queue);
                            return Err(e);
                        }
                    };
                    if handle.byte_len < slice_meta.slab.aligned_4k_bytes {
                        let _ = ram_pool.free_slab(handle);
                        rollback_queued_jobs(&jobs, &mut ram_pool, &mut cache, &mut queue);
                        return Err(TierError::InvalidArgument(format!(
                            "pinned slab {} B < expert slab {} B",
                            handle.byte_len, slice_meta.slab.aligned_4k_bytes
                        )));
                    }

                    let io_ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
                    if cache
                        .begin_nvme_to_ram(req.key, io_ticket, handle.arena_id, handle.offset)
                        .is_err()
                    {
                        let _ = ram_pool.free_slab(handle);
                        dedup_skipped += 1;
                        continue;
                    }

                    queue.in_flight_keys.insert(req.key);
                    let orig_index = jobs.len();
                    jobs.push(PendingExpertJob {
                        key: req.key,
                        io_ticket,
                        handle,
                        span: DirectIoSpan {
                            file_id: 0,
                            sector_offset_4k: slice_meta.file_offset_4k,
                            aligned_len: slice_meta.slab.aligned_4k_bytes as u64,
                            lead_pad: 0,
                            exact_len: slice_meta.slab.exact_bytes as u64,
                        },
                        exact_bytes: slice_meta.slab.exact_bytes,
                        initial_crf: req.predicted_score.max(0.5),
                        orig_index,
                    });
                }

                if !jobs.is_empty() {
                    queue.pending.push_back(QueuedLayerBatch {
                        target_layer,
                        jobs: std::mem::take(&mut jobs),
                        dedup_skipped,
                        ticket: Arc::clone(&ticket_inner),
                    });
                    self.shared.enqueue_gen.fetch_add(1, Ordering::Release);
                    self.shared.wake_cvar.notify_one();
                    self.shared
                        .metrics
                        .slabs_dedup_skipped
                        .fetch_add(dedup_skipped as u64, Ordering::Relaxed);
                    return Ok(LayerPrefetchTicket {
                        inner: ticket_inner,
                        metrics: Arc::clone(&self.shared.metrics),
                        submit_overhead_us: submit_t0.elapsed().as_micros() as u64,
                    });
                }
            }
        }

        // Nothing cold needed I/O (all hot/in-flight/skipped) -> mark ready immediately!
        self.shared
            .metrics
            .slabs_dedup_skipped
            .fetch_add(dedup_skipped as u64, Ordering::Relaxed);
        self.shared
            .metrics
            .batches_completed
            .fetch_add(1, Ordering::Relaxed);
        complete_ticket(
            &ticket_inner,
            Ok(LayerPrefetchReport {
                target_layer,
                slabs: Vec::new(),
                dedup_skipped,
                dropped_stale: false,
                coalesced_io_ops: 0,
                nvme_bytes_read: 0,
                nvme_io_us: 0,
                exposed_wait_us: 0,
                overlapped_fully: true,
            }),
        );

        Ok(LayerPrefetchTicket {
            inner: ticket_inner,
            metrics: Arc::clone(&self.shared.metrics),
            submit_overhead_us: submit_t0.elapsed().as_micros() as u64,
        })
    }

    /// Returns cumulative atomic telemetry for this async background prefetcher.
    pub fn telemetry(&self) -> AsyncPrefetchTelemetry {
        let m = &self.shared.metrics;
        AsyncPrefetchTelemetry {
            batches_submitted: m.batches_submitted.load(Ordering::Relaxed),
            batches_completed: m.batches_completed.load(Ordering::Relaxed),
            batches_overlapped_fully: m.batches_overlapped_fully.load(Ordering::Relaxed),
            batches_dropped_stale: m.batches_dropped_stale.load(Ordering::Relaxed),
            slabs_prefetched: m.slabs_prefetched.load(Ordering::Relaxed),
            slabs_dedup_skipped: m.slabs_dedup_skipped.load(Ordering::Relaxed),
            slabs_failed: m.slabs_failed.load(Ordering::Relaxed),
            coalesced_io_ops: m.coalesced_io_ops.load(Ordering::Relaxed),
            nvme_bytes_read: m.nvme_bytes_read.load(Ordering::Relaxed),
            total_nvme_io_us: m.total_nvme_io_us.load(Ordering::Relaxed),
            total_exposed_wait_us: m.total_exposed_wait_us.load(Ordering::Relaxed),
            buffer_pool_allocs: self.shared.buf_pool.allocations(),
            buffer_pool_reuses: self.shared.buf_pool.reuses(),
        }
    }
}

impl Drop for AsyncLayerPrefetcher {
    fn drop(&mut self) {
        {
            let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.shutdown = true;
            self.shared.wake_cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn complete_ticket(ticket: &TicketInner, res: Result<LayerPrefetchReport, TierError>) {
    let mut guard = ticket.result.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(res);
    ticket.ready.store(true, Ordering::Release);
    ticket.cvar.notify_all();
}

fn rollback_queued_jobs(
    jobs: &[PendingExpertJob],
    ram_pool: &mut PinnedRamPool,
    cache: &mut MoeExpertCache,
    queue: &mut QueueState,
) {
    for job in jobs {
        let _ = ram_pool.free_slab(job.handle);
        cache.register_nvme_expert(
            job.key,
            job.span.file_id,
            job.span.sector_offset_4k,
            job.span.aligned_len as u32,
            job.exact_bytes,
        );
        queue.in_flight_keys.remove(&job.key);
    }
}

fn run_background_prefetch_worker(shared: Arc<WorkerShared>) {
    let mut observed_gen = shared.enqueue_gen.load(Ordering::Acquire);

    loop {
        // Brief adaptive spin to wake with sub-microsecond latency during continuous layer flow
        let mut spins = 0u32;
        while spins < shared.cfg.adaptive_spin_iters {
            let cur_gen = shared.enqueue_gen.load(Ordering::Acquire);
            if cur_gen != observed_gen {
                observed_gen = cur_gen;
                break;
            }
            std::hint::spin_loop();
            spins += 1;
        }

        let batch = {
            let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(b) = q.pending.pop_front() {
                    observed_gen = shared.enqueue_gen.load(Ordering::Acquire);
                    break Some(b);
                }
                if q.shutdown {
                    break None;
                }
                q = shared
                    .wake_cvar
                    .wait(q)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };

        let Some(batch) = batch else {
            break; // Shutdown with empty queue
        };

        // Check stale-layer cancellation before issuing NVMe I/O
        if shared.cfg.drop_stale_layers
            && batch.target_layer < shared.active_layer.load(Ordering::Acquire)
        {
            {
                let mut ram_pool = shared.ram_pool.lock().unwrap_or_else(|e| e.into_inner());
                let mut cache = shared.cache.lock().unwrap_or_else(|e| e.into_inner());
                let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                rollback_queued_jobs(&batch.jobs, &mut ram_pool, &mut cache, &mut q);
            }
            shared
                .metrics
                .batches_dropped_stale
                .fetch_add(1, Ordering::Relaxed);
            shared
                .metrics
                .batches_completed
                .fetch_add(1, Ordering::Relaxed);
            complete_ticket(
                &batch.ticket,
                Ok(LayerPrefetchReport {
                    target_layer: batch.target_layer,
                    slabs: Vec::new(),
                    dedup_skipped: batch.dedup_skipped,
                    dropped_stale: true,
                    coalesced_io_ops: 0,
                    nvme_bytes_read: 0,
                    nvme_io_us: 0,
                    exposed_wait_us: 0,
                    overlapped_fully: false,
                }),
            );
            continue;
        }

        // Execute coalesced Win11 IoRing / OVERLAPPED DirectIO with ZERO mutexes held!
        let io_t0 = Instant::now();
        let chunks = coalesce_expert_jobs(&batch.jobs, shared.cfg.max_coalesce_bytes);
        let dio_spans: Vec<DirectIoSpan> = chunks.iter().map(|c| c.dio).collect();

        let mut io_bufs = match shared.buf_pool.acquire_for_spans(&dio_spans) {
            Ok(b) => b,
            Err(e) => {
                {
                    let mut ram_pool = shared.ram_pool.lock().unwrap_or_else(|e| e.into_inner());
                    let mut cache = shared.cache.lock().unwrap_or_else(|e| e.into_inner());
                    let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                    rollback_queued_jobs(&batch.jobs, &mut ram_pool, &mut cache, &mut q);
                }
                shared
                    .metrics
                    .slabs_failed
                    .fetch_add(batch.jobs.len() as u64, Ordering::Relaxed);
                shared
                    .metrics
                    .batches_completed
                    .fetch_add(1, Ordering::Relaxed);
                complete_ticket(&batch.ticket, Err(TierError::Bw(e)));
                continue;
            }
        };

        let transferred = match shared.nvme_reader.read_spans_batch(&dio_spans, &mut io_bufs) {
            Ok(t) => t,
            Err(e) => {
                shared.buf_pool.release_batch(io_bufs);
                {
                    let mut ram_pool = shared.ram_pool.lock().unwrap_or_else(|e| e.into_inner());
                    let mut cache = shared.cache.lock().unwrap_or_else(|e| e.into_inner());
                    let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                    rollback_queued_jobs(&batch.jobs, &mut ram_pool, &mut cache, &mut q);
                }
                shared
                    .metrics
                    .slabs_failed
                    .fetch_add(batch.jobs.len() as u64, Ordering::Relaxed);
                shared
                    .metrics
                    .batches_completed
                    .fetch_add(1, Ordering::Relaxed);
                complete_ticket(&batch.ticket, Err(TierError::Bw(e)));
                continue;
            }
        };
        let nvme_io_us = io_t0.elapsed().as_micros() as u64;

        // Commit into PinnedRamPool and transition InFlightNvmeToRam -> PinnedRam under strict
        // lock order (ram_pool -> cache -> queue)
        let mut completed_slots: Vec<Option<PrefetchedExpertSlab>> = vec![None; batch.jobs.len()];
        let mut nvme_bytes_read = 0u64;
        let mut fail_err: Option<TierError> = None;

        {
            let mut ram_pool = shared.ram_pool.lock().unwrap_or_else(|e| e.into_inner());
            let mut cache = shared.cache.lock().unwrap_or_else(|e| e.into_inner());
            let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());

            for ((chunk, buf), &n_read) in
                chunks.iter().zip(io_bufs.iter()).zip(transferred.iter())
            {
                nvme_bytes_read += n_read as u64;
                let chunk_base = chunk.dio.sector_offset_4k;
                let raw = buf.as_slice();
                for &job_idx in &chunk.members {
                    let job = batch.jobs[job_idx];
                    let rel = (job.span.sector_offset_4k - chunk_base) as usize;
                    let avail = n_read.saturating_sub(rel);
                    if avail < job.exact_bytes as usize {
                        fail_err = Some(TierError::Bw(BwError::DirectIo(format!(
                            "short async NVMe read for expert L{} E{}: got {avail} B, need >= {} B",
                            job.key.layer, job.key.expert_id, job.exact_bytes
                        ))));
                        break;
                    }
                    let copy_len = avail.min(job.span.aligned_len as usize);
                    match ram_pool.slab_mut_slice(job.handle) {
                        Ok(dst) => {
                            dst[..copy_len].copy_from_slice(&raw[rel..rel + copy_len]);
                        }
                        Err(e) => {
                            fail_err = Some(e);
                            break;
                        }
                    }
                    if let Err(e) = cache.complete_nvme_to_ram(
                        job.key,
                        job.io_ticket,
                        job.exact_bytes,
                        job.initial_crf,
                    ) {
                        fail_err = Some(e);
                        break;
                    }
                    completed_slots[job.orig_index] = Some(PrefetchedExpertSlab {
                        key: job.key,
                        io_ticket: job.io_ticket,
                        handle: job.handle,
                        exact_bytes: job.exact_bytes,
                    });
                }
                if fail_err.is_some() {
                    break;
                }
            }

            // Always remove all batch keys from in_flight_keys and roll back any uncompleted slabs
            for (job, slot) in batch.jobs.iter().zip(completed_slots.iter()) {
                q.in_flight_keys.remove(&job.key);
                if slot.is_none() {
                    let _ = ram_pool.free_slab(job.handle);
                    cache.register_nvme_expert(
                        job.key,
                        job.span.file_id,
                        job.span.sector_offset_4k,
                        job.span.aligned_len as u32,
                        job.exact_bytes,
                    );
                }
            }
        }

        shared.buf_pool.release_batch(io_bufs);

        if let Some(err) = fail_err {
            shared
                .metrics
                .slabs_failed
                .fetch_add(batch.jobs.len() as u64, Ordering::Relaxed);
            shared
                .metrics
                .batches_completed
                .fetch_add(1, Ordering::Relaxed);
            complete_ticket(&batch.ticket, Err(err));
            continue;
        }

        let slabs: Vec<PrefetchedExpertSlab> = completed_slots.into_iter().flatten().collect();
        shared
            .metrics
            .slabs_prefetched
            .fetch_add(slabs.len() as u64, Ordering::Relaxed);
        shared
            .metrics
            .coalesced_io_ops
            .fetch_add(chunks.len() as u64, Ordering::Relaxed);
        shared
            .metrics
            .nvme_bytes_read
            .fetch_add(nvme_bytes_read, Ordering::Relaxed);
        shared
            .metrics
            .total_nvme_io_us
            .fetch_add(nvme_io_us, Ordering::Relaxed);
        shared
            .metrics
            .batches_completed
            .fetch_add(1, Ordering::Relaxed);

        complete_ticket(
            &batch.ticket,
            Ok(LayerPrefetchReport {
                target_layer: batch.target_layer,
                slabs,
                dedup_skipped: batch.dedup_skipped,
                dropped_stale: false,
                coalesced_io_ops: chunks.len(),
                nvme_bytes_read,
                nvme_io_us,
                exposed_wait_us: 0,
                overlapped_fully: false,
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe_cache::MoeCacheConfig;
    use oflo_bw::engram_ple::{LookupTableSpec, PromptPrefetchMode};
    use oflo_bw::{OfloBwCache, OfloBwCacheConfig, SyntheticExpertInput, TargetSmTrack};
    use oflo_tensor::{QuantFormat, TensorFileSpan};
    use std::fs::File;
    use std::io::Write;

    fn build_test_bw_file(
        dir: &std::path::Path,
        layers: u16,
        experts_per_layer: u16,
    ) -> OfloBwFile {
        let bw_cfg = OfloBwCacheConfig::new(dir, TargetSmTrack::Sm120GeForce);
        let ffn_dim = 256usize;
        let hidden_dim = 256usize;
        let gu_len = QuantFormat::IQ3S.raw_matrix_bytes(ffn_dim as u64, hidden_dim as u64) as usize;
        let dn_len =
            QuantFormat::IQ4XS.raw_matrix_bytes(hidden_dim as u64, ffn_dim as u64) as usize;

        let mut experts = Vec::new();
        for l in 0..layers {
            for e in 0..experts_per_layer {
                let tag = ((l as u8).wrapping_mul(31)) ^ ((e as u8).wrapping_mul(17));
                experts.push(SyntheticExpertInput {
                    layer_idx: l,
                    expert_idx: e,
                    hidden_dim,
                    ffn_dim,
                    gate_up_quant: QuantFormat::IQ3S,
                    down_quant: QuantFormat::IQ4XS,
                    gate_raw: vec![tag ^ 0x11; gu_len],
                    up_raw: vec![tag ^ 0x22; gu_len],
                    down_raw: vec![tag ^ 0x33; dn_len],
                });
            }
        }
        OfloBwCache::build_synthetic(&bw_cfg, [0xA5; 32], &[], &experts, Vec::new())
            .expect("build synthetic .oflo-bw")
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn test_prefetch_send_sync_invariants() {
        assert_send_sync::<TierPrefetchCoordinator>();
        assert_send_sync::<AsyncLayerPrefetcher>();
        assert_send_sync::<LayerPrefetchTicket>();
    }

    #[test]
    fn test_async_layer_prefetcher_nonblocking_overlap_and_byte_exact() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bw_file = Arc::new(build_test_bw_file(dir.path(), 3, 4));
        let reader = Arc::new(NvmeDirectReader::open(bw_file.path(), 32).expect("DirectIO open"));

        let s0 = bw_file.expert(ExpertKey::new(0, 0)).unwrap();
        let slab_bytes = s0.slab.aligned_4k_bytes as usize;

        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 3,
            num_experts_per_layer: 4,
            total_vram_slots: 2,
            vram_base_dev_ptr: 0x1000_0000,
            vram_slot_stride_bytes: slab_bytes as u64,
            crf_half_life_steps: 32.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 50,
        });
        for l in 0..3u16 {
            for e in 0..4u16 {
                let k = ExpertKey::new(l, e);
                let meta = bw_file.expert(k).unwrap();
                cache.register_nvme_expert(
                    k,
                    0,
                    meta.file_offset_4k,
                    meta.slab.aligned_4k_bytes,
                    meta.slab.exact_bytes,
                );
            }
        }

        let ram_pool = Arc::new(Mutex::new(
            PinnedRamPool::new_host(0, 12, slab_bytes).expect("pinned pool"),
        ));
        let cache = Arc::new(Mutex::new(cache));
        let coordinator = TierPrefetchCoordinator::new();
        let prefetcher = coordinator.spawn_async_layer_prefetcher(
            Arc::clone(&bw_file),
            Arc::clone(&reader),
            Arc::clone(&ram_pool),
            Arc::clone(&cache),
            AsyncLayerPrefetchConfig::default(),
        );

        // Submit Layer 1 lookahead batch (4 adjacent cold experts -> coalesced!)
        let reqs_l1: Vec<LookaheadPrefetchRequest> = (0..4u16)
            .map(|e| LookaheadPrefetchRequest {
                key: ExpertKey::new(1, e),
                predicted_score: 4.0 - (e as f32) * 0.5,
                rank: e as u8,
            })
            .collect();
        let ticket_l1 = prefetcher
            .submit_layer_prefetch(1, &reqs_l1)
            .expect("submit L1");

        // Duplicate submission for already in-flight / RAM-resident L1 experts must skip cleanly
        let dup_ticket = prefetcher
            .submit_layer_prefetch(1, &reqs_l1[..2])
            .expect("submit dup L1");
        let dup_rep = dup_ticket.wait().expect("dup wait");
        assert_eq!(dup_rep.slabs.len(), 0);
        assert_eq!(dup_rep.dedup_skipped, 2);

        // Simulate Layer 0 GPU compute overlapped with Layer 1 background NVMe prefetch!
        let ov1 = Instant::now();
        while !ticket_l1.is_ready() && ov1.elapsed() < Duration::from_millis(2000) {
            thread::sleep(Duration::from_millis(1));
        }
        let rep_l1 = ticket_l1.wait().expect("wait L1");
        assert_eq!(rep_l1.slabs.len(), 4);
        assert!(
            rep_l1.overlapped_fully,
            "expected Layer 1 prefetch to complete before Layer 0 finished"
        );
        assert_eq!(rep_l1.exposed_wait_us, 0);
        assert!(
            rep_l1.coalesced_io_ops <= 2,
            "expected adjacent expert slabs to coalesce, got {} ops",
            rep_l1.coalesced_io_ops
        );

        // Verify byte-exact contents in PinnedRamPool and PinnedRam residency in MoeExpertCache
        {
            let pool_g = ram_pool.lock().unwrap();
            let cache_g = cache.lock().unwrap();
            for slab in &rep_l1.slabs {
                assert!(matches!(
                    cache_g.residency(slab.key),
                    Some(ExpertResidency::PinnedRam { .. })
                ));
                let expected = bw_file.read_expert_slab(slab.key, true).unwrap();
                let got = pool_g.slab_slice(slab.handle).unwrap();
                assert_eq!(&got[..expected.len()], expected.as_slice());
            }
        }

        // Submit Layer 2 lookahead batch and confirm buffer pool reuse
        let reqs_l2: Vec<LookaheadPrefetchRequest> = (0..4u16)
            .map(|e| LookaheadPrefetchRequest {
                key: ExpertKey::new(2, e),
                predicted_score: 3.0,
                rank: e as u8,
            })
            .collect();
        let ticket_l2 = prefetcher
            .submit_layer_prefetch(2, &reqs_l2)
            .expect("submit L2");
        let ov2 = Instant::now();
        while !ticket_l2.is_ready() && ov2.elapsed() < Duration::from_millis(2000) {
            thread::sleep(Duration::from_millis(1));
        }
        let rep_l2 = ticket_l2.wait().expect("wait L2");
        assert_eq!(rep_l2.slabs.len(), 4);
        assert!(rep_l2.overlapped_fully);

        let tel = prefetcher.telemetry();
        assert_eq!(tel.slabs_prefetched, 8);
        assert_eq!(tel.slabs_failed, 0);
        assert!(tel.buffer_pool_reuses >= 1, "expected pooled buffer reuse: {tel:?}");
        assert!(tel.mean_exposed_wait_ms() <= 0.05);
        assert_eq!(prefetcher.in_flight_count(), 0);
    }

    #[test]
    fn test_async_layer_prefetcher_stale_layer_drop_restores_residency_and_slabs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bw_file = Arc::new(build_test_bw_file(dir.path(), 3, 2));
        let reader = Arc::new(NvmeDirectReader::open(bw_file.path(), 16).expect("DirectIO open"));
        let slab_bytes = bw_file
            .expert(ExpertKey::new(0, 0))
            .unwrap()
            .slab
            .aligned_4k_bytes as usize;

        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 3,
            num_experts_per_layer: 2,
            total_vram_slots: 1,
            vram_base_dev_ptr: 0x2000_0000,
            vram_slot_stride_bytes: slab_bytes as u64,
            crf_half_life_steps: 32.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 50,
        });
        for l in 0..3u16 {
            for e in 0..2u16 {
                let k = ExpertKey::new(l, e);
                let meta = bw_file.expert(k).unwrap();
                cache.register_nvme_expert(
                    k,
                    0,
                    meta.file_offset_4k,
                    meta.slab.aligned_4k_bytes,
                    meta.slab.exact_bytes,
                );
            }
        }

        let ram_pool = Arc::new(Mutex::new(
            PinnedRamPool::new_host(0, 4, slab_bytes).expect("pinned pool"),
        ));
        let cache = Arc::new(Mutex::new(cache));
        let prefetcher = AsyncLayerPrefetcher::spawn(
            Arc::clone(&bw_file),
            Arc::clone(&reader),
            Arc::clone(&ram_pool),
            Arc::clone(&cache),
            AsyncLayerPrefetchConfig {
                drop_stale_layers: true,
                ..AsyncLayerPrefetchConfig::default()
            },
        );

        // Inference already moved to layer 2 -> a late lookahead for layer 0 must be dropped cleanly
        prefetcher.advance_active_layer(2);
        let reqs_stale = vec![
            LookaheadPrefetchRequest {
                key: ExpertKey::new(0, 0),
                predicted_score: 2.0,
                rank: 0,
            },
            LookaheadPrefetchRequest {
                key: ExpertKey::new(0, 1),
                predicted_score: 1.5,
                rank: 1,
            },
        ];
        let ticket = prefetcher
            .submit_layer_prefetch(0, &reqs_stale)
            .expect("submit stale L0");
        let rep = ticket.wait().expect("wait stale L0");
        assert!(rep.dropped_stale);
        assert!(rep.slabs.is_empty());

        // Zero leaked pinned slabs and both experts cleanly restored to NvmeDirectIo!
        assert_eq!(ram_pool.lock().unwrap().free_slabs(), 4);
        assert_eq!(prefetcher.in_flight_count(), 0);
        let cache_g = cache.lock().unwrap();
        assert!(matches!(
            cache_g.residency(ExpertKey::new(0, 0)),
            Some(ExpertResidency::NvmeDirectIo { .. })
        ));
        assert!(matches!(
            cache_g.residency(ExpertKey::new(0, 1)),
            Some(ExpertResidency::NvmeDirectIo { .. })
        ));
    }

    #[test]
    fn test_coordinator_pre_layer0_ple_engram_async_and_sync_pipeline() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ple_path = dir.path().join("ple_shard.gguf");
        let rows = 8_192u64;
        let row_bytes = QuantFormat::IQ4NL.raw_row_bytes(128);
        let total = align_up_4k(4096 + rows * row_bytes) as usize;
        let mut raw = vec![0u8; total];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(73) ^ (i >> 6)) & 0xFF) as u8;
        }
        {
            let mut f = File::create(&ple_path).unwrap();
            f.write_all(&raw).unwrap();
            f.sync_all().unwrap();
        }

        let spec = LookupTableSpec::new(
            "per_layer_token_embd.weight",
            QuantFormat::IQ4NL,
            rows,
            128,
            TensorFileSpan::new(1, 4096, rows * row_bytes),
        )
        .unwrap();
        let reader = Arc::new(NvmeDirectReader::open(&ple_path, 32).unwrap());
        let mut ple_pf = PleEngramPrefetcher::with_hot_cache_bytes(spec.clone(), reader, 2 * 1024 * 1024);
        ple_pf.attach_mapped_file(&ple_path).unwrap();
        let scheme = NgramHashScheme::qwen4_ple_default(rows, 2);

        let prompt: Vec<u32> = (0..128u32).map(|i| 10 + (i % 32)).collect();
        let coordinator = TierPrefetchCoordinator::new();
        let cfg = PromptPrefetchConfig {
            mode: PromptPrefetchMode::HybridIoRingAndVirtualMemory,
            ..PromptPrefetchConfig::default()
        };

        let handle = coordinator
            .launch_pre_layer0_ple_engram_async(&ple_pf, &prompt, &[], &scheme, &cfg)
            .expect("launch pre-Layer-0");
        let ov = Instant::now();
        while !handle.is_ready() && ov.elapsed() < Duration::from_millis(2000) {
            thread::sleep(Duration::from_millis(1));
        }
        let batch = handle.wait().expect("wait pre-Layer-0");
        assert_eq!(batch.token_count, 128);
        assert!(batch.exposed_latency_ms_per_token() <= 0.05);

        // Second pass via synchronous coordinator helper hits 100% RAM HotNgramCache!
        let batch2 = coordinator
            .prefetch_prompt_batch_ple_engram(&ple_pf, &prompt, &[], &scheme, &cfg)
            .expect("sync hot pre-Layer-0");
        assert_eq!(batch2.coalesced_io_ops, 0);
        assert_eq!(batch2.hot_cache_hits, batch2.unique_rows_total);
        assert_eq!(coordinator.telemetry().ple_batches_launched, 2);
    }
}
