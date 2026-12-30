//! Pre-Layer-0 Prompt PLE/Engram Prefetcher & Async Lookahead NVMe -> PinnedRAM Coordinator.
//!
//! Wires `oflo-bw` (`OfloBwFile`, `NvmeDirectReader`, `PleEngramPrefetcher`) directly into
//! `PinnedRamPool` and `MoeExpertCache`, executing single-read 4 KiB-aligned `[gate, up, down]`
//! expert slab fetches (`NvmeDirectIo -> InFlightNvmeToRam -> PinnedRam`) with full ABA and
//! ticket tracking.

use crate::moe_cache::MoeExpertCache;
use crate::moe_lookahead::LookaheadPrefetchRequest;
use crate::pinned_pool::{PinnedRamPool, PinnedSlabHandle};
use crate::TierError;
use oflo_bw::{AlignedIoBuffer, NvmeDirectReader, OfloBwFile};
use oflo_tensor::{DirectIoSpan, ExpertKey};
use std::sync::atomic::{AtomicU64, Ordering};

/// Completed NVMe -> PinnedRAM prefetch ticket holding the live `PinnedSlabHandle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefetchedExpertSlab {
    pub key: ExpertKey,
    pub io_ticket: u64,
    pub handle: PinnedSlabHandle,
    pub exact_bytes: u32,
}

/// Coordinates Tier-3 NVMe DirectIO slab reads into Tier-2 `PinnedRamPool` and updates
/// `MoeExpertCache` residency transitions atomically.
pub struct TierPrefetchCoordinator {
    next_ticket: AtomicU64,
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
        }
    }

    /// Executes a batched NVMe DirectIO prefetch for a set of cold lookahead experts from
    /// `.oflo-bw` into `PinnedRamPool`, advancing each expert strictly through:
    /// `NvmeDirectIo -> InFlightNvmeToRam -> PinnedRam`.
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
        struct PendingJob {
            key: ExpertKey,
            io_ticket: u64,
            handle: PinnedSlabHandle,
            span: DirectIoSpan,
            exact_bytes: u32,
            initial_crf: f32,
        }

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

            jobs.push(PendingJob {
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
            });
        }

        if jobs.is_empty() {
            return Ok(Vec::new());
        }

        // 2. Execute single batched DirectIO / Win11 IoRing read across all queued expert slabs
        let dio_spans: Vec<DirectIoSpan> = jobs.iter().map(|j| j.span).collect();
        let mut io_bufs = Vec::with_capacity(jobs.len());
        for j in &jobs {
            io_bufs.push(AlignedIoBuffer::alloc_4k(j.span.aligned_len as usize)?);
        }
        let transferred = nvme_reader.read_spans_batch(&dio_spans, &mut io_bufs)?;

        // 3. Copy into pinned DDR5 slabs and transition InFlightNvmeToRam -> PinnedRam
        let mut completed = Vec::with_capacity(jobs.len());
        for ((job, buf), &n_read) in jobs.iter().zip(io_bufs.iter()).zip(transferred.iter()) {
            let need = job.span.aligned_len as usize;
            if n_read < job.exact_bytes as usize {
                let _ = ram_pool.free_slab(job.handle);
                return Err(TierError::Bw(oflo_bw::BwError::DirectIo(format!(
                    "short NVMe read for expert L{} E{}: got {n_read} B, need >= {} B",
                    job.key.layer, job.key.expert_id, job.exact_bytes
                ))));
            }
            let copy_len = n_read.min(need);
            let dst = ram_pool.slab_mut_slice(job.handle)?;
            dst[..copy_len].copy_from_slice(&buf.as_slice()[..copy_len]);

            cache.complete_nvme_to_ram(
                job.key,
                job.io_ticket,
                job.exact_bytes,
                job.initial_crf,
            )?;
            completed.push(PrefetchedExpertSlab {
                key: job.key,
                io_ticket: job.io_ticket,
                handle: job.handle,
                exact_bytes: job.exact_bytes,
            });
        }

        Ok(completed)
    }
}
