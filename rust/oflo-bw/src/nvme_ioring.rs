//! Windows 11 `IoRing` (`KernelBase.dll`) High-QD DirectIO NVMe backend (QD = 32..64).
//!
//! Dynamically resolves Windows 11 `IoRing` APIs (`QueryIoRingCapabilities`, `CreateIoRing`,
//! `GetIoRingInfo`, `IsIoRingOpSupported`, `BuildIoRingRegisterFileHandles`,
//! `BuildIoRingRegisterBuffers`, `BuildIoRingReadFile`, `SubmitIoRing`, `PopIoRingCompletion`,
//! and `CloseIoRing`) from `KernelBase.dll` with zero static link dependency on older Windows
//! builds and clean fallback to `OverlappedDirectIoReader`.
//!
//! Architecture designed to saturate PCIe Gen 4 (`WD_BLACK SN850X`, >= 5.5–6.5 GB/s) and
//! PCIe Gen 5 (`>= 13.5 GB/s`) NVMe drives on 4 KiB-aligned single-extent `[gate, up, down]`
//! expert slabs and coalesced PLE/Engram lookups:
//! - Pre-registered kernel file handles (`BuildIoRingRegisterFileHandles`) eliminating per-I/O
//!   handle table lookups (`ObReferenceObjectByHandle`).
//! - Pre-registered, pre-faulted pinned buffer ring (`BuildIoRingRegisterBuffers`) eliminating
//!   per-I/O kernel MDL locking/unlocking (`MmProbeAndLockPages` / `MmUnlockPages`) and
//!   demand-zero page faults.
//! - Automatic 4 KiB sector coalescing (bridging adjacent/overlapping/nearby spans within
//!   `coalesce_gap_bytes`) paired with adaptive high-QD chunk striping so both scattered 4 KiB
//!   reads and multi-MiB single-extent expert slabs keep QD=32..64 continuously saturated.
//! - Sliding-window pipelined submission (`SubmitIoRing(wait=0)` batched refills) combined with
//!   zero-syscall user-mode ring-buffer polling and out-of-order completion harvesting
//!   (`PopIoRingCompletion`), falling back to `SubmitIoRing(wait=1)` only when idle.

use crate::nvme_overlapped::AlignedIoBuffer;
use crate::BwError;
use oflo_tensor::{align_up_4k, DirectIoSpan, SECTOR_SIZE_4K};
use std::ops::Range;
use std::path::Path;
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Default queue depth targeting PCIe Gen 4 / Gen 5 NVMe saturation.
pub const DEFAULT_IORING_QUEUE_DEPTH: usize = 64;
/// Default pre-registered pinned ring slot size (1 MiB, saturating PCIe Gen 4 at QD=32..64
/// and providing 32–64 MiB in-flight pipelining headroom for PCIe Gen 5 >= 13.5 GB/s).
pub const DEFAULT_IORING_SLOT_BYTES: usize = 1024 * 1024;
/// Upper cap per individual registered ring slot (16 MiB, strictly below Windows kernel
/// single-MDL size ceiling ~31.97 MiB).
pub const MAX_IORING_SLOT_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum 4 KiB-aligned gap bridged when coalescing nearby spans (16 KiB = 4 sectors).
pub const DEFAULT_COALESCE_GAP_BYTES: u64 = 16 * 1024;
/// Minimum stripe chunk size when splitting large contiguous extents across QD slots (128 KiB).
pub const DEFAULT_MIN_STRIPE_BYTES: u64 = 128 * 1024;
/// Default bounded zero-syscall user-mode CQ spin-poll iterations before kernel wait fallback.
/// On modern x86_64 CPUs (~5–15 ns per `spin_loop` + user-mode CQ read), 32_768 iterations spans
/// ~200–400 us — comfortably covering NVMe PCIe Gen 4/Gen 5 completion intervals with zero syscalls
/// while yielding cleanly to the OS kernel on cold seeks or slow drives.
pub const DEFAULT_SPIN_POLL_ITERS: u32 = 32_768;

/// Configuration for [`IoRingDirectIoReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoRingConfig {
    /// Target hardware queue depth (`1..=64`, clamped to device capabilities).
    pub queue_depth: usize,
    /// Size in bytes of each pre-registered pinned buffer ring slot (rounded up to 4 KiB).
    pub slot_bytes: usize,
    /// Number of pre-registered slots in the pinned ring (`0` = auto-match `queue_depth`).
    pub ring_slots: usize,
    /// Maximum byte gap between two nearby 4 KiB spans that will be bridged & coalesced
    /// into a single NVMe read (0 = coalesce adjacent/overlapping only).
    pub coalesce_gap_bytes: u64,
    /// Minimum chunk size when striping large extents across multiple in-flight SQEs.
    pub min_stripe_bytes: u64,
    /// Bounded zero-syscall `PopIoRingCompletion` spin iterations before `SubmitIoRing(wait=1)`.
    pub spin_poll_iters: u32,
    /// Enable `BuildIoRingRegisterFileHandles` pre-registration when supported.
    pub enable_registered_files: bool,
    /// Enable `BuildIoRingRegisterBuffers` pinned buffer ring pre-registration when supported.
    pub enable_registered_buffers: bool,
}

impl Default for IoRingConfig {
    fn default() -> Self {
        Self::for_queue_depth(DEFAULT_IORING_QUEUE_DEPTH)
    }
}

impl IoRingConfig {
    /// Builds a high-throughput NVMe configuration tuned for `queue_depth`.
    pub const fn for_queue_depth(queue_depth: usize) -> Self {
        Self {
            queue_depth,
            slot_bytes: DEFAULT_IORING_SLOT_BYTES,
            ring_slots: 0,
            coalesce_gap_bytes: DEFAULT_COALESCE_GAP_BYTES,
            min_stripe_bytes: DEFAULT_MIN_STRIPE_BYTES,
            spin_poll_iters: DEFAULT_SPIN_POLL_ITERS,
            enable_registered_files: true,
            enable_registered_buffers: true,
        }
    }
}

/// Scheduling priority for NVMe DirectIO `IoRing` read batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum IoRingPriority {
    /// Foreground critical decode/prefill/layer read — always drains first at full `QD`.
    #[default]
    FgCritical = 0,
    /// Background warm-up / lookahead prefetch — drains strictly after `FgCritical` and is
    /// capped to `(QD / 4).max(1)` in-flight slots so foreground NVMe latency stays unstarved.
    BgWarm = 1,
}

/// A `DirectIoSpan` tagged with foreground vs background [`IoRingPriority`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrioritizedIoSpan {
    pub span: DirectIoSpan,
    pub priority: IoRingPriority,
}

impl PrioritizedIoSpan {
    #[inline]
    pub const fn fg_critical(span: DirectIoSpan) -> Self {
        Self {
            span,
            priority: IoRingPriority::FgCritical,
        }
    }

    #[inline]
    pub const fn bg_warm(span: DirectIoSpan) -> Self {
        Self {
            span,
            priority: IoRingPriority::BgWarm,
        }
    }
}

/// Computes the strict in-flight queue-depth cap for `BgWarm` reads (`(QD / 4).max(1)`).
#[inline]
pub const fn bg_warm_qd_cap(queue_depth: usize) -> usize {
    let q = queue_depth / 4;
    if q == 0 {
        1
    } else {
        q
    }
}

/// Descriptor of a caller-owned 4 KiB-aligned pinned slab (`<= 16 MiB`) eligible for
/// `BuildIoRingRegisterBuffers` zero-bounce DMA via [`RegisteredSlabRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisteredSlabDesc {
    pub addr: usize,
    pub len: usize,
}

impl RegisteredSlabDesc {
    /// Validates 4 KiB alignment and Windows MDL cap (`<= MAX_IORING_SLOT_BYTES` = 16 MiB).
    pub fn new(ptr: *mut u8, len: usize) -> Result<Self, BwError> {
        let addr = ptr as usize;
        if addr == 0 || len == 0 {
            return Err(BwError::InvalidShape(
                "RegisteredSlabDesc requires non-null pointer and non-zero length".into(),
            ));
        }
        if !addr.is_multiple_of(SECTOR_SIZE_4K as usize)
            || !len.is_multiple_of(SECTOR_SIZE_4K as usize)
        {
            return Err(BwError::InvalidShape(format!(
                "RegisteredSlabDesc addr={addr:#x} len={len} must be 4 KiB aligned"
            )));
        }
        if len > MAX_IORING_SLOT_BYTES {
            return Err(BwError::InvalidShape(format!(
                "RegisteredSlabDesc len={len} exceeds MAX_IORING_SLOT_BYTES ({MAX_IORING_SLOT_BYTES})"
            )));
        }
        Ok(Self { addr, len })
    }
}

/// Table of `<= 16 MiB` 4 KiB-aligned pinned slabs registered via `BuildIoRingRegisterBuffers`
/// so NVMe DMAs land directly in caller DDR5 memory with zero `.copy_from_slice()` bounce.
#[derive(Debug, Clone, Default)]
pub struct RegisteredSlabRing {
    slabs: Vec<RegisteredSlabDesc>,
    registered: bool,
}

impl RegisteredSlabRing {
    pub fn empty() -> Self {
        Self {
            slabs: Vec::new(),
            registered: false,
        }
    }

    pub fn from_raw_slabs(raw: &[(*mut u8, usize)]) -> Result<Self, BwError> {
        if raw.is_empty() {
            return Err(BwError::InvalidShape(
                "RegisteredSlabRing requires at least one slab".into(),
            ));
        }
        let mut slabs = Vec::with_capacity(raw.len());
        for &(ptr, len) in raw {
            slabs.push(RegisteredSlabDesc::new(ptr, len)?);
        }
        Ok(Self {
            slabs,
            registered: false,
        })
    }

    #[inline]
    pub fn is_registered(&self) -> bool {
        self.registered && !self.slabs.is_empty()
    }

    #[inline]
    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    #[inline]
    pub fn slabs(&self) -> &[RegisteredSlabDesc] {
        &self.slabs
    }

    /// Resolves `[ptr, ptr + len)` into `(buffer_index, offset_within_slab)` when strictly
    /// contained inside a registered slab at a 4 KiB-aligned offset.
    #[inline]
    pub fn lookup_slice(&self, ptr: *const u8, len: usize) -> Option<(u32, u32)> {
        if !self.registered || len == 0 {
            return None;
        }
        let addr = ptr as usize;
        let end = addr.checked_add(len)?;
        for (idx, s) in self.slabs.iter().enumerate() {
            let s_end = s.addr.checked_add(s.len)?;
            if addr >= s.addr && end <= s_end {
                let off = addr - s.addr;
                if off.is_multiple_of(SECTOR_SIZE_4K as usize) {
                    return Some((idx as u32, off as u32));
                }
            }
        }
        None
    }
}

/// Runtime telemetry counters for [`IoRingDirectIoReader`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IoRingStats {
    /// Logical span read requests completed (matches `total_ops_completed()`).
    pub logical_ops_completed: u64,
    /// Logical bytes delivered to callers (matches `total_bytes_read()`).
    pub logical_bytes_read: u64,
    /// Physical NVMe SQEs submitted via `BuildIoRingReadFile`.
    pub physical_sqes_submitted: u64,
    /// Physical NVMe CQEs harvested via `PopIoRingCompletion`.
    pub physical_cqes_harvested: u64,
    /// Total physical bytes transferred from NVMe across all CQEs.
    pub physical_bytes_read: u64,
    /// Number of logical spans absorbed into coalesced NVMe extents.
    pub coalesced_spans_merged: u64,
    /// Number of `SubmitIoRing` kernel transitions issued for read batches.
    pub submit_syscalls: u64,
    /// Number of CQEs harvested via zero-syscall user-mode `PopIoRingCompletion` polling.
    pub zero_syscall_cqe_pops: u64,
    /// Whether `BuildIoRingRegisterFileHandles` is active on this ring.
    pub registered_files_active: bool,
    /// Whether `BuildIoRingRegisterBuffers` is active on this ring.
    pub registered_buffers_active: bool,
    /// Number of active pinned ring buffer slots.
    pub registered_slot_count: usize,
    /// Byte capacity of each pinned ring buffer slot.
    pub registered_slot_bytes: usize,
    /// Whether zero-bounce direct NVMe-to-slab DMA (`RegisteredSlabRing` or direct 4 KiB
    /// aligned slice DMA without `VirtualRingArena` `.copy_from_slice()`) is active.
    pub zero_bounce_active: bool,
    /// Total bytes transferred directly into caller slices without a `VirtualRingArena` bounce.
    pub zero_bounce_bytes_read: u64,
    /// Total bytes transferred via the safe `VirtualRingArena` `.copy_from_slice()` fallback.
    pub bounce_fallback_bytes_read: u64,
    /// Completed foreground (`FgCritical`) logical span operations.
    pub fg_ops_completed: u64,
    /// Completed background (`BgWarm`, QD/4-capped) logical span operations.
    pub bg_ops_completed: u64,
}

#[derive(Debug, Clone, Copy)]
struct LogicalReq {
    handle_idx: u32,
    orig_idx: usize,
    start: u64,
    end: u64,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
struct CopyDelivery {
    orig_idx: usize,
    src_offset: usize,
    dst_offset: usize,
    len: usize,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct PhysicalReadOp {
    handle_idx: u32,
    file_offset: u64,
    length: u32,
    deliveries: Range<usize>,
}

#[allow(dead_code)]
struct CoalescedPlan {
    ops: Vec<PhysicalReadOp>,
    deliveries: Vec<CopyDelivery>,
    spans_absorbed: u64,
}

/// Coalesces adjacent, overlapping, and nearby 4 KiB spans (within `coalesce_gap_bytes`)
/// and adaptively stripes large extents across `target_qd` slots up to `max_chunk_bytes`
/// so both small scattered reads and multi-MiB `[gate, up, down]` expert slabs saturate NVMe.
#[allow(dead_code)]
fn plan_coalesced_reads(
    spans: &[DirectIoSpan],
    handle_count: usize,
    max_chunk_bytes: usize,
    min_stripe_bytes: u64,
    coalesce_gap_bytes: u64,
    target_qd: usize,
) -> Result<CoalescedPlan, BwError> {
    let mut reqs = Vec::with_capacity(spans.len());
    for (orig_idx, &span) in spans.iter().enumerate() {
        if !span.sector_offset_4k.is_multiple_of(SECTOR_SIZE_4K)
            || !span.aligned_len.is_multiple_of(SECTOR_SIZE_4K)
        {
            return Err(BwError::DirectIo(format!(
                "unaligned IoRing span offset={} len={}",
                span.sector_offset_4k, span.aligned_len
            )));
        }
        let end = span
            .sector_offset_4k
            .checked_add(span.aligned_len)
            .ok_or_else(|| {
                BwError::DirectIo(format!(
                    "IoRing span overflow offset={} len={}",
                    span.sector_offset_4k, span.aligned_len
                ))
            })?;
        let handle_idx = if handle_count <= 1 {
            0u32
        } else {
            let fid = span.file_id as usize;
            if fid >= handle_count {
                return Err(BwError::DirectIo(format!(
                    "IoRing span file_id {} out of range ({} registered handles)",
                    fid, handle_count
                )));
            }
            fid as u32
        };
        if span.aligned_len > 0 {
            reqs.push(LogicalReq {
                handle_idx,
                orig_idx,
                start: span.sector_offset_4k,
                end,
            });
        }
    }

    if reqs.is_empty() {
        return Ok(CoalescedPlan {
            ops: Vec::new(),
            deliveries: Vec::new(),
            spans_absorbed: 0,
        });
    }

    // Fast path: skip sort when spans are already ordered by (handle_idx, start).
    let already_sorted = reqs
        .windows(2)
        .all(|w| (w[0].handle_idx, w[0].start) <= (w[1].handle_idx, w[1].start));
    if !already_sorted {
        reqs.sort_unstable_by_key(|r| (r.handle_idx, r.start, r.end));
    }

    struct MergedExtent {
        handle_idx: u32,
        start: u64,
        end: u64,
        members: Range<usize>,
    }

    let gap = align_up_4k(coalesce_gap_bytes);
    let mut extents: Vec<MergedExtent> = Vec::with_capacity(reqs.len());
    let mut total_merged_bytes = 0u64;

    for (idx, req) in reqs.iter().enumerate() {
        if let Some(last) = extents.last_mut() {
            if last.handle_idx == req.handle_idx && req.start <= last.end.saturating_add(gap) {
                let new_end = last.end.max(req.end);
                total_merged_bytes += new_end - last.end;
                last.end = new_end;
                last.members.end = idx + 1;
                continue;
            }
        }
        total_merged_bytes += req.end - req.start;
        extents.push(MergedExtent {
            handle_idx: req.handle_idx,
            start: req.start,
            end: req.end,
            members: idx..(idx + 1),
        });
    }

    let spans_absorbed = reqs.len().saturating_sub(extents.len()) as u64;

    // Adaptive chunk sizing: keep chunk <= max_chunk_bytes (one registered ring slot), and when
    // coalescing collapsed many contiguous spans into fewer extents than target_qd, stripe them
    // down to >= min_stripe_bytes so NVMe queues stay full at QD=32..64!
    let slot_cap = (max_chunk_bytes as u64).max(SECTOR_SIZE_4K);
    let min_stripe = align_up_4k(min_stripe_bytes.max(SECTOR_SIZE_4K)).min(slot_cap);
    let qd = target_qd.max(1) as u64;
    let effective_chunk = if extents.len() < target_qd && total_merged_bytes > min_stripe {
        let ideal = align_up_4k(total_merged_bytes.div_ceil(qd));
        ideal.clamp(min_stripe, slot_cap)
    } else {
        slot_cap
    };

    let est_ops = extents
        .iter()
        .map(|e| (e.end - e.start).div_ceil(effective_chunk) as usize)
        .sum::<usize>();
    let mut ops = Vec::with_capacity(est_ops);
    let mut deliveries = Vec::with_capacity(reqs.len().max(est_ops));
    let mut active: Vec<LogicalReq> = Vec::new();

    for ext in &extents {
        let members = &reqs[ext.members.clone()];
        active.clear();
        let mut m_cursor = 0usize;
        let mut pos = ext.start;

        while pos < ext.end {
            let chunk_end = pos.saturating_add(effective_chunk).min(ext.end);
            while m_cursor < members.len() && members[m_cursor].start < chunk_end {
                active.push(members[m_cursor]);
                m_cursor += 1;
            }
            active.retain(|m| m.end > pos);

            let deliv_start = deliveries.len();
            for m in &active {
                let ov_start = pos.max(m.start);
                let ov_end = chunk_end.min(m.end);
                if ov_start < ov_end {
                    deliveries.push(CopyDelivery {
                        orig_idx: m.orig_idx,
                        src_offset: (ov_start - pos) as usize,
                        dst_offset: (ov_start - m.start) as usize,
                        len: (ov_end - ov_start) as usize,
                    });
                }
            }
            let deliv_end = deliveries.len();

            if deliv_end > deliv_start {
                ops.push(PhysicalReadOp {
                    handle_idx: ext.handle_idx,
                    file_offset: pos,
                    length: (chunk_end - pos) as u32,
                    deliveries: deliv_start..deliv_end,
                });
            }
            pos = chunk_end;
        }
    }

    Ok(CoalescedPlan {
        ops,
        deliveries,
        spans_absorbed,
    })
}

#[cfg(windows)]
mod win_ioring {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::{Mutex, OnceLock};

    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const INVALID_HANDLE_VALUE: isize = -1;
    const INFINITE: u32 = 0xFFFF_FFFF;

    const MEM_COMMIT: u32 = 0x0000_1000;
    const MEM_RESERVE: u32 = 0x0000_2000;
    const MEM_RELEASE: u32 = 0x0000_8000;
    const PAGE_READWRITE: u32 = 0x04;

    const S_OK: i32 = 0;
    const S_FALSE: i32 = 1;
    const IORING_E_SUBMISSION_QUEUE_FULL: i32 = 0x8046_0002u32 as i32;
    const HRESULT_ERROR_HANDLE_EOF: i32 = 0x8007_0026u32 as i32;
    const HRESULT_NT_END_OF_FILE: i32 = 0xD000_0011u32 as i32;
    const NTSTATUS_END_OF_FILE: i32 = 0xC000_0011u32 as i32;

    const IORING_REF_RAW: u32 = 0;
    const IORING_REF_REGISTERED: u32 = 1;
    const IORING_SQE_FLAGS_NONE: u32 = 0;
    const IORING_CREATE_SKIP_BUILDER_PARAM_CHECKS: u32 = 0x0000_0001;
    const IORING_VERSION_1: i32 = 1;
    const IORING_VERSION_4: i32 = 400;

    const IORING_OP_REGISTER_FILES: u32 = 2;
    const IORING_OP_REGISTER_BUFFERS: u32 = 3;

    const TAG_REG_FILES: usize = 0xFFFF_0001;
    const TAG_REG_BUFFERS: usize = 0xFFFF_0002;
    const TAG_UNREG_FILES: usize = 0xFFFF_0003;
    const TAG_UNREG_BUFFERS: usize = 0xFFFF_0004;

    #[inline]
    fn is_eof_hresult(hr: i32) -> bool {
        hr == HRESULT_ERROR_HANDLE_EOF
            || hr == HRESULT_NT_END_OF_FILE
            || hr == NTSTATUS_END_OF_FILE
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct IoRingCapabilities {
        pub max_version: i32,
        pub max_submission_queue_size: u32,
        pub max_completion_queue_size: u32,
        pub feature_flags: u32,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct IoRingCreateFlags {
        required: u32,
        advisory: u32,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct IoRingInfo {
        io_ring_version: i32,
        flags: IoRingCreateFlags,
        submission_queue_size: u32,
        completion_queue_size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union IoRingHandleUnion {
        handle: isize,
        index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IoRingHandleRef {
        kind: u32,
        handle: IoRingHandleUnion,
    }

    impl IoRingHandleRef {
        #[inline]
        fn from_handle(handle: isize) -> Self {
            Self {
                kind: IORING_REF_RAW,
                handle: IoRingHandleUnion { handle },
            }
        }

        #[inline]
        fn from_index(index: u32) -> Self {
            // Initialize full union width via `handle` so upper bits are guaranteed zero on x64.
            Self {
                kind: IORING_REF_REGISTERED,
                handle: IoRingHandleUnion {
                    handle: index as usize as isize,
                },
            }
        }
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct IoRingRegisteredBuffer {
        buffer_index: u32,
        offset: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union IoRingBufferUnion {
        address: *mut c_void,
        index_and_offset: IoRingRegisteredBuffer,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IoRingBufferRef {
        kind: u32,
        buffer: IoRingBufferUnion,
    }

    impl IoRingBufferRef {
        #[inline]
        fn from_ptr(address: *mut c_void) -> Self {
            Self {
                kind: IORING_REF_RAW,
                buffer: IoRingBufferUnion { address },
            }
        }

        #[inline]
        fn from_registered(buffer_index: u32, offset: u32) -> Self {
            Self {
                kind: IORING_REF_REGISTERED,
                buffer: IoRingBufferUnion {
                    index_and_offset: IoRingRegisteredBuffer {
                        buffer_index,
                        offset,
                    },
                },
            }
        }
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct IoRingBufferInfo {
        address: *mut c_void,
        length: u32,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct IoRingCqe {
        user_data: usize,
        result_code: i32,
        information: usize,
    }

    // Compile-time ABI layout verification against Windows 11 SDK 26100 `ioringapi.h` / `ntioring_x.h`.
    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(std::mem::size_of::<IoRingCapabilities>() == 16);
        assert!(std::mem::size_of::<IoRingCreateFlags>() == 8);
        assert!(std::mem::size_of::<IoRingInfo>() == 20);
        assert!(std::mem::size_of::<IoRingHandleRef>() == 16);
        assert!(std::mem::size_of::<IoRingRegisteredBuffer>() == 8);
        assert!(std::mem::size_of::<IoRingBufferRef>() == 16);
        assert!(std::mem::size_of::<IoRingBufferInfo>() == 16);
        assert!(std::mem::size_of::<IoRingCqe>() == 24);
    };

    type HIoRing = *mut c_void;

    type FnQueryIoRingCapabilities = unsafe extern "system" fn(*mut IoRingCapabilities) -> i32;
    type FnIsIoRingOpSupported = unsafe extern "system" fn(HIoRing, u32) -> i32;
    type FnCreateIoRing =
        unsafe extern "system" fn(i32, IoRingCreateFlags, u32, u32, *mut HIoRing) -> i32;
    type FnGetIoRingInfo = unsafe extern "system" fn(HIoRing, *mut IoRingInfo) -> i32;
    type FnBuildIoRingReadFile = unsafe extern "system" fn(
        HIoRing,
        IoRingHandleRef,
        IoRingBufferRef,
        u32,
        u64,
        usize,
        u32,
    ) -> i32;
    type FnBuildIoRingRegisterFileHandles =
        unsafe extern "system" fn(HIoRing, u32, *const isize, usize) -> i32;
    type FnBuildIoRingRegisterBuffers =
        unsafe extern "system" fn(HIoRing, u32, *const IoRingBufferInfo, usize) -> i32;
    type FnSubmitIoRing = unsafe extern "system" fn(HIoRing, u32, u32, *mut u32) -> i32;
    type FnPopIoRingCompletion = unsafe extern "system" fn(HIoRing, *mut IoRingCqe) -> i32;
    type FnCloseIoRing = unsafe extern "system" fn(HIoRing) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(
            hModule: *mut c_void,
            lpProcName: *const std::ffi::c_char,
        ) -> *const c_void;
        fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *const c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: isize,
        ) -> isize;
        fn GetFileSizeEx(hFile: isize, lpFileSize: *mut i64) -> i32;
        fn CloseHandle(hObject: isize) -> i32;
        fn VirtualAlloc(
            lpAddress: *mut c_void,
            dwSize: usize,
            flAllocationType: u32,
            flProtect: u32,
        ) -> *mut c_void;
        fn VirtualFree(lpAddress: *mut c_void, dwSize: usize, dwFreeType: u32) -> i32;
    }

    struct IoRingApi {
        query_caps: FnQueryIoRingCapabilities,
        is_op_supported: Option<FnIsIoRingOpSupported>,
        create: FnCreateIoRing,
        get_info: Option<FnGetIoRingInfo>,
        build_read: FnBuildIoRingReadFile,
        build_register_files: Option<FnBuildIoRingRegisterFileHandles>,
        build_register_buffers: Option<FnBuildIoRingRegisterBuffers>,
        submit: FnSubmitIoRing,
        pop_cqe: FnPopIoRingCompletion,
        close: FnCloseIoRing,
        caps: IoRingCapabilities,
    }

    unsafe impl Send for IoRingApi {}
    unsafe impl Sync for IoRingApi {}

    static IORING_API: OnceLock<Option<IoRingApi>> = OnceLock::new();

    fn load_api() -> Option<&'static IoRingApi> {
        IORING_API
            .get_or_init(|| unsafe {
                let wide: Vec<u16> = "KernelBase.dll\0".encode_utf16().collect();
                let module = LoadLibraryW(wide.as_ptr());
                if module.is_null() {
                    return None;
                }
                let q = GetProcAddress(module, c"QueryIoRingCapabilities".as_ptr());
                let c = GetProcAddress(module, c"CreateIoRing".as_ptr());
                let b = GetProcAddress(module, c"BuildIoRingReadFile".as_ptr());
                let s = GetProcAddress(module, c"SubmitIoRing".as_ptr());
                let p = GetProcAddress(module, c"PopIoRingCompletion".as_ptr());
                let cl = GetProcAddress(module, c"CloseIoRing".as_ptr());
                if q.is_null()
                    || c.is_null()
                    || b.is_null()
                    || s.is_null()
                    || p.is_null()
                    || cl.is_null()
                {
                    return None;
                }
                let query_caps =
                    std::mem::transmute::<*const c_void, FnQueryIoRingCapabilities>(q);
                let mut caps = IoRingCapabilities::default();
                let hr = query_caps(&mut caps);
                if hr < 0 || caps.max_version < IORING_VERSION_1 {
                    return None;
                }

                let op_sup = GetProcAddress(module, c"IsIoRingOpSupported".as_ptr());
                let info_fn = GetProcAddress(module, c"GetIoRingInfo".as_ptr());
                let reg_f = GetProcAddress(module, c"BuildIoRingRegisterFileHandles".as_ptr());
                let reg_b = GetProcAddress(module, c"BuildIoRingRegisterBuffers".as_ptr());

                Some(IoRingApi {
                    query_caps,
                    is_op_supported: (!op_sup.is_null())
                        .then(|| std::mem::transmute::<*const c_void, FnIsIoRingOpSupported>(op_sup)),
                    create: std::mem::transmute::<*const c_void, FnCreateIoRing>(c),
                    get_info: (!info_fn.is_null())
                        .then(|| std::mem::transmute::<*const c_void, FnGetIoRingInfo>(info_fn)),
                    build_read: std::mem::transmute::<*const c_void, FnBuildIoRingReadFile>(b),
                    build_register_files: (!reg_f.is_null()).then(|| {
                        std::mem::transmute::<*const c_void, FnBuildIoRingRegisterFileHandles>(
                            reg_f,
                        )
                    }),
                    build_register_buffers: (!reg_b.is_null()).then(|| {
                        std::mem::transmute::<*const c_void, FnBuildIoRingRegisterBuffers>(reg_b)
                    }),
                    submit: std::mem::transmute::<*const c_void, FnSubmitIoRing>(s),
                    pop_cqe: std::mem::transmute::<*const c_void, FnPopIoRingCompletion>(p),
                    close: std::mem::transmute::<*const c_void, FnCloseIoRing>(cl),
                    caps,
                })
            })
            .as_ref()
    }

    pub fn is_available() -> bool {
        load_api().is_some()
    }

    pub fn capabilities() -> Option<IoRingCapabilities> {
        load_api().map(|api| {
            let mut caps = api.caps;
            let _ = unsafe { (api.query_caps)(&mut caps) };
            caps
        })
    }

    /// RAII wrapper around a Win32 file `HANDLE`.
    struct OwnedFileHandle {
        handle: isize,
        file_len: u64,
    }

    impl OwnedFileHandle {
        fn open_direct_io(path: &Path) -> Result<Self, BwError> {
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            wide.push(0);

            let handle = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                    0,
                )
            };
            if handle == INVALID_HANDLE_VALUE || handle == 0 {
                return Err(BwError::Io(std::io::Error::last_os_error()));
            }

            let mut size_i64 = 0i64;
            if unsafe { GetFileSizeEx(handle, &mut size_i64) } == 0 {
                let err = std::io::Error::last_os_error();
                let _ = unsafe { CloseHandle(handle) };
                return Err(BwError::Io(err));
            }

            Ok(Self {
                handle,
                file_len: size_i64 as u64,
            })
        }
    }

    impl Drop for OwnedFileHandle {
        fn drop(&mut self) {
            if self.handle != 0 && self.handle != INVALID_HANDLE_VALUE {
                let _ = unsafe { CloseHandle(self.handle) };
                self.handle = INVALID_HANDLE_VALUE;
            }
        }
    }

    /// RAII contiguous 4 KiB-aligned `VirtualAlloc` buffer arena sliced into fixed-size slots.
    struct VirtualRingArena {
        base: *mut u8,
        total_bytes: usize,
        slot_count: usize,
        slot_bytes: usize,
    }

    unsafe impl Send for VirtualRingArena {}

    impl VirtualRingArena {
        fn alloc_prefaulted(slot_count: usize, slot_bytes: usize) -> Result<Self, BwError> {
            let slot_count = slot_count.max(1);
            let slot_bytes = align_up_4k(slot_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
            let total_bytes = slot_count.checked_mul(slot_bytes).ok_or_else(|| {
                BwError::InvalidShape(format!(
                    "IoRing arena size overflow: {slot_count} * {slot_bytes}"
                ))
            })?;

            let ptr = unsafe {
                VirtualAlloc(
                    std::ptr::null_mut(),
                    total_bytes,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if ptr.is_null() {
                return Err(BwError::Io(std::io::Error::last_os_error()));
            }
            let base = ptr as *mut u8;
            debug_assert_eq!((base as usize) % (SECTOR_SIZE_4K as usize), 0);

            // Pre-fault every 4 KiB page once so kernel MDL registration and I/O submission incur
            // zero demand-zero page faults on the hot path.
            let mut off = 0usize;
            while off < total_bytes {
                unsafe {
                    std::ptr::write_volatile(base.add(off), 0u8);
                }
                off += SECTOR_SIZE_4K as usize;
            }

            Ok(Self {
                base,
                total_bytes,
                slot_count,
                slot_bytes,
            })
        }

        #[inline]
        fn slot_ptr(&self, slot_idx: usize) -> *mut u8 {
            debug_assert!(slot_idx < self.slot_count);
            unsafe { self.base.add(slot_idx * self.slot_bytes) }
        }

        #[inline]
        fn slot_slice(&self, slot_idx: usize, len: usize) -> &[u8] {
            debug_assert!(slot_idx < self.slot_count);
            debug_assert!(len <= self.slot_bytes);
            unsafe { std::slice::from_raw_parts(self.slot_ptr(slot_idx), len) }
        }

        fn build_buffer_infos(&self) -> Vec<IoRingBufferInfo> {
            (0..self.slot_count)
                .map(|i| IoRingBufferInfo {
                    address: self.slot_ptr(i) as *mut c_void,
                    length: self.slot_bytes as u32,
                })
                .collect()
        }
    }

    impl Drop for VirtualRingArena {
        fn drop(&mut self) {
            if !self.base.is_null() {
                let _ = unsafe { VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE) };
                self.base = std::ptr::null_mut();
                self.total_bytes = 0;
            }
        }
    }

    /// Submits a synchronous single-op registration / unregistration entry on an idle ring.
    unsafe fn submit_and_wait_sync_op(
        api: &'static IoRingApi,
        ring: HIoRing,
        expected_tag: usize,
    ) -> Result<i32, BwError> {
        let mut submitted = 0u32;
        let hr = (api.submit)(ring, 1, INFINITE, &mut submitted);
        if hr < 0 {
            return Err(BwError::DirectIo(format!(
                "SubmitIoRing(sync op {expected_tag:#x}) failed with HRESULT {hr:#010x}"
            )));
        }
        let mut cqe = IoRingCqe::default();
        let pop_hr = (api.pop_cqe)(ring, &mut cqe);
        if pop_hr != S_OK {
            return Err(BwError::DirectIo(format!(
                "PopIoRingCompletion(sync op {expected_tag:#x}) failed with HRESULT {pop_hr:#010x}"
            )));
        }
        Ok(cqe.result_code)
    }

    #[inline]
    fn encode_user_data(slot_idx: usize, gen: u32) -> usize {
        ((gen as usize) << 16) | (slot_idx & 0xFFFF)
    }

    #[inline]
    fn decode_user_data(user_data: usize) -> (usize, u32) {
        (user_data & 0xFFFF, (user_data >> 16) as u32)
    }

    /// Inner exclusive ring state.
    ///
    /// **CRITICAL DROP ORDER**: `Drop::drop` explicitly unregisters buffers and files and closes
    /// `HIoRing` BEFORE `arena` (`VirtualFree`) and `files` (`CloseHandle`) drop, guaranteeing
    /// zero leaked kernel MDLs, zero leaked file object references, and zero handle leaks.
    struct RingInner {
        api: &'static IoRingApi,
        ring: HIoRing,
        arena: VirtualRingArena,
        slab_ring: RegisteredSlabRing,
        files: Vec<OwnedFileHandle>,
        files_registered: bool,
        buffers_registered: bool,
        sq_capacity: usize,
        op_generation: u32,
        // Reusable scratch buffers to keep steady-state batches allocation-minimal.
        free_slots: Vec<usize>,
        slot_states: Vec<Option<(usize, u32)>>,
    }

    #[derive(Clone, Copy)]
    struct DirectReadOp {
        orig_idx: usize,
        handle_idx: u32,
        file_offset: u64,
        length: u32,
        buf_ref: IoRingBufferRef,
    }

    unsafe impl Send for RingInner {}

    impl Drop for RingInner {
        fn drop(&mut self) {
            if !self.ring.is_null() {
                unsafe {
                    if self.buffers_registered {
                        if let Some(reg_b) = self.api.build_register_buffers {
                            if reg_b(self.ring, 0, std::ptr::null(), TAG_UNREG_BUFFERS) >= 0 {
                                let _ =
                                    submit_and_wait_sync_op(self.api, self.ring, TAG_UNREG_BUFFERS);
                            }
                        }
                        self.buffers_registered = false;
                    }
                    if self.files_registered {
                        if let Some(reg_f) = self.api.build_register_files {
                            if reg_f(self.ring, 0, std::ptr::null(), TAG_UNREG_FILES) >= 0 {
                                let _ =
                                    submit_and_wait_sync_op(self.api, self.ring, TAG_UNREG_FILES);
                            }
                        }
                        self.files_registered = false;
                    }
                    let _ = (self.api.close)(self.ring);
                }
                self.ring = std::ptr::null_mut();
            }
            // Afterwards Rust drops `self.arena` (`VirtualFree`) and `self.files` (`CloseHandle`).
        }
    }

    impl RingInner {
        #[inline]
        fn file_ref(&self, handle_idx: u32) -> IoRingHandleRef {
            if self.files_registered {
                IoRingHandleRef::from_index(handle_idx)
            } else {
                IoRingHandleRef::from_handle(self.files[handle_idx as usize].handle)
            }
        }

        #[inline]
        fn buffer_ref(&self, slot_idx: usize) -> IoRingBufferRef {
            // Only use registered slot indices for `self.arena` when the internal arena itself
            // is the active registered buffer set (not when an external `RegisteredSlabRing` is
            // registered on the ring).
            if self.buffers_registered && !self.slab_ring.is_registered() {
                IoRingBufferRef::from_registered(slot_idx as u32, 0)
            } else {
                IoRingBufferRef::from_ptr(self.arena.slot_ptr(slot_idx) as *mut c_void)
            }
        }

        /// Registers caller-owned `<= 16 MiB` aligned slabs via `BuildIoRingRegisterBuffers`,
        /// falling back cleanly to re-registering `self.arena` (`VirtualRingArena`) if the OS
        /// rejects MDL registration (e.g. working-set quota or CUDA pinned-page conflict).
        fn register_external_slabs(&mut self, mut ring: RegisteredSlabRing) -> Result<bool, BwError> {
            let can_reg = self.api.build_register_buffers.is_some()
                && self
                    .api
                    .is_op_supported
                    .is_none_or(|f| unsafe { f(self.ring, IORING_OP_REGISTER_BUFFERS) != 0 });
            if !can_reg {
                return Ok(false);
            }
            let reg_b = self.api.build_register_buffers.unwrap();

            if self.buffers_registered {
                unsafe {
                    if reg_b(self.ring, 0, std::ptr::null(), TAG_UNREG_BUFFERS) >= 0 {
                        let _ = submit_and_wait_sync_op(self.api, self.ring, TAG_UNREG_BUFFERS);
                    }
                }
                self.buffers_registered = false;
                self.slab_ring = RegisteredSlabRing::empty();
            }

            let infos: Vec<IoRingBufferInfo> = ring
                .slabs()
                .iter()
                .map(|s| IoRingBufferInfo {
                    address: s.addr as *mut c_void,
                    length: s.len as u32,
                })
                .collect();

            let build_hr = unsafe {
                reg_b(
                    self.ring,
                    infos.len() as u32,
                    infos.as_ptr(),
                    TAG_REG_BUFFERS,
                )
            };
            if build_hr >= 0 {
                if let Ok(cqe_hr) =
                    unsafe { submit_and_wait_sync_op(self.api, self.ring, TAG_REG_BUFFERS) }
                {
                    if cqe_hr >= 0 {
                        ring.registered = true;
                        self.slab_ring = ring;
                        self.buffers_registered = true;
                        return Ok(true);
                    }
                }
            }

            // Safe fallback: re-register the internal `VirtualRingArena` so bounce reads stay fast.
            self.reregister_fallback_arena();
            Ok(false)
        }

        fn reregister_fallback_arena(&mut self) {
            self.slab_ring = RegisteredSlabRing::empty();
            if let Some(reg_b) = self.api.build_register_buffers {
                if self.buffers_registered {
                    unsafe {
                        if reg_b(self.ring, 0, std::ptr::null(), TAG_UNREG_BUFFERS) >= 0 {
                            let _ = submit_and_wait_sync_op(self.api, self.ring, TAG_UNREG_BUFFERS);
                        }
                    }
                    self.buffers_registered = false;
                }
                let infos = self.arena.build_buffer_infos();
                let build_hr = unsafe {
                    reg_b(
                        self.ring,
                        infos.len() as u32,
                        infos.as_ptr(),
                        TAG_REG_BUFFERS,
                    )
                };
                if build_hr >= 0 {
                    if let Ok(cqe_hr) =
                        unsafe { submit_and_wait_sync_op(self.api, self.ring, TAG_REG_BUFFERS) }
                    {
                        if cqe_hr >= 0 {
                            self.buffers_registered = true;
                        }
                    }
                }
            }
        }

        /// Executes zero-bounce direct NVMe-to-caller-slice `DirectReadOp`s without touching
        /// `self.arena` or executing `.copy_from_slice()`.
        fn execute_direct_ops(
            &mut self,
            ops: &[DirectReadOp],
            max_in_flight: usize,
            spin_poll_iters: u32,
            counters: &IoRingCounters,
            results: &mut [usize],
        ) -> Result<(), BwError> {
            if ops.is_empty() {
                return Ok(());
            }

            let active_slots = max_in_flight.min(self.sq_capacity).max(1);
            self.free_slots.clear();
            for s in (0..active_slots).rev() {
                self.free_slots.push(s);
            }
            if self.slot_states.len() < active_slots {
                self.slot_states.resize(active_slots, None);
            } else {
                self.slot_states[..active_slots].fill(None);
            }

            let total_ops = ops.len();
            let mut next_op = 0usize;
            let mut in_flight = 0usize;
            let mut pending_sqes = 0usize;
            let mut first_error: Option<BwError> = None;

            let mut local_sqes = 0u64;
            let mut local_cqes = 0u64;
            let mut local_phys_bytes = 0u64;
            let mut local_submits = 0u64;
            let mut local_zero_syscall_pops = 0u64;

            let refill_batch = (active_slots / 4).clamp(1, 16);

            let drain_direct_cqe = |ring_inner: &mut RingInner,
                                        cqe: IoRingCqe,
                                        in_flight: &mut usize,
                                        first_error: &mut Option<BwError>,
                                        local_cqes: &mut u64,
                                        local_zero_syscall_pops: &mut u64,
                                        local_phys_bytes: &mut u64,
                                        results: &mut [usize]| {
                *local_cqes += 1;
                *local_zero_syscall_pops += 1;
                let (slot_idx, cqe_gen) = decode_user_data(cqe.user_data);
                if slot_idx >= active_slots {
                    if first_error.is_none() {
                        *first_error = Some(BwError::DirectIo(format!(
                            "IoRing direct CQE corrupt user_data={:#x}",
                            cqe.user_data
                        )));
                    }
                    *in_flight = in_flight.saturating_sub(1);
                } else if let Some((op_idx, expected_gen)) = ring_inner.slot_states[slot_idx].take()
                {
                    *in_flight -= 1;
                    if cqe_gen != expected_gen && first_error.is_none() {
                        *first_error = Some(BwError::DirectIo(format!(
                            "IoRing direct CQE generation mismatch on slot {slot_idx}: got {cqe_gen}, expected {expected_gen}"
                        )));
                    } else if cqe.result_code >= 0 || is_eof_hresult(cqe.result_code) {
                        let op = &ops[op_idx];
                        let valid_bytes = cqe.information.min(op.length as usize);
                        *local_phys_bytes += valid_bytes as u64;
                        if first_error.is_none() {
                            results[op.orig_idx] += valid_bytes;
                        }
                    } else if first_error.is_none() {
                        let op = &ops[op_idx];
                        *first_error = Some(BwError::DirectIo(format!(
                            "IoRing direct CQE failed for op {op_idx} (offset={}, len={}): HRESULT {:#010x}",
                            op.file_offset, op.length, cqe.result_code
                        )));
                    }
                    ring_inner.free_slots.push(slot_idx);
                } else {
                    if first_error.is_none() {
                        *first_error = Some(BwError::DirectIo(format!(
                            "IoRing unexpected direct CQE for idle slot {slot_idx}"
                        )));
                    }
                    *in_flight = in_flight.saturating_sub(1);
                }
            };

            while next_op < total_ops || in_flight > 0 {
                while first_error.is_none() && next_op < total_ops && in_flight < active_slots {
                    let Some(slot_idx) = self.free_slots.pop() else {
                        break;
                    };
                    let op = &ops[next_op];
                    let gen = self.next_generation();
                    let user_data = encode_user_data(slot_idx, gen);
                    let hr = unsafe {
                        (self.api.build_read)(
                            self.ring,
                            self.file_ref(op.handle_idx),
                            op.buf_ref,
                            op.length,
                            op.file_offset,
                            user_data,
                            IORING_SQE_FLAGS_NONE,
                        )
                    };
                    if hr == IORING_E_SUBMISSION_QUEUE_FULL {
                        self.free_slots.push(slot_idx);
                        break;
                    }
                    if hr < 0 {
                        self.free_slots.push(slot_idx);
                        first_error = Some(BwError::DirectIo(format!(
                            "BuildIoRingReadFile(direct offset={}, len={}) failed with HRESULT {hr:#010x}",
                            op.file_offset, op.length
                        )));
                        break;
                    }
                    self.slot_states[slot_idx] = Some((next_op, gen));
                    in_flight += 1;
                    pending_sqes += 1;
                    local_sqes += 1;
                    next_op += 1;
                }

                if pending_sqes > 0 {
                    let prev_in_flight = in_flight - pending_sqes;
                    let wait_ops = if total_ops <= 2 && next_op == total_ops {
                        in_flight as u32
                    } else {
                        0u32
                    };
                    let wait_ms = if wait_ops > 0 { INFINITE } else { 0 };
                    let mut submitted = 0u32;
                    let hr =
                        unsafe { (self.api.submit)(self.ring, wait_ops, wait_ms, &mut submitted) };
                    local_submits += 1;
                    if hr < 0 {
                        let accepted = (submitted as usize).min(pending_sqes);
                        in_flight = prev_in_flight + accepted;
                        pending_sqes = 0;
                        if first_error.is_none() {
                            first_error = Some(BwError::DirectIo(format!(
                                "SubmitIoRing(direct wait_ops={wait_ops}) failed with HRESULT {hr:#010x}"
                            )));
                        }
                        if in_flight == 0 {
                            break;
                        }
                    } else {
                        pending_sqes = 0;
                    }
                }

                if in_flight == 0 {
                    break;
                }

                let target_free = if first_error.is_none() && next_op < total_ops {
                    refill_batch.min(total_ops - next_op)
                } else {
                    in_flight
                };

                let mut fatal_ring_err = false;
                while in_flight > 0 {
                    let mut popped_now = 0usize;
                    loop {
                        let mut cqe = IoRingCqe::default();
                        let pop_hr = unsafe { (self.api.pop_cqe)(self.ring, &mut cqe) };
                        if pop_hr == S_OK {
                            drain_direct_cqe(
                                self,
                                cqe,
                                &mut in_flight,
                                &mut first_error,
                                &mut local_cqes,
                                &mut local_zero_syscall_pops,
                                &mut local_phys_bytes,
                                results,
                            );
                            popped_now += 1;
                            if in_flight == 0
                                || (first_error.is_none()
                                    && next_op < total_ops
                                    && self.free_slots.len() >= target_free)
                            {
                                break;
                            }
                        } else if pop_hr == S_FALSE {
                            break;
                        } else {
                            if first_error.is_none() {
                                first_error = Some(BwError::DirectIo(format!(
                                    "PopIoRingCompletion(direct) returned HRESULT {pop_hr:#010x}"
                                )));
                            }
                            fatal_ring_err = true;
                            break;
                        }
                    }

                    if in_flight == 0 || fatal_ring_err {
                        break;
                    }
                    if first_error.is_none()
                        && next_op < total_ops
                        && self.free_slots.len() >= target_free
                    {
                        break;
                    }
                    if popped_now > 0 {
                        continue;
                    }

                    let mut cqe = IoRingCqe::default();
                    let mut found = false;
                    let mut spin_err = None;
                    for _ in 0..spin_poll_iters {
                        std::hint::spin_loop();
                        let hr2 = unsafe { (self.api.pop_cqe)(self.ring, &mut cqe) };
                        if hr2 == S_OK {
                            found = true;
                            break;
                        }
                        if hr2 != S_FALSE {
                            spin_err = Some(hr2);
                            break;
                        }
                    }
                    if let Some(hr2) = spin_err {
                        if first_error.is_none() {
                            first_error = Some(BwError::DirectIo(format!(
                                "PopIoRingCompletion(direct) failed with HRESULT {hr2:#010x}"
                            )));
                        }
                        fatal_ring_err = true;
                        break;
                    }
                    if found {
                        drain_direct_cqe(
                            self,
                            cqe,
                            &mut in_flight,
                            &mut first_error,
                            &mut local_cqes,
                            &mut local_zero_syscall_pops,
                            &mut local_phys_bytes,
                            results,
                        );
                        if in_flight == 0
                            || (first_error.is_none()
                                && next_op < total_ops
                                && self.free_slots.len() >= target_free)
                        {
                            break;
                        }
                        continue;
                    }
                    if first_error.is_none() && next_op < total_ops && !self.free_slots.is_empty() {
                        break;
                    }

                    let mut submitted = 0u32;
                    let wait_timeout = if first_error.is_some() { 5000 } else { INFINITE };
                    let wait_hr =
                        unsafe { (self.api.submit)(self.ring, 1, wait_timeout, &mut submitted) };
                    local_submits += 1;
                    if wait_hr < 0 {
                        if first_error.is_none() {
                            first_error = Some(BwError::DirectIo(format!(
                                "SubmitIoRing(direct wait=1) failed with HRESULT {wait_hr:#010x}"
                            )));
                        }
                        fatal_ring_err = true;
                        break;
                    }
                }
                if fatal_ring_err {
                    break;
                }
            }

            counters
                .physical_sqes_submitted
                .fetch_add(local_sqes, Ordering::Relaxed);
            counters
                .physical_cqes_harvested
                .fetch_add(local_cqes, Ordering::Relaxed);
            counters
                .physical_bytes_read
                .fetch_add(local_phys_bytes, Ordering::Relaxed);
            counters
                .zero_bounce_bytes_read
                .fetch_add(local_phys_bytes, Ordering::Relaxed);
            counters
                .submit_syscalls
                .fetch_add(local_submits, Ordering::Relaxed);
            counters
                .zero_syscall_cqe_pops
                .fetch_add(local_zero_syscall_pops, Ordering::Relaxed);

            if let Some(err) = first_error {
                Err(err)
            } else {
                Ok(())
            }
        }

        #[inline]
        fn next_generation(&mut self) -> u32 {
            self.op_generation = self.op_generation.wrapping_add(1);
            if self.op_generation == 0 {
                self.op_generation = 1;
            }
            self.op_generation
        }

        /// Executes a coalesced/striped plan using sliding-window pipelined `SubmitIoRing` and
        /// zero-syscall user-mode `PopIoRingCompletion` out-of-order harvesting.
        #[allow(clippy::too_many_arguments)]
        fn execute_plan<F>(
            &mut self,
            plan: &CoalescedPlan,
            max_in_flight: usize,
            spin_poll_iters: u32,
            counters: &IoRingCounters,
            mut on_op_complete: F,
        ) -> Result<(), BwError>
        where
            F: FnMut(&PhysicalReadOp, &[u8]),
        {
            if plan.ops.is_empty() {
                return Ok(());
            }

            let active_slots = max_in_flight
                .min(self.arena.slot_count)
                .min(self.sq_capacity)
                .max(1);
            self.free_slots.clear();
            for s in (0..active_slots).rev() {
                self.free_slots.push(s);
            }
            if self.slot_states.len() < active_slots {
                self.slot_states.resize(active_slots, None);
            } else {
                self.slot_states[..active_slots].fill(None);
            }

            let total_ops = plan.ops.len();
            let mut next_op = 0usize;
            let mut in_flight = 0usize;
            let mut pending_sqes = 0usize;
            let mut first_error: Option<BwError> = None;

            let mut local_sqes = 0u64;
            let mut local_cqes = 0u64;
            let mut local_phys_bytes = 0u64;
            let mut local_submits = 0u64;
            let mut local_zero_syscall_pops = 0u64;

            // Batched refill threshold: wait until `refill_batch` slots have freed before calling
            // `SubmitIoRing` again so we amortize kernel submissions 8x..16x while keeping NVMe
            // hardware queue depth continuously pinned at 75%..100% of `active_slots`.
            let refill_batch = (active_slots / 4).clamp(1, 16);

            let drain_ready_cqe = |ring_inner: &mut RingInner,
                                       cqe: IoRingCqe,
                                       in_flight: &mut usize,
                                       first_error: &mut Option<BwError>,
                                       local_cqes: &mut u64,
                                       local_zero_syscall_pops: &mut u64,
                                       local_phys_bytes: &mut u64,
                                       on_op_complete: &mut F| {
                *local_cqes += 1;
                *local_zero_syscall_pops += 1;
                let (slot_idx, cqe_gen) = decode_user_data(cqe.user_data);
                if slot_idx >= active_slots {
                    if first_error.is_none() {
                        *first_error = Some(BwError::DirectIo(format!(
                            "IoRing CQE corrupt user_data={:#x}",
                            cqe.user_data
                        )));
                    }
                    *in_flight = in_flight.saturating_sub(1);
                } else if let Some((op_idx, expected_gen)) = ring_inner.slot_states[slot_idx].take()
                {
                    *in_flight -= 1;
                    if cqe_gen != expected_gen && first_error.is_none() {
                        *first_error = Some(BwError::DirectIo(format!(
                            "IoRing CQE generation mismatch on slot {slot_idx}: got {cqe_gen}, expected {expected_gen}"
                        )));
                    } else if cqe.result_code >= 0 || is_eof_hresult(cqe.result_code) {
                        let op = &plan.ops[op_idx];
                        let valid_bytes = cqe.information.min(op.length as usize);
                        *local_phys_bytes += valid_bytes as u64;
                        if first_error.is_none() {
                            let slice = ring_inner.arena.slot_slice(slot_idx, valid_bytes);
                            on_op_complete(op, slice);
                        }
                    } else if first_error.is_none() {
                        let op = &plan.ops[op_idx];
                        *first_error = Some(BwError::DirectIo(format!(
                            "IoRing CQE failed for op {op_idx} (offset={}, len={}): HRESULT {:#010x}",
                            op.file_offset, op.length, cqe.result_code
                        )));
                    }
                    ring_inner.free_slots.push(slot_idx);
                } else {
                    if first_error.is_none() {
                        *first_error = Some(BwError::DirectIo(format!(
                            "IoRing unexpected CQE for idle slot {slot_idx}"
                        )));
                    }
                    *in_flight = in_flight.saturating_sub(1);
                }
            };

            while next_op < total_ops || in_flight > 0 {
                // 1. Fill Submission Queue up to active_slots (batched sliding window).
                while first_error.is_none() && next_op < total_ops && in_flight < active_slots {
                    let Some(slot_idx) = self.free_slots.pop() else {
                        break;
                    };
                    let op = &plan.ops[next_op];
                    let gen = self.next_generation();
                    let user_data = encode_user_data(slot_idx, gen);
                    let hr = unsafe {
                        (self.api.build_read)(
                            self.ring,
                            self.file_ref(op.handle_idx),
                            self.buffer_ref(slot_idx),
                            op.length,
                            op.file_offset,
                            user_data,
                            IORING_SQE_FLAGS_NONE,
                        )
                    };
                    if hr == IORING_E_SUBMISSION_QUEUE_FULL {
                        self.free_slots.push(slot_idx);
                        break;
                    }
                    if hr < 0 {
                        self.free_slots.push(slot_idx);
                        first_error = Some(BwError::DirectIo(format!(
                            "BuildIoRingReadFile(offset={}, len={}) failed with HRESULT {hr:#010x}",
                            op.file_offset, op.length
                        )));
                        break;
                    }
                    self.slot_states[slot_idx] = Some((next_op, gen));
                    in_flight += 1;
                    pending_sqes += 1;
                    local_sqes += 1;
                    next_op += 1;
                }

                // 2. Submit batched SQEs. For tiny 1-2 op batches with no remaining work, issue a
                //    single combined submit+wait syscall; otherwise submit non-blocking (wait=0)
                //    and harvest via zero-syscall user-mode CQ polling!
                if pending_sqes > 0 {
                    let prev_in_flight = in_flight - pending_sqes;
                    let wait_ops = if total_ops <= 2 && next_op == total_ops {
                        in_flight as u32
                    } else {
                        0u32
                    };
                    let wait_ms = if wait_ops > 0 { INFINITE } else { 0 };
                    let mut submitted = 0u32;
                    let hr =
                        unsafe { (self.api.submit)(self.ring, wait_ops, wait_ms, &mut submitted) };
                    local_submits += 1;
                    if hr < 0 {
                        let accepted = (submitted as usize).min(pending_sqes);
                        in_flight = prev_in_flight + accepted;
                        pending_sqes = 0;
                        if first_error.is_none() {
                            first_error = Some(BwError::DirectIo(format!(
                                "SubmitIoRing(wait_ops={wait_ops}) failed with HRESULT {hr:#010x}"
                            )));
                        }
                        if in_flight == 0 {
                            break;
                        }
                    } else {
                        pending_sqes = 0;
                    }
                }

                if in_flight == 0 {
                    break;
                }

                // 3. Zero-syscall user-mode CQ ring-buffer polling & batched out-of-order harvest.
                //    Keep harvesting until we free a full `refill_batch` of slots (when more ops
                //    remain) or drain all remaining `in_flight` ops at the tail.
                let target_free = if first_error.is_none() && next_op < total_ops {
                    refill_batch.min(total_ops - next_op)
                } else {
                    in_flight
                };

                let mut fatal_ring_err = false;
                while in_flight > 0 {
                    // Drain all immediately ready CQEs from user-mode CQ without syscalls.
                    let mut popped_now = 0usize;
                    loop {
                        let mut cqe = IoRingCqe::default();
                        let pop_hr = unsafe { (self.api.pop_cqe)(self.ring, &mut cqe) };
                        if pop_hr == S_OK {
                            drain_ready_cqe(
                                self,
                                cqe,
                                &mut in_flight,
                                &mut first_error,
                                &mut local_cqes,
                                &mut local_zero_syscall_pops,
                                &mut local_phys_bytes,
                                &mut on_op_complete,
                            );
                            popped_now += 1;
                            if in_flight == 0
                                || (first_error.is_none()
                                    && next_op < total_ops
                                    && self.free_slots.len() >= target_free)
                            {
                                break;
                            }
                        } else if pop_hr == S_FALSE {
                            break;
                        } else {
                            if first_error.is_none() {
                                first_error = Some(BwError::DirectIo(format!(
                                    "PopIoRingCompletion returned unexpected HRESULT {pop_hr:#010x}"
                                )));
                            }
                            fatal_ring_err = true;
                            break;
                        }
                    }

                    if in_flight == 0 || fatal_ring_err {
                        break;
                    }
                    if first_error.is_none()
                        && next_op < total_ops
                        && self.free_slots.len() >= target_free
                    {
                        // Enough slots freed to issue a batched SQ refill while NVMe is still full!
                        break;
                    }
                    if popped_now > 0 {
                        // A completion just arrived — loop immediately to check for more ready CQEs.
                        continue;
                    }

                    // Bounded zero-syscall user-mode spin poll on the shared CQ ring buffer.
                    let mut cqe = IoRingCqe::default();
                    let mut found = false;
                    let mut spin_err = None;
                    for _ in 0..spin_poll_iters {
                        std::hint::spin_loop();
                        let hr2 = unsafe { (self.api.pop_cqe)(self.ring, &mut cqe) };
                        if hr2 == S_OK {
                            found = true;
                            break;
                        }
                        if hr2 != S_FALSE {
                            spin_err = Some(hr2);
                            break;
                        }
                    }

                    if let Some(hr2) = spin_err {
                        if first_error.is_none() {
                            first_error = Some(BwError::DirectIo(format!(
                                "PopIoRingCompletion failed with HRESULT {hr2:#010x}"
                            )));
                        }
                        fatal_ring_err = true;
                        break;
                    }

                    if found {
                        drain_ready_cqe(
                            self,
                            cqe,
                            &mut in_flight,
                            &mut first_error,
                            &mut local_cqes,
                            &mut local_zero_syscall_pops,
                            &mut local_phys_bytes,
                            &mut on_op_complete,
                        );
                        if in_flight == 0
                            || (first_error.is_none()
                                && next_op < total_ops
                                && self.free_slots.len() >= target_free)
                        {
                            break;
                        }
                        continue;
                    }

                    // If some slots already freed before spin timed out, refill SQ now instead of
                    // idling below max QD; otherwise yield in kernel until 1 completion lands.
                    if first_error.is_none() && next_op < total_ops && !self.free_slots.is_empty() {
                        break;
                    }

                    let mut submitted = 0u32;
                    let wait_timeout = if first_error.is_some() { 5000 } else { INFINITE };
                    let wait_hr =
                        unsafe { (self.api.submit)(self.ring, 1, wait_timeout, &mut submitted) };
                    local_submits += 1;
                    if wait_hr < 0 {
                        if first_error.is_none() {
                            first_error = Some(BwError::DirectIo(format!(
                                "SubmitIoRing(wait=1) failed with HRESULT {wait_hr:#010x}"
                            )));
                        }
                        fatal_ring_err = true;
                        break;
                    }
                }
                if fatal_ring_err {
                    break;
                }
            }

            counters
                .physical_sqes_submitted
                .fetch_add(local_sqes, Ordering::Relaxed);
            counters
                .physical_cqes_harvested
                .fetch_add(local_cqes, Ordering::Relaxed);
            counters
                .physical_bytes_read
                .fetch_add(local_phys_bytes, Ordering::Relaxed);
            counters
                .coalesced_spans_merged
                .fetch_add(plan.spans_absorbed, Ordering::Relaxed);
            counters
                .submit_syscalls
                .fetch_add(local_submits, Ordering::Relaxed);
            counters
                .zero_syscall_cqe_pops
                .fetch_add(local_zero_syscall_pops, Ordering::Relaxed);

            if let Some(err) = first_error {
                Err(err)
            } else {
                Ok(())
            }
        }
    }

    #[derive(Default)]
    struct IoRingCounters {
        bytes_read: AtomicU64,
        ops_completed: AtomicU64,
        physical_sqes_submitted: AtomicU64,
        physical_cqes_harvested: AtomicU64,
        physical_bytes_read: AtomicU64,
        coalesced_spans_merged: AtomicU64,
        submit_syscalls: AtomicU64,
        zero_syscall_cqe_pops: AtomicU64,
        zero_bounce_bytes_read: AtomicU64,
        bounce_fallback_bytes_read: AtomicU64,
        fg_ops_completed: AtomicU64,
        bg_ops_completed: AtomicU64,
    }

    struct IoRingState {
        file_lens: Vec<u64>,
        queue_depth: usize,
        config: IoRingConfig,
        files_registered: bool,
        buffers_registered: AtomicBool,
        registered_slot_count: usize,
        registered_slot_bytes: usize,
        registered_slab_count: AtomicUsize,
        registered_slab_max_bytes: AtomicUsize,
        zero_bounce_active: AtomicBool,
        slab_ring_registered: AtomicBool,
        fg_waiters: AtomicUsize,
        inner: Mutex<RingInner>,
        counters: IoRingCounters,
    }

    pub struct IoRingDirectIoReader {
        state: Box<IoRingState>,
    }

    unsafe impl Send for IoRingDirectIoReader {}
    unsafe impl Sync for IoRingDirectIoReader {}

    impl IoRingDirectIoReader {
        pub fn open(path: &Path, queue_depth: usize) -> Result<Self, BwError> {
            let mut cfg = IoRingConfig::for_queue_depth(queue_depth);
            // Auto-scale slot size for tiny test files (< 16 MiB) while preserving full 1 MiB
            // slots on real NVMe shards & expert slab caches.
            if let Ok(meta) = std::fs::metadata(path) {
                let len = meta.len();
                if len > 0 && len < 16 * 1024 * 1024 {
                    let capped = align_up_4k(len).clamp(64 * 1024, 256 * 1024);
                    cfg.slot_bytes = capped as usize;
                }
            }
            Self::open_multi(&[path], cfg)
        }

        pub fn open_with_config(path: &Path, config: IoRingConfig) -> Result<Self, BwError> {
            Self::open_multi(&[path], config)
        }

        /// Opens one or more shard files under a single Windows 11 `IoRing`, pre-registering all
        /// file handles (`BuildIoRingRegisterFileHandles`) and a pre-faulted pinned buffer ring
        /// (`BuildIoRingRegisterBuffers`) for QD=32..64 saturated DirectIO.
        pub fn open_multi(paths: &[&Path], config: IoRingConfig) -> Result<Self, BwError> {
            if paths.is_empty() {
                return Err(BwError::InvalidShape(
                    "IoRingDirectIoReader::open_multi requires at least one path".into(),
                ));
            }
            let api = load_api().ok_or_else(|| {
                BwError::DirectIo("Windows 11 IoRing API unavailable in KernelBase.dll".into())
            })?;

            let mut files = Vec::with_capacity(paths.len());
            for path in paths {
                files.push(OwnedFileHandle::open_direct_io(path)?);
            }
            let file_lens: Vec<u64> = files.iter().map(|f| f.file_len).collect();
            let raw_handles: Vec<isize> = files.iter().map(|f| f.handle).collect();

            let max_sq = api.caps.max_submission_queue_size.max(1) as usize;
            let max_cq = api.caps.max_completion_queue_size.max(1) as usize;
            let qd = config.queue_depth.clamp(1, 64).min(max_sq);

            // Over-provision SQ/CQ slightly above `qd` so registration ops and continuous
            // sliding-window refills never stall on SQ/CQ full conditions.
            let sq_req = qd
                .saturating_mul(2)
                .next_power_of_two()
                .max(16)
                .min(max_sq);
            let cq_req = sq_req.saturating_mul(2).min(max_cq).max(sq_req);

            let version = api.caps.max_version.min(IORING_VERSION_4);
            let create_flags = IoRingCreateFlags {
                required: 0,
                advisory: IORING_CREATE_SKIP_BUILDER_PARAM_CHECKS,
            };

            let mut ring: HIoRing = std::ptr::null_mut();
            let hr = unsafe {
                (api.create)(version, create_flags, sq_req as u32, cq_req as u32, &mut ring)
            };
            if hr < 0 || ring.is_null() {
                return Err(BwError::DirectIo(format!(
                    "CreateIoRing(version={version}, sq={sq_req}, cq={cq_req}) failed with HRESULT {hr:#010x}"
                )));
            }

            let mut sq_capacity = sq_req;
            if let Some(get_info) = api.get_info {
                let mut info = IoRingInfo::default();
                if unsafe { get_info(ring, &mut info) } >= 0 && info.submission_queue_size > 0 {
                    sq_capacity = info.submission_queue_size as usize;
                }
            }

            // 1. Pre-register file handles via BuildIoRingRegisterFileHandles.
            let mut files_registered = false;
            if config.enable_registered_files {
                let supported = api
                    .is_op_supported
                    .is_none_or(|f| unsafe { f(ring, IORING_OP_REGISTER_FILES) != 0 });
                if supported {
                    if let Some(reg_files) = api.build_register_files {
                        let build_hr = unsafe {
                            reg_files(
                                ring,
                                raw_handles.len() as u32,
                                raw_handles.as_ptr(),
                                TAG_REG_FILES,
                            )
                        };
                        if build_hr >= 0 {
                            if let Ok(cqe_hr) =
                                unsafe { submit_and_wait_sync_op(api, ring, TAG_REG_FILES) }
                            {
                                if cqe_hr >= 0 {
                                    files_registered = true;
                                }
                            }
                        }
                    }
                }
            }

            // 2. Allocate and pre-register pinned buffer ring via BuildIoRingRegisterBuffers
            //    with graceful quota step-down if the OS working set limit restricts MDL size.
            let desired_slots = if config.ring_slots == 0 {
                qd
            } else {
                config.ring_slots.clamp(1, 128)
            };
            let desired_slot_bytes = align_up_4k(
                config
                    .slot_bytes
                    .clamp(SECTOR_SIZE_4K as usize, MAX_IORING_SLOT_BYTES) as u64,
            ) as usize;

            let can_register_buffers = config.enable_registered_buffers
                && api.build_register_buffers.is_some()
                && api
                    .is_op_supported
                    .is_none_or(|f| unsafe { f(ring, IORING_OP_REGISTER_BUFFERS) != 0 });

            let mut buffers_registered = false;
            let mut chosen_arena: Option<VirtualRingArena> = None;

            if can_register_buffers {
                let reg_buffers = api.build_register_buffers.unwrap();
                let mut try_slots = desired_slots;
                let mut try_slot_bytes = desired_slot_bytes;
                for _attempt in 0..5 {
                    if let Ok(arena) = VirtualRingArena::alloc_prefaulted(try_slots, try_slot_bytes)
                    {
                        let infos = arena.build_buffer_infos();
                        let build_hr = unsafe {
                            reg_buffers(
                                ring,
                                infos.len() as u32,
                                infos.as_ptr(),
                                TAG_REG_BUFFERS,
                            )
                        };
                        if build_hr >= 0 {
                            if let Ok(cqe_hr) =
                                unsafe { submit_and_wait_sync_op(api, ring, TAG_REG_BUFFERS) }
                            {
                                if cqe_hr >= 0 {
                                    buffers_registered = true;
                                    chosen_arena = Some(arena);
                                    break;
                                }
                            }
                        }
                        // Drop `arena` before stepping down size so VirtualFree releases memory.
                    }
                    if try_slots > 8 {
                        try_slots = (try_slots / 2).max(8);
                    } else if try_slot_bytes > 64 * 1024 {
                        try_slot_bytes = (try_slot_bytes / 2).max(64 * 1024);
                    } else {
                        break;
                    }
                }
            }

            let arena = match chosen_arena {
                Some(a) => a,
                None => match VirtualRingArena::alloc_prefaulted(desired_slots, desired_slot_bytes)
                {
                    Ok(a) => a,
                    Err(e) => {
                        // Cleanly close IoRing before returning error (files drop automatically).
                        unsafe {
                            if files_registered {
                                if let Some(reg_f) = api.build_register_files {
                                    if reg_f(ring, 0, std::ptr::null(), TAG_UNREG_FILES) >= 0 {
                                        let _ = submit_and_wait_sync_op(api, ring, TAG_UNREG_FILES);
                                    }
                                }
                            }
                            let _ = (api.close)(ring);
                        }
                        return Err(e);
                    }
                },
            };

            let registered_slot_count = arena.slot_count;
            let registered_slot_bytes = arena.slot_bytes;
            let free_slots = Vec::with_capacity(registered_slot_count);
            let slot_states = vec![None; registered_slot_count];

            let mut eff_config = config;
            eff_config.queue_depth = qd;
            eff_config.slot_bytes = registered_slot_bytes;
            eff_config.ring_slots = registered_slot_count;

            Ok(Self {
                state: Box::new(IoRingState {
                    file_lens,
                    queue_depth: qd,
                    config: eff_config,
                    files_registered,
                    buffers_registered: AtomicBool::new(buffers_registered),
                    registered_slot_count,
                    registered_slot_bytes,
                    registered_slab_count: AtomicUsize::new(0),
                    registered_slab_max_bytes: AtomicUsize::new(0),
                    zero_bounce_active: AtomicBool::new(false),
                    slab_ring_registered: AtomicBool::new(false),
                    fg_waiters: AtomicUsize::new(0),
                    inner: Mutex::new(RingInner {
                        api,
                        ring,
                        arena,
                        slab_ring: RegisteredSlabRing::empty(),
                        files,
                        files_registered,
                        buffers_registered,
                        sq_capacity,
                        op_generation: 1,
                        free_slots,
                        slot_states,
                    }),
                    counters: IoRingCounters::default(),
                }),
            })
        }

        #[inline]
        pub fn file_len(&self) -> u64 {
            self.state.file_lens[0]
        }

        #[inline]
        pub fn file_len_for(&self, file_id: usize) -> Option<u64> {
            self.state.file_lens.get(file_id).copied()
        }

        #[inline]
        pub fn registered_file_count(&self) -> usize {
            self.state.file_lens.len()
        }

        #[inline]
        pub fn queue_depth(&self) -> usize {
            self.state.queue_depth
        }

        #[inline]
        pub fn config(&self) -> IoRingConfig {
            self.state.config
        }

        #[inline]
        pub fn has_registered_files(&self) -> bool {
            self.state.files_registered
        }

        #[inline]
        pub fn has_registered_buffers(&self) -> bool {
            self.state.buffers_registered.load(Ordering::Acquire)
        }

        /// Returns `true` when zero-bounce direct NVMe-to-DDR5 DMA is active (either via
        /// [`RegisteredSlabRing`] `BuildIoRingRegisterBuffers` on `<= 16 MiB` aligned pinned slabs
        /// or direct 4 KiB-aligned destination DMA without a `VirtualRingArena` copy bounce).
        #[inline]
        pub fn ioring_zero_bounce_active(&self) -> bool {
            self.state.zero_bounce_active.load(Ordering::Acquire)
        }

        /// Returns `true` specifically when caller-owned slabs are actively registered via
        /// `BuildIoRingRegisterBuffers` in [`RegisteredSlabRing`].
        #[inline]
        pub fn has_registered_slab_ring(&self) -> bool {
            self.state.slab_ring_registered.load(Ordering::Acquire)
        }

        /// Registers caller-owned `<= 16 MiB` 4 KiB-aligned pinned DDR5 slabs via
        /// `BuildIoRingRegisterBuffers` (`RegisteredSlabRing`) so [`Self::read_spans_into_slices`]
        /// DMAs directly from NVMe into caller memory with zero `.copy_from_slice()` bounce and
        /// zero per-I/O kernel MDL locking. Falls back cleanly to `VirtualRingArena` returning
        /// `Ok(false)` if OS MDL quotas or pinned-memory restrictions reject registration.
        pub fn register_slab_ring(&self, slabs: &[(*mut u8, usize)]) -> Result<bool, BwError> {
            let ring = RegisteredSlabRing::from_raw_slabs(slabs)?;
            let slab_count = ring.slab_count();
            let max_slab_bytes = ring
                .slabs()
                .iter()
                .map(|s| s.len)
                .max()
                .unwrap_or(0);
            let mut inner = self.state.inner.lock().unwrap();
            let active = inner.register_external_slabs(ring)?;
            let buffers_active = inner.buffers_registered;
            drop(inner);
            self.state
                .buffers_registered
                .store(buffers_active, Ordering::Release);
            self.state
                .registered_slab_count
                .store(if active { slab_count } else { 0 }, Ordering::Release);
            self.state.registered_slab_max_bytes.store(
                if active { max_slab_bytes } else { 0 },
                Ordering::Release,
            );
            self.state
                .slab_ring_registered
                .store(active, Ordering::Release);
            self.state
                .zero_bounce_active
                .store(active, Ordering::Release);
            Ok(active)
        }

        /// Unregisters any external [`RegisteredSlabRing`] slabs and restores the internal
        /// `VirtualRingArena` fallback. Call before freeing externally registered slabs.
        pub fn unregister_slab_ring(&self) -> Result<(), BwError> {
            let mut inner = self.state.inner.lock().unwrap();
            inner.reregister_fallback_arena();
            let buffers_active = inner.buffers_registered;
            drop(inner);
            self.state
                .buffers_registered
                .store(buffers_active, Ordering::Release);
            self.state.registered_slab_count.store(0, Ordering::Release);
            self.state
                .registered_slab_max_bytes
                .store(0, Ordering::Release);
            self.state
                .slab_ring_registered
                .store(false, Ordering::Release);
            self.state
                .zero_bounce_active
                .store(false, Ordering::Release);
            Ok(())
        }

        #[inline]
        pub fn total_bytes_read(&self) -> u64 {
            self.state.counters.bytes_read.load(Ordering::Relaxed)
        }

        #[inline]
        pub fn total_ops_completed(&self) -> u64 {
            self.state.counters.ops_completed.load(Ordering::Relaxed)
        }

        pub fn stats(&self) -> IoRingStats {
            let st = &self.state;
            IoRingStats {
                logical_ops_completed: st.counters.ops_completed.load(Ordering::Relaxed),
                logical_bytes_read: st.counters.bytes_read.load(Ordering::Relaxed),
                physical_sqes_submitted: st
                    .counters
                    .physical_sqes_submitted
                    .load(Ordering::Relaxed),
                physical_cqes_harvested: st
                    .counters
                    .physical_cqes_harvested
                    .load(Ordering::Relaxed),
                physical_bytes_read: st.counters.physical_bytes_read.load(Ordering::Relaxed),
                coalesced_spans_merged: st
                    .counters
                    .coalesced_spans_merged
                    .load(Ordering::Relaxed),
                submit_syscalls: st.counters.submit_syscalls.load(Ordering::Relaxed),
                zero_syscall_cqe_pops: st
                    .counters
                    .zero_syscall_cqe_pops
                    .load(Ordering::Relaxed),
                registered_files_active: st.files_registered,
                registered_buffers_active: st.buffers_registered.load(Ordering::Acquire),
                registered_slot_count: if st.slab_ring_registered.load(Ordering::Acquire) {
                    st.registered_slab_count.load(Ordering::Acquire)
                } else {
                    st.registered_slot_count
                },
                registered_slot_bytes: if st.slab_ring_registered.load(Ordering::Acquire) {
                    st.registered_slab_max_bytes.load(Ordering::Acquire)
                } else {
                    st.registered_slot_bytes
                },
                zero_bounce_active: st.zero_bounce_active.load(Ordering::Acquire),
                zero_bounce_bytes_read: st.counters.zero_bounce_bytes_read.load(Ordering::Relaxed),
                bounce_fallback_bytes_read: st
                    .counters
                    .bounce_fallback_bytes_read
                    .load(Ordering::Relaxed),
                fg_ops_completed: st.counters.fg_ops_completed.load(Ordering::Relaxed),
                bg_ops_completed: st.counters.bg_ops_completed.load(Ordering::Relaxed),
            }
        }

        pub fn read_span(
            &self,
            span: DirectIoSpan,
            buf: &mut AlignedIoBuffer,
        ) -> Result<usize, BwError> {
            let single = [span];
            let res = self.read_spans_batch(&single, std::slice::from_mut(buf))?;
            Ok(res[0])
        }

        /// Reads a batch of 4 KiB-aligned `DirectIoSpan`s into caller `AlignedIoBuffer`s.
        ///
        /// Automatically coalesces adjacent/overlapping/nearby spans (within
        /// `config.coalesce_gap_bytes`), stripes large extents across QD=32..64 pre-registered
        /// pinned buffer slots, submits pipelined batches via `SubmitIoRing`, and harvests
        /// out-of-order completions with zero-syscall `PopIoRingCompletion` polling.
        pub fn read_spans_batch(
            &self,
            spans: &[DirectIoSpan],
            bufs: &mut [AlignedIoBuffer],
        ) -> Result<Vec<usize>, BwError> {
            if spans.len() != bufs.len() {
                return Err(BwError::InvalidShape(format!(
                    "IoRing batch mismatch: {} spans vs {} buffers",
                    spans.len(),
                    bufs.len()
                )));
            }
            if spans.is_empty() {
                return Ok(Vec::new());
            }

            for (idx, (span, buf)) in spans.iter().zip(bufs.iter()).enumerate() {
                if buf.len() < span.aligned_len as usize {
                    return Err(BwError::InvalidShape(format!(
                        "IoRing buffer[{idx}] len {} < span aligned_len {}",
                        buf.len(),
                        span.aligned_len
                    )));
                }
            }

            let st = &self.state;
            let plan = plan_coalesced_reads(
                spans,
                st.file_lens.len(),
                st.registered_slot_bytes,
                st.config.min_stripe_bytes,
                st.config.coalesce_gap_bytes,
                st.queue_depth.min(st.registered_slot_count),
            )?;

            let mut results = vec![0usize; spans.len()];
            {
                let mut inner = st.inner.lock().unwrap();
                let deliveries = &plan.deliveries;
                inner.execute_plan(
                    &plan,
                    st.queue_depth,
                    st.config.spin_poll_iters,
                    &st.counters,
                    |op, slot_data| {
                        for d in &deliveries[op.deliveries.clone()] {
                            let valid = slot_data.len().saturating_sub(d.src_offset).min(d.len);
                            if valid > 0 {
                                let dst = bufs[d.orig_idx].as_mut_slice();
                                dst[d.dst_offset..d.dst_offset + valid]
                                    .copy_from_slice(&slot_data[d.src_offset..d.src_offset + valid]);
                                results[d.orig_idx] += valid;
                            }
                        }
                    },
                )?;
            }

            let total_logical_bytes: u64 = results.iter().map(|&n| n as u64).sum();
            st.counters
                .bytes_read
                .fetch_add(total_logical_bytes, Ordering::Relaxed);
            st.counters
                .ops_completed
                .fetch_add(spans.len() as u64, Ordering::Relaxed);

            Ok(results)
        }

        /// Reads a batch of 4 KiB-aligned `DirectIoSpan`s directly into caller slices
        /// (e.g., pinned DDR5 slabs in `PinnedRamPool`) with **zero `.copy_from_slice()` DDR5
        /// bounce** whenever destination slices are 4 KiB-aligned:
        /// - If a [`RegisteredSlabRing`] (`<= 16 MiB` pinned slabs registered via
        ///   `BuildIoRingRegisterBuffers`) covers the slice, submits `IoRingBufferRef::from_registered`.
        /// - Otherwise for 4 KiB-aligned slices, submits direct `IoRingBufferRef::from_ptr` DMA.
        /// - Unaligned caller slices safely fall back to the pre-registered `VirtualRingArena`.
        pub fn read_spans_into_slices(
            &self,
            spans: &[DirectIoSpan],
            dst_slices: &mut [&mut [u8]],
        ) -> Result<Vec<usize>, BwError> {
            self.read_spans_into_slices_with_priority(spans, dst_slices, IoRingPriority::FgCritical)
        }

        /// Reads background warm-up / prefetch spans with in-flight QD strictly capped to
        /// `(QD / 4).max(1)` and yielding between chunks whenever foreground (`FgCritical`) work
        /// is queued.
        pub fn read_bg_warm_spans_into_slices(
            &self,
            spans: &[DirectIoSpan],
            dst_slices: &mut [&mut [u8]],
        ) -> Result<Vec<usize>, BwError> {
            self.read_spans_into_slices_with_priority(spans, dst_slices, IoRingPriority::BgWarm)
        }

        /// Foreground-first prioritized drain: drains all `FgCritical` spans at full `QD` FIRST,
        /// then drains `BgWarm` spans strictly capped to `bg_warm_qd_cap(QD)` (`QD / 4`).
        pub fn read_prioritized_spans_into_slices(
            &self,
            spans: &[PrioritizedIoSpan],
            dst_slices: &mut [&mut [u8]],
        ) -> Result<Vec<usize>, BwError> {
            if spans.len() != dst_slices.len() {
                return Err(BwError::InvalidShape(format!(
                    "IoRing prioritized batch mismatch: {} spans vs {} slices",
                    spans.len(),
                    dst_slices.len()
                )));
            }
            if spans.is_empty() {
                return Ok(Vec::new());
            }

            let mut results = vec![0usize; spans.len()];
            let mut fg_idx = Vec::with_capacity(spans.len());
            let mut bg_idx = Vec::new();
            for (i, ps) in spans.iter().enumerate() {
                match ps.priority {
                    IoRingPriority::FgCritical => fg_idx.push(i),
                    IoRingPriority::BgWarm => bg_idx.push(i),
                }
            }

            // Convert `&mut [&mut [u8]]` to raw pointer+len pairs once so we can safely form
            // disjoint `&mut [u8]` subsets for the FgCritical pass followed by the BgWarm pass.
            let slice_ptrs: Vec<(*mut u8, usize)> = dst_slices
                .iter_mut()
                .map(|s| (s.as_mut_ptr(), s.len()))
                .collect();

            if !fg_idx.is_empty() {
                let fg_spans: Vec<DirectIoSpan> = fg_idx.iter().map(|&i| spans[i].span).collect();
                let mut fg_dsts: Vec<&mut [u8]> = fg_idx
                    .iter()
                    .map(|&i| unsafe { std::slice::from_raw_parts_mut(slice_ptrs[i].0, slice_ptrs[i].1) })
                    .collect();
                let fg_res = self.read_spans_into_slices_with_priority(
                    &fg_spans,
                    &mut fg_dsts,
                    IoRingPriority::FgCritical,
                )?;
                for (&orig_i, n) in fg_idx.iter().zip(fg_res) {
                    results[orig_i] = n;
                }
            }

            if !bg_idx.is_empty() {
                let bg_spans: Vec<DirectIoSpan> = bg_idx.iter().map(|&i| spans[i].span).collect();
                let mut bg_dsts: Vec<&mut [u8]> = bg_idx
                    .iter()
                    .map(|&i| unsafe { std::slice::from_raw_parts_mut(slice_ptrs[i].0, slice_ptrs[i].1) })
                    .collect();
                let bg_res = self.read_spans_into_slices_with_priority(
                    &bg_spans,
                    &mut bg_dsts,
                    IoRingPriority::BgWarm,
                )?;
                for (&orig_i, n) in bg_idx.iter().zip(bg_res) {
                    results[orig_i] = n;
                }
            }

            Ok(results)
        }

        pub fn read_spans_into_slices_with_priority(
            &self,
            spans: &[DirectIoSpan],
            dst_slices: &mut [&mut [u8]],
            priority: IoRingPriority,
        ) -> Result<Vec<usize>, BwError> {
            if spans.len() != dst_slices.len() {
                return Err(BwError::InvalidShape(format!(
                    "IoRing slice batch mismatch: {} spans vs {} slices",
                    spans.len(),
                    dst_slices.len()
                )));
            }
            if spans.is_empty() {
                return Ok(Vec::new());
            }

            let st = &self.state;
            let handle_count = st.file_lens.len();
            for (idx, (span, dst)) in spans.iter().zip(dst_slices.iter()).enumerate() {
                if !span.sector_offset_4k.is_multiple_of(SECTOR_SIZE_4K)
                    || !span.aligned_len.is_multiple_of(SECTOR_SIZE_4K)
                {
                    return Err(BwError::DirectIo(format!(
                        "unaligned IoRing span offset={} len={}",
                        span.sector_offset_4k, span.aligned_len
                    )));
                }
                if span.sector_offset_4k.checked_add(span.aligned_len).is_none() {
                    return Err(BwError::DirectIo(format!(
                        "IoRing span overflow offset={} len={}",
                        span.sector_offset_4k, span.aligned_len
                    )));
                }
                if handle_count > 1 && (span.file_id as usize) >= handle_count {
                    return Err(BwError::DirectIo(format!(
                        "IoRing span file_id {} out of range ({handle_count} registered handles)",
                        span.file_id
                    )));
                }
                if dst.len() < span.aligned_len as usize {
                    return Err(BwError::InvalidShape(format!(
                        "IoRing dst_slices[{idx}] len {} < span aligned_len {}",
                        dst.len(),
                        span.aligned_len
                    )));
                }
            }

            struct FgWaiterGuard<'a>(&'a AtomicUsize);
            impl Drop for FgWaiterGuard<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::Release);
                }
            }
            let _fg_guard = if priority == IoRingPriority::FgCritical {
                st.fg_waiters.fetch_add(1, Ordering::AcqRel);
                Some(FgWaiterGuard(&st.fg_waiters))
            } else {
                None
            };

            let effective_qd = match priority {
                IoRingPriority::FgCritical => st.queue_depth.max(1),
                IoRingPriority::BgWarm => bg_warm_qd_cap(st.queue_depth),
            };

            // Partition spans into 4 KiB-aligned zero-bounce direct targets vs unaligned fallback.
            let mut aligned_indices = Vec::with_capacity(spans.len());
            let mut fallback_indices = Vec::new();
            let mut total_direct_bytes = 0u64;
            for (i, (span, dst)) in spans.iter().zip(dst_slices.iter()).enumerate() {
                if span.aligned_len == 0 {
                    continue;
                }
                let ptr_aligned = (dst.as_ptr() as usize).is_multiple_of(SECTOR_SIZE_4K as usize);
                if ptr_aligned {
                    aligned_indices.push(i);
                    total_direct_bytes += span.aligned_len;
                } else {
                    fallback_indices.push(i);
                }
            }

            let mut results = vec![0usize; spans.len()];

            // 1. Zero-bounce direct DMA path (RegisteredSlabRing registered buffers or direct
            //    4 KiB-aligned pinned slice DMA — zero `.copy_from_slice()`!).
            if !aligned_indices.is_empty() {
                let direct_cap = if st.slab_ring_registered.load(Ordering::Acquire) {
                    st.registered_slab_max_bytes
                        .load(Ordering::Acquire)
                        .max(st.registered_slot_bytes)
                } else {
                    MAX_IORING_SLOT_BYTES
                };
                let slot_cap =
                    (direct_cap as u64).clamp(SECTOR_SIZE_4K, MAX_IORING_SLOT_BYTES as u64);
                let min_stripe = align_up_4k(st.config.min_stripe_bytes.max(SECTOR_SIZE_4K))
                    .min(slot_cap);
                let effective_chunk = if aligned_indices.len() < effective_qd
                    && total_direct_bytes > min_stripe
                {
                    align_up_4k(total_direct_bytes.div_ceil(effective_qd as u64))
                        .clamp(min_stripe, slot_cap)
                } else {
                    slot_cap
                };

                if priority == IoRingPriority::BgWarm {
                    while st.fg_waiters.load(Ordering::Acquire) > 0 {
                        std::thread::yield_now();
                    }
                }

                // Build DirectReadOps under a brief inspection of `slab_ring` (or per BgWarm chunk).
                let direct_ops: Vec<DirectReadOp> = {
                    let inner = st.inner.lock().unwrap();
                    let mut ops = Vec::with_capacity(aligned_indices.len());
                    for &orig_idx in &aligned_indices {
                        let span = spans[orig_idx];
                        let handle_idx = if handle_count <= 1 {
                            0u32
                        } else {
                            span.file_id as u32
                        };
                        let base_ptr = dst_slices[orig_idx].as_mut_ptr();
                        let mut off = 0u64;
                        while off < span.aligned_len {
                            let chunk_len =
                                (span.aligned_len - off).min(effective_chunk) as usize;
                            let chunk_ptr = unsafe { base_ptr.add(off as usize) };
                            let buf_ref = if let Some((buf_idx, slab_off)) =
                                inner.slab_ring.lookup_slice(chunk_ptr, chunk_len)
                            {
                                IoRingBufferRef::from_registered(buf_idx, slab_off)
                            } else {
                                IoRingBufferRef::from_ptr(chunk_ptr as *mut c_void)
                            };
                            ops.push(DirectReadOp {
                                orig_idx,
                                handle_idx,
                                file_offset: span.sector_offset_4k + off,
                                length: chunk_len as u32,
                                buf_ref,
                            });
                            off += chunk_len as u64;
                        }
                    }
                    ops
                };

                if priority == IoRingPriority::BgWarm {
                    // Drain BgWarm in QD/4-capped windows, yielding cleanly before every window
                    // whenever FgCritical work is waiting.
                    for chunk in direct_ops.chunks(effective_qd) {
                        while st.fg_waiters.load(Ordering::Acquire) > 0 {
                            std::thread::yield_now();
                        }
                        let mut inner = st.inner.lock().unwrap();
                        inner.execute_direct_ops(
                            chunk,
                            effective_qd,
                            st.config.spin_poll_iters,
                            &st.counters,
                            &mut results,
                        )?;
                    }
                } else {
                    let mut inner = st.inner.lock().unwrap();
                    inner.execute_direct_ops(
                        &direct_ops,
                        effective_qd,
                        st.config.spin_poll_iters,
                        &st.counters,
                        &mut results,
                    )?;
                }
                st.zero_bounce_active.store(true, Ordering::Release);
            }

            // 2. Safe `VirtualRingArena` fallback for any unaligned caller slices.
            if !fallback_indices.is_empty() {
                let fb_spans: Vec<DirectIoSpan> =
                    fallback_indices.iter().map(|&i| spans[i]).collect();
                let plan = plan_coalesced_reads(
                    &fb_spans,
                    st.file_lens.len(),
                    st.registered_slot_bytes,
                    st.config.min_stripe_bytes,
                    st.config.coalesce_gap_bytes,
                    effective_qd.min(st.registered_slot_count),
                )?;

                let mut fb_bytes = 0u64;
                {
                    if priority == IoRingPriority::BgWarm {
                        while st.fg_waiters.load(Ordering::Acquire) > 0 {
                            std::thread::yield_now();
                        }
                    }
                    let mut inner = st.inner.lock().unwrap();
                    let deliveries = &plan.deliveries;
                    inner.execute_plan(
                        &plan,
                        effective_qd,
                        st.config.spin_poll_iters,
                        &st.counters,
                        |op, slot_data| {
                            for d in &deliveries[op.deliveries.clone()] {
                                let valid = slot_data.len().saturating_sub(d.src_offset).min(d.len);
                                if valid > 0 {
                                    let real_idx = fallback_indices[d.orig_idx];
                                    dst_slices[real_idx][d.dst_offset..d.dst_offset + valid]
                                        .copy_from_slice(
                                            &slot_data[d.src_offset..d.src_offset + valid],
                                        );
                                    results[real_idx] += valid;
                                    fb_bytes += valid as u64;
                                }
                            }
                        },
                    )?;
                }
                st.counters
                    .bounce_fallback_bytes_read
                    .fetch_add(fb_bytes, Ordering::Relaxed);
            }

            let total_logical_bytes: u64 = results.iter().map(|&n| n as u64).sum();
            st.counters
                .bytes_read
                .fetch_add(total_logical_bytes, Ordering::Relaxed);
            st.counters
                .ops_completed
                .fetch_add(spans.len() as u64, Ordering::Relaxed);
            match priority {
                IoRingPriority::FgCritical => {
                    st.counters
                        .fg_ops_completed
                        .fetch_add(spans.len() as u64, Ordering::Relaxed);
                }
                IoRingPriority::BgWarm => {
                    st.counters
                        .bg_ops_completed
                        .fetch_add(spans.len() as u64, Ordering::Relaxed);
                }
            }

            Ok(results)
        }

        /// Zero-copy streaming read directly from the pre-registered pinned `IoRing` buffer ring.
        ///
        /// Invokes `on_chunk(orig_span_idx, offset_in_span, bytes)` out-of-order as NVMe DMAs
        /// land in the pre-registered pinned ring slots, eliminating all intermediate copies and
        /// `AlignedIoBuffer` allocations to saturate PCIe Gen 4 / Gen 5 NVMe wire bandwidth.
        pub fn read_spans_zero_copy<F>(
            &self,
            spans: &[DirectIoSpan],
            mut on_chunk: F,
        ) -> Result<Vec<usize>, BwError>
        where
            F: FnMut(usize, usize, &[u8]),
        {
            if spans.is_empty() {
                return Ok(Vec::new());
            }

            let st = &self.state;
            let plan = plan_coalesced_reads(
                spans,
                st.file_lens.len(),
                st.registered_slot_bytes,
                st.config.min_stripe_bytes,
                st.config.coalesce_gap_bytes,
                st.queue_depth.min(st.registered_slot_count),
            )?;

            let mut results = vec![0usize; spans.len()];
            {
                let mut inner = st.inner.lock().unwrap();
                let deliveries = &plan.deliveries;
                inner.execute_plan(
                    &plan,
                    st.queue_depth,
                    st.config.spin_poll_iters,
                    &st.counters,
                    |op, slot_data| {
                        for d in &deliveries[op.deliveries.clone()] {
                            let valid = slot_data.len().saturating_sub(d.src_offset).min(d.len);
                            if valid > 0 {
                                on_chunk(
                                    d.orig_idx,
                                    d.dst_offset,
                                    &slot_data[d.src_offset..d.src_offset + valid],
                                );
                                results[d.orig_idx] += valid;
                            }
                        }
                    },
                )?;
            }

            let total_logical_bytes: u64 = results.iter().map(|&n| n as u64).sum();
            st.counters
                .bytes_read
                .fetch_add(total_logical_bytes, Ordering::Relaxed);
            st.counters
                .ops_completed
                .fetch_add(spans.len() as u64, Ordering::Relaxed);

            Ok(results)
        }
    }
}

#[cfg(not(windows))]
mod win_ioring {
    use super::*;

    #[derive(Debug, Clone, Copy, Default)]
    pub struct IoRingCapabilities {
        pub max_version: i32,
        pub max_submission_queue_size: u32,
        pub max_completion_queue_size: u32,
        pub feature_flags: u32,
    }

    pub fn is_available() -> bool {
        false
    }

    pub fn capabilities() -> Option<IoRingCapabilities> {
        None
    }

    pub struct IoRingDirectIoReader;

    impl IoRingDirectIoReader {
        pub fn open(_path: &Path, _queue_depth: usize) -> Result<Self, BwError> {
            Err(BwError::DirectIo(
                "Windows 11 IoRing unavailable on non-Windows platform".into(),
            ))
        }

        pub fn open_with_config(_path: &Path, _config: IoRingConfig) -> Result<Self, BwError> {
            Err(BwError::DirectIo(
                "Windows 11 IoRing unavailable on non-Windows platform".into(),
            ))
        }

        pub fn open_multi(_paths: &[&Path], _config: IoRingConfig) -> Result<Self, BwError> {
            Err(BwError::DirectIo(
                "Windows 11 IoRing unavailable on non-Windows platform".into(),
            ))
        }

        pub fn file_len(&self) -> u64 {
            0
        }

        pub fn file_len_for(&self, _file_id: usize) -> Option<u64> {
            None
        }

        pub fn registered_file_count(&self) -> usize {
            0
        }

        pub fn queue_depth(&self) -> usize {
            0
        }

        pub fn config(&self) -> IoRingConfig {
            IoRingConfig::default()
        }

        pub fn has_registered_files(&self) -> bool {
            false
        }

        pub fn has_registered_buffers(&self) -> bool {
            false
        }

        pub fn ioring_zero_bounce_active(&self) -> bool {
            false
        }

        pub fn has_registered_slab_ring(&self) -> bool {
            false
        }

        pub fn register_slab_ring(&self, _slabs: &[(*mut u8, usize)]) -> Result<bool, BwError> {
            Err(BwError::DirectIo("IoRing unavailable".into()))
        }

        pub fn unregister_slab_ring(&self) -> Result<(), BwError> {
            Err(BwError::DirectIo("IoRing unavailable".into()))
        }

        pub fn total_bytes_read(&self) -> u64 {
            0
        }

        pub fn total_ops_completed(&self) -> u64 {
            0
        }

        pub fn stats(&self) -> IoRingStats {
            IoRingStats::default()
        }

        pub fn read_span(
            &self,
            _span: DirectIoSpan,
            _buf: &mut AlignedIoBuffer,
        ) -> Result<usize, BwError> {
            Err(BwError::DirectIo("IoRing unavailable".into()))
        }

        pub fn read_spans_batch(
            &self,
            _spans: &[DirectIoSpan],
            _bufs: &mut [AlignedIoBuffer],
        ) -> Result<Vec<usize>, BwError> {
            Err(BwError::DirectIo("IoRing unavailable".into()))
        }

        pub fn read_spans_into_slices(
            &self,
            _spans: &[DirectIoSpan],
            _dst_slices: &mut [&mut [u8]],
        ) -> Result<Vec<usize>, BwError> {
            Err(BwError::DirectIo("IoRing unavailable".into()))
        }

        pub fn read_bg_warm_spans_into_slices(
            &self,
            _spans: &[DirectIoSpan],
            _dst_slices: &mut [&mut [u8]],
        ) -> Result<Vec<usize>, BwError> {
            Err(BwError::DirectIo("IoRing unavailable".into()))
        }

        pub fn read_prioritized_spans_into_slices(
            &self,
            _spans: &[PrioritizedIoSpan],
            _dst_slices: &mut [&mut [u8]],
        ) -> Result<Vec<usize>, BwError> {
            Err(BwError::DirectIo("IoRing unavailable".into()))
        }

        pub fn read_spans_into_slices_with_priority(
            &self,
            _spans: &[DirectIoSpan],
            _dst_slices: &mut [&mut [u8]],
            _priority: IoRingPriority,
        ) -> Result<Vec<usize>, BwError> {
            Err(BwError::DirectIo("IoRing unavailable".into()))
        }

        pub fn read_spans_zero_copy<F>(
            &self,
            _spans: &[DirectIoSpan],
            _on_chunk: F,
        ) -> Result<Vec<usize>, BwError>
        where
            F: FnMut(usize, usize, &[u8]),
        {
            Err(BwError::DirectIo("IoRing unavailable".into()))
        }
    }
}

pub use crate::multi_shard_expert::{
    IoRingBatchStats, IoRingMultiShardExpertReader, MultiShardExpertReaderConfig, ShardReadRequest,
    DEFAULT_EXPERT_SLAB_BYTES, DEFAULT_EXPERT_SLAB_COUNT, MAX_EXPERT_SLAB_COUNT,
};
pub use win_ioring::{capabilities, is_available, IoRingCapabilities, IoRingDirectIoReader};

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    use oflo_tensor::TensorFileSpan;
    #[cfg(windows)]
    use std::fs::File;
    #[cfg(windows)]
    use std::io::{Read, Seek, SeekFrom, Write};
    #[cfg(windows)]
    use std::time::Instant;

    #[test]
    fn test_nvme_ioring_coalesce_planner_adjacent_nearby_overlapping_and_striped() {
        // Adjacent + nearby (within 16 KiB gap) + overlapping + far-apart spans
        let spans = vec![
            // Unordered, overlapping, nearby spans around 64K..128K
            DirectIoSpan {
                file_id: 0,
                sector_offset_4k: 100 * 1024,
                aligned_len: 8 * 1024,
                lead_pad: 0,
                exact_len: 8 * 1024,
            },
            DirectIoSpan {
                file_id: 0,
                sector_offset_4k: 64 * 1024,
                aligned_len: 16 * 1024,
                lead_pad: 0,
                exact_len: 16 * 1024,
            },
            DirectIoSpan {
                file_id: 0,
                sector_offset_4k: 72 * 1024, // overlaps [64K..80K]
                aligned_len: 16 * 1024,
                lead_pad: 0,
                exact_len: 16 * 1024,
            },
            // Gap of 12 KiB between 88K and 100K <= 16 KiB coalesce_gap -> bridges into [64K..108K]!
            // Far span 1 MiB away -> separate extent
            DirectIoSpan {
                file_id: 0,
                sector_offset_4k: 1024 * 1024,
                aligned_len: 4 * 1024,
                lead_pad: 0,
                exact_len: 4 * 1024,
            },
        ];

        let plan = plan_coalesced_reads(&spans, 1, 512 * 1024, 256 * 1024, 16 * 1024, 32).unwrap();
        assert_eq!(plan.ops.len(), 2, "expected 3 nearby/overlapping spans merged into 1 op + 1 far op");
        assert_eq!(plan.ops[0].file_offset, 64 * 1024);
        assert_eq!(plan.ops[0].length, 44 * 1024);
        assert_eq!(plan.ops[1].file_offset, 1024 * 1024);
        assert_eq!(plan.ops[1].length, 4 * 1024);
        assert_eq!(plan.spans_absorbed, 2);

        // Large single 16 MiB expert slab should stripe across 32 x 512 KiB ops for QD=32 saturation!
        let big_slab = vec![DirectIoSpan {
            file_id: 0,
            sector_offset_4k: 0,
            aligned_len: 16 * 1024 * 1024,
            lead_pad: 0,
            exact_len: 16 * 1024 * 1024,
        }];
        let big_plan =
            plan_coalesced_reads(&big_slab, 1, 512 * 1024, 256 * 1024, 16 * 1024, 32).unwrap();
        assert_eq!(big_plan.ops.len(), 32);
        assert_eq!(big_plan.ops[0].length, 512 * 1024);
        assert_eq!(big_plan.ops[31].file_offset, 31 * 512 * 1024);
    }

    #[cfg(windows)]
    #[test]
    fn test_nvme_ioring_registered_handles_buffers_coalesce_and_parity() {
        if !is_available() {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        // Non-4K-multiple size (4 MiB + 1337 bytes) to also stress partial final sector & EOF!
        let total_len = 4 * 1024 * 1024 + 1337usize;
        let path = dir.path().join("ioring_parity.bin");

        let mut expected = vec![0u8; total_len];
        for (i, b) in expected.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(251) ^ (i >> 7).wrapping_mul(31) ^ (i >> 15)) & 0xFF) as u8;
        }
        {
            let mut f = File::create(&path).expect("create");
            f.write_all(&expected).expect("write");
            f.sync_all().expect("sync");
        }

        let cfg = IoRingConfig {
            queue_depth: 32,
            slot_bytes: 256 * 1024,
            ring_slots: 32,
            coalesce_gap_bytes: 16 * 1024,
            min_stripe_bytes: 64 * 1024,
            spin_poll_iters: 4096,
            enable_registered_files: true,
            enable_registered_buffers: true,
        };
        let reader = IoRingDirectIoReader::open_with_config(&path, cfg).expect("open IoRing");
        assert!(
            reader.has_registered_files(),
            "expected BuildIoRingRegisterFileHandles active on Win11"
        );
        assert!(
            reader.has_registered_buffers(),
            "expected BuildIoRingRegisterBuffers active on Win11"
        );
        assert_eq!(reader.file_len(), total_len as u64);

        // Mix of out-of-order, adjacent, nearby-gap (8 KiB gap), duplicate, overlapping,
        // large multi-slot striped slab (1 MiB), partial EOF sector, and past-EOF span!
        let spans = vec![
            TensorFileSpan::new(0, 512 * 1024 + 12 * 1024, 8 * 1024).to_direct_io_span(), // nearby
            TensorFileSpan::new(0, 512 * 1024, 4 * 1024).to_direct_io_span(),             // nearby base (8K gap)
            TensorFileSpan::new(0, 512 * 1024, 4 * 1024).to_direct_io_span(),             // exact duplicate
            TensorFileSpan::new(0, 512 * 1024 + 4 * 1024, 12 * 1024).to_direct_io_span(), // overlapping bridge
            TensorFileSpan::new(0, 1024 * 1024, 1024 * 1024).to_direct_io_span(),         // 1 MiB striped slab
            TensorFileSpan::new(0, 4 * 1024 * 1024, 1337).to_direct_io_span(),            // partial EOF sector
            TensorFileSpan::new(0, 4 * 1024 * 1024 + 8192, 4096).to_direct_io_span(),     // strictly past EOF
            TensorFileSpan::new(0, 0, 4096).to_direct_io_span(),                          // sector 0
        ];
        let mut bufs: Vec<_> = spans
            .iter()
            .map(|s| AlignedIoBuffer::alloc_4k(s.aligned_len as usize).unwrap())
            .collect();

        let lens = reader
            .read_spans_batch(&spans, &mut bufs)
            .expect("IoRing batch read");

        // Compare EVERY single span byte-for-byte against std::fs::File!
        let mut ref_file = File::open(&path).expect("open ref");
        for (i, (&sp, (&n, buf))) in spans.iter().zip(lens.iter().zip(bufs.iter())).enumerate() {
            let off = sp.sector_offset_4k as usize;
            let expected_n = total_len.saturating_sub(off).min(sp.aligned_len as usize);
            assert_eq!(n, expected_n, "byte count mismatch on span {i}");

            if expected_n > 0 {
                let mut ref_bytes = vec![0u8; expected_n];
                ref_file.seek(SeekFrom::Start(sp.sector_offset_4k)).unwrap();
                ref_file.read_exact(&mut ref_bytes).unwrap();
                assert_eq!(
                    &buf.as_slice()[..expected_n],
                    ref_bytes.as_slice(),
                    "IoRing vs std::fs::File byte mismatch on span {i}"
                );
            }
        }

        // Also test zero-copy streaming callback parity!
        let mut zc_reassembled: Vec<Vec<u8>> = spans
            .iter()
            .map(|s| vec![0u8; s.aligned_len as usize])
            .collect();
        let zc_lens = reader
            .read_spans_zero_copy(&spans, |span_idx, dst_off, chunk| {
                zc_reassembled[span_idx][dst_off..dst_off + chunk.len()].copy_from_slice(chunk);
            })
            .expect("IoRing zero-copy read");
        assert_eq!(zc_lens, lens);
        for (i, &n) in zc_lens.iter().enumerate() {
            assert_eq!(&zc_reassembled[i][..n], &bufs[i].as_slice()[..n]);
        }

        let st = reader.stats();
        assert!(st.registered_files_active);
        assert!(st.registered_buffers_active);
        assert!(st.coalesced_spans_merged >= 3);
        assert!(st.zero_syscall_cqe_pops > 0);
        assert_eq!(st.logical_ops_completed, (spans.len() * 2) as u64);
    }

    #[cfg(windows)]
    #[test]
    fn test_nvme_ioring_multi_shard_registered_handles() {
        if !is_available() {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let p0 = dir.path().join("shard0.bin");
        let p1 = dir.path().join("shard1.bin");
        let data0: Vec<u8> = (0..64 * 1024usize).map(|i| (i & 0xFF) as u8).collect();
        let data1: Vec<u8> = (0..64 * 1024usize)
            .map(|i| ((i ^ 0xA5).wrapping_mul(3) & 0xFF) as u8)
            .collect();
        {
            let mut f0 = File::create(&p0).unwrap();
            f0.write_all(&data0).unwrap();
            f0.sync_all().unwrap();
            let mut f1 = File::create(&p1).unwrap();
            f1.write_all(&data1).unwrap();
            f1.sync_all().unwrap();
        }

        let reader = IoRingDirectIoReader::open_multi(
            &[p0.as_path(), p1.as_path()],
            IoRingConfig {
                queue_depth: 16,
                slot_bytes: 64 * 1024,
                ring_slots: 16,
                ..IoRingConfig::default()
            },
        )
        .expect("open_multi");
        assert!(reader.has_registered_files());
        assert!(reader.has_registered_buffers());
        assert_eq!(reader.registered_file_count(), 2);

        let spans = vec![
            TensorFileSpan::new(0, 8192, 16384).to_direct_io_span(),
            TensorFileSpan::new(1, 16384, 32768).to_direct_io_span(),
            TensorFileSpan::new(0, 24576, 8192).to_direct_io_span(),
        ];
        let mut s0 = vec![0u8; 16384];
        let mut s1 = vec![0u8; 32768];
        let mut s2 = vec![0u8; 8192];
        let mut slices: [&mut [u8]; 3] = [&mut s0, &mut s1, &mut s2];
        let lens = reader
            .read_spans_into_slices(&spans, &mut slices)
            .expect("read_spans_into_slices");
        assert_eq!(lens, vec![16384, 32768, 8192]);
        assert_eq!(&s0[..], &data0[8192..24576]);
        assert_eq!(&s1[..], &data1[16384..49152]);
        assert_eq!(&s2[..], &data0[24576..32768]);
    }

    #[cfg(windows)]
    #[test]
    fn test_nvme_ioring_zero_handle_and_memory_leaks() {
        if !is_available() {
            return;
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn GetProcessHandleCount(hProcess: isize, pdwHandleCount: *mut u32) -> i32;
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("leak_check.bin");
        let payload = vec![0x5Au8; 256 * 1024];
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }

        // Warm up once so lazy runtime/OS handles stabilize.
        {
            let r = IoRingDirectIoReader::open(&path, 16).unwrap();
            let mut b = AlignedIoBuffer::alloc_4k(65536).unwrap();
            let _ = r.read_span(TensorFileSpan::new(0, 0, 65536).to_direct_io_span(), &mut b).unwrap();
        }

        let proc = unsafe { GetCurrentProcess() };
        let mut before_handles = 0u32;
        assert_ne!(unsafe { GetProcessHandleCount(proc, &mut before_handles) }, 0);

        let mut buf = AlignedIoBuffer::alloc_4k(65536).unwrap();
        let sp = TensorFileSpan::new(0, 0, 65536).to_direct_io_span();
        const CYCLES: u32 = 256;
        for cycle in 0..CYCLES {
            let reader = IoRingDirectIoReader::open(&path, 32).expect("open");
            if (cycle & 15) == 0 {
                let raw = [(buf.as_mut_slice().as_mut_ptr(), buf.len())];
                let _ = reader.register_slab_ring(&raw).expect("register_slab_ring");
                let mut dsts: [&mut [u8]; 1] = [buf.as_mut_slice()];
                let lens = reader
                    .read_spans_into_slices(&[sp], &mut dsts)
                    .expect("zero-bounce read");
                assert_eq!(lens[0], 65536);
                reader.unregister_slab_ring().expect("unregister_slab_ring");
            } else {
                let n = reader.read_span(sp, &mut buf).expect("read");
                assert_eq!(n, 65536);
            }
            assert_eq!(buf.as_slice()[0], 0x5A);
            assert_eq!(buf.as_slice()[65535], 0x5A);
        }

        let mut after_handles = 0u32;
        assert_ne!(unsafe { GetProcessHandleCount(proc, &mut after_handles) }, 0);
        // `GetProcessHandleCount` is process-global, so concurrent sibling tests in `oflo-bw`
        // (e.g., `OverlappedDirectIoReader` with 32 Win32 event handles + file handles) can
        // transiently add ~33-66 handles mid-run. Over 256 open/close cycles, any real leak
        // (>= 1 handle/cycle) permanently leaks >= 256 handles. Re-sample once after a brief
        // yield if transient sibling jitter appears, then enforce strict `< CYCLES / 2`.
        let mut leaked = after_handles.saturating_sub(before_handles);
        if leaked >= 48 {
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert_ne!(unsafe { GetProcessHandleCount(proc, &mut after_handles) }, 0);
            leaked = after_handles.saturating_sub(before_handles);
        }
        assert!(
            leaked < CYCLES / 2,
            "handle leak detected across {CYCLES} IoRing open/close cycles: before={before_handles}, after={after_handles}, delta={leaked}"
        );
    }

    #[cfg(windows)]
    #[test]
    fn test_nvme_ioring_validation_and_edge_cases() {
        if !is_available() {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("edge_cases.bin");
        let payload: Vec<u8> = (0..65_536usize).map(|i| ((i * 73) & 0xFF) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }

        let reader = IoRingDirectIoReader::open(&path, 32).expect("open");

        // Empty batch is a clean no-op
        let empty = reader.read_spans_batch(&[], &mut []).expect("empty batch");
        assert!(empty.is_empty());

        // Zero-length span succeeds cleanly with 0 bytes read
        let zero_span = DirectIoSpan {
            file_id: 0,
            sector_offset_4k: 0,
            aligned_len: 0,
            lead_pad: 0,
            exact_len: 0,
        };
        let mut buf = AlignedIoBuffer::alloc_4k(4096).unwrap();
        let n = reader.read_span(zero_span, &mut buf).expect("zero len span");
        assert_eq!(n, 0);

        // Unaligned offset rejected
        let bad_off = DirectIoSpan {
            file_id: 0,
            sector_offset_4k: 512,
            aligned_len: 4096,
            lead_pad: 0,
            exact_len: 4096,
        };
        assert!(reader.read_span(bad_off, &mut buf).is_err());

        // Unaligned length rejected
        let bad_len = DirectIoSpan {
            file_id: 0,
            sector_offset_4k: 0,
            aligned_len: 1000,
            lead_pad: 0,
            exact_len: 1000,
        };
        assert!(reader.read_span(bad_len, &mut buf).is_err());

        // Buffer smaller than aligned_len rejected
        let big_span = TensorFileSpan::new(0, 0, 8192).to_direct_io_span();
        assert!(reader.read_span(big_span, &mut buf).is_err());

        // Mismatched spans/bufs count rejected
        assert!(reader.read_spans_batch(&[big_span], &mut []).is_err());

        // Ring remains completely healthy after validation rejections
        let good_span = TensorFileSpan::new(0, 4096, 4096).to_direct_io_span();
        let got = reader.read_span(good_span, &mut buf).expect("healthy after err");
        assert_eq!(got, 4096);
        assert_eq!(&buf.as_slice()[..4096], &payload[4096..8192]);
    }

    #[cfg(windows)]
    #[test]
    fn test_nvme_ioring_high_qd_expert_slab_saturation_benchmark() {
        if !is_available() {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("nvme_slab_bench.bin");

        // 256 MiB file of 128 x 2 MiB single-extent [gate, up, down] expert slabs on local NVMe.
        let slab_bytes = 2 * 1024 * 1024u64;
        let num_slabs = 128u64;
        let total_bytes = slab_bytes * num_slabs;

        let mut seed_chunk = vec![0u8; slab_bytes as usize];
        for (i, b) in seed_chunk.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 9)) & 0xFF) as u8;
        }
        {
            let mut f = File::create(&path).expect("create bench file");
            // Pre-allocate full extent so NTFS maps contiguous clusters cleanly.
            f.set_len(total_bytes).expect("preallocate bench file");
            for s in 0..num_slabs {
                seed_chunk[0] = (s & 0xFF) as u8;
                seed_chunk[slab_bytes as usize - 1] = ((s ^ 0x5A) & 0xFF) as u8;
                f.write_all(&seed_chunk).expect("write slab");
            }
            f.sync_all().expect("sync bench file");
        }
        std::thread::sleep(std::time::Duration::from_millis(120));

        let slabs: Vec<DirectIoSpan> = (0..num_slabs)
            .map(|s| TensorFileSpan::new(0, s * slab_bytes, slab_bytes).to_direct_io_span())
            .collect();

        // Benchmark QD=32 & QD=64 with 1 MiB pre-registered pinned buffer ring (zero-copy).
        for &qd in &[32usize, 64usize] {
            let reader = IoRingDirectIoReader::open(&path, qd).expect("open default IoRing");
            assert!(reader.has_registered_files());
            assert!(reader.has_registered_buffers());

            // Warmup pass
            let _ = reader
                .read_spans_zero_copy(&slabs, |_, _, _| {})
                .expect("warmup");

            let mut best_gbps = 0.0f64;
            let mut best_ms = 0.0f64;
            let mut last_submits = 0u64;
            let mut last_pops = 0u64;
            for pass in 0..3 {
                let st_before = reader.stats();
                let mut checksum_first = vec![0u8; num_slabs as usize];
                let mut checksum_last = vec![0u8; num_slabs as usize];
                let t0 = Instant::now();
                let lens = reader
                    .read_spans_zero_copy(&slabs, |idx, off, data| {
                        if off == 0 && !data.is_empty() {
                            checksum_first[idx] = data[0];
                        }
                        if off + data.len() == slab_bytes as usize {
                            checksum_last[idx] = data[data.len() - 1];
                        }
                    })
                    .expect("zero-copy bench");
                let dt = t0.elapsed().as_secs_f64();
                let total_read: u64 = lens.iter().map(|&n| n as u64).sum();
                assert_eq!(total_read, total_bytes);
                if pass == 0 {
                    for s in 0..num_slabs as usize {
                        assert_eq!(checksum_first[s], (s & 0xFF) as u8);
                        assert_eq!(checksum_last[s], ((s ^ 0x5A) & 0xFF) as u8);
                    }
                }
                let gbps = (total_read as f64) / dt / 1e9;
                if gbps > best_gbps {
                    best_gbps = gbps;
                    best_ms = dt * 1e3;
                    let st = reader.stats();
                    last_submits = st.submit_syscalls - st_before.submit_syscalls;
                    last_pops = st.zero_syscall_cqe_pops - st_before.zero_syscall_cqe_pops;
                }
            }
            let st = reader.stats();
            assert!(last_pops >= 128);
            assert!(last_submits > 0);
            if std::env::var_os("CI").is_none() {
                assert!(
                    last_submits < last_pops,
                    "expected batched IoRing submits < pops (submits={last_submits}, pops={last_pops})"
                );
            }
            println!(
                "[nvme_ioring] zero-copy seq QD={qd}: 256 MiB in {best_ms:.2} ms = {best_gbps:.2} GB/s (submits={last_submits}, zero_sys_pops={last_pops}, reg_buf={}x{}K)",
                st.registered_slot_count,
                st.registered_slot_bytes / 1024
            );
        }

        // Scattered non-contiguous random-order 2 MiB [gate, up, down] expert slabs (64 x 2 MiB = 128 MiB)
        let mut perm_slabs = slabs.clone();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for i in (1..perm_slabs.len()).rev() {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (rng as usize) % (i + 1);
            perm_slabs.swap(i, j);
        }
        let scattered_slabs: Vec<DirectIoSpan> = perm_slabs
            .iter()
            .copied()
            .filter(|s| ((s.sector_offset_4k / slab_bytes) & 1) == 0)
            .collect();
        let rand_reader = IoRingDirectIoReader::open(&path, 64).expect("open rand bench");
        let _ = rand_reader
            .read_spans_zero_copy(&scattered_slabs, |_, _, _| {})
            .unwrap();
        let mut best_rand_gbps = 0.0f64;
        let mut best_rand_ms = 0.0f64;
        let mut rand_submits = 0u64;
        let mut rand_pops = 0u64;
        for _ in 0..3 {
            let st0 = rand_reader.stats();
            let t0 = Instant::now();
            let rlens = rand_reader
                .read_spans_zero_copy(&scattered_slabs, |_, _, _| {})
                .expect("rand bench");
            let dt = t0.elapsed().as_secs_f64();
            let rbytes: u64 = rlens.iter().map(|&n| n as u64).sum();
            assert_eq!(rbytes, (scattered_slabs.len() as u64) * slab_bytes);
            let gbps = (rbytes as f64) / dt / 1e9;
            if gbps > best_rand_gbps {
                best_rand_gbps = gbps;
                best_rand_ms = dt * 1e3;
                let st1 = rand_reader.stats();
                rand_submits = st1.submit_syscalls - st0.submit_syscalls;
                rand_pops = st1.zero_syscall_cqe_pops - st0.zero_syscall_cqe_pops;
            }
        }
        println!(
            "[nvme_ioring] zero-copy scattered-2MiB-slabs QD=64: 128 MiB in {best_rand_ms:.2} ms = {best_rand_gbps:.2} GB/s (submits={rand_submits}, zero_sys_pops={rand_pops})"
        );

        // Benchmark `read_spans_batch` with reused AlignedIoBuffers (32 x 2 MiB = 64 MiB) + byte-exact parity!
        let batch_slabs = &slabs[..32];
        let mut bufs: Vec<_> = batch_slabs
            .iter()
            .map(|s| AlignedIoBuffer::alloc_4k(s.aligned_len as usize).unwrap())
            .collect();
        for b in &mut bufs {
            b.as_mut_slice().fill(0);
        }
        let mut best_batch_gbps = 0.0f64;
        let mut best_batch_ms = 0.0f64;
        for _ in 0..3 {
            let t0 = Instant::now();
            let lens = rand_reader
                .read_spans_batch(batch_slabs, &mut bufs)
                .expect("batch bench");
            let dt = t0.elapsed().as_secs_f64();
            let total_read: u64 = lens.iter().map(|&n| n as u64).sum();
            assert_eq!(total_read, 32 * slab_bytes);
            let gbps = (total_read as f64) / dt / 1e9;
            if gbps > best_batch_gbps {
                best_batch_gbps = gbps;
                best_batch_ms = dt * 1e3;
            }
        }
        let mut f = File::open(&path).unwrap();
        for &check_i in &[0usize, 15, 31] {
            let mut ref_buf = vec![0u8; slab_bytes as usize];
            f.seek(SeekFrom::Start(batch_slabs[check_i].sector_offset_4k))
                .unwrap();
            f.read_exact(&mut ref_buf).unwrap();
            assert_eq!(bufs[check_i].as_slice(), ref_buf.as_slice());
        }
        println!(
            "[nvme_ioring] read_spans_batch QD=64 reused bufs: 64 MiB in {best_batch_ms:.2} ms = {best_batch_gbps:.2} GB/s"
        );
    }

    #[cfg(windows)]
    #[test]
    fn test_nvme_ioring_registered_slab_ring_zero_bounce_and_fg_priority() {
        if !is_available() {
            return;
        }
        assert_eq!(bg_warm_qd_cap(64), 16);
        assert_eq!(bg_warm_qd_cap(32), 8);
        assert_eq!(bg_warm_qd_cap(2), 1);

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("zero_bounce_slab.bin");
        let total = 256 * 1024usize;
        let payload: Vec<u8> = (0..total).map(|i| ((i.wrapping_mul(97) ^ (i >> 6)) & 0xFF) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }

        let reader = IoRingDirectIoReader::open(&path, 32).expect("open IoRing");
        // Allocate 2 x 64 KiB 4 KiB-aligned slabs (`<= 16 MiB`) and register via RegisteredSlabRing.
        let mut slab_a = AlignedIoBuffer::alloc_4k(64 * 1024).unwrap();
        let mut slab_b = AlignedIoBuffer::alloc_4k(64 * 1024).unwrap();
        let raw_slabs = [
            (slab_a.as_mut_slice().as_mut_ptr(), slab_a.len()),
            (slab_b.as_mut_slice().as_mut_ptr(), slab_b.len()),
        ];
        let registered = reader.register_slab_ring(&raw_slabs).expect("register_slab_ring");
        assert!(registered, "expected BuildIoRingRegisterBuffers on 64 KiB slabs to succeed");
        assert!(reader.has_registered_slab_ring());
        assert!(reader.ioring_zero_bounce_active());

        // Mix BgWarm and FgCritical spans in one prioritized call -> zero-bounce direct DMA!
        let p_spans = [
            PrioritizedIoSpan::bg_warm(TensorFileSpan::new(0, 64 * 1024, 64 * 1024).to_direct_io_span()),
            PrioritizedIoSpan::fg_critical(TensorFileSpan::new(0, 128 * 1024, 64 * 1024).to_direct_io_span()),
        ];
        let mut dsts: [&mut [u8]; 2] = [slab_a.as_mut_slice(), slab_b.as_mut_slice()];
        let lens = reader
            .read_prioritized_spans_into_slices(&p_spans, &mut dsts)
            .expect("prioritized zero-bounce read");
        assert_eq!(lens, vec![64 * 1024, 64 * 1024]);
        assert_eq!(slab_a.as_slice(), &payload[64 * 1024..128 * 1024]);
        assert_eq!(slab_b.as_slice(), &payload[128 * 1024..192 * 1024]);

        let st = reader.stats();
        assert!(st.zero_bounce_active);
        assert_eq!(st.zero_bounce_bytes_read, 128 * 1024);
        assert_eq!(st.bounce_fallback_bytes_read, 0);
        assert_eq!(st.fg_ops_completed, 1);
        assert_eq!(st.bg_ops_completed, 1);

        // Unregister cleanly before slabs drop and verify fallback arena remains healthy.
        reader.unregister_slab_ring().expect("unregister_slab_ring");
        assert!(!reader.has_registered_slab_ring());
        assert!(!reader.ioring_zero_bounce_active());
    }
}
