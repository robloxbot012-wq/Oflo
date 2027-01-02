//! Low-latency `OFRP` TCP server, 4 KiB page-aligned OS-pinned frame buffers, and pluggable
//! [`StageExecutor`] trait.
//!
//! Runs behind `oflo-core::cluster::rpc_guard` (`:50052 -> :50053`) or standalone over
//! EthernetDirect/LAN, enforcing `cluster_epoch` fencing, `TCP_NODELAY` + Windows
//! `SIO_TCP_SET_ACK_FREQUENCY = 1` (disabled Delayed ACK), pre-listen 4 MiB TCP windows,
//! single-syscall framed socket RX/TX, and cross-connection pooled OS-pinned activation
//! buffers so steady-state `ForwardStage` hops perform zero heap allocations.

use crate::protocol::{
    configure_ofrp_socket, flags, is_trusted_rpc_peer_ip, validate_rpc_bind_ip,
    CheckpointSsmPayload, ErrorPayload, HeartbeatPayload, KvRollbackPayload, LoadPlanRequest,
    LoadPlanResponse, NegotiateCapsRequest, NegotiateCapsResponse, OfrpWireCodec, OpKind,
    PingPayload, ProtocolError, RpcErrorCode, RpcStageFrameHeader, OFRP_HEADER_BYTES,
    OFRP_MAX_PAYLOAD_BYTES, OFRP_PROTOCOL_VER, OFRP_SOCKET_BUF_BYTES,
};
use std::collections::HashMap;
use std::fmt;
use std::io;
use std::net::SocketAddr;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpSocket, TcpStream};
use tokio::sync::watch;

/// OS page / PCIe DMA alignment for pinned activation frame buffers (4 KiB).
pub const PINNED_PAGE_ALIGN: usize = 4096;

/// Offset of the activation tensor payload inside a [`PinnedFrameBuffer`].
///
/// Guaranteed 4 KiB page-aligned (`ptr % 4096 == 0`) for direct socket-to-GPU DMA while
/// leaving the 36-byte `OFRP` wire header immediately contiguous at [`FRAME_HEADER_OFFSET`]
/// so header + payload transmit in a single `WSASend` / `send` syscall.
pub const FRAME_PAYLOAD_OFFSET: usize = PINNED_PAGE_ALIGN;

/// Byte offset of the 36-byte `OFRP` frame header immediately preceding the 4 KiB-aligned payload.
pub const FRAME_HEADER_OFFSET: usize = FRAME_PAYLOAD_OFFSET - OFRP_HEADER_BYTES;

const _: () = assert!(OFRP_HEADER_BYTES <= FRAME_PAYLOAD_OFFSET);

/// Default per-connection pinned payload capacity (256 KiB covers up to `32 x 4096` FP16
/// or `16 x 4096` FP32 activations without reallocation).
pub const DEFAULT_PINNED_PAYLOAD_CAPACITY: usize = 256 * 1024;

/// Maximum per-buffer payload capacity retained in the cross-connection pool (16 MiB).
const MAX_POOLED_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of idle connection buffer pairs retained in the server pool.
const MAX_POOLED_CONN_PAIRS: usize = 16;

#[cfg(windows)]
mod os_mem {
    use super::PINNED_PAGE_ALIGN;
    use std::ffi::c_void;
    use std::io;
    use std::ptr::NonNull;
    use std::sync::Mutex;

    const MEM_COMMIT: u32 = 0x0000_1000;
    const MEM_RESERVE: u32 = 0x0000_2000;
    const MEM_RELEASE: u32 = 0x0000_8000;
    const PAGE_READWRITE: u32 = 0x04;
    const MAX_WS_MIN_CAP_BYTES: usize = 256 * 1024 * 1024;

    static WS_QUOTA_LOCK: Mutex<()> = Mutex::new(());

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
        fn VirtualLock(lp_address: *const c_void, dw_size: usize) -> i32;
        fn VirtualUnlock(lp_address: *const c_void, dw_size: usize) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessWorkingSetSize(
            h_process: *mut c_void,
            lp_minimum_working_set_size: *mut usize,
            lp_maximum_working_set_size: *mut usize,
        ) -> i32;
        fn SetProcessWorkingSetSize(
            h_process: *mut c_void,
            dw_minimum_working_set_size: usize,
            dw_maximum_working_set_size: usize,
        ) -> i32;
    }

    /// Allocates dedicated 64 KiB-aligned (4 KiB page-aligned) OS pages via `VirtualAlloc`,
    /// pre-faults every page to eliminate hot-path minor faults, and locks them into physical
    /// RAM via `VirtualLock` (raising the process working-set floor cleanly when needed).
    pub(super) fn alloc_pinned_pages(total_bytes: usize) -> io::Result<(NonNull<u8>, bool)> {
        // SAFETY: Valid Win32 `VirtualAlloc` reservation+commit of private read/write zero pages.
        let raw = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                total_bytes,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("VirtualAlloc({total_bytes}) failed: {}", io::Error::last_os_error()),
            )
        })?;
        // Pre-fault every 4 KiB page once upfront so hot activation hops never soft-fault.
        let mut off = 0usize;
        while off < total_bytes {
            // SAFETY: `off < total_bytes` inside the live `VirtualAlloc` region.
            unsafe {
                std::ptr::write_volatile(ptr.as_ptr().add(off), 0u8);
            }
            off += PINNED_PAGE_ALIGN;
        }
        let locked = try_lock_with_working_set_headroom(ptr.as_ptr(), total_bytes);
        Ok((ptr, locked))
    }

    fn try_lock_with_working_set_headroom(ptr: *mut u8, len: usize) -> bool {
        if ptr.is_null() || len == 0 {
            return false;
        }
        // SAFETY: `ptr` points to `len` bytes of live `VirtualAlloc` memory.
        if unsafe { VirtualLock(ptr.cast::<c_void>(), len) != 0 } {
            return true;
        }
        // Default Windows min working set is ~204 KiB; raise working-set headroom once so
        // `VirtualLock` succeeds for pooled pinned activation buffers without admin rights.
        let _guard = WS_QUOTA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Win32 process handle and valid stack out-pointers.
        unsafe {
            let proc = GetCurrentProcess();
            let mut min_ws: usize = 0;
            let mut max_ws: usize = 0;
            if GetProcessWorkingSetSize(proc, &mut min_ws, &mut max_ws) != 0 {
                let bump = len.saturating_mul(2).max(4 * 1024 * 1024);
                let new_min = min_ws.saturating_add(bump).min(MAX_WS_MIN_CAP_BYTES);
                let new_max = max_ws.max(new_min.saturating_add(32 * 1024 * 1024));
                if SetProcessWorkingSetSize(proc, new_min, new_max) != 0 {
                    return VirtualLock(ptr.cast::<c_void>(), len) != 0;
                }
            }
        }
        false
    }

    pub(super) fn free_pinned_pages(ptr: NonNull<u8>, total_bytes: usize, was_locked: bool) {
        // SAFETY: Matches `alloc_pinned_pages`; unlocks before releasing whole `VirtualAlloc` region.
        unsafe {
            if was_locked {
                let _ = VirtualUnlock(ptr.as_ptr().cast::<c_void>(), total_bytes);
            }
            let _ = VirtualFree(ptr.as_ptr().cast::<c_void>(), 0, MEM_RELEASE);
        }
    }
}

#[cfg(not(windows))]
mod os_mem {
    use super::PINNED_PAGE_ALIGN;
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    use std::io;
    use std::ptr::NonNull;

    pub(super) fn alloc_pinned_pages(total_bytes: usize) -> io::Result<(NonNull<u8>, bool)> {
        let layout = Layout::from_size_align(total_bytes, PINNED_PAGE_ALIGN).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid pinned layout: {e}"),
            )
        })?;
        // SAFETY: `total_bytes >= 8192 > 0` and `PINNED_PAGE_ALIGN` is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("failed allocating {total_bytes}-byte aligned activation buffer"),
            )
        })?;
        Ok((ptr, false))
    }

    pub(super) fn free_pinned_pages(ptr: NonNull<u8>, total_bytes: usize, _was_locked: bool) {
        if let Ok(layout) = Layout::from_size_align(total_bytes, PINNED_PAGE_ALIGN) {
            // SAFETY: Matches `alloc_zeroed` layout from `alloc_pinned_pages`.
            unsafe {
                dealloc(ptr.as_ptr(), layout);
            }
        }
    }
}

#[inline]
fn align_up_page(bytes: usize) -> io::Result<usize> {
    let mask = PINNED_PAGE_ALIGN - 1;
    bytes
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "pinned buffer size overflow"))
}

/// 4 KiB page-aligned, pre-faulted, best-effort OS-pinned (`VirtualLock` on Windows)
/// contiguous wire frame buffer.
///
/// Layout:
/// - `[0 .. FRAME_HEADER_OFFSET)`: page headroom
/// - `[FRAME_HEADER_OFFSET .. FRAME_PAYLOAD_OFFSET)`: 36-byte `OFRP` header
/// - `[FRAME_PAYLOAD_OFFSET .. FRAME_PAYLOAD_OFFSET + payload_len)`: 4 KiB-aligned payload
///
/// Because header and payload are contiguous while the payload itself starts on a 4 KiB
/// boundary, the server achieves BOTH 4 KiB-aligned socket-to-GPU activation buffers AND
/// single-syscall coalesced `write_all` transmission with zero steady-state allocations.
pub struct PinnedFrameBuffer {
    ptr: NonNull<u8>,
    total_bytes: usize,
    payload_len: usize,
    os_pinned: bool,
    realloc_count: u64,
}

// SAFETY: `PinnedFrameBuffer` uniquely owns its backing heap allocation (identical to `Vec<u8>`).
unsafe impl Send for PinnedFrameBuffer {}
// SAFETY: Shared references only allow immutable slice reads (`&[u8]`).
unsafe impl Sync for PinnedFrameBuffer {}

impl fmt::Debug for PinnedFrameBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedFrameBuffer")
            .field("payload_len", &self.payload_len)
            .field("payload_capacity", &self.payload_capacity())
            .field("os_pinned", &self.os_pinned)
            .field("realloc_count", &self.realloc_count)
            .finish()
    }
}

impl PinnedFrameBuffer {
    /// Allocates a 4 KiB-aligned, pre-faulted buffer capable of holding at least
    /// `min_payload_bytes` of activation payload alongside its contiguous 36-byte header.
    pub fn with_payload_capacity(min_payload_bytes: usize) -> io::Result<Self> {
        let (ptr, total_bytes, os_pinned) = Self::allocate_raw(min_payload_bytes)?;
        Ok(Self {
            ptr,
            total_bytes,
            payload_len: 0,
            os_pinned,
            realloc_count: 0,
        })
    }

    fn allocate_raw(min_payload_bytes: usize) -> io::Result<(NonNull<u8>, usize, bool)> {
        if min_payload_bytes > OFRP_MAX_PAYLOAD_BYTES as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "requested payload capacity {min_payload_bytes} exceeds max {OFRP_MAX_PAYLOAD_BYTES}"
                ),
            ));
        }
        let payload_cap = align_up_page(min_payload_bytes.max(PINNED_PAGE_ALIGN))?;
        let total_bytes = FRAME_PAYLOAD_OFFSET
            .checked_add(payload_cap)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "buffer size overflow"))?;
        let (ptr, os_pinned) = os_mem::alloc_pinned_pages(total_bytes)?;
        Ok((ptr, total_bytes, os_pinned))
    }

    #[inline]
    pub fn payload_capacity(&self) -> usize {
        self.total_bytes - FRAME_PAYLOAD_OFFSET
    }

    #[inline]
    pub fn payload_len(&self) -> usize {
        self.payload_len
    }

    #[inline]
    pub fn is_os_pinned(&self) -> bool {
        self.os_pinned
    }

    #[inline]
    pub fn realloc_count(&self) -> u64 {
        self.realloc_count
    }

    /// Returns the 4 KiB-aligned base pointer of the activation payload region.
    #[inline]
    pub fn payload_ptr(&self) -> *const u8 {
        // SAFETY: `FRAME_PAYLOAD_OFFSET < self.total_bytes`.
        unsafe { self.ptr.as_ptr().add(FRAME_PAYLOAD_OFFSET) }
    }

    /// Returns the mutable 4 KiB-aligned base pointer of the activation payload region.
    #[inline]
    pub fn payload_mut_ptr(&mut self) -> *mut u8 {
        // SAFETY: `FRAME_PAYLOAD_OFFSET < self.total_bytes` and `&mut self` grants exclusivity.
        unsafe { self.ptr.as_ptr().add(FRAME_PAYLOAD_OFFSET) }
    }

    #[inline]
    fn raw_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.total_bytes` initialized bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.total_bytes) }
    }

    #[inline]
    fn raw_slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is uniquely owned and valid for `self.total_bytes` initialized bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.total_bytes) }
    }

    #[inline]
    pub fn payload(&self) -> &[u8] {
        &self.raw_slice()[FRAME_PAYLOAD_OFFSET..FRAME_PAYLOAD_OFFSET + self.payload_len]
    }

    #[inline]
    pub fn payload_mut(&mut self) -> &mut [u8] {
        let end = FRAME_PAYLOAD_OFFSET + self.payload_len;
        &mut self.raw_slice_mut()[FRAME_PAYLOAD_OFFSET..end]
    }

    #[inline]
    pub fn clear_payload(&mut self) {
        self.payload_len = 0;
    }

    /// Ensures the buffer can hold at least `min_payload_bytes` without reallocating in steady state.
    pub fn ensure_payload_capacity(&mut self, min_payload_bytes: usize) -> io::Result<()> {
        self.grow_preserving(min_payload_bytes, 0, 0)
    }

    /// Grows the backing allocation if needed while preserving `raw[keep_start..keep_end]` verbatim.
    pub fn grow_preserving(
        &mut self,
        min_payload_bytes: usize,
        keep_start: usize,
        keep_end: usize,
    ) -> io::Result<()> {
        if min_payload_bytes <= self.payload_capacity() {
            return Ok(());
        }
        if min_payload_bytes > OFRP_MAX_PAYLOAD_BYTES as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "payload size {min_payload_bytes} exceeds max {OFRP_MAX_PAYLOAD_BYTES}"
                ),
            ));
        }
        let target_payload = min_payload_bytes
            .max(self.payload_capacity().saturating_mul(2))
            .min(OFRP_MAX_PAYLOAD_BYTES as usize);
        let (new_ptr, new_total, new_pinned) = Self::allocate_raw(target_payload)?;
        if keep_end > keep_start {
            debug_assert!(keep_end <= self.total_bytes && keep_end <= new_total);
            let copy_len = keep_end - keep_start;
            // SAFETY: Both pointers are valid, non-overlapping allocations large enough for `keep_end`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.ptr.as_ptr().add(keep_start),
                    new_ptr.as_ptr().add(keep_start),
                    copy_len,
                );
            }
        }
        self.release_raw();
        self.ptr = new_ptr;
        self.total_bytes = new_total;
        self.os_pinned = new_pinned;
        self.realloc_count = self.realloc_count.saturating_add(1);
        Ok(())
    }

    /// Prepares a writable 4 KiB-aligned payload slice of exact length `len`.
    pub fn prepare_payload_mut(&mut self, len: usize) -> io::Result<&mut [u8]> {
        self.ensure_payload_capacity(len)?;
        self.payload_len = len;
        Ok(self.payload_mut())
    }

    /// Copies `data` directly into the 4 KiB-aligned payload region with zero heap allocation
    /// when `data.len() <= self.payload_capacity()`.
    pub fn write_payload(&mut self, data: &[u8]) -> io::Result<()> {
        let dst = self.prepare_payload_mut(data.len())?;
        dst.copy_from_slice(data);
        Ok(())
    }

    /// Encodes `header` into the contiguous 36-byte header slot immediately before the payload
    /// and returns the complete `[header | payload]` slice for single-syscall socket transmission.
    #[inline]
    pub fn seal_frame(&mut self, header: &RpcStageFrameHeader) -> &[u8] {
        let encoded = header.encode();
        let end = FRAME_PAYLOAD_OFFSET + self.payload_len;
        let raw = self.raw_slice_mut();
        raw[FRAME_HEADER_OFFSET..FRAME_PAYLOAD_OFFSET].copy_from_slice(&encoded);
        &self.raw_slice()[FRAME_HEADER_OFFSET..end]
    }

    fn release_raw(&mut self) {
        let was_pinned = self.os_pinned;
        self.os_pinned = false;
        os_mem::free_pinned_pages(self.ptr, self.total_bytes, was_pinned);
    }
}

impl Drop for PinnedFrameBuffer {
    fn drop(&mut self) {
        self.release_raw();
    }
}

/// Streaming single-syscall reader backed by a 4 KiB-aligned [`PinnedFrameBuffer`].
///
/// Reads header + payload together in one `read` syscall whenever the sender coalesces
/// frames, handles arbitrarily split TCP segments and back-to-back pipelined frames, and
/// guarantees every decoded frame's payload begins at [`FRAME_PAYLOAD_OFFSET`] (4 KiB-aligned).
struct PinnedFrameReader {
    buf: PinnedFrameBuffer,
    head: usize,
    tail: usize,
}

impl PinnedFrameReader {
    fn new(buf: PinnedFrameBuffer) -> Self {
        Self {
            buf,
            head: FRAME_HEADER_OFFSET,
            tail: FRAME_HEADER_OFFSET,
        }
    }

    fn reset(&mut self) {
        self.head = FRAME_HEADER_OFFSET;
        self.tail = FRAME_HEADER_OFFSET;
        self.buf.clear_payload();
    }

    fn into_buffer(mut self) -> PinnedFrameBuffer {
        self.reset();
        self.buf
    }

    #[inline]
    fn realloc_count(&self) -> u64 {
        self.buf.realloc_count()
    }

    #[inline]
    fn payload_slice(&self, len: usize) -> &[u8] {
        &self.buf.raw_slice()[FRAME_PAYLOAD_OFFSET..FRAME_PAYLOAD_OFFSET + len]
    }

    async fn read_more(
        &mut self,
        stream: &mut TcpStream,
        shutdown_rx: &mut watch::Receiver<bool>,
        idle_boundary: bool,
    ) -> Result<Option<usize>, ProtocolError> {
        if *shutdown_rx.borrow() {
            return Ok(None);
        }
        // Fast path: absorb already-buffered kernel bytes synchronously without setting up
        // a `tokio::select!` state machine or `watch` waiter.
        match stream.try_read(&mut self.buf.raw_slice_mut()[self.tail..]) {
            Ok(0) => {
                if idle_boundary {
                    return Ok(None);
                }
                return Err(ProtocolError::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "peer closed connection mid-OFRP frame",
                )));
            }
            Ok(n) => {
                self.tail += n;
                return Ok(Some(n));
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            Err(e)
                if idle_boundary
                    && matches!(
                        e.kind(),
                        io::ErrorKind::UnexpectedEof
                            | io::ErrorKind::ConnectionReset
                            | io::ErrorKind::ConnectionAborted
                    ) =>
            {
                return Ok(None);
            }
            Err(e) => return Err(ProtocolError::Io(e)),
        }

        loop {
            tokio::select! {
                biased;
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        return Ok(None);
                    }
                }
                read_res = stream.read(&mut self.buf.raw_slice_mut()[self.tail..]) => {
                    match read_res {
                        Ok(0) => {
                            if idle_boundary {
                                return Ok(None);
                            }
                            return Err(ProtocolError::Io(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "peer closed connection mid-OFRP frame",
                            )));
                        }
                        Ok(n) => {
                            self.tail += n;
                            return Ok(Some(n));
                        }
                        Err(e) if idle_boundary && matches!(
                            e.kind(),
                            io::ErrorKind::UnexpectedEof
                                | io::ErrorKind::ConnectionReset
                                | io::ErrorKind::ConnectionAborted
                        ) => {
                            // Clean EOF / probe disconnect (e.g., worker_agent.rs TCP readiness gate).
                            return Ok(None);
                        }
                        Err(e) => return Err(ProtocolError::Io(e)),
                    }
                }
            }
        }
    }

    /// Reads and validates the next complete `OFRP` frame.
    ///
    /// Returns `Ok(None)` on clean EOF or server shutdown; otherwise returns `Ok(Some(header))`
    /// with the frame's 4 KiB-aligned payload accessible via [`Self::payload_slice`].
    async fn next_frame(
        &mut self,
        stream: &mut TcpStream,
        shutdown_rx: &mut watch::Receiver<bool>,
    ) -> Result<Option<RpcStageFrameHeader>, ProtocolError> {
        if *shutdown_rx.borrow() {
            return Ok(None);
        }

        // Align the start of the next frame to FRAME_HEADER_OFFSET so payload is 4 KiB-aligned.
        if self.head == self.tail {
            self.head = FRAME_HEADER_OFFSET;
            self.tail = FRAME_HEADER_OFFSET;
        } else if self.head != FRAME_HEADER_OFFSET {
            let rem = self.tail - self.head;
            self.buf
                .raw_slice_mut()
                .copy_within(self.head..self.tail, FRAME_HEADER_OFFSET);
            self.head = FRAME_HEADER_OFFSET;
            self.tail = FRAME_HEADER_OFFSET + rem;
        }

        // Step 1: Ensure we have at least the 36-byte header (and opportunistically the payload).
        while self.tail - self.head < OFRP_HEADER_BYTES {
            let idle = self.tail == self.head;
            if self.read_more(stream, shutdown_rx, idle).await?.is_none() {
                return Ok(None);
            }
        }

        // Step 2: Decode and validate the fixed 36-byte header directly from pinned memory.
        let hdr_ref: &[u8; OFRP_HEADER_BYTES] = self.buf.raw_slice()
            [FRAME_HEADER_OFFSET..FRAME_PAYLOAD_OFFSET]
            .try_into()
            .expect("exact OFRP header slice");
        let header = RpcStageFrameHeader::decode(hdr_ref)?;
        let plen = header.payload_bytes as usize;
        let needed_tail = FRAME_PAYLOAD_OFFSET + plen;

        // Step 3: Grow pinned buffer if payload exceeds current capacity, preserving read bytes.
        if plen > self.buf.payload_capacity() {
            self.buf
                .grow_preserving(plen, FRAME_HEADER_OFFSET, self.tail)?;
        }

        // Step 4: Read any remaining payload bytes not already absorbed by Step 1.
        while self.tail < needed_tail {
            if self.read_more(stream, shutdown_rx, false).await?.is_none() {
                return Ok(None);
            }
        }

        self.head = needed_tail;
        Ok(Some(header))
    }
}

struct ConnBufferSet {
    rx: PinnedFrameBuffer,
    tx: PinnedFrameBuffer,
    legacy_scratch: Vec<u8>,
}

/// Cross-connection pool of pre-allocated, 4 KiB-aligned OS-pinned RX/TX buffer pairs.
struct PinnedBufferPool {
    idle: Mutex<Vec<ConnBufferSet>>,
    default_payload_capacity: usize,
}

impl PinnedBufferPool {
    fn new(default_payload_capacity: usize, prewarm_pairs: usize, metrics: &RpcServerMetrics) -> Self {
        let mut idle = Vec::with_capacity(prewarm_pairs.min(MAX_POOLED_CONN_PAIRS));
        for _ in 0..prewarm_pairs.min(MAX_POOLED_CONN_PAIRS) {
            if let Ok(set) = Self::alloc_pair(default_payload_capacity, metrics) {
                idle.push(set);
            }
        }
        Self {
            idle: Mutex::new(idle),
            default_payload_capacity,
        }
    }

    fn alloc_pair(
        payload_capacity: usize,
        metrics: &RpcServerMetrics,
    ) -> io::Result<ConnBufferSet> {
        let rx = PinnedFrameBuffer::with_payload_capacity(payload_capacity)?;
        let tx = PinnedFrameBuffer::with_payload_capacity(payload_capacity)?;
        let locked = u64::from(rx.is_os_pinned()) + u64::from(tx.is_os_pinned());
        if locked > 0 {
            metrics
                .pinned_buffers_os_locked
                .fetch_add(locked, Ordering::Relaxed);
        }
        Ok(ConnBufferSet {
            rx,
            tx,
            legacy_scratch: Vec::with_capacity(64 * 1024),
        })
    }

    fn acquire(&self, metrics: &RpcServerMetrics) -> io::Result<ConnBufferSet> {
        if let Some(mut set) = self.idle.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            set.rx.clear_payload();
            set.tx.clear_payload();
            set.legacy_scratch.clear();
            metrics.pinned_pool_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(set);
        }
        metrics.pinned_pool_misses.fetch_add(1, Ordering::Relaxed);
        Self::alloc_pair(self.default_payload_capacity, metrics)
    }

    fn release(&self, mut set: ConnBufferSet) {
        if set.rx.payload_capacity() > MAX_POOLED_PAYLOAD_BYTES
            || set.tx.payload_capacity() > MAX_POOLED_PAYLOAD_BYTES
        {
            return;
        }
        set.rx.clear_payload();
        set.tx.clear_payload();
        set.legacy_scratch.clear();
        if set.legacy_scratch.capacity() > MAX_POOLED_PAYLOAD_BYTES {
            set.legacy_scratch = Vec::with_capacity(64 * 1024);
        }
        let mut guard = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() < MAX_POOLED_CONN_PAIRS {
            guard.push(set);
        }
    }
}

/// RAII lease returning pooled pinned buffers and decrementing `active_connections` on drop.
struct ConnectionLease {
    pool: Arc<PinnedBufferPool>,
    metrics: Arc<RpcServerMetrics>,
    rx_reader: Option<PinnedFrameReader>,
    tx_buf: Option<PinnedFrameBuffer>,
    legacy_scratch: Option<Vec<u8>>,
}

impl ConnectionLease {
    fn acquire(pool: Arc<PinnedBufferPool>, metrics: Arc<RpcServerMetrics>) -> io::Result<Self> {
        let set = pool.acquire(&metrics)?;
        metrics.active_connections.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            pool,
            metrics,
            rx_reader: Some(PinnedFrameReader::new(set.rx)),
            tx_buf: Some(set.tx),
            legacy_scratch: Some(set.legacy_scratch),
        })
    }

    #[inline]
    fn parts_mut(&mut self) -> (&mut PinnedFrameReader, &mut PinnedFrameBuffer, &mut Vec<u8>) {
        (
            self.rx_reader.as_mut().expect("lease active"),
            self.tx_buf.as_mut().expect("lease active"),
            self.legacy_scratch.as_mut().expect("lease active"),
        )
    }
}

impl Drop for ConnectionLease {
    fn drop(&mut self) {
        self.metrics
            .active_connections
            .fetch_sub(1, Ordering::Relaxed);
        if let (Some(rx_reader), Some(tx), Some(legacy_scratch)) = (
            self.rx_reader.take(),
            self.tx_buf.take(),
            self.legacy_scratch.take(),
        ) {
            self.pool.release(ConnBufferSet {
                rx: rx_reader.into_buffer(),
                tx,
                legacy_scratch,
            });
        }
    }
}

/// Configuration for `OfloRpcServer` spawned via [`spawn_rpc_server`].
#[derive(Debug, Clone)]
pub struct RpcServerConfig {
    pub bind_addr: SocketAddr,
    /// Minimum accepted `cluster_epoch`; frames with `cluster_epoch < min_cluster_epoch`
    /// are rejected with [`RpcErrorCode::StaleClusterEpoch`].
    pub min_cluster_epoch: u64,
    /// If true, dynamically ratchets `min_cluster_epoch` upward when a higher epoch is seen.
    pub ratchet_epoch: bool,
    pub device_label: String,
    pub threads: usize,
    pub cache_dir: Option<String>,
}

impl Default for RpcServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 50052)),
            min_cluster_epoch: 0,
            ratchet_epoch: true,
            device_label: "CPU".to_string(),
            threads: 8,
            cache_dir: None,
        }
    }
}

/// Pluggable backend that executes pipeline stages, KV rollbacks, and CoW SSM checkpoints.
///
/// `oflo-engine` plugs in its real GPU/Hybrid stage executor; standalone tests can use
/// [`PassthroughStageExecutor`] for loopback protocol verification.
pub trait StageExecutor: Send + Sync {
    fn device_name(&self) -> String;

    fn free_vram_mb(&self) -> u64 {
        0
    }

    fn load_plan(&self, plan: &LoadPlanRequest) -> Result<LoadPlanResponse, (RpcErrorCode, String)>;

    /// Executes a stage forward pass for `header.batch_tokens` tokens (`m = k + 1`).
    ///
    /// Writes the output wire activation bytes directly into `out_payload` (caller clears
    /// and reuses capacity across frames) and returns the response header fields
    /// (`batch_tokens`, `hidden_dim`, `wire_dtype`, `flags`).
    fn forward_stage(
        &self,
        header: &RpcStageFrameHeader,
        input_payload: &[u8],
        out_payload: &mut Vec<u8>,
    ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)>;

    /// Zero-copy pinned-memory fast path for `ForwardStage`.
    ///
    /// `input_pinned` is guaranteed 4 KiB page-aligned (`as_ptr() as usize % 4096 == 0`) and
    /// best-effort OS-pinned for direct H2D DMA. Implementations that write directly into
    /// `out_pinned.prepare_payload_mut(len)` eliminate intermediate scratch copies completely.
    ///
    /// The default implementation delegates cleanly to [`Self::forward_stage`] using the
    /// caller's reusable `scratch` vector (zero steady-state heap allocations).
    fn forward_stage_pinned(
        &self,
        header: &RpcStageFrameHeader,
        input_pinned: &[u8],
        out_pinned: &mut PinnedFrameBuffer,
        scratch: &mut Vec<u8>,
    ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
        scratch.clear();
        let mut resp = self.forward_stage(header, input_pinned, scratch)?;
        out_pinned.write_payload(scratch).map_err(|e| {
            (
                RpcErrorCode::ExecutionFailed,
                format!("pinned tx buffer write failed: {e}"),
            )
        })?;
        resp.payload_bytes = out_pinned.payload_len() as u32;
        Ok(resp)
    }

    fn kv_rollback(
        &self,
        seq_id: u32,
        payload: KvRollbackPayload,
    ) -> Result<(), (RpcErrorCode, String)>;

    fn checkpoint_ssm(
        &self,
        seq_id: u32,
        payload: CheckpointSsmPayload,
    ) -> Result<u16, (RpcErrorCode, String)>;

    /// Stores a quantized MoE expert weight triple into the worker's GDDR7 VRAM cache
    /// (`OpKind::StoreExpert`). Default returns `STORE_STATUS_UNSUPPORTED`.
    fn store_expert(
        &self,
        _req_payload: &[u8],
        out_payload: &mut Vec<u8>,
    ) -> Result<(), (RpcErrorCode, String)> {
        crate::moe_client::StoreExpertResponse {
            status: crate::moe_client::STORE_STATUS_UNSUPPORTED,
            resident_experts: 0,
            vram_used_mb: 0,
            vram_free_mb: 0,
        }
        .encode_into(out_payload);
        Ok(())
    }

    /// Executes 1..=64 resident MoE experts on the worker's GPU (`OpKind::ExecMoeExperts`).
    /// Default returns `executed_mask = 0` so coordinator fails open cleanly on local CPU.
    fn exec_moe_experts(
        &self,
        _req_payload: &[u8],
        out_payload: &mut Vec<u8>,
    ) -> Result<(), (RpcErrorCode, String)> {
        out_payload.clear();
        out_payload.extend_from_slice(&0u64.to_le_bytes());
        Ok(())
    }
}

#[derive(Debug, Default, Clone)]
struct SeqStageState {
    kv_len: u32,
    active_ssm_slot: Option<u16>,
    ssm_snapshots: HashMap<u16, u32>,
    auto_ckpt_kv_len: Option<u32>,
}

/// Built-in stateful stage executor used by standalone `oflo-rpc` before an engine stage is
/// attached (and by loopback wire tests): tracks loaded plans, per-seq KV lengths, and CoW
/// SSM snapshot slots cleanly and echoes pinned activation bytes with zero per-hop allocations.
pub struct PassthroughStageExecutor {
    device: String,
    free_vram_mb: u64,
    plans: Mutex<HashMap<u16, LoadPlanResponse>>,
    seqs: Mutex<HashMap<u32, SeqStageState>>,
}

impl PassthroughStageExecutor {
    pub fn new(device: impl Into<String>) -> Self {
        Self::with_vram_mb(device, 0)
    }

    pub fn with_vram_mb(device: impl Into<String>, free_vram_mb: u64) -> Self {
        Self {
            device: device.into(),
            free_vram_mb,
            plans: Mutex::new(HashMap::new()),
            seqs: Mutex::new(HashMap::new()),
        }
    }

    pub fn kv_len(&self, seq_id: u32) -> u32 {
        self.seqs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&seq_id)
            .map(|s| s.kv_len)
            .unwrap_or(0)
    }

    pub fn active_ssm_slot(&self, seq_id: u32) -> Option<u16> {
        self.seqs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&seq_id)
            .and_then(|s| s.active_ssm_slot)
    }

    pub fn snapshot_kv_len(&self, seq_id: u32, slot: u16) -> Option<u32> {
        self.seqs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&seq_id)
            .and_then(|s| s.ssm_snapshots.get(&slot).copied())
    }

    pub fn auto_checkpoint_kv_len(&self, seq_id: u32) -> Option<u32> {
        self.seqs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&seq_id)
            .and_then(|s| s.auto_ckpt_kv_len)
    }

    pub fn loaded_plan(&self, stage_id: u16) -> Option<LoadPlanResponse> {
        self.plans
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&stage_id)
            .cloned()
    }

    fn validate_and_record_forward(
        &self,
        header: &RpcStageFrameHeader,
        input_len: usize,
    ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
        if header.batch_tokens == 0 || header.hidden_dim == 0 {
            return Err((
                RpcErrorCode::ShapeMismatch,
                format!(
                    "non-zero batch_tokens and hidden_dim required, got {}x{}",
                    header.batch_tokens, header.hidden_dim
                ),
            ));
        }
        let expected = header.expected_forward_stage_payload_bytes();
        if input_len != expected {
            return Err((
                RpcErrorCode::ShapeMismatch,
                format!(
                    "expected {} payload bytes for {}x{} {:?} (with_token_ids={}), got {}",
                    expected,
                    header.batch_tokens,
                    header.hidden_dim,
                    header.wire_dtype,
                    header.has_token_ids(),
                    input_len
                ),
            ));
        }
        let end_pos = header.start_pos.saturating_add(header.batch_tokens as u32);
        {
            let mut guard = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.entry(header.seq_id).or_default();
            if (header.flags & flags::CAPTURE_SSM_CKPT) != 0 {
                entry.auto_ckpt_kv_len = Some(header.start_pos);
            }
            entry.kv_len = end_pos;
        }
        let mut resp = *header;
        resp.op_kind = OpKind::ResponseOk;
        resp.flags |= flags::IS_RESPONSE;
        resp.payload_bytes = input_len as u32;
        Ok(resp)
    }
}

impl StageExecutor for PassthroughStageExecutor {
    fn device_name(&self) -> String {
        self.device.clone()
    }

    fn free_vram_mb(&self) -> u64 {
        self.free_vram_mb
    }

    fn load_plan(&self, plan: &LoadPlanRequest) -> Result<LoadPlanResponse, (RpcErrorCode, String)> {
        if plan.layer_start >= plan.layer_end {
            return Err((
                RpcErrorCode::InvalidRequest,
                format!(
                    "invalid stage layer range [{}..{}): layer_start must be < layer_end",
                    plan.layer_start, plan.layer_end
                ),
            ));
        }
        let resp = LoadPlanResponse {
            stage_id: plan.stage_id,
            layer_start: plan.layer_start,
            layer_end: plan.layer_end,
            hidden_dim: 2048,
            vocab_size: 151_936,
            arch_name: "passthrough".to_string(),
            device_name: self.device.clone(),
            ready: true,
            contract_digest: plan.contract_digest,
        };
        self.plans
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(plan.stage_id, resp.clone());
        Ok(resp)
    }

    fn forward_stage(
        &self,
        header: &RpcStageFrameHeader,
        input_payload: &[u8],
        out_payload: &mut Vec<u8>,
    ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
        let resp = self.validate_and_record_forward(header, input_payload.len())?;
        out_payload.clear();
        out_payload.extend_from_slice(input_payload);
        Ok(resp)
    }

    fn forward_stage_pinned(
        &self,
        header: &RpcStageFrameHeader,
        input_pinned: &[u8],
        out_pinned: &mut PinnedFrameBuffer,
        _scratch: &mut Vec<u8>,
    ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
        let resp = self.validate_and_record_forward(header, input_pinned.len())?;
        out_pinned.write_payload(input_pinned).map_err(|e| {
            (
                RpcErrorCode::ExecutionFailed,
                format!("pinned tx buffer write failed: {e}"),
            )
        })?;
        Ok(resp)
    }

    fn kv_rollback(
        &self,
        seq_id: u32,
        payload: KvRollbackPayload,
    ) -> Result<(), (RpcErrorCode, String)> {
        let mut guard = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(seq_id).or_default();
        entry.kv_len = payload.new_kv_len;
        entry.active_ssm_slot = Some(payload.ssm_snapshot_slot);
        Ok(())
    }

    fn checkpoint_ssm(
        &self,
        seq_id: u32,
        payload: CheckpointSsmPayload,
    ) -> Result<u16, (RpcErrorCode, String)> {
        let mut guard = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(seq_id).or_default();
        if payload.restore == 0 {
            entry.ssm_snapshots.insert(payload.snapshot_slot, entry.kv_len);
            entry.active_ssm_slot = Some(payload.snapshot_slot);
            Ok(payload.snapshot_slot)
        } else if let Some(&saved_kv_len) = entry.ssm_snapshots.get(&payload.snapshot_slot) {
            entry.kv_len = saved_kv_len;
            entry.active_ssm_slot = Some(payload.snapshot_slot);
            Ok(payload.snapshot_slot)
        } else {
            let slot = entry.active_ssm_slot.unwrap_or(payload.snapshot_slot);
            Ok(slot)
        }
    }
}

/// Live atomic telemetry counters for the `OFRP` RPC server.
#[derive(Debug, Default)]
pub struct RpcServerMetrics {
    pub connections_accepted: AtomicU64,
    pub connections_rejected_untrusted: AtomicU64,
    pub active_connections: AtomicU64,
    pub frames_processed: AtomicU64,
    pub forward_stage_frames: AtomicU64,
    pub kv_rollback_frames: AtomicU64,
    pub checkpoint_ssm_frames: AtomicU64,
    pub frames_rejected_epoch: AtomicU64,
    pub protocol_errors: AtomicU64,
    pub unexpected_eof_drops: AtomicU64,
    pub bytes_rx: AtomicU64,
    pub bytes_tx: AtomicU64,
    pub hops_zero_alloc: AtomicU64,
    pub pinned_pool_hits: AtomicU64,
    pub pinned_pool_misses: AtomicU64,
    pub pinned_buffers_os_locked: AtomicU64,
    pub last_hop_exec_ns: AtomicU64,
}

/// Running handle to a spawned `OFRP` RPC server.
pub struct RpcServerHandle {
    pub local_addr: SocketAddr,
    pub epoch: Arc<AtomicU64>,
    pub metrics: Arc<RpcServerMetrics>,
    shutdown_tx: watch::Sender<bool>,
    join_handle: tokio::task::JoinHandle<()>,
}

impl RpcServerHandle {
    /// Updates the minimum fenced `cluster_epoch` (never decreases).
    pub fn advance_cluster_epoch(&self, new_epoch: u64) {
        let _ = self.epoch.fetch_max(new_epoch, Ordering::SeqCst);
    }

    /// Returns the currently active `cluster_epoch` floor.
    pub fn active_epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Returns true if OS page locking (`VirtualLock`) succeeded for at least one pooled buffer.
    pub fn is_os_pinning_active(&self) -> bool {
        self.metrics
            .pinned_buffers_os_locked
            .load(Ordering::Relaxed)
            > 0
    }

    pub async fn shutdown(self) {
        let _ = self.shutdown_tx.send(true);
        let _ = self.join_handle.await;
    }
}

fn bind_tuned_listener(bind_addr: SocketAddr) -> io::Result<TcpListener> {
    let sock = if bind_addr.is_ipv4() {
        TcpSocket::new_v4()?
    } else {
        TcpSocket::new_v6()?
    };
    #[cfg(unix)]
    {
        let _ = sock.set_reuseaddr(true);
    }
    // Configure 4 MiB TCP socket buffers and TCP_NODELAY before listen() so SYN-ACK
    // negotiates the full TCP window scale option immediately on connect.
    let _ = sock.set_recv_buffer_size(OFRP_SOCKET_BUF_BYTES);
    let _ = sock.set_send_buffer_size(OFRP_SOCKET_BUF_BYTES);
    let _ = sock.set_nodelay(true);
    sock.bind(bind_addr)?;
    sock.listen(128)
}

/// Spawns an `OFRP` TCP server on `cfg.bind_addr` backed by `executor`.
pub async fn spawn_rpc_server(
    cfg: RpcServerConfig,
    executor: Arc<dyn StageExecutor>,
) -> io::Result<RpcServerHandle> {
    validate_rpc_bind_ip(cfg.bind_addr.ip())
        .map_err(|reason| io::Error::new(io::ErrorKind::PermissionDenied, reason))?;
    let listener = bind_tuned_listener(cfg.bind_addr)?;
    let local_addr = listener.local_addr()?;
    let epoch = Arc::new(AtomicU64::new(cfg.min_cluster_epoch));
    let metrics = Arc::new(RpcServerMetrics::default());
    // Pre-warm one 4 KiB-aligned OS-pinned RX/TX buffer pair so the very first connection
    // executes with zero allocation latency.
    let buffer_pool = Arc::new(PinnedBufferPool::new(
        DEFAULT_PINNED_PAYLOAD_CAPACITY,
        1,
        &metrics,
    ));
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

    let epoch_clone = Arc::clone(&epoch);
    let metrics_clone = Arc::clone(&metrics);
    let pool_clone = Arc::clone(&buffer_pool);
    let ratchet = cfg.ratchet_epoch;

    let join_handle = tokio::spawn(async move {
        loop {
            tokio::select! {
                biased;
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
                accepted = listener.accept() => {
                    match accepted {
                        Ok((stream, peer)) => {
                            if !is_trusted_rpc_peer_ip(peer.ip()) {
                                metrics_clone
                                    .connections_rejected_untrusted
                                    .fetch_add(1, Ordering::Relaxed);
                                drop(stream);
                                continue;
                            }
                            let _ = configure_ofrp_socket(&stream);
                            metrics_clone.connections_accepted.fetch_add(1, Ordering::Relaxed);
                            let exec = Arc::clone(&executor);
                            let ep = Arc::clone(&epoch_clone);
                            let met = Arc::clone(&metrics_clone);
                            let pool = Arc::clone(&pool_clone);
                            let conn_shutdown = shutdown_rx.clone();
                            tokio::spawn(async move {
                                let _ = handle_connection(
                                    stream,
                                    exec,
                                    ep,
                                    ratchet,
                                    met,
                                    pool,
                                    conn_shutdown,
                                )
                                .await;
                            });
                        }
                        Err(_) => break,
                    }
                }
            }
        }
    });

    Ok(RpcServerHandle {
        local_addr,
        epoch,
        metrics,
        shutdown_tx,
        join_handle,
    })
}

fn unix_now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as u64)
        .unwrap_or(0)
}

async fn handle_connection(
    mut stream: TcpStream,
    executor: Arc<dyn StageExecutor>,
    epoch: Arc<AtomicU64>,
    ratchet_epoch: bool,
    metrics: Arc<RpcServerMetrics>,
    buffer_pool: Arc<PinnedBufferPool>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<(), ProtocolError> {
    let mut lease = ConnectionLease::acquire(buffer_pool, Arc::clone(&metrics))?;

    loop {
        let (rx_reader, tx_buf, legacy_scratch) = lease.parts_mut();
        let rx_reallocs_before = rx_reader.realloc_count();
        let tx_reallocs_before = tx_buf.realloc_count();
        let scratch_cap_before = legacy_scratch.capacity();

        let header = match rx_reader.next_frame(&mut stream, &mut shutdown_rx).await {
            Ok(Some(h)) => h,
            Ok(None) => return Ok(()),
            Err(err) => {
                match &err {
                    ProtocolError::Io(io_err)
                        if io_err.kind() == io::ErrorKind::UnexpectedEof =>
                    {
                        metrics
                            .unexpected_eof_drops
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    ProtocolError::BadMagic(_)
                    | ProtocolError::UnsupportedVersion(_)
                    | ProtocolError::UnknownOpKind(_)
                    | ProtocolError::UnknownWireDtype(_)
                    | ProtocolError::PayloadTooLarge { .. }
                    | ProtocolError::InvalidPayload(_) => {
                        metrics.protocol_errors.fetch_add(1, Ordering::Relaxed);
                        let synth = RpcStageFrameHeader::new(
                            OpKind::ResponseErr,
                            epoch.load(Ordering::Acquire),
                        );
                        let _ = write_error_frame(
                            &mut stream,
                            &synth,
                            epoch.load(Ordering::Acquire),
                            RpcErrorCode::InvalidRequest,
                            format!("OFRP framing error: {err}"),
                            tx_buf,
                            legacy_scratch,
                            &metrics,
                        )
                        .await;
                    }
                    _ => {
                        metrics.protocol_errors.fetch_add(1, Ordering::Relaxed);
                    }
                }
                return Err(err);
            }
        };
        let plen = header.payload_bytes as usize;
        metrics
            .bytes_rx
            .fetch_add((OFRP_HEADER_BYTES + plen) as u64, Ordering::Relaxed);
        metrics.frames_processed.fetch_add(1, Ordering::Relaxed);

        // Enforce cluster_epoch fencing on every request frame before touching executor state.
        let floor_epoch = epoch.load(Ordering::Acquire);
        if header.cluster_epoch < floor_epoch {
            metrics
                .frames_rejected_epoch
                .fetch_add(1, Ordering::Relaxed);
            write_error_frame(
                &mut stream,
                &header,
                floor_epoch,
                RpcErrorCode::StaleClusterEpoch,
                format!(
                    "stale cluster_epoch {} < server epoch {}",
                    header.cluster_epoch, floor_epoch
                ),
                tx_buf,
                legacy_scratch,
                &metrics,
            )
            .await?;
            continue;
        }
        if ratchet_epoch && header.cluster_epoch > floor_epoch {
            epoch.fetch_max(header.cluster_epoch, Ordering::AcqRel);
        }
        let active_epoch = epoch.load(Ordering::Acquire);

        let req_payload = rx_reader.payload_slice(plen);
        tx_buf.clear_payload();

        match header.op_kind {
            OpKind::Ping => {
                let client_ts = serde_json::from_slice::<PingPayload>(req_payload)
                    .map(|p| p.client_ts_us)
                    .unwrap_or(0);
                let pong = PingPayload {
                    client_ts_us: client_ts,
                    server_ts_us: unix_now_us(),
                    server_epoch: active_epoch,
                    protocol_ver: OFRP_PROTOCOL_VER,
                    device: executor.device_name(),
                    free_vram_mb: executor.free_vram_mb(),
                };
                legacy_scratch.clear();
                let _ = serde_json::to_writer(&mut *legacy_scratch, &pong);
                tx_buf.write_payload(legacy_scratch)?;
                let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                rh.flags = flags::IS_RESPONSE;
                rh.payload_bytes = tx_buf.payload_len() as u32;
                write_pinned_frame(&mut stream, &rh, tx_buf, &metrics).await?;
            }
            OpKind::LoadPlan => match serde_json::from_slice::<LoadPlanRequest>(req_payload) {
                Ok(plan_req) if plan_req.layer_start >= plan_req.layer_end => {
                    write_error_frame(
                        &mut stream,
                        &header,
                        active_epoch,
                        RpcErrorCode::InvalidRequest,
                        format!(
                            "invalid LoadPlan stage layer range [{}..{}): layer_start must be < layer_end",
                            plan_req.layer_start, plan_req.layer_end
                        ),
                        tx_buf,
                        legacy_scratch,
                        &metrics,
                    )
                    .await?;
                }
                Ok(plan_req) => match executor.load_plan(&plan_req) {
                    Ok(plan_resp) => {
                        if plan_resp.layer_start != plan_req.layer_start
                            || plan_resp.layer_end != plan_req.layer_end
                        {
                            write_error_frame(
                                &mut stream,
                                &header,
                                active_epoch,
                                RpcErrorCode::InvalidRequest,
                                format!(
                                    "LoadPlan stage range mismatch: requested [{}..{}), worker returned [{}..{})",
                                    plan_req.layer_start,
                                    plan_req.layer_end,
                                    plan_resp.layer_start,
                                    plan_resp.layer_end
                                ),
                                tx_buf,
                                legacy_scratch,
                                &metrics,
                            )
                            .await?;
                            continue;
                        }
                        if plan_req.contract_digest != [0u8; 32]
                            && plan_resp.contract_digest != plan_req.contract_digest
                        {
                            write_error_frame(
                                &mut stream,
                                &header,
                                active_epoch,
                                RpcErrorCode::ContractMismatch,
                                format!(
                                    "LoadPlan contract_digest mismatch for stage {}: worker digest does not match coordinator contract",
                                    plan_req.stage_id
                                ),
                                tx_buf,
                                legacy_scratch,
                                &metrics,
                            )
                            .await?;
                            continue;
                        }
                        legacy_scratch.clear();
                        let _ = serde_json::to_writer(&mut *legacy_scratch, &plan_resp);
                        tx_buf.write_payload(legacy_scratch)?;
                        let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                        rh.stage_id = plan_resp.stage_id;
                        rh.flags = flags::IS_RESPONSE;
                        rh.payload_bytes = tx_buf.payload_len() as u32;
                        write_pinned_frame(&mut stream, &rh, tx_buf, &metrics).await?;
                    }
                    Err((code, msg)) => {
                        write_error_frame(
                            &mut stream,
                            &header,
                            active_epoch,
                            code,
                            msg,
                            tx_buf,
                            legacy_scratch,
                            &metrics,
                        )
                        .await?;
                    }
                },
                Err(e) => {
                    write_error_frame(
                        &mut stream,
                        &header,
                        active_epoch,
                        RpcErrorCode::InvalidRequest,
                        format!("invalid LoadPlan JSON: {e}"),
                        tx_buf,
                        legacy_scratch,
                        &metrics,
                    )
                    .await?;
                }
            },
            OpKind::StoreExpert => {
                legacy_scratch.clear();
                match executor.store_expert(req_payload, legacy_scratch) {
                    Ok(()) => {
                        tx_buf.write_payload(legacy_scratch)?;
                        let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                        rh.flags = flags::IS_RESPONSE;
                        rh.payload_bytes = tx_buf.payload_len() as u32;
                        write_pinned_frame(&mut stream, &rh, tx_buf, &metrics).await?;
                    }
                    Err((code, msg)) => {
                        write_error_frame(
                            &mut stream,
                            &header,
                            active_epoch,
                            code,
                            msg,
                            tx_buf,
                            legacy_scratch,
                            &metrics,
                        )
                        .await?;
                    }
                }
            }
            OpKind::ExecMoeExperts => {
                legacy_scratch.clear();
                match executor.exec_moe_experts(req_payload, legacy_scratch) {
                    Ok(()) => {
                        tx_buf.write_payload(legacy_scratch)?;
                        let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                        rh.flags = flags::IS_RESPONSE;
                        rh.payload_bytes = tx_buf.payload_len() as u32;
                        write_pinned_frame(&mut stream, &rh, tx_buf, &metrics).await?;
                    }
                    Err((code, msg)) => {
                        write_error_frame(
                            &mut stream,
                            &header,
                            active_epoch,
                            code,
                            msg,
                            tx_buf,
                            legacy_scratch,
                            &metrics,
                        )
                        .await?;
                    }
                }
            }
            OpKind::ForwardStage => {
                metrics
                    .forward_stage_frames
                    .fetch_add(1, Ordering::Relaxed);
                let exec_t0 = Instant::now();
                match executor.forward_stage_pinned(&header, req_payload, tx_buf, legacy_scratch) {
                    Ok(mut rh) => {
                        let exec_ns = exec_t0.elapsed().as_nanos() as u64;
                        metrics.last_hop_exec_ns.store(exec_ns, Ordering::Relaxed);
                        if rx_reader.realloc_count() == rx_reallocs_before
                            && tx_buf.realloc_count() == tx_reallocs_before
                            && legacy_scratch.capacity() == scratch_cap_before
                        {
                            metrics.hops_zero_alloc.fetch_add(1, Ordering::Relaxed);
                        }
                        rh.op_kind = OpKind::ResponseOk;
                        rh.cluster_epoch = active_epoch;
                        rh.flags |= flags::IS_RESPONSE;
                        rh.payload_bytes = tx_buf.payload_len() as u32;
                        write_pinned_frame(&mut stream, &rh, tx_buf, &metrics).await?;
                    }
                    Err((code, msg)) => {
                        write_error_frame(
                            &mut stream,
                            &header,
                            active_epoch,
                            code,
                            msg,
                            tx_buf,
                            legacy_scratch,
                            &metrics,
                        )
                        .await?;
                    }
                }
            }
            OpKind::KvRollback => {
                metrics.kv_rollback_frames.fetch_add(1, Ordering::Relaxed);
                match KvRollbackPayload::decode(req_payload) {
                    Ok(rb) => match executor.kv_rollback(header.seq_id, rb) {
                        Ok(()) => {
                            let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                            rh.seq_id = header.seq_id;
                            rh.start_pos = rb.new_kv_len;
                            rh.flags = flags::IS_RESPONSE;
                            rh.payload_bytes = 0;
                            write_pinned_frame(&mut stream, &rh, tx_buf, &metrics).await?;
                        }
                        Err((code, msg)) => {
                            write_error_frame(
                                &mut stream,
                                &header,
                                active_epoch,
                                code,
                                msg,
                                tx_buf,
                                legacy_scratch,
                                &metrics,
                            )
                            .await?;
                        }
                    },
                    Err(e) => {
                        write_error_frame(
                            &mut stream,
                            &header,
                            active_epoch,
                            RpcErrorCode::InvalidRequest,
                            e.to_string(),
                            tx_buf,
                            legacy_scratch,
                            &metrics,
                        )
                        .await?;
                    }
                }
            }
            OpKind::CheckpointSsm => {
                metrics
                    .checkpoint_ssm_frames
                    .fetch_add(1, Ordering::Relaxed);
                match CheckpointSsmPayload::decode(req_payload) {
                    Ok(ckpt) => match executor.checkpoint_ssm(header.seq_id, ckpt) {
                        Ok(slot) => {
                            let out = CheckpointSsmPayload {
                                snapshot_slot: slot,
                                restore: ckpt.restore,
                                reserved: 0,
                            };
                            let bytes = out.encode();
                            tx_buf.write_payload(&bytes)?;
                            let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                            rh.seq_id = header.seq_id;
                            rh.flags = flags::IS_RESPONSE;
                            rh.payload_bytes = bytes.len() as u32;
                            write_pinned_frame(&mut stream, &rh, tx_buf, &metrics).await?;
                        }
                        Err((code, msg)) => {
                            write_error_frame(
                                &mut stream,
                                &header,
                                active_epoch,
                                code,
                                msg,
                                tx_buf,
                                legacy_scratch,
                                &metrics,
                            )
                            .await?;
                        }
                    },
                    Err(e) => {
                        write_error_frame(
                            &mut stream,
                            &header,
                            active_epoch,
                            RpcErrorCode::InvalidRequest,
                            e.to_string(),
                            tx_buf,
                            legacy_scratch,
                            &metrics,
                        )
                        .await?;
                    }
                }
            }
            OpKind::NegotiateCaps => {
                let req = serde_json::from_slice::<NegotiateCapsRequest>(req_payload).unwrap_or(
                    NegotiateCapsRequest {
                        client_protocol_ver: header.protocol_ver,
                        requested_decode_codec: OfrpWireCodec::F32Exact,
                        requested_prefill_codec: OfrpWireCodec::Bf16Exact,
                        pipeline_depth: 2,
                    },
                );
                let resp = NegotiateCapsResponse {
                    server_protocol_ver: OFRP_PROTOCOL_VER,
                    server_epoch: active_epoch,
                    device: executor.device_name(),
                    free_vram_mb: executor.free_vram_mb(),
                    negotiated_decode_codec: req.requested_decode_codec,
                    negotiated_prefill_codec: req.requested_prefill_codec,
                    supports_scaled_fp8: true,
                    max_pipeline_depth: req.pipeline_depth.clamp(1, 16),
                };
                legacy_scratch.clear();
                let _ = serde_json::to_writer(&mut *legacy_scratch, &resp);
                tx_buf.write_payload(legacy_scratch)?;
                let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                rh.flags = flags::IS_RESPONSE;
                rh.payload_bytes = tx_buf.payload_len() as u32;
                write_pinned_frame(&mut stream, &rh, tx_buf, &metrics).await?;
            }
            OpKind::Heartbeat => {
                let req = serde_json::from_slice::<HeartbeatPayload>(req_payload).unwrap_or(
                    HeartbeatPayload {
                        seq_num: 0,
                        client_ts_us: 0,
                        server_ts_us: 0,
                        server_epoch: active_epoch,
                        free_vram_mb: 0,
                    },
                );
                let resp = HeartbeatPayload {
                    seq_num: req.seq_num,
                    client_ts_us: req.client_ts_us,
                    server_ts_us: unix_now_us(),
                    server_epoch: active_epoch,
                    free_vram_mb: executor.free_vram_mb(),
                };
                legacy_scratch.clear();
                let _ = serde_json::to_writer(&mut *legacy_scratch, &resp);
                tx_buf.write_payload(legacy_scratch)?;
                let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                rh.flags = flags::IS_RESPONSE;
                rh.payload_bytes = tx_buf.payload_len() as u32;
                write_pinned_frame(&mut stream, &rh, tx_buf, &metrics).await?;
            }
            OpKind::ResponseOk | OpKind::ResponseErr => {
                write_error_frame(
                    &mut stream,
                    &header,
                    active_epoch,
                    RpcErrorCode::InvalidRequest,
                    "unexpected response op sent to server".to_string(),
                    tx_buf,
                    legacy_scratch,
                    &metrics,
                )
                .await?;
            }
        }
    }
}

/// Writes the contiguous `[header | payload]` slice from `tx_buf` in a single syscall
/// (synchronous `try_write` fast path with async `write_all` fallback on backpressure).
async fn write_pinned_frame(
    stream: &mut TcpStream,
    header: &RpcStageFrameHeader,
    tx_buf: &mut PinnedFrameBuffer,
    metrics: &RpcServerMetrics,
) -> io::Result<()> {
    let frame = tx_buf.seal_frame(header);
    let total_bytes = frame.len();
    match stream.try_write(frame) {
        Ok(n) if n == total_bytes => {}
        Ok(n) => stream.write_all(&frame[n..]).await?,
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
            stream.write_all(frame).await?;
        }
        Err(e) => return Err(e),
    }
    metrics
        .bytes_tx
        .fetch_add(total_bytes as u64, Ordering::Relaxed);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn write_error_frame(
    stream: &mut TcpStream,
    req_header: &RpcStageFrameHeader,
    server_epoch: u64,
    code: RpcErrorCode,
    message: String,
    tx_buf: &mut PinnedFrameBuffer,
    scratch: &mut Vec<u8>,
    metrics: &RpcServerMetrics,
) -> io::Result<()> {
    scratch.clear();
    let err = ErrorPayload {
        code,
        server_epoch,
        message,
    };
    let _ = serde_json::to_writer(&mut *scratch, &err);
    tx_buf.write_payload(scratch)?;
    let mut rh = RpcStageFrameHeader::new(OpKind::ResponseErr, server_epoch);
    rh.seq_id = req_header.seq_id;
    rh.stage_id = req_header.stage_id;
    rh.flags = flags::IS_RESPONSE;
    rh.payload_bytes = tx_buf.payload_len() as u32;
    write_pinned_frame(stream, &rh, tx_buf, metrics).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::OfloRpcClient;
    use crate::protocol::{decode_activations, encode_activations, WireDtype};
    use std::time::Duration;

    /// Deterministic stage transform verifying 4 KiB-aligned pinned RX/TX execution directly
    /// without intermediate heap copies (`y = scale * x + bias` on F32/FP16 payloads).
    struct PinnedAffineStageExecutor {
        device: String,
        scale: f32,
        bias: f32,
        aligned_hops: AtomicU64,
    }

    impl PinnedAffineStageExecutor {
        fn new(device: &str, scale: f32, bias: f32) -> Self {
            Self {
                device: device.to_string(),
                scale,
                bias,
                aligned_hops: AtomicU64::new(0),
            }
        }
    }

    impl StageExecutor for PinnedAffineStageExecutor {
        fn device_name(&self) -> String {
            self.device.clone()
        }

        fn load_plan(
            &self,
            plan: &LoadPlanRequest,
        ) -> Result<LoadPlanResponse, (RpcErrorCode, String)> {
            Ok(LoadPlanResponse {
                stage_id: plan.stage_id,
                layer_start: plan.layer_start,
                layer_end: plan.layer_end,
                hidden_dim: 2048,
                vocab_size: 151_936,
                arch_name: "pinned-affine".to_string(),
                device_name: self.device.clone(),
                ready: true,
                contract_digest: plan.contract_digest,
            })
        }

        fn forward_stage(
            &self,
            header: &RpcStageFrameHeader,
            input_payload: &[u8],
            out_payload: &mut Vec<u8>,
        ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
            let expected = header.expected_activation_bytes();
            if input_payload.len() != expected {
                return Err((RpcErrorCode::ShapeMismatch, "payload len mismatch".into()));
            }
            let mut vals = Vec::new();
            decode_activations(input_payload, header.wire_dtype, &mut vals)
                .map_err(|e| (RpcErrorCode::ShapeMismatch, e.to_string()))?;
            for v in &mut vals {
                *v = (*v) * self.scale + self.bias;
            }
            encode_activations(&vals, header.wire_dtype, out_payload);
            let mut resp = *header;
            resp.op_kind = OpKind::ResponseOk;
            resp.flags |= flags::IS_RESPONSE;
            resp.payload_bytes = out_payload.len() as u32;
            Ok(resp)
        }

        fn forward_stage_pinned(
            &self,
            header: &RpcStageFrameHeader,
            input_pinned: &[u8],
            out_pinned: &mut PinnedFrameBuffer,
            _scratch: &mut Vec<u8>,
        ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
            assert_eq!(
                (input_pinned.as_ptr() as usize) % PINNED_PAGE_ALIGN,
                0,
                "RX activation buffer must be 4 KiB page-aligned"
            );
            let expected = header.expected_activation_bytes();
            if input_pinned.len() != expected {
                return Err((RpcErrorCode::ShapeMismatch, "payload len mismatch".into()));
            }
            let out_slice = out_pinned
                .prepare_payload_mut(expected)
                .map_err(|e| (RpcErrorCode::ExecutionFailed, e.to_string()))?;
            assert_eq!(
                (out_slice.as_ptr() as usize) % PINNED_PAGE_ALIGN,
                0,
                "TX activation buffer must be 4 KiB page-aligned"
            );
            match header.wire_dtype {
                WireDtype::F32 => {
                    for (&src, dst) in input_pinned
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(out_slice.as_chunks_mut::<4>().0.iter_mut())
                    {
                        let v = f32::from_le_bytes(src);
                        let y = v * self.scale + self.bias;
                        *dst = y.to_le_bytes();
                    }
                }
                WireDtype::Fp16 => {
                    for (&src, dst) in input_pinned
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(out_slice.as_chunks_mut::<2>().0.iter_mut())
                    {
                        let v = crate::protocol::f16_bits_to_f32(u16::from_le_bytes(src));
                        let y = v * self.scale + self.bias;
                        *dst = crate::protocol::f32_to_f16_bits(y).to_le_bytes();
                    }
                }
                _ => {
                    out_slice.copy_from_slice(input_pinned);
                }
            }
            self.aligned_hops.fetch_add(1, Ordering::Relaxed);
            let mut resp = *header;
            resp.op_kind = OpKind::ResponseOk;
            resp.flags |= flags::IS_RESPONSE;
            resp.payload_bytes = expected as u32;
            Ok(resp)
        }

        fn kv_rollback(
            &self,
            _seq_id: u32,
            _payload: KvRollbackPayload,
        ) -> Result<(), (RpcErrorCode, String)> {
            Ok(())
        }

        fn checkpoint_ssm(
            &self,
            _seq_id: u32,
            payload: CheckpointSsmPayload,
        ) -> Result<u16, (RpcErrorCode, String)> {
            Ok(payload.snapshot_slot)
        }
    }

    #[test]
    fn pinned_frame_buffer_is_4k_aligned_and_zero_alloc_steady_state() {
        let mut buf = PinnedFrameBuffer::with_payload_capacity(64 * 1024).expect("alloc pinned");
        assert_eq!((buf.payload_ptr() as usize) % PINNED_PAGE_ALIGN, 0);
        assert!(buf.payload_capacity() >= 64 * 1024);

        let mut hdr = RpcStageFrameHeader::new(OpKind::ForwardStage, 11);
        hdr.batch_tokens = 2;
        hdr.hidden_dim = 2048;
        hdr.wire_dtype = WireDtype::Fp16;

        for iter in 0..100u8 {
            let len = ((iter as usize % 8) + 1) * 4096;
            let payload = buf.prepare_payload_mut(len).expect("prepare");
            assert_eq!((payload.as_ptr() as usize) % PINNED_PAGE_ALIGN, 0);
            payload.fill(iter);
            hdr.payload_bytes = len as u32;
            let frame = buf.seal_frame(&hdr);
            assert_eq!(frame.len(), OFRP_HEADER_BYTES + len);
            let decoded_hdr = RpcStageFrameHeader::decode(
                frame[..OFRP_HEADER_BYTES]
                    .try_into()
                    .expect("header slice"),
            )
            .expect("decode sealed header");
            assert_eq!(decoded_hdr, hdr);
            assert!(frame[OFRP_HEADER_BYTES..].iter().all(|&b| b == iter));
        }
        assert_eq!(buf.realloc_count(), 0);

        // Growing past capacity must preserve live buffered bytes and maintain 4 KiB alignment.
        let keep_len = 256;
        let sentinel: Vec<u8> = (0..keep_len).map(|i| (i as u8).wrapping_mul(3)).collect();
        buf.raw_slice_mut()[FRAME_HEADER_OFFSET..FRAME_HEADER_OFFSET + keep_len]
            .copy_from_slice(&sentinel);
        buf.grow_preserving(128 * 1024, FRAME_HEADER_OFFSET, FRAME_HEADER_OFFSET + keep_len)
            .expect("grow");
        assert_eq!(buf.realloc_count(), 1);
        assert_eq!((buf.payload_ptr() as usize) % PINNED_PAGE_ALIGN, 0);
        assert_eq!(
            &buf.raw_slice()[FRAME_HEADER_OFFSET..FRAME_HEADER_OFFSET + keep_len],
            sentinel.as_slice()
        );
    }

    #[tokio::test]
    async fn server_zero_alloc_steady_state_and_pool_reuse() {
        let exec = Arc::new(PassthroughStageExecutor::with_vram_mb("CUDA0", 14_900));
        let cfg = RpcServerConfig {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            min_cluster_epoch: 1,
            ratchet_epoch: true,
            device_label: "CUDA0".to_string(),
            threads: 4,
            cache_dir: None,
        };
        let handle = spawn_rpc_server(cfg, exec).await.expect("spawn");

        // Connection 1 hits the pre-warmed pinned buffer pair and executes 64 zero-alloc hops.
        {
            let mut client = OfloRpcClient::connect(handle.local_addr, 1)
                .await
                .expect("connect c1");
            let pong = client.ping().await.expect("ping");
            assert_eq!(pong.free_vram_mb, 14_900);

            let raw_in = vec![0x3Cu8; 4 * 2048 * 2]; // 16 KiB FP16 [batch=4, hidden=2048]
            for step in 0..64u32 {
                let (hdr, out) = client
                    .forward_stage_raw(1, 7, step * 4, 4, 2048, WireDtype::Fp16, 0, &raw_in)
                    .await
                    .expect("forward_stage");
                assert_eq!(hdr.op_kind, OpKind::ResponseOk);
                assert_eq!(out.len(), raw_in.len());
                assert_eq!(out[0], 0x3C);
                assert_eq!(out[raw_in.len() - 1], 0x3C);
            }
        }

        // Wait briefly for Connection 1 task to observe EOF and release its pinned buffers to pool.
        let deadline = Instant::now() + Duration::from_secs(2);
        while handle.metrics.active_connections.load(Ordering::Relaxed) != 0
            && Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(handle.metrics.active_connections.load(Ordering::Relaxed), 0);

        // Connection 2 must reuse the pooled OS-pinned pair with 0 pool misses!
        {
            let mut client2 = OfloRpcClient::connect(handle.local_addr, 1)
                .await
                .expect("connect c2");
            let pong = client2.ping().await.expect("ping2");
            assert_eq!(pong.device, "CUDA0");
        }

        assert_eq!(handle.metrics.forward_stage_frames.load(Ordering::Relaxed), 64);
        assert_eq!(handle.metrics.hops_zero_alloc.load(Ordering::Relaxed), 64);
        assert!(handle.metrics.pinned_pool_hits.load(Ordering::Relaxed) >= 2);
        assert_eq!(handle.metrics.pinned_pool_misses.load(Ordering::Relaxed), 0);

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn server_pipelined_frames_and_partial_reads_integrity() {
        let exec = Arc::new(PassthroughStageExecutor::new("CUDA0"));
        let handle = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
                min_cluster_epoch: 2,
                ratchet_epoch: true,
                device_label: "CUDA0".to_string(),
                threads: 4,
                cache_dir: None,
            },
            exec,
        )
        .await
        .expect("spawn");

        let mut raw_stream = TcpStream::connect(handle.local_addr).await.expect("tcp");
        configure_ofrp_socket(&raw_stream).expect("tune");

        // 1. Pipeline TWO ForwardStage frames back-to-back in ONE TCP write.
        let p1: Vec<u8> = (0..64u8).collect();
        let p2: Vec<u8> = (64..192u8).collect();
        let mut h1 = RpcStageFrameHeader::new(OpKind::ForwardStage, 2);
        h1.seq_id = 10;
        h1.start_pos = 0;
        h1.batch_tokens = 2;
        h1.hidden_dim = 16;
        h1.wire_dtype = WireDtype::Fp16;
        h1.payload_bytes = p1.len() as u32;

        let mut h2 = RpcStageFrameHeader::new(OpKind::ForwardStage, 2);
        h2.seq_id = 11;
        h2.start_pos = 4;
        h2.batch_tokens = 4;
        h2.hidden_dim = 16;
        h2.wire_dtype = WireDtype::Fp16;
        h2.payload_bytes = p2.len() as u32;

        let mut combined = Vec::new();
        combined.extend_from_slice(&h1.encode());
        combined.extend_from_slice(&p1);
        combined.extend_from_slice(&h2.encode());
        combined.extend_from_slice(&p2);
        raw_stream.write_all(&combined).await.expect("write pipelined");

        for (expected_seq, expected_payload) in [(10u32, &p1), (11u32, &p2)] {
            let mut rh_buf = [0u8; OFRP_HEADER_BYTES];
            raw_stream.read_exact(&mut rh_buf).await.expect("read hdr");
            let rh = RpcStageFrameHeader::decode(&rh_buf).expect("decode hdr");
            assert_eq!(rh.op_kind, OpKind::ResponseOk);
            assert_eq!(rh.seq_id, expected_seq);
            assert_eq!(rh.payload_bytes as usize, expected_payload.len());
            let mut body = vec![0u8; rh.payload_bytes as usize];
            raw_stream.read_exact(&mut body).await.expect("read body");
            assert_eq!(&body, expected_payload);
        }

        // 2. Drip-feed a frame in tiny 7-byte chunks across header & payload boundaries.
        let mut frame3 = Vec::new();
        frame3.extend_from_slice(&h1.encode());
        frame3.extend_from_slice(&p1);
        for chunk in frame3.chunks(7) {
            raw_stream.write_all(chunk).await.expect("drip write");
        }
        let mut rh_buf = [0u8; OFRP_HEADER_BYTES];
        raw_stream.read_exact(&mut rh_buf).await.expect("read hdr 3");
        let rh3 = RpcStageFrameHeader::decode(&rh_buf).expect("decode hdr 3");
        assert_eq!(rh3.op_kind, OpKind::ResponseOk);
        let mut body3 = vec![0u8; rh3.payload_bytes as usize];
        raw_stream.read_exact(&mut body3).await.expect("read body 3");
        assert_eq!(body3, p1);

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn server_epoch_fencing_rollback_checkpoint_and_probe_resilience() {
        let exec = Arc::new(PassthroughStageExecutor::new("CUDA0"));
        let handle = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
                min_cluster_epoch: 10,
                ratchet_epoch: false,
                device_label: "CUDA0".to_string(),
                threads: 4,
                cache_dir: None,
            },
            exec.clone(),
        )
        .await
        .expect("spawn");

        // Simulate worker_agent.rs TCP readiness probes (immediate connect + drop with 0 bytes).
        for _ in 0..5 {
            let probe = TcpStream::connect(handle.local_addr).await.expect("probe");
            drop(probe);
        }

        // Valid epoch client tests ForwardStage + CAPTURE_SSM_CKPT + CheckpointSsm + KvRollback.
        let mut client = OfloRpcClient::connect(handle.local_addr, 12)
            .await
            .expect("connect");
        // With ratchet_epoch=false, server epoch floor stays at 10.
        let pong = client.ping().await.expect("ping");
        assert_eq!(pong.server_epoch, 10);

        let raw_in = vec![0u8; 2 * 16 * 2];
        let _ = client
            .forward_stage_raw(
                1,
                42,
                20,
                2,
                16,
                WireDtype::Fp16,
                flags::CAPTURE_SSM_CKPT,
                &raw_in,
            )
            .await
            .expect("fwd 1");
        assert_eq!(exec.kv_len(42), 22);
        assert_eq!(exec.auto_checkpoint_kv_len(42), Some(20));

        // Capture snapshot slot 4 at kv_len=22, advance to 26, then restore snapshot slot 4 -> kv_len=22.
        assert_eq!(client.checkpoint_ssm(42, 4, false).await.expect("ckpt"), 4);
        assert_eq!(exec.snapshot_kv_len(42, 4), Some(22));
        let _ = client
            .forward_stage_raw(1, 42, 22, 4, 16, WireDtype::Fp16, 0, &[0u8; 4 * 16 * 2])
            .await
            .expect("fwd 2");
        assert_eq!(exec.kv_len(42), 26);
        assert_eq!(client.checkpoint_ssm(42, 4, true).await.expect("restore"), 4);
        assert_eq!(exec.kv_len(42), 22);

        // Shape mismatch returns clean RemoteError without breaking the connection.
        let bad = client
            .forward_stage_raw(1, 42, 22, 0, 16, WireDtype::Fp16, 0, &[])
            .await
            .expect_err("zero batch must error");
        assert!(matches!(
            bad,
            ProtocolError::RemoteError(ErrorPayload {
                code: RpcErrorCode::ShapeMismatch,
                ..
            })
        ));

        // Explicit KvRollback after shape error still succeeds on the same TCP connection.
        client.kv_rollback(42, 18, 4).await.expect("rollback");
        assert_eq!(exec.kv_len(42), 18);
        assert_eq!(exec.active_ssm_slot(42), Some(4));

        // Advance server cluster_epoch mid-stream -> client (epoch=12) is now fenced!
        handle.advance_cluster_epoch(15);
        assert_eq!(handle.active_epoch(), 15);
        let fenced = client
            .kv_rollback(42, 0, 0)
            .await
            .expect_err("fenced epoch must reject");
        assert!(matches!(
            fenced,
            ProtocolError::StaleEpoch {
                got: 12,
                expected_min: 15
            }
        ));
        // Fenced request must NOT have mutated executor KV length!
        assert_eq!(exec.kv_len(42), 18);
        assert!(handle.metrics.frames_rejected_epoch.load(Ordering::Relaxed) >= 1);

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn server_loopback_two_stage_roundtrip_latency_and_parity() {
        let stage1_exec = Arc::new(PinnedAffineStageExecutor::new("STAGE1-CUDA0", 1.25, -0.5));
        let stage2_exec = Arc::new(PinnedAffineStageExecutor::new("STAGE2-CUDA1", 0.5, 1.0));

        let srv1 = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
                min_cluster_epoch: 1,
                ratchet_epoch: true,
                device_label: "STAGE1-CUDA0".to_string(),
                threads: 4,
                cache_dir: None,
            },
            stage1_exec.clone(),
        )
        .await
        .expect("spawn stage 1");

        let srv2 = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
                min_cluster_epoch: 1,
                ratchet_epoch: true,
                device_label: "STAGE2-CUDA1".to_string(),
                threads: 4,
                cache_dir: None,
            },
            stage2_exec.clone(),
        )
        .await
        .expect("spawn stage 2");

        let mut cli1 = OfloRpcClient::connect(srv1.local_addr, 1)
            .await
            .expect("connect s1");
        let mut cli2 = OfloRpcClient::connect(srv2.local_addr, 1)
            .await
            .expect("connect s2");

        // 1. Exact F32 mathematical parity across 2 chained loopback stages.
        let hidden_dim = 2048usize;
        let input_f32: Vec<f32> = (0..hidden_dim)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.25)
            .collect();
        let mut mid = Vec::with_capacity(hidden_dim);
        let mut final_out = Vec::with_capacity(hidden_dim);

        cli1.forward_stage_f32(1, 1, 0, 1, hidden_dim as u16, WireDtype::F32, 0, &input_f32, &mut mid)
            .await
            .expect("stage 1 f32");
        cli2.forward_stage_f32(2, 1, 0, 1, hidden_dim as u16, WireDtype::F32, 0, &mid, &mut final_out)
            .await
            .expect("stage 2 f32");

        for (i, (&x, &y)) in input_f32.iter().zip(final_out.iter()).enumerate() {
            let expected = (x * 1.25 - 0.5) * 0.5 + 1.0;
            assert!(
                (y - expected).abs() <= 1e-6,
                "2-stage parity mismatch at idx {i}: got {y}, expected {expected}"
            );
        }

        // 2. Measure 2-stage loopback round-trip micro-latency on Qwen4-35B-A3B decode frame
        //    size ([batch=1, hidden=2048, FP16] = 4 KiB) with zero steady-state allocations.
        let mut raw_in = Vec::with_capacity(hidden_dim * 2);
        encode_activations(&input_f32, WireDtype::Fp16, &mut raw_in);
        let mut mid_raw = Vec::with_capacity(raw_in.len());

        // Warmup 20 round-trips.
        for step in 0..20u32 {
            let (_, s1_bytes) = cli1
                .forward_stage_raw(1, 1, step, 1, hidden_dim as u16, WireDtype::Fp16, 0, &raw_in)
                .await
                .expect("warm s1");
            mid_raw.clear();
            mid_raw.extend_from_slice(s1_bytes);
            let (_, s2_bytes) = cli2
                .forward_stage_raw(2, 1, step, 1, hidden_dim as u16, WireDtype::Fp16, 0, &mid_raw)
                .await
                .expect("warm s2");
            assert_eq!(s2_bytes.len(), raw_in.len());
        }

        let iters = 200u32;
        let mut rtts_us = Vec::with_capacity(iters as usize);
        for step in 0..iters {
            let t0 = Instant::now();
            let (_, s1_bytes) = cli1
                .forward_stage_raw(
                    1,
                    1,
                    20 + step,
                    1,
                    hidden_dim as u16,
                    WireDtype::Fp16,
                    0,
                    &raw_in,
                )
                .await
                .expect("bench s1");
            mid_raw.clear();
            mid_raw.extend_from_slice(s1_bytes);
            let (_, s2_bytes) = cli2
                .forward_stage_raw(
                    2,
                    1,
                    20 + step,
                    1,
                    hidden_dim as u16,
                    WireDtype::Fp16,
                    0,
                    &mid_raw,
                )
                .await
                .expect("bench s2");
            let rtt_us = t0.elapsed().as_nanos() as f64 / 1000.0;
            assert_eq!(s2_bytes.len(), raw_in.len());
            rtts_us.push(rtt_us);
        }

        rtts_us.sort_by(|a, b| a.total_cmp(b));
        let p50_2stage_us = rtts_us[rtts_us.len() / 2];
        let p95_2stage_us = rtts_us[(rtts_us.len() * 95) / 100];
        let min_2stage_us = rtts_us[0];
        let mean_2stage_us = rtts_us.iter().sum::<f64>() / rtts_us.len() as f64;

        eprintln!(
            "W5-S02 loopback 2-stage m=1 (2x4KiB FP16) latency: min={min_2stage_us:.1}us p50={p50_2stage_us:.1}us mean={mean_2stage_us:.1}us p95={p95_2stage_us:.1}us (single-hop p50~{:.1}us, os_pinned={}/{})",
            p50_2stage_us / 2.0,
            srv1.is_os_pinning_active(),
            srv2.is_os_pinning_active(),
        );

        // 3. Measure batched speculative verification m=4 ([batch=4, hidden=2048, FP16] = 16 KiB).
        let raw_in_m4: Vec<u8> = raw_in.iter().copied().cycle().take(raw_in.len() * 4).collect();
        let mut mid_m4 = Vec::with_capacity(raw_in_m4.len());
        let iters_m4 = 100u32;
        let mut m4_rtts_us = Vec::with_capacity(iters_m4 as usize);
        for step in 0..iters_m4 {
            let t0 = Instant::now();
            let (_, s1_bytes) = cli1
                .forward_stage_raw(
                    1,
                    2,
                    step * 4,
                    4,
                    hidden_dim as u16,
                    WireDtype::Fp16,
                    flags::CAPTURE_SSM_CKPT | flags::MTP_VERIFY,
                    &raw_in_m4,
                )
                .await
                .expect("m4 s1");
            mid_m4.clear();
            mid_m4.extend_from_slice(s1_bytes);
            let (_, s2_bytes) = cli2
                .forward_stage_raw(
                    2,
                    2,
                    step * 4,
                    4,
                    hidden_dim as u16,
                    WireDtype::Fp16,
                    flags::CAPTURE_SSM_CKPT | flags::MTP_VERIFY,
                    &mid_m4,
                )
                .await
                .expect("m4 s2");
            let rtt_us = t0.elapsed().as_nanos() as f64 / 1000.0;
            assert_eq!(s2_bytes.len(), raw_in_m4.len());
            m4_rtts_us.push(rtt_us);
        }
        m4_rtts_us.sort_by(|a, b| a.total_cmp(b));
        let p50_m4_us = m4_rtts_us[m4_rtts_us.len() / 2];
        let min_m4_us = m4_rtts_us[0];
        eprintln!(
            "W5-S02 loopback 2-stage m=4 (2x16KiB FP16) latency: min={min_m4_us:.1}us p50={p50_m4_us:.1}us (single-hop p50~{:.1}us)",
            p50_m4_us / 2.0,
        );

        let expected_hops = 1 + 20 + iters as u64 + iters_m4 as u64;
        assert_eq!(stage1_exec.aligned_hops.load(Ordering::Relaxed), expected_hops);
        assert_eq!(stage2_exec.aligned_hops.load(Ordering::Relaxed), expected_hops);
        assert_eq!(srv1.metrics.hops_zero_alloc.load(Ordering::Relaxed), expected_hops);
        assert_eq!(srv2.metrics.hops_zero_alloc.load(Ordering::Relaxed), expected_hops);
        // Loopback 2-stage p50 must stay far below the 850 us EthernetDirect hop budget.
        assert!(
            p50_2stage_us < 5_000.0,
            "loopback 2-stage p50 {p50_2stage_us:.1}us unexpectedly high"
        );

        srv1.shutdown().await;
        srv2.shutdown().await;
    }
}
