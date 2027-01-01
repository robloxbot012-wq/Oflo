//! Zero-allocation fixed-address pooled Windows `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`
//! DirectIO ring (QD=16..32, persistent `OVERLAPPED` slots + reusable Win32 event pool, zero
//! per-read `CreateEventW`/`CloseHandle`), 4 KiB page-aligned `AlignedIoBuffer` & reusable
//! `AlignedIoBufferPool`, and unified `NvmeDirectReader` facade selecting Win11 `IoRing` with
//! `OVERLAPPED` fallback for pre-Win11-22H2 LAN peers.

use crate::nvme_ioring::{self, IoRingDirectIoReader};
use crate::BwError;
use oflo_tensor::{align_up_4k, DirectIoSpan, TensorFileSpan, SECTOR_SIZE_4K};
use std::ops::{Deref, DerefMut};
use std::path::Path;
#[cfg(windows)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Recommended queue depth for pre-Win11-22H2 pooled `OVERLAPPED` DirectIO ring.
pub const DEFAULT_OVERLAPPED_QD: usize = 32;
/// Minimum recommended ring queue depth for saturated NVMe throughput.
pub const MIN_OVERLAPPED_RING_QD: usize = 16;
/// Hard Win32 `WaitForMultipleObjects` (`MAXIMUM_WAIT_OBJECTS`) upper bound.
pub const MAX_OVERLAPPED_RING_QD: usize = 64;

/// 4 KiB page-aligned buffer suitable for `FILE_FLAG_NO_BUFFERING` and Win11 `IoRing`.
pub struct AlignedIoBuffer {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for AlignedIoBuffer {}
unsafe impl Sync for AlignedIoBuffer {}

#[cfg(windows)]
mod win_mem {
    use std::ffi::c_void;

    pub const MEM_COMMIT: u32 = 0x0000_1000;
    pub const MEM_RESERVE: u32 = 0x0000_2000;
    pub const MEM_RELEASE: u32 = 0x0000_8000;
    pub const PAGE_READWRITE: u32 = 0x04;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn VirtualAlloc(
            lpAddress: *mut c_void,
            dwSize: usize,
            flAllocationType: u32,
            flProtect: u32,
        ) -> *mut c_void;
        pub fn VirtualFree(lpAddress: *mut c_void, dwSize: usize, dwFreeType: u32) -> i32;
    }
}

impl AlignedIoBuffer {
    /// Allocates a zero-initialized 4 KiB-aligned buffer rounded up to a 4 KiB multiple.
    pub fn alloc_4k(min_bytes: usize) -> Result<Self, BwError> {
        let aligned = align_up_4k(min_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
        #[cfg(windows)]
        {
            let ptr = unsafe {
                win_mem::VirtualAlloc(
                    std::ptr::null_mut(),
                    aligned,
                    win_mem::MEM_COMMIT | win_mem::MEM_RESERVE,
                    win_mem::PAGE_READWRITE,
                )
            };
            if ptr.is_null() {
                return Err(BwError::Io(std::io::Error::last_os_error()));
            }
            debug_assert!((ptr as usize).is_multiple_of(SECTOR_SIZE_4K as usize));
            Ok(Self {
                ptr: ptr as *mut u8,
                len: aligned,
            })
        }
        #[cfg(not(windows))]
        {
            let layout = std::alloc::Layout::from_size_align(aligned, SECTOR_SIZE_4K as usize)
                .map_err(|e| BwError::DirectIo(e.to_string()))?;
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
            if ptr.is_null() {
                return Err(BwError::DirectIo(format!(
                    "alloc_zeroed failed for {aligned} bytes"
                )));
            }
            Ok(Self { ptr, len: aligned })
        }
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
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedIoBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            #[cfg(windows)]
            unsafe {
                let _ = win_mem::VirtualFree(
                    self.ptr as *mut std::ffi::c_void,
                    0,
                    win_mem::MEM_RELEASE,
                );
            }
            #[cfg(not(windows))]
            unsafe {
                if let Ok(layout) =
                    std::alloc::Layout::from_size_align(self.len, SECTOR_SIZE_4K as usize)
                {
                    std::alloc::dealloc(self.ptr, layout);
                }
            }
            self.ptr = std::ptr::null_mut();
            self.len = 0;
        }
    }
}

/// Reusable fixed-capacity pool of 4 KiB-aligned DirectIO buffers avoiding steady-state
/// `VirtualAlloc`/`VirtualFree` syscalls on repeated logical or batched NVMe reads.
pub struct AlignedIoBufferPool {
    slot_bytes: usize,
    capacity: usize,
    free: Mutex<Vec<AlignedIoBuffer>>,
}

impl AlignedIoBufferPool {
    /// Pre-allocates `count` page-aligned buffers, each at least `min_slot_bytes` (rounded to 4 KiB).
    pub fn new(count: usize, min_slot_bytes: usize) -> Result<Self, BwError> {
        let cap = count.max(1);
        let slot_bytes = align_up_4k(min_slot_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
        let mut free = Vec::with_capacity(cap);
        for _ in 0..cap {
            free.push(AlignedIoBuffer::alloc_4k(slot_bytes)?);
        }
        Ok(Self {
            slot_bytes,
            capacity: cap,
            free: Mutex::new(free),
        })
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn available(&self) -> usize {
        self.free.lock().unwrap().len()
    }

    /// Acquires a pooled buffer without allocation, returning `None` if all slots are checked out.
    pub fn try_acquire(&self) -> Option<PooledIoBuffer<'_>> {
        let buf = self.free.lock().unwrap().pop()?;
        Some(PooledIoBuffer {
            pool: self,
            buf: Some(buf),
        })
    }
}

/// RAII handle automatically returning an [`AlignedIoBuffer`] to its [`AlignedIoBufferPool`].
pub struct PooledIoBuffer<'a> {
    pool: &'a AlignedIoBufferPool,
    buf: Option<AlignedIoBuffer>,
}

impl Deref for PooledIoBuffer<'_> {
    type Target = AlignedIoBuffer;
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("pooled buffer missing")
    }
}

impl DerefMut for PooledIoBuffer<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("pooled buffer missing")
    }
}

impl Drop for PooledIoBuffer<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            if let Ok(mut guard) = self.pool.free.lock() {
                guard.push(buf);
            }
        }
    }
}

#[cfg(windows)]
mod win_overlapped {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::Mutex;

    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const INVALID_HANDLE_VALUE: isize = -1;
    const ERROR_HANDLE_EOF: u32 = 38;
    const ERROR_IO_INCOMPLETE: u32 = 996;
    const ERROR_IO_PENDING: u32 = 997;
    const INFINITE: u32 = 0xFFFF_FFFF;
    const WAIT_FAILED: u32 = 0xFFFF_FFFF;

    #[repr(C)]
    #[derive(Default)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: isize,
    }

    /// Cache-line-aligned persistent slot kept at a fixed heap address inside `Box<[OverlappedSlot]>`.
    /// Each slot owns one reusable Win32 manual-reset event created once at `open()`.
    #[repr(C, align(64))]
    struct OverlappedSlot {
        ov: Overlapped,
        event: isize,
        req_idx: usize,
        in_flight: bool,
    }

    /// Zero-allocation sliding-window ring state for up to `MAX_OVERLAPPED_RING_QD` (64) ops.
    struct OverlappedRing {
        /// Fixed-address boxed slice (never reallocated or moved for reader lifetime).
        slots: Box<[OverlappedSlot]>,
        /// Stack of available slot indices (0..queue_depth).
        free_stack: [u8; MAX_OVERLAPPED_RING_QD],
        free_len: usize,
        /// Compact parallel arrays of currently in-flight slot indices and their Win32 event handles
        /// passed directly to `WaitForMultipleObjects` with zero heap allocations.
        active_slots: [u8; MAX_OVERLAPPED_RING_QD],
        active_events: [isize; MAX_OVERLAPPED_RING_QD],
        active_len: usize,
    }

    impl OverlappedRing {
        fn new(slots: Box<[OverlappedSlot]>) -> Self {
            let qd = slots.len();
            let mut free_stack = [0u8; MAX_OVERLAPPED_RING_QD];
            for (i, entry) in free_stack.iter_mut().enumerate().take(qd) {
                *entry = (qd - 1 - i) as u8;
            }
            Self {
                slots,
                free_stack,
                free_len: qd,
                active_slots: [0u8; MAX_OVERLAPPED_RING_QD],
                active_events: [0isize; MAX_OVERLAPPED_RING_QD],
                active_len: 0,
            }
        }

        #[inline(always)]
        fn pop_free(&mut self) -> usize {
            self.free_len -= 1;
            self.free_stack[self.free_len] as usize
        }

        #[inline(always)]
        fn push_free(&mut self, slot_idx: usize) {
            self.free_stack[self.free_len] = slot_idx as u8;
            self.free_len += 1;
        }

        #[inline(always)]
        fn push_active(&mut self, slot_idx: usize) {
            let pos = self.active_len;
            self.active_slots[pos] = slot_idx as u8;
            self.active_events[pos] = self.slots[slot_idx].event;
            self.active_len = pos + 1;
        }

        #[inline(always)]
        fn swap_remove_active(&mut self, pos: usize) {
            let last = self.active_len - 1;
            if pos != last {
                self.active_slots[pos] = self.active_slots[last];
                self.active_events[pos] = self.active_events[last];
            }
            self.active_len = last;
        }

        /// Cancels and drains all currently in-flight overlapped reads before returning an error,
        /// ensuring the Windows kernel never writes into caller buffers or slot structs afterward.
        fn cancel_and_drain_all(&mut self, handle: isize) {
            while self.active_len > 0 {
                let pos = self.active_len - 1;
                let slot_idx = self.active_slots[pos] as usize;
                self.active_len = pos;
                let slot = &mut self.slots[slot_idx];
                if slot.in_flight {
                    unsafe {
                        let _ = CancelIoEx(handle, &mut slot.ov as *mut Overlapped);
                        let mut dummy = 0u32;
                        let _ =
                            GetOverlappedResult(handle, &mut slot.ov as *mut Overlapped, &mut dummy, 1);
                    }
                    slot.in_flight = false;
                }
                self.push_free(slot_idx);
            }
        }
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *const c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: isize,
        ) -> isize;
        fn CreateEventW(
            lpEventAttributes: *const c_void,
            bManualReset: i32,
            bInitialState: i32,
            lpName: *const u16,
        ) -> isize;
        fn ResetEvent(hEvent: isize) -> i32;
        fn ReadFile(
            hFile: isize,
            lpBuffer: *mut c_void,
            nNumberOfBytesToRead: u32,
            lpNumberOfBytesRead: *mut u32,
            lpOverlapped: *mut Overlapped,
        ) -> i32;
        fn GetOverlappedResult(
            hFile: isize,
            lpOverlapped: *mut Overlapped,
            lpNumberOfBytesTransferred: *mut u32,
            bWait: i32,
        ) -> i32;
        fn WaitForMultipleObjects(
            nCount: u32,
            lpHandles: *const isize,
            bWaitAll: i32,
            dwMilliseconds: u32,
        ) -> u32;
        fn CancelIoEx(hFile: isize, lpOverlapped: *mut Overlapped) -> i32;
        fn GetFileSizeEx(hFile: isize, lpFileSize: *mut i64) -> i32;
        fn GetLastError() -> u32;
        fn CloseHandle(hObject: isize) -> i32;
    }

    /// Zero-allocation fixed-address pooled `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`
    /// DirectIO sliding-window ring (`QD=16..32` recommended, up to `64`).
    pub struct OverlappedDirectIoReader {
        handle: isize,
        file_len: u64,
        queue_depth: usize,
        ring: Mutex<Box<OverlappedRing>>,
        events_created: AtomicU64,
        peak_in_flight: AtomicUsize,
        bytes_read: AtomicU64,
        ops_completed: AtomicU64,
    }

    unsafe impl Send for OverlappedDirectIoReader {}
    unsafe impl Sync for OverlappedDirectIoReader {}

    impl Drop for OverlappedDirectIoReader {
        fn drop(&mut self) {
            if let Ok(mut ring) = self.ring.lock() {
                if self.handle != 0 && self.handle != INVALID_HANDLE_VALUE {
                    ring.cancel_and_drain_all(self.handle);
                }
                for slot in ring.slots.iter_mut() {
                    if slot.event != 0 {
                        let _ = unsafe { CloseHandle(slot.event) };
                        slot.event = 0;
                        slot.ov.h_event = 0;
                    }
                }
            }
            if self.handle != 0 && self.handle != INVALID_HANDLE_VALUE {
                let _ = unsafe { CloseHandle(self.handle) };
                self.handle = INVALID_HANDLE_VALUE;
            }
        }
    }

    impl OverlappedDirectIoReader {
        /// Opens `path` with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` and pre-allocates
        /// `queue_depth` fixed-address `OVERLAPPED` slots + persistent Win32 manual-reset events.
        /// Passing `queue_depth == 0` selects [`DEFAULT_OVERLAPPED_QD`] (`32`).
        pub fn open(path: &Path, queue_depth: usize) -> Result<Self, BwError> {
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

            let qd = if queue_depth == 0 {
                DEFAULT_OVERLAPPED_QD
            } else {
                queue_depth.clamp(1, MAX_OVERLAPPED_RING_QD)
            };

            let mut slots_vec: Vec<OverlappedSlot> = Vec::with_capacity(qd);
            for _ in 0..qd {
                let ev = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
                if ev == 0 {
                    let err = std::io::Error::last_os_error();
                    for prev in slots_vec {
                        let _ = unsafe { CloseHandle(prev.event) };
                    }
                    let _ = unsafe { CloseHandle(handle) };
                    return Err(BwError::Io(err));
                }
                slots_vec.push(OverlappedSlot {
                    ov: Overlapped {
                        internal: 0,
                        internal_high: 0,
                        offset: 0,
                        offset_high: 0,
                        h_event: ev,
                    },
                    event: ev,
                    req_idx: 0,
                    in_flight: false,
                });
            }

            let slots = slots_vec.into_boxed_slice();
            let ring = Box::new(OverlappedRing::new(slots));

            Ok(Self {
                handle,
                file_len: size_i64 as u64,
                queue_depth: qd,
                ring: Mutex::new(ring),
                events_created: AtomicU64::new(qd as u64),
                peak_in_flight: AtomicUsize::new(0),
                bytes_read: AtomicU64::new(0),
                ops_completed: AtomicU64::new(0),
            })
        }

        #[inline]
        pub fn file_len(&self) -> u64 {
            self.file_len
        }

        #[inline]
        pub fn queue_depth(&self) -> usize {
            self.queue_depth
        }

        #[inline]
        pub fn total_bytes_read(&self) -> u64 {
            self.bytes_read.load(Ordering::Relaxed)
        }

        #[inline]
        pub fn total_ops_completed(&self) -> u64 {
            self.ops_completed.load(Ordering::Relaxed)
        }

        /// Total Win32 `CreateEventW` handles ever created by this reader (always equals
        /// `queue_depth`; zero events are created or closed during reads).
        #[inline]
        pub fn events_created(&self) -> u64 {
            self.events_created.load(Ordering::Relaxed)
        }

        /// High-water mark of concurrently in-flight asynchronous NVMe reads observed in the ring.
        #[inline]
        pub fn peak_in_flight(&self) -> usize {
            self.peak_in_flight.load(Ordering::Relaxed)
        }

        /// Returns the fixed virtual memory addresses of all pooled `OVERLAPPED` structures.
        pub fn ring_overlapped_addresses(&self) -> Vec<usize> {
            let ring = self.ring.lock().unwrap();
            ring.slots
                .iter()
                .map(|s| (&s.ov as *const Overlapped) as usize)
                .collect()
        }

        /// Zero-allocation single-span DirectIO read using one persistent ring slot.
        pub fn read_span(
            &self,
            span: DirectIoSpan,
            buf: &mut AlignedIoBuffer,
        ) -> Result<usize, BwError> {
            let mut n = 0usize;
            self.read_spans_batch_into(
                std::slice::from_ref(&span),
                std::slice::from_mut(buf),
                std::slice::from_mut(&mut n),
            )?;
            Ok(n)
        }

        /// Batched sliding-window DirectIO read returning transferred byte lengths per span.
        pub fn read_spans_batch(
            &self,
            spans: &[DirectIoSpan],
            bufs: &mut [AlignedIoBuffer],
        ) -> Result<Vec<usize>, BwError> {
            let mut results = vec![0usize; spans.len()];
            self.read_spans_batch_into(spans, bufs, &mut results)?;
            Ok(results)
        }

        /// **Zero-allocation** sliding-window DirectIO ring read (`QD=16..32` saturated pipeline):
        /// reuses fixed-address `OVERLAPPED` slots and persistent Win32 events with zero heap
        /// allocations, zero `CreateEventW`, and zero `CloseHandle` on the hot path.
        pub fn read_spans_batch_into(
            &self,
            spans: &[DirectIoSpan],
            bufs: &mut [AlignedIoBuffer],
            out_bytes_read: &mut [usize],
        ) -> Result<(), BwError> {
            if spans.len() != bufs.len() || spans.len() != out_bytes_read.len() {
                return Err(BwError::InvalidShape(format!(
                    "Overlapped batch mismatch: {} spans, {} buffers, {} outputs",
                    spans.len(),
                    bufs.len(),
                    out_bytes_read.len()
                )));
            }
            if spans.is_empty() {
                return Ok(());
            }

            // Upfront validation before issuing any async kernel I/O
            for (span, buf) in spans.iter().zip(bufs.iter()) {
                if !span.sector_offset_4k.is_multiple_of(SECTOR_SIZE_4K)
                    || !span.aligned_len.is_multiple_of(SECTOR_SIZE_4K)
                {
                    return Err(BwError::DirectIo(format!(
                        "unaligned OVERLAPPED span offset={} len={}",
                        span.sector_offset_4k, span.aligned_len
                    )));
                }
                if span.aligned_len > u32::MAX as u64 {
                    return Err(BwError::InvalidShape(format!(
                        "OVERLAPPED span len {} exceeds Win32 u32::MAX",
                        span.aligned_len
                    )));
                }
                if buf.len() < span.aligned_len as usize {
                    return Err(BwError::InvalidShape(format!(
                        "OVERLAPPED buffer len {} < span aligned_len {}",
                        buf.len(),
                        span.aligned_len
                    )));
                }
            }

            let mut ring = self.ring.lock().unwrap();
            let mut next_submit = 0usize;

            while next_submit < spans.len() || ring.active_len > 0 {
                // 1. Saturate all available fixed-address ring slots up to `queue_depth`
                while next_submit < spans.len() && ring.free_len > 0 {
                    let slot_idx = ring.pop_free();
                    let idx = next_submit;
                    next_submit += 1;
                    let span = spans[idx];

                    let slot = &mut ring.slots[slot_idx];
                    // Mutate persistent OVERLAPPED in-place (address & h_event stay fixed!)
                    slot.ov.internal = 0;
                    slot.ov.internal_high = 0;
                    slot.ov.offset = (span.sector_offset_4k & 0xFFFF_FFFF) as u32;
                    slot.ov.offset_high = (span.sector_offset_4k >> 32) as u32;
                    slot.ov.h_event = slot.event;
                    slot.req_idx = idx;

                    unsafe {
                        let _ = ResetEvent(slot.event);
                    }

                    let mut immediate = 0u32;
                    let ok = unsafe {
                        ReadFile(
                            self.handle,
                            bufs[idx].as_mut_ptr() as *mut c_void,
                            span.aligned_len as u32,
                            &mut immediate,
                            &mut slot.ov as *mut Overlapped,
                        )
                    };
                    if ok != 0 {
                        // Synchronous completion: immediately recycle slot without waiting!
                        out_bytes_read[idx] = immediate as usize;
                        self.bytes_read
                            .fetch_add(immediate as u64, Ordering::Relaxed);
                        self.ops_completed.fetch_add(1, Ordering::Relaxed);
                        ring.push_free(slot_idx);
                    } else {
                        let err = unsafe { GetLastError() };
                        if err == ERROR_IO_PENDING {
                            slot.in_flight = true;
                            ring.push_active(slot_idx);
                            let cur = ring.active_len;
                            let mut prev = self.peak_in_flight.load(Ordering::Relaxed);
                            while cur > prev {
                                match self.peak_in_flight.compare_exchange_weak(
                                    prev,
                                    cur,
                                    Ordering::Relaxed,
                                    Ordering::Relaxed,
                                ) {
                                    Ok(_) => break,
                                    Err(actual) => prev = actual,
                                }
                            }
                        } else if err == ERROR_HANDLE_EOF {
                            out_bytes_read[idx] = 0;
                            self.ops_completed.fetch_add(1, Ordering::Relaxed);
                            ring.push_free(slot_idx);
                        } else {
                            ring.push_free(slot_idx);
                            ring.cancel_and_drain_all(self.handle);
                            return Err(BwError::Io(std::io::Error::from_raw_os_error(
                                err as i32,
                            )));
                        }
                    }
                }

                if ring.active_len == 0 {
                    continue;
                }

                // 2. Reap completion(s): single-slot blocking wait, or multi-slot
                //    WaitForMultipleObjects (bWaitAll = FALSE) + non-blocking sweep for continuous
                //    sliding-window refill!
                if ring.active_len == 1 {
                    if let Err(e) = self.reap_active_slot(&mut ring, 0, true, out_bytes_read) {
                        ring.cancel_and_drain_all(self.handle);
                        return Err(e);
                    }
                } else {
                    let wait_res = unsafe {
                        WaitForMultipleObjects(
                            ring.active_len as u32,
                            ring.active_events.as_ptr(),
                            0, // bWaitAll = FALSE: wake as soon as ANY slot finishes!
                            INFINITE,
                        )
                    };
                    if wait_res == WAIT_FAILED || (wait_res as usize) >= ring.active_len {
                        let err = unsafe { GetLastError() };
                        ring.cancel_and_drain_all(self.handle);
                        return Err(BwError::Io(std::io::Error::from_raw_os_error(
                            err as i32,
                        )));
                    }

                    // Reap the signaled slot first
                    let signaled_pos = wait_res as usize;
                    if let Err(e) =
                        self.reap_active_slot(&mut ring, signaled_pos, true, out_bytes_read)
                    {
                        ring.cancel_and_drain_all(self.handle);
                        return Err(e);
                    }

                    // Opportunistically reap any other already-completed slots without blocking
                    // so we can refill multiple slots in one burst!
                    let mut pos = 0usize;
                    while pos < ring.active_len {
                        match self.try_reap_active_slot_nonblocking(&mut ring, pos, out_bytes_read)
                        {
                            Ok(true) => {
                                // Slot removed via swap_remove; re-check same `pos`
                            }
                            Ok(false) => {
                                pos += 1;
                            }
                            Err(e) => {
                                ring.cancel_and_drain_all(self.handle);
                                return Err(e);
                            }
                        }
                    }
                }
            }

            Ok(())
        }

        #[inline]
        fn reap_active_slot(
            &self,
            ring: &mut OverlappedRing,
            pos: usize,
            blocking: bool,
            out_bytes_read: &mut [usize],
        ) -> Result<(), BwError> {
            let slot_idx = ring.active_slots[pos] as usize;
            let mut transferred = 0u32;
            let ok = unsafe {
                GetOverlappedResult(
                    self.handle,
                    &mut ring.slots[slot_idx].ov as *mut Overlapped,
                    &mut transferred,
                    i32::from(blocking),
                )
            };
            ring.slots[slot_idx].in_flight = false;
            let req_idx = ring.slots[slot_idx].req_idx;
            ring.swap_remove_active(pos);
            ring.push_free(slot_idx);

            if ok == 0 {
                let err = unsafe { GetLastError() };
                if err != ERROR_HANDLE_EOF {
                    return Err(BwError::Io(std::io::Error::from_raw_os_error(err as i32)));
                }
                transferred = 0;
            }
            out_bytes_read[req_idx] = transferred as usize;
            self.bytes_read
                .fetch_add(transferred as u64, Ordering::Relaxed);
            self.ops_completed.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        #[inline]
        fn try_reap_active_slot_nonblocking(
            &self,
            ring: &mut OverlappedRing,
            pos: usize,
            out_bytes_read: &mut [usize],
        ) -> Result<bool, BwError> {
            let slot_idx = ring.active_slots[pos] as usize;
            let mut transferred = 0u32;
            let ok = unsafe {
                GetOverlappedResult(
                    self.handle,
                    &mut ring.slots[slot_idx].ov as *mut Overlapped,
                    &mut transferred,
                    0,
                )
            };
            if ok != 0 {
                ring.slots[slot_idx].in_flight = false;
                let req_idx = ring.slots[slot_idx].req_idx;
                ring.swap_remove_active(pos);
                ring.push_free(slot_idx);
                out_bytes_read[req_idx] = transferred as usize;
                self.bytes_read
                    .fetch_add(transferred as u64, Ordering::Relaxed);
                self.ops_completed.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            } else {
                let err = unsafe { GetLastError() };
                if err == ERROR_IO_INCOMPLETE || err == ERROR_IO_PENDING {
                    Ok(false)
                } else if err == ERROR_HANDLE_EOF {
                    ring.slots[slot_idx].in_flight = false;
                    let req_idx = ring.slots[slot_idx].req_idx;
                    ring.swap_remove_active(pos);
                    ring.push_free(slot_idx);
                    out_bytes_read[req_idx] = 0;
                    self.ops_completed.fetch_add(1, Ordering::Relaxed);
                    Ok(true)
                } else {
                    ring.slots[slot_idx].in_flight = false;
                    ring.swap_remove_active(pos);
                    ring.push_free(slot_idx);
                    Err(BwError::Io(std::io::Error::from_raw_os_error(err as i32)))
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod win_overlapped {
    use super::*;
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::Mutex;

    pub struct OverlappedDirectIoReader {
        file: Mutex<File>,
        file_len: u64,
        queue_depth: usize,
        bytes_read: AtomicU64,
        ops_completed: AtomicU64,
    }

    impl OverlappedDirectIoReader {
        pub fn open(path: &Path, queue_depth: usize) -> Result<Self, BwError> {
            let file = File::open(path)?;
            let file_len = file.metadata()?.len();
            let qd = if queue_depth == 0 {
                DEFAULT_OVERLAPPED_QD
            } else {
                queue_depth.clamp(1, MAX_OVERLAPPED_RING_QD)
            };
            Ok(Self {
                file: Mutex::new(file),
                file_len,
                queue_depth: qd,
                bytes_read: AtomicU64::new(0),
                ops_completed: AtomicU64::new(0),
            })
        }

        pub fn file_len(&self) -> u64 {
            self.file_len
        }

        pub fn queue_depth(&self) -> usize {
            self.queue_depth
        }

        pub fn total_bytes_read(&self) -> u64 {
            self.bytes_read.load(Ordering::Relaxed)
        }

        pub fn total_ops_completed(&self) -> u64 {
            self.ops_completed.load(Ordering::Relaxed)
        }

        pub fn events_created(&self) -> u64 {
            0
        }

        pub fn peak_in_flight(&self) -> usize {
            1
        }

        pub fn ring_overlapped_addresses(&self) -> Vec<usize> {
            Vec::new()
        }

        pub fn read_span(
            &self,
            span: DirectIoSpan,
            buf: &mut AlignedIoBuffer,
        ) -> Result<usize, BwError> {
            let mut f = self.file.lock().unwrap();
            f.seek(SeekFrom::Start(span.sector_offset_4k))?;
            let max_len = (span.aligned_len as usize).min(buf.len());
            let mut total = 0usize;
            while total < max_len {
                let n = f.read(&mut buf.as_mut_slice()[total..max_len])?;
                if n == 0 {
                    break;
                }
                total += n;
            }
            self.bytes_read.fetch_add(total as u64, Ordering::Relaxed);
            self.ops_completed.fetch_add(1, Ordering::Relaxed);
            Ok(total)
        }

        pub fn read_spans_batch_into(
            &self,
            spans: &[DirectIoSpan],
            bufs: &mut [AlignedIoBuffer],
            out_bytes_read: &mut [usize],
        ) -> Result<(), BwError> {
            if spans.len() != bufs.len() || spans.len() != out_bytes_read.len() {
                return Err(BwError::InvalidShape(format!(
                    "Overlapped batch mismatch: {} spans, {} buffers, {} outputs",
                    spans.len(),
                    bufs.len(),
                    out_bytes_read.len()
                )));
            }
            for ((s, b), out) in spans
                .iter()
                .zip(bufs.iter_mut())
                .zip(out_bytes_read.iter_mut())
            {
                *out = self.read_span(*s, b)?;
            }
            Ok(())
        }

        pub fn read_spans_batch(
            &self,
            spans: &[DirectIoSpan],
            bufs: &mut [AlignedIoBuffer],
        ) -> Result<Vec<usize>, BwError> {
            let mut out = vec![0usize; spans.len()];
            self.read_spans_batch_into(spans, bufs, &mut out)?;
            Ok(out)
        }
    }
}

pub use win_overlapped::OverlappedDirectIoReader;

/// Active NVMe DirectIO backend implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectIoBackendKind {
    Win11IoRing,
    WinOverlappedDirectIo,
    PortableFileIo,
}

/// Unified asynchronous 4 KiB-aligned DirectIO NVMe reader automatically choosing
/// Windows 11 `IoRing` (QD=32..64) when available and falling back to zero-allocation
/// fixed-address pooled `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` (QD=16..32).
pub enum NvmeDirectReader {
    IoRing(IoRingDirectIoReader),
    Overlapped(OverlappedDirectIoReader),
}

impl NvmeDirectReader {
    /// Opens `path` using Win11 `IoRing` when available, else `OverlappedDirectIoReader`.
    pub fn open(path: &Path, queue_depth: usize) -> Result<Self, BwError> {
        Self::open_with_preference(path, queue_depth, true)
    }

    pub fn open_with_preference(
        path: &Path,
        queue_depth: usize,
        prefer_ioring: bool,
    ) -> Result<Self, BwError> {
        if prefer_ioring && nvme_ioring::is_available() {
            if let Ok(ring) = IoRingDirectIoReader::open(path, queue_depth) {
                return Ok(Self::IoRing(ring));
            }
        }
        Ok(Self::Overlapped(OverlappedDirectIoReader::open(
            path,
            queue_depth,
        )?))
    }

    pub fn backend_kind(&self) -> DirectIoBackendKind {
        match self {
            Self::IoRing(_) => DirectIoBackendKind::Win11IoRing,
            Self::Overlapped(_) => {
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

    pub fn backend_name(&self) -> &'static str {
        match self.backend_kind() {
            DirectIoBackendKind::Win11IoRing => "Win11-IoRing-DirectIO",
            DirectIoBackendKind::WinOverlappedDirectIo => "Win32-Overlapped-DirectIO",
            DirectIoBackendKind::PortableFileIo => "Portable-FileIO",
        }
    }

    pub fn file_len(&self) -> u64 {
        match self {
            Self::IoRing(r) => r.file_len(),
            Self::Overlapped(r) => r.file_len(),
        }
    }

    pub fn queue_depth(&self) -> usize {
        match self {
            Self::IoRing(r) => r.queue_depth(),
            Self::Overlapped(r) => r.queue_depth(),
        }
    }

    pub fn total_bytes_read(&self) -> u64 {
        match self {
            Self::IoRing(r) => r.total_bytes_read(),
            Self::Overlapped(r) => r.total_bytes_read(),
        }
    }

    pub fn total_ops_completed(&self) -> u64 {
        match self {
            Self::IoRing(r) => r.total_ops_completed(),
            Self::Overlapped(r) => r.total_ops_completed(),
        }
    }

    pub fn read_span(
        &self,
        span: DirectIoSpan,
        buf: &mut AlignedIoBuffer,
    ) -> Result<usize, BwError> {
        match self {
            Self::IoRing(r) => r.read_span(span, buf),
            Self::Overlapped(r) => r.read_span(span, buf),
        }
    }

    pub fn read_spans_batch(
        &self,
        spans: &[DirectIoSpan],
        bufs: &mut [AlignedIoBuffer],
    ) -> Result<Vec<usize>, BwError> {
        match self {
            Self::IoRing(r) => r.read_spans_batch(spans, bufs),
            Self::Overlapped(r) => r.read_spans_batch(spans, bufs),
        }
    }

    /// Zero-allocation batched read into caller-provided `out_bytes_read` slice.
    pub fn read_spans_batch_into(
        &self,
        spans: &[DirectIoSpan],
        bufs: &mut [AlignedIoBuffer],
        out_bytes_read: &mut [usize],
    ) -> Result<(), BwError> {
        match self {
            Self::Overlapped(r) => r.read_spans_batch_into(spans, bufs, out_bytes_read),
            Self::IoRing(r) => {
                if spans.len() != out_bytes_read.len() {
                    return Err(BwError::InvalidShape(format!(
                        "IoRing batch output mismatch: {} spans vs {} outputs",
                        spans.len(),
                        out_bytes_read.len()
                    )));
                }
                let res = r.read_spans_batch(spans, bufs)?;
                out_bytes_read.copy_from_slice(&res);
                Ok(())
            }
        }
    }

    /// Reads an arbitrary logical `TensorFileSpan` via 4 KiB sector-aligned DirectIO and
    /// returns the exact unpadded logical byte slice.
    pub fn read_logical_span(&self, span: TensorFileSpan) -> Result<Vec<u8>, BwError> {
        let dio = span.to_direct_io_span();
        let mut buf = AlignedIoBuffer::alloc_4k(dio.aligned_len as usize)?;
        let n = self.read_span(dio, &mut buf)?;
        let start = dio.lead_pad as usize;
        let end = start + dio.exact_len as usize;
        if n < end {
            return Err(BwError::DirectIo(format!(
                "short DirectIO read: got {n} B, needed at least {end} B"
            )));
        }
        Ok(buf.as_slice()[start..end].to_vec())
    }

    /// Zero-allocation logical span read using a caller-owned / pooled [`AlignedIoBuffer`].
    pub fn read_logical_span_into(
        &self,
        span: TensorFileSpan,
        scratch: &mut AlignedIoBuffer,
        dst: &mut [u8],
    ) -> Result<usize, BwError> {
        let dio = span.to_direct_io_span();
        let exact = dio.exact_len as usize;
        if dst.len() < exact {
            return Err(BwError::InvalidShape(format!(
                "dst len {} < logical span len {exact}",
                dst.len()
            )));
        }
        if scratch.len() < dio.aligned_len as usize {
            return Err(BwError::InvalidShape(format!(
                "scratch AlignedIoBuffer len {} < aligned_len {}",
                scratch.len(),
                dio.aligned_len
            )));
        }
        let n = self.read_span(dio, scratch)?;
        let start = dio.lead_pad as usize;
        let end = start + exact;
        if n < end {
            return Err(BwError::DirectIo(format!(
                "short DirectIO read: got {n} B, needed at least {end} B"
            )));
        }
        dst[..exact].copy_from_slice(&scratch.as_slice()[start..end]);
        Ok(exact)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::time::Instant;

    #[test]
    fn test_overlapped_ring_fixed_address_zero_per_read_events_and_sliding_window() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("overlapped_ring_test.bin");

        // 6 MiB deterministic file (96 x 64 KiB chunks)
        let chunk_sz = 64 * 1024usize;
        let num_chunks = 96usize;
        let total = chunk_sz * num_chunks;
        let mut payload = vec![0u8; total];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(167) ^ (i >> 9).wrapping_mul(29)) & 0xFF) as u8;
        }
        {
            let mut f = File::create(&path).expect("create");
            f.write_all(&payload).expect("write");
            f.sync_all().expect("sync");
        }

        for &qd in &[16usize, 32usize] {
            let reader = OverlappedDirectIoReader::open(&path, qd).expect("open ring");
            assert_eq!(reader.queue_depth(), qd);
            let addrs_before = reader.ring_overlapped_addresses();
            #[cfg(windows)]
            {
                assert_eq!(reader.events_created(), qd as u64);
                assert_eq!(addrs_before.len(), qd);
            }

            // Issue a 96-span sliding-window batch (3x..6x larger than QD) with pseudo-random order
            let spans: Vec<DirectIoSpan> = (0..num_chunks)
                .map(|i| {
                    let idx = (i * 37) % num_chunks;
                    TensorFileSpan::new(0, (idx * chunk_sz) as u64, chunk_sz as u64)
                        .to_direct_io_span()
                })
                .collect();
            let mut bufs: Vec<AlignedIoBuffer> = (0..num_chunks)
                .map(|_| AlignedIoBuffer::alloc_4k(chunk_sz).unwrap())
                .collect();
            let mut out_lens = vec![0usize; num_chunks];

            // Repeat 3 rounds to prove zero per-read CreateEventW/CloseHandle and address stability
            for _ in 0..3 {
                reader
                    .read_spans_batch_into(&spans, &mut bufs, &mut out_lens)
                    .expect("sliding-window batch read");
            }

            for (i, (buf, &n)) in bufs.iter().zip(out_lens.iter()).enumerate() {
                assert_eq!(n, chunk_sz);
                let idx = (i * 37) % num_chunks;
                let off = idx * chunk_sz;
                assert_eq!(
                    &buf.as_slice()[..chunk_sz],
                    &payload[off..off + chunk_sz],
                    "byte mismatch at span {i} (QD={qd})"
                );
            }

            // Verify EOF span past end of file returns 0 cleanly without corrupting ring state
            let eof_span = DirectIoSpan {
                file_id: 0,
                sector_offset_4k: total as u64,
                aligned_len: 4096,
                lead_pad: 0,
                exact_len: 4096,
            };
            let mut eof_buf = AlignedIoBuffer::alloc_4k(4096).unwrap();
            let eof_n = reader.read_span(eof_span, &mut eof_buf).unwrap();
            assert_eq!(eof_n, 0);

            // Prove fixed-address OVERLAPPED structs and zero per-read CreateEventW!
            let addrs_after = reader.ring_overlapped_addresses();
            assert_eq!(addrs_before, addrs_after, "OVERLAPPED addresses must stay fixed");
            #[cfg(windows)]
            assert_eq!(
                reader.events_created(),
                qd as u64,
                "zero per-read CreateEventW invariant violated"
            );
            assert_eq!(reader.total_ops_completed(), (num_chunks * 3 + 1) as u64);
        }
    }

    #[test]
    fn test_aligned_io_buffer_pool_and_logical_span_into() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("pool_test.bin");
        let mut payload = vec![0u8; 256 * 1024];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 53 + 11) & 0xFF) as u8;
        }
        std::fs::write(&path, &payload).unwrap();

        let pool = AlignedIoBufferPool::new(2, 32 * 1024).unwrap();
        assert_eq!(pool.available(), 2);

        let reader = NvmeDirectReader::open_with_preference(&path, 16, false).unwrap();
        let mut dst = vec![0u8; 13_579];
        {
            let mut b0 = pool.try_acquire().expect("slot 0");
            let _b1 = pool.try_acquire().expect("slot 1");
            assert!(pool.try_acquire().is_none(), "pool exhausted");
            let ptr0 = b0.as_ptr() as usize;

            let span = TensorFileSpan::new(0, 7777, 13_579);
            let got = reader
                .read_logical_span_into(span, &mut b0, &mut dst)
                .unwrap();
            assert_eq!(got, 13_579);
            assert_eq!(dst, payload[7777..7777 + 13_579]);
            assert_eq!(b0.as_ptr() as usize, ptr0);
        }
        assert_eq!(pool.available(), 2, "buffers returned on drop");
    }

    #[test]
    fn test_overlapped_ring_qd32_throughput_benchmark() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("overlapped_bench.bin");
        let chunk_sz = 1024 * 1024usize; // 1 MiB slab chunks
        let num_chunks = 64usize; // 64 MiB total
        let total = chunk_sz * num_chunks;
        let payload = vec![0xA5u8; total];
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }

        let reader = OverlappedDirectIoReader::open(&path, 32).unwrap();
        let spans: Vec<DirectIoSpan> = (0..num_chunks)
            .map(|i| {
                TensorFileSpan::new(0, (i * chunk_sz) as u64, chunk_sz as u64).to_direct_io_span()
            })
            .collect();
        let mut bufs: Vec<AlignedIoBuffer> = (0..num_chunks)
            .map(|_| AlignedIoBuffer::alloc_4k(chunk_sz).unwrap())
            .collect();
        let mut out_lens = vec![0usize; num_chunks];

        // Warmup + best-of-3 to filter concurrent disk noise
        reader
            .read_spans_batch_into(&spans, &mut bufs, &mut out_lens)
            .unwrap();
        let mut best_dt = f64::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            reader
                .read_spans_batch_into(&spans, &mut bufs, &mut out_lens)
                .unwrap();
            let dt = t0.elapsed().as_secs_f64().max(1e-9);
            if dt < best_dt {
                best_dt = dt;
            }
        }
        let bytes: usize = out_lens.iter().sum();
        assert_eq!(bytes, total);
        println!(
            "[oflo-bw::overlapped] QD=32 DirectIO ring read {:.1} MiB in {:.3} ms ({:.2} GB/s, peak_in_flight={}, events_created={})",
            bytes as f64 / (1024.0 * 1024.0),
            best_dt * 1e3,
            bytes as f64 / best_dt / 1e9,
            reader.peak_in_flight(),
            reader.events_created()
        );
    }
}
