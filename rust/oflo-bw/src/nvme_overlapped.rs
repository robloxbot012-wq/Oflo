//! Pooled Windows `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` DirectIO reader,
//! 4 KiB page-aligned `AlignedIoBuffer` RAII allocator, and unified `NvmeDirectReader`
//! facade automatically selecting Windows 11 `IoRing` with `OVERLAPPED` fallback.

use crate::nvme_ioring::{self, IoRingDirectIoReader};
use crate::BwError;
use oflo_tensor::{align_up_4k, DirectIoSpan, TensorFileSpan, SECTOR_SIZE_4K};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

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
            debug_assert_eq!((ptr as usize) % (SECTOR_SIZE_4K as usize), 0);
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
    const ERROR_IO_PENDING: u32 = 997;
    const ERROR_HANDLE_EOF: u32 = 38;

    #[repr(C)]
    #[derive(Default)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: isize,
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
        fn GetFileSizeEx(hFile: isize, lpFileSize: *mut i64) -> i32;
        fn GetLastError() -> u32;
        fn CloseHandle(hObject: isize) -> i32;
    }

    pub struct OverlappedDirectIoReader {
        handle: isize,
        file_len: u64,
        queue_depth: usize,
        events: Mutex<Vec<isize>>,
        bytes_read: AtomicU64,
        ops_completed: AtomicU64,
    }

    unsafe impl Send for OverlappedDirectIoReader {}
    unsafe impl Sync for OverlappedDirectIoReader {}

    impl Drop for OverlappedDirectIoReader {
        fn drop(&mut self) {
            if let Ok(mut evs) = self.events.lock() {
                for ev in evs.drain(..) {
                    if ev != 0 {
                        let _ = unsafe { CloseHandle(ev) };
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

            let qd = queue_depth.clamp(1, 64);
            let mut events = Vec::with_capacity(qd);
            for _ in 0..qd {
                let ev = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
                if ev == 0 {
                    let err = std::io::Error::last_os_error();
                    for prev in events {
                        let _ = unsafe { CloseHandle(prev) };
                    }
                    let _ = unsafe { CloseHandle(handle) };
                    return Err(BwError::Io(err));
                }
                events.push(ev);
            }

            Ok(Self {
                handle,
                file_len: size_i64 as u64,
                queue_depth: qd,
                events: Mutex::new(events),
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

        pub fn read_span(
            &self,
            span: DirectIoSpan,
            buf: &mut AlignedIoBuffer,
        ) -> Result<usize, BwError> {
            let res = self.read_spans_batch(&[span], std::slice::from_mut(buf))?;
            Ok(res[0])
        }

        pub fn read_spans_batch(
            &self,
            spans: &[DirectIoSpan],
            bufs: &mut [AlignedIoBuffer],
        ) -> Result<Vec<usize>, BwError> {
            if spans.len() != bufs.len() {
                return Err(BwError::InvalidShape(format!(
                    "Overlapped batch mismatch: {} spans vs {} buffers",
                    spans.len(),
                    bufs.len()
                )));
            }
            if spans.is_empty() {
                return Ok(Vec::new());
            }

            let events = self.events.lock().unwrap();
            let mut results = vec![0usize; spans.len()];
            let mut start = 0usize;

            while start < spans.len() {
                let batch_len = (spans.len() - start).min(self.queue_depth);
                let mut ovs: Vec<Overlapped> = Vec::with_capacity(batch_len);
                let mut pending = vec![false; batch_len];

                for local_i in 0..batch_len {
                    let idx = start + local_i;
                    let span = spans[idx];
                    if !span.sector_offset_4k.is_multiple_of(SECTOR_SIZE_4K)
                        || !span.aligned_len.is_multiple_of(SECTOR_SIZE_4K)
                    {
                        return Err(BwError::DirectIo(format!(
                            "unaligned OVERLAPPED span offset={} len={}",
                            span.sector_offset_4k, span.aligned_len
                        )));
                    }
                    if bufs[idx].len() < span.aligned_len as usize {
                        return Err(BwError::InvalidShape(format!(
                            "OVERLAPPED buffer len {} < span aligned_len {}",
                            bufs[idx].len(),
                            span.aligned_len
                        )));
                    }

                    let ev = events[local_i];
                    unsafe {
                        let _ = ResetEvent(ev);
                    }
                    ovs.push(Overlapped {
                        internal: 0,
                        internal_high: 0,
                        offset: (span.sector_offset_4k & 0xFFFF_FFFF) as u32,
                        offset_high: (span.sector_offset_4k >> 32) as u32,
                        h_event: ev,
                    });
                }

                // Issue all reads in this batch asynchronously so NVMe queues them in parallel
                for local_i in 0..batch_len {
                    let idx = start + local_i;
                    let span = spans[idx];
                    let mut immediate = 0u32;
                    let ok = unsafe {
                        ReadFile(
                            self.handle,
                            bufs[idx].as_mut_ptr() as *mut c_void,
                            span.aligned_len as u32,
                            &mut immediate,
                            &mut ovs[local_i] as *mut Overlapped,
                        )
                    };
                    if ok != 0 {
                        results[idx] = immediate as usize;
                        self.bytes_read.fetch_add(immediate as u64, Ordering::Relaxed);
                        self.ops_completed.fetch_add(1, Ordering::Relaxed);
                    } else {
                        let err = unsafe { GetLastError() };
                        if err == ERROR_IO_PENDING {
                            pending[local_i] = true;
                        } else if err == ERROR_HANDLE_EOF {
                            results[idx] = 0;
                        } else {
                            // Drain any previously issued async reads before returning error
                            for (j, ov) in ovs.iter_mut().enumerate().take(local_i) {
                                if pending[j] {
                                    let mut dummy = 0u32;
                                    let _ = unsafe {
                                        GetOverlappedResult(self.handle, ov, &mut dummy, 1)
                                    };
                                }
                            }
                            return Err(BwError::Io(std::io::Error::from_raw_os_error(err as i32)));
                        }
                    }
                }

                // Reap all pending completions
                for local_i in 0..batch_len {
                    if pending[local_i] {
                        let mut transferred = 0u32;
                        let ok = unsafe {
                            GetOverlappedResult(
                                self.handle,
                                &mut ovs[local_i] as *mut Overlapped,
                                &mut transferred,
                                1,
                            )
                        };
                        if ok == 0 {
                            let err = unsafe { GetLastError() };
                            if err != ERROR_HANDLE_EOF {
                                return Err(BwError::Io(std::io::Error::from_raw_os_error(
                                    err as i32,
                                )));
                            }
                        }
                        results[start + local_i] = transferred as usize;
                        self.bytes_read
                            .fetch_add(transferred as u64, Ordering::Relaxed);
                        self.ops_completed.fetch_add(1, Ordering::Relaxed);
                    }
                }

                start += batch_len;
            }

            Ok(results)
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
            Ok(Self {
                file: Mutex::new(file),
                file_len,
                queue_depth: queue_depth.clamp(1, 64),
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

        pub fn read_spans_batch(
            &self,
            spans: &[DirectIoSpan],
            bufs: &mut [AlignedIoBuffer],
        ) -> Result<Vec<usize>, BwError> {
            let mut out = Vec::with_capacity(spans.len());
            for (s, b) in spans.iter().zip(bufs.iter_mut()) {
                out.push(self.read_span(*s, b)?);
            }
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
/// Windows 11 `IoRing` (QD=32..64) when available and falling back to pooled
/// `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`.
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
}
