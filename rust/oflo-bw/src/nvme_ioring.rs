//! Windows 11 `IoRing` (`KernelBase.dll`) DirectIO NVMe backend (QD = 32..64).
//!
//! Dynamically resolves `QueryIoRingCapabilities`, `CreateIoRing`, `BuildIoRingReadFile`,
//! `SubmitIoRing`, `PopIoRingCompletion`, and `CloseIoRing` from `KernelBase.dll` so there
//! is zero static link failure on older Windows builds and clean fallback to
//! `OverlappedDirectIoReader`.

use crate::nvme_overlapped::AlignedIoBuffer;
use crate::BwError;
use oflo_tensor::{DirectIoSpan, SECTOR_SIZE_4K};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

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

    const IORING_REF_RAW: u32 = 0;
    const IORING_SQE_FLAGS_NONE: u32 = 0;
    const IORING_VERSION_1: i32 = 1;
    const IORING_VERSION_4: i32 = 400;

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
    #[derive(Clone, Copy)]
    struct IoRingHandleRef {
        kind: u32,
        _pad: u32,
        handle: isize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IoRingBufferRef {
        kind: u32,
        _pad: u32,
        address: *mut c_void,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct IoRingCqe {
        user_data: usize,
        result_code: i32,
        _pad: u32,
        information: usize,
    }

    type HIoRing = *mut c_void;

    type FnQueryIoRingCapabilities = unsafe extern "system" fn(*mut IoRingCapabilities) -> i32;
    type FnCreateIoRing =
        unsafe extern "system" fn(i32, IoRingCreateFlags, u32, u32, *mut HIoRing) -> i32;
    type FnBuildIoRingReadFile = unsafe extern "system" fn(
        HIoRing,
        IoRingHandleRef,
        IoRingBufferRef,
        u32,
        u64,
        usize,
        u32,
    ) -> i32;
    type FnSubmitIoRing = unsafe extern "system" fn(HIoRing, u32, u32, *mut u32) -> i32;
    type FnPopIoRingCompletion = unsafe extern "system" fn(HIoRing, *mut IoRingCqe) -> i32;
    type FnCloseIoRing = unsafe extern "system" fn(HIoRing) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const std::ffi::c_char) -> *const c_void;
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
    }

    struct IoRingApi {
        query_caps: FnQueryIoRingCapabilities,
        create: FnCreateIoRing,
        build_read: FnBuildIoRingReadFile,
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
                Some(IoRingApi {
                    query_caps,
                    create: std::mem::transmute::<*const c_void, FnCreateIoRing>(c),
                    build_read: std::mem::transmute::<*const c_void, FnBuildIoRingReadFile>(b),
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

    struct RingGuard {
        api: &'static IoRingApi,
        ring: HIoRing,
    }

    unsafe impl Send for RingGuard {}

    impl Drop for RingGuard {
        fn drop(&mut self) {
            if !self.ring.is_null() {
                let _ = unsafe { (self.api.close)(self.ring) };
                self.ring = std::ptr::null_mut();
            }
        }
    }

    pub struct IoRingDirectIoReader {
        handle: isize,
        file_len: u64,
        queue_depth: usize,
        ring: Mutex<RingGuard>,
        bytes_read: AtomicU64,
        ops_completed: AtomicU64,
    }

    unsafe impl Send for IoRingDirectIoReader {}
    unsafe impl Sync for IoRingDirectIoReader {}

    impl Drop for IoRingDirectIoReader {
        fn drop(&mut self) {
            if self.handle != 0 && self.handle != INVALID_HANDLE_VALUE {
                let _ = unsafe { CloseHandle(self.handle) };
                self.handle = INVALID_HANDLE_VALUE;
            }
        }
    }

    impl IoRingDirectIoReader {
        pub fn open(path: &Path, queue_depth: usize) -> Result<Self, BwError> {
            let api = load_api().ok_or_else(|| {
                BwError::DirectIo("Windows 11 IoRing API unavailable in KernelBase.dll".into())
            })?;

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

            let max_sq = api.caps.max_submission_queue_size.max(1) as usize;
            let qd = queue_depth.clamp(1, 64).min(max_sq);
            let version = api.caps.max_version.min(IORING_VERSION_4);
            let mut ring: HIoRing = std::ptr::null_mut();
            let hr = unsafe {
                (api.create)(
                    version,
                    IoRingCreateFlags::default(),
                    qd as u32,
                    (qd * 2) as u32,
                    &mut ring,
                )
            };
            if hr < 0 || ring.is_null() {
                let _ = unsafe { CloseHandle(handle) };
                return Err(BwError::DirectIo(format!(
                    "CreateIoRing(version={version}, qd={qd}) failed with HRESULT {hr:#010x}"
                )));
            }

            Ok(Self {
                handle,
                file_len: size_i64 as u64,
                queue_depth: qd,
                ring: Mutex::new(RingGuard { api, ring }),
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
            let single = [span];
            let res = self.read_spans_batch(&single, std::slice::from_mut(buf))?;
            Ok(res[0])
        }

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

            let mut results = vec![0usize; spans.len()];
            let guard = self.ring.lock().unwrap();
            let api = guard.api;
            let ring = guard.ring;

            let mut start = 0usize;
            while start < spans.len() {
                let batch_len = (spans.len() - start).min(self.queue_depth);
                for local_i in 0..batch_len {
                    let idx = start + local_i;
                    let span = spans[idx];
                    if !span.sector_offset_4k.is_multiple_of(SECTOR_SIZE_4K)
                        || !span.aligned_len.is_multiple_of(SECTOR_SIZE_4K)
                    {
                        return Err(BwError::DirectIo(format!(
                            "unaligned IoRing span offset={} len={}",
                            span.sector_offset_4k, span.aligned_len
                        )));
                    }
                    if bufs[idx].len() < span.aligned_len as usize {
                        return Err(BwError::InvalidShape(format!(
                            "IoRing buffer len {} < span aligned_len {}",
                            bufs[idx].len(),
                            span.aligned_len
                        )));
                    }

                    let file_ref = IoRingHandleRef {
                        kind: IORING_REF_RAW,
                        _pad: 0,
                        handle: self.handle,
                    };
                    let buf_ref = IoRingBufferRef {
                        kind: IORING_REF_RAW,
                        _pad: 0,
                        address: bufs[idx].as_mut_ptr() as *mut c_void,
                    };
                    let hr = unsafe {
                        (api.build_read)(
                            ring,
                            file_ref,
                            buf_ref,
                            span.aligned_len as u32,
                            span.sector_offset_4k,
                            idx,
                            IORING_SQE_FLAGS_NONE,
                        )
                    };
                    if hr < 0 {
                        return Err(BwError::DirectIo(format!(
                            "BuildIoRingReadFile failed with HRESULT {hr:#010x}"
                        )));
                    }
                }

                let mut submitted = 0u32;
                let hr = unsafe {
                    (api.submit)(ring, batch_len as u32, INFINITE, &mut submitted)
                };
                if hr < 0 {
                    return Err(BwError::DirectIo(format!(
                        "SubmitIoRing failed with HRESULT {hr:#010x}"
                    )));
                }

                let mut popped = 0usize;
                while popped < batch_len {
                    let mut cqe = IoRingCqe::default();
                    let pop_hr = unsafe { (api.pop_cqe)(ring, &mut cqe) };
                    if pop_hr == 0 {
                        if cqe.result_code < 0 {
                            return Err(BwError::DirectIo(format!(
                                "IoRing CQE failed for op {}: HRESULT {:#010x}",
                                cqe.user_data, cqe.result_code
                            )));
                        }
                        if cqe.user_data < results.len() {
                            results[cqe.user_data] = cqe.information;
                        }
                        self.bytes_read
                            .fetch_add(cqe.information as u64, Ordering::Relaxed);
                        self.ops_completed.fetch_add(1, Ordering::Relaxed);
                        popped += 1;
                    } else {
                        return Err(BwError::DirectIo(format!(
                            "PopIoRingCompletion returned unexpected HRESULT {pop_hr:#010x} after {popped}/{batch_len} ops"
                        )));
                    }
                }

                start += batch_len;
            }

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

        pub fn file_len(&self) -> u64 {
            0
        }

        pub fn queue_depth(&self) -> usize {
            0
        }

        pub fn total_bytes_read(&self) -> u64 {
            0
        }

        pub fn total_ops_completed(&self) -> u64 {
            0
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
    }
}

pub use win_ioring::{capabilities, is_available, IoRingCapabilities, IoRingDirectIoReader};
