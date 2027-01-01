//! Page-locked DDR5 slab pool (`PinnedRamPool`) and lock-free O(1) double-buffered PCIe Gen 5
//! H2D DMA staging ring (`StagingRing`) with ABA generation guards.
//!
//! Optimized for oversized 20–245 GiB models spilling across RTX 5080 VRAM + 32 GiB DDR5:
//! - Windows 2 MiB huge pages (`MEM_LARGE_PAGES` via `GetLargePageMinimum`, automatically enabling
//!   `SeLockMemoryPrivilege` when granted and silently falling back to 4 KiB `VirtualAlloc` when
//!   absent) to reduce multi-GiB DDR5 TLB pressure by 512x.
//! - Dynamic CUDA Driver API `cuMemHostRegister_v2(PORTABLE | DEVICEMAP)` (cached, **NEVER**
//!   `WRITECOMBINED`) + `cuMemHostGetDevicePointer_v2` with zero `cudart` linkage and automatic
//!   fallback to cached `oflo_cuda::PinnedHostBuffer`.
//! - Lock-free O(1) zero-fragmentation slab recycling (ABA-tagged Treiber stack + per-slot
//!   atomic generation/in-use state) preserving `Send + Sync` safety with zero raw pointers in
//!   `ExpertResidency`.
//! - Lock-free O(1) double/multi-buffered `StagingRing` with cache-line-padded per-slot states,
//!   atomic `CUevent` reader-pinning (zero concurrent `cuEventRecord` vs `cuEventQuery` races),
//!   and pre-allocated timing-disabled `CudaEvent`s saturating PCIe Gen 5 H2D DMA (`>= 46-54 GB/s`).

use crate::TierError;
use oflo_cuda::driver::{CuResult, CudaError, CUDA_SUCCESS, CU_MEMHOSTALLOC_WRITECOMBINED};
use oflo_cuda::{
    CudaContext, CudaDeviceBuffer, CudaDevicePtr, CudaEvent, CudaStream, PinnedHostBuffer,
};
use oflo_tensor::{align_up_4k, SECTOR_SIZE_4K};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// Standard x86_64 2 MiB huge-page granularity.
pub const HUGE_PAGE_2M_BYTES: usize = 2 * 1024 * 1024;

/// CUDA `cuMemHostRegister_v2` flag: memory is pinned across all CUDA contexts.
pub const CU_MEMHOSTREGISTER_PORTABLE: u32 = 0x01;
/// CUDA `cuMemHostRegister_v2` flag: map host allocation into GPU virtual address space.
pub const CU_MEMHOSTREGISTER_DEVICEMAP: u32 = 0x02;

/// Sentinel index for an empty lock-free intrusive slab freelist.
const FREE_LIST_EMPTY: u32 = u32::MAX;
/// Bit 63 in per-slot `AtomicU64` state: `1` = allocated, `0` = free.
const SLOT_IN_USE_BIT: u64 = 1u64 << 63;

// Packed 64-bit state for each `StagingSlot`:
// - bits  0..3 : state (`FREE=0`, `WRITING=1`, `IN_FLIGHT=2`, `RECLAIMING=3`)
// - bits  4..20: `ev_readers` (`u16` active `cuStreamWaitEvent` pin count; blocks reclaim while > 0)
// - bits 32..64: `generation` (`u32` monotonic non-zero ABA guard)
const STAGING_STATE_FREE: u64 = 0;
const STAGING_STATE_WRITING: u64 = 1;
const STAGING_STATE_IN_FLIGHT: u64 = 2;
const STAGING_STATE_RECLAIMING: u64 = 3;
const STAGING_STATE_MASK: u64 = 0x0F;
const STAGING_READERS_SHIFT: u32 = 4;
const STAGING_READERS_MASK: u64 = 0xFFFF << STAGING_READERS_SHIFT;
const STAGING_READER_UNIT: u64 = 1u64 << STAGING_READERS_SHIFT;

#[inline]
const fn pack_staging_state(generation: u32, readers: u16, state: u64) -> u64 {
    ((generation as u64) << 32) | ((readers as u64) << STAGING_READERS_SHIFT) | (state & STAGING_STATE_MASK)
}

#[inline]
const fn unpack_staging_gen(sg: u64) -> u32 {
    (sg >> 32) as u32
}

#[inline]
const fn unpack_staging_readers(sg: u64) -> u16 {
    ((sg & STAGING_READERS_MASK) >> STAGING_READERS_SHIFT) as u16
}

#[inline]
const fn unpack_staging_state(sg: u64) -> u64 {
    sg & STAGING_STATE_MASK
}

#[inline]
const fn next_aba_gen(gen: u32) -> u32 {
    let n = gen.wrapping_add(1);
    if n == 0 {
        1
    } else {
        n
    }
}

/// ABA-safe, pointer-free handle to one fixed-size 4 KiB-aligned slab inside [`PinnedRamPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PinnedSlabHandle {
    pub arena_id: u16,
    pub offset: u64,
    pub byte_len: u32,
    pub slot_index: u32,
    pub generation: u32,
}

/// Physical backing store of a pinned DDR5 arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinnedArenaKind {
    /// `cuMemHostAlloc(CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE)` cached pinned memory.
    CudaCachedDeviceMap,
    /// Windows 2 MiB `MEM_LARGE_PAGES` `VirtualAlloc` registered with cached
    /// `cuMemHostRegister_v2(PORTABLE | DEVICEMAP)` (zero `WRITECOMBINED`).
    CudaRegisteredLargePages2M,
    /// 4 KiB page-aligned `VirtualAlloc` registered with cached
    /// `cuMemHostRegister_v2(PORTABLE | DEVICEMAP)` (zero `WRITECOMBINED`).
    CudaRegisteredHost4k,
    /// Pure host Windows 2 MiB `MEM_LARGE_PAGES` `VirtualAlloc`.
    HostVirtualAllocLargePages2M,
    /// Pure host Windows 4 KiB `VirtualAlloc`.
    HostVirtualAlloc4k,
    /// Portable non-Windows 4 KiB page-aligned host allocation.
    PortableAligned4k,
}

impl PinnedArenaKind {
    /// True if this arena is page-locked with the CUDA driver for async PCIe DMA.
    #[inline]
    pub const fn is_cuda_pinned(self) -> bool {
        matches!(
            self,
            Self::CudaCachedDeviceMap
                | Self::CudaRegisteredLargePages2M
                | Self::CudaRegisteredHost4k
        )
    }

    /// True if this arena is physically backed by OS 2 MiB huge pages (`MEM_LARGE_PAGES`).
    #[inline]
    pub const fn is_large_pages(self) -> bool {
        matches!(
            self,
            Self::CudaRegisteredLargePages2M | Self::HostVirtualAllocLargePages2M
        )
    }

    /// Backing hardware MMU page size in bytes (`2 MiB` for large pages, `4 KiB` otherwise).
    #[inline]
    pub const fn page_size_bytes(self) -> usize {
        if self.is_large_pages() {
            HUGE_PAGE_2M_BYTES
        } else {
            SECTOR_SIZE_4K as usize
        }
    }
}

/// Telemetry snapshot for [`PinnedRamPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedPoolStats {
    pub arena_id: u16,
    pub kind: PinnedArenaKind,
    pub page_size_bytes: usize,
    pub tlb_page_count: usize,
    pub uses_large_pages: bool,
    pub is_cuda_pinned: bool,
    pub registration_flags: u32,
    pub slab_stride_bytes: usize,
    pub capacity_slabs: usize,
    pub used_slabs: usize,
    pub free_slabs: usize,
    pub peak_used_slabs: usize,
    pub total_bytes: usize,
    pub allocated_backing_bytes: usize,
    pub total_allocs: u64,
    pub total_recycles: u64,
}

/// Queries the OS minimum huge-page size (`GetLargePageMinimum` on Windows, typically 2 MiB).
#[inline]
pub fn query_large_page_minimum() -> Option<usize> {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLargePageMinimum() -> usize;
        }
        let min_sz = unsafe { GetLargePageMinimum() };
        if min_sz >= SECTOR_SIZE_4K as usize && min_sz.is_power_of_two() {
            Some(min_sz)
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Reports whether this process currently has Windows `SeLockMemoryPrivilege` enabled for
/// 2 MiB `MEM_LARGE_PAGES` allocations (cached once per process, never errors).
#[inline]
pub fn has_large_page_privilege() -> bool {
    #[cfg(windows)]
    {
        try_enable_lock_memory_privilege()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(windows)]
fn try_enable_lock_memory_privilege() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| unsafe { enable_lock_memory_privilege_once() })
}

#[cfg(windows)]
unsafe fn enable_lock_memory_privilege_once() -> bool {
    #[repr(C)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }
    #[repr(C)]
    struct LuidAndAttributes {
        luid: Luid,
        attributes: u32,
    }
    #[repr(C)]
    struct TokenPrivileges {
        privilege_count: u32,
        privileges: [LuidAndAttributes; 1],
    }

    type FnOpenProcessToken = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type FnLookupPrivilegeValueW =
        unsafe extern "system" fn(*const u16, *const u16, *mut Luid) -> i32;
    type FnAdjustTokenPrivileges = unsafe extern "system" fn(
        *mut c_void,
        i32,
        *mut TokenPrivileges,
        u32,
        *mut c_void,
        *mut u32,
    ) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(hObject: *mut c_void) -> i32;
        fn GetLastError() -> u32;
        fn GetModuleHandleA(lpModuleName: *const std::ffi::c_char) -> *mut c_void;
        fn LoadLibraryA(lpLibFileName: *const std::ffi::c_char) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> i32;
        fn GetProcAddress(
            hModule: *mut c_void,
            lpProcName: *const std::ffi::c_char,
        ) -> *const c_void;
    }

    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
    const TOKEN_QUERY: u32 = 0x0008;
    const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;
    const ERROR_SUCCESS: u32 = 0;

    let mut owned_module = false;
    let mut h_advapi = GetModuleHandleA(c"advapi32.dll".as_ptr());
    if h_advapi.is_null() {
        h_advapi = LoadLibraryA(c"advapi32.dll".as_ptr());
        if h_advapi.is_null() {
            return false;
        }
        owned_module = true;
    }

    let p_open = GetProcAddress(h_advapi, c"OpenProcessToken".as_ptr());
    let p_lookup = GetProcAddress(h_advapi, c"LookupPrivilegeValueW".as_ptr());
    let p_adjust = GetProcAddress(h_advapi, c"AdjustTokenPrivileges".as_ptr());

    let result = if !p_open.is_null() && !p_lookup.is_null() && !p_adjust.is_null() {
        let open_process_token: FnOpenProcessToken = std::mem::transmute(p_open);
        let lookup_privilege_value_w: FnLookupPrivilegeValueW = std::mem::transmute(p_lookup);
        let adjust_token_privileges: FnAdjustTokenPrivileges = std::mem::transmute(p_adjust);

        let mut token: *mut c_void = std::ptr::null_mut();
        if open_process_token(
            GetCurrentProcess(),
            TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
            &mut token,
        ) != 0
        {
            let priv_name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
            let mut luid = Luid {
                low_part: 0,
                high_part: 0,
            };
            let enabled = if lookup_privilege_value_w(
                std::ptr::null(),
                priv_name.as_ptr(),
                &mut luid,
            ) != 0
            {
                let mut tp = TokenPrivileges {
                    privilege_count: 1,
                    privileges: [LuidAndAttributes {
                        luid,
                        attributes: SE_PRIVILEGE_ENABLED,
                    }],
                };
                let ok = adjust_token_privileges(
                    token,
                    0,
                    &mut tp,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                );
                ok != 0 && GetLastError() == ERROR_SUCCESS
            } else {
                false
            };
            let _ = CloseHandle(token);
            enabled
        } else {
            false
        }
    } else {
        false
    };

    if owned_module {
        let _ = FreeLibrary(h_advapi);
    }
    result
}

// Dynamic CUDA Driver API resolver for `cuMemHostRegister_v2` / `cuMemHostUnregister`.
// Uses the `nvcuda.dll` / `libcuda.so.1` already loaded by `oflo_cuda::CudaDriver::global()`
// with zero `cudart` or static `nvcuda` PE linkage.
type FnCuMemHostRegisterV2 = unsafe extern "C" fn(*mut c_void, usize, u32) -> CuResult;
type FnCuMemHostUnregister = unsafe extern "C" fn(*mut c_void) -> CuResult;

#[derive(Clone, Copy)]
struct CudaHostRegisterApi {
    cu_mem_host_register_v2: FnCuMemHostRegisterV2,
    cu_mem_host_unregister: FnCuMemHostUnregister,
}

fn cuda_host_register_api() -> Option<CudaHostRegisterApi> {
    static API: OnceLock<Option<CudaHostRegisterApi>> = OnceLock::new();
    *API.get_or_init(resolve_cuda_host_register_api)
}

#[cfg(windows)]
fn resolve_cuda_host_register_api() -> Option<CudaHostRegisterApi> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleA(lpModuleName: *const std::ffi::c_char) -> *mut c_void;
        fn GetProcAddress(
            hModule: *mut c_void,
            lpProcName: *const std::ffi::c_char,
        ) -> *const c_void;
    }

    unsafe {
        let hmod = GetModuleHandleA(c"nvcuda.dll".as_ptr());
        if hmod.is_null() {
            return None;
        }
        let mut p_reg = GetProcAddress(hmod, c"cuMemHostRegister_v2".as_ptr());
        if p_reg.is_null() {
            p_reg = GetProcAddress(hmod, c"cuMemHostRegister".as_ptr());
        }
        let p_unreg = GetProcAddress(hmod, c"cuMemHostUnregister".as_ptr());
        if p_reg.is_null() || p_unreg.is_null() {
            return None;
        }
        Some(CudaHostRegisterApi {
            cu_mem_host_register_v2: std::mem::transmute::<*const c_void, FnCuMemHostRegisterV2>(
                p_reg,
            ),
            cu_mem_host_unregister: std::mem::transmute::<*const c_void, FnCuMemHostUnregister>(
                p_unreg,
            ),
        })
    }
}

#[cfg(not(windows))]
fn resolve_cuda_host_register_api() -> Option<CudaHostRegisterApi> {
    extern "C" {
        fn dlopen(filename: *const std::ffi::c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
    }
    const RTLD_LAZY: i32 = 0x0001;
    const RTLD_NOLOAD: i32 = 0x0004;
    unsafe {
        let mut handle = dlopen(c"libcuda.so.1".as_ptr(), RTLD_LAZY | RTLD_NOLOAD);
        if handle.is_null() {
            handle = dlopen(c"libcuda.so".as_ptr(), RTLD_LAZY | RTLD_NOLOAD);
        }
        if handle.is_null() {
            return None;
        }
        let mut p_reg = dlsym(handle, c"cuMemHostRegister_v2".as_ptr());
        if p_reg.is_null() {
            p_reg = dlsym(handle, c"cuMemHostRegister".as_ptr());
        }
        let p_unreg = dlsym(handle, c"cuMemHostUnregister".as_ptr());
        if p_reg.is_null() || p_unreg.is_null() {
            return None;
        }
        Some(CudaHostRegisterApi {
            cu_mem_host_register_v2: std::mem::transmute::<*mut c_void, FnCuMemHostRegisterV2>(
                p_reg,
            ),
            cu_mem_host_unregister: std::mem::transmute::<*mut c_void, FnCuMemHostUnregister>(
                p_unreg,
            ),
        })
    }
}

#[allow(dead_code)]
#[inline]
fn align_up_pow2(value: usize, align: usize) -> Result<usize, TierError> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| TierError::InvalidArgument("aligned byte size overflow".into()))
}

struct HostAllocRaw {
    ptr: *mut u8,
    alloc_len: usize,
    logical_len: usize,
    page_size: usize,
    uses_large_pages: bool,
    #[cfg(windows)]
    is_virtual_alloc: bool,
}

impl HostAllocRaw {
    unsafe fn free_raw(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        #[cfg(windows)]
        if self.is_virtual_alloc {
            #[link(name = "kernel32")]
            extern "system" {
                fn VirtualFree(lpAddress: *mut c_void, dwSize: usize, dwFreeType: u32) -> i32;
            }
            const MEM_RELEASE: u32 = 0x8000;
            let _ = VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE);
        }
        #[cfg(not(windows))]
        {
            if let Ok(layout) =
                std::alloc::Layout::from_size_align(self.alloc_len, SECTOR_SIZE_4K as usize)
            {
                std::alloc::dealloc(self.ptr, layout);
            }
        }
        self.ptr = std::ptr::null_mut();
        self.alloc_len = 0;
        self.logical_len = 0;
    }
}

fn alloc_host_raw(total_bytes: usize, prefer_large_pages: bool) -> Result<HostAllocRaw, TierError> {
    let min_4k = align_up_4k(total_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
    #[cfg(windows)]
    {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const MEM_LARGE_PAGES: u32 = 0x2000_0000;
        const PAGE_READWRITE: u32 = 0x04;
        #[link(name = "kernel32")]
        extern "system" {
            fn VirtualAlloc(
                lpAddress: *mut c_void,
                dwSize: usize,
                flAllocationType: u32,
                flProtect: u32,
            ) -> *mut c_void;
        }

        if prefer_large_pages {
            if let Some(lp_min) = query_large_page_minimum() {
                if try_enable_lock_memory_privilege() {
                    if let Ok(lp_total) = align_up_pow2(min_4k, lp_min) {
                        let ptr = unsafe {
                            VirtualAlloc(
                                std::ptr::null_mut(),
                                lp_total,
                                MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                                PAGE_READWRITE,
                            )
                        };
                        if !ptr.is_null() {
                            debug_assert_eq!((ptr as usize) % lp_min, 0);
                            return Ok(HostAllocRaw {
                                ptr: ptr as *mut u8,
                                alloc_len: lp_total,
                                logical_len: min_4k,
                                page_size: lp_min,
                                uses_large_pages: true,
                                is_virtual_alloc: true,
                            });
                        }
                    }
                }
            }
        }

        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                min_4k,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        if ptr.is_null() {
            return Err(TierError::Io(std::io::Error::last_os_error()));
        }
        debug_assert_eq!((ptr as usize) % (SECTOR_SIZE_4K as usize), 0);
        Ok(HostAllocRaw {
            ptr: ptr as *mut u8,
            alloc_len: min_4k,
            logical_len: min_4k,
            page_size: SECTOR_SIZE_4K as usize,
            uses_large_pages: false,
            is_virtual_alloc: true,
        })
    }
    #[cfg(not(windows))]
    {
        let _ = prefer_large_pages;
        let layout = std::alloc::Layout::from_size_align(min_4k, SECTOR_SIZE_4K as usize)
            .map_err(|e| TierError::InvalidArgument(e.to_string()))?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(TierError::InvalidArgument("pinned host alloc failed".into()));
        }
        Ok(HostAllocRaw {
            ptr,
            alloc_len: min_4k,
            logical_len: min_4k,
            page_size: SECTOR_SIZE_4K as usize,
            uses_large_pages: false,
        })
    }
}

/// Registers an OS host allocation with `cuMemHostRegister_v2(PORTABLE | DEVICEMAP)` (strictly
/// cached, NEVER `WRITECOMBINED`) and fetches its GPU `CudaDevicePtr`.
fn register_host_alloc_with_cuda(
    ctx: &Arc<CudaContext>,
    raw: &HostAllocRaw,
) -> Result<(CudaDevicePtr, u32), TierError> {
    let flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
    debug_assert_eq!(flags & CU_MEMHOSTALLOC_WRITECOMBINED, 0);

    ctx.make_current()?;
    let api = cuda_host_register_api().ok_or_else(|| {
        TierError::Cuda(CudaError::MissingSymbol {
            symbol: "cuMemHostRegister_v2".into(),
            message: "CUDA Driver API symbol unavailable in loaded driver".into(),
        })
    })?;

    let reg_code =
        unsafe { (api.cu_mem_host_register_v2)(raw.ptr as *mut c_void, raw.alloc_len, flags) };
    ctx.driver().check("cuMemHostRegister_v2", reg_code)?;

    let mut raw_dev: u64 = 0;
    let dev_code = unsafe {
        (ctx.driver().cu_mem_host_get_device_pointer_v2)(
            &mut raw_dev,
            raw.ptr as *mut c_void,
            0,
        )
    };
    if dev_code != CUDA_SUCCESS {
        let _ = unsafe { (api.cu_mem_host_unregister)(raw.ptr as *mut c_void) };
        ctx.driver().check("cuMemHostGetDevicePointer_v2", dev_code)?;
    }

    Ok((CudaDevicePtr(raw_dev), flags))
}

enum ArenaBacking {
    Cuda(PinnedHostBuffer),
    CudaRegistered {
        ctx: Arc<CudaContext>,
        raw: HostAllocRaw,
        dev_ptr: CudaDevicePtr,
        flags: u32,
    },
    Host(HostAllocRaw),
}

unsafe impl Send for ArenaBacking {}
unsafe impl Sync for ArenaBacking {}

impl ArenaBacking {
    fn alloc_cuda_registered(
        ctx: Arc<CudaContext>,
        total_bytes: usize,
        prefer_large_pages: bool,
    ) -> Result<Self, TierError> {
        // 1. Try OS allocation (2 MiB MEM_LARGE_PAGES when requested + privileged, else 4 KiB)
        let mut raw = alloc_host_raw(total_bytes, prefer_large_pages)?;
        match register_host_alloc_with_cuda(&ctx, &raw) {
            Ok((dev_ptr, flags)) => {
                return Ok(Self::CudaRegistered {
                    ctx,
                    raw,
                    dev_ptr,
                    flags,
                });
            }
            Err(_) if raw.uses_large_pages => {
                // Some WDDM driver versions reject cuMemHostRegister on MEM_LARGE_PAGES;
                // silently release and retry with 4 KiB VirtualAlloc + cuMemHostRegister_v2.
                unsafe { raw.free_raw() };
                let mut raw_4k = alloc_host_raw(total_bytes, false)?;
                match register_host_alloc_with_cuda(&ctx, &raw_4k) {
                    Ok((dev_ptr, flags)) => {
                        return Ok(Self::CudaRegistered {
                            ctx,
                            raw: raw_4k,
                            dev_ptr,
                            flags,
                        });
                    }
                    Err(_) => unsafe { raw_4k.free_raw() },
                }
            }
            Err(_) => unsafe { raw.free_raw() },
        }

        // 2. Final fallback: cached `cuMemHostAlloc(DEVICEMAP | PORTABLE)` (NEVER WRITECOMBINED).
        let aligned = align_up_4k(total_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
        let buf = PinnedHostBuffer::alloc_cached_devicemap(ctx, aligned)?;
        Ok(Self::Cuda(buf))
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Cuda(buf) => buf.host_ptr() as *const u8,
            Self::CudaRegistered { raw, .. } | Self::Host(raw) => raw.ptr as *const u8,
        }
    }

    #[inline]
    fn as_mut_ptr_raw(&self) -> *mut u8 {
        match self {
            Self::Cuda(buf) => buf.host_ptr(),
            Self::CudaRegistered { raw, .. } | Self::Host(raw) => raw.ptr,
        }
    }

    #[inline]
    fn dev_ptr_at(&self, offset: u64) -> Option<CudaDevicePtr> {
        match self {
            Self::Cuda(buf) => Some(CudaDevicePtr(buf.dev_ptr().as_raw() + offset)),
            Self::CudaRegistered { dev_ptr, .. } => Some(CudaDevicePtr(dev_ptr.as_raw() + offset)),
            Self::Host(_) => None,
        }
    }

    #[inline]
    fn kind(&self) -> PinnedArenaKind {
        match self {
            Self::Cuda(_) => PinnedArenaKind::CudaCachedDeviceMap,
            Self::CudaRegistered { raw, .. } => {
                if raw.uses_large_pages {
                    PinnedArenaKind::CudaRegisteredLargePages2M
                } else {
                    PinnedArenaKind::CudaRegisteredHost4k
                }
            }
            Self::Host(raw) => {
                #[cfg(windows)]
                {
                    if raw.uses_large_pages {
                        PinnedArenaKind::HostVirtualAllocLargePages2M
                    } else {
                        PinnedArenaKind::HostVirtualAlloc4k
                    }
                }
                #[cfg(not(windows))]
                {
                    let _ = raw;
                    PinnedArenaKind::PortableAligned4k
                }
            }
        }
    }

    #[inline]
    fn logical_len(&self) -> usize {
        match self {
            Self::Cuda(buf) => buf.len(),
            Self::CudaRegistered { raw, .. } | Self::Host(raw) => raw.logical_len,
        }
    }

    #[inline]
    fn allocated_len(&self) -> usize {
        match self {
            Self::Cuda(buf) => buf.len(),
            Self::CudaRegistered { raw, .. } | Self::Host(raw) => raw.alloc_len,
        }
    }

    #[inline]
    fn page_size(&self) -> usize {
        match self {
            Self::Cuda(_) => SECTOR_SIZE_4K as usize,
            Self::CudaRegistered { raw, .. } | Self::Host(raw) => raw.page_size,
        }
    }

    #[inline]
    fn uses_large_pages(&self) -> bool {
        match self {
            Self::Cuda(_) => false,
            Self::CudaRegistered { raw, .. } | Self::Host(raw) => raw.uses_large_pages,
        }
    }

    #[inline]
    fn registration_flags(&self) -> u32 {
        match self {
            Self::Cuda(buf) => buf.alloc_flags(),
            Self::CudaRegistered { flags, .. } => *flags,
            Self::Host(_) => 0,
        }
    }
}

impl Drop for ArenaBacking {
    fn drop(&mut self) {
        match self {
            Self::Cuda(_) => {}
            Self::CudaRegistered {
                ctx, raw, dev_ptr, ..
            } => {
                if !raw.ptr.is_null() {
                    let _ = ctx.make_current();
                    if let Some(api) = cuda_host_register_api() {
                        let _ = unsafe { (api.cu_mem_host_unregister)(raw.ptr as *mut c_void) };
                    }
                    unsafe { raw.free_raw() };
                    *dev_ptr = CudaDevicePtr::null();
                }
            }
            Self::Host(raw) => unsafe { raw.free_raw() },
        }
    }
}

#[repr(align(64))]
struct CachePaddedAtomicU64(AtomicU64);

struct AtomicSlabSlot {
    /// Bit 63 = in-use flag; low 32 bits = monotonic non-zero ABA generation.
    state: AtomicU64,
    /// Intrusive next-free slot index (`FREE_LIST_EMPTY` if tail).
    next_free: AtomicU32,
}

/// Fixed-stride 4 KiB-aligned pinned DDR5 slab allocator (Tier 2 host RAM) with lock-free O(1)
/// zero-fragmentation ABA-guarded slab recycling and optional Windows 2 MiB huge-page +
/// `cuMemHostRegister_v2` backing.
pub struct PinnedRamPool {
    arena_id: u16,
    slab_stride_4k: usize,
    backing: ArenaBacking,
    slots: Box<[AtomicSlabSlot]>,
    /// Packed Treiber stack head: `(aba_tag: u32) << 32 | (slot_index: u32)`.
    free_head: CachePaddedAtomicU64,
    free_count: AtomicUsize,
    peak_used: AtomicUsize,
    total_allocs: AtomicU64,
    total_recycles: AtomicU64,
}

unsafe impl Send for PinnedRamPool {}
unsafe impl Sync for PinnedRamPool {}

impl PinnedRamPool {
    /// Allocates a host-only 4 KiB-aligned pinned DDR5 slab pool (`num_slabs * slab_stride_4k`).
    ///
    /// Automatically attempts Windows 2 MiB `MEM_LARGE_PAGES` when total size is `>=` the OS
    /// large-page minimum (silently falling back to 4 KiB `VirtualAlloc` when
    /// `SeLockMemoryPrivilege` is absent).
    pub fn new_host(
        arena_id: u16,
        num_slabs: usize,
        min_slab_bytes: usize,
    ) -> Result<Self, TierError> {
        let (slab_stride_4k, total) = validate_pool_geometry(num_slabs, min_slab_bytes)?;
        let prefer_large = query_large_page_minimum().is_some_and(|lp| total >= lp);
        let raw = alloc_host_raw(total, prefer_large)?;
        Ok(Self::from_backing(
            arena_id,
            num_slabs,
            slab_stride_4k,
            ArenaBacking::Host(raw),
        ))
    }

    /// Allocates a host DDR5 slab pool explicitly preferring Windows 2 MiB `MEM_LARGE_PAGES`
    /// (rounding the OS reservation up to `GetLargePageMinimum()`), with automatic silent fallback
    /// to 4 KiB `VirtualAlloc` when `SeLockMemoryPrivilege` is absent.
    pub fn new_host_large_pages(
        arena_id: u16,
        num_slabs: usize,
        min_slab_bytes: usize,
    ) -> Result<Self, TierError> {
        let (slab_stride_4k, total) = validate_pool_geometry(num_slabs, min_slab_bytes)?;
        let raw = alloc_host_raw(total, true)?;
        Ok(Self::from_backing(
            arena_id,
            num_slabs,
            slab_stride_4k,
            ArenaBacking::Host(raw),
        ))
    }

    /// Allocates a CUDA cached device-mapped pinned DDR5 slab pool (`CU_MEMHOSTALLOC_DEVICEMAP`,
    /// strictly zero `WRITECOMBINED` so Ryzen 7 9800X3D reads full DDR5 bandwidth from L1/L3).
    pub fn new_cuda_cached_devicemap(
        ctx: Arc<CudaContext>,
        arena_id: u16,
        num_slabs: usize,
        min_slab_bytes: usize,
    ) -> Result<Self, TierError> {
        let (slab_stride_4k, total) = validate_pool_geometry(num_slabs, min_slab_bytes)?;
        let buf = PinnedHostBuffer::alloc_cached_devicemap(ctx, total)?;
        Ok(Self::from_backing(
            arena_id,
            num_slabs,
            slab_stride_4k,
            ArenaBacking::Cuda(buf),
        ))
    }

    /// Allocates a multi-GiB-ready DDR5 slab pool backed by Windows 2 MiB `MEM_LARGE_PAGES`
    /// (with automatic silent fallback to 4 KiB `VirtualAlloc` when `SeLockMemoryPrivilege` is
    /// absent) and registered with CUDA via `cuMemHostRegister_v2(PORTABLE | DEVICEMAP)`
    /// (strictly cached, **NEVER** `WRITECOMBINED`) for zero-TLB-miss PCIe Gen 5 H2D DMA.
    pub fn new_cuda_registered(
        ctx: Arc<CudaContext>,
        arena_id: u16,
        num_slabs: usize,
        min_slab_bytes: usize,
    ) -> Result<Self, TierError> {
        let (slab_stride_4k, total) = validate_pool_geometry(num_slabs, min_slab_bytes)?;
        let backing = ArenaBacking::alloc_cuda_registered(ctx, total, true)?;
        Ok(Self::from_backing(
            arena_id,
            num_slabs,
            slab_stride_4k,
            backing,
        ))
    }

    /// Registers an existing host-only `PinnedRamPool` in-place with CUDA via
    /// `cuMemHostRegister_v2(PORTABLE | DEVICEMAP)` (cached, NEVER `WRITECOMBINED`).
    /// No-op if the pool is already CUDA-pinned.
    pub fn register_with_cuda(&mut self, ctx: Arc<CudaContext>) -> Result<(), TierError> {
        if self.is_cuda_pinned() {
            return Ok(());
        }
        let (dev_ptr, flags) = match &self.backing {
            ArenaBacking::Host(raw) => register_host_alloc_with_cuda(&ctx, raw)?,
            ArenaBacking::Cuda(_) | ArenaBacking::CudaRegistered { .. } => return Ok(()),
        };

        let dummy = ArenaBacking::Host(HostAllocRaw {
            ptr: std::ptr::null_mut(),
            alloc_len: 0,
            logical_len: 0,
            page_size: SECTOR_SIZE_4K as usize,
            uses_large_pages: false,
            #[cfg(windows)]
            is_virtual_alloc: false,
        });
        let mut old = std::mem::replace(&mut self.backing, dummy);
        match old {
            ArenaBacking::Host(ref mut raw) => {
                // Transfer ownership cleanly; nulling `raw.ptr` makes `old`'s Drop a no-op.
                let moved = HostAllocRaw {
                    ptr: raw.ptr,
                    alloc_len: raw.alloc_len,
                    logical_len: raw.logical_len,
                    page_size: raw.page_size,
                    uses_large_pages: raw.uses_large_pages,
                    #[cfg(windows)]
                    is_virtual_alloc: raw.is_virtual_alloc,
                };
                raw.ptr = std::ptr::null_mut();
                self.backing = ArenaBacking::CudaRegistered {
                    ctx,
                    raw: moved,
                    dev_ptr,
                    flags,
                };
                Ok(())
            }
            other => {
                self.backing = other;
                Ok(())
            }
        }
    }

    fn from_backing(
        arena_id: u16,
        num_slabs: usize,
        slab_stride_4k: usize,
        backing: ArenaBacking,
    ) -> Self {
        let mut slots = Vec::with_capacity(num_slabs);
        for i in 0..num_slabs {
            let next = if i + 1 < num_slabs {
                (i + 1) as u32
            } else {
                FREE_LIST_EMPTY
            };
            slots.push(AtomicSlabSlot {
                state: AtomicU64::new(1), // generation=1, in_use=0
                next_free: AtomicU32::new(next),
            });
        }
        let initial_head = if num_slabs > 0 {
            0u64
        } else {
            FREE_LIST_EMPTY as u64
        };
        Self {
            arena_id,
            slab_stride_4k,
            backing,
            slots: slots.into_boxed_slice(),
            free_head: CachePaddedAtomicU64(AtomicU64::new(initial_head)),
            free_count: AtomicUsize::new(num_slabs),
            peak_used: AtomicUsize::new(0),
            total_allocs: AtomicU64::new(0),
            total_recycles: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn arena_id(&self) -> u16 {
        self.arena_id
    }

    #[inline]
    pub fn kind(&self) -> PinnedArenaKind {
        self.backing.kind()
    }

    #[inline]
    pub fn slab_stride_bytes(&self) -> usize {
        self.slab_stride_4k
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.backing.logical_len()
    }

    /// Actual OS/CUDA backing reservation in bytes (may be rounded up to 2 MiB for huge pages).
    #[inline]
    pub fn allocated_backing_bytes(&self) -> usize {
        self.backing.allocated_len()
    }

    /// Backing hardware MMU page size (`2 MiB` when `MEM_LARGE_PAGES` succeeded, else `4 KiB`).
    #[inline]
    pub fn backing_page_size_bytes(&self) -> usize {
        self.backing.page_size()
    }

    /// Number of hardware MMU/TLB pages covering this arena (512x smaller with 2 MiB huge pages).
    #[inline]
    pub fn tlb_page_count(&self) -> usize {
        let ps = self.backing.page_size().max(SECTOR_SIZE_4K as usize);
        self.backing.allocated_len().div_ceil(ps)
    }

    #[inline]
    pub fn uses_large_pages(&self) -> bool {
        self.backing.uses_large_pages()
    }

    #[inline]
    pub fn is_cuda_pinned(&self) -> bool {
        self.backing.kind().is_cuda_pinned()
    }

    /// CUDA host allocation/registration flags (guaranteed `flags & WRITECOMBINED == 0`).
    #[inline]
    pub fn registration_flags(&self) -> u32 {
        self.backing.registration_flags()
    }

    #[inline]
    pub fn capacity_slabs(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn free_slabs(&self) -> usize {
        self.free_count.load(Ordering::Acquire)
    }

    #[inline]
    pub fn used_slabs(&self) -> usize {
        self.slots
            .len()
            .saturating_sub(self.free_count.load(Ordering::Acquire))
    }

    #[inline]
    pub fn peak_used_slabs(&self) -> usize {
        self.peak_used.load(Ordering::Relaxed)
    }

    /// Returns a point-in-time telemetry snapshot of this pinned slab pool.
    pub fn stats(&self) -> PinnedPoolStats {
        let free_slabs = self.free_slabs();
        let capacity_slabs = self.capacity_slabs();
        PinnedPoolStats {
            arena_id: self.arena_id,
            kind: self.kind(),
            page_size_bytes: self.backing_page_size_bytes(),
            tlb_page_count: self.tlb_page_count(),
            uses_large_pages: self.uses_large_pages(),
            is_cuda_pinned: self.is_cuda_pinned(),
            registration_flags: self.registration_flags(),
            slab_stride_bytes: self.slab_stride_4k,
            capacity_slabs,
            used_slabs: capacity_slabs.saturating_sub(free_slabs),
            free_slabs,
            peak_used_slabs: self.peak_used_slabs(),
            total_bytes: self.total_bytes(),
            allocated_backing_bytes: self.allocated_backing_bytes(),
            total_allocs: self.total_allocs.load(Ordering::Relaxed),
            total_recycles: self.total_recycles.load(Ordering::Relaxed),
        }
    }

    /// Allocates one 4 KiB-aligned slab, returning an ABA-safe [`PinnedSlabHandle`].
    pub fn alloc_slab(&mut self) -> Result<PinnedSlabHandle, TierError> {
        self.alloc_slab_lockfree()
    }

    /// Releases a slab, incrementing its generation so stale handles are caught immediately.
    pub fn free_slab(&mut self, handle: PinnedSlabHandle) -> Result<(), TierError> {
        self.free_slab_lockfree(handle)
    }

    /// Lock-free O(1) slab allocation via ABA-tagged Treiber stack (safe across `&PinnedRamPool`).
    pub fn alloc_slab_lockfree(&self) -> Result<PinnedSlabHandle, TierError> {
        let mut head = self.free_head.0.load(Ordering::Acquire);
        loop {
            let idx = head as u32;
            if idx == FREE_LIST_EMPTY {
                return Err(TierError::PinnedPoolExhausted {
                    arena_id: self.arena_id,
                    capacity: self.slots.len(),
                });
            }
            let tag = (head >> 32) as u32;
            let next = self.slots[idx as usize].next_free.load(Ordering::Acquire);
            let new_head = ((tag.wrapping_add(1) as u64) << 32) | (next as u64);
            match self.free_head.0.compare_exchange_weak(
                head,
                new_head,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let slot = &self.slots[idx as usize];
                    let prev_state = slot.state.load(Ordering::Acquire);
                    debug_assert_eq!(prev_state & SLOT_IN_USE_BIT, 0);
                    let generation = prev_state as u32;
                    slot.state
                        .store(SLOT_IN_USE_BIT | (generation as u64), Ordering::Release);

                    let prev_free = self.free_count.fetch_sub(1, Ordering::AcqRel);
                    let now_used = self.slots.len().saturating_sub(prev_free.saturating_sub(1));
                    self.peak_used.fetch_max(now_used, Ordering::Relaxed);
                    self.total_allocs.fetch_add(1, Ordering::Relaxed);

                    return Ok(PinnedSlabHandle {
                        arena_id: self.arena_id,
                        offset: (idx as u64) * (self.slab_stride_4k as u64),
                        byte_len: self.slab_stride_4k as u32,
                        slot_index: idx,
                        generation,
                    });
                }
                Err(observed) => {
                    head = observed;
                    std::hint::spin_loop();
                }
            }
        }
    }

    /// Lock-free O(1) zero-fragmentation slab recycling with atomic ABA generation bump and
    /// double-free rejection (safe across `&PinnedRamPool`).
    pub fn free_slab_lockfree(&self, handle: PinnedSlabHandle) -> Result<(), TierError> {
        if handle.arena_id != self.arena_id {
            return Err(TierError::InvalidArgument(format!(
                "handle arena_id {} != pool arena_id {}",
                handle.arena_id, self.arena_id
            )));
        }
        let slot = self
            .slots
            .get(handle.slot_index as usize)
            .ok_or_else(|| TierError::InvalidArgument("slab slot_index out of bounds".into()))?;

        // Atomically validate ownership + clear IN_USE + bump ABA generation.
        // Guarantees at most one thread can recycle this handle (zero double-push races).
        let expected = SLOT_IN_USE_BIT | (handle.generation as u64);
        let next_gen = next_aba_gen(handle.generation);
        let desired = next_gen as u64;
        if let Err(actual_state) = slot.state.compare_exchange(
            expected,
            desired,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            return Err(TierError::StaleSlotGeneration {
                slot_index: handle.slot_index,
                expected: actual_state as u32,
                actual: handle.generation,
            });
        }

        // Push slot back onto the LIFO ABA-tagged Treiber stack for L3/TLB warmth.
        let mut head = self.free_head.0.load(Ordering::Acquire);
        loop {
            let cur_idx = head as u32;
            let tag = (head >> 32) as u32;
            slot.next_free.store(cur_idx, Ordering::Release);
            let new_head = ((tag.wrapping_add(1) as u64) << 32) | (handle.slot_index as u64);
            match self.free_head.0.compare_exchange_weak(
                head,
                new_head,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.free_count.fetch_add(1, Ordering::AcqRel);
                    self.total_recycles.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                Err(observed) => {
                    head = observed;
                    std::hint::spin_loop();
                }
            }
        }
    }

    /// Lock-free O(1) allocation returning a unique RAII [`PinnedSlabGuard`] that grants safe
    /// concurrent mutable access to its disjoint slab and automatically recycles on drop.
    pub fn acquire_slab_guard(&self) -> Result<PinnedSlabGuard<'_>, TierError> {
        let handle = self.alloc_slab_lockfree()?;
        Ok(PinnedSlabGuard {
            pool: self,
            handle,
            released: false,
        })
    }

    /// Returns an immutable slice into the slab after checking ABA generation validity.
    pub fn slab_slice(&self, handle: PinnedSlabHandle) -> Result<&[u8], TierError> {
        self.validate_handle(handle)?;
        let start = handle.offset as usize;
        let len = handle.byte_len as usize;
        Ok(unsafe { std::slice::from_raw_parts(self.backing.as_ptr().add(start), len) })
    }

    /// Returns a mutable slice into the slab after checking ABA generation validity.
    pub fn slab_mut_slice(&mut self, handle: PinnedSlabHandle) -> Result<&mut [u8], TierError> {
        self.validate_handle(handle)?;
        let start = handle.offset as usize;
        let len = handle.byte_len as usize;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.backing.as_mut_ptr_raw().add(start), len) })
    }

    /// Returns the raw host pointer of an allocated slab after validating its ABA generation.
    ///
    /// # Safety
    /// Caller must uphold Rust aliasing rules across threads when reading or writing through the
    /// returned pointer and must not dereference it after freeing `handle`.
    pub unsafe fn slab_host_ptr(&self, handle: PinnedSlabHandle) -> Result<*mut u8, TierError> {
        self.validate_handle(handle)?;
        Ok(self.backing.as_mut_ptr_raw().add(handle.offset as usize))
    }

    /// Returns the GPU device pointer for zero-copy H2D DMA when backed by CUDA pinned memory.
    pub fn device_ptr(&self, handle: PinnedSlabHandle) -> Result<Option<CudaDevicePtr>, TierError> {
        self.validate_handle(handle)?;
        Ok(self.backing.dev_ptr_at(handle.offset))
    }

    /// Enqueues an async PCIe Gen 5 H2D DMA transfer directly from a slab in this pool to GPU
    /// VRAM (`dst_dev_ptr`) on `stream` via `cuMemcpyHtoDAsync_v2`.
    ///
    /// # Safety
    /// `dst_dev_ptr` must reference at least `byte_len` valid writable device bytes in `stream`'s
    /// CUDA context, and the slab must remain live and unmodified until `stream` finishes the copy.
    pub unsafe fn copy_slab_to_device_async(
        &self,
        handle: PinnedSlabHandle,
        dst_dev_ptr: CudaDevicePtr,
        byte_len: usize,
        stream: &CudaStream,
    ) -> Result<(), TierError> {
        self.validate_handle(handle)?;
        if byte_len > handle.byte_len as usize {
            return Err(TierError::InvalidArgument(format!(
                "copy_slab_to_device_async: byte_len {byte_len} > slab len {}",
                handle.byte_len
            )));
        }
        if byte_len == 0 {
            return Ok(());
        }
        let ctx = stream.context();
        ctx.make_current()?;
        let src_ptr = self.backing.as_ptr().add(handle.offset as usize) as *const c_void;
        ctx.driver().check("cuMemcpyHtoDAsync_v2(PinnedRamPool)", {
            (ctx.driver().cu_memcpy_htod_async_v2)(
                dst_dev_ptr.as_raw(),
                src_ptr,
                byte_len,
                stream.raw().as_raw(),
            )
        })?;
        Ok(())
    }

    fn validate_handle(&self, handle: PinnedSlabHandle) -> Result<(), TierError> {
        if handle.arena_id != self.arena_id {
            return Err(TierError::InvalidArgument(format!(
                "handle arena_id {} != pool arena_id {}",
                handle.arena_id, self.arena_id
            )));
        }
        let slot = self
            .slots
            .get(handle.slot_index as usize)
            .ok_or_else(|| TierError::InvalidArgument("slab slot_index out of bounds".into()))?;
        let state = slot.state.load(Ordering::Acquire);
        let in_use = (state & SLOT_IN_USE_BIT) != 0;
        let current_gen = state as u32;
        if !in_use || current_gen != handle.generation {
            return Err(TierError::StaleSlotGeneration {
                slot_index: handle.slot_index,
                expected: current_gen,
                actual: handle.generation,
            });
        }
        let expected_offset = (handle.slot_index as u64) * (self.slab_stride_4k as u64);
        if handle.offset != expected_offset || handle.byte_len as usize > self.slab_stride_4k {
            return Err(TierError::InvalidArgument(
                "corrupted PinnedSlabHandle offset or byte_len".into(),
            ));
        }
        Ok(())
    }
}

/// Unique RAII ownership guard for one disjoint slab in [`PinnedRamPool`].
///
/// Enables sound concurrent multi-threaded slab writes over `&PinnedRamPool` and guarantees
/// lock-free O(1) recycling on drop (unless explicitly detached via [`Self::into_handle`]).
pub struct PinnedSlabGuard<'a> {
    pool: &'a PinnedRamPool,
    handle: PinnedSlabHandle,
    released: bool,
}

impl<'a> PinnedSlabGuard<'a> {
    #[inline]
    pub fn handle(&self) -> PinnedSlabHandle {
        self.handle
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.handle.byte_len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.handle.byte_len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        let start = self.handle.offset as usize;
        let len = self.handle.byte_len as usize;
        unsafe { std::slice::from_raw_parts(self.pool.backing.as_ptr().add(start), len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let start = self.handle.offset as usize;
        let len = self.handle.byte_len as usize;
        unsafe {
            std::slice::from_raw_parts_mut(self.pool.backing.as_mut_ptr_raw().add(start), len)
        }
    }

    #[inline]
    pub fn device_ptr(&self) -> Option<CudaDevicePtr> {
        self.pool.backing.dev_ptr_at(self.handle.offset)
    }

    /// Enqueues an async H2D DMA from this owned slab into `dst_buf` on `stream`.
    pub fn copy_to_buffer_async(
        &self,
        dst_buf: &CudaDeviceBuffer,
        byte_len: usize,
        stream: &CudaStream,
    ) -> Result<(), TierError> {
        if byte_len > dst_buf.len() {
            return Err(TierError::InvalidArgument(format!(
                "copy_to_buffer_async: byte_len {byte_len} > dst buffer len {}",
                dst_buf.len()
            )));
        }
        unsafe {
            self.pool
                .copy_slab_to_device_async(self.handle, dst_buf.dev_ptr(), byte_len, stream)
        }
    }

    /// Detaches the underlying [`PinnedSlabHandle`] from RAII drop; the caller must later call
    /// `PinnedRamPool::free_slab` or `PinnedRamPool::free_slab_lockfree`.
    pub fn into_handle(mut self) -> PinnedSlabHandle {
        self.released = true;
        self.handle
    }
}

impl Drop for PinnedSlabGuard<'_> {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.pool.free_slab_lockfree(self.handle);
        }
    }
}

fn validate_pool_geometry(
    num_slabs: usize,
    min_slab_bytes: usize,
) -> Result<(usize, usize), TierError> {
    if num_slabs >= FREE_LIST_EMPTY as usize {
        return Err(TierError::InvalidArgument(format!(
            "num_slabs {num_slabs} exceeds lock-free index capacity"
        )));
    }
    let slab_stride_4k = align_up_4k(min_slab_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
    if slab_stride_4k > u32::MAX as usize {
        return Err(TierError::InvalidArgument(format!(
            "slab_stride_4k {slab_stride_4k} exceeds u32::MAX"
        )));
    }
    let total = num_slabs
        .checked_mul(slab_stride_4k)
        .ok_or_else(|| TierError::InvalidArgument("pinned pool byte size overflow".into()))?;
    Ok((slab_stride_4k, total))
}

// ============================================================================
// Lock-Free O(1) Double/Multi-Buffered PCIe Gen 5 H2D Transfer Staging Ring
// ============================================================================

/// ABA-safe, pointer-free receipt for an in-flight async H2D DMA transfer staged in [`StagingRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StagingTicket {
    pub slot_index: u32,
    pub generation: u32,
    pub byte_len: usize,
    pub dst_dev_ptr: u64,
}

/// Telemetry snapshot for [`StagingRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingRingStats {
    pub kind: PinnedArenaKind,
    pub page_size_bytes: usize,
    pub uses_large_pages: bool,
    pub is_cuda_pinned: bool,
    pub registration_flags: u32,
    pub num_slots: usize,
    pub slot_stride_bytes: usize,
    pub total_bytes: usize,
    pub free_slots: usize,
    pub writing_slots: usize,
    pub in_flight_slots: usize,
    pub transfers_submitted: u64,
    pub transfers_completed: u64,
    pub bytes_transferred: u64,
    pub reclaim_stalls: u64,
}

#[repr(align(64))]
struct StagingSlot {
    /// Packed `(generation: u32) << 32 | (ev_readers: u16) << 4 | state`.
    state_gen: AtomicU64,
    offset: u64,
    valid_bytes: AtomicUsize,
    dst_dev_ptr: AtomicU64,
    dma_done: Option<CudaEvent>,
}

/// Unwind-safe RAII token ensuring a slot transitioned to `RECLAIMING` can never wedge if
/// `cuEventSynchronize` returns an error or unwinds.
struct ReclaimLease<'a> {
    slot: &'a StagingSlot,
    generation: u32,
    committed: bool,
}

impl<'a> ReclaimLease<'a> {
    #[inline]
    fn commit_free(mut self) {
        let next_gen = next_aba_gen(self.generation);
        self.slot.state_gen.store(
            pack_staging_state(next_gen, 0, STAGING_STATE_FREE),
            Ordering::Release,
        );
        self.committed = true;
    }

    #[inline]
    fn commit_writing(mut self) -> u32 {
        let next_gen = next_aba_gen(self.generation);
        self.slot.state_gen.store(
            pack_staging_state(next_gen, 0, STAGING_STATE_WRITING),
            Ordering::Release,
        );
        self.committed = true;
        next_gen
    }
}

impl Drop for ReclaimLease<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.slot.state_gen.store(
                pack_staging_state(self.generation, 0, STAGING_STATE_IN_FLIGHT),
                Ordering::Release,
            );
        }
    }
}

/// RAII pin holding one `ev_readers` refcount on an `IN_FLIGHT` slot so `cuStreamWaitEvent`
/// can never race with reclamation or `cuEventRecord` reuse.
struct EventReaderPin<'a> {
    slot: &'a StagingSlot,
}

impl Drop for EventReaderPin<'_> {
    fn drop(&mut self) {
        self.slot
            .state_gen
            .fetch_sub(STAGING_READER_UNIT, Ordering::Release);
    }
}

/// Lock-free O(1) double/multi-buffered PCIe Gen 5 H2D transfer staging ring with ABA generation
/// guards, cache-line-padded per-slot states, atomic `CUevent` race protection, and pre-allocated
/// timing-disabled `CudaEvent`s.
///
/// Backed by Windows 2 MiB `MEM_LARGE_PAGES` (automatic silent 4 KiB fallback when
/// `SeLockMemoryPrivilege` is absent) + cached `cuMemHostRegister_v2(PORTABLE | DEVICEMAP)`
/// (NEVER `WRITECOMBINED`) so overlapped async expert streaming saturates PCIe Gen 5 x16 H2D DMA.
pub struct StagingRing {
    ctx: Option<Arc<CudaContext>>,
    slot_stride_bytes: usize,
    slot_mask: u64,
    /// Dropped AFTER `Drop::drop` synchronizes all in-flight DMA events, BEFORE `backing` unpins.
    slots: Box<[StagingSlot]>,
    backing: ArenaBacking,
    acquire_cursor: CachePaddedAtomicU64,
    reclaim_cursor: CachePaddedAtomicU64,
    transfers_submitted: AtomicU64,
    transfers_completed: AtomicU64,
    bytes_transferred: AtomicU64,
    reclaim_stalls: AtomicU64,
}

unsafe impl Send for StagingRing {}
unsafe impl Sync for StagingRing {}

impl StagingRing {
    /// Allocates a double-buffered (2-slot) CUDA-pinned PCIe Gen 5 H2D staging ring using 2 MiB
    /// huge pages + `cuMemHostRegister_v2(PORTABLE | DEVICEMAP)` (with automatic 4 KiB fallback).
    pub fn new_double_buffered(
        ctx: Arc<CudaContext>,
        min_slot_bytes: usize,
    ) -> Result<Self, TierError> {
        Self::new_cuda(ctx, 2, min_slot_bytes)
    }

    /// Allocates a CUDA-pinned `num_slots`-deep (`num_slots >= 2`) lock-free PCIe Gen 5 H2D
    /// staging ring backed by huge-page `MEM_LARGE_PAGES` + `cuMemHostRegister_v2` (cached,
    /// strictly zero `WRITECOMBINED`, automatic silent 4 KiB / `PinnedHostBuffer` fallback).
    pub fn new_cuda(
        ctx: Arc<CudaContext>,
        num_slots: usize,
        min_slot_bytes: usize,
    ) -> Result<Self, TierError> {
        if num_slots < 2 {
            return Err(TierError::InvalidArgument(
                "StagingRing requires num_slots >= 2 for double-buffered async DMA".into(),
            ));
        }
        let slot_stride_bytes =
            align_up_4k(min_slot_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
        let total_bytes = num_slots
            .checked_mul(slot_stride_bytes)
            .ok_or_else(|| TierError::InvalidArgument("StagingRing byte size overflow".into()))?;
        let backing = ArenaBacking::alloc_cuda_registered(Arc::clone(&ctx), total_bytes, true)?;

        let mut slots = Vec::with_capacity(num_slots);
        for i in 0..num_slots {
            // Timing-disabled events minimize WDDM driver overhead in high-rate DMA loops.
            let event = CudaEvent::new(Arc::clone(&ctx), false)?;
            slots.push(StagingSlot {
                state_gen: AtomicU64::new(pack_staging_state(1, 0, STAGING_STATE_FREE)),
                offset: (i as u64) * (slot_stride_bytes as u64),
                valid_bytes: AtomicUsize::new(0),
                dst_dev_ptr: AtomicU64::new(0),
                dma_done: Some(event),
            });
        }

        Ok(Self::from_parts(
            Some(ctx),
            slot_stride_bytes,
            slots,
            backing,
        ))
    }

    /// Allocates a pure-host `num_slots`-deep (`num_slots >= 2`) lock-free staging ring without
    /// requiring a CUDA device (for CPU-side testing or non-GPU staging pipelines).
    pub fn new_host(num_slots: usize, min_slot_bytes: usize) -> Result<Self, TierError> {
        if num_slots < 2 {
            return Err(TierError::InvalidArgument(
                "StagingRing requires num_slots >= 2 for double-buffered staging".into(),
            ));
        }
        let slot_stride_bytes =
            align_up_4k(min_slot_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
        let total_bytes = num_slots
            .checked_mul(slot_stride_bytes)
            .ok_or_else(|| TierError::InvalidArgument("StagingRing byte size overflow".into()))?;
        let prefer_large = query_large_page_minimum().is_some_and(|lp| total_bytes >= lp);
        let raw = alloc_host_raw(total_bytes, prefer_large)?;

        let mut slots = Vec::with_capacity(num_slots);
        for i in 0..num_slots {
            slots.push(StagingSlot {
                state_gen: AtomicU64::new(pack_staging_state(1, 0, STAGING_STATE_FREE)),
                offset: (i as u64) * (slot_stride_bytes as u64),
                valid_bytes: AtomicUsize::new(0),
                dst_dev_ptr: AtomicU64::new(0),
                dma_done: None,
            });
        }

        Ok(Self::from_parts(
            None,
            slot_stride_bytes,
            slots,
            ArenaBacking::Host(raw),
        ))
    }

    fn from_parts(
        ctx: Option<Arc<CudaContext>>,
        slot_stride_bytes: usize,
        slots: Vec<StagingSlot>,
        backing: ArenaBacking,
    ) -> Self {
        let num_slots = slots.len();
        let slot_mask = if num_slots.is_power_of_two() {
            (num_slots - 1) as u64
        } else {
            0
        };
        Self {
            ctx,
            slot_stride_bytes,
            slot_mask,
            slots: slots.into_boxed_slice(),
            backing,
            acquire_cursor: CachePaddedAtomicU64(AtomicU64::new(0)),
            reclaim_cursor: CachePaddedAtomicU64(AtomicU64::new(0)),
            transfers_submitted: AtomicU64::new(0),
            transfers_completed: AtomicU64::new(0),
            bytes_transferred: AtomicU64::new(0),
            reclaim_stalls: AtomicU64::new(0),
        }
    }

    #[inline]
    fn slot_index_for(&self, cursor: u64) -> usize {
        if self.slot_mask != 0 {
            (cursor & self.slot_mask) as usize
        } else {
            (cursor as usize) % self.slots.len()
        }
    }

    #[inline]
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn slot_stride_bytes(&self) -> usize {
        self.slot_stride_bytes
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.backing.logical_len()
    }

    #[inline]
    pub fn kind(&self) -> PinnedArenaKind {
        self.backing.kind()
    }

    #[inline]
    pub fn backing_page_size_bytes(&self) -> usize {
        self.backing.page_size()
    }

    #[inline]
    pub fn uses_large_pages(&self) -> bool {
        self.backing.uses_large_pages()
    }

    #[inline]
    pub fn is_cuda_pinned(&self) -> bool {
        self.backing.kind().is_cuda_pinned()
    }

    #[inline]
    pub fn registration_flags(&self) -> u32 {
        self.backing.registration_flags()
    }

    /// Non-blocking lock-free harvest of any in-flight CUDA DMA slots whose events have completed.
    /// Exclusively claims `IN_FLIGHT (readers=0) -> RECLAIMING` before querying `cuEventQuery`,
    /// bumping the ABA generation before transitioning to `FREE`.
    pub fn poll_reclaim(&self) -> usize {
        let mut reclaimed = 0usize;
        let n = self.slots.len();
        let start = self.reclaim_cursor.0.load(Ordering::Relaxed);
        for probe in 0..n {
            let cursor = start.wrapping_add(probe as u64);
            let idx = self.slot_index_for(cursor);
            let slot = &self.slots[idx];
            if slot.dma_done.is_none() {
                continue;
            }
            let sg = slot.state_gen.load(Ordering::Acquire);
            if unpack_staging_state(sg) != STAGING_STATE_IN_FLIGHT || unpack_staging_readers(sg) != 0
            {
                continue;
            }
            let gen = unpack_staging_gen(sg);
            let reclaiming = pack_staging_state(gen, 0, STAGING_STATE_RECLAIMING);
            if slot
                .state_gen
                .compare_exchange(sg, reclaiming, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }
            let lease = ReclaimLease {
                slot,
                generation: gen,
                committed: false,
            };
            if let Some(ref ev) = slot.dma_done {
                if matches!(ev.is_complete(), Ok(true)) {
                    lease.commit_free();
                    self.transfers_completed.fetch_add(1, Ordering::Relaxed);
                    self.reclaim_cursor
                        .0
                        .store(cursor.wrapping_add(1), Ordering::Relaxed);
                    reclaimed += 1;
                }
            }
        }
        reclaimed
    }

    /// Lock-free O(1) non-blocking attempt to acquire a free staging slot for CPU/NVMe writing.
    ///
    /// Automatically performs a non-blocking `poll_reclaim()` if all slots initially appear busy.
    pub fn try_acquire_slot(&self) -> Option<StagingWriteGuard<'_>> {
        if let Some(g) = self.try_claim_free_slot_once() {
            return Some(g);
        }
        if self.poll_reclaim() > 0 {
            return self.try_claim_free_slot_once();
        }
        None
    }

    fn try_claim_free_slot_once(&self) -> Option<StagingWriteGuard<'_>> {
        let n = self.slots.len();
        let start = self.acquire_cursor.0.load(Ordering::Relaxed);
        for probe in 0..n {
            let cursor = start.wrapping_add(probe as u64);
            let idx = self.slot_index_for(cursor);
            let slot = &self.slots[idx];
            let sg = slot.state_gen.load(Ordering::Acquire);
            if unpack_staging_state(sg) != STAGING_STATE_FREE {
                continue;
            }
            let gen = unpack_staging_gen(sg);
            let desired = pack_staging_state(gen, 0, STAGING_STATE_WRITING);
            if slot
                .state_gen
                .compare_exchange(sg, desired, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.acquire_cursor
                    .0
                    .store(cursor.wrapping_add(1), Ordering::Relaxed);
                return Some(StagingWriteGuard {
                    ring: self,
                    slot_index: idx as u32,
                    generation: gen,
                    submitted: false,
                });
            }
        }
        None
    }

    /// Acquires a staging slot in O(1) without stalling when a free or completed slot exists;
    /// if every slot is currently `IN_FLIGHT`, synchronizes ONLY the oldest in-flight slot's
    /// `CudaEvent` and directly hands it off (`RECLAIMING -> WRITING`) in one atomic transition so
    /// newer transfers keep overlapping on the PCIe Gen 5 Copy Engine!
    pub fn acquire_slot_blocking(&self) -> Result<StagingWriteGuard<'_>, TierError> {
        loop {
            if let Some(guard) = self.try_acquire_slot() {
                return Ok(guard);
            }
            self.reclaim_stalls.fetch_add(1, Ordering::Relaxed);

            // Synchronize ONLY the oldest in-flight CUDA slot and directly claim it for writing.
            let n = self.slots.len();
            let start = self.reclaim_cursor.0.load(Ordering::Relaxed);
            for probe in 0..n {
                let cursor = start.wrapping_add(probe as u64);
                let idx = self.slot_index_for(cursor);
                let slot = &self.slots[idx];
                let Some(ref ev) = slot.dma_done else {
                    continue;
                };
                let sg = slot.state_gen.load(Ordering::Acquire);
                if unpack_staging_state(sg) != STAGING_STATE_IN_FLIGHT
                    || unpack_staging_readers(sg) != 0
                {
                    continue;
                }
                let gen = unpack_staging_gen(sg);
                let reclaiming = pack_staging_state(gen, 0, STAGING_STATE_RECLAIMING);
                if slot
                    .state_gen
                    .compare_exchange(sg, reclaiming, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    continue;
                }
                let lease = ReclaimLease {
                    slot,
                    generation: gen,
                    committed: false,
                };
                ev.synchronize()?;
                let new_gen = lease.commit_writing();
                self.transfers_completed.fetch_add(1, Ordering::Relaxed);
                self.reclaim_cursor
                    .0
                    .store(cursor.wrapping_add(1), Ordering::Relaxed);
                self.acquire_cursor
                    .0
                    .store(cursor.wrapping_add(1), Ordering::Relaxed);
                return Ok(StagingWriteGuard {
                    ring: self,
                    slot_index: idx as u32,
                    generation: new_gen,
                    submitted: false,
                });
            }
            std::thread::yield_now();
        }
    }

    /// Inserts a GPU-side dependency (`cuStreamWaitEvent`) so `compute_stream` waits for the
    /// staged H2D DMA `ticket` to complete on-device with **zero CPU stall**.
    ///
    /// Atomically pins `ev_readers` so the slot cannot be reclaimed/re-recorded during
    /// `cuStreamWaitEvent`. Rejects stale tickets with [`TierError::StaleSlotGeneration`].
    pub fn stream_wait_ticket(
        &self,
        compute_stream: &CudaStream,
        ticket: StagingTicket,
    ) -> Result<(), TierError> {
        let slot = self
            .slots
            .get(ticket.slot_index as usize)
            .ok_or_else(|| TierError::InvalidArgument("StagingTicket slot_index out of bounds".into()))?;
        let Some(ref ev) = slot.dma_done else {
            return Err(TierError::InvalidArgument(
                "stream_wait_ticket requires a CUDA-backed StagingRing".into(),
            ));
        };

        // Atomically pin `ev_readers += 1` while `state == IN_FLIGHT && gen == ticket.generation`.
        let _pin = loop {
            let sg = slot.state_gen.load(Ordering::Acquire);
            let gen = unpack_staging_gen(sg);
            let state = unpack_staging_state(sg);
            if gen != ticket.generation {
                return Err(TierError::StaleSlotGeneration {
                    slot_index: ticket.slot_index,
                    expected: gen,
                    actual: ticket.generation,
                });
            }
            match state {
                STAGING_STATE_IN_FLIGHT => {
                    let readers = unpack_staging_readers(sg);
                    if readers == u16::MAX {
                        std::hint::spin_loop();
                        continue;
                    }
                    let desired = pack_staging_state(gen, readers + 1, STAGING_STATE_IN_FLIGHT);
                    if slot
                        .state_gen
                        .compare_exchange_weak(sg, desired, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        break EventReaderPin { slot };
                    }
                }
                STAGING_STATE_RECLAIMING => {
                    // Brief concurrent `poll_reclaim` probe in flight; spin until it finishes.
                    std::hint::spin_loop();
                }
                _ => {
                    return Err(TierError::StaleSlotGeneration {
                        slot_index: ticket.slot_index,
                        expected: gen,
                        actual: ticket.generation,
                    });
                }
            }
        };

        compute_stream.wait_event(ev)?;
        Ok(())
    }

    /// Synchronizes a specific in-flight `ticket` on the host and recycles its slot with a bumped
    /// ABA generation. Rejects stale/already-reclaimed tickets with
    /// [`TierError::StaleSlotGeneration`].
    pub fn wait_ticket(&self, ticket: StagingTicket) -> Result<(), TierError> {
        let slot = self
            .slots
            .get(ticket.slot_index as usize)
            .ok_or_else(|| TierError::InvalidArgument("StagingTicket slot_index out of bounds".into()))?;
        let lease = self.claim_reclaim_for_ticket(slot, ticket)?;
        if let Some(ref ev) = slot.dma_done {
            ev.synchronize()?;
        }
        lease.commit_free();
        self.transfers_completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Completes and recycles a host-staged ticket (for host-only rings without CUDA events).
    /// Rejects stale tickets with [`TierError::StaleSlotGeneration`].
    pub fn complete_host_ticket(&self, ticket: StagingTicket) -> Result<(), TierError> {
        if self.ctx.is_some() {
            return self.wait_ticket(ticket);
        }
        let slot = self
            .slots
            .get(ticket.slot_index as usize)
            .ok_or_else(|| TierError::InvalidArgument("StagingTicket slot_index out of bounds".into()))?;
        let lease = self.claim_reclaim_for_ticket(slot, ticket)?;
        lease.commit_free();
        self.transfers_completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn claim_reclaim_for_ticket<'a>(
        &self,
        slot: &'a StagingSlot,
        ticket: StagingTicket,
    ) -> Result<ReclaimLease<'a>, TierError> {
        loop {
            let sg = slot.state_gen.load(Ordering::Acquire);
            let gen = unpack_staging_gen(sg);
            let state = unpack_staging_state(sg);
            if gen != ticket.generation {
                return Err(TierError::StaleSlotGeneration {
                    slot_index: ticket.slot_index,
                    expected: gen,
                    actual: ticket.generation,
                });
            }
            match state {
                STAGING_STATE_IN_FLIGHT => {
                    if unpack_staging_readers(sg) != 0 {
                        std::hint::spin_loop();
                        continue;
                    }
                    let desired = pack_staging_state(gen, 0, STAGING_STATE_RECLAIMING);
                    if slot
                        .state_gen
                        .compare_exchange_weak(sg, desired, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        return Ok(ReclaimLease {
                            slot,
                            generation: gen,
                            committed: false,
                        });
                    }
                }
                STAGING_STATE_RECLAIMING => {
                    std::hint::spin_loop();
                }
                _ => {
                    return Err(TierError::StaleSlotGeneration {
                        slot_index: ticket.slot_index,
                        expected: gen,
                        actual: ticket.generation,
                    });
                }
            }
        }
    }

    /// Synchronizes and recycles every currently `IN_FLIGHT` DMA transfer in the ring.
    pub fn synchronize_all(&self) -> Result<(), TierError> {
        for slot in self.slots.iter() {
            loop {
                let sg = slot.state_gen.load(Ordering::Acquire);
                let state = unpack_staging_state(sg);
                if state == STAGING_STATE_FREE || state == STAGING_STATE_WRITING {
                    break;
                }
                if state == STAGING_STATE_RECLAIMING || unpack_staging_readers(sg) != 0 {
                    std::hint::spin_loop();
                    continue;
                }
                let gen = unpack_staging_gen(sg);
                let desired = pack_staging_state(gen, 0, STAGING_STATE_RECLAIMING);
                if slot
                    .state_gen
                    .compare_exchange_weak(sg, desired, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    let lease = ReclaimLease {
                        slot,
                        generation: gen,
                        committed: false,
                    };
                    if let Some(ref ev) = slot.dma_done {
                        ev.synchronize()?;
                    }
                    lease.commit_free();
                    self.transfers_completed.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
        }
        Ok(())
    }

    /// Returns a point-in-time telemetry snapshot of this staging ring.
    pub fn stats(&self) -> StagingRingStats {
        let mut free_slots = 0usize;
        let mut writing_slots = 0usize;
        let mut in_flight_slots = 0usize;
        for slot in self.slots.iter() {
            match unpack_staging_state(slot.state_gen.load(Ordering::Acquire)) {
                STAGING_STATE_FREE => free_slots += 1,
                STAGING_STATE_WRITING => writing_slots += 1,
                STAGING_STATE_IN_FLIGHT | STAGING_STATE_RECLAIMING => in_flight_slots += 1,
                _ => {}
            }
        }
        StagingRingStats {
            kind: self.kind(),
            page_size_bytes: self.backing_page_size_bytes(),
            uses_large_pages: self.uses_large_pages(),
            is_cuda_pinned: self.is_cuda_pinned(),
            registration_flags: self.registration_flags(),
            num_slots: self.slots.len(),
            slot_stride_bytes: self.slot_stride_bytes,
            total_bytes: self.total_bytes(),
            free_slots,
            writing_slots,
            in_flight_slots,
            transfers_submitted: self.transfers_submitted.load(Ordering::Relaxed),
            transfers_completed: self.transfers_completed.load(Ordering::Relaxed),
            bytes_transferred: self.bytes_transferred.load(Ordering::Relaxed),
            reclaim_stalls: self.reclaim_stalls.load(Ordering::Relaxed),
        }
    }
}

impl Drop for StagingRing {
    fn drop(&mut self) {
        // Ensure no GPU Copy Engine DMA is still reading from our pinned host memory before
        // `ArenaBacking::drop` unregisters and frees the virtual address range.
        let _ = self.synchronize_all();
    }
}

/// Unique RAII write lease over one pinned staging slot in [`StagingRing`].
///
/// Dropping this guard without calling `submit_*` atomically releases the slot back to `FREE`
/// (bumping its ABA generation) so errors never leak staging capacity.
pub struct StagingWriteGuard<'a> {
    ring: &'a StagingRing,
    slot_index: u32,
    generation: u32,
    submitted: bool,
}

impl<'a> StagingWriteGuard<'a> {
    #[inline]
    pub fn slot_index(&self) -> u32 {
        self.slot_index
    }

    #[inline]
    pub fn generation(&self) -> u32 {
        self.generation
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.ring.slot_stride_bytes
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        let offset = self.ring.slots[self.slot_index as usize].offset as usize;
        unsafe {
            std::slice::from_raw_parts(
                self.ring.backing.as_ptr().add(offset),
                self.ring.slot_stride_bytes,
            )
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let offset = self.ring.slots[self.slot_index as usize].offset as usize;
        unsafe {
            std::slice::from_raw_parts_mut(
                self.ring.backing.as_mut_ptr_raw().add(offset),
                self.ring.slot_stride_bytes,
            )
        }
    }

    #[inline]
    pub fn device_ptr(&self) -> Option<CudaDevicePtr> {
        let offset = self.ring.slots[self.slot_index as usize].offset;
        self.ring.backing.dev_ptr_at(offset)
    }

    /// Copies `src` into the start of this pinned staging slot, returning `src.len()`.
    pub fn copy_from_slice(&mut self, src: &[u8]) -> Result<usize, TierError> {
        if src.len() > self.ring.slot_stride_bytes {
            return Err(TierError::InvalidArgument(format!(
                "staging payload {} B exceeds slot capacity {} B",
                src.len(),
                self.ring.slot_stride_bytes
            )));
        }
        self.as_mut_slice()[..src.len()].copy_from_slice(src);
        Ok(src.len())
    }

    /// Submits an async PCIe Gen 5 H2D DMA from this staging slot into `dst_buf` on `dma_stream`
    /// and records the slot's pre-allocated `CudaEvent`.
    pub fn submit_to_buffer_async(
        self,
        dst_buf: &CudaDeviceBuffer,
        byte_len: usize,
        dma_stream: &CudaStream,
    ) -> Result<StagingTicket, TierError> {
        if byte_len > dst_buf.len() {
            return Err(TierError::InvalidArgument(format!(
                "submit_to_buffer_async: byte_len {byte_len} > dst buffer len {}",
                dst_buf.len()
            )));
        }
        unsafe { self.submit_h2d_async(dst_buf.dev_ptr(), byte_len, dma_stream) }
    }

    /// Submits an async PCIe Gen 5 H2D DMA (`cuMemcpyHtoDAsync_v2`) from this staging slot to
    /// raw GPU address `dst_dev_ptr` on `dma_stream` and records the slot's completion event.
    ///
    /// # Safety
    /// `dst_dev_ptr` must point to at least `byte_len` valid writable GPU VRAM bytes in
    /// `dma_stream`'s CUDA context.
    pub unsafe fn submit_h2d_async(
        mut self,
        dst_dev_ptr: CudaDevicePtr,
        byte_len: usize,
        dma_stream: &CudaStream,
    ) -> Result<StagingTicket, TierError> {
        if byte_len > self.ring.slot_stride_bytes {
            return Err(TierError::InvalidArgument(format!(
                "submit_h2d_async: byte_len {byte_len} > slot capacity {}",
                self.ring.slot_stride_bytes
            )));
        }
        let slot = &self.ring.slots[self.slot_index as usize];
        let Some(ref ev) = slot.dma_done else {
            return Err(TierError::InvalidArgument(
                "submit_h2d_async requires a CUDA-backed StagingRing".into(),
            ));
        };

        let ctx = dma_stream.context();
        ctx.make_current()?;
        if byte_len > 0 {
            let src_ptr = self.ring.backing.as_ptr().add(slot.offset as usize) as *const c_void;
            ctx.driver().check("cuMemcpyHtoDAsync_v2(StagingRing)", {
                (ctx.driver().cu_memcpy_htod_async_v2)(
                    dst_dev_ptr.as_raw(),
                    src_ptr,
                    byte_len,
                    dma_stream.raw().as_raw(),
                )
            })?;
        }
        // CRITICAL: Record event BEFORE publishing IN_FLIGHT state so concurrent poll_reclaim
        // can never observe an unrecorded event returning CUDA_SUCCESS prematurely.
        dma_stream.record_event(ev)?;

        slot.valid_bytes.store(byte_len, Ordering::Relaxed);
        slot.dst_dev_ptr
            .store(dst_dev_ptr.as_raw(), Ordering::Relaxed);
        slot.state_gen.store(
            pack_staging_state(self.generation, 0, STAGING_STATE_IN_FLIGHT),
            Ordering::Release,
        );

        self.submitted = true;
        self.ring.transfers_submitted.fetch_add(1, Ordering::Relaxed);
        self.ring
            .bytes_transferred
            .fetch_add(byte_len as u64, Ordering::Relaxed);

        Ok(StagingTicket {
            slot_index: self.slot_index,
            generation: self.generation,
            byte_len,
            dst_dev_ptr: dst_dev_ptr.as_raw(),
        })
    }

    /// Transitions a host-only staging slot to `IN_FLIGHT` for software/test pipelines without a
    /// CUDA stream (paired with [`StagingRing::complete_host_ticket`]).
    pub fn submit_host_staged(
        mut self,
        dst_tag: u64,
        byte_len: usize,
    ) -> Result<StagingTicket, TierError> {
        if self.ring.ctx.is_some() {
            return Err(TierError::InvalidArgument(
                "submit_host_staged is only valid on host-only StagingRing".into(),
            ));
        }
        if byte_len > self.ring.slot_stride_bytes {
            return Err(TierError::InvalidArgument(format!(
                "submit_host_staged: byte_len {byte_len} > slot capacity {}",
                self.ring.slot_stride_bytes
            )));
        }
        let slot = &self.ring.slots[self.slot_index as usize];
        slot.valid_bytes.store(byte_len, Ordering::Relaxed);
        slot.dst_dev_ptr.store(dst_tag, Ordering::Relaxed);
        slot.state_gen.store(
            pack_staging_state(self.generation, 0, STAGING_STATE_IN_FLIGHT),
            Ordering::Release,
        );
        self.submitted = true;
        self.ring.transfers_submitted.fetch_add(1, Ordering::Relaxed);
        self.ring
            .bytes_transferred
            .fetch_add(byte_len as u64, Ordering::Relaxed);
        Ok(StagingTicket {
            slot_index: self.slot_index,
            generation: self.generation,
            byte_len,
            dst_dev_ptr: dst_tag,
        })
    }
}

impl Drop for StagingWriteGuard<'_> {
    fn drop(&mut self) {
        if !self.submitted {
            let slot = &self.ring.slots[self.slot_index as usize];
            let next_gen = next_aba_gen(self.generation);
            slot.state_gen.store(
                pack_staging_state(next_gen, 0, STAGING_STATE_FREE),
                Ordering::Release,
            );
        }
    }
}

// Compile-time proofs: Send + Sync safety across pools, rings, handles, and ExpertResidency.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    const fn assert_copy_send_sync<T: Send + Sync + Copy>() {}
    assert_send_sync::<PinnedRamPool>();
    assert_send_sync::<StagingRing>();
    assert_copy_send_sync::<PinnedSlabHandle>();
    assert_copy_send_sync::<PinnedArenaKind>();
    assert_copy_send_sync::<StagingTicket>();
    assert_copy_send_sync::<oflo_tensor::ExpertResidency>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::time::Instant;

    fn shared_test_cuda_ctx() -> Option<Arc<CudaContext>> {
        static CTX: OnceLock<Option<Arc<CudaContext>>> = OnceLock::new();
        CTX.get_or_init(|| CudaContext::new(0).ok()).clone()
    }

    fn cuda_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn test_pinned_pool_aba_guard_and_alignment() {
        let mut pool = PinnedRamPool::new_host(1, 4, 5000).expect("new_host");
        assert_eq!(pool.slab_stride_bytes(), 8192);
        let h1 = pool.alloc_slab().unwrap();
        assert_eq!(h1.offset % 4096, 0);
        pool.slab_mut_slice(h1).unwrap()[0..4].copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(&pool.slab_slice(h1).unwrap()[0..4], &[1, 2, 3, 4]);

        pool.free_slab(h1).unwrap();
        // Re-allocating the same slot bumps its generation -> old handle h1 MUST be rejected!
        let h2 = pool.alloc_slab().unwrap();
        assert_eq!(h2.slot_index, h1.slot_index);
        assert_ne!(h2.generation, h1.generation);
        assert!(matches!(
            pool.slab_slice(h1),
            Err(TierError::StaleSlotGeneration { .. })
        ));
        assert!(matches!(
            pool.free_slab(h1),
            Err(TierError::StaleSlotGeneration { .. })
        ));
        assert!(pool.slab_slice(h2).is_ok());
        pool.free_slab(h2).unwrap();
    }

    #[test]
    fn test_pinned_pool_large_pages_silent_fallback_and_alignment() {
        // Request a 4 MiB pool explicitly preferring Windows MEM_LARGE_PAGES.
        // Succeeds with 2 MiB pages if SeLockMemoryPrivilege is granted, or silently falls back
        // to 4 KiB VirtualAlloc without error when the privilege is absent.
        let mut pool =
            PinnedRamPool::new_host_large_pages(7, 2, HUGE_PAGE_2M_BYTES).expect("large_pages");
        assert_eq!(pool.slab_stride_bytes(), HUGE_PAGE_2M_BYTES);
        assert_eq!(pool.total_bytes(), 2 * HUGE_PAGE_2M_BYTES);
        assert!(pool.allocated_backing_bytes() >= pool.total_bytes());
        assert_eq!(pool.registration_flags() & CU_MEMHOSTALLOC_WRITECOMBINED, 0);

        if pool.uses_large_pages() {
            assert_eq!(pool.kind(), PinnedArenaKind::HostVirtualAllocLargePages2M);
            assert_eq!(pool.backing_page_size_bytes(), HUGE_PAGE_2M_BYTES);
            assert_eq!(pool.tlb_page_count(), 2);
        } else {
            #[cfg(windows)]
            assert_eq!(pool.kind(), PinnedArenaKind::HostVirtualAlloc4k);
            assert_eq!(pool.backing_page_size_bytes(), SECTOR_SIZE_4K as usize);
            assert_eq!(pool.tlb_page_count(), 1024);
        }

        let h0 = pool.alloc_slab().unwrap();
        let h1 = pool.alloc_slab().unwrap();
        assert!(matches!(
            pool.alloc_slab(),
            Err(TierError::PinnedPoolExhausted {
                arena_id: 7,
                capacity: 2
            })
        ));
        pool.slab_mut_slice(h0).unwrap()[0] = 0xAB;
        pool.slab_mut_slice(h1).unwrap()[HUGE_PAGE_2M_BYTES - 1] = 0xCD;
        assert_eq!(pool.slab_slice(h0).unwrap()[0], 0xAB);
        assert_eq!(
            pool.slab_slice(h1).unwrap()[HUGE_PAGE_2M_BYTES - 1],
            0xCD
        );
        pool.free_slab(h0).unwrap();
        pool.free_slab(h1).unwrap();
        let stats = pool.stats();
        assert_eq!(stats.free_slabs, 2);
        assert_eq!(stats.peak_used_slabs, 2);
        assert_eq!(stats.total_allocs, 2);
        assert_eq!(stats.total_recycles, 2);
    }

    #[test]
    fn test_pinned_pool_lockfree_multithreaded_zero_fragmentation_recycling() {
        // 8 threads hammering a 16-slab pool concurrently for 2,000 cycles each (16,000 ops).
        // Verifies lock-free ABA safety, disjoint slab writes, zero leaks, and zero fragmentation.
        let pool = Arc::new(PinnedRamPool::new_host(3, 16, 16_384).expect("pool"));
        let mut threads = Vec::new();
        for tid in 0u8..8 {
            let p = Arc::clone(&pool);
            threads.push(std::thread::spawn(move || {
                let mut completed = 0u32;
                while completed < 2_000 {
                    match p.acquire_slab_guard() {
                        Ok(mut guard) => {
                            let h = guard.handle();
                            let marker = tid.wrapping_mul(31).wrapping_add(completed as u8);
                            let slice = guard.as_mut_slice();
                            slice[0] = marker;
                            slice[4096] = !marker;
                            slice[16_383] = tid;
                            assert_eq!(guard.as_slice()[0], marker);
                            assert_eq!(guard.as_slice()[4096], !marker);
                            assert_eq!(guard.as_slice()[16_383], tid);
                            // Drop recycles lock-free and bumps ABA generation.
                            drop(guard);
                            // Stale handle MUST be rejected immediately after drop!
                            assert!(matches!(
                                p.free_slab_lockfree(h),
                                Err(TierError::StaleSlotGeneration { .. })
                            ));
                            completed += 1;
                        }
                        Err(TierError::PinnedPoolExhausted { .. }) => {
                            std::thread::yield_now();
                        }
                        Err(e) => panic!("unexpected lock-free alloc error: {e}"),
                    }
                }
            }));
        }
        for t in threads {
            t.join().expect("worker thread join");
        }
        let stats = pool.stats();
        assert_eq!(stats.free_slabs, 16);
        assert_eq!(stats.used_slabs, 0);
        assert_eq!(stats.total_allocs, 16_000);
        assert_eq!(stats.total_recycles, 16_000);
    }

    #[test]
    fn test_staging_ring_host_double_buffered_aba_and_drop_safety() {
        let ring = StagingRing::new_host(2, 8192).expect("host staging ring");
        assert_eq!(ring.num_slots(), 2);
        assert_eq!(ring.slot_stride_bytes(), 8192);

        // Acquire slot 0 and drop without submitting -> must auto-return to FREE with bumped gen.
        let g_abort = ring.try_acquire_slot().expect("slot 0");
        let abort_idx = g_abort.slot_index();
        let abort_gen = g_abort.generation();
        drop(g_abort);

        // Acquire both slots concurrently (double-buffered).
        let mut g0 = ring.try_acquire_slot().expect("first");
        let mut g1 = ring.try_acquire_slot().expect("second");
        assert_ne!(g0.slot_index(), g1.slot_index());
        assert!(ring.try_acquire_slot().is_none());

        // Whichever guard got `abort_idx` must observe a bumped generation.
        if g0.slot_index() == abort_idx {
            assert_ne!(g0.generation(), abort_gen);
        } else {
            assert_eq!(g1.slot_index(), abort_idx);
            assert_ne!(g1.generation(), abort_gen);
        }

        g0.copy_from_slice(&[0x55; 1024]).unwrap();
        g1.copy_from_slice(&[0xAA; 2048]).unwrap();
        let t0 = g0.submit_host_staged(0x1000, 1024).unwrap();
        let t1 = g1.submit_host_staged(0x2000, 2048).unwrap();
        assert_eq!(ring.stats().in_flight_slots, 2);

        ring.complete_host_ticket(t0).unwrap();
        // Double-completing stale ticket t0 MUST fail with StaleSlotGeneration!
        assert!(matches!(
            ring.complete_host_ticket(t0),
            Err(TierError::StaleSlotGeneration { .. })
        ));

        // Slot recycled immediately in O(1) with new generation.
        let g2 = ring.try_acquire_slot().expect("recycled slot");
        assert_eq!(g2.slot_index(), t0.slot_index);
        assert_ne!(g2.generation(), t0.generation);
        drop(g2);

        ring.complete_host_ticket(t1).unwrap();
        let stats = ring.stats();
        assert_eq!(stats.free_slots, 2);
        assert_eq!(stats.in_flight_slots, 0);
        assert_eq!(stats.transfers_submitted, 2);
        assert_eq!(stats.transfers_completed, 2);
        assert_eq!(stats.bytes_transferred, 3072);
    }

    #[test]
    fn test_staging_ring_concurrent_multithreaded_lockfree_stress() {
        let ring = Arc::new(StagingRing::new_host(4, 4096).expect("4-slot host ring"));
        let mut threads = Vec::new();
        for tid in 0u8..6 {
            let r = Arc::clone(&ring);
            threads.push(std::thread::spawn(move || {
                let mut done = 0u64;
                while done < 1_000 {
                    if let Some(mut g) = r.try_acquire_slot() {
                        let tag = ((tid as u64) << 32) | done;
                        g.as_mut_slice()[..8].copy_from_slice(&tag.to_le_bytes());
                        let ticket = g.submit_host_staged(tag, 8).unwrap();
                        r.complete_host_ticket(ticket).unwrap();
                        assert!(matches!(
                            r.complete_host_ticket(ticket),
                            Err(TierError::StaleSlotGeneration { .. })
                        ));
                        done += 1;
                    } else {
                        std::thread::yield_now();
                    }
                }
            }));
        }
        for t in threads {
            t.join().expect("staging stress worker join");
        }
        let stats = ring.stats();
        assert_eq!(stats.free_slots, 4);
        assert_eq!(stats.in_flight_slots, 0);
        assert_eq!(stats.transfers_submitted, 6_000);
        assert_eq!(stats.transfers_completed, 6_000);
        assert_eq!(stats.bytes_transferred, 6_000 * 8);
    }

    #[test]
    fn test_live_cuda_cached_devicemap_pinned_pool() {
        let _guard = cuda_test_lock();
        let Some(ctx) = shared_test_cuda_ctx() else {
            return;
        };
        let mut pool =
            PinnedRamPool::new_cuda_cached_devicemap(ctx, 2, 4, 65_536).expect("cuda pinned pool");
        assert_eq!(pool.kind(), PinnedArenaKind::CudaCachedDeviceMap);
        assert_eq!(pool.registration_flags() & CU_MEMHOSTALLOC_WRITECOMBINED, 0);
        let h = pool.alloc_slab().unwrap();
        let dev_ptr = pool.device_ptr(h).unwrap().expect("device_ptr");
        assert!(!dev_ptr.is_null());
        pool.slab_mut_slice(h).unwrap()[0..8].copy_from_slice(b"OFLOTIER");
        assert_eq!(&pool.slab_slice(h).unwrap()[0..8], b"OFLOTIER");
        pool.free_slab(h).unwrap();
    }

    #[test]
    fn test_live_cuda_registered_huge_page_pool_and_inplace_register() {
        let _guard = cuda_test_lock();
        let Some(ctx) = shared_test_cuda_ctx() else {
            return;
        };
        // 1. Direct new_cuda_registered (MEM_LARGE_PAGES + cuMemHostRegister_v2, silent 4K fallback)
        let pool =
            PinnedRamPool::new_cuda_registered(Arc::clone(&ctx), 4, 4, HUGE_PAGE_2M_BYTES)
                .expect("new_cuda_registered");
        assert!(pool.is_cuda_pinned());
        assert_eq!(pool.registration_flags() & CU_MEMHOSTALLOC_WRITECOMBINED, 0);

        let mut g = pool.acquire_slab_guard().unwrap();
        let dev_ptr = g.device_ptr().expect("mapped device_ptr");
        assert!(!dev_ptr.is_null());
        g.as_mut_slice()[..16].copy_from_slice(b"OFLO_HUGEPAGE_V8");
        let stream = CudaStream::new(Arc::clone(&ctx)).unwrap();
        let d_dst = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 4096).unwrap();
        g.copy_to_buffer_async(&d_dst, 4096, &stream).unwrap();
        stream.synchronize().unwrap();
        let mut readback = vec![0u8; 4096];
        d_dst.copy_to_host_sync(&mut readback).unwrap();
        assert_eq!(&readback[..16], b"OFLO_HUGEPAGE_V8");
        drop(g);

        // 2. In-place upgrade of host-only pool via register_with_cuda
        let mut host_pool = PinnedRamPool::new_host(5, 2, 65_536).unwrap();
        assert!(!host_pool.is_cuda_pinned());
        let h = host_pool.alloc_slab().unwrap();
        host_pool.slab_mut_slice(h).unwrap()[..8].copy_from_slice(b"INPLACE!");
        host_pool.register_with_cuda(ctx).unwrap();
        assert!(host_pool.is_cuda_pinned());
        assert_eq!(
            host_pool.registration_flags() & CU_MEMHOSTALLOC_WRITECOMBINED,
            0
        );
        assert!(host_pool.device_ptr(h).unwrap().is_some());
        assert_eq!(&host_pool.slab_slice(h).unwrap()[..8], b"INPLACE!");
        host_pool.free_slab(h).unwrap();
    }

    #[test]
    fn test_live_staging_ring_pcie_gen5_h2d_dma_and_parity() {
        let _guard = cuda_test_lock();
        let Some(ctx) = shared_test_cuda_ctx() else {
            return;
        };
        let dma_stream = CudaStream::new(Arc::clone(&ctx)).expect("dma_stream");
        let compute_stream = CudaStream::new(Arc::clone(&ctx)).expect("compute_stream");

        let chunk_bytes = 16 * 1024 * 1024usize; // 16 MiB per slot (32 MiB double-buffered ring)
        let ring = StagingRing::new_double_buffered(Arc::clone(&ctx), chunk_bytes)
            .expect("double-buffered StagingRing");
        assert!(ring.is_cuda_pinned());
        assert_eq!(ring.registration_flags() & CU_MEMHOSTALLOC_WRITECOMBINED, 0);

        let d_buf0 = CudaDeviceBuffer::alloc(Arc::clone(&ctx), chunk_bytes).unwrap();
        let d_buf1 = CudaDeviceBuffer::alloc(Arc::clone(&ctx), chunk_bytes).unwrap();

        // 1. Verify byte-exact double-buffered parity + GPU-side stream_wait_ticket + ABA guard.
        let mut g0 = ring.acquire_slot_blocking().unwrap();
        for (i, b) in g0.as_mut_slice().iter_mut().take(4096).enumerate() {
            *b = ((i * 13 + 7) & 0xFF) as u8;
        }
        let t0 = g0
            .submit_to_buffer_async(&d_buf0, 4096, &dma_stream)
            .unwrap();

        let mut g1 = ring.acquire_slot_blocking().unwrap();
        for (i, b) in g1.as_mut_slice().iter_mut().take(4096).enumerate() {
            *b = ((i * 29 + 3) & 0xFF) as u8;
        }
        let t1 = g1
            .submit_to_buffer_async(&d_buf1, 4096, &dma_stream)
            .unwrap();

        // Zero-CPU-stall stream handoff to compute stream, then host verify.
        ring.stream_wait_ticket(&compute_stream, t0).unwrap();
        ring.stream_wait_ticket(&compute_stream, t1).unwrap();
        compute_stream.synchronize().unwrap();

        let mut rb0 = vec![0u8; 4096];
        let mut rb1 = vec![0u8; 4096];
        d_buf0.copy_to_host_sync(&mut rb0).unwrap();
        d_buf1.copy_to_host_sync(&mut rb1).unwrap();
        for i in 0..4096 {
            assert_eq!(rb0[i], ((i * 13 + 7) & 0xFF) as u8);
            assert_eq!(rb1[i], ((i * 29 + 3) & 0xFF) as u8);
        }
        ring.wait_ticket(t0).unwrap();
        assert!(matches!(
            ring.wait_ticket(t0),
            Err(TierError::StaleSlotGeneration { .. })
        ));
        ring.wait_ticket(t1).unwrap();

        // 2. Measure sustained double-buffered PCIe Gen 5 H2D DMA bandwidth (64 x 16 MiB = 1 GiB).
        for i in 0..4usize {
            let g = ring.acquire_slot_blocking().unwrap();
            let dst = if i % 2 == 0 { &d_buf0 } else { &d_buf1 };
            let _ = g
                .submit_to_buffer_async(dst, chunk_bytes, &dma_stream)
                .unwrap();
        }
        ring.synchronize_all().unwrap();

        let iters = 64usize;
        let ev_start = CudaEvent::new(Arc::clone(&ctx), true).unwrap();
        let ev_stop = CudaEvent::new(Arc::clone(&ctx), true).unwrap();

        let wall_t0 = Instant::now();
        dma_stream.record_event(&ev_start).unwrap();
        for i in 0..iters {
            let g = ring.acquire_slot_blocking().unwrap();
            let dst = if i % 2 == 0 { &d_buf0 } else { &d_buf1 };
            let _ = g
                .submit_to_buffer_async(dst, chunk_bytes, &dma_stream)
                .unwrap();
        }
        dma_stream.record_event(&ev_stop).unwrap();
        ev_stop.synchronize().unwrap();
        let wall_secs = wall_t0.elapsed().as_secs_f64();
        ring.synchronize_all().unwrap();

        let gpu_ms = ev_stop.elapsed_ms_since(&ev_start).unwrap() as f64;
        let total_gb = (iters * chunk_bytes) as f64 / 1e9;
        let gpu_gbps = total_gb / (gpu_ms / 1e3);
        let wall_gbps = total_gb / wall_secs;
        let stats = ring.stats();
        println!(
            "[oflo-tier] StagingRing 2x16MiB PCIe H2D (1.07 GB): gpu={gpu_gbps:.2} GB/s wall={wall_gbps:.2} GB/s kind={:?} page={} KiB flags=0x{:x} stalls={}",
            stats.kind,
            stats.page_size_bytes / 1024,
            stats.registration_flags,
            stats.reclaim_stalls
        );
        assert_eq!(stats.free_slots, 2);
        assert_eq!(stats.in_flight_slots, 0);
        assert!(
            gpu_gbps > 15.0,
            "expected pinned PCIe H2D DMA > 15 GB/s, got {gpu_gbps:.2} GB/s"
        );

        // 3. Measure quad-buffered 4 MiB MoE expert-slab streaming (128 x 4 MiB = 537 MB).
        let slab_bytes = 4 * 1024 * 1024usize;
        let ring4 = StagingRing::new_cuda(Arc::clone(&ctx), 4, slab_bytes).expect("4x4MiB ring");
        for i in 0..8usize {
            let g = ring4.acquire_slot_blocking().unwrap();
            let dst = if i % 2 == 0 { &d_buf0 } else { &d_buf1 };
            let _ = g
                .submit_to_buffer_async(dst, slab_bytes, &dma_stream)
                .unwrap();
        }
        ring4.synchronize_all().unwrap();

        let slab_iters = 128usize;
        let wall_t1 = Instant::now();
        dma_stream.record_event(&ev_start).unwrap();
        for i in 0..slab_iters {
            let g = ring4.acquire_slot_blocking().unwrap();
            let dst = if i % 2 == 0 { &d_buf0 } else { &d_buf1 };
            let _ = g
                .submit_to_buffer_async(dst, slab_bytes, &dma_stream)
                .unwrap();
        }
        dma_stream.record_event(&ev_stop).unwrap();
        ev_stop.synchronize().unwrap();
        let wall_secs4 = wall_t1.elapsed().as_secs_f64();
        ring4.synchronize_all().unwrap();

        let gpu_ms4 = ev_stop.elapsed_ms_since(&ev_start).unwrap() as f64;
        let total_gb4 = (slab_iters * slab_bytes) as f64 / 1e9;
        let gpu_gbps4 = total_gb4 / (gpu_ms4 / 1e3);
        let wall_gbps4 = total_gb4 / wall_secs4;
        println!(
            "[oflo-tier] StagingRing 4x4MiB expert-slab PCIe H2D (537 MB): gpu={gpu_gbps4:.2} GB/s wall={wall_gbps4:.2} GB/s kind={:?}",
            ring4.kind()
        );
        assert!(
            gpu_gbps4 > 15.0,
            "expected pinned 4 MiB expert-slab H2D DMA > 15 GB/s, got {gpu_gbps4:.2} GB/s"
        );
    }
}
