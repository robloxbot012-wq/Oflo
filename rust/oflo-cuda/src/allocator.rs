//! VRAM buffers, cached zero-copy `CU_MEMHOSTALLOC_DEVICEMAP` pinned host memory,
//! zero-fragmentation graph scratch arena, and `CU_ACCESS_PROPERTY_PERSISTING` L2 windowing.

use crate::abi::{CuAccessPolicyWindow, CuStreamAttrValue, CudaDevicePtr};
use crate::driver::{
    CudaContext, CudaError, CudaResult, CU_ACCESS_PROPERTY_NORMAL, CU_ACCESS_PROPERTY_PERSISTING,
    CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE, CU_MEMHOSTALLOC_WRITECOMBINED,
    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
};
use crate::streams::CudaStream;
use std::ffi::c_void;
use std::sync::Arc;

/// Owned device VRAM buffer allocated via `cuMemAlloc_v2`.
pub struct CudaDeviceBuffer {
    ctx: Arc<CudaContext>,
    ptr: CudaDevicePtr,
    len: usize,
}

unsafe impl Send for CudaDeviceBuffer {}
unsafe impl Sync for CudaDeviceBuffer {}

impl CudaDeviceBuffer {
    pub fn alloc(ctx: Arc<CudaContext>, len: usize) -> CudaResult<Self> {
        if len == 0 {
            return Ok(Self {
                ctx,
                ptr: CudaDevicePtr::null(),
                len: 0,
            });
        }
        ctx.make_current()?;
        let mut raw_ptr: u64 = 0;
        ctx.driver().check("cuMemAlloc_v2", unsafe {
            (ctx.driver().cu_mem_alloc_v2)(&mut raw_ptr, len)
        })?;
        Ok(Self {
            ctx,
            ptr: CudaDevicePtr(raw_ptr),
            len,
        })
    }

    pub fn from_bytes_sync(ctx: Arc<CudaContext>, data: &[u8]) -> CudaResult<Self> {
        let buf = Self::alloc(ctx, data.len())?;
        buf.copy_from_host_sync(data)?;
        Ok(buf)
    }

    pub fn from_slice_sync<T: Copy>(ctx: Arc<CudaContext>, data: &[T]) -> CudaResult<Self> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        Self::from_bytes_sync(ctx, bytes)
    }

    #[inline]
    pub fn dev_ptr(&self) -> CudaDevicePtr {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn zero_async(&self, stream: &CudaStream) -> CudaResult<()> {
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        self.ctx.driver().check("cuMemsetD8Async", unsafe {
            (self.ctx.driver().cu_memset_d8_async)(
                self.ptr.as_raw(),
                0,
                self.len,
                stream.raw().as_raw(),
            )
        })
    }

    pub fn copy_from_host_sync(&self, src: &[u8]) -> CudaResult<()> {
        if src.len() > self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_from_host_sync: src len {} > buffer len {}",
                src.len(),
                self.len
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        self.ctx.driver().check("cuMemcpyHtoD_v2", unsafe {
            (self.ctx.driver().cu_memcpy_htod_v2)(
                self.ptr.as_raw(),
                src.as_ptr() as *const c_void,
                src.len(),
            )
        })
    }

    pub fn copy_to_host_sync(&self, dst: &mut [u8]) -> CudaResult<()> {
        if dst.len() > self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_to_host_sync: dst len {} > buffer len {}",
                dst.len(),
                self.len
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        self.ctx.driver().check("cuMemcpyDtoH_v2", unsafe {
            (self.ctx.driver().cu_memcpy_dtoh_v2)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr.as_raw(),
                dst.len(),
            )
        })
    }

    pub fn copy_to_vec_sync<T: Copy + Default>(&self, count: usize) -> CudaResult<Vec<T>> {
        let byte_len = count * std::mem::size_of::<T>();
        if byte_len > self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_to_vec_sync: requested {} bytes > buffer len {}",
                byte_len, self.len
            )));
        }
        let mut out = vec![T::default(); count];
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, byte_len) };
        self.copy_to_host_sync(dst)?;
        Ok(out)
    }

    pub fn copy_from_host_async(&self, src: &[u8], stream: &CudaStream) -> CudaResult<()> {
        if src.len() > self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_from_host_async: src len {} > buffer len {}",
                src.len(),
                self.len
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        self.ctx.driver().check("cuMemcpyHtoDAsync_v2", unsafe {
            (self.ctx.driver().cu_memcpy_htod_async_v2)(
                self.ptr.as_raw(),
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw().as_raw(),
            )
        })
    }

    pub fn copy_to_host_async(&self, dst: &mut [u8], stream: &CudaStream) -> CudaResult<()> {
        if dst.len() > self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_to_host_async: dst len {} > buffer len {}",
                dst.len(),
                self.len
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        self.ctx.driver().check("cuMemcpyDtoHAsync_v2", unsafe {
            (self.ctx.driver().cu_memcpy_dtoh_async_v2)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr.as_raw(),
                dst.len(),
                stream.raw().as_raw(),
            )
        })
    }

    pub fn copy_from_device_async(
        &self,
        src: CudaDevicePtr,
        byte_len: usize,
        stream: &CudaStream,
    ) -> CudaResult<()> {
        if byte_len > self.len {
            return Err(CudaError::InvalidArgument(format!(
                "copy_from_device_async: byte_len {} > dst len {}",
                byte_len, self.len
            )));
        }
        if byte_len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        self.ctx.driver().check("cuMemcpyDtoDAsync_v2", unsafe {
            (self.ctx.driver().cu_memcpy_dtod_async_v2)(
                self.ptr.as_raw(),
                src.as_raw(),
                byte_len,
                stream.raw().as_raw(),
            )
        })
    }
}

impl Drop for CudaDeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.driver().cu_mem_free_v2)(self.ptr.as_raw()) };
            self.ptr = CudaDevicePtr::null();
        }
    }
}

/// Page-locked, **cached** host memory mapped into GPU virtual address space.
///
/// INVARIANT: Strictly allocated with `CU_MEMHOSTALLOC_DEVICEMAP` (`0x02`) (plus optional
/// `PORTABLE`), **NEVER** `CU_MEMHOSTALLOC_WRITECOMBINED` (`0x04`), because AMD Ryzen 7 9800X3D
/// reads and spin-polls mapped buffers directly from L1/L3 cache.
pub struct PinnedHostBuffer {
    ctx: Arc<CudaContext>,
    host_ptr: *mut u8,
    dev_ptr: CudaDevicePtr,
    len: usize,
    flags: u32,
}

unsafe impl Send for PinnedHostBuffer {}
unsafe impl Sync for PinnedHostBuffer {}

impl PinnedHostBuffer {
    /// Allocates cached device-mapped pinned host memory (`CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`).
    pub fn alloc_cached_devicemap(ctx: Arc<CudaContext>, len: usize) -> CudaResult<Self> {
        let flags = CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE;
        debug_assert_eq!(flags & CU_MEMHOSTALLOC_WRITECOMBINED, 0);
        if len == 0 {
            return Ok(Self {
                ctx,
                host_ptr: std::ptr::null_mut(),
                dev_ptr: CudaDevicePtr::null(),
                len: 0,
                flags,
            });
        }

        ctx.make_current()?;
        let mut raw_host: *mut c_void = std::ptr::null_mut();
        ctx.driver().check("cuMemHostAlloc(CACHED_DEVICEMAP)", unsafe {
            (ctx.driver().cu_mem_host_alloc)(&mut raw_host, len, flags)
        })?;

        let mut raw_dev: u64 = 0;
        if let Err(e) = ctx.driver().check("cuMemHostGetDevicePointer_v2", unsafe {
            (ctx.driver().cu_mem_host_get_device_pointer_v2)(&mut raw_dev, raw_host, 0)
        }) {
            let _ = unsafe { (ctx.driver().cu_mem_free_host)(raw_host) };
            return Err(e);
        }

        // Zero-initialize for deterministic initial state.
        unsafe {
            std::ptr::write_bytes(raw_host as *mut u8, 0, len);
        }

        Ok(Self {
            ctx,
            host_ptr: raw_host as *mut u8,
            dev_ptr: CudaDevicePtr(raw_dev),
            len,
            flags,
        })
    }

    #[inline]
    pub fn host_ptr(&self) -> *mut u8 {
        self.host_ptr
    }

    #[inline]
    pub fn dev_ptr(&self) -> CudaDevicePtr {
        self.dev_ptr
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
    pub fn alloc_flags(&self) -> u32 {
        self.flags
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.host_ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
        }
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.driver().cu_mem_free_host)(self.host_ptr as *mut c_void) };
            self.host_ptr = std::ptr::null_mut();
            self.dev_ptr = CudaDevicePtr::null();
        }
    }
}

/// Zero-fragmentation 256-byte-aligned bump allocator over a static VRAM slab for
/// CUDA Graph workspaces and temporary activations.
pub struct ScratchArena {
    backing: CudaDeviceBuffer,
    cursor: usize,
}

impl ScratchArena {
    pub fn new(ctx: Arc<CudaContext>, capacity_bytes: usize) -> CudaResult<Self> {
        let backing = CudaDeviceBuffer::alloc(ctx, capacity_bytes)?;
        Ok(Self { backing, cursor: 0 })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.backing.len()
    }

    #[inline]
    pub fn used(&self) -> usize {
        self.cursor
    }

    #[inline]
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    pub fn alloc_aligned(&mut self, bytes: usize, align: usize) -> CudaResult<CudaDevicePtr> {
        let align = align.max(256);
        let aligned_start = (self.cursor + (align - 1)) & !(align - 1);
        let end = aligned_start.saturating_add(bytes);
        if end > self.backing.len() {
            return Err(CudaError::BudgetExceeded {
                requested: bytes,
                available: self.backing.len().saturating_sub(aligned_start),
            });
        }
        self.cursor = end;
        Ok(self.backing.dev_ptr().offset(aligned_start as u64))
    }

    pub fn backing_ptr(&self) -> CudaDevicePtr {
        self.backing.dev_ptr()
    }
}

/// Configures Blackwell's L2 cache persistence window (`CU_ACCESS_PROPERTY_PERSISTING`)
/// on a stream so small static weights (norms, routers, shared experts) stay pinned in L2.
pub fn set_stream_l2_persisting_window(
    stream: &CudaStream,
    base_ptr: CudaDevicePtr,
    num_bytes: usize,
    hit_ratio: f32,
) -> CudaResult<usize> {
    let ctx = stream.context();
    ctx.make_current()?;
    let max_win = ctx.props().max_access_policy_window_bytes;
    let clamped_bytes = if max_win > 0 {
        num_bytes.min(max_win)
    } else {
        num_bytes
    };
    if clamped_bytes == 0 {
        return Ok(0);
    }

    let window = CuAccessPolicyWindow {
        base_ptr: base_ptr.as_raw() as *mut c_void,
        num_bytes: clamped_bytes,
        hit_ratio: hit_ratio.clamp(0.0, 1.0),
        hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
        miss_prop: CU_ACCESS_PROPERTY_NORMAL,
        _pad: 0,
    };
    let val = CuStreamAttrValue {
        access_policy_window: window,
    };
    ctx.driver().check("cuStreamSetAttribute(L2_PERSISTING)", unsafe {
        (ctx.driver().cu_stream_set_attribute)(
            stream.raw().as_raw(),
            CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
            &val,
        )
    })?;
    Ok(clamped_bytes)
}

/// Clears any persisting L2 access window on `stream`.
pub fn clear_stream_l2_window(stream: &CudaStream) -> CudaResult<()> {
    let ctx = stream.context();
    ctx.make_current()?;
    let window = CuAccessPolicyWindow {
        base_ptr: std::ptr::null_mut(),
        num_bytes: 0,
        hit_ratio: 0.0,
        hit_prop: CU_ACCESS_PROPERTY_NORMAL,
        miss_prop: CU_ACCESS_PROPERTY_NORMAL,
        _pad: 0,
    };
    let val = CuStreamAttrValue {
        access_policy_window: window,
    };
    ctx.driver().check("cuStreamSetAttribute(CLEAR_L2)", unsafe {
        (ctx.driver().cu_stream_set_attribute)(
            stream.raw().as_raw(),
            CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
            &val,
        )
    })
}
