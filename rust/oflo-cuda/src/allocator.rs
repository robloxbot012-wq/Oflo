//! VRAM buffers, cached zero-copy `CU_MEMHOSTALLOC_DEVICEMAP` pinned host memory,
//! zero-fragmentation slab & bump scratch arenas, and `CU_ACCESS_PROPERTY_PERSISTING`
//! 40 MiB Blackwell L2 window pinning.

use crate::abi::{CuAccessPolicyWindow, CuStreamAttrValue, CudaDevicePtr};
use crate::driver::{
    CudaContext, CudaError, CudaResult, CudaRetryPolicy, CU_ACCESS_PROPERTY_NORMAL,
    CU_ACCESS_PROPERTY_PERSISTING, CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE,
    CU_MEMHOSTALLOC_WRITECOMBINED, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
};
use crate::streams::CudaStream;
use std::ffi::c_void;
use std::sync::Arc;

/// Fallback L2 persistence ceiling (40 MiB); always clamped at runtime to each GPU's
/// hardware `CU_DEVICE_ATTRIBUTE_PERSISTING_L2_CACHE_MAX_SIZE`.
pub const BLACKWELL_DEFAULT_L2_TARGET_BYTES: usize = 40 * 1024 * 1024;
#[deprecated(note = "use BLACKWELL_DEFAULT_L2_TARGET_BYTES or L2PersistenceManager::init_auto")]
pub const BLACKWELL_RTX5080_L2_TARGET_BYTES: usize = BLACKWELL_DEFAULT_L2_TARGET_BYTES;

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
        let raw_ptr = CudaRetryPolicy::default().retry("cuMemAlloc_v2", || {
            let mut ptr: u64 = 0;
            ctx.driver().check("cuMemAlloc_v2", unsafe {
                (ctx.driver().cu_mem_alloc_v2)(&mut ptr, len)
            })?;
            Ok(ptr)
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
        })?;
        // Sync ONLY legacy stream 0 so staging DMA finishes before CU_STREAM_NON_BLOCKING reads,
        // without draining other non-blocking compute/DMA streams via cuCtxSynchronize.
        self.ctx.driver().check("cuStreamSynchronize(0)", unsafe {
            (self.ctx.driver().cu_stream_synchronize)(std::ptr::null_mut())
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
        let raw_host = CudaRetryPolicy::default().retry("cuMemHostAlloc(CACHED_DEVICEMAP)", || {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            ctx.driver().check("cuMemHostAlloc(CACHED_DEVICEMAP)", unsafe {
                (ctx.driver().cu_mem_host_alloc)(&mut ptr, len, flags)
            })?;
            Ok(ptr)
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

/// O(1) rollback token for nested scoped allocations inside [`ScratchArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaCheckpoint {
    cursor: usize,
}

/// Zero-fragmentation 256-byte-aligned bump allocator over a static VRAM slab for
/// CUDA Graph workspaces, activation ping-pong buffers, and temporary scratch.
pub struct ScratchArena {
    backing: CudaDeviceBuffer,
    cursor: usize,
    high_water: usize,
    alloc_count: u64,
}

impl ScratchArena {
    pub fn new(ctx: Arc<CudaContext>, capacity_bytes: usize) -> CudaResult<Self> {
        let backing = CudaDeviceBuffer::alloc(ctx, capacity_bytes)?;
        Ok(Self {
            backing,
            cursor: 0,
            high_water: 0,
            alloc_count: 0,
        })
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
    pub fn remaining(&self) -> usize {
        self.backing.len().saturating_sub(self.cursor)
    }

    #[inline]
    pub fn high_water_bytes(&self) -> usize {
        self.high_water
    }

    #[inline]
    pub fn alloc_count(&self) -> u64 {
        self.alloc_count
    }

    #[inline]
    pub fn checkpoint(&self) -> ArenaCheckpoint {
        ArenaCheckpoint { cursor: self.cursor }
    }

    /// Rewinds the arena cursor back to `cp` in O(1) without touching VRAM.
    #[inline]
    pub fn restore(&mut self, cp: ArenaCheckpoint) {
        debug_assert!(cp.cursor <= self.cursor);
        self.cursor = cp.cursor.min(self.backing.len());
    }

    #[inline]
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    pub fn alloc_aligned(&mut self, bytes: usize, align: usize) -> CudaResult<CudaDevicePtr> {
        let align = align.max(256).next_power_of_two();
        let aligned_start = (self.cursor + (align - 1)) & !(align - 1);
        let end = aligned_start.saturating_add(bytes);
        if end > self.backing.len() {
            return Err(CudaError::BudgetExceeded {
                requested: bytes,
                available: self.backing.len().saturating_sub(aligned_start),
            });
        }
        self.cursor = end;
        if end > self.high_water {
            self.high_water = end;
        }
        self.alloc_count += 1;
        Ok(self.backing.dev_ptr().offset(aligned_start as u64))
    }

    /// Allocates space for `count` elements of `T` aligned to at least 256 bytes.
    pub fn alloc_typed<T>(&mut self, count: usize) -> CudaResult<CudaDevicePtr> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| CudaError::InvalidArgument("alloc_typed byte size overflow".into()))?;
        self.alloc_aligned(bytes, std::mem::align_of::<T>().max(256))
    }

    /// Allocates an aligned slice inside the arena and asynchronously zeroes it on `stream`.
    pub fn alloc_zeroed_async(
        &mut self,
        bytes: usize,
        align: usize,
        stream: &CudaStream,
    ) -> CudaResult<CudaDevicePtr> {
        let ptr = self.alloc_aligned(bytes, align)?;
        if bytes > 0 {
            let ctx = stream.context();
            ctx.make_current()?;
            ctx.driver().check("cuMemsetD8Async(ScratchArena)", unsafe {
                (ctx.driver().cu_memset_d8_async)(ptr.as_raw(), 0, bytes, stream.raw().as_raw())
            })?;
        }
        Ok(ptr)
    }

    #[inline]
    pub fn backing_ptr(&self) -> CudaDevicePtr {
        self.backing.dev_ptr()
    }
}

/// ABA-safe handle to one fixed-size aligned slot inside [`SlabScratchArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlabHandle {
    pub slot_idx: u32,
    pub generation: u32,
    pub ptr: CudaDevicePtr,
    pub size_bytes: usize,
}

/// Pure-metadata O(1) free-list tracker with ABA generation guards powering [`SlabScratchArena`].
#[derive(Debug)]
pub struct SlabFreeList {
    base_ptr: CudaDevicePtr,
    slot_stride: usize,
    slot_count: usize,
    generations: Vec<u32>,
    in_use: Vec<bool>,
    free_stack: Vec<u32>,
    peak_used: usize,
}

impl SlabFreeList {
    pub fn new(base_ptr: CudaDevicePtr, slot_stride: usize, slot_count: usize) -> Self {
        let mut free_stack = Vec::with_capacity(slot_count);
        for i in (0..slot_count as u32).rev() {
            free_stack.push(i);
        }
        Self {
            base_ptr,
            slot_stride,
            slot_count,
            generations: vec![1u32; slot_count],
            in_use: vec![false; slot_count],
            free_stack,
            peak_used: 0,
        }
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    #[inline]
    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    #[inline]
    pub fn used_slots(&self) -> usize {
        self.slot_count - self.free_stack.len()
    }

    #[inline]
    pub fn free_slots(&self) -> usize {
        self.free_stack.len()
    }

    #[inline]
    pub fn peak_used_slots(&self) -> usize {
        self.peak_used
    }

    /// Acquires a free aligned slot in O(1) time with zero fragmentation.
    pub fn alloc_slot(&mut self) -> Option<SlabHandle> {
        let idx = self.free_stack.pop()?;
        let i = idx as usize;
        self.in_use[i] = true;
        let used = self.used_slots();
        if used > self.peak_used {
            self.peak_used = used;
        }
        Some(SlabHandle {
            slot_idx: idx,
            generation: self.generations[i],
            ptr: self.base_ptr.offset((i * self.slot_stride) as u64),
            size_bytes: self.slot_stride,
        })
    }

    /// Releases a previously allocated slot in O(1), rejecting stale/double-free ABA handles.
    pub fn free_slot(&mut self, handle: SlabHandle) -> bool {
        let i = handle.slot_idx as usize;
        if i >= self.slot_count || !self.in_use[i] || self.generations[i] != handle.generation {
            return false;
        }
        self.in_use[i] = false;
        self.generations[i] = self.generations[i].wrapping_add(1).max(1);
        self.free_stack.push(handle.slot_idx);
        true
    }

    /// Resets all slots to free (bumping every generation so outstanding stale handles fail safely).
    pub fn reset_all(&mut self) {
        self.free_stack.clear();
        for i in (0..self.slot_count).rev() {
            if self.in_use[i] {
                self.in_use[i] = false;
                self.generations[i] = self.generations[i].wrapping_add(1).max(1);
            }
            self.free_stack.push(i as u32);
        }
    }
}

/// Zero-fragmentation fixed-size VRAM slab arena backed by a single contiguous `cuMemAlloc_v2`
/// allocation (ideal for dynamic MoE expert cache slots, paged KV pools, and graph workspaces).
pub struct SlabScratchArena {
    backing: CudaDeviceBuffer,
    freelist: SlabFreeList,
}

impl SlabScratchArena {
    /// Allocates `slot_count` fixed slots, each rounded up to `align` (min 256 bytes, e.g. 4096 B).
    pub fn new(
        ctx: Arc<CudaContext>,
        slot_bytes: usize,
        slot_count: usize,
        align: usize,
    ) -> CudaResult<Self> {
        let align = align.max(256).next_power_of_two();
        let slot_stride = (slot_bytes.max(1) + (align - 1)) & !(align - 1);
        let total_bytes = slot_stride
            .checked_mul(slot_count)
            .ok_or_else(|| CudaError::InvalidArgument("SlabScratchArena total size overflow".into()))?;
        let backing = CudaDeviceBuffer::alloc(ctx, total_bytes)?;
        let freelist = SlabFreeList::new(backing.dev_ptr(), slot_stride, slot_count);
        Ok(Self { backing, freelist })
    }

    #[inline]
    pub fn backing_ptr(&self) -> CudaDevicePtr {
        self.backing.dev_ptr()
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.backing.len()
    }

    #[inline]
    pub fn slot_stride(&self) -> usize {
        self.freelist.slot_stride()
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.freelist.slot_count()
    }

    #[inline]
    pub fn used_slots(&self) -> usize {
        self.freelist.used_slots()
    }

    #[inline]
    pub fn free_slots(&self) -> usize {
        self.freelist.free_slots()
    }

    #[inline]
    pub fn peak_used_slots(&self) -> usize {
        self.freelist.peak_used_slots()
    }

    /// Allocates one O(1) zero-fragmentation VRAM slot.
    pub fn alloc_slot(&mut self) -> CudaResult<SlabHandle> {
        self.freelist.alloc_slot().ok_or(CudaError::BudgetExceeded {
            requested: self.freelist.slot_stride(),
            available: 0,
        })
    }

    /// Returns a slot to the free list (rejects stale or double-freed ABA handles).
    pub fn free_slot(&mut self, handle: SlabHandle) -> CudaResult<()> {
        if self.freelist.free_slot(handle) {
            Ok(())
        } else {
            Err(CudaError::InvalidArgument(format!(
                "stale or invalid SlabHandle (slot={}, gen={})",
                handle.slot_idx, handle.generation
            )))
        }
    }

    pub fn reset_all(&mut self) {
        self.freelist.reset_all();
    }
}

/// Computes the optimal CUDA `CUaccessPolicyWindow::hit_ratio` so a persisting window of
/// `window_bytes` never thrashes a hardware persisting L2 budget of `persisting_l2_bytes`.
#[inline]
pub fn compute_optimal_l2_hit_ratio(window_bytes: usize, persisting_l2_bytes: usize) -> f32 {
    if window_bytes == 0 || persisting_l2_bytes == 0 {
        return 0.0;
    }
    ((persisting_l2_bytes as f64) / (window_bytes as f64)).clamp(0.0, 1.0) as f32
}

/// Descriptor for a hot static tensor window pinned in Blackwell's persisting L2 cache.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L2PinnedWindow {
    pub base_ptr: CudaDevicePtr,
    pub requested_bytes: usize,
    pub active_bytes: usize,
    pub hit_ratio: f32,
}

/// Manages Blackwell's `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` partition (up to 40 MiB on RTX 5080)
/// and stream-level `CU_ACCESS_PROPERTY_PERSISTING` windows.
pub struct L2PersistenceManager {
    ctx: Arc<CudaContext>,
    reserved_l2_bytes: usize,
    max_window_bytes: usize,
    active_window: Option<L2PinnedWindow>,
}

impl L2PersistenceManager {
    /// Reserves up to `target_l2_bytes` (clamped to device `persisting_l2_max_bytes`) via
    /// `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)`.
    pub fn init(ctx: Arc<CudaContext>, target_l2_bytes: usize) -> CudaResult<Self> {
        let reserved_l2_bytes = ctx.set_persisting_l2_cache_size(target_l2_bytes)?;
        let max_window_bytes = ctx.props().max_access_policy_window_bytes;
        Ok(Self {
            ctx,
            reserved_l2_bytes,
            max_window_bytes,
            active_window: None,
        })
    }

    /// Automatically sizes persisting L2 reservation to the device's probed hardware
    /// `persisting_l2_max_bytes` (works dynamically from RTX 5050 through RTX PRO 6000 / B200 / GB10).
    pub fn init_auto(ctx: Arc<CudaContext>) -> CudaResult<Self> {
        let max_bytes = ctx.props().persisting_l2_max_bytes;
        Self::init(ctx, max_bytes)
    }

    /// Deprecated compatibility alias — delegates to [`Self::init_auto`].
    #[deprecated(note = "use L2PersistenceManager::init_auto")]
    pub fn init_rtx5080_default(ctx: Arc<CudaContext>) -> CudaResult<Self> {
        Self::init_auto(ctx)
    }

    #[inline]
    pub fn reserved_l2_bytes(&self) -> usize {
        self.reserved_l2_bytes
    }

    #[inline]
    pub fn max_window_bytes(&self) -> usize {
        self.max_window_bytes
    }

    #[inline]
    pub fn active_window(&self) -> Option<L2PinnedWindow> {
        self.active_window
    }

    /// Pins `[base_ptr, base_ptr + num_bytes)` on `stream` with `CU_ACCESS_PROPERTY_PERSISTING`,
    /// automatically computing the anti-thrashing `hit_ratio` when `num_bytes > reserved_l2_bytes`.
    pub fn pin_window_on_stream(
        &mut self,
        stream: &CudaStream,
        base_ptr: CudaDevicePtr,
        num_bytes: usize,
    ) -> CudaResult<L2PinnedWindow> {
        let clamped = if self.max_window_bytes > 0 {
            num_bytes.min(self.max_window_bytes)
        } else {
            num_bytes
        };
        let hit_ratio = compute_optimal_l2_hit_ratio(clamped, self.reserved_l2_bytes);
        let active_bytes = if clamped > 0 && hit_ratio > 0.0 {
            set_stream_l2_persisting_window(stream, base_ptr, clamped, hit_ratio)?
        } else {
            0
        };
        let win = L2PinnedWindow {
            base_ptr,
            requested_bytes: num_bytes,
            active_bytes,
            hit_ratio,
        };
        self.active_window = Some(win);
        Ok(win)
    }

    /// Clears the active stream L2 persistence policy window.
    pub fn clear_on_stream(&mut self, stream: &CudaStream) -> CudaResult<()> {
        clear_stream_l2_window(stream)?;
        self.active_window = None;
        Ok(())
    }

    /// Releases the context persisting L2 reservation back to normal L2 capacity.
    pub fn release_reservation(&mut self) -> CudaResult<()> {
        self.ctx.make_current()?;
        if self.reserved_l2_bytes > 0 {
            let _ = unsafe {
                (self.ctx.driver().cu_ctx_set_limit)(
                    crate::driver::CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                    0,
                )
            };
            self.reserved_l2_bytes = 0;
        }
        self.active_window = None;
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slab_freelist_zero_fragmentation_and_aba_guard() {
        let mut fl = SlabFreeList::new(CudaDevicePtr(0x1000_0000), 4096, 4);
        assert_eq!(fl.slot_count(), 4);
        assert_eq!(fl.free_slots(), 4);

        let h0 = fl.alloc_slot().expect("slot 0");
        let h1 = fl.alloc_slot().expect("slot 1");
        let h2 = fl.alloc_slot().expect("slot 2");
        let h3 = fl.alloc_slot().expect("slot 3");
        assert!(fl.alloc_slot().is_none(), "pool exhausted");
        assert_eq!(fl.used_slots(), 4);
        assert_eq!(fl.peak_used_slots(), 4);
        assert_eq!(h0.ptr.as_raw(), 0x1000_0000);
        assert_eq!(h1.ptr.as_raw(), 0x1000_1000);
        assert_eq!(h2.ptr.as_raw(), 0x1000_2000);
        assert_eq!(h3.ptr.as_raw(), 0x1000_3000);

        assert!(fl.free_slot(h1));
        assert!(!fl.free_slot(h1), "double-free must fail ABA guard");

        // Reallocate immediately reuses slot 1 with incremented generation (zero fragmentation)
        let h1_new = fl.alloc_slot().expect("reused slot 1");
        assert_eq!(h1_new.slot_idx, h1.slot_idx);
        assert_eq!(h1_new.ptr, h1.ptr);
        assert_ne!(h1_new.generation, h1.generation);
        assert!(!fl.free_slot(h1), "stale ABA handle must be rejected");
        assert!(fl.free_slot(h1_new));

        fl.reset_all();
        assert_eq!(fl.free_slots(), 4);
        assert!(!fl.free_slot(h0), "reset_all invalidates prior handles");
    }

    #[test]
    fn test_optimal_l2_hit_ratio_prevents_thrash() {
        let l2_40m = 40 * 1024 * 1024;
        assert_eq!(compute_optimal_l2_hit_ratio(0, l2_40m), 0.0);
        assert_eq!(compute_optimal_l2_hit_ratio(20 * 1024 * 1024, l2_40m), 1.0);
        assert_eq!(compute_optimal_l2_hit_ratio(40 * 1024 * 1024, l2_40m), 1.0);
        let half = compute_optimal_l2_hit_ratio(80 * 1024 * 1024, l2_40m);
        assert!((half - 0.5).abs() < 1e-6);
    }
}
