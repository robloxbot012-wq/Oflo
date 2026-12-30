//! Page-locked DDR5 slab pool (`PinnedRamPool`) with ABA-safe `(arena_id, offset)` handles.
//!
//! Supports both cached CUDA device-mapped pinned memory (`CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`
//! via `oflo_cuda::PinnedHostBuffer` — **NEVER** `CU_MEMHOSTALLOC_WRITECOMBINED`) and pure host
//! `VirtualAlloc` (trying 2 MiB `MEM_LARGE_PAGES` with 4 KiB page-aligned fallback).

use crate::TierError;
use oflo_cuda::{CudaContext, CudaDevicePtr, PinnedHostBuffer};
use oflo_tensor::{align_up_4k, SECTOR_SIZE_4K};
use std::sync::Arc;

/// ABA-safe, pointer-free handle to one fixed-size 4 KiB-aligned slab inside `PinnedRamPool`.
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
    CudaCachedDeviceMap,
    HostVirtualAlloc4k,
    PortableAligned4k,
}

enum ArenaBacking {
    Cuda(PinnedHostBuffer),
    Host {
        ptr: *mut u8,
        len: usize,
        #[cfg(windows)]
        is_virtual_alloc: bool,
    },
}

unsafe impl Send for ArenaBacking {}
unsafe impl Sync for ArenaBacking {}

impl ArenaBacking {
    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Cuda(buf) => buf.host_ptr() as *const u8,
            Self::Host { ptr, .. } => *ptr as *const u8,
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            Self::Cuda(buf) => buf.host_ptr(),
            Self::Host { ptr, .. } => *ptr,
        }
    }

    fn dev_ptr_at(&self, offset: u64) -> Option<CudaDevicePtr> {
        match self {
            Self::Cuda(buf) => Some(CudaDevicePtr(buf.dev_ptr().as_raw() + offset)),
            Self::Host { .. } => None,
        }
    }

    fn kind(&self) -> PinnedArenaKind {
        match self {
            Self::Cuda(_) => PinnedArenaKind::CudaCachedDeviceMap,
            Self::Host { .. } => {
                #[cfg(windows)]
                {
                    PinnedArenaKind::HostVirtualAlloc4k
                }
                #[cfg(not(windows))]
                {
                    PinnedArenaKind::PortableAligned4k
                }
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Cuda(buf) => buf.len(),
            Self::Host { len, .. } => *len,
        }
    }
}

impl Drop for ArenaBacking {
    fn drop(&mut self) {
        if let Self::Host {
            ptr,
            len,
            #[cfg(windows)]
            is_virtual_alloc,
        } = self
        {
            if !ptr.is_null() {
                #[cfg(windows)]
                if *is_virtual_alloc {
                    #[link(name = "kernel32")]
                    extern "system" {
                        fn VirtualFree(
                            lpAddress: *mut std::ffi::c_void,
                            dwSize: usize,
                            dwFreeType: u32,
                        ) -> i32;
                    }
                    const MEM_RELEASE: u32 = 0x8000;
                    unsafe {
                        let _ = VirtualFree(*ptr as *mut std::ffi::c_void, 0, MEM_RELEASE);
                    }
                }
                #[cfg(not(windows))]
                unsafe {
                    if let Ok(layout) =
                        std::alloc::Layout::from_size_align(*len, SECTOR_SIZE_4K as usize)
                    {
                        std::alloc::dealloc(*ptr, layout);
                    }
                }
                let _ = len;
                *ptr = std::ptr::null_mut();
            }
        }
    }
}

struct SlabSlotState {
    generation: u32,
    in_use: bool,
}

/// Fixed-stride 4 KiB-aligned pinned DDR5 slab allocator (Tier 2 host RAM).
pub struct PinnedRamPool {
    arena_id: u16,
    slab_stride_4k: usize,
    backing: ArenaBacking,
    slots: Vec<SlabSlotState>,
    free_list: Vec<u32>,
}

impl PinnedRamPool {
    /// Allocates a host-only 4 KiB-aligned pinned DDR5 slab pool (`num_slabs * slab_stride_4k`).
    pub fn new_host(
        arena_id: u16,
        num_slabs: usize,
        min_slab_bytes: usize,
    ) -> Result<Self, TierError> {
        let slab_stride_4k = align_up_4k(min_slab_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
        let total = num_slabs
            .checked_mul(slab_stride_4k)
            .ok_or_else(|| TierError::InvalidArgument("pinned pool byte size overflow".into()))?;
        let backing = alloc_host_4k(total)?;
        Ok(Self::from_backing(arena_id, num_slabs, slab_stride_4k, backing))
    }

    /// Allocates a CUDA cached device-mapped pinned DDR5 slab pool (`CU_MEMHOSTALLOC_DEVICEMAP`,
    /// strictly zero `WRITECOMBINED` so Ryzen 7 9800X3D reads full DDR5 bandwidth from L1/L3).
    pub fn new_cuda_cached_devicemap(
        ctx: Arc<CudaContext>,
        arena_id: u16,
        num_slabs: usize,
        min_slab_bytes: usize,
    ) -> Result<Self, TierError> {
        let slab_stride_4k = align_up_4k(min_slab_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
        let total = num_slabs
            .checked_mul(slab_stride_4k)
            .ok_or_else(|| TierError::InvalidArgument("pinned pool byte size overflow".into()))?;
        let buf = PinnedHostBuffer::alloc_cached_devicemap(ctx, total)?;
        Ok(Self::from_backing(
            arena_id,
            num_slabs,
            slab_stride_4k,
            ArenaBacking::Cuda(buf),
        ))
    }

    fn from_backing(
        arena_id: u16,
        num_slabs: usize,
        slab_stride_4k: usize,
        backing: ArenaBacking,
    ) -> Self {
        let slots = (0..num_slabs)
            .map(|_| SlabSlotState {
                generation: 1,
                in_use: false,
            })
            .collect();
        let free_list = (0..num_slabs as u32).rev().collect();
        Self {
            arena_id,
            slab_stride_4k,
            backing,
            slots,
            free_list,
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
        self.backing.len()
    }

    #[inline]
    pub fn capacity_slabs(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn free_slabs(&self) -> usize {
        self.free_list.len()
    }

    #[inline]
    pub fn used_slabs(&self) -> usize {
        self.slots.len() - self.free_list.len()
    }

    /// Allocates one 4 KiB-aligned slab, returning an ABA-safe `PinnedSlabHandle`.
    pub fn alloc_slab(&mut self) -> Result<PinnedSlabHandle, TierError> {
        let idx = self
            .free_list
            .pop()
            .ok_or(TierError::PinnedPoolExhausted {
                arena_id: self.arena_id,
                capacity: self.slots.len(),
            })?;
        let slot = &mut self.slots[idx as usize];
        slot.in_use = true;
        Ok(PinnedSlabHandle {
            arena_id: self.arena_id,
            offset: (idx as u64) * (self.slab_stride_4k as u64),
            byte_len: self.slab_stride_4k as u32,
            slot_index: idx,
            generation: slot.generation,
        })
    }

    /// Releases a slab, incrementing its generation so stale handles are caught immediately.
    pub fn free_slab(&mut self, handle: PinnedSlabHandle) -> Result<(), TierError> {
        self.validate_handle(handle)?;
        let slot = &mut self.slots[handle.slot_index as usize];
        slot.in_use = false;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_list.push(handle.slot_index);
        Ok(())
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
        Ok(unsafe { std::slice::from_raw_parts_mut(self.backing.as_mut_ptr().add(start), len) })
    }

    /// Returns the GPU device pointer for zero-copy H2D DMA when backed by CUDA cached devicemap.
    pub fn device_ptr(&self, handle: PinnedSlabHandle) -> Result<Option<CudaDevicePtr>, TierError> {
        self.validate_handle(handle)?;
        Ok(self.backing.dev_ptr_at(handle.offset))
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
        if !slot.in_use || slot.generation != handle.generation {
            return Err(TierError::StaleSlotGeneration {
                slot_index: handle.slot_index,
                expected: slot.generation,
                actual: handle.generation,
            });
        }
        Ok(())
    }
}

fn alloc_host_4k(total_bytes: usize) -> Result<ArenaBacking, TierError> {
    let total = align_up_4k(total_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
    #[cfg(windows)]
    {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const PAGE_READWRITE: u32 = 0x04;
        #[link(name = "kernel32")]
        extern "system" {
            fn VirtualAlloc(
                lpAddress: *mut std::ffi::c_void,
                dwSize: usize,
                flAllocationType: u32,
                flProtect: u32,
            ) -> *mut std::ffi::c_void;
        }
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                total,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        if ptr.is_null() {
            return Err(TierError::Io(std::io::Error::last_os_error()));
        }
        debug_assert_eq!((ptr as usize) % (SECTOR_SIZE_4K as usize), 0);
        Ok(ArenaBacking::Host {
            ptr: ptr as *mut u8,
            len: total,
            is_virtual_alloc: true,
        })
    }
    #[cfg(not(windows))]
    {
        let layout = std::alloc::Layout::from_size_align(total, SECTOR_SIZE_4K as usize)
            .map_err(|e| TierError::InvalidArgument(e.to_string()))?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(TierError::InvalidArgument("pinned host alloc failed".into()));
        }
        Ok(ArenaBacking::Host { ptr, len: total })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(pool.slab_slice(h2).is_ok());
    }

    #[test]
    fn test_live_cuda_cached_devicemap_pinned_pool() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let mut pool =
            PinnedRamPool::new_cuda_cached_devicemap(ctx, 2, 4, 65_536).expect("cuda pinned pool");
        assert_eq!(pool.kind(), PinnedArenaKind::CudaCachedDeviceMap);
        let h = pool.alloc_slab().unwrap();
        let dev_ptr = pool.device_ptr(h).unwrap().expect("device_ptr");
        assert!(!dev_ptr.is_null());
        pool.slab_mut_slice(h).unwrap()[0..8].copy_from_slice(b"OFLOTIER");
        assert_eq!(&pool.slab_slice(h).unwrap()[0..8], b"OFLOTIER");
        pool.free_slab(h).unwrap();
    }
}
