//! Cached zero-copy bidirectional GPU <-> CPU CUDA Mailbox.
//!
//! Hardware Invariants (Zero Bugs Allowed):
//! - Control block and mapped activation/partial buffers are strictly allocated with
//!   **cached** `CU_MEMHOSTALLOC_DEVICEMAP` (`0x02`), NEVER `CU_MEMHOSTALLOC_WRITECOMBINED`,
//!   because the AMD Ryzen 7 9800X3D host thread spin-polls `req_seq` from L1/L3 cache.
//! - Host spin loop uses `core::hint::spin_loop()` (`_mm_pause()` on x86_64) — NEVER Intel `umwait`!
//! - GPU publishes requests via `__threadfence_system()` + `st.release.sys.global.u64` and
//!   waits via `ld.acquire.sys.global.u64`; host pairs these with `Acquire` / `Release`
//!   `AtomicU64` accesses on the same cache-line-separated addresses.

use crate::abi::{
    CudaDevicePtr, CudaMailboxControlBlock, OFLO_MAILBOX_MAX_BATCH, OFLO_MAILBOX_MAX_MISSES,
};
use crate::allocator::PinnedHostBuffer;
use crate::driver::{CudaContext, CudaResult, CU_MEMHOSTALLOC_WRITECOMBINED};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

/// Snapshot of a GPU -> Host cold-expert miss request received across the mailbox.
#[derive(Debug, Clone)]
pub struct MailboxRequest {
    pub seq: u64,
    pub layer_idx: u32,
    pub batch_tokens: u32,
    pub hidden_dim: u32,
    pub miss_count: u32,
    pub miss_expert_ids: Vec<u32>,
    pub miss_token_masks: Vec<u32>,
    /// Flattened `[miss_idx * OFLO_MAILBOX_MAX_BATCH + token_idx]` router probabilities.
    pub miss_router_weights: Vec<f32>,
}

/// Owned cached bidirectional GPU <-> CPU mailbox with mapped pinned activation & partial buffers.
pub struct CudaMailbox {
    ctrl_buf: PinnedHostBuffer,
    activation_in_buf: PinnedHostBuffer,
    cpu_partial_out_buf: PinnedHostBuffer,
    max_batch: usize,
    hidden_dim: usize,
}

unsafe impl Send for CudaMailbox {}
unsafe impl Sync for CudaMailbox {}

impl CudaMailbox {
    /// Allocates a cached `CU_MEMHOSTALLOC_DEVICEMAP` mailbox control block plus mapped
    /// FP32 activation input (`[max_batch, hidden_dim]`) and CPU partial accumulator buffers.
    pub fn new(ctx: Arc<CudaContext>, max_batch: usize, hidden_dim: usize) -> CudaResult<Self> {
        let max_batch = max_batch.clamp(1, OFLO_MAILBOX_MAX_BATCH);
        let ctrl_buf = PinnedHostBuffer::alloc_cached_devicemap(
            Arc::clone(&ctx),
            std::mem::size_of::<CudaMailboxControlBlock>(),
        )?;
        assert_eq!(
            ctrl_buf.alloc_flags() & CU_MEMHOSTALLOC_WRITECOMBINED,
            0,
            "CudaMailboxControlBlock MUST NEVER use CU_MEMHOSTALLOC_WRITECOMBINED"
        );

        let act_bytes = max_batch * hidden_dim * std::mem::size_of::<f32>();
        let activation_in_buf =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), act_bytes.max(64))?;
        let cpu_partial_out_buf =
            PinnedHostBuffer::alloc_cached_devicemap(ctx, act_bytes.max(64))?;

        let mailbox = Self {
            ctrl_buf,
            activation_in_buf,
            cpu_partial_out_buf,
            max_batch,
            hidden_dim,
        };

        // Wire mapped pinned buffer device pointers directly into the control block.
        unsafe {
            let cb = mailbox.control_block_mut_ptr();
            (*cb).activation_pinned_dev_ptr = mailbox.activation_in_buf.dev_ptr().as_raw();
            (*cb).cpu_partial_out_dev_ptr = mailbox.cpu_partial_out_buf.dev_ptr().as_raw();
        }

        Ok(mailbox)
    }

    #[inline]
    fn control_block_ptr(&self) -> *const CudaMailboxControlBlock {
        self.ctrl_buf.host_ptr() as *const CudaMailboxControlBlock
    }

    #[inline]
    fn control_block_mut_ptr(&self) -> *mut CudaMailboxControlBlock {
        self.ctrl_buf.host_ptr() as *mut CudaMailboxControlBlock
    }

    #[inline]
    fn req_seq_atomic(&self) -> &AtomicU64 {
        unsafe { &*(&(*self.control_block_ptr()).req_seq as *const u64 as *const AtomicU64) }
    }

    #[inline]
    fn ack_seq_atomic(&self) -> &AtomicU64 {
        unsafe { &*(&(*self.control_block_ptr()).ack_seq as *const u64 as *const AtomicU64) }
    }

    #[inline]
    fn shutdown_atomic(&self) -> &AtomicU32 {
        unsafe { &*(&(*self.control_block_ptr()).shutdown_flag as *const u32 as *const AtomicU32) }
    }

    #[inline]
    pub fn control_block_dev_ptr(&self) -> CudaDevicePtr {
        self.ctrl_buf.dev_ptr()
    }

    #[inline]
    pub fn activation_in_dev_ptr(&self) -> CudaDevicePtr {
        self.activation_in_buf.dev_ptr()
    }

    #[inline]
    pub fn cpu_partial_out_dev_ptr(&self) -> CudaDevicePtr {
        self.cpu_partial_out_buf.dev_ptr()
    }

    #[inline]
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[inline]
    pub fn control_block_alloc_flags(&self) -> u32 {
        self.ctrl_buf.alloc_flags()
    }

    /// Reads the GPU-written FP32 activations slice (`[batch_tokens * hidden_dim]`) directly from
    /// cached pinned host RAM (zero copy!).
    #[inline]
    pub fn activation_in_f32(&self, batch_tokens: usize) -> &[f32] {
        let count = (batch_tokens.min(self.max_batch)) * self.hidden_dim;
        unsafe { std::slice::from_raw_parts(self.activation_in_buf.host_ptr() as *const f32, count) }
    }

    /// Mutable view of the mapped FP32 CPU partial accumulator (`[batch_tokens * hidden_dim]`).
    /// Host writes its canonical ascending-expert_id FP32 sum here BEFORE calling `publish_ack`.
    ///
    /// # Safety
    /// Caller must ensure exclusive write access to the mapped CPU partial buffer (i.e. only the
    /// single host worker handling the current `req_seq` writes to it before `publish_ack`).
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn cpu_partial_out_f32_mut(&self, batch_tokens: usize) -> &mut [f32] {
        let count = (batch_tokens.min(self.max_batch)) * self.hidden_dim;
        std::slice::from_raw_parts_mut(self.cpu_partial_out_buf.host_ptr() as *mut f32, count)
    }

    /// Resets sequence numbers and shutdown flag while keeping mapped device pointers intact.
    pub fn reset(&self) {
        self.shutdown_atomic().store(0, Ordering::Relaxed);
        self.req_seq_atomic().store(0, Ordering::Relaxed);
        self.ack_seq_atomic().store(0, Ordering::Release);
        unsafe {
            let cb = self.control_block_mut_ptr();
            (*cb).miss_count = 0;
            (*cb).dma_loaded_mask = 0;
            (*cb).cpu_computed_mask = 0;
        }
    }

    pub fn request_shutdown(&self) {
        self.shutdown_atomic().store(1, Ordering::Release);
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown_atomic().load(Ordering::Acquire) != 0
    }

    /// Non-blocking check for a new GPU -> Host request with `req_seq > last_seq`.
    pub fn poll_request(&self, last_seq: u64) -> Option<MailboxRequest> {
        let seq = self.req_seq_atomic().load(Ordering::Acquire);
        if seq <= last_seq {
            return None;
        }
        unsafe {
            let cb = self.control_block_ptr();
            let miss_count =
                (std::ptr::addr_of!((*cb).miss_count).read_volatile() as usize).min(OFLO_MAILBOX_MAX_MISSES);
            let mut miss_expert_ids = vec![0u32; miss_count];
            let mut miss_token_masks = vec![0u32; miss_count];
            let mut miss_router_weights = vec![0.0f32; miss_count * OFLO_MAILBOX_MAX_BATCH];
            if miss_count > 0 {
                std::ptr::copy_nonoverlapping(
                    std::ptr::addr_of!((*cb).miss_expert_ids) as *const u32,
                    miss_expert_ids.as_mut_ptr(),
                    miss_count,
                );
                std::ptr::copy_nonoverlapping(
                    std::ptr::addr_of!((*cb).miss_token_masks) as *const u32,
                    miss_token_masks.as_mut_ptr(),
                    miss_count,
                );
                std::ptr::copy_nonoverlapping(
                    std::ptr::addr_of!((*cb).miss_router_weights) as *const f32,
                    miss_router_weights.as_mut_ptr(),
                    miss_count * OFLO_MAILBOX_MAX_BATCH,
                );
            }
            Some(MailboxRequest {
                seq,
                layer_idx: std::ptr::addr_of!((*cb).layer_idx).read_volatile(),
                batch_tokens: std::ptr::addr_of!((*cb).batch_tokens).read_volatile(),
                hidden_dim: std::ptr::addr_of!((*cb).hidden_dim).read_volatile(),
                miss_count: miss_count as u32,
                miss_expert_ids,
                miss_token_masks,
                miss_router_weights,
            })
        }
    }

    /// Low-latency adaptive spin-wait on AMD Ryzen 7 9800X3D (`_mm_pause()` via `spin_loop()`,
    /// NEVER Intel `umwait`!). Returns `None` if shutdown is requested or `max_spins` elapses.
    pub fn wait_request_spin(
        &self,
        last_seq: u64,
        max_spins: Option<u64>,
    ) -> Option<MailboxRequest> {
        let mut spins: u64 = 0;
        loop {
            if let Some(req) = self.poll_request(last_seq) {
                return Some(req);
            }
            if self.is_shutdown() {
                return None;
            }
            if let Some(limit) = max_spins {
                spins += 1;
                if spins >= limit {
                    return None;
                }
            }
            std::hint::spin_loop();
        }
    }

    /// Publishes host cold-expert completion (`dma_loaded_mask`, `cpu_computed_mask`,
    /// `staged_vram_slots`) followed by a `Release` store to `ack_seq`, unblocking the GPU's
    /// `ld.acquire.sys.global.u64` spin immediately.
    pub fn publish_ack(
        &self,
        seq: u64,
        dma_loaded_mask: u64,
        cpu_computed_mask: u64,
        staged_vram_slots: &[u32],
    ) {
        unsafe {
            let cb = self.control_block_mut_ptr();
            std::ptr::addr_of_mut!((*cb).dma_loaded_mask).write_volatile(dma_loaded_mask);
            std::ptr::addr_of_mut!((*cb).cpu_computed_mask).write_volatile(cpu_computed_mask);
            let n = staged_vram_slots.len().min(OFLO_MAILBOX_MAX_MISSES);
            if n > 0 {
                std::ptr::copy_nonoverlapping(
                    staged_vram_slots.as_ptr(),
                    std::ptr::addr_of_mut!((*cb).staged_vram_slots) as *mut u32,
                    n,
                );
            }
        }
        // Release store ensures cpu_partial_out_f32 and metadata writes are globally visible
        // before GPU observes ack_seq == seq via ld.acquire.sys.global.u64.
        self.ack_seq_atomic().store(seq, Ordering::Release);
    }
}
