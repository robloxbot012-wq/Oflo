//! Cached zero-copy bidirectional GPU <-> CPU CUDA Mailbox (`< 8 us` round-trip target).
//!
//! Hardware Invariants (Zero Bugs Allowed):
//! - Control block and mapped activation/partial buffers are strictly allocated with
//!   **cached** `CU_MEMHOSTALLOC_DEVICEMAP` (`0x02`), NEVER `CU_MEMHOSTALLOC_WRITECOMBINED`,
//!   because the AMD Ryzen 7 9800X3D host thread spin-polls `req_seq` from L1/L3 cache.
//! - `req_seq` (offset 0, cache line 0) and `ack_seq` (offset 2624, cache line 41) live on
//!   strictly isolated 64-byte cache lines to eliminate PCIe/MESI false sharing.
//! - Host spin loop uses `core::hint::spin_loop()` (`_mm_pause()` on x86_64) — NEVER Intel `umwait`!
//! - GPU publishes requests via `st.release.sys.global.u64` and waits via
//!   `ld.acquire.sys.global.u64`; host pairs these with `Acquire` / `Release` `AtomicU64`
//!   accesses and zero-allocation inline request structs (`MailboxRequestInline`).

use crate::abi::{
    CudaDevicePtr, CudaMailboxControlBlock, OFLO_MAILBOX_MAX_BATCH, OFLO_MAILBOX_MAX_MISSES,
};
use crate::allocator::PinnedHostBuffer;
use crate::driver::{CudaContext, CudaResult, CU_MEMHOSTALLOC_WRITECOMBINED};
use std::mem::offset_of;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

// Compile-time cacheline-isolation invariant between GPU->Host req_seq and Host->GPU ack_seq.
const _: () = {
    let req_off = offset_of!(CudaMailboxControlBlock, req_seq);
    let ack_off = offset_of!(CudaMailboxControlBlock, ack_seq);
    assert!(req_off % 64 == 0);
    assert!(ack_off % 64 == 0);
    assert!(ack_off - req_off >= 64);
};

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

/// Zero-heap-allocation stack-resident GPU -> Host request buffer for hot decode loops.
///
/// Reusing a single `MailboxRequestInline` across all 40 layers eliminates 120 heap
/// allocations/token and shaves ~3–5 us off every mailbox handshake.
#[derive(Debug, Clone)]
pub struct MailboxRequestInline {
    pub seq: u64,
    pub layer_idx: u32,
    pub batch_tokens: u32,
    pub hidden_dim: u32,
    pub miss_count: u32,
    pub miss_expert_ids: [u32; OFLO_MAILBOX_MAX_MISSES],
    pub miss_token_masks: [u32; OFLO_MAILBOX_MAX_MISSES],
    pub miss_router_weights: [f32; OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH],
}

impl Default for MailboxRequestInline {
    fn default() -> Self {
        Self::new()
    }
}

impl MailboxRequestInline {
    pub const fn new() -> Self {
        Self {
            seq: 0,
            layer_idx: 0,
            batch_tokens: 0,
            hidden_dim: 0,
            miss_count: 0,
            miss_expert_ids: [0; OFLO_MAILBOX_MAX_MISSES],
            miss_token_masks: [0; OFLO_MAILBOX_MAX_MISSES],
            miss_router_weights: [0.0; OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH],
        }
    }

    #[inline]
    pub fn expert_ids(&self) -> &[u32] {
        &self.miss_expert_ids[..(self.miss_count as usize).min(OFLO_MAILBOX_MAX_MISSES)]
    }

    #[inline]
    pub fn token_masks(&self) -> &[u32] {
        &self.miss_token_masks[..(self.miss_count as usize).min(OFLO_MAILBOX_MAX_MISSES)]
    }

    #[inline]
    pub fn router_weights(&self) -> &[f32] {
        let n = (self.miss_count as usize).min(OFLO_MAILBOX_MAX_MISSES);
        &self.miss_router_weights[..n * OFLO_MAILBOX_MAX_BATCH]
    }

    /// Converts into an owned [`MailboxRequest`] (allocating only for non-hot callers).
    pub fn to_owned_request(&self) -> MailboxRequest {
        MailboxRequest {
            seq: self.seq,
            layer_idx: self.layer_idx,
            batch_tokens: self.batch_tokens,
            hidden_dim: self.hidden_dim,
            miss_count: self.miss_count,
            miss_expert_ids: self.expert_ids().to_vec(),
            miss_token_masks: self.token_masks().to_vec(),
            miss_router_weights: self.router_weights().to_vec(),
        }
    }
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

        // Round activation & partial buffers up to 64-byte multiples for 128-bit float4 & AVX-512 alignment.
        let act_bytes = (max_batch * hidden_dim * std::mem::size_of::<f32>())
            .max(64)
            .div_ceil(64)
            * 64;
        let activation_in_buf =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), act_bytes)?;
        let cpu_partial_out_buf = PinnedHostBuffer::alloc_cached_devicemap(ctx, act_bytes)?;

        assert_eq!(
            activation_in_buf.alloc_flags() & CU_MEMHOSTALLOC_WRITECOMBINED,
            0
        );
        assert_eq!(
            cpu_partial_out_buf.alloc_flags() & CU_MEMHOSTALLOC_WRITECOMBINED,
            0
        );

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

    #[inline]
    pub fn req_seq(&self) -> u64 {
        self.req_seq_atomic().load(Ordering::Acquire)
    }

    #[inline]
    pub fn ack_seq(&self) -> u64 {
        self.ack_seq_atomic().load(Ordering::Acquire)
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
            std::ptr::addr_of_mut!((*cb).miss_count).write_volatile(0);
            std::ptr::addr_of_mut!((*cb).dma_loaded_mask).write_volatile(0);
            std::ptr::addr_of_mut!((*cb).cpu_computed_mask).write_volatile(0);
        }
    }

    pub fn request_shutdown(&self) {
        self.shutdown_atomic().store(1, Ordering::Release);
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown_atomic().load(Ordering::Acquire) != 0
    }

    /// Zero-allocation non-blocking poll into a caller-reused [`MailboxRequestInline`].
    /// Returns `true` if a new request (`req_seq > last_seq`) was populated into `out`.
    #[inline]
    pub fn poll_request_inline(&self, last_seq: u64, out: &mut MailboxRequestInline) -> bool {
        let seq = self.req_seq_atomic().load(Ordering::Acquire);
        if seq <= last_seq {
            return false;
        }
        unsafe {
            let cb = self.control_block_ptr();
            let miss_count = (std::ptr::addr_of!((*cb).miss_count).read_volatile() as usize)
                .min(OFLO_MAILBOX_MAX_MISSES);
            out.seq = seq;
            out.layer_idx = std::ptr::addr_of!((*cb).layer_idx).read_volatile();
            out.batch_tokens = std::ptr::addr_of!((*cb).batch_tokens).read_volatile();
            out.hidden_dim = std::ptr::addr_of!((*cb).hidden_dim).read_volatile();
            out.miss_count = miss_count as u32;
            if miss_count > 0 {
                std::ptr::copy_nonoverlapping(
                    std::ptr::addr_of!((*cb).miss_expert_ids) as *const u32,
                    out.miss_expert_ids.as_mut_ptr(),
                    miss_count,
                );
                std::ptr::copy_nonoverlapping(
                    std::ptr::addr_of!((*cb).miss_token_masks) as *const u32,
                    out.miss_token_masks.as_mut_ptr(),
                    miss_count,
                );
                std::ptr::copy_nonoverlapping(
                    std::ptr::addr_of!((*cb).miss_router_weights) as *const f32,
                    out.miss_router_weights.as_mut_ptr(),
                    miss_count * OFLO_MAILBOX_MAX_BATCH,
                );
            }
        }
        true
    }

    /// Non-blocking check for a new GPU -> Host request with `req_seq > last_seq`.
    pub fn poll_request(&self, last_seq: u64) -> Option<MailboxRequest> {
        let mut inline = MailboxRequestInline::new();
        if self.poll_request_inline(last_seq, &mut inline) {
            Some(inline.to_owned_request())
        } else {
            None
        }
    }

    /// Ultra-low-latency zero-allocation adaptive spin-wait on AMD Ryzen 7 9800X3D
    /// (`_mm_pause()` via `core::hint::spin_loop()`, NEVER Intel `umwait`!).
    ///
    /// Keeps the hot poll loop strictly on `req_seq` (cache line 0) and checks `shutdown_flag`
    /// only every 64 spins to minimize L1/MESI line traffic during PCIe handshakes.
    #[inline]
    pub fn wait_request_inline_spin(
        &self,
        last_seq: u64,
        out: &mut MailboxRequestInline,
        max_spins: Option<u64>,
    ) -> bool {
        let req_atomic = self.req_seq_atomic();
        let mut spins: u64 = 0;
        loop {
            // Fast inline check avoids function call overhead until GPU publishes a new seq.
            if req_atomic.load(Ordering::Acquire) > last_seq
                && self.poll_request_inline(last_seq, out)
            {
                return true;
            }
            if (spins & 63) == 63 && self.is_shutdown() {
                return false;
            }
            spins += 1;
            if let Some(limit) = max_spins {
                if spins >= limit {
                    return false;
                }
            }
            std::hint::spin_loop();
            if spins > 4096 {
                // Mild Zen 5 pause smoothing only when idle between tokens.
                std::hint::spin_loop();
                std::hint::spin_loop();
            }
        }
    }

    /// Low-latency adaptive spin-wait on AMD Ryzen 7 9800X3D (`_mm_pause()` via `spin_loop()`,
    /// NEVER Intel `umwait`!). Returns `None` if shutdown is requested or `max_spins` elapses.
    pub fn wait_request_spin(
        &self,
        last_seq: u64,
        max_spins: Option<u64>,
    ) -> Option<MailboxRequest> {
        let mut inline = MailboxRequestInline::new();
        if self.wait_request_inline_spin(last_seq, &mut inline, max_spins) {
            Some(inline.to_owned_request())
        } else {
            None
        }
    }

    /// Fast-path pure-CPU completion ack (skips DMA slot copy; writes `dma_loaded_mask=0`,
    /// `cpu_computed_mask`, then `Ordering::Release` store to cacheline-isolated `ack_seq`).
    #[inline]
    pub fn publish_ack_cpu_only(&self, seq: u64, cpu_computed_mask: u64) {
        unsafe {
            let cb = self.control_block_mut_ptr();
            std::ptr::addr_of_mut!((*cb).dma_loaded_mask).write_volatile(0);
            std::ptr::addr_of_mut!((*cb).cpu_computed_mask).write_volatile(cpu_computed_mask);
        }
        self.ack_seq_atomic().store(seq, Ordering::Release);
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

    /// Runs a persistent zero-allocation Zen 5 host responder loop serving consecutive GPU
    /// mailbox requests across captured CUDA Graphs until `request_shutdown()` is signaled.
    ///
    /// `handler` receives `(req, activation_in_f32, cpu_partial_out_f32)` and returns
    /// `(dma_loaded_mask, cpu_computed_mask)` which is published immediately via `Release` store.
    pub fn run_persistent_worker<F>(self: &Arc<Self>, start_seq: u64, mut handler: F) -> u64
    where
        F: FnMut(&MailboxRequestInline, &[f32], &mut [f32]) -> (u64, u64),
    {
        let mut req = MailboxRequestInline::new();
        let mut last_seq = start_seq;
        let mut handled: u64 = 0;

        while self.wait_request_inline_spin(last_seq, &mut req, None) {
            let m = (req.batch_tokens as usize).clamp(1, self.max_batch);
            let act = self.activation_in_f32(m);
            let cpu_out = unsafe { self.cpu_partial_out_f32_mut(m) };
            let (dma_mask, cpu_mask) = handler(&req, act, cpu_out);
            if dma_mask == 0 {
                self.publish_ack_cpu_only(req.seq, cpu_mask);
            } else {
                self.publish_ack(req.seq, dma_mask, cpu_mask, &[]);
            }
            last_seq = req.seq;
            handled += 1;
        }
        handled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mailbox_control_block_cacheline_isolation_and_inline_accessors() {
        assert_eq!(offset_of!(CudaMailboxControlBlock, req_seq), 0);
        assert_eq!(offset_of!(CudaMailboxControlBlock, ack_seq), 2624);
        assert!(
            offset_of!(CudaMailboxControlBlock, ack_seq)
                - offset_of!(CudaMailboxControlBlock, req_seq)
                >= 64
        );

        let mut req = MailboxRequestInline::new();
        req.seq = 5;
        req.layer_idx = 12;
        req.batch_tokens = 2;
        req.hidden_dim = 2048;
        req.miss_count = 2;
        req.miss_expert_ids[0] = 7;
        req.miss_expert_ids[1] = 42;
        req.miss_token_masks[0] = 0b11;
        req.miss_token_masks[1] = 0b01;
        req.miss_router_weights[0] = 0.6;
        req.miss_router_weights[1] = 0.4;
        req.miss_router_weights[OFLO_MAILBOX_MAX_BATCH] = 0.5;

        assert_eq!(req.expert_ids(), &[7, 42]);
        assert_eq!(req.token_masks(), &[0b11, 0b01]);
        assert_eq!(req.router_weights().len(), 2 * OFLO_MAILBOX_MAX_BATCH);
        let owned = req.to_owned_request();
        assert_eq!(owned.seq, 5);
        assert_eq!(owned.miss_expert_ids, vec![7, 42]);
    }
}
