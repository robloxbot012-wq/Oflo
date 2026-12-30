//! Non-blocking CUDA streams, events, and 3-stream Blackwell overlap bundles.

use crate::abi::CudaStreamHandle;
use crate::driver::{
    CuEvent, CuStream, CudaContext, CudaResult, CUDA_ERROR_NOT_READY, CUDA_SUCCESS,
    CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, CU_STREAM_NON_BLOCKING,
};
use std::sync::Arc;

/// Owned non-blocking CUDA stream.
pub struct CudaStream {
    ctx: Arc<CudaContext>,
    raw: CuStream,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new(ctx: Arc<CudaContext>) -> CudaResult<Self> {
        ctx.make_current()?;
        let mut raw: CuStream = std::ptr::null_mut();
        ctx.driver().check("cuStreamCreate", unsafe {
            (ctx.driver().cu_stream_create)(&mut raw, CU_STREAM_NON_BLOCKING)
        })?;
        Ok(Self { ctx, raw })
    }

    pub fn with_priority(ctx: Arc<CudaContext>, priority: i32) -> CudaResult<Self> {
        ctx.make_current()?;
        let mut raw: CuStream = std::ptr::null_mut();
        ctx.driver().check("cuStreamCreateWithPriority", unsafe {
            (ctx.driver().cu_stream_create_with_priority)(&mut raw, CU_STREAM_NON_BLOCKING, priority)
        })?;
        Ok(Self { ctx, raw })
    }

    #[inline]
    pub fn raw(&self) -> CudaStreamHandle {
        CudaStreamHandle(self.raw)
    }

    #[inline]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    pub fn synchronize(&self) -> CudaResult<()> {
        self.ctx.make_current()?;
        self.ctx.driver().check("cuStreamSynchronize", unsafe {
            (self.ctx.driver().cu_stream_synchronize)(self.raw)
        })
    }

    pub fn record_event(&self, event: &CudaEvent) -> CudaResult<()> {
        self.ctx.make_current()?;
        self.ctx.driver().check("cuEventRecord", unsafe {
            (self.ctx.driver().cu_event_record)(event.raw(), self.raw)
        })
    }

    pub fn wait_event(&self, event: &CudaEvent) -> CudaResult<()> {
        self.ctx.make_current()?;
        self.ctx.driver().check("cuStreamWaitEvent", unsafe {
            (self.ctx.driver().cu_stream_wait_event)(self.raw, event.raw(), 0)
        })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.driver().cu_stream_destroy_v2)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Owned CUDA event (fast timing-disabled by default for zero-overhead overlap sync).
pub struct CudaEvent {
    ctx: Arc<CudaContext>,
    raw: CuEvent,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new(ctx: Arc<CudaContext>, enable_timing: bool) -> CudaResult<Self> {
        ctx.make_current()?;
        let mut raw: CuEvent = std::ptr::null_mut();
        let flags = if enable_timing {
            CU_EVENT_DEFAULT
        } else {
            CU_EVENT_DISABLE_TIMING
        };
        ctx.driver().check("cuEventCreate", unsafe {
            (ctx.driver().cu_event_create)(&mut raw, flags)
        })?;
        Ok(Self { ctx, raw })
    }

    #[inline]
    pub fn raw(&self) -> CuEvent {
        self.raw
    }

    pub fn is_complete(&self) -> CudaResult<bool> {
        self.ctx.make_current()?;
        let code = unsafe { (self.ctx.driver().cu_event_query)(self.raw) };
        if code == CUDA_SUCCESS {
            Ok(true)
        } else if code == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            self.ctx.driver().check("cuEventQuery", code)?;
            unreachable!()
        }
    }

    pub fn synchronize(&self) -> CudaResult<()> {
        self.ctx.make_current()?;
        self.ctx.driver().check("cuEventSynchronize", unsafe {
            (self.ctx.driver().cu_event_synchronize)(self.raw)
        })
    }

    pub fn elapsed_ms_since(&self, start: &CudaEvent) -> CudaResult<f32> {
        self.ctx.make_current()?;
        let mut ms = 0.0f32;
        self.ctx.driver().check("cuEventElapsedTime", unsafe {
            (self.ctx.driver().cu_event_elapsed_time)(&mut ms, start.raw, self.raw)
        })?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.driver().cu_event_destroy_v2)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Dedicated multi-stream Blackwell overlap bundle:
/// - `compute`: main high-priority Attention / DeltaNet / Hot MoE / Epilogue stream
/// - `aux_compute`: concurrent Shared Expert compute stream
/// - `dma_h2d`: async PCIe Gen 5 H2D streaming & cold-expert promotion stream
/// - `dma_d2h`: async logit / SSM checkpoint D2H export stream
pub struct StreamSet {
    pub compute: CudaStream,
    pub aux_compute: CudaStream,
    pub dma_h2d: CudaStream,
    pub dma_d2h: CudaStream,
}

impl StreamSet {
    pub fn new(ctx: Arc<CudaContext>) -> CudaResult<Self> {
        Ok(Self {
            compute: CudaStream::with_priority(Arc::clone(&ctx), -1)?,
            aux_compute: CudaStream::with_priority(Arc::clone(&ctx), -1)?,
            dma_h2d: CudaStream::new(Arc::clone(&ctx))?,
            dma_d2h: CudaStream::new(ctx)?,
        })
    }

    pub fn synchronize_all(&self) -> CudaResult<()> {
        self.compute.synchronize()?;
        self.aux_compute.synchronize()?;
        self.dma_h2d.synchronize()?;
        self.dma_d2h.synchronize()?;
        Ok(())
    }
}
