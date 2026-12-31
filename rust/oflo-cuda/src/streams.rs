//! Non-blocking CUDA streams, events, 3-stream Blackwell overlap bundles, Wave 1 Qwen4
//! GPU-resident mega-kernel bindings, and double-buffered PCIe Gen 5 H2D streaming pipelines.

use crate::abi::{CudaDevicePtr, CudaStreamHandle};
use crate::allocator::{CudaDeviceBuffer, PinnedHostBuffer};
use crate::driver::{
    CuEvent, CuStream, CudaContext, CudaError, CudaResult, CudaRetryPolicy, CUDA_ERROR_NOT_READY,
    CUDA_SUCCESS, CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, CU_STREAM_NON_BLOCKING,
};
use crate::module::{
    CudaFunction, CudaModule, DEFAULT_CUDA_BUILD_DIR, EMBEDDED_UNIFIED_FATBIN,
};
use std::ffi::c_void;
use std::path::PathBuf;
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
        let raw = CudaRetryPolicy::default().retry("cuStreamCreate", || {
            let mut s: CuStream = std::ptr::null_mut();
            ctx.driver().check("cuStreamCreate", unsafe {
                (ctx.driver().cu_stream_create)(&mut s, CU_STREAM_NON_BLOCKING)
            })?;
            Ok(s)
        })?;
        Ok(Self { ctx, raw })
    }

    pub fn with_priority(ctx: Arc<CudaContext>, priority: i32) -> CudaResult<Self> {
        ctx.make_current()?;
        let raw = CudaRetryPolicy::default().retry("cuStreamCreateWithPriority", || {
            let mut s: CuStream = std::ptr::null_mut();
            ctx.driver().check("cuStreamCreateWithPriority", unsafe {
                (ctx.driver().cu_stream_create_with_priority)(&mut s, CU_STREAM_NON_BLOCKING, priority)
            })?;
            Ok(s)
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
        CudaRetryPolicy::default().retry("cuStreamSynchronize", || {
            self.ctx.driver().check("cuStreamSynchronize", unsafe {
                (self.ctx.driver().cu_stream_synchronize)(self.raw)
            })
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

#[inline]
fn div_ceil_u32(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

#[inline]
fn ptr_arg<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

/// Wave 1 additive GPU-resident mega-kernels (`norms_rope_hc.fatbin` & `deltanet_ssm.fatbin`)
/// enabling zero-host-sync 40-layer Qwen4 decode and 1-sweep GPU-resident prefill.
pub struct Qwen4MegaKernels {
    ctx: Arc<CudaContext>,
    _modules: Vec<CudaModule>,
    hc_post_merge_branchwise_rmsnorm: Option<CudaFunction>,
    hc_down_inject_act: Option<CudaFunction>,
    hc_up_merge: Option<CudaFunction>,
    qwen4_qk_rmsnorm_rope_kv_write: Option<CudaFunction>,
    attn_gate_sigmoid: Option<CudaFunction>,
    deltanet_fused_decode_step: Option<CudaFunction>,
}

impl Qwen4MegaKernels {
    /// Loads the common `norms_rope_hc` and `deltanet_ssm` fatbin modules via the exact same
    /// discovery hierarchy as [`crate::module::KernelLibrary::load_default`].
    pub fn load_default(ctx: Arc<CudaContext>) -> CudaResult<Self> {
        let mut modules: Vec<CudaModule> = Vec::new();

        let try_load_dir = |dir: &std::path::Path, out: &mut Vec<CudaModule>| {
            let unified = dir.join("oflo_kernels.fatbin");
            if unified.is_file() {
                if let Ok(m) = CudaModule::load_file(Arc::clone(&ctx), &unified) {
                    out.push(m);
                    return;
                }
            }
            for rel in [
                "common/norms_rope_hc.fatbin",
                "common/deltanet_ssm.fatbin",
                "norms_rope_hc.fatbin",
                "deltanet_ssm.fatbin",
            ] {
                let p = dir.join(rel);
                if p.is_file() {
                    if let Ok(m) = CudaModule::load_file(Arc::clone(&ctx), &p) {
                        out.push(m);
                    }
                }
            }
        };

        if let Ok(explicit) = std::env::var("OFLO_FATBIN_PATH") {
            let p = PathBuf::from(explicit);
            if p.is_file() {
                if let Ok(m) = CudaModule::load_file(Arc::clone(&ctx), &p) {
                    modules.push(m);
                }
            } else if p.is_dir() {
                try_load_dir(&p, &mut modules);
            }
        }
        if modules.is_empty() {
            if let Ok(build_dir) = std::env::var("OFLO_CUDA_BUILD_DIR") {
                let p = PathBuf::from(build_dir);
                if p.is_dir() {
                    try_load_dir(&p.join("fatbins"), &mut modules);
                    if modules.is_empty() {
                        try_load_dir(&p, &mut modules);
                    }
                }
            }
        }
        if modules.is_empty() {
            if let Some(embedded) = EMBEDDED_UNIFIED_FATBIN {
                if let Ok(m) = CudaModule::load_data(
                    Arc::clone(&ctx),
                    "embedded:oflo_kernels.fatbin(mega)",
                    embedded,
                ) {
                    modules.push(m);
                }
            }
        }
        if modules.is_empty() {
            let mut dirs: Vec<PathBuf> = Vec::new();
            if let Ok(exe) = std::env::current_exe() {
                if let Some(parent) = exe.parent() {
                    dirs.push(parent.join("fatbins"));
                    dirs.push(parent.to_path_buf());
                }
            }
            dirs.push(PathBuf::from(DEFAULT_CUDA_BUILD_DIR).join("fatbins"));
            dirs.push(PathBuf::from(DEFAULT_CUDA_BUILD_DIR));
            for d in dirs {
                if d.is_dir() {
                    try_load_dir(&d, &mut modules);
                    if !modules.is_empty() {
                        break;
                    }
                }
            }
        }

        let find = |sym: &str| -> Option<CudaFunction> {
            for m in &modules {
                if let Ok(Some(f)) = m.try_get_function(sym) {
                    return Some(f);
                }
            }
            None
        };

        Ok(Self {
            ctx,
            hc_post_merge_branchwise_rmsnorm: find("oflo_hc_post_merge_branchwise_rmsnorm_f32"),
            hc_down_inject_act: find("oflo_hc_down_inject_act_f32"),
            hc_up_merge: find("oflo_hc_up_merge_f32"),
            qwen4_qk_rmsnorm_rope_kv_write: find("oflo_qwen4_qk_rmsnorm_rope_kv_write_f32"),
            attn_gate_sigmoid: find("oflo_attn_gate_sigmoid_f32"),
            deltanet_fused_decode_step: find("oflo_deltanet_fused_decode_step_f32"),
            _modules: modules,
        })
    }

    /// True if all 6 Wave 1 Qwen4 GPU-resident mega-kernels resolved cleanly.
    pub fn has_all_qwen4_kernels(&self) -> bool {
        self.hc_post_merge_branchwise_rmsnorm.is_some()
            && self.hc_down_inject_act.is_some()
            && self.hc_up_merge.is_some()
            && self.qwen4_qk_rmsnorm_rope_kv_write.is_some()
            && self.attn_gate_sigmoid.is_some()
            && self.deltanet_fused_decode_step.is_some()
    }

    /// Fuses optional HC post-merge residual scatter (`streams_out[t,s,d] = streams_in[t,s,d] +
    /// inject[t,s] * layer_out[t,d]`) + `[hc_count, d_emb]` branchwise RMSNorm (`tilde_r_out`).
    ///
    /// # Safety
    /// All non-null device pointers must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_post_merge_branchwise_rmsnorm_f32(
        &self,
        stream: CudaStreamHandle,
        streams_in: CudaDevicePtr,
        layer_out: CudaDevicePtr,
        inject_weights: CudaDevicePtr,
        branch_weight: CudaDevicePtr,
        streams_out: CudaDevicePtr,
        tilde_r_out: CudaDevicePtr,
        batch_tokens: u32,
        hc_count: u32,
        d_emb: u32,
        eps: f32,
        weight_offset: f32,
    ) -> CudaResult<()> {
        let f = self.hc_post_merge_branchwise_rmsnorm.ok_or_else(|| {
            CudaError::MissingKernel("oflo_hc_post_merge_branchwise_rmsnorm_f32".into())
        })?;
        let mut streams_in = streams_in.as_raw();
        let mut layer_out = layer_out.as_raw();
        let mut inject_weights = inject_weights.as_raw();
        let mut branch_weight = branch_weight.as_raw();
        let mut streams_out = streams_out.as_raw();
        let mut tilde_r_out = tilde_r_out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut hc_count = hc_count;
        let mut d_emb = d_emb;
        let mut eps = eps;
        let mut weight_offset = weight_offset;
        let mut params = [
            ptr_arg(&mut streams_in),
            ptr_arg(&mut layer_out),
            ptr_arg(&mut inject_weights),
            ptr_arg(&mut branch_weight),
            ptr_arg(&mut streams_out),
            ptr_arg(&mut tilde_r_out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hc_count),
            ptr_arg(&mut d_emb),
            ptr_arg(&mut eps),
            ptr_arg(&mut weight_offset),
        ];
        let block = (d_emb / 4).max(1).next_power_of_two().clamp(32, 512);
        f.launch(
            &self.ctx,
            (batch_tokens, hc_count, 1),
            (block, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Fuses `silu_out[t, i] = silu(di[t, i] * scale)` for `i < low_rank` and
    /// `inject_out[t, s] = 2 * sigmoid(di[t, low_rank + s] * scale)` for `s < hc_count`.
    ///
    /// # Safety
    /// All non-null device pointers must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inject_act_f32(
        &self,
        stream: CudaStreamHandle,
        di: CudaDevicePtr,
        silu_out: CudaDevicePtr,
        inject_out: CudaDevicePtr,
        batch_tokens: u32,
        low_rank: u32,
        hc_count: u32,
        di_stride: u32,
        scale: f32,
    ) -> CudaResult<()> {
        let f = self
            .hc_down_inject_act
            .ok_or_else(|| CudaError::MissingKernel("oflo_hc_down_inject_act_f32".into()))?;
        let mut di = di.as_raw();
        let mut silu_out = silu_out.as_raw();
        let mut inject_out = inject_out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut low_rank = low_rank;
        let mut hc_count = hc_count;
        let mut di_stride = di_stride;
        let mut scale = scale;
        let mut params = [
            ptr_arg(&mut di),
            ptr_arg(&mut silu_out),
            ptr_arg(&mut inject_out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut low_rank),
            ptr_arg(&mut hc_count),
            ptr_arg(&mut di_stride),
            ptr_arg(&mut scale),
        ];
        f.launch(
            &self.ctx,
            (batch_tokens, 1, 1),
            (64, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Fuses HC branch read-mix: `out[t, d] = scale * sum_s(sigmoid(up[t, s, d]) * tilde_r[t, s, d])`.
    ///
    /// # Safety
    /// All device pointers must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_merge_f32(
        &self,
        stream: CudaStreamHandle,
        tilde_r: CudaDevicePtr,
        up: CudaDevicePtr,
        out: CudaDevicePtr,
        batch_tokens: u32,
        hc_count: u32,
        d_emb: u32,
        scale: f32,
    ) -> CudaResult<()> {
        let f = self
            .hc_up_merge
            .ok_or_else(|| CudaError::MissingKernel("oflo_hc_up_merge_f32".into()))?;
        let mut tilde_r = tilde_r.as_raw();
        let mut up = up.as_raw();
        let mut out = out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut hc_count = hc_count;
        let mut d_emb = d_emb;
        let mut scale = scale;
        let mut params = [
            ptr_arg(&mut tilde_r),
            ptr_arg(&mut up),
            ptr_arg(&mut out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hc_count),
            ptr_arg(&mut d_emb),
            ptr_arg(&mut scale),
        ];
        let vec_d = div_ceil_u32(d_emb, 4);
        f.launch(
            &self.ctx,
            (div_ceil_u32(vec_d, 256).max(1), batch_tokens, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Fuses interleaved `[Q_h, Gate_h]` extract + QK-RMSNorm + partial IMRoPE + paged KV scatter write.
    ///
    /// # Safety
    /// All non-null device pointers must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_qk_rmsnorm_rope_kv_write_f32(
        &self,
        stream: CudaStreamHandle,
        q_in: CudaDevicePtr,
        q_out: CudaDevicePtr,
        gate_out: CudaDevicePtr,
        k: CudaDevicePtr,
        v: CudaDevicePtr,
        q_norm_weight: CudaDevicePtr,
        k_norm_weight: CudaDevicePtr,
        k_cache_pool: CudaDevicePtr,
        v_cache_pool: CudaDevicePtr,
        k_scales_pool: CudaDevicePtr,
        v_scales_pool: CudaDevicePtr,
        page_table: CudaDevicePtr,
        positions: CudaDevicePtr,
        batch_tokens: u32,
        n_head: u32,
        n_kv: u32,
        head_dim: u32,
        q_head_stride: u32,
        rope_dim: u32,
        page_tokens: u32,
        rms_eps: f32,
        norm_weight_offset: f32,
        rope_theta: f32,
        rope_freq_scale: f32,
        yarn_mscale: f32,
        rope_mode: u8,
        kv_dtype: u8,
    ) -> CudaResult<()> {
        let f = self.qwen4_qk_rmsnorm_rope_kv_write.ok_or_else(|| {
            CudaError::MissingKernel("oflo_qwen4_qk_rmsnorm_rope_kv_write_f32".into())
        })?;
        let mut q_in = q_in.as_raw();
        let mut q_out = q_out.as_raw();
        let mut gate_out = gate_out.as_raw();
        let mut k = k.as_raw();
        let mut v = v.as_raw();
        let mut q_norm_weight = q_norm_weight.as_raw();
        let mut k_norm_weight = k_norm_weight.as_raw();
        let mut k_cache_pool = k_cache_pool.as_raw();
        let mut v_cache_pool = v_cache_pool.as_raw();
        let mut k_scales_pool = k_scales_pool.as_raw();
        let mut v_scales_pool = v_scales_pool.as_raw();
        let mut page_table = page_table.as_raw();
        let mut positions = positions.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut n_head = n_head;
        let mut n_kv = n_kv;
        let mut head_dim = head_dim;
        let mut q_head_stride = q_head_stride;
        let mut rope_dim = rope_dim;
        let mut page_tokens = page_tokens;
        let mut rms_eps = rms_eps;
        let mut norm_weight_offset = norm_weight_offset;
        let mut rope_theta = rope_theta;
        let mut rope_freq_scale = rope_freq_scale;
        let mut yarn_mscale = yarn_mscale;
        let mut rope_mode = rope_mode;
        let mut kv_dtype = kv_dtype;
        let mut params = [
            ptr_arg(&mut q_in),
            ptr_arg(&mut q_out),
            ptr_arg(&mut gate_out),
            ptr_arg(&mut k),
            ptr_arg(&mut v),
            ptr_arg(&mut q_norm_weight),
            ptr_arg(&mut k_norm_weight),
            ptr_arg(&mut k_cache_pool),
            ptr_arg(&mut v_cache_pool),
            ptr_arg(&mut k_scales_pool),
            ptr_arg(&mut v_scales_pool),
            ptr_arg(&mut page_table),
            ptr_arg(&mut positions),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut n_head),
            ptr_arg(&mut n_kv),
            ptr_arg(&mut head_dim),
            ptr_arg(&mut q_head_stride),
            ptr_arg(&mut rope_dim),
            ptr_arg(&mut page_tokens),
            ptr_arg(&mut rms_eps),
            ptr_arg(&mut norm_weight_offset),
            ptr_arg(&mut rope_theta),
            ptr_arg(&mut rope_freq_scale),
            ptr_arg(&mut yarn_mscale),
            ptr_arg(&mut rope_mode),
            ptr_arg(&mut kv_dtype),
        ];
        // Match warp-cooperative float4 fast path (`blockDim.x == head_dim / 4` when multiple of 128)
        let block = if head_dim.is_multiple_of(128) && head_dim <= 256 {
            head_dim / 4
        } else {
            head_dim.clamp(32, 256)
        };
        f.launch(
            &self.ctx,
            (batch_tokens, n_head + n_kv, 1),
            (block, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Fused strided in-place `out[t, h, d] = attn_out[t, h, d] * sigmoid(gate_src[t, h, gate_off + d])`.
    ///
    /// # Safety
    /// All device pointers must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_gate_sigmoid_f32(
        &self,
        stream: CudaStreamHandle,
        attn_out: CudaDevicePtr,
        gate_src: CudaDevicePtr,
        out: CudaDevicePtr,
        batch_tokens: u32,
        n_head: u32,
        head_dim: u32,
        gate_head_stride: u32,
        gate_offset: u32,
    ) -> CudaResult<()> {
        let f = self
            .attn_gate_sigmoid
            .ok_or_else(|| CudaError::MissingKernel("oflo_attn_gate_sigmoid_f32".into()))?;
        let mut attn_out = attn_out.as_raw();
        let mut gate_src = gate_src.as_raw();
        let mut out = out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut n_head = n_head;
        let mut head_dim = head_dim;
        let mut gate_head_stride = gate_head_stride;
        let mut gate_offset = gate_offset;
        let mut params = [
            ptr_arg(&mut attn_out),
            ptr_arg(&mut gate_src),
            ptr_arg(&mut out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut n_head),
            ptr_arg(&mut head_dim),
            ptr_arg(&mut gate_head_stride),
            ptr_arg(&mut gate_offset),
        ];
        let block = (head_dim / 4).max(1).next_power_of_two().clamp(32, 256);
        f.launch(
            &self.ctx,
            (batch_tokens, n_head, 1),
            (block, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Single-launch GPU-resident `T == 1` Gated DeltaNet decode step (conv1d + SiLU + L2-norm +
    /// beta/alpha/dt_bias/ssm_a + recurrent state update + RMSNorm(ssm_norm)*sigmoid(gate)).
    ///
    /// # Safety
    /// All non-null device pointers must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn deltanet_fused_decode_step_f32(
        &self,
        stream: CudaStreamHandle,
        qkv_gate: CudaDevicePtr,
        ba: CudaDevicePtr,
        conv_state: CudaDevicePtr,
        conv_weight: CudaDevicePtr,
        ssm_a: CudaDevicePtr,
        dt_bias: CudaDevicePtr,
        ssm_norm: CudaDevicePtr,
        state: CudaDevicePtr,
        out: CudaDevicePtr,
        n_qk_groups: u32,
        n_v_heads: u32,
        state_size: u32,
        value_dim: u32,
        conv_kernel: u32,
        eps: f32,
    ) -> CudaResult<()> {
        let f = self.deltanet_fused_decode_step.ok_or_else(|| {
            CudaError::MissingKernel("oflo_deltanet_fused_decode_step_f32".into())
        })?;
        let mut qkv_gate = qkv_gate.as_raw();
        let mut ba = ba.as_raw();
        let mut conv_state = conv_state.as_raw();
        let mut conv_weight = conv_weight.as_raw();
        let mut ssm_a = ssm_a.as_raw();
        let mut dt_bias = dt_bias.as_raw();
        let mut ssm_norm = ssm_norm.as_raw();
        let mut state = state.as_raw();
        let mut out = out.as_raw();
        let mut n_qk_groups = n_qk_groups;
        let mut n_v_heads = n_v_heads;
        let mut state_size = state_size;
        let mut value_dim = value_dim;
        let mut conv_kernel = conv_kernel;
        let mut eps = eps;
        let mut params = [
            ptr_arg(&mut qkv_gate),
            ptr_arg(&mut ba),
            ptr_arg(&mut conv_state),
            ptr_arg(&mut conv_weight),
            ptr_arg(&mut ssm_a),
            ptr_arg(&mut dt_bias),
            ptr_arg(&mut ssm_norm),
            ptr_arg(&mut state),
            ptr_arg(&mut out),
            ptr_arg(&mut n_qk_groups),
            ptr_arg(&mut n_v_heads),
            ptr_arg(&mut state_size),
            ptr_arg(&mut value_dim),
            ptr_arg(&mut conv_kernel),
            ptr_arg(&mut eps),
        ];
        f.launch(
            &self.ctx,
            (n_qk_groups, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }
}

/// Double-buffered PCIe Gen 5 async H2D staging pipeline overlapping `StreamSet::dma_h2d`
/// with `StreamSet::compute` via cross-stream `CudaEvent`s (zero `compute.synchronize()` between
/// streamed cold experts or oversized dense layer slices!).
pub struct DoubleBufferedH2dPipeline {
    ctx: Arc<CudaContext>,
    slot_bytes: usize,
    staging_dev: [CudaDeviceBuffer; 2],
    staging_host: [PinnedHostBuffer; 2],
    dma_ready: [CudaEvent; 2],
    compute_done: [CudaEvent; 2],
    slot_in_flight: [bool; 2],
}

impl DoubleBufferedH2dPipeline {
    /// Allocates 2 device staging slabs (`2 * slot_bytes` VRAM) and 2 cached page-locked host
    /// staging slabs (`2 * slot_bytes` pinned RAM). Call BEFORE taking the DXGI WDDM baseline
    /// snapshot so steady-state non-local spill delta remains strictly `0.0 MiB`.
    pub fn new(ctx: Arc<CudaContext>, slot_bytes: usize) -> CudaResult<Self> {
        let cap = slot_bytes.max(4096);
        let d0 = CudaDeviceBuffer::alloc(Arc::clone(&ctx), cap)?;
        let d1 = CudaDeviceBuffer::alloc(Arc::clone(&ctx), cap)?;
        let h0 = PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), cap)?;
        let h1 = PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), cap)?;
        let r0 = CudaEvent::new(Arc::clone(&ctx), false)?;
        let r1 = CudaEvent::new(Arc::clone(&ctx), false)?;
        let c0 = CudaEvent::new(Arc::clone(&ctx), false)?;
        let c1 = CudaEvent::new(Arc::clone(&ctx), false)?;
        Ok(Self {
            ctx,
            slot_bytes: cap,
            staging_dev: [d0, d1],
            staging_host: [h0, h1],
            dma_ready: [r0, r1],
            compute_done: [c0, c1],
            slot_in_flight: [false, false],
        })
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Resets per-slot in-flight flags once both streams are synchronized between layers.
    pub fn reset_layer_state(&mut self) {
        self.slot_in_flight = [false, false];
    }

    /// Stages one or more `(slice, byte_offset)` segments into pinned host slot `slot & 1`,
    /// synchronizes ONLY that slot's prior DMA completion (`dma_ready[slot]`) so the host
    /// buffer is never clobbered, inserts GPU-side `dma_h2d.wait_event(&compute_done[slot])`
    /// so VRAM slot `slot` is never overwritten while compute reads it, enqueues async H2D on
    /// `streams.dma_h2d`, and records `dma_ready[slot]`.
    pub fn stage_and_upload_async(
        &mut self,
        slot_idx: usize,
        segments: &[(&[u8], usize)],
        total_bytes: usize,
        streams: &StreamSet,
    ) -> CudaResult<()> {
        let s = slot_idx & 1;
        if total_bytes > self.slot_bytes {
            return Err(CudaError::InvalidArgument(format!(
                "DoubleBufferedH2dPipeline: total_bytes {total_bytes} > slot_bytes {}",
                self.slot_bytes
            )));
        }
        if self.slot_in_flight[s] {
            // Ensure prior H2D finished reading `staging_host[s]` before CPU overwrites it.
            self.dma_ready[s].synchronize()?;
            // Ensure prior compute finished reading `staging_dev[s]` before H2D overwrites it.
            streams.dma_h2d.wait_event(&self.compute_done[s])?;
        }
        let host_ptr = self.staging_host[s].host_ptr();
        for &(seg, off) in segments {
            if off.saturating_add(seg.len()) > total_bytes {
                return Err(CudaError::InvalidArgument(format!(
                    "DoubleBufferedH2dPipeline: segment [{off}..{}] exceeds {total_bytes}",
                    off.saturating_add(seg.len())
                )));
            }
            unsafe {
                std::ptr::copy_nonoverlapping(seg.as_ptr(), host_ptr.add(off), seg.len());
            }
        }
        self.ctx.make_current()?;
        let drv = self.ctx.driver();
        drv.check("cuMemcpyHtoDAsync_v2(double_buf)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(
                self.staging_dev[s].dev_ptr().as_raw(),
                host_ptr.cast(),
                total_bytes,
                streams.dma_h2d.raw().as_raw(),
            )
        })?;
        streams.dma_h2d.record_event(&self.dma_ready[s])?;
        self.slot_in_flight[s] = true;
        Ok(())
    }

    /// Acquires direct mutable access to pinned host slot `slot & 1` (`[..total_bytes]`) for
    /// multi-core batched super-slab packing (e.g. 20 cold experts packed into 1x 32 MiB DMA):
    /// synchronizes ONLY `dma_ready[slot]` if that slot is in flight and inserts GPU-side
    /// `dma_h2d.wait_event(&compute_done[slot])` so VRAM slot `slot` is never clobbered.
    /// Must be followed by [`Self::commit_upload_async`] with the same `slot_idx` and `total_bytes`.
    pub fn begin_stage_slot_mut(
        &mut self,
        slot_idx: usize,
        total_bytes: usize,
        streams: &StreamSet,
    ) -> CudaResult<&mut [u8]> {
        let s = slot_idx & 1;
        if total_bytes > self.slot_bytes {
            return Err(CudaError::InvalidArgument(format!(
                "DoubleBufferedH2dPipeline: total_bytes {total_bytes} > slot_bytes {}",
                self.slot_bytes
            )));
        }
        if self.slot_in_flight[s] {
            self.dma_ready[s].synchronize()?;
            streams.dma_h2d.wait_event(&self.compute_done[s])?;
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.staging_host[s].host_ptr(), total_bytes) })
    }

    /// Commits an already-packed pinned host slot `slot & 1` (`total_bytes`) onto `streams.dma_h2d`
    /// and records `dma_ready[slot]`.
    pub fn commit_upload_async(
        &mut self,
        slot_idx: usize,
        total_bytes: usize,
        streams: &StreamSet,
    ) -> CudaResult<()> {
        let s = slot_idx & 1;
        if total_bytes > self.slot_bytes {
            return Err(CudaError::InvalidArgument(format!(
                "DoubleBufferedH2dPipeline: total_bytes {total_bytes} > slot_bytes {}",
                self.slot_bytes
            )));
        }
        self.ctx.make_current()?;
        let drv = self.ctx.driver();
        drv.check("cuMemcpyHtoDAsync_v2(double_buf_batch)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(
                self.staging_dev[s].dev_ptr().as_raw(),
                self.staging_host[s].host_ptr().cast(),
                total_bytes,
                streams.dma_h2d.raw().as_raw(),
            )
        })?;
        streams.dma_h2d.record_event(&self.dma_ready[s])?;
        self.slot_in_flight[s] = true;
        Ok(())
    }

    /// Returns the device base pointer of staging slot `slot_idx & 1`.
    #[inline]
    pub fn slot_dev_ptr(&self, slot_idx: usize) -> CudaDevicePtr {
        self.staging_dev[slot_idx & 1].dev_ptr()
    }

    /// Returns the `dma_ready` event recorded on `streams.dma_h2d` for slot `slot_idx & 1`,
    /// enabling multi-stream worker pools to wait directly on H2D completion without CPU stalls.
    #[inline]
    pub fn dma_ready_event(&self, slot_idx: usize) -> &CudaEvent {
        &self.dma_ready[slot_idx & 1]
    }

    /// Inserts GPU-side `streams.compute.wait_event(&dma_ready[slot & 1])` and returns the
    /// device pointer to `staging_dev[slot & 1]` ready for immediate Tensor Core execution.
    pub fn begin_compute_slot(
        &self,
        slot_idx: usize,
        streams: &StreamSet,
    ) -> CudaResult<CudaDevicePtr> {
        let s = slot_idx & 1;
        streams.compute.wait_event(&self.dma_ready[s])?;
        Ok(self.staging_dev[s].dev_ptr())
    }

    /// Records `compute_done[slot & 1]` on `streams.compute` so `dma_h2d` may safely reuse
    /// `staging_dev[slot & 1]` for expert `i + 2`.
    pub fn end_compute_slot(&self, slot_idx: usize, streams: &StreamSet) -> CudaResult<()> {
        let s = slot_idx & 1;
        streams.compute.record_event(&self.compute_done[s])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_rtx5080_qwen4_mega_kernels_and_double_buffered_h2d_pipeline() {
        let require = std::env::var("OFLO_REQUIRE_CUDA_KERNELS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let ctx = match CudaContext::new(0) {
            Ok(c) => c,
            Err(e) if require => panic!("CudaContext failed: {e}"),
            Err(_) => return,
        };
        let mega = Qwen4MegaKernels::load_default(Arc::clone(&ctx))
            .expect("Qwen4MegaKernels::load_default");
        assert!(
            mega.has_all_qwen4_kernels(),
            "expected all 6 Wave 1 Qwen4 GPU-resident mega-kernels to resolve from fatbins"
        );

        let streams = StreamSet::new(Arc::clone(&ctx)).expect("StreamSet::new");
        let slab_bytes = 64 * 1024usize;
        let mut pipe = DoubleBufferedH2dPipeline::new(Arc::clone(&ctx), slab_bytes)
            .expect("DoubleBufferedH2dPipeline::new");
        let out_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), slab_bytes).expect("out_dev");
        let mut readback = vec![0u8; slab_bytes];

        for iter in 0..16usize {
            let slot = iter & 1;
            let fill_a = ((iter * 37 + 11) & 0xFF) as u8;
            let fill_b = ((iter * 53 + 7) & 0xFF) as u8;
            let seg_a = vec![fill_a; 32 * 1024];
            let seg_b = vec![fill_b; 32 * 1024];
            pipe.stage_and_upload_async(slot, &[(&seg_a, 0), (&seg_b, 32 * 1024)], slab_bytes, &streams)
                .expect("stage_and_upload_async");
            let dev_ptr = pipe.begin_compute_slot(slot, &streams).expect("begin_compute_slot");
            out_dev
                .copy_from_device_async(dev_ptr, slab_bytes, &streams.compute)
                .expect("d2d copy");
            pipe.end_compute_slot(slot, &streams).expect("end_compute_slot");
            if iter == 15 {
                streams.compute.synchronize().expect("sync compute");
                out_dev.copy_to_host_sync(&mut readback).expect("d2h");
                assert!(readback[..32 * 1024].iter().all(|&b| b == fill_a));
                assert!(readback[32 * 1024..].iter().all(|&b| b == fill_b));
            }
        }
        streams.synchronize_all().expect("sync all");
    }
}
