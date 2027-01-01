//! Type-safe kernel dispatch facade over `CudaContext` + `KernelLibrary`.
//!
//! # Safety Contract
//! All `unsafe fn` launch wrappers on [`KernelDispatcher`] enqueue asynchronous GPU kernels via
//! `cuLaunchKernel`; callers must ensure every [`CudaDevicePtr`] argument points to valid,
//! properly sized device/mapped memory in the associated [`CudaContext`] that stays alive until
//! `stream` synchronizes.

#![allow(clippy::missing_safety_doc)]

use crate::abi::{
    gpu_quant_capability_mask, CudaDevicePtr, CudaStreamHandle, OfloDeltaNetDesc,
    OfloFlashAttnDesc, OfloGemmDesc, OfloGemvDesc, OfloMlaHeadProjDesc, OfloMoeExpertDesc,
    OfloQuantFormat, OfloRopeV2Params, OfloWeightLayout,
};
use crate::allocator::CudaDeviceBuffer;
use crate::driver::{CudaContext, CudaError, CudaResult};
use crate::module::{CudaFunction, KernelLibrary};
use crate::streams::CudaStream;
use oflo_tensor::QuantCapabilityMask;
use std::ffi::c_void;
use std::sync::Arc;

#[inline]
fn div_ceil(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

#[inline]
fn require(opt: Option<CudaFunction>, name: &str) -> CudaResult<CudaFunction> {
    opt.ok_or_else(|| CudaError::MissingKernel(name.to_string()))
}

#[inline]
fn ptr_arg<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

/// High-level Blackwell kernel dispatcher binding all common and arch-specialized kernels.
pub struct KernelDispatcher {
    ctx: Arc<CudaContext>,
    lib: Arc<KernelLibrary>,
}

impl KernelDispatcher {
    pub fn new(ctx: Arc<CudaContext>, lib: Arc<KernelLibrary>) -> Self {
        Self { ctx, lib }
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    pub fn library(&self) -> &Arc<KernelLibrary> {
        &self.lib
    }

    /// Returns the bitmask of `QuantFormat`s supported on this dispatcher's GPU track.
    pub fn gpu_quant_capability_mask(&self) -> QuantCapabilityMask {
        gpu_quant_capability_mask(self.ctx.arch())
    }

    #[inline]
    pub fn has_layernorm_and_gelu(&self) -> bool {
        let t = self.lib.table();
        t.layernorm_f32.is_some() && t.gelu_tanh_f32.is_some() && t.geglu_f32.is_some()
    }

    #[inline]
    pub fn has_deltanet_fused_decode(&self) -> bool {
        self.lib.table().deltanet_fused_decode_step.is_some()
    }

    #[inline]
    pub fn has_gemv_fused2(&self) -> bool {
        self.lib.table().gemv_fused2.is_some()
    }

    #[inline]
    pub fn has_mla_splitkv(&self) -> bool {
        let t = self.lib.table();
        t.mla_decode_splitkv.is_some() && t.mla_splitkv_reduce.is_some()
    }

    #[inline]
    pub fn has_mla_prefill_tc(&self) -> bool {
        self.lib.table().mla_prefill.is_some()
    }

    pub unsafe fn smoke_vector_add(
        &self,
        stream: CudaStreamHandle,
        a: CudaDevicePtr,
        b: CudaDevicePtr,
        out: CudaDevicePtr,
        n: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().smoke_vector_add, "oflo_smoke_vector_add_f32")?;
        let mut a = a.as_raw();
        let mut b = b.as_raw();
        let mut out = out.as_raw();
        let mut n = n;
        let mut params = [ptr_arg(&mut a), ptr_arg(&mut b), ptr_arg(&mut out), ptr_arg(&mut n)];
        let block = 256u32;
        f.launch(&self.ctx, (div_ceil(n, block), 1, 1), (block, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm_f32(
        &self,
        stream: CudaStreamHandle,
        x: CudaDevicePtr,
        residual_in: CudaDevicePtr,
        weight: CudaDevicePtr,
        out: CudaDevicePtr,
        residual_out: CudaDevicePtr,
        batch_tokens: u32,
        hidden_dim: u32,
        eps: f32,
        weight_offset: f32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().rmsnorm_f32, "oflo_rmsnorm_f32")?;
        let mut x = x.as_raw();
        let mut residual_in = residual_in.as_raw();
        let mut weight = weight.as_raw();
        let mut out = out.as_raw();
        let mut residual_out = residual_out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut hidden_dim = hidden_dim;
        let mut eps = eps;
        let mut weight_offset = weight_offset;
        let mut params = [
            ptr_arg(&mut x),
            ptr_arg(&mut residual_in),
            ptr_arg(&mut weight),
            ptr_arg(&mut out),
            ptr_arg(&mut residual_out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hidden_dim),
            ptr_arg(&mut eps),
            ptr_arg(&mut weight_offset),
        ];
        let block = hidden_dim.next_power_of_two().clamp(32, 1024);
        f.launch(&self.ctx, (batch_tokens, 1, 1), (block, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk_rmsnorm_rope_kv_write(
        &self,
        stream: CudaStreamHandle,
        q: CudaDevicePtr,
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
        let f = require(
            self.lib.table().qk_rmsnorm_rope_kv_write,
            "oflo_qk_rmsnorm_rope_kv_write",
        )?;
        let mut q = q.as_raw();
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
            ptr_arg(&mut q),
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
        f.launch(
            &self.ctx,
            (batch_tokens, n_head + n_kv, 1),
            (head_dim.clamp(32, 256), 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    pub unsafe fn swiglu_f32(
        &self,
        stream: CudaStreamHandle,
        gate: CudaDevicePtr,
        up: CudaDevicePtr,
        out: CudaDevicePtr,
        total_elems: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().swiglu_f32, "oflo_swiglu_f32")?;
        let mut gate = gate.as_raw();
        let mut up = up.as_raw();
        let mut out = out.as_raw();
        let mut total_elems = total_elems;
        let mut params = [
            ptr_arg(&mut gate),
            ptr_arg(&mut up),
            ptr_arg(&mut out),
            ptr_arg(&mut total_elems),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(total_elems, 256), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_pre_mix_f32(
        &self,
        stream: CudaStreamHandle,
        streams_in: CudaDevicePtr,
        alpha_pre: CudaDevicePtr,
        h_res: CudaDevicePtr,
        layer_in_out: CudaDevicePtr,
        streams_res_out: CudaDevicePtr,
        batch_tokens: u32,
        hc_count: u32,
        d_model: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().hc_pre_mix_f32, "oflo_hc_pre_mix_f32")?;
        let mut streams_in = streams_in.as_raw();
        let mut alpha_pre = alpha_pre.as_raw();
        let mut h_res = h_res.as_raw();
        let mut layer_in_out = layer_in_out.as_raw();
        let mut streams_res_out = streams_res_out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut hc_count = hc_count;
        let mut d_model = d_model;
        let mut params = [
            ptr_arg(&mut streams_in),
            ptr_arg(&mut alpha_pre),
            ptr_arg(&mut h_res),
            ptr_arg(&mut layer_in_out),
            ptr_arg(&mut streams_res_out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hc_count),
            ptr_arg(&mut d_model),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(d_model, 256), batch_tokens, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_post_merge_f32(
        &self,
        stream: CudaStreamHandle,
        streams_res: CudaDevicePtr,
        layer_out: CudaDevicePtr,
        alpha_post: CudaDevicePtr,
        streams_out: CudaDevicePtr,
        batch_tokens: u32,
        hc_count: u32,
        d_model: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().hc_post_merge_f32, "oflo_hc_post_merge_f32")?;
        let mut streams_res = streams_res.as_raw();
        let mut layer_out = layer_out.as_raw();
        let mut alpha_post = alpha_post.as_raw();
        let mut streams_out = streams_out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut hc_count = hc_count;
        let mut d_model = d_model;
        let mut params = [
            ptr_arg(&mut streams_res),
            ptr_arg(&mut layer_out),
            ptr_arg(&mut alpha_post),
            ptr_arg(&mut streams_out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hc_count),
            ptr_arg(&mut d_model),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(d_model, 256), batch_tokens, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn deltanet_conv1d_silu(
        &self,
        stream: CudaStreamHandle,
        x: CudaDevicePtr,
        conv_state: CudaDevicePtr,
        weight: CudaDevicePtr,
        bias: CudaDevicePtr,
        out: CudaDevicePtr,
        seq_len: u32,
        channels: u32,
        kernel_size: u32,
        apply_silu: u32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().deltanet_conv1d_silu,
            "oflo_deltanet_conv1d_silu_f32",
        )?;
        let mut x = x.as_raw();
        let mut conv_state = conv_state.as_raw();
        let mut weight = weight.as_raw();
        let mut bias = bias.as_raw();
        let mut out = out.as_raw();
        let mut seq_len = seq_len;
        let mut channels = channels;
        let mut kernel_size = kernel_size;
        let mut apply_silu = apply_silu;
        let mut params = [
            ptr_arg(&mut x),
            ptr_arg(&mut conv_state),
            ptr_arg(&mut weight),
            ptr_arg(&mut bias),
            ptr_arg(&mut out),
            ptr_arg(&mut seq_len),
            ptr_arg(&mut channels),
            ptr_arg(&mut kernel_size),
            ptr_arg(&mut apply_silu),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(channels, 256), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn deltanet_recurrent_decode(
        &self,
        stream: CudaStreamHandle,
        q: CudaDevicePtr,
        k: CudaDevicePtr,
        v: CudaDevicePtr,
        beta: CudaDevicePtr,
        decay: CudaDevicePtr,
        state: CudaDevicePtr,
        out: CudaDevicePtr,
        seq_len: u32,
        group_count: u32,
        state_size: u32,
        value_dim: u32,
        apply_l2_norm: u32,
        eps: f32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().deltanet_recurrent_decode,
            "oflo_deltanet_recurrent_decode_f32",
        )?;
        let mut q = q.as_raw();
        let mut k = k.as_raw();
        let mut v = v.as_raw();
        let mut beta = beta.as_raw();
        let mut decay = decay.as_raw();
        let mut state = state.as_raw();
        let mut out = out.as_raw();
        let mut seq_len = seq_len;
        let mut group_count = group_count;
        let mut state_size = state_size;
        let mut value_dim = value_dim;
        let mut apply_l2_norm = apply_l2_norm;
        let mut eps = eps;
        let mut params = [
            ptr_arg(&mut q),
            ptr_arg(&mut k),
            ptr_arg(&mut v),
            ptr_arg(&mut beta),
            ptr_arg(&mut decay),
            ptr_arg(&mut state),
            ptr_arg(&mut out),
            ptr_arg(&mut seq_len),
            ptr_arg(&mut group_count),
            ptr_arg(&mut state_size),
            ptr_arg(&mut value_dim),
            ptr_arg(&mut apply_l2_norm),
            ptr_arg(&mut eps),
        ];
        let warps_per_cta = 4u32;
        f.launch(
            &self.ctx,
            (div_ceil(value_dim, warps_per_cta), group_count, 1),
            (warps_per_cta * 32, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn deltanet_wy_prefill(
        &self,
        stream: CudaStreamHandle,
        q: CudaDevicePtr,
        k: CudaDevicePtr,
        v: CudaDevicePtr,
        beta: CudaDevicePtr,
        decay: CudaDevicePtr,
        state: CudaDevicePtr,
        out: CudaDevicePtr,
        seq_len: u32,
        group_count: u32,
        state_size: u32,
        value_dim: u32,
        apply_l2_norm: u32,
        eps: f32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().deltanet_wy_prefill,
            "oflo_deltanet_wy_prefill_f32",
        )?;
        let mut q = q.as_raw();
        let mut k = k.as_raw();
        let mut v = v.as_raw();
        let mut beta = beta.as_raw();
        let mut decay = decay.as_raw();
        let mut state = state.as_raw();
        let mut out = out.as_raw();
        let mut seq_len = seq_len;
        let mut group_count = group_count;
        let mut state_size = state_size;
        let mut value_dim = value_dim;
        let mut apply_l2_norm = apply_l2_norm;
        let mut eps = eps;
        let mut params = [
            ptr_arg(&mut q),
            ptr_arg(&mut k),
            ptr_arg(&mut v),
            ptr_arg(&mut beta),
            ptr_arg(&mut decay),
            ptr_arg(&mut state),
            ptr_arg(&mut out),
            ptr_arg(&mut seq_len),
            ptr_arg(&mut group_count),
            ptr_arg(&mut state_size),
            ptr_arg(&mut value_dim),
            ptr_arg(&mut apply_l2_norm),
            ptr_arg(&mut eps),
        ];
        // Single-wave 512-thread WY chunked prefill (C=64, V_TILE=32) with 91,392 B dynamic SMEM
        // holding full chunk s_K[64][128] + s_Q[64][128] + s_T[64][65] + s_U[64][33] + scalars.
        f.launch(
            &self.ctx,
            (div_ceil(value_dim, 32), group_count, 1),
            (512, 1, 1),
            91_392,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dequant_to_f32(
        &self,
        stream: CudaStreamHandle,
        src_weights: CudaDevicePtr,
        dst_f32: CudaDevicePtr,
        rows: u32,
        cols: u32,
        quant_format: u16,
        weight_layout: u8,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().dequant_to_f32, "oflo_dequant_to_f32")?;
        let mut src_weights = src_weights.as_raw();
        let mut dst_f32 = dst_f32.as_raw();
        let mut rows = rows;
        let mut cols = cols;
        let mut quant_format = quant_format;
        let mut weight_layout = weight_layout;
        let mut params = [
            ptr_arg(&mut src_weights),
            ptr_arg(&mut dst_f32),
            ptr_arg(&mut rows),
            ptr_arg(&mut cols),
            ptr_arg(&mut quant_format),
            ptr_arg(&mut weight_layout),
        ];
        let n_sub32 = div_ceil(cols, 32);
        f.launch(
            &self.ctx,
            (div_ceil(n_sub32, 8), rows, 1),
            (8, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    pub unsafe fn gemv(&self, stream: CudaStreamHandle, mut desc: OfloGemvDesc) -> CudaResult<()> {
        let f = require(self.lib.table().gemv, "oflo_gemv")?;
        let warps_per_cta = 4u32;
        let rows_per_cta = warps_per_cta * 4;
        let mut params = [ptr_arg(&mut desc)];
        f.launch(
            &self.ctx,
            (div_ceil(desc.rows, rows_per_cta), 1, 1),
            (warps_per_cta * 32, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Returns `true` iff `cols` satisfies `oflo_gemv_iq_sm120`'s 256-element K-tile
    /// invariant (`k_tiles = cols >> 8`, `cols > 0 && cols % 256 == 0`).
    #[inline]
    pub const fn gemv_iq_supports_cols(cols: u32) -> bool {
        cols > 0 && (cols & 255) == 0
    }

    pub unsafe fn gemv_iq(&self, stream: CudaStreamHandle, mut desc: OfloGemvDesc) -> CudaResult<()> {
        if !Self::gemv_iq_supports_cols(desc.cols) {
            return self.gemv(stream, desc);
        }
        let f = require(self.lib.table().gemv_iq, "oflo_gemv_iq")?;
        let warps_per_cta = 4u32;
        let rows_per_cta = warps_per_cta * 4;
        let mut params = [ptr_arg(&mut desc)];
        f.launch(
            &self.ctx,
            (div_ceil(desc.rows, rows_per_cta), 1, 1),
            (warps_per_cta * 32, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    pub unsafe fn gemv_batch(&self, stream: CudaStreamHandle, mut desc: OfloGemmDesc) -> CudaResult<()> {
        let f = require(self.lib.table().gemv_batch, "oflo_gemv_batch")?;
        let warps_per_cta = 4u32;
        let rows_per_cta = warps_per_cta * 4;
        let mut params = [ptr_arg(&mut desc)];
        f.launch(
            &self.ctx,
            (div_ceil(desc.n, rows_per_cta), 1, 1),
            (warps_per_cta * 32, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    pub unsafe fn gemm_bf16_mma(&self, stream: CudaStreamHandle, mut desc: OfloGemmDesc) -> CudaResult<()> {
        let f = require(self.lib.table().gemm_bf16_mma, "oflo_gemm_bf16_mma")?;
        let mut params = [ptr_arg(&mut desc)];
        f.launch(
            &self.ctx,
            (div_ceil(desc.n, 32), div_ceil(desc.m, 64), 1),
            (128, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    pub unsafe fn gemm_fp8_mma(&self, stream: CudaStreamHandle, mut desc: OfloGemmDesc) -> CudaResult<()> {
        let f = require(self.lib.table().gemm_fp8_mma, "oflo_gemm_fp8_mma")?;
        let mut params = [ptr_arg(&mut desc)];
        f.launch(
            &self.ctx,
            (div_ceil(desc.n, 32), div_ceil(desc.m, 64), 1),
            (128, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_mxfp4_native_mma(
        &self,
        stream: CudaStreamHandle,
        a_blocks: CudaDevicePtr,
        w_blocks: CudaDevicePtr,
        c_out: CudaDevicePtr,
        m: u32,
        n: u32,
        k: u32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().gemm_mxfp4_native_mma,
            "oflo_gemm_mxfp4_native_mma_sm120",
        )?;
        let mut a_blocks = a_blocks.as_raw();
        let mut w_blocks = w_blocks.as_raw();
        let mut c_out = c_out.as_raw();
        let mut m = m;
        let mut n = n;
        let mut k = k;
        let mut params = [
            ptr_arg(&mut a_blocks),
            ptr_arg(&mut w_blocks),
            ptr_arg(&mut c_out),
            ptr_arg(&mut m),
            ptr_arg(&mut n),
            ptr_arg(&mut k),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(n, 8), div_ceil(m, 16), 1),
            (32, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_router_mailbox(
        &self,
        stream: CudaStreamHandle,
        router_logits: CudaDevicePtr,
        router_bias: CudaDevicePtr,
        cache_dir: CudaDevicePtr,
        act_in_gpu: CudaDevicePtr,
        act_in_pinned: CudaDevicePtr,
        hit_expert_ids: CudaDevicePtr,
        hit_slot_ids: CudaDevicePtr,
        hit_token_masks: CudaDevicePtr,
        hit_router_weights: CudaDevicePtr,
        hit_count_out: CudaDevicePtr,
        mailbox: CudaDevicePtr,
        layer_idx: u32,
        batch_tokens: u32,
        hidden_dim: u32,
        n_experts: u32,
        top_k: u32,
        use_sigmoid: u32,
        norm_topk_prob: u32,
        routed_scaling_factor: f32,
        next_req_seq: u64,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().moe_router_mailbox,
            "oflo_moe_router_mailbox_f32",
        )?;
        let mut router_logits = router_logits.as_raw();
        let mut router_bias = router_bias.as_raw();
        let mut cache_dir = cache_dir.as_raw();
        let mut act_in_gpu = act_in_gpu.as_raw();
        let mut act_in_pinned = act_in_pinned.as_raw();
        let mut hit_expert_ids = hit_expert_ids.as_raw();
        let mut hit_slot_ids = hit_slot_ids.as_raw();
        let mut hit_token_masks = hit_token_masks.as_raw();
        let mut hit_router_weights = hit_router_weights.as_raw();
        let mut hit_count_out = hit_count_out.as_raw();
        let mut mailbox = mailbox.as_raw();
        let mut layer_idx = layer_idx;
        let mut batch_tokens = batch_tokens;
        let mut hidden_dim = hidden_dim;
        let mut n_experts = n_experts;
        let mut top_k = top_k;
        let mut use_sigmoid = use_sigmoid;
        let mut norm_topk_prob = norm_topk_prob;
        let mut routed_scaling_factor = routed_scaling_factor;
        let mut next_req_seq = next_req_seq;
        let mut params = [
            ptr_arg(&mut router_logits),
            ptr_arg(&mut router_bias),
            ptr_arg(&mut cache_dir),
            ptr_arg(&mut act_in_gpu),
            ptr_arg(&mut act_in_pinned),
            ptr_arg(&mut hit_expert_ids),
            ptr_arg(&mut hit_slot_ids),
            ptr_arg(&mut hit_token_masks),
            ptr_arg(&mut hit_router_weights),
            ptr_arg(&mut hit_count_out),
            ptr_arg(&mut mailbox),
            ptr_arg(&mut layer_idx),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hidden_dim),
            ptr_arg(&mut n_experts),
            ptr_arg(&mut top_k),
            ptr_arg(&mut use_sigmoid),
            ptr_arg(&mut norm_topk_prob),
            ptr_arg(&mut routed_scaling_factor),
            ptr_arg(&mut next_req_seq),
        ];
        f.launch(&self.ctx, (1, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    pub unsafe fn moe_grouped_forward(
        &self,
        stream: CudaStreamHandle,
        mut desc: OfloMoeExpertDesc,
    ) -> CudaResult<()> {
        let f_gu = require(
            self.lib.table().moe_grouped_gate_up_swiglu,
            "oflo_moe_grouped_gate_up_swiglu",
        )?;
        let f_dn = require(
            self.lib.table().moe_grouped_down_canonical,
            "oflo_moe_grouped_down_canonical",
        )?;
        let warps_per_cta = 4u32;
        let rows_per_cta = warps_per_cta * 4;

        let mut p1 = [ptr_arg(&mut desc)];
        f_gu.launch(
            &self.ctx,
            (div_ceil(desc.ffn_dim, rows_per_cta), desc.max_hits.max(1), 1),
            (warps_per_cta * 32, 1, 1),
            0,
            stream,
            &mut p1,
        )?;

        let mut p2 = [ptr_arg(&mut desc)];
        f_dn.launch(
            &self.ctx,
            (div_ceil(desc.hidden_dim, rows_per_cta), 1, 1),
            (warps_per_cta * 32, 1, 1),
            0,
            stream,
            &mut p2,
        )
    }

    pub unsafe fn mailbox_wait_ack(
        &self,
        stream: CudaStreamHandle,
        mailbox: CudaDevicePtr,
        expected_seq: u64,
        max_spin_iters: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().mailbox_wait_ack, "oflo_mailbox_wait_ack")?;
        let mut mailbox = mailbox.as_raw();
        let mut expected_seq = expected_seq;
        let mut max_spin_iters = max_spin_iters;
        let mut params = [
            ptr_arg(&mut mailbox),
            ptr_arg(&mut expected_seq),
            ptr_arg(&mut max_spin_iters),
        ];
        f.launch(&self.ctx, (1, 1, 1), (1, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mailbox_epilogue_merge(
        &self,
        stream: CudaStreamHandle,
        mailbox: CudaDevicePtr,
        residual_f32: CudaDevicePtr,
        gpu_hot_f32: CudaDevicePtr,
        dma_staged_f32: CudaDevicePtr,
        shared_f32: CudaDevicePtr,
        cpu_partial_f32: CudaDevicePtr,
        out_f32: CudaDevicePtr,
        total_elems: u32,
        expected_seq: u64,
        wait_in_kernel: u32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().mailbox_epilogue_merge,
            "oflo_mailbox_epilogue_merge_f32",
        )?;
        let mut mailbox = mailbox.as_raw();
        let mut residual_f32 = residual_f32.as_raw();
        let mut gpu_hot_f32 = gpu_hot_f32.as_raw();
        let mut dma_staged_f32 = dma_staged_f32.as_raw();
        let mut shared_f32 = shared_f32.as_raw();
        let mut cpu_partial_f32 = cpu_partial_f32.as_raw();
        let mut out_f32 = out_f32.as_raw();
        let mut total_elems = total_elems;
        let mut expected_seq = expected_seq;
        let mut wait_in_kernel = wait_in_kernel;
        let mut params = [
            ptr_arg(&mut mailbox),
            ptr_arg(&mut residual_f32),
            ptr_arg(&mut gpu_hot_f32),
            ptr_arg(&mut dma_staged_f32),
            ptr_arg(&mut shared_f32),
            ptr_arg(&mut cpu_partial_f32),
            ptr_arg(&mut out_f32),
            ptr_arg(&mut total_elems),
            ptr_arg(&mut expected_seq),
            ptr_arg(&mut wait_in_kernel),
        ];
        let grid_x = if wait_in_kernel != 0 {
            1
        } else {
            div_ceil(total_elems, 256)
        };
        f.launch(&self.ctx, (grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    pub unsafe fn flash_attn_prefill(
        &self,
        stream: CudaStreamHandle,
        mut desc: OfloFlashAttnDesc,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().flash_attn_prefill, "oflo_flash_attn_prefill")?;
        let mut params = [ptr_arg(&mut desc)];
        if self.ctx.arch().is_consumer_blackwell() {
            // sm_120 tiled Tensor Core FlashAttention-2: Br=64, Bc=32, 128 threads/CTA (ldmatrix + XOR swizzle)
            f.launch(
                &self.ctx,
                (div_ceil(desc.q_len, 64), desc.n_head, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        } else {
            f.launch(
                &self.ctx,
                (desc.q_len, desc.n_head, 1),
                (desc.head_dim.clamp(32, 256), 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub unsafe fn flash_attn_decode_splitkv(
        &self,
        stream: CudaStreamHandle,
        mut desc: OfloFlashAttnDesc,
    ) -> CudaResult<()> {
        let f_sp = require(
            self.lib.table().flash_attn_decode_splitkv,
            "oflo_flash_attn_decode_splitkv",
        )?;
        let f_rd = require(
            self.lib.table().flash_attn_splitkv_reduce,
            "oflo_flash_attn_splitkv_reduce",
        )?;
        let n_splits = desc.n_splits.max(1);
        desc.n_splits = n_splits;
        let block_d = desc.head_dim.clamp(32, 256);

        let mut p1 = [ptr_arg(&mut desc)];
        f_sp.launch(
            &self.ctx,
            (n_splits, desc.n_head, desc.q_len),
            (block_d, 1, 1),
            0,
            stream,
            &mut p1,
        )?;

        let mut p2 = [ptr_arg(&mut desc)];
        f_rd.launch(
            &self.ctx,
            (desc.q_len, desc.n_head, 1),
            (block_d, 1, 1),
            0,
            stream,
            &mut p2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mla_decode(
        &self,
        stream: CudaStreamHandle,
        q_nope_absorbed: CudaDevicePtr,
        q_pe: CudaDevicePtr,
        ckv_cache: CudaDevicePtr,
        kpe_cache: CudaDevicePtr,
        sparse_indices: CudaDevicePtr,
        out_latent: CudaDevicePtr,
        q_len: u32,
        kv_len: u32,
        active_kv_len: u32,
        n_head: u32,
        kv_lora_rank: u32,
        rope_dim: u32,
        scale: f32,
        cache_is_f32: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().mla_decode, "oflo_mla_decode")?;
        let mut q_nope_absorbed = q_nope_absorbed.as_raw();
        let mut q_pe = q_pe.as_raw();
        let mut ckv_cache = ckv_cache.as_raw();
        let mut kpe_cache = kpe_cache.as_raw();
        let mut sparse_indices = sparse_indices.as_raw();
        let mut out_latent = out_latent.as_raw();
        let mut q_len = q_len;
        let mut kv_len = kv_len;
        let mut active_kv_len = active_kv_len;
        let mut n_head = n_head;
        let mut kv_lora_rank = kv_lora_rank;
        let mut rope_dim = rope_dim;
        let mut scale = scale;
        let mut cache_is_f32 = cache_is_f32;
        let mut params = [
            ptr_arg(&mut q_nope_absorbed),
            ptr_arg(&mut q_pe),
            ptr_arg(&mut ckv_cache),
            ptr_arg(&mut kpe_cache),
            ptr_arg(&mut sparse_indices),
            ptr_arg(&mut out_latent),
            ptr_arg(&mut q_len),
            ptr_arg(&mut kv_len),
            ptr_arg(&mut active_kv_len),
            ptr_arg(&mut n_head),
            ptr_arg(&mut kv_lora_rank),
            ptr_arg(&mut rope_dim),
            ptr_arg(&mut scale),
            ptr_arg(&mut cache_is_f32),
        ];
        f.launch(
            &self.ctx,
            (q_len, n_head, 1),
            (kv_lora_rank.clamp(32, 512), 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn csa2_indexer_score(
        &self,
        stream: CudaStreamHandle,
        q_idx: CudaDevicePtr,
        q_weights: CudaDevicePtr,
        k_idx_cache: CudaDevicePtr,
        scores_out: CudaDevicePtr,
        q_len: u32,
        kv_len: u32,
        n_idx_heads: u32,
        idx_dim: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().csa2_indexer_score, "oflo_csa2_indexer_score")?;
        let mut q_idx = q_idx.as_raw();
        let mut q_weights = q_weights.as_raw();
        let mut k_idx_cache = k_idx_cache.as_raw();
        let mut scores_out = scores_out.as_raw();
        let mut q_len = q_len;
        let mut kv_len = kv_len;
        let mut n_idx_heads = n_idx_heads;
        let mut idx_dim = idx_dim;
        let mut params = [
            ptr_arg(&mut q_idx),
            ptr_arg(&mut q_weights),
            ptr_arg(&mut k_idx_cache),
            ptr_arg(&mut scores_out),
            ptr_arg(&mut q_len),
            ptr_arg(&mut kv_len),
            ptr_arg(&mut n_idx_heads),
            ptr_arg(&mut idx_dim),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(kv_len, 256), q_len, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_gather_iq4nl(
        &self,
        stream: CudaStreamHandle,
        staged_iq4nl_rows: CudaDevicePtr,
        head_weights: CudaDevicePtr,
        out_f32: CudaDevicePtr,
        batch_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        concat_heads: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().ple_gather_iq4nl, "oflo_ple_gather_iq4nl_f32")?;
        let mut staged_iq4nl_rows = staged_iq4nl_rows.as_raw();
        let mut head_weights = head_weights.as_raw();
        let mut out_f32 = out_f32.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut n_heads = n_heads;
        let mut head_dim = head_dim;
        let mut concat_heads = concat_heads;
        let mut params = [
            ptr_arg(&mut staged_iq4nl_rows),
            ptr_arg(&mut head_weights),
            ptr_arg(&mut out_f32),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut n_heads),
            ptr_arg(&mut head_dim),
            ptr_arg(&mut concat_heads),
        ];
        f.launch(
            &self.ctx,
            (batch_tokens, n_heads, 1),
            ((head_dim >> 5).max(1), 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn engram_gated_inject(
        &self,
        stream: CudaStreamHandle,
        hidden_in: CudaDevicePtr,
        q_proj: CudaDevicePtr,
        k_mem: CudaDevicePtr,
        v_mem: CudaDevicePtr,
        hidden_out: CudaDevicePtr,
        batch_tokens: u32,
        hidden_dim: u32,
        key_dim: u32,
        inv_sqrt_key_dim: f32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().engram_gated_inject, "oflo_engram_gated_inject_f32")?;
        let mut hidden_in = hidden_in.as_raw();
        let mut q_proj = q_proj.as_raw();
        let mut k_mem = k_mem.as_raw();
        let mut v_mem = v_mem.as_raw();
        let mut hidden_out = hidden_out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut hidden_dim = hidden_dim;
        let mut key_dim = key_dim;
        let mut inv_sqrt_key_dim = inv_sqrt_key_dim;
        let mut params = [
            ptr_arg(&mut hidden_in),
            ptr_arg(&mut q_proj),
            ptr_arg(&mut k_mem),
            ptr_arg(&mut v_mem),
            ptr_arg(&mut hidden_out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hidden_dim),
            ptr_arg(&mut key_dim),
            ptr_arg(&mut inv_sqrt_key_dim),
        ];
        f.launch(&self.ctx, (batch_tokens, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    /// Advisory L2 persisting-window warmup: no-op on tracks without `oflo_l2_warm_persist`
    /// (`sm8x` / `sm100`).
    pub unsafe fn l2_warm_persist(
        &self,
        stream: CudaStreamHandle,
        ptr: CudaDevicePtr,
        num_bytes: u64,
        sink_out: CudaDevicePtr,
    ) -> CudaResult<()> {
        let Some(f) = self.lib.table().l2_warm_persist else {
            return Ok(());
        };
        let mut ptr = ptr.as_raw();
        let mut num_bytes = num_bytes;
        let mut sink_out = sink_out.as_raw();
        let mut params = [ptr_arg(&mut ptr), ptr_arg(&mut num_bytes), ptr_arg(&mut sink_out)];
        let lines = num_bytes.div_ceil(128) as u32;
        f.launch(
            &self.ctx,
            (div_ceil(lines.max(1), 256), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    pub unsafe fn d2d_copy_u128(
        &self,
        stream: CudaStreamHandle,
        src: CudaDevicePtr,
        dst: CudaDevicePtr,
        num_bytes: u64,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().d2d_copy_u128, "oflo_d2d_copy_u128")?;
        let mut src = src.as_raw();
        let mut dst = dst.as_raw();
        let mut num_bytes = num_bytes;
        let mut params = [ptr_arg(&mut src), ptr_arg(&mut dst), ptr_arg(&mut num_bytes)];
        let vecs = num_bytes.div_ceil(16) as u32;
        let grid = div_ceil(vecs.max(1), 256).min(256);
        f.launch(&self.ctx, (grid, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    /// Deterministic warp-reduced FP32 argmax with exact lowest-`token_id` tie-breaking.
    /// Uses 2-pass reduction when `n > 4096` and `scratch_vals`/`scratch_idxs` (at least
    /// `256` entries each) are non-null; falls back to single-CTA `oflo_argmax_f32` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn argmax_f32(
        &self,
        stream: CudaStreamHandle,
        logits: CudaDevicePtr,
        n: u32,
        out_idx: CudaDevicePtr,
        out_val: CudaDevicePtr,
        scratch_vals: CudaDevicePtr,
        scratch_idxs: CudaDevicePtr,
    ) -> CudaResult<()> {
        if n > 4096 && !scratch_vals.is_null() && !scratch_idxs.is_null() {
            if let (Some(p1), Some(p2)) = (
                self.lib.table().argmax_f32_pass1,
                self.lib.table().argmax_f32_pass2,
            ) {
                let num_blocks = div_ceil(n, 1024).clamp(1, 256);
                let mut logits_raw = logits.as_raw();
                let mut bv_raw = scratch_vals.as_raw();
                let mut bi_raw = scratch_idxs.as_raw();
                let mut n_val = n;
                let mut params1 = [
                    ptr_arg(&mut logits_raw),
                    ptr_arg(&mut bv_raw),
                    ptr_arg(&mut bi_raw),
                    ptr_arg(&mut n_val),
                ];
                p1.launch(
                    &self.ctx,
                    (num_blocks, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params1,
                )?;

                let mut nb_val = num_blocks;
                let mut oi_raw = out_idx.as_raw();
                let mut ov_raw = out_val.as_raw();
                let mut params2 = [
                    ptr_arg(&mut bv_raw),
                    ptr_arg(&mut bi_raw),
                    ptr_arg(&mut nb_val),
                    ptr_arg(&mut oi_raw),
                    ptr_arg(&mut ov_raw),
                ];
                return p2.launch(&self.ctx, (1, 1, 1), (256, 1, 1), 0, stream, &mut params2);
            }
        }

        let f = require(self.lib.table().argmax_f32, "oflo_argmax_f32")?;
        let mut logits_raw = logits.as_raw();
        let mut n_val = n;
        let mut oi_raw = out_idx.as_raw();
        let mut ov_raw = out_val.as_raw();
        let mut params = [
            ptr_arg(&mut logits_raw),
            ptr_arg(&mut n_val),
            ptr_arg(&mut oi_raw),
            ptr_arg(&mut ov_raw),
        ];
        f.launch(&self.ctx, (1, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    /// GPU-side MoE prefill Top-K + canonical ascending `expert_id` CSR bucket permutation
    /// + active-expert bitmask (avoids host D2H/H2D router round-trips).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prefill_bucket_gpu(
        &self,
        stream: CudaStreamHandle,
        router_logits: CudaDevicePtr,
        router_bias: CudaDevicePtr,
        topk_eids_out: CudaDevicePtr,
        topk_weights_out: CudaDevicePtr,
        expert_offsets: CudaDevicePtr,
        bucket_token_ids: CudaDevicePtr,
        bucket_weights: CudaDevicePtr,
        active_mask_out: CudaDevicePtr,
        batch_tokens: u32,
        n_experts: u32,
        top_k: u32,
        use_sigmoid: u32,
        norm_topk: u32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().moe_prefill_bucket_gpu,
            "oflo_moe_prefill_bucket_gpu",
        )?;
        let mut router_logits = router_logits.as_raw();
        let mut router_bias = router_bias.as_raw();
        let mut topk_eids_out = topk_eids_out.as_raw();
        let mut topk_weights_out = topk_weights_out.as_raw();
        let mut expert_offsets = expert_offsets.as_raw();
        let mut bucket_token_ids = bucket_token_ids.as_raw();
        let mut bucket_weights = bucket_weights.as_raw();
        let mut active_mask_out = active_mask_out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut n_experts = n_experts;
        let mut top_k = top_k;
        let mut use_sigmoid = use_sigmoid;
        let mut norm_topk = norm_topk;
        let mut params = [
            ptr_arg(&mut router_logits),
            ptr_arg(&mut router_bias),
            ptr_arg(&mut topk_eids_out),
            ptr_arg(&mut topk_weights_out),
            ptr_arg(&mut expert_offsets),
            ptr_arg(&mut bucket_token_ids),
            ptr_arg(&mut bucket_weights),
            ptr_arg(&mut active_mask_out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut n_experts),
            ptr_arg(&mut top_k),
            ptr_arg(&mut use_sigmoid),
            ptr_arg(&mut norm_topk),
        ];
        f.launch(&self.ctx, (1, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    /// Fused dual-projection Gate+Up+SiLU decode GEMV (`M = 1`) on `sm_120a`/`sm_121a`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_fused2_sm120(
        &self,
        stream: CudaStreamHandle,
        w_gate: CudaDevicePtr,
        w_up: CudaDevicePtr,
        x: CudaDevicePtr,
        y: CudaDevicePtr,
        rows: u32,
        cols: u32,
        quant_format: u16,
        weight_layout: u8,
        scale: f32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().gemv_fused2, "oflo_gemv_fused2_sm120")?;
        let mut w_gate = w_gate.as_raw();
        let mut w_up = w_up.as_raw();
        let mut x = x.as_raw();
        let mut y = y.as_raw();
        let mut rows = rows;
        let mut cols = cols;
        let mut quant_format = quant_format;
        let mut weight_layout = weight_layout;
        let mut scale = scale;
        let mut params = [
            ptr_arg(&mut w_gate),
            ptr_arg(&mut w_up),
            ptr_arg(&mut x),
            ptr_arg(&mut y),
            ptr_arg(&mut rows),
            ptr_arg(&mut cols),
            ptr_arg(&mut quant_format),
            ptr_arg(&mut weight_layout),
            ptr_arg(&mut scale),
        ];
        let grid_x = div_ceil(rows, 4).max(1);
        f.launch(&self.ctx, (grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
    }

    /// Native `sm_120a`/`sm_121a` NVFP4 (`scale_vec::4X.ue4m3`) MMA GEMM.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_nvfp4_native_mma(
        &self,
        stream: CudaStreamHandle,
        a_blocks: CudaDevicePtr,
        w_blocks: CudaDevicePtr,
        c_out: CudaDevicePtr,
        m: u32,
        n: u32,
        k: u32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().gemm_nvfp4_native_mma,
            "oflo_gemm_nvfp4_native_mma_sm120",
        )?;
        let mut a_blocks = a_blocks.as_raw();
        let mut w_blocks = w_blocks.as_raw();
        let mut c_out = c_out.as_raw();
        let mut m = m;
        let mut n = n;
        let mut k = k;
        let mut params = [
            ptr_arg(&mut a_blocks),
            ptr_arg(&mut w_blocks),
            ptr_arg(&mut c_out),
            ptr_arg(&mut m),
            ptr_arg(&mut n),
            ptr_arg(&mut k),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(n, 8).max(1), div_ceil(m, 16).max(1), 1),
            (32, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Device-indirect `pos_dev` Split-KV FlashAttention decode (CUDA Graph capturable).
    pub unsafe fn flash_attn_decode_splitkv_posdev(
        &self,
        stream: CudaStreamHandle,
        mut desc: OfloFlashAttnDesc,
        pos_dev: CudaDevicePtr,
    ) -> CudaResult<()> {
        let f_sp = require(
            self.lib.table().flash_attn_decode_splitkv_posdev,
            "oflo_flash_attn_decode_splitkv_posdev_sm120",
        )?;
        let f_rd = require(
            self.lib.table().flash_attn_splitkv_reduce,
            "oflo_flash_attn_splitkv_reduce",
        )?;
        let n_splits = desc.n_splits.max(1);
        desc.n_splits = n_splits;
        let block_d = desc.head_dim.clamp(32, 256);

        let mut pos_dev_raw = pos_dev.as_raw();
        let mut p1 = [ptr_arg(&mut desc), ptr_arg(&mut pos_dev_raw)];
        f_sp.launch(
            &self.ctx,
            (n_splits, desc.n_head, desc.q_len),
            (block_d, 1, 1),
            0,
            stream,
            &mut p1,
        )?;

        let mut p2 = [ptr_arg(&mut desc)];
        f_rd.launch(
            &self.ctx,
            (desc.q_len, desc.n_head, 1),
            (block_d, 1, 1),
            0,
            stream,
            &mut p2,
        )
    }

    // -----------------------------------------------------------------------
    // Additive v8.2 Multi-Architecture Kernels & All 6 sm_120 MLA/CSA2 Kernels
    // -----------------------------------------------------------------------

    /// Generalized MoE Router v2 supporting `gating_func` (`1=softmax, 2=sigmoid, 4=sqrt_softplus`),
    /// `router_bias` (`exp_probs_b`), group-limited top-2 routing (`n_groups`, `topk_groups`),
    /// `norm_topk_prob`, and `routed_scaling_factor`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_router_mailbox_v2(
        &self,
        stream: CudaStreamHandle,
        router_logits: CudaDevicePtr,
        router_bias: CudaDevicePtr,
        cache_dir: CudaDevicePtr,
        act_in_gpu: CudaDevicePtr,
        act_in_pinned: CudaDevicePtr,
        hit_expert_ids: CudaDevicePtr,
        hit_slot_ids: CudaDevicePtr,
        hit_token_masks: CudaDevicePtr,
        hit_router_weights: CudaDevicePtr,
        hit_count_out: CudaDevicePtr,
        mailbox: CudaDevicePtr,
        layer_idx: u32,
        batch_tokens: u32,
        hidden_dim: u32,
        n_experts: u32,
        top_k: u32,
        gating_func: u32,
        n_groups: u32,
        topk_groups: u32,
        norm_topk_prob: u32,
        routed_scaling_factor: f32,
        next_req_seq: u64,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().moe_router_mailbox_v2,
            "oflo_moe_router_mailbox_v2_f32",
        )?;
        let mut router_logits = router_logits.as_raw();
        let mut router_bias = router_bias.as_raw();
        let mut cache_dir = cache_dir.as_raw();
        let mut act_in_gpu = act_in_gpu.as_raw();
        let mut act_in_pinned = act_in_pinned.as_raw();
        let mut hit_expert_ids = hit_expert_ids.as_raw();
        let mut hit_slot_ids = hit_slot_ids.as_raw();
        let mut hit_token_masks = hit_token_masks.as_raw();
        let mut hit_router_weights = hit_router_weights.as_raw();
        let mut hit_count_out = hit_count_out.as_raw();
        let mut mailbox = mailbox.as_raw();
        let mut layer_idx = layer_idx;
        let mut batch_tokens = batch_tokens;
        let mut hidden_dim = hidden_dim;
        let mut n_experts = n_experts;
        let mut top_k = top_k;
        let mut gating_func = gating_func;
        let mut n_groups = n_groups;
        let mut topk_groups = topk_groups;
        let mut norm_topk_prob = norm_topk_prob;
        let mut routed_scaling_factor = routed_scaling_factor;
        let mut next_req_seq = next_req_seq;
        let mut params = [
            ptr_arg(&mut router_logits),
            ptr_arg(&mut router_bias),
            ptr_arg(&mut cache_dir),
            ptr_arg(&mut act_in_gpu),
            ptr_arg(&mut act_in_pinned),
            ptr_arg(&mut hit_expert_ids),
            ptr_arg(&mut hit_slot_ids),
            ptr_arg(&mut hit_token_masks),
            ptr_arg(&mut hit_router_weights),
            ptr_arg(&mut hit_count_out),
            ptr_arg(&mut mailbox),
            ptr_arg(&mut layer_idx),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hidden_dim),
            ptr_arg(&mut n_experts),
            ptr_arg(&mut top_k),
            ptr_arg(&mut gating_func),
            ptr_arg(&mut n_groups),
            ptr_arg(&mut topk_groups),
            ptr_arg(&mut norm_topk_prob),
            ptr_arg(&mut routed_scaling_factor),
            ptr_arg(&mut next_req_seq),
        ];
        f.launch(&self.ctx, (1, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    /// DeepSeek-V4 / V4.1 clamped SwiGLU:
    /// `out[i] = min(g, lim) * sigmoid(min(g, lim)) * clamp(u, -lim, lim)`.
    pub unsafe fn swiglu_clamp_f32(
        &self,
        stream: CudaStreamHandle,
        gate: CudaDevicePtr,
        up: CudaDevicePtr,
        out: CudaDevicePtr,
        total_elems: u32,
        clamp_limit: f32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().swiglu_clamp_f32, "oflo_swiglu_clamp_f32")?;
        let mut gate = gate.as_raw();
        let mut up = up.as_raw();
        let mut out = out.as_raw();
        let mut total_elems = total_elems;
        let mut clamp_limit = clamp_limit;
        let mut params = [
            ptr_arg(&mut gate),
            ptr_arg(&mut up),
            ptr_arg(&mut out),
            ptr_arg(&mut total_elems),
            ptr_arg(&mut clamp_limit),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(total_elems, 256).max(1), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Generalized QK-Norm (0=None, 1=WeightedRms, 2=ParameterFreeL2) + optional QKV biases +
    /// orthogonal RoPE V2 (Normal/NeoX, `rope_offset`, YaRN `corr_dims`, Llama-3 NTK, NoPE temp scale) +
    /// optional paged KV scatter write.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk_norm_bias_rope_kv_write_v2(
        &self,
        stream: CudaStreamHandle,
        q: CudaDevicePtr,
        k: CudaDevicePtr,
        v: CudaDevicePtr,
        q_bias: CudaDevicePtr,
        k_bias: CudaDevicePtr,
        v_bias: CudaDevicePtr,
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
        page_tokens: u32,
        qk_norm_mode: u32,
        rms_eps: f32,
        norm_weight_offset: f32,
        mut rope: OfloRopeV2Params,
        kv_dtype: u8,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().qk_norm_bias_rope_kv_write_v2,
            "oflo_qk_norm_bias_rope_kv_write_v2",
        )?;
        let mut q = q.as_raw();
        let mut k = k.as_raw();
        let mut v = v.as_raw();
        let mut q_bias = q_bias.as_raw();
        let mut k_bias = k_bias.as_raw();
        let mut v_bias = v_bias.as_raw();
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
        let mut page_tokens = page_tokens;
        let mut qk_norm_mode = qk_norm_mode;
        let mut rms_eps = rms_eps;
        let mut norm_weight_offset = norm_weight_offset;
        let mut kv_dtype = kv_dtype;
        let mut params = [
            ptr_arg(&mut q),
            ptr_arg(&mut k),
            ptr_arg(&mut v),
            ptr_arg(&mut q_bias),
            ptr_arg(&mut k_bias),
            ptr_arg(&mut v_bias),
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
            ptr_arg(&mut page_tokens),
            ptr_arg(&mut qk_norm_mode),
            ptr_arg(&mut rms_eps),
            ptr_arg(&mut norm_weight_offset),
            ptr_arg(&mut rope),
            ptr_arg(&mut kv_dtype),
        ];
        let block = head_dim.next_power_of_two().clamp(32, 256);
        f.launch(
            &self.ctx,
            (batch_tokens, n_head + n_kv, 1),
            (block, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Standalone in-place forward/inverse orthogonal RoPE V2 (supports arbitrary `head_dim` &
    /// `rope_offset`, e.g., DeepSeek-V4.1 `q`, `kv`, `iq`/`ik`, and `attn_derope`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope_apply_v2_f32(
        &self,
        stream: CudaStreamHandle,
        data: CudaDevicePtr,
        positions: CudaDevicePtr,
        batch_tokens: u32,
        n_head: u32,
        head_dim: u32,
        mut rope: OfloRopeV2Params,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().rope_apply_v2_f32, "oflo_rope_apply_v2_f32")?;
        let mut data = data.as_raw();
        let mut positions = positions.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut n_head = n_head;
        let mut head_dim = head_dim;
        let mut params = [
            ptr_arg(&mut data),
            ptr_arg(&mut positions),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut n_head),
            ptr_arg(&mut head_dim),
            ptr_arg(&mut rope),
        ];
        let work = if rope.pairing == 0 {
            head_dim
        } else {
            (rope.rope_dim >> 1).max(1)
        };
        let block = work.next_power_of_two().clamp(32, 256);
        f.launch(
            &self.ctx,
            (batch_tokens, n_head, 1),
            (block, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Post-norm RMSNorm with explicit `eps` + residual add (Muse-Glimmer `1e-8`, GLM-4, Gemma).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm_residual_f32(
        &self,
        stream: CudaStreamHandle,
        x: CudaDevicePtr,
        residual_in: CudaDevicePtr,
        weight: CudaDevicePtr,
        out: CudaDevicePtr,
        batch_tokens: u32,
        hidden_dim: u32,
        eps: f32,
        weight_offset: f32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().rmsnorm_residual_f32,
            "oflo_rmsnorm_residual_f32",
        )?;
        let mut x = x.as_raw();
        let mut residual_in = residual_in.as_raw();
        let mut weight = weight.as_raw();
        let mut out = out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut hidden_dim = hidden_dim;
        let mut eps = eps;
        let mut weight_offset = weight_offset;
        let mut params = [
            ptr_arg(&mut x),
            ptr_arg(&mut residual_in),
            ptr_arg(&mut weight),
            ptr_arg(&mut out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hidden_dim),
            ptr_arg(&mut eps),
            ptr_arg(&mut weight_offset),
        ];
        let block = hidden_dim.next_power_of_two().clamp(32, 1024);
        f.launch(&self.ctx, (batch_tokens, 1, 1), (block, 1, 1), 0, stream, &mut params)
    }

    /// Logit scale + tanh softcap: `out = softcap * tanh((in * logit_scale) / softcap)`.
    pub unsafe fn logit_scale_softcap_f32(
        &self,
        stream: CudaStreamHandle,
        logits_in: CudaDevicePtr,
        logits_out: CudaDevicePtr,
        total_elems: u32,
        logit_scale: f32,
        softcap: f32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().logit_scale_softcap_f32,
            "oflo_logit_scale_softcap_f32",
        )?;
        let mut logits_in = logits_in.as_raw();
        let mut logits_out = logits_out.as_raw();
        let mut total_elems = total_elems;
        let mut logit_scale = logit_scale;
        let mut softcap = softcap;
        let mut params = [
            ptr_arg(&mut logits_in),
            ptr_arg(&mut logits_out),
            ptr_arg(&mut total_elems),
            ptr_arg(&mut logit_scale),
            ptr_arg(&mut softcap),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(total_elems, 256).max(1), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Gated-attention output sigmoid multiply (Muse-Glimmer / Qwen4):
    /// `out[t, h, d] = attn_out[t, h, d] * sigmoid(gate_src[t, h, gate_offset + d])`.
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
        let f = require(
            self.lib.table().attn_gate_sigmoid_f32,
            "oflo_attn_gate_sigmoid_f32",
        )?;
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

    /// DeepSeek-V4 / V4.1 4-stream mHC mix + Sinkhorn-20 (`deepseek4.cpp:365-455`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dsv41_hc_mix_f32(
        &self,
        stream: CudaStreamHandle,
        mixes: CudaDevicePtr,
        hc_scale: CudaDevicePtr,
        hc_base: CudaDevicePtr,
        pre_out: CudaDevicePtr,
        post_out: CudaDevicePtr,
        comb_out: CudaDevicePtr,
        batch_tokens: u32,
        hc_eps: f32,
        sinkhorn_iters: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().dsv41_hc_mix_f32, "oflo_dsv41_hc_mix_f32")?;
        let mut mixes = mixes.as_raw();
        let mut hc_scale = hc_scale.as_raw();
        let mut hc_base = hc_base.as_raw();
        let mut pre_out = pre_out.as_raw();
        let mut post_out = post_out.as_raw();
        let mut comb_out = comb_out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut hc_eps = hc_eps;
        let mut sinkhorn_iters = sinkhorn_iters;
        let mut params = [
            ptr_arg(&mut mixes),
            ptr_arg(&mut hc_scale),
            ptr_arg(&mut hc_base),
            ptr_arg(&mut pre_out),
            ptr_arg(&mut post_out),
            ptr_arg(&mut comb_out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hc_eps),
            ptr_arg(&mut sinkhorn_iters),
        ];
        f.launch(&self.ctx, (batch_tokens, 1, 1), (32, 1, 1), 0, stream, &mut params)
    }

    /// DeepSeek-V4 / V4.1 4-stream mHC pre-collapse (`out[t, d] = sum_s pre[t, s] * streams[t, s, d]`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dsv41_hc_pre_f32(
        &self,
        stream: CudaStreamHandle,
        streams_in: CudaDevicePtr,
        pre_weights: CudaDevicePtr,
        out: CudaDevicePtr,
        batch_tokens: u32,
        d_model: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().dsv41_hc_pre_f32, "oflo_dsv41_hc_pre_f32")?;
        let mut streams_in = streams_in.as_raw();
        let mut pre_weights = pre_weights.as_raw();
        let mut out = out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut d_model = d_model;
        let mut params = [
            ptr_arg(&mut streams_in),
            ptr_arg(&mut pre_weights),
            ptr_arg(&mut out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut d_model),
        ];
        let vec_d = div_ceil(d_model, 4);
        f.launch(
            &self.ctx,
            (div_ceil(vec_d, 256).max(1), batch_tokens, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// DeepSeek-V4 / V4.1 4-stream mHC post-update (`deepseek4.cpp:469-485`, in-place safe).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dsv41_hc_post_f32(
        &self,
        stream: CudaStreamHandle,
        x: CudaDevicePtr,
        residual: CudaDevicePtr,
        post_weights: CudaDevicePtr,
        comb: CudaDevicePtr,
        streams_out: CudaDevicePtr,
        batch_tokens: u32,
        d_model: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().dsv41_hc_post_f32, "oflo_dsv41_hc_post_f32")?;
        let mut x = x.as_raw();
        let mut residual = residual.as_raw();
        let mut post_weights = post_weights.as_raw();
        let mut comb = comb.as_raw();
        let mut streams_out = streams_out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut d_model = d_model;
        let mut params = [
            ptr_arg(&mut x),
            ptr_arg(&mut residual),
            ptr_arg(&mut post_weights),
            ptr_arg(&mut comb),
            ptr_arg(&mut streams_out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut d_model),
        ];
        let vec_d = div_ceil(d_model, 4);
        f.launch(
            &self.ctx,
            (div_ceil(vec_d, 256).max(1), batch_tokens, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Quantized 3D MLA query absorption (`q_abs[t, h] = W_UK[h] @ q_nope[t, h]`, 0 B FP32 expansion).
    pub unsafe fn mla_head_absorb_q_f32(
        &self,
        stream: CudaStreamHandle,
        mut desc: OfloMlaHeadProjDesc,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().mla_head_absorb_q_f32,
            "oflo_mla_head_absorb_q_f32",
        )?;
        let grid_x = if desc.weight_transposed == 0 {
            div_ceil(desc.out_dim, 4).max(1)
        } else {
            div_ceil(div_ceil(desc.out_dim, 32), 4).max(1)
        };
        let mut params = [ptr_arg(&mut desc)];
        f.launch(
            &self.ctx,
            (grid_x, desc.n_head, desc.batch_tokens),
            (128, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Quantized 3D MLA value expansion (`out_v[t, h] = W_UV[h] @ ctx_latent[t, h]`, 0 B FP32 expansion).
    pub unsafe fn mla_head_expand_v_f32(
        &self,
        stream: CudaStreamHandle,
        mut desc: OfloMlaHeadProjDesc,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().mla_head_expand_v_f32,
            "oflo_mla_head_expand_v_f32",
        )?;
        let grid_x = if desc.weight_transposed == 0 {
            div_ceil(desc.out_dim, 4).max(1)
        } else {
            div_ceil(div_ceil(desc.out_dim, 32), 4).max(1)
        };
        let mut params = [ptr_arg(&mut desc)];
        f.launch(
            &self.ctx,
            (grid_x, desc.n_head, desc.batch_tokens),
            (128, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Blackwell `sm_120` Tensor Core Split-KV Absorbed MLA Decode (`rank=512, rope_dim=64`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mla_decode_splitkv_sm120(
        &self,
        stream: CudaStreamHandle,
        q_nope_absorbed: CudaDevicePtr,
        q_pe: CudaDevicePtr,
        ckv_or_paged_base: CudaDevicePtr,
        kpe_flat_or_null: CudaDevicePtr,
        flat_scales_or_null: CudaDevicePtr,
        page_table: CudaDevicePtr,
        sparse_indices: CudaDevicePtr,
        partial_or_out: CudaDevicePtr,
        partial_lse: CudaDevicePtr,
        q_len: u32,
        kv_len: u32,
        active_kv_len: u32,
        n_head: u32,
        num_splits: u32,
        page_stride_bytes: u32,
        tok_stride_bytes: u32,
        scale: f32,
        kv_dtype: u32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().mla_decode_splitkv,
            "oflo_mla_decode_splitkv_sm120",
        )?;
        let num_splits = num_splits.max(1);
        let mut q_nope_absorbed = q_nope_absorbed.as_raw();
        let mut q_pe = q_pe.as_raw();
        let mut ckv_or_paged_base = ckv_or_paged_base.as_raw();
        let mut kpe_flat_or_null = kpe_flat_or_null.as_raw();
        let mut flat_scales_or_null = flat_scales_or_null.as_raw();
        let mut page_table = page_table.as_raw();
        let mut sparse_indices = sparse_indices.as_raw();
        let mut partial_or_out = partial_or_out.as_raw();
        let mut partial_lse = partial_lse.as_raw();
        let mut q_len = q_len;
        let mut kv_len = kv_len;
        let mut active_kv_len = active_kv_len;
        let mut n_head = n_head;
        let mut num_splits_arg = num_splits;
        let mut page_stride_bytes = page_stride_bytes;
        let mut tok_stride_bytes = tok_stride_bytes;
        let mut scale = scale;
        let mut kv_dtype = kv_dtype;
        let mut params = [
            ptr_arg(&mut q_nope_absorbed),
            ptr_arg(&mut q_pe),
            ptr_arg(&mut ckv_or_paged_base),
            ptr_arg(&mut kpe_flat_or_null),
            ptr_arg(&mut flat_scales_or_null),
            ptr_arg(&mut page_table),
            ptr_arg(&mut sparse_indices),
            ptr_arg(&mut partial_or_out),
            ptr_arg(&mut partial_lse),
            ptr_arg(&mut q_len),
            ptr_arg(&mut kv_len),
            ptr_arg(&mut active_kv_len),
            ptr_arg(&mut n_head),
            ptr_arg(&mut num_splits_arg),
            ptr_arg(&mut page_stride_bytes),
            ptr_arg(&mut tok_stride_bytes),
            ptr_arg(&mut scale),
            ptr_arg(&mut kv_dtype),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(n_head, 16).max(1), num_splits, q_len),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Blackwell `sm_120` vectorized `float4` Split-KV Log-Sum-Exp reducer for MLA decode.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mla_splitkv_reduce_sm120(
        &self,
        stream: CudaStreamHandle,
        partial_out: CudaDevicePtr,
        partial_lse: CudaDevicePtr,
        out_latent: CudaDevicePtr,
        q_len: u32,
        n_head: u32,
        num_splits: u32,
        kv_lora_rank: u32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().mla_splitkv_reduce,
            "oflo_mla_splitkv_reduce_sm120",
        )?;
        let mut partial_out = partial_out.as_raw();
        let mut partial_lse = partial_lse.as_raw();
        let mut out_latent = out_latent.as_raw();
        let mut q_len = q_len;
        let mut n_head = n_head;
        let mut num_splits = num_splits;
        let mut kv_lora_rank = kv_lora_rank;
        let mut params = [
            ptr_arg(&mut partial_out),
            ptr_arg(&mut partial_lse),
            ptr_arg(&mut out_latent),
            ptr_arg(&mut q_len),
            ptr_arg(&mut n_head),
            ptr_arg(&mut num_splits),
            ptr_arg(&mut kv_lora_rank),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(kv_lora_rank, 512).max(1), n_head, q_len),
            (128, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Blackwell `sm_120` Tensor Core Tiled Causal Latent MLA Prefill (`rank=512, rope_dim=64`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mla_prefill_sm120(
        &self,
        stream: CudaStreamHandle,
        q_nope_absorbed: CudaDevicePtr,
        q_pe: CudaDevicePtr,
        ckv_or_paged_base: CudaDevicePtr,
        kpe_flat_or_null: CudaDevicePtr,
        flat_scales_or_null: CudaDevicePtr,
        page_table: CudaDevicePtr,
        out_latent: CudaDevicePtr,
        q_len: u32,
        kv_len: u32,
        start_pos: u32,
        n_head: u32,
        page_stride_bytes: u32,
        tok_stride_bytes: u32,
        scale: f32,
        kv_dtype: u32,
        causal: u32,
    ) -> CudaResult<()> {
        let f = require(self.lib.table().mla_prefill, "oflo_mla_prefill_sm120")?;
        let mut q_nope_absorbed = q_nope_absorbed.as_raw();
        let mut q_pe = q_pe.as_raw();
        let mut ckv_or_paged_base = ckv_or_paged_base.as_raw();
        let mut kpe_flat_or_null = kpe_flat_or_null.as_raw();
        let mut flat_scales_or_null = flat_scales_or_null.as_raw();
        let mut page_table = page_table.as_raw();
        let mut out_latent = out_latent.as_raw();
        let mut q_len = q_len;
        let mut kv_len = kv_len;
        let mut start_pos = start_pos;
        let mut n_head = n_head;
        let mut page_stride_bytes = page_stride_bytes;
        let mut tok_stride_bytes = tok_stride_bytes;
        let mut scale = scale;
        let mut kv_dtype = kv_dtype;
        let mut causal = causal;
        let mut params = [
            ptr_arg(&mut q_nope_absorbed),
            ptr_arg(&mut q_pe),
            ptr_arg(&mut ckv_or_paged_base),
            ptr_arg(&mut kpe_flat_or_null),
            ptr_arg(&mut flat_scales_or_null),
            ptr_arg(&mut page_table),
            ptr_arg(&mut out_latent),
            ptr_arg(&mut q_len),
            ptr_arg(&mut kv_len),
            ptr_arg(&mut start_pos),
            ptr_arg(&mut n_head),
            ptr_arg(&mut page_stride_bytes),
            ptr_arg(&mut tok_stride_bytes),
            ptr_arg(&mut scale),
            ptr_arg(&mut kv_dtype),
            ptr_arg(&mut causal),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(q_len, 16).max(1), n_head, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Blackwell `sm_120` GPU-resident deterministic CSA2 sparse Top-K selector (radix select,
    /// mandatory sinks + local window, strictly ascending output token indices).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn csa2_select_topk_sm120(
        &self,
        stream: CudaStreamHandle,
        scores: CudaDevicePtr,
        indices_out: CudaDevicePtr,
        active_len_out: CudaDevicePtr,
        q_len: u32,
        score_stride: u32,
        causal_base: u32,
        top_k: u32,
        sink_tokens: u32,
        local_window: u32,
    ) -> CudaResult<()> {
        let f = require(
            self.lib.table().csa2_select_topk,
            "oflo_csa2_select_topk_sm120",
        )?;
        let mut scores = scores.as_raw();
        let mut indices_out = indices_out.as_raw();
        let mut active_len_out = active_len_out.as_raw();
        let mut q_len = q_len;
        let mut score_stride = score_stride;
        let mut causal_base = causal_base;
        let mut top_k = top_k;
        let mut sink_tokens = sink_tokens;
        let mut local_window = local_window;
        let mut params = [
            ptr_arg(&mut scores),
            ptr_arg(&mut indices_out),
            ptr_arg(&mut active_len_out),
            ptr_arg(&mut q_len),
            ptr_arg(&mut score_stride),
            ptr_arg(&mut causal_base),
            ptr_arg(&mut top_k),
            ptr_arg(&mut sink_tokens),
            ptr_arg(&mut local_window),
        ];
        f.launch(&self.ctx, (q_len, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    // -----------------------------------------------------------------------
    // Universal LayerNorm (with optional bias/residual), GELU-tanh, GeGLU,
    // DeltaNet fused decode/descriptor dispatch, and safe buffer-checked wrappers
    // -----------------------------------------------------------------------

    /// Standard FP32 LayerNorm with optional residual add, optional weight (`gamma`),
    /// and optional bias (`beta`):
    /// `out[t, d] = ((v[d] - mean(v)) / sqrt(var(v) + eps)) * weight[d] + bias[d]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn layernorm_f32(
        &self,
        stream: CudaStreamHandle,
        x: CudaDevicePtr,
        residual_in: CudaDevicePtr,
        weight: CudaDevicePtr,
        bias: CudaDevicePtr,
        out: CudaDevicePtr,
        residual_out: CudaDevicePtr,
        batch_tokens: u32,
        hidden_dim: u32,
        eps: f32,
    ) -> CudaResult<()> {
        if batch_tokens == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let f = require(self.lib.table().layernorm_f32, "oflo_layernorm_f32")?;
        let mut x = x.as_raw();
        let mut residual_in = residual_in.as_raw();
        let mut weight = weight.as_raw();
        let mut bias = bias.as_raw();
        let mut out = out.as_raw();
        let mut residual_out = residual_out.as_raw();
        let mut batch_tokens = batch_tokens;
        let mut hidden_dim = hidden_dim;
        let mut eps = eps;
        let mut params = [
            ptr_arg(&mut x),
            ptr_arg(&mut residual_in),
            ptr_arg(&mut weight),
            ptr_arg(&mut bias),
            ptr_arg(&mut out),
            ptr_arg(&mut residual_out),
            ptr_arg(&mut batch_tokens),
            ptr_arg(&mut hidden_dim),
            ptr_arg(&mut eps),
        ];
        let block = hidden_dim.next_power_of_two().clamp(32, 1024);
        f.launch(
            &self.ctx,
            (batch_tokens, 1, 1),
            (block, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Safe buffer-checked wrapper around [`Self::layernorm_f32`].
    #[allow(clippy::too_many_arguments)]
    pub fn launch_layernorm_f32(
        &self,
        stream: &CudaStream,
        x: &CudaDeviceBuffer,
        residual_in: Option<&CudaDeviceBuffer>,
        weight: Option<&CudaDeviceBuffer>,
        bias: Option<&CudaDeviceBuffer>,
        out: &mut CudaDeviceBuffer,
        residual_out: Option<&mut CudaDeviceBuffer>,
        batch_tokens: u32,
        hidden_dim: u32,
        eps: f32,
    ) -> CudaResult<()> {
        let act_bytes = (batch_tokens as usize)
            .checked_mul(hidden_dim as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| CudaError::InvalidArgument("layernorm activation size overflow".into()))?;
        let dim_bytes = (hidden_dim as usize)
            .checked_mul(4)
            .ok_or_else(|| CudaError::InvalidArgument("layernorm hidden_dim overflow".into()))?;
        if x.len() < act_bytes || out.len() < act_bytes {
            return Err(CudaError::InvalidArgument(format!(
                "layernorm_f32: need >= {act_bytes} B for x/out, got x={} out={}",
                x.len(),
                out.len()
            )));
        }
        if let Some(r) = residual_in {
            if r.len() < act_bytes {
                return Err(CudaError::InvalidArgument(format!(
                    "layernorm_f32: residual_in {} < {act_bytes}",
                    r.len()
                )));
            }
        }
        if let Some(ro) = residual_out.as_deref() {
            if ro.len() < act_bytes {
                return Err(CudaError::InvalidArgument(format!(
                    "layernorm_f32: residual_out {} < {act_bytes}",
                    ro.len()
                )));
            }
        }
        if let Some(w) = weight {
            if w.len() < dim_bytes {
                return Err(CudaError::InvalidArgument(format!(
                    "layernorm_f32: weight {} < {dim_bytes}",
                    w.len()
                )));
            }
        }
        if let Some(b) = bias {
            if b.len() < dim_bytes {
                return Err(CudaError::InvalidArgument(format!(
                    "layernorm_f32: bias {} < {dim_bytes}",
                    b.len()
                )));
            }
        }
        unsafe {
            self.layernorm_f32(
                stream.raw(),
                x.dev_ptr(),
                residual_in.map_or(CudaDevicePtr::null(), CudaDeviceBuffer::dev_ptr),
                weight.map_or(CudaDevicePtr::null(), CudaDeviceBuffer::dev_ptr),
                bias.map_or(CudaDevicePtr::null(), CudaDeviceBuffer::dev_ptr),
                out.dev_ptr(),
                residual_out.map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                batch_tokens,
                hidden_dim,
                eps,
            )
        }
    }

    /// Tanh-approximated GELU: `out[i] = 0.5 * x[i] * (1 + tanh(sqrt(2/pi) * (x[i] + 0.044715 * x[i]^3)))`.
    pub unsafe fn gelu_tanh_f32(
        &self,
        stream: CudaStreamHandle,
        x: CudaDevicePtr,
        out: CudaDevicePtr,
        total_elems: u32,
    ) -> CudaResult<()> {
        if total_elems == 0 {
            return Ok(());
        }
        let f = require(self.lib.table().gelu_tanh_f32, "oflo_gelu_tanh_f32")?;
        let mut x = x.as_raw();
        let mut out = out.as_raw();
        let mut total_elems = total_elems;
        let mut params = [
            ptr_arg(&mut x),
            ptr_arg(&mut out),
            ptr_arg(&mut total_elems),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(total_elems, 256).max(1), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Safe buffer-checked wrapper around [`Self::gelu_tanh_f32`].
    pub fn launch_gelu_tanh_f32(
        &self,
        stream: &CudaStream,
        x: &CudaDeviceBuffer,
        out: &mut CudaDeviceBuffer,
        total_elems: u32,
    ) -> CudaResult<()> {
        let bytes = (total_elems as usize)
            .checked_mul(4)
            .ok_or_else(|| CudaError::InvalidArgument("gelu_tanh_f32 size overflow".into()))?;
        if x.len() < bytes || out.len() < bytes {
            return Err(CudaError::InvalidArgument(format!(
                "gelu_tanh_f32: need >= {bytes} B, got x={} out={}",
                x.len(),
                out.len()
            )));
        }
        unsafe { self.gelu_tanh_f32(stream.raw(), x.dev_ptr(), out.dev_ptr(), total_elems) }
    }

    /// Fused GeGLU activation: `out[i] = gelu_tanh(gate[i]) * up[i]`.
    pub unsafe fn geglu_f32(
        &self,
        stream: CudaStreamHandle,
        gate: CudaDevicePtr,
        up: CudaDevicePtr,
        out: CudaDevicePtr,
        total_elems: u32,
    ) -> CudaResult<()> {
        if total_elems == 0 {
            return Ok(());
        }
        let f = require(self.lib.table().geglu_f32, "oflo_geglu_f32")?;
        let mut gate = gate.as_raw();
        let mut up = up.as_raw();
        let mut out = out.as_raw();
        let mut total_elems = total_elems;
        let mut params = [
            ptr_arg(&mut gate),
            ptr_arg(&mut up),
            ptr_arg(&mut out),
            ptr_arg(&mut total_elems),
        ];
        f.launch(
            &self.ctx,
            (div_ceil(total_elems, 256).max(1), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Safe buffer-checked wrapper around [`Self::geglu_f32`].
    pub fn launch_geglu_f32(
        &self,
        stream: &CudaStream,
        gate: &CudaDeviceBuffer,
        up: &CudaDeviceBuffer,
        out: &mut CudaDeviceBuffer,
        total_elems: u32,
    ) -> CudaResult<()> {
        let bytes = (total_elems as usize)
            .checked_mul(4)
            .ok_or_else(|| CudaError::InvalidArgument("geglu_f32 size overflow".into()))?;
        if gate.len() < bytes || up.len() < bytes || out.len() < bytes {
            return Err(CudaError::InvalidArgument(format!(
                "geglu_f32: need >= {bytes} B, got gate={} up={} out={}",
                gate.len(),
                up.len(),
                out.len()
            )));
        }
        unsafe {
            self.geglu_f32(
                stream.raw(),
                gate.dev_ptr(),
                up.dev_ptr(),
                out.dev_ptr(),
                total_elems,
            )
        }
    }

    /// Single-launch GPU-resident `T == 1` Gated DeltaNet decode step (conv1d + SiLU + L2-norm +
    /// beta/alpha/dt_bias/ssm_a + recurrent state update + optional RMSNorm(ssm_norm)*sigmoid(gate)).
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
        let f = require(
            self.lib.table().deltanet_fused_decode_step,
            "oflo_deltanet_fused_decode_step_f32",
        )?;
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
            (n_qk_groups.max(1), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    /// Unified descriptor-based DeltaNet SSM forward dispatcher (`OfloDeltaNetDesc`):
    /// routes `seq_len > 1 && state_size <= 128` to chunked-parallel WY prefill (`C=64`)
    /// when available and device supports >= 91,392 B opt-in SMEM, otherwise executes
    /// register-resident recurrent decode.
    pub unsafe fn deltanet_forward(
        &self,
        stream: CudaStreamHandle,
        desc: OfloDeltaNetDesc,
    ) -> CudaResult<()> {
        if desc.seq_len == 0 || desc.group_count == 0 || desc.state_size == 0 || desc.value_dim == 0
        {
            return Ok(());
        }
        let can_wy = desc.seq_len > 1
            && desc.state_size <= 128
            && self.lib.table().deltanet_wy_prefill.is_some()
            && self.ctx.props().max_shared_mem_optin >= 91_392;
        if can_wy {
            self.deltanet_wy_prefill(
                stream,
                CudaDevicePtr(desc.q_ptr),
                CudaDevicePtr(desc.k_ptr),
                CudaDevicePtr(desc.v_ptr),
                CudaDevicePtr(desc.beta_ptr),
                CudaDevicePtr(desc.decay_ptr),
                CudaDevicePtr(desc.state_ptr),
                CudaDevicePtr(desc.out_ptr),
                desc.seq_len,
                desc.group_count,
                desc.state_size,
                desc.value_dim,
                desc.apply_l2_norm,
                desc.eps,
            )
        } else {
            self.deltanet_recurrent_decode(
                stream,
                CudaDevicePtr(desc.q_ptr),
                CudaDevicePtr(desc.k_ptr),
                CudaDevicePtr(desc.v_ptr),
                CudaDevicePtr(desc.beta_ptr),
                CudaDevicePtr(desc.decay_ptr),
                CudaDevicePtr(desc.state_ptr),
                CudaDevicePtr(desc.out_ptr),
                desc.seq_len,
                desc.group_count,
                desc.state_size,
                desc.value_dim,
                desc.apply_l2_norm,
                desc.eps,
            )
        }
    }

    /// Safe buffer-checked wrapper for parameterized 3D MLA query absorption
    /// (`q_abs[t, h] = W_UK[h] @ q_nope[t, h]`), supporting arbitrary `(n_head, qk_nope_dim, kv_lora_rank)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_head_absorb_q_f32(
        &self,
        stream: &CudaStream,
        weight: &CudaDeviceBuffer,
        head_weight_stride_bytes: u64,
        q_nope: &CudaDeviceBuffer,
        q_absorbed_out: &mut CudaDeviceBuffer,
        batch_tokens: u32,
        n_head: u32,
        qk_nope_dim: u32,
        kv_lora_rank: u32,
        quant_format: OfloQuantFormat,
        weight_layout: OfloWeightLayout,
        weight_transposed: bool,
        scale: f32,
    ) -> CudaResult<()> {
        let in_bytes = (batch_tokens as usize)
            .checked_mul(n_head as usize)
            .and_then(|n| n.checked_mul(qk_nope_dim as usize))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| CudaError::InvalidArgument("mla_head_absorb_q input size overflow".into()))?;
        let out_bytes = (batch_tokens as usize)
            .checked_mul(n_head as usize)
            .and_then(|n| n.checked_mul(kv_lora_rank as usize))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| CudaError::InvalidArgument("mla_head_absorb_q output size overflow".into()))?;
        if q_nope.len() < in_bytes || q_absorbed_out.len() < out_bytes {
            return Err(CudaError::InvalidArgument(format!(
                "mla_head_absorb_q: need in>={in_bytes} out>={out_bytes}, got in={} out={}",
                q_nope.len(),
                q_absorbed_out.len()
            )));
        }
        let desc = OfloMlaHeadProjDesc {
            weight_ptr: weight.dev_ptr().as_raw(),
            head_weight_stride_bytes,
            in_ptr: q_nope.dev_ptr().as_raw(),
            out_ptr: q_absorbed_out.dev_ptr().as_raw(),
            batch_tokens,
            n_head,
            in_dim: qk_nope_dim,
            out_dim: kv_lora_rank,
            quant_format: quant_format as u16,
            weight_layout: weight_layout as u8,
            weight_transposed: u8::from(weight_transposed),
            scale,
            _pad: 0,
        };
        unsafe { self.mla_head_absorb_q_f32(stream.raw(), desc) }
    }

    /// Safe buffer-checked wrapper for parameterized 3D MLA value expansion
    /// (`out_v[t, h] = W_UV[h] @ ctx_latent[t, h]`), supporting arbitrary `(n_head, kv_lora_rank, v_head_dim)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_head_expand_v_f32(
        &self,
        stream: &CudaStream,
        weight: &CudaDeviceBuffer,
        head_weight_stride_bytes: u64,
        ctx_latent: &CudaDeviceBuffer,
        out_v: &mut CudaDeviceBuffer,
        batch_tokens: u32,
        n_head: u32,
        kv_lora_rank: u32,
        v_head_dim: u32,
        quant_format: OfloQuantFormat,
        weight_layout: OfloWeightLayout,
        weight_transposed: bool,
        scale: f32,
    ) -> CudaResult<()> {
        let in_bytes = (batch_tokens as usize)
            .checked_mul(n_head as usize)
            .and_then(|n| n.checked_mul(kv_lora_rank as usize))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| CudaError::InvalidArgument("mla_head_expand_v input size overflow".into()))?;
        let out_bytes = (batch_tokens as usize)
            .checked_mul(n_head as usize)
            .and_then(|n| n.checked_mul(v_head_dim as usize))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| CudaError::InvalidArgument("mla_head_expand_v output size overflow".into()))?;
        if ctx_latent.len() < in_bytes || out_v.len() < out_bytes {
            return Err(CudaError::InvalidArgument(format!(
                "mla_head_expand_v: need in>={in_bytes} out>={out_bytes}, got in={} out={}",
                ctx_latent.len(),
                out_v.len()
            )));
        }
        let desc = OfloMlaHeadProjDesc {
            weight_ptr: weight.dev_ptr().as_raw(),
            head_weight_stride_bytes,
            in_ptr: ctx_latent.dev_ptr().as_raw(),
            out_ptr: out_v.dev_ptr().as_raw(),
            batch_tokens,
            n_head,
            in_dim: kv_lora_rank,
            out_dim: v_head_dim,
            quant_format: quant_format as u16,
            weight_layout: weight_layout as u8,
            weight_transposed: u8::from(weight_transposed),
            scale,
            _pad: 0,
        };
        unsafe { self.mla_head_expand_v_f32(stream.raw(), desc) }
    }
}
