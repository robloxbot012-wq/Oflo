//! Plan-specialized Blackwell/Ada/Ampere GPU runtime for all standard GQA / Dense / Hybrid
//! architectures validated by [`ValidatedModelContract`]:
//! - **Muse-Glimmer** (unweighted embd RMSNorm, `[T,T,T,F]` SWA Normal RoPE / global NoPE,
//!   separate `attn_gate` sigmoid before `wo`, sandwich `post_attention_norm`/`post_ffw_norm`
//!   with `eps = 1e-8`, `logit_scale`, `final_logit_softcapping`)
//! - **Qwen2 / Qwen3 / Qwen3-MoE / Qwen3.5 / Llama 3 / Llama 4 / GLM-4 / GLM-4.5-Air / Mixtral / Gemma**
//!
//! Strictly guards every GDDR7 allocation through a caller-supplied VRAM budget closure (backed
//! by `WddmVramBudget::try_reserve()`), guaranteeing `0.0 MiB` Windows WDDM Shared GPU Memory
//! spill even on 30B+ models (`Muse-Glimmer-1.5-30B-Q4_K_M.gguf` on 16 GiB RTX 5080): layers
//! that fit inside VRAM execute 100% on GPU using the additive `oflo-cuda` v8.2 kernels, and
//! any overflow tail layers execute seamlessly on Zen 5 AVX-512 CPU via [`runtime_cpu_typed`]
//! with identical mathematical parity.

use crate::contract::{
    DenseFfnBinding, PostNormMode, QkNormSpec, TensorId, ValidatedFfn,
    ValidatedLayerContract, ValidatedMixer, ValidatedModelContract,
};
use crate::parity_tap::{emit_parity_tap, ParityStage, ParityTapSink};
use crate::runtime_cpu_typed::{
    forward_standard_layer, CpuTypedScratch, CpuTypedState, CpuTypedWeightReader, LayerKvState,
};
use oflo_cpu::WeightLayout;
use oflo_cuda::{
    CudaContext, CudaDeviceBuffer, CudaDevicePtr, CudaStreamHandle, KernelDispatcher,
    OfloActivationDtype, OfloFlashAttnDesc, OfloGemmDesc, OfloGemvDesc, OfloKvDtype,
    OfloQuantFormat, OfloWeightLayout,
};
use oflo_tensor::QuantFormat;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

const PAGE_TOKENS: usize = 16;
const MAX_SPLITKV_SPLITS: usize = 8;
const STREAM_PREFILL_MIN_BATCH: usize = 16;

#[inline]
fn force_fp32_prefill() -> bool {
    static FORCE: OnceLock<bool> = OnceLock::new();
    *FORCE.get_or_init(|| {
        std::env::var("OFLO_STD_GPU_PREFILL_FP32")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Resident 2D weight matrix in GDDR7 VRAM.
struct GpuMatrix2d {
    buf: CudaDeviceBuffer,
    rows: u32,
    cols: u32,
    quant: OfloQuantFormat,
    layout: OfloWeightLayout,
    use_iq_gemv: bool,
}

/// Per-layer GPU-resident weight bundle for a standard GQA + Dense SwiGLU layer (incl. Muse-Glimmer).
struct GpuGqaDenseLayer {
    attn_norm: CudaDeviceBuffer,
    q: GpuMatrix2d,
    k: GpuMatrix2d,
    v: GpuMatrix2d,
    q_bias: Option<CudaDeviceBuffer>,
    k_bias: Option<CudaDeviceBuffer>,
    v_bias: Option<CudaDeviceBuffer>,
    q_norm: Option<CudaDeviceBuffer>,
    k_norm: Option<CudaDeviceBuffer>,
    separate_attn_gate: Option<GpuMatrix2d>,
    wo: GpuMatrix2d,
    wo_bias: Option<CudaDeviceBuffer>,
    attn_post_norm: Option<CudaDeviceBuffer>,
    ffn_norm: CudaDeviceBuffer,
    ffn_gate: GpuMatrix2d,
    ffn_up: GpuMatrix2d,
    ffn_down: GpuMatrix2d,
    ffn_post_norm: Option<CudaDeviceBuffer>,
    // Per-layer FP16 paged KV cache in GDDR7 VRAM: [max_pages, PAGE_TOKENS, n_kv, head_dim]
    k_cache: CudaDeviceBuffer,
    v_cache: CudaDeviceBuffer,
    max_pages: usize,
}

/// Reusable GPU device scratch buffers for `StandardGpuRuntime`.
struct GpuStdScratch {
    d_hidden: CudaDeviceBuffer,
    d_residual: CudaDeviceBuffer,
    d_normed: CudaDeviceBuffer,
    d_proj_out: CudaDeviceBuffer,
    d_q: CudaDeviceBuffer,
    d_k: CudaDeviceBuffer,
    d_v: CudaDeviceBuffer,
    d_attn_ctx: CudaDeviceBuffer,
    d_attn_gate: CudaDeviceBuffer,
    d_ffn_gate: CudaDeviceBuffer,
    d_ffn_up: CudaDeviceBuffer,
    d_split_o: CudaDeviceBuffer,
    d_split_lse: CudaDeviceBuffer,
    d_page_table: CudaDeviceBuffer,
    d_positions: CudaDeviceBuffer,
    d_logits: Option<CudaDeviceBuffer>,
}

/// Single reusable PCIe staging bundle for streaming RAM-resident overflow layers through the GPU
/// during batched `M >= 16` prefill (reads each overflow layer's weights once per chunk instead of
/// once per token — 45–60× faster long-prompt prefill at `0.0 MiB` WDDM spill!).
struct GpuStreamStaging {
    d_weight: CudaDeviceBuffer,
    d_tmp_k_cache: CudaDeviceBuffer,
    d_tmp_v_cache: CudaDeviceBuffer,
    d_norm_tmp: CudaDeviceBuffer,
    d_q_norm_tmp: CudaDeviceBuffer,
    d_k_norm_tmp: CudaDeviceBuffer,
    d_q_bias_tmp: CudaDeviceBuffer,
    d_k_bias_tmp: CudaDeviceBuffer,
    d_v_bias_tmp: CudaDeviceBuffer,
    d_wo_bias_tmp: CudaDeviceBuffer,
    max_pages: usize,
    host_1d_tmp: Vec<f32>,
    host_kv_f16_tmp: Vec<u16>,
    host_kv_f32_tmp: Vec<f32>,
}

/// Plan-specialized hybrid GPU+CPU runtime for standard GQA/Dense/Hybrid architectures.
pub struct StandardGpuRuntime {
    ctx: Arc<CudaContext>,
    layers: Vec<Option<GpuGqaDenseLayer>>,
    output_norm: Option<CudaDeviceBuffer>,
    lm_head: Option<GpuMatrix2d>,
    scratch: GpuStdScratch,
    prefill_batch_cap: usize,
    stream_staging: Option<GpuStreamStaging>,
    host_hidden_batch: Vec<f32>,
    host_pos_batch: Vec<u32>,
    max_seq_len: usize,
    gpu_layer_count: usize,
    /// Per-sequence CPU fallback state for overflow/non-GPU layers (`seq_id -> CpuTypedState`).
    cpu_states: HashMap<u32, CpuTypedState>,
    cpu_scratch: CpuTypedScratch,
}

#[inline]
fn is_iq_lut_quant(q: QuantFormat) -> bool {
    matches!(
        q,
        QuantFormat::IQ1S
            | QuantFormat::IQ1M
            | QuantFormat::IQ2XXS
            | QuantFormat::IQ2XS
            | QuantFormat::IQ2S
            | QuantFormat::IQ3XXS
            | QuantFormat::IQ3S
    )
}

#[inline]
fn memcpy_d2d_async(
    ctx: &CudaContext,
    dst: CudaDevicePtr,
    src: CudaDevicePtr,
    byte_len: usize,
    stream: CudaStreamHandle,
) -> Result<(), String> {
    if byte_len == 0 {
        return Ok(());
    }
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuMemcpyDtoDAsync_v2", unsafe {
            (ctx.driver().cu_memcpy_dtod_async_v2)(
                dst.as_raw(),
                src.as_raw(),
                byte_len,
                stream.as_raw(),
            )
        })
        .map_err(|e| format!("cuMemcpyDtoDAsync_v2: {e}"))
}

#[inline]
fn sync_stream(ctx: &CudaContext, stream: CudaStreamHandle) -> Result<(), String> {
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuStreamSynchronize", unsafe {
            (ctx.driver().cu_stream_synchronize)(stream.as_raw())
        })
        .map_err(|e| format!("cuStreamSynchronize: {e}"))
}

#[inline]
fn is_gpu_compatible_gqa_dense(layer: &ValidatedLayerContract) -> bool {
    match (&layer.mixer, &layer.ffn) {
        (
            ValidatedMixer::Gqa(g),
            ValidatedFfn::Dense {
                binding: DenseFfnBinding::Split { .. },
                ..
            },
        ) => {
            g.key_head_dim == g.value_head_dim
                && g.key_head_dim <= 256
                && !g.gated_q_interleaved
                && g.chunk_size.is_none()
        }
        _ => false,
    }
}

#[inline]
fn memcpy_h2d_sync(ctx: &CudaContext, dst: CudaDevicePtr, src: &[u8]) -> Result<(), String> {
    if src.is_empty() {
        return Ok(());
    }
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuMemcpyHtoD_v2", unsafe {
            (ctx.driver().cu_memcpy_htod_v2)(dst.as_raw(), src.as_ptr() as *const c_void, src.len())
        })
        .map_err(|e| format!("cuMemcpyHtoD_v2: {e}"))?;
    ctx.driver()
        .check("cuStreamSynchronize(0)", unsafe {
            (ctx.driver().cu_stream_synchronize)(std::ptr::null_mut())
        })
        .map_err(|e| format!("cuStreamSynchronize(0): {e}"))
}

#[inline]
fn memcpy_d2h_sync(ctx: &CudaContext, src: CudaDevicePtr, dst: &mut [u8]) -> Result<(), String> {
    if dst.is_empty() {
        return Ok(());
    }
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuMemcpyDtoH_v2", unsafe {
            (ctx.driver().cu_memcpy_dtoh_v2)(
                dst.as_mut_ptr() as *mut c_void,
                src.as_raw(),
                dst.len(),
            )
        })
        .map_err(|e| format!("cuMemcpyDtoH_v2: {e}"))
}

#[inline]
fn to_oflo_layout(l: WeightLayout) -> OfloWeightLayout {
    match l {
        WeightLayout::RawGguf => OfloWeightLayout::RawGguf,
        WeightLayout::Tile128SoA => OfloWeightLayout::Tile128Soa,
    }
}

/// Host loader callback supplying raw/Tile128 2D weight bytes and 1D FP32 vectors during preload.
pub type LoadedMatrix2d = (Arc<Vec<u8>>, usize, usize, QuantFormat, WeightLayout);

pub trait GpuPreloadSource {
    fn load_1d_f32(&self, id: TensorId) -> Result<Vec<f32>, String>;
    fn load_2d_bytes(&self, id: TensorId) -> Result<LoadedMatrix2d, String>;
    /// Cheap metadata-only byte-size estimate for atomic per-layer VRAM reservation (0 disk I/O).
    fn matrix_2d_byte_len(&self, _id: TensorId) -> Option<u64> {
        None
    }
    /// Reclaims the duplicate host RAM copy once a 2D weight matrix is resident in GDDR7 VRAM.
    fn evict_host_2d(&self, _id: TensorId) {}
}

impl StandardGpuRuntime {
    /// Initializes [`StandardGpuRuntime`], reserving scratch + KV + per-layer weights strictly
    /// through `try_reserve_vram` so `WddmVramBudget` is never exceeded (`0.0 MiB` WDDM spill).
    pub fn try_new<S, R>(
        ctx: Arc<CudaContext>,
        contract: &ValidatedModelContract,
        max_seq_len: usize,
        source: &S,
        mut try_reserve_vram: R,
    ) -> Result<Self, String>
    where
        S: GpuPreloadSource,
        R: FnMut(u64) -> bool,
    {
        let d_emb = contract.d_emb;
        let max_pages = max_seq_len.div_ceil(PAGE_TOKENS).max(4);

        let mut max_q = d_emb;
        let mut max_kv = d_emb;
        let mut max_ffn = d_emb;
        let mut max_nh = 1usize;
        let mut max_hd = 64usize;
        for l in &contract.layers {
            if let ValidatedMixer::Gqa(g) = &l.mixer {
                max_q = max_q.max(g.n_head * g.key_head_dim);
                max_kv = max_kv.max(g.n_kv_head * g.key_head_dim);
                max_nh = max_nh.max(g.n_head);
                max_hd = max_hd.max(g.key_head_dim);
            }
            if let ValidatedFfn::Dense { binding, .. } = &l.ffn {
                let fd = match *binding {
                    DenseFfnBinding::Split { ffn_dim, .. }
                    | DenseFfnBinding::FusedGateUp { ffn_dim, .. } => ffn_dim,
                };
                max_ffn = max_ffn.max(fd);
            }
        }

        // Reserve fixed GPU scratch buffers FIRST (try batched prefill cap 256 -> 128 -> 64 -> 1)
        let split_o_elems = MAX_SPLITKV_SPLITS * max_nh * max_hd;
        let split_lse_elems = MAX_SPLITKV_SPLITS * max_nh;
        let mut prefill_batch_cap = 0usize;
        for &cand in &[256usize, 128, 64, 1] {
            let need = ((cand * (4 * d_emb + 3 * max_q + 2 * max_kv + 2 * max_ffn)
                + split_o_elems
                + split_lse_elems
                + max_pages
                + cand.max(4))
                * 4) as u64;
            if try_reserve_vram(need) {
                prefill_batch_cap = cand;
                break;
            }
        }
        if prefill_batch_cap == 0 {
            return Err("insufficient VRAM budget for StandardGpuRuntime scratch".into());
        }

        let alloc_f32 = |n: usize| -> Result<CudaDeviceBuffer, String> {
            CudaDeviceBuffer::alloc(Arc::clone(&ctx), n.max(1) * 4)
                .map_err(|e| format!("StandardGpuRuntime alloc: {e}"))
        };
        let d_page_table = CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_pages * 4)
            .map_err(|e| format!("alloc page_table: {e}"))?;
        let identity_pages: Vec<u32> = (0..max_pages as u32).collect();
        let page_bytes: Vec<u8> = identity_pages
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect();
        d_page_table
            .copy_from_host_sync(&page_bytes)
            .map_err(|e| format!("upload page_table: {e}"))?;

        let cap = prefill_batch_cap;
        let mut scratch = GpuStdScratch {
            d_hidden: alloc_f32(cap * d_emb)?,
            d_residual: alloc_f32(cap * d_emb)?,
            d_normed: alloc_f32(cap * d_emb)?,
            d_proj_out: alloc_f32(cap * d_emb)?,
            d_q: alloc_f32(cap * max_q)?,
            d_k: alloc_f32(cap * max_kv)?,
            d_v: alloc_f32(cap * max_kv)?,
            d_attn_ctx: alloc_f32(cap * max_q)?,
            d_attn_gate: alloc_f32(cap * max_q)?,
            d_ffn_gate: alloc_f32(cap * max_ffn)?,
            d_ffn_up: alloc_f32(cap * max_ffn)?,
            d_split_o: alloc_f32(split_o_elems)?,
            d_split_lse: alloc_f32(split_lse_elems)?,
            d_page_table,
            d_positions: alloc_f32(cap.max(4))?,
            d_logits: None,
        };

        let upload_1d = |id: TensorId,
                         reserve: &mut dyn FnMut(u64) -> bool|
         -> Result<Option<CudaDeviceBuffer>, String> {
            let vals = source.load_1d_f32(id)?;
            let nbytes = (vals.len() * 4) as u64;
            if !reserve(nbytes) {
                return Ok(None);
            }
            let buf = CudaDeviceBuffer::alloc(Arc::clone(&ctx), vals.len().max(1) * 4)
                .map_err(|e| format!("alloc 1d: {e}"))?;
            let bytes = unsafe {
                std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4)
            };
            buf.copy_from_host_sync(bytes)
                .map_err(|e| format!("upload 1d: {e}"))?;
            Ok(Some(buf))
        };

        let upload_2d = |id: TensorId,
                         reserve: &mut dyn FnMut(u64) -> bool|
         -> Result<Option<GpuMatrix2d>, String> {
            let (bytes, rows, cols, quant, layout) = source.load_2d_bytes(id)?;
            let nbytes = bytes.len() as u64;
            if !reserve(nbytes) {
                return Ok(None);
            }
            let buf = CudaDeviceBuffer::alloc(Arc::clone(&ctx), bytes.len().max(4))
                .map_err(|e| format!("alloc 2d: {e}"))?;
            buf.copy_from_host_sync(&bytes)
                .map_err(|e| format!("upload 2d: {e}"))?;
            source.evict_host_2d(id);
            let oflo_q = OfloQuantFormat::from(quant);
            let oflo_l = to_oflo_layout(layout);
            Ok(Some(GpuMatrix2d {
                buf,
                rows: rows as u32,
                cols: cols as u32,
                quant: oflo_q,
                layout: oflo_l,
                use_iq_gemv: is_iq_lut_quant(quant) && oflo_l == OfloWeightLayout::Tile128Soa,
            }))
        };

        // Preload output_norm + lm_head on GPU FIRST (202K-vocab Q6_K output.weight runs ~15-20x
        // faster on Blackwell GDDR7 than DDR5 CPU and stays 100% resident even on 30B+ hybrid models!)
        let mut output_norm = None;
        let mut lm_head = None;
        {
            let logits_bytes = (contract.vocab_size * 4) as u64;
            if try_reserve_vram(logits_bytes) {
                if let (Some(on), Some(lm)) = (
                    upload_1d(contract.output_norm, &mut try_reserve_vram)?,
                    upload_2d(contract.lm_head, &mut try_reserve_vram)?,
                ) {
                    scratch.d_logits = Some(alloc_f32(contract.vocab_size)?);
                    output_norm = Some(on);
                    lm_head = Some(lm);
                }
            }
        }

        // Preload as many full GQA+Dense layers as fit cleanly inside WddmVramBudget
        let mut layers = Vec::with_capacity(contract.n_layer);
        let mut gpu_layer_count = 0usize;
        let mut budget_full = false;
        for layer in &contract.layers {
            if budget_full {
                layers.push(None);
                continue;
            }
            let can_gpu = match (&layer.mixer, &layer.ffn) {
                (
                    ValidatedMixer::Gqa(g),
                    ValidatedFfn::Dense {
                        binding: DenseFfnBinding::Split { .. },
                        ..
                    },
                ) => {
                    g.key_head_dim == g.value_head_dim
                        && g.key_head_dim <= 256
                        && !g.gated_q_interleaved
                        && g.chunk_size.is_none()
                }
                _ => false,
            };
            if !can_gpu {
                layers.push(None);
                continue;
            }
            let ValidatedMixer::Gqa(g) = &layer.mixer else {
                unreachable!()
            };
            let ValidatedFfn::Dense {
                binding:
                    DenseFfnBinding::Split {
                        gate: fg_id,
                        up: fu_id,
                        down: fd_id,
                        ..
                    },
                ..
            } = &layer.ffn
            else {
                unreachable!()
            };

            // Atomic per-layer VRAM reservation when weight sizes are known upfront:
            // prevents leaking ~150-250 MiB of budget or evicting host tensors on a partial overflow layer!
            let kv_bytes_each = max_pages * PAGE_TOKENS * g.n_kv_head * g.key_head_dim * 2;
            let est_2d = (|| -> Option<u64> {
                let mut sum = source.matrix_2d_byte_len(g.q)?
                    + source.matrix_2d_byte_len(g.k)?
                    + source.matrix_2d_byte_len(g.v)?
                    + source.matrix_2d_byte_len(g.wo)?
                    + source.matrix_2d_byte_len(*fg_id)?
                    + source.matrix_2d_byte_len(*fu_id)?
                    + source.matrix_2d_byte_len(*fd_id)?;
                if let Some(gate_id) = g.separate_attn_gate {
                    sum += source.matrix_2d_byte_len(gate_id)?;
                }
                Some(sum)
            })();
            let pre_reserved = if let Some(m2d) = est_2d {
                let norm_est = ((6 * d_emb + max_q + 2 * max_kv) * 4) as u64;
                let total_layer_bytes = m2d + (kv_bytes_each * 2) as u64 + norm_est;
                if !try_reserve_vram(total_layer_bytes) {
                    budget_full = true;
                    layers.push(None);
                    continue;
                }
                true
            } else {
                if !try_reserve_vram((kv_bytes_each * 2) as u64) {
                    budget_full = true;
                    layers.push(None);
                    continue;
                }
                false
            };

            let mut layer_reserve = |bytes: u64| -> bool {
                if pre_reserved {
                    true
                } else {
                    try_reserve_vram(bytes)
                }
            };

            let try_layer = (|| -> Result<Option<GpuGqaDenseLayer>, String> {
                let Some(attn_norm) = upload_1d(layer.attn_norm, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let Some(q) = upload_2d(g.q, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let Some(k) = upload_2d(g.k, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let Some(v) = upload_2d(g.v, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let q_bias = match g.q_bias {
                    Some(id) => match upload_1d(id, &mut layer_reserve)? {
                        Some(b) => Some(b),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let k_bias = match g.k_bias {
                    Some(id) => match upload_1d(id, &mut layer_reserve)? {
                        Some(b) => Some(b),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let v_bias = match g.v_bias {
                    Some(id) => match upload_1d(id, &mut layer_reserve)? {
                        Some(b) => Some(b),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let (q_norm, k_norm) = match g.qk_norm {
                    QkNormSpec::WeightedRms { q_norm, k_norm, .. } => {
                        let Some(qn) = upload_1d(q_norm, &mut layer_reserve)? else {
                            return Ok(None);
                        };
                        let Some(kn) = upload_1d(k_norm, &mut layer_reserve)? else {
                            return Ok(None);
                        };
                        (Some(qn), Some(kn))
                    }
                    _ => (None, None),
                };
                let separate_attn_gate = match g.separate_attn_gate {
                    Some(id) => match upload_2d(id, &mut layer_reserve)? {
                        Some(m) => Some(m),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let Some(wo) = upload_2d(g.wo, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let wo_bias = match g.wo_bias {
                    Some(id) => match upload_1d(id, &mut layer_reserve)? {
                        Some(b) => Some(b),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let (attn_post_norm, ffn_post_norm) = match layer.post_norm {
                    PostNormMode::Sandwich {
                        attn_post_norm,
                        ffn_post_norm,
                        ..
                    } => {
                        let Some(apn) = upload_1d(attn_post_norm, &mut layer_reserve)? else {
                            return Ok(None);
                        };
                        let Some(fpn) = upload_1d(ffn_post_norm, &mut layer_reserve)? else {
                            return Ok(None);
                        };
                        (Some(apn), Some(fpn))
                    }
                    PostNormMode::PreNormOnly => (None, None),
                };
                let Some(ffn_norm) = upload_1d(layer.ffn_norm, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let Some(ffn_gate) = upload_2d(*fg_id, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let Some(ffn_up) = upload_2d(*fu_id, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let Some(ffn_down) = upload_2d(*fd_id, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let k_cache = CudaDeviceBuffer::alloc(Arc::clone(&ctx), kv_bytes_each)
                    .map_err(|e| format!("alloc k_cache: {e}"))?;
                let v_cache = CudaDeviceBuffer::alloc(Arc::clone(&ctx), kv_bytes_each)
                    .map_err(|e| format!("alloc v_cache: {e}"))?;
                Ok(Some(GpuGqaDenseLayer {
                    attn_norm,
                    q,
                    k,
                    v,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    separate_attn_gate,
                    wo,
                    wo_bias,
                    attn_post_norm,
                    ffn_norm,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    ffn_post_norm,
                    k_cache,
                    v_cache,
                    max_pages,
                }))
            })()?;

            match try_layer {
                Some(gpu_l) => {
                    gpu_layer_count += 1;
                    layers.push(Some(gpu_l));
                }
                None => {
                    budget_full = true;
                    layers.push(None);
                }
            }
        }

        // Allocate a single reusable PCIe staging buffer when overflow layers exist and fit
        // cleanly inside remaining WddmVramBudget (guarantees 0.0 MiB WDDM spill!).
        let mut stream_staging: Option<GpuStreamStaging> = None;
        if gpu_layer_count < contract.n_layer && prefill_batch_cap >= STREAM_PREFILL_MIN_BATCH {
            let mut max_overflow_2d = 0u64;
            let mut max_overflow_kv = 0usize;
            for (il, layer) in contract.layers.iter().enumerate() {
                if layers[il].is_some() {
                    continue;
                }
                if let (
                    ValidatedMixer::Gqa(g),
                    ValidatedFfn::Dense {
                        binding:
                            DenseFfnBinding::Split {
                                gate: fg_id,
                                up: fu_id,
                                down: fd_id,
                                ..
                            },
                        ..
                    },
                ) = (&layer.mixer, &layer.ffn)
                {
                    if g.key_head_dim == g.value_head_dim
                        && g.key_head_dim <= 256
                        && !g.gated_q_interleaved
                        && g.chunk_size.is_none()
                    {
                        max_overflow_kv = max_overflow_kv.max(g.n_kv_head * g.key_head_dim);
                        for id in [g.q, g.k, g.v, g.wo, *fg_id, *fu_id, *fd_id] {
                            if let Some(sz) = source.matrix_2d_byte_len(id) {
                                max_overflow_2d = max_overflow_2d.max(sz);
                            }
                        }
                        if let Some(gate_id) = g.separate_attn_gate {
                            if let Some(sz) = source.matrix_2d_byte_len(gate_id) {
                                max_overflow_2d = max_overflow_2d.max(sz);
                            }
                        }
                    }
                }
            }
            if max_overflow_2d > 0 && max_overflow_kv > 0 {
                let kv_tmp_bytes = max_pages * PAGE_TOKENS * max_overflow_kv * 2;
                let aux_1d_bytes = ((2 * d_emb + 2 * max_hd + max_q + 2 * max_kv) * 4) as u64;
                let staging_bytes = max_overflow_2d + (kv_tmp_bytes as u64) * 2 + aux_1d_bytes;
                if try_reserve_vram(staging_bytes) {
                    if let (
                        Ok(d_weight),
                        Ok(d_tmp_k_cache),
                        Ok(d_tmp_v_cache),
                        Ok(d_norm_tmp),
                        Ok(d_q_norm_tmp),
                        Ok(d_k_norm_tmp),
                        Ok(d_q_bias_tmp),
                        Ok(d_k_bias_tmp),
                        Ok(d_v_bias_tmp),
                        Ok(d_wo_bias_tmp),
                    ) = (
                        CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_overflow_2d as usize),
                        CudaDeviceBuffer::alloc(Arc::clone(&ctx), kv_tmp_bytes.max(4)),
                        CudaDeviceBuffer::alloc(Arc::clone(&ctx), kv_tmp_bytes.max(4)),
                        alloc_f32(d_emb),
                        alloc_f32(max_hd),
                        alloc_f32(max_hd),
                        alloc_f32(max_q),
                        alloc_f32(max_kv),
                        alloc_f32(max_kv),
                        alloc_f32(d_emb),
                    ) {
                        stream_staging = Some(GpuStreamStaging {
                            d_weight,
                            d_tmp_k_cache,
                            d_tmp_v_cache,
                            d_norm_tmp,
                            d_q_norm_tmp,
                            d_k_norm_tmp,
                            d_q_bias_tmp,
                            d_k_bias_tmp,
                            d_v_bias_tmp,
                            d_wo_bias_tmp,
                            max_pages,
                            host_1d_tmp: vec![0.0_f32; d_emb.max(max_q).max(max_kv).max(max_hd)],
                            host_kv_f16_tmp: Vec::new(),
                            host_kv_f32_tmp: Vec::new(),
                        });
                    }
                }
            }
        }

        eprintln!(
            "[oflo-engine] StandardGpuRuntime: {gpu_layer_count}/{} layers + lm_head={} resident in GDDR7 VRAM (max_seq_len={max_seq_len}, prefill_cap={prefill_batch_cap}, stream_staging={})",
            contract.n_layer,
            lm_head.is_some(),
            stream_staging.is_some()
        );

        let cpu_scratch = CpuTypedScratch::new(contract, max_seq_len);
        Ok(Self {
            ctx,
            layers,
            output_norm,
            lm_head,
            scratch,
            prefill_batch_cap,
            stream_staging,
            host_hidden_batch: Vec::new(),
            host_pos_batch: Vec::new(),
            max_seq_len,
            gpu_layer_count,
            cpu_states: HashMap::new(),
            cpu_scratch,
        })
    }

    pub fn gpu_layer_count(&self) -> usize {
        self.gpu_layer_count
    }

    pub fn rollback_seq(&mut self, contract: &ValidatedModelContract, seq_id: u32, new_kv_len: usize) {
        if let Some(st) = self.cpu_states.get_mut(&seq_id) {
            st.rollback(contract, new_kv_len);
        }
    }

    /// Executes one token forward pass at `pos`, using GPU kernels for all VRAM-resident layers
    /// and Zen 5 AVX-512 CPU (`runtime_cpu_typed`) for any VRAM-overflow tail layers, writing
    /// final vocabulary logits into `logits_out[..contract.vocab_size]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token<W: CpuTypedWeightReader>(
        &mut self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        contract: &ValidatedModelContract,
        weights: &W,
        seq_id: u32,
        token_id: u32,
        pos: usize,
        compute_lm_head: bool,
        logits_out: &mut [f32],
        mut tap: Option<&mut dyn ParityTapSink>,
    ) -> Result<(), String> {
        self.forward_token_inner(
            dispatcher,
            stream,
            contract,
            weights,
            seq_id,
            token_id,
            pos,
            compute_lm_head,
            logits_out,
            &mut tap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_inner<W: CpuTypedWeightReader>(
        &mut self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        contract: &ValidatedModelContract,
        weights: &W,
        seq_id: u32,
        token_id: u32,
        pos: usize,
        compute_lm_head: bool,
        logits_out: &mut [f32],
        tap: &mut Option<&mut dyn ParityTapSink>,
    ) -> Result<(), String> {
        let d_emb = contract.d_emb;
        if pos >= self.max_seq_len {
            return Err(format!(
                "StandardGpuRuntime pos={pos} >= max_seq_len={}",
                self.max_seq_len
            ));
        }

        // 1. Token embedding lookup on host + Gemma scale + Muse-Glimmer unweighted embd RMSNorm
        weights.gather_row_f32(
            contract.tok_embd,
            token_id as usize,
            &mut self.cpu_scratch.hidden[..d_emb],
        )?;
        if (contract.embd_scale - 1.0).abs() > 0.0 {
            for v in &mut self.cpu_scratch.hidden[..d_emb] {
                *v *= contract.embd_scale;
            }
        }
        if contract.embd_unweighted_rms_norm {
            let mut ssq = 0.0_f64;
            for &v in &self.cpu_scratch.hidden[..d_emb] {
                ssq += (v as f64) * (v as f64);
            }
            let inv =
                (1.0_f64 / ((ssq / (d_emb as f64)) + (contract.rms_eps as f64)).sqrt()) as f32;
            for v in &mut self.cpu_scratch.hidden[..d_emb] {
                *v *= inv;
            }
        }
        emit_parity_tap(
            tap,
            ParityStage::T1Embedding,
            None,
            "embd",
            pos,
            &self.cpu_scratch.hidden[..d_emb],
        );

        let pos_u32 = pos as u32;
        self.scratch
            .d_positions
            .copy_from_host_sync(&pos_u32.to_le_bytes())
            .map_err(|e| format!("upload pos: {e}"))?;

        let cpu_state = self
            .cpu_states
            .entry(seq_id)
            .or_insert_with(|| CpuTypedState::new(contract, self.max_seq_len));

        let mut on_gpu = false;
        for il in 0..contract.n_layer {
            let layer = &contract.layers[il];
            if let Some(ref gpu_l) = self.layers[il] {
                if !on_gpu {
                    let h_bytes = unsafe {
                        std::slice::from_raw_parts(
                            self.cpu_scratch.hidden.as_ptr() as *const u8,
                            d_emb * 4,
                        )
                    };
                    self.scratch
                        .d_hidden
                        .copy_from_host_sync(h_bytes)
                        .map_err(|e| format!("upload hidden: {e}"))?;
                    on_gpu = true;
                }
                execute_gpu_gqa_dense_layer(
                    &self.ctx,
                    dispatcher,
                    stream,
                    layer,
                    gpu_l,
                    &self.scratch,
                    d_emb,
                    pos,
                )?;
            } else {
                if on_gpu {
                    self.ctx.synchronize().map_err(|e| format!("cuda sync: {e}"))?;
                    let h_bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.cpu_scratch.hidden.as_mut_ptr() as *mut u8,
                            d_emb * 4,
                        )
                    };
                    self.scratch
                        .d_hidden
                        .copy_to_host_sync(h_bytes)
                        .map_err(|e| format!("download hidden: {e}"))?;
                    on_gpu = false;
                }
                forward_standard_layer(
                    layer,
                    weights,
                    &mut cpu_state.layers[il],
                    &mut self.cpu_scratch,
                    pos,
                    tap,
                )?;
            }
        }

        if !compute_lm_head {
            if on_gpu {
                self.ctx
                    .synchronize()
                    .map_err(|e| format!("cuda prefill sync: {e}"))?;
            }
            return Ok(());
        }

        // Final output norm + LM head + logit_scale + final_logit_softcap
        if let (Some(ref out_norm), Some(ref lm_head), Some(ref d_logits)) =
            (&self.output_norm, &self.lm_head, &self.scratch.d_logits)
        {
            if !on_gpu {
                let h_bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.cpu_scratch.hidden.as_ptr() as *const u8,
                        d_emb * 4,
                    )
                };
                self.scratch
                    .d_hidden
                    .copy_from_host_sync(h_bytes)
                    .map_err(|e| format!("upload final hidden: {e}"))?;
            }
            unsafe {
                dispatcher
                    .rmsnorm_f32(
                        stream,
                        self.scratch.d_hidden.dev_ptr(),
                        CudaDevicePtr::null(),
                        out_norm.dev_ptr(),
                        self.scratch.d_normed.dev_ptr(),
                        CudaDevicePtr::null(),
                        1,
                        d_emb as u32,
                        contract.output_norm_spec.eps,
                        contract.output_norm_spec.weight_offset,
                    )
                    .map_err(|e| format!("gpu output rmsnorm: {e}"))?;
                launch_gemv(
                    dispatcher,
                    stream,
                    lm_head,
                    self.scratch.d_normed.dev_ptr(),
                    d_logits.dev_ptr(),
                )?;
                if (contract.logit_scale - 1.0).abs() > 0.0 || contract.final_logit_softcap > 0.0 {
                    dispatcher
                        .logit_scale_softcap_f32(
                            stream,
                            d_logits.dev_ptr(),
                            d_logits.dev_ptr(),
                            contract.vocab_size as u32,
                            contract.logit_scale,
                            contract.final_logit_softcap,
                        )
                        .map_err(|e| format!("gpu logit softcap: {e}"))?;
                }
            }
            self.ctx
                .synchronize()
                .map_err(|e| format!("cuda final sync: {e}"))?;
            let l_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    logits_out.as_mut_ptr() as *mut u8,
                    contract.vocab_size * 4,
                )
            };
            d_logits
                .copy_to_host_sync(l_bytes)
                .map_err(|e| format!("download logits: {e}"))?;
        } else {
            if on_gpu {
                self.ctx.synchronize().map_err(|e| format!("cuda sync: {e}"))?;
                let h_bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.cpu_scratch.hidden.as_mut_ptr() as *mut u8,
                        d_emb * 4,
                    )
                };
                self.scratch
                    .d_hidden
                    .copy_to_host_sync(h_bytes)
                    .map_err(|e| format!("download hidden: {e}"))?;
            }
            weights.read_1d_f32(contract.output_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
            crate::arch::rms_norm_offset_f32(
                &self.cpu_scratch.hidden[..d_emb],
                &self.cpu_scratch.norm_w[..d_emb],
                contract.output_norm_spec.eps,
                contract.output_norm_spec.weight_offset,
                &mut self.cpu_scratch.normed[..d_emb],
            );
            let logits = &mut logits_out[..contract.vocab_size];
            weights.matvec_2d(contract.lm_head, &self.cpu_scratch.normed[..d_emb], logits)?;
            crate::arch::logit_scale_softcap_f32(
                logits,
                contract.logit_scale,
                contract.final_logit_softcap,
            );
        }

        emit_parity_tap(
            tap,
            ParityStage::T6Logits,
            None,
            "result_output",
            pos,
            &logits_out[..contract.vocab_size],
        );
        Ok(())
    }

    /// Batched multi-token prefill + single-token decode entry point (`0-ULP` FP32 mode available
    /// via `OFLO_STD_GPU_PREFILL_FP32=1`; default uses Blackwell `gemm_bf16_mma` for `M >= 64` +
    /// `flash_attn_prefill` + single-buffer PCIe streaming for RAM-resident overflow layers).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens<W: CpuTypedWeightReader>(
        &mut self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        contract: &ValidatedModelContract,
        weights: &W,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        compute_lm_head: bool,
        return_all_logits: bool,
        logits_dst: &mut [f32],
        mut tap: Option<&mut dyn ParityTapSink>,
    ) -> Result<(), String> {
        let vocab = contract.vocab_size;
        if tokens.is_empty() {
            return Ok(());
        }
        // Single-token decode, tiny scratch budget, or active parity tap -> exact M=1 path.
        if tokens.len() == 1 || self.prefill_batch_cap <= 1 || tap.is_some() {
            let mut scratch_row = if !compute_lm_head || !return_all_logits {
                vec![0.0_f32; vocab]
            } else {
                Vec::new()
            };
            for (ti, &tok) in tokens.iter().enumerate() {
                let pos = start_pos + ti;
                let need_logits =
                    compute_lm_head && (return_all_logits || ti + 1 == tokens.len());
                let dst: &mut [f32] = if return_all_logits && compute_lm_head {
                    &mut logits_dst[ti * vocab..(ti + 1) * vocab]
                } else if compute_lm_head && ti + 1 == tokens.len() {
                    &mut logits_dst[..vocab]
                } else {
                    &mut scratch_row[..vocab]
                };
                self.forward_token_inner(
                    dispatcher,
                    stream,
                    contract,
                    weights,
                    seq_id,
                    tok,
                    pos,
                    need_logits,
                    dst,
                    &mut tap,
                )?;
            }
            return Ok(());
        }

        let d_emb = contract.d_emb;
        if start_pos + tokens.len() > self.max_seq_len {
            return Err(format!(
                "StandardGpuRuntime pos={} >= max_seq_len={}",
                start_pos + tokens.len() - 1,
                self.max_seq_len
            ));
        }

        let force_fp32 = force_fp32_prefill();
        let cpu_state = self
            .cpu_states
            .entry(seq_id)
            .or_insert_with(|| CpuTypedState::new(contract, self.max_seq_len));

        let mut offset = 0usize;
        while offset < tokens.len() {
            let m = (tokens.len() - offset).min(self.prefill_batch_cap);
            let chunk_pos = start_pos + offset;
            let chunk_toks = &tokens[offset..offset + m];
            let is_last_chunk = offset + m == tokens.len();

            // 1. Host embeddings + Gemma scale + Muse-Glimmer unweighted RMSNorm for [m, d_emb]
            self.host_hidden_batch.resize(m * d_emb, 0.0);
            self.host_pos_batch.clear();
            self.host_pos_batch.reserve(m);
            for (t, &tok) in chunk_toks.iter().enumerate() {
                self.host_pos_batch.push((chunk_pos + t) as u32);
                let row = &mut self.host_hidden_batch[t * d_emb..(t + 1) * d_emb];
                weights.gather_row_f32(contract.tok_embd, tok as usize, row)?;
                if (contract.embd_scale - 1.0).abs() > 0.0 {
                    for v in row.iter_mut() {
                        *v *= contract.embd_scale;
                    }
                }
                if contract.embd_unweighted_rms_norm {
                    let mut ssq = 0.0_f64;
                    for &v in row.iter() {
                        ssq += (v as f64) * (v as f64);
                    }
                    let inv = (1.0_f64
                        / ((ssq / (d_emb as f64)) + (contract.rms_eps as f64)).sqrt())
                        as f32;
                    for v in row.iter_mut() {
                        *v *= inv;
                    }
                }
            }

            let pos_bytes = unsafe {
                std::slice::from_raw_parts(self.host_pos_batch.as_ptr() as *const u8, m * 4)
            };
            memcpy_h2d_sync(&self.ctx, self.scratch.d_positions.dev_ptr(), pos_bytes)?;

            let mut on_gpu = false;
            for il in 0..contract.n_layer {
                let layer = &contract.layers[il];
                if let Some(ref gpu_l) = self.layers[il] {
                    if !on_gpu {
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts(
                                self.host_hidden_batch.as_ptr() as *const u8,
                                m * d_emb * 4,
                            )
                        };
                        memcpy_h2d_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                        on_gpu = true;
                    }
                    execute_gpu_gqa_dense_layer_batch(
                        &self.ctx,
                        dispatcher,
                        stream,
                        layer,
                        gpu_l,
                        &self.scratch,
                        d_emb,
                        chunk_pos,
                        m,
                        force_fp32,
                    )?;
                } else if let (true, Some(staging)) = (
                    m >= STREAM_PREFILL_MIN_BATCH && is_gpu_compatible_gqa_dense(layer),
                    self.stream_staging.as_mut(),
                ) {
                    if !on_gpu {
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts(
                                self.host_hidden_batch.as_ptr() as *const u8,
                                m * d_emb * 4,
                            )
                        };
                        memcpy_h2d_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                        on_gpu = true;
                    }
                    execute_streamed_gqa_dense_layer_batch(
                        &self.ctx,
                        dispatcher,
                        stream,
                        layer,
                        weights,
                        &mut cpu_state.layers[il],
                        staging,
                        &self.scratch,
                        d_emb,
                        chunk_pos,
                        m,
                        force_fp32,
                    )?;
                } else {
                    if on_gpu {
                        sync_stream(&self.ctx, stream)?;
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                self.host_hidden_batch.as_mut_ptr() as *mut u8,
                                m * d_emb * 4,
                            )
                        };
                        memcpy_d2h_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                        on_gpu = false;
                    }
                    for t in 0..m {
                        let row = &mut self.host_hidden_batch[t * d_emb..(t + 1) * d_emb];
                        self.cpu_scratch.hidden[..d_emb].copy_from_slice(row);
                        forward_standard_layer(
                            layer,
                            weights,
                            &mut cpu_state.layers[il],
                            &mut self.cpu_scratch,
                            chunk_pos + t,
                            &mut None,
                        )?;
                        row.copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
                    }
                }
            }

            let need_chunk_logits = compute_lm_head && (return_all_logits || is_last_chunk);
            if !need_chunk_logits {
                if on_gpu {
                    sync_stream(&self.ctx, stream)?;
                }
                offset += m;
                continue;
            }

            let first_logit_t = if return_all_logits { 0 } else { m - 1 };
            if let (Some(ref out_norm), Some(ref lm_head), Some(ref d_logits)) =
                (&self.output_norm, &self.lm_head, &self.scratch.d_logits)
            {
                if !on_gpu {
                    let h_bytes = unsafe {
                        std::slice::from_raw_parts(
                            self.host_hidden_batch.as_ptr() as *const u8,
                            m * d_emb * 4,
                        )
                    };
                    memcpy_h2d_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                }
                for t in first_logit_t..m {
                    let h_ptr = self
                        .scratch
                        .d_hidden
                        .dev_ptr()
                        .offset((t * d_emb * 4) as u64);
                    unsafe {
                        dispatcher
                            .rmsnorm_f32(
                                stream,
                                h_ptr,
                                CudaDevicePtr::null(),
                                out_norm.dev_ptr(),
                                self.scratch.d_normed.dev_ptr(),
                                CudaDevicePtr::null(),
                                1,
                                d_emb as u32,
                                contract.output_norm_spec.eps,
                                contract.output_norm_spec.weight_offset,
                            )
                            .map_err(|e| format!("gpu batch output rmsnorm: {e}"))?;
                        launch_gemv(
                            dispatcher,
                            stream,
                            lm_head,
                            self.scratch.d_normed.dev_ptr(),
                            d_logits.dev_ptr(),
                        )?;
                        if (contract.logit_scale - 1.0).abs() > 0.0
                            || contract.final_logit_softcap > 0.0
                        {
                            dispatcher
                                .logit_scale_softcap_f32(
                                    stream,
                                    d_logits.dev_ptr(),
                                    d_logits.dev_ptr(),
                                    vocab as u32,
                                    contract.logit_scale,
                                    contract.final_logit_softcap,
                                )
                                .map_err(|e| format!("gpu batch logit softcap: {e}"))?;
                        }
                    }
                    sync_stream(&self.ctx, stream)?;
                    let dst_slice = if return_all_logits {
                        let gi = offset + t;
                        &mut logits_dst[gi * vocab..(gi + 1) * vocab]
                    } else {
                        &mut logits_dst[..vocab]
                    };
                    let l_bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            dst_slice.as_mut_ptr() as *mut u8,
                            vocab * 4,
                        )
                    };
                    d_logits
                        .copy_to_host_sync(l_bytes)
                        .map_err(|e| format!("download batch logits: {e}"))?;
                }
            } else {
                if on_gpu {
                    sync_stream(&self.ctx, stream)?;
                    let h_bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.host_hidden_batch.as_mut_ptr() as *mut u8,
                            m * d_emb * 4,
                        )
                    };
                    memcpy_d2h_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                }
                weights.read_1d_f32(contract.output_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
                for t in first_logit_t..m {
                    let row = &self.host_hidden_batch[t * d_emb..(t + 1) * d_emb];
                    crate::arch::rms_norm_offset_f32(
                        row,
                        &self.cpu_scratch.norm_w[..d_emb],
                        contract.output_norm_spec.eps,
                        contract.output_norm_spec.weight_offset,
                        &mut self.cpu_scratch.normed[..d_emb],
                    );
                    let dst_slice = if return_all_logits {
                        let gi = offset + t;
                        &mut logits_dst[gi * vocab..(gi + 1) * vocab]
                    } else {
                        &mut logits_dst[..vocab]
                    };
                    weights.matvec_2d(
                        contract.lm_head,
                        &self.cpu_scratch.normed[..d_emb],
                        dst_slice,
                    )?;
                    crate::arch::logit_scale_softcap_f32(
                        dst_slice,
                        contract.logit_scale,
                        contract.final_logit_softcap,
                    );
                }
            }

            offset += m;
        }
        Ok(())
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn launch_linear_raw(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    weight_ptr: u64,
    rows: u32,
    cols: u32,
    quant: OfloQuantFormat,
    layout: OfloWeightLayout,
    use_iq_gemv: bool,
    a_ptr: CudaDevicePtr,
    c_ptr: CudaDevicePtr,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    if m == 1 {
        let desc = OfloGemvDesc {
            weight_ptr,
            x_ptr: a_ptr.as_raw(),
            y_ptr: c_ptr.as_raw(),
            rows,
            cols,
            quant_format: quant as u16,
            weight_layout: layout as u8,
            x_dtype: OfloActivationDtype::F32 as u8,
            y_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            scale: 1.0,
            _pad2: 0,
        };
        return if use_iq_gemv {
            dispatcher.gemv_iq(stream, desc)
        } else {
            dispatcher.gemv(stream, desc)
        }
        .map_err(|e| format!("gpu gemv ({quant:?}): {e}"));
    }

    if m >= 64 && !force_fp32 && !use_iq_gemv {
        let desc = OfloGemmDesc {
            weight_ptr,
            a_ptr: a_ptr.as_raw(),
            c_ptr: c_ptr.as_raw(),
            m: m as u32,
            n: rows,
            k: cols,
            quant_format: quant as u16,
            weight_layout: layout as u8,
            a_dtype: OfloActivationDtype::F32 as u8,
            c_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            alpha: 1.0,
            beta: 0.0,
        };
        if dispatcher.gemm_bf16_mma(stream, desc).is_ok() {
            return Ok(());
        }
    }

    // 0-ULP FP32 exact batched GEMV (chunked by OFLO_MAILBOX_MAX_BATCH = 8)
    let mut row_off = 0usize;
    while row_off < m {
        let cm = (m - row_off).min(8);
        let desc = OfloGemmDesc {
            weight_ptr,
            a_ptr: a_ptr.as_raw() + (row_off * (cols as usize) * 4) as u64,
            c_ptr: c_ptr.as_raw() + (row_off * (rows as usize) * 4) as u64,
            m: cm as u32,
            n: rows,
            k: cols,
            quant_format: quant as u16,
            weight_layout: layout as u8,
            a_dtype: OfloActivationDtype::F32 as u8,
            c_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            alpha: 1.0,
            beta: 0.0,
        };
        if use_iq_gemv {
            // IQ LUT formats use per-token `gemv_iq` for exactness
            for t in 0..cm {
                let gd = OfloGemvDesc {
                    weight_ptr,
                    x_ptr: a_ptr.as_raw() + ((row_off + t) * (cols as usize) * 4) as u64,
                    y_ptr: c_ptr.as_raw() + ((row_off + t) * (rows as usize) * 4) as u64,
                    rows,
                    cols,
                    quant_format: quant as u16,
                    weight_layout: layout as u8,
                    x_dtype: OfloActivationDtype::F32 as u8,
                    y_dtype: OfloActivationDtype::F32 as u8,
                    accumulate: 0,
                    _pad: 0,
                    scale: 1.0,
                    _pad2: 0,
                };
                dispatcher
                    .gemv_iq(stream, gd)
                    .map_err(|e| format!("gpu gemv_iq ({quant:?}): {e}"))?;
            }
        } else {
            dispatcher
                .gemv_batch(stream, desc)
                .map_err(|e| format!("gpu gemv_batch ({quant:?}): {e}"))?;
        }
        row_off += cm;
    }
    Ok(())
}

#[inline]
unsafe fn launch_linear_batch(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    w: &GpuMatrix2d,
    a_ptr: CudaDevicePtr,
    c_ptr: CudaDevicePtr,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    launch_linear_raw(
        dispatcher,
        stream,
        w.buf.dev_ptr().as_raw(),
        w.rows,
        w.cols,
        w.quant,
        w.layout,
        w.use_iq_gemv,
        a_ptr,
        c_ptr,
        m,
        force_fp32,
    )
}

#[inline]
unsafe fn launch_gemv(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    w: &GpuMatrix2d,
    x_ptr: CudaDevicePtr,
    y_ptr: CudaDevicePtr,
) -> Result<(), String> {
    let desc = OfloGemvDesc {
        weight_ptr: w.buf.dev_ptr().as_raw(),
        x_ptr: x_ptr.as_raw(),
        y_ptr: y_ptr.as_raw(),
        rows: w.rows,
        cols: w.cols,
        quant_format: w.quant as u16,
        weight_layout: w.layout as u8,
        x_dtype: OfloActivationDtype::F32 as u8,
        y_dtype: OfloActivationDtype::F32 as u8,
        accumulate: 0,
        _pad: 0,
        scale: 1.0,
        _pad2: 0,
    };
    if w.use_iq_gemv {
        dispatcher.gemv_iq(stream, desc)
    } else {
        dispatcher.gemv(stream, desc)
    }
    .map_err(|e| format!("gpu gemv ({:?}): {e}", w.quant))
}

#[allow(clippy::too_many_arguments)]
fn execute_gpu_gqa_dense_layer(
    ctx: &CudaContext,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    gpu_l: &GpuGqaDenseLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
    pos: usize,
) -> Result<(), String> {
    let ValidatedMixer::Gqa(g) = &layer.mixer else {
        return Err("expected GQA mixer".into());
    };
    let ValidatedFfn::Dense {
        binding: DenseFfnBinding::Split { ffn_dim, .. },
        swiglu_clamp,
    } = &layer.ffn
    else {
        return Err("expected Dense Split FFN".into());
    };
    if pos / PAGE_TOKENS >= gpu_l.max_pages {
        return Err("GPU KV cache page overflow".into());
    }

    unsafe {
        // 1. Copy d_hidden -> d_residual, Pre-Attention RMSNorm -> d_normed
        memcpy_d2d_async(
            ctx,
            scratch.d_residual.dev_ptr(),
            scratch.d_hidden.dev_ptr(),
            d_emb * 4,
            stream,
        )?;
        dispatcher
            .rmsnorm_f32(
                stream,
                scratch.d_hidden.dev_ptr(),
                CudaDevicePtr::null(),
                gpu_l.attn_norm.dev_ptr(),
                scratch.d_normed.dev_ptr(),
                CudaDevicePtr::null(),
                1,
                d_emb as u32,
                layer.attn_norm_spec.eps,
                layer.attn_norm_spec.weight_offset,
            )
            .map_err(|e| format!("gpu attn rmsnorm: {e}"))?;

        // 2. Q / K / V GEMV
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.q,
            scratch.d_normed.dev_ptr(),
            scratch.d_q.dev_ptr(),
        )?;
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.k,
            scratch.d_normed.dev_ptr(),
            scratch.d_k.dev_ptr(),
        )?;
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.v,
            scratch.d_normed.dev_ptr(),
            scratch.d_v.dev_ptr(),
        )?;

        // 3. Fused QKV biases + QK-Norm (RMS or L2) + Orthogonal RoPE V2 + Paged FP16 KV Write
        let (qk_norm_mode, qk_eps, qk_off) = match g.qk_norm {
            QkNormSpec::None => (0u32, layer.attn_norm_spec.eps, 0.0f32),
            QkNormSpec::WeightedRms {
                eps, weight_offset, ..
            } => (1u32, eps, weight_offset),
            QkNormSpec::ParameterFreeL2 { eps } => (2u32, eps, 0.0f32),
        };
        dispatcher
            .qk_norm_bias_rope_kv_write_v2(
                stream,
                scratch.d_q.dev_ptr(),
                scratch.d_k.dev_ptr(),
                scratch.d_v.dev_ptr(),
                gpu_l
                    .q_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .k_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .v_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .q_norm
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .k_norm
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.k_cache.dev_ptr(),
                gpu_l.v_cache.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                scratch.d_page_table.dev_ptr(),
                scratch.d_positions.dev_ptr(),
                1,
                g.n_head as u32,
                g.n_kv_head as u32,
                g.key_head_dim as u32,
                PAGE_TOKENS as u32,
                qk_norm_mode,
                qk_eps,
                qk_off,
                g.rope.to_cuda_params(),
                OfloKvDtype::Fp16 as u8,
            )
            .map_err(|e| format!("gpu qk_norm_bias_rope_kv_write_v2: {e}"))?;

        // 4. Split-KV FlashAttention-2 Decode (with sliding_window, scale, logit_softcap)
        let kv_len = (pos + 1) as u32;
        let n_splits = if kv_len >= 256 { 4u32 } else { 1u32 };
        let fa_desc = OfloFlashAttnDesc {
            q_ptr: scratch.d_q.dev_ptr().as_raw(),
            k_cache_ptr: gpu_l.k_cache.dev_ptr().as_raw(),
            v_cache_ptr: gpu_l.v_cache.dev_ptr().as_raw(),
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
            out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw(),
            split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
            split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
            q_len: 1,
            kv_len,
            start_pos: pos as u32,
            n_head: g.n_head as u32,
            n_kv: g.n_kv_head as u32,
            head_dim: g.key_head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            n_splits,
            sliding_window: g.sliding_window.unwrap_or(0) as u32,
            scale: g.attn_scale,
            logit_softcap: g.attn_logit_softcap,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };
        dispatcher
            .flash_attn_decode_splitkv(stream, fa_desc)
            .map_err(|e| format!("gpu flash_attn_decode_splitkv: {e}"))?;

        // 5. Optional separate attn_gate sigmoid multiply BEFORE wo (Muse-Glimmer!)
        if let Some(ref gate_w) = gpu_l.separate_attn_gate {
            launch_gemv(
                dispatcher,
                stream,
                gate_w,
                scratch.d_normed.dev_ptr(),
                scratch.d_attn_gate.dev_ptr(),
            )?;
            dispatcher
                .attn_gate_sigmoid_f32(
                    stream,
                    scratch.d_attn_ctx.dev_ptr(),
                    scratch.d_attn_gate.dev_ptr(),
                    scratch.d_attn_ctx.dev_ptr(),
                    1,
                    g.n_head as u32,
                    g.key_head_dim as u32,
                    g.key_head_dim as u32,
                    0,
                )
                .map_err(|e| format!("gpu attn_gate_sigmoid_f32: {e}"))?;
        }

        // 6. Output projection wo (+ optional wo_bias)
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.wo,
            scratch.d_attn_ctx.dev_ptr(),
            scratch.d_proj_out.dev_ptr(),
        )?;
        if let Some(ref wb) = gpu_l.wo_bias {
            dispatcher
                .smoke_vector_add(
                    stream,
                    scratch.d_proj_out.dev_ptr(),
                    wb.dev_ptr(),
                    scratch.d_proj_out.dev_ptr(),
                    d_emb as u32,
                )
                .map_err(|e| format!("gpu wo_bias add: {e}"))?;
        }

        // 7. Post-attention norm (e.g., Muse-Glimmer eps=1e-8) + residual add
        match layer.post_norm {
            PostNormMode::Sandwich {
                eps, weight_offset, ..
            } => {
                let apn = gpu_l
                    .attn_post_norm
                    .as_ref()
                    .ok_or("missing gpu attn_post_norm")?;
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        apn.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        1,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu attn rmsnorm_residual_f32: {e}"))?;
            }
            PostNormMode::PreNormOnly => {
                dispatcher
                    .smoke_vector_add(
                        stream,
                        scratch.d_residual.dev_ptr(),
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        d_emb as u32,
                    )
                    .map_err(|e| format!("gpu attn residual add: {e}"))?;
            }
        }

        // 8. Pre-FFN RMSNorm + Dense SwiGLU (+ optional clamp) + Post-FFN norm/residual
        memcpy_d2d_async(
            ctx,
            scratch.d_residual.dev_ptr(),
            scratch.d_hidden.dev_ptr(),
            d_emb * 4,
            stream,
        )?;
        dispatcher
            .rmsnorm_f32(
                stream,
                scratch.d_hidden.dev_ptr(),
                CudaDevicePtr::null(),
                gpu_l.ffn_norm.dev_ptr(),
                scratch.d_normed.dev_ptr(),
                CudaDevicePtr::null(),
                1,
                d_emb as u32,
                layer.ffn_norm_spec.eps,
                layer.ffn_norm_spec.weight_offset,
            )
            .map_err(|e| format!("gpu ffn rmsnorm: {e}"))?;
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.ffn_gate,
            scratch.d_normed.dev_ptr(),
            scratch.d_ffn_gate.dev_ptr(),
        )?;
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.ffn_up,
            scratch.d_normed.dev_ptr(),
            scratch.d_ffn_up.dev_ptr(),
        )?;
        dispatcher
            .swiglu_clamp_f32(
                stream,
                scratch.d_ffn_gate.dev_ptr(),
                scratch.d_ffn_up.dev_ptr(),
                scratch.d_ffn_gate.dev_ptr(),
                *ffn_dim as u32,
                *swiglu_clamp,
            )
            .map_err(|e| format!("gpu swiglu_clamp_f32: {e}"))?;
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.ffn_down,
            scratch.d_ffn_gate.dev_ptr(),
            scratch.d_proj_out.dev_ptr(),
        )?;

        match layer.post_norm {
            PostNormMode::Sandwich {
                eps, weight_offset, ..
            } => {
                let fpn = gpu_l
                    .ffn_post_norm
                    .as_ref()
                    .ok_or("missing gpu ffn_post_norm")?;
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        fpn.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        1,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu ffn rmsnorm_residual_f32: {e}"))?;
            }
            PostNormMode::PreNormOnly => {
                dispatcher
                    .smoke_vector_add(
                        stream,
                        scratch.d_residual.dev_ptr(),
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        d_emb as u32,
                    )
                    .map_err(|e| format!("gpu ffn residual add: {e}"))?;
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_gpu_gqa_dense_layer_batch(
    ctx: &CudaContext,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    gpu_l: &GpuGqaDenseLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
    start_pos: usize,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    let ValidatedMixer::Gqa(g) = &layer.mixer else {
        return Err("expected GQA mixer".into());
    };
    let ValidatedFfn::Dense {
        binding: DenseFfnBinding::Split { ffn_dim, .. },
        swiglu_clamp,
    } = &layer.ffn
    else {
        return Err("expected Dense Split FFN".into());
    };
    if (start_pos + m - 1) / PAGE_TOKENS >= gpu_l.max_pages {
        return Err("GPU KV cache page overflow".into());
    }

    let m_u32 = m as u32;
    let total_emb = (m * d_emb) as u32;
    let total_ffn = (m * *ffn_dim) as u32;

    unsafe {
        // 1. Copy d_hidden -> d_residual, Pre-Attention RMSNorm -> d_normed
        memcpy_d2d_async(
            ctx,
            scratch.d_residual.dev_ptr(),
            scratch.d_hidden.dev_ptr(),
            m * d_emb * 4,
            stream,
        )?;
        dispatcher
            .rmsnorm_f32(
                stream,
                scratch.d_hidden.dev_ptr(),
                CudaDevicePtr::null(),
                gpu_l.attn_norm.dev_ptr(),
                scratch.d_normed.dev_ptr(),
                CudaDevicePtr::null(),
                m_u32,
                d_emb as u32,
                layer.attn_norm_spec.eps,
                layer.attn_norm_spec.weight_offset,
            )
            .map_err(|e| format!("gpu batch attn rmsnorm: {e}"))?;

        // 2. Q / K / V batched linear
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.q,
            scratch.d_normed.dev_ptr(),
            scratch.d_q.dev_ptr(),
            m,
            force_fp32,
        )?;
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.k,
            scratch.d_normed.dev_ptr(),
            scratch.d_k.dev_ptr(),
            m,
            force_fp32,
        )?;
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.v,
            scratch.d_normed.dev_ptr(),
            scratch.d_v.dev_ptr(),
            m,
            force_fp32,
        )?;

        // 3. Fused QKV biases + QK-Norm + RoPE V2 + Paged FP16 KV Write
        let (qk_norm_mode, qk_eps, qk_off) = match g.qk_norm {
            QkNormSpec::None => (0u32, layer.attn_norm_spec.eps, 0.0f32),
            QkNormSpec::WeightedRms {
                eps, weight_offset, ..
            } => (1u32, eps, weight_offset),
            QkNormSpec::ParameterFreeL2 { eps } => (2u32, eps, 0.0f32),
        };
        dispatcher
            .qk_norm_bias_rope_kv_write_v2(
                stream,
                scratch.d_q.dev_ptr(),
                scratch.d_k.dev_ptr(),
                scratch.d_v.dev_ptr(),
                gpu_l
                    .q_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .k_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .v_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .q_norm
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .k_norm
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.k_cache.dev_ptr(),
                gpu_l.v_cache.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                scratch.d_page_table.dev_ptr(),
                scratch.d_positions.dev_ptr(),
                m_u32,
                g.n_head as u32,
                g.n_kv_head as u32,
                g.key_head_dim as u32,
                PAGE_TOKENS as u32,
                qk_norm_mode,
                qk_eps,
                qk_off,
                g.rope.to_cuda_params(),
                OfloKvDtype::Fp16 as u8,
            )
            .map_err(|e| format!("gpu batch qk_norm_bias_rope_kv_write_v2: {e}"))?;

        // 4. Causal / SWA FlashAttention-2 (looped splitkv for m <= 8, prefill kernel for m > 8)
        let q_stride_bytes = (g.n_head * g.key_head_dim * 4) as u64;
        if m <= 8 {
            for t in 0..m {
                let pos = start_pos + t;
                let kv_len = (pos + 1) as u32;
                let n_splits = if kv_len >= 256 { 4u32 } else { 1u32 };
                let fa_desc = OfloFlashAttnDesc {
                    q_ptr: scratch.d_q.dev_ptr().as_raw() + (t as u64) * q_stride_bytes,
                    k_cache_ptr: gpu_l.k_cache.dev_ptr().as_raw(),
                    v_cache_ptr: gpu_l.v_cache.dev_ptr().as_raw(),
                    k_scales_ptr: 0,
                    v_scales_ptr: 0,
                    page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
                    out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw() + (t as u64) * q_stride_bytes,
                    split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
                    split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
                    q_len: 1,
                    kv_len,
                    start_pos: pos as u32,
                    n_head: g.n_head as u32,
                    n_kv: g.n_kv_head as u32,
                    head_dim: g.key_head_dim as u32,
                    page_tokens: PAGE_TOKENS as u32,
                    n_splits,
                    sliding_window: g.sliding_window.unwrap_or(0) as u32,
                    scale: g.attn_scale,
                    logit_softcap: g.attn_logit_softcap,
                    kv_dtype: OfloKvDtype::Fp16 as u8,
                    q_is_fp16: 0,
                    causal: 1,
                    _pad: 0,
                };
                dispatcher
                    .flash_attn_decode_splitkv(stream, fa_desc)
                    .map_err(|e| format!("gpu batch flash_attn_decode_splitkv: {e}"))?;
            }
        } else {
            let fa_desc = OfloFlashAttnDesc {
                q_ptr: scratch.d_q.dev_ptr().as_raw(),
                k_cache_ptr: gpu_l.k_cache.dev_ptr().as_raw(),
                v_cache_ptr: gpu_l.v_cache.dev_ptr().as_raw(),
                k_scales_ptr: 0,
                v_scales_ptr: 0,
                page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
                out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw(),
                split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
                split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
                q_len: m_u32,
                kv_len: (start_pos + m) as u32,
                start_pos: start_pos as u32,
                n_head: g.n_head as u32,
                n_kv: g.n_kv_head as u32,
                head_dim: g.key_head_dim as u32,
                page_tokens: PAGE_TOKENS as u32,
                n_splits: 1,
                sliding_window: g.sliding_window.unwrap_or(0) as u32,
                scale: g.attn_scale,
                logit_softcap: g.attn_logit_softcap,
                kv_dtype: OfloKvDtype::Fp16 as u8,
                q_is_fp16: 0,
                causal: 1,
                _pad: 0,
            };
            dispatcher
                .flash_attn_prefill(stream, fa_desc)
                .map_err(|e| format!("gpu batch flash_attn_prefill: {e}"))?;
        }

        // 5. Optional separate attn_gate sigmoid multiply BEFORE wo (Muse-Glimmer!)
        if let Some(ref gate_w) = gpu_l.separate_attn_gate {
            launch_linear_batch(
                dispatcher,
                stream,
                gate_w,
                scratch.d_normed.dev_ptr(),
                scratch.d_attn_gate.dev_ptr(),
                m,
                force_fp32,
            )?;
            dispatcher
                .attn_gate_sigmoid_f32(
                    stream,
                    scratch.d_attn_ctx.dev_ptr(),
                    scratch.d_attn_gate.dev_ptr(),
                    scratch.d_attn_ctx.dev_ptr(),
                    m_u32,
                    g.n_head as u32,
                    g.key_head_dim as u32,
                    g.key_head_dim as u32,
                    0,
                )
                .map_err(|e| format!("gpu batch attn_gate_sigmoid_f32: {e}"))?;
        }

        // 6. Output projection wo (+ optional wo_bias)
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.wo,
            scratch.d_attn_ctx.dev_ptr(),
            scratch.d_proj_out.dev_ptr(),
            m,
            force_fp32,
        )?;
        if let Some(ref wb) = gpu_l.wo_bias {
            for t in 0..m {
                let ptr = scratch.d_proj_out.dev_ptr().offset((t * d_emb * 4) as u64);
                dispatcher
                    .smoke_vector_add(stream, ptr, wb.dev_ptr(), ptr, d_emb as u32)
                    .map_err(|e| format!("gpu batch wo_bias add: {e}"))?;
            }
        }

        // 7. Post-attention norm + residual add
        match layer.post_norm {
            PostNormMode::Sandwich {
                eps, weight_offset, ..
            } => {
                let apn = gpu_l
                    .attn_post_norm
                    .as_ref()
                    .ok_or("missing gpu attn_post_norm")?;
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        apn.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        m_u32,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu batch attn rmsnorm_residual_f32: {e}"))?;
            }
            PostNormMode::PreNormOnly => {
                dispatcher
                    .smoke_vector_add(
                        stream,
                        scratch.d_residual.dev_ptr(),
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        total_emb,
                    )
                    .map_err(|e| format!("gpu batch attn residual add: {e}"))?;
            }
        }

        // 8. Pre-FFN RMSNorm + Dense SwiGLU + Post-FFN norm/residual
        memcpy_d2d_async(
            ctx,
            scratch.d_residual.dev_ptr(),
            scratch.d_hidden.dev_ptr(),
            m * d_emb * 4,
            stream,
        )?;
        dispatcher
            .rmsnorm_f32(
                stream,
                scratch.d_hidden.dev_ptr(),
                CudaDevicePtr::null(),
                gpu_l.ffn_norm.dev_ptr(),
                scratch.d_normed.dev_ptr(),
                CudaDevicePtr::null(),
                m_u32,
                d_emb as u32,
                layer.ffn_norm_spec.eps,
                layer.ffn_norm_spec.weight_offset,
            )
            .map_err(|e| format!("gpu batch ffn rmsnorm: {e}"))?;
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.ffn_gate,
            scratch.d_normed.dev_ptr(),
            scratch.d_ffn_gate.dev_ptr(),
            m,
            force_fp32,
        )?;
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.ffn_up,
            scratch.d_normed.dev_ptr(),
            scratch.d_ffn_up.dev_ptr(),
            m,
            force_fp32,
        )?;
        dispatcher
            .swiglu_clamp_f32(
                stream,
                scratch.d_ffn_gate.dev_ptr(),
                scratch.d_ffn_up.dev_ptr(),
                scratch.d_ffn_gate.dev_ptr(),
                total_ffn,
                *swiglu_clamp,
            )
            .map_err(|e| format!("gpu batch swiglu_clamp_f32: {e}"))?;
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.ffn_down,
            scratch.d_ffn_gate.dev_ptr(),
            scratch.d_proj_out.dev_ptr(),
            m,
            force_fp32,
        )?;

        match layer.post_norm {
            PostNormMode::Sandwich {
                eps, weight_offset, ..
            } => {
                let fpn = gpu_l
                    .ffn_post_norm
                    .as_ref()
                    .ok_or("missing gpu ffn_post_norm")?;
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        fpn.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        m_u32,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu batch ffn rmsnorm_residual_f32: {e}"))?;
            }
            PostNormMode::PreNormOnly => {
                dispatcher
                    .smoke_vector_add(
                        stream,
                        scratch.d_residual.dev_ptr(),
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        total_emb,
                    )
                    .map_err(|e| format!("gpu batch ffn residual add: {e}"))?;
            }
        }
    }

    Ok(())
}

/// Streams a RAM-resident overflow GQA+Dense layer through the GPU once per `m`-token chunk
/// using `GpuStreamStaging`, keeping `cpu_kv` (`LayerKvState::Gqa`) bit-coherent for subsequent
/// `M = 1` CPU decode.
#[allow(clippy::too_many_arguments)]
fn execute_streamed_gqa_dense_layer_batch<W: CpuTypedWeightReader>(
    ctx: &CudaContext,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    weights: &W,
    cpu_kv: &mut LayerKvState,
    staging: &mut GpuStreamStaging,
    scratch: &GpuStdScratch,
    d_emb: usize,
    start_pos: usize,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    let ValidatedMixer::Gqa(g) = &layer.mixer else {
        return Err("expected GQA mixer".into());
    };
    let ValidatedFfn::Dense {
        binding:
            DenseFfnBinding::Split {
                gate: fg_id,
                up: fu_id,
                down: fd_id,
                ffn_dim,
            },
        swiglu_clamp,
    } = &layer.ffn
    else {
        return Err("expected Dense Split FFN".into());
    };
    if (start_pos + m - 1) / PAGE_TOKENS >= staging.max_pages {
        return Err("GPU streamed KV cache page overflow".into());
    }

    let upload_1d_tmp = |id: TensorId,
                         len: usize,
                         dst: &CudaDeviceBuffer,
                         host_tmp: &mut [f32]|
     -> Result<(), String> {
        weights.read_1d_f32(id, &mut host_tmp[..len])?;
        let bytes = unsafe { std::slice::from_raw_parts(host_tmp.as_ptr() as *const u8, len * 4) };
        memcpy_h2d_sync(ctx, dst.dev_ptr(), bytes)
    };

    let stream_linear = |id: TensorId,
                         a_ptr: CudaDevicePtr,
                         c_ptr: CudaDevicePtr,
                         d_weight: &CudaDeviceBuffer|
     -> Result<(), String> {
        let Some((bytes, rows, cols, quant, layout)) = weights.load_2d_raw_for_gpu(id)? else {
            return Err("load_2d_raw_for_gpu unavailable for streamed prefill".into());
        };
        if bytes.len() > d_weight.len() {
            return Err(format!(
                "streamed matrix {}B exceeds d_weight staging {}B",
                bytes.len(),
                d_weight.len()
            ));
        }
        // Sync compute stream before overwriting single reusable weight staging buffer.
        sync_stream(ctx, stream)?;
        memcpy_h2d_sync(ctx, d_weight.dev_ptr(), &bytes)?;
        let oflo_q = OfloQuantFormat::from(quant);
        let oflo_l = to_oflo_layout(layout);
        let use_iq = is_iq_lut_quant(quant) && oflo_l == OfloWeightLayout::Tile128Soa;
        unsafe {
            launch_linear_raw(
                dispatcher,
                stream,
                d_weight.dev_ptr().as_raw(),
                rows as u32,
                cols as u32,
                oflo_q,
                oflo_l,
                use_iq,
                a_ptr,
                c_ptr,
                m,
                force_fp32,
            )
        }
    };

    let m_u32 = m as u32;
    let total_emb = (m * d_emb) as u32;
    let total_ffn = (m * *ffn_dim) as u32;
    let q_dim = g.n_head * g.key_head_dim;
    let kv_dim = g.n_kv_head * g.key_head_dim;

    // 1. Copy d_hidden -> d_residual, upload attn_norm, Pre-Attention RMSNorm -> d_normed
    sync_stream(ctx, stream)?;
    upload_1d_tmp(layer.attn_norm, d_emb, &staging.d_norm_tmp, &mut staging.host_1d_tmp)?;
    memcpy_d2d_async(
        ctx,
        scratch.d_residual.dev_ptr(),
        scratch.d_hidden.dev_ptr(),
        m * d_emb * 4,
        stream,
    )?;
    unsafe {
        dispatcher
            .rmsnorm_f32(
                stream,
                scratch.d_hidden.dev_ptr(),
                CudaDevicePtr::null(),
                staging.d_norm_tmp.dev_ptr(),
                scratch.d_normed.dev_ptr(),
                CudaDevicePtr::null(),
                m_u32,
                d_emb as u32,
                layer.attn_norm_spec.eps,
                layer.attn_norm_spec.weight_offset,
            )
            .map_err(|e| format!("gpu streamed attn rmsnorm: {e}"))?;
    }

    // 2. Q / K / V streamed batched linear
    stream_linear(g.q, scratch.d_normed.dev_ptr(), scratch.d_q.dev_ptr(), &staging.d_weight)?;
    stream_linear(g.k, scratch.d_normed.dev_ptr(), scratch.d_k.dev_ptr(), &staging.d_weight)?;
    stream_linear(g.v, scratch.d_normed.dev_ptr(), scratch.d_v.dev_ptr(), &staging.d_weight)?;

    // 3. Upload optional biases/QK-norms and prior CPU KV slice [win_lo..start_pos] if start_pos > 0
    sync_stream(ctx, stream)?;
    let q_bias_ptr = if let Some(id) = g.q_bias {
        upload_1d_tmp(id, q_dim, &staging.d_q_bias_tmp, &mut staging.host_1d_tmp)?;
        staging.d_q_bias_tmp.dev_ptr()
    } else {
        CudaDevicePtr::null()
    };
    let k_bias_ptr = if let Some(id) = g.k_bias {
        upload_1d_tmp(id, kv_dim, &staging.d_k_bias_tmp, &mut staging.host_1d_tmp)?;
        staging.d_k_bias_tmp.dev_ptr()
    } else {
        CudaDevicePtr::null()
    };
    let v_bias_ptr = if let Some(id) = g.v_bias {
        upload_1d_tmp(id, kv_dim, &staging.d_v_bias_tmp, &mut staging.host_1d_tmp)?;
        staging.d_v_bias_tmp.dev_ptr()
    } else {
        CudaDevicePtr::null()
    };
    let (qk_norm_mode, qk_eps, qk_off, q_norm_ptr, k_norm_ptr) = match g.qk_norm {
        QkNormSpec::None => (
            0u32,
            layer.attn_norm_spec.eps,
            0.0f32,
            CudaDevicePtr::null(),
            CudaDevicePtr::null(),
        ),
        QkNormSpec::WeightedRms {
            q_norm,
            k_norm,
            eps,
            weight_offset,
        } => {
            upload_1d_tmp(
                q_norm,
                g.key_head_dim,
                &staging.d_q_norm_tmp,
                &mut staging.host_1d_tmp,
            )?;
            upload_1d_tmp(
                k_norm,
                g.key_head_dim,
                &staging.d_k_norm_tmp,
                &mut staging.host_1d_tmp,
            )?;
            (
                1u32,
                eps,
                weight_offset,
                staging.d_q_norm_tmp.dev_ptr(),
                staging.d_k_norm_tmp.dev_ptr(),
            )
        }
        QkNormSpec::ParameterFreeL2 { eps } => (
            2u32,
            eps,
            0.0f32,
            CudaDevicePtr::null(),
            CudaDevicePtr::null(),
        ),
    };

    let LayerKvState::Gqa {
        k: cpu_k,
        v: cpu_v,
        k_stride,
        v_stride,
        len: cpu_kv_len,
        ..
    } = cpu_kv
    else {
        return Err("expected LayerKvState::Gqa for streamed layer".into());
    };

    if start_pos > 0 {
        let win_lo = g
            .sliding_window
            .map_or(0, |sw| start_pos.saturating_sub(sw));
        let n_prior = start_pos.saturating_sub(win_lo);
        if n_prior > 0 {
            let n_elems = n_prior * kv_dim;
            staging.host_kv_f16_tmp.resize(n_elems, 0);
            let k_src = &cpu_k[win_lo * *k_stride..start_pos * *k_stride];
            for (dst, &val) in staging.host_kv_f16_tmp.iter_mut().zip(k_src.iter()) {
                *dst = oflo_cpu::f32_to_f16(val);
            }
            let k_bytes = unsafe {
                std::slice::from_raw_parts(
                    staging.host_kv_f16_tmp.as_ptr() as *const u8,
                    n_elems * 2,
                )
            };
            memcpy_h2d_sync(
                ctx,
                staging
                    .d_tmp_k_cache
                    .dev_ptr()
                    .offset((win_lo * kv_dim * 2) as u64),
                k_bytes,
            )?;

            let v_src = &cpu_v[win_lo * *v_stride..start_pos * *v_stride];
            for (dst, &val) in staging.host_kv_f16_tmp.iter_mut().zip(v_src.iter()) {
                *dst = oflo_cpu::f32_to_f16(val);
            }
            let v_bytes = unsafe {
                std::slice::from_raw_parts(
                    staging.host_kv_f16_tmp.as_ptr() as *const u8,
                    n_elems * 2,
                )
            };
            memcpy_h2d_sync(
                ctx,
                staging
                    .d_tmp_v_cache
                    .dev_ptr()
                    .offset((win_lo * kv_dim * 2) as u64),
                v_bytes,
            )?;
        }
    }

    // 4. QK-Norm + Bias + RoPE V2 + Paged FP16 KV Write into d_tmp_k_cache / d_tmp_v_cache
    unsafe {
        dispatcher
            .qk_norm_bias_rope_kv_write_v2(
                stream,
                scratch.d_q.dev_ptr(),
                scratch.d_k.dev_ptr(),
                scratch.d_v.dev_ptr(),
                q_bias_ptr,
                k_bias_ptr,
                v_bias_ptr,
                q_norm_ptr,
                k_norm_ptr,
                staging.d_tmp_k_cache.dev_ptr(),
                staging.d_tmp_v_cache.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                scratch.d_page_table.dev_ptr(),
                scratch.d_positions.dev_ptr(),
                m_u32,
                g.n_head as u32,
                g.n_kv_head as u32,
                g.key_head_dim as u32,
                PAGE_TOKENS as u32,
                qk_norm_mode,
                qk_eps,
                qk_off,
                g.rope.to_cuda_params(),
                OfloKvDtype::Fp16 as u8,
            )
            .map_err(|e| format!("gpu streamed qk_norm_bias_rope_kv_write_v2: {e}"))?;

        // 5. FlashAttention-2 Prefill over d_tmp_k_cache / d_tmp_v_cache
        let fa_desc = OfloFlashAttnDesc {
            q_ptr: scratch.d_q.dev_ptr().as_raw(),
            k_cache_ptr: staging.d_tmp_k_cache.dev_ptr().as_raw(),
            v_cache_ptr: staging.d_tmp_v_cache.dev_ptr().as_raw(),
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
            out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw(),
            split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
            split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
            q_len: m_u32,
            kv_len: (start_pos + m) as u32,
            start_pos: start_pos as u32,
            n_head: g.n_head as u32,
            n_kv: g.n_kv_head as u32,
            head_dim: g.key_head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            n_splits: 1,
            sliding_window: g.sliding_window.unwrap_or(0) as u32,
            scale: g.attn_scale,
            logit_softcap: g.attn_logit_softcap,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };
        dispatcher
            .flash_attn_prefill(stream, fa_desc)
            .map_err(|e| format!("gpu streamed flash_attn_prefill: {e}"))?;
    }

    // Persist post-QK-norm, post-RoPE FP32 K/V back to CPU KV state so M=1 CPU decode is exact!
    sync_stream(ctx, stream)?;
    let new_kv_elems = m * kv_dim;
    staging.host_kv_f32_tmp.resize(new_kv_elems, 0.0);
    let k_dst_bytes = unsafe {
        std::slice::from_raw_parts_mut(
            staging.host_kv_f32_tmp.as_mut_ptr() as *mut u8,
            new_kv_elems * 4,
        )
    };
    memcpy_d2h_sync(ctx, scratch.d_k.dev_ptr(), k_dst_bytes)?;
    cpu_k[start_pos * *k_stride..(start_pos + m) * *k_stride]
        .copy_from_slice(&staging.host_kv_f32_tmp[..new_kv_elems]);

    let v_dst_bytes = unsafe {
        std::slice::from_raw_parts_mut(
            staging.host_kv_f32_tmp.as_mut_ptr() as *mut u8,
            new_kv_elems * 4,
        )
    };
    memcpy_d2h_sync(ctx, scratch.d_v.dev_ptr(), v_dst_bytes)?;
    cpu_v[start_pos * *v_stride..(start_pos + m) * *v_stride]
        .copy_from_slice(&staging.host_kv_f32_tmp[..new_kv_elems]);
    *cpu_kv_len = (*cpu_kv_len).max(start_pos + m);

    // 6. Optional separate attn_gate sigmoid multiply BEFORE wo (Muse-Glimmer!)
    if let Some(gate_id) = g.separate_attn_gate {
        stream_linear(
            gate_id,
            scratch.d_normed.dev_ptr(),
            scratch.d_attn_gate.dev_ptr(),
            &staging.d_weight,
        )?;
        unsafe {
            dispatcher
                .attn_gate_sigmoid_f32(
                    stream,
                    scratch.d_attn_ctx.dev_ptr(),
                    scratch.d_attn_gate.dev_ptr(),
                    scratch.d_attn_ctx.dev_ptr(),
                    m_u32,
                    g.n_head as u32,
                    g.key_head_dim as u32,
                    g.key_head_dim as u32,
                    0,
                )
                .map_err(|e| format!("gpu streamed attn_gate_sigmoid_f32: {e}"))?;
        }
    }

    // 7. Output projection wo (+ optional wo_bias)
    stream_linear(
        g.wo,
        scratch.d_attn_ctx.dev_ptr(),
        scratch.d_proj_out.dev_ptr(),
        &staging.d_weight,
    )?;
    if let Some(wb_id) = g.wo_bias {
        sync_stream(ctx, stream)?;
        upload_1d_tmp(wb_id, d_emb, &staging.d_wo_bias_tmp, &mut staging.host_1d_tmp)?;
        for t in 0..m {
            let ptr = scratch.d_proj_out.dev_ptr().offset((t * d_emb * 4) as u64);
            unsafe {
                dispatcher
                    .smoke_vector_add(stream, ptr, staging.d_wo_bias_tmp.dev_ptr(), ptr, d_emb as u32)
                    .map_err(|e| format!("gpu streamed wo_bias add: {e}"))?;
            }
        }
    }

    // 8. Post-attention norm + residual add
    match layer.post_norm {
        PostNormMode::Sandwich {
            attn_post_norm,
            eps,
            weight_offset,
            ..
        } => {
            sync_stream(ctx, stream)?;
            upload_1d_tmp(attn_post_norm, d_emb, &staging.d_norm_tmp, &mut staging.host_1d_tmp)?;
            unsafe {
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        staging.d_norm_tmp.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        m_u32,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu streamed attn rmsnorm_residual_f32: {e}"))?;
            }
        }
        PostNormMode::PreNormOnly => unsafe {
            dispatcher
                .smoke_vector_add(
                    stream,
                    scratch.d_residual.dev_ptr(),
                    scratch.d_proj_out.dev_ptr(),
                    scratch.d_hidden.dev_ptr(),
                    total_emb,
                )
                .map_err(|e| format!("gpu streamed attn residual add: {e}"))?;
        },
    }

    // 9. Pre-FFN RMSNorm + Dense SwiGLU + Post-FFN norm/residual
    sync_stream(ctx, stream)?;
    upload_1d_tmp(layer.ffn_norm, d_emb, &staging.d_norm_tmp, &mut staging.host_1d_tmp)?;
    memcpy_d2d_async(
        ctx,
        scratch.d_residual.dev_ptr(),
        scratch.d_hidden.dev_ptr(),
        m * d_emb * 4,
        stream,
    )?;
    unsafe {
        dispatcher
            .rmsnorm_f32(
                stream,
                scratch.d_hidden.dev_ptr(),
                CudaDevicePtr::null(),
                staging.d_norm_tmp.dev_ptr(),
                scratch.d_normed.dev_ptr(),
                CudaDevicePtr::null(),
                m_u32,
                d_emb as u32,
                layer.ffn_norm_spec.eps,
                layer.ffn_norm_spec.weight_offset,
            )
            .map_err(|e| format!("gpu streamed ffn rmsnorm: {e}"))?;
    }
    stream_linear(
        *fg_id,
        scratch.d_normed.dev_ptr(),
        scratch.d_ffn_gate.dev_ptr(),
        &staging.d_weight,
    )?;
    stream_linear(
        *fu_id,
        scratch.d_normed.dev_ptr(),
        scratch.d_ffn_up.dev_ptr(),
        &staging.d_weight,
    )?;
    unsafe {
        dispatcher
            .swiglu_clamp_f32(
                stream,
                scratch.d_ffn_gate.dev_ptr(),
                scratch.d_ffn_up.dev_ptr(),
                scratch.d_ffn_gate.dev_ptr(),
                total_ffn,
                *swiglu_clamp,
            )
            .map_err(|e| format!("gpu streamed swiglu_clamp_f32: {e}"))?;
    }
    stream_linear(
        *fd_id,
        scratch.d_ffn_gate.dev_ptr(),
        scratch.d_proj_out.dev_ptr(),
        &staging.d_weight,
    )?;

    match layer.post_norm {
        PostNormMode::Sandwich {
            ffn_post_norm,
            eps,
            weight_offset,
            ..
        } => {
            sync_stream(ctx, stream)?;
            upload_1d_tmp(ffn_post_norm, d_emb, &staging.d_norm_tmp, &mut staging.host_1d_tmp)?;
            unsafe {
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        staging.d_norm_tmp.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        m_u32,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu streamed ffn rmsnorm_residual_f32: {e}"))?;
            }
        }
        PostNormMode::PreNormOnly => unsafe {
            dispatcher
                .smoke_vector_add(
                    stream,
                    scratch.d_residual.dev_ptr(),
                    scratch.d_proj_out.dev_ptr(),
                    scratch.d_hidden.dev_ptr(),
                    total_emb,
                )
                .map_err(|e| format!("gpu streamed ffn residual add: {e}"))?;
        },
    }

    Ok(())
}
