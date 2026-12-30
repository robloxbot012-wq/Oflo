// Oflo v8 Common Kernels: Fused RMSNorm, QK-Norm + RoPE + Paged KV Write, SwiGLU,
// Qwen4 Hyper-Connections (count=4), and Quantized Token Embedding Lookup.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ float block_reduce_sum_f32(float val) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    __shared__ float total;
    if (threadIdx.x == 0) total = val;
    __syncthreads();
    return total;
}

__device__ __forceinline__ void store_kv_elem(
    void* kv_pool,
    size_t elem_offset,
    uint8_t kv_dtype,
    float val,
    float inv_scale) {
    switch (kv_dtype) {
        case OFLO_KV_FP16:
            reinterpret_cast<uint16_t*>(kv_pool)[elem_offset] = f32_to_fp16_bits(val);
            break;
        case OFLO_KV_BF16:
            reinterpret_cast<uint16_t*>(kv_pool)[elem_offset] = f32_to_bf16_bits(val);
            break;
        case OFLO_KV_FP8_E4M3:
            reinterpret_cast<uint8_t*>(kv_pool)[elem_offset] = f32_to_fp8_e4m3(val * inv_scale);
            break;
        case OFLO_KV_Q8_0: {
            int32_t q = __float2int_rn(val * inv_scale);
            q = max(-127, min(127, q));
            reinterpret_cast<int8_t*>(kv_pool)[elem_offset] = static_cast<int8_t>(q);
            break;
        }
        default:
            break;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Fused Residual-Add + RMSNorm (FP32 accumulation, optional weight_offset)
// Grid: (batch_tokens), Block: (min(1024, next_pow2(hidden_dim)))
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ residual_in, // nullable
    const float* __restrict__ weight,      // nullable (if null, weight = 1.0)
    float* __restrict__ out,
    float* __restrict__ residual_out,      // nullable (writes x + residual_in if non-null)
    uint32_t batch_tokens,
    uint32_t hidden_dim,
    float eps,
    float weight_offset) {
    const uint32_t tok = blockIdx.x;
    if (tok >= batch_tokens) return;

    const size_t row_off = static_cast<size_t>(tok) * hidden_dim;
    float sum_sq = 0.0f;

    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = x[row_off + i];
        if (residual_in != nullptr) {
            v += residual_in[row_off + i];
            if (residual_out != nullptr) {
                residual_out[row_off + i] = v;
            }
        }
        sum_sq = fmaf(v, v, sum_sq);
    }

    float mean_sq = block_reduce_sum_f32(sum_sq) / static_cast<float>(hidden_dim);
    float inv_rms = rsqrtf(mean_sq + eps);

    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = (residual_in != nullptr)
            ? ((residual_out != nullptr) ? residual_out[row_off + i] : (x[row_off + i] + residual_in[row_off + i]))
            : x[row_off + i];
        float w = (weight != nullptr) ? (weight[i] + weight_offset) : 1.0f;
        out[row_off + i] = v * inv_rms * w;
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Per-Head QK-RMSNorm + RoPE (NeoX/Normal/M-RoPE/YaRN) + Paged KV Write
// Grid: (batch_tokens, n_head + n_kv), Block: (head_dim <= 256)
//   blockIdx.y < n_head      -> Q head (normalizes Q in-place + applies RoPE)
//   blockIdx.y >= n_head     -> KV head (normalizes K + RoPE, quantizes & writes K/V to page pool)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_qk_rmsnorm_rope_kv_write(
    float* __restrict__ q,                    // [batch, n_head, head_dim]
    float* __restrict__ k,                    // [batch, n_kv, head_dim]
    const float* __restrict__ v,              // [batch, n_kv, head_dim] (nullable if only RoPE)
    const float* __restrict__ q_norm_weight,  // [head_dim] nullable
    const float* __restrict__ k_norm_weight,  // [head_dim] nullable
    void* __restrict__ k_cache_pool,          // Paged K pool [num_pages, page_tokens, n_kv, head_dim]
    void* __restrict__ v_cache_pool,          // Paged V pool [num_pages, page_tokens, n_kv, head_dim]
    uint16_t* __restrict__ k_scales_pool,     // [num_pages, page_tokens, n_kv] FP16 scales (nullable)
    uint16_t* __restrict__ v_scales_pool,     // [num_pages, page_tokens, n_kv] FP16 scales (nullable)
    const uint32_t* __restrict__ page_table,  // [max_pages] physical page IDs
    const uint32_t* __restrict__ positions,   // [batch] token positions
    uint32_t batch_tokens,
    uint32_t n_head,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t page_tokens,
    float rms_eps,
    float norm_weight_offset,
    float rope_theta,
    float rope_freq_scale,
    float yarn_mscale,
    uint8_t rope_mode,
    uint8_t kv_dtype) {
    const uint32_t tok = blockIdx.x;
    const uint32_t hy  = blockIdx.y;
    const uint32_t d   = threadIdx.x;
    if (tok >= batch_tokens || d >= head_dim) return;

    const bool is_q = (hy < n_head);
    const uint32_t h = is_q ? hy : (hy - n_head);
    if (!is_q && h >= n_kv) return;

    __shared__ float s_vec[256];
    float* target = is_q
        ? (q + (static_cast<size_t>(tok) * n_head + h) * head_dim)
        : (k + (static_cast<size_t>(tok) * n_kv   + h) * head_dim);
    const float* nw = is_q ? q_norm_weight : k_norm_weight;

    float val = target[d];

    // Optional per-head RMSNorm (used by Qwen3 / Qwen4)
    if (nw != nullptr) {
        float sum_sq = block_reduce_sum_f32(val * val);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + rms_eps);
        val = val * inv_rms * (nw[d] + norm_weight_offset);
    }
    s_vec[d] = val;
    __syncthreads();

    // RoPE on [0..rope_dim)
    float out_val = val;
    if (d < rope_dim) {
        const float pos = static_cast<float>(positions[tok]) * rope_freq_scale;
        const uint32_t half_r = rope_dim >> 1;
        uint32_t pair_idx = 0;
        bool is_second = false;
        float x0 = 0.0f, x1 = 0.0f;

        if (rope_mode == OFLO_ROPE_NORMAL) {
            pair_idx  = d >> 1;
            is_second = (d & 1u) != 0u;
            x0 = s_vec[pair_idx * 2u + 0u];
            x1 = s_vec[pair_idx * 2u + 1u];
        } else {
            // NeoX / M-RoPE / YaRN half-split pairing: (i, i + rope_dim / 2)
            pair_idx  = (d < half_r) ? d : (d - half_r);
            is_second = (d >= half_r);
            x0 = s_vec[pair_idx];
            x1 = s_vec[pair_idx + half_r];
        }

        float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair_idx) / static_cast<float>(rope_dim));
        float angle = pos * inv_freq;
        float s_ang, c_ang;
        sincosf(angle, &s_ang, &c_ang);
        float ms = (rope_mode == OFLO_ROPE_YARN && yarn_mscale > 0.0f) ? yarn_mscale : 1.0f;
        out_val = is_second ? ((x0 * s_ang + x1 * c_ang) * ms) : ((x0 * c_ang - x1 * s_ang) * ms);
    }

    target[d] = out_val;

    // Paged KV cache write (when K/V pool provided)
    if (!is_q && k_cache_pool != nullptr && v_cache_pool != nullptr && page_table != nullptr && v != nullptr) {
        const uint32_t pos_u = positions[tok];
        const uint32_t logical_page = pos_u / page_tokens;
        const uint32_t slot_in_page = pos_u % page_tokens;
        const uint32_t phys_page = page_table[logical_page];
        const size_t head_slot_idx =
            (static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv + h;
        const size_t elem_off = head_slot_idx * head_dim + d;

        float v_val = v[(static_cast<size_t>(tok) * n_kv + h) * head_dim + d];

        float k_inv_scale = 1.0f;
        float v_inv_scale = 1.0f;
        if (kv_dtype == OFLO_KV_FP8_E4M3 || kv_dtype == OFLO_KV_Q8_0) {
            const float max_q = (kv_dtype == OFLO_KV_FP8_E4M3) ? 448.0f : 127.0f;
            __shared__ float s_kmax[32];
            __shared__ float s_vmax[32];
            float km = warp_reduce_max(fabsf(out_val));
            float vm = warp_reduce_max(fabsf(v_val));
            if ((threadIdx.x & 31) == 0) {
                s_kmax[threadIdx.x >> 5] = km;
                s_vmax[threadIdx.x >> 5] = vm;
            }
            __syncthreads();
            int nwarps = (blockDim.x + 31) >> 5;
            if (threadIdx.x < 32) {
                float ktot = (threadIdx.x < nwarps) ? s_kmax[threadIdx.x] : 0.0f;
                float vtot = (threadIdx.x < nwarps) ? s_vmax[threadIdx.x] : 0.0f;
                ktot = warp_reduce_max(ktot);
                vtot = warp_reduce_max(vtot);
                if (threadIdx.x == 0) {
                    float ks = fmaxf(ktot / max_q, 1e-8f);
                    float vs = fmaxf(vtot / max_q, 1e-8f);
                    s_kmax[0] = ks;
                    s_vmax[0] = vs;
                    if (k_scales_pool != nullptr) k_scales_pool[head_slot_idx] = f32_to_fp16_bits(ks);
                    if (v_scales_pool != nullptr) v_scales_pool[head_slot_idx] = f32_to_fp16_bits(vs);
                }
            }
            __syncthreads();
            k_inv_scale = 1.0f / s_kmax[0];
            v_inv_scale = 1.0f / s_vmax[0];
        }

        store_kv_elem(k_cache_pool, elem_off, kv_dtype, out_val, k_inv_scale);
        store_kv_elem(v_cache_pool, elem_off, kv_dtype, v_val, v_inv_scale);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused SwiGLU Activation: out[i] = silu(gate[i]) * up[i]
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t total_elems) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float g = gate[idx];
    float silu_g = g / (1.0f + expf(-g));
    out[idx] = silu_g * up[idx];
}

// ---------------------------------------------------------------------------
// 4. Qwen4 Hyper-Connections (count = C, e.g. 4):
//    Fused pre-layer stream mix:
//      layer_in[t, d]       = sum_{c=0..C-1} alpha_pre[t, c] * streams[t, c, d]
//      streams_res[t, c, d] = sum_{k=0..C-1} h_res[t, c, k] * streams[t, k, d]
//    Post-layer update:
//      streams_out[t, c, d] = streams_res[t, c, d] + alpha_post[t, c] * layer_out[t, d]
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_hc_pre_mix_f32(
    const float* __restrict__ streams_in,  // [M, C, d_model]
    const float* __restrict__ alpha_pre,   // [M, C]
    const float* __restrict__ h_res,       // [M, C, C]
    float* __restrict__ layer_in_out,      // [M, d_model]
    float* __restrict__ streams_res_out,   // [M, C, d_model]
    uint32_t batch_tokens,
    uint32_t hc_count,
    uint32_t d_model) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= batch_tokens || d >= d_model) return;

    float vals[8]; // Supports hc_count <= 8 (Qwen4 uses 4)
    const uint32_t C = (hc_count <= 8u) ? hc_count : 8u;
    const size_t base_s = static_cast<size_t>(t) * C * d_model;
    float in_acc = 0.0f;

    for (uint32_t c = 0; c < C; ++c) {
        float sv = streams_in[base_s + static_cast<size_t>(c) * d_model + d];
        vals[c] = sv;
        in_acc = fmaf(alpha_pre[t * C + c], sv, in_acc);
    }
    layer_in_out[static_cast<size_t>(t) * d_model + d] = in_acc;

    const float* hmat = h_res + static_cast<size_t>(t) * C * C;
    for (uint32_t c = 0; c < C; ++c) {
        float racc = 0.0f;
        for (uint32_t k = 0; k < C; ++k) {
            racc = fmaf(hmat[c * C + k], vals[k], racc);
        }
        streams_res_out[base_s + static_cast<size_t>(c) * d_model + d] = racc;
    }
}

extern "C" __global__ void oflo_hc_post_merge_f32(
    const float* __restrict__ streams_res, // [M, C, d_model]
    const float* __restrict__ layer_out,   // [M, d_model]
    const float* __restrict__ alpha_post,  // [M, C]
    float* __restrict__ streams_out,       // [M, C, d_model]
    uint32_t batch_tokens,
    uint32_t hc_count,
    uint32_t d_model) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= batch_tokens || d >= d_model) return;

    const float lo = layer_out[static_cast<size_t>(t) * d_model + d];
    const size_t base_s = static_cast<size_t>(t) * hc_count * d_model;
    for (uint32_t c = 0; c < hc_count; ++c) {
        float sr = streams_res[base_s + static_cast<size_t>(c) * d_model + d];
        streams_out[base_s + static_cast<size_t>(c) * d_model + d] =
            fmaf(alpha_post[t * hc_count + c], lo, sr);
    }
}

// ---------------------------------------------------------------------------
// 5. Quantized Token Embedding Gather (supports ALL 18 GGUF/Tile128 formats)
// Grid: (batch_tokens, ceil(d_model / 256)), Block: (8) — 1 thread per 32-elem sub-block
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_embed_lookup_f32(
    const void* __restrict__ embed_weights,
    const uint32_t* __restrict__ token_ids,
    float* __restrict__ out,
    uint32_t batch_tokens,
    uint32_t d_model,
    uint16_t quant_format,
    uint8_t weight_layout) {
    const uint32_t tok = blockIdx.x;
    const uint32_t k_sub32 = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= batch_tokens || k_sub32 * 32u >= d_model) return;

    const uint32_t tid = token_ids[tok];
    float vals[32];
    load_dequant_sub32(embed_weights, tid, k_sub32, d_model, quant_format, weight_layout, vals);

    float* dst = out + static_cast<size_t>(tok) * d_model + k_sub32 * 32u;
    const uint32_t rem = min(32u, d_model - k_sub32 * 32u);
    for (uint32_t i = 0; i < rem; ++i) {
        dst[i] = vals[i];
    }
}

// ---------------------------------------------------------------------------
// 6. Lightweight Smoke Test Kernel (Verifies nvcuda.dll + AOT fatbin launch)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_smoke_vector_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}
