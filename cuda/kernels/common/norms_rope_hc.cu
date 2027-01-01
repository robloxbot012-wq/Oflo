// Oflo v8 Common Kernels: Blackwell Warp-Cooperative Fused RMSNorm, QK-Norm + Partial IMRoPE +
// Paged KV Scatter Write, SwiGLU, Qwen4 Branchwise Hyper-Connections (count=4), Gated Attention,
// and Quantized Token Embedding Lookup.
//
// Architectural Invariants:
// - Exact C ABI preserved on all existing entry points (`oflo_rmsnorm_f32`,
//   `oflo_qk_rmsnorm_rope_kv_write`, `oflo_swiglu_f32`, `oflo_hc_pre_mix_f32`,
//   `oflo_hc_post_merge_f32`, `oflo_embed_lookup_f32`, `oflo_smoke_vector_add_f32`).
// - Additive Qwen4 GPU-resident mega-kernels (`oflo_hc_post_merge_branchwise_rmsnorm_f32`,
//   `oflo_hc_down_inject_act_f32`, `oflo_hc_up_merge_f32`,
//   `oflo_qwen4_qk_rmsnorm_rope_kv_write_f32`, `oflo_attn_gate_sigmoid_f32`) eliminate host
//   and global-memory round-trips across all 40 layers.
// - 128-bit `float4` (`LDG.E.128` / `STG.E.128`) vectorized memory paths with warp-uniform
//   alignment guards and scalar tails, single-barrier broadcast warp reductions, zero-SMEM
//   warp-shuffle partial IMRoPE (`rope_dim <= 128`), `STACK:0 LOCAL:0`, 0 `tcgen05`/TMEM.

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

__device__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ bool is_aligned_8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

__device__ __forceinline__ bool is_aligned_4(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// High-precision (~47-bit) inline log2(double) with zero libdevice/stack overhead.
__device__ __forceinline__ double fast_log2_f64(double x) {
    uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    int32_t exp = static_cast<int32_t>((bits >> 52) & 0x7FFu) - 1023;
    bits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m = __longlong_as_double(static_cast<long long>(bits));
    if (m >= 1.4142135623730951) {
        m *= 0.5;
        exp += 1;
    }
    double t  = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double p  = 1.0 / 15.0;
    p = fma(p, t2, 1.0 / 13.0);
    p = fma(p, t2, 1.0 / 11.0);
    p = fma(p, t2, 1.0 / 9.0);
    p = fma(p, t2, 1.0 / 7.0);
    p = fma(p, t2, 1.0 / 5.0);
    p = fma(p, t2, 1.0 / 3.0);
    p = fma(p, t2, 1.0);
    double ln_m = 2.0 * t * p;
    return static_cast<double>(exp) + ln_m * 1.44269504088896340736;
}

// High-precision (~42-bit) inline exp2(double) with zero libdevice/stack overhead.
__device__ __forceinline__ double fast_exp2_f64(double x) {
    double n = rint(x);
    int64_t ni = static_cast<int64_t>(n);
    if (ni < -1021) return 0.0;
    if (ni >  1020) ni = 1020;
    double u = (x - n) * 0.69314718055994530942;
    double p = 1.0 / 3628800.0;
    p = fma(p, u, 1.0 / 362880.0);
    p = fma(p, u, 1.0 / 40320.0);
    p = fma(p, u, 1.0 / 5040.0);
    p = fma(p, u, 1.0 / 720.0);
    p = fma(p, u, 1.0 / 120.0);
    p = fma(p, u, 1.0 / 24.0);
    p = fma(p, u, 1.0 / 6.0);
    p = fma(p, u, 0.5);
    p = fma(p, u, 1.0);
    p = fma(p, u, 1.0);
    int64_t pbits = __double_as_longlong(p) + (ni << 52);
    return __longlong_as_double(pbits);
}

// Exact long-context RoPE sin/cos (matches FP64 CPU reference to <= 1e-6 even at pos >= 32768!).
// Performs 42-bit inv_freq + exact 53-bit modulo-2pi range reduction into [-pi, pi], then fast MUFU sincosf.
__device__ __forceinline__ void rope_sincos_exact(
    double pos_d,
    double log2_step_d,
    uint32_t pair_idx,
    float ms,
    float& sa,
    float& ca) {
    double inv_freq = (pair_idx == 0u) ? 1.0 : fast_exp2_f64(static_cast<double>(pair_idx) * log2_step_d);
    double angle = pos_d * inv_freq;
    double k = rint(angle * 0.15915494309189533577);
    float ang_red = static_cast<float>(fma(-k, 6.28318530717958647693, angle));
    sincosf(ang_red, &sa, &ca);
    sa *= ms;
    ca *= ms;
}

__device__ __forceinline__ float sum_sq_f4(float4 v, float acc) {
    acc = fmaf(v.x, v.x, acc);
    acc = fmaf(v.y, v.y, acc);
    acc = fmaf(v.z, v.z, acc);
    acc = fmaf(v.w, v.w, acc);
    return acc;
}

__device__ __forceinline__ float4 add_f4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 fma_s_f4(float s, float4 a, float4 b) {
    return make_float4(
        fmaf(s, a.x, b.x),
        fmaf(s, a.y, b.y),
        fmaf(s, a.z, b.z),
        fmaf(s, a.w, b.w));
}

__device__ __forceinline__ float4 scale_f4(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__device__ __forceinline__ float4 scale_w_f4(float4 v, float inv_rms, float4 w, float w_off) {
    return make_float4(
        (v.x * inv_rms) * (w.x + w_off),
        (v.y * inv_rms) * (w.y + w_off),
        (v.z * inv_rms) * (w.z + w_off),
        (v.w * inv_rms) * (w.w + w_off));
}

// Single-barrier broadcast CTA sum reduction.
// When blockDim.x <= 32 (single warp): 0 SMEM, 0 __syncthreads().
// When blockDim.x is a multiple of 32: 1 __syncthreads() (every warp computes the exact same
// butterfly reduction over smem[0..nwarps-1], eliminating the 2nd broadcast barrier).
// Caller must NOT immediately overwrite `smem` in the same kernel without an intervening sync.
__device__ __forceinline__ float block_reduce_sum_1sync(float val, float* __restrict__ smem) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t wid    = threadIdx.x >> 5;
    const uint32_t nwarps = (blockDim.x + 31u) >> 5;

    if ((blockDim.x & 31u) == 0u) {
        val = warp_reduce_sum(val);
        if (nwarps == 1u) {
            return val;
        }
        if (lane == 0u) {
            smem[wid] = val;
        }
        __syncthreads();
        if (nwarps == 2u) {
            return smem[0] + smem[1];
        }
        float wv = (lane < nwarps) ? smem[lane] : 0.0f;
        return warp_reduce_sum(wv);
    } else {
        const uint32_t warp_base = wid << 5;
        const uint32_t active    = min(32u, blockDim.x - warp_base);
        const uint32_t mask      = (active == 32u) ? 0xFFFFFFFFu : ((1u << active) - 1u);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(mask, val, offset);
            if (lane + static_cast<uint32_t>(offset) < active) {
                val += other;
            }
        }
        if (lane == 0u) {
            smem[wid] = val;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float tot = 0.0f;
            for (uint32_t w = 0u; w < nwarps; ++w) {
                tot += smem[w];
            }
            smem[0] = tot;
        }
        __syncthreads();
        return smem[0];
    }
}

// Single-barrier broadcast CTA dual abs-max reduction for quantized K/V cache write.
__device__ __forceinline__ void block_reduce_max2_1sync(
    float kval,
    float vval,
    float* __restrict__ s_kmax,
    float* __restrict__ s_vmax,
    float& out_kmax,
    float& out_vmax) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t wid    = threadIdx.x >> 5;
    const uint32_t nwarps = (blockDim.x + 31u) >> 5;

    if ((blockDim.x & 31u) == 0u) {
        kval = warp_reduce_max(kval);
        vval = warp_reduce_max(vval);
        if (nwarps == 1u) {
            out_kmax = kval;
            out_vmax = vval;
            return;
        }
        if (lane == 0u) {
            s_kmax[wid] = kval;
            s_vmax[wid] = vval;
        }
        __syncthreads();
        if (nwarps == 2u) {
            out_kmax = fmaxf(s_kmax[0], s_kmax[1]);
            out_vmax = fmaxf(s_vmax[0], s_vmax[1]);
            return;
        }
        float kw = (lane < nwarps) ? s_kmax[lane] : 0.0f;
        float vw = (lane < nwarps) ? s_vmax[lane] : 0.0f;
        out_kmax = warp_reduce_max(kw);
        out_vmax = warp_reduce_max(vw);
    } else {
        const uint32_t warp_base = wid << 5;
        const uint32_t active    = min(32u, blockDim.x - warp_base);
        const uint32_t mask      = (active == 32u) ? 0xFFFFFFFFu : ((1u << active) - 1u);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ok = __shfl_down_sync(mask, kval, offset);
            float ov = __shfl_down_sync(mask, vval, offset);
            if (lane + static_cast<uint32_t>(offset) < active) {
                kval = fmaxf(kval, ok);
                vval = fmaxf(vval, ov);
            }
        }
        if (lane == 0u) {
            s_kmax[wid] = kval;
            s_vmax[wid] = vval;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float kt = 0.0f, vt = 0.0f;
            for (uint32_t w = 0u; w < nwarps; ++w) {
                kt = fmaxf(kt, s_kmax[w]);
                vt = fmaxf(vt, s_vmax[w]);
            }
            s_kmax[0] = kt;
            s_vmax[0] = vt;
        }
        __syncthreads();
        out_kmax = s_kmax[0];
        out_vmax = s_vmax[0];
    }
}

__device__ __forceinline__ void paged_slot_indices(
    uint32_t pos_u,
    uint32_t page_tokens,
    uint32_t& logical_page,
    uint32_t& slot_in_page) {
    if ((page_tokens & (page_tokens - 1u)) == 0u) {
        uint32_t shift = static_cast<uint32_t>(__ffs(static_cast<int>(page_tokens)) - 1);
        logical_page = pos_u >> shift;
        slot_in_page = pos_u & (page_tokens - 1u);
    } else {
        logical_page = pos_u / page_tokens;
        slot_in_page = pos_u % page_tokens;
    }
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

// Vectorized 4-element paged KV scatter store:
// - FP16 / BF16: single 64-bit `uint2` (`STG.E.64`)
// - FP8  / Q8_0: single 32-bit `uint32_t` (`STG.E.32`)
// Falls back cleanly to scalar if pointer/offset is not naturally aligned.
__device__ __forceinline__ void store_kv_vec4(
    void* kv_pool,
    size_t elem_offset,
    uint8_t kv_dtype,
    float4 v,
    float inv_scale) {
    switch (kv_dtype) {
        case OFLO_KV_FP16: {
            uint16_t h0 = f32_to_fp16_bits(v.x);
            uint16_t h1 = f32_to_fp16_bits(v.y);
            uint16_t h2 = f32_to_fp16_bits(v.z);
            uint16_t h3 = f32_to_fp16_bits(v.w);
            uint16_t* dst = reinterpret_cast<uint16_t*>(kv_pool) + elem_offset;
            if (is_aligned_8(dst)) {
                uint2 pack;
                pack.x = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                pack.y = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
                *reinterpret_cast<uint2*>(dst) = pack;
            } else {
                dst[0] = h0; dst[1] = h1; dst[2] = h2; dst[3] = h3;
            }
            break;
        }
        case OFLO_KV_BF16: {
            uint16_t h0 = f32_to_bf16_bits(v.x);
            uint16_t h1 = f32_to_bf16_bits(v.y);
            uint16_t h2 = f32_to_bf16_bits(v.z);
            uint16_t h3 = f32_to_bf16_bits(v.w);
            uint16_t* dst = reinterpret_cast<uint16_t*>(kv_pool) + elem_offset;
            if (is_aligned_8(dst)) {
                uint2 pack;
                pack.x = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                pack.y = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
                *reinterpret_cast<uint2*>(dst) = pack;
            } else {
                dst[0] = h0; dst[1] = h1; dst[2] = h2; dst[3] = h3;
            }
            break;
        }
        case OFLO_KV_FP8_E4M3: {
            uint32_t b0 = f32_to_fp8_e4m3(v.x * inv_scale);
            uint32_t b1 = f32_to_fp8_e4m3(v.y * inv_scale);
            uint32_t b2 = f32_to_fp8_e4m3(v.z * inv_scale);
            uint32_t b3 = f32_to_fp8_e4m3(v.w * inv_scale);
            uint8_t* dst = reinterpret_cast<uint8_t*>(kv_pool) + elem_offset;
            if (is_aligned_4(dst)) {
                *reinterpret_cast<uint32_t*>(dst) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            } else {
                dst[0] = static_cast<uint8_t>(b0);
                dst[1] = static_cast<uint8_t>(b1);
                dst[2] = static_cast<uint8_t>(b2);
                dst[3] = static_cast<uint8_t>(b3);
            }
            break;
        }
        case OFLO_KV_Q8_0: {
            int32_t q0 = max(-127, min(127, __float2int_rn(v.x * inv_scale)));
            int32_t q1 = max(-127, min(127, __float2int_rn(v.y * inv_scale)));
            int32_t q2 = max(-127, min(127, __float2int_rn(v.z * inv_scale)));
            int32_t q3 = max(-127, min(127, __float2int_rn(v.w * inv_scale)));
            uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)));
            uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1)));
            uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2)));
            uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3)));
            int8_t* dst = reinterpret_cast<int8_t*>(kv_pool) + elem_offset;
            if (is_aligned_4(dst)) {
                *reinterpret_cast<uint32_t*>(dst) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            } else {
                dst[0] = static_cast<int8_t>(q0);
                dst[1] = static_cast<int8_t>(q1);
                dst[2] = static_cast<int8_t>(q2);
                dst[3] = static_cast<int8_t>(q3);
            }
            break;
        }
        default:
            break;
    }
}

// Warp-cooperative float4 QK-RMSNorm + Partial/Full RoPE + Paged KV Scatter Write core.
// Precondition: blockDim.x * 4 == head_dim, (head_dim & 3) == 0, (blockDim.x & 31) == 0,
//               (rope_dim & 3) == 0, and active pointers are 16-byte aligned.
// For Qwen4 (`head_dim=256, rope_dim=64`, blockDim.x=64) and Llama/Qwen3 (`rope_dim=128`):
// - Partial IMRoPE executes 100% in Warp 0 registers via `__shfl_xor_sync` (0 SMEM, 0 syncs!).
// - QK-RMSNorm executes with 1 single 2-warp barrier (or 0 barriers for head_dim=128!).
__device__ __forceinline__ void qk_rmsnorm_rope_kv_vec4_impl(
    const float* __restrict__ src_row,        // [head_dim] (Q or K input)
    float* __restrict__ dst_row,              // [head_dim] (Q or K output; may alias src_row)
    const float* __restrict__ gate_src_row,   // [head_dim] nullable (interleaved gate source)
    float* __restrict__ gate_dst_row,         // [head_dim] nullable
    const float* __restrict__ v_row,          // [head_dim] nullable
    const float* __restrict__ nw,             // [head_dim] nullable
    void* __restrict__ k_cache_pool,
    void* __restrict__ v_cache_pool,
    uint16_t* __restrict__ k_scales_pool,
    uint16_t* __restrict__ v_scales_pool,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ positions,
    uint32_t tok,
    uint32_t h,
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
    uint8_t kv_dtype,
    bool is_q,
    float* __restrict__ s_red,   // [32]
    float* __restrict__ s_kmax,  // [32]
    float* __restrict__ s_vmax,  // [32]
    float* __restrict__ s_vec) { // [256] (only touched when rope_dim > 128 or non-pow2 half_r)
    const uint32_t d4 = threadIdx.x;
    const float4* src4 = reinterpret_cast<const float4*>(src_row);
    float4*       dst4 = reinterpret_cast<float4*>(dst_row);

    // Parallel cycle-0 global prefetches (`LDG.E.128`)
    float4 val4 = src4[d4];
    const bool do_kv = (!is_q && k_cache_pool != nullptr && v_cache_pool != nullptr
                        && page_table != nullptr && v_row != nullptr);
    float4 v4 = do_kv ? __ldg(reinterpret_cast<const float4*>(v_row) + d4)
                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 nw4 = (nw != nullptr) ? __ldg(reinterpret_cast<const float4*>(nw) + d4)
                                 : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const uint32_t pos_u = __ldg(&positions[tok]);

    // Optional de-interleaved gate copy overlapped with load latency
    if (is_q && gate_src_row != nullptr && gate_dst_row != nullptr) {
        reinterpret_cast<float4*>(gate_dst_row)[d4] =
            __ldg(reinterpret_cast<const float4*>(gate_src_row) + d4);
    }

    // Prefetch physical page ID while RMSNorm + RoPE execute
    size_t head_slot_idx = 0;
    size_t elem_off = 0;
    if (do_kv) {
        uint32_t logical_page = 0u, slot_in_page = 0u;
        paged_slot_indices(pos_u, page_tokens, logical_page, slot_in_page);
        const uint32_t phys_page = __ldg(&page_table[logical_page]);
        head_slot_idx = (static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv + h;
        elem_off = head_slot_idx * head_dim + (static_cast<size_t>(d4) << 2);
    }

    // Per-head QK-RMSNorm (single-barrier warp-cooperative reduction)
    if (nw != nullptr) {
        float sum_sq = sum_sq_f4(val4, 0.0f);
        float tot_sq = block_reduce_sum_1sync(sum_sq, s_red);
        float inv_rms = rsqrtf(tot_sq / static_cast<float>(head_dim) + rms_eps);
        val4 = scale_w_f4(val4, inv_rms, nw4, norm_weight_offset);
    }

    // Partial/Full RoPE on [0..rope_dim)
    if (rope_dim > 0u) {
        const double pos_d       = static_cast<double>(pos_u) * static_cast<double>(rope_freq_scale);
        const double log2_step_d = (-2.0 / static_cast<double>(rope_dim)) * fast_log2_f64(static_cast<double>(rope_theta));
        const float  ms          = (rope_mode == OFLO_ROPE_YARN && yarn_mscale > 0.0f) ? yarn_mscale : 1.0f;
        const uint32_t half_r    = rope_dim >> 1;

        if (rope_mode == OFLO_ROPE_NORMAL) {
            // Interleaved pairs (2i, 2i+1): both pairs live inside val4 — 0 SMEM, 0 shuffles, 0 syncs!
            if ((d4 << 2) < rope_dim) {
                const uint32_t p0 = d4 << 1;
                const uint32_t p1 = p0 + 1u;
                float s0, c0, s1, c1;
                rope_sincos_exact(pos_d, log2_step_d, p0, ms, s0, c0);
                rope_sincos_exact(pos_d, log2_step_d, p1, ms, s1, c1);
                float x0 = val4.x, x1 = val4.y;
                float x2 = val4.z, x3 = val4.w;
                val4.x = fmaf(x0, c0, -x1 * s0);
                val4.y = fmaf(x0, s0,  x1 * c0);
                val4.z = fmaf(x2, c1, -x3 * s1);
                val4.w = fmaf(x2, s1,  x3 * c1);
            }
        } else if (rope_dim <= 128u && (half_r & 3u) == 0u && ((half_r & (half_r - 1u)) == 0u)) {
            // NeoX / Partial IMRoPE (`rope_dim = 64` Qwen4, `rope_dim = 128` Llama3/Qwen3, 32, 16, 8):
            // Entire [0..rope_dim) lives in Warp 0 — 100% register-only shuffle, 0 SMEM, 0 syncs!
            // Process one lane component at a time to keep live register count low (high occupancy).
            if (d4 < 32u) {
                const uint32_t half_r4 = half_r >> 2; // 8 for rope_dim=64, 16 for rope_dim=128
                const uint32_t p_base  = d4 << 2;
                const bool is_first    = (d4 < half_r4);
                const bool is_second   = (!is_first && d4 < (half_r4 << 1));

                auto rot_lane = [&](float& comp, uint32_t lane_off) {
                    float partner = __shfl_xor_sync(0xFFFFFFFFu, comp, half_r4);
                    float sa = 0.0f, ca = 1.0f;
                    if (is_first) {
                        rope_sincos_exact(pos_d, log2_step_d, p_base + lane_off, ms, sa, ca);
                    }
                    float psa = __shfl_xor_sync(0xFFFFFFFFu, sa, half_r4);
                    float pca = __shfl_xor_sync(0xFFFFFFFFu, ca, half_r4);
                    if (is_first) {
                        comp = fmaf(comp, ca, -partner * sa);
                    } else if (is_second) {
                        comp = fmaf(partner, psa, comp * pca);
                    }
                };
                rot_lane(val4.x, 0u);
                rot_lane(val4.y, 1u);
                rot_lane(val4.z, 2u);
                rot_lane(val4.w, 3u);
            }
        } else {
            // General NeoX / M-RoPE / YaRN (e.g. rope_dim = 256 or non-pow2 half_r)
            if ((d4 << 2) < rope_dim) {
                reinterpret_cast<float4*>(s_vec)[d4] = val4;
            }
            __syncthreads();
            if ((d4 << 2) < rope_dim) {
                float out_arr[4];
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t d = (d4 << 2) + j;
                    uint32_t pair_idx = (d < half_r) ? d : (d - half_r);
                    bool is_second = (d >= half_r);
                    float x0 = s_vec[pair_idx];
                    float x1 = s_vec[pair_idx + half_r];
                    float sa, ca;
                    rope_sincos_exact(pos_d, log2_step_d, pair_idx, ms, sa, ca);
                    out_arr[j] = is_second ? fmaf(x0, sa, x1 * ca) : fmaf(x0, ca, -x1 * sa);
                }
                val4 = make_float4(out_arr[0], out_arr[1], out_arr[2], out_arr[3]);
            }
        }
    }

    // Store normalized + rotated Q/K (`STG.E.128`)
    dst4[d4] = val4;

    // Paged KV cache scatter write (vectorized 64-bit FP16/BF16 or 32-bit FP8/Q8_0)
    if (do_kv) {
        float k_inv_scale = 1.0f;
        float v_inv_scale = 1.0f;
        if (kv_dtype == OFLO_KV_FP8_E4M3 || kv_dtype == OFLO_KV_Q8_0) {
            const float max_q = (kv_dtype == OFLO_KV_FP8_E4M3) ? 448.0f : 127.0f;
            float km = fmaxf(fmaxf(fabsf(val4.x), fabsf(val4.y)), fmaxf(fabsf(val4.z), fabsf(val4.w)));
            float vm = fmaxf(fmaxf(fabsf(v4.x),   fabsf(v4.y)),   fmaxf(fabsf(v4.z),   fabsf(v4.w)));
            float ktot, vtot;
            block_reduce_max2_1sync(km, vm, s_kmax, s_vmax, ktot, vtot);
            float ks = fmaxf(ktot / max_q, 1e-8f);
            float vs = fmaxf(vtot / max_q, 1e-8f);
            if (threadIdx.x == 0u) {
                if (k_scales_pool != nullptr) k_scales_pool[head_slot_idx] = f32_to_fp16_bits(ks);
                if (v_scales_pool != nullptr) v_scales_pool[head_slot_idx] = f32_to_fp16_bits(vs);
            }
            k_inv_scale = 1.0f / ks;
            v_inv_scale = 1.0f / vs;
        }
        store_kv_vec4(k_cache_pool, elem_off, kv_dtype, val4, k_inv_scale);
        store_kv_vec4(v_cache_pool, elem_off, kv_dtype, v4,   v_inv_scale);
    }
}

} // namespace

// ===========================================================================
// 1. Fused Residual-Add + RMSNorm (FP32 accumulation, optional weight_offset)
//    Exact C ABI preserved.
//    Register-cached 128-bit `float4` single-pass (zero global re-read of x /
//    residual_in up to hidden_dim <= 16 * blockDim.x, i.e., <= 16,384 at 1024t)
//    + overlapped weight prefetch + single-barrier broadcast reduction.
// Grid: (batch_tokens), Block: (min(1024, next_pow2(hidden_dim)))
// ===========================================================================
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
    if (tok >= batch_tokens || hidden_dim == 0u) return;

    __shared__ float s_red[32];

    const size_t row_off = static_cast<size_t>(tok) * hidden_dim;
    const float* x_row   = x + row_off;
    const float* r_row   = (residual_in  != nullptr) ? (residual_in  + row_off) : nullptr;
    float*       o_row   = out + row_off;
    float*       ro_row  = (residual_out != nullptr) ? (residual_out + row_off) : nullptr;
    const float  inv_h   = 1.0f / static_cast<float>(hidden_dim);

    const bool can_vec4 = ((hidden_dim & 3u) == 0u)
        && is_aligned_16(x_row)
        && is_aligned_16(o_row)
        && (r_row  == nullptr || is_aligned_16(r_row))
        && (weight == nullptr || is_aligned_16(weight))
        && (ro_row == nullptr || is_aligned_16(ro_row));

    if (can_vec4) {
        const uint32_t vec_dim = hidden_dim >> 2;
        const uint32_t tid     = threadIdx.x;
        const uint32_t bdim    = blockDim.x;
        const float4* x4  = reinterpret_cast<const float4*>(x_row);
        const float4* r4  = reinterpret_cast<const float4*>(r_row);
        const float4* w4  = reinterpret_cast<const float4*>(weight);
        float4*       o4  = reinterpret_cast<float4*>(o_row);
        float4*       ro4 = reinterpret_cast<float4*>(ro_row);
        const bool has_res = (r4 != nullptr);
        const bool wr_res  = has_res && (ro4 != nullptr);
        const bool has_w   = (w4 != nullptr);

        if (vec_dim <= bdim) {
            // 1 float4/thread fast path (covers hidden_dim <= 4096 at bdim=1024, incl. Qwen4 2048!)
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 w0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float sum_sq = 0.0f;
            if (tid < vec_dim) {
                v0 = x4[tid];
                if (has_res) {
                    v0 = add_f4(v0, r4[tid]);
                    if (wr_res) ro4[tid] = v0;
                }
                sum_sq = sum_sq_f4(v0, 0.0f);
                if (has_w) w0 = __ldg(w4 + tid); // Overlapped with reduction barrier
            }
            float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_h + eps);
            if (tid < vec_dim) {
                o4[tid] = has_w ? scale_w_f4(v0, inv_rms, w0, weight_offset)
                                : scale_f4(v0, inv_rms);
            }
            return;
        }

        if (vec_dim <= (bdim << 1)) {
            // 2 float4/thread fast path (covers hidden_dim = 8192 at bdim=1024)
            const uint32_t i0 = tid;
            const uint32_t i1 = tid + bdim;
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sum_sq = 0.0f;
            if (i0 < vec_dim) {
                v0 = x4[i0];
                if (has_res) {
                    v0 = add_f4(v0, r4[i0]);
                    if (wr_res) ro4[i0] = v0;
                }
                sum_sq = sum_sq_f4(v0, sum_sq);
            }
            if (i1 < vec_dim) {
                v1 = x4[i1];
                if (has_res) {
                    v1 = add_f4(v1, r4[i1]);
                    if (wr_res) ro4[i1] = v1;
                }
                sum_sq = sum_sq_f4(v1, sum_sq);
            }
            float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_h + eps);
            if (i0 < vec_dim) {
                o4[i0] = has_w ? scale_w_f4(v0, inv_rms, __ldg(w4 + i0), weight_offset)
                               : scale_f4(v0, inv_rms);
            }
            if (i1 < vec_dim) {
                o4[i1] = has_w ? scale_w_f4(v1, inv_rms, __ldg(w4 + i1), weight_offset)
                               : scale_f4(v1, inv_rms);
            }
            return;
        }

        // Streaming 2-pass float4 fallback for hidden_dim > 8 * blockDim.x (e.g. > 8192 at 1024t)
        float sum_sq = 0.0f;
        #pragma unroll 1
        for (uint32_t i = tid; i < vec_dim; i += bdim) {
            float4 v = x4[i];
            if (has_res) {
                v = add_f4(v, r4[i]);
                if (wr_res) ro4[i] = v;
            }
            sum_sq = sum_sq_f4(v, sum_sq);
        }
        float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_h + eps);
        #pragma unroll 1
        for (uint32_t i = tid; i < vec_dim; i += bdim) {
            float4 v = has_res ? (wr_res ? ro4[i] : add_f4(x4[i], r4[i])) : x4[i];
            o4[i] = has_w ? scale_w_f4(v, inv_rms, __ldg(w4 + i), weight_offset)
                          : scale_f4(v, inv_rms);
        }
        return;
    }

    // Scalar fallback for unaligned pointers or non-multiple-of-4 hidden_dim
    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = x_row[i];
        if (r_row != nullptr) {
            v += r_row[i];
            if (ro_row != nullptr) ro_row[i] = v;
        }
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_h + eps);
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = (r_row != nullptr)
            ? ((ro_row != nullptr) ? ro_row[i] : (x_row[i] + r_row[i]))
            : x_row[i];
        float w = (weight != nullptr) ? (__ldg(&weight[i]) + weight_offset) : 1.0f;
        o_row[i] = (v * inv_rms) * w;
    }
}

// ===========================================================================
// 2. Fused Per-Head QK-RMSNorm + Partial IMRoPE (NeoX/Normal/M-RoPE/YaRN) + Paged KV Write
//    Exact C ABI preserved.
//    Dual-mode launch support:
//    - Fast `float4` warp-cooperative path when launched with blockDim.x == head_dim / 4
//      (e.g. 64t for head_dim=256: 0 SMEM & 0 syncs for partial IMRoPE rope_dim=64/128!)
//    - Full-width compatibility path when launched with blockDim.x >= head_dim (existing
//      dispatch.rs): cycle-0 prefetched V/nw/page_table, power-of-2 bitshift paging,
//      half-SFU overlapped RoPE, warp-shuffle Normal/small-NeoX RoPE, single-barrier reductions.
// Grid: (batch_tokens, n_head + n_kv), Block: (head_dim <= 256) or (head_dim / 4)
// ===========================================================================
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
    if (tok >= batch_tokens || head_dim == 0u) return;

    const bool is_q = (hy < n_head);
    const uint32_t h = is_q ? hy : (hy - n_head);
    if (!is_q && h >= n_kv) return;

    __shared__ float s_vec[256];
    __shared__ float s_sin[128];
    __shared__ float s_cos[128];
    __shared__ float s_red[32];
    __shared__ float s_kmax[32];
    __shared__ float s_vmax[32];

    float* target = is_q
        ? (q + (static_cast<size_t>(tok) * n_head + h) * head_dim)
        : (k + (static_cast<size_t>(tok) * n_kv   + h) * head_dim);
    const float* v_row = (!is_q && v != nullptr)
        ? (v + (static_cast<size_t>(tok) * n_kv + h) * head_dim)
        : nullptr;
    const float* nw = is_q ? q_norm_weight : k_norm_weight;

    // Fast path: 100% CTA-uniform check for warp-cooperative float4 launch (blockDim.x == head_dim / 4)
    if ((blockDim.x << 2) == head_dim
        && (head_dim & 3u) == 0u
        && (blockDim.x & 31u) == 0u
        && (rope_dim & 3u) == 0u
        && is_aligned_16(target)
        && (nw == nullptr || is_aligned_16(nw))
        && (v_row == nullptr || is_aligned_16(v_row))) {
        qk_rmsnorm_rope_kv_vec4_impl(
            target, target, nullptr, nullptr, v_row, nw,
            k_cache_pool, v_cache_pool, k_scales_pool, v_scales_pool,
            page_table, positions,
            tok, h, n_kv, head_dim, rope_dim, page_tokens,
            rms_eps, norm_weight_offset, rope_theta, rope_freq_scale, yarn_mscale,
            rope_mode, kv_dtype, is_q,
            s_red, s_kmax, s_vmax, s_vec);
        return;
    }

    // Standard compatibility path (blockDim.x >= head_dim, e.g., 256t for head_dim=256).
    // Never early-return on `d >= head_dim` so all lanes participate in warp shuffles / barriers!
    const uint32_t d = threadIdx.x;
    const bool active = (d < head_dim);

    const bool do_kv = (!is_q && k_cache_pool != nullptr && v_cache_pool != nullptr
                        && page_table != nullptr && v_row != nullptr);

    // Parallel cycle-0 global prefetches
    float val    = active ? target[d] : 0.0f;
    float nw_val = (active && nw != nullptr) ? __ldg(&nw[d]) : 1.0f;
    float v_val  = (active && do_kv) ? __ldg(&v_row[d]) : 0.0f;
    const uint32_t pos_u = __ldg(&positions[tok]);

    size_t head_slot_idx = 0;
    size_t elem_off = 0;
    if (do_kv) {
        uint32_t logical_page = 0u, slot_in_page = 0u;
        paged_slot_indices(pos_u, page_tokens, logical_page, slot_in_page);
        const uint32_t phys_page = __ldg(&page_table[logical_page]);
        head_slot_idx = (static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv + h;
        elem_off = head_slot_idx * head_dim + d;
    }

    const uint32_t half_r = rope_dim >> 1;
    const bool full_warps = ((blockDim.x & 31u) == 0u);
    const bool use_shfl_normal = (rope_dim > 0u) && (rope_mode == OFLO_ROPE_NORMAL) && full_warps;
    const bool use_shfl_neox   = (rope_dim > 0u) && (rope_mode != OFLO_ROPE_NORMAL) && full_warps
                                 && (rope_dim <= 32u) && ((rope_dim & (rope_dim - 1u)) == 0u);
    const bool use_smem_rope   = (rope_dim > 0u) && !use_shfl_normal && !use_shfl_neox;

    const double pos_d       = static_cast<double>(pos_u) * static_cast<double>(rope_freq_scale);
    const float  ms          = (rope_mode == OFLO_ROPE_YARN && yarn_mscale > 0.0f) ? yarn_mscale : 1.0f;
    const double log2_step_d = (rope_dim > 0u)
        ? ((-2.0 / static_cast<double>(rope_dim)) * fast_log2_f64(static_cast<double>(rope_theta)))
        : 0.0;

    // Overlap half-SFU exact sin/cos precomputation (only d < half_r!) with RMSNorm reduction!
    if (use_smem_rope && d < half_r) {
        float sa, ca;
        rope_sincos_exact(pos_d, log2_step_d, d, ms, sa, ca);
        s_sin[d] = sa;
        s_cos[d] = ca;
    }

    // Optional per-head RMSNorm (1 single CTA barrier; also publishes s_sin/s_cos!)
    if (nw != nullptr) {
        float sum_sq = block_reduce_sum_1sync(active ? (val * val) : 0.0f, s_red);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + rms_eps);
        if (active) {
            val = (val * inv_rms) * (nw_val + norm_weight_offset);
        }
    }

    float out_val = val;
    if (use_shfl_normal) {
        // Zero-SMEM, zero-barrier interleaved RoPE via intra-warp shuffle (partner = lane ^ 1)
        float partner = __shfl_xor_sync(0xFFFFFFFFu, val, 1);
        float sa = 0.0f, ca = 1.0f;
        if (d < rope_dim && ((d & 1u) == 0u)) {
            rope_sincos_exact(pos_d, log2_step_d, d >> 1, ms, sa, ca);
        }
        float psa = __shfl_xor_sync(0xFFFFFFFFu, sa, 1);
        float pca = __shfl_xor_sync(0xFFFFFFFFu, ca, 1);
        if (d < rope_dim) {
            if ((d & 1u) == 0u) {
                out_val = fmaf(val, ca, -partner * sa);
            } else {
                out_val = fmaf(partner, psa, val * pca);
            }
        }
    } else if (use_shfl_neox) {
        // Zero-SMEM, zero-barrier small NeoX RoPE (rope_dim <= 32, Warp 0 only)
        if (d < 32u) {
            float partner = __shfl_xor_sync(0xFFFFFFFFu, val, half_r);
            float sa = 0.0f, ca = 1.0f;
            if (d < half_r) {
                rope_sincos_exact(pos_d, log2_step_d, d, ms, sa, ca);
            }
            float psa = __shfl_xor_sync(0xFFFFFFFFu, sa, half_r);
            float pca = __shfl_xor_sync(0xFFFFFFFFu, ca, half_r);
            if (d < half_r) {
                out_val = fmaf(val, ca, -partner * sa);
            } else if (d < rope_dim) {
                out_val = fmaf(partner, psa, val * pca);
            }
        }
    } else if (use_smem_rope) {
        // Partial IMRoPE (Qwen4 rope_dim=64) / full NeoX RoPE: only d < rope_dim touches SMEM
        if (d < rope_dim) {
            s_vec[d] = val;
        }
        __syncthreads();
        if (d < rope_dim) {
            uint32_t pair_idx = 0u;
            bool is_second = false;
            float x0 = 0.0f, x1 = 0.0f;
            if (rope_mode == OFLO_ROPE_NORMAL) {
                pair_idx  = d >> 1;
                is_second = (d & 1u) != 0u;
                x0 = s_vec[pair_idx * 2u + 0u];
                x1 = s_vec[pair_idx * 2u + 1u];
            } else {
                pair_idx  = (d < half_r) ? d : (d - half_r);
                is_second = (d >= half_r);
                x0 = s_vec[pair_idx];
                x1 = s_vec[pair_idx + half_r];
            }
            float sa = s_sin[pair_idx];
            float ca = s_cos[pair_idx];
            out_val = is_second ? fmaf(x0, sa, x1 * ca) : fmaf(x0, ca, -x1 * sa);
        }
    }

    if (active) {
        target[d] = out_val;
    }

    // Paged KV cache scatter write
    if (do_kv) {
        float k_inv_scale = 1.0f;
        float v_inv_scale = 1.0f;
        if (kv_dtype == OFLO_KV_FP8_E4M3 || kv_dtype == OFLO_KV_Q8_0) {
            const float max_q = (kv_dtype == OFLO_KV_FP8_E4M3) ? 448.0f : 127.0f;
            float ktot, vtot;
            block_reduce_max2_1sync(
                active ? fabsf(out_val) : 0.0f,
                active ? fabsf(v_val)   : 0.0f,
                s_kmax, s_vmax, ktot, vtot);
            float ks = fmaxf(ktot / max_q, 1e-8f);
            float vs = fmaxf(vtot / max_q, 1e-8f);
            if (threadIdx.x == 0u) {
                if (k_scales_pool != nullptr) k_scales_pool[head_slot_idx] = f32_to_fp16_bits(ks);
                if (v_scales_pool != nullptr) v_scales_pool[head_slot_idx] = f32_to_fp16_bits(vs);
            }
            k_inv_scale = 1.0f / ks;
            v_inv_scale = 1.0f / vs;
        }
        if (active) {
            store_kv_elem(k_cache_pool, elem_off, kv_dtype, out_val, k_inv_scale);
            store_kv_elem(v_cache_pool, elem_off, kv_dtype, v_val,   v_inv_scale);
        }
    }
}

// ===========================================================================
// 3. Fused SwiGLU Activation: out[i] = silu(gate[i]) * up[i]
//    Exact C ABI preserved (up is additionally nullable -> pure SiLU(gate)).
//    128-bit `float4` grid-stride vectorized (`LDG.E.128` / `STG.E.128`), in-place safe.
// ===========================================================================
extern "C" __global__ void oflo_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t total_elems) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const bool has_up     = (up != nullptr);

    if (is_aligned_16(gate) && is_aligned_16(out) && (!has_up || is_aligned_16(up))) {
        const uint32_t vec_n = total_elems >> 2;
        const float4* g4 = reinterpret_cast<const float4*>(gate);
        const float4* u4 = reinterpret_cast<const float4*>(up);
        float4*       o4 = reinterpret_cast<float4*>(out);

        for (uint32_t i = tid; i < vec_n; i += stride) {
            float4 g = g4[i];
            float4 r = make_float4(
                fast_silu_f32(g.x),
                fast_silu_f32(g.y),
                fast_silu_f32(g.z),
                fast_silu_f32(g.w));
            if (has_up) {
                float4 u = u4[i];
                r.x *= u.x;
                r.y *= u.y;
                r.z *= u.z;
                r.w *= u.w;
            }
            o4[i] = r;
        }
        const uint32_t tail_start = vec_n << 2;
        for (uint32_t i = tail_start + tid; i < total_elems; i += stride) {
            float s = fast_silu_f32(gate[i]);
            out[i] = has_up ? (s * up[i]) : s;
        }
        return;
    }

    for (uint32_t i = tid; i < total_elems; i += stride) {
        float s = fast_silu_f32(gate[i]);
        out[i] = has_up ? (s * up[i]) : s;
    }
}

// ===========================================================================
// 4. Hyper-Connections Pre-Mix & Post-Merge (count = C, specialized for C = 4)
//    Exact C ABI preserved.
//    128-bit `float4` grid-stride vectorized (`LDG.E.128` / `STG.E.128`), in-place safe,
//    fully unrolled register-only C=4 fast path (`STACK:0 LOCAL:0`).
// ===========================================================================
extern "C" __global__ void oflo_hc_pre_mix_f32(
    const float* __restrict__ streams_in,  // [M, C, d_model]
    const float* __restrict__ alpha_pre,   // [M, C]
    const float* __restrict__ h_res,       // [M, C, C]
    float* __restrict__ layer_in_out,      // [M, d_model]
    float* __restrict__ streams_res_out,   // [M, C, d_model]
    uint32_t batch_tokens,
    uint32_t hc_count,
    uint32_t d_model) {
    const uint32_t t = blockIdx.y;
    if (t >= batch_tokens || d_model == 0u || hc_count == 0u) return;

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const size_t base_d   = static_cast<size_t>(t) * d_model;
    const size_t base_s   = static_cast<size_t>(t) * hc_count * d_model;

    const float* s_in  = streams_in      + base_s;
    float*       s_out = streams_res_out + base_s;
    float*       l_out = layer_in_out    + base_d;
    const float* ap    = alpha_pre       + static_cast<size_t>(t) * hc_count;
    const float* hmat  = h_res           + static_cast<size_t>(t) * hc_count * hc_count;

    const bool can_vec4 = ((d_model & 3u) == 0u)
        && is_aligned_16(s_in)
        && is_aligned_16(s_out)
        && is_aligned_16(l_out);

    if (hc_count == 4u && can_vec4) {
        const uint32_t vec_d = d_model >> 2;
        const float a0 = __ldg(&ap[0]);
        const float a1 = __ldg(&ap[1]);
        const float a2 = __ldg(&ap[2]);
        const float a3 = __ldg(&ap[3]);

        const float h00 = __ldg(&hmat[0]),  h01 = __ldg(&hmat[1]),  h02 = __ldg(&hmat[2]),  h03 = __ldg(&hmat[3]);
        const float h10 = __ldg(&hmat[4]),  h11 = __ldg(&hmat[5]),  h12 = __ldg(&hmat[6]),  h13 = __ldg(&hmat[7]);
        const float h20 = __ldg(&hmat[8]),  h21 = __ldg(&hmat[9]),  h22 = __ldg(&hmat[10]), h23 = __ldg(&hmat[11]);
        const float h30 = __ldg(&hmat[12]), h31 = __ldg(&hmat[13]), h32 = __ldg(&hmat[14]), h33 = __ldg(&hmat[15]);

        const float4* si0 = reinterpret_cast<const float4*>(s_in);
        const float4* si1 = si0 + vec_d;
        const float4* si2 = si1 + vec_d;
        const float4* si3 = si2 + vec_d;

        float4* so0 = reinterpret_cast<float4*>(s_out);
        float4* so1 = so0 + vec_d;
        float4* so2 = so1 + vec_d;
        float4* so3 = so2 + vec_d;
        float4* lo4 = reinterpret_cast<float4*>(l_out);

        #pragma unroll 1
        for (uint32_t i = tid; i < vec_d; i += stride) {
            float4 v0 = si0[i];
            float4 v1 = si1[i];
            float4 v2 = si2[i];
            float4 v3 = si3[i];

            float4 in_v = fma_s_f4(a3, v3, fma_s_f4(a2, v2, fma_s_f4(a1, v1, scale_f4(v0, a0))));
            lo4[i] = in_v;

            so0[i] = fma_s_f4(h03, v3, fma_s_f4(h02, v2, fma_s_f4(h01, v1, scale_f4(v0, h00))));
            so1[i] = fma_s_f4(h13, v3, fma_s_f4(h12, v2, fma_s_f4(h11, v1, scale_f4(v0, h10))));
            so2[i] = fma_s_f4(h23, v3, fma_s_f4(h22, v2, fma_s_f4(h21, v1, scale_f4(v0, h20))));
            so3[i] = fma_s_f4(h33, v3, fma_s_f4(h32, v2, fma_s_f4(h31, v1, scale_f4(v0, h30))));
        }
        return;
    }

    // General fallback (C != 4 or unaligned; supports hc_count <= 8 without register spills)
    const uint32_t C = (hc_count <= 8u) ? hc_count : 8u;
    for (uint32_t d = tid; d < d_model; d += stride) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        float in_acc = 0.0f;
        if (C > 0u) { v0 = s_in[static_cast<size_t>(0) * d_model + d]; in_acc = fmaf(__ldg(&ap[0]), v0, in_acc); }
        if (C > 1u) { v1 = s_in[static_cast<size_t>(1) * d_model + d]; in_acc = fmaf(__ldg(&ap[1]), v1, in_acc); }
        if (C > 2u) { v2 = s_in[static_cast<size_t>(2) * d_model + d]; in_acc = fmaf(__ldg(&ap[2]), v2, in_acc); }
        if (C > 3u) { v3 = s_in[static_cast<size_t>(3) * d_model + d]; in_acc = fmaf(__ldg(&ap[3]), v3, in_acc); }
        if (C > 4u) { v4 = s_in[static_cast<size_t>(4) * d_model + d]; in_acc = fmaf(__ldg(&ap[4]), v4, in_acc); }
        if (C > 5u) { v5 = s_in[static_cast<size_t>(5) * d_model + d]; in_acc = fmaf(__ldg(&ap[5]), v5, in_acc); }
        if (C > 6u) { v6 = s_in[static_cast<size_t>(6) * d_model + d]; in_acc = fmaf(__ldg(&ap[6]), v6, in_acc); }
        if (C > 7u) { v7 = s_in[static_cast<size_t>(7) * d_model + d]; in_acc = fmaf(__ldg(&ap[7]), v7, in_acc); }
        l_out[d] = in_acc;

        for (uint32_t c = 0u; c < C; ++c) {
            const float* hr = hmat + c * hc_count;
            float racc = 0.0f;
            if (C > 0u) racc = fmaf(__ldg(&hr[0]), v0, racc);
            if (C > 1u) racc = fmaf(__ldg(&hr[1]), v1, racc);
            if (C > 2u) racc = fmaf(__ldg(&hr[2]), v2, racc);
            if (C > 3u) racc = fmaf(__ldg(&hr[3]), v3, racc);
            if (C > 4u) racc = fmaf(__ldg(&hr[4]), v4, racc);
            if (C > 5u) racc = fmaf(__ldg(&hr[5]), v5, racc);
            if (C > 6u) racc = fmaf(__ldg(&hr[6]), v6, racc);
            if (C > 7u) racc = fmaf(__ldg(&hr[7]), v7, racc);
            s_out[static_cast<size_t>(c) * d_model + d] = racc;
        }
    }
}

extern "C" __global__ void oflo_hc_post_merge_f32(
    const float* __restrict__ streams_res, // [M, C, d_model]
    const float* __restrict__ layer_out,   // [M, d_model]
    const float* __restrict__ alpha_post,  // [M, C]
    float* __restrict__ streams_out,       // [M, C, d_model] (may alias streams_res)
    uint32_t batch_tokens,
    uint32_t hc_count,
    uint32_t d_model) {
    const uint32_t t = blockIdx.y;
    if (t >= batch_tokens || d_model == 0u || hc_count == 0u) return;

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const size_t base_s   = static_cast<size_t>(t) * hc_count * d_model;
    const float* s_res    = streams_res + base_s;
    float*       s_out    = streams_out + base_s;
    const float* l_out    = layer_out   + static_cast<size_t>(t) * d_model;
    const float* ap       = alpha_post  + static_cast<size_t>(t) * hc_count;

    const bool can_vec4 = ((d_model & 3u) == 0u)
        && is_aligned_16(s_res)
        && is_aligned_16(l_out)
        && is_aligned_16(s_out);

    if (can_vec4) {
        const uint32_t vec_d = d_model >> 2;
        const float4* lo4 = reinterpret_cast<const float4*>(l_out);
        const float4* sr4 = reinterpret_cast<const float4*>(s_res);
        float4*       so4 = reinterpret_cast<float4*>(s_out);

        if (hc_count == 4u) {
            const float a0 = __ldg(&ap[0]);
            const float a1 = __ldg(&ap[1]);
            const float a2 = __ldg(&ap[2]);
            const float a3 = __ldg(&ap[3]);
            #pragma unroll 1
            for (uint32_t i = tid; i < vec_d; i += stride) {
                float4 lo = __ldg(lo4 + i);
                so4[i]                = fma_s_f4(a0, lo, sr4[i]);
                so4[i + vec_d]        = fma_s_f4(a1, lo, sr4[i + vec_d]);
                so4[i + (vec_d << 1)] = fma_s_f4(a2, lo, sr4[i + (vec_d << 1)]);
                so4[i + vec_d * 3u]   = fma_s_f4(a3, lo, sr4[i + vec_d * 3u]);
            }
            return;
        }

        #pragma unroll 1
        for (uint32_t i = tid; i < vec_d; i += stride) {
            float4 lo = __ldg(lo4 + i);
            #pragma unroll 1
            for (uint32_t c = 0u; c < hc_count; ++c) {
                float ac = __ldg(&ap[c]);
                size_t off = static_cast<size_t>(c) * vec_d + i;
                so4[off] = fma_s_f4(ac, lo, sr4[off]);
            }
        }
        return;
    }

    for (uint32_t d = tid; d < d_model; d += stride) {
        const float lo = __ldg(&l_out[d]);
        for (uint32_t c = 0u; c < hc_count; ++c) {
            const size_t off = static_cast<size_t>(c) * d_model + d;
            s_out[off] = fmaf(__ldg(&ap[c]), lo, s_res[off]);
        }
    }
}

// ===========================================================================
// 5. Quantized Token Embedding Gather (supports ALL 18 GGUF/Tile128 formats)
//    Exact C ABI preserved.
//    Static-indexed `float4` stores eliminate SM_100a/SM_103a STACK:128 spill
//    (`STACK:0 LOCAL:0` across all 7 targets) and issue 4x fewer store instructions.
// Grid: (batch_tokens, ceil(d_model / 256)), Block: (8) — 1 thread per 32-elem sub-block
// ===========================================================================
extern "C" __global__ void oflo_embed_lookup_f32(
    const void* __restrict__ embed_weights,
    const uint32_t* __restrict__ token_ids,
    float* __restrict__ out,
    uint32_t batch_tokens,
    uint32_t d_model,
    uint16_t quant_format,
    uint8_t weight_layout) {
    const uint32_t tok     = blockIdx.x;
    const uint32_t k_sub32 = blockIdx.y * blockDim.x + threadIdx.x;
    const uint32_t col0    = k_sub32 << 5;
    if (tok >= batch_tokens || col0 >= d_model) return;

    const uint32_t tid = __ldg(&token_ids[tok]);
    float vals[32];
    load_dequant_sub32(embed_weights, tid, k_sub32, d_model, quant_format, weight_layout, vals);

    float* dst = out + static_cast<size_t>(tok) * d_model + col0;
    const uint32_t rem = min(32u, d_model - col0);
    if (rem == 32u && is_aligned_16(dst)) {
        float4* dst4 = reinterpret_cast<float4*>(dst);
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            dst4[v] = make_float4(
                vals[v * 4 + 0],
                vals[v * 4 + 1],
                vals[v * 4 + 2],
                vals[v * 4 + 3]);
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            if (i < rem) {
                dst[i] = vals[i];
            }
        }
    }
}

// ===========================================================================
// 6. Lightweight Smoke Test Kernel (Verifies nvcuda.dll + AOT fatbin launch)
//    Exact C ABI preserved. 128-bit `float4` grid-stride vectorized.
// ===========================================================================
extern "C" __global__ void oflo_smoke_vector_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t n) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    if (is_aligned_16(a) && is_aligned_16(b) && is_aligned_16(out)) {
        const uint32_t vec_n = n >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        float4*       o4 = reinterpret_cast<float4*>(out);
        for (uint32_t i = tid; i < vec_n; i += stride) {
            o4[i] = add_f4(a4[i], b4[i]);
        }
        const uint32_t tail_start = vec_n << 2;
        for (uint32_t i = tail_start + tid; i < n; i += stride) {
            out[i] = a[i] + b[i];
        }
        return;
    }

    for (uint32_t i = tid; i < n; i += stride) {
        out[i] = a[i] + b[i];
    }
}

// ===========================================================================
// 7. [Qwen4 Mega-Kernel] Fused HC Post-Merge Residual Scatter + Branchwise RMSNorm
//    Eliminates 1 full [4, 2048] global-memory round-trip and 1 kernel launch at
//    every sublayer boundary across all 40 layers (hc_attn_norm / hc_ffn_norm /
//    output_hc_norm).
//
//    Math (per token t in [0..batch_tokens), branch s in [0..hc_count)):
//      If layer_out != nullptr && inject_weights != nullptr:
//        v[d] = streams_in[t, s, d] + inject_weights[t, s] * layer_out[t, d]
//        if streams_out != nullptr: streams_out[t, s, d] = v[d]  (in-place safe!)
//      Else:
//        v[d] = streams_in[t, s, d]
//      tilde_r_out[t, s, d] = v[d] * rsqrt(mean(v^2) + eps) * (branch_weight[s, d] + weight_offset)
//
//    Grid: (batch_tokens, hc_count, 1), Block: (min(512, next_pow2(d_emb / 4)).clamp(32, 512), 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_hc_post_merge_branchwise_rmsnorm_f32(
    const float* __restrict__ streams_in,     // [M, C, d_emb]
    const float* __restrict__ layer_out,      // [M, d_emb] nullable
    const float* __restrict__ inject_weights, // [M, C] nullable
    const float* __restrict__ branch_weight,  // [C, d_emb] nullable (weight = 1.0 if null)
    float* __restrict__ streams_out,          // [M, C, d_emb] nullable (may alias streams_in)
    float* __restrict__ tilde_r_out,          // [M, C, d_emb]
    uint32_t batch_tokens,
    uint32_t hc_count,
    uint32_t d_emb,
    float eps,
    float weight_offset) {
    const uint32_t t = blockIdx.x;
    const uint32_t s = blockIdx.y;
    if (t >= batch_tokens || s >= hc_count || d_emb == 0u) return;

    __shared__ float s_red[32];

    const size_t branch_off = (static_cast<size_t>(t) * hc_count + s) * d_emb;
    const float* sin_row  = streams_in  + branch_off;
    float*       sout_row = (streams_out != nullptr) ? (streams_out + branch_off) : nullptr;
    float*       tr_row   = tilde_r_out + branch_off;
    const float* lo_row   = (layer_out != nullptr && inject_weights != nullptr)
        ? (layer_out + static_cast<size_t>(t) * d_emb)
        : nullptr;
    const float* w_row    = (branch_weight != nullptr)
        ? (branch_weight + static_cast<size_t>(s) * d_emb)
        : nullptr;
    const float  inj_s    = (lo_row != nullptr)
        ? __ldg(&inject_weights[static_cast<size_t>(t) * hc_count + s])
        : 0.0f;
    const float  inv_d    = 1.0f / static_cast<float>(d_emb);

    const bool has_res = (lo_row != nullptr);
    const bool wr_res  = has_res && (sout_row != nullptr);
    const bool has_w   = (w_row != nullptr);

    const bool can_vec4 = ((d_emb & 3u) == 0u)
        && is_aligned_16(sin_row)
        && is_aligned_16(tr_row)
        && (!has_res || is_aligned_16(lo_row))
        && (!wr_res  || is_aligned_16(sout_row))
        && (!has_w   || is_aligned_16(w_row));

    if (can_vec4) {
        const uint32_t vec_d = d_emb >> 2;
        const uint32_t tid   = threadIdx.x;
        const uint32_t bdim  = blockDim.x;
        const float4* si4 = reinterpret_cast<const float4*>(sin_row);
        const float4* lo4 = reinterpret_cast<const float4*>(lo_row);
        const float4* w4  = reinterpret_cast<const float4*>(w_row);
        float4*       so4 = reinterpret_cast<float4*>(sout_row);
        float4*       tr4 = reinterpret_cast<float4*>(tr_row);

        if (vec_d <= bdim) {
            // 1 float4/thread fast path (Qwen4 d_emb=2048 at bdim=512: 512 float4s = 1/thread!)
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 w0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float sum_sq = 0.0f;
            if (tid < vec_d) {
                v0 = si4[tid];
                if (has_res) {
                    v0 = fma_s_f4(inj_s, __ldg(lo4 + tid), v0);
                    if (wr_res) so4[tid] = v0;
                }
                sum_sq = sum_sq_f4(v0, 0.0f);
                if (has_w) w0 = __ldg(w4 + tid);
            }
            float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_d + eps);
            if (tid < vec_d) {
                tr4[tid] = has_w ? scale_w_f4(v0, inv_rms, w0, weight_offset)
                                 : scale_f4(v0, inv_rms);
            }
            return;
        }

        if (vec_d <= (bdim << 1)) {
            // 2 float4/thread fast path (Qwen4 d_emb=2048 at bdim=256)
            const uint32_t i0 = tid;
            const uint32_t i1 = tid + bdim;
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sum_sq = 0.0f;
            if (i0 < vec_d) {
                v0 = si4[i0];
                if (has_res) { v0 = fma_s_f4(inj_s, __ldg(lo4 + i0), v0); if (wr_res) so4[i0] = v0; }
                sum_sq = sum_sq_f4(v0, sum_sq);
            }
            if (i1 < vec_d) {
                v1 = si4[i1];
                if (has_res) { v1 = fma_s_f4(inj_s, __ldg(lo4 + i1), v1); if (wr_res) so4[i1] = v1; }
                sum_sq = sum_sq_f4(v1, sum_sq);
            }
            float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_d + eps);
            if (i0 < vec_d) tr4[i0] = has_w ? scale_w_f4(v0, inv_rms, __ldg(w4 + i0), weight_offset) : scale_f4(v0, inv_rms);
            if (i1 < vec_d) tr4[i1] = has_w ? scale_w_f4(v1, inv_rms, __ldg(w4 + i1), weight_offset) : scale_f4(v1, inv_rms);
            return;
        }

        // Streaming 2-pass float4 fallback for d_emb > 8 * blockDim.x
        float sum_sq = 0.0f;
        #pragma unroll 1
        for (uint32_t i = tid; i < vec_d; i += bdim) {
            float4 v = si4[i];
            if (has_res) { v = fma_s_f4(inj_s, __ldg(lo4 + i), v); if (wr_res) so4[i] = v; }
            sum_sq = sum_sq_f4(v, sum_sq);
        }
        float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_d + eps);
        #pragma unroll 1
        for (uint32_t i = tid; i < vec_d; i += bdim) {
            float4 v = has_res ? (wr_res ? so4[i] : fma_s_f4(inj_s, __ldg(lo4 + i), si4[i])) : si4[i];
            tr4[i] = has_w ? scale_w_f4(v, inv_rms, __ldg(w4 + i), weight_offset) : scale_f4(v, inv_rms);
        }
        return;
    }

    // Scalar fallback
    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d_emb; i += blockDim.x) {
        float v = sin_row[i];
        if (has_res) {
            v = fmaf(inj_s, lo_row[i], v);
            if (wr_res) sout_row[i] = v;
        }
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_d + eps);
    for (uint32_t i = threadIdx.x; i < d_emb; i += blockDim.x) {
        float v = has_res ? (wr_res ? sout_row[i] : fmaf(inj_s, lo_row[i], sin_row[i])) : sin_row[i];
        float w = has_w ? (__ldg(&w_row[i]) + weight_offset) : 1.0f;
        tr_row[i] = (v * inv_rms) * w;
    }
}

// ===========================================================================
// 8. [Qwen4 Mega-Kernel] Fused HC Down-Inject Activation & Split
//    Replaces dummy `ones_dev` SwiGLU + host D2H `2*sigmoid` round-trip:
//      silu_out[t, i]   = silu(di[t, i] * scale)                  for i in [0..low_rank)
//      inject_out[t, s] = 2.0f * sigmoid(di[t, low_rank+s]*scale) for s in [0..hc_count) (nullable)
//    Grid: (batch_tokens, 1, 1), Block: (64, 1, 1) (2 warps handle Qwen4 lr=256, C=4 in 1 pass!)
// ===========================================================================
extern "C" __global__ void oflo_hc_down_inject_act_f32(
    const float* __restrict__ di,          // [M, di_stride]
    float* __restrict__ silu_out,          // [M, low_rank]
    float* __restrict__ inject_out,        // [M, hc_count] nullable (null for output_hc_down)
    uint32_t batch_tokens,
    uint32_t low_rank,
    uint32_t hc_count,
    uint32_t di_stride,
    float scale) {
    const uint32_t t = blockIdx.x;
    if (t >= batch_tokens) return;

    const float* di_row   = di       + static_cast<size_t>(t) * di_stride;
    float*       silu_row = silu_out + static_cast<size_t>(t) * low_rank;
    const uint32_t tid    = threadIdx.x;
    const uint32_t bdim   = blockDim.x;

    // 1. Low-rank SiLU activation (`float4` vectorized)
    if (((low_rank & 3u) == 0u) && is_aligned_16(di_row) && is_aligned_16(silu_row)) {
        const uint32_t vec_lr = low_rank >> 2;
        const float4* d4 = reinterpret_cast<const float4*>(di_row);
        float4*       s4 = reinterpret_cast<float4*>(silu_row);
        #pragma unroll 1
        for (uint32_t i = tid; i < vec_lr; i += bdim) {
            float4 v = d4[i];
            s4[i] = make_float4(
                fast_silu_f32(v.x * scale),
                fast_silu_f32(v.y * scale),
                fast_silu_f32(v.z * scale),
                fast_silu_f32(v.w * scale));
        }
    } else {
        for (uint32_t i = tid; i < low_rank; i += bdim) {
            silu_row[i] = fast_silu_f32(di_row[i] * scale);
        }
    }

    // 2. Branch injection gates: 2.0 * sigmoid(di[low_rank + s] * scale)
    if (inject_out != nullptr && hc_count > 0u) {
        float* inj_row = inject_out + static_cast<size_t>(t) * hc_count;
        for (uint32_t s = tid; s < hc_count; s += bdim) {
            inj_row[s] = 2.0f * fast_sigmoid_f32(di_row[low_rank + s] * scale);
        }
    }
}

// ===========================================================================
// 9. [Qwen4 Mega-Kernel] Fused HC Up-Merge (Branch Read-Mix)
//    out[t, d] = scale * sum_{s=0..hc_count-1} (sigmoid(up[t, s, d]) * tilde_r[t, s, d])
//    (Qwen4: hc_count=4, d_emb=2048, scale=0.25f; also serves `output_hc_up`!)
//    Grid: (div_ceil(d_emb / 4, 256), batch_tokens, 1), Block: (256, 1, 1) (grid-stride safe)
// ===========================================================================
extern "C" __global__ void oflo_hc_up_merge_f32(
    const float* __restrict__ tilde_r,     // [M, C, d_emb]
    const float* __restrict__ up,          // [M, C, d_emb]
    float* __restrict__ out,               // [M, d_emb]
    uint32_t batch_tokens,
    uint32_t hc_count,
    uint32_t d_emb,
    float scale) {
    const uint32_t t = blockIdx.y;
    if (t >= batch_tokens || d_emb == 0u || hc_count == 0u) return;

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const size_t base_s   = static_cast<size_t>(t) * hc_count * d_emb;
    const float* tr_row   = tilde_r + base_s;
    const float* up_row   = up      + base_s;
    float*       out_row  = out     + static_cast<size_t>(t) * d_emb;

    const bool can_vec4 = ((d_emb & 3u) == 0u)
        && is_aligned_16(tr_row)
        && is_aligned_16(up_row)
        && is_aligned_16(out_row);

    if (can_vec4) {
        const uint32_t vec_d = d_emb >> 2;
        const float4* tr4 = reinterpret_cast<const float4*>(tr_row);
        const float4* up4 = reinterpret_cast<const float4*>(up_row);
        float4*       o4  = reinterpret_cast<float4*>(out_row);

        if (hc_count == 4u) {
            #pragma unroll 1
            for (uint32_t i = tid; i < vec_d; i += stride) {
                float4 r = tr4[i];
                float4 g = up4[i];
                float ax = fast_sigmoid_f32(g.x) * r.x;
                float ay = fast_sigmoid_f32(g.y) * r.y;
                float az = fast_sigmoid_f32(g.z) * r.z;
                float aw = fast_sigmoid_f32(g.w) * r.w;

                r = tr4[i + vec_d]; g = up4[i + vec_d];
                ax = fmaf(fast_sigmoid_f32(g.x), r.x, ax);
                ay = fmaf(fast_sigmoid_f32(g.y), r.y, ay);
                az = fmaf(fast_sigmoid_f32(g.z), r.z, az);
                aw = fmaf(fast_sigmoid_f32(g.w), r.w, aw);

                r = tr4[i + (vec_d << 1)]; g = up4[i + (vec_d << 1)];
                ax = fmaf(fast_sigmoid_f32(g.x), r.x, ax);
                ay = fmaf(fast_sigmoid_f32(g.y), r.y, ay);
                az = fmaf(fast_sigmoid_f32(g.z), r.z, az);
                aw = fmaf(fast_sigmoid_f32(g.w), r.w, aw);

                r = tr4[i + vec_d * 3u]; g = up4[i + vec_d * 3u];
                ax = fmaf(fast_sigmoid_f32(g.x), r.x, ax);
                ay = fmaf(fast_sigmoid_f32(g.y), r.y, ay);
                az = fmaf(fast_sigmoid_f32(g.z), r.z, az);
                aw = fmaf(fast_sigmoid_f32(g.w), r.w, aw);

                o4[i] = make_float4(ax * scale, ay * scale, az * scale, aw * scale);
            }
            return;
        }

        #pragma unroll 1
        for (uint32_t i = tid; i < vec_d; i += stride) {
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
            #pragma unroll 1
            for (uint32_t s = 0u; s < hc_count; ++s) {
                size_t off = static_cast<size_t>(s) * vec_d + i;
                float4 r = tr4[off];
                float4 g = up4[off];
                ax = fmaf(fast_sigmoid_f32(g.x), r.x, ax);
                ay = fmaf(fast_sigmoid_f32(g.y), r.y, ay);
                az = fmaf(fast_sigmoid_f32(g.z), r.z, az);
                aw = fmaf(fast_sigmoid_f32(g.w), r.w, aw);
            }
            o4[i] = make_float4(ax * scale, ay * scale, az * scale, aw * scale);
        }
        return;
    }

    for (uint32_t d = tid; d < d_emb; d += stride) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < hc_count; ++s) {
            size_t off = static_cast<size_t>(s) * d_emb + d;
            acc = fmaf(fast_sigmoid_f32(up_row[off]), tr_row[off], acc);
        }
        out_row[d] = acc * scale;
    }
}

// ===========================================================================
// 10. [Qwen4 Mega-Kernel] Fused Interleaved-Q Extract + QK-RMSNorm + Partial IMRoPE +
//     Paged KV Scatter Write (Warp-Cooperative `float4`, 0 SMEM / 0 syncs for rope_dim<=128)
//     Grid: (batch_tokens, n_head + n_kv, 1), Block: (head_dim / 4, 1, 1) (64t for head_dim=256)
// ===========================================================================
extern "C" __global__ void oflo_qwen4_qk_rmsnorm_rope_kv_write_f32(
    const float* __restrict__ q_in,           // [batch, n_head, q_head_stride]
    float* __restrict__ q_out,                // [batch, n_head, head_dim] (may alias q_in if stride==head_dim)
    float* __restrict__ gate_out,             // [batch, n_head, head_dim] nullable (copies q_in + head_dim)
    float* __restrict__ k,                    // [batch, n_kv, head_dim] (in-place)
    const float* __restrict__ v,              // [batch, n_kv, head_dim] nullable
    const float* __restrict__ q_norm_weight,  // [head_dim] nullable
    const float* __restrict__ k_norm_weight,  // [head_dim] nullable
    void* __restrict__ k_cache_pool,          // Paged K pool [num_pages, page_tokens, n_kv, head_dim]
    void* __restrict__ v_cache_pool,          // Paged V pool [num_pages, page_tokens, n_kv, head_dim]
    uint16_t* __restrict__ k_scales_pool,     // [num_pages, page_tokens, n_kv] FP16 scales nullable
    uint16_t* __restrict__ v_scales_pool,     // [num_pages, page_tokens, n_kv] FP16 scales nullable
    const uint32_t* __restrict__ page_table,  // [max_pages] physical page IDs
    const uint32_t* __restrict__ positions,   // [batch] token positions
    uint32_t batch_tokens,
    uint32_t n_head,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t q_head_stride,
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
    if (tok >= batch_tokens || head_dim == 0u) return;

    const bool is_q = (hy < n_head);
    const uint32_t h = is_q ? hy : (hy - n_head);
    if (!is_q && h >= n_kv) return;

    __shared__ float s_red[32];
    __shared__ float s_kmax[32];
    __shared__ float s_vmax[32];
    __shared__ float s_vec[256];

    const size_t q_in_off  = (static_cast<size_t>(tok) * n_head + h) * q_head_stride;
    const size_t q_out_off = (static_cast<size_t>(tok) * n_head + h) * head_dim;
    const size_t kv_off    = (static_cast<size_t>(tok) * n_kv   + h) * head_dim;

    const float* src_row      = is_q ? (q_in + q_in_off)  : (k + kv_off);
    float*       dst_row      = is_q ? (q_out + q_out_off) : (k + kv_off);
    const float* gate_src_row = (is_q && gate_out != nullptr && q_head_stride >= (head_dim << 1))
        ? (q_in + q_in_off + head_dim)
        : nullptr;
    float*       gate_dst_row = (gate_src_row != nullptr) ? (gate_out + q_out_off) : nullptr;
    const float* v_row        = (!is_q && v != nullptr) ? (v + kv_off) : nullptr;
    const float* nw           = is_q ? q_norm_weight : k_norm_weight;

    if ((blockDim.x << 2) == head_dim
        && (head_dim & 3u) == 0u
        && (blockDim.x & 31u) == 0u
        && (rope_dim & 3u) == 0u
        && is_aligned_16(src_row)
        && is_aligned_16(dst_row)
        && (gate_src_row == nullptr || (is_aligned_16(gate_src_row) && is_aligned_16(gate_dst_row)))
        && (nw == nullptr || is_aligned_16(nw))
        && (v_row == nullptr || is_aligned_16(v_row))) {
        qk_rmsnorm_rope_kv_vec4_impl(
            src_row, dst_row, gate_src_row, gate_dst_row, v_row, nw,
            k_cache_pool, v_cache_pool, k_scales_pool, v_scales_pool,
            page_table, positions,
            tok, h, n_kv, head_dim, rope_dim, page_tokens,
            rms_eps, norm_weight_offset, rope_theta, rope_freq_scale, yarn_mscale,
            rope_mode, kv_dtype, is_q,
            s_red, s_kmax, s_vmax, s_vec);
        return;
    }

    // General fallback for arbitrary blockDim.x / head_dim <= 256
    const uint32_t pos_u = __ldg(&positions[tok]);
    const bool do_kv = (!is_q && k_cache_pool != nullptr && v_cache_pool != nullptr
                        && page_table != nullptr && v_row != nullptr);
    float sum_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float val = src_row[d];
        s_vec[d] = val;
        sum_sq = fmaf(val, val, sum_sq);
        if (gate_src_row != nullptr) {
            gate_dst_row[d] = gate_src_row[d];
        }
    }
    if (nw != nullptr) {
        float tot_sq = block_reduce_sum_1sync(sum_sq, s_red);
        float inv_rms = rsqrtf(tot_sq / static_cast<float>(head_dim) + rms_eps);
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            s_vec[d] = (s_vec[d] * inv_rms) * (__ldg(&nw[d]) + norm_weight_offset);
        }
    }
    __syncthreads();

    const uint32_t half_r    = rope_dim >> 1;
    const double pos_d       = static_cast<double>(pos_u) * static_cast<double>(rope_freq_scale);
    const float  ms          = (rope_mode == OFLO_ROPE_YARN && yarn_mscale > 0.0f) ? yarn_mscale : 1.0f;
    const double log2_step_d = (rope_dim > 0u)
        ? ((-2.0 / static_cast<double>(rope_dim)) * fast_log2_f64(static_cast<double>(rope_theta)))
        : 0.0;

    float local_kmax = 0.0f, local_vmax = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float out_val = s_vec[d];
        if (d < rope_dim) {
            uint32_t pair_idx = 0u;
            bool is_second = false;
            float x0 = 0.0f, x1 = 0.0f;
            if (rope_mode == OFLO_ROPE_NORMAL) {
                pair_idx = d >> 1;
                is_second = (d & 1u) != 0u;
                x0 = s_vec[pair_idx * 2u + 0u];
                x1 = s_vec[pair_idx * 2u + 1u];
            } else {
                pair_idx = (d < half_r) ? d : (d - half_r);
                is_second = (d >= half_r);
                x0 = s_vec[pair_idx];
                x1 = s_vec[pair_idx + half_r];
            }
            float sa, ca;
            rope_sincos_exact(pos_d, log2_step_d, pair_idx, ms, sa, ca);
            out_val = is_second ? fmaf(x0, sa, x1 * ca) : fmaf(x0, ca, -x1 * sa);
        }
        dst_row[d] = out_val;
        if (do_kv) {
            local_kmax = fmaxf(local_kmax, fabsf(out_val));
            local_vmax = fmaxf(local_vmax, fabsf(v_row[d]));
        }
    }

    if (do_kv) {
        uint32_t logical_page = 0u, slot_in_page = 0u;
        paged_slot_indices(pos_u, page_tokens, logical_page, slot_in_page);
        const uint32_t phys_page = __ldg(&page_table[logical_page]);
        const size_t head_slot_idx =
            (static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv + h;

        float k_inv_scale = 1.0f;
        float v_inv_scale = 1.0f;
        if (kv_dtype == OFLO_KV_FP8_E4M3 || kv_dtype == OFLO_KV_Q8_0) {
            const float max_q = (kv_dtype == OFLO_KV_FP8_E4M3) ? 448.0f : 127.0f;
            float ktot, vtot;
            block_reduce_max2_1sync(local_kmax, local_vmax, s_kmax, s_vmax, ktot, vtot);
            float ks = fmaxf(ktot / max_q, 1e-8f);
            float vs = fmaxf(vtot / max_q, 1e-8f);
            if (threadIdx.x == 0u) {
                if (k_scales_pool != nullptr) k_scales_pool[head_slot_idx] = f32_to_fp16_bits(ks);
                if (v_scales_pool != nullptr) v_scales_pool[head_slot_idx] = f32_to_fp16_bits(vs);
            }
            k_inv_scale = 1.0f / ks;
            v_inv_scale = 1.0f / vs;
        }
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const size_t elem_off = head_slot_idx * head_dim + d;
            store_kv_elem(k_cache_pool, elem_off, kv_dtype, dst_row[d], k_inv_scale);
            store_kv_elem(v_cache_pool, elem_off, kv_dtype, v_row[d],   v_inv_scale);
        }
    }
}

// ===========================================================================
// 11. [Qwen4 Mega-Kernel] Fused Gated-Attention Output Sigmoid Multiply
//     out[t, h, d] = attn_out[t, h, d] * sigmoid(gate_src[t, h, gate_offset + d])
//     Reads directly from interleaved `q_full` (`gate_head_stride=2*head_dim, gate_offset=head_dim`)
//     OR contiguous gate buffer (`gate_head_stride=head_dim, gate_offset=0`).
//     In-place safe (`out == attn_out`). 128-bit `float4` vectorized.
//     Grid: (batch_tokens, n_head, 1), Block: (min(256, next_pow2(head_dim / 4)).clamp(32, 256), 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_attn_gate_sigmoid_f32(
    const float* __restrict__ attn_out,       // [batch, n_head, head_dim]
    const float* __restrict__ gate_src,       // [batch, n_head, gate_head_stride]
    float* __restrict__ out,                  // [batch, n_head, head_dim] (may alias attn_out)
    uint32_t batch_tokens,
    uint32_t n_head,
    uint32_t head_dim,
    uint32_t gate_head_stride,
    uint32_t gate_offset) {
    const uint32_t tok = blockIdx.x;
    const uint32_t h   = blockIdx.y;
    if (tok >= batch_tokens || h >= n_head || head_dim == 0u) return;

    const size_t a_off = (static_cast<size_t>(tok) * n_head + h) * head_dim;
    const size_t g_off = (static_cast<size_t>(tok) * n_head + h) * gate_head_stride + gate_offset;
    const float* a_row = attn_out + a_off;
    const float* g_row = gate_src + g_off;
    float*       o_row = out      + a_off;

    if (((head_dim & 3u) == 0u)
        && is_aligned_16(a_row)
        && is_aligned_16(g_row)
        && is_aligned_16(o_row)) {
        const uint32_t vec_d = head_dim >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a_row);
        const float4* g4 = reinterpret_cast<const float4*>(g_row);
        float4*       o4 = reinterpret_cast<float4*>(o_row);
        #pragma unroll 1
        for (uint32_t i = threadIdx.x; i < vec_d; i += blockDim.x) {
            float4 a = a4[i];
            float4 g = __ldg(g4 + i);
            o4[i] = make_float4(
                a.x * fast_sigmoid_f32(g.x),
                a.y * fast_sigmoid_f32(g.y),
                a.z * fast_sigmoid_f32(g.z),
                a.w * fast_sigmoid_f32(g.w));
        }
        return;
    }

    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        o_row[d] = a_row[d] * fast_sigmoid_f32(__ldg(&g_row[d]));
    }
}

namespace {

// Orthogonal RoPE v2 exact FP64 frequency & sin/cos helper (zero libdevice/stack spills!).
// Supports scaling_kind: 0=None, 1=Linear, 2=Llama3Ntk, 3=Yarn (corr_dims + ramp + mscale)
// and forward (`is_inverse == 0`) or inverse (`is_inverse != 0`, DeepSeek-V4.1 `attn_derope`).
__device__ __forceinline__ void rope_v2_sincos_exact(
    const OfloRopeV2Params& p,
    uint32_t pos_u,
    uint32_t pair_idx,
    float& sa,
    float& ca) {
    const double base_d      = static_cast<double>(p.freq_base > 0.0f ? p.freq_base : 10000.0f);
    const double log2_base   = fast_log2_f64(base_d);
    const double log2_step   = (-2.0 / static_cast<double>(p.rope_dim)) * log2_base;
    const double base_inv    = (pair_idx == 0u) ? 1.0 : fast_exp2_f64(static_cast<double>(pair_idx) * log2_step);

    double inv_freq = base_inv;
    float  mscale   = 1.0f;

    if (p.scaling_kind == 1u) {
        // Linear scaling
        const double sc = (p.factor > 0.0f) ? static_cast<double>(p.factor) : 1.0;
        inv_freq = base_inv / sc;
    } else if (p.scaling_kind == 2u) {
        // Llama-3 smooth NTK-by-parts
        if (p.factor > 1.0f && p.orig_ctx > 0u) {
            const double old_ctx = static_cast<double>(p.orig_ctx);
            const double low_f   = static_cast<double>(p.low_freq_factor);
            const double high_f  = static_cast<double>(p.high_freq_factor);
            const double scale   = static_cast<double>(p.factor);
            const double wavelen = 6.28318530717958647693 / base_inv;
            const double low_wl  = old_ctx / low_f;
            const double high_wl = old_ctx / high_f;
            if (wavelen > low_wl) {
                inv_freq = base_inv / scale;
            } else if (wavelen >= high_wl && high_f > low_f) {
                const double smooth = (old_ctx / wavelen - low_f) / (high_f - low_f);
                inv_freq = (1.0 - smooth) * (base_inv / scale) + smooth * base_inv;
            }
        }
    } else if (p.scaling_kind == 3u) {
        // YaRN with exact ggml_rope_yarn_corr_dims
        const double scale       = (p.factor > 0.0f) ? static_cast<double>(p.factor) : 1.0;
        const double freq_scale  = 1.0 / scale;
        const double theta_inter = base_inv * freq_scale;
        inv_freq = theta_inter;
        const float base_af = (p.attn_factor > 0.0f) ? p.attn_factor : 1.0f;
        mscale = base_af;
        if (p.ext_factor != 0.0f && p.orig_ctx > 0u && p.beta_fast > 0.0f && p.beta_slow > 0.0f && log2_base > 0.0) {
            const double n_ctx_orig = static_cast<double>(p.orig_ctx);
            const double cd_fast = static_cast<double>(p.rope_dim)
                * fast_log2_f64(n_ctx_orig / (static_cast<double>(p.beta_fast) * 6.28318530717958647693))
                / (2.0 * log2_base);
            const double cd_slow = static_cast<double>(p.rope_dim)
                * fast_log2_f64(n_ctx_orig / (static_cast<double>(p.beta_slow) * 6.28318530717958647693))
                / (2.0 * log2_base);
            const double low   = fmax(0.0, floor(cd_fast));
            const double high  = fmin(static_cast<double>(p.rope_dim - 1u), ceil(cd_slow));
            const double denom = (low == high) ? 0.001 : (high - low);
            const double y     = (static_cast<double>(pair_idx) - low) / denom;
            const double ramp  = 1.0 - fmin(1.0, fmax(0.0, y));
            const double rmix  = ramp * static_cast<double>(p.ext_factor);
            inv_freq = theta_inter * (1.0 - rmix) + base_inv * rmix;
            if (scale > 1.0) {
                const float ln_scale = static_cast<float>(fast_log2_f64(scale) * 0.69314718055994530942);
                mscale = base_af * (1.0f + 0.1f * ln_scale);
            }
        }
    }

    double angle = static_cast<double>(pos_u) * inv_freq;
    if (p.is_inverse != 0u) {
        angle = -angle;
    }
    const double k = rint(angle * 0.15915494309189533577);
    const float ang_red = static_cast<float>(fma(-k, 6.28318530717958647693, angle));
    sincosf(ang_red, &sa, &ca);
    sa *= mscale;
    ca *= mscale;
}

__device__ __forceinline__ float nope_temp_scale_for_pos(const OfloRopeV2Params& p, uint32_t pos_u) {
    if (p.nope_temp_scale <= 0.0f || p.nope_floor_scale <= 0.0f) {
        return 1.0f;
    }
    const float bucket = floorf(static_cast<float>(pos_u) / p.nope_floor_scale);
    return fmaf(logf(bucket + 1.0f), p.nope_temp_scale, 1.0f);
}

} // namespace

// ===========================================================================
// 12. [Additive V2] Generalized QK-Norm (RMS or Parameter-Free L2) + Optional QKV Biases +
//     Orthogonal RoPE V2 (Normal/NeoX, rope_offset, YaRN corr_dims, Llama-3 NTK, NoPE Temp Scale) +
//     Paged KV Scatter Write.
//     Supports head_dim <= 512 cleanly (incl. DeepSeek-V4.1 head_dim=512, offset=448, rope_dim=64).
//     Grid: (batch_tokens, n_head + n_kv, 1), Block: (min(256, next_pow2(head_dim)).clamp(32, 256), 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_qk_norm_bias_rope_kv_write_v2(
    float* __restrict__ q,                    // [batch, n_head, head_dim]
    float* __restrict__ k,                    // [batch, n_kv, head_dim]
    float* __restrict__ v,                    // [batch, n_kv, head_dim] nullable (biased in-place if v_bias != null)
    const float* __restrict__ q_bias,         // [n_head * head_dim] nullable (Qwen2/GLM-4)
    const float* __restrict__ k_bias,         // [n_kv * head_dim] nullable
    const float* __restrict__ v_bias,         // [n_kv * head_dim] nullable
    const float* __restrict__ q_norm_weight,  // [head_dim] nullable (used when qk_norm_mode == 1)
    const float* __restrict__ k_norm_weight,  // [head_dim] nullable (used when qk_norm_mode == 1)
    void* __restrict__ k_cache_pool,          // Paged K pool nullable
    void* __restrict__ v_cache_pool,          // Paged V pool nullable
    uint16_t* __restrict__ k_scales_pool,     // Nullable
    uint16_t* __restrict__ v_scales_pool,     // Nullable
    const uint32_t* __restrict__ page_table,  // Nullable
    const uint32_t* __restrict__ positions,   // [batch] token positions
    uint32_t batch_tokens,
    uint32_t n_head,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t page_tokens,
    uint32_t qk_norm_mode,                    // 0=None, 1=WeightedRms, 2=ParameterFreeL2 (Llama-4)
    float rms_eps,
    float norm_weight_offset,
    OfloRopeV2Params rope,
    uint8_t kv_dtype) {
    const uint32_t tok = blockIdx.x;
    const uint32_t hy  = blockIdx.y;
    if (tok >= batch_tokens || head_dim == 0u || head_dim > 512u) return;

    const bool is_q  = (hy < n_head);
    const uint32_t h = is_q ? hy : (hy - n_head);
    if (!is_q && h >= n_kv) return;

    __shared__ float s_vec[512];
    __shared__ float s_red[32];
    __shared__ float s_kmax[32];
    __shared__ float s_vmax[32];

    const size_t q_off  = (static_cast<size_t>(tok) * n_head + h) * head_dim;
    const size_t kv_off = (static_cast<size_t>(tok) * n_kv   + h) * head_dim;
    float* target = is_q ? (q + q_off) : (k + kv_off);
    float* v_row  = (!is_q && v != nullptr) ? (v + kv_off) : nullptr;
    const float* bias_row = is_q
        ? ((q_bias != nullptr) ? (q_bias + static_cast<size_t>(h) * head_dim) : nullptr)
        : ((k_bias != nullptr) ? (k_bias + static_cast<size_t>(h) * head_dim) : nullptr);
    const float* vb_row = (!is_q && v_bias != nullptr)
        ? (v_bias + static_cast<size_t>(h) * head_dim)
        : nullptr;
    const float* nw = is_q ? q_norm_weight : k_norm_weight;
    const uint32_t pos_u = __ldg(&positions[tok]);

    const bool do_kv = (!is_q && k_cache_pool != nullptr && v_cache_pool != nullptr
                        && page_table != nullptr && v_row != nullptr);

    // Step 1: Load + optional Q/K bias (and optional V bias in-place) + sum of squares
    float sum_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float val = target[d];
        if (bias_row != nullptr) {
            val += __ldg(&bias_row[d]);
        }
        s_vec[d] = val;
        sum_sq = fmaf(val, val, sum_sq);

        if (v_row != nullptr && vb_row != nullptr) {
            v_row[d] += __ldg(&vb_row[d]);
        }
    }

    // Step 2: Optional per-head QK-norm (1=WeightedRms, 2=ParameterFreeL2)
    const bool do_weighted_rms = (qk_norm_mode == 1u && nw != nullptr);
    const bool do_l2_norm      = (qk_norm_mode == 2u);
    if (do_weighted_rms || do_l2_norm) {
        const float tot_sq  = block_reduce_sum_1sync(sum_sq, s_red);
        const float inv_rms = rsqrtf(tot_sq / static_cast<float>(head_dim) + rms_eps);
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const float w = do_weighted_rms ? (__ldg(&nw[d]) + norm_weight_offset) : 1.0f;
            s_vec[d] = (s_vec[d] * inv_rms) * w;
        }
    }
    __syncthreads();

    // Step 3: Orthogonal RoPE V2 on [rope_offset .. rope_offset + rope_dim) OR NoPE temp scale
    const uint32_t r_off   = rope.rope_offset;
    const uint32_t r_dim   = (rope.pairing != 0u && rope.rope_dim >= 2u && r_off + rope.rope_dim <= head_dim)
        ? rope.rope_dim
        : 0u;
    const uint32_t half_r  = r_dim >> 1;
    const float q_nope_sc  = (is_q && rope.pairing == 0u) ? nope_temp_scale_for_pos(rope, pos_u) : 1.0f;

    float local_kmax = 0.0f;
    float local_vmax = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float out_val = s_vec[d] * q_nope_sc;
        if (r_dim > 0u && d >= r_off && d < r_off + r_dim) {
            const uint32_t rel = d - r_off;
            uint32_t pair_idx  = 0u;
            bool is_second     = false;
            float x0 = 0.0f, x1 = 0.0f;
            if (rope.pairing == 1u) {
                // Normal interleaved (2i, 2i+1)
                pair_idx  = rel >> 1;
                is_second = (rel & 1u) != 0u;
                x0 = s_vec[r_off + pair_idx * 2u + 0u];
                x1 = s_vec[r_off + pair_idx * 2u + 1u];
            } else {
                // NeoX half-split (i, i + rope_dim/2)
                pair_idx  = (rel < half_r) ? rel : (rel - half_r);
                is_second = (rel >= half_r);
                x0 = s_vec[r_off + pair_idx];
                x1 = s_vec[r_off + pair_idx + half_r];
            }
            float sa, ca;
            rope_v2_sincos_exact(rope, pos_u, pair_idx, sa, ca);
            out_val = is_second ? fmaf(x0, sa, x1 * ca) : fmaf(x0, ca, -x1 * sa);
        }
        target[d] = out_val;
        if (do_kv) {
            local_kmax = fmaxf(local_kmax, fabsf(out_val));
            local_vmax = fmaxf(local_vmax, fabsf(v_row[d]));
        }
    }

    // Step 4: Optional paged KV cache scatter write
    if (do_kv) {
        uint32_t logical_page = 0u, slot_in_page = 0u;
        paged_slot_indices(pos_u, page_tokens, logical_page, slot_in_page);
        const uint32_t phys_page = __ldg(&page_table[logical_page]);
        const size_t head_slot_idx =
            (static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv + h;

        float k_inv_scale = 1.0f;
        float v_inv_scale = 1.0f;
        if (kv_dtype == OFLO_KV_FP8_E4M3 || kv_dtype == OFLO_KV_Q8_0) {
            const float max_q = (kv_dtype == OFLO_KV_FP8_E4M3) ? 448.0f : 127.0f;
            float ktot, vtot;
            block_reduce_max2_1sync(local_kmax, local_vmax, s_kmax, s_vmax, ktot, vtot);
            const float ks = fmaxf(ktot / max_q, 1e-8f);
            const float vs = fmaxf(vtot / max_q, 1e-8f);
            if (threadIdx.x == 0u) {
                if (k_scales_pool != nullptr) k_scales_pool[head_slot_idx] = f32_to_fp16_bits(ks);
                if (v_scales_pool != nullptr) v_scales_pool[head_slot_idx] = f32_to_fp16_bits(vs);
            }
            k_inv_scale = 1.0f / ks;
            v_inv_scale = 1.0f / vs;
        }
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const size_t elem_off = head_slot_idx * head_dim + d;
            store_kv_elem(k_cache_pool, elem_off, kv_dtype, target[d], k_inv_scale);
            store_kv_elem(v_cache_pool, elem_off, kv_dtype, v_row[d],  v_inv_scale);
        }
    }
}

// ===========================================================================
// 13. [Additive V2] Standalone In-Place Forward/Inverse RoPE V2
//     Zero SMEM, zero __syncthreads(), arbitrary head_dim & rope_offset (e.g.
//     DeepSeek-V4.1 q/kv/attn_derope with head_dim=512, offset=448, rope_dim=64).
//     Grid: (batch_tokens, n_head, 1), Block: (min(256, next_pow2(rope_dim/2)).clamp(32, 256), 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_rope_apply_v2_f32(
    float* __restrict__ data,               // [batch_tokens, n_head, head_dim] in-place
    const uint32_t* __restrict__ positions, // [batch_tokens]
    uint32_t batch_tokens,
    uint32_t n_head,
    uint32_t head_dim,
    OfloRopeV2Params rope) {
    const uint32_t tok = blockIdx.x;
    const uint32_t h   = blockIdx.y;
    if (tok >= batch_tokens || h >= n_head || head_dim == 0u) return;

    const uint32_t pos_u = __ldg(&positions[tok]);
    float* row = data + (static_cast<size_t>(tok) * n_head + h) * head_dim;

    if (rope.pairing == 0u) {
        const float sc = nope_temp_scale_for_pos(rope, pos_u);
        if (sc != 1.0f) {
            for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
                row[d] *= sc;
            }
        }
        return;
    }

    if (rope.rope_dim < 2u || rope.rope_offset + rope.rope_dim > head_dim) return;
    const uint32_t half_r = rope.rope_dim >> 1;

    for (uint32_t pair_idx = threadIdx.x; pair_idx < half_r; pair_idx += blockDim.x) {
        const uint32_t i0 = (rope.pairing == 1u)
            ? (rope.rope_offset + pair_idx * 2u)
            : (rope.rope_offset + pair_idx);
        const uint32_t i1 = (rope.pairing == 1u) ? (i0 + 1u) : (i0 + half_r);

        const float x0 = row[i0];
        const float x1 = row[i1];
        float sa, ca;
        rope_v2_sincos_exact(rope, pos_u, pair_idx, sa, ca);
        row[i0] = fmaf(x0, ca, -x1 * sa);
        row[i1] = fmaf(x0, sa,  x1 * ca);
    }
}

// ===========================================================================
// 14. [Additive] Post-Norm RMSNorm + Residual Add (Muse-Glimmer eps=1e-8 / GLM-4 / Gemma)
//     out[t, d] = residual_in[t, d] + (x[t, d] * rsqrt(mean(x[t]^2) + eps)) * (weight[d] + weight_offset)
//     In-place safe (out == residual_in or out == x). 128-bit float4 vectorized.
//     Grid: (batch_tokens, 1, 1), Block: (min(1024, next_pow2(hidden_dim)).clamp(32, 1024), 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_rmsnorm_residual_f32(
    const float* __restrict__ x,           // [batch_tokens, hidden_dim]
    const float* __restrict__ residual_in, // [batch_tokens, hidden_dim] nullable
    const float* __restrict__ weight,      // [hidden_dim] nullable
    float* __restrict__ out,               // [batch_tokens, hidden_dim]
    uint32_t batch_tokens,
    uint32_t hidden_dim,
    float eps,
    float weight_offset) {
    const uint32_t tok = blockIdx.x;
    if (tok >= batch_tokens || hidden_dim == 0u) return;

    __shared__ float s_red[32];

    const size_t row_off = static_cast<size_t>(tok) * hidden_dim;
    const float* x_row   = x + row_off;
    const float* r_row   = (residual_in != nullptr) ? (residual_in + row_off) : nullptr;
    float*       o_row   = out + row_off;
    const float  inv_h   = 1.0f / static_cast<float>(hidden_dim);

    const bool can_vec4 = ((hidden_dim & 3u) == 0u)
        && is_aligned_16(x_row)
        && is_aligned_16(o_row)
        && (r_row  == nullptr || is_aligned_16(r_row))
        && (weight == nullptr || is_aligned_16(weight));

    if (can_vec4) {
        const uint32_t vec_dim = hidden_dim >> 2;
        const uint32_t tid     = threadIdx.x;
        const uint32_t bdim    = blockDim.x;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* r4 = reinterpret_cast<const float4*>(r_row);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4*       o4 = reinterpret_cast<float4*>(o_row);
        const bool has_res = (r4 != nullptr);
        const bool has_w   = (w4 != nullptr);

        if (vec_dim <= bdim) {
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 w0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float sum_sq = 0.0f;
            if (tid < vec_dim) {
                v0 = x4[tid];
                sum_sq = sum_sq_f4(v0, 0.0f);
                if (has_w) w0 = __ldg(w4 + tid);
            }
            const float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_h + eps);
            if (tid < vec_dim) {
                float4 n0 = has_w ? scale_w_f4(v0, inv_rms, w0, weight_offset)
                                  : scale_f4(v0, inv_rms);
                o4[tid] = has_res ? add_f4(n0, r4[tid]) : n0;
            }
            return;
        }

        float sum_sq = 0.0f;
        #pragma unroll 1
        for (uint32_t i = tid; i < vec_dim; i += bdim) {
            sum_sq = sum_sq_f4(x4[i], sum_sq);
        }
        const float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_h + eps);
        #pragma unroll 1
        for (uint32_t i = tid; i < vec_dim; i += bdim) {
            float4 n = has_w ? scale_w_f4(x4[i], inv_rms, __ldg(w4 + i), weight_offset)
                             : scale_f4(x4[i], inv_rms);
            o4[i] = has_res ? add_f4(n, r4[i]) : n;
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        const float v = x_row[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red) * inv_h + eps);
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        const float w = (weight != nullptr) ? (__ldg(&weight[i]) + weight_offset) : 1.0f;
        const float n = (x_row[i] * inv_rms) * w;
        o_row[i] = (r_row != nullptr) ? (n + r_row[i]) : n;
    }
}

// ===========================================================================
// 15. [Additive] Logit Scale + Tanh Softcap (Muse-Glimmer / Gemma-2/3)
//     logits_out[i] = softcap * tanh((logits_in[i] * logit_scale) / softcap)
//     If softcap <= 0.0f, applies only `logits_in[i] * logit_scale`.
//     In-place safe. 128-bit float4 vectorized.
//     Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_logit_scale_softcap_f32(
    const float* __restrict__ logits_in,
    float* __restrict__ logits_out,
    uint32_t total_elems,
    float logit_scale,
    float softcap) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const bool do_cap     = (softcap > 0.0f);
    const float inv_cap   = do_cap ? (1.0f / softcap) : 1.0f;

    auto apply = [&] __device__ (float v) -> float {
        v *= logit_scale;
        return do_cap ? (softcap * tanhf(v * inv_cap)) : v;
    };

    if (is_aligned_16(logits_in) && is_aligned_16(logits_out)) {
        const uint32_t vec_n = total_elems >> 2;
        const float4* in4  = reinterpret_cast<const float4*>(logits_in);
        float4*       out4 = reinterpret_cast<float4*>(logits_out);
        for (uint32_t i = tid; i < vec_n; i += stride) {
            const float4 v = in4[i];
            out4[i] = make_float4(apply(v.x), apply(v.y), apply(v.z), apply(v.w));
        }
        const uint32_t tail_start = vec_n << 2;
        for (uint32_t i = tail_start + tid; i < total_elems; i += stride) {
            logits_out[i] = apply(logits_in[i]);
        }
        return;
    }

    for (uint32_t i = tid; i < total_elems; i += stride) {
        logits_out[i] = apply(logits_in[i]);
    }
}

// ===========================================================================
// 16. [Additive] DeepSeek-V4 / V4.1 4-Stream mHC Mix + Sinkhorn-20
//     Exact match to `deepseek4.cpp:365-455`:
//       pre[dst]  = sigmoid(mixes[dst]     * scale[0] + base[dst])     + hc_eps
//       post[dst] = 2.0f * sigmoid(mixes[4 + dst] * scale[1] + base[4 + dst])
//       comb[src, dst] (idx = src * 4 + dst):
//         1) affine: mixes[8 + idx] * scale[2] + base[8 + idx]
//         2) row softmax over dst (each src in 0..3)
//         3) add hc_eps
//         4) norm_cols (sum over src, + hc_eps, divide)
//         5) repeat (sinkhorn_iters - 1) times: norm_rows (sum over dst, + hc_eps) then norm_cols
//     1 warp per token (lanes 0..15 hold the 4x4 matrix in registers -> 0 SMEM, STACK:0 LOCAL:0!).
//     Grid: (batch_tokens, 1, 1), Block: (32, 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_dsv41_hc_mix_f32(
    const float* __restrict__ mixes,    // [batch_tokens, 24]
    const float* __restrict__ hc_scale, // [3]
    const float* __restrict__ hc_base,  // [24]
    float* __restrict__ pre_out,        // [batch_tokens, 4]
    float* __restrict__ post_out,       // [batch_tokens, 4]
    float* __restrict__ comb_out,       // [batch_tokens, 16] (idx = src*4 + dst)
    uint32_t batch_tokens,
    float hc_eps,
    uint32_t sinkhorn_iters) {
    const uint32_t tok = blockIdx.x;
    if (tok >= batch_tokens) return;

    const uint32_t lane = threadIdx.x & 31u;
    const float* m_row  = mixes + static_cast<size_t>(tok) * 24u;

    const float sc_pre  = __ldg(&hc_scale[0]);
    const float sc_post = __ldg(&hc_scale[1]);
    const float sc_comb = __ldg(&hc_scale[2]);

    // Pre & Post weights (lanes 0..3)
    if (lane < 4u) {
        const float pre_v  = fast_sigmoid_f32(fmaf(m_row[lane],      sc_pre,  __ldg(&hc_base[lane])))      + hc_eps;
        const float post_v = 2.0f * fast_sigmoid_f32(fmaf(m_row[4u + lane], sc_post, __ldg(&hc_base[4u + lane])));
        pre_out[static_cast<size_t>(tok) * 4u + lane]  = pre_v;
        post_out[static_cast<size_t>(tok) * 4u + lane] = post_v;
    }

    // 4x4 Sinkhorn matrix in lanes 0..15: lane = src * 4 + dst
    float c = (lane < 16u)
        ? fmaf(m_row[8u + lane], sc_comb, __ldg(&hc_base[8u + lane]))
        : 0.0f;

    // Step 1: Row softmax over dst (groups of 4 consecutive lanes: xor 1, xor 2)
    float rmax = c;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    c = (lane < 16u) ? expf(c - rmax) : 0.0f;
    float rsum = c;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    c = (lane < 16u) ? (c / rsum + hc_eps) : 0.0f;

    // Step 2: Initial norm_cols (sum over src: xor 4, xor 8)
    auto norm_cols = [&] __device__ () {
        float csum = c;
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
        c = (lane < 16u) ? (c / (csum + hc_eps)) : 0.0f;
    };
    auto norm_rows = [&] __device__ () {
        float sum_r = c;
        sum_r += __shfl_xor_sync(0xFFFFFFFFu, sum_r, 1);
        sum_r += __shfl_xor_sync(0xFFFFFFFFu, sum_r, 2);
        c = (lane < 16u) ? (c / (sum_r + hc_eps)) : 0.0f;
    };

    if (sinkhorn_iters > 0u) {
        norm_cols();
        for (uint32_t it = 1u; it < sinkhorn_iters; ++it) {
            norm_rows();
            norm_cols();
        }
    }

    if (lane < 16u) {
        comb_out[static_cast<size_t>(tok) * 16u + lane] = c;
    }
}

// ===========================================================================
// 17. [Additive] DeepSeek-V4 / V4.1 4-Stream mHC Pre-Collapse
//     out[t, d] = sum_{s=0..3} pre_weights[t, s] * streams_in[t, s, d]
//     Grid: (ceil(d_model / 4 / 256).max(1), batch_tokens, 1), Block: (256, 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_dsv41_hc_pre_f32(
    const float* __restrict__ streams_in,  // [batch_tokens, 4, d_model]
    const float* __restrict__ pre_weights, // [batch_tokens, 4]
    float* __restrict__ out,               // [batch_tokens, d_model]
    uint32_t batch_tokens,
    uint32_t d_model) {
    const uint32_t t = blockIdx.y;
    if (t >= batch_tokens || d_model == 0u) return;

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const float* s_in = streams_in  + static_cast<size_t>(t) * 4u * d_model;
    const float* pw   = pre_weights + static_cast<size_t>(t) * 4u;
    float*       o    = out         + static_cast<size_t>(t) * d_model;

    const float w0 = __ldg(&pw[0]);
    const float w1 = __ldg(&pw[1]);
    const float w2 = __ldg(&pw[2]);
    const float w3 = __ldg(&pw[3]);

    if (((d_model & 3u) == 0u) && is_aligned_16(s_in) && is_aligned_16(o)) {
        const uint32_t vec_d = d_model >> 2;
        const float4* s0 = reinterpret_cast<const float4*>(s_in);
        const float4* s1 = s0 + vec_d;
        const float4* s2 = s1 + vec_d;
        const float4* s3 = s2 + vec_d;
        float4*       o4 = reinterpret_cast<float4*>(o);
        for (uint32_t i = tid; i < vec_d; i += stride) {
            o4[i] = fma_s_f4(w3, s3[i], fma_s_f4(w2, s2[i], fma_s_f4(w1, s1[i], scale_f4(s0[i], w0))));
        }
        return;
    }

    for (uint32_t d = tid; d < d_model; d += stride) {
        o[d] = fmaf(w3, s_in[3u * d_model + d],
               fmaf(w2, s_in[2u * d_model + d],
               fmaf(w1, s_in[1u * d_model + d], w0 * s_in[d])));
    }
}

// ===========================================================================
// 18. [Additive] DeepSeek-V4 / V4.1 4-Stream mHC Post-Update
//     Exact match to `deepseek4.cpp:469-485`:
//       streams_out[t, dst, d] = post_weights[t, dst] * x[t, d]
//                              + sum_{src=0..3} comb[t, src*4 + dst] * residual[t, src, d]
//     In-place safe (streams_out == residual). 128-bit float4 vectorized, STACK:0 LOCAL:0.
//     Grid: (ceil(d_model / 4 / 256).max(1), batch_tokens, 1), Block: (256, 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_dsv41_hc_post_f32(
    const float* __restrict__ x,            // [batch_tokens, d_model]
    const float* __restrict__ residual,     // [batch_tokens, 4, d_model]
    const float* __restrict__ post_weights, // [batch_tokens, 4]
    const float* __restrict__ comb,         // [batch_tokens, 16] (comb[src*4 + dst])
    float* __restrict__ streams_out,        // [batch_tokens, 4, d_model] (may alias residual)
    uint32_t batch_tokens,
    uint32_t d_model) {
    const uint32_t t = blockIdx.y;
    if (t >= batch_tokens || d_model == 0u) return;

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const float* x_row  = x            + static_cast<size_t>(t) * d_model;
    const float* r_base = residual     + static_cast<size_t>(t) * 4u * d_model;
    float*       o_base = streams_out  + static_cast<size_t>(t) * 4u * d_model;
    const float* pw     = post_weights + static_cast<size_t>(t) * 4u;
    const float* cm     = comb         + static_cast<size_t>(t) * 16u;

    const float p0 = __ldg(&pw[0]), p1 = __ldg(&pw[1]), p2 = __ldg(&pw[2]), p3 = __ldg(&pw[3]);
    // comb[src * 4 + dst]: load column dst = 0..3
    const float c00 = __ldg(&cm[0]),  c10 = __ldg(&cm[4]),  c20 = __ldg(&cm[8]),  c30 = __ldg(&cm[12]);
    const float c01 = __ldg(&cm[1]),  c11 = __ldg(&cm[5]),  c21 = __ldg(&cm[9]),  c31 = __ldg(&cm[13]);
    const float c02 = __ldg(&cm[2]),  c12 = __ldg(&cm[6]),  c22 = __ldg(&cm[10]), c32 = __ldg(&cm[14]);
    const float c03 = __ldg(&cm[3]),  c13 = __ldg(&cm[7]),  c23 = __ldg(&cm[11]), c33 = __ldg(&cm[15]);

    if (((d_model & 3u) == 0u) && is_aligned_16(x_row) && is_aligned_16(r_base) && is_aligned_16(o_base)) {
        const uint32_t vec_d = d_model >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* r0 = reinterpret_cast<const float4*>(r_base);
        const float4* r1 = r0 + vec_d;
        const float4* r2 = r1 + vec_d;
        const float4* r3 = r2 + vec_d;
        float4*       o0 = reinterpret_cast<float4*>(o_base);
        float4*       o1 = o0 + vec_d;
        float4*       o2 = o1 + vec_d;
        float4*       o3 = o2 + vec_d;

        #pragma unroll 1
        for (uint32_t i = tid; i < vec_d; i += stride) {
            const float4 xv = __ldg(x4 + i);
            const float4 v0 = r0[i];
            const float4 v1 = r1[i];
            const float4 v2 = r2[i];
            const float4 v3 = r3[i];

            o0[i] = fma_s_f4(c30, v3, fma_s_f4(c20, v2, fma_s_f4(c10, v1, fma_s_f4(c00, v0, scale_f4(xv, p0)))));
            o1[i] = fma_s_f4(c31, v3, fma_s_f4(c21, v2, fma_s_f4(c11, v1, fma_s_f4(c01, v0, scale_f4(xv, p1)))));
            o2[i] = fma_s_f4(c32, v3, fma_s_f4(c22, v2, fma_s_f4(c12, v1, fma_s_f4(c02, v0, scale_f4(xv, p2)))));
            o3[i] = fma_s_f4(c33, v3, fma_s_f4(c23, v2, fma_s_f4(c13, v1, fma_s_f4(c03, v0, scale_f4(xv, p3)))));
        }
        return;
    }

    for (uint32_t d = tid; d < d_model; d += stride) {
        const float xv = __ldg(&x_row[d]);
        const float v0 = r_base[d];
        const float v1 = r_base[1u * d_model + d];
        const float v2 = r_base[2u * d_model + d];
        const float v3 = r_base[3u * d_model + d];

        o_base[d]                = fmaf(c30, v3, fmaf(c20, v2, fmaf(c10, v1, fmaf(c00, v0, p0 * xv))));
        o_base[1u * d_model + d] = fmaf(c31, v3, fmaf(c21, v2, fmaf(c11, v1, fmaf(c01, v0, p1 * xv))));
        o_base[2u * d_model + d] = fmaf(c32, v3, fmaf(c22, v2, fmaf(c12, v1, fmaf(c02, v0, p2 * xv))));
        o_base[3u * d_model + d] = fmaf(c33, v3, fmaf(c23, v2, fmaf(c13, v1, fmaf(c03, v0, p3 * xv))));
    }
}

namespace {

__device__ __forceinline__ float gelu_tanh_scalar_f32(float x) {
    // Exact Hendrycks & Gimpel (2016) tanh GELU approximation:
    // 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCubicCoeff  = 0.044715f;
    const float inner = kSqrt2OverPi * fmaf(kCubicCoeff * x * x, x, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

} // namespace

// ===========================================================================
// 19. [Additive] Standard LayerNorm (FP32 exact 2-pass mean + variance, optional
//     residual add, optional weight, optional bias).
//     In-place safe (`out == x` or `out == residual_in`).
//     128-bit `float4` register-cached single-read fast path up to hidden_dim <= 4 * blockDim.x,
//     separate SMEM reduction slots for mean & variance (zero barrier hazards), STACK:0 LOCAL:0.
//     Grid: (batch_tokens, 1, 1), Block: (min(1024, next_pow2(hidden_dim)).clamp(32, 1024), 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_layernorm_f32(
    const float* __restrict__ x,            // [batch_tokens, hidden_dim]
    const float* __restrict__ residual_in,  // [batch_tokens, hidden_dim] nullable
    const float* __restrict__ weight,       // [hidden_dim] nullable (if null, weight = 1.0)
    const float* __restrict__ bias,         // [hidden_dim] nullable (if null, bias = 0.0)
    float* __restrict__ out,                // [batch_tokens, hidden_dim]
    float* __restrict__ residual_out,       // [batch_tokens, hidden_dim] nullable
    uint32_t batch_tokens,
    uint32_t hidden_dim,
    float eps) {
    const uint32_t tok = blockIdx.x;
    if (tok >= batch_tokens || hidden_dim == 0u) return;

    __shared__ float s_red_mean[32];
    __shared__ float s_red_var[32];

    const size_t row_off = static_cast<size_t>(tok) * hidden_dim;
    const float* x_row   = x + row_off;
    const float* r_row   = (residual_in  != nullptr) ? (residual_in  + row_off) : nullptr;
    float*       o_row   = out + row_off;
    float*       ro_row  = (residual_out != nullptr) ? (residual_out + row_off) : nullptr;
    const float  inv_h   = 1.0f / static_cast<float>(hidden_dim);

    const bool can_vec4 = ((hidden_dim & 3u) == 0u)
        && is_aligned_16(x_row)
        && is_aligned_16(o_row)
        && (r_row  == nullptr || is_aligned_16(r_row))
        && (weight == nullptr || is_aligned_16(weight))
        && (bias   == nullptr || is_aligned_16(bias))
        && (ro_row == nullptr || is_aligned_16(ro_row));

    if (can_vec4) {
        const uint32_t vec_dim = hidden_dim >> 2;
        const uint32_t tid     = threadIdx.x;
        const uint32_t bdim    = blockDim.x;
        const float4* x4  = reinterpret_cast<const float4*>(x_row);
        const float4* r4  = reinterpret_cast<const float4*>(r_row);
        const float4* w4  = reinterpret_cast<const float4*>(weight);
        const float4* b4  = reinterpret_cast<const float4*>(bias);
        float4*       o4  = reinterpret_cast<float4*>(o_row);
        float4*       ro4 = reinterpret_cast<float4*>(ro_row);
        const bool has_res = (r4 != nullptr);
        const bool wr_res  = has_res && (ro4 != nullptr);
        const bool has_w   = (w4 != nullptr);
        const bool has_b   = (b4 != nullptr);

        if (vec_dim <= bdim) {
            // 1 float4/thread register-cached fast path (covers hidden_dim <= 4096 at 1024t)
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 w0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sum_v = 0.0f;
            if (tid < vec_dim) {
                v0 = x4[tid];
                if (has_res) {
                    v0 = add_f4(v0, r4[tid]);
                    if (wr_res) ro4[tid] = v0;
                }
                sum_v = (v0.x + v0.y) + (v0.z + v0.w);
                if (has_w) w0 = __ldg(w4 + tid);
                if (has_b) b0 = __ldg(b4 + tid);
            }
            const float mean = block_reduce_sum_1sync(sum_v, s_red_mean) * inv_h;

            float sum_sq = 0.0f;
            float4 d0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tid < vec_dim) {
                d0 = make_float4(v0.x - mean, v0.y - mean, v0.z - mean, v0.w - mean);
                sum_sq = sum_sq_f4(d0, 0.0f);
            }
            const float inv_std = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red_var) * inv_h + eps);
            if (tid < vec_dim) {
                o4[tid] = make_float4(
                    fmaf(d0.x * inv_std, w0.x, b0.x),
                    fmaf(d0.y * inv_std, w0.y, b0.y),
                    fmaf(d0.z * inv_std, w0.z, b0.z),
                    fmaf(d0.w * inv_std, w0.w, b0.w));
            }
            return;
        }

        // Streaming float4 path for hidden_dim > 4 * blockDim.x
        float sum_v = 0.0f;
        #pragma unroll 1
        for (uint32_t i = tid; i < vec_dim; i += bdim) {
            float4 v = x4[i];
            if (has_res) {
                v = add_f4(v, r4[i]);
                if (wr_res) ro4[i] = v;
            }
            sum_v += (v.x + v.y) + (v.z + v.w);
        }
        const float mean = block_reduce_sum_1sync(sum_v, s_red_mean) * inv_h;

        float sum_sq = 0.0f;
        #pragma unroll 1
        for (uint32_t i = tid; i < vec_dim; i += bdim) {
            float4 v = has_res ? (wr_res ? ro4[i] : add_f4(x4[i], r4[i])) : x4[i];
            float4 d = make_float4(v.x - mean, v.y - mean, v.z - mean, v.w - mean);
            sum_sq = sum_sq_f4(d, sum_sq);
        }
        const float inv_std = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red_var) * inv_h + eps);

        #pragma unroll 1
        for (uint32_t i = tid; i < vec_dim; i += bdim) {
            float4 v = has_res ? (wr_res ? ro4[i] : add_f4(x4[i], r4[i])) : x4[i];
            float4 w = has_w ? __ldg(w4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 b = has_b ? __ldg(b4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            o4[i] = make_float4(
                fmaf((v.x - mean) * inv_std, w.x, b.x),
                fmaf((v.y - mean) * inv_std, w.y, b.y),
                fmaf((v.z - mean) * inv_std, w.z, b.z),
                fmaf((v.w - mean) * inv_std, w.w, b.w));
        }
        return;
    }

    // Scalar fallback for unaligned pointers or non-multiple-of-4 hidden_dim
    float sum_v = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = x_row[i];
        if (r_row != nullptr) {
            v += r_row[i];
            if (ro_row != nullptr) ro_row[i] = v;
        }
        sum_v += v;
    }
    const float mean = block_reduce_sum_1sync(sum_v, s_red_mean) * inv_h;

    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = (r_row != nullptr)
            ? ((ro_row != nullptr) ? ro_row[i] : (x_row[i] + r_row[i]))
            : x_row[i];
        float d = v - mean;
        sum_sq = fmaf(d, d, sum_sq);
    }
    const float inv_std = rsqrtf(block_reduce_sum_1sync(sum_sq, s_red_var) * inv_h + eps);

    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = (r_row != nullptr)
            ? ((ro_row != nullptr) ? ro_row[i] : (x_row[i] + r_row[i]))
            : x_row[i];
        float w = (weight != nullptr) ? __ldg(&weight[i]) : 1.0f;
        float b = (bias   != nullptr) ? __ldg(&bias[i])   : 0.0f;
        o_row[i] = fmaf((v - mean) * inv_std, w, b);
    }
}

// ===========================================================================
// 20. [Additive] Tanh-Approximated GELU (`out[i] = gelu_tanh(x[i])`)
//     In-place safe (`out == x`). 128-bit float4 vectorized, STACK:0 LOCAL:0.
//     Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_gelu_tanh_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t total_elems) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    if (is_aligned_16(x) && is_aligned_16(out)) {
        const uint32_t vec_n = total_elems >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4*       o4 = reinterpret_cast<float4*>(out);
        for (uint32_t i = tid; i < vec_n; i += stride) {
            const float4 v = x4[i];
            o4[i] = make_float4(
                gelu_tanh_scalar_f32(v.x),
                gelu_tanh_scalar_f32(v.y),
                gelu_tanh_scalar_f32(v.z),
                gelu_tanh_scalar_f32(v.w));
        }
        const uint32_t tail_start = vec_n << 2;
        for (uint32_t i = tail_start + tid; i < total_elems; i += stride) {
            out[i] = gelu_tanh_scalar_f32(x[i]);
        }
        return;
    }

    for (uint32_t i = tid; i < total_elems; i += stride) {
        out[i] = gelu_tanh_scalar_f32(x[i]);
    }
}

// ===========================================================================
// 21. [Additive] Fused GeGLU (`out[i] = gelu_tanh(gate[i]) * up[i]`)
//     In-place safe (`out == gate` or `out == up`). 128-bit float4 vectorized, STACK:0 LOCAL:0.
//     Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)
// ===========================================================================
extern "C" __global__ void oflo_geglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t total_elems) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    if (is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out)) {
        const uint32_t vec_n = total_elems >> 2;
        const float4* g4 = reinterpret_cast<const float4*>(gate);
        const float4* u4 = reinterpret_cast<const float4*>(up);
        float4*       o4 = reinterpret_cast<float4*>(out);
        for (uint32_t i = tid; i < vec_n; i += stride) {
            const float4 gv = g4[i];
            const float4 uv = u4[i];
            o4[i] = make_float4(
                gelu_tanh_scalar_f32(gv.x) * uv.x,
                gelu_tanh_scalar_f32(gv.y) * uv.y,
                gelu_tanh_scalar_f32(gv.z) * uv.z,
                gelu_tanh_scalar_f32(gv.w) * uv.w);
        }
        const uint32_t tail_start = vec_n << 2;
        for (uint32_t i = tail_start + tid; i < total_elems; i += stride) {
            out[i] = gelu_tanh_scalar_f32(gate[i]) * up[i];
        }
        return;
    }

    for (uint32_t i = tid; i < total_elems; i += stride) {
        out[i] = gelu_tanh_scalar_f32(gate[i]) * up[i];
    }
}
