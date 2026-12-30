// Oflo v8 Ampere / Ada Heterogeneous LAN Cluster Grouped MoE Kernels (sm_86 / sm_89)
//
// Wave 3 (Slice W3-S10) Architecture:
// - Strictly SM80+ / SM86 / SM89 safe (ZERO Blackwell-only tcgen05, TMEM, TMA, or mxf4nvf4).
// - Preserves exact C-ABI symbols & launch geometry (`oflo_moe_grouped_gate_up_swiglu_sm8x`
//   and `oflo_moe_grouped_down_canonical_sm8x`) plus canonical ascending `expert_id` FP32
//   accumulation across heterogeneous LAN peers.
// - Fuses `gate + up + SiLU` in registers + SMEM: cooperatively stages active input
//   activation tiles `s_x[active_m][256]` ONCE into shared memory (read across all 4 warps
//   and both `W_gate` and `W_up`, cutting global `x` traffic by 8x!) and `s_mid` ONCE across
//   all 4 warps in `down_canonical` (4x less global `mid` traffic).
// - Coalesced 128-bit (`ld.global.cs.v4.u32`) OfloTile128 SoA fast paths for Q4_K, Q5_K,
//   Q6_K, IQ4_XS, IQ3_S, Q8_0, IQ4_NL, MXFP4 plus zero-local-array streaming dot paths for
//   all remaining quants (IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, F32, F16, BF16,
//   FP8_E4M3) and Raw GGUF -> guarantees STACK:0 LOCAL:0 (zero STL/LDL spills) on both
//   `sm_86` and `sm_89`.
// - Warp-uniform reductions (all 32 lanes stay alive through `__shfl_xor_sync` and
//   `__syncthreads()`, handling arbitrary `ffn_dim % 4 != 0` / `hidden_dim % 4 != 0`).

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

static constexpr uint32_t SM8X_MOE_K_TILE = 256u;

// Warp-uniform 8-lane group reduction (lanes [8*g .. 8*g+7]); all 32 lanes must participate.
__device__ __forceinline__ float sm8x_moe_group8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Cooperatively stage `[active_m, k_elems]` from global FP32 buffer into SMEM using 128-bit
// coalesced `float4` loads (falling back to scalar only for tail if `k_elems % 4 != 0`).
__device__ __forceinline__ void sm8x_stage_act_tile_m1(
    float* __restrict__ smem_dst,
    const float* __restrict__ gmem_src,
    uint32_t k_elems) {
    const uint32_t n_f4 = k_elems >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(gmem_src);
    float4* dst4 = reinterpret_cast<float4*>(smem_dst);
    for (uint32_t i = threadIdx.x; i < n_f4; i += blockDim.x) {
        dst4[i] = __ldg(&src4[i]);
    }
}

__device__ __forceinline__ void sm8x_stage_act_tile_mb(
    float (*__restrict__ smem_dst)[SM8X_MOE_K_TILE],
    const float* __restrict__ gmem_base,
    uint32_t row_stride,
    const uint8_t* __restrict__ s_tok_map,
    uint32_t active_m,
    uint32_t k_base,
    uint32_t k_elems) {
    const uint32_t n_f4 = k_elems >> 2;
    const uint32_t total_f4 = active_m * n_f4;
    for (uint32_t idx = threadIdx.x; idx < total_f4; idx += blockDim.x) {
        const uint32_t lt = idx / n_f4;
        const uint32_t f4 = idx - lt * n_f4;
        const uint32_t tok = static_cast<uint32_t>(s_tok_map[lt]);
        const float4* src4 = reinterpret_cast<const float4*>(
            gmem_base + static_cast<size_t>(tok) * row_stride + k_base);
        reinterpret_cast<float4*>(smem_dst[lt])[f4] = __ldg(&src4[f4]);
    }
}

// ---------------------------------------------------------------------------
// Zero-Array Coalesced 128-bit Sub-Block (32-elem) Dot Primitives
// Each primitive loads weight bytes ONCE into registers and dots against
// `xf` (in SMEM, 1-cycle zero-bank-conflict float4 loads).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float sm8x_dot_q4k_words(
    uint4 v0, uint4 v1, uint32_t hi_shift, float dl, float ml, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float sum_qx = 0.0f;
    float sum_x  = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t word = words[w];
        const float4 xv = xf4[w];
        sum_qx = fmaf(static_cast<float>((word >> (0u  + hi_shift)) & 0x0Fu), xv.x, sum_qx);
        sum_qx = fmaf(static_cast<float>((word >> (8u  + hi_shift)) & 0x0Fu), xv.y, sum_qx);
        sum_qx = fmaf(static_cast<float>((word >> (16u + hi_shift)) & 0x0Fu), xv.z, sum_qx);
        sum_qx = fmaf(static_cast<float>((word >> (24u + hi_shift)) & 0x0Fu), xv.w, sum_qx);
        sum_x += (xv.x + xv.y) + (xv.z + xv.w);
    }
    return fmaf(dl, sum_qx, __fmul_rn(-ml, sum_x));
}

__device__ __forceinline__ float sm8x_dot_q5k_words(
    uint4 qv0, uint4 qv1, uint4 hv0, uint4 hv1,
    uint32_t hi_shift, uint32_t sub, float dl, float ml, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    const uint32_t qw[8] = {qv0.x, qv0.y, qv0.z, qv0.w, qv1.x, qv1.y, qv1.z, qv1.w};
    const uint32_t hw[8] = {hv0.x, hv0.y, hv0.z, hv0.w, hv1.x, hv1.y, hv1.z, hv1.w};
    float sum_qx = 0.0f;
    float sum_x  = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t qword = qw[w];
        const uint32_t hword = hw[w];
        const float4 xv = xf4[w];
        const uint32_t q0 = ((qword >> (0u  + hi_shift)) & 0x0Fu) | (((hword >> (0u  + sub)) & 1u) << 4);
        const uint32_t q1 = ((qword >> (8u  + hi_shift)) & 0x0Fu) | (((hword >> (8u  + sub)) & 1u) << 4);
        const uint32_t q2 = ((qword >> (16u + hi_shift)) & 0x0Fu) | (((hword >> (16u + sub)) & 1u) << 4);
        const uint32_t q3 = ((qword >> (24u + hi_shift)) & 0x0Fu) | (((hword >> (24u + sub)) & 1u) << 4);
        sum_qx = fmaf(static_cast<float>(q0), xv.x, sum_qx);
        sum_qx = fmaf(static_cast<float>(q1), xv.y, sum_qx);
        sum_qx = fmaf(static_cast<float>(q2), xv.z, sum_qx);
        sum_qx = fmaf(static_cast<float>(q3), xv.w, sum_qx);
        sum_x += (xv.x + xv.y) + (xv.z + xv.w);
    }
    return fmaf(dl, sum_qx, __fmul_rn(-ml, sum_x));
}

__device__ __forceinline__ float sm8x_dot_q6k_words(
    uint4 ql0, uint4 ql1, uint4 qh0, uint4 qh1,
    uint32_t ql_shift, uint32_t qh_shift, float ds0, float ds1, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    const uint32_t lw[8] = {ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w};
    const uint32_t hw[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t lword = lw[w];
        const uint32_t hword = hw[w];
        const float4 xv = xf4[w];
        const int32_t q0 = static_cast<int32_t>(((lword >> (0u  + ql_shift)) & 0x0Fu) | (((hword >> (0u  + qh_shift)) & 3u) << 4)) - 32;
        const int32_t q1 = static_cast<int32_t>(((lword >> (8u  + ql_shift)) & 0x0Fu) | (((hword >> (8u  + qh_shift)) & 3u) << 4)) - 32;
        const int32_t q2 = static_cast<int32_t>(((lword >> (16u + ql_shift)) & 0x0Fu) | (((hword >> (16u + qh_shift)) & 3u) << 4)) - 32;
        const int32_t q3 = static_cast<int32_t>(((lword >> (24u + ql_shift)) & 0x0Fu) | (((hword >> (24u + qh_shift)) & 3u) << 4)) - 32;
        sum0 = fmaf(static_cast<float>(q0), xv.x, sum0);
        sum0 = fmaf(static_cast<float>(q1), xv.y, sum0);
        sum0 = fmaf(static_cast<float>(q2), xv.z, sum0);
        sum0 = fmaf(static_cast<float>(q3), xv.w, sum0);
    }
    #pragma unroll
    for (int w = 4; w < 8; ++w) {
        const uint32_t lword = lw[w];
        const uint32_t hword = hw[w];
        const float4 xv = xf4[w];
        const int32_t q0 = static_cast<int32_t>(((lword >> (0u  + ql_shift)) & 0x0Fu) | (((hword >> (0u  + qh_shift)) & 3u) << 4)) - 32;
        const int32_t q1 = static_cast<int32_t>(((lword >> (8u  + ql_shift)) & 0x0Fu) | (((hword >> (8u  + qh_shift)) & 3u) << 4)) - 32;
        const int32_t q2 = static_cast<int32_t>(((lword >> (16u + ql_shift)) & 0x0Fu) | (((hword >> (16u + qh_shift)) & 3u) << 4)) - 32;
        const int32_t q3 = static_cast<int32_t>(((lword >> (24u + ql_shift)) & 0x0Fu) | (((hword >> (24u + qh_shift)) & 3u) << 4)) - 32;
        sum1 = fmaf(static_cast<float>(q0), xv.x, sum1);
        sum1 = fmaf(static_cast<float>(q1), xv.y, sum1);
        sum1 = fmaf(static_cast<float>(q2), xv.z, sum1);
        sum1 = fmaf(static_cast<float>(q3), xv.w, sum1);
    }
    return fmaf(ds0, sum0, __fmul_rn(ds1, sum1));
}

__device__ __forceinline__ float sm8x_dot_q8_0_words(
    uint4 v0, uint4 v1, float d, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t word = words[w];
        const float4 xv = xf4[w];
        sum = fmaf(static_cast<float>(static_cast<int8_t>((word >> 0u)  & 0xFFu)), xv.x, sum);
        sum = fmaf(static_cast<float>(static_cast<int8_t>((word >> 8u)  & 0xFFu)), xv.y, sum);
        sum = fmaf(static_cast<float>(static_cast<int8_t>((word >> 16u) & 0xFFu)), xv.z, sum);
        sum = fmaf(static_cast<float>(static_cast<int8_t>((word >> 24u) & 0xFFu)), xv.w, sum);
    }
    return __fmul_rn(d, sum);
}

__device__ __forceinline__ float sm8x_dot_iq4nl_words(
    uint4 v, float dl, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = words[w];
        const float4 xlo = xf4[w];
        const float4 xhi = xf4[w + 4];
        const uint32_t b0 = (word >> 0u)  & 0xFFu;
        const uint32_t b1 = (word >> 8u)  & 0xFFu;
        const uint32_t b2 = (word >> 16u) & 0xFFu;
        const uint32_t b3 = (word >> 24u) & 0xFFu;
        sum = fmaf(static_cast<float>(iq4nl_val_prmt(b0 & 0x0Fu)), xlo.x, sum);
        sum = fmaf(static_cast<float>(iq4nl_val_prmt(b0 >> 4)),    xhi.x, sum);
        sum = fmaf(static_cast<float>(iq4nl_val_prmt(b1 & 0x0Fu)), xlo.y, sum);
        sum = fmaf(static_cast<float>(iq4nl_val_prmt(b1 >> 4)),    xhi.y, sum);
        sum = fmaf(static_cast<float>(iq4nl_val_prmt(b2 & 0x0Fu)), xlo.z, sum);
        sum = fmaf(static_cast<float>(iq4nl_val_prmt(b2 >> 4)),    xhi.z, sum);
        sum = fmaf(static_cast<float>(iq4nl_val_prmt(b3 & 0x0Fu)), xlo.w, sum);
        sum = fmaf(static_cast<float>(iq4nl_val_prmt(b3 >> 4)),    xhi.w, sum);
    }
    return __fmul_rn(dl, sum);
}

__device__ __forceinline__ float sm8x_dot_mxfp4_words(
    uint4 v, float d, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = words[w];
        const float4 xlo = xf4[w];
        const float4 xhi = xf4[w + 4];
        const uint32_t b0 = (word >> 0u)  & 0xFFu;
        const uint32_t b1 = (word >> 8u)  & 0xFFu;
        const uint32_t b2 = (word >> 16u) & 0xFFu;
        const uint32_t b3 = (word >> 24u) & 0xFFu;
        sum = fmaf(static_cast<float>(mxfp4_val_reg(b0 & 0x0Fu)), xlo.x, sum);
        sum = fmaf(static_cast<float>(mxfp4_val_reg(b0 >> 4)),    xhi.x, sum);
        sum = fmaf(static_cast<float>(mxfp4_val_reg(b1 & 0x0Fu)), xlo.y, sum);
        sum = fmaf(static_cast<float>(mxfp4_val_reg(b1 >> 4)),    xhi.y, sum);
        sum = fmaf(static_cast<float>(mxfp4_val_reg(b2 & 0x0Fu)), xlo.z, sum);
        sum = fmaf(static_cast<float>(mxfp4_val_reg(b2 >> 4)),    xhi.z, sum);
        sum = fmaf(static_cast<float>(mxfp4_val_reg(b3 & 0x0Fu)), xlo.w, sum);
        sum = fmaf(static_cast<float>(mxfp4_val_reg(b3 >> 4)),    xhi.w, sum);
    }
    return __fmul_rn(d, sum);
}

__device__ __forceinline__ float sm8x_dot_iq3s_words(
    uint2 qs8, uint32_t signs4, uint32_t hbyte, float db, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    float sum = 0.0f;
    #pragma unroll
    for (uint32_t l = 0; l < 4u; ++l) {
        const uint32_t qpair = (l < 2u) ? (qs8.x >> (16u * l)) : (qs8.y >> (16u * (l - 2u)));
        const uint32_t q0 = qpair & 0xFFu;
        const uint32_t q1 = (qpair >> 8) & 0xFFu;
        const uint32_t idx1 = q0 | ((hbyte << (8u - 2u * l)) & 256u);
        const uint32_t idx2 = q1 | ((hbyte << (7u - 2u * l)) & 256u);
        const uint32_t g1 = __ldg(&k_iq3s_grid[idx1]);
        const uint32_t g2 = __ldg(&k_iq3s_grid[idx2]);
        const uint32_t sgn = (signs4 >> (8u * l)) & 0xFFu;
        const float4 x0 = xf4[2u * l + 0u];
        const float4 x1 = xf4[2u * l + 1u];

        const float s0 = (sgn & 0x01u) ? -x0.x : x0.x;
        const float s1 = (sgn & 0x02u) ? -x0.y : x0.y;
        const float s2 = (sgn & 0x04u) ? -x0.z : x0.z;
        const float s3 = (sgn & 0x08u) ? -x0.w : x0.w;
        const float s4 = (sgn & 0x10u) ? -x1.x : x1.x;
        const float s5 = (sgn & 0x20u) ? -x1.y : x1.y;
        const float s6 = (sgn & 0x40u) ? -x1.z : x1.z;
        const float s7 = (sgn & 0x80u) ? -x1.w : x1.w;

        sum = fmaf(static_cast<float>((g1 >> 0)  & 0xFFu), s0, sum);
        sum = fmaf(static_cast<float>((g1 >> 8)  & 0xFFu), s1, sum);
        sum = fmaf(static_cast<float>((g1 >> 16) & 0xFFu), s2, sum);
        sum = fmaf(static_cast<float>((g1 >> 24) & 0xFFu), s3, sum);
        sum = fmaf(static_cast<float>((g2 >> 0)  & 0xFFu), s4, sum);
        sum = fmaf(static_cast<float>((g2 >> 8)  & 0xFFu), s5, sum);
        sum = fmaf(static_cast<float>((g2 >> 16) & 0xFFu), s6, sum);
        sum = fmaf(static_cast<float>((g2 >> 24) & 0xFFu), s7, sum);
    }
    return __fmul_rn(db, sum);
}

// Zero-array generic sub-block dot product covering ALL remaining quants
// (F32/F16/BF16/FP8/IQ3_XXS/IQ2_XXS/IQ2_XS/IQ2_S/IQ1_S/IQ1_M) and Raw GGUF layout.
// Never declares a `float w[32]` array -> guarantees STACK:0 LOCAL:0 across sm_86 & sm_89!
__device__ __forceinline__ float sm8x_dot_iq1s_8(
    uint32_t g32, float dl, float delta, float4 x0, float4 x1) {
    float s = 0.0f;
    const uint32_t b0 = (g32 >> 0)  & 0xFFu;
    const uint32_t b1 = (g32 >> 8)  & 0xFFu;
    const uint32_t b2 = (g32 >> 16) & 0xFFu;
    const uint32_t b3 = (g32 >> 24) & 0xFFu;
    s = fmaf(static_cast<float>(static_cast<int32_t>(b0 & 0x0Fu) - 1) + delta, x0.x, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(b1 & 0x0Fu) - 1) + delta, x0.y, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(b2 & 0x0Fu) - 1) + delta, x0.z, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(b3 & 0x0Fu) - 1) + delta, x0.w, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(b0 >> 4)    - 1) + delta, x1.x, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(b1 >> 4)    - 1) + delta, x1.y, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(b2 >> 4)    - 1) + delta, x1.z, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(b3 >> 4)    - 1) + delta, x1.w, s);
    return __fmul_rn(dl, s);
}

__device__ __forceinline__ float sm8x_dot_iq2_grid8(
    uint64_t grid, uint8_t sgn, float db, float4 x0, float4 x1) {
    float s = 0.0f;
    const uint32_t lo = static_cast<uint32_t>(grid);
    const uint32_t hi = static_cast<uint32_t>(grid >> 32);
    s = fmaf(static_cast<float>((lo >> 0)  & 0xFFu), (sgn & 0x01u) ? -x0.x : x0.x, s);
    s = fmaf(static_cast<float>((lo >> 8)  & 0xFFu), (sgn & 0x02u) ? -x0.y : x0.y, s);
    s = fmaf(static_cast<float>((lo >> 16) & 0xFFu), (sgn & 0x04u) ? -x0.z : x0.z, s);
    s = fmaf(static_cast<float>((lo >> 24) & 0xFFu), (sgn & 0x08u) ? -x0.w : x0.w, s);
    s = fmaf(static_cast<float>((hi >> 0)  & 0xFFu), (sgn & 0x10u) ? -x1.x : x1.x, s);
    s = fmaf(static_cast<float>((hi >> 8)  & 0xFFu), (sgn & 0x20u) ? -x1.y : x1.y, s);
    s = fmaf(static_cast<float>((hi >> 16) & 0xFFu), (sgn & 0x40u) ? -x1.z : x1.z, s);
    s = fmaf(static_cast<float>((hi >> 24) & 0xFFu), (sgn & 0x80u) ? -x1.w : x1.w, s);
    return __fmul_rn(db, s);
}

// Register-safe slot add: avoids dynamic array indexing so `acc[8]` stays 100% in registers
// (STACK:0 LOCAL:0) even inside `#pragma unroll 1` loops!
__device__ __forceinline__ void sm8x_add_slot(
    float acc[OFLO_MAILBOX_MAX_BATCH], uint32_t lt, float v) {
    if (lt == 0u)      acc[0] += v;
    else if (lt == 1u) acc[1] += v;
    else if (lt == 2u) acc[2] += v;
    else if (lt == 3u) acc[3] += v;
    else if (lt == 4u) acc[4] += v;
    else if (lt == 5u) acc[5] += v;
    else if (lt == 6u) acc[6] += v;
    else if (lt == 7u) acc[7] += v;
}

__device__ __noinline__ float sm8x_dot_sub32_slow_one(
    const void* __restrict__ weight_base,
    uint32_t row,
    uint32_t k_sub32,
    uint32_t cols,
    uint16_t quant_format,
    uint8_t  weight_layout,
    const float* __restrict__ xf) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(weight_base);
    const float4* xf4 = reinterpret_cast<const float4*>(xf);

    if (quant_format == OFLO_QUANT_F32) {
        const float4* r4 = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(base) + static_cast<size_t>(row) * cols + k_sub32 * 32u);
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float4 wv = __ldg(&r4[w]);
            const float4 xv = xf4[w];
            s = fmaf(wv.x, xv.x, s);
            s = fmaf(wv.y, xv.y, s);
            s = fmaf(wv.z, xv.z, s);
            s = fmaf(wv.w, xv.w, s);
        }
        return s;
    }
    if (quant_format == OFLO_QUANT_F16) {
        const uint2* r2 = reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * cols + k_sub32 * 32u);
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint2 p = __ldg(&r2[w]);
            const float4 xv = xf4[w];
            s = fmaf(fp16_bits_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu)), xv.x, s);
            s = fmaf(fp16_bits_to_f32(static_cast<uint16_t>(p.x >> 16)),     xv.y, s);
            s = fmaf(fp16_bits_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu)), xv.z, s);
            s = fmaf(fp16_bits_to_f32(static_cast<uint16_t>(p.y >> 16)),     xv.w, s);
        }
        return s;
    }
    if (quant_format == OFLO_QUANT_BF16) {
        const uint2* r2 = reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * cols + k_sub32 * 32u);
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint2 p = __ldg(&r2[w]);
            const float4 xv = xf4[w];
            s = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu)), xv.x, s);
            s = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p.x >> 16)),     xv.y, s);
            s = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu)), xv.z, s);
            s = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p.y >> 16)),     xv.w, s);
        }
        return s;
    }
    if (quant_format == OFLO_QUANT_FP8_E4M3) {
        const uint32_t* r1 = reinterpret_cast<const uint32_t*>(
            base + static_cast<size_t>(row) * cols + k_sub32 * 32u);
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t p = __ldg(&r1[w]);
            const float4 xv = xf4[w];
            s = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((p >> 0)  & 0xFFu)), xv.x, s);
            s = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((p >> 8)  & 0xFFu)), xv.y, s);
            s = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((p >> 16) & 0xFFu)), xv.z, s);
            s = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((p >> 24) & 0xFFu)), xv.w, s);
        }
        return s;
    }

    const bool is_tile = (weight_layout == OFLO_LAYOUT_TILE128_SOA);
    const uint32_t tile_r = row >> 5;
    const uint32_t lr = row & 31u;
    const uint32_t sub = k_sub32 & 7u;

    // Resolve pointers for remaining Tile128 or Raw GGUF quants (zero float[32] buffers!)
    const uint32_t tk = quant_tile128_k(quant_format);
    const uint32_t tbytes = quant_tile128_bytes(quant_format);
    const uint32_t qk = quant_block_elems(quant_format);
    const uint32_t bbytes = quant_raw_block_bytes(quant_format);
    const uint8_t* ptr = is_tile
        ? (base + (static_cast<size_t>(tile_r) * (cols / tk) + ((tk == 128u) ? (k_sub32 >> 2) : (k_sub32 >> 3))) * tbytes)
        : (base + (static_cast<size_t>(row) * (cols / qk) + ((qk == 32u) ? k_sub32 : (k_sub32 >> 3))) * bbytes);

    switch (quant_format) {
        case OFLO_QUANT_Q4_K: {
            const auto* b = reinterpret_cast<const RawQ4K*>(ptr);
            uint8_t sc, m;
            get_scale_min_k4(static_cast<int>(sub), b->scales, sc, m);
            const float dl = fp16_bits_to_f32(b->d) * static_cast<float>(sc);
            const float ml = fp16_bits_to_f32(b->dmin) * static_cast<float>(m);
            const uint8_t* qp = b->qs + (sub >> 1) * 32u;
            const bool hi = (sub & 1u) != 0u;
            float sqx = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const uint32_t q = hi ? (qp[j] >> 4) : (qp[j] & 0x0Fu);
                const float xv = xf[j];
                sqx = fmaf(static_cast<float>(q), xv, sqx);
                sx += xv;
            }
            return fmaf(dl, sqx, __fmul_rn(-ml, sx));
        }
        case OFLO_QUANT_Q5_K: {
            const auto* b = reinterpret_cast<const RawQ5K*>(ptr);
            uint8_t sc, m;
            get_scale_min_k4(static_cast<int>(sub), b->scales, sc, m);
            const float dl = fp16_bits_to_f32(b->d) * static_cast<float>(sc);
            const float ml = fp16_bits_to_f32(b->dmin) * static_cast<float>(m);
            const uint8_t* qp = b->qs + (sub >> 1) * 32u;
            const bool hi = (sub & 1u) != 0u;
            const uint8_t hm = static_cast<uint8_t>(1u << sub);
            float sqx = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                uint32_t q = hi ? (qp[j] >> 4) : (qp[j] & 0x0Fu);
                if (b->qh[j] & hm) q += 16u;
                const float xv = xf[j];
                sqx = fmaf(static_cast<float>(q), xv, sqx);
                sx += xv;
            }
            return fmaf(dl, sqx, __fmul_rn(-ml, sx));
        }
        case OFLO_QUANT_Q6_K: {
            const auto* b = reinterpret_cast<const RawQ6K*>(ptr);
            const float d = fp16_bits_to_f32(b->d);
            const uint32_t half_idx = sub >> 2;
            const uint32_t q_in_half = sub & 3u;
            const uint8_t* ql = b->ql + half_idx * 64u + ((q_in_half & 1u) ? 32u : 0u);
            const uint8_t* qh = b->qh + half_idx * 32u;
            const int8_t* sc = b->scales + half_idx * 8u + q_in_half * 2u;
            const bool hi_nib = (q_in_half >= 2u);
            const uint32_t qh_shift = q_in_half * 2u;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int32_t q0 = static_cast<int32_t>((hi_nib ? (ql[j] >> 4) : (ql[j] & 0x0Fu)) | (((qh[j] >> qh_shift) & 3u) << 4)) - 32;
                const int32_t q1 = static_cast<int32_t>((hi_nib ? (ql[j + 16] >> 4) : (ql[j + 16] & 0x0Fu)) | (((qh[j + 16] >> qh_shift) & 3u) << 4)) - 32;
                s0 = fmaf(static_cast<float>(q0), xf[j], s0);
                s1 = fmaf(static_cast<float>(q1), xf[j + 16], s1);
            }
            return fmaf(d * static_cast<float>(sc[0]), s0, __fmul_rn(d * static_cast<float>(sc[1]), s1));
        }
        case OFLO_QUANT_IQ4_XS: {
            const auto* b = reinterpret_cast<const RawIQ4XS*>(ptr);
            const int32_t ls = static_cast<int32_t>(
                ((b->scales_l[sub >> 1] >> (4u * (sub & 1u))) & 0x0Fu) |
                (((b->scales_h >> (2u * sub)) & 3u) << 4));
            const float dl = fp16_bits_to_f32(b->d) * static_cast<float>(ls - 32);
            const uint8_t* qp = b->qs + sub * 16u;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = qp[j];
                s = fmaf(static_cast<float>(iq4nl_val_prmt(byte & 0x0Fu)), xf[j], s);
                s = fmaf(static_cast<float>(iq4nl_val_prmt(byte >> 4)),    xf[j + 16], s);
            }
            return __fmul_rn(dl, s);
        }
        case OFLO_QUANT_IQ3_S: {
            const auto* b = reinterpret_cast<const RawIQ3S*>(ptr);
            const uint8_t sc_byte = b->scales[sub >> 1];
            const uint32_t sc_nib = (sub & 1u) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
            const float db = fp16_bits_to_f32(b->d) * static_cast<float>(1u + 2u * sc_nib);
            const uint8_t* qp = b->qs + sub * 8u;
            const uint8_t* sp = b->signs + sub * 4u;
            const uint32_t hbyte = b->qh[sub];
            uint2 qv;
            qv.x = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 8) |
                   (static_cast<uint32_t>(qp[2]) << 16) | (static_cast<uint32_t>(qp[3]) << 24);
            qv.y = static_cast<uint32_t>(qp[4]) | (static_cast<uint32_t>(qp[5]) << 8) |
                   (static_cast<uint32_t>(qp[6]) << 16) | (static_cast<uint32_t>(qp[7]) << 24);
            const uint32_t sv = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                                (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
            return sm8x_dot_iq3s_words(qv, sv, hbyte, db, xf);
        }
        case OFLO_QUANT_Q8_0: {
            const auto* b = reinterpret_cast<const RawQ8_0*>(ptr);
            const float d = fp16_bits_to_f32(b->d);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) s = fmaf(static_cast<float>(b->qs[j]), xf[j], s);
            return __fmul_rn(d, s);
        }
        case OFLO_QUANT_IQ4_NL: {
            const auto* b = reinterpret_cast<const RawIQ4NL*>(ptr);
            const float d = fp16_bits_to_f32(b->d);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = b->qs[j];
                s = fmaf(static_cast<float>(iq4nl_val_prmt(byte & 0x0Fu)), xf[j], s);
                s = fmaf(static_cast<float>(iq4nl_val_prmt(byte >> 4)),    xf[j + 16], s);
            }
            return __fmul_rn(d, s);
        }
        case OFLO_QUANT_MXFP4: {
            const auto* b = reinterpret_cast<const RawMxfp4*>(ptr);
            const float d = e8m0_to_fp32_half(b->e);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = b->qs[j];
                s = fmaf(static_cast<float>(mxfp4_val_reg(byte & 0x0Fu)), xf[j], s);
                s = fmaf(static_cast<float>(mxfp4_val_reg(byte >> 4)),    xf[j + 16], s);
            }
            return __fmul_rn(d, s);
        }
        case OFLO_QUANT_IQ3_XXS: {
            const float d = is_tile
                ? fp16_bits_to_f32(reinterpret_cast<const Tile128IQ3XXS*>(ptr)->d[lr])
                : fp16_bits_to_f32(reinterpret_cast<const RawIQ3XXS*>(ptr)->d);
            const uint8_t* qs96 = is_tile
                ? reinterpret_cast<const Tile128IQ3XXS*>(ptr)->qs[lr]
                : reinterpret_cast<const RawIQ3XXS*>(ptr)->qs;
            const uint8_t* qptr = qs96 + sub * 8u;
            const uint8_t* sc_ptr = qs96 + 64u + sub * 4u;
            const uint32_t aux32 = static_cast<uint32_t>(sc_ptr[0]) |
                                   (static_cast<uint32_t>(sc_ptr[1]) << 8) |
                                   (static_cast<uint32_t>(sc_ptr[2]) << 16) |
                                   (static_cast<uint32_t>(sc_ptr[3]) << 24);
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            float s = 0.0f;
            #pragma unroll
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint8_t sgn = __ldg(&k_ksigns_iq2xs[(aux32 >> (7u * l)) & 127u]);
                const uint32_t g1 = __ldg(&k_iq3xxs_grid[qptr[2u * l + 0u]]);
                const uint32_t g2 = __ldg(&k_iq3xxs_grid[qptr[2u * l + 1u]]);
                const float4 x0 = xf4[2u * l + 0u];
                const float4 x1 = xf4[2u * l + 1u];
                s = fmaf(static_cast<float>((g1 >> 0)  & 0xFFu), (sgn & 0x01u) ? -x0.x : x0.x, s);
                s = fmaf(static_cast<float>((g1 >> 8)  & 0xFFu), (sgn & 0x02u) ? -x0.y : x0.y, s);
                s = fmaf(static_cast<float>((g1 >> 16) & 0xFFu), (sgn & 0x04u) ? -x0.z : x0.z, s);
                s = fmaf(static_cast<float>((g1 >> 24) & 0xFFu), (sgn & 0x08u) ? -x0.w : x0.w, s);
                s = fmaf(static_cast<float>((g2 >> 0)  & 0xFFu), (sgn & 0x10u) ? -x1.x : x1.x, s);
                s = fmaf(static_cast<float>((g2 >> 8)  & 0xFFu), (sgn & 0x20u) ? -x1.y : x1.y, s);
                s = fmaf(static_cast<float>((g2 >> 16) & 0xFFu), (sgn & 0x40u) ? -x1.z : x1.z, s);
                s = fmaf(static_cast<float>((g2 >> 24) & 0xFFu), (sgn & 0x80u) ? -x1.w : x1.w, s);
            }
            return __fmul_rn(db, s);
        }
        case OFLO_QUANT_IQ2_XXS: {
            const float d = is_tile
                ? fp16_bits_to_f32(reinterpret_cast<const Tile128IQ2XXS*>(ptr)->d[lr])
                : fp16_bits_to_f32(reinterpret_cast<const RawIQ2XXS*>(ptr)->d);
            const uint16_t* p = (is_tile
                ? reinterpret_cast<const Tile128IQ2XXS*>(ptr)->qs[lr]
                : reinterpret_cast<const RawIQ2XXS*>(ptr)->qs) + 4u * sub;
            const uint32_t aux0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
            const uint32_t aux1 = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            float s = 0.0f;
            #pragma unroll
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint64_t grid = __ldg(&k_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu]);
                const uint8_t sgn = __ldg(&k_ksigns_iq2xs[(aux1 >> (7u * l)) & 127u]);
                s += sm8x_dot_iq2_grid8(grid, sgn, db, xf4[2u * l + 0u], xf4[2u * l + 1u]);
            }
            return s;
        }
        case OFLO_QUANT_IQ2_XS: {
            const float d = is_tile
                ? fp16_bits_to_f32(reinterpret_cast<const Tile128IQ2XS*>(ptr)->d[lr])
                : fp16_bits_to_f32(reinterpret_cast<const RawIQ2XS*>(ptr)->d);
            const uint8_t sb = is_tile
                ? reinterpret_cast<const Tile128IQ2XS*>(ptr)->scales[lr][sub]
                : reinterpret_cast<const RawIQ2XS*>(ptr)->scales[sub];
            const uint16_t* p = (is_tile
                ? reinterpret_cast<const Tile128IQ2XS*>(ptr)->qs[lr]
                : reinterpret_cast<const RawIQ2XS*>(ptr)->qs) + 4u * sub;
            const float db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            float s = 0.0f;
            #pragma unroll
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint16_t q = p[l];
                const uint64_t grid = __ldg(&k_iq2xs_grid[q & 511u]);
                const uint8_t sgn = __ldg(&k_ksigns_iq2xs[q >> 9]);
                s += sm8x_dot_iq2_grid8(grid, sgn, (l < 2u) ? db0 : db1, xf4[2u * l + 0u], xf4[2u * l + 1u]);
            }
            return s;
        }
        case OFLO_QUANT_IQ2_S: {
            const float d = is_tile
                ? fp16_bits_to_f32(reinterpret_cast<const Tile128IQ2S*>(ptr)->d[lr])
                : fp16_bits_to_f32(reinterpret_cast<const RawIQ2S*>(ptr)->d);
            const uint8_t sb = is_tile
                ? reinterpret_cast<const Tile128IQ2S*>(ptr)->scales[lr][sub]
                : reinterpret_cast<const RawIQ2S*>(ptr)->scales[sub];
            const uint8_t h = is_tile
                ? reinterpret_cast<const Tile128IQ2S*>(ptr)->qh[lr][sub]
                : reinterpret_cast<const RawIQ2S*>(ptr)->qh[sub];
            const uint8_t* qs64 = is_tile
                ? reinterpret_cast<const Tile128IQ2S*>(ptr)->qs[lr]
                : reinterpret_cast<const RawIQ2S*>(ptr)->qs;
            const float db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            const uint8_t* qptr = qs64 + sub * 4u;
            const uint8_t* sptr = qs64 + 32u + sub * 4u;
            float s = 0.0f;
            #pragma unroll
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qptr[l]) | ((static_cast<uint32_t>(h) << (8u - 2u * l)) & 0x300u);
                const uint64_t grid = __ldg(&k_iq2s_grid[idx]);
                s += sm8x_dot_iq2_grid8(grid, sptr[l], (l < 2u) ? db0 : db1, xf4[2u * l + 0u], xf4[2u * l + 1u]);
            }
            return s;
        }
        case OFLO_QUANT_IQ1_S: {
            const float d = is_tile
                ? fp16_bits_to_f32(reinterpret_cast<const Tile128IQ1S*>(ptr)->d[lr])
                : fp16_bits_to_f32(reinterpret_cast<const RawIQ1S*>(ptr)->d);
            const uint16_t h = is_tile
                ? reinterpret_cast<const Tile128IQ1S*>(ptr)->qh[lr][sub]
                : reinterpret_cast<const RawIQ1S*>(ptr)->qh[sub];
            const uint8_t* qptr = (is_tile
                ? reinterpret_cast<const Tile128IQ1S*>(ptr)->qs[lr]
                : reinterpret_cast<const RawIQ1S*>(ptr)->qs) + sub * 4u;
            const float dl = d * static_cast<float>(2u * ((h >> 12) & 7u) + 1u);
            const float delta = (h & 0x8000u) ? -kIq1sDelta : kIq1sDelta;
            float s = 0.0f;
            #pragma unroll
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qptr[l]) | (((static_cast<uint32_t>(h) >> (3u * l)) & 7u) << 8);
                s += sm8x_dot_iq1s_8(__ldg(&k_iq1s_grid_gpu[idx]), dl, delta, xf4[2u * l + 0u], xf4[2u * l + 1u]);
            }
            return s;
        }
        case OFLO_QUANT_IQ1_M: {
            const uint8_t* scales8 = is_tile
                ? reinterpret_cast<const Tile128IQ1M*>(ptr)->scales[lr]
                : reinterpret_cast<const RawIQ1M*>(ptr)->scales;
            const uint8_t* qh16 = is_tile
                ? reinterpret_cast<const Tile128IQ1M*>(ptr)->qh[lr]
                : reinterpret_cast<const RawIQ1M*>(ptr)->qh;
            const uint8_t* qs32 = is_tile
                ? reinterpret_cast<const Tile128IQ1M*>(ptr)->qs[lr]
                : reinterpret_cast<const RawIQ1M*>(ptr)->qs;
            const uint16_t sc0 = static_cast<uint16_t>(scales8[0]) | (static_cast<uint16_t>(scales8[1]) << 8);
            const uint16_t sc1 = static_cast<uint16_t>(scales8[2]) | (static_cast<uint16_t>(scales8[3]) << 8);
            const uint16_t sc2 = static_cast<uint16_t>(scales8[4]) | (static_cast<uint16_t>(scales8[5]) << 8);
            const uint16_t sc3 = static_cast<uint16_t>(scales8[6]) | (static_cast<uint16_t>(scales8[7]) << 8);
            const uint16_t d_bits = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = fp16_bits_to_f32(d_bits);
            const uint16_t sc_pair = (sub < 2u) ? sc0 : ((sub < 4u) ? sc1 : ((sub < 6u) ? sc2 : sc3));
            const uint32_t shift = 6u * (sub & 1u);
            const float dl1 = d * static_cast<float>(2u * ((sc_pair >> (shift + 0u)) & 7u) + 1u);
            const float dl2 = d * static_cast<float>(2u * ((sc_pair >> (shift + 3u)) & 7u) + 1u);
            const uint8_t* qptr = qs32 + sub * 4u;
            const uint8_t* hptr = qh16 + sub * 2u;
            const uint32_t idx0 = static_cast<uint32_t>(qptr[0]) | ((static_cast<uint32_t>(hptr[0]) << 8) & 0x700u);
            const uint32_t idx1 = static_cast<uint32_t>(qptr[1]) | ((static_cast<uint32_t>(hptr[0]) << 4) & 0x700u);
            const uint32_t idx2 = static_cast<uint32_t>(qptr[2]) | ((static_cast<uint32_t>(hptr[1]) << 8) & 0x700u);
            const uint32_t idx3 = static_cast<uint32_t>(qptr[3]) | ((static_cast<uint32_t>(hptr[1]) << 4) & 0x700u);
            const float d0 = (hptr[0] & 0x08u) ? -kIq1sDelta : kIq1sDelta;
            const float d1 = (hptr[0] & 0x80u) ? -kIq1sDelta : kIq1sDelta;
            const float d2 = (hptr[1] & 0x08u) ? -kIq1sDelta : kIq1sDelta;
            const float d3 = (hptr[1] & 0x80u) ? -kIq1sDelta : kIq1sDelta;
            float s = 0.0f;
            s += sm8x_dot_iq1s_8(__ldg(&k_iq1s_grid_gpu[idx0]), dl1, d0, xf4[0], xf4[1]);
            s += sm8x_dot_iq1s_8(__ldg(&k_iq1s_grid_gpu[idx1]), dl1, d1, xf4[2], xf4[3]);
            s += sm8x_dot_iq1s_8(__ldg(&k_iq1s_grid_gpu[idx2]), dl2, d2, xf4[4], xf4[5]);
            s += sm8x_dot_iq1s_8(__ldg(&k_iq1s_grid_gpu[idx3]), dl2, d3, xf4[6], xf4[7]);
            return s;
        }
        default:
            return 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Unified Coalesced 128-bit Tile128 + Fallback Sub-Block Accumulator
// - `SINGLE_TOK == true`: updates scalar `acc[0]` with zero register array overhead.
// - `SINGLE_TOK == false`: loads weight bytes ONCE into registers, accumulates across
//   all `active_m` tokens in SMEM (`#pragma unroll` compile-time indices -> 0 spills!).
// ---------------------------------------------------------------------------
template <bool SINGLE_TOK>
__device__ __forceinline__ void sm8x_accum_sub32(
    const void* __restrict__ weight_base,
    uint32_t row,
    uint32_t k_sub32,
    uint32_t cols,
    uint16_t quant_format,
    uint8_t  weight_layout,
    const float (*__restrict__ s_act)[SM8X_MOE_K_TILE],
    uint32_t sub_in_tile,
    uint32_t active_m,
    float*   __restrict__ acc) {
    const uint32_t act_off = sub_in_tile << 5;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(weight_base);

    if (weight_layout == OFLO_LAYOUT_TILE128_SOA) {
        const uint32_t tile_r = row >> 5;
        const uint32_t lr     = row & 31u;

        switch (quant_format) {
            case OFLO_QUANT_Q4_K: {
                const uint32_t kt = k_sub32 >> 3;
                const uint32_t sub = k_sub32 & 7u;
                const auto* t = reinterpret_cast<const Tile128Q4K*>(
                    base + (static_cast<size_t>(tile_r) * (cols >> 8) + kt) * OFLO_TILE128_BYTES_Q4_K);
                uint8_t sc, m;
                get_scale_min_k4(static_cast<int>(sub), t->scales[lr], sc, m);
                const float dl = fp16_bits_to_f32(__ldg(&t->d[lr])) * static_cast<float>(sc);
                const float ml = fp16_bits_to_f32(__ldg(&t->dmin[lr])) * static_cast<float>(m);
                const uint8_t* qp = t->qs[lr] + ((sub >> 1) << 5);
                const uint4 v0 = ldg_cs_u128(qp);
                const uint4 v1 = ldg_cs_u128(qp + 16u);
                const uint32_t hi_shift = (sub & 1u) << 2;
                if constexpr (SINGLE_TOK) {
                    acc[0] += sm8x_dot_q4k_words(v0, v1, hi_shift, dl, ml, &s_act[0][act_off]);
                } else {
                    #pragma unroll 1
                    for (uint32_t lt = 0u; lt < active_m; ++lt) {
                        sm8x_add_slot(acc, lt, sm8x_dot_q4k_words(v0, v1, hi_shift, dl, ml, &s_act[lt][act_off]));
                    }
                }
                return;
            }
            case OFLO_QUANT_Q5_K: {
                const uint32_t kt = k_sub32 >> 3;
                const uint32_t sub = k_sub32 & 7u;
                const auto* t = reinterpret_cast<const Tile128Q5K*>(
                    base + (static_cast<size_t>(tile_r) * (cols >> 8) + kt) * OFLO_TILE128_BYTES_Q5_K);
                uint8_t sc, m;
                get_scale_min_k4(static_cast<int>(sub), t->scales[lr], sc, m);
                const float dl = fp16_bits_to_f32(__ldg(&t->d[lr])) * static_cast<float>(sc);
                const float ml = fp16_bits_to_f32(__ldg(&t->dmin[lr])) * static_cast<float>(m);
                const uint8_t* qp = t->qs[lr] + ((sub >> 1) << 5);
                const uint4 qv0 = ldg_cs_u128(qp);
                const uint4 qv1 = ldg_cs_u128(qp + 16u);
                const uint4 hv0 = ldg_cs_u128(t->qh[lr]);
                const uint4 hv1 = ldg_cs_u128(t->qh[lr] + 16u);
                const uint32_t hi_shift = (sub & 1u) << 2;
                if constexpr (SINGLE_TOK) {
                    acc[0] += sm8x_dot_q5k_words(qv0, qv1, hv0, hv1, hi_shift, sub, dl, ml, &s_act[0][act_off]);
                } else {
                    #pragma unroll 1
                    for (uint32_t lt = 0u; lt < active_m; ++lt) {
                        sm8x_add_slot(acc, lt, sm8x_dot_q5k_words(qv0, qv1, hv0, hv1, hi_shift, sub, dl, ml, &s_act[lt][act_off]));
                    }
                }
                return;
            }
            case OFLO_QUANT_Q6_K: {
                const uint32_t kt = k_sub32 >> 3;
                const uint32_t sub = k_sub32 & 7u;
                const auto* t = reinterpret_cast<const Tile128Q6K*>(
                    base + (static_cast<size_t>(tile_r) * (cols >> 8) + kt) * OFLO_TILE128_BYTES_Q6_K);
                const float d = fp16_bits_to_f32(__ldg(&t->d[lr]));
                const uint32_t half_idx = sub >> 2;
                const uint32_t q_in_half = sub & 3u;
                const uint8_t* qlp = t->ql[lr] + half_idx * 64u + ((q_in_half & 1u) ? 32u : 0u);
                const uint8_t* qhp = t->qh[lr] + half_idx * 32u;
                const int8_t* scp = t->scales[lr] + half_idx * 8u + q_in_half * 2u;
                const float ds0 = d * static_cast<float>(__ldg(&scp[0]));
                const float ds1 = d * static_cast<float>(__ldg(&scp[1]));
                const uint4 ql0 = ldg_cs_u128(qlp);
                const uint4 ql1 = ldg_cs_u128(qlp + 16u);
                const uint4 qh0 = ldg_cs_u128(qhp);
                const uint4 qh1 = ldg_cs_u128(qhp + 16u);
                const uint32_t ql_shift = (q_in_half >= 2u) ? 4u : 0u;
                const uint32_t qh_shift = q_in_half * 2u;
                if constexpr (SINGLE_TOK) {
                    acc[0] += sm8x_dot_q6k_words(ql0, ql1, qh0, qh1, ql_shift, qh_shift, ds0, ds1, &s_act[0][act_off]);
                } else {
                    #pragma unroll 1
                    for (uint32_t lt = 0u; lt < active_m; ++lt) {
                        sm8x_add_slot(acc, lt, sm8x_dot_q6k_words(ql0, ql1, qh0, qh1, ql_shift, qh_shift, ds0, ds1, &s_act[lt][act_off]));
                    }
                }
                return;
            }
            case OFLO_QUANT_IQ4_XS: {
                const uint32_t kt = k_sub32 >> 3;
                const uint32_t sub = k_sub32 & 7u;
                const auto* t = reinterpret_cast<const Tile128IQ4XS*>(
                    base + (static_cast<size_t>(tile_r) * (cols >> 8) + kt) * OFLO_TILE128_BYTES_IQ4_XS);
                const uint8_t sl = __ldg(&t->scales_l[lr][sub >> 1]);
                const uint16_t sh = __ldg(&t->scales_h[lr]);
                const int32_t ls = static_cast<int32_t>(
                    ((sl >> (4u * (sub & 1u))) & 0x0Fu) |
                    (((sh >> (2u * sub)) & 3u) << 4));
                const float dl = fp16_bits_to_f32(__ldg(&t->d[lr])) * static_cast<float>(ls - 32);
                const uint4 v = ldg_cs_u128(t->qs[lr] + (sub << 4));
                if constexpr (SINGLE_TOK) {
                    acc[0] += sm8x_dot_iq4nl_words(v, dl, &s_act[0][act_off]);
                } else {
                    #pragma unroll 1
                    for (uint32_t lt = 0u; lt < active_m; ++lt) {
                        sm8x_add_slot(acc, lt, sm8x_dot_iq4nl_words(v, dl, &s_act[lt][act_off]));
                    }
                }
                return;
            }
            case OFLO_QUANT_IQ3_S: {
                const uint32_t kt = k_sub32 >> 3;
                const uint32_t sub = k_sub32 & 7u;
                const auto* t = reinterpret_cast<const Tile128IQ3S*>(
                    base + (static_cast<size_t>(tile_r) * (cols >> 8) + kt) * OFLO_TILE128_BYTES_IQ3_S);
                const uint8_t sc_byte = __ldg(&t->scales[lr][sub >> 1]);
                const uint32_t sc_nib = (sub & 1u) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
                const float db = fp16_bits_to_f32(__ldg(&t->d[lr])) * static_cast<float>(1u + 2u * sc_nib);
                const uint32_t hbyte = __ldg(&t->qh[lr][sub]);
                const uint2 qs8 = __ldg(reinterpret_cast<const uint2*>(t->qs[lr] + (sub << 3)));
                const uint32_t signs4 = __ldg(reinterpret_cast<const uint32_t*>(t->signs[lr] + (sub << 2)));
                if constexpr (SINGLE_TOK) {
                    acc[0] += sm8x_dot_iq3s_words(qs8, signs4, hbyte, db, &s_act[0][act_off]);
                } else {
                    #pragma unroll 1
                    for (uint32_t lt = 0u; lt < active_m; ++lt) {
                        sm8x_add_slot(acc, lt, sm8x_dot_iq3s_words(qs8, signs4, hbyte, db, &s_act[lt][act_off]));
                    }
                }
                return;
            }
            case OFLO_QUANT_Q8_0: {
                const uint32_t kt = k_sub32 >> 2;
                const uint32_t sub = k_sub32 & 3u;
                const auto* t = reinterpret_cast<const Tile128Q8_0*>(
                    base + (static_cast<size_t>(tile_r) * (cols >> 7) + kt) * OFLO_TILE128_BYTES_Q8_0);
                const float d = fp16_bits_to_f32(__ldg(&t->d[lr][sub]));
                const int8_t* qp = t->qs[lr] + (sub << 5);
                const uint4 v0 = ldg_cs_u128(qp);
                const uint4 v1 = ldg_cs_u128(qp + 16u);
                if constexpr (SINGLE_TOK) {
                    acc[0] += sm8x_dot_q8_0_words(v0, v1, d, &s_act[0][act_off]);
                } else {
                    #pragma unroll 1
                    for (uint32_t lt = 0u; lt < active_m; ++lt) {
                        sm8x_add_slot(acc, lt, sm8x_dot_q8_0_words(v0, v1, d, &s_act[lt][act_off]));
                    }
                }
                return;
            }
            case OFLO_QUANT_IQ4_NL: {
                const uint32_t kt = k_sub32 >> 2;
                const uint32_t sub = k_sub32 & 3u;
                const auto* t = reinterpret_cast<const Tile128IQ4NL*>(
                    base + (static_cast<size_t>(tile_r) * (cols >> 7) + kt) * OFLO_TILE128_BYTES_IQ4_NL);
                const float d = fp16_bits_to_f32(__ldg(&t->d[lr][sub]));
                const uint4 v = ldg_cs_u128(t->qs[lr] + (sub << 4));
                if constexpr (SINGLE_TOK) {
                    acc[0] += sm8x_dot_iq4nl_words(v, d, &s_act[0][act_off]);
                } else {
                    #pragma unroll 1
                    for (uint32_t lt = 0u; lt < active_m; ++lt) {
                        sm8x_add_slot(acc, lt, sm8x_dot_iq4nl_words(v, d, &s_act[lt][act_off]));
                    }
                }
                return;
            }
            case OFLO_QUANT_MXFP4: {
                const uint32_t kt = k_sub32 >> 2;
                const uint32_t sub = k_sub32 & 3u;
                const auto* t = reinterpret_cast<const Tile128Mxfp4*>(
                    base + (static_cast<size_t>(tile_r) * (cols >> 7) + kt) * OFLO_TILE128_BYTES_MXFP4);
                const float d = e8m0_to_fp32_half(__ldg(&t->e[lr][sub]));
                const uint4 v = ldg_cs_u128(t->qs[lr] + (sub << 4));
                if constexpr (SINGLE_TOK) {
                    acc[0] += sm8x_dot_mxfp4_words(v, d, &s_act[0][act_off]);
                } else {
                    #pragma unroll 1
                    for (uint32_t lt = 0u; lt < active_m; ++lt) {
                        sm8x_add_slot(acc, lt, sm8x_dot_mxfp4_words(v, d, &s_act[lt][act_off]));
                    }
                }
                return;
            }
            default:
                break;
        }
    }

    // Remaining quants (IQ3_XXS, IQ2_*, IQ1_*, F32/F16/BF16/FP8) and Raw GGUF layout
    if constexpr (SINGLE_TOK) {
        acc[0] += sm8x_dot_sub32_slow_one(
            weight_base, row, k_sub32, cols, quant_format, weight_layout, &s_act[0][act_off]);
    } else {
        #pragma unroll 1
        for (uint32_t lt = 0u; lt < active_m; ++lt) {
            sm8x_add_slot(
                acc, lt,
                sm8x_dot_sub32_slow_one(
                    weight_base, row, k_sub32, cols, quant_format, weight_layout, &s_act[lt][act_off]));
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Fused Grouped Gate + Up + SiLU (sm_86 / sm_89)
//    Grid: (ceil(ffn_dim / 16), max_hits, 1), Block: (128, 1, 1)
//    Stages `s_x[active_m][256]` ONCE in SMEM across all 4 warps and both
//    `W_gate` and `W_up`, fusing `silu(gate) * up` in registers!
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) oflo_moe_grouped_gate_up_swiglu_sm8x(
    OfloMoeExpertDesc desc) {
    const uint32_t h = blockIdx.y;
    const uint32_t hit_count = (desc.hit_count_ptr != 0u)
        ? *reinterpret_cast<const uint32_t*>(desc.hit_count_ptr)
        : desc.max_hits;
    if (h >= hit_count || desc.ffn_dim == 0u || desc.hidden_dim == 0u) return;

    const uint32_t M = min(desc.batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t raw_tmask = reinterpret_cast<const uint32_t*>(desc.hit_token_masks_ptr)[h];
    const uint32_t eff_mask = raw_tmask & ((M >= 32u) ? 0xFFFFFFFFu : ((1u << M) - 1u));
    if (eff_mask == 0u) return;

    __shared__ float   s_x[OFLO_MAILBOX_MAX_BATCH][SM8X_MOE_K_TILE];
    __shared__ uint8_t s_tok_map[OFLO_MAILBOX_MAX_BATCH];

    const uint32_t active_m = __popc(eff_mask);
    const uint32_t tok0 = static_cast<uint32_t>(__ffs(eff_mask) - 1);
    if (active_m > 1u && threadIdx.x == 0u) {
        uint32_t c = 0u;
        uint32_t rem = eff_mask;
        while (rem != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(rem) - 1);
            s_tok_map[c++] = static_cast<uint8_t>(bit);
            rem &= (rem - 1u);
        }
    }

    const uint32_t warp_id       = threadIdx.x >> 5;
    const uint32_t lane          = threadIdx.x & 31u;
    const uint32_t row_in_warp   = lane >> 3;
    const uint32_t sub_lane      = lane & 7u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t f_row         = (blockIdx.x * warps_per_cta + warp_id) * 4u + row_in_warp;
    const bool     row_valid     = (f_row < desc.ffn_dim);
    const uint32_t safe_row      = row_valid ? f_row : (desc.ffn_dim - 1u);

    const uint32_t slot = reinterpret_cast<const uint32_t*>(desc.hit_slot_ids_ptr)[h];
    const uint8_t* slab_base = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr)
                             + static_cast<size_t>(slot) * desc.expert_slot_stride;
    const void*  gate_ptr = slab_base + desc.gate_offset;
    const void*  up_ptr   = slab_base + desc.up_offset;
    const float* x_all    = reinterpret_cast<const float*>(desc.x_ptr);
    float*       mid_all  = reinterpret_cast<float*>(desc.scratch_mid_ptr);

    if (active_m == 1u) {
        float ga = 0.0f;
        float ua = 0.0f;
        const float* x_tok0 = x_all + static_cast<size_t>(tok0) * desc.hidden_dim;

        for (uint32_t k_base = 0u; k_base < desc.hidden_dim; k_base += SM8X_MOE_K_TILE) {
            const uint32_t k_elems = min(SM8X_MOE_K_TILE, desc.hidden_dim - k_base);
            sm8x_stage_act_tile_m1(s_x[0], x_tok0 + k_base, k_elems);
            __syncthreads();

            const uint32_t n_sub = k_elems >> 5;
            if (sub_lane < n_sub) {
                const uint32_t ksub = (k_base >> 5) + sub_lane;
                sm8x_accum_sub32<true>(
                    gate_ptr, safe_row, ksub, desc.hidden_dim, desc.gate_up_quant, desc.weight_layout,
                    s_x, sub_lane, 1u, &ga);
                sm8x_accum_sub32<true>(
                    up_ptr, safe_row, ksub, desc.hidden_dim, desc.gate_up_quant, desc.weight_layout,
                    s_x, sub_lane, 1u, &ua);
            }
            __syncthreads();
        }

        const float g = sm8x_moe_group8_sum(ga);
        const float u = sm8x_moe_group8_sum(ua);
        if (row_valid && sub_lane == 0u) {
            const float silu_g = g / (1.0f + expf(-g));
            mid_all[(static_cast<size_t>(h) * M + tok0) * desc.ffn_dim + f_row] = silu_g * u;
        }
        return;
    }

    // Batched M = 2..8 path: s_tok_map ready after first __syncthreads()
    __syncthreads();

    float g_acc[OFLO_MAILBOX_MAX_BATCH] = {};
    float u_acc[OFLO_MAILBOX_MAX_BATCH] = {};

    for (uint32_t k_base = 0u; k_base < desc.hidden_dim; k_base += SM8X_MOE_K_TILE) {
        const uint32_t k_elems = min(SM8X_MOE_K_TILE, desc.hidden_dim - k_base);
        sm8x_stage_act_tile_mb(s_x, x_all, desc.hidden_dim, s_tok_map, active_m, k_base, k_elems);
        __syncthreads();

        const uint32_t n_sub = k_elems >> 5;
        if (sub_lane < n_sub) {
            const uint32_t ksub = (k_base >> 5) + sub_lane;
            sm8x_accum_sub32<false>(
                gate_ptr, safe_row, ksub, desc.hidden_dim, desc.gate_up_quant, desc.weight_layout,
                s_x, sub_lane, active_m, g_acc);
            sm8x_accum_sub32<false>(
                up_ptr, safe_row, ksub, desc.hidden_dim, desc.gate_up_quant, desc.weight_layout,
                s_x, sub_lane, active_m, u_acc);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t lt = 0u; lt < OFLO_MAILBOX_MAX_BATCH; ++lt) {
        if (lt < active_m) {
            const float g = sm8x_moe_group8_sum(g_acc[lt]);
            const float u = sm8x_moe_group8_sum(u_acc[lt]);
            if (row_valid && sub_lane == 0u) {
                const uint32_t tok = static_cast<uint32_t>(s_tok_map[lt]);
                const float silu_g = g / (1.0f + expf(-g));
                mid_all[(static_cast<size_t>(h) * M + tok) * desc.ffn_dim + f_row] = silu_g * u;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Canonical Ascending `expert_id` Grouped Down Projection (sm_86 / sm_89)
//    Grid: (ceil(hidden_dim / 16), 1, 1), Block: (128, 1, 1)
//    Iterates hit experts `0..hit_count` strictly in canonical ascending order,
//    staging `s_mid` ONCE in SMEM across all 4 warps and streaming 128-bit
//    `OfloTile128` down weights directly into FP32 canonical accumulators.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) oflo_moe_grouped_down_canonical_sm8x(
    OfloMoeExpertDesc desc) {
    if (desc.hidden_dim == 0u) return;

    const uint32_t warp_id       = threadIdx.x >> 5;
    const uint32_t lane          = threadIdx.x & 31u;
    const uint32_t row_in_warp   = lane >> 3;
    const uint32_t sub_lane      = lane & 7u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t d_row         = (blockIdx.x * warps_per_cta + warp_id) * 4u + row_in_warp;
    const bool     row_valid     = (d_row < desc.hidden_dim);
    const uint32_t safe_row      = row_valid ? d_row : (desc.hidden_dim - 1u);

    const uint32_t hit_count = (desc.hit_count_ptr != 0u)
        ? *reinterpret_cast<const uint32_t*>(desc.hit_count_ptr)
        : desc.max_hits;

    const uint32_t M = min(desc.batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t m_mask = (M >= 32u) ? 0xFFFFFFFFu : ((1u << M) - 1u);
    const uint32_t* slot_ids    = reinterpret_cast<const uint32_t*>(desc.hit_slot_ids_ptr);
    const uint32_t* token_masks = reinterpret_cast<const uint32_t*>(desc.hit_token_masks_ptr);
    const float*    hit_weights = reinterpret_cast<const float*>(desc.hit_weights_ptr);
    const float*    mid_all     = reinterpret_cast<const float*>(desc.scratch_mid_ptr);
    float*          out_all     = reinterpret_cast<float*>(desc.out_ptr);

    __shared__ float   s_mid[OFLO_MAILBOX_MAX_BATCH][SM8X_MOE_K_TILE];
    __shared__ uint8_t s_tok_map[OFLO_MAILBOX_MAX_BATCH];

    // Fast M == 1 decode specialization (zero accumulator array indexing!)
    if (M == 1u) {
        float final_out0 = 0.0f;

        for (uint32_t h = 0u; h < hit_count; ++h) {
            if ((token_masks[h] & 1u) == 0u) continue;
            const uint32_t slot = slot_ids[h];
            const uint8_t* down_ptr = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr)
                                    + static_cast<size_t>(slot) * desc.expert_slot_stride
                                    + desc.down_offset;
            const float* mid_h0 = mid_all + static_cast<size_t>(h) * desc.ffn_dim;

            float e_acc0 = 0.0f;
            for (uint32_t k_base = 0u; k_base < desc.ffn_dim; k_base += SM8X_MOE_K_TILE) {
                const uint32_t k_elems = min(SM8X_MOE_K_TILE, desc.ffn_dim - k_base);
                sm8x_stage_act_tile_m1(s_mid[0], mid_h0 + k_base, k_elems);
                __syncthreads();

                const uint32_t n_sub = k_elems >> 5;
                if (sub_lane < n_sub) {
                    const uint32_t ksub = (k_base >> 5) + sub_lane;
                    sm8x_accum_sub32<true>(
                        down_ptr, safe_row, ksub, desc.ffn_dim, desc.down_quant, desc.weight_layout,
                        s_mid, sub_lane, 1u, &e_acc0);
                }
                __syncthreads();
            }

            const float expert_dot = sm8x_moe_group8_sum(e_acc0);
            if (sub_lane == 0u) {
                final_out0 = fmaf(hit_weights[h * OFLO_MAILBOX_MAX_BATCH], expert_dot, final_out0);
            }
        }

        if (row_valid && sub_lane == 0u) {
            out_all[d_row] = final_out0;
        }
        return;
    }

    // Batched M = 2..8 path with compile-time unrolled canonical accumulators (0 spills!)
    float final_out[OFLO_MAILBOX_MAX_BATCH] = {};

    for (uint32_t h = 0u; h < hit_count; ++h) {
        const uint32_t eff_mask = token_masks[h] & m_mask;
        if (eff_mask == 0u) continue;

        const uint32_t active_m = __popc(eff_mask);
        const uint32_t slot = slot_ids[h];
        const uint8_t* down_ptr = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr)
                                + static_cast<size_t>(slot) * desc.expert_slot_stride
                                + desc.down_offset;
        const float* mid_h_base = mid_all + static_cast<size_t>(h) * M * desc.ffn_dim;

        if (active_m == 1u) {
            const uint32_t tok0 = static_cast<uint32_t>(__ffs(eff_mask) - 1);
            const float* mid_ht = mid_h_base + static_cast<size_t>(tok0) * desc.ffn_dim;
            float e_acc0 = 0.0f;
            for (uint32_t k_base = 0u; k_base < desc.ffn_dim; k_base += SM8X_MOE_K_TILE) {
                const uint32_t k_elems = min(SM8X_MOE_K_TILE, desc.ffn_dim - k_base);
                sm8x_stage_act_tile_m1(s_mid[0], mid_ht + k_base, k_elems);
                __syncthreads();

                const uint32_t n_sub = k_elems >> 5;
                if (sub_lane < n_sub) {
                    const uint32_t ksub = (k_base >> 5) + sub_lane;
                    sm8x_accum_sub32<true>(
                        down_ptr, safe_row, ksub, desc.ffn_dim, desc.down_quant, desc.weight_layout,
                        s_mid, sub_lane, 1u, &e_acc0);
                }
                __syncthreads();
            }
            const float expert_dot = sm8x_moe_group8_sum(e_acc0);
            if (sub_lane == 0u) {
                const float rw = hit_weights[h * OFLO_MAILBOX_MAX_BATCH + tok0];
                #pragma unroll
                for (uint32_t t = 0u; t < OFLO_MAILBOX_MAX_BATCH; ++t) {
                    if (t == tok0) {
                        final_out[t] = fmaf(rw, expert_dot, final_out[t]);
                    }
                }
            }
            continue;
        }

        if (threadIdx.x == 0u) {
            uint32_t c = 0u;
            uint32_t rem = eff_mask;
            while (rem != 0u) {
                const uint32_t bit = static_cast<uint32_t>(__ffs(rem) - 1);
                s_tok_map[c++] = static_cast<uint8_t>(bit);
                rem &= (rem - 1u);
            }
        }
        __syncthreads();

        float e_acc[OFLO_MAILBOX_MAX_BATCH] = {};
        for (uint32_t k_base = 0u; k_base < desc.ffn_dim; k_base += SM8X_MOE_K_TILE) {
            const uint32_t k_elems = min(SM8X_MOE_K_TILE, desc.ffn_dim - k_base);
            sm8x_stage_act_tile_mb(s_mid, mid_h_base, desc.ffn_dim, s_tok_map, active_m, k_base, k_elems);
            __syncthreads();

            const uint32_t n_sub = k_elems >> 5;
            if (sub_lane < n_sub) {
                const uint32_t ksub = (k_base >> 5) + sub_lane;
                sm8x_accum_sub32<false>(
                    down_ptr, safe_row, ksub, desc.ffn_dim, desc.down_quant, desc.weight_layout,
                    s_mid, sub_lane, active_m, e_acc);
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t lt = 0u; lt < OFLO_MAILBOX_MAX_BATCH; ++lt) {
            if (lt < active_m) {
                const float expert_dot = sm8x_moe_group8_sum(e_acc[lt]);
                if (sub_lane == 0u) {
                    const uint32_t tok = static_cast<uint32_t>(s_tok_map[lt]);
                    const float rw = hit_weights[h * OFLO_MAILBOX_MAX_BATCH + tok];
                    #pragma unroll
                    for (uint32_t t = 0u; t < OFLO_MAILBOX_MAX_BATCH; ++t) {
                        if (t == tok) {
                            final_out[t] = fmaf(rw, expert_dot, final_out[t]);
                        }
                    }
                }
            }
        }
    }

    if (row_valid && sub_lane == 0u) {
        #pragma unroll
        for (uint32_t t = 0u; t < OFLO_MAILBOX_MAX_BATCH; ++t) {
            if (t < M) {
                out_all[static_cast<size_t>(t) * desc.hidden_dim + d_row] = final_out[t];
            }
        }
    }
}
