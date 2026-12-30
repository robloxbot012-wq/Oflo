// Oflo v8 Ampere / Ada Heterogeneous LAN Cluster Fallback Kernels (sm_86 / sm_89)
//
// Architecture:
// - Strictly SM80+ / SM86 / SM89 safe (ZERO Blackwell-only tcgen05, TMEM, TMA, or mxf4nvf4).
// - Coalesced 128-bit (`ld.global.cs.v4.u32`) OfloTile128 SoA GEMV & Batched-GEMV covering
//   Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL, MXFP4, plus all 18 OfloQuantFormat types in both
//   OfloTile128 SoA and Raw GGUF layouts.
// - Guaranteed 0.00e0 bit-exact `batch == single` parity for arbitrary `rows % 4 != 0` via a
//   single unified templated warp-uniform accumulation engine (no divergent warp shuffles).
// - 2-stage `cp.async` double-buffered SMEM + 16B XOR-swizzled `ldmatrix.m8n8.x4` +
//   `mma.sync.aligned.m16n8k16` FP16/BF16 Tensor Core GEMM (and native `m16n8k32` FP8 E4M3
//   Tensor Core GEMM on Ada `sm_89` with exact BF16 fallback on Ampere `sm_86`).

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

// Warp-uniform 8-lane group reduction (lanes [8*g .. 8*g+7]); MUST be executed by all 32 lanes.
__device__ __forceinline__ float sm8x_group8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t sm8x_pack_f32x2_to_bf16x2(float lo, float hi) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

#if OFLO_HAS_FP8_MMA
__device__ __forceinline__ uint32_t sm8x_pack_u8x4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    return static_cast<uint32_t>(b0) |
           (static_cast<uint32_t>(b1) << 8) |
           (static_cast<uint32_t>(b2) << 16) |
           (static_cast<uint32_t>(b3) << 24);
}
#endif

__device__ __forceinline__ void sm8x_cp_async_ca_16_z(
    void* smem_ptr, const void* gmem_ptr, uint32_t src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
#else
    if (src_bytes == 16u) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void sm8x_cp_async_cg_16_z(
    void* smem_ptr, const void* gmem_ptr, uint32_t src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
#else
    if (src_bytes == 16u) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void sm8x_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

// ---------------------------------------------------------------------------
// Coalesced 128-bit OfloTile128 Sub-Block Dot Helpers
// Shared verbatim by single (M=1) and batched (M<=8) GEMV for 0.00e0 parity.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float sm8x_q4k_words_dot_x32(
    uint4 v0, uint4 v1, uint32_t hi_shift, float dl, float ml, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float sum_qx = 0.0f;
    float sum_x  = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t word = words[w];
        const float4 xv = __ldg(&xf4[w]);
        sum_qx = fmaf(static_cast<float>((word >> (0u  + hi_shift)) & 0x0Fu), xv.x, sum_qx);
        sum_qx = fmaf(static_cast<float>((word >> (8u  + hi_shift)) & 0x0Fu), xv.y, sum_qx);
        sum_qx = fmaf(static_cast<float>((word >> (16u + hi_shift)) & 0x0Fu), xv.z, sum_qx);
        sum_qx = fmaf(static_cast<float>((word >> (24u + hi_shift)) & 0x0Fu), xv.w, sum_qx);
        sum_x += (xv.x + xv.y) + (xv.z + xv.w);
    }
    return fmaf(dl, sum_qx, __fmul_rn(-ml, sum_x));
}

__device__ __forceinline__ float sm8x_q5k_words_dot_x32(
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
        const float4 xv = __ldg(&xf4[w]);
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

__device__ __forceinline__ float sm8x_q6k_words_dot_x32(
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
        const float4 xv = __ldg(&xf4[w]);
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
        const float4 xv = __ldg(&xf4[w]);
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

__device__ __forceinline__ float sm8x_q8_0_words_dot_x32(
    uint4 v0, uint4 v1, float d, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t word = words[w];
        const float4 xv = __ldg(&xf4[w]);
        sum = fmaf(static_cast<float>(static_cast<int8_t>((word >> 0u)  & 0xFFu)), xv.x, sum);
        sum = fmaf(static_cast<float>(static_cast<int8_t>((word >> 8u)  & 0xFFu)), xv.y, sum);
        sum = fmaf(static_cast<float>(static_cast<int8_t>((word >> 16u) & 0xFFu)), xv.z, sum);
        sum = fmaf(static_cast<float>(static_cast<int8_t>((word >> 24u) & 0xFFu)), xv.w, sum);
    }
    return __fmul_rn(d, sum);
}

__device__ __forceinline__ float sm8x_iq4nl_words_dot_x32(
    uint4 v, float dl, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = words[w];
        const float4 xlo = __ldg(&xf4[w]);
        const float4 xhi = __ldg(&xf4[w + 4]);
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

__device__ __forceinline__ float sm8x_mxfp4_words_dot_x32(
    uint4 v, float d, const float* __restrict__ xf) {
    const float4* xf4 = reinterpret_cast<const float4*>(xf);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = words[w];
        const float4 xlo = __ldg(&xf4[w]);
        const float4 xhi = __ldg(&xf4[w + 4]);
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

// ---------------------------------------------------------------------------
// Unified Single/Batched GEMV Engine (0.00e0 `batch == single` for ALL rows)
// ---------------------------------------------------------------------------
template <bool IS_BATCH>
__device__ __forceinline__ void sm8x_gemv_core(
    const void* __restrict__ w_ptr,
    const void* __restrict__ a_ptr,
    void*       __restrict__ c_ptr,
    uint32_t rows,
    uint32_t cols,
    uint32_t M,
    uint16_t quant_format,
    uint8_t  weight_layout,
    uint8_t  a_dtype,
    uint8_t  c_dtype,
    uint8_t  accumulate,
    float    alpha,
    float    beta) {
    constexpr uint32_t MAX_M = IS_BATCH ? OFLO_MAILBOX_MAX_BATCH : 1u;

    const uint32_t warp_id       = threadIdx.x >> 5;
    const uint32_t lane          = threadIdx.x & 31u;
    const uint32_t row_in_warp   = lane >> 3;        // 0..3 (4 rows/warp)
    const uint32_t sub_lane      = lane & 7u;        // 0..7 (8 lanes/row)
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t row           = (blockIdx.x * warps_per_cta + warp_id) * 4u + row_in_warp;
    const bool     valid         = (row < rows);

    float acc[MAX_M];
    #pragma unroll
    for (uint32_t t = 0; t < MAX_M; ++t) acc[t] = 0.0f;

    const uint32_t n_sub32 = cols >> 5;
    const bool x_f32_aligned16 =
        (a_dtype == OFLO_ACT_F32) &&
        ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0u) &&
        ((cols & 31u) == 0u);
    const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u);

    bool handled = false;

    // Fast coalesced 128-bit OfloTile128 SoA paths (identical math for M=1 and M<=8!)
    if (weight_layout == OFLO_LAYOUT_TILE128_SOA && x_f32_aligned16 && w_aligned16) {
        const float* xf = reinterpret_cast<const float*>(a_ptr);
        const uint32_t tile_r = row >> 5;
        const uint32_t lr     = row & 31u;

        if (quant_format == OFLO_QUANT_Q4_K && ((cols & 255u) == 0u)) {
            handled = true;
            if (valid) {
                const uint32_t k_tiles = cols >> 8;
                const auto* tiles = reinterpret_cast<const Tile128Q4K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                const uint32_t g = sub_lane >> 1;
                const uint32_t hi_shift = (sub_lane & 1u) << 2;
                for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                    const Tile128Q4K& tile = tiles[kt];
                    const float d    = fp16_bits_to_f32(__ldg(&tile.d[lr]));
                    const float dmin = fp16_bits_to_f32(__ldg(&tile.dmin[lr]));
                    uint8_t sc, m;
                    get_scale_min_k4(static_cast<int>(sub_lane), tile.scales[lr], sc, m);
                    const float dl = d * static_cast<float>(sc);
                    const float ml = dmin * static_cast<float>(m);
                    const uint8_t* qbase = tile.qs[lr] + g * 32u;
                    const uint4 v0 = ldg_cs_u128(qbase + 0);
                    const uint4 v1 = ldg_cs_u128(qbase + 16);
                    const uint32_t k_off = kt * 256u + sub_lane * 32u;
                    if constexpr (!IS_BATCH) {
                        acc[0] = __fadd_rn(acc[0], sm8x_q4k_words_dot_x32(v0, v1, hi_shift, dl, ml, xf + k_off));
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < MAX_M; ++t) {
                            if (t < M) {
                                acc[t] = __fadd_rn(acc[t], sm8x_q4k_words_dot_x32(v0, v1, hi_shift, dl, ml, xf + static_cast<size_t>(t) * cols + k_off));
                            }
                        }
                    }
                }
            }
        } else if (quant_format == OFLO_QUANT_Q5_K && ((cols & 255u) == 0u)) {
            handled = true;
            if (valid) {
                const uint32_t k_tiles = cols >> 8;
                const auto* tiles = reinterpret_cast<const Tile128Q5K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                const uint32_t g = sub_lane >> 1;
                const uint32_t hi_shift = (sub_lane & 1u) << 2;
                for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                    const Tile128Q5K& tile = tiles[kt];
                    const float d    = fp16_bits_to_f32(__ldg(&tile.d[lr]));
                    const float dmin = fp16_bits_to_f32(__ldg(&tile.dmin[lr]));
                    uint8_t sc, m;
                    get_scale_min_k4(static_cast<int>(sub_lane), tile.scales[lr], sc, m);
                    const float dl = d * static_cast<float>(sc);
                    const float ml = dmin * static_cast<float>(m);
                    const uint8_t* qbase = tile.qs[lr] + g * 32u;
                    const uint8_t* hbase = tile.qh[lr];
                    const uint4 qv0 = ldg_cs_u128(qbase + 0);
                    const uint4 qv1 = ldg_cs_u128(qbase + 16);
                    const uint4 hv0 = ldg_cs_u128(hbase + 0);
                    const uint4 hv1 = ldg_cs_u128(hbase + 16);
                    const uint32_t k_off = kt * 256u + sub_lane * 32u;
                    if constexpr (!IS_BATCH) {
                        acc[0] = __fadd_rn(acc[0], sm8x_q5k_words_dot_x32(qv0, qv1, hv0, hv1, hi_shift, sub_lane, dl, ml, xf + k_off));
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < MAX_M; ++t) {
                            if (t < M) {
                                acc[t] = __fadd_rn(acc[t], sm8x_q5k_words_dot_x32(qv0, qv1, hv0, hv1, hi_shift, sub_lane, dl, ml, xf + static_cast<size_t>(t) * cols + k_off));
                            }
                        }
                    }
                }
            }
        } else if (quant_format == OFLO_QUANT_Q6_K && ((cols & 255u) == 0u)) {
            handled = true;
            if (valid) {
                const uint32_t k_tiles = cols >> 8;
                const auto* tiles = reinterpret_cast<const Tile128Q6K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                const uint32_t half_idx  = sub_lane >> 2;
                const uint32_t q_in_half = sub_lane & 3u;
                const uint32_t ql_off    = half_idx * 64u + ((q_in_half & 1u) ? 32u : 0u);
                const uint32_t qh_off    = half_idx * 32u;
                const uint32_t sc_idx    = half_idx * 8u + q_in_half * 2u;
                const uint32_t ql_shift  = (q_in_half >= 2u) ? 4u : 0u;
                const uint32_t qh_shift  = q_in_half * 2u;
                for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                    const Tile128Q6K& tile = tiles[kt];
                    const float d   = fp16_bits_to_f32(__ldg(&tile.d[lr]));
                    const float ds0 = d * static_cast<float>(__ldg(&tile.scales[lr][sc_idx + 0u]));
                    const float ds1 = d * static_cast<float>(__ldg(&tile.scales[lr][sc_idx + 1u]));
                    const uint4 ql0 = ldg_cs_u128(tile.ql[lr] + ql_off + 0u);
                    const uint4 ql1 = ldg_cs_u128(tile.ql[lr] + ql_off + 16u);
                    const uint4 qh0 = ldg_cs_u128(tile.qh[lr] + qh_off + 0u);
                    const uint4 qh1 = ldg_cs_u128(tile.qh[lr] + qh_off + 16u);
                    const uint32_t k_off = kt * 256u + sub_lane * 32u;
                    if constexpr (!IS_BATCH) {
                        acc[0] = __fadd_rn(acc[0], sm8x_q6k_words_dot_x32(ql0, ql1, qh0, qh1, ql_shift, qh_shift, ds0, ds1, xf + k_off));
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < MAX_M; ++t) {
                            if (t < M) {
                                acc[t] = __fadd_rn(acc[t], sm8x_q6k_words_dot_x32(ql0, ql1, qh0, qh1, ql_shift, qh_shift, ds0, ds1, xf + static_cast<size_t>(t) * cols + k_off));
                            }
                        }
                    }
                }
            }
        } else if (quant_format == OFLO_QUANT_Q8_0 && ((cols & 127u) == 0u)) {
            handled = true;
            if (valid) {
                const uint32_t k_tiles = cols >> 7;
                const auto* tiles = reinterpret_cast<const Tile128Q8_0*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                    const Tile128Q8_0& tile = tiles[ksub >> 2];
                    const uint32_t sub = ksub & 3u;
                    const float d = fp16_bits_to_f32(__ldg(&tile.d[lr][sub]));
                    const int8_t* qbase = tile.qs[lr] + sub * 32u;
                    const uint4 v0 = ldg_cs_u128(qbase + 0);
                    const uint4 v1 = ldg_cs_u128(qbase + 16);
                    const uint32_t k_off = ksub * 32u;
                    if constexpr (!IS_BATCH) {
                        acc[0] = __fadd_rn(acc[0], sm8x_q8_0_words_dot_x32(v0, v1, d, xf + k_off));
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < MAX_M; ++t) {
                            if (t < M) {
                                acc[t] = __fadd_rn(acc[t], sm8x_q8_0_words_dot_x32(v0, v1, d, xf + static_cast<size_t>(t) * cols + k_off));
                            }
                        }
                    }
                }
            }
        } else if (quant_format == OFLO_QUANT_IQ4_XS && ((cols & 255u) == 0u)) {
            handled = true;
            if (valid) {
                const uint32_t k_tiles = cols >> 8;
                const auto* tiles = reinterpret_cast<const Tile128IQ4XS*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                    const Tile128IQ4XS& tile = tiles[kt];
                    const float d = fp16_bits_to_f32(__ldg(&tile.d[lr]));
                    const uint16_t sh = __ldg(&tile.scales_h[lr]);
                    const uint8_t  sl = __ldg(&tile.scales_l[lr][sub_lane >> 1]);
                    const int32_t ls = static_cast<int32_t>(
                        ((sl >> (4u * (sub_lane & 1u))) & 0x0Fu) |
                        (((sh >> (2u * sub_lane)) & 3u) << 4));
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint4 v = ldg_cs_u128(tile.qs[lr] + sub_lane * 16u);
                    const uint32_t k_off = kt * 256u + sub_lane * 32u;
                    if constexpr (!IS_BATCH) {
                        acc[0] = __fadd_rn(acc[0], sm8x_iq4nl_words_dot_x32(v, dl, xf + k_off));
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < MAX_M; ++t) {
                            if (t < M) {
                                acc[t] = __fadd_rn(acc[t], sm8x_iq4nl_words_dot_x32(v, dl, xf + static_cast<size_t>(t) * cols + k_off));
                            }
                        }
                    }
                }
            }
        } else if (quant_format == OFLO_QUANT_IQ4_NL && ((cols & 127u) == 0u)) {
            handled = true;
            if (valid) {
                const uint32_t k_tiles = cols >> 7;
                const auto* tiles = reinterpret_cast<const Tile128IQ4NL*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                    const Tile128IQ4NL& tile = tiles[ksub >> 2];
                    const uint32_t sub = ksub & 3u;
                    const float d = fp16_bits_to_f32(__ldg(&tile.d[lr][sub]));
                    const uint4 v = ldg_cs_u128(tile.qs[lr] + sub * 16u);
                    const uint32_t k_off = ksub * 32u;
                    if constexpr (!IS_BATCH) {
                        acc[0] = __fadd_rn(acc[0], sm8x_iq4nl_words_dot_x32(v, d, xf + k_off));
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < MAX_M; ++t) {
                            if (t < M) {
                                acc[t] = __fadd_rn(acc[t], sm8x_iq4nl_words_dot_x32(v, d, xf + static_cast<size_t>(t) * cols + k_off));
                            }
                        }
                    }
                }
            }
        } else if (quant_format == OFLO_QUANT_MXFP4 && ((cols & 127u) == 0u)) {
            handled = true;
            if (valid) {
                const uint32_t k_tiles = cols >> 7;
                const auto* tiles = reinterpret_cast<const Tile128Mxfp4*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                    const Tile128Mxfp4& tile = tiles[ksub >> 2];
                    const uint32_t sub = ksub & 3u;
                    const float d = e8m0_to_fp32_half(__ldg(&tile.e[lr][sub]));
                    const uint4 v = ldg_cs_u128(tile.qs[lr] + sub * 16u);
                    const uint32_t k_off = ksub * 32u;
                    if constexpr (!IS_BATCH) {
                        acc[0] = __fadd_rn(acc[0], sm8x_mxfp4_words_dot_x32(v, d, xf + k_off));
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < MAX_M; ++t) {
                            if (t < M) {
                                acc[t] = __fadd_rn(acc[t], sm8x_mxfp4_words_dot_x32(v, d, xf + static_cast<size_t>(t) * cols + k_off));
                            }
                        }
                    }
                }
            }
        }
    }

    // Generic bit-exact path covering ALL 18 quant formats (Raw GGUF & remaining Tile128 SoA)
    if (!handled && valid) {
        for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
            float w32[32];
            load_dequant_sub32(w_ptr, row, ksub, cols, quant_format, weight_layout, w32);
            const uint32_t k_off = ksub * 32u;
            const uint32_t m_lim = IS_BATCH ? M : 1u;
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_M; ++t) {
                if (t < m_lim) {
                    const size_t a_row = static_cast<size_t>(t) * cols + k_off;
                    float a_acc = acc[t];
                    if (a_dtype == OFLO_ACT_F32) {
                        const float* af = reinterpret_cast<const float*>(a_ptr) + a_row;
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            a_acc = fmaf(w32[j], af[j], a_acc);
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            a_acc = fmaf(w32[j], read_act_f32(a_ptr, static_cast<uint32_t>(a_row) + j, a_dtype), a_acc);
                        }
                    }
                    acc[t] = a_acc;
                }
            }
        }

        // Non-multiple-of-32 tail (dense formats only)
        const uint32_t tail_start = n_sub32 * 32u;
        if (tail_start < cols && sub_lane == 0u) {
            const uint32_t m_lim = IS_BATCH ? M : 1u;
            for (uint32_t k = tail_start; k < cols; ++k) {
                float wv = 0.0f;
                if (quant_format == OFLO_QUANT_F32) {
                    wv = reinterpret_cast<const float*>(w_ptr)[static_cast<size_t>(row) * cols + k];
                } else if (quant_format == OFLO_QUANT_F16) {
                    wv = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(row) * cols + k]);
                } else if (quant_format == OFLO_QUANT_BF16) {
                    wv = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(row) * cols + k]);
                } else if (quant_format == OFLO_QUANT_FP8_E4M3) {
                    wv = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(w_ptr)[static_cast<size_t>(row) * cols + k]);
                }
                #pragma unroll
                for (uint32_t t = 0u; t < MAX_M; ++t) {
                    if (t < m_lim) {
                        const uint32_t a_idx = static_cast<uint32_t>(static_cast<size_t>(t) * cols + k);
                        acc[t] = fmaf(wv, read_act_f32(a_ptr, a_idx, a_dtype), acc[t]);
                    }
                }
            }
        }
    }

    // Warp-uniform reduction across ALL 32 lanes (safe for arbitrary rows % 4 != 0!)
    const uint32_t m_lim = IS_BATCH ? M : 1u;
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_M; ++t) {
        if (t < m_lim) {
            const float sum = sm8x_group8_sum(acc[t]) * alpha;
            if (valid && sub_lane == 0u) {
                const uint32_t out_idx = IS_BATCH ? (t * rows + row) : row;
                const float prev = accumulate ? (read_act_f32(c_ptr, out_idx, c_dtype) * beta) : 0.0f;
                write_act_f32(c_ptr, out_idx, c_dtype, prev + sum);
            }
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Coalesced 128-bit Decode GEMV for sm_86 / sm_89
//    Grid: (ceil(rows / (4 * warps_per_cta))), Block: (32 * warps_per_cta)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemv_sm8x(OfloGemvDesc desc) {
    sm8x_gemv_core<false>(
        reinterpret_cast<const void*>(desc.weight_ptr),
        reinterpret_cast<const void*>(desc.x_ptr),
        reinterpret_cast<void*>(desc.y_ptr),
        desc.rows,
        desc.cols,
        1u,
        desc.quant_format,
        desc.weight_layout,
        desc.x_dtype,
        desc.y_dtype,
        desc.accumulate,
        desc.scale,
        1.0f);
}

// ---------------------------------------------------------------------------
// 2. Small-Batch Speculative / MTP GEMV (M in 1..8) for sm_86 / sm_89
//    Bit-exact 0.00e0 parity with `oflo_gemv_sm8x` across all 18 quants & rows % 4 != 0.
//    Grid: (ceil(n / (4 * warps_per_cta))), Block: (32 * warps_per_cta)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemv_batch_sm8x(OfloGemmDesc desc) {
    sm8x_gemv_core<true>(
        reinterpret_cast<const void*>(desc.weight_ptr),
        reinterpret_cast<const void*>(desc.a_ptr),
        reinterpret_cast<void*>(desc.c_ptr),
        desc.n,
        desc.k,
        min(desc.m, OFLO_MAILBOX_MAX_BATCH),
        desc.quant_format,
        desc.weight_layout,
        desc.a_dtype,
        desc.c_dtype,
        desc.accumulate,
        desc.alpha,
        desc.beta);
}

// ---------------------------------------------------------------------------
// 3. `cp.async` Double-Buffered Tensor Core Prefill GEMM for sm_86 / sm_89
//    - Seamlessly handles `disp.gemv_batch` (M <= 8, grid_x = ceil(N/16), grid_y = 1)
//      with bit-exact 0.00e0 `batch == single` FP32 parity for arbitrary `N % 4 != 0`.
//    - Native Ada `sm_89` FP8 E4M3 `mma.sync.m16n8k32` (with exact BF16 fallback on `sm_86`).
//    - Native FP16 `mma.sync.m16n8k16` for FP16 x FP16 dense GEMM.
//    - Fused-dequant BF16 `mma.sync.m16n8k16` across all 18 quant formats with 2-stage
//      `cp.async` double-buffered SMEM + 16B XOR-swizzled `ldmatrix.m8n8.x4` (0 bank conflicts).
//    Grid: (ceil(N / 32), ceil(M / 64)), Block: (128)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemm_sm8x(OfloGemmDesc desc) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 32u;

    // Route `disp.gemv_batch` (gridDim.x = ceil(N / 16), gridDim.y = 1, M <= 8) to the exact
    // FP32 coalesced GEMV-batch engine so sm8x achieves 0.00e0 `batch == single` parity!
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t gemv_grid_x   = (desc.n + warps_per_cta * 4u - 1u) / (warps_per_cta * 4u);
    if (desc.m <= OFLO_MAILBOX_MAX_BATCH && gridDim.y == 1u && gridDim.x == gemv_grid_x) {
        sm8x_gemv_core<true>(
            reinterpret_cast<const void*>(desc.weight_ptr),
            reinterpret_cast<const void*>(desc.a_ptr),
            reinterpret_cast<void*>(desc.c_ptr),
            desc.n,
            desc.k,
            desc.m,
            desc.quant_format,
            desc.weight_layout,
            desc.a_dtype,
            desc.c_dtype,
            desc.accumulate,
            desc.alpha,
            desc.beta);
        return;
    }

    const uint32_t tile_n = blockIdx.x * BN;
    const uint32_t tile_m = blockIdx.y * BM;
    if (tile_m >= desc.m || tile_n >= desc.n) return;

    // 28 KiB total static SMEM (fits 3 CTAs/SM on 100 KiB SMEM of sm_86 / sm_89!)
    // Union overlaps FP32 A staging (16 KiB) with Ada sm_89 FP8 double buffers (9 KiB).
    __shared__ alignas(16) uint16_t sA[2][BM][BK]; // 8,192 B (16B XOR-swizzled BF16/FP16)
    __shared__ alignas(16) uint16_t sB[2][BN][BK]; // 4,096 B (16B XOR-swizzled BF16/FP16)
    __shared__ union {
        alignas(16) float sA_f32[2][BM][BK];       // 16,384 B (cp.async F32 A staging)
        struct {
            alignas(16) uint8_t a[2][BM][BK + 16u]; // 6,144 B (sm_89 FP8 double buffer)
            alignas(16) uint8_t b[2][BN][BK + 16u]; // 3,072 B (sm_89 FP8 double buffer)
        } fp8;
    } sStage;

    const uint32_t tid    = threadIdx.x; // 0..127
    const uint32_t warp   = tid >> 5;    // 0..3
    const uint32_t lane   = tid & 31u;   // 0..31
    const uint32_t warp_m = (warp >> 1) * 32u;
    const uint32_t warp_n = (warp & 1u) * 16u;
    const uint32_t gid    = lane >> 2;   // 0..7
    const uint32_t tgrp   = lane & 3u;   // 0..3
    const uint32_t mat    = lane >> 3;   // 0..3 (ldmatrix.x4 matrix index)
    const uint32_t sub_r  = lane & 7u;   // 0..7 (ldmatrix.x4 row)

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* a_ptr = reinterpret_cast<const void*>(desc.a_ptr);
    void*       c_ptr = reinterpret_cast<void*>(desc.c_ptr);

    float acc[2][2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

    const uint32_t num_k_tiles = (desc.k + BK - 1u) / BK;

#if OFLO_HAS_FP8_MMA
    // Native Ada Lovelace (sm_89) FP8 E4M3 Tensor Core path (`mma.sync.m16n8k32`)
    if (desc.quant_format == OFLO_QUANT_FP8_E4M3) {
        const bool a_fp8_async =
            (desc.a_dtype == OFLO_ACT_FP8_E4M3) &&
            ((desc.k & 15u) == 0u) &&
            ((desc.a_ptr & 15ull) == 0ull);
        const bool b_fp8_async =
            ((desc.k & 15u) == 0u) &&
            ((desc.weight_ptr & 15ull) == 0ull);

        auto load_fp8_stage = [&] __device__ (uint32_t st, uint32_t kt) {
            const uint32_t k_base = kt * BK;
            if (a_fp8_async) {
                // 64 rows * 2 chunks of 16B = 128 chunks -> 1 cp.async per thread!
                const uint32_t lm = tid >> 1;
                const uint32_t c16 = tid & 1u;
                const uint32_t gm = tile_m + lm;
                const uint32_t gk = k_base + c16 * 16u;
                const bool ok = (gm < desc.m && gk < desc.k);
                const void* src = ok
                    ? (reinterpret_cast<const uint8_t*>(a_ptr) + static_cast<size_t>(gm) * desc.k + gk)
                    : a_ptr;
                sm8x_cp_async_ca_16_z(&sStage.fp8.a[st][lm][c16 * 16u], src, ok ? 16u : 0u);
            } else {
                for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
                    const uint32_t lm = idx >> 5;
                    const uint32_t lk = idx & 31u;
                    const uint32_t gm = tile_m + lm;
                    const uint32_t gk = k_base + lk;
                    uint8_t qv = 0u;
                    if (gm < desc.m && gk < desc.k) {
                        const size_t a_off = static_cast<size_t>(gm) * desc.k + gk;
                        qv = (desc.a_dtype == OFLO_ACT_FP8_E4M3)
                            ? reinterpret_cast<const uint8_t*>(a_ptr)[a_off]
                            : f32_to_fp8_e4m3(read_act_f32(a_ptr, static_cast<uint32_t>(a_off), desc.a_dtype));
                    }
                    sStage.fp8.a[st][lm][lk] = qv;
                }
            }

            if (b_fp8_async) {
                // 32 rows * 2 chunks of 16B = 64 chunks
                if (tid < 64u) {
                    const uint32_t ln = tid >> 1;
                    const uint32_t c16 = tid & 1u;
                    const uint32_t gn = tile_n + ln;
                    const uint32_t gk = k_base + c16 * 16u;
                    const bool ok = (gn < desc.n && gk < desc.k);
                    const void* src = ok
                        ? (reinterpret_cast<const uint8_t*>(w_ptr) + static_cast<size_t>(gn) * desc.k + gk)
                        : w_ptr;
                    sm8x_cp_async_cg_16_z(&sStage.fp8.b[st][ln][c16 * 16u], src, ok ? 16u : 0u);
                }
            } else {
                for (uint32_t idx = tid; idx < BN * BK; idx += 128u) {
                    const uint32_t ln = idx >> 5;
                    const uint32_t lk = idx & 31u;
                    const uint32_t gn = tile_n + ln;
                    const uint32_t gk = k_base + lk;
                    sStage.fp8.b[st][ln][lk] = (gn < desc.n && gk < desc.k)
                        ? reinterpret_cast<const uint8_t*>(w_ptr)[static_cast<size_t>(gn) * desc.k + gk]
                        : 0u;
                }
            }
            if (a_fp8_async || b_fp8_async) cp_async_commit();
        };

        if (num_k_tiles > 0u) {
            load_fp8_stage(0u, 0u);
            if (a_fp8_async || b_fp8_async) cp_async_wait_group<0>();
            __syncthreads();
        }

        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            const uint32_t cur = kt & 1u;
            const uint32_t nxt = cur ^ 1u;
            const bool has_next = (kt + 1u < num_k_tiles);

            if (has_next) {
                load_fp8_stage(nxt, kt + 1u);
            }

            uint32_t a_frag[2][4];
            uint32_t b_frag[2][2];
            const uint32_t c0 = tgrp * 4u;
            const uint32_t c1 = c0 + 16u;
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint32_t r0 = warp_m + im * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                a_frag[im][0] = sm8x_pack_u8x4(sStage.fp8.a[cur][r0][c0], sStage.fp8.a[cur][r0][c0 + 1], sStage.fp8.a[cur][r0][c0 + 2], sStage.fp8.a[cur][r0][c0 + 3]);
                a_frag[im][1] = sm8x_pack_u8x4(sStage.fp8.a[cur][r1][c0], sStage.fp8.a[cur][r1][c0 + 1], sStage.fp8.a[cur][r1][c0 + 2], sStage.fp8.a[cur][r1][c0 + 3]);
                a_frag[im][2] = sm8x_pack_u8x4(sStage.fp8.a[cur][r0][c1], sStage.fp8.a[cur][r0][c1 + 1], sStage.fp8.a[cur][r0][c1 + 2], sStage.fp8.a[cur][r0][c1 + 3]);
                a_frag[im][3] = sm8x_pack_u8x4(sStage.fp8.a[cur][r1][c1], sStage.fp8.a[cur][r1][c1 + 1], sStage.fp8.a[cur][r1][c1 + 2], sStage.fp8.a[cur][r1][c1 + 3]);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint32_t nr = warp_n + in * 8u + gid;
                b_frag[in][0] = sm8x_pack_u8x4(sStage.fp8.b[cur][nr][c0], sStage.fp8.b[cur][nr][c0 + 1], sStage.fp8.b[cur][nr][c0 + 2], sStage.fp8.b[cur][nr][c0 + 3]);
                b_frag[in][1] = sm8x_pack_u8x4(sStage.fp8.b[cur][nr][c1], sStage.fp8.b[cur][nr][c1 + 1], sStage.fp8.b[cur][nr][c1 + 2], sStage.fp8.b[cur][nr][c1 + 3]);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    mma_m16n8k32_e4m3_f32(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b_frag[in][0], b_frag[in][1],
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                }
            }

            if (has_next) {
                if (a_fp8_async || b_fp8_async) cp_async_wait_group<0>();
                __syncthreads();
            }
        }
    } else
#endif
    {
        // FP16 (pure F16 x F16) or BF16 (all 18 quant formats) `mma.sync.m16n8k16` with
        // 2-stage `cp.async` double-buffered SMEM + 16B XOR-swizzled `ldmatrix.m8n8.x4`.
        const bool use_fp16_mma =
            (desc.quant_format == OFLO_QUANT_F16) && (desc.a_dtype == OFLO_ACT_F16);
        const bool a_direct_async =
            ((use_fp16_mma && desc.a_dtype == OFLO_ACT_F16) ||
             (!use_fp16_mma && desc.a_dtype == OFLO_ACT_BF16)) &&
            ((desc.k & 7u) == 0u) && ((desc.a_ptr & 15ull) == 0ull);
        const bool a_f32_async =
            (!use_fp16_mma && desc.a_dtype == OFLO_ACT_F32) &&
            ((desc.k & 3u) == 0u) && ((desc.a_ptr & 15ull) == 0ull);
        const bool b_direct_async =
            ((use_fp16_mma && desc.quant_format == OFLO_QUANT_F16) ||
             (!use_fp16_mma && desc.quant_format == OFLO_QUANT_BF16)) &&
            ((desc.k & 7u) == 0u) && ((desc.weight_ptr & 15ull) == 0ull);
        const bool any_async = a_direct_async || a_f32_async || b_direct_async;

        // Precompute static ldmatrix.x4 row/swizzle coordinates (0 bank conflicts!)
        const uint32_t a_ldm_r0   = warp_m + ((mat & 1u) << 3) + sub_r;
        const uint32_t a_ldm_r1   = a_ldm_r0 + 16u;
        const uint32_t a_ldm_sw0  = (a_ldm_r0 >> 1) & 3u;
        const uint32_t a_ldm_sw1  = (a_ldm_r1 >> 1) & 3u;
        const uint32_t a_ldm_cadd = mat >> 1;

        const uint32_t b_ldm_r    = warp_n + ((mat >> 1) << 3) + sub_r;
        const uint32_t b_ldm_sw   = (b_ldm_r >> 1) & 3u;
        const uint32_t b_ldm_cadd = mat & 1u;

        auto issue_async_stage = [&] __device__ (uint32_t st, uint32_t kt) {
            const uint32_t k_base = kt * BK;
            if (a_direct_async) {
                // 64 * 4 = 256 chunks of 16B (8 half/bf16) -> 2 cp.async per thread
                #pragma unroll
                for (uint32_t iter = 0u; iter < 2u; ++iter) {
                    const uint32_t c_idx  = tid + iter * 128u;
                    const uint32_t lm     = c_idx >> 2;
                    const uint32_t c8     = c_idx & 3u;
                    const uint32_t c_swiz = c8 ^ ((lm >> 1) & 3u);
                    const uint32_t gm     = tile_m + lm;
                    const uint32_t gk     = k_base + c8 * 8u;
                    const bool ok = (gm < desc.m && gk < desc.k);
                    const void* src = ok
                        ? (reinterpret_cast<const uint16_t*>(a_ptr) + static_cast<size_t>(gm) * desc.k + gk)
                        : a_ptr;
                    sm8x_cp_async_ca_16_z(&sA[st][lm][c_swiz * 8u], src, ok ? 16u : 0u);
                }
            } else if (a_f32_async) {
                // 64 * 8 = 512 chunks of 16B (4 floats) -> 4 cp.async per thread (2 chunks of 8 floats)
                #pragma unroll
                for (uint32_t iter = 0u; iter < 2u; ++iter) {
                    const uint32_t c_idx = tid + iter * 128u;
                    const uint32_t lm    = c_idx >> 2;
                    const uint32_t c8    = c_idx & 3u;
                    const uint32_t gm    = tile_m + lm;
                    const uint32_t gk0   = k_base + c8 * 8u;
                    const uint32_t gk1   = gk0 + 4u;
                    const bool ok0 = (gm < desc.m && gk0 < desc.k);
                    const bool ok1 = (gm < desc.m && gk1 < desc.k);
                    const float* row_f = reinterpret_cast<const float*>(a_ptr) + static_cast<size_t>(gm) * desc.k;
                    sm8x_cp_async_ca_16_z(&sStage.sA_f32[st][lm][c8 * 8u + 0u], ok0 ? (row_f + gk0) : a_ptr, ok0 ? 16u : 0u);
                    sm8x_cp_async_ca_16_z(&sStage.sA_f32[st][lm][c8 * 8u + 4u], ok1 ? (row_f + gk1) : a_ptr, ok1 ? 16u : 0u);
                }
            }

            if (b_direct_async) {
                // 32 * 4 = 128 chunks of 16B (8 half/bf16) -> 1 cp.async per thread!
                const uint32_t ln     = tid >> 2;
                const uint32_t c8     = tid & 3u;
                const uint32_t c_swiz = c8 ^ ((ln >> 1) & 3u);
                const uint32_t gn     = tile_n + ln;
                const uint32_t gk     = k_base + c8 * 8u;
                const bool ok = (gn < desc.n && gk < desc.k);
                const void* src = ok
                    ? (reinterpret_cast<const uint16_t*>(w_ptr) + static_cast<size_t>(gn) * desc.k + gk)
                    : w_ptr;
                sm8x_cp_async_cg_16_z(&sB[st][ln][c_swiz * 8u], src, ok ? 16u : 0u);
            }

            if (any_async) cp_async_commit();
        };

        auto finish_a_stage = [&] __device__ (uint32_t st, uint32_t kt) {
            if (a_direct_async) return;
            const uint32_t k_base = kt * BK;
            if (a_f32_async) {
                // Thread `tid` converts the exact same 2x8 floats it cp.async'd (zero cross-thread dep!)
                #pragma unroll
                for (uint32_t iter = 0u; iter < 2u; ++iter) {
                    const uint32_t c_idx  = tid + iter * 128u;
                    const uint32_t lm     = c_idx >> 2;
                    const uint32_t c8     = c_idx & 3u;
                    const uint32_t c_swiz = c8 ^ ((lm >> 1) & 3u);
                    const float4 f0 = *reinterpret_cast<const float4*>(&sStage.sA_f32[st][lm][c8 * 8u + 0u]);
                    const float4 f1 = *reinterpret_cast<const float4*>(&sStage.sA_f32[st][lm][c8 * 8u + 4u]);
                    uint4 packed;
                    packed.x = sm8x_pack_f32x2_to_bf16x2(f0.x, f0.y);
                    packed.y = sm8x_pack_f32x2_to_bf16x2(f0.z, f0.w);
                    packed.z = sm8x_pack_f32x2_to_bf16x2(f1.x, f1.y);
                    packed.w = sm8x_pack_f32x2_to_bf16x2(f1.z, f1.w);
                    *reinterpret_cast<uint4*>(&sA[st][lm][c_swiz * 8u]) = packed;
                }
            } else {
                // General fallback for F16/FP8/unaligned A
                #pragma unroll
                for (uint32_t iter = 0u; iter < 2u; ++iter) {
                    const uint32_t c_idx  = tid + iter * 128u;
                    const uint32_t lm     = c_idx >> 2;
                    const uint32_t c8     = c_idx & 3u;
                    const uint32_t c_swiz = c8 ^ ((lm >> 1) & 3u);
                    const uint32_t gm     = tile_m + lm;
                    const uint32_t gk0    = k_base + c8 * 8u;
                    uint16_t vals[8];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t gk = gk0 + j;
                        uint16_t bv = 0u;
                        if (gm < desc.m && gk < desc.k) {
                            const size_t a_off = static_cast<size_t>(gm) * desc.k + gk;
                            if (use_fp16_mma) {
                                bv = reinterpret_cast<const uint16_t*>(a_ptr)[a_off];
                            } else {
                                bv = f32_to_bf16_bits(read_act_f32(a_ptr, static_cast<uint32_t>(a_off), desc.a_dtype));
                            }
                        }
                        vals[j] = bv;
                    }
                    uint4 packed;
                    packed.x = static_cast<uint32_t>(vals[0]) | (static_cast<uint32_t>(vals[1]) << 16);
                    packed.y = static_cast<uint32_t>(vals[2]) | (static_cast<uint32_t>(vals[3]) << 16);
                    packed.z = static_cast<uint32_t>(vals[4]) | (static_cast<uint32_t>(vals[5]) << 16);
                    packed.w = static_cast<uint32_t>(vals[6]) | (static_cast<uint32_t>(vals[7]) << 16);
                    *reinterpret_cast<uint4*>(&sA[st][lm][c_swiz * 8u]) = packed;
                }
            }
        };

        auto load_b_dequant = [&] __device__ (uint32_t st, uint32_t kt) {
            if (b_direct_async) return;
            if (tid < BN) {
                const uint32_t k_base = kt * BK;
                const uint32_t gn     = tile_n + tid;
                const uint32_t sw_row = (tid >> 1) & 3u;
                if (gn < desc.n && k_base + 32u <= desc.k) {
                    float w32[32];
                    load_dequant_sub32(w_ptr, gn, kt, desc.k, desc.quant_format, desc.weight_layout, w32);
                    #pragma unroll
                    for (uint32_t c8 = 0u; c8 < 4u; ++c8) {
                        const uint32_t base = c8 * 8u;
                        uint4 packed;
                        packed.x = sm8x_pack_f32x2_to_bf16x2(w32[base + 0], w32[base + 1]);
                        packed.y = sm8x_pack_f32x2_to_bf16x2(w32[base + 2], w32[base + 3]);
                        packed.z = sm8x_pack_f32x2_to_bf16x2(w32[base + 4], w32[base + 5]);
                        packed.w = sm8x_pack_f32x2_to_bf16x2(w32[base + 6], w32[base + 7]);
                        *reinterpret_cast<uint4*>(&sB[st][tid][(c8 ^ sw_row) * 8u]) = packed;
                    }
                } else {
                    #pragma unroll
                    for (uint32_t c8 = 0u; c8 < 4u; ++c8) {
                        uint16_t vals[8];
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t gk = k_base + c8 * 8u + j;
                            uint16_t bv = 0u;
                            if (gn < desc.n && gk < desc.k) {
                                if (use_fp16_mma) {
                                    bv = reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(gn) * desc.k + gk];
                                } else {
                                    float wv = 0.0f;
                                    if (desc.quant_format == OFLO_QUANT_F32) {
                                        wv = reinterpret_cast<const float*>(w_ptr)[static_cast<size_t>(gn) * desc.k + gk];
                                    } else if (desc.quant_format == OFLO_QUANT_F16) {
                                        wv = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(gn) * desc.k + gk]);
                                    } else if (desc.quant_format == OFLO_QUANT_BF16) {
                                        wv = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(gn) * desc.k + gk]);
                                    } else if (desc.quant_format == OFLO_QUANT_FP8_E4M3) {
                                        wv = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(w_ptr)[static_cast<size_t>(gn) * desc.k + gk]);
                                    }
                                    bv = f32_to_bf16_bits(wv);
                                }
                            }
                            vals[j] = bv;
                        }
                        uint4 packed;
                        packed.x = static_cast<uint32_t>(vals[0]) | (static_cast<uint32_t>(vals[1]) << 16);
                        packed.y = static_cast<uint32_t>(vals[2]) | (static_cast<uint32_t>(vals[3]) << 16);
                        packed.z = static_cast<uint32_t>(vals[4]) | (static_cast<uint32_t>(vals[5]) << 16);
                        packed.w = static_cast<uint32_t>(vals[6]) | (static_cast<uint32_t>(vals[7]) << 16);
                        *reinterpret_cast<uint4*>(&sB[st][tid][(c8 ^ sw_row) * 8u]) = packed;
                    }
                }
            }
        };

        // Prologue: stage 0
        if (num_k_tiles > 0u) {
            issue_async_stage(0u, 0u);
            load_b_dequant(0u, 0u);
            if (any_async) cp_async_wait_group<0>();
            finish_a_stage(0u, 0u);
            __syncthreads();
        }

        // Main 2-stage double-buffered K-tile loop (1 __syncthreads() per K-tile!)
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            const uint32_t cur = kt & 1u;
            const uint32_t nxt = cur ^ 1u;
            const bool has_next = (kt + 1u < num_k_tiles);

            if (has_next) {
                issue_async_stage(nxt, kt + 1u);
            }

            // Two K=16 Tensor Core MMA steps over BK=32 using zero-bank-conflict ldmatrix.x4
            #pragma unroll
            for (uint32_t c_base = 0u; c_base < 4u; c_base += 2u) {
                uint32_t a00, a01, a02, a03;
                uint32_t a10, a11, a12, a13;
                uint32_t b0, b1, b2, b3;

                sm8x_ldmatrix_x4(a00, a01, a02, a03, &sA[cur][a_ldm_r0][((c_base + a_ldm_cadd) ^ a_ldm_sw0) * 8u]);
                sm8x_ldmatrix_x4(a10, a11, a12, a13, &sA[cur][a_ldm_r1][((c_base + a_ldm_cadd) ^ a_ldm_sw1) * 8u]);
                sm8x_ldmatrix_x4(b0, b1, b2, b3,     &sB[cur][b_ldm_r][((c_base + b_ldm_cadd) ^ b_ldm_sw) * 8u]);

                if (use_fp16_mma) {
                    mma_m16n8k16_f16_f32(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3],
                                         a00, a01, a02, a03, b0, b1,
                                         acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3]);
                    mma_m16n8k16_f16_f32(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3],
                                         a00, a01, a02, a03, b2, b3,
                                         acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3]);
                    mma_m16n8k16_f16_f32(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3],
                                         a10, a11, a12, a13, b0, b1,
                                         acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3]);
                    mma_m16n8k16_f16_f32(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3],
                                         a10, a11, a12, a13, b2, b3,
                                         acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3]);
                } else {
                    mma_m16n8k16_bf16_f32(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3],
                                          a00, a01, a02, a03, b0, b1,
                                          acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3]);
                    mma_m16n8k16_bf16_f32(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3],
                                          a00, a01, a02, a03, b2, b3,
                                          acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3]);
                    mma_m16n8k16_bf16_f32(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3],
                                          a10, a11, a12, a13, b0, b1,
                                          acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3]);
                    mma_m16n8k16_bf16_f32(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3],
                                          a10, a11, a12, a13, b2, b3,
                                          acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3]);
                }
            }

            if (has_next) {
                load_b_dequant(nxt, kt + 1u);
                if (any_async) cp_async_wait_group<0>();
                finish_a_stage(nxt, kt + 1u);
                __syncthreads();
            }
        }
    }

    // Epilogue: FP32 alpha/beta scaling and store
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t gm0 = tile_m + warp_m + im * 16u + gid;
        const uint32_t gm1 = gm0 + 8u;
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const uint32_t gn0 = tile_n + warp_n + in * 8u + tgrp * 2u;
            const uint32_t gn1 = gn0 + 1u;
            if (gm0 < desc.m && gn0 < desc.n) {
                const uint32_t idx = static_cast<uint32_t>(static_cast<size_t>(gm0) * desc.n + gn0);
                const float prev = desc.accumulate ? (read_act_f32(c_ptr, idx, desc.c_dtype) * desc.beta) : 0.0f;
                write_act_f32(c_ptr, idx, desc.c_dtype, prev + desc.alpha * acc[im][in][0]);
            }
            if (gm0 < desc.m && gn1 < desc.n) {
                const uint32_t idx = static_cast<uint32_t>(static_cast<size_t>(gm0) * desc.n + gn1);
                const float prev = desc.accumulate ? (read_act_f32(c_ptr, idx, desc.c_dtype) * desc.beta) : 0.0f;
                write_act_f32(c_ptr, idx, desc.c_dtype, prev + desc.alpha * acc[im][in][1]);
            }
            if (gm1 < desc.m && gn0 < desc.n) {
                const uint32_t idx = static_cast<uint32_t>(static_cast<size_t>(gm1) * desc.n + gn0);
                const float prev = desc.accumulate ? (read_act_f32(c_ptr, idx, desc.c_dtype) * desc.beta) : 0.0f;
                write_act_f32(c_ptr, idx, desc.c_dtype, prev + desc.alpha * acc[im][in][2]);
            }
            if (gm1 < desc.m && gn1 < desc.n) {
                const uint32_t idx = static_cast<uint32_t>(static_cast<size_t>(gm1) * desc.n + gn1);
                const float prev = desc.accumulate ? (read_act_f32(c_ptr, idx, desc.c_dtype) * desc.beta) : 0.0f;
                write_act_f32(c_ptr, idx, desc.c_dtype, prev + desc.alpha * acc[im][in][3]);
            }
        }
    }
}
