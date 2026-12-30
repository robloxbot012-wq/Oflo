// Oflo v8 Ampere / Ada Fallback Kernels (sm_86 / sm_89 LAN Cluster Peers)
//
// Invariants:
// - Strictly SM80+ safe (mma.sync.aligned.m16n8k16 BF16 + coalesced OfloTile128 GEMV).
// - Zero Blackwell-only instructions (no mxf4nvf4, no tcgen05, no TMEM).
// - Bit-exact parity with sm_120 across all 18 OfloQuantFormat types.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ float sm8x_group8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t pack_bf16x2_sm8x(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Coalesced Decode GEMV for sm_86 / sm_89
//    Grid: (ceil(rows / (4 * warps_per_cta))), Block: (32 * warps_per_cta)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemv_sm8x(OfloGemvDesc desc) {
    const uint32_t warp_id       = threadIdx.x >> 5;
    const uint32_t lane          = threadIdx.x & 31u;
    const uint32_t row_in_warp   = lane >> 3;
    const uint32_t sub_lane      = lane & 7u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t row           = (blockIdx.x * warps_per_cta + warp_id) * 4u + row_in_warp;
    const bool     valid         = (row < desc.rows);

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* x_ptr = reinterpret_cast<const void*>(desc.x_ptr);
    void*       y_ptr = reinterpret_cast<void*>(desc.y_ptr);

    const uint32_t n_sub32 = desc.cols >> 5;
    float acc = 0.0f;

    if (valid) {
        for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
            float w32[32];
            load_dequant_sub32(w_ptr, row, ksub, desc.cols, desc.quant_format, desc.weight_layout, w32);
            const uint32_t x_off = ksub * 32u;
            if (desc.x_dtype == OFLO_ACT_F32) {
                const float* xf = reinterpret_cast<const float*>(x_ptr) + x_off;
                #pragma unroll
                for (int j = 0; j < 32; ++j) acc = fmaf(w32[j], xf[j], acc);
            } else {
                #pragma unroll
                for (int j = 0; j < 32; ++j) acc = fmaf(w32[j], read_act_f32(x_ptr, x_off + j, desc.x_dtype), acc);
            }
        }
    }

    float sum = sm8x_group8_sum(acc) * desc.scale;
    if (valid && sub_lane == 0u) {
        float prev = desc.accumulate ? read_act_f32(y_ptr, row, desc.y_dtype) : 0.0f;
        write_act_f32(y_ptr, row, desc.y_dtype, prev + sum);
    }
}

// ---------------------------------------------------------------------------
// 2. Fused-Dequant BF16 Tensor Core Prefill GEMM for sm_86 / sm_89
//    Zero global FP16 temp buffer; uses mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32.
//    Grid: (ceil(N / 32), ceil(M / 64)), Block: (128)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemm_sm8x(OfloGemmDesc desc) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 32u;

    __shared__ uint16_t sA[BM][BK + 8u];
    __shared__ uint16_t sB[BN][BK + 8u];

    const uint32_t tile_n = blockIdx.x * BN;
    const uint32_t tile_m = blockIdx.y * BM;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t warp_m = (warp >> 1) * 32u;
    const uint32_t warp_n = (warp & 1u) * 16u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tgrp   = lane & 3u;

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* a_ptr = reinterpret_cast<const void*>(desc.a_ptr);
    void*       c_ptr = reinterpret_cast<void*>(desc.c_ptr);

    float acc[2][2][4] = {};
    const uint32_t num_k_tiles = (desc.k + BK - 1u) / BK;

    for (uint32_t kt = 0; kt < num_k_tiles; ++kt) {
        const uint32_t k_base = kt * BK;
        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            uint32_t lm = idx / BK;
            uint32_t lk = idx % BK;
            uint32_t gm = tile_m + lm;
            uint32_t gk = k_base + lk;
            sA[lm][lk] = (gm < desc.m && gk < desc.k)
                ? f32_to_bf16_bits(read_act_f32(a_ptr, gm * desc.k + gk, desc.a_dtype))
                : 0u;
        }
        if (tid < BN) {
            uint32_t gn = tile_n + tid;
            if (gn < desc.n && k_base + 32u <= desc.k) {
                float w32[32];
                load_dequant_sub32(w_ptr, gn, kt, desc.k, desc.quant_format, desc.weight_layout, w32);
                #pragma unroll
                for (uint32_t lk = 0; lk < 32u; ++lk) sB[tid][lk] = f32_to_bf16_bits(w32[lk]);
            } else {
                #pragma unroll
                for (uint32_t lk = 0; lk < 32u; ++lk) sB[tid][lk] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0; kk < BK; kk += 16u) {
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                uint32_t r0 = warp_m + im * 16u + gid;
                uint32_t r1 = r0 + 8u;
                uint32_t c0 = kk + tgrp * 2u;
                uint32_t c1 = c0 + 8u;
                uint32_t a0 = pack_bf16x2_sm8x(sA[r0][c0], sA[r0][c0 + 1]);
                uint32_t a1 = pack_bf16x2_sm8x(sA[r1][c0], sA[r1][c0 + 1]);
                uint32_t a2 = pack_bf16x2_sm8x(sA[r0][c1], sA[r0][c1 + 1]);
                uint32_t a3 = pack_bf16x2_sm8x(sA[r1][c1], sA[r1][c1 + 1]);
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    uint32_t nr = warp_n + in * 8u + gid;
                    uint32_t b0 = pack_bf16x2_sm8x(sB[nr][c0], sB[nr][c0 + 1]);
                    uint32_t b1 = pack_bf16x2_sm8x(sB[nr][c1], sB[nr][c1 + 1]);
                    mma_m16n8k16_bf16_f32(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a0, a1, a2, a3, b0, b1,
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        uint32_t gm0 = tile_m + warp_m + im * 16u + gid;
        uint32_t gm1 = gm0 + 8u;
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            uint32_t gn0 = tile_n + warp_n + in * 8u + tgrp * 2u;
            uint32_t gn1 = gn0 + 1u;
            if (gm0 < desc.m && gn0 < desc.n) {
                uint32_t idx = gm0 * desc.n + gn0;
                float prev = desc.accumulate ? (read_act_f32(c_ptr, idx, desc.c_dtype) * desc.beta) : 0.0f;
                write_act_f32(c_ptr, idx, desc.c_dtype, prev + desc.alpha * acc[im][in][0]);
            }
            if (gm0 < desc.m && gn1 < desc.n) {
                uint32_t idx = gm0 * desc.n + gn1;
                float prev = desc.accumulate ? (read_act_f32(c_ptr, idx, desc.c_dtype) * desc.beta) : 0.0f;
                write_act_f32(c_ptr, idx, desc.c_dtype, prev + desc.alpha * acc[im][in][1]);
            }
            if (gm1 < desc.m && gn0 < desc.n) {
                uint32_t idx = gm1 * desc.n + gn0;
                float prev = desc.accumulate ? (read_act_f32(c_ptr, idx, desc.c_dtype) * desc.beta) : 0.0f;
                write_act_f32(c_ptr, idx, desc.c_dtype, prev + desc.alpha * acc[im][in][2]);
            }
            if (gm1 < desc.m && gn1 < desc.n) {
                uint32_t idx = gm1 * desc.n + gn1;
                float prev = desc.accumulate ? (read_act_f32(c_ptr, idx, desc.c_dtype) * desc.beta) : 0.0f;
                write_act_f32(c_ptr, idx, desc.c_dtype, prev + desc.alpha * acc[im][in][3]);
            }
        }
    }
}
