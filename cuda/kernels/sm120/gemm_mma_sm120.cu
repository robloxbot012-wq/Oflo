// Oflo v8 Blackwell sm_120 / sm_121 Fused-Dequant Tensor Core Prefill GEMM
//
// Invariants:
// - ZERO global FP16/BF16 temporary weight buffer materialization! Quantized weights
//   (OfloTile128 or Raw GGUF) dequantize straight into shared memory tiles per K-step
//   and feed sm_120 Tensor Core `mma.sync.aligned` directly.
// - Native `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X`
//   is used STRICTLY for native MXFP4 under OFLO_HAS_SM120A_MXFP4 (virtual compute_120
//   PTX compiles cleanly via the BF16/FP32 MMA fallback).
// - ZERO tcgen05 or TMEM instructions anywhere in this TU!

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ uint32_t pack_bf16x2(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t pack_u8x4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    return static_cast<uint32_t>(b0) |
           (static_cast<uint32_t>(b1) << 8) |
           (static_cast<uint32_t>(b2) << 16) |
           (static_cast<uint32_t>(b3) << 24);
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Fused-Dequant BF16 Tensor Core Prefill GEMM (`mma.sync.aligned.m16n8k16`)
//    Computes C[M, N] = alpha * A[M, K] * W[N, K]^T + beta * C[M, N]
//    Works for ALL 18 quant formats (Raw GGUF & OfloTile128) with ZERO global temp buffer!
//
//    Tile: BM = 64, BN = 32, BK = 32
//    CTA:  128 threads (4 warps arranged 2x2: each warp computes 32x16 -> 2x2 m16n8 tiles)
//    Grid: (ceil(N / 32), ceil(M / 64))
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemm_bf16_mma_sm120(OfloGemmDesc desc) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 32u;

    // Padded strides (+8 halfs) eliminate shared memory bank conflicts on 16-bit loads
    __shared__ uint16_t sA[BM][BK + 8u]; // [64][40] = 5,120 B (BF16)
    __shared__ uint16_t sB[BN][BK + 8u]; // [32][40] = 2,560 B (BF16, W stored row-major [N, K])

    const uint32_t tile_n = blockIdx.x * BN;
    const uint32_t tile_m = blockIdx.y * BM;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;   // 0..3
    const uint32_t lane   = tid & 31u;
    const uint32_t warp_m = (warp >> 1) * 32u; // 0 or 32
    const uint32_t warp_n = (warp & 1u) * 16u; // 0 or 16
    const uint32_t gid    = lane >> 2;  // 0..7
    const uint32_t tgrp   = lane & 3u;  // 0..3

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* a_ptr = reinterpret_cast<const void*>(desc.a_ptr);
    void*       c_ptr = reinterpret_cast<void*>(desc.c_ptr);

    // 2x2 grid of m16n8 FP32 accumulators per warp (4 regs each = 16 regs)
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

    for (uint32_t kt = 0; kt < num_k_tiles; ++kt) {
        const uint32_t k_base = kt * BK;

        // 1. Collaboratively load A[BM, BK] -> sA (BF16), 128 threads x 16 elems = 2048 elems
        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            uint32_t lm = idx / BK;
            uint32_t lk = idx % BK;
            uint32_t gm = tile_m + lm;
            uint32_t gk = k_base + lk;
            uint16_t bv = 0u;
            if (gm < desc.m && gk < desc.k) {
                float av = read_act_f32(a_ptr, gm * desc.k + gk, desc.a_dtype);
                bv = f32_to_bf16_bits(av);
            }
            sA[lm][lk] = bv;
        }

        // 2. Collaboratively fused-dequant W[BN=32, BK=32] straight into sB (BF16)
        //    Threads 0..31 each dequantize ONE complete 32-element sub-block for row (tile_n + tid)!
        //    ZERO global FP16/BF16 weight materialization!
        if (tid < BN) {
            uint32_t gn = tile_n + tid;
            if (gn < desc.n && k_base + 32u <= desc.k) {
                float w32[32];
                load_dequant_sub32(w_ptr, gn, kt, desc.k, desc.quant_format, desc.weight_layout, w32);
                #pragma unroll
                for (uint32_t lk = 0; lk < 32u; ++lk) {
                    sB[tid][lk] = f32_to_bf16_bits(w32[lk]);
                }
            } else {
                #pragma unroll
                for (uint32_t lk = 0; lk < 32u; ++lk) {
                    uint32_t gk = k_base + lk;
                    uint16_t bv = 0u;
                    if (gn < desc.n && gk < desc.k) {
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
                    sB[tid][lk] = bv;
                }
            }
        }
        __syncthreads();

        // 3. Two K=16 Tensor Core MMA steps across BK=32
        #pragma unroll
        for (uint32_t kk = 0; kk < BK; kk += 16u) {
            uint32_t a_frag[2][4];
            uint32_t b_frag[2][2];

            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                uint32_t r0 = warp_m + im * 16u + gid;
                uint32_t r1 = r0 + 8u;
                uint32_t c0 = kk + tgrp * 2u;
                uint32_t c1 = c0 + 8u;
                a_frag[im][0] = pack_bf16x2(sA[r0][c0], sA[r0][c0 + 1u]);
                a_frag[im][1] = pack_bf16x2(sA[r1][c0], sA[r1][c0 + 1u]);
                a_frag[im][2] = pack_bf16x2(sA[r0][c1], sA[r0][c1 + 1u]);
                a_frag[im][3] = pack_bf16x2(sA[r1][c1], sA[r1][c1 + 1u]);
            }

            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                uint32_t nr = warp_n + in * 8u + gid;
                uint32_t c0 = kk + tgrp * 2u;
                uint32_t c1 = c0 + 8u;
                b_frag[in][0] = pack_bf16x2(sB[nr][c0], sB[nr][c0 + 1u]);
                b_frag[in][1] = pack_bf16x2(sB[nr][c1], sB[nr][c1 + 1u]);
            }

            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    mma_m16n8k16_bf16_f32(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b_frag[in][0], b_frag[in][1],
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                }
            }
        }
        __syncthreads();
    }

    // 4. Write FP32 accumulated outputs with alpha/beta scaling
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

// ---------------------------------------------------------------------------
// 2. Native FP8 E4M3 Tensor Core Prefill GEMM (`mma.sync.aligned.m16n8k32`)
//    Tile: BM = 64, BN = 32, BK = 32 (128 threads / 4 warps)
//    Grid: (ceil(N / 32), ceil(M / 64))
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemm_fp8_mma_sm120(OfloGemmDesc desc) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 32u;

    __shared__ uint8_t sA[BM][BK + 16u];
    __shared__ uint8_t sB[BN][BK + 16u];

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
    for (uint32_t kt = 0; kt < num_k_tiles; ++kt) {
        const uint32_t k_base = kt * BK;

        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            uint32_t lm = idx / BK;
            uint32_t lk = idx % BK;
            uint32_t gm = tile_m + lm;
            uint32_t gk = k_base + lk;
            uint8_t qv = 0u;
            if (gm < desc.m && gk < desc.k) {
                if (desc.a_dtype == OFLO_ACT_FP8_E4M3) {
                    qv = reinterpret_cast<const uint8_t*>(a_ptr)[gm * desc.k + gk];
                } else {
                    qv = f32_to_fp8_e4m3(read_act_f32(a_ptr, gm * desc.k + gk, desc.a_dtype));
                }
            }
            sA[lm][lk] = qv;
        }

        for (uint32_t idx = tid; idx < BN * BK; idx += 128u) {
            uint32_t ln = idx / BK;
            uint32_t lk = idx % BK;
            uint32_t gn = tile_n + ln;
            uint32_t gk = k_base + lk;
            uint8_t qv = 0u;
            if (gn < desc.n && gk < desc.k) {
                if (desc.quant_format == OFLO_QUANT_FP8_E4M3) {
                    qv = reinterpret_cast<const uint8_t*>(w_ptr)[static_cast<size_t>(gn) * desc.k + gk];
                }
            }
            sB[ln][lk] = qv;
        }
        __syncthreads();

#if OFLO_HAS_FP8_MMA
        uint32_t a_frag[2][4];
        uint32_t b_frag[2][2];
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            uint32_t r0 = warp_m + im * 16u + gid;
            uint32_t r1 = r0 + 8u;
            uint32_t c0 = tgrp * 4u;
            uint32_t c1 = c0 + 16u;
            a_frag[im][0] = pack_u8x4(sA[r0][c0], sA[r0][c0 + 1], sA[r0][c0 + 2], sA[r0][c0 + 3]);
            a_frag[im][1] = pack_u8x4(sA[r1][c0], sA[r1][c0 + 1], sA[r1][c0 + 2], sA[r1][c0 + 3]);
            a_frag[im][2] = pack_u8x4(sA[r0][c1], sA[r0][c1 + 1], sA[r0][c1 + 2], sA[r0][c1 + 3]);
            a_frag[im][3] = pack_u8x4(sA[r1][c1], sA[r1][c1 + 1], sA[r1][c1 + 2], sA[r1][c1 + 3]);
        }
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            uint32_t nr = warp_n + in * 8u + gid;
            uint32_t c0 = tgrp * 4u;
            uint32_t c1 = c0 + 16u;
            b_frag[in][0] = pack_u8x4(sB[nr][c0], sB[nr][c0 + 1], sB[nr][c0 + 2], sB[nr][c0 + 3]);
            b_frag[in][1] = pack_u8x4(sB[nr][c1], sB[nr][c1 + 1], sB[nr][c1 + 2], sB[nr][c1 + 3]);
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
#else
        // Scalar fallback for < sm_89
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            uint32_t r0 = warp_m + im * 16u + gid;
            uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                uint32_t n0 = warp_n + in * 8u + tgrp * 2u;
                uint32_t n1 = n0 + 1u;
                for (uint32_t k = 0; k < BK; ++k) {
                    float a0 = fp8_e4m3_to_f32(sA[r0][k]);
                    float a1 = fp8_e4m3_to_f32(sA[r1][k]);
                    float b0 = fp8_e4m3_to_f32(sB[n0][k]);
                    float b1 = fp8_e4m3_to_f32(sB[n1][k]);
                    acc[im][in][0] = fmaf(a0, b0, acc[im][in][0]);
                    acc[im][in][1] = fmaf(a0, b1, acc[im][in][1]);
                    acc[im][in][2] = fmaf(a1, b0, acc[im][in][2]);
                    acc[im][in][3] = fmaf(a1, b1, acc[im][in][3]);
                }
            }
        }
#endif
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

// ---------------------------------------------------------------------------
// 3. Native Blackwell sm_120a Block-Scaled MXFP4 MMA Kernel
//    Uses `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X`
//    STRICTLY for native MXFP4 (UE8M0 + E2M1) inputs (`A` and `W` both MXFP4 blocks,
//    each 32 elements = 1 UE8M0 scale + 16 packed E2M1 bytes).
//    On virtual compute_120 PTX (where OFLO_HAS_SM120A_MXFP4 == 0), falls back to exact
//    FP32 E2M1*UE8M0 reference math cleanly so compute_120 PTX forward-compat builds!
//
//    Grid: (ceil(N / 8), ceil(M / 16)), Block: (32) — 1 warp per 16x8 tile!
//    Inputs:
//      a_blocks: [M, K/32] RawMxfp4 blocks
//      w_blocks: [N, K/32] RawMxfp4 blocks
//      c_out:    [M, N] FP32
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemm_mxfp4_native_mma_sm120(
    const RawMxfp4* __restrict__ a_blocks,
    const RawMxfp4* __restrict__ w_blocks,
    float* __restrict__ c_out,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    const uint32_t tile_n = blockIdx.x * 8u;
    const uint32_t tile_m = blockIdx.y * 16u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t gid    = lane >> 2;  // 0..7
    const uint32_t tgrp   = lane & 3u;  // 0..3
    const uint32_t n_blk32 = K >> 5;    // K / 32

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#if OFLO_HAS_SM120A_MXFP4
    // Pack 8 consecutive E2M1 nibbles (from RawMxfp4 linear order [0..15]=low, [16..31]=high)
    // into one u32 where nibble i sits at bits [4*i .. 4*i+3].
    auto pack_e2m1_8 = [] __device__ (const RawMxfp4& blk, uint32_t elem_off) -> uint32_t {
        uint32_t packed = 0u;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t idx = elem_off + i;
            uint8_t byte = blk.qs[idx & 15u];
            uint32_t nib = (idx < 16u) ? (byte & 0x0Fu) : (byte >> 4);
            packed |= (nib << (4u * i));
        }
        return packed;
    };

    // Process K in steps of 64 (two 32-element MXFP4 blocks per m16n8k64 instruction)
    for (uint32_t k_step = 0; k_step + 1u < n_blk32; k_step += 2u) {
        const uint32_t r0 = tile_m + gid;
        const uint32_t r1 = r0 + 8u;
        const uint32_t nr = tile_n + gid;

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        uint32_t b0 = 0u, b1 = 0u;
        uint8_t sa_r0_k0 = 127u, sa_r0_k1 = 127u;
        uint8_t sa_r1_k0 = 127u, sa_r1_k1 = 127u;
        uint8_t sb_n0_k0 = 127u, sb_n0_k1 = 127u;

        // A fragment layout for m16n8k64 (each u32 holds 8 consecutive E2M1 elems):
        //   a0: row r0, k in [tgrp*8 .. tgrp*8 + 7]      (block k_step + 0)
        //   a1: row r1, k in [tgrp*8 .. tgrp*8 + 7]      (block k_step + 0)
        //   a2: row r0, k in [32 + tgrp*8 .. 32 + tgrp*8 + 7] (block k_step + 1)
        //   a3: row r1, k in [32 + tgrp*8 .. 32 + tgrp*8 + 7] (block k_step + 1)
        if (r0 < M) {
            const RawMxfp4& ab0 = a_blocks[static_cast<size_t>(r0) * n_blk32 + k_step];
            const RawMxfp4& ab1 = a_blocks[static_cast<size_t>(r0) * n_blk32 + k_step + 1u];
            a0 = pack_e2m1_8(ab0, tgrp * 8u);
            a2 = pack_e2m1_8(ab1, tgrp * 8u);
            sa_r0_k0 = ab0.e;
            sa_r0_k1 = ab1.e;
        }
        if (r1 < M) {
            const RawMxfp4& ab0 = a_blocks[static_cast<size_t>(r1) * n_blk32 + k_step];
            const RawMxfp4& ab1 = a_blocks[static_cast<size_t>(r1) * n_blk32 + k_step + 1u];
            a1 = pack_e2m1_8(ab0, tgrp * 8u);
            a3 = pack_e2m1_8(ab1, tgrp * 8u);
            sa_r1_k0 = ab0.e;
            sa_r1_k1 = ab1.e;
        }
        if (nr < N) {
            const RawMxfp4& wb0 = w_blocks[static_cast<size_t>(nr) * n_blk32 + k_step];
            const RawMxfp4& wb1 = w_blocks[static_cast<size_t>(nr) * n_blk32 + k_step + 1u];
            b0 = pack_e2m1_8(wb0, tgrp * 8u);
            b1 = pack_e2m1_8(wb1, tgrp * 8u);
            sb_n0_k0 = wb0.e;
            sb_n0_k1 = wb1.e;
        }

        // PTX ISA 8.7 scale_vec::2X register layout for m16n8k64 (thread_id=0, byte_id=0):
        //   For Matrix A (16 rows): lanes tgrp==0 supply rows 0..7 in bits[15:0];
        //                           lanes tgrp==1 supply rows 8..15 in bits[15:0].
        //   For Matrix B (8 cols):  lanes tgrp==0 supply cols 0..7 in bits[15:0].
        uint32_t scale_a = ((tgrp & 1u) == 0u)
            ? (static_cast<uint32_t>(sa_r0_k0) | (static_cast<uint32_t>(sa_r0_k1) << 8))
            : (static_cast<uint32_t>(sa_r1_k0) | (static_cast<uint32_t>(sa_r1_k1) << 8));
        uint32_t scale_b = static_cast<uint32_t>(sb_n0_k0) |
                           (static_cast<uint32_t>(sb_n0_k1) << 8);

        mma_m16n8k64_mxfp4_ue8m0_f32<0u, 0u, 0u, 0u>(
            d0, d1, d2, d3,
            a0, a1, a2, a3,
            b0, b1,
            d0, d1, d2, d3,
            scale_a, scale_b);
    }
#else
    // Virtual compute_120 PTX / non-sm120a exact FP32 fallback
    const uint32_t r0 = tile_m + gid;
    const uint32_t r1 = r0 + 8u;
    const uint32_t n0 = tile_n + tgrp * 2u;
    const uint32_t n1 = n0 + 1u;

    auto dot_mxfp4_row = [&] __device__ (uint32_t m_idx, uint32_t n_idx) -> float {
        if (m_idx >= M || n_idx >= N) return 0.0f;
        float acc = 0.0f;
        for (uint32_t b = 0; b < n_blk32; ++b) {
            float av[32], wv[32];
            const RawMxfp4& ab = a_blocks[static_cast<size_t>(m_idx) * n_blk32 + b];
            const RawMxfp4& wb = w_blocks[static_cast<size_t>(n_idx) * n_blk32 + b];
            dequant_mxfp4_sub32(ab.e, ab.qs, av);
            dequant_mxfp4_sub32(wb.e, wb.qs, wv);
            #pragma unroll
            for (int j = 0; j < 32; ++j) acc = fmaf(av[j], wv[j], acc);
        }
        return acc;
    };
    d0 = dot_mxfp4_row(r0, n0);
    d1 = dot_mxfp4_row(r0, n1);
    d2 = dot_mxfp4_row(r1, n0);
    d3 = dot_mxfp4_row(r1, n1);
#endif

    const uint32_t gm0 = tile_m + gid;
    const uint32_t gm1 = gm0 + 8u;
    const uint32_t gn0 = tile_n + tgrp * 2u;
    const uint32_t gn1 = gn0 + 1u;

    if (gm0 < M && gn0 < N) c_out[static_cast<size_t>(gm0) * N + gn0] = d0;
    if (gm0 < M && gn1 < N) c_out[static_cast<size_t>(gm0) * N + gn1] = d1;
    if (gm1 < M && gn0 < N) c_out[static_cast<size_t>(gm1) * N + gn0] = d2;
    if (gm1 < M && gn1 < N) c_out[static_cast<size_t>(gm1) * N + gn1] = d3;
}
