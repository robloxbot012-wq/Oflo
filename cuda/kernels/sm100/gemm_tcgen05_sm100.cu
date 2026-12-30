// Oflo v8 Datacenter Blackwell sm_100a / sm_103a (B100/B200/GB200/B300) GEMM & GEMV
//
// Dedicated datacenter Blackwell track:
// - Enables OFLO_ENABLE_SM100_TCGEN05 for 5th-gen tcgen05.mma + TMEM + TMA async loads.
// - Never loaded or executed on consumer/workstation sm_120 / sm_121 GPUs.

#define OFLO_ENABLE_SM100_TCGEN05 1

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ float sm100_group8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

#if !OFLO_HAS_SM100A_TCGEN05
__device__ __forceinline__ uint32_t pack_bf16x2_sm100(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
#endif

#if OFLO_HAS_SM100A_TCGEN05
// Encode 64-bit SMEM descriptor for tcgen05.mma (swizzle=none, canonical leading/stride dims)
__device__ __forceinline__ uint64_t make_tcgen05_smem_desc(const void* smem_ptr, uint32_t stride_bytes) {
    uint32_t addr16 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr)) >> 4;
    uint32_t sbo16  = stride_bytes >> 4;
    uint64_t desc = 0ULL;
    desc |= static_cast<uint64_t>(addr16 & 0x3FFFu);
    desc |= static_cast<uint64_t>(sbo16 & 0x3FFFu) << 32;
    desc |= (1ULL << 46); // valid descriptor bit (PTX ISA 8.7 tcgen05 smem desc format)
    return desc;
}

// Encode tcgen05.mma instruction descriptor for F16/BF16 -> F32 (M=64, N=32)
__device__ __forceinline__ uint32_t make_tcgen05_idesc_bf16_m64n32() {
    uint32_t idesc = 0u;
    idesc |= (1u << 4);  // D dtype = F32
    idesc |= (1u << 7);  // A dtype = BF16
    idesc |= (1u << 10); // B dtype = BF16
    idesc |= (4u << 17); // N / 8 = 32 / 8 = 4
    idesc |= (4u << 24); // M / 16 = 64 / 16 = 4
    return idesc;
}
#endif

} // namespace

// ---------------------------------------------------------------------------
// 1. Datacenter Blackwell HBM3e Coalesced Decode GEMV (OfloTile128 + Raw GGUF)
//    Grid: (ceil(rows / (4 * warps_per_cta))), Block: (32 * warps_per_cta)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemv_sm100(OfloGemvDesc desc) {
    const uint32_t warp_id       = threadIdx.x >> 5;
    const uint32_t lane          = threadIdx.x & 31u;
    const uint32_t row_in_warp   = lane >> 3;
    const uint32_t sub_lane      = lane & 7u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t row           = (blockIdx.x * warps_per_cta + warp_id) * 4u + row_in_warp;
    if (row >= desc.rows) return;

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* x_ptr = reinterpret_cast<const void*>(desc.x_ptr);
    void*       y_ptr = reinterpret_cast<void*>(desc.y_ptr);

    const uint32_t n_sub32 = desc.cols >> 5;
    float acc = 0.0f;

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

    float sum = sm100_group8_sum(acc) * desc.scale;
    if (sub_lane == 0u) {
        float prev = desc.accumulate ? read_act_f32(y_ptr, row, desc.y_dtype) : 0.0f;
        write_act_f32(y_ptr, row, desc.y_dtype, prev + sum);
    }
}

// ---------------------------------------------------------------------------
// 2. Datacenter Blackwell tcgen05.mma + TMEM Persistent Prefill GEMM
//    Uses TMEM allocation + tcgen05.mma on sm_100a / sm_103a (OFLO_HAS_SM100A_TCGEN05)
//    with fused in-CTA dequantization (zero global FP16 temp buffer!).
//    Grid: (ceil(N / 32), ceil(M / 64)), Block: (128)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemm_tcgen05_sm100(OfloGemmDesc desc) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 32u;

    __shared__ alignas(128) uint16_t sA[BM][BK];
    __shared__ alignas(128) uint16_t sB[BN][BK];

    const uint32_t tile_n = blockIdx.x * BN;
    const uint32_t tile_m = blockIdx.y * BM;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* a_ptr = reinterpret_cast<const void*>(desc.a_ptr);
    void*       c_ptr = reinterpret_cast<void*>(desc.c_ptr);

    const uint32_t num_k_tiles = (desc.k + BK - 1u) / BK;

#if OFLO_HAS_SM100A_TCGEN05
    __shared__ uint32_t s_tmem_base;
    __shared__ alignas(8) uint64_t s_mbar;

    // Allocate 32 columns of datacenter TMEM for FP32 accumulators (warp 0 issues alloc)
    if (warp == 0u) {
        tcgen05_alloc_cta1(&s_tmem_base, 32u);
        tcgen05_relinquish_alloc_permit_cta1();
    }
    if (tid == 0u) {
        uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_mbar));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar_addr));
    }
    __syncthreads();

    const uint32_t tmem_base = s_tmem_base;
    const uint32_t idesc     = make_tcgen05_idesc_bf16_m64n32();
    uint32_t phase = 0u;

    for (uint32_t kt = 0; kt < num_k_tiles; ++kt) {
        const uint32_t k_base = kt * BK;

        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            uint32_t lm = idx / BK;
            uint32_t lk = idx % BK;
            uint32_t gm = tile_m + lm;
            uint32_t gk = k_base + lk;
            uint16_t bv = 0u;
            if (gm < desc.m && gk < desc.k) {
                bv = f32_to_bf16_bits(read_act_f32(a_ptr, gm * desc.k + gk, desc.a_dtype));
            }
            sA[lm][lk] = bv;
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
        tcgen05_fence_after_thread_sync();

        // Single elected leader thread in CTA issues async tcgen05.mma across K=32 (2x K=16)
        if (tid == 0u) {
            uint64_t desc_a0 = make_tcgen05_smem_desc(&sA[0][0],  BK * sizeof(uint16_t));
            uint64_t desc_b0 = make_tcgen05_smem_desc(&sB[0][0],  BK * sizeof(uint16_t));
            uint64_t desc_a1 = make_tcgen05_smem_desc(&sA[0][16], BK * sizeof(uint16_t));
            uint64_t desc_b1 = make_tcgen05_smem_desc(&sB[0][16], BK * sizeof(uint16_t));

            tcgen05_mma_cta1_f16(tmem_base, desc_a0, desc_b0, idesc, (kt > 0u) ? 1u : 0u);
            tcgen05_mma_cta1_f16(tmem_base, desc_a1, desc_b1, idesc, 1u);
            tcgen05_commit_mbar(&s_mbar);
        }

        // Wait on mbarrier completion
        {
            uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_mbar));
            asm volatile(
                "{\n"
                "  .reg .pred complete;\n"
                "WAIT_LOOP_%=:\n"
                "  mbarrier.try_wait.parity.shared::cta.b64 complete, [%0], %1;\n"
                "  @!complete bra WAIT_LOOP_%=;\n"
                "}\n"
                :: "r"(mbar_addr), "r"(phase)
            );
            phase ^= 1u;
        }
        __syncthreads();
    }

    // Load FP32 accumulators out of TMEM via tcgen05.ld (4 warps x 32 lanes cover 64x32 tile)
    const uint32_t row_off = (warp & 1u) * 32u + lane;
    const uint32_t col_grp = (warp >> 1) * 16u;
    for (uint32_t c4 = 0; c4 < 16u; c4 += 4u) {
        uint32_t r0, r1, r2, r3;
        uint32_t taddr = tmem_base + ((warp & 1u) ? (32u << 16) : 0u) + col_grp + c4;
        tcgen05_ld_32x32b_x4(taddr, r0, r1, r2, r3);
        tcgen05_wait_ld();

        uint32_t gm = tile_m + row_off;
        if (gm < desc.m) {
            float vals[4] = {
                __uint_as_float(r0), __uint_as_float(r1),
                __uint_as_float(r2), __uint_as_float(r3)
            };
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                uint32_t gn = tile_n + col_grp + c4 + j;
                if (gn < desc.n) {
                    uint32_t idx = gm * desc.n + gn;
                    float prev = desc.accumulate ? (read_act_f32(c_ptr, idx, desc.c_dtype) * desc.beta) : 0.0f;
                    write_act_f32(c_ptr, idx, desc.c_dtype, prev + desc.alpha * vals[j]);
                }
            }
        }
    }

    __syncthreads();
    if (warp == 0u) {
        tcgen05_dealloc_cta1(tmem_base, 32u);
    }
#else
    // Standard BF16 mma.sync fallback when compiled for virtual/non-sm100a architectures
    const uint32_t warp_m = (warp >> 1) * 32u;
    const uint32_t warp_n = (warp & 1u) * 16u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tgrp   = lane & 3u;
    float acc[2][2][4] = {};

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
                for (uint32_t lk = 0; lk < 32u; ++lk) sB[tid][lk] = f32_to_bf16_bits(w32[lk]);
            } else {
                for (uint32_t lk = 0; lk < 32u; ++lk) sB[tid][lk] = 0u;
            }
        }
        __syncthreads();
        for (uint32_t kk = 0; kk < BK; kk += 16u) {
            for (int im = 0; im < 2; ++im) {
                uint32_t r0 = warp_m + im * 16u + gid;
                uint32_t r1 = r0 + 8u;
                uint32_t c0 = kk + tgrp * 2u;
                uint32_t c1 = c0 + 8u;
                uint32_t a0 = pack_bf16x2_sm100(sA[r0][c0], sA[r0][c0 + 1]);
                uint32_t a1 = pack_bf16x2_sm100(sA[r1][c0], sA[r1][c0 + 1]);
                uint32_t a2 = pack_bf16x2_sm100(sA[r0][c1], sA[r0][c1 + 1]);
                uint32_t a3 = pack_bf16x2_sm100(sA[r1][c1], sA[r1][c1 + 1]);
                for (int in = 0; in < 2; ++in) {
                    uint32_t nr = warp_n + in * 8u + gid;
                    uint32_t b0 = pack_bf16x2_sm100(sB[nr][c0], sB[nr][c0 + 1]);
                    uint32_t b1 = pack_bf16x2_sm100(sB[nr][c1], sB[nr][c1 + 1]);
                    mma_m16n8k16_bf16_f32(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a0, a1, a2, a3, b0, b1,
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                }
            }
        }
        __syncthreads();
    }
    for (int im = 0; im < 2; ++im) {
        uint32_t gm0 = tile_m + warp_m + im * 16u + gid;
        uint32_t gm1 = gm0 + 8u;
        for (int in = 0; in < 2; ++in) {
            uint32_t gn0 = tile_n + warp_n + in * 8u + tgrp * 2u;
            uint32_t gn1 = gn0 + 1u;
            if (gm0 < desc.m && gn0 < desc.n) write_act_f32(c_ptr, gm0 * desc.n + gn0, desc.c_dtype, desc.alpha * acc[im][in][0]);
            if (gm0 < desc.m && gn1 < desc.n) write_act_f32(c_ptr, gm0 * desc.n + gn1, desc.c_dtype, desc.alpha * acc[im][in][1]);
            if (gm1 < desc.m && gn0 < desc.n) write_act_f32(c_ptr, gm1 * desc.n + gn0, desc.c_dtype, desc.alpha * acc[im][in][2]);
            if (gm1 < desc.m && gn1 < desc.n) write_act_f32(c_ptr, gm1 * desc.n + gn1, desc.c_dtype, desc.alpha * acc[im][in][3]);
        }
    }
#endif
}
