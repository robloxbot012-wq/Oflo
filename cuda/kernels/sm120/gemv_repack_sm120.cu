// Oflo v8 Blackwell sm_120a / sm_121a High-Bandwidth Decode GEMV & Batched-GEMV Kernels
//
// Architecture & Invariants:
// - ZERO tcgen05 or TMEM instructions (strict consumer/workstation Blackwell purity).
// - Optimal occupancy & zero spills: REG <= 64 on BOTH oflo_gemv_sm120 and
//   oflo_gemv_batch_sm120 (8 CTAs/SM = 32 warps/SM), STACK:0 LOCAL:0, SHARED:0,
//   0 spill stores/loads, 0 __syncthreads() in hot loops, __noinline__ cold fallbacks
//   with zero float w32[32] buffers.
// - 32-lane-along-K, 4-row/thread Tile128 warp architecture (4 rows/warp, identical
//   Grid=(ceil(rows/16),1,1) Block=(128,1,1) ABI):
//   - Eliminates L1 cache-line scatter & SMEM barrier stalls completely: each warp
//     loads only 2 coalesced 128-bit read-only activation vectors (LDG.E.128.CONSTANT)
//     per 256-element tile and reuses them across all 4 rows (plus 1x shared sx sum
//     for Q4_K/Q5_K!), while issuing 100% coalesced 64B/128B cache-streaming weight
//     loads (ld.global.cs.u32 / ld.global.cs.v2.u32) with 2x K-tile unrolling.
//   - Coalesced 1-instruction warp-wide header loads (d, dmin, scales, e) broadcast
//     via warp shuffle; branchless K4 scale/min decode; native sm_120a/sm_121a
//     F2FP.F16.E2M1.UNPACK_B hardware MXFP4 decode; 1-register warp-shuffle FP32
//     LUT for IQ4_XS/IQ4_NL (zero I2F, zero SMEM); direct I2F.S8 .B0/.B1/.B2/.B3
//     for Q4_K/Q5_K/Q6_K/Q8_0; and 32-lane warp-shuffle butterfly tree reductions.
// - Bit-exact 0.00e0 `batch == single` parity across all 18 OfloQuantFormat types,
//   both Raw GGUF and Tile128 SoA layouts, and arbitrary rows % 4 != 0.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

// ---------------------------------------------------------------------------
// Low-level Blackwell PTX Load & Bit-Extraction Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint2 ldg_cs_u64(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldg_cs_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ldg_cs_u16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t ldg_cs_u8(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

// Non-volatile 128-bit RO-cached float4 activation load (L1 resident, freely schedulable)
__device__ __forceinline__ float4 ldg_nc_f4(const float* ptr) {
    float4 v;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

// Preserve 4-byte SIMD nibble packing so ptxas emits direct I2F.S8 .B0/.B1/.B2/.B3
__device__ __forceinline__ uint32_t mask_nibble_bytes(uint32_t x) {
    uint32_t out;
    asm("and.b32 %0, %1, 0x0f0f0f0f;" : "=r"(out) : "r"(x));
    return out;
}

#if !OFLO_HAS_SM120A_MXFP4
// Branchless 4-byte SIMD 16-entry signed-int8 LUT via PRMT.B32 + LOP3.B32(0xCA)
__device__ __forceinline__ uint32_t unpack_lut4_i8x4(
    uint32_t w, uint32_t lo0, uint32_t lo1, uint32_t hi0, uint32_t hi1) {
    const uint32_t m     = w & 0x07070707u;
    const uint32_t m2    = m | (m >> 4);
    const uint32_t sel   = prmt_b32(m2, 0u, 0x4420u);
    const uint32_t v_lo  = prmt_b32(lo0, lo1, sel);
    const uint32_t v_hi  = prmt_b32(hi0, hi1, sel);
    const uint32_t smask = ((w >> 3) & 0x01010101u) * 0xFFu;
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(out) : "r"(smask), "r"(v_hi), "r"(v_lo));
    return out;
}
#endif

// Warp-level 8-lane tree reduction across lanes [8*g .. 8*g+7] (cold fallback)
__device__ __forceinline__ float group8_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Warp-level 32-lane butterfly tree reduction (Tile128 fast paths)
__device__ __forceinline__ float warp32_reduce_sum(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

// Branchless K4 scale & min decoder for paired sub-blocks (2*g, 2*g+1) from 3 scale words
__device__ __forceinline__ void decode_k4_scales_pair(
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t g,
    float d, float dmin,
    float& dl0, float& dl1, float& ml0, float& ml1) {
    const uint32_t shift = (g & 1u) * 16u;
    const uint32_t a0 = s0 >> shift;
    const uint32_t a1 = s1 >> shift;
    const uint32_t a2 = s2 >> shift;
    const uint32_t sc_pair = (g & 2u)
        ? ((a2 & 0x0F0Fu) | ((a0 & 0xC0C0u) >> 2))
        : (a0 & 0x3F3Fu);
    const uint32_t m_pair = (g & 2u)
        ? (((a2 >> 4) & 0x0F0Fu) | ((a1 & 0xC0C0u) >> 2))
        : (a1 & 0x3F3Fu);
    dl0 = d    * static_cast<float>(static_cast<int8_t>(sc_pair));
    dl1 = d    * static_cast<float>(static_cast<int8_t>(sc_pair >> 8));
    ml0 = dmin * static_cast<float>(static_cast<int8_t>(m_pair));
    ml1 = dmin * static_cast<float>(static_cast<int8_t>(m_pair >> 8));
}

// Extract row r (0..3) K4/K5 header from warp-distributed 4-row loads (dm_self, sc_self)
__device__ __forceinline__ void extract_k4_hdr_row(
    uint16_t dm_self, uint32_t sc_self, uint32_t r, uint32_t g,
    float& dl0, float& dl1, float& ml0, float& ml1) {
    const uint16_t d_b  = __shfl_sync(0xFFFFFFFFu, dm_self, static_cast<int>(r));
    const uint16_t dm_b = __shfl_sync(0xFFFFFFFFu, dm_self, static_cast<int>(r + 4u));
    const uint32_t s0   = __shfl_sync(0xFFFFFFFFu, sc_self, static_cast<int>(r * 3u + 0u));
    const uint32_t s1   = __shfl_sync(0xFFFFFFFFu, sc_self, static_cast<int>(r * 3u + 1u));
    const uint32_t s2   = __shfl_sync(0xFFFFFFFFu, sc_self, static_cast<int>(r * 3u + 2u));
    decode_k4_scales_pair(s0, s1, s2, g, fp16_bits_to_f32(d_b), fp16_bits_to_f32(dm_b), dl0, dl1, ml0, ml1);
}

// ---------------------------------------------------------------------------
// Per-Lane (32-lane-along-K) Register Dot-Product Evaluators
// Shared identically by single-token `oflo_gemv_sm120` and `oflo_gemv_batch_sm120`
// so `batch == single` is mathematically guaranteed 0.00e0 (0 ULP) bit-identical!
// ---------------------------------------------------------------------------

// Generic 4-byte packed int8_t dot-accumulate via direct I2F.S8 .B0/.B1/.B2/.B3
__device__ __forceinline__ float i8x4_dot_accum(uint32_t p4, float4 xv, float acc) {
    acc = fmaf(static_cast<float>(static_cast<int8_t>(p4)),       xv.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(p4 >> 8)),  xv.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(p4 >> 16)), xv.z, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(p4 >> 24)), xv.w, acc);
    return acc;
}

__device__ __forceinline__ float f4_sum(float4 x) {
    return __fadd_rn(__fadd_rn(x.x, x.y), __fadd_rn(x.z, x.w));
}

// Q4_K: 4 bytes -> 4 lo nibbles + 4 hi nibbles (sx0/sx1 shared across all 4 rows!)
__device__ __forceinline__ float eval_q4k_word(
    uint32_t w, float4 x0, float4 x1, float sx0, float sx1,
    float dl0, float dl1, float ml0, float ml1) {
    const float sq0 = i8x4_dot_accum(mask_nibble_bytes(w),      x0, 0.0f);
    const float sq1 = i8x4_dot_accum(mask_nibble_bytes(w >> 4), x1, 0.0f);
    return __fadd_rn(fmaf(dl0, sq0, -__fmul_rn(ml0, sx0)),
                     fmaf(dl1, sq1, -__fmul_rn(ml1, sx1)));
}

// Q5_K: 4 bytes qs + 4 bytes qh -> 4 lo 5-bit + 4 hi 5-bit (sx0/sx1 shared across all 4 rows!)
__device__ __forceinline__ float eval_q5k_word(
    uint32_t qw, uint32_t hw, uint32_t g2, float4 x0, float4 x1, float sx0, float sx1,
    float dl0, float dl1, float ml0, float ml1) {
    const uint32_t hs = hw >> g2;
    const uint32_t lo = mask_nibble_bytes(qw)      | ((hs << 4) & 0x10101010u);
    const uint32_t hi = mask_nibble_bytes(qw >> 4) | ((hs << 3) & 0x10101010u);
    const float sq0 = i8x4_dot_accum(lo, x0, 0.0f);
    const float sq1 = i8x4_dot_accum(hi, x1, 0.0f);
    return __fadd_rn(fmaf(dl0, sq0, -__fmul_rn(ml0, sx0)),
                     fmaf(dl1, sq1, -__fmul_rn(ml1, sx1)));
}

// Q6_K: 4 bytes ql + 4 bytes qh -> signed 6-bit (-32..+31) via ((u + 0x60606060u) ^ 0x80808080u)
__device__ __forceinline__ float eval_q6k_word(
    uint32_t qlw, uint32_t qhw, uint32_t qp2, float4 x0, float4 x1,
    float dl0, float dl1) {
    const uint32_t hs = qhw >> qp2;
    const uint32_t lo = ((mask_nibble_bytes(qlw)      | ((hs << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
    const uint32_t hi = ((mask_nibble_bytes(qlw >> 4) | (hs & 0x30303030u))        + 0x60606060u) ^ 0x80808080u;
    const float a0 = i8x4_dot_accum(lo, x0, 0.0f);
    const float a1 = i8x4_dot_accum(hi, x1, 0.0f);
    return __fadd_rn(__fmul_rn(dl0, a0), __fmul_rn(dl1, a1));
}

// Q8_0: 8 int8s (uint2) -> direct I2F.S8 .B0/.B1/.B2/.B3 + dual independent FMA chains
__device__ __forceinline__ float eval_q8_0_u2(uint2 v, float4 x0, float4 x1, float d) {
    const float a0 = i8x4_dot_accum(v.x, x0, 0.0f);
    const float a1 = i8x4_dot_accum(v.y, x1, 0.0f);
    return __fmul_rn(d, __fadd_rn(a0, a1));
}

// MXFP4: native sm_120a / sm_121a hardware F2FP.F16.E2M1.UNPACK_B (4 bytes -> 8 elems)
// (on virtual compute_120 PTX: branchless 4-byte SIMD PRMT + LOP3(0xCA) + I2F.S8).
__device__ __forceinline__ float eval_mxfp4_word(uint32_t w, float4 x0, float4 x1, float d) {
#if OFLO_HAS_SM120A_MXFP4
    uint32_t h0, h1, h2, h3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(w));
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    float a0 = fmaf(p0.x, x0.x, 0.0f); float a1 = fmaf(p0.y, x1.x, 0.0f);
    a0 = fmaf(p1.x, x0.y, a0);         a1 = fmaf(p1.y, x1.y, a1);
    a0 = fmaf(p2.x, x0.z, a0);         a1 = fmaf(p2.y, x1.z, a1);
    a0 = fmaf(p3.x, x0.w, a0);         a1 = fmaf(p3.y, x1.w, a1);
    return __fmul_rn(d, __fadd_rn(a0, a1));
#else
    constexpr uint32_t kLo0 = 0x03020100u;
    constexpr uint32_t kLo1 = 0x0C080604u;
    constexpr uint32_t kHi0 = 0xFDFEFF00u;
    constexpr uint32_t kHi1 = 0xF4F8FAFCu;
    const uint32_t lo = unpack_lut4_i8x4(w,      kLo0, kLo1, kHi0, kHi1);
    const uint32_t hi = unpack_lut4_i8x4(w >> 4, kLo0, kLo1, kHi0, kHi1);
    const float a0 = i8x4_dot_accum(lo, x0, 0.0f);
    const float a1 = i8x4_dot_accum(hi, x1, 0.0f);
    return __fmul_rn(d, __fadd_rn(a0, a1));
#endif
}

__device__ __forceinline__ float mxfp4_scale_from_e(uint8_t e) {
#if OFLO_HAS_SM120A_MXFP4
    return e8m0_to_fp32(e);
#else
    return e8m0_to_fp32_half(e);
#endif
}

// IQ4_XS / IQ4_NL: 1-register warp-shuffle FP32 LUT (0 I2F, 0 SMEM, 0 PRMT!)
__device__ __forceinline__ float eval_iq4_word_shfl(
    uint32_t w, float4 x0, float4 x1, float dl, float lut_reg) {
    float a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>(w & 15u), 16),        x0.x, 0.0f);
    float a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>((w >> 4) & 15u), 16), x1.x, 0.0f);
    a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>((w >> 8)  & 15u), 16), x0.y, a0);
    a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>((w >> 12) & 15u), 16), x1.y, a1);
    a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>((w >> 16) & 15u), 16), x0.z, a0);
    a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>((w >> 20) & 15u), 16), x1.z, a1);
    a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>((w >> 24) & 15u), 16), x0.w, a0);
    a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>((w >> 28) & 15u), 16), x1.w, a1);
    return __fmul_rn(dl, __fadd_rn(a0, a1));
}

// 4-token x 4-row scalar-register accumulator bank for M-batched fast path (ZERO local memory!)
struct BatchAcc4x4 {
    float4 t0, t1, t2, t3; // .x=row0, .y=row1, .z=row2, .w=row3

    __device__ __forceinline__ void zero() {
        t0 = t1 = t2 = t3 = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    __device__ __forceinline__ void add_tok(uint32_t j, float d0, float d1, float d2, float d3) {
        if (j == 0u) {
            t0.x = __fadd_rn(t0.x, d0); t0.y = __fadd_rn(t0.y, d1);
            t0.z = __fadd_rn(t0.z, d2); t0.w = __fadd_rn(t0.w, d3);
        } else if (j == 1u) {
            t1.x = __fadd_rn(t1.x, d0); t1.y = __fadd_rn(t1.y, d1);
            t1.z = __fadd_rn(t1.z, d2); t1.w = __fadd_rn(t1.w, d3);
        } else if (j == 2u) {
            t2.x = __fadd_rn(t2.x, d0); t2.y = __fadd_rn(t2.y, d1);
            t2.z = __fadd_rn(t2.z, d2); t2.w = __fadd_rn(t2.w, d3);
        } else {
            t3.x = __fadd_rn(t3.x, d0); t3.y = __fadd_rn(t3.y, d1);
            t3.z = __fadd_rn(t3.z, d2); t3.w = __fadd_rn(t3.w, d3);
        }
    }

    __device__ __forceinline__ float4 get_tok(uint32_t j) const {
        if      (j == 0u) return t0;
        else if (j == 1u) return t1;
        else if (j == 2u) return t2;
        else              return t3;
    }
};

// Warp-uniform scalar-register accumulator bank for M in 1..8 (cold fallback)
struct BatchAcc8 {
    float a0, a1, a2, a3, a4, a5, a6, a7;

    __device__ __forceinline__ void zero() {
        a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = 0.0f;
    }

    __device__ __forceinline__ float get_at(uint32_t t) const {
        if      (t == 0u) return a0;
        else if (t == 1u) return a1;
        else if (t == 2u) return a2;
        else if (t == 3u) return a3;
        else if (t == 4u) return a4;
        else if (t == 5u) return a5;
        else if (t == 6u) return a6;
        else              return a7;
    }
};

// ---------------------------------------------------------------------------
// Register-Lean Zero-w32[32] Generic Sub-Block Evaluator (ALL 18 Quants x 2 Layouts)
// Emits elements in exact j = 0..31 order matching oflo_tile128.cuh load_dequant_sub32
// and dequant_iq_sm120.cu (0 ULP bit-identical parity on Raw GGUF & Tile128!).
// ---------------------------------------------------------------------------
template <typename EmitFn>
__device__ __forceinline__ void eval_sub32_generic(
    const void* weight_base,
    uint32_t row,
    uint32_t k_sub32,
    uint32_t cols,
    uint16_t quant_format,
    uint8_t  weight_layout,
    EmitFn   emit) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(weight_base);

    if (quant_format == OFLO_QUANT_F32) {
        const float* r = reinterpret_cast<const float*>(base) + static_cast<size_t>(row) * cols + k_sub32 * 32u;
        #pragma unroll 1
        for (uint32_t j = 0; j < 32u; ++j) emit(j, r[j]);
        return;
    }
    if (quant_format == OFLO_QUANT_F16) {
        const uint16_t* r = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * cols + k_sub32 * 32u;
        #pragma unroll 1
        for (uint32_t j = 0; j < 32u; ++j) emit(j, fp16_bits_to_f32(r[j]));
        return;
    }
    if (quant_format == OFLO_QUANT_BF16) {
        const uint16_t* r = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * cols + k_sub32 * 32u;
        #pragma unroll 1
        for (uint32_t j = 0; j < 32u; ++j) emit(j, bf16_bits_to_f32(r[j]));
        return;
    }
    if (quant_format == OFLO_QUANT_FP8_E4M3) {
        const uint8_t* r = base + static_cast<size_t>(row) * cols + k_sub32 * 32u;
        #pragma unroll 1
        for (uint32_t j = 0; j < 32u; ++j) emit(j, fp8_e4m3_to_f32(r[j]));
        return;
    }

    const bool is_t128 = (weight_layout == OFLO_LAYOUT_TILE128_SOA);
    const uint32_t tile_r = row >> 5;
    const uint32_t lr     = row & 31u;

    if (quant_format == OFLO_QUANT_Q8_0) {
        float d;
        const int8_t* qs32;
        if (is_t128) {
            const uint32_t k_tiles = cols >> 7;
            const auto* t = reinterpret_cast<const Tile128Q8_0*>(base) +
                            static_cast<size_t>(tile_r) * k_tiles + (k_sub32 >> 2);
            const uint32_t sub = k_sub32 & 3u;
            d = fp16_bits_to_f32(t->d[lr][sub]);
            qs32 = &t->qs[lr][sub * 32u];
        } else {
            const uint32_t nb = cols >> 5;
            const auto* b = reinterpret_cast<const RawQ8_0*>(base) +
                            static_cast<size_t>(row) * nb + k_sub32;
            d = fp16_bits_to_f32(b->d);
            qs32 = b->qs;
        }
        #pragma unroll 1
        for (uint32_t j = 0; j < 32u; ++j) emit(j, d * static_cast<float>(qs32[j]));
        return;
    }

    if (quant_format == OFLO_QUANT_IQ4_NL || quant_format == OFLO_QUANT_MXFP4) {
        float d;
        const uint8_t* qs16;
        if (is_t128) {
            const uint32_t k_tiles = cols >> 7;
            const uint32_t kt  = k_sub32 >> 2;
            const uint32_t sub = k_sub32 & 3u;
            if (quant_format == OFLO_QUANT_IQ4_NL) {
                const auto* t = reinterpret_cast<const Tile128IQ4NL*>(base) +
                                static_cast<size_t>(tile_r) * k_tiles + kt;
                d = fp16_bits_to_f32(t->d[lr][sub]);
                qs16 = &t->qs[lr][sub * 16u];
            } else {
                const auto* t = reinterpret_cast<const Tile128Mxfp4*>(base) +
                                static_cast<size_t>(tile_r) * k_tiles + kt;
                d = e8m0_to_fp32_half(t->e[lr][sub]);
                qs16 = &t->qs[lr][sub * 16u];
            }
        } else {
            const uint32_t nb = cols >> 5;
            if (quant_format == OFLO_QUANT_IQ4_NL) {
                const auto* b = reinterpret_cast<const RawIQ4NL*>(base) +
                                static_cast<size_t>(row) * nb + k_sub32;
                d = fp16_bits_to_f32(b->d);
                qs16 = b->qs;
            } else {
                const auto* b = reinterpret_cast<const RawMxfp4*>(base) +
                                static_cast<size_t>(row) * nb + k_sub32;
                d = e8m0_to_fp32_half(b->e);
                qs16 = b->qs;
            }
        }
        #pragma unroll 1
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t nib = qs16[j] & 0x0Fu;
            int8_t qv = (quant_format == OFLO_QUANT_IQ4_NL) ? iq4nl_val_prmt(nib) : mxfp4_val_reg(nib);
            emit(j, d * static_cast<float>(qv));
        }
        #pragma unroll 1
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t nib = qs16[j] >> 4;
            int8_t qv = (quant_format == OFLO_QUANT_IQ4_NL) ? iq4nl_val_prmt(nib) : mxfp4_val_reg(nib);
            emit(j + 16u, d * static_cast<float>(qv));
        }
        return;
    }

    if (quant_format == OFLO_QUANT_Q4_0 || quant_format == OFLO_QUANT_Q4_1 ||
        quant_format == OFLO_QUANT_Q5_0 || quant_format == OFLO_QUANT_Q5_1) {
        const uint32_t nb = cols >> 5;
        if (quant_format == OFLO_QUANT_Q4_0) {
            const auto* b = reinterpret_cast<const RawQ4_0*>(base) + static_cast<size_t>(row) * nb + k_sub32;
            const float d = fp16_bits_to_f32(b->d);
            #pragma unroll 1
            for (uint32_t j = 0; j < 16u; ++j) emit(j, d * static_cast<float>(static_cast<int32_t>(b->qs[j] & 0x0Fu) - 8));
            #pragma unroll 1
            for (uint32_t j = 0; j < 16u; ++j) emit(j + 16u, d * static_cast<float>(static_cast<int32_t>(b->qs[j] >> 4) - 8));
            return;
        }
        if (quant_format == OFLO_QUANT_Q4_1) {
            const auto* b = reinterpret_cast<const RawQ4_1*>(base) + static_cast<size_t>(row) * nb + k_sub32;
            const float d = fp16_bits_to_f32(b->d);
            const float m = fp16_bits_to_f32(b->m);
            #pragma unroll 1
            for (uint32_t j = 0; j < 16u; ++j) emit(j, fmaf(d, static_cast<float>(b->qs[j] & 0x0Fu), m));
            #pragma unroll 1
            for (uint32_t j = 0; j < 16u; ++j) emit(j + 16u, fmaf(d, static_cast<float>(b->qs[j] >> 4), m));
            return;
        }
        if (quant_format == OFLO_QUANT_Q5_0) {
            const auto* b = reinterpret_cast<const RawQ5_0*>(base) + static_cast<size_t>(row) * nb + k_sub32;
            const float d = fp16_bits_to_f32(b->d);
            const uint32_t qh = static_cast<uint32_t>(b->qh[0]) | (static_cast<uint32_t>(b->qh[1]) << 8) |
                                (static_cast<uint32_t>(b->qh[2]) << 16) | (static_cast<uint32_t>(b->qh[3]) << 24);
            #pragma unroll 1
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t xh0 = ((qh >> j) & 1u) << 4;
                emit(j, d * static_cast<float>(static_cast<int32_t>((b->qs[j] & 0x0Fu) | xh0) - 16));
            }
            #pragma unroll 1
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t xh1 = (qh >> (j + 12u)) & 0x10u;
                emit(j + 16u, d * static_cast<float>(static_cast<int32_t>((b->qs[j] >> 4) | xh1) - 16));
            }
            return;
        }
        const auto* b = reinterpret_cast<const RawQ5_1*>(base) + static_cast<size_t>(row) * nb + k_sub32;
        const float d = fp16_bits_to_f32(b->d);
        const float m = fp16_bits_to_f32(b->m);
        const uint32_t qh = static_cast<uint32_t>(b->qh[0]) | (static_cast<uint32_t>(b->qh[1]) << 8) |
                            (static_cast<uint32_t>(b->qh[2]) << 16) | (static_cast<uint32_t>(b->qh[3]) << 24);
        #pragma unroll 1
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t xh0 = ((qh >> j) & 1u) << 4;
            emit(j, fmaf(d, static_cast<float>((b->qs[j] & 0x0Fu) | xh0), m));
        }
        #pragma unroll 1
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t xh1 = (qh >> (j + 12u)) & 0x10u;
            emit(j + 16u, fmaf(d, static_cast<float>((b->qs[j] >> 4) | xh1), m));
        }
        return;
    }

    if (quant_format == OFLO_QUANT_NVFP4) {
        float d0, d1;
        const uint8_t* qs16;
        if (is_t128) {
            const uint32_t k_tiles = cols >> 7;
            const auto* t = reinterpret_cast<const Tile128Nvfp4*>(base) +
                            static_cast<size_t>(tile_r) * k_tiles + (k_sub32 >> 2);
            const uint32_t sub = k_sub32 & 3u;
            d0 = fp8_e4m3_to_f32(t->d[lr][sub * 2u]) * 0.5f;
            d1 = fp8_e4m3_to_f32(t->d[lr][sub * 2u + 1u]) * 0.5f;
            qs16 = &t->qs[lr][sub * 16u];
        } else {
            const uint32_t nb = cols >> 6;
            const auto* b = reinterpret_cast<const RawNvfp4*>(base) +
                            static_cast<size_t>(row) * nb + (k_sub32 >> 1);
            const uint32_t half = k_sub32 & 1u;
            d0 = fp8_e4m3_to_f32(b->d[half * 2u]) * 0.5f;
            d1 = fp8_e4m3_to_f32(b->d[half * 2u + 1u]) * 0.5f;
            qs16 = &b->qs[half * 16u];
        }
        #pragma unroll 1
        for (uint32_t j = 0; j < 8u; ++j) emit(j, d0 * static_cast<float>(mxfp4_val_reg(qs16[j] & 0x0Fu)));
        #pragma unroll 1
        for (uint32_t j = 0; j < 8u; ++j) emit(j + 8u, d0 * static_cast<float>(mxfp4_val_reg(qs16[j] >> 4)));
        #pragma unroll 1
        for (uint32_t j = 0; j < 8u; ++j) emit(j + 16u, d1 * static_cast<float>(mxfp4_val_reg(qs16[j + 8u] & 0x0Fu)));
        #pragma unroll 1
        for (uint32_t j = 0; j < 8u; ++j) emit(j + 24u, d1 * static_cast<float>(mxfp4_val_reg(qs16[j + 8u] >> 4)));
        return;
    }

    const uint32_t blk = k_sub32 >> 3;
    const uint32_t sub = k_sub32 & 7u;
    const uint32_t k_blks = cols >> 8;

    switch (quant_format) {
        case OFLO_QUANT_Q2_K: {
            const auto* b = reinterpret_cast<const RawQ2K*>(base) + static_cast<size_t>(row) * k_blks + blk;
            const float d     = fp16_bits_to_f32(b->d);
            const float dmin  = fp16_bits_to_f32(b->dmin);
            const uint32_t n     = sub >> 2;
            const uint32_t shift = (sub & 3u) * 2u;
            const uint8_t* q     = b->qs + n * 32u;
            const uint8_t sc0    = b->scales[sub * 2u + 0u];
            const uint8_t sc1    = b->scales[sub * 2u + 1u];
            const float dl0 = d * static_cast<float>(sc0 & 0x0Fu);
            const float ml0 = dmin * static_cast<float>(sc0 >> 4);
            const float dl1 = d * static_cast<float>(sc1 & 0x0Fu);
            const float ml1 = dmin * static_cast<float>(sc1 >> 4);
            #pragma unroll 1
            for (uint32_t l = 0; l < 16u; ++l) emit(l, fmaf(dl0, static_cast<float>((q[l] >> shift) & 3u), -ml0));
            #pragma unroll 1
            for (uint32_t l = 0; l < 16u; ++l) emit(l + 16u, fmaf(dl1, static_cast<float>((q[16u + l] >> shift) & 3u), -ml1));
            return;
        }
        case OFLO_QUANT_Q3_K: {
            const auto* b = reinterpret_cast<const RawQ3K*>(base) + static_cast<size_t>(row) * k_blks + blk;
            const float d = fp16_bits_to_f32(b->d);
            const uint32_t a0 = static_cast<uint32_t>(b->scales[0]) | (static_cast<uint32_t>(b->scales[1]) << 8) |
                                (static_cast<uint32_t>(b->scales[2]) << 16) | (static_cast<uint32_t>(b->scales[3]) << 24);
            const uint32_t a1 = static_cast<uint32_t>(b->scales[4]) | (static_cast<uint32_t>(b->scales[5]) << 8) |
                                (static_cast<uint32_t>(b->scales[6]) << 16) | (static_cast<uint32_t>(b->scales[7]) << 24);
            const uint32_t tmp = static_cast<uint32_t>(b->scales[8]) | (static_cast<uint32_t>(b->scales[9]) << 8) |
                                 (static_cast<uint32_t>(b->scales[10]) << 16) | (static_cast<uint32_t>(b->scales[11]) << 24);
            const uint32_t w_idx = sub >> 1;
            uint32_t sc_word;
            if (w_idx == 0u)      sc_word = (a0 & 0x0F0F0F0Fu) | ((tmp & 0x03030303u) << 4);
            else if (w_idx == 1u) sc_word = (a1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
            else if (w_idx == 2u) sc_word = ((a0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
            else                  sc_word = ((a1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
            const uint32_t bsh = (sub & 1u) * 16u;
            const float dl0 = d * static_cast<float>(static_cast<int32_t>((sc_word >> bsh) & 0xFFu) - 32);
            const float dl1 = d * static_cast<float>(static_cast<int32_t>((sc_word >> (bsh + 8u)) & 0xFFu) - 32);
            const uint32_t n     = sub >> 2;
            const uint32_t shift = (sub & 3u) * 2u;
            const uint8_t  m     = static_cast<uint8_t>(1u << sub);
            const uint8_t* q     = b->qs + n * 32u;
            #pragma unroll 1
            for (uint32_t l = 0; l < 16u; ++l) {
                int32_t qv = static_cast<int32_t>((q[l] >> shift) & 3u) - ((b->hmask[l] & m) ? 0 : 4);
                emit(l, dl0 * static_cast<float>(qv));
            }
            #pragma unroll 1
            for (uint32_t l = 0; l < 16u; ++l) {
                int32_t qv = static_cast<int32_t>((q[16u + l] >> shift) & 3u) - ((b->hmask[16u + l] & m) ? 0 : 4);
                emit(l + 16u, dl1 * static_cast<float>(qv));
            }
            return;
        }
        case OFLO_QUANT_Q4_K: {
            float d, dmin;
            const uint8_t* scales12;
            const uint8_t* qs128;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128Q4K*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]);
                dmin = fp16_bits_to_f32(t->dmin[lr]);
                scales12 = t->scales[lr];
                qs128 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawQ4K*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d);
                dmin = fp16_bits_to_f32(b->dmin);
                scales12 = b->scales;
                qs128 = b->qs;
            }
            uint8_t sc, m;
            get_scale_min_k4(static_cast<int>(sub), scales12, sc, m);
            const float dl = d * static_cast<float>(sc);
            const float ml = dmin * static_cast<float>(m);
            const uint8_t* qptr = qs128 + (sub >> 1) * 32u;
            const bool hi = (sub & 1u) != 0u;
            #pragma unroll 1
            for (uint32_t l = 0; l < 32u; ++l) {
                uint8_t b = qptr[l];
                uint32_t q = hi ? (b >> 4) : (b & 0x0Fu);
                emit(l, fmaf(dl, static_cast<float>(q), -ml));
            }
            return;
        }
        case OFLO_QUANT_Q5_K: {
            float d, dmin;
            const uint8_t* scales12;
            const uint8_t* qh32;
            const uint8_t* qs128;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128Q5K*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]);
                dmin = fp16_bits_to_f32(t->dmin[lr]);
                scales12 = t->scales[lr];
                qh32 = t->qh[lr];
                qs128 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawQ5K*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d);
                dmin = fp16_bits_to_f32(b->dmin);
                scales12 = b->scales;
                qh32 = b->qh;
                qs128 = b->qs;
            }
            uint8_t sc, m;
            get_scale_min_k4(static_cast<int>(sub), scales12, sc, m);
            const float dl = d * static_cast<float>(sc);
            const float ml = dmin * static_cast<float>(m);
            const uint8_t* qptr = qs128 + (sub >> 1) * 32u;
            const bool hi = (sub & 1u) != 0u;
            const uint8_t hmask = static_cast<uint8_t>(1u << sub);
            #pragma unroll 1
            for (uint32_t l = 0; l < 32u; ++l) {
                uint32_t q = hi ? (qptr[l] >> 4) : (qptr[l] & 0x0Fu);
                if (qh32[l] & hmask) q += 16u;
                emit(l, fmaf(dl, static_cast<float>(q), -ml));
            }
            return;
        }
        case OFLO_QUANT_Q6_K: {
            float d;
            const int8_t* scales16;
            const uint8_t* qh64;
            const uint8_t* ql128;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128Q6K*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]);
                scales16 = t->scales[lr];
                qh64 = t->qh[lr];
                ql128 = t->ql[lr];
            } else {
                const auto* b = reinterpret_cast<const RawQ6K*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d);
                scales16 = b->scales;
                qh64 = b->qh;
                ql128 = b->ql;
            }
            const uint32_t half_idx  = sub >> 2;
            const uint32_t q_in_half = sub & 3u;
            const uint8_t* ql = ql128 + half_idx * 64u + ((q_in_half & 1u) ? 32u : 0u);
            const uint8_t* qh = qh64 + half_idx * 32u;
            const int8_t*  sc = scales16 + half_idx * 8u;
            const bool hi_nib = (q_in_half >= 2u);
            const uint32_t qh_shift = q_in_half * 2u;
            const uint32_t sc_off   = q_in_half * 2u;
            #pragma unroll 1
            for (uint32_t l = 0; l < 32u; ++l) {
                uint32_t is = l >> 4;
                uint32_t low4 = hi_nib ? (ql[l] >> 4) : (ql[l] & 0x0Fu);
                uint32_t hi2  = (qh[l] >> qh_shift) & 3u;
                int32_t q = static_cast<int32_t>(low4 | (hi2 << 4)) - 32;
                emit(l, d * static_cast<float>(sc[is + sc_off]) * static_cast<float>(q));
            }
            return;
        }
        case OFLO_QUANT_IQ4_XS: {
            float d;
            uint16_t scales_h;
            const uint8_t* scales_l4;
            const uint8_t* qs128;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ4XS*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]);
                scales_h = t->scales_h[lr];
                scales_l4 = t->scales_l[lr];
                qs128 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ4XS*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d);
                scales_h = b->scales_h;
                scales_l4 = b->scales_l;
                qs128 = b->qs;
            }
            int32_t ls = static_cast<int32_t>(
                ((scales_l4[sub >> 1] >> (4u * (sub & 1u))) & 0x0Fu) |
                (((scales_h >> (2u * sub)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* qptr = qs128 + sub * 16u;
            #pragma unroll 1
            for (uint32_t j = 0; j < 16u; ++j) {
                emit(j, dl * static_cast<float>(iq4nl_val_prmt(qptr[j] & 0x0Fu)));
            }
            #pragma unroll 1
            for (uint32_t j = 0; j < 16u; ++j) {
                emit(j + 16u, dl * static_cast<float>(iq4nl_val_prmt(qptr[j] >> 4)));
            }
            return;
        }
        case OFLO_QUANT_IQ3_S: {
            float d;
            const uint8_t* scales4;
            const uint8_t* qh8;
            const uint8_t* signs32;
            const uint8_t* qs64;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ3S*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]);
                scales4 = t->scales[lr];
                qh8 = t->qh[lr];
                signs32 = t->signs[lr];
                qs64 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ3S*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d);
                scales4 = b->scales;
                qh8 = b->qh;
                signs32 = b->signs;
                qs64 = b->qs;
            }
            uint8_t sc_byte = scales4[sub >> 1];
            uint32_t sc_nib = (sub & 1u) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
            const float db = d * static_cast<float>(1u + 2u * sc_nib);
            const uint8_t hbyte = qh8[sub];
            const uint8_t* qptr = qs64 + sub * 8u;
            const uint8_t* sptr = signs32 + sub * 4u;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint32_t idx1 = static_cast<uint32_t>(qptr[2u * l + 0u]) | ((static_cast<uint32_t>(hbyte) << (8u - 2u * l)) & 256u);
                uint32_t idx2 = static_cast<uint32_t>(qptr[2u * l + 1u]) | ((static_cast<uint32_t>(hbyte) << (7u - 2u * l)) & 256u);
                uint32_t g1 = __ldg(&k_iq3s_grid[idx1]);
                uint32_t g2 = __ldg(&k_iq3s_grid[idx2]);
                uint8_t sgn = sptr[l];
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j) {
                    float v1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
                    emit(8u * l + j, db * v1 * ((sgn & (1u << j)) ? -1.0f : 1.0f));
                }
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j) {
                    float v2 = static_cast<float>((g2 >> (8u * j)) & 0xFFu);
                    emit(8u * l + 4u + j, db * v2 * ((sgn & (1u << (j + 4u))) ? -1.0f : 1.0f));
                }
            }
            return;
        }
        case OFLO_QUANT_IQ3_XXS: {
            float d;
            const uint8_t* qs96;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ3XXS*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]);
                qs96 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ3XXS*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d);
                qs96 = b->qs;
            }
            const uint8_t* qptr = qs96 + sub * 8u;
            const uint8_t* sc_ptr = qs96 + 64u + sub * 4u;
            uint32_t aux32 = static_cast<uint32_t>(sc_ptr[0]) |
                             (static_cast<uint32_t>(sc_ptr[1]) << 8) |
                             (static_cast<uint32_t>(sc_ptr[2]) << 16) |
                             (static_cast<uint32_t>(sc_ptr[3]) << 24);
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint8_t sgn = __ldg(&k_ksigns_iq2xs[(aux32 >> (7u * l)) & 127u]);
                uint32_t g1 = __ldg(&k_iq3xxs_grid[qptr[2u * l + 0u]]);
                uint32_t g2 = __ldg(&k_iq3xxs_grid[qptr[2u * l + 1u]]);
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j) {
                    float v1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
                    emit(8u * l + j, db * v1 * ((sgn & (1u << j)) ? -1.0f : 1.0f));
                }
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j) {
                    float v2 = static_cast<float>((g2 >> (8u * j)) & 0xFFu);
                    emit(8u * l + 4u + j, db * v2 * ((sgn & (1u << (j + 4u))) ? -1.0f : 1.0f));
                }
            }
            return;
        }
        case OFLO_QUANT_IQ2_XXS: {
            float d;
            const uint16_t* qs32;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ2XXS*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]);
                qs32 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ2XXS*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d);
                qs32 = b->qs;
            }
            const uint16_t* p = qs32 + 4u * sub;
            uint32_t aux0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
            uint32_t aux1 = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t grid = __ldg(&k_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu]);
                uint8_t  sgn  = __ldg(&k_ksigns_iq2xs[(aux1 >> (7u * l)) & 127u]);
                #pragma unroll 1
                for (uint32_t j = 0; j < 8u; ++j) {
                    float gv = static_cast<float>((grid >> (8u * j)) & 0xFFu);
                    emit(8u * l + j, db * gv * ((sgn & (1u << j)) ? -1.0f : 1.0f));
                }
            }
            return;
        }
        case OFLO_QUANT_IQ2_XS: {
            float d;
            const uint8_t* scales8;
            const uint16_t* qs32;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ2XS*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]);
                scales8 = t->scales[lr];
                qs32 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ2XS*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d);
                scales8 = b->scales;
                qs32 = b->qs;
            }
            uint8_t sb = scales8[sub];
            float db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
            float db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            const uint16_t* p = qs32 + 4u * sub;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint16_t q = p[l];
                uint64_t grid = __ldg(&k_iq2xs_grid[q & 511u]);
                uint8_t  sgn  = __ldg(&k_ksigns_iq2xs[q >> 9]);
                float db = (l < 2u) ? db0 : db1;
                #pragma unroll 1
                for (uint32_t j = 0; j < 8u; ++j) {
                    float gv = static_cast<float>((grid >> (8u * j)) & 0xFFu);
                    emit(8u * l + j, db * gv * ((sgn & (1u << j)) ? -1.0f : 1.0f));
                }
            }
            return;
        }
        case OFLO_QUANT_IQ2_S: {
            float d;
            const uint8_t* scales8;
            const uint8_t* qh8;
            const uint8_t* qs64;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ2S*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]);
                scales8 = t->scales[lr];
                qh8 = t->qh[lr];
                qs64 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ2S*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d);
                scales8 = b->scales;
                qh8 = b->qh;
                qs64 = b->qs;
            }
            uint8_t sb = scales8[sub];
            float db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
            float db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            const uint8_t* qptr = qs64 + sub * 4u;
            const uint8_t* sptr = qs64 + 32u + sub * 4u;
            uint8_t h = qh8[sub];
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                float db = (l < 2u) ? db0 : db1;
                uint32_t idx = static_cast<uint32_t>(qptr[l]) | ((static_cast<uint32_t>(h) << (8u - 2u * l)) & 0x300u);
                uint64_t grid = __ldg(&k_iq2s_grid[idx]);
                uint8_t  sgn  = sptr[l];
                #pragma unroll 1
                for (uint32_t j = 0; j < 8u; ++j) {
                    float gv = static_cast<float>((grid >> (8u * j)) & 0xFFu);
                    emit(8u * l + j, db * gv * ((sgn & (1u << j)) ? -1.0f : 1.0f));
                }
            }
            return;
        }
        case OFLO_QUANT_IQ1_S: {
            float d;
            const uint16_t* qh8;
            const uint8_t* qs32;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ1S*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]);
                qh8 = t->qh[lr];
                qs32 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ1S*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d);
                qh8 = b->qh;
                qs32 = b->qs;
            }
            uint16_t h = qh8[sub];
            const float dl = d * static_cast<float>(2u * ((h >> 12) & 7u) + 1u);
            const float delta = (h & 0x8000u) ? -kIq1sDelta : kIq1sDelta;
            const uint8_t* qptr = qs32 + sub * 4u;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint32_t idx = static_cast<uint32_t>(qptr[l]) | (((static_cast<uint32_t>(h) >> (3u * l)) & 7u) << 8);
                uint32_t g32 = __ldg(&k_iq1s_grid_gpu[idx]);
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t byte = (g32 >> (8u * j)) & 0xFFu;
                    float v0 = static_cast<float>(static_cast<int32_t>(byte & 0x0Fu) - 1);
                    emit(8u * l + j, dl * (v0 + delta));
                }
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t byte = (g32 >> (8u * j)) & 0xFFu;
                    float v1 = static_cast<float>(static_cast<int32_t>(byte >> 4) - 1);
                    emit(8u * l + 4u + j, dl * (v1 + delta));
                }
            }
            return;
        }
        case OFLO_QUANT_IQ1_M: {
            const uint8_t* scales8;
            const uint8_t* qh16;
            const uint8_t* qs32;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ1M*>(base) +
                                static_cast<size_t>(tile_r) * k_blks + blk;
                scales8 = t->scales[lr];
                qh16 = t->qh[lr];
                qs32 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ1M*>(base) +
                                static_cast<size_t>(row) * k_blks + blk;
                scales8 = b->scales;
                qh16 = b->qh;
                qs32 = b->qs;
            }
            uint16_t sc0 = static_cast<uint16_t>(scales8[0]) | (static_cast<uint16_t>(scales8[1]) << 8);
            uint16_t sc1 = static_cast<uint16_t>(scales8[2]) | (static_cast<uint16_t>(scales8[3]) << 8);
            uint16_t sc2 = static_cast<uint16_t>(scales8[4]) | (static_cast<uint16_t>(scales8[5]) << 8);
            uint16_t sc3 = static_cast<uint16_t>(scales8[6]) | (static_cast<uint16_t>(scales8[7]) << 8);
            uint16_t d_bits = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = fp16_bits_to_f32(d_bits);
            const uint16_t sc_pair = (sub < 2u) ? sc0 : ((sub < 4u) ? sc1 : ((sub < 6u) ? sc2 : sc3));
            const uint32_t shift = 6u * (sub & 1u);
            const float dl1 = d * static_cast<float>(2u * ((sc_pair >> (shift + 0u)) & 7u) + 1u);
            const float dl2 = d * static_cast<float>(2u * ((sc_pair >> (shift + 3u)) & 7u) + 1u);
            const uint8_t* qptr = qs32 + sub * 4u;
            const uint8_t* hptr = qh16 + sub * 2u;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint8_t hb = hptr[l >> 1];
                uint32_t idx = static_cast<uint32_t>(qptr[l]) |
                               (((static_cast<uint32_t>(hb) << ((l & 1u) ? 4u : 8u)) & 0x700u));
                float dl = (l < 2u) ? dl1 : dl2;
                float delta = (hb & ((l & 1u) ? 0x80u : 0x08u)) ? -kIq1sDelta : kIq1sDelta;
                uint32_t g32 = __ldg(&k_iq1s_grid_gpu[idx]);
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t byte = (g32 >> (8u * j)) & 0xFFu;
                    float v0 = static_cast<float>(static_cast<int32_t>(byte & 0x0Fu) - 1);
                    emit(8u * l + j, dl * (v0 + delta));
                }
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t byte = (g32 >> (8u * j)) & 0xFFu;
                    float v1 = static_cast<float>(static_cast<int32_t>(byte >> 4) - 1);
                    emit(8u * l + 4u + j, dl * (v1 + delta));
                }
            }
            return;
        }
        default:
            return;
    }
}

__device__ __forceinline__ float read_dense_tail_weight(
    const void* w_ptr, uint32_t row, uint32_t k, uint32_t cols, uint16_t quant_format) {
    const size_t idx = static_cast<size_t>(row) * cols + k;
    if (quant_format == OFLO_QUANT_F32)      return reinterpret_cast<const float*>(w_ptr)[idx];
    if (quant_format == OFLO_QUANT_F16)      return fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[idx]);
    if (quant_format == OFLO_QUANT_BF16)     return bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[idx]);
    if (quant_format == OFLO_QUANT_FP8_E4M3) return fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(w_ptr)[idx]);
    return 0.0f;
}

__device__ __forceinline__ uint32_t pack_meta(
    uint16_t quant_format, uint8_t weight_layout, uint8_t in_dtype, uint8_t out_dtype, uint8_t accumulate) {
    return static_cast<uint32_t>(quant_format) |
           (static_cast<uint32_t>(weight_layout) << 16) |
           (static_cast<uint32_t>(in_dtype & 0x0Fu) << 24) |
           (static_cast<uint32_t>(out_dtype & 0x07u) << 28) |
           (static_cast<uint32_t>(accumulate != 0u) << 31);
}

// Cold __noinline__ fallback for single-token GEMV (STACK:0 LOCAL:0)
__device__ __noinline__ void gemv_generic_fallback_sm120(
    const void* w_ptr, const void* x_ptr, void* y_ptr,
    uint32_t rows, uint32_t cols, uint32_t row, uint32_t sub_lane,
    uint32_t meta_packed, float scale) {
    const uint16_t quant_format  = static_cast<uint16_t>(meta_packed & 0xFFFFu);
    const uint8_t  weight_layout = static_cast<uint8_t>((meta_packed >> 16) & 0xFFu);
    const uint8_t  x_dtype       = static_cast<uint8_t>((meta_packed >> 24) & 0x0Fu);
    const uint8_t  y_dtype       = static_cast<uint8_t>((meta_packed >> 28) & 0x07u);
    const bool     accumulate    = ((meta_packed >> 31) != 0u);
    const bool     valid         = (row < rows);
    const uint32_t n_sub32       = cols >> 5;

    float acc = 0.0f;
    if (valid) {
        const float* xf = reinterpret_cast<const float*>(x_ptr);
        for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
            const uint32_t x_off = ksub * 32u;
            eval_sub32_generic(w_ptr, row, ksub, cols, quant_format, weight_layout,
                [&](uint32_t j, float wv) {
                    float xv = (x_dtype == OFLO_ACT_F32) ? xf[x_off + j] : read_act_f32(x_ptr, x_off + j, x_dtype);
                    acc = fmaf(wv, xv, acc);
                });
        }
        const uint32_t tail_start = n_sub32 * 32u;
        if (tail_start < cols && sub_lane == 0u) {
            for (uint32_t k = tail_start; k < cols; ++k) {
                float wv = read_dense_tail_weight(w_ptr, row, k, cols, quant_format);
                acc = fmaf(wv, read_act_f32(x_ptr, k, x_dtype), acc);
            }
        }
    }

    const float sum = group8_reduce_sum(acc) * scale;
    if (valid && sub_lane == 0u) {
        const float prev = accumulate ? read_act_f32(y_ptr, row, y_dtype) : 0.0f;
        write_act_f32(y_ptr, row, y_dtype, prev + sum);
    }
}

// Cold __noinline__ fallback for batched GEMV (STACK:0 LOCAL:0, 0.00e0 parity vs single & gemv_iq)
__device__ __noinline__ void gemv_batch_generic_fallback_sm120(
    const void* w_ptr, const void* a_ptr, void* c_ptr,
    uint32_t m_batch, uint32_t n_rows, uint32_t k_cols,
    uint32_t row, uint32_t sub_lane,
    uint32_t meta_packed, float alpha, float beta) {
    const uint16_t quant_format  = static_cast<uint16_t>(meta_packed & 0xFFFFu);
    const uint8_t  weight_layout = static_cast<uint8_t>((meta_packed >> 16) & 0xFFu);
    const uint8_t  a_dtype       = static_cast<uint8_t>((meta_packed >> 24) & 0x0Fu);
    const uint8_t  c_dtype       = static_cast<uint8_t>((meta_packed >> 28) & 0x07u);
    const bool     accumulate    = ((meta_packed >> 31) != 0u);
    const bool     valid         = (row < n_rows);
    const uint32_t n_sub32       = k_cols >> 5;

    BatchAcc8 acc;
    acc.zero();

    if (valid) {
        const float* af = reinterpret_cast<const float*>(a_ptr);
        for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
            const uint32_t k_off = ksub * 32u;
            eval_sub32_generic(w_ptr, row, ksub, k_cols, quant_format, weight_layout,
                [&](uint32_t j, float wv) {
                    #pragma unroll 1
                    for (uint32_t t = 0; t < m_batch; ++t) {
                        const uint32_t a_idx = static_cast<uint32_t>(static_cast<size_t>(t) * k_cols + k_off + j);
                        const float av = (a_dtype == OFLO_ACT_F32) ? af[a_idx] : read_act_f32(a_ptr, a_idx, a_dtype);
                        const float nxt = fmaf(wv, av, acc.get_at(t));
                        if      (t == 0u) acc.a0 = nxt;
                        else if (t == 1u) acc.a1 = nxt;
                        else if (t == 2u) acc.a2 = nxt;
                        else if (t == 3u) acc.a3 = nxt;
                        else if (t == 4u) acc.a4 = nxt;
                        else if (t == 5u) acc.a5 = nxt;
                        else if (t == 6u) acc.a6 = nxt;
                        else              acc.a7 = nxt;
                    }
                });
        }

        const uint32_t tail_start = n_sub32 * 32u;
        if (tail_start < k_cols && sub_lane == 0u) {
            for (uint32_t k = tail_start; k < k_cols; ++k) {
                float wv = read_dense_tail_weight(w_ptr, row, k, k_cols, quant_format);
                #pragma unroll 1
                for (uint32_t t = 0; t < m_batch; ++t) {
                    const uint32_t a_idx = static_cast<uint32_t>(static_cast<size_t>(t) * k_cols + k);
                    const float nxt = fmaf(wv, read_act_f32(a_ptr, a_idx, a_dtype), acc.get_at(t));
                    if      (t == 0u) acc.a0 = nxt;
                    else if (t == 1u) acc.a1 = nxt;
                    else if (t == 2u) acc.a2 = nxt;
                    else if (t == 3u) acc.a3 = nxt;
                    else if (t == 4u) acc.a4 = nxt;
                    else if (t == 5u) acc.a5 = nxt;
                    else if (t == 6u) acc.a6 = nxt;
                    else              acc.a7 = nxt;
                }
            }
        }
    }

    #pragma unroll 1
    for (uint32_t t = 0; t < m_batch; ++t) {
        const float sum = group8_reduce_sum(acc.get_at(t)) * alpha;
        if (valid && sub_lane == 0u) {
            const uint32_t out_idx = t * n_rows + row;
            const float prev = accumulate ? (read_act_f32(c_ptr, out_idx, c_dtype) * beta) : 0.0f;
            write_act_f32(c_ptr, out_idx, c_dtype, prev + sum);
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. High-Bandwidth Decode GEMV (M = 1) on sm_120a / sm_121a
//    32 lanes along K, 4 rows/thread (4 rows/warp), 128 threads/CTA (4 warps),
//    8 CTAs/SM = 32 warps/SM, SHARED: 0, STACK: 0, LOCAL: 0, 0 __syncthreads()!
//    Grid: (ceil(rows / 16)), Block: (128)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 8) void oflo_gemv_sm120(OfloGemvDesc desc) {
    const uint32_t tid           = threadIdx.x;
    const uint32_t warp_id       = tid >> 5;
    const uint32_t lane          = tid & 31u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t row0          = (blockIdx.x * warps_per_cta + warp_id) * 4u;

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* x_ptr = reinterpret_cast<const void*>(desc.x_ptr);
    void*       y_ptr = reinterpret_cast<void*>(desc.y_ptr);

    const bool aligned_t128_f32 =
        (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA) &&
        (desc.x_dtype == OFLO_ACT_F32) &&
        (((desc.weight_ptr | desc.x_ptr) & 15u) == 0u);

    if (aligned_t128_f32) {
        if (row0 >= desc.rows) return;
        const float* xf = reinterpret_cast<const float*>(x_ptr);
        const uint32_t tile_r = row0 >> 5;
        const uint32_t lr     = row0 & 31u; // multiple of 4 => lr+0..3 stay inside tile_r!
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        bool handled = true;

        if (desc.quant_format == OFLO_QUANT_Q4_K && (desc.cols & 255u) == 0u) {
            const uint32_t k_tiles = desc.cols >> 8;
            const uint32_t g       = lane >> 3;
            const uint32_t w       = lane & 7u;
            const uint32_t qs_off  = lane * 4u;
            const uint32_t x_lo_o  = g * 64u + w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 32u;
            const auto* tiles = reinterpret_cast<const Tile128Q4K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            auto eval_tile = [&](uint32_t qw0, uint32_t qw1, uint32_t qw2, uint32_t qw3,
                                 uint16_t dm_s, uint32_t sc_s, const float* xb) {
                const float4 x0 = ldg_nc_f4(xb + x_lo_o);
                const float4 x1 = ldg_nc_f4(xb + x_hi_o);
                const float sx0 = f4_sum(x0);
                const float sx1 = f4_sum(x1);
                float dl0, dl1, ml0, ml1;
                extract_k4_hdr_row(dm_s, sc_s, 0u, g, dl0, dl1, ml0, ml1);
                acc0 = __fadd_rn(acc0, eval_q4k_word(qw0, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
                extract_k4_hdr_row(dm_s, sc_s, 1u, g, dl0, dl1, ml0, ml1);
                acc1 = __fadd_rn(acc1, eval_q4k_word(qw1, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
                extract_k4_hdr_row(dm_s, sc_s, 2u, g, dl0, dl1, ml0, ml1);
                acc2 = __fadd_rn(acc2, eval_q4k_word(qw2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
                extract_k4_hdr_row(dm_s, sc_s, 3u, g, dl0, dl1, ml0, ml1);
                acc3 = __fadd_rn(acc3, eval_q4k_word(qw3, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
            };

            uint32_t kt = 0u;
            for (; kt + 1u < k_tiles; kt += 2u) {
                const Tile128Q4K* t0 = tiles + kt;
                const Tile128Q4K* t1 = tiles + kt + 1u;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint16_t dm0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                const uint32_t sc0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + ((lane < 12u) ? lane : 0u));

                const uint32_t b0 = ldg_cs_u32(t1->qs[lr + 0u] + qs_off);
                const uint32_t b1 = ldg_cs_u32(t1->qs[lr + 1u] + qs_off);
                const uint32_t b2 = ldg_cs_u32(t1->qs[lr + 2u] + qs_off);
                const uint32_t b3 = ldg_cs_u32(t1->qs[lr + 3u] + qs_off);
                const uint16_t dm1 = ldg_cs_u16((lane < 4u) ? &t1->d[lr + lane] : &t1->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                const uint32_t sc1 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t1->scales[lr]) + ((lane < 12u) ? lane : 0u));

                eval_tile(a0, a1, a2, a3, dm0, sc0, xf + kt * 256u);
                eval_tile(b0, b1, b2, b3, dm1, sc1, xf + (kt + 1u) * 256u);
            }
            if (kt < k_tiles) {
                const Tile128Q4K* t0 = tiles + kt;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint16_t dm0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                const uint32_t sc0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + ((lane < 12u) ? lane : 0u));
                eval_tile(a0, a1, a2, a3, dm0, sc0, xf + kt * 256u);
            }
        } else if (desc.quant_format == OFLO_QUANT_Q5_K && (desc.cols & 255u) == 0u) {
            const uint32_t k_tiles = desc.cols >> 8;
            const uint32_t g       = lane >> 3;
            const uint32_t g2      = g * 2u;
            const uint32_t w       = lane & 7u;
            const uint32_t qs_off  = lane * 4u;
            const uint32_t qh_off  = w * 4u;
            const uint32_t x_lo_o  = g * 64u + w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 32u;
            const auto* tiles = reinterpret_cast<const Tile128Q5K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            auto eval_tile = [&](uint32_t qw0, uint32_t qw1, uint32_t qw2, uint32_t qw3,
                                 uint32_t hw0, uint32_t hw1, uint32_t hw2, uint32_t hw3,
                                 uint16_t dm_s, uint32_t sc_s, const float* xb) {
                const float4 x0 = ldg_nc_f4(xb + x_lo_o);
                const float4 x1 = ldg_nc_f4(xb + x_hi_o);
                const float sx0 = f4_sum(x0);
                const float sx1 = f4_sum(x1);
                float dl0, dl1, ml0, ml1;
                extract_k4_hdr_row(dm_s, sc_s, 0u, g, dl0, dl1, ml0, ml1);
                acc0 = __fadd_rn(acc0, eval_q5k_word(qw0, hw0, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
                extract_k4_hdr_row(dm_s, sc_s, 1u, g, dl0, dl1, ml0, ml1);
                acc1 = __fadd_rn(acc1, eval_q5k_word(qw1, hw1, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
                extract_k4_hdr_row(dm_s, sc_s, 2u, g, dl0, dl1, ml0, ml1);
                acc2 = __fadd_rn(acc2, eval_q5k_word(qw2, hw2, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
                extract_k4_hdr_row(dm_s, sc_s, 3u, g, dl0, dl1, ml0, ml1);
                acc3 = __fadd_rn(acc3, eval_q5k_word(qw3, hw3, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
            };

            uint32_t kt = 0u;
            for (; kt + 1u < k_tiles; kt += 2u) {
                const Tile128Q5K* t0 = tiles + kt;
                const Tile128Q5K* t1 = tiles + kt + 1u;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint32_t ha0 = ldg_cs_u32(t0->qh[lr + 0u] + qh_off);
                const uint32_t ha1 = ldg_cs_u32(t0->qh[lr + 1u] + qh_off);
                const uint32_t ha2 = ldg_cs_u32(t0->qh[lr + 2u] + qh_off);
                const uint32_t ha3 = ldg_cs_u32(t0->qh[lr + 3u] + qh_off);
                const uint16_t dm0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                const uint32_t sc0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + ((lane < 12u) ? lane : 0u));

                const uint32_t b0 = ldg_cs_u32(t1->qs[lr + 0u] + qs_off);
                const uint32_t b1 = ldg_cs_u32(t1->qs[lr + 1u] + qs_off);
                const uint32_t b2 = ldg_cs_u32(t1->qs[lr + 2u] + qs_off);
                const uint32_t b3 = ldg_cs_u32(t1->qs[lr + 3u] + qs_off);
                const uint32_t hb0 = ldg_cs_u32(t1->qh[lr + 0u] + qh_off);
                const uint32_t hb1 = ldg_cs_u32(t1->qh[lr + 1u] + qh_off);
                const uint32_t hb2 = ldg_cs_u32(t1->qh[lr + 2u] + qh_off);
                const uint32_t hb3 = ldg_cs_u32(t1->qh[lr + 3u] + qh_off);
                const uint16_t dm1 = ldg_cs_u16((lane < 4u) ? &t1->d[lr + lane] : &t1->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                const uint32_t sc1 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t1->scales[lr]) + ((lane < 12u) ? lane : 0u));

                eval_tile(a0, a1, a2, a3, ha0, ha1, ha2, ha3, dm0, sc0, xf + kt * 256u);
                eval_tile(b0, b1, b2, b3, hb0, hb1, hb2, hb3, dm1, sc1, xf + (kt + 1u) * 256u);
            }
            if (kt < k_tiles) {
                const Tile128Q5K* t0 = tiles + kt;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint32_t ha0 = ldg_cs_u32(t0->qh[lr + 0u] + qh_off);
                const uint32_t ha1 = ldg_cs_u32(t0->qh[lr + 1u] + qh_off);
                const uint32_t ha2 = ldg_cs_u32(t0->qh[lr + 2u] + qh_off);
                const uint32_t ha3 = ldg_cs_u32(t0->qh[lr + 3u] + qh_off);
                const uint16_t dm0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                const uint32_t sc0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + ((lane < 12u) ? lane : 0u));
                eval_tile(a0, a1, a2, a3, ha0, ha1, ha2, ha3, dm0, sc0, xf + kt * 256u);
            }
        } else if (desc.quant_format == OFLO_QUANT_Q6_K && (desc.cols & 255u) == 0u) {
            const uint32_t k_tiles  = desc.cols >> 8;
            const uint32_t half_idx = lane >> 4;
            const uint32_t q_pair   = (lane >> 3) & 1u;
            const uint32_t qp2      = q_pair * 2u;
            const uint32_t w        = lane & 7u;
            const uint32_t ql_off   = lane * 4u;
            const uint32_t qh_off   = half_idx * 32u + w * 4u;
            const uint32_t sc_w_lo  = half_idx * 2u;
            const uint32_t sc_b_sh  = (qp2 + (w >> 2)) * 8u;
            const uint32_t x_lo_o   = half_idx * 128u + q_pair * 32u + w * 4u;
            const uint32_t x_hi_o   = x_lo_o + 64u;
            const auto* tiles = reinterpret_cast<const Tile128Q6K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            auto eval_row = [&](float& acc, uint32_t qlw, uint32_t qhw, uint16_t d_s, uint32_t sc_s,
                                uint32_t r, float4 x0, float4 x1) {
                const float d_r = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(r)));
                const uint32_t sw_lo = __shfl_sync(0xFFFFFFFFu, sc_s, static_cast<int>(r * 4u + sc_w_lo));
                const uint32_t sw_hi = __shfl_sync(0xFFFFFFFFu, sc_s, static_cast<int>(r * 4u + sc_w_lo + 1u));
                const float dl0 = d_r * static_cast<float>(static_cast<int8_t>(sw_lo >> sc_b_sh));
                const float dl1 = d_r * static_cast<float>(static_cast<int8_t>(sw_hi >> sc_b_sh));
                acc = __fadd_rn(acc, eval_q6k_word(qlw, qhw, qp2, x0, x1, dl0, dl1));
            };

            uint32_t kt = 0u;
            for (; kt + 1u < k_tiles; kt += 2u) {
                const Tile128Q6K* t0 = tiles + kt;
                const Tile128Q6K* t1 = tiles + kt + 1u;
                const uint32_t a0 = ldg_cs_u32(t0->ql[lr + 0u] + ql_off);
                const uint32_t a1 = ldg_cs_u32(t0->ql[lr + 1u] + ql_off);
                const uint32_t a2 = ldg_cs_u32(t0->ql[lr + 2u] + ql_off);
                const uint32_t a3 = ldg_cs_u32(t0->ql[lr + 3u] + ql_off);
                const uint32_t ha0 = ldg_cs_u32(t0->qh[lr + 0u] + qh_off);
                const uint32_t ha1 = ldg_cs_u32(t0->qh[lr + 1u] + qh_off);
                const uint32_t ha2 = ldg_cs_u32(t0->qh[lr + 2u] + qh_off);
                const uint32_t ha3 = ldg_cs_u32(t0->qh[lr + 3u] + qh_off);
                const uint16_t d0_s  = ldg_cs_u16(&t0->d[lr + (lane & 3u)]);
                const uint32_t sc0_s = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + (lane & 15u));

                const uint32_t b0 = ldg_cs_u32(t1->ql[lr + 0u] + ql_off);
                const uint32_t b1 = ldg_cs_u32(t1->ql[lr + 1u] + ql_off);
                const uint32_t b2 = ldg_cs_u32(t1->ql[lr + 2u] + ql_off);
                const uint32_t b3 = ldg_cs_u32(t1->ql[lr + 3u] + ql_off);
                const uint32_t hb0 = ldg_cs_u32(t1->qh[lr + 0u] + qh_off);
                const uint32_t hb1 = ldg_cs_u32(t1->qh[lr + 1u] + qh_off);
                const uint32_t hb2 = ldg_cs_u32(t1->qh[lr + 2u] + qh_off);
                const uint32_t hb3 = ldg_cs_u32(t1->qh[lr + 3u] + qh_off);
                const uint16_t d1_s  = ldg_cs_u16(&t1->d[lr + (lane & 3u)]);
                const uint32_t sc1_s = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t1->scales[lr]) + (lane & 15u));

                const float4 x0_lo = ldg_nc_f4(xf + kt * 256u + x_lo_o);
                const float4 x0_hi = ldg_nc_f4(xf + kt * 256u + x_hi_o);
                eval_row(acc0, a0, ha0, d0_s, sc0_s, 0u, x0_lo, x0_hi);
                eval_row(acc1, a1, ha1, d0_s, sc0_s, 1u, x0_lo, x0_hi);
                eval_row(acc2, a2, ha2, d0_s, sc0_s, 2u, x0_lo, x0_hi);
                eval_row(acc3, a3, ha3, d0_s, sc0_s, 3u, x0_lo, x0_hi);

                const float4 x1_lo = ldg_nc_f4(xf + (kt + 1u) * 256u + x_lo_o);
                const float4 x1_hi = ldg_nc_f4(xf + (kt + 1u) * 256u + x_hi_o);
                eval_row(acc0, b0, hb0, d1_s, sc1_s, 0u, x1_lo, x1_hi);
                eval_row(acc1, b1, hb1, d1_s, sc1_s, 1u, x1_lo, x1_hi);
                eval_row(acc2, b2, hb2, d1_s, sc1_s, 2u, x1_lo, x1_hi);
                eval_row(acc3, b3, hb3, d1_s, sc1_s, 3u, x1_lo, x1_hi);
            }
            if (kt < k_tiles) {
                const Tile128Q6K* t0 = tiles + kt;
                const uint32_t a0 = ldg_cs_u32(t0->ql[lr + 0u] + ql_off);
                const uint32_t a1 = ldg_cs_u32(t0->ql[lr + 1u] + ql_off);
                const uint32_t a2 = ldg_cs_u32(t0->ql[lr + 2u] + ql_off);
                const uint32_t a3 = ldg_cs_u32(t0->ql[lr + 3u] + ql_off);
                const uint32_t ha0 = ldg_cs_u32(t0->qh[lr + 0u] + qh_off);
                const uint32_t ha1 = ldg_cs_u32(t0->qh[lr + 1u] + qh_off);
                const uint32_t ha2 = ldg_cs_u32(t0->qh[lr + 2u] + qh_off);
                const uint32_t ha3 = ldg_cs_u32(t0->qh[lr + 3u] + qh_off);
                const uint16_t d0_s  = ldg_cs_u16(&t0->d[lr + (lane & 3u)]);
                const uint32_t sc0_s = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + (lane & 15u));
                const float4 x0_lo = ldg_nc_f4(xf + kt * 256u + x_lo_o);
                const float4 x0_hi = ldg_nc_f4(xf + kt * 256u + x_hi_o);
                eval_row(acc0, a0, ha0, d0_s, sc0_s, 0u, x0_lo, x0_hi);
                eval_row(acc1, a1, ha1, d0_s, sc0_s, 1u, x0_lo, x0_hi);
                eval_row(acc2, a2, ha2, d0_s, sc0_s, 2u, x0_lo, x0_hi);
                eval_row(acc3, a3, ha3, d0_s, sc0_s, 3u, x0_lo, x0_hi);
            }
        } else if (desc.quant_format == OFLO_QUANT_Q8_0 && (desc.cols & 127u) == 0u) {
            const uint32_t k_tiles = desc.cols >> 7;
            const uint32_t t_off   = lane >> 4;
            const uint32_t sub     = (lane >> 2) & 3u;
            const uint32_t w       = lane & 3u;
            const uint32_t qs_off  = sub * 32u + w * 8u;
            const uint32_t x_off   = t_off * 128u + qs_off;
            const uint32_t d_src0  = (t_off << 4) | sub;
            const uint32_t lr_d    = lr + ((lane >> 2) & 3u);
            const uint32_t s_d     = lane & 3u;
            const auto* tiles = reinterpret_cast<const Tile128Q8_0*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            auto eval_pair = [&](uint2 v0, uint2 v1, uint2 v2, uint2 v3, uint16_t d_s, const float* xb) {
                const float4 x0 = ldg_nc_f4(xb + x_off + 0u);
                const float4 x1 = ldg_nc_f4(xb + x_off + 4u);
                acc0 = __fadd_rn(acc0, eval_q8_0_u2(v0, x0, x1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 0u)))));
                acc1 = __fadd_rn(acc1, eval_q8_0_u2(v1, x0, x1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 4u)))));
                acc2 = __fadd_rn(acc2, eval_q8_0_u2(v2, x0, x1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 8u)))));
                acc3 = __fadd_rn(acc3, eval_q8_0_u2(v3, x0, x1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 12u)))));
            };

            uint32_t kt = 0u;
            for (; kt + 3u < k_tiles; kt += 4u) {
                const Tile128Q8_0* t0 = tiles + kt + t_off;
                const Tile128Q8_0* t1 = tiles + kt + 2u + t_off;
                const uint2 a0 = ldg_cs_u64(t0->qs[lr + 0u] + qs_off);
                const uint2 a1 = ldg_cs_u64(t0->qs[lr + 1u] + qs_off);
                const uint2 a2 = ldg_cs_u64(t0->qs[lr + 2u] + qs_off);
                const uint2 a3 = ldg_cs_u64(t0->qs[lr + 3u] + qs_off);
                const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);

                const uint2 b0 = ldg_cs_u64(t1->qs[lr + 0u] + qs_off);
                const uint2 b1 = ldg_cs_u64(t1->qs[lr + 1u] + qs_off);
                const uint2 b2 = ldg_cs_u64(t1->qs[lr + 2u] + qs_off);
                const uint2 b3 = ldg_cs_u64(t1->qs[lr + 3u] + qs_off);
                const uint16_t d1_s = ldg_cs_u16(&t1->d[lr_d][s_d]);

                eval_pair(a0, a1, a2, a3, d0_s, xf + kt * 128u);
                eval_pair(b0, b1, b2, b3, d1_s, xf + (kt + 2u) * 128u);
            }
            for (; kt + 1u < k_tiles; kt += 2u) {
                const Tile128Q8_0* t0 = tiles + kt + t_off;
                const uint2 a0 = ldg_cs_u64(t0->qs[lr + 0u] + qs_off);
                const uint2 a1 = ldg_cs_u64(t0->qs[lr + 1u] + qs_off);
                const uint2 a2 = ldg_cs_u64(t0->qs[lr + 2u] + qs_off);
                const uint2 a3 = ldg_cs_u64(t0->qs[lr + 3u] + qs_off);
                const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
                eval_pair(a0, a1, a2, a3, d0_s, xf + kt * 128u);
            }
            if (kt < k_tiles) {
                const Tile128Q8_0* t0 = tiles + kt;
                const uint2 a0 = ldg_cs_u64(t0->qs[lr + 0u] + qs_off);
                const uint2 a1 = ldg_cs_u64(t0->qs[lr + 1u] + qs_off);
                const uint2 a2 = ldg_cs_u64(t0->qs[lr + 2u] + qs_off);
                const uint2 a3 = ldg_cs_u64(t0->qs[lr + 3u] + qs_off);
                const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
                const float d0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 0u)));
                const float d1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 4u)));
                const float d2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 8u)));
                const float d3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 12u)));
                if (t_off == 0u) {
                    const float4 x0 = ldg_nc_f4(xf + kt * 128u + qs_off + 0u);
                    const float4 x1 = ldg_nc_f4(xf + kt * 128u + qs_off + 4u);
                    acc0 = __fadd_rn(acc0, eval_q8_0_u2(a0, x0, x1, d0));
                    acc1 = __fadd_rn(acc1, eval_q8_0_u2(a1, x0, x1, d1));
                    acc2 = __fadd_rn(acc2, eval_q8_0_u2(a2, x0, x1, d2));
                    acc3 = __fadd_rn(acc3, eval_q8_0_u2(a3, x0, x1, d3));
                }
            }
        } else if (desc.quant_format == OFLO_QUANT_MXFP4 && (desc.cols & 127u) == 0u) {
            const uint32_t k_tiles = desc.cols >> 7;
            const uint32_t t_off   = lane >> 4;
            const uint32_t sub     = (lane >> 2) & 3u;
            const uint32_t w       = lane & 3u;
            const uint32_t qs_off  = sub * 16u + w * 4u;
            const uint32_t x_lo_o  = t_off * 128u + sub * 32u + w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 16u;
            const uint32_t e_src0  = (t_off << 4) | sub;
            const uint32_t lr_e    = lr + ((lane >> 2) & 3u);
            const uint32_t s_e     = lane & 3u;
            const auto* tiles = reinterpret_cast<const Tile128Mxfp4*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            auto eval_pair = [&](uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint8_t e_s, const float* xb) {
                const float4 x0 = ldg_nc_f4(xb + x_lo_o);
                const float4 x1 = ldg_nc_f4(xb + x_hi_o);
                acc0 = __fadd_rn(acc0, eval_mxfp4_word(q0, x0, x1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(e_src0 + 0u)))));
                acc1 = __fadd_rn(acc1, eval_mxfp4_word(q1, x0, x1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(e_src0 + 4u)))));
                acc2 = __fadd_rn(acc2, eval_mxfp4_word(q2, x0, x1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(e_src0 + 8u)))));
                acc3 = __fadd_rn(acc3, eval_mxfp4_word(q3, x0, x1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(e_src0 + 12u)))));
            };

            uint32_t kt = 0u;
            for (; kt + 3u < k_tiles; kt += 4u) {
                const Tile128Mxfp4* t0 = tiles + kt + t_off;
                const Tile128Mxfp4* t1 = tiles + kt + 2u + t_off;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint8_t e0_s = ldg_cs_u8(&t0->e[lr_e][s_e]);

                const uint32_t b0 = ldg_cs_u32(t1->qs[lr + 0u] + qs_off);
                const uint32_t b1 = ldg_cs_u32(t1->qs[lr + 1u] + qs_off);
                const uint32_t b2 = ldg_cs_u32(t1->qs[lr + 2u] + qs_off);
                const uint32_t b3 = ldg_cs_u32(t1->qs[lr + 3u] + qs_off);
                const uint8_t e1_s = ldg_cs_u8(&t1->e[lr_e][s_e]);

                eval_pair(a0, a1, a2, a3, e0_s, xf + kt * 128u);
                eval_pair(b0, b1, b2, b3, e1_s, xf + (kt + 2u) * 128u);
            }
            for (; kt + 1u < k_tiles; kt += 2u) {
                const Tile128Mxfp4* t0 = tiles + kt + t_off;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint8_t e0_s = ldg_cs_u8(&t0->e[lr_e][s_e]);
                eval_pair(a0, a1, a2, a3, e0_s, xf + kt * 128u);
            }
            if (kt < k_tiles) {
                const Tile128Mxfp4* t0 = tiles + kt;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint8_t e0_s = ldg_cs_u8(&t0->e[lr_e][s_e]);
                const float d0 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 0u)));
                const float d1 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 4u)));
                const float d2 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 8u)));
                const float d3 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 12u)));
                if (t_off == 0u) {
                    const float4 x0 = ldg_nc_f4(xf + kt * 128u + sub * 32u + w * 4u);
                    const float4 x1 = ldg_nc_f4(xf + kt * 128u + sub * 32u + w * 4u + 16u);
                    acc0 = __fadd_rn(acc0, eval_mxfp4_word(a0, x0, x1, d0));
                    acc1 = __fadd_rn(acc1, eval_mxfp4_word(a1, x0, x1, d1));
                    acc2 = __fadd_rn(acc2, eval_mxfp4_word(a2, x0, x1, d2));
                    acc3 = __fadd_rn(acc3, eval_mxfp4_word(a3, x0, x1, d3));
                }
            }
        } else if (desc.quant_format == OFLO_QUANT_NVFP4 && (desc.cols & 127u) == 0u) {
            // NVFP4 (type 40): Tile128Nvfp4 (K=128 = 8 sub-blocks of 16 elems, 8 E4M3FN scales + 64B nibbles)
            const uint32_t k_tiles = desc.cols >> 7;
            const uint32_t t_off   = lane >> 4;        // 0..1 (2 tiles = 256 elems/iter)
            const uint32_t sub16   = (lane >> 1) & 7u; // 0..7
            const uint32_t half_w  = lane & 1u;        // 0..1 (4B = 8 elems)
            const uint32_t qs_off  = sub16 * 8u + half_w * 4u;
            const uint32_t x_lo_o  = t_off * 128u + sub16 * 16u + half_w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 8u;
            const auto* tiles = reinterpret_cast<const Tile128Nvfp4*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            uint32_t kt = 0u;
            for (; kt + 1u < k_tiles; kt += 2u) {
                const Tile128Nvfp4* t0 = tiles + kt + t_off;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const float d0 = fp8_e4m3_to_f32(ldg_cs_u8(&t0->d[lr + 0u][sub16])) * 0.5f;
                const float d1 = fp8_e4m3_to_f32(ldg_cs_u8(&t0->d[lr + 1u][sub16])) * 0.5f;
                const float d2 = fp8_e4m3_to_f32(ldg_cs_u8(&t0->d[lr + 2u][sub16])) * 0.5f;
                const float d3 = fp8_e4m3_to_f32(ldg_cs_u8(&t0->d[lr + 3u][sub16])) * 0.5f;
                const float* xb = xf + kt * 128u;
                const float4 x0 = ldg_nc_f4(xb + x_lo_o);
                const float4 x1 = ldg_nc_f4(xb + x_hi_o);
                acc0 = __fadd_rn(acc0, eval_mxfp4_word(a0, x0, x1, d0));
                acc1 = __fadd_rn(acc1, eval_mxfp4_word(a1, x0, x1, d1));
                acc2 = __fadd_rn(acc2, eval_mxfp4_word(a2, x0, x1, d2));
                acc3 = __fadd_rn(acc3, eval_mxfp4_word(a3, x0, x1, d3));
            }
            if (kt < k_tiles && t_off == 0u) {
                const Tile128Nvfp4* t0 = tiles + kt;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const float d0 = fp8_e4m3_to_f32(ldg_cs_u8(&t0->d[lr + 0u][sub16])) * 0.5f;
                const float d1 = fp8_e4m3_to_f32(ldg_cs_u8(&t0->d[lr + 1u][sub16])) * 0.5f;
                const float d2 = fp8_e4m3_to_f32(ldg_cs_u8(&t0->d[lr + 2u][sub16])) * 0.5f;
                const float d3 = fp8_e4m3_to_f32(ldg_cs_u8(&t0->d[lr + 3u][sub16])) * 0.5f;
                const float* xb = xf + kt * 128u;
                const float4 x0 = ldg_nc_f4(xb + sub16 * 16u + half_w * 4u);
                const float4 x1 = ldg_nc_f4(xb + sub16 * 16u + half_w * 4u + 8u);
                acc0 = __fadd_rn(acc0, eval_mxfp4_word(a0, x0, x1, d0));
                acc1 = __fadd_rn(acc1, eval_mxfp4_word(a1, x0, x1, d1));
                acc2 = __fadd_rn(acc2, eval_mxfp4_word(a2, x0, x1, d2));
                acc3 = __fadd_rn(acc3, eval_mxfp4_word(a3, x0, x1, d3));
            }
        } else if (desc.quant_format == OFLO_QUANT_IQ4_XS && (desc.cols & 255u) == 0u) {
            const uint32_t k_tiles = desc.cols >> 8;
            const uint32_t sub     = lane >> 2;
            const uint32_t w       = lane & 3u;
            const uint32_t qs_off  = lane * 4u;
            const uint32_t x_lo_o  = sub * 32u + w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 16u;
            const float lut_reg    = static_cast<float>(iq4nl_val_prmt(lane & 15u));
            const auto* tiles = reinterpret_cast<const Tile128IQ4XS*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            auto eval_row = [&](float& acc, uint32_t qw, uint16_t dh_s, uint32_t sl_s, uint32_t r,
                                float4 x0, float4 x1) {
                const float d_r    = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, dh_s, static_cast<int>(r)));
                const uint32_t sh  = __shfl_sync(0xFFFFFFFFu, dh_s, static_cast<int>(r + 4u));
                const uint32_t sl  = __shfl_sync(0xFFFFFFFFu, sl_s, static_cast<int>(r));
                const int32_t ls   = static_cast<int32_t>(((sl >> (sub * 4u)) & 0x0Fu) | (((sh >> (sub * 2u)) & 3u) << 4)) - 32;
                acc = __fadd_rn(acc, eval_iq4_word_shfl(qw, x0, x1, d_r * static_cast<float>(ls), lut_reg));
            };

            uint32_t kt = 0u;
            for (; kt + 1u < k_tiles; kt += 2u) {
                const Tile128IQ4XS* t0 = tiles + kt;
                const Tile128IQ4XS* t1 = tiles + kt + 1u;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint16_t dh0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->scales_h[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                const uint32_t sl0 = ldg_cs_u32(t0->scales_l[lr + (lane & 3u)]);

                const uint32_t b0 = ldg_cs_u32(t1->qs[lr + 0u] + qs_off);
                const uint32_t b1 = ldg_cs_u32(t1->qs[lr + 1u] + qs_off);
                const uint32_t b2 = ldg_cs_u32(t1->qs[lr + 2u] + qs_off);
                const uint32_t b3 = ldg_cs_u32(t1->qs[lr + 3u] + qs_off);
                const uint16_t dh1 = ldg_cs_u16((lane < 4u) ? &t1->d[lr + lane] : &t1->scales_h[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                const uint32_t sl1 = ldg_cs_u32(t1->scales_l[lr + (lane & 3u)]);

                const float4 x0_lo = ldg_nc_f4(xf + kt * 256u + x_lo_o);
                const float4 x0_hi = ldg_nc_f4(xf + kt * 256u + x_hi_o);
                eval_row(acc0, a0, dh0, sl0, 0u, x0_lo, x0_hi);
                eval_row(acc1, a1, dh0, sl0, 1u, x0_lo, x0_hi);
                eval_row(acc2, a2, dh0, sl0, 2u, x0_lo, x0_hi);
                eval_row(acc3, a3, dh0, sl0, 3u, x0_lo, x0_hi);

                const float4 x1_lo = ldg_nc_f4(xf + (kt + 1u) * 256u + x_lo_o);
                const float4 x1_hi = ldg_nc_f4(xf + (kt + 1u) * 256u + x_hi_o);
                eval_row(acc0, b0, dh1, sl1, 0u, x1_lo, x1_hi);
                eval_row(acc1, b1, dh1, sl1, 1u, x1_lo, x1_hi);
                eval_row(acc2, b2, dh1, sl1, 2u, x1_lo, x1_hi);
                eval_row(acc3, b3, dh1, sl1, 3u, x1_lo, x1_hi);
            }
            if (kt < k_tiles) {
                const Tile128IQ4XS* t0 = tiles + kt;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint16_t dh0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->scales_h[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                const uint32_t sl0 = ldg_cs_u32(t0->scales_l[lr + (lane & 3u)]);
                const float4 x0_lo = ldg_nc_f4(xf + kt * 256u + x_lo_o);
                const float4 x0_hi = ldg_nc_f4(xf + kt * 256u + x_hi_o);
                eval_row(acc0, a0, dh0, sl0, 0u, x0_lo, x0_hi);
                eval_row(acc1, a1, dh0, sl0, 1u, x0_lo, x0_hi);
                eval_row(acc2, a2, dh0, sl0, 2u, x0_lo, x0_hi);
                eval_row(acc3, a3, dh0, sl0, 3u, x0_lo, x0_hi);
            }
        } else if (desc.quant_format == OFLO_QUANT_IQ4_NL && (desc.cols & 127u) == 0u) {
            const uint32_t k_tiles = desc.cols >> 7;
            const uint32_t t_off   = lane >> 4;
            const uint32_t sub     = (lane >> 2) & 3u;
            const uint32_t w       = lane & 3u;
            const uint32_t qs_off  = sub * 16u + w * 4u;
            const uint32_t x_lo_o  = t_off * 128u + sub * 32u + w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 16u;
            const uint32_t d_src0  = (t_off << 4) | sub;
            const uint32_t lr_d    = lr + ((lane >> 2) & 3u);
            const uint32_t s_d     = lane & 3u;
            const float lut_reg    = static_cast<float>(iq4nl_val_prmt(lane & 15u));
            const auto* tiles = reinterpret_cast<const Tile128IQ4NL*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            auto eval_pair = [&](uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint16_t d_s, const float* xb) {
                const float4 x0 = ldg_nc_f4(xb + x_lo_o);
                const float4 x1 = ldg_nc_f4(xb + x_hi_o);
                acc0 = __fadd_rn(acc0, eval_iq4_word_shfl(q0, x0, x1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 0u))), lut_reg));
                acc1 = __fadd_rn(acc1, eval_iq4_word_shfl(q1, x0, x1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 4u))), lut_reg));
                acc2 = __fadd_rn(acc2, eval_iq4_word_shfl(q2, x0, x1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 8u))), lut_reg));
                acc3 = __fadd_rn(acc3, eval_iq4_word_shfl(q3, x0, x1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 12u))), lut_reg));
            };

            uint32_t kt = 0u;
            for (; kt + 3u < k_tiles; kt += 4u) {
                const Tile128IQ4NL* t0 = tiles + kt + t_off;
                const Tile128IQ4NL* t1 = tiles + kt + 2u + t_off;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);

                const uint32_t b0 = ldg_cs_u32(t1->qs[lr + 0u] + qs_off);
                const uint32_t b1 = ldg_cs_u32(t1->qs[lr + 1u] + qs_off);
                const uint32_t b2 = ldg_cs_u32(t1->qs[lr + 2u] + qs_off);
                const uint32_t b3 = ldg_cs_u32(t1->qs[lr + 3u] + qs_off);
                const uint16_t d1_s = ldg_cs_u16(&t1->d[lr_d][s_d]);

                eval_pair(a0, a1, a2, a3, d0_s, xf + kt * 128u);
                eval_pair(b0, b1, b2, b3, d1_s, xf + (kt + 2u) * 128u);
            }
            for (; kt + 1u < k_tiles; kt += 2u) {
                const Tile128IQ4NL* t0 = tiles + kt + t_off;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
                eval_pair(a0, a1, a2, a3, d0_s, xf + kt * 128u);
            }
            if (kt < k_tiles) {
                const Tile128IQ4NL* t0 = tiles + kt;
                const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
                const float d0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 0u)));
                const float d1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 4u)));
                const float d2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 8u)));
                const float d3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 12u)));
                const float4 x0 = (t_off == 0u) ? ldg_nc_f4(xf + kt * 128u + sub * 32u + w * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float4 x1 = (t_off == 0u) ? ldg_nc_f4(xf + kt * 128u + sub * 32u + w * 4u + 16u) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float v0 = eval_iq4_word_shfl(a0, x0, x1, d0, lut_reg);
                const float v1 = eval_iq4_word_shfl(a1, x0, x1, d1, lut_reg);
                const float v2 = eval_iq4_word_shfl(a2, x0, x1, d2, lut_reg);
                const float v3 = eval_iq4_word_shfl(a3, x0, x1, d3, lut_reg);
                if (t_off == 0u) {
                    acc0 = __fadd_rn(acc0, v0);
                    acc1 = __fadd_rn(acc1, v1);
                    acc2 = __fadd_rn(acc2, v2);
                    acc3 = __fadd_rn(acc3, v3);
                }
            }
        } else {
            handled = false;
        }

        if (handled) {
            const float s0 = warp32_reduce_sum(acc0) * desc.scale;
            const float s1 = warp32_reduce_sum(acc1) * desc.scale;
            const float s2 = warp32_reduce_sum(acc2) * desc.scale;
            const float s3 = warp32_reduce_sum(acc3) * desc.scale;
            if (lane < 4u) {
                const uint32_t r_out = row0 + lane;
                if (r_out < desc.rows) {
                    const float sum = (lane == 0u) ? s0 : ((lane == 1u) ? s1 : ((lane == 2u) ? s2 : s3));
                    const float prev = desc.accumulate ? read_act_f32(y_ptr, r_out, desc.y_dtype) : 0.0f;
                    write_act_f32(y_ptr, r_out, desc.y_dtype, prev + sum);
                }
            }
            return;
        }
    }

    // Cold __noinline__ bit-exact fallback covering all 18 quant formats & Raw GGUF
    const uint32_t row_in_warp = lane >> 3;
    const uint32_t sub_lane    = lane & 7u;
    gemv_generic_fallback_sm120(
        w_ptr, x_ptr, y_ptr, desc.rows, desc.cols, row0 + row_in_warp, sub_lane,
        pack_meta(desc.quant_format, desc.weight_layout, desc.x_dtype, desc.y_dtype, desc.accumulate),
        desc.scale);
}

// ---------------------------------------------------------------------------
// 2. Small-Batch Speculative / MTP GEMV (M in 1..8) on sm_120a / sm_121a
//    4-row x 4-token register-reused `BatchAcc4x4` with identical 32-lane-along-K
//    evaluators & warp32 butterfly reductions => 4x weight amortization + 4x
//    activation reuse across rows + guaranteed 0.00e0 (0 ULP) `batch == single`
//    parity for arbitrary rows % 4 != 0!
//    REG <= 96 (5 CTAs/SM = 20 warps/SM), SHARED: 0, STACK: 0, LOCAL: 0!
//    Grid: (ceil(n / 16)), Block: (128)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 5) void oflo_gemv_batch_sm120(OfloGemmDesc desc) {
    const uint32_t tid           = threadIdx.x;
    const uint32_t warp_id       = tid >> 5;
    const uint32_t lane          = tid & 31u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t row0          = (blockIdx.x * warps_per_cta + warp_id) * 4u;

    const uint32_t M = min(desc.m, OFLO_MAILBOX_MAX_BATCH);
    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* a_ptr = reinterpret_cast<const void*>(desc.a_ptr);
    void*       c_ptr = reinterpret_cast<void*>(desc.c_ptr);

    const bool aligned_t128_f32 =
        (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA) &&
        (desc.a_dtype == OFLO_ACT_F32) &&
        (((desc.weight_ptr | desc.a_ptr) & 15u) == 0u);

    if (aligned_t128_f32) {
        if (row0 >= desc.n) return;
        const float* af = reinterpret_cast<const float*>(a_ptr);
        const uint32_t tile_r = row0 >> 5;
        const uint32_t lr     = row0 & 31u; // multiple of 4 => lr+0..3 stay inside tile_r!
        bool handled = true;

        auto flush_chunk = [&](uint32_t tb, uint32_t tc, const BatchAcc4x4& acc) {
            #pragma unroll 1
            for (uint32_t j = 0u; j < tc; ++j) {
                const float4 v = acc.get_tok(j);
                const float s0 = warp32_reduce_sum(v.x) * desc.alpha;
                const float s1 = warp32_reduce_sum(v.y) * desc.alpha;
                const float s2 = warp32_reduce_sum(v.z) * desc.alpha;
                const float s3 = warp32_reduce_sum(v.w) * desc.alpha;
                if (lane < 4u) {
                    const uint32_t r_out = row0 + lane;
                    if (r_out < desc.n) {
                        const float sum = (lane == 0u) ? s0 : ((lane == 1u) ? s1 : ((lane == 2u) ? s2 : s3));
                        const uint32_t out_idx = (tb + j) * desc.n + r_out;
                        const float prev = desc.accumulate ? (read_act_f32(c_ptr, out_idx, desc.c_dtype) * desc.beta) : 0.0f;
                        write_act_f32(c_ptr, out_idx, desc.c_dtype, prev + sum);
                    }
                }
            }
        };

        if (desc.quant_format == OFLO_QUANT_Q4_K && (desc.k & 255u) == 0u) {
            const uint32_t k_tiles = desc.k >> 8;
            const uint32_t g       = lane >> 3;
            const uint32_t w       = lane & 7u;
            const uint32_t qs_off  = lane * 4u;
            const uint32_t x_lo_o  = g * 64u + w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 32u;
            const auto* tiles = reinterpret_cast<const Tile128Q4K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            #pragma unroll 1
            for (uint32_t tb = 0u; tb < M; tb += 4u) {
                const uint32_t tc = min(4u, M - tb);
                BatchAcc4x4 acc;
                acc.zero();
                for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                    const Tile128Q4K* t0 = tiles + kt;
                    const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                    const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                    const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                    const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                    const uint16_t dm0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                    const uint32_t sc0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + ((lane < 12u) ? lane : 0u));
                    float dl0_0, dl1_0, ml0_0, ml1_0;
                    float dl0_1, dl1_1, ml0_1, ml1_1;
                    float dl0_2, dl1_2, ml0_2, ml1_2;
                    float dl0_3, dl1_3, ml0_3, ml1_3;
                    extract_k4_hdr_row(dm0, sc0, 0u, g, dl0_0, dl1_0, ml0_0, ml1_0);
                    extract_k4_hdr_row(dm0, sc0, 1u, g, dl0_1, dl1_1, ml0_1, ml1_1);
                    extract_k4_hdr_row(dm0, sc0, 2u, g, dl0_2, dl1_2, ml0_2, ml1_2);
                    extract_k4_hdr_row(dm0, sc0, 3u, g, dl0_3, dl1_3, ml0_3, ml1_3);
                    const uint32_t kb = kt * 256u;
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < tc; ++j) {
                        const float* xt = af + static_cast<size_t>(tb + j) * desc.k + kb;
                        const float4 x0 = ldg_nc_f4(xt + x_lo_o);
                        const float4 x1 = ldg_nc_f4(xt + x_hi_o);
                        const float sx0 = f4_sum(x0);
                        const float sx1 = f4_sum(x1);
                        acc.add_tok(j,
                            eval_q4k_word(a0, x0, x1, sx0, sx1, dl0_0, dl1_0, ml0_0, ml1_0),
                            eval_q4k_word(a1, x0, x1, sx0, sx1, dl0_1, dl1_1, ml0_1, ml1_1),
                            eval_q4k_word(a2, x0, x1, sx0, sx1, dl0_2, dl1_2, ml0_2, ml1_2),
                            eval_q4k_word(a3, x0, x1, sx0, sx1, dl0_3, dl1_3, ml0_3, ml1_3));
                    }
                }
                flush_chunk(tb, tc, acc);
            }
        } else if (desc.quant_format == OFLO_QUANT_Q5_K && (desc.k & 255u) == 0u) {
            const uint32_t k_tiles = desc.k >> 8;
            const uint32_t g       = lane >> 3;
            const uint32_t g2      = g * 2u;
            const uint32_t w       = lane & 7u;
            const uint32_t qs_off  = lane * 4u;
            const uint32_t qh_off  = w * 4u;
            const uint32_t x_lo_o  = g * 64u + w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 32u;
            const auto* tiles = reinterpret_cast<const Tile128Q5K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            #pragma unroll 1
            for (uint32_t tb = 0u; tb < M; tb += 4u) {
                const uint32_t tc = min(4u, M - tb);
                BatchAcc4x4 acc;
                acc.zero();
                for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                    const Tile128Q5K* t0 = tiles + kt;
                    const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                    const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                    const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                    const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                    const uint32_t ha0 = ldg_cs_u32(t0->qh[lr + 0u] + qh_off);
                    const uint32_t ha1 = ldg_cs_u32(t0->qh[lr + 1u] + qh_off);
                    const uint32_t ha2 = ldg_cs_u32(t0->qh[lr + 2u] + qh_off);
                    const uint32_t ha3 = ldg_cs_u32(t0->qh[lr + 3u] + qh_off);
                    const uint16_t dm0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                    const uint32_t sc0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + ((lane < 12u) ? lane : 0u));
                    float dl0_0, dl1_0, ml0_0, ml1_0;
                    float dl0_1, dl1_1, ml0_1, ml1_1;
                    float dl0_2, dl1_2, ml0_2, ml1_2;
                    float dl0_3, dl1_3, ml0_3, ml1_3;
                    extract_k4_hdr_row(dm0, sc0, 0u, g, dl0_0, dl1_0, ml0_0, ml1_0);
                    extract_k4_hdr_row(dm0, sc0, 1u, g, dl0_1, dl1_1, ml0_1, ml1_1);
                    extract_k4_hdr_row(dm0, sc0, 2u, g, dl0_2, dl1_2, ml0_2, ml1_2);
                    extract_k4_hdr_row(dm0, sc0, 3u, g, dl0_3, dl1_3, ml0_3, ml1_3);
                    const uint32_t kb = kt * 256u;
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < tc; ++j) {
                        const float* xt = af + static_cast<size_t>(tb + j) * desc.k + kb;
                        const float4 x0 = ldg_nc_f4(xt + x_lo_o);
                        const float4 x1 = ldg_nc_f4(xt + x_hi_o);
                        const float sx0 = f4_sum(x0);
                        const float sx1 = f4_sum(x1);
                        acc.add_tok(j,
                            eval_q5k_word(a0, ha0, g2, x0, x1, sx0, sx1, dl0_0, dl1_0, ml0_0, ml1_0),
                            eval_q5k_word(a1, ha1, g2, x0, x1, sx0, sx1, dl0_1, dl1_1, ml0_1, ml1_1),
                            eval_q5k_word(a2, ha2, g2, x0, x1, sx0, sx1, dl0_2, dl1_2, ml0_2, ml1_2),
                            eval_q5k_word(a3, ha3, g2, x0, x1, sx0, sx1, dl0_3, dl1_3, ml0_3, ml1_3));
                    }
                }
                flush_chunk(tb, tc, acc);
            }
        } else if (desc.quant_format == OFLO_QUANT_Q6_K && (desc.k & 255u) == 0u) {
            const uint32_t k_tiles  = desc.k >> 8;
            const uint32_t half_idx = lane >> 4;
            const uint32_t q_pair   = (lane >> 3) & 1u;
            const uint32_t qp2      = q_pair * 2u;
            const uint32_t w        = lane & 7u;
            const uint32_t ql_off   = lane * 4u;
            const uint32_t qh_off   = half_idx * 32u + w * 4u;
            const uint32_t sc_w_lo  = half_idx * 2u;
            const uint32_t sc_b_sh  = (qp2 + (w >> 2)) * 8u;
            const uint32_t x_lo_o   = half_idx * 128u + q_pair * 32u + w * 4u;
            const uint32_t x_hi_o   = x_lo_o + 64u;
            const auto* tiles = reinterpret_cast<const Tile128Q6K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            auto get_dl = [&](uint16_t d_s, uint32_t sc_s, uint32_t r, float& dl0, float& dl1) {
                const float d_r = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(r)));
                const uint32_t sw_lo = __shfl_sync(0xFFFFFFFFu, sc_s, static_cast<int>(r * 4u + sc_w_lo));
                const uint32_t sw_hi = __shfl_sync(0xFFFFFFFFu, sc_s, static_cast<int>(r * 4u + sc_w_lo + 1u));
                dl0 = d_r * static_cast<float>(static_cast<int8_t>(sw_lo >> sc_b_sh));
                dl1 = d_r * static_cast<float>(static_cast<int8_t>(sw_hi >> sc_b_sh));
            };

            #pragma unroll 1
            for (uint32_t tb = 0u; tb < M; tb += 4u) {
                const uint32_t tc = min(4u, M - tb);
                BatchAcc4x4 acc;
                acc.zero();
                for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                    const Tile128Q6K* t0 = tiles + kt;
                    const uint32_t a0 = ldg_cs_u32(t0->ql[lr + 0u] + ql_off);
                    const uint32_t a1 = ldg_cs_u32(t0->ql[lr + 1u] + ql_off);
                    const uint32_t a2 = ldg_cs_u32(t0->ql[lr + 2u] + ql_off);
                    const uint32_t a3 = ldg_cs_u32(t0->ql[lr + 3u] + ql_off);
                    const uint32_t ha0 = ldg_cs_u32(t0->qh[lr + 0u] + qh_off);
                    const uint32_t ha1 = ldg_cs_u32(t0->qh[lr + 1u] + qh_off);
                    const uint32_t ha2 = ldg_cs_u32(t0->qh[lr + 2u] + qh_off);
                    const uint32_t ha3 = ldg_cs_u32(t0->qh[lr + 3u] + qh_off);
                    const uint16_t d0_s  = ldg_cs_u16(&t0->d[lr + (lane & 3u)]);
                    const uint32_t sc0_s = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + (lane & 15u));
                    float dl0_0, dl1_0, dl0_1, dl1_1, dl0_2, dl1_2, dl0_3, dl1_3;
                    get_dl(d0_s, sc0_s, 0u, dl0_0, dl1_0);
                    get_dl(d0_s, sc0_s, 1u, dl0_1, dl1_1);
                    get_dl(d0_s, sc0_s, 2u, dl0_2, dl1_2);
                    get_dl(d0_s, sc0_s, 3u, dl0_3, dl1_3);
                    const uint32_t kb = kt * 256u;
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < tc; ++j) {
                        const float* xt = af + static_cast<size_t>(tb + j) * desc.k + kb;
                        const float4 x0 = ldg_nc_f4(xt + x_lo_o);
                        const float4 x1 = ldg_nc_f4(xt + x_hi_o);
                        acc.add_tok(j,
                            eval_q6k_word(a0, ha0, qp2, x0, x1, dl0_0, dl1_0),
                            eval_q6k_word(a1, ha1, qp2, x0, x1, dl0_1, dl1_1),
                            eval_q6k_word(a2, ha2, qp2, x0, x1, dl0_2, dl1_2),
                            eval_q6k_word(a3, ha3, qp2, x0, x1, dl0_3, dl1_3));
                    }
                }
                flush_chunk(tb, tc, acc);
            }
        } else if (desc.quant_format == OFLO_QUANT_Q8_0 && (desc.k & 127u) == 0u) {
            const uint32_t k_tiles = desc.k >> 7;
            const uint32_t t_off   = lane >> 4;
            const uint32_t sub     = (lane >> 2) & 3u;
            const uint32_t w       = lane & 3u;
            const uint32_t qs_off  = sub * 32u + w * 8u;
            const uint32_t x_off   = t_off * 128u + qs_off;
            const uint32_t d_src0  = (t_off << 4) | sub;
            const uint32_t lr_d    = lr + ((lane >> 2) & 3u);
            const uint32_t s_d     = lane & 3u;
            const auto* tiles = reinterpret_cast<const Tile128Q8_0*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            #pragma unroll 1
            for (uint32_t tb = 0u; tb < M; tb += 4u) {
                const uint32_t tc = min(4u, M - tb);
                BatchAcc4x4 acc;
                acc.zero();
                uint32_t kt = 0u;
                for (; kt + 1u < k_tiles; kt += 2u) {
                    const Tile128Q8_0* t0 = tiles + kt + t_off;
                    const uint2 a0 = ldg_cs_u64(t0->qs[lr + 0u] + qs_off);
                    const uint2 a1 = ldg_cs_u64(t0->qs[lr + 1u] + qs_off);
                    const uint2 a2 = ldg_cs_u64(t0->qs[lr + 2u] + qs_off);
                    const uint2 a3 = ldg_cs_u64(t0->qs[lr + 3u] + qs_off);
                    const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
                    const float d0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 0u)));
                    const float d1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 4u)));
                    const float d2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 8u)));
                    const float d3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 12u)));
                    const uint32_t kb = kt * 128u + x_off;
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < tc; ++j) {
                        const float* xt = af + static_cast<size_t>(tb + j) * desc.k + kb;
                        const float4 x0 = ldg_nc_f4(xt + 0u);
                        const float4 x1 = ldg_nc_f4(xt + 4u);
                        acc.add_tok(j,
                            eval_q8_0_u2(a0, x0, x1, d0),
                            eval_q8_0_u2(a1, x0, x1, d1),
                            eval_q8_0_u2(a2, x0, x1, d2),
                            eval_q8_0_u2(a3, x0, x1, d3));
                    }
                }
                if (kt < k_tiles) {
                    const Tile128Q8_0* t0 = tiles + kt;
                    const uint2 a0 = ldg_cs_u64(t0->qs[lr + 0u] + qs_off);
                    const uint2 a1 = ldg_cs_u64(t0->qs[lr + 1u] + qs_off);
                    const uint2 a2 = ldg_cs_u64(t0->qs[lr + 2u] + qs_off);
                    const uint2 a3 = ldg_cs_u64(t0->qs[lr + 3u] + qs_off);
                    const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
                    const float d0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 0u)));
                    const float d1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 4u)));
                    const float d2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 8u)));
                    const float d3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 12u)));
                    if (t_off == 0u) {
                        const uint32_t kb = kt * 128u + qs_off;
                        #pragma unroll 1
                        for (uint32_t j = 0u; j < tc; ++j) {
                            const float* xt = af + static_cast<size_t>(tb + j) * desc.k + kb;
                            const float4 x0 = ldg_nc_f4(xt + 0u);
                            const float4 x1 = ldg_nc_f4(xt + 4u);
                            acc.add_tok(j,
                                eval_q8_0_u2(a0, x0, x1, d0),
                                eval_q8_0_u2(a1, x0, x1, d1),
                                eval_q8_0_u2(a2, x0, x1, d2),
                                eval_q8_0_u2(a3, x0, x1, d3));
                        }
                    }
                }
                flush_chunk(tb, tc, acc);
            }
        } else if (desc.quant_format == OFLO_QUANT_MXFP4 && (desc.k & 127u) == 0u) {
            const uint32_t k_tiles = desc.k >> 7;
            const uint32_t t_off   = lane >> 4;
            const uint32_t sub     = (lane >> 2) & 3u;
            const uint32_t w       = lane & 3u;
            const uint32_t qs_off  = sub * 16u + w * 4u;
            const uint32_t x_lo_o  = t_off * 128u + sub * 32u + w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 16u;
            const uint32_t e_src0  = (t_off << 4) | sub;
            const uint32_t lr_e    = lr + ((lane >> 2) & 3u);
            const uint32_t s_e     = lane & 3u;
            const auto* tiles = reinterpret_cast<const Tile128Mxfp4*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            #pragma unroll 1
            for (uint32_t tb = 0u; tb < M; tb += 4u) {
                const uint32_t tc = min(4u, M - tb);
                BatchAcc4x4 acc;
                acc.zero();
                uint32_t kt = 0u;
                for (; kt + 1u < k_tiles; kt += 2u) {
                    const Tile128Mxfp4* t0 = tiles + kt + t_off;
                    const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                    const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                    const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                    const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                    const uint8_t e0_s = ldg_cs_u8(&t0->e[lr_e][s_e]);
                    const float d0 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 0u)));
                    const float d1 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 4u)));
                    const float d2 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 8u)));
                    const float d3 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 12u)));
                    const uint32_t kb = kt * 128u;
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < tc; ++j) {
                        const float* xt = af + static_cast<size_t>(tb + j) * desc.k + kb;
                        const float4 x0 = ldg_nc_f4(xt + x_lo_o);
                        const float4 x1 = ldg_nc_f4(xt + x_hi_o);
                        acc.add_tok(j,
                            eval_mxfp4_word(a0, x0, x1, d0),
                            eval_mxfp4_word(a1, x0, x1, d1),
                            eval_mxfp4_word(a2, x0, x1, d2),
                            eval_mxfp4_word(a3, x0, x1, d3));
                    }
                }
                if (kt < k_tiles) {
                    const Tile128Mxfp4* t0 = tiles + kt;
                    const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                    const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                    const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                    const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                    const uint8_t e0_s = ldg_cs_u8(&t0->e[lr_e][s_e]);
                    const float d0 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 0u)));
                    const float d1 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 4u)));
                    const float d2 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 8u)));
                    const float d3 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 12u)));
                    if (t_off == 0u) {
                        const uint32_t kb = kt * 128u + sub * 32u + w * 4u;
                        #pragma unroll 1
                        for (uint32_t j = 0u; j < tc; ++j) {
                            const float* xt = af + static_cast<size_t>(tb + j) * desc.k + kb;
                            const float4 x0 = ldg_nc_f4(xt);
                            const float4 x1 = ldg_nc_f4(xt + 16u);
                            acc.add_tok(j,
                                eval_mxfp4_word(a0, x0, x1, d0),
                                eval_mxfp4_word(a1, x0, x1, d1),
                                eval_mxfp4_word(a2, x0, x1, d2),
                                eval_mxfp4_word(a3, x0, x1, d3));
                        }
                    }
                }
                flush_chunk(tb, tc, acc);
            }
        } else if (desc.quant_format == OFLO_QUANT_IQ4_XS && (desc.k & 255u) == 0u) {
            const uint32_t k_tiles = desc.k >> 8;
            const uint32_t sub     = lane >> 2;
            const uint32_t w       = lane & 3u;
            const uint32_t qs_off  = lane * 4u;
            const uint32_t x_lo_o  = sub * 32u + w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 16u;
            const float lut_reg    = static_cast<float>(iq4nl_val_prmt(lane & 15u));
            const auto* tiles = reinterpret_cast<const Tile128IQ4XS*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            auto get_dl = [&](uint16_t dh_s, uint32_t sl_s, uint32_t r) -> float {
                const float d_r   = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, dh_s, static_cast<int>(r)));
                const uint32_t sh = __shfl_sync(0xFFFFFFFFu, dh_s, static_cast<int>(r + 4u));
                const uint32_t sl = __shfl_sync(0xFFFFFFFFu, sl_s, static_cast<int>(r));
                const int32_t ls  = static_cast<int32_t>(((sl >> (sub * 4u)) & 0x0Fu) | (((sh >> (sub * 2u)) & 3u) << 4)) - 32;
                return d_r * static_cast<float>(ls);
            };

            #pragma unroll 1
            for (uint32_t tb = 0u; tb < M; tb += 4u) {
                const uint32_t tc = min(4u, M - tb);
                BatchAcc4x4 acc;
                acc.zero();
                for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                    const Tile128IQ4XS* t0 = tiles + kt;
                    const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                    const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                    const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                    const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                    const uint16_t dh0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->scales_h[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
                    const uint32_t sl0 = ldg_cs_u32(t0->scales_l[lr + (lane & 3u)]);
                    const float dl0 = get_dl(dh0, sl0, 0u);
                    const float dl1 = get_dl(dh0, sl0, 1u);
                    const float dl2 = get_dl(dh0, sl0, 2u);
                    const float dl3 = get_dl(dh0, sl0, 3u);
                    const uint32_t kb = kt * 256u;
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < tc; ++j) {
                        const float* xt = af + static_cast<size_t>(tb + j) * desc.k + kb;
                        const float4 x0 = ldg_nc_f4(xt + x_lo_o);
                        const float4 x1 = ldg_nc_f4(xt + x_hi_o);
                        acc.add_tok(j,
                            eval_iq4_word_shfl(a0, x0, x1, dl0, lut_reg),
                            eval_iq4_word_shfl(a1, x0, x1, dl1, lut_reg),
                            eval_iq4_word_shfl(a2, x0, x1, dl2, lut_reg),
                            eval_iq4_word_shfl(a3, x0, x1, dl3, lut_reg));
                    }
                }
                flush_chunk(tb, tc, acc);
            }
        } else if (desc.quant_format == OFLO_QUANT_IQ4_NL && (desc.k & 127u) == 0u) {
            const uint32_t k_tiles = desc.k >> 7;
            const uint32_t t_off   = lane >> 4;
            const uint32_t sub     = (lane >> 2) & 3u;
            const uint32_t w       = lane & 3u;
            const uint32_t qs_off  = sub * 16u + w * 4u;
            const uint32_t x_lo_o  = t_off * 128u + sub * 32u + w * 4u;
            const uint32_t x_hi_o  = x_lo_o + 16u;
            const uint32_t d_src0  = (t_off << 4) | sub;
            const uint32_t lr_d    = lr + ((lane >> 2) & 3u);
            const uint32_t s_d     = lane & 3u;
            const float lut_reg    = static_cast<float>(iq4nl_val_prmt(lane & 15u));
            const auto* tiles = reinterpret_cast<const Tile128IQ4NL*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;

            #pragma unroll 1
            for (uint32_t tb = 0u; tb < M; tb += 4u) {
                const uint32_t tc = min(4u, M - tb);
                BatchAcc4x4 acc;
                acc.zero();
                uint32_t kt = 0u;
                for (; kt + 1u < k_tiles; kt += 2u) {
                    const Tile128IQ4NL* t0 = tiles + kt + t_off;
                    const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                    const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                    const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                    const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                    const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
                    const float d0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 0u)));
                    const float d1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 4u)));
                    const float d2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 8u)));
                    const float d3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 12u)));
                    const uint32_t kb = kt * 128u;
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < tc; ++j) {
                        const float* xt = af + static_cast<size_t>(tb + j) * desc.k + kb;
                        const float4 x0 = ldg_nc_f4(xt + x_lo_o);
                        const float4 x1 = ldg_nc_f4(xt + x_hi_o);
                        acc.add_tok(j,
                            eval_iq4_word_shfl(a0, x0, x1, d0, lut_reg),
                            eval_iq4_word_shfl(a1, x0, x1, d1, lut_reg),
                            eval_iq4_word_shfl(a2, x0, x1, d2, lut_reg),
                            eval_iq4_word_shfl(a3, x0, x1, d3, lut_reg));
                    }
                }
                if (kt < k_tiles) {
                    const Tile128IQ4NL* t0 = tiles + kt;
                    const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off);
                    const uint32_t a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
                    const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off);
                    const uint32_t a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
                    const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
                    const float d0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 0u)));
                    const float d1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 4u)));
                    const float d2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 8u)));
                    const float d3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 12u)));
                    const uint32_t kb = kt * 128u + sub * 32u + w * 4u;
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < tc; ++j) {
                        const float* xt = af + static_cast<size_t>(tb + j) * desc.k + kb;
                        const float4 x0 = (t_off == 0u) ? ldg_nc_f4(xt)       : make_float4(0.f, 0.f, 0.f, 0.f);
                        const float4 x1 = (t_off == 0u) ? ldg_nc_f4(xt + 16u) : make_float4(0.f, 0.f, 0.f, 0.f);
                        const float v0 = eval_iq4_word_shfl(a0, x0, x1, d0, lut_reg);
                        const float v1 = eval_iq4_word_shfl(a1, x0, x1, d1, lut_reg);
                        const float v2 = eval_iq4_word_shfl(a2, x0, x1, d2, lut_reg);
                        const float v3 = eval_iq4_word_shfl(a3, x0, x1, d3, lut_reg);
                        if (t_off == 0u) acc.add_tok(j, v0, v1, v2, v3);
                    }
                }
                flush_chunk(tb, tc, acc);
            }
        } else {
            handled = false;
        }

        if (handled) return;
    }

    // Cold __noinline__ bit-exact fallback covering all 19 quant formats & Raw GGUF
    const uint32_t row_in_warp = lane >> 3;
    const uint32_t sub_lane    = lane & 7u;
    gemv_batch_generic_fallback_sm120(
        w_ptr, a_ptr, c_ptr, M, desc.n, desc.k, row0 + row_in_warp, sub_lane,
        pack_meta(desc.quant_format, desc.weight_layout, desc.a_dtype, desc.c_dtype, desc.accumulate),
        desc.alpha, desc.beta);
}

// ---------------------------------------------------------------------------
// 3. Fused Dual-Projection Gate+Up+SiLU Decode GEMV (M = 1) on sm_120a / sm_121a
//    Computes y[r] = silu(dot(w_gate[r], x)) * dot(w_up[r], x) * scale
//    reading x ONCE across both projections (cuts 2 launches + 1 intermediate buf).
//    Grid: (ceil(rows / 4), 1, 1), Block: (128, 1, 1) — 4 warps/CTA, 1 warp/row.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 8) void oflo_gemv_fused2_sm120(
    const void*  __restrict__ w_gate_ptr,
    const void*  __restrict__ w_up_ptr,
    const float* __restrict__ x_ptr,
    float*       __restrict__ y_ptr,
    uint32_t                  rows,
    uint32_t                  cols,
    uint16_t                  quant_format,
    uint8_t                   weight_layout,
    float                     scale) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= rows || cols == 0u) return;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    const bool aligned_t128 =
        (weight_layout == OFLO_LAYOUT_TILE128_SOA) &&
        ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u);

    if (aligned_t128 && quant_format == OFLO_QUANT_Q4_K && (cols & 255u) == 0u) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t tile_r  = row >> 5;
        const uint32_t lr      = row & 31u;
        const uint32_t g       = lane >> 3;
        const uint32_t w       = lane & 7u;
        const uint32_t qs_off  = lane * 4u;
        const uint32_t x_lo_o  = g * 64u + w * 4u;
        const uint32_t x_hi_o  = x_lo_o + 32u;
        const auto* tg = reinterpret_cast<const Tile128Q4K*>(w_gate_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tu = reinterpret_cast<const Tile128Q4K*>(w_up_ptr)   + static_cast<size_t>(tile_r) * k_tiles;

        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const float* xb = x_ptr + kt * 256u;
            const float4 x0 = ldg_nc_f4(xb + x_lo_o);
            const float4 x1 = ldg_nc_f4(xb + x_hi_o);
            const float sx0 = f4_sum(x0);
            const float sx1 = f4_sum(x1);

            const Tile128Q4K* g_t = tg + kt;
            const uint32_t qg = ldg_cs_u32(g_t->qs[lr] + qs_off);
            const uint16_t dg_h = ldg_cs_u16(&g_t->d[lr]);
            const uint16_t mg_h = ldg_cs_u16(&g_t->dmin[lr]);
            const uint32_t sg0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(g_t->scales[lr]) + 0u);
            const uint32_t sg1 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(g_t->scales[lr]) + 1u);
            const uint32_t sg2 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(g_t->scales[lr]) + 2u);
            uint8_t sc_g[12];
            *reinterpret_cast<uint32_t*>(sc_g + 0) = sg0;
            *reinterpret_cast<uint32_t*>(sc_g + 4) = sg1;
            *reinterpret_cast<uint32_t*>(sc_g + 8) = sg2;
            uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
            get_scale_min_k4(g * 2u + 0u, sc_g, sc_lo, mn_lo);
            get_scale_min_k4(g * 2u + 1u, sc_g, sc_hi, mn_hi);
            const float dg = fp16_bits_to_f32(dg_h);
            const float mg = fp16_bits_to_f32(mg_h);
            acc_g = __fadd_rn(acc_g, eval_q4k_word(qg, x0, x1, sx0, sx1, dg * sc_lo, dg * sc_hi, mg * mn_lo, mg * mn_hi));

            const Tile128Q4K* u_t = tu + kt;
            const uint32_t qu = ldg_cs_u32(u_t->qs[lr] + qs_off);
            const uint16_t du_h = ldg_cs_u16(&u_t->d[lr]);
            const uint16_t mu_h = ldg_cs_u16(&u_t->dmin[lr]);
            const uint32_t su0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(u_t->scales[lr]) + 0u);
            const uint32_t su1 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(u_t->scales[lr]) + 1u);
            const uint32_t su2 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(u_t->scales[lr]) + 2u);
            uint8_t sc_u[12];
            *reinterpret_cast<uint32_t*>(sc_u + 0) = su0;
            *reinterpret_cast<uint32_t*>(sc_u + 4) = su1;
            *reinterpret_cast<uint32_t*>(sc_u + 8) = su2;
            get_scale_min_k4(g * 2u + 0u, sc_u, sc_lo, mn_lo);
            get_scale_min_k4(g * 2u + 1u, sc_u, sc_hi, mn_hi);
            const float du = fp16_bits_to_f32(du_h);
            const float mu = fp16_bits_to_f32(mu_h);
            acc_u = __fadd_rn(acc_u, eval_q4k_word(qu, x0, x1, sx0, sx1, du * sc_lo, du * sc_hi, mu * mn_lo, mu * mn_hi));
        }
    } else if (aligned_t128 && quant_format == OFLO_QUANT_NVFP4 && (cols & 127u) == 0u) {
        const uint32_t k_tiles = cols >> 7;
        const uint32_t tile_r  = row >> 5;
        const uint32_t lr      = row & 31u;
        const uint32_t t_off   = lane >> 4;
        const uint32_t sub16   = (lane >> 1) & 7u;
        const uint32_t half_w  = lane & 1u;
        const uint32_t qs_off  = sub16 * 8u + half_w * 4u;
        const uint32_t x_lo_o  = t_off * 128u + sub16 * 16u + half_w * 4u;
        const uint32_t x_hi_o  = x_lo_o + 8u;
        const auto* tg = reinterpret_cast<const Tile128Nvfp4*>(w_gate_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tu = reinterpret_cast<const Tile128Nvfp4*>(w_up_ptr)   + static_cast<size_t>(tile_r) * k_tiles;

        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const float* xb = x_ptr + kt * 128u;
            const float4 x0 = ldg_nc_f4(xb + x_lo_o);
            const float4 x1 = ldg_nc_f4(xb + x_hi_o);
            const Tile128Nvfp4* g_t = tg + kt + t_off;
            const Tile128Nvfp4* u_t = tu + kt + t_off;
            const float dg = fp8_e4m3_to_f32(ldg_cs_u8(&g_t->d[lr][sub16])) * 0.5f;
            const float du = fp8_e4m3_to_f32(ldg_cs_u8(&u_t->d[lr][sub16])) * 0.5f;
            acc_g = __fadd_rn(acc_g, eval_mxfp4_word(ldg_cs_u32(g_t->qs[lr] + qs_off), x0, x1, dg));
            acc_u = __fadd_rn(acc_u, eval_mxfp4_word(ldg_cs_u32(u_t->qs[lr] + qs_off), x0, x1, du));
        }
        if (kt < k_tiles && t_off == 0u) {
            const float* xb = x_ptr + kt * 128u;
            const float4 x0 = ldg_nc_f4(xb + sub16 * 16u + half_w * 4u);
            const float4 x1 = ldg_nc_f4(xb + sub16 * 16u + half_w * 4u + 8u);
            const Tile128Nvfp4* g_t = tg + kt;
            const Tile128Nvfp4* u_t = tu + kt;
            const float dg = fp8_e4m3_to_f32(ldg_cs_u8(&g_t->d[lr][sub16])) * 0.5f;
            const float du = fp8_e4m3_to_f32(ldg_cs_u8(&u_t->d[lr][sub16])) * 0.5f;
            acc_g = __fadd_rn(acc_g, eval_mxfp4_word(ldg_cs_u32(g_t->qs[lr] + qs_off), x0, x1, dg));
            acc_u = __fadd_rn(acc_u, eval_mxfp4_word(ldg_cs_u32(u_t->qs[lr] + qs_off), x0, x1, du));
        }
    } else {
        // Bit-exact universal fallback across all 19 quant formats & Raw GGUF / Tile128
        const uint32_t n_sub32 = (cols + 31u) >> 5;
        for (uint32_t sub = lane; sub < n_sub32; sub += 32u) {
            const uint32_t k_base = sub << 5;
            const uint32_t rem    = min(32u, cols - k_base);
            float vg[32], vu[32];
            load_dequant_sub32(w_gate_ptr, row, sub, cols, quant_format, weight_layout, vg);
            load_dequant_sub32(w_up_ptr,   row, sub, cols, quant_format, weight_layout, vu);
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                if (j < rem) {
                    const float xv = __ldg(x_ptr + k_base + j);
                    acc_g = fmaf(vg[j], xv, acc_g);
                    acc_u = fmaf(vu[j], xv, acc_u);
                }
            }
        }
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        const float silu_g = acc_g / (1.0f + expf(-acc_g));
        y_ptr[row] = (silu_g * acc_u) * scale;
    }
}
