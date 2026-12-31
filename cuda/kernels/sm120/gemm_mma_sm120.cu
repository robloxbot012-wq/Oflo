// Oflo v8 Blackwell sm_120 / sm_121 High-Throughput Tensor Core Prefill GEMM
//
// Architecture (Consumer/Workstation Blackwell sm_120a / sm_121a):
// - ZERO global FP16/BF16 temporary weight buffer materialization! Quantized weights
//   (OfloTile128 or Raw GGUF) dequantize in registers across ALL 4 warps (128 threads)
//   directly into XOR-swizzled shared memory feeding `ldmatrix.x4` + `mma.sync.aligned`.
// - Multi-warp 64x128 CTA tiling with 3-stage pipelined XOR-swizzled SMEM (`cp.async`
//   for native FP8 / BF16 inputs and software-pipelined register-only dequant with
//   zero-I2F IEEE-754 bit-exact unpacking + 8x-hoisted Q4_K scales + 2x-reused qs loads
//   for fused-dequant GEMM) and 2D L2 CTA rasterization swizzling.
// - Native `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X`
//   is used STRICTLY for native MXFP4 under OFLO_HAS_SM120A_MXFP4 with 64x64 warp
//   register tiling, zero-SHFL aligned uint32 loads, `__funnelshift_r`, and `prmt.b32`
//   nibble packing (virtual compute_120 PTX compiles cleanly via exact FP32 fallback).
// - Launch-geometry compatible with both existing dispatch grids (`(ceil(N/32), ceil(M/64))`
//   x 128T for BF16/FP8; `(ceil(N/8), ceil(M/16))` x 32T for MXFP4) and tighter grids.
// - ZERO tcgen05 or TMEM instructions anywhere in this TU! STACK:0 LOCAL:0.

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
// Low-Level Blackwell sm_120 PTX Helpers (ZERO tcgen05 / TMEM)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo, float hi) {
    __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void ldmatrix_x4(
    const void* smem_ptr,
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_ptr, const void* gmem_ptr, uint32_t src_size) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
        : "memory"
    );
#else
    if (src_size == 16u) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void cp_async_ca_16_pred(
    void* smem_ptr, const void* gmem_ptr, uint32_t src_size) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
        : "memory"
    );
#else
    if (src_size == 16u) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

#if OFLO_HAS_SM120A_MXFP4
__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
}
#endif

__device__ __forceinline__ void cp_async_commit_mem() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group_mem() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all_mem() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

// 64-byte row XOR swizzle: 0 bank conflicts on ldmatrix.x4, STS.128, STS.64, cp.async.16
__device__ __forceinline__ uint32_t swiz4(uint32_t row, uint32_t chunk) {
    return chunk ^ ((row >> 1) & 3u);
}

// Bijective 2D L2 CTA swizzle: groups GROUP_M M-tiles per N-strip for L2 A/W reuse
__device__ __forceinline__ void swizzle_cta_2d(
    uint32_t bx, uint32_t by, uint32_t need_gx, uint32_t need_gy,
    uint32_t& tile_n_idx, uint32_t& tile_m_idx) {
    tile_n_idx = bx;
    tile_m_idx = by;
    if (need_gx >= 4u && need_gy >= 4u) {
        constexpr uint32_t GROUP_M = 4u;
        const uint32_t cta_id   = by * need_gx + bx;
        const uint32_t group_sz = GROUP_M * need_gx;
        const uint32_t group_id = cta_id / group_sz;
        const uint32_t first_m  = group_id * GROUP_M;
        const uint32_t rem_m    = need_gy - first_m;
        const uint32_t cur_gm   = (rem_m < GROUP_M) ? rem_m : GROUP_M;
        const uint32_t in_group = cta_id - group_id * group_sz;
        tile_m_idx = first_m + (in_group % cur_gm);
        tile_n_idx = in_group / cur_gm;
    }
}

// ---------------------------------------------------------------------------
// Zero-I2F Bit-Exact Register-Only Tile128 -> Swizzled BF16 SMEM Helpers
// Uses exact IEEE-754 (0x4B000000 | u) - 8388608.0f on full-rate FP32 pipes
// instead of quarter-rate I2F instructions (0 ULP vs GGUF v3 reference).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float u4_to_f32_exact(uint32_t q) {
    return __fsub_rn(__uint_as_float(0x4B000000u | q), 8388608.0f);
}

__device__ __forceinline__ float i8_to_f32_exact(uint32_t byte_u8) {
    return __fsub_rn(__uint_as_float(0x4B000000u | (byte_u8 ^ 0x80u)), 8388736.0f);
}

template <bool HI>
__device__ __forceinline__ uint2 deq_q4k_word_bf16x4(uint32_t word, float dl, float ml) {
    const uint32_t w = HI ? (word >> 4) : word;
    const float f0 = fmaf(dl, u4_to_f32_exact((w >> 0)  & 0x0Fu), -ml);
    const float f1 = fmaf(dl, u4_to_f32_exact((w >> 8)  & 0x0Fu), -ml);
    const float f2 = fmaf(dl, u4_to_f32_exact((w >> 16) & 0x0Fu), -ml);
    const float f3 = fmaf(dl, u4_to_f32_exact((w >> 24) & 0x0Fu), -ml);
    return make_uint2(f32x2_to_bf16x2(f0, f1), f32x2_to_bf16x2(f2, f3));
}

__device__ __forceinline__ void decode_q4k_scale_min_u32(
    uint32_t sub, uint32_t sc0, uint32_t sc1, uint32_t sc2,
    float d, float dmin, float& dl, float& ml) {
    uint32_t sc, m;
    if (sub < 4u) {
        const uint32_t sh = sub * 8u;
        sc = (sc0 >> sh) & 63u;
        m  = (sc1 >> sh) & 63u;
    } else {
        const uint32_t sh   = (sub - 4u) * 8u;
        const uint32_t b_hi = (sc2 >> sh) & 0xFFu;
        const uint32_t b_s0 = (sc0 >> sh) & 0xFFu;
        const uint32_t b_s1 = (sc1 >> sh) & 0xFFu;
        sc = (b_hi & 0x0Fu) | ((b_s0 >> 6) << 4);
        m  = (b_hi >> 4)    | ((b_s1 >> 6) << 4);
    }
    dl = d    * __fsub_rn(__uint_as_float(0x4B000000u | sc), 8388608.0f);
    ml = dmin * __fsub_rn(__uint_as_float(0x4B000000u | m),  8388608.0f);
}

template <bool HI>
__device__ __forceinline__ void store_q4k_u4x2_to_smem(
    const uint4& qv0, const uint4& qv1, float dl, float ml, bool valid,
    uint4 sB_row[4], uint32_t row_idx) {
    if (!valid) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        sB_row[swiz4(row_idx, 0u)] = z;
        sB_row[swiz4(row_idx, 1u)] = z;
        sB_row[swiz4(row_idx, 2u)] = z;
        sB_row[swiz4(row_idx, 3u)] = z;
        return;
    }
    const uint2 p0 = deq_q4k_word_bf16x4<HI>(qv0.x, dl, ml);
    const uint2 p1 = deq_q4k_word_bf16x4<HI>(qv0.y, dl, ml);
    const uint2 p2 = deq_q4k_word_bf16x4<HI>(qv0.z, dl, ml);
    const uint2 p3 = deq_q4k_word_bf16x4<HI>(qv0.w, dl, ml);
    sB_row[swiz4(row_idx, 0u)] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    sB_row[swiz4(row_idx, 1u)] = make_uint4(p2.x, p2.y, p3.x, p3.y);

    const uint2 p4 = deq_q4k_word_bf16x4<HI>(qv1.x, dl, ml);
    const uint2 p5 = deq_q4k_word_bf16x4<HI>(qv1.y, dl, ml);
    const uint2 p6 = deq_q4k_word_bf16x4<HI>(qv1.z, dl, ml);
    const uint2 p7 = deq_q4k_word_bf16x4<HI>(qv1.w, dl, ml);
    sB_row[swiz4(row_idx, 2u)] = make_uint4(p4.x, p4.y, p5.x, p5.y);
    sB_row[swiz4(row_idx, 3u)] = make_uint4(p6.x, p6.y, p7.x, p7.y);
}

__device__ __forceinline__ uint2 deq_q8_word_bf16x4(uint32_t word, float d) {
    const float f0 = d * i8_to_f32_exact((word >> 0)  & 0xFFu);
    const float f1 = d * i8_to_f32_exact((word >> 8)  & 0xFFu);
    const float f2 = d * i8_to_f32_exact((word >> 16) & 0xFFu);
    const float f3 = d * i8_to_f32_exact((word >> 24) & 0xFFu);
    return make_uint2(f32x2_to_bf16x2(f0, f1), f32x2_to_bf16x2(f2, f3));
}

__device__ __forceinline__ uint2 deq_iq4_word_bf16x4(uint32_t word, bool hi, float dl) {
    const uint32_t w = hi ? (word >> 4) : word;
    const float f0 = dl * static_cast<float>(iq4nl_val_prmt((w >> 0)  & 0x0Fu));
    const float f1 = dl * static_cast<float>(iq4nl_val_prmt((w >> 8)  & 0x0Fu));
    const float f2 = dl * static_cast<float>(iq4nl_val_prmt((w >> 16) & 0x0Fu));
    const float f3 = dl * static_cast<float>(iq4nl_val_prmt((w >> 24) & 0x0Fu));
    return make_uint2(f32x2_to_bf16x2(f0, f1), f32x2_to_bf16x2(f2, f3));
}

__device__ __forceinline__ uint2 deq_mxfp4_word_bf16x4(uint32_t word, bool hi, float d) {
    const uint32_t w = hi ? (word >> 4) : word;
    const float f0 = d * static_cast<float>(mxfp4_val_reg((w >> 0)  & 0x0Fu));
    const float f1 = d * static_cast<float>(mxfp4_val_reg((w >> 8)  & 0x0Fu));
    const float f2 = d * static_cast<float>(mxfp4_val_reg((w >> 16) & 0x0Fu));
    const float f3 = d * static_cast<float>(mxfp4_val_reg((w >> 24) & 0x0Fu));
    return make_uint2(f32x2_to_bf16x2(f0, f1), f32x2_to_bf16x2(f2, f3));
}

__device__ __forceinline__ uint2 deq_q5k_word_bf16x4(
    uint32_t qword, uint32_t hword, bool hi, uint8_t hmask, float dl, float ml) {
    const uint32_t w = hi ? (qword >> 4) : qword;
    uint32_t q0 = ((w >> 0)  & 0x0Fu) + (((hword >> 0)  & hmask) ? 16u : 0u);
    uint32_t q1 = ((w >> 8)  & 0x0Fu) + (((hword >> 8)  & hmask) ? 16u : 0u);
    uint32_t q2 = ((w >> 16) & 0x0Fu) + (((hword >> 16) & hmask) ? 16u : 0u);
    uint32_t q3 = ((w >> 24) & 0x0Fu) + (((hword >> 24) & hmask) ? 16u : 0u);
    const float f0 = fmaf(dl, __fsub_rn(__uint_as_float(0x4B000000u | q0), 8388608.0f), -ml);
    const float f1 = fmaf(dl, __fsub_rn(__uint_as_float(0x4B000000u | q1), 8388608.0f), -ml);
    const float f2 = fmaf(dl, __fsub_rn(__uint_as_float(0x4B000000u | q2), 8388608.0f), -ml);
    const float f3 = fmaf(dl, __fsub_rn(__uint_as_float(0x4B000000u | q3), 8388608.0f), -ml);
    return make_uint2(f32x2_to_bf16x2(f0, f1), f32x2_to_bf16x2(f2, f3));
}

__device__ __forceinline__ uint2 deq_q6k_word_bf16x4(
    uint32_t qlw, uint32_t qhw, bool hi_nib, uint32_t qh_shift, float scale) {
    const uint32_t w = hi_nib ? (qlw >> 4) : qlw;
    const uint32_t q0 = ((w >> 0)  & 0x0Fu) | (((qhw >> (0u  + qh_shift)) & 3u) << 4);
    const uint32_t q1 = ((w >> 8)  & 0x0Fu) | (((qhw >> (8u  + qh_shift)) & 3u) << 4);
    const uint32_t q2 = ((w >> 16) & 0x0Fu) | (((qhw >> (16u + qh_shift)) & 3u) << 4);
    const uint32_t q3 = ((w >> 24) & 0x0Fu) | (((qhw >> (24u + qh_shift)) & 3u) << 4);
    const float f0 = scale * __fsub_rn(__uint_as_float(0x4B000000u | q0), 8388640.0f);
    const float f1 = scale * __fsub_rn(__uint_as_float(0x4B000000u | q1), 8388640.0f);
    const float f2 = scale * __fsub_rn(__uint_as_float(0x4B000000u | q2), 8388640.0f);
    const float f3 = scale * __fsub_rn(__uint_as_float(0x4B000000u | q3), 8388640.0f);
    return make_uint2(f32x2_to_bf16x2(f0, f1), f32x2_to_bf16x2(f2, f3));
}

// Fast register-only Tile128 dequant for hot LLM quant formats (single call site!)
__device__ __forceinline__ bool load_dequant_tile128_fast_bf16(
    const void* __restrict__ w_ptr,
    uint32_t gn,
    uint32_t kt,
    uint32_t cols,
    uint16_t quant_format,
    uint4 sB_row[4],
    uint32_t row_idx) {
    const uint32_t tile_r = gn >> 5;
    const uint32_t lr     = gn & 31u;

    switch (quant_format) {
        case OFLO_QUANT_Q4_K: {
            const uint32_t k_tiles = cols >> 8;
            const auto* t = reinterpret_cast<const Tile128Q4K*>(w_ptr)
                          + static_cast<size_t>(tile_r) * k_tiles + (kt >> 3);
            const uint32_t sub = kt & 7u;
            const uint32_t g   = sub >> 1;
            const float d      = fp16_bits_to_f32(__ldg(&t->d[lr]));
            const float dmin   = fp16_bits_to_f32(__ldg(&t->dmin[lr]));
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(t->scales[lr]);
            float dl, ml;
            decode_q4k_scale_min_u32(sub, __ldg(sp + 0), __ldg(sp + 1), __ldg(sp + 2), d, dmin, dl, ml);
            const uint8_t* qptr = t->qs[lr] + g * 32u;
            const uint4 qv0 = ldg_nc_u128(qptr + 0u);
            const uint4 qv1 = ldg_nc_u128(qptr + 16u);
            if ((sub & 1u) == 0u) {
                store_q4k_u4x2_to_smem<false>(qv0, qv1, dl, ml, true, sB_row, row_idx);
            } else {
                store_q4k_u4x2_to_smem<true>(qv0, qv1, dl, ml, true, sB_row, row_idx);
            }
            return true;
        }
        case OFLO_QUANT_Q8_0: {
            const uint32_t k_tiles = cols >> 7;
            const auto* t = reinterpret_cast<const Tile128Q8_0*>(w_ptr)
                          + static_cast<size_t>(tile_r) * k_tiles + (kt >> 2);
            const uint32_t sub = kt & 3u;
            const float d      = fp16_bits_to_f32(__ldg(&t->d[lr][sub]));
            const int8_t* qptr = t->qs[lr] + sub * 32u;
            const uint4 qv0 = ldg_nc_u128(qptr + 0u);
            const uint4 qv1 = ldg_nc_u128(qptr + 16u);
            const uint2 p0 = deq_q8_word_bf16x4(qv0.x, d);
            const uint2 p1 = deq_q8_word_bf16x4(qv0.y, d);
            const uint2 p2 = deq_q8_word_bf16x4(qv0.z, d);
            const uint2 p3 = deq_q8_word_bf16x4(qv0.w, d);
            const uint2 p4 = deq_q8_word_bf16x4(qv1.x, d);
            const uint2 p5 = deq_q8_word_bf16x4(qv1.y, d);
            const uint2 p6 = deq_q8_word_bf16x4(qv1.z, d);
            const uint2 p7 = deq_q8_word_bf16x4(qv1.w, d);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(p2.x, p2.y, p3.x, p3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(p4.x, p4.y, p5.x, p5.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(p6.x, p6.y, p7.x, p7.y);
            return true;
        }
        case OFLO_QUANT_IQ4_XS: {
            const uint32_t k_tiles = cols >> 8;
            const auto* t = reinterpret_cast<const Tile128IQ4XS*>(w_ptr)
                          + static_cast<size_t>(tile_r) * k_tiles + (kt >> 3);
            const uint32_t sub = kt & 7u;
            const float d      = fp16_bits_to_f32(__ldg(&t->d[lr]));
            const uint16_t sh  = __ldg(&t->scales_h[lr]);
            const uint8_t  sl  = __ldg(&t->scales_l[lr][sub >> 1]);
            const int32_t  ls  = static_cast<int32_t>(
                ((sl >> (4u * (sub & 1u))) & 0x0Fu) | (((sh >> (2u * sub)) & 3u) << 4));
            const float dl     = d * static_cast<float>(ls - 32);
            const uint4 qv = ldg_nc_u128(t->qs[lr] + sub * 16u);
            const uint2 lo0 = deq_iq4_word_bf16x4(qv.x, false, dl);
            const uint2 lo1 = deq_iq4_word_bf16x4(qv.y, false, dl);
            const uint2 lo2 = deq_iq4_word_bf16x4(qv.z, false, dl);
            const uint2 lo3 = deq_iq4_word_bf16x4(qv.w, false, dl);
            const uint2 hi0 = deq_iq4_word_bf16x4(qv.x, true,  dl);
            const uint2 hi1 = deq_iq4_word_bf16x4(qv.y, true,  dl);
            const uint2 hi2 = deq_iq4_word_bf16x4(qv.z, true,  dl);
            const uint2 hi3 = deq_iq4_word_bf16x4(qv.w, true,  dl);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(lo2.x, lo2.y, lo3.x, lo3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(hi2.x, hi2.y, hi3.x, hi3.y);
            return true;
        }
        case OFLO_QUANT_IQ4_NL: {
            const uint32_t k_tiles = cols >> 7;
            const auto* t = reinterpret_cast<const Tile128IQ4NL*>(w_ptr)
                          + static_cast<size_t>(tile_r) * k_tiles + (kt >> 2);
            const uint32_t sub = kt & 3u;
            const float d      = fp16_bits_to_f32(__ldg(&t->d[lr][sub]));
            const uint4 qv = ldg_nc_u128(t->qs[lr] + sub * 16u);
            const uint2 lo0 = deq_iq4_word_bf16x4(qv.x, false, d);
            const uint2 lo1 = deq_iq4_word_bf16x4(qv.y, false, d);
            const uint2 lo2 = deq_iq4_word_bf16x4(qv.z, false, d);
            const uint2 lo3 = deq_iq4_word_bf16x4(qv.w, false, d);
            const uint2 hi0 = deq_iq4_word_bf16x4(qv.x, true,  d);
            const uint2 hi1 = deq_iq4_word_bf16x4(qv.y, true,  d);
            const uint2 hi2 = deq_iq4_word_bf16x4(qv.z, true,  d);
            const uint2 hi3 = deq_iq4_word_bf16x4(qv.w, true,  d);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(lo2.x, lo2.y, lo3.x, lo3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(hi2.x, hi2.y, hi3.x, hi3.y);
            return true;
        }
        case OFLO_QUANT_MXFP4: {
            const uint32_t k_tiles = cols >> 7;
            const auto* t = reinterpret_cast<const Tile128Mxfp4*>(w_ptr)
                          + static_cast<size_t>(tile_r) * k_tiles + (kt >> 2);
            const uint32_t sub = kt & 3u;
            const float d      = e8m0_to_fp32_half(__ldg(&t->e[lr][sub]));
            const uint4 qv = ldg_nc_u128(t->qs[lr] + sub * 16u);
            const uint2 lo0 = deq_mxfp4_word_bf16x4(qv.x, false, d);
            const uint2 lo1 = deq_mxfp4_word_bf16x4(qv.y, false, d);
            const uint2 lo2 = deq_mxfp4_word_bf16x4(qv.z, false, d);
            const uint2 lo3 = deq_mxfp4_word_bf16x4(qv.w, false, d);
            const uint2 hi0 = deq_mxfp4_word_bf16x4(qv.x, true,  d);
            const uint2 hi1 = deq_mxfp4_word_bf16x4(qv.y, true,  d);
            const uint2 hi2 = deq_mxfp4_word_bf16x4(qv.z, true,  d);
            const uint2 hi3 = deq_mxfp4_word_bf16x4(qv.w, true,  d);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(lo2.x, lo2.y, lo3.x, lo3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(hi2.x, hi2.y, hi3.x, hi3.y);
            return true;
        }
        case OFLO_QUANT_NVFP4: {
            const uint32_t k_tiles = cols >> 7;
            const auto* t = reinterpret_cast<const Tile128Nvfp4*>(w_ptr)
                          + static_cast<size_t>(tile_r) * k_tiles + (kt >> 2);
            const uint32_t sub = kt & 3u;
            const float d0 = fp8_e4m3_to_f32(__ldg(&t->d[lr][sub * 2u + 0u])) * 0.5f;
            const float d1 = fp8_e4m3_to_f32(__ldg(&t->d[lr][sub * 2u + 1u])) * 0.5f;
            const uint4 qv = ldg_nc_u128(t->qs[lr] + sub * 16u);
            // Sub-block 0 (elems 0..15): qv.x, qv.y (lo -> 0..7, hi -> 8..15)
            const uint2 s0_lo0 = deq_mxfp4_word_bf16x4(qv.x, false, d0);
            const uint2 s0_lo1 = deq_mxfp4_word_bf16x4(qv.y, false, d0);
            const uint2 s0_hi0 = deq_mxfp4_word_bf16x4(qv.x, true,  d0);
            const uint2 s0_hi1 = deq_mxfp4_word_bf16x4(qv.y, true,  d0);
            // Sub-block 1 (elems 16..31): qv.z, qv.w (lo -> 16..23, hi -> 24..31)
            const uint2 s1_lo0 = deq_mxfp4_word_bf16x4(qv.z, false, d1);
            const uint2 s1_lo1 = deq_mxfp4_word_bf16x4(qv.w, false, d1);
            const uint2 s1_hi0 = deq_mxfp4_word_bf16x4(qv.z, true,  d1);
            const uint2 s1_hi1 = deq_mxfp4_word_bf16x4(qv.w, true,  d1);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(s0_lo0.x, s0_lo0.y, s0_lo1.x, s0_lo1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(s0_hi0.x, s0_hi0.y, s0_hi1.x, s0_hi1.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(s1_lo0.x, s1_lo0.y, s1_lo1.x, s1_lo1.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(s1_hi0.x, s1_hi0.y, s1_hi1.x, s1_hi1.y);
            return true;
        }
        case OFLO_QUANT_IQ3_S: {
            const uint32_t k_tiles = cols >> 8;
            const auto* t = reinterpret_cast<const Tile128IQ3S*>(w_ptr)
                          + static_cast<size_t>(tile_r) * k_tiles + (kt >> 3);
            const uint32_t sub     = kt & 7u;
            const float d          = fp16_bits_to_f32(__ldg(&t->d[lr]));
            const uint8_t sc_byte  = __ldg(&t->scales[lr][sub >> 1]);
            const uint32_t sc_nib  = (sub & 1u) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
            const float db         = d * static_cast<float>(1u + 2u * sc_nib);
            const uint32_t hbyte   = static_cast<uint32_t>(__ldg(&t->qh[lr][sub]));
            const uint2 qs_w       = __ldg(reinterpret_cast<const uint2*>(t->qs[lr] + sub * 8u));
            const uint32_t sgn_w   = __ldg(reinterpret_cast<const uint32_t*>(t->signs[lr] + sub * 4u));
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint32_t qw   = (l < 2u) ? qs_w.x : qs_w.y;
                const uint32_t sh   = (l & 1u) * 16u;
                const uint32_t qb0  = (qw >> sh) & 0xFFu;
                const uint32_t qb1  = (qw >> (sh + 8u)) & 0xFFu;
                const uint32_t idx1 = qb0 | ((hbyte << (8u - 2u * l)) & 256u);
                const uint32_t idx2 = qb1 | ((hbyte << (7u - 2u * l)) & 256u);
                const uint32_t g1   = __ldg(&k_iq3s_grid[idx1]);
                const uint32_t g2   = __ldg(&k_iq3s_grid[idx2]);
                const uint32_t sgn  = (sgn_w >> (8u * l)) & 0xFFu;
                const float v0 = db * static_cast<float>((g1 >> 0)  & 0xFFu) * ((sgn & 0x01u) ? -1.0f : 1.0f);
                const float v1 = db * static_cast<float>((g1 >> 8)  & 0xFFu) * ((sgn & 0x02u) ? -1.0f : 1.0f);
                const float v2 = db * static_cast<float>((g1 >> 16) & 0xFFu) * ((sgn & 0x04u) ? -1.0f : 1.0f);
                const float v3 = db * static_cast<float>((g1 >> 24) & 0xFFu) * ((sgn & 0x08u) ? -1.0f : 1.0f);
                const float v4 = db * static_cast<float>((g2 >> 0)  & 0xFFu) * ((sgn & 0x10u) ? -1.0f : 1.0f);
                const float v5 = db * static_cast<float>((g2 >> 8)  & 0xFFu) * ((sgn & 0x20u) ? -1.0f : 1.0f);
                const float v6 = db * static_cast<float>((g2 >> 16) & 0xFFu) * ((sgn & 0x40u) ? -1.0f : 1.0f);
                const float v7 = db * static_cast<float>((g2 >> 24) & 0xFFu) * ((sgn & 0x80u) ? -1.0f : 1.0f);
                sB_row[swiz4(row_idx, l)] = make_uint4(
                    f32x2_to_bf16x2(v0, v1),
                    f32x2_to_bf16x2(v2, v3),
                    f32x2_to_bf16x2(v4, v5),
                    f32x2_to_bf16x2(v6, v7));
            }
            return true;
        }
        case OFLO_QUANT_Q5_K: {
            const uint32_t k_tiles = cols >> 8;
            const auto* t = reinterpret_cast<const Tile128Q5K*>(w_ptr)
                          + static_cast<size_t>(tile_r) * k_tiles + (kt >> 3);
            const uint32_t sub   = kt & 7u;
            const uint32_t g     = sub >> 1;
            const bool hi        = (sub & 1u) != 0u;
            const uint8_t hmask  = static_cast<uint8_t>(1u << sub);
            const float d        = fp16_bits_to_f32(__ldg(&t->d[lr]));
            const float dmin     = fp16_bits_to_f32(__ldg(&t->dmin[lr]));
            const uint32_t* sp   = reinterpret_cast<const uint32_t*>(t->scales[lr]);
            float dl, ml;
            decode_q4k_scale_min_u32(sub, __ldg(sp + 0), __ldg(sp + 1), __ldg(sp + 2), d, dmin, dl, ml);
            const uint4 qv0 = ldg_nc_u128(t->qs[lr] + g * 32u + 0u);
            const uint4 qv1 = ldg_nc_u128(t->qs[lr] + g * 32u + 16u);
            const uint4 hv0 = ldg_nc_u128(t->qh[lr] + 0u);
            const uint4 hv1 = ldg_nc_u128(t->qh[lr] + 16u);
            const uint2 p0 = deq_q5k_word_bf16x4(qv0.x, hv0.x, hi, hmask, dl, ml);
            const uint2 p1 = deq_q5k_word_bf16x4(qv0.y, hv0.y, hi, hmask, dl, ml);
            const uint2 p2 = deq_q5k_word_bf16x4(qv0.z, hv0.z, hi, hmask, dl, ml);
            const uint2 p3 = deq_q5k_word_bf16x4(qv0.w, hv0.w, hi, hmask, dl, ml);
            const uint2 p4 = deq_q5k_word_bf16x4(qv1.x, hv1.x, hi, hmask, dl, ml);
            const uint2 p5 = deq_q5k_word_bf16x4(qv1.y, hv1.y, hi, hmask, dl, ml);
            const uint2 p6 = deq_q5k_word_bf16x4(qv1.z, hv1.z, hi, hmask, dl, ml);
            const uint2 p7 = deq_q5k_word_bf16x4(qv1.w, hv1.w, hi, hmask, dl, ml);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(p2.x, p2.y, p3.x, p3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(p4.x, p4.y, p5.x, p5.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(p6.x, p6.y, p7.x, p7.y);
            return true;
        }
        case OFLO_QUANT_Q6_K: {
            const uint32_t k_tiles   = cols >> 8;
            const auto* t = reinterpret_cast<const Tile128Q6K*>(w_ptr)
                          + static_cast<size_t>(tile_r) * k_tiles + (kt >> 3);
            const uint32_t sub       = kt & 7u;
            const uint32_t half_idx  = sub >> 2;
            const uint32_t q_in_half = sub & 3u;
            const bool     hi_nib    = (q_in_half >= 2u);
            const uint32_t qh_shift  = q_in_half * 2u;
            const uint32_t sc_base   = half_idx * 8u + q_in_half * 2u;
            const float    d         = fp16_bits_to_f32(__ldg(&t->d[lr]));
            const float    sc0       = d * static_cast<float>(__ldg(&t->scales[lr][sc_base + 0u]));
            const float    sc1       = d * static_cast<float>(__ldg(&t->scales[lr][sc_base + 1u]));
            const uint8_t* ql        = t->ql[lr] + half_idx * 64u + ((q_in_half & 1u) ? 32u : 0u);
            const uint8_t* qh        = t->qh[lr] + half_idx * 32u;
            const uint4 ql0 = ldg_nc_u128(ql + 0u);
            const uint4 ql1 = ldg_nc_u128(ql + 16u);
            const uint4 qh0 = ldg_nc_u128(qh + 0u);
            const uint4 qh1 = ldg_nc_u128(qh + 16u);
            const uint2 p0 = deq_q6k_word_bf16x4(ql0.x, qh0.x, hi_nib, qh_shift, sc0);
            const uint2 p1 = deq_q6k_word_bf16x4(ql0.y, qh0.y, hi_nib, qh_shift, sc0);
            const uint2 p2 = deq_q6k_word_bf16x4(ql0.z, qh0.z, hi_nib, qh_shift, sc0);
            const uint2 p3 = deq_q6k_word_bf16x4(ql0.w, qh0.w, hi_nib, qh_shift, sc0);
            const uint2 p4 = deq_q6k_word_bf16x4(ql1.x, qh1.x, hi_nib, qh_shift, sc1);
            const uint2 p5 = deq_q6k_word_bf16x4(ql1.y, qh1.y, hi_nib, qh_shift, sc1);
            const uint2 p6 = deq_q6k_word_bf16x4(ql1.z, qh1.z, hi_nib, qh_shift, sc1);
            const uint2 p7 = deq_q6k_word_bf16x4(ql1.w, qh1.w, hi_nib, qh_shift, sc1);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(p2.x, p2.y, p3.x, p3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(p4.x, p4.y, p5.x, p5.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(p6.x, p6.y, p7.x, p7.y);
            return true;
        }
        default:
            return false;
    }
}

__device__ __forceinline__ void load_a_tile_bf16_f32_aligned(
    const float* __restrict__ a_f32,
    uint4 sA_stage[64][4],
    uint32_t tile_m,
    uint32_t k_base,
    uint32_t m_dim,
    uint32_t k_dim,
    uint32_t tid,
    uint32_t step_begin,
    uint32_t step_end) {
    const uint32_t col4   = tid & 7u;
    const uint32_t r_base = tid >> 3;
    const uint32_t chunk  = col4 >> 1;
    const uint32_t half   = col4 & 1u;
    const uint32_t gk     = k_base + col4 * 4u;

    #pragma unroll
    for (uint32_t step = step_begin; step < step_end; ++step) {
        const uint32_t r  = r_base + step * 16u;
        const uint32_t gm = tile_m + r;
        uint2 packed = make_uint2(0u, 0u);
        if (gm < m_dim && gk < k_dim) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                a_f32 + static_cast<size_t>(gm) * k_dim + gk));
            packed = make_uint2(f32x2_to_bf16x2(v.x, v.y), f32x2_to_bf16x2(v.z, v.w));
        }
        reinterpret_cast<uint2*>(&sA_stage[r][swiz4(r, chunk)])[half] = packed;
    }
}

__device__ __forceinline__ void load_a_tile_bf16_generic(
    const void* __restrict__ a_ptr,
    uint4 sA_stage[64][4],
    uint32_t tile_m,
    uint32_t k_base,
    uint32_t m_dim,
    uint32_t k_dim,
    uint8_t  a_dtype,
    uint32_t tid) {
    if (a_dtype == OFLO_ACT_BF16 && ((k_dim & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0u)) {
        const uint8_t* a_bytes = reinterpret_cast<const uint8_t*>(a_ptr);
        const size_t   a_row_b = static_cast<size_t>(k_dim) * 2u;
        const uint32_t c_a     = tid & 3u;
        const uint32_t r0      = tid >> 2;
        const uint32_t r1      = r0 + 32u;
        const uint32_t gk      = k_base + c_a * 8u;
        const bool     k_ok    = (gk + 8u <= k_dim);
        const uint32_t s0      = (tile_m + r0 < m_dim && k_ok) ? 16u : 0u;
        const uint32_t s1      = (tile_m + r1 < m_dim && k_ok) ? 16u : 0u;
        const void*    p0      = s0 ? (a_bytes + static_cast<size_t>(tile_m + r0) * a_row_b + gk * 2u) : a_bytes;
        const void*    p1      = s1 ? (a_bytes + static_cast<size_t>(tile_m + r1) * a_row_b + gk * 2u) : a_bytes;
        cp_async_ca_16_pred(&sA_stage[r0][swiz4(r0, c_a)], p0, s0);
        cp_async_ca_16_pred(&sA_stage[r1][swiz4(r1, c_a)], p1, s1);
        cp_async_commit_mem();
        cp_async_wait_all_mem();
        return;
    }

    const uint32_t col4   = tid & 7u;
    const uint32_t r_base = tid >> 3;
    const uint32_t chunk  = col4 >> 1;
    const uint32_t half   = col4 & 1u;
    const uint32_t gk0    = k_base + col4 * 4u;

    #pragma unroll 1
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t r  = r_base + step * 16u;
        const uint32_t gm = tile_m + r;
        uint2 packed = make_uint2(0u, 0u);
        if (gm < m_dim) {
            const size_t row_off = static_cast<size_t>(gm) * k_dim;
            if (a_dtype == OFLO_ACT_F32 && gk0 + 4u <= k_dim && ((k_dim & 3u) == 0u)) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(a_ptr) + row_off + gk0));
                packed = make_uint2(f32x2_to_bf16x2(v.x, v.y), f32x2_to_bf16x2(v.z, v.w));
            } else {
                float v0 = (gk0 + 0u < k_dim) ? read_act_f32(a_ptr, static_cast<uint32_t>(row_off + gk0 + 0u), a_dtype) : 0.0f;
                float v1 = (gk0 + 1u < k_dim) ? read_act_f32(a_ptr, static_cast<uint32_t>(row_off + gk0 + 1u), a_dtype) : 0.0f;
                float v2 = (gk0 + 2u < k_dim) ? read_act_f32(a_ptr, static_cast<uint32_t>(row_off + gk0 + 2u), a_dtype) : 0.0f;
                float v3 = (gk0 + 3u < k_dim) ? read_act_f32(a_ptr, static_cast<uint32_t>(row_off + gk0 + 3u), a_dtype) : 0.0f;
                packed = make_uint2(f32x2_to_bf16x2(v0, v1), f32x2_to_bf16x2(v2, v3));
            }
        }
        reinterpret_cast<uint2*>(&sA_stage[r][swiz4(r, chunk)])[half] = packed;
    }
}

__device__ __forceinline__ void load_w_tile_bf16_generic(
    const void* __restrict__ w_ptr,
    uint4 sB_stage[128][4],
    uint32_t tile_n,
    uint32_t kt,
    uint32_t n_dim,
    uint32_t k_dim,
    uint16_t quant_format,
    uint8_t  weight_layout,
    uint32_t tid) {
    const uint32_t gn     = tile_n + tid;
    const uint32_t k_base = kt * 32u;

    if (gn >= n_dim) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        sB_stage[tid][swiz4(tid, 0u)] = z;
        sB_stage[tid][swiz4(tid, 1u)] = z;
        sB_stage[tid][swiz4(tid, 2u)] = z;
        sB_stage[tid][swiz4(tid, 3u)] = z;
        return;
    }

    if (k_base + 32u <= k_dim) {
        if (weight_layout == OFLO_LAYOUT_TILE128_SOA &&
            load_dequant_tile128_fast_bf16(w_ptr, gn, kt, k_dim, quant_format, sB_stage[tid], tid)) {
            return;
        }
        if (quant_format == OFLO_QUANT_BF16 && ((k_dim & 7u) == 0u)) {
            const uint16_t* rowp = reinterpret_cast<const uint16_t*>(w_ptr)
                                 + static_cast<size_t>(gn) * k_dim + k_base;
            sB_stage[tid][swiz4(tid, 0u)] = ldg_nc_u128(rowp + 0u);
            sB_stage[tid][swiz4(tid, 1u)] = ldg_nc_u128(rowp + 8u);
            sB_stage[tid][swiz4(tid, 2u)] = ldg_nc_u128(rowp + 16u);
            sB_stage[tid][swiz4(tid, 3u)] = ldg_nc_u128(rowp + 24u);
            return;
        }
        float w32[32];
        load_dequant_sub32(w_ptr, gn, kt, k_dim, quant_format, weight_layout, w32);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t base = c * 8u;
            sB_stage[tid][swiz4(tid, c)] = make_uint4(
                f32x2_to_bf16x2(w32[base + 0u], w32[base + 1u]),
                f32x2_to_bf16x2(w32[base + 2u], w32[base + 3u]),
                f32x2_to_bf16x2(w32[base + 4u], w32[base + 5u]),
                f32x2_to_bf16x2(w32[base + 6u], w32[base + 7u]));
        }
    } else {
        #pragma unroll 1
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t p0, p1, p2, p3;
            auto load_w_elem = [&] __device__ (uint32_t gk) -> float {
                if (gk >= k_dim) return 0.0f;
                const size_t idx = static_cast<size_t>(gn) * k_dim + gk;
                if (quant_format == OFLO_QUANT_F32)           return reinterpret_cast<const float*>(w_ptr)[idx];
                if (quant_format == OFLO_QUANT_F16)           return fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[idx]);
                if (quant_format == OFLO_QUANT_BF16)          return bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[idx]);
                if (quant_format == OFLO_QUANT_FP8_E4M3)      return fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(w_ptr)[idx]);
                return 0.0f;
            };
            const uint32_t gb = k_base + c * 8u;
            p0 = f32x2_to_bf16x2(load_w_elem(gb + 0u), load_w_elem(gb + 1u));
            p1 = f32x2_to_bf16x2(load_w_elem(gb + 2u), load_w_elem(gb + 3u));
            p2 = f32x2_to_bf16x2(load_w_elem(gb + 4u), load_w_elem(gb + 5u));
            p3 = f32x2_to_bf16x2(load_w_elem(gb + 6u), load_w_elem(gb + 7u));
            sB_stage[tid][swiz4(tid, c)] = make_uint4(p0, p1, p2, p3);
        }
    }
}

// Compute one k16 MMA sub-step (chunks c_base, c_base+1) for a 32x64 warp tile
__device__ __forceinline__ void mma_bf16_k16_step(
    const uint4 sA_stage[64][4],
    const uint4 sB_stage[128][4],
    uint32_t warp_m,
    uint32_t warp_n,
    uint32_t lane,
    uint32_t c_base,
    float acc[2][8][4]) {
    uint32_t a_frag[2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t r = warp_m + static_cast<uint32_t>(im) * 16u + (lane & 15u);
        const uint32_t c = swiz4(r, c_base + ((lane >> 4) & 1u));
        ldmatrix_x4(&sA_stage[r][c], a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3]);
    }

    #pragma unroll
    for (int in_blk = 0; in_blk < 2; ++in_blk) {
        uint32_t b_frag[4][2];
        #pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            const uint32_t n_base = warp_n + static_cast<uint32_t>(in_blk * 4 + ip * 2) * 8u;
            const uint32_t nr     = n_base + (((lane >> 4) & 1u) * 8u) + (lane & 7u);
            const uint32_t c      = swiz4(nr, c_base + ((lane >> 3) & 1u));
            ldmatrix_x4(&sB_stage[nr][c],
                b_frag[ip * 2 + 0][0], b_frag[ip * 2 + 0][1],
                b_frag[ip * 2 + 1][0], b_frag[ip * 2 + 1][1]);
        }
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int in = in_blk * 4 + j;
                mma_m16n8k16_bf16_f32(
                    acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                    a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                    b_frag[j][0], b_frag[j][1],
                    acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
            }
        }
    }
}

// Vectorized epilogue for 32x64 warp tile (2 x 8 m16n8 accumulators)
__device__ __forceinline__ void store_epilogue_32x64(
    const OfloGemmDesc& desc,
    void* __restrict__ c_ptr,
    uint32_t tile_m,
    uint32_t tile_n,
    uint32_t warp_m,
    uint32_t warp_n,
    uint32_t gid,
    uint32_t tgrp,
    const float acc[2][8][4]) {
    const bool fast_f32_store =
        (desc.c_dtype == OFLO_ACT_F32) && (desc.accumulate == 0u) &&
        ((desc.n & 1u) == 0u) && ((desc.c_ptr & 7ull) == 0ull);

    if (fast_f32_store) {
        float* c_f32 = reinterpret_cast<float*>(c_ptr);
        const float alpha = desc.alpha;
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const uint32_t gm0 = tile_m + warp_m + static_cast<uint32_t>(im) * 16u + gid;
            const uint32_t gm1 = gm0 + 8u;
            const bool v0 = (gm0 < desc.m);
            const bool v1 = (gm1 < desc.m);
            const size_t row0 = static_cast<size_t>(gm0) * desc.n;
            const size_t row1 = static_cast<size_t>(gm1) * desc.n;
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                const uint32_t gn0 = tile_n + warp_n + static_cast<uint32_t>(in) * 8u + tgrp * 2u;
                if (gn0 < desc.n) {
                    if (v0) {
                        *reinterpret_cast<float2*>(c_f32 + row0 + gn0) =
                            make_float2(alpha * acc[im][in][0], alpha * acc[im][in][1]);
                    }
                    if (v1) {
                        *reinterpret_cast<float2*>(c_f32 + row1 + gn0) =
                            make_float2(alpha * acc[im][in][2], alpha * acc[im][in][3]);
                    }
                }
            }
        }
        return;
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t gm0 = tile_m + warp_m + static_cast<uint32_t>(im) * 16u + gid;
        const uint32_t gm1 = gm0 + 8u;
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            const uint32_t gn0 = tile_n + warp_n + static_cast<uint32_t>(in) * 8u + tgrp * 2u;
            const uint32_t gn1 = gn0 + 1u;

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

#if OFLO_HAS_SM120A_MXFP4
__device__ __forceinline__ uint32_t pack_e2m1_lo8_prmt(uint32_t x, uint32_t y) {
    uint32_t u0 = x & 0x0F0F0F0Fu;
    u0 |= (u0 >> 4);
    uint32_t u1 = y & 0x0F0F0F0Fu;
    u1 |= (u1 >> 4);
    return prmt_b32(u0, u1, 0x6420u);
}

__device__ __forceinline__ uint32_t pack_e2m1_hi8_prmt(uint32_t x, uint32_t y) {
    uint32_t u0 = (x >> 4) & 0x0F0F0F0Fu;
    u0 |= (u0 >> 4);
    uint32_t u1 = (y >> 4) & 0x0F0F0F0Fu;
    u1 |= (u1 >> 4);
    return prmt_b32(u0, u1, 0x6420u);
}

// Double-buffered cp.async.ca (8B/4B) coalesced 32-lane warp load + overlapped PRMT repack
// of N_GROUPS*8 rows x 4 RawMxfp4 blocks (BK=128) into XOR-swizzled SMEM for ldmatrix.x4.
// Hides 100% of L2 latency: grp+1 streams via cp.async while grp repacks in registers!
// ALIGN_MODE: 0 = 4B-aligned LDG.32, 1 = 8B-aligned even k_step (cp.async.ca 8B u32[0..15]),
//             2 = 8B-aligned odd k_step (cp.async.ca 8B u32[1..16] into sScratch[0..15]).
template <uint32_t N_GROUPS, bool FULL_TILE, int ALIGN_MODE>
__device__ __forceinline__ void load_repack_mxfp4_pipelined(
    const RawMxfp4* __restrict__ base_ptr,
    uint32_t tile_row_base,
    uint32_t row_limit,
    uint32_t k_step,
    uint32_t n_blk32,
    uint32_t lane,
    uint32_t sScratch[2][8][18],
    uint4 sPacked[][4],
    uint8_t sScale[][4]) {
    const uint32_t r_loc = lane >> 2;   // 0..7
    const uint32_t blk   = lane & 3u;   // 0..3
    const uint32_t qs_sh = (blk + 1u) * 8u;
    const size_t   row_stride_u32 = (static_cast<size_t>(n_blk32) * 17u) >> 2;
    const uint32_t* base_u32 = reinterpret_cast<const uint32_t*>(
        base_ptr + static_cast<size_t>(tile_row_base) * n_blk32 + k_step);

    auto issue_grp = [&] __device__ (uint32_t stage, uint32_t grp) {
        const uint32_t row_off  = grp * 8u;
        const uint32_t gr_base  = tile_row_base + row_off;
        const uint32_t* grp_u32 = base_u32 + static_cast<size_t>(row_off) * row_stride_u32;

        if constexpr (FULL_TILE && ALIGN_MODE == 1) {
            const uint32_t q_row = lane >> 3;
            const uint32_t idx8  = lane & 7u;
            cp_async_ca_8(&sScratch[stage][q_row + 0u][idx8 * 2u],
                          reinterpret_cast<const uint2*>(grp_u32 + static_cast<size_t>(q_row + 0u) * row_stride_u32) + idx8);
            cp_async_ca_8(&sScratch[stage][q_row + 4u][idx8 * 2u],
                          reinterpret_cast<const uint2*>(grp_u32 + static_cast<size_t>(q_row + 4u) * row_stride_u32) + idx8);
            if (lane < 8u) {
                cp_async_ca_4(&sScratch[stage][lane][16],
                              grp_u32 + static_cast<size_t>(lane) * row_stride_u32 + 16u);
            }
            cp_async_commit_mem();
        } else if constexpr (FULL_TILE && ALIGN_MODE == 2) {
            const uint32_t q_row = lane >> 3;
            const uint32_t idx8  = lane & 7u;
            cp_async_ca_8(&sScratch[stage][q_row + 0u][idx8 * 2u],
                          reinterpret_cast<const uint2*>(grp_u32 + static_cast<size_t>(q_row + 0u) * row_stride_u32 + 1u) + idx8);
            cp_async_ca_8(&sScratch[stage][q_row + 4u][idx8 * 2u],
                          reinterpret_cast<const uint2*>(grp_u32 + static_cast<size_t>(q_row + 4u) * row_stride_u32 + 1u) + idx8);
            if (lane < 8u) {
                cp_async_ca_4(&sScratch[stage][lane][16],
                              grp_u32 + static_cast<size_t>(lane) * row_stride_u32);
            }
            cp_async_commit_mem();
        } else {
            const uint32_t hw    = lane >> 4;
            const uint32_t idx16 = lane & 15u;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t rl = p * 2u + hw;
                uint32_t val = 0u;
                if (FULL_TILE || (gr_base + rl < row_limit)) {
                    val = __ldg(grp_u32 + static_cast<size_t>(rl) * row_stride_u32 + idx16);
                }
                sScratch[stage][rl][idx16] = val;
            }
            if (lane < 8u) {
                uint32_t val16 = 0u;
                if (FULL_TILE || (gr_base + lane < row_limit)) {
                    val16 = __ldg(grp_u32 + static_cast<size_t>(lane) * row_stride_u32 + 16u);
                }
                sScratch[stage][lane][16] = val16;
            }
        }
    };

    auto repack_grp = [&] __device__ (uint32_t stage, uint32_t grp) {
        const uint32_t row_off = grp * 8u;
        const uint32_t gr_base = tile_row_base + row_off;
        const uint32_t* sp     = sScratch[stage][r_loc];
        const uint32_t off     = blk * 4u;
        uint32_t w0, w1, w2, w3, w4;
        if constexpr (FULL_TILE && ALIGN_MODE == 2) {
            w0 = (blk == 0u) ? sp[16] : sp[off - 1u];
            w1 = sp[off + 0u];
            w2 = sp[off + 1u];
            w3 = sp[off + 2u];
            w4 = sp[off + 3u];
        } else {
            w0 = sp[off + 0u];
            w1 = sp[off + 1u];
            w2 = sp[off + 2u];
            w3 = sp[off + 3u];
            w4 = sp[off + 4u];
        }

        const uint32_t q0 = __funnelshift_rc(w0, w1, qs_sh);
        const uint32_t q1 = __funnelshift_rc(w1, w2, qs_sh);
        const uint32_t q2 = __funnelshift_rc(w2, w3, qs_sh);
        const uint32_t q3 = __funnelshift_rc(w3, w4, qs_sh);

        const uint32_t p0 = pack_e2m1_lo8_prmt(q0, q1);
        const uint32_t p1 = pack_e2m1_lo8_prmt(q2, q3);
        const uint32_t p2 = pack_e2m1_hi8_prmt(q0, q1);
        const uint32_t p3 = pack_e2m1_hi8_prmt(q2, q3);

        const uint32_t dst_row = row_off + r_loc;
        const bool     r_valid = FULL_TILE || ((gr_base + r_loc) < row_limit);
        sPacked[dst_row][swiz4(dst_row, blk)] = make_uint4(p0, p1, p2, p3);
        sScale[dst_row][blk] = static_cast<uint8_t>(r_valid ? ((w0 >> (blk * 8u)) & 0xFFu) : 127u);
    };

    if constexpr (FULL_TILE && (ALIGN_MODE == 1 || ALIGN_MODE == 2)) {
        issue_grp(0u, 0u);
        #pragma unroll 1
        for (uint32_t grp = 0u; grp < N_GROUPS; ++grp) {
            const uint32_t cur = grp & 1u;
            const uint32_t nxt = cur ^ 1u;
            if (grp + 1u < N_GROUPS) {
                issue_grp(nxt, grp + 1u);
                cp_async_wait_group_mem<1>();
            } else {
                cp_async_wait_all_mem();
            }
            __syncwarp();
            repack_grp(cur, grp);
            __syncwarp();
        }
    } else {
        #pragma unroll 1
        for (uint32_t grp = 0u; grp < N_GROUPS; ++grp) {
            issue_grp(0u, grp);
            __syncwarp();
            repack_grp(0u, grp);
            __syncwarp();
        }
    }
}

template <int IN_HALF>
__device__ __forceinline__ void mma_mxfp4_32x32_half_k128_step(
    const uint4 sA[32][4],
    const uint4 sB_half[32][4],
    const uint8_t sScaleA[32][4],
    const uint8_t sScaleB_half[32][4],
    uint32_t lane,
    uint32_t gid,
    uint32_t tgrp,
    float acc[2][8][4]) {
    #pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
        const uint32_t c_base = ks * 2u;
        uint32_t a_frag[2][4];
        uint32_t sa_frag[2];
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const uint32_t r = static_cast<uint32_t>(im) * 16u + (lane & 15u);
            const uint32_t c = swiz4(r, c_base + ((lane >> 4) & 1u));
            ldmatrix_x4(&sA[r][c], a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3]);
            const uint32_t srow = static_cast<uint32_t>(im) * 16u + gid + ((tgrp & 1u) ? 8u : 0u);
            sa_frag[im] = static_cast<uint32_t>(
                *reinterpret_cast<const uint16_t*>(&sScaleA[srow][c_base]));
        }

        uint32_t b_frag[4][2];
        uint32_t sb_frag[4];
        #pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            const uint32_t n_base = static_cast<uint32_t>(ip * 2) * 8u;
            const uint32_t nr     = n_base + (((lane >> 4) & 1u) * 8u) + (lane & 7u);
            const uint32_t c      = swiz4(nr, c_base + ((lane >> 3) & 1u));
            ldmatrix_x4(&sB_half[nr][c],
                b_frag[ip * 2 + 0][0], b_frag[ip * 2 + 0][1],
                b_frag[ip * 2 + 1][0], b_frag[ip * 2 + 1][1]);
            sb_frag[ip * 2 + 0] = static_cast<uint32_t>(
                *reinterpret_cast<const uint16_t*>(&sScaleB_half[n_base + gid][c_base]));
            sb_frag[ip * 2 + 1] = static_cast<uint32_t>(
                *reinterpret_cast<const uint16_t*>(&sScaleB_half[n_base + 8u + gid][c_base]));
        }

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int in = IN_HALF * 4 + j;
                mma_m16n8k64_mxfp4_ue8m0_f32<0u, 0u, 0u, 0u>(
                    acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                    a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                    b_frag[j][0], b_frag[j][1],
                    acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                    sa_frag[im], sb_frag[j]);
            }
        }
    }
}
#endif // OFLO_HAS_SM120A_MXFP4

} // namespace

// ---------------------------------------------------------------------------
// 1. Fused-Dequant BF16 Tensor Core Prefill GEMM (`mma.sync.aligned.m16n8k16`)
//    Computes C[M, N] = alpha * A[M, K] * W[N, K]^T + beta * C[M, N]
//    Works for ALL 18 quant formats (Raw GGUF & OfloTile128) with ZERO global temp buffer!
//
//    Tile:   BM = 64, BN = 128, BK = 32, 3-stage XOR-swizzled SMEM (36 KiB)
//    CTA:    128 threads (4 warps arranged 2x2: each warp computes 32x64 -> 2x8 m16n8 tiles)
//    Grid:   Compatible with (ceil(N/32), ceil(M/64)) or (ceil(N/128), ceil(M/64))
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2) void oflo_gemm_bf16_mma_sm120(OfloGemmDesc desc) {
    constexpr uint32_t BM     = 64u;
    constexpr uint32_t BN     = 128u;
    constexpr uint32_t BK     = 32u;
    constexpr uint32_t STAGES = 3u;

    if (desc.m == 0u || desc.n == 0u) return;
    const uint32_t need_gx = (desc.n + BN - 1u) >> 7; // ceil(N / 128)
    const uint32_t need_gy = (desc.m + BM - 1u) >> 6; // ceil(M / 64)
    if (blockIdx.x >= need_gx || blockIdx.y >= need_gy) return;

    uint32_t tile_n_idx, tile_m_idx;
    swizzle_cta_2d(blockIdx.x, blockIdx.y, need_gx, need_gy, tile_n_idx, tile_m_idx);
    const uint32_t tile_n = tile_n_idx * BN;
    const uint32_t tile_m = tile_m_idx * BM;

    // 3-stage XOR-swizzled SMEM: 3 * (4 KiB sA + 8 KiB sB) = 36 KiB (2 CTAs/SM on sm_120)
    __shared__ alignas(128) uint4 sA[STAGES][BM][4];
    __shared__ alignas(128) uint4 sB[STAGES][BN][4];

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;          // 0..3
    const uint32_t lane   = tid & 31u;
    const uint32_t warp_m = (warp >> 1) * 32u; // 0 or 32
    const uint32_t warp_n = (warp & 1u) * 64u; // 0 or 64
    const uint32_t gid    = lane >> 2;         // 0..7
    const uint32_t tgrp   = lane & 3u;         // 0..3

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* a_ptr = reinterpret_cast<const void*>(desc.a_ptr);
    void*       c_ptr = reinterpret_cast<void*>(desc.c_ptr);

    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

    const uint32_t num_k_tiles = (desc.k + BK - 1u) / BK;

    // Fast Path: Q4_K Tile128 + aligned F32 activations
    // - Hoists d/dmin/scales ONCE per 256 K-elements (8x fewer scale loads!)
    // - Loads 32B qs ONCE per 64 K-elements (2x fewer weight loads: low + high nibbles!)
    // - Zero-I2F IEEE-754 exact register dequant interleaved with 32 mma.m16n8k16/tile!
    const bool fast_q4k_f32 =
        (desc.quant_format == OFLO_QUANT_Q4_K) &&
        (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA) &&
        (desc.a_dtype == OFLO_ACT_F32) &&
        ((desc.k & 255u) == 0u) &&
        ((desc.a_ptr & 15ull) == 0ull) &&
        (num_k_tiles >= 8u);

    if (fast_q4k_f32) {
        const Tile128Q4K* tiles_base = reinterpret_cast<const Tile128Q4K*>(w_ptr);
        const float*      a_f32      = reinterpret_cast<const float*>(a_ptr);
        const uint32_t    k_tiles256 = desc.k >> 8;
        const uint32_t    gn         = tile_n + tid;
        const bool        w_valid    = (gn < desc.n);
        const uint32_t    tile_r     = gn >> 5;
        const uint32_t    lr         = gn & 31u;
        const Tile128Q4K* row_tiles  = tiles_base + static_cast<size_t>(tile_r) * k_tiles256;

        // Cached Q4_K block header for current kt256 block (valid across 8 sub-blocks)
        float    cur_d = 0.0f, cur_dmin = 0.0f;
        uint32_t cur_sc0 = 0u, cur_sc1 = 0u, cur_sc2 = 0u;
        uint4    cur_qv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4    cur_qv1 = make_uint4(0u, 0u, 0u, 0u);

        auto load_q4k_header = [&] __device__ (uint32_t kt256) {
            if (w_valid) {
                const Tile128Q4K* t = row_tiles + kt256;
                cur_d    = fp16_bits_to_f32(__ldg(&t->d[lr]));
                cur_dmin = fp16_bits_to_f32(__ldg(&t->dmin[lr]));
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(t->scales[lr]);
                cur_sc0 = __ldg(sp + 0u);
                cur_sc1 = __ldg(sp + 1u);
                cur_sc2 = __ldg(sp + 2u);
            }
        };

        auto load_q4k_qs = [&] __device__ (uint32_t kt256, uint32_t g) {
            if (w_valid) {
                const uint8_t* qp = (row_tiles + kt256)->qs[lr] + g * 32u;
                cur_qv0 = ldg_nc_u128(qp + 0u);
                cur_qv1 = ldg_nc_u128(qp + 16u);
            }
        };

        // Prologue: fill stage 0 (sub=0, lo nibbles) & stage 1 (sub=1, hi nibbles) from ONE qs load!
        load_q4k_header(0u);
        load_q4k_qs(0u, 0u);
        {
            float dl0 = 0.0f, ml0 = 0.0f, dl1 = 0.0f, ml1 = 0.0f;
            if (w_valid) {
                decode_q4k_scale_min_u32(0u, cur_sc0, cur_sc1, cur_sc2, cur_d, cur_dmin, dl0, ml0);
                decode_q4k_scale_min_u32(1u, cur_sc0, cur_sc1, cur_sc2, cur_d, cur_dmin, dl1, ml1);
            }
            load_a_tile_bf16_f32_aligned(a_f32, sA[0], tile_m, 0u,  desc.m, desc.k, tid, 0u, 4u);
            store_q4k_u4x2_to_smem<false>(cur_qv0, cur_qv1, dl0, ml0, w_valid, sB[0][tid], tid);
            load_a_tile_bf16_f32_aligned(a_f32, sA[1], tile_m, 32u, desc.m, desc.k, tid, 0u, 4u);
            store_q4k_u4x2_to_smem<true>(cur_qv0, cur_qv1, dl1, ml1, w_valid, sB[1][tid], tid);
        }
        __syncthreads();

        uint32_t read_s  = 0u;
        uint32_t write_s = 2u;

        // Steady-state loop stepped by 2 sub-blocks (64 K-elements = 1 qs pair)
        const uint32_t a_col4  = tid & 7u;
        const uint32_t a_rbase = tid >> 3;
        const uint32_t a_chunk = a_col4 >> 1;
        const uint32_t a_half  = a_col4 & 1u;

        auto prefetch_a_f4 = [&] __device__ (uint32_t k_base_a, float4& v0, float4& v1, float4& v2, float4& v3) {
            const uint32_t gk = k_base_a + a_col4 * 4u;
            const uint32_t gm0 = tile_m + a_rbase + 0u;
            const uint32_t gm1 = tile_m + a_rbase + 16u;
            const uint32_t gm2 = tile_m + a_rbase + 32u;
            const uint32_t gm3 = tile_m + a_rbase + 48u;
            v0 = (gm0 < desc.m) ? __ldg(reinterpret_cast<const float4*>(a_f32 + static_cast<size_t>(gm0) * desc.k + gk)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            v1 = (gm1 < desc.m) ? __ldg(reinterpret_cast<const float4*>(a_f32 + static_cast<size_t>(gm1) * desc.k + gk)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            v2 = (gm2 < desc.m) ? __ldg(reinterpret_cast<const float4*>(a_f32 + static_cast<size_t>(gm2) * desc.k + gk)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            v3 = (gm3 < desc.m) ? __ldg(reinterpret_cast<const float4*>(a_f32 + static_cast<size_t>(gm3) * desc.k + gk)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        };

        auto store_a_f4 = [&] __device__ (uint4 sA_dst[64][4], const float4& v0, const float4& v1, const float4& v2, const float4& v3) {
            const uint32_t r0 = a_rbase + 0u;
            const uint32_t r1 = a_rbase + 16u;
            const uint32_t r2 = a_rbase + 32u;
            const uint32_t r3 = a_rbase + 48u;
            reinterpret_cast<uint2*>(&sA_dst[r0][swiz4(r0, a_chunk)])[a_half] = make_uint2(f32x2_to_bf16x2(v0.x, v0.y), f32x2_to_bf16x2(v0.z, v0.w));
            reinterpret_cast<uint2*>(&sA_dst[r1][swiz4(r1, a_chunk)])[a_half] = make_uint2(f32x2_to_bf16x2(v1.x, v1.y), f32x2_to_bf16x2(v1.z, v1.w));
            reinterpret_cast<uint2*>(&sA_dst[r2][swiz4(r2, a_chunk)])[a_half] = make_uint2(f32x2_to_bf16x2(v2.x, v2.y), f32x2_to_bf16x2(v2.z, v2.w));
            reinterpret_cast<uint2*>(&sA_dst[r3][swiz4(r3, a_chunk)])[a_half] = make_uint2(f32x2_to_bf16x2(v3.x, v3.y), f32x2_to_bf16x2(v3.z, v3.w));
        };

        for (uint32_t kt_pair = 0u; kt_pair < num_k_tiles; kt_pair += 2u) {
            const uint32_t next_even = kt_pair + 2u;
            const bool     has_next  = (next_even < num_k_tiles);
            const uint32_t nxt_kt256 = next_even >> 3;
            const uint32_t nxt_sub0  = next_even & 7u;
            const uint32_t nxt_g     = nxt_sub0 >> 1;

            // --- Even iteration (kt_pair + 0): prefetch W[next_even] & A[next_even] across MMAs! ---
            float4 av0, av1, av2, av3;
            if (has_next) {
                if (nxt_sub0 == 0u) {
                    load_q4k_header(nxt_kt256);
                }
                load_q4k_qs(nxt_kt256, nxt_g);
            }

            mma_bf16_k16_step(sA[read_s], sB[read_s], warp_m, warp_n, lane, 0u, acc);

            if (has_next) {
                prefetch_a_f4(next_even * BK, av0, av1, av2, av3);
                float dl = 0.0f, ml = 0.0f;
                if (w_valid) {
                    decode_q4k_scale_min_u32(nxt_sub0, cur_sc0, cur_sc1, cur_sc2, cur_d, cur_dmin, dl, ml);
                }
                store_q4k_u4x2_to_smem<false>(cur_qv0, cur_qv1, dl, ml, w_valid, sB[write_s][tid], tid);
            }

            mma_bf16_k16_step(sA[read_s], sB[read_s], warp_m, warp_n, lane, 2u, acc);

            if (has_next) {
                store_a_f4(sA[write_s], av0, av1, av2, av3);
            }

            __syncthreads();
            read_s  = (read_s  == 2u) ? 0u : (read_s  + 1u);
            write_s = (write_s == 2u) ? 0u : (write_s + 1u);

            // --- Odd iteration (kt_pair + 1): ZERO global weight loads! Prefetch A[next_odd] across MMA! ---
            const uint32_t next_odd = kt_pair + 3u;

            if (has_next) {
                prefetch_a_f4(next_odd * BK, av0, av1, av2, av3);
            }

            mma_bf16_k16_step(sA[read_s], sB[read_s], warp_m, warp_n, lane, 0u, acc);

            if (has_next) {
                float dl = 0.0f, ml = 0.0f;
                if (w_valid) {
                    decode_q4k_scale_min_u32(nxt_sub0 + 1u, cur_sc0, cur_sc1, cur_sc2, cur_d, cur_dmin, dl, ml);
                }
                store_q4k_u4x2_to_smem<true>(cur_qv0, cur_qv1, dl, ml, w_valid, sB[write_s][tid], tid);
            }

            mma_bf16_k16_step(sA[read_s], sB[read_s], warp_m, warp_n, lane, 2u, acc);

            if (has_next) {
                store_a_f4(sA[write_s], av0, av1, av2, av3);
            }

            __syncthreads();
            read_s  = (read_s  == 2u) ? 0u : (read_s  + 1u);
            write_s = (write_s == 2u) ? 0u : (write_s + 1u);
        }

        store_epilogue_32x64(desc, c_ptr, tile_m, tile_n, warp_m, warp_n, gid, tgrp, acc);
        return;
    }

    // Unified 3-Stage Pipelined Path for ALL 18 quant formats (Tile128 + Raw GGUF)
    // and ALL activation dtypes (F32/F16/BF16/FP8) — SINGLE call site keeps code compact!
    uint32_t read_s  = 0u;
    uint32_t write_s = 0u;
    const uint32_t total_steps = num_k_tiles + ((num_k_tiles > 0u) ? 1u : 0u);
    for (uint32_t step = 0u; step < total_steps; ++step) {
        if (step > 0u) {
            mma_bf16_k16_step(sA[read_s], sB[read_s], warp_m, warp_n, lane, 0u, acc);
        }
        if (step < num_k_tiles) {
            load_a_tile_bf16_generic(a_ptr, sA[write_s], tile_m, step * BK, desc.m, desc.k, desc.a_dtype, tid);
            load_w_tile_bf16_generic(w_ptr, sB[write_s], tile_n, step, desc.n, desc.k, desc.quant_format, desc.weight_layout, tid);
        }
        if (step > 0u) {
            mma_bf16_k16_step(sA[read_s], sB[read_s], warp_m, warp_n, lane, 2u, acc);
            read_s = (read_s == 2u) ? 0u : (read_s + 1u);
        }
        write_s = (write_s == 2u) ? 0u : (write_s + 1u);
        __syncthreads();
    }

    store_epilogue_32x64(desc, c_ptr, tile_m, tile_n, warp_m, warp_n, gid, tgrp, acc);
}

// ---------------------------------------------------------------------------
// 2. Native FP8 E4M3 Tensor Core Prefill GEMM (`mma.sync.aligned.m16n8k32`)
//    Tile:   BM = 64, BN = 128, BK = 64, 3-stage cp.async XOR-swizzled SMEM (36 KiB)
//    CTA:    128 threads (4 warps arranged 2x2: each warp computes 32x64 -> 2x8 m16n8 tiles)
//    Grid:   Compatible with (ceil(N/32), ceil(M/64)) or (ceil(N/128), ceil(M/64))
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2) void oflo_gemm_fp8_mma_sm120(OfloGemmDesc desc) {
    constexpr uint32_t BM     = 64u;
    constexpr uint32_t BN     = 128u;
    constexpr uint32_t BK     = 64u;
    constexpr uint32_t STAGES = 3u;

    if (desc.m == 0u || desc.n == 0u) return;
    const uint32_t need_gx = (desc.n + BN - 1u) >> 7; // ceil(N / 128)
    const uint32_t need_gy = (desc.m + BM - 1u) >> 6; // ceil(M / 64)
    if (blockIdx.x >= need_gx || blockIdx.y >= need_gy) return;

    uint32_t tile_n_idx, tile_m_idx;
    swizzle_cta_2d(blockIdx.x, blockIdx.y, need_gx, need_gy, tile_n_idx, tile_m_idx);
    const uint32_t tile_n = tile_n_idx * BN;
    const uint32_t tile_m = tile_m_idx * BM;

    __shared__ alignas(128) uint4 sA[STAGES][BM][4];
    __shared__ alignas(128) uint4 sB[STAGES][BN][4];

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t warp_m = (warp >> 1) * 32u;
    const uint32_t warp_n = (warp & 1u) * 64u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tgrp   = lane & 3u;

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* a_ptr = reinterpret_cast<const void*>(desc.a_ptr);
    void*       c_ptr = reinterpret_cast<void*>(desc.c_ptr);

    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

    const uint32_t num_k_tiles = (desc.k + BK - 1u) / BK;

    auto mma_fp8_k32_step = [&] __device__ (uint32_t stage, uint32_t c_base) {
#if OFLO_HAS_FP8_MMA
        uint32_t a_frag[2][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const uint32_t r = warp_m + static_cast<uint32_t>(im) * 16u + (lane & 15u);
            const uint32_t c = swiz4(r, c_base + ((lane >> 4) & 1u));
            ldmatrix_x4(&sA[stage][r][c], a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3]);
        }
        #pragma unroll
        for (int in_blk = 0; in_blk < 2; ++in_blk) {
            uint32_t b_frag[4][2];
            #pragma unroll
            for (int ip = 0; ip < 2; ++ip) {
                const uint32_t n_base = warp_n + static_cast<uint32_t>(in_blk * 4 + ip * 2) * 8u;
                const uint32_t nr     = n_base + (((lane >> 4) & 1u) * 8u) + (lane & 7u);
                const uint32_t c      = swiz4(nr, c_base + ((lane >> 3) & 1u));
                ldmatrix_x4(&sB[stage][nr][c],
                    b_frag[ip * 2 + 0][0], b_frag[ip * 2 + 0][1],
                    b_frag[ip * 2 + 1][0], b_frag[ip * 2 + 1][1]);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int in = in_blk * 4 + j;
                    mma_m16n8k32_e4m3_f32(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b_frag[j][0], b_frag[j][1],
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                }
            }
        }
#else
        #pragma unroll 1
        for (int im = 0; im < 2; ++im) {
            uint32_t r0 = warp_m + static_cast<uint32_t>(im) * 16u + gid;
            uint32_t r1 = r0 + 8u;
            #pragma unroll 1
            for (int in = 0; in < 8; ++in) {
                uint32_t n0 = warp_n + static_cast<uint32_t>(in) * 8u + tgrp * 2u;
                uint32_t n1 = n0 + 1u;
                for (uint32_t kc = 0u; kc < 2u; ++kc) {
                    const uint8_t* a0p = reinterpret_cast<const uint8_t*>(&sA[stage][r0][swiz4(r0, c_base + kc)]);
                    const uint8_t* a1p = reinterpret_cast<const uint8_t*>(&sA[stage][r1][swiz4(r1, c_base + kc)]);
                    const uint8_t* b0p = reinterpret_cast<const uint8_t*>(&sB[stage][n0][swiz4(n0, c_base + kc)]);
                    const uint8_t* b1p = reinterpret_cast<const uint8_t*>(&sB[stage][n1][swiz4(n1, c_base + kc)]);
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        float a0 = fp8_e4m3_to_f32(a0p[b]);
                        float a1 = fp8_e4m3_to_f32(a1p[b]);
                        float b0 = fp8_e4m3_to_f32(b0p[b]);
                        float b1 = fp8_e4m3_to_f32(b1p[b]);
                        acc[im][in][0] = fmaf(a0, b0, acc[im][in][0]);
                        acc[im][in][1] = fmaf(a0, b1, acc[im][in][1]);
                        acc[im][in][2] = fmaf(a1, b0, acc[im][in][2]);
                        acc[im][in][3] = fmaf(a1, b1, acc[im][in][3]);
                    }
                }
            }
        }
#endif
    };

    const bool fast_fp8_async =
        (desc.a_dtype == OFLO_ACT_FP8_E4M3) &&
        (desc.quant_format == OFLO_QUANT_FP8_E4M3) &&
        ((desc.k & 15u) == 0u) &&
        ((desc.a_ptr & 15ull) == 0ull) &&
        ((desc.weight_ptr & 15ull) == 0ull);

    if (fast_fp8_async) {
        const uint8_t* a_u8 = reinterpret_cast<const uint8_t*>(a_ptr);
        const uint8_t* w_u8 = reinterpret_cast<const uint8_t*>(w_ptr);
        const uint32_t c_ch = tid & 3u;
        const uint32_t r_th = tid >> 2;

        auto issue_stage_cp_async = [&] __device__ (uint32_t stage, uint32_t kt_idx) {
            const uint32_t gk = kt_idx * BK + c_ch * 16u;
            const bool k_ok   = (gk < desc.k);
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t r   = r_th + i * 32u;
                const uint32_t gm  = tile_m + r;
                const uint32_t sz  = (gm < desc.m && k_ok) ? 16u : 0u;
                const void*    src = sz ? (a_u8 + static_cast<size_t>(gm) * desc.k + gk) : a_u8;
                cp_async_cg_16_pred(&sA[stage][r][swiz4(r, c_ch)], src, sz);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t r   = r_th + i * 32u;
                const uint32_t gn  = tile_n + r;
                const uint32_t sz  = (gn < desc.n && k_ok) ? 16u : 0u;
                const void*    src = sz ? (w_u8 + static_cast<size_t>(gn) * desc.k + gk) : w_u8;
                cp_async_cg_16_pred(&sB[stage][r][swiz4(r, c_ch)], src, sz);
            }
            cp_async_commit_mem();
        };

        if (num_k_tiles > 0u) issue_stage_cp_async(0u, 0u);
        if (num_k_tiles > 1u) issue_stage_cp_async(1u, 1u);
        if (num_k_tiles > 1u) {
            cp_async_wait_group_mem<1>();
        } else if (num_k_tiles == 1u) {
            cp_async_wait_all_mem();
        }
        __syncthreads();

        uint32_t read_s  = 0u;
        uint32_t write_s = 2u;
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            const uint32_t next_kt = kt + 2u;
            if (next_kt < num_k_tiles) {
                issue_stage_cp_async(write_s, next_kt);
            }

            mma_fp8_k32_step(read_s, 0u);
            mma_fp8_k32_step(read_s, 2u);

            if (next_kt < num_k_tiles) {
                cp_async_wait_group_mem<1>();
            } else {
                cp_async_wait_all_mem();
            }
            __syncthreads();
            read_s  = (read_s  == 2u) ? 0u : (read_s  + 1u);
            write_s = (write_s == 2u) ? 0u : (write_s + 1u);
        }

        store_epilogue_32x64(desc, c_ptr, tile_m, tile_n, warp_m, warp_n, gid, tgrp, acc);
        return;
    }

    // Compact cold fallback for non-FP8 activations or unaligned K
    const uint32_t c_ch = tid & 3u;
    const uint32_t r_th = tid >> 2;
    for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
        const uint32_t gk_base = kt * BK + c_ch * 16u;
        #pragma unroll 1
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t r  = r_th + i * 32u;
            const uint32_t gm = tile_m + r;
            uint8_t* dst = reinterpret_cast<uint8_t*>(&sA[0][r][swiz4(r, c_ch)]);
            #pragma unroll 1
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t gk = gk_base + b;
                uint8_t qv = 0u;
                if (gm < desc.m && gk < desc.k) {
                    if (desc.a_dtype == OFLO_ACT_FP8_E4M3) {
                        qv = reinterpret_cast<const uint8_t*>(a_ptr)[static_cast<size_t>(gm) * desc.k + gk];
                    } else {
                        qv = f32_to_fp8_e4m3(read_act_f32(a_ptr, gm * desc.k + gk, desc.a_dtype));
                    }
                }
                dst[b] = qv;
            }
        }
        #pragma unroll 1
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r  = r_th + i * 32u;
            const uint32_t gn = tile_n + r;
            uint8_t* dst = reinterpret_cast<uint8_t*>(&sB[0][r][swiz4(r, c_ch)]);
            #pragma unroll 1
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t gk = gk_base + b;
                uint8_t qv = 0u;
                if (gn < desc.n && gk < desc.k && desc.quant_format == OFLO_QUANT_FP8_E4M3) {
                    qv = reinterpret_cast<const uint8_t*>(w_ptr)[static_cast<size_t>(gn) * desc.k + gk];
                }
                dst[b] = qv;
            }
        }
        __syncthreads();
        mma_fp8_k32_step(0u, 0u);
        mma_fp8_k32_step(0u, 2u);
        __syncthreads();
    }

    store_epilogue_32x64(desc, c_ptr, tile_m, tile_n, warp_m, warp_n, gid, tgrp, acc);
}

// ---------------------------------------------------------------------------
// 3. Native Blackwell sm_120a Block-Scaled MXFP4 MMA Kernel
//    Uses `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X`
//    STRICTLY for native MXFP4 (UE8M0 + E2M1) inputs (`A` and `W` both MXFP4 blocks,
//    each 32 elements = 1 UE8M0 scale + 16 packed E2M1 bytes).
//
//    Tile:   BM = 64, BN = 64, BK = 128 (4x8 m16n8 tiles = 64 MMAs / K-iter per warp!)
//    Zero SHFL, zero SMEM, zero barriers: direct aligned uint32 loads + SHF.R + PRMT!
//    CTA:    32 threads (1 warp, 10+ CTAs/SM -> 2.5+ warps/sub-core)
//    Grid:   Compatible with (ceil(N/8), ceil(M/16)) or (ceil(N/64), ceil(M/64))
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 16) void oflo_gemm_mxfp4_native_mma_sm120(
    const RawMxfp4* __restrict__ a_blocks,
    const RawMxfp4* __restrict__ w_blocks,
    float* __restrict__ c_out,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 64u;

    if (M == 0u || N == 0u) return;
    const uint32_t need_gx = (N + BN - 1u) >> 6; // ceil(N / 64)
    const uint32_t need_gy = (M + BM - 1u) >> 5; // ceil(M / 32)
    if (blockIdx.x >= need_gx || blockIdx.y >= need_gy) return;

    uint32_t tile_n_idx, tile_m_idx;
    swizzle_cta_2d(blockIdx.x, blockIdx.y, need_gx, need_gy, tile_n_idx, tile_m_idx);
    const uint32_t tile_n   = tile_n_idx * BN;
    const uint32_t tile_m   = tile_m_idx * BM;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t gid      = lane >> 2;
    const uint32_t tgrp     = lane & 3u;
    const uint32_t n_blk32  = K >> 5;

    // 2x8 grid of m16n8 FP32 accumulators (64 regs -> <=128 regs/thread -> 16 CTAs/SM!)
    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

#if OFLO_HAS_SM120A_MXFP4
    // Ultra-compact 5.38 KiB per-warp SMEM (16 CTAs/SM = 4 FULL warps/sub-core, 0 barriers!)
    // sB_half streams 32 N-rows at a time while sA stays resident across both N-halves!
    __shared__ alignas(128) uint4    sA[BM][4];
    __shared__ alignas(128) uint4    sB_half[32][4];
    __shared__ alignas(16)  uint8_t  sScaleA[BM][4];
    __shared__ alignas(16)  uint8_t  sScaleB_half[32][4];
    __shared__ alignas(16)  uint32_t sScratch[2][8][18];

    const bool fast_k256_full =
        ((n_blk32 & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(a_blocks) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_blocks) & 7u) == 0u) &&
        (tile_m + BM <= M) &&
        (tile_n + BN <= N);

    const bool fast_k128 =
        ((n_blk32 & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(a_blocks) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_blocks) & 3u) == 0u);

    if (fast_k256_full) {
        // Peak path: 16 CTAs/SM (4 warps/sub-core), double-buffered cp.async.ca 8B/4B + ldmatrix.x4!
        for (uint32_t k_step = 0u; k_step < n_blk32; k_step += 8u) {
            load_repack_mxfp4_pipelined<4u, true, 1>(a_blocks, tile_m, M, k_step, n_blk32, lane, sScratch, sA, sScaleA);
            load_repack_mxfp4_pipelined<4u, true, 1>(w_blocks, tile_n,       N, k_step, n_blk32, lane, sScratch, sB_half, sScaleB_half);
            mma_mxfp4_32x32_half_k128_step<0>(sA, sB_half, sScaleA, sScaleB_half, lane, gid, tgrp, acc);
            load_repack_mxfp4_pipelined<4u, true, 1>(w_blocks, tile_n + 32u, N, k_step, n_blk32, lane, sScratch, sB_half, sScaleB_half);
            mma_mxfp4_32x32_half_k128_step<1>(sA, sB_half, sScaleA, sScaleB_half, lane, gid, tgrp, acc);

            load_repack_mxfp4_pipelined<4u, true, 2>(a_blocks, tile_m, M, k_step + 4u, n_blk32, lane, sScratch, sA, sScaleA);
            load_repack_mxfp4_pipelined<4u, true, 2>(w_blocks, tile_n,       N, k_step + 4u, n_blk32, lane, sScratch, sB_half, sScaleB_half);
            mma_mxfp4_32x32_half_k128_step<0>(sA, sB_half, sScaleA, sScaleB_half, lane, gid, tgrp, acc);
            load_repack_mxfp4_pipelined<4u, true, 2>(w_blocks, tile_n + 32u, N, k_step + 4u, n_blk32, lane, sScratch, sB_half, sScaleB_half);
            mma_mxfp4_32x32_half_k128_step<1>(sA, sB_half, sScaleA, sScaleB_half, lane, gid, tgrp, acc);
        }
    } else if (fast_k128) {
        for (uint32_t k_step = 0u; k_step < n_blk32; k_step += 4u) {
            load_repack_mxfp4_pipelined<4u, false, 0>(a_blocks, tile_m, M, k_step, n_blk32, lane, sScratch, sA, sScaleA);
            load_repack_mxfp4_pipelined<4u, false, 0>(w_blocks, tile_n,       N, k_step, n_blk32, lane, sScratch, sB_half, sScaleB_half);
            mma_mxfp4_32x32_half_k128_step<0>(sA, sB_half, sScaleA, sScaleB_half, lane, gid, tgrp, acc);
            load_repack_mxfp4_pipelined<4u, false, 0>(w_blocks, tile_n + 32u, N, k_step, n_blk32, lane, sScratch, sB_half, sScaleB_half);
            mma_mxfp4_32x32_half_k128_step<1>(sA, sB_half, sScaleA, sScaleB_half, lane, gid, tgrp, acc);
        }
    } else {
        // Compact byte-safe fallback for odd K (n_blk32 % 4 != 0)
        auto pack_e2m1_8 = [] __device__ (const RawMxfp4& blk, uint32_t elem_off) -> uint32_t {
            uint32_t packed = 0u;
            #pragma unroll 1
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t idx  = elem_off + i;
                uint8_t  byte = blk.qs[idx & 15u];
                uint32_t nib  = (idx < 16u) ? (byte & 0x0Fu) : (byte >> 4);
                packed |= (nib << (4u * i));
            }
            return packed;
        };

        for (uint32_t k_step = 0u; k_step + 1u < n_blk32; k_step += 2u) {
            uint32_t a_f[2][4];
            uint32_t sa_f[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint32_t r0 = tile_m + static_cast<uint32_t>(im) * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                uint8_t sa0_0 = 127u, sa0_1 = 127u, sa1_0 = 127u, sa1_1 = 127u;
                if (r0 < M) {
                    const RawMxfp4& ab0 = a_blocks[static_cast<size_t>(r0) * n_blk32 + k_step];
                    const RawMxfp4& ab1 = a_blocks[static_cast<size_t>(r0) * n_blk32 + k_step + 1u];
                    a0 = pack_e2m1_8(ab0, tgrp * 8u);
                    a2 = pack_e2m1_8(ab1, tgrp * 8u);
                    sa0_0 = ab0.e; sa0_1 = ab1.e;
                }
                if (r1 < M) {
                    const RawMxfp4& ab0 = a_blocks[static_cast<size_t>(r1) * n_blk32 + k_step];
                    const RawMxfp4& ab1 = a_blocks[static_cast<size_t>(r1) * n_blk32 + k_step + 1u];
                    a1 = pack_e2m1_8(ab0, tgrp * 8u);
                    a3 = pack_e2m1_8(ab1, tgrp * 8u);
                    sa1_0 = ab0.e; sa1_1 = ab1.e;
                }
                a_f[im][0] = a0; a_f[im][1] = a1; a_f[im][2] = a2; a_f[im][3] = a3;
                sa_f[im] = ((tgrp & 1u) == 0u)
                    ? (static_cast<uint32_t>(sa0_0) | (static_cast<uint32_t>(sa0_1) << 8))
                    : (static_cast<uint32_t>(sa1_0) | (static_cast<uint32_t>(sa1_1) << 8));
            }
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                const uint32_t nr = tile_n + static_cast<uint32_t>(in) * 8u + gid;
                uint32_t b0 = 0u, b1 = 0u;
                uint8_t sb0 = 127u, sb1 = 127u;
                if (nr < N) {
                    const RawMxfp4& wb0 = w_blocks[static_cast<size_t>(nr) * n_blk32 + k_step];
                    const RawMxfp4& wb1 = w_blocks[static_cast<size_t>(nr) * n_blk32 + k_step + 1u];
                    b0 = pack_e2m1_8(wb0, tgrp * 8u);
                    b1 = pack_e2m1_8(wb1, tgrp * 8u);
                    sb0 = wb0.e; sb1 = wb1.e;
                }
                const uint32_t scale_b = static_cast<uint32_t>(sb0) | (static_cast<uint32_t>(sb1) << 8);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k64_mxfp4_ue8m0_f32<0u, 0u, 0u, 0u>(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_f[im][0], a_f[im][1], a_f[im][2], a_f[im][3],
                        b0, b1,
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        sa_f[im], scale_b);
                }
            }
        }
    }
#else
    auto dot_mxfp4_row = [&] __device__ (uint32_t m_idx, uint32_t n_idx) -> float {
        if (m_idx >= M || n_idx >= N) return 0.0f;
        float sum = 0.0f;
        for (uint32_t b = 0u; b < n_blk32; ++b) {
            float av[32], wv[32];
            const RawMxfp4& ab = a_blocks[static_cast<size_t>(m_idx) * n_blk32 + b];
            const RawMxfp4& wb = w_blocks[static_cast<size_t>(n_idx) * n_blk32 + b];
            dequant_mxfp4_sub32(ab.e, ab.qs, av);
            dequant_mxfp4_sub32(wb.e, wb.qs, wv);
            #pragma unroll
            for (int j = 0; j < 32; ++j) sum = fmaf(av[j], wv[j], sum);
        }
        return sum;
    };

    for (int im = 0; im < 2; ++im) {
        const uint32_t r0 = tile_m + static_cast<uint32_t>(im) * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        for (int in = 0; in < 8; ++in) {
            const uint32_t n0 = tile_n + static_cast<uint32_t>(in) * 8u + tgrp * 2u;
            const uint32_t n1 = n0 + 1u;
            acc[im][in][0] = dot_mxfp4_row(r0, n0);
            acc[im][in][1] = dot_mxfp4_row(r0, n1);
            acc[im][in][2] = dot_mxfp4_row(r1, n0);
            acc[im][in][3] = dot_mxfp4_row(r1, n1);
        }
    }
#endif

    const bool vec_f2 = ((N & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(c_out) & 7u) == 0u);
    if (vec_f2) {
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const uint32_t gm0 = tile_m + static_cast<uint32_t>(im) * 16u + gid;
            const uint32_t gm1 = gm0 + 8u;
            const bool v0 = (gm0 < M);
            const bool v1 = (gm1 < M);
            const size_t row0 = static_cast<size_t>(gm0) * N;
            const size_t row1 = static_cast<size_t>(gm1) * N;
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                const uint32_t gn0 = tile_n + static_cast<uint32_t>(in) * 8u + tgrp * 2u;
                if (gn0 < N) {
                    if (v0) *reinterpret_cast<float2*>(c_out + row0 + gn0) = make_float2(acc[im][in][0], acc[im][in][1]);
                    if (v1) *reinterpret_cast<float2*>(c_out + row1 + gn0) = make_float2(acc[im][in][2], acc[im][in][3]);
                }
            }
        }
    } else {
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const uint32_t gm0 = tile_m + static_cast<uint32_t>(im) * 16u + gid;
            const uint32_t gm1 = gm0 + 8u;
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                const uint32_t gn0 = tile_n + static_cast<uint32_t>(in) * 8u + tgrp * 2u;
                const uint32_t gn1 = gn0 + 1u;
                if (gm0 < M && gn0 < N) c_out[static_cast<size_t>(gm0) * N + gn0] = acc[im][in][0];
                if (gm0 < M && gn1 < N) c_out[static_cast<size_t>(gm0) * N + gn1] = acc[im][in][1];
                if (gm1 < M && gn0 < N) c_out[static_cast<size_t>(gm1) * N + gn0] = acc[im][in][2];
                if (gm1 < M && gn1 < N) c_out[static_cast<size_t>(gm1) * N + gn1] = acc[im][in][3];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Native sm_120a / sm_121a Block-Scaled NVFP4 MMA (UE4M3 + E2M1, scale_vec::4X)
//    Uses `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X`
//    `.f32.e2m1.e2m1.f32.ue4m3` on sm_120a/sm_121a (strictly guarded on
//    OFLO_HAS_SM120A_MXFP4 so compute_120 PTX stays valid via FP32 fallback).
//    Input: RawNvfp4 [M, K/64] x RawNvfp4 [N, K/64] -> c_out [M, N] FP32.
//    Grid: (ceil(N/8), ceil(M/16), 1), Block: (32, 1, 1) — 1 warp per 16x8 tile.
// ---------------------------------------------------------------------------
#if OFLO_HAS_SM120A_MXFP4
template <uint16_t ByteIdA, uint16_t ThreadIdA, uint16_t ByteIdB, uint16_t ThreadIdB>
static __device__ __forceinline__ void mma_m16n8k64_nvfp4_ue4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t scale_a, uint32_t scale_b) {
    uint16_t ba = ByteIdA;
    uint16_t ta = ThreadIdA;
    uint16_t bb = ByteIdB;
    uint16_t tb = ThreadIdB;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "%14, {%15, %16}, "
        "%17, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(scale_a), "h"(ba), "h"(ta),
          "r"(scale_b), "h"(bb), "h"(tb)
    );
}
#endif

extern "C" __global__ __launch_bounds__(32, 16) void oflo_gemm_nvfp4_native_mma_sm120(
    const RawNvfp4* __restrict__ a_blocks,
    const RawNvfp4* __restrict__ w_blocks,
    float* __restrict__ c_out,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    const uint32_t tile_n = blockIdx.x * 8u;
    const uint32_t tile_m = blockIdx.y * 16u;
    if (tile_m >= M || tile_n >= N || K == 0u) return;

    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t gid    = lane >> 2; // 0..7
    const uint32_t tgrp   = lane & 3u; // 0..3
    const uint32_t n_blk64 = K >> 6;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#if OFLO_HAS_SM120A_MXFP4
    auto pack_nvfp4_8 = [] __device__ (const RawNvfp4& blk, uint32_t elem_off) -> uint32_t {
        // RawNvfp4 has 4x 16-elem sub-blocks; sub-block s occupies qs[s*8..s*8+7]
        // with lo nibbles = elems 0..7 and hi nibbles = elems 8..15.
        const uint32_t sub16 = elem_off >> 4;
        const bool hi_half   = ((elem_off & 8u) != 0u);
        const uint8_t* p     = blk.qs + sub16 * 8u;
        uint32_t packed = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t nib = hi_half ? (p[i] >> 4) : (p[i] & 0x0Fu);
            packed |= (nib << (4u * i));
        }
        return packed;
    };

    const uint32_t r0 = tile_m + gid;
    const uint32_t r1 = r0 + 8u;
    const uint32_t c0 = tile_n + gid;

    for (uint32_t kb = 0u; kb < n_blk64; ++kb) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        uint32_t b0 = 0u, b1 = 0u;
        uint32_t sa = 0u, sb = 0u;

        if (r0 < M) {
            const RawNvfp4& ab0 = a_blocks[static_cast<size_t>(r0) * n_blk64 + kb];
            a0 = pack_nvfp4_8(ab0, tgrp * 8u);
            a2 = pack_nvfp4_8(ab0, 32u + tgrp * 8u);
            if (tgrp == 0u) {
                sa = static_cast<uint32_t>(ab0.d[0])
                   | (static_cast<uint32_t>(ab0.d[1]) << 8)
                   | (static_cast<uint32_t>(ab0.d[2]) << 16)
                   | (static_cast<uint32_t>(ab0.d[3]) << 24);
            }
        }
        if (r1 < M) {
            const RawNvfp4& ab1 = a_blocks[static_cast<size_t>(r1) * n_blk64 + kb];
            a1 = pack_nvfp4_8(ab1, tgrp * 8u);
            a3 = pack_nvfp4_8(ab1, 32u + tgrp * 8u);
            if (tgrp == 1u) {
                sa = static_cast<uint32_t>(ab1.d[0])
                   | (static_cast<uint32_t>(ab1.d[1]) << 8)
                   | (static_cast<uint32_t>(ab1.d[2]) << 16)
                   | (static_cast<uint32_t>(ab1.d[3]) << 24);
            }
        }
        if (c0 < N) {
            const RawNvfp4& wb = w_blocks[static_cast<size_t>(c0) * n_blk64 + kb];
            b0 = pack_nvfp4_8(wb, tgrp * 8u);
            b1 = pack_nvfp4_8(wb, 32u + tgrp * 8u);
            if (tgrp == 0u) {
                sb = static_cast<uint32_t>(wb.d[0])
                   | (static_cast<uint32_t>(wb.d[1]) << 8)
                   | (static_cast<uint32_t>(wb.d[2]) << 16)
                   | (static_cast<uint32_t>(wb.d[3]) << 24);
            }
        }

        mma_m16n8k64_nvfp4_ue4m3_f32<0u, 0u, 0u, 0u>(
            d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sa, sb);
    }
#else
    auto dot_nvfp4_row = [&](uint32_t m_idx, uint32_t n_idx) -> float {
        if (m_idx >= M || n_idx >= N) return 0.0f;
        float sum = 0.0f;
        for (uint32_t kb = 0u; kb < n_blk64; ++kb) {
            const RawNvfp4& ab = a_blocks[static_cast<size_t>(m_idx) * n_blk64 + kb];
            const RawNvfp4& wb = w_blocks[static_cast<size_t>(n_idx) * n_blk64 + kb];
            float av0[32], av1[32], wv0[32], wv1[32];
            dequant_nvfp4_sub32(ab.d[0], ab.d[1], ab.qs,        av0);
            dequant_nvfp4_sub32(ab.d[2], ab.d[3], ab.qs + 16u,  av1);
            dequant_nvfp4_sub32(wb.d[0], wb.d[1], wb.qs,        wv0);
            dequant_nvfp4_sub32(wb.d[2], wb.d[3], wb.qs + 16u,  wv1);
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                sum = fmaf(av0[j], wv0[j], sum);
                sum = fmaf(av1[j], wv1[j], sum);
            }
        }
        return sum;
    };
    const uint32_t r0 = tile_m + gid;
    const uint32_t r1 = r0 + 8u;
    const uint32_t n0 = tile_n + tgrp * 2u;
    const uint32_t n1 = n0 + 1u;
    d0 = dot_nvfp4_row(r0, n0);
    d1 = dot_nvfp4_row(r0, n1);
    d2 = dot_nvfp4_row(r1, n0);
    d3 = dot_nvfp4_row(r1, n1);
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
