// Oflo v8 Datacenter Blackwell sm_100a / sm_103a (B100/B200/GB200/B300, 8.0 TB/s HBM3e)
// Persistent CTA tcgen05.mma + Double-Buffered TMEM Accumulator + TMA Bulk Load Pipeline
// & High-Occupancy Vectorized Decode GEMV
//
// Architectural invariants:
// - Dedicated datacenter Blackwell track (OFLO_ENABLE_SM100_TCGEN05 = 1).
// - Never loaded or executed on consumer/workstation sm_120 / sm_121 GPUs.
// - Exact frozen C ABI preserved: `oflo_gemv_sm100`, `oflo_gemm_tcgen05_sm100`.
// - Zero register spills (`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`).
// - Static SMEM <= 48 KiB so zero-dynamic-smem launches work out of the box.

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

// ---------------------------------------------------------------------------
// Fast Warp/Bit Helpers & Vectorized Activation Loaders
// ---------------------------------------------------------------------------

__device__ __forceinline__ float sm100_group8_sum(float v, uint32_t mask) {
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float lo, float hi) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ float4 load_act_f32x4(const void* ptr, uint32_t off, uint8_t dtype) {
    if (dtype == OFLO_ACT_F32) {
        uint4 u = ldg_nc_u128(reinterpret_cast<const float*>(ptr) + off);
        return make_float4(
            __uint_as_float(u.x), __uint_as_float(u.y),
            __uint_as_float(u.z), __uint_as_float(u.w));
    }
    if (dtype == OFLO_ACT_BF16) {
        uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ptr) + off);
        return make_float4(
            bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)),
            bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16)),
            bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)),
            bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16)));
    }
    if (dtype == OFLO_ACT_F16) {
        uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ptr) + off);
        return make_float4(
            fp16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)),
            fp16_bits_to_f32(static_cast<uint16_t>(u.x >> 16)),
            fp16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)),
            fp16_bits_to_f32(static_cast<uint16_t>(u.y >> 16)));
    }
    uint32_t u = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(ptr) + off);
    return make_float4(
        fp8_e4m3_to_f32(static_cast<uint8_t>(u & 0xFFu)),
        fp8_e4m3_to_f32(static_cast<uint8_t>((u >> 8) & 0xFFu)),
        fp8_e4m3_to_f32(static_cast<uint8_t>((u >> 16) & 0xFFu)),
        fp8_e4m3_to_f32(static_cast<uint8_t>(u >> 24)));
}

// Branchless 6-bit scale & min extraction for Q4_K / Q5_K (j in 0..7)
__device__ __forceinline__ void get_scale_min_k4_fast(
    uint32_t j, const uint8_t* scales, uint32_t& sc, uint32_t& m) {
    uint32_t lo_sc = scales[j & 3u] & 63u;
    uint32_t lo_m  = scales[(j & 3u) + 4u] & 63u;
    uint32_t s_hi  = scales[(j & 3u) + 8u];
    uint32_t hi_sc = (s_hi & 0x0Fu) | ((scales[j & 3u] >> 6) << 4);
    uint32_t hi_m  = (s_hi >> 4)    | ((scales[(j & 3u) + 4u] >> 6) << 4);
    uint32_t sel   = (j >> 2);
    sc = sel ? hi_sc : lo_sc;
    m  = sel ? hi_m  : lo_m;
}

__device__ __forceinline__ float dot_i8x4_f32x4(uint32_t q4, float4 x, float acc) {
    int32_t q0 = static_cast<int8_t>(q4 & 0xFFu);
    int32_t q1 = static_cast<int8_t>((q4 >> 8) & 0xFFu);
    int32_t q2 = static_cast<int8_t>((q4 >> 16) & 0xFFu);
    int32_t q3 = static_cast<int8_t>(q4 >> 24);
    acc = fmaf(static_cast<float>(q0), x.x, acc);
    acc = fmaf(static_cast<float>(q1), x.y, acc);
    acc = fmaf(static_cast<float>(q2), x.z, acc);
    acc = fmaf(static_cast<float>(q3), x.w, acc);
    return acc;
}

__device__ __forceinline__ float dot_u4x4_f32x4(uint32_t b4, bool hi_nib, float4 x, float& sum_x, float acc) {
    uint32_t shift = hi_nib ? 4u : 0u;
    uint32_t q0 = (b4 >> (shift + 0u)) & 0x0Fu;
    uint32_t q1 = (b4 >> (shift + 8u)) & 0x0Fu;
    uint32_t q2 = (b4 >> (shift + 16u)) & 0x0Fu;
    uint32_t q3 = (b4 >> (shift + 24u)) & 0x0Fu;
    sum_x += (x.x + x.y) + (x.z + x.w);
    acc = fmaf(static_cast<float>(q0), x.x, acc);
    acc = fmaf(static_cast<float>(q1), x.y, acc);
    acc = fmaf(static_cast<float>(q2), x.z, acc);
    acc = fmaf(static_cast<float>(q3), x.w, acc);
    return acc;
}

// Register-lean direct dot-product helpers (ZERO float w32[32] live buffer!)
__device__ __forceinline__ float dot_q8_0_sub32_vec(
    float d, const int8_t* qs32, const void* x_ptr, uint32_t x_off, uint8_t x_dtype, bool aligned16) {
    uint4 v0, v1;
    if (aligned16) {
        v0 = ldg_cs_u128(qs32);
        v1 = ldg_cs_u128(qs32 + 16);
    } else {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(qs32);
        auto ld_u32 = [&] __device__ (uint32_t o) -> uint32_t {
            return static_cast<uint32_t>(p[o]) | (static_cast<uint32_t>(p[o + 1]) << 8) |
                   (static_cast<uint32_t>(p[o + 2]) << 16) | (static_cast<uint32_t>(p[o + 3]) << 24);
        };
        v0 = make_uint4(ld_u32(0), ld_u32(4), ld_u32(8), ld_u32(12));
        v1 = make_uint4(ld_u32(16), ld_u32(20), ld_u32(24), ld_u32(28));
    }
    float acc = 0.0f;
    acc = dot_i8x4_f32x4(v0.x, load_act_f32x4(x_ptr, x_off + 0u,  x_dtype), acc);
    acc = dot_i8x4_f32x4(v0.y, load_act_f32x4(x_ptr, x_off + 4u,  x_dtype), acc);
    acc = dot_i8x4_f32x4(v0.z, load_act_f32x4(x_ptr, x_off + 8u,  x_dtype), acc);
    acc = dot_i8x4_f32x4(v0.w, load_act_f32x4(x_ptr, x_off + 12u, x_dtype), acc);
    acc = dot_i8x4_f32x4(v1.x, load_act_f32x4(x_ptr, x_off + 16u, x_dtype), acc);
    acc = dot_i8x4_f32x4(v1.y, load_act_f32x4(x_ptr, x_off + 20u, x_dtype), acc);
    acc = dot_i8x4_f32x4(v1.z, load_act_f32x4(x_ptr, x_off + 24u, x_dtype), acc);
    acc = dot_i8x4_f32x4(v1.w, load_act_f32x4(x_ptr, x_off + 28u, x_dtype), acc);
    return d * acc;
}

__device__ __forceinline__ float dot_q4k_sub32_vec(
    float d, float dmin, const uint8_t* scales12, const uint8_t* qs128, uint32_t sub,
    const void* x_ptr, uint32_t x_off, uint8_t x_dtype, bool aligned16) {
    uint32_t sc, m;
    get_scale_min_k4_fast(sub, scales12, sc, m);
    const float dl = d * static_cast<float>(sc);
    const float ml = dmin * static_cast<float>(m);
    const uint8_t* qptr = qs128 + (sub >> 1) * 32u;
    const bool hi = (sub & 1u) != 0u;

    uint4 v0, v1;
    if (aligned16) {
        v0 = ldg_cs_u128(qptr);
        v1 = ldg_cs_u128(qptr + 16u);
    } else {
        auto ld_u32 = [&] __device__ (uint32_t o) -> uint32_t {
            return static_cast<uint32_t>(qptr[o]) | (static_cast<uint32_t>(qptr[o + 1]) << 8) |
                   (static_cast<uint32_t>(qptr[o + 2]) << 16) | (static_cast<uint32_t>(qptr[o + 3]) << 24);
        };
        v0 = make_uint4(ld_u32(0), ld_u32(4), ld_u32(8), ld_u32(12));
        v1 = make_uint4(ld_u32(16), ld_u32(20), ld_u32(24), ld_u32(28));
    }
    float sum_x = 0.0f;
    float acc   = 0.0f;
    acc = dot_u4x4_f32x4(v0.x, hi, load_act_f32x4(x_ptr, x_off + 0u,  x_dtype), sum_x, acc);
    acc = dot_u4x4_f32x4(v0.y, hi, load_act_f32x4(x_ptr, x_off + 4u,  x_dtype), sum_x, acc);
    acc = dot_u4x4_f32x4(v0.z, hi, load_act_f32x4(x_ptr, x_off + 8u,  x_dtype), sum_x, acc);
    acc = dot_u4x4_f32x4(v0.w, hi, load_act_f32x4(x_ptr, x_off + 12u, x_dtype), sum_x, acc);
    acc = dot_u4x4_f32x4(v1.x, hi, load_act_f32x4(x_ptr, x_off + 16u, x_dtype), sum_x, acc);
    acc = dot_u4x4_f32x4(v1.y, hi, load_act_f32x4(x_ptr, x_off + 20u, x_dtype), sum_x, acc);
    acc = dot_u4x4_f32x4(v1.z, hi, load_act_f32x4(x_ptr, x_off + 24u, x_dtype), sum_x, acc);
    acc = dot_u4x4_f32x4(v1.w, hi, load_act_f32x4(x_ptr, x_off + 28u, x_dtype), sum_x, acc);
    return fmaf(dl, acc, -ml * sum_x);
}

__device__ __forceinline__ float dot_q5k_sub32_vec(
    float d, float dmin, const uint8_t* scales12, const uint8_t* qh32, const uint8_t* qs128, uint32_t sub,
    const void* x_ptr, uint32_t x_off, uint8_t x_dtype, bool aligned16) {
    uint32_t sc, m;
    get_scale_min_k4_fast(sub, scales12, sc, m);
    const float dl = d * static_cast<float>(sc);
    const float ml = dmin * static_cast<float>(m);
    const uint8_t* qptr = qs128 + (sub >> 1) * 32u;
    const uint32_t nib_shift = (sub & 1u) << 2;

    uint4 ql0, ql1, qh0, qh1;
    if (aligned16) {
        ql0 = ldg_cs_u128(qptr);
        ql1 = ldg_cs_u128(qptr + 16u);
        qh0 = ldg_cs_u128(qh32);
        qh1 = ldg_cs_u128(qh32 + 16u);
    } else {
        auto ld_u32 = [] __device__ (const uint8_t* p, uint32_t o) -> uint32_t {
            return static_cast<uint32_t>(p[o]) | (static_cast<uint32_t>(p[o + 1]) << 8) |
                   (static_cast<uint32_t>(p[o + 2]) << 16) | (static_cast<uint32_t>(p[o + 3]) << 24);
        };
        ql0 = make_uint4(ld_u32(qptr, 0), ld_u32(qptr, 4), ld_u32(qptr, 8), ld_u32(qptr, 12));
        ql1 = make_uint4(ld_u32(qptr, 16), ld_u32(qptr, 20), ld_u32(qptr, 24), ld_u32(qptr, 28));
        qh0 = make_uint4(ld_u32(qh32, 0), ld_u32(qh32, 4), ld_u32(qh32, 8), ld_u32(qh32, 12));
        qh1 = make_uint4(ld_u32(qh32, 16), ld_u32(qh32, 20), ld_u32(qh32, 24), ld_u32(qh32, 28));
    }

    float sum_x = 0.0f;
    float acc   = 0.0f;
    auto step4 = [&] __device__ (uint32_t lb, uint32_t hb, uint32_t base_j) {
        float4 xv = load_act_f32x4(x_ptr, x_off + base_j, x_dtype);
        sum_x += (xv.x + xv.y) + (xv.z + xv.w);
        uint32_t q0 = ((lb >> (nib_shift + 0u))  & 0x0Fu) | (((hb >> (sub + 0u))  & 1u) << 4);
        uint32_t q1 = ((lb >> (nib_shift + 8u))  & 0x0Fu) | (((hb >> (sub + 8u))  & 1u) << 4);
        uint32_t q2 = ((lb >> (nib_shift + 16u)) & 0x0Fu) | (((hb >> (sub + 16u)) & 1u) << 4);
        uint32_t q3 = ((lb >> (nib_shift + 24u)) & 0x0Fu) | (((hb >> (sub + 24u)) & 1u) << 4);
        acc = fmaf(static_cast<float>(q0), xv.x, acc);
        acc = fmaf(static_cast<float>(q1), xv.y, acc);
        acc = fmaf(static_cast<float>(q2), xv.z, acc);
        acc = fmaf(static_cast<float>(q3), xv.w, acc);
    };
    step4(ql0.x, qh0.x, 0u);  step4(ql0.y, qh0.y, 4u);
    step4(ql0.z, qh0.z, 8u);  step4(ql0.w, qh0.w, 12u);
    step4(ql1.x, qh1.x, 16u); step4(ql1.y, qh1.y, 20u);
    step4(ql1.z, qh1.z, 24u); step4(ql1.w, qh1.w, 28u);
    return fmaf(dl, acc, -ml * sum_x);
}

__device__ __forceinline__ float dot_q6k_sub32_vec(
    float d, const int8_t* scales16, const uint8_t* qh64, const uint8_t* ql128, uint32_t sub,
    const void* x_ptr, uint32_t x_off, uint8_t x_dtype) {
    const uint32_t half_idx  = sub >> 2;
    const uint32_t q_in_half = sub & 3u;
    const uint8_t* ql = ql128 + half_idx * 64u + ((q_in_half & 1u) ? 32u : 0u);
    const uint8_t* qh = qh64 + half_idx * 32u;
    const int8_t*  sc = scales16 + half_idx * 8u + q_in_half * 2u;
    const uint32_t nib_shift = (q_in_half >= 2u) ? 4u : 0u;
    const uint32_t qh_shift  = q_in_half * 2u;

    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; j += 4u) {
        float4 xv = load_act_f32x4(x_ptr, x_off + j, x_dtype);
        float q0 = static_cast<float>(static_cast<int32_t>(((ql[j + 0] >> nib_shift) & 0x0Fu) | (((qh[j + 0] >> qh_shift) & 3u) << 4)) - 32);
        float q1 = static_cast<float>(static_cast<int32_t>(((ql[j + 1] >> nib_shift) & 0x0Fu) | (((qh[j + 1] >> qh_shift) & 3u) << 4)) - 32);
        float q2 = static_cast<float>(static_cast<int32_t>(((ql[j + 2] >> nib_shift) & 0x0Fu) | (((qh[j + 2] >> qh_shift) & 3u) << 4)) - 32);
        float q3 = static_cast<float>(static_cast<int32_t>(((ql[j + 3] >> nib_shift) & 0x0Fu) | (((qh[j + 3] >> qh_shift) & 3u) << 4)) - 32);
        a0 = fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, fmaf(q3, xv.w, a0))));
    }
    #pragma unroll
    for (uint32_t j = 16u; j < 32u; j += 4u) {
        float4 xv = load_act_f32x4(x_ptr, x_off + j, x_dtype);
        float q0 = static_cast<float>(static_cast<int32_t>(((ql[j + 0] >> nib_shift) & 0x0Fu) | (((qh[j + 0] >> qh_shift) & 3u) << 4)) - 32);
        float q1 = static_cast<float>(static_cast<int32_t>(((ql[j + 1] >> nib_shift) & 0x0Fu) | (((qh[j + 1] >> qh_shift) & 3u) << 4)) - 32);
        float q2 = static_cast<float>(static_cast<int32_t>(((ql[j + 2] >> nib_shift) & 0x0Fu) | (((qh[j + 2] >> qh_shift) & 3u) << 4)) - 32);
        float q3 = static_cast<float>(static_cast<int32_t>(((ql[j + 3] >> nib_shift) & 0x0Fu) | (((qh[j + 3] >> qh_shift) & 3u) << 4)) - 32);
        a1 = fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, fmaf(q3, xv.w, a1))));
    }
    return d * fmaf(static_cast<float>(sc[0]), a0, static_cast<float>(sc[1]) * a1);
}

__device__ __forceinline__ float dot_mxfp4_sub32_vec(
    uint8_t e, const uint8_t* qs16, const void* x_ptr, uint32_t x_off, uint8_t x_dtype, bool aligned16) {
    const float d = e8m0_to_fp32_half(e);
    uint4 v;
    if (aligned16) {
        v = ldg_cs_u128(qs16);
    } else {
        auto ld_u32 = [&] __device__ (uint32_t o) -> uint32_t {
            return static_cast<uint32_t>(qs16[o]) | (static_cast<uint32_t>(qs16[o + 1]) << 8) |
                   (static_cast<uint32_t>(qs16[o + 2]) << 16) | (static_cast<uint32_t>(qs16[o + 3]) << 24);
        };
        v = make_uint4(ld_u32(0), ld_u32(4), ld_u32(8), ld_u32(12));
    }
    float acc = 0.0f;
    auto step4 = [&] __device__ (uint32_t w, uint32_t j) {
        float4 xlo = load_act_f32x4(x_ptr, x_off + j,       x_dtype);
        float4 xhi = load_act_f32x4(x_ptr, x_off + j + 16u, x_dtype);
        acc = fmaf(static_cast<float>(mxfp4_val_reg((w >>  0) & 0x0Fu)), xlo.x, acc);
        acc = fmaf(static_cast<float>(mxfp4_val_reg((w >>  8) & 0x0Fu)), xlo.y, acc);
        acc = fmaf(static_cast<float>(mxfp4_val_reg((w >> 16) & 0x0Fu)), xlo.z, acc);
        acc = fmaf(static_cast<float>(mxfp4_val_reg((w >> 24) & 0x0Fu)), xlo.w, acc);
        acc = fmaf(static_cast<float>(mxfp4_val_reg((w >>  4) & 0x0Fu)), xhi.x, acc);
        acc = fmaf(static_cast<float>(mxfp4_val_reg((w >> 12) & 0x0Fu)), xhi.y, acc);
        acc = fmaf(static_cast<float>(mxfp4_val_reg((w >> 20) & 0x0Fu)), xhi.z, acc);
        acc = fmaf(static_cast<float>(mxfp4_val_reg((w >> 28) & 0x0Fu)), xhi.w, acc);
    };
    step4(v.x, 0u); step4(v.y, 4u); step4(v.z, 8u); step4(v.w, 12u);
    return d * acc;
}

// Generic zero-buffer streaming dot for IQ4_XS, IQ4_NL, IQ3_*, IQ2_*, IQ1_* (zero w32[32] array!)
__device__ __forceinline__ float dot_iq_sub32_streaming(
    const void* w_ptr, uint32_t row, uint32_t ksub, uint32_t cols,
    uint16_t quant_format, uint8_t weight_layout,
    const void* x_ptr, uint32_t x_off, uint8_t x_dtype) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(w_ptr);

    // Resolve pointers to sub-block fields once for Tile128 or Raw GGUF
    float d = 0.0f;
    uint32_t sub = 0u;
    const uint8_t* p_qs = nullptr;
    const uint8_t* p_qh = nullptr;
    const uint8_t* p_sc = nullptr;
    const uint8_t* p_sg = nullptr;
    uint16_t scales_h = 0u;

    if (weight_layout == OFLO_LAYOUT_TILE128_SOA) {
        const uint32_t tile_r = row >> 5;
        const uint32_t lr     = row & 31u;
        const uint32_t tk     = quant_tile128_k(quant_format);
        const uint32_t k_tiles_per_row = cols / tk;
        const uint32_t tbytes = quant_tile128_bytes(quant_format);
        const uint32_t kt     = (tk == 128u) ? (ksub >> 2) : (ksub >> 3);
        sub                   = (tk == 128u) ? (ksub & 3u) : (ksub & 7u);
        const uint8_t* tptr   = base + (static_cast<size_t>(tile_r) * k_tiles_per_row + kt) * tbytes;
        switch (quant_format) {
            case OFLO_QUANT_IQ4_NL: {
                const auto* t = reinterpret_cast<const Tile128IQ4NL*>(tptr);
                d = fp16_bits_to_f32(t->d[lr][sub]); p_qs = &t->qs[lr][sub * 16u]; break;
            }
            case OFLO_QUANT_IQ4_XS: {
                const auto* t = reinterpret_cast<const Tile128IQ4XS*>(tptr);
                d = fp16_bits_to_f32(t->d[lr]); scales_h = t->scales_h[lr]; p_sc = t->scales_l[lr]; p_qs = t->qs[lr]; break;
            }
            case OFLO_QUANT_IQ3_S: {
                const auto* t = reinterpret_cast<const Tile128IQ3S*>(tptr);
                d = fp16_bits_to_f32(t->d[lr]); p_sc = t->scales[lr]; p_qh = t->qh[lr]; p_sg = t->signs[lr]; p_qs = t->qs[lr]; break;
            }
            case OFLO_QUANT_IQ3_XXS: {
                const auto* t = reinterpret_cast<const Tile128IQ3XXS*>(tptr);
                d = fp16_bits_to_f32(t->d[lr]); p_qs = t->qs[lr]; break;
            }
            case OFLO_QUANT_IQ2_XXS: {
                const auto* t = reinterpret_cast<const Tile128IQ2XXS*>(tptr);
                d = fp16_bits_to_f32(t->d[lr]); p_qs = reinterpret_cast<const uint8_t*>(t->qs[lr]); break;
            }
            case OFLO_QUANT_IQ2_XS: {
                const auto* t = reinterpret_cast<const Tile128IQ2XS*>(tptr);
                d = fp16_bits_to_f32(t->d[lr]); p_sc = t->scales[lr]; p_qs = reinterpret_cast<const uint8_t*>(t->qs[lr]); break;
            }
            case OFLO_QUANT_IQ2_S: {
                const auto* t = reinterpret_cast<const Tile128IQ2S*>(tptr);
                d = fp16_bits_to_f32(t->d[lr]); p_sc = t->scales[lr]; p_qh = t->qh[lr]; p_qs = t->qs[lr]; break;
            }
            case OFLO_QUANT_IQ1_S: {
                const auto* t = reinterpret_cast<const Tile128IQ1S*>(tptr);
                d = fp16_bits_to_f32(t->d[lr]); p_qh = reinterpret_cast<const uint8_t*>(t->qh[lr]); p_qs = t->qs[lr]; break;
            }
            case OFLO_QUANT_IQ1_M: {
                const auto* t = reinterpret_cast<const Tile128IQ1M*>(tptr);
                p_sc = t->scales[lr]; p_qh = t->qh[lr]; p_qs = t->qs[lr]; break;
            }
            default: return 0.0f;
        }
    } else {
        const uint32_t qk = quant_block_elems(quant_format);
        const uint32_t bbytes = quant_raw_block_bytes(quant_format);
        const uint32_t blocks_per_row = cols / qk;
        const uint8_t* row_ptr = base + static_cast<size_t>(row) * blocks_per_row * bbytes;
        const uint32_t blk = (qk == 32u) ? ksub : (ksub >> 3);
        sub                = (qk == 32u) ? 0u   : (ksub & 7u);
        const uint8_t* bptr = row_ptr + static_cast<size_t>(blk) * bbytes;
        switch (quant_format) {
            case OFLO_QUANT_IQ4_NL: {
                const auto* b = reinterpret_cast<const RawIQ4NL*>(bptr);
                d = fp16_bits_to_f32(b->d); p_qs = b->qs; break;
            }
            case OFLO_QUANT_IQ4_XS: {
                const auto* b = reinterpret_cast<const RawIQ4XS*>(bptr);
                d = fp16_bits_to_f32(b->d); scales_h = b->scales_h; p_sc = b->scales_l; p_qs = b->qs; break;
            }
            case OFLO_QUANT_IQ3_S: {
                const auto* b = reinterpret_cast<const RawIQ3S*>(bptr);
                d = fp16_bits_to_f32(b->d); p_sc = b->scales; p_qh = b->qh; p_sg = b->signs; p_qs = b->qs; break;
            }
            case OFLO_QUANT_IQ3_XXS: {
                const auto* b = reinterpret_cast<const RawIQ3XXS*>(bptr);
                d = fp16_bits_to_f32(b->d); p_qs = b->qs; break;
            }
            case OFLO_QUANT_IQ2_XXS: {
                const auto* b = reinterpret_cast<const RawIQ2XXS*>(bptr);
                d = fp16_bits_to_f32(b->d); p_qs = reinterpret_cast<const uint8_t*>(b->qs); break;
            }
            case OFLO_QUANT_IQ2_XS: {
                const auto* b = reinterpret_cast<const RawIQ2XS*>(bptr);
                d = fp16_bits_to_f32(b->d); p_sc = b->scales; p_qs = reinterpret_cast<const uint8_t*>(b->qs); break;
            }
            case OFLO_QUANT_IQ2_S: {
                const auto* b = reinterpret_cast<const RawIQ2S*>(bptr);
                d = fp16_bits_to_f32(b->d); p_sc = b->scales; p_qh = b->qh; p_qs = b->qs; break;
            }
            case OFLO_QUANT_IQ1_S: {
                const auto* b = reinterpret_cast<const RawIQ1S*>(bptr);
                d = fp16_bits_to_f32(b->d); p_qh = reinterpret_cast<const uint8_t*>(b->qh); p_qs = b->qs; break;
            }
            case OFLO_QUANT_IQ1_M: {
                const auto* b = reinterpret_cast<const RawIQ1M*>(bptr);
                p_sc = b->scales; p_qh = b->qh; p_qs = b->qs; break;
            }
            default: return 0.0f;
        }
    }

    float acc = 0.0f;
    switch (quant_format) {
        case OFLO_QUANT_IQ4_NL:
        case OFLO_QUANT_IQ4_XS: {
            float dl = d;
            const uint8_t* qp = p_qs;
            if (quant_format == OFLO_QUANT_IQ4_XS) {
                int32_t ls = static_cast<int32_t>(
                    ((p_sc[sub >> 1] >> (4u * (sub & 1u))) & 0x0Fu) |
                    (((scales_h >> (2u * sub)) & 3u) << 4));
                dl = d * static_cast<float>(ls - 32);
                qp = p_qs + sub * 16u;
            }
            for (uint32_t j = 0; j < 16u; j += 4u) {
                float4 xlo = load_act_f32x4(x_ptr, x_off + j,       x_dtype);
                float4 xhi = load_act_f32x4(x_ptr, x_off + j + 16u, x_dtype);
                uint8_t b0 = qp[j + 0], b1 = qp[j + 1], b2 = qp[j + 2], b3 = qp[j + 3];
                acc = fmaf(static_cast<float>(iq4nl_val_prmt(b0 & 0x0Fu)), xlo.x, acc);
                acc = fmaf(static_cast<float>(iq4nl_val_prmt(b1 & 0x0Fu)), xlo.y, acc);
                acc = fmaf(static_cast<float>(iq4nl_val_prmt(b2 & 0x0Fu)), xlo.z, acc);
                acc = fmaf(static_cast<float>(iq4nl_val_prmt(b3 & 0x0Fu)), xlo.w, acc);
                acc = fmaf(static_cast<float>(iq4nl_val_prmt(b0 >> 4)),    xhi.x, acc);
                acc = fmaf(static_cast<float>(iq4nl_val_prmt(b1 >> 4)),    xhi.y, acc);
                acc = fmaf(static_cast<float>(iq4nl_val_prmt(b2 >> 4)),    xhi.z, acc);
                acc = fmaf(static_cast<float>(iq4nl_val_prmt(b3 >> 4)),    xhi.w, acc);
            }
            return dl * acc;
        }
        case OFLO_QUANT_IQ3_S: {
            uint8_t sc_byte = p_sc[sub >> 1];
            uint32_t sc_nib = (sub & 1u) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
            const float db = d * static_cast<float>(1u + 2u * sc_nib);
            const uint8_t hbyte = p_qh[sub];
            const uint8_t* qp = p_qs + sub * 8u;
            const uint8_t* sp = p_sg + sub * 4u;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint32_t idx1 = static_cast<uint32_t>(qp[2u * l + 0u]) | ((static_cast<uint32_t>(hbyte) << (8u - 2u * l)) & 256u);
                uint32_t idx2 = static_cast<uint32_t>(qp[2u * l + 1u]) | ((static_cast<uint32_t>(hbyte) << (7u - 2u * l)) & 256u);
                uint32_t g1 = __ldg(&k_iq3s_grid[idx1]);
                uint32_t g2 = __ldg(&k_iq3s_grid[idx2]);
                uint8_t sgn = sp[l];
                float4 x0 = load_act_f32x4(x_ptr, x_off + 8u * l + 0u, x_dtype);
                float4 x1 = load_act_f32x4(x_ptr, x_off + 8u * l + 4u, x_dtype);
                float s0 = (sgn & 1u) ? -x0.x : x0.x;
                float s1 = (sgn & 2u) ? -x0.y : x0.y;
                float s2 = (sgn & 4u) ? -x0.z : x0.z;
                float s3 = (sgn & 8u) ? -x0.w : x0.w;
                float s4 = (sgn & 16u) ? -x1.x : x1.x;
                float s5 = (sgn & 32u) ? -x1.y : x1.y;
                float s6 = (sgn & 64u) ? -x1.z : x1.z;
                float s7 = (sgn & 128u) ? -x1.w : x1.w;
                acc = fmaf(static_cast<float>((g1 >>  0) & 0xFFu), s0, acc);
                acc = fmaf(static_cast<float>((g1 >>  8) & 0xFFu), s1, acc);
                acc = fmaf(static_cast<float>((g1 >> 16) & 0xFFu), s2, acc);
                acc = fmaf(static_cast<float>((g1 >> 24) & 0xFFu), s3, acc);
                acc = fmaf(static_cast<float>((g2 >>  0) & 0xFFu), s4, acc);
                acc = fmaf(static_cast<float>((g2 >>  8) & 0xFFu), s5, acc);
                acc = fmaf(static_cast<float>((g2 >> 16) & 0xFFu), s6, acc);
                acc = fmaf(static_cast<float>((g2 >> 24) & 0xFFu), s7, acc);
            }
            return db * acc;
        }
        case OFLO_QUANT_IQ3_XXS: {
            const uint8_t* qp = p_qs + sub * 8u;
            const uint8_t* sp = p_qs + 64u + sub * 4u;
            uint32_t aux32 = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                             (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint8_t sgn = __ldg(&k_ksigns_iq2xs[(aux32 >> (7u * l)) & 127u]);
                uint32_t g1 = __ldg(&k_iq3xxs_grid[qp[2u * l + 0u]]);
                uint32_t g2 = __ldg(&k_iq3xxs_grid[qp[2u * l + 1u]]);
                float4 x0 = load_act_f32x4(x_ptr, x_off + 8u * l + 0u, x_dtype);
                float4 x1 = load_act_f32x4(x_ptr, x_off + 8u * l + 4u, x_dtype);
                acc = fmaf(static_cast<float>((g1 >>  0) & 0xFFu), (sgn &   1u) ? -x0.x : x0.x, acc);
                acc = fmaf(static_cast<float>((g1 >>  8) & 0xFFu), (sgn &   2u) ? -x0.y : x0.y, acc);
                acc = fmaf(static_cast<float>((g1 >> 16) & 0xFFu), (sgn &   4u) ? -x0.z : x0.z, acc);
                acc = fmaf(static_cast<float>((g1 >> 24) & 0xFFu), (sgn &   8u) ? -x0.w : x0.w, acc);
                acc = fmaf(static_cast<float>((g2 >>  0) & 0xFFu), (sgn &  16u) ? -x1.x : x1.x, acc);
                acc = fmaf(static_cast<float>((g2 >>  8) & 0xFFu), (sgn &  32u) ? -x1.y : x1.y, acc);
                acc = fmaf(static_cast<float>((g2 >> 16) & 0xFFu), (sgn &  64u) ? -x1.z : x1.z, acc);
                acc = fmaf(static_cast<float>((g2 >> 24) & 0xFFu), (sgn & 128u) ? -x1.w : x1.w, acc);
            }
            return db * acc;
        }
        case OFLO_QUANT_IQ2_XXS:
        case OFLO_QUANT_IQ2_XS:
        case OFLO_QUANT_IQ2_S: {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p_qs) + 4u * sub;
            uint32_t aux0 = 0u, aux1 = 0u;
            float db0 = 0.0f, db1 = 0.0f;
            if (quant_format == OFLO_QUANT_IQ2_XXS) {
                aux0 = static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
                aux1 = static_cast<uint32_t>(p16[2]) | (static_cast<uint32_t>(p16[3]) << 16);
                db0 = db1 = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            } else {
                uint8_t sb = p_sc[sub];
                db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
                db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            }
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t grid = 0ULL;
                uint8_t  sgn  = 0u;
                if (quant_format == OFLO_QUANT_IQ2_XXS) {
                    grid = __ldg(&k_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu]);
                    sgn  = __ldg(&k_ksigns_iq2xs[(aux1 >> (7u * l)) & 127u]);
                } else if (quant_format == OFLO_QUANT_IQ2_XS) {
                    uint16_t q = p16[l];
                    grid = __ldg(&k_iq2xs_grid[q & 511u]);
                    sgn  = __ldg(&k_ksigns_iq2xs[q >> 9]);
                } else {
                    uint32_t idx = static_cast<uint32_t>(p_qs[sub * 4u + l]) |
                                   ((static_cast<uint32_t>(p_qh[sub]) << (8u - 2u * l)) & 0x300u);
                    grid = __ldg(&k_iq2s_grid[idx]);
                    sgn  = p_qs[32u + sub * 4u + l];
                }
                float db = (l < 2u) ? db0 : db1;
                float4 x0 = load_act_f32x4(x_ptr, x_off + 8u * l + 0u, x_dtype);
                float4 x1 = load_act_f32x4(x_ptr, x_off + 8u * l + 4u, x_dtype);
                float sub_a = 0.0f;
                uint32_t glo = static_cast<uint32_t>(grid);
                uint32_t ghi = static_cast<uint32_t>(grid >> 32);
                sub_a = fmaf(static_cast<float>((glo >>  0) & 0xFFu), (sgn &   1u) ? -x0.x : x0.x, sub_a);
                sub_a = fmaf(static_cast<float>((glo >>  8) & 0xFFu), (sgn &   2u) ? -x0.y : x0.y, sub_a);
                sub_a = fmaf(static_cast<float>((glo >> 16) & 0xFFu), (sgn &   4u) ? -x0.z : x0.z, sub_a);
                sub_a = fmaf(static_cast<float>((glo >> 24) & 0xFFu), (sgn &   8u) ? -x0.w : x0.w, sub_a);
                sub_a = fmaf(static_cast<float>((ghi >>  0) & 0xFFu), (sgn &  16u) ? -x1.x : x1.x, sub_a);
                sub_a = fmaf(static_cast<float>((ghi >>  8) & 0xFFu), (sgn &  32u) ? -x1.y : x1.y, sub_a);
                sub_a = fmaf(static_cast<float>((ghi >> 16) & 0xFFu), (sgn &  64u) ? -x1.z : x1.z, sub_a);
                sub_a = fmaf(static_cast<float>((ghi >> 24) & 0xFFu), (sgn & 128u) ? -x1.w : x1.w, sub_a);
                acc = fmaf(db, sub_a, acc);
            }
            return acc;
        }
        case OFLO_QUANT_IQ1_S:
        case OFLO_QUANT_IQ1_M: {
            float dl0 = 0.0f, dl1 = 0.0f;
            uint16_t h16 = 0u;
            if (quant_format == OFLO_QUANT_IQ1_S) {
                h16 = reinterpret_cast<const uint16_t*>(p_qh)[sub];
                dl0 = dl1 = d * static_cast<float>(2u * ((h16 >> 12) & 7u) + 1u);
            } else {
                uint16_t sc0 = static_cast<uint16_t>(p_sc[0]) | (static_cast<uint16_t>(p_sc[1]) << 8);
                uint16_t sc1 = static_cast<uint16_t>(p_sc[2]) | (static_cast<uint16_t>(p_sc[3]) << 8);
                uint16_t sc2 = static_cast<uint16_t>(p_sc[4]) | (static_cast<uint16_t>(p_sc[5]) << 8);
                uint16_t sc3 = static_cast<uint16_t>(p_sc[6]) | (static_cast<uint16_t>(p_sc[7]) << 8);
                uint16_t db  = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
                float dm     = fp16_bits_to_f32(db);
                uint16_t sp  = (sub < 2u) ? sc0 : ((sub < 4u) ? sc1 : ((sub < 6u) ? sc2 : sc3));
                uint32_t sh  = 6u * (sub & 1u);
                dl0 = dm * static_cast<float>(2u * ((sp >> (sh + 0u)) & 7u) + 1u);
                dl1 = dm * static_cast<float>(2u * ((sp >> (sh + 3u)) & 7u) + 1u);
            }
            const uint8_t* qp = p_qs + sub * 4u;
            const uint8_t* hp = p_qh + sub * 2u;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint32_t idx;
                float delta;
                if (quant_format == OFLO_QUANT_IQ1_S) {
                    idx   = static_cast<uint32_t>(qp[l]) | (((static_cast<uint32_t>(h16) >> (3u * l)) & 7u) << 8);
                    delta = (h16 & 0x8000u) ? -kIq1sDelta : kIq1sDelta;
                } else {
                    uint8_t hb = hp[l >> 1];
                    idx   = static_cast<uint32_t>(qp[l]) | (((static_cast<uint32_t>(hb) << ((l & 1u) ? 4u : 8u)) & 0x700u));
                    delta = (hb & ((l & 1u) ? 0x80u : 0x08u)) ? -kIq1sDelta : kIq1sDelta;
                }
                uint32_t g32 = __ldg(&k_iq1s_grid_gpu[idx]);
                float dl = (l < 2u) ? dl0 : dl1;
                float4 x0 = load_act_f32x4(x_ptr, x_off + 8u * l + 0u, x_dtype);
                float4 x1 = load_act_f32x4(x_ptr, x_off + 8u * l + 4u, x_dtype);
                float sub_a = 0.0f;
                sub_a = fmaf(static_cast<float>(static_cast<int32_t>((g32 >>  0) & 0x0Fu) - 1) + delta, x0.x, sub_a);
                sub_a = fmaf(static_cast<float>(static_cast<int32_t>((g32 >>  8) & 0x0Fu) - 1) + delta, x0.y, sub_a);
                sub_a = fmaf(static_cast<float>(static_cast<int32_t>((g32 >> 16) & 0x0Fu) - 1) + delta, x0.z, sub_a);
                sub_a = fmaf(static_cast<float>(static_cast<int32_t>((g32 >> 24) & 0x0Fu) - 1) + delta, x0.w, sub_a);
                sub_a = fmaf(static_cast<float>(static_cast<int32_t>((g32 >>  4) & 0x0Fu) - 1) + delta, x1.x, sub_a);
                sub_a = fmaf(static_cast<float>(static_cast<int32_t>((g32 >> 12) & 0x0Fu) - 1) + delta, x1.y, sub_a);
                sub_a = fmaf(static_cast<float>(static_cast<int32_t>((g32 >> 20) & 0x0Fu) - 1) + delta, x1.z, sub_a);
                sub_a = fmaf(static_cast<float>(static_cast<int32_t>((g32 >> 28) & 0x0Fu) - 1) + delta, x1.w, sub_a);
                acc = fmaf(dl, sub_a, acc);
            }
            return acc;
        }
        default:
            return 0.0f;
    }
}

// ---------------------------------------------------------------------------
// SM100a / SM103a tcgen05 + TMEM + TMA + mbarrier Hardware Primitives
// ---------------------------------------------------------------------------

#if OFLO_HAS_SM100A_TCGEN05

__device__ __forceinline__ uint32_t sm100_elect_one_sync() {
    uint32_t pred = 0u;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  elect.sync _|p, 0xFFFFFFFF;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred)
    );
    return pred;
}

__device__ __forceinline__ void sm100_mbar_init(uint64_t* mbar, uint32_t arrive_count) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void sm100_fence_mbar_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void sm100_mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        "  .reg .b64 state;\n"
        "  mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 state, [%0], %1;\n"
        "}\n"
        :: "r"(addr), "r"(tx_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void sm100_mbar_wait_parity(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        "  .reg .pred complete;\n"
        "WAIT_MBAR_%=:\n"
        "  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 complete, [%0], %1, 0x989680;\n"
        "  @!complete bra WAIT_MBAR_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase)
        : "memory"
    );
}

// 1D TMA hardware async bulk copy (GMEM -> SMEM, 16B-aligned src/dst/size)
__device__ __forceinline__ void sm100_tma_bulk_g2s(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
    uint32_t dst_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr)
        : "memory"
    );
}

// Wide 8-column TMEM load (32 rows x 8 FP32 cols per warp -> 8 regs/thread, 0 stack/spills!)
__device__ __forceinline__ void sm100_tcgen05_ld_32x32b_x8(uint32_t taddr, uint32_t (&r)[8]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
        : "r"(taddr)
        : "memory"
    );
}

// PTX ISA 8.7 64-bit SMEM Descriptor for SWIZZLE_64B (64B row width = 32 BF16 elems, Swizzle<2,4,3>)
// Requires 512B/1024B-aligned base SMEM buffer so base_offset == 0.
// SBO = 8 rows * 64B = 512B (>> 4 = 32), LBO = 16B (>> 4 = 1), version = 1 (bits [46:48)),
// layout_type = 4 (SWIZZLE_64B, bits [61:64)).
__device__ __forceinline__ uint64_t make_tcgen05_smem_desc_swiz64(const void* smem_ptr) {
    uint32_t addr16 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr)) >> 4;
    uint64_t desc = 0ULL;
    desc |= static_cast<uint64_t>(addr16 & 0x3FFFu);
    desc |= (1ULL  << 16); // LBO = 16B >> 4 = 1
    desc |= (32ULL << 32); // SBO = 512B >> 4 = 32 (8 rows x 64B)
    desc |= (1ULL  << 46); // SM100 tcgen05 descriptor version = 1
    desc |= (4ULL  << 61); // layout_type = 4 (SWIZZLE_64B)
    return desc;
}

// PTX ISA 8.7 32-bit Instruction Descriptor for tcgen05.mma.cta_group::1.kind::f16
// Layout D (M=128, N=64, K=16), A=BF16 (K-major), B=BF16 (K-major), D=F32 in TMEM.
__device__ __forceinline__ uint32_t make_tcgen05_idesc_bf16_m128n64() {
    uint32_t idesc = 0u;
    idesc |= (1u << 4);  // c_format = 1 (F32)
    idesc |= (1u << 7);  // a_format = 1 (BF16)
    idesc |= (1u << 10); // b_format = 1 (BF16)
    // a_major = 0 (K-major), b_major = 0 (K-major)
    idesc |= (8u << 17); // n_dim = 64 >> 3 = 8
    idesc |= (8u << 24); // m_dim = 128 >> 4 = 8
    return idesc;
}

// SWIZZLE_64B (Swizzle<2,4,3>) column permutation for 32-element BF16 row (4 x 16B chunks)
__device__ __forceinline__ uint32_t swiz64_bf16_col(uint32_t row, uint32_t col) {
    return col ^ (((row >> 1) & 3u) << 3);
}

// Direct zero-buffer fused dequant -> SWIZZLE_64B BF16 SMEM row (32 elements, ZERO float w32[32]!)
__device__ __forceinline__ void dequant_sub32_to_smem_bf16_swiz64(
    const void* w_ptr,
    uint32_t row,
    uint32_t ksub,
    uint32_t cols,
    uint16_t quant_format,
    uint8_t  weight_layout,
    uint16_t* dst_row32,
    uint32_t smem_row_idx) {
    const uint32_t swiz_mask = ((smem_row_idx >> 1) & 3u) << 3;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(w_ptr);

    auto store8_bf16 = [&] __device__ (uint32_t c8, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
        uint32_t col_swiz = (c8 * 8u) ^ swiz_mask;
        *reinterpret_cast<uint4*>(dst_row32 + col_swiz) = make_uint4(p0, p1, p2, p3);
    };

    // Fast dense formats (vectorized 128-bit streaming loads)
    if (quant_format == OFLO_QUANT_BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * cols + ksub * 32u;
        bool al16 = (reinterpret_cast<uintptr_t>(src) & 15u) == 0u;
        #pragma unroll 1
        for (uint32_t c = 0; c < 4u; ++c) {
            uint4 u = al16 ? ldg_cs_u128(src + c * 8u) : *reinterpret_cast<const uint4*>(src + c * 8u);
            store8_bf16(c, u.x, u.y, u.z, u.w);
        }
        return;
    }
    if (quant_format == OFLO_QUANT_F16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * cols + ksub * 32u;
        #pragma unroll 1
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t p0 = pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 0]), fp16_bits_to_f32(src[c * 8 + 1]));
            uint32_t p1 = pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 2]), fp16_bits_to_f32(src[c * 8 + 3]));
            uint32_t p2 = pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 4]), fp16_bits_to_f32(src[c * 8 + 5]));
            uint32_t p3 = pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 6]), fp16_bits_to_f32(src[c * 8 + 7]));
            store8_bf16(c, p0, p1, p2, p3);
        }
        return;
    }
    if (quant_format == OFLO_QUANT_F32) {
        const float* src = reinterpret_cast<const float*>(base) + static_cast<size_t>(row) * cols + ksub * 32u;
        #pragma unroll 1
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t p0 = pack_f32x2_to_bf16x2(src[c * 8 + 0], src[c * 8 + 1]);
            uint32_t p1 = pack_f32x2_to_bf16x2(src[c * 8 + 2], src[c * 8 + 3]);
            uint32_t p2 = pack_f32x2_to_bf16x2(src[c * 8 + 4], src[c * 8 + 5]);
            uint32_t p3 = pack_f32x2_to_bf16x2(src[c * 8 + 6], src[c * 8 + 7]);
            store8_bf16(c, p0, p1, p2, p3);
        }
        return;
    }
    if (quant_format == OFLO_QUANT_FP8_E4M3) {
        const uint8_t* src = base + static_cast<size_t>(row) * cols + ksub * 32u;
        #pragma unroll 1
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t p0 = pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 0]), fp8_e4m3_to_f32(src[c * 8 + 1]));
            uint32_t p1 = pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 2]), fp8_e4m3_to_f32(src[c * 8 + 3]));
            uint32_t p2 = pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 4]), fp8_e4m3_to_f32(src[c * 8 + 5]));
            uint32_t p3 = pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 6]), fp8_e4m3_to_f32(src[c * 8 + 7]));
            store8_bf16(c, p0, p1, p2, p3);
        }
        return;
    }

    // Direct register-lean quantized paths for Q8_0 / Q4_K / Q5_K / Q6_K / MXFP4
    if (quant_format == OFLO_QUANT_Q8_0) {
        float d;
        const int8_t* qs;
        if (weight_layout == OFLO_LAYOUT_TILE128_SOA) {
            const uint32_t kt = ksub >> 2, sub = ksub & 3u, lr = row & 31u;
            const auto* t = reinterpret_cast<const Tile128Q8_0*>(
                base + (static_cast<size_t>(row >> 5) * (cols >> 7) + kt) * OFLO_TILE128_BYTES_Q8_0);
            d = fp16_bits_to_f32(t->d[lr][sub]);
            qs = &t->qs[lr][sub * 32u];
        } else {
            const auto* b = reinterpret_cast<const RawQ8_0*>(
                base + (static_cast<size_t>(row) * (cols >> 5) + ksub) * sizeof(RawQ8_0));
            d = fp16_bits_to_f32(b->d);
            qs = b->qs;
        }
        #pragma unroll 1
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t p0 = pack_f32x2_to_bf16x2(d * static_cast<float>(qs[c * 8 + 0]), d * static_cast<float>(qs[c * 8 + 1]));
            uint32_t p1 = pack_f32x2_to_bf16x2(d * static_cast<float>(qs[c * 8 + 2]), d * static_cast<float>(qs[c * 8 + 3]));
            uint32_t p2 = pack_f32x2_to_bf16x2(d * static_cast<float>(qs[c * 8 + 4]), d * static_cast<float>(qs[c * 8 + 5]));
            uint32_t p3 = pack_f32x2_to_bf16x2(d * static_cast<float>(qs[c * 8 + 6]), d * static_cast<float>(qs[c * 8 + 7]));
            store8_bf16(c, p0, p1, p2, p3);
        }
        return;
    }
    if (quant_format == OFLO_QUANT_Q4_K) {
        float d, dmin;
        const uint8_t* sc12;
        const uint8_t* qs128;
        const uint32_t sub = ksub & 7u;
        if (weight_layout == OFLO_LAYOUT_TILE128_SOA) {
            const uint32_t lr = row & 31u;
            const auto* t = reinterpret_cast<const Tile128Q4K*>(
                base + (static_cast<size_t>(row >> 5) * (cols >> 8) + (ksub >> 3)) * OFLO_TILE128_BYTES_Q4_K);
            d = fp16_bits_to_f32(t->d[lr]); dmin = fp16_bits_to_f32(t->dmin[lr]);
            sc12 = t->scales[lr]; qs128 = t->qs[lr];
        } else {
            const auto* b = reinterpret_cast<const RawQ4K*>(
                base + (static_cast<size_t>(row) * (cols >> 8) + (ksub >> 3)) * sizeof(RawQ4K));
            d = fp16_bits_to_f32(b->d); dmin = fp16_bits_to_f32(b->dmin);
            sc12 = b->scales; qs128 = b->qs;
        }
        uint32_t sc, m;
        get_scale_min_k4_fast(sub, sc12, sc, m);
        const float dl = d * static_cast<float>(sc);
        const float ml = dmin * static_cast<float>(m);
        const uint8_t* qp = qs128 + (sub >> 1) * 32u;
        const uint32_t sh = (sub & 1u) << 2;
        #pragma unroll 1
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t p0 = pack_f32x2_to_bf16x2(
                fmaf(dl, static_cast<float>((qp[c * 8 + 0] >> sh) & 0x0Fu), -ml),
                fmaf(dl, static_cast<float>((qp[c * 8 + 1] >> sh) & 0x0Fu), -ml));
            uint32_t p1 = pack_f32x2_to_bf16x2(
                fmaf(dl, static_cast<float>((qp[c * 8 + 2] >> sh) & 0x0Fu), -ml),
                fmaf(dl, static_cast<float>((qp[c * 8 + 3] >> sh) & 0x0Fu), -ml));
            uint32_t p2 = pack_f32x2_to_bf16x2(
                fmaf(dl, static_cast<float>((qp[c * 8 + 4] >> sh) & 0x0Fu), -ml),
                fmaf(dl, static_cast<float>((qp[c * 8 + 5] >> sh) & 0x0Fu), -ml));
            uint32_t p3 = pack_f32x2_to_bf16x2(
                fmaf(dl, static_cast<float>((qp[c * 8 + 6] >> sh) & 0x0Fu), -ml),
                fmaf(dl, static_cast<float>((qp[c * 8 + 7] >> sh) & 0x0Fu), -ml));
            store8_bf16(c, p0, p1, p2, p3);
        }
        return;
    }
    if (quant_format == OFLO_QUANT_MXFP4) {
        uint8_t e;
        const uint8_t* qp;
        if (weight_layout == OFLO_LAYOUT_TILE128_SOA) {
            const uint32_t kt = ksub >> 2, sub = ksub & 3u, lr = row & 31u;
            const auto* t = reinterpret_cast<const Tile128Mxfp4*>(
                base + (static_cast<size_t>(row >> 5) * (cols >> 7) + kt) * OFLO_TILE128_BYTES_MXFP4);
            e = t->e[lr][sub]; qp = &t->qs[lr][sub * 16u];
        } else {
            const auto* b = reinterpret_cast<const RawMxfp4*>(
                base + (static_cast<size_t>(row) * (cols >> 5) + ksub) * sizeof(RawMxfp4));
            e = b->e; qp = b->qs;
        }
        const float d = e8m0_to_fp32_half(e);
        #pragma unroll 1
        for (uint32_t c = 0; c < 2u; ++c) {
            uint32_t plo0 = pack_f32x2_to_bf16x2(d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 0] & 0x0Fu)), d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 1] & 0x0Fu)));
            uint32_t plo1 = pack_f32x2_to_bf16x2(d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 2] & 0x0Fu)), d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 3] & 0x0Fu)));
            uint32_t plo2 = pack_f32x2_to_bf16x2(d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 4] & 0x0Fu)), d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 5] & 0x0Fu)));
            uint32_t plo3 = pack_f32x2_to_bf16x2(d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 6] & 0x0Fu)), d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 7] & 0x0Fu)));
            store8_bf16(c, plo0, plo1, plo2, plo3);

            uint32_t phi0 = pack_f32x2_to_bf16x2(d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 0] >> 4)), d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 1] >> 4)));
            uint32_t phi1 = pack_f32x2_to_bf16x2(d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 2] >> 4)), d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 3] >> 4)));
            uint32_t phi2 = pack_f32x2_to_bf16x2(d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 4] >> 4)), d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 5] >> 4)));
            uint32_t phi3 = pack_f32x2_to_bf16x2(d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 6] >> 4)), d * static_cast<float>(mxfp4_val_reg(qp[c * 8 + 7] >> 4)));
            store8_bf16(c + 2u, phi0, phi1, phi2, phi3);
        }
        return;
    }

    if (quant_format == OFLO_QUANT_Q5_K) {
        float d, dmin;
        const uint8_t* sc12;
        const uint8_t* qh32;
        const uint8_t* qs128;
        const uint32_t sub = ksub & 7u;
        if (weight_layout == OFLO_LAYOUT_TILE128_SOA) {
            const uint32_t lr = row & 31u;
            const auto* t = reinterpret_cast<const Tile128Q5K*>(
                base + (static_cast<size_t>(row >> 5) * (cols >> 8) + (ksub >> 3)) * OFLO_TILE128_BYTES_Q5_K);
            d = fp16_bits_to_f32(t->d[lr]); dmin = fp16_bits_to_f32(t->dmin[lr]);
            sc12 = t->scales[lr]; qh32 = t->qh[lr]; qs128 = t->qs[lr];
        } else {
            const auto* b = reinterpret_cast<const RawQ5K*>(
                base + (static_cast<size_t>(row) * (cols >> 8) + (ksub >> 3)) * sizeof(RawQ5K));
            d = fp16_bits_to_f32(b->d); dmin = fp16_bits_to_f32(b->dmin);
            sc12 = b->scales; qh32 = b->qh; qs128 = b->qs;
        }
        uint32_t sc, m;
        get_scale_min_k4_fast(sub, sc12, sc, m);
        const float dl = d * static_cast<float>(sc);
        const float ml = dmin * static_cast<float>(m);
        const uint8_t* qp = qs128 + (sub >> 1) * 32u;
        const uint32_t sh = (sub & 1u) << 2;
        const uint8_t hmask = static_cast<uint8_t>(1u << sub);
        #pragma unroll 1
        for (uint32_t c = 0; c < 4u; ++c) {
            auto val = [&] __device__ (uint32_t idx) -> float {
                uint32_t q = ((qp[idx] >> sh) & 0x0Fu) | ((qh32[idx] & hmask) ? 16u : 0u);
                return fmaf(dl, static_cast<float>(q), -ml);
            };
            store8_bf16(c,
                pack_f32x2_to_bf16x2(val(c * 8 + 0), val(c * 8 + 1)),
                pack_f32x2_to_bf16x2(val(c * 8 + 2), val(c * 8 + 3)),
                pack_f32x2_to_bf16x2(val(c * 8 + 4), val(c * 8 + 5)),
                pack_f32x2_to_bf16x2(val(c * 8 + 6), val(c * 8 + 7)));
        }
        return;
    }
    if (quant_format == OFLO_QUANT_Q6_K) {
        float d;
        const int8_t* sc16;
        const uint8_t* qh64;
        const uint8_t* ql128;
        const uint32_t sub = ksub & 7u;
        if (weight_layout == OFLO_LAYOUT_TILE128_SOA) {
            const uint32_t lr = row & 31u;
            const auto* t = reinterpret_cast<const Tile128Q6K*>(
                base + (static_cast<size_t>(row >> 5) * (cols >> 8) + (ksub >> 3)) * OFLO_TILE128_BYTES_Q6_K);
            d = fp16_bits_to_f32(t->d[lr]); sc16 = t->scales[lr]; qh64 = t->qh[lr]; ql128 = t->ql[lr];
        } else {
            const auto* b = reinterpret_cast<const RawQ6K*>(
                base + (static_cast<size_t>(row) * (cols >> 8) + (ksub >> 3)) * sizeof(RawQ6K));
            d = fp16_bits_to_f32(b->d); sc16 = b->scales; qh64 = b->qh; ql128 = b->ql;
        }
        const uint32_t half_idx  = sub >> 2;
        const uint32_t q_in_half = sub & 3u;
        const uint8_t* ql = ql128 + half_idx * 64u + ((q_in_half & 1u) ? 32u : 0u);
        const uint8_t* qh = qh64 + half_idx * 32u;
        const int8_t*  sc = sc16 + half_idx * 8u + q_in_half * 2u;
        const uint32_t nib_sh = (q_in_half >= 2u) ? 4u : 0u;
        const uint32_t qh_sh  = q_in_half * 2u;
        #pragma unroll 1
        for (uint32_t c = 0; c < 4u; ++c) {
            const float dsc = d * static_cast<float>(sc[c >> 1]);
            auto val = [&] __device__ (uint32_t idx) -> float {
                int32_t q = static_cast<int32_t>(((ql[idx] >> nib_sh) & 0x0Fu) | (((qh[idx] >> qh_sh) & 3u) << 4)) - 32;
                return dsc * static_cast<float>(q);
            };
            store8_bf16(c,
                pack_f32x2_to_bf16x2(val(c * 8 + 0), val(c * 8 + 1)),
                pack_f32x2_to_bf16x2(val(c * 8 + 2), val(c * 8 + 3)),
                pack_f32x2_to_bf16x2(val(c * 8 + 4), val(c * 8 + 5)),
                pack_f32x2_to_bf16x2(val(c * 8 + 6), val(c * 8 + 7)));
        }
        return;
    }

    // Remaining IQ formats (IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_*, IQ1_*):
    // Zero-array streaming dequant straight into SWIZZLE_64B BF16 SMEM (0 stack frame!)
    float d = 0.0f;
    uint32_t sub = 0u;
    const uint8_t* p_qs = nullptr;
    const uint8_t* p_qh = nullptr;
    const uint8_t* p_sc = nullptr;
    const uint8_t* p_sg = nullptr;
    uint16_t scales_h = 0u;

    if (weight_layout == OFLO_LAYOUT_TILE128_SOA) {
        const uint32_t tile_r = row >> 5;
        const uint32_t lr     = row & 31u;
        const uint32_t tk     = quant_tile128_k(quant_format);
        const uint32_t k_tiles_per_row = cols / tk;
        const uint32_t tbytes = quant_tile128_bytes(quant_format);
        const uint32_t kt     = (tk == 128u) ? (ksub >> 2) : (ksub >> 3);
        sub                   = (tk == 128u) ? (ksub & 3u) : (ksub & 7u);
        const uint8_t* tptr   = base + (static_cast<size_t>(tile_r) * k_tiles_per_row + kt) * tbytes;
        switch (quant_format) {
            case OFLO_QUANT_IQ4_NL:  { const auto* t = reinterpret_cast<const Tile128IQ4NL*>(tptr);  d = fp16_bits_to_f32(t->d[lr][sub]); p_qs = &t->qs[lr][sub * 16u]; break; }
            case OFLO_QUANT_IQ4_XS:  { const auto* t = reinterpret_cast<const Tile128IQ4XS*>(tptr);  d = fp16_bits_to_f32(t->d[lr]); scales_h = t->scales_h[lr]; p_sc = t->scales_l[lr]; p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_IQ3_S:   { const auto* t = reinterpret_cast<const Tile128IQ3S*>(tptr);   d = fp16_bits_to_f32(t->d[lr]); p_sc = t->scales[lr]; p_qh = t->qh[lr]; p_sg = t->signs[lr]; p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_IQ3_XXS: { const auto* t = reinterpret_cast<const Tile128IQ3XXS*>(tptr); d = fp16_bits_to_f32(t->d[lr]); p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_IQ2_XXS: { const auto* t = reinterpret_cast<const Tile128IQ2XXS*>(tptr); d = fp16_bits_to_f32(t->d[lr]); p_qs = reinterpret_cast<const uint8_t*>(t->qs[lr]); break; }
            case OFLO_QUANT_IQ2_XS:  { const auto* t = reinterpret_cast<const Tile128IQ2XS*>(tptr);  d = fp16_bits_to_f32(t->d[lr]); p_sc = t->scales[lr]; p_qs = reinterpret_cast<const uint8_t*>(t->qs[lr]); break; }
            case OFLO_QUANT_IQ2_S:   { const auto* t = reinterpret_cast<const Tile128IQ2S*>(tptr);   d = fp16_bits_to_f32(t->d[lr]); p_sc = t->scales[lr]; p_qh = t->qh[lr]; p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_IQ1_S:   { const auto* t = reinterpret_cast<const Tile128IQ1S*>(tptr);   d = fp16_bits_to_f32(t->d[lr]); p_qh = reinterpret_cast<const uint8_t*>(t->qh[lr]); p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_IQ1_M:   { const auto* t = reinterpret_cast<const Tile128IQ1M*>(tptr);   p_sc = t->scales[lr]; p_qh = t->qh[lr]; p_qs = t->qs[lr]; break; }
            default: break;
        }
    } else {
        const uint32_t qk = quant_block_elems(quant_format);
        const uint32_t bbytes = quant_raw_block_bytes(quant_format);
        const uint32_t blocks_per_row = cols / qk;
        const uint8_t* row_ptr = base + static_cast<size_t>(row) * blocks_per_row * bbytes;
        const uint32_t blk = (qk == 32u) ? ksub : (ksub >> 3);
        sub                = (qk == 32u) ? 0u   : (ksub & 7u);
        const uint8_t* bptr = row_ptr + static_cast<size_t>(blk) * bbytes;
        switch (quant_format) {
            case OFLO_QUANT_IQ4_NL:  { const auto* b = reinterpret_cast<const RawIQ4NL*>(bptr);  d = fp16_bits_to_f32(b->d); p_qs = b->qs; break; }
            case OFLO_QUANT_IQ4_XS:  { const auto* b = reinterpret_cast<const RawIQ4XS*>(bptr);  d = fp16_bits_to_f32(b->d); scales_h = b->scales_h; p_sc = b->scales_l; p_qs = b->qs; break; }
            case OFLO_QUANT_IQ3_S:   { const auto* b = reinterpret_cast<const RawIQ3S*>(bptr);   d = fp16_bits_to_f32(b->d); p_sc = b->scales; p_qh = b->qh; p_sg = b->signs; p_qs = b->qs; break; }
            case OFLO_QUANT_IQ3_XXS: { const auto* b = reinterpret_cast<const RawIQ3XXS*>(bptr); d = fp16_bits_to_f32(b->d); p_qs = b->qs; break; }
            case OFLO_QUANT_IQ2_XXS: { const auto* b = reinterpret_cast<const RawIQ2XXS*>(bptr); d = fp16_bits_to_f32(b->d); p_qs = reinterpret_cast<const uint8_t*>(b->qs); break; }
            case OFLO_QUANT_IQ2_XS:  { const auto* b = reinterpret_cast<const RawIQ2XS*>(bptr);  d = fp16_bits_to_f32(b->d); p_sc = b->scales; p_qs = reinterpret_cast<const uint8_t*>(b->qs); break; }
            case OFLO_QUANT_IQ2_S:   { const auto* b = reinterpret_cast<const RawIQ2S*>(bptr);   d = fp16_bits_to_f32(b->d); p_sc = b->scales; p_qh = b->qh; p_qs = b->qs; break; }
            case OFLO_QUANT_IQ1_S:   { const auto* b = reinterpret_cast<const RawIQ1S*>(bptr);   d = fp16_bits_to_f32(b->d); p_qh = reinterpret_cast<const uint8_t*>(b->qh); p_qs = b->qs; break; }
            case OFLO_QUANT_IQ1_M:   { const auto* b = reinterpret_cast<const RawIQ1M*>(bptr);   p_sc = b->scales; p_qh = b->qh; p_qs = b->qs; break; }
            default: break;
        }
    }

    switch (quant_format) {
        case OFLO_QUANT_IQ4_NL:
        case OFLO_QUANT_IQ4_XS: {
            float dl = d;
            const uint8_t* qp = p_qs;
            if (quant_format == OFLO_QUANT_IQ4_XS) {
                int32_t ls = static_cast<int32_t>(
                    ((p_sc[sub >> 1] >> (4u * (sub & 1u))) & 0x0Fu) |
                    (((scales_h >> (2u * sub)) & 3u) << 4));
                dl = d * static_cast<float>(ls - 32);
                qp = p_qs + sub * 16u;
            }
            #pragma unroll 1
            for (uint32_t c = 0u; c < 2u; ++c) {
                store8_bf16(c,
                    pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 0] & 0x0Fu)), dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 1] & 0x0Fu))),
                    pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 2] & 0x0Fu)), dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 3] & 0x0Fu))),
                    pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 4] & 0x0Fu)), dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 5] & 0x0Fu))),
                    pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 6] & 0x0Fu)), dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 7] & 0x0Fu))));
                store8_bf16(c + 2u,
                    pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 0] >> 4)), dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 1] >> 4))),
                    pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 2] >> 4)), dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 3] >> 4))),
                    pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 4] >> 4)), dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 5] >> 4))),
                    pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 6] >> 4)), dl * static_cast<float>(iq4nl_val_prmt(qp[c * 8 + 7] >> 4))));
            }
            return;
        }
        case OFLO_QUANT_IQ3_S:
        case OFLO_QUANT_IQ3_XXS: {
            const uint8_t* qp = p_qs + sub * 8u;
            uint32_t aux32 = 0u;
            float db = 0.0f;
            if (quant_format == OFLO_QUANT_IQ3_S) {
                uint8_t sb = p_sc[sub >> 1];
                uint32_t sn = (sub & 1u) ? (sb >> 4) : (sb & 0x0Fu);
                db = d * static_cast<float>(1u + 2u * sn);
            } else {
                const uint8_t* sp = p_qs + 64u + sub * 4u;
                aux32 = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                        (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
                db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            }
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t g1, g2;
                uint8_t sgn;
                if (quant_format == OFLO_QUANT_IQ3_S) {
                    uint8_t hb = p_qh[sub];
                    uint32_t i1 = static_cast<uint32_t>(qp[2u * l + 0u]) | ((static_cast<uint32_t>(hb) << (8u - 2u * l)) & 256u);
                    uint32_t i2 = static_cast<uint32_t>(qp[2u * l + 1u]) | ((static_cast<uint32_t>(hb) << (7u - 2u * l)) & 256u);
                    g1 = __ldg(&k_iq3s_grid[i1]);
                    g2 = __ldg(&k_iq3s_grid[i2]);
                    sgn = p_sg[sub * 4u + l];
                } else {
                    sgn = __ldg(&k_ksigns_iq2xs[(aux32 >> (7u * l)) & 127u]);
                    g1 = __ldg(&k_iq3xxs_grid[qp[2u * l + 0u]]);
                    g2 = __ldg(&k_iq3xxs_grid[qp[2u * l + 1u]]);
                }
                auto sv = [db, sgn] __device__ (uint32_t g, uint32_t bit_off, uint32_t byte_off) -> float {
                    float v = db * static_cast<float>((g >> byte_off) & 0xFFu);
                    return (sgn & (1u << bit_off)) ? -v : v;
                };
                store8_bf16(l,
                    pack_f32x2_to_bf16x2(sv(g1, 0, 0),  sv(g1, 1, 8)),
                    pack_f32x2_to_bf16x2(sv(g1, 2, 16), sv(g1, 3, 24)),
                    pack_f32x2_to_bf16x2(sv(g2, 4, 0),  sv(g2, 5, 8)),
                    pack_f32x2_to_bf16x2(sv(g2, 6, 16), sv(g2, 7, 24)));
            }
            return;
        }
        case OFLO_QUANT_IQ2_XXS:
        case OFLO_QUANT_IQ2_XS:
        case OFLO_QUANT_IQ2_S: {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p_qs) + 4u * sub;
            uint32_t aux0 = 0u, aux1 = 0u;
            float db0 = 0.0f, db1 = 0.0f;
            if (quant_format == OFLO_QUANT_IQ2_XXS) {
                aux0 = static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
                aux1 = static_cast<uint32_t>(p16[2]) | (static_cast<uint32_t>(p16[3]) << 16);
                db0 = db1 = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            } else {
                uint8_t sb = p_sc[sub];
                db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
                db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            }
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint64_t grid = 0ULL;
                uint8_t sgn = 0u;
                if (quant_format == OFLO_QUANT_IQ2_XXS) {
                    grid = __ldg(&k_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu]);
                    sgn  = __ldg(&k_ksigns_iq2xs[(aux1 >> (7u * l)) & 127u]);
                } else if (quant_format == OFLO_QUANT_IQ2_XS) {
                    uint16_t q = p16[l];
                    grid = __ldg(&k_iq2xs_grid[q & 511u]);
                    sgn  = __ldg(&k_ksigns_iq2xs[q >> 9]);
                } else {
                    uint32_t idx = static_cast<uint32_t>(p_qs[sub * 4u + l]) |
                                   ((static_cast<uint32_t>(p_qh[sub]) << (8u - 2u * l)) & 0x300u);
                    grid = __ldg(&k_iq2s_grid[idx]);
                    sgn  = p_qs[32u + sub * 4u + l];
                }
                float db = (l < 2u) ? db0 : db1;
                uint32_t glo = static_cast<uint32_t>(grid);
                uint32_t ghi = static_cast<uint32_t>(grid >> 32);
                auto sv = [db, sgn] __device__ (uint32_t gw, uint32_t bit_off, uint32_t byte_off) -> float {
                    float v = db * static_cast<float>((gw >> byte_off) & 0xFFu);
                    return (sgn & (1u << bit_off)) ? -v : v;
                };
                store8_bf16(l,
                    pack_f32x2_to_bf16x2(sv(glo, 0, 0),  sv(glo, 1, 8)),
                    pack_f32x2_to_bf16x2(sv(glo, 2, 16), sv(glo, 3, 24)),
                    pack_f32x2_to_bf16x2(sv(ghi, 4, 0),  sv(ghi, 5, 8)),
                    pack_f32x2_to_bf16x2(sv(ghi, 6, 16), sv(ghi, 7, 24)));
            }
            return;
        }
        case OFLO_QUANT_IQ1_S:
        case OFLO_QUANT_IQ1_M: {
            float dl0 = 0.0f, dl1 = 0.0f;
            uint16_t h16 = 0u;
            if (quant_format == OFLO_QUANT_IQ1_S) {
                h16 = reinterpret_cast<const uint16_t*>(p_qh)[sub];
                dl0 = dl1 = d * static_cast<float>(2u * ((h16 >> 12) & 7u) + 1u);
            } else {
                uint16_t sc0 = static_cast<uint16_t>(p_sc[0]) | (static_cast<uint16_t>(p_sc[1]) << 8);
                uint16_t sc1 = static_cast<uint16_t>(p_sc[2]) | (static_cast<uint16_t>(p_sc[3]) << 8);
                uint16_t sc2 = static_cast<uint16_t>(p_sc[4]) | (static_cast<uint16_t>(p_sc[5]) << 8);
                uint16_t sc3 = static_cast<uint16_t>(p_sc[6]) | (static_cast<uint16_t>(p_sc[7]) << 8);
                uint16_t db  = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
                float dm     = fp16_bits_to_f32(db);
                uint16_t sp  = (sub < 2u) ? sc0 : ((sub < 4u) ? sc1 : ((sub < 6u) ? sc2 : sc3));
                uint32_t sh  = 6u * (sub & 1u);
                dl0 = dm * static_cast<float>(2u * ((sp >> (sh + 0u)) & 7u) + 1u);
                dl1 = dm * static_cast<float>(2u * ((sp >> (sh + 3u)) & 7u) + 1u);
            }
            const uint8_t* qp = p_qs + sub * 4u;
            const uint8_t* hp = p_qh + sub * 2u;
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t idx;
                float delta;
                if (quant_format == OFLO_QUANT_IQ1_S) {
                    idx   = static_cast<uint32_t>(qp[l]) | (((static_cast<uint32_t>(h16) >> (3u * l)) & 7u) << 8);
                    delta = (h16 & 0x8000u) ? -kIq1sDelta : kIq1sDelta;
                } else {
                    uint8_t hb = hp[l >> 1];
                    idx   = static_cast<uint32_t>(qp[l]) | (((static_cast<uint32_t>(hb) << ((l & 1u) ? 4u : 8u)) & 0x700u));
                    delta = (hb & ((l & 1u) ? 0x80u : 0x08u)) ? -kIq1sDelta : kIq1sDelta;
                }
                uint32_t g32 = __ldg(&k_iq1s_grid_gpu[idx]);
                float dl = (l < 2u) ? dl0 : dl1;
                auto uv = [dl, delta] __device__ (uint32_t nib) -> float {
                    return dl * (static_cast<float>(static_cast<int32_t>(nib) - 1) + delta);
                };
                store8_bf16(l,
                    pack_f32x2_to_bf16x2(uv((g32 >>  0) & 0x0Fu), uv((g32 >>  8) & 0x0Fu)),
                    pack_f32x2_to_bf16x2(uv((g32 >> 16) & 0x0Fu), uv((g32 >> 24) & 0x0Fu)),
                    pack_f32x2_to_bf16x2(uv((g32 >>  4) & 0x0Fu), uv((g32 >> 12) & 0x0Fu)),
                    pack_f32x2_to_bf16x2(uv((g32 >> 20) & 0x0Fu), uv((g32 >> 28) & 0x0Fu)));
            }
            return;
        }
        default: {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) store8_bf16(c, 0u, 0u, 0u, 0u);
            return;
        }
    }
}

// 2D L2-locality swizzled persistent tile coordinate decoder (GROUP_M = 8)
__device__ __forceinline__ void decode_persistent_tile_2d(
    uint32_t tile_idx, uint32_t tiles_m, uint32_t tiles_n, uint32_t& tm, uint32_t& tn) {
    constexpr uint32_t GROUP_M = 8u;
    const uint32_t tiles_per_group = GROUP_M * tiles_n;
    const uint32_t group_id        = tile_idx / tiles_per_group;
    const uint32_t first_m         = group_id * GROUP_M;
    const uint32_t group_size_m    = min(GROUP_M, tiles_m - first_m);
    const uint32_t idx_in_group    = tile_idx - group_id * tiles_per_group;
    tm = first_m + (idx_in_group % group_size_m);
    tn = idx_in_group / group_size_m;
}

#else
__device__ __forceinline__ uint32_t pack_bf16x2_sm100(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
#endif

} // namespace

// ---------------------------------------------------------------------------
// 1. Datacenter Blackwell 8.0 TB/s HBM3e Coalesced Decode GEMV
//    Grid: (ceil(rows / (4 * warps_per_cta))), Block: (32 * warps_per_cta = 128)
//    Zero w32[32] register bloat, 128-bit streaming weight loads (`ld.global.cs.v4.u32`),
//    L2-cached 128-bit activation loads (`ld.global.nc.v4.u32`), 2x K-unrolling.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 6)
void oflo_gemv_sm100(OfloGemvDesc desc) {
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
    const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w_ptr);

    const uint32_t n_sub32 = desc.cols >> 5;
    const bool is_tile128  = (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA);
    const uint32_t tile_r  = row >> 5;
    const uint32_t lr      = row & 31u;
    float acc = 0.0f;

    switch (desc.quant_format) {
        case OFLO_QUANT_Q8_0: {
            if (is_tile128) {
                const uint32_t kt_stride = desc.cols >> 7;
                const uint8_t* row_tile_base = w_base + static_cast<size_t>(tile_r) * kt_stride * OFLO_TILE128_BYTES_Q8_0;
                uint32_t ksub = sub_lane;
                for (; ksub + 8u < n_sub32; ksub += 16u) {
                    const uint32_t kt0 = ksub >> 2, s0 = ksub & 3u;
                    const uint32_t kt1 = (ksub + 8u) >> 2, s1 = (ksub + 8u) & 3u;
                    const auto* t0 = reinterpret_cast<const Tile128Q8_0*>(row_tile_base + static_cast<size_t>(kt0) * OFLO_TILE128_BYTES_Q8_0);
                    const auto* t1 = reinterpret_cast<const Tile128Q8_0*>(row_tile_base + static_cast<size_t>(kt1) * OFLO_TILE128_BYTES_Q8_0);
                    acc += dot_q8_0_sub32_vec(fp16_bits_to_f32(t0->d[lr][s0]), &t0->qs[lr][s0 * 32u], x_ptr, ksub * 32u, desc.x_dtype, true);
                    acc += dot_q8_0_sub32_vec(fp16_bits_to_f32(t1->d[lr][s1]), &t1->qs[lr][s1 * 32u], x_ptr, (ksub + 8u) * 32u, desc.x_dtype, true);
                }
                for (; ksub < n_sub32; ksub += 8u) {
                    const uint32_t kt = ksub >> 2, s = ksub & 3u;
                    const auto* t = reinterpret_cast<const Tile128Q8_0*>(row_tile_base + static_cast<size_t>(kt) * OFLO_TILE128_BYTES_Q8_0);
                    acc += dot_q8_0_sub32_vec(fp16_bits_to_f32(t->d[lr][s]), &t->qs[lr][s * 32u], x_ptr, ksub * 32u, desc.x_dtype, true);
                }
            } else {
                const uint8_t* rptr = w_base + static_cast<size_t>(row) * n_sub32 * sizeof(RawQ8_0);
                for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                    const auto* b = reinterpret_cast<const RawQ8_0*>(rptr + static_cast<size_t>(ksub) * sizeof(RawQ8_0));
                    acc += dot_q8_0_sub32_vec(fp16_bits_to_f32(b->d), b->qs, x_ptr, ksub * 32u, desc.x_dtype, false);
                }
            }
            break;
        }
        case OFLO_QUANT_Q4_K: {
            if (is_tile128) {
                const uint32_t kt_stride = desc.cols >> 8;
                const uint8_t* row_tile_base = w_base + static_cast<size_t>(tile_r) * kt_stride * OFLO_TILE128_BYTES_Q4_K;
                uint32_t kt = 0u;
                for (; kt + 1u < kt_stride; kt += 2u) {
                    const auto* t0 = reinterpret_cast<const Tile128Q4K*>(row_tile_base + static_cast<size_t>(kt) * OFLO_TILE128_BYTES_Q4_K);
                    const auto* t1 = reinterpret_cast<const Tile128Q4K*>(row_tile_base + static_cast<size_t>(kt + 1u) * OFLO_TILE128_BYTES_Q4_K);
                    acc += dot_q4k_sub32_vec(fp16_bits_to_f32(t0->d[lr]), fp16_bits_to_f32(t0->dmin[lr]), t0->scales[lr], t0->qs[lr], sub_lane,
                                             x_ptr, (kt * 8u + sub_lane) * 32u, desc.x_dtype, true);
                    acc += dot_q4k_sub32_vec(fp16_bits_to_f32(t1->d[lr]), fp16_bits_to_f32(t1->dmin[lr]), t1->scales[lr], t1->qs[lr], sub_lane,
                                             x_ptr, ((kt + 1u) * 8u + sub_lane) * 32u, desc.x_dtype, true);
                }
                for (; kt < kt_stride; ++kt) {
                    const auto* t = reinterpret_cast<const Tile128Q4K*>(row_tile_base + static_cast<size_t>(kt) * OFLO_TILE128_BYTES_Q4_K);
                    acc += dot_q4k_sub32_vec(fp16_bits_to_f32(t->d[lr]), fp16_bits_to_f32(t->dmin[lr]), t->scales[lr], t->qs[lr], sub_lane,
                                             x_ptr, (kt * 8u + sub_lane) * 32u, desc.x_dtype, true);
                }
            } else {
                const uint32_t blks = desc.cols >> 8;
                const uint8_t* rptr = w_base + static_cast<size_t>(row) * blks * sizeof(RawQ4K);
                for (uint32_t blk = 0u; blk < blks; ++blk) {
                    const auto* b = reinterpret_cast<const RawQ4K*>(rptr + static_cast<size_t>(blk) * sizeof(RawQ4K));
                    acc += dot_q4k_sub32_vec(fp16_bits_to_f32(b->d), fp16_bits_to_f32(b->dmin), b->scales, b->qs, sub_lane,
                                             x_ptr, (blk * 8u + sub_lane) * 32u, desc.x_dtype, false);
                }
            }
            break;
        }
        case OFLO_QUANT_Q5_K: {
            if (is_tile128) {
                const uint32_t kt_stride = desc.cols >> 8;
                const uint8_t* row_tile_base = w_base + static_cast<size_t>(tile_r) * kt_stride * OFLO_TILE128_BYTES_Q5_K;
                for (uint32_t kt = 0u; kt < kt_stride; ++kt) {
                    const auto* t = reinterpret_cast<const Tile128Q5K*>(row_tile_base + static_cast<size_t>(kt) * OFLO_TILE128_BYTES_Q5_K);
                    acc += dot_q5k_sub32_vec(fp16_bits_to_f32(t->d[lr]), fp16_bits_to_f32(t->dmin[lr]), t->scales[lr], t->qh[lr], t->qs[lr], sub_lane,
                                             x_ptr, (kt * 8u + sub_lane) * 32u, desc.x_dtype, true);
                }
            } else {
                const uint32_t blks = desc.cols >> 8;
                const uint8_t* rptr = w_base + static_cast<size_t>(row) * blks * sizeof(RawQ5K);
                for (uint32_t blk = 0u; blk < blks; ++blk) {
                    const auto* b = reinterpret_cast<const RawQ5K*>(rptr + static_cast<size_t>(blk) * sizeof(RawQ5K));
                    acc += dot_q5k_sub32_vec(fp16_bits_to_f32(b->d), fp16_bits_to_f32(b->dmin), b->scales, b->qh, b->qs, sub_lane,
                                             x_ptr, (blk * 8u + sub_lane) * 32u, desc.x_dtype, false);
                }
            }
            break;
        }
        case OFLO_QUANT_Q6_K: {
            if (is_tile128) {
                const uint32_t kt_stride = desc.cols >> 8;
                const uint8_t* row_tile_base = w_base + static_cast<size_t>(tile_r) * kt_stride * OFLO_TILE128_BYTES_Q6_K;
                for (uint32_t kt = 0u; kt < kt_stride; ++kt) {
                    const auto* t = reinterpret_cast<const Tile128Q6K*>(row_tile_base + static_cast<size_t>(kt) * OFLO_TILE128_BYTES_Q6_K);
                    acc += dot_q6k_sub32_vec(fp16_bits_to_f32(t->d[lr]), t->scales[lr], t->qh[lr], t->ql[lr], sub_lane,
                                             x_ptr, (kt * 8u + sub_lane) * 32u, desc.x_dtype);
                }
            } else {
                const uint32_t blks = desc.cols >> 8;
                const uint8_t* rptr = w_base + static_cast<size_t>(row) * blks * sizeof(RawQ6K);
                for (uint32_t blk = 0u; blk < blks; ++blk) {
                    const auto* b = reinterpret_cast<const RawQ6K*>(rptr + static_cast<size_t>(blk) * sizeof(RawQ6K));
                    acc += dot_q6k_sub32_vec(fp16_bits_to_f32(b->d), b->scales, b->qh, b->ql, sub_lane,
                                             x_ptr, (blk * 8u + sub_lane) * 32u, desc.x_dtype);
                }
            }
            break;
        }
        case OFLO_QUANT_MXFP4: {
            if (is_tile128) {
                const uint32_t kt_stride = desc.cols >> 7;
                const uint8_t* row_tile_base = w_base + static_cast<size_t>(tile_r) * kt_stride * OFLO_TILE128_BYTES_MXFP4;
                uint32_t ksub = sub_lane;
                for (; ksub + 8u < n_sub32; ksub += 16u) {
                    const uint32_t kt0 = ksub >> 2, s0 = ksub & 3u;
                    const uint32_t kt1 = (ksub + 8u) >> 2, s1 = (ksub + 8u) & 3u;
                    const auto* t0 = reinterpret_cast<const Tile128Mxfp4*>(row_tile_base + static_cast<size_t>(kt0) * OFLO_TILE128_BYTES_MXFP4);
                    const auto* t1 = reinterpret_cast<const Tile128Mxfp4*>(row_tile_base + static_cast<size_t>(kt1) * OFLO_TILE128_BYTES_MXFP4);
                    acc += dot_mxfp4_sub32_vec(t0->e[lr][s0], &t0->qs[lr][s0 * 16u], x_ptr, ksub * 32u, desc.x_dtype, true);
                    acc += dot_mxfp4_sub32_vec(t1->e[lr][s1], &t1->qs[lr][s1 * 16u], x_ptr, (ksub + 8u) * 32u, desc.x_dtype, true);
                }
                for (; ksub < n_sub32; ksub += 8u) {
                    const uint32_t kt = ksub >> 2, s = ksub & 3u;
                    const auto* t = reinterpret_cast<const Tile128Mxfp4*>(row_tile_base + static_cast<size_t>(kt) * OFLO_TILE128_BYTES_MXFP4);
                    acc += dot_mxfp4_sub32_vec(t->e[lr][s], &t->qs[lr][s * 16u], x_ptr, ksub * 32u, desc.x_dtype, true);
                }
            } else {
                const uint8_t* rptr = w_base + static_cast<size_t>(row) * n_sub32 * sizeof(RawMxfp4);
                for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                    const auto* b = reinterpret_cast<const RawMxfp4*>(rptr + static_cast<size_t>(ksub) * sizeof(RawMxfp4));
                    acc += dot_mxfp4_sub32_vec(b->e, b->qs, x_ptr, ksub * 32u, desc.x_dtype, false);
                }
            }
            break;
        }
        case OFLO_QUANT_F32: {
            const float* r = reinterpret_cast<const float*>(w_base) + static_cast<size_t>(row) * desc.cols;
            for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                const uint32_t off = ksub * 32u;
                #pragma unroll
                for (uint32_t j = 0; j < 32u; j += 4u) {
                    uint4 wu = ldg_cs_u128(r + off + j);
                    float4 xv = load_act_f32x4(x_ptr, off + j, desc.x_dtype);
                    acc = fmaf(__uint_as_float(wu.x), xv.x, acc);
                    acc = fmaf(__uint_as_float(wu.y), xv.y, acc);
                    acc = fmaf(__uint_as_float(wu.z), xv.z, acc);
                    acc = fmaf(__uint_as_float(wu.w), xv.w, acc);
                }
            }
            break;
        }
        case OFLO_QUANT_F16:
        case OFLO_QUANT_BF16: {
            const uint16_t* r = reinterpret_cast<const uint16_t*>(w_base) + static_cast<size_t>(row) * desc.cols;
            const bool is_bf16 = (desc.quant_format == OFLO_QUANT_BF16);
            for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                const uint32_t off = ksub * 32u;
                #pragma unroll
                for (uint32_t j = 0; j < 32u; j += 8u) {
                    uint4 wu = ldg_cs_u128(r + off + j);
                    float4 x0 = load_act_f32x4(x_ptr, off + j,      desc.x_dtype);
                    float4 x1 = load_act_f32x4(x_ptr, off + j + 4u, desc.x_dtype);
                    auto cvt = [is_bf16] __device__ (uint16_t b) -> float {
                        return is_bf16 ? bf16_bits_to_f32(b) : fp16_bits_to_f32(b);
                    };
                    acc = fmaf(cvt(static_cast<uint16_t>(wu.x & 0xFFFFu)), x0.x, acc);
                    acc = fmaf(cvt(static_cast<uint16_t>(wu.x >> 16)),     x0.y, acc);
                    acc = fmaf(cvt(static_cast<uint16_t>(wu.y & 0xFFFFu)), x0.z, acc);
                    acc = fmaf(cvt(static_cast<uint16_t>(wu.y >> 16)),     x0.w, acc);
                    acc = fmaf(cvt(static_cast<uint16_t>(wu.z & 0xFFFFu)), x1.x, acc);
                    acc = fmaf(cvt(static_cast<uint16_t>(wu.z >> 16)),     x1.y, acc);
                    acc = fmaf(cvt(static_cast<uint16_t>(wu.w & 0xFFFFu)), x1.z, acc);
                    acc = fmaf(cvt(static_cast<uint16_t>(wu.w >> 16)),     x1.w, acc);
                }
            }
            break;
        }
        case OFLO_QUANT_FP8_E4M3: {
            const uint8_t* r = w_base + static_cast<size_t>(row) * desc.cols;
            for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                const uint32_t off = ksub * 32u;
                uint4 w0 = ldg_cs_u128(r + off);
                uint4 w1 = ldg_cs_u128(r + off + 16u);
                auto dot_fp8x4 = [&] __device__ (uint32_t u, uint32_t j) {
                    float4 xv = load_act_f32x4(x_ptr, off + j, desc.x_dtype);
                    acc = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>(u & 0xFFu)),         xv.x, acc);
                    acc = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((u >> 8) & 0xFFu)),  xv.y, acc);
                    acc = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((u >> 16) & 0xFFu)), xv.z, acc);
                    acc = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>(u >> 24)),           xv.w, acc);
                };
                dot_fp8x4(w0.x, 0u);  dot_fp8x4(w0.y, 4u);  dot_fp8x4(w0.z, 8u);  dot_fp8x4(w0.w, 12u);
                dot_fp8x4(w1.x, 16u); dot_fp8x4(w1.y, 20u); dot_fp8x4(w1.z, 24u); dot_fp8x4(w1.w, 28u);
            }
            break;
        }
        default: {
            for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                acc += dot_iq_sub32_streaming(
                    w_ptr, row, ksub, desc.cols, desc.quant_format, desc.weight_layout,
                    x_ptr, ksub * 32u, desc.x_dtype);
            }
            break;
        }
    }

    const uint32_t group_mask = 0xFFu << (row_in_warp * 8u);
    float sum = sm100_group8_sum(acc, group_mask) * desc.scale;
    if (sub_lane == 0u) {
        float prev = desc.accumulate ? read_act_f32(y_ptr, row, desc.y_dtype) : 0.0f;
        write_act_f32(y_ptr, row, desc.y_dtype, prev + sum);
    }
}

// ---------------------------------------------------------------------------
// 2. Datacenter Blackwell Persistent CTA tcgen05.mma + Double-Buffered TMEM
//    Accumulator + TMA Async Bulk Load Pipeline GEMM
//
//    Tile: BM = 128, BN = 64, BK = 32 (SWIZZLE_64B, 2-stage SMEM K-pipeline)
//    TMEM: 128 columns = 2 x 64 FP32 double-buffered Layout D accumulators
//          (4 concurrent CTAs/SM = 512/512 TMEM columns = 100% TMEM occupancy!)
//    SMEM: sA[2][128][32] (16 KiB) + sB[2][64][32] (8 KiB) + sTmaA[16 KiB] + mbarriers
//          = ~40.1 KiB static SMEM (< 48 KiB limit, 4 CTAs/SM in 228 KiB SMEM!)
//    Grid: Supports persistent (num_sms, 1, 1), gemm (ceil(N/32), ceil(M/64), 1),
//          and gemv_batch (ceil(N/16), 1, 1) launch grids transparently.
//    Block: (128) threads = 4 warps (each warp owns 32 TMEM lanes in Layout D!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void oflo_gemm_tcgen05_sm100(OfloGemmDesc desc) {
    if (desc.m == 0u || desc.n == 0u || desc.k == 0u) return;

#if OFLO_HAS_SM100A_TCGEN05
    constexpr uint32_t BM       = 128u;
    constexpr uint32_t BN       = 64u;
    constexpr uint32_t BK       = 32u;
    constexpr uint32_t K_STAGES = 2u;

    const uint32_t tiles_m     = (desc.m + BM - 1u) / BM;
    const uint32_t tiles_n     = (desc.n + BN - 1u) / BN;
    const uint32_t total_tiles = tiles_m * tiles_n;
    const uint32_t cta_id      = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t total_ctas  = gridDim.x * gridDim.y;

    // Early CTA-uniform exit BEFORE allocating TMEM when grid exceeds tile count
    if (cta_id >= total_tiles) return;

    // 40 KiB total static SMEM (< 48 KiB default limit, 1024B-aligned for SWIZZLE_64B base_offset=0)
    __shared__ alignas(1024) uint16_t sA[K_STAGES][BM][BK]; // 16,384 B
    __shared__ alignas(1024) uint16_t sB[K_STAGES][BN][BK]; //  8,192 B
    __shared__ alignas(1024) uint8_t  sTmaA[BM * BK * 4u];  // 16,384 B (holds 128x32 F32/BF16/F16/FP8)

    __shared__ uint32_t s_tmem_base;
    __shared__ alignas(8) uint64_t s_mbar_tma;
    __shared__ alignas(8) uint64_t s_mbar_mma_done[K_STAGES];
    __shared__ alignas(8) uint64_t s_mbar_acc_full[2];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* a_ptr = reinterpret_cast<const void*>(desc.a_ptr);
    void*       c_ptr = reinterpret_cast<void*>(desc.c_ptr);

    // Allocate 128 columns of datacenter TMEM once for persistent CTA lifetime:
    //   buffer 0: cols [0..63], buffer 1: cols [64..127] (double-buffered Layout D!)
    if (warp == 0u) {
        tcgen05_alloc_cta1(&s_tmem_base, 128u);
        tcgen05_relinquish_alloc_permit_cta1();
    }
    if (warp == 0u && sm100_elect_one_sync()) {
        sm100_mbar_init(&s_mbar_tma, 1u);
        sm100_mbar_init(&s_mbar_mma_done[0], 1u);
        sm100_mbar_init(&s_mbar_mma_done[1], 1u);
        sm100_mbar_init(&s_mbar_acc_full[0], 1u);
        sm100_mbar_init(&s_mbar_acc_full[1], 1u);
        sm100_fence_mbar_init();
    }
    __syncthreads();

    const uint32_t tmem_base = s_tmem_base;
    const uint32_t idesc     = make_tcgen05_idesc_bf16_m128n64();

    const uint32_t a_elem_bytes   = (desc.a_dtype == OFLO_ACT_F32) ? 4u : ((desc.a_dtype == OFLO_ACT_FP8_E4M3) ? 1u : 2u);
    const uint32_t a_row_bytes    = desc.k * a_elem_bytes;
    const uint32_t a_chunk_bytes  = BK * a_elem_bytes; // 128B (F32), 64B (F16/BF16), 32B (FP8)
    const bool     tma_a_aligned  = ((desc.a_ptr & 15ULL) == 0ULL) && ((a_row_bytes & 15u) == 0u);
    const uint32_t num_k_tiles    = (desc.k + BK - 1u) / BK;

    // Pure bitmask/scalar pipeline phase state (ZERO local stack frame!)
    uint32_t tma_phase         = 0u;
    uint32_t mma_phase_mask    = 0u; // bit 0 = stage 0 phase, bit 1 = stage 1 phase
    uint32_t mma_inflight_mask = 0u; // bit 0 = stage 0 active, bit 1 = stage 1 active
    uint32_t acc_phase_mask    = 0u; // bit 0 = acc buf 0 phase, bit 1 = acc buf 1 phase
    uint32_t k_stage           = 0u;

    bool     has_prev          = false;
    uint32_t prev_tile_m       = 0u;
    uint32_t prev_tile_n       = 0u;
    uint32_t prev_acc_buf      = 0u;

    // Epilogue helper: drains Layout D TMEM accumulator buffer `acc_buf` -> global C
    // Each warp w (0..3) reads ONLY its legal 32-lane TMEM slice [w*32 .. w*32+31] via x8 loads!
    auto drain_tmem_epilogue = [&] __device__ (uint32_t acc_buf, uint32_t out_tile_m, uint32_t out_tile_n) {
        const uint32_t ph = (acc_phase_mask >> acc_buf) & 1u;
        sm100_mbar_wait_parity(&s_mbar_acc_full[acc_buf], ph);
        acc_phase_mask ^= (1u << acc_buf);
        tcgen05_fence_after_thread_sync();

        const uint32_t lm = warp * 32u + lane;
        const uint32_t gm = out_tile_m + lm;
        const uint32_t tmem_row_base = tmem_base + acc_buf * 64u + ((warp * 32u) << 16);

        #pragma unroll 1
        for (uint32_t c8 = 0u; c8 < BN; c8 += 8u) {
            uint32_t regs[8];
            sm100_tcgen05_ld_32x32b_x8(tmem_row_base + c8, regs);
            tcgen05_wait_ld();

            if (gm < desc.m) {
                const uint32_t gn_base = out_tile_n + c8;
                if (desc.c_dtype == OFLO_ACT_F32 && !desc.accumulate && gn_base + 8u <= desc.n) {
                    float* dst = reinterpret_cast<float*>(c_ptr) + static_cast<size_t>(gm) * desc.n + gn_base;
                    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                        *reinterpret_cast<float4*>(dst + 0u) = make_float4(
                            desc.alpha * __uint_as_float(regs[0]),
                            desc.alpha * __uint_as_float(regs[1]),
                            desc.alpha * __uint_as_float(regs[2]),
                            desc.alpha * __uint_as_float(regs[3]));
                        *reinterpret_cast<float4*>(dst + 4u) = make_float4(
                            desc.alpha * __uint_as_float(regs[4]),
                            desc.alpha * __uint_as_float(regs[5]),
                            desc.alpha * __uint_as_float(regs[6]),
                            desc.alpha * __uint_as_float(regs[7]));
                        continue;
                    }
                }
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint32_t gn = gn_base + j;
                    if (gn < desc.n) {
                        const uint32_t idx = gm * desc.n + gn;
                        float val = desc.alpha * __uint_as_float(regs[j]);
                        if (desc.accumulate) {
                            val += read_act_f32(c_ptr, idx, desc.c_dtype) * desc.beta;
                        }
                        write_act_f32(c_ptr, idx, desc.c_dtype, val);
                    }
                }
            }
        }
        tcgen05_fence_before_thread_sync();
    };

    // Persistent CTA outer tile loop with double-buffered TMEM accumulator overlap!
    uint32_t iter = 0u;
    for (uint32_t tile_idx = cta_id; tile_idx < total_tiles; tile_idx += total_ctas, ++iter) {
        uint32_t tm, tn;
        decode_persistent_tile_2d(tile_idx, tiles_m, tiles_n, tm, tn);
        const uint32_t tile_m   = tm * BM;
        const uint32_t tile_n   = tn * BN;
        const uint32_t valid_m  = min(BM, desc.m - tile_m);
        const uint32_t acc_buf  = iter & 1u;
        const uint32_t tmem_d   = tmem_base + acc_buf * 64u;

        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            const uint32_t k_base   = kt * BK;
            const uint32_t s        = k_stage;
            const uint32_t s_bit    = 1u << s;
            const bool     full_k   = (k_base + BK <= desc.k);
            const bool     use_tma  = tma_a_aligned && full_k;

            // Ensure prior tcgen05.mma using SMEM stage `s` has finished reading it
            if (mma_inflight_mask & s_bit) {
                sm100_mbar_wait_parity(&s_mbar_mma_done[s], (mma_phase_mask >> s) & 1u);
                mma_phase_mask ^= s_bit;
                mma_inflight_mask &= ~s_bit;
            }

            // Stage A async TMA bulk transfer from HBM3e -> sTmaA (single elected thread!)
            if (use_tma) {
                if (warp == 0u && sm100_elect_one_sync()) {
                    const uint32_t total_tx = valid_m * a_chunk_bytes;
                    sm100_mbar_arrive_expect_tx(&s_mbar_tma, total_tx);
                    const uint8_t* a_gmem = reinterpret_cast<const uint8_t*>(a_ptr)
                                          + static_cast<size_t>(tile_m) * a_row_bytes
                                          + static_cast<size_t>(k_base) * a_elem_bytes;
                    for (uint32_t r = 0u; r < valid_m; ++r) {
                        sm100_tma_bulk_g2s(
                            sTmaA + r * a_chunk_bytes,
                            a_gmem + static_cast<size_t>(r) * a_row_bytes,
                            a_chunk_bytes,
                            &s_mbar_tma);
                    }
                }
            }

            // OVERLAP #1: On kt == 0 of persistent tile iter > 0, drain previous tile's
            // TMEM accumulator buffer `prev_acc_buf` WHILE TMA fetches kt=0 of current tile!
            if (kt == 0u && has_prev) {
                drain_tmem_epilogue(prev_acc_buf, prev_tile_m, prev_tile_n);
                has_prev = false;
            }

            // OVERLAP #2: While TMA engine streams A from HBM3e into sTmaA AND prior MMA runs
            // on stage (s ^ 1), threads 0..63 fused-dequant W[BN=64, BK=32] -> SWIZZLE_64B sB[s]!
            if (tid < BN) {
                const uint32_t gn = tile_n + tid;
                if (gn < desc.n && full_k) {
                    dequant_sub32_to_smem_bf16_swiz64(
                        w_ptr, gn, kt, desc.k, desc.quant_format, desc.weight_layout,
                        &sB[s][tid][0], tid);
                } else {
                    #pragma unroll 1
                    for (uint32_t lk = 0u; lk < BK; ++lk) {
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
                        sB[s][tid][swiz64_bf16_col(tid, lk)] = bv;
                    }
                }
            }

            // Finish A -> SWIZZLE_64B sA[s] (from TMA staging buffer when aligned, else direct)
            if (use_tma) {
                sm100_mbar_wait_parity(&s_mbar_tma, tma_phase);
                tma_phase ^= 1u;

                // 128 threads, 1 thread per row of BM=128 -> 4 vectorized 16B swizzled stores!
                const uint32_t swiz_mask = ((tid >> 1) & 3u) << 3;
                if (tid < valid_m) {
                    if (desc.a_dtype == OFLO_ACT_BF16) {
                        const uint16_t* src = reinterpret_cast<const uint16_t*>(sTmaA + tid * 64u);
                        #pragma unroll
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            uint4 u = *reinterpret_cast<const uint4*>(src + c * 8u);
                            *reinterpret_cast<uint4*>(&sA[s][tid][(c * 8u) ^ swiz_mask]) = u;
                        }
                    } else if (desc.a_dtype == OFLO_ACT_F32) {
                        const float* src = reinterpret_cast<const float*>(sTmaA + tid * 128u);
                        #pragma unroll
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            float4 f0 = *reinterpret_cast<const float4*>(src + c * 8u + 0u);
                            float4 f1 = *reinterpret_cast<const float4*>(src + c * 8u + 4u);
                            uint4 u = make_uint4(
                                pack_f32x2_to_bf16x2(f0.x, f0.y),
                                pack_f32x2_to_bf16x2(f0.z, f0.w),
                                pack_f32x2_to_bf16x2(f1.x, f1.y),
                                pack_f32x2_to_bf16x2(f1.z, f1.w));
                            *reinterpret_cast<uint4*>(&sA[s][tid][(c * 8u) ^ swiz_mask]) = u;
                        }
                    } else if (desc.a_dtype == OFLO_ACT_F16) {
                        const uint16_t* src = reinterpret_cast<const uint16_t*>(sTmaA + tid * 64u);
                        #pragma unroll 1
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            uint4 u = make_uint4(
                                pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 0]), fp16_bits_to_f32(src[c * 8 + 1])),
                                pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 2]), fp16_bits_to_f32(src[c * 8 + 3])),
                                pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 4]), fp16_bits_to_f32(src[c * 8 + 5])),
                                pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 6]), fp16_bits_to_f32(src[c * 8 + 7])));
                            *reinterpret_cast<uint4*>(&sA[s][tid][(c * 8u) ^ swiz_mask]) = u;
                        }
                    } else {
                        const uint8_t* src = sTmaA + tid * 32u;
                        #pragma unroll 1
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            uint4 u = make_uint4(
                                pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 0]), fp8_e4m3_to_f32(src[c * 8 + 1])),
                                pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 2]), fp8_e4m3_to_f32(src[c * 8 + 3])),
                                pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 4]), fp8_e4m3_to_f32(src[c * 8 + 5])),
                                pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 6]), fp8_e4m3_to_f32(src[c * 8 + 7])));
                            *reinterpret_cast<uint4*>(&sA[s][tid][(c * 8u) ^ swiz_mask]) = u;
                        }
                    }
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    #pragma unroll 1
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        *reinterpret_cast<uint4*>(&sA[s][tid][(c * 8u) ^ swiz_mask]) = z;
                    }
                }
            } else {
                // Unaligned or tail-K safe direct load into SWIZZLE_64B sA[s]
                const uint32_t gm = tile_m + tid;
                #pragma unroll 1
                for (uint32_t lk = 0u; lk < BK; ++lk) {
                    const uint32_t gk = k_base + lk;
                    uint16_t bv = (gm < desc.m && gk < desc.k)
                        ? f32_to_bf16_bits(read_act_f32(a_ptr, gm * desc.k + gk, desc.a_dtype))
                        : 0u;
                    sA[s][tid][swiz64_bf16_col(tid, lk)] = bv;
                }
            }

            __syncthreads();
            tcgen05_fence_after_thread_sync();

            // Single elected leader thread issues 2x asynchronous tcgen05.mma (M=128, N=64, K=16)
            if (warp == 0u && sm100_elect_one_sync()) {
                const uint64_t ca0 = make_tcgen05_smem_desc_swiz64(&sA[s][0][0]);
                const uint64_t ca1 = make_tcgen05_smem_desc_swiz64(&sA[s][0][16]);
                const uint64_t cb0 = make_tcgen05_smem_desc_swiz64(&sB[s][0][0]);
                const uint64_t cb1 = make_tcgen05_smem_desc_swiz64(&sB[s][0][16]);
                tcgen05_mma_cta1_f16(tmem_d, ca0, cb0, idesc, (kt > 0u) ? 1u : 0u);
                tcgen05_mma_cta1_f16(tmem_d, ca1, cb1, idesc, 1u);
                tcgen05_commit_mbar(&s_mbar_mma_done[s]);
                if (kt + 1u == num_k_tiles) {
                    tcgen05_commit_mbar(&s_mbar_acc_full[acc_buf]);
                }
            }
            mma_inflight_mask |= s_bit;
            k_stage ^= 1u;
        }

        // Record completed tile for overlapped epilogue drain during next persistent tile!
        has_prev     = true;
        prev_tile_m  = tile_m;
        prev_tile_n  = tile_n;
        prev_acc_buf = acc_buf;
    }

    // Drain final TMEM accumulator buffer before deallocating TMEM
    if (has_prev) {
        drain_tmem_epilogue(prev_acc_buf, prev_tile_m, prev_tile_n);
    }

    // Ensure all in-flight MMA commits have completed before TMEM deallocation
    if (mma_inflight_mask & 1u) {
        sm100_mbar_wait_parity(&s_mbar_mma_done[0], mma_phase_mask & 1u);
    }
    if (mma_inflight_mask & 2u) {
        sm100_mbar_wait_parity(&s_mbar_mma_done[1], (mma_phase_mask >> 1) & 1u);
    }

    __syncthreads();
    if (warp == 0u) {
        tcgen05_dealloc_cta1(tmem_base, 128u);
    }
#else
    // Virtual / non-sm100a BF16 mma.sync fallback
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 32u;
    __shared__ alignas(128) uint16_t sA[BM][BK + 8u];
    __shared__ alignas(128) uint16_t sB[BN][BK + 8u];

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
    const uint32_t num_k_tiles = (desc.k + BK - 1u) / BK;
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
