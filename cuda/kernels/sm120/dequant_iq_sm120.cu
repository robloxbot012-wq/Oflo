// Oflo v8 Blackwell sm_120 Zero-Bank-Conflict IQ Dequant & High-Bandwidth IQ GEMV (W1-S10b)
//
// Architecture (v4 — 32-Lane-Along-K, 4-Rows-Per-Warp Register-Reused `x` + 4.1 KiB SMEM LUT):
// - ZERO tcgen05 or TMEM instructions (strict sm_120 / sm_121 purity).
// - Zero stack/local spills (`STACK:0 LOCAL:0`) and compact register usage (`<= 64 regs/thread`,
//   8 CTAs/SM = 32 warps/SM on RTX 5080) + compact L1-I-resident SASS.
// - Eliminates the 8-way L1 cache-line/bank replay wall on `x`:
//     * All 32 warp lanes cooperate along K=256 (`s = lane >> 2`, `w = lane & 3`), loading ONLY
//       2 `float4`s of `x` per warp-tile and reusing them across all 4 rows (`acc0..acc3`) in
//       registers (4x fewer `x` loads, 16x less L1 pressure, 100% coalesced 32B/64B/128B weight
//       sector loads, zero `__syncthreads()` inside the K-loop!).
// - Zero-bank-conflict LUTs packed inside a single 4,224 B (~4.1 KiB) SMEM union:
//     * IQ4_XS / IQ4_NL: 1-register warp-shuffle FP32 LUT (`__shfl_sync(..., 16)`), 0 SMEM, 0 I2F.
//     * IQ3_S:           4 KiB pre-unpacked `half2x2[512]` SMEM LUT (LDS.64, 0 PRMT, 0 FADD, 0 I2F).
//     * IQ2_XXS:         4 KiB pre-unpacked `half2x4[256]` + 128 B `ksigns[128]` SMEM LUT (0 I2F).
//     * IQ1_S / IQ1_M:   4 KiB 2-bit IEEE-754 `{-2,0,+2}` `uint16_t[2048]` SMEM LUT (0 PRMT, 0 FADD,
//                        0 I2F) + 4x-reused `sx` + 2x K-unroll.
// - 100% warp-uniform for arbitrary `rows % 4 != 0` and odd K-tiles, 0-ULP `oflo_dequant_to_f32_sm120`,
//   and 0.00e0 bit-exact `RawGguf` `batch == single` parity.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_fp16.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

static constexpr float kIq1sDelta2 = 0.25f; // 2.0f * kIq1sDelta (matches exact {-2,0,+2} unpack)

static const __device__ float k_iq4nl_f32[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

__device__ __forceinline__ float iq_group8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float iq_warp32_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ uint2 ldg_cs_u64(const void* ptr) {
    uint2 v;
    asm volatile(
        "ld.global.cs.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint32_t ldg_cs_u32(const void* ptr) {
    uint32_t v;
    asm volatile(
        "ld.global.cs.u32 %0, [%1];"
        : "=r"(v)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint16_t ldg_cs_u16(const void* ptr) {
    uint16_t v;
    asm volatile(
        "ld.global.cs.u16 %0, [%1];"
        : "=h"(v)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint8_t ldg_cs_u8(const void* ptr) {
    uint32_t v;
    asm volatile(
        "ld.global.cs.u8 %0, [%1];"
        : "=r"(v)
        : "l"(ptr)
    );
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ float4 ldg_nc_f4(const float* ptr) {
    float4 v;
    asm volatile(
        "ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr)
    );
    return v;
}

// ---------------------------------------------------------------------------
// Fast 8-Element Register-Reused Dot Helpers (32 Lanes Along K, 4 Rows/Thread)
// ---------------------------------------------------------------------------

// IQ4_XS / IQ4_NL: 4 bytes (`uint32_t word`) -> 8 elements via 1-reg warp-shuffle FP32 LUT
__device__ __forceinline__ float dot_iq4_u32_shfl(
    uint32_t word, float lut_f32, float4 xlo, float4 xhi) {
    float a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32,  word        & 0xFu, 16), xlo.x, 0.0f);
    float a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, (word >>  4) & 0xFu, 16), xhi.x, 0.0f);
    a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, (word >>  8) & 0xFu, 16), xlo.y, a0);
    a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, (word >> 12) & 0xFu, 16), xhi.y, a1);
    a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, (word >> 16) & 0xFu, 16), xlo.z, a0);
    a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, (word >> 20) & 0xFu, 16), xhi.z, a1);
    a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, (word >> 24) & 0xFu, 16), xlo.w, a0);
    a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32,  word >> 28,         16), xhi.w, a1);
    return a0 + a1;
}

// IQ4_XS scale decode for row `lr` and sub-block `s` (0..7)
__device__ __forceinline__ float iq4xs_row_scale(
    const Tile128IQ4XS& t, uint32_t lr, uint32_t s) {
    const uint16_t d_b = __ldg(&t.d[lr]);
    const uint16_t sh  = __ldg(&t.scales_h[lr]);
    const uint8_t  sl  = __ldg(&t.scales_l[lr][s >> 1]);
    const int32_t  ls  = static_cast<int32_t>(
        ((sl >> (4u * (s & 1u))) & 0x0Fu) | (((sh >> (2u * s)) & 3u) << 4));
    return fp16_bits_to_f32(d_b) * static_cast<float>(ls - 32);
}

// IQ3_S: 8 elements from pre-unpacked `uint2 (half2x2) s_grid_h4[512]` (4 KiB SMEM -> LDS.64, 2x fewer bank conflicts, 0 I2F)
__device__ __forceinline__ float dot_iq3s_h4_8(
    uint16_t q16, uint32_t sgn, uint32_t hb, uint32_t l,
    const uint2* __restrict__ s_grid_h4, float4 xa, float4 xc) {
    const uint32_t idx1 = (static_cast<uint32_t>(q16) & 0xFFu) | ((hb << (8u - 2u * l)) & 256u);
    const uint32_t idx2 = (static_cast<uint32_t>(q16) >> 8u)   | ((hb << (7u - 2u * l)) & 256u);
    const uint2 h1 = s_grid_h4[idx1];
    const uint2 h2 = s_grid_h4[idx2];

    const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&h1.x));
    const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&h1.y));
    const float2 g45 = __half22float2(*reinterpret_cast<const __half2*>(&h2.x));
    const float2 g67 = __half22float2(*reinterpret_cast<const __half2*>(&h2.y));

    float a0 = fmaf((sgn & 0x01u) ? -g01.x : g01.x, xa.x, 0.0f);
    float a1 = fmaf((sgn & 0x02u) ? -g01.y : g01.y, xa.y, 0.0f);
    a0 = fmaf((sgn & 0x04u) ? -g23.x : g23.x, xa.z, a0);
    a1 = fmaf((sgn & 0x08u) ? -g23.y : g23.y, xa.w, a1);
    a0 = fmaf((sgn & 0x10u) ? -g45.x : g45.x, xc.x, a0);
    a1 = fmaf((sgn & 0x20u) ? -g45.y : g45.y, xc.y, a1);
    a0 = fmaf((sgn & 0x40u) ? -g67.x : g67.x, xc.z, a0);
    a1 = fmaf((sgn & 0x80u) ? -g67.y : g67.y, xc.w, a1);
    return a0 + a1;
}

__device__ __forceinline__ float iq3s_row_scale(
    const Tile128IQ3S& t, uint32_t lr, uint32_t s) {
    const float    d  = fp16_bits_to_f32(__ldg(&t.d[lr]));
    const uint8_t  sb = __ldg(&t.scales[lr][s >> 1]);
    const uint32_t sn = (s & 1u) ? (sb >> 4) : (sb & 0x0Fu);
    return d * static_cast<float>(1u + 2u * sn);
}

// IQ2_XXS: 8 elements from pre-unpacked `uint4 (half2x4) s_grid_h8[256]` + `ksigns[128]`
__device__ __forceinline__ float dot_iq2xxs_h8_8(
    uint2 q64, uint32_t l,
    const uint4* __restrict__ s_grid_h8, const uint8_t* __restrict__ s_ksigns,
    float4 xa, float4 xc) {
    const uint32_t gidx = (q64.x >> (8u * l)) & 0xFFu;
    const uint32_t sidx = (q64.y >> (7u * l)) & 127u;
    const uint4    h8   = s_grid_h8[gidx];
    const uint32_t sgn  = static_cast<uint32_t>(s_ksigns[sidx]);

    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h8.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h8.y));
    const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&h8.z));
    const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&h8.w));

    float a0 = fmaf((sgn & 0x01u) ? -f01.x : f01.x, xa.x, 0.0f);
    float a1 = fmaf((sgn & 0x02u) ? -f01.y : f01.y, xa.y, 0.0f);
    a0 = fmaf((sgn & 0x04u) ? -f23.x : f23.x, xa.z, a0);
    a1 = fmaf((sgn & 0x08u) ? -f23.y : f23.y, xa.w, a1);
    a0 = fmaf((sgn & 0x10u) ? -f45.x : f45.x, xc.x, a0);
    a1 = fmaf((sgn & 0x20u) ? -f45.y : f45.y, xc.y, a1);
    a0 = fmaf((sgn & 0x40u) ? -f67.x : f67.x, xc.z, a0);
    a1 = fmaf((sgn & 0x80u) ? -f67.y : f67.y, xc.w, a1);
    return a0 + a1;
}

// IQ1_S / IQ1_M: 8-element exact IEEE-754 {-2.0f, 0.0f, +2.0f} 2-bit unpack (0 PRMT, 0 FADD, 0 I2F!)
// Each 2-bit code in `p16`: 11 -> 0xC0000000 (-2.0f), 00 -> 0x00000000 (0.0f), 01 -> 0x40000000 (+2.0f).
// Caller scales by `0.5f * dl` and passes `delta2 = ±0.25f` -> 0-ULP exact power-of-2 scaling!
__device__ __forceinline__ float dot_iq1_p16_reg(
    uint32_t p16, float delta2, float4 xa, float4 xc, float sx) {
    const float v0 = __uint_as_float( p16 << 30);
    const float v1 = __uint_as_float((p16 << 28) & 0xC0000000u);
    const float v2 = __uint_as_float((p16 << 26) & 0xC0000000u);
    const float v3 = __uint_as_float((p16 << 24) & 0xC0000000u);
    const float v4 = __uint_as_float((p16 << 22) & 0xC0000000u);
    const float v5 = __uint_as_float((p16 << 20) & 0xC0000000u);
    const float v6 = __uint_as_float((p16 << 18) & 0xC0000000u);
    const float v7 = __uint_as_float((p16 << 16) & 0xC0000000u);

    float a0 = fmaf(v0, xa.x, fmaf(v2, xa.z, 0.0f));
    float a1 = fmaf(v1, xa.y, fmaf(v3, xa.w, 0.0f));
    a0 = fmaf(v4, xc.x, fmaf(v6, xc.z, a0));
    a1 = fmaf(v5, xc.y, fmaf(v7, xc.w, a1));
    return fmaf(delta2, sx, a0 + a1);
}

__device__ __forceinline__ uint16_t pack_iq1_grid_to_p16(uint32_t g32) {
    uint32_t p = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t byte = (g32 >> (8u * j)) & 0xFFu;
        const uint32_t c_lo = ((byte & 0x0Fu) - 1u) & 3u;
        const uint32_t c_hi = ((byte >> 4u)   - 1u) & 3u;
        p |= (c_lo << (2u * j)) | (c_hi << (2u * (j + 4u)));
    }
    return static_cast<uint16_t>(p);
}

__device__ __forceinline__ float iq1m_row_scale(uint2 sc8, uint32_t s, uint32_t l) {
    const uint32_t sc0 = sc8.x & 0xFFFFu;
    const uint32_t sc1 = sc8.x >> 16;
    const uint32_t sc2 = sc8.y & 0xFFFFu;
    const uint32_t sc3 = sc8.y >> 16;
    const uint16_t d_bits = static_cast<uint16_t>(
        (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
    const float d = fp16_bits_to_f32(d_bits);
    const uint32_t sc_pair = (s < 2u) ? sc0 : ((s < 4u) ? sc1 : ((s < 6u) ? sc2 : sc3));
    const uint32_t shift = 6u * (s & 1u) + 3u * (l >> 1);
    return d * static_cast<float>(2u * ((sc_pair >> shift) & 7u) + 1u);
}

// ---------------------------------------------------------------------------
// Compact Zero-Array Bit-Exact Streaming Fallback for Raw GGUF & Rare IQ Formats
// Keeps `#pragma unroll 1` so cold fallback stays compact (L1-I resident!)
// and preserves exact j = 0..31 FMA order matching `oflo_gemv_batch_sm120` (0.00e0).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float read_x_elem(
    const void* __restrict__ x_ptr, uint32_t idx, uint8_t x_dtype) {
    return (x_dtype == OFLO_ACT_F32)
        ? reinterpret_cast<const float*>(x_ptr)[idx]
        : read_act_f32(x_ptr, idx, x_dtype);
}

__device__ __forceinline__ float stream_iq4_exact(
    float dl, const uint8_t* __restrict__ qptr,
    const void* __restrict__ x_ptr, uint32_t x_off, uint8_t x_dtype, float acc) {
    #pragma unroll 1
    for (uint32_t j = 0u; j < 16u; ++j) {
        float w = dl * static_cast<float>(iq4nl_val_prmt(qptr[j] & 0x0Fu));
        acc = fmaf(w, read_x_elem(x_ptr, x_off + j, x_dtype), acc);
    }
    #pragma unroll 1
    for (uint32_t j = 0u; j < 16u; ++j) {
        float w = dl * static_cast<float>(iq4nl_val_prmt(qptr[j] >> 4));
        acc = fmaf(w, read_x_elem(x_ptr, x_off + j + 16u, x_dtype), acc);
    }
    return acc;
}

__device__ __forceinline__ float stream_iq3s_exact(
    float db, uint8_t hbyte, const uint8_t* __restrict__ qptr, const uint8_t* __restrict__ sptr,
    const void* __restrict__ x_ptr, uint32_t x_off, uint8_t x_dtype, float acc) {
    #pragma unroll 1
    for (uint32_t l = 0u; l < 4u; ++l) {
        uint32_t idx1 = static_cast<uint32_t>(qptr[2u * l + 0u]) | ((static_cast<uint32_t>(hbyte) << (8u - 2u * l)) & 256u);
        uint32_t idx2 = static_cast<uint32_t>(qptr[2u * l + 1u]) | ((static_cast<uint32_t>(hbyte) << (7u - 2u * l)) & 256u);
        uint32_t g1 = __ldg(&k_iq3s_grid[idx1]);
        uint32_t g2 = __ldg(&k_iq3s_grid[idx2]);
        uint8_t sgn = sptr[l];
        #pragma unroll 1
        for (uint32_t j = 0u; j < 4u; ++j) {
            float v1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
            float w1 = db * v1 * ((sgn & (1u << j)) ? -1.0f : 1.0f);
            acc = fmaf(w1, read_x_elem(x_ptr, x_off + 8u * l + j, x_dtype), acc);
        }
        #pragma unroll 1
        for (uint32_t j = 0u; j < 4u; ++j) {
            float v2 = static_cast<float>((g2 >> (8u * j)) & 0xFFu);
            float w2 = db * v2 * ((sgn & (1u << (j + 4u))) ? -1.0f : 1.0f);
            acc = fmaf(w2, read_x_elem(x_ptr, x_off + 8u * l + j + 4u, x_dtype), acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float stream_iq3xxs_exact(
    float d, const uint8_t* __restrict__ qs96, uint32_t sub,
    const void* __restrict__ x_ptr, uint32_t x_off, uint8_t x_dtype, float acc) {
    const uint8_t* qptr   = qs96 + sub * 8u;
    const uint8_t* sc_ptr = qs96 + 64u + sub * 4u;
    uint32_t aux32 = static_cast<uint32_t>(sc_ptr[0]) |
                     (static_cast<uint32_t>(sc_ptr[1]) << 8) |
                     (static_cast<uint32_t>(sc_ptr[2]) << 16) |
                     (static_cast<uint32_t>(sc_ptr[3]) << 24);
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    #pragma unroll 1
    for (uint32_t l = 0u; l < 4u; ++l) {
        uint8_t sgn = __ldg(&k_ksigns_iq2xs[(aux32 >> (7u * l)) & 127u]);
        uint32_t g1 = __ldg(&k_iq3xxs_grid[qptr[2u * l + 0u]]);
        uint32_t g2 = __ldg(&k_iq3xxs_grid[qptr[2u * l + 1u]]);
        #pragma unroll 1
        for (uint32_t j = 0u; j < 4u; ++j) {
            float v1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
            float w1 = db * v1 * ((sgn & (1u << j)) ? -1.0f : 1.0f);
            acc = fmaf(w1, read_x_elem(x_ptr, x_off + 8u * l + j, x_dtype), acc);
        }
        #pragma unroll 1
        for (uint32_t j = 0u; j < 4u; ++j) {
            float v2 = static_cast<float>((g2 >> (8u * j)) & 0xFFu);
            float w2 = db * v2 * ((sgn & (1u << (j + 4u))) ? -1.0f : 1.0f);
            acc = fmaf(w2, read_x_elem(x_ptr, x_off + 8u * l + j + 4u, x_dtype), acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float stream_iq2_grid8_exact(
    uint64_t grid, uint8_t sgn, float db,
    const void* __restrict__ x_ptr, uint32_t x_off, uint8_t x_dtype, float acc) {
    #pragma unroll 1
    for (uint32_t j = 0u; j < 8u; ++j) {
        float gv = static_cast<float>((grid >> (8u * j)) & 0xFFu);
        float w  = db * gv * ((sgn & (1u << j)) ? -1.0f : 1.0f);
        acc = fmaf(w, read_x_elem(x_ptr, x_off + j, x_dtype), acc);
    }
    return acc;
}

__device__ __forceinline__ float stream_iq1_gpu8_exact(
    uint32_t g32, float dl, float delta,
    const void* __restrict__ x_ptr, uint32_t x_off, uint8_t x_dtype, float acc) {
    #pragma unroll 1
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t byte = (g32 >> (8u * j)) & 0xFFu;
        float v0 = static_cast<float>(static_cast<int32_t>(byte & 0x0Fu) - 1);
        acc = fmaf(dl * (v0 + delta), read_x_elem(x_ptr, x_off + j, x_dtype), acc);
    }
    #pragma unroll 1
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t byte = (g32 >> (8u * j)) & 0xFFu;
        float v1 = static_cast<float>(static_cast<int32_t>(byte >> 4) - 1);
        acc = fmaf(dl * (v1 + delta), read_x_elem(x_ptr, x_off + j + 4u, x_dtype), acc);
    }
    return acc;
}

__device__ __forceinline__ float stream_iq_sub32_exact(
    const void* __restrict__ w_ptr, uint32_t row, uint32_t ksub, uint32_t cols,
    uint16_t quant_format, uint8_t weight_layout,
    const void* __restrict__ x_ptr, uint8_t x_dtype, float acc) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(w_ptr);
    const uint32_t x_off = ksub * 32u;
    const bool is_t128 = (weight_layout == OFLO_LAYOUT_TILE128_SOA);
    const uint32_t tile_r = row >> 5;
    const uint32_t lr     = row & 31u;

    if (quant_format == OFLO_QUANT_IQ4_NL) {
        float d;
        const uint8_t* qp;
        if (is_t128) {
            const uint32_t kt = ksub >> 2;
            const uint32_t sub = ksub & 3u;
            const auto* t = reinterpret_cast<const Tile128IQ4NL*>(
                base + (static_cast<size_t>(tile_r) * (cols >> 7) + kt) * OFLO_TILE128_BYTES_IQ4_NL);
            d  = fp16_bits_to_f32(t->d[lr][sub]);
            qp = &t->qs[lr][sub * 16u];
        } else {
            const auto* b = reinterpret_cast<const RawIQ4NL*>(
                base + (static_cast<size_t>(row) * (cols >> 5) + ksub) * sizeof(RawIQ4NL));
            d  = fp16_bits_to_f32(b->d);
            qp = b->qs;
        }
        return stream_iq4_exact(d, qp, x_ptr, x_off, x_dtype, acc);
    }

    const uint32_t blk = ksub >> 3;
    const uint32_t sub = ksub & 7u;
    const uint32_t k_blocks = cols >> 8;
    const uint8_t* p = is_t128
        ? (base + (static_cast<size_t>(tile_r) * k_blocks + blk) * quant_tile128_bytes(quant_format))
        : (base + (static_cast<size_t>(row) * k_blocks + blk) * quant_raw_block_bytes(quant_format));

    switch (quant_format) {
        case OFLO_QUANT_IQ4_XS: {
            float d; uint16_t sh; const uint8_t* sl; const uint8_t* qs;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ4XS*>(p);
                d = fp16_bits_to_f32(t->d[lr]); sh = t->scales_h[lr]; sl = t->scales_l[lr]; qs = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ4XS*>(p);
                d = fp16_bits_to_f32(b->d); sh = b->scales_h; sl = b->scales_l; qs = b->qs;
            }
            int32_t ls = static_cast<int32_t>(
                ((sl[sub >> 1] >> (4u * (sub & 1u))) & 0x0Fu) | (((sh >> (2u * sub)) & 3u) << 4));
            return stream_iq4_exact(d * static_cast<float>(ls - 32), qs + sub * 16u, x_ptr, x_off, x_dtype, acc);
        }
        case OFLO_QUANT_IQ3_S: {
            float d; uint8_t sb; uint8_t hb; const uint8_t* qs; const uint8_t* sg;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ3S*>(p);
                d = fp16_bits_to_f32(t->d[lr]); sb = t->scales[lr][sub >> 1]; hb = t->qh[lr][sub];
                qs = t->qs[lr] + sub * 8u; sg = t->signs[lr] + sub * 4u;
            } else {
                const auto* b = reinterpret_cast<const RawIQ3S*>(p);
                d = fp16_bits_to_f32(b->d); sb = b->scales[sub >> 1]; hb = b->qh[sub];
                qs = b->qs + sub * 8u; sg = b->signs + sub * 4u;
            }
            uint32_t sn = (sub & 1u) ? (sb >> 4) : (sb & 0x0Fu);
            return stream_iq3s_exact(d * static_cast<float>(1u + 2u * sn), hb, qs, sg, x_ptr, x_off, x_dtype, acc);
        }
        case OFLO_QUANT_IQ3_XXS: {
            float d; const uint8_t* qs;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ3XXS*>(p);
                d = fp16_bits_to_f32(t->d[lr]); qs = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ3XXS*>(p);
                d = fp16_bits_to_f32(b->d); qs = b->qs;
            }
            return stream_iq3xxs_exact(d, qs, sub, x_ptr, x_off, x_dtype, acc);
        }
        case OFLO_QUANT_IQ2_XXS: {
            float d; const uint16_t* qp;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ2XXS*>(p);
                d = fp16_bits_to_f32(t->d[lr]); qp = t->qs[lr] + 4u * sub;
            } else {
                const auto* b = reinterpret_cast<const RawIQ2XXS*>(p);
                d = fp16_bits_to_f32(b->d); qp = b->qs + 4u * sub;
            }
            uint32_t aux0 = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 16);
            uint32_t aux1 = static_cast<uint32_t>(qp[2]) | (static_cast<uint32_t>(qp[3]) << 16);
            float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                acc = stream_iq2_grid8_exact(
                    __ldg(&k_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu]),
                    __ldg(&k_ksigns_iq2xs[(aux1 >> (7u * l)) & 127u]),
                    db, x_ptr, x_off + 8u * l, x_dtype, acc);
            }
            return acc;
        }
        case OFLO_QUANT_IQ2_XS: {
            float d; uint8_t sb; const uint16_t* qp;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ2XS*>(p);
                d = fp16_bits_to_f32(t->d[lr]); sb = t->scales[lr][sub]; qp = t->qs[lr] + 4u * sub;
            } else {
                const auto* b = reinterpret_cast<const RawIQ2XS*>(p);
                d = fp16_bits_to_f32(b->d); sb = b->scales[sub]; qp = b->qs + 4u * sub;
            }
            float db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
            float db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint16_t q = qp[l];
                acc = stream_iq2_grid8_exact(
                    __ldg(&k_iq2xs_grid[q & 511u]), __ldg(&k_ksigns_iq2xs[q >> 9]),
                    (l < 2u) ? db0 : db1, x_ptr, x_off + 8u * l, x_dtype, acc);
            }
            return acc;
        }
        case OFLO_QUANT_IQ2_S: {
            float d; uint8_t sb; uint8_t hb; const uint8_t* qp; const uint8_t* sp;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ2S*>(p);
                d = fp16_bits_to_f32(t->d[lr]); sb = t->scales[lr][sub]; hb = t->qh[lr][sub];
                qp = t->qs[lr] + sub * 4u; sp = t->qs[lr] + 32u + sub * 4u;
            } else {
                const auto* b = reinterpret_cast<const RawIQ2S*>(p);
                d = fp16_bits_to_f32(b->d); sb = b->scales[sub]; hb = b->qh[sub];
                qp = b->qs + sub * 4u; sp = b->qs + 32u + sub * 4u;
            }
            float db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
            float db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t idx = static_cast<uint32_t>(qp[l]) | ((static_cast<uint32_t>(hb) << (8u - 2u * l)) & 0x300u);
                acc = stream_iq2_grid8_exact(
                    __ldg(&k_iq2s_grid[idx]), sp[l],
                    (l < 2u) ? db0 : db1, x_ptr, x_off + 8u * l, x_dtype, acc);
            }
            return acc;
        }
        case OFLO_QUANT_IQ1_S: {
            float d; uint16_t h; const uint8_t* qp;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ1S*>(p);
                d = fp16_bits_to_f32(t->d[lr]); h = t->qh[lr][sub]; qp = t->qs[lr] + sub * 4u;
            } else {
                const auto* b = reinterpret_cast<const RawIQ1S*>(p);
                d = fp16_bits_to_f32(b->d); h = b->qh[sub]; qp = b->qs + sub * 4u;
            }
            float dl = d * static_cast<float>(2u * ((h >> 12) & 7u) + 1u);
            float delta = (h & 0x8000u) ? -kIq1sDelta : kIq1sDelta;
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t idx = static_cast<uint32_t>(qp[l]) | (((static_cast<uint32_t>(h) >> (3u * l)) & 7u) << 8);
                acc = stream_iq1_gpu8_exact(__ldg(&k_iq1s_grid_gpu[idx]), dl, delta, x_ptr, x_off + 8u * l, x_dtype, acc);
            }
            return acc;
        }
        case OFLO_QUANT_IQ1_M: {
            const uint8_t* sc; const uint8_t* qp; const uint8_t* hp;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ1M*>(p);
                sc = t->scales[lr]; qp = t->qs[lr] + sub * 4u; hp = t->qh[lr] + sub * 2u;
            } else {
                const auto* b = reinterpret_cast<const RawIQ1M*>(p);
                sc = b->scales; qp = b->qs + sub * 4u; hp = b->qh + sub * 2u;
            }
            uint16_t sc0 = static_cast<uint16_t>(sc[0]) | (static_cast<uint16_t>(sc[1]) << 8);
            uint16_t sc1 = static_cast<uint16_t>(sc[2]) | (static_cast<uint16_t>(sc[3]) << 8);
            uint16_t sc2 = static_cast<uint16_t>(sc[4]) | (static_cast<uint16_t>(sc[5]) << 8);
            uint16_t sc3 = static_cast<uint16_t>(sc[6]) | (static_cast<uint16_t>(sc[7]) << 8);
            uint16_t db = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            float d = fp16_bits_to_f32(db);
            uint16_t sp = (sub < 2u) ? sc0 : ((sub < 4u) ? sc1 : ((sub < 6u) ? sc2 : sc3));
            uint32_t sh = 6u * (sub & 1u);
            float dl1 = d * static_cast<float>(2u * ((sp >> (sh + 0u)) & 7u) + 1u);
            float dl2 = d * static_cast<float>(2u * ((sp >> (sh + 3u)) & 7u) + 1u);
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint8_t hb = hp[l >> 1];
                uint32_t idx = static_cast<uint32_t>(qp[l]) | (((l & 1u) ? (static_cast<uint32_t>(hb) << 4) : (static_cast<uint32_t>(hb) << 8)) & 0x700u);
                float dl = (l < 2u) ? dl1 : dl2;
                float delta = (hb & ((l & 1u) ? 0x80u : 0x08u)) ? -kIq1sDelta : kIq1sDelta;
                acc = stream_iq1_gpu8_exact(__ldg(&k_iq1s_grid_gpu[idx]), dl, delta, x_ptr, x_off + 8u * l, x_dtype, acc);
            }
            return acc;
        }
        default: break;
    }
    return acc;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Standalone Bit-Exact Dequantization Kernel (0 ULP Verification & Utility)
//    Dequantizes weight matrix [rows, cols] from ANY OfloQuantFormat and layout
//    (OFLO_LAYOUT_RAW_GGUF or OFLO_LAYOUT_TILE128_SOA) to FP32 [rows, cols].
//    Grid: (ceil(cols / 256), rows), Block: (8) — 1 thread per 32-elem sub-block
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_dequant_to_f32_sm120(
    const void* __restrict__ src_weights,
    float* __restrict__ dst_f32,
    uint32_t rows,
    uint32_t cols,
    uint16_t quant_format,
    uint8_t weight_layout) {
    const uint32_t row     = blockIdx.y;
    const uint32_t k_sub32 = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || k_sub32 * 32u >= cols) return;

    float vals[32];
    load_dequant_sub32(src_weights, row, k_sub32, cols, quant_format, weight_layout, vals);

    float* out = dst_f32 + static_cast<size_t>(row) * cols + k_sub32 * 32u;
    const uint32_t rem = min(32u, cols - k_sub32 * 32u);
    #pragma unroll
    for (uint32_t i = 0; i < 32u; ++i) {
        if (i < rem) out[i] = vals[i];
    }
}

// ---------------------------------------------------------------------------
// 2. High-Bandwidth Specialized IQ GEMV on sm_120 (`OfloTile128` + Raw GGUF)
//    Covers IQ4_XS, IQ3_S, IQ4_NL, IQ2_XXS, IQ1_S, IQ1_M (plus IQ3_XXS/IQ2_XS/IQ2_S).
//    Grid: (ceil(rows / 16)), Block: (128 = 4 warps, 4 rows/warp)
//    Static SMEM = 4,224 B (~4.1 KiB union) -> 8 CTAs/SM (32 warps/SM) + ~67 KiB L1 cache.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 8) oflo_gemv_iq_sm120(OfloGemvDesc desc) {
    if (desc.rows == 0u || desc.cols == 0u) return;

    // Compact 4,224 B (~4.1 KiB) shared LUT union -> leaves ~67 KiB L1 cache on sm_120!
    __shared__ union {
        uint2    iq3_h4[512];  // 4,096 B (512 x 4 FP16 values -> LDS.64, 0 ULP exact)
        uint16_t iq1_p16[2048];// 4,096 B (2048 x 8 2-bit IEEE-754 {-2,0,+2} codes -> LDS.U16)
        struct {
            uint4   grid_h8[256]; // 4,096 B (256 x 8 FP16 values = 0 ULP exact)
            uint8_t ksigns[128];  //   128 B
        } iq2;
    } s_lut;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t base_row = (blockIdx.x * (blockDim.x >> 5) + warp_id) << 2;

    const void*  w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const float* xf    = reinterpret_cast<const float*>(desc.x_ptr);

    if (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA && desc.x_dtype == OFLO_ACT_F32) {
        const uint32_t qfmt = desc.quant_format;
        const bool is_fast = (qfmt == OFLO_QUANT_IQ4_XS  || qfmt == OFLO_QUANT_IQ4_NL ||
                              qfmt == OFLO_QUANT_IQ3_S   || qfmt == OFLO_QUANT_IQ2_XXS ||
                              qfmt == OFLO_QUANT_IQ1_S   || qfmt == OFLO_QUANT_IQ1_M);
        if (is_fast) {
            const uint32_t last_row = desc.rows - 1u;
            const uint32_t r0 = (base_row + 0u < desc.rows) ? (base_row + 0u) : last_row;
            const uint32_t r1 = (base_row + 1u < desc.rows) ? (base_row + 1u) : last_row;
            const uint32_t r2 = (base_row + 2u < desc.rows) ? (base_row + 2u) : last_row;
            const uint32_t r3 = (base_row + 3u < desc.rows) ? (base_row + 3u) : last_row;
            const uint32_t tile_r = r0 >> 5;
            const uint32_t lr0 = r0 & 31u;
            const uint32_t lr1 = r1 & 31u;
            const uint32_t lr2 = r2 & 31u;
            const uint32_t lr3 = r3 & 31u;

            const uint32_t s = lane >> 2;  // 0..7 sub-block within K=256
            const uint32_t w = lane & 3u;  // 0..3 quarter-sub-block (8 elems/lane)

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            if (qfmt == OFLO_QUANT_IQ4_XS) {
                // Fast Path A: IQ4_XS (32 lanes along K=256, 4 rows/thread, 2x K-unroll)
                const uint32_t k_tiles = desc.cols >> 8;
                const auto* tiles = reinterpret_cast<const Tile128IQ4XS*>(w_ptr)
                    + static_cast<size_t>(tile_r) * k_tiles;
                const float lut_f32 = k_iq4nl_f32[lane & 15u];
                const uint32_t q_off = s * 16u + w * 4u;
                const uint32_t x_off = s * 32u + w * 4u;

                uint32_t kt = 0u;
                for (; kt + 1u < k_tiles; kt += 2u) {
                    const auto& t0 = tiles[kt];
                    const auto& t1 = tiles[kt + 1u];

                    // Prefetch both tiles' coalesced 128B weight lines (8x MLP!)
                    const uint32_t q00 = ldg_cs_u32(t0.qs[lr0] + q_off);
                    const uint32_t q01 = ldg_cs_u32(t0.qs[lr1] + q_off);
                    const uint32_t q02 = ldg_cs_u32(t0.qs[lr2] + q_off);
                    const uint32_t q03 = ldg_cs_u32(t0.qs[lr3] + q_off);

                    const uint32_t q10 = ldg_cs_u32(t1.qs[lr0] + q_off);
                    const uint32_t q11 = ldg_cs_u32(t1.qs[lr1] + q_off);
                    const uint32_t q12 = ldg_cs_u32(t1.qs[lr2] + q_off);
                    const uint32_t q13 = ldg_cs_u32(t1.qs[lr3] + q_off);

                    // Tile 0: load 2 float4s of x ONCE, reuse across all 4 rows
                    const float4 x0lo = ldg_nc_f4(xf + kt * 256u + x_off);
                    const float4 x0hi = ldg_nc_f4(xf + kt * 256u + x_off + 16u);
                    acc0 = fmaf(iq4xs_row_scale(t0, lr0, s), dot_iq4_u32_shfl(q00, lut_f32, x0lo, x0hi), acc0);
                    acc1 = fmaf(iq4xs_row_scale(t0, lr1, s), dot_iq4_u32_shfl(q01, lut_f32, x0lo, x0hi), acc1);
                    acc2 = fmaf(iq4xs_row_scale(t0, lr2, s), dot_iq4_u32_shfl(q02, lut_f32, x0lo, x0hi), acc2);
                    acc3 = fmaf(iq4xs_row_scale(t0, lr3, s), dot_iq4_u32_shfl(q03, lut_f32, x0lo, x0hi), acc3);

                    // Tile 1: load 2 float4s of x ONCE, reuse across all 4 rows
                    const float4 x1lo = ldg_nc_f4(xf + (kt + 1u) * 256u + x_off);
                    const float4 x1hi = ldg_nc_f4(xf + (kt + 1u) * 256u + x_off + 16u);
                    acc0 = fmaf(iq4xs_row_scale(t1, lr0, s), dot_iq4_u32_shfl(q10, lut_f32, x1lo, x1hi), acc0);
                    acc1 = fmaf(iq4xs_row_scale(t1, lr1, s), dot_iq4_u32_shfl(q11, lut_f32, x1lo, x1hi), acc1);
                    acc2 = fmaf(iq4xs_row_scale(t1, lr2, s), dot_iq4_u32_shfl(q12, lut_f32, x1lo, x1hi), acc2);
                    acc3 = fmaf(iq4xs_row_scale(t1, lr3, s), dot_iq4_u32_shfl(q13, lut_f32, x1lo, x1hi), acc3);
                }
                if (kt < k_tiles) {
                    const auto& t0 = tiles[kt];
                    const uint32_t q00 = ldg_cs_u32(t0.qs[lr0] + q_off);
                    const uint32_t q01 = ldg_cs_u32(t0.qs[lr1] + q_off);
                    const uint32_t q02 = ldg_cs_u32(t0.qs[lr2] + q_off);
                    const uint32_t q03 = ldg_cs_u32(t0.qs[lr3] + q_off);
                    const float4 x0lo = ldg_nc_f4(xf + kt * 256u + x_off);
                    const float4 x0hi = ldg_nc_f4(xf + kt * 256u + x_off + 16u);
                    acc0 = fmaf(iq4xs_row_scale(t0, lr0, s), dot_iq4_u32_shfl(q00, lut_f32, x0lo, x0hi), acc0);
                    acc1 = fmaf(iq4xs_row_scale(t0, lr1, s), dot_iq4_u32_shfl(q01, lut_f32, x0lo, x0hi), acc1);
                    acc2 = fmaf(iq4xs_row_scale(t0, lr2, s), dot_iq4_u32_shfl(q02, lut_f32, x0lo, x0hi), acc2);
                    acc3 = fmaf(iq4xs_row_scale(t0, lr3, s), dot_iq4_u32_shfl(q03, lut_f32, x0lo, x0hi), acc3);
                }
            } else if (qfmt == OFLO_QUANT_IQ4_NL) {
                // Fast Path B: IQ4_NL (K=128/tile -> 2 tiles = 256 elems/step, 2x unroll = 512 elems/iter)
                const uint32_t k_tiles = desc.cols >> 7;
                const auto* tiles = reinterpret_cast<const Tile128IQ4NL*>(w_ptr)
                    + static_cast<size_t>(tile_r) * k_tiles;
                const float lut_f32 = k_iq4nl_f32[lane & 15u];
                const uint32_t tile_off = lane >> 4;   // 0 for lanes 0..15, 1 for 16..31
                const uint32_t sub      = s & 3u;      // 0..3 within K=128 tile
                const uint32_t q_off    = sub * 16u + w * 4u;
                const uint32_t x_off    = s * 32u + w * 4u;

                uint32_t kt = 0u;
                for (; kt + 3u < k_tiles; kt += 4u) {
                    const auto& t0 = tiles[kt + tile_off];
                    const auto& t1 = tiles[kt + 2u + tile_off];

                    const uint32_t q00 = ldg_cs_u32(t0.qs[lr0] + q_off);
                    const uint32_t q01 = ldg_cs_u32(t0.qs[lr1] + q_off);
                    const uint32_t q02 = ldg_cs_u32(t0.qs[lr2] + q_off);
                    const uint32_t q03 = ldg_cs_u32(t0.qs[lr3] + q_off);

                    const uint32_t q10 = ldg_cs_u32(t1.qs[lr0] + q_off);
                    const uint32_t q11 = ldg_cs_u32(t1.qs[lr1] + q_off);
                    const uint32_t q12 = ldg_cs_u32(t1.qs[lr2] + q_off);
                    const uint32_t q13 = ldg_cs_u32(t1.qs[lr3] + q_off);

                    const float4 x0lo = ldg_nc_f4(xf + kt * 128u + x_off);
                    const float4 x0hi = ldg_nc_f4(xf + kt * 128u + x_off + 16u);
                    acc0 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr0][sub])), dot_iq4_u32_shfl(q00, lut_f32, x0lo, x0hi), acc0);
                    acc1 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr1][sub])), dot_iq4_u32_shfl(q01, lut_f32, x0lo, x0hi), acc1);
                    acc2 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr2][sub])), dot_iq4_u32_shfl(q02, lut_f32, x0lo, x0hi), acc2);
                    acc3 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr3][sub])), dot_iq4_u32_shfl(q03, lut_f32, x0lo, x0hi), acc3);

                    const float4 x1lo = ldg_nc_f4(xf + (kt + 2u) * 128u + x_off);
                    const float4 x1hi = ldg_nc_f4(xf + (kt + 2u) * 128u + x_off + 16u);
                    acc0 = fmaf(fp16_bits_to_f32(__ldg(&t1.d[lr0][sub])), dot_iq4_u32_shfl(q10, lut_f32, x1lo, x1hi), acc0);
                    acc1 = fmaf(fp16_bits_to_f32(__ldg(&t1.d[lr1][sub])), dot_iq4_u32_shfl(q11, lut_f32, x1lo, x1hi), acc1);
                    acc2 = fmaf(fp16_bits_to_f32(__ldg(&t1.d[lr2][sub])), dot_iq4_u32_shfl(q12, lut_f32, x1lo, x1hi), acc2);
                    acc3 = fmaf(fp16_bits_to_f32(__ldg(&t1.d[lr3][sub])), dot_iq4_u32_shfl(q13, lut_f32, x1lo, x1hi), acc3);
                }
                for (; kt + 1u < k_tiles; kt += 2u) {
                    const auto& t0 = tiles[kt + tile_off];
                    const uint32_t q00 = ldg_cs_u32(t0.qs[lr0] + q_off);
                    const uint32_t q01 = ldg_cs_u32(t0.qs[lr1] + q_off);
                    const uint32_t q02 = ldg_cs_u32(t0.qs[lr2] + q_off);
                    const uint32_t q03 = ldg_cs_u32(t0.qs[lr3] + q_off);
                    const float4 x0lo = ldg_nc_f4(xf + kt * 128u + x_off);
                    const float4 x0hi = ldg_nc_f4(xf + kt * 128u + x_off + 16u);
                    acc0 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr0][sub])), dot_iq4_u32_shfl(q00, lut_f32, x0lo, x0hi), acc0);
                    acc1 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr1][sub])), dot_iq4_u32_shfl(q01, lut_f32, x0lo, x0hi), acc1);
                    acc2 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr2][sub])), dot_iq4_u32_shfl(q02, lut_f32, x0lo, x0hi), acc2);
                    acc3 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr3][sub])), dot_iq4_u32_shfl(q03, lut_f32, x0lo, x0hi), acc3);
                }
                if (kt < k_tiles) {
                    const bool active = (tile_off == 0u);
                    uint32_t q00 = 0u, q01 = 0u, q02 = 0u, q03 = 0u;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float4 x0lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 x0hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (active) {
                        const auto& t0 = tiles[kt];
                        q00 = ldg_cs_u32(t0.qs[lr0] + q_off);
                        q01 = ldg_cs_u32(t0.qs[lr1] + q_off);
                        q02 = ldg_cs_u32(t0.qs[lr2] + q_off);
                        q03 = ldg_cs_u32(t0.qs[lr3] + q_off);
                        d0 = fp16_bits_to_f32(__ldg(&t0.d[lr0][sub]));
                        d1 = fp16_bits_to_f32(__ldg(&t0.d[lr1][sub]));
                        d2 = fp16_bits_to_f32(__ldg(&t0.d[lr2][sub]));
                        d3 = fp16_bits_to_f32(__ldg(&t0.d[lr3][sub]));
                        x0lo = ldg_nc_f4(xf + kt * 128u + x_off);
                        x0hi = ldg_nc_f4(xf + kt * 128u + x_off + 16u);
                    }
                    acc0 = fmaf(d0, dot_iq4_u32_shfl(q00, lut_f32, x0lo, x0hi), acc0);
                    acc1 = fmaf(d1, dot_iq4_u32_shfl(q01, lut_f32, x0lo, x0hi), acc1);
                    acc2 = fmaf(d2, dot_iq4_u32_shfl(q02, lut_f32, x0lo, x0hi), acc2);
                    acc3 = fmaf(d3, dot_iq4_u32_shfl(q03, lut_f32, x0lo, x0hi), acc3);
                }
            } else if (qfmt == OFLO_QUANT_IQ3_S) {
                // Fast Path C: IQ3_S (4 KiB pre-unpacked half2x2[512] SMEM LUT -> LDS.64, 2x fewer bank conflicts!)
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t idx = i * 128u + tid;
                    const uint32_t g = __ldg(&k_iq3s_grid[idx]);
                    __half2 h01 = __floats2half2_rn(static_cast<float>( g        & 0xFFu),
                                                    static_cast<float>((g >>  8) & 0xFFu));
                    __half2 h23 = __floats2half2_rn(static_cast<float>((g >> 16) & 0xFFu),
                                                    static_cast<float>( g >> 24));
                    s_lut.iq3_h4[idx] = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23));
                }
                __syncthreads();

                const uint32_t k_tiles = desc.cols >> 8;
                const auto* tiles = reinterpret_cast<const Tile128IQ3S*>(w_ptr)
                    + static_cast<size_t>(tile_r) * k_tiles;
                const uint32_t q_off = s * 8u + w * 2u;
                const uint32_t sg_off = s * 4u + w;
                const uint32_t x_off = lane * 8u;

                uint32_t kt = 0u;
                for (; kt + 1u < k_tiles; kt += 2u) {
                    const auto& t0 = tiles[kt];
                    const auto& t1 = tiles[kt + 1u];

                    // Issue Tile 0 + Tile 1 coalesced weight loads upfront for maximum MLP
                    const uint16_t q00 = ldg_cs_u16(t0.qs[lr0] + q_off);
                    const uint16_t q01 = ldg_cs_u16(t0.qs[lr1] + q_off);
                    const uint16_t q02 = ldg_cs_u16(t0.qs[lr2] + q_off);
                    const uint16_t q03 = ldg_cs_u16(t0.qs[lr3] + q_off);
                    const uint32_t s00 = ldg_cs_u8(t0.signs[lr0] + sg_off);
                    const uint32_t s01 = ldg_cs_u8(t0.signs[lr1] + sg_off);
                    const uint32_t s02 = ldg_cs_u8(t0.signs[lr2] + sg_off);
                    const uint32_t s03 = ldg_cs_u8(t0.signs[lr3] + sg_off);
                    const uint32_t h00 = ldg_cs_u8(&t0.qh[lr0][s]);
                    const uint32_t h01 = ldg_cs_u8(&t0.qh[lr1][s]);
                    const uint32_t h02 = ldg_cs_u8(&t0.qh[lr2][s]);
                    const uint32_t h03 = ldg_cs_u8(&t0.qh[lr3][s]);

                    const uint16_t q10 = ldg_cs_u16(t1.qs[lr0] + q_off);
                    const uint16_t q11 = ldg_cs_u16(t1.qs[lr1] + q_off);
                    const uint16_t q12 = ldg_cs_u16(t1.qs[lr2] + q_off);
                    const uint16_t q13 = ldg_cs_u16(t1.qs[lr3] + q_off);

                    const float4 x0a = ldg_nc_f4(xf + kt * 256u + x_off);
                    const float4 x0c = ldg_nc_f4(xf + kt * 256u + x_off + 4u);
                    acc0 = fmaf(iq3s_row_scale(t0, lr0, s), dot_iq3s_h4_8(q00, s00, h00, w, s_lut.iq3_h4, x0a, x0c), acc0);
                    acc1 = fmaf(iq3s_row_scale(t0, lr1, s), dot_iq3s_h4_8(q01, s01, h01, w, s_lut.iq3_h4, x0a, x0c), acc1);
                    acc2 = fmaf(iq3s_row_scale(t0, lr2, s), dot_iq3s_h4_8(q02, s02, h02, w, s_lut.iq3_h4, x0a, x0c), acc2);
                    acc3 = fmaf(iq3s_row_scale(t0, lr3, s), dot_iq3s_h4_8(q03, s03, h03, w, s_lut.iq3_h4, x0a, x0c), acc3);

                    const uint32_t s10 = ldg_cs_u8(t1.signs[lr0] + sg_off);
                    const uint32_t s11 = ldg_cs_u8(t1.signs[lr1] + sg_off);
                    const uint32_t s12 = ldg_cs_u8(t1.signs[lr2] + sg_off);
                    const uint32_t s13 = ldg_cs_u8(t1.signs[lr3] + sg_off);
                    const uint32_t h10 = ldg_cs_u8(&t1.qh[lr0][s]);
                    const uint32_t h11 = ldg_cs_u8(&t1.qh[lr1][s]);
                    const uint32_t h12 = ldg_cs_u8(&t1.qh[lr2][s]);
                    const uint32_t h13 = ldg_cs_u8(&t1.qh[lr3][s]);

                    const float4 x1a = ldg_nc_f4(xf + (kt + 1u) * 256u + x_off);
                    const float4 x1c = ldg_nc_f4(xf + (kt + 1u) * 256u + x_off + 4u);
                    acc0 = fmaf(iq3s_row_scale(t1, lr0, s), dot_iq3s_h4_8(q10, s10, h10, w, s_lut.iq3_h4, x1a, x1c), acc0);
                    acc1 = fmaf(iq3s_row_scale(t1, lr1, s), dot_iq3s_h4_8(q11, s11, h11, w, s_lut.iq3_h4, x1a, x1c), acc1);
                    acc2 = fmaf(iq3s_row_scale(t1, lr2, s), dot_iq3s_h4_8(q12, s12, h12, w, s_lut.iq3_h4, x1a, x1c), acc2);
                    acc3 = fmaf(iq3s_row_scale(t1, lr3, s), dot_iq3s_h4_8(q13, s13, h13, w, s_lut.iq3_h4, x1a, x1c), acc3);
                }
                if (kt < k_tiles) {
                    const auto& t0 = tiles[kt];
                    const uint16_t q00 = ldg_cs_u16(t0.qs[lr0] + q_off);
                    const uint16_t q01 = ldg_cs_u16(t0.qs[lr1] + q_off);
                    const uint16_t q02 = ldg_cs_u16(t0.qs[lr2] + q_off);
                    const uint16_t q03 = ldg_cs_u16(t0.qs[lr3] + q_off);
                    const uint32_t s00 = ldg_cs_u8(t0.signs[lr0] + sg_off);
                    const uint32_t s01 = ldg_cs_u8(t0.signs[lr1] + sg_off);
                    const uint32_t s02 = ldg_cs_u8(t0.signs[lr2] + sg_off);
                    const uint32_t s03 = ldg_cs_u8(t0.signs[lr3] + sg_off);
                    const uint32_t h00 = ldg_cs_u8(&t0.qh[lr0][s]);
                    const uint32_t h01 = ldg_cs_u8(&t0.qh[lr1][s]);
                    const uint32_t h02 = ldg_cs_u8(&t0.qh[lr2][s]);
                    const uint32_t h03 = ldg_cs_u8(&t0.qh[lr3][s]);
                    const float4 x0a = ldg_nc_f4(xf + kt * 256u + x_off);
                    const float4 x0c = ldg_nc_f4(xf + kt * 256u + x_off + 4u);
                    acc0 = fmaf(iq3s_row_scale(t0, lr0, s), dot_iq3s_h4_8(q00, s00, h00, w, s_lut.iq3_h4, x0a, x0c), acc0);
                    acc1 = fmaf(iq3s_row_scale(t0, lr1, s), dot_iq3s_h4_8(q01, s01, h01, w, s_lut.iq3_h4, x0a, x0c), acc1);
                    acc2 = fmaf(iq3s_row_scale(t0, lr2, s), dot_iq3s_h4_8(q02, s02, h02, w, s_lut.iq3_h4, x0a, x0c), acc2);
                    acc3 = fmaf(iq3s_row_scale(t0, lr3, s), dot_iq3s_h4_8(q03, s03, h03, w, s_lut.iq3_h4, x0a, x0c), acc3);
                }
            } else if (qfmt == OFLO_QUANT_IQ2_XXS) {
                // Fast Path D: IQ2_XXS (4 KiB pre-unpacked half2x4[256] + 128 B ksigns inside 8 KiB union)
                #pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    const uint32_t idx = i * 128u + tid;
                    const uint64_t g = __ldg(&k_iq2xxs_grid[idx]);
                    __half2 h01 = __floats2half2_rn(static_cast<float>((g >>  0) & 0xFFu), static_cast<float>((g >>  8) & 0xFFu));
                    __half2 h23 = __floats2half2_rn(static_cast<float>((g >> 16) & 0xFFu), static_cast<float>((g >> 24) & 0xFFu));
                    __half2 h45 = __floats2half2_rn(static_cast<float>((g >> 32) & 0xFFu), static_cast<float>((g >> 40) & 0xFFu));
                    __half2 h67 = __floats2half2_rn(static_cast<float>((g >> 48) & 0xFFu), static_cast<float>((g >> 56) & 0xFFu));
                    s_lut.iq2.grid_h8[idx] = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23),
                        *reinterpret_cast<const uint32_t*>(&h45),
                        *reinterpret_cast<const uint32_t*>(&h67));
                }
                s_lut.iq2.ksigns[tid] = __ldg(&k_ksigns_iq2xs[tid]);
                __syncthreads();

                const uint32_t k_tiles = desc.cols >> 8;
                const auto* tiles = reinterpret_cast<const Tile128IQ2XXS*>(w_ptr)
                    + static_cast<size_t>(tile_r) * k_tiles;
                const uint32_t x_off = lane * 8u;

                uint32_t kt = 0u;
                for (; kt + 1u < k_tiles; kt += 2u) {
                    const auto& t0 = tiles[kt];
                    const auto& t1 = tiles[kt + 1u];

                    const uint2 q00 = ldg_cs_u64(t0.qs[lr0] + 4u * s);
                    const uint2 q01 = ldg_cs_u64(t0.qs[lr1] + 4u * s);
                    const uint2 q02 = ldg_cs_u64(t0.qs[lr2] + 4u * s);
                    const uint2 q03 = ldg_cs_u64(t0.qs[lr3] + 4u * s);

                    const uint2 q10 = ldg_cs_u64(t1.qs[lr0] + 4u * s);
                    const uint2 q11 = ldg_cs_u64(t1.qs[lr1] + 4u * s);
                    const uint2 q12 = ldg_cs_u64(t1.qs[lr2] + 4u * s);
                    const uint2 q13 = ldg_cs_u64(t1.qs[lr3] + 4u * s);

                    const float4 x0a = ldg_nc_f4(xf + kt * 256u + x_off);
                    const float4 x0c = ldg_nc_f4(xf + kt * 256u + x_off + 4u);
                    acc0 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr0])) * (0.5f + static_cast<float>(q00.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q00, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), acc0);
                    acc1 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr1])) * (0.5f + static_cast<float>(q01.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q01, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), acc1);
                    acc2 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr2])) * (0.5f + static_cast<float>(q02.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q02, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), acc2);
                    acc3 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr3])) * (0.5f + static_cast<float>(q03.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q03, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), acc3);

                    const float4 x1a = ldg_nc_f4(xf + (kt + 1u) * 256u + x_off);
                    const float4 x1c = ldg_nc_f4(xf + (kt + 1u) * 256u + x_off + 4u);
                    acc0 = fmaf(fp16_bits_to_f32(__ldg(&t1.d[lr0])) * (0.5f + static_cast<float>(q10.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q10, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x1a, x1c), acc0);
                    acc1 = fmaf(fp16_bits_to_f32(__ldg(&t1.d[lr1])) * (0.5f + static_cast<float>(q11.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q11, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x1a, x1c), acc1);
                    acc2 = fmaf(fp16_bits_to_f32(__ldg(&t1.d[lr2])) * (0.5f + static_cast<float>(q12.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q12, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x1a, x1c), acc2);
                    acc3 = fmaf(fp16_bits_to_f32(__ldg(&t1.d[lr3])) * (0.5f + static_cast<float>(q13.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q13, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x1a, x1c), acc3);
                }
                if (kt < k_tiles) {
                    const auto& t0 = tiles[kt];
                    const uint2 q00 = ldg_cs_u64(t0.qs[lr0] + 4u * s);
                    const uint2 q01 = ldg_cs_u64(t0.qs[lr1] + 4u * s);
                    const uint2 q02 = ldg_cs_u64(t0.qs[lr2] + 4u * s);
                    const uint2 q03 = ldg_cs_u64(t0.qs[lr3] + 4u * s);
                    const float4 x0a = ldg_nc_f4(xf + kt * 256u + x_off);
                    const float4 x0c = ldg_nc_f4(xf + kt * 256u + x_off + 4u);
                    acc0 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr0])) * (0.5f + static_cast<float>(q00.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q00, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), acc0);
                    acc1 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr1])) * (0.5f + static_cast<float>(q01.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q01, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), acc1);
                    acc2 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr2])) * (0.5f + static_cast<float>(q02.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q02, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), acc2);
                    acc3 = fmaf(fp16_bits_to_f32(__ldg(&t0.d[lr3])) * (0.5f + static_cast<float>(q03.y >> 28)) * 0.25f,
                                dot_iq2xxs_h8_8(q03, w, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), acc3);
                }
            } else {
                // Fast Path E: IQ1_S & IQ1_M (4 KiB 2-bit IEEE-754 {-2,0,+2} SMEM LUT -> 0 PRMT, 0 FADD + 2x K-unroll!)
                const uint4* gsrc = reinterpret_cast<const uint4*>(k_iq1s_grid_gpu);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint4 g4 = ldg_nc_u128(gsrc + i * 128u + tid);
                    const uint32_t base_idx = (i * 128u + tid) * 4u;
                    s_lut.iq1_p16[base_idx + 0u] = pack_iq1_grid_to_p16(g4.x);
                    s_lut.iq1_p16[base_idx + 1u] = pack_iq1_grid_to_p16(g4.y);
                    s_lut.iq1_p16[base_idx + 2u] = pack_iq1_grid_to_p16(g4.z);
                    s_lut.iq1_p16[base_idx + 3u] = pack_iq1_grid_to_p16(g4.w);
                }
                __syncthreads();

                const uint32_t k_tiles = desc.cols >> 8;
                const uint32_t q_off = s * 4u + w;
                const uint32_t x_off = lane * 8u;

                if (qfmt == OFLO_QUANT_IQ1_S) {
                    const auto* tiles = reinterpret_cast<const Tile128IQ1S*>(w_ptr)
                        + static_cast<size_t>(tile_r) * k_tiles;
                    const uint32_t h_sh = 3u * w;

                    uint32_t kt = 0u;
                    for (; kt + 1u < k_tiles; kt += 2u) {
                        const auto& t0 = tiles[kt];
                        const auto& t1 = tiles[kt + 1u];

                        const uint32_t q00 = ldg_cs_u8(t0.qs[lr0] + q_off);
                        const uint32_t q01 = ldg_cs_u8(t0.qs[lr1] + q_off);
                        const uint32_t q02 = ldg_cs_u8(t0.qs[lr2] + q_off);
                        const uint32_t q03 = ldg_cs_u8(t0.qs[lr3] + q_off);
                        const uint16_t h00 = ldg_cs_u16(&t0.qh[lr0][s]);
                        const uint16_t h01 = ldg_cs_u16(&t0.qh[lr1][s]);
                        const uint16_t h02 = ldg_cs_u16(&t0.qh[lr2][s]);
                        const uint16_t h03 = ldg_cs_u16(&t0.qh[lr3][s]);

                        const uint32_t q10 = ldg_cs_u8(t1.qs[lr0] + q_off);
                        const uint32_t q11 = ldg_cs_u8(t1.qs[lr1] + q_off);
                        const uint32_t q12 = ldg_cs_u8(t1.qs[lr2] + q_off);
                        const uint32_t q13 = ldg_cs_u8(t1.qs[lr3] + q_off);
                        const uint16_t h10 = ldg_cs_u16(&t1.qh[lr0][s]);
                        const uint16_t h11 = ldg_cs_u16(&t1.qh[lr1][s]);
                        const uint16_t h12 = ldg_cs_u16(&t1.qh[lr2][s]);
                        const uint16_t h13 = ldg_cs_u16(&t1.qh[lr3][s]);

                        const float4 x0a = ldg_nc_f4(xf + kt * 256u + x_off);
                        const float4 x0c = ldg_nc_f4(xf + kt * 256u + x_off + 4u);
                        const float  sx0 = ((x0a.x + x0a.y) + (x0a.z + x0a.w)) + ((x0c.x + x0c.y) + (x0c.z + x0c.w));

                        acc0 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t0.d[lr0])) * static_cast<float>(2u * ((h00 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q00 | (((static_cast<uint32_t>(h00) >> h_sh) & 7u) << 8)],
                                                    (h00 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc0);
                        acc1 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t0.d[lr1])) * static_cast<float>(2u * ((h01 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q01 | (((static_cast<uint32_t>(h01) >> h_sh) & 7u) << 8)],
                                                    (h01 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc1);
                        acc2 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t0.d[lr2])) * static_cast<float>(2u * ((h02 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q02 | (((static_cast<uint32_t>(h02) >> h_sh) & 7u) << 8)],
                                                    (h02 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc2);
                        acc3 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t0.d[lr3])) * static_cast<float>(2u * ((h03 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q03 | (((static_cast<uint32_t>(h03) >> h_sh) & 7u) << 8)],
                                                    (h03 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc3);

                        const float4 x1a = ldg_nc_f4(xf + (kt + 1u) * 256u + x_off);
                        const float4 x1c = ldg_nc_f4(xf + (kt + 1u) * 256u + x_off + 4u);
                        const float  sx1 = ((x1a.x + x1a.y) + (x1a.z + x1a.w)) + ((x1c.x + x1c.y) + (x1c.z + x1c.w));

                        acc0 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t1.d[lr0])) * static_cast<float>(2u * ((h10 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q10 | (((static_cast<uint32_t>(h10) >> h_sh) & 7u) << 8)],
                                                    (h10 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), acc0);
                        acc1 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t1.d[lr1])) * static_cast<float>(2u * ((h11 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q11 | (((static_cast<uint32_t>(h11) >> h_sh) & 7u) << 8)],
                                                    (h11 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), acc1);
                        acc2 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t1.d[lr2])) * static_cast<float>(2u * ((h12 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q12 | (((static_cast<uint32_t>(h12) >> h_sh) & 7u) << 8)],
                                                    (h12 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), acc2);
                        acc3 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t1.d[lr3])) * static_cast<float>(2u * ((h13 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q13 | (((static_cast<uint32_t>(h13) >> h_sh) & 7u) << 8)],
                                                    (h13 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), acc3);
                    }
                    if (kt < k_tiles) {
                        const auto& t0 = tiles[kt];
                        const uint32_t q00 = ldg_cs_u8(t0.qs[lr0] + q_off);
                        const uint32_t q01 = ldg_cs_u8(t0.qs[lr1] + q_off);
                        const uint32_t q02 = ldg_cs_u8(t0.qs[lr2] + q_off);
                        const uint32_t q03 = ldg_cs_u8(t0.qs[lr3] + q_off);
                        const uint16_t h00 = ldg_cs_u16(&t0.qh[lr0][s]);
                        const uint16_t h01 = ldg_cs_u16(&t0.qh[lr1][s]);
                        const uint16_t h02 = ldg_cs_u16(&t0.qh[lr2][s]);
                        const uint16_t h03 = ldg_cs_u16(&t0.qh[lr3][s]);
                        const float4 x0a = ldg_nc_f4(xf + kt * 256u + x_off);
                        const float4 x0c = ldg_nc_f4(xf + kt * 256u + x_off + 4u);
                        const float  sx0 = ((x0a.x + x0a.y) + (x0a.z + x0a.w)) + ((x0c.x + x0c.y) + (x0c.z + x0c.w));
                        acc0 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t0.d[lr0])) * static_cast<float>(2u * ((h00 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q00 | (((static_cast<uint32_t>(h00) >> h_sh) & 7u) << 8)],
                                                    (h00 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc0);
                        acc1 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t0.d[lr1])) * static_cast<float>(2u * ((h01 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q01 | (((static_cast<uint32_t>(h01) >> h_sh) & 7u) << 8)],
                                                    (h01 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc1);
                        acc2 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t0.d[lr2])) * static_cast<float>(2u * ((h02 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q02 | (((static_cast<uint32_t>(h02) >> h_sh) & 7u) << 8)],
                                                    (h02 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc2);
                        acc3 = fmaf(0.5f * fp16_bits_to_f32(__ldg(&t0.d[lr3])) * static_cast<float>(2u * ((h03 >> 12) & 7u) + 1u),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q03 | (((static_cast<uint32_t>(h03) >> h_sh) & 7u) << 8)],
                                                    (h03 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc3);
                    }
                } else {
                    const auto* tiles = reinterpret_cast<const Tile128IQ1M*>(w_ptr)
                        + static_cast<size_t>(tile_r) * k_tiles;
                    const uint32_t h_off   = s * 2u + (w >> 1);
                    const uint32_t h_sh    = (w & 1u) ? 4u : 8u;
                    const uint32_t h_dmask = (w & 1u) ? 0x80u : 0x08u;

                    uint32_t kt = 0u;
                    for (; kt + 1u < k_tiles; kt += 2u) {
                        const auto& t0 = tiles[kt];
                        const auto& t1 = tiles[kt + 1u];

                        const uint32_t q00 = ldg_cs_u8(t0.qs[lr0] + q_off);
                        const uint32_t q01 = ldg_cs_u8(t0.qs[lr1] + q_off);
                        const uint32_t q02 = ldg_cs_u8(t0.qs[lr2] + q_off);
                        const uint32_t q03 = ldg_cs_u8(t0.qs[lr3] + q_off);
                        const uint32_t h00 = ldg_cs_u8(t0.qh[lr0] + h_off);
                        const uint32_t h01 = ldg_cs_u8(t0.qh[lr1] + h_off);
                        const uint32_t h02 = ldg_cs_u8(t0.qh[lr2] + h_off);
                        const uint32_t h03 = ldg_cs_u8(t0.qh[lr3] + h_off);

                        const uint32_t q10 = ldg_cs_u8(t1.qs[lr0] + q_off);
                        const uint32_t q11 = ldg_cs_u8(t1.qs[lr1] + q_off);
                        const uint32_t q12 = ldg_cs_u8(t1.qs[lr2] + q_off);
                        const uint32_t q13 = ldg_cs_u8(t1.qs[lr3] + q_off);
                        const uint32_t h10 = ldg_cs_u8(t1.qh[lr0] + h_off);
                        const uint32_t h11 = ldg_cs_u8(t1.qh[lr1] + h_off);
                        const uint32_t h12 = ldg_cs_u8(t1.qh[lr2] + h_off);
                        const uint32_t h13 = ldg_cs_u8(t1.qh[lr3] + h_off);

                        const float4 x0a = ldg_nc_f4(xf + kt * 256u + x_off);
                        const float4 x0c = ldg_nc_f4(xf + kt * 256u + x_off + 4u);
                        const float  sx0 = ((x0a.x + x0a.y) + (x0a.z + x0a.w)) + ((x0c.x + x0c.y) + (x0c.z + x0c.w));

                        acc0 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t0.scales[lr0]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q00 | ((h00 << h_sh) & 0x700u)],
                                                    (h00 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc0);
                        acc1 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t0.scales[lr1]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q01 | ((h01 << h_sh) & 0x700u)],
                                                    (h01 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc1);
                        acc2 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t0.scales[lr2]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q02 | ((h02 << h_sh) & 0x700u)],
                                                    (h02 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc2);
                        acc3 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t0.scales[lr3]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q03 | ((h03 << h_sh) & 0x700u)],
                                                    (h03 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc3);

                        const float4 x1a = ldg_nc_f4(xf + (kt + 1u) * 256u + x_off);
                        const float4 x1c = ldg_nc_f4(xf + (kt + 1u) * 256u + x_off + 4u);
                        const float  sx1 = ((x1a.x + x1a.y) + (x1a.z + x1a.w)) + ((x1c.x + x1c.y) + (x1c.z + x1c.w));

                        acc0 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t1.scales[lr0]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q10 | ((h10 << h_sh) & 0x700u)],
                                                    (h10 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), acc0);
                        acc1 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t1.scales[lr1]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q11 | ((h11 << h_sh) & 0x700u)],
                                                    (h11 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), acc1);
                        acc2 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t1.scales[lr2]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q12 | ((h12 << h_sh) & 0x700u)],
                                                    (h12 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), acc2);
                        acc3 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t1.scales[lr3]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q13 | ((h13 << h_sh) & 0x700u)],
                                                    (h13 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), acc3);
                    }
                    if (kt < k_tiles) {
                        const auto& t0 = tiles[kt];
                        const uint32_t q00 = ldg_cs_u8(t0.qs[lr0] + q_off);
                        const uint32_t q01 = ldg_cs_u8(t0.qs[lr1] + q_off);
                        const uint32_t q02 = ldg_cs_u8(t0.qs[lr2] + q_off);
                        const uint32_t q03 = ldg_cs_u8(t0.qs[lr3] + q_off);
                        const uint32_t h00 = ldg_cs_u8(t0.qh[lr0] + h_off);
                        const uint32_t h01 = ldg_cs_u8(t0.qh[lr1] + h_off);
                        const uint32_t h02 = ldg_cs_u8(t0.qh[lr2] + h_off);
                        const uint32_t h03 = ldg_cs_u8(t0.qh[lr3] + h_off);
                        const float4 x0a = ldg_nc_f4(xf + kt * 256u + x_off);
                        const float4 x0c = ldg_nc_f4(xf + kt * 256u + x_off + 4u);
                        const float  sx0 = ((x0a.x + x0a.y) + (x0a.z + x0a.w)) + ((x0c.x + x0c.y) + (x0c.z + x0c.w));
                        acc0 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t0.scales[lr0]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q00 | ((h00 << h_sh) & 0x700u)],
                                                    (h00 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc0);
                        acc1 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t0.scales[lr1]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q01 | ((h01 << h_sh) & 0x700u)],
                                                    (h01 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc1);
                        acc2 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t0.scales[lr2]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q02 | ((h02 << h_sh) & 0x700u)],
                                                    (h02 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc2);
                        acc3 = fmaf(0.5f * iq1m_row_scale(*reinterpret_cast<const uint2*>(t0.scales[lr3]), s, w),
                                    dot_iq1_p16_reg(s_lut.iq1_p16[q03 | ((h03 << h_sh) & 0x700u)],
                                                    (h03 & h_dmask) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), acc3);
                    }
                }
            }

            // Unified 32-lane warp reduction + 4-row writeout (arbitrary rows % 4 != 0 safe!)
            acc0 = iq_warp32_sum(acc0);
            acc1 = iq_warp32_sum(acc1);
            acc2 = iq_warp32_sum(acc2);
            acc3 = iq_warp32_sum(acc3);
            const uint32_t out_lane = threadIdx.x & 31u;
            if (out_lane < 4u) {
                const uint32_t out_row = ((blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) << 2) + out_lane;
                if (out_row < desc.rows) {
                    const float sum = ((out_lane == 0u) ? acc0
                                     : ((out_lane == 1u) ? acc1
                                     : ((out_lane == 2u) ? acc2 : acc3))) * desc.scale;
                    void* y_ptr = reinterpret_cast<void*>(desc.y_ptr);
                    const float prev = desc.accumulate ? read_act_f32(y_ptr, out_row, desc.y_dtype) : 0.0f;
                    write_act_f32(y_ptr, out_row, desc.y_dtype, prev + sum);
                }
            }
            return;
        }
    }

    // Streaming bit-exact Raw GGUF & rare-Tile128 fallback (all 9 IQ formats, 0.00e0 vs gemv_batch)
    const uint32_t sub_lane = lane & 7u;
    const uint32_t raw_row  = base_row + (lane >> 3);
    const uint32_t n_sub32  = desc.cols >> 5;
    float acc = 0.0f;
    if (raw_row < desc.rows) {
        for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
            acc = stream_iq_sub32_exact(
                w_ptr, raw_row, ksub, desc.cols, desc.quant_format, desc.weight_layout,
                reinterpret_cast<const void*>(desc.x_ptr), desc.x_dtype, acc);
        }
    }
    const float sum = iq_group8_sum(acc) * desc.scale;
    const uint32_t out_lane = threadIdx.x & 31u;
    const uint32_t out_row  = ((blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) << 2) + (out_lane >> 3);
    if (out_row < desc.rows && (out_lane & 7u) == 0u) {
        void* y_ptr = reinterpret_cast<void*>(desc.y_ptr);
        const float prev = desc.accumulate ? read_act_f32(y_ptr, out_row, desc.y_dtype) : 0.0f;
        write_act_f32(y_ptr, out_row, desc.y_dtype, prev + sum);
    }
}
