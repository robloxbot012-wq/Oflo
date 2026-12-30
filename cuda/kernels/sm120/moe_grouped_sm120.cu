// Oflo v8 Blackwell sm_120a / sm_121a High-Bandwidth Grouped MoE Kernels (W3-S04 v2)
//
// Architecture & Invariants:
// - ZERO tcgen05 or TMEM instructions (strict consumer/workstation Blackwell sm_120/sm_121 purity).
// - Zero stack/local spills (`STACK:0 LOCAL:0`, `STL=0`, `LDL=0`) across ALL 6 kernels & helpers.
// - Fused Gate + Up + SiLU in registers: reads input activation `x` ONCE per K-tile and reuses
//   it across all 4 gate rows + 4 up rows (8x `x` reuse) for BOTH `M=1` AND `M=2..8` spec-batch,
//   eliminating separate gate/up passes and global gate/up intermediate buffers.
// - All 11 OfloTile128 fast paths (`IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4`,
//   `IQ4_NL`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`) use the 32-lane-along-K, 4-row-per-warp coalesced
//   architecture with coalesced 4-row header loads (`LDG.CS.64`/`LDG.CS.128`), branchless
//   IMAD+LOP3 `half2` sign-flipping (IQ3_S / IQ2_XXS), 4.1 KiB zero-bank-conflict SMEM LUT union,
//   1-reg warp-shuffle FP32 LUT (IQ4_XS/IQ4_NL), native sm_120a F2FP.E2M1 (MXFP4), and direct
//   I2F.S8 (Q4_K/Q5_K/Q6_K/Q8_0).
// - 2-expert `(ha, hb)` software-pipelined pairing in `down_canonical` (`M=1`) doubles in-flight
//   GDDR7 transactions per warp while preserving 100% bit-exact canonical ascending `expert_id`
//   FP32 accumulation order (zero atomics).
// - Additive single-launch SMEM-fused zero-global-`mid` expert kernel (`LDS.128` from `s_mid`)
//   and additive `M >= 16` grouped Tensor Core (`mma.sync.aligned.m16n8k16`) prefill pipeline.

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

// ---------------------------------------------------------------------------
// Low-Level Blackwell sm_120 PTX Primitives (ZERO tcgen05 / TMEM)
// ---------------------------------------------------------------------------

static constexpr float kIq1sDelta2 = 0.25f; // 2.0f * kIq1sDelta (exact {-2,0,+2} unpack)

static const __device__ float k_iq4nl_f32[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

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

__device__ __forceinline__ float4 ldg_nc_f4(const float* ptr) {
    float4 v;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

template <bool SharedX>
__device__ __forceinline__ float4 load_x_f4(const float* ptr) {
    if constexpr (SharedX) {
        return *reinterpret_cast<const float4*>(ptr); // LDS.128 from SMEM!
    } else {
        return ldg_nc_f4(ptr);                        // LDG.E.NC.128 from global!
    }
}

__device__ __forceinline__ uint32_t mask_nibble_bytes(uint32_t x) {
    uint32_t out;
    asm("and.b32 %0, %1, 0x0f0f0f0f;" : "=r"(out) : "r"(x));
    return out;
}

// Branchless LOP3 `a ^ (b & 0x80008000u)` (fuses mask + XOR into 1 instruction!)
__device__ __forceinline__ uint32_t xor_sign_half2(uint32_t h2, uint32_t shifted_sgn) {
    return h2 ^ (shifted_sgn & 0x80008000u);
}

__device__ __forceinline__ float group8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp32_sum(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float silu_mul(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ float f4_sum(float4 x) {
    return __fadd_rn(__fadd_rn(x.x, x.y), __fadd_rn(x.z, x.w));
}

__device__ __forceinline__ float i8x4_dot_accum(uint32_t p4, float4 xv, float acc) {
    acc = fmaf(static_cast<float>(static_cast<int8_t>(p4)),       xv.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(p4 >> 8)),  xv.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(p4 >> 16)), xv.z, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(p4 >> 24)), xv.w, acc);
    return acc;
}

// ---------------------------------------------------------------------------
// Compact 4,224 B (~4.1 KiB) Zero-Bank-Conflict Shared LUT Union
// ---------------------------------------------------------------------------

union MoeSmemLut {
    uint2    iq3_h4[512];   // 4,096 B: 512 x 4 FP16 values (LDS.64, 0 ULP exact)
    uint16_t iq1_p16[2048]; // 4,096 B: 2048 x 8 2-bit IEEE-754 {-2,0,+2} codes (LDS.U16)
    struct {
        uint4   grid_h8[256]; // 4,096 B: 256 x 8 FP16 values (LDS.128, 0 ULP exact)
        uint8_t ksigns[128];  //   128 B
    } iq2;
};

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

__device__ __forceinline__ void init_moe_smem_lut_128t(
    MoeSmemLut& s_lut, uint16_t qfmt, uint32_t tid) {
    if (qfmt == OFLO_QUANT_IQ3_S) {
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
    } else if (qfmt == OFLO_QUANT_IQ2_XXS) {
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
    } else if (qfmt == OFLO_QUANT_IQ1_S || qfmt == OFLO_QUANT_IQ1_M) {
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
    }
}

__device__ __forceinline__ void init_moe_smem_lut_and_desc_128t(
    MoeSmemLut& s_lut, OfloMoeExpertDesc& s_desc, const OfloMoeExpertDesc& desc,
    uint16_t qfmt, bool use_fast_t128, uint32_t tid) {
    if (tid == 0u) s_desc = desc;
    if (use_fast_t128) {
        if (qfmt == OFLO_QUANT_IQ3_S) {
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
        } else if (qfmt == OFLO_QUANT_IQ2_XXS) {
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
        } else if (qfmt == OFLO_QUANT_IQ1_S || qfmt == OFLO_QUANT_IQ1_M) {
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
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bool is_fast_t128_quant(uint16_t qfmt, uint32_t k_dim) {
    if ((k_dim & 127u) != 0u) return false;
    if (qfmt == OFLO_QUANT_Q8_0 || qfmt == OFLO_QUANT_MXFP4 || qfmt == OFLO_QUANT_IQ4_NL) {
        return true;
    }
    if ((k_dim & 255u) != 0u) return false;
    return (qfmt == OFLO_QUANT_IQ3_S  || qfmt == OFLO_QUANT_IQ4_XS  ||
            qfmt == OFLO_QUANT_Q4_K   || qfmt == OFLO_QUANT_Q5_K    ||
            qfmt == OFLO_QUANT_Q6_K   || qfmt == OFLO_QUANT_IQ2_XXS ||
            qfmt == OFLO_QUANT_IQ1_S  || qfmt == OFLO_QUANT_IQ1_M);
}

// ---------------------------------------------------------------------------
// Per-Lane 8-Element Evaluators & Coalesced 4-Row Scale Decoders
// ---------------------------------------------------------------------------

// Branchless IMAD+LOP3 half2 sign-flip IQ3_S 8-element dot (0 predicates, 0 FADD negates!)
__device__ __forceinline__ float dot_iq3s_h4_8_fast(
    uint16_t q16, uint32_t sgn, uint32_t hb, uint32_t sh1, uint32_t sh2,
    const uint2* __restrict__ s_grid_h4, float4 xa, float4 xc) {
    const uint32_t idx1 = (static_cast<uint32_t>(q16) & 0xFFu) | ((hb << sh1) & 256u);
    const uint32_t idx2 = (static_cast<uint32_t>(q16) >> 8u)   | ((hb << sh2) & 256u);
    const uint2 h1 = s_grid_h4[idx1];
    const uint2 h2 = s_grid_h4[idx2];

    const uint32_t p0 = xor_sign_half2(h1.x, sgn * 0x40008000u);
    const uint32_t p1 = xor_sign_half2(h1.y, sgn * 0x10002000u);
    const uint32_t p2 = xor_sign_half2(h2.x, sgn * 0x04000800u);
    const uint32_t p3 = xor_sign_half2(h2.y, sgn * 0x01000200u);

    const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
    const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
    const float2 g45 = __half22float2(*reinterpret_cast<const __half2*>(&p2));
    const float2 g67 = __half22float2(*reinterpret_cast<const __half2*>(&p3));

    float a0 = fmaf(g01.x, xa.x, fmaf(g23.x, xa.z, 0.0f));
    float a1 = fmaf(g01.y, xa.y, fmaf(g23.y, xa.w, 0.0f));
    a0 = fmaf(g45.x, xc.x, fmaf(g67.x, xc.z, a0));
    a1 = fmaf(g45.y, xc.y, fmaf(g67.y, xc.w, a1));
    return a0 + a1;
}

// Register-packed IQ3_S evaluator (`p = q16 | (sgn8 << 16) | (hb8 << 24)` -> 1 reg/row!)
__device__ __forceinline__ float dot_iq3s_packed_8_fast(
    uint32_t p, uint32_t rsh1, uint32_t rsh2,
    const uint2* __restrict__ s_grid_h4, float4 xa, float4 xc) {
    const uint32_t idx1 = ( p        & 0xFFu) | ((p >> rsh1) & 256u);
    const uint32_t idx2 = ((p >> 8u) & 0xFFu) | ((p >> rsh2) & 256u);
    const uint32_t sgn  = (p >> 16u) & 0xFFu;
    const uint2 h1 = s_grid_h4[idx1];
    const uint2 h2 = s_grid_h4[idx2];

    const uint32_t p0 = xor_sign_half2(h1.x, sgn * 0x40008000u);
    const uint32_t p1 = xor_sign_half2(h1.y, sgn * 0x10002000u);
    const uint32_t p2 = xor_sign_half2(h2.x, sgn * 0x04000800u);
    const uint32_t p3 = xor_sign_half2(h2.y, sgn * 0x01000200u);

    const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
    const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
    const float2 g45 = __half22float2(*reinterpret_cast<const __half2*>(&p2));
    const float2 g67 = __half22float2(*reinterpret_cast<const __half2*>(&p3));

    float a0 = fmaf(g01.x, xa.x, fmaf(g23.x, xa.z, 0.0f));
    float a1 = fmaf(g01.y, xa.y, fmaf(g23.y, xa.w, 0.0f));
    a0 = fmaf(g45.x, xc.x, fmaf(g67.x, xc.z, a0));
    a1 = fmaf(g45.y, xc.y, fmaf(g67.y, xc.w, a1));
    return a0 + a1;
}

// Coalesced 4-row IQ3_S scale decode from pre-loaded `uint2 d4` + `uint4 sc4`
// Computed on idle ALU pipe (0 SHFLs so MIO/LSU pipe stays 100% free for LDS!)
__device__ __forceinline__ void decode_iq3s_scales_4_loaded(
    uint2 d4, uint4 sc4, uint32_t s_shift,
    float& sc0, float& sc1, float& sc2, float& sc3) {
    const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    sc0 = d01.x * static_cast<float>(1u + 2u * ((sc4.x >> s_shift) & 0x0Fu));
    sc1 = d01.y * static_cast<float>(1u + 2u * ((sc4.y >> s_shift) & 0x0Fu));
    sc2 = d23.x * static_cast<float>(1u + 2u * ((sc4.z >> s_shift) & 0x0Fu));
    sc3 = d23.y * static_cast<float>(1u + 2u * ((sc4.w >> s_shift) & 0x0Fu));
}

__device__ __forceinline__ float eval_iq4_u32_shfl(
    uint32_t word, float lut_f32, float4 xlo, float4 xhi) {
    float a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, static_cast<int>( word        & 15u), 16), xlo.x, 0.0f);
    float a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, static_cast<int>((word >>  4) & 15u), 16), xhi.x, 0.0f);
    a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, static_cast<int>((word >>  8) & 15u), 16), xlo.y, a0);
    a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, static_cast<int>((word >> 12) & 15u), 16), xhi.y, a1);
    a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, static_cast<int>((word >> 16) & 15u), 16), xlo.z, a0);
    a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, static_cast<int>((word >> 20) & 15u), 16), xhi.z, a1);
    a0 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, static_cast<int>((word >> 24) & 15u), 16), xlo.w, a0);
    a1 = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f32, static_cast<int>( word >> 28),              16), xhi.w, a1);
    return a0 + a1;
}

// Coalesced 4-row IQ4_XS scale decode from pre-loaded `uint2 d4`, `uint2 sh4`, `uint4 sl4`
__device__ __forceinline__ void decode_iq4xs_scales_4_loaded(
    uint2 d4, uint2 sh4, uint4 sl4, uint32_t sl_sh, uint32_t sh_sh,
    float& sc0, float& sc1, float& sc2, float& sc3) {
    const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int32_t ls0 = static_cast<int32_t>(((sl4.x >> sl_sh) & 0x0Fu) | ((((sh4.x        ) >> sh_sh) & 3u) << 4));
    const int32_t ls1 = static_cast<int32_t>(((sl4.y >> sl_sh) & 0x0Fu) | ((((sh4.x >> 16u ) >> sh_sh) & 3u) << 4));
    const int32_t ls2 = static_cast<int32_t>(((sl4.z >> sl_sh) & 0x0Fu) | ((((sh4.y        ) >> sh_sh) & 3u) << 4));
    const int32_t ls3 = static_cast<int32_t>(((sl4.w >> sl_sh) & 0x0Fu) | ((((sh4.y >> 16u ) >> sh_sh) & 3u) << 4));
    sc0 = d01.x * static_cast<float>(ls0 - 32);
    sc1 = d01.y * static_cast<float>(ls1 - 32);
    sc2 = d23.x * static_cast<float>(ls2 - 32);
    sc3 = d23.y * static_cast<float>(ls3 - 32);
}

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

__device__ __forceinline__ float eval_q4k_word(
    uint32_t w, float4 x0, float4 x1, float sx0, float sx1,
    float dl0, float dl1, float ml0, float ml1) {
    const float sq0 = i8x4_dot_accum(mask_nibble_bytes(w),      x0, 0.0f);
    const float sq1 = i8x4_dot_accum(mask_nibble_bytes(w >> 4), x1, 0.0f);
    return __fadd_rn(fmaf(dl0, sq0, -__fmul_rn(ml0, sx0)),
                     fmaf(dl1, sq1, -__fmul_rn(ml1, sx1)));
}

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

__device__ __forceinline__ float eval_q8_0_u2(uint2 v, float4 x0, float4 x1, float d) {
    const float a0 = i8x4_dot_accum(v.x, x0, 0.0f);
    const float a1 = i8x4_dot_accum(v.y, x1, 0.0f);
    return __fmul_rn(d, __fadd_rn(a0, a1));
}

#if !OFLO_HAS_SM120A_MXFP4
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

// Branchless IMAD+LOP3 half2 sign-flip IQ2_XXS 8-element dot!
__device__ __forceinline__ float dot_iq2xxs_h8_8_fast(
    uint2 q64, uint32_t l8, uint32_t l7,
    const uint4* __restrict__ s_grid_h8, const uint8_t* __restrict__ s_ksigns,
    float4 xa, float4 xc) {
    const uint32_t gidx = (q64.x >> l8) & 0xFFu;
    const uint32_t sidx = (q64.y >> l7) & 127u;
    const uint4    h8   = s_grid_h8[gidx];
    const uint32_t sgn  = static_cast<uint32_t>(s_ksigns[sidx]);

    const uint32_t p0 = xor_sign_half2(h8.x, sgn * 0x40008000u);
    const uint32_t p1 = xor_sign_half2(h8.y, sgn * 0x10002000u);
    const uint32_t p2 = xor_sign_half2(h8.z, sgn * 0x04000800u);
    const uint32_t p3 = xor_sign_half2(h8.w, sgn * 0x01000200u);

    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
    const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&p2));
    const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&p3));

    float a0 = fmaf(f01.x, xa.x, fmaf(f23.x, xa.z, 0.0f));
    float a1 = fmaf(f01.y, xa.y, fmaf(f23.y, xa.w, 0.0f));
    a0 = fmaf(f45.x, xc.x, fmaf(f67.x, xc.z, a0));
    a1 = fmaf(f45.y, xc.y, fmaf(f67.y, xc.w, a1));
    return a0 + a1;
}

__device__ __forceinline__ float eval_iq1_p16_8(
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

__device__ __forceinline__ float iq1m_row_scale_u2(uint2 sc8, uint32_t s, uint32_t w) {
    const uint32_t sc0 = sc8.x & 0xFFFFu;
    const uint32_t sc1 = sc8.x >> 16;
    const uint32_t sc2 = sc8.y & 0xFFFFu;
    const uint32_t sc3 = sc8.y >> 16;
    const uint16_t d_bits = static_cast<uint16_t>(
        (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
    const float d = fp16_bits_to_f32(d_bits);
    const uint32_t sc_pair = (s < 2u) ? sc0 : ((s < 4u) ? sc1 : ((s < 6u) ? sc2 : sc3));
    const uint32_t shift = 6u * (s & 1u) + 3u * (w >> 1);
    return d * static_cast<float>(2u * ((sc_pair >> shift) & 7u) + 1u);
}

// ---------------------------------------------------------------------------
// Scalar-Register Accumulator Bank (ZERO Local/Stack Spills!)
// ---------------------------------------------------------------------------

struct Acc4x4 {
    float4 t0, t1, t2, t3; // .x=row0, .y=row1, .z=row2, .w=row3
    __device__ __forceinline__ void zero() {
        t0 = t1 = t2 = t3 = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __device__ __forceinline__ void add(uint32_t j, float d0, float d1, float d2, float d3) {
        if      (j == 0u) { t0.x += d0; t0.y += d1; t0.z += d2; t0.w += d3; }
        else if (j == 1u) { t1.x += d0; t1.y += d1; t1.z += d2; t1.w += d3; }
        else if (j == 2u) { t2.x += d0; t2.y += d1; t2.z += d2; t2.w += d3; }
        else              { t3.x += d0; t3.y += d1; t3.z += d2; t3.w += d3; }
    }
    __device__ __forceinline__ void fma_scaled(uint32_t j, float s, float d0, float d1, float d2, float d3) {
        if      (j == 0u) { t0.x = fmaf(s, d0, t0.x); t0.y = fmaf(s, d1, t0.y); t0.z = fmaf(s, d2, t0.z); t0.w = fmaf(s, d3, t0.w); }
        else if (j == 1u) { t1.x = fmaf(s, d0, t1.x); t1.y = fmaf(s, d1, t1.y); t1.z = fmaf(s, d2, t1.z); t1.w = fmaf(s, d3, t1.w); }
        else if (j == 2u) { t2.x = fmaf(s, d0, t2.x); t2.y = fmaf(s, d1, t2.y); t2.z = fmaf(s, d2, t2.z); t2.w = fmaf(s, d3, t2.w); }
        else              { t3.x = fmaf(s, d0, t3.x); t3.y = fmaf(s, d1, t3.y); t3.z = fmaf(s, d2, t3.z); t3.w = fmaf(s, d3, t3.w); }
    }
    __device__ __forceinline__ float4 get(uint32_t j) const {
        if      (j == 0u) return t0;
        else if (j == 1u) return t1;
        else if (j == 2u) return t2;
        else              return t3;
    }
};

// ---------------------------------------------------------------------------
// Zero-Array Generic Streaming Sub-Block Evaluator (All 18 Quants x 2 Layouts)
// Keeps `#pragma unroll 1` -> ZERO float w[32] stack arrays, STACK:0 LOCAL:0!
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

    const bool     is_t128 = (weight_layout == OFLO_LAYOUT_TILE128_SOA);
    const uint32_t tile_r  = row >> 5;
    const uint32_t lr      = row & 31u;

    if (quant_format == OFLO_QUANT_Q8_0) {
        float d;
        const int8_t* qp;
        if (is_t128) {
            const auto* t = reinterpret_cast<const Tile128Q8_0*>(base) +
                            static_cast<size_t>(tile_r) * (cols >> 7) + (k_sub32 >> 2);
            const uint32_t sub = k_sub32 & 3u;
            d  = fp16_bits_to_f32(t->d[lr][sub]);
            qp = t->qs[lr] + sub * 32u;
        } else {
            const auto* b = reinterpret_cast<const RawQ8_0*>(base) +
                            static_cast<size_t>(row) * (cols >> 5) + k_sub32;
            d  = fp16_bits_to_f32(b->d);
            qp = b->qs;
        }
        #pragma unroll 1
        for (uint32_t j = 0; j < 32u; ++j) emit(j, d * static_cast<float>(qp[j]));
        return;
    }
    if (quant_format == OFLO_QUANT_IQ4_NL) {
        float d;
        const uint8_t* qp;
        if (is_t128) {
            const auto* t = reinterpret_cast<const Tile128IQ4NL*>(base) +
                            static_cast<size_t>(tile_r) * (cols >> 7) + (k_sub32 >> 2);
            const uint32_t sub = k_sub32 & 3u;
            d  = fp16_bits_to_f32(t->d[lr][sub]);
            qp = t->qs[lr] + sub * 16u;
        } else {
            const auto* b = reinterpret_cast<const RawIQ4NL*>(base) +
                            static_cast<size_t>(row) * (cols >> 5) + k_sub32;
            d  = fp16_bits_to_f32(b->d);
            qp = b->qs;
        }
        #pragma unroll 1
        for (uint32_t j = 0; j < 16u; ++j) emit(j, d * static_cast<float>(iq4nl_val_prmt(qp[j] & 0x0Fu)));
        #pragma unroll 1
        for (uint32_t j = 0; j < 16u; ++j) emit(j + 16u, d * static_cast<float>(iq4nl_val_prmt(qp[j] >> 4)));
        return;
    }
    if (quant_format == OFLO_QUANT_MXFP4) {
        float d;
        const uint8_t* qp;
        if (is_t128) {
            const auto* t = reinterpret_cast<const Tile128Mxfp4*>(base) +
                            static_cast<size_t>(tile_r) * (cols >> 7) + (k_sub32 >> 2);
            const uint32_t sub = k_sub32 & 3u;
            d  = e8m0_to_fp32_half(t->e[lr][sub]);
            qp = t->qs[lr] + sub * 16u;
        } else {
            const auto* b = reinterpret_cast<const RawMxfp4*>(base) +
                            static_cast<size_t>(row) * (cols >> 5) + k_sub32;
            d  = e8m0_to_fp32_half(b->e);
            qp = b->qs;
        }
        #pragma unroll 1
        for (uint32_t j = 0; j < 16u; ++j) emit(j, d * static_cast<float>(mxfp4_val_reg(qp[j] & 0x0Fu)));
        #pragma unroll 1
        for (uint32_t j = 0; j < 16u; ++j) emit(j + 16u, d * static_cast<float>(mxfp4_val_reg(qp[j] >> 4)));
        return;
    }

    const uint32_t blk    = k_sub32 >> 3;
    const uint32_t sub    = k_sub32 & 7u;
    const uint32_t k_blks = cols >> 8;

    switch (quant_format) {
        case OFLO_QUANT_Q4_K: {
            float d, dmin; const uint8_t* scales12; const uint8_t* qs128;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128Q4K*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]); dmin = fp16_bits_to_f32(t->dmin[lr]);
                scales12 = t->scales[lr]; qs128 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawQ4K*>(base) + static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d); dmin = fp16_bits_to_f32(b->dmin);
                scales12 = b->scales; qs128 = b->qs;
            }
            uint8_t sc, m; get_scale_min_k4(static_cast<int>(sub), scales12, sc, m);
            const float dl = d * static_cast<float>(sc), ml = dmin * static_cast<float>(m);
            const uint8_t* qptr = qs128 + (sub >> 1) * 32u;
            const bool hi = (sub & 1u) != 0u;
            #pragma unroll 1
            for (uint32_t l = 0; l < 32u; ++l) {
                uint32_t q = hi ? (qptr[l] >> 4) : (qptr[l] & 0x0Fu);
                emit(l, fmaf(dl, static_cast<float>(q), -ml));
            }
            return;
        }
        case OFLO_QUANT_Q5_K: {
            float d, dmin; const uint8_t* scales12; const uint8_t* qh32; const uint8_t* qs128;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128Q5K*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]); dmin = fp16_bits_to_f32(t->dmin[lr]);
                scales12 = t->scales[lr]; qh32 = t->qh[lr]; qs128 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawQ5K*>(base) + static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d); dmin = fp16_bits_to_f32(b->dmin);
                scales12 = b->scales; qh32 = b->qh; qs128 = b->qs;
            }
            uint8_t sc, m; get_scale_min_k4(static_cast<int>(sub), scales12, sc, m);
            const float dl = d * static_cast<float>(sc), ml = dmin * static_cast<float>(m);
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
            float d; const int8_t* scales16; const uint8_t* qh64; const uint8_t* ql128;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128Q6K*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]); scales16 = t->scales[lr]; qh64 = t->qh[lr]; ql128 = t->ql[lr];
            } else {
                const auto* b = reinterpret_cast<const RawQ6K*>(base) + static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d); scales16 = b->scales; qh64 = b->qh; ql128 = b->ql;
            }
            const uint32_t half_idx = sub >> 2, q_in_half = sub & 3u;
            const uint8_t* ql = ql128 + half_idx * 64u + ((q_in_half & 1u) ? 32u : 0u);
            const uint8_t* qh = qh64 + half_idx * 32u;
            const int8_t*  sc = scales16 + half_idx * 8u;
            const bool hi_nib = (q_in_half >= 2u);
            const uint32_t qh_shift = q_in_half * 2u, sc_off = q_in_half * 2u;
            #pragma unroll 1
            for (uint32_t l = 0; l < 32u; ++l) {
                uint32_t low4 = hi_nib ? (ql[l] >> 4) : (ql[l] & 0x0Fu);
                uint32_t hi2  = (qh[l] >> qh_shift) & 3u;
                int32_t q = static_cast<int32_t>(low4 | (hi2 << 4)) - 32;
                emit(l, d * static_cast<float>(sc[(l >> 4) + sc_off]) * static_cast<float>(q));
            }
            return;
        }
        case OFLO_QUANT_IQ4_XS: {
            float d; uint16_t sh; const uint8_t* sl; const uint8_t* qs;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ4XS*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]); sh = t->scales_h[lr]; sl = t->scales_l[lr]; qs = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ4XS*>(base) + static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d); sh = b->scales_h; sl = b->scales_l; qs = b->qs;
            }
            int32_t ls = static_cast<int32_t>(((sl[sub >> 1] >> (4u * (sub & 1u))) & 0x0Fu) | (((sh >> (2u * sub)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* qp = qs + sub * 16u;
            #pragma unroll 1
            for (uint32_t j = 0; j < 16u; ++j) emit(j, dl * static_cast<float>(iq4nl_val_prmt(qp[j] & 0x0Fu)));
            #pragma unroll 1
            for (uint32_t j = 0; j < 16u; ++j) emit(j + 16u, dl * static_cast<float>(iq4nl_val_prmt(qp[j] >> 4)));
            return;
        }
        case OFLO_QUANT_IQ3_S: {
            float d; const uint8_t* sc4; const uint8_t* qh8; const uint8_t* sg32; const uint8_t* qs64;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ3S*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]); sc4 = t->scales[lr]; qh8 = t->qh[lr]; sg32 = t->signs[lr]; qs64 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ3S*>(base) + static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d); sc4 = b->scales; qh8 = b->qh; sg32 = b->signs; qs64 = b->qs;
            }
            uint8_t sb = sc4[sub >> 1];
            const float db = d * static_cast<float>(1u + 2u * ((sub & 1u) ? (sb >> 4) : (sb & 0x0Fu)));
            const uint8_t hb = qh8[sub];
            const uint8_t* qp = qs64 + sub * 8u;
            const uint8_t* sp = sg32 + sub * 4u;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint32_t g1 = __ldg(&k_iq3s_grid[static_cast<uint32_t>(qp[2u * l])      | ((static_cast<uint32_t>(hb) << (8u - 2u * l)) & 256u)]);
                uint32_t g2 = __ldg(&k_iq3s_grid[static_cast<uint32_t>(qp[2u * l + 1u]) | ((static_cast<uint32_t>(hb) << (7u - 2u * l)) & 256u)]);
                uint8_t sgn = sp[l];
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j)
                    emit(8u * l + j, db * static_cast<float>((g1 >> (8u * j)) & 0xFFu) * ((sgn & (1u << j)) ? -1.0f : 1.0f));
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j)
                    emit(8u * l + 4u + j, db * static_cast<float>((g2 >> (8u * j)) & 0xFFu) * ((sgn & (1u << (j + 4u))) ? -1.0f : 1.0f));
            }
            return;
        }
        case OFLO_QUANT_IQ3_XXS: {
            float d; const uint8_t* qs96;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ3XXS*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]); qs96 = t->qs[lr];
            } else {
                const auto* b = reinterpret_cast<const RawIQ3XXS*>(base) + static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d); qs96 = b->qs;
            }
            const uint8_t* qp = qs96 + sub * 8u;
            const uint8_t* sp = qs96 + 64u + sub * 4u;
            uint32_t aux32 = sp[0] | (uint32_t(sp[1]) << 8) | (uint32_t(sp[2]) << 16) | (uint32_t(sp[3]) << 24);
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint8_t sgn = __ldg(&k_ksigns_iq2xs[(aux32 >> (7u * l)) & 127u]);
                uint32_t g1 = __ldg(&k_iq3xxs_grid[qp[2u * l]]);
                uint32_t g2 = __ldg(&k_iq3xxs_grid[qp[2u * l + 1u]]);
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j)
                    emit(8u * l + j, db * static_cast<float>((g1 >> (8u * j)) & 0xFFu) * ((sgn & (1u << j)) ? -1.0f : 1.0f));
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j)
                    emit(8u * l + 4u + j, db * static_cast<float>((g2 >> (8u * j)) & 0xFFu) * ((sgn & (1u << (j + 4u))) ? -1.0f : 1.0f));
            }
            return;
        }
        case OFLO_QUANT_IQ2_XXS: {
            float d; const uint16_t* qp;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ2XXS*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]); qp = t->qs[lr] + 4u * sub;
            } else {
                const auto* b = reinterpret_cast<const RawIQ2XXS*>(base) + static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d); qp = b->qs + 4u * sub;
            }
            uint32_t aux0 = uint32_t(qp[0]) | (uint32_t(qp[1]) << 16);
            uint32_t aux1 = uint32_t(qp[2]) | (uint32_t(qp[3]) << 16);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t grid = __ldg(&k_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu]);
                uint8_t  sgn  = __ldg(&k_ksigns_iq2xs[(aux1 >> (7u * l)) & 127u]);
                #pragma unroll 1
                for (uint32_t j = 0; j < 8u; ++j)
                    emit(8u * l + j, db * static_cast<float>((grid >> (8u * j)) & 0xFFu) * ((sgn & (1u << j)) ? -1.0f : 1.0f));
            }
            return;
        }
        case OFLO_QUANT_IQ2_XS: {
            float d; uint8_t sb; const uint16_t* qp;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ2XS*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]); sb = t->scales[lr][sub]; qp = t->qs[lr] + 4u * sub;
            } else {
                const auto* b = reinterpret_cast<const RawIQ2XS*>(base) + static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d); sb = b->scales[sub]; qp = b->qs + 4u * sub;
            }
            const float db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint16_t q = qp[l];
                uint64_t grid = __ldg(&k_iq2xs_grid[q & 511u]);
                uint8_t  sgn  = __ldg(&k_ksigns_iq2xs[q >> 9]);
                const float db = (l < 2u) ? db0 : db1;
                #pragma unroll 1
                for (uint32_t j = 0; j < 8u; ++j)
                    emit(8u * l + j, db * static_cast<float>((grid >> (8u * j)) & 0xFFu) * ((sgn & (1u << j)) ? -1.0f : 1.0f));
            }
            return;
        }
        case OFLO_QUANT_IQ2_S: {
            float d; uint8_t sb, hb; const uint8_t* qp; const uint8_t* sp;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ2S*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]); sb = t->scales[lr][sub]; hb = t->qh[lr][sub];
                qp = t->qs[lr] + sub * 4u; sp = t->qs[lr] + 32u + sub * 4u;
            } else {
                const auto* b = reinterpret_cast<const RawIQ2S*>(base) + static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d); sb = b->scales[sub]; hb = b->qh[sub];
                qp = b->qs + sub * 4u; sp = b->qs + 32u + sub * 4u;
            }
            const float db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t grid = __ldg(&k_iq2s_grid[uint32_t(qp[l]) | ((uint32_t(hb) << (8u - 2u * l)) & 0x300u)]);
                uint8_t sgn = sp[l];
                const float db = (l < 2u) ? db0 : db1;
                #pragma unroll 1
                for (uint32_t j = 0; j < 8u; ++j)
                    emit(8u * l + j, db * static_cast<float>((grid >> (8u * j)) & 0xFFu) * ((sgn & (1u << j)) ? -1.0f : 1.0f));
            }
            return;
        }
        case OFLO_QUANT_IQ1_S: {
            float d; uint16_t h; const uint8_t* qp;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ1S*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                d = fp16_bits_to_f32(t->d[lr]); h = t->qh[lr][sub]; qp = t->qs[lr] + sub * 4u;
            } else {
                const auto* b = reinterpret_cast<const RawIQ1S*>(base) + static_cast<size_t>(row) * k_blks + blk;
                d = fp16_bits_to_f32(b->d); h = b->qh[sub]; qp = b->qs + sub * 4u;
            }
            const float dl = d * static_cast<float>(2u * ((h >> 12) & 7u) + 1u);
            const float delta = (h & 0x8000u) ? -kIq1sDelta : kIq1sDelta;
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint32_t g32 = __ldg(&k_iq1s_grid_gpu[uint32_t(qp[l]) | (((uint32_t(h) >> (3u * l)) & 7u) << 8)]);
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t byte = (g32 >> (8u * j)) & 0xFFu;
                    emit(8u * l + j,      dl * (static_cast<float>(static_cast<int32_t>(byte & 0x0Fu) - 1) + delta));
                    emit(8u * l + j + 4u, dl * (static_cast<float>(static_cast<int32_t>(byte >> 4)   - 1) + delta));
                }
            }
            return;
        }
        case OFLO_QUANT_IQ1_M: {
            const uint8_t* sc; const uint8_t* qp; const uint8_t* hp;
            if (is_t128) {
                const auto* t = reinterpret_cast<const Tile128IQ1M*>(base) + static_cast<size_t>(tile_r) * k_blks + blk;
                sc = t->scales[lr]; qp = t->qs[lr] + sub * 4u; hp = t->qh[lr] + sub * 2u;
            } else {
                const auto* b = reinterpret_cast<const RawIQ1M*>(base) + static_cast<size_t>(row) * k_blks + blk;
                sc = b->scales; qp = b->qs + sub * 4u; hp = b->qh + sub * 2u;
            }
            uint16_t sc0 = sc[0] | (uint16_t(sc[1]) << 8);
            uint16_t sc1 = sc[2] | (uint16_t(sc[3]) << 8);
            uint16_t sc2 = sc[4] | (uint16_t(sc[5]) << 8);
            uint16_t sc3 = sc[6] | (uint16_t(sc[7]) << 8);
            uint16_t db  = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = fp16_bits_to_f32(db);
            uint16_t sp = (sub < 2u) ? sc0 : ((sub < 4u) ? sc1 : ((sub < 6u) ? sc2 : sc3));
            uint32_t sh = 6u * (sub & 1u);
            const float dl1 = d * static_cast<float>(2u * ((sp >> (sh + 0u)) & 7u) + 1u);
            const float dl2 = d * static_cast<float>(2u * ((sp >> (sh + 3u)) & 7u) + 1u);
            #pragma unroll 1
            for (uint32_t l = 0; l < 4u; ++l) {
                uint8_t hb = hp[l >> 1];
                uint32_t idx = uint32_t(qp[l]) | (((l & 1u) ? (uint32_t(hb) << 4) : (uint32_t(hb) << 8)) & 0x700u);
                uint32_t g32 = __ldg(&k_iq1s_grid_gpu[idx]);
                const float dl = (l < 2u) ? dl1 : dl2;
                const float delta = (hb & ((l & 1u) ? 0x80u : 0x08u)) ? -kIq1sDelta : kIq1sDelta;
                #pragma unroll 1
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t byte = (g32 >> (8u * j)) & 0xFFu;
                    emit(8u * l + j,      dl * (static_cast<float>(static_cast<int32_t>(byte & 0x0Fu) - 1) + delta));
                    emit(8u * l + j + 4u, dl * (static_cast<float>(static_cast<int32_t>(byte >> 4)   - 1) + delta));
                }
            }
            return;
        }
        default: return;
    }
}

// ---------------------------------------------------------------------------
// Generic Cold Streaming Fallbacks (Raw GGUF & Rare Formats, STACK:0 LOCAL:0!)
// Compact <= 4-arg ABI via SMEM `s_desc` -> ZERO stack-passed call arguments!
// ---------------------------------------------------------------------------

__device__ __noinline__ void moe_gu_generic_fallback_sm120(
    const OfloMoeExpertDesc* s_desc,
    uint32_t h, uint32_t tmask, uint32_t f_row) {
    const uint32_t sub_lane   = threadIdx.x & 7u;
    const uint32_t M          = min(s_desc->batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t hidden_dim = s_desc->hidden_dim;
    const uint32_t ffn_dim    = s_desc->ffn_dim;
    const uint16_t qfmt       = s_desc->gate_up_quant;
    const uint8_t  layout     = s_desc->weight_layout;
    const uint32_t slot       = reinterpret_cast<const uint32_t*>(s_desc->hit_slot_ids_ptr)[h];
    const uint8_t* slab_base  = reinterpret_cast<const uint8_t*>(s_desc->gate_up_down_base_ptr)
                              + static_cast<size_t>(slot) * s_desc->expert_slot_stride;
    const void*    gate_ptr   = slab_base + s_desc->gate_offset;
    const void*    up_ptr     = slab_base + s_desc->up_offset;
    const float*   x_all      = reinterpret_cast<const float*>(s_desc->x_ptr);
    float*         mid_all    = reinterpret_cast<float*>(s_desc->scratch_mid_ptr);
    const bool     valid      = (f_row < ffn_dim);
    const uint32_t n_sub32    = hidden_dim >> 5;

    #pragma unroll 1
    for (uint32_t t = 0u; t < M; ++t) {
        if ((tmask & (1u << t)) == 0u) continue;
        const float* xt = x_all + static_cast<size_t>(t) * hidden_dim;
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        if (valid) {
            for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                const uint32_t k_off = ksub * 32u;
                eval_sub32_generic(gate_ptr, f_row, ksub, hidden_dim, qfmt, layout,
                    [&](uint32_t j, float wv) { g_acc = fmaf(wv, xt[k_off + j], g_acc); });
                eval_sub32_generic(up_ptr, f_row, ksub, hidden_dim, qfmt, layout,
                    [&](uint32_t j, float wv) { u_acc = fmaf(wv, xt[k_off + j], u_acc); });
            }
        }
        const float g = group8_sum(g_acc);
        const float u = group8_sum(u_acc);
        if (valid && sub_lane == 0u) {
            mid_all[(static_cast<size_t>(h) * M + t) * ffn_dim + f_row] = silu_mul(g, u);
        }
    }
}

__device__ __noinline__ void moe_dn_generic_fallback_sm120(
    const OfloMoeExpertDesc* s_desc,
    uint32_t hit_count, uint32_t d_row) {
    const uint32_t  sub_lane    = threadIdx.x & 7u;
    const uint32_t  M           = min(s_desc->batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t  hidden_dim  = s_desc->hidden_dim;
    const uint32_t  ffn_dim     = s_desc->ffn_dim;
    const uint16_t  qfmt        = s_desc->down_quant;
    const uint8_t   layout      = s_desc->weight_layout;
    const uint8_t*  slab_base   = reinterpret_cast<const uint8_t*>(s_desc->gate_up_down_base_ptr);
    const uint64_t  slot_stride = s_desc->expert_slot_stride;
    const uint64_t  down_offset = s_desc->down_offset;
    const uint32_t* slot_ids    = reinterpret_cast<const uint32_t*>(s_desc->hit_slot_ids_ptr);
    const uint32_t* token_masks = reinterpret_cast<const uint32_t*>(s_desc->hit_token_masks_ptr);
    const float*    hit_weights = reinterpret_cast<const float*>(s_desc->hit_weights_ptr);
    const float*    mid_all     = reinterpret_cast<const float*>(s_desc->scratch_mid_ptr);
    float*          out_all     = reinterpret_cast<float*>(s_desc->out_ptr);
    const bool      valid       = (d_row < hidden_dim);
    const uint32_t  n_sub32     = ffn_dim >> 5;

    #pragma unroll 1
    for (uint32_t t = 0u; t < M; ++t) {
        float final_out = 0.0f;
        const uint32_t tbit = 1u << t;
        for (uint32_t h = 0u; h < hit_count; ++h) {
            if ((token_masks[h] & tbit) == 0u) continue;
            const void*  down_ptr = slab_base + static_cast<size_t>(slot_ids[h]) * slot_stride + down_offset;
            const float* mid_ht   = mid_all + (static_cast<size_t>(h) * M + t) * ffn_dim;
            float e_acc = 0.0f;
            if (valid) {
                for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                    const uint32_t k_off = ksub * 32u;
                    eval_sub32_generic(down_ptr, d_row, ksub, ffn_dim, qfmt, layout,
                        [&](uint32_t j, float wv) { e_acc = fmaf(wv, mid_ht[k_off + j], e_acc); });
                }
            }
            const float edot = group8_sum(e_acc);
            if (valid && sub_lane == 0u) {
                final_out = fmaf(hit_weights[h * OFLO_MAILBOX_MAX_BATCH + t], edot, final_out);
            }
        }
        if (valid && sub_lane == 0u) {
            out_all[static_cast<size_t>(t) * hidden_dim + d_row] = final_out;
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Dual-Matrix Single-Token Tile128 Engine (11 Formats!)
// - `SameX == true`:  Fused Gate + Up (loads `xa` ONCE -> 8x activation reuse!)
// - `SameX == false`: Paired Down Experts `(ha, hb)` (2x DRAM MLP across experts,
//                     100% canonical ascending accumulation order in caller!)
// ---------------------------------------------------------------------------

template <bool SameX>
__device__ __forceinline__ void eval_t128_pair_m1(
    const void* __restrict__ ptr_a,
    const void* __restrict__ ptr_b,
    const float* __restrict__ x_a,
    const float* __restrict__ x_b,
    const MoeSmemLut& s_lut,
    uint32_t tile_r, uint32_t lr, uint32_t cols, uint32_t lane, uint16_t qfmt,
    float& a0, float& a1, float& a2, float& a3,
    float& b0, float& b1, float& b2, float& b3) {

    const uint32_t s = lane >> 2;
    const uint32_t w = lane & 3u;

    if (qfmt == OFLO_QUANT_IQ3_S) {
        const uint32_t k_tiles = cols >> 8;
        const auto* ta_arr = reinterpret_cast<const Tile128IQ3S*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128IQ3S*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        const uint32_t q_off   = s * 8u + w * 2u;
        const uint32_t sg_off  = s * 4u + w;
        const uint32_t x_off   = lane * 8u;
        const uint32_t sh1     = 8u - 2u * w;
        const uint32_t sh2     = 7u - 2u * w;
        const uint32_t s_shift = 4u * s;

        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const auto& ta = ta_arr[kt];
            const auto& tb = tb_arr[kt];

            // Issue ALL 8 weight rows + coalesced headers for BOTH matrices upfront (0 extra SHFLs!)
            const uint16_t qa0 = ldg_cs_u16(ta.qs[lr + 0u] + q_off), qa1 = ldg_cs_u16(ta.qs[lr + 1u] + q_off);
            const uint16_t qa2 = ldg_cs_u16(ta.qs[lr + 2u] + q_off), qa3 = ldg_cs_u16(ta.qs[lr + 3u] + q_off);
            const uint32_t sa0 = ldg_cs_u8(ta.signs[lr + 0u] + sg_off), sa1 = ldg_cs_u8(ta.signs[lr + 1u] + sg_off);
            const uint32_t sa2 = ldg_cs_u8(ta.signs[lr + 2u] + sg_off), sa3 = ldg_cs_u8(ta.signs[lr + 3u] + sg_off);
            const uint32_t ha0 = ldg_cs_u8(&ta.qh[lr + 0u][s]), ha1 = ldg_cs_u8(&ta.qh[lr + 1u][s]);
            const uint32_t ha2 = ldg_cs_u8(&ta.qh[lr + 2u][s]), ha3 = ldg_cs_u8(&ta.qh[lr + 3u][s]);
            const uint2    da4 = ldg_cs_u64(ta.d + lr);
            const uint4    sca4 = ldg_cs_u128(ta.scales[lr]);

            const uint16_t qb0 = ldg_cs_u16(tb.qs[lr + 0u] + q_off), qb1 = ldg_cs_u16(tb.qs[lr + 1u] + q_off);
            const uint16_t qb2 = ldg_cs_u16(tb.qs[lr + 2u] + q_off), qb3 = ldg_cs_u16(tb.qs[lr + 3u] + q_off);
            const uint32_t sb0 = ldg_cs_u8(tb.signs[lr + 0u] + sg_off), sb1 = ldg_cs_u8(tb.signs[lr + 1u] + sg_off);
            const uint32_t sb2 = ldg_cs_u8(tb.signs[lr + 2u] + sg_off), sb3 = ldg_cs_u8(tb.signs[lr + 3u] + sg_off);
            const uint32_t hb0 = ldg_cs_u8(&tb.qh[lr + 0u][s]), hb1 = ldg_cs_u8(&tb.qh[lr + 1u][s]);
            const uint32_t hb2 = ldg_cs_u8(&tb.qh[lr + 2u][s]), hb3 = ldg_cs_u8(&tb.qh[lr + 3u][s]);
            const uint2    db4 = ldg_cs_u64(tb.d + lr);
            const uint4    scb4 = ldg_cs_u128(tb.scales[lr]);

            const float4 xa0 = ldg_nc_f4(x_a + kt * 256u + x_off);
            const float4 xa1 = ldg_nc_f4(x_a + kt * 256u + x_off + 4u);

            float fa0, fa1, fa2, fa3;
            decode_iq3s_scales_4_loaded(da4, sca4, s_shift, fa0, fa1, fa2, fa3);

            a0 = fmaf(fa0, dot_iq3s_h4_8_fast(qa0, sa0, ha0, sh1, sh2, s_lut.iq3_h4, xa0, xa1), a0);
            a1 = fmaf(fa1, dot_iq3s_h4_8_fast(qa1, sa1, ha1, sh1, sh2, s_lut.iq3_h4, xa0, xa1), a1);
            a2 = fmaf(fa2, dot_iq3s_h4_8_fast(qa2, sa2, ha2, sh1, sh2, s_lut.iq3_h4, xa0, xa1), a2);
            a3 = fmaf(fa3, dot_iq3s_h4_8_fast(qa3, sa3, ha3, sh1, sh2, s_lut.iq3_h4, xa0, xa1), a3);

            const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 256u + x_off);
            const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 256u + x_off + 4u);

            float fb0, fb1, fb2, fb3;
            decode_iq3s_scales_4_loaded(db4, scb4, s_shift, fb0, fb1, fb2, fb3);

            b0 = fmaf(fb0, dot_iq3s_h4_8_fast(qb0, sb0, hb0, sh1, sh2, s_lut.iq3_h4, xb0, xb1), b0);
            b1 = fmaf(fb1, dot_iq3s_h4_8_fast(qb1, sb1, hb1, sh1, sh2, s_lut.iq3_h4, xb0, xb1), b1);
            b2 = fmaf(fb2, dot_iq3s_h4_8_fast(qb2, sb2, hb2, sh1, sh2, s_lut.iq3_h4, xb0, xb1), b2);
            b3 = fmaf(fb3, dot_iq3s_h4_8_fast(qb3, sb3, hb3, sh1, sh2, s_lut.iq3_h4, xb0, xb1), b3);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ4_XS) {
        const uint32_t k_tiles = cols >> 8;
        const auto* ta_arr = reinterpret_cast<const Tile128IQ4XS*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128IQ4XS*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        const float lut_f32 = k_iq4nl_f32[lane & 15u];
        const uint32_t q_off = s * 16u + w * 4u;
        const uint32_t x_off = s * 32u + w * 4u;
        const uint32_t sl_sh = 4u * s;
        const uint32_t sh_sh = 2u * s;

        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const auto& ta = ta_arr[kt];
            const auto& tb = tb_arr[kt];

            const uint32_t qa0 = ldg_cs_u32(ta.qs[lr + 0u] + q_off), qa1 = ldg_cs_u32(ta.qs[lr + 1u] + q_off);
            const uint32_t qa2 = ldg_cs_u32(ta.qs[lr + 2u] + q_off), qa3 = ldg_cs_u32(ta.qs[lr + 3u] + q_off);
            const uint2    da4 = ldg_cs_u64(ta.d + lr), sha4 = ldg_cs_u64(ta.scales_h + lr);
            const uint4    sla4 = ldg_cs_u128(ta.scales_l[lr]);

            const uint32_t qb0 = ldg_cs_u32(tb.qs[lr + 0u] + q_off), qb1 = ldg_cs_u32(tb.qs[lr + 1u] + q_off);
            const uint32_t qb2 = ldg_cs_u32(tb.qs[lr + 2u] + q_off), qb3 = ldg_cs_u32(tb.qs[lr + 3u] + q_off);
            const uint2    db4 = ldg_cs_u64(tb.d + lr), shb4 = ldg_cs_u64(tb.scales_h + lr);
            const uint4    slb4 = ldg_cs_u128(tb.scales_l[lr]);

            const float4 xalo = ldg_nc_f4(x_a + kt * 256u + x_off);
            const float4 xahi = ldg_nc_f4(x_a + kt * 256u + x_off + 16u);
            float fa0, fa1, fa2, fa3;
            decode_iq4xs_scales_4_loaded(da4, sha4, sla4, sl_sh, sh_sh, fa0, fa1, fa2, fa3);
            a0 = fmaf(fa0, eval_iq4_u32_shfl(qa0, lut_f32, xalo, xahi), a0);
            a1 = fmaf(fa1, eval_iq4_u32_shfl(qa1, lut_f32, xalo, xahi), a1);
            a2 = fmaf(fa2, eval_iq4_u32_shfl(qa2, lut_f32, xalo, xahi), a2);
            a3 = fmaf(fa3, eval_iq4_u32_shfl(qa3, lut_f32, xalo, xahi), a3);

            const float4 xblo = SameX ? xalo : ldg_nc_f4(x_b + kt * 256u + x_off);
            const float4 xbhi = SameX ? xahi : ldg_nc_f4(x_b + kt * 256u + x_off + 16u);
            float fb0, fb1, fb2, fb3;
            decode_iq4xs_scales_4_loaded(db4, shb4, slb4, sl_sh, sh_sh, fb0, fb1, fb2, fb3);
            b0 = fmaf(fb0, eval_iq4_u32_shfl(qb0, lut_f32, xblo, xbhi), b0);
            b1 = fmaf(fb1, eval_iq4_u32_shfl(qb1, lut_f32, xblo, xbhi), b1);
            b2 = fmaf(fb2, eval_iq4_u32_shfl(qb2, lut_f32, xblo, xbhi), b2);
            b3 = fmaf(fb3, eval_iq4_u32_shfl(qb3, lut_f32, xblo, xbhi), b3);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q4_K) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t g = lane >> 3, wk = lane & 7u;
        const uint32_t qs_off = lane * 4u, x_lo_o = g * 64u + wk * 4u, x_hi_o = x_lo_o + 32u;
        const auto* ta_arr = reinterpret_cast<const Tile128Q4K*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128Q4K*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const Tile128Q4K* ta = ta_arr + kt;
            const Tile128Q4K* tb = tb_arr + kt;
            const uint32_t qa0 = ldg_cs_u32(ta->qs[lr + 0u] + qs_off), qa1 = ldg_cs_u32(ta->qs[lr + 1u] + qs_off);
            const uint32_t qa2 = ldg_cs_u32(ta->qs[lr + 2u] + qs_off), qa3 = ldg_cs_u32(ta->qs[lr + 3u] + qs_off);
            const uint16_t dma = ldg_cs_u16((lane < 4u) ? &ta->d[lr + lane] : &ta->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t sca = ldg_cs_u32(reinterpret_cast<const uint32_t*>(ta->scales[lr]) + ((lane < 12u) ? lane : 0u));

            const uint32_t qb0 = ldg_cs_u32(tb->qs[lr + 0u] + qs_off), qb1 = ldg_cs_u32(tb->qs[lr + 1u] + qs_off);
            const uint32_t qb2 = ldg_cs_u32(tb->qs[lr + 2u] + qs_off), qb3 = ldg_cs_u32(tb->qs[lr + 3u] + qs_off);
            const uint16_t dmb = ldg_cs_u16((lane < 4u) ? &tb->d[lr + lane] : &tb->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t scb = ldg_cs_u32(reinterpret_cast<const uint32_t*>(tb->scales[lr]) + ((lane < 12u) ? lane : 0u));

            const float4 xa0 = ldg_nc_f4(x_a + kt * 256u + x_lo_o), xa1 = ldg_nc_f4(x_a + kt * 256u + x_hi_o);
            const float sxa0 = f4_sum(xa0), sxa1 = f4_sum(xa1);
            float dl0, dl1, ml0, ml1;
            extract_k4_hdr_row(dma, sca, 0u, g, dl0, dl1, ml0, ml1); a0 = __fadd_rn(a0, eval_q4k_word(qa0, xa0, xa1, sxa0, sxa1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dma, sca, 1u, g, dl0, dl1, ml0, ml1); a1 = __fadd_rn(a1, eval_q4k_word(qa1, xa0, xa1, sxa0, sxa1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dma, sca, 2u, g, dl0, dl1, ml0, ml1); a2 = __fadd_rn(a2, eval_q4k_word(qa2, xa0, xa1, sxa0, sxa1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dma, sca, 3u, g, dl0, dl1, ml0, ml1); a3 = __fadd_rn(a3, eval_q4k_word(qa3, xa0, xa1, sxa0, sxa1, dl0, dl1, ml0, ml1));

            const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 256u + x_lo_o);
            const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 256u + x_hi_o);
            const float sxb0 = SameX ? sxa0 : f4_sum(xb0), sxb1 = SameX ? sxa1 : f4_sum(xb1);
            extract_k4_hdr_row(dmb, scb, 0u, g, dl0, dl1, ml0, ml1); b0 = __fadd_rn(b0, eval_q4k_word(qb0, xb0, xb1, sxb0, sxb1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dmb, scb, 1u, g, dl0, dl1, ml0, ml1); b1 = __fadd_rn(b1, eval_q4k_word(qb1, xb0, xb1, sxb0, sxb1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dmb, scb, 2u, g, dl0, dl1, ml0, ml1); b2 = __fadd_rn(b2, eval_q4k_word(qb2, xb0, xb1, sxb0, sxb1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dmb, scb, 3u, g, dl0, dl1, ml0, ml1); b3 = __fadd_rn(b3, eval_q4k_word(qb3, xb0, xb1, sxb0, sxb1, dl0, dl1, ml0, ml1));
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q5_K) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t g = lane >> 3, g_sh2 = g * 2u, wk = lane & 7u;
        const uint32_t qs_off = lane * 4u, qh_off = wk * 4u, x_lo_o = g * 64u + wk * 4u, x_hi_o = x_lo_o + 32u;
        const auto* ta_arr = reinterpret_cast<const Tile128Q5K*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128Q5K*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const Tile128Q5K* ta = ta_arr + kt;
            const Tile128Q5K* tb = tb_arr + kt;
            const uint32_t qa0 = ldg_cs_u32(ta->qs[lr + 0u] + qs_off), qa1 = ldg_cs_u32(ta->qs[lr + 1u] + qs_off);
            const uint32_t qa2 = ldg_cs_u32(ta->qs[lr + 2u] + qs_off), qa3 = ldg_cs_u32(ta->qs[lr + 3u] + qs_off);
            const uint32_t ha0 = ldg_cs_u32(ta->qh[lr + 0u] + qh_off), ha1 = ldg_cs_u32(ta->qh[lr + 1u] + qh_off);
            const uint32_t ha2 = ldg_cs_u32(ta->qh[lr + 2u] + qh_off), ha3 = ldg_cs_u32(ta->qh[lr + 3u] + qh_off);
            const uint16_t dma = ldg_cs_u16((lane < 4u) ? &ta->d[lr + lane] : &ta->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t sca = ldg_cs_u32(reinterpret_cast<const uint32_t*>(ta->scales[lr]) + ((lane < 12u) ? lane : 0u));

            const uint32_t qb0 = ldg_cs_u32(tb->qs[lr + 0u] + qs_off), qb1 = ldg_cs_u32(tb->qs[lr + 1u] + qs_off);
            const uint32_t qb2 = ldg_cs_u32(tb->qs[lr + 2u] + qs_off), qb3 = ldg_cs_u32(tb->qs[lr + 3u] + qs_off);
            const uint32_t hb0 = ldg_cs_u32(tb->qh[lr + 0u] + qh_off), hb1 = ldg_cs_u32(tb->qh[lr + 1u] + qh_off);
            const uint32_t hb2 = ldg_cs_u32(tb->qh[lr + 2u] + qh_off), hb3 = ldg_cs_u32(tb->qh[lr + 3u] + qh_off);
            const uint16_t dmb = ldg_cs_u16((lane < 4u) ? &tb->d[lr + lane] : &tb->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t scb = ldg_cs_u32(reinterpret_cast<const uint32_t*>(tb->scales[lr]) + ((lane < 12u) ? lane : 0u));

            const float4 xa0 = ldg_nc_f4(x_a + kt * 256u + x_lo_o), xa1 = ldg_nc_f4(x_a + kt * 256u + x_hi_o);
            const float sxa0 = f4_sum(xa0), sxa1 = f4_sum(xa1);
            float dl0, dl1, ml0, ml1;
            extract_k4_hdr_row(dma, sca, 0u, g, dl0, dl1, ml0, ml1); a0 = __fadd_rn(a0, eval_q5k_word(qa0, ha0, g_sh2, xa0, xa1, sxa0, sxa1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dma, sca, 1u, g, dl0, dl1, ml0, ml1); a1 = __fadd_rn(a1, eval_q5k_word(qa1, ha1, g_sh2, xa0, xa1, sxa0, sxa1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dma, sca, 2u, g, dl0, dl1, ml0, ml1); a2 = __fadd_rn(a2, eval_q5k_word(qa2, ha2, g_sh2, xa0, xa1, sxa0, sxa1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dma, sca, 3u, g, dl0, dl1, ml0, ml1); a3 = __fadd_rn(a3, eval_q5k_word(qa3, ha3, g_sh2, xa0, xa1, sxa0, sxa1, dl0, dl1, ml0, ml1));

            const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 256u + x_lo_o);
            const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 256u + x_hi_o);
            const float sxb0 = SameX ? sxa0 : f4_sum(xb0), sxb1 = SameX ? sxa1 : f4_sum(xb1);
            extract_k4_hdr_row(dmb, scb, 0u, g, dl0, dl1, ml0, ml1); b0 = __fadd_rn(b0, eval_q5k_word(qb0, hb0, g_sh2, xb0, xb1, sxb0, sxb1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dmb, scb, 1u, g, dl0, dl1, ml0, ml1); b1 = __fadd_rn(b1, eval_q5k_word(qb1, hb1, g_sh2, xb0, xb1, sxb0, sxb1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dmb, scb, 2u, g, dl0, dl1, ml0, ml1); b2 = __fadd_rn(b2, eval_q5k_word(qb2, hb2, g_sh2, xb0, xb1, sxb0, sxb1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dmb, scb, 3u, g, dl0, dl1, ml0, ml1); b3 = __fadd_rn(b3, eval_q5k_word(qb3, hb3, g_sh2, xb0, xb1, sxb0, sxb1, dl0, dl1, ml0, ml1));
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q6_K) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t half_idx = lane >> 4, q_pair = (lane >> 3) & 1u, qp2 = q_pair * 2u, wk = lane & 7u;
        const uint32_t ql_off = lane * 4u, qh_off = half_idx * 32u + wk * 4u;
        const uint32_t sc_w_lo = half_idx * 2u, sc_b_sh = (qp2 + (wk >> 2)) * 8u;
        const uint32_t x_lo_o = half_idx * 128u + q_pair * 32u + wk * 4u, x_hi_o = x_lo_o + 64u;
        const auto* ta_arr = reinterpret_cast<const Tile128Q6K*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128Q6K*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        auto eval_row = [&](float& acc, uint32_t qlw, uint32_t qhw, uint16_t d_s, uint32_t sc_s,
                            uint32_t r, float4 x0, float4 x1) {
            const float d_r = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(r)));
            const uint32_t sw_lo = __shfl_sync(0xFFFFFFFFu, sc_s, static_cast<int>(r * 4u + sc_w_lo));
            const uint32_t sw_hi = __shfl_sync(0xFFFFFFFFu, sc_s, static_cast<int>(r * 4u + sc_w_lo + 1u));
            const float dl0 = d_r * static_cast<float>(static_cast<int8_t>(sw_lo >> sc_b_sh));
            const float dl1 = d_r * static_cast<float>(static_cast<int8_t>(sw_hi >> sc_b_sh));
            acc = __fadd_rn(acc, eval_q6k_word(qlw, qhw, qp2, x0, x1, dl0, dl1));
        };
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const Tile128Q6K* ta = ta_arr + kt;
            const Tile128Q6K* tb = tb_arr + kt;
            const uint32_t qa0 = ldg_cs_u32(ta->ql[lr + 0u] + ql_off), qa1 = ldg_cs_u32(ta->ql[lr + 1u] + ql_off);
            const uint32_t qa2 = ldg_cs_u32(ta->ql[lr + 2u] + ql_off), qa3 = ldg_cs_u32(ta->ql[lr + 3u] + ql_off);
            const uint32_t ha0 = ldg_cs_u32(ta->qh[lr + 0u] + qh_off), ha1 = ldg_cs_u32(ta->qh[lr + 1u] + qh_off);
            const uint32_t ha2 = ldg_cs_u32(ta->qh[lr + 2u] + qh_off), ha3 = ldg_cs_u32(ta->qh[lr + 3u] + qh_off);
            const uint16_t da_s = ldg_cs_u16(&ta->d[lr + (lane & 3u)]);
            const uint32_t sca_s = ldg_cs_u32(reinterpret_cast<const uint32_t*>(ta->scales[lr]) + (lane & 15u));

            const uint32_t qb0 = ldg_cs_u32(tb->ql[lr + 0u] + ql_off), qb1 = ldg_cs_u32(tb->ql[lr + 1u] + ql_off);
            const uint32_t qb2 = ldg_cs_u32(tb->ql[lr + 2u] + ql_off), qb3 = ldg_cs_u32(tb->ql[lr + 3u] + ql_off);
            const uint32_t hb0 = ldg_cs_u32(tb->qh[lr + 0u] + qh_off), hb1 = ldg_cs_u32(tb->qh[lr + 1u] + qh_off);
            const uint32_t hb2 = ldg_cs_u32(tb->qh[lr + 2u] + qh_off), hb3 = ldg_cs_u32(tb->qh[lr + 3u] + qh_off);
            const uint16_t db_s = ldg_cs_u16(&tb->d[lr + (lane & 3u)]);
            const uint32_t scb_s = ldg_cs_u32(reinterpret_cast<const uint32_t*>(tb->scales[lr]) + (lane & 15u));

            const float4 xa0 = ldg_nc_f4(x_a + kt * 256u + x_lo_o), xa1 = ldg_nc_f4(x_a + kt * 256u + x_hi_o);
            eval_row(a0, qa0, ha0, da_s, sca_s, 0u, xa0, xa1); eval_row(a1, qa1, ha1, da_s, sca_s, 1u, xa0, xa1);
            eval_row(a2, qa2, ha2, da_s, sca_s, 2u, xa0, xa1); eval_row(a3, qa3, ha3, da_s, sca_s, 3u, xa0, xa1);

            const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 256u + x_lo_o);
            const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 256u + x_hi_o);
            eval_row(b0, qb0, hb0, db_s, scb_s, 0u, xb0, xb1); eval_row(b1, qb1, hb1, db_s, scb_s, 1u, xb0, xb1);
            eval_row(b2, qb2, hb2, db_s, scb_s, 2u, xb0, xb1); eval_row(b3, qb3, hb3, db_s, scb_s, 3u, xb0, xb1);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q8_0) {
        const uint32_t k_tiles = cols >> 7;
        const uint32_t t_off = lane >> 4, sub = s & 3u;
        const uint32_t qs_off = sub * 32u + w * 8u, x_off = t_off * 128u + qs_off;
        const uint32_t d_src0 = (t_off << 4) | sub, lr_d = lr + sub, s_d = w;
        const auto* ta_arr = reinterpret_cast<const Tile128Q8_0*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128Q8_0*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const Tile128Q8_0* ta = ta_arr + kt + t_off;
            const Tile128Q8_0* tb = tb_arr + kt + t_off;
            const uint2 qa0 = ldg_cs_u64(ta->qs[lr + 0u] + qs_off), qa1 = ldg_cs_u64(ta->qs[lr + 1u] + qs_off);
            const uint2 qa2 = ldg_cs_u64(ta->qs[lr + 2u] + qs_off), qa3 = ldg_cs_u64(ta->qs[lr + 3u] + qs_off);
            const uint16_t da_s = ldg_cs_u16(&ta->d[lr_d][s_d]);
            const uint2 qb0 = ldg_cs_u64(tb->qs[lr + 0u] + qs_off), qb1 = ldg_cs_u64(tb->qs[lr + 1u] + qs_off);
            const uint2 qb2 = ldg_cs_u64(tb->qs[lr + 2u] + qs_off), qb3 = ldg_cs_u64(tb->qs[lr + 3u] + qs_off);
            const uint16_t db_s = ldg_cs_u16(&tb->d[lr_d][s_d]);
            const float4 xa0 = ldg_nc_f4(x_a + kt * 128u + x_off), xa1 = ldg_nc_f4(x_a + kt * 128u + x_off + 4u);
            a0 = __fadd_rn(a0, eval_q8_0_u2(qa0, xa0, xa1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, da_s, static_cast<int>(d_src0 + 0u)))));
            a1 = __fadd_rn(a1, eval_q8_0_u2(qa1, xa0, xa1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, da_s, static_cast<int>(d_src0 + 4u)))));
            a2 = __fadd_rn(a2, eval_q8_0_u2(qa2, xa0, xa1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, da_s, static_cast<int>(d_src0 + 8u)))));
            a3 = __fadd_rn(a3, eval_q8_0_u2(qa3, xa0, xa1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, da_s, static_cast<int>(d_src0 + 12u)))));
            const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 128u + x_off);
            const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 128u + x_off + 4u);
            b0 = __fadd_rn(b0, eval_q8_0_u2(qb0, xb0, xb1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, db_s, static_cast<int>(d_src0 + 0u)))));
            b1 = __fadd_rn(b1, eval_q8_0_u2(qb1, xb0, xb1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, db_s, static_cast<int>(d_src0 + 4u)))));
            b2 = __fadd_rn(b2, eval_q8_0_u2(qb2, xb0, xb1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, db_s, static_cast<int>(d_src0 + 8u)))));
            b3 = __fadd_rn(b3, eval_q8_0_u2(qb3, xb0, xb1, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, db_s, static_cast<int>(d_src0 + 12u)))));
        }
        if (kt < k_tiles) {
            const Tile128Q8_0* ta = ta_arr + kt;
            const Tile128Q8_0* tb = tb_arr + kt;
            const uint2 qa0 = ldg_cs_u64(ta->qs[lr + 0u] + qs_off), qa1 = ldg_cs_u64(ta->qs[lr + 1u] + qs_off);
            const uint2 qa2 = ldg_cs_u64(ta->qs[lr + 2u] + qs_off), qa3 = ldg_cs_u64(ta->qs[lr + 3u] + qs_off);
            const uint16_t da_s = ldg_cs_u16(&ta->d[lr_d][s_d]);
            const uint2 qb0 = ldg_cs_u64(tb->qs[lr + 0u] + qs_off), qb1 = ldg_cs_u64(tb->qs[lr + 1u] + qs_off);
            const uint2 qb2 = ldg_cs_u64(tb->qs[lr + 2u] + qs_off), qb3 = ldg_cs_u64(tb->qs[lr + 3u] + qs_off);
            const uint16_t db_s = ldg_cs_u16(&tb->d[lr_d][s_d]);
            const float da0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, da_s, static_cast<int>(sub + 0u)));
            const float da1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, da_s, static_cast<int>(sub + 4u)));
            const float da2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, da_s, static_cast<int>(sub + 8u)));
            const float da3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, da_s, static_cast<int>(sub + 12u)));
            const float db0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, db_s, static_cast<int>(sub + 0u)));
            const float db1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, db_s, static_cast<int>(sub + 4u)));
            const float db2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, db_s, static_cast<int>(sub + 8u)));
            const float db3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, db_s, static_cast<int>(sub + 12u)));
            if (t_off == 0u) {
                const float4 xa0 = ldg_nc_f4(x_a + kt * 128u + qs_off), xa1 = ldg_nc_f4(x_a + kt * 128u + qs_off + 4u);
                a0 = __fadd_rn(a0, eval_q8_0_u2(qa0, xa0, xa1, da0)); a1 = __fadd_rn(a1, eval_q8_0_u2(qa1, xa0, xa1, da1));
                a2 = __fadd_rn(a2, eval_q8_0_u2(qa2, xa0, xa1, da2)); a3 = __fadd_rn(a3, eval_q8_0_u2(qa3, xa0, xa1, da3));
                const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 128u + qs_off);
                const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 128u + qs_off + 4u);
                b0 = __fadd_rn(b0, eval_q8_0_u2(qb0, xb0, xb1, db0)); b1 = __fadd_rn(b1, eval_q8_0_u2(qb1, xb0, xb1, db1));
                b2 = __fadd_rn(b2, eval_q8_0_u2(qb2, xb0, xb1, db2)); b3 = __fadd_rn(b3, eval_q8_0_u2(qb3, xb0, xb1, db3));
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_MXFP4) {
        const uint32_t k_tiles = cols >> 7;
        const uint32_t t_off = lane >> 4, sub = s & 3u;
        const uint32_t qs_off = sub * 16u + w * 4u, x_lo_o = s * 32u + w * 4u, x_hi_o = x_lo_o + 16u;
        const uint32_t e_src0 = (t_off << 4) | sub, lr_e = lr + sub, s_e = w;
        const auto* ta_arr = reinterpret_cast<const Tile128Mxfp4*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128Mxfp4*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const Tile128Mxfp4* ta = ta_arr + kt + t_off;
            const Tile128Mxfp4* tb = tb_arr + kt + t_off;
            const uint32_t qa0 = ldg_cs_u32(ta->qs[lr + 0u] + qs_off), qa1 = ldg_cs_u32(ta->qs[lr + 1u] + qs_off);
            const uint32_t qa2 = ldg_cs_u32(ta->qs[lr + 2u] + qs_off), qa3 = ldg_cs_u32(ta->qs[lr + 3u] + qs_off);
            const uint8_t  ea_s = ldg_cs_u8(&ta->e[lr_e][s_e]);
            const uint32_t qb0 = ldg_cs_u32(tb->qs[lr + 0u] + qs_off), qb1 = ldg_cs_u32(tb->qs[lr + 1u] + qs_off);
            const uint32_t qb2 = ldg_cs_u32(tb->qs[lr + 2u] + qs_off), qb3 = ldg_cs_u32(tb->qs[lr + 3u] + qs_off);
            const uint8_t  eb_s = ldg_cs_u8(&tb->e[lr_e][s_e]);
            const float4 xa0 = ldg_nc_f4(x_a + kt * 128u + x_lo_o), xa1 = ldg_nc_f4(x_a + kt * 128u + x_hi_o);
            a0 = __fadd_rn(a0, eval_mxfp4_word(qa0, xa0, xa1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, ea_s, static_cast<int>(e_src0 + 0u)))));
            a1 = __fadd_rn(a1, eval_mxfp4_word(qa1, xa0, xa1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, ea_s, static_cast<int>(e_src0 + 4u)))));
            a2 = __fadd_rn(a2, eval_mxfp4_word(qa2, xa0, xa1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, ea_s, static_cast<int>(e_src0 + 8u)))));
            a3 = __fadd_rn(a3, eval_mxfp4_word(qa3, xa0, xa1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, ea_s, static_cast<int>(e_src0 + 12u)))));
            const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 128u + x_lo_o);
            const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 128u + x_hi_o);
            b0 = __fadd_rn(b0, eval_mxfp4_word(qb0, xb0, xb1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, eb_s, static_cast<int>(e_src0 + 0u)))));
            b1 = __fadd_rn(b1, eval_mxfp4_word(qb1, xb0, xb1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, eb_s, static_cast<int>(e_src0 + 4u)))));
            b2 = __fadd_rn(b2, eval_mxfp4_word(qb2, xb0, xb1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, eb_s, static_cast<int>(e_src0 + 8u)))));
            b3 = __fadd_rn(b3, eval_mxfp4_word(qb3, xb0, xb1, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, eb_s, static_cast<int>(e_src0 + 12u)))));
        }
        if (kt < k_tiles) {
            const Tile128Mxfp4* ta = ta_arr + kt;
            const Tile128Mxfp4* tb = tb_arr + kt;
            const uint32_t qa0 = ldg_cs_u32(ta->qs[lr + 0u] + qs_off), qa1 = ldg_cs_u32(ta->qs[lr + 1u] + qs_off);
            const uint32_t qa2 = ldg_cs_u32(ta->qs[lr + 2u] + qs_off), qa3 = ldg_cs_u32(ta->qs[lr + 3u] + qs_off);
            const uint8_t  ea_s = ldg_cs_u8(&ta->e[lr_e][s_e]);
            const uint32_t qb0 = ldg_cs_u32(tb->qs[lr + 0u] + qs_off), qb1 = ldg_cs_u32(tb->qs[lr + 1u] + qs_off);
            const uint32_t qb2 = ldg_cs_u32(tb->qs[lr + 2u] + qs_off), qb3 = ldg_cs_u32(tb->qs[lr + 3u] + qs_off);
            const uint8_t  eb_s = ldg_cs_u8(&tb->e[lr_e][s_e]);
            const float da0 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, ea_s, static_cast<int>(sub + 0u)));
            const float da1 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, ea_s, static_cast<int>(sub + 4u)));
            const float da2 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, ea_s, static_cast<int>(sub + 8u)));
            const float da3 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, ea_s, static_cast<int>(sub + 12u)));
            const float db0 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, eb_s, static_cast<int>(sub + 0u)));
            const float db1 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, eb_s, static_cast<int>(sub + 4u)));
            const float db2 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, eb_s, static_cast<int>(sub + 8u)));
            const float db3 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, eb_s, static_cast<int>(sub + 12u)));
            if (t_off == 0u) {
                const float4 xa0 = ldg_nc_f4(x_a + kt * 128u + sub * 32u + w * 4u);
                const float4 xa1 = ldg_nc_f4(x_a + kt * 128u + sub * 32u + w * 4u + 16u);
                a0 = __fadd_rn(a0, eval_mxfp4_word(qa0, xa0, xa1, da0)); a1 = __fadd_rn(a1, eval_mxfp4_word(qa1, xa0, xa1, da1));
                a2 = __fadd_rn(a2, eval_mxfp4_word(qa2, xa0, xa1, da2)); a3 = __fadd_rn(a3, eval_mxfp4_word(qa3, xa0, xa1, da3));
                const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 128u + sub * 32u + w * 4u);
                const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 128u + sub * 32u + w * 4u + 16u);
                b0 = __fadd_rn(b0, eval_mxfp4_word(qb0, xb0, xb1, db0)); b1 = __fadd_rn(b1, eval_mxfp4_word(qb1, xb0, xb1, db1));
                b2 = __fadd_rn(b2, eval_mxfp4_word(qb2, xb0, xb1, db2)); b3 = __fadd_rn(b3, eval_mxfp4_word(qb3, xb0, xb1, db3));
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ4_NL) {
        const uint32_t k_tiles = cols >> 7;
        const uint32_t t_off = lane >> 4, sub = s & 3u;
        const uint32_t q_off = sub * 16u + w * 4u, x_off = s * 32u + w * 4u;
        const float lut_f32 = k_iq4nl_f32[lane & 15u];
        const auto* ta_arr = reinterpret_cast<const Tile128IQ4NL*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128IQ4NL*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const auto& ta = ta_arr[kt + t_off];
            const auto& tb = tb_arr[kt + t_off];
            const uint32_t qa0 = ldg_cs_u32(ta.qs[lr + 0u] + q_off), qa1 = ldg_cs_u32(ta.qs[lr + 1u] + q_off);
            const uint32_t qa2 = ldg_cs_u32(ta.qs[lr + 2u] + q_off), qa3 = ldg_cs_u32(ta.qs[lr + 3u] + q_off);
            const float da0 = fp16_bits_to_f32(__ldg(&ta.d[lr + 0u][sub])), da1 = fp16_bits_to_f32(__ldg(&ta.d[lr + 1u][sub]));
            const float da2 = fp16_bits_to_f32(__ldg(&ta.d[lr + 2u][sub])), da3 = fp16_bits_to_f32(__ldg(&ta.d[lr + 3u][sub]));
            const uint32_t qb0 = ldg_cs_u32(tb.qs[lr + 0u] + q_off), qb1 = ldg_cs_u32(tb.qs[lr + 1u] + q_off);
            const uint32_t qb2 = ldg_cs_u32(tb.qs[lr + 2u] + q_off), qb3 = ldg_cs_u32(tb.qs[lr + 3u] + q_off);
            const float db0 = fp16_bits_to_f32(__ldg(&tb.d[lr + 0u][sub])), db1 = fp16_bits_to_f32(__ldg(&tb.d[lr + 1u][sub]));
            const float db2 = fp16_bits_to_f32(__ldg(&tb.d[lr + 2u][sub])), db3 = fp16_bits_to_f32(__ldg(&tb.d[lr + 3u][sub]));
            const float4 xalo = ldg_nc_f4(x_a + kt * 128u + x_off), xahi = ldg_nc_f4(x_a + kt * 128u + x_off + 16u);
            a0 = fmaf(da0, eval_iq4_u32_shfl(qa0, lut_f32, xalo, xahi), a0);
            a1 = fmaf(da1, eval_iq4_u32_shfl(qa1, lut_f32, xalo, xahi), a1);
            a2 = fmaf(da2, eval_iq4_u32_shfl(qa2, lut_f32, xalo, xahi), a2);
            a3 = fmaf(da3, eval_iq4_u32_shfl(qa3, lut_f32, xalo, xahi), a3);
            const float4 xblo = SameX ? xalo : ldg_nc_f4(x_b + kt * 128u + x_off);
            const float4 xbhi = SameX ? xahi : ldg_nc_f4(x_b + kt * 128u + x_off + 16u);
            b0 = fmaf(db0, eval_iq4_u32_shfl(qb0, lut_f32, xblo, xbhi), b0);
            b1 = fmaf(db1, eval_iq4_u32_shfl(qb1, lut_f32, xblo, xbhi), b1);
            b2 = fmaf(db2, eval_iq4_u32_shfl(qb2, lut_f32, xblo, xbhi), b2);
            b3 = fmaf(db3, eval_iq4_u32_shfl(qb3, lut_f32, xblo, xbhi), b3);
        }
        if (kt < k_tiles) {
            const bool active = (t_off == 0u);
            const auto& ta = ta_arr[kt];
            const auto& tb = tb_arr[kt];
            float da0 = 0.f, da1 = 0.f, da2 = 0.f, da3 = 0.f;
            float db0 = 0.f, db1 = 0.f, db2 = 0.f, db3 = 0.f;
            uint32_t qa0 = 0u, qa1 = 0u, qa2 = 0u, qa3 = 0u, qb0 = 0u, qb1 = 0u, qb2 = 0u, qb3 = 0u;
            float4 xalo = make_float4(0.f, 0.f, 0.f, 0.f), xahi = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 xblo = make_float4(0.f, 0.f, 0.f, 0.f), xbhi = make_float4(0.f, 0.f, 0.f, 0.f);
            if (active) {
                da0 = fp16_bits_to_f32(__ldg(&ta.d[lr + 0u][sub])); da1 = fp16_bits_to_f32(__ldg(&ta.d[lr + 1u][sub]));
                da2 = fp16_bits_to_f32(__ldg(&ta.d[lr + 2u][sub])); da3 = fp16_bits_to_f32(__ldg(&ta.d[lr + 3u][sub]));
                db0 = fp16_bits_to_f32(__ldg(&tb.d[lr + 0u][sub])); db1 = fp16_bits_to_f32(__ldg(&tb.d[lr + 1u][sub]));
                db2 = fp16_bits_to_f32(__ldg(&tb.d[lr + 2u][sub])); db3 = fp16_bits_to_f32(__ldg(&tb.d[lr + 3u][sub]));
                qa0 = ldg_cs_u32(ta.qs[lr + 0u] + q_off); qa1 = ldg_cs_u32(ta.qs[lr + 1u] + q_off);
                qa2 = ldg_cs_u32(ta.qs[lr + 2u] + q_off); qa3 = ldg_cs_u32(ta.qs[lr + 3u] + q_off);
                qb0 = ldg_cs_u32(tb.qs[lr + 0u] + q_off); qb1 = ldg_cs_u32(tb.qs[lr + 1u] + q_off);
                qb2 = ldg_cs_u32(tb.qs[lr + 2u] + q_off); qb3 = ldg_cs_u32(tb.qs[lr + 3u] + q_off);
                xalo = ldg_nc_f4(x_a + kt * 128u + x_off); xahi = ldg_nc_f4(x_a + kt * 128u + x_off + 16u);
                xblo = SameX ? xalo : ldg_nc_f4(x_b + kt * 128u + x_off);
                xbhi = SameX ? xahi : ldg_nc_f4(x_b + kt * 128u + x_off + 16u);
            }
            a0 = fmaf(da0, eval_iq4_u32_shfl(qa0, lut_f32, xalo, xahi), a0); a1 = fmaf(da1, eval_iq4_u32_shfl(qa1, lut_f32, xalo, xahi), a1);
            a2 = fmaf(da2, eval_iq4_u32_shfl(qa2, lut_f32, xalo, xahi), a2); a3 = fmaf(da3, eval_iq4_u32_shfl(qa3, lut_f32, xalo, xahi), a3);
            b0 = fmaf(db0, eval_iq4_u32_shfl(qb0, lut_f32, xblo, xbhi), b0); b1 = fmaf(db1, eval_iq4_u32_shfl(qb1, lut_f32, xblo, xbhi), b1);
            b2 = fmaf(db2, eval_iq4_u32_shfl(qb2, lut_f32, xblo, xbhi), b2); b3 = fmaf(db3, eval_iq4_u32_shfl(qb3, lut_f32, xblo, xbhi), b3);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ2_XXS) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t x_off = lane * 8u, l8 = 8u * w, l7 = 7u * w;
        const auto* ta_arr = reinterpret_cast<const Tile128IQ2XXS*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128IQ2XXS*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const auto& ta = ta_arr[kt];
            const auto& tb = tb_arr[kt];
            const uint2 qa0 = ldg_cs_u64(ta.qs[lr + 0u] + 4u * s), qa1 = ldg_cs_u64(ta.qs[lr + 1u] + 4u * s);
            const uint2 qa2 = ldg_cs_u64(ta.qs[lr + 2u] + 4u * s), qa3 = ldg_cs_u64(ta.qs[lr + 3u] + 4u * s);
            const uint2 da4 = ldg_cs_u64(ta.d + lr);
            const uint2 qb0 = ldg_cs_u64(tb.qs[lr + 0u] + 4u * s), qb1 = ldg_cs_u64(tb.qs[lr + 1u] + 4u * s);
            const uint2 qb2 = ldg_cs_u64(tb.qs[lr + 2u] + 4u * s), qb3 = ldg_cs_u64(tb.qs[lr + 3u] + 4u * s);
            const uint2 db4 = ldg_cs_u64(tb.d + lr);

            const float4 xa0 = ldg_nc_f4(x_a + kt * 256u + x_off), xa1 = ldg_nc_f4(x_a + kt * 256u + x_off + 4u);
            const float2 da01 = __half22float2(*reinterpret_cast<const __half2*>(&da4.x));
            const float2 da23 = __half22float2(*reinterpret_cast<const __half2*>(&da4.y));
            a0 = fmaf(da01.x * fmaf(static_cast<float>(qa0.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(qa0, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xa0, xa1), a0);
            a1 = fmaf(da01.y * fmaf(static_cast<float>(qa1.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(qa1, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xa0, xa1), a1);
            a2 = fmaf(da23.x * fmaf(static_cast<float>(qa2.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(qa2, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xa0, xa1), a2);
            a3 = fmaf(da23.y * fmaf(static_cast<float>(qa3.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(qa3, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xa0, xa1), a3);

            const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 256u + x_off);
            const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 256u + x_off + 4u);
            const float2 db01 = __half22float2(*reinterpret_cast<const __half2*>(&db4.x));
            const float2 db23 = __half22float2(*reinterpret_cast<const __half2*>(&db4.y));
            b0 = fmaf(db01.x * fmaf(static_cast<float>(qb0.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(qb0, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xb0, xb1), b0);
            b1 = fmaf(db01.y * fmaf(static_cast<float>(qb1.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(qb1, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xb0, xb1), b1);
            b2 = fmaf(db23.x * fmaf(static_cast<float>(qb2.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(qb2, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xb0, xb1), b2);
            b3 = fmaf(db23.y * fmaf(static_cast<float>(qb3.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(qb3, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xb0, xb1), b3);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ1_S) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t q_off = s * 4u + w, x_off = lane * 8u, h_sh = 3u * w;
        const auto* ta_arr = reinterpret_cast<const Tile128IQ1S*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128IQ1S*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const auto& ta = ta_arr[kt];
            const auto& tb = tb_arr[kt];
            const uint32_t qa0 = ldg_cs_u8(ta.qs[lr + 0u] + q_off), qa1 = ldg_cs_u8(ta.qs[lr + 1u] + q_off);
            const uint32_t qa2 = ldg_cs_u8(ta.qs[lr + 2u] + q_off), qa3 = ldg_cs_u8(ta.qs[lr + 3u] + q_off);
            const uint32_t ha0 = ldg_cs_u16(&ta.qh[lr + 0u][s]), ha1 = ldg_cs_u16(&ta.qh[lr + 1u][s]);
            const uint32_t ha2 = ldg_cs_u16(&ta.qh[lr + 2u][s]), ha3 = ldg_cs_u16(&ta.qh[lr + 3u][s]);
            const uint2    da4 = ldg_cs_u64(ta.d + lr);
            const uint32_t qb0 = ldg_cs_u8(tb.qs[lr + 0u] + q_off), qb1 = ldg_cs_u8(tb.qs[lr + 1u] + q_off);
            const uint32_t qb2 = ldg_cs_u8(tb.qs[lr + 2u] + q_off), qb3 = ldg_cs_u8(tb.qs[lr + 3u] + q_off);
            const uint32_t hb0 = ldg_cs_u16(&tb.qh[lr + 0u][s]), hb1 = ldg_cs_u16(&tb.qh[lr + 1u][s]);
            const uint32_t hb2 = ldg_cs_u16(&tb.qh[lr + 2u][s]), hb3 = ldg_cs_u16(&tb.qh[lr + 3u][s]);
            const uint2    db4 = ldg_cs_u64(tb.d + lr);

            const float4 xa0 = ldg_nc_f4(x_a + kt * 256u + x_off), xa1 = ldg_nc_f4(x_a + kt * 256u + x_off + 4u);
            const float  sxa = f4_sum(xa0) + f4_sum(xa1);
            const float2 da01 = __half22float2(*reinterpret_cast<const __half2*>(&da4.x));
            const float2 da23 = __half22float2(*reinterpret_cast<const __half2*>(&da4.y));
            a0 = fmaf(0.5f * da01.x * static_cast<float>(2u * ((ha0 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[qa0 | (((ha0 >> h_sh) & 7u) << 8)], (ha0 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, xa0, xa1, sxa), a0);
            a1 = fmaf(0.5f * da01.y * static_cast<float>(2u * ((ha1 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[qa1 | (((ha1 >> h_sh) & 7u) << 8)], (ha1 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, xa0, xa1, sxa), a1);
            a2 = fmaf(0.5f * da23.x * static_cast<float>(2u * ((ha2 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[qa2 | (((ha2 >> h_sh) & 7u) << 8)], (ha2 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, xa0, xa1, sxa), a2);
            a3 = fmaf(0.5f * da23.y * static_cast<float>(2u * ((ha3 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[qa3 | (((ha3 >> h_sh) & 7u) << 8)], (ha3 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, xa0, xa1, sxa), a3);

            const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 256u + x_off);
            const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 256u + x_off + 4u);
            const float  sxb = SameX ? sxa : (f4_sum(xb0) + f4_sum(xb1));
            const float2 db01 = __half22float2(*reinterpret_cast<const __half2*>(&db4.x));
            const float2 db23 = __half22float2(*reinterpret_cast<const __half2*>(&db4.y));
            b0 = fmaf(0.5f * db01.x * static_cast<float>(2u * ((hb0 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[qb0 | (((hb0 >> h_sh) & 7u) << 8)], (hb0 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, xb0, xb1, sxb), b0);
            b1 = fmaf(0.5f * db01.y * static_cast<float>(2u * ((hb1 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[qb1 | (((hb1 >> h_sh) & 7u) << 8)], (hb1 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, xb0, xb1, sxb), b1);
            b2 = fmaf(0.5f * db23.x * static_cast<float>(2u * ((hb2 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[qb2 | (((hb2 >> h_sh) & 7u) << 8)], (hb2 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, xb0, xb1, sxb), b2);
            b3 = fmaf(0.5f * db23.y * static_cast<float>(2u * ((hb3 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[qb3 | (((hb3 >> h_sh) & 7u) << 8)], (hb3 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, xb0, xb1, sxb), b3);
        }
        return;
    }

    // OFLO_QUANT_IQ1_M
    {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t q_off = s * 4u + w, x_off = lane * 8u;
        const uint32_t h_sh = (w & 1u) ? 4u : 8u, h_dm = (w & 1u) ? 0x80u : 0x08u, h_off = 2u * s + (w >> 1);
        const auto* ta_arr = reinterpret_cast<const Tile128IQ1M*>(ptr_a) + static_cast<size_t>(tile_r) * k_tiles;
        const auto* tb_arr = reinterpret_cast<const Tile128IQ1M*>(ptr_b) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const auto& ta = ta_arr[kt];
            const auto& tb = tb_arr[kt];
            const uint32_t qa0 = ldg_cs_u8(ta.qs[lr + 0u] + q_off), qa1 = ldg_cs_u8(ta.qs[lr + 1u] + q_off);
            const uint32_t qa2 = ldg_cs_u8(ta.qs[lr + 2u] + q_off), qa3 = ldg_cs_u8(ta.qs[lr + 3u] + q_off);
            const uint32_t ha0 = ldg_cs_u8(&ta.qh[lr + 0u][h_off]), ha1 = ldg_cs_u8(&ta.qh[lr + 1u][h_off]);
            const uint32_t ha2 = ldg_cs_u8(&ta.qh[lr + 2u][h_off]), ha3 = ldg_cs_u8(&ta.qh[lr + 3u][h_off]);
            const uint2 sa0 = ldg_cs_u64(ta.scales[lr + 0u]), sa1 = ldg_cs_u64(ta.scales[lr + 1u]);
            const uint2 sa2 = ldg_cs_u64(ta.scales[lr + 2u]), sa3 = ldg_cs_u64(ta.scales[lr + 3u]);

            const uint32_t qb0 = ldg_cs_u8(tb.qs[lr + 0u] + q_off), qb1 = ldg_cs_u8(tb.qs[lr + 1u] + q_off);
            const uint32_t qb2 = ldg_cs_u8(tb.qs[lr + 2u] + q_off), qb3 = ldg_cs_u8(tb.qs[lr + 3u] + q_off);
            const uint32_t hb0 = ldg_cs_u8(&tb.qh[lr + 0u][h_off]), hb1 = ldg_cs_u8(&tb.qh[lr + 1u][h_off]);
            const uint32_t hb2 = ldg_cs_u8(&tb.qh[lr + 2u][h_off]), hb3 = ldg_cs_u8(&tb.qh[lr + 3u][h_off]);
            const uint2 sb0 = ldg_cs_u64(tb.scales[lr + 0u]), sb1 = ldg_cs_u64(tb.scales[lr + 1u]);
            const uint2 sb2 = ldg_cs_u64(tb.scales[lr + 2u]), sb3 = ldg_cs_u64(tb.scales[lr + 3u]);

            const float4 xa0 = ldg_nc_f4(x_a + kt * 256u + x_off), xa1 = ldg_nc_f4(x_a + kt * 256u + x_off + 4u);
            const float  sxa = f4_sum(xa0) + f4_sum(xa1);
            a0 = fmaf(0.5f * iq1m_row_scale_u2(sa0, s, w), eval_iq1_p16_8(s_lut.iq1_p16[qa0 | ((ha0 << h_sh) & 0x700u)], (ha0 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, xa0, xa1, sxa), a0);
            a1 = fmaf(0.5f * iq1m_row_scale_u2(sa1, s, w), eval_iq1_p16_8(s_lut.iq1_p16[qa1 | ((ha1 << h_sh) & 0x700u)], (ha1 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, xa0, xa1, sxa), a1);
            a2 = fmaf(0.5f * iq1m_row_scale_u2(sa2, s, w), eval_iq1_p16_8(s_lut.iq1_p16[qa2 | ((ha2 << h_sh) & 0x700u)], (ha2 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, xa0, xa1, sxa), a2);
            a3 = fmaf(0.5f * iq1m_row_scale_u2(sa3, s, w), eval_iq1_p16_8(s_lut.iq1_p16[qa3 | ((ha3 << h_sh) & 0x700u)], (ha3 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, xa0, xa1, sxa), a3);

            const float4 xb0 = SameX ? xa0 : ldg_nc_f4(x_b + kt * 256u + x_off);
            const float4 xb1 = SameX ? xa1 : ldg_nc_f4(x_b + kt * 256u + x_off + 4u);
            const float  sxb = SameX ? sxa : (f4_sum(xb0) + f4_sum(xb1));
            b0 = fmaf(0.5f * iq1m_row_scale_u2(sb0, s, w), eval_iq1_p16_8(s_lut.iq1_p16[qb0 | ((hb0 << h_sh) & 0x700u)], (hb0 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, xb0, xb1, sxb), b0);
            b1 = fmaf(0.5f * iq1m_row_scale_u2(sb1, s, w), eval_iq1_p16_8(s_lut.iq1_p16[qb1 | ((hb1 << h_sh) & 0x700u)], (hb1 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, xb0, xb1, sxb), b1);
            b2 = fmaf(0.5f * iq1m_row_scale_u2(sb2, s, w), eval_iq1_p16_8(s_lut.iq1_p16[qb2 | ((hb2 << h_sh) & 0x700u)], (hb2 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, xb0, xb1, sxb), b2);
            b3 = fmaf(0.5f * iq1m_row_scale_u2(sb3, s, w), eval_iq1_p16_8(s_lut.iq1_p16[qb3 | ((hb3 << h_sh) & 0x700u)], (hb3 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, xb0, xb1, sxb), b3);
        }
    }
}

// ---------------------------------------------------------------------------
// Single-Matrix 2x K-Unrolled Single-Token Tile128 Engine (`SharedX` safe!)
// Used for trailing odd active expert in `down_canonical` AND `LDS.128` SMEM-fused down!
// ---------------------------------------------------------------------------

template <bool SharedX>
__device__ __forceinline__ void eval_t128_mat_m1_u2(
    const void* __restrict__ w_ptr,
    const float* __restrict__ xf,
    const MoeSmemLut& s_lut,
    uint32_t tile_r, uint32_t lr, uint32_t cols, uint32_t lane, uint16_t qfmt,
    float& e0, float& e1, float& e2, float& e3) {

    const uint32_t s = lane >> 2;
    const uint32_t w = lane & 3u;

    if (qfmt == OFLO_QUANT_IQ4_XS) {
        const uint32_t k_tiles = cols >> 8;
        const auto* tiles = reinterpret_cast<const Tile128IQ4XS*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        const float lut_f32 = k_iq4nl_f32[lane & 15u];
        const uint32_t q_off = s * 16u + w * 4u, x_off = s * 32u + w * 4u;
        const uint32_t sl_sh = 4u * s, sh_sh = 2u * s;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const auto& t0 = tiles[kt]; const auto& t1 = tiles[kt + 1u];
            const uint32_t q00 = ldg_cs_u32(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u32(t0.qs[lr + 1u] + q_off);
            const uint32_t q02 = ldg_cs_u32(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u32(t0.qs[lr + 3u] + q_off);
            const uint2 d0 = ldg_cs_u64(t0.d + lr), sh0 = ldg_cs_u64(t0.scales_h + lr);
            const uint4 sl0 = ldg_cs_u128(t0.scales_l[lr]);
            const uint32_t q10 = ldg_cs_u32(t1.qs[lr + 0u] + q_off), q11 = ldg_cs_u32(t1.qs[lr + 1u] + q_off);
            const uint32_t q12 = ldg_cs_u32(t1.qs[lr + 2u] + q_off), q13 = ldg_cs_u32(t1.qs[lr + 3u] + q_off);
            const uint2 d1 = ldg_cs_u64(t1.d + lr), sh1 = ldg_cs_u64(t1.scales_h + lr);
            const uint4 sl1 = ldg_cs_u128(t1.scales_l[lr]);
            const float4 x0lo = load_x_f4<SharedX>(xf + kt * 256u + x_off), x0hi = load_x_f4<SharedX>(xf + kt * 256u + x_off + 16u);
            float f0, f1, f2, f3;
            decode_iq4xs_scales_4_loaded(d0, sh0, sl0, sl_sh, sh_sh, f0, f1, f2, f3);
            e0 = fmaf(f0, eval_iq4_u32_shfl(q00, lut_f32, x0lo, x0hi), e0);
            e1 = fmaf(f1, eval_iq4_u32_shfl(q01, lut_f32, x0lo, x0hi), e1);
            e2 = fmaf(f2, eval_iq4_u32_shfl(q02, lut_f32, x0lo, x0hi), e2);
            e3 = fmaf(f3, eval_iq4_u32_shfl(q03, lut_f32, x0lo, x0hi), e3);
            const float4 x1lo = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_off), x1hi = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_off + 16u);
            decode_iq4xs_scales_4_loaded(d1, sh1, sl1, sl_sh, sh_sh, f0, f1, f2, f3);
            e0 = fmaf(f0, eval_iq4_u32_shfl(q10, lut_f32, x1lo, x1hi), e0);
            e1 = fmaf(f1, eval_iq4_u32_shfl(q11, lut_f32, x1lo, x1hi), e1);
            e2 = fmaf(f2, eval_iq4_u32_shfl(q12, lut_f32, x1lo, x1hi), e2);
            e3 = fmaf(f3, eval_iq4_u32_shfl(q13, lut_f32, x1lo, x1hi), e3);
        }
        if (kt < k_tiles) {
            const auto& t0 = tiles[kt];
            const uint32_t q00 = ldg_cs_u32(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u32(t0.qs[lr + 1u] + q_off);
            const uint32_t q02 = ldg_cs_u32(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u32(t0.qs[lr + 3u] + q_off);
            const uint2 d0 = ldg_cs_u64(t0.d + lr), sh0 = ldg_cs_u64(t0.scales_h + lr);
            const uint4 sl0 = ldg_cs_u128(t0.scales_l[lr]);
            const float4 x0lo = load_x_f4<SharedX>(xf + kt * 256u + x_off), x0hi = load_x_f4<SharedX>(xf + kt * 256u + x_off + 16u);
            float f0, f1, f2, f3;
            decode_iq4xs_scales_4_loaded(d0, sh0, sl0, sl_sh, sh_sh, f0, f1, f2, f3);
            e0 = fmaf(f0, eval_iq4_u32_shfl(q00, lut_f32, x0lo, x0hi), e0);
            e1 = fmaf(f1, eval_iq4_u32_shfl(q01, lut_f32, x0lo, x0hi), e1);
            e2 = fmaf(f2, eval_iq4_u32_shfl(q02, lut_f32, x0lo, x0hi), e2);
            e3 = fmaf(f3, eval_iq4_u32_shfl(q03, lut_f32, x0lo, x0hi), e3);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ3_S) {
        const uint32_t k_tiles = cols >> 8;
        const auto* tiles = reinterpret_cast<const Tile128IQ3S*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        const uint32_t q_off = s * 8u + w * 2u, sg_off = s * 4u + w, x_off = lane * 8u;
        const uint32_t sh1 = 8u - 2u * w, sh2 = 7u - 2u * w, s_shift = 4u * s;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const auto& t0 = tiles[kt]; const auto& t1 = tiles[kt + 1u];
            const uint16_t q00 = ldg_cs_u16(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u16(t0.qs[lr + 1u] + q_off);
            const uint16_t q02 = ldg_cs_u16(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u16(t0.qs[lr + 3u] + q_off);
            const uint32_t s00 = ldg_cs_u8(t0.signs[lr + 0u] + sg_off), s01 = ldg_cs_u8(t0.signs[lr + 1u] + sg_off);
            const uint32_t s02 = ldg_cs_u8(t0.signs[lr + 2u] + sg_off), s03 = ldg_cs_u8(t0.signs[lr + 3u] + sg_off);
            const uint32_t h00 = ldg_cs_u8(&t0.qh[lr + 0u][s]), h01 = ldg_cs_u8(&t0.qh[lr + 1u][s]);
            const uint32_t h02 = ldg_cs_u8(&t0.qh[lr + 2u][s]), h03 = ldg_cs_u8(&t0.qh[lr + 3u][s]);
            const uint2 d0 = ldg_cs_u64(t0.d + lr); const uint4 sc0 = ldg_cs_u128(t0.scales[lr]);

            const uint16_t q10 = ldg_cs_u16(t1.qs[lr + 0u] + q_off), q11 = ldg_cs_u16(t1.qs[lr + 1u] + q_off);
            const uint16_t q12 = ldg_cs_u16(t1.qs[lr + 2u] + q_off), q13 = ldg_cs_u16(t1.qs[lr + 3u] + q_off);
            const uint32_t s10 = ldg_cs_u8(t1.signs[lr + 0u] + sg_off), s11 = ldg_cs_u8(t1.signs[lr + 1u] + sg_off);
            const uint32_t s12 = ldg_cs_u8(t1.signs[lr + 2u] + sg_off), s13 = ldg_cs_u8(t1.signs[lr + 3u] + sg_off);
            const uint32_t h10 = ldg_cs_u8(&t1.qh[lr + 0u][s]), h11 = ldg_cs_u8(&t1.qh[lr + 1u][s]);
            const uint32_t h12 = ldg_cs_u8(&t1.qh[lr + 2u][s]), h13 = ldg_cs_u8(&t1.qh[lr + 3u][s]);
            const uint2 d1 = ldg_cs_u64(t1.d + lr); const uint4 sc1 = ldg_cs_u128(t1.scales[lr]);

            const float4 x0a = load_x_f4<SharedX>(xf + kt * 256u + x_off), x0c = load_x_f4<SharedX>(xf + kt * 256u + x_off + 4u);
            float f0, f1, f2, f3;
            decode_iq3s_scales_4_loaded(d0, sc0, s_shift, f0, f1, f2, f3);
            e0 = fmaf(f0, dot_iq3s_h4_8_fast(q00, s00, h00, sh1, sh2, s_lut.iq3_h4, x0a, x0c), e0);
            e1 = fmaf(f1, dot_iq3s_h4_8_fast(q01, s01, h01, sh1, sh2, s_lut.iq3_h4, x0a, x0c), e1);
            e2 = fmaf(f2, dot_iq3s_h4_8_fast(q02, s02, h02, sh1, sh2, s_lut.iq3_h4, x0a, x0c), e2);
            e3 = fmaf(f3, dot_iq3s_h4_8_fast(q03, s03, h03, sh1, sh2, s_lut.iq3_h4, x0a, x0c), e3);

            const float4 x1a = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_off), x1c = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_off + 4u);
            decode_iq3s_scales_4_loaded(d1, sc1, s_shift, f0, f1, f2, f3);
            e0 = fmaf(f0, dot_iq3s_h4_8_fast(q10, s10, h10, sh1, sh2, s_lut.iq3_h4, x1a, x1c), e0);
            e1 = fmaf(f1, dot_iq3s_h4_8_fast(q11, s11, h11, sh1, sh2, s_lut.iq3_h4, x1a, x1c), e1);
            e2 = fmaf(f2, dot_iq3s_h4_8_fast(q12, s12, h12, sh1, sh2, s_lut.iq3_h4, x1a, x1c), e2);
            e3 = fmaf(f3, dot_iq3s_h4_8_fast(q13, s13, h13, sh1, sh2, s_lut.iq3_h4, x1a, x1c), e3);
        }
        if (kt < k_tiles) {
            const auto& t0 = tiles[kt];
            const uint16_t q00 = ldg_cs_u16(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u16(t0.qs[lr + 1u] + q_off);
            const uint16_t q02 = ldg_cs_u16(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u16(t0.qs[lr + 3u] + q_off);
            const uint32_t s00 = ldg_cs_u8(t0.signs[lr + 0u] + sg_off), s01 = ldg_cs_u8(t0.signs[lr + 1u] + sg_off);
            const uint32_t s02 = ldg_cs_u8(t0.signs[lr + 2u] + sg_off), s03 = ldg_cs_u8(t0.signs[lr + 3u] + sg_off);
            const uint32_t h00 = ldg_cs_u8(&t0.qh[lr + 0u][s]), h01 = ldg_cs_u8(&t0.qh[lr + 1u][s]);
            const uint32_t h02 = ldg_cs_u8(&t0.qh[lr + 2u][s]), h03 = ldg_cs_u8(&t0.qh[lr + 3u][s]);
            const uint2 d0 = ldg_cs_u64(t0.d + lr); const uint4 sc0 = ldg_cs_u128(t0.scales[lr]);
            const float4 x0a = load_x_f4<SharedX>(xf + kt * 256u + x_off), x0c = load_x_f4<SharedX>(xf + kt * 256u + x_off + 4u);
            float f0, f1, f2, f3;
            decode_iq3s_scales_4_loaded(d0, sc0, s_shift, f0, f1, f2, f3);
            e0 = fmaf(f0, dot_iq3s_h4_8_fast(q00, s00, h00, sh1, sh2, s_lut.iq3_h4, x0a, x0c), e0);
            e1 = fmaf(f1, dot_iq3s_h4_8_fast(q01, s01, h01, sh1, sh2, s_lut.iq3_h4, x0a, x0c), e1);
            e2 = fmaf(f2, dot_iq3s_h4_8_fast(q02, s02, h02, sh1, sh2, s_lut.iq3_h4, x0a, x0c), e2);
            e3 = fmaf(f3, dot_iq3s_h4_8_fast(q03, s03, h03, sh1, sh2, s_lut.iq3_h4, x0a, x0c), e3);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q4_K) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t g = lane >> 3, wk = lane & 7u;
        const uint32_t qs_off = lane * 4u, x_lo_o = g * 64u + wk * 4u, x_hi_o = x_lo_o + 32u;
        const auto* tiles = reinterpret_cast<const Tile128Q4K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        auto eval_t = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint16_t dm, uint32_t sc, const float* xb) {
            const float4 x0 = load_x_f4<SharedX>(xb + x_lo_o), x1 = load_x_f4<SharedX>(xb + x_hi_o);
            const float sx0 = f4_sum(x0), sx1 = f4_sum(x1);
            float dl0, dl1, ml0, ml1;
            extract_k4_hdr_row(dm, sc, 0u, g, dl0, dl1, ml0, ml1); e0 = __fadd_rn(e0, eval_q4k_word(a0, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dm, sc, 1u, g, dl0, dl1, ml0, ml1); e1 = __fadd_rn(e1, eval_q4k_word(a1, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dm, sc, 2u, g, dl0, dl1, ml0, ml1); e2 = __fadd_rn(e2, eval_q4k_word(a2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dm, sc, 3u, g, dl0, dl1, ml0, ml1); e3 = __fadd_rn(e3, eval_q4k_word(a3, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
        };
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const Tile128Q4K* t0 = tiles + kt; const Tile128Q4K* t1 = tiles + kt + 1u;
            const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
            const uint16_t dm0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t sc0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + ((lane < 12u) ? lane : 0u));
            const uint32_t b0 = ldg_cs_u32(t1->qs[lr + 0u] + qs_off), b1 = ldg_cs_u32(t1->qs[lr + 1u] + qs_off);
            const uint32_t b2 = ldg_cs_u32(t1->qs[lr + 2u] + qs_off), b3 = ldg_cs_u32(t1->qs[lr + 3u] + qs_off);
            const uint16_t dm1 = ldg_cs_u16((lane < 4u) ? &t1->d[lr + lane] : &t1->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t sc1 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t1->scales[lr]) + ((lane < 12u) ? lane : 0u));
            eval_t(a0, a1, a2, a3, dm0, sc0, xf + kt * 256u);
            eval_t(b0, b1, b2, b3, dm1, sc1, xf + (kt + 1u) * 256u);
        }
        if (kt < k_tiles) {
            const Tile128Q4K* t0 = tiles + kt;
            const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
            const uint16_t dm0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t sc0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + ((lane < 12u) ? lane : 0u));
            eval_t(a0, a1, a2, a3, dm0, sc0, xf + kt * 256u);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q5_K) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t g = lane >> 3, g2 = g * 2u, wk = lane & 7u;
        const uint32_t qs_off = lane * 4u, qh_off = wk * 4u, x_lo_o = g * 64u + wk * 4u, x_hi_o = x_lo_o + 32u;
        const auto* tiles = reinterpret_cast<const Tile128Q5K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        auto eval_t = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                          uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3,
                          uint16_t dm, uint32_t sc, const float* xb) {
            const float4 x0 = load_x_f4<SharedX>(xb + x_lo_o), x1 = load_x_f4<SharedX>(xb + x_hi_o);
            const float sx0 = f4_sum(x0), sx1 = f4_sum(x1);
            float dl0, dl1, ml0, ml1;
            extract_k4_hdr_row(dm, sc, 0u, g, dl0, dl1, ml0, ml1); e0 = __fadd_rn(e0, eval_q5k_word(a0, h0, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dm, sc, 1u, g, dl0, dl1, ml0, ml1); e1 = __fadd_rn(e1, eval_q5k_word(a1, h1, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dm, sc, 2u, g, dl0, dl1, ml0, ml1); e2 = __fadd_rn(e2, eval_q5k_word(a2, h2, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
            extract_k4_hdr_row(dm, sc, 3u, g, dl0, dl1, ml0, ml1); e3 = __fadd_rn(e3, eval_q5k_word(a3, h3, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1));
        };
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const Tile128Q5K* t0 = tiles + kt; const Tile128Q5K* t1 = tiles + kt + 1u;
            const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
            const uint32_t ha0 = ldg_cs_u32(t0->qh[lr + 0u] + qh_off), ha1 = ldg_cs_u32(t0->qh[lr + 1u] + qh_off);
            const uint32_t ha2 = ldg_cs_u32(t0->qh[lr + 2u] + qh_off), ha3 = ldg_cs_u32(t0->qh[lr + 3u] + qh_off);
            const uint16_t dm0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t sc0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + ((lane < 12u) ? lane : 0u));
            const uint32_t b0 = ldg_cs_u32(t1->qs[lr + 0u] + qs_off), b1 = ldg_cs_u32(t1->qs[lr + 1u] + qs_off);
            const uint32_t b2 = ldg_cs_u32(t1->qs[lr + 2u] + qs_off), b3 = ldg_cs_u32(t1->qs[lr + 3u] + qs_off);
            const uint32_t hb0 = ldg_cs_u32(t1->qh[lr + 0u] + qh_off), hb1 = ldg_cs_u32(t1->qh[lr + 1u] + qh_off);
            const uint32_t hb2 = ldg_cs_u32(t1->qh[lr + 2u] + qh_off), hb3 = ldg_cs_u32(t1->qh[lr + 3u] + qh_off);
            const uint16_t dm1 = ldg_cs_u16((lane < 4u) ? &t1->d[lr + lane] : &t1->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t sc1 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t1->scales[lr]) + ((lane < 12u) ? lane : 0u));
            eval_t(a0, a1, a2, a3, ha0, ha1, ha2, ha3, dm0, sc0, xf + kt * 256u);
            eval_t(b0, b1, b2, b3, hb0, hb1, hb2, hb3, dm1, sc1, xf + (kt + 1u) * 256u);
        }
        if (kt < k_tiles) {
            const Tile128Q5K* t0 = tiles + kt;
            const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
            const uint32_t ha0 = ldg_cs_u32(t0->qh[lr + 0u] + qh_off), ha1 = ldg_cs_u32(t0->qh[lr + 1u] + qh_off);
            const uint32_t ha2 = ldg_cs_u32(t0->qh[lr + 2u] + qh_off), ha3 = ldg_cs_u32(t0->qh[lr + 3u] + qh_off);
            const uint16_t dm0 = ldg_cs_u16((lane < 4u) ? &t0->d[lr + lane] : &t0->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t sc0 = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + ((lane < 12u) ? lane : 0u));
            eval_t(a0, a1, a2, a3, ha0, ha1, ha2, ha3, dm0, sc0, xf + kt * 256u);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q6_K) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t half_idx = lane >> 4, q_pair = (lane >> 3) & 1u, qp2 = q_pair * 2u, wk = lane & 7u;
        const uint32_t ql_off = lane * 4u, qh_off = half_idx * 32u + wk * 4u;
        const uint32_t sc_w_lo = half_idx * 2u, sc_b_sh = (qp2 + (wk >> 2)) * 8u;
        const uint32_t x_lo_o = half_idx * 128u + q_pair * 32u + wk * 4u, x_hi_o = x_lo_o + 64u;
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
            const Tile128Q6K* t0 = tiles + kt; const Tile128Q6K* t1 = tiles + kt + 1u;
            const uint32_t a0 = ldg_cs_u32(t0->ql[lr + 0u] + ql_off), a1 = ldg_cs_u32(t0->ql[lr + 1u] + ql_off);
            const uint32_t a2 = ldg_cs_u32(t0->ql[lr + 2u] + ql_off), a3 = ldg_cs_u32(t0->ql[lr + 3u] + ql_off);
            const uint32_t ha0 = ldg_cs_u32(t0->qh[lr + 0u] + qh_off), ha1 = ldg_cs_u32(t0->qh[lr + 1u] + qh_off);
            const uint32_t ha2 = ldg_cs_u32(t0->qh[lr + 2u] + qh_off), ha3 = ldg_cs_u32(t0->qh[lr + 3u] + qh_off);
            const uint16_t d0_s = ldg_cs_u16(&t0->d[lr + (lane & 3u)]);
            const uint32_t sc0_s = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + (lane & 15u));
            const uint32_t b0 = ldg_cs_u32(t1->ql[lr + 0u] + ql_off), b1 = ldg_cs_u32(t1->ql[lr + 1u] + ql_off);
            const uint32_t b2 = ldg_cs_u32(t1->ql[lr + 2u] + ql_off), b3 = ldg_cs_u32(t1->ql[lr + 3u] + ql_off);
            const uint32_t hb0 = ldg_cs_u32(t1->qh[lr + 0u] + qh_off), hb1 = ldg_cs_u32(t1->qh[lr + 1u] + qh_off);
            const uint32_t hb2 = ldg_cs_u32(t1->qh[lr + 2u] + qh_off), hb3 = ldg_cs_u32(t1->qh[lr + 3u] + qh_off);
            const uint16_t d1_s = ldg_cs_u16(&t1->d[lr + (lane & 3u)]);
            const uint32_t sc1_s = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t1->scales[lr]) + (lane & 15u));
            const float4 x0_lo = load_x_f4<SharedX>(xf + kt * 256u + x_lo_o), x0_hi = load_x_f4<SharedX>(xf + kt * 256u + x_hi_o);
            eval_row(e0, a0, ha0, d0_s, sc0_s, 0u, x0_lo, x0_hi); eval_row(e1, a1, ha1, d0_s, sc0_s, 1u, x0_lo, x0_hi);
            eval_row(e2, a2, ha2, d0_s, sc0_s, 2u, x0_lo, x0_hi); eval_row(e3, a3, ha3, d0_s, sc0_s, 3u, x0_lo, x0_hi);
            const float4 x1_lo = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_lo_o), x1_hi = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_hi_o);
            eval_row(e0, b0, hb0, d1_s, sc1_s, 0u, x1_lo, x1_hi); eval_row(e1, b1, hb1, d1_s, sc1_s, 1u, x1_lo, x1_hi);
            eval_row(e2, b2, hb2, d1_s, sc1_s, 2u, x1_lo, x1_hi); eval_row(e3, b3, hb3, d1_s, sc1_s, 3u, x1_lo, x1_hi);
        }
        if (kt < k_tiles) {
            const Tile128Q6K* t0 = tiles + kt;
            const uint32_t a0 = ldg_cs_u32(t0->ql[lr + 0u] + ql_off), a1 = ldg_cs_u32(t0->ql[lr + 1u] + ql_off);
            const uint32_t a2 = ldg_cs_u32(t0->ql[lr + 2u] + ql_off), a3 = ldg_cs_u32(t0->ql[lr + 3u] + ql_off);
            const uint32_t ha0 = ldg_cs_u32(t0->qh[lr + 0u] + qh_off), ha1 = ldg_cs_u32(t0->qh[lr + 1u] + qh_off);
            const uint32_t ha2 = ldg_cs_u32(t0->qh[lr + 2u] + qh_off), ha3 = ldg_cs_u32(t0->qh[lr + 3u] + qh_off);
            const uint16_t d0_s = ldg_cs_u16(&t0->d[lr + (lane & 3u)]);
            const uint32_t sc0_s = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t0->scales[lr]) + (lane & 15u));
            const float4 x0_lo = load_x_f4<SharedX>(xf + kt * 256u + x_lo_o), x0_hi = load_x_f4<SharedX>(xf + kt * 256u + x_hi_o);
            eval_row(e0, a0, ha0, d0_s, sc0_s, 0u, x0_lo, x0_hi); eval_row(e1, a1, ha1, d0_s, sc0_s, 1u, x0_lo, x0_hi);
            eval_row(e2, a2, ha2, d0_s, sc0_s, 2u, x0_lo, x0_hi); eval_row(e3, a3, ha3, d0_s, sc0_s, 3u, x0_lo, x0_hi);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q8_0) {
        const uint32_t k_tiles = cols >> 7;
        const uint32_t t_off = lane >> 4, sub = s & 3u;
        const uint32_t qs_off = sub * 32u + w * 8u, x_off = t_off * 128u + qs_off;
        const uint32_t d_src0 = (t_off << 4) | sub, lr_d = lr + sub, s_d = w;
        const auto* tiles = reinterpret_cast<const Tile128Q8_0*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 3u < k_tiles; kt += 4u) {
            const Tile128Q8_0* t0 = tiles + kt + t_off; const Tile128Q8_0* t1 = tiles + kt + 2u + t_off;
            const uint2 a0 = ldg_cs_u64(t0->qs[lr + 0u] + qs_off), a1 = ldg_cs_u64(t0->qs[lr + 1u] + qs_off);
            const uint2 a2 = ldg_cs_u64(t0->qs[lr + 2u] + qs_off), a3 = ldg_cs_u64(t0->qs[lr + 3u] + qs_off);
            const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
            const uint2 b0 = ldg_cs_u64(t1->qs[lr + 0u] + qs_off), b1 = ldg_cs_u64(t1->qs[lr + 1u] + qs_off);
            const uint2 b2 = ldg_cs_u64(t1->qs[lr + 2u] + qs_off), b3 = ldg_cs_u64(t1->qs[lr + 3u] + qs_off);
            const uint16_t d1_s = ldg_cs_u16(&t1->d[lr_d][s_d]);
            const float4 x0a = load_x_f4<SharedX>(xf + kt * 128u + x_off), x0b = load_x_f4<SharedX>(xf + kt * 128u + x_off + 4u);
            e0 = __fadd_rn(e0, eval_q8_0_u2(a0, x0a, x0b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 0u)))));
            e1 = __fadd_rn(e1, eval_q8_0_u2(a1, x0a, x0b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 4u)))));
            e2 = __fadd_rn(e2, eval_q8_0_u2(a2, x0a, x0b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 8u)))));
            e3 = __fadd_rn(e3, eval_q8_0_u2(a3, x0a, x0b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 12u)))));
            const float4 x1a = load_x_f4<SharedX>(xf + (kt + 2u) * 128u + x_off), x1b = load_x_f4<SharedX>(xf + (kt + 2u) * 128u + x_off + 4u);
            e0 = __fadd_rn(e0, eval_q8_0_u2(b0, x1a, x1b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d1_s, static_cast<int>(d_src0 + 0u)))));
            e1 = __fadd_rn(e1, eval_q8_0_u2(b1, x1a, x1b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d1_s, static_cast<int>(d_src0 + 4u)))));
            e2 = __fadd_rn(e2, eval_q8_0_u2(b2, x1a, x1b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d1_s, static_cast<int>(d_src0 + 8u)))));
            e3 = __fadd_rn(e3, eval_q8_0_u2(b3, x1a, x1b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d1_s, static_cast<int>(d_src0 + 12u)))));
        }
        for (; kt + 1u < k_tiles; kt += 2u) {
            const Tile128Q8_0* t0 = tiles + kt + t_off;
            const uint2 a0 = ldg_cs_u64(t0->qs[lr + 0u] + qs_off), a1 = ldg_cs_u64(t0->qs[lr + 1u] + qs_off);
            const uint2 a2 = ldg_cs_u64(t0->qs[lr + 2u] + qs_off), a3 = ldg_cs_u64(t0->qs[lr + 3u] + qs_off);
            const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
            const float4 x0a = load_x_f4<SharedX>(xf + kt * 128u + x_off), x0b = load_x_f4<SharedX>(xf + kt * 128u + x_off + 4u);
            e0 = __fadd_rn(e0, eval_q8_0_u2(a0, x0a, x0b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 0u)))));
            e1 = __fadd_rn(e1, eval_q8_0_u2(a1, x0a, x0b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 4u)))));
            e2 = __fadd_rn(e2, eval_q8_0_u2(a2, x0a, x0b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 8u)))));
            e3 = __fadd_rn(e3, eval_q8_0_u2(a3, x0a, x0b, fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(d_src0 + 12u)))));
        }
        if (kt < k_tiles) {
            const Tile128Q8_0* t0 = tiles + kt;
            const uint2 a0 = ldg_cs_u64(t0->qs[lr + 0u] + qs_off), a1 = ldg_cs_u64(t0->qs[lr + 1u] + qs_off);
            const uint2 a2 = ldg_cs_u64(t0->qs[lr + 2u] + qs_off), a3 = ldg_cs_u64(t0->qs[lr + 3u] + qs_off);
            const uint16_t d0_s = ldg_cs_u16(&t0->d[lr_d][s_d]);
            const float d0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 0u)));
            const float d1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 4u)));
            const float d2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 8u)));
            const float d3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d0_s, static_cast<int>(sub + 12u)));
            if (t_off == 0u) {
                const float4 x0a = load_x_f4<SharedX>(xf + kt * 128u + qs_off), x0b = load_x_f4<SharedX>(xf + kt * 128u + qs_off + 4u);
                e0 = __fadd_rn(e0, eval_q8_0_u2(a0, x0a, x0b, d0)); e1 = __fadd_rn(e1, eval_q8_0_u2(a1, x0a, x0b, d1));
                e2 = __fadd_rn(e2, eval_q8_0_u2(a2, x0a, x0b, d2)); e3 = __fadd_rn(e3, eval_q8_0_u2(a3, x0a, x0b, d3));
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_MXFP4) {
        const uint32_t k_tiles = cols >> 7;
        const uint32_t t_off = lane >> 4, sub = s & 3u;
        const uint32_t qs_off = sub * 16u + w * 4u, x_lo_o = s * 32u + w * 4u, x_hi_o = x_lo_o + 16u;
        const uint32_t e_src0 = (t_off << 4) | sub, lr_e = lr + sub, s_e = w;
        const auto* tiles = reinterpret_cast<const Tile128Mxfp4*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 3u < k_tiles; kt += 4u) {
            const Tile128Mxfp4* t0 = tiles + kt + t_off; const Tile128Mxfp4* t1 = tiles + kt + 2u + t_off;
            const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
            const uint8_t  e0_s = ldg_cs_u8(&t0->e[lr_e][s_e]);
            const uint32_t b0 = ldg_cs_u32(t1->qs[lr + 0u] + qs_off), b1 = ldg_cs_u32(t1->qs[lr + 1u] + qs_off);
            const uint32_t b2 = ldg_cs_u32(t1->qs[lr + 2u] + qs_off), b3 = ldg_cs_u32(t1->qs[lr + 3u] + qs_off);
            const uint8_t  e1_s = ldg_cs_u8(&t1->e[lr_e][s_e]);
            const float4 x0a = load_x_f4<SharedX>(xf + kt * 128u + x_lo_o), x0b = load_x_f4<SharedX>(xf + kt * 128u + x_hi_o);
            e0 = __fadd_rn(e0, eval_mxfp4_word(a0, x0a, x0b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 0u)))));
            e1 = __fadd_rn(e1, eval_mxfp4_word(a1, x0a, x0b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 4u)))));
            e2 = __fadd_rn(e2, eval_mxfp4_word(a2, x0a, x0b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 8u)))));
            e3 = __fadd_rn(e3, eval_mxfp4_word(a3, x0a, x0b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 12u)))));
            const float4 x1a = load_x_f4<SharedX>(xf + (kt + 2u) * 128u + x_lo_o), x1b = load_x_f4<SharedX>(xf + (kt + 2u) * 128u + x_hi_o);
            e0 = __fadd_rn(e0, eval_mxfp4_word(b0, x1a, x1b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e1_s, static_cast<int>(e_src0 + 0u)))));
            e1 = __fadd_rn(e1, eval_mxfp4_word(b1, x1a, x1b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e1_s, static_cast<int>(e_src0 + 4u)))));
            e2 = __fadd_rn(e2, eval_mxfp4_word(b2, x1a, x1b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e1_s, static_cast<int>(e_src0 + 8u)))));
            e3 = __fadd_rn(e3, eval_mxfp4_word(b3, x1a, x1b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e1_s, static_cast<int>(e_src0 + 12u)))));
        }
        for (; kt + 1u < k_tiles; kt += 2u) {
            const Tile128Mxfp4* t0 = tiles + kt + t_off;
            const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
            const uint8_t  e0_s = ldg_cs_u8(&t0->e[lr_e][s_e]);
            const float4 x0a = load_x_f4<SharedX>(xf + kt * 128u + x_lo_o), x0b = load_x_f4<SharedX>(xf + kt * 128u + x_hi_o);
            e0 = __fadd_rn(e0, eval_mxfp4_word(a0, x0a, x0b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 0u)))));
            e1 = __fadd_rn(e1, eval_mxfp4_word(a1, x0a, x0b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 4u)))));
            e2 = __fadd_rn(e2, eval_mxfp4_word(a2, x0a, x0b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 8u)))));
            e3 = __fadd_rn(e3, eval_mxfp4_word(a3, x0a, x0b, mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(e_src0 + 12u)))));
        }
        if (kt < k_tiles) {
            const Tile128Mxfp4* t0 = tiles + kt;
            const uint32_t a0 = ldg_cs_u32(t0->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t0->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t0->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t0->qs[lr + 3u] + qs_off);
            const uint8_t  e0_s = ldg_cs_u8(&t0->e[lr_e][s_e]);
            const float d0 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 0u)));
            const float d1 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 4u)));
            const float d2 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 8u)));
            const float d3 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e0_s, static_cast<int>(sub + 12u)));
            if (t_off == 0u) {
                const float4 x0a = load_x_f4<SharedX>(xf + kt * 128u + sub * 32u + w * 4u);
                const float4 x0b = load_x_f4<SharedX>(xf + kt * 128u + sub * 32u + w * 4u + 16u);
                e0 = __fadd_rn(e0, eval_mxfp4_word(a0, x0a, x0b, d0)); e1 = __fadd_rn(e1, eval_mxfp4_word(a1, x0a, x0b, d1));
                e2 = __fadd_rn(e2, eval_mxfp4_word(a2, x0a, x0b, d2)); e3 = __fadd_rn(e3, eval_mxfp4_word(a3, x0a, x0b, d3));
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ4_NL) {
        const uint32_t k_tiles = cols >> 7;
        const uint32_t t_off = lane >> 4, sub = s & 3u;
        const uint32_t q_off = sub * 16u + w * 4u, x_off = s * 32u + w * 4u;
        const float lut_f32 = k_iq4nl_f32[lane & 15u];
        const auto* tiles = reinterpret_cast<const Tile128IQ4NL*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 3u < k_tiles; kt += 4u) {
            const auto& t0 = tiles[kt + t_off]; const auto& t1 = tiles[kt + 2u + t_off];
            const uint32_t q00 = ldg_cs_u32(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u32(t0.qs[lr + 1u] + q_off);
            const uint32_t q02 = ldg_cs_u32(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u32(t0.qs[lr + 3u] + q_off);
            const float d00 = fp16_bits_to_f32(__ldg(&t0.d[lr + 0u][sub])), d01 = fp16_bits_to_f32(__ldg(&t0.d[lr + 1u][sub]));
            const float d02 = fp16_bits_to_f32(__ldg(&t0.d[lr + 2u][sub])), d03 = fp16_bits_to_f32(__ldg(&t0.d[lr + 3u][sub]));
            const uint32_t q10 = ldg_cs_u32(t1.qs[lr + 0u] + q_off), q11 = ldg_cs_u32(t1.qs[lr + 1u] + q_off);
            const uint32_t q12 = ldg_cs_u32(t1.qs[lr + 2u] + q_off), q13 = ldg_cs_u32(t1.qs[lr + 3u] + q_off);
            const float d10 = fp16_bits_to_f32(__ldg(&t1.d[lr + 0u][sub])), d11 = fp16_bits_to_f32(__ldg(&t1.d[lr + 1u][sub]));
            const float d12 = fp16_bits_to_f32(__ldg(&t1.d[lr + 2u][sub])), d13 = fp16_bits_to_f32(__ldg(&t1.d[lr + 3u][sub]));
            const float4 x0lo = load_x_f4<SharedX>(xf + kt * 128u + x_off), x0hi = load_x_f4<SharedX>(xf + kt * 128u + x_off + 16u);
            e0 = fmaf(d00, eval_iq4_u32_shfl(q00, lut_f32, x0lo, x0hi), e0);
            e1 = fmaf(d01, eval_iq4_u32_shfl(q01, lut_f32, x0lo, x0hi), e1);
            e2 = fmaf(d02, eval_iq4_u32_shfl(q02, lut_f32, x0lo, x0hi), e2);
            e3 = fmaf(d03, eval_iq4_u32_shfl(q03, lut_f32, x0lo, x0hi), e3);
            const float4 x1lo = load_x_f4<SharedX>(xf + (kt + 2u) * 128u + x_off), x1hi = load_x_f4<SharedX>(xf + (kt + 2u) * 128u + x_off + 16u);
            e0 = fmaf(d10, eval_iq4_u32_shfl(q10, lut_f32, x1lo, x1hi), e0);
            e1 = fmaf(d11, eval_iq4_u32_shfl(q11, lut_f32, x1lo, x1hi), e1);
            e2 = fmaf(d12, eval_iq4_u32_shfl(q12, lut_f32, x1lo, x1hi), e2);
            e3 = fmaf(d13, eval_iq4_u32_shfl(q13, lut_f32, x1lo, x1hi), e3);
        }
        for (; kt + 1u < k_tiles; kt += 2u) {
            const auto& t0 = tiles[kt + t_off];
            const uint32_t q00 = ldg_cs_u32(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u32(t0.qs[lr + 1u] + q_off);
            const uint32_t q02 = ldg_cs_u32(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u32(t0.qs[lr + 3u] + q_off);
            const float d00 = fp16_bits_to_f32(__ldg(&t0.d[lr + 0u][sub])), d01 = fp16_bits_to_f32(__ldg(&t0.d[lr + 1u][sub]));
            const float d02 = fp16_bits_to_f32(__ldg(&t0.d[lr + 2u][sub])), d03 = fp16_bits_to_f32(__ldg(&t0.d[lr + 3u][sub]));
            const float4 x0lo = load_x_f4<SharedX>(xf + kt * 128u + x_off), x0hi = load_x_f4<SharedX>(xf + kt * 128u + x_off + 16u);
            e0 = fmaf(d00, eval_iq4_u32_shfl(q00, lut_f32, x0lo, x0hi), e0);
            e1 = fmaf(d01, eval_iq4_u32_shfl(q01, lut_f32, x0lo, x0hi), e1);
            e2 = fmaf(d02, eval_iq4_u32_shfl(q02, lut_f32, x0lo, x0hi), e2);
            e3 = fmaf(d03, eval_iq4_u32_shfl(q03, lut_f32, x0lo, x0hi), e3);
        }
        if (kt < k_tiles) {
            const bool active = (t_off == 0u);
            const auto& t0 = tiles[kt];
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            uint32_t q00 = 0u, q01 = 0u, q02 = 0u, q03 = 0u;
            float4 x0lo = make_float4(0.f, 0.f, 0.f, 0.f), x0hi = make_float4(0.f, 0.f, 0.f, 0.f);
            if (active) {
                d0 = fp16_bits_to_f32(__ldg(&t0.d[lr + 0u][sub])); d1 = fp16_bits_to_f32(__ldg(&t0.d[lr + 1u][sub]));
                d2 = fp16_bits_to_f32(__ldg(&t0.d[lr + 2u][sub])); d3 = fp16_bits_to_f32(__ldg(&t0.d[lr + 3u][sub]));
                q00 = ldg_cs_u32(t0.qs[lr + 0u] + q_off); q01 = ldg_cs_u32(t0.qs[lr + 1u] + q_off);
                q02 = ldg_cs_u32(t0.qs[lr + 2u] + q_off); q03 = ldg_cs_u32(t0.qs[lr + 3u] + q_off);
                x0lo = load_x_f4<SharedX>(xf + kt * 128u + x_off); x0hi = load_x_f4<SharedX>(xf + kt * 128u + x_off + 16u);
            }
            e0 = fmaf(d0, eval_iq4_u32_shfl(q00, lut_f32, x0lo, x0hi), e0); e1 = fmaf(d1, eval_iq4_u32_shfl(q01, lut_f32, x0lo, x0hi), e1);
            e2 = fmaf(d2, eval_iq4_u32_shfl(q02, lut_f32, x0lo, x0hi), e2); e3 = fmaf(d3, eval_iq4_u32_shfl(q03, lut_f32, x0lo, x0hi), e3);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ2_XXS) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t x_off = lane * 8u, l8 = 8u * w, l7 = 7u * w;
        const auto* tiles = reinterpret_cast<const Tile128IQ2XXS*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const auto& t0 = tiles[kt]; const auto& t1 = tiles[kt + 1u];
            const uint2 q00 = ldg_cs_u64(t0.qs[lr + 0u] + 4u * s), q01 = ldg_cs_u64(t0.qs[lr + 1u] + 4u * s);
            const uint2 q02 = ldg_cs_u64(t0.qs[lr + 2u] + 4u * s), q03 = ldg_cs_u64(t0.qs[lr + 3u] + 4u * s);
            const uint2 d0 = ldg_cs_u64(t0.d + lr);
            const uint2 q10 = ldg_cs_u64(t1.qs[lr + 0u] + 4u * s), q11 = ldg_cs_u64(t1.qs[lr + 1u] + 4u * s);
            const uint2 q12 = ldg_cs_u64(t1.qs[lr + 2u] + 4u * s), q13 = ldg_cs_u64(t1.qs[lr + 3u] + 4u * s);
            const uint2 d1 = ldg_cs_u64(t1.d + lr);
            const float4 x0a = load_x_f4<SharedX>(xf + kt * 256u + x_off), x0c = load_x_f4<SharedX>(xf + kt * 256u + x_off + 4u);
            const float2 d0_01 = __half22float2(*reinterpret_cast<const __half2*>(&d0.x));
            const float2 d0_23 = __half22float2(*reinterpret_cast<const __half2*>(&d0.y));
            e0 = fmaf(d0_01.x * fmaf(static_cast<float>(q00.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q00, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), e0);
            e1 = fmaf(d0_01.y * fmaf(static_cast<float>(q01.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q01, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), e1);
            e2 = fmaf(d0_23.x * fmaf(static_cast<float>(q02.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q02, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), e2);
            e3 = fmaf(d0_23.y * fmaf(static_cast<float>(q03.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q03, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), e3);
            const float4 x1a = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_off), x1c = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_off + 4u);
            const float2 d1_01 = __half22float2(*reinterpret_cast<const __half2*>(&d1.x));
            const float2 d1_23 = __half22float2(*reinterpret_cast<const __half2*>(&d1.y));
            e0 = fmaf(d1_01.x * fmaf(static_cast<float>(q10.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q10, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x1a, x1c), e0);
            e1 = fmaf(d1_01.y * fmaf(static_cast<float>(q11.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q11, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x1a, x1c), e1);
            e2 = fmaf(d1_23.x * fmaf(static_cast<float>(q12.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q12, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x1a, x1c), e2);
            e3 = fmaf(d1_23.y * fmaf(static_cast<float>(q13.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q13, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x1a, x1c), e3);
        }
        if (kt < k_tiles) {
            const auto& t0 = tiles[kt];
            const uint2 q00 = ldg_cs_u64(t0.qs[lr + 0u] + 4u * s), q01 = ldg_cs_u64(t0.qs[lr + 1u] + 4u * s);
            const uint2 q02 = ldg_cs_u64(t0.qs[lr + 2u] + 4u * s), q03 = ldg_cs_u64(t0.qs[lr + 3u] + 4u * s);
            const uint2 d0 = ldg_cs_u64(t0.d + lr);
            const float4 x0a = load_x_f4<SharedX>(xf + kt * 256u + x_off), x0c = load_x_f4<SharedX>(xf + kt * 256u + x_off + 4u);
            const float2 d0_01 = __half22float2(*reinterpret_cast<const __half2*>(&d0.x));
            const float2 d0_23 = __half22float2(*reinterpret_cast<const __half2*>(&d0.y));
            e0 = fmaf(d0_01.x * fmaf(static_cast<float>(q00.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q00, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), e0);
            e1 = fmaf(d0_01.y * fmaf(static_cast<float>(q01.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q01, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), e1);
            e2 = fmaf(d0_23.x * fmaf(static_cast<float>(q02.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q02, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), e2);
            e3 = fmaf(d0_23.y * fmaf(static_cast<float>(q03.y >> 28), 0.25f, 0.125f), dot_iq2xxs_h8_8_fast(q03, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, x0a, x0c), e3);
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ1_S) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t q_off = s * 4u + w, x_off = lane * 8u, h_sh = 3u * w;
        const auto* tiles = reinterpret_cast<const Tile128IQ1S*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const auto& t0 = tiles[kt]; const auto& t1 = tiles[kt + 1u];
            const uint32_t q00 = ldg_cs_u8(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u8(t0.qs[lr + 1u] + q_off);
            const uint32_t q02 = ldg_cs_u8(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u8(t0.qs[lr + 3u] + q_off);
            const uint32_t h00 = ldg_cs_u16(&t0.qh[lr + 0u][s]), h01 = ldg_cs_u16(&t0.qh[lr + 1u][s]);
            const uint32_t h02 = ldg_cs_u16(&t0.qh[lr + 2u][s]), h03 = ldg_cs_u16(&t0.qh[lr + 3u][s]);
            const uint2 d0 = ldg_cs_u64(t0.d + lr);
            const uint32_t q10 = ldg_cs_u8(t1.qs[lr + 0u] + q_off), q11 = ldg_cs_u8(t1.qs[lr + 1u] + q_off);
            const uint32_t q12 = ldg_cs_u8(t1.qs[lr + 2u] + q_off), q13 = ldg_cs_u8(t1.qs[lr + 3u] + q_off);
            const uint32_t h10 = ldg_cs_u16(&t1.qh[lr + 0u][s]), h11 = ldg_cs_u16(&t1.qh[lr + 1u][s]);
            const uint32_t h12 = ldg_cs_u16(&t1.qh[lr + 2u][s]), h13 = ldg_cs_u16(&t1.qh[lr + 3u][s]);
            const uint2 d1 = ldg_cs_u64(t1.d + lr);

            const float4 x0a = load_x_f4<SharedX>(xf + kt * 256u + x_off), x0c = load_x_f4<SharedX>(xf + kt * 256u + x_off + 4u);
            const float sx0 = f4_sum(x0a) + f4_sum(x0c);
            const float2 d0_01 = __half22float2(*reinterpret_cast<const __half2*>(&d0.x));
            const float2 d0_23 = __half22float2(*reinterpret_cast<const __half2*>(&d0.y));
            e0 = fmaf(0.5f * d0_01.x * static_cast<float>(2u * ((h00 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q00 | (((h00 >> h_sh) & 7u) << 8)], (h00 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e0);
            e1 = fmaf(0.5f * d0_01.y * static_cast<float>(2u * ((h01 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q01 | (((h01 >> h_sh) & 7u) << 8)], (h01 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e1);
            e2 = fmaf(0.5f * d0_23.x * static_cast<float>(2u * ((h02 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q02 | (((h02 >> h_sh) & 7u) << 8)], (h02 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e2);
            e3 = fmaf(0.5f * d0_23.y * static_cast<float>(2u * ((h03 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q03 | (((h03 >> h_sh) & 7u) << 8)], (h03 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e3);

            const float4 x1a = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_off), x1c = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_off + 4u);
            const float sx1 = f4_sum(x1a) + f4_sum(x1c);
            const float2 d1_01 = __half22float2(*reinterpret_cast<const __half2*>(&d1.x));
            const float2 d1_23 = __half22float2(*reinterpret_cast<const __half2*>(&d1.y));
            e0 = fmaf(0.5f * d1_01.x * static_cast<float>(2u * ((h10 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q10 | (((h10 >> h_sh) & 7u) << 8)], (h10 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), e0);
            e1 = fmaf(0.5f * d1_01.y * static_cast<float>(2u * ((h11 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q11 | (((h11 >> h_sh) & 7u) << 8)], (h11 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), e1);
            e2 = fmaf(0.5f * d1_23.x * static_cast<float>(2u * ((h12 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q12 | (((h12 >> h_sh) & 7u) << 8)], (h12 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), e2);
            e3 = fmaf(0.5f * d1_23.y * static_cast<float>(2u * ((h13 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q13 | (((h13 >> h_sh) & 7u) << 8)], (h13 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), e3);
        }
        if (kt < k_tiles) {
            const auto& t0 = tiles[kt];
            const uint32_t q00 = ldg_cs_u8(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u8(t0.qs[lr + 1u] + q_off);
            const uint32_t q02 = ldg_cs_u8(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u8(t0.qs[lr + 3u] + q_off);
            const uint32_t h00 = ldg_cs_u16(&t0.qh[lr + 0u][s]), h01 = ldg_cs_u16(&t0.qh[lr + 1u][s]);
            const uint32_t h02 = ldg_cs_u16(&t0.qh[lr + 2u][s]), h03 = ldg_cs_u16(&t0.qh[lr + 3u][s]);
            const uint2 d0 = ldg_cs_u64(t0.d + lr);
            const float4 x0a = load_x_f4<SharedX>(xf + kt * 256u + x_off), x0c = load_x_f4<SharedX>(xf + kt * 256u + x_off + 4u);
            const float sx0 = f4_sum(x0a) + f4_sum(x0c);
            const float2 d0_01 = __half22float2(*reinterpret_cast<const __half2*>(&d0.x));
            const float2 d0_23 = __half22float2(*reinterpret_cast<const __half2*>(&d0.y));
            e0 = fmaf(0.5f * d0_01.x * static_cast<float>(2u * ((h00 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q00 | (((h00 >> h_sh) & 7u) << 8)], (h00 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e0);
            e1 = fmaf(0.5f * d0_01.y * static_cast<float>(2u * ((h01 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q01 | (((h01 >> h_sh) & 7u) << 8)], (h01 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e1);
            e2 = fmaf(0.5f * d0_23.x * static_cast<float>(2u * ((h02 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q02 | (((h02 >> h_sh) & 7u) << 8)], (h02 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e2);
            e3 = fmaf(0.5f * d0_23.y * static_cast<float>(2u * ((h03 >> 12) & 7u) + 1u), eval_iq1_p16_8(s_lut.iq1_p16[q03 | (((h03 >> h_sh) & 7u) << 8)], (h03 & 0x8000u) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e3);
        }
        return;
    }

    // OFLO_QUANT_IQ1_M
    {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t q_off = s * 4u + w, x_off = lane * 8u;
        const uint32_t h_sh = (w & 1u) ? 4u : 8u, h_dm = (w & 1u) ? 0x80u : 0x08u, h_off = 2u * s + (w >> 1);
        const auto* tiles = reinterpret_cast<const Tile128IQ1M*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const auto& t0 = tiles[kt]; const auto& t1 = tiles[kt + 1u];
            const uint32_t q00 = ldg_cs_u8(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u8(t0.qs[lr + 1u] + q_off);
            const uint32_t q02 = ldg_cs_u8(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u8(t0.qs[lr + 3u] + q_off);
            const uint32_t h00 = ldg_cs_u8(&t0.qh[lr + 0u][h_off]), h01 = ldg_cs_u8(&t0.qh[lr + 1u][h_off]);
            const uint32_t h02 = ldg_cs_u8(&t0.qh[lr + 2u][h_off]), h03 = ldg_cs_u8(&t0.qh[lr + 3u][h_off]);
            const uint2 s00 = ldg_cs_u64(t0.scales[lr + 0u]), s01 = ldg_cs_u64(t0.scales[lr + 1u]);
            const uint2 s02 = ldg_cs_u64(t0.scales[lr + 2u]), s03 = ldg_cs_u64(t0.scales[lr + 3u]);

            const uint32_t q10 = ldg_cs_u8(t1.qs[lr + 0u] + q_off), q11 = ldg_cs_u8(t1.qs[lr + 1u] + q_off);
            const uint32_t q12 = ldg_cs_u8(t1.qs[lr + 2u] + q_off), q13 = ldg_cs_u8(t1.qs[lr + 3u] + q_off);
            const uint32_t h10 = ldg_cs_u8(&t1.qh[lr + 0u][h_off]), h11 = ldg_cs_u8(&t1.qh[lr + 1u][h_off]);
            const uint32_t h12 = ldg_cs_u8(&t1.qh[lr + 2u][h_off]), h13 = ldg_cs_u8(&t1.qh[lr + 3u][h_off]);
            const uint2 s10 = ldg_cs_u64(t1.scales[lr + 0u]), s11 = ldg_cs_u64(t1.scales[lr + 1u]);
            const uint2 s12 = ldg_cs_u64(t1.scales[lr + 2u]), s13 = ldg_cs_u64(t1.scales[lr + 3u]);

            const float4 x0a = load_x_f4<SharedX>(xf + kt * 256u + x_off), x0c = load_x_f4<SharedX>(xf + kt * 256u + x_off + 4u);
            const float sx0 = f4_sum(x0a) + f4_sum(x0c);
            e0 = fmaf(0.5f * iq1m_row_scale_u2(s00, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q00 | ((h00 << h_sh) & 0x700u)], (h00 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e0);
            e1 = fmaf(0.5f * iq1m_row_scale_u2(s01, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q01 | ((h01 << h_sh) & 0x700u)], (h01 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e1);
            e2 = fmaf(0.5f * iq1m_row_scale_u2(s02, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q02 | ((h02 << h_sh) & 0x700u)], (h02 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e2);
            e3 = fmaf(0.5f * iq1m_row_scale_u2(s03, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q03 | ((h03 << h_sh) & 0x700u)], (h03 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e3);

            const float4 x1a = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_off), x1c = load_x_f4<SharedX>(xf + (kt + 1u) * 256u + x_off + 4u);
            const float sx1 = f4_sum(x1a) + f4_sum(x1c);
            e0 = fmaf(0.5f * iq1m_row_scale_u2(s10, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q10 | ((h10 << h_sh) & 0x700u)], (h10 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), e0);
            e1 = fmaf(0.5f * iq1m_row_scale_u2(s11, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q11 | ((h11 << h_sh) & 0x700u)], (h11 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), e1);
            e2 = fmaf(0.5f * iq1m_row_scale_u2(s12, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q12 | ((h12 << h_sh) & 0x700u)], (h12 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), e2);
            e3 = fmaf(0.5f * iq1m_row_scale_u2(s13, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q13 | ((h13 << h_sh) & 0x700u)], (h13 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x1a, x1c, sx1), e3);
        }
        if (kt < k_tiles) {
            const auto& t0 = tiles[kt];
            const uint32_t q00 = ldg_cs_u8(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u8(t0.qs[lr + 1u] + q_off);
            const uint32_t q02 = ldg_cs_u8(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u8(t0.qs[lr + 3u] + q_off);
            const uint32_t h00 = ldg_cs_u8(&t0.qh[lr + 0u][h_off]), h01 = ldg_cs_u8(&t0.qh[lr + 1u][h_off]);
            const uint32_t h02 = ldg_cs_u8(&t0.qh[lr + 2u][h_off]), h03 = ldg_cs_u8(&t0.qh[lr + 3u][h_off]);
            const uint2 s00 = ldg_cs_u64(t0.scales[lr + 0u]), s01 = ldg_cs_u64(t0.scales[lr + 1u]);
            const uint2 s02 = ldg_cs_u64(t0.scales[lr + 2u]), s03 = ldg_cs_u64(t0.scales[lr + 3u]);
            const float4 x0a = load_x_f4<SharedX>(xf + kt * 256u + x_off), x0c = load_x_f4<SharedX>(xf + kt * 256u + x_off + 4u);
            const float sx0 = f4_sum(x0a) + f4_sum(x0c);
            e0 = fmaf(0.5f * iq1m_row_scale_u2(s00, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q00 | ((h00 << h_sh) & 0x700u)], (h00 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e0);
            e1 = fmaf(0.5f * iq1m_row_scale_u2(s01, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q01 | ((h01 << h_sh) & 0x700u)], (h01 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e1);
            e2 = fmaf(0.5f * iq1m_row_scale_u2(s02, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q02 | ((h02 << h_sh) & 0x700u)], (h02 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e2);
            e3 = fmaf(0.5f * iq1m_row_scale_u2(s03, s, w), eval_iq1_p16_8(s_lut.iq1_p16[q03 | ((h03 << h_sh) & 0x700u)], (h03 & h_dm) ? -kIq1sDelta2 : kIq1sDelta2, x0a, x0c, sx0), e3);
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-Token (1..4 Packed Tokens in 1 Register `tok_pack`, ZERO Stack Array!)
// Reads weights ONCE across up to 4 active tokens, 2x K-unrolled on IQ4_XS & IQ3_S!
// ---------------------------------------------------------------------------

__device__ __forceinline__ void eval_t128_mat_m4(
    const void* __restrict__ w_ptr,
    const float* __restrict__ x_base,
    uint32_t tok_stride,
    uint32_t tok_pack,
    uint32_t n_tok,
    const MoeSmemLut& s_lut,
    uint32_t tile_r, uint32_t lr, uint32_t cols, uint32_t lane, uint16_t qfmt,
    Acc4x4& acc) {

    const uint32_t s = lane >> 2;
    const uint32_t w = lane & 3u;

    if (qfmt == OFLO_QUANT_IQ4_XS) {
        const uint32_t k_tiles = cols >> 8;
        const auto* tiles = reinterpret_cast<const Tile128IQ4XS*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        const float lut_f32 = k_iq4nl_f32[lane & 15u];
        const uint32_t q_off = s * 16u + w * 4u, x_off = s * 32u + w * 4u;
        const uint32_t sl_sh = 4u * s, sh_sh = 2u * s;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const auto& t0 = tiles[kt]; const auto& t1 = tiles[kt + 1u];
            const uint32_t q00 = ldg_cs_u32(t0.qs[lr + 0u] + q_off), q01 = ldg_cs_u32(t0.qs[lr + 1u] + q_off);
            const uint32_t q02 = ldg_cs_u32(t0.qs[lr + 2u] + q_off), q03 = ldg_cs_u32(t0.qs[lr + 3u] + q_off);
            const uint2 d0 = ldg_cs_u64(t0.d + lr), sh0 = ldg_cs_u64(t0.scales_h + lr);
            const uint4 sl0 = ldg_cs_u128(t0.scales_l[lr]);
            const uint32_t q10 = ldg_cs_u32(t1.qs[lr + 0u] + q_off), q11 = ldg_cs_u32(t1.qs[lr + 1u] + q_off);
            const uint32_t q12 = ldg_cs_u32(t1.qs[lr + 2u] + q_off), q13 = ldg_cs_u32(t1.qs[lr + 3u] + q_off);
            const uint2 d1 = ldg_cs_u64(t1.d + lr), sh1 = ldg_cs_u64(t1.scales_h + lr);
            const uint4 sl1 = ldg_cs_u128(t1.scales_l[lr]);
            float f0, f1, f2, f3;
            decode_iq4xs_scales_4_loaded(d0, sh0, sl0, sl_sh, sh_sh, f0, f1, f2, f3);
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 256u + x_off;
                const float4 xlo = ldg_nc_f4(xt), xhi = ldg_nc_f4(xt + 16u);
                acc.add(j, f0 * eval_iq4_u32_shfl(q00, lut_f32, xlo, xhi), f1 * eval_iq4_u32_shfl(q01, lut_f32, xlo, xhi),
                           f2 * eval_iq4_u32_shfl(q02, lut_f32, xlo, xhi), f3 * eval_iq4_u32_shfl(q03, lut_f32, xlo, xhi));
            }
            decode_iq4xs_scales_4_loaded(d1, sh1, sl1, sl_sh, sh_sh, f0, f1, f2, f3);
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + (kt + 1u) * 256u + x_off;
                const float4 xlo = ldg_nc_f4(xt), xhi = ldg_nc_f4(xt + 16u);
                acc.add(j, f0 * eval_iq4_u32_shfl(q10, lut_f32, xlo, xhi), f1 * eval_iq4_u32_shfl(q11, lut_f32, xlo, xhi),
                           f2 * eval_iq4_u32_shfl(q12, lut_f32, xlo, xhi), f3 * eval_iq4_u32_shfl(q13, lut_f32, xlo, xhi));
            }
        }
        if (kt < k_tiles) {
            const auto& t = tiles[kt];
            const uint32_t q0 = ldg_cs_u32(t.qs[lr + 0u] + q_off), q1 = ldg_cs_u32(t.qs[lr + 1u] + q_off);
            const uint32_t q2 = ldg_cs_u32(t.qs[lr + 2u] + q_off), q3 = ldg_cs_u32(t.qs[lr + 3u] + q_off);
            const uint2 d4 = ldg_cs_u64(t.d + lr), sh4 = ldg_cs_u64(t.scales_h + lr);
            const uint4 sl4 = ldg_cs_u128(t.scales_l[lr]);
            float d0, d1, d2, d3;
            decode_iq4xs_scales_4_loaded(d4, sh4, sl4, sl_sh, sh_sh, d0, d1, d2, d3);
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 256u + x_off;
                const float4 xlo = ldg_nc_f4(xt), xhi = ldg_nc_f4(xt + 16u);
                acc.add(j, d0 * eval_iq4_u32_shfl(q0, lut_f32, xlo, xhi), d1 * eval_iq4_u32_shfl(q1, lut_f32, xlo, xhi),
                           d2 * eval_iq4_u32_shfl(q2, lut_f32, xlo, xhi), d3 * eval_iq4_u32_shfl(q3, lut_f32, xlo, xhi));
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ3_S) {
        const uint32_t k_tiles = cols >> 8;
        const auto* tiles = reinterpret_cast<const Tile128IQ3S*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        const uint32_t q_off = s * 8u + w * 2u, sg_off = s * 4u + w, x_off = lane * 8u;
        const uint32_t rsh1 = 16u + 2u * w, rsh2 = 17u + 2u * w, s_shift = 4u * s;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const auto& t0 = tiles[kt]; const auto& t1 = tiles[kt + 1u];
            const uint2 d0 = ldg_cs_u64(t0.d + lr); const uint4 sc0 = ldg_cs_u128(t0.scales[lr]);
            const uint2 d1 = ldg_cs_u64(t1.d + lr); const uint4 sc1 = ldg_cs_u128(t1.scales[lr]);
            const uint32_t p00 = static_cast<uint32_t>(ldg_cs_u16(t0.qs[lr + 0u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t0.signs[lr + 0u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t0.qh[lr + 0u][s])) << 24);
            const uint32_t p01 = static_cast<uint32_t>(ldg_cs_u16(t0.qs[lr + 1u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t0.signs[lr + 1u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t0.qh[lr + 1u][s])) << 24);
            const uint32_t p02 = static_cast<uint32_t>(ldg_cs_u16(t0.qs[lr + 2u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t0.signs[lr + 2u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t0.qh[lr + 2u][s])) << 24);
            const uint32_t p03 = static_cast<uint32_t>(ldg_cs_u16(t0.qs[lr + 3u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t0.signs[lr + 3u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t0.qh[lr + 3u][s])) << 24);
            const uint32_t p10 = static_cast<uint32_t>(ldg_cs_u16(t1.qs[lr + 0u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t1.signs[lr + 0u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t1.qh[lr + 0u][s])) << 24);
            const uint32_t p11 = static_cast<uint32_t>(ldg_cs_u16(t1.qs[lr + 1u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t1.signs[lr + 1u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t1.qh[lr + 1u][s])) << 24);
            const uint32_t p12 = static_cast<uint32_t>(ldg_cs_u16(t1.qs[lr + 2u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t1.signs[lr + 2u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t1.qh[lr + 2u][s])) << 24);
            const uint32_t p13 = static_cast<uint32_t>(ldg_cs_u16(t1.qs[lr + 3u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t1.signs[lr + 3u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t1.qh[lr + 3u][s])) << 24);
            float f0, f1, f2, f3;
            decode_iq3s_scales_4_loaded(d0, sc0, s_shift, f0, f1, f2, f3);
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 256u + x_off;
                const float4 xa = ldg_nc_f4(xt), xc = ldg_nc_f4(xt + 4u);
                acc.add(j, f0 * dot_iq3s_packed_8_fast(p00, rsh1, rsh2, s_lut.iq3_h4, xa, xc),
                           f1 * dot_iq3s_packed_8_fast(p01, rsh1, rsh2, s_lut.iq3_h4, xa, xc),
                           f2 * dot_iq3s_packed_8_fast(p02, rsh1, rsh2, s_lut.iq3_h4, xa, xc),
                           f3 * dot_iq3s_packed_8_fast(p03, rsh1, rsh2, s_lut.iq3_h4, xa, xc));
            }
            decode_iq3s_scales_4_loaded(d1, sc1, s_shift, f0, f1, f2, f3);
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + (kt + 1u) * 256u + x_off;
                const float4 xa = ldg_nc_f4(xt), xc = ldg_nc_f4(xt + 4u);
                acc.add(j, f0 * dot_iq3s_packed_8_fast(p10, rsh1, rsh2, s_lut.iq3_h4, xa, xc),
                           f1 * dot_iq3s_packed_8_fast(p11, rsh1, rsh2, s_lut.iq3_h4, xa, xc),
                           f2 * dot_iq3s_packed_8_fast(p12, rsh1, rsh2, s_lut.iq3_h4, xa, xc),
                           f3 * dot_iq3s_packed_8_fast(p13, rsh1, rsh2, s_lut.iq3_h4, xa, xc));
            }
        }
        if (kt < k_tiles) {
            const auto& t = tiles[kt];
            const uint2 d4 = ldg_cs_u64(t.d + lr); const uint4 sc4 = ldg_cs_u128(t.scales[lr]);
            const uint32_t p0 = static_cast<uint32_t>(ldg_cs_u16(t.qs[lr + 0u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t.signs[lr + 0u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t.qh[lr + 0u][s])) << 24);
            const uint32_t p1 = static_cast<uint32_t>(ldg_cs_u16(t.qs[lr + 1u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t.signs[lr + 1u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t.qh[lr + 1u][s])) << 24);
            const uint32_t p2 = static_cast<uint32_t>(ldg_cs_u16(t.qs[lr + 2u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t.signs[lr + 2u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t.qh[lr + 2u][s])) << 24);
            const uint32_t p3 = static_cast<uint32_t>(ldg_cs_u16(t.qs[lr + 3u] + q_off)) | (static_cast<uint32_t>(ldg_cs_u8(t.signs[lr + 3u] + sg_off)) << 16) | (static_cast<uint32_t>(ldg_cs_u8(&t.qh[lr + 3u][s])) << 24);
            float d0, d1, d2, d3;
            decode_iq3s_scales_4_loaded(d4, sc4, s_shift, d0, d1, d2, d3);
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 256u + x_off;
                const float4 xa = ldg_nc_f4(xt), xc = ldg_nc_f4(xt + 4u);
                acc.add(j, d0 * dot_iq3s_packed_8_fast(p0, rsh1, rsh2, s_lut.iq3_h4, xa, xc),
                           d1 * dot_iq3s_packed_8_fast(p1, rsh1, rsh2, s_lut.iq3_h4, xa, xc),
                           d2 * dot_iq3s_packed_8_fast(p2, rsh1, rsh2, s_lut.iq3_h4, xa, xc),
                           d3 * dot_iq3s_packed_8_fast(p3, rsh1, rsh2, s_lut.iq3_h4, xa, xc));
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q4_K) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t g = lane >> 3, wk = lane & 7u;
        const uint32_t qs_off = lane * 4u, x_lo_o = g * 64u + wk * 4u, x_hi_o = x_lo_o + 32u;
        const auto* tiles = reinterpret_cast<const Tile128Q4K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const Tile128Q4K* t = tiles + kt;
            const uint32_t a0 = ldg_cs_u32(t->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t->qs[lr + 3u] + qs_off);
            const uint16_t dm = ldg_cs_u16((lane < 4u) ? &t->d[lr + lane] : &t->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t sc = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t->scales[lr]) + ((lane < 12u) ? lane : 0u));
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 256u;
                const float4 x0 = ldg_nc_f4(xt + x_lo_o), x1 = ldg_nc_f4(xt + x_hi_o);
                const float sx0 = f4_sum(x0), sx1 = f4_sum(x1);
                float dl0, dl1, ml0, ml1;
                extract_k4_hdr_row(dm, sc, 0u, g, dl0, dl1, ml0, ml1); float v0 = eval_q4k_word(a0, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1);
                extract_k4_hdr_row(dm, sc, 1u, g, dl0, dl1, ml0, ml1); float v1 = eval_q4k_word(a1, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1);
                extract_k4_hdr_row(dm, sc, 2u, g, dl0, dl1, ml0, ml1); float v2 = eval_q4k_word(a2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1);
                extract_k4_hdr_row(dm, sc, 3u, g, dl0, dl1, ml0, ml1); float v3 = eval_q4k_word(a3, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1);
                acc.add(j, v0, v1, v2, v3);
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q5_K) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t g = lane >> 3, g2 = g * 2u, wk = lane & 7u;
        const uint32_t qs_off = lane * 4u, qh_off = wk * 4u, x_lo_o = g * 64u + wk * 4u, x_hi_o = x_lo_o + 32u;
        const auto* tiles = reinterpret_cast<const Tile128Q5K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const Tile128Q5K* t = tiles + kt;
            const uint32_t a0 = ldg_cs_u32(t->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t->qs[lr + 3u] + qs_off);
            const uint32_t h0 = ldg_cs_u32(t->qh[lr + 0u] + qh_off), h1 = ldg_cs_u32(t->qh[lr + 1u] + qh_off);
            const uint32_t h2 = ldg_cs_u32(t->qh[lr + 2u] + qh_off), h3 = ldg_cs_u32(t->qh[lr + 3u] + qh_off);
            const uint16_t dm = ldg_cs_u16((lane < 4u) ? &t->d[lr + lane] : &t->dmin[lr + ((lane < 8u) ? (lane - 4u) : 0u)]);
            const uint32_t sc = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t->scales[lr]) + ((lane < 12u) ? lane : 0u));
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 256u;
                const float4 x0 = ldg_nc_f4(xt + x_lo_o), x1 = ldg_nc_f4(xt + x_hi_o);
                const float sx0 = f4_sum(x0), sx1 = f4_sum(x1);
                float dl0, dl1, ml0, ml1;
                extract_k4_hdr_row(dm, sc, 0u, g, dl0, dl1, ml0, ml1); float v0 = eval_q5k_word(a0, h0, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1);
                extract_k4_hdr_row(dm, sc, 1u, g, dl0, dl1, ml0, ml1); float v1 = eval_q5k_word(a1, h1, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1);
                extract_k4_hdr_row(dm, sc, 2u, g, dl0, dl1, ml0, ml1); float v2 = eval_q5k_word(a2, h2, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1);
                extract_k4_hdr_row(dm, sc, 3u, g, dl0, dl1, ml0, ml1); float v3 = eval_q5k_word(a3, h3, g2, x0, x1, sx0, sx1, dl0, dl1, ml0, ml1);
                acc.add(j, v0, v1, v2, v3);
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q6_K) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t half_idx = lane >> 4, q_pair = (lane >> 3) & 1u, qp2 = q_pair * 2u, wk = lane & 7u;
        const uint32_t ql_off = lane * 4u, qh_off = half_idx * 32u + wk * 4u;
        const uint32_t sc_w_lo = half_idx * 2u, sc_b_sh = (qp2 + (wk >> 2)) * 8u;
        const uint32_t x_lo_o = half_idx * 128u + q_pair * 32u + wk * 4u, x_hi_o = x_lo_o + 64u;
        const auto* tiles = reinterpret_cast<const Tile128Q6K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const Tile128Q6K* t = tiles + kt;
            const uint32_t a0 = ldg_cs_u32(t->ql[lr + 0u] + ql_off), a1 = ldg_cs_u32(t->ql[lr + 1u] + ql_off);
            const uint32_t a2 = ldg_cs_u32(t->ql[lr + 2u] + ql_off), a3 = ldg_cs_u32(t->ql[lr + 3u] + ql_off);
            const uint32_t h0 = ldg_cs_u32(t->qh[lr + 0u] + qh_off), h1 = ldg_cs_u32(t->qh[lr + 1u] + qh_off);
            const uint32_t h2 = ldg_cs_u32(t->qh[lr + 2u] + qh_off), h3 = ldg_cs_u32(t->qh[lr + 3u] + qh_off);
            const uint16_t d_s = ldg_cs_u16(&t->d[lr + (lane & 3u)]);
            const uint32_t sc_s = ldg_cs_u32(reinterpret_cast<const uint32_t*>(t->scales[lr]) + (lane & 15u));
            auto row_eval = [&](uint32_t qlw, uint32_t qhw, uint32_t r, float4 x0, float4 x1) {
                const float d_r = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(r)));
                const uint32_t sw_lo = __shfl_sync(0xFFFFFFFFu, sc_s, static_cast<int>(r * 4u + sc_w_lo));
                const uint32_t sw_hi = __shfl_sync(0xFFFFFFFFu, sc_s, static_cast<int>(r * 4u + sc_w_lo + 1u));
                return eval_q6k_word(qlw, qhw, qp2, x0, x1,
                    d_r * static_cast<float>(static_cast<int8_t>(sw_lo >> sc_b_sh)),
                    d_r * static_cast<float>(static_cast<int8_t>(sw_hi >> sc_b_sh)));
            };
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 256u;
                const float4 x0 = ldg_nc_f4(xt + x_lo_o), x1 = ldg_nc_f4(xt + x_hi_o);
                acc.add(j, row_eval(a0, h0, 0u, x0, x1), row_eval(a1, h1, 1u, x0, x1),
                           row_eval(a2, h2, 2u, x0, x1), row_eval(a3, h3, 3u, x0, x1));
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_Q8_0) {
        const uint32_t k_tiles = cols >> 7;
        const uint32_t t_off = lane >> 4, sub = s & 3u;
        const uint32_t qs_off = sub * 32u + w * 8u, x_off = t_off * 128u + qs_off;
        const uint32_t d_src0 = (t_off << 4) | sub, lr_d = lr + sub, s_d = w;
        const auto* tiles = reinterpret_cast<const Tile128Q8_0*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const Tile128Q8_0* t = tiles + kt + t_off;
            const uint2 a0 = ldg_cs_u64(t->qs[lr + 0u] + qs_off), a1 = ldg_cs_u64(t->qs[lr + 1u] + qs_off);
            const uint2 a2 = ldg_cs_u64(t->qs[lr + 2u] + qs_off), a3 = ldg_cs_u64(t->qs[lr + 3u] + qs_off);
            const uint16_t d_s = ldg_cs_u16(&t->d[lr_d][s_d]);
            const float d0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 0u)));
            const float d1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 4u)));
            const float d2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 8u)));
            const float d3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(d_src0 + 12u)));
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 128u + x_off;
                const float4 x0 = ldg_nc_f4(xt), x1 = ldg_nc_f4(xt + 4u);
                acc.add(j, eval_q8_0_u2(a0, x0, x1, d0), eval_q8_0_u2(a1, x0, x1, d1),
                           eval_q8_0_u2(a2, x0, x1, d2), eval_q8_0_u2(a3, x0, x1, d3));
            }
        }
        if (kt < k_tiles) {
            const Tile128Q8_0* t = tiles + kt;
            const uint2 a0 = ldg_cs_u64(t->qs[lr + 0u] + qs_off), a1 = ldg_cs_u64(t->qs[lr + 1u] + qs_off);
            const uint2 a2 = ldg_cs_u64(t->qs[lr + 2u] + qs_off), a3 = ldg_cs_u64(t->qs[lr + 3u] + qs_off);
            const uint16_t d_s = ldg_cs_u16(&t->d[lr_d][s_d]);
            const float d0 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(sub + 0u)));
            const float d1 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(sub + 4u)));
            const float d2 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(sub + 8u)));
            const float d3 = fp16_bits_to_f32(__shfl_sync(0xFFFFFFFFu, d_s, static_cast<int>(sub + 12u)));
            if (t_off == 0u) {
                #pragma unroll 1
                for (uint32_t j = 0u; j < n_tok; ++j) {
                    const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                    const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 128u + qs_off;
                    const float4 x0 = ldg_nc_f4(xt), x1 = ldg_nc_f4(xt + 4u);
                    acc.add(j, eval_q8_0_u2(a0, x0, x1, d0), eval_q8_0_u2(a1, x0, x1, d1),
                               eval_q8_0_u2(a2, x0, x1, d2), eval_q8_0_u2(a3, x0, x1, d3));
                }
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_MXFP4) {
        const uint32_t k_tiles = cols >> 7;
        const uint32_t t_off = lane >> 4, sub = s & 3u;
        const uint32_t qs_off = sub * 16u + w * 4u, x_lo_o = s * 32u + w * 4u, x_hi_o = x_lo_o + 16u;
        const uint32_t e_src0 = (t_off << 4) | sub, lr_e = lr + sub, s_e = w;
        const auto* tiles = reinterpret_cast<const Tile128Mxfp4*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const Tile128Mxfp4* t = tiles + kt + t_off;
            const uint32_t a0 = ldg_cs_u32(t->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t->qs[lr + 3u] + qs_off);
            const uint8_t e_s = ldg_cs_u8(&t->e[lr_e][s_e]);
            const float d0 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(e_src0 + 0u)));
            const float d1 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(e_src0 + 4u)));
            const float d2 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(e_src0 + 8u)));
            const float d3 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(e_src0 + 12u)));
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 128u;
                const float4 x0 = ldg_nc_f4(xt + x_lo_o), x1 = ldg_nc_f4(xt + x_hi_o);
                acc.add(j, eval_mxfp4_word(a0, x0, x1, d0), eval_mxfp4_word(a1, x0, x1, d1),
                           eval_mxfp4_word(a2, x0, x1, d2), eval_mxfp4_word(a3, x0, x1, d3));
            }
        }
        if (kt < k_tiles) {
            const Tile128Mxfp4* t = tiles + kt;
            const uint32_t a0 = ldg_cs_u32(t->qs[lr + 0u] + qs_off), a1 = ldg_cs_u32(t->qs[lr + 1u] + qs_off);
            const uint32_t a2 = ldg_cs_u32(t->qs[lr + 2u] + qs_off), a3 = ldg_cs_u32(t->qs[lr + 3u] + qs_off);
            const uint8_t e_s = ldg_cs_u8(&t->e[lr_e][s_e]);
            const float d0 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(sub + 0u)));
            const float d1 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(sub + 4u)));
            const float d2 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(sub + 8u)));
            const float d3 = mxfp4_scale_from_e(__shfl_sync(0xFFFFFFFFu, e_s, static_cast<int>(sub + 12u)));
            if (t_off == 0u) {
                #pragma unroll 1
                for (uint32_t j = 0u; j < n_tok; ++j) {
                    const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                    const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 128u + sub * 32u + w * 4u;
                    const float4 x0 = ldg_nc_f4(xt), x1 = ldg_nc_f4(xt + 16u);
                    acc.add(j, eval_mxfp4_word(a0, x0, x1, d0), eval_mxfp4_word(a1, x0, x1, d1),
                               eval_mxfp4_word(a2, x0, x1, d2), eval_mxfp4_word(a3, x0, x1, d3));
                }
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ4_NL) {
        const uint32_t k_tiles = cols >> 7;
        const uint32_t t_off = lane >> 4, sub = s & 3u;
        const uint32_t q_off = sub * 16u + w * 4u, x_off = s * 32u + w * 4u;
        const float lut_f32 = k_iq4nl_f32[lane & 15u];
        const auto* tiles = reinterpret_cast<const Tile128IQ4NL*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        uint32_t kt = 0u;
        for (; kt + 1u < k_tiles; kt += 2u) {
            const auto& t = tiles[kt + t_off];
            const uint32_t q0 = ldg_cs_u32(t.qs[lr + 0u] + q_off), q1 = ldg_cs_u32(t.qs[lr + 1u] + q_off);
            const uint32_t q2 = ldg_cs_u32(t.qs[lr + 2u] + q_off), q3 = ldg_cs_u32(t.qs[lr + 3u] + q_off);
            const float d0 = fp16_bits_to_f32(__ldg(&t.d[lr + 0u][sub])), d1 = fp16_bits_to_f32(__ldg(&t.d[lr + 1u][sub]));
            const float d2 = fp16_bits_to_f32(__ldg(&t.d[lr + 2u][sub])), d3 = fp16_bits_to_f32(__ldg(&t.d[lr + 3u][sub]));
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 128u + x_off;
                const float4 xlo = ldg_nc_f4(xt), xhi = ldg_nc_f4(xt + 16u);
                acc.add(j, d0 * eval_iq4_u32_shfl(q0, lut_f32, xlo, xhi), d1 * eval_iq4_u32_shfl(q1, lut_f32, xlo, xhi),
                           d2 * eval_iq4_u32_shfl(q2, lut_f32, xlo, xhi), d3 * eval_iq4_u32_shfl(q3, lut_f32, xlo, xhi));
            }
        }
        if (kt < k_tiles) {
            const bool active = (t_off == 0u);
            const auto& t = tiles[kt];
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
            if (active) {
                d0 = fp16_bits_to_f32(__ldg(&t.d[lr + 0u][sub])); d1 = fp16_bits_to_f32(__ldg(&t.d[lr + 1u][sub]));
                d2 = fp16_bits_to_f32(__ldg(&t.d[lr + 2u][sub])); d3 = fp16_bits_to_f32(__ldg(&t.d[lr + 3u][sub]));
                q0 = ldg_cs_u32(t.qs[lr + 0u] + q_off); q1 = ldg_cs_u32(t.qs[lr + 1u] + q_off);
                q2 = ldg_cs_u32(t.qs[lr + 2u] + q_off); q3 = ldg_cs_u32(t.qs[lr + 3u] + q_off);
            }
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                float4 xlo = make_float4(0.f, 0.f, 0.f, 0.f), xhi = make_float4(0.f, 0.f, 0.f, 0.f);
                if (active) {
                    const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                    const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 128u + x_off;
                    xlo = ldg_nc_f4(xt); xhi = ldg_nc_f4(xt + 16u);
                }
                acc.add(j, d0 * eval_iq4_u32_shfl(q0, lut_f32, xlo, xhi), d1 * eval_iq4_u32_shfl(q1, lut_f32, xlo, xhi),
                           d2 * eval_iq4_u32_shfl(q2, lut_f32, xlo, xhi), d3 * eval_iq4_u32_shfl(q3, lut_f32, xlo, xhi));
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ2_XXS) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t x_off = lane * 8u, l8 = 8u * w, l7 = 7u * w;
        const auto* tiles = reinterpret_cast<const Tile128IQ2XXS*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const auto& t = tiles[kt];
            const uint2 q0 = ldg_cs_u64(t.qs[lr + 0u] + 4u * s), q1 = ldg_cs_u64(t.qs[lr + 1u] + 4u * s);
            const uint2 q2 = ldg_cs_u64(t.qs[lr + 2u] + 4u * s), q3 = ldg_cs_u64(t.qs[lr + 3u] + 4u * s);
            const uint2 d4 = ldg_cs_u64(t.d + lr);
            const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const float f0 = d01.x * fmaf(static_cast<float>(q0.y >> 28), 0.25f, 0.125f);
            const float f1 = d01.y * fmaf(static_cast<float>(q1.y >> 28), 0.25f, 0.125f);
            const float f2 = d23.x * fmaf(static_cast<float>(q2.y >> 28), 0.25f, 0.125f);
            const float f3 = d23.y * fmaf(static_cast<float>(q3.y >> 28), 0.25f, 0.125f);
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 256u + x_off;
                const float4 xa = ldg_nc_f4(xt), xc = ldg_nc_f4(xt + 4u);
                acc.add(j, f0 * dot_iq2xxs_h8_8_fast(q0, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xa, xc),
                           f1 * dot_iq2xxs_h8_8_fast(q1, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xa, xc),
                           f2 * dot_iq2xxs_h8_8_fast(q2, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xa, xc),
                           f3 * dot_iq2xxs_h8_8_fast(q3, l8, l7, s_lut.iq2.grid_h8, s_lut.iq2.ksigns, xa, xc));
            }
        }
        return;
    }

    if (qfmt == OFLO_QUANT_IQ1_S) {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t q_off = s * 4u + w, x_off = lane * 8u, h_sh = 3u * w;
        const auto* tiles = reinterpret_cast<const Tile128IQ1S*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const auto& t = tiles[kt];
            const uint32_t h0 = ldg_cs_u16(&t.qh[lr + 0u][s]), h1 = ldg_cs_u16(&t.qh[lr + 1u][s]);
            const uint32_t h2 = ldg_cs_u16(&t.qh[lr + 2u][s]), h3 = ldg_cs_u16(&t.qh[lr + 3u][s]);
            const uint2 d4 = ldg_cs_u64(t.d + lr);
            const uint32_t p0 = s_lut.iq1_p16[ldg_cs_u8(t.qs[lr + 0u] + q_off) | (((h0 >> h_sh) & 7u) << 8)] | ((h0 & 0x8000u) << 1);
            const uint32_t p1 = s_lut.iq1_p16[ldg_cs_u8(t.qs[lr + 1u] + q_off) | (((h1 >> h_sh) & 7u) << 8)] | ((h1 & 0x8000u) << 1);
            const uint32_t p2 = s_lut.iq1_p16[ldg_cs_u8(t.qs[lr + 2u] + q_off) | (((h2 >> h_sh) & 7u) << 8)] | ((h2 & 0x8000u) << 1);
            const uint32_t p3 = s_lut.iq1_p16[ldg_cs_u8(t.qs[lr + 3u] + q_off) | (((h3 >> h_sh) & 7u) << 8)] | ((h3 & 0x8000u) << 1);
            const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const float dl0 = 0.5f * d01.x * static_cast<float>(2u * ((h0 >> 12) & 7u) + 1u);
            const float dl1 = 0.5f * d01.y * static_cast<float>(2u * ((h1 >> 12) & 7u) + 1u);
            const float dl2 = 0.5f * d23.x * static_cast<float>(2u * ((h2 >> 12) & 7u) + 1u);
            const float dl3 = 0.5f * d23.y * static_cast<float>(2u * ((h3 >> 12) & 7u) + 1u);
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 256u + x_off;
                const float4 xa = ldg_nc_f4(xt), xc = ldg_nc_f4(xt + 4u);
                const float sx = f4_sum(xa) + f4_sum(xc);
                acc.add(j, dl0 * eval_iq1_p16_8(p0 & 0xFFFFu, (p0 >> 16) ? -kIq1sDelta2 : kIq1sDelta2, xa, xc, sx),
                           dl1 * eval_iq1_p16_8(p1 & 0xFFFFu, (p1 >> 16) ? -kIq1sDelta2 : kIq1sDelta2, xa, xc, sx),
                           dl2 * eval_iq1_p16_8(p2 & 0xFFFFu, (p2 >> 16) ? -kIq1sDelta2 : kIq1sDelta2, xa, xc, sx),
                           dl3 * eval_iq1_p16_8(p3 & 0xFFFFu, (p3 >> 16) ? -kIq1sDelta2 : kIq1sDelta2, xa, xc, sx));
            }
        }
        return;
    }

    // OFLO_QUANT_IQ1_M
    {
        const uint32_t k_tiles = cols >> 8;
        const uint32_t q_off = s * 4u + w, x_off = lane * 8u;
        const uint32_t h_sh = (w & 1u) ? 4u : 8u, h_dm = (w & 1u) ? 0x80u : 0x08u, h_off = 2u * s + (w >> 1);
        const auto* tiles = reinterpret_cast<const Tile128IQ1M*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const auto& t = tiles[kt];
            const uint32_t h0 = ldg_cs_u8(&t.qh[lr + 0u][h_off]), h1 = ldg_cs_u8(&t.qh[lr + 1u][h_off]);
            const uint32_t h2 = ldg_cs_u8(&t.qh[lr + 2u][h_off]), h3 = ldg_cs_u8(&t.qh[lr + 3u][h_off]);
            const uint32_t p0 = s_lut.iq1_p16[ldg_cs_u8(t.qs[lr + 0u] + q_off) | ((h0 << h_sh) & 0x700u)] | ((h0 & h_dm) ? 0x10000u : 0u);
            const uint32_t p1 = s_lut.iq1_p16[ldg_cs_u8(t.qs[lr + 1u] + q_off) | ((h1 << h_sh) & 0x700u)] | ((h1 & h_dm) ? 0x10000u : 0u);
            const uint32_t p2 = s_lut.iq1_p16[ldg_cs_u8(t.qs[lr + 2u] + q_off) | ((h2 << h_sh) & 0x700u)] | ((h2 & h_dm) ? 0x10000u : 0u);
            const uint32_t p3 = s_lut.iq1_p16[ldg_cs_u8(t.qs[lr + 3u] + q_off) | ((h3 << h_sh) & 0x700u)] | ((h3 & h_dm) ? 0x10000u : 0u);
            const float dl0 = 0.5f * iq1m_row_scale_u2(ldg_cs_u64(t.scales[lr + 0u]), s, w);
            const float dl1 = 0.5f * iq1m_row_scale_u2(ldg_cs_u64(t.scales[lr + 1u]), s, w);
            const float dl2 = 0.5f * iq1m_row_scale_u2(ldg_cs_u64(t.scales[lr + 2u]), s, w);
            const float dl3 = 0.5f * iq1m_row_scale_u2(ldg_cs_u64(t.scales[lr + 3u]), s, w);
            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
                const float* xt = x_base + static_cast<size_t>(tok) * tok_stride + kt * 256u + x_off;
                const float4 xa = ldg_nc_f4(xt), xc = ldg_nc_f4(xt + 4u);
                const float sx = f4_sum(xa) + f4_sum(xc);
                acc.add(j, dl0 * eval_iq1_p16_8(p0 & 0xFFFFu, (p0 >> 16) ? -kIq1sDelta2 : kIq1sDelta2, xa, xc, sx),
                           dl1 * eval_iq1_p16_8(p1 & 0xFFFFu, (p1 >> 16) ? -kIq1sDelta2 : kIq1sDelta2, xa, xc, sx),
                           dl2 * eval_iq1_p16_8(p2 & 0xFFFFu, (p2 >> 16) ? -kIq1sDelta2 : kIq1sDelta2, xa, xc, sx),
                           dl3 * eval_iq1_p16_8(p3 & 0xFFFFu, (p3 >> 16) ? -kIq1sDelta2 : kIq1sDelta2, xa, xc, sx));
            }
        }
    }
}

// Tail-call multi-token (2..8 active tokens) register-fused gate+up+SiLU helper
// Compact 5-arg ABI via SMEM `s_desc` (ZERO stack args!) + single Acc4x4 (0 spills at 80 regs!)
__device__ __noinline__ void moe_gu_t128_batch_sm120(
    const OfloMoeExpertDesc* s_desc,
    const MoeSmemLut* s_lut,
    uint32_t h, uint32_t tmask, uint32_t row0) {
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t tile_r     = row0 >> 5;
    const uint32_t lr         = row0 & 31u;
    const uint32_t M          = min(s_desc->batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t hidden_dim = s_desc->hidden_dim;
    const uint32_t ffn_dim    = s_desc->ffn_dim;
    const uint16_t qfmt       = s_desc->gate_up_quant;
    const uint32_t slot       = reinterpret_cast<const uint32_t*>(s_desc->hit_slot_ids_ptr)[h];
    const uint8_t* slab_base  = reinterpret_cast<const uint8_t*>(s_desc->gate_up_down_base_ptr)
                              + static_cast<size_t>(slot) * s_desc->expert_slot_stride;
    const void*    gate_ptr   = slab_base + s_desc->gate_offset;
    const void*    up_ptr     = slab_base + s_desc->up_offset;
    const float*   x_all      = reinterpret_cast<const float*>(s_desc->x_ptr);
    float*         mid_all    = reinterpret_cast<float*>(s_desc->scratch_mid_ptr);

    uint32_t rem_mask = tmask;
    while (rem_mask != 0u) {
        uint32_t tok_pack = 0u;
        uint32_t n_tok = 0u;
        while (rem_mask != 0u && n_tok < 4u) {
            const uint32_t t = static_cast<uint32_t>(__ffs(static_cast<int>(rem_mask)) - 1);
            tok_pack |= (t << (8u * n_tok));
            ++n_tok;
            rem_mask &= (rem_mask - 1u);
        }

        // Pass 1: Gate projection (only 1 Acc4x4 live -> ~50 regs, 0 spills!)
        Acc4x4 acc;
        acc.zero();
        eval_t128_mat_m4(gate_ptr, x_all, hidden_dim, tok_pack, n_tok,
                         *s_lut, tile_r, lr, hidden_dim, lane, qfmt, acc);

        // Reduce gate into 4 scalar registers in lanes 0..3 (0 global/SMEM gate buffer!)
        float g_tok0 = 0.f, g_tok1 = 0.f, g_tok2 = 0.f, g_tok3 = 0.f;
        #pragma unroll 1
        for (uint32_t j = 0u; j < n_tok; ++j) {
            const float4 gv = acc.get(j);
            const float s0 = warp32_sum(gv.x), s1 = warp32_sum(gv.y), s2 = warp32_sum(gv.z), s3 = warp32_sum(gv.w);
            const float g = (lane == 0u) ? s0 : ((lane == 1u) ? s1 : ((lane == 2u) ? s2 : s3));
            if      (j == 0u) g_tok0 = g;
            else if (j == 1u) g_tok1 = g;
            else if (j == 2u) g_tok2 = g;
            else              g_tok3 = g;
        }

        // Pass 2: Up projection (reuses same Acc4x4!) + fused register SiLU(g)*u
        acc.zero();
        eval_t128_mat_m4(up_ptr, x_all, hidden_dim, tok_pack, n_tok,
                         *s_lut, tile_r, lr, hidden_dim, lane, qfmt, acc);

        #pragma unroll 1
        for (uint32_t j = 0u; j < n_tok; ++j) {
            const uint32_t tok = (tok_pack >> (8u * j)) & 0xFFu;
            const float4 uv = acc.get(j);
            const float s0 = warp32_sum(uv.x), s1 = warp32_sum(uv.y), s2 = warp32_sum(uv.z), s3 = warp32_sum(uv.w);
            if (lane < 4u) {
                const uint32_t out_row = row0 + lane;
                if (out_row < ffn_dim) {
                    const float g = (j == 0u) ? g_tok0 : ((j == 1u) ? g_tok1 : ((j == 2u) ? g_tok2 : g_tok3));
                    const float u = (lane == 0u) ? s0 : ((lane == 1u) ? s1 : ((lane == 2u) ? s2 : s3));
                    mid_all[(static_cast<size_t>(h) * M + tok) * ffn_dim + out_row] = silu_mul(g, u);
                }
            }
        }
    }
}

// Tail-call single trailing odd expert in M=1 down_canonical (4-arg ABI, ZERO stack args!)
__device__ __noinline__ float4 moe_dn_t128_single_sm120(
    const OfloMoeExpertDesc* s_desc,
    const MoeSmemLut* s_lut,
    uint32_t ha, uint32_t row0) {
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t slot    = reinterpret_cast<const uint32_t*>(s_desc->hit_slot_ids_ptr)[ha];
    const void*    down_a  = reinterpret_cast<const uint8_t*>(s_desc->gate_up_down_base_ptr)
                           + static_cast<size_t>(slot) * s_desc->expert_slot_stride + s_desc->down_offset;
    const float*   mid_a   = reinterpret_cast<const float*>(s_desc->scratch_mid_ptr)
                           + static_cast<size_t>(ha) * s_desc->ffn_dim;
    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
    eval_t128_mat_m1_u2<false>(down_a, mid_a, *s_lut,
                               row0 >> 5, row0 & 31u, s_desc->ffn_dim, lane, s_desc->down_quant,
                               e0, e1, e2, e3);
    return make_float4(e0, e1, e2, e3);
}

// Tail-call multi-token (M in 2..8) canonical ascending down helper (4-arg ABI, ZERO stack args!)
__device__ __noinline__ void moe_dn_t128_batch_sm120(
    const OfloMoeExpertDesc* s_desc,
    const MoeSmemLut* s_lut,
    uint32_t hit_count, uint32_t row0) {
    const uint32_t  lane        = threadIdx.x & 31u;
    const uint32_t  tile_r      = row0 >> 5;
    const uint32_t  lr          = row0 & 31u;
    const uint32_t  M           = min(s_desc->batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t  hidden_dim  = s_desc->hidden_dim;
    const uint32_t  ffn_dim     = s_desc->ffn_dim;
    const uint16_t  qfmt        = s_desc->down_quant;
    const uint8_t*  slab_base   = reinterpret_cast<const uint8_t*>(s_desc->gate_up_down_base_ptr);
    const uint64_t  slot_stride = s_desc->expert_slot_stride;
    const uint64_t  down_offset = s_desc->down_offset;
    const uint32_t* slot_ids    = reinterpret_cast<const uint32_t*>(s_desc->hit_slot_ids_ptr);
    const uint32_t* token_masks = reinterpret_cast<const uint32_t*>(s_desc->hit_token_masks_ptr);
    const float*    hit_weights = reinterpret_cast<const float*>(s_desc->hit_weights_ptr);
    const float*    mid_all     = reinterpret_cast<const float*>(s_desc->scratch_mid_ptr);
    float*          out_all     = reinterpret_cast<float*>(s_desc->out_ptr);

    for (uint32_t t_base = 0u; t_base < M; t_base += 4u) {
        const uint32_t chunk_m = min(4u, M - t_base);
        const uint32_t chunk_mask = ((1u << chunk_m) - 1u) << t_base;
        Acc4x4 final_acc;
        final_acc.zero();

        // Strict canonical ascending expert_id order: h = 0..hit_count-1
        for (uint32_t h = 0u; h < hit_count; ++h) {
            const uint32_t cm = token_masks[h] & chunk_mask;
            if (cm == 0u) continue;
            const void*  down_ptr = slab_base + static_cast<size_t>(slot_ids[h]) * slot_stride + down_offset;
            const float* mid_h    = mid_all + static_cast<size_t>(h) * M * ffn_dim;

            uint32_t tok_pack = 0u;
            uint32_t n_tok = 0u;
            uint32_t rm = cm;
            while (rm != 0u) {
                const uint32_t t = static_cast<uint32_t>(__ffs(static_cast<int>(rm)) - 1);
                tok_pack |= (t << (8u * n_tok));
                ++n_tok;
                rm &= (rm - 1u);
            }

            Acc4x4 e_acc;
            e_acc.zero();
            eval_t128_mat_m4(down_ptr, mid_h, ffn_dim, tok_pack, n_tok, *s_lut, tile_r, lr, ffn_dim, lane, qfmt, e_acc);

            #pragma unroll 1
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t t  = (tok_pack >> (8u * j)) & 0xFFu;
                const float    wp = hit_weights[h * OFLO_MAILBOX_MAX_BATCH + t];
                const float4   ev = e_acc.get(j);
                final_acc.fma_scaled(t - t_base, wp, ev.x, ev.y, ev.z, ev.w);
            }
        }

        #pragma unroll 1
        for (uint32_t j = 0u; j < chunk_m; ++j) {
            const float4 fv = final_acc.get(j);
            const float s0 = warp32_sum(fv.x), s1 = warp32_sum(fv.y), s2 = warp32_sum(fv.z), s3 = warp32_sum(fv.w);
            if (lane < 4u) {
                const uint32_t out_row = row0 + lane;
                if (out_row < hidden_dim) {
                    const float val = (lane == 0u) ? s0 : ((lane == 1u) ? s1 : ((lane == 2u) ? s2 : s3));
                    out_all[static_cast<size_t>(t_base + j) * hidden_dim + out_row] = val;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor Core Prefill MMA Primitives (sm_120a/sm_121a mma.sync.aligned m16n8k16)
// ZERO tcgen05 / TMEM! Zero float w32[32] stack arrays -> STACK:0 LOCAL:0!
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo, float hi) {
    __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint32_t swiz4(uint32_t row, uint32_t chunk) {
    return chunk ^ ((row >> 1) & 3u);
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
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ float u4_to_f32_fast(uint32_t q) {
    return __fsub_rn(__uint_as_float(0x4B000000u | q), 8388608.0f);
}

__device__ __forceinline__ float i8_to_f32_fast(uint32_t b) {
    return __fsub_rn(__uint_as_float(0x4B000000u | (b ^ 0x80u)), 8388736.0f);
}

__device__ __forceinline__ uint2 deq_q4k_word_bf16x4(uint32_t word, bool hi, float dl, float ml) {
    const uint32_t w = hi ? (word >> 4) : word;
    return make_uint2(
        f32x2_to_bf16x2(fmaf(dl, u4_to_f32_fast(w & 15u), -ml),         fmaf(dl, u4_to_f32_fast((w >> 8) & 15u), -ml)),
        f32x2_to_bf16x2(fmaf(dl, u4_to_f32_fast((w >> 16) & 15u), -ml), fmaf(dl, u4_to_f32_fast((w >> 24) & 15u), -ml)));
}

__device__ __forceinline__ uint2 deq_q8_word_bf16x4(uint32_t w, float d) {
    return make_uint2(
        f32x2_to_bf16x2(d * i8_to_f32_fast(w & 255u),        d * i8_to_f32_fast((w >> 8) & 255u)),
        f32x2_to_bf16x2(d * i8_to_f32_fast((w >> 16) & 255u), d * i8_to_f32_fast(w >> 24)));
}

__device__ __forceinline__ uint2 deq_iq4_word_bf16x4(uint32_t word, bool hi, float dl) {
    const uint32_t w = hi ? (word >> 4) : word;
    return make_uint2(
        f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(w & 15u)),         dl * static_cast<float>(iq4nl_val_prmt((w >> 8) & 15u))),
        f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt((w >> 16) & 15u)), dl * static_cast<float>(iq4nl_val_prmt((w >> 24) & 15u))));
}

__device__ __forceinline__ uint2 deq_mxfp4_word_bf16x4(uint32_t word, bool hi, float dl) {
    const uint32_t w = hi ? (word >> 4) : word;
    return make_uint2(
        f32x2_to_bf16x2(dl * static_cast<float>(mxfp4_val_reg(w & 15u)),         dl * static_cast<float>(mxfp4_val_reg((w >> 8) & 15u))),
        f32x2_to_bf16x2(dl * static_cast<float>(mxfp4_val_reg((w >> 16) & 15u)), dl * static_cast<float>(mxfp4_val_reg((w >> 24) & 15u))));
}

// Fast register-only Tile128 + zero-stack fallback dequantizer into 4 swizzled uint4 BF16 SMEM chunks (32 elems)
__device__ __forceinline__ void dequant_row32_to_bf16_smem(
    const void* __restrict__ w_ptr,
    uint32_t gn, uint32_t n_dim, uint32_t kt, uint32_t k_dim,
    uint16_t qfmt, uint8_t layout,
    uint4 sB_row[4], uint32_t row_idx) {
    if (gn >= n_dim) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        sB_row[swiz4(row_idx, 0u)] = z; sB_row[swiz4(row_idx, 1u)] = z;
        sB_row[swiz4(row_idx, 2u)] = z; sB_row[swiz4(row_idx, 3u)] = z;
        return;
    }

    if (layout == OFLO_LAYOUT_TILE128_SOA) {
        const uint32_t tile_r = gn >> 5, lr = gn & 31u;
        if (qfmt == OFLO_QUANT_IQ3_S) {
            const auto* t = reinterpret_cast<const Tile128IQ3S*>(w_ptr) + static_cast<size_t>(tile_r) * (k_dim >> 8) + (kt >> 3);
            const uint32_t sub = kt & 7u;
            const float d = fp16_bits_to_f32(__ldg(&t->d[lr]));
            const uint8_t sb = __ldg(&t->scales[lr][sub >> 1]);
            const float db = d * static_cast<float>(1u + 2u * ((sub & 1u) ? (sb >> 4) : (sb & 0x0Fu)));
            const uint32_t hb = static_cast<uint32_t>(__ldg(&t->qh[lr][sub]));
            const uint2 qw2 = __ldg(reinterpret_cast<const uint2*>(t->qs[lr] + sub * 8u));
            const uint32_t sw = __ldg(reinterpret_cast<const uint32_t*>(t->signs[lr] + sub * 4u));
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint32_t qw = (l < 2u) ? qw2.x : qw2.y;
                const uint32_t sh = (l & 1u) * 16u;
                const uint32_t g1 = __ldg(&k_iq3s_grid[((qw >> sh) & 0xFFu)        | ((hb << (8u - 2u * l)) & 256u)]);
                const uint32_t g2 = __ldg(&k_iq3s_grid[((qw >> (sh + 8u)) & 0xFFu) | ((hb << (7u - 2u * l)) & 256u)]);
                const uint32_t sgn = (sw >> (8u * l)) & 0xFFu;
                sB_row[swiz4(row_idx, l)] = make_uint4(
                    f32x2_to_bf16x2(db * static_cast<float>((g1 >> 0)  & 255u) * ((sgn & 0x01u) ? -1.f : 1.f),
                                    db * static_cast<float>((g1 >> 8)  & 255u) * ((sgn & 0x02u) ? -1.f : 1.f)),
                    f32x2_to_bf16x2(db * static_cast<float>((g1 >> 16) & 255u) * ((sgn & 0x04u) ? -1.f : 1.f),
                                    db * static_cast<float>((g1 >> 24) & 255u) * ((sgn & 0x08u) ? -1.f : 1.f)),
                    f32x2_to_bf16x2(db * static_cast<float>((g2 >> 0)  & 255u) * ((sgn & 0x10u) ? -1.f : 1.f),
                                    db * static_cast<float>((g2 >> 8)  & 255u) * ((sgn & 0x20u) ? -1.f : 1.f)),
                    f32x2_to_bf16x2(db * static_cast<float>((g2 >> 16) & 255u) * ((sgn & 0x40u) ? -1.f : 1.f),
                                    db * static_cast<float>((g2 >> 24) & 255u) * ((sgn & 0x80u) ? -1.f : 1.f)));
            }
            return;
        }
        if (qfmt == OFLO_QUANT_IQ4_XS) {
            const auto* t = reinterpret_cast<const Tile128IQ4XS*>(w_ptr) + static_cast<size_t>(tile_r) * (k_dim >> 8) + (kt >> 3);
            const uint32_t sub = kt & 7u;
            const float d = fp16_bits_to_f32(__ldg(&t->d[lr]));
            const uint16_t sh = __ldg(&t->scales_h[lr]);
            const uint8_t sl = __ldg(&t->scales_l[lr][sub >> 1]);
            const float dl = d * static_cast<float>(static_cast<int32_t>(((sl >> (4u * (sub & 1u))) & 15u) | (((sh >> (2u * sub)) & 3u) << 4)) - 32);
            const uint4 qv = ldg_nc_u128(t->qs[lr] + sub * 16u);
            const uint2 lo0 = deq_iq4_word_bf16x4(qv.x, false, dl), lo1 = deq_iq4_word_bf16x4(qv.y, false, dl);
            const uint2 lo2 = deq_iq4_word_bf16x4(qv.z, false, dl), lo3 = deq_iq4_word_bf16x4(qv.w, false, dl);
            const uint2 hi0 = deq_iq4_word_bf16x4(qv.x, true,  dl), hi1 = deq_iq4_word_bf16x4(qv.y, true,  dl);
            const uint2 hi2 = deq_iq4_word_bf16x4(qv.z, true,  dl), hi3 = deq_iq4_word_bf16x4(qv.w, true,  dl);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(lo2.x, lo2.y, lo3.x, lo3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(hi2.x, hi2.y, hi3.x, hi3.y);
            return;
        }
        if (qfmt == OFLO_QUANT_Q4_K) {
            const auto* t = reinterpret_cast<const Tile128Q4K*>(w_ptr) + static_cast<size_t>(tile_r) * (k_dim >> 8) + (kt >> 3);
            const uint32_t sub = kt & 7u;
            uint8_t sc, m; get_scale_min_k4(static_cast<int>(sub), t->scales[lr], sc, m);
            const float dl = fp16_bits_to_f32(__ldg(&t->d[lr])) * static_cast<float>(sc);
            const float ml = fp16_bits_to_f32(__ldg(&t->dmin[lr])) * static_cast<float>(m);
            const uint4 qv0 = ldg_nc_u128(t->qs[lr] + (sub >> 1) * 32u);
            const uint4 qv1 = ldg_nc_u128(t->qs[lr] + (sub >> 1) * 32u + 16u);
            const bool hi = (sub & 1u) != 0u;
            const uint2 p0 = deq_q4k_word_bf16x4(qv0.x, hi, dl, ml), p1 = deq_q4k_word_bf16x4(qv0.y, hi, dl, ml);
            const uint2 p2 = deq_q4k_word_bf16x4(qv0.z, hi, dl, ml), p3 = deq_q4k_word_bf16x4(qv0.w, hi, dl, ml);
            const uint2 p4 = deq_q4k_word_bf16x4(qv1.x, hi, dl, ml), p5 = deq_q4k_word_bf16x4(qv1.y, hi, dl, ml);
            const uint2 p6 = deq_q4k_word_bf16x4(qv1.z, hi, dl, ml), p7 = deq_q4k_word_bf16x4(qv1.w, hi, dl, ml);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(p2.x, p2.y, p3.x, p3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(p4.x, p4.y, p5.x, p5.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(p6.x, p6.y, p7.x, p7.y);
            return;
        }
        if (qfmt == OFLO_QUANT_Q8_0) {
            const auto* t = reinterpret_cast<const Tile128Q8_0*>(w_ptr) + static_cast<size_t>(tile_r) * (k_dim >> 7) + (kt >> 2);
            const uint32_t sub = kt & 3u;
            const float d = fp16_bits_to_f32(__ldg(&t->d[lr][sub]));
            const uint4 qv0 = ldg_nc_u128(t->qs[lr] + sub * 32u);
            const uint4 qv1 = ldg_nc_u128(t->qs[lr] + sub * 32u + 16u);
            const uint2 p0 = deq_q8_word_bf16x4(qv0.x, d), p1 = deq_q8_word_bf16x4(qv0.y, d);
            const uint2 p2 = deq_q8_word_bf16x4(qv0.z, d), p3 = deq_q8_word_bf16x4(qv0.w, d);
            const uint2 p4 = deq_q8_word_bf16x4(qv1.x, d), p5 = deq_q8_word_bf16x4(qv1.y, d);
            const uint2 p6 = deq_q8_word_bf16x4(qv1.z, d), p7 = deq_q8_word_bf16x4(qv1.w, d);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(p2.x, p2.y, p3.x, p3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(p4.x, p4.y, p5.x, p5.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(p6.x, p6.y, p7.x, p7.y);
            return;
        }
        if (qfmt == OFLO_QUANT_IQ4_NL) {
            const auto* t = reinterpret_cast<const Tile128IQ4NL*>(w_ptr) + static_cast<size_t>(tile_r) * (k_dim >> 7) + (kt >> 2);
            const uint32_t sub = kt & 3u;
            const float dl = fp16_bits_to_f32(__ldg(&t->d[lr][sub]));
            const uint4 qv = ldg_nc_u128(t->qs[lr] + sub * 16u);
            const uint2 lo0 = deq_iq4_word_bf16x4(qv.x, false, dl), lo1 = deq_iq4_word_bf16x4(qv.y, false, dl);
            const uint2 lo2 = deq_iq4_word_bf16x4(qv.z, false, dl), lo3 = deq_iq4_word_bf16x4(qv.w, false, dl);
            const uint2 hi0 = deq_iq4_word_bf16x4(qv.x, true,  dl), hi1 = deq_iq4_word_bf16x4(qv.y, true,  dl);
            const uint2 hi2 = deq_iq4_word_bf16x4(qv.z, true,  dl), hi3 = deq_iq4_word_bf16x4(qv.w, true,  dl);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(lo2.x, lo2.y, lo3.x, lo3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(hi2.x, hi2.y, hi3.x, hi3.y);
            return;
        }
        if (qfmt == OFLO_QUANT_MXFP4) {
            const auto* t = reinterpret_cast<const Tile128Mxfp4*>(w_ptr) + static_cast<size_t>(tile_r) * (k_dim >> 7) + (kt >> 2);
            const uint32_t sub = kt & 3u;
            const float dl = e8m0_to_fp32_half(__ldg(&t->e[lr][sub]));
            const uint4 qv = ldg_nc_u128(t->qs[lr] + sub * 16u);
            const uint2 lo0 = deq_mxfp4_word_bf16x4(qv.x, false, dl), lo1 = deq_mxfp4_word_bf16x4(qv.y, false, dl);
            const uint2 lo2 = deq_mxfp4_word_bf16x4(qv.z, false, dl), lo3 = deq_mxfp4_word_bf16x4(qv.w, false, dl);
            const uint2 hi0 = deq_mxfp4_word_bf16x4(qv.x, true,  dl), hi1 = deq_mxfp4_word_bf16x4(qv.y, true,  dl);
            const uint2 hi2 = deq_mxfp4_word_bf16x4(qv.z, true,  dl), hi3 = deq_mxfp4_word_bf16x4(qv.w, true,  dl);
            sB_row[swiz4(row_idx, 0u)] = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
            sB_row[swiz4(row_idx, 1u)] = make_uint4(lo2.x, lo2.y, lo3.x, lo3.y);
            sB_row[swiz4(row_idx, 2u)] = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
            sB_row[swiz4(row_idx, 3u)] = make_uint4(hi2.x, hi2.y, hi3.x, hi3.y);
            return;
        }
    }

    // Zero-stack streaming fallback directly into swizzled BF16 SMEM (covers all 18 quants & Raw GGUF!)
    uint16_t* sB_u16 = reinterpret_cast<uint16_t*>(sB_row);
    eval_sub32_generic(w_ptr, gn, kt, k_dim, qfmt, layout,
        [&](uint32_t j, float wv) {
            const uint32_t chunk = j >> 3;
            const uint32_t elem  = j & 7u;
            sB_u16[swiz4(row_idx, chunk) * 8u + elem] = f32_to_bf16_bits(wv);
        });
}

} // namespace

// ===========================================================================
// 1. DROP-IN HIGH-BANDWIDTH GROUPED FUSED GATE + UP + SwiGLU (M = 1..8)
//    Grid: (ceil(ffn_dim / 16), max(max_hits, 1), 1), Block: (128, 1, 1)
//    - 32 lanes along K, 4 rows/warp, 8x x-vector reuse across gate + up!
//    - `__launch_bounds__(128, 4)` (128 regs/thr -> 4 CTAs/SM = 16 warps/SM,
//      strictly `STACK:0 LOCAL:0`, `STL=0 LDL=0` across M=1, M=2..8 & Raw!).
// ===========================================================================
extern "C" __global__ __launch_bounds__(128, 4) void oflo_moe_grouped_gate_up_swiglu_sm120(
    OfloMoeExpertDesc desc) {
    const uint32_t h = blockIdx.y;
    const uint32_t hit_count = (desc.hit_count_ptr != 0u)
        ? *reinterpret_cast<const uint32_t*>(desc.hit_count_ptr)
        : desc.max_hits;
    if (h >= hit_count || desc.ffn_dim == 0u || desc.hidden_dim == 0u) return;

    const uint32_t M = min(desc.batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    if (M == 0u) return;
    const uint32_t valid_m_bits = (M >= 32u) ? 0xFFFFFFFFu : ((1u << M) - 1u);
    const uint32_t tmask = reinterpret_cast<const uint32_t*>(desc.hit_token_masks_ptr)[h] & valid_m_bits;
    if (tmask == 0u) return;

    __shared__ MoeSmemLut        s_lut;
    __shared__ OfloMoeExpertDesc s_desc;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t row0     = (blockIdx.x * (blockDim.x >> 5) + warp_id) << 2;

    const bool use_fast_t128 =
        (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA) &&
        is_fast_t128_quant(desc.gate_up_quant, desc.hidden_dim);

    // Stage `s_desc` (128B) + optional `s_lut` with ONE shared barrier (0 extra barriers!)
    init_moe_smem_lut_and_desc_128t(s_lut, s_desc, desc, desc.gate_up_quant, use_fast_t128, tid);

    if (use_fast_t128) {
        if (row0 >= desc.ffn_dim) return;

        if (__popc(tmask) == 1) {
            const uint32_t slot      = reinterpret_cast<const uint32_t*>(desc.hit_slot_ids_ptr)[h];
            const uint8_t* slab_base = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr)
                                     + static_cast<size_t>(slot) * desc.expert_slot_stride;
            const void*    gate_ptr  = slab_base + desc.gate_offset;
            const void*    up_ptr    = slab_base + desc.up_offset;
            const uint32_t tok       = static_cast<uint32_t>(__ffs(static_cast<int>(tmask)) - 1);
            const float*   xf        = reinterpret_cast<const float*>(desc.x_ptr) + static_cast<size_t>(tok) * desc.hidden_dim;
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
            float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
            eval_t128_pair_m1<true>(gate_ptr, up_ptr, xf, xf, s_lut,
                                    row0 >> 5, row0 & 31u, desc.hidden_dim, lane, desc.gate_up_quant,
                                    g0, g1, g2, g3, u0, u1, u2, u3);
            g0 = warp32_sum(g0); g1 = warp32_sum(g1); g2 = warp32_sum(g2); g3 = warp32_sum(g3);
            u0 = warp32_sum(u0); u1 = warp32_sum(u1); u2 = warp32_sum(u2); u3 = warp32_sum(u3);
            if (lane < 4u) {
                const uint32_t out_row = row0 + lane;
                if (out_row < desc.ffn_dim) {
                    const float g = (lane == 0u) ? g0 : ((lane == 1u) ? g1 : ((lane == 2u) ? g2 : g3));
                    const float u = (lane == 0u) ? u0 : ((lane == 1u) ? u1 : ((lane == 2u) ? u2 : u3));
                    reinterpret_cast<float*>(desc.scratch_mid_ptr)[(static_cast<size_t>(h) * M + tok) * desc.ffn_dim + out_row] = silu_mul(g, u);
                }
            }
            return;
        }

        // Pure 5-arg tail-call into multi-token (2..8 active tokens) Tile128 helper
        moe_gu_t128_batch_sm120(&s_desc, &s_lut, h, tmask, row0);
        return;
    }

    // Pure 4-arg tail-call into Raw GGUF / rare format compact streaming fallback
    moe_gu_generic_fallback_sm120(&s_desc, h, tmask, row0 + (lane >> 3));
}

// ===========================================================================
// 2. DROP-IN HIGH-BANDWIDTH GROUPED DOWN + CANONICAL ASCENDING FP32 ACCUM
//    Grid: (ceil(hidden_dim / 16), 1, 1), Block: (128, 1, 1)
//    - 2-expert `(ha, hb)` software-pipelined pairing on M=1 doubles DRAM MLP
//      while preserving 100% strict canonical ascending `h = 0..hit_count-1`
//      FP32 `fmaf` order (zero atomics!).
//    - `__launch_bounds__(128, 4)` (128 regs/thr -> 4 CTAs/SM = 16 warps/SM,
//      strictly `STACK:0 LOCAL:0`, `STL=0 LDL=0`).
// ===========================================================================
extern "C" __global__ __launch_bounds__(128, 4) void oflo_moe_grouped_down_canonical_sm120(
    OfloMoeExpertDesc desc) {
    if (desc.hidden_dim == 0u || desc.ffn_dim == 0u) return;
    const uint32_t M = min(desc.batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    if (M == 0u) return;

    __shared__ MoeSmemLut        s_lut;
    __shared__ OfloMoeExpertDesc s_desc;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t row0     = (blockIdx.x * (blockDim.x >> 5) + warp_id) << 2;

    const uint32_t hit_count = (desc.hit_count_ptr != 0u)
        ? *reinterpret_cast<const uint32_t*>(desc.hit_count_ptr)
        : desc.max_hits;

    const bool use_fast_t128 =
        (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA) &&
        is_fast_t128_quant(desc.down_quant, desc.ffn_dim);

    // Stage `s_desc` (128B) + optional `s_lut` with ONE shared barrier (0 extra barriers!)
    init_moe_smem_lut_and_desc_128t(s_lut, s_desc, desc, desc.down_quant, use_fast_t128, tid);

    if (use_fast_t128) {
        if (row0 >= desc.hidden_dim) return;

        if (M == 1u) {
            const uint8_t*  slab_base   = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr);
            const uint32_t* slot_ids    = reinterpret_cast<const uint32_t*>(desc.hit_slot_ids_ptr);
            const uint32_t* token_masks = reinterpret_cast<const uint32_t*>(desc.hit_token_masks_ptr);
            const float*    hit_weights = reinterpret_cast<const float*>(desc.hit_weights_ptr);
            const float*    mid_all     = reinterpret_cast<const float*>(desc.scratch_mid_ptr);
            float*          out_all     = reinterpret_cast<float*>(desc.out_ptr);
            const uint32_t  tile_r      = row0 >> 5;
            const uint32_t  lr          = row0 & 31u;
            float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;

            // Strict canonical ascending expert_id order with 2-expert `(ha, hb)` MLP pairing!
            uint32_t h = 0u;
            while (h < hit_count) {
                while (h < hit_count && (token_masks[h] & 1u) == 0u) ++h;
                if (h >= hit_count) break;
                const uint32_t ha = h++;
                while (h < hit_count && (token_masks[h] & 1u) == 0u) ++h;

                if (h < hit_count) {
                    const uint32_t hb = h++;
                    const void*  down_a = slab_base + static_cast<size_t>(slot_ids[ha]) * desc.expert_slot_stride + desc.down_offset;
                    const void*  down_b = slab_base + static_cast<size_t>(slot_ids[hb]) * desc.expert_slot_stride + desc.down_offset;
                    const float* mid_a  = mid_all + static_cast<size_t>(ha) * desc.ffn_dim;
                    const float* mid_b  = mid_all + static_cast<size_t>(hb) * desc.ffn_dim;
                    const float  wp_a   = hit_weights[ha * OFLO_MAILBOX_MAX_BATCH];
                    const float  wp_b   = hit_weights[hb * OFLO_MAILBOX_MAX_BATCH];

                    float ea0 = 0.f, ea1 = 0.f, ea2 = 0.f, ea3 = 0.f;
                    float eb0 = 0.f, eb1 = 0.f, eb2 = 0.f, eb3 = 0.f;
                    eval_t128_pair_m1<false>(down_a, down_b, mid_a, mid_b, s_lut,
                                             tile_r, lr, desc.ffn_dim, lane, desc.down_quant,
                                             ea0, ea1, ea2, ea3, eb0, eb1, eb2, eb3);
                    // Canonical ascending accumulation: ha strictly before hb!
                    f0 = fmaf(wp_a, ea0, f0); f1 = fmaf(wp_a, ea1, f1); f2 = fmaf(wp_a, ea2, f2); f3 = fmaf(wp_a, ea3, f3);
                    f0 = fmaf(wp_b, eb0, f0); f1 = fmaf(wp_b, eb1, f1); f2 = fmaf(wp_b, eb2, f2); f3 = fmaf(wp_b, eb3, f3);
                } else {
                    const float  wp_a = hit_weights[ha * OFLO_MAILBOX_MAX_BATCH];
                    const float4 ea   = moe_dn_t128_single_sm120(&s_desc, &s_lut, ha, row0);
                    f0 = fmaf(wp_a, ea.x, f0); f1 = fmaf(wp_a, ea.y, f1); f2 = fmaf(wp_a, ea.z, f2); f3 = fmaf(wp_a, ea.w, f3);
                }
            }

            f0 = warp32_sum(f0); f1 = warp32_sum(f1); f2 = warp32_sum(f2); f3 = warp32_sum(f3);
            if (lane < 4u) {
                const uint32_t out_row = row0 + lane;
                if (out_row < desc.hidden_dim) {
                    out_all[out_row] = (lane == 0u) ? f0 : ((lane == 1u) ? f1 : ((lane == 2u) ? f2 : f3));
                }
            }
            return;
        }

        // Pure 4-arg tail-call into multi-token (M in 2..8) canonical ascending helper
        moe_dn_t128_batch_sm120(&s_desc, &s_lut, hit_count, row0);
        return;
    }

    // Pure 3-arg tail-call into Raw GGUF / rare format compact streaming fallback
    moe_dn_generic_fallback_sm120(&s_desc, hit_count, row0 + (lane >> 3));
}

// ===========================================================================
// 3. ADDITIVE SINGLE-LAUNCH ZERO-GLOBAL-MID SMEM-FUSED EXPERT KERNEL
//    Computes `gate + up + SiLU -> s_mid[ffn_dim] (SMEM!) -> down (LDS.128!)`
//    in ONE CTA per hit expert (`ffn_dim <= 2048`), reading `x` ONCE and NEVER
//    writing or reading global `scratch_mid`!
//    - If `expert_partials_out == nullptr` and `hit_count == 1`: writes directly
//      to `desc.out_ptr` (single-launch complete FFN!).
//    - Otherwise writes weighted per-expert output to `expert_partials_out`
//      (`[(h * M + t) * hidden_dim + d]`) for deterministic canonical reduction.
//    Grid: (max(max_hits, 1), 1, 1), Block: (128, 1, 1)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128, 4) void oflo_moe_grouped_fused_smem_expert_sm120(
    OfloMoeExpertDesc desc,
    float* __restrict__ expert_partials_out) {
    const uint32_t h = blockIdx.x;
    const uint32_t hit_count = (desc.hit_count_ptr != 0u)
        ? *reinterpret_cast<const uint32_t*>(desc.hit_count_ptr)
        : desc.max_hits;
    if (h >= hit_count || desc.ffn_dim == 0u || desc.hidden_dim == 0u || desc.ffn_dim > 2048u) return;

    const uint32_t M = min(desc.batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    if (M == 0u) return;
    const uint32_t valid_m_bits = (M >= 32u) ? 0xFFFFFFFFu : ((1u << M) - 1u);
    const uint32_t tmask = reinterpret_cast<const uint32_t*>(desc.hit_token_masks_ptr)[h] & valid_m_bits;
    if (tmask == 0u) return;

    __shared__ MoeSmemLut s_lut;
    __shared__ float alignas(16) s_mid[2048]; // 8 KiB 16B-aligned SMEM (`LDS.128`, 0 global mid I/O!)

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t slot     = reinterpret_cast<const uint32_t*>(desc.hit_slot_ids_ptr)[h];
    const uint8_t* slab     = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr)
                            + static_cast<size_t>(slot) * desc.expert_slot_stride;
    const void*    gate_ptr = slab + desc.gate_offset;
    const void*    up_ptr   = slab + desc.up_offset;
    const void*    down_ptr = slab + desc.down_offset;
    const float*   x_all    = reinterpret_cast<const float*>(desc.x_ptr);
    const float*   hit_wts  = reinterpret_cast<const float*>(desc.hit_weights_ptr);
    float*         out_base = (expert_partials_out != nullptr)
                            ? expert_partials_out
                            : reinterpret_cast<float*>(desc.out_ptr);

    const bool fast_gu = (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA) &&
                         is_fast_t128_quant(desc.gate_up_quant, desc.hidden_dim);
    const bool fast_dn = (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA) &&
                         is_fast_t128_quant(desc.down_quant, desc.ffn_dim);
    if (!fast_gu || !fast_dn) return;

    const bool same_lut_q = (desc.gate_up_quant == desc.down_quant);
    if (same_lut_q) {
        init_moe_smem_lut_128t(s_lut, desc.gate_up_quant, tid);
    }

    uint32_t rem = tmask;
    while (rem != 0u) {
        const uint32_t tok = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
        rem &= (rem - 1u);

        if (!same_lut_q) init_moe_smem_lut_128t(s_lut, desc.gate_up_quant, tid);

        // Phase A: Gate + Up + SiLU directly into SMEM `s_mid[0..ffn_dim-1]`
        const float* xf = x_all + static_cast<size_t>(tok) * desc.hidden_dim;
        for (uint32_t row0 = warp_id * 4u; row0 < desc.ffn_dim; row0 += 16u) {
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
            float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
            eval_t128_pair_m1<true>(gate_ptr, up_ptr, xf, xf, s_lut,
                                    row0 >> 5, row0 & 31u, desc.hidden_dim, lane, desc.gate_up_quant,
                                    g0, g1, g2, g3, u0, u1, u2, u3);
            g0 = warp32_sum(g0); g1 = warp32_sum(g1); g2 = warp32_sum(g2); g3 = warp32_sum(g3);
            u0 = warp32_sum(u0); u1 = warp32_sum(u1); u2 = warp32_sum(u2); u3 = warp32_sum(u3);
            if (lane < 4u) {
                const uint32_t r = row0 + lane;
                if (r < desc.ffn_dim) {
                    const float g = (lane == 0u) ? g0 : ((lane == 1u) ? g1 : ((lane == 2u) ? g2 : g3));
                    const float u = (lane == 0u) ? u0 : ((lane == 1u) ? u1 : ((lane == 2u) ? u2 : u3));
                    s_mid[r] = silu_mul(g, u);
                }
            }
        }
        __syncthreads();

        if (!same_lut_q) init_moe_smem_lut_128t(s_lut, desc.down_quant, tid);

        // Phase B: Down projection reading `s_mid` directly via `LDS.128` (`SharedX = true`!)
        const float wp = hit_wts[h * OFLO_MAILBOX_MAX_BATCH + tok];
        float* dst_row = (expert_partials_out != nullptr)
                       ? (out_base + (static_cast<size_t>(h) * M + tok) * desc.hidden_dim)
                       : (out_base + static_cast<size_t>(tok) * desc.hidden_dim);

        for (uint32_t row0 = warp_id * 4u; row0 < desc.hidden_dim; row0 += 16u) {
            float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
            eval_t128_mat_m1_u2<true>(down_ptr, s_mid, s_lut,
                                      row0 >> 5, row0 & 31u, desc.ffn_dim, lane, desc.down_quant,
                                      e0, e1, e2, e3);
            e0 = warp32_sum(e0); e1 = warp32_sum(e1); e2 = warp32_sum(e2); e3 = warp32_sum(e3);
            if (lane < 4u) {
                const uint32_t r = row0 + lane;
                if (r < desc.hidden_dim) {
                    const float v = (lane == 0u) ? e0 : ((lane == 1u) ? e1 : ((lane == 2u) ? e2 : e3));
                    dst_row[r] = wp * v;
                }
            }
        }
        __syncthreads();
    }
}

// ===========================================================================
// 4. ADDITIVE M >= 16 GROUPED TENSOR CORE PREFILL: FUSED GATE + UP + SwiGLU
//    Uses sm_120a/sm_121a `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//    with ZERO tcgen05/TMEM, ZERO global gate/up temp buffers, 12 KiB XOR-swizzled
//    SMEM (`sA` gathered ONCE and reused across both `gate` and `up` MMAs!).
//    Grid: (ceil(ffn_dim / 64), max_m_tiles_64, num_experts), Block: (128, 1, 1)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128, 2) void oflo_moe_grouped_prefill_gate_up_swiglu_mma_sm120(
    const void*     __restrict__ expert_slabs_base,
    uint64_t                     expert_slot_stride,
    uint64_t                     gate_offset,
    uint64_t                     up_offset,
    const float*    __restrict__ x_tokens,
    const uint32_t* __restrict__ hit_slot_ids,
    const uint32_t* __restrict__ expert_token_offsets,
    const uint32_t* __restrict__ token_indices,
    float*          __restrict__ mid_out,
    uint32_t                     num_experts,
    uint32_t                     hidden_dim,
    uint32_t                     ffn_dim,
    uint16_t                     gate_up_quant,
    uint8_t                      weight_layout) {
    const uint32_t e = blockIdx.z;
    if (e >= num_experts) return;

    const uint32_t tok_start = expert_token_offsets[e];
    const uint32_t tok_end   = expert_token_offsets[e + 1u];
    const uint32_t m_e       = tok_end - tok_start;
    const uint32_t tile_m    = blockIdx.y * 64u;
    const uint32_t tile_n    = blockIdx.x * 64u;
    if (tile_m >= m_e || tile_n >= ffn_dim) return;

    const uint32_t slot = hit_slot_ids[e];
    const uint8_t* slab = reinterpret_cast<const uint8_t*>(expert_slabs_base)
                        + static_cast<size_t>(slot) * expert_slot_stride;
    const void* gate_ptr = slab + gate_offset;
    const void* up_ptr   = slab + up_offset;

    __shared__ uint4 sA[64][4];  // 4,096 B: 64 x 32 BF16 (gathered ONCE!)
    __shared__ uint4 sBg[64][4]; // 4,096 B: 64 x 32 BF16 gate
    __shared__ uint4 sBu[64][4]; // 4,096 B: 64 x 32 BF16 up

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t warp_m  = (warp_id >> 1) * 32u;
    const uint32_t warp_n  = (warp_id & 1u) * 32u;

    float acc_g[2][4][4];
    float acc_u[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            acc_g[im][in][0] = 0.f; acc_g[im][in][1] = 0.f; acc_g[im][in][2] = 0.f; acc_g[im][in][3] = 0.f;
            acc_u[im][in][0] = 0.f; acc_u[im][in][1] = 0.f; acc_u[im][in][2] = 0.f; acc_u[im][in][3] = 0.f;
        }
    }

    const uint32_t a_row0 = tid >> 2;
    const uint32_t a_row1 = a_row0 + 32u;
    const uint32_t a_ch   = tid & 3u;
    const bool a_ok0 = (tile_m + a_row0 < m_e);
    const bool a_ok1 = (tile_m + a_row1 < m_e);
    const float* x_row0 = a_ok0 ? (x_tokens + static_cast<size_t>(token_indices[tok_start + tile_m + a_row0]) * hidden_dim) : nullptr;
    const float* x_row1 = a_ok1 ? (x_tokens + static_cast<size_t>(token_indices[tok_start + tile_m + a_row1]) * hidden_dim) : nullptr;

    const uint32_t b_is_up = tid >> 6;
    const uint32_t b_row   = tid & 63u;
    const uint32_t gn      = tile_n + b_row;
    const uint32_t n_kt    = hidden_dim >> 5;

    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t k_off = kt * 32u + a_ch * 8u;
        if (a_ok0) {
            const float4 v0 = ldg_nc_f4(x_row0 + k_off), v1 = ldg_nc_f4(x_row0 + k_off + 4u);
            sA[a_row0][swiz4(a_row0, a_ch)] = make_uint4(
                f32x2_to_bf16x2(v0.x, v0.y), f32x2_to_bf16x2(v0.z, v0.w),
                f32x2_to_bf16x2(v1.x, v1.y), f32x2_to_bf16x2(v1.z, v1.w));
        } else {
            sA[a_row0][swiz4(a_row0, a_ch)] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (a_ok1) {
            const float4 v0 = ldg_nc_f4(x_row1 + k_off), v1 = ldg_nc_f4(x_row1 + k_off + 4u);
            sA[a_row1][swiz4(a_row1, a_ch)] = make_uint4(
                f32x2_to_bf16x2(v0.x, v0.y), f32x2_to_bf16x2(v0.z, v0.w),
                f32x2_to_bf16x2(v1.x, v1.y), f32x2_to_bf16x2(v1.z, v1.w));
        } else {
            sA[a_row1][swiz4(a_row1, a_ch)] = make_uint4(0u, 0u, 0u, 0u);
        }

        if (b_is_up == 0u) {
            dequant_row32_to_bf16_smem(gate_ptr, gn, ffn_dim, kt, hidden_dim, gate_up_quant, weight_layout, sBg[b_row], b_row);
        } else {
            dequant_row32_to_bf16_smem(up_ptr,   gn, ffn_dim, kt, hidden_dim, gate_up_quant, weight_layout, sBu[b_row], b_row);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t c_base = 0u; c_base < 4u; c_base += 2u) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint32_t r = warp_m + static_cast<uint32_t>(im) * 16u + (lane & 15u);
                const uint32_t c = swiz4(r, c_base + ((lane >> 4) & 1u));
                ldmatrix_x4(&sA[r][c], a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3]);
            }

            uint32_t bg[4][2];
            #pragma unroll
            for (int ip = 0; ip < 2; ++ip) {
                const uint32_t nr = warp_n + static_cast<uint32_t>(ip * 16u) + (((lane >> 4) & 1u) * 8u) + (lane & 7u);
                const uint32_t c  = swiz4(nr, c_base + ((lane >> 3) & 1u));
                ldmatrix_x4(&sBg[nr][c], bg[ip * 2 + 0][0], bg[ip * 2 + 0][1], bg[ip * 2 + 1][0], bg[ip * 2 + 1][1]);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    mma_m16n8k16_bf16_f32(
                        acc_g[im][in][0], acc_g[im][in][1], acc_g[im][in][2], acc_g[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        bg[in][0], bg[in][1],
                        acc_g[im][in][0], acc_g[im][in][1], acc_g[im][in][2], acc_g[im][in][3]);
                }
            }

            uint32_t bu[4][2];
            #pragma unroll
            for (int ip = 0; ip < 2; ++ip) {
                const uint32_t nr = warp_n + static_cast<uint32_t>(ip * 16u) + (((lane >> 4) & 1u) * 8u) + (lane & 7u);
                const uint32_t c  = swiz4(nr, c_base + ((lane >> 3) & 1u));
                ldmatrix_x4(&sBu[nr][c], bu[ip * 2 + 0][0], bu[ip * 2 + 0][1], bu[ip * 2 + 1][0], bu[ip * 2 + 1][1]);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    mma_m16n8k16_bf16_f32(
                        acc_u[im][in][0], acc_u[im][in][1], acc_u[im][in][2], acc_u[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        bu[in][0], bu[in][1],
                        acc_u[im][in][0], acc_u[im][in][1], acc_u[im][in][2], acc_u[im][in][3]);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t gid  = lane >> 2;
    const uint32_t tgrp = lane & 3u;
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t lm0 = tile_m + warp_m + static_cast<uint32_t>(im) * 16u + gid;
        const uint32_t lm1 = lm0 + 8u;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const uint32_t c0 = tile_n + warp_n + static_cast<uint32_t>(in) * 8u + tgrp * 2u;
            const uint32_t c1 = c0 + 1u;
            if (lm0 < m_e) {
                const size_t base = static_cast<size_t>(tok_start + lm0) * ffn_dim;
                if (c0 < ffn_dim) mid_out[base + c0] = silu_mul(acc_g[im][in][0], acc_u[im][in][0]);
                if (c1 < ffn_dim) mid_out[base + c1] = silu_mul(acc_g[im][in][1], acc_u[im][in][1]);
            }
            if (lm1 < m_e) {
                const size_t base = static_cast<size_t>(tok_start + lm1) * ffn_dim;
                if (c0 < ffn_dim) mid_out[base + c0] = silu_mul(acc_g[im][in][2], acc_u[im][in][2]);
                if (c1 < ffn_dim) mid_out[base + c1] = silu_mul(acc_g[im][in][3], acc_u[im][in][3]);
            }
        }
    }
}

// ===========================================================================
// 5. ADDITIVE M >= 16 GROUPED TENSOR CORE PREFILL: DOWN PROJECTION (WEIGHTED)
//    `BM = 64, BN = 128, BK = 32`, 128 threads (4 warps), 12 KiB XOR-swizzled SMEM.
//    Writes router-weighted partials `expert_partials_out[assign_idx, d]` with 0 atomics
//    for deterministic canonical ascending `expert_id` reduction!
//    Grid: (ceil(hidden_dim / 128), max_m_tiles_64, num_experts), Block: (128, 1, 1)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128, 2) void oflo_moe_grouped_prefill_down_canonical_mma_sm120(
    const void*     __restrict__ expert_slabs_base,
    uint64_t                     expert_slot_stride,
    uint64_t                     down_offset,
    const float*    __restrict__ mid_in,
    const uint32_t* __restrict__ hit_slot_ids,
    const uint32_t* __restrict__ expert_token_offsets,
    const float*    __restrict__ token_weights,
    float*          __restrict__ expert_partials_out,
    uint32_t                     num_experts,
    uint32_t                     hidden_dim,
    uint32_t                     ffn_dim,
    uint16_t                     down_quant,
    uint8_t                      weight_layout) {
    const uint32_t e = blockIdx.z;
    if (e >= num_experts) return;

    const uint32_t tok_start = expert_token_offsets[e];
    const uint32_t tok_end   = expert_token_offsets[e + 1u];
    const uint32_t m_e       = tok_end - tok_start;
    const uint32_t tile_m    = blockIdx.y * 64u;
    const uint32_t tile_n    = blockIdx.x * 128u;
    if (tile_m >= m_e || tile_n >= hidden_dim) return;

    const uint32_t slot = hit_slot_ids[e];
    const void* down_ptr = reinterpret_cast<const uint8_t*>(expert_slabs_base)
                         + static_cast<size_t>(slot) * expert_slot_stride + down_offset;

    __shared__ uint4 sA[64][4];
    __shared__ uint4 sB[128][4];

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t warp_m  = (warp_id >> 1) * 32u;
    const uint32_t warp_n  = (warp_id & 1u) * 64u;

    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            acc[im][in][0] = 0.f; acc[im][in][1] = 0.f; acc[im][in][2] = 0.f; acc[im][in][3] = 0.f;
        }
    }

    const uint32_t a_row0 = tid >> 2;
    const uint32_t a_row1 = a_row0 + 32u;
    const uint32_t a_ch   = tid & 3u;
    const bool a_ok0 = (tile_m + a_row0 < m_e);
    const bool a_ok1 = (tile_m + a_row1 < m_e);
    const float* m_row0 = a_ok0 ? (mid_in + static_cast<size_t>(tok_start + tile_m + a_row0) * ffn_dim) : nullptr;
    const float* m_row1 = a_ok1 ? (mid_in + static_cast<size_t>(tok_start + tile_m + a_row1) * ffn_dim) : nullptr;
    const uint32_t gn   = tile_n + tid;
    const uint32_t n_kt = ffn_dim >> 5;

    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t k_off = kt * 32u + a_ch * 8u;
        if (a_ok0) {
            const float4 v0 = ldg_nc_f4(m_row0 + k_off), v1 = ldg_nc_f4(m_row0 + k_off + 4u);
            sA[a_row0][swiz4(a_row0, a_ch)] = make_uint4(
                f32x2_to_bf16x2(v0.x, v0.y), f32x2_to_bf16x2(v0.z, v0.w),
                f32x2_to_bf16x2(v1.x, v1.y), f32x2_to_bf16x2(v1.z, v1.w));
        } else {
            sA[a_row0][swiz4(a_row0, a_ch)] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (a_ok1) {
            const float4 v0 = ldg_nc_f4(m_row1 + k_off), v1 = ldg_nc_f4(m_row1 + k_off + 4u);
            sA[a_row1][swiz4(a_row1, a_ch)] = make_uint4(
                f32x2_to_bf16x2(v0.x, v0.y), f32x2_to_bf16x2(v0.z, v0.w),
                f32x2_to_bf16x2(v1.x, v1.y), f32x2_to_bf16x2(v1.z, v1.w));
        } else {
            sA[a_row1][swiz4(a_row1, a_ch)] = make_uint4(0u, 0u, 0u, 0u);
        }

        dequant_row32_to_bf16_smem(down_ptr, gn, hidden_dim, kt, ffn_dim, down_quant, weight_layout, sB[tid], tid);
        __syncthreads();

        #pragma unroll
        for (uint32_t c_base = 0u; c_base < 4u; c_base += 2u) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint32_t r = warp_m + static_cast<uint32_t>(im) * 16u + (lane & 15u);
                const uint32_t c = swiz4(r, c_base + ((lane >> 4) & 1u));
                ldmatrix_x4(&sA[r][c], a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3]);
            }
            #pragma unroll
            for (int in_blk = 0; in_blk < 2; ++in_blk) {
                uint32_t b_frag[4][2];
                #pragma unroll
                for (int ip = 0; ip < 2; ++ip) {
                    const uint32_t nr = warp_n + static_cast<uint32_t>(in_blk * 32u + ip * 16u) + (((lane >> 4) & 1u) * 8u) + (lane & 7u);
                    const uint32_t c  = swiz4(nr, c_base + ((lane >> 3) & 1u));
                    ldmatrix_x4(&sB[nr][c], b_frag[ip * 2 + 0][0], b_frag[ip * 2 + 0][1], b_frag[ip * 2 + 1][0], b_frag[ip * 2 + 1][1]);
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
        __syncthreads();
    }

    const uint32_t gid  = lane >> 2;
    const uint32_t tgrp = lane & 3u;
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t lm0 = tile_m + warp_m + static_cast<uint32_t>(im) * 16u + gid;
        const uint32_t lm1 = lm0 + 8u;
        const float w0 = (lm0 < m_e) ? ((token_weights != nullptr) ? token_weights[tok_start + lm0] : 1.0f) : 0.0f;
        const float w1 = (lm1 < m_e) ? ((token_weights != nullptr) ? token_weights[tok_start + lm1] : 1.0f) : 0.0f;
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            const uint32_t c0 = tile_n + warp_n + static_cast<uint32_t>(in) * 8u + tgrp * 2u;
            const uint32_t c1 = c0 + 1u;
            if (lm0 < m_e) {
                const size_t base = static_cast<size_t>(tok_start + lm0) * hidden_dim;
                if (c0 < hidden_dim) expert_partials_out[base + c0] = w0 * acc[im][in][0];
                if (c1 < hidden_dim) expert_partials_out[base + c1] = w0 * acc[im][in][1];
            }
            if (lm1 < m_e) {
                const size_t base = static_cast<size_t>(tok_start + lm1) * hidden_dim;
                if (c0 < hidden_dim) expert_partials_out[base + c0] = w1 * acc[im][in][2];
                if (c1 < hidden_dim) expert_partials_out[base + c1] = w1 * acc[im][in][3];
            }
        }
    }
}

// ===========================================================================
// 6. ADDITIVE CANONICAL ASCENDING EXPERT-ID FP32 PREFILL REDUCER (float4)
//    Accumulates `expert_partials[tok_assign_ids[tok * top_k + k]]` in strict
//    ascending `k = 0..top_k-1` order (0 atomics, 100% bit-deterministic!).
//    Grid: (ceil(hidden_dim / 512), num_tokens, 1), Block: (128, 1, 1)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128, 8) void oflo_moe_grouped_prefill_canonical_reduce_sm120(
    const float*    __restrict__ expert_partials,
    const uint32_t* __restrict__ tok_assign_ids,
    float*          __restrict__ out_tokens,
    uint32_t                     num_tokens,
    uint32_t                     hidden_dim,
    uint32_t                     top_k) {
    const uint32_t tok = blockIdx.y;
    if (tok >= num_tokens) return;
    const uint32_t vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t d4      = vec_idx * 4u;
    if (d4 >= hidden_dim) return;

    const uint32_t* ids = tok_assign_ids + static_cast<size_t>(tok) * top_k;
    if (d4 + 4u <= hidden_dim && ((hidden_dim & 3u) == 0u)) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll 1
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t aid = ids[k];
            if (aid == OFLO_CACHE_MISS_SENTINEL) continue;
            const float4 v = ldg_nc_f4(expert_partials + static_cast<size_t>(aid) * hidden_dim + d4);
            acc.x = __fadd_rn(acc.x, v.x);
            acc.y = __fadd_rn(acc.y, v.y);
            acc.z = __fadd_rn(acc.z, v.z);
            acc.w = __fadd_rn(acc.w, v.w);
        }
        *reinterpret_cast<float4*>(out_tokens + static_cast<size_t>(tok) * hidden_dim + d4) = acc;
    } else {
        for (uint32_t off = 0u; off < 4u && d4 + off < hidden_dim; ++off) {
            float acc = 0.f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t aid = ids[k];
                if (aid == OFLO_CACHE_MISS_SENTINEL) continue;
                acc = __fadd_rn(acc, expert_partials[static_cast<size_t>(aid) * hidden_dim + d4 + off]);
            }
            out_tokens[static_cast<size_t>(tok) * hidden_dim + d4 + off] = acc;
        }
    }
}
