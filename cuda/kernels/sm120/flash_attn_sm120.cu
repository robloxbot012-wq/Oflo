// Oflo v8 Blackwell sm_120 Paged FlashAttention (2-Stage cp.async Prefill + 4-Stage GQA-Fused Decode)
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict sm_120 / sm_121 purity).
// - ZERO register spills (`STACK:0 LOCAL:0`) across all 3 kernels.
// - Causal Prefill (`oflo_flash_attn_prefill_sm120`):
//     High-throughput FlashAttention-2/3 (`Br = 64, Bc = 32, head_dim <= 256`, 128 threads = 4 warps):
//     * Q loaded once into 16B XOR-swizzled SMEM and staged into warp MMA fragments (`q_reg[16][4]`),
//       freeing the entire 32 KiB SMEM for 2-stage `cp.async.cg` double-buffered K/V tiles (`sKV[2][32][256]`)!
//     * Dedicated zero-branch `D=256, FP16` 2-stage `cp.async` hot loop with 100% DMA-compute overlap
//       (`V[blk]` overlaps `Q@K^T` + softmax; `K[blk+1]` overlaps `P@V`, only 2 barriers per 32 tokens).
//     * Reverse-causal GQA-grouped CTA scheduling eliminating wave-tail stalls with 8x GQA L2 reuse.
//     * Warp-uniform `alpha == 1.0f` rescale skip, `ldmatrix.x4` / `ldmatrix.x4.trans` + `mma.m16n8k16`,
//       native FP8 `cvt.rn.f16x2.e4m3x2` + Q8_0 vectorized read paths, and `float2` epilogue stores.
// - Split-KV Paged Decode (`oflo_flash_attn_decode_splitkv_sm120` + `oflo_flash_attn_splitkv_reduce_sm120`):
//     * Adaptive GQA-fused `G in {1, 2, 4, 8}` CTA scheduling tuned for 84 SMs:
//       `G = 4` (`WPH = 2`, 4-token ILP, 4x L2 reduction) at 4K (64 CTAs, 1 wave) & 32K (128 CTAs, 84/84 SMs),
//       `G = 8` at >= 64 splits (128+ CTAs, 1.0x L2), `G = 2`/`1` for low split counts (`forward.rs`).
//     * 4-stage `cp.async.cg` ring buffer (`TILE_T = 8`, 32 KiB SMEM, 3 tiles in flight, 1 barrier/tile),
//       compile-time specialized per `OfloKvDtype` (`FP16`, `BF16`, `FP8_E4M3`, `Q8_0`), 4-token ILP
//       (`LDS.128` + 4-way tree FMA + interleaved `SHFL.BFLY` + overlapped `exp2f` & V loads),
//       native hardware `cvt.rn.f16x2.e4m3x2` FP8 / `I2F.S8` Q8_0 with deferred scalar scales,
//       and 4-stripe `float4` Split-KV LSE reduction.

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

constexpr float kLog2E    = 1.4426950408889634074f;
constexpr float kInvLog2E = 0.6931471805599453094f;

__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2(float lo, float hi) {
    __half2 h2 = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t two_fp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(two_fp8));
    return out;
#else
    float f0 = fp8_e4m3_to_f32(static_cast<uint8_t>(two_fp8 & 0xFFu));
    float f1 = fp8_e4m3_to_f32(static_cast<uint8_t>(two_fp8 >> 8));
    return pack_f32x2_to_f16x2(f0, f1);
#endif
}

__device__ __forceinline__ uint32_t scale_f16x2_f32(uint32_t h2_bits, float sc) {
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    float2  f2 = __half22float2(h2);
    return pack_f32x2_to_f16x2(f2.x * sc, f2.y * sc);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t b2_bits) {
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&b2_bits);
    float2 f2 = __bfloat1622float2(b2);
    return pack_f32x2_to_f16x2(f2.x, f2.y);
}

__device__ __forceinline__ uint32_t i8x2_to_f16x2_scaled(uint16_t two_i8, float sc) {
    float f0 = static_cast<float>(static_cast<int8_t>(two_i8 & 0xFFu)) * sc;
    float f1 = static_cast<float>(static_cast<int8_t>(two_i8 >> 8)) * sc;
    return pack_f32x2_to_f16x2(f0, f1);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ float load_kv_elem_f32(
    const void* pool,
    size_t elem_off,
    const uint16_t* scales,
    size_t head_slot_idx,
    uint8_t kv_dtype) {
    switch (kv_dtype) {
        case OFLO_KV_FP16:
            return fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(pool)[elem_off]);
        case OFLO_KV_BF16:
            return bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(pool)[elem_off]);
        case OFLO_KV_FP8_E4M3: {
            float sc = (scales != nullptr) ? fp16_bits_to_f32(scales[head_slot_idx]) : 1.0f;
            return fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(pool)[elem_off]) * sc;
        }
        case OFLO_KV_Q8_0: {
            float sc = (scales != nullptr) ? fp16_bits_to_f32(scales[head_slot_idx]) : 1.0f;
            return static_cast<float>(reinterpret_cast<const int8_t*>(pool)[elem_off]) * sc;
        }
        default:
            return 0.0f;
    }
}

__device__ __forceinline__ uint16_t load_kv_elem_f16_bits(
    const void* pool,
    size_t elem_off,
    const uint16_t* scales,
    size_t head_slot_idx,
    uint8_t kv_dtype) {
    if (kv_dtype == OFLO_KV_FP16) {
        return reinterpret_cast<const uint16_t*>(pool)[elem_off];
    }
    return f32_to_fp16_bits(load_kv_elem_f32(pool, elem_off, scales, head_slot_idx, kv_dtype));
}

__device__ __forceinline__ float cta_reduce_sum_256(float val) {
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) s_w[wid] = val;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < nwarps) ? s_w[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    __shared__ float tot;
    if (threadIdx.x == 0) tot = val;
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// ---------------------------------------------------------------------------
// Prefill Helpers:
//   1. Lean FP16 D=256 `cp.async.cg.16` tile loader (zero division for page_tokens=16)
//   2. Vectorized BF16 / FP8_E4M3 / Q8_0 / general-D loader
// ---------------------------------------------------------------------------
__device__ __forceinline__ void prefill_cp_async_fp16_d256(
    uint16_t (&dst_tile)[32][256],
    const uint16_t* pool16,
    const uint32_t* ptable,
    uint32_t kv_base,
    uint32_t kv_valid,
    uint32_t n_kv,
    uint32_t kv_h,
    uint32_t page_tokens,
    uint32_t warp,
    uint32_t lane) {
    const size_t row_stride = static_cast<size_t>(n_kv) * 256u;

    if (page_tokens == 16u && (kv_base & 15u) == 0u) {
        const uint32_t lp0 = kv_base >> 4;
        const uint32_t pp0 = __ldg(ptable + lp0);
        const uint16_t* p0_base =
            pool16 + (static_cast<size_t>(pp0) * 16u * n_kv + kv_h) * 256u + lane * 8u;

        if (kv_valid == 32u) {
            const uint32_t pp1 = __ldg(ptable + lp0 + 1u);
            const uint16_t* p1_base =
                pool16 + (static_cast<size_t>(pp1) * 16u * n_kv + kv_h) * 256u + lane * 8u;

            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t lk = warp + i * 4u;
                cp_async_cg_16(&dst_tile[lk][(lane ^ (lk & 7u)) * 8u], p0_base + static_cast<size_t>(lk) * row_stride);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t lk = 16u + warp + i * 4u;
                cp_async_cg_16(&dst_tile[lk][(lane ^ (lk & 7u)) * 8u], p1_base + static_cast<size_t>(lk - 16u) * row_stride);
            }
        } else {
            const uint32_t pp1 = (kv_valid > 16u) ? __ldg(ptable + lp0 + 1u) : pp0;
            const uint16_t* p1_base =
                pool16 + (static_cast<size_t>(pp1) * 16u * n_kv + kv_h) * 256u + lane * 8u;

            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t lk = warp + i * 4u;
                void* dst = &dst_tile[lk][(lane ^ (lk & 7u)) * 8u];
                if (lk < kv_valid) {
                    cp_async_cg_16(dst, p0_base + static_cast<size_t>(lk) * row_stride);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t lk = 16u + warp + i * 4u;
                void* dst = &dst_tile[lk][(lane ^ (lk & 7u)) * 8u];
                if (lk < kv_valid) {
                    cp_async_cg_16(dst, p1_base + static_cast<size_t>(lk - 16u) * row_stride);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        return;
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t lk = warp + i * 4u;
        void* dst = &dst_tile[lk][(lane ^ (lk & 7u)) * 8u];
        if (lk < kv_valid) {
            const uint32_t pos = kv_base + lk;
            const uint32_t pp  = __ldg(ptable + (pos / page_tokens));
            const uint32_t ps  = pos % page_tokens;
            const size_t hs    = (static_cast<size_t>(pp) * page_tokens + ps) * n_kv + kv_h;
            cp_async_cg_16(dst, pool16 + hs * 256u + lane * 8u);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void prefill_load_kv_sync(
    uint16_t (&dst_tile)[32][256],
    const void* pool,
    const uint16_t* scales,
    const uint32_t* ptable,
    uint32_t kv_base,
    uint32_t kv_valid,
    uint32_t head_dim,
    uint32_t head_dim_pad16,
    uint32_t n_kv,
    uint32_t kv_h,
    uint32_t page_tokens,
    uint8_t  kv_dtype,
    uint32_t tid) {
    if (head_dim == 256u) {
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t lk = warp + i * 4u;
            const uint32_t vd_swiz = lane ^ (lk & 7u);
            uint4 data = make_uint4(0u, 0u, 0u, 0u);
            if (lk < kv_valid) {
                const uint32_t pos = kv_base + lk;
                const uint32_t pp  = __ldg(ptable + (pos / page_tokens));
                const uint32_t ps  = pos % page_tokens;
                const size_t hs    = (static_cast<size_t>(pp) * page_tokens + ps) * n_kv + kv_h;
                if (kv_dtype == OFLO_KV_FP16) {
                    const uint16_t* s = reinterpret_cast<const uint16_t*>(pool) + hs * 256u + lane * 8u;
                    data.x = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 16);
                    data.y = static_cast<uint32_t>(s[2]) | (static_cast<uint32_t>(s[3]) << 16);
                    data.z = static_cast<uint32_t>(s[4]) | (static_cast<uint32_t>(s[5]) << 16);
                    data.w = static_cast<uint32_t>(s[6]) | (static_cast<uint32_t>(s[7]) << 16);
                } else if (kv_dtype == OFLO_KV_BF16) {
                    uint4 raw = ldg_cs_u128(reinterpret_cast<const uint16_t*>(pool) + hs * 256u + lane * 8u);
                    data.x = bf16x2_to_f16x2(raw.x);
                    data.y = bf16x2_to_f16x2(raw.y);
                    data.z = bf16x2_to_f16x2(raw.z);
                    data.w = bf16x2_to_f16x2(raw.w);
                } else if (kv_dtype == OFLO_KV_FP8_E4M3) {
                    const float sc = (scales != nullptr) ? fp16_bits_to_f32(__ldg(scales + hs)) : 1.0f;
                    const uint2 raw = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(pool) + hs * 256u + lane * 8u);
                    data.x = scale_f16x2_f32(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x & 0xFFFFu)), sc);
                    data.y = scale_f16x2_f32(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x >> 16)), sc);
                    data.z = scale_f16x2_f32(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.y & 0xFFFFu)), sc);
                    data.w = scale_f16x2_f32(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.y >> 16)), sc);
                } else if (kv_dtype == OFLO_KV_Q8_0) {
                    const float sc = (scales != nullptr) ? fp16_bits_to_f32(__ldg(scales + hs)) : 1.0f;
                    const uint2 raw = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(pool) + hs * 256u + lane * 8u);
                    data.x = i8x2_to_f16x2_scaled(static_cast<uint16_t>(raw.x & 0xFFFFu), sc);
                    data.y = i8x2_to_f16x2_scaled(static_cast<uint16_t>(raw.x >> 16), sc);
                    data.z = i8x2_to_f16x2_scaled(static_cast<uint16_t>(raw.y & 0xFFFFu), sc);
                    data.w = i8x2_to_f16x2_scaled(static_cast<uint16_t>(raw.y >> 16), sc);
                }
            }
            *reinterpret_cast<uint4*>(&dst_tile[lk][vd_swiz * 8u]) = data;
        }
        return;
    }

    const uint32_t total = 32u * head_dim_pad16;
    for (uint32_t idx = tid; idx < total; idx += 128u) {
        const uint32_t lk = idx / head_dim_pad16;
        const uint32_t d  = idx - lk * head_dim_pad16;
        uint16_t h16 = 0u;
        if (lk < kv_valid && d < head_dim) {
            const uint32_t pos = kv_base + lk;
            const uint32_t pp  = __ldg(ptable + (pos / page_tokens));
            const uint32_t ps  = pos % page_tokens;
            const size_t hs    = (static_cast<size_t>(pp) * page_tokens + ps) * n_kv + kv_h;
            h16 = load_kv_elem_f16_bits(pool, hs * head_dim + d, scales, hs, kv_dtype);
        }
        dst_tile[lk][d ^ ((lk & 7u) << 3)] = h16;
    }
}

// ---------------------------------------------------------------------------
// Decode Helpers: 4-Stage `cp.async.cg` Ring Buffer (`TILE_T = 8`, D=256)
//   - 32 KiB SMEM total (`4 stages * 8 tokens * (512B K + 512B V)` for FP16/BF16,
//     or `16.25 KiB` for FP8/Q8_0, unioned with post-loop `merge` buffer).
//   - 256 threads = 8 warps:
//     * FP16/BF16: each warp loads 1 full 512B K row + 1 full 512B V row (2 `cp.async.cg.16`!).
//     * FP8/Q8_0 : warps 0..3 load K rows 0..7; warps 4..7 load V rows 0..7 (1 `cp.async.cg.16`!).
//   - 3 stages in flight concurrently -> 1.5x higher MLP, ONLY 1 `__syncthreads()` per 8 tokens!
// ---------------------------------------------------------------------------
union alignas(16) DecodeSmemRing4 {
    struct {
        uint16_t k[4][8][256]; // 16,384 B
        uint16_t v[4][8][256]; // 16,384 B -> 32,768 B exact
    } f16;
    struct {
        uint8_t  k[4][8][256]; //  8,192 B
        uint8_t  v[4][8][256]; //  8,192 B
        float    k_sc[4][8];   //    128 B
        float    v_sc[4][8];   //    128 B -> 16,640 B total
    } i8;
    struct {
        float    o[8][256];    //  8,192 B (post-loop warp-merge, aliases dead KV!)
        float    m[8];         //     32 B
        float    l[8];         //     32 B
    } merge;
};

template <uint8_t KV_DTYPE>
__device__ __forceinline__ void decode_ring4_issue_async(
    DecodeSmemRing4& smem,
    uint32_t stage,
    const void* k_pool,
    const void* v_pool,
    const uint16_t* k_sc,
    const uint16_t* v_sc,
    const uint32_t* ptable,
    uint32_t t_base,
    uint32_t sp_end,
    uint32_t n_kv,
    uint32_t kv_h,
    uint32_t page_tokens,
    uint32_t tid) {
    const uint32_t valid_t = (t_base < sp_end) ? min(8u, sp_end - t_base) : 0u;

    if constexpr (KV_DTYPE == OFLO_KV_FP16 || KV_DTYPE == OFLO_KV_BF16) {
        const uint32_t wid  = tid >> 5;  // 0..7 (exact 1:1 token index!)
        const uint32_t lane = tid & 31u; // 0..31 (16B chunk -> 512B full row!)
        if (wid < valid_t) {
            const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_pool);
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_pool);
            size_t off;
            if (page_tokens == 16u && (t_base & 7u) == 0u) {
                const uint32_t pp = __ldg(ptable + (t_base >> 4));
                const uint32_t ps = (t_base & 15u) + wid;
                off = ((static_cast<size_t>(pp) * 16u + ps) * n_kv + kv_h) * 256u + lane * 8u;
            } else {
                const uint32_t pos = t_base + wid;
                const uint32_t pp  = __ldg(ptable + (pos / page_tokens));
                const uint32_t ps  = pos % page_tokens;
                off = ((static_cast<size_t>(pp) * page_tokens + ps) * n_kv + kv_h) * 256u + lane * 8u;
            }
            cp_async_cg_16(&smem.f16.k[stage][wid][lane * 8u], kp + off);
            cp_async_cg_16(&smem.f16.v[stage][wid][lane * 8u], vp + off);
        }
    } else {
        // FP8_E4M3 / Q8_0: 256 threads = 16 half-warps; 0..7 load K, 8..15 load V in 1 single op!
        const uint32_t hw   = tid >> 4;  // 0..15
        const uint32_t tok  = hw & 7u;   // 0..7
        const uint32_t is_v = hw >> 3;   // 0 = K, 1 = V
        const uint32_t sl   = tid & 15u; // 0..15 (16B chunk -> 256B full row!)
        if (tok < valid_t) {
            size_t hs;
            if (page_tokens == 16u && (t_base & 7u) == 0u) {
                const uint32_t pp = __ldg(ptable + (t_base >> 4));
                const uint32_t ps = (t_base & 15u) + tok;
                hs = (static_cast<size_t>(pp) * 16u + ps) * n_kv + kv_h;
            } else {
                const uint32_t pos = t_base + tok;
                const uint32_t pp  = __ldg(ptable + (pos / page_tokens));
                const uint32_t ps  = pos % page_tokens;
                hs = (static_cast<size_t>(pp) * page_tokens + ps) * n_kv + kv_h;
            }
            const size_t off = hs * 256u + sl * 16u;
            if (is_v == 0u) {
                cp_async_cg_16(&smem.i8.k[stage][tok][sl * 16u], reinterpret_cast<const uint8_t*>(k_pool) + off);
                if (sl == 0u) {
                    smem.i8.k_sc[stage][tok] = (k_sc != nullptr) ? fp16_bits_to_f32(__ldg(k_sc + hs)) : 1.0f;
                }
            } else {
                cp_async_cg_16(&smem.i8.v[stage][tok][sl * 16u], reinterpret_cast<const uint8_t*>(v_pool) + off);
                if (sl == 0u) {
                    smem.i8.v_sc[stage][tok] = (v_sc != nullptr) ? fp16_bits_to_f32(__ldg(v_sc + hs)) : 1.0f;
                }
            }
        }
    }
}

// 0-ULP bit-exact int8x4 -> two float2 via PRMT + FP16 0x6400 magic bias (zero slow I2F.S8!)
// For u = x ^ 0x80 in [0..255]: FP16(0x6400 | u) == 1024 + u == 1152 + x; sub 1152 (0x6480) -> exact x!
__device__ __forceinline__ void i8x4_to_f32x2_pair(uint32_t w, float2& out01, float2& out23) {
    const uint32_t u    = w ^ 0x80808080u;
    const uint32_t h01b = __byte_perm(u, 0x64006400u, 0x7150u);
    const uint32_t h23b = __byte_perm(u, 0x64006400u, 0x7352u);
    const uint32_t bias_bits = 0x64806480u; // {1152.0h, 1152.0h}
    const __half2  bias = *reinterpret_cast<const __half2*>(&bias_bits);
    const __half2  h01  = __hsub2(*reinterpret_cast<const __half2*>(&h01b), bias);
    const __half2  h23  = __hsub2(*reinterpret_cast<const __half2*>(&h23b), bias);
    out01 = __half22float2(h01);
    out23 = __half22float2(h23);
}

// 4-way balanced tree dot product over 8 elements (depth 3 instead of 8!)
template <uint8_t KV_DTYPE>
__device__ __forceinline__ float decode_local_dot8(
    const DecodeSmemRing4& smem, uint32_t stage, uint32_t tok, uint32_t lane, const float q[8]) {
    if constexpr (KV_DTYPE == OFLO_KV_FP16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&smem.f16.k[stage][tok][lane * 8u]);
        float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        float a = fmaf(q[1], k0.y, q[0] * k0.x);
        float b = fmaf(q[3], k1.y, q[2] * k1.x);
        float c = fmaf(q[5], k2.y, q[4] * k2.x);
        float d = fmaf(q[7], k3.y, q[6] * k3.x);
        return (a + b) + (c + d);
    } else if constexpr (KV_DTYPE == OFLO_KV_BF16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&smem.f16.k[stage][tok][lane * 8u]);
        float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 k2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 k3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        float a = fmaf(q[1], k0.y, q[0] * k0.x);
        float b = fmaf(q[3], k1.y, q[2] * k1.x);
        float c = fmaf(q[5], k2.y, q[4] * k2.x);
        float d = fmaf(q[7], k3.y, q[6] * k3.x);
        return (a + b) + (c + d);
    } else if constexpr (KV_DTYPE == OFLO_KV_FP8_E4M3) {
        const uint2 raw = *reinterpret_cast<const uint2*>(&smem.i8.k[stage][tok][lane * 8u]);
        uint32_t h0 = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x & 0xFFFFu));
        uint32_t h1 = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x >> 16));
        uint32_t h2 = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.y & 0xFFFFu));
        uint32_t h3 = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.y >> 16));
        float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        float a = fmaf(q[1], k0.y, q[0] * k0.x);
        float b = fmaf(q[3], k1.y, q[2] * k1.x);
        float c = fmaf(q[5], k2.y, q[4] * k2.x);
        float d = fmaf(q[7], k3.y, q[6] * k3.x);
        return (a + b) + (c + d);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(&smem.i8.k[stage][tok][lane * 8u]);
        float2 k0, k1, k2, k3;
        i8x4_to_f32x2_pair(raw.x, k0, k1);
        i8x4_to_f32x2_pair(raw.y, k2, k3);
        float a = fmaf(q[1], k0.y, q[0] * k0.x);
        float b = fmaf(q[3], k1.y, q[2] * k1.x);
        float c = fmaf(q[5], k2.y, q[4] * k2.x);
        float d = fmaf(q[7], k3.y, q[6] * k3.x);
        return (a + b) + (c + d);
    }
}

template <uint8_t KV_DTYPE>
__device__ __forceinline__ void decode_accum_v8_typed(
    const DecodeSmemRing4& smem, uint32_t stage, uint32_t tok, uint32_t lane, float p, float o[8]) {
    if constexpr (KV_DTYPE == OFLO_KV_FP16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&smem.f16.v[stage][tok][lane * 8u]);
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        o[0] = fmaf(p, v0.x, o[0]); o[1] = fmaf(p, v0.y, o[1]);
        o[2] = fmaf(p, v1.x, o[2]); o[3] = fmaf(p, v1.y, o[3]);
        o[4] = fmaf(p, v2.x, o[4]); o[5] = fmaf(p, v2.y, o[5]);
        o[6] = fmaf(p, v3.x, o[6]); o[7] = fmaf(p, v3.y, o[7]);
    } else if constexpr (KV_DTYPE == OFLO_KV_BF16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&smem.f16.v[stage][tok][lane * 8u]);
        float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        o[0] = fmaf(p, v0.x, o[0]); o[1] = fmaf(p, v0.y, o[1]);
        o[2] = fmaf(p, v1.x, o[2]); o[3] = fmaf(p, v1.y, o[3]);
        o[4] = fmaf(p, v2.x, o[4]); o[5] = fmaf(p, v2.y, o[5]);
        o[6] = fmaf(p, v3.x, o[6]); o[7] = fmaf(p, v3.y, o[7]);
    } else if constexpr (KV_DTYPE == OFLO_KV_FP8_E4M3) {
        const float pw = p * smem.i8.v_sc[stage][tok];
        const uint2 raw = *reinterpret_cast<const uint2*>(&smem.i8.v[stage][tok][lane * 8u]);
        uint32_t h0 = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x & 0xFFFFu));
        uint32_t h1 = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x >> 16));
        uint32_t h2 = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.y & 0xFFFFu));
        uint32_t h3 = cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.y >> 16));
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        o[0] = fmaf(pw, v0.x, o[0]); o[1] = fmaf(pw, v0.y, o[1]);
        o[2] = fmaf(pw, v1.x, o[2]); o[3] = fmaf(pw, v1.y, o[3]);
        o[4] = fmaf(pw, v2.x, o[4]); o[5] = fmaf(pw, v2.y, o[5]);
        o[6] = fmaf(pw, v3.x, o[6]); o[7] = fmaf(pw, v3.y, o[7]);
    } else {
        const float pw = p * smem.i8.v_sc[stage][tok];
        const uint2 raw = *reinterpret_cast<const uint2*>(&smem.i8.v[stage][tok][lane * 8u]);
        float2 v0, v1, v2, v3;
        i8x4_to_f32x2_pair(raw.x, v0, v1);
        i8x4_to_f32x2_pair(raw.y, v2, v3);
        o[0] = fmaf(pw, v0.x, o[0]); o[1] = fmaf(pw, v0.y, o[1]);
        o[2] = fmaf(pw, v1.x, o[2]); o[3] = fmaf(pw, v1.y, o[3]);
        o[4] = fmaf(pw, v2.x, o[4]); o[5] = fmaf(pw, v2.y, o[5]);
        o[6] = fmaf(pw, v3.x, o[6]); o[7] = fmaf(pw, v3.y, o[7]);
    }
}

// High-ILP batch processor over `BATCH in {1, 2, 4}` tokens:
//   - Issues all `BATCH` K loads & 4-way tree FMAs before interleaved `SHFL.BFLY` warp reductions
//   - Single tile-level `o[0..7]` rescale per batch (skipped bit-identically when `alpha == 1.0f`)
//   - Interleaves `exp2f` with V loads + FMA accumulation
template <uint8_t KV_DTYPE, uint32_t BATCH, uint32_t TOK_STRIDE>
__device__ __forceinline__ void decode_process_batch_typed(
    const DecodeSmemRing4& smem,
    uint32_t stage,
    uint32_t tok_start,
    uint32_t valid_t,
    uint32_t lane,
    bool     has_softcap,
    float    softcap_log2e,
    const float q[8],
    float&   m_run,
    float&   l_run,
    float    o[8]) {
    float dots[BATCH];
    #pragma unroll
    for (uint32_t k = 0u; k < BATCH; ++k) {
        const uint32_t tok = tok_start + k * TOK_STRIDE;
        dots[k] = (tok < valid_t) ? decode_local_dot8<KV_DTYPE>(smem, stage, tok, lane, q) : 0.0f;
    }

    // Interleaved warp reduction across all `BATCH` tokens (completely hides 8-cycle SHFL latency!)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (uint32_t k = 0u; k < BATCH; ++k) {
            dots[k] += __shfl_xor_sync(0xFFFFFFFFu, dots[k], off);
        }
    }

    float tile_max = -1e30f;
    #pragma unroll
    for (uint32_t k = 0u; k < BATCH; ++k) {
        const uint32_t tok = tok_start + k * TOK_STRIDE;
        if (tok < valid_t) {
            float sc = dots[k];
            if constexpr (KV_DTYPE == OFLO_KV_FP8_E4M3 || KV_DTYPE == OFLO_KV_Q8_0) {
                sc *= smem.i8.k_sc[stage][tok];
            }
            if (has_softcap) {
                sc = tanhf(sc) * softcap_log2e;
            }
            dots[k] = sc;
            tile_max = fmaxf(tile_max, sc);
        } else {
            dots[k] = -1e30f;
        }
    }

    if (tile_max <= -1e29f) return;

    const float m_new = fmaxf(m_run, tile_max);
    const float alpha = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;

    if (alpha != 1.0f) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j] *= alpha;
        }
    }

    // Compute all `BATCH` `exp2f` weights up front (pipelines MUFU.EX2 with V SMEM loads!)
    float probs[BATCH];
    float l_tile = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < BATCH; ++k) {
        const uint32_t tok = tok_start + k * TOK_STRIDE;
        const float p = (tok < valid_t) ? exp2f(dots[k] - m_new) : 0.0f;
        probs[k] = p;
        l_tile += p;
    }

    #pragma unroll
    for (uint32_t k = 0u; k < BATCH; ++k) {
        const uint32_t tok = tok_start + k * TOK_STRIDE;
        if (tok < valid_t) {
            decode_accum_v8_typed<KV_DTYPE>(smem, stage, tok, lane, probs[k], o);
        }
    }

    l_run = fmaf(alpha, l_run, l_tile);
    m_run = m_new;
}

template <uint8_t KV_DTYPE, uint32_t G>
__device__ __forceinline__ void decode_splitkv_d256_ring4(
    DecodeSmemRing4& smem,
    const OfloFlashAttnDesc& desc,
    uint32_t sp,
    uint32_t kv_h,
    uint32_t h_base,
    uint32_t qi) {
    constexpr uint32_t WPH = 8u / G; // warps per Q head: 8, 4, 2, or 1
    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t q_sub = wid / WPH; // 0..G-1
    const uint32_t w_sub = wid % WPH; // 0..WPH-1
    const uint32_t h     = h_base + q_sub;

    const uint32_t q_pos  = desc.start_pos + qi;
    const uint32_t kv_end = desc.causal ? min(desc.kv_len, q_pos + 1u) : desc.kv_len;
    const uint32_t kv_min = (desc.sliding_window > 0u && kv_end > desc.sliding_window)
        ? (kv_end - desc.sliding_window)
        : 0u;
    const uint32_t total_span = (kv_end > kv_min) ? (kv_end - kv_min) : 0u;
    const uint32_t per_split  = (total_span + desc.n_splits - 1u) / desc.n_splits;
    const uint32_t sp_beg     = kv_min + sp * per_split;
    const uint32_t sp_end     = min(kv_end, sp_beg + per_split);

    float* part_o   = reinterpret_cast<float*>(desc.split_partial_o_ptr);
    float* part_lse = reinterpret_cast<float*>(desc.split_partial_lse_ptr);

    if (sp_beg >= sp_end) {
        if (w_sub == 0u) {
            const size_t p_idx = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits + sp;
            float* dst = part_o + p_idx * 256u + lane * 8u;
            *reinterpret_cast<float4*>(dst + 0u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(dst + 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (lane == 0u) {
                part_lse[p_idx * 2u + 0u] = -1e30f;
                part_lse[p_idx * 2u + 1u] = 0.0f;
            }
        }
        return;
    }

    const bool  has_softcap   = (desc.logit_softcap > 0.0f);
    const float softcap_log2e = desc.logit_softcap * kLog2E;
    const float q_pre_scale   = has_softcap ? (desc.scale / desc.logit_softcap) : (desc.scale * kLog2E);

    float q[8];
    const size_t q_off = (static_cast<size_t>(qi) * desc.n_head + h) * 256u + lane * 8u;
    if (desc.q_is_fp16) {
        uint4 raw = ldg_nc_u128(reinterpret_cast<const uint16_t*>(desc.q_ptr) + q_off);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        q[0] = f0.x * q_pre_scale; q[1] = f0.y * q_pre_scale;
        q[2] = f1.x * q_pre_scale; q[3] = f1.y * q_pre_scale;
        q[4] = f2.x * q_pre_scale; q[5] = f2.y * q_pre_scale;
        q[6] = f3.x * q_pre_scale; q[7] = f3.y * q_pre_scale;
    } else {
        const float* qp = reinterpret_cast<const float*>(desc.q_ptr) + q_off;
        float4 f0 = *reinterpret_cast<const float4*>(qp + 0u);
        float4 f1 = *reinterpret_cast<const float4*>(qp + 4u);
        q[0] = f0.x * q_pre_scale; q[1] = f0.y * q_pre_scale;
        q[2] = f0.z * q_pre_scale; q[3] = f0.w * q_pre_scale;
        q[4] = f1.x * q_pre_scale; q[5] = f1.y * q_pre_scale;
        q[6] = f1.z * q_pre_scale; q[7] = f1.w * q_pre_scale;
    }

    const void*     k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void*     v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc   = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc   = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o[8]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t split_len = sp_end - sp_beg;
    const uint32_t n_tiles   = (split_len + 7u) >> 3; // TILE_T = 8

    // Prologue: fill up to 3 stages of the 4-stage `cp.async.cg` ring buffer
    decode_ring4_issue_async<KV_DTYPE>(
        smem, 0u, k_pool, v_pool, k_sc, v_sc, ptable,
        sp_beg, sp_end, desc.n_kv, kv_h, desc.page_tokens, tid);
    cp_async_commit();

    if (n_tiles > 1u) {
        decode_ring4_issue_async<KV_DTYPE>(
            smem, 1u, k_pool, v_pool, k_sc, v_sc, ptable,
            sp_beg + 8u, sp_end, desc.n_kv, kv_h, desc.page_tokens, tid);
        cp_async_commit();
    }
    if (n_tiles > 2u) {
        decode_ring4_issue_async<KV_DTYPE>(
            smem, 2u, k_pool, v_pool, k_sc, v_sc, ptable,
            sp_beg + 16u, sp_end, desc.n_kv, kv_h, desc.page_tokens, tid);
        cp_async_commit();
    }

    // Main loop: ONLY ONE `__syncthreads()` per 8-token tile, 3 tiles in flight concurrently!
    for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
        const uint32_t cur     = tile & 3u;
        const uint32_t t_base  = sp_beg + (tile << 3);
        const uint32_t valid_t = min(8u, sp_end - t_base);

        if (tile + 2u < n_tiles) {
            cp_async_wait_group<2>();
        } else if (tile + 1u < n_tiles) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        // Stage `(tile + 3) & 3` == `(tile - 1) & 3` is guaranteed free after `__syncthreads()`!
        if (tile + 3u < n_tiles) {
            decode_ring4_issue_async<KV_DTYPE>(
                smem, (tile + 3u) & 3u, k_pool, v_pool, k_sc, v_sc, ptable,
                sp_beg + ((tile + 3u) << 3), sp_end, desc.n_kv, kv_h, desc.page_tokens, tid);
            cp_async_commit();
        }

        if constexpr (WPH == 1u) {
            // G = 8: 2 high-ILP batches of 4 tokens per warp
            decode_process_batch_typed<KV_DTYPE, 4u, 1u>(
                smem, cur, 0u, valid_t, lane, has_softcap, softcap_log2e, q, m_run, l_run, o);
            if (valid_t > 4u) {
                decode_process_batch_typed<KV_DTYPE, 4u, 1u>(
                    smem, cur, 4u, valid_t, lane, has_softcap, softcap_log2e, q, m_run, l_run, o);
            }
        } else if constexpr (WPH == 2u) {
            // G = 4: 1 high-ILP batch of 4 strided tokens per warp
            decode_process_batch_typed<KV_DTYPE, 4u, 2u>(
                smem, cur, w_sub, valid_t, lane, has_softcap, softcap_log2e, q, m_run, l_run, o);
        } else if constexpr (WPH == 4u) {
            // G = 2: 1 high-ILP batch of 2 strided tokens per warp
            decode_process_batch_typed<KV_DTYPE, 2u, 4u>(
                smem, cur, w_sub, valid_t, lane, has_softcap, softcap_log2e, q, m_run, l_run, o);
        } else {
            // G = 1: 1 token per warp per 8-token tile
            decode_process_batch_typed<KV_DTYPE, 1u, 8u>(
                smem, cur, w_sub, valid_t, lane, has_softcap, softcap_log2e, q, m_run, l_run, o);
        }
    }

    if constexpr (WPH == 1u) {
        const size_t p_idx = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits + sp;
        const float inv_l  = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* dst = part_o + p_idx * 256u + lane * 8u;
        *reinterpret_cast<float4*>(dst + 0u) =
            make_float4(o[0] * inv_l, o[1] * inv_l, o[2] * inv_l, o[3] * inv_l);
        *reinterpret_cast<float4*>(dst + 4u) =
            make_float4(o[4] * inv_l, o[5] * inv_l, o[6] * inv_l, o[7] * inv_l);
        if (lane == 0u) {
            part_lse[p_idx * 2u + 0u] = (l_run > 0.0f) ? (m_run * kInvLog2E) : -1e30f;
            part_lse[p_idx * 2u + 1u] = l_run;
        }
    } else {
        // Ensure all warps finish reading last KV tile before aliasing `smem.merge`
        __syncthreads();
        float* s_dst = &smem.merge.o[wid][lane * 8u];
        *reinterpret_cast<float4*>(s_dst + 0u) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(s_dst + 4u) = make_float4(o[4], o[5], o[6], o[7]);
        if (lane == 0u) {
            smem.merge.m[wid] = m_run;
            smem.merge.l[wid] = l_run;
        }
        __syncthreads();

        if (w_sub == 0u) {
            const uint32_t w0 = q_sub * WPH;
            float m_tot = -1e30f;
            #pragma unroll
            for (uint32_t w = 0u; w < WPH; ++w) {
                if (smem.merge.l[w0 + w] > 0.0f) {
                    m_tot = fmaxf(m_tot, smem.merge.m[w0 + w]);
                }
            }
            float l_tot = 0.0f;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t w = 0u; w < WPH; ++w) {
                const float lw = smem.merge.l[w0 + w];
                if (lw > 0.0f) {
                    const float sc = exp2f(smem.merge.m[w0 + w] - m_tot);
                    l_tot += lw * sc;
                    const float* src = &smem.merge.o[w0 + w][lane * 8u];
                    float4 a0 = *reinterpret_cast<const float4*>(src + 0u);
                    float4 a1 = *reinterpret_cast<const float4*>(src + 4u);
                    acc[0] = fmaf(sc, a0.x, acc[0]); acc[1] = fmaf(sc, a0.y, acc[1]);
                    acc[2] = fmaf(sc, a0.z, acc[2]); acc[3] = fmaf(sc, a0.w, acc[3]);
                    acc[4] = fmaf(sc, a1.x, acc[4]); acc[5] = fmaf(sc, a1.y, acc[5]);
                    acc[6] = fmaf(sc, a1.z, acc[6]); acc[7] = fmaf(sc, a1.w, acc[7]);
                }
            }
            const size_t p_idx = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits + sp;
            const float inv_l  = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            float* dst = part_o + p_idx * 256u + lane * 8u;
            *reinterpret_cast<float4*>(dst + 0u) =
                make_float4(acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l);
            *reinterpret_cast<float4*>(dst + 4u) =
                make_float4(acc[4] * inv_l, acc[5] * inv_l, acc[6] * inv_l, acc[7] * inv_l);
            if (lane == 0u) {
                part_lse[p_idx * 2u + 0u] = (l_tot > 0.0f) ? (m_tot * kInvLog2E) : -1e30f;
                part_lse[p_idx * 2u + 1u] = l_tot;
            }
        }
    }
}

template <uint8_t KV_DTYPE>
__device__ __forceinline__ void decode_dispatch_g_typed(
    DecodeSmemRing4& smem,
    const OfloFlashAttnDesc& desc,
    uint32_t G,
    uint32_t sp,
    uint32_t kv_h,
    uint32_t h_base,
    uint32_t qi) {
    if (G == 8u) {
        decode_splitkv_d256_ring4<KV_DTYPE, 8u>(smem, desc, sp, kv_h, h_base, qi);
    } else if (G == 4u) {
        decode_splitkv_d256_ring4<KV_DTYPE, 4u>(smem, desc, sp, kv_h, h_base, qi);
    } else if (G == 2u) {
        decode_splitkv_d256_ring4<KV_DTYPE, 2u>(smem, desc, sp, kv_h, h_base, qi);
    } else {
        decode_splitkv_d256_ring4<KV_DTYPE, 1u>(smem, desc, sp, kv_h, h_base, qi);
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. 2-Stage `cp.async` Double-Buffered FlashAttention-2 Prefill (`sm_120a`)
//    Tile:  Br = 64 query tokens, Bc = 32 KV tokens, head_dim <= 256
//    Grid:  (ceil(q_len / 64), n_head, 1)
//    Block: (128) threads = 4 warps (warp w owns 16 Q rows x full head_dim)
//    SMEM:  32 KiB exact (`sQ[64][256]` prologue aliased with `sKV[2][32][256]`!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2) void oflo_flash_attn_prefill_sm120(OfloFlashAttnDesc desc) {
    constexpr uint32_t BR    = 64u;
    constexpr uint32_t BC    = 32u;
    constexpr uint32_t D_MAX = 256u;

    union alignas(16) PrefillSmem {
        uint16_t sQ[BR][D_MAX];       // 32,768 B (prologue only, XOR-swizzled FP16)
        uint16_t sKV[2][BC][D_MAX];   // 32,768 B (stage 0 = K, stage 1 = V, XOR-swizzled FP16)
    };
    __shared__ PrefillSmem smem;

    // Reverse-causal GQA-grouped CTA scheduling:
    // Launches longest causal blocks FIRST across all heads simultaneously (eliminates wave-tail
    // stalls AND keeps all GQA Q heads hitting the same KV pages concurrently in L2!).
    const uint32_t cid       = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t h         = cid % desc.n_head;
    const uint32_t q_blk_raw = cid / desc.n_head;
    const uint32_t q_blk_idx = desc.causal ? (gridDim.x - 1u - q_blk_raw) : q_blk_raw;
    const uint32_t q_block   = q_blk_idx * BR;
    if (q_block >= desc.q_len || h >= desc.n_head) return;

    const uint32_t tid    = threadIdx.x;    // 0..127
    const uint32_t warp   = tid >> 5;       // 0..3
    const uint32_t lane   = tid & 31u;      // 0..31
    const uint32_t warp_m = warp * 16u;     // 0, 16, 32, 48
    const uint32_t gid    = lane >> 2;      // 0..7
    const uint32_t tgrp   = lane & 3u;      // 0..3
    const uint32_t mat    = lane >> 3;      // 0..3
    const uint32_t sub_r  = lane & 7u;      // 0..7

    const uint32_t head_dim       = min(desc.head_dim, D_MAX);
    const uint32_t head_dim_pad16 = (head_dim + 15u) & ~15u;
    const uint32_t n_d_tiles      = (head_dim + 7u) >> 3;
    const uint32_t n_dk           = (head_dim + 15u) >> 4;
    const bool     is_d256        = (head_dim == D_MAX);

    const uint32_t gqa_ratio = desc.n_head / desc.n_kv;
    const uint32_t kv_h      = h / gqa_ratio;

    const void*     k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void*     v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc   = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc   = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    // 1. Collaboratively load Q[q_block..+63, 0..head_dim_pad16) into XOR-swizzled smem.sQ
    if (is_d256) {
        const size_t q_row_stride = static_cast<size_t>(desc.n_head) * D_MAX;
        if (desc.q_is_fp16 && ((desc.q_ptr & 15ull) == 0ull)) {
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(desc.q_ptr);
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t lq = warp + i * 4u;
                const uint32_t gq = q_block + lq;
                void* dst = &smem.sQ[lq][(lane ^ (lq & 7u)) * 8u];
                if (gq < desc.q_len) {
                    const size_t off = (static_cast<size_t>(gq) * desc.n_head + h) * D_MAX + lane * 8u;
                    cp_async_cg_16(dst, q16 + off);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
            cp_async_wait_group<0>();
        } else {
            const float* qf_base = reinterpret_cast<const float*>(desc.q_ptr)
                                 + (static_cast<size_t>(q_block) * desc.n_head + h) * D_MAX + lane * 8u;
            const uint16_t* qh_base = reinterpret_cast<const uint16_t*>(desc.q_ptr)
                                    + (static_cast<size_t>(q_block) * desc.n_head + h) * D_MAX + lane * 8u;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t lq = warp + i * 4u;
                const uint32_t gq = q_block + lq;
                uint4 data = make_uint4(0u, 0u, 0u, 0u);
                if (gq < desc.q_len) {
                    if (desc.q_is_fp16) {
                        const uint16_t* s = qh_base + static_cast<size_t>(lq) * q_row_stride;
                        data.x = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 16);
                        data.y = static_cast<uint32_t>(s[2]) | (static_cast<uint32_t>(s[3]) << 16);
                        data.z = static_cast<uint32_t>(s[4]) | (static_cast<uint32_t>(s[5]) << 16);
                        data.w = static_cast<uint32_t>(s[6]) | (static_cast<uint32_t>(s[7]) << 16);
                    } else {
                        const float* qf = qf_base + static_cast<size_t>(lq) * q_row_stride;
                        float4 f0 = *reinterpret_cast<const float4*>(qf + 0u);
                        float4 f1 = *reinterpret_cast<const float4*>(qf + 4u);
                        data.x = pack_f32x2_to_f16x2(f0.x, f0.y);
                        data.y = pack_f32x2_to_f16x2(f0.z, f0.w);
                        data.z = pack_f32x2_to_f16x2(f1.x, f1.y);
                        data.w = pack_f32x2_to_f16x2(f1.z, f1.w);
                    }
                }
                *reinterpret_cast<uint4*>(&smem.sQ[lq][(lane ^ (lq & 7u)) * 8u]) = data;
            }
        }
    } else {
        const uint32_t q_total = BR * head_dim_pad16;
        for (uint32_t idx = tid; idx < q_total; idx += 128u) {
            const uint32_t lq = idx / head_dim_pad16;
            const uint32_t d  = idx - lq * head_dim_pad16;
            const uint32_t gq = q_block + lq;
            uint16_t qh = 0u;
            if (gq < desc.q_len && d < head_dim) {
                size_t q_off = (static_cast<size_t>(gq) * desc.n_head + h) * desc.head_dim + d;
                qh = desc.q_is_fp16
                    ? reinterpret_cast<const uint16_t*>(desc.q_ptr)[q_off]
                    : f32_to_fp16_bits(reinterpret_cast<const float*>(desc.q_ptr)[q_off]);
            }
            smem.sQ[lq][d ^ ((lq & 7u) << 3)] = qh;
        }
    }
    __syncthreads();

    // Stage Q warp MMA fragments ONCE into registers (`q_reg[16][4]` = 64 regs/thread),
    // freeing ALL 32 KiB SMEM for 2-stage double-buffered K/V tiles!
    const uint32_t q_ldm_row  = warp_m + ((mat & 1u) << 3) + sub_r;
    const uint32_t q_ldm_swiz = (q_ldm_row & 7u) << 3;
    const uint32_t q_ldm_coff = (mat >> 1) << 3;

    uint32_t q_reg[16][4];
    #pragma unroll
    for (uint32_t dk_idx = 0u; dk_idx < 16u; ++dk_idx) {
        if (is_d256 || dk_idx < n_dk) {
            ldmatrix_x4(
                q_reg[dk_idx][0], q_reg[dk_idx][1], q_reg[dk_idx][2], q_reg[dk_idx][3],
                &smem.sQ[q_ldm_row][((dk_idx << 4) + q_ldm_coff) ^ q_ldm_swiz]);
        } else {
            q_reg[dk_idx][0] = 0u; q_reg[dk_idx][1] = 0u;
            q_reg[dk_idx][2] = 0u; q_reg[dk_idx][3] = 0u;
        }
    }
    __syncthreads();

    const uint32_t q_valid_end      = min(desc.q_len, q_block + BR);
    const uint32_t max_q_pos        = desc.start_pos + (q_valid_end - 1u);
    const uint32_t min_q_pos        = desc.start_pos + q_block;
    const uint32_t kv_block_hi      = desc.causal ? min(desc.kv_len, max_q_pos + 1u) : desc.kv_len;
    const uint32_t kv_block_lo      = (desc.sliding_window > 0u && min_q_pos + 1u > desc.sliding_window)
        ? (min_q_pos + 1u - desc.sliding_window)
        : 0u;
    const uint32_t kv_start_aligned = (kv_block_lo / BC) * BC;

    float m_r0 = -1e30f, l_r0 = 0.0f;
    float m_r1 = -1e30f, l_r1 = 0.0f;

    float o_acc[32][4];
    #pragma unroll
    for (int id = 0; id < 32; ++id) {
        o_acc[id][0] = 0.0f; o_acc[id][1] = 0.0f;
        o_acc[id][2] = 0.0f; o_acc[id][3] = 0.0f;
    }

    const uint32_t warp_min_q_pos = desc.start_pos + q_block + warp_m;
    const bool     fp16_fast      = is_d256 && (desc.kv_dtype == OFLO_KV_FP16)
                                 && (((desc.k_cache_ptr | desc.v_cache_ptr) & 15ull) == 0ull);

    // 2. 2-Stage `cp.async` Double-Buffered FlashAttention-2 Main Loop
    if (kv_start_aligned < kv_block_hi) {
        const uint32_t kv_valid_0 = min(BC, kv_block_hi - kv_start_aligned);
        if (fp16_fast) {
            prefill_cp_async_fp16_d256(
                smem.sKV[0], reinterpret_cast<const uint16_t*>(k_pool), ptable,
                kv_start_aligned, kv_valid_0, desc.n_kv, kv_h, desc.page_tokens, warp, lane);
            cp_async_commit();
            cp_async_wait_group<0>();
        } else {
            prefill_load_kv_sync(
                smem.sKV[0], k_pool, k_sc, ptable,
                kv_start_aligned, kv_valid_0, head_dim, head_dim_pad16,
                desc.n_kv, kv_h, desc.page_tokens, desc.kv_dtype, tid);
        }
        __syncthreads();

        for (uint32_t kv_base = kv_start_aligned; kv_base < kv_block_hi; kv_base += BC) {
            const uint32_t kv_valid = min(BC, kv_block_hi - kv_base);

            // 2a. Issue V[kv_base] -> smem.sKV[1] asynchronously BEFORE Q@K^T!
            if (fp16_fast) {
                prefill_cp_async_fp16_d256(
                    smem.sKV[1], reinterpret_cast<const uint16_t*>(v_pool), ptable,
                    kv_base, kv_valid, desc.n_kv, kv_h, desc.page_tokens, warp, lane);
                cp_async_commit();
            }

            // 2b. Compute S[16, 32] = Q_reg[16, D] @ K[32, D]^T (ZERO Q SMEM loads!)
            float s_acc[4][4];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                s_acc[in][0] = 0.0f; s_acc[in][1] = 0.0f;
                s_acc[in][2] = 0.0f; s_acc[in][3] = 0.0f;
            }

            {
                const uint32_t k_ldm_roff = ((mat >> 1) << 3) + sub_r;
                const uint32_t k_ldm_swiz = (k_ldm_roff & 7u) << 3;
                const uint32_t k_ldm_coff = (mat & 1u) << 3;

                #pragma unroll
                for (uint32_t dk_idx = 0u; dk_idx < 16u; ++dk_idx) {
                    if (!is_d256 && dk_idx >= n_dk) break;
                    const uint32_t k_col_swiz = ((dk_idx << 4) + k_ldm_coff) ^ k_ldm_swiz;
                    const uint32_t a0 = q_reg[dk_idx][0];
                    const uint32_t a1 = q_reg[dk_idx][1];
                    const uint32_t a2 = q_reg[dk_idx][2];
                    const uint32_t a3 = q_reg[dk_idx][3];

                    uint32_t kb0, kb1, kb2, kb3;
                    ldmatrix_x4(kb0, kb1, kb2, kb3, &smem.sKV[0][k_ldm_roff][k_col_swiz]);
                    mma_m16n8k16_f16_f32(
                        s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
                        a0, a1, a2, a3, kb0, kb1,
                        s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
                    mma_m16n8k16_f16_f32(
                        s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
                        a0, a1, a2, a3, kb2, kb3,
                        s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);

                    ldmatrix_x4(kb0, kb1, kb2, kb3, &smem.sKV[0][16u + k_ldm_roff][k_col_swiz]);
                    mma_m16n8k16_f16_f32(
                        s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
                        a0, a1, a2, a3, kb0, kb1,
                        s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
                    mma_m16n8k16_f16_f32(
                        s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
                        a0, a1, a2, a3, kb2, kb3,
                        s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
                }
            }

            // 2c. Base-2 Online FP32 Softmax (`exp2f` = single MUFU.EX2) + 1:1 `F2FP` pack
            const float scale_log2e = desc.scale * kLog2E;
            const bool  has_softcap = (desc.logit_softcap > 0.0f);
            float row_max_r0 = -1e30f;
            float row_max_r1 = -1e30f;

            const bool need_mask = (desc.causal && (kv_base + BC > warp_min_q_pos))
                                 || (kv_base + BC > desc.kv_len)
                                 || (desc.sliding_window > 0u)
                                 || (q_block + warp_m + 16u > desc.q_len);

            if (!need_mask && !has_softcap) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    s_acc[in][0] *= scale_log2e;
                    s_acc[in][1] *= scale_log2e;
                    s_acc[in][2] *= scale_log2e;
                    s_acc[in][3] *= scale_log2e;
                    row_max_r0 = fmaxf(row_max_r0, fmaxf(s_acc[in][0], s_acc[in][1]));
                    row_max_r1 = fmaxf(row_max_r1, fmaxf(s_acc[in][2], s_acc[in][3]));
                }
            } else {
                const uint32_t r0_loc        = warp_m + gid;
                const uint32_t q_pos_r0      = desc.start_pos + q_block + r0_loc;
                const uint32_t q_pos_r1      = q_pos_r0 + 8u;
                const bool     r0_valid      = (q_block + r0_loc) < desc.q_len;
                const bool     r1_valid      = (q_block + r0_loc + 8u) < desc.q_len;
                const float    inv_softcap   = has_softcap ? (desc.scale / desc.logit_softcap) : 0.0f;
                const float    softcap_log2e = desc.logit_softcap * kLog2E;

                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const uint32_t pos0 = kv_base + in * 8u + tgrp * 2u;
                    const uint32_t pos1 = pos0 + 1u;

                    auto apply_mask_scale = [&] __device__ (float s, uint32_t pos, uint32_t q_pos, bool qv) -> float {
                        bool valid = qv && (pos < desc.kv_len);
                        if (desc.causal && pos > q_pos) valid = false;
                        if (desc.sliding_window > 0u && pos + desc.sliding_window <= q_pos) valid = false;
                        if (!valid) return -1e30f;
                        return has_softcap ? (tanhf(s * inv_softcap) * softcap_log2e) : (s * scale_log2e);
                    };

                    s_acc[in][0] = apply_mask_scale(s_acc[in][0], pos0, q_pos_r0, r0_valid);
                    s_acc[in][1] = apply_mask_scale(s_acc[in][1], pos1, q_pos_r0, r0_valid);
                    s_acc[in][2] = apply_mask_scale(s_acc[in][2], pos0, q_pos_r1, r1_valid);
                    s_acc[in][3] = apply_mask_scale(s_acc[in][3], pos1, q_pos_r1, r1_valid);

                    row_max_r0 = fmaxf(row_max_r0, fmaxf(s_acc[in][0], s_acc[in][1]));
                    row_max_r1 = fmaxf(row_max_r1, fmaxf(s_acc[in][2], s_acc[in][3]));
                }
            }

            row_max_r0 = quad_reduce_max(row_max_r0);
            row_max_r1 = quad_reduce_max(row_max_r1);

            const float m_new_r0 = fmaxf(m_r0, row_max_r0);
            const float m_new_r1 = fmaxf(m_r1, row_max_r1);
            const float alpha_r0 = (l_r0 > 0.0f && m_new_r0 > -1e29f) ? exp2f(m_r0 - m_new_r0) : 0.0f;
            const float alpha_r1 = (l_r1 > 0.0f && m_new_r1 > -1e29f) ? exp2f(m_r1 - m_new_r1) : 0.0f;

            if (!__all_sync(0xFFFFFFFFu, (alpha_r0 == 1.0f) & (alpha_r1 == 1.0f))) {
                #pragma unroll
                for (uint32_t id = 0u; id < 32u; ++id) {
                    if (is_d256 || id < n_d_tiles) {
                        o_acc[id][0] *= alpha_r0;
                        o_acc[id][1] *= alpha_r0;
                        o_acc[id][2] *= alpha_r1;
                        o_acc[id][3] *= alpha_r1;
                    }
                }
            }

            float p_sum_r0 = 0.0f;
            float p_sum_r1 = 0.0f;
            uint32_t p_frag[2][4];

            if (!need_mask) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const float p0 = exp2f(s_acc[in][0] - m_new_r0);
                    const float p1 = exp2f(s_acc[in][1] - m_new_r0);
                    const float p2 = exp2f(s_acc[in][2] - m_new_r1);
                    const float p3 = exp2f(s_acc[in][3] - m_new_r1);
                    p_sum_r0 += (p0 + p1);
                    p_sum_r1 += (p2 + p3);
                    const int ks = in >> 1;
                    const int hi = (in & 1) << 1;
                    p_frag[ks][hi + 0] = pack_f32x2_to_f16x2(p0, p1);
                    p_frag[ks][hi + 1] = pack_f32x2_to_f16x2(p2, p3);
                }
            } else {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const float p0 = (s_acc[in][0] > -1e29f) ? exp2f(s_acc[in][0] - m_new_r0) : 0.0f;
                    const float p1 = (s_acc[in][1] > -1e29f) ? exp2f(s_acc[in][1] - m_new_r0) : 0.0f;
                    const float p2 = (s_acc[in][2] > -1e29f) ? exp2f(s_acc[in][2] - m_new_r1) : 0.0f;
                    const float p3 = (s_acc[in][3] > -1e29f) ? exp2f(s_acc[in][3] - m_new_r1) : 0.0f;
                    p_sum_r0 += (p0 + p1);
                    p_sum_r1 += (p2 + p3);
                    const int ks = in >> 1;
                    const int hi = (in & 1) << 1;
                    p_frag[ks][hi + 0] = pack_f32x2_to_f16x2(p0, p1);
                    p_frag[ks][hi + 1] = pack_f32x2_to_f16x2(p2, p3);
                }
            }

            p_sum_r0 = quad_reduce_sum(p_sum_r0);
            p_sum_r1 = quad_reduce_sum(p_sum_r1);
            l_r0 = fmaf(alpha_r0, l_r0, p_sum_r0);
            l_r1 = fmaf(alpha_r1, l_r1, p_sum_r1);
            m_r0 = m_new_r0;
            m_r1 = m_new_r1;

            // 2d. Complete V[kv_base] load into smem.sKV[1] & release smem.sKV[0] for next K!
            if (fp16_fast) {
                cp_async_wait_group<0>();
            } else {
                prefill_load_kv_sync(
                    smem.sKV[1], v_pool, v_sc, ptable,
                    kv_base, kv_valid, head_dim, head_dim_pad16,
                    desc.n_kv, kv_h, desc.page_tokens, desc.kv_dtype, tid);
            }
            __syncthreads();

            // 2e. Issue NEXT K[kv_base + BC] -> smem.sKV[0] asynchronously BEFORE P@V!
            const uint32_t next_kv_base = kv_base + BC;
            const bool     has_next     = (next_kv_base < kv_block_hi);
            if (has_next && fp16_fast) {
                const uint32_t next_valid = min(BC, kv_block_hi - next_kv_base);
                prefill_cp_async_fp16_d256(
                    smem.sKV[0], reinterpret_cast<const uint16_t*>(k_pool), ptable,
                    next_kv_base, next_valid, desc.n_kv, kv_h, desc.page_tokens, warp, lane);
                cp_async_commit();
            }

            // 2f. Accumulate O[16, head_dim] += P[16, 32] @ V[32, head_dim]
            {
                const uint32_t v_ldm_roff = ((mat & 1u) << 3) + sub_r;
                const uint32_t v_ldm_swiz = (v_ldm_roff & 7u) << 3;
                const uint32_t v_ldm_cadd = (mat >> 1) << 3;

                #pragma unroll
                for (uint32_t id = 0u; id < 32u; id += 2u) {
                    if (!is_d256 && id >= n_d_tiles) break;
                    const uint32_t v_col_swiz = (id * 8u + v_ldm_cadd) ^ v_ldm_swiz;
                    uint32_t vb0, vb1, vb2, vb3;
                    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &smem.sKV[1][v_ldm_roff][v_col_swiz]);
                    mma_m16n8k16_f16_f32(
                        o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3],
                        p_frag[0][0], p_frag[0][1], p_frag[0][2], p_frag[0][3],
                        vb0, vb1,
                        o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3]);
                    if (is_d256 || (id + 1u < n_d_tiles)) {
                        mma_m16n8k16_f16_f32(
                            o_acc[id + 1u][0], o_acc[id + 1u][1], o_acc[id + 1u][2], o_acc[id + 1u][3],
                            p_frag[0][0], p_frag[0][1], p_frag[0][2], p_frag[0][3],
                            vb2, vb3,
                            o_acc[id + 1u][0], o_acc[id + 1u][1], o_acc[id + 1u][2], o_acc[id + 1u][3]);
                    }

                    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &smem.sKV[1][16u + v_ldm_roff][v_col_swiz]);
                    mma_m16n8k16_f16_f32(
                        o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3],
                        p_frag[1][0], p_frag[1][1], p_frag[1][2], p_frag[1][3],
                        vb0, vb1,
                        o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3]);
                    if (is_d256 || (id + 1u < n_d_tiles)) {
                        mma_m16n8k16_f16_f32(
                            o_acc[id + 1u][0], o_acc[id + 1u][1], o_acc[id + 1u][2], o_acc[id + 1u][3],
                            p_frag[1][0], p_frag[1][1], p_frag[1][2], p_frag[1][3],
                            vb2, vb3,
                            o_acc[id + 1u][0], o_acc[id + 1u][1], o_acc[id + 1u][2], o_acc[id + 1u][3]);
                    }
                }
            }

            // 2g. Complete next K load into smem.sKV[0] & release smem.sKV[1] for next V!
            if (has_next) {
                if (fp16_fast) {
                    cp_async_wait_group<0>();
                } else {
                    const uint32_t next_valid = min(BC, kv_block_hi - next_kv_base);
                    prefill_load_kv_sync(
                        smem.sKV[0], k_pool, k_sc, ptable,
                        next_kv_base, next_valid, head_dim, head_dim_pad16,
                        desc.n_kv, kv_h, desc.page_tokens, desc.kv_dtype, tid);
                }
                __syncthreads();
            }
        }
    }

    // 3. Finalize O = O / l and write to global memory (`float2` vectorized on D=256!)
    const float inv_l0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
    const float inv_l1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
    float* out_f32 = reinterpret_cast<float*>(desc.out_ptr);

    const uint32_t gq0 = q_block + warp_m + gid;
    const uint32_t gq1 = gq0 + 8u;

    if (is_d256 && ((desc.out_ptr & 7ull) == 0ull)) {
        if (gq0 < desc.q_len) {
            float* base0 = out_f32 + (static_cast<size_t>(gq0) * desc.n_head + h) * D_MAX;
            #pragma unroll
            for (uint32_t id = 0u; id < 32u; ++id) {
                const uint32_t d0 = id * 8u + tgrp * 2u;
                *reinterpret_cast<float2*>(base0 + d0) =
                    make_float2(o_acc[id][0] * inv_l0, o_acc[id][1] * inv_l0);
            }
        }
        if (gq1 < desc.q_len) {
            float* base1 = out_f32 + (static_cast<size_t>(gq1) * desc.n_head + h) * D_MAX;
            #pragma unroll
            for (uint32_t id = 0u; id < 32u; ++id) {
                const uint32_t d0 = id * 8u + tgrp * 2u;
                *reinterpret_cast<float2*>(base1 + d0) =
                    make_float2(o_acc[id][2] * inv_l1, o_acc[id][3] * inv_l1);
            }
        }
    } else {
        #pragma unroll
        for (uint32_t id = 0u; id < 32u; ++id) {
            if (id >= n_d_tiles) break;
            const uint32_t d0 = id * 8u + tgrp * 2u;
            const uint32_t d1 = d0 + 1u;
            if (gq0 < desc.q_len) {
                size_t base = (static_cast<size_t>(gq0) * desc.n_head + h) * desc.head_dim;
                if (d0 < head_dim) out_f32[base + d0] = o_acc[id][0] * inv_l0;
                if (d1 < head_dim) out_f32[base + d1] = o_acc[id][1] * inv_l0;
            }
            if (gq1 < desc.q_len) {
                size_t base = (static_cast<size_t>(gq1) * desc.n_head + h) * desc.head_dim;
                if (d0 < head_dim) out_f32[base + d0] = o_acc[id][2] * inv_l1;
                if (d1 < head_dim) out_f32[base + d1] = o_acc[id][3] * inv_l1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Split-KV Paged FlashAttention Decode Kernel (Phase 1: 4-Stage `cp.async` GQA-Fused)
//    Grid:  (n_splits, n_head, q_len)
//    Block: (head_dim.clamp(32, 256)) — 256 threads (8 warps) for Qwen4 head_dim=256
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void decode_splitkv_core(
    DecodeSmemRing4& smem,
    OfloFlashAttnDesc desc) {
    const uint32_t qi = blockIdx.z;
    if (qi >= desc.q_len || blockIdx.x >= desc.n_splits || blockIdx.y >= desc.n_head) return;

    // Fast path: Qwen4 `head_dim == 256`, 256 threads (8 warps), 16B-aligned KV pools
    if (desc.head_dim == 256u && blockDim.x == 256u &&
        ((desc.k_cache_ptr | desc.v_cache_ptr) & 15ull) == 0ull &&
        desc.n_kv > 0u && (desc.n_head % desc.n_kv) == 0u) {
        const uint32_t gqa_ratio = desc.n_head / desc.n_kv;

        // Adaptive GQA fusion factor G in {8, 4, 2, 1} dividing gqa_ratio tuned for RTX 5080 (84 SMs):
        //   * 64+ splits:                           G=8 -> 128+ CTAs (all 84 SMs busy, 1.0x DRAM/L2)
        //   * 32K (n_splits=32, n_head=16, n_kv=2): G=4 -> 128  CTAs (all 84 SMs busy, 4-tok ILP, 4x L2 save)
        //   *  4K (n_splits=16, n_head=16, n_kv=2): G=4 ->  64  CTAs (1 single wave, 0 tail, 4-tok ILP)
        //   *  8-split:                             G=2 ->  64  CTAs (1 single wave, 4 warps/head)
        //   *  4-split (forward.rs):                G=1 ->  64  CTAs (1 single wave, 8 warps/head)
        uint32_t G = 1u;
        if ((gqa_ratio & 7u) == 0u && (desc.n_splits * (desc.n_head >> 3)) >= 128u) {
            G = 8u;
        } else if ((gqa_ratio & 3u) == 0u && (desc.n_splits * (desc.n_head >> 2)) >= 64u) {
            G = 4u;
        } else if ((gqa_ratio & 1u) == 0u && (desc.n_splits * (desc.n_head >> 1)) >= 64u) {
            G = 2u;
        }

        const uint32_t groups_total = desc.n_head / G;
        const uint32_t active_total = desc.n_splits * groups_total;
        const uint32_t cid          = blockIdx.y * desc.n_splits + blockIdx.x;
        if (cid >= active_total) return;

        // GQA-contiguous CTA mapping: all groups of the same (sp, kv_h) run concurrently in L2!
        const uint32_t groups_per_kv = gqa_ratio / G;
        const uint32_t g_in_kv       = cid % groups_per_kv;
        const uint32_t tmp           = cid / groups_per_kv;
        const uint32_t kv_h          = tmp % desc.n_kv;
        const uint32_t sp            = tmp / desc.n_kv;
        const uint32_t h_base        = kv_h * gqa_ratio + g_in_kv * G;

        switch (desc.kv_dtype) {
            case OFLO_KV_FP16:
                decode_dispatch_g_typed<OFLO_KV_FP16>(smem, desc, G, sp, kv_h, h_base, qi);
                return;
            case OFLO_KV_BF16:
                decode_dispatch_g_typed<OFLO_KV_BF16>(smem, desc, G, sp, kv_h, h_base, qi);
                return;
            case OFLO_KV_FP8_E4M3:
                decode_dispatch_g_typed<OFLO_KV_FP8_E4M3>(smem, desc, G, sp, kv_h, h_base, qi);
                return;
            case OFLO_KV_Q8_0:
                decode_dispatch_g_typed<OFLO_KV_Q8_0>(smem, desc, G, sp, kv_h, h_base, qi);
                return;
            default:
                return;
        }
    }

    // General fallback for arbitrary `head_dim <= 256`
    const uint32_t sp = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t d  = threadIdx.x;
    if (d >= desc.head_dim) return;

    const uint32_t gqa_ratio = desc.n_head / desc.n_kv;
    const uint32_t kv_h      = h / gqa_ratio;

    const size_t q_off = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + d;
    const float q_val = desc.q_is_fp16
        ? fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(desc.q_ptr)[q_off])
        : reinterpret_cast<const float*>(desc.q_ptr)[q_off];

    const uint32_t q_pos  = desc.start_pos + qi;
    const uint32_t kv_end = desc.causal ? min(desc.kv_len, q_pos + 1u) : desc.kv_len;
    const uint32_t kv_min = (desc.sliding_window > 0u && kv_end > desc.sliding_window)
        ? (kv_end - desc.sliding_window)
        : 0u;

    const uint32_t total_span = (kv_end > kv_min) ? (kv_end - kv_min) : 0u;
    const uint32_t per_split  = (total_span + desc.n_splits - 1u) / desc.n_splits;
    const uint32_t sp_beg     = kv_min + sp * per_split;
    const uint32_t sp_end     = min(kv_end, sp_beg + per_split);

    const void*     k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void*     v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc   = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc   = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    for (uint32_t pos = sp_beg; pos < sp_end; ++pos) {
        const uint32_t lpage = pos / desc.page_tokens;
        const uint32_t pslot = pos % desc.page_tokens;
        const uint32_t ppage = __ldg(ptable + lpage);
        const size_t head_slot =
            (static_cast<size_t>(ppage) * desc.page_tokens + pslot) * desc.n_kv + kv_h;
        const size_t elem_off = head_slot * desc.head_dim + d;

        float k_val = load_kv_elem_f32(k_pool, elem_off, k_sc, head_slot, desc.kv_dtype);
        float v_val = load_kv_elem_f32(v_pool, elem_off, v_sc, head_slot, desc.kv_dtype);
        float qk = cta_reduce_sum_256(q_val * k_val) * desc.scale;

        if (desc.logit_softcap > 0.0f) {
            qk = tanhf(qk / desc.logit_softcap) * desc.logit_softcap;
        }
        qk *= kLog2E;

        float m_new = fmaxf(m_run, qk);
        float alpha = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;
        float p     = exp2f(qk - m_new);
        float l_new = fmaf(alpha, l_run, p);

        o_acc = fmaf(alpha, o_acc, p * v_val);
        m_run = m_new;
        l_run = l_new;
    }

    const size_t partial_head_idx = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits + sp;
    float* part_o   = reinterpret_cast<float*>(desc.split_partial_o_ptr);
    float* part_lse = reinterpret_cast<float*>(desc.split_partial_lse_ptr);

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    part_o[partial_head_idx * desc.head_dim + d] = o_acc * inv_l;
    if (d == 0u) {
        part_lse[partial_head_idx * 2u + 0u] = (l_run > 0.0f) ? (m_run * kInvLog2E) : -1e30f;
        part_lse[partial_head_idx * 2u + 1u] = l_run;
    }
}

extern "C" __global__ void oflo_flash_attn_decode_splitkv_sm120(OfloFlashAttnDesc desc) {
    __shared__ DecodeSmemRing4 smem;
    decode_splitkv_core(smem, desc);
}

// Device-indirect pos_dev variant: reads current decode token position from GPU memory so
// GQA split-KV decode captures directly inside per-layer CUDA Graphs (0 host param updates).
extern "C" __global__ void oflo_flash_attn_decode_splitkv_posdev_sm120(
    OfloFlashAttnDesc desc,
    const uint32_t* __restrict__ pos_dev) {
    __shared__ DecodeSmemRing4 smem;
    if (pos_dev != nullptr) {
        const uint32_t cur_pos = __ldg(pos_dev);
        desc.start_pos = cur_pos;
        desc.kv_len    = cur_pos + desc.q_len;
    }
    decode_splitkv_core(smem, desc);
}

// ---------------------------------------------------------------------------
// 3. Split-KV Reduce Kernel (Phase 2: Warp-Precomputed LSE + 4-Stripe `float4` LDG.E.128)
//    Grid:  (q_len, n_head)
//    Block: (head_dim.clamp(32, 256))
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_flash_attn_splitkv_reduce_sm120(OfloFlashAttnDesc desc) {
    const uint32_t qi  = blockIdx.x;
    const uint32_t h   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (qi >= desc.q_len || h >= desc.n_head) return;

    const float* part_o   = reinterpret_cast<const float*>(desc.split_partial_o_ptr);
    const float* part_lse = reinterpret_cast<const float*>(desc.split_partial_lse_ptr);
    const size_t base_sp  = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits;

    if (desc.n_splits <= 256u) {
        __shared__ float  s_w[256];
        __shared__ float4 s_acc[4][64];

        if (tid < 32u) {
            float m_loc = -1e30f;
            for (uint32_t sp = tid; sp < desc.n_splits; sp += 32u) {
                const float l_sp = __ldg(part_lse + (base_sp + sp) * 2u + 1u);
                if (l_sp > 0.0f) {
                    const float m_sp = __ldg(part_lse + (base_sp + sp) * 2u + 0u);
                    m_loc = fmaxf(m_loc, m_sp);
                }
            }
            const float m_global = warp_reduce_max(m_loc);

            float l_loc = 0.0f;
            for (uint32_t sp = tid; sp < desc.n_splits; sp += 32u) {
                const float l_sp = __ldg(part_lse + (base_sp + sp) * 2u + 1u);
                float w = 0.0f;
                if (l_sp > 0.0f) {
                    const float m_sp = __ldg(part_lse + (base_sp + sp) * 2u + 0u);
                    w = l_sp * exp2f((m_sp - m_global) * kLog2E);
                }
                s_w[sp] = w;
                l_loc += w;
            }
            const float l_sum = warp_reduce_sum(l_loc);
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            for (uint32_t sp = tid; sp < desc.n_splits; sp += 32u) {
                s_w[sp] *= inv_l;
            }
        }
        __syncthreads();

        if (desc.head_dim == 256u && blockDim.x == 256u &&
            ((desc.split_partial_o_ptr | desc.out_ptr) & 15ull) == 0ull) {
            const uint32_t stripe  = tid >> 6;  // 0..3
            const uint32_t vec_idx = tid & 63u; // 0..63 (64 x float4 = 256 floats)
            const float4* po4 = reinterpret_cast<const float4*>(part_o + base_sp * 256u);

            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t sp = stripe; sp < desc.n_splits; sp += 4u) {
                const float w = s_w[sp];
                if (w != 0.0f) {
                    const float4 v = __ldg(po4 + static_cast<size_t>(sp) * 64u + vec_idx);
                    acc.x = fmaf(w, v.x, acc.x);
                    acc.y = fmaf(w, v.y, acc.y);
                    acc.z = fmaf(w, v.z, acc.z);
                    acc.w = fmaf(w, v.w, acc.w);
                }
            }
            s_acc[stripe][vec_idx] = acc;
            __syncthreads();

            if (tid < 64u) {
                float4 a0 = s_acc[0][tid];
                float4 a1 = s_acc[1][tid];
                float4 a2 = s_acc[2][tid];
                float4 a3 = s_acc[3][tid];
                float4 tot = make_float4(
                    (a0.x + a1.x) + (a2.x + a3.x),
                    (a0.y + a1.y) + (a2.y + a3.y),
                    (a0.z + a1.z) + (a2.z + a3.z),
                    (a0.w + a1.w) + (a2.w + a3.w));
                const size_t out_off = (static_cast<size_t>(qi) * desc.n_head + h) * 64u + tid;
                reinterpret_cast<float4*>(desc.out_ptr)[out_off] = tot;
            }
            return;
        }

        if (tid < desc.head_dim) {
            float o_sum = 0.0f;
            for (uint32_t sp = 0u; sp < desc.n_splits; ++sp) {
                const float w = s_w[sp];
                if (w != 0.0f) {
                    o_sum = fmaf(w, __ldg(part_o + (base_sp + sp) * desc.head_dim + tid), o_sum);
                }
            }
            const size_t out_off = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + tid;
            reinterpret_cast<float*>(desc.out_ptr)[out_off] = o_sum;
        }
        return;
    }

    // Fallback for n_splits > 256
    if (tid >= desc.head_dim) return;
    float m_global = -1e30f;
    for (uint32_t sp = 0u; sp < desc.n_splits; ++sp) {
        const float l_sp = __ldg(part_lse + (base_sp + sp) * 2u + 1u);
        if (l_sp > 0.0f) {
            m_global = fmaxf(m_global, __ldg(part_lse + (base_sp + sp) * 2u + 0u));
        }
    }

    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (uint32_t sp = 0u; sp < desc.n_splits; ++sp) {
        const float m_sp = __ldg(part_lse + (base_sp + sp) * 2u + 0u);
        const float l_sp = __ldg(part_lse + (base_sp + sp) * 2u + 1u);
        if (l_sp > 0.0f) {
            const float w = l_sp * exp2f((m_sp - m_global) * kLog2E);
            l_sum += w;
            o_sum = fmaf(w, __ldg(part_o + (base_sp + sp) * desc.head_dim + tid), o_sum);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const size_t out_off = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + tid;
    reinterpret_cast<float*>(desc.out_ptr)[out_off] = o_sum * inv_l;
}
