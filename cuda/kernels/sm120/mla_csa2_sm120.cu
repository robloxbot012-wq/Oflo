// Oflo v8 Blackwell sm_120 Absorbed DeepSeek-V3/V4 MLA & CSA2 Sparse Indexer Kernels
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict sm_120a / sm_121a / compute_120 purity).
// - ZERO register spills (`STACK:0 LOCAL:0`, `STL=0 LDL=0`) across ALL 6 kernels.
// - NEVER materializes decompressed `[H, D]` K or V tensors in global memory or SMEM!
//   All attention operates directly in compressed latent space (`c_KV` rank 512 + `k_pe` dim 64).
//
// Kernels:
// 1. `oflo_mla_decode_sm120` (Drop-in C-ABI preserved for `dispatch.rs`):
//      8-token tiled `cp.async.cg` / `LDG.128` online `exp2f` softmax with 1 barrier per 8 tokens
//      (16x fewer barriers than scalar 1-token loop) for `rank=512, rope_dim=64`, plus generic fallback.
// 2. `oflo_mla_decode_splitkv_sm120` (Additive Blackwell Tensor Core Split-KV Decode):
//      Packs `H_TILE = 16` query heads into `mma.sync.aligned.m16n8k16.f32.f16.f16.f32` (16x KV BW
//      amplification across MQA-128 latent cache, ZERO V loads because `V === c_KV` in SMEM!),
//      2-stage `cp.async.cg` double-buffered 16-token pages (`46.1 KiB < 48 KiB`), supporting BOTH
//      flat and `MlaCache` 16-token paged layouts, dense & CSA2 sparse, FP16 / BF16 / FP8 E4M3 / FP32.
// 3. `oflo_mla_splitkv_reduce_sm120` (Additive `float4` Split-KV Log-Sum-Exp Reducer).
// 4. `oflo_mla_prefill_sm120` (Additive Blackwell Tensor Core Tiled Causal Latent FlashAttention):
//      Packs `Br = 16` causal query tokens into `mma.m16n8k16.f32.f16.f16.f32` over 2-stage
//      `cp.async.cg` `Bc = 16` latent pages with reverse-causal head-grouped scheduling.
// 5. `oflo_csa2_indexer_score_sm120` (Drop-in C-ABI preserved for `dispatch.rs`):
//      SMEM-cached `q_idx` + 1-warp-per-token coalesced `LDG.128` (`float4`) dot products.
// 6. `oflo_csa2_select_topk_sm120` (Additive GPU-Resident Deterministic CSA2 Top-K Selector):
//      4-pass 8-bit IEEE-754 order-preserving radix histogram (`1.1 KiB` SMEM) + ascending-pos
//      prefix compaction preserving sinks + local window + bit-exact descending-score / ascending-pos
//      tie-break and emitting strictly ascending `uint32_t` indices (supports `top_k <= 2048+`).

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

constexpr float    kLog2E            = 1.4426950408889634074f;
constexpr uint32_t kMlaRank          = 512u;
constexpr uint32_t kMlaRope          = 64u;
constexpr uint32_t kMlaDtypeF32      = 4u; // Flat/paged FP32 (distinct from OFLO_KV_Q8_0 = 3)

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

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2_div32(uint16_t two_fp8) {
    const uint32_t h2_bits = cvt_e4m3x2_to_f16x2(two_fp8);
    // Exact power-of-two scale 1/32 maps all OCP FP8 E4M3 values [2^-9..448] to 0-ULP exact normal FP16 [2^-14..14]!
    const __half2 h2  = *reinterpret_cast<const __half2*>(&h2_bits);
    const __half2 sc  = __half2half2(__float2half_rn(0.03125f));
    const __half2 out = __hmul2(h2, sc);
    return *reinterpret_cast<const uint32_t*>(&out);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t b2_bits) {
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&b2_bits);
    float2 f2 = __bfloat1622float2(b2);
    return pack_f32x2_to_f16x2(f2.x, f2.y);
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

__device__ __forceinline__ float sub16_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 16);
    return v;
}

__device__ __forceinline__ float sub16_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1, 16));
    return v;
}

__device__ __forceinline__ float mla_block_sum_f32_generic(float val, float* smem_warps) {
    const int lane   = threadIdx.x & 31;
    const int wid    = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem_warps[wid] = val;
    __syncthreads();
    float tot = (lane < nwarps) ? smem_warps[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    return tot;
}

// ---------------------------------------------------------------------------
// Shared Tensor Core MLA Tile State (`46,144 B < 49,152 B` static SMEM limit)
//   - Used by BOTH `oflo_mla_decode_splitkv_sm120` (16 heads x 16 KV tokens)
//     AND `oflo_mla_prefill_sm120` (16 causal Q tokens x 16 KV tokens).
//   - `sK[2][16][512]` & `sKpe[2][16][64]`: 2-stage double-buffered XOR-swizzled FP16.
//   - `sP[16][24]`: padded stride 24 halves (48B, 16B-aligned, 0 bank conflicts on ldmatrix.x4).
// ---------------------------------------------------------------------------
struct alignas(16) MlaTcSmem {
    uint16_t sK[2][16][512];   // 32,768 B
    uint16_t sKpe[2][16][64];  //  4,096 B
    float    sPart[8][16][16]; //  8,192 B
    uint16_t sP[16][24];       //    768 B
    uint32_t sPos[2][16];      //    128 B
    float    sScCkv[2][16];    //    128 B (1.0f for FP16/BF16/F32; 32.0f * scale_ckv for FP8 E4M3)
    float    sScKr[2][16];     //    128 B (1.0f for FP16/BF16/F32; 32.0f * scale_kr  for FP8 E4M3)
    float    sM[16];           //     64 B
    float    sL[16];           //     64 B
    float    sAlpha[16];       //     64 B
}; // Total = 46,400 B (45.31 KiB < 48 KiB static SMEM limit)

// Fast pointer resolver without scale loads (scales loaded ONCE by tid < 16 in FP8 path!)
__device__ __forceinline__ void mla_resolve_tok_ptrs_only(
    const void*     ckv_or_paged_base,
    const void*     kpe_flat_or_null,
    const uint32_t* page_table,
    uint32_t        page_stride_bytes,
    uint32_t        tok_stride_bytes,
    uint32_t        pos,
    uint32_t        kv_dtype,
    const void*&    ckv_ptr,
    const void*&    kpe_ptr) {
    if (page_table != nullptr) {
        const uint32_t page_id = __ldg(page_table + (pos >> 4));
        const uint32_t slot    = pos & 15u;
        const uint8_t* tbase   = reinterpret_cast<const uint8_t*>(ckv_or_paged_base)
                               + static_cast<size_t>(page_id) * page_stride_bytes
                               + static_cast<size_t>(slot) * tok_stride_bytes;
        ckv_ptr = tbase;
        if (kv_dtype == OFLO_KV_FP8_E4M3) {
            kpe_ptr = tbase + kMlaRank;
        } else if (kv_dtype == kMlaDtypeF32) {
            kpe_ptr = tbase + kMlaRank * 4u;
        } else {
            kpe_ptr = tbase + kMlaRank * 2u;
        }
    } else {
        if (kv_dtype == OFLO_KV_FP8_E4M3) {
            ckv_ptr = reinterpret_cast<const uint8_t*>(ckv_or_paged_base) + static_cast<size_t>(pos) * kMlaRank;
            kpe_ptr = reinterpret_cast<const uint8_t*>(kpe_flat_or_null)  + static_cast<size_t>(pos) * kMlaRope;
        } else if (kv_dtype == kMlaDtypeF32) {
            ckv_ptr = reinterpret_cast<const float*>(ckv_or_paged_base) + static_cast<size_t>(pos) * kMlaRank;
            kpe_ptr = reinterpret_cast<const float*>(kpe_flat_or_null)  + static_cast<size_t>(pos) * kMlaRope;
        } else {
            ckv_ptr = reinterpret_cast<const uint16_t*>(ckv_or_paged_base) + static_cast<size_t>(pos) * kMlaRank;
            kpe_ptr = reinterpret_cast<const uint16_t*>(kpe_flat_or_null)  + static_cast<size_t>(pos) * kMlaRope;
        }
    }
}

// Resolve physical byte pointer + FP8 dual FP16 scales (used once per token by `tid < 16`).
__device__ __forceinline__ void mla_resolve_tok_ptrs(
    const void*     ckv_or_paged_base,
    const void*     kpe_flat_or_null,
    const uint16_t* flat_scales_or_null,
    const uint32_t* page_table,
    uint32_t        page_stride_bytes,
    uint32_t        tok_stride_bytes,
    uint32_t        pos,
    uint32_t        kv_dtype,
    const void*&    ckv_ptr,
    const void*&    kpe_ptr,
    float&          sc_ckv,
    float&          sc_kr) {
    sc_ckv = 1.0f;
    sc_kr  = 1.0f;
    if (page_table != nullptr) {
        const uint32_t page_id = __ldg(page_table + (pos >> 4));
        const uint32_t slot    = pos & 15u;
        const uint8_t* tbase   = reinterpret_cast<const uint8_t*>(ckv_or_paged_base)
                               + static_cast<size_t>(page_id) * page_stride_bytes
                               + static_cast<size_t>(slot) * tok_stride_bytes;
        ckv_ptr = tbase;
        if (kv_dtype == OFLO_KV_FP8_E4M3) {
            kpe_ptr = tbase + kMlaRank;
            sc_ckv  = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tbase + kMlaRank + kMlaRope)));
            sc_kr   = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tbase + kMlaRank + kMlaRope + 2u)));
        } else if (kv_dtype == kMlaDtypeF32) {
            kpe_ptr = tbase + kMlaRank * 4u;
        } else {
            kpe_ptr = tbase + kMlaRank * 2u;
        }
    } else {
        if (kv_dtype == OFLO_KV_FP8_E4M3) {
            ckv_ptr = reinterpret_cast<const uint8_t*>(ckv_or_paged_base) + static_cast<size_t>(pos) * kMlaRank;
            kpe_ptr = reinterpret_cast<const uint8_t*>(kpe_flat_or_null)  + static_cast<size_t>(pos) * kMlaRope;
            if (flat_scales_or_null != nullptr) {
                sc_ckv = fp16_bits_to_f32(__ldg(flat_scales_or_null + static_cast<size_t>(pos) * 2u + 0u));
                sc_kr  = fp16_bits_to_f32(__ldg(flat_scales_or_null + static_cast<size_t>(pos) * 2u + 1u));
            }
        } else if (kv_dtype == kMlaDtypeF32) {
            ckv_ptr = reinterpret_cast<const float*>(ckv_or_paged_base) + static_cast<size_t>(pos) * kMlaRank;
            kpe_ptr = reinterpret_cast<const float*>(kpe_flat_or_null)  + static_cast<size_t>(pos) * kMlaRope;
        } else {
            ckv_ptr = reinterpret_cast<const uint16_t*>(ckv_or_paged_base) + static_cast<size_t>(pos) * kMlaRank;
            kpe_ptr = reinterpret_cast<const uint16_t*>(kpe_flat_or_null)  + static_cast<size_t>(pos) * kMlaRope;
        }
    }
}

// Fast 2-stage async FP16 `cp.async.cg.16` loader for a 16-token KV tile (256 threads).
// Issues 4 contiguous 16B async copies per thread for `c_KV` + 1 for `k_pe` (tid < 128).
__device__ __forceinline__ void mla_cp_async_fp16_tile16(
    MlaTcSmem&      smem,
    uint32_t        stage,
    const void*     ckv_or_paged_base,
    const void*     kpe_flat_or_null,
    const uint32_t* page_table,
    const uint32_t* sparse_row,
    uint32_t        page_stride_bytes,
    uint32_t        tok_stride_bytes,
    uint32_t        step_base,
    uint32_t        step_end,
    uint32_t        kv_len,
    uint32_t        tid) {
    // 1. Resolve all 16 token positions into `sPos[stage]` (16 threads, coalesced)
    if (tid < 16u) {
        const uint32_t st = step_base + tid;
        uint32_t pos = 0xFFFFFFFFu;
        if (st < step_end) {
            pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
            if (pos >= kv_len) pos = 0xFFFFFFFFu;
        }
        smem.sPos[stage][tid]   = pos;
        smem.sScCkv[stage][tid] = 1.0f;
        smem.sScKr[stage][tid]  = 1.0f;
    }

    // 2. Load 16 tokens x 512 FP16 `c_KV` (`64` 16B chunks/row, 4 rows/thread = 100% coalesced!)
    const uint32_t c_k = tid & 63u;
    const uint32_t r0  = tid >> 6; // 0..3
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t r  = r0 + i * 4u;
        const uint32_t st = step_base + r;
        uint32_t pos = 0xFFFFFFFFu;
        if (st < step_end) {
            pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
            if (pos >= kv_len) pos = 0xFFFFFFFFu;
        }
        void* dst = &smem.sK[stage][r][(c_k ^ (r & 7u)) * 8u];
        if (pos != 0xFFFFFFFFu) {
            const void* ckv_ptr = nullptr;
            const void* kpe_ptr = nullptr;
            float sc0, sc1;
            mla_resolve_tok_ptrs(
                ckv_or_paged_base, kpe_flat_or_null, nullptr, page_table,
                page_stride_bytes, tok_stride_bytes, pos, OFLO_KV_FP16,
                ckv_ptr, kpe_ptr, sc0, sc1);
            cp_async_cg_16(dst, reinterpret_cast<const uint16_t*>(ckv_ptr) + c_k * 8u);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    // 3. Load 16 tokens x 64 FP16 `k_pe` (`8` 16B chunks/row, `tid < 128`)
    if (tid < 128u) {
        const uint32_t r  = tid >> 3;
        const uint32_t c  = tid & 7u;
        const uint32_t st = step_base + r;
        uint32_t pos = 0xFFFFFFFFu;
        if (st < step_end) {
            pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
            if (pos >= kv_len) pos = 0xFFFFFFFFu;
        }
        void* dst = &smem.sKpe[stage][r][(c ^ (r & 7u)) * 8u];
        if (pos != 0xFFFFFFFFu) {
            const void* ckv_ptr = nullptr;
            const void* kpe_ptr = nullptr;
            float sc0, sc1;
            mla_resolve_tok_ptrs(
                ckv_or_paged_base, kpe_flat_or_null, nullptr, page_table,
                page_stride_bytes, tok_stride_bytes, pos, OFLO_KV_FP16,
                ckv_ptr, kpe_ptr, sc0, sc1);
            cp_async_cg_16(dst, reinterpret_cast<const uint16_t*>(kpe_ptr) + c * 8u);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Synchronous typed loader for BF16, FP8 E4M3 (dual per-token FP16 scales), FP32, or unaligned FP16.
__device__ __forceinline__ void mla_load_typed_tile16_sync(
    MlaTcSmem&      smem,
    uint32_t        stage,
    const void*     ckv_or_paged_base,
    const void*     kpe_flat_or_null,
    const uint16_t* flat_scales_or_null,
    const uint32_t* page_table,
    const uint32_t* sparse_row,
    uint32_t        page_stride_bytes,
    uint32_t        tok_stride_bytes,
    uint32_t        step_base,
    uint32_t        step_end,
    uint32_t        kv_len,
    uint32_t        kv_dtype,
    uint32_t        tid) {
    if (tid < 16u) {
        const uint32_t st = step_base + tid;
        uint32_t pos = 0xFFFFFFFFu;
        float sc_ckv = 1.0f;
        float sc_kr  = 1.0f;
        if (st < step_end) {
            pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
            if (pos >= kv_len) {
                pos = 0xFFFFFFFFu;
            } else if (kv_dtype == OFLO_KV_FP8_E4M3) {
                const void* c_tmp = nullptr;
                const void* k_tmp = nullptr;
                mla_resolve_tok_ptrs(
                    ckv_or_paged_base, kpe_flat_or_null, flat_scales_or_null, page_table,
                    page_stride_bytes, tok_stride_bytes, pos, kv_dtype,
                    c_tmp, k_tmp, sc_ckv, sc_kr);
                sc_ckv *= 32.0f;
                sc_kr  *= 32.0f;
            }
        }
        smem.sPos[stage][tid]   = pos;
        smem.sScCkv[stage][tid] = sc_ckv;
        smem.sScKr[stage][tid]  = sc_kr;
    }

    auto load_8_to_u4 = [&] __device__ (const void* base, uint32_t chunk) -> uint4 {
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        if (kv_dtype == OFLO_KV_FP16) {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(base) + chunk * 8u;
            out.x = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 16);
            out.y = static_cast<uint32_t>(s[2]) | (static_cast<uint32_t>(s[3]) << 16);
            out.z = static_cast<uint32_t>(s[4]) | (static_cast<uint32_t>(s[5]) << 16);
            out.w = static_cast<uint32_t>(s[6]) | (static_cast<uint32_t>(s[7]) << 16);
        } else if (kv_dtype == OFLO_KV_BF16) {
            uint4 raw = ldg_cs_u128(reinterpret_cast<const uint16_t*>(base) + chunk * 8u);
            out.x = bf16x2_to_f16x2(raw.x);
            out.y = bf16x2_to_f16x2(raw.y);
            out.z = bf16x2_to_f16x2(raw.z);
            out.w = bf16x2_to_f16x2(raw.w);
        } else if (kv_dtype == OFLO_KV_FP8_E4M3) {
            const uint2 raw = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const uint8_t*>(base) + chunk * 8u);
            out.x = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.x & 0xFFFFu));
            out.y = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.x >> 16));
            out.z = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.y & 0xFFFFu));
            out.w = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.y >> 16));
        } else {
            // kMlaDtypeF32
            const float* f = reinterpret_cast<const float*>(base) + chunk * 8u;
            const float4 f0 = *reinterpret_cast<const float4*>(f + 0u);
            const float4 f1 = *reinterpret_cast<const float4*>(f + 4u);
            out.x = pack_f32x2_to_f16x2(f0.x, f0.y);
            out.y = pack_f32x2_to_f16x2(f0.z, f0.w);
            out.z = pack_f32x2_to_f16x2(f1.x, f1.y);
            out.w = pack_f32x2_to_f16x2(f1.z, f1.w);
        }
        return out;
    };

    const uint32_t c_k = tid & 63u;
    const uint32_t r0  = tid >> 6;
    if (kv_dtype == OFLO_KV_FP8_E4M3) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r  = r0 + i * 4u;
            const uint32_t st = step_base + r;
            uint32_t pos = 0xFFFFFFFFu;
            if (st < step_end) {
                pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
                if (pos >= kv_len) pos = 0xFFFFFFFFu;
            }
            uint4 data = make_uint4(0u, 0u, 0u, 0u);
            if (pos != 0xFFFFFFFFu) {
                const uint8_t* c_ptr = (page_table != nullptr)
                    ? (reinterpret_cast<const uint8_t*>(ckv_or_paged_base)
                       + static_cast<size_t>(__ldg(page_table + (pos >> 4))) * page_stride_bytes
                       + static_cast<size_t>(pos & 15u) * tok_stride_bytes)
                    : (reinterpret_cast<const uint8_t*>(ckv_or_paged_base) + static_cast<size_t>(pos) * kMlaRank);
                const uint2 raw = *reinterpret_cast<const uint2*>(c_ptr + c_k * 8u);
                data.x = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.x & 0xFFFFu));
                data.y = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.x >> 16));
                data.z = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.y & 0xFFFFu));
                data.w = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.y >> 16));
            }
            *reinterpret_cast<uint4*>(&smem.sK[stage][r][(c_k ^ (r & 7u)) * 8u]) = data;
        }
        if (tid < 128u) {
            const uint32_t r  = tid >> 3;
            const uint32_t c  = tid & 7u;
            const uint32_t st = step_base + r;
            uint32_t pos = 0xFFFFFFFFu;
            if (st < step_end) {
                pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
                if (pos >= kv_len) pos = 0xFFFFFFFFu;
            }
            uint4 data = make_uint4(0u, 0u, 0u, 0u);
            if (pos != 0xFFFFFFFFu) {
                const uint8_t* k_ptr = (page_table != nullptr)
                    ? (reinterpret_cast<const uint8_t*>(ckv_or_paged_base)
                       + static_cast<size_t>(__ldg(page_table + (pos >> 4))) * page_stride_bytes
                       + static_cast<size_t>(pos & 15u) * tok_stride_bytes + kMlaRank)
                    : (reinterpret_cast<const uint8_t*>(kpe_flat_or_null) + static_cast<size_t>(pos) * kMlaRope);
                const uint2 raw = *reinterpret_cast<const uint2*>(k_ptr + c * 8u);
                data.x = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.x & 0xFFFFu));
                data.y = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.x >> 16));
                data.z = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.y & 0xFFFFu));
                data.w = cvt_e4m3x2_to_f16x2_div32(static_cast<uint16_t>(raw.y >> 16));
            }
            *reinterpret_cast<uint4*>(&smem.sKpe[stage][r][(c ^ (r & 7u)) * 8u]) = data;
        }
        return;
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t r  = r0 + i * 4u;
        const uint32_t st = step_base + r;
        uint32_t pos = 0xFFFFFFFFu;
        if (st < step_end) {
            pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
            if (pos >= kv_len) pos = 0xFFFFFFFFu;
        }
        uint4 data = make_uint4(0u, 0u, 0u, 0u);
        if (pos != 0xFFFFFFFFu) {
            const void* ckv_ptr = nullptr;
            const void* kpe_ptr = nullptr;
            mla_resolve_tok_ptrs_only(
                ckv_or_paged_base, kpe_flat_or_null, page_table,
                page_stride_bytes, tok_stride_bytes, pos, kv_dtype,
                ckv_ptr, kpe_ptr);
            data = load_8_to_u4(ckv_ptr, c_k);
        }
        *reinterpret_cast<uint4*>(&smem.sK[stage][r][(c_k ^ (r & 7u)) * 8u]) = data;
    }

    if (tid < 128u) {
        const uint32_t r  = tid >> 3;
        const uint32_t c  = tid & 7u;
        const uint32_t st = step_base + r;
        uint32_t pos = 0xFFFFFFFFu;
        if (st < step_end) {
            pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
            if (pos >= kv_len) pos = 0xFFFFFFFFu;
        }
        uint4 data = make_uint4(0u, 0u, 0u, 0u);
        if (pos != 0xFFFFFFFFu) {
            const void* ckv_ptr = nullptr;
            const void* kpe_ptr = nullptr;
            mla_resolve_tok_ptrs_only(
                ckv_or_paged_base, kpe_flat_or_null, page_table,
                page_stride_bytes, tok_stride_bytes, pos, kv_dtype,
                ckv_ptr, kpe_ptr);
            data = load_8_to_u4(kpe_ptr, c);
        }
        *reinterpret_cast<uint4*>(&smem.sKpe[stage][r][(c ^ (r & 7u)) * 8u]) = data;
    }
}

// Shared Tensor Core MLA main-loop body (`M = 16`, `Bc = 16`, `D = 512`, `R = 64`, 8 warps):
//   - `IsCausal = false`: Split-KV Decode (16 heads attend to identical KV split)
//   - `IsCausal = true` : Tiled Causal Prefill (16 query tokens of 1 head with `pos <= q_start + r`)
template <bool IsCausal>
__device__ __forceinline__ void mla_tc_run_loop(
    MlaTcSmem&      smem,
    const uint32_t  q_reg[4][4],
    const uint32_t  qpe_reg[4],
    const void*     ckv_or_paged_base,
    const void*     kpe_flat_or_null,
    const uint16_t* flat_scales_or_null,
    const uint32_t* page_table,
    const uint32_t* sparse_row,
    uint32_t        page_stride_bytes,
    uint32_t        tok_stride_bytes,
    uint32_t        step_start,
    uint32_t        step_end,
    uint32_t        kv_len,
    uint32_t        kv_dtype,
    uint32_t        valid_rows,
    uint32_t        q_start_pos,
    float           scale_log2e,
    uint32_t        tid,
    uint32_t        wid,
    uint32_t        lane,
    float           o_acc[8][4]) {
    const uint32_t warp_d = wid * 64u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tgrp   = lane & 3u;
    const uint32_t mat    = lane >> 3;
    const uint32_t sub_r  = lane & 7u;

    const uint32_t k_row  = ((mat >> 1) << 3) + sub_r;
    const uint32_t k_swiz = (k_row & 7u) << 3;
    const uint32_t k_coff = (mat & 1u) << 3;

    const uint32_t p_row  = ((mat & 1u) << 3) + sub_r;
    const uint32_t p_col  = (mat >> 1) << 3;

    const uint32_t v_row  = p_row;
    const uint32_t v_swiz = (v_row & 7u) << 3;
    const uint32_t v_cadd = p_col;

    const bool fp16_fast =
        (kv_dtype == OFLO_KV_FP16) &&
        ((reinterpret_cast<uintptr_t>(ckv_or_paged_base) & 15ull) == 0ull) &&
        (page_table != nullptr
            ? (((page_stride_bytes | tok_stride_bytes) & 15u) == 0u)
            : ((reinterpret_cast<uintptr_t>(kpe_flat_or_null) & 15ull) == 0ull));

    if (step_start >= step_end) return;

    // Prologue: load first 16-token tile into stage 0
    uint32_t stage = 0u;
    if (fp16_fast) {
        mla_cp_async_fp16_tile16(
            smem, 0u, ckv_or_paged_base, kpe_flat_or_null, page_table, sparse_row,
            page_stride_bytes, tok_stride_bytes, step_start, step_end, kv_len, tid);
        cp_async_commit();
        cp_async_wait_group<0>();
    } else {
        mla_load_typed_tile16_sync(
            smem, 0u, ckv_or_paged_base, kpe_flat_or_null, flat_scales_or_null, page_table, sparse_row,
            page_stride_bytes, tok_stride_bytes, step_start, step_end, kv_len, kv_dtype, tid);
    }
    __syncthreads();

    for (uint32_t sb = step_start; sb < step_end; sb += 16u) {
        // Step A: Q @ K^T partial scores across 8 warps (each warp covers 64 cols of c_KV; warps 0..3 add k_pe)
        float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        #pragma unroll
        for (uint32_t dk = 0u; dk < 4u; ++dk) {
            uint32_t kb0, kb1, kb2, kb3;
            ldmatrix_x4(kb0, kb1, kb2, kb3,
                &smem.sK[stage][k_row][(warp_d + (dk << 4) + k_coff) ^ k_swiz]);
            mma_m16n8k16_f16_f32(
                s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
                q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3],
                kb0, kb1,
                s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
            mma_m16n8k16_f16_f32(
                s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
                q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3],
                kb2, kb3,
                s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
        }

        if (kv_dtype == OFLO_KV_FP8_E4M3) {
            const float sc00 = smem.sScCkv[stage][tgrp * 2u + 0u];
            const float sc01 = smem.sScCkv[stage][tgrp * 2u + 1u];
            const float sc10 = smem.sScCkv[stage][8u + tgrp * 2u + 0u];
            const float sc11 = smem.sScCkv[stage][8u + tgrp * 2u + 1u];
            s_acc[0][0] *= sc00; s_acc[0][1] *= sc01; s_acc[0][2] *= sc00; s_acc[0][3] *= sc01;
            s_acc[1][0] *= sc10; s_acc[1][1] *= sc11; s_acc[1][2] *= sc10; s_acc[1][3] *= sc11;
        }

        if (wid < 4u) {
            uint32_t kb0, kb1, kb2, kb3;
            ldmatrix_x4(kb0, kb1, kb2, kb3,
                &smem.sKpe[stage][k_row][(wid * 16u + k_coff) ^ k_swiz]);
            if (kv_dtype == OFLO_KV_FP8_E4M3) {
                float p_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                mma_m16n8k16_f16_f32(
                    p_acc[0][0], p_acc[0][1], p_acc[0][2], p_acc[0][3],
                    qpe_reg[0], qpe_reg[1], qpe_reg[2], qpe_reg[3],
                    kb0, kb1, 0.0f, 0.0f, 0.0f, 0.0f);
                mma_m16n8k16_f16_f32(
                    p_acc[1][0], p_acc[1][1], p_acc[1][2], p_acc[1][3],
                    qpe_reg[0], qpe_reg[1], qpe_reg[2], qpe_reg[3],
                    kb2, kb3, 0.0f, 0.0f, 0.0f, 0.0f);
                const float kr00 = smem.sScKr[stage][tgrp * 2u + 0u];
                const float kr01 = smem.sScKr[stage][tgrp * 2u + 1u];
                const float kr10 = smem.sScKr[stage][8u + tgrp * 2u + 0u];
                const float kr11 = smem.sScKr[stage][8u + tgrp * 2u + 1u];
                s_acc[0][0] = fmaf(p_acc[0][0], kr00, s_acc[0][0]);
                s_acc[0][1] = fmaf(p_acc[0][1], kr01, s_acc[0][1]);
                s_acc[0][2] = fmaf(p_acc[0][2], kr00, s_acc[0][2]);
                s_acc[0][3] = fmaf(p_acc[0][3], kr01, s_acc[0][3]);
                s_acc[1][0] = fmaf(p_acc[1][0], kr10, s_acc[1][0]);
                s_acc[1][1] = fmaf(p_acc[1][1], kr11, s_acc[1][1]);
                s_acc[1][2] = fmaf(p_acc[1][2], kr10, s_acc[1][2]);
                s_acc[1][3] = fmaf(p_acc[1][3], kr11, s_acc[1][3]);
            } else {
                mma_m16n8k16_f16_f32(
                    s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
                    qpe_reg[0], qpe_reg[1], qpe_reg[2], qpe_reg[3],
                    kb0, kb1,
                    s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
                mma_m16n8k16_f16_f32(
                    s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
                    qpe_reg[0], qpe_reg[1], qpe_reg[2], qpe_reg[3],
                    kb2, kb3,
                    s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
            }
        }

        smem.sPart[wid][gid][tgrp * 2u + 0u]           = s_acc[0][0];
        smem.sPart[wid][gid][tgrp * 2u + 1u]           = s_acc[0][1];
        smem.sPart[wid][gid + 8u][tgrp * 2u + 0u]      = s_acc[0][2];
        smem.sPart[wid][gid + 8u][tgrp * 2u + 1u]      = s_acc[0][3];
        smem.sPart[wid][gid][8u + tgrp * 2u + 0u]      = s_acc[1][0];
        smem.sPart[wid][gid][8u + tgrp * 2u + 1u]      = s_acc[1][1];
        smem.sPart[wid][gid + 8u][8u + tgrp * 2u + 0u] = s_acc[1][2];
        smem.sPart[wid][gid + 8u][8u + tgrp * 2u + 1u] = s_acc[1][3];
        __syncthreads();

        // Step B: 256-thread 1-thread-per-element FP32 online softmax over [16, 16]
        {
            const uint32_t sr  = tid >> 4;
            const uint32_t sc  = tid & 15u;
            const uint32_t pos = smem.sPos[stage][sc];
            bool valid = (sr < valid_rows) && (pos < kv_len);
            if constexpr (IsCausal) {
                if (pos > q_start_pos + sr) valid = false;
            }
            float dot = ((smem.sPart[0][sr][sc] + smem.sPart[1][sr][sc]) +
                         (smem.sPart[2][sr][sc] + smem.sPart[3][sr][sc])) +
                        ((smem.sPart[4][sr][sc] + smem.sPart[5][sr][sc]) +
                         (smem.sPart[6][sr][sc] + smem.sPart[7][sr][sc]));
            const float s_val   = valid ? (dot * scale_log2e) : -1e30f;
            const float row_max = sub16_reduce_max(s_val);
            const float m_old   = smem.sM[sr];
            const float l_old   = smem.sL[sr];
            const float m_new   = fmaxf(m_old, row_max);
            const float alpha   = (l_old > 0.0f && m_new > -1e29f) ? exp2f(m_old - m_new) : 0.0f;
            const float p_val   = (valid && m_new > -1e29f) ? exp2f(s_val - m_new) : 0.0f;
            const float p_sum   = sub16_reduce_sum(p_val);
            smem.sP[sr][sc] = f32_to_fp16_bits(p_val * smem.sScCkv[stage][sc]);
            if (sc == 0u) {
                smem.sM[sr]     = m_new;
                smem.sL[sr]     = fmaf(alpha, l_old, p_sum);
                smem.sAlpha[sr] = alpha;
            }
        }
        __syncthreads();

        // Step C: Overlap NEXT tile `cp.async.cg` with P @ V (V === sK[stage], ZERO V DRAM loads!)
        const uint32_t next_sb  = sb + 16u;
        const bool     has_next = (next_sb < step_end);
        const uint32_t next_st  = stage ^ 1u;
        if (has_next && fp16_fast) {
            mla_cp_async_fp16_tile16(
                smem, next_st, ckv_or_paged_base, kpe_flat_or_null, page_table, sparse_row,
                page_stride_bytes, tok_stride_bytes, next_sb, step_end, kv_len, tid);
            cp_async_commit();
        }

        const float alpha_r0 = smem.sAlpha[gid];
        const float alpha_r1 = smem.sAlpha[gid + 8u];
        if (!__all_sync(0xFFFFFFFFu, (alpha_r0 == 1.0f) & (alpha_r1 == 1.0f))) {
            #pragma unroll
            for (int id = 0; id < 8; ++id) {
                o_acc[id][0] *= alpha_r0;
                o_acc[id][1] *= alpha_r0;
                o_acc[id][2] *= alpha_r1;
                o_acc[id][3] *= alpha_r1;
            }
        }

        uint32_t p0, p1, p2, p3;
        ldmatrix_x4(p0, p1, p2, p3, &smem.sP[p_row][p_col]);

        #pragma unroll
        for (uint32_t id = 0u; id < 8u; id += 2u) {
            uint32_t vb0, vb1, vb2, vb3;
            ldmatrix_x4_trans(vb0, vb1, vb2, vb3,
                &smem.sK[stage][v_row][(warp_d + id * 8u + v_cadd) ^ v_swiz]);
            mma_m16n8k16_f16_f32(
                o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3],
                p0, p1, p2, p3, vb0, vb1,
                o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3]);
            mma_m16n8k16_f16_f32(
                o_acc[id + 1u][0], o_acc[id + 1u][1], o_acc[id + 1u][2], o_acc[id + 1u][3],
                p0, p1, p2, p3, vb2, vb3,
                o_acc[id + 1u][0], o_acc[id + 1u][1], o_acc[id + 1u][2], o_acc[id + 1u][3]);
        }

        if (has_next) {
            if (fp16_fast) {
                cp_async_wait_group<0>();
                __syncthreads();
            } else {
                __syncthreads();
                mla_load_typed_tile16_sync(
                    smem, next_st, ckv_or_paged_base, kpe_flat_or_null, flat_scales_or_null,
                    page_table, sparse_row, page_stride_bytes, tok_stride_bytes,
                    next_sb, step_end, kv_len, kv_dtype, tid);
                __syncthreads();
            }
            stage = next_st;
        }
    }
}

// IEEE-754 total-order-preserving FP32 -> uint32_t key (NaN mapped to 0 so it never wins top-K)
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
    if (isnan(v)) return 0u;
    if (v == 0.0f) v = 0.0f; // canonicalize -0.0f -> +0.0f
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Warp-inclusive prefix sum over 32 uint32_t values
__device__ __forceinline__ uint32_t warp_scan_incl_u32(uint32_t v, uint32_t lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= static_cast<uint32_t>(off)) v += n;
    }
    return v;
}

} // namespace

// ===========================================================================
// 1. DROP-IN ABSORBED MLA LATENT-SPACE DECODE (exact `dispatch.rs` ABI!)
//    Grid: (q_len, n_head, 1), Block: (kv_lora_rank.clamp(32, 512), 1, 1)
//    - Fast path (`blockDim.x == 512 && kv_lora_rank == 512 && rope_dim == 64`):
//      8-token tiled `LDG.128` / `cp.async.cg` + 1 single `__syncthreads()` per
//      8 tokens (16x fewer barriers!) + base-2 `exp2f` block-level online softmax.
//    - Supports `cache_is_f32`: 0=FP16, 1=FP32, 2=BF16, dense & CSA2 `sparse_indices`.
// ===========================================================================
extern "C" __global__ __launch_bounds__(512, 2) void oflo_mla_decode_sm120(
    const float*    __restrict__ q_nope_absorbed,
    const float*    __restrict__ q_pe,
    const void*     __restrict__ ckv_cache,
    const void*     __restrict__ kpe_cache,
    const uint32_t* __restrict__ sparse_indices, // nullable (dense if null)
    float*          __restrict__ out_latent,
    uint32_t                     q_len,
    uint32_t                     kv_len,
    uint32_t                     active_kv_len,
    uint32_t                     n_head,
    uint32_t                     kv_lora_rank,
    uint32_t                     rope_dim,
    float                        scale,
    uint32_t                     cache_is_f32) {
    const uint32_t qi  = blockIdx.x;
    const uint32_t h   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (qi >= q_len || h >= n_head) return;

    const float*    q_n        = q_nope_absorbed + (static_cast<size_t>(qi) * n_head + h) * kv_lora_rank;
    const float*    q_p        = q_pe            + (static_cast<size_t>(qi) * n_head + h) * rope_dim;
    const uint32_t* sparse_row = (sparse_indices != nullptr)
                               ? (sparse_indices + static_cast<size_t>(qi) * active_kv_len)
                               : nullptr;
    const uint32_t  steps      = (sparse_indices != nullptr) ? active_kv_len : kv_len;
    const float     scale_log2e = scale * kLog2E;

    __shared__ float s_part[8][16]; // 512 B: 8 tokens x 16 warps partial dot products

    // Fast Path: exact DeepSeek-V3/V4 geometry (`rank=512, rope_dim=64, block=512`)
    if (blockDim.x == 512u && kv_lora_rank == kMlaRank && rope_dim == kMlaRope) {
        const uint32_t wid  = tid >> 5;  // 0..15
        const uint32_t lane = tid & 31u; // 0..31
        const float    q_r  = __ldg(q_n + tid);
        const float    qp_r = (tid < kMlaRope) ? __ldg(q_p + tid) : 0.0f;

        float m_run = -1e30f;
        float l_run = 0.0f;
        float o_acc = 0.0f;

        const float*    cf_ptr = reinterpret_cast<const float*>(ckv_cache);
        const float*    pf_ptr = reinterpret_cast<const float*>(kpe_cache);
        const uint16_t* ch_ptr = reinterpret_cast<const uint16_t*>(ckv_cache);
        const uint16_t* ph_ptr = reinterpret_cast<const uint16_t*>(kpe_cache);

        for (uint32_t base = 0u; base < steps; base += 8u) {
            float c_v[8];
            float kp_v[8];
            uint32_t valid_mask = 0u;

            // Phase 1: Issue ALL 8 coalesced KV loads upfront for full 8x DRAM/L2 MLP!
            if (cache_is_f32 == 0u) {
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const uint32_t st = base + t;
                    uint32_t pos = 0xFFFFFFFFu;
                    if (st < steps) {
                        pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
                        if (pos >= kv_len) pos = 0xFFFFFFFFu;
                    }
                    c_v[t]  = 0.0f;
                    kp_v[t] = 0.0f;
                    if (pos != 0xFFFFFFFFu) {
                        valid_mask |= (1u << t);
                        c_v[t] = fp16_bits_to_f32(__ldg(ch_ptr + static_cast<size_t>(pos) * kMlaRank + tid));
                        if (tid < kMlaRope) {
                            kp_v[t] = fp16_bits_to_f32(__ldg(ph_ptr + static_cast<size_t>(pos) * kMlaRope + tid));
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const uint32_t st = base + t;
                    uint32_t pos = 0xFFFFFFFFu;
                    if (st < steps) {
                        pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
                        if (pos >= kv_len) pos = 0xFFFFFFFFu;
                    }
                    c_v[t]  = 0.0f;
                    kp_v[t] = 0.0f;
                    if (pos != 0xFFFFFFFFu) {
                        valid_mask |= (1u << t);
                        const size_t c_idx = static_cast<size_t>(pos) * kMlaRank + tid;
                        const size_t p_idx = static_cast<size_t>(pos) * kMlaRope + tid;
                        if (cache_is_f32 == 1u) {
                            c_v[t] = __ldg(cf_ptr + c_idx);
                            if (tid < kMlaRope) kp_v[t] = __ldg(pf_ptr + p_idx);
                        } else {
                            c_v[t] = bf16_bits_to_f32(__ldg(ch_ptr + c_idx));
                            if (tid < kMlaRope) kp_v[t] = bf16_bits_to_f32(__ldg(ph_ptr + p_idx));
                        }
                    }
                }
            }

            if (valid_mask == 0u) continue;

            // Phase 2: Interleaved warp reductions across all 8 pre-loaded tokens
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                float d_loc = warp_reduce_sum(fmaf(q_r, c_v[t], qp_r * kp_v[t]));
                if (lane == 0u) s_part[t][wid] = d_loc;
            }
            // ONLY 1 barrier for all 8 tokens!
            __syncthreads();

            // Every warp reduces ALL 8 exact scores in registers (0 second barrier!)
            float scores[8];
            const uint32_t half_hi = lane >> 4;
            const uint32_t src_w   = lane & 15u;
            #pragma unroll
            for (uint32_t tp = 0u; tp < 4u; ++tp) {
                const uint32_t t_idx = tp * 2u + half_hi;
                float s_val = sub16_reduce_sum(s_part[t_idx][src_w]) * scale_log2e;
                const float peer = __shfl_xor_sync(0xFFFFFFFFu, s_val, 16);
                scores[tp * 2u + 0u] = (half_hi == 0u) ? s_val : peer;
                scores[tp * 2u + 1u] = (half_hi == 1u) ? s_val : peer;
            }

            // Single block-level online softmax rescale across all 8 tokens
            float m_blk = -1e30f;
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (valid_mask & (1u << t)) m_blk = fmaxf(m_blk, scores[t]);
            }
            const float m_new = fmaxf(m_run, m_blk);
            const float alpha = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;
            o_acc *= alpha;
            float p_sum = 0.0f;
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (valid_mask & (1u << t)) {
                    const float p = exp2f(scores[t] - m_new);
                    p_sum += p;
                    o_acc = fmaf(p, c_v[t], o_acc);
                }
            }
            l_run = fmaf(alpha, l_run, p_sum);
            m_run = m_new;
            // Sync before next tile overwrites `s_part`? Wait: only if next tile exists!
            if (base + 8u < steps) __syncthreads();
        }

        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        out_latent[(static_cast<size_t>(qi) * n_head + h) * kMlaRank + tid] = o_acc * inv_l;
        return;
    }

    // Generic Path: supports arbitrary `kv_lora_rank <= 1024`, `rope_dim`, `blockDim.x`
    float q_r0 = (tid < kv_lora_rank) ? q_n[tid] : 0.0f;
    float q_r1 = (tid + blockDim.x < kv_lora_rank) ? q_n[tid + blockDim.x] : 0.0f;
    float qp_r = (tid < rope_dim) ? q_p[tid] : 0.0f;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (uint32_t step = 0u; step < steps; ++step) {
        const uint32_t pos = (sparse_row != nullptr) ? sparse_row[step] : step;
        if (pos >= kv_len) continue;

        float c0 = 0.0f, c1 = 0.0f, kp = 0.0f;
        const size_t c_base = static_cast<size_t>(pos) * kv_lora_rank;
        const size_t p_base = static_cast<size_t>(pos) * rope_dim;

        if (cache_is_f32 == 1u) {
            const float* cf = reinterpret_cast<const float*>(ckv_cache);
            const float* pf = reinterpret_cast<const float*>(kpe_cache);
            if (tid < kv_lora_rank) c0 = cf[c_base + tid];
            if (tid + blockDim.x < kv_lora_rank) c1 = cf[c_base + tid + blockDim.x];
            if (tid < rope_dim) kp = pf[p_base + tid];
        } else if (cache_is_f32 == 2u) {
            const uint16_t* ch = reinterpret_cast<const uint16_t*>(ckv_cache);
            const uint16_t* ph = reinterpret_cast<const uint16_t*>(kpe_cache);
            if (tid < kv_lora_rank) c0 = bf16_bits_to_f32(ch[c_base + tid]);
            if (tid + blockDim.x < kv_lora_rank) c1 = bf16_bits_to_f32(ch[c_base + tid + blockDim.x]);
            if (tid < rope_dim) kp = bf16_bits_to_f32(ph[p_base + tid]);
        } else {
            const uint16_t* ch = reinterpret_cast<const uint16_t*>(ckv_cache);
            const uint16_t* ph = reinterpret_cast<const uint16_t*>(kpe_cache);
            if (tid < kv_lora_rank) c0 = fp16_bits_to_f32(ch[c_base + tid]);
            if (tid + blockDim.x < kv_lora_rank) c1 = fp16_bits_to_f32(ch[c_base + tid + blockDim.x]);
            if (tid < rope_dim) kp = fp16_bits_to_f32(ph[p_base + tid]);
        }

        const float dot_local = fmaf(q_r0, c0, fmaf(q_r1, c1, qp_r * kp));
        const float score     = mla_block_sum_f32_generic(dot_local, &s_part[0][0]) * scale_log2e;
        __syncthreads();

        const float m_new = fmaxf(m_run, score);
        const float alpha = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;
        const float p     = exp2f(score - m_new);
        l_run = fmaf(alpha, l_run, p);
        m_run = m_new;
        o0 = fmaf(alpha, o0, p * c0);
        o1 = fmaf(alpha, o1, p * c1);
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float* out = out_latent + (static_cast<size_t>(qi) * n_head + h) * kv_lora_rank;
    if (tid < kv_lora_rank) out[tid] = o0 * inv_l;
    if (tid + blockDim.x < kv_lora_rank) out[tid + blockDim.x] = o1 * inv_l;
}

// ===========================================================================
// 2. ADDITIVE BLACKWELL TENSOR CORE SPLIT-KV ABSORBED MLA DECODE (`sm_120a`)
//    - Packs 16 query heads into `mma.m16n8k16.f32.f16.f16.f32` (16x KV BW reuse!).
//    - `kv_lora_rank == 512, rope_dim == 64`; NEVER decompresses `[H, D]` K or V!
//    - Supports BOTH flat (`page_table == nullptr`) AND `MlaCache` 16-token paged layout
//      (`page_table != nullptr`), dense & CSA2 `sparse_indices`, FP16 / BF16 / FP8 E4M3 / FP32.
//    - If `num_splits == 1`: writes normalized `out_latent` directly (`partial_lse` unused).
//    - If `num_splits > 1`: writes unnormalized `partial_out[(qi*n_head + h)*num_splits + sp, 512]`
//      and `partial_lse[((qi*n_head + h)*num_splits + sp)*2 + {0:m_log2, 1:l_sum}]`.
//    Grid: (ceil(n_head / 16), num_splits, q_len), Block: (256, 1, 1)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void oflo_mla_decode_splitkv_sm120(
    const float*    __restrict__ q_nope_absorbed,   // [q_len, n_head, 512] FP32
    const float*    __restrict__ q_pe,              // [q_len, n_head, 64]  FP32
    const void*     __restrict__ ckv_or_paged_base, // Flat c_KV OR MlaCache layer slab base
    const void*     __restrict__ kpe_flat_or_null,  // Flat k_pe (nullptr when paged)
    const uint16_t* __restrict__ flat_scales_or_null, // Optional flat FP8 [kv_len, 2] f16 scales
    const uint32_t* __restrict__ page_table,        // Nullable [ceil(kv_len/16)] physical page ids
    const uint32_t* __restrict__ sparse_indices,    // Nullable [q_len, active_kv_len] CSA2 indices
    float*          __restrict__ partial_or_out,    // [q_len, n_head, num_splits, 512] or [q_len, n_head, 512]
    float*          __restrict__ partial_lse,       // Nullable if num_splits==1; [q_len, n_head, num_splits, 2]
    uint32_t                     q_len,
    uint32_t                     kv_len,
    uint32_t                     active_kv_len,
    uint32_t                     n_head,
    uint32_t                     num_splits,
    uint32_t                     page_stride_bytes,
    uint32_t                     tok_stride_bytes,
    float                        scale,
    uint32_t                     kv_dtype) {
    const uint32_t h_base = blockIdx.x * 16u;
    const uint32_t sp     = blockIdx.y;
    const uint32_t qi     = blockIdx.z;
    if (qi >= q_len || h_base >= n_head || sp >= num_splits) return;

    const uint32_t tid   = threadIdx.x; // 0..255
    const uint32_t wid   = tid >> 5;    // 0..7
    const uint32_t lane  = tid & 31u;   // 0..31
    const uint32_t gid   = lane >> 2;
    const uint32_t tgrp  = lane & 3u;
    const uint32_t mat   = lane >> 3;
    const uint32_t sub_r = lane & 7u;

    __shared__ MlaTcSmem smem;

    const uint32_t valid_heads = min(16u, n_head - h_base);
    const uint32_t steps       = (sparse_indices != nullptr) ? active_kv_len : kv_len;
    const uint32_t sp_tokens   = ((steps + num_splits - 1u) / num_splits + 15u) & ~15u;
    const uint32_t step_start  = min(steps, sp * sp_tokens);
    const uint32_t step_end    = min(steps, step_start + sp_tokens);

    // Stage Q_nope[h_base..+15, 512] into smem.sK[0] and Q_pe[h_base..+15, 64] into smem.sKpe[0]
    {
        const uint32_t c_k = tid & 63u;
        const uint32_t r0  = tid >> 6;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r = r0 + i * 4u;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < valid_heads) {
                const float* qf = q_nope_absorbed + (static_cast<size_t>(qi) * n_head + (h_base + r)) * kMlaRank + c_k * 8u;
                const float4 f0 = *reinterpret_cast<const float4*>(qf + 0u);
                const float4 f1 = *reinterpret_cast<const float4*>(qf + 4u);
                qv.x = pack_f32x2_to_f16x2(f0.x, f0.y);
                qv.y = pack_f32x2_to_f16x2(f0.z, f0.w);
                qv.z = pack_f32x2_to_f16x2(f1.x, f1.y);
                qv.w = pack_f32x2_to_f16x2(f1.z, f1.w);
            }
            *reinterpret_cast<uint4*>(&smem.sK[0][r][(c_k ^ (r & 7u)) * 8u]) = qv;
        }
        if (tid < 128u) {
            const uint32_t r = tid >> 3;
            const uint32_t c = tid & 7u;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < valid_heads) {
                const float* qp = q_pe + (static_cast<size_t>(qi) * n_head + (h_base + r)) * kMlaRope + c * 8u;
                const float4 f0 = *reinterpret_cast<const float4*>(qp + 0u);
                const float4 f1 = *reinterpret_cast<const float4*>(qp + 4u);
                qv.x = pack_f32x2_to_f16x2(f0.x, f0.y);
                qv.y = pack_f32x2_to_f16x2(f0.z, f0.w);
                qv.z = pack_f32x2_to_f16x2(f1.x, f1.y);
                qv.w = pack_f32x2_to_f16x2(f1.z, f1.w);
            }
            *reinterpret_cast<uint4*>(&smem.sKpe[0][r][(c ^ (r & 7u)) * 8u]) = qv;
        }
        if (tid < 16u) {
            smem.sM[tid] = -1e30f;
            smem.sL[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Load warp-owned Q_nope[16, 64] & Q_pe[16, 16] into registers via ldmatrix.x4
    const uint32_t warp_d = wid * 64u;
    const uint32_t q_row  = ((mat & 1u) << 3) + sub_r;
    const uint32_t q_swiz = (q_row & 7u) << 3;
    const uint32_t q_coff = (mat >> 1) << 3;

    uint32_t q_reg[4][4];
    #pragma unroll
    for (uint32_t dk = 0u; dk < 4u; ++dk) {
        ldmatrix_x4(q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3],
            &smem.sK[0][q_row][(warp_d + (dk << 4) + q_coff) ^ q_swiz]);
    }
    uint32_t qpe_reg[4] = {0u, 0u, 0u, 0u};
    if (wid < 4u) {
        ldmatrix_x4(qpe_reg[0], qpe_reg[1], qpe_reg[2], qpe_reg[3],
            &smem.sKpe[0][q_row][(wid * 16u + q_coff) ^ q_swiz]);
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int id = 0; id < 8; ++id) {
        o_acc[id][0] = 0.0f; o_acc[id][1] = 0.0f;
        o_acc[id][2] = 0.0f; o_acc[id][3] = 0.0f;
    }

    const uint32_t* sparse_row = (sparse_indices != nullptr)
                               ? (sparse_indices + static_cast<size_t>(qi) * active_kv_len)
                               : nullptr;

    mla_tc_run_loop<false>(
        smem, q_reg, qpe_reg,
        ckv_or_paged_base, kpe_flat_or_null, flat_scales_or_null, page_table, sparse_row,
        page_stride_bytes, tok_stride_bytes, step_start, step_end, kv_len, kv_dtype,
        valid_heads, 0u, scale * kLog2E, tid, wid, lane, o_acc);

    // Epilogue: normalize directly if `num_splits == 1`, else store unnormalized partial + `(m_log2, l)`
    const uint32_t r0 = gid;
    const uint32_t r1 = gid + 8u;
    const float l0    = smem.sL[r0];
    const float l1    = smem.sL[r1];
    const float sc0   = (num_splits == 1u) ? ((l0 > 0.0f) ? (1.0f / l0) : 0.0f) : 1.0f;
    const float sc1   = (num_splits == 1u) ? ((l1 > 0.0f) ? (1.0f / l1) : 0.0f) : 1.0f;

    auto write_row = [&] __device__ (uint32_t r, float row_sc, int hi_off) {
        if (r >= valid_heads) return;
        const size_t h_idx = static_cast<size_t>(qi) * n_head + (h_base + r);
        const size_t o_idx = (num_splits == 1u) ? h_idx : (h_idx * num_splits + sp);
        float* dst = partial_or_out + o_idx * kMlaRank + warp_d;
        #pragma unroll
        for (uint32_t id = 0u; id < 8u; ++id) {
            const uint32_t col = id * 8u + tgrp * 2u;
            *reinterpret_cast<float2*>(dst + col) =
                make_float2(o_acc[id][hi_off + 0] * row_sc, o_acc[id][hi_off + 1] * row_sc);
        }
    };
    write_row(r0, sc0, 0);
    write_row(r1, sc1, 2);

    if (num_splits > 1u && partial_lse != nullptr && tid < valid_heads) {
        const size_t p_idx = (static_cast<size_t>(qi) * n_head + (h_base + tid)) * num_splits + sp;
        partial_lse[p_idx * 2u + 0u] = (smem.sL[tid] > 0.0f) ? smem.sM[tid] : -1e30f;
        partial_lse[p_idx * 2u + 1u] = smem.sL[tid];
    }
}

// ===========================================================================
// 3. ADDITIVE VECTORIZED `float4` SPLIT-KV LOG-SUM-EXP REDUCER
//    Grid: (ceil(kv_lora_rank / 512), n_head, q_len), Block: (128, 1, 1)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128, 8) void oflo_mla_splitkv_reduce_sm120(
    const float* __restrict__ partial_out, // [q_len, n_head, num_splits, kv_lora_rank] (unnormalized)
    const float* __restrict__ partial_lse, // [q_len, n_head, num_splits, 2] ({m_log2, l_sum})
    float*       __restrict__ out_latent,  // [q_len, n_head, kv_lora_rank]
    uint32_t                  q_len,
    uint32_t                  n_head,
    uint32_t                  num_splits,
    uint32_t                  kv_lora_rank) {
    const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    const uint32_t h  = blockIdx.y;
    const uint32_t qi = blockIdx.z;
    if (qi >= q_len || h >= n_head || d4 >= kv_lora_rank) return;

    const size_t head_idx = static_cast<size_t>(qi) * n_head + h;
    const float* lse_base = partial_lse + head_idx * num_splits * 2u;

    float m_max = -1e30f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        const float l = lse_base[sp * 2u + 1u];
        if (l > 0.0f) m_max = fmaxf(m_max, lse_base[sp * 2u + 0u]);
    }

    float l_tot = 0.0f;
    float4 acc  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        const float l = lse_base[sp * 2u + 1u];
        if (l <= 0.0f) continue;
        const float sc = exp2f(lse_base[sp * 2u + 0u] - m_max);
        l_tot = fmaf(sc, l, l_tot);
        const float* src = partial_out + (head_idx * num_splits + sp) * kv_lora_rank + d4;
        if (d4 + 4u <= kv_lora_rank) {
            const float4 v = *reinterpret_cast<const float4*>(src);
            acc.x = fmaf(sc, v.x, acc.x);
            acc.y = fmaf(sc, v.y, acc.y);
            acc.z = fmaf(sc, v.z, acc.z);
            acc.w = fmaf(sc, v.w, acc.w);
        } else {
            if (d4 + 0u < kv_lora_rank) acc.x = fmaf(sc, src[0], acc.x);
            if (d4 + 1u < kv_lora_rank) acc.y = fmaf(sc, src[1], acc.y);
            if (d4 + 2u < kv_lora_rank) acc.z = fmaf(sc, src[2], acc.z);
            if (d4 + 3u < kv_lora_rank) acc.w = fmaf(sc, src[3], acc.w);
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float* dst = out_latent + head_idx * kv_lora_rank + d4;
    if (d4 + 4u <= kv_lora_rank) {
        *reinterpret_cast<float4*>(dst) =
            make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
    } else {
        if (d4 + 0u < kv_lora_rank) dst[0] = acc.x * inv_l;
        if (d4 + 1u < kv_lora_rank) dst[1] = acc.y * inv_l;
        if (d4 + 2u < kv_lora_rank) dst[2] = acc.z * inv_l;
        if (d4 + 3u < kv_lora_rank) dst[3] = acc.w * inv_l;
    }
}

// ===========================================================================
// 4. ADDITIVE BLACKWELL TENSOR CORE TILED CAUSAL LATENT MLA PREFILL (`sm_120a`)
//    - Packs `Br = 16` causal query tokens into `mma.m16n8k16.f32.f16.f16.f32`
//      over 2-stage `cp.async.cg` `Bc = 16` latent pages (`c_KV[512]` + `k_pe[64]`).
//    - Reverse-causal head-grouped scheduling eliminates wave-tail stalls and keeps
//      all `n_head` heads reusing the SAME `c_KV` pages simultaneously in L2!
//    - NEVER materializes `[H, D]` K or V; supports flat & `MlaCache` paged,
//      causal & non-causal, FP16 / BF16 / FP8 E4M3 / FP32.
//    Grid: (ceil(q_len / 16), n_head, 1), Block: (256, 1, 1)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void oflo_mla_prefill_sm120(
    const float*    __restrict__ q_nope_absorbed,     // [q_len, n_head, 512] FP32
    const float*    __restrict__ q_pe,                // [q_len, n_head, 64]  FP32
    const void*     __restrict__ ckv_or_paged_base,   // Flat c_KV OR MlaCache layer slab base
    const void*     __restrict__ kpe_flat_or_null,    // Flat k_pe (nullptr when paged)
    const uint16_t* __restrict__ flat_scales_or_null, // Optional flat FP8 [kv_len, 2] f16 scales
    const uint32_t* __restrict__ page_table,          // Nullable [ceil(kv_len/16)] physical page ids
    float*          __restrict__ out_latent,          // [q_len, n_head, 512] FP32
    uint32_t                     q_len,
    uint32_t                     kv_len,
    uint32_t                     start_pos,           // Position of q[0] in KV sequence (0 for cold prefill)
    uint32_t                     n_head,
    uint32_t                     page_stride_bytes,
    uint32_t                     tok_stride_bytes,
    float                        scale,
    uint32_t                     kv_dtype,
    uint32_t                     causal) {
    // Reverse-causal head-grouped scheduling: launch longest causal Q tiles FIRST across all heads!
    const uint32_t cid       = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t h         = cid % n_head;
    const uint32_t q_blk_raw = cid / n_head;
    const uint32_t q_blk_idx = causal ? (gridDim.x - 1u - q_blk_raw) : q_blk_raw;
    const uint32_t q_base    = q_blk_idx * 16u;
    if (q_base >= q_len || h >= n_head) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t gid   = lane >> 2;
    const uint32_t tgrp  = lane & 3u;
    const uint32_t mat   = lane >> 3;
    const uint32_t sub_r = lane & 7u;

    __shared__ MlaTcSmem smem;

    const uint32_t valid_q   = min(16u, q_len - q_base);
    const uint32_t q_pos0    = start_pos + q_base;
    const uint32_t step_end  = causal ? min(kv_len, q_pos0 + valid_q) : kv_len;

    // Stage Q_nope[q_base..+15, h, 512] & Q_pe[q_base..+15, h, 64] into SMEM
    {
        const uint32_t c_k = tid & 63u;
        const uint32_t r0  = tid >> 6;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r = r0 + i * 4u;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < valid_q) {
                const float* qf = q_nope_absorbed + (static_cast<size_t>(q_base + r) * n_head + h) * kMlaRank + c_k * 8u;
                const float4 f0 = *reinterpret_cast<const float4*>(qf + 0u);
                const float4 f1 = *reinterpret_cast<const float4*>(qf + 4u);
                qv.x = pack_f32x2_to_f16x2(f0.x, f0.y);
                qv.y = pack_f32x2_to_f16x2(f0.z, f0.w);
                qv.z = pack_f32x2_to_f16x2(f1.x, f1.y);
                qv.w = pack_f32x2_to_f16x2(f1.z, f1.w);
            }
            *reinterpret_cast<uint4*>(&smem.sK[0][r][(c_k ^ (r & 7u)) * 8u]) = qv;
        }
        if (tid < 128u) {
            const uint32_t r = tid >> 3;
            const uint32_t c = tid & 7u;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < valid_q) {
                const float* qp = q_pe + (static_cast<size_t>(q_base + r) * n_head + h) * kMlaRope + c * 8u;
                const float4 f0 = *reinterpret_cast<const float4*>(qp + 0u);
                const float4 f1 = *reinterpret_cast<const float4*>(qp + 4u);
                qv.x = pack_f32x2_to_f16x2(f0.x, f0.y);
                qv.y = pack_f32x2_to_f16x2(f0.z, f0.w);
                qv.z = pack_f32x2_to_f16x2(f1.x, f1.y);
                qv.w = pack_f32x2_to_f16x2(f1.z, f1.w);
            }
            *reinterpret_cast<uint4*>(&smem.sKpe[0][r][(c ^ (r & 7u)) * 8u]) = qv;
        }
        if (tid < 16u) {
            smem.sM[tid] = -1e30f;
            smem.sL[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t warp_d = wid * 64u;
    const uint32_t q_row  = ((mat & 1u) << 3) + sub_r;
    const uint32_t q_swiz = (q_row & 7u) << 3;
    const uint32_t q_coff = (mat >> 1) << 3;

    uint32_t q_reg[4][4];
    #pragma unroll
    for (uint32_t dk = 0u; dk < 4u; ++dk) {
        ldmatrix_x4(q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3],
            &smem.sK[0][q_row][(warp_d + (dk << 4) + q_coff) ^ q_swiz]);
    }
    uint32_t qpe_reg[4] = {0u, 0u, 0u, 0u};
    if (wid < 4u) {
        ldmatrix_x4(qpe_reg[0], qpe_reg[1], qpe_reg[2], qpe_reg[3],
            &smem.sKpe[0][q_row][(wid * 16u + q_coff) ^ q_swiz]);
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int id = 0; id < 8; ++id) {
        o_acc[id][0] = 0.0f; o_acc[id][1] = 0.0f;
        o_acc[id][2] = 0.0f; o_acc[id][3] = 0.0f;
    }

    if (causal) {
        mla_tc_run_loop<true>(
            smem, q_reg, qpe_reg,
            ckv_or_paged_base, kpe_flat_or_null, flat_scales_or_null, page_table, nullptr,
            page_stride_bytes, tok_stride_bytes, 0u, step_end, kv_len, kv_dtype,
            valid_q, q_pos0, scale * kLog2E, tid, wid, lane, o_acc);
    } else {
        mla_tc_run_loop<false>(
            smem, q_reg, qpe_reg,
            ckv_or_paged_base, kpe_flat_or_null, flat_scales_or_null, page_table, nullptr,
            page_stride_bytes, tok_stride_bytes, 0u, step_end, kv_len, kv_dtype,
            valid_q, q_pos0, scale * kLog2E, tid, wid, lane, o_acc);
    }

    // Epilogue: normalize and write [valid_q, h, 512]
    const uint32_t r0 = gid;
    const uint32_t r1 = gid + 8u;
    const float inv0  = (smem.sL[r0] > 0.0f) ? (1.0f / smem.sL[r0]) : 0.0f;
    const float inv1  = (smem.sL[r1] > 0.0f) ? (1.0f / smem.sL[r1]) : 0.0f;

    auto write_qrow = [&] __device__ (uint32_t r, float inv_l, int hi_off) {
        if (r >= valid_q) return;
        float* dst = out_latent + (static_cast<size_t>(q_base + r) * n_head + h) * kMlaRank + warp_d;
        #pragma unroll
        for (uint32_t id = 0u; id < 8u; ++id) {
            const uint32_t col = id * 8u + tgrp * 2u;
            *reinterpret_cast<float2*>(dst + col) =
                make_float2(o_acc[id][hi_off + 0] * inv_l, o_acc[id][hi_off + 1] * inv_l);
        }
    };
    write_qrow(r0, inv0, 0);
    write_qrow(r1, inv1, 2);
}

// ===========================================================================
// 5. DROP-IN CSA2 SPARSE INDEXER SCORING KERNEL (exact `dispatch.rs` ABI!)
//    score[pos] = sum_{ih=0..n_idx_heads-1} w[ih] * ReLU(dot(q_idx[ih], k_idx[pos]))
//    Grid: (ceil(kv_len / 256), q_len, 1), Block: (256, 1, 1)
//    - SMEM-cached `q_idx` (<= 2048 floats = 8 KiB) + `q_weights` (<= 32 floats).
//    - 1 warp per KV token (`float4` `LDG.128` 100% coalesced!) + coalesced `scores_out` write.
// ===========================================================================
extern "C" __global__ __launch_bounds__(256, 4) void oflo_csa2_indexer_score_sm120(
    const float* __restrict__ q_idx,       // [q_len, n_idx_heads, idx_dim]
    const float* __restrict__ q_weights,   // [q_len, n_idx_heads]
    const float* __restrict__ k_idx_cache, // [kv_len, idx_dim]
    float*       __restrict__ scores_out,  // [q_len, kv_len]
    uint32_t                  q_len,
    uint32_t                  kv_len,
    uint32_t                  n_idx_heads,
    uint32_t                  idx_dim) {
    const uint32_t qi = blockIdx.y;
    if (qi >= q_len) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t wid      = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t pos_base = blockIdx.x * 256u;
    if (pos_base >= kv_len) return;

    const uint32_t q_elems = n_idx_heads * idx_dim;

    // Fast Path: `q_idx` fits in 8 KiB SMEM (`<= 2048` floats, e.g., 4x128 or 16x128) & `idx_dim % 4 == 0`
    if (q_elems <= 2048u && n_idx_heads <= 32u && ((idx_dim & 3u) == 0u) && blockDim.x == 256u) {
        __shared__ float s_q[2048];
        __shared__ float s_w[32];

        const float* q_base_ptr = q_idx + static_cast<size_t>(qi) * q_elems;
        const float* w_base_ptr = q_weights + static_cast<size_t>(qi) * n_idx_heads;
        const uint32_t q_vec4   = q_elems >> 2;
        for (uint32_t i = tid; i < q_vec4; i += 256u) {
            *reinterpret_cast<float4*>(s_q + i * 4u) =
                *reinterpret_cast<const float4*>(q_base_ptr + i * 4u);
        }
        if (tid < n_idx_heads) s_w[tid] = __ldg(w_base_ptr + tid);
        __syncthreads();

        // Each of the 8 warps processes 32 consecutive KV positions with 100% coalesced `float4` reads!
        const uint32_t w_pos0   = pos_base + wid * 32u;
        const uint32_t dim_vec4 = idx_dim >> 2;
        float my_score = 0.0f;

        if (dim_vec4 == 32u) {
            // Ultra-fast DeepSeek / Qwen4 exact `idx_dim == 128` path: 1 `float4` per lane = 512B coalesced!
            for (uint32_t t = 0u; t < 32u; ++t) {
                const uint32_t pos = w_pos0 + t;
                if (pos >= kv_len) break;
                const float4 kv = *reinterpret_cast<const float4*>(
                    k_idx_cache + static_cast<size_t>(pos) * 128u + lane * 4u);
                float total = 0.0f;
                for (uint32_t ih = 0u; ih < n_idx_heads; ++ih) {
                    const float4 qv = *reinterpret_cast<const float4*>(s_q + ih * 128u + lane * 4u);
                    float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                    dot = warp_reduce_sum(dot);
                    total = fmaf(s_w[ih], fmaxf(dot, 0.0f), total);
                }
                if (lane == t) my_score = total;
            }
        } else {
            for (uint32_t t = 0u; t < 32u; ++t) {
                const uint32_t pos = w_pos0 + t;
                if (pos >= kv_len) break;
                const float* kp = k_idx_cache + static_cast<size_t>(pos) * idx_dim;
                float total = 0.0f;
                for (uint32_t ih = 0u; ih < n_idx_heads; ++ih) {
                    const float* qp = s_q + ih * idx_dim;
                    float dot = 0.0f;
                    for (uint32_t d4 = lane; d4 < dim_vec4; d4 += 32u) {
                        const float4 qv = *reinterpret_cast<const float4*>(qp + d4 * 4u);
                        const float4 kv = *reinterpret_cast<const float4*>(kp + d4 * 4u);
                        dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, fmaf(qv.w, kv.w, dot))));
                    }
                    dot = warp_reduce_sum(dot);
                    total = fmaf(s_w[ih], fmaxf(dot, 0.0f), total);
                }
                if (lane == t) my_score = total;
            }
        }

        const uint32_t out_pos = w_pos0 + lane;
        if (out_pos < kv_len) {
            scores_out[static_cast<size_t>(qi) * kv_len + out_pos] = my_score;
        }
        return;
    }

    // Generic fallback for arbitrary `n_idx_heads` / `idx_dim`
    const uint32_t pos = pos_base + tid;
    if (pos >= kv_len) return;
    const float* kp = k_idx_cache + static_cast<size_t>(pos) * idx_dim;
    float total = 0.0f;
    for (uint32_t ih = 0u; ih < n_idx_heads; ++ih) {
        const float* qp = q_idx + (static_cast<size_t>(qi) * n_idx_heads + ih) * idx_dim;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < idx_dim; ++d) {
            dot = fmaf(qp[d], kp[d], dot);
        }
        total = fmaf(q_weights[static_cast<size_t>(qi) * n_idx_heads + ih], fmaxf(dot, 0.0f), total);
    }
    scores_out[static_cast<size_t>(qi) * kv_len + pos] = total;
}

// ===========================================================================
// 6. ADDITIVE GPU-RESIDENT DETERMINISTIC CSA2 TOP-K SPARSE SELECTOR
//    - Selects top-`top_k` (e.g. 2048) causal positions out of `scores[qi, 0..causal_len-1]`.
//    - Always retains mandatory `[0..sink_tokens)` and `[causal_len - local_window .. causal_len)`.
//    - Exact 4-pass 8-bit IEEE-754 order-preserving radix histogram (`1.1 KiB` SMEM) +
//      single ascending-pos prefix compaction:
//      * 100% bit-exact descending-score, ascending-pos tie-break (matches Rust `MlaCache`).
//      * Emits STRICTLY ASCENDING `uint32_t` token indices (0 extra sort pass!) for coalesced
//        `oflo_mla_decode_splitkv_sm120` gather!
//    Grid: (q_len, 1, 1), Block: (256, 1, 1)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256, 4) void oflo_csa2_select_topk_sm120(
    const float* __restrict__ scores,         // [q_len, score_stride] FP32
    uint32_t*    __restrict__ indices_out,    // [q_len, top_k] uint32_t (strictly ascending)
    uint32_t*    __restrict__ active_len_out, // Nullable [q_len] actual selected count <= top_k
    uint32_t                  q_len,
    uint32_t                  score_stride,
    uint32_t                  causal_base,    // causal_len for qi = min(score_stride, causal_base + qi)
    uint32_t                  top_k,
    uint32_t                  sink_tokens,
    uint32_t                  local_window) {
    const uint32_t qi = blockIdx.x;
    if (qi >= q_len) return;

    const uint32_t tid  = threadIdx.x; // 0..255
    const uint32_t wid  = tid >> 5;    // 0..7
    const uint32_t lane = tid & 31u;   // 0..31

    const uint32_t n_tokens = min(score_stride, causal_base + qi);
    uint32_t* out_row       = indices_out + static_cast<size_t>(qi) * top_k;

    // Fast path: all causal tokens fit within `top_k`
    if (n_tokens <= top_k) {
        for (uint32_t pos = tid; pos < top_k; pos += 256u) {
            out_row[pos] = (pos < n_tokens) ? pos : 0xFFFFFFFFu;
        }
        if (tid == 0u && active_len_out != nullptr) active_len_out[qi] = n_tokens;
        return;
    }

    const uint32_t sink_end    = min(sink_tokens, n_tokens);
    const uint32_t local_start = max(sink_end, (n_tokens > local_window) ? (n_tokens - local_window) : 0u);
    const uint32_t local_cnt   = n_tokens - local_start;
    const uint32_t mandatory   = sink_end + local_cnt;
    const uint32_t budget      = (top_k > mandatory) ? (top_k - mandatory) : 0u;
    const uint32_t out_total   = min(top_k, mandatory + min(budget, local_start - sink_end));

    // Write mandatory sink tokens `[0..sink_end)` upfront
    for (uint32_t i = tid; i < sink_end && i < top_k; i += 256u) {
        out_row[i] = i;
    }

    if (budget == 0u || local_start <= sink_end) {
        // Fill local window up to `top_k`
        const uint32_t write_base = min(sink_end, top_k);
        const uint32_t rem_slots  = top_k - write_base;
        const uint32_t loc_take   = min(local_cnt, rem_slots);
        const uint32_t loc_begin  = n_tokens - loc_take;
        for (uint32_t i = tid; i < loc_take; i += 256u) {
            out_row[write_base + i] = loc_begin + i;
        }
        if (tid == 0u && active_len_out != nullptr) active_len_out[qi] = write_base + loc_take;
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_warp2[8];
    __shared__ uint32_t s_thresh_bucket;
    __shared__ uint32_t s_above_count;

    const float* score_row = scores + static_cast<size_t>(qi) * score_stride;

    // 4-Pass Exact 8-Bit Radix Histogram Select on candidates `[sink_end .. local_start)`
    uint32_t prefix      = 0u;
    uint32_t prefix_mask = 0u;
    uint32_t rem_budget  = budget;

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        for (uint32_t pos = sink_end + tid; pos < local_start; pos += 256u) {
            const uint32_t key = f32_to_ordered_u32(__ldg(score_row + pos));
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        // Compute descending suffix sum over `b = 255..0`:
        // Thread `tid` owns bucket `b = 255 - tid` -> inclusive scan gives count of buckets >= b!
        const uint32_t b_cnt = s_hist[255u - tid];
        uint32_t w_inc = warp_scan_incl_u32(b_cnt, lane);
        if (lane == 31u) s_warp[wid] = w_inc;
        __syncthreads();

        if (wid == 0u) {
            const uint32_t wv = (lane < 8u) ? s_warp[lane] : 0u;
            const uint32_t ws = warp_scan_incl_u32(wv, lane);
            if (lane < 8u) s_warp[lane] = ws;
        }
        __syncthreads();

        const uint32_t w_base = (wid > 0u) ? s_warp[wid - 1u] : 0u;
        const uint32_t incl   = w_base + w_inc;       // count of candidates in buckets [b..255]
        const uint32_t excl   = incl - b_cnt;         // count of candidates strictly > b

        if (excl < rem_budget && incl >= rem_budget) {
            s_thresh_bucket = 255u - tid;
            s_above_count   = excl;
        }
        __syncthreads();

        prefix      |= (s_thresh_bucket << shift);
        prefix_mask |= (0xFFu << shift);
        rem_budget  -= s_above_count;
    }

    // Now `prefix` is the EXACT 32-bit threshold key and `rem_budget` is the EXACT number of
    // tie candidates (`key == prefix`) to accept in strictly ascending `pos` order!
    // Keep cursors in registers across all threads (eliminates 2 extra barriers per 256-token chunk!).
    uint32_t write_cursor = sink_end;
    uint32_t eq_cursor    = 0u;

    // Single ascending-pos compaction pass: guarantees BOTH exact ascending tie-break AND sorted output!
    for (uint32_t base = sink_end; base < local_start; base += 256u) {
        const uint32_t pos = base + tid;
        uint32_t is_gt = 0u;
        uint32_t is_eq = 0u;
        if (pos < local_start) {
            const uint32_t key = f32_to_ordered_u32(__ldg(score_row + pos));
            is_gt = (key > prefix) ? 1u : 0u;
            is_eq = (key == prefix) ? 1u : 0u;
        }

        // Prefix sum of `is_eq` across the 256-thread chunk
        const uint32_t eq_w_inc = warp_scan_incl_u32(is_eq, lane);
        if (lane == 31u) s_warp[wid] = eq_w_inc;
        __syncthreads();
        if (wid == 0u) {
            const uint32_t wv = (lane < 8u) ? s_warp[lane] : 0u;
            const uint32_t ws = warp_scan_incl_u32(wv, lane);
            if (lane < 8u) s_warp[lane] = ws;
        }
        __syncthreads();

        const uint32_t eq_base = (wid > 0u) ? s_warp[wid - 1u] : 0u;
        const uint32_t eq_rank = eq_cursor + (eq_base + eq_w_inc - is_eq);
        const uint32_t keep    = (is_gt != 0u || (is_eq != 0u && eq_rank < rem_budget)) ? 1u : 0u;
        eq_cursor += s_warp[7];

        // Prefix sum of `keep` across the 256-thread chunk
        const uint32_t kp_w_inc = warp_scan_incl_u32(keep, lane);
        if (lane == 31u) s_warp2[wid] = kp_w_inc;
        __syncthreads();
        if (wid == 0u) {
            const uint32_t wv = (lane < 8u) ? s_warp2[lane] : 0u;
            const uint32_t ws = warp_scan_incl_u32(wv, lane);
            if (lane < 8u) s_warp2[lane] = ws;
        }
        __syncthreads();

        const uint32_t kp_base = (wid > 0u) ? s_warp2[wid - 1u] : 0u;
        if (keep != 0u) {
            const uint32_t out_idx = write_cursor + (kp_base + kp_w_inc - 1u);
            if (out_idx < sink_end + budget) {
                out_row[out_idx] = pos;
            }
        }
        write_cursor += s_warp2[7];
        __syncthreads();
    }

    // Write mandatory local window `[local_start .. n_tokens)` immediately after sparse selections
    const uint32_t loc_out_base = sink_end + budget;
    for (uint32_t i = tid; i < local_cnt; i += 256u) {
        if (loc_out_base + i < top_k) {
            out_row[loc_out_base + i] = local_start + i;
        }
    }
    if (tid == 0u && active_len_out != nullptr) {
        active_len_out[qi] = out_total;
    }
}
