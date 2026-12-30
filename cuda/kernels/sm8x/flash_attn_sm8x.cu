// Oflo v8 Ampere / Ada Heterogeneous LAN Cluster Paged FlashAttention (sm_86 / sm_89)
//
// Architecture:
// - Strictly SM80+ / SM86 / SM89 safe (ZERO Blackwell-only tcgen05, TMEM, TMA, or mxf4nvf4).
// - Causal Prefill (`oflo_flash_attn_prefill_sm8x`):
//     2-stage `cp.async.cg.shared.global` double-buffered K/V tiles (`sQ[64][256]` + `sK[16][256]`
//     + `sV[16][256]` = 48 KiB exact static SMEM), 16B XOR-swizzled `ldmatrix.m8n8.x4` / `.trans`,
//     FP16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, zero `sP` SMEM traffic
//     (1:1 register handoff + quad-shuffle base-2 `exp2f` online softmax), reverse causal tile
//     scheduling, and seamless compatibility with BOTH `(q_len, n_head)` and `(ceil(q_len/64), n_head)`
//     host launch grids across head_dim <= 256 and all 4 KV dtypes.
// - Split-KV Paged Decode (`oflo_flash_attn_decode_splitkv_sm8x` + `oflo_flash_attn_splitkv_reduce_sm8x`):
//     2-stage `cp.async` double-buffered `TK = 8` SMEM pipeline (16.25 KiB -> 100% max 6 CTA/SM
//     occupancy on sm_86/sm_89), single-barrier multi-token warp reduction, base-2 tile-max online
//     softmax, and shared-weight vectorized Split-KV log-sum-exp reducer.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

constexpr float kLog2e = 1.4426950408889634074f;
constexpr float kLn2   = 0.69314718055994530942f;

__device__ __forceinline__ uint32_t fa_pack_f32x2_to_f16x2(float lo, float hi) {
    __half2 h2 = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void fa_cp_async_ca_16_z(
    void* smem_ptr, const void* gmem_ptr, uint32_t src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
#else
    if (src_bytes == 16u) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void fa_cp_async_cg_16_z(
    void* smem_ptr, const void* gmem_ptr, uint32_t src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
#else
    if (src_bytes == 16u) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void fa_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void fa_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ float fa_quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float fa_quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float sm8x_load_kv_f32(
    const void* pool, size_t elem_off, const uint16_t* scales, size_t head_slot, uint8_t kv_dtype) {
    switch (kv_dtype) {
        case OFLO_KV_FP16:
            return fp16_bits_to_f32(__ldg(&reinterpret_cast<const uint16_t*>(pool)[elem_off]));
        case OFLO_KV_BF16:
            return bf16_bits_to_f32(__ldg(&reinterpret_cast<const uint16_t*>(pool)[elem_off]));
        case OFLO_KV_FP8_E4M3: {
            float sc = (scales != nullptr) ? fp16_bits_to_f32(__ldg(&scales[head_slot])) : 1.0f;
            return fp8_e4m3_to_f32(__ldg(&reinterpret_cast<const uint8_t*>(pool)[elem_off])) * sc;
        }
        case OFLO_KV_Q8_0: {
            float sc = (scales != nullptr) ? fp16_bits_to_f32(__ldg(&scales[head_slot])) : 1.0f;
            return static_cast<float>(__ldg(&reinterpret_cast<const int8_t*>(pool)[elem_off])) * sc;
        }
        default:
            return 0.0f;
    }
}

__device__ __forceinline__ uint16_t sm8x_load_kv_f16_bits(
    const void* pool, size_t elem_off, const uint16_t* scales, size_t head_slot, uint8_t kv_dtype) {
    if (kv_dtype == OFLO_KV_FP16) {
        return __ldg(&reinterpret_cast<const uint16_t*>(pool)[elem_off]);
    }
    return f32_to_fp16_bits(sm8x_load_kv_f32(pool, elem_off, scales, head_slot, kv_dtype));
}

} // namespace

// ---------------------------------------------------------------------------
// 1. `cp.async` Double-Buffered FP16 Tensor Core Paged FlashAttention-2 Prefill
//    SMEM: sQ[64][256] (32 KiB) + sK[16][256] (8 KiB) + sV[16][256] (8 KiB) = 48 KiB exact.
//    Works seamlessly for BOTH `(q_len, n_head)` (dispatch.rs) AND `(ceil(q_len/64), n_head)` grids,
//    across `blockDim.x in {32, 64, 128, 256}` and all `head_dim <= 256`, all 4 KV dtypes.
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_flash_attn_prefill_sm8x(OfloFlashAttnDesc desc) {
    constexpr uint32_t BR_MAX = 64u;
    constexpr uint32_t BC     = 16u;
    constexpr uint32_t D_MAX  = 256u;

    __shared__ alignas(16) uint16_t sQ[BR_MAX][D_MAX]; // 32,768 B (16B XOR-swizzled FP16)
    __shared__ alignas(16) uint16_t sK[BC][D_MAX];     //  8,192 B (16B XOR-swizzled FP16)
    __shared__ alignas(16) uint16_t sV[BC][D_MAX];     //  8,192 B (16B XOR-swizzled FP16)

    const uint32_t n_threads = blockDim.x;
    const uint32_t mma_warps = min(n_threads >> 5, 4u);
    if (mma_warps == 0u || blockIdx.y >= desc.n_head) return;

    const uint32_t br_eff      = mma_warps * 16u; // 16, 32, or 64
    const uint32_t num_q_tiles = (desc.q_len + br_eff - 1u) / br_eff;
    if (blockIdx.x >= num_q_tiles) return;

    // Reverse causal block scheduling: longest causal blocks launch first (eliminates wave tail)
    const uint32_t q_blk_idx = desc.causal ? (num_q_tiles - 1u - blockIdx.x) : blockIdx.x;
    const uint32_t q_block   = q_blk_idx * br_eff;
    const uint32_t h         = blockIdx.y;

    const uint32_t tid       = threadIdx.x;
    const uint32_t warp      = tid >> 5;
    const uint32_t lane      = tid & 31u;
    const bool     is_mma    = (warp < mma_warps);
    const uint32_t warp_m    = warp * 16u;
    const uint32_t gid       = lane >> 2;  // 0..7
    const uint32_t tgrp      = lane & 3u;  // 0..3
    const uint32_t mat       = lane >> 3;  // 0..3
    const uint32_t sub_r     = lane & 7u;  // 0..7

    const uint32_t head_dim       = min(desc.head_dim, D_MAX);
    const uint32_t head_dim_pad16 = (head_dim + 15u) & ~15u;
    const uint32_t n_d_tiles      = (head_dim + 7u) >> 3; // <= 32

    const uint32_t gqa_ratio = desc.n_head / desc.n_kv;
    const uint32_t kv_h      = h / gqa_ratio;

    const void*     k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void*     v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc   = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc   = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    const bool can_cp_async_q =
        (desc.q_is_fp16 != 0u) && (desc.head_dim <= D_MAX) &&
        ((desc.head_dim & 15u) == 0u) && ((desc.q_ptr & 15ull) == 0ull);
    const bool can_cp_async_kv =
        (desc.kv_dtype == OFLO_KV_FP16) && (desc.head_dim <= D_MAX) &&
        ((desc.head_dim & 15u) == 0u) &&
        ((desc.k_cache_ptr & 15ull) == 0ull) && ((desc.v_cache_ptr & 15ull) == 0ull);
    const bool single_page_bc =
        (desc.page_tokens >= BC) && ((desc.page_tokens & (BC - 1u)) == 0u);

    // 1. Collaboratively load Q[q_block..+br_eff) into 16B XOR-swizzled sQ (FP16)
    if (can_cp_async_q) {
        const uint32_t vecs_per_row = head_dim >> 3;
        const uint32_t total_vecs   = br_eff * vecs_per_row;
        for (uint32_t v = tid; v < total_vecs; v += n_threads) {
            const uint32_t lq      = v / vecs_per_row;
            const uint32_t vd      = v - lq * vecs_per_row;
            const uint32_t vd_swiz = vd ^ (lq & 7u);
            const uint32_t gq      = q_block + lq;
            const bool ok          = (gq < desc.q_len);
            const void* src        = ok
                ? (reinterpret_cast<const uint16_t*>(desc.q_ptr) +
                   (static_cast<size_t>(gq) * desc.n_head + h) * desc.head_dim + vd * 8u)
                : reinterpret_cast<const void*>(desc.q_ptr);
            fa_cp_async_ca_16_z(&sQ[lq][vd_swiz * 8u], src, ok ? 16u : 0u);
        }
    } else if ((desc.q_is_fp16 == 0u) && (desc.head_dim <= D_MAX) &&
               ((desc.head_dim & 15u) == 0u) && ((desc.q_ptr & 15ull) == 0ull)) {
        const uint32_t vecs_per_row = head_dim >> 3;
        const uint32_t total_vecs   = br_eff * vecs_per_row;
        for (uint32_t v = tid; v < total_vecs; v += n_threads) {
            const uint32_t lq      = v / vecs_per_row;
            const uint32_t vd      = v - lq * vecs_per_row;
            const uint32_t vd_swiz = vd ^ (lq & 7u);
            const uint32_t gq      = q_block + lq;
            uint4 data = make_uint4(0u, 0u, 0u, 0u);
            if (gq < desc.q_len) {
                const size_t q_off = (static_cast<size_t>(gq) * desc.n_head + h) * desc.head_dim + vd * 8u;
                const float* qf = reinterpret_cast<const float*>(desc.q_ptr) + q_off;
                const float4 f0 = __ldg(reinterpret_cast<const float4*>(qf));
                const float4 f1 = __ldg(reinterpret_cast<const float4*>(qf + 4u));
                data.x = fa_pack_f32x2_to_f16x2(f0.x, f0.y);
                data.y = fa_pack_f32x2_to_f16x2(f0.z, f0.w);
                data.z = fa_pack_f32x2_to_f16x2(f1.x, f1.y);
                data.w = fa_pack_f32x2_to_f16x2(f1.z, f1.w);
            }
            *reinterpret_cast<uint4*>(&sQ[lq][vd_swiz * 8u]) = data;
        }
    } else {
        const uint32_t q_total = br_eff * head_dim_pad16;
        for (uint32_t idx = tid; idx < q_total; idx += n_threads) {
            const uint32_t lq = idx / head_dim_pad16;
            const uint32_t d  = idx - lq * head_dim_pad16;
            const uint32_t gq = q_block + lq;
            uint16_t qh = 0u;
            if (gq < desc.q_len && d < head_dim) {
                const size_t q_off = (static_cast<size_t>(gq) * desc.n_head + h) * desc.head_dim + d;
                qh = (desc.q_is_fp16 != 0u)
                    ? __ldg(&reinterpret_cast<const uint16_t*>(desc.q_ptr)[q_off])
                    : f32_to_fp16_bits(__ldg(&reinterpret_cast<const float*>(desc.q_ptr)[q_off]));
            }
            sQ[lq][d ^ ((lq & 7u) << 3)] = qh;
        }
    }

    // Exact KV loop bounds for this query tile
    const uint32_t q_valid_end      = min(desc.q_len, q_block + br_eff);
    const uint32_t max_q_pos        = desc.start_pos + (q_valid_end - 1u);
    const uint32_t min_q_pos        = desc.start_pos + q_block;
    const uint32_t kv_block_hi      = desc.causal ? min(desc.kv_len, max_q_pos + 1u) : desc.kv_len;
    const uint32_t kv_block_lo      = (desc.sliding_window > 0u && min_q_pos + 1u > desc.sliding_window)
        ? (min_q_pos + 1u - desc.sliding_window)
        : 0u;
    const uint32_t kv_start_aligned = (kv_block_lo / BC) * BC;

    auto issue_kv_async = [&] __device__ (uint16_t (&dst)[BC][D_MAX], const void* pool, uint32_t kv_base, uint32_t kv_valid) {
        const uint32_t vecs_per_row = head_dim >> 3;
        const uint32_t total_vecs   = BC * vecs_per_row;
        const uint32_t cached_ppage = (single_page_bc && kv_valid > 0u) ? __ldg(&ptable[kv_base / desc.page_tokens]) : 0u;
        const uint32_t cached_pslot = single_page_bc ? (kv_base % desc.page_tokens) : 0u;
        for (uint32_t v = tid; v < total_vecs; v += n_threads) {
            const uint32_t lk      = v / vecs_per_row;
            const uint32_t vd      = v - lk * vecs_per_row;
            const uint32_t vd_swiz = vd ^ (lk & 7u);
            const bool ok          = (lk < kv_valid);
            const void* src        = pool;
            if (ok) {
                const uint32_t pos   = kv_base + lk;
                const uint32_t ppage = single_page_bc ? cached_ppage : __ldg(&ptable[pos / desc.page_tokens]);
                const uint32_t pslot = single_page_bc ? (cached_pslot + lk) : (pos % desc.page_tokens);
                const size_t head_slot =
                    (static_cast<size_t>(ppage) * desc.page_tokens + pslot) * desc.n_kv + kv_h;
                src = reinterpret_cast<const uint16_t*>(pool) + head_slot * desc.head_dim + vd * 8u;
            }
            fa_cp_async_cg_16_z(&dst[lk][vd_swiz * 8u], src, ok ? 16u : 0u);
        }
    };

    auto load_kv_sync = [&] __device__ (
        uint16_t (&dst)[BC][D_MAX], const void* pool, const uint16_t* scales, uint32_t kv_base, uint32_t kv_valid) {
        const uint32_t total = BC * head_dim_pad16;
        const uint32_t cached_ppage = (single_page_bc && kv_valid > 0u) ? __ldg(&ptable[kv_base / desc.page_tokens]) : 0u;
        const uint32_t cached_pslot = single_page_bc ? (kv_base % desc.page_tokens) : 0u;
        for (uint32_t idx = tid; idx < total; idx += n_threads) {
            const uint32_t lk = idx / head_dim_pad16;
            const uint32_t d  = idx - lk * head_dim_pad16;
            uint16_t val = 0u;
            if (lk < kv_valid && d < head_dim) {
                const uint32_t pos   = kv_base + lk;
                const uint32_t ppage = single_page_bc ? cached_ppage : __ldg(&ptable[pos / desc.page_tokens]);
                const uint32_t pslot = single_page_bc ? (cached_pslot + lk) : (pos % desc.page_tokens);
                const size_t head_slot =
                    (static_cast<size_t>(ppage) * desc.page_tokens + pslot) * desc.n_kv + kv_h;
                val = sm8x_load_kv_f16_bits(pool, head_slot * desc.head_dim + d, scales, head_slot, desc.kv_dtype);
            }
            dst[lk][d ^ ((lk & 7u) << 3)] = val;
        }
    };

    // Prologue: overlap Q load completion with first K tile (`sK`)!
    if (kv_start_aligned < kv_block_hi) {
        const uint32_t kv_valid0 = min(BC, kv_block_hi - kv_start_aligned);
        if (can_cp_async_kv) {
            issue_kv_async(sK, k_pool, kv_start_aligned, kv_valid0);
        } else {
            load_kv_sync(sK, k_pool, k_sc, kv_start_aligned, kv_valid0);
        }
    }
    if (can_cp_async_q || (can_cp_async_kv && kv_start_aligned < kv_block_hi)) {
        cp_async_commit();
        cp_async_wait_group<0>();
    }
    __syncthreads();

    // Online softmax state in base-2 log space (`exp2f` = single MUFU.EX2)
    const float scale_log2e   = desc.scale * kLog2e;
    const float softcap_log2e = desc.logit_softcap * kLog2e;
    const bool  has_softcap   = (desc.logit_softcap > 0.0f);
    const float inv_softcap   = has_softcap ? (desc.scale / desc.logit_softcap) : 0.0f;

    float m_r0 = -1e30f, l_r0 = 0.0f;
    float m_r1 = -1e30f, l_r1 = 0.0f;

    // FP32 output accumulators for full head_dim (compile-time constant indices -> 0 spills!)
    float o_acc[32][4];
    #pragma unroll
    for (int id = 0; id < 32; ++id) {
        o_acc[id][0] = 0.0f;
        o_acc[id][1] = 0.0f;
        o_acc[id][2] = 0.0f;
        o_acc[id][3] = 0.0f;
    }

    const uint32_t r0_local = warp_m + gid;
    const uint32_t r1_local = r0_local + 8u;
    const uint32_t q_pos_r0 = desc.start_pos + q_block + r0_local;
    const uint32_t q_pos_r1 = desc.start_pos + q_block + r1_local;
    const bool     r0_valid = (q_block + r0_local) < desc.q_len;
    const bool     r1_valid = (q_block + r1_local) < desc.q_len;

    // Precompute warp-lane static ldmatrix row/swizzle offsets
    const uint32_t q_ldm_row  = warp_m + ((mat & 1u) << 3) + sub_r;
    const uint32_t q_ldm_swiz = (q_ldm_row & 7u) << 3;
    const uint32_t q_ldm_coff = (mat >> 1) << 3;
    const uint32_t k_ldm_roff = ((mat >> 1) << 3) + sub_r;
    const uint32_t k_ldm_swiz = (k_ldm_roff & 7u) << 3;
    const uint32_t k_ldm_coff = (mat & 1u) << 3;
    const uint32_t v_ldm_roff = ((mat & 1u) << 3) + sub_r;
    const uint32_t v_ldm_swiz = (v_ldm_roff & 7u) << 3;
    const uint32_t v_ldm_cadd = (mat >> 1) << 3;

    // 2. Main 2-Stage Double-Buffered FlashAttention-2 Loop (Bc = 16)
    //    Overlaps V[t] cp.async with Q@K[t]^T MMA, and K[t+1] cp.async with P@V[t] MMA!
    for (uint32_t kv_base = kv_start_aligned; kv_base < kv_block_hi; kv_base += BC) {
        const uint32_t kv_valid = min(BC, kv_block_hi - kv_base);

        // 2a. Start async stream of V[kv_base] -> sV while warps compute Q @ sK^T!
        if (can_cp_async_kv) {
            issue_kv_async(sV, v_pool, kv_base, kv_valid);
            cp_async_commit();
        }

        uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;

        // 2b. Compute S[16, 16] = Q[16, D] @ sK[16, D]^T + base-2 online softmax + FP16 P pack
        if (is_mma) {
            float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

            for (uint32_t dk = 0u; dk < head_dim; dk += 16u) {
                uint32_t a0, a1, a2, a3;
                uint32_t kb0, kb1, kb2, kb3;
                fa_ldmatrix_x4(a0, a1, a2, a3, &sQ[q_ldm_row][(dk + q_ldm_coff) ^ q_ldm_swiz]);
                fa_ldmatrix_x4(kb0, kb1, kb2, kb3, &sK[k_ldm_roff][(dk + k_ldm_coff) ^ k_ldm_swiz]);
                mma_m16n8k16_f16_f32(
                    s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
                    a0, a1, a2, a3, kb0, kb1,
                    s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
                mma_m16n8k16_f16_f32(
                    s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
                    a0, a1, a2, a3, kb2, kb3,
                    s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
            }

            float row_max_r0 = -1e30f;
            float row_max_r1 = -1e30f;

            const bool need_mask = (kv_base + BC > min_q_pos) || (kv_base + BC > desc.kv_len) ||
                                   (desc.sliding_window > 0u) || (q_block + br_eff > desc.q_len);

            if (!need_mask && !has_softcap) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    s_acc[in][0] *= scale_log2e;
                    s_acc[in][1] *= scale_log2e;
                    s_acc[in][2] *= scale_log2e;
                    s_acc[in][3] *= scale_log2e;
                    row_max_r0 = fmaxf(row_max_r0, fmaxf(s_acc[in][0], s_acc[in][1]));
                    row_max_r1 = fmaxf(row_max_r1, fmaxf(s_acc[in][2], s_acc[in][3]));
                }
            } else {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const uint32_t pos0 = kv_base + in * 8u + tgrp * 2u;
                    const uint32_t pos1 = pos0 + 1u;

                    auto apply_mask = [&] __device__ (float s, uint32_t pos, uint32_t q_pos, bool qv) -> float {
                        bool ok = qv && (pos < desc.kv_len);
                        if (desc.causal && pos > q_pos) ok = false;
                        if (desc.sliding_window > 0u && pos + desc.sliding_window <= q_pos) ok = false;
                        if (!ok) return -1e30f;
                        return has_softcap ? (tanhf(s * inv_softcap) * softcap_log2e) : (s * scale_log2e);
                    };

                    s_acc[in][0] = apply_mask(s_acc[in][0], pos0, q_pos_r0, r0_valid);
                    s_acc[in][1] = apply_mask(s_acc[in][1], pos1, q_pos_r0, r0_valid);
                    s_acc[in][2] = apply_mask(s_acc[in][2], pos0, q_pos_r1, r1_valid);
                    s_acc[in][3] = apply_mask(s_acc[in][3], pos1, q_pos_r1, r1_valid);

                    row_max_r0 = fmaxf(row_max_r0, fmaxf(s_acc[in][0], s_acc[in][1]));
                    row_max_r1 = fmaxf(row_max_r1, fmaxf(s_acc[in][2], s_acc[in][3]));
                }
            }

            row_max_r0 = fa_quad_reduce_max(row_max_r0);
            row_max_r1 = fa_quad_reduce_max(row_max_r1);

            const float m_new_r0 = fmaxf(m_r0, row_max_r0);
            const float m_new_r1 = fmaxf(m_r1, row_max_r1);
            const float alpha_r0 = (l_r0 > 0.0f && m_new_r0 > -1e29f) ? exp2f(m_r0 - m_new_r0) : 0.0f;
            const float alpha_r1 = (l_r1 > 0.0f && m_new_r1 > -1e29f) ? exp2f(m_r1 - m_new_r1) : 0.0f;

            #pragma unroll
            for (uint32_t id = 0u; id < 32u; ++id) {
                if (id < n_d_tiles) {
                    o_acc[id][0] *= alpha_r0;
                    o_acc[id][1] *= alpha_r0;
                    o_acc[id][2] *= alpha_r1;
                    o_acc[id][3] *= alpha_r1;
                }
            }

            const float e00 = (s_acc[0][0] > -1e29f) ? exp2f(s_acc[0][0] - m_new_r0) : 0.0f;
            const float e01 = (s_acc[0][1] > -1e29f) ? exp2f(s_acc[0][1] - m_new_r0) : 0.0f;
            const float e02 = (s_acc[0][2] > -1e29f) ? exp2f(s_acc[0][2] - m_new_r1) : 0.0f;
            const float e03 = (s_acc[0][3] > -1e29f) ? exp2f(s_acc[0][3] - m_new_r1) : 0.0f;
            const float e10 = (s_acc[1][0] > -1e29f) ? exp2f(s_acc[1][0] - m_new_r0) : 0.0f;
            const float e11 = (s_acc[1][1] > -1e29f) ? exp2f(s_acc[1][1] - m_new_r0) : 0.0f;
            const float e12 = (s_acc[1][2] > -1e29f) ? exp2f(s_acc[1][2] - m_new_r1) : 0.0f;
            const float e13 = (s_acc[1][3] > -1e29f) ? exp2f(s_acc[1][3] - m_new_r1) : 0.0f;

            p0 = fa_pack_f32x2_to_f16x2(e00, e01);
            p1 = fa_pack_f32x2_to_f16x2(e02, e03);
            p2 = fa_pack_f32x2_to_f16x2(e10, e11);
            p3 = fa_pack_f32x2_to_f16x2(e12, e13);

            const float p_sum_r0 = fa_quad_reduce_sum((e00 + e01) + (e10 + e11));
            const float p_sum_r1 = fa_quad_reduce_sum((e02 + e03) + (e12 + e13));
            l_r0 = fmaf(alpha_r0, l_r0, p_sum_r0);
            l_r1 = fmaf(alpha_r1, l_r1, p_sum_r1);
            m_r0 = m_new_r0;
            m_r1 = m_new_r1;
        }

        // 2c. Complete V[kv_base] load into sV (and guarantee all warps finished reading sK!)
        if (can_cp_async_kv) {
            cp_async_wait_group<0>();
        } else {
            load_kv_sync(sV, v_pool, v_sc, kv_base, kv_valid);
        }
        __syncthreads();

        // 2d. Start async stream of next K[kv_base + BC] -> sK while warps compute P @ sV!
        const uint32_t next_kv  = kv_base + BC;
        const bool     has_next = (next_kv < kv_block_hi);
        if (has_next && can_cp_async_kv) {
            issue_kv_async(sK, k_pool, next_kv, min(BC, kv_block_hi - next_kv));
            cp_async_commit();
        }

        // 2e. Accumulate O[16, head_dim] += P[16, 16] @ sV[16, head_dim] via ldmatrix.x4.trans!
        if (is_mma) {
            #pragma unroll
            for (uint32_t id = 0u; id < 32u; id += 2u) {
                if (id >= n_d_tiles) break;
                const uint32_t v_col_swiz = (id * 8u + v_ldm_cadd) ^ v_ldm_swiz;
                uint32_t vb0, vb1, vb2, vb3;
                fa_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sV[v_ldm_roff][v_col_swiz]);
                mma_m16n8k16_f16_f32(
                    o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3],
                    p0, p1, p2, p3, vb0, vb1,
                    o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3]);
                if (id + 1u < n_d_tiles) {
                    mma_m16n8k16_f16_f32(
                        o_acc[id + 1u][0], o_acc[id + 1u][1], o_acc[id + 1u][2], o_acc[id + 1u][3],
                        p0, p1, p2, p3, vb2, vb3,
                        o_acc[id + 1u][0], o_acc[id + 1u][1], o_acc[id + 1u][2], o_acc[id + 1u][3]);
                }
            }
        }

        // 2f. Complete next K tile load (and guarantee all warps finished reading sV!)
        if (has_next) {
            if (can_cp_async_kv) {
                cp_async_wait_group<0>();
            } else {
                load_kv_sync(sK, k_pool, k_sc, next_kv, min(BC, kv_block_hi - next_kv));
            }
            __syncthreads();
        }
    }

    // 3. Finalize O = O / l and write to global FP32 output
    if (is_mma) {
        const float inv_l0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
        const float inv_l1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
        float* out_f32 = reinterpret_cast<float*>(desc.out_ptr);

        const uint32_t gq0 = q_block + r0_local;
        const uint32_t gq1 = q_block + r1_local;

        #pragma unroll
        for (uint32_t id = 0u; id < 32u; ++id) {
            if (id >= n_d_tiles) break;
            const uint32_t d0 = id * 8u + tgrp * 2u;
            const uint32_t d1 = d0 + 1u;
            if (gq0 < desc.q_len) {
                const size_t base = (static_cast<size_t>(gq0) * desc.n_head + h) * desc.head_dim;
                if (d0 < head_dim) out_f32[base + d0] = o_acc[id][0] * inv_l0;
                if (d1 < head_dim) out_f32[base + d1] = o_acc[id][1] * inv_l0;
            }
            if (gq1 < desc.q_len) {
                const size_t base = (static_cast<size_t>(gq1) * desc.n_head + h) * desc.head_dim;
                if (d0 < head_dim) out_f32[base + d0] = o_acc[id][2] * inv_l1;
                if (d1 < head_dim) out_f32[base + d1] = o_acc[id][3] * inv_l1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. `cp.async` Double-Buffered Split-KV Paged Decode Kernel (Phase 1)
//    Grid:  (n_splits, n_head, q_len)
//    Block: (head_dim.clamp(32, 256))
//    SMEM:  16.25 KiB -> 100% max 6 CTA/SM occupancy on Ampere sm_86 & Ada sm_89!
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_flash_attn_decode_splitkv_sm8x(OfloFlashAttnDesc desc) {
    constexpr uint32_t TK    = 8u;
    constexpr uint32_t D_MAX = 256u;

    const uint32_t sp = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t qi = blockIdx.z;
    if (sp >= desc.n_splits || h >= desc.n_head || qi >= desc.q_len) return;

    __shared__ alignas(16) uint16_t sK[2][TK][D_MAX]; // 8,192 B
    __shared__ alignas(16) uint16_t sV[2][TK][D_MAX]; // 8,192 B
    __shared__ float s_red[8][TK];                    //   256 B (warp partial sums for TK tokens)

    const uint32_t d       = threadIdx.x;
    const uint32_t lane    = d & 31u;
    const uint32_t wid     = d >> 5;
    const uint32_t nwarps  = (blockDim.x + 31u) >> 5;
    const uint32_t head_dim = min(desc.head_dim, D_MAX);
    const bool     d_valid = (d < head_dim);

    const uint32_t kv_h = h / (desc.n_head / desc.n_kv);
    const size_t q_off  = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + d;
    float q_val = 0.0f;
    if (d_valid) {
        q_val = (desc.q_is_fp16 != 0u)
            ? fp16_bits_to_f32(__ldg(&reinterpret_cast<const uint16_t*>(desc.q_ptr)[q_off]))
            : __ldg(&reinterpret_cast<const float*>(desc.q_ptr)[q_off]);
    }

    const uint32_t kv_end = desc.causal ? min(desc.kv_len, desc.start_pos + qi + 1u) : desc.kv_len;
    const uint32_t kv_min = (desc.sliding_window > 0u && kv_end > desc.sliding_window)
        ? (kv_end - desc.sliding_window) : 0u;
    const uint32_t total_span = (kv_end > kv_min) ? (kv_end - kv_min) : 0u;
    const uint32_t per_split  = (total_span + desc.n_splits - 1u) / desc.n_splits;
    const uint32_t sp_beg     = kv_min + sp * per_split;
    const uint32_t sp_end     = min(kv_end, sp_beg + per_split);

    const void*     k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void*     v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc   = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc   = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    const float scale_log2e   = desc.scale * kLog2e;
    const float softcap_log2e = desc.logit_softcap * kLog2e;
    const bool  has_softcap   = (desc.logit_softcap > 0.0f);
    const float inv_softcap   = has_softcap ? (desc.scale / desc.logit_softcap) : 0.0f;

    float m_run = -1e30f; // base-2 log space
    float l_run = 0.0f;
    float o_acc = 0.0f;

    const bool use_cp_async =
        (desc.kv_dtype == OFLO_KV_FP16) &&
        (desc.head_dim <= D_MAX) &&
        ((desc.head_dim & 7u) == 0u) &&
        ((desc.k_cache_ptr & 15ull) == 0ull) &&
        ((desc.v_cache_ptr & 15ull) == 0ull) &&
        (blockDim.x >= head_dim);

    if (use_cp_async && sp_beg < sp_end) {
        const uint32_t vecs_per_row = head_dim >> 3;
        const uint32_t total_vecs   = TK * vecs_per_row;

        auto issue_pair = [&] __device__ (uint32_t st, uint32_t tb, uint32_t cnt) {
            for (uint32_t v = d; v < total_vecs; v += blockDim.x) {
                const uint32_t lt = v / vecs_per_row;
                const uint32_t vd = v - lt * vecs_per_row;
                const bool ok = (lt < cnt);
                const void* k_src = k_pool;
                const void* v_src = v_pool;
                if (ok) {
                    const uint32_t pos   = tb + lt;
                    const uint32_t ppage = __ldg(&ptable[pos / desc.page_tokens]);
                    const uint32_t pslot = pos % desc.page_tokens;
                    const size_t head_slot =
                        (static_cast<size_t>(ppage) * desc.page_tokens + pslot) * desc.n_kv + kv_h;
                    const size_t elem_off = head_slot * desc.head_dim + vd * 8u;
                    k_src = reinterpret_cast<const uint16_t*>(k_pool) + elem_off;
                    v_src = reinterpret_cast<const uint16_t*>(v_pool) + elem_off;
                }
                fa_cp_async_cg_16_z(&sK[st][lt][vd * 8u], k_src, ok ? 16u : 0u);
                fa_cp_async_cg_16_z(&sV[st][lt][vd * 8u], v_src, ok ? 16u : 0u);
            }
            cp_async_commit();
        };

        // Prologue: stage 0
        issue_pair(0u, sp_beg, min(TK, sp_end - sp_beg));
        cp_async_wait_group<0>();
        __syncthreads();

        uint32_t tile_idx = 0u;
        for (uint32_t tb = sp_beg; tb < sp_end; tb += TK, ++tile_idx) {
            const uint32_t cur      = tile_idx & 1u;
            const uint32_t nxt      = cur ^ 1u;
            const uint32_t cnt      = min(TK, sp_end - tb);
            const bool     has_next = (tb + TK < sp_end);

            if (has_next) {
                issue_pair(nxt, tb + TK, min(TK, sp_end - (tb + TK)));
            }

            // Compute all TK warp-reduced partial QK dots (1 single barrier for all 8 tokens!)
            float wsum[TK];
            #pragma unroll
            for (uint32_t t = 0u; t < TK; ++t) {
                const float kv = (d_valid && t < cnt) ? fp16_bits_to_f32(sK[cur][t][d]) : 0.0f;
                wsum[t] = warp_reduce_sum(q_val * kv);
            }
            if (lane == 0u) {
                #pragma unroll
                for (uint32_t t = 0u; t < TK; ++t) s_red[wid][t] = wsum[t];
            }
            __syncthreads();

            float scores[TK];
            float tile_max = -1e30f;
            #pragma unroll
            for (uint32_t t = 0u; t < TK; ++t) {
                if (t < cnt) {
                    float qk = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        if (w < nwarps) qk += s_red[w][t];
                    }
                    const float sc = has_softcap
                        ? (tanhf(qk * inv_softcap) * softcap_log2e)
                        : (qk * scale_log2e);
                    scores[t] = sc;
                    tile_max = fmaxf(tile_max, sc);
                } else {
                    scores[t] = -1e30f;
                }
            }

            const float m_new = fmaxf(m_run, tile_max);
            const float alpha = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;
            o_acc *= alpha;
            l_run *= alpha;
            #pragma unroll
            for (uint32_t t = 0u; t < TK; ++t) {
                if (t < cnt) {
                    const float p = exp2f(scores[t] - m_new);
                    l_run += p;
                    if (d_valid) {
                        o_acc = fmaf(p, fp16_bits_to_f32(sV[cur][t][d]), o_acc);
                    }
                }
            }
            m_run = m_new;

            if (has_next) {
                cp_async_wait_group<0>();
                __syncthreads();
            }
        }
    } else {
        // Batched TK_GEN=4 full-FP32 path for BF16 / FP8_E4M3 / Q8_0 / odd head_dim
        constexpr uint32_t TK_GEN = 4u;
        for (uint32_t tb = sp_beg; tb < sp_end; tb += TK_GEN) {
            const uint32_t cnt = min(TK_GEN, sp_end - tb);
            float v_reg[TK_GEN];
            float wsum[TK_GEN];
            #pragma unroll
            for (uint32_t t = 0u; t < TK_GEN; ++t) {
                float kv = 0.0f;
                float vv = 0.0f;
                if (d_valid && t < cnt) {
                    const uint32_t pos   = tb + t;
                    const uint32_t ppage = __ldg(&ptable[pos / desc.page_tokens]);
                    const size_t head_slot =
                        (static_cast<size_t>(ppage) * desc.page_tokens + (pos % desc.page_tokens)) * desc.n_kv + kv_h;
                    const size_t elem_off = head_slot * desc.head_dim + d;
                    kv = sm8x_load_kv_f32(k_pool, elem_off, k_sc, head_slot, desc.kv_dtype);
                    vv = sm8x_load_kv_f32(v_pool, elem_off, v_sc, head_slot, desc.kv_dtype);
                }
                v_reg[t] = vv;
                wsum[t]  = warp_reduce_sum(q_val * kv);
            }
            if (lane == 0u) {
                #pragma unroll
                for (uint32_t t = 0u; t < TK_GEN; ++t) s_red[wid][t] = wsum[t];
            }
            __syncthreads();

            float scores[TK_GEN];
            float tile_max = -1e30f;
            #pragma unroll
            for (uint32_t t = 0u; t < TK_GEN; ++t) {
                if (t < cnt) {
                    float qk = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        if (w < nwarps) qk += s_red[w][t];
                    }
                    const float sc = has_softcap
                        ? (tanhf(qk * inv_softcap) * softcap_log2e)
                        : (qk * scale_log2e);
                    scores[t] = sc;
                    tile_max = fmaxf(tile_max, sc);
                } else {
                    scores[t] = -1e30f;
                }
            }

            const float m_new = fmaxf(m_run, tile_max);
            const float alpha = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;
            o_acc *= alpha;
            l_run *= alpha;
            #pragma unroll
            for (uint32_t t = 0u; t < TK_GEN; ++t) {
                if (t < cnt) {
                    const float p = exp2f(scores[t] - m_new);
                    l_run += p;
                    o_acc = fmaf(p, v_reg[t], o_acc);
                }
            }
            m_run = m_new;
            __syncthreads();
        }
    }

    const size_t p_idx = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits + sp;
    if (d_valid) {
        reinterpret_cast<float*>(desc.split_partial_o_ptr)[p_idx * desc.head_dim + d] =
            (l_run > 0.0f) ? (o_acc / l_run) : 0.0f;
    }
    if (d == 0u) {
        float* lse = reinterpret_cast<float*>(desc.split_partial_lse_ptr);
        // Convert base-2 max back to natural-log space for exact ABI compatibility with reducer!
        lse[p_idx * 2u + 0u] = (l_run > 0.0f) ? (m_run * kLn2) : -1e30f;
        lse[p_idx * 2u + 1u] = l_run;
    }
}

// ---------------------------------------------------------------------------
// 3. Split-KV Online Log-Sum-Exp Reduce Kernel (Phase 2)
//    Grid:  (q_len, n_head)
//    Block: (head_dim.clamp(32, 256))
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_flash_attn_splitkv_reduce_sm8x(OfloFlashAttnDesc desc) {
    constexpr uint32_t MAX_SHARED_SPLITS = 256u;

    const uint32_t qi = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    if (qi >= desc.q_len || h >= desc.n_head) return;

    __shared__ float s_w[MAX_SHARED_SPLITS];
    __shared__ float s_warp[8];
    __shared__ float s_m_global;
    __shared__ float s_inv_l;

    const uint32_t d       = threadIdx.x;
    const uint32_t lane    = d & 31u;
    const uint32_t wid     = d >> 5;
    const uint32_t nwarps  = (blockDim.x + 31u) >> 5;
    const bool     d_valid = (d < desc.head_dim);

    const float* part_o   = reinterpret_cast<const float*>(desc.split_partial_o_ptr);
    const float* part_lse = reinterpret_cast<const float*>(desc.split_partial_lse_ptr);
    const size_t base_sp  = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits;

    if (desc.n_splits <= MAX_SHARED_SPLITS) {
        // Collaborative parallel max reduction across splits (zero redundant per-d exp calls!)
        float local_m = -1e30f;
        for (uint32_t sp = d; sp < desc.n_splits; sp += blockDim.x) {
            const float l_sp = __ldg(&part_lse[(base_sp + sp) * 2u + 1u]);
            if (l_sp > 0.0f) {
                local_m = fmaxf(local_m, __ldg(&part_lse[(base_sp + sp) * 2u + 0u]));
            }
        }
        local_m = warp_reduce_max(local_m);
        if (lane == 0u) s_warp[wid] = local_m;
        __syncthreads();
        if (d == 0u) {
            float mg = -1e30f;
            for (uint32_t w = 0u; w < nwarps; ++w) mg = fmaxf(mg, s_warp[w]);
            s_m_global = mg;
        }
        __syncthreads();

        const float m_global = s_m_global;
        float local_l = 0.0f;
        for (uint32_t sp = d; sp < desc.n_splits; sp += blockDim.x) {
            const float m_sp = __ldg(&part_lse[(base_sp + sp) * 2u + 0u]);
            const float l_sp = __ldg(&part_lse[(base_sp + sp) * 2u + 1u]);
            const float w = (l_sp > 0.0f) ? (l_sp * exp2f((m_sp - m_global) * kLog2e)) : 0.0f;
            s_w[sp] = w;
            local_l += w;
        }
        local_l = warp_reduce_sum(local_l);
        if (lane == 0u) s_warp[wid] = local_l;
        __syncthreads();
        if (d == 0u) {
            float l_sum = 0.0f;
            for (uint32_t w = 0u; w < nwarps; ++w) l_sum += s_warp[w];
            s_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        }
        __syncthreads();

        if (d_valid) {
            float o_sum = 0.0f;
            uint32_t sp = 0u;
            for (; sp + 3u < desc.n_splits; sp += 4u) {
                o_sum = fmaf(s_w[sp + 0u], __ldg(&part_o[(base_sp + sp + 0u) * desc.head_dim + d]), o_sum);
                o_sum = fmaf(s_w[sp + 1u], __ldg(&part_o[(base_sp + sp + 1u) * desc.head_dim + d]), o_sum);
                o_sum = fmaf(s_w[sp + 2u], __ldg(&part_o[(base_sp + sp + 2u) * desc.head_dim + d]), o_sum);
                o_sum = fmaf(s_w[sp + 3u], __ldg(&part_o[(base_sp + sp + 3u) * desc.head_dim + d]), o_sum);
            }
            for (; sp < desc.n_splits; ++sp) {
                o_sum = fmaf(s_w[sp], __ldg(&part_o[(base_sp + sp) * desc.head_dim + d]), o_sum);
            }
            const size_t out_off = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + d;
            reinterpret_cast<float*>(desc.out_ptr)[out_off] = o_sum * s_inv_l;
        }
        return;
    }

    // Fallback for extreme n_splits > 256
    if (!d_valid) return;
    float m_global = -1e30f;
    for (uint32_t sp = 0u; sp < desc.n_splits; ++sp) {
        if (__ldg(&part_lse[(base_sp + sp) * 2u + 1u]) > 0.0f) {
            m_global = fmaxf(m_global, __ldg(&part_lse[(base_sp + sp) * 2u + 0u]));
        }
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (uint32_t sp = 0u; sp < desc.n_splits; ++sp) {
        const float m_sp = __ldg(&part_lse[(base_sp + sp) * 2u + 0u]);
        const float l_sp = __ldg(&part_lse[(base_sp + sp) * 2u + 1u]);
        if (l_sp > 0.0f) {
            const float w = l_sp * exp2f((m_sp - m_global) * kLog2e);
            l_sum += w;
            o_sum = fmaf(w, __ldg(&part_o[(base_sp + sp) * desc.head_dim + d]), o_sum);
        }
    }
    const size_t out_off = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + d;
    reinterpret_cast<float*>(desc.out_ptr)[out_off] = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
}
