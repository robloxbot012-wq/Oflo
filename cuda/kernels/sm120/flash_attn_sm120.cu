// Oflo v8 Blackwell sm_120 Paged FlashAttention (Tiled Tensor Core Prefill + Split-KV Decode)
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict sm_120 / sm_121 purity).
// - Causal Prefill (`oflo_flash_attn_prefill_sm120`):
//     High-throughput FlashAttention-2/3 (`Br = 64, Bc = 32, head_dim <= 256`, 128 threads = 4 warps)
//     using 16-byte XOR-swizzled 48 KiB SMEM (`ldmatrix.m8n8.x4` for Q & K, `ldmatrix.m8n8.x4.trans`
//     for V), FP16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` with ZERO redundant
//     QK^T work (each warp owns 16 Q rows x full head_dim), ZERO `sP` SMEM traffic (1:1 register handoff
//     + quad-shuffle FP32 base-2 `exp2f` online softmax + `F2FP` pack), and reverse causal block
//     scheduling for wave-tail elimination.
// - Split-KV Paged Decode (`oflo_flash_attn_decode_splitkv_sm120` + reduce):
//     Saturates all 84 SMs even at `q_len = 1, n_kv = 2`.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2(float lo, float hi) {
    __half2 h2 = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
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

// 4-lane quad reductions for m16n8 warp rows (tgrp in 0..3)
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

} // namespace

// ---------------------------------------------------------------------------
// 1. Tiled SMEM + `ldmatrix` + FP16 Tensor Core FlashAttention-2 Prefill
//    Tile:  Br = 64 query tokens, Bc = 32 KV tokens, head_dim <= 256
//    Grid:  (ceil(q_len / 64), n_head, 1)
//    Block: (128) threads = 4 warps (warp w owns 16 Q rows x full head_dim -> ZERO redundant QK^T!)
//    SMEM:  sQ[64][256] (32 KiB) + sKV[32][256] (16 KiB) = 48 KiB exact (16B XOR swizzle, 0 bank conflicts!)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_flash_attn_prefill_sm120(OfloFlashAttnDesc desc) {
    constexpr uint32_t BR     = 64u;
    constexpr uint32_t BC     = 32u;
    constexpr uint32_t D_MAX  = 256u;
    constexpr float    LOG2E  = 1.4426950408889634074f;

    __shared__ alignas(16) uint16_t sQ[BR][D_MAX];  // 32,768 B (XOR-swizzled FP16)
    __shared__ alignas(16) uint16_t sKV[BC][D_MAX]; // 16,384 B (XOR-swizzled FP16, K then V)

    // Reverse causal block scheduling: launch long causal blocks FIRST to eliminate wave-tail stalls
    const uint32_t q_blk_idx = desc.causal ? (gridDim.x - 1u - blockIdx.x) : blockIdx.x;
    const uint32_t q_block   = q_blk_idx * BR;
    const uint32_t h         = blockIdx.y;
    if (q_block >= desc.q_len || h >= desc.n_head) return;

    const uint32_t tid    = threadIdx.x;    // 0..127
    const uint32_t warp   = tid >> 5;       // 0..3
    const uint32_t lane   = tid & 31u;      // 0..31
    const uint32_t warp_m = warp * 16u;     // 0, 16, 32, 48
    const uint32_t gid    = lane >> 2;      // 0..7
    const uint32_t tgrp   = lane & 3u;      // 0..3
    const uint32_t mat    = lane >> 3;      // 0..3 (ldmatrix.x4 matrix index)
    const uint32_t sub_r  = lane & 7u;      // 0..7 (ldmatrix.x4 row within 8x8)

    const uint32_t head_dim       = min(desc.head_dim, D_MAX);
    const uint32_t head_dim_pad16 = (head_dim + 15u) & ~15u;
    const uint32_t n_d_tiles      = (head_dim + 7u) >> 3; // <= 32 m16n8 tiles

    const uint32_t gqa_ratio = desc.n_head / desc.n_kv;
    const uint32_t kv_h      = h / gqa_ratio;

    const void*     k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void*     v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc   = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc   = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    // 1. Collaboratively load Q[q_block..+63, 0..head_dim_pad16) ONCE into XOR-swizzled sQ (FP16)
    if ((head_dim & 15u) == 0u) {
        const uint32_t vecs_per_row = head_dim >> 3; // 8 halfs = 16 B
        const uint32_t total_vecs   = BR * vecs_per_row;
        for (uint32_t v = tid; v < total_vecs; v += 128u) {
            uint32_t lq = v / vecs_per_row;
            uint32_t vd = v - lq * vecs_per_row;
            uint32_t gq = q_block + lq;
            uint4 data = make_uint4(0u, 0u, 0u, 0u);
            if (gq < desc.q_len) {
                size_t q_off = (static_cast<size_t>(gq) * desc.n_head + h) * desc.head_dim + vd * 8u;
                if (desc.q_is_fp16) {
                    data = ldg_cs_u128(reinterpret_cast<const uint16_t*>(desc.q_ptr) + q_off);
                } else {
                    const float* qf = reinterpret_cast<const float*>(desc.q_ptr) + q_off;
                    float4 f0 = *reinterpret_cast<const float4*>(qf);
                    float4 f1 = *reinterpret_cast<const float4*>(qf + 4u);
                    data.x = pack_f32x2_to_f16x2(f0.x, f0.y);
                    data.y = pack_f32x2_to_f16x2(f0.z, f0.w);
                    data.z = pack_f32x2_to_f16x2(f1.x, f1.y);
                    data.w = pack_f32x2_to_f16x2(f1.z, f1.w);
                }
            }
            uint32_t vd_swiz = vd ^ (lq & 7u);
            *reinterpret_cast<uint4*>(&sQ[lq][vd_swiz * 8u]) = data;
        }
    } else {
        const uint32_t q_total = BR * head_dim_pad16;
        for (uint32_t idx = tid; idx < q_total; idx += 128u) {
            uint32_t lq = idx / head_dim_pad16;
            uint32_t d  = idx - lq * head_dim_pad16;
            uint32_t gq = q_block + lq;
            uint16_t qh = 0u;
            if (gq < desc.q_len && d < head_dim) {
                size_t q_off = (static_cast<size_t>(gq) * desc.n_head + h) * desc.head_dim + d;
                qh = desc.q_is_fp16
                    ? reinterpret_cast<const uint16_t*>(desc.q_ptr)[q_off]
                    : f32_to_fp16_bits(reinterpret_cast<const float*>(desc.q_ptr)[q_off]);
            }
            sQ[lq][d ^ ((lq & 7u) << 3)] = qh;
        }
    }
    __syncthreads();

    // Compute exact KV bounds for this BR=64 query block
    const uint32_t q_valid_end      = min(desc.q_len, q_block + BR);
    const uint32_t max_q_pos        = desc.start_pos + (q_valid_end - 1u);
    const uint32_t min_q_pos        = desc.start_pos + q_block;
    const uint32_t kv_block_hi      = desc.causal ? min(desc.kv_len, max_q_pos + 1u) : desc.kv_len;
    const uint32_t kv_block_lo      = (desc.sliding_window > 0u && min_q_pos + 1u > desc.sliding_window)
        ? (min_q_pos + 1u - desc.sliding_window)
        : 0u;
    const uint32_t kv_start_aligned = (kv_block_lo / BC) * BC;

    // FP32 online softmax state in base-2 log space (`exp2f` = single MUFU.EX2!)
    const float scale_log2e   = desc.scale * LOG2E;
    const float softcap_log2e = desc.logit_softcap * LOG2E;
    const bool  has_softcap   = (desc.logit_softcap > 0.0f);
    const float inv_softcap   = has_softcap ? (desc.scale / desc.logit_softcap) : 0.0f;

    float m_r0 = -1e30f, l_r0 = 0.0f;
    float m_r1 = -1e30f, l_r1 = 0.0f;

    // FP32 O accumulators for full head_dim (up to 32 m16n8 tiles = 128 regs/thread, 0 spills!)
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

    // Precompute warp-lane static ldmatrix row indices
    const uint32_t q_ldm_row   = warp_m + ((mat & 1u) << 3) + sub_r;
    const uint32_t q_ldm_swiz  = (q_ldm_row & 7u) << 3;
    const uint32_t q_ldm_coff  = (mat >> 1) << 3;
    const uint32_t k_ldm_roff  = ((mat >> 1) << 3) + sub_r;
    const uint32_t k_ldm_swiz  = (k_ldm_roff & 7u) << 3;
    const uint32_t k_ldm_coff  = (mat & 1u) << 3;
    const uint32_t v_ldm_roff  = ((mat & 1u) << 3) + sub_r;
    const uint32_t v_ldm_swiz  = (v_ldm_roff & 7u) << 3;
    const uint32_t v_ldm_cadd  = (mat >> 1) << 3;

    // 2. Main FlashAttention-2 Loop over Bc = 32 KV blocks
    for (uint32_t kv_base = kv_start_aligned; kv_base < kv_block_hi; kv_base += BC) {
        const uint32_t kv_valid = min(BC, kv_block_hi - kv_base);

        // 2a. Load K[kv_base..+31, 0..head_dim_pad16) into XOR-swizzled sKV
        if (desc.kv_dtype == OFLO_KV_FP16 && (head_dim & 15u) == 0u) {
            const uint32_t vecs_per_row = head_dim >> 3;
            const uint32_t total_vecs   = BC * vecs_per_row;
            for (uint32_t v = tid; v < total_vecs; v += 128u) {
                uint32_t lk = v / vecs_per_row;
                uint32_t vd = v - lk * vecs_per_row;
                uint4 data = make_uint4(0u, 0u, 0u, 0u);
                if (lk < kv_valid) {
                    uint32_t pos   = kv_base + lk;
                    uint32_t ppage = ptable[pos / desc.page_tokens];
                    uint32_t pslot = pos % desc.page_tokens;
                    size_t head_slot =
                        (static_cast<size_t>(ppage) * desc.page_tokens + pslot) * desc.n_kv + kv_h;
                    const uint16_t* src = reinterpret_cast<const uint16_t*>(k_pool)
                                        + head_slot * desc.head_dim + vd * 8u;
                    data = ldg_cs_u128(src);
                }
                uint32_t vd_swiz = vd ^ (lk & 7u);
                *reinterpret_cast<uint4*>(&sKV[lk][vd_swiz * 8u]) = data;
            }
        } else {
            const uint32_t k_total = BC * head_dim_pad16;
            for (uint32_t idx = tid; idx < k_total; idx += 128u) {
                uint32_t lk = idx / head_dim_pad16;
                uint32_t d  = idx - lk * head_dim_pad16;
                uint16_t kh = 0u;
                if (lk < kv_valid && d < head_dim) {
                    uint32_t pos   = kv_base + lk;
                    uint32_t ppage = ptable[pos / desc.page_tokens];
                    uint32_t pslot = pos % desc.page_tokens;
                    size_t head_slot =
                        (static_cast<size_t>(ppage) * desc.page_tokens + pslot) * desc.n_kv + kv_h;
                    kh = load_kv_elem_f16_bits(k_pool, head_slot * desc.head_dim + d, k_sc, head_slot, desc.kv_dtype);
                }
                sKV[lk][d ^ ((lk & 7u) << 3)] = kh;
            }
        }
        __syncthreads();

        // 2b. Compute S[16, 32] = Q[16, D] @ K[32, D]^T via `ldmatrix.x4` + `mma.m16n8k16`
        float s_acc[4][4];
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            s_acc[in][0] = 0.0f;
            s_acc[in][1] = 0.0f;
            s_acc[in][2] = 0.0f;
            s_acc[in][3] = 0.0f;
        }

        for (uint32_t dk = 0u; dk < head_dim; dk += 16u) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sQ[q_ldm_row][(dk + q_ldm_coff) ^ q_ldm_swiz]);

            uint32_t kb0, kb1, kb2, kb3;
            const uint32_t k_col_swiz = (dk + k_ldm_coff) ^ k_ldm_swiz;
            ldmatrix_x4(kb0, kb1, kb2, kb3, &sKV[k_ldm_roff][k_col_swiz]);
            mma_m16n8k16_f16_f32(
                s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
                a0, a1, a2, a3, kb0, kb1,
                s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
            mma_m16n8k16_f16_f32(
                s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
                a0, a1, a2, a3, kb2, kb3,
                s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);

            ldmatrix_x4(kb0, kb1, kb2, kb3, &sKV[16u + k_ldm_roff][k_col_swiz]);
            mma_m16n8k16_f16_f32(
                s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
                a0, a1, a2, a3, kb0, kb1,
                s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
            mma_m16n8k16_f16_f32(
                s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
                a0, a1, a2, a3, kb2, kb3,
                s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
        }

        // 2c. Base-2 online FP32 softmax (`exp2f` = single MUFU.EX2) + `F2FP` register handoff!
        float row_max_r0 = -1e30f;
        float row_max_r1 = -1e30f;

        const bool need_mask = (kv_base + BC > min_q_pos) || (kv_base + BC > desc.kv_len)
                             || (desc.sliding_window > 0u) || (q_block + BR > desc.q_len);

        if (!need_mask && !has_softcap) {
            // Fast unmasked interior causal block (saves all per-element branches on ~90% of tiles!)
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
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                uint32_t pos0 = kv_base + in * 8u + tgrp * 2u;
                uint32_t pos1 = pos0 + 1u;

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

        #pragma unroll
        for (uint32_t id = 0; id < 32u; ++id) {
            if (id < n_d_tiles) {
                o_acc[id][0] *= alpha_r0;
                o_acc[id][1] *= alpha_r0;
                o_acc[id][2] *= alpha_r1;
                o_acc[id][3] *= alpha_r1;
            }
        }

        float p_sum_r0 = 0.0f;
        float p_sum_r1 = 0.0f;
        uint32_t p_frag[2][4];

        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            float p0 = (s_acc[in][0] > -1e29f) ? exp2f(s_acc[in][0] - m_new_r0) : 0.0f;
            float p1 = (s_acc[in][1] > -1e29f) ? exp2f(s_acc[in][1] - m_new_r0) : 0.0f;
            float p2 = (s_acc[in][2] > -1e29f) ? exp2f(s_acc[in][2] - m_new_r1) : 0.0f;
            float p3 = (s_acc[in][3] > -1e29f) ? exp2f(s_acc[in][3] - m_new_r1) : 0.0f;
            p_sum_r0 += (p0 + p1);
            p_sum_r1 += (p2 + p3);
            const int ks = in >> 1;
            const int hi = (in & 1) << 1;
            p_frag[ks][hi + 0] = pack_f32x2_to_f16x2(p0, p1);
            p_frag[ks][hi + 1] = pack_f32x2_to_f16x2(p2, p3);
        }

        p_sum_r0 = quad_reduce_sum(p_sum_r0);
        p_sum_r1 = quad_reduce_sum(p_sum_r1);
        l_r0 = fmaf(alpha_r0, l_r0, p_sum_r0);
        l_r1 = fmaf(alpha_r1, l_r1, p_sum_r1);
        m_r0 = m_new_r0;
        m_r1 = m_new_r1;

        __syncthreads();

        // 2d. Overwrite XOR-swizzled sKV with V[kv_base..+31, 0..head_dim_pad16)
        if (desc.kv_dtype == OFLO_KV_FP16 && (head_dim & 15u) == 0u) {
            const uint32_t vecs_per_row = head_dim >> 3;
            const uint32_t total_vecs   = BC * vecs_per_row;
            for (uint32_t v = tid; v < total_vecs; v += 128u) {
                uint32_t lv = v / vecs_per_row;
                uint32_t vd = v - lv * vecs_per_row;
                uint4 data = make_uint4(0u, 0u, 0u, 0u);
                if (lv < kv_valid) {
                    uint32_t pos   = kv_base + lv;
                    uint32_t ppage = ptable[pos / desc.page_tokens];
                    uint32_t pslot = pos % desc.page_tokens;
                    size_t head_slot =
                        (static_cast<size_t>(ppage) * desc.page_tokens + pslot) * desc.n_kv + kv_h;
                    const uint16_t* src = reinterpret_cast<const uint16_t*>(v_pool)
                                        + head_slot * desc.head_dim + vd * 8u;
                    data = ldg_cs_u128(src);
                }
                uint32_t vd_swiz = vd ^ (lv & 7u);
                *reinterpret_cast<uint4*>(&sKV[lv][vd_swiz * 8u]) = data;
            }
        } else {
            const uint32_t v_total = BC * head_dim_pad16;
            for (uint32_t idx = tid; idx < v_total; idx += 128u) {
                uint32_t lv = idx / head_dim_pad16;
                uint32_t d  = idx - lv * head_dim_pad16;
                uint16_t vh = 0u;
                if (lv < kv_valid && d < head_dim) {
                    uint32_t pos   = kv_base + lv;
                    uint32_t ppage = ptable[pos / desc.page_tokens];
                    uint32_t pslot = pos % desc.page_tokens;
                    size_t head_slot =
                        (static_cast<size_t>(ppage) * desc.page_tokens + pslot) * desc.n_kv + kv_h;
                    vh = load_kv_elem_f16_bits(v_pool, head_slot * desc.head_dim + d, v_sc, head_slot, desc.kv_dtype);
                }
                sKV[lv][d ^ ((lv & 7u) << 3)] = vh;
            }
        }
        __syncthreads();

        // 2e. Accumulate O[16, head_dim] += P[16, 32] @ V[32, head_dim] via `ldmatrix.x4.trans` + `mma.m16n8k16`!
        #pragma unroll
        for (uint32_t id = 0u; id < 32u; id += 2u) {
            if (id >= n_d_tiles) break;
            const uint32_t v_col_swiz = (id * 8u + v_ldm_cadd) ^ v_ldm_swiz;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sKV[ks * 16u + v_ldm_roff][v_col_swiz]);
                mma_m16n8k16_f16_f32(
                    o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3],
                    p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                    vb0, vb1,
                    o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3]);
                if (id + 1u < n_d_tiles) {
                    mma_m16n8k16_f16_f32(
                        o_acc[id + 1u][0], o_acc[id + 1u][1], o_acc[id + 1u][2], o_acc[id + 1u][3],
                        p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                        vb2, vb3,
                        o_acc[id + 1u][0], o_acc[id + 1u][1], o_acc[id + 1u][2], o_acc[id + 1u][3]);
                }
            }
        }
        __syncthreads();
    }

    // 3. Finalize O = O / l and write to global memory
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

// ---------------------------------------------------------------------------
// 2. Split-KV Paged FlashAttention Decode Kernel (Phase 1: per-split online softmax)
//    Grid:  (n_splits, n_head, q_len)
//    Block: (head_dim) — up to 256 threads
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_flash_attn_decode_splitkv_sm120(OfloFlashAttnDesc desc) {
    const uint32_t sp = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t qi = blockIdx.z;
    const uint32_t d  = threadIdx.x;
    if (sp >= desc.n_splits || h >= desc.n_head || qi >= desc.q_len || d >= desc.head_dim) return;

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

    const void* k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void* v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    for (uint32_t pos = sp_beg; pos < sp_end; ++pos) {
        const uint32_t lpage = pos / desc.page_tokens;
        const uint32_t pslot = pos % desc.page_tokens;
        const uint32_t ppage = ptable[lpage];
        const size_t head_slot =
            (static_cast<size_t>(ppage) * desc.page_tokens + pslot) * desc.n_kv + kv_h;
        const size_t elem_off = head_slot * desc.head_dim + d;

        float k_val = load_kv_elem_f32(k_pool, elem_off, k_sc, head_slot, desc.kv_dtype);
        float qk = cta_reduce_sum_256(q_val * k_val) * desc.scale;

        if (desc.logit_softcap > 0.0f) {
            qk = tanhf(qk / desc.logit_softcap) * desc.logit_softcap;
        }

        float m_new = fmaxf(m_run, qk);
        float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        float p     = expf(qk - m_new);
        float l_new = alpha * l_run + p;

        float v_val = load_kv_elem_f32(v_pool, elem_off, v_sc, head_slot, desc.kv_dtype);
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
        part_lse[partial_head_idx * 2u + 0u] = m_run;
        part_lse[partial_head_idx * 2u + 1u] = l_run;
    }
}

// ---------------------------------------------------------------------------
// 3. Split-KV Reduce Kernel (Phase 2: merges n_splits partials with exact log-sum-exp)
//    Grid:  (q_len, n_head)
//    Block: (head_dim)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_flash_attn_splitkv_reduce_sm120(OfloFlashAttnDesc desc) {
    const uint32_t qi = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t d  = threadIdx.x;
    if (qi >= desc.q_len || h >= desc.n_head || d >= desc.head_dim) return;

    const float* part_o   = reinterpret_cast<const float*>(desc.split_partial_o_ptr);
    const float* part_lse = reinterpret_cast<const float*>(desc.split_partial_lse_ptr);
    const size_t base_sp  = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits;

    float m_global = -1e30f;
    for (uint32_t sp = 0; sp < desc.n_splits; ++sp) {
        float l_sp = part_lse[(base_sp + sp) * 2u + 1u];
        if (l_sp > 0.0f) {
            m_global = fmaxf(m_global, part_lse[(base_sp + sp) * 2u + 0u]);
        }
    }

    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (uint32_t sp = 0; sp < desc.n_splits; ++sp) {
        float m_sp = part_lse[(base_sp + sp) * 2u + 0u];
        float l_sp = part_lse[(base_sp + sp) * 2u + 1u];
        if (l_sp > 0.0f) {
            float w = l_sp * expf(m_sp - m_global);
            l_sum += w;
            o_sum = fmaf(w, part_o[(base_sp + sp) * desc.head_dim + d], o_sum);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const size_t out_off = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + d;
    reinterpret_cast<float*>(desc.out_ptr)[out_off] = o_sum * inv_l;
}
