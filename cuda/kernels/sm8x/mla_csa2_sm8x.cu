// Oflo v8.1 Ampere / Ada (sm_86 / sm_89) Absorbed MLA Decode & CSA2 Sparse Indexer Kernels
//
// Invariants:
// - Strict sm_86 / sm_89 purity: ZERO tcgen05, ZERO TMEM, ZERO sm_120a PTX.
// - Operates directly in compressed latent space (c_KV rank 512 + k_pe dim 64) with canonical FP32
//   online softmax accumulation (0-divergence parity with sm_120 and CPU reference).
// - Exports:
//     1. oflo_mla_decode_sm8x
//     2. oflo_csa2_indexer_score_sm8x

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

constexpr float    kLog2E   = 1.4426950408889634074f;
constexpr uint32_t kMlaRank = 512u;
constexpr uint32_t kMlaRope = 64u;

__device__ __forceinline__ float load_mla_elem_sm8x(
    const void* base, size_t idx, uint32_t cache_is_f32) {
    if (cache_is_f32 == 1u) {
        return __ldg(reinterpret_cast<const float*>(base) + idx);
    } else if (cache_is_f32 == 2u) {
        const uint16_t b = __ldg(reinterpret_cast<const uint16_t*>(base) + idx);
        return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
    } else {
        return fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(base) + idx));
    }
}

__device__ __forceinline__ float mla_block_sum_f32(float val, float* smem_warps) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t wid    = threadIdx.x >> 5;
    const uint32_t nwarps = (blockDim.x + 31u) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0u) smem_warps[wid] = val;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0u) {
        total = (lane < nwarps) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0u) smem_warps[0] = total;
    }
    __syncthreads();
    return smem_warps[0];
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Absorbed MLA Decode (sm_86 / sm_89)
//    Grid: (q_len, n_head, 1), Block: (kv_lora_rank.clamp(32, 512), 1, 1)
//    4-token tiled online FP32 softmax for rank=512, rope_dim=64 + generic fallback.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512, 2) void oflo_mla_decode_sm8x(
    const float*    __restrict__ q_nope_absorbed,
    const float*    __restrict__ q_pe,
    const void*     __restrict__ ckv_cache,
    const void*     __restrict__ kpe_cache,
    const uint32_t* __restrict__ sparse_indices,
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
    const uint32_t  eff_kv_len = (q_len > 1u && kv_len >= q_len) ? (kv_len - q_len + qi + 1u) : kv_len;
    const uint32_t  steps      = (sparse_indices != nullptr) ? active_kv_len : eff_kv_len;

    __shared__ float s_part[4][16]; // 256 B: 4 tokens x 16 warps partial dots

    if (blockDim.x == 512u && kv_lora_rank == kMlaRank && rope_dim == kMlaRope) {
        const uint32_t wid  = tid >> 5;  // 0..15
        const uint32_t lane = tid & 31u; // 0..31
        const float    q_r  = __ldg(q_n + tid);
        const float    qp_r = (tid < kMlaRope) ? __ldg(q_p + tid) : 0.0f;

        float m_run = -1e30f;
        float l_run = 0.0f;
        float o_acc = 0.0f;

        for (uint32_t base = 0u; base < steps; base += 4u) {
            float    c_v[4];
            float    kp_v[4];
            uint32_t valid_mask = 0u;

            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t st = base + t;
                uint32_t pos = 0xFFFFFFFFu;
                if (st < steps) {
                    pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
                    if (pos >= eff_kv_len) pos = 0xFFFFFFFFu;
                }
                c_v[t]  = 0.0f;
                kp_v[t] = 0.0f;
                if (pos != 0xFFFFFFFFu) {
                    valid_mask |= (1u << t);
                    c_v[t] = load_mla_elem_sm8x(ckv_cache, static_cast<size_t>(pos) * kMlaRank + tid, cache_is_f32);
                    if (tid < kMlaRope) {
                        kp_v[t] = load_mla_elem_sm8x(kpe_cache, static_cast<size_t>(pos) * kMlaRope + tid, cache_is_f32);
                    }
                }
            }

            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                float dot = fmaf(q_r, c_v[t], 0.0f);
                if (tid < kMlaRope) dot = fmaf(qp_r, kp_v[t], dot);
                dot = warp_reduce_sum(dot);
                if (lane == 0u) s_part[t][wid] = dot;
            }
            __syncthreads();

            // Warp 0 reduces all 4 token dot products across the 16 warps
            if (wid == 0u && lane < 16u) {
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    float wsum = s_part[t][lane];
                    wsum += __shfl_xor_sync(0xFFFFu, wsum, 8, 16);
                    wsum += __shfl_xor_sync(0xFFFFu, wsum, 4, 16);
                    wsum += __shfl_xor_sync(0xFFFFu, wsum, 2, 16);
                    wsum += __shfl_xor_sync(0xFFFFu, wsum, 1, 16);
                    if (lane == 0u) s_part[t][0] = wsum * scale;
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                if ((valid_mask & (1u << t)) == 0u) continue;
                const float score = s_part[t][0];
                const float m_new = fmaxf(m_run, score);
                const float alpha = (l_run > 0.0f) ? exp2f((m_run - m_new) * kLog2E) : 0.0f;
                const float p     = exp2f((score - m_new) * kLog2E);
                o_acc = fmaf(o_acc, alpha, p * c_v[t]);
                l_run = fmaf(l_run, alpha, p);
                m_run = m_new;
            }
            __syncthreads();
        }

        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        out_latent[(static_cast<size_t>(qi) * n_head + h) * kMlaRank + tid] = o_acc * inv_l;
        return;
    }

    // Generic fallback for arbitrary rank <= 512 / rope_dim
    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_acc = 0.0f;
    const float q_r  = (tid < kv_lora_rank) ? __ldg(q_n + tid) : 0.0f;
    const float qp_r = (tid < rope_dim) ? __ldg(q_p + tid) : 0.0f;

    for (uint32_t st = 0u; st < steps; ++st) {
        const uint32_t pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
        if (pos >= eff_kv_len) continue;

        float c_val = 0.0f;
        float dot   = 0.0f;
        if (tid < kv_lora_rank) {
            c_val = load_mla_elem_sm8x(ckv_cache, static_cast<size_t>(pos) * kv_lora_rank + tid, cache_is_f32);
            dot   = fmaf(q_r, c_val, dot);
        }
        if (tid < rope_dim) {
            const float kp_val = load_mla_elem_sm8x(kpe_cache, static_cast<size_t>(pos) * rope_dim + tid, cache_is_f32);
            dot = fmaf(qp_r, kp_val, dot);
        }
        const float score = mla_block_sum_f32(dot, s_part[0]) * scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (l_run > 0.0f) ? exp2f((m_run - m_new) * kLog2E) : 0.0f;
        const float p     = exp2f((score - m_new) * kLog2E);
        if (tid < kv_lora_rank) {
            o_acc = fmaf(o_acc, alpha, p * c_val);
        }
        l_run = fmaf(l_run, alpha, p);
        m_run = m_new;
    }

    if (tid < kv_lora_rank) {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        out_latent[(static_cast<size_t>(qi) * n_head + h) * kv_lora_rank + tid] = o_acc * inv_l;
    }
}

// ---------------------------------------------------------------------------
// 2. CSA2 Top-2048 Sparse Indexer Scorer (sm_86 / sm_89)
//    score[pos] = sum_{ih=0..n_idx_heads-1} w[ih] * ReLU(dot(q_idx[ih], k_idx[pos]))
//    Grid: (ceil(kv_len / 256), q_len, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void oflo_csa2_indexer_score_sm8x(
    const float* __restrict__ q_idx,
    const float* __restrict__ q_weights,
    const float* __restrict__ k_idx_cache,
    float*       __restrict__ scores_out,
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

        const uint32_t w_pos0   = pos_base + wid * 32u;
        const uint32_t dim_vec4 = idx_dim >> 2;
        float my_score = 0.0f;

        if (dim_vec4 == 32u) {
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

    // Generic fallback
    const uint32_t pos = pos_base + tid;
    if (pos >= kv_len) return;
    const float* q_base = q_idx + static_cast<size_t>(qi) * q_elems;
    const float* w_base = q_weights + static_cast<size_t>(qi) * n_idx_heads;
    const float* k_row  = k_idx_cache + static_cast<size_t>(pos) * idx_dim;

    float total = 0.0f;
    for (uint32_t ih = 0u; ih < n_idx_heads; ++ih) {
        const float* q_row = q_base + static_cast<size_t>(ih) * idx_dim;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < idx_dim; ++d) {
            dot = fmaf(__ldg(q_row + d), __ldg(k_row + d), dot);
        }
        total = fmaf(__ldg(w_base + ih), fmaxf(dot, 0.0f), total);
    }
    scores_out[static_cast<size_t>(qi) * kv_len + pos] = total;
}
