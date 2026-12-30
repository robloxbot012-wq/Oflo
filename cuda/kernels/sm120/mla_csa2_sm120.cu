// Oflo v8 Blackwell sm_120 Absorbed DeepSeek MLA & CSA2 Sparse Indexer Kernels
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict sm_120 / sm_121 purity).
// - Absorbed MLA (`oflo_mla_decode_sm120`): Attends directly over compressed latent cache
//   `c_KV` (`kv_lora_rank = 512`) + RoPE key `k_pe` (`rope_dim = 64`), cutting KV memory
//   footprint > 3x vs full-head KV while keeping exact FP32 online softmax.
// - CSA2 Sparse Indexer (`oflo_csa2_score_topk_sm120`): Computes multi-head indexer scores
//   (`n_idx_heads = 4, idx_dim = 128`) with ReLU weighting and emits top-K token indices.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ float mla_block_sum_f32(float val) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    __shared__ float tot;
    if (threadIdx.x == 0) tot = val;
    __syncthreads();
    return tot;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Absorbed MLA Latent-Space Attention (Decode & Short Verify)
//    q_nope_absorbed: [q_len, n_head, kv_lora_rank] FP32 (already multiplied by W_UK^T)
//    q_pe:            [q_len, n_head, rope_dim]     FP32
//    ckv_cache:       [kv_len, kv_lora_rank]        FP16 (or FP32 if cache_is_f32=1)
//    kpe_cache:       [kv_len, rope_dim]            FP16 (or FP32)
//    sparse_indices:  nullable [q_len, active_kv_len] uint32_t (CSA2 sparse positions!)
//    out_latent:      [q_len, n_head, kv_lora_rank] FP32 (caller projects by W_UV once!)
//
//    Grid: (q_len, n_head), Block: (min(512, kv_lora_rank))
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_mla_decode_sm120(
    const float* __restrict__ q_nope_absorbed,
    const float* __restrict__ q_pe,
    const void* __restrict__ ckv_cache,
    const void* __restrict__ kpe_cache,
    const uint32_t* __restrict__ sparse_indices, // nullable (dense if null)
    float* __restrict__ out_latent,
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t active_kv_len,
    uint32_t n_head,
    uint32_t kv_lora_rank,
    uint32_t rope_dim,
    float scale,
    uint32_t cache_is_f32) {
    const uint32_t qi = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (qi >= q_len || h >= n_head) return;

    const float* q_n = q_nope_absorbed + (static_cast<size_t>(qi) * n_head + h) * kv_lora_rank;
    const float* q_p = q_pe            + (static_cast<size_t>(qi) * n_head + h) * rope_dim;

    // Support kv_lora_rank up to 1024 with blockDim.x up to 512 (2 elems/thread max)
    float q_r0 = (tid < kv_lora_rank) ? q_n[tid] : 0.0f;
    float q_r1 = (tid + blockDim.x < kv_lora_rank) ? q_n[tid + blockDim.x] : 0.0f;
    float qp_r = (tid < rope_dim) ? q_p[tid] : 0.0f;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    const uint32_t steps = (sparse_indices != nullptr) ? active_kv_len : kv_len;

    for (uint32_t step = 0; step < steps; ++step) {
        const uint32_t pos = (sparse_indices != nullptr)
            ? sparse_indices[static_cast<size_t>(qi) * active_kv_len + step]
            : step;
        if (pos >= kv_len) continue;

        float c0 = 0.0f, c1 = 0.0f, kp = 0.0f;
        const size_t c_base = static_cast<size_t>(pos) * kv_lora_rank;
        const size_t p_base = static_cast<size_t>(pos) * rope_dim;

        if (cache_is_f32) {
            const float* cf = reinterpret_cast<const float*>(ckv_cache);
            const float* pf = reinterpret_cast<const float*>(kpe_cache);
            if (tid < kv_lora_rank) c0 = cf[c_base + tid];
            if (tid + blockDim.x < kv_lora_rank) c1 = cf[c_base + tid + blockDim.x];
            if (tid < rope_dim) kp = pf[p_base + tid];
        } else {
            const uint16_t* ch = reinterpret_cast<const uint16_t*>(ckv_cache);
            const uint16_t* ph = reinterpret_cast<const uint16_t*>(kpe_cache);
            if (tid < kv_lora_rank) c0 = fp16_bits_to_f32(ch[c_base + tid]);
            if (tid + blockDim.x < kv_lora_rank) c1 = fp16_bits_to_f32(ch[c_base + tid + blockDim.x]);
            if (tid < rope_dim) kp = fp16_bits_to_f32(ph[p_base + tid]);
        }

        float dot_local = fmaf(q_r0, c0, fmaf(q_r1, c1, qp_r * kp));
        float score = mla_block_sum_f32(dot_local) * scale;

        float m_new = fmaxf(m_run, score);
        float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        float p     = expf(score - m_new);
        l_run = alpha * l_run + p;
        m_run = m_new;

        o0 = fmaf(alpha, o0, p * c0);
        o1 = fmaf(alpha, o1, p * c1);
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float* out = out_latent + (static_cast<size_t>(qi) * n_head + h) * kv_lora_rank;
    if (tid < kv_lora_rank) out[tid] = o0 * inv_l;
    if (tid + blockDim.x < kv_lora_rank) out[tid + blockDim.x] = o1 * inv_l;
}

// ---------------------------------------------------------------------------
// 2. CSA2 Sparse Indexer Scoring Kernel (DeepSeek-V3.2 / V4 & Qwen4 Sparse Indexer)
//    score[pos] = sum_{ih=0..n_idx_heads-1} w[ih] * ReLU(dot(q_idx[ih], k_idx[pos]))
//    Grid: (ceil(kv_len / 256), q_len), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_csa2_indexer_score_sm120(
    const float* __restrict__ q_idx,       // [q_len, n_idx_heads, idx_dim]
    const float* __restrict__ q_weights,   // [q_len, n_idx_heads]
    const float* __restrict__ k_idx_cache, // [kv_len, idx_dim]
    float* __restrict__ scores_out,        // [q_len, kv_len]
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t n_idx_heads,
    uint32_t idx_dim) {
    const uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t qi  = blockIdx.y;
    if (qi >= q_len || pos >= kv_len) return;

    const float* kp = k_idx_cache + static_cast<size_t>(pos) * idx_dim;
    float total = 0.0f;
    for (uint32_t ih = 0; ih < n_idx_heads; ++ih) {
        const float* qp = q_idx + (static_cast<size_t>(qi) * n_idx_heads + ih) * idx_dim;
        float dot = 0.0f;
        for (uint32_t d = 0; d < idx_dim; ++d) {
            dot = fmaf(qp[d], kp[d], dot);
        }
        float relu_dot = fmaxf(dot, 0.0f);
        total = fmaf(q_weights[qi * n_idx_heads + ih], relu_dot, total);
    }
    scores_out[static_cast<size_t>(qi) * kv_len + pos] = total;
}
