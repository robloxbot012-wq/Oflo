// Oflo v8 Common Kernel: Fused MoE Top-K Router + Cache Probe + Cached Mailbox Writer
//
// Invariants:
// - Supports up to 512 experts (e.g. Qwen4 256E top-8, DeepSeek 384E top-6/8) & batch m <= 8.
// - Deduplicates active experts across batch (U_eff(m) union coalescing) and emits BOTH
//   VRAM hits and cold misses in STRICTLY ASCENDING expert_id order for canonical determinism.
// - Signals CudaMailboxControlBlock (cached CU_MEMHOSTALLOC_DEVICEMAP) via
//   __threadfence_system() + st.release.sys.global.u64 ONLY when miss_count > 0.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"

#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;

// Grid: (1), Block: (256)
// Runs in < 8 us per MoE layer inside a captured CUDA Graph.
extern "C" __global__ void oflo_moe_router_mailbox_f32(
    const float* __restrict__ router_logits,     // [batch_tokens, n_experts]
    const float* __restrict__ router_bias,       // [n_experts] nullable (DeepSeek e_score_correction_bias)
    const uint32_t* __restrict__ cache_dir,      // [n_experts] VRAM slot idx or OFLO_CACHE_MISS_SENTINEL
    const float* __restrict__ act_in_gpu,        // [batch_tokens, hidden_dim] FP32
    float* __restrict__ act_in_pinned,           // [batch_tokens, hidden_dim] mapped cached host FP32 (nullable if no misses)
    uint32_t* __restrict__ hit_expert_ids,       // [OFLO_MAILBOX_MAX_MISSES]
    uint32_t* __restrict__ hit_slot_ids,         // [OFLO_MAILBOX_MAX_MISSES]
    uint32_t* __restrict__ hit_token_masks,      // [OFLO_MAILBOX_MAX_MISSES]
    float* __restrict__ hit_router_weights,      // [OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH]
    uint32_t* __restrict__ hit_count_out,        // [1]
    CudaMailboxControlBlock* __restrict__ mailbox, // nullable for VRAM-only models
    uint32_t layer_idx,
    uint32_t batch_tokens,
    uint32_t hidden_dim,
    uint32_t n_experts,
    uint32_t top_k,
    uint32_t use_sigmoid,
    uint32_t norm_topk_prob,
    float routed_scaling_factor,
    uint64_t next_req_seq) {
    constexpr uint32_t MAX_EXPERTS = 512u;
    constexpr uint32_t MAX_K = 16u;

    __shared__ float    s_scores[MAX_EXPERTS];
    __shared__ float    s_probs[MAX_EXPERTS];
    __shared__ uint32_t s_tok_experts[OFLO_MAILBOX_MAX_BATCH][MAX_K];
    __shared__ float    s_tok_weights[OFLO_MAILBOX_MAX_BATCH][MAX_K];
    __shared__ uint32_t s_union_mask[MAX_EXPERTS];
    __shared__ float    s_union_weights[MAX_EXPERTS][OFLO_MAILBOX_MAX_BATCH];
    __shared__ uint32_t s_miss_count;

    const uint32_t tid = threadIdx.x;
    const uint32_t M = min(batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t E = min(n_experts, MAX_EXPERTS);
    const uint32_t K = min(top_k, MAX_K);

    // Clear union table
    for (uint32_t e = tid; e < E; e += blockDim.x) {
        s_union_mask[e] = 0u;
        for (uint32_t t = 0; t < M; ++t) {
            s_union_weights[e][t] = 0.0f;
        }
    }
    __syncthreads();

    // Per-token softmax/sigmoid + Top-K selection
    for (uint32_t t = 0; t < M; ++t) {
        const float* row = router_logits + static_cast<size_t>(t) * n_experts;

        // Compute probabilities in FP32
        if (use_sigmoid) {
            for (uint32_t e = tid; e < E; e += blockDim.x) {
                float p = 1.0f / (1.0f + expf(-row[e]));
                s_probs[e]  = p;
                s_scores[e] = (router_bias != nullptr) ? (p + router_bias[e]) : p;
            }
            __syncthreads();
        } else {
            // Softmax over E experts
            float local_max = -1e30f;
            for (uint32_t e = tid; e < E; e += blockDim.x) {
                local_max = fmaxf(local_max, row[e]);
            }
            __shared__ float s_wmax[8];
            float wm = warp_reduce_max(local_max);
            if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wm;
            __syncthreads();
            if (tid < 32u) {
                float v = (tid < (blockDim.x >> 5)) ? s_wmax[tid] : -1e30f;
                v = warp_reduce_max(v);
                if (tid == 0u) s_wmax[0] = v;
            }
            __syncthreads();
            float row_max = s_wmax[0];

            float local_sum = 0.0f;
            for (uint32_t e = tid; e < E; e += blockDim.x) {
                float ex = expf(row[e] - row_max);
                s_probs[e] = ex;
                local_sum += ex;
            }
            float ws = warp_reduce_sum(local_sum);
            if ((tid & 31u) == 0u) s_wmax[tid >> 5] = ws;
            __syncthreads();
            if (tid < 32u) {
                float v = (tid < (blockDim.x >> 5)) ? s_wmax[tid] : 0.0f;
                v = warp_reduce_sum(v);
                if (tid == 0u) s_wmax[0] = v;
            }
            __syncthreads();
            float inv_sum = 1.0f / fmaxf(s_wmax[0], 1e-12f);

            for (uint32_t e = tid; e < E; e += blockDim.x) {
                float p = s_probs[e] * inv_sum;
                s_probs[e]  = p;
                s_scores[e] = (router_bias != nullptr) ? (p + router_bias[e]) : p;
            }
            __syncthreads();
        }

        // Exact deterministic Top-K (ties broken by lower expert_id)
        if (tid == 0u) {
            float weight_sum = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                float best_s = -1e30f;
                uint32_t best_e = 0u;
                for (uint32_t e = 0; e < E; ++e) {
                    float sc = s_scores[e];
                    if (sc > best_s) {
                        best_s = sc;
                        best_e = e;
                    }
                }
                s_scores[best_e] = -1e30f;
                float w = s_probs[best_e];
                s_tok_experts[t][k] = best_e;
                s_tok_weights[t][k] = w;
                weight_sum += w;
            }

            float norm_scale = (norm_topk_prob && weight_sum > 1e-12f)
                ? (routed_scaling_factor / weight_sum)
                : routed_scaling_factor;

            for (uint32_t k = 0; k < K; ++k) {
                uint32_t e = s_tok_experts[t][k];
                float w = s_tok_weights[t][k] * norm_scale;
                s_union_mask[e] |= (1u << t);
                s_union_weights[e][t] = w;
            }
        }
        __syncthreads();
    }

    // Partition active experts in STRICTLY ASCENDING expert_id order into VRAM hits vs Mailbox misses
    if (tid == 0u) {
        uint32_t h_cnt = 0u;
        uint32_t m_cnt = 0u;

        for (uint32_t e = 0; e < E; ++e) {
            uint32_t mask = s_union_mask[e];
            if (mask == 0u) continue;

            uint32_t slot = (cache_dir != nullptr) ? cache_dir[e] : OFLO_CACHE_MISS_SENTINEL;
            if (slot != OFLO_CACHE_MISS_SENTINEL) {
                if (h_cnt < OFLO_MAILBOX_MAX_MISSES) {
                    hit_expert_ids[h_cnt]  = e;
                    hit_slot_ids[h_cnt]    = slot;
                    hit_token_masks[h_cnt] = mask;
                    for (uint32_t t = 0; t < M; ++t) {
                        hit_router_weights[h_cnt * OFLO_MAILBOX_MAX_BATCH + t] = s_union_weights[e][t];
                    }
                    h_cnt++;
                }
            } else if (mailbox != nullptr && m_cnt < OFLO_MAILBOX_MAX_MISSES) {
                mailbox->miss_expert_ids[m_cnt]  = e;
                mailbox->miss_token_masks[m_cnt] = mask;
                for (uint32_t t = 0; t < M; ++t) {
                    mailbox->miss_router_weights[m_cnt * OFLO_MAILBOX_MAX_BATCH + t] = s_union_weights[e][t];
                }
                m_cnt++;
            }
        }

        if (hit_count_out != nullptr) *hit_count_out = h_cnt;
        s_miss_count = m_cnt;

        if (mailbox != nullptr) {
            mailbox->layer_idx    = layer_idx;
            mailbox->batch_tokens = M;
            mailbox->hidden_dim   = hidden_dim;
            mailbox->miss_count   = m_cnt;
        }
    }
    __syncthreads();

    // Copy input activations to cached mapped pinned memory ONLY when there is >= 1 cold miss
    if (s_miss_count > 0u && act_in_pinned != nullptr && act_in_gpu != nullptr) {
        const uint32_t total = M * hidden_dim;
        for (uint32_t i = tid; i < total; i += blockDim.x) {
            act_in_pinned[i] = act_in_gpu[i];
        }
        __syncthreads();
    }

    // Publish request to Ryzen 9800X3D host thread using system-scope release store
    if (tid == 0u && mailbox != nullptr && s_miss_count > 0u) {
        __threadfence_system();
        st_release_sys_u64(&mailbox->req_seq, next_req_seq);
    }
}
