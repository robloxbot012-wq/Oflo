// Oflo v8 Common Kernel: Fused Warp-Bitonic MoE Top-K Router + Cache Probe + Cached Mailbox Emitter
//
// Invariants:
// - Supports up to 512 experts (Qwen4 256E top-8, DeepSeek 384E top-6/8) & batch M <= 8.
// - Fuses softmax/sigmoid normalization + exact deterministic Warp-Bitonic Top-K (ties broken by
//   lower expert_id) + canonical ascending expert_id sort + parallel GPU cache directory probe
//   ([E] -> slot_idx | OFLO_CACHE_MISS_SENTINEL) + O(1)-depth 512-bit bitmap batch-union
//   deduplication (U_eff(m)) + cached CudaMailboxControlBlock st.release.sys.global.u64 signal
//   into a single low-latency launch (< 8 us/layer).
// - Zero-miss fast path (miss_count == 0): clears mailbox->miss_count = 0 without touching
//   req_seq, without copying act_in_pinned, and without a system-scope PCIe fence so GPU-only
//   layers NEVER wake the host CPU.
// - Strict C ABI preservation, STACK:0 LOCAL:0, 0 NVCC warnings, 0 tcgen05/TMEM in sm_120a/sm_121a.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"

#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;

namespace {

constexpr uint32_t MAX_EXPERTS = 512u;
constexpr uint32_t MAX_K       = 16u;
constexpr uint32_t MAX_UNIQUE  = OFLO_MAILBOX_MAX_BATCH * MAX_K; // 128
constexpr uint32_t CTA_THREADS = 256u;

__device__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

// IEEE-754 total-order key packed with inverted expert_id:
// - Higher FP32 score -> larger upper 32 bits (-0.0f normalized to +0.0f; NaN sorts below -inf).
// - Exact score ties -> lower expert_id has larger (~expert_id) in lower 32 bits -> wins deterministically.
// - Sentinel 0ULL is strictly smaller than every valid non-NaN expert key.
__device__ __forceinline__ uint64_t pack_score_id(float score, uint32_t expert_id) {
    uint32_t u = __float_as_uint(score);
    if (u == 0x80000000u) u = 0u;
    uint32_t ordered;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        ordered = 0u;
    } else {
        const uint32_t mask = (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31)) | 0x80000000u;
        ordered = u ^ mask;
    }
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(~expert_id);
}

__device__ __forceinline__ uint32_t unpack_expert_id(uint64_t key) {
    return ~static_cast<uint32_t>(key);
}

__device__ __forceinline__ float unpack_score(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t mask = (ordered & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ordered ^ mask);
}

// 16-lane warp bitonic sort (executed lockstep across all 32 lanes):
// - Descending=true:  lanes 0..15 sort descending, lanes 16..31 sort ascending.
// - Descending=false: lanes 0..15 sort ascending,  lanes 16..31 sort descending.
template <bool Descending>
__device__ __forceinline__ uint64_t warp_bitonic_sort_16(uint64_t val, uint32_t lane) {
    #pragma unroll
    for (uint32_t size = 2u; size <= 16u; size <<= 1u) {
        const bool dir_asc = Descending ? ((lane & size) != 0u) : ((lane & size) == 0u);
        #pragma unroll
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, static_cast<int>(stride));
            const bool is_lo = ((lane & stride) == 0u);
            const bool want_max = (is_lo != dir_asc);
            val = want_max ? ((val >= other) ? val : other) : ((val <= other) ? val : other);
        }
    }
    return val;
}

template <bool Descending>
__device__ __forceinline__ uint64_t warp_bitonic_sort_32(uint64_t val, uint32_t lane) {
    val = warp_bitonic_sort_16<Descending>(val, lane);
    #pragma unroll
    for (uint32_t stride = 16u; stride > 0u; stride >>= 1u) {
        const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, static_cast<int>(stride));
        const bool is_lo = ((lane & stride) == 0u);
        const bool want_max = Descending ? is_lo : !is_lo;
        val = want_max ? ((val >= other) ? val : other) : ((val <= other) ? val : other);
    }
    return val;
}

// Fast 5-stage bitonic merge of two ALREADY-sorted descending Top-16 sequences:
// - `a` holds descending Top-16 in lanes 0..15.
// - `b` holds descending Top-16 in lanes 0..15.
// Reversing `b[0..15]` into lanes 16..31 via xor-31 forms a 32-element bitonic sequence.
// Output: lanes 0..15 hold the exact merged Top-16 sorted descending (6 shuffles total).
__device__ __forceinline__ uint64_t warp_merge_two_sorted_top16(
    uint64_t a,
    uint64_t b,
    uint32_t lane) {
    const uint64_t b_rev = __shfl_xor_sync(0xFFFFFFFFu, b, 31);
    uint64_t val = (lane < 16u) ? a : b_rev;
    #pragma unroll
    for (uint32_t stride = 16u; stride > 0u; stride >>= 1u) {
        const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, static_cast<int>(stride));
        const bool is_lo = ((lane & stride) == 0u);
        val = is_lo ? ((val >= other) ? val : other) : ((val <= other) ? val : other);
    }
    return val;
}

// Merge unsorted candidates in lanes 16..31 into descending Top-16 in lanes 0..15.
__device__ __forceinline__ uint64_t warp_bitonic_merge_top16(uint64_t val, uint32_t lane) {
    val = warp_bitonic_sort_16<true>(val, lane);
    #pragma unroll
    for (uint32_t stride = 16u; stride > 0u; stride >>= 1u) {
        const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, static_cast<int>(stride));
        const bool is_lo = ((lane & stride) == 0u);
        val = is_lo ? ((val >= other) ? val : other) : ((val <= other) ? val : other);
    }
    return val;
}

// Compact single-merge-site streaming Warp-Bitonic Top-K (K <= 16) with __ballot_sync
// early reject and hardware __fns candidate compaction into lanes 16..31.
struct WarpTop16 {
    uint64_t top_val;
    uint64_t thresh;
    uint32_t buf_cnt;
    uint32_t k_minus_1;

    __device__ __forceinline__ void init_chunk0(uint64_t cand, uint32_t lane, uint32_t K) {
        k_minus_1 = K - 1u;
        top_val = warp_bitonic_sort_32<true>(cand, lane);
        thresh = __shfl_sync(0xFFFFFFFFu, top_val, static_cast<int>(k_minus_1));
        if (lane >= 16u) top_val = 0ULL;
        buf_cnt = 0u;
    }

    __device__ __forceinline__ void push_chunk(uint64_t cand, uint32_t lane) {
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, cand > thresh);
        if (mask == 0u) return;

        uint32_t n_beats = __popc(mask);
        if (buf_cnt > 0u && (buf_cnt + n_beats > 16u)) {
            top_val = warp_bitonic_merge_top16(top_val, lane);
            thresh = __shfl_sync(0xFFFFFFFFu, top_val, static_cast<int>(k_minus_1));
            if (lane >= 16u) top_val = 0ULL;
            buf_cnt = 0u;

            mask = __ballot_sync(0xFFFFFFFFu, cand > thresh);
            if (mask == 0u) return;
            n_beats = __popc(mask);
        }

        if (n_beats <= 16u) {
            const uint32_t slot = lane - 16u;
            const bool take = (lane >= 16u) && (slot >= buf_cnt) && (slot < buf_cnt + n_beats);
            const uint32_t r = take ? (slot - buf_cnt + 1u) : 1u;
            const uint32_t src = __fns(mask, 0u, static_cast<int>(r));
            const uint64_t pulled = __shfl_sync(0xFFFFFFFFu, cand, static_cast<int>(src & 31u));
            if (take) top_val = pulled;
            buf_cnt += n_beats;
        } else {
            // buf_cnt is guaranteed 0 here: park chunk's Top-16 in lanes 16..31 (buf_cnt = 16).
            const uint64_t sorted_c = warp_bitonic_sort_32<true>(cand, lane);
            const uint64_t from_lo = __shfl_xor_sync(0xFFFFFFFFu, sorted_c, 16);
            if (lane >= 16u) top_val = from_lo;
            buf_cnt = 16u;
        }
    }

    __device__ __forceinline__ uint64_t finalize(uint32_t lane) {
        if (buf_cnt > 0u) {
            top_val = warp_bitonic_merge_top16(top_val, lane);
        }
        return top_val;
    }
};

// 128-bit ILP-4 vectorized activation copy into cached pinned host RAM (miss_count > 0 only).
// Uses compile-time CTA_THREADS=256 stride to eliminate runtime integer division in loop headers.
__device__ __forceinline__ void copy_activations_to_pinned(
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint32_t total,
    uint32_t tid) {
    if (is_aligned_16(dst) && is_aligned_16(src) && total >= 4u) {
        const uint32_t vec_n = total >> 2;
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);

        constexpr uint32_t S  = CTA_THREADS;
        constexpr uint32_t S4 = CTA_THREADS * 4u;
        uint32_t i = tid;
        #pragma unroll 1
        for (; i + S * 3u < vec_n; i += S4) {
            const float4 v0 = src4[i];
            const float4 v1 = src4[i + S];
            const float4 v2 = src4[i + S * 2u];
            const float4 v3 = src4[i + S * 3u];
            dst4[i]          = v0;
            dst4[i + S]      = v1;
            dst4[i + S * 2u] = v2;
            dst4[i + S * 3u] = v3;
        }
        #pragma unroll 1
        for (; i < vec_n; i += S) {
            dst4[i] = src4[i];
        }
        const uint32_t tail_base = vec_n << 2;
        if (tail_base + tid < total) {
            dst[tail_base + tid] = src[tail_base + tid];
        }
    } else {
        #pragma unroll 1
        for (uint32_t i = tid; i < total; i += CTA_THREADS) {
            dst[i] = src[i];
        }
    }
}

// Vectorized per-expert router weight row store (dst is row base [OFLO_MAILBOX_MAX_BATCH]).
__device__ __forceinline__ void store_expert_weights(
    float* __restrict__ dst,
    const float* __restrict__ src8,
    uint32_t M,
    bool dst_aligned16) {
    if (dst_aligned16) {
        const float4* s4 = reinterpret_cast<const float4*>(src8);
        float4* d4 = reinterpret_cast<float4*>(dst);
        if (M > 4u) {
            d4[0] = s4[0];
            d4[1] = s4[1];
            return;
        }
        if (M > 2u) {
            d4[0] = s4[0];
            return;
        }
    }
    for (uint32_t t = 0u; t < M; ++t) {
        dst[t] = src8[t];
    }
}

} // namespace

// Grid: (1), Block: (256)
// Runs in < 8 us per MoE layer inside a captured CUDA Graph.
extern "C" __global__ __launch_bounds__(256) void oflo_moe_router_mailbox_f32(
    const float* __restrict__ router_logits,       // [batch_tokens, n_experts]
    const float* __restrict__ router_bias,         // [n_experts] nullable (DeepSeek e_score_correction_bias)
    const uint32_t* __restrict__ cache_dir,        // [n_experts] VRAM slot idx or OFLO_CACHE_MISS_SENTINEL
    const float* __restrict__ act_in_gpu,          // [batch_tokens, hidden_dim] FP32
    float* __restrict__ act_in_pinned,             // [batch_tokens, hidden_dim] mapped cached host FP32 (nullable if no misses)
    uint32_t* __restrict__ hit_expert_ids,         // [OFLO_MAILBOX_MAX_MISSES]
    uint32_t* __restrict__ hit_slot_ids,           // [OFLO_MAILBOX_MAX_MISSES]
    uint32_t* __restrict__ hit_token_masks,        // [OFLO_MAILBOX_MAX_MISSES]
    float* __restrict__ hit_router_weights,        // [OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH]
    uint32_t* __restrict__ hit_count_out,          // [1]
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

    // Union-aliased shared memory (~17.2 KB total vs 24.6 KB legacy):
    // Phase-1 scratch (M==1 warp reduction OR M>1 per-token softmax/sigmoid) aliases Phase-2 union tables.
    struct BatchPersist {
        uint32_t active_bits[16];                           // 512-bit active expert union bitmap
        uint16_t tok_eids[OFLO_MAILBOX_MAX_BATCH][MAX_K];   // Selected expert IDs per token
        float    tok_weights[OFLO_MAILBOX_MAX_BATCH][MAX_K];// Normalized weights per token
    };
    struct BatchUnion {
        uint8_t  eid_to_u[MAX_EXPERTS];
        uint16_t u_eid[MAX_UNIQUE];
        uint32_t u_slot[MAX_UNIQUE];
        uint32_t u_mask[MAX_UNIQUE];
        alignas(16) float u_weights[MAX_UNIQUE][OFLO_MAILBOX_MAX_BATCH];
        uint32_t warp_hits[4];
        uint32_t warp_misses[4];
    };
    struct M1Scratch {
        float    red[8];
        uint64_t warp_keys[8 * MAX_K];
        uint32_t miss_count;
    };

    __shared__ BatchPersist s_persist;
    __shared__ union {
        M1Scratch  m1;
        float      tok_probs[OFLO_MAILBOX_MAX_BATCH][MAX_EXPERTS];
        BatchUnion bu;
    } s_phase;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;

    const uint32_t M = min(batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t E = min(n_experts, MAX_EXPERTS);
    const uint32_t K = min(min(top_k, MAX_K), E);

    if (M == 0u || E == 0u || K == 0u) {
        if (tid == 0u) {
            if (hit_count_out != nullptr) *hit_count_out = 0u;
            if (mailbox != nullptr) mailbox->miss_count = 0u;
        }
        return;
    }

    // =========================================================================
    // FAST PATH 1: M == 1 (Single-Token Decode — 8-Warp Cooperative Pipeline)
    // =========================================================================
    if (M == 1u) {
        const float* row = router_logits;
        const uint32_t e0 = tid;
        const uint32_t e1 = tid + 256u;
        const bool v0_valid = (e0 < E);
        const bool v1_valid = (E > 256u) && (e1 < E);

        float row_max = 0.0f;
        float inv_sum = 1.0f;
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;

        if (use_sigmoid != 0u) {
            if (v0_valid) {
                const float p0 = 1.0f / (1.0f + expf(-row[e0]));
                const float sc0 = (router_bias != nullptr) ? (p0 + router_bias[e0]) : p0;
                k0 = pack_score_id(sc0, e0);
            }
            if (v1_valid) {
                const float p1 = 1.0f / (1.0f + expf(-row[e1]));
                const float sc1 = (router_bias != nullptr) ? (p1 + router_bias[e1]) : p1;
                k1 = pack_score_id(sc1, e1);
            }
        } else {
            const float x0 = v0_valid ? row[e0] : -3.402823466e38f;
            const float x1 = v1_valid ? row[e1] : -3.402823466e38f;

            const float wm = warp_reduce_max(fmaxf(x0, x1));
            if (lane == 0u) s_phase.m1.red[warp_id] = wm;
            __syncthreads();

            float rm = (lane < 8u) ? s_phase.m1.red[lane] : -3.402823466e38f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, off));
            }
            row_max = __shfl_sync(0xFFFFFFFFu, rm, 0);

            const float ex0 = v0_valid ? expf(x0 - row_max) : 0.0f;
            const float ex1 = v1_valid ? expf(x1 - row_max) : 0.0f;

            const float ws = warp_reduce_sum(ex0 + ex1);
            if (lane == 0u) s_phase.m1.red[warp_id] = ws;
            __syncthreads();

            float rs = (lane < 8u) ? s_phase.m1.red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                rs += __shfl_xor_sync(0xFFFFFFFFu, rs, off);
            }
            const float row_sum = __shfl_sync(0xFFFFFFFFu, rs, 0);
            inv_sum = 1.0f / fmaxf(row_sum, 1e-12f);

            if (v0_valid) {
                const float p0 = ex0 * inv_sum;
                const float sc0 = (router_bias != nullptr) ? (p0 + router_bias[e0]) : p0;
                k0 = pack_score_id(sc0, e0);
            }
            if (v1_valid) {
                const float p1 = ex1 * inv_sum;
                const float sc1 = (router_bias != nullptr) ? (p1 + router_bias[e1]) : p1;
                k1 = pack_score_id(sc1, e1);
            }
        }

        // Parallel 8-warp Top-K reduction into Warp 0 using ultra-compact 5-stage reverse merge
        uint64_t top_key = 0ULL;
        if (E <= 32u) {
            if (warp_id == 0u) {
                top_key = warp_bitonic_sort_32<true>(k0, lane);
            }
        } else {
            const uint32_t active_warps = min(8u, (E + 31u) >> 5);
            if (warp_id < active_warps) {
                uint64_t wtop = warp_bitonic_sort_32<true>(k0, lane);
                if (E > 256u && (256u + (warp_id << 5)) < E) {
                    const uint64_t thresh = __shfl_sync(0xFFFFFFFFu, wtop, static_cast<int>(K - 1u));
                    if (__any_sync(0xFFFFFFFFu, k1 > thresh)) {
                        const uint64_t s1 = warp_bitonic_sort_32<true>(k1, lane);
                        wtop = warp_merge_two_sorted_top16(wtop, s1, lane);
                    }
                }
                if (lane < K) {
                    s_phase.m1.warp_keys[warp_id * K + lane] = wtop;
                }
            }
            __syncthreads();

            if (warp_id == 0u) {
                const uint32_t total_cands = active_warps * K;
                const uint64_t c0 = (lane < total_cands) ? s_phase.m1.warp_keys[lane] : 0ULL;
                top_key = warp_bitonic_sort_32<true>(c0, lane);
                #pragma unroll 1
                for (uint32_t base = 32u; base < total_cands; base += 32u) {
                    const uint64_t cc = (base + lane < total_cands)
                        ? s_phase.m1.warp_keys[base + lane]
                        : 0ULL;
                    const uint64_t thresh = __shfl_sync(0xFFFFFFFFu, top_key, static_cast<int>(K - 1u));
                    if (__any_sync(0xFFFFFFFFu, cc > thresh)) {
                        const uint64_t sc = warp_bitonic_sort_32<true>(cc, lane);
                        top_key = warp_merge_two_sorted_top16(top_key, sc, lane);
                    }
                }
            }
        }

        // Warp 0: normalize Top-K, canonical ascending expert_id sort, parallel cache probe & emit
        if (warp_id == 0u) {
            const bool in_k = (lane < K);
            const uint32_t eid = in_k ? unpack_expert_id(top_key) : 0u;
            float w = 0.0f;
            if (in_k) {
                if (router_bias == nullptr) {
                    w = unpack_score(top_key);
                } else if (use_sigmoid != 0u) {
                    w = 1.0f / (1.0f + expf(-row[eid]));
                } else {
                    w = expf(row[eid] - row_max) * inv_sum;
                }
            }

            float wsum = w;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
            }
            wsum = __shfl_sync(0xFFFFFFFFu, wsum, 0);
            const float norm_scale = (norm_topk_prob != 0u && wsum > 1e-12f)
                ? (routed_scaling_factor / wsum)
                : routed_scaling_factor;
            const float norm_w = w * norm_scale;

            // Canonical strictly ascending expert_id sort across lanes 0..15 (10 warp shuffles)
            const uint64_t sort_pair = in_k
                ? ((static_cast<uint64_t>(eid) << 32) | static_cast<uint64_t>(__float_as_uint(norm_w)))
                : 0xFFFFFFFFFFFFFFFFULL;
            const uint64_t asc_pair   = warp_bitonic_sort_16<false>(sort_pair, lane);
            const uint32_t sorted_eid = static_cast<uint32_t>(asc_pair >> 32);
            const float    sorted_w   = __uint_as_float(static_cast<uint32_t>(asc_pair));

            // Parallel GPU cache directory probe across all K active experts simultaneously
            const uint32_t slot = (in_k && cache_dir != nullptr)
                ? cache_dir[sorted_eid]
                : OFLO_CACHE_MISS_SENTINEL;
            const bool is_hit  = in_k && (slot != OFLO_CACHE_MISS_SENTINEL);
            const bool is_miss = in_k && (slot == OFLO_CACHE_MISS_SENTINEL);

            const uint32_t hit_ballot  = __ballot_sync(0xFFFFFFFFu, is_hit);
            const uint32_t miss_ballot = __ballot_sync(0xFFFFFFFFu, is_miss);
            const uint32_t hit_cnt     = __popc(hit_ballot);
            const uint32_t miss_cnt    = (mailbox != nullptr) ? __popc(miss_ballot) : 0u;
            const uint32_t lower_mask  = (1u << lane) - 1u;
            const uint32_t hit_pos     = __popc(hit_ballot  & lower_mask);
            const uint32_t miss_pos    = __popc(miss_ballot & lower_mask);

            if (is_hit) {
                hit_expert_ids[hit_pos]  = sorted_eid;
                hit_slot_ids[hit_pos]    = slot;
                hit_token_masks[hit_pos] = 1u;
                hit_router_weights[hit_pos * OFLO_MAILBOX_MAX_BATCH] = sorted_w;
            }
            if (miss_cnt > 0u && is_miss) {
                mailbox->miss_expert_ids[miss_pos]  = sorted_eid;
                mailbox->miss_token_masks[miss_pos] = 1u;
                mailbox->miss_router_weights[miss_pos * OFLO_MAILBOX_MAX_BATCH] = sorted_w;
            }

            if (lane == 0u) {
                if (hit_count_out != nullptr) *hit_count_out = hit_cnt;
                s_phase.m1.miss_count = miss_cnt;
                if (mailbox != nullptr) {
                    if (miss_cnt > 0u) {
                        mailbox->layer_idx    = layer_idx;
                        mailbox->batch_tokens = 1u;
                        mailbox->hidden_dim   = hidden_dim;
                        mailbox->miss_count   = miss_cnt;
                    } else {
                        // Zero-miss fast path: clear miss_count for CUDA Graph safety, NEVER touch req_seq!
                        mailbox->miss_count   = 0u;
                    }
                }
            }
        }
        __syncthreads();

        // Zero-miss bypass: exit immediately with 0 PCIe activation copies and 0 system fences!
        if (s_phase.m1.miss_count == 0u) return;

        if (act_in_pinned != nullptr && act_in_gpu != nullptr) {
            copy_activations_to_pinned(act_in_pinned, act_in_gpu, hidden_dim, tid);
            __syncthreads();
        }

        // Single system-scope release store (MEMBAR.ALL.SYS + STG.E.64.STRONG.SYS) wakes Zen 5 host.
        if (tid == 0u) {
            st_release_sys_u64(&mailbox->req_seq, next_req_seq);
        }
        return;
    }

    // =========================================================================
    // FAST PATH 2: M = 2..8 (1-Warp-Per-Token + 512-Bit Bitmap Union Coalescer)
    // =========================================================================
    if (tid < 16u) {
        s_persist.active_bits[tid] = 0u;
    }
    __syncthreads();

    // Phase 1: All M tokens run pipelined softmax/sigmoid + unified Warp-Bitonic Top-K (0 syncs)
    if (warp_id < M) {
        const float* row = router_logits + static_cast<size_t>(warp_id) * n_experts;
        float* s_row = s_phase.tok_probs[warp_id];
        float scale_p = 1.0f;

        if (use_sigmoid != 0u) {
            // Pipelined global load + MUFU.EX2 + MUFU.RCP into bank-conflict-free SMEM
            #pragma unroll 4
            for (uint32_t e = lane; e < E; e += 32u) {
                s_row[e] = 1.0f / (1.0f + expf(-row[e]));
            }
        } else {
            float local_max = -3.402823466e38f;
            #pragma unroll 4
            for (uint32_t e = lane; e < E; e += 32u) {
                const float v = row[e];
                s_row[e] = v;
                local_max = fmaxf(local_max, v);
            }
            const float row_max = warp_reduce_max(local_max);

            float local_sum = 0.0f;
            #pragma unroll 4
            for (uint32_t e = lane; e < E; e += 32u) {
                const float ex = expf(s_row[e] - row_max);
                s_row[e] = ex;
                local_sum += ex;
            }
            const float row_sum = warp_reduce_sum(local_sum);
            scale_p = 1.0f / fmaxf(row_sum, 1e-12f);
        }

        // Single branch-free WarpTop16 loop shared by both sigmoid & softmax (zero extra SMEM pass)
        WarpTop16 wt;
        {
            const uint32_t e0 = lane;
            uint64_t k0 = 0ULL;
            if (e0 < E) {
                const float p = s_row[e0] * scale_p;
                const float sc = (router_bias != nullptr) ? (p + router_bias[e0]) : p;
                k0 = pack_score_id(sc, e0);
            }
            wt.init_chunk0(k0, lane, K);
        }
        #pragma unroll 1
        for (uint32_t base = 32u; base < E; base += 32u) {
            const uint32_t e = base + lane;
            uint64_t kc = 0ULL;
            if (e < E) {
                const float p = s_row[e] * scale_p;
                const float sc = (router_bias != nullptr) ? (p + router_bias[e]) : p;
                kc = pack_score_id(sc, e);
            }
            wt.push_chunk(kc, lane);
        }
        const uint64_t top_key = wt.finalize(lane);

        const bool in_k = (lane < K);
        const uint32_t eid = in_k ? unpack_expert_id(top_key) : 0u;
        const float w = in_k
            ? ((router_bias == nullptr) ? unpack_score(top_key) : (s_row[eid] * scale_p))
            : 0.0f;

        float wsum = w;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
        }
        wsum = __shfl_sync(0xFFFFFFFFu, wsum, 0);
        const float norm_scale = (norm_topk_prob != 0u && wsum > 1e-12f)
            ? (routed_scaling_factor / wsum)
            : routed_scaling_factor;
        const float norm_w = w * norm_scale;

        if (in_k) {
            s_persist.tok_eids[warp_id][lane]    = static_cast<uint16_t>(eid);
            s_persist.tok_weights[warp_id][lane] = norm_w;
            atomicOr(&s_persist.active_bits[eid >> 5], 1u << (eid & 31u));
        }
    }
    __syncthreads();

    // Phase 2: O(1)-depth 512-bit bitmap prefix sum -> strictly ascending U_eff(m) compaction
    //          + parallel cache_dir probing across all active unique experts.
    const uint32_t word_for_lane = (lane < 16u) ? s_persist.active_bits[lane] : 0u;
    const uint32_t cnt_for_lane  = __popc(word_for_lane);
    uint32_t inc = cnt_for_lane;
    #pragma unroll
    for (uint32_t off = 1u; off < 16u; off <<= 1u) {
        const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off && lane < 16u) inc += prev;
    }
    const uint32_t exc = inc - cnt_for_lane;
    const uint32_t U   = __shfl_sync(0xFFFFFFFFu, inc, 15);
    const uint32_t lower_mask = (1u << lane) - 1u;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Compact experts 0..255 in strictly ascending order + parallel cache_dir probe
    {
        const uint32_t w_bits = __shfl_sync(0xFFFFFFFFu, word_for_lane, static_cast<int>(warp_id));
        const uint32_t w_base = __shfl_sync(0xFFFFFFFFu, exc, static_cast<int>(warp_id));
        if ((w_bits >> lane) & 1u) {
            const uint32_t e = (warp_id << 5) + lane;
            const uint32_t u = w_base + __popc(w_bits & lower_mask);
            s_phase.bu.u_eid[u]    = static_cast<uint16_t>(e);
            s_phase.bu.eid_to_u[e] = static_cast<uint8_t>(u);
            s_phase.bu.u_slot[u]   = (cache_dir != nullptr) ? cache_dir[e] : OFLO_CACHE_MISS_SENTINEL;
            s_phase.bu.u_mask[u]   = 0u;
            float4* uw4 = reinterpret_cast<float4*>(s_phase.bu.u_weights[u]);
            uw4[0] = z4;
            uw4[1] = z4;
        }
    }
    // Compact experts 256..511 if E > 256
    if (E > 256u) {
        const uint32_t w_bits = __shfl_sync(0xFFFFFFFFu, word_for_lane, static_cast<int>(warp_id + 8u));
        const uint32_t w_base = __shfl_sync(0xFFFFFFFFu, exc, static_cast<int>(warp_id + 8u));
        if ((w_bits >> lane) & 1u) {
            const uint32_t e = 256u + (warp_id << 5) + lane;
            const uint32_t u = w_base + __popc(w_bits & lower_mask);
            s_phase.bu.u_eid[u]    = static_cast<uint16_t>(e);
            s_phase.bu.eid_to_u[e] = static_cast<uint8_t>(u);
            s_phase.bu.u_slot[u]   = (cache_dir != nullptr) ? cache_dir[e] : OFLO_CACHE_MISS_SENTINEL;
            s_phase.bu.u_mask[u]   = 0u;
            float4* uw4 = reinterpret_cast<float4*>(s_phase.bu.u_weights[u]);
            uw4[0] = z4;
            uw4[1] = z4;
        }
    }
    __syncthreads();

    // Phase 3: Parallel scatter of (token_mask, router_weights) + overlapped per-warp hit/miss ballot
    if (warp_id < M && lane < K) {
        const uint32_t eid = s_persist.tok_eids[warp_id][lane];
        const float    w   = s_persist.tok_weights[warp_id][lane];
        const uint32_t u   = s_phase.bu.eid_to_u[eid];
        atomicOr(&s_phase.bu.u_mask[u], 1u << warp_id);
        s_phase.bu.u_weights[u][warp_id] = w;
    }

    uint32_t my_hit_in_warp  = 0u;
    uint32_t my_miss_in_warp = 0u;
    uint32_t my_slot         = OFLO_CACHE_MISS_SENTINEL;
    bool my_is_hit  = false;
    bool my_is_miss = false;

    if (warp_id < 4u) {
        const uint32_t u = tid;
        const bool valid = (u < U);
        my_slot    = valid ? s_phase.bu.u_slot[u] : OFLO_CACHE_MISS_SENTINEL;
        my_is_hit  = valid && (my_slot != OFLO_CACHE_MISS_SENTINEL);
        my_is_miss = valid && (my_slot == OFLO_CACHE_MISS_SENTINEL);

        const uint32_t hb = __ballot_sync(0xFFFFFFFFu, my_is_hit);
        const uint32_t mb = __ballot_sync(0xFFFFFFFFu, my_is_miss);
        my_hit_in_warp  = __popc(hb & lower_mask);
        my_miss_in_warp = __popc(mb & lower_mask);
        if (lane == 0u) {
            s_phase.bu.warp_hits[warp_id]   = __popc(hb);
            s_phase.bu.warp_misses[warp_id] = __popc(mb);
        }
    }
    __syncthreads();

    // Phase 4: Coalesced ascending hit/miss emission across warps 0..3
    const uint32_t wh0 = s_phase.bu.warp_hits[0];
    const uint32_t wh1 = s_phase.bu.warp_hits[1];
    const uint32_t wh2 = s_phase.bu.warp_hits[2];
    const uint32_t wh3 = s_phase.bu.warp_hits[3];
    const uint32_t total_hits = min(wh0 + wh1 + wh2 + wh3, OFLO_MAILBOX_MAX_MISSES);

    const uint32_t wm0 = s_phase.bu.warp_misses[0];
    const uint32_t wm1 = s_phase.bu.warp_misses[1];
    const uint32_t wm2 = s_phase.bu.warp_misses[2];
    const uint32_t wm3 = s_phase.bu.warp_misses[3];
    const uint32_t total_misses = (mailbox != nullptr)
        ? min(wm0 + wm1 + wm2 + wm3, OFLO_MAILBOX_MAX_MISSES)
        : 0u;

    if (warp_id < 4u) {
        const uint32_t u = tid;
        if (my_is_hit) {
            const uint32_t h_base = (warp_id == 0u) ? 0u
                : ((warp_id == 1u) ? wh0 : ((warp_id == 2u) ? (wh0 + wh1) : (wh0 + wh1 + wh2)));
            const uint32_t h_pos = h_base + my_hit_in_warp;
            if (h_pos < OFLO_MAILBOX_MAX_MISSES) {
                hit_expert_ids[h_pos]  = static_cast<uint32_t>(s_phase.bu.u_eid[u]);
                hit_slot_ids[h_pos]    = my_slot;
                hit_token_masks[h_pos] = s_phase.bu.u_mask[u];
                store_expert_weights(
                    hit_router_weights + h_pos * OFLO_MAILBOX_MAX_BATCH,
                    s_phase.bu.u_weights[u],
                    M,
                    is_aligned_16(hit_router_weights));
            }
        } else if (total_misses > 0u && my_is_miss) {
            const uint32_t m_base = (warp_id == 0u) ? 0u
                : ((warp_id == 1u) ? wm0 : ((warp_id == 2u) ? (wm0 + wm1) : (wm0 + wm1 + wm2)));
            const uint32_t m_pos = m_base + my_miss_in_warp;
            if (m_pos < OFLO_MAILBOX_MAX_MISSES) {
                mailbox->miss_expert_ids[m_pos]  = static_cast<uint32_t>(s_phase.bu.u_eid[u]);
                mailbox->miss_token_masks[m_pos] = s_phase.bu.u_mask[u];
                // mailbox->miss_router_weights is guaranteed 64B-aligned with 32B row stride.
                store_expert_weights(
                    mailbox->miss_router_weights + m_pos * OFLO_MAILBOX_MAX_BATCH,
                    s_phase.bu.u_weights[u],
                    M,
                    true);
            }
        }
    }

    if (tid == 0u) {
        if (hit_count_out != nullptr) *hit_count_out = total_hits;
        if (mailbox != nullptr) {
            if (total_misses > 0u) {
                mailbox->layer_idx    = layer_idx;
                mailbox->batch_tokens = M;
                mailbox->hidden_dim   = hidden_dim;
                mailbox->miss_count   = total_misses;
            } else {
                // Zero-miss fast path: clear miss_count for CUDA Graph safety, NEVER touch req_seq!
                mailbox->miss_count   = 0u;
            }
        }
    }

    // Zero-miss bypass: exit immediately with 0 PCIe activation copies and 0 system fences!
    if (total_misses == 0u) return;

    if (act_in_pinned != nullptr && act_in_gpu != nullptr) {
        copy_activations_to_pinned(act_in_pinned, act_in_gpu, M * hidden_dim, tid);
    }
    __syncthreads();

    // Single system-scope release store (MEMBAR.ALL.SYS + STG.E.64.STRONG.SYS) wakes Zen 5 host.
    if (tid == 0u) {
        st_release_sys_u64(&mailbox->req_seq, next_req_seq);
    }
}

// ---------------------------------------------------------------------------
// 2. GPU-Side MoE Prefill Top-K + Canonical Ascending-Expert CSR Bucketing
//    Eliminates 80-640 MiB router_host D2H/H2D round-trips on prefill chunks!
//    Grid: (1, 1, 1), Block: (256, 1, 1) — 8 warps, ~20 KiB SMEM, SM86..SM121.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(CTA_THREADS, 2) void oflo_moe_prefill_bucket_gpu(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_bias,
    uint32_t*    __restrict__ topk_eids_out,
    float*       __restrict__ topk_weights_out,
    uint32_t*    __restrict__ expert_offsets,
    uint32_t*    __restrict__ bucket_token_ids,
    float*       __restrict__ bucket_weights,
    uint64_t*    __restrict__ active_mask_out,
    uint32_t                  M,
    uint32_t                  n_experts,
    uint32_t                  top_k,
    uint32_t                  use_sigmoid,
    uint32_t                  norm_topk) {
    if (blockIdx.x != 0u) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t E       = (n_experts < MAX_EXPERTS) ? n_experts : MAX_EXPERTS;
    const uint32_t K       = (top_k < MAX_K) ? ((top_k < E) ? top_k : E) : ((MAX_K < E) ? MAX_K : E);

    __shared__ uint32_t s_counts[MAX_EXPERTS];
    __shared__ uint32_t s_offsets[MAX_EXPERTS + 1u];
    __shared__ float    s_probs[8][MAX_EXPERTS];

    for (uint32_t e = tid; e < E; e += CTA_THREADS) {
        s_counts[e] = 0u;
    }
    __syncthreads();

    if (M == 0u || E == 0u || K == 0u ||
        router_logits == nullptr || topk_eids_out == nullptr || topk_weights_out == nullptr) {
        for (uint32_t e = tid; e <= E; e += CTA_THREADS) {
            if (expert_offsets != nullptr) expert_offsets[e] = 0u;
        }
        const uint32_t mask_words = (E + 63u) >> 6;
        if (active_mask_out != nullptr && tid < mask_words) {
            active_mask_out[tid] = 0ULL;
        }
        return;
    }

    // Pass 1: 8 warps compute exact Warp-Bitonic Top-K across all M tokens
    float* s_row = s_probs[warp_id];
    for (uint32_t tok = warp_id; tok < M; tok += 8u) {
        const float* row = router_logits + static_cast<size_t>(tok) * n_experts;
        float scale_p = 1.0f;

        if (use_sigmoid != 0u) {
            #pragma unroll 4
            for (uint32_t e = lane; e < E; e += 32u) {
                s_row[e] = 1.0f / (1.0f + expf(-__ldg(row + e)));
            }
        } else {
            float local_max = -3.402823466e38f;
            #pragma unroll 4
            for (uint32_t e = lane; e < E; e += 32u) {
                const float v = __ldg(row + e);
                s_row[e] = v;
                local_max = fmaxf(local_max, v);
            }
            const float row_max = warp_reduce_max(local_max);

            float local_sum = 0.0f;
            #pragma unroll 4
            for (uint32_t e = lane; e < E; e += 32u) {
                const float ex = expf(s_row[e] - row_max);
                s_row[e] = ex;
                local_sum += ex;
            }
            const float row_sum = warp_reduce_sum(local_sum);
            scale_p = 1.0f / fmaxf(row_sum, 1e-12f);
        }

        WarpTop16 wt;
        {
            const uint32_t e0 = lane;
            uint64_t k0 = 0ULL;
            if (e0 < E) {
                const float p  = s_row[e0] * scale_p;
                const float sc = (router_bias != nullptr) ? (p + __ldg(router_bias + e0)) : p;
                k0 = pack_score_id(sc, e0);
            }
            wt.init_chunk0(k0, lane, K);
        }
        #pragma unroll 1
        for (uint32_t base = 32u; base < E; base += 32u) {
            const uint32_t e = base + lane;
            uint64_t kc = 0ULL;
            if (e < E) {
                const float p  = s_row[e] * scale_p;
                const float sc = (router_bias != nullptr) ? (p + __ldg(router_bias + e)) : p;
                kc = pack_score_id(sc, e);
            }
            wt.push_chunk(kc, lane);
        }
        const uint64_t top_desc = wt.finalize(lane);

        // Extract selected top-K and sort ascending by expert_id for canonical order
        const uint32_t eid_sel = (lane < K) ? unpack_expert_id(top_desc) : 0xFFFFFFFFu;
        const float raw_w = (lane < K && eid_sel < E) ? (s_row[eid_sel] * scale_p) : 0.0f;
        const float sum_w = warp_reduce_sum(raw_w);
        const float inv_w = (norm_topk != 0u && sum_w > 1e-12f) ? (1.0f / sum_w) : 1.0f;
        const float norm_w = raw_w * inv_w;

        // Pack (eid_sel, norm_w) to sort ascending by expert_id in lanes 0..15
        const uint64_t sort_key = (lane < K)
            ? ((static_cast<uint64_t>(eid_sel) << 32) | static_cast<uint64_t>(__float_as_uint(norm_w)))
            : 0xFFFFFFFF00000000ULL;
        const uint64_t sorted_asc = warp_bitonic_sort_16<false>(sort_key, lane);

        if (lane < K) {
            const uint32_t e_out = static_cast<uint32_t>(sorted_asc >> 32);
            const float    w_out = __uint_as_float(static_cast<uint32_t>(sorted_asc & 0xFFFFFFFFu));
            const size_t   idx   = static_cast<size_t>(tok) * K + lane;
            topk_eids_out[idx]    = e_out;
            topk_weights_out[idx] = w_out;
            if (e_out < E) {
                atomicAdd(&s_counts[e_out], 1u);
            }
        }
    }
    __syncthreads();

    // Pass 2: Canonical ascending expert_id exclusive prefix sum + active-expert bitmask
    if (tid == 0u) {
        uint32_t running = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            s_offsets[e] = running;
            const uint32_t c = s_counts[e];
            running += c;
            s_counts[e] = s_offsets[e]; // reuse s_counts as write cursor for Pass 3
        }
        s_offsets[E] = running;
    }
    __syncthreads();

    if (expert_offsets != nullptr) {
        for (uint32_t e = tid; e <= E; e += CTA_THREADS) {
            expert_offsets[e] = s_offsets[e];
        }
    }

    if (active_mask_out != nullptr) {
        const uint32_t mask_words = (E + 63u) >> 6;
        if (tid < mask_words) {
            uint64_t bits = 0ULL;
            const uint32_t e_base = tid << 6;
            const uint32_t e_end  = min(E, e_base + 64u);
            for (uint32_t e = e_base; e < e_end; ++e) {
                if (s_offsets[e + 1u] > s_offsets[e]) {
                    bits |= (1ULL << (e - e_base));
                }
            }
            active_mask_out[tid] = bits;
        }
    }
    __syncthreads();

    // Pass 3: Parallel bucket permutation scatter into [expert_offsets[e]..expert_offsets[e+1])
    if (bucket_token_ids != nullptr && bucket_weights != nullptr) {
        const uint32_t total_pairs = M * K;
        for (uint32_t p = tid; p < total_pairs; p += CTA_THREADS) {
            const uint32_t tok = p / K;
            const uint32_t eid = topk_eids_out[p];
            const float    w   = topk_weights_out[p];
            if (eid < E) {
                const uint32_t dst = atomicAdd(&s_counts[eid], 1u);
                bucket_token_ids[dst] = tok;
                bucket_weights[dst]   = w;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. [Additive V2] Generalized MoE Router + Group-Limited Top-K + Mailbox Emitter
//    Supports:
//    - gating_func: 1 = softmax, 2 = sigmoid, 4 = sqrt(softplus(x)) (DeepSeek-V4/V4.1)
//    - router_bias (exp_probs_b): added ONLY for selection, NEVER to emitted weights
//    - n_groups / topk_groups: DeepSeek-V3/V4 sum of top-2 biased scores per group
//    - norm_topk_prob + routed_scaling_factor
//    - Canonical ascending expert_id sort + zero-miss fast path + cached mailbox wakeup
//    Grid: (1, 1, 1), Block: (256, 1, 1) — STACK:0 LOCAL:0
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void oflo_moe_router_mailbox_v2_f32(
    const float* __restrict__ router_logits,       // [batch_tokens, n_experts]
    const float* __restrict__ router_bias,         // [n_experts] nullable (exp_probs_b)
    const uint32_t* __restrict__ cache_dir,        // [n_experts] VRAM slot idx or OFLO_CACHE_MISS_SENTINEL
    const float* __restrict__ act_in_gpu,          // [batch_tokens, hidden_dim] FP32
    float* __restrict__ act_in_pinned,             // [batch_tokens, hidden_dim] mapped cached host FP32 (nullable)
    uint32_t* __restrict__ hit_expert_ids,         // [OFLO_MAILBOX_MAX_MISSES]
    uint32_t* __restrict__ hit_slot_ids,           // [OFLO_MAILBOX_MAX_MISSES]
    uint32_t* __restrict__ hit_token_masks,        // [OFLO_MAILBOX_MAX_MISSES]
    float* __restrict__ hit_router_weights,        // [OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH]
    uint32_t* __restrict__ hit_count_out,          // [1]
    CudaMailboxControlBlock* __restrict__ mailbox, // nullable for VRAM-only models
    uint32_t layer_idx,
    uint32_t batch_tokens,
    uint32_t hidden_dim,
    uint32_t n_experts,
    uint32_t top_k,
    uint32_t gating_func,                          // 1=softmax, 2=sigmoid, 4=sqrt(softplus(x))
    uint32_t n_groups,                             // <=1 disables grouping; 2..64 enables group-limited top-k
    uint32_t topk_groups,                          // number of groups kept when n_groups > 1
    uint32_t norm_topk_prob,
    float routed_scaling_factor,
    uint64_t next_req_seq) {

    struct BatchPersistV2 {
        uint32_t active_bits[16];
        uint16_t tok_eids[OFLO_MAILBOX_MAX_BATCH][MAX_K];
        float    tok_weights[OFLO_MAILBOX_MAX_BATCH][MAX_K];
    };
    struct BatchUnionV2 {
        uint8_t  eid_to_u[MAX_EXPERTS];
        uint16_t u_eid[MAX_UNIQUE];
        uint32_t u_slot[MAX_UNIQUE];
        uint32_t u_mask[MAX_UNIQUE];
        alignas(16) float u_weights[MAX_UNIQUE][OFLO_MAILBOX_MAX_BATCH];
        uint32_t warp_hits[4];
        uint32_t warp_misses[4];
    };

    __shared__ BatchPersistV2 s_persist;
    __shared__ union {
        float        tok_probs[OFLO_MAILBOX_MAX_BATCH][MAX_EXPERTS];
        BatchUnionV2 bu;
    } s_phase;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;

    const uint32_t M = min(batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t E = min(n_experts, MAX_EXPERTS);
    const uint32_t K = min(min(top_k, MAX_K), E);

    if (M == 0u || E == 0u || K == 0u) {
        if (tid == 0u) {
            if (hit_count_out != nullptr) *hit_count_out = 0u;
            if (mailbox != nullptr) mailbox->miss_count = 0u;
        }
        return;
    }

    if (tid < 16u) {
        s_persist.active_bits[tid] = 0u;
    }
    __syncthreads();

    const bool use_groups = (n_groups > 1u) && (n_groups <= 64u)
        && (topk_groups > 0u) && (topk_groups < n_groups)
        && ((E % n_groups) == 0u);
    const uint32_t group_size = use_groups ? (E / n_groups) : E;

    // Phase 1: 1 warp per token computes gating probs, optional group-limited top-2 mask,
    // exact Warp-Bitonic Top-K on biased scores, and unbiased weight renormalization.
    if (warp_id < M) {
        const float* row = router_logits + static_cast<size_t>(warp_id) * n_experts;
        float* s_row     = s_phase.tok_probs[warp_id];
        float scale_p    = 1.0f;

        if (gating_func == 2u) {
            // Sigmoid
            #pragma unroll 4
            for (uint32_t e = lane; e < E; e += 32u) {
                s_row[e] = 1.0f / (1.0f + expf(-__ldg(row + e)));
            }
        } else if (gating_func == 4u) {
            // DeepSeek-V4 / V4.1 sqrt(softplus(x)) = sqrt(log(1 + exp(x)))
            #pragma unroll 4
            for (uint32_t e = lane; e < E; e += 32u) {
                const float x  = __ldg(row + e);
                const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                s_row[e] = sqrtf(fmaxf(sp, 0.0f));
            }
        } else {
            // Softmax (gating_func == 1 or default)
            float local_max = -3.402823466e38f;
            #pragma unroll 4
            for (uint32_t e = lane; e < E; e += 32u) {
                const float v = __ldg(row + e);
                s_row[e] = v;
                local_max = fmaxf(local_max, v);
            }
            const float row_max = warp_reduce_max(local_max);

            float local_sum = 0.0f;
            #pragma unroll 4
            for (uint32_t e = lane; e < E; e += 32u) {
                const float ex = expf(s_row[e] - row_max);
                s_row[e] = ex;
                local_sum += ex;
            }
            const float row_sum = warp_reduce_sum(local_sum);
            scale_p = 1.0f / fmaxf(row_sum, 1e-12f);
        }
        __syncwarp();

        // Optional DeepSeek-V3/V4 group-limited routing:
        // group_score[g] = sum of top-2 biased scores within group g; keep top `topk_groups`.
        uint64_t allowed_groups = ~0ULL;
        if (use_groups) {
            auto score_group = [&](uint32_t g) -> uint64_t {
                if (g >= n_groups) return 0ULL;
                const uint32_t e_begin = g * group_size;
                const uint32_t e_end   = e_begin + group_size;
                float m1 = -3.402823466e38f;
                float m2 = -3.402823466e38f;
                #pragma unroll 1
                for (uint32_t e = e_begin; e < e_end; ++e) {
                    const float p  = s_row[e] * scale_p;
                    const float sc = (router_bias != nullptr) ? (p + __ldg(router_bias + e)) : p;
                    if (sc >= m1) {
                        m2 = m1;
                        m1 = sc;
                    } else if (sc > m2) {
                        m2 = sc;
                    }
                }
                const float g_score = (group_size > 1u) ? (m1 + m2) : m1;
                return pack_score_id(g_score, g);
            };

            uint64_t gk0 = score_group(lane);
            if (n_groups <= 32u) {
                const uint64_t sorted_g = warp_bitonic_sort_32<true>(gk0, lane);
                uint64_t bit = (lane < topk_groups)
                    ? (1ULL << unpack_expert_id(sorted_g))
                    : 0ULL;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    bit |= __shfl_xor_sync(0xFFFFFFFFu, bit, off);
                }
                allowed_groups = bit;
            } else {
                uint64_t gk1 = score_group(lane + 32u);
                uint64_t picked_mask = 0ULL;
                uint32_t picked = 0u;
                while (picked < topk_groups) {
                    const uint32_t take = min(16u, topk_groups - picked);
                    const uint64_t s0   = warp_bitonic_sort_32<true>(gk0, lane);
                    const uint64_t s1   = warp_bitonic_sort_32<true>(gk1, lane);
                    const uint64_t m16  = warp_merge_two_sorted_top16(s0, s1, lane);
                    uint64_t round_mask = (lane < take)
                        ? (1ULL << unpack_expert_id(m16))
                        : 0ULL;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        round_mask |= __shfl_xor_sync(0xFFFFFFFFu, round_mask, off);
                    }
                    picked_mask |= round_mask;
                    picked += take;
                    if (picked < topk_groups) {
                        if (lane < n_groups && ((picked_mask >> lane) & 1ULL)) gk0 = 0ULL;
                        if (lane + 32u < n_groups && ((picked_mask >> (lane + 32u)) & 1ULL)) gk1 = 0ULL;
                    }
                }
                allowed_groups = picked_mask;
            }
        }

        // Exact Warp-Bitonic Top-K across allowed experts (ties broken by lower expert_id)
        WarpTop16 wt;
        {
            const uint32_t e0 = lane;
            uint64_t k0 = 0ULL;
            if (e0 < E) {
                const bool ok = !use_groups || (((allowed_groups >> (e0 / group_size)) & 1ULL) != 0ULL);
                if (ok) {
                    const float p  = s_row[e0] * scale_p;
                    const float sc = (router_bias != nullptr) ? (p + __ldg(router_bias + e0)) : p;
                    k0 = pack_score_id(sc, e0);
                }
            }
            wt.init_chunk0(k0, lane, K);
        }
        #pragma unroll 1
        for (uint32_t base = 32u; base < E; base += 32u) {
            const uint32_t e = base + lane;
            uint64_t kc = 0ULL;
            if (e < E) {
                const bool ok = !use_groups || (((allowed_groups >> (e / group_size)) & 1ULL) != 0ULL);
                if (ok) {
                    const float p  = s_row[e] * scale_p;
                    const float sc = (router_bias != nullptr) ? (p + __ldg(router_bias + e)) : p;
                    kc = pack_score_id(sc, e);
                }
            }
            wt.push_chunk(kc, lane);
        }
        const uint64_t top_key = wt.finalize(lane);

        const bool in_k    = (lane < K);
        const uint32_t eid = in_k ? unpack_expert_id(top_key) : 0u;
        // Always extract unbiased probability p[eid] for weights!
        const float w = (in_k && eid < E) ? (s_row[eid] * scale_p) : 0.0f;

        float wsum = w;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
        }
        wsum = __shfl_sync(0xFFFFFFFFu, wsum, 0);
        const float norm_scale = (norm_topk_prob != 0u && wsum > 1e-12f)
            ? (routed_scaling_factor / wsum)
            : routed_scaling_factor;
        const float norm_w = w * norm_scale;

        if (in_k) {
            s_persist.tok_eids[warp_id][lane]    = static_cast<uint16_t>(eid);
            s_persist.tok_weights[warp_id][lane] = norm_w;
            atomicOr(&s_persist.active_bits[eid >> 5], 1u << (eid & 31u));
        }
    }
    __syncthreads();

    // Phase 2: 512-bit bitmap prefix sum -> strictly ascending U_eff(m) compaction + cache probe
    const uint32_t word_for_lane = (lane < 16u) ? s_persist.active_bits[lane] : 0u;
    const uint32_t cnt_for_lane  = __popc(word_for_lane);
    uint32_t inc = cnt_for_lane;
    #pragma unroll
    for (uint32_t off = 1u; off < 16u; off <<= 1u) {
        const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off && lane < 16u) inc += prev;
    }
    const uint32_t exc        = inc - cnt_for_lane;
    const uint32_t U          = __shfl_sync(0xFFFFFFFFu, inc, 15);
    const uint32_t lower_mask = (1u << lane) - 1u;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    {
        const uint32_t w_bits = __shfl_sync(0xFFFFFFFFu, word_for_lane, static_cast<int>(warp_id));
        const uint32_t w_base = __shfl_sync(0xFFFFFFFFu, exc, static_cast<int>(warp_id));
        if ((w_bits >> lane) & 1u) {
            const uint32_t e = (warp_id << 5) + lane;
            const uint32_t u = w_base + __popc(w_bits & lower_mask);
            s_phase.bu.u_eid[u]    = static_cast<uint16_t>(e);
            s_phase.bu.eid_to_u[e] = static_cast<uint8_t>(u);
            s_phase.bu.u_slot[u]   = (cache_dir != nullptr) ? cache_dir[e] : OFLO_CACHE_MISS_SENTINEL;
            s_phase.bu.u_mask[u]   = 0u;
            float4* uw4 = reinterpret_cast<float4*>(s_phase.bu.u_weights[u]);
            uw4[0] = z4;
            uw4[1] = z4;
        }
    }
    if (E > 256u) {
        const uint32_t w_bits = __shfl_sync(0xFFFFFFFFu, word_for_lane, static_cast<int>(warp_id + 8u));
        const uint32_t w_base = __shfl_sync(0xFFFFFFFFu, exc, static_cast<int>(warp_id + 8u));
        if ((w_bits >> lane) & 1u) {
            const uint32_t e = 256u + (warp_id << 5) + lane;
            const uint32_t u = w_base + __popc(w_bits & lower_mask);
            s_phase.bu.u_eid[u]    = static_cast<uint16_t>(e);
            s_phase.bu.eid_to_u[e] = static_cast<uint8_t>(u);
            s_phase.bu.u_slot[u]   = (cache_dir != nullptr) ? cache_dir[e] : OFLO_CACHE_MISS_SENTINEL;
            s_phase.bu.u_mask[u]   = 0u;
            float4* uw4 = reinterpret_cast<float4*>(s_phase.bu.u_weights[u]);
            uw4[0] = z4;
            uw4[1] = z4;
        }
    }
    __syncthreads();

    // Phase 3: Parallel scatter of (token_mask, router_weights) + hit/miss ballot
    if (warp_id < M && lane < K) {
        const uint32_t eid = s_persist.tok_eids[warp_id][lane];
        const float    w   = s_persist.tok_weights[warp_id][lane];
        const uint32_t u   = s_phase.bu.eid_to_u[eid];
        atomicOr(&s_phase.bu.u_mask[u], 1u << warp_id);
        s_phase.bu.u_weights[u][warp_id] = w;
    }

    uint32_t my_hit_in_warp  = 0u;
    uint32_t my_miss_in_warp = 0u;
    uint32_t my_slot         = OFLO_CACHE_MISS_SENTINEL;
    bool my_is_hit  = false;
    bool my_is_miss = false;

    if (warp_id < 4u) {
        const uint32_t u = tid;
        const bool valid = (u < U);
        my_slot    = valid ? s_phase.bu.u_slot[u] : OFLO_CACHE_MISS_SENTINEL;
        my_is_hit  = valid && (my_slot != OFLO_CACHE_MISS_SENTINEL);
        my_is_miss = valid && (my_slot == OFLO_CACHE_MISS_SENTINEL);

        const uint32_t hb = __ballot_sync(0xFFFFFFFFu, my_is_hit);
        const uint32_t mb = __ballot_sync(0xFFFFFFFFu, my_is_miss);
        my_hit_in_warp  = __popc(hb & lower_mask);
        my_miss_in_warp = __popc(mb & lower_mask);
        if (lane == 0u) {
            s_phase.bu.warp_hits[warp_id]   = __popc(hb);
            s_phase.bu.warp_misses[warp_id] = __popc(mb);
        }
    }
    __syncthreads();

    // Phase 4: Coalesced ascending hit/miss emission
    const uint32_t wh0 = s_phase.bu.warp_hits[0];
    const uint32_t wh1 = s_phase.bu.warp_hits[1];
    const uint32_t wh2 = s_phase.bu.warp_hits[2];
    const uint32_t wh3 = s_phase.bu.warp_hits[3];
    const uint32_t total_hits = min(wh0 + wh1 + wh2 + wh3, OFLO_MAILBOX_MAX_MISSES);

    const uint32_t wm0 = s_phase.bu.warp_misses[0];
    const uint32_t wm1 = s_phase.bu.warp_misses[1];
    const uint32_t wm2 = s_phase.bu.warp_misses[2];
    const uint32_t wm3 = s_phase.bu.warp_misses[3];
    const uint32_t total_misses = (mailbox != nullptr)
        ? min(wm0 + wm1 + wm2 + wm3, OFLO_MAILBOX_MAX_MISSES)
        : 0u;

    if (warp_id < 4u) {
        const uint32_t u = tid;
        if (my_is_hit) {
            const uint32_t h_base = (warp_id == 0u) ? 0u
                : ((warp_id == 1u) ? wh0 : ((warp_id == 2u) ? (wh0 + wh1) : (wh0 + wh1 + wh2)));
            const uint32_t h_pos = h_base + my_hit_in_warp;
            if (h_pos < OFLO_MAILBOX_MAX_MISSES) {
                hit_expert_ids[h_pos]  = static_cast<uint32_t>(s_phase.bu.u_eid[u]);
                hit_slot_ids[h_pos]    = my_slot;
                hit_token_masks[h_pos] = s_phase.bu.u_mask[u];
                store_expert_weights(
                    hit_router_weights + h_pos * OFLO_MAILBOX_MAX_BATCH,
                    s_phase.bu.u_weights[u],
                    M,
                    is_aligned_16(hit_router_weights));
            }
        } else if (total_misses > 0u && my_is_miss) {
            const uint32_t m_base = (warp_id == 0u) ? 0u
                : ((warp_id == 1u) ? wm0 : ((warp_id == 2u) ? (wm0 + wm1) : (wm0 + wm1 + wm2)));
            const uint32_t m_pos = m_base + my_miss_in_warp;
            if (m_pos < OFLO_MAILBOX_MAX_MISSES) {
                mailbox->miss_expert_ids[m_pos]  = static_cast<uint32_t>(s_phase.bu.u_eid[u]);
                mailbox->miss_token_masks[m_pos] = s_phase.bu.u_mask[u];
                store_expert_weights(
                    mailbox->miss_router_weights + m_pos * OFLO_MAILBOX_MAX_BATCH,
                    s_phase.bu.u_weights[u],
                    M,
                    true);
            }
        }
    }

    if (tid == 0u) {
        if (hit_count_out != nullptr) *hit_count_out = total_hits;
        if (mailbox != nullptr) {
            if (total_misses > 0u) {
                mailbox->layer_idx    = layer_idx;
                mailbox->batch_tokens = M;
                mailbox->hidden_dim   = hidden_dim;
                mailbox->miss_count   = total_misses;
            } else {
                mailbox->miss_count   = 0u;
            }
        }
    }

    if (total_misses == 0u) return;

    if (act_in_pinned != nullptr && act_in_gpu != nullptr) {
        copy_activations_to_pinned(act_in_pinned, act_in_gpu, M * hidden_dim, tid);
    }
    __syncthreads();

    if (tid == 0u) {
        st_release_sys_u64(&mailbox->req_seq, next_req_seq);
    }
}

// ---------------------------------------------------------------------------
// 4. [Additive] Clamped SwiGLU (DeepSeek-V4 / V4.1 `swiglu_clamp`):
//    out[i] = min(g, lim) * sigmoid(min(g, lim)) * clamp(u, -lim, lim)
//    When `clamp_limit <= 0.0f`, behaves as unclamped `silu(g) * u`.
//    128-bit float4 grid-stride vectorized, in-place safe, STACK:0 LOCAL:0.
//    Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_swiglu_clamp_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t total_elems,
    float clamp_limit) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const bool do_clamp   = (clamp_limit > 0.0f);

    auto eval_one = [&] __device__ (float g, float u) -> float {
        if (do_clamp) {
            g = fminf(g, clamp_limit);
            u = fmaxf(-clamp_limit, fminf(u, clamp_limit));
        }
        return (g / (1.0f + expf(-g))) * u;
    };

    if (is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out)) {
        const uint32_t vec_n = total_elems >> 2;
        const float4* g4 = reinterpret_cast<const float4*>(gate);
        const float4* u4 = reinterpret_cast<const float4*>(up);
        float4*       o4 = reinterpret_cast<float4*>(out);

        for (uint32_t i = tid; i < vec_n; i += stride) {
            const float4 g = g4[i];
            const float4 u = u4[i];
            o4[i] = make_float4(
                eval_one(g.x, u.x),
                eval_one(g.y, u.y),
                eval_one(g.z, u.z),
                eval_one(g.w, u.w));
        }
        const uint32_t tail_start = vec_n << 2;
        for (uint32_t i = tail_start + tid; i < total_elems; i += stride) {
            out[i] = eval_one(gate[i], up[i]);
        }
        return;
    }

    for (uint32_t i = tid; i < total_elems; i += stride) {
        out[i] = eval_one(gate[i], up[i]);
    }
}
