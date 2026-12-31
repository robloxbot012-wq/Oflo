// Oflo v8.1 Universal Common Utility, Dequant, Deterministic Argmax & MLA/CSA2 Fallback Kernels
//
// Compiled across sm_86, sm_89, sm_100a, sm_103a, sm_120a, sm_121a, compute_120 PTX.
// Strict Invariants:
// - ZERO tcgen05 or TMEM instructions (strict multi-arch purity).
// - Closes all sm8x and sm100 missing-symbol gaps without cross-arch fatbin coupling:
//     1. oflo_zero_f32                  (4x-ILP streaming float4 zero fill)
//     2. oflo_d2d_copy_u128             (4x-ILP streaming 128-bit D2D copy)
//     3. oflo_dequant_to_f32            (0-ULP bit-exact dequant across all 19 OfloQuantFormat types)
//     4. oflo_moe_filter_dma_staged     (adaptive-wait DMA-staged hit compaction)
//     5. oflo_argmax_f32_pass1 / pass2 / oflo_argmax_f32
//        (deterministic 2-pass warp-reduced argmax with exact lowest-token_id tie-breaking)
//     6. oflo_mla_decode_common / oflo_csa2_indexer_score_common
//        (canonical FP32 absorbed MLA decode & CSA2 indexer fallback for sm100 / universal track)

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

constexpr float kLog2E = 1.4426950408889634074f;

__device__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* p) {
    return *reinterpret_cast<const volatile uint32_t*>(p);
}

__device__ __forceinline__ uint64_t ld_volatile_u64(const uint64_t* p) {
    return *reinterpret_cast<const volatile uint64_t*>(p);
}

__device__ __forceinline__ void stg_cs_u128(void* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory");
}

__device__ __forceinline__ void wait_ack_adaptive(
    const uint64_t* ack_ptr,
    uint64_t expected_seq,
    uint32_t spin_iters = 64u) {
    for (uint32_t i = 0u; i < spin_iters; ++i) {
        if (ld_acquire_sys_u64(ack_ptr) >= expected_seq) return;
    }
    uint32_t ns = 64u;
    while (ld_acquire_sys_u64(ack_ptr) < expected_seq) {
        __nanosleep(ns);
        if (ns < 1024u) ns <<= 1u;
    }
}

__device__ __forceinline__ void copy_expert_router_weights(
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint32_t M) {
    if (M <= OFLO_MAILBOX_MAX_BATCH && is_aligned_16(dst) && is_aligned_16(src)) {
        const float4 v0 = *reinterpret_cast<const float4*>(src + 0u);
        *reinterpret_cast<float4*>(dst + 0u) = v0;
        if (M > 4u) {
            const float4 v1 = *reinterpret_cast<const float4*>(src + 4u);
            *reinterpret_cast<float4*>(dst + 4u) = v1;
        }
        return;
    }
    for (uint32_t t = 0u; t < M; ++t) {
        dst[t] = src[t];
    }
}

// Strict total-order argmax comparator:
// - Higher non-NaN value wins.
// - Exact value tie -> lower token_id wins deterministically.
// - Sentinel index 0xFFFFFFFFu always loses to any valid element.
__device__ __forceinline__ bool is_nan_bits(float v) {
    return (__float_as_uint(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool argmax_better(
    float cand_v, uint32_t cand_i,
    float cur_v, uint32_t cur_i) {
    if (cand_i == 0xFFFFFFFFu) return false;
    if (cur_i == 0xFFFFFFFFu) return true;
    const bool cand_nan = is_nan_bits(cand_v);
    const bool cur_nan  = is_nan_bits(cur_v);
    if (cand_nan && cur_nan) return cand_i < cur_i;
    if (cand_nan) return false;
    if (cur_nan) return true;
    if (cand_v > cur_v) return true;
    if (cand_v < cur_v) return false;
    return cand_i < cur_i;
}

__device__ __forceinline__ void warp_argmax_reduce(float& val, uint32_t& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float    ov = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, offset);
        if (argmax_better(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ float block_reduce_sum_f32(float val, float* smem_warps) {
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

__device__ __forceinline__ float load_mla_cache_elem(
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

} // namespace

// ---------------------------------------------------------------------------
// 1. Universal 4x-ILP Streaming Float4 Zero Fill
//    Grid: (min(256, ceil(total_floats / 1024))), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) oflo_zero_f32(
    float* __restrict__ buf,
    uint32_t total_floats) {
    if (buf == nullptr || total_floats == 0u) return;

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    if (is_aligned_16(buf) && total_floats >= 4u) {
        const uint32_t vec_n = total_floats >> 2;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        if (static_cast<size_t>(stride) >= static_cast<size_t>(vec_n)) {
            if (tid < vec_n) {
                stg_cs_u128(buf + (static_cast<size_t>(tid) << 2), zero4);
            }
        } else {
            const size_t cta_vecs    = static_cast<size_t>(blockDim.x) << 2;
            const size_t tile_stride = static_cast<size_t>(gridDim.x) * cta_vecs;
            size_t base = static_cast<size_t>(blockIdx.x) * cta_vecs;

            #pragma unroll 1
            for (; base + cta_vecs <= static_cast<size_t>(vec_n); base += tile_stride) {
                const size_t i0 = base + threadIdx.x;
                stg_cs_u128(buf + (i0 << 2), zero4);
                stg_cs_u128(buf + ((i0 + blockDim.x) << 2), zero4);
                stg_cs_u128(buf + ((i0 + (blockDim.x << 1)) << 2), zero4);
                stg_cs_u128(buf + ((i0 + blockDim.x * 3u) << 2), zero4);
            }
            for (size_t i = base + threadIdx.x; i < static_cast<size_t>(vec_n); i += blockDim.x) {
                stg_cs_u128(buf + (i << 2), zero4);
            }
        }

        if (tid == 0u) {
            for (uint32_t tail = vec_n << 2; tail < total_floats; ++tail) {
                buf[tail] = 0.0f;
            }
        }
        return;
    }

    for (uint32_t i = tid; i < total_floats; i += stride) {
        buf[i] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 2. Universal 4x-ILP Streaming 128-bit D2D Copy
//    Grid: (min(256, ceil(num_bytes / (16 * 256)))), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) oflo_d2d_copy_u128(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t num_bytes) {
    if (src == nullptr || dst == nullptr || num_bytes == 0ULL) return;

    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const bool aligned16  = (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15ULL) == 0ULL);

    if (aligned16 && num_bytes >= 16ULL) {
        const uint64_t vec_count     = num_bytes >> 4;
        const uint64_t triple_stride = stride * 3ULL;
        const uint64_t quad_stride   = stride << 2;
        const uint64_t stride_bytes  = stride << 4;
        uint64_t i = tid;

        if (vec_count > triple_stride) {
            const uint64_t quad_limit = vec_count - triple_stride;
            #pragma unroll 1
            for (; i < quad_limit; i += quad_stride) {
                const uint8_t* s0 = src + (i << 4);
                uint8_t* d0       = dst + (i << 4);

                const uint4 v0 = ldg_cs_u128(s0);
                const uint4 v1 = ldg_cs_u128(s0 + stride_bytes);
                const uint4 v2 = ldg_cs_u128(s0 + stride_bytes * 2ULL);
                const uint4 v3 = ldg_cs_u128(s0 + stride_bytes * 3ULL);

                stg_cs_u128(d0, v0);
                stg_cs_u128(d0 + stride_bytes, v1);
                stg_cs_u128(d0 + stride_bytes * 2ULL, v2);
                stg_cs_u128(d0 + stride_bytes * 3ULL, v3);
            }
        }
        for (; i < vec_count; i += stride) {
            const uint4 v = ldg_cs_u128(src + (i << 4));
            stg_cs_u128(dst + (i << 4), v);
        }

        if (tid == 0ULL) {
            for (uint64_t b = vec_count << 4; b < num_bytes; ++b) {
                dst[b] = src[b];
            }
        }
        return;
    }

    for (uint64_t b = tid; b < num_bytes; b += stride) {
        dst[b] = src[b];
    }
}

// ---------------------------------------------------------------------------
// 3. Universal Bit-Exact Dequantization Kernel (0 ULP across all 19 formats)
//    Grid: (ceil(cols / (32 * 128)), rows, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_dequant_to_f32(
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
    for (uint32_t i = 0u; i < 32u; ++i) {
        if (i < rem) out[i] = vals[i];
    }
}

// ---------------------------------------------------------------------------
// 4. Universal DMA-Staged Expert Compaction from Cached Mailbox
//    Supports both Block:(1) and warp-parallel Block:(32..64).
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_moe_filter_dma_staged(
    const CudaMailboxControlBlock* __restrict__ mailbox,
    uint32_t* __restrict__ dma_expert_ids,
    uint32_t* __restrict__ dma_slot_ids,
    uint32_t* __restrict__ dma_token_masks,
    float* __restrict__ dma_router_weights,
    uint32_t* __restrict__ dma_hit_count_out,
    uint64_t expected_seq) {
    if (blockIdx.x != 0u) return;

    if (blockDim.x == 1u) {
        if (mailbox == nullptr) {
            if (dma_hit_count_out != nullptr) *dma_hit_count_out = 0u;
            return;
        }
        const uint32_t raw_miss_cnt = ld_volatile_u32(&mailbox->miss_count);
        if (raw_miss_cnt == 0u) {
            if (dma_hit_count_out != nullptr) *dma_hit_count_out = 0u;
            return;
        }
        if (expected_seq > 0ULL) {
            wait_ack_adaptive(&mailbox->ack_seq, expected_seq, 0u);
        }
        const uint32_t m_cnt = (raw_miss_cnt < OFLO_MAILBOX_MAX_MISSES)
            ? raw_miss_cnt : OFLO_MAILBOX_MAX_MISSES;
        const uint64_t valid_mask = (m_cnt >= 64u) ? ~0ULL : ((1ULL << m_cnt) - 1ULL);
        const uint64_t masked_dma = ld_volatile_u64(&mailbox->dma_loaded_mask) & valid_mask;
        const uint32_t out_cnt = static_cast<uint32_t>(__popcll(masked_dma));

        if (dma_hit_count_out != nullptr) *dma_hit_count_out = out_cnt;
        if (out_cnt == 0u) return;

        const uint32_t raw_M = ld_volatile_u32(&mailbox->batch_tokens);
        const uint32_t M = (raw_M < OFLO_MAILBOX_MAX_BATCH) ? raw_M : OFLO_MAILBOX_MAX_BATCH;

        uint64_t rem = masked_dma;
        uint32_t out_idx = 0u;
        while (rem != 0ULL) {
            const uint32_t i = static_cast<uint32_t>(__ffsll(static_cast<long long>(rem)) - 1);
            rem &= (rem - 1ULL);
            dma_expert_ids[out_idx]  = mailbox->miss_expert_ids[i];
            dma_slot_ids[out_idx]    = mailbox->staged_vram_slots[i];
            dma_token_masks[out_idx] = mailbox->miss_token_masks[i];
            copy_expert_router_weights(
                dma_router_weights + out_idx * OFLO_MAILBOX_MAX_BATCH,
                mailbox->miss_router_weights + i * OFLO_MAILBOX_MAX_BATCH,
                M);
            ++out_idx;
        }
        return;
    }

    __shared__ uint64_t s_masked_dma;
    __shared__ uint32_t s_m_cnt;
    __shared__ uint32_t s_M;

    if (threadIdx.x == 0u) {
        uint64_t masked_dma = 0ULL;
        uint32_t m_cnt = 0u;
        uint32_t M = 0u;
        uint32_t out_cnt = 0u;

        if (mailbox != nullptr) {
            const uint32_t raw_miss_cnt = ld_volatile_u32(&mailbox->miss_count);
            if (raw_miss_cnt > 0u) {
                if (expected_seq > 0ULL) {
                    wait_ack_adaptive(&mailbox->ack_seq, expected_seq, 0u);
                }
                m_cnt = (raw_miss_cnt < OFLO_MAILBOX_MAX_MISSES)
                    ? raw_miss_cnt : OFLO_MAILBOX_MAX_MISSES;
                const uint64_t valid_mask = (m_cnt >= 64u) ? ~0ULL : ((1ULL << m_cnt) - 1ULL);
                masked_dma = ld_volatile_u64(&mailbox->dma_loaded_mask) & valid_mask;
                out_cnt = static_cast<uint32_t>(__popcll(masked_dma));
                if (out_cnt > 0u) {
                    const uint32_t raw_M = ld_volatile_u32(&mailbox->batch_tokens);
                    M = (raw_M < OFLO_MAILBOX_MAX_BATCH) ? raw_M : OFLO_MAILBOX_MAX_BATCH;
                }
            }
        }
        if (dma_hit_count_out != nullptr) *dma_hit_count_out = out_cnt;
        s_masked_dma = masked_dma;
        s_m_cnt = m_cnt;
        s_M = M;
    }
    __syncthreads();

    const uint64_t masked_dma = s_masked_dma;
    if (masked_dma == 0ULL) return;

    const uint32_t m_cnt = s_m_cnt;
    const uint32_t M = s_M;
    for (uint32_t i = threadIdx.x; i < m_cnt; i += blockDim.x) {
        if (((masked_dma >> i) & 1ULL) != 0ULL) {
            const uint64_t lower_mask = (1ULL << i) - 1ULL;
            const uint32_t rank = static_cast<uint32_t>(__popcll(masked_dma & lower_mask));
            dma_expert_ids[rank]  = mailbox->miss_expert_ids[i];
            dma_slot_ids[rank]    = mailbox->staged_vram_slots[i];
            dma_token_masks[rank] = mailbox->miss_token_masks[i];
            copy_expert_router_weights(
                dma_router_weights + rank * OFLO_MAILBOX_MAX_BATCH,
                mailbox->miss_router_weights + i * OFLO_MAILBOX_MAX_BATCH,
                M);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Deterministic 2-Pass Warp-Reduced Argmax (exact lowest-token_id tie-break)
//    Saves 993 KiB/tok logits D2H on Qwen4 (248,320 vocab) for greedy decode!
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) oflo_argmax_f32_pass1(
    const float* __restrict__ logits,
    float* __restrict__ block_vals,
    uint32_t* __restrict__ block_idxs,
    uint32_t n) {
    __shared__ float    s_val[8];
    __shared__ uint32_t s_idx[8];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t gid    = blockIdx.x * blockDim.x + tid;
    const uint32_t stride = gridDim.x * blockDim.x;

    float    best_v = -3.402823466e38f;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t i = gid; i < n; i += stride) {
        const float v = __ldg(logits + i);
        if (argmax_better(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    warp_argmax_reduce(best_v, best_i);
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0u) {
        const uint32_t nwarps = (blockDim.x + 31u) >> 5;
        float    wv = (lane < nwarps) ? s_val[lane] : -3.402823466e38f;
        uint32_t wi = (lane < nwarps) ? s_idx[lane] : 0xFFFFFFFFu;
        warp_argmax_reduce(wv, wi);
        if (lane == 0u) {
            block_vals[blockIdx.x] = wv;
            block_idxs[blockIdx.x] = wi;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) oflo_argmax_f32_pass2(
    const float* __restrict__ block_vals,
    const uint32_t* __restrict__ block_idxs,
    uint32_t num_blocks,
    uint32_t* __restrict__ out_idx,
    float* __restrict__ out_val) {
    if (blockIdx.x != 0u) return;

    __shared__ float    s_val[8];
    __shared__ uint32_t s_idx[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;

    float    best_v = -3.402823466e38f;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t i = tid; i < num_blocks; i += blockDim.x) {
        const float    v  = __ldg(block_vals + i);
        const uint32_t id = __ldg(block_idxs + i);
        if (argmax_better(v, id, best_v, best_i)) {
            best_v = v;
            best_i = id;
        }
    }

    warp_argmax_reduce(best_v, best_i);
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0u) {
        const uint32_t nwarps = (blockDim.x + 31u) >> 5;
        float    wv = (lane < nwarps) ? s_val[lane] : -3.402823466e38f;
        uint32_t wi = (lane < nwarps) ? s_idx[lane] : 0xFFFFFFFFu;
        warp_argmax_reduce(wv, wi);
        if (lane == 0u) {
            if (out_idx != nullptr) *out_idx = (wi == 0xFFFFFFFFu) ? 0u : wi;
            if (out_val != nullptr) *out_val = wv;
        }
    }
}

// Single-CTA convenience entry point (exact same tie-break semantics)
extern "C" __global__ void __launch_bounds__(256, 2) oflo_argmax_f32(
    const float* __restrict__ logits,
    uint32_t n,
    uint32_t* __restrict__ out_idx,
    float* __restrict__ out_val) {
    if (blockIdx.x != 0u) return;

    __shared__ float    s_val[8];
    __shared__ uint32_t s_idx[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;

    float    best_v = -3.402823466e38f;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t i = tid; i < n; i += blockDim.x) {
        const float v = __ldg(logits + i);
        if (argmax_better(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    warp_argmax_reduce(best_v, best_i);
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0u) {
        const uint32_t nwarps = (blockDim.x + 31u) >> 5;
        float    wv = (lane < nwarps) ? s_val[lane] : -3.402823466e38f;
        uint32_t wi = (lane < nwarps) ? s_idx[lane] : 0xFFFFFFFFu;
        warp_argmax_reduce(wv, wi);
        if (lane == 0u) {
            if (out_idx != nullptr) *out_idx = (wi == 0xFFFFFFFFu) ? 0u : wi;
            if (out_val != nullptr) *out_val = wv;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Universal Canonical-FP32 Absorbed MLA Decode & CSA2 Indexer (sm86..sm121a)
//    Provides sm100 (and any arch) with 0 missing MLA/CSA2 symbols without
//    cross-arch fatbin coupling.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512, 1) void oflo_mla_decode_common(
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
    const uint32_t  steps      = (sparse_indices != nullptr) ? active_kv_len : kv_len;

    __shared__ float s_warps[16];

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    const float q_r = (tid < kv_lora_rank) ? __ldg(q_n + tid) : 0.0f;
    const float qp_r = (tid < rope_dim) ? __ldg(q_p + tid) : 0.0f;

    for (uint32_t st = 0u; st < steps; ++st) {
        const uint32_t pos = (sparse_row != nullptr) ? __ldg(sparse_row + st) : st;
        if (pos >= kv_len) continue;

        float c_val = 0.0f;
        float dot   = 0.0f;
        if (tid < kv_lora_rank) {
            c_val = load_mla_cache_elem(ckv_cache, static_cast<size_t>(pos) * kv_lora_rank + tid, cache_is_f32);
            dot   = fmaf(q_r, c_val, dot);
        }
        if (tid < rope_dim) {
            const float kp_val = load_mla_cache_elem(kpe_cache, static_cast<size_t>(pos) * rope_dim + tid, cache_is_f32);
            dot = fmaf(qp_r, kp_val, dot);
        }

        const float score = block_reduce_sum_f32(dot, s_warps) * scale;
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
        float* out_row = out_latent + (static_cast<size_t>(qi) * n_head + h) * kv_lora_rank;
        out_row[tid] = o_acc * inv_l;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void oflo_csa2_indexer_score_common(
    const float* __restrict__ q_idx,
    const float* __restrict__ q_weights,
    const float* __restrict__ k_idx_cache,
    float*       __restrict__ scores_out,
    uint32_t                  q_len,
    uint32_t                  kv_len,
    uint32_t                  n_idx_heads,
    uint32_t                  idx_dim) {
    const uint32_t qi  = blockIdx.y;
    const uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= q_len || pos >= kv_len) return;

    const float* q_base = q_idx + static_cast<size_t>(qi) * n_idx_heads * idx_dim;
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
