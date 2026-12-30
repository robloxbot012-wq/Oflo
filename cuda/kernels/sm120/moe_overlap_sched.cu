// Oflo v8 Blackwell sm_120a / sm_121a Zero-PCIe-Bounce 3-Stream MoE Overlap Scheduler Kernels
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict sm_120a / sm_121a / compute_120 purity).
// - STACK:0 LOCAL:0 (zero register spills, zero dynamic stack indexing).
// - Designed for zero-PCIe-bounce 3-stream Blackwell overlap:
//     * Stream::SharedExpert (shared expert FFN + optional per-token gate)
//     * Stream::Compute      (GPU-resident hot routed experts + descriptor compaction)
//     * Stream::DmaH2D       (async cold-expert slab promotions) + Ryzen 7 9800X3D AVX-512
// - Fast zero-miss bypass (`miss_count == 0`): ZERO mailbox ack wait, ZERO nanosleep,
//   ZERO PCIe sysmem reads, ZERO DMA-staged GDDR7 reads.
// - Strict canonical ascending `expert_id` FP32 accumulation order (0 ULP deterministic,
//   zero floating-point atomic nondeterminism).
//
// Preserved C ABI symbols (resolved by rust/oflo-cuda/src/module.rs):
//   1. oflo_moe_filter_dma_staged_sm120
//   2. oflo_zero_f32_sm120
//
// Wave 3 additive Zero-PCIe-Bounce MoE overlap & permutation kernels:
//   3. oflo_moe_compact_hit_miss_sm120
//   4. oflo_moe_expand_masks_to_perm_sm120
//   5. oflo_moe_token_gather_f32_sm120
//   6. oflo_moe_token_gather_weighted_canonical_f32_sm120
//   7. oflo_moe_overlap_epilogue_sm120

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"

#include <stdint.h>

using namespace oflo::ptx;

// Bitflags for `flags` argument of `oflo_moe_token_gather_weighted_canonical_f32_sm120`
// and `oflo_moe_overlap_epilogue_sm120`:
//   bit 0 (0x1u): WAIT_ACK        - spin adaptively on mailbox->ack_seq >= expected_seq when miss_count > 0
//   bit 1 (0x2u): ACCUMULATE_OUT  - accumulate weighted gather onto existing out_f32 (multi-wave prefill)
//   bit 2 (0x4u): GATE_DMA_MASK   - skip reading dma_staged_f32 unless mailbox->dma_loaded_mask != 0
static constexpr uint32_t OFLO_OVERLAP_FLAG_WAIT_ACK       = 0x1u;
static constexpr uint32_t OFLO_OVERLAP_FLAG_ACCUMULATE_OUT = 0x2u;
static constexpr uint32_t OFLO_OVERLAP_FLAG_GATE_DMA_MASK  = 0x4u;

namespace {

static constexpr uint32_t OFLO_SCHED_MAX_EXPERTS = 512u;
static constexpr uint32_t OFLO_GATHER_TILE_K     = 32u;

__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* p) {
    return *reinterpret_cast<const volatile uint32_t*>(p);
}

__device__ __forceinline__ uint64_t ld_volatile_u64(const uint64_t* p) {
    return *reinterpret_cast<const volatile uint64_t*>(p);
}

__device__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL;
}

__device__ __forceinline__ void stg_cs_u128(void* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ float4 ldg_cs_f4(const float* ptr) {
    uint4 raw = ldg_cs_u128(ptr);
    float4 out;
    out.x = __uint_as_float(raw.x);
    out.y = __uint_as_float(raw.y);
    out.z = __uint_as_float(raw.z);
    out.w = __uint_as_float(raw.w);
    return out;
}

__device__ __forceinline__ float4 ldg_nc_f4(const float* ptr) {
    uint4 raw = ldg_nc_u128(ptr);
    float4 out;
    out.x = __uint_as_float(raw.x);
    out.y = __uint_as_float(raw.y);
    out.z = __uint_as_float(raw.z);
    out.w = __uint_as_float(raw.w);
    return out;
}

// Adaptive sub-microsecond spin on host->GPU ack_seq (cache line 41, offset 2624).
// Zero-delay fast path returns immediately without nanosleep when host finished while
// Stream::SharedExpert + Stream::Compute executed GPU-resident hot experts.
__device__ __forceinline__ void wait_ack_adaptive(
    const uint64_t* __restrict__ ack_ptr,
    uint64_t expected_seq,
    uint32_t max_spin_iters) {
    if (ld_acquire_sys_u64(ack_ptr) >= expected_seq) {
        return;
    }
    uint32_t iters = 0u;
    while (ld_acquire_sys_u64(ack_ptr) < expected_seq) {
        const uint32_t sleep_ns = (iters < 32u) ? 32u : ((iters < 128u) ? 64u : 128u);
        nanosleep_u32(sleep_ns);
        ++iters;
        if (max_spin_iters > 0u && iters >= max_spin_iters) {
            break;
        }
    }
}

// Copy M <= OFLO_MAILBOX_MAX_BATCH (8) router weights for one compacted expert descriptor.
// Uses 128-bit float4 vector copies when aligned and M >= 4; preserves exact M-element semantics.
__device__ __forceinline__ void copy_expert_router_weights(
    float* __restrict__ dst_row,
    const float* __restrict__ src_row,
    uint32_t M) {
    if (M == 8u && is_aligned_16(dst_row) && is_aligned_16(src_row)) {
        const float4* s4 = reinterpret_cast<const float4*>(src_row);
        float4* d4 = reinterpret_cast<float4*>(dst_row);
        d4[0] = s4[0];
        d4[1] = s4[1];
        return;
    }
    if (M == 4u && is_aligned_16(dst_row) && is_aligned_16(src_row)) {
        *reinterpret_cast<float4*>(dst_row) = *reinterpret_cast<const float4*>(src_row);
        return;
    }
    for (uint32_t t = 0u; t < M; ++t) {
        dst_row[t] = src_row[t];
    }
}

// CTA-wide exclusive prefix sum for up to 1024 threads (32 warps).
// `s_warp_totals` must have at least 33 uint32_t entries.
// Trailing __syncthreads() guarantees safe back-to-back reuse of `s_warp_totals`.
__device__ __forceinline__ uint32_t block_exclusive_scan_u32(
    uint32_t val,
    uint32_t* s_warp_totals,
    uint32_t* out_block_total) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5;
    const uint32_t active_mask = __activemask();

    uint32_t incl = val;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t n = __shfl_up_sync(active_mask, incl, off);
        if (lane >= off) {
            incl += n;
        }
    }

    if (lane == 31u || tid == (blockDim.x - 1u)) {
        s_warp_totals[warp_id] = incl;
    }
    __syncthreads();

    if (warp_id == 0u) {
        const uint32_t wv = (lane < num_warps) ? s_warp_totals[lane] : 0u;
        uint32_t wincl = wv;
        const uint32_t w0_mask = __activemask();
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1u) {
            const uint32_t n = __shfl_up_sync(w0_mask, wincl, off);
            if (lane >= off) {
                wincl += n;
            }
        }
        if (lane < num_warps) {
            s_warp_totals[lane] = wincl - wv;
        }
        if (lane == (num_warps - 1u)) {
            s_warp_totals[32u] = wincl;
        }
    }
    __syncthreads();

    const uint32_t warp_prefix = s_warp_totals[warp_id];
    const uint32_t total = s_warp_totals[32u];
    __syncthreads();

    *out_block_total = total;
    return (incl - val) + warp_prefix;
}

// Fused 4-channel CTA-wide exclusive prefix sum (2 barriers total instead of 12!).
// `s_warp_totals` must have at least 4 * 33 uint32_t entries.
__device__ __forceinline__ uint4 block_exclusive_scan_u32x4(
    uint4 val,
    uint32_t (*s_warp_totals)[33],
    uint4* out_block_total) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5;
    const uint32_t active_mask = __activemask();

    uint4 incl = val;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t nx = __shfl_up_sync(active_mask, incl.x, off);
        const uint32_t ny = __shfl_up_sync(active_mask, incl.y, off);
        const uint32_t nz = __shfl_up_sync(active_mask, incl.z, off);
        const uint32_t nw = __shfl_up_sync(active_mask, incl.w, off);
        if (lane >= off) {
            incl.x += nx;
            incl.y += ny;
            incl.z += nz;
            incl.w += nw;
        }
    }

    if (lane == 31u || tid == (blockDim.x - 1u)) {
        s_warp_totals[0][warp_id] = incl.x;
        s_warp_totals[1][warp_id] = incl.y;
        s_warp_totals[2][warp_id] = incl.z;
        s_warp_totals[3][warp_id] = incl.w;
    }
    __syncthreads();

    if (warp_id == 0u) {
        const uint4 wv = (lane < num_warps)
            ? make_uint4(
                s_warp_totals[0][lane],
                s_warp_totals[1][lane],
                s_warp_totals[2][lane],
                s_warp_totals[3][lane])
            : make_uint4(0u, 0u, 0u, 0u);
        uint4 wincl = wv;
        const uint32_t w0_mask = __activemask();
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1u) {
            const uint32_t nx = __shfl_up_sync(w0_mask, wincl.x, off);
            const uint32_t ny = __shfl_up_sync(w0_mask, wincl.y, off);
            const uint32_t nz = __shfl_up_sync(w0_mask, wincl.z, off);
            const uint32_t nw = __shfl_up_sync(w0_mask, wincl.w, off);
            if (lane >= off) {
                wincl.x += nx;
                wincl.y += ny;
                wincl.z += nz;
                wincl.w += nw;
            }
        }
        if (lane < num_warps) {
            s_warp_totals[0][lane] = wincl.x - wv.x;
            s_warp_totals[1][lane] = wincl.y - wv.y;
            s_warp_totals[2][lane] = wincl.z - wv.z;
            s_warp_totals[3][lane] = wincl.w - wv.w;
        }
        if (lane == (num_warps - 1u)) {
            s_warp_totals[0][32u] = wincl.x;
            s_warp_totals[1][32u] = wincl.y;
            s_warp_totals[2][32u] = wincl.z;
            s_warp_totals[3][32u] = wincl.w;
        }
    }
    __syncthreads();

    const uint4 wp = make_uint4(
        s_warp_totals[0][warp_id],
        s_warp_totals[1][warp_id],
        s_warp_totals[2][warp_id],
        s_warp_totals[3][warp_id]);
    const uint4 tot = make_uint4(
        s_warp_totals[0][32u],
        s_warp_totals[1][32u],
        s_warp_totals[2][32u],
        s_warp_totals[3][32u]);
    __syncthreads();

    *out_block_total = tot;
    return make_uint4(
        (incl.x - val.x) + wp.x,
        (incl.y - val.y) + wp.y,
        (incl.z - val.z) + wp.z,
        (incl.w - val.w) + wp.w);
}

// Resolve mailbox completion + CPU/DMA flags once per CTA (thread 0 -> __shared__ broadcast).
// Fast zero-miss bypass: when mailbox != nullptr && miss_count == 0, executes ZERO ack_seq
// acquire/spin, ZERO nanosleep, ZERO PCIe sysmem reads, and gates off dma_staged & cpu_partial.
__device__ __forceinline__ void resolve_mailbox_epilogue_state(
    const CudaMailboxControlBlock* __restrict__ mailbox,
    const float* __restrict__ dma_staged_f32,
    const float* __restrict__ cpu_partial_f32,
    uint64_t expected_seq,
    uint32_t flags,
    uint64_t* s_cpu_ptr_u64,
    uint32_t* s_has_cpu,
    uint32_t* s_has_dma) {
    if (threadIdx.x == 0u) {
        uint32_t has_cpu = 0u;
        uint32_t has_dma = 0u;
        uint64_t resolved_cpu = reinterpret_cast<uint64_t>(cpu_partial_f32);

        if (mailbox != nullptr) {
            const uint32_t miss_cnt = ld_volatile_u32(&mailbox->miss_count);
            if (miss_cnt > 0u) {
                if ((flags & OFLO_OVERLAP_FLAG_WAIT_ACK) != 0u && expected_seq > 0ULL) {
                    wait_ack_adaptive(&mailbox->ack_seq, expected_seq, 0u);
                } else if (expected_seq > 0ULL) {
                    // System-scope acquire guarantees this SM observes host writes after an
                    // earlier wait kernel on another SM.
                    (void)ld_acquire_sys_u64(&mailbox->ack_seq);
                }

                const uint64_t cpu_mask = ld_volatile_u64(&mailbox->cpu_computed_mask);
                if (cpu_mask != 0ULL) {
                    has_cpu = 1u;
                    if (resolved_cpu == 0ULL) {
                        resolved_cpu = ld_volatile_u64(&mailbox->cpu_partial_out_dev_ptr);
                    }
                }

                if (dma_staged_f32 != nullptr) {
                    const uint64_t dma_mask = ld_volatile_u64(&mailbox->dma_loaded_mask);
                    if (((flags & OFLO_OVERLAP_FLAG_GATE_DMA_MASK) == 0u) || dma_mask != 0ULL) {
                        has_dma = 1u;
                    }
                }
            }
            // Fast zero-miss bypass (`miss_cnt == 0u`): has_cpu = 0, has_dma = 0, zero wait!
        } else {
            if (resolved_cpu != 0ULL) {
                has_cpu = 1u;
            }
            if (dma_staged_f32 != nullptr) {
                has_dma = 1u;
            }
        }

        *s_cpu_ptr_u64 = resolved_cpu;
        *s_has_cpu = has_cpu;
        *s_has_dma = has_dma;
    }
    __syncthreads();
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Filter DMA-Staged Experts from Mailbox into a Compact Ascending Hit List
//    Preserves exact C ABI; supports BOTH legacy Grid:(1) Block:(1) (O(popc)
//    __ffsll bitscan) AND warp-parallel Grid:(1) Block:(32..64) (O(1) POPC rank).
//    Zero-miss fast bypass (`miss_count == 0`): zero ack_seq wait, zero nanosleep!
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_moe_filter_dma_staged_sm120(
    const CudaMailboxControlBlock* __restrict__ mailbox,
    uint32_t* __restrict__ dma_expert_ids,
    uint32_t* __restrict__ dma_slot_ids,
    uint32_t* __restrict__ dma_token_masks,
    float* __restrict__ dma_router_weights,
    uint32_t* __restrict__ dma_hit_count_out,
    uint64_t expected_seq) {
    if (blockIdx.x != 0u) return;

    // Fast legacy single-thread launch path (Block: (1)) — CTA-uniform branch.
    if (blockDim.x == 1u) {
        if (mailbox == nullptr) {
            if (dma_hit_count_out != nullptr) *dma_hit_count_out = 0u;
            return;
        }
        const uint32_t raw_miss_cnt = ld_volatile_u32(&mailbox->miss_count);
        if (raw_miss_cnt == 0u) {
            // Fast zero-miss bypass: zero mailbox wait, zero ack_seq poll!
            if (dma_hit_count_out != nullptr) *dma_hit_count_out = 0u;
            return;
        }

        if (expected_seq > 0ULL) {
            wait_ack_adaptive(&mailbox->ack_seq, expected_seq, 0u);
        }

        const uint32_t m_cnt = (raw_miss_cnt < OFLO_MAILBOX_MAX_MISSES)
            ? raw_miss_cnt
            : OFLO_MAILBOX_MAX_MISSES;
        const uint64_t valid_mask = (m_cnt >= 64u) ? ~0ULL : ((1ULL << m_cnt) - 1ULL);
        const uint64_t masked_dma = ld_volatile_u64(&mailbox->dma_loaded_mask) & valid_mask;
        const uint32_t out_cnt = static_cast<uint32_t>(__popcll(masked_dma));

        if (dma_hit_count_out != nullptr) {
            *dma_hit_count_out = out_cnt;
        }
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

    // Parallel warp/2-warp launch path (Block: (32..64)) — O(1) hardware POPC compaction.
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
                    ? raw_miss_cnt
                    : OFLO_MAILBOX_MAX_MISSES;
                const uint64_t valid_mask = (m_cnt >= 64u) ? ~0ULL : ((1ULL << m_cnt) - 1ULL);
                masked_dma = ld_volatile_u64(&mailbox->dma_loaded_mask) & valid_mask;
                out_cnt = static_cast<uint32_t>(__popcll(masked_dma));
                if (out_cnt > 0u) {
                    const uint32_t raw_M = ld_volatile_u32(&mailbox->batch_tokens);
                    M = (raw_M < OFLO_MAILBOX_MAX_BATCH) ? raw_M : OFLO_MAILBOX_MAX_BATCH;
                }
            }
        }

        if (dma_hit_count_out != nullptr) {
            *dma_hit_count_out = out_cnt;
        }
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
// 2. 4x-ILP Cache-Streaming Vectorized Float4 Zero Fill for Partial Accumulators
//    Uses st.global.cs.v4.u32 (evict-first) so zeroing scratch/partial buffers
//    saturates GDDR7 without polluting Blackwell's 40 MiB persisting L2 weights.
//    Grid: (min(256, ceil(total_floats / 1024))), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) oflo_zero_f32_sm120(
    float* __restrict__ buf,
    uint32_t total_floats) {
    if (buf == nullptr || total_floats == 0u) return;

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    if (is_aligned_16(buf) && total_floats >= 4u) {
        // Contiguous-block 4x-ILP streaming stores for large/capped-grid buffers,
        // and 1-float4/thread direct path when grid already covers vec_n.
        const uint32_t vec_n = total_floats >> 2;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        if (static_cast<size_t>(stride) >= static_cast<size_t>(vec_n)) {
            if (tid < vec_n) {
                stg_cs_u128(buf + (static_cast<size_t>(tid) << 2), zero4);
            }
        } else {
            const size_t cta_vecs = static_cast<size_t>(blockDim.x) << 2;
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
// 3. Device-Side Hit/Miss Work-Descriptor Compaction & Permutation CSR Builder
//    Partitions GPU-resident top-K assignments [M, top_k] against cache_dir[E]
//    (E <= 512) into compact, strictly ascending-expert_id VRAM-hit and cold-miss
//    work descriptors + permuted input-gather tables + per-token canonical
//    ascending-expert_id CSR gather tables — 100% on GPU (ZERO PCIe bounce!).
//    Sets *miss_expert_count_out = 0 on zero-miss layers to trigger bypass path.
//
//    Grid: (1), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 2) oflo_moe_compact_hit_miss_sm120(
    const uint32_t* __restrict__ topk_expert_ids,    // [M * top_k]
    const float* __restrict__ topk_weights,          // [M * top_k] (nullable -> 1.0f)
    const uint32_t* __restrict__ cache_dir,          // [E] VRAM slot or OFLO_CACHE_MISS_SENTINEL (nullable -> all miss)
    uint32_t* __restrict__ hit_expert_ids,           // [<= E] ascending expert_id (nullable)
    uint32_t* __restrict__ hit_slot_ids,             // [<= E] VRAM slot index (nullable)
    uint32_t* __restrict__ hit_row_offsets,          // [<= E + 1] CSR row offsets (nullable)
    uint32_t* __restrict__ hit_row_counts,           // [<= E] rows per hit expert (nullable)
    uint32_t* __restrict__ hit_gather_tokens,        // [<= M * top_k] permuted row -> token_idx (nullable)
    uint32_t* __restrict__ hit_expert_count_out,     // [1] (nullable)
    uint32_t* __restrict__ hit_total_rows_out,       // [1] (nullable)
    uint32_t* __restrict__ miss_expert_ids,          // [<= E] ascending expert_id (nullable)
    uint32_t* __restrict__ miss_row_offsets,         // [<= E + 1] CSR row offsets (nullable)
    uint32_t* __restrict__ miss_row_counts,          // [<= E] rows per miss expert (nullable)
    uint32_t* __restrict__ miss_gather_tokens,       // [<= M * top_k] permuted miss row -> token_idx (nullable)
    uint32_t* __restrict__ miss_expert_count_out,    // [1] 0 == zero-miss fast path! (nullable)
    uint32_t* __restrict__ miss_total_rows_out,      // [1] (nullable)
    uint32_t* __restrict__ tok_hit_offsets,          // [M + 1] per-token canonical CSR offsets (nullable)
    uint32_t* __restrict__ tok_hit_src_rows,         // [<= M * top_k] ascending-expert_id src row in hit_out (nullable)
    float* __restrict__ tok_hit_weights,             // [<= M * top_k] corresponding router weights (nullable)
    uint32_t batch_tokens,
    uint32_t n_experts,
    uint32_t top_k) {
    if (blockIdx.x != 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t E = (n_experts < OFLO_SCHED_MAX_EXPERTS) ? n_experts : OFLO_SCHED_MAX_EXPERTS;

    if (batch_tokens == 0u || E == 0u || top_k == 0u || topk_expert_ids == nullptr) {
        if (tid == 0u) {
            if (hit_expert_count_out != nullptr) *hit_expert_count_out = 0u;
            if (hit_total_rows_out != nullptr) *hit_total_rows_out = 0u;
            if (miss_expert_count_out != nullptr) *miss_expert_count_out = 0u;
            if (miss_total_rows_out != nullptr) *miss_total_rows_out = 0u;
            if (hit_row_offsets != nullptr) hit_row_offsets[0] = 0u;
            if (miss_row_offsets != nullptr) miss_row_offsets[0] = 0u;
        }
        if (tok_hit_offsets != nullptr) {
            for (uint32_t t = tid; t <= batch_tokens; t += blockDim.x) {
                tok_hit_offsets[t] = 0u;
            }
        }
        return;
    }

    __shared__ uint32_t s_count[OFLO_SCHED_MAX_EXPERTS];
    __shared__ uint32_t s_slot[OFLO_SCHED_MAX_EXPERTS];
    __shared__ uint32_t s_base[OFLO_SCHED_MAX_EXPERTS];
    __shared__ uint32_t s_cursor[OFLO_SCHED_MAX_EXPERTS];
    __shared__ uint32_t s_scan4[4][33];

    // Phase 1: Initialize SMEM histograms and cache directory mirror
    for (uint32_t e = tid; e < E; e += blockDim.x) {
        s_count[e] = 0u;
        s_slot[e] = (cache_dir != nullptr) ? cache_dir[e] : OFLO_CACHE_MISS_SENTINEL;
        s_base[e] = 0u;
        s_cursor[e] = 0u;
    }
    __syncthreads();

    // Phase 2: Coalesced SMEM histogram of active experts across [M * top_k]
    const uint32_t total_assigns = batch_tokens * top_k;
    for (uint32_t i = tid; i < total_assigns; i += blockDim.x) {
        const uint32_t e = topk_expert_ids[i];
        if (e < E) {
            atomicAdd(&s_count[e], 1u);
        }
    }
    __syncthreads();

    // Phase 3: Fused 4-channel parallel prefix scan over experts [0..E) emitting compact
    // strictly ascending-expert_id Hit and Miss work descriptors.
    uint32_t run_hit_exp = 0u;
    uint32_t run_hit_rows = 0u;
    uint32_t run_miss_exp = 0u;
    uint32_t run_miss_rows = 0u;

    for (uint32_t base_e = 0u; base_e < E; base_e += blockDim.x) {
        const uint32_t e = base_e + tid;
        const bool valid = (e < E);
        const uint32_t cnt = valid ? s_count[e] : 0u;
        const uint32_t slot = valid ? s_slot[e] : OFLO_CACHE_MISS_SENTINEL;
        const bool is_hit = (cnt > 0u) && (slot != OFLO_CACHE_MISS_SENTINEL);
        const bool is_miss = (cnt > 0u) && (slot == OFLO_CACHE_MISS_SENTINEL);

        uint4 blk_tot = make_uint4(0u, 0u, 0u, 0u);
        const uint4 offs = block_exclusive_scan_u32x4(
            make_uint4(is_hit ? 1u : 0u, is_hit ? cnt : 0u, is_miss ? 1u : 0u, is_miss ? cnt : 0u),
            s_scan4,
            &blk_tot);

        const uint32_t h_exp_off = run_hit_exp + offs.x;
        const uint32_t h_row_off = run_hit_rows + offs.y;
        const uint32_t m_exp_off = run_miss_exp + offs.z;
        const uint32_t m_row_off = run_miss_rows + offs.w;

        if (is_hit) {
            if (hit_expert_ids != nullptr)  hit_expert_ids[h_exp_off]  = e;
            if (hit_slot_ids != nullptr)    hit_slot_ids[h_exp_off]    = slot;
            if (hit_row_offsets != nullptr) hit_row_offsets[h_exp_off] = h_row_off;
            if (hit_row_counts != nullptr)  hit_row_counts[h_exp_off]  = cnt;
            s_base[e] = h_row_off;
        } else if (is_miss) {
            if (miss_expert_ids != nullptr)  miss_expert_ids[m_exp_off]  = e;
            if (miss_row_offsets != nullptr) miss_row_offsets[m_exp_off] = m_row_off;
            if (miss_row_counts != nullptr)  miss_row_counts[m_exp_off]  = cnt;
            s_base[e] = m_row_off;
        }

        run_hit_exp += blk_tot.x;
        run_hit_rows += blk_tot.y;
        run_miss_exp += blk_tot.z;
        run_miss_rows += blk_tot.w;
    }

    if (tid == 0u) {
        if (hit_expert_count_out != nullptr)  *hit_expert_count_out  = run_hit_exp;
        if (hit_total_rows_out != nullptr)    *hit_total_rows_out    = run_hit_rows;
        if (miss_expert_count_out != nullptr) *miss_expert_count_out = run_miss_exp;
        if (miss_total_rows_out != nullptr)   *miss_total_rows_out   = run_miss_rows;
        if (hit_row_offsets != nullptr)       hit_row_offsets[run_hit_exp]   = run_hit_rows;
        if (miss_row_offsets != nullptr)      miss_row_offsets[run_miss_exp] = run_miss_rows;
    }
    __syncthreads();

    // Phase 4: Build per-token CSR offsets `tok_hit_offsets[0..M]` (unbounded M, 0 extra SMEM)
    if (tok_hit_offsets != nullptr) {
        uint32_t run_tok_off = 0u;
        for (uint32_t base_t = 0u; base_t < batch_tokens; base_t += blockDim.x) {
            const uint32_t t = base_t + tid;
            uint32_t hc = 0u;
            if (t < batch_tokens) {
                const uint32_t row_base = t * top_k;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t e = topk_expert_ids[row_base + k];
                    if (e < E && s_slot[e] != OFLO_CACHE_MISS_SENTINEL) {
                        ++hc;
                    }
                }
            }
            uint32_t blk_hc = 0u;
            const uint32_t tok_off = run_tok_off + block_exclusive_scan_u32(hc, s_scan4[0], &blk_hc);
            if (t < batch_tokens) {
                tok_hit_offsets[t] = tok_off;
            }
            run_tok_off += blk_hc;
        }
        if (tid == 0u) {
            tok_hit_offsets[batch_tokens] = run_tok_off;
        }
        __syncthreads();
    }

    // Phase 5: Populate permuted gather maps + canonical ascending-expert_id per-token CSR
    const bool need_hit_gather = (hit_gather_tokens != nullptr);
    const bool need_miss_gather = (miss_gather_tokens != nullptr);
    const bool need_tok_csr = (tok_hit_offsets != nullptr) &&
                              (tok_hit_src_rows != nullptr || tok_hit_weights != nullptr);
    if (!need_hit_gather && !need_miss_gather && !need_tok_csr) {
        return;
    }

    for (uint32_t t = tid; t < batch_tokens; t += blockDim.x) {
        const uint32_t row_base = t * top_k;
        const uint32_t tok_off = need_tok_csr ? tok_hit_offsets[t] : 0u;

        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = topk_expert_ids[row_base + k];
            if (e >= E) continue;

            const bool is_hit = (s_slot[e] != OFLO_CACHE_MISS_SENTINEL);
            if (is_hit) {
                if (need_hit_gather || need_tok_csr) {
                    const uint32_t w_row = s_base[e] + atomicAdd(&s_cursor[e], 1u);
                    if (need_hit_gather) {
                        hit_gather_tokens[w_row] = t;
                    }
                    if (need_tok_csr) {
                        // Compute exact canonical ascending-expert_id rank among token t's hits
                        // without any local/stack arrays (strict STACK:0 LOCAL:0!).
                        uint32_t rank = 0u;
                        for (uint32_t j = 0u; j < top_k; ++j) {
                            const uint32_t ej = topk_expert_ids[row_base + j];
                            if ((ej < e || (ej == e && j < k)) && ej < E &&
                                s_slot[ej] != OFLO_CACHE_MISS_SENTINEL) {
                                ++rank;
                            }
                        }
                        if (tok_hit_src_rows != nullptr) {
                            tok_hit_src_rows[tok_off + rank] = w_row;
                        }
                        if (tok_hit_weights != nullptr) {
                            tok_hit_weights[tok_off + rank] =
                                (topk_weights != nullptr) ? topk_weights[row_base + k] : 1.0f;
                        }
                    }
                }
            } else if (need_miss_gather) {
                const uint32_t w_row = s_base[e] + atomicAdd(&s_cursor[e], 1u);
                miss_gather_tokens[w_row] = t;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Ultra-Fast 2-Warp Ballot+POPC Bitmask-to-Permutation Expander (M <= 8, H <= 64)
//    Bridges `oflo_moe_router_mailbox_f32` / `oflo_moe_filter_dma_staged_sm120`
//    bitmasks directly into permuted input-gather + canonical per-token CSR tables
//    with ZERO atomics, ZERO loops over H, and deterministic ascending order!
//
//    Grid: (1), Block: (64)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64, 4) oflo_moe_expand_masks_to_perm_sm120(
    const uint32_t* __restrict__ active_token_masks,   // [H] bitmask of tokens (bits 0..M-1)
    const float* __restrict__ active_router_weights,   // [H * OFLO_MAILBOX_MAX_BATCH] (nullable -> 1.0f)
    const uint32_t* __restrict__ active_count_ptr,     // [1] device count H (nullable -> uses max_active)
    uint32_t* __restrict__ exp_row_offsets,            // [H + 1] CSR row offsets (nullable)
    uint32_t* __restrict__ exp_row_counts,             // [H] rows per expert (nullable)
    uint32_t* __restrict__ gather_token_idx,           // [total_rows] permuted row -> token_idx (nullable)
    uint32_t* __restrict__ total_rows_out,             // [1] total permuted rows (nullable)
    uint32_t* __restrict__ tok_offsets,                // [M + 1] per-token canonical CSR offsets (nullable)
    uint32_t* __restrict__ tok_src_rows,               // [total_rows] ascending-expert_id src row (nullable)
    float* __restrict__ tok_weights,                   // [total_rows] corresponding router weights (nullable)
    uint32_t batch_tokens,                             // M (<= 8)
    uint32_t max_active) {                             // upper bound on H (<= 64)
    if (blockIdx.x != 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t M = (batch_tokens < OFLO_MAILBOX_MAX_BATCH) ? batch_tokens : OFLO_MAILBOX_MAX_BATCH;
    const uint32_t cap_H = (max_active < OFLO_MAILBOX_MAX_MISSES) ? max_active : OFLO_MAILBOX_MAX_MISSES;

    __shared__ uint32_t s_H;
    __shared__ uint32_t s_w0_total;
    __shared__ uint32_t s_w1_total;
    __shared__ uint32_t s_ballot[2];

    if (tid == 0u) {
        uint32_t H = (active_count_ptr != nullptr) ? ld_volatile_u32(active_count_ptr) : cap_H;
        if (H > cap_H) H = cap_H;
        if (active_token_masks == nullptr || M == 0u) H = 0u;
        s_H = H;
        s_w0_total = 0u;
        s_w1_total = 0u;
        s_ballot[0] = 0u;
        s_ballot[1] = 0u;
    }
    __syncthreads();

    const uint32_t H = s_H;
    if (H == 0u) {
        if (tid == 0u) {
            if (total_rows_out != nullptr) *total_rows_out = 0u;
            if (exp_row_offsets != nullptr) exp_row_offsets[0] = 0u;
        }
        if (tok_offsets != nullptr && tid <= M) {
            tok_offsets[tid] = 0u;
        }
        return;
    }

    const uint32_t batch_mask = (1u << M) - 1u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint32_t mask = 0u;
    uint32_t cnt = 0u;
    if (tid < H) {
        mask = active_token_masks[tid] & batch_mask;
        cnt = static_cast<uint32_t>(__popc(mask));
    }

    // 2-warp exclusive prefix sum over H <= 64 expert row counts
    uint32_t incl = cnt;
    if (warp_id < 2u) {
        const uint32_t active_mask = __activemask();
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1u) {
            const uint32_t n = __shfl_up_sync(active_mask, incl, off);
            if (lane >= off) {
                incl += n;
            }
        }
        if (lane == 31u || tid == (blockDim.x - 1u)) {
            if (warp_id == 0u) {
                s_w0_total = incl;
            } else {
                s_w1_total = incl;
            }
        }
    }
    __syncthreads();

    const uint32_t w0_tot = s_w0_total;
    const uint32_t total_rows = w0_tot + s_w1_total;
    const uint32_t exp_row_off = (incl - cnt) + ((warp_id == 1u) ? w0_tot : 0u);

    if (tid < H) {
        if (exp_row_offsets != nullptr) exp_row_offsets[tid] = exp_row_off;
        if (exp_row_counts != nullptr)  exp_row_counts[tid]  = cnt;
        if (gather_token_idx != nullptr) {
            uint32_t rem = mask;
            uint32_t local_i = 0u;
            while (rem != 0u) {
                const uint32_t t = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                rem &= (rem - 1u);
                gather_token_idx[exp_row_off + local_i] = t;
                ++local_i;
            }
        }
    }
    if (tid == 0u) {
        if (exp_row_offsets != nullptr) exp_row_offsets[H] = total_rows;
        if (total_rows_out != nullptr)  *total_rows_out = total_rows;
    }

    // Build canonical ascending-expert_id per-token CSR via warp ballot + POPC (M <= 8)
    const bool need_csr = (tok_offsets != nullptr) || (tok_src_rows != nullptr) || (tok_weights != nullptr);
    if (!need_csr) return;

    uint32_t running_tok_off = 0u;
    for (uint32_t t = 0u; t < M; ++t) {
        const bool sel = (tid < H) && (((mask >> t) & 1u) != 0u);
        if (warp_id < 2u) {
            const uint32_t b = __ballot_sync(__activemask(), sel);
            if (lane == 0u) {
                s_ballot[warp_id] = b;
            }
        }
        __syncthreads();

        const uint32_t m_lo = s_ballot[0];
        const uint32_t m_hi = s_ballot[1];
        const uint32_t cnt_lo = static_cast<uint32_t>(__popc(m_lo));
        const uint32_t tok_cnt = cnt_lo + static_cast<uint32_t>(__popc(m_hi));

        if (tid == 0u && tok_offsets != nullptr) {
            tok_offsets[t] = running_tok_off;
        }
        if (sel) {
            const uint32_t lower_lane_mask = (1u << lane) - 1u;
            const uint32_t rank = (warp_id == 0u)
                ? static_cast<uint32_t>(__popc(m_lo & lower_lane_mask))
                : (cnt_lo + static_cast<uint32_t>(__popc(m_hi & lower_lane_mask)));
            const uint32_t local_in_exp = static_cast<uint32_t>(__popc(mask & ((1u << t) - 1u)));
            if (tok_src_rows != nullptr) {
                tok_src_rows[running_tok_off + rank] = exp_row_off + local_in_exp;
            }
            if (tok_weights != nullptr) {
                tok_weights[running_tok_off + rank] = (active_router_weights != nullptr)
                    ? active_router_weights[tid * OFLO_MAILBOX_MAX_BATCH + t]
                    : 1.0f;
            }
        }

        running_tok_off += tok_cnt;
        __syncthreads();
    }

    if (tid == 0u && tok_offsets != nullptr) {
        tok_offsets[M] = running_tok_off;
    }
}

// ---------------------------------------------------------------------------
// 5. Zero-PCIe-Bounce Vectorized Float4 Token-Permutation Input Gather
//    Gathers x_permuted[r, d] = x_in[gather_token_idx[r], d] entirely in GDDR7
//    using read-only ld.global.nc.v4.u32 (maximizing L1/L2 reuse across top-K
//    copies of each token) + 2x-ILP coalesced float4 stores.
//    Supports CUDA Graph indirect `num_rows_ptr` (exits immediately when 0).
//
//    Grid: (1 or ceil(hidden_dim / 1024), min(max_rows, 65535)), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) oflo_moe_token_gather_f32_sm120(
    const float* __restrict__ x_in,
    const uint32_t* __restrict__ gather_token_idx,
    const uint32_t* __restrict__ num_rows_ptr,
    float* __restrict__ x_permuted,
    uint32_t max_rows,
    uint32_t hidden_dim) {
    if (x_in == nullptr || gather_token_idx == nullptr || x_permuted == nullptr || hidden_dim == 0u) {
        return;
    }

    uint32_t actual_rows = max_rows;
    if (num_rows_ptr != nullptr) {
        const uint32_t dev_rows = ld_volatile_u32(num_rows_ptr);
        if (dev_rows < actual_rows) actual_rows = dev_rows;
    }
    if (actual_rows == 0u) return;

    const uint32_t col_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t col_stride = gridDim.x * blockDim.x;
    const bool aligned_vec = ((hidden_dim & 3u) == 0u) && is_aligned_16(x_in) && is_aligned_16(x_permuted);

    if (aligned_vec) {
        const uint32_t vec_dim = hidden_dim >> 2;
        const uint32_t dbl_stride = col_stride << 1;

        for (uint32_t r = blockIdx.y; r < actual_rows; r += gridDim.y) {
            const uint32_t src_tok = gather_token_idx[r];
            const float* src_row = x_in + static_cast<size_t>(src_tok) * hidden_dim;
            float4* dst_row4 = reinterpret_cast<float4*>(x_permuted + static_cast<size_t>(r) * hidden_dim);

            uint32_t v = col_tid;
            if (vec_dim > col_stride) {
                const uint32_t pair_limit = vec_dim - col_stride;
                #pragma unroll 1
                for (; v < pair_limit; v += dbl_stride) {
                    const float4 a = ldg_nc_f4(src_row + (static_cast<size_t>(v) << 2));
                    const float4 b = ldg_nc_f4(src_row + (static_cast<size_t>(v + col_stride) << 2));
                    dst_row4[v] = a;
                    dst_row4[v + col_stride] = b;
                }
            }
            #pragma unroll 1
            for (; v < vec_dim; v += col_stride) {
                dst_row4[v] = ldg_nc_f4(src_row + (static_cast<size_t>(v) << 2));
            }
        }
        return;
    }

    for (uint32_t r = blockIdx.y; r < actual_rows; r += gridDim.y) {
        const uint32_t src_tok = gather_token_idx[r];
        const float* src_row = x_in + static_cast<size_t>(src_tok) * hidden_dim;
        float* dst_row = x_permuted + static_cast<size_t>(r) * hidden_dim;
        for (uint32_t d = col_tid; d < hidden_dim; d += col_stride) {
            dst_row[d] = src_row[d];
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Zero-PCIe-Bounce Vectorized Float4 Weighted Canonical-Order FP32 Token
//    Output Gather + Zero-Miss Bypass + Optional 3-Stream Overlap Epilogue
//
//    For each token t in [0..batch_tokens) and hidden vector d4:
//      routed = (accum_out ? out_f32[t, d4] : 0)
//             + sum_{k = tok_offsets[t]..tok_offsets[t+1)-1}
//                   tok_weights[k] * expert_out_f32[tok_src_rows[k], d4]
//               (strictly ascending expert_id FP32 fmaf order, 0 ULP deterministic!)
//             + (dma_staged_f32[t, d4] if active)
//             + (cpu_partial_f32[t, d4] if cpu_computed_mask != 0)
//      base   = (residual_f32[t, d4] if non-null)
//             + (shared_gate_f32[t] * shared_f32[t, d4] if shared_f32 non-null)
//      out_f32[t, d4] = base + routed
//
//    Fast zero-miss bypass (`mailbox != nullptr && mailbox->miss_count == 0`):
//      ZERO ack_seq wait, ZERO nanosleep, ZERO PCIe sysmem read, ZERO dma_staged read!
//
//    Grid: (1 or ceil(hidden_dim / 1024), min(batch_tokens, 65535)), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4)
oflo_moe_token_gather_weighted_canonical_f32_sm120(
    const float* __restrict__ expert_out_f32,
    const uint32_t* __restrict__ tok_offsets,
    const uint32_t* __restrict__ tok_src_rows,
    const float* __restrict__ tok_weights,
    const CudaMailboxControlBlock* __restrict__ mailbox,
    const float* __restrict__ dma_staged_f32,
    const float* __restrict__ cpu_partial_f32,
    const float* __restrict__ shared_f32,
    const float* __restrict__ shared_gate_f32,
    const float* __restrict__ residual_f32,
    float* __restrict__ out_f32,
    uint32_t batch_tokens,
    uint32_t hidden_dim,
    uint64_t expected_seq,
    uint32_t flags) {
    if (out_f32 == nullptr || batch_tokens == 0u || hidden_dim == 0u) return;

    __shared__ uint64_t s_cpu_ptr_u64;
    __shared__ uint32_t s_has_cpu;
    __shared__ uint32_t s_has_dma;
    __shared__ uint32_t s_tok_start;
    __shared__ uint32_t s_tok_cnt;
    __shared__ float    s_sh_gate;
    __shared__ uint32_t s_rows[OFLO_GATHER_TILE_K];
    __shared__ float    s_weights[OFLO_GATHER_TILE_K];

    resolve_mailbox_epilogue_state(
        mailbox,
        dma_staged_f32,
        cpu_partial_f32,
        expected_seq,
        flags,
        &s_cpu_ptr_u64,
        &s_has_cpu,
        &s_has_dma);

    const bool has_cpu = (s_has_cpu != 0u) && (s_cpu_ptr_u64 != 0ULL);
    const float* cpu_ptr = has_cpu ? reinterpret_cast<const float*>(s_cpu_ptr_u64) : nullptr;
    const float* dma_ptr = (s_has_dma != 0u) ? dma_staged_f32 : nullptr;
    const bool has_gather = (expert_out_f32 != nullptr) && (tok_offsets != nullptr) && (tok_src_rows != nullptr);
    const bool accum_out = (flags & OFLO_OVERLAP_FLAG_ACCUMULATE_OUT) != 0u;
    const bool has_sh_gate = (shared_f32 != nullptr) && (shared_gate_f32 != nullptr);

    const bool vec_ok =
        ((hidden_dim & 3u) == 0u) &&
        is_aligned_16(out_f32) &&
        (expert_out_f32 == nullptr || is_aligned_16(expert_out_f32)) &&
        (dma_ptr == nullptr || is_aligned_16(dma_ptr)) &&
        (cpu_ptr == nullptr || is_aligned_16(cpu_ptr)) &&
        (shared_f32 == nullptr || is_aligned_16(shared_f32)) &&
        (residual_f32 == nullptr || is_aligned_16(residual_f32));

    const uint32_t col_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t col_stride = gridDim.x * blockDim.x;
    const uint32_t vec_dim = hidden_dim >> 2;

    for (uint32_t t = blockIdx.y; t < batch_tokens; t += gridDim.y) {
        if (threadIdx.x == 0u) {
            uint32_t st = 0u;
            uint32_t cnt = 0u;
            if (has_gather) {
                st = tok_offsets[t];
                const uint32_t en = tok_offsets[t + 1u];
                cnt = (en > st) ? (en - st) : 0u;
            }
            s_tok_start = st;
            s_tok_cnt = cnt;
            s_sh_gate = has_sh_gate ? shared_gate_f32[t] : 1.0f;
        }
        __syncthreads();

        const uint32_t tok_start = s_tok_start;
        const uint32_t tok_cnt = s_tok_cnt;
        const float sh_gate = s_sh_gate;
        const size_t tok_elem_off = static_cast<size_t>(t) * hidden_dim;
        const uint32_t num_tiles = (tok_cnt == 0u)
            ? 1u
            : ((tok_cnt + OFLO_GATHER_TILE_K - 1u) / OFLO_GATHER_TILE_K);

        for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
            const uint32_t tile_base = tile * OFLO_GATHER_TILE_K;
            const uint32_t rem = (tok_cnt > tile_base) ? (tok_cnt - tile_base) : 0u;
            const uint32_t tile_cnt = (rem < OFLO_GATHER_TILE_K) ? rem : OFLO_GATHER_TILE_K;

            if (threadIdx.x < tile_cnt) {
                const uint32_t idx = tok_start + tile_base + threadIdx.x;
                s_rows[threadIdx.x] = tok_src_rows[idx];
                s_weights[threadIdx.x] = (tok_weights != nullptr) ? tok_weights[idx] : 1.0f;
            }
            __syncthreads();

            const bool is_first_tile = (tile == 0u);
            const bool is_last_tile = (tile + 1u == num_tiles);
            const bool load_existing = (!is_first_tile) || accum_out;

            if (vec_ok) {
                float4* out4 = reinterpret_cast<float4*>(out_f32 + tok_elem_off);
                const float4* dma4 = (dma_ptr != nullptr) ? reinterpret_cast<const float4*>(dma_ptr + tok_elem_off) : nullptr;
                const float4* sh4  = (shared_f32 != nullptr) ? reinterpret_cast<const float4*>(shared_f32 + tok_elem_off) : nullptr;
                const float4* res4 = (residual_f32 != nullptr) ? reinterpret_cast<const float4*>(residual_f32 + tok_elem_off) : nullptr;

                for (uint32_t v = col_tid; v < vec_dim; v += col_stride) {
                    float4 acc = load_existing ? out4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                    // 2x-ILP memory-level parallelism with strict canonical left-to-right
                    // FP32 fmaf order (k before k+1 => 0 ULP identical to scalar!).
                    uint32_t k = 0u;
                    #pragma unroll 1
                    for (; k + 1u < tile_cnt; k += 2u) {
                        const float w0 = s_weights[k];
                        const float w1 = s_weights[k + 1u];
                        const size_t col_off = static_cast<size_t>(v) << 2;
                        // Evict-first streaming loads: each permuted expert row is read ONCE,
                        // preserving Blackwell's 40 MiB persisting L2 weight partition.
                        const float4 ev0 = ldg_cs_f4(
                            expert_out_f32 + static_cast<size_t>(s_rows[k]) * hidden_dim + col_off);
                        const float4 ev1 = ldg_cs_f4(
                            expert_out_f32 + static_cast<size_t>(s_rows[k + 1u]) * hidden_dim + col_off);
                        acc.x = fmaf(w0, ev0.x, acc.x);
                        acc.y = fmaf(w0, ev0.y, acc.y);
                        acc.z = fmaf(w0, ev0.z, acc.z);
                        acc.w = fmaf(w0, ev0.w, acc.w);
                        acc.x = fmaf(w1, ev1.x, acc.x);
                        acc.y = fmaf(w1, ev1.y, acc.y);
                        acc.z = fmaf(w1, ev1.z, acc.z);
                        acc.w = fmaf(w1, ev1.w, acc.w);
                    }
                    if (k < tile_cnt) {
                        const float w = s_weights[k];
                        const float4 ev = ldg_cs_f4(
                            expert_out_f32 + static_cast<size_t>(s_rows[k]) * hidden_dim + (static_cast<size_t>(v) << 2));
                        acc.x = fmaf(w, ev.x, acc.x);
                        acc.y = fmaf(w, ev.y, acc.y);
                        acc.z = fmaf(w, ev.z, acc.z);
                        acc.w = fmaf(w, ev.w, acc.w);
                    }

                    if (is_last_tile) {
                        if (dma4 != nullptr) {
                            const float4 d = dma4[v];
                            acc.x += d.x;
                            acc.y += d.y;
                            acc.z += d.z;
                            acc.w += d.w;
                        }
                        if (cpu_ptr != nullptr) {
                            // 128-bit streaming read cuts PCIe sysmem TLPs by 4x without L1 thrash.
                            const float4 c = ldg_cs_f4(cpu_ptr + tok_elem_off + (static_cast<size_t>(v) << 2));
                            acc.x += c.x;
                            acc.y += c.y;
                            acc.z += c.z;
                            acc.w += c.w;
                        }
                        if (res4 != nullptr || sh4 != nullptr) {
                            float4 base = (res4 != nullptr) ? res4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (sh4 != nullptr) {
                                const float4 s = sh4[v];
                                if (has_sh_gate) {
                                    base.x = fmaf(sh_gate, s.x, base.x);
                                    base.y = fmaf(sh_gate, s.y, base.y);
                                    base.z = fmaf(sh_gate, s.z, base.z);
                                    base.w = fmaf(sh_gate, s.w, base.w);
                                } else {
                                    base.x += s.x;
                                    base.y += s.y;
                                    base.z += s.z;
                                    base.w += s.w;
                                }
                            }
                            acc.x = base.x + acc.x;
                            acc.y = base.y + acc.y;
                            acc.z = base.z + acc.z;
                            acc.w = base.w + acc.w;
                        }
                    }

                    out4[v] = acc;
                }
            } else {
                float* out_row = out_f32 + tok_elem_off;
                const float* dma_row = (dma_ptr != nullptr) ? (dma_ptr + tok_elem_off) : nullptr;
                const float* cpu_row = (cpu_ptr != nullptr) ? (cpu_ptr + tok_elem_off) : nullptr;
                const float* sh_row  = (shared_f32 != nullptr) ? (shared_f32 + tok_elem_off) : nullptr;
                const float* res_row = (residual_f32 != nullptr) ? (residual_f32 + tok_elem_off) : nullptr;

                for (uint32_t d = col_tid; d < hidden_dim; d += col_stride) {
                    float acc = load_existing ? out_row[d] : 0.0f;

                    for (uint32_t k = 0u; k < tile_cnt; ++k) {
                        const float w = s_weights[k];
                        const float ev = expert_out_f32[static_cast<size_t>(s_rows[k]) * hidden_dim + d];
                        acc = fmaf(w, ev, acc);
                    }

                    if (is_last_tile) {
                        if (dma_row != nullptr) acc += dma_row[d];
                        if (cpu_row != nullptr) acc += cpu_row[d];
                        if (res_row != nullptr || sh_row != nullptr) {
                            float base = (res_row != nullptr) ? res_row[d] : 0.0f;
                            if (sh_row != nullptr) {
                                const float s = sh_row[d];
                                base = has_sh_gate ? fmaf(sh_gate, s, base) : (base + s);
                            }
                            acc = base + acc;
                        }
                    }

                    out_row[d] = acc;
                }
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Zero-Miss-Bypass 3-Stream Decode Overlap Epilogue Merge (Vectorized Float4)
//    Single-launch epilogue merging:
//      Stream::Compute      (`gpu_hot_f32`)
//      Stream::DmaH2D       (`dma_staged_f32`, skipped when miss_count==0 or dma_loaded_mask==0)
//      Ryzen 7 9800X3D CPU  (`cpu_partial_f32`, skipped when miss_count==0 or cpu_computed_mask==0)
//      Stream::SharedExpert (`shared_f32` * optional per-token `shared_gate_f32`)
//      Residual stream      (`residual_f32`)
//    into `out_f32` in exact canonical FP32 order (0 ULP identical to scalar!).
//
//    Grid: (ceil(hidden_dim / 1024), batch_tokens) OR (ceil(total_elems / 1024), 1), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) oflo_moe_overlap_epilogue_sm120(
    const CudaMailboxControlBlock* __restrict__ mailbox,
    const float* __restrict__ residual_f32,
    const float* __restrict__ gpu_hot_f32,
    const float* __restrict__ dma_staged_f32,
    const float* __restrict__ shared_f32,
    const float* __restrict__ shared_gate_f32,
    const float* __restrict__ cpu_partial_f32,
    float* __restrict__ out_f32,
    uint32_t batch_tokens,
    uint32_t hidden_dim,
    uint64_t expected_seq,
    uint32_t flags) {
    if (out_f32 == nullptr || batch_tokens == 0u || hidden_dim == 0u) return;

    __shared__ uint64_t s_cpu_ptr_u64;
    __shared__ uint32_t s_has_cpu;
    __shared__ uint32_t s_has_dma;

    resolve_mailbox_epilogue_state(
        mailbox,
        dma_staged_f32,
        cpu_partial_f32,
        expected_seq,
        flags,
        &s_cpu_ptr_u64,
        &s_has_cpu,
        &s_has_dma);

    const bool has_cpu = (s_has_cpu != 0u) && (s_cpu_ptr_u64 != 0ULL);
    const float* cpu_ptr = has_cpu ? reinterpret_cast<const float*>(s_cpu_ptr_u64) : nullptr;
    const float* dma_ptr = (s_has_dma != 0u) ? dma_staged_f32 : nullptr;
    const bool has_sh_gate = (shared_f32 != nullptr) && (shared_gate_f32 != nullptr);

    const bool aligned16 =
        is_aligned_16(out_f32) &&
        (residual_f32 == nullptr || is_aligned_16(residual_f32)) &&
        (gpu_hot_f32 == nullptr || is_aligned_16(gpu_hot_f32)) &&
        (dma_ptr == nullptr || is_aligned_16(dma_ptr)) &&
        (shared_f32 == nullptr || is_aligned_16(shared_f32)) &&
        (cpu_ptr == nullptr || is_aligned_16(cpu_ptr));

    // Fast flattened 1D float4 path when no per-token shared gate and 1D launch
    if (!has_sh_gate && gridDim.y == 1u && aligned16) {
        const uint32_t total_elems = batch_tokens * hidden_dim;
        const uint32_t vec_n = total_elems >> 2;
        const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t stride = gridDim.x * blockDim.x;

        float4* out4 = reinterpret_cast<float4*>(out_f32);
        const float4* res4 = reinterpret_cast<const float4*>(residual_f32);
        const float4* hot4 = reinterpret_cast<const float4*>(gpu_hot_f32);
        const float4* dma4 = reinterpret_cast<const float4*>(dma_ptr);
        const float4* sh4  = reinterpret_cast<const float4*>(shared_f32);

        for (uint32_t v = tid; v < vec_n; v += stride) {
            float4 routed = (hot4 != nullptr) ? hot4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (dma4 != nullptr) {
                const float4 d = dma4[v];
                routed.x += d.x;
                routed.y += d.y;
                routed.z += d.z;
                routed.w += d.w;
            }
            if (cpu_ptr != nullptr) {
                const float4 c = ldg_cs_f4(cpu_ptr + (static_cast<size_t>(v) << 2));
                routed.x += c.x;
                routed.y += c.y;
                routed.z += c.z;
                routed.w += c.w;
            }

            if (res4 != nullptr || sh4 != nullptr) {
                float4 base = (res4 != nullptr) ? res4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (sh4 != nullptr) {
                    const float4 s = sh4[v];
                    base.x += s.x;
                    base.y += s.y;
                    base.z += s.z;
                    base.w += s.w;
                }
                routed.x = base.x + routed.x;
                routed.y = base.y + routed.y;
                routed.z = base.z + routed.z;
                routed.w = base.w + routed.w;
            }
            out4[v] = routed;
        }

        const uint32_t tail_start = vec_n << 2;
        for (uint32_t idx = tail_start + tid; idx < total_elems; idx += stride) {
            float routed = (gpu_hot_f32 != nullptr) ? gpu_hot_f32[idx] : 0.0f;
            if (dma_ptr != nullptr) routed += dma_ptr[idx];
            if (cpu_ptr != nullptr) routed += cpu_ptr[idx];
            if (residual_f32 != nullptr || shared_f32 != nullptr) {
                float base = (residual_f32 != nullptr) ? residual_f32[idx] : 0.0f;
                if (shared_f32 != nullptr) base += shared_f32[idx];
                routed = base + routed;
            }
            out_f32[idx] = routed;
        }
        return;
    }

    // Per-token 2D vectorized float4 path (supports per-token `shared_gate_f32[t]`)
    const uint32_t col_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t col_stride = gridDim.x * blockDim.x;
    const bool row_vec_ok = aligned16 && ((hidden_dim & 3u) == 0u);
    const uint32_t vec_dim = hidden_dim >> 2;

    for (uint32_t t = blockIdx.y; t < batch_tokens; t += gridDim.y) {
        const float sh_gate = has_sh_gate ? shared_gate_f32[t] : 1.0f;
        const size_t tok_off = static_cast<size_t>(t) * hidden_dim;

        if (row_vec_ok) {
            float4* out4 = reinterpret_cast<float4*>(out_f32 + tok_off);
            const float4* res4 = (residual_f32 != nullptr) ? reinterpret_cast<const float4*>(residual_f32 + tok_off) : nullptr;
            const float4* hot4 = (gpu_hot_f32 != nullptr) ? reinterpret_cast<const float4*>(gpu_hot_f32 + tok_off) : nullptr;
            const float4* dma4 = (dma_ptr != nullptr) ? reinterpret_cast<const float4*>(dma_ptr + tok_off) : nullptr;
            const float4* sh4  = (shared_f32 != nullptr) ? reinterpret_cast<const float4*>(shared_f32 + tok_off) : nullptr;

            for (uint32_t v = col_tid; v < vec_dim; v += col_stride) {
                float4 routed = (hot4 != nullptr) ? hot4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (dma4 != nullptr) {
                    const float4 d = dma4[v];
                    routed.x += d.x;
                    routed.y += d.y;
                    routed.z += d.z;
                    routed.w += d.w;
                }
                if (cpu_ptr != nullptr) {
                    const float4 c = ldg_cs_f4(cpu_ptr + tok_off + (static_cast<size_t>(v) << 2));
                    routed.x += c.x;
                    routed.y += c.y;
                    routed.z += c.z;
                    routed.w += c.w;
                }

                if (res4 != nullptr || sh4 != nullptr) {
                    float4 base = (res4 != nullptr) ? res4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (sh4 != nullptr) {
                        const float4 s = sh4[v];
                        if (has_sh_gate) {
                            base.x = fmaf(sh_gate, s.x, base.x);
                            base.y = fmaf(sh_gate, s.y, base.y);
                            base.z = fmaf(sh_gate, s.z, base.z);
                            base.w = fmaf(sh_gate, s.w, base.w);
                        } else {
                            base.x += s.x;
                            base.y += s.y;
                            base.z += s.z;
                            base.w += s.w;
                        }
                    }
                    routed.x = base.x + routed.x;
                    routed.y = base.y + routed.y;
                    routed.z = base.z + routed.z;
                    routed.w = base.w + routed.w;
                }
                out4[v] = routed;
            }
        } else {
            float* out_row = out_f32 + tok_off;
            const float* res_row = (residual_f32 != nullptr) ? (residual_f32 + tok_off) : nullptr;
            const float* hot_row = (gpu_hot_f32 != nullptr) ? (gpu_hot_f32 + tok_off) : nullptr;
            const float* dma_row = (dma_ptr != nullptr) ? (dma_ptr + tok_off) : nullptr;
            const float* sh_row  = (shared_f32 != nullptr) ? (shared_f32 + tok_off) : nullptr;
            const float* cpu_row = (cpu_ptr != nullptr) ? (cpu_ptr + tok_off) : nullptr;

            for (uint32_t d = col_tid; d < hidden_dim; d += col_stride) {
                float routed = (hot_row != nullptr) ? hot_row[d] : 0.0f;
                if (dma_row != nullptr) routed += dma_row[d];
                if (cpu_row != nullptr) routed += cpu_row[d];
                if (res_row != nullptr || sh_row != nullptr) {
                    float base = (res_row != nullptr) ? res_row[d] : 0.0f;
                    if (sh_row != nullptr) {
                        const float s = sh_row[d];
                        base = has_sh_gate ? fmaf(sh_gate, s, base) : (base + s);
                    }
                    routed = base + routed;
                }
                out_row[d] = routed;
            }
        }
    }
}
