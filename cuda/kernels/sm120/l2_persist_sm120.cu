// Oflo v8 Blackwell sm_120 L2 Persistence Sector Warmup & Streaming 4x-ILP D2D Copy
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict sm_120 / sm_121 purity).
// - Works alongside CU_ACCESS_PROPERTY_PERSISTING stream policy windows configured
//   in rust/oflo-cuda/src/allocator.rs to pin hot static tensors (norms, routers,
//   Hyper-Connections, shared experts) into Blackwell's 40 MiB L2 cache.
// - Touches EVERY 32-byte L2 sector (4 sectors per 128B line) with L1-bypassing
//   ld.global.cg so 100% of the pinned window lands in persisting L2 with zero L1 thrash.
// - Uses 4x-ILP streaming loads & stores (ld.global.cs.v4.u32 / st.global.cs.v4.u32) for
//   DeltaNet SSM snapshots so D2D copies saturate GDDR7 without evicting persisting L2.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"

#include <stdint.h>

using namespace oflo::ptx;

namespace {

// Cache-global (L2-allocating, L1-bypassing) 32-bit load for exact 32-byte L2 sector warming.
__device__ __forceinline__ uint32_t ldg_cg_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldg_cg_u8(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

// Cache-streaming (evict-first) 128-bit store so SSM snapshots never evict persisting L2 weights.
__device__ __forceinline__ void stg_cs_u128(void* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ uint32_t warm_span_l2_sectors(
    const uint8_t* __restrict__ ptr,
    uint64_t num_bytes) {
    // Warp-coalesced 32-byte L2 sector sweep:
    // Each warp covers 4096 bytes per iteration (4 passes x 32 lanes x 32B sector stride),
    // touching 100% of 32-byte L2 cache sectors with zero gaps and zero L1 pollution.
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint64_t warp_stride_bytes = total_warps << 12; // total_warps * 4096

    uint32_t fold = 0u;
    for (uint64_t warp_base = warp_id << 12; warp_base < num_bytes; warp_base += warp_stride_bytes) {
        #pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint64_t off = warp_base + (static_cast<uint64_t>(pass) << 10) + (static_cast<uint64_t>(lane) << 5);
            if (off + 4ULL <= num_bytes) {
                fold ^= ldg_cg_u32(ptr + off);
            } else if (off < num_bytes) {
                fold ^= ldg_cg_u8(ptr + off);
            }
        }
    }
    return fold;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. L2 Cache Full-Sector Warm-Touch Kernel (warms 100% of 32B L2 sectors)
//    Grid: (ceil(ceil(num_bytes / 128) / 256)), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_l2_warm_persist_sm120(
    const uint8_t* __restrict__ ptr,
    uint64_t num_bytes,
    uint32_t* __restrict__ sink_out) {
    if (ptr == nullptr || num_bytes == 0ULL) return;
    const uint32_t fold = warm_span_l2_sectors(ptr, num_bytes);
    // Prevent dead-code elimination without issuing global writes on normal data.
    if (fold == 0xDEADBEEFu && sink_out != nullptr) {
        *sink_out = fold;
    }
}

// ---------------------------------------------------------------------------
// 2. Multi-Region L2 Persistence Warmup Kernel (warms N hot static tensors in 1 launch)
//    Grid: (min(256, sm_count * 2)), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_l2_warm_multi_sm120(
    const uint64_t* __restrict__ ptrs,
    const uint64_t* __restrict__ sizes,
    uint32_t count,
    uint32_t* __restrict__ sink_out) {
    if (ptrs == nullptr || sizes == nullptr || count == 0u) return;
    uint32_t fold = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(ptrs[i]);
        const uint64_t sz = sizes[i];
        if (p != nullptr && sz > 0ULL) {
            fold ^= warm_span_l2_sectors(p, sz);
        }
    }
    if (fold == 0xDEADBEEFu && sink_out != nullptr) {
        *sink_out = fold;
    }
}

// ---------------------------------------------------------------------------
// 3. 4x-ILP Streaming 128-bit D2D Copy (for < 20 us DeltaNet SSM Snapshots)
//    Uses ld.global.cs.v4.u32 + st.global.cs.v4.u32 to saturate GDDR7 bandwidth
//    while preserving the 40 MiB persisting L2 weight partition.
//    Grid: (min(256, ceil(num_bytes / (16 * 256)))), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) oflo_d2d_copy_u128_sm120(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t num_bytes) {
    if (src == nullptr || dst == nullptr || num_bytes == 0ULL) return;

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15ULL) == 0ULL);

    if (aligned16 && num_bytes >= 16ULL) {
        const uint64_t vec_count = num_bytes >> 4;
        const uint64_t triple_stride = stride * 3ULL;
        const uint64_t quad_stride = stride << 2;
        const uint64_t stride_bytes = stride << 4;
        uint64_t i = tid;

        // 4x ILP-unrolled coalesced 128-bit streaming copy (64 B/thread/iter)
        if (vec_count > triple_stride) {
            const uint64_t quad_limit = vec_count - triple_stride;
#pragma unroll 1
            for (; i < quad_limit; i += quad_stride) {
                const uint8_t* s0 = src + (i << 4);
                uint8_t* d0 = dst + (i << 4);

                uint4 v0 = ldg_cs_u128(s0);
                uint4 v1 = ldg_cs_u128(s0 + stride_bytes);
                uint4 v2 = ldg_cs_u128(s0 + stride_bytes * 2ULL);
                uint4 v3 = ldg_cs_u128(s0 + stride_bytes * 3ULL);

                stg_cs_u128(d0, v0);
                stg_cs_u128(d0 + stride_bytes, v1);
                stg_cs_u128(d0 + stride_bytes * 2ULL, v2);
                stg_cs_u128(d0 + stride_bytes * 3ULL, v3);
            }
        }
#pragma unroll 1
        for (; i < vec_count; i += stride) {
            const uint64_t off = i << 4;
            stg_cs_u128(dst + off, ldg_cs_u128(src + off));
        }

        if (tid == 0ULL) {
            for (uint64_t b = vec_count << 4; b < num_bytes; ++b) {
                dst[b] = src[b];
            }
        }
        return;
    }

    // Safe byte fallback for unaligned buffers
    for (uint64_t b = tid; b < num_bytes; b += stride) {
        dst[b] = src[b];
    }
}
