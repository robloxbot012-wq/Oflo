// Oflo v8 Blackwell sm_120 L2 Persistence Warmup & Fast SSM Snapshot D2D Copy
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict sm_120 / sm_121 purity).
// - Works alongside CU_ACCESS_PROPERTY_PERSISTING stream policy windows configured
//   in rust/oflo-cuda/src/allocator.rs to pin hot static tensors (norms, routers,
//   Hyper-Connections, shared experts) into Blackwell's L2 cache.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"

#include <stdint.h>

using namespace oflo::ptx;

// ---------------------------------------------------------------------------
// 1. L2 Cache Warm-Touch Kernel (loads 128-byte cache lines into persisting L2)
//    Grid: (ceil(num_bytes / (128 * 256))), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_l2_warm_persist_sm120(
    const uint8_t* __restrict__ ptr,
    uint64_t num_bytes,
    uint32_t* __restrict__ sink_out) {
    const uint64_t line_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t byte_off = line_idx * 128ULL;
    if (byte_off + 16ULL > num_bytes) return;

    uint4 v = ldg_nc_u128(ptr + byte_off);
    // Prevent dead-code elimination without global write traffic
    uint32_t fold = v.x ^ v.y ^ v.z ^ v.w;
    if (fold == 0xDEADBEEFu && sink_out != nullptr) {
        *sink_out = fold;
    }
}

// ---------------------------------------------------------------------------
// 2. High-Bandwidth Vectorized 128-bit D2D Copy (for <20 us DeltaNet SSM Snapshots)
//    Grid: (min(256, ceil(num_bytes / (16 * 256)))), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_d2d_copy_u128_sm120(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t num_bytes) {
    const uint64_t vec_count = num_bytes >> 4;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vec_count; i += stride) {
        reinterpret_cast<uint4*>(dst)[i] = ldg_cs_u128(src + (i << 4));
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        for (uint64_t b = vec_count << 4; b < num_bytes; ++b) {
            dst[b] = src[b];
        }
    }
}
