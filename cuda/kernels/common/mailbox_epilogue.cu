// Oflo v8 Common Kernel: Low-Latency Cached Mailbox Signaling & Vectorized Canonical FP32 Epilogue
//
// Invariants:
// - Spins on cached CU_MEMHOSTALLOC_DEVICEMAP CudaMailboxControlBlock::ack_seq
//   with ld.acquire.sys.global.u64 (zero-delay fast path + adaptive 32ns/64ns/128ns nanosleep)
//   ONLY when miss_count > 0.
// - Cacheline-isolated req_seq (offset 0) and ack_seq (offset 2624) avoid host<->GPU false sharing.
// - Single-thread control-block read + __shared__ broadcast eliminates 255/256 redundant PCIe
//   sysmem reads per CTA; 128-bit float4 loads/stores cut PCIe & GDDR7 epilogue traffic by 4x.
// - Deterministically merges gpu_hot_f32 + dma_staged_f32 + cpu_partial_f32 + residual + shared
//   in exact canonical FP32 order, guaranteeing 0 ULP identity vs scalar across 100%/60%/20% splits.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"

#include <stdint.h>

using namespace oflo::ptx;

namespace {

__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* p) {
    return *reinterpret_cast<const volatile uint32_t*>(p);
}

__device__ __forceinline__ uint64_t ld_volatile_u64(const uint64_t* p) {
    return *reinterpret_cast<const volatile uint64_t*>(p);
}

__device__ __forceinline__ void st_volatile_u32(uint32_t* p, uint32_t v) {
    *reinterpret_cast<volatile uint32_t*>(p) = v;
}

// Adaptive sub-microsecond spin on host->GPU ack_seq (cache line 41, offset 2624).
// Fast-paths immediately with zero nanosleep when host finished during overlapped GPU hot work.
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

__device__ __forceinline__ float4 ldg_cs_f4(const float* ptr) {
    uint4 raw = ldg_cs_u128(ptr);
    float4 out;
    out.x = __uint_as_float(raw.x);
    out.y = __uint_as_float(raw.y);
    out.z = __uint_as_float(raw.z);
    out.w = __uint_as_float(raw.w);
    return out;
}

__device__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Lightweight Mailbox Wait Kernel (used before launching GPU GEMM on DMA-staged misses)
// Grid: (1), Block: (1)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_mailbox_wait_ack(
    const CudaMailboxControlBlock* __restrict__ mailbox,
    uint64_t expected_seq,
    uint32_t max_spin_iters) {
    if (threadIdx.x != 0u || blockIdx.x != 0u || mailbox == nullptr) return;
    if (ld_volatile_u32(&mailbox->miss_count) == 0u) return;

    wait_ack_adaptive(&mailbox->ack_seq, expected_seq, max_spin_iters);
}

// ---------------------------------------------------------------------------
// 2. Vectorized 128-bit Canonical FP32 Hybrid Epilogue Merge
//    out[i] = (residual ? residual[i] : 0) + (shared ? shared[i] : 0)
//           + ((gpu_hot ? gpu_hot[i] : 0) + (dma_staged ? dma_staged[i] : 0)
//              + (cpu_partial if cpu_computed_mask != 0))
//
//    Supports fused wait_in_kernel=1 (single-CTA: zero inter-kernel launch gap) OR
//    multi-CTA wait_in_kernel=0 (after oflo_mailbox_wait_ack).
// Grid: (wait_in_kernel ? 1 : ceil(total_elems / 256)), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_mailbox_epilogue_merge_f32(
    const CudaMailboxControlBlock* __restrict__ mailbox, // nullable
    const float* __restrict__ residual_f32,              // nullable
    const float* __restrict__ gpu_hot_f32,               // nullable
    const float* __restrict__ dma_staged_f32,            // nullable
    const float* __restrict__ shared_f32,                // nullable
    const float* __restrict__ cpu_partial_f32,           // nullable (or read via mailbox->cpu_partial_out_dev_ptr)
    float* __restrict__ out_f32,
    uint32_t total_elems,
    uint64_t expected_seq,
    uint32_t wait_in_kernel) {
    __shared__ uint64_t s_cpu_ptr_u64;
    __shared__ uint32_t s_has_cpu;

    if (threadIdx.x == 0u) {
        uint32_t has_cpu = 0u;
        uint64_t resolved_cpu = reinterpret_cast<uint64_t>(cpu_partial_f32);

        if (mailbox != nullptr) {
            const uint32_t miss_cnt = ld_volatile_u32(&mailbox->miss_count);
            if (miss_cnt > 0u) {
                if (wait_in_kernel != 0u && expected_seq > 0u) {
                    wait_ack_adaptive(&mailbox->ack_seq, expected_seq, 0u);
                } else if (expected_seq > 0u) {
                    // System-scope acquire ensures this SM observes host writes to cpu_partial
                    // after an earlier oflo_mailbox_wait_ack completed on another SM.
                    (void)ld_acquire_sys_u64(&mailbox->ack_seq);
                }
                const uint64_t cpu_mask = ld_volatile_u64(&mailbox->cpu_computed_mask);
                if (cpu_mask != 0u) {
                    has_cpu = 1u;
                    if (resolved_cpu == 0ULL) {
                        resolved_cpu = ld_volatile_u64(&mailbox->cpu_partial_out_dev_ptr);
                    }
                }
            }
        } else if (resolved_cpu != 0ULL) {
            has_cpu = 1u;
        }

        s_has_cpu = has_cpu;
        s_cpu_ptr_u64 = resolved_cpu;
    }
    __syncthreads();

    const bool has_cpu_partial = (s_has_cpu != 0u) && (s_cpu_ptr_u64 != 0ULL);
    const float* cpu_ptr = has_cpu_partial ? reinterpret_cast<const float*>(s_cpu_ptr_u64) : nullptr;

    const bool all_aligned16 =
        is_aligned_16(out_f32) &&
        (residual_f32 == nullptr || is_aligned_16(residual_f32)) &&
        (gpu_hot_f32 == nullptr || is_aligned_16(gpu_hot_f32)) &&
        (dma_staged_f32 == nullptr || is_aligned_16(dma_staged_f32)) &&
        (shared_f32 == nullptr || is_aligned_16(shared_f32)) &&
        (cpu_ptr == nullptr || is_aligned_16(cpu_ptr));

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    uint32_t tail_start = 0u;
    if (all_aligned16 && total_elems >= 4u) {
        const uint32_t vec_count = total_elems >> 2;
        tail_start = vec_count << 2;

        float4* out4 = reinterpret_cast<float4*>(out_f32);
        const float4* res4 = reinterpret_cast<const float4*>(residual_f32);
        const float4* hot4 = reinterpret_cast<const float4*>(gpu_hot_f32);
        const float4* dma4 = reinterpret_cast<const float4*>(dma_staged_f32);
        const float4* sh4  = reinterpret_cast<const float4*>(shared_f32);

        for (uint32_t v = tid; v < vec_count; v += stride) {
            // Exact canonical FP32 summation order (0 ULP identical to scalar):
            //   routed = gpu_hot + dma_staged + cpu_partial
            //   base   = residual + shared
            //   out    = base + routed
            float4 routed = (hot4 != nullptr) ? hot4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (dma4 != nullptr) {
                float4 d = dma4[v];
                routed.x += d.x;
                routed.y += d.y;
                routed.z += d.z;
                routed.w += d.w;
            }
            if (cpu_ptr != nullptr) {
                // 128-bit streaming load cuts PCIe sysmem read TLPs by 4x without L1 thrash.
                float4 c = ldg_cs_f4(cpu_ptr + (v << 2));
                routed.x += c.x;
                routed.y += c.y;
                routed.z += c.z;
                routed.w += c.w;
            }

            float4 base = (res4 != nullptr) ? res4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (sh4 != nullptr) {
                float4 s = sh4[v];
                base.x += s.x;
                base.y += s.y;
                base.z += s.z;
                base.w += s.w;
            }

            out4[v] = make_float4(
                base.x + routed.x,
                base.y + routed.y,
                base.z + routed.z,
                base.w + routed.w);
        }
    }

    for (uint32_t idx = tail_start + tid; idx < total_elems; idx += stride) {
        float routed = (gpu_hot_f32 != nullptr) ? gpu_hot_f32[idx] : 0.0f;
        if (dma_staged_f32 != nullptr) {
            routed += dma_staged_f32[idx];
        }
        if (cpu_ptr != nullptr) {
            routed += cpu_ptr[idx];
        }

        float base = (residual_f32 != nullptr) ? residual_f32[idx] : 0.0f;
        if (shared_f32 != nullptr) {
            base += shared_f32[idx];
        }
        out_f32[idx] = base + routed;
    }
}

// ---------------------------------------------------------------------------
// 3. GPU-Persistent Zero-Sync Signal + Wait Kernel (< 8 us PCIe Mailbox Round-Trip)
//    Publishes req_seq via single st.release.sys.global.u64 (no redundant fence) and
//    optionally spins on isolated ack_seq line inside a captured CUDA Graph without
//    any host cuStreamSynchronize.
// Grid: (1), Block: (1)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_mailbox_signal_wait_f32(
    CudaMailboxControlBlock* __restrict__ mailbox,
    uint32_t layer_idx,
    uint32_t batch_tokens,
    uint32_t hidden_dim,
    uint32_t miss_count,
    uint64_t next_seq,
    uint32_t wait_for_ack,
    uint32_t max_spin_iters) {
    if (threadIdx.x != 0u || blockIdx.x != 0u || mailbox == nullptr) return;

    st_volatile_u32(&mailbox->layer_idx, layer_idx);
    st_volatile_u32(&mailbox->batch_tokens, batch_tokens);
    st_volatile_u32(&mailbox->hidden_dim, hidden_dim);
    st_volatile_u32(&mailbox->miss_count, miss_count);

    // Single system-scope release store publishes header + prior stream writes to Zen 5 L3/RAM.
    st_release_sys_u64(&mailbox->req_seq, next_seq);

    if (wait_for_ack != 0u && miss_count > 0u) {
        wait_ack_adaptive(&mailbox->ack_seq, next_seq, max_spin_iters);
    }
}
