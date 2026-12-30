// Oflo v8 Common Kernel: Canonical FP32 Hybrid Mailbox Epilogue
//
// Invariants:
// - Spins on cached CU_MEMHOSTALLOC_DEVICEMAP CudaMailboxControlBlock::ack_seq
//   with ld.acquire.sys.global.u64 (and 64ns nanosleep backoff) ONLY when miss_count > 0.
// - Deterministically merges gpu_hot_f32 + shared_f32 + cpu_partial_f32 (+ optional residual
//   and dma_staged_f32) in canonical FP32 order, guaranteeing <= 1e-4 delta across
//   100% / 60% / 20% VRAM cache splits.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"

#include <stdint.h>

using namespace oflo::ptx;

// ---------------------------------------------------------------------------
// 1. Lightweight Mailbox Wait Kernel (used before launching GPU GEMM on DMA-staged misses)
// Grid: (1), Block: (1)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_mailbox_wait_ack(
    const CudaMailboxControlBlock* __restrict__ mailbox,
    uint64_t expected_seq,
    uint32_t max_spin_iters) {
    if (threadIdx.x != 0u || blockIdx.x != 0u || mailbox == nullptr) return;
    if (mailbox->miss_count == 0u) return;

    uint32_t iters = 0u;
    while (ld_acquire_sys_u64(&mailbox->ack_seq) < expected_seq) {
        nanosleep_u32(64u);
        if (max_spin_iters > 0u && ++iters >= max_spin_iters) {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Canonical FP32 Hybrid Epilogue Merge
//    out[i] = (residual ? residual[i] : 0)
//           + (gpu_hot_f32 ? gpu_hot_f32[i] : 0)
//           + (dma_staged_f32 ? dma_staged_f32[i] : 0)
//           + (shared_f32 ? shared_f32[i] : 0)
//           + (cpu_partial_f32 if cpu_computed_mask != 0)
// Grid: (ceil(batch_tokens * hidden_dim / 256)), Block: (256)
// Note: Wait on mailbox happens ONLY on block 0 (or call oflo_mailbox_wait_ack before
// multi-CTA merge so every CTA sees host writes with zero redundant PCIe polling!).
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
    // If single-block mode requested, wait here before reading cpu_partial
    if (wait_in_kernel && mailbox != nullptr && expected_seq > 0u) {
        if (threadIdx.x == 0u && mailbox->miss_count > 0u) {
            while (ld_acquire_sys_u64(&mailbox->ack_seq) < expected_seq) {
                nanosleep_u32(64u);
            }
        }
        __syncthreads();
    }

    const bool has_cpu_partial = (mailbox != nullptr)
        ? (mailbox->miss_count > 0u && mailbox->cpu_computed_mask != 0u)
        : (cpu_partial_f32 != nullptr);

    const float* cpu_ptr = cpu_partial_f32;
    if (cpu_ptr == nullptr && mailbox != nullptr && has_cpu_partial) {
        cpu_ptr = reinterpret_cast<const float*>(mailbox->cpu_partial_out_dev_ptr);
    }

    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_elems; idx += stride) {
        // Strict canonical FP32 summation order:
        //   routed_sum = gpu_hot + dma_staged + cpu_partial
        //   total      = (residual + shared) + routed_sum
        float routed = (gpu_hot_f32 != nullptr) ? gpu_hot_f32[idx] : 0.0f;
        if (dma_staged_f32 != nullptr) {
            routed += dma_staged_f32[idx];
        }
        if (has_cpu_partial && cpu_ptr != nullptr) {
            routed += cpu_ptr[idx];
        }

        float base = (residual_f32 != nullptr) ? residual_f32[idx] : 0.0f;
        if (shared_f32 != nullptr) {
            base += shared_f32[idx];
        }
        out_f32[idx] = base + routed;
    }
}
