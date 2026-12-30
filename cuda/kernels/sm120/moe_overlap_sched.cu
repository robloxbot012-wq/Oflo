// Oflo v8 Blackwell sm_120 Zero-PCIe-Bounce MoE Overlap Scheduler Helpers
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict sm_120 / sm_121 purity).
// - Runs inside a captured CUDA Graph between GPU hot+shared execution and final
//   canonical epilogue merge: builds an ascending-expert_id hit list strictly for
//   DMA-staged misses (`mailbox->dma_loaded_mask`) after `ack_seq` arrives.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"

#include <stdint.h>

using namespace oflo::ptx;

// ---------------------------------------------------------------------------
// 1. Filter DMA-Staged Experts from Mailbox into a Compact Ascending Hit List
//    Grid: (1), Block: (1)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_moe_filter_dma_staged_sm120(
    const CudaMailboxControlBlock* __restrict__ mailbox,
    uint32_t* __restrict__ dma_expert_ids,
    uint32_t* __restrict__ dma_slot_ids,
    uint32_t* __restrict__ dma_token_masks,
    float* __restrict__ dma_router_weights,
    uint32_t* __restrict__ dma_hit_count_out,
    uint64_t expected_seq) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;

    if (mailbox == nullptr || mailbox->miss_count == 0u) {
        if (dma_hit_count_out != nullptr) *dma_hit_count_out = 0u;
        return;
    }

    // Ensure host completion is visible across PCIe before reading dma_loaded_mask
    if (expected_seq > 0u) {
        while (ld_acquire_sys_u64(&mailbox->ack_seq) < expected_seq) {
            nanosleep_u32(64u);
        }
    }

    const uint32_t m_cnt = min(mailbox->miss_count, OFLO_MAILBOX_MAX_MISSES);
    const uint64_t dma_mask = mailbox->dma_loaded_mask;
    const uint32_t M = min(mailbox->batch_tokens, OFLO_MAILBOX_MAX_BATCH);

    uint32_t out_cnt = 0u;
    for (uint32_t i = 0; i < m_cnt; ++i) {
        if ((dma_mask & (1ULL << i)) == 0ULL) continue;
        dma_expert_ids[out_cnt]  = mailbox->miss_expert_ids[i];
        dma_slot_ids[out_cnt]    = mailbox->staged_vram_slots[i];
        dma_token_masks[out_cnt] = mailbox->miss_token_masks[i];
        for (uint32_t t = 0; t < M; ++t) {
            dma_router_weights[out_cnt * OFLO_MAILBOX_MAX_BATCH + t] =
                mailbox->miss_router_weights[i * OFLO_MAILBOX_MAX_BATCH + t];
        }
        out_cnt++;
    }

    if (dma_hit_count_out != nullptr) {
        *dma_hit_count_out = out_cnt;
    }
}

// ---------------------------------------------------------------------------
// 2. Vectorized Float4 Zero Fill for Partial Accumulators
//    Grid: (ceil(total_floats / 1024)), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_zero_f32_sm120(float* __restrict__ buf, uint32_t total_floats) {
    uint32_t vec_n = total_floats >> 2;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        reinterpret_cast<float4*>(buf)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (idx == 0u) {
        for (uint32_t tail = vec_n * 4u; tail < total_floats; ++tail) {
            buf[tail] = 0.0f;
        }
    }
}
