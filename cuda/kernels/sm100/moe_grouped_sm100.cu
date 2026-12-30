// Oflo v8 Datacenter Blackwell sm_100a / sm_103a Persistent Grouped MoE Kernels
//
// Dedicated datacenter Blackwell track (B100/B200/GB200/B300, 8.0 TB/s HBM3e).
// Preserves canonical ascending expert_id FP32 accumulation parity with sm_120.

#define OFLO_ENABLE_SM100_TCGEN05 1

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ float sm100_moe_group8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Datacenter Blackwell Grouped Fused Gate + Up + SwiGLU Kernel
//    Grid: (ceil(ffn_dim / (4 * warps_per_cta)), max_hits), Block: (32 * warps_per_cta)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_moe_grouped_gate_up_swiglu_sm100(OfloMoeExpertDesc desc) {
    const uint32_t h = blockIdx.y;
    const uint32_t hit_count = (desc.hit_count_ptr != 0u)
        ? *reinterpret_cast<const uint32_t*>(desc.hit_count_ptr)
        : desc.max_hits;
    if (h >= hit_count) return;

    const uint32_t warp_id       = threadIdx.x >> 5;
    const uint32_t lane          = threadIdx.x & 31u;
    const uint32_t row_in_warp   = lane >> 3;
    const uint32_t sub_lane      = lane & 7u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t f_row         = (blockIdx.x * warps_per_cta + warp_id) * 4u + row_in_warp;
    if (f_row >= desc.ffn_dim) return;

    const uint32_t slot  = reinterpret_cast<const uint32_t*>(desc.hit_slot_ids_ptr)[h];
    const uint32_t tmask = reinterpret_cast<const uint32_t*>(desc.hit_token_masks_ptr)[h];
    if (tmask == 0u) return;

    const uint8_t* slab_base = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr)
                             + static_cast<size_t>(slot) * desc.expert_slot_stride;
    const void* gate_ptr = slab_base + desc.gate_offset;
    const void* up_ptr   = slab_base + desc.up_offset;
    const float* x_all   = reinterpret_cast<const float*>(desc.x_ptr);
    float* mid_all       = reinterpret_cast<float*>(desc.scratch_mid_ptr);

    const uint32_t M = min(desc.batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t n_sub32 = desc.hidden_dim >> 5;

    float g_acc[OFLO_MAILBOX_MAX_BATCH] = {};
    float u_acc[OFLO_MAILBOX_MAX_BATCH] = {};

    for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
        float wg[32], wu[32];
        load_dequant_sub32(gate_ptr, f_row, ksub, desc.hidden_dim, desc.gate_up_quant, desc.weight_layout, wg);
        load_dequant_sub32(up_ptr,   f_row, ksub, desc.hidden_dim, desc.gate_up_quant, desc.weight_layout, wu);
        const uint32_t k_off = ksub * 32u;
        for (uint32_t t = 0; t < M; ++t) {
            if ((tmask & (1u << t)) == 0u) continue;
            const float* xt = x_all + static_cast<size_t>(t) * desc.hidden_dim + k_off;
            float ga = g_acc[t], ua = u_acc[t];
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                float xv = xt[j];
                ga = fmaf(wg[j], xv, ga);
                ua = fmaf(wu[j], xv, ua);
            }
            g_acc[t] = ga;
            u_acc[t] = ua;
        }
    }

    for (uint32_t t = 0; t < M; ++t) {
        if ((tmask & (1u << t)) == 0u) continue;
        float g = sm100_moe_group8_sum(g_acc[t]);
        float u = sm100_moe_group8_sum(u_acc[t]);
        if (sub_lane == 0u) {
            float silu_g = g / (1.0f + expf(-g));
            mid_all[(static_cast<size_t>(h) * M + t) * desc.ffn_dim + f_row] = silu_g * u;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Datacenter Blackwell Grouped Down-Projection (Canonical Ascending Order)
//    Grid: (ceil(hidden_dim / (4 * warps_per_cta))), Block: (32 * warps_per_cta)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_moe_grouped_down_canonical_sm100(OfloMoeExpertDesc desc) {
    const uint32_t warp_id       = threadIdx.x >> 5;
    const uint32_t lane          = threadIdx.x & 31u;
    const uint32_t row_in_warp   = lane >> 3;
    const uint32_t sub_lane      = lane & 7u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t d_row         = (blockIdx.x * warps_per_cta + warp_id) * 4u + row_in_warp;
    if (d_row >= desc.hidden_dim) return;

    const uint32_t hit_count = (desc.hit_count_ptr != 0u)
        ? *reinterpret_cast<const uint32_t*>(desc.hit_count_ptr)
        : desc.max_hits;

    const uint32_t M = min(desc.batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    const uint32_t n_sub32 = desc.ffn_dim >> 5;
    const uint32_t* slot_ids    = reinterpret_cast<const uint32_t*>(desc.hit_slot_ids_ptr);
    const uint32_t* token_masks = reinterpret_cast<const uint32_t*>(desc.hit_token_masks_ptr);
    const float*    hit_weights = reinterpret_cast<const float*>(desc.hit_weights_ptr);
    const float*    mid_all     = reinterpret_cast<const float*>(desc.scratch_mid_ptr);
    float*          out_all     = reinterpret_cast<float*>(desc.out_ptr);

    float final_out[OFLO_MAILBOX_MAX_BATCH] = {};

    for (uint32_t h = 0; h < hit_count; ++h) {
        const uint32_t tmask = token_masks[h];
        if (tmask == 0u) continue;
        const uint32_t slot = slot_ids[h];
        const uint8_t* down_ptr = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr)
                                + static_cast<size_t>(slot) * desc.expert_slot_stride
                                + desc.down_offset;

        float e_acc[OFLO_MAILBOX_MAX_BATCH] = {};
        for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
            float wd[32];
            load_dequant_sub32(down_ptr, d_row, ksub, desc.ffn_dim, desc.down_quant, desc.weight_layout, wd);
            const uint32_t k_off = ksub * 32u;
            for (uint32_t t = 0; t < M; ++t) {
                if ((tmask & (1u << t)) == 0u) continue;
                const float* mt = mid_all + (static_cast<size_t>(h) * M + t) * desc.ffn_dim + k_off;
                float a = e_acc[t];
                #pragma unroll
                for (int j = 0; j < 32; ++j) a = fmaf(wd[j], mt[j], a);
                e_acc[t] = a;
            }
        }
        for (uint32_t t = 0; t < M; ++t) {
            if ((tmask & (1u << t)) == 0u) continue;
            float expert_dot = sm100_moe_group8_sum(e_acc[t]);
            if (sub_lane == 0u) {
                final_out[t] = fmaf(hit_weights[h * OFLO_MAILBOX_MAX_BATCH + t], expert_dot, final_out[t]);
            }
        }
    }

    if (sub_lane == 0u) {
        for (uint32_t t = 0; t < M; ++t) {
            out_all[static_cast<size_t>(t) * desc.hidden_dim + d_row] = final_out[t];
        }
    }
}
