// Oflo v8 Blackwell sm_120 Single-Launch Grouped MoE Kernels
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict sm_120 / sm_121 purity).
// - Phase 1 (`oflo_moe_grouped_gate_up_swiglu_sm120`): Fuses gate + up projections AND
//   SiLU(gate) * up in registers across all active VRAM-resident hit experts in ONE launch!
// - Phase 2 (`oflo_moe_grouped_down_canonical_sm120`): Projects intermediate SwiGLU outputs
//   through `down` and accumulates weighted results in STRICTLY ASCENDING `expert_id` FP32
//   order (iterating h = 0..hit_count-1 inside each output channel thread with zero atomic
//   nondeterminism!). Supports mixed gate/up vs down quant formats (e.g. Qwen4 IQ3_S + IQ4_XS).

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ float moe_group8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Grouped Fused Gate + Up + SwiGLU Kernel
//    For each active hit index `h in [0..*hit_count_ptr)` and each output neuron `f in [0..ffn_dim)`:
//      For each token `t` where `(hit_token_masks[h] & (1u << t)) != 0`:
//        mid[(h * M + t) * ffn_dim + f] = silu(dot(gate[slot, f], x[t])) * dot(up[slot, f], x[t])
//
//    Grid: (ceil(ffn_dim / (4 * warps_per_cta)), max_hits)
//    Block: (32 * warps_per_cta) e.g. 128
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_moe_grouped_gate_up_swiglu_sm120(OfloMoeExpertDesc desc) {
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

    const uint32_t slot = reinterpret_cast<const uint32_t*>(desc.hit_slot_ids_ptr)[h];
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

    float g_acc[OFLO_MAILBOX_MAX_BATCH];
    float u_acc[OFLO_MAILBOX_MAX_BATCH];
    #pragma unroll
    for (uint32_t t = 0; t < OFLO_MAILBOX_MAX_BATCH; ++t) {
        g_acc[t] = 0.0f;
        u_acc[t] = 0.0f;
    }

    for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
        float wg[32];
        float wu[32];
        load_dequant_sub32(gate_ptr, f_row, ksub, desc.hidden_dim, desc.gate_up_quant, desc.weight_layout, wg);
        load_dequant_sub32(up_ptr,   f_row, ksub, desc.hidden_dim, desc.gate_up_quant, desc.weight_layout, wu);

        const uint32_t k_off = ksub * 32u;
        for (uint32_t t = 0; t < M; ++t) {
            if ((tmask & (1u << t)) == 0u) continue;
            const float* xt = x_all + static_cast<size_t>(t) * desc.hidden_dim + k_off;
            float ga = g_acc[t];
            float ua = u_acc[t];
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
        float g = moe_group8_sum(g_acc[t]);
        float u = moe_group8_sum(u_acc[t]);
        if (sub_lane == 0u) {
            float silu_g = g / (1.0f + expf(-g));
            mid_all[(static_cast<size_t>(h) * M + t) * desc.ffn_dim + f_row] = silu_g * u;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Grouped Down-Projection + Canonical Ascending Expert-ID FP32 Accumulation
//    Each warp computes 4 output hidden channels `d_row` across ALL hit experts
//    in strictly ascending `h = 0..hit_count-1` order (hit list is sorted ascending
//    by `expert_id` from `oflo_moe_router_mailbox_f32`), eliminating atomic float
//    reordering nondeterminism completely!
//
//    Grid: (ceil(hidden_dim / (4 * warps_per_cta))), Block: (32 * warps_per_cta)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_moe_grouped_down_canonical_sm120(OfloMoeExpertDesc desc) {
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

    float final_out[OFLO_MAILBOX_MAX_BATCH];
    #pragma unroll
    for (uint32_t t = 0; t < OFLO_MAILBOX_MAX_BATCH; ++t) {
        final_out[t] = 0.0f;
    }

    // Iterate experts in STRICT canonical ascending order (h = 0, 1, ..., hit_count - 1)
    for (uint32_t h = 0; h < hit_count; ++h) {
        const uint32_t tmask = token_masks[h];
        if (tmask == 0u) continue;
        const uint32_t slot = slot_ids[h];
        const uint8_t* down_ptr = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr)
                                + static_cast<size_t>(slot) * desc.expert_slot_stride
                                + desc.down_offset;

        float e_acc[OFLO_MAILBOX_MAX_BATCH];
        #pragma unroll
        for (uint32_t t = 0; t < OFLO_MAILBOX_MAX_BATCH; ++t) e_acc[t] = 0.0f;

        for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
            float wd[32];
            load_dequant_sub32(down_ptr, d_row, ksub, desc.ffn_dim, desc.down_quant, desc.weight_layout, wd);
            const uint32_t k_off = ksub * 32u;
            for (uint32_t t = 0; t < M; ++t) {
                if ((tmask & (1u << t)) == 0u) continue;
                const float* mt = mid_all + (static_cast<size_t>(h) * M + t) * desc.ffn_dim + k_off;
                float a = e_acc[t];
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    a = fmaf(wd[j], mt[j], a);
                }
                e_acc[t] = a;
            }
        }

        for (uint32_t t = 0; t < M; ++t) {
            if ((tmask & (1u << t)) == 0u) continue;
            float expert_dot = moe_group8_sum(e_acc[t]);
            if (sub_lane == 0u) {
                float w_prob = hit_weights[h * OFLO_MAILBOX_MAX_BATCH + t];
                final_out[t] = fmaf(w_prob, expert_dot, final_out[t]);
            }
        }
    }

    if (sub_lane == 0u) {
        for (uint32_t t = 0; t < M; ++t) {
            out_all[static_cast<size_t>(t) * desc.hidden_dim + d_row] = final_out[t];
        }
    }
}
