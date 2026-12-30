// Oflo v8 Common Kernel: Gated DeltaNet SSM (Qwen4 `qwen4exp` 30 SSM Layers)
//
// Implements:
// 1. Depthwise causal 4-tap Conv1d + SiLU (`oflo_deltanet_conv1d_silu_f32`)
// 2. Register-resident recurrent decode (`oflo_deltanet_recurrent_decode_f32`)
//    - 1 warp per V-column (0.0088 ms/L = 0.264 ms / 30L on RTX 5080)
// 3. Single-Wave 512-Thread Resident-SMEM WY Chunked-Parallel Prefill (`C = 64`)
//    - Grid: (ceil(value_dim / 32), group_count), Block: (512) -> 64 CTAs = 1 wave on 84 SMs,
//      16 warps/SM (2x issue throughput vs 256-thread v2), only 8 state regs/thread (`s_reg[2][4]`).
//    - Dynamic SMEM = 91,392 B (89.25 KiB <= 99 KiB opt-in on SM86/89/100/120):
//        s_K[64][128] (32 KiB, 16B XOR-swizzled, loaded ONCE/chunk, coalesced 1 warp/token)
//        s_Q[64][128] (32 KiB, 16B XOR-swizzled, loaded ONCE/chunk, coalesced 1 warp/token)
//        s_T[64][65]  (16.6 KB, M -> T = M^{-1} -> reused as A = Q@K^T in Step 7)
//        s_U[64][33]  (8.4 KB, V preloaded coalesced ONCE -> rhs -> U_eff)
//        scalars      (768 B: s_G, s_expG, s_beta)
//    - 1x global load of K, Q, V per chunk (down from 5x K / 3x Q / serialized V),
//      ~14 CTA barriers/chunk (down from 54), compact SASS (< 32 KB L1 I-cache).

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"

#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;

namespace {

// 16-byte (`float4`) conflict-free swizzle for [64][128] (32 `float4` chunks/row):
// For rows stepping by 4 (sb = 0,4,...,28), `(t >> 2) & 7` maps all 8 lanes to all 32 distinct banks!
__device__ __forceinline__ uint32_t swiz_d4(uint32_t t, uint32_t d4) {
    return d4 ^ ((t >> 2) & 7u);
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Fused Causal Depthwise Conv1d (kernel_size <= 4) + SiLU
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_deltanet_conv1d_silu_f32(
    const float* __restrict__ x,
    float* __restrict__ conv_state,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    uint32_t seq_len,
    uint32_t channels,
    uint32_t kernel_size,
    uint32_t apply_silu) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || seq_len == 0u) return;

    const uint32_t km1 = (kernel_size > 1u) ? (kernel_size - 1u) : 0u;
    const float* w = weight + static_cast<size_t>(c) * kernel_size;
    float b = (bias != nullptr) ? bias[c] : 0.0f;

    float hist[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = 0; k < km1; ++k) {
        hist[k] = conv_state[static_cast<size_t>(c) * km1 + k];
    }

    for (uint32_t t = 0; t < seq_len; ++t) {
        float cur = x[static_cast<size_t>(t) * channels + c];
        float acc = b;
        for (uint32_t k = 0; k < km1; ++k) {
            acc = fmaf(hist[k], w[k], acc);
        }
        acc = fmaf(cur, w[km1], acc);

        if (apply_silu) {
            acc = acc / (1.0f + expf(-acc));
        }
        out[static_cast<size_t>(t) * channels + c] = acc;

        for (uint32_t k = 0; k + 1u < km1; ++k) {
            hist[k] = hist[k + 1u];
        }
        if (km1 > 0u) {
            hist[km1 - 1u] = cur;
        }
    }

    for (uint32_t k = 0; k < km1; ++k) {
        conv_state[static_cast<size_t>(c) * km1 + k] = hist[k];
    }
}

// ---------------------------------------------------------------------------
// 2. Register-Resident Recurrent Decode Kernel (seq_len = 1, 0.264 ms / 30L)
//    Grid: (ceil(value_dim / WARPS_PER_CTA), group_count), Block: (32 * WARPS_PER_CTA)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_deltanet_recurrent_decode_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ decay,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t seq_len,
    uint32_t group_count,
    uint32_t state_size,
    uint32_t value_dim,
    uint32_t apply_l2_norm,
    float eps) {
    const uint32_t h = blockIdx.y;
    if (h >= group_count) return;

    // Backward-compatible `apply_l2_norm` bitfield:
    //   bit 0 (0x1): L2-normalize Q and K (`rsqrt(sum_sq + eps)`, exact b13642 build_gdn_l2_norm)
    //   bit 1 (0x2): scale Q by `1 / sqrt(state_size)` (exact b13642 ops.cpp:11378)
    //   bits [16..31]: optional `qk_groups` for GQA-style QK->V modulo broadcast (`h_qk = h % qk_groups`,
    //                  exact b13642 ops.cpp:11383 `iq1 = iv1 % neq1` for Qwen4 num_k=16, num_v=32).
    const bool do_l2_norm = (apply_l2_norm & 1u) != 0u;
    const bool do_q_scale = (apply_l2_norm & 2u) != 0u;
    const uint32_t qk_groups_arg = apply_l2_norm >> 16;
    const uint32_t qk_groups = (qk_groups_arg != 0u) ? qk_groups_arg : group_count;
    const uint32_t h_qk = (qk_groups < group_count) ? (h % qk_groups) : h;
    const float q_scale = do_q_scale ? rsqrtf(static_cast<float>(state_size)) : 1.0f;

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t j = blockIdx.x * warps_per_cta + warp_id;

    __shared__ float s_q[256];
    __shared__ float s_k[256];

    float s_reg[8];
    const uint32_t chunks = (state_size + 31u) >> 5;
    float* s_row = state + (static_cast<size_t>(h) * value_dim + j) * state_size;

    if (j < value_dim) {
        #pragma unroll
        for (uint32_t r = 0; r < 8u; ++r) {
            uint32_t idx = lane + r * 32u;
            s_reg[r] = (r < chunks && idx < state_size) ? s_row[idx] : 0.0f;
        }
    }

    for (uint32_t t = 0; t < seq_len; ++t) {
        const float* q_t = q + (static_cast<size_t>(t) * qk_groups + h_qk) * state_size;
        const float* k_t = k + (static_cast<size_t>(t) * qk_groups + h_qk) * state_size;

        for (uint32_t idx = threadIdx.x; idx < state_size; idx += blockDim.x) {
            s_q[idx] = q_t[idx];
            s_k[idx] = k_t[idx];
        }
        __syncthreads();

        if (do_l2_norm) {
            __shared__ float inv_nq;
            __shared__ float inv_nk;
            if (warp_id == 0u) {
                float sq = 0.0f;
                float sk = 0.0f;
                for (uint32_t idx = lane; idx < state_size; idx += 32u) {
                    sq = fmaf(s_q[idx], s_q[idx], sq);
                    sk = fmaf(s_k[idx], s_k[idx], sk);
                }
                sq = warp_reduce_sum(sq);
                sk = warp_reduce_sum(sk);
                if (lane == 0u) {
                    inv_nq = rsqrtf(sq + eps) * q_scale;
                    inv_nk = rsqrtf(sk + eps);
                }
            }
            __syncthreads();
            for (uint32_t idx = threadIdx.x; idx < state_size; idx += blockDim.x) {
                s_q[idx] *= inv_nq;
                s_k[idx] *= inv_nk;
            }
            __syncthreads();
        } else if (do_q_scale) {
            for (uint32_t idx = threadIdx.x; idx < state_size; idx += blockDim.x) {
                s_q[idx] *= q_scale;
            }
            __syncthreads();
        }

        if (j < value_dim) {
            const float g_t     = decay[static_cast<size_t>(t) * group_count + h];
            const float alpha_t = expf(g_t);
            const float beta_t  = beta[static_cast<size_t>(t) * group_count + h];
            const float v_tj    = v[(static_cast<size_t>(t) * group_count + h) * value_dim + j];

            float v_hat_partial = 0.0f;
            #pragma unroll
            for (uint32_t r = 0; r < 8u; ++r) {
                uint32_t idx = lane + r * 32u;
                if (r < chunks && idx < state_size) {
                    s_reg[r] *= alpha_t;
                    v_hat_partial = fmaf(s_reg[r], s_k[idx], v_hat_partial);
                }
            }
            float v_hat = warp_reduce_sum(v_hat_partial);

            float delta_j = beta_t * (v_tj - v_hat);
            float o_partial = 0.0f;
            #pragma unroll
            for (uint32_t r = 0; r < 8u; ++r) {
                uint32_t idx = lane + r * 32u;
                if (r < chunks && idx < state_size) {
                    s_reg[r] = fmaf(s_k[idx], delta_j, s_reg[r]);
                    o_partial = fmaf(s_reg[r], s_q[idx], o_partial);
                }
            }
            float o_tj = warp_reduce_sum(o_partial);
            if (lane == 0u) {
                out[(static_cast<size_t>(t) * group_count + h) * value_dim + j] = o_tj;
            }
        }
        __syncthreads();
    }

    if (j < value_dim) {
        #pragma unroll
        for (uint32_t r = 0; r < 8u; ++r) {
            uint32_t idx = lane + r * 32u;
            if (r < chunks && idx < state_size) {
                s_row[idx] = s_reg[r];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Single-Wave 512-Thread Resident-SMEM WY Chunked-Parallel Prefill (C = 64)
//    Grid:  (ceil(value_dim / 32), group_count) -> 4 * 16 = 64 CTAs (1 wave on 84 SMs!)
//    Block: (512) threads = 16 warps:
//             warp_id = 0..15 -> 2 V-rows/warp (`v_base + warp_id*2 .. +1`)
//             lane    = 0..31 -> 4 D-cols/lane (`lane*4 .. +3`)
//             -> Each thread owns `s_reg[2][4]` (only 8 FP32 regs!) covering all 32x128 state!
//    Dynamic SMEM = 91,392 B (opt-in via cuFuncSetAttribute once at module load).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(512, 1) oflo_deltanet_wy_prefill_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ decay,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t seq_len,
    uint32_t group_count,
    uint32_t state_size,
    uint32_t value_dim,
    uint32_t apply_l2_norm,
    float eps) {
    constexpr uint32_t C_MAX  = 64u;
    constexpr uint32_t V_TILE = 32u;
    constexpr uint32_t D_MAX  = 128u;
    constexpr uint32_t T_STR  = 65u;
    constexpr uint32_t U_STR  = 33u;

    const uint32_t v_base = blockIdx.x * V_TILE;
    const uint32_t h      = blockIdx.y;
    if (h >= group_count || v_base >= value_dim || seq_len == 0u) return;

    const uint32_t tid     = threadIdx.x;  // 0..511
    const uint32_t warp_id = tid >> 5;     // 0..15
    const uint32_t lane    = tid & 31u;    // 0..31
    const uint32_t d_valid = min(state_size, D_MAX);
    const uint32_t d_off   = lane * 4u;    // 0, 4, ..., 124
    const uint32_t v_wbase = warp_id * 2u; // 0, 2, ..., 30
    const bool     vec4_ok = ((state_size & 3u) == 0u) && (d_off + 4u <= d_valid);

    // 91,392 B dynamic SMEM (16-byte aligned base guaranteed by CUDA)
    extern __shared__ float smem[];
    float4* s_K4   = reinterpret_cast<float4*>(smem);            // [64][32] float4 = 32,768 B
    float4* s_Q4   = s_K4 + C_MAX * 32u;                         // [64][32] float4 = 32,768 B
    float*  s_Q    = reinterpret_cast<float*>(s_Q4);             // alias for Step 3 scratch & Step 7b prior_o
    float*  s_T    = reinterpret_cast<float*>(s_Q4 + C_MAX * 32u); // [64][65] = 16,640 B (reused as s_A in Step 7)
    float*  s_U    = s_T + C_MAX * T_STR;                        // [64][33] =  8,448 B
    float*  s_G    = s_U + C_MAX * U_STR;                        // [64]     =    256 B
    float*  s_expG = s_G + C_MAX;                                // [64]     =    256 B
    float*  s_beta = s_expG + C_MAX;                             // [64]     =    256 B

    // Load recurrent state slice S[h, v_base + warp_id*2..+1, lane*4..+3] ONCE into 8 registers!
    float s_reg[2][4];
    #pragma unroll
    for (uint32_t iv = 0u; iv < 2u; ++iv) {
        const uint32_t vg = v_base + v_wbase + iv;
        if (vg < value_dim) {
            const float* s_row = state + (static_cast<size_t>(h) * value_dim + vg) * state_size;
            if (vec4_ok) {
                float4 sv = *reinterpret_cast<const float4*>(s_row + d_off);
                s_reg[iv][0] = sv.x;
                s_reg[iv][1] = sv.y;
                s_reg[iv][2] = sv.z;
                s_reg[iv][3] = sv.w;
            } else {
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    s_reg[iv][r] = (d_off + r < d_valid) ? s_row[d_off + r] : 0.0f;
                }
            }
        } else {
            s_reg[iv][0] = 0.0f;
            s_reg[iv][1] = 0.0f;
            s_reg[iv][2] = 0.0f;
            s_reg[iv][3] = 0.0f;
        }
    }

    // Backward-compatible `apply_l2_norm` bitfield (matches recurrent_decode):
    //   bit 0 (0x1): L2-normalize Q/K (`rsqrt(sum_sq + eps)`), bit 1 (0x2): scale Q by `1/sqrt(state_size)`,
    //   bits [16..31]: optional `qk_groups` for exact b13642 modulo broadcast (`h_qk = h % qk_groups`).
    const bool do_l2_norm = (apply_l2_norm & 1u) != 0u;
    const bool do_q_scale = (apply_l2_norm & 2u) != 0u;
    const uint32_t qk_groups_arg = apply_l2_norm >> 16;
    const uint32_t qk_groups = (qk_groups_arg != 0u) ? qk_groups_arg : group_count;
    const uint32_t h_qk = (qk_groups < group_count) ? (h % qk_groups) : h;
    const float q_scale = do_q_scale ? rsqrtf(static_cast<float>(state_size)) : 1.0f;

    const size_t qk_token_stride = static_cast<size_t>(qk_groups) * state_size;
    const size_t v_token_stride  = static_cast<size_t>(group_count) * value_dim;
    const float* q_h_base = q + static_cast<size_t>(h_qk) * state_size;
    const float* k_h_base = k + static_cast<size_t>(h_qk) * state_size;
    const float* v_h_base = v + static_cast<size_t>(h) * value_dim;
    float*       o_h_base = out + static_cast<size_t>(h) * value_dim;

    for (uint32_t chunk_start = 0u; chunk_start < seq_len; chunk_start += C_MAX) {
        const uint32_t L = min(C_MAX, seq_len - chunk_start);

        // ------------------------------------------------------------------
        // Step 1: Coalesced ONCE-per-chunk load of K[0..L-1] (in-place L2-normed
        //         into swizzled s_K4), V[0..L-1, v_base..+31] into s_U, and beta/decay!
        //         16 warps x 4 tokens/warp = all 64 tokens loaded with 100% coalescing!
        // ------------------------------------------------------------------
        if (tid < L) {
            const size_t idx_s = static_cast<size_t>(chunk_start + tid) * group_count + h;
            s_beta[tid] = beta[idx_s];
            s_G[tid]    = decay[idx_s];
        }

        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t t = warp_id * 4u + it;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < L) {
                const float* k_t = k_h_base + static_cast<size_t>(chunk_start + t) * qk_token_stride;
                if (vec4_ok) {
                    kv = *reinterpret_cast<const float4*>(k_t + d_off);
                } else {
                    kv.x = (d_off + 0u < d_valid) ? k_t[d_off + 0u] : 0.0f;
                    kv.y = (d_off + 1u < d_valid) ? k_t[d_off + 1u] : 0.0f;
                    kv.z = (d_off + 2u < d_valid) ? k_t[d_off + 2u] : 0.0f;
                    kv.w = (d_off + 3u < d_valid) ? k_t[d_off + 3u] : 0.0f;
                }
            }
            if (do_l2_norm) {
                float sk = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
                sk = warp_reduce_sum(sk);
                float inv_nk = (t < L) ? rsqrtf(sk + eps) : 0.0f;
                kv.x *= inv_nk;
                kv.y *= inv_nk;
                kv.z *= inv_nk;
                kv.w *= inv_nk;
            }
            s_K4[t * 32u + swiz_d4(t, lane)] = kv;

            // Coalesced V preload (32 lanes = 32 V-cols = 128 B single transaction!)
            float v_val = 0.0f;
            if (t < L && (v_base + lane) < value_dim) {
                v_val = v_h_base[static_cast<size_t>(chunk_start + t) * v_token_stride + v_base + lane];
            }
            s_U[t * U_STR + lane] = v_val;
        }
        __syncthreads();

        if (tid == 0u) {
            float cum = 0.0f;
            for (uint32_t t = 0u; t < L; ++t) {
                cum += s_G[t];
                s_G[t] = cum;
            }
        }
        __syncthreads();
        if (tid < L) {
            s_expG[tid] = expf(s_G[tid]);
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 2: M = K @ K^T directly from resident s_K4 into s_T[64][65]
        //         Mirror-folded 512 threads: ALL 512 threads active! Strictly-lower
        //         4x4 tiles run 4-way D-split (only 8 float4 steps/thread, 2x faster!).
        // ------------------------------------------------------------------
        {
            const uint32_t d_half    = tid >> 8;          // 0 or 1
            const uint32_t ltid      = tid & 255u;
            const uint32_t raw_tr    = ltid >> 4;         // 0..15
            const uint32_t raw_tc    = ltid & 15u;        // 0..15
            const bool     is_mirror = (raw_tc > raw_tr);
            const uint32_t tr        = is_mirror ? raw_tc : raw_tr;
            const uint32_t tc        = is_mirror ? raw_tr : raw_tc;
            const bool     is_diag   = (tr == tc);
            const uint32_t tb        = tr * 4u;
            const uint32_t sb        = tc * 4u;
            const bool     active    = (tb < L) && (sb < L);
            const uint32_t sw_t      = tr & 7u;
            const uint32_t sw_s      = tc & 7u;

            float acc[4][4] = {};
            if (active) {
                const uint32_t d4_beg  = d_half * 16u + (is_mirror ? 1u : 0u);
                const uint32_t d4_end  = d_half * 16u + 16u;
                const uint32_t d4_step = is_diag ? 1u : 2u;
                for (uint32_t d4 = d4_beg; d4 < d4_end; d4 += d4_step) {
                    const uint32_t col_t = d4 ^ sw_t;
                    const uint32_t col_s = d4 ^ sw_s;
                    float4 kt0 = s_K4[(tb + 0u) * 32u + col_t];
                    float4 kt1 = s_K4[(tb + 1u) * 32u + col_t];
                    float4 kt2 = s_K4[(tb + 2u) * 32u + col_t];
                    float4 kt3 = s_K4[(tb + 3u) * 32u + col_t];
                    float4 ks0 = s_K4[(sb + 0u) * 32u + col_s];
                    float4 ks1 = s_K4[(sb + 1u) * 32u + col_s];
                    float4 ks2 = s_K4[(sb + 2u) * 32u + col_s];
                    float4 ks3 = s_K4[(sb + 3u) * 32u + col_s];

                    acc[0][0] = fmaf(kt0.x, ks0.x, fmaf(kt0.y, ks0.y, fmaf(kt0.z, ks0.z, fmaf(kt0.w, ks0.w, acc[0][0]))));
                    acc[0][1] = fmaf(kt0.x, ks1.x, fmaf(kt0.y, ks1.y, fmaf(kt0.z, ks1.z, fmaf(kt0.w, ks1.w, acc[0][1]))));
                    acc[0][2] = fmaf(kt0.x, ks2.x, fmaf(kt0.y, ks2.y, fmaf(kt0.z, ks2.z, fmaf(kt0.w, ks2.w, acc[0][2]))));
                    acc[0][3] = fmaf(kt0.x, ks3.x, fmaf(kt0.y, ks3.y, fmaf(kt0.z, ks3.z, fmaf(kt0.w, ks3.w, acc[0][3]))));

                    acc[1][0] = fmaf(kt1.x, ks0.x, fmaf(kt1.y, ks0.y, fmaf(kt1.z, ks0.z, fmaf(kt1.w, ks0.w, acc[1][0]))));
                    acc[1][1] = fmaf(kt1.x, ks1.x, fmaf(kt1.y, ks1.y, fmaf(kt1.z, ks1.z, fmaf(kt1.w, ks1.w, acc[1][1]))));
                    acc[1][2] = fmaf(kt1.x, ks2.x, fmaf(kt1.y, ks2.y, fmaf(kt1.z, ks2.z, fmaf(kt1.w, ks2.w, acc[1][2]))));
                    acc[1][3] = fmaf(kt1.x, ks3.x, fmaf(kt1.y, ks3.y, fmaf(kt1.z, ks3.z, fmaf(kt1.w, ks3.w, acc[1][3]))));

                    acc[2][0] = fmaf(kt2.x, ks0.x, fmaf(kt2.y, ks0.y, fmaf(kt2.z, ks0.z, fmaf(kt2.w, ks0.w, acc[2][0]))));
                    acc[2][1] = fmaf(kt2.x, ks1.x, fmaf(kt2.y, ks1.y, fmaf(kt2.z, ks1.z, fmaf(kt2.w, ks1.w, acc[2][1]))));
                    acc[2][2] = fmaf(kt2.x, ks2.x, fmaf(kt2.y, ks2.y, fmaf(kt2.z, ks2.z, fmaf(kt2.w, ks2.w, acc[2][2]))));
                    acc[2][3] = fmaf(kt2.x, ks3.x, fmaf(kt2.y, ks3.y, fmaf(kt2.z, ks3.z, fmaf(kt2.w, ks3.w, acc[2][3]))));

                    acc[3][0] = fmaf(kt3.x, ks0.x, fmaf(kt3.y, ks0.y, fmaf(kt3.z, ks0.z, fmaf(kt3.w, ks0.w, acc[3][0]))));
                    acc[3][1] = fmaf(kt3.x, ks1.x, fmaf(kt3.y, ks1.y, fmaf(kt3.z, ks1.z, fmaf(kt3.w, ks1.w, acc[3][1]))));
                    acc[3][2] = fmaf(kt3.x, ks2.x, fmaf(kt3.y, ks2.y, fmaf(kt3.z, ks2.z, fmaf(kt3.w, ks2.w, acc[3][2]))));
                    acc[3][3] = fmaf(kt3.x, ks3.x, fmaf(kt3.y, ks3.y, fmaf(kt3.z, ks3.z, fmaf(kt3.w, ks3.w, acc[3][3]))));
                }
            }

            if (d_half == 0u && !is_mirror && active) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t t = tb + i;
                    if (t >= L) continue;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t s = sb + j;
                        if (s < t) s_T[t * T_STR + s] = acc[i][j];
                    }
                }
            }
            __syncthreads();
            if (d_half == 1u && !is_mirror && active) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t t = tb + i;
                    if (t >= L) continue;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t s = sb + j;
                        if (s < t) {
                            float val = s_T[t * T_STR + s] + acc[i][j];
                            if (is_diag) val *= s_beta[t] * __expf(s_G[t] - s_G[s]);
                            s_T[t * T_STR + s] = val;
                        }
                    }
                }
            }
            __syncthreads();
            if (d_half == 0u && is_mirror && active) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t t = tb + i;
                    if (t >= L) continue;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t s = sb + j;
                        if (s < t) s_T[t * T_STR + s] += acc[i][j];
                    }
                }
            }
            __syncthreads();
            if (d_half == 1u && is_mirror && active) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t t = tb + i;
                    if (t >= L) continue;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t s = sb + j;
                        if (s < t) {
                            float dot = s_T[t * T_STR + s] + acc[i][j];
                            s_T[t * T_STR + s] = dot * s_beta[t] * __expf(s_G[t] - s_G[s]);
                        }
                    }
                }
            }
            // Identity-fill diagonal & upper triangle & rows t >= L (disjoint from s < t && t < L)
            for (uint32_t idx = tid; idx < C_MAX * C_MAX; idx += 512u) {
                uint32_t t = idx >> 6;
                uint32_t s = idx & 63u;
                if (s == t) {
                    s_T[t * T_STR + s] = 1.0f;
                } else if (s > t || t >= L) {
                    s_T[t * T_STR + s] = 0.0f;
                }
            }
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 3: Exact 64x64 Lower-Triangular Inversion T = M^{-1} in 5 barriers!
        //         Zero stack spills (`STACK: 0`): Stage 3a operates directly in-place on
        //         conflict-free `s_T[64][65]` using warp-sync shuffles!
        // ------------------------------------------------------------------
        if (warp_id < 4u) {
            const uint32_t b0 = warp_id * 16u;
            const uint32_t s  = lane & 15u;
            for (int t = 1; t < 16; ++t) {
                float m_row = (lane < static_cast<uint32_t>(t)) ? s_T[(b0 + t) * T_STR + b0 + lane] : 0.0f;
                float acc = 0.0f;
                for (int r = 0; r < t; ++r) {
                    float m_tr = __shfl_sync(0xFFFFFFFFu, m_row, r);
                    if (static_cast<int>(s) <= r && lane < 16u) {
                        acc = fmaf(m_tr, s_T[(b0 + r) * T_STR + b0 + s], acc);
                    }
                }
                if (lane < 16u && static_cast<int>(s) < t) {
                    s_T[(b0 + t) * T_STR + b0 + s] = -acc;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Stage 3b: T10 = -T11 @ (M10 @ T00) & T32 = -T33 @ (M32 @ T22), 512 threads = 1 elem/thread!
        {
            const uint32_t blk    = tid >> 8;        // 0 or 1
            const uint32_t base_r = blk ? 48u : 16u;
            const uint32_t base_c = blk ? 32u : 0u;
            const uint32_t r      = (tid >> 4) & 15u;
            const uint32_t c      = tid & 15u;

            float x = 0.0f;
            for (uint32_t k_idx = c; k_idx < 16u; ++k_idx) {
                x = fmaf(s_T[(base_r + r) * T_STR + base_c + k_idx],
                         s_T[(base_c + k_idx) * T_STR + base_c + c], x);
            }
            s_Q[(blk * 16u + r) * 17u + c] = x;
            __syncthreads();

            float tv = 0.0f;
            for (uint32_t k_idx = 0u; k_idx <= r; ++k_idx) {
                tv = fmaf(s_T[(base_r + r) * T_STR + base_r + k_idx],
                          s_Q[(blk * 16u + k_idx) * 17u + c], tv);
            }
            s_T[(base_r + r) * T_STR + base_c + c] = -tv;
        }
        __syncthreads();

        // Stage 3c: 32x32 bottom-left T_bl = -T_bot @ (M_bl @ T_top), 512 threads = 2 elems/thread!
        {
            const uint32_t r  = tid >> 4;          // 0..31
            const uint32_t c0 = (tid & 15u) * 2u;  // 0, 2, ..., 30

            float x0 = 0.0f, x1 = 0.0f;
            for (uint32_t k_idx = c0; k_idx < 32u; ++k_idx) {
                float m_rk = s_T[(32u + r) * T_STR + k_idx];
                x0 = fmaf(m_rk, s_T[k_idx * T_STR + c0], x0);
                if (k_idx >= c0 + 1u) x1 = fmaf(m_rk, s_T[k_idx * T_STR + c0 + 1u], x1);
            }
            s_Q[r * 33u + c0]      = x0;
            s_Q[r * 33u + c0 + 1u] = x1;
            __syncthreads();

            float t0 = 0.0f, t1 = 0.0f;
            for (uint32_t k_idx = 0u; k_idx <= r; ++k_idx) {
                float t_rk = s_T[(32u + r) * T_STR + 32u + k_idx];
                t0 = fmaf(t_rk, s_Q[k_idx * 33u + c0], t0);
                t1 = fmaf(t_rk, s_Q[k_idx * 33u + c0 + 1u], t1);
            }
            s_T[(32u + r) * T_STR + c0]      = -t0;
            s_T[(32u + r) * T_STR + c0 + 1u] = -t1;
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 4: rhs[s, 0..31] = beta[s]*(V[s,v] - expG[s]*<S_prev[v], k_s>)
        //         ZERO global loads! s_K4 and s_U(V) are BOTH resident in SMEM!
        //         4-token batched float4 LDS.128 per warp (2 V-rows/warp).
        // ------------------------------------------------------------------
        for (uint32_t s_beg = 0u; s_beg < L; s_beg += 4u) {
            const uint32_t sl = min(4u, L - s_beg);
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (i < sl) {
                    uint32_t s = s_beg + i;
                    float4 kv = s_K4[s * 32u + swiz_d4(s, lane)];
                    d0[i] = fmaf(s_reg[0][0], kv.x, fmaf(s_reg[0][1], kv.y, fmaf(s_reg[0][2], kv.z, s_reg[0][3] * kv.w)));
                    d1[i] = fmaf(s_reg[1][0], kv.x, fmaf(s_reg[1][1], kv.y, fmaf(s_reg[1][2], kv.z, s_reg[1][3] * kv.w)));
                }
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                d0[i] = warp_reduce_sum(d0[i]);
                d1[i] = warp_reduce_sum(d1[i]);
            }
            if (lane < sl) {
                const uint32_t s  = s_beg + lane;
                const float    bs = s_beta[s];
                const float    eg = s_expG[s];
                const float    v0 = s_U[s * U_STR + v_wbase + 0u];
                const float    v1 = s_U[s * U_STR + v_wbase + 1u];
                s_U[s * U_STR + v_wbase + 0u] = bs * (v0 - eg * d0[lane]);
                s_U[s * U_STR + v_wbase + 1u] = bs * (v1 - eg * d1[lane]);
            }
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 5: U_eff[64, 32] = T[64, 64] @ rhs[64, 32] in-place in s_U
        //         4-row fused loop: loads s_U[s][lane] ONCE for all 4 rows (4x fewer SMEM loads!)
        // ------------------------------------------------------------------
        {
            const uint32_t t0 = warp_id * 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (t0 < L) {
                const uint32_t s_lim = min(t0 + 4u, L);
                const float* tr0 = &s_T[(t0 + 0u) * T_STR];
                const float* tr1 = &s_T[(t0 + 1u) * T_STR];
                const float* tr2 = &s_T[(t0 + 2u) * T_STR];
                const float* tr3 = &s_T[(t0 + 3u) * T_STR];
                #pragma unroll 4
                for (uint32_t s = 0u; s < t0; ++s) {
                    float u = s_U[s * U_STR + lane];
                    a0 = fmaf(tr0[s], u, a0);
                    a1 = fmaf(tr1[s], u, a1);
                    a2 = fmaf(tr2[s], u, a2);
                    a3 = fmaf(tr3[s], u, a3);
                }
                for (uint32_t s = t0; s < s_lim; ++s) {
                    float u = s_U[s * U_STR + lane];
                    if (s <= t0 + 0u) a0 = fmaf(tr0[s], u, a0);
                    if (s <= t0 + 1u) a1 = fmaf(tr1[s], u, a1);
                    if (s <= t0 + 2u) a2 = fmaf(tr2[s], u, a2);
                    if (s <= t0 + 3u) a3 = fmaf(tr3[s], u, a3);
                }
            }
            __syncthreads();
            if (t0 + 0u < L) s_U[(t0 + 0u) * U_STR + lane] = a0;
            if (t0 + 1u < L) s_U[(t0 + 1u) * U_STR + lane] = a1;
            if (t0 + 2u < L) s_U[(t0 + 2u) * U_STR + lane] = a2;
            if (t0 + 3u < L) s_U[(t0 + 3u) * U_STR + lane] = a3;
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 6: Coalesced ONCE-per-chunk load of Q[0..L-1] (in-place L2-normed
        //         into swizzled s_Q4). s_T is now DEAD -> reused as s_A!
        // ------------------------------------------------------------------
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t t = warp_id * 4u + it;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < L) {
                const float* q_t = q_h_base + static_cast<size_t>(chunk_start + t) * qk_token_stride;
                if (vec4_ok) {
                    qv = *reinterpret_cast<const float4*>(q_t + d_off);
                } else {
                    qv.x = (d_off + 0u < d_valid) ? q_t[d_off + 0u] : 0.0f;
                    qv.y = (d_off + 1u < d_valid) ? q_t[d_off + 1u] : 0.0f;
                    qv.z = (d_off + 2u < d_valid) ? q_t[d_off + 2u] : 0.0f;
                    qv.w = (d_off + 3u < d_valid) ? q_t[d_off + 3u] : 0.0f;
                }
            }
            if (do_l2_norm) {
                float sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
                sq = warp_reduce_sum(sq);
                float inv_nq = (t < L) ? (rsqrtf(sq + eps) * q_scale) : 0.0f;
                qv.x *= inv_nq;
                qv.y *= inv_nq;
                qv.z *= inv_nq;
                qv.w *= inv_nq;
            } else if (do_q_scale) {
                qv.x *= q_scale;
                qv.y *= q_scale;
                qv.z *= q_scale;
                qv.w *= q_scale;
            }
            s_Q4[t * 32u + swiz_d4(t, lane)] = qv;
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 7a: Causal intra-chunk attention A = exp(G[t]-G[s]) * (Q @ K^T)
        //          Mirror-folded 512 threads: ALL 512 threads active (8 float4 steps/thread)!
        // ------------------------------------------------------------------
        {
            const uint32_t d_half    = tid >> 8;
            const uint32_t ltid      = tid & 255u;
            const uint32_t raw_tr    = ltid >> 4;
            const uint32_t raw_tc    = ltid & 15u;
            const bool     is_mirror = (raw_tc > raw_tr);
            const uint32_t tr        = is_mirror ? raw_tc : raw_tr;
            const uint32_t tc        = is_mirror ? raw_tr : raw_tc;
            const bool     is_diag   = (tr == tc);
            const uint32_t tb        = tr * 4u;
            const uint32_t sb        = tc * 4u;
            const bool     active    = (tb < L) && (sb < L);
            const uint32_t sw_t      = tr & 7u;
            const uint32_t sw_s      = tc & 7u;

            float acc[4][4] = {};
            if (active) {
                const uint32_t d4_beg  = d_half * 16u + (is_mirror ? 1u : 0u);
                const uint32_t d4_end  = d_half * 16u + 16u;
                const uint32_t d4_step = is_diag ? 1u : 2u;
                for (uint32_t d4 = d4_beg; d4 < d4_end; d4 += d4_step) {
                    const uint32_t col_t = d4 ^ sw_t;
                    const uint32_t col_s = d4 ^ sw_s;
                    float4 qt0 = s_Q4[(tb + 0u) * 32u + col_t];
                    float4 qt1 = s_Q4[(tb + 1u) * 32u + col_t];
                    float4 qt2 = s_Q4[(tb + 2u) * 32u + col_t];
                    float4 qt3 = s_Q4[(tb + 3u) * 32u + col_t];
                    float4 ks0 = s_K4[(sb + 0u) * 32u + col_s];
                    float4 ks1 = s_K4[(sb + 1u) * 32u + col_s];
                    float4 ks2 = s_K4[(sb + 2u) * 32u + col_s];
                    float4 ks3 = s_K4[(sb + 3u) * 32u + col_s];

                    acc[0][0] = fmaf(qt0.x, ks0.x, fmaf(qt0.y, ks0.y, fmaf(qt0.z, ks0.z, fmaf(qt0.w, ks0.w, acc[0][0]))));
                    acc[0][1] = fmaf(qt0.x, ks1.x, fmaf(qt0.y, ks1.y, fmaf(qt0.z, ks1.z, fmaf(qt0.w, ks1.w, acc[0][1]))));
                    acc[0][2] = fmaf(qt0.x, ks2.x, fmaf(qt0.y, ks2.y, fmaf(qt0.z, ks2.z, fmaf(qt0.w, ks2.w, acc[0][2]))));
                    acc[0][3] = fmaf(qt0.x, ks3.x, fmaf(qt0.y, ks3.y, fmaf(qt0.z, ks3.z, fmaf(qt0.w, ks3.w, acc[0][3]))));

                    acc[1][0] = fmaf(qt1.x, ks0.x, fmaf(qt1.y, ks0.y, fmaf(qt1.z, ks0.z, fmaf(qt1.w, ks0.w, acc[1][0]))));
                    acc[1][1] = fmaf(qt1.x, ks1.x, fmaf(qt1.y, ks1.y, fmaf(qt1.z, ks1.z, fmaf(qt1.w, ks1.w, acc[1][1]))));
                    acc[1][2] = fmaf(qt1.x, ks2.x, fmaf(qt1.y, ks2.y, fmaf(qt1.z, ks2.z, fmaf(qt1.w, ks2.w, acc[1][2]))));
                    acc[1][3] = fmaf(qt1.x, ks3.x, fmaf(qt1.y, ks3.y, fmaf(qt1.z, ks3.z, fmaf(qt1.w, ks3.w, acc[1][3]))));

                    acc[2][0] = fmaf(qt2.x, ks0.x, fmaf(qt2.y, ks0.y, fmaf(qt2.z, ks0.z, fmaf(qt2.w, ks0.w, acc[2][0]))));
                    acc[2][1] = fmaf(qt2.x, ks1.x, fmaf(qt2.y, ks1.y, fmaf(qt2.z, ks1.z, fmaf(qt2.w, ks1.w, acc[2][1]))));
                    acc[2][2] = fmaf(qt2.x, ks2.x, fmaf(qt2.y, ks2.y, fmaf(qt2.z, ks2.z, fmaf(qt2.w, ks2.w, acc[2][2]))));
                    acc[2][3] = fmaf(qt2.x, ks3.x, fmaf(qt2.y, ks3.y, fmaf(qt2.z, ks3.z, fmaf(qt2.w, ks3.w, acc[2][3]))));

                    acc[3][0] = fmaf(qt3.x, ks0.x, fmaf(qt3.y, ks0.y, fmaf(qt3.z, ks0.z, fmaf(qt3.w, ks0.w, acc[3][0]))));
                    acc[3][1] = fmaf(qt3.x, ks1.x, fmaf(qt3.y, ks1.y, fmaf(qt3.z, ks1.z, fmaf(qt3.w, ks1.w, acc[3][1]))));
                    acc[3][2] = fmaf(qt3.x, ks2.x, fmaf(qt3.y, ks2.y, fmaf(qt3.z, ks2.z, fmaf(qt3.w, ks2.w, acc[3][2]))));
                    acc[3][3] = fmaf(qt3.x, ks3.x, fmaf(qt3.y, ks3.y, fmaf(qt3.z, ks3.z, fmaf(qt3.w, ks3.w, acc[3][3]))));
                }
            }

            if (d_half == 0u && !is_mirror && active) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t t = tb + i;
                    if (t >= L) continue;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t s = sb + j;
                        if (s <= t) s_T[t * T_STR + s] = acc[i][j];
                    }
                }
            }
            __syncthreads();
            if (d_half == 1u && !is_mirror && active) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t t = tb + i;
                    if (t >= L) continue;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t s = sb + j;
                        if (s <= t) {
                            float val = s_T[t * T_STR + s] + acc[i][j];
                            if (is_diag) val *= __expf(s_G[t] - s_G[s]);
                            s_T[t * T_STR + s] = val;
                        }
                    }
                }
            }
            __syncthreads();
            if (d_half == 0u && is_mirror && active) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t t = tb + i;
                    if (t >= L) continue;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t s = sb + j;
                        if (s <= t) s_T[t * T_STR + s] += acc[i][j];
                    }
                }
            }
            __syncthreads();
            if (d_half == 1u && is_mirror && active) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t t = tb + i;
                    if (t >= L) continue;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t s = sb + j;
                        if (s <= t) {
                            float dot = s_T[t * T_STR + s] + acc[i][j];
                            s_T[t * T_STR + s] = dot * __expf(s_G[t] - s_G[s]);
                        }
                    }
                }
            }
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 7b: Compute prior_o = exp(G[t]) * <S_prev[v], q_t> from resident s_Q4,
        //          hold per-lane in 4 regs -> flush to dead s_Q -> fused Step 7c O write!
        // ------------------------------------------------------------------
        float prior0[2] = {0.0f, 0.0f};
        float prior1[2] = {0.0f, 0.0f};
        for (uint32_t t_beg = 0u; t_beg < L; t_beg += 4u) {
            const uint32_t sl = min(4u, L - t_beg);
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (i < sl) {
                    uint32_t t = t_beg + i;
                    float4 qv = s_Q4[t * 32u + swiz_d4(t, lane)];
                    d0[i] = fmaf(s_reg[0][0], qv.x, fmaf(s_reg[0][1], qv.y, fmaf(s_reg[0][2], qv.z, s_reg[0][3] * qv.w)));
                    d1[i] = fmaf(s_reg[1][0], qv.x, fmaf(s_reg[1][1], qv.y, fmaf(s_reg[1][2], qv.z, s_reg[1][3] * qv.w)));
                }
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                d0[i] = warp_reduce_sum(d0[i]);
                d1[i] = warp_reduce_sum(d1[i]);
            }
            const uint32_t slot = t_beg >> 5; // 0 for 0..31, 1 for 32..63
            const uint32_t t_lo = t_beg & 31u;
            if (lane >= t_lo && lane < t_lo + sl) {
                const uint32_t i  = lane - t_lo;
                const float    eg = s_expG[t_beg + i];
                prior0[slot] = eg * d0[i];
                prior1[slot] = eg * d1[i];
            }
        }
        __syncthreads();

        // Now s_Q is 100% dead -> deposit prior_o[64][33] into s_Q for coalesced Step 7c!
        if (lane < L) {
            s_Q[lane * U_STR + v_wbase + 0u] = prior0[0];
            s_Q[lane * U_STR + v_wbase + 1u] = prior1[0];
        }
        if (lane + 32u < L) {
            s_Q[(lane + 32u) * U_STR + v_wbase + 0u] = prior0[1];
            s_Q[(lane + 32u) * U_STR + v_wbase + 1u] = prior1[1];
        }
        __syncthreads();

        // Step 7c: O[t, v] = prior_o + A @ U_eff (4-row fused, 4x fewer s_U loads + coalesced 128B STG!)
        {
            const uint32_t t0 = warp_id * 4u;
            if (t0 < L) {
                const uint32_t s_lim = min(t0 + 4u, L);
                float a0 = (t0 + 0u < L) ? s_Q[(t0 + 0u) * U_STR + lane] : 0.0f;
                float a1 = (t0 + 1u < L) ? s_Q[(t0 + 1u) * U_STR + lane] : 0.0f;
                float a2 = (t0 + 2u < L) ? s_Q[(t0 + 2u) * U_STR + lane] : 0.0f;
                float a3 = (t0 + 3u < L) ? s_Q[(t0 + 3u) * U_STR + lane] : 0.0f;
                const float* ar0 = &s_T[(t0 + 0u) * T_STR];
                const float* ar1 = &s_T[(t0 + 1u) * T_STR];
                const float* ar2 = &s_T[(t0 + 2u) * T_STR];
                const float* ar3 = &s_T[(t0 + 3u) * T_STR];
                #pragma unroll 4
                for (uint32_t s = 0u; s < t0; ++s) {
                    float u = s_U[s * U_STR + lane];
                    a0 = fmaf(ar0[s], u, a0);
                    a1 = fmaf(ar1[s], u, a1);
                    a2 = fmaf(ar2[s], u, a2);
                    a3 = fmaf(ar3[s], u, a3);
                }
                for (uint32_t s = t0; s < s_lim; ++s) {
                    float u = s_U[s * U_STR + lane];
                    if (s <= t0 + 0u) a0 = fmaf(ar0[s], u, a0);
                    if (s <= t0 + 1u) a1 = fmaf(ar1[s], u, a1);
                    if (s <= t0 + 2u) a2 = fmaf(ar2[s], u, a2);
                    if (s <= t0 + 3u) a3 = fmaf(ar3[s], u, a3);
                }
                if (v_base + lane < value_dim) {
                    if (t0 + 0u < L) o_h_base[static_cast<size_t>(chunk_start + t0 + 0u) * v_token_stride + v_base + lane] = a0;
                    if (t0 + 1u < L) o_h_base[static_cast<size_t>(chunk_start + t0 + 1u) * v_token_stride + v_base + lane] = a1;
                    if (t0 + 2u < L) o_h_base[static_cast<size_t>(chunk_start + t0 + 2u) * v_token_stride + v_base + lane] = a2;
                    if (t0 + 3u < L) o_h_base[static_cast<size_t>(chunk_start + t0 + 3u) * v_token_stride + v_base + lane] = a3;
                }
            }
        }

        // ------------------------------------------------------------------
        // Step 8: Register-tiled outer-product update of S_new[32, 128]:
        //         ZERO global loads! s_K4 and s_U(U_eff) are BOTH in SMEM!
        // ------------------------------------------------------------------
        const float g_end = s_G[L - 1u];
        const float decay_chunk = expf(g_end);
        s_reg[0][0] *= decay_chunk;
        s_reg[0][1] *= decay_chunk;
        s_reg[0][2] *= decay_chunk;
        s_reg[0][3] *= decay_chunk;
        s_reg[1][0] *= decay_chunk;
        s_reg[1][1] *= decay_chunk;
        s_reg[1][2] *= decay_chunk;
        s_reg[1][3] *= decay_chunk;

        if (tid < L) {
            s_beta[tid] = __expf(g_end - s_G[tid]);
        }
        __syncthreads();

        #pragma unroll 4
        for (uint32_t t = 0u; t < L; ++t) {
            float4 kv = s_K4[t * 32u + swiz_d4(t, lane)];
            const float sc = s_beta[t];
            const float u0 = s_U[t * U_STR + v_wbase + 0u] * sc;
            const float u1 = s_U[t * U_STR + v_wbase + 1u] * sc;
            s_reg[0][0] = fmaf(kv.x, u0, s_reg[0][0]);
            s_reg[0][1] = fmaf(kv.y, u0, s_reg[0][1]);
            s_reg[0][2] = fmaf(kv.z, u0, s_reg[0][2]);
            s_reg[0][3] = fmaf(kv.w, u0, s_reg[0][3]);
            s_reg[1][0] = fmaf(kv.x, u1, s_reg[1][0]);
            s_reg[1][1] = fmaf(kv.y, u1, s_reg[1][1]);
            s_reg[1][2] = fmaf(kv.z, u1, s_reg[1][2]);
            s_reg[1][3] = fmaf(kv.w, u1, s_reg[1][3]);
        }
        __syncthreads();
    }

    // Store final recurrent state ONCE after all chunks finish
    #pragma unroll
    for (uint32_t iv = 0u; iv < 2u; ++iv) {
        const uint32_t vg = v_base + v_wbase + iv;
        if (vg < value_dim) {
            float* s_row = state + (static_cast<size_t>(h) * value_dim + vg) * state_size;
            if (vec4_ok) {
                *reinterpret_cast<float4*>(s_row + d_off) =
                    make_float4(s_reg[iv][0], s_reg[iv][1], s_reg[iv][2], s_reg[iv][3]);
            } else {
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (d_off + r < d_valid) {
                        s_row[d_off + r] = s_reg[iv][r];
                    }
                }
            }
        }
    }
}
