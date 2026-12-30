// Oflo v8 Common Kernel: Gated DeltaNet SSM (Qwen4 `qwen4exp` 30 SSM Layers)
//
// Implements:
// 1. Register-only 4-tap Causal Depthwise Conv1d + SiLU (`oflo_deltanet_conv1d_silu_f32`)
//    - STACK:0 LOCAL:0 across SM86/89/100/103/120/121, `float4` weight loads, 4x T-unroll.
// 2. Zero-Barrier Register-Resident Recurrent Decode (`oflo_deltanet_recurrent_decode_f32`)
//    - Direct `LDG.E.128`/`STG.E.128` (`D=128`) and `LDG.E.64`/`STG.E.64` (`D=64`) paths
//      with ZERO `__syncthreads()`, preserving exact `apply_l2_norm` bitfield `(Hk << 16) | 3`.
// 3. Single-Wave 512-Thread Resident-SMEM WY Chunked-Parallel Prefill (`C = 64`)
//    - Grid: (ceil(value_dim / 32), group_count), Block: (512), Dynamic SMEM <= 91,392 B:
//        s_K[64][128] (32 KiB, linear bank-conflict-free for 8-lane `LDS.128` & 32-lane `LDS.128`)
//        s_Q[64][128] (32 KiB, reused as Step 3 scratch & Step 7b/7c prior_o + partial buffer)
//        s_T[64][64]  (16 KiB, 16B XOR-swizzled `swiz_t4`, M -> T = M^{-1} -> A = Q@K^T)
//        s_U[64][32]  ( 8 KiB, 16B XOR-swizzled `swiz_u`, V -> rhs -> U_eff)
//        scalars      (768 B: s_G, s_expG, s_beta) -> Total = 90,880 B <= 91,392 B!
//    - Key architectural optimizations:
//        * Parallel 4-token `LDG.E.128` K/Q/V prefetch with `L == 64` fast path + warp-0
//          parallel Hillis-Steele G prefix scan (1 barrier for all of Step 1).
//        * 8x4 register-tiled `K@K^T` and `Q@K^T` with 8-way warp-internal D-split
//          (4 `float4` steps vs 16), 28-SHFL reduce-scatter, 1 `STS.128`, 1 barrier.
//        * `2x128` full-D state register blocking (`s_reg[2][4]`, `LDG.E.128`/`STG.E.128`)
//          with 8-token 16-dot butterfly reduce-scatter (16 `SHFL.BFLY`, ZERO inter-warp
//          D-merge, ZERO `s_Q` traffic in Step 4, 15 total CTA barriers/chunk!).
//        * 4-warp register-resident analytical 4x4->8x8->16x16 + zero-divergence `float4`/`float2`
//          32x32 & 64x64 triangular inversion (`T = M^{-1}`).
//        * Load-balanced 16-warp 32/36-step `float4` triangular GEMMs in Steps 5 & 7c.
// 4. Fused Single-Launch GPU-Resident Decode Step (`oflo_deltanet_fused_decode_step_f32`)
//    - Parallel Q/K/V 4-tap conv1d + SiLU + L2-norm + 1/sqrt(D) + beta/alpha/dt_bias/ssm_a +
//      2x-pipelined `LDG.E.128` recurrent state update + optional fused RMSNorm*sigmoid(gate).

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"

#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;

namespace {

// 16-byte-preserving bank-conflict-free XOR swizzles for s_T[64][64] and s_U[64][32].
__device__ __forceinline__ uint32_t swiz_t(uint32_t row, uint32_t col) {
    return col ^ ((row & 7u) << 2);
}

__device__ __forceinline__ uint32_t swiz_t2(uint32_t row, uint32_t col2) {
    return col2 ^ ((row & 7u) << 1);
}

__device__ __forceinline__ uint32_t swiz_t4(uint32_t row, uint32_t col4) {
    return col4 ^ (row & 7u);
}

__device__ __forceinline__ uint32_t swiz_u(uint32_t row, uint32_t col) {
    return col ^ ((row & 7u) << 2);
}

__device__ __forceinline__ uint32_t swiz_u2(uint32_t row, uint32_t col2) {
    return col2 ^ ((row & 7u) << 1);
}

__device__ __forceinline__ float silu_f32_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32_dev(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float dot4(const float4& a, const float4& b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float fma_dot4(const float4& a, const float4& b, float acc) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
}

// 4-value warp reduce-scatter + broadcast: reduces 4 partial sums across 32 lanes
// using only 2 + 1 + 1 + 1 + 1 = 6 SHFL.BFLY + 4 SHFL.IDX (vs 20 SHFL.BFLY)!
__device__ __forceinline__ void warp_reduce_sum4(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane) {
    const uint32_t b0 = lane & 1u;
    const uint32_t b1 = (lane >> 1) & 1u;
    float s1_0 = (b0 ? v1 : v0) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? v0 : v1, 1);
    float s1_1 = (b0 ? v3 : v2) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? v2 : v3, 1);
    float s2   = (b1 ? s1_1 : s1_0) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? s1_0 : s1_1, 2);
    s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, 4);
    s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, 8);
    s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, 16);
    v0 = __shfl_sync(0xFFFFFFFFu, s2, 0);
    v1 = __shfl_sync(0xFFFFFFFFu, s2, 1);
    v2 = __shfl_sync(0xFFFFFFFFu, s2, 2);
    v3 = __shfl_sync(0xFFFFFFFFu, s2, 3);
}

// 8-lane butterfly reduce-scatter: 8x4 accumulators per lane -> 4 outputs (row = d_lane, c = 0..3)
// using only 16 + 8 + 4 = 28 SHFL.BFLY (0.875 shuffles per output!).
__device__ __forceinline__ void reduce_scatter_8x4(
    const float acc[8][4],
    uint32_t d_lane,
    float out_row[4]) {
    const uint32_t b0 = d_lane & 1u;
    const uint32_t b1 = (d_lane >> 1) & 1u;
    const uint32_t b2 = (d_lane >> 2) & 1u;

    float s1[4][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float keep = b0 ? acc[2 * q + 1][c] : acc[2 * q][c];
            float send = b0 ? acc[2 * q][c]     : acc[2 * q + 1][c];
            s1[q][c] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 1);
        }
    }

    float s2[2][4];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float keep = b1 ? s1[2 * q + 1][c] : s1[2 * q][c];
            float send = b1 ? s1[2 * q][c]     : s1[2 * q + 1][c];
            s2[q][c] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 2);
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float keep = b2 ? s2[1][c] : s2[0][c];
        float send = b2 ? s2[0][c] : s2[1][c];
        out_row[c] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 4);
    }
}

// 32-lane 16-value butterfly reduce-scatter: 16 values per lane -> BOTH lane (l & 15)
// and lane (16 + (l & 15)) receive exact full 32-lane sum of element (l & 15),
// using only 8 + 4 + 2 + 1 + 1 = 16 SHFL.BFLY (1.0 shuffle/dot, 0 FSEL on final stage!).
__device__ __forceinline__ float reduce_scatter_16_to_32(const float d[16], uint32_t lane) {
    const uint32_t b0 = lane & 1u;
    const uint32_t b1 = (lane >> 1) & 1u;
    const uint32_t b2 = (lane >> 2) & 1u;
    const uint32_t b3 = (lane >> 3) & 1u;

    float s1[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        float keep = b0 ? d[2 * q + 1] : d[2 * q];
        float send = b0 ? d[2 * q]     : d[2 * q + 1];
        s1[q] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 1);
    }

    float s2[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float keep = b1 ? s1[2 * q + 1] : s1[2 * q];
        float send = b1 ? s1[2 * q]     : s1[2 * q + 1];
        s2[q] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 2);
    }

    float s3[2];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        float keep = b2 ? s2[2 * q + 1] : s2[2 * q];
        float send = b2 ? s2[2 * q]     : s2[2 * q + 1];
        s3[q] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 4);
    }

    float keep = b3 ? s3[1] : s3[0];
    float send = b3 ? s3[0] : s3[1];
    float s4 = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 8);
    return s4 + __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Fused Causal Depthwise Conv1d (kernel_size <= 4) + SiLU
//    Zero register spills (`STACK:0 LOCAL:0`) on SM86/89/100/103/120/121!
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

    const float b = (bias != nullptr) ? bias[c] : 0.0f;
    const size_t ch_stride = static_cast<size_t>(channels);

    // Fast path: Qwen4 exact 4-tap causal depthwise conv1d (kernel_size == 4)
    if (kernel_size == 4u) {
        const float* w_ptr = weight + static_cast<size_t>(c) * 4u;
        float w0, w1, w2, w3;
        if ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u) {
            float4 wv = *reinterpret_cast<const float4*>(w_ptr);
            w0 = wv.x;
            w1 = wv.y;
            w2 = wv.z;
            w3 = wv.w;
        } else {
            w0 = w_ptr[0];
            w1 = w_ptr[1];
            w2 = w_ptr[2];
            w3 = w_ptr[3];
        }

        float* st_ptr = conv_state + static_cast<size_t>(c) * 3u;
        float h0 = st_ptr[0];
        float h1 = st_ptr[1];
        float h2 = st_ptr[2];

        const float* x_ptr = x + c;
        float*       o_ptr = out + c;

        if (seq_len == 1u) {
            const float cur = *x_ptr;
            float acc = fmaf(cur, w3, fmaf(h2, w2, fmaf(h1, w1, fmaf(h0, w0, b))));
            if (apply_silu) acc = silu_f32_dev(acc);
            *o_ptr = acc;
            st_ptr[0] = h1;
            st_ptr[1] = h2;
            st_ptr[2] = cur;
            return;
        }

        uint32_t t = 0u;
        for (; t + 3u < seq_len; t += 4u) {
            const float x0 = x_ptr[static_cast<size_t>(t + 0u) * ch_stride];
            const float x1 = x_ptr[static_cast<size_t>(t + 1u) * ch_stride];
            const float x2 = x_ptr[static_cast<size_t>(t + 2u) * ch_stride];
            const float x3 = x_ptr[static_cast<size_t>(t + 3u) * ch_stride];

            float a0 = fmaf(x0, w3, fmaf(h2, w2, fmaf(h1, w1, fmaf(h0, w0, b))));
            float a1 = fmaf(x1, w3, fmaf(x0, w2, fmaf(h2, w1, fmaf(h1, w0, b))));
            float a2 = fmaf(x2, w3, fmaf(x1, w2, fmaf(x0, w1, fmaf(h2, w0, b))));
            float a3 = fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, fmaf(x0, w0, b))));

            if (apply_silu) {
                a0 = silu_f32_dev(a0);
                a1 = silu_f32_dev(a1);
                a2 = silu_f32_dev(a2);
                a3 = silu_f32_dev(a3);
            }

            o_ptr[static_cast<size_t>(t + 0u) * ch_stride] = a0;
            o_ptr[static_cast<size_t>(t + 1u) * ch_stride] = a1;
            o_ptr[static_cast<size_t>(t + 2u) * ch_stride] = a2;
            o_ptr[static_cast<size_t>(t + 3u) * ch_stride] = a3;

            h0 = x1;
            h1 = x2;
            h2 = x3;
        }
        for (; t < seq_len; ++t) {
            const float cur = x_ptr[static_cast<size_t>(t) * ch_stride];
            float acc = fmaf(cur, w3, fmaf(h2, w2, fmaf(h1, w1, fmaf(h0, w0, b))));
            if (apply_silu) acc = silu_f32_dev(acc);
            o_ptr[static_cast<size_t>(t) * ch_stride] = acc;
            h0 = h1;
            h1 = h2;
            h2 = cur;
        }

        st_ptr[0] = h0;
        st_ptr[1] = h1;
        st_ptr[2] = h2;
        return;
    }

    // General scalar-register fallback for kernel_size in {1, 2, 3} (zero local array spills!)
    const uint32_t km1 = (kernel_size > 1u) ? (kernel_size - 1u) : 0u;
    const float* w_ptr = weight + static_cast<size_t>(c) * kernel_size;
    float* st_ptr = conv_state + static_cast<size_t>(c) * km1;

    const float w0 = (kernel_size >= 1u) ? w_ptr[0] : 0.0f;
    const float w1 = (kernel_size >= 2u) ? w_ptr[1] : 0.0f;
    const float w2 = (kernel_size >= 3u) ? w_ptr[2] : 0.0f;

    float h0 = (km1 >= 1u) ? st_ptr[0] : 0.0f;
    float h1 = (km1 >= 2u) ? st_ptr[1] : 0.0f;

    for (uint32_t t = 0u; t < seq_len; ++t) {
        const float cur = x[static_cast<size_t>(t) * ch_stride + c];
        float acc = b;
        if (km1 == 0u) {
            acc = fmaf(cur, w0, acc);
        } else if (km1 == 1u) {
            acc = fmaf(cur, w1, fmaf(h0, w0, acc));
            h0 = cur;
        } else {
            acc = fmaf(cur, w2, fmaf(h1, w1, fmaf(h0, w0, acc)));
            h0 = h1;
            h1 = cur;
        }
        if (apply_silu) acc = silu_f32_dev(acc);
        out[static_cast<size_t>(t) * ch_stride + c] = acc;
    }

    if (km1 >= 1u) st_ptr[0] = h0;
    if (km1 >= 2u) st_ptr[1] = h1;
}

// ---------------------------------------------------------------------------
// 2. Zero-Barrier Register-Resident Recurrent Decode Kernel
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
    if (h >= group_count || seq_len == 0u) return;

    // Exact `apply_l2_norm` bitfield:
    //   bit 0 (0x1): L2-normalize Q and K (`rsqrt(sum_sq + eps)`)
    //   bit 1 (0x2): scale Q by `1 / sqrt(state_size)`
    //   bits [16..31]: optional `qk_groups` (`h_qk = h % qk_groups`, e.g. `(16 << 16) | 3`)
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

    // Fast path 1: Qwen4 exact D = 128 (`LDG.E.128` / `STG.E.128`, ZERO SMEM, ZERO CTA barriers!)
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(q) |
          reinterpret_cast<uintptr_t>(k) |
          reinterpret_cast<uintptr_t>(state)) & 15u) == 0u;
    if (state_size == 128u && aligned16) {
        if (j >= value_dim) return;

        float4* s_row4 = reinterpret_cast<float4*>(
            state + (static_cast<size_t>(h) * value_dim + j) * 128u);
        float4 sv = s_row4[lane];

        const size_t qk_stride4 = static_cast<size_t>(qk_groups) * 32u;
        const size_t v_stride   = static_cast<size_t>(group_count) * value_dim;
        const float4* q_base4   = reinterpret_cast<const float4*>(q) + static_cast<size_t>(h_qk) * 32u;
        const float4* k_base4   = reinterpret_cast<const float4*>(k) + static_cast<size_t>(h_qk) * 32u;
        const float*  v_base    = v + static_cast<size_t>(h) * value_dim + j;
        float*        o_base    = out + static_cast<size_t>(h) * value_dim + j;
        const float*  b_base    = beta + h;
        const float*  g_base    = decay + h;

        for (uint32_t t = 0u; t < seq_len; ++t) {
            float4 qv = __ldg(q_base4 + static_cast<size_t>(t) * qk_stride4 + lane);
            float4 kv = __ldg(k_base4 + static_cast<size_t>(t) * qk_stride4 + lane);

            const float alpha_t = expf(g_base[static_cast<size_t>(t) * group_count]);
            const float beta_t  = b_base[static_cast<size_t>(t) * group_count];
            const float v_tj    = v_base[static_cast<size_t>(t) * v_stride];

            if (do_l2_norm) {
                float sq = warp_reduce_sum(dot4(qv, qv));
                float sk = warp_reduce_sum(dot4(kv, kv));
                const float inv_nq = rsqrtf(sq + eps) * q_scale;
                const float inv_nk = rsqrtf(sk + eps);
                qv.x *= inv_nq; qv.y *= inv_nq; qv.z *= inv_nq; qv.w *= inv_nq;
                kv.x *= inv_nk; kv.y *= inv_nk; kv.z *= inv_nk; kv.w *= inv_nk;
            } else if (do_q_scale) {
                qv.x *= q_scale; qv.y *= q_scale; qv.z *= q_scale; qv.w *= q_scale;
            }

            sv.x *= alpha_t;
            sv.y *= alpha_t;
            sv.z *= alpha_t;
            sv.w *= alpha_t;

            const float v_hat = warp_reduce_sum(dot4(sv, kv));
            const float delta = beta_t * (v_tj - v_hat);

            sv.x = fmaf(kv.x, delta, sv.x);
            sv.y = fmaf(kv.y, delta, sv.y);
            sv.z = fmaf(kv.z, delta, sv.z);
            sv.w = fmaf(kv.w, delta, sv.w);

            const float o_tj = warp_reduce_sum(dot4(sv, qv));
            if (lane == 0u) {
                o_base[static_cast<size_t>(t) * v_stride] = o_tj;
            }
        }

        s_row4[lane] = sv;
        return;
    }

    // Fast path 2: D = 64 (`LDG.E.64` / `STG.E.64`, ZERO SMEM, ZERO CTA barriers!)
    const bool aligned8 =
        ((reinterpret_cast<uintptr_t>(q) |
          reinterpret_cast<uintptr_t>(k) |
          reinterpret_cast<uintptr_t>(state)) & 7u) == 0u;
    if (state_size == 64u && aligned8) {
        if (j >= value_dim) return;

        float2* s_row2 = reinterpret_cast<float2*>(
            state + (static_cast<size_t>(h) * value_dim + j) * 64u);
        float2 sv = s_row2[lane];

        const size_t qk_stride2 = static_cast<size_t>(qk_groups) * 32u;
        const size_t v_stride   = static_cast<size_t>(group_count) * value_dim;
        const float2* q_base2   = reinterpret_cast<const float2*>(q) + static_cast<size_t>(h_qk) * 32u;
        const float2* k_base2   = reinterpret_cast<const float2*>(k) + static_cast<size_t>(h_qk) * 32u;
        const float*  v_base    = v + static_cast<size_t>(h) * value_dim + j;
        float*        o_base    = out + static_cast<size_t>(h) * value_dim + j;
        const float*  b_base    = beta + h;
        const float*  g_base    = decay + h;

        for (uint32_t t = 0u; t < seq_len; ++t) {
            float2 qv = __ldg(q_base2 + static_cast<size_t>(t) * qk_stride2 + lane);
            float2 kv = __ldg(k_base2 + static_cast<size_t>(t) * qk_stride2 + lane);

            const float alpha_t = expf(g_base[static_cast<size_t>(t) * group_count]);
            const float beta_t  = b_base[static_cast<size_t>(t) * group_count];
            const float v_tj    = v_base[static_cast<size_t>(t) * v_stride];

            if (do_l2_norm) {
                float sq = warp_reduce_sum(fmaf(qv.x, qv.x, qv.y * qv.y));
                float sk = warp_reduce_sum(fmaf(kv.x, kv.x, kv.y * kv.y));
                const float inv_nq = rsqrtf(sq + eps) * q_scale;
                const float inv_nk = rsqrtf(sk + eps);
                qv.x *= inv_nq; qv.y *= inv_nq;
                kv.x *= inv_nk; kv.y *= inv_nk;
            } else if (do_q_scale) {
                qv.x *= q_scale; qv.y *= q_scale;
            }

            sv.x *= alpha_t;
            sv.y *= alpha_t;

            const float v_hat = warp_reduce_sum(fmaf(sv.x, kv.x, sv.y * kv.y));
            const float delta = beta_t * (v_tj - v_hat);

            sv.x = fmaf(kv.x, delta, sv.x);
            sv.y = fmaf(kv.y, delta, sv.y);

            const float o_tj = warp_reduce_sum(fmaf(sv.x, qv.x, sv.y * qv.y));
            if (lane == 0u) {
                o_base[static_cast<size_t>(t) * v_stride] = o_tj;
            }
        }

        s_row2[lane] = sv;
        return;
    }

    // General fallback for arbitrary state_size <= 256
    __shared__ float s_q[256];
    __shared__ float s_k[256];

    float s_reg[8];
    const uint32_t chunks = (state_size + 31u) >> 5;
    float* s_row = state + (static_cast<size_t>(h) * value_dim + j) * state_size;

    if (j < value_dim) {
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint32_t idx = lane + r * 32u;
            s_reg[r] = (r < chunks && idx < state_size) ? s_row[idx] : 0.0f;
        }
    }

    for (uint32_t t = 0u; t < seq_len; ++t) {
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
            for (uint32_t r = 0u; r < 8u; ++r) {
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
            for (uint32_t r = 0u; r < 8u; ++r) {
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
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint32_t idx = lane + r * 32u;
            if (r < chunks && idx < state_size) {
                s_row[idx] = s_reg[r];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Single-Wave 512-Thread Resident-SMEM WY Chunked-Parallel Prefill (C = 64)
//    Grid:  (ceil(value_dim / 32), group_count), Block: (512)
//    Dynamic SMEM used: 90,880 B <= 91,392 B (exact match for dispatch.rs)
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
    constexpr uint32_t C_MAX   = 64u;
    constexpr uint32_t V_TILE  = 32u;
    constexpr uint32_t D_MAX   = 128u;
    constexpr uint32_t P_STR   = 34u; // bank-conflict-free stride for prior_o in s_Q

    const uint32_t v_base = blockIdx.x * V_TILE;
    const uint32_t h      = blockIdx.y;
    if (h >= group_count || v_base >= value_dim || seq_len == 0u) return;

    const uint32_t tid     = threadIdx.x;  // 0..511
    const uint32_t warp_id = tid >> 5;     // 0..15
    const uint32_t lane    = tid & 31u;    // 0..31
    const uint32_t d_valid = min(state_size, D_MAX);

    // 2x128 full-D state blocking across 16 warps:
    //   warp_id = 0..15 -> 2 V-rows/warp (`v_wbase = warp_id * 2`)
    //   lane    = 0..31 -> 4 D-cols/lane (`d_off = lane * 4`)
    // Each thread holds `s_reg[2]` as two `float4` (8 FP32 regs, 128-bit coalesced state R/W),
    // giving ZERO inter-warp D-merge in Steps 4 & 7b and 16-SHFL reduce-scatter (5x fewer SHFLs)!
    const uint32_t v_wbase = warp_id * 2u;
    const uint32_t d_off   = lane * 4u;

    const bool qk_vec4_ok =
        ((state_size & 3u) == 0u) &&
        (d_off + 4u <= d_valid) &&
        (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)) & 15u) == 0u);
    const bool st_vec4_ok =
        ((state_size & 3u) == 0u) &&
        (d_off + 4u <= d_valid) &&
        ((reinterpret_cast<uintptr_t>(state) & 15u) == 0u);
    const bool v_full_ok = (v_base + lane < value_dim);

    // Precompute Step 2 / Step 7a tile geometry ONCE outside the chunk loop!
    // Warps 0..13 (448 threads) -> 56 strictly-lower 8x4 tiles x 8 D-split lanes
    // Warps 14..15 (64 threads) ->  8 diagonal 8x8 blocks      x 8 D-split lanes
    const uint32_t d_lane = lane & 7u;
    uint32_t tb84 = 0u, sb84 = 0u;
    if (warp_id < 14u) {
        const uint32_t tile_id = warp_id * 4u + (lane >> 3); // 0..55
        const uint32_t p  = tile_id >> 1;                    // 0..27
        const uint32_t tr = 1u + (p >= 1u) + (p >= 3u) + (p >= 6u) +
                            (p >= 10u) + (p >= 15u) + (p >= 21u);
        const uint32_t tc = ((p - ((tr * (tr - 1u)) >> 1)) << 1) | (tile_id & 1u);
        tb84 = tr * 8u;
        sb84 = tc * 4u;
    } else {
        const uint32_t diag_blk = (warp_id - 14u) * 4u + (lane >> 3); // 0..7
        tb84 = diag_blk * 8u;
        sb84 = tb84;
    }
    const uint32_t d4_iters = (d_valid + 31u) >> 5; // 4 for D=128, 2 for D=64

    // 90,880 B dynamic SMEM (<= 91,392 B allocated by dispatch.rs, 16-byte aligned!)
    extern __shared__ float smem[];
    float4* s_K4   = reinterpret_cast<float4*>(smem);               // [64][32] float4 = 32,768 B
    float4* s_Q4   = s_K4 + C_MAX * 32u;                            // [64][32] float4 = 32,768 B
    float*  s_Q    = reinterpret_cast<float*>(s_Q4);                // reused scratch (8,192 floats)
    float2* s_Q2   = reinterpret_cast<float2*>(s_Q4);
    float4* s_T4   = s_Q4 + C_MAX * 32u;                            // [64][16] float4 = 16,384 B
    float*  s_T    = reinterpret_cast<float*>(s_T4);
    float2* s_T2   = reinterpret_cast<float2*>(s_T4);
    float4* s_U4   = s_T4 + C_MAX * 16u;                            // [64][8]  float4 =  8,192 B
    float*  s_U    = reinterpret_cast<float*>(s_U4);
    float2* s_U2   = reinterpret_cast<float2*>(s_U4);
    float*  s_G    = reinterpret_cast<float*>(s_U4 + C_MAX * 8u);   // [64]            =    256 B
    float*  s_expG = s_G + C_MAX;                                   // [64]            =    256 B
    float*  s_beta = s_expG + C_MAX;                                // [64]            =    256 B

    // Load recurrent state slice S[h, v_base + warp_id*2..+1, lane*4..+3] ONCE via LDG.E.128!
    float4 s_reg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s_reg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    {
        const uint32_t vg0 = v_base + v_wbase + 0u;
        const uint32_t vg1 = v_base + v_wbase + 1u;
        if (vg0 < value_dim) {
            const float* r0 = state + (static_cast<size_t>(h) * value_dim + vg0) * state_size;
            if (st_vec4_ok) {
                s_reg0 = *reinterpret_cast<const float4*>(r0 + d_off);
            } else {
                s_reg0.x = (d_off + 0u < d_valid) ? r0[d_off + 0u] : 0.0f;
                s_reg0.y = (d_off + 1u < d_valid) ? r0[d_off + 1u] : 0.0f;
                s_reg0.z = (d_off + 2u < d_valid) ? r0[d_off + 2u] : 0.0f;
                s_reg0.w = (d_off + 3u < d_valid) ? r0[d_off + 3u] : 0.0f;
            }
        }
        if (vg1 < value_dim) {
            const float* r1 = state + (static_cast<size_t>(h) * value_dim + vg1) * state_size;
            if (st_vec4_ok) {
                s_reg1 = *reinterpret_cast<const float4*>(r1 + d_off);
            } else {
                s_reg1.x = (d_off + 0u < d_valid) ? r1[d_off + 0u] : 0.0f;
                s_reg1.y = (d_off + 1u < d_valid) ? r1[d_off + 1u] : 0.0f;
                s_reg1.z = (d_off + 2u < d_valid) ? r1[d_off + 2u] : 0.0f;
                s_reg1.w = (d_off + 3u < d_valid) ? r1[d_off + 3u] : 0.0f;
            }
        }
    }

    // Exact `apply_l2_norm` bitfield (matches recurrent_decode):
    //   bit 0 (0x1): L2-normalize Q/K (`rsqrt(sum_sq + eps)`),
    //   bit 1 (0x2): scale Q by `1 / sqrt(state_size)`,
    //   bits [16..31]: optional `qk_groups` (`h_qk = h % qk_groups`, e.g. `(16 << 16) | 3`).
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

    const uint32_t rs_tok  = lane & 7u;         // 0..7
    const uint32_t rs_viv  = (lane >> 3) & 1u;  // 0 or 1
    const uint32_t rs_slot = lane >> 4;         // 0 or 1

    for (uint32_t chunk_start = 0u; chunk_start < seq_len; chunk_start += C_MAX) {
        const uint32_t L = min(C_MAX, seq_len - chunk_start);
        const bool full_chunk = (L == C_MAX);

        // ------------------------------------------------------------------
        // Step 1: Parallel 4-token LDG.E.128 K/V prefetch (4x MLP, zero serial
        //         load stalls!) + 6-SHFL L2-norm + warp-0 Hillis-Steele G scan
        //         + expG + beta in ONE SINGLE BARRIER!
        // ------------------------------------------------------------------
        if (warp_id == 0u) {
            const uint32_t t0 = lane;
            const uint32_t t1 = lane + 32u;
            float g0 = (t0 < L) ? decay[static_cast<size_t>(chunk_start + t0) * group_count + h] : 0.0f;
            float g1 = (t1 < L) ? decay[static_cast<size_t>(chunk_start + t1) * group_count + h] : 0.0f;
            float b0 = (t0 < L) ? beta[static_cast<size_t>(chunk_start + t0) * group_count + h]  : 0.0f;
            float b1 = (t1 < L) ? beta[static_cast<size_t>(chunk_start + t1) * group_count + h]  : 0.0f;

            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float vg0 = __shfl_up_sync(0xFFFFFFFFu, g0, off);
                float vg1 = __shfl_up_sync(0xFFFFFFFFu, g1, off);
                if (lane >= static_cast<uint32_t>(off)) {
                    g0 += vg0;
                    g1 += vg1;
                }
            }
            const float g0_tot = __shfl_sync(0xFFFFFFFFu, g0, 31);
            g1 += g0_tot;

            s_G[t0]    = g0;
            s_G[t1]    = g1;
            s_expG[t0] = (t0 < L) ? expf(g0) : 0.0f;
            s_expG[t1] = (t1 < L) ? expf(g1) : 0.0f;
            s_beta[t0] = b0;
            s_beta[t1] = b1;
        }

        {
            const uint32_t t0 = warp_id * 4u;
            float4 kv0, kv1, kv2, kv3;
            float  v0, v1, v2, v3;
            if (full_chunk && qk_vec4_ok && v_full_ok) {
                const float* kp0 = k_h_base + static_cast<size_t>(chunk_start + t0 + 0u) * qk_token_stride + d_off;
                const float* kp1 = k_h_base + static_cast<size_t>(chunk_start + t0 + 1u) * qk_token_stride + d_off;
                const float* kp2 = k_h_base + static_cast<size_t>(chunk_start + t0 + 2u) * qk_token_stride + d_off;
                const float* kp3 = k_h_base + static_cast<size_t>(chunk_start + t0 + 3u) * qk_token_stride + d_off;
                kv0 = __ldg(reinterpret_cast<const float4*>(kp0));
                kv1 = __ldg(reinterpret_cast<const float4*>(kp1));
                kv2 = __ldg(reinterpret_cast<const float4*>(kp2));
                kv3 = __ldg(reinterpret_cast<const float4*>(kp3));
                const uint32_t vc = v_base + lane;
                v0 = __ldg(v_h_base + static_cast<size_t>(chunk_start + t0 + 0u) * v_token_stride + vc);
                v1 = __ldg(v_h_base + static_cast<size_t>(chunk_start + t0 + 1u) * v_token_stride + vc);
                v2 = __ldg(v_h_base + static_cast<size_t>(chunk_start + t0 + 2u) * v_token_stride + vc);
                v3 = __ldg(v_h_base + static_cast<size_t>(chunk_start + t0 + 3u) * v_token_stride + vc);
            } else {
                auto load_k = [&](uint32_t t) -> float4 {
                    if (t >= L) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const float* kp = k_h_base + static_cast<size_t>(chunk_start + t) * qk_token_stride;
                    if (qk_vec4_ok) return *reinterpret_cast<const float4*>(kp + d_off);
                    return make_float4(
                        (d_off + 0u < d_valid) ? kp[d_off + 0u] : 0.0f,
                        (d_off + 1u < d_valid) ? kp[d_off + 1u] : 0.0f,
                        (d_off + 2u < d_valid) ? kp[d_off + 2u] : 0.0f,
                        (d_off + 3u < d_valid) ? kp[d_off + 3u] : 0.0f);
                };
                auto load_v = [&](uint32_t t) -> float {
                    return (t < L && v_full_ok)
                        ? v_h_base[static_cast<size_t>(chunk_start + t) * v_token_stride + v_base + lane]
                        : 0.0f;
                };
                kv0 = load_k(t0 + 0u); kv1 = load_k(t0 + 1u);
                kv2 = load_k(t0 + 2u); kv3 = load_k(t0 + 3u);
                v0  = load_v(t0 + 0u); v1  = load_v(t0 + 1u);
                v2  = load_v(t0 + 2u); v3  = load_v(t0 + 3u);
            }

            if (do_l2_norm) {
                float sk0 = dot4(kv0, kv0), sk1 = dot4(kv1, kv1);
                float sk2 = dot4(kv2, kv2), sk3 = dot4(kv3, kv3);
                warp_reduce_sum4(sk0, sk1, sk2, sk3, lane);
                const float n0 = (t0 + 0u < L) ? rsqrtf(sk0 + eps) : 0.0f;
                const float n1 = (t0 + 1u < L) ? rsqrtf(sk1 + eps) : 0.0f;
                const float n2 = (t0 + 2u < L) ? rsqrtf(sk2 + eps) : 0.0f;
                const float n3 = (t0 + 3u < L) ? rsqrtf(sk3 + eps) : 0.0f;
                kv0.x *= n0; kv0.y *= n0; kv0.z *= n0; kv0.w *= n0;
                kv1.x *= n1; kv1.y *= n1; kv1.z *= n1; kv1.w *= n1;
                kv2.x *= n2; kv2.y *= n2; kv2.z *= n2; kv2.w *= n2;
                kv3.x *= n3; kv3.y *= n3; kv3.z *= n3; kv3.w *= n3;
            }
            s_K4[(t0 + 0u) * 32u + lane] = kv0;
            s_K4[(t0 + 1u) * 32u + lane] = kv1;
            s_K4[(t0 + 2u) * 32u + lane] = kv2;
            s_K4[(t0 + 3u) * 32u + lane] = kv3;

            s_U[(t0 + 0u) * 32u + swiz_u(t0 + 0u, lane)] = v0;
            s_U[(t0 + 1u) * 32u + swiz_u(t0 + 1u, lane)] = v1;
            s_U[(t0 + 2u) * 32u + swiz_u(t0 + 2u, lane)] = v2;
            s_U[(t0 + 3u) * 32u + swiz_u(t0 + 3u, lane)] = v3;
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 2: M = I + strictly_lower(beta * exp(G[t]-G[s]) * (K @ K^T))
        //         8x4 register-tiled, 8-way warp-internal D-split (4 iters vs 16!),
        //         0 bank conflicts, 28-SHFL reduce-scatter, 1 STS.128, 1 barrier!
        // ------------------------------------------------------------------
        if (warp_id < 14u) {
            float acc[8][4] = {};
            if (tb84 < L) {
                #pragma unroll 1
                for (uint32_t it = 0u; it < d4_iters; ++it) {
                    const uint32_t d4 = d_lane + it * 8u;
                    const float4 ks0 = s_K4[(sb84 + 0u) * 32u + d4];
                    const float4 ks1 = s_K4[(sb84 + 1u) * 32u + d4];
                    const float4 ks2 = s_K4[(sb84 + 2u) * 32u + d4];
                    const float4 ks3 = s_K4[(sb84 + 3u) * 32u + d4];

                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const float4 kt = s_K4[(tb84 + r) * 32u + d4];
                        acc[r][0] = fma_dot4(kt, ks0, acc[r][0]);
                        acc[r][1] = fma_dot4(kt, ks1, acc[r][1]);
                        acc[r][2] = fma_dot4(kt, ks2, acc[r][2]);
                        acc[r][3] = fma_dot4(kt, ks3, acc[r][3]);
                    }
                }
            }

            float res[4];
            reduce_scatter_8x4(acc, d_lane, res);

            const uint32_t t = tb84 + d_lane;
            float4 out4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < L) {
                const float bt = s_beta[t];
                const float gt = s_G[t];
                const float4 gs = *reinterpret_cast<const float4*>(&s_G[sb84]);
                out4.x = res[0] * bt * expf(gt - gs.x);
                out4.y = res[1] * bt * expf(gt - gs.y);
                out4.z = res[2] * bt * expf(gt - gs.z);
                out4.w = res[3] * bt * expf(gt - gs.w);
            }
            s_T4[t * 16u + swiz_t4(t, sb84 >> 2)] = out4;
        } else {
            // Warps 14..15: 8 diagonal 8x8 blocks (28 strictly-lower dots packed in acc[8][4])
            float acc[8][4] = {};
            if (tb84 < L) {
                #pragma unroll 1
                for (uint32_t it = 0u; it < d4_iters; ++it) {
                    const uint32_t d4 = d_lane + it * 8u;
                    const float4 k0 = s_K4[(tb84 + 0u) * 32u + d4];
                    const float4 k1 = s_K4[(tb84 + 1u) * 32u + d4];
                    const float4 k2 = s_K4[(tb84 + 2u) * 32u + d4];
                    const float4 k3 = s_K4[(tb84 + 3u) * 32u + d4];
                    const float4 k4 = s_K4[(tb84 + 4u) * 32u + d4];
                    const float4 k5 = s_K4[(tb84 + 5u) * 32u + d4];
                    const float4 k6 = s_K4[(tb84 + 6u) * 32u + d4];
                    const float4 k7 = s_K4[(tb84 + 7u) * 32u + d4];

                    acc[1][0] = fma_dot4(k1, k0, acc[1][0]);
                    acc[2][0] = fma_dot4(k2, k0, acc[2][0]);
                    acc[2][1] = fma_dot4(k2, k1, acc[2][1]);
                    acc[3][0] = fma_dot4(k3, k0, acc[3][0]);
                    acc[3][1] = fma_dot4(k3, k1, acc[3][1]);
                    acc[3][2] = fma_dot4(k3, k2, acc[3][2]);
                    acc[4][0] = fma_dot4(k4, k0, acc[4][0]);
                    acc[4][1] = fma_dot4(k4, k1, acc[4][1]);
                    acc[4][2] = fma_dot4(k4, k2, acc[4][2]);
                    acc[4][3] = fma_dot4(k4, k3, acc[4][3]);
                    acc[5][0] = fma_dot4(k5, k0, acc[5][0]);
                    acc[5][1] = fma_dot4(k5, k1, acc[5][1]);
                    acc[5][2] = fma_dot4(k5, k2, acc[5][2]);
                    acc[5][3] = fma_dot4(k5, k3, acc[5][3]);
                    acc[6][0] = fma_dot4(k6, k0, acc[6][0]);
                    acc[6][1] = fma_dot4(k6, k1, acc[6][1]);
                    acc[6][2] = fma_dot4(k6, k2, acc[6][2]);
                    acc[6][3] = fma_dot4(k6, k3, acc[6][3]);
                    acc[7][0] = fma_dot4(k7, k0, acc[7][0]);
                    acc[7][1] = fma_dot4(k7, k1, acc[7][1]);
                    acc[7][2] = fma_dot4(k7, k2, acc[7][2]);
                    acc[7][3] = fma_dot4(k7, k3, acc[7][3]);

                    acc[0][1] = fma_dot4(k5, k4, acc[0][1]);
                    acc[0][2] = fma_dot4(k6, k4, acc[0][2]);
                    acc[0][3] = fma_dot4(k6, k5, acc[0][3]);
                    acc[1][2] = fma_dot4(k7, k4, acc[1][2]);
                    acc[1][3] = fma_dot4(k7, k5, acc[1][3]);
                    acc[2][3] = fma_dot4(k7, k6, acc[2][3]);
                }
            }

            float res[4];
            reduce_scatter_8x4(acc, d_lane, res);

            const int grp_base = static_cast<int>(lane & ~7u);
            const float d54 = __shfl_sync(0xFFFFFFFFu, res[1], grp_base + 0);
            const float d64 = __shfl_sync(0xFFFFFFFFu, res[2], grp_base + 0);
            const float d65 = __shfl_sync(0xFFFFFFFFu, res[3], grp_base + 0);
            const float d74 = __shfl_sync(0xFFFFFFFFu, res[2], grp_base + 1);
            const float d75 = __shfl_sync(0xFFFFFFFFu, res[3], grp_base + 1);
            const float d76 = __shfl_sync(0xFFFFFFFFu, res[3], grp_base + 2);

            const uint32_t t = tb84 + d_lane;
            const float bt = (t < L) ? s_beta[t] : 0.0f;
            const float gt = s_G[t];
            const float4 gs_lo = *reinterpret_cast<const float4*>(&s_G[tb84]);
            const float4 gs_hi = *reinterpret_cast<const float4*>(&s_G[tb84 + 4u]);

            float4 out_lo;
            out_lo.x = (0u < d_lane) ? (res[0] * bt * expf(gt - gs_lo.x)) : ((0u == d_lane) ? 1.0f : 0.0f);
            out_lo.y = (1u < d_lane) ? (res[1] * bt * expf(gt - gs_lo.y)) : ((1u == d_lane) ? 1.0f : 0.0f);
            out_lo.z = (2u < d_lane) ? (res[2] * bt * expf(gt - gs_lo.z)) : ((2u == d_lane) ? 1.0f : 0.0f);
            out_lo.w = (3u < d_lane) ? (res[3] * bt * expf(gt - gs_lo.w)) : ((3u == d_lane) ? 1.0f : 0.0f);
            s_T4[t * 16u + swiz_t4(t, tb84 >> 2)] = out_lo;

            const float r4 = (d_lane == 5u) ? d54 : ((d_lane == 6u) ? d64 : ((d_lane == 7u) ? d74 : 0.0f));
            const float r5 = (d_lane == 6u) ? d65 : ((d_lane == 7u) ? d75 : 0.0f);
            const float r6 = (d_lane == 7u) ? d76 : 0.0f;

            float4 out_hi;
            out_hi.x = (4u < d_lane) ? (r4 * bt * expf(gt - gs_hi.x)) : ((4u == d_lane) ? 1.0f : 0.0f);
            out_hi.y = (5u < d_lane) ? (r5 * bt * expf(gt - gs_hi.y)) : ((5u == d_lane) ? 1.0f : 0.0f);
            out_hi.z = (6u < d_lane) ? (r6 * bt * expf(gt - gs_hi.z)) : ((6u == d_lane) ? 1.0f : 0.0f);
            out_hi.w = (7u == d_lane) ? 1.0f : 0.0f;
            s_T4[t * 16u + swiz_t4(t, (tb84 >> 2) + 1u)] = out_hi;
        }

        // Zero strictly-upper 8x4 tiles of s_T (outside the 8 diagonal 8x8 blocks)
        {
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx4 = tid + pass * 512u;
                const uint32_t row  = idx4 >> 4;
                const uint32_t col4 = idx4 & 15u;
                if (col4 >= (((row >> 3) + 1u) << 1)) {
                    s_T4[row * 16u + swiz_t4(row, col4)] = z4;
                }
            }
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 3: Exact 64x64 Lower-Triangular Inversion T = M^{-1}
        //         Stage 3a: 4 warps analytical 4x4->8x8->16x16 (1 CTA barrier)
        //         Stage 3b: 512 threads uniform float4 16x16->32x32
        //         Stage 3c: 512 threads 2x2 tile + 2-way K-split 32x32->64x64
        // ------------------------------------------------------------------
        if (warp_id < 4u) {
            const uint32_t b16 = warp_id * 16u;
            const uint32_t h8  = lane >> 4;
            const uint32_t b8  = b16 + h8 * 8u;
            const uint32_t lid = lane & 15u;
            const uint32_t r4  = lid >> 2;
            const uint32_t c4  = lid & 3u;

            const float a10 = s_T[(b8 + 1u) * 64u + swiz_t(b8 + 1u, b8 + 0u)];
            const float a20 = s_T[(b8 + 2u) * 64u + swiz_t(b8 + 2u, b8 + 0u)];
            const float a21 = s_T[(b8 + 2u) * 64u + swiz_t(b8 + 2u, b8 + 1u)];
            const float a30 = s_T[(b8 + 3u) * 64u + swiz_t(b8 + 3u, b8 + 0u)];
            const float a31 = s_T[(b8 + 3u) * 64u + swiz_t(b8 + 3u, b8 + 1u)];
            const float a32 = s_T[(b8 + 3u) * 64u + swiz_t(b8 + 3u, b8 + 2u)];

            const float ta10 = -a10;
            const float ta21 = -a21;
            const float ta32 = -a32;
            const float ta20 = -fmaf(a21, ta10, a20);
            const float ta31 = -fmaf(a32, ta21, a31);
            const float ta30 = -fmaf(a32, ta20, fmaf(a31, ta10, a30));

            const float b10 = s_T[(b8 + 5u) * 64u + swiz_t(b8 + 5u, b8 + 4u)];
            const float b20 = s_T[(b8 + 6u) * 64u + swiz_t(b8 + 6u, b8 + 4u)];
            const float b21 = s_T[(b8 + 6u) * 64u + swiz_t(b8 + 6u, b8 + 5u)];
            const float b30 = s_T[(b8 + 7u) * 64u + swiz_t(b8 + 7u, b8 + 4u)];
            const float b31 = s_T[(b8 + 7u) * 64u + swiz_t(b8 + 7u, b8 + 5u)];
            const float b32 = s_T[(b8 + 7u) * 64u + swiz_t(b8 + 7u, b8 + 6u)];

            const float tb10 = -b10;
            const float tb21 = -b21;
            const float tb32 = -b32;
            const float tb20 = -fmaf(b21, tb10, b20);
            const float tb31 = -fmaf(b32, tb21, b31);
            const float tb30 = -fmaf(b32, tb20, fmaf(b31, tb10, b30));

            const float4 cr = s_T4[(b8 + 4u + r4) * 16u + swiz_t4(b8 + 4u + r4, b8 >> 2)];
            float x_rc;
            if (c4 == 0u)      x_rc = fmaf(cr.w, ta30, fmaf(cr.z, ta20, fmaf(cr.y, ta10, cr.x)));
            else if (c4 == 1u) x_rc = fmaf(cr.w, ta31, fmaf(cr.z, ta21, cr.y));
            else if (c4 == 2u) x_rc = fmaf(cr.w, ta32, cr.z);
            else               x_rc = cr.w;

            const int bl = static_cast<int>((h8 << 4) | c4);
            const float x0 = __shfl_sync(0xFFFFFFFFu, x_rc, bl + 0);
            const float x1 = __shfl_sync(0xFFFFFFFFu, x_rc, bl + 4);
            const float x2 = __shfl_sync(0xFFFFFFFFu, x_rc, bl + 8);
            const float x3 = __shfl_sync(0xFFFFFFFFu, x_rc, bl + 12);

            float tc_rc;
            if (r4 == 0u)      tc_rc = -x0;
            else if (r4 == 1u) tc_rc = -fmaf(tb10, x0, x1);
            else if (r4 == 2u) tc_rc = -fmaf(tb20, x0, fmaf(tb21, x1, x2));
            else               tc_rc = -fmaf(tb30, x0, fmaf(tb31, x1, fmaf(tb32, x2, x3)));

            s_T[(b8 + 4u + r4) * 64u + swiz_t(b8 + 4u + r4, b8 + c4)] = tc_rc;
            if (lid == 0u) {
                s_T[(b8 + 1u) * 64u + swiz_t(b8 + 1u, b8 + 0u)] = ta10;
                s_T[(b8 + 2u) * 64u + swiz_t(b8 + 2u, b8 + 0u)] = ta20;
                s_T[(b8 + 2u) * 64u + swiz_t(b8 + 2u, b8 + 1u)] = ta21;
                s_T[(b8 + 3u) * 64u + swiz_t(b8 + 3u, b8 + 0u)] = ta30;
                s_T[(b8 + 3u) * 64u + swiz_t(b8 + 3u, b8 + 1u)] = ta31;
                s_T[(b8 + 3u) * 64u + swiz_t(b8 + 3u, b8 + 2u)] = ta32;
            } else if (lid == 1u) {
                s_T[(b8 + 5u) * 64u + swiz_t(b8 + 5u, b8 + 4u)] = tb10;
                s_T[(b8 + 6u) * 64u + swiz_t(b8 + 6u, b8 + 4u)] = tb20;
                s_T[(b8 + 6u) * 64u + swiz_t(b8 + 6u, b8 + 5u)] = tb21;
                s_T[(b8 + 7u) * 64u + swiz_t(b8 + 7u, b8 + 4u)] = tb30;
                s_T[(b8 + 7u) * 64u + swiz_t(b8 + 7u, b8 + 5u)] = tb31;
                s_T[(b8 + 7u) * 64u + swiz_t(b8 + 7u, b8 + 6u)] = tb32;
            }
            __syncwarp();

            const uint32_t r0 = lane >> 3;
            const uint32_t r1 = r0 + 4u;
            const uint32_t c8 = lane & 7u;
            const uint32_t c4_base = b16 >> 2;

            const float4 m0_lo = s_T4[(b16 + 8u + r0) * 16u + swiz_t4(b16 + 8u + r0, c4_base + 0u)];
            const float4 m0_hi = s_T4[(b16 + 8u + r0) * 16u + swiz_t4(b16 + 8u + r0, c4_base + 1u)];
            const float4 m1_lo = s_T4[(b16 + 8u + r1) * 16u + swiz_t4(b16 + 8u + r1, c4_base + 0u)];
            const float4 m1_hi = s_T4[(b16 + 8u + r1) * 16u + swiz_t4(b16 + 8u + r1, c4_base + 1u)];

            const float t00_0 = s_T[(b16 + 0u) * 64u + swiz_t(b16 + 0u, b16 + c8)];
            const float t00_1 = s_T[(b16 + 1u) * 64u + swiz_t(b16 + 1u, b16 + c8)];
            const float t00_2 = s_T[(b16 + 2u) * 64u + swiz_t(b16 + 2u, b16 + c8)];
            const float t00_3 = s_T[(b16 + 3u) * 64u + swiz_t(b16 + 3u, b16 + c8)];
            const float t00_4 = s_T[(b16 + 4u) * 64u + swiz_t(b16 + 4u, b16 + c8)];
            const float t00_5 = s_T[(b16 + 5u) * 64u + swiz_t(b16 + 5u, b16 + c8)];
            const float t00_6 = s_T[(b16 + 6u) * 64u + swiz_t(b16 + 6u, b16 + c8)];
            const float t00_7 = s_T[(b16 + 7u) * 64u + swiz_t(b16 + 7u, b16 + c8)];

            float x8_0 = fmaf(m0_lo.x, t00_0, fmaf(m0_lo.y, t00_1, fmaf(m0_lo.z, t00_2, fmaf(m0_lo.w, t00_3,
                         fmaf(m0_hi.x, t00_4, fmaf(m0_hi.y, t00_5, fmaf(m0_hi.z, t00_6, m0_hi.w * t00_7)))))));
            float x8_1 = fmaf(m1_lo.x, t00_0, fmaf(m1_lo.y, t00_1, fmaf(m1_lo.z, t00_2, fmaf(m1_lo.w, t00_3,
                         fmaf(m1_hi.x, t00_4, fmaf(m1_hi.y, t00_5, fmaf(m1_hi.z, t00_6, m1_hi.w * t00_7)))))));

            float* x_priv = s_Q + warp_id * 64u;
            x_priv[r0 * 8u + c8] = x8_0;
            x_priv[r1 * 8u + c8] = x8_1;
            __syncwarp();

            const float4 t11_0_lo = s_T4[(b16 + 8u + r0) * 16u + swiz_t4(b16 + 8u + r0, c4_base + 2u)];
            const float4 t11_0_hi = s_T4[(b16 + 8u + r0) * 16u + swiz_t4(b16 + 8u + r0, c4_base + 3u)];
            const float4 t11_1_lo = s_T4[(b16 + 8u + r1) * 16u + swiz_t4(b16 + 8u + r1, c4_base + 2u)];
            const float4 t11_1_hi = s_T4[(b16 + 8u + r1) * 16u + swiz_t4(b16 + 8u + r1, c4_base + 3u)];

            const float xv0 = x_priv[0u * 8u + c8];
            const float xv1 = x_priv[1u * 8u + c8];
            const float xv2 = x_priv[2u * 8u + c8];
            const float xv3 = x_priv[3u * 8u + c8];
            const float xv4 = x_priv[4u * 8u + c8];
            const float xv5 = x_priv[5u * 8u + c8];
            const float xv6 = x_priv[6u * 8u + c8];
            const float xv7 = x_priv[7u * 8u + c8];

            float t10_0 = fmaf(t11_0_lo.x, xv0, fmaf(t11_0_lo.y, xv1, fmaf(t11_0_lo.z, xv2, fmaf(t11_0_lo.w, xv3,
                          fmaf(t11_0_hi.x, xv4, fmaf(t11_0_hi.y, xv5, fmaf(t11_0_hi.z, xv6, t11_0_hi.w * xv7)))))));
            float t10_1 = fmaf(t11_1_lo.x, xv0, fmaf(t11_1_lo.y, xv1, fmaf(t11_1_lo.z, xv2, fmaf(t11_1_lo.w, xv3,
                          fmaf(t11_1_hi.x, xv4, fmaf(t11_1_hi.y, xv5, fmaf(t11_1_hi.z, xv6, t11_1_hi.w * xv7)))))));

            s_T[(b16 + 8u + r0) * 64u + swiz_t(b16 + 8u + r0, b16 + c8)] = -t10_0;
            s_T[(b16 + 8u + r1) * 64u + swiz_t(b16 + 8u + r1, b16 + c8)] = -t10_1;
        }
        __syncthreads();

        // Stage 3b: 16x16 -> 32x32
        {
            const uint32_t blk    = tid >> 8;
            const uint32_t base_r = blk ? 48u : 16u;
            const uint32_t base_c = blk ? 32u : 0u;
            const uint32_t r      = (tid >> 4) & 15u;
            const uint32_t c      = tid & 15u;
            const uint32_t row_r  = base_r + r;

            float x = 0.0f;
            #pragma unroll
            for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                const float4 mv = s_T4[row_r * 16u + swiz_t4(row_r, (base_c >> 2) + k4)];
                const uint32_t kb = base_c + k4 * 4u;
                x = fmaf(mv.x, s_T[(kb + 0u) * 64u + swiz_t(kb + 0u, base_c + c)], x);
                x = fmaf(mv.y, s_T[(kb + 1u) * 64u + swiz_t(kb + 1u, base_c + c)], x);
                x = fmaf(mv.z, s_T[(kb + 2u) * 64u + swiz_t(kb + 2u, base_c + c)], x);
                x = fmaf(mv.w, s_T[(kb + 3u) * 64u + swiz_t(kb + 3u, base_c + c)], x);
            }
            s_Q[(blk * 16u + r) * 17u + c] = x;
            __syncthreads();

            float tv = 0.0f;
            #pragma unroll
            for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                const float4 tr = s_T4[row_r * 16u + swiz_t4(row_r, (base_r >> 2) + k4)];
                const uint32_t kb = blk * 16u + k4 * 4u;
                tv = fmaf(tr.x, s_Q[(kb + 0u) * 17u + c], tv);
                tv = fmaf(tr.y, s_Q[(kb + 1u) * 17u + c], tv);
                tv = fmaf(tr.z, s_Q[(kb + 2u) * 17u + c], tv);
                tv = fmaf(tr.w, s_Q[(kb + 3u) * 17u + c], tv);
            }
            s_T[row_r * 64u + swiz_t(row_r, base_c + c)] = -tv;
        }
        __syncthreads();

        // Stage 3c: 32x32 -> 64x64 (2x2 tile + 2-way K-split, 0 bank conflicts)
        {
            const uint32_t r0 = warp_id * 2u;
            const uint32_t kh = lane >> 4;
            const uint32_t c2 = lane & 15u;

            float x00 = 0.0f, x01 = 0.0f, x10 = 0.0f, x11 = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t k4 = kh * 4u + it;
                const float4 m0 = s_T4[(32u + r0 + 0u) * 16u + swiz_t4(r0 + 0u, k4)];
                const float4 m1 = s_T4[(32u + r0 + 1u) * 16u + swiz_t4(r0 + 1u, k4)];
                const uint32_t kb = k4 * 4u;
                const float2 t0 = s_T2[(kb + 0u) * 32u + swiz_t2(kb + 0u, c2)];
                const float2 t1 = s_T2[(kb + 1u) * 32u + swiz_t2(kb + 1u, c2)];
                const float2 t2 = s_T2[(kb + 2u) * 32u + swiz_t2(kb + 2u, c2)];
                const float2 t3 = s_T2[(kb + 3u) * 32u + swiz_t2(kb + 3u, c2)];

                x00 = fmaf(m0.x, t0.x, fmaf(m0.y, t1.x, fmaf(m0.z, t2.x, fmaf(m0.w, t3.x, x00))));
                x01 = fmaf(m0.x, t0.y, fmaf(m0.y, t1.y, fmaf(m0.z, t2.y, fmaf(m0.w, t3.y, x01))));
                x10 = fmaf(m1.x, t0.x, fmaf(m1.y, t1.x, fmaf(m1.z, t2.x, fmaf(m1.w, t3.x, x10))));
                x11 = fmaf(m1.x, t0.y, fmaf(m1.y, t1.y, fmaf(m1.z, t2.y, fmaf(m1.w, t3.y, x11))));
            }
            const float keep_x0 = kh ? x10 : x00;
            const float send_x0 = kh ? x00 : x10;
            const float keep_x1 = kh ? x11 : x01;
            const float send_x1 = kh ? x01 : x11;
            float2 x_out = make_float2(
                keep_x0 + __shfl_xor_sync(0xFFFFFFFFu, send_x0, 16),
                keep_x1 + __shfl_xor_sync(0xFFFFFFFFu, send_x1, 16));
            s_Q2[(r0 + kh) * 16u + swiz_t2(r0 + kh, c2)] = x_out;
            __syncthreads();

            float t00 = 0.0f, t01 = 0.0f, t10 = 0.0f, t11 = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t k4 = kh * 4u + it;
                const float4 tr0 = s_T4[(32u + r0 + 0u) * 16u + swiz_t4(r0 + 0u, 8u + k4)];
                const float4 tr1 = s_T4[(32u + r0 + 1u) * 16u + swiz_t4(r0 + 1u, 8u + k4)];
                const uint32_t kb = k4 * 4u;
                const float2 xv0 = s_Q2[(kb + 0u) * 16u + swiz_t2(kb + 0u, c2)];
                const float2 xv1 = s_Q2[(kb + 1u) * 16u + swiz_t2(kb + 1u, c2)];
                const float2 xv2 = s_Q2[(kb + 2u) * 16u + swiz_t2(kb + 2u, c2)];
                const float2 xv3 = s_Q2[(kb + 3u) * 16u + swiz_t2(kb + 3u, c2)];

                t00 = fmaf(tr0.x, xv0.x, fmaf(tr0.y, xv1.x, fmaf(tr0.z, xv2.x, fmaf(tr0.w, xv3.x, t00))));
                t01 = fmaf(tr0.x, xv0.y, fmaf(tr0.y, xv1.y, fmaf(tr0.z, xv2.y, fmaf(tr0.w, xv3.y, t01))));
                t10 = fmaf(tr1.x, xv0.x, fmaf(tr1.y, xv1.x, fmaf(tr1.z, xv2.x, fmaf(tr1.w, xv3.x, t10))));
                t11 = fmaf(tr1.x, xv0.y, fmaf(tr1.y, xv1.y, fmaf(tr1.z, xv2.y, fmaf(tr1.w, xv3.y, t11))));
            }
            const float keep_t0 = kh ? t10 : t00;
            const float send_t0 = kh ? t00 : t10;
            const float keep_t1 = kh ? t11 : t01;
            const float send_t1 = kh ? t01 : t11;
            float2 t_out = make_float2(
                -(keep_t0 + __shfl_xor_sync(0xFFFFFFFFu, send_t0, 16)),
                -(keep_t1 + __shfl_xor_sync(0xFFFFFFFFu, send_t1, 16)));
            s_T2[(32u + r0 + kh) * 32u + swiz_t2(r0 + kh, c2)] = t_out;
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 4: rhs[s, 0..31] = beta[s]*(V[s,v] - expG[s]*<S_prev[v], k_s>)
        //         2x128 full-D state + 8-token 16-dot butterfly reduce-scatter:
        //         ONLY 16 SHFL.BFLY/8 toks (5x fewer than baseline!),
        //         ZERO inter-warp D-merge, ZERO s_Q writes, 1 BARRIER TOTAL!
        // ------------------------------------------------------------------
        #pragma unroll 1
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t s_beg = g * 8u;
            if (s_beg < L) {
                float d[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const float4 kv = s_K4[(s_beg + i) * 32u + lane];
                    d[0u + i] = dot4(s_reg0, kv);
                    d[8u + i] = dot4(s_reg1, kv);
                }
                const float dot = reduce_scatter_16_to_32(d, lane);
                if (lane < 16u) {
                    const uint32_t s = s_beg + rs_tok;
                    const uint32_t idx = s * 32u + swiz_u(s, v_wbase + rs_viv);
                    s_U[idx] = s_beta[s] * (s_U[idx] - s_expG[s] * dot);
                }
            }
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 5: U_eff[64, 32] = T[64, 64] @ rhs[64, 32] in-place in s_U
        //         Load-balanced 16-warp 32/36-step float4 broadcast matmul!
        // ------------------------------------------------------------------
        {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            if (warp_id < 8u) {
                const uint32_t rb_a = warp_id * 4u;
                const uint32_t rb_b = 60u - warp_id * 4u;
                const uint32_t sw_a0 = (rb_a + 0u) & 7u;
                const uint32_t sw_a1 = (rb_a + 1u) & 7u;
                const uint32_t sw_a2 = (rb_a + 2u) & 7u;
                const uint32_t sw_a3 = (rb_a + 3u) & 7u;
                #pragma unroll 1
                for (uint32_t s4 = 0u; s4 <= warp_id; ++s4) {
                    const float4 t0 = s_T4[(rb_a + 0u) * 16u + (s4 ^ sw_a0)];
                    const float4 t1 = s_T4[(rb_a + 1u) * 16u + (s4 ^ sw_a1)];
                    const float4 t2 = s_T4[(rb_a + 2u) * 16u + (s4 ^ sw_a2)];
                    const float4 t3 = s_T4[(rb_a + 3u) * 16u + (s4 ^ sw_a3)];
                    const uint32_t sb = s4 * 4u;
                    const float u0 = s_U[(sb + 0u) * 32u + swiz_u(sb + 0u, lane)];
                    const float u1 = s_U[(sb + 1u) * 32u + swiz_u(sb + 1u, lane)];
                    const float u2 = s_U[(sb + 2u) * 32u + swiz_u(sb + 2u, lane)];
                    const float u3 = s_U[(sb + 3u) * 32u + swiz_u(sb + 3u, lane)];
                    a0 = fmaf(t0.x, u0, fmaf(t0.y, u1, fmaf(t0.z, u2, fmaf(t0.w, u3, a0))));
                    a1 = fmaf(t1.x, u0, fmaf(t1.y, u1, fmaf(t1.z, u2, fmaf(t1.w, u3, a1))));
                    a2 = fmaf(t2.x, u0, fmaf(t2.y, u1, fmaf(t2.z, u2, fmaf(t2.w, u3, a2))));
                    a3 = fmaf(t3.x, u0, fmaf(t3.y, u1, fmaf(t3.z, u2, fmaf(t3.w, u3, a3))));
                }

                const uint32_t sw_b0 = (rb_b + 0u) & 7u;
                const uint32_t sw_b1 = (rb_b + 1u) & 7u;
                const uint32_t sw_b2 = (rb_b + 2u) & 7u;
                const uint32_t sw_b3 = (rb_b + 3u) & 7u;
                const uint32_t s4_end_b = 16u - warp_id;
                #pragma unroll 1
                for (uint32_t s4 = 8u; s4 < s4_end_b; ++s4) {
                    const float4 t0 = s_T4[(rb_b + 0u) * 16u + (s4 ^ sw_b0)];
                    const float4 t1 = s_T4[(rb_b + 1u) * 16u + (s4 ^ sw_b1)];
                    const float4 t2 = s_T4[(rb_b + 2u) * 16u + (s4 ^ sw_b2)];
                    const float4 t3 = s_T4[(rb_b + 3u) * 16u + (s4 ^ sw_b3)];
                    const uint32_t sb = s4 * 4u;
                    const float u0 = s_U[(sb + 0u) * 32u + swiz_u(sb + 0u, lane)];
                    const float u1 = s_U[(sb + 1u) * 32u + swiz_u(sb + 1u, lane)];
                    const float u2 = s_U[(sb + 2u) * 32u + swiz_u(sb + 2u, lane)];
                    const float u3 = s_U[(sb + 3u) * 32u + swiz_u(sb + 3u, lane)];
                    b0 = fmaf(t0.x, u0, fmaf(t0.y, u1, fmaf(t0.z, u2, fmaf(t0.w, u3, b0))));
                    b1 = fmaf(t1.x, u0, fmaf(t1.y, u1, fmaf(t1.z, u2, fmaf(t1.w, u3, b1))));
                    b2 = fmaf(t2.x, u0, fmaf(t2.y, u1, fmaf(t2.z, u2, fmaf(t2.w, u3, b2))));
                    b3 = fmaf(t3.x, u0, fmaf(t3.y, u1, fmaf(t3.z, u2, fmaf(t3.w, u3, b3))));
                }
            } else {
                const uint32_t rel  = (warp_id - 8u) * 4u;
                const uint32_t rb_c = 32u + rel;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                const uint32_t sw_c0 = (rb_c + 0u) & 7u;
                const uint32_t sw_c1 = (rb_c + 1u) & 7u;
                const uint32_t sw_c2 = (rb_c + 2u) & 7u;
                const uint32_t sw_c3 = (rb_c + 3u) & 7u;
                #pragma unroll 2
                for (uint32_t s4 = 0u; s4 < 8u; ++s4) {
                    const float4 t0 = s_T4[(rb_c + 0u) * 16u + (s4 ^ sw_c0)];
                    const float4 t1 = s_T4[(rb_c + 1u) * 16u + (s4 ^ sw_c1)];
                    const float4 t2 = s_T4[(rb_c + 2u) * 16u + (s4 ^ sw_c2)];
                    const float4 t3 = s_T4[(rb_c + 3u) * 16u + (s4 ^ sw_c3)];
                    const uint32_t sb = s4 * 4u;
                    const float u0 = s_U[(sb + 0u) * 32u + swiz_u(sb + 0u, lane)];
                    const float u1 = s_U[(sb + 1u) * 32u + swiz_u(sb + 1u, lane)];
                    const float u2 = s_U[(sb + 2u) * 32u + swiz_u(sb + 2u, lane)];
                    const float u3 = s_U[(sb + 3u) * 32u + swiz_u(sb + 3u, lane)];
                    c0 = fmaf(t0.x, u0, fmaf(t0.y, u1, fmaf(t0.z, u2, fmaf(t0.w, u3, c0))));
                    c1 = fmaf(t1.x, u0, fmaf(t1.y, u1, fmaf(t1.z, u2, fmaf(t1.w, u3, c1))));
                    c2 = fmaf(t2.x, u0, fmaf(t2.y, u1, fmaf(t2.z, u2, fmaf(t2.w, u3, c2))));
                    c3 = fmaf(t3.x, u0, fmaf(t3.y, u1, fmaf(t3.z, u2, fmaf(t3.w, u3, c3))));
                }
                s_Q[(rel + 0u) * 32u + swiz_u(rel + 0u, lane)] = c0;
                s_Q[(rel + 1u) * 32u + swiz_u(rel + 1u, lane)] = c1;
                s_Q[(rel + 2u) * 32u + swiz_u(rel + 2u, lane)] = c2;
                s_Q[(rel + 3u) * 32u + swiz_u(rel + 3u, lane)] = c3;
            }
            __syncthreads();

            if (warp_id < 8u) {
                const uint32_t rb_a = warp_id * 4u;
                const uint32_t rb_b = 60u - warp_id * 4u;
                s_U[(rb_a + 0u) * 32u + swiz_u(rb_a + 0u, lane)] = a0;
                s_U[(rb_a + 1u) * 32u + swiz_u(rb_a + 1u, lane)] = a1;
                s_U[(rb_a + 2u) * 32u + swiz_u(rb_a + 2u, lane)] = a2;
                s_U[(rb_a + 3u) * 32u + swiz_u(rb_a + 3u, lane)] = a3;

                const uint32_t rel = rb_b - 32u;
                s_U[(rb_b + 0u) * 32u + swiz_u(rb_b + 0u, lane)] = b0 + s_Q[(rel + 0u) * 32u + swiz_u(rel + 0u, lane)];
                s_U[(rb_b + 1u) * 32u + swiz_u(rb_b + 1u, lane)] = b1 + s_Q[(rel + 1u) * 32u + swiz_u(rel + 1u, lane)];
                s_U[(rb_b + 2u) * 32u + swiz_u(rb_b + 2u, lane)] = b2 + s_Q[(rel + 2u) * 32u + swiz_u(rel + 2u, lane)];
                s_U[(rb_b + 3u) * 32u + swiz_u(rb_b + 3u, lane)] = b3 + s_Q[(rel + 3u) * 32u + swiz_u(rel + 3u, lane)];
            }
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 6: Parallel 4-token LDG.E.128 Q load + 6-SHFL L2-norm into s_Q4.
        //         s_T is now DEAD -> reused as causal attention A = Q @ K^T!
        // ------------------------------------------------------------------
        {
            const uint32_t t0 = warp_id * 4u;
            float4 qv0, qv1, qv2, qv3;
            if (full_chunk && qk_vec4_ok) {
                const float* qp0 = q_h_base + static_cast<size_t>(chunk_start + t0 + 0u) * qk_token_stride + d_off;
                const float* qp1 = q_h_base + static_cast<size_t>(chunk_start + t0 + 1u) * qk_token_stride + d_off;
                const float* qp2 = q_h_base + static_cast<size_t>(chunk_start + t0 + 2u) * qk_token_stride + d_off;
                const float* qp3 = q_h_base + static_cast<size_t>(chunk_start + t0 + 3u) * qk_token_stride + d_off;
                qv0 = __ldg(reinterpret_cast<const float4*>(qp0));
                qv1 = __ldg(reinterpret_cast<const float4*>(qp1));
                qv2 = __ldg(reinterpret_cast<const float4*>(qp2));
                qv3 = __ldg(reinterpret_cast<const float4*>(qp3));
            } else {
                auto load_q = [&](uint32_t t) -> float4 {
                    if (t >= L) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const float* qp = q_h_base + static_cast<size_t>(chunk_start + t) * qk_token_stride;
                    if (qk_vec4_ok) return *reinterpret_cast<const float4*>(qp + d_off);
                    return make_float4(
                        (d_off + 0u < d_valid) ? qp[d_off + 0u] : 0.0f,
                        (d_off + 1u < d_valid) ? qp[d_off + 1u] : 0.0f,
                        (d_off + 2u < d_valid) ? qp[d_off + 2u] : 0.0f,
                        (d_off + 3u < d_valid) ? qp[d_off + 3u] : 0.0f);
                };
                qv0 = load_q(t0 + 0u); qv1 = load_q(t0 + 1u);
                qv2 = load_q(t0 + 2u); qv3 = load_q(t0 + 3u);
            }

            if (do_l2_norm) {
                float sq0 = dot4(qv0, qv0), sq1 = dot4(qv1, qv1);
                float sq2 = dot4(qv2, qv2), sq3 = dot4(qv3, qv3);
                warp_reduce_sum4(sq0, sq1, sq2, sq3, lane);
                const float n0 = (t0 + 0u < L) ? (rsqrtf(sq0 + eps) * q_scale) : 0.0f;
                const float n1 = (t0 + 1u < L) ? (rsqrtf(sq1 + eps) * q_scale) : 0.0f;
                const float n2 = (t0 + 2u < L) ? (rsqrtf(sq2 + eps) * q_scale) : 0.0f;
                const float n3 = (t0 + 3u < L) ? (rsqrtf(sq3 + eps) * q_scale) : 0.0f;
                qv0.x *= n0; qv0.y *= n0; qv0.z *= n0; qv0.w *= n0;
                qv1.x *= n1; qv1.y *= n1; qv1.z *= n1; qv1.w *= n1;
                qv2.x *= n2; qv2.y *= n2; qv2.z *= n2; qv2.w *= n2;
                qv3.x *= n3; qv3.y *= n3; qv3.z *= n3; qv3.w *= n3;
            } else if (do_q_scale) {
                qv0.x *= q_scale; qv0.y *= q_scale; qv0.z *= q_scale; qv0.w *= q_scale;
                qv1.x *= q_scale; qv1.y *= q_scale; qv1.z *= q_scale; qv1.w *= q_scale;
                qv2.x *= q_scale; qv2.y *= q_scale; qv2.z *= q_scale; qv2.w *= q_scale;
                qv3.x *= q_scale; qv3.y *= q_scale; qv3.z *= q_scale; qv3.w *= q_scale;
            }
            s_Q4[(t0 + 0u) * 32u + lane] = qv0;
            s_Q4[(t0 + 1u) * 32u + lane] = qv1;
            s_Q4[(t0 + 2u) * 32u + lane] = qv2;
            s_Q4[(t0 + 3u) * 32u + lane] = qv3;
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 7a: Causal intra-chunk attention A = exp(G[t]-G[s]) * (Q @ K^T)
        //          8x4 register-tiled, 8-way warp-internal D-split, 0 conflicts!
        //          Fused back-to-back with Step 7b (no barrier needed between 7a & 7b)!
        // ------------------------------------------------------------------
        if (warp_id < 14u) {
            float acc[8][4] = {};
            if (tb84 < L) {
                #pragma unroll 1
                for (uint32_t it = 0u; it < d4_iters; ++it) {
                    const uint32_t d4 = d_lane + it * 8u;
                    const float4 ks0 = s_K4[(sb84 + 0u) * 32u + d4];
                    const float4 ks1 = s_K4[(sb84 + 1u) * 32u + d4];
                    const float4 ks2 = s_K4[(sb84 + 2u) * 32u + d4];
                    const float4 ks3 = s_K4[(sb84 + 3u) * 32u + d4];

                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const float4 qt = s_Q4[(tb84 + r) * 32u + d4];
                        acc[r][0] = fma_dot4(qt, ks0, acc[r][0]);
                        acc[r][1] = fma_dot4(qt, ks1, acc[r][1]);
                        acc[r][2] = fma_dot4(qt, ks2, acc[r][2]);
                        acc[r][3] = fma_dot4(qt, ks3, acc[r][3]);
                    }
                }
            }

            float res[4];
            reduce_scatter_8x4(acc, d_lane, res);

            const uint32_t t = tb84 + d_lane;
            float4 out4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < L) {
                const float gt = s_G[t];
                const float4 gs = *reinterpret_cast<const float4*>(&s_G[sb84]);
                out4.x = res[0] * expf(gt - gs.x);
                out4.y = res[1] * expf(gt - gs.y);
                out4.z = res[2] * expf(gt - gs.z);
                out4.w = res[3] * expf(gt - gs.w);
            }
            s_T4[t * 16u + swiz_t4(t, sb84 >> 2)] = out4;
        } else {
            float acc[8][4] = {};
            float diag_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (tb84 < L) {
                #pragma unroll 1
                for (uint32_t it = 0u; it < d4_iters; ++it) {
                    const uint32_t d4 = d_lane + it * 8u;
                    const float4 q0 = s_Q4[(tb84 + 0u) * 32u + d4];
                    const float4 q1 = s_Q4[(tb84 + 1u) * 32u + d4];
                    const float4 q2 = s_Q4[(tb84 + 2u) * 32u + d4];
                    const float4 q3 = s_Q4[(tb84 + 3u) * 32u + d4];
                    const float4 q4 = s_Q4[(tb84 + 4u) * 32u + d4];
                    const float4 q5 = s_Q4[(tb84 + 5u) * 32u + d4];
                    const float4 q6 = s_Q4[(tb84 + 6u) * 32u + d4];
                    const float4 q7 = s_Q4[(tb84 + 7u) * 32u + d4];

                    const float4 k0 = s_K4[(tb84 + 0u) * 32u + d4];
                    const float4 k1 = s_K4[(tb84 + 1u) * 32u + d4];
                    const float4 k2 = s_K4[(tb84 + 2u) * 32u + d4];
                    const float4 k3 = s_K4[(tb84 + 3u) * 32u + d4];
                    const float4 k4 = s_K4[(tb84 + 4u) * 32u + d4];
                    const float4 k5 = s_K4[(tb84 + 5u) * 32u + d4];
                    const float4 k6 = s_K4[(tb84 + 6u) * 32u + d4];
                    const float4 k7 = s_K4[(tb84 + 7u) * 32u + d4];

                    acc[0][0] = fma_dot4(q0, k0, acc[0][0]);
                    acc[1][0] = fma_dot4(q1, k0, acc[1][0]);
                    acc[1][1] = fma_dot4(q1, k1, acc[1][1]);
                    acc[2][0] = fma_dot4(q2, k0, acc[2][0]);
                    acc[2][1] = fma_dot4(q2, k1, acc[2][1]);
                    acc[2][2] = fma_dot4(q2, k2, acc[2][2]);
                    acc[3][0] = fma_dot4(q3, k0, acc[3][0]);
                    acc[3][1] = fma_dot4(q3, k1, acc[3][1]);
                    acc[3][2] = fma_dot4(q3, k2, acc[3][2]);
                    acc[3][3] = fma_dot4(q3, k3, acc[3][3]);
                    acc[4][0] = fma_dot4(q4, k0, acc[4][0]);
                    acc[4][1] = fma_dot4(q4, k1, acc[4][1]);
                    acc[4][2] = fma_dot4(q4, k2, acc[4][2]);
                    acc[4][3] = fma_dot4(q4, k3, acc[4][3]);
                    acc[5][0] = fma_dot4(q5, k0, acc[5][0]);
                    acc[5][1] = fma_dot4(q5, k1, acc[5][1]);
                    acc[5][2] = fma_dot4(q5, k2, acc[5][2]);
                    acc[5][3] = fma_dot4(q5, k3, acc[5][3]);
                    acc[6][0] = fma_dot4(q6, k0, acc[6][0]);
                    acc[6][1] = fma_dot4(q6, k1, acc[6][1]);
                    acc[6][2] = fma_dot4(q6, k2, acc[6][2]);
                    acc[6][3] = fma_dot4(q6, k3, acc[6][3]);
                    acc[7][0] = fma_dot4(q7, k0, acc[7][0]);
                    acc[7][1] = fma_dot4(q7, k1, acc[7][1]);
                    acc[7][2] = fma_dot4(q7, k2, acc[7][2]);
                    acc[7][3] = fma_dot4(q7, k3, acc[7][3]);

                    acc[0][1] = fma_dot4(q5, k4, acc[0][1]);
                    acc[0][2] = fma_dot4(q6, k4, acc[0][2]);
                    acc[0][3] = fma_dot4(q6, k5, acc[0][3]);
                    acc[1][2] = fma_dot4(q7, k4, acc[1][2]);
                    acc[1][3] = fma_dot4(q7, k5, acc[1][3]);
                    acc[2][3] = fma_dot4(q7, k6, acc[2][3]);

                    diag_hi[0] = fma_dot4(q4, k4, diag_hi[0]);
                    diag_hi[1] = fma_dot4(q5, k5, diag_hi[1]);
                    diag_hi[2] = fma_dot4(q6, k6, diag_hi[2]);
                    diag_hi[3] = fma_dot4(q7, k7, diag_hi[3]);
                }
            }

            float res[4];
            reduce_scatter_8x4(acc, d_lane, res);

            const uint32_t b0 = d_lane & 1u;
            const uint32_t b1 = (d_lane >> 1) & 1u;
            float dh1_0 = (b0 ? diag_hi[1] : diag_hi[0]) +
                          __shfl_xor_sync(0xFFFFFFFFu, b0 ? diag_hi[0] : diag_hi[1], 1);
            float dh1_1 = (b0 ? diag_hi[3] : diag_hi[2]) +
                          __shfl_xor_sync(0xFFFFFFFFu, b0 ? diag_hi[2] : diag_hi[3], 1);
            float dh2 = (b1 ? dh1_1 : dh1_0) +
                        __shfl_xor_sync(0xFFFFFFFFu, b1 ? dh1_0 : dh1_1, 2);
            const float dh_val = dh2 + __shfl_xor_sync(0xFFFFFFFFu, dh2, 4);

            const int grp_base = static_cast<int>(lane & ~7u);
            const float d54 = __shfl_sync(0xFFFFFFFFu, res[1], grp_base + 0);
            const float d64 = __shfl_sync(0xFFFFFFFFu, res[2], grp_base + 0);
            const float d65 = __shfl_sync(0xFFFFFFFFu, res[3], grp_base + 0);
            const float d74 = __shfl_sync(0xFFFFFFFFu, res[2], grp_base + 1);
            const float d75 = __shfl_sync(0xFFFFFFFFu, res[3], grp_base + 1);
            const float d76 = __shfl_sync(0xFFFFFFFFu, res[3], grp_base + 2);

            const uint32_t t = tb84 + d_lane;
            const bool valid = (t < L);
            const float gt = s_G[t];
            const float4 gs_lo = *reinterpret_cast<const float4*>(&s_G[tb84]);
            const float4 gs_hi = *reinterpret_cast<const float4*>(&s_G[tb84 + 4u]);

            float4 out_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 out_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid) {
                out_lo.x = (0u < d_lane) ? (res[0] * expf(gt - gs_lo.x)) : ((0u == d_lane) ? res[0] : 0.0f);
                out_lo.y = (1u < d_lane) ? (res[1] * expf(gt - gs_lo.y)) : ((1u == d_lane) ? res[1] : 0.0f);
                out_lo.z = (2u < d_lane) ? (res[2] * expf(gt - gs_lo.z)) : ((2u == d_lane) ? res[2] : 0.0f);
                out_lo.w = (3u < d_lane) ? (res[3] * expf(gt - gs_lo.w)) : ((3u == d_lane) ? res[3] : 0.0f);

                const float r4 = (d_lane == 5u) ? d54 : ((d_lane == 6u) ? d64 : ((d_lane == 7u) ? d74 : 0.0f));
                const float r5 = (d_lane == 6u) ? d65 : ((d_lane == 7u) ? d75 : 0.0f);
                const float r6 = (d_lane == 7u) ? d76 : 0.0f;

                out_hi.x = (4u < d_lane) ? (r4 * expf(gt - gs_hi.x)) : ((4u == d_lane) ? dh_val : 0.0f);
                out_hi.y = (5u < d_lane) ? (r5 * expf(gt - gs_hi.y)) : ((5u == d_lane) ? dh_val : 0.0f);
                out_hi.z = (6u < d_lane) ? (r6 * expf(gt - gs_hi.z)) : ((6u == d_lane) ? dh_val : 0.0f);
                out_hi.w = (7u == d_lane) ? dh_val : 0.0f;
            }
            s_T4[t * 16u + swiz_t4(t, tb84 >> 2)]      = out_lo;
            s_T4[t * 16u + swiz_t4(t, (tb84 >> 2) + 1u)] = out_hi;
        }

        // ------------------------------------------------------------------
        // Step 7b: Compute scaled prior_o = expG[t] * <S_prev[v], q_t> from s_Q4
        //          using 2x128 full-D + 16-SHFL reduce-scatter: only 4 regs/lane!
        // ------------------------------------------------------------------
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        #pragma unroll 1
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t t_beg = g * 8u;
            if (t_beg < L) {
                float d[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const float4 qv = s_Q4[(t_beg + i) * 32u + lane];
                    d[0u + i] = dot4(s_reg0, qv);
                    d[8u + i] = dot4(s_reg1, qv);
                }
                const float r = reduce_scatter_16_to_32(d, lane);
                if ((g & 1u) == rs_slot) {
                    const float scaled = s_expG[t_beg + rs_tok] * r;
                    const uint32_t k_idx = g >> 1;
                    if (k_idx == 0u)      p0 = scaled;
                    else if (k_idx == 1u) p1 = scaled;
                    else if (k_idx == 2u) p2 = scaled;
                    else                  p3 = scaled;
                }
            }
        }
        // Single barrier covers BOTH Step 7a's s_T write AND Step 7b's s_Q read completion!
        __syncthreads();

        // Deposit scaled prior_o[64][34] into dead s_Q[0..2175] (ALL 32 banks conflict-free!)
        {
            const uint32_t v_col = v_wbase + rs_viv;
            const uint32_t t_off = rs_slot * 8u + rs_tok;
            s_Q[(0u  + t_off) * P_STR + v_col] = p0;
            s_Q[(16u + t_off) * P_STR + v_col] = p1;
            s_Q[(32u + t_off) * P_STR + v_col] = p2;
            s_Q[(48u + t_off) * P_STR + v_col] = p3;
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Step 7c: O[t, v] = prior_o + A @ U_eff (balanced 16-warp float4
        //          matmul + coalesced 128B STG, fused with Step 8's s_beta!)
        // ------------------------------------------------------------------
        const float g_end = s_G[L - 1u];
        {
            if (tid < L) {
                s_beta[tid] = expf(g_end - s_G[tid]);
            } else if (tid < C_MAX) {
                s_beta[tid] = 0.0f;
            }

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            if (warp_id < 8u) {
                const uint32_t rb_a = warp_id * 4u;
                const uint32_t rb_b = 60u - warp_id * 4u;
                const uint32_t sw_a0 = (rb_a + 0u) & 7u;
                const uint32_t sw_a1 = (rb_a + 1u) & 7u;
                const uint32_t sw_a2 = (rb_a + 2u) & 7u;
                const uint32_t sw_a3 = (rb_a + 3u) & 7u;
                #pragma unroll 1
                for (uint32_t s4 = 0u; s4 <= warp_id; ++s4) {
                    const float4 ar0 = s_T4[(rb_a + 0u) * 16u + (s4 ^ sw_a0)];
                    const float4 ar1 = s_T4[(rb_a + 1u) * 16u + (s4 ^ sw_a1)];
                    const float4 ar2 = s_T4[(rb_a + 2u) * 16u + (s4 ^ sw_a2)];
                    const float4 ar3 = s_T4[(rb_a + 3u) * 16u + (s4 ^ sw_a3)];
                    const uint32_t sb = s4 * 4u;
                    const float u0 = s_U[(sb + 0u) * 32u + swiz_u(sb + 0u, lane)];
                    const float u1 = s_U[(sb + 1u) * 32u + swiz_u(sb + 1u, lane)];
                    const float u2 = s_U[(sb + 2u) * 32u + swiz_u(sb + 2u, lane)];
                    const float u3 = s_U[(sb + 3u) * 32u + swiz_u(sb + 3u, lane)];
                    a0 = fmaf(ar0.x, u0, fmaf(ar0.y, u1, fmaf(ar0.z, u2, fmaf(ar0.w, u3, a0))));
                    a1 = fmaf(ar1.x, u0, fmaf(ar1.y, u1, fmaf(ar1.z, u2, fmaf(ar1.w, u3, a1))));
                    a2 = fmaf(ar2.x, u0, fmaf(ar2.y, u1, fmaf(ar2.z, u2, fmaf(ar2.w, u3, a2))));
                    a3 = fmaf(ar3.x, u0, fmaf(ar3.y, u1, fmaf(ar3.z, u2, fmaf(ar3.w, u3, a3))));
                }

                const uint32_t sw_b0 = (rb_b + 0u) & 7u;
                const uint32_t sw_b1 = (rb_b + 1u) & 7u;
                const uint32_t sw_b2 = (rb_b + 2u) & 7u;
                const uint32_t sw_b3 = (rb_b + 3u) & 7u;
                const uint32_t s4_end_b = 16u - warp_id;
                #pragma unroll 1
                for (uint32_t s4 = 8u; s4 < s4_end_b; ++s4) {
                    const float4 ar0 = s_T4[(rb_b + 0u) * 16u + (s4 ^ sw_b0)];
                    const float4 ar1 = s_T4[(rb_b + 1u) * 16u + (s4 ^ sw_b1)];
                    const float4 ar2 = s_T4[(rb_b + 2u) * 16u + (s4 ^ sw_b2)];
                    const float4 ar3 = s_T4[(rb_b + 3u) * 16u + (s4 ^ sw_b3)];
                    const uint32_t sb = s4 * 4u;
                    const float u0 = s_U[(sb + 0u) * 32u + swiz_u(sb + 0u, lane)];
                    const float u1 = s_U[(sb + 1u) * 32u + swiz_u(sb + 1u, lane)];
                    const float u2 = s_U[(sb + 2u) * 32u + swiz_u(sb + 2u, lane)];
                    const float u3 = s_U[(sb + 3u) * 32u + swiz_u(sb + 3u, lane)];
                    b0 = fmaf(ar0.x, u0, fmaf(ar0.y, u1, fmaf(ar0.z, u2, fmaf(ar0.w, u3, b0))));
                    b1 = fmaf(ar1.x, u0, fmaf(ar1.y, u1, fmaf(ar1.z, u2, fmaf(ar1.w, u3, b1))));
                    b2 = fmaf(ar2.x, u0, fmaf(ar2.y, u1, fmaf(ar2.z, u2, fmaf(ar2.w, u3, b2))));
                    b3 = fmaf(ar3.x, u0, fmaf(ar3.y, u1, fmaf(ar3.z, u2, fmaf(ar3.w, u3, b3))));
                }
            } else {
                const uint32_t rel  = (warp_id - 8u) * 4u;
                const uint32_t rb_c = 32u + rel;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                const uint32_t sw_c0 = (rb_c + 0u) & 7u;
                const uint32_t sw_c1 = (rb_c + 1u) & 7u;
                const uint32_t sw_c2 = (rb_c + 2u) & 7u;
                const uint32_t sw_c3 = (rb_c + 3u) & 7u;
                #pragma unroll 2
                for (uint32_t s4 = 0u; s4 < 8u; ++s4) {
                    const float4 ar0 = s_T4[(rb_c + 0u) * 16u + (s4 ^ sw_c0)];
                    const float4 ar1 = s_T4[(rb_c + 1u) * 16u + (s4 ^ sw_c1)];
                    const float4 ar2 = s_T4[(rb_c + 2u) * 16u + (s4 ^ sw_c2)];
                    const float4 ar3 = s_T4[(rb_c + 3u) * 16u + (s4 ^ sw_c3)];
                    const uint32_t sb = s4 * 4u;
                    const float u0 = s_U[(sb + 0u) * 32u + swiz_u(sb + 0u, lane)];
                    const float u1 = s_U[(sb + 1u) * 32u + swiz_u(sb + 1u, lane)];
                    const float u2 = s_U[(sb + 2u) * 32u + swiz_u(sb + 2u, lane)];
                    const float u3 = s_U[(sb + 3u) * 32u + swiz_u(sb + 3u, lane)];
                    c0 = fmaf(ar0.x, u0, fmaf(ar0.y, u1, fmaf(ar0.z, u2, fmaf(ar0.w, u3, c0))));
                    c1 = fmaf(ar1.x, u0, fmaf(ar1.y, u1, fmaf(ar1.z, u2, fmaf(ar1.w, u3, c1))));
                    c2 = fmaf(ar2.x, u0, fmaf(ar2.y, u1, fmaf(ar2.z, u2, fmaf(ar2.w, u3, c2))));
                    c3 = fmaf(ar3.x, u0, fmaf(ar3.y, u1, fmaf(ar3.z, u2, fmaf(ar3.w, u3, c3))));
                }
                s_Q[4096u + (rel + 0u) * 32u + swiz_u(rel + 0u, lane)] = c0;
                s_Q[4096u + (rel + 1u) * 32u + swiz_u(rel + 1u, lane)] = c1;
                s_Q[4096u + (rel + 2u) * 32u + swiz_u(rel + 2u, lane)] = c2;
                s_Q[4096u + (rel + 3u) * 32u + swiz_u(rel + 3u, lane)] = c3;
            }
            __syncthreads();

            if (warp_id < 8u && v_full_ok) {
                const uint32_t rb_a = warp_id * 4u;
                const uint32_t rb_b = 60u - warp_id * 4u;
                const uint32_t v_g  = v_base + lane;
                if (rb_a + 0u < L) o_h_base[static_cast<size_t>(chunk_start + rb_a + 0u) * v_token_stride + v_g] = s_Q[(rb_a + 0u) * P_STR + lane] + a0;
                if (rb_a + 1u < L) o_h_base[static_cast<size_t>(chunk_start + rb_a + 1u) * v_token_stride + v_g] = s_Q[(rb_a + 1u) * P_STR + lane] + a1;
                if (rb_a + 2u < L) o_h_base[static_cast<size_t>(chunk_start + rb_a + 2u) * v_token_stride + v_g] = s_Q[(rb_a + 2u) * P_STR + lane] + a2;
                if (rb_a + 3u < L) o_h_base[static_cast<size_t>(chunk_start + rb_a + 3u) * v_token_stride + v_g] = s_Q[(rb_a + 3u) * P_STR + lane] + a3;

                const uint32_t rel = rb_b - 32u;
                if (rb_b + 0u < L) o_h_base[static_cast<size_t>(chunk_start + rb_b + 0u) * v_token_stride + v_g] = s_Q[(rb_b + 0u) * P_STR + lane] + b0 + s_Q[4096u + (rel + 0u) * 32u + swiz_u(rel + 0u, lane)];
                if (rb_b + 1u < L) o_h_base[static_cast<size_t>(chunk_start + rb_b + 1u) * v_token_stride + v_g] = s_Q[(rb_b + 1u) * P_STR + lane] + b1 + s_Q[4096u + (rel + 1u) * 32u + swiz_u(rel + 1u, lane)];
                if (rb_b + 2u < L) o_h_base[static_cast<size_t>(chunk_start + rb_b + 2u) * v_token_stride + v_g] = s_Q[(rb_b + 2u) * P_STR + lane] + b2 + s_Q[4096u + (rel + 2u) * 32u + swiz_u(rel + 2u, lane)];
                if (rb_b + 3u < L) o_h_base[static_cast<size_t>(chunk_start + rb_b + 3u) * v_token_stride + v_g] = s_Q[(rb_b + 3u) * P_STR + lane] + b3 + s_Q[4096u + (rel + 3u) * 32u + swiz_u(rel + 3u, lane)];
            }
        }

        // ------------------------------------------------------------------
        // Step 8: Register-tiled outer-product update of S_new[32, 128]:
        //         2x128 (`LDS.128` for K + 1-cycle broadcast `LDS.64` for U),
        //         s_beta already prepared before Step 7c's barrier (0 extra barriers)!
        // ------------------------------------------------------------------
        const float decay_chunk = expf(g_end);
        s_reg0.x *= decay_chunk; s_reg0.y *= decay_chunk; s_reg0.z *= decay_chunk; s_reg0.w *= decay_chunk;
        s_reg1.x *= decay_chunk; s_reg1.y *= decay_chunk; s_reg1.z *= decay_chunk; s_reg1.w *= decay_chunk;

        #pragma unroll 4
        for (uint32_t t = 0u; t < L; ++t) {
            const float4 kv = s_K4[t * 32u + lane];
            const float2 uv = s_U2[t * 16u + swiz_u2(t, warp_id)];
            const float sc  = s_beta[t];
            const float u0  = uv.x * sc;
            const float u1  = uv.y * sc;
            s_reg0.x = fmaf(kv.x, u0, s_reg0.x);
            s_reg0.y = fmaf(kv.y, u0, s_reg0.y);
            s_reg0.z = fmaf(kv.z, u0, s_reg0.z);
            s_reg0.w = fmaf(kv.w, u0, s_reg0.w);
            s_reg1.x = fmaf(kv.x, u1, s_reg1.x);
            s_reg1.y = fmaf(kv.y, u1, s_reg1.y);
            s_reg1.z = fmaf(kv.z, u1, s_reg1.z);
            s_reg1.w = fmaf(kv.w, u1, s_reg1.w);
        }
        if (chunk_start + C_MAX < seq_len) {
            __syncthreads();
        }
    }

    // Store final recurrent state ONCE via STG.E.128!
    {
        const uint32_t vg0 = v_base + v_wbase + 0u;
        const uint32_t vg1 = v_base + v_wbase + 1u;
        if (vg0 < value_dim) {
            float* r0 = state + (static_cast<size_t>(h) * value_dim + vg0) * state_size;
            if (st_vec4_ok) {
                *reinterpret_cast<float4*>(r0 + d_off) = s_reg0;
            } else {
                if (d_off + 0u < d_valid) r0[d_off + 0u] = s_reg0.x;
                if (d_off + 1u < d_valid) r0[d_off + 1u] = s_reg0.y;
                if (d_off + 2u < d_valid) r0[d_off + 2u] = s_reg0.z;
                if (d_off + 3u < d_valid) r0[d_off + 3u] = s_reg0.w;
            }
        }
        if (vg1 < value_dim) {
            float* r1 = state + (static_cast<size_t>(h) * value_dim + vg1) * state_size;
            if (st_vec4_ok) {
                *reinterpret_cast<float4*>(r1 + d_off) = s_reg1;
            } else {
                if (d_off + 0u < d_valid) r1[d_off + 0u] = s_reg1.x;
                if (d_off + 1u < d_valid) r1[d_off + 1u] = s_reg1.y;
                if (d_off + 2u < d_valid) r1[d_off + 2u] = s_reg1.z;
                if (d_off + 3u < d_valid) r1[d_off + 3u] = s_reg1.w;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Single-Launch GPU-Resident Decode Step (T = 1, 30L zero host round-trips)
//    Fuses 4-tap causal ssm_conv1d + SiLU + L2-norm + 1/sqrt(D) Q-scale +
//    beta = sigmoid(beta_raw) + decay = neg_a * softplus(alpha_raw + dt_bias) +
//    2x-pipelined `LDG.E.128` recurrent state update + optional RMSNorm(ssm_norm)*sigmoid(gate).
//    Grid: (n_qk_groups, 1, 1), Block: (256, 1, 1) [8 warps/CTA]
//    100% race-free in-place conv_state & state update for arbitrary Hv/Hk (e.g. 32/16).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 2) oflo_deltanet_fused_decode_step_f32(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ ba,
    float* __restrict__ conv_state,
    const float* __restrict__ conv_weight,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t n_qk_groups,
    uint32_t n_v_heads,
    uint32_t state_size,
    uint32_t value_dim,
    uint32_t conv_kernel,
    float eps) {
    const uint32_t g = blockIdx.x;
    if (g >= n_qk_groups || state_size == 0u || value_dim == 0u) return;

    const uint32_t tid     = threadIdx.x; // 0..255
    const uint32_t warp_id = tid >> 5;    // 0..7
    const uint32_t lane    = tid & 31u;   // 0..31
    const uint32_t q_len   = n_qk_groups * state_size;
    const uint32_t v_len   = n_v_heads * value_dim;
    const uint32_t qkv_dim = 2u * q_len + v_len;
    const uint32_t km1     = (conv_kernel > 1u) ? (conv_kernel - 1u) : 0u;
    const bool has_conv    = (conv_weight != nullptr) && (conv_kernel > 0u);

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_v[256];
    __shared__ float s_y[256];
    __shared__ float s_red[16];

    auto apply_conv1d_ch = [&](uint32_t ch, float cur) -> float {
        if (!has_conv) return cur;
        const float* wp = conv_weight + static_cast<size_t>(ch) * conv_kernel;
        float* stp = conv_state + static_cast<size_t>(ch) * km1;
        float acc = 0.0f;
        if (conv_kernel == 4u) {
            const float h0 = stp[0];
            const float h1 = stp[1];
            const float h2 = stp[2];
            float w0, w1, w2, w3;
            if ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) {
                float4 wv = __ldg(reinterpret_cast<const float4*>(wp));
                w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
            } else {
                w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
            }
            acc = fmaf(cur, w3, fmaf(h2, w2, fmaf(h1, w1, h0 * w0)));
            stp[0] = h1;
            stp[1] = h2;
            stp[2] = cur;
        } else if (km1 == 0u) {
            acc = cur * wp[0];
        } else if (km1 == 1u) {
            const float h0 = stp[0];
            acc = fmaf(cur, wp[1], h0 * wp[0]);
            stp[0] = cur;
        } else {
            const float h0 = stp[0];
            const float h1 = stp[1];
            acc = fmaf(cur, wp[2], fmaf(h1, wp[1], h0 * wp[0]));
            stp[0] = h1;
            stp[1] = cur;
        }
        return silu_f32_dev(acc);
    };

    // Phase 1: Coalesced parallel conv1d + SiLU + L2-norm on Q[g] and K[g] (1 CTA per QK group!)
    float sq_part = 0.0f;
    float sk_part = 0.0f;
    if (tid < state_size) {
        const uint32_t q_ch = g * state_size + tid;
        const uint32_t k_ch = q_len + q_ch;
        const float qv = apply_conv1d_ch(q_ch, qkv_gate[q_ch]);
        const float kv = apply_conv1d_ch(k_ch, qkv_gate[k_ch]);
        s_q[tid] = qv;
        s_k[tid] = kv;
        sq_part = qv * qv;
        sk_part = kv * kv;
    }
    sq_part = warp_reduce_sum(sq_part);
    sk_part = warp_reduce_sum(sk_part);
    if (lane == 0u) {
        s_red[warp_id]      = sq_part;
        s_red[8u + warp_id] = sk_part;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float tot_q = (lane < 8u) ? s_red[lane] : 0.0f;
        float tot_k = (lane < 8u) ? s_red[8u + lane] : 0.0f;
        tot_q = warp_reduce_sum(tot_q);
        tot_k = warp_reduce_sum(tot_k);
        if (lane == 0u) {
            s_red[0] = rsqrtf(tot_q + eps) * rsqrtf(static_cast<float>(state_size));
            s_red[1] = rsqrtf(tot_k + eps);
        }
    }
    __syncthreads();

    if (tid < state_size) {
        s_q[tid] *= s_red[0];
        s_k[tid] *= s_red[1];
    }
    __syncthreads();

    const bool fast_d128 = (state_size == 128u) && ((reinterpret_cast<uintptr_t>(state) & 15u) == 0u);
    const float4 qv4 = fast_d128 ? reinterpret_cast<const float4*>(s_q)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 kv4 = fast_d128 ? reinterpret_cast<const float4*>(s_k)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Phase 2: Iterate over all V-heads sharing QK group `g` (h = g, g + 16 for Qwen4)
    for (uint32_t h = g; h < n_v_heads; h += n_qk_groups) {
        // Coalesced parallel conv1d + SiLU on ALL value_dim V-channels of head `h`!
        if (tid < value_dim) {
            const uint32_t v_ch = 2u * q_len + h * value_dim + tid;
            s_v[tid] = apply_conv1d_ch(v_ch, qkv_gate[v_ch]);
        }
        __syncthreads();

        const float beta_h  = sigmoid_f32_dev(ba[h]);
        const float alpha_r = ba[n_v_heads + h];
        const float raw_a   = ssm_a[h];
        const float neg_a   = (raw_a <= 0.0f) ? raw_a : -expf(raw_a);
        const float alpha_h = expf(neg_a * softplus_f32_dev(alpha_r + dt_bias[h]));

        if (fast_d128) {
            float4* st_h4 = reinterpret_cast<float4*>(
                state + static_cast<size_t>(h) * value_dim * 128u);
            // 2x-pipelined `LDG.E.128` across pairs of V-rows for higher GDDR7 MLP!
            uint32_t j = warp_id;
            for (; j + 8u < value_dim; j += 16u) {
                const uint32_t j0 = j;
                const uint32_t j1 = j + 8u;
                float4 sv0 = st_h4[j0 * 32u + lane];
                float4 sv1 = st_h4[j1 * 32u + lane];
                const float v0 = s_v[j0];
                const float v1 = s_v[j1];

                sv0.x *= alpha_h; sv0.y *= alpha_h; sv0.z *= alpha_h; sv0.w *= alpha_h;
                sv1.x *= alpha_h; sv1.y *= alpha_h; sv1.z *= alpha_h; sv1.w *= alpha_h;

                const float vh0 = warp_reduce_sum(dot4(sv0, kv4));
                const float vh1 = warp_reduce_sum(dot4(sv1, kv4));
                const float d0  = beta_h * (v0 - vh0);
                const float d1  = beta_h * (v1 - vh1);

                sv0.x = fmaf(kv4.x, d0, sv0.x); sv0.y = fmaf(kv4.y, d0, sv0.y);
                sv0.z = fmaf(kv4.z, d0, sv0.z); sv0.w = fmaf(kv4.w, d0, sv0.w);
                sv1.x = fmaf(kv4.x, d1, sv1.x); sv1.y = fmaf(kv4.y, d1, sv1.y);
                sv1.z = fmaf(kv4.z, d1, sv1.z); sv1.w = fmaf(kv4.w, d1, sv1.w);

                st_h4[j0 * 32u + lane] = sv0;
                st_h4[j1 * 32u + lane] = sv1;

                const float o0 = warp_reduce_sum(dot4(sv0, qv4));
                const float o1 = warp_reduce_sum(dot4(sv1, qv4));
                if (lane == 0u) {
                    if (ssm_norm != nullptr) {
                        s_y[j0] = o0;
                        s_y[j1] = o1;
                    } else {
                        out[static_cast<size_t>(h) * value_dim + j0] = o0;
                        out[static_cast<size_t>(h) * value_dim + j1] = o1;
                    }
                }
            }
            for (; j < value_dim; j += 8u) {
                float4 sv = st_h4[j * 32u + lane];
                const float v_hj = s_v[j];
                sv.x *= alpha_h; sv.y *= alpha_h; sv.z *= alpha_h; sv.w *= alpha_h;
                const float v_hat = warp_reduce_sum(dot4(sv, kv4));
                const float delta = beta_h * (v_hj - v_hat);
                sv.x = fmaf(kv4.x, delta, sv.x); sv.y = fmaf(kv4.y, delta, sv.y);
                sv.z = fmaf(kv4.z, delta, sv.z); sv.w = fmaf(kv4.w, delta, sv.w);
                st_h4[j * 32u + lane] = sv;
                const float o_hj = warp_reduce_sum(dot4(sv, qv4));
                if (lane == 0u) {
                    if (ssm_norm != nullptr) s_y[j] = o_hj;
                    else out[static_cast<size_t>(h) * value_dim + j] = o_hj;
                }
            }
        } else {
            for (uint32_t j = warp_id; j < value_dim; j += 8u) {
                const float v_hj = s_v[j];
                float* s_row = state + (static_cast<size_t>(h) * value_dim + j) * state_size;
                float v_hat_p = 0.0f;
                for (uint32_t idx = lane; idx < state_size; idx += 32u) {
                    const float sv = s_row[idx] * alpha_h;
                    s_row[idx] = sv;
                    v_hat_p = fmaf(sv, s_k[idx], v_hat_p);
                }
                const float v_hat = warp_reduce_sum(v_hat_p);
                const float delta = beta_h * (v_hj - v_hat);
                float o_p = 0.0f;
                for (uint32_t idx = lane; idx < state_size; idx += 32u) {
                    const float sv = fmaf(s_k[idx], delta, s_row[idx]);
                    s_row[idx] = sv;
                    o_p = fmaf(sv, s_q[idx], o_p);
                }
                const float o_hj = warp_reduce_sum(o_p);
                if (lane == 0u) {
                    if (ssm_norm != nullptr) s_y[j] = o_hj;
                    else out[static_cast<size_t>(h) * value_dim + j] = o_hj;
                }
            }
        }

        // Optional fused exact Qwen4 `build_norm_gated`: RMSNorm(y_h, ssm_norm) * sigmoid(gate_h)
        if (ssm_norm != nullptr) {
            __syncthreads();
            float y_val = (tid < value_dim) ? s_y[tid] : 0.0f;
            float sq_y = warp_reduce_sum(y_val * y_val);
            if (lane == 0u) s_red[warp_id] = sq_y;
            __syncthreads();
            if (warp_id == 0u) {
                float tot = (lane < 8u) ? s_red[lane] : 0.0f;
                tot = warp_reduce_sum(tot);
                if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(value_dim) + eps);
            }
            __syncthreads();
            if (tid < value_dim) {
                const float inv_rms = s_red[0];
                const float g_val = qkv_gate[qkv_dim + h * value_dim + tid];
                out[static_cast<size_t>(h) * value_dim + tid] =
                    y_val * inv_rms * ssm_norm[tid] * sigmoid_f32_dev(g_val);
            }
            __syncthreads();
        }
    }
}
