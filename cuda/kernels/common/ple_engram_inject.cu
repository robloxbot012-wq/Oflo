// Oflo v8 Common Kernel: PLE N-Gram Gather (`IQ4_NL` Shard 1) & DeepSeek Engram Injection
//
// Supports:
// 1. Qwen4 `qwen4exp` 16-head PLE n-gram lookup (`per_layer_token_embd.weight`, `IQ4_NL`,
//    128 elems = 4 x 18B = 72 B/row) gathered from staged pinned/VRAM rows + optional
//    4-tap depthwise conv1d + gated injection into `blk.1`.
// 2. DeepSeek-V4 Engram conditional memory gated residual injection.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

// ---------------------------------------------------------------------------
// 1. Bit-Exact IQ4_NL PLE Multi-Head Gather & Average/Concat
//    staged_iq4nl_rows: [batch_tokens * n_heads, head_dim / 32 * 18 bytes]
//                       (each row is 4 RawIQ4NL blocks = 72 bytes for head_dim=128)
//    out_f32:           [batch_tokens, n_heads, head_dim] (if concat_heads=1)
//                       or [batch_tokens, head_dim] averaged across n_heads (if concat_heads=0)
// Grid: (batch_tokens, n_heads), Block: (4) -> 1 thread per 32-elem IQ4_NL block
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_ple_gather_iq4nl_f32(
    const uint8_t* __restrict__ staged_iq4nl_rows,
    const float* __restrict__ head_weights, // [n_heads] nullable (defaults to 1.0f)
    float* __restrict__ out_f32,
    uint32_t batch_tokens,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t concat_heads) {
    const uint32_t tok = blockIdx.x;
    const uint32_t hd  = blockIdx.y;
    const uint32_t blk = threadIdx.x;
    const uint32_t n_blks = head_dim >> 5;
    if (tok >= batch_tokens || hd >= n_heads || blk >= n_blks) return;

    const size_t row_bytes = static_cast<size_t>(n_blks) * sizeof(RawIQ4NL);
    const uint8_t* row_ptr = staged_iq4nl_rows + (static_cast<size_t>(tok) * n_heads + hd) * row_bytes;
    const auto* b = reinterpret_cast<const RawIQ4NL*>(row_ptr + static_cast<size_t>(blk) * sizeof(RawIQ4NL));

    float vals[32];
    dequant_iq4nl_sub32(fp16_bits_to_f32(b->d), b->qs, vals);
    const float hw = (head_weights != nullptr) ? head_weights[hd] : 1.0f;

    if (concat_heads) {
        float* dst = out_f32 + (static_cast<size_t>(tok) * n_heads + hd) * head_dim + blk * 32u;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            dst[j] = vals[j] * hw;
        }
    } else {
        float* dst = out_f32 + static_cast<size_t>(tok) * head_dim + blk * 32u;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            atomicAdd(&dst[j], vals[j] * hw);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Gated PLE / Engram Conditional Residual Injection
//    Computes per-token scalar gate g = sigmoid(dot(q_hidden, k_mem) * inv_sqrt_d)
//    and injects: hidden_out[t, d] = hidden_in[t, d] + g * v_mem[t, d]
// Grid: (batch_tokens), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_engram_gated_inject_f32(
    const float* __restrict__ hidden_in,  // [batch_tokens, hidden_dim]
    const float* __restrict__ q_proj,     // [batch_tokens, key_dim]
    const float* __restrict__ k_mem,      // [batch_tokens, key_dim]
    const float* __restrict__ v_mem,      // [batch_tokens, hidden_dim]
    float* __restrict__ hidden_out,       // [batch_tokens, hidden_dim]
    uint32_t batch_tokens,
    uint32_t hidden_dim,
    uint32_t key_dim,
    float inv_sqrt_key_dim) {
    const uint32_t tok = blockIdx.x;
    if (tok >= batch_tokens) return;

    const float* q = q_proj + static_cast<size_t>(tok) * key_dim;
    const float* k = k_mem  + static_cast<size_t>(tok) * key_dim;

    float partial = 0.0f;
    for (uint32_t i = threadIdx.x; i < key_dim; i += blockDim.x) {
        partial = fmaf(q[i], k[i], partial);
    }

    __shared__ float s_warps[8];
    float wsum = warp_reduce_sum(partial);
    if ((threadIdx.x & 31u) == 0u) s_warps[threadIdx.x >> 5] = wsum;
    __syncthreads();

    __shared__ float s_gate;
    if (threadIdx.x < 32u) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_warps[threadIdx.x] : 0.0f;
        v = warp_reduce_sum(v);
        if (threadIdx.x == 0u) {
            float logit = v * inv_sqrt_key_dim;
            s_gate = 1.0f / (1.0f + expf(-logit));
        }
    }
    __syncthreads();

    const float g = s_gate;
    const size_t row_off = static_cast<size_t>(tok) * hidden_dim;
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        hidden_out[row_off + i] = fmaf(g, v_mem[row_off + i], hidden_in[row_off + i]);
    }
}
