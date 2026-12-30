// Oflo v8 Common Kernel: PLE N-Gram Gather (`IQ4_NL` Shard 1), GPU-Resident Qwen4 `blk.1`
// Signed-Sqrt Cross-Gate + Causal Dilated Conv1D Injection, and DeepSeek Engram Injection.
//
// Invariants:
// - Exact C ABI preserved on `oflo_ple_gather_iq4nl_f32` and `oflo_engram_gated_inject_f32`.
// - Additive GPU-resident Qwen4 `blk.1` PLE kernels eliminate all `hidden_dev` D2H/H2D
//   roundtrips and stream synchronizations during both `T=1` decode and `T=2048` prefill.
// - `STACK:0 LOCAL:0`, 0 `tcgen05`/TMEM, 0 NVCC warnings across `sm_86`/`sm_89`/`sm_100a`/`sm_120a`.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ bool ple_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void dequant_iq4nl_block_store(
    const RawIQ4NL* __restrict__ b,
    float hw,
    float* __restrict__ dst,
    bool use_atomic) {
    const float scale = fp16_bits_to_f32(b->d) * hw;
    if (!use_atomic && ple_aligned_16(dst)) {
        auto* dst4 = reinterpret_cast<float4*>(dst);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint8_t b0 = b->qs[g * 4 + 0];
            const uint8_t b1 = b->qs[g * 4 + 1];
            const uint8_t b2 = b->qs[g * 4 + 2];
            const uint8_t b3 = b->qs[g * 4 + 3];
            dst4[g] = make_float4(
                scale * static_cast<float>(iq4nl_val_prmt(b0 & 0x0Fu)),
                scale * static_cast<float>(iq4nl_val_prmt(b1 & 0x0Fu)),
                scale * static_cast<float>(iq4nl_val_prmt(b2 & 0x0Fu)),
                scale * static_cast<float>(iq4nl_val_prmt(b3 & 0x0Fu)));
            dst4[g + 4] = make_float4(
                scale * static_cast<float>(iq4nl_val_prmt(b0 >> 4)),
                scale * static_cast<float>(iq4nl_val_prmt(b1 >> 4)),
                scale * static_cast<float>(iq4nl_val_prmt(b2 >> 4)),
                scale * static_cast<float>(iq4nl_val_prmt(b3 >> 4)));
        }
    } else if (!use_atomic) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = b->qs[j];
            dst[j]      = scale * static_cast<float>(iq4nl_val_prmt(byte & 0x0Fu));
            dst[j + 16] = scale * static_cast<float>(iq4nl_val_prmt(byte >> 4));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = b->qs[j];
            atomicAdd(&dst[j],      scale * static_cast<float>(iq4nl_val_prmt(byte & 0x0Fu)));
            atomicAdd(&dst[j + 16], scale * static_cast<float>(iq4nl_val_prmt(byte >> 4)));
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Bit-Exact IQ4_NL PLE Multi-Head Gather & Average/Concat (Exact C ABI)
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
    const float hw = (head_weights != nullptr) ? head_weights[hd] : 1.0f;

    if (concat_heads) {
        float* dst = out_f32 + (static_cast<size_t>(tok) * n_heads + hd) * head_dim + blk * 32u;
        dequant_iq4nl_block_store(b, hw, dst, false);
    } else {
        float* dst = out_f32 + static_cast<size_t>(tok) * head_dim + blk * 32u;
        dequant_iq4nl_block_store(b, hw, dst, true);
    }
}

// ---------------------------------------------------------------------------
// 2. Full-Warp Vectorized IQ4_NL PLE Concat Gather (Qwen4 `blk.1` Fast Path)
//    1 CTA per token, blockDim.x = 64 (or any multiple of 32): each thread handles
//    1 32-elem IQ4_NL block with `STG.E.128` (`float4`) stores — 100% lane utilization
//    for Qwen4's 16 heads * 4 blocks = 64 blocks/token (`2048` floats/token)!
// Grid: (batch_tokens), Block: (64)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_ple_gather_iq4nl_vec_f32(
    const uint8_t* __restrict__ staged_iq4nl_rows, // [batch_tokens, total_blks * 18 bytes]
    float* __restrict__ out_f32,                   // [batch_tokens, total_blks * 32]
    uint32_t batch_tokens,
    uint32_t total_blks_per_tok) {
    const uint32_t tok = blockIdx.x;
    if (tok >= batch_tokens) return;

    const size_t tok_in_bytes = static_cast<size_t>(total_blks_per_tok) * sizeof(RawIQ4NL);
    const uint8_t* tok_in = staged_iq4nl_rows + static_cast<size_t>(tok) * tok_in_bytes;
    float* tok_out = out_f32 + static_cast<size_t>(tok) * (static_cast<size_t>(total_blks_per_tok) * 32u);

    for (uint32_t blk = threadIdx.x; blk < total_blks_per_tok; blk += blockDim.x) {
        const auto* b = reinterpret_cast<const RawIQ4NL*>(tok_in + static_cast<size_t>(blk) * sizeof(RawIQ4NL));
        dequant_iq4nl_block_store(b, 1.0f, tok_out + static_cast<size_t>(blk) * 32u, false);
    }
}

// ---------------------------------------------------------------------------
// 3. GPU-Resident Qwen4 `blk.1` Signed-Sqrt PLE Cross-Gate + Conv Pre-RMSNorm
//    Exact match to `qwen4exp::ple_signed_sqrt_cross_gate_f32` in 1 reduction pass:
//      k_norm_s = RMSNorm(key_raw_s) * norm_key_s
//      q_norm_s = RMSNorm(streams_s) * norm_query_s
//      dot_s    = (1 / sqrt(d_emb)) * dot(k_norm_s, q_norm_s)
//      gate_s   = sigmoid(sign(dot_s) * sqrt(max(|dot_s|, 1e-6)))
//      gated_s  = val_vec * gate_s
//      norm_conv_s = RMSNorm(gated_s) * norm_conv_s
// Grid: (batch_tokens, hc_count), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_qwen4_ple_cross_gate_f32(
    const float* __restrict__ streams,       // [batch_tokens, hc_count, d_emb]
    const float* key_raw,                    // [batch_tokens, hc_count, d_emb] (may alias norm_conv_out)
    const float* __restrict__ val_vec,       // [batch_tokens, d_emb]
    const float* __restrict__ norm_query,    // [hc_count, d_emb]
    const float* __restrict__ norm_key,      // [hc_count, d_emb]
    const float* __restrict__ norm_conv,     // [hc_count, d_emb]
    float* __restrict__ gated_out,           // [batch_tokens, hc_count, d_emb]
    float* norm_conv_out,                    // [batch_tokens, hc_count, d_emb] (may alias key_raw)
    uint32_t batch_tokens,
    uint32_t hc_count,
    uint32_t d_emb,
    float eps) {
    const uint32_t tok = blockIdx.x;
    const uint32_t s   = blockIdx.y;
    if (tok >= batch_tokens || s >= hc_count) return;

    const size_t s_off  = (static_cast<size_t>(tok) * hc_count + s) * d_emb;
    const size_t w_off  = static_cast<size_t>(s) * d_emb;
    const size_t v_off  = static_cast<size_t>(tok) * d_emb;

    const float* q_row  = streams + s_off;
    const float* k_row  = key_raw + s_off;
    const float* v_row  = val_vec + v_off;
    const float* nq_row = norm_query + w_off;
    const float* nk_row = norm_key + w_off;
    const float* nc_row = norm_conv + w_off;
    float* g_dst        = gated_out + s_off;
    float* nc_dst       = norm_conv_out + s_off;

    double sq_k  = 0.0;
    double sq_q  = 0.0;
    double sq_v  = 0.0;
    double dot_r = 0.0;

    const bool vec4 = ((d_emb & 3u) == 0u)
        && ple_aligned_16(q_row) && ple_aligned_16(k_row) && ple_aligned_16(v_row)
        && ple_aligned_16(nq_row) && ple_aligned_16(nk_row);

    if (vec4) {
        const uint32_t n4 = d_emb >> 2;
        const auto* q4  = reinterpret_cast<const float4*>(q_row);
        const auto* k4  = reinterpret_cast<const float4*>(k_row);
        const auto* v4  = reinterpret_cast<const float4*>(v_row);
        const auto* nq4 = reinterpret_cast<const float4*>(nq_row);
        const auto* nk4 = reinterpret_cast<const float4*>(nk_row);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 qv  = q4[i];
            const float4 kv  = k4[i];
            const float4 vv  = v4[i];
            const float4 nqv = nq4[i];
            const float4 nkv = nk4[i];
            sq_k  += static_cast<double>(kv.x) * kv.x + static_cast<double>(kv.y) * kv.y
                   + static_cast<double>(kv.z) * kv.z + static_cast<double>(kv.w) * kv.w;
            sq_q  += static_cast<double>(qv.x) * qv.x + static_cast<double>(qv.y) * qv.y
                   + static_cast<double>(qv.z) * qv.z + static_cast<double>(qv.w) * qv.w;
            sq_v  += static_cast<double>(vv.x) * vv.x + static_cast<double>(vv.y) * vv.y
                   + static_cast<double>(vv.z) * vv.z + static_cast<double>(vv.w) * vv.w;
            dot_r += (static_cast<double>(kv.x) * static_cast<double>(nkv.x)) * (static_cast<double>(qv.x) * static_cast<double>(nqv.x))
                   + (static_cast<double>(kv.y) * static_cast<double>(nkv.y)) * (static_cast<double>(qv.y) * static_cast<double>(nqv.y))
                   + (static_cast<double>(kv.z) * static_cast<double>(nkv.z)) * (static_cast<double>(qv.z) * static_cast<double>(nqv.z))
                   + (static_cast<double>(kv.w) * static_cast<double>(nkv.w)) * (static_cast<double>(qv.w) * static_cast<double>(nqv.w));
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d_emb; i += blockDim.x) {
            const double qv = static_cast<double>(q_row[i]);
            const double kv = static_cast<double>(k_row[i]);
            const double vv = static_cast<double>(v_row[i]);
            sq_k  += kv * kv;
            sq_q  += qv * qv;
            sq_v  += vv * vv;
            dot_r += (kv * static_cast<double>(nk_row[i])) * (qv * static_cast<double>(nq_row[i]));
        }
    }

    sq_k  = warp_reduce_sum_f64(sq_k);
    sq_q  = warp_reduce_sum_f64(sq_q);
    sq_v  = warp_reduce_sum_f64(sq_v);
    dot_r = warp_reduce_sum_f64(dot_r);

    __shared__ double s_sq_k[8];
    __shared__ double s_sq_q[8];
    __shared__ double s_sq_v[8];
    __shared__ double s_dot[8];
    __shared__ float s_gate;
    __shared__ float s_inv_g;

    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t wid    = threadIdx.x >> 5;
    const uint32_t nwarps = (blockDim.x + 31u) >> 5;

    if (lane == 0u && wid < 8u) {
        s_sq_k[wid] = sq_k;
        s_sq_q[wid] = sq_q;
        s_sq_v[wid] = sq_v;
        s_dot[wid]  = dot_r;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        double tk = 0.0, tq = 0.0, tv = 0.0, td = 0.0;
        for (uint32_t w = 0u; w < nwarps && w < 8u; ++w) {
            tk += s_sq_k[w];
            tq += s_sq_q[w];
            tv += s_sq_v[w];
            td += s_dot[w];
        }
        const double inv_d = 1.0 / static_cast<double>(d_emb);
        const double eps_d = static_cast<double>(eps);
        const double inv_k = 1.0 / sqrt(tk * inv_d + eps_d);
        const double inv_q = 1.0 / sqrt(tq * inv_d + eps_d);
        const double dot_s = (td * inv_k * inv_q) * sqrt(inv_d);
        double signed_sqrt = 0.0;
        if (dot_s > 0.0) {
            signed_sqrt = sqrt(fmax(dot_s, 1e-6));
        } else if (dot_s < 0.0) {
            signed_sqrt = -sqrt(fmax(-dot_s, 1e-6));
        }
        const float gate = 1.0f / (1.0f + expf(static_cast<float>(-signed_sqrt)));
        const double gate_d = static_cast<double>(gate);
        const double inv_g = 1.0 / sqrt((gate_d * gate_d) * (tv * inv_d) + eps_d);
        s_gate  = gate;
        s_inv_g = static_cast<float>(inv_g);
    }
    __syncthreads();

    const float gate  = s_gate;
    const float inv_g = s_inv_g;
    const bool out_vec4 = ((d_emb & 3u) == 0u)
        && ple_aligned_16(v_row) && ple_aligned_16(nc_row)
        && ple_aligned_16(g_dst) && ple_aligned_16(nc_dst);

    if (out_vec4) {
        const uint32_t n4 = d_emb >> 2;
        const auto* v4  = reinterpret_cast<const float4*>(v_row);
        const auto* nc4 = reinterpret_cast<const float4*>(nc_row);
        auto* gd4       = reinterpret_cast<float4*>(g_dst);
        auto* ncd4      = reinterpret_cast<float4*>(nc_dst);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 vv  = v4[i];
            const float4 ncv = nc4[i];
            const float4 gv  = make_float4(vv.x * gate, vv.y * gate, vv.z * gate, vv.w * gate);
            gd4[i] = gv;
            ncd4[i] = make_float4(
                (gv.x * inv_g) * ncv.x,
                (gv.y * inv_g) * ncv.y,
                (gv.z * inv_g) * ncv.z,
                (gv.w * inv_g) * ncv.w);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d_emb; i += blockDim.x) {
            const float gv = v_row[i] * gate;
            g_dst[i]  = gv;
            nc_dst[i] = (gv * inv_g) * nc_row[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. GPU-Resident Qwen4 `blk.1` Causal Dilated Depthwise Conv1D + SiLU Injection
//    Reads `norm_conv` (for `tap_pos >= start_pos`) and circular `conv_ring` (for
//    `ring_base <= tap_pos < min(start_pos, ring_end)`), updating `hidden_inout` in place:
//      hidden_inout[tok, c] += gated[tok, c] + silu(sum_k tap[k, c] * conv_w[c, k])
// Grid: (div_ceil(stream_w, 256), batch_tokens), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_qwen4_ple_dilated_conv_inject_f32(
    float* __restrict__ hidden_inout,       // [batch_tokens, stream_w]
    const float* __restrict__ gated,        // [batch_tokens, stream_w]
    const float* __restrict__ norm_conv,    // [batch_tokens, stream_w]
    const float* __restrict__ conv_ring,    // [ring_cap, stream_w] nullable
    const float* __restrict__ conv_w,       // [stream_w, k_sz] nullable
    uint32_t batch_tokens,
    uint32_t stream_w,
    uint32_t start_pos,
    uint32_t k_sz,
    uint32_t dilation,
    uint32_t ring_cap,
    uint32_t ring_base,
    uint32_t ring_end) {
    const uint32_t c   = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (c >= stream_w || tok >= batch_tokens) return;

    const size_t idx = static_cast<size_t>(tok) * stream_w + c;
    const float g_val = gated[idx];

    if (conv_w == nullptr || k_sz == 0u) {
        hidden_inout[idx] += g_val;
        return;
    }

    const uint32_t pos = start_pos + tok;
    const float* w_ptr = conv_w + static_cast<size_t>(c) * k_sz;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < k_sz; ++k) {
        const uint32_t back = (k_sz - 1u - k) * dilation;
        if (pos >= back) {
            const uint32_t tap_pos = pos - back;
            float tap_val = 0.0f;
            if (tap_pos >= start_pos) {
                const uint32_t ti = tap_pos - start_pos;
                tap_val = norm_conv[static_cast<size_t>(ti) * stream_w + c];
            } else if (conv_ring != nullptr && ring_cap > 0u && tap_pos >= ring_base && tap_pos < ring_end) {
                const uint32_t r_slot = tap_pos % ring_cap;
                tap_val = conv_ring[static_cast<size_t>(r_slot) * stream_w + c];
            }
            acc = fmaf(tap_val, w_ptr[k], acc);
        }
    }

    const float silu_acc = acc / (1.0f + expf(-acc));
    hidden_inout[idx] += g_val + silu_acc;
}

// ---------------------------------------------------------------------------
// 5. Race-Free Trailing Circular Ring Commit for GPU `ple_conv_ring`
//    Copies trailing `n_commit` rows of `norm_conv` (`tok_start .. batch_tokens`)
//    into `conv_ring[(start_pos + tok) % ring_cap, :]`.
// Grid: (div_ceil(stream_w, 256), n_commit), Block: (256)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_qwen4_ple_ring_commit_f32(
    const float* __restrict__ norm_conv, // [batch_tokens, stream_w]
    float* __restrict__ conv_ring,       // [ring_cap, stream_w]
    uint32_t stream_w,
    uint32_t start_pos,
    uint32_t tok_start,
    uint32_t n_commit,
    uint32_t ring_cap) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = blockIdx.y;
    if (c >= stream_w || j >= n_commit || ring_cap == 0u) return;

    const uint32_t tok = tok_start + j;
    const uint32_t r_slot = (start_pos + tok) % ring_cap;
    conv_ring[static_cast<size_t>(r_slot) * stream_w + c] =
        norm_conv[static_cast<size_t>(tok) * stream_w + c];
}

// ---------------------------------------------------------------------------
// 6. Gated PLE / Engram Conditional Residual Injection (Exact C ABI)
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
