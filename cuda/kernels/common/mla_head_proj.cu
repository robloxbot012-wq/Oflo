// Oflo v8 Common Kernel: Quantized 3D MLA Head Projections (W_UK Absorb Q & W_UV Expand V)
//
// Invariants:
// - 0 B FP32 weight expansion: dequantizes all 25 GGUF/Tile128 quant formats on the fly
//   directly from the 3D `[n_head, w_rows, w_cols]` weight tensor (`attn_k_b` / `attn_v_b`).
// - Supports BOTH weight orientations (`weight_transposed == 0` -> `W=[out_dim, in_dim]`,
//   `weight_transposed == 1` -> `W=[in_dim, out_dim]`) with 100% deterministic FP32 accumulation.
// - Single `load_dequant_sub32` instantiation keeps register pressure low and guarantees
//   `STACK:0 LOCAL:0` across sm_86, sm_89, sm_100a, sm_103a, sm_120a, sm_121a, compute_120.
// - Zero NVCC warnings, ZERO tcgen05/TMEM.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ float load_dense_scalar_elem(
    const void* base, uint32_t row, uint32_t col, uint32_t cols, uint16_t quant_format) {
    const size_t idx = static_cast<size_t>(row) * cols + col;
    if (quant_format == OFLO_QUANT_F32) {
        return __ldg(reinterpret_cast<const float*>(base) + idx);
    }
    if (quant_format == OFLO_QUANT_F16) {
        return fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(base) + idx));
    }
    if (quant_format == OFLO_QUANT_BF16) {
        return bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(base) + idx));
    }
    if (quant_format == OFLO_QUANT_FP8_E4M3) {
        return fp8_e4m3_to_f32(__ldg(reinterpret_cast<const uint8_t*>(base) + idx));
    }
    return 0.0f;
}

__device__ __forceinline__ size_t resolve_head_weight_stride(const OfloMlaHeadProjDesc& desc) {
    if (desc.head_weight_stride_bytes != 0ull) {
        return static_cast<size_t>(desc.head_weight_stride_bytes);
    }
    const uint32_t w_rows = (desc.weight_transposed == 0u) ? desc.out_dim : desc.in_dim;
    const uint32_t w_cols = (desc.weight_transposed == 0u) ? desc.in_dim  : desc.out_dim;
    const uint32_t tbytes = quant_tile128_bytes(desc.quant_format);
    if (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA && tbytes > 0u) {
        const size_t r_tiles = (static_cast<size_t>(w_rows) + 31u) / 32u;
        const size_t k_tiles = static_cast<size_t>(w_cols) / quant_tile128_k(desc.quant_format);
        return r_tiles * k_tiles * tbytes;
    }
    const size_t qk = quant_block_elems(desc.quant_format);
    const size_t bb = quant_raw_block_bytes(desc.quant_format);
    return static_cast<size_t>(w_rows) * (static_cast<size_t>(w_cols) / qk) * bb;
}

// Unified single-dequant-site implementation:
// Both weight_transposed==0 and weight_transposed==1 share ONE `load_dequant_sub32` call site,
// halving code size and register pressure so `STACK:0 LOCAL:0` holds on all 7 targets.
__device__ __forceinline__ void mla_head_proj_impl(OfloMlaHeadProjDesc desc) {
    const uint32_t h   = blockIdx.y;
    const uint32_t tok = blockIdx.z;
    if (tok >= desc.batch_tokens || h >= desc.n_head || desc.in_dim == 0u || desc.out_dim == 0u) {
        return;
    }

    const uint32_t wid  = threadIdx.x >> 5;  // 0..3
    const uint32_t lane = threadIdx.x & 31u; // 0..31

    const size_t head_stride = resolve_head_weight_stride(desc);
    const uint8_t* w_h = reinterpret_cast<const uint8_t*>(desc.weight_ptr) + static_cast<size_t>(h) * head_stride;
    const float* in_row = reinterpret_cast<const float*>(desc.in_ptr)
        + (static_cast<size_t>(tok) * desc.n_head + h) * desc.in_dim;
    float* out_row = reinterpret_cast<float*>(desc.out_ptr)
        + (static_cast<size_t>(tok) * desc.n_head + h) * desc.out_dim;

    __shared__ float s_tile[4][8][33]; // 4,224 B (bank-conflict-free stride 33)

    const bool is_trans = (desc.weight_transposed != 0u);
    const uint32_t unit_idx = blockIdx.x * 4u + wid;
    const uint32_t w_cols   = is_trans ? desc.out_dim : desc.in_dim;

    if (!is_trans) {
        if (unit_idx >= desc.out_dim) return;
    } else {
        if ((unit_idx << 5) >= desc.out_dim) return;
    }

    const uint32_t n_sub32  = desc.in_dim >> 5;
    const uint32_t col0     = unit_idx << 5;
    const bool     full_sub = !is_trans || (col0 + 32u <= desc.out_dim);
    const uint32_t iters    = is_trans ? ((desc.in_dim + 7u) >> 3) : ((n_sub32 + 31u) >> 5);

    float acc = 0.0f;

    #pragma unroll 1
    for (uint32_t it = 0u; it < iters; ++it) {
        const uint32_t q_row = is_trans ? (it * 8u + lane) : unit_idx;
        const uint32_t q_sub = is_trans ? unit_idx : (it * 32u + lane);
        const bool need_deq  = is_trans
            ? (lane < 8u && q_row < desc.in_dim && full_sub)
            : (q_sub < n_sub32);

        if (need_deq) {
            float w32[32];
            load_dequant_sub32(w_h, q_row, q_sub, w_cols, desc.quant_format, desc.weight_layout, w32);
            if (!is_trans) {
                const float* xp = in_row + (q_sub << 5);
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    acc = fmaf(w32[j], __ldg(xp + j), acc);
                }
            } else {
                const float xr = __ldg(in_row + q_row);
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    s_tile[wid][lane][j] = w32[j] * xr;
                }
            }
        } else if (is_trans && lane < 8u && q_row < desc.in_dim) {
            // Non-multiple-of-32 tail for dense transposed weights
            const float xr  = __ldg(in_row + q_row);
            const uint32_t rem = desc.out_dim - col0;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const float wv = (j < rem)
                    ? load_dense_scalar_elem(w_h, q_row, col0 + j, desc.out_dim, desc.quant_format)
                    : 0.0f;
                s_tile[wid][lane][j] = wv * xr;
            }
        }

        if (is_trans) {
            __syncwarp();
            const uint32_t r_base = it * 8u;
            const uint32_t r_lim  = min(8u, desc.in_dim - r_base);
            #pragma unroll
            for (uint32_t rr = 0u; rr < 8u; ++rr) {
                if (rr < r_lim) {
                    acc += s_tile[wid][rr][lane];
                }
            }
            __syncwarp();
        }
    }

    if (!is_trans) {
        const uint32_t tail_start = n_sub32 << 5;
        if (tail_start < desc.in_dim && lane == 0u) {
            for (uint32_t k = tail_start; k < desc.in_dim; ++k) {
                const float wv = load_dense_scalar_elem(w_h, unit_idx, k, desc.in_dim, desc.quant_format);
                acc = fmaf(wv, __ldg(in_row + k), acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            out_row[unit_idx] = acc * desc.scale;
        }
    } else {
        const uint32_t col = col0 + lane;
        if (col < desc.out_dim) {
            out_row[col] = acc * desc.scale;
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Absorbed MLA Query Projection: q_abs[t, h] = W_UK[h] @ q_nope[t, h]
//    Grid (transposed==0): (ceil(out_dim / 4), n_head, batch_tokens), Block: (128, 1, 1)
//    Grid (transposed==1): (ceil(ceil(out_dim / 32) / 4), n_head, batch_tokens), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2) void oflo_mla_head_absorb_q_f32(OfloMlaHeadProjDesc desc) {
    mla_head_proj_impl(desc);
}

// ---------------------------------------------------------------------------
// 2. Absorbed MLA Value Expansion: out_v[t, h] = W_UV[h] @ ctx_latent[t, h]
//    Grid (transposed==0): (ceil(out_dim / 4), n_head, batch_tokens), Block: (128, 1, 1)
//    Grid (transposed==1): (ceil(ceil(out_dim / 32) / 4), n_head, batch_tokens), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2) void oflo_mla_head_expand_v_f32(OfloMlaHeadProjDesc desc) {
    mla_head_proj_impl(desc);
}
