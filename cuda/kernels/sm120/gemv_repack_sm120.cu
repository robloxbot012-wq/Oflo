// Oflo v8 Blackwell sm_120 / sm_121 Coalesced Decode GEMV Kernels
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict consumer/workstation Blackwell purity).
// - Vectorized LDG.E.128 (ld.global.cs.v4.u32) across 8 lanes/row (4 rows/warp) for
//   single-copy 32-row OfloTile128 SoA tiles, plus exact raw-GGUF fallback for all
//   18 OfloQuantFormat types.
// - Full FP32 accumulation for lossless greedy parity (0 divergence).

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

// Warp-level 8-lane group reduction (reduces lanes [8*g .. 8*g+7])
__device__ __forceinline__ float group8_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Fast LDG.E.128 Q4_K Tile128 sub-block dot product (32 elements per lane)
__device__ __forceinline__ float dot_tile128_q4k_sub32(
    const Tile128Q4K* __restrict__ tile,
    uint32_t lr,
    uint32_t sub,
    const float* __restrict__ x32) {
    const float d    = fp16_bits_to_f32(tile->d[lr]);
    const float dmin = fp16_bits_to_f32(tile->dmin[lr]);
    uint8_t sc, m;
    get_scale_min_k4(static_cast<int>(sub), tile->scales[lr], sc, m);
    const float dl = d * static_cast<float>(sc);
    const float ml = dmin * static_cast<float>(m);

    const uint32_t g = sub >> 1;
    const bool hi = (sub & 1u) != 0u;
    const uint8_t* qbase = tile->qs[lr] + g * 32u;

    // Two 128-bit coalesced cache-streaming loads (32 bytes = 32 elements for this sub-block)
    uint4 v0 = ldg_cs_u128(qbase + 0);
    uint4 v1 = ldg_cs_u128(qbase + 16);
    const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    float sum_qx = 0.0f;
    float sum_x  = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        uint32_t word = words[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t byte = (word >> (8 * b)) & 0xFFu;
            uint32_t q = hi ? (byte >> 4) : (byte & 0x0Fu);
            float xv = x32[w * 4 + b];
            sum_qx = fmaf(static_cast<float>(q), xv, sum_qx);
            sum_x += xv;
        }
    }
    return fmaf(dl, sum_qx, -ml * sum_x);
}

// Fast LDG.E.128 IQ4_XS Tile128 sub-block dot product (32 elements per lane = 1x LDG.E.128)
__device__ __forceinline__ float dot_tile128_iq4xs_sub32(
    const Tile128IQ4XS* __restrict__ tile,
    uint32_t lr,
    uint32_t sub,
    const float* __restrict__ x32) {
    const float d = fp16_bits_to_f32(tile->d[lr]);
    int32_t ls = static_cast<int32_t>(
        ((tile->scales_l[lr][sub >> 1] >> (4u * (sub & 1u))) & 0x0Fu) |
        (((tile->scales_h[lr] >> (2u * sub)) & 3u) << 4));
    const float dl = d * static_cast<float>(ls - 32);

    // Single 128-bit coalesced load (16 bytes -> 32 nibbles)
    uint4 v = ldg_cs_u128(tile->qs[lr] + sub * 16u);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};

    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t word = words[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t byte = (word >> (8 * b)) & 0xFFu;
            int idx = w * 4 + b;
            float w0 = static_cast<float>(iq4nl_val_prmt(byte & 0x0Fu));
            float w1 = static_cast<float>(iq4nl_val_prmt(byte >> 4));
            acc = fmaf(w0, x32[idx], acc);
            acc = fmaf(w1, x32[idx + 16], acc);
        }
    }
    return dl * acc;
}

// Fast LDG.E.128 Q8_0 Tile128 sub-block dot product (32 int8s = 2x LDG.E.128)
__device__ __forceinline__ float dot_tile128_q8_0_sub32(
    const Tile128Q8_0* __restrict__ tile,
    uint32_t lr,
    uint32_t sub,
    const float* __restrict__ x32) {
    const float d = fp16_bits_to_f32(tile->d[lr][sub]);
    const int8_t* qbase = tile->qs[lr] + sub * 32u;
    uint4 v0 = ldg_cs_u128(qbase + 0);
    uint4 v1 = ldg_cs_u128(qbase + 16);
    const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        uint32_t word = words[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int8_t q = static_cast<int8_t>((word >> (8 * b)) & 0xFFu);
            acc = fmaf(static_cast<float>(q), x32[w * 4 + b], acc);
        }
    }
    return d * acc;
}

// Fast LDG.E.128 MXFP4 Tile128 sub-block dot product (16 bytes = 1x LDG.E.128)
__device__ __forceinline__ float dot_tile128_mxfp4_sub32(
    const Tile128Mxfp4* __restrict__ tile,
    uint32_t lr,
    uint32_t sub,
    const float* __restrict__ x32) {
    const float d = e8m0_to_fp32_half(tile->e[lr][sub]);
    uint4 v = ldg_cs_u128(tile->qs[lr] + sub * 16u);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};

    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t word = words[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t byte = (word >> (8 * b)) & 0xFFu;
            int idx = w * 4 + b;
            acc = fmaf(static_cast<float>(mxfp4_val_reg(byte & 0x0Fu)), x32[idx], acc);
            acc = fmaf(static_cast<float>(mxfp4_val_reg(byte >> 4)),    x32[idx + 16], acc);
        }
    }
    return d * acc;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Unified High-Bandwidth Decode GEMV (M = 1) on sm_120 / sm_121
//    4 rows per warp (8 lanes per row, each lane owns 32-elem sub-blocks).
//    Grid: (ceil(rows / (4 * warps_per_cta))), Block: (32 * warps_per_cta) e.g. 128
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemv_sm120(OfloGemvDesc desc) {
    const uint32_t warp_id       = threadIdx.x >> 5;
    const uint32_t lane          = threadIdx.x & 31u;
    const uint32_t row_in_warp   = lane >> 3;        // 0..3 (4 rows per warp)
    const uint32_t sub_lane      = lane & 7u;        // 0..7 (8 lanes per row -> 256 elems/step!)
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t row           = (blockIdx.x * warps_per_cta + warp_id) * 4u + row_in_warp;
    const bool     valid         = (row < desc.rows);

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* x_ptr = reinterpret_cast<const void*>(desc.x_ptr);
    void*       y_ptr = reinterpret_cast<void*>(desc.y_ptr);

    const uint32_t n_sub32 = desc.cols >> 5; // cols / 32
    float acc = 0.0f;

    // Specialized LDG.E.128 fast paths for hottest Tile128 quants (warp-uniform across non-mult-of-4 rows)
    if (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA && desc.x_dtype == OFLO_ACT_F32) {
        const float* xf = reinterpret_cast<const float*>(x_ptr);
        const uint32_t tile_r = row >> 5;
        const uint32_t lr     = row & 31u;

        if (desc.quant_format == OFLO_QUANT_Q4_K) {
            if (valid) {
                const uint32_t k_tiles = desc.cols >> 8;
                const auto* tiles = reinterpret_cast<const Tile128Q4K*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                    acc += dot_tile128_q4k_sub32(&tiles[kt], lr, sub_lane, xf + kt * 256u + sub_lane * 32u);
                }
            }
            float sum = group8_reduce_sum(acc) * desc.scale;
            if (valid && sub_lane == 0u) {
                float prev = desc.accumulate ? read_act_f32(y_ptr, row, desc.y_dtype) : 0.0f;
                write_act_f32(y_ptr, row, desc.y_dtype, prev + sum);
            }
            return;
        }
        if (desc.quant_format == OFLO_QUANT_IQ4_XS) {
            if (valid) {
                const uint32_t k_tiles = desc.cols >> 8;
                const auto* tiles = reinterpret_cast<const Tile128IQ4XS*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                    acc += dot_tile128_iq4xs_sub32(&tiles[kt], lr, sub_lane, xf + kt * 256u + sub_lane * 32u);
                }
            }
            float sum = group8_reduce_sum(acc) * desc.scale;
            if (valid && sub_lane == 0u) {
                float prev = desc.accumulate ? read_act_f32(y_ptr, row, desc.y_dtype) : 0.0f;
                write_act_f32(y_ptr, row, desc.y_dtype, prev + sum);
            }
            return;
        }
        if (desc.quant_format == OFLO_QUANT_Q8_0) {
            if (valid) {
                const uint32_t k_tiles = desc.cols >> 7; // K=128 per tile
                const auto* tiles = reinterpret_cast<const Tile128Q8_0*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                    acc += dot_tile128_q8_0_sub32(&tiles[ksub >> 2], lr, ksub & 3u, xf + ksub * 32u);
                }
            }
            float sum = group8_reduce_sum(acc) * desc.scale;
            if (valid && sub_lane == 0u) {
                float prev = desc.accumulate ? read_act_f32(y_ptr, row, desc.y_dtype) : 0.0f;
                write_act_f32(y_ptr, row, desc.y_dtype, prev + sum);
            }
            return;
        }
        if (desc.quant_format == OFLO_QUANT_MXFP4) {
            if (valid) {
                const uint32_t k_tiles = desc.cols >> 7; // K=128 per tile
                const auto* tiles = reinterpret_cast<const Tile128Mxfp4*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
                    acc += dot_tile128_mxfp4_sub32(&tiles[ksub >> 2], lr, ksub & 3u, xf + ksub * 32u);
                }
            }
            float sum = group8_reduce_sum(acc) * desc.scale;
            if (valid && sub_lane == 0u) {
                float prev = desc.accumulate ? read_act_f32(y_ptr, row, desc.y_dtype) : 0.0f;
                write_act_f32(y_ptr, row, desc.y_dtype, prev + sum);
            }
            return;
        }
    }

    // Generic bit-exact path covering ALL 18 quant formats (both Raw GGUF and Tile128 SoA)
    if (valid) {
        for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
            float w32[32];
            load_dequant_sub32(w_ptr, row, ksub, desc.cols, desc.quant_format, desc.weight_layout, w32);
            const uint32_t x_off = ksub * 32u;
            if (desc.x_dtype == OFLO_ACT_F32) {
                const float* xf = reinterpret_cast<const float*>(x_ptr) + x_off;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    acc = fmaf(w32[j], xf[j], acc);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    acc = fmaf(w32[j], read_act_f32(x_ptr, x_off + j, desc.x_dtype), acc);
                }
            }
        }

        // Handle non-multiple-of-32 tail (dense formats only)
        const uint32_t tail_start = n_sub32 * 32u;
        if (tail_start < desc.cols && sub_lane == 0u) {
            for (uint32_t k = tail_start; k < desc.cols; ++k) {
                float wv = 0.0f;
                if (desc.quant_format == OFLO_QUANT_F32) {
                    wv = reinterpret_cast<const float*>(w_ptr)[static_cast<size_t>(row) * desc.cols + k];
                } else if (desc.quant_format == OFLO_QUANT_F16) {
                    wv = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(row) * desc.cols + k]);
                } else if (desc.quant_format == OFLO_QUANT_BF16) {
                    wv = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(row) * desc.cols + k]);
                } else if (desc.quant_format == OFLO_QUANT_FP8_E4M3) {
                    wv = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(w_ptr)[static_cast<size_t>(row) * desc.cols + k]);
                }
                acc = fmaf(wv, read_act_f32(x_ptr, k, desc.x_dtype), acc);
            }
        }
    }

    float sum = group8_reduce_sum(acc) * desc.scale;
    if (valid && sub_lane == 0u) {
        float prev = desc.accumulate ? read_act_f32(y_ptr, row, desc.y_dtype) : 0.0f;
        write_act_f32(y_ptr, row, desc.y_dtype, prev + sum);
    }
}

// ---------------------------------------------------------------------------
// 2. Small-Batch Speculative / MTP GEMV (M in 1..8) on sm_120
//    Reads each quantized weight block ONCE and multiplies against all M tokens
//    in registers (amortizing GDDR7 weight bandwidth by Mx).
//    Grid: (ceil(rows / (4 * warps_per_cta))), Block: (32 * warps_per_cta)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemv_batch_sm120(OfloGemmDesc desc) {
    const uint32_t warp_id       = threadIdx.x >> 5;
    const uint32_t lane          = threadIdx.x & 31u;
    const uint32_t row_in_warp   = lane >> 3;
    const uint32_t sub_lane      = lane & 7u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t row           = (blockIdx.x * warps_per_cta + warp_id) * 4u + row_in_warp;
    const bool     valid         = (row < desc.n);

    const uint32_t M = min(desc.m, OFLO_MAILBOX_MAX_BATCH);
    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const void* a_ptr = reinterpret_cast<const void*>(desc.a_ptr);
    void*       c_ptr = reinterpret_cast<void*>(desc.c_ptr);

    float acc[OFLO_MAILBOX_MAX_BATCH];
    #pragma unroll
    for (uint32_t t = 0; t < OFLO_MAILBOX_MAX_BATCH; ++t) acc[t] = 0.0f;

    const uint32_t n_sub32 = desc.k >> 5;
    if (valid) {
        for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
            float w32[32];
            load_dequant_sub32(w_ptr, row, ksub, desc.k, desc.quant_format, desc.weight_layout, w32);
            const uint32_t k_off = ksub * 32u;
            for (uint32_t t = 0; t < M; ++t) {
                const size_t a_row = static_cast<size_t>(t) * desc.k + k_off;
                float a_acc = acc[t];
                if (desc.a_dtype == OFLO_ACT_F32) {
                    const float* af = reinterpret_cast<const float*>(a_ptr) + a_row;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        a_acc = fmaf(w32[j], af[j], a_acc);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        a_acc = fmaf(w32[j], read_act_f32(a_ptr, static_cast<uint32_t>(a_row) + j, desc.a_dtype), a_acc);
                    }
                }
                acc[t] = a_acc;
            }
        }

        // Handle non-multiple-of-32 tail (dense formats only)
        const uint32_t tail_start = n_sub32 * 32u;
        if (tail_start < desc.k && sub_lane == 0u) {
            for (uint32_t k = tail_start; k < desc.k; ++k) {
                float wv = 0.0f;
                if (desc.quant_format == OFLO_QUANT_F32) {
                    wv = reinterpret_cast<const float*>(w_ptr)[static_cast<size_t>(row) * desc.k + k];
                } else if (desc.quant_format == OFLO_QUANT_F16) {
                    wv = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(row) * desc.k + k]);
                } else if (desc.quant_format == OFLO_QUANT_BF16) {
                    wv = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(row) * desc.k + k]);
                } else if (desc.quant_format == OFLO_QUANT_FP8_E4M3) {
                    wv = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(w_ptr)[static_cast<size_t>(row) * desc.k + k]);
                }
                for (uint32_t t = 0; t < M; ++t) {
                    const uint32_t a_idx = static_cast<uint32_t>(static_cast<size_t>(t) * desc.k + k);
                    acc[t] = fmaf(wv, read_act_f32(a_ptr, a_idx, desc.a_dtype), acc[t]);
                }
            }
        }
    }

    for (uint32_t t = 0; t < M; ++t) {
        float sum = group8_reduce_sum(acc[t]) * desc.alpha;
        if (valid && sub_lane == 0u) {
            const uint32_t out_idx = t * desc.n + row;
            float prev = desc.accumulate ? (read_act_f32(c_ptr, out_idx, desc.c_dtype) * desc.beta) : 0.0f;
            write_act_f32(c_ptr, out_idx, desc.c_dtype, prev + sum);
        }
    }
}
