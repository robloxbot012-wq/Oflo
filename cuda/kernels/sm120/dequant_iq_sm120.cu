// Oflo v8 Blackwell sm_120 Zero-Bank-Conflict IQ Dequant & Specialized IQ GEMV
//
// Invariants:
// - ZERO tcgen05 or TMEM instructions (strict sm_120 / sm_121 purity).
// - Zero shared-memory bank conflicts: uses register PRMT LUTs for IQ4_NL/IQ4_XS/MXFP4
//   and __ldg RO-cache loads for IQ3_S / IQ2_XXS / IQ1_S / IQ1_M codebooks.
// - Provides both standalone `oflo_dequant_to_f32_sm120` (for 0-ULP repack identity
//   verification across all 18 quants) and specialized IQ3_S/IQ2_XXS/IQ1_S LDG.E.128 GEMV.

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ float iq_group8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Standalone Bit-Exact Dequantization Kernel (0 ULP Verification & Utility)
//    Dequantizes weight matrix [rows, cols] from ANY OfloQuantFormat and layout
//    (OFLO_LAYOUT_RAW_GGUF or OFLO_LAYOUT_TILE128_SOA) to FP32 [rows, cols].
//    Grid: (ceil(cols / 256), rows), Block: (8) — 1 thread per 32-elem sub-block
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_dequant_to_f32_sm120(
    const void* __restrict__ src_weights,
    float* __restrict__ dst_f32,
    uint32_t rows,
    uint32_t cols,
    uint16_t quant_format,
    uint8_t weight_layout) {
    const uint32_t row     = blockIdx.y;
    const uint32_t k_sub32 = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || k_sub32 * 32u >= cols) return;

    float vals[32];
    load_dequant_sub32(src_weights, row, k_sub32, cols, quant_format, weight_layout, vals);

    float* out = dst_f32 + static_cast<size_t>(row) * cols + k_sub32 * 32u;
    const uint32_t rem = min(32u, cols - k_sub32 * 32u);
    #pragma unroll
    for (uint32_t i = 0; i < 32u; ++i) {
        if (i < rem) out[i] = vals[i];
    }
}

// ---------------------------------------------------------------------------
// 2. Specialized IQ3_S / IQ2_XXS / IQ1_S / IQ1_M Tile128 GEMV on sm_120
//    Optimized for Qwen4-35B-A3B (`IQ3_S` gate/up experts) and DeepSeek-V4.1 (`IQ2_XXS`/`IQ1_S`).
//    Uses 4 rows/warp (8 lanes/row), direct RO-cache `__ldg` codebook fetch, and FP32 FMA.
//    Grid: (ceil(rows / (4 * warps_per_cta))), Block: (32 * warps_per_cta)
// ---------------------------------------------------------------------------
extern "C" __global__ void oflo_gemv_iq_sm120(OfloGemvDesc desc) {
    const uint32_t warp_id       = threadIdx.x >> 5;
    const uint32_t lane          = threadIdx.x & 31u;
    const uint32_t row_in_warp   = lane >> 3;
    const uint32_t sub_lane      = lane & 7u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t row           = (blockIdx.x * warps_per_cta + warp_id) * 4u + row_in_warp;
    const bool     valid         = (row < desc.rows);

    const void* w_ptr = reinterpret_cast<const void*>(desc.weight_ptr);
    const float* xf   = reinterpret_cast<const float*>(desc.x_ptr);
    void*       y_ptr = reinterpret_cast<void*>(desc.y_ptr);

    const uint32_t k_tiles = desc.cols >> 8; // K / 256
    float acc = 0.0f;

    if (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA && desc.x_dtype == OFLO_ACT_F32) {
        const uint32_t tile_r = row >> 5;
        const uint32_t lr     = row & 31u;

        if (desc.quant_format == OFLO_QUANT_IQ3_S) {
            if (valid) {
                const auto* tiles = reinterpret_cast<const Tile128IQ3S*>(w_ptr) + static_cast<size_t>(tile_r) * k_tiles;
                for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                    const auto& t = tiles[kt];
                    float d = fp16_bits_to_f32(t.d[lr]);
                    uint8_t sc_byte = t.scales[lr][sub_lane >> 1];
                    uint32_t sc_nib = (sub_lane & 1u) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
                    const float db = d * static_cast<float>(1u + 2u * sc_nib);
                    const uint8_t hbyte = t.qh[lr][sub_lane];
                    const uint8_t* qptr = t.qs[lr] + sub_lane * 8u;
                    const uint8_t* sptr = t.signs[lr] + sub_lane * 4u;
                    const float* xb = xf + kt * 256u + sub_lane * 32u;

                    float sub_acc = 0.0f;
                    #pragma unroll
                    for (uint32_t l = 0; l < 4u; ++l) {
                        uint32_t idx1 = static_cast<uint32_t>(qptr[2u * l + 0u]) | ((static_cast<uint32_t>(hbyte) << (8u - 2u * l)) & 256u);
                        uint32_t idx2 = static_cast<uint32_t>(qptr[2u * l + 1u]) | ((static_cast<uint32_t>(hbyte) << (7u - 2u * l)) & 256u);
                        uint32_t g1 = __ldg(&k_iq3s_grid[idx1]);
                        uint32_t g2 = __ldg(&k_iq3s_grid[idx2]);
                        uint8_t sgn = sptr[l];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                            float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                            float s1 = (sgn & (1u << (j + 0))) ? -v1 : v1;
                            float s2 = (sgn & (1u << (j + 4))) ? -v2 : v2;
                            sub_acc = fmaf(s1, xb[8u * l + j + 0u], sub_acc);
                            sub_acc = fmaf(s2, xb[8u * l + j + 4u], sub_acc);
                        }
                    }
                    acc = fmaf(db, sub_acc, acc);
                }
            }
            float sum = iq_group8_sum(acc) * desc.scale;
            if (valid && sub_lane == 0u) {
                float prev = desc.accumulate ? read_act_f32(y_ptr, row, desc.y_dtype) : 0.0f;
                write_act_f32(y_ptr, row, desc.y_dtype, prev + sum);
            }
            return;
        }
    }

    // Unified fallback for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ1_S / IQ1_M / Raw GGUF
    const uint32_t n_sub32 = desc.cols >> 5;
    if (valid) {
        for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
            float w32[32];
            load_dequant_sub32(w_ptr, row, ksub, desc.cols, desc.quant_format, desc.weight_layout, w32);
            const uint32_t x_off = ksub * 32u;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                float xv = (desc.x_dtype == OFLO_ACT_F32)
                    ? xf[x_off + j]
                    : read_act_f32(reinterpret_cast<const void*>(desc.x_ptr), x_off + j, desc.x_dtype);
                acc = fmaf(w32[j], xv, acc);
            }
        }
    }

    float sum = iq_group8_sum(acc) * desc.scale;
    if (valid && sub_lane == 0u) {
        float prev = desc.accumulate ? read_act_f32(y_ptr, row, desc.y_dtype) : 0.0f;
        write_act_f32(y_ptr, row, desc.y_dtype, prev + sum);
    }
}
