// Oflo v8 Datacenter Blackwell sm_100a / sm_103a (B100/B200/GB200/B300, 8.0 TB/s HBM3e)
// TMEM + tcgen05.mma + 1D TMA Quantized (FP8 E4M3 / Q8_0 / BF16 / FP16) Paged FlashAttention
//
// Architectural invariants:
// - Dedicated datacenter Blackwell track (OFLO_ENABLE_SM100_TCGEN05 = 1).
// - Prefill (`oflo_flash_attn_prefill_sm100`):
//     FlashAttention-4 TMEM architecture (`BR = 128, BC = 32, head_dim <= 256`):
//     * Q[128, D] (FP16), S[128, 32] (FP32) / P[128, 32] (FP16), and O[128, D] (FP32)
//       all reside in datacenter Blackwell TMEM (Layout D: 4 warps x 32 lanes = 128 rows,
//       1 thread per Q row -> ZERO shuffle reductions for online softmax!).
//     * Hardware 1D TMA bulk transfer (`cp.async.bulk.shared::cta.global`) for ALL 4 KV dtypes:
//       - `FP8_E4M3` / `Q8_0`: ALL 32 tokens fit in the 8 KiB `sTmaKV` landing zone in ONE
//         single TMA batch (2x fewer barriers than FP16!), overlapped with warp-1 coalesced
//         scale prefetch into `sKScales[2][32]` / `sVScales[32]`.
//       - Deferred-scale K dequant: `cvt.rn.f16x2.e4m3x2` (FP8) and 0-ULP `PRMT+0x6400`
//         `i8x4 -> f16x2` (Q8_0) convert 0-ULP exact into SWIZZLE_128B `sKV[0]` with ZERO
//         multiplies; exact FP32 per-token K scale fuses into TMEM softmax (`S * k_scale`).
//       - `FP16` / `BF16`: page-aware 2x16-token 1D TMA (whole-page TMA when `n_kv == 1`).
//     * Double-buffered SWIZZLE_128B SMEM (`sKV[0]` = K, `sKV[1]` = V, 32 KiB) + 8 KiB
//       TMA staging + 384 B scale cache = ~41.3 KiB static SMEM (< 48 KiB default limit)
//       overlapping Q@K^T with V load and P@V with next K load!
//     * Native MN-major (`b_major = 1`) `tcgen05.mma` for P@V eliminates V transposition.
//     * Works seamlessly with BOTH untiled `(q_len, n_head)` and tiled `(ceil(q_len/128), n_head)`
//       launches at block sizes 128 (head_dim=128) and 256 (Qwen4 head_dim=256).
// - Split-KV Decode (`oflo_flash_attn_decode_splitkv_sm100` + `oflo_flash_attn_splitkv_reduce_sm100`):
//     * 4-stage hardware 1D TMA ring buffer (`TILE_T = 8`, 3 stages in flight, 1 barrier/tile)
//       with adaptive GQA fusion (`G in {8, 4, 2, 1}` tuned for 132-160 datacenter SMs,
//       up to 8x HBM3e KV bandwidth savings!), compile-time specialized per `OfloKvDtype`:
//       hardware `cvt.rn.f16x2.e4m3x2` (FP8 E4M3) & 0-ULP `PRMT+0x6400` (Q8_0) with deferred
//       scalar K/V scales, 4-token high-ILP balanced tree dot + interleaved `SHFL.BFLY`,
//       base-2 `MUFU.EX2` online softmax, exact natural-log LSE ABI, and 4-stripe `float4` reduce.
// - Zero register spills (`STACK:0 LOCAL:0`) and 0 NVCC warnings on `sm_100a` and `sm_103a`.

#define OFLO_ENABLE_SM100_TCGEN05 1

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLn2   = 0.6931471805599453094f;

__device__ __forceinline__ uint32_t fa_pack_f32x2_to_f16x2(float lo, float hi) {
    __half2 h2 = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// Single-instruction hardware FP8 E4M3x2 -> FP16x2 (0-ULP exact for all finite E4M3 values!)
__device__ __forceinline__ uint32_t fa_cvt_e4m3x2_to_f16x2(uint16_t two_fp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(two_fp8));
    return out;
#else
    float f0 = fp8_e4m3_to_f32(static_cast<uint8_t>(two_fp8 & 0xFFu));
    float f1 = fp8_e4m3_to_f32(static_cast<uint8_t>(two_fp8 >> 8));
    return fa_pack_f32x2_to_f16x2(f0, f1);
#endif
}

__device__ __forceinline__ float fa_cvt_e4m3_to_f32(uint8_t fp8_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2 = fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(fp8_byte));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
#else
    return fp8_e4m3_to_f32(fp8_byte);
#endif
}

__device__ __forceinline__ uint32_t fa_scale_f16x2_f32(uint32_t h2_bits, float sc) {
    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    return fa_pack_f32x2_to_f16x2(f2.x * sc, f2.y * sc);
}

__device__ __forceinline__ uint32_t fa_bf16x2_to_f16x2(uint32_t b2_bits) {
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2_bits));
    return fa_pack_f32x2_to_f16x2(f2.x, f2.y);
}

// 0-ULP bit-exact int8x4 -> two FP16x2 via PRMT + 0x6400 magic bias (zero slow I2F.S8!)
// For u = s ^ 0x80 in [0..255]: FP16(0x6400 | u) = 1024 + u = 1152 + s; sub 1152 (0x6480) = exact s!
__device__ __forceinline__ void fa_i8x4_to_f16x2_pair(uint32_t w, uint32_t& h01, uint32_t& h23) {
    const uint32_t u         = w ^ 0x80808080u;
    const uint32_t h01b      = __byte_perm(u, 0x64006400u, 0x7150u);
    const uint32_t h23b      = __byte_perm(u, 0x64006400u, 0x7352u);
    const uint32_t bias_bits = 0x64806480u;
    const __half2  bias      = *reinterpret_cast<const __half2*>(&bias_bits);
    const __half2  r01       = __hsub2(*reinterpret_cast<const __half2*>(&h01b), bias);
    const __half2  r23       = __hsub2(*reinterpret_cast<const __half2*>(&h23b), bias);
    h01 = *reinterpret_cast<const uint32_t*>(&r01);
    h23 = *reinterpret_cast<const uint32_t*>(&r23);
}

__device__ __forceinline__ void fa_i8x4_to_f32x2_pair(uint32_t w, float2& out01, float2& out23) {
    uint32_t h01, h23;
    fa_i8x4_to_f16x2_pair(w, h01, h23);
    out01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    out23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
}

__device__ __forceinline__ uint4 fa_dequant_fp8x8_to_f16x8_unscaled(uint2 b) {
    return make_uint4(
        fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(b.x & 0xFFFFu)),
        fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(b.x >> 16)),
        fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(b.y & 0xFFFFu)),
        fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(b.y >> 16)));
}

__device__ __forceinline__ uint4 fa_dequant_fp8x8_to_f16x8_scaled(uint2 b, float sc) {
    return make_uint4(
        fa_scale_f16x2_f32(fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(b.x & 0xFFFFu)), sc),
        fa_scale_f16x2_f32(fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(b.x >> 16)), sc),
        fa_scale_f16x2_f32(fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(b.y & 0xFFFFu)), sc),
        fa_scale_f16x2_f32(fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(b.y >> 16)), sc));
}

__device__ __forceinline__ uint4 fa_dequant_q8x8_to_f16x8_unscaled(uint2 b) {
    uint32_t h0, h1, h2, h3;
    fa_i8x4_to_f16x2_pair(b.x, h0, h1);
    fa_i8x4_to_f16x2_pair(b.y, h2, h3);
    return make_uint4(h0, h1, h2, h3);
}

__device__ __forceinline__ uint4 fa_dequant_q8x8_to_f16x8_scaled(uint2 b, float sc) {
    float2 f0, f1, f2, f3;
    fa_i8x4_to_f32x2_pair(b.x, f0, f1);
    fa_i8x4_to_f32x2_pair(b.y, f2, f3);
    return make_uint4(
        fa_pack_f32x2_to_f16x2(f0.x * sc, f0.y * sc),
        fa_pack_f32x2_to_f16x2(f1.x * sc, f1.y * sc),
        fa_pack_f32x2_to_f16x2(f2.x * sc, f2.y * sc),
        fa_pack_f32x2_to_f16x2(f3.x * sc, f3.y * sc));
}

__device__ __forceinline__ float sm100_load_kv_f32_prescaled(
    const void* pool, size_t elem_off, float sc, uint8_t kv_dtype) {
    switch (kv_dtype) {
        case OFLO_KV_FP16:
            return fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(pool) + elem_off));
        case OFLO_KV_BF16:
            return bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(pool) + elem_off));
        case OFLO_KV_FP8_E4M3:
            return fa_cvt_e4m3_to_f32(__ldg(reinterpret_cast<const uint8_t*>(pool) + elem_off)) * sc;
        case OFLO_KV_Q8_0:
            return static_cast<float>(__ldg(reinterpret_cast<const int8_t*>(pool) + elem_off)) * sc;
        default:
            return 0.0f;
    }
}

__device__ __forceinline__ float sm100_load_scale_f32(const uint16_t* scales, size_t head_slot) {
    return (scales != nullptr) ? fp16_bits_to_f32(__ldg(scales + head_slot)) : 1.0f;
}

__device__ __forceinline__ uint4 sm100_load_kv_f16x8(
    const void* pool, size_t base_elem_off, float sc, uint8_t kv_dtype, bool defer_scale) {
    if (kv_dtype == OFLO_KV_FP16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(pool) + base_elem_off;
        return ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) ? ldg_cs_u128(p) : *reinterpret_cast<const uint4*>(p);
    }
    if (kv_dtype == OFLO_KV_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(pool) + base_elem_off;
        uint4 b = ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) ? ldg_cs_u128(p) : *reinterpret_cast<const uint4*>(p);
        return make_uint4(
            fa_bf16x2_to_f16x2(b.x), fa_bf16x2_to_f16x2(b.y),
            fa_bf16x2_to_f16x2(b.z), fa_bf16x2_to_f16x2(b.w));
    }
    if (kv_dtype == OFLO_KV_FP8_E4M3) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(pool) + base_elem_off;
        uint2 b = *reinterpret_cast<const uint2*>(p);
        return defer_scale ? fa_dequant_fp8x8_to_f16x8_unscaled(b) : fa_dequant_fp8x8_to_f16x8_scaled(b, sc);
    }
    const uint8_t* p = reinterpret_cast<const uint8_t*>(pool) + base_elem_off;
    uint2 b = *reinterpret_cast<const uint2*>(p);
    return defer_scale ? fa_dequant_q8x8_to_f16x8_unscaled(b) : fa_dequant_q8x8_to_f16x8_scaled(b, sc);
}

// 4-way batched CTA sum reduction (reduces 4 dot products in ONE sync round -> 4x fewer barriers!)
__device__ __forceinline__ void sm100_cta_sum4(
    float& v0, float& v1, float& v2, float& v3, float s_red[8][4]) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t wid    = threadIdx.x >> 5;
    const uint32_t nwarps = (blockDim.x + 31u) >> 5;

    v0 = warp_reduce_sum(v0);
    v1 = warp_reduce_sum(v1);
    v2 = warp_reduce_sum(v2);
    v3 = warp_reduce_sum(v3);

    if (nwarps == 1u) return;

    if (lane == 0u) {
        s_red[wid][0] = v0;
        s_red[wid][1] = v1;
        s_red[wid][2] = v2;
        s_red[wid][3] = v3;
    }
    __syncthreads();

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < nwarps) {
            t0 += s_red[w][0];
            t1 += s_red[w][1];
            t2 += s_red[w][2];
            t3 += s_red[w][3];
        }
    }
    v0 = t0; v1 = t1; v2 = t2; v3 = t3;
}

#if OFLO_HAS_SM100A_TCGEN05

__device__ __forceinline__ uint32_t fa_elect_one_sync() {
    uint32_t pred = 0u;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  elect.sync _|p, 0xFFFFFFFF;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred)
    );
    return pred;
}

__device__ __forceinline__ void fa_mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void fa_fence_mbar_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void fa_mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        "  .reg .b64 state;\n"
        "  mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 state, [%0], %1;\n"
        "}\n"
        :: "r"(addr), "r"(tx_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void fa_mbar_wait_parity(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        "  .reg .pred complete;\n"
        "FA_WAIT_MBAR_%=:\n"
        "  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 complete, [%0], %1, 0x989680;\n"
        "  @!complete bra FA_WAIT_MBAR_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase)
        : "memory"
    );
}

__device__ __forceinline__ void fa_tma_bulk_g2s(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
    uint32_t dst_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr)
        : "memory"
    );
}

// TS-path tcgen05.mma: Operand A resident in TMEM (`[a_tmem]`), Operand B in SMEM (`b_desc`),
// Accumulator D in TMEM (`[d_tmem]`). Zero SMEM traffic for Q and P!
__device__ __forceinline__ void fa_tcgen05_mma_tmem_a_f16(
    uint32_t tmem_d, uint32_t tmem_a, uint64_t desc_b, uint32_t idesc, uint32_t enable_input_d) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.u32 p, %4, 0;\n"
        "  tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n"
        "}\n"
        :: "r"(tmem_d), "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(enable_input_d)
        : "memory"
    );
}

__device__ __forceinline__ void fa_tcgen05_wait_st() {
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void fa_tcgen05_ld_32x32b_x16(uint32_t taddr, uint32_t (&r)[16]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),
          "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
          "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(taddr)
        : "memory"
    );
}

__device__ __forceinline__ void fa_tcgen05_st_32x32b_x16(uint32_t taddr, const uint32_t (&r)[16]) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 "
        "[%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};\n"
        :: "r"(taddr),
           "r"(r[0]),  "r"(r[1]),  "r"(r[2]),  "r"(r[3]),
           "r"(r[4]),  "r"(r[5]),  "r"(r[6]),  "r"(r[7]),
           "r"(r[8]),  "r"(r[9]),  "r"(r[10]), "r"(r[11]),
           "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15])
        : "memory"
    );
}

// PTX ISA 8.7 64-bit SMEM Descriptor for SWIZZLE_128B (128B row width = 64 FP16 elems, Swizzle<3,4,3>)
// Requires 1024B-aligned SMEM base so base_offset == 0.
// SBO = 8 rows * 128B = 1024B (>> 4 = 64), LBO = 16B (>> 4 = 1), version = 1, layout_type = 2 (SWIZZLE_128B).
__device__ __forceinline__ uint64_t fa_make_smem_desc_swiz128(const void* smem_ptr) {
    uint32_t addr16 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr)) >> 4;
    uint64_t desc = 0ULL;
    desc |= static_cast<uint64_t>(addr16 & 0x3FFFu);
    desc |= (1ULL  << 16); // LBO = 16B >> 4 = 1
    desc |= (64ULL << 32); // SBO = 1024B >> 4 = 64 (8 rows x 128B)
    desc |= (1ULL  << 46); // SM100 tcgen05 descriptor version = 1
    desc |= (2ULL  << 61); // layout_type = 2 (SWIZZLE_128B)
    return desc;
}

// PTX ISA 8.7 32-bit Instruction Descriptor for tcgen05.mma.cta_group::1.kind::f16
// A=FP16 (TMEM, always K-major), B=FP16 (SMEM, b_major=0 for K, b_major=1 for V), D=F32 (TMEM, M=128)
__device__ __forceinline__ uint32_t fa_make_idesc_f16_m128(uint32_t n_dim, uint32_t b_major) {
    uint32_t idesc = 0u;
    idesc |= (1u << 4);           // c_format = 1 (F32)
    // a_format = 0 (FP16), b_format = 0 (FP16), a_major = 0 (K-major in TMEM)
    idesc |= ((b_major & 1u) << 16);
    idesc |= ((n_dim >> 3) << 17);
    idesc |= ((128u  >> 4) << 24); // M = 128 (Layout D)
    return idesc;
}

// ---------------------------------------------------------------------------
// Datacenter Blackwell 4-Stage 1D TMA Decode Ring Buffer (`TILE_T = 8`, D = 256)
//   - 32.8 KiB total SMEM (1024B-aligned for optimal TMA burst throughput).
//   - 3 stages in flight concurrently with hardware 1D TMA (`cp.async.bulk`) +
//     parallel warp-1 scale prefetch for FP8 E4M3 / Q8_0 (0 redundant HBM scale loads!).
// ---------------------------------------------------------------------------
union alignas(1024) Sm100DecodeSmemRing4 {
    struct {
        uint16_t k[4][8][256]; // 16,384 B
        uint16_t v[4][8][256]; // 16,384 B -> 32,768 B exact
    } f16;
    struct {
        uint8_t  k[4][8][256]; //  8,192 B
        uint8_t  v[4][8][256]; //  8,192 B
        float    k_sc[4][8];   //    128 B
        float    v_sc[4][8];   //    128 B -> 16,640 B total
    } i8;
    struct {
        float    o[8][256];    //  8,192 B (post-loop warp-merge, aliases dead KV!)
        float    m[8];         //     32 B
        float    l[8];         //     32 B
    } merge;
    float s_red[8][4];         //    128 B (general fallback path)
};

template <uint8_t KV_DTYPE>
__device__ __forceinline__ void sm100_decode_ring4_issue_tma(
    Sm100DecodeSmemRing4& smem,
    uint64_t* mbar,
    uint32_t stage,
    const void* k_pool,
    const void* v_pool,
    const uint16_t* k_sc,
    const uint16_t* v_sc,
    const uint32_t* ptable,
    uint32_t t_base,
    uint32_t sp_end,
    uint32_t n_kv,
    uint32_t kv_h,
    uint32_t page_tokens,
    uint32_t warp,
    uint32_t lane) {
    constexpr bool     IS_QUANT  = (KV_DTYPE == OFLO_KV_FP8_E4M3 || KV_DTYPE == OFLO_KV_Q8_0);
    constexpr uint32_t ROW_BYTES = IS_QUANT ? 256u : 512u;

    const uint32_t valid_t = (t_base < sp_end) ? min(8u, sp_end - t_base) : 0u;
    if (valid_t == 0u) return;

    const bool aligned_page16 = (page_tokens == 16u && (t_base & 7u) == 0u);

    // Warp 0 elected thread issues hardware 1D TMA bulk copies for K and V
    if (warp == 0u && fa_elect_one_sync()) {
        fa_mbar_arrive_expect_tx(mbar, valid_t * ROW_BYTES * 2u);
        const uint8_t* kp = reinterpret_cast<const uint8_t*>(k_pool);
        const uint8_t* vp = reinterpret_cast<const uint8_t*>(v_pool);
        uint8_t* k_dst = IS_QUANT ? &smem.i8.k[stage][0][0]
                                  : reinterpret_cast<uint8_t*>(&smem.f16.k[stage][0][0]);
        uint8_t* v_dst = IS_QUANT ? &smem.i8.v[stage][0][0]
                                  : reinterpret_cast<uint8_t*>(&smem.f16.v[stage][0][0]);

        if (aligned_page16) {
            const uint32_t pp = __ldg(ptable + (t_base >> 4));
            const uint32_t ps = (t_base & 15u);
            const size_t base_hs = (static_cast<size_t>(pp) * 16u + ps) * n_kv + kv_h;
            if (n_kv == 1u) {
                // Entire 8-token chunk is contiguous in HBM3e -> ONLY 2 TMA bulk transfers!
                const uint32_t bytes = valid_t * ROW_BYTES;
                fa_tma_bulk_g2s(k_dst, kp + base_hs * ROW_BYTES, bytes, mbar);
                fa_tma_bulk_g2s(v_dst, vp + base_hs * ROW_BYTES, bytes, mbar);
            } else {
                const size_t row_step = static_cast<size_t>(n_kv) * ROW_BYTES;
                const uint8_t* k_src = kp + base_hs * ROW_BYTES;
                const uint8_t* v_src = vp + base_hs * ROW_BYTES;
                for (uint32_t t = 0u; t < valid_t; ++t) {
                    fa_tma_bulk_g2s(k_dst + t * ROW_BYTES, k_src + t * row_step, ROW_BYTES, mbar);
                    fa_tma_bulk_g2s(v_dst + t * ROW_BYTES, v_src + t * row_step, ROW_BYTES, mbar);
                }
            }
        } else {
            for (uint32_t t = 0u; t < valid_t; ++t) {
                const uint32_t pos = t_base + t;
                const uint32_t pp  = __ldg(ptable + (pos / page_tokens));
                const uint32_t ps  = pos % page_tokens;
                const size_t   hs  = (static_cast<size_t>(pp) * page_tokens + ps) * n_kv + kv_h;
                fa_tma_bulk_g2s(k_dst + t * ROW_BYTES, kp + hs * ROW_BYTES, ROW_BYTES, mbar);
                fa_tma_bulk_g2s(v_dst + t * ROW_BYTES, vp + hs * ROW_BYTES, ROW_BYTES, mbar);
            }
        }
    }

    // Warp 1 concurrently loads per-(token, head) FP16 scale metadata in ONE cycle!
    if constexpr (IS_QUANT) {
        if (warp == 1u && lane < 16u) {
            const uint32_t tok  = lane & 7u;
            const uint32_t is_v = lane >> 3;
            float sc = 1.0f;
            if (tok < valid_t) {
                size_t hs;
                if (aligned_page16) {
                    const uint32_t pp = __ldg(ptable + (t_base >> 4));
                    const uint32_t ps = (t_base & 15u) + tok;
                    hs = (static_cast<size_t>(pp) * 16u + ps) * n_kv + kv_h;
                } else {
                    const uint32_t pos = t_base + tok;
                    const uint32_t pp  = __ldg(ptable + (pos / page_tokens));
                    const uint32_t ps  = pos % page_tokens;
                    hs = (static_cast<size_t>(pp) * page_tokens + ps) * n_kv + kv_h;
                }
                const uint16_t* sp = (is_v == 0u) ? k_sc : v_sc;
                sc = sm100_load_scale_f32(sp, hs);
            }
            if (is_v == 0u) {
                smem.i8.k_sc[stage][tok] = sc;
            } else {
                smem.i8.v_sc[stage][tok] = sc;
            }
        }
    }
}

template <uint8_t KV_DTYPE>
__device__ __forceinline__ float sm100_decode_local_dot8(
    const Sm100DecodeSmemRing4& smem, uint32_t stage, uint32_t tok, uint32_t lane, const float q[8]) {
    if constexpr (KV_DTYPE == OFLO_KV_FP16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&smem.f16.k[stage][tok][lane * 8u]);
        float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        float a = fmaf(q[1], k0.y, q[0] * k0.x);
        float b = fmaf(q[3], k1.y, q[2] * k1.x);
        float c = fmaf(q[5], k2.y, q[4] * k2.x);
        float d = fmaf(q[7], k3.y, q[6] * k3.x);
        return (a + b) + (c + d);
    } else if constexpr (KV_DTYPE == OFLO_KV_BF16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&smem.f16.k[stage][tok][lane * 8u]);
        float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 k2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 k3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        float a = fmaf(q[1], k0.y, q[0] * k0.x);
        float b = fmaf(q[3], k1.y, q[2] * k1.x);
        float c = fmaf(q[5], k2.y, q[4] * k2.x);
        float d = fmaf(q[7], k3.y, q[6] * k3.x);
        return (a + b) + (c + d);
    } else if constexpr (KV_DTYPE == OFLO_KV_FP8_E4M3) {
        const uint2 raw = *reinterpret_cast<const uint2*>(&smem.i8.k[stage][tok][lane * 8u]);
        uint32_t h0 = fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x & 0xFFFFu));
        uint32_t h1 = fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x >> 16));
        uint32_t h2 = fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.y & 0xFFFFu));
        uint32_t h3 = fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.y >> 16));
        float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        float a = fmaf(q[1], k0.y, q[0] * k0.x);
        float b = fmaf(q[3], k1.y, q[2] * k1.x);
        float c = fmaf(q[5], k2.y, q[4] * k2.x);
        float d = fmaf(q[7], k3.y, q[6] * k3.x);
        return (a + b) + (c + d);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(&smem.i8.k[stage][tok][lane * 8u]);
        float2 k0, k1, k2, k3;
        fa_i8x4_to_f32x2_pair(raw.x, k0, k1);
        fa_i8x4_to_f32x2_pair(raw.y, k2, k3);
        float a = fmaf(q[1], k0.y, q[0] * k0.x);
        float b = fmaf(q[3], k1.y, q[2] * k1.x);
        float c = fmaf(q[5], k2.y, q[4] * k2.x);
        float d = fmaf(q[7], k3.y, q[6] * k3.x);
        return (a + b) + (c + d);
    }
}

template <uint8_t KV_DTYPE>
__device__ __forceinline__ void sm100_decode_accum_v8_typed(
    const Sm100DecodeSmemRing4& smem, uint32_t stage, uint32_t tok, uint32_t lane, float p, float o[8]) {
    if constexpr (KV_DTYPE == OFLO_KV_FP16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&smem.f16.v[stage][tok][lane * 8u]);
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        o[0] = fmaf(p, v0.x, o[0]); o[1] = fmaf(p, v0.y, o[1]);
        o[2] = fmaf(p, v1.x, o[2]); o[3] = fmaf(p, v1.y, o[3]);
        o[4] = fmaf(p, v2.x, o[4]); o[5] = fmaf(p, v2.y, o[5]);
        o[6] = fmaf(p, v3.x, o[6]); o[7] = fmaf(p, v3.y, o[7]);
    } else if constexpr (KV_DTYPE == OFLO_KV_BF16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&smem.f16.v[stage][tok][lane * 8u]);
        float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        o[0] = fmaf(p, v0.x, o[0]); o[1] = fmaf(p, v0.y, o[1]);
        o[2] = fmaf(p, v1.x, o[2]); o[3] = fmaf(p, v1.y, o[3]);
        o[4] = fmaf(p, v2.x, o[4]); o[5] = fmaf(p, v2.y, o[5]);
        o[6] = fmaf(p, v3.x, o[6]); o[7] = fmaf(p, v3.y, o[7]);
    } else if constexpr (KV_DTYPE == OFLO_KV_FP8_E4M3) {
        const float pw = p * smem.i8.v_sc[stage][tok];
        const uint2 raw = *reinterpret_cast<const uint2*>(&smem.i8.v[stage][tok][lane * 8u]);
        uint32_t h0 = fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x & 0xFFFFu));
        uint32_t h1 = fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x >> 16));
        uint32_t h2 = fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.y & 0xFFFFu));
        uint32_t h3 = fa_cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(raw.y >> 16));
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        o[0] = fmaf(pw, v0.x, o[0]); o[1] = fmaf(pw, v0.y, o[1]);
        o[2] = fmaf(pw, v1.x, o[2]); o[3] = fmaf(pw, v1.y, o[3]);
        o[4] = fmaf(pw, v2.x, o[4]); o[5] = fmaf(pw, v2.y, o[5]);
        o[6] = fmaf(pw, v3.x, o[6]); o[7] = fmaf(pw, v3.y, o[7]);
    } else {
        const float pw = p * smem.i8.v_sc[stage][tok];
        const uint2 raw = *reinterpret_cast<const uint2*>(&smem.i8.v[stage][tok][lane * 8u]);
        float2 v0, v1, v2, v3;
        fa_i8x4_to_f32x2_pair(raw.x, v0, v1);
        fa_i8x4_to_f32x2_pair(raw.y, v2, v3);
        o[0] = fmaf(pw, v0.x, o[0]); o[1] = fmaf(pw, v0.y, o[1]);
        o[2] = fmaf(pw, v1.x, o[2]); o[3] = fmaf(pw, v1.y, o[3]);
        o[4] = fmaf(pw, v2.x, o[4]); o[5] = fmaf(pw, v2.y, o[5]);
        o[6] = fmaf(pw, v3.x, o[6]); o[7] = fmaf(pw, v3.y, o[7]);
    }
}

template <uint8_t KV_DTYPE, uint32_t BATCH, uint32_t TOK_STRIDE>
__device__ __forceinline__ void sm100_decode_process_batch(
    const Sm100DecodeSmemRing4& smem,
    uint32_t stage,
    uint32_t tok_start,
    uint32_t valid_t,
    uint32_t lane,
    bool     has_softcap,
    float    softcap_log2e,
    const float q[8],
    float&   m_run,
    float&   l_run,
    float    o[8]) {
    float dots[BATCH];
    #pragma unroll
    for (uint32_t k = 0u; k < BATCH; ++k) {
        const uint32_t tok = tok_start + k * TOK_STRIDE;
        dots[k] = (tok < valid_t) ? sm100_decode_local_dot8<KV_DTYPE>(smem, stage, tok, lane, q) : 0.0f;
    }

    // Interleaved warp reduction across all `BATCH` tokens hides SHFL latency
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (uint32_t k = 0u; k < BATCH; ++k) {
            dots[k] += __shfl_xor_sync(0xFFFFFFFFu, dots[k], off);
        }
    }

    float tile_max = -1e30f;
    #pragma unroll
    for (uint32_t k = 0u; k < BATCH; ++k) {
        const uint32_t tok = tok_start + k * TOK_STRIDE;
        if (tok < valid_t) {
            float sc = dots[k];
            if constexpr (KV_DTYPE == OFLO_KV_FP8_E4M3 || KV_DTYPE == OFLO_KV_Q8_0) {
                sc *= smem.i8.k_sc[stage][tok];
            }
            if (has_softcap) {
                sc = tanhf(sc) * softcap_log2e;
            }
            dots[k] = sc;
            tile_max = fmaxf(tile_max, sc);
        } else {
            dots[k] = -1e30f;
        }
    }

    if (tile_max <= -1e29f) return;

    const float m_new = fmaxf(m_run, tile_max);
    const float alpha = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;

    if (alpha != 1.0f) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j] *= alpha;
        }
    }

    float probs[BATCH];
    float l_tile = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < BATCH; ++k) {
        const uint32_t tok = tok_start + k * TOK_STRIDE;
        const float p = (tok < valid_t) ? exp2f(dots[k] - m_new) : 0.0f;
        probs[k] = p;
        l_tile += p;
    }

    #pragma unroll
    for (uint32_t k = 0u; k < BATCH; ++k) {
        const uint32_t tok = tok_start + k * TOK_STRIDE;
        if (tok < valid_t) {
            sm100_decode_accum_v8_typed<KV_DTYPE>(smem, stage, tok, lane, probs[k], o);
        }
    }

    l_run = fmaf(alpha, l_run, l_tile);
    m_run = m_new;
}

template <uint8_t KV_DTYPE, uint32_t G>
__device__ __forceinline__ void sm100_decode_splitkv_d256_tma_ring4(
    Sm100DecodeSmemRing4& smem,
    uint64_t (&s_mbar)[4],
    const OfloFlashAttnDesc& desc,
    uint32_t sp,
    uint32_t kv_h,
    uint32_t h_base,
    uint32_t qi) {
    constexpr uint32_t WPH = 8u / G; // warps per Q head: 8, 4, 2, or 1
    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t q_sub = wid / WPH;
    const uint32_t w_sub = wid % WPH;
    const uint32_t h     = h_base + q_sub;

    const uint32_t q_pos      = desc.start_pos + qi;
    const uint32_t kv_end     = desc.causal ? min(desc.kv_len, q_pos + 1u) : desc.kv_len;
    const uint32_t kv_min     = (desc.sliding_window > 0u && kv_end > desc.sliding_window)
        ? (kv_end - desc.sliding_window) : 0u;
    const uint32_t total_span = (kv_end > kv_min) ? (kv_end - kv_min) : 0u;
    const uint32_t per_split  = (total_span + desc.n_splits - 1u) / desc.n_splits;
    const uint32_t sp_beg     = kv_min + sp * per_split;
    const uint32_t sp_end     = min(kv_end, sp_beg + per_split);

    float* part_o   = reinterpret_cast<float*>(desc.split_partial_o_ptr);
    float* part_lse = reinterpret_cast<float*>(desc.split_partial_lse_ptr);

    if (sp_beg >= sp_end) {
        if (w_sub == 0u) {
            const size_t p_idx = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits + sp;
            float* dst = part_o + p_idx * 256u + lane * 8u;
            *reinterpret_cast<float4*>(dst + 0u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(dst + 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (lane == 0u) {
                part_lse[p_idx * 2u + 0u] = -1e30f;
                part_lse[p_idx * 2u + 1u] = 0.0f;
            }
        }
        return;
    }

    if (wid == 0u && fa_elect_one_sync()) {
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            fa_mbar_init(&s_mbar[s], 1u);
        }
        fa_fence_mbar_init();
    }
    __syncthreads();

    const bool  has_softcap   = (desc.logit_softcap > 0.0f);
    const float softcap_log2e = desc.logit_softcap * kLog2E;
    const float q_pre_scale   = has_softcap ? (desc.scale / desc.logit_softcap) : (desc.scale * kLog2E);

    float q[8];
    const size_t q_off = (static_cast<size_t>(qi) * desc.n_head + h) * 256u + lane * 8u;
    if (desc.q_is_fp16) {
        uint4 raw = ldg_nc_u128(reinterpret_cast<const uint16_t*>(desc.q_ptr) + q_off);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        q[0] = f0.x * q_pre_scale; q[1] = f0.y * q_pre_scale;
        q[2] = f1.x * q_pre_scale; q[3] = f1.y * q_pre_scale;
        q[4] = f2.x * q_pre_scale; q[5] = f2.y * q_pre_scale;
        q[6] = f3.x * q_pre_scale; q[7] = f3.y * q_pre_scale;
    } else {
        const float* qp = reinterpret_cast<const float*>(desc.q_ptr) + q_off;
        float4 f0 = *reinterpret_cast<const float4*>(qp + 0u);
        float4 f1 = *reinterpret_cast<const float4*>(qp + 4u);
        q[0] = f0.x * q_pre_scale; q[1] = f0.y * q_pre_scale;
        q[2] = f0.z * q_pre_scale; q[3] = f0.w * q_pre_scale;
        q[4] = f1.x * q_pre_scale; q[5] = f1.y * q_pre_scale;
        q[6] = f1.z * q_pre_scale; q[7] = f1.w * q_pre_scale;
    }

    const void*     k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void*     v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc   = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc   = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o[8]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t split_len = sp_end - sp_beg;
    const uint32_t n_tiles   = (split_len + 7u) >> 3;

    // Pack all 4 mbarrier parity phases into 1 scalar register (zero local-mem indexing!)
    uint32_t phase_mask = 0u;

    // Prologue: launch up to 3 hardware 1D TMA stages + warp-1 scale prefetch
    sm100_decode_ring4_issue_tma<KV_DTYPE>(
        smem, &s_mbar[0], 0u, k_pool, v_pool, k_sc, v_sc, ptable,
        sp_beg, sp_end, desc.n_kv, kv_h, desc.page_tokens, wid, lane);
    if (n_tiles > 1u) {
        sm100_decode_ring4_issue_tma<KV_DTYPE>(
            smem, &s_mbar[1], 1u, k_pool, v_pool, k_sc, v_sc, ptable,
            sp_beg + 8u, sp_end, desc.n_kv, kv_h, desc.page_tokens, wid, lane);
    }
    if (n_tiles > 2u) {
        sm100_decode_ring4_issue_tma<KV_DTYPE>(
            smem, &s_mbar[2], 2u, k_pool, v_pool, k_sc, v_sc, ptable,
            sp_beg + 16u, sp_end, desc.n_kv, kv_h, desc.page_tokens, wid, lane);
    }
    // Publish warp-1's prologue scale writes to all warps (without stalling TMA!)
    if constexpr (KV_DTYPE == OFLO_KV_FP8_E4M3 || KV_DTYPE == OFLO_KV_Q8_0) {
        __syncthreads();
    }

    // Main loop: 3 stages in flight concurrently, ONLY ONE `__syncthreads()` per 8-token tile!
    for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
        const uint32_t cur     = tile & 3u;
        const uint32_t t_base  = sp_beg + (tile << 3);
        const uint32_t valid_t = min(8u, sp_end - t_base);

        // Wait for stage `cur` TMA payload completion
        fa_mbar_wait_parity(&s_mbar[cur], (phase_mask >> cur) & 1u);
        phase_mask ^= (1u << cur);

        // Stage `(tile + 3) & 3` == `(tile - 1) & 3` is guaranteed free after prev `__syncthreads()`!
        if (tile + 3u < n_tiles) {
            const uint32_t nxt = (tile + 3u) & 3u;
            sm100_decode_ring4_issue_tma<KV_DTYPE>(
                smem, &s_mbar[nxt], nxt, k_pool, v_pool, k_sc, v_sc, ptable,
                sp_beg + ((tile + 3u) << 3), sp_end, desc.n_kv, kv_h, desc.page_tokens, wid, lane);
        }

        if constexpr (WPH == 1u) {
            sm100_decode_process_batch<KV_DTYPE, 4u, 1u>(
                smem, cur, 0u, valid_t, lane, has_softcap, softcap_log2e, q, m_run, l_run, o);
            if (valid_t > 4u) {
                sm100_decode_process_batch<KV_DTYPE, 4u, 1u>(
                    smem, cur, 4u, valid_t, lane, has_softcap, softcap_log2e, q, m_run, l_run, o);
            }
        } else if constexpr (WPH == 2u) {
            sm100_decode_process_batch<KV_DTYPE, 4u, 2u>(
                smem, cur, w_sub, valid_t, lane, has_softcap, softcap_log2e, q, m_run, l_run, o);
        } else if constexpr (WPH == 4u) {
            sm100_decode_process_batch<KV_DTYPE, 2u, 4u>(
                smem, cur, w_sub, valid_t, lane, has_softcap, softcap_log2e, q, m_run, l_run, o);
        } else {
            sm100_decode_process_batch<KV_DTYPE, 1u, 8u>(
                smem, cur, w_sub, valid_t, lane, has_softcap, softcap_log2e, q, m_run, l_run, o);
        }

        // Release stage `cur` for reuse on `tile + 4` and publish warp-1's scale prefetch for `tile + 3`
        __syncthreads();
    }

    if constexpr (WPH == 1u) {
        const size_t p_idx = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits + sp;
        const float inv_l  = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* dst = part_o + p_idx * 256u + lane * 8u;
        *reinterpret_cast<float4*>(dst + 0u) =
            make_float4(o[0] * inv_l, o[1] * inv_l, o[2] * inv_l, o[3] * inv_l);
        *reinterpret_cast<float4*>(dst + 4u) =
            make_float4(o[4] * inv_l, o[5] * inv_l, o[6] * inv_l, o[7] * inv_l);
        if (lane == 0u) {
            part_lse[p_idx * 2u + 0u] = (l_run > 0.0f) ? (m_run * kLn2) : -1e30f;
            part_lse[p_idx * 2u + 1u] = l_run;
        }
    } else {
        // Post-loop warp merge aliases dead KV SMEM (all warps already passed final `__syncthreads()`)
        float* s_dst = &smem.merge.o[wid][lane * 8u];
        *reinterpret_cast<float4*>(s_dst + 0u) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(s_dst + 4u) = make_float4(o[4], o[5], o[6], o[7]);
        if (lane == 0u) {
            smem.merge.m[wid] = m_run;
            smem.merge.l[wid] = l_run;
        }
        __syncthreads();

        if (w_sub == 0u) {
            const uint32_t w0 = q_sub * WPH;
            float m_tot = -1e30f;
            #pragma unroll
            for (uint32_t w = 0u; w < WPH; ++w) {
                if (smem.merge.l[w0 + w] > 0.0f) {
                    m_tot = fmaxf(m_tot, smem.merge.m[w0 + w]);
                }
            }
            float l_tot = 0.0f;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t w = 0u; w < WPH; ++w) {
                const float lw = smem.merge.l[w0 + w];
                if (lw > 0.0f) {
                    const float sc = exp2f(smem.merge.m[w0 + w] - m_tot);
                    l_tot += lw * sc;
                    const float* src = &smem.merge.o[w0 + w][lane * 8u];
                    float4 a0 = *reinterpret_cast<const float4*>(src + 0u);
                    float4 a1 = *reinterpret_cast<const float4*>(src + 4u);
                    acc[0] = fmaf(sc, a0.x, acc[0]); acc[1] = fmaf(sc, a0.y, acc[1]);
                    acc[2] = fmaf(sc, a0.z, acc[2]); acc[3] = fmaf(sc, a0.w, acc[3]);
                    acc[4] = fmaf(sc, a1.x, acc[4]); acc[5] = fmaf(sc, a1.y, acc[5]);
                    acc[6] = fmaf(sc, a1.z, acc[6]); acc[7] = fmaf(sc, a1.w, acc[7]);
                }
            }
            const size_t p_idx = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits + sp;
            const float inv_l  = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            float* dst = part_o + p_idx * 256u + lane * 8u;
            *reinterpret_cast<float4*>(dst + 0u) =
                make_float4(acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l);
            *reinterpret_cast<float4*>(dst + 4u) =
                make_float4(acc[4] * inv_l, acc[5] * inv_l, acc[6] * inv_l, acc[7] * inv_l);
            if (lane == 0u) {
                part_lse[p_idx * 2u + 0u] = (l_tot > 0.0f) ? (m_tot * kLn2) : -1e30f;
                part_lse[p_idx * 2u + 1u] = l_tot;
            }
        }
    }
}

template <uint8_t KV_DTYPE>
__device__ __forceinline__ void sm100_decode_dispatch_g(
    Sm100DecodeSmemRing4& smem,
    uint64_t (&s_mbar)[4],
    const OfloFlashAttnDesc& desc,
    uint32_t G,
    uint32_t sp,
    uint32_t kv_h,
    uint32_t h_base,
    uint32_t qi) {
    if (G == 8u) {
        sm100_decode_splitkv_d256_tma_ring4<KV_DTYPE, 8u>(smem, s_mbar, desc, sp, kv_h, h_base, qi);
    } else if (G == 4u) {
        sm100_decode_splitkv_d256_tma_ring4<KV_DTYPE, 4u>(smem, s_mbar, desc, sp, kv_h, h_base, qi);
    } else if (G == 2u) {
        sm100_decode_splitkv_d256_tma_ring4<KV_DTYPE, 2u>(smem, s_mbar, desc, sp, kv_h, h_base, qi);
    } else {
        sm100_decode_splitkv_d256_tma_ring4<KV_DTYPE, 1u>(smem, s_mbar, desc, sp, kv_h, h_base, qi);
    }
}

#endif // OFLO_HAS_SM100A_TCGEN05

} // namespace

// ---------------------------------------------------------------------------
// 1. Datacenter Blackwell TMEM + tcgen05.mma + 1D TMA Quantized Paged FlashAttention Prefill
//    - Fast TMEM FlashAttention-4 path (`BR = 128, BC = 32, head_dim <= 256, % 16 == 0,
//      blockDim.x >= 128`): Q, S/P, O stay 100% in TMEM; K & V double-buffered in 32 KiB
//      SWIZZLE_128B SMEM + 8 KiB TMA staging + 384 B scale cache (~41.3 KiB < 48 KiB).
//    - Hardware 1D TMA for ALL 4 KV dtypes (`FP16`, `BF16`, `FP8_E4M3`, `Q8_0`):
//      FP8/Q8_0 load all 32 tokens in ONE TMA batch with zero-multiply deferred-scale K
//      (`cvt.rn.f16x2.e4m3x2` / 0-ULP `PRMT+0x6400`), applying exact FP32 K scale in TMEM!
//    - Handles BOTH untiled `(q_len, n_head)` (dispatch.rs) AND tiled `(ceil(q_len/128), n_head)`.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void oflo_flash_attn_prefill_sm100(OfloFlashAttnDesc desc) {
    if (desc.q_len == 0u || desc.n_head == 0u || desc.head_dim == 0u) return;

#if OFLO_HAS_SM100A_TCGEN05
    if (blockDim.x >= 128u && desc.head_dim <= 256u && (desc.head_dim & 15u) == 0u) {
        constexpr uint32_t BR     = 128u;
        constexpr uint32_t BC     = 32u;
        constexpr uint32_t D_STEP = 64u; // 128B per SWIZZLE_128B stripe

        const uint32_t n_q_tiles = (desc.q_len + BR - 1u) / BR;
        // CTA-uniform early exit BEFORE TMEM alloc for excess CTAs in untiled (q_len, n_head) grids
        if (blockIdx.x >= n_q_tiles || blockIdx.y >= desc.n_head) return;

        // Reverse causal block scheduling eliminates wave-tail imbalance on B100/B200/B300
        const uint32_t q_blk_idx = desc.causal ? (n_q_tiles - 1u - blockIdx.x) : blockIdx.x;
        const uint32_t q_block   = q_blk_idx * BR;
        const uint32_t h         = blockIdx.y;

        // ~41.3 KiB total static SMEM (< 48 KiB default limit):
        //   sKV[0]: K[n_d64][32][64] (SWIZZLE_128B), sKV[1]: V[n_d64][32][64] (SWIZZLE_128B)
        //   sTmaKV: 8 KiB TMA landing buffer (16x256 FP16/BF16 OR full 32x256 FP8/Q8_0!)
        //   sKScales[2][32] + sVScales[32]: 384 B coalesced quantized scale cache
        __shared__ alignas(1024) uint16_t sKV[2][4][BC][D_STEP]; // 32,768 B
        __shared__ alignas(1024) uint8_t  sTmaKV[8192];          //  8,192 B
        __shared__ float    sKScales[2][BC];                     //    256 B
        __shared__ float    sVScales[BC];                        //    128 B
        __shared__ uint32_t s_tmem_base;
        __shared__ alignas(8) uint64_t s_mbar_tma;
        __shared__ alignas(8) uint64_t s_mbar_qk;
        __shared__ alignas(8) uint64_t s_mbar_pv;

        const uint32_t tid      = threadIdx.x;
        const uint32_t nthreads = blockDim.x;
        const uint32_t warp     = tid >> 5;
        const uint32_t lane     = tid & 31u;

        const uint32_t head_dim        = desc.head_dim;
        const uint32_t n_d64           = (head_dim + D_STEP - 1u) / D_STEP; // 1..4
        const uint32_t head_dim_pad64  = n_d64 * D_STEP;                    // 64, 128, 192, or 256
        const uint32_t q_tmem_cols     = head_dim_pad64 >> 1;               // 32, 64, 96, or 128
        const uint32_t o_tmem_cols     = head_dim_pad64;                    // 64, 128, 192, or 256
        const uint32_t tmem_alloc_cols = (n_d64 == 1u) ? 128u : ((n_d64 == 2u) ? 256u : 512u);

        // Allocate TMEM once for Q (FP16), S/P (FP32 -> FP16), and O (FP32)
        if (warp == 0u) {
            tcgen05_alloc_cta1(&s_tmem_base, tmem_alloc_cols);
            tcgen05_relinquish_alloc_permit_cta1();
        }
        if (warp == 0u && fa_elect_one_sync()) {
            fa_mbar_init(&s_mbar_tma, 1u);
            fa_mbar_init(&s_mbar_qk,  1u);
            fa_mbar_init(&s_mbar_pv,  1u);
            fa_fence_mbar_init();
        }
        __syncthreads();

        const uint32_t tmem_Q = s_tmem_base;
        const uint32_t tmem_S = s_tmem_base + q_tmem_cols;
        const uint32_t tmem_P = tmem_S; // P[128, 32] FP16 (16 cols) reuses S[128, 32] FP32 (32 cols)
        const uint32_t tmem_O = tmem_S + 32u;

        const uint32_t gqa_ratio = desc.n_head / desc.n_kv;
        const uint32_t kv_h      = h / gqa_ratio;

        const void*     k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
        const void*     v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
        const uint16_t* k_sc   = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
        const uint16_t* v_sc   = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
        const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

        // 1. Load Q[q_block..+127, 0..head_dim_pad64) ONCE directly into TMEM (`tmem_Q`)
        if (warp < 4u) {
            const uint32_t lq = warp * 32u + lane;
            const uint32_t gq = q_block + lq;
            const uint32_t tmem_row_off = (warp * 32u) << 16;

            for (uint32_t d32 = 0u; d32 < head_dim_pad64; d32 += 32u) {
                uint32_t q_packed[16];
                if (gq < desc.q_len && d32 < head_dim) {
                    const size_t q_row_base = (static_cast<size_t>(gq) * desc.n_head + h) * desc.head_dim;
                    if (desc.q_is_fp16) {
                        const uint16_t* qp = reinterpret_cast<const uint16_t*>(desc.q_ptr) + q_row_base + d32;
                        #pragma unroll
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            if (d32 + c * 8u + 8u <= head_dim) {
                                uint4 u = ((reinterpret_cast<uintptr_t>(qp + c * 8u) & 15u) == 0u)
                                    ? ldg_nc_u128(qp + c * 8u)
                                    : *reinterpret_cast<const uint4*>(qp + c * 8u);
                                q_packed[c * 4u + 0u] = u.x;
                                q_packed[c * 4u + 1u] = u.y;
                                q_packed[c * 4u + 2u] = u.z;
                                q_packed[c * 4u + 3u] = u.w;
                            } else {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    uint32_t dd = d32 + c * 8u + j * 2u;
                                    uint16_t lo = (dd < head_dim) ? qp[c * 8u + j * 2u] : 0u;
                                    uint16_t hi = (dd + 1u < head_dim) ? qp[c * 8u + j * 2u + 1u] : 0u;
                                    q_packed[c * 4u + j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                                }
                            }
                        }
                    } else {
                        const float* qf = reinterpret_cast<const float*>(desc.q_ptr) + q_row_base + d32;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            uint32_t dd = d32 + j * 2u;
                            float f0 = (dd < head_dim) ? __ldg(qf + j * 2u) : 0.0f;
                            float f1 = (dd + 1u < head_dim) ? __ldg(qf + j * 2u + 1u) : 0.0f;
                            q_packed[j] = fa_pack_f32x2_to_f16x2(f0, f1);
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) q_packed[j] = 0u;
                }
                fa_tcgen05_st_32x32b_x16(tmem_Q + tmem_row_off + (d32 >> 1), q_packed);
            }
            fa_tcgen05_wait_st();
            tcgen05_fence_before_thread_sync();
        }
        __syncthreads();

        // Exact KV bounds for this BR = 128 query tile
        const uint32_t q_valid_end      = min(desc.q_len, q_block + BR);
        const uint32_t max_q_pos        = desc.start_pos + (q_valid_end - 1u);
        const uint32_t min_q_pos        = desc.start_pos + q_block;
        const uint32_t kv_block_hi      = desc.causal ? min(desc.kv_len, max_q_pos + 1u) : desc.kv_len;
        const uint32_t kv_block_lo      = (desc.sliding_window > 0u && min_q_pos + 1u > desc.sliding_window)
            ? (min_q_pos + 1u - desc.sliding_window)
            : 0u;
        const uint32_t kv_start_aligned = (kv_block_lo / BC) * BC;

        const bool     is_quant_kv    = (desc.kv_dtype == OFLO_KV_FP8_E4M3 || desc.kv_dtype == OFLO_KV_Q8_0);
        const uint32_t kv_row_bytes   = is_quant_kv ? head_dim : (head_dim * 2u);
        const bool     tma_k_eligible = ((desc.k_cache_ptr & 15ULL) == 0ULL) && ((kv_row_bytes & 15u) == 0u);
        const bool     tma_v_eligible = ((desc.v_cache_ptr & 15ULL) == 0ULL) && ((kv_row_bytes & 15u) == 0u);

        const float scale_log2e   = desc.scale * kLog2E;
        const bool  has_softcap   = (desc.logit_softcap > 0.0f);
        const float softcap_log2e = desc.logit_softcap * kLog2E;
        const float inv_softcap   = has_softcap ? (desc.scale / desc.logit_softcap) : 0.0f;
        const float score_mult    = has_softcap ? inv_softcap : scale_log2e;

        uint32_t tma_phase = 0u;
        uint32_t qk_phase  = 0u;
        uint32_t pv_phase  = 0u;

        // Collaborative KV tile loader into SWIZZLE_128B sKV[stage][d64][32][64]:
        //   - Quantized FP8/Q8_0 + TMA: ALL 32 tokens fit in 8 KiB `sTmaKV` in ONE single TMA batch!
        //     K uses zero-multiply deferred-scale conversion (`sKScales` applied in FP32 TMEM softmax!).
        //   - FP16/BF16 + TMA: 2x16-token TMA batches with page-aware page-table lookup.
        auto load_kv_tile_swiz128 = [&] __device__ (
            uint32_t stage, uint32_t kv_base, uint32_t kv_valid,
            const void* pool, const uint16_t* scales, float* smem_scales,
            bool use_tma, bool defer_scale) {
            const bool aligned_page16 = (desc.page_tokens == 16u && (kv_base & 15u) == 0u);

            if (is_quant_kv) {
                // Warp 1 (lanes 0..31) loads all 32 per-(token, head) FP16 scales in ONE coalesced wave
                if (warp == 1u) {
                    float sc = 1.0f;
                    if (lane < kv_valid) {
                        size_t hs;
                        if (aligned_page16) {
                            const uint32_t pp = __ldg(ptable + ((kv_base >> 4) + (lane >> 4)));
                            hs = (static_cast<size_t>(pp) * 16u + (lane & 15u)) * desc.n_kv + kv_h;
                        } else {
                            const uint32_t pos = kv_base + lane;
                            const uint32_t pp  = __ldg(ptable + (pos / desc.page_tokens));
                            hs = (static_cast<size_t>(pp) * desc.page_tokens + (pos % desc.page_tokens)) * desc.n_kv + kv_h;
                        }
                        sc = sm100_load_scale_f32(scales, hs);
                    }
                    smem_scales[lane] = defer_scale ? (sc * score_mult) : sc;
                }

                if (use_tma) {
                    // Single 32-token 1D TMA batch (<= 32 * 256 B = 8,192 B exact fit in sTmaKV!)
                    if (kv_valid > 0u) {
                        if (warp == 0u && fa_elect_one_sync()) {
                            fa_mbar_arrive_expect_tx(&s_mbar_tma, kv_valid * kv_row_bytes);
                            const uint8_t* p8 = reinterpret_cast<const uint8_t*>(pool);
                            if (aligned_page16 && desc.n_kv == 1u) {
                                const uint32_t n0  = min(16u, kv_valid);
                                const uint32_t pp0 = __ldg(ptable + (kv_base >> 4));
                                fa_tma_bulk_g2s(
                                    sTmaKV,
                                    p8 + static_cast<size_t>(pp0) * 16u * kv_row_bytes,
                                    n0 * kv_row_bytes,
                                    &s_mbar_tma);
                                if (kv_valid > 16u) {
                                    const uint32_t n1  = kv_valid - 16u;
                                    const uint32_t pp1 = __ldg(ptable + (kv_base >> 4) + 1u);
                                    fa_tma_bulk_g2s(
                                        sTmaKV + 16u * kv_row_bytes,
                                        p8 + static_cast<size_t>(pp1) * 16u * kv_row_bytes,
                                        n1 * kv_row_bytes,
                                        &s_mbar_tma);
                                }
                            } else if (aligned_page16) {
                                const uint32_t pp0 = __ldg(ptable + (kv_base >> 4));
                                const uint32_t pp1 = (kv_valid > 16u) ? __ldg(ptable + (kv_base >> 4) + 1u) : pp0;
                                const size_t row_step = static_cast<size_t>(desc.n_kv) * kv_row_bytes;
                                const uint8_t* base0 = p8 + (static_cast<size_t>(pp0) * 16u * desc.n_kv + kv_h) * kv_row_bytes;
                                const uint8_t* base1 = p8 + (static_cast<size_t>(pp1) * 16u * desc.n_kv + kv_h) * kv_row_bytes;
                                for (uint32_t t = 0u; t < kv_valid; ++t) {
                                    const uint8_t* src = (t < 16u) ? (base0 + t * row_step) : (base1 + (t - 16u) * row_step);
                                    fa_tma_bulk_g2s(sTmaKV + t * kv_row_bytes, src, kv_row_bytes, &s_mbar_tma);
                                }
                            } else {
                                for (uint32_t t = 0u; t < kv_valid; ++t) {
                                    const uint32_t pos = kv_base + t;
                                    const uint32_t pp  = __ldg(ptable + (pos / desc.page_tokens));
                                    const uint32_t ps  = pos % desc.page_tokens;
                                    const size_t   hs  = (static_cast<size_t>(pp) * desc.page_tokens + ps) * desc.n_kv + kv_h;
                                    fa_tma_bulk_g2s(sTmaKV + t * kv_row_bytes, p8 + hs * kv_row_bytes, kv_row_bytes, &s_mbar_tma);
                                }
                            }
                        }
                        fa_mbar_wait_parity(&s_mbar_tma, tma_phase);
                        tma_phase ^= 1u;
                    }
                    // Publish warp-1 `smem_scales` to all warps when V needs immediate scaling
                    if (!defer_scale) {
                        __syncthreads();
                    }

                    const uint32_t vecs_per_row = head_dim_pad64 >> 3;
                    const uint32_t valid_vecs   = head_dim >> 3;
                    const uint32_t total_vecs   = BC * vecs_per_row;
                    for (uint32_t v = tid; v < total_vecs; v += nthreads) {
                        const uint32_t lk   = v / vecs_per_row;
                        const uint32_t vd   = v - lk * vecs_per_row;
                        const uint32_t d64  = vd >> 3;
                        const uint32_t c8   = vd & 7u;
                        const uint32_t cswz = c8 ^ (lk & 7u);
                        uint4 data = make_uint4(0u, 0u, 0u, 0u);
                        if (lk < kv_valid && vd < valid_vecs) {
                            const uint2 raw = *reinterpret_cast<const uint2*>(sTmaKV + lk * kv_row_bytes + vd * 8u);
                            if (desc.kv_dtype == OFLO_KV_FP8_E4M3) {
                                data = defer_scale
                                    ? fa_dequant_fp8x8_to_f16x8_unscaled(raw)
                                    : fa_dequant_fp8x8_to_f16x8_scaled(raw, smem_scales[lk]);
                            } else {
                                data = defer_scale
                                    ? fa_dequant_q8x8_to_f16x8_unscaled(raw)
                                    : fa_dequant_q8x8_to_f16x8_scaled(raw, smem_scales[lk]);
                            }
                        }
                        *reinterpret_cast<uint4*>(&sKV[stage][d64][lk][cswz * 8u]) = data;
                    }
                    return;
                }

                // Non-TMA quantized fallback (unaligned base pointer)
                if (!defer_scale) {
                    __syncthreads();
                }
                const uint32_t vecs_per_row = head_dim_pad64 >> 3;
                const uint32_t valid_vecs   = head_dim >> 3;
                const uint32_t total_vecs   = BC * vecs_per_row;
                for (uint32_t v = tid; v < total_vecs; v += nthreads) {
                    const uint32_t lk   = v / vecs_per_row;
                    const uint32_t vd   = v - lk * vecs_per_row;
                    const uint32_t d64  = vd >> 3;
                    const uint32_t c8   = vd & 7u;
                    const uint32_t cswz = c8 ^ (lk & 7u);
                    uint4 data = make_uint4(0u, 0u, 0u, 0u);
                    if (lk < kv_valid && vd < valid_vecs) {
                        const uint32_t pos = kv_base + lk;
                        const uint32_t pp  = __ldg(ptable + (pos / desc.page_tokens));
                        const uint32_t ps  = pos % desc.page_tokens;
                        const size_t   hs  = (static_cast<size_t>(pp) * desc.page_tokens + ps) * desc.n_kv + kv_h;
                        const float    sc  = defer_scale ? 1.0f : smem_scales[lk];
                        data = sm100_load_kv_f16x8(pool, hs * desc.head_dim + vd * 8u, sc, desc.kv_dtype, defer_scale);
                    }
                    *reinterpret_cast<uint4*>(&sKV[stage][d64][lk][cswz * 8u]) = data;
                }
                return;
            }

            // Unquantized FP16 / BF16 path
            if (use_tma) {
                for (uint32_t half_tok = 0u; half_tok < BC; half_tok += 16u) {
                    const uint32_t n_tok = (kv_valid > half_tok) ? min(16u, kv_valid - half_tok) : 0u;
                    if (n_tok > 0u) {
                        if (warp == 0u && fa_elect_one_sync()) {
                            fa_mbar_arrive_expect_tx(&s_mbar_tma, n_tok * kv_row_bytes);
                            const uint8_t* p8 = reinterpret_cast<const uint8_t*>(pool);
                            if (aligned_page16) {
                                const uint32_t pp = __ldg(ptable + ((kv_base + half_tok) >> 4));
                                if (desc.n_kv == 1u) {
                                    fa_tma_bulk_g2s(
                                        sTmaKV,
                                        p8 + static_cast<size_t>(pp) * 16u * kv_row_bytes,
                                        n_tok * kv_row_bytes,
                                        &s_mbar_tma);
                                } else {
                                    const size_t row_step = static_cast<size_t>(desc.n_kv) * kv_row_bytes;
                                    const uint8_t* base = p8 + (static_cast<size_t>(pp) * 16u * desc.n_kv + kv_h) * kv_row_bytes;
                                    for (uint32_t t = 0u; t < n_tok; ++t) {
                                        fa_tma_bulk_g2s(sTmaKV + t * kv_row_bytes, base + t * row_step, kv_row_bytes, &s_mbar_tma);
                                    }
                                }
                            } else {
                                for (uint32_t t = 0u; t < n_tok; ++t) {
                                    const uint32_t pos = kv_base + half_tok + t;
                                    const uint32_t pp  = __ldg(ptable + (pos / desc.page_tokens));
                                    const uint32_t ps  = pos % desc.page_tokens;
                                    const size_t   hs  = (static_cast<size_t>(pp) * desc.page_tokens + ps) * desc.n_kv + kv_h;
                                    fa_tma_bulk_g2s(sTmaKV + t * kv_row_bytes, p8 + hs * kv_row_bytes, kv_row_bytes, &s_mbar_tma);
                                }
                            }
                        }
                        fa_mbar_wait_parity(&s_mbar_tma, tma_phase);
                        tma_phase ^= 1u;
                    }
                    const uint32_t vecs_per_row = head_dim_pad64 >> 3;
                    const uint32_t valid_vecs   = head_dim >> 3;
                    const uint32_t total_vecs   = 16u * vecs_per_row;
                    for (uint32_t v = tid; v < total_vecs; v += nthreads) {
                        const uint32_t lt   = v / vecs_per_row;
                        const uint32_t vd   = v - lt * vecs_per_row;
                        const uint32_t lk   = half_tok + lt;
                        const uint32_t d64  = vd >> 3;
                        const uint32_t c8   = vd & 7u;
                        const uint32_t cswz = c8 ^ (lk & 7u);
                        uint4 data = make_uint4(0u, 0u, 0u, 0u);
                        if (lt < n_tok && vd < valid_vecs) {
                            uint4 raw = *reinterpret_cast<const uint4*>(sTmaKV + lt * kv_row_bytes + vd * 16u);
                            data = (desc.kv_dtype == OFLO_KV_FP16)
                                ? raw
                                : make_uint4(
                                    fa_bf16x2_to_f16x2(raw.x), fa_bf16x2_to_f16x2(raw.y),
                                    fa_bf16x2_to_f16x2(raw.z), fa_bf16x2_to_f16x2(raw.w));
                        }
                        *reinterpret_cast<uint4*>(&sKV[stage][d64][lk][cswz * 8u]) = data;
                    }
                    __syncthreads();
                }
            } else {
                const uint32_t vecs_per_row = head_dim_pad64 >> 3;
                const uint32_t valid_vecs   = head_dim >> 3;
                const uint32_t total_vecs   = BC * vecs_per_row;
                for (uint32_t v = tid; v < total_vecs; v += nthreads) {
                    const uint32_t lk   = v / vecs_per_row;
                    const uint32_t vd   = v - lk * vecs_per_row;
                    const uint32_t d64  = vd >> 3;
                    const uint32_t c8   = vd & 7u;
                    const uint32_t cswz = c8 ^ (lk & 7u);
                    uint4 data = make_uint4(0u, 0u, 0u, 0u);
                    if (lk < kv_valid && vd < valid_vecs) {
                        const uint32_t pos = kv_base + lk;
                        const uint32_t pp  = __ldg(ptable + (pos / desc.page_tokens));
                        const uint32_t ps  = pos % desc.page_tokens;
                        const size_t   hs  = (static_cast<size_t>(pp) * desc.page_tokens + ps) * desc.n_kv + kv_h;
                        data = sm100_load_kv_f16x8(pool, hs * desc.head_dim + vd * 8u, 1.0f, desc.kv_dtype, false);
                    }
                    *reinterpret_cast<uint4*>(&sKV[stage][d64][lk][cswz * 8u]) = data;
                }
            }
        };

        const uint32_t idesc_qk = fa_make_idesc_f16_m128(BC, 0u);     // M=128, N=32, K-major K
        const uint32_t idesc_pv = fa_make_idesc_f16_m128(D_STEP, 1u); // M=128, N=64, MN-major V

        const uint32_t lq       = warp * 32u + lane;
        const uint32_t gq       = q_block + lq;
        const uint32_t q_pos    = desc.start_pos + gq;
        const bool     q_valid  = (warp < 4u) && (gq < desc.q_len);
        const uint32_t tmem_row = (warp * 32u) << 16;

        float m_run = -1e30f;
        float l_run = 0.0f;

        // Prologue: prefetch first K tile into sKV[0] (+ sKScales[0] for FP8/Q8_0)
        if (kv_start_aligned < kv_block_hi) {
            const uint32_t kv0_valid = min(BC, kv_block_hi - kv_start_aligned);
            load_kv_tile_swiz128(0u, kv_start_aligned, kv0_valid, k_pool, k_sc, sKScales[0], tma_k_eligible, true);
            __syncthreads();
        }

        // 2. Main Pipelined FlashAttention-4 Loop over Bc = 32 KV blocks
        uint32_t kv_iter = 0u;
        for (uint32_t kv_base = kv_start_aligned; kv_base < kv_block_hi; kv_base += BC, ++kv_iter) {
            const uint32_t kv_valid = min(BC, kv_block_hi - kv_base);
            const uint32_t k_buf    = kv_iter & 1u;

            tcgen05_fence_after_thread_sync();

            // 2a. Elected leader issues asynchronous S[128, 32] = Q[128, D] @ K[32, D]^T
            if (warp == 0u && fa_elect_one_sync()) {
                for (uint32_t d64 = 0u; d64 < n_d64; ++d64) {
                    #pragma unroll
                    for (uint32_t kk = 0u; kk < D_STEP; kk += 16u) {
                        uint64_t desc_k = fa_make_smem_desc_swiz128(&sKV[0][d64][0][kk]);
                        uint32_t a_col  = (d64 * D_STEP + kk) >> 1;
                        uint32_t acc_en = (d64 > 0u || kk > 0u) ? 1u : 0u;
                        fa_tcgen05_mma_tmem_a_f16(tmem_S, tmem_Q + a_col, desc_k, idesc_qk, acc_en);
                    }
                }
                tcgen05_commit_mbar(&s_mbar_qk);
            }

            // 2b. OVERLAP: Load V[kv_base..+31] into sKV[1] WHILE Q@K^T runs in Tensor Core!
            load_kv_tile_swiz128(1u, kv_base, kv_valid, v_pool, v_sc, sVScales, tma_v_eligible, false);

            // Wait for Q@K^T completion in TMEM (`tmem_S`)
            fa_mbar_wait_parity(&s_mbar_qk, qk_phase);
            qk_phase ^= 1u;
            tcgen05_fence_after_thread_sync();

            // 2c. Single-thread-per-row Online Softmax directly on TMEM (ZERO shuffle reductions!)
            //     Applies deferred exact FP32 K scale (`sKScales[k_buf][k_j]`) for FP8/Q8_0!
            if (warp < 4u) {
                uint32_t s_lo[16];
                uint32_t s_hi[16];
                fa_tcgen05_ld_32x32b_x16(tmem_S + tmem_row + 0u,  s_lo);
                fa_tcgen05_ld_32x32b_x16(tmem_S + tmem_row + 16u, s_hi);
                tcgen05_wait_ld();

                const bool need_mask = (kv_base + BC > min_q_pos) || (kv_base + BC > desc.kv_len)
                                     || (desc.sliding_window > 0u) || (q_block + BR > desc.q_len);

                float row_max = -1e30f;
                auto proc_score = [&] __device__ (uint32_t& bits, uint32_t pos, uint32_t k_j) {
                    float s = __uint_as_float(bits);
                    if (need_mask) {
                        bool ok = q_valid && (pos < desc.kv_len);
                        if (desc.causal && pos > q_pos) ok = false;
                        if (desc.sliding_window > 0u && pos + desc.sliding_window <= q_pos) ok = false;
                        if (!ok) {
                            bits = __float_as_uint(-1e30f);
                            return;
                        }
                    }
                    const float mult = is_quant_kv ? sKScales[k_buf][k_j] : score_mult;
                    float v = has_softcap ? (tanhf(s * mult) * softcap_log2e) : (s * mult);
                    row_max = fmaxf(row_max, v);
                    bits = __float_as_uint(v);
                };

                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) proc_score(s_lo[j], kv_base + j, j);
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) proc_score(s_hi[j], kv_base + 16u + j, 16u + j);

                const float m_new = fmaxf(m_run, row_max);
                const float alpha = (l_run > 0.0f && m_new > -1e29f) ? exp2f(m_run - m_new) : 0.0f;

                float p_sum = 0.0f;
                uint32_t p_packed[16];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    float v0 = __uint_as_float(s_lo[2u * j + 0u]);
                    float v1 = __uint_as_float(s_lo[2u * j + 1u]);
                    float p0 = (v0 > -1e29f) ? exp2f(v0 - m_new) : 0.0f;
                    float p1 = (v1 > -1e29f) ? exp2f(v1 - m_new) : 0.0f;
                    p_sum += (p0 + p1);
                    p_packed[j] = fa_pack_f32x2_to_f16x2(p0, p1);
                }
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    float v0 = __uint_as_float(s_hi[2u * j + 0u]);
                    float v1 = __uint_as_float(s_hi[2u * j + 1u]);
                    float p0 = (v0 > -1e29f) ? exp2f(v0 - m_new) : 0.0f;
                    float p1 = (v1 > -1e29f) ? exp2f(v1 - m_new) : 0.0f;
                    p_sum += (p0 + p1);
                    p_packed[8u + j] = fa_pack_f32x2_to_f16x2(p0, p1);
                }

                // Store P[128, 32] FP16 straight into TMEM (`tmem_P`, 16 cols)
                fa_tcgen05_st_32x32b_x16(tmem_P + tmem_row, p_packed);

                // Rescale tmem_O in-place only when kv_iter > 0 and any lane in warp has alpha != 1.0f
                if (kv_iter > 0u && __any_sync(0xFFFFFFFFu, alpha != 1.0f)) {
                    for (uint32_t dc = 0u; dc < o_tmem_cols; dc += 16u) {
                        uint32_t o_reg[16];
                        fa_tcgen05_ld_32x32b_x16(tmem_O + tmem_row + dc, o_reg);
                        tcgen05_wait_ld();
                        #pragma unroll
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            o_reg[j] = __float_as_uint(__uint_as_float(o_reg[j]) * alpha);
                        }
                        fa_tcgen05_st_32x32b_x16(tmem_O + tmem_row + dc, o_reg);
                    }
                }
                fa_tcgen05_wait_st();
                tcgen05_fence_before_thread_sync();

                l_run = fmaf(alpha, l_run, p_sum);
                m_run = m_new;
            }
            __syncthreads();
            tcgen05_fence_after_thread_sync();

            // 2d. Elected leader issues asynchronous O[128, D] += P[128, 32] @ V[32, D]
            if (warp == 0u && fa_elect_one_sync()) {
                for (uint32_t d64 = 0u; d64 < n_d64; ++d64) {
                    const uint32_t o_col   = d64 * D_STEP;
                    const uint64_t desc_v0 = fa_make_smem_desc_swiz128(&sKV[1][d64][0][0]);
                    const uint64_t desc_v1 = fa_make_smem_desc_swiz128(&sKV[1][d64][16][0]);
                    fa_tcgen05_mma_tmem_a_f16(tmem_O + o_col, tmem_P + 0u, desc_v0, idesc_pv, (kv_iter > 0u) ? 1u : 0u);
                    fa_tcgen05_mma_tmem_a_f16(tmem_O + o_col, tmem_P + 8u, desc_v1, idesc_pv, 1u);
                }
                tcgen05_commit_mbar(&s_mbar_pv);
            }

            // 2e. OVERLAP: Prefetch NEXT K tile into sKV[0] (+ sKScales[k_buf^1]) WHILE P@V runs!
            const uint32_t next_kv_base = kv_base + BC;
            if (next_kv_base < kv_block_hi) {
                const uint32_t next_valid = min(BC, kv_block_hi - next_kv_base);
                load_kv_tile_swiz128(0u, next_kv_base, next_valid, k_pool, k_sc, sKScales[k_buf ^ 1u], tma_k_eligible, true);
            }

            // Wait for P@V completion before next iteration overwrites sKV[1] or rescales tmem_O
            fa_mbar_wait_parity(&s_mbar_pv, pv_phase);
            pv_phase ^= 1u;
            __syncthreads();
        }

        // 3. Epilogue: Warp-uniform TMEM load -> normalized global store (`gq < desc.q_len`)
        if (warp < 4u) {
            const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
            float* out_row = reinterpret_cast<float*>(desc.out_ptr)
                           + (static_cast<size_t>(gq) * desc.n_head + h) * desc.head_dim;
            const bool out_al16 = (reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u;

            for (uint32_t dc = 0u; dc < head_dim; dc += 16u) {
                uint32_t o_reg[16];
                if (kv_iter > 0u) {
                    fa_tcgen05_ld_32x32b_x16(tmem_O + tmem_row + dc, o_reg);
                    tcgen05_wait_ld();
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) o_reg[j] = 0u;
                }
                if (gq < desc.q_len) {
                    if (out_al16 && dc + 16u <= head_dim) {
                        #pragma unroll
                        for (uint32_t v = 0u; v < 4u; ++v) {
                            *reinterpret_cast<float4*>(out_row + dc + v * 4u) = make_float4(
                                __uint_as_float(o_reg[v * 4u + 0u]) * inv_l,
                                __uint_as_float(o_reg[v * 4u + 1u]) * inv_l,
                                __uint_as_float(o_reg[v * 4u + 2u]) * inv_l,
                                __uint_as_float(o_reg[v * 4u + 3u]) * inv_l);
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            if (dc + j < head_dim) out_row[dc + j] = __uint_as_float(o_reg[j]) * inv_l;
                        }
                    }
                }
            }
            tcgen05_fence_before_thread_sync();
        }

        __syncthreads();
        if (warp == 0u) {
            tcgen05_dealloc_cta1(s_tmem_base, tmem_alloc_cols);
        }
        return;
    }
#endif

    // Fallback path for blockDim.x < 128 (e.g. head_dim = 64) or odd head_dim % 16 != 0
    __shared__ float s_red[8][4];
    const uint32_t qi = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t d  = threadIdx.x;
    if (qi >= desc.q_len || h >= desc.n_head) return;

    const uint32_t kv_h = h / (desc.n_head / desc.n_kv);
    const size_t q_off  = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + d;
    const float q_val   = (d < desc.head_dim)
        ? (desc.q_is_fp16
            ? fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(desc.q_ptr) + q_off))
            : __ldg(reinterpret_cast<const float*>(desc.q_ptr) + q_off))
        : 0.0f;

    const uint32_t kv_end = desc.causal ? min(desc.kv_len, desc.start_pos + qi + 1u) : desc.kv_len;
    const uint32_t kv_beg = (desc.sliding_window > 0u && kv_end > desc.sliding_window)
        ? (kv_end - desc.sliding_window) : 0u;

    const void* k_pool     = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void* v_pool     = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc   = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc   = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    const bool  is_quant_kv   = (desc.kv_dtype == OFLO_KV_FP8_E4M3 || desc.kv_dtype == OFLO_KV_Q8_0);
    const float scale_log2e   = desc.scale * kLog2E;
    const bool  has_softcap   = (desc.logit_softcap > 0.0f);
    const float inv_softcap   = has_softcap ? (desc.scale / desc.logit_softcap) : 0.0f;
    const float softcap_log2e = desc.logit_softcap * kLog2E;

    float m_run = -1e30f, l_run = 0.0f, o_acc = 0.0f;
    for (uint32_t pos = kv_beg; pos < kv_end; pos += 4u) {
        size_t hs[4];
        float ks_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float vs_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t) {
            uint32_t p = pos + t;
            if (p < kv_end) {
                uint32_t pp = __ldg(ptable + (p / desc.page_tokens));
                hs[t] = (static_cast<size_t>(pp) * desc.page_tokens + (p % desc.page_tokens)) * desc.n_kv + kv_h;
                if (is_quant_kv) {
                    ks_v[t] = sm100_load_scale_f32(k_sc, hs[t]);
                    vs_v[t] = sm100_load_scale_f32(v_sc, hs[t]);
                }
                if (d < desc.head_dim) {
                    float kv = sm100_load_kv_f32_prescaled(k_pool, hs[t] * desc.head_dim + d, ks_v[t], desc.kv_dtype);
                    if (t == 0u) p0 = q_val * kv;
                    else if (t == 1u) p1 = q_val * kv;
                    else if (t == 2u) p2 = q_val * kv;
                    else p3 = q_val * kv;
                }
            } else {
                hs[t] = 0u;
            }
        }
        sm100_cta_sum4(p0, p1, p2, p3, s_red);

        auto score = [&] __device__ (float s, uint32_t p) -> float {
            if (p >= kv_end) return -1e30f;
            return has_softcap ? (tanhf(s * inv_softcap) * softcap_log2e) : (s * scale_log2e);
        };
        float qk0 = score(p0, pos + 0u);
        float qk1 = score(p1, pos + 1u);
        float qk2 = score(p2, pos + 2u);
        float qk3 = score(p3, pos + 3u);

        float m_tile = fmaxf(fmaxf(qk0, qk1), fmaxf(qk2, qk3));
        float m_new  = fmaxf(m_run, m_tile);
        float alpha  = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;
        float w0     = (pos + 0u < kv_end) ? exp2f(qk0 - m_new) : 0.0f;
        float w1     = (pos + 1u < kv_end) ? exp2f(qk1 - m_new) : 0.0f;
        float w2     = (pos + 2u < kv_end) ? exp2f(qk2 - m_new) : 0.0f;
        float w3     = (pos + 3u < kv_end) ? exp2f(qk3 - m_new) : 0.0f;
        l_run = fmaf(alpha, l_run, (w0 + w1) + (w2 + w3));
        m_run = m_new;

        if (d < desc.head_dim) {
            float vo = 0.0f;
            if (pos + 0u < kv_end) vo = fmaf(w0, sm100_load_kv_f32_prescaled(v_pool, hs[0] * desc.head_dim + d, vs_v[0], desc.kv_dtype), vo);
            if (pos + 1u < kv_end) vo = fmaf(w1, sm100_load_kv_f32_prescaled(v_pool, hs[1] * desc.head_dim + d, vs_v[1], desc.kv_dtype), vo);
            if (pos + 2u < kv_end) vo = fmaf(w2, sm100_load_kv_f32_prescaled(v_pool, hs[2] * desc.head_dim + d, vs_v[2], desc.kv_dtype), vo);
            if (pos + 3u < kv_end) vo = fmaf(w3, sm100_load_kv_f32_prescaled(v_pool, hs[3] * desc.head_dim + d, vs_v[3], desc.kv_dtype), vo);
            o_acc = fmaf(alpha, o_acc, vo);
        }
    }

    if (d < desc.head_dim) {
        reinterpret_cast<float*>(desc.out_ptr)[q_off] = (l_run > 0.0f) ? (o_acc / l_run) : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 2. Datacenter Blackwell 8.0 TB/s HBM3e Split-KV Decode (Phase 1)
//    Grid:  (n_splits, n_head, q_len)
//    Block: (head_dim.clamp(32, 256))
//    - Fast path (`head_dim == 256, blockDim.x == 256, 16B aligned KV`):
//      4-stage 1D TMA ring buffer (`TILE_T = 8`, 3 stages in flight), adaptive GQA
//      head fusion (`G in {8, 4, 2, 1}` tuned for 132-160 datacenter SMs), compile-time
//      specialized hardware FP8 (`cvt.rn.f16x2.e4m3x2`) & 0-ULP Q8_0 (`PRMT+0x6400`)
//      with deferred scalar scales, 4-token high-ILP balanced tree dot & V-accum.
//    - Fallback path: page-aware 4-token MLP batched loads + hardware FP8 + cached scales.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void oflo_flash_attn_decode_splitkv_sm100(OfloFlashAttnDesc desc) {
    const uint32_t qi = blockIdx.z;
    if (qi >= desc.q_len || blockIdx.x >= desc.n_splits || blockIdx.y >= desc.n_head) return;

#if OFLO_HAS_SM100A_TCGEN05
    __shared__ Sm100DecodeSmemRing4 smem;
    __shared__ alignas(8) uint64_t  s_mbar[4];

    if (desc.head_dim == 256u && blockDim.x == 256u &&
        ((desc.k_cache_ptr | desc.v_cache_ptr) & 15ULL) == 0ULL &&
        desc.n_kv > 0u && (desc.n_head % desc.n_kv) == 0u) {
        const uint32_t gqa_ratio = desc.n_head / desc.n_kv;

        // Adaptive GQA fusion factor G in {8, 4, 2, 1} tuned for B100/B200/B300 (132-160 SMs)
        uint32_t G = 1u;
        if ((gqa_ratio & 7u) == 0u && (desc.n_splits * (desc.n_head >> 3)) >= 160u) {
            G = 8u;
        } else if ((gqa_ratio & 3u) == 0u && (desc.n_splits * (desc.n_head >> 2)) >= 128u) {
            G = 4u;
        } else if ((gqa_ratio & 1u) == 0u && (desc.n_splits * (desc.n_head >> 1)) >= 128u) {
            G = 2u;
        }

        const uint32_t groups_total = desc.n_head / G;
        const uint32_t active_total = desc.n_splits * groups_total;
        const uint32_t cid          = blockIdx.y * desc.n_splits + blockIdx.x;
        if (cid >= active_total) return;

        // GQA-contiguous CTA mapping maximizes L2 reuse across groups of the same (sp, kv_h)
        const uint32_t groups_per_kv = gqa_ratio / G;
        const uint32_t g_in_kv       = cid % groups_per_kv;
        const uint32_t tmp           = cid / groups_per_kv;
        const uint32_t kv_h          = tmp % desc.n_kv;
        const uint32_t sp            = tmp / desc.n_kv;
        const uint32_t h_base        = kv_h * gqa_ratio + g_in_kv * G;

        switch (desc.kv_dtype) {
            case OFLO_KV_FP16:
                sm100_decode_dispatch_g<OFLO_KV_FP16>(smem, s_mbar, desc, G, sp, kv_h, h_base, qi);
                return;
            case OFLO_KV_BF16:
                sm100_decode_dispatch_g<OFLO_KV_BF16>(smem, s_mbar, desc, G, sp, kv_h, h_base, qi);
                return;
            case OFLO_KV_FP8_E4M3:
                sm100_decode_dispatch_g<OFLO_KV_FP8_E4M3>(smem, s_mbar, desc, G, sp, kv_h, h_base, qi);
                return;
            case OFLO_KV_Q8_0:
                sm100_decode_dispatch_g<OFLO_KV_Q8_0>(smem, s_mbar, desc, G, sp, kv_h, h_base, qi);
                return;
            default:
                return;
        }
    }
    float (&s_red)[8][4] = smem.s_red;
#else
    __shared__ float s_red[8][4];
#endif

    // General fallback for arbitrary head_dim != 256 or unaligned pointers
    const uint32_t sp = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t d  = threadIdx.x;

    const uint32_t kv_h = h / (desc.n_head / desc.n_kv);
    const size_t q_off  = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + d;
    const float q_val   = (d < desc.head_dim)
        ? (desc.q_is_fp16
            ? fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(desc.q_ptr) + q_off))
            : __ldg(reinterpret_cast<const float*>(desc.q_ptr) + q_off))
        : 0.0f;

    const uint32_t kv_end     = desc.causal ? min(desc.kv_len, desc.start_pos + qi + 1u) : desc.kv_len;
    const uint32_t kv_min     = (desc.sliding_window > 0u && kv_end > desc.sliding_window)
        ? (kv_end - desc.sliding_window) : 0u;
    const uint32_t total_span = (kv_end > kv_min) ? (kv_end - kv_min) : 0u;
    const uint32_t per_split  = (total_span + desc.n_splits - 1u) / desc.n_splits;
    const uint32_t sp_beg     = kv_min + sp * per_split;
    const uint32_t sp_end     = min(kv_end, sp_beg + per_split);

    const void* k_pool     = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void* v_pool     = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc   = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc   = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    const bool  is_quant_kv   = (desc.kv_dtype == OFLO_KV_FP8_E4M3 || desc.kv_dtype == OFLO_KV_Q8_0);
    const float scale_log2e   = desc.scale * kLog2E;
    const bool  has_softcap   = (desc.logit_softcap > 0.0f);
    const float inv_softcap   = has_softcap ? (desc.scale / desc.logit_softcap) : 0.0f;
    const float softcap_log2e = desc.logit_softcap * kLog2E;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    for (uint32_t pos = sp_beg; pos < sp_end; pos += 4u) {
        size_t hs0 = 0u, hs1 = 0u, hs2 = 0u, hs3 = 0u;
        const bool v0 = (pos + 0u < sp_end);
        const bool v1 = (pos + 1u < sp_end);
        const bool v2 = (pos + 2u < sp_end);
        const bool v3 = (pos + 3u < sp_end);

        const uint32_t lp0 = pos / desc.page_tokens;
        const uint32_t ps0 = pos - lp0 * desc.page_tokens;
        if (v3 && ps0 + 4u <= desc.page_tokens) {
            const uint32_t pp = __ldg(ptable + lp0);
            const size_t base_slot = (static_cast<size_t>(pp) * desc.page_tokens + ps0) * desc.n_kv + kv_h;
            hs0 = base_slot;
            hs1 = base_slot + desc.n_kv;
            hs2 = base_slot + desc.n_kv * 2u;
            hs3 = base_slot + desc.n_kv * 3u;
        } else {
            if (v0) {
                uint32_t pp = __ldg(ptable + (pos / desc.page_tokens));
                hs0 = (static_cast<size_t>(pp) * desc.page_tokens + (pos % desc.page_tokens)) * desc.n_kv + kv_h;
            }
            if (v1) {
                uint32_t p = pos + 1u;
                uint32_t pp = __ldg(ptable + (p / desc.page_tokens));
                hs1 = (static_cast<size_t>(pp) * desc.page_tokens + (p % desc.page_tokens)) * desc.n_kv + kv_h;
            }
            if (v2) {
                uint32_t p = pos + 2u;
                uint32_t pp = __ldg(ptable + (p / desc.page_tokens));
                hs2 = (static_cast<size_t>(pp) * desc.page_tokens + (p % desc.page_tokens)) * desc.n_kv + kv_h;
            }
            if (v3) {
                uint32_t p = pos + 3u;
                uint32_t pp = __ldg(ptable + (p / desc.page_tokens));
                hs3 = (static_cast<size_t>(pp) * desc.page_tokens + (p % desc.page_tokens)) * desc.n_kv + kv_h;
            }
        }

        // Load scales once per token (deferred to post-reduction for K, fused into weight for V!)
        const float ks0 = (is_quant_kv && v0) ? sm100_load_scale_f32(k_sc, hs0) : 1.0f;
        const float ks1 = (is_quant_kv && v1) ? sm100_load_scale_f32(k_sc, hs1) : 1.0f;
        const float ks2 = (is_quant_kv && v2) ? sm100_load_scale_f32(k_sc, hs2) : 1.0f;
        const float ks3 = (is_quant_kv && v3) ? sm100_load_scale_f32(k_sc, hs3) : 1.0f;
        const float vs0 = (is_quant_kv && v0) ? sm100_load_scale_f32(v_sc, hs0) : 1.0f;
        const float vs1 = (is_quant_kv && v1) ? sm100_load_scale_f32(v_sc, hs1) : 1.0f;
        const float vs2 = (is_quant_kv && v2) ? sm100_load_scale_f32(v_sc, hs2) : 1.0f;
        const float vs3 = (is_quant_kv && v3) ? sm100_load_scale_f32(v_sc, hs3) : 1.0f;

        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        if (d < desc.head_dim) {
            if (v0) p0 = q_val * sm100_load_kv_f32_prescaled(k_pool, hs0 * desc.head_dim + d, 1.0f, desc.kv_dtype);
            if (v1) p1 = q_val * sm100_load_kv_f32_prescaled(k_pool, hs1 * desc.head_dim + d, 1.0f, desc.kv_dtype);
            if (v2) p2 = q_val * sm100_load_kv_f32_prescaled(k_pool, hs2 * desc.head_dim + d, 1.0f, desc.kv_dtype);
            if (v3) p3 = q_val * sm100_load_kv_f32_prescaled(k_pool, hs3 * desc.head_dim + d, 1.0f, desc.kv_dtype);
        }

        float vv0 = 0.0f, vv1 = 0.0f, vv2 = 0.0f, vv3 = 0.0f;
        if (d < desc.head_dim) {
            if (v0) vv0 = sm100_load_kv_f32_prescaled(v_pool, hs0 * desc.head_dim + d, 1.0f, desc.kv_dtype);
            if (v1) vv1 = sm100_load_kv_f32_prescaled(v_pool, hs1 * desc.head_dim + d, 1.0f, desc.kv_dtype);
            if (v2) vv2 = sm100_load_kv_f32_prescaled(v_pool, hs2 * desc.head_dim + d, 1.0f, desc.kv_dtype);
            if (v3) vv3 = sm100_load_kv_f32_prescaled(v_pool, hs3 * desc.head_dim + d, 1.0f, desc.kv_dtype);
        }

        sm100_cta_sum4(p0, p1, p2, p3, s_red);

        auto to_log2 = [&] __device__ (float s, float ks, bool valid) -> float {
            if (!valid) return -1e30f;
            float sc = s * ks;
            return has_softcap ? (tanhf(sc * inv_softcap) * softcap_log2e) : (sc * scale_log2e);
        };
        float qk0 = to_log2(p0, ks0, v0);
        float qk1 = to_log2(p1, ks1, v1);
        float qk2 = to_log2(p2, ks2, v2);
        float qk3 = to_log2(p3, ks3, v3);

        float m_tile = fmaxf(fmaxf(qk0, qk1), fmaxf(qk2, qk3));
        float m_new  = fmaxf(m_run, m_tile);
        float alpha  = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;
        float w0     = v0 ? exp2f(qk0 - m_new) : 0.0f;
        float w1     = v1 ? exp2f(qk1 - m_new) : 0.0f;
        float w2     = v2 ? exp2f(qk2 - m_new) : 0.0f;
        float w3     = v3 ? exp2f(qk3 - m_new) : 0.0f;

        l_run = fmaf(alpha, l_run, (w0 + w1) + (w2 + w3));
        m_run = m_new;
        float v_tile = fmaf(w0 * vs0, vv0, fmaf(w1 * vs1, vv1, fmaf(w2 * vs2, vv2, (w3 * vs3) * vv3)));
        o_acc = fmaf(alpha, o_acc, v_tile);
    }

    const size_t p_idx = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits + sp;
    if (d < desc.head_dim) {
        reinterpret_cast<float*>(desc.split_partial_o_ptr)[p_idx * desc.head_dim + d] =
            (l_run > 0.0f) ? (o_acc / l_run) : 0.0f;
    }
    if (d == 0u) {
        float* lse = reinterpret_cast<float*>(desc.split_partial_lse_ptr);
        lse[p_idx * 2u + 0u] = (l_run > 0.0f) ? (m_run * kLn2) : -1e30f;
        lse[p_idx * 2u + 1u] = l_run;
    }
}

// ---------------------------------------------------------------------------
// 3. Datacenter Blackwell Warp-Precomputed LSE + 4-Stripe `float4` Split-KV Reduce (Phase 2)
//    Grid:  (q_len, n_head)
//    Block: (head_dim.clamp(32, 256))
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void oflo_flash_attn_splitkv_reduce_sm100(OfloFlashAttnDesc desc) {
    const uint32_t qi  = blockIdx.x;
    const uint32_t h   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (qi >= desc.q_len || h >= desc.n_head) return;

    const float* part_o   = reinterpret_cast<const float*>(desc.split_partial_o_ptr);
    const float* part_lse = reinterpret_cast<const float*>(desc.split_partial_lse_ptr);
    const size_t base_sp  = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits;

    if (desc.n_splits <= 256u) {
        __shared__ float  s_w[256];
        __shared__ float4 s_acc[4][64];

        if (tid < 32u) {
            float m_loc = -1e30f;
            for (uint32_t sp = tid; sp < desc.n_splits; sp += 32u) {
                const float l_sp = __ldg(part_lse + (base_sp + sp) * 2u + 1u);
                if (l_sp > 0.0f) {
                    const float m_sp = __ldg(part_lse + (base_sp + sp) * 2u + 0u);
                    m_loc = fmaxf(m_loc, m_sp);
                }
            }
            const float m_global = warp_reduce_max(m_loc);

            float l_loc = 0.0f;
            for (uint32_t sp = tid; sp < desc.n_splits; sp += 32u) {
                const float l_sp = __ldg(part_lse + (base_sp + sp) * 2u + 1u);
                float w = 0.0f;
                if (l_sp > 0.0f) {
                    const float m_sp = __ldg(part_lse + (base_sp + sp) * 2u + 0u);
                    w = l_sp * exp2f((m_sp - m_global) * kLog2E);
                }
                s_w[sp] = w;
                l_loc += w;
            }
            const float l_sum = warp_reduce_sum(l_loc);
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            for (uint32_t sp = tid; sp < desc.n_splits; sp += 32u) {
                s_w[sp] *= inv_l;
            }
        }
        __syncthreads();

        if (desc.head_dim == 256u && blockDim.x == 256u &&
            ((desc.split_partial_o_ptr | desc.out_ptr) & 15ULL) == 0ULL) {
            const uint32_t stripe  = tid >> 6;  // 0..3
            const uint32_t vec_idx = tid & 63u; // 0..63 (64 x float4 = 256 floats)
            const float4* po4 = reinterpret_cast<const float4*>(part_o + base_sp * 256u);

            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t sp = stripe; sp < desc.n_splits; sp += 4u) {
                const float w = s_w[sp];
                if (w != 0.0f) {
                    const float4 v = __ldg(po4 + static_cast<size_t>(sp) * 64u + vec_idx);
                    acc.x = fmaf(w, v.x, acc.x);
                    acc.y = fmaf(w, v.y, acc.y);
                    acc.z = fmaf(w, v.z, acc.z);
                    acc.w = fmaf(w, v.w, acc.w);
                }
            }
            s_acc[stripe][vec_idx] = acc;
            __syncthreads();

            if (tid < 64u) {
                float4 a0 = s_acc[0][tid];
                float4 a1 = s_acc[1][tid];
                float4 a2 = s_acc[2][tid];
                float4 a3 = s_acc[3][tid];
                float4 tot = make_float4(
                    (a0.x + a1.x) + (a2.x + a3.x),
                    (a0.y + a1.y) + (a2.y + a3.y),
                    (a0.z + a1.z) + (a2.z + a3.z),
                    (a0.w + a1.w) + (a2.w + a3.w));
                const size_t out_off = (static_cast<size_t>(qi) * desc.n_head + h) * 64u + tid;
                reinterpret_cast<float4*>(desc.out_ptr)[out_off] = tot;
            }
            return;
        }

        if (tid < desc.head_dim) {
            float o_sum = 0.0f;
            for (uint32_t sp = 0u; sp < desc.n_splits; ++sp) {
                const float w = s_w[sp];
                if (w != 0.0f) {
                    o_sum = fmaf(w, __ldg(part_o + (base_sp + sp) * desc.head_dim + tid), o_sum);
                }
            }
            const size_t out_off = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + tid;
            reinterpret_cast<float*>(desc.out_ptr)[out_off] = o_sum;
        }
        return;
    }

    // Fallback for n_splits > 256
    if (tid >= desc.head_dim) return;
    float m_run = -1e30f;
    float l_sum = 0.0f;
    float o_sum = 0.0f;

    for (uint32_t sp = 0u; sp < desc.n_splits; ++sp) {
        const size_t sidx = base_sp + sp;
        const float l_sp  = __ldg(part_lse + sidx * 2u + 1u);
        if (l_sp > 0.0f) {
            const float m_sp  = __ldg(part_lse + sidx * 2u + 0u) * kLog2E;
            const float po    = __ldg(part_o + sidx * desc.head_dim + tid);
            const float m_new = fmaxf(m_run, m_sp);
            const float alpha = (l_sum > 0.0f) ? exp2f(m_run - m_new) : 0.0f;
            const float w     = l_sp * exp2f(m_sp - m_new);
            l_sum = fmaf(alpha, l_sum, w);
            o_sum = fmaf(alpha, o_sum, w * po);
            m_run = m_new;
        }
    }

    const size_t out_off = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + tid;
    reinterpret_cast<float*>(desc.out_ptr)[out_off] = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
}
