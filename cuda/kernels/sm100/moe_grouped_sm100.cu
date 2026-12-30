// Oflo v8 Datacenter Blackwell sm_100a / sm_103a (B100/B200/GB200/B300, 8.0 TB/s HBM3e)
// Persistent CTA tcgen05.mma + Double-Buffered TMEM Accumulators + 1D TMA Bulk Copy
// + Dynamic Tile Work-Stealing Grouped MoE Architecture
//
// Architectural invariants:
// - Dedicated datacenter Blackwell track (`OFLO_ENABLE_SM100_TCGEN05 = 1`).
// - Never loaded or executed on consumer/workstation `sm_120` / `sm_121` GPUs.
// - Preserves exact frozen C ABI (`OfloMoeExpertDesc`) for BOTH existing entry points
//   (`oflo_moe_grouped_gate_up_swiglu_sm100`, `oflo_moe_grouped_down_canonical_sm100`)
//   AND exposes the unified single-launch persistent MoE kernel (`oflo_moe_grouped_sm100`).
// - Tile geometry: Weight-as-A (`BM = 128` output neurons/channels) x Activation-as-B
//   (`BN = 8` = `OFLO_MAILBOX_MAX_BATCH` tokens), `BK = 32` (`2x tcgen05.mma` `K=16`),
//   `K_SUPER = 256` (or `128` for 128-elem `OfloTile128`) superblocks.
// - 1D TMA (`cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes`) streams BOTH
//   sparse active-token activations (`X` / `mid[h]`) AND `OfloTile128` weight superblocks
//   directly from 8.0 TB/s HBM3e into SMEM (`~47.5 KiB < 48 KiB` default limit).
// - Double-buffered TMEM accumulators (`32` columns = `2 x 16` cols, Layout D):
//   * Phase 1 (`gate + up + SiLU`): pairs `G[128,8]` (`+0`) and `U[128,8]` (`+8`) per buffer,
//     draining both in ONE `tcgen05.ld.32x32b.x16` (`LDTM.x16`) overlapped with next tile's
//     TMA fetch, fusing `silu(g) * u` purely in registers!
//   * Phase 2 (`down` canonical): pipelines active routed experts in STRICT canonical ascending
//     `expert_id` order across double-buffered TMEM (`+0` / `+16`), draining expert `a - 1`
//     via `tcgen05.ld.32x32b.x8` (`LDTM.x8`) into FP32 `final_out[0..7]` overlapped with
//     expert `a`'s TMA + `tcgen05.mma`!
// - Zero register spills (`STACK:0 LOCAL:0`, `STL=0 LDL=0`), 0 NVCC warnings on `sm_100a`/`sm_103a`.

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

constexpr uint32_t kMoeBM        = 128u;
constexpr uint32_t kMoeBN        = OFLO_MAILBOX_MAX_BATCH; // 8 tokens
constexpr uint32_t kMoeBK        = 32u;
constexpr uint32_t kMoeMaxSub    = 8u;                     // up to 256 K-elems per superblock
constexpr uint32_t kMoeTmaWBytes = 4u * OFLO_TILE128_BYTES_Q6_K; // 26,880 B (4 x 6,720 B)
constexpr uint32_t kMoeTmemCols  = 32u;                    // 2 x 16 cols double-buffered Layout D
constexpr uint32_t kMoeWorkSlots = 16u;

struct alignas(128) Sm100MoeWorkSlot {
    uint32_t p1_next;
    uint32_t p1_done;
    uint32_t p2_next;
    uint32_t cta_done;
};

__device__ Sm100MoeWorkSlot g_sm100_moe_gu_slots[kMoeWorkSlots];
__device__ Sm100MoeWorkSlot g_sm100_moe_dn_slots[kMoeWorkSlots];
__device__ Sm100MoeWorkSlot g_sm100_moe_fused_slots[kMoeWorkSlots];

__device__ __forceinline__ uint32_t sm100_moe_work_slot_idx(const OfloMoeExpertDesc& desc) {
    uint64_t h = (desc.out_ptr >> 6) ^ ((desc.scratch_mid_ptr >> 6) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return static_cast<uint32_t>(h) & (kMoeWorkSlots - 1u);
}

__device__ __forceinline__ uint32_t sm100_moe_pack_f32x2_to_bf16x2(float lo, float hi) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ bool sm100_moe_is_tile128_quant(uint16_t q) {
    switch (q) {
        case OFLO_QUANT_Q8_0:
        case OFLO_QUANT_Q4_K:
        case OFLO_QUANT_Q5_K:
        case OFLO_QUANT_Q6_K:
        case OFLO_QUANT_IQ2_XXS:
        case OFLO_QUANT_IQ2_XS:
        case OFLO_QUANT_IQ3_XXS:
        case OFLO_QUANT_IQ1_S:
        case OFLO_QUANT_IQ4_NL:
        case OFLO_QUANT_IQ3_S:
        case OFLO_QUANT_IQ2_S:
        case OFLO_QUANT_IQ4_XS:
        case OFLO_QUANT_IQ1_M:
        case OFLO_QUANT_MXFP4:
            return true;
        default:
            return false;
    }
}

__device__ __forceinline__ void sm100_moe_get_scale_min_k4(
    uint32_t j, const uint8_t* scales, uint32_t& sc, uint32_t& m) {
    uint32_t lo_sc = scales[j & 3u] & 63u;
    uint32_t lo_m  = scales[(j & 3u) + 4u] & 63u;
    uint32_t s_hi  = scales[(j & 3u) + 8u];
    uint32_t hi_sc = (s_hi & 0x0Fu) | ((scales[j & 3u] >> 6) << 4);
    uint32_t hi_m  = (s_hi >> 4)    | ((scales[(j & 3u) + 4u] >> 6) << 4);
    uint32_t sel   = (j >> 2);
    sc = sel ? hi_sc : lo_sc;
    m  = sel ? hi_m  : lo_m;
}

#if OFLO_HAS_SM100A_TCGEN05

// ---------------------------------------------------------------------------
// SM100a / SM103a Hardware PTX Primitives (TMA, mbarrier, tcgen05, GPU atomics)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t sm100_moe_elect_one_sync() {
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

__device__ __forceinline__ void sm100_moe_mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void sm100_moe_fence_mbar_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void sm100_moe_mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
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

__device__ __forceinline__ void sm100_moe_mbar_wait_parity(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        "  .reg .pred complete;\n"
        "MOE_WAIT_MBAR_%=:\n"
        "  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 complete, [%0], %1, 0x989680;\n"
        "  @!complete bra MOE_WAIT_MBAR_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase)
        : "memory"
    );
}

// 1D TMA hardware async bulk copy (GMEM -> SMEM, 16B-aligned src/dst/size)
__device__ __forceinline__ void sm100_moe_tma_bulk_g2s(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
    uint32_t dst_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr)
        : "memory"
    );
}

__device__ __forceinline__ void sm100_moe_tcgen05_ld_32x32b_x8(uint32_t taddr, uint32_t (&r)[8]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
        : "r"(taddr)
        : "memory"
    );
}

__device__ __forceinline__ void sm100_moe_tcgen05_ld_32x32b_x16(uint32_t taddr, uint32_t (&r)[16]) {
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

__device__ __forceinline__ uint32_t sm100_moe_atom_add_relaxed_gpu(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t sm100_moe_atom_add_release_gpu(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t sm100_moe_atom_add_acq_rel_gpu(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t sm100_moe_ld_acquire_gpu(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void sm100_moe_st_release_gpu(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(addr), "r"(val) : "memory");
}

// PTX ISA 8.7 64-bit SMEM Descriptor for SWIZZLE_64B (64B row width = 32 BF16 elems, Swizzle<2,4,3>)
// Requires 512B/1024B-aligned base SMEM buffer so base_offset == 0.
__device__ __forceinline__ uint64_t sm100_moe_make_smem_desc_swiz64(const void* smem_ptr) {
    uint32_t addr16 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr)) >> 4;
    uint64_t desc = 0ULL;
    desc |= static_cast<uint64_t>(addr16 & 0x3FFFu);
    desc |= (1ULL  << 16); // LBO = 16B >> 4 = 1
    desc |= (32ULL << 32); // SBO = 512B >> 4 = 32 (8 rows x 64B)
    desc |= (1ULL  << 46); // SM100 tcgen05 descriptor version = 1
    desc |= (4ULL  << 61); // layout_type = 4 (SWIZZLE_64B)
    return desc;
}

// PTX ISA 8.7 32-bit Instruction Descriptor for tcgen05.mma.cta_group::1.kind::f16
// Layout D (M=128, N=8, K=16), A=BF16 (K-major), B=BF16 (K-major), D=F32 in TMEM.
__device__ __forceinline__ uint32_t sm100_moe_make_idesc_bf16_m128n8() {
    uint32_t idesc = 0u;
    idesc |= (1u << 4);  // c_format = 1 (F32)
    idesc |= (1u << 7);  // a_format = 1 (BF16)
    idesc |= (1u << 10); // b_format = 1 (BF16)
    // a_major = 0 (K-major), b_major = 0 (K-major)
    idesc |= (1u << 17); // n_dim = 8 >> 3 = 1
    idesc |= (8u << 24); // m_dim = 128 >> 4 = 8
    return idesc;
}

__device__ __forceinline__ uint32_t sm100_moe_swiz64_col(uint32_t row, uint32_t col) {
    return col ^ (((row >> 1) & 3u) << 3);
}

__device__ __forceinline__ void sm100_moe_store8_bf16_swiz64(
    uint16_t* dst_row32, uint32_t swiz_mask, uint32_t c8,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
    uint32_t col_swiz = (c8 * 8u) ^ swiz_mask;
    *reinterpret_cast<uint4*>(dst_row32 + col_swiz) = make_uint4(p0, p1, p2, p3);
}

__device__ __forceinline__ void sm100_moe_zero_row32_swiz64(uint16_t* dst_row32, uint32_t smem_row_idx) {
    const uint32_t swiz_mask = ((smem_row_idx >> 1) & 3u) << 3;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        *reinterpret_cast<uint4*>(dst_row32 + ((c * 8u) ^ swiz_mask)) = z;
    }
}

// ---------------------------------------------------------------------------
// Zero-Stack Streaming Dequant -> SWIZZLE_64B BF16 SMEM Row (32 elements)
// Reads from SMEM (`tma_tile_ptr`) when 1D TMA loaded `OfloTile128`, or
// streams directly from HBM3e for dense / raw GGUF / unaligned layouts.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void sm100_moe_dequant_sub32_to_swiz64(
    const void*    w_ptr,
    const uint8_t* tma_tile_ptr,
    uint32_t       row,
    uint32_t       ksub,
    uint32_t       cols,
    uint16_t       quant_format,
    uint8_t        weight_layout,
    uint16_t*      dst_row32,
    uint32_t       smem_row_idx) {
    const uint32_t swiz_mask = ((smem_row_idx >> 1) & 3u) << 3;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(w_ptr);

    // Dense formats (F32 / F16 / BF16 / FP8_E4M3)
    if (quant_format == OFLO_QUANT_BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * cols + ksub * 32u;
        const bool al16 = (reinterpret_cast<uintptr_t>(src) & 15u) == 0u;
        #pragma unroll 1
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint4 u = al16 ? ldg_cs_u128(src + c * 8u) : *reinterpret_cast<const uint4*>(src + c * 8u);
            sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c, u.x, u.y, u.z, u.w);
        }
        return;
    }
    if (quant_format == OFLO_QUANT_F16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * cols + ksub * 32u;
        #pragma unroll 1
        for (uint32_t c = 0u; c < 4u; ++c) {
            sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c,
                sm100_moe_pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 0]), fp16_bits_to_f32(src[c * 8 + 1])),
                sm100_moe_pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 2]), fp16_bits_to_f32(src[c * 8 + 3])),
                sm100_moe_pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 4]), fp16_bits_to_f32(src[c * 8 + 5])),
                sm100_moe_pack_f32x2_to_bf16x2(fp16_bits_to_f32(src[c * 8 + 6]), fp16_bits_to_f32(src[c * 8 + 7])));
        }
        return;
    }
    if (quant_format == OFLO_QUANT_F32) {
        const float* src = reinterpret_cast<const float*>(base) + static_cast<size_t>(row) * cols + ksub * 32u;
        #pragma unroll 1
        for (uint32_t c = 0u; c < 4u; ++c) {
            sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c,
                sm100_moe_pack_f32x2_to_bf16x2(src[c * 8 + 0], src[c * 8 + 1]),
                sm100_moe_pack_f32x2_to_bf16x2(src[c * 8 + 2], src[c * 8 + 3]),
                sm100_moe_pack_f32x2_to_bf16x2(src[c * 8 + 4], src[c * 8 + 5]),
                sm100_moe_pack_f32x2_to_bf16x2(src[c * 8 + 6], src[c * 8 + 7]));
        }
        return;
    }
    if (quant_format == OFLO_QUANT_FP8_E4M3) {
        const uint8_t* src = base + static_cast<size_t>(row) * cols + ksub * 32u;
        #pragma unroll 1
        for (uint32_t c = 0u; c < 4u; ++c) {
            sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c,
                sm100_moe_pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 0]), fp8_e4m3_to_f32(src[c * 8 + 1])),
                sm100_moe_pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 2]), fp8_e4m3_to_f32(src[c * 8 + 3])),
                sm100_moe_pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 4]), fp8_e4m3_to_f32(src[c * 8 + 5])),
                sm100_moe_pack_f32x2_to_bf16x2(fp8_e4m3_to_f32(src[c * 8 + 6]), fp8_e4m3_to_f32(src[c * 8 + 7])));
        }
        return;
    }

    // Resolve quantized block pointers once (from SMEM `tma_tile_ptr` if TMA-loaded, else GMEM)
    float d = 0.0f;
    float dmin = 0.0f;
    uint32_t sub = 0u;
    const uint8_t* p_qs = nullptr;
    const uint8_t* p_qh = nullptr;
    const uint8_t* p_sc = nullptr;
    const uint8_t* p_sg = nullptr;
    uint16_t scales_h = 0u;
    uint8_t  mxfp4_e  = 0u;

    if (weight_layout == OFLO_LAYOUT_TILE128_SOA) {
        const uint32_t lr = row & 31u;
        const uint32_t tk = quant_tile128_k(quant_format);
        sub               = (tk == 128u) ? (ksub & 3u) : (ksub & 7u);
        const uint8_t* tptr = tma_tile_ptr;
        if (tptr == nullptr) {
            const uint32_t tile_r = row >> 5;
            const uint32_t kt     = (tk == 128u) ? (ksub >> 2) : (ksub >> 3);
            const uint32_t k_tiles_per_row = cols / tk;
            tptr = base + (static_cast<size_t>(tile_r) * k_tiles_per_row + kt) * quant_tile128_bytes(quant_format);
        }
        switch (quant_format) {
            case OFLO_QUANT_Q8_0:    { const auto* t = reinterpret_cast<const Tile128Q8_0*>(tptr);   d = fp16_bits_to_f32(t->d[lr][sub]); p_qs = reinterpret_cast<const uint8_t*>(&t->qs[lr][sub * 32u]); break; }
            case OFLO_QUANT_Q4_K:    { const auto* t = reinterpret_cast<const Tile128Q4K*>(tptr);    d = fp16_bits_to_f32(t->d[lr]); dmin = fp16_bits_to_f32(t->dmin[lr]); p_sc = t->scales[lr]; p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_Q5_K:    { const auto* t = reinterpret_cast<const Tile128Q5K*>(tptr);    d = fp16_bits_to_f32(t->d[lr]); dmin = fp16_bits_to_f32(t->dmin[lr]); p_sc = t->scales[lr]; p_qh = t->qh[lr]; p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_Q6_K:    { const auto* t = reinterpret_cast<const Tile128Q6K*>(tptr);    d = fp16_bits_to_f32(t->d[lr]); p_sc = reinterpret_cast<const uint8_t*>(t->scales[lr]); p_qh = t->qh[lr]; p_qs = t->ql[lr]; break; }
            case OFLO_QUANT_MXFP4:   { const auto* t = reinterpret_cast<const Tile128Mxfp4*>(tptr);  mxfp4_e = t->e[lr][sub]; p_qs = &t->qs[lr][sub * 16u]; break; }
            case OFLO_QUANT_IQ4_NL:  { const auto* t = reinterpret_cast<const Tile128IQ4NL*>(tptr);  d = fp16_bits_to_f32(t->d[lr][sub]); p_qs = &t->qs[lr][sub * 16u]; break; }
            case OFLO_QUANT_IQ4_XS:  { const auto* t = reinterpret_cast<const Tile128IQ4XS*>(tptr);  d = fp16_bits_to_f32(t->d[lr]); scales_h = t->scales_h[lr]; p_sc = t->scales_l[lr]; p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_IQ3_S:   { const auto* t = reinterpret_cast<const Tile128IQ3S*>(tptr);   d = fp16_bits_to_f32(t->d[lr]); p_sc = t->scales[lr]; p_qh = t->qh[lr]; p_sg = t->signs[lr]; p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_IQ3_XXS: { const auto* t = reinterpret_cast<const Tile128IQ3XXS*>(tptr); d = fp16_bits_to_f32(t->d[lr]); p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_IQ2_XXS: { const auto* t = reinterpret_cast<const Tile128IQ2XXS*>(tptr); d = fp16_bits_to_f32(t->d[lr]); p_qs = reinterpret_cast<const uint8_t*>(t->qs[lr]); break; }
            case OFLO_QUANT_IQ2_XS:  { const auto* t = reinterpret_cast<const Tile128IQ2XS*>(tptr);  d = fp16_bits_to_f32(t->d[lr]); p_sc = t->scales[lr]; p_qs = reinterpret_cast<const uint8_t*>(t->qs[lr]); break; }
            case OFLO_QUANT_IQ2_S:   { const auto* t = reinterpret_cast<const Tile128IQ2S*>(tptr);   d = fp16_bits_to_f32(t->d[lr]); p_sc = t->scales[lr]; p_qh = t->qh[lr]; p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_IQ1_S:   { const auto* t = reinterpret_cast<const Tile128IQ1S*>(tptr);   d = fp16_bits_to_f32(t->d[lr]); p_qh = reinterpret_cast<const uint8_t*>(t->qh[lr]); p_qs = t->qs[lr]; break; }
            case OFLO_QUANT_IQ1_M:   { const auto* t = reinterpret_cast<const Tile128IQ1M*>(tptr);   p_sc = t->scales[lr]; p_qh = t->qh[lr]; p_qs = t->qs[lr]; break; }
            default: break;
        }
    } else {
        const uint32_t qk = quant_block_elems(quant_format);
        const uint32_t bbytes = quant_raw_block_bytes(quant_format);
        const uint32_t blocks_per_row = cols / qk;
        const uint8_t* row_ptr = base + static_cast<size_t>(row) * blocks_per_row * bbytes;
        const uint32_t blk = (qk == 32u) ? ksub : (ksub >> 3);
        sub                = (qk == 32u) ? 0u   : (ksub & 7u);
        const uint8_t* bptr = row_ptr + static_cast<size_t>(blk) * bbytes;
        switch (quant_format) {
            case OFLO_QUANT_Q8_0:    { const auto* b = reinterpret_cast<const RawQ8_0*>(bptr);   d = fp16_bits_to_f32(b->d); p_qs = reinterpret_cast<const uint8_t*>(b->qs); break; }
            case OFLO_QUANT_Q4_K:    { const auto* b = reinterpret_cast<const RawQ4K*>(bptr);    d = fp16_bits_to_f32(b->d); dmin = fp16_bits_to_f32(b->dmin); p_sc = b->scales; p_qs = b->qs; break; }
            case OFLO_QUANT_Q5_K:    { const auto* b = reinterpret_cast<const RawQ5K*>(bptr);    d = fp16_bits_to_f32(b->d); dmin = fp16_bits_to_f32(b->dmin); p_sc = b->scales; p_qh = b->qh; p_qs = b->qs; break; }
            case OFLO_QUANT_Q6_K:    { const auto* b = reinterpret_cast<const RawQ6K*>(bptr);    d = fp16_bits_to_f32(b->d); p_sc = reinterpret_cast<const uint8_t*>(b->scales); p_qh = b->qh; p_qs = b->ql; break; }
            case OFLO_QUANT_MXFP4:   { const auto* b = reinterpret_cast<const RawMxfp4*>(bptr);  mxfp4_e = b->e; p_qs = b->qs; break; }
            case OFLO_QUANT_IQ4_NL:  { const auto* b = reinterpret_cast<const RawIQ4NL*>(bptr);  d = fp16_bits_to_f32(b->d); p_qs = b->qs; break; }
            case OFLO_QUANT_IQ4_XS:  { const auto* b = reinterpret_cast<const RawIQ4XS*>(bptr);  d = fp16_bits_to_f32(b->d); scales_h = b->scales_h; p_sc = b->scales_l; p_qs = b->qs; break; }
            case OFLO_QUANT_IQ3_S:   { const auto* b = reinterpret_cast<const RawIQ3S*>(bptr);   d = fp16_bits_to_f32(b->d); p_sc = b->scales; p_qh = b->qh; p_sg = b->signs; p_qs = b->qs; break; }
            case OFLO_QUANT_IQ3_XXS: { const auto* b = reinterpret_cast<const RawIQ3XXS*>(bptr); d = fp16_bits_to_f32(b->d); p_qs = b->qs; break; }
            case OFLO_QUANT_IQ2_XXS: { const auto* b = reinterpret_cast<const RawIQ2XXS*>(bptr); d = fp16_bits_to_f32(b->d); p_qs = reinterpret_cast<const uint8_t*>(b->qs); break; }
            case OFLO_QUANT_IQ2_XS:  { const auto* b = reinterpret_cast<const RawIQ2XS*>(bptr);  d = fp16_bits_to_f32(b->d); p_sc = b->scales; p_qs = reinterpret_cast<const uint8_t*>(b->qs); break; }
            case OFLO_QUANT_IQ2_S:   { const auto* b = reinterpret_cast<const RawIQ2S*>(bptr);   d = fp16_bits_to_f32(b->d); p_sc = b->scales; p_qh = b->qh; p_qs = b->qs; break; }
            case OFLO_QUANT_IQ1_S:   { const auto* b = reinterpret_cast<const RawIQ1S*>(bptr);   d = fp16_bits_to_f32(b->d); p_qh = reinterpret_cast<const uint8_t*>(b->qh); p_qs = b->qs; break; }
            case OFLO_QUANT_IQ1_M:   { const auto* b = reinterpret_cast<const RawIQ1M*>(bptr);   p_sc = b->scales; p_qh = b->qh; p_qs = b->qs; break; }
            default: break;
        }
    }

    // Stream-dequantize straight to SWIZZLE_64B BF16 SMEM (0 stack array!)
    switch (quant_format) {
        case OFLO_QUANT_Q8_0: {
            const int8_t* qs = reinterpret_cast<const int8_t*>(p_qs);
            #pragma unroll 1
            for (uint32_t c = 0u; c < 4u; ++c) {
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c,
                    sm100_moe_pack_f32x2_to_bf16x2(d * static_cast<float>(qs[c * 8 + 0]), d * static_cast<float>(qs[c * 8 + 1])),
                    sm100_moe_pack_f32x2_to_bf16x2(d * static_cast<float>(qs[c * 8 + 2]), d * static_cast<float>(qs[c * 8 + 3])),
                    sm100_moe_pack_f32x2_to_bf16x2(d * static_cast<float>(qs[c * 8 + 4]), d * static_cast<float>(qs[c * 8 + 5])),
                    sm100_moe_pack_f32x2_to_bf16x2(d * static_cast<float>(qs[c * 8 + 6]), d * static_cast<float>(qs[c * 8 + 7])));
            }
            return;
        }
        case OFLO_QUANT_Q4_K: {
            uint32_t sc, m;
            sm100_moe_get_scale_min_k4(sub, p_sc, sc, m);
            const float dl = d * static_cast<float>(sc);
            const float ml = dmin * static_cast<float>(m);
            const uint8_t* qp = p_qs + (sub >> 1) * 32u;
            const uint32_t sh = (sub & 1u) << 2;
            #pragma unroll 1
            for (uint32_t c = 0u; c < 4u; ++c) {
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c,
                    sm100_moe_pack_f32x2_to_bf16x2(fmaf(dl, static_cast<float>((qp[c * 8 + 0] >> sh) & 0x0Fu), -ml),
                                                   fmaf(dl, static_cast<float>((qp[c * 8 + 1] >> sh) & 0x0Fu), -ml)),
                    sm100_moe_pack_f32x2_to_bf16x2(fmaf(dl, static_cast<float>((qp[c * 8 + 2] >> sh) & 0x0Fu), -ml),
                                                   fmaf(dl, static_cast<float>((qp[c * 8 + 3] >> sh) & 0x0Fu), -ml)),
                    sm100_moe_pack_f32x2_to_bf16x2(fmaf(dl, static_cast<float>((qp[c * 8 + 4] >> sh) & 0x0Fu), -ml),
                                                   fmaf(dl, static_cast<float>((qp[c * 8 + 5] >> sh) & 0x0Fu), -ml)),
                    sm100_moe_pack_f32x2_to_bf16x2(fmaf(dl, static_cast<float>((qp[c * 8 + 6] >> sh) & 0x0Fu), -ml),
                                                   fmaf(dl, static_cast<float>((qp[c * 8 + 7] >> sh) & 0x0Fu), -ml)));
            }
            return;
        }
        case OFLO_QUANT_Q5_K: {
            uint32_t sc, m;
            sm100_moe_get_scale_min_k4(sub, p_sc, sc, m);
            const float dl = d * static_cast<float>(sc);
            const float ml = dmin * static_cast<float>(m);
            const uint8_t* qp = p_qs + (sub >> 1) * 32u;
            const uint32_t sh = (sub & 1u) << 2;
            const uint8_t hmask = static_cast<uint8_t>(1u << sub);
            #pragma unroll 1
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t b = c * 8u;
                float v0 = fmaf(dl, static_cast<float>(((qp[b + 0] >> sh) & 0x0Fu) | ((p_qh[b + 0] & hmask) ? 16u : 0u)), -ml);
                float v1 = fmaf(dl, static_cast<float>(((qp[b + 1] >> sh) & 0x0Fu) | ((p_qh[b + 1] & hmask) ? 16u : 0u)), -ml);
                float v2 = fmaf(dl, static_cast<float>(((qp[b + 2] >> sh) & 0x0Fu) | ((p_qh[b + 2] & hmask) ? 16u : 0u)), -ml);
                float v3 = fmaf(dl, static_cast<float>(((qp[b + 3] >> sh) & 0x0Fu) | ((p_qh[b + 3] & hmask) ? 16u : 0u)), -ml);
                float v4 = fmaf(dl, static_cast<float>(((qp[b + 4] >> sh) & 0x0Fu) | ((p_qh[b + 4] & hmask) ? 16u : 0u)), -ml);
                float v5 = fmaf(dl, static_cast<float>(((qp[b + 5] >> sh) & 0x0Fu) | ((p_qh[b + 5] & hmask) ? 16u : 0u)), -ml);
                float v6 = fmaf(dl, static_cast<float>(((qp[b + 6] >> sh) & 0x0Fu) | ((p_qh[b + 6] & hmask) ? 16u : 0u)), -ml);
                float v7 = fmaf(dl, static_cast<float>(((qp[b + 7] >> sh) & 0x0Fu) | ((p_qh[b + 7] & hmask) ? 16u : 0u)), -ml);
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c,
                    sm100_moe_pack_f32x2_to_bf16x2(v0, v1),
                    sm100_moe_pack_f32x2_to_bf16x2(v2, v3),
                    sm100_moe_pack_f32x2_to_bf16x2(v4, v5),
                    sm100_moe_pack_f32x2_to_bf16x2(v6, v7));
            }
            return;
        }
        case OFLO_QUANT_Q6_K: {
            const uint32_t half_idx  = sub >> 2;
            const uint32_t q_in_half = sub & 3u;
            const uint8_t* ql = p_qs + half_idx * 64u + ((q_in_half & 1u) ? 32u : 0u);
            const uint8_t* qh = p_qh + half_idx * 32u;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(p_sc) + half_idx * 8u + q_in_half * 2u;
            const uint32_t nib_sh = (q_in_half >= 2u) ? 4u : 0u;
            const uint32_t qh_sh  = q_in_half * 2u;
            #pragma unroll 1
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float dsc = d * static_cast<float>(sc[c >> 1]);
                const uint32_t b = c * 8u;
                float v0 = dsc * static_cast<float>(static_cast<int32_t>(((ql[b + 0] >> nib_sh) & 0x0Fu) | (((qh[b + 0] >> qh_sh) & 3u) << 4)) - 32);
                float v1 = dsc * static_cast<float>(static_cast<int32_t>(((ql[b + 1] >> nib_sh) & 0x0Fu) | (((qh[b + 1] >> qh_sh) & 3u) << 4)) - 32);
                float v2 = dsc * static_cast<float>(static_cast<int32_t>(((ql[b + 2] >> nib_sh) & 0x0Fu) | (((qh[b + 2] >> qh_sh) & 3u) << 4)) - 32);
                float v3 = dsc * static_cast<float>(static_cast<int32_t>(((ql[b + 3] >> nib_sh) & 0x0Fu) | (((qh[b + 3] >> qh_sh) & 3u) << 4)) - 32);
                float v4 = dsc * static_cast<float>(static_cast<int32_t>(((ql[b + 4] >> nib_sh) & 0x0Fu) | (((qh[b + 4] >> qh_sh) & 3u) << 4)) - 32);
                float v5 = dsc * static_cast<float>(static_cast<int32_t>(((ql[b + 5] >> nib_sh) & 0x0Fu) | (((qh[b + 5] >> qh_sh) & 3u) << 4)) - 32);
                float v6 = dsc * static_cast<float>(static_cast<int32_t>(((ql[b + 6] >> nib_sh) & 0x0Fu) | (((qh[b + 6] >> qh_sh) & 3u) << 4)) - 32);
                float v7 = dsc * static_cast<float>(static_cast<int32_t>(((ql[b + 7] >> nib_sh) & 0x0Fu) | (((qh[b + 7] >> qh_sh) & 3u) << 4)) - 32);
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c,
                    sm100_moe_pack_f32x2_to_bf16x2(v0, v1),
                    sm100_moe_pack_f32x2_to_bf16x2(v2, v3),
                    sm100_moe_pack_f32x2_to_bf16x2(v4, v5),
                    sm100_moe_pack_f32x2_to_bf16x2(v6, v7));
            }
            return;
        }
        case OFLO_QUANT_MXFP4: {
            const float dm = e8m0_to_fp32_half(mxfp4_e);
            #pragma unroll 1
            for (uint32_t c = 0u; c < 2u; ++c) {
                const uint32_t b = c * 8u;
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c,
                    sm100_moe_pack_f32x2_to_bf16x2(dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 0] & 0x0Fu)), dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 1] & 0x0Fu))),
                    sm100_moe_pack_f32x2_to_bf16x2(dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 2] & 0x0Fu)), dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 3] & 0x0Fu))),
                    sm100_moe_pack_f32x2_to_bf16x2(dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 4] & 0x0Fu)), dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 5] & 0x0Fu))),
                    sm100_moe_pack_f32x2_to_bf16x2(dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 6] & 0x0Fu)), dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 7] & 0x0Fu))));
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c + 2u,
                    sm100_moe_pack_f32x2_to_bf16x2(dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 0] >> 4)), dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 1] >> 4))),
                    sm100_moe_pack_f32x2_to_bf16x2(dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 2] >> 4)), dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 3] >> 4))),
                    sm100_moe_pack_f32x2_to_bf16x2(dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 4] >> 4)), dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 5] >> 4))),
                    sm100_moe_pack_f32x2_to_bf16x2(dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 6] >> 4)), dm * static_cast<float>(mxfp4_val_reg(p_qs[b + 7] >> 4))));
            }
            return;
        }
        case OFLO_QUANT_IQ4_NL:
        case OFLO_QUANT_IQ4_XS: {
            float dl = d;
            const uint8_t* qp = p_qs;
            if (quant_format == OFLO_QUANT_IQ4_XS) {
                int32_t ls = static_cast<int32_t>(
                    ((p_sc[sub >> 1] >> (4u * (sub & 1u))) & 0x0Fu) |
                    (((scales_h >> (2u * sub)) & 3u) << 4));
                dl = d * static_cast<float>(ls - 32);
                qp = p_qs + sub * 16u;
            }
            #pragma unroll 1
            for (uint32_t c = 0u; c < 2u; ++c) {
                const uint32_t b = c * 8u;
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c,
                    sm100_moe_pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[b + 0] & 0x0Fu)), dl * static_cast<float>(iq4nl_val_prmt(qp[b + 1] & 0x0Fu))),
                    sm100_moe_pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[b + 2] & 0x0Fu)), dl * static_cast<float>(iq4nl_val_prmt(qp[b + 3] & 0x0Fu))),
                    sm100_moe_pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[b + 4] & 0x0Fu)), dl * static_cast<float>(iq4nl_val_prmt(qp[b + 5] & 0x0Fu))),
                    sm100_moe_pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[b + 6] & 0x0Fu)), dl * static_cast<float>(iq4nl_val_prmt(qp[b + 7] & 0x0Fu))));
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, c + 2u,
                    sm100_moe_pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[b + 0] >> 4)), dl * static_cast<float>(iq4nl_val_prmt(qp[b + 1] >> 4))),
                    sm100_moe_pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[b + 2] >> 4)), dl * static_cast<float>(iq4nl_val_prmt(qp[b + 3] >> 4))),
                    sm100_moe_pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[b + 4] >> 4)), dl * static_cast<float>(iq4nl_val_prmt(qp[b + 5] >> 4))),
                    sm100_moe_pack_f32x2_to_bf16x2(dl * static_cast<float>(iq4nl_val_prmt(qp[b + 6] >> 4)), dl * static_cast<float>(iq4nl_val_prmt(qp[b + 7] >> 4))));
            }
            return;
        }
        case OFLO_QUANT_IQ3_S:
        case OFLO_QUANT_IQ3_XXS: {
            const uint8_t* qp = p_qs + sub * 8u;
            uint32_t aux32 = 0u;
            float db = 0.0f;
            if (quant_format == OFLO_QUANT_IQ3_S) {
                uint8_t sb = p_sc[sub >> 1];
                uint32_t sn = (sub & 1u) ? (sb >> 4) : (sb & 0x0Fu);
                db = d * static_cast<float>(1u + 2u * sn);
            } else {
                const uint8_t* sp = p_qs + 64u + sub * 4u;
                aux32 = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                        (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
                db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            }
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t g1, g2;
                uint8_t sgn;
                if (quant_format == OFLO_QUANT_IQ3_S) {
                    uint8_t hb = p_qh[sub];
                    uint32_t i1 = static_cast<uint32_t>(qp[2u * l + 0u]) | ((static_cast<uint32_t>(hb) << (8u - 2u * l)) & 256u);
                    uint32_t i2 = static_cast<uint32_t>(qp[2u * l + 1u]) | ((static_cast<uint32_t>(hb) << (7u - 2u * l)) & 256u);
                    g1 = __ldg(&k_iq3s_grid[i1]);
                    g2 = __ldg(&k_iq3s_grid[i2]);
                    sgn = p_sg[sub * 4u + l];
                } else {
                    sgn = __ldg(&k_ksigns_iq2xs[(aux32 >> (7u * l)) & 127u]);
                    g1 = __ldg(&k_iq3xxs_grid[qp[2u * l + 0u]]);
                    g2 = __ldg(&k_iq3xxs_grid[qp[2u * l + 1u]]);
                }
                float f0 = db * static_cast<float>((g1 >>  0) & 0xFFu); if (sgn &   1u) f0 = -f0;
                float f1 = db * static_cast<float>((g1 >>  8) & 0xFFu); if (sgn &   2u) f1 = -f1;
                float f2 = db * static_cast<float>((g1 >> 16) & 0xFFu); if (sgn &   4u) f2 = -f2;
                float f3 = db * static_cast<float>((g1 >> 24) & 0xFFu); if (sgn &   8u) f3 = -f3;
                float f4 = db * static_cast<float>((g2 >>  0) & 0xFFu); if (sgn &  16u) f4 = -f4;
                float f5 = db * static_cast<float>((g2 >>  8) & 0xFFu); if (sgn &  32u) f5 = -f5;
                float f6 = db * static_cast<float>((g2 >> 16) & 0xFFu); if (sgn &  64u) f6 = -f6;
                float f7 = db * static_cast<float>((g2 >> 24) & 0xFFu); if (sgn & 128u) f7 = -f7;
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, l,
                    sm100_moe_pack_f32x2_to_bf16x2(f0, f1),
                    sm100_moe_pack_f32x2_to_bf16x2(f2, f3),
                    sm100_moe_pack_f32x2_to_bf16x2(f4, f5),
                    sm100_moe_pack_f32x2_to_bf16x2(f6, f7));
            }
            return;
        }
        case OFLO_QUANT_IQ2_XXS:
        case OFLO_QUANT_IQ2_XS:
        case OFLO_QUANT_IQ2_S: {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p_qs) + 4u * sub;
            uint32_t aux0 = 0u, aux1 = 0u;
            float db0 = 0.0f, db1 = 0.0f;
            if (quant_format == OFLO_QUANT_IQ2_XXS) {
                aux0 = static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
                aux1 = static_cast<uint32_t>(p16[2]) | (static_cast<uint32_t>(p16[3]) << 16);
                db0 = db1 = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            } else {
                uint8_t sb = p_sc[sub];
                db0 = d * (0.5f + static_cast<float>(sb & 0x0Fu)) * 0.25f;
                db1 = d * (0.5f + static_cast<float>(sb >> 4))    * 0.25f;
            }
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint64_t grid = 0ULL;
                uint8_t sgn = 0u;
                if (quant_format == OFLO_QUANT_IQ2_XXS) {
                    grid = __ldg(&k_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu]);
                    sgn  = __ldg(&k_ksigns_iq2xs[(aux1 >> (7u * l)) & 127u]);
                } else if (quant_format == OFLO_QUANT_IQ2_XS) {
                    uint16_t q = p16[l];
                    grid = __ldg(&k_iq2xs_grid[q & 511u]);
                    sgn  = __ldg(&k_ksigns_iq2xs[q >> 9]);
                } else {
                    uint32_t idx = static_cast<uint32_t>(p_qs[sub * 4u + l]) |
                                   ((static_cast<uint32_t>(p_qh[sub]) << (8u - 2u * l)) & 0x300u);
                    grid = __ldg(&k_iq2s_grid[idx]);
                    sgn  = p_qs[32u + sub * 4u + l];
                }
                const float db = (l < 2u) ? db0 : db1;
                const uint32_t glo = static_cast<uint32_t>(grid);
                const uint32_t ghi = static_cast<uint32_t>(grid >> 32);
                float f0 = db * static_cast<float>((glo >>  0) & 0xFFu); if (sgn &   1u) f0 = -f0;
                float f1 = db * static_cast<float>((glo >>  8) & 0xFFu); if (sgn &   2u) f1 = -f1;
                float f2 = db * static_cast<float>((glo >> 16) & 0xFFu); if (sgn &   4u) f2 = -f2;
                float f3 = db * static_cast<float>((glo >> 24) & 0xFFu); if (sgn &   8u) f3 = -f3;
                float f4 = db * static_cast<float>((ghi >>  0) & 0xFFu); if (sgn &  16u) f4 = -f4;
                float f5 = db * static_cast<float>((ghi >>  8) & 0xFFu); if (sgn &  32u) f5 = -f5;
                float f6 = db * static_cast<float>((ghi >> 16) & 0xFFu); if (sgn &  64u) f6 = -f6;
                float f7 = db * static_cast<float>((ghi >> 24) & 0xFFu); if (sgn & 128u) f7 = -f7;
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, l,
                    sm100_moe_pack_f32x2_to_bf16x2(f0, f1),
                    sm100_moe_pack_f32x2_to_bf16x2(f2, f3),
                    sm100_moe_pack_f32x2_to_bf16x2(f4, f5),
                    sm100_moe_pack_f32x2_to_bf16x2(f6, f7));
            }
            return;
        }
        case OFLO_QUANT_IQ1_S:
        case OFLO_QUANT_IQ1_M: {
            float dl0 = 0.0f, dl1 = 0.0f;
            uint16_t h16 = 0u;
            if (quant_format == OFLO_QUANT_IQ1_S) {
                h16 = reinterpret_cast<const uint16_t*>(p_qh)[sub];
                dl0 = dl1 = d * static_cast<float>(2u * ((h16 >> 12) & 7u) + 1u);
            } else {
                uint16_t sc0 = static_cast<uint16_t>(p_sc[0]) | (static_cast<uint16_t>(p_sc[1]) << 8);
                uint16_t sc1 = static_cast<uint16_t>(p_sc[2]) | (static_cast<uint16_t>(p_sc[3]) << 8);
                uint16_t sc2 = static_cast<uint16_t>(p_sc[4]) | (static_cast<uint16_t>(p_sc[5]) << 8);
                uint16_t sc3 = static_cast<uint16_t>(p_sc[6]) | (static_cast<uint16_t>(p_sc[7]) << 8);
                uint16_t db  = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
                float dm     = fp16_bits_to_f32(db);
                uint16_t sp  = (sub < 2u) ? sc0 : ((sub < 4u) ? sc1 : ((sub < 6u) ? sc2 : sc3));
                uint32_t sh  = 6u * (sub & 1u);
                dl0 = dm * static_cast<float>(2u * ((sp >> (sh + 0u)) & 7u) + 1u);
                dl1 = dm * static_cast<float>(2u * ((sp >> (sh + 3u)) & 7u) + 1u);
            }
            const uint8_t* qp = p_qs + sub * 4u;
            const uint8_t* hp = p_qh + sub * 2u;
            #pragma unroll 1
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t idx;
                float delta;
                if (quant_format == OFLO_QUANT_IQ1_S) {
                    idx   = static_cast<uint32_t>(qp[l]) | (((static_cast<uint32_t>(h16) >> (3u * l)) & 7u) << 8);
                    delta = (h16 & 0x8000u) ? -kIq1sDelta : kIq1sDelta;
                } else {
                    uint8_t hb = hp[l >> 1];
                    idx   = static_cast<uint32_t>(qp[l]) | (((static_cast<uint32_t>(hb) << ((l & 1u) ? 4u : 8u)) & 0x700u));
                    delta = (hb & ((l & 1u) ? 0x80u : 0x08u)) ? -kIq1sDelta : kIq1sDelta;
                }
                const uint32_t g32 = __ldg(&k_iq1s_grid_gpu[idx]);
                const float dl = (l < 2u) ? dl0 : dl1;
                float f0 = dl * (static_cast<float>(static_cast<int32_t>((g32 >>  0) & 0x0Fu) - 1) + delta);
                float f1 = dl * (static_cast<float>(static_cast<int32_t>((g32 >>  8) & 0x0Fu) - 1) + delta);
                float f2 = dl * (static_cast<float>(static_cast<int32_t>((g32 >> 16) & 0x0Fu) - 1) + delta);
                float f3 = dl * (static_cast<float>(static_cast<int32_t>((g32 >> 24) & 0x0Fu) - 1) + delta);
                float f4 = dl * (static_cast<float>(static_cast<int32_t>((g32 >>  4) & 0x0Fu) - 1) + delta);
                float f5 = dl * (static_cast<float>(static_cast<int32_t>((g32 >> 12) & 0x0Fu) - 1) + delta);
                float f6 = dl * (static_cast<float>(static_cast<int32_t>((g32 >> 20) & 0x0Fu) - 1) + delta);
                float f7 = dl * (static_cast<float>(static_cast<int32_t>((g32 >> 28) & 0x0Fu) - 1) + delta);
                sm100_moe_store8_bf16_swiz64(dst_row32, swiz_mask, l,
                    sm100_moe_pack_f32x2_to_bf16x2(f0, f1),
                    sm100_moe_pack_f32x2_to_bf16x2(f2, f3),
                    sm100_moe_pack_f32x2_to_bf16x2(f4, f5),
                    sm100_moe_pack_f32x2_to_bf16x2(f6, f7));
            }
            return;
        }
        default:
            sm100_moe_zero_row32_swiz64(dst_row32, smem_row_idx);
            return;
    }
}

// ---------------------------------------------------------------------------
// Shared Persistent SMEM Pipeline State (47.3 KiB static SMEM < 48 KiB limit)
// ---------------------------------------------------------------------------

struct Sm100MoeSmemBuffers {
    alignas(1024) uint16_t sW[2][kMoeBM][kMoeBK];          // 16,384 B (ping-pong SWIZZLE_64B W)
    alignas(1024) uint16_t sX[kMoeMaxSub][kMoeBN][kMoeBK]; //  4,096 B (8 x 512B SWIZZLE_64B X/mid)
};

struct alignas(64) Sm100MoeSmemMeta {
    uint8_t  sTmaBuf[kMoeTmaWBytes];                       // 26,880 B (1D TMA staging: X or 4x Tile128, 64B-aligned)
    uint64_t mbar_tma;
    uint64_t mbar_mma_done[2];
    uint64_t mbar_acc_full[2];
    uint32_t tmem_base;
    uint32_t stolen_tile;
    uint32_t n_active;
    uint32_t _pad0;
    uint32_t active_slot[OFLO_MAILBOX_MAX_MISSES];
    uint8_t  active_h[OFLO_MAILBOX_MAX_MISSES];
    uint8_t  active_mask[OFLO_MAILBOX_MAX_MISSES];
};

// Leave >= 1024 B for Blackwell reserved SMEM + >= 256 B headroom under 48 KiB default limit
static_assert(
    sizeof(Sm100MoeSmemBuffers) + sizeof(Sm100MoeSmemMeta) <= 47872u,
    "SMEM footprint must stay safely under 48 KiB default static SMEM limit");

struct Sm100MoePipeState {
    uint32_t tmem_base;
    uint32_t idesc;
    uint32_t tma_phase;
    uint32_t mma_phase_mask;
    uint32_t mma_inflight_mask;
    uint32_t acc_phase_mask;
    uint32_t w_stage;
};

__device__ __forceinline__ void sm100_moe_build_active_table(
    const OfloMoeExpertDesc& desc, uint32_t M, Sm100MoeSmemMeta& meta, uint32_t tid) {
    if (tid == 0u) {
        uint32_t hit_count = (desc.hit_count_ptr != 0u)
            ? *reinterpret_cast<const uint32_t*>(desc.hit_count_ptr)
            : desc.max_hits;
        if (hit_count > desc.max_hits) hit_count = desc.max_hits;
        if (hit_count > OFLO_MAILBOX_MAX_MISSES) hit_count = OFLO_MAILBOX_MAX_MISSES;

        const uint32_t* slot_ids    = reinterpret_cast<const uint32_t*>(desc.hit_slot_ids_ptr);
        const uint32_t* token_masks = reinterpret_cast<const uint32_t*>(desc.hit_token_masks_ptr);
        const uint32_t  batch_mask  = (M >= 32u) ? 0xFFFFFFFFu : ((1u << M) - 1u);

        uint32_t cnt = 0u;
        for (uint32_t h = 0u; h < hit_count; ++h) {
            const uint32_t tm = token_masks[h] & batch_mask;
            if (tm != 0u) {
                meta.active_h[cnt]    = static_cast<uint8_t>(h);
                meta.active_slot[cnt] = slot_ids[h];
                meta.active_mask[cnt] = static_cast<uint8_t>(tm);
                ++cnt;
            }
        }
        meta.n_active = cnt;
    }
    __syncthreads();
}

__device__ __forceinline__ void sm100_moe_init_tmem_and_mbars(
    Sm100MoeSmemMeta& meta, Sm100MoePipeState& st, uint32_t warp) {
    if (warp == 0u) {
        tcgen05_alloc_cta1(&meta.tmem_base, kMoeTmemCols);
        tcgen05_relinquish_alloc_permit_cta1();
    }
    if (warp == 0u && sm100_moe_elect_one_sync()) {
        sm100_moe_mbar_init(&meta.mbar_tma, 1u);
        sm100_moe_mbar_init(&meta.mbar_mma_done[0], 1u);
        sm100_moe_mbar_init(&meta.mbar_mma_done[1], 1u);
        sm100_moe_mbar_init(&meta.mbar_acc_full[0], 1u);
        sm100_moe_mbar_init(&meta.mbar_acc_full[1], 1u);
        sm100_moe_fence_mbar_init();
    }
    __syncthreads();

    st.tmem_base         = meta.tmem_base;
    st.idesc             = sm100_moe_make_idesc_bf16_m128n8();
    st.tma_phase         = 0u;
    st.mma_phase_mask    = 0u;
    st.mma_inflight_mask = 0u;
    st.acc_phase_mask    = 0u;
    st.w_stage           = 0u;
}

__device__ __forceinline__ void sm100_moe_wait_all_mma(Sm100MoeSmemMeta& meta, Sm100MoePipeState& st) {
    if (st.mma_inflight_mask & 1u) {
        sm100_moe_mbar_wait_parity(&meta.mbar_mma_done[0], st.mma_phase_mask & 1u);
        st.mma_phase_mask ^= 1u;
        st.mma_inflight_mask &= ~1u;
    }
    if (st.mma_inflight_mask & 2u) {
        sm100_moe_mbar_wait_parity(&meta.mbar_mma_done[1], (st.mma_phase_mask >> 1) & 1u);
        st.mma_phase_mask ^= 2u;
        st.mma_inflight_mask &= ~2u;
    }
}

__device__ __forceinline__ void sm100_moe_launch_tma_act(
    Sm100MoeSmemMeta&    meta,
    const float*         act_ptr,
    uint32_t             k_dim,
    uint32_t             k_super_base,
    uint32_t             n_sub,
    uint32_t             M,
    uint32_t             tmask,
    uint32_t             warp) {
    if (warp == 0u && sm100_moe_elect_one_sync()) {
        const uint32_t chunk_bytes = n_sub * kMoeBK * 4u;
        const uint32_t active_toks = __popc(tmask);
        sm100_moe_mbar_arrive_expect_tx(&meta.mbar_tma, active_toks * chunk_bytes);
        #pragma unroll
        for (uint32_t t = 0u; t < kMoeBN; ++t) {
            if (t < M && ((tmask >> t) & 1u)) {
                const float* src = act_ptr + static_cast<size_t>(t) * k_dim + k_super_base;
                sm100_moe_tma_bulk_g2s(meta.sTmaBuf + t * chunk_bytes, src, chunk_bytes, &meta.mbar_tma);
            }
        }
    }
}

__device__ __forceinline__ void sm100_moe_convert_act_to_swiz64(
    Sm100MoeSmemBuffers& smem,
    Sm100MoeSmemMeta&    meta,
    Sm100MoePipeState&   st,
    const float*         act_ptr,
    uint32_t             k_dim,
    uint32_t             k_super_base,
    uint32_t             n_sub,
    uint32_t             M,
    uint32_t             tmask,
    bool                 use_tma_act,
    uint32_t             tid) {
    if (use_tma_act) {
        sm100_moe_mbar_wait_parity(&meta.mbar_tma, st.tma_phase);
        st.tma_phase ^= 1u;

        const uint32_t chunk_bytes = n_sub * kMoeBK * 4u;
        const uint32_t total_vec8  = n_sub * kMoeBN * 4u;
        for (uint32_t idx = tid; idx < total_vec8; idx += 128u) {
            const uint32_t c         = idx & 3u;
            const uint32_t t         = (idx >> 2) & 7u;
            const uint32_t sub       = idx >> 5;
            const uint32_t swiz_mask = ((t >> 1) & 3u) << 3;
            const uint32_t col_swiz  = (c * 8u) ^ swiz_mask;
            uint4 packed = make_uint4(0u, 0u, 0u, 0u);
            if (t < M && ((tmask >> t) & 1u)) {
                const float* src = reinterpret_cast<const float*>(
                    meta.sTmaBuf + t * chunk_bytes + sub * 128u + c * 32u);
                float4 f0 = *reinterpret_cast<const float4*>(src + 0u);
                float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
                packed = make_uint4(
                    sm100_moe_pack_f32x2_to_bf16x2(f0.x, f0.y),
                    sm100_moe_pack_f32x2_to_bf16x2(f0.z, f0.w),
                    sm100_moe_pack_f32x2_to_bf16x2(f1.x, f1.y),
                    sm100_moe_pack_f32x2_to_bf16x2(f1.z, f1.w));
            }
            *reinterpret_cast<uint4*>(&smem.sX[sub][t][col_swiz]) = packed;
        }
    } else {
        const uint32_t total_elems = n_sub * kMoeBN * kMoeBK;
        for (uint32_t idx = tid; idx < total_elems; idx += 128u) {
            const uint32_t lk  = idx & 31u;
            const uint32_t t   = (idx >> 5) & 7u;
            const uint32_t sub = idx >> 8;
            const uint32_t gk  = k_super_base + sub * kMoeBK + lk;
            uint16_t bv = 0u;
            if (t < M && ((tmask >> t) & 1u) && gk < k_dim) {
                bv = f32_to_bf16_bits(__ldg(act_ptr + static_cast<size_t>(t) * k_dim + gk));
            }
            smem.sX[sub][t][sm100_moe_swiz64_col(t, lk)] = bv;
        }
    }
    __syncthreads();
}

// Runs ONE superblock (`n_sub` x `BK=32`) of `W[row_base..+127] @ sX[0..n_sub-1]^T -> tmem_d`.
// Uses 1D TMA `cp.async.bulk` to stage `OfloTile128` weight superblocks into `sTmaBuf`
// and ping-pongs `sW[0]` / `sW[1]` overlapped with asynchronous `tcgen05.mma`.
__device__ __forceinline__ void sm100_moe_run_weight_superblock(
    Sm100MoeSmemBuffers& smem,
    Sm100MoeSmemMeta&    meta,
    Sm100MoePipeState&   st,
    const void*          w_ptr,
    uint16_t             quant_fmt,
    uint8_t              weight_layout,
    uint32_t             n_rows,
    uint32_t             row_base,
    uint32_t             k_dim,
    uint32_t             ks,
    uint32_t             k_super_base,
    uint32_t             n_sub,
    uint32_t             tmem_d,
    bool                 commit_acc,
    uint32_t             acc_buf,
    uint32_t             tid,
    uint32_t             warp) {
    const bool     is_t128  = sm100_moe_is_tile128_quant(quant_fmt);
    const uint32_t tk       = is_t128 ? quant_tile128_k(quant_fmt) : 256u;
    const uint32_t tbytes   = is_t128 ? quant_tile128_bytes(quant_fmt) : 0u;
    const bool     tma_t128 = (weight_layout == OFLO_LAYOUT_TILE128_SOA) && is_t128 &&
                              ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u) &&
                              ((k_dim % tk) == 0u);

    if (tma_t128) {
        const uint32_t rem_rows    = (n_rows > row_base) ? (n_rows - row_base) : 0u;
        const uint32_t n_row_tiles = min(4u, (rem_rows + 31u) >> 5);
        if (n_row_tiles > 0u) {
            if (warp == 0u && sm100_moe_elect_one_sync()) {
                const uint32_t k_tiles_per_row = k_dim / tk;
                const uint32_t first_tile_r    = row_base >> 5;
                const uint8_t* w_base          = reinterpret_cast<const uint8_t*>(w_ptr);
                sm100_moe_mbar_arrive_expect_tx(&meta.mbar_tma, n_row_tiles * tbytes);
                for (uint32_t tr = 0u; tr < n_row_tiles; ++tr) {
                    const uint8_t* src = w_base +
                        (static_cast<size_t>(first_tile_r + tr) * k_tiles_per_row + ks) * tbytes;
                    sm100_moe_tma_bulk_g2s(meta.sTmaBuf + tr * tbytes, src, tbytes, &meta.mbar_tma);
                }
            }
            sm100_moe_mbar_wait_parity(&meta.mbar_tma, st.tma_phase);
            st.tma_phase ^= 1u;
        }
    }

    const uint32_t tr        = tid >> 5;
    const uint32_t row       = row_base + tid;
    const uint8_t* tma_tptr  = tma_t128 ? (meta.sTmaBuf + tr * tbytes) : nullptr;
    const uint32_t ksub_base = k_super_base >> 5;

    for (uint32_t sub = 0u; sub < n_sub; ++sub) {
        const uint32_t s     = st.w_stage;
        const uint32_t s_bit = 1u << s;

        if (st.mma_inflight_mask & s_bit) {
            sm100_moe_mbar_wait_parity(&meta.mbar_mma_done[s], (st.mma_phase_mask >> s) & 1u);
            st.mma_phase_mask ^= s_bit;
            st.mma_inflight_mask &= ~s_bit;
        }

        const uint32_t k_off = k_super_base + sub * kMoeBK;
        if (row < n_rows && k_off + kMoeBK <= k_dim) {
            sm100_moe_dequant_sub32_to_swiz64(
                w_ptr, tma_tptr, row, ksub_base + sub, k_dim,
                quant_fmt, weight_layout, &smem.sW[s][tid][0], tid);
        } else if (row < n_rows && k_off < k_dim) {
            #pragma unroll 1
            for (uint32_t lk = 0u; lk < kMoeBK; ++lk) {
                const uint32_t gk = k_off + lk;
                uint16_t bv = 0u;
                if (gk < k_dim) {
                    float wv = 0.0f;
                    if (quant_fmt == OFLO_QUANT_F32) {
                        wv = reinterpret_cast<const float*>(w_ptr)[static_cast<size_t>(row) * k_dim + gk];
                    } else if (quant_fmt == OFLO_QUANT_F16) {
                        wv = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(row) * k_dim + gk]);
                    } else if (quant_fmt == OFLO_QUANT_BF16) {
                        wv = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[static_cast<size_t>(row) * k_dim + gk]);
                    } else if (quant_fmt == OFLO_QUANT_FP8_E4M3) {
                        wv = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(w_ptr)[static_cast<size_t>(row) * k_dim + gk]);
                    }
                    bv = f32_to_bf16_bits(wv);
                }
                smem.sW[s][tid][sm100_moe_swiz64_col(tid, lk)] = bv;
            }
        } else {
            sm100_moe_zero_row32_swiz64(&smem.sW[s][tid][0], tid);
        }

        __syncthreads();
        tcgen05_fence_after_thread_sync();

        if (warp == 0u && sm100_moe_elect_one_sync()) {
            const uint64_t da0 = sm100_moe_make_smem_desc_swiz64(&smem.sW[s][0][0]);
            const uint64_t da1 = sm100_moe_make_smem_desc_swiz64(&smem.sW[s][0][16]);
            const uint64_t db0 = sm100_moe_make_smem_desc_swiz64(&smem.sX[sub][0][0]);
            const uint64_t db1 = sm100_moe_make_smem_desc_swiz64(&smem.sX[sub][0][16]);
            const uint32_t acc_en = (ks > 0u || sub > 0u) ? 1u : 0u;
            tcgen05_mma_cta1_f16(tmem_d, da0, db0, st.idesc, acc_en);
            tcgen05_mma_cta1_f16(tmem_d, da1, db1, st.idesc, 1u);
            tcgen05_commit_mbar(&meta.mbar_mma_done[s]);
            if (commit_acc && (sub + 1u == n_sub)) {
                tcgen05_commit_mbar(&meta.mbar_acc_full[acc_buf]);
            }
        }
        st.mma_inflight_mask |= s_bit;
        st.w_stage ^= 1u;
    }
}

// Phase 1 Epilogue: ONE `LDTM.x16` reads BOTH `G[row, 0..7]` and `U[row, 0..7]` from TMEM,
// fuses `silu(g) * u` in registers, and writes `scratch_mid_ptr`.
__device__ __forceinline__ void sm100_moe_drain_gate_up_epilogue(
    Sm100MoeSmemMeta&  meta,
    Sm100MoePipeState& st,
    uint32_t           acc_buf,
    uint32_t           prev_h,
    uint32_t           prev_tmask,
    uint32_t           prev_f_base,
    uint32_t           M,
    uint32_t           ffn_dim,
    float*             mid_all,
    uint32_t           warp,
    uint32_t           lane) {
    const uint32_t ph = (st.acc_phase_mask >> acc_buf) & 1u;
    sm100_moe_mbar_wait_parity(&meta.mbar_acc_full[acc_buf], ph);
    st.acc_phase_mask ^= (1u << acc_buf);
    tcgen05_fence_after_thread_sync();

    const uint32_t f_row = prev_f_base + warp * 32u + lane;
    const uint32_t taddr = st.tmem_base + acc_buf * 16u + ((warp * 32u) << 16);

    uint32_t regs[16];
    sm100_moe_tcgen05_ld_32x32b_x16(taddr, regs);
    tcgen05_wait_ld();

    if (f_row < ffn_dim) {
        #pragma unroll
        for (uint32_t t = 0u; t < kMoeBN; ++t) {
            if (t < M && ((prev_tmask >> t) & 1u)) {
                const float g      = __uint_as_float(regs[t]);
                const float u      = __uint_as_float(regs[8u + t]);
                const float silu_g = g / (1.0f + expf(-g));
                mid_all[(static_cast<size_t>(prev_h) * M + t) * ffn_dim + f_row] = silu_g * u;
            }
        }
    }
    tcgen05_fence_before_thread_sync();
}

// Phase 2 Expert Epilogue: ONE `LDTM.x8` reads `down[prev_h] @ mid[prev_h]` from TMEM
// and accumulates into FP32 `final_out[0..7]` in STRICT canonical ascending `expert_id` order!
__device__ __forceinline__ void sm100_moe_drain_down_expert(
    Sm100MoeSmemMeta&  meta,
    Sm100MoePipeState& st,
    uint32_t           acc_buf,
    uint32_t           prev_h,
    uint32_t           prev_tmask,
    uint32_t           M,
    const float*       hit_weights,
    float              (&final_out)[kMoeBN],
    uint32_t           warp,
    uint32_t           lane) {
    const uint32_t ph = (st.acc_phase_mask >> acc_buf) & 1u;
    sm100_moe_mbar_wait_parity(&meta.mbar_acc_full[acc_buf], ph);
    st.acc_phase_mask ^= (1u << acc_buf);
    tcgen05_fence_after_thread_sync();

    const uint32_t taddr = st.tmem_base + acc_buf * 16u + ((warp * 32u) << 16);
    uint32_t regs[8];
    sm100_moe_tcgen05_ld_32x32b_x8(taddr, regs);
    tcgen05_wait_ld();

    #pragma unroll
    for (uint32_t t = 0u; t < kMoeBN; ++t) {
        if (t < M && ((prev_tmask >> t) & 1u)) {
            const float w_prob = __ldg(hit_weights + prev_h * OFLO_MAILBOX_MAX_BATCH + t);
            final_out[t] = fmaf(w_prob, __uint_as_float(regs[t]), final_out[t]);
        }
    }
    tcgen05_fence_before_thread_sync();
}

// Execute persistent work-stealing Phase 1 (Fused Gate + Up + SiLU) loop.
// When `p1_done_counter != nullptr` (unified kernel), atomically releases each drained tile!
__device__ __forceinline__ void sm100_moe_exec_phase1_worksteal(
    const OfloMoeExpertDesc& desc,
    Sm100MoeSmemBuffers&     smem,
    Sm100MoeSmemMeta&        meta,
    Sm100MoePipeState&       st,
    uint32_t                 M,
    uint32_t                 tiles_f,
    uint32_t                 total_p1_tiles,
    uint32_t*                p1_next_counter,
    uint32_t*                p1_done_counter,
    uint32_t                 first_tile,
    uint32_t                 tid,
    uint32_t                 warp,
    uint32_t                 lane) {
    const float* x_all   = reinterpret_cast<const float*>(desc.x_ptr);
    float*       mid_all = reinterpret_cast<float*>(desc.scratch_mid_ptr);

    const bool     is_t128_gu    = sm100_moe_is_tile128_quant(desc.gate_up_quant);
    const uint32_t k_super_elems = (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA && is_t128_gu)
                                       ? quant_tile128_k(desc.gate_up_quant)
                                       : 256u;
    const uint32_t num_k_supers  = (desc.hidden_dim + k_super_elems - 1u) / k_super_elems;
    const bool     x_aligned16   = ((desc.x_ptr & 15ULL) == 0ULL) && ((desc.hidden_dim & 3u) == 0u);

    bool     has_prev       = false;
    uint32_t prev_acc_buf   = 0u;
    uint32_t prev_h         = 0u;
    uint32_t prev_tmask     = 0u;
    uint32_t prev_f_base    = 0u;
    uint32_t iter           = 0u;
    uint32_t tile           = first_tile;

    while (tile < total_p1_tiles) {
        const uint32_t a      = tile / tiles_f;
        const uint32_t f_tile = tile - a * tiles_f;
        const uint32_t f_base = f_tile * kMoeBM;
        const uint32_t h      = meta.active_h[a];
        const uint32_t slot   = meta.active_slot[a];
        const uint32_t tmask  = meta.active_mask[a];

        const uint8_t* slab_base = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr)
                                 + static_cast<size_t>(slot) * desc.expert_slot_stride;
        const void* gate_ptr = slab_base + desc.gate_offset;
        const void* up_ptr   = slab_base + desc.up_offset;

        const uint32_t acc_buf = iter & 1u;
        const uint32_t tmem_g  = st.tmem_base + acc_buf * 16u + 0u;
        const uint32_t tmem_u  = st.tmem_base + acc_buf * 16u + 8u;

        for (uint32_t ks = 0u; ks < num_k_supers; ++ks) {
            const uint32_t k_super_base = ks * k_super_elems;
            const uint32_t rem_k        = desc.hidden_dim - k_super_base;
            const uint32_t n_sub        = min(k_super_elems >> 5, (rem_k + kMoeBK - 1u) >> 5);
            const bool     use_tma_x    = x_aligned16 && (k_super_base + n_sub * kMoeBK <= desc.hidden_dim);

            // 1. Launch 1D TMA bulk copy of sparse active tokens X into sTmaBuf
            if (use_tma_x) {
                sm100_moe_launch_tma_act(meta, x_all, desc.hidden_dim, k_super_base, n_sub, M, tmask, warp);
            }

            // 2. OVERLAP: Drain PREVIOUS tile's double-buffered TMEM (G + U -> SwiGLU)
            //    WHILE 1D TMA hardware streams X for ks == 0 of the NEW tile!
            if (ks == 0u && has_prev) {
                sm100_moe_drain_gate_up_epilogue(
                    meta, st, prev_acc_buf, prev_h, prev_tmask, prev_f_base,
                    M, desc.ffn_dim, mid_all, warp, lane);
                has_prev = false;
                if (p1_done_counter != nullptr) {
                    __syncthreads();
                    if (tid == 0u) {
                        sm100_moe_atom_add_release_gpu(p1_done_counter, 1u);
                    }
                }
            }

            // 3. Ensure prior superblock's tcgen05.mma finished reading sX before overwriting sX
            sm100_moe_wait_all_mma(meta, st);

            // 4. Finish X -> SWIZZLE_64B sX[0..n_sub-1] ONCE (reused for BOTH gate & up!)
            sm100_moe_convert_act_to_swiz64(
                smem, meta, st, x_all, desc.hidden_dim, k_super_base, n_sub, M, tmask, use_tma_x, tid);

            // 5. Run W_gate (proj=0 -> tmem_g) and W_up (proj=1 -> tmem_u) on shared sX
            const bool is_last_ks = (ks + 1u == num_k_supers);
            for (uint32_t proj = 0u; proj < 2u; ++proj) {
                const void*    w_proj  = (proj == 0u) ? gate_ptr : up_ptr;
                const uint32_t tmem_d  = (proj == 0u) ? tmem_g   : tmem_u;
                const bool     do_comm = is_last_ks && (proj == 1u);
                sm100_moe_run_weight_superblock(
                    smem, meta, st, w_proj, desc.gate_up_quant, desc.weight_layout,
                    desc.ffn_dim, f_base, desc.hidden_dim, ks, k_super_base, n_sub,
                    tmem_d, do_comm, acc_buf, tid, warp);
            }
        }

        has_prev     = true;
        prev_acc_buf = acc_buf;
        prev_h       = h;
        prev_tmask   = tmask;
        prev_f_base  = f_base;
        ++iter;

        // Dynamic tile work-stealing across active routed experts
        if (tid == 0u) {
            meta.stolen_tile = sm100_moe_atom_add_relaxed_gpu(p1_next_counter, 1u);
        }
        __syncthreads();
        tile = meta.stolen_tile;
    }

    if (has_prev) {
        sm100_moe_drain_gate_up_epilogue(
            meta, st, prev_acc_buf, prev_h, prev_tmask, prev_f_base,
            M, desc.ffn_dim, mid_all, warp, lane);
        if (p1_done_counter != nullptr) {
            __syncthreads();
            if (tid == 0u) {
                sm100_moe_atom_add_release_gpu(p1_done_counter, 1u);
            }
        }
    }
}

// Execute persistent work-stealing Phase 2 (Down Projection + Canonical Ascending expert_id FP32 Accumulation)
__device__ __forceinline__ void sm100_moe_exec_phase2_worksteal(
    const OfloMoeExpertDesc& desc,
    Sm100MoeSmemBuffers&     smem,
    Sm100MoeSmemMeta&        meta,
    Sm100MoePipeState&       st,
    uint32_t                 M,
    uint32_t                 tiles_d,
    uint32_t*                p2_next_counter,
    uint32_t                 first_tile,
    uint32_t                 tid,
    uint32_t                 warp,
    uint32_t                 lane) {
    const float* hit_weights = reinterpret_cast<const float*>(desc.hit_weights_ptr);
    const float* mid_all     = reinterpret_cast<const float*>(desc.scratch_mid_ptr);
    float*       out_all     = reinterpret_cast<float*>(desc.out_ptr);

    const bool     is_t128_dn    = sm100_moe_is_tile128_quant(desc.down_quant);
    const uint32_t k_super_elems = (desc.weight_layout == OFLO_LAYOUT_TILE128_SOA && is_t128_dn)
                                       ? quant_tile128_k(desc.down_quant)
                                       : 256u;
    const uint32_t num_k_supers  = (desc.ffn_dim + k_super_elems - 1u) / k_super_elems;
    const bool     mid_aligned16 = ((desc.scratch_mid_ptr & 15ULL) == 0ULL) && ((desc.ffn_dim & 3u) == 0u);
    const uint32_t n_active      = meta.n_active;

    uint32_t d_tile = first_tile;
    while (d_tile < tiles_d) {
        const uint32_t d_base = d_tile * kMoeBM;
        const uint32_t d_row  = d_base + warp * 32u + lane;

        float final_out[kMoeBN];
        #pragma unroll
        for (uint32_t t = 0u; t < kMoeBN; ++t) final_out[t] = 0.0f;

        bool     has_prev     = false;
        uint32_t prev_acc_buf = 0u;
        uint32_t prev_h       = 0u;
        uint32_t prev_tmask   = 0u;

        // STRICT CANONICAL ASCENDING `expert_id` ORDER (`a = 0 .. n_active - 1`)
        // Pipelined across double-buffered TMEM accumulators (`acc_buf = a & 1u`)!
        for (uint32_t a = 0u; a < n_active; ++a) {
            const uint32_t h       = meta.active_h[a];
            const uint32_t slot    = meta.active_slot[a];
            const uint32_t tmask   = meta.active_mask[a];
            const uint32_t acc_buf = a & 1u;
            const uint32_t tmem_d  = st.tmem_base + acc_buf * 16u;

            const void* down_ptr = reinterpret_cast<const uint8_t*>(desc.gate_up_down_base_ptr)
                                 + static_cast<size_t>(slot) * desc.expert_slot_stride
                                 + desc.down_offset;
            const float* mid_h   = mid_all + static_cast<size_t>(h) * M * desc.ffn_dim;

            for (uint32_t ks = 0u; ks < num_k_supers; ++ks) {
                const uint32_t k_super_base = ks * k_super_elems;
                const uint32_t rem_k        = desc.ffn_dim - k_super_base;
                const uint32_t n_sub        = min(k_super_elems >> 5, (rem_k + kMoeBK - 1u) >> 5);
                const bool     use_tma_mid  = mid_aligned16 && (k_super_base + n_sub * kMoeBK <= desc.ffn_dim);

                // 1. Launch 1D TMA bulk copy of expert `a`'s intermediate SwiGLU activations
                if (use_tma_mid) {
                    sm100_moe_launch_tma_act(meta, mid_h, desc.ffn_dim, k_super_base, n_sub, M, tmask, warp);
                }

                // 2. OVERLAP: Drain PREVIOUS expert `a - 1`'s double-buffered TMEM accumulator
                //    in strict canonical ascending FP32 order WHILE TMA fetches expert `a`!
                if (ks == 0u && has_prev) {
                    sm100_moe_drain_down_expert(
                        meta, st, prev_acc_buf, prev_h, prev_tmask, M, hit_weights, final_out, warp, lane);
                    has_prev = false;
                }

                // 3. Ensure prior superblock's tcgen05.mma finished reading sX
                sm100_moe_wait_all_mma(meta, st);

                // 4. Finish mid[h] -> SWIZZLE_64B sX[0..n_sub-1]
                sm100_moe_convert_act_to_swiz64(
                    smem, meta, st, mid_h, desc.ffn_dim, k_super_base, n_sub, M, tmask, use_tma_mid, tid);

                // 5. Run W_down superblock via 1D TMA + ping-pong SMEM + tcgen05.mma
                sm100_moe_run_weight_superblock(
                    smem, meta, st, down_ptr, desc.down_quant, desc.weight_layout,
                    desc.hidden_dim, d_base, desc.ffn_dim, ks, k_super_base, n_sub,
                    tmem_d, (ks + 1u == num_k_supers), acc_buf, tid, warp);
            }

            has_prev     = true;
            prev_acc_buf = acc_buf;
            prev_h       = h;
            prev_tmask   = tmask;
        }

        if (has_prev) {
            sm100_moe_drain_down_expert(
                meta, st, prev_acc_buf, prev_h, prev_tmask, M, hit_weights, final_out, warp, lane);
        }

        if (d_row < desc.hidden_dim) {
            #pragma unroll
            for (uint32_t t = 0u; t < kMoeBN; ++t) {
                if (t < M) {
                    out_all[static_cast<size_t>(t) * desc.hidden_dim + d_row] = final_out[t];
                }
            }
        }

        // Dynamic tile work-stealing across output hidden-channel tiles
        if (tid == 0u) {
            meta.stolen_tile = sm100_moe_atom_add_relaxed_gpu(p2_next_counter, 1u);
        }
        __syncthreads();
        d_tile = meta.stolen_tile;
    }
}

__device__ __forceinline__ void sm100_moe_zero_output_gridstride(
    const OfloMoeExpertDesc& desc, uint32_t M, uint32_t tid) {
    float* out_all = reinterpret_cast<float*>(desc.out_ptr);
    const uint32_t total_elems = M * desc.hidden_dim;
    const uint32_t cta_id      = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const uint32_t total_ctas  = gridDim.x * gridDim.y * gridDim.z;
    const uint32_t stride      = total_ctas * blockDim.x;
    for (uint32_t idx = cta_id * blockDim.x + tid; idx < total_elems; idx += stride) {
        out_all[idx] = 0.0f;
    }
}

#else

__device__ __forceinline__ float sm100_moe_group8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

#endif // OFLO_HAS_SM100A_TCGEN05

} // namespace

// ---------------------------------------------------------------------------
// 1. Datacenter Blackwell Persistent TMA + TMEM Grouped Fused Gate + Up + SwiGLU
//    Compatible with both existing `dispatch.rs` grid `(ceil(ffn/16), max_hits)`
//    and persistent `(num_sms, 1)` grids via dynamic tile work-stealing!
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void oflo_moe_grouped_gate_up_swiglu_sm100(OfloMoeExpertDesc desc) {
    const uint32_t M = min(desc.batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    if (M == 0u || desc.hidden_dim == 0u || desc.ffn_dim == 0u) return;

#if OFLO_HAS_SM100A_TCGEN05
    __shared__ Sm100MoeSmemBuffers smem;
    __shared__ Sm100MoeSmemMeta    meta;
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t total_ctas = gridDim.x * gridDim.y * gridDim.z;

    sm100_moe_build_active_table(desc, M, meta, tid);
    const uint32_t n_active = meta.n_active;
    if (n_active == 0u) return;

    const uint32_t tiles_f        = (desc.ffn_dim + kMoeBM - 1u) / kMoeBM;
    const uint32_t total_p1_tiles = n_active * tiles_f;
    Sm100MoeWorkSlot* wslot       = &g_sm100_moe_gu_slots[sm100_moe_work_slot_idx(desc)];

    // Steal first tile BEFORE allocating TMEM so excess CTAs exit TMEM-free!
    if (tid == 0u) {
        meta.stolen_tile = sm100_moe_atom_add_relaxed_gpu(&wslot->p1_next, 1u);
    }
    __syncthreads();
    const uint32_t first_tile = meta.stolen_tile;

    if (first_tile < total_p1_tiles) {
        Sm100MoePipeState st;
        sm100_moe_init_tmem_and_mbars(meta, st, warp);

        sm100_moe_exec_phase1_worksteal(
            desc, smem, meta, st, M, tiles_f, total_p1_tiles,
            &wslot->p1_next, nullptr, first_tile, tid, warp, lane);

        sm100_moe_wait_all_mma(meta, st);
        __syncthreads();
        if (warp == 0u) {
            tcgen05_dealloc_cta1(st.tmem_base, kMoeTmemCols);
        }
    }

    // Last exiting CTA cleanly resets work-stealing slot for CUDA Graph replay
    __syncthreads();
    if (tid == 0u) {
        const uint32_t finished = sm100_moe_atom_add_acq_rel_gpu(&wslot->cta_done, 1u) + 1u;
        if (finished == total_ctas) {
            sm100_moe_st_release_gpu(&wslot->p1_next, 0u);
            sm100_moe_st_release_gpu(&wslot->cta_done, 0u);
        }
    }
#else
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
    const uint32_t n_sub32 = desc.hidden_dim >> 5;

    float g_acc[OFLO_MAILBOX_MAX_BATCH] = {};
    float u_acc[OFLO_MAILBOX_MAX_BATCH] = {};
    for (uint32_t ksub = sub_lane; ksub < n_sub32; ksub += 8u) {
        float wg[32], wu[32];
        load_dequant_sub32(gate_ptr, f_row, ksub, desc.hidden_dim, desc.gate_up_quant, desc.weight_layout, wg);
        load_dequant_sub32(up_ptr,   f_row, ksub, desc.hidden_dim, desc.gate_up_quant, desc.weight_layout, wu);
        const uint32_t k_off = ksub * 32u;
        for (uint32_t t = 0u; t < M; ++t) {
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
    for (uint32_t t = 0u; t < M; ++t) {
        if ((tmask & (1u << t)) == 0u) continue;
        float g = sm100_moe_group8_sum(g_acc[t]);
        float u = sm100_moe_group8_sum(u_acc[t]);
        if (sub_lane == 0u) {
            float silu_g = g / (1.0f + expf(-g));
            mid_all[(static_cast<size_t>(h) * M + t) * desc.ffn_dim + f_row] = silu_g * u;
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 2. Datacenter Blackwell Persistent TMA + TMEM Grouped Down-Projection
//    Strict Canonical Ascending `expert_id` FP32 Accumulation!
//    Compatible with both existing `dispatch.rs` grid `(ceil(hidden/16), 1)`
//    and persistent `(num_sms, 1)` grids via dynamic tile work-stealing!
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void oflo_moe_grouped_down_canonical_sm100(OfloMoeExpertDesc desc) {
    const uint32_t M = min(desc.batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    if (M == 0u || desc.hidden_dim == 0u) return;

#if OFLO_HAS_SM100A_TCGEN05
    __shared__ Sm100MoeSmemBuffers smem;
    __shared__ Sm100MoeSmemMeta    meta;
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t total_ctas = gridDim.x * gridDim.y * gridDim.z;

    sm100_moe_build_active_table(desc, M, meta, tid);
    if (meta.n_active == 0u || desc.ffn_dim == 0u) {
        sm100_moe_zero_output_gridstride(desc, M, tid);
        return;
    }

    const uint32_t tiles_d = (desc.hidden_dim + kMoeBM - 1u) / kMoeBM;
    Sm100MoeWorkSlot* wslot = &g_sm100_moe_dn_slots[sm100_moe_work_slot_idx(desc)];

    if (tid == 0u) {
        meta.stolen_tile = sm100_moe_atom_add_relaxed_gpu(&wslot->p2_next, 1u);
    }
    __syncthreads();
    const uint32_t first_tile = meta.stolen_tile;

    if (first_tile < tiles_d) {
        Sm100MoePipeState st;
        sm100_moe_init_tmem_and_mbars(meta, st, warp);

        sm100_moe_exec_phase2_worksteal(
            desc, smem, meta, st, M, tiles_d, &wslot->p2_next, first_tile, tid, warp, lane);

        sm100_moe_wait_all_mma(meta, st);
        __syncthreads();
        if (warp == 0u) {
            tcgen05_dealloc_cta1(st.tmem_base, kMoeTmemCols);
        }
    }

    __syncthreads();
    if (tid == 0u) {
        const uint32_t finished = sm100_moe_atom_add_acq_rel_gpu(&wslot->cta_done, 1u) + 1u;
        if (finished == total_ctas) {
            sm100_moe_st_release_gpu(&wslot->p2_next, 0u);
            sm100_moe_st_release_gpu(&wslot->cta_done, 0u);
        }
    }
#else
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

    const uint32_t n_sub32 = desc.ffn_dim >> 5;
    const uint32_t* slot_ids    = reinterpret_cast<const uint32_t*>(desc.hit_slot_ids_ptr);
    const uint32_t* token_masks = reinterpret_cast<const uint32_t*>(desc.hit_token_masks_ptr);
    const float*    hit_weights = reinterpret_cast<const float*>(desc.hit_weights_ptr);
    const float*    mid_all     = reinterpret_cast<const float*>(desc.scratch_mid_ptr);
    float*          out_all     = reinterpret_cast<float*>(desc.out_ptr);

    float final_out[OFLO_MAILBOX_MAX_BATCH] = {};
    for (uint32_t h = 0u; h < hit_count; ++h) {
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
            for (uint32_t t = 0u; t < M; ++t) {
                if ((tmask & (1u << t)) == 0u) continue;
                const float* mt = mid_all + (static_cast<size_t>(h) * M + t) * desc.ffn_dim + k_off;
                float a = e_acc[t];
                #pragma unroll
                for (int j = 0; j < 32; ++j) a = fmaf(wd[j], mt[j], a);
                e_acc[t] = a;
            }
        }
        for (uint32_t t = 0u; t < M; ++t) {
            if ((tmask & (1u << t)) == 0u) continue;
            float expert_dot = sm100_moe_group8_sum(e_acc[t]);
            if (sub_lane == 0u) {
                final_out[t] = fmaf(hit_weights[h * OFLO_MAILBOX_MAX_BATCH + t], expert_dot, final_out[t]);
            }
        }
    }
    if (sub_lane == 0u) {
        for (uint32_t t = 0u; t < M; ++t) {
            out_all[static_cast<size_t>(t) * desc.hidden_dim + d_row] = final_out[t];
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 3. Datacenter Blackwell Unified Single-Launch Persistent Grouped MoE Kernel
//    (`oflo_moe_grouped_sm100`):
//    Executes BOTH Phase 1 (fused `gate + up + SiLU` across active routed experts)
//    AND Phase 2 (`down` projection with strict canonical ascending `expert_id`
//    FP32 accumulation) in ONE persistent CTA launch with dynamic tile work-stealing,
//    deadlock-free tile-completion handoff, single TMEM allocation lifetime,
//    double-buffered TMEM accumulators, 1D TMA `cp.async.bulk`, and CUDA Graph safety!
//    Recommended grid: `(num_sms, 1, 1)` (or any grid >= 1), block: `(128, 1, 1)`.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void oflo_moe_grouped_sm100(OfloMoeExpertDesc desc) {
    const uint32_t M = min(desc.batch_tokens, OFLO_MAILBOX_MAX_BATCH);
    if (M == 0u || desc.hidden_dim == 0u) return;

#if OFLO_HAS_SM100A_TCGEN05
    __shared__ Sm100MoeSmemBuffers smem;
    __shared__ Sm100MoeSmemMeta    meta;
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t total_ctas = gridDim.x * gridDim.y * gridDim.z;

    sm100_moe_build_active_table(desc, M, meta, tid);
    const uint32_t n_active = meta.n_active;
    if (n_active == 0u || desc.ffn_dim == 0u) {
        sm100_moe_zero_output_gridstride(desc, M, tid);
        return;
    }

    const uint32_t tiles_f        = (desc.ffn_dim + kMoeBM - 1u) / kMoeBM;
    const uint32_t tiles_d        = (desc.hidden_dim + kMoeBM - 1u) / kMoeBM;
    const uint32_t total_p1_tiles = n_active * tiles_f;
    Sm100MoeWorkSlot* wslot       = &g_sm100_moe_fused_slots[sm100_moe_work_slot_idx(desc)];

    bool has_tmem = false;
    Sm100MoePipeState st = {};

    // Phase 1: Dynamic work-stealing Fused Gate + Up + SiLU
    if (tid == 0u) {
        meta.stolen_tile = sm100_moe_atom_add_relaxed_gpu(&wslot->p1_next, 1u);
    }
    __syncthreads();
    const uint32_t first_p1 = meta.stolen_tile;

    if (first_p1 < total_p1_tiles) {
        sm100_moe_init_tmem_and_mbars(meta, st, warp);
        has_tmem = true;

        sm100_moe_exec_phase1_worksteal(
            desc, smem, meta, st, M, tiles_f, total_p1_tiles,
            &wslot->p1_next, &wslot->p1_done, first_p1, tid, warp, lane);

        sm100_moe_wait_all_mma(meta, st);
    }

    // Deadlock-free tile-completion handoff: waits on completed Phase 1 tiles (NEVER on unscheduled CTAs!)
    if (tid == 0u) {
        while (sm100_moe_ld_acquire_gpu(&wslot->p1_done) < total_p1_tiles) {
            nanosleep_u32(32u);
        }
    }
    __syncthreads();

    // Phase 2: Dynamic work-stealing Down Projection + Canonical Ascending expert_id FP32 Accumulation
    if (tid == 0u) {
        meta.stolen_tile = sm100_moe_atom_add_relaxed_gpu(&wslot->p2_next, 1u);
    }
    __syncthreads();
    const uint32_t first_p2 = meta.stolen_tile;

    if (first_p2 < tiles_d) {
        if (!has_tmem) {
            sm100_moe_init_tmem_and_mbars(meta, st, warp);
            has_tmem = true;
        }
        sm100_moe_exec_phase2_worksteal(
            desc, smem, meta, st, M, tiles_d, &wslot->p2_next, first_p2, tid, warp, lane);

        sm100_moe_wait_all_mma(meta, st);
    }

    if (has_tmem) {
        __syncthreads();
        if (warp == 0u) {
            tcgen05_dealloc_cta1(st.tmem_base, kMoeTmemCols);
        }
    }

    // Last exiting CTA cleanly resets all 4 counters for zero-overhead CUDA Graph replay
    __syncthreads();
    if (tid == 0u) {
        const uint32_t finished = sm100_moe_atom_add_acq_rel_gpu(&wslot->cta_done, 1u) + 1u;
        if (finished == total_ctas) {
            sm100_moe_st_release_gpu(&wslot->p1_next, 0u);
            sm100_moe_st_release_gpu(&wslot->p1_done, 0u);
            sm100_moe_st_release_gpu(&wslot->p2_next, 0u);
            sm100_moe_st_release_gpu(&wslot->cta_done, 0u);
        }
    }
#else
    (void)desc;
#endif
}
