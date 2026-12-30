#pragma once

// Oflo v8 Dual-Track Blackwell PTX Intrinsics & Forward-Compat Guards
//
// Architectural Purity Invariants:
// 1. Consumer/Workstation Blackwell (sm_120a / sm_121a):
//    - Uses mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X
//      ONLY for native MXFP4, guarded by OFLO_HAS_SM120A_MXFP4 so virtual compute_120
//      PTX compilation succeeds without emitting sm_120a-only instructions.
//    - ZERO tcgen05 or TMEM instructions are ever exposed unless OFLO_ENABLE_SM100_TCGEN05
//      is explicitly defined (exclusively by cuda/kernels/sm100/*.cu).
// 2. Datacenter Blackwell (sm_100a / sm_103a):
//    - Dedicated tcgen05.mma + TMEM + TMA helpers under OFLO_ENABLE_SM100_TCGEN05 && OFLO_HAS_SM100A_TCGEN05.
// 3. Cached Mailbox System-Scope Memory Ordering:
//    - st.release.sys.global.u64 / ld.acquire.sys.global.u64 for coherent PCIe signaling
//      with cached CU_MEMHOSTALLOC_DEVICEMAP host memory polled by Zen 5 _mm_pause().

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Feature-Test Architecture Guards
// ---------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && (                                          \
    (__CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)) ||    \
    (__CUDA_ARCH__ == 1210 && defined(__CUDA_ARCH_FEAT_SM121_ALL))       \
)
#define OFLO_HAS_SM120A_MXFP4 1
#else
#define OFLO_HAS_SM120A_MXFP4 0
#endif

#if defined(__CUDA_ARCH__) && (                                          \
    (__CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)) ||    \
    (__CUDA_ARCH__ == 1030 && defined(__CUDA_ARCH_FEAT_SM103_ALL))       \
)
#define OFLO_HAS_SM100A_TCGEN05 1
#else
#define OFLO_HAS_SM100A_TCGEN05 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define OFLO_HAS_FP8_MMA 1
#else
#define OFLO_HAS_FP8_MMA 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define OFLO_HAS_BF16_MMA 1
#else
#define OFLO_HAS_BF16_MMA 0
#endif

namespace oflo::ptx {

// ---------------------------------------------------------------------------
// System-Scope Coherent Mailbox Atomics (GPU <-> Ryzen 9800X3D Cached RAM)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void st_release_sys_u64(uint64_t* addr, uint64_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(addr) = val;
#endif
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* addr) {
    uint64_t val;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
#else
    val = *reinterpret_cast<const volatile uint64_t*>(addr);
    __threadfence_system();
#endif
    return val;
}

__device__ __forceinline__ void nanosleep_u32(uint32_t ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#else
    (void)ns;
#endif
}

// ---------------------------------------------------------------------------
// Vectorized 128-bit Coalesced Loads (LDG.E.128) & Async Shared Copy
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint4 ldg_cs_u128(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint4 ldg_nc_u128(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
    );
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
    );
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}

// ---------------------------------------------------------------------------
// Warp Reductions & Byte Permute (PRMT)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

// ---------------------------------------------------------------------------
// SM80+ Warp-Synchronous BF16 & FP16 Tensor Core MMA (sm_86/sm_89/sm_120/compute_120)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if OFLO_HAS_BF16_MMA
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if OFLO_HAS_BF16_MMA
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// ---------------------------------------------------------------------------
// SM89+ / SM120a FP8 E4M3 Tensor Core MMA (m16n8k32)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if OFLO_HAS_FP8_MMA
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// ---------------------------------------------------------------------------
// SM120a / SM121a Native Block-Scaled MXFP4 MMA (UE8M0 + E2M1, scale_vec::2X)
// Strictly guarded on OFLO_HAS_SM120A_MXFP4 so compute_120 PTX stays valid.
// ---------------------------------------------------------------------------

#if OFLO_HAS_SM120A_MXFP4
template <uint16_t ByteIdA, uint16_t ThreadIdA, uint16_t ByteIdB, uint16_t ThreadIdB>
__device__ __forceinline__ void mma_m16n8k64_mxfp4_ue8m0_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t scale_a, uint32_t scale_b) {
    uint16_t ba = ByteIdA;
    uint16_t ta = ThreadIdA;
    uint16_t bb = ByteIdB;
    uint16_t tb = ThreadIdB;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X"
        ".f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "%14, {%15, %16}, "
        "%17, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(scale_a), "h"(ba), "h"(ta),
          "r"(scale_b), "h"(bb), "h"(tb)
    );
}
#endif // OFLO_HAS_SM120A_MXFP4

// ---------------------------------------------------------------------------
// SM100a / SM103a Datacenter Blackwell ONLY (tcgen05 + TMEM + TMA)
// NEVER visible to sm_120 / sm_121 / sm_8x / common translation units!
// ---------------------------------------------------------------------------

#if defined(OFLO_ENABLE_SM100_TCGEN05) && OFLO_HAS_SM100A_TCGEN05

__device__ __forceinline__ void tcgen05_alloc_cta1(uint32_t* smem_tmem_addr, uint32_t num_cols) {
    uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_tmem_addr));
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        :: "r"(smem_ptr), "r"(num_cols)
    );
}

__device__ __forceinline__ void tcgen05_dealloc_cta1(uint32_t tmem_addr, uint32_t num_cols) {
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
        :: "r"(tmem_addr), "r"(num_cols)
    );
}

__device__ __forceinline__ void tcgen05_relinquish_alloc_permit_cta1() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::);
}

__device__ __forceinline__ void tcgen05_fence_after_thread_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::);
}

__device__ __forceinline__ void tcgen05_fence_before_thread_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::);
}

__device__ __forceinline__ void tcgen05_wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::);
}

__device__ __forceinline__ void tcgen05_mma_cta1_f16(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t enable_input_d) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.u32 p, %4, 0;\n"
        "  tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n"
        "}\n"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_input_d)
    );
}

__device__ __forceinline__ void tcgen05_commit_mbar(uint64_t* smem_mbar) {
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_mbar));
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
        :: "r"(mbar_addr)
    );
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x4(
    uint32_t tmem_addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(tmem_addr)
    );
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const void* tma_desc, uint64_t* smem_mbar, int32_t crd0, int32_t crd1) {
    uint32_t dst_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(dst_addr), "l"(tma_desc), "r"(mbar_addr), "r"(crd0), "r"(crd1)
        : "memory"
    );
}

#endif // OFLO_ENABLE_SM100_TCGEN05 && OFLO_HAS_SM100A_TCGEN05

} // namespace oflo::ptx
