cmake_minimum_required(VERSION 3.24)
project(oflo_cuda_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

message(STATUS "Oflo v8 CUDA Kernel Build: NVCC ${CMAKE_CUDA_COMPILER_VERSION} (${CMAKE_CUDA_COMPILER})")

# Detect CUDA >= 12.9 to cleanly gate sm_103a (B300) and sm_121a (DGX Spark GB10)
set(OFLO_HAS_CUDA_12_9 OFF)
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
    set(OFLO_HAS_CUDA_12_9 ON)
    message(STATUS "CUDA >= 12.9 detected: enabling sm_103a and sm_121a targets")
endif()

set(OFLO_FATBIN_DIR "${CMAKE_BINARY_DIR}/fatbins")
file(MAKE_DIRECTORY "${OFLO_FATBIN_DIR}/common")
file(MAKE_DIRECTORY "${OFLO_FATBIN_DIR}/sm120")
file(MAKE_DIRECTORY "${OFLO_FATBIN_DIR}/sm100")
file(MAKE_DIRECTORY "${OFLO_FATBIN_DIR}/sm8x")

set(OFLO_COMMON_NVCC_FLAGS
    -std=c++20
    -O3
    --use_fast_math
    --expt-relaxed-constexpr
    --extended-lambda
    -I"${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(MSVC)
    list(APPEND OFLO_COMMON_NVCC_FLAGS -Xcompiler=/utf-8)
endif()

# Track-specific -gencode lists preserving Dual-Track Blackwell Purity:
# - common: sm_86, sm_89, sm_100a, sm_120a, compute_120 PTX (+ sm_103a/sm_121a on CUDA >= 12.9)
# - sm120:  sm_120a, compute_120 PTX (+ sm_121a on CUDA >= 12.9) — ZERO tcgen05/TMEM!
# - sm100:  sm_100a (+ sm_103a on CUDA >= 12.9) — dedicated tcgen05 + TMEM + TMA!
# - sm8x:   sm_86, sm_89 — Ampere/Ada heterogeneous LAN cluster fallback!

set(GENCODE_COMMON
    -gencode arch=compute_86,code=sm_86
    -gencode arch=compute_89,code=sm_89
    -gencode arch=compute_100a,code=sm_100a
    -gencode arch=compute_120a,code=sm_120a
    -gencode arch=compute_120,code=compute_120
)
set(GENCODE_SM120
    -gencode arch=compute_120a,code=sm_120a
    -gencode arch=compute_120,code=compute_120
)
set(GENCODE_SM100
    -gencode arch=compute_100a,code=sm_100a
)
set(GENCODE_SM8X
    -gencode arch=compute_86,code=sm_86
    -gencode arch=compute_89,code=sm_89
)

if(OFLO_HAS_CUDA_12_9)
    list(APPEND GENCODE_COMMON
        -gencode arch=compute_103a,code=sm_103a
        -gencode arch=compute_121a,code=sm_121a
    )
    list(APPEND GENCODE_SM120
        -gencode arch=compute_121a,code=sm_121a
    )
    list(APPEND GENCODE_SM100
        -gencode arch=compute_103a,code=sm_103a
    )
endif()

set(OFLO_HEADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/oflo_abi.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/blackwell_ptx.cuh"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/oflo_tile128.cuh"
)

set(OFLO_ALL_FATBINS "")

function(oflo_add_fatbin TRACK SRC_REL GENCODE_LIST)
    get_filename_component(STEM "${SRC_REL}" NAME_WE)
    set(SRC_ABS "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_REL}")
    set(OUT_FATBIN "${OFLO_FATBIN_DIR}/${TRACK}/${STEM}.fatbin")

    add_custom_command(
        OUTPUT "${OUT_FATBIN}"
        COMMAND "${CMAKE_CUDA_COMPILER}"
            ${OFLO_COMMON_NVCC_FLAGS}
            ${${GENCODE_LIST}}
            --fatbin
            "${SRC_ABS}"
            -o "${OUT_FATBIN}"
        DEPENDS "${SRC_ABS}" ${OFLO_HEADERS}
        COMMENT "Building [${TRACK}] ${STEM}.fatbin"
        VERBATIM
    )
    set(OFLO_ALL_FATBINS "${OFLO_ALL_FATBINS};${OUT_FATBIN}" PARENT_SCOPE)
endfunction()

# Common kernels (7)
oflo_add_fatbin(common kernels/common/norms_rope_hc.cu      GENCODE_COMMON)
oflo_add_fatbin(common kernels/common/deltanet_ssm.cu       GENCODE_COMMON)
oflo_add_fatbin(common kernels/common/moe_router_mailbox.cu GENCODE_COMMON)
oflo_add_fatbin(common kernels/common/mailbox_epilogue.cu   GENCODE_COMMON)
oflo_add_fatbin(common kernels/common/ple_engram_inject.cu  GENCODE_COMMON)
oflo_add_fatbin(common kernels/common/util_dequant_common.cu GENCODE_COMMON)
oflo_add_fatbin(common kernels/common/mla_head_proj.cu      GENCODE_COMMON)

# Consumer/Workstation Blackwell sm_120a / sm_121a kernels (8) — ZERO tcgen05/TMEM!
oflo_add_fatbin(sm120 kernels/sm120/gemv_repack_sm120.cu    GENCODE_SM120)
oflo_add_fatbin(sm120 kernels/sm120/gemm_mma_sm120.cu       GENCODE_SM120)
oflo_add_fatbin(sm120 kernels/sm120/dequant_iq_sm120.cu     GENCODE_SM120)
oflo_add_fatbin(sm120 kernels/sm120/moe_grouped_sm120.cu    GENCODE_SM120)
oflo_add_fatbin(sm120 kernels/sm120/moe_overlap_sched.cu    GENCODE_SM120)
oflo_add_fatbin(sm120 kernels/sm120/flash_attn_sm120.cu     GENCODE_SM120)
oflo_add_fatbin(sm120 kernels/sm120/mla_csa2_sm120.cu       GENCODE_SM120)
oflo_add_fatbin(sm120 kernels/sm120/l2_persist_sm120.cu     GENCODE_SM120)

# Datacenter Blackwell sm_100a / sm_103a kernels (3) — tcgen05 + TMEM + TMA
oflo_add_fatbin(sm100 kernels/sm100/gemm_tcgen05_sm100.cu   GENCODE_SM100)
oflo_add_fatbin(sm100 kernels/sm100/moe_grouped_sm100.cu    GENCODE_SM100)
oflo_add_fatbin(sm100 kernels/sm100/flash_attn_sm100.cu     GENCODE_SM100)

# Ampere / Ada sm_86 / sm_89 LAN cluster fallback kernels (4)
oflo_add_fatbin(sm8x  kernels/sm8x/gemv_gemm_sm8x.cu        GENCODE_SM8X)
oflo_add_fatbin(sm8x  kernels/sm8x/moe_grouped_sm8x.cu      GENCODE_SM8X)
oflo_add_fatbin(sm8x  kernels/sm8x/flash_attn_sm8x.cu       GENCODE_SM8X)
oflo_add_fatbin(sm8x  kernels/sm8x/mla_csa2_sm8x.cu         GENCODE_SM8X)

add_custom_target(oflo_kernels ALL DEPENDS ${OFLO_ALL_FATBINS})
