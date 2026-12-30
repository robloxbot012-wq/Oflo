// Oflo v8 Datacenter Blackwell sm_100a / sm_103a Paged FlashAttention (Prefill + Split-KV Decode)
//
// Dedicated datacenter Blackwell track matching sm_120 ABI bit-for-bit across all 4 KV dtypes.

#define OFLO_ENABLE_SM100_TCGEN05 1

#include "../../include/oflo_abi.h"
#include "../../include/blackwell_ptx.cuh"
#include "../../include/oflo_tile128.cuh"

#include <math.h>
#include <stdint.h>

using namespace oflo::ptx;
using namespace oflo::tile128;

namespace {

__device__ __forceinline__ float sm100_load_kv_f32(
    const void* pool, size_t elem_off, const uint16_t* scales, size_t head_slot, uint8_t kv_dtype) {
    switch (kv_dtype) {
        case OFLO_KV_FP16: return fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(pool)[elem_off]);
        case OFLO_KV_BF16: return bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(pool)[elem_off]);
        case OFLO_KV_FP8_E4M3: {
            float sc = (scales != nullptr) ? fp16_bits_to_f32(scales[head_slot]) : 1.0f;
            return fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(pool)[elem_off]) * sc;
        }
        case OFLO_KV_Q8_0: {
            float sc = (scales != nullptr) ? fp16_bits_to_f32(scales[head_slot]) : 1.0f;
            return static_cast<float>(reinterpret_cast<const int8_t*>(pool)[elem_off]) * sc;
        }
        default: return 0.0f;
    }
}

__device__ __forceinline__ float sm100_cta_sum_256(float val) {
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) s_w[wid] = val;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < nwarps) ? s_w[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    __shared__ float tot;
    if (threadIdx.x == 0) tot = val;
    __syncthreads();
    return tot;
}

} // namespace

extern "C" __global__ void oflo_flash_attn_prefill_sm100(OfloFlashAttnDesc desc) {
    const uint32_t qi = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t d  = threadIdx.x;
    if (qi >= desc.q_len || h >= desc.n_head || d >= desc.head_dim) return;

    const uint32_t kv_h = h / (desc.n_head / desc.n_kv);
    const size_t q_off  = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + d;
    const float q_val   = desc.q_is_fp16
        ? fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(desc.q_ptr)[q_off])
        : reinterpret_cast<const float*>(desc.q_ptr)[q_off];

    const uint32_t kv_end = desc.causal ? min(desc.kv_len, desc.start_pos + qi + 1u) : desc.kv_len;
    const uint32_t kv_beg = (desc.sliding_window > 0u && kv_end > desc.sliding_window)
        ? (kv_end - desc.sliding_window) : 0u;

    const void* k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void* v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    float m_run = -1e30f, l_run = 0.0f, o_acc = 0.0f;
    for (uint32_t pos = kv_beg; pos < kv_end; ++pos) {
        const uint32_t ppage = ptable[pos / desc.page_tokens];
        const size_t head_slot =
            (static_cast<size_t>(ppage) * desc.page_tokens + (pos % desc.page_tokens)) * desc.n_kv + kv_h;
        const size_t elem_off = head_slot * desc.head_dim + d;
        float k_val = sm100_load_kv_f32(k_pool, elem_off, k_sc, head_slot, desc.kv_dtype);
        float qk = sm100_cta_sum_256(q_val * k_val) * desc.scale;
        if (desc.logit_softcap > 0.0f) qk = tanhf(qk / desc.logit_softcap) * desc.logit_softcap;

        float m_new = fmaxf(m_run, qk);
        float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        float p = expf(qk - m_new);
        l_run = alpha * l_run + p;
        m_run = m_new;
        float v_val = sm100_load_kv_f32(v_pool, elem_off, v_sc, head_slot, desc.kv_dtype);
        o_acc = fmaf(alpha, o_acc, p * v_val);
    }

    reinterpret_cast<float*>(desc.out_ptr)[q_off] = (l_run > 0.0f) ? (o_acc / l_run) : 0.0f;
}

extern "C" __global__ void oflo_flash_attn_decode_splitkv_sm100(OfloFlashAttnDesc desc) {
    const uint32_t sp = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t qi = blockIdx.z;
    const uint32_t d  = threadIdx.x;
    if (sp >= desc.n_splits || h >= desc.n_head || qi >= desc.q_len || d >= desc.head_dim) return;

    const uint32_t kv_h = h / (desc.n_head / desc.n_kv);
    const size_t q_off  = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + d;
    const float q_val   = desc.q_is_fp16
        ? fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(desc.q_ptr)[q_off])
        : reinterpret_cast<const float*>(desc.q_ptr)[q_off];

    const uint32_t kv_end = desc.causal ? min(desc.kv_len, desc.start_pos + qi + 1u) : desc.kv_len;
    const uint32_t kv_min = (desc.sliding_window > 0u && kv_end > desc.sliding_window)
        ? (kv_end - desc.sliding_window) : 0u;
    const uint32_t total_span = (kv_end > kv_min) ? (kv_end - kv_min) : 0u;
    const uint32_t per_split  = (total_span + desc.n_splits - 1u) / desc.n_splits;
    const uint32_t sp_beg     = kv_min + sp * per_split;
    const uint32_t sp_end     = min(kv_end, sp_beg + per_split);

    const void* k_pool = reinterpret_cast<const void*>(desc.k_cache_ptr);
    const void* v_pool = reinterpret_cast<const void*>(desc.v_cache_ptr);
    const uint16_t* k_sc = reinterpret_cast<const uint16_t*>(desc.k_scales_ptr);
    const uint16_t* v_sc = reinterpret_cast<const uint16_t*>(desc.v_scales_ptr);
    const uint32_t* ptable = reinterpret_cast<const uint32_t*>(desc.page_table_ptr);

    float m_run = -1e30f, l_run = 0.0f, o_acc = 0.0f;
    for (uint32_t pos = sp_beg; pos < sp_end; ++pos) {
        const uint32_t ppage = ptable[pos / desc.page_tokens];
        const size_t head_slot =
            (static_cast<size_t>(ppage) * desc.page_tokens + (pos % desc.page_tokens)) * desc.n_kv + kv_h;
        const size_t elem_off = head_slot * desc.head_dim + d;
        float k_val = sm100_load_kv_f32(k_pool, elem_off, k_sc, head_slot, desc.kv_dtype);
        float qk = sm100_cta_sum_256(q_val * k_val) * desc.scale;
        if (desc.logit_softcap > 0.0f) qk = tanhf(qk / desc.logit_softcap) * desc.logit_softcap;

        float m_new = fmaxf(m_run, qk);
        float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        float p = expf(qk - m_new);
        l_run = alpha * l_run + p;
        m_run = m_new;
        float v_val = sm100_load_kv_f32(v_pool, elem_off, v_sc, head_slot, desc.kv_dtype);
        o_acc = fmaf(alpha, o_acc, p * v_val);
    }

    const size_t p_idx = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits + sp;
    reinterpret_cast<float*>(desc.split_partial_o_ptr)[p_idx * desc.head_dim + d] =
        (l_run > 0.0f) ? (o_acc / l_run) : 0.0f;
    if (d == 0u) {
        float* lse = reinterpret_cast<float*>(desc.split_partial_lse_ptr);
        lse[p_idx * 2u + 0u] = m_run;
        lse[p_idx * 2u + 1u] = l_run;
    }
}

extern "C" __global__ void oflo_flash_attn_splitkv_reduce_sm100(OfloFlashAttnDesc desc) {
    const uint32_t qi = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t d  = threadIdx.x;
    if (qi >= desc.q_len || h >= desc.n_head || d >= desc.head_dim) return;

    const float* part_o   = reinterpret_cast<const float*>(desc.split_partial_o_ptr);
    const float* part_lse = reinterpret_cast<const float*>(desc.split_partial_lse_ptr);
    const size_t base_sp  = (static_cast<size_t>(qi) * desc.n_head + h) * desc.n_splits;

    float m_global = -1e30f;
    for (uint32_t sp = 0; sp < desc.n_splits; ++sp) {
        if (part_lse[(base_sp + sp) * 2u + 1u] > 0.0f) {
            m_global = fmaxf(m_global, part_lse[(base_sp + sp) * 2u + 0u]);
        }
    }

    float l_sum = 0.0f, o_sum = 0.0f;
    for (uint32_t sp = 0; sp < desc.n_splits; ++sp) {
        float m_sp = part_lse[(base_sp + sp) * 2u + 0u];
        float l_sp = part_lse[(base_sp + sp) * 2u + 1u];
        if (l_sp > 0.0f) {
            float w = l_sp * expf(m_sp - m_global);
            l_sum += w;
            o_sum = fmaf(w, part_o[(base_sp + sp) * desc.head_dim + d], o_sum);
        }
    }

    const size_t out_off = (static_cast<size_t>(qi) * desc.n_head + h) * desc.head_dim + d;
    reinterpret_cast<float*>(desc.out_ptr)[out_off] = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
}
