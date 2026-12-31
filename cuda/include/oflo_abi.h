#pragma once

// Oflo v8 Clean-Slate Blackwell Inference Engine — Frozen C/C++20 Kernel ABI
// Mirrored byte-for-byte in rust/oflo-cuda/src/abi.rs.
// Zero dependency on cudart, cublas, llama.cpp, or ggml headers.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Architecture & Quantization Enums (exact discriminants from oflo-tensor)
// ---------------------------------------------------------------------------

typedef enum OfloArchFamily {
    OFLO_ARCH_CPU_AVX2       = 5,
    OFLO_ARCH_CPU_AVX512     = 10,
    OFLO_ARCH_AMPERE_SM86    = 86,
    OFLO_ARCH_ADA_SM89       = 89,
    OFLO_ARCH_BLACKWELL_SM100 = 100,
    OFLO_ARCH_BLACKWELL_SM103 = 103,
    OFLO_ARCH_BLACKWELL_SM120 = 120,
    OFLO_ARCH_BLACKWELL_SM121 = 121
} OfloArchFamily;

typedef enum OfloQuantFormat {
    OFLO_QUANT_F32      = 0,
    OFLO_QUANT_F16      = 1,
    OFLO_QUANT_Q4_0     = 2,
    OFLO_QUANT_Q4_1     = 3,
    OFLO_QUANT_Q5_0     = 6,
    OFLO_QUANT_Q5_1     = 7,
    OFLO_QUANT_Q8_0     = 8,
    OFLO_QUANT_Q2_K     = 10,
    OFLO_QUANT_Q3_K     = 11,
    OFLO_QUANT_Q4_K     = 12,
    OFLO_QUANT_Q5_K     = 13,
    OFLO_QUANT_Q6_K     = 14,
    OFLO_QUANT_IQ2_XXS  = 16,
    OFLO_QUANT_IQ2_XS   = 17,
    OFLO_QUANT_IQ3_XXS  = 18,
    OFLO_QUANT_IQ1_S    = 19,
    OFLO_QUANT_IQ4_NL   = 20,
    OFLO_QUANT_IQ3_S    = 21,
    OFLO_QUANT_IQ2_S    = 22,
    OFLO_QUANT_IQ4_XS   = 23,
    OFLO_QUANT_IQ1_M    = 29,
    OFLO_QUANT_BF16     = 30,
    OFLO_QUANT_MXFP4    = 39,
    OFLO_QUANT_NVFP4    = 40,
    OFLO_QUANT_FP8_E4M3 = 43
} OfloQuantFormat;

typedef enum OfloWeightLayout {
    OFLO_LAYOUT_RAW_GGUF       = 0, // Standard row-major GGUF blocks / dense tensors
    OFLO_LAYOUT_TILE128_SOA    = 1, // Single-copy 32-row 64B/128B-aligned SoA OfloTile128
    OFLO_LAYOUT_SM120_MXF4_MMA = 2, // Native sm_120a mma.sync m16n8k64 UE8M0+E2M1 tiles
    OFLO_LAYOUT_SM100_TCGEN05  = 3  // Datacenter sm_100a 128B swizzled TMA boxes
} OfloWeightLayout;

typedef enum OfloActivationDtype {
    OFLO_ACT_F32      = 0,
    OFLO_ACT_F16      = 1,
    OFLO_ACT_BF16     = 2,
    OFLO_ACT_FP8_E4M3 = 3
} OfloActivationDtype;

typedef enum OfloKvDtype {
    OFLO_KV_FP16     = 0,
    OFLO_KV_BF16     = 1,
    OFLO_KV_FP8_E4M3 = 2,
    OFLO_KV_Q8_0     = 3
} OfloKvDtype;

typedef enum OfloRoPeMode {
    OFLO_ROPE_NEOX   = 0, // Half-split (i, i + d/2)
    OFLO_ROPE_NORMAL = 1, // Interleaved pairs (2i, 2i+1)
    OFLO_ROPE_MROPE  = 2, // Qwen3/Qwen4 partial/multi-section M-RoPE
    OFLO_ROPE_YARN   = 3  // DeepSeek YaRN frequency scaling
} OfloRoPeMode;

// ---------------------------------------------------------------------------
// OfloTile128 Constants (32 rows per SoA tile, 0.0% byte bloat vs GGUF)
// ---------------------------------------------------------------------------

#define OFLO_TILE_ROWS             32u
#define OFLO_TILE_K_256            256u
#define OFLO_TILE_K_128            128u

#define OFLO_TILE128_BYTES_Q2_K    2688u  // 32 * 84
#define OFLO_TILE128_BYTES_Q3_K    3520u  // 32 * 110
#define OFLO_TILE128_BYTES_Q4_K    4608u  // 32 * 144
#define OFLO_TILE128_BYTES_Q5_K    5632u  // 32 * 176
#define OFLO_TILE128_BYTES_Q6_K    6720u  // 32 * 210
#define OFLO_TILE128_BYTES_IQ4_XS  4352u  // 32 * 136
#define OFLO_TILE128_BYTES_IQ3_S   3520u  // 32 * 110
#define OFLO_TILE128_BYTES_IQ3_XXS 3136u  // 32 * 98
#define OFLO_TILE128_BYTES_IQ2_XXS 2112u  // 32 * 66
#define OFLO_TILE128_BYTES_IQ2_XS  2368u  // 32 * 74
#define OFLO_TILE128_BYTES_IQ2_S   2624u  // 32 * 82
#define OFLO_TILE128_BYTES_IQ1_S   1600u  // 32 * 50
#define OFLO_TILE128_BYTES_IQ1_M   1792u  // 32 * 56
#define OFLO_TILE128_BYTES_Q4_0    2304u  // 32 * 4 * 18 (K=128)
#define OFLO_TILE128_BYTES_Q4_1    2560u  // 32 * 4 * 20 (K=128)
#define OFLO_TILE128_BYTES_Q5_0    2816u  // 32 * 4 * 22 (K=128)
#define OFLO_TILE128_BYTES_Q5_1    3072u  // 32 * 4 * 24 (K=128)
#define OFLO_TILE128_BYTES_Q8_0    4352u  // 32 * 4 * 34 (K=128)
#define OFLO_TILE128_BYTES_IQ4_NL  2304u  // 32 * 4 * 18 (K=128)
#define OFLO_TILE128_BYTES_MXFP4   2176u  // 32 * 4 * 17 (K=128)
#define OFLO_TILE128_BYTES_NVFP4   2304u  // 32 * 2 * 36 (K=128)

// ---------------------------------------------------------------------------
// Cached Zero-Copy Bidirectional CUDA Mailbox (2944 bytes, 64B aligned)
// MUST be allocated with cached CU_MEMHOSTALLOC_DEVICEMAP (0x02) ONLY.
// NEVER use CU_MEMHOSTALLOC_WRITECOMBINED — Ryzen 9800X3D polls req_seq!
// ---------------------------------------------------------------------------

#define OFLO_MAILBOX_MAX_MISSES   64u
#define OFLO_MAILBOX_MAX_BATCH    8u
#define OFLO_CACHE_MISS_SENTINEL  0xFFFFFFFFu

#if defined(__cplusplus)
#define OFLO_ALIGN(n) alignas(n)
#elif defined(_MSC_VER)
#define OFLO_ALIGN(n) __declspec(align(n))
#else
#define OFLO_ALIGN(n) __attribute__((aligned(n)))
#endif

typedef struct OFLO_ALIGN(64) CudaMailboxControlBlock {
    // Cache line 0 (offsets 0..63): GPU -> Host header
    // GPU writes all fields below first, executes __threadfence_system(),
    // then publishes req_seq via st.release.sys.global.u64.
    uint64_t req_seq;
    uint32_t layer_idx;
    uint32_t batch_tokens;
    uint32_t hidden_dim;
    uint32_t miss_count;
    uint32_t shutdown_flag;
    uint32_t _pad0;
    uint64_t activation_pinned_dev_ptr;
    uint64_t _pad1[3];

    // Cache lines 1..40 (offsets 64..2623): Deduplicated batch-union cold expert request
    uint32_t miss_expert_ids[OFLO_MAILBOX_MAX_MISSES];
    uint32_t miss_token_masks[OFLO_MAILBOX_MAX_MISSES];
    float    miss_router_weights[OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH];

    // Cache line 41 (offsets 2624..2687): Host -> GPU completion header
    // Host populates dma_loaded_mask, cpu_computed_mask, staged_vram_slots,
    // and cpu_partial_out_dev_ptr, then stores ack_seq with Ordering::Release.
    // GPU spins with ld.acquire.sys.global.u64 until ack_seq == req_seq.
    uint64_t ack_seq;
    uint64_t dma_loaded_mask;
    uint64_t cpu_computed_mask;
    uint64_t cpu_partial_out_dev_ptr;
    uint64_t _pad2[4];

    // Cache lines 42..45 (offsets 2688..2943): Target VRAM slots for DMA-staged misses
    uint32_t staged_vram_slots[OFLO_MAILBOX_MAX_MISSES];
} CudaMailboxControlBlock;

// ---------------------------------------------------------------------------
// Kernel Launch Descriptor Structs (POD, CUDA Graph parameter-update friendly)
// ---------------------------------------------------------------------------

typedef struct OfloGemvDesc {
    uint64_t weight_ptr;
    uint64_t x_ptr;
    uint64_t y_ptr;
    uint32_t rows;          // N (output dimension)
    uint32_t cols;          // K (input dimension)
    uint16_t quant_format;  // OfloQuantFormat
    uint8_t  weight_layout; // OfloWeightLayout
    uint8_t  x_dtype;       // OfloActivationDtype
    uint8_t  y_dtype;       // OfloActivationDtype
    uint8_t  accumulate;    // 0 = overwrite y, 1 = add into y
    uint16_t _pad;
    float    scale;         // Optional output scale (default 1.0f)
    uint32_t _pad2;
} OfloGemvDesc;

typedef struct OfloGemmDesc {
    uint64_t weight_ptr;    // [N, K] quantized or dense
    uint64_t a_ptr;         // [M, K] activations
    uint64_t c_ptr;         // [M, N] outputs
    uint32_t m;             // Batch / prompt tokens
    uint32_t n;             // Output features
    uint32_t k;             // Reduction dimension
    uint16_t quant_format;  // OfloQuantFormat
    uint8_t  weight_layout; // OfloWeightLayout
    uint8_t  a_dtype;       // OfloActivationDtype
    uint8_t  c_dtype;       // OfloActivationDtype
    uint8_t  accumulate;    // 0 = C = alpha * A*W^T, 1 = C = alpha * A*W^T + beta * C
    uint16_t _pad;
    float    alpha;
    float    beta;
} OfloGemmDesc;

typedef struct OfloMoeExpertDesc {
    uint64_t gate_up_down_base_ptr; // Base pointer to contiguous [gate, up, down] expert slab (or slot pool)
    uint64_t expert_slot_stride;    // Byte stride between VRAM cache slots
    uint64_t gate_offset;           // Byte offset of gate inside slab (0)
    uint64_t up_offset;             // Byte offset of up inside slab
    uint64_t down_offset;           // Byte offset of down inside slab
    uint64_t x_ptr;                 // [M, hidden_dim] FP32 input activations
    uint64_t out_ptr;               // [M, hidden_dim] FP32 output accumulator
    uint64_t hit_expert_ids_ptr;    // [hit_count] uint32_t ascending expert_id (canonical order!)
    uint64_t hit_slot_ids_ptr;      // [hit_count] uint32_t VRAM slot index per hit expert
    uint64_t hit_token_masks_ptr;   // [hit_count] uint32_t bitmask of tokens selecting expert
    uint64_t hit_weights_ptr;       // [hit_count * OFLO_MAILBOX_MAX_BATCH] float router probs
    uint64_t hit_count_ptr;         // Device ptr to uint32_t hit count (for CUDA Graph indirection)
    uint64_t scratch_mid_ptr;       // [M * max_hits, ffn_dim] FP32 intermediate SwiGLU buffer
    uint32_t batch_tokens;          // M
    uint32_t hidden_dim;            // d_model
    uint32_t ffn_dim;               // expert intermediate size
    uint32_t max_hits;              // Upper bound on hits (<= 64)
    uint16_t gate_up_quant;         // OfloQuantFormat for gate & up
    uint16_t down_quant;            // OfloQuantFormat for down (Qwen4 uses IQ3_S gate/up, IQ4_XS down!)
    uint8_t  weight_layout;         // OfloWeightLayout
    uint8_t  _pad[3];
} OfloMoeExpertDesc;

typedef struct OfloFlashAttnDesc {
    uint64_t q_ptr;          // [batch_q, n_head, head_dim] FP32 or FP16
    uint64_t k_cache_ptr;    // Paged K pool [num_pages, page_tokens, n_kv, head_dim]
    uint64_t v_cache_ptr;    // Paged V pool [num_pages, page_tokens, n_kv, head_dim]
    uint64_t k_scales_ptr;   // Optional per-head/page FP16 scales for FP8/Q8_0 KV
    uint64_t v_scales_ptr;
    uint64_t page_table_ptr; // [max_pages] uint32_t physical page IDs
    uint64_t out_ptr;        // [batch_q, n_head, head_dim] FP32
    uint64_t split_partial_o_ptr; // Split-KV partial outputs [n_splits, n_head, head_dim]
    uint64_t split_partial_lse_ptr; // Split-KV partial (m, l) [n_splits, n_head, 2]
    uint32_t q_len;          // 1 for decode, chunk_len for prefill
    uint32_t kv_len;         // Total KV sequence length including q_len
    uint32_t start_pos;      // Causal start position of q[0]
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t head_dim;       // Up to 256 (Qwen4 head_dim=256, n_kv=2)
    uint32_t page_tokens;    // 16
    uint32_t n_splits;       // Split-KV count for decode
    uint32_t sliding_window; // 0 = disabled
    float    scale;          // 1.0f / sqrtf(head_dim)
    float    logit_softcap;  // 0.0f = disabled
    uint8_t  kv_dtype;       // OfloKvDtype
    uint8_t  q_is_fp16;
    uint8_t  causal;         // 1 = causal mask
    uint8_t  _pad;
} OfloFlashAttnDesc;

typedef struct OfloDeltaNetDesc {
    uint64_t q_ptr;          // [seq_len, group_count, state_size] FP32
    uint64_t k_ptr;          // [seq_len, group_count, state_size] FP32
    uint64_t v_ptr;          // [seq_len, group_count, value_dim] FP32
    uint64_t beta_ptr;       // [seq_len, group_count] FP32 (write gate, sigmoid applied or pre-applied)
    uint64_t decay_ptr;      // [seq_len, group_count] FP32 (log-decay g <= 0, exp(g) in (0, 1])
    uint64_t state_ptr;      // [group_count, state_size, value_dim] FP32 recurrent matrix S (in/out)
    uint64_t out_ptr;        // [seq_len, group_count, value_dim] FP32
    uint32_t seq_len;        // 1 for decode, >1 for WY chunked prefill (chunk C=64)
    uint32_t group_count;    // e.g. 16 in Qwen4
    uint32_t state_size;     // e.g. 128 in Qwen4 (key dim per head)
    uint32_t value_dim;      // e.g. 128 in Qwen4 (value dim per head)
    uint32_t chunk_size;     // 64 for WY chunked prefill
    uint32_t apply_l2_norm;  // 1 = L2-normalize q & k per head before recurrence
    float    eps;
    uint32_t _pad;
} OfloDeltaNetDesc;

// Orthogonal RoPE v2 descriptor (pairing x offset x inverse x scaling).
typedef struct OfloRopeV2Params {
    uint32_t pairing;          // 0=None (NoPE), 1=Normal (2i,2i+1), 2=NeoX (i,i+d/2)
    uint32_t rope_dim;         // Rotary dimension count (even; e.g. 64 or 128)
    uint32_t rope_offset;      // Starting dim offset within head (e.g. 448 for DeepSeek-V4.1)
    uint32_t is_inverse;       // 0=forward, 1=inverse (attn_derope)
    uint32_t scaling_kind;     // 0=None, 1=Linear, 2=Llama3Ntk, 3=Yarn
    uint32_t orig_ctx;         // Original context length (YaRN / Llama3 NTK)
    float    freq_base;        // RoPE base theta (e.g. 10000.0f, 500000.0f, 1e6f)
    float    factor;           // Scaling factor (e.g. 8.0f for Llama3.1, 40.0f for DeepSeek YaRN)
    float    beta_fast;        // YaRN beta_fast (e.g. 32.0f)
    float    beta_slow;        // YaRN beta_slow (e.g. 1.0f)
    float    ext_factor;       // YaRN extrapolation mix factor (0.0f = off, 1.0f = full)
    float    attn_factor;      // YaRN attention magnitude scale (<= 0 -> 1.0f)
    float    low_freq_factor;  // Llama-3 smooth NTK low_freq_factor (e.g. 1.0f)
    float    high_freq_factor; // Llama-3 smooth NTK high_freq_factor (e.g. 4.0f)
    float    nope_temp_scale;  // Llama-4 NoPE attention scale slope (0.0f = off)
    float    nope_floor_scale; // Llama-4 NoPE floor denominator (e.g. 8192.0f)
} OfloRopeV2Params;

// Quantized 3D MLA head projection descriptor (W_UK absorb Q & W_UV expand V, 0 B FP32 expansion).
typedef struct OfloMlaHeadProjDesc {
    uint64_t weight_ptr;               // 3D quantized weight [n_head, w_rows, w_cols]
    uint64_t head_weight_stride_bytes; // Byte stride between heads (0 = auto)
    uint64_t in_ptr;                   // [batch_tokens, n_head, in_dim] FP32
    uint64_t out_ptr;                  // [batch_tokens, n_head, out_dim] FP32
    uint32_t batch_tokens;
    uint32_t n_head;
    uint32_t in_dim;                   // qk_nope_dim (absorb) or kv_lora_rank (expand)
    uint32_t out_dim;                  // kv_lora_rank (absorb) or v_head_dim (expand)
    uint16_t quant_format;             // OfloQuantFormat (all 25 types)
    uint8_t  weight_layout;            // OfloWeightLayout (RawGguf or Tile128Soa)
    uint8_t  weight_transposed;        // 0: W=[out_dim, in_dim] (y=Wx); 1: W=[in_dim, out_dim] (y=W^Tx)
    float    scale;                    // Output multiplier (default 1.0f)
    uint32_t _pad;
} OfloMlaHeadProjDesc;

#ifdef __cplusplus
static_assert(sizeof(CudaMailboxControlBlock) == 2944, "CudaMailboxControlBlock size mismatch");
static_assert(offsetof(CudaMailboxControlBlock, req_seq) == 0, "req_seq offset mismatch");
static_assert(offsetof(CudaMailboxControlBlock, miss_expert_ids) == 64, "miss_expert_ids offset mismatch");
static_assert(offsetof(CudaMailboxControlBlock, ack_seq) == 2624, "ack_seq offset mismatch");
static_assert(offsetof(CudaMailboxControlBlock, staged_vram_slots) == 2688, "staged_vram_slots offset mismatch");
static_assert(sizeof(OfloRopeV2Params) == 64, "OfloRopeV2Params size mismatch");
static_assert(sizeof(OfloMlaHeadProjDesc) == 64, "OfloMlaHeadProjDesc size mismatch");
} // extern "C"
#endif
