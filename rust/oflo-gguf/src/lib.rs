//! `oflo-gguf`: Zero-copy multi-shard GGUF v2/v3 ingest, exact 18-quant reference
//! dequantization (`0 ULP` oracle for `oflo-bw` `OfloTile128` verification), fast BPE/SPM
//! tokenizer with streaming UTF-8 detokenizer, and chat template formatting.
//!
//! Strictly acyclic: depends ONLY on `oflo-tensor`.

pub mod chat_template;
pub mod header;
pub mod quant;
pub mod ref_dequant;
pub mod shards;
pub mod tokenizer;
pub mod warm_index;

pub use chat_template::{
    extract_bos_eos_tokens, format_chat_prompt, format_chat_prompt_from_header,
    format_chat_prompt_with_options, format_chat_prompt_with_template, render_jinja_chat_template,
    ChatMessage, ChatTemplateEvalOptions, ChatTemplateKind, FormattedPrompt, DEFAULT_JINJA_FUEL,
    DEFAULT_JINJA_RECURSION_LIMIT,
};
pub use header::{
    arch_metadata_prefixes, GgufHeader, GgufModelMeta, GgufTensorInfo, GgufValue, GgufValueType,
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC,
};
pub use quant::{
    bf16_to_f32, calc_tensor_byte_len, e8m0_to_f32_half, f16_to_f32, f32_to_bf16, f32_to_f16,
    f32_to_fp8_e4m3, fp8_e4m3_to_f32, ggml_type_to_extended_quant, ggml_type_to_quant,
    ExtendedQuantFormat, FP8_E4M3_TO_F32_LUT, GGML_TYPE_Q8_1, GGML_TYPE_Q8_K, GGML_TYPE_TQ1_0,
    GGML_TYPE_TQ2_0, IQ4NL_KVALUES, MXFP4_KVALUES,
};
pub use ref_dequant::{
    dequant_matrix_extended, dequant_matrix_raw_gguf, dequant_matrix_raw_gguf_type,
    dequant_q8_1_block, dequant_q8_k_block, dequant_row_extended, dequant_row_raw_gguf,
    dequant_row_raw_gguf_type, dequant_tq1_0_block, dequant_tq2_0_block, quantize_q8_1_block,
    quantize_q8_k_block, quantize_tq1_0_block, quantize_tq2_0_block,
};
pub use shards::{
    inspect_shard_set_completeness, validate_shard_descriptors, GgufModel, ShardDescriptor,
    ShardFileInfo, ShardSetCompleteness, ShardTensorEntry, OFLO_ERR_CORRUPT_GGUF,
    OFLO_ERR_INCOMPLETE_SHARDS,
};
pub use tokenizer::{GgufTokenizer, StreamingUtf8Detokenizer, TokenizerModelKind};
pub use warm_index::{
    crc32c, resolve_default_warm_index_dir, sidecar_path as warm_index_sidecar_path,
    DiscoveredShard as WarmDiscoveredShard, WarmIndex, WarmIndexHeader, WarmIndexLoadOutcome,
    WarmIndexMissReason, WarmTensorEntry, WarmTokenizerState, WARM_INDEX_HEADER_BYTES,
    WARM_INDEX_MAGIC, WARM_INDEX_SCHEMA_VERSION,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid GGUF magic (expected 'GGUF', got {0:#010x})")]
    InvalidMagic(u32),
    #[error("unsupported GGUF version {0} (supported: 2, 3)")]
    UnsupportedVersion(u32),
    #[error("unknown GGUF value type tag {0}")]
    UnknownValueType(u32),
    #[error("invalid UTF-8 string in GGUF metadata or tensor name: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),
    #[error("unsupported or unknown GGML quant type {0}")]
    UnsupportedQuantType(u32),
    #[error("tensor '{0}' not found in GGUF model")]
    TensorNotFound(String),
    #[error("no GGUF files found at path '{0}'")]
    NoShardsFound(String),
    #[error("invalid shape or buffer length: {0}")]
    InvalidShape(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
}
