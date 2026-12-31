//! Zero-copy streaming GGUF v2/v3 binary header, metadata KV table, and tensor directory parser.

use crate::quant::calc_tensor_byte_len;
use crate::GgufError;
use oflo_tensor::QuantFormat;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

/// Little-endian `"GGUF"` magic (`0x46554747`).
pub const GGUF_MAGIC: u32 = 0x4655_4747;
/// Default GGUF tensor payload alignment in bytes when `general.alignment` is omitted.
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
/// Hard safety caps preventing OOM/capacity-overflow panics on corrupt or untrusted GGUF files.
pub const MAX_GGUF_TENSOR_COUNT: u64 = 1_000_000;
pub const MAX_GGUF_KV_COUNT: u64 = 1_000_000;
pub const MAX_GGUF_DIMS: u32 = 16;
pub const MAX_GGUF_STRING_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_GGUF_ARRAY_ELEMS: u64 = 16_777_216;
pub const MAX_GGUF_ARRAY_DEPTH: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    pub fn from_u32(v: u32) -> Result<Self, GgufError> {
        match v {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            other => Err(GgufError::UnknownValueType(other)),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint8(v) => Some(v as u64),
            Self::Uint16(v) => Some(v as u64),
            Self::Uint32(v) => Some(v as u64),
            Self::Uint64(v) => Some(v),
            Self::Int32(v) if v >= 0 => Some(v as u64),
            Self::Int64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int8(v) => Some(v as i64),
            Self::Int16(v) => Some(v as i64),
            Self::Int32(v) => Some(v as i64),
            Self::Int64(v) => Some(v),
            Self::Uint8(v) => Some(v as i64),
            Self::Uint16(v) => Some(v as i64),
            Self::Uint32(v) => Some(v as i64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::Float32(v) => Some(v),
            Self::Float64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Returns scalar `u64` value, or the maximum non-negative integer element when stored as a
    /// per-layer GGUF integer array (e.g., Nemotron `attention.head_count_kv` or
    /// `feed_forward_length`).
    pub fn as_u64_or_max(&self) -> Option<u64> {
        if let Some(v) = self.as_u64() {
            return Some(v);
        }
        let arr = self.as_array()?;
        arr.iter().filter_map(Self::as_u64).max()
    }

    /// Returns scalar `u32` value, or the maximum non-negative integer element of a per-layer
    /// GGUF integer array.
    pub fn as_u32_or_max(&self) -> Option<u32> {
        self.as_u64_or_max().and_then(|v| u32::try_from(v).ok())
    }
}

/// Returns ordered GGUF metadata key prefixes to probe for `general.architecture`.
///
/// Always checks the exact `arch` string first (and its ASCII lowercase form if distinct),
/// followed by canonical family fallbacks (for example, `deepseek41` resolves
/// `["deepseek41", "deepseek2", "deepseek"]`).
pub fn arch_metadata_prefixes(arch: &str) -> Vec<String> {
    let trimmed = arch.trim();
    let lower = trimmed.to_ascii_lowercase();
    let mut out = Vec::with_capacity(4);
    let mut push_unique = |s: &str| {
        if !s.is_empty() && !out.iter().any(|existing: &String| existing == s) {
            out.push(s.to_string());
        }
    };

    push_unique(trimmed);
    push_unique(&lower);

    if lower.starts_with("deepseek") || lower.contains("deepseek") {
        push_unique("deepseek2");
        push_unique("deepseek");
    } else if lower.starts_with("qwen4") {
        push_unique("qwen4exp");
        push_unique("qwen4");
    } else if lower.starts_with("qwen35")
        || lower.starts_with("qwen3_5")
        || lower.starts_with("qwen3.5")
        || lower.starts_with("qwen3-5")
        || lower.starts_with("qwen3next")
        || lower.starts_with("qwen3_next")
        || lower.starts_with("qwen3-next")
    {
        push_unique("qwen35");
        push_unique("qwen35moe");
        push_unique("qwen3");
    } else if lower.starts_with("qwen3") {
        if lower.contains("moe") {
            push_unique("qwen3moe");
        }
        push_unique("qwen3");
        push_unique("qwen2");
    } else if lower.starts_with("qwen2") {
        if lower.contains("moe") {
            push_unique("qwen2moe");
        }
        push_unique("qwen2");
    } else if lower.starts_with("qwen") {
        push_unique("qwen2");
        push_unique("qwen");
    } else if lower.starts_with("glm") || lower.starts_with("chatglm") {
        if lower.contains("moe")
            || lower.contains("45")
            || lower.contains("4_5")
            || lower.contains("4.5")
            || lower.contains("4-5")
        {
            push_unique("glm4moe");
        }
        push_unique("glm4");
        push_unique("chatglm");
    } else if lower.starts_with("llama4")
        || lower.starts_with("llama-4")
        || lower.starts_with("llama_4")
    {
        push_unique("llama4");
        push_unique("llama");
    } else if lower.starts_with("llama") {
        push_unique("llama");
    } else if lower.starts_with("mixtral") {
        push_unique("llama");
        push_unique("mixtral");
        push_unique("mistral");
    } else if lower.starts_with("mistral")
        || lower.starts_with("pixtral")
        || lower.starts_with("ministral")
        || lower.starts_with("codestral")
        || lower.starts_with("devstral")
    {
        push_unique("mistral3");
        push_unique("mistral");
        push_unique("llama");
    } else if lower.starts_with("muse") {
        push_unique("qwen3");
        push_unique("llama");
    } else if lower.starts_with("gemma") {
        push_unique("gemma3");
        push_unique("gemma2");
        push_unique("gemma");
    } else if lower.starts_with("phi") {
        push_unique("phi3");
        push_unique("phi2");
        push_unique("phi");
    } else if lower.starts_with("command") || lower.starts_with("cohere") {
        push_unique("command-r");
        push_unique("cohere2");
    } else if lower.starts_with("granite") {
        if lower.contains("moe") {
            push_unique("granitemoe");
        }
        push_unique("granite");
        push_unique("granitehybrid");
    } else if lower.starts_with("internlm") {
        push_unique("internlm2");
        push_unique("internlm");
    } else if lower == "yi"
        || lower.starts_with("yi-")
        || lower.starts_with("yi_")
        || (lower.starts_with("yi") && lower.as_bytes().get(2).is_some_and(u8::is_ascii_digit))
    {
        push_unique("llama");
        push_unique("yi");
    } else if lower.starts_with("olmo") {
        if lower.contains("moe") {
            push_unique("olmoe");
        }
        push_unique("olmo2");
        push_unique("olmo");
    } else if lower.starts_with("falcon") {
        push_unique("falcon");
        push_unique("falcon-h1");
    } else if lower.starts_with("starcoder") {
        push_unique("starcoder2");
        push_unique("starcoder");
    } else if lower.starts_with("baichuan") {
        push_unique("baichuan");
    } else if lower.starts_with("nemotron") {
        if lower.contains("moe") {
            push_unique("nemotron_h_moe");
        }
        push_unique("nemotron_h");
        push_unique("nemotron");
    } else if lower.starts_with("gpt_oss")
        || lower.starts_with("gpt-oss")
        || lower.starts_with("gptoss")
    {
        push_unique("gpt-oss");
        push_unique("gpt_oss");
    } else if lower.starts_with("minimax") {
        push_unique("minimax-m2");
        push_unique("minimax_m2");
        push_unique("minimax");
    } else if lower.starts_with("kimi") {
        push_unique("kimi-linear");
        push_unique("kimi");
        push_unique("deepseek2");
        push_unique("deepseek");
    }

    out
}

/// One tensor entry parsed from a GGUF shard header.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// Dimensions in GGUF order (`dims[0]` = innermost / columns, `dims[1]` = rows, `dims[2]` = experts).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub quant: Option<QuantFormat>,
    /// Offset relative to the start of the shard's tensor data section.
    pub relative_offset: u64,
    /// Absolute byte offset from the start of the GGUF shard file.
    pub file_offset: u64,
    /// Exact serialized byte length of this tensor payload.
    pub byte_len: u64,
}

/// Parsed metadata summary of an LLM architecture from GGUF KV fields.
#[derive(Debug, Clone, Default)]
pub struct GgufModelMeta {
    pub architecture: String,
    pub name: Option<String>,
    pub file_type: Option<u32>,
    pub block_count: u32,
    pub embedding_length: u32,
    pub context_length: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub key_length: u32,
    pub value_length: u32,
    pub key_length_mla: u32,
    pub value_length_mla: u32,
    pub feed_forward_length: u32,
    pub rope_dim: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub expert_ffn_length: u32,
    pub shared_ffn_length: u32,
    pub expert_shared_count: u32,
    pub leading_dense_block_count: u32,
    pub nextn_predict_layers: u32,
    pub full_attention_interval: u32,
    pub ssm_inner_size: u32,
    pub ssm_state_size: u32,
    pub ssm_conv_kernel: u32,
    pub ssm_group_count: u32,
    pub hyper_connection_count: u32,
    pub kv_lora_rank: u32,
    pub q_lora_rank: u32,
    pub rope_scaling_type: Option<String>,
    pub rope_scaling_factor: f32,
    pub rope_scaling_orig_ctx: u32,
    pub rope_scaling_yarn_beta_fast: f32,
    pub rope_scaling_yarn_beta_slow: f32,
    pub rope_scaling_yarn_ext_factor: f32,
    pub rope_scaling_yarn_attn_factor: f32,
    pub rope_scaling_yarn_log_multiplier: f32,
    pub expert_gating_func: u32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: Option<bool>,
    pub expert_group_count: u32,
    pub expert_group_used_count: u32,
    pub sliding_window: u32,
    pub attention_scale: f32,
    pub logit_scale: f32,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub eot_token_id: Option<u32>,
    pub add_bos_token: Option<bool>,
    pub add_space_prefix: Option<bool>,
    pub split_no: u16,
    pub split_count: u16,
}

/// Complete parsed header of a single GGUF v2/v3 shard (payload stays untouched on disk).
#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: FxHashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
}

impl GgufHeader {
    /// Parses a GGUF v2/v3 header from a file path without reading tensor payload bytes.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        Self::from_reader(&mut reader)
    }

    /// Parses a GGUF v2/v3 header from any seekable reader.
    pub fn from_reader<R: Read + Seek>(r: &mut R) -> Result<Self, GgufError> {
        let magic = read_u32(r)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }
        let version = read_u32(r)?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count_u64 = read_u64(r)?;
        if tensor_count_u64 > MAX_GGUF_TENSOR_COUNT {
            return Err(GgufError::InvalidShape(format!(
                "GGUF tensor_count {tensor_count_u64} exceeds safety cap {MAX_GGUF_TENSOR_COUNT}"
            )));
        }
        let tensor_count = tensor_count_u64 as usize;

        let kv_count_u64 = read_u64(r)?;
        if kv_count_u64 > MAX_GGUF_KV_COUNT {
            return Err(GgufError::InvalidShape(format!(
                "GGUF kv_count {kv_count_u64} exceeds safety cap {MAX_GGUF_KV_COUNT}"
            )));
        }
        let kv_count = kv_count_u64 as usize;

        let mut metadata =
            FxHashMap::with_capacity_and_hasher(kv_count.min(4096), Default::default());
        for _ in 0..kv_count {
            let key = read_string(r)?;
            let vtype = GgufValueType::from_u32(read_u32(r)?)?;
            let val = read_value(r, vtype, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .filter(|&a| a > 0 && a.is_power_of_two())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

        let mut raw_tensors = Vec::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = read_string(r)?;
            let n_dims_u32 = read_u32(r)?;
            if n_dims_u32 > MAX_GGUF_DIMS {
                return Err(GgufError::InvalidShape(format!(
                    "GGUF tensor '{name}' n_dims {n_dims_u32} exceeds safety cap {MAX_GGUF_DIMS}"
                )));
            }
            let n_dims = n_dims_u32 as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(r)?);
            }
            let ggml_type = read_u32(r)?;
            let relative_offset = read_u64(r)?;
            let byte_len = calc_tensor_byte_len(&dims, ggml_type)?;
            let quant = QuantFormat::from_ggml_type(ggml_type);
            raw_tensors.push((name, dims, ggml_type, quant, relative_offset, byte_len));
        }

        let pos = r.stream_position()?;
        let data_offset = align_up_u64_checked(pos, alignment).ok_or_else(|| {
            GgufError::InvalidShape(format!(
                "GGUF data_offset alignment overflow (pos={pos}, align={alignment})"
            ))
        })?;

        let mut tensors = Vec::with_capacity(raw_tensors.len());
        for (name, dims, ggml_type, quant, relative_offset, byte_len) in raw_tensors {
            let file_offset = data_offset.checked_add(relative_offset).ok_or_else(|| {
                GgufError::InvalidShape(format!(
                    "GGUF tensor '{name}' file_offset overflow (data_offset={data_offset}, rel={relative_offset})"
                ))
            })?;
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                quant,
                relative_offset,
                file_offset,
                byte_len,
            });
        }

        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(GgufValue::as_u32)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(GgufValue::as_bool)
    }

    /// Resolves `{prefix}.{suffix}` across [`arch_metadata_prefixes(arch)`], checking exact
    /// `{arch}.{suffix}` first before family fallbacks (e.g., `deepseek2.*`, `deepseek.*`).
    pub fn get_arch_value(&self, arch: &str, suffix: &str) -> Option<&GgufValue> {
        for pfx in arch_metadata_prefixes(arch) {
            if let Some(v) = self.metadata.get(&format!("{pfx}.{suffix}")) {
                return Some(v);
            }
        }
        None
    }

    pub fn get_arch_u32(&self, arch: &str, suffix: &str) -> Option<u32> {
        self.get_arch_value(arch, suffix).and_then(GgufValue::as_u32)
    }

    pub fn get_arch_u32_or_max(&self, arch: &str, suffix: &str) -> Option<u32> {
        self.get_arch_value(arch, suffix)
            .and_then(GgufValue::as_u32_or_max)
    }

    pub fn get_arch_u64(&self, arch: &str, suffix: &str) -> Option<u64> {
        self.get_arch_value(arch, suffix).and_then(GgufValue::as_u64)
    }

    pub fn get_arch_f32(&self, arch: &str, suffix: &str) -> Option<f32> {
        self.get_arch_value(arch, suffix).and_then(GgufValue::as_f32)
    }

    /// Returns `true` when this header carries the standard transformer geometry keys
    /// (`{arch}.block_count`, `{arch}.embedding_length`, `{arch}.attention.head_count` > 0).
    pub fn has_standard_arch_keys(&self, arch: &str) -> bool {
        self.get_arch_u32(arch, "block_count").unwrap_or(0) > 0
            && self.get_arch_u32(arch, "embedding_length").unwrap_or(0) > 0
            && self.get_arch_u32(arch, "attention.head_count").unwrap_or(0) > 0
    }

    /// Extracts architecture hyperparameters across all standard Hugging Face / Ollama GGUF
    /// families (`qwen*`, `deepseek*`, `llama*`, `glm*`, `gemma*`, `mistral*`, `mixtral*`,
    /// `phi*`, `command*`, `granite*`, `internlm*`, `yi*`, `olmo*`, `falcon*`, `starcoder*`,
    /// `baichuan*`, `nemotron*`, `gpt_oss*`, `minimax*`, `kimi*`, and arbitrary generic arches).
    ///
    /// Probes `{arch}.*` keys first, falling back to canonical family prefixes (e.g.
    /// `deepseek41.*` -> `deepseek2.*` -> `deepseek.*`) and MLA key aliases
    /// (`attention.key_length_mla`, `attention.value_length_mla`).
    pub fn model_meta(&self) -> GgufModelMeta {
        let arch = self
            .get_str("general.architecture")
            .unwrap_or("")
            .trim()
            .to_string();
        let prefixes = arch_metadata_prefixes(&arch);
        let get_first_u32 = |suffixes: &[&str]| -> Option<u32> {
            for pfx in &prefixes {
                for &suffix in suffixes {
                    if let Some(v) = self
                        .metadata
                        .get(&format!("{pfx}.{suffix}"))
                        .and_then(GgufValue::as_u32_or_max)
                    {
                        return Some(v);
                    }
                }
            }
            None
        };
        let get_u32 = |suffix: &str| -> Option<u32> {
            for pfx in &prefixes {
                if let Some(v) = self
                    .metadata
                    .get(&format!("{pfx}.{suffix}"))
                    .and_then(GgufValue::as_u32_or_max)
                {
                    return Some(v);
                }
            }
            None
        };

        let rope_dim = get_u32("rope.dimension_count").unwrap_or(0);
        let key_length_mla = get_u32("attention.key_length_mla").unwrap_or(0);
        let value_length_mla = get_u32("attention.value_length_mla").unwrap_or(0);
        let key_length = get_u32("attention.key_length")
            .filter(|&v| v > 0)
            .unwrap_or(key_length_mla);
        let value_length = get_u32("attention.value_length")
            .filter(|&v| v > 0)
            .unwrap_or(value_length_mla);
        let raw_kv_lora = get_u32("attention.kv_lora_rank").unwrap_or(0);
        let kv_lora_rank = if raw_kv_lora > 0 {
            raw_kv_lora
        } else if value_length_mla > 0 {
            value_length_mla
        } else if key_length_mla > 0 {
            if rope_dim > 0 && key_length_mla > rope_dim {
                key_length_mla - rope_dim
            } else if key_length_mla > 64 {
                key_length_mla - 64
            } else {
                key_length_mla
            }
        } else {
            0
        };

        let feed_forward_length = get_u32("feed_forward_length").unwrap_or(0);
        let expert_ffn_length = get_u32("expert_feed_forward_length").unwrap_or(0);
        let expert_shared_count = get_first_u32(&[
            "expert_shared_count",
            "shared_expert_count",
            "num_shared_experts",
        ])
        .unwrap_or(0);
        let shared_ffn_length = get_u32("expert_shared_feed_forward_length")
            .filter(|&v| v > 0)
            .unwrap_or_else(|| {
                if expert_shared_count > 0 {
                    let unit = if expert_ffn_length > 0 {
                        expert_ffn_length
                    } else {
                        feed_forward_length
                    };
                    expert_shared_count.saturating_mul(unit)
                } else {
                    0
                }
            });

        GgufModelMeta {
            architecture: arch.clone(),
            name: self.get_str("general.name").map(ToString::to_string),
            file_type: self.get_u32("general.file_type"),
            block_count: get_u32("block_count").unwrap_or(0),
            embedding_length: get_u32("embedding_length").unwrap_or(0),
            context_length: get_u32("context_length").unwrap_or(0),
            head_count: get_u32("attention.head_count").unwrap_or(0),
            head_count_kv: get_u32("attention.head_count_kv").unwrap_or(0),
            key_length,
            value_length,
            key_length_mla,
            value_length_mla,
            feed_forward_length,
            rope_dim,
            expert_count: get_u32("expert_count").unwrap_or(0),
            expert_used_count: get_u32("expert_used_count").unwrap_or(0),
            expert_ffn_length,
            shared_ffn_length,
            expert_shared_count,
            leading_dense_block_count: get_u32("leading_dense_block_count").unwrap_or(0),
            nextn_predict_layers: get_first_u32(&[
                "nextn_predict_layers",
                "num_nextn_predict_layers",
                "mtp_layers",
                "mtp_num_hidden_layers",
            ])
            .unwrap_or(0),
            full_attention_interval: get_u32("full_attention_interval").unwrap_or(0),
            ssm_inner_size: get_u32("ssm.inner_size").unwrap_or(0),
            ssm_state_size: get_u32("ssm.state_size").unwrap_or(0),
            ssm_conv_kernel: get_u32("ssm.conv_kernel").unwrap_or(0),
            ssm_group_count: get_u32("ssm.group_count").unwrap_or(0),
            hyper_connection_count: get_u32("hyper_connection.count").unwrap_or(0),
            kv_lora_rank,
            q_lora_rank: get_u32("attention.q_lora_rank").unwrap_or(0),
            rope_scaling_type: self
                .get_arch_value(&arch, "rope.scaling.type")
                .and_then(GgufValue::as_str)
                .map(ToString::to_string),
            rope_scaling_factor: self
                .get_arch_f32(&arch, "rope.scaling.factor")
                .unwrap_or(1.0),
            rope_scaling_orig_ctx: get_u32("rope.scaling.original_context_length").unwrap_or(0),
            rope_scaling_yarn_beta_fast: self
                .get_arch_f32(&arch, "rope.scaling.yarn_beta_fast")
                .unwrap_or(32.0),
            rope_scaling_yarn_beta_slow: self
                .get_arch_f32(&arch, "rope.scaling.yarn_beta_slow")
                .unwrap_or(1.0),
            rope_scaling_yarn_ext_factor: self
                .get_arch_f32(&arch, "rope.scaling.yarn_ext_factor")
                .unwrap_or(-1.0),
            rope_scaling_yarn_attn_factor: self
                .get_arch_f32(&arch, "rope.scaling.yarn_attn_factor")
                .or_else(|| self.get_arch_f32(&arch, "rope.scaling.attn_factor"))
                .unwrap_or(1.0),
            rope_scaling_yarn_log_multiplier: self
                .get_arch_f32(&arch, "rope.scaling.yarn_log_multiplier")
                .unwrap_or(0.0),
            expert_gating_func: get_u32("expert_gating_func").unwrap_or(0),
            expert_weights_scale: self
                .get_arch_f32(&arch, "expert_weights_scale")
                .unwrap_or(0.0),
            expert_weights_norm: self
                .get_arch_value(&arch, "expert_weights_norm")
                .and_then(GgufValue::as_bool),
            expert_group_count: get_u32("expert_group_count").unwrap_or(0),
            expert_group_used_count: get_u32("expert_group_used_count").unwrap_or(0),
            sliding_window: get_u32("attention.sliding_window").unwrap_or(0),
            attention_scale: self.get_arch_f32(&arch, "attention.scale").unwrap_or(0.0),
            logit_scale: self.get_arch_f32(&arch, "logit_scale").unwrap_or(0.0),
            attn_logit_softcap: self
                .get_arch_f32(&arch, "attn_logit_softcapping")
                .or_else(|| self.get_arch_f32(&arch, "attention.logit_softcap"))
                .unwrap_or(0.0),
            final_logit_softcap: self
                .get_arch_f32(&arch, "final_logit_softcapping")
                .or_else(|| self.get_arch_f32(&arch, "final_logit_softcap"))
                .unwrap_or(0.0),
            eot_token_id: self.get_u32("tokenizer.ggml.eot_token_id"),
            add_bos_token: self.get_bool("tokenizer.ggml.add_bos_token"),
            add_space_prefix: self.get_bool("tokenizer.ggml.add_space_prefix"),
            split_no: self.get_u32("split.no").unwrap_or(0) as u16,
            split_count: self.get_u32("split.count").unwrap_or(1) as u16,
        }
    }
}

#[inline]
fn align_up_u64_checked(val: u64, align: u64) -> Option<u64> {
    val.checked_add(align.checked_sub(1)?).map(|v| v & !(align - 1))
}

#[inline]
fn read_u8<R: Read>(r: &mut R) -> Result<u8, GgufError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

#[inline]
fn read_u16<R: Read>(r: &mut R) -> Result<u16, GgufError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

#[inline]
fn read_u32<R: Read>(r: &mut R) -> Result<u32, GgufError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_u64<R: Read>(r: &mut R) -> Result<u64, GgufError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String, GgufError> {
    let len_u64 = read_u64(r)?;
    if len_u64 > MAX_GGUF_STRING_BYTES {
        return Err(GgufError::InvalidShape(format!(
            "GGUF string length {len_u64} exceeds safety cap {MAX_GGUF_STRING_BYTES}"
        )));
    }
    let len = len_u64 as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8(buf)?)
}

fn read_value<R: Read>(r: &mut R, vtype: GgufValueType, depth: usize) -> Result<GgufValue, GgufError> {
    match vtype {
        GgufValueType::Uint8 => Ok(GgufValue::Uint8(read_u8(r)?)),
        GgufValueType::Int8 => Ok(GgufValue::Int8(read_u8(r)? as i8)),
        GgufValueType::Uint16 => Ok(GgufValue::Uint16(read_u16(r)?)),
        GgufValueType::Int16 => Ok(GgufValue::Int16(read_u16(r)? as i16)),
        GgufValueType::Uint32 => Ok(GgufValue::Uint32(read_u32(r)?)),
        GgufValueType::Int32 => Ok(GgufValue::Int32(read_u32(r)? as i32)),
        GgufValueType::Float32 => Ok(GgufValue::Float32(f32::from_bits(read_u32(r)?))),
        GgufValueType::Bool => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        GgufValueType::String => Ok(GgufValue::String(read_string(r)?)),
        GgufValueType::Uint64 => Ok(GgufValue::Uint64(read_u64(r)?)),
        GgufValueType::Int64 => Ok(GgufValue::Int64(read_u64(r)? as i64)),
        GgufValueType::Float64 => Ok(GgufValue::Float64(f64::from_bits(read_u64(r)?))),
        GgufValueType::Array => {
            if depth >= MAX_GGUF_ARRAY_DEPTH {
                return Err(GgufError::InvalidShape(format!(
                    "GGUF nested array depth exceeded safety cap {MAX_GGUF_ARRAY_DEPTH}"
                )));
            }
            let elem_type = GgufValueType::from_u32(read_u32(r)?)?;
            let count_u64 = read_u64(r)?;
            if count_u64 > MAX_GGUF_ARRAY_ELEMS {
                return Err(GgufError::InvalidShape(format!(
                    "GGUF array length {count_u64} exceeds safety cap {MAX_GGUF_ARRAY_ELEMS}"
                )));
            }
            let count = count_u64 as usize;
            let mut elems = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                elems.push(read_value(r, elem_type, depth + 1)?);
            }
            Ok(GgufValue::Array(elems))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn rejects_untrusted_gguf_header_oom_and_overflow_without_panicking() {
        // 1. Absurd tensor_count (> MAX_GGUF_TENSOR_COUNT)
        let mut bad_tensors = Vec::new();
        bad_tensors.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        bad_tensors.extend_from_slice(&3u32.to_le_bytes());
        bad_tensors.extend_from_slice(&u64::MAX.to_le_bytes());
        bad_tensors.extend_from_slice(&0u64.to_le_bytes());
        let err = GgufHeader::from_reader(&mut Cursor::new(&bad_tensors)).unwrap_err();
        assert!(matches!(err, GgufError::InvalidShape(_)));

        // 2. Absurd kv_count (> MAX_GGUF_KV_COUNT)
        let mut bad_kv = Vec::new();
        bad_kv.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        bad_kv.extend_from_slice(&3u32.to_le_bytes());
        bad_kv.extend_from_slice(&0u64.to_le_bytes());
        bad_kv.extend_from_slice(&(MAX_GGUF_KV_COUNT + 1).to_le_bytes());
        let err = GgufHeader::from_reader(&mut Cursor::new(&bad_kv)).unwrap_err();
        assert!(matches!(err, GgufError::InvalidShape(_)));

        // 3. Absurd string length (> MAX_GGUF_STRING_BYTES)
        let mut bad_str = Vec::new();
        bad_str.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        bad_str.extend_from_slice(&3u32.to_le_bytes());
        bad_str.extend_from_slice(&0u64.to_le_bytes());
        bad_str.extend_from_slice(&1u64.to_le_bytes());
        bad_str.extend_from_slice(&(MAX_GGUF_STRING_BYTES + 1).to_le_bytes());
        let err = GgufHeader::from_reader(&mut Cursor::new(&bad_str)).unwrap_err();
        assert!(matches!(err, GgufError::InvalidShape(_)));

        // 4. Absurd tensor n_dims (> MAX_GGUF_DIMS)
        let mut bad_dims = Vec::new();
        bad_dims.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        bad_dims.extend_from_slice(&3u32.to_le_bytes());
        bad_dims.extend_from_slice(&1u64.to_le_bytes());
        bad_dims.extend_from_slice(&0u64.to_le_bytes());
        bad_dims.extend_from_slice(&1u64.to_le_bytes()); // name len
        bad_dims.push(b'a');
        bad_dims.extend_from_slice(&(MAX_GGUF_DIMS + 1).to_le_bytes());
        let err = GgufHeader::from_reader(&mut Cursor::new(&bad_dims)).unwrap_err();
        assert!(matches!(err, GgufError::InvalidShape(_)));

        // 5. Tensor relative_offset overflow
        let mut bad_off = Vec::new();
        bad_off.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        bad_off.extend_from_slice(&3u32.to_le_bytes());
        bad_off.extend_from_slice(&1u64.to_le_bytes());
        bad_off.extend_from_slice(&0u64.to_le_bytes());
        bad_off.extend_from_slice(&1u64.to_le_bytes());
        bad_off.push(b't');
        bad_off.extend_from_slice(&1u32.to_le_bytes()); // n_dims = 1
        bad_off.extend_from_slice(&4u64.to_le_bytes()); // dims = [4]
        bad_off.extend_from_slice(&0u32.to_le_bytes()); // F32
        bad_off.extend_from_slice(&u64::MAX.to_le_bytes()); // relative_offset overflow
        let err = GgufHeader::from_reader(&mut Cursor::new(&bad_off)).unwrap_err();
        assert!(matches!(err, GgufError::InvalidShape(_)));
    }

    fn write_test_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        write_test_str(buf, key);
        buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        write_test_str(buf, val);
    }

    fn write_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        write_test_str(buf, key);
        buf.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn write_kv_u32_array(buf: &mut Vec<u8>, key: &str, vals: &[u32]) {
        write_test_str(buf, key);
        buf.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        buf.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn build_header_from_kvs(kv_count: u64, kv_payload: &[u8]) -> GgufHeader {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        buf.extend_from_slice(&kv_count.to_le_bytes());
        buf.extend_from_slice(kv_payload);
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        GgufHeader::from_reader(&mut Cursor::new(&buf)).expect("valid synthetic GGUF header")
    }

    #[test]
    fn deepseek41_metadata_resolves_native_keys_and_deepseek2_fallbacks() {
        assert_eq!(
            arch_metadata_prefixes("deepseek41"),
            vec!["deepseek41", "deepseek2", "deepseek"]
        );

        // Full native `deepseek41.*` keys (MLA + 384E MoE + shared expert + leading dense + MTP).
        let mut kvs = Vec::new();
        write_kv_str(&mut kvs, "general.architecture", "deepseek41");
        write_kv_str(&mut kvs, "general.name", "DeepSeek-V4.1-Flash-1214");
        write_kv_u32(&mut kvs, "deepseek41.block_count", 62);
        write_kv_u32(&mut kvs, "deepseek41.embedding_length", 7168);
        write_kv_u32(&mut kvs, "deepseek41.context_length", 163_840);
        write_kv_u32(&mut kvs, "deepseek41.feed_forward_length", 18_432);
        write_kv_u32(&mut kvs, "deepseek41.attention.head_count", 128);
        write_kv_u32(&mut kvs, "deepseek41.attention.head_count_kv", 128);
        write_kv_u32(&mut kvs, "deepseek41.attention.key_length", 192);
        write_kv_u32(&mut kvs, "deepseek41.attention.value_length", 128);
        write_kv_u32(&mut kvs, "deepseek41.attention.key_length_mla", 576);
        write_kv_u32(&mut kvs, "deepseek41.attention.value_length_mla", 512);
        write_kv_u32(&mut kvs, "deepseek41.attention.kv_lora_rank", 512);
        write_kv_u32(&mut kvs, "deepseek41.attention.q_lora_rank", 1536);
        write_kv_u32(&mut kvs, "deepseek41.rope.dimension_count", 64);
        write_kv_u32(&mut kvs, "deepseek41.expert_count", 384);
        write_kv_u32(&mut kvs, "deepseek41.expert_used_count", 8);
        write_kv_u32(&mut kvs, "deepseek41.expert_feed_forward_length", 2048);
        write_kv_u32(&mut kvs, "deepseek41.expert_shared_count", 1);
        write_kv_u32(&mut kvs, "deepseek41.leading_dense_block_count", 3);
        write_kv_u32(&mut kvs, "deepseek41.nextn_predict_layers", 1);

        let hdr = build_header_from_kvs(21, &kvs);
        assert!(hdr.has_standard_arch_keys("deepseek41"));
        let meta = hdr.model_meta();
        assert_eq!(meta.architecture, "deepseek41");
        assert_eq!(meta.block_count, 62);
        assert_eq!(meta.embedding_length, 7168);
        assert_eq!(meta.head_count, 128);
        assert_eq!(meta.head_count_kv, 128);
        assert_eq!(meta.key_length, 192);
        assert_eq!(meta.value_length, 128);
        assert_eq!(meta.key_length_mla, 576);
        assert_eq!(meta.value_length_mla, 512);
        assert_eq!(meta.kv_lora_rank, 512);
        assert_eq!(meta.q_lora_rank, 1536);
        assert_eq!(meta.rope_dim, 64);
        assert_eq!(meta.expert_count, 384);
        assert_eq!(meta.expert_used_count, 8);
        assert_eq!(meta.expert_ffn_length, 2048);
        assert_eq!(meta.expert_shared_count, 1);
        assert_eq!(meta.shared_ffn_length, 2048);
        assert_eq!(meta.leading_dense_block_count, 3);
        assert_eq!(meta.nextn_predict_layers, 1);

        // Mixed prefix test: `deepseek41.*` wins over `deepseek2.*`, while missing keys fall back
        // to `deepseek2.*` / `deepseek.*` and `kv_lora_rank` derives from `key_length_mla - rope_dim`.
        let mut fallback_kvs = Vec::new();
        write_kv_str(&mut fallback_kvs, "general.architecture", "deepseek41");
        write_kv_u32(&mut fallback_kvs, "deepseek41.block_count", 48);
        write_kv_u32(&mut fallback_kvs, "deepseek2.block_count", 61);
        write_kv_u32(&mut fallback_kvs, "deepseek2.embedding_length", 5120);
        write_kv_u32(&mut fallback_kvs, "deepseek.attention.head_count", 64);
        write_kv_u32(&mut fallback_kvs, "deepseek2.attention.key_length_mla", 576);
        write_kv_u32(&mut fallback_kvs, "deepseek2.rope.dimension_count", 64);
        write_kv_u32(&mut fallback_kvs, "deepseek2.expert_count", 256);
        write_kv_u32(&mut fallback_kvs, "deepseek2.leading_dense_block_count", 2);

        let fb_hdr = build_header_from_kvs(9, &fallback_kvs);
        let fb_meta = fb_hdr.model_meta();
        assert_eq!(fb_meta.block_count, 48, "native deepseek41.* must override deepseek2.*");
        assert_eq!(fb_meta.embedding_length, 5120);
        assert_eq!(fb_meta.head_count, 64);
        assert_eq!(fb_meta.key_length_mla, 576);
        assert_eq!(fb_meta.kv_lora_rank, 512);
        assert_eq!(fb_meta.expert_count, 256);
        assert_eq!(fb_meta.leading_dense_block_count, 2);
    }

    #[test]
    fn generic_unknown_gguf_headers_extract_dense_moe_and_array_metadata() {
        // Unknown dense HF arch with per-layer array `attention.head_count_kv`
        let mut dense_kvs = Vec::new();
        write_kv_str(&mut dense_kvs, "general.architecture", "custom_hf_dense_2027");
        write_kv_u32(&mut dense_kvs, "custom_hf_dense_2027.block_count", 24);
        write_kv_u32(&mut dense_kvs, "custom_hf_dense_2027.embedding_length", 3072);
        write_kv_u32(&mut dense_kvs, "custom_hf_dense_2027.attention.head_count", 24);
        write_kv_u32_array(
            &mut dense_kvs,
            "custom_hf_dense_2027.attention.head_count_kv",
            &[0, 8, 0, 8],
        );

        let dense_hdr = build_header_from_kvs(5, &dense_kvs);
        assert!(dense_hdr.has_standard_arch_keys("custom_hf_dense_2027"));
        let dense_meta = dense_hdr.model_meta();
        assert_eq!(dense_meta.architecture, "custom_hf_dense_2027");
        assert_eq!(dense_meta.block_count, 24);
        assert_eq!(dense_meta.embedding_length, 3072);
        assert_eq!(dense_meta.head_count, 24);
        assert_eq!(dense_meta.head_count_kv, 8);
        assert_eq!(dense_meta.expert_count, 0);
        assert_eq!(dense_meta.kv_lora_rank, 0);

        // Unknown MoE HF arch
        let mut moe_kvs = Vec::new();
        write_kv_str(&mut moe_kvs, "general.architecture", "mystery_moe_v9");
        write_kv_u32(&mut moe_kvs, "mystery_moe_v9.block_count", 32);
        write_kv_u32(&mut moe_kvs, "mystery_moe_v9.embedding_length", 4096);
        write_kv_u32(&mut moe_kvs, "mystery_moe_v9.attention.head_count", 32);
        write_kv_u32(&mut moe_kvs, "mystery_moe_v9.expert_count", 16);
        write_kv_u32(&mut moe_kvs, "mystery_moe_v9.expert_used_count", 2);
        let moe_hdr = build_header_from_kvs(6, &moe_kvs);
        assert!(moe_hdr.has_standard_arch_keys("mystery_moe_v9"));
        let moe_meta = moe_hdr.model_meta();
        assert_eq!(moe_meta.expert_count, 16);
        assert_eq!(moe_meta.expert_used_count, 2);

        // Incomplete unknown header (missing attention.head_count) -> has_standard_arch_keys == false
        let mut incomplete_kvs = Vec::new();
        write_kv_str(&mut incomplete_kvs, "general.architecture", "broken_arch");
        write_kv_u32(&mut incomplete_kvs, "broken_arch.block_count", 4);
        let inc_hdr = build_header_from_kvs(2, &incomplete_kvs);
        assert!(!inc_hdr.has_standard_arch_keys("broken_arch"));
    }
}
