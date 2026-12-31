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
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub expert_ffn_length: u32,
    pub shared_ffn_length: u32,
    pub nextn_predict_layers: u32,
    pub full_attention_interval: u32,
    pub ssm_inner_size: u32,
    pub ssm_state_size: u32,
    pub ssm_conv_kernel: u32,
    pub ssm_group_count: u32,
    pub hyper_connection_count: u32,
    pub kv_lora_rank: u32,
    pub q_lora_rank: u32,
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

    /// Extracts standard architecture hyperparameters (supports `qwen4exp`, `qwen3*`,
    /// `deepseek*`, `llama`, `glm*`, `mixtral`).
    pub fn model_meta(&self) -> GgufModelMeta {
        let arch = self
            .get_str("general.architecture")
            .unwrap_or("")
            .to_string();
        let k = |suffix: &str| format!("{arch}.{suffix}");

        GgufModelMeta {
            architecture: arch.clone(),
            name: self.get_str("general.name").map(ToString::to_string),
            file_type: self.get_u32("general.file_type"),
            block_count: self.get_u32(&k("block_count")).unwrap_or(0),
            embedding_length: self.get_u32(&k("embedding_length")).unwrap_or(0),
            context_length: self.get_u32(&k("context_length")).unwrap_or(0),
            head_count: self.get_u32(&k("attention.head_count")).unwrap_or(0),
            head_count_kv: self.get_u32(&k("attention.head_count_kv")).unwrap_or(0),
            key_length: self.get_u32(&k("attention.key_length")).unwrap_or(0),
            value_length: self.get_u32(&k("attention.value_length")).unwrap_or(0),
            expert_count: self.get_u32(&k("expert_count")).unwrap_or(0),
            expert_used_count: self.get_u32(&k("expert_used_count")).unwrap_or(0),
            expert_ffn_length: self.get_u32(&k("expert_feed_forward_length")).unwrap_or(0),
            shared_ffn_length: self
                .get_u32(&k("expert_shared_feed_forward_length"))
                .unwrap_or(0),
            nextn_predict_layers: self.get_u32(&k("nextn_predict_layers")).unwrap_or(0),
            full_attention_interval: self.get_u32(&k("full_attention_interval")).unwrap_or(0),
            ssm_inner_size: self.get_u32(&k("ssm.inner_size")).unwrap_or(0),
            ssm_state_size: self.get_u32(&k("ssm.state_size")).unwrap_or(0),
            ssm_conv_kernel: self.get_u32(&k("ssm.conv_kernel")).unwrap_or(0),
            ssm_group_count: self.get_u32(&k("ssm.group_count")).unwrap_or(0),
            hyper_connection_count: self.get_u32(&k("hyper_connection.count")).unwrap_or(0),
            kv_lora_rank: self.get_u32(&k("attention.kv_lora_rank")).unwrap_or(0),
            q_lora_rank: self.get_u32(&k("attention.q_lora_rank")).unwrap_or(0),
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
}
