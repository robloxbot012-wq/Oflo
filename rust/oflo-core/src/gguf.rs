use crate::models::{GgufHeaderInfo, ModelCapabilityFlags};
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

const TYPE_UINT8: u32 = 0;
const TYPE_INT8: u32 = 1;
const TYPE_UINT16: u32 = 2;
const TYPE_INT16: u32 = 3;
const TYPE_UINT32: u32 = 4;
const TYPE_INT32: u32 = 5;
const TYPE_FLOAT32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_UINT64: u32 = 10;
const TYPE_INT64: u32 = 11;
const TYPE_FLOAT64: u32 = 12;

/// Streaming GGUF v2/v3 header & tensor-name classifier.
/// Seeks past multi-MB `tokenizer.*` arrays without allocating strings so tensor tables
/// (MTP draft heads, hybrid SSM / `linear_attn` layers) parse in <2 ms even on 15 MB headers.
pub fn read_gguf_header_from_path(path: &Path) -> Option<GgufHeaderInfo> {
    if !path.is_file() {
        return None;
    }
    let file = File::open(path).ok()?;
    let total_len = file.metadata().ok()?.len();
    let mut reader = BufReader::with_capacity(65536, file);
    read_gguf_header(&mut reader, total_len)
}

pub fn read_gguf_header<R: Read + Seek>(reader: &mut R, total_len: u64) -> Option<GgufHeaderInfo> {
    if total_len < 24 {
        return None;
    }

    let magic = read_u32(reader).ok()?;
    if magic != GGUF_MAGIC {
        return None;
    }
    let version = read_u32(reader).ok()?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let tensor_count = read_u64(reader).ok()?;
    let kv_count = read_u64(reader).ok()?;
    if kv_count > 100_000 || tensor_count > 200_000 {
        return None;
    }

    let mut arch = String::new();
    let mut file_type: u32 = u32::MAX;
    let mut has_chat_template = false;
    let mut int_kvs: FxHashMap<String, i64> = FxHashMap::default();

    for _ in 0..kv_count {
        let key = read_gguf_string(reader, 512).ok()?;
        let val_type = read_u32(reader).ok()?;
        let key_lower = key.to_ascii_lowercase();

        if key_lower.starts_with("tokenizer.ggml.") {
            if key_lower == "tokenizer.chat_template" {
                has_chat_template = true;
            }
            skip_gguf_value(reader, val_type).ok()?;
            continue;
        }

        if key_lower == "tokenizer.chat_template" {
            has_chat_template = true;
            skip_gguf_value(reader, val_type).ok()?;
            continue;
        }

        if key_lower == "general.architecture" && val_type == TYPE_STRING {
            arch = read_gguf_string(reader, 128).ok()?.trim().to_string();
            continue;
        }

        if key_lower == "general.file_type" {
            if let Some(ft) = try_read_scalar_i64(reader, val_type).ok()? {
                file_type = ft.max(0) as u32;
            } else {
                skip_gguf_value(reader, val_type).ok()?;
            }
            continue;
        }

        if is_geometry_key(&key_lower) {
            if let Some(v) = try_read_scalar_i64(reader, val_type).ok()? {
                int_kvs.insert(key_lower, v);
                continue;
            }
        }

        skip_gguf_value(reader, val_type).ok()?;
    }

    // Read tensor info table to detect MTP tensors and hybrid SSM / linear_attn layers
    let mut has_mtp = false;
    let mut linear_layers: FxHashSet<i32> = FxHashSet::default();
    let mut attn_layers: FxHashSet<i32> = FxHashSet::default();

    for _ in 0..tensor_count {
        let pos = reader.stream_position().ok()?;
        if pos >= total_len {
            break;
        }
        let name = read_gguf_string(reader, 256).ok()?;
        let n_dims = read_u32(reader).ok()?;
        let skip_bytes = (n_dims as i64) * 8 + 4 + 8; // dims[u64] + ggml_type(u32) + offset(u64)
        let cur = reader.stream_position().ok()?;
        if skip_bytes < 0 || cur.saturating_add(skip_bytes as u64) > total_len {
            break;
        }
        reader.seek(SeekFrom::Current(skip_bytes)).ok()?;

        let name_lower = name.to_ascii_lowercase();
        if !has_mtp
            && (name_lower.contains(".mtp.")
                || name_lower.starts_with("mtp.")
                || name_lower.contains("nextn"))
        {
            has_mtp = true;
        }

        if let Some(rest) = name_lower.strip_prefix("blk.") {
            if let Some(dot2) = rest.find('.') {
                if let Ok(layer_idx) = rest[..dot2].parse::<i32>() {
                    if name_lower.contains("ssm") || name_lower.contains("linear_attn") {
                        linear_layers.insert(layer_idx);
                    } else if name_lower.contains("attn_k")
                        || name_lower.contains("self_attn.k_proj")
                    {
                        attn_layers.insert(layer_idx);
                    }
                }
            }
        }
    }

    let prefix = if arch.is_empty() {
        "llama".to_string()
    } else {
        arch.to_ascii_lowercase()
    };
    let block_count = get_int_kv(&int_kvs, &format!("{prefix}.block_count"), 32) as i32;
    let head_count = get_int_kv(&int_kvs, &format!("{prefix}.attention.head_count"), 32) as i32;
    let head_count_kv = get_int_kv(
        &int_kvs,
        &format!("{prefix}.attention.head_count_kv"),
        head_count as i64,
    ) as i32;
    let emb_len = get_int_kv(&int_kvs, &format!("{prefix}.embedding_length"), 4096) as i32;
    let fallback_head_dim = if head_count > 0 {
        (emb_len / head_count).max(64)
    } else {
        128
    };
    let head_dim_k = get_int_kv(
        &int_kvs,
        &format!("{prefix}.attention.key_length"),
        fallback_head_dim as i64,
    ) as i32;
    let head_dim_v = get_int_kv(
        &int_kvs,
        &format!("{prefix}.attention.value_length"),
        head_dim_k as i64,
    ) as i32;
    let ctx_len = get_int_kv(&int_kvs, &format!("{prefix}.context_length"), 32768) as i32;
    let expert_count = get_int_kv(&int_kvs, &format!("{prefix}.expert_count"), 0) as i32;
    let expert_used = get_int_kv(&int_kvs, &format!("{prefix}.expert_used_count"), 0) as i32;

    let kv_layer_count = if !linear_layers.is_empty() {
        if !attn_layers.is_empty() {
            attn_layers.len() as i32
        } else {
            (block_count - linear_layers.len() as i32).max(1)
        }
    } else {
        block_count
    };

    let quant = map_gguf_file_type(file_type).to_string();
    let param_b = estimate_param_billions(total_len as i64, &quant);

    Some(GgufHeaderInfo {
        gguf_version: version,
        architecture: arch,
        quantization: quant,
        block_count: block_count.max(1),
        kv_layer_count: kv_layer_count.max(1),
        head_count: head_count.max(1),
        head_count_kv: head_count_kv.max(1),
        head_dim_k: head_dim_k.max(32),
        head_dim_v: head_dim_v.max(32),
        context_length: ctx_len.max(2048),
        expert_count: expert_count.max(0),
        expert_used_count: expert_used.max(0),
        has_mtp_tensors: has_mtp,
        has_chat_template,
        param_billions_est: param_b,
    })
}

pub fn classify_model(
    tag: &str,
    gguf: Option<&GgufHeaderInfo>,
    all_shards_present: bool,
) -> ModelCapabilityFlags {
    let lower_tag = tag.to_ascii_lowercase();
    let has_base_token = has_delimited_token(&lower_tag, "base")
        || has_delimited_token(&lower_tag, "pt")
        || has_delimited_token(&lower_tag, "pretrained");
    let is_base = has_base_token
        || (gguf.is_some_and(|g| !g.has_chat_template)
            && !lower_tag.contains("instruct")
            && !lower_tag.contains("chat")
            && !lower_tag.contains("coder"));
    let is_instruct = !is_base;
    let is_moe = gguf.is_some_and(|g| g.expert_count > 1)
        || has_moe_tag_pattern(&lower_tag);

    let Some(g) = gguf.filter(|_| all_shards_present) else {
        return ModelCapabilityFlags {
            supports_draft_mtp: false,
            supports_flash_attn: true,
            supports_unified_kv: false,
            can_stage_for_llama_server: false,
            is_instruct,
            is_base_model: is_base,
            is_moe,
            fallback_reason: Some(
                if gguf.is_none() {
                    "Non-GGUF or unreadable model blob"
                } else {
                    "Missing shard blob on disk"
                }
                .to_string(),
            ),
        };
    };

    let arch = g.architecture.to_ascii_lowercase();
    let supports_flash = arch != "gemma" && arch != "mamba";
    let supports_mtp = g.has_mtp_tensors;

    ModelCapabilityFlags {
        supports_draft_mtp: supports_mtp,
        supports_flash_attn: supports_flash,
        supports_unified_kv: true,
        can_stage_for_llama_server: true,
        is_instruct,
        is_base_model: is_base,
        is_moe,
        fallback_reason: None,
    }
}

pub fn parse_param_billions_from_tag(tag: &str, size_bytes: i64, quant: &str) -> f64 {
    let bytes = tag.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            let num_end = i;
            while i < bytes.len() && bytes[i] == b' ' {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'b' || bytes[i] == b'B') {
                let after = i + 1;
                if after >= bytes.len() || !bytes[after].is_ascii_alphabetic() {
                    if let Ok(v) = tag[start..num_end].parse::<f64>() {
                        if v > 0.0 {
                            return (v * 10.0).round() / 10.0;
                        }
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    estimate_param_billions(size_bytes, quant)
}

pub fn estimate_param_billions(size_bytes: i64, quant: &str) -> f64 {
    if size_bytes <= 0 {
        return 0.0;
    }
    let q = quant.to_ascii_uppercase();
    let bpw = if q.contains("IQ2") || q.contains("Q2") {
        2.5
    } else if q.contains("IQ3") || q.contains("Q3") {
        3.5
    } else if q.contains("IQ4") || q.contains("Q4") {
        4.6
    } else if q.contains("Q5") {
        5.6
    } else if q.contains("Q6") {
        6.6
    } else if q.contains("Q8") {
        8.5
    } else if q.contains("F16") || q.contains("BF16") {
        16.0
    } else {
        4.8
    };
    let bytes_per_param = bpw / 8.0;
    let raw = (size_bytes as f64) / (bytes_per_param * 1e9);
    (raw * 10.0).round() / 10.0
}

fn has_delimited_token(haystack: &str, token: &str) -> bool {
    let bytes = haystack.as_bytes();
    let t_len = token.len();
    for (idx, _) in haystack.match_indices(token) {
        let before_ok = idx == 0 || matches!(bytes[idx - 1], b'-' | b':' | b'_' | b'/');
        let after = idx + t_len;
        let after_ok = after == bytes.len() || matches!(bytes[after], b'-' | b':' | b'_');
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

fn has_moe_tag_pattern(lower: &str) -> bool {
    if lower.contains("moe")
        || lower.contains("mixtral")
        || lower.contains("deepseek-v")
        || lower.contains("qwen4-35b-a3b")
    {
        return true;
    }
    // Check word-bounded `a<digits>b` (e.g. a3b, a22b)
    for part in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = part.strip_prefix('a') {
            if let Some(digits) = rest.strip_suffix('b') {
                if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_geometry_key(key_lower: &str) -> bool {
    key_lower.ends_with(".block_count")
        || key_lower.ends_with(".context_length")
        || key_lower.ends_with(".embedding_length")
        || key_lower.ends_with(".attention.head_count")
        || key_lower.ends_with(".attention.head_count_kv")
        || key_lower.ends_with(".attention.key_length")
        || key_lower.ends_with(".attention.value_length")
        || key_lower.ends_with(".expert_count")
        || key_lower.ends_with(".expert_used_count")
}

fn get_int_kv(map: &FxHashMap<String, i64>, key: &str, fallback: i64) -> i64 {
    map.get(key)
        .copied()
        .filter(|&v| v > 0)
        .unwrap_or(fallback)
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read + Seek>(r: &mut R, max_keep_bytes: usize) -> io::Result<String> {
    let len = read_u64(r)?;
    if len == 0 {
        return Ok(String::new());
    }
    if len > max_keep_bytes as u64 {
        r.seek(SeekFrom::Current(len as i64))?;
        return Ok(String::new());
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn try_read_scalar_i64<R: Read>(r: &mut R, val_type: u32) -> io::Result<Option<i64>> {
    match val_type {
        TYPE_UINT8 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(Some(b[0] as i64))
        }
        TYPE_INT8 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(Some(b[0] as i8 as i64))
        }
        TYPE_UINT16 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(u16::from_le_bytes(b) as i64))
        }
        TYPE_INT16 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(i16::from_le_bytes(b) as i64))
        }
        TYPE_UINT32 => Ok(Some(read_u32(r)? as i64)),
        TYPE_INT32 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(Some(i32::from_le_bytes(b) as i64))
        }
        TYPE_UINT64 => Ok(Some(read_u64(r)?.min(i64::MAX as u64) as i64)),
        TYPE_INT64 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(Some(i64::from_le_bytes(b)))
        }
        _ => Ok(None),
    }
}

fn fixed_scalar_size(val_type: u32) -> Option<i64> {
    match val_type {
        TYPE_UINT8 | TYPE_INT8 | TYPE_BOOL => Some(1),
        TYPE_UINT16 | TYPE_INT16 => Some(2),
        TYPE_UINT32 | TYPE_INT32 | TYPE_FLOAT32 => Some(4),
        TYPE_UINT64 | TYPE_INT64 | TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, val_type: u32) -> io::Result<()> {
    if let Some(sz) = fixed_scalar_size(val_type) {
        r.seek(SeekFrom::Current(sz))?;
        return Ok(());
    }
    if val_type == TYPE_STRING {
        let len = read_u64(r)?;
        r.seek(SeekFrom::Current(len as i64))?;
        return Ok(());
    }
    if val_type == TYPE_ARRAY {
        let elem_type = read_u32(r)?;
        let count = read_u64(r)?;
        if let Some(elem_sz) = fixed_scalar_size(elem_type) {
            r.seek(SeekFrom::Current((count as i64).saturating_mul(elem_sz)))?;
        } else {
            for _ in 0..count {
                skip_gguf_value(r, elem_type)?;
            }
        }
    }
    Ok(())
}

fn map_gguf_file_type(ft: u32) -> &'static str {
    match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => "GGUF",
    }
}
