use crate::cluster::models::MoEModelProfile;
use crate::models::{GgufHeaderInfo, ModelCapabilityFlags};
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

type GgufHeaderCacheEntry = (u64, Option<SystemTime>, Option<GgufHeaderInfo>);

fn gguf_header_cache() -> &'static Mutex<FxHashMap<PathBuf, GgufHeaderCacheEntry>> {
    static CACHE: OnceLock<Mutex<FxHashMap<PathBuf, GgufHeaderCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(FxHashMap::default()))
}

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

/// Fast check confirming a file starts with valid GGUF v2/v3 magic (`"GGUF"` + version 2..=3).
pub fn has_gguf_magic(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut header = [0u8; 8];
    if file.read_exact(&mut header).is_err() {
        return false;
    }
    let magic = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    magic == GGUF_MAGIC && (2..=3).contains(&version)
}

/// Reads `(split.no, split.count)` from a GGUF v2/v3 header in <1 ms without scanning tensors.
/// Returns `None` if the file is not a valid split GGUF shard.
pub fn read_gguf_split_info(path: &Path) -> Option<(u16, u16)> {
    if !path.is_file() {
        return None;
    }
    let file = File::open(path).ok()?;
    let total_len = file.metadata().ok()?.len();
    if total_len < 24 {
        return None;
    }
    let mut reader = BufReader::with_capacity(32768, file);
    if read_u32(&mut reader).ok()? != GGUF_MAGIC {
        return None;
    }
    let version = read_u32(&mut reader).ok()?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let _tensor_count = read_u64(&mut reader).ok()?;
    let kv_count = read_u64(&mut reader).ok()?;
    if kv_count > 100_000 {
        return None;
    }

    let mut split_no: Option<u16> = None;
    let mut split_count: Option<u16> = None;
    for _ in 0..kv_count {
        let key = read_gguf_string_bounded(&mut reader, 512, total_len).ok()?;
        let val_type = read_u32(&mut reader).ok()?;
        let key_lower = key.to_ascii_lowercase();
        if key_lower == "split.no" {
            if let Some(v) = try_read_scalar_i64(&mut reader, val_type).ok()? {
                split_no = u16::try_from(v).ok();
                if split_no.is_some() && split_count.is_some() {
                    break;
                }
                continue;
            }
        } else if key_lower == "split.count" {
            if let Some(v) = try_read_scalar_i64(&mut reader, val_type).ok()? {
                split_count = u16::try_from(v).ok();
                if split_no.is_some() && split_count.is_some() {
                    break;
                }
                continue;
            }
        }
        skip_gguf_value_bounded(&mut reader, val_type, total_len, 0).ok()?;
    }
    match (split_no, split_count) {
        (Some(no), Some(cnt)) if cnt > 1 => Some((no, cnt)),
        _ => None,
    }
}

/// Fast header-only per-shard inspection metadata used by `GgufCatalogService` to compute exact
/// parameter counts, tensor counts, and split completeness across multi-shard GGUF models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufShardHeaderSummary {
    pub version: u32,
    pub tensor_count: u64,
    pub total_param_elements: u64,
    pub split_no: Option<u16>,
    pub split_count: Option<u16>,
    pub split_tensors_count: Option<u64>,
    pub architecture: String,
    pub general_name: String,
    pub quantization: String,
    pub file_bytes: u64,
}

/// Reads exact tensor count, summed parameter elements (`sum(prod(dims))`), and split metadata
/// (`split.no`, `split.count`, `split.tensors.count`) from a single GGUF v2/v3 file header without
/// touching tensor weights (~<2 ms per file).
pub fn read_gguf_shard_summary(path: &Path) -> Result<GgufShardHeaderSummary, String> {
    let file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let total_len = file
        .metadata()
        .map_err(|e| format!("metadata failed: {e}"))?
        .len();
    if total_len < 24 {
        return Err(format!("file too small ({total_len} bytes) to be valid GGUF"));
    }
    let mut reader = BufReader::with_capacity(65536, file);
    let magic = read_u32(&mut reader).map_err(|e| format!("read magic failed: {e}"))?;
    if magic != GGUF_MAGIC {
        return Err(format!("invalid GGUF magic 0x{magic:08x}"));
    }
    let version = read_u32(&mut reader).map_err(|e| format!("read version failed: {e}"))?;
    if !(2..=3).contains(&version) {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let tensor_count = read_u64(&mut reader).map_err(|e| format!("read tensor_count failed: {e}"))?;
    let kv_count = read_u64(&mut reader).map_err(|e| format!("read kv_count failed: {e}"))?;
    if kv_count > 100_000 || tensor_count > 200_000 {
        return Err(format!(
            "corrupt GGUF header counts (kv={kv_count}, tensors={tensor_count})"
        ));
    }

    let mut split_no: Option<u16> = None;
    let mut split_count: Option<u16> = None;
    let mut split_tensors_count: Option<u64> = None;
    let mut architecture = String::new();
    let mut general_name = String::new();
    let mut file_type: u32 = u32::MAX;

    for _ in 0..kv_count {
        let key = read_gguf_string_bounded(&mut reader, 512, total_len)
            .map_err(|e| format!("corrupt KV key: {e}"))?;
        let val_type = read_u32(&mut reader).map_err(|e| format!("corrupt KV type: {e}"))?;
        let key_lower = key.to_ascii_lowercase();
        if key_lower == "split.no" {
            if let Some(v) = try_read_scalar_i64(&mut reader, val_type)
                .map_err(|e| format!("corrupt split.no: {e}"))?
            {
                split_no = u16::try_from(v).ok();
                continue;
            }
        } else if key_lower == "split.count" {
            if let Some(v) = try_read_scalar_i64(&mut reader, val_type)
                .map_err(|e| format!("corrupt split.count: {e}"))?
            {
                split_count = u16::try_from(v).ok();
                continue;
            }
        } else if key_lower == "split.tensors.count" {
            if let Some(v) = try_read_scalar_i64(&mut reader, val_type)
                .map_err(|e| format!("corrupt split.tensors.count: {e}"))?
            {
                split_tensors_count = u64::try_from(v).ok();
                continue;
            }
        } else if key_lower == "general.architecture" && val_type == TYPE_STRING {
            architecture = read_gguf_string_bounded(&mut reader, 128, total_len)
                .map_err(|e| format!("corrupt general.architecture: {e}"))?
                .trim()
                .to_string();
            continue;
        } else if key_lower == "general.name" && val_type == TYPE_STRING {
            general_name = read_gguf_string_bounded(&mut reader, 256, total_len)
                .map_err(|e| format!("corrupt general.name: {e}"))?
                .trim()
                .to_string();
            continue;
        } else if key_lower == "general.file_type" {
            if let Some(ft) = try_read_scalar_i64(&mut reader, val_type)
                .map_err(|e| format!("corrupt general.file_type: {e}"))?
            {
                file_type = ft.max(0) as u32;
                continue;
            }
        }
        skip_gguf_value_bounded(&mut reader, val_type, total_len, 0)
            .map_err(|e| format!("corrupt KV value for '{key}': {e}"))?;
    }

    let mut total_param_elements: u64 = 0;
    for _ in 0..tensor_count {
        let _name = read_gguf_string_bounded(&mut reader, 256, total_len)
            .map_err(|e| format!("corrupt tensor name: {e}"))?;
        let n_dims = read_u32(&mut reader).map_err(|e| format!("corrupt tensor n_dims: {e}"))?;
        if n_dims > 16 {
            return Err(format!("corrupt tensor n_dims={n_dims}"));
        }
        let mut n_elem: u64 = if n_dims == 0 { 0 } else { 1 };
        for _ in 0..n_dims {
            let d = read_u64(&mut reader).map_err(|e| format!("corrupt tensor dim: {e}"))?;
            n_elem = n_elem.saturating_mul(d);
        }
        let _ggml_type = read_u32(&mut reader).map_err(|e| format!("corrupt ggml_type: {e}"))?;
        let _rel_offset = read_u64(&mut reader).map_err(|e| format!("corrupt rel_offset: {e}"))?;
        total_param_elements = total_param_elements.saturating_add(n_elem);
    }

    Ok(GgufShardHeaderSummary {
        version,
        tensor_count,
        total_param_elements,
        split_no,
        split_count,
        split_tensors_count,
        architecture,
        general_name,
        quantization: map_gguf_file_type(file_type).to_string(),
        file_bytes: total_len,
    })
}

/// Default speculative lookahead depth for embedded Multi-Token Prediction (`--spec-type draft-mtp`).
pub const DEFAULT_MTP_DRAFT_N_MAX: u32 = 3;

/// Selects the optimal zero-extra-VRAM multi-token prediction backend for a model:
/// - Embedded MTP weights (`blk.*.nextn.*` / `mtp.*` / `nextn_predict_layers > 0`) -> `"draft-mtp"`
/// - Standard models without embedded MTP heads -> `"ngram-simple"` (measured +10.6% speedup on
///   code/editing with zero extra VRAM).
pub fn resolve_optimal_spec_type(has_mtp_tensors: bool) -> &'static str {
    if has_mtp_tensors {
        "draft-mtp"
    } else {
        "ngram-simple"
    }
}

/// Streaming GGUF v2/v3 header & tensor-name classifier.
/// Seeks past multi-MB `tokenizer.*` arrays without allocating strings so tensor tables
/// (MTP draft heads, hybrid SSM / `linear_attn` layers) parse in <2 ms even on 15 MB headers.
/// Results are cached in-process keyed by `(path, len, mtime)` for sub-microsecond warm hits.
pub fn read_gguf_header_from_path(path: &Path) -> Option<GgufHeaderInfo> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let total_len = meta.len();
    let mtime = meta.modified().ok();
    {
        let cache = gguf_header_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_len, cached_mtime, cached_info)) = cache.get(path) {
            if *cached_len == total_len && *cached_mtime == mtime {
                return cached_info.clone();
            }
        }
    }
    let file = File::open(path).ok()?;
    let mut reader = BufReader::with_capacity(65536, file);
    let parsed = read_gguf_header(&mut reader, total_len);
    {
        let mut cache = gguf_header_cache().lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() > 256 {
            cache.clear();
        }
        cache.insert(path.to_path_buf(), (total_len, mtime, parsed.clone()));
    }
    parsed
}

pub fn read_gguf_header<R: Read + Seek>(reader: &mut R, total_len: u64) -> Option<GgufHeaderInfo> {
    read_gguf_header_with_layers(reader, total_len).map(|(info, _, _)| info)
}

fn read_gguf_header_with_layers<R: Read + Seek>(
    reader: &mut R,
    total_len: u64,
) -> Option<(GgufHeaderInfo, FxHashSet<i32>, FxHashSet<i32>)> {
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
        let key = read_gguf_string_bounded(reader, 512, total_len).ok()?;
        let val_type = read_u32(reader).ok()?;
        let key_lower = key.to_ascii_lowercase();

        if key_lower.starts_with("tokenizer.ggml.") {
            if key_lower == "tokenizer.chat_template" {
                has_chat_template = true;
            }
            skip_gguf_value_bounded(reader, val_type, total_len, 0).ok()?;
            continue;
        }

        if key_lower == "tokenizer.chat_template" {
            has_chat_template = true;
            skip_gguf_value_bounded(reader, val_type, total_len, 0).ok()?;
            continue;
        }

        if key_lower == "general.architecture" && val_type == TYPE_STRING {
            arch = read_gguf_string_bounded(reader, 128, total_len)
                .ok()?
                .trim()
                .to_string();
            continue;
        }

        if key_lower == "general.file_type" {
            if let Some(ft) = try_read_scalar_i64(reader, val_type).ok()? {
                file_type = ft.max(0) as u32;
            } else {
                skip_gguf_value_bounded(reader, val_type, total_len, 0).ok()?;
            }
            continue;
        }

        if is_geometry_key(&key_lower) {
            if let Some(v) = try_read_scalar_i64(reader, val_type).ok()? {
                int_kvs.insert(key_lower, v);
                continue;
            }
        }

        skip_gguf_value_bounded(reader, val_type, total_len, 0).ok()?;
    }

    // Read tensor info table to detect MTP tensors, Engram tables, routed/shared experts,
    // and hybrid SSM / linear_attn layers.
    let mut has_mtp = false;
    let mut has_shared_expert_tensors = false;
    let mut linear_layers: FxHashSet<i32> = FxHashSet::default();
    let mut attn_layers: FxHashSet<i32> = FxHashSet::default();
    let mut engram_tensor_names: Vec<String> = Vec::new();
    let mut engram_bytes: u64 = 0;
    let mut ple_bytes: u64 = 0;
    let mut routed_expert_bytes: u64 = 0;
    let mut non_expert_bytes: u64 = 0;
    let mut dense_ffn_bytes: u64 = 0;
    let mut embd_and_output_bytes: u64 = 0;
    let mut per_layer_map: FxHashMap<u32, crate::strata::LayerTensorBytes> = FxHashMap::default();
    let mut pending_spans: Vec<(String, u64, u64, crate::strata::ExternalLookupKind)> = Vec::new();

    let mut cur_pos = reader.stream_position().ok()?;
    for _ in 0..tensor_count {
        if cur_pos >= total_len {
            break;
        }
        let name = read_gguf_string_bounded(reader, 256, total_len).ok()?;
        let n_dims = read_u32(reader).ok()?;
        let name_bytes = name.len() as u64;
        cur_pos = cur_pos.saturating_add(8 + name_bytes + 4);
        let need_bytes = (n_dims as u64).saturating_mul(8).saturating_add(12);
        if n_dims > 16 || cur_pos.saturating_add(need_bytes) > total_len {
            let exact = reader.stream_position().ok()?;
            if n_dims > 16 || exact.saturating_add(need_bytes) > total_len {
                break;
            }
            cur_pos = exact;
        }
        let mut n_elem: u64 = if n_dims == 0 { 0 } else { 1 };
        for _ in 0..n_dims {
            let d = read_u64(reader).ok()?;
            n_elem = n_elem.saturating_mul(d);
        }
        let ggml_type = read_u32(reader).ok()?;
        let rel_offset = read_u64(reader).ok()?;
        cur_pos = cur_pos.saturating_add(need_bytes);
        let tensor_bytes = ggml_tensor_nbytes(n_elem, ggml_type);

        let name_lower = name.to_ascii_lowercase();
        if !has_mtp
            && (name_lower.contains(".mtp.")
                || name_lower.starts_with("mtp.")
                || name_lower.contains("nextn"))
        {
            has_mtp = true;
        }

        let layer_idx_opt = name_lower
            .strip_prefix("blk.")
            .and_then(|rest| rest.find('.').and_then(|d| rest[..d].parse::<i32>().ok()));

        if name_lower.contains("engram") {
            engram_bytes = engram_bytes.saturating_add(tensor_bytes);
            if engram_tensor_names.len() < 256 {
                engram_tensor_names.push(name.clone());
            }
            if pending_spans.len() < 256 {
                pending_spans.push((
                    name.clone(),
                    rel_offset,
                    tensor_bytes,
                    crate::strata::ExternalLookupKind::Engram,
                ));
            }
        } else if name_lower.contains("per_layer_token_embd")
            || name_lower.contains(".ple.")
            || name_lower.starts_with("ple.")
        {
            ple_bytes = ple_bytes.saturating_add(tensor_bytes);
            if pending_spans.len() < 256 {
                pending_spans.push((
                    name.clone(),
                    rel_offset,
                    tensor_bytes,
                    crate::strata::ExternalLookupKind::PerLayerEmbedding,
                ));
            }
        } else if name_lower.contains("shexp") || name_lower.contains("shared_exp") {
            has_shared_expert_tensors = true;
            non_expert_bytes = non_expert_bytes.saturating_add(tensor_bytes);
            if let Some(li) = layer_idx_opt.filter(|&i| i >= 0) {
                let e = per_layer_map
                    .entry(li as u32)
                    .or_insert_with(|| crate::strata::LayerTensorBytes {
                        layer_index: li as u32,
                        ..Default::default()
                    });
                e.attention_and_shared_bytes =
                    e.attention_and_shared_bytes.saturating_add(tensor_bytes);
            }
        } else if name_lower.contains("_exps")
            || name_lower.contains(".experts.")
            || name_lower.contains("ffn_gate_exp")
            || name_lower.contains("ffn_up_exp")
            || name_lower.contains("ffn_down_exp")
        {
            routed_expert_bytes = routed_expert_bytes.saturating_add(tensor_bytes);
            if let Some(li) = layer_idx_opt.filter(|&i| i >= 0) {
                let e = per_layer_map
                    .entry(li as u32)
                    .or_insert_with(|| crate::strata::LayerTensorBytes {
                        layer_index: li as u32,
                        ..Default::default()
                    });
                e.routed_expert_bytes = e.routed_expert_bytes.saturating_add(tensor_bytes);
            }
        } else {
            non_expert_bytes = non_expert_bytes.saturating_add(tensor_bytes);
            if name_lower == "token_embd.weight"
                || name_lower == "output.weight"
                || name_lower.ends_with(".token_embd.weight")
                || name_lower.ends_with(".output.weight")
            {
                embd_and_output_bytes = embd_and_output_bytes.saturating_add(tensor_bytes);
            } else if let Some(li) = layer_idx_opt.filter(|&i| i >= 0) {
                let is_dense_ffn = name_lower.contains("ffn_gate")
                    || name_lower.contains("ffn_up")
                    || name_lower.contains("ffn_down");
                let e = per_layer_map
                    .entry(li as u32)
                    .or_insert_with(|| crate::strata::LayerTensorBytes {
                        layer_index: li as u32,
                        ..Default::default()
                    });
                if is_dense_ffn && !name_lower.contains("ffn_gate_inp") {
                    dense_ffn_bytes = dense_ffn_bytes.saturating_add(tensor_bytes);
                    e.dense_ffn_bytes = e.dense_ffn_bytes.saturating_add(tensor_bytes);
                } else {
                    e.attention_and_shared_bytes =
                        e.attention_and_shared_bytes.saturating_add(tensor_bytes);
                }
            }
        }

        if let Some(layer_idx) = layer_idx_opt {
            if name_lower.contains("ssm") || name_lower.contains("linear_attn") {
                linear_layers.insert(layer_idx);
                if layer_idx >= 0 {
                    let e = per_layer_map
                        .entry(layer_idx as u32)
                        .or_insert_with(|| crate::strata::LayerTensorBytes {
                            layer_index: layer_idx as u32,
                            ..Default::default()
                        });
                    e.is_linear_or_ssm = true;
                }
            } else if name_lower.contains("attn_k")
                || name_lower.contains("attn_qkv")
                || name_lower.contains("self_attn.k_proj")
            {
                attn_layers.insert(layer_idx);
            }
        }
    }

    let alignment = get_int_kv(&int_kvs, "general.alignment", 32).max(1) as u64;
    let end_of_header = reader.stream_position().unwrap_or(cur_pos);
    let data_section_offset = ((end_of_header.saturating_add(alignment - 1)) / alignment) * alignment;
    let lookup_spans: Vec<crate::strata::TensorFileSpan> = pending_spans
        .into_iter()
        .map(|(tname, rel_off, blen, kind)| {
            crate::strata::TensorFileSpan::new(
                0,
                PathBuf::new(),
                tname,
                data_section_offset.saturating_add(rel_off),
                blen,
                kind,
            )
        })
        .collect();
    let mut per_layer: Vec<crate::strata::LayerTensorBytes> = per_layer_map.into_values().collect();
    per_layer.sort_by_key(|l| l.layer_index);

    let prefix = if arch.is_empty() {
        "llama".to_string()
    } else {
        arch.to_ascii_lowercase()
    };
    let block_count = get_arch_first_int_kv(&int_kvs, &prefix, &["block_count"], 32) as i32;
    let head_count = get_arch_first_int_kv(&int_kvs, &prefix, &["attention.head_count"], 32) as i32;
    let head_count_kv = get_arch_first_int_kv(
        &int_kvs,
        &prefix,
        &["attention.head_count_kv"],
        head_count as i64,
    ) as i32;
    let emb_len = get_arch_first_int_kv(&int_kvs, &prefix, &["embedding_length"], 4096) as i32;
    let fallback_head_dim = if head_count > 0 {
        (emb_len / head_count).max(64)
    } else {
        128
    };
    let head_dim_k = get_arch_first_int_kv(
        &int_kvs,
        &prefix,
        &["attention.key_length"],
        fallback_head_dim as i64,
    ) as i32;
    let head_dim_v = get_arch_first_int_kv(
        &int_kvs,
        &prefix,
        &["attention.value_length"],
        head_dim_k as i64,
    ) as i32;
    let ctx_len = get_arch_first_int_kv(&int_kvs, &prefix, &["context_length"], 32768) as i32;
    let expert_count = get_arch_first_int_kv(&int_kvs, &prefix, &["expert_count"], 0) as i32;
    let expert_used = get_arch_first_int_kv(&int_kvs, &prefix, &["expert_used_count"], 0) as i32;
    let raw_shared = get_arch_first_int_kv(
        &int_kvs,
        &prefix,
        &[
            "expert_shared_count",
            "shared_expert_count",
            "num_shared_experts",
        ],
        0,
    ) as i32;
    let expert_shared_count = if raw_shared > 0 {
        raw_shared
    } else if has_shared_expert_tensors {
        1
    } else {
        0
    };
    let encoder_block_count = get_arch_first_int_kv(
        &int_kvs,
        &prefix,
        &["encoder.block_count", "encoder_block_count"],
        0,
    ) as i32;

    let nextn_predict_layers = get_arch_first_int_kv(
        &int_kvs,
        &prefix,
        &[
            "nextn_predict_layers",
            "num_nextn_predict_layers",
            "mtp_layers",
            "mtp_num_hidden_layers",
        ],
        0,
    );
    if nextn_predict_layers > 0 {
        has_mtp = true;
    }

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
    let has_engram_tensors = !engram_tensor_names.is_empty() || engram_bytes > 0;
    let has_ple_tensors = ple_bytes > 0;
    let leading_dense_block_count =
        get_arch_first_int_kv(&int_kvs, &prefix, &["leading_dense_block_count"], 0) as i32;
    let rope_dim =
        get_arch_first_int_kv(&int_kvs, &prefix, &["rope.dimension_count"], 0) as i32;
    let raw_kv_lora =
        get_arch_first_int_kv(&int_kvs, &prefix, &["attention.kv_lora_rank"], 0) as i32;
    let kv_lora_rank = if raw_kv_lora > 0 {
        raw_kv_lora
    } else {
        // key_length_mla already includes rope_dim; subtract rope_dim so kv_bytes_per_token doesn't double-count.
        let key_len_mla =
            get_arch_first_int_kv(&int_kvs, &prefix, &["attention.key_length_mla"], 0) as i32;
        if key_len_mla > 0 {
            key_len_mla.saturating_sub(rope_dim.max(64)).max(64)
        } else {
            0
        }
    };
    let has_sparse_attn =
        get_arch_first_int_kv(&int_kvs, &prefix, &["attention.sliding_window"], 0) > 0
            || kv_lora_rank > 0;

    Some((GgufHeaderInfo {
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
        embedding_length: emb_len.max(64),
        expert_shared_count: expert_shared_count.max(0),
        encoder_block_count: encoder_block_count.max(0),
        has_engram_tensors,
        engram_bytes,
        engram_tensor_names,
        routed_expert_bytes,
        non_expert_bytes,
        has_mtp_tensors: has_mtp,
        has_chat_template,
        param_billions_est: param_b,
        leading_dense_block_count: leading_dense_block_count.max(0),
        kv_lora_rank: kv_lora_rank.max(0),
        rope_dim: rope_dim.max(0),
        has_sparse_attn,
        has_ple_tensors,
        ple_bytes,
        dense_ffn_bytes,
        embd_and_output_bytes,
        per_layer,
        lookup_spans,
    }, linear_layers, attn_layers))
}

/// Builds a `MoEModelProfile` from a parsed `GgufHeaderInfo` and optional total on-disk bytes
/// (including across multi-shard GGUF files).
pub fn build_moe_model_profile(
    model_id: &str,
    gguf: &GgufHeaderInfo,
    total_file_bytes: Option<u64>,
) -> MoEModelProfile {
    let layers = gguf.block_count.max(1) as u32;
    let kv_layers = gguf.kv_layer_count.max(1) as u32;
    let emb_len = if gguf.embedding_length > 0 {
        gguf.embedding_length as u32
    } else {
        (gguf.head_count.max(1) * gguf.head_dim_k.max(64)) as u32
    };
    let expert_count = gguf.expert_count.max(0) as u32;
    let expert_used_count = if expert_count > 1 {
        gguf.expert_used_count.max(1) as u32
    } else {
        0
    };

    let summed_bytes = gguf
        .engram_bytes
        .saturating_add(gguf.routed_expert_bytes)
        .saturating_add(gguf.non_expert_bytes);

    let (engram_bytes, routed_expert_bytes, non_expert_bytes) = if summed_bytes > 0 {
        if let Some(total) = total_file_bytes.filter(|&t| t > summed_bytes.saturating_mul(2)) {
            // Multi-shard fallback when only shard-0 header was parsed: preserve measured proportions.
            let scale = total as f64 / summed_bytes as f64;
            (
                (gguf.engram_bytes as f64 * scale).round() as u64,
                (gguf.routed_expert_bytes as f64 * scale).round() as u64,
                (gguf.non_expert_bytes as f64 * scale).round() as u64,
            )
        } else {
            (
                gguf.engram_bytes,
                gguf.routed_expert_bytes,
                gguf.non_expert_bytes,
            )
        }
    } else {
        let total = total_file_bytes.unwrap_or(0);
        if expert_count > 1 {
            // Conservative MoE split when tensor sizes were unavailable
            let routed = ((total as f64) * 0.88).round() as u64;
            let non_exp = total.saturating_sub(routed);
            (0, routed, non_exp)
        } else {
            (0, 0, total)
        }
    };

    let backbone_bytes = routed_expert_bytes.saturating_add(non_expert_bytes);
    let total_model_bytes = backbone_bytes
        .saturating_add(engram_bytes)
        .max(total_file_bytes.unwrap_or(0));

    let total_params_b = if total_file_bytes.is_some_and(|t| t > 0) && total_model_bytes > 0 {
        let est = estimate_param_billions(total_model_bytes as i64, &gguf.quantization);
        if gguf.param_billions_est <= 0.0 || est > gguf.param_billions_est * 1.15 {
            est
        } else {
            gguf.param_billions_est
        }
    } else if gguf.param_billions_est > 0.0 {
        gguf.param_billions_est
    } else {
        estimate_param_billions(total_model_bytes as i64, &gguf.quantization)
    };
    let active_params_b = if expert_count > 1 && backbone_bytes > 0 {
        let active_bytes = non_expert_bytes.saturating_add(
            ((routed_expert_bytes as f64) * (expert_used_count as f64 / expert_count as f64))
                .round() as u64,
        );
        let ratio = (active_bytes as f64 / total_model_bytes.max(1) as f64).clamp(0.02, 1.0);
        ((total_params_b * ratio) * 10.0).round() / 10.0
    } else {
        total_params_b
    };

    let has_engram = gguf.has_engram_tensors || engram_bytes > 0;
    MoEModelProfile {
        model_id: model_id.to_string(),
        architecture: gguf.architecture.clone(),
        quantization: gguf.quantization.clone(),
        total_params_b,
        active_params_b,
        total_layers: layers,
        kv_layer_count: kv_layers,
        embedding_length: emb_len,
        expert_count,
        expert_used_count,
        expert_shared_count: gguf.expert_shared_count.max(0) as u32,
        encoder_block_count: gguf.encoder_block_count.max(0) as u32,
        has_mtp_tensors: gguf.has_mtp_tensors,
        has_engram,
        engram_bytes,
        engram_tensor_names: gguf.engram_tensor_names.clone(),
        total_model_bytes,
        routed_expert_bytes,
        non_expert_bytes,
        backbone_bytes,
        bytes_per_layer_routed: routed_expert_bytes / layers as u64,
        bytes_per_layer_non_expert: non_expert_bytes / layers as u64,
        activation_bytes_per_token: (emb_len as u64).saturating_mul(2),
        engram_lookup_bytes_per_token: if has_engram {
            ((emb_len as u64).saturating_mul(4)).max(16_384)
        } else {
            0
        },
    }
}

/// Aggregates tensor byte breakdowns across one or more GGUF shard paths on disk into a single
/// `MoEModelProfile`.
pub fn build_moe_model_profile_from_paths<P: AsRef<Path>>(
    model_id: &str,
    shard_paths: &[P],
) -> Option<MoEModelProfile> {
    let mut primary: Option<GgufHeaderInfo> = None;
    let mut total_bytes: u64 = 0;
    let mut all_linear_layers: FxHashSet<i32> = FxHashSet::default();
    let mut all_attn_layers: FxHashSet<i32> = FxHashSet::default();

    for p in shard_paths {
        let path = p.as_ref();
        let file_len = std::fs::metadata(path).ok()?.len();
        total_bytes = total_bytes.saturating_add(file_len);
        let file = File::open(path).ok()?;
        let mut reader = BufReader::with_capacity(65536, file);
        if let Some((info, lin, attn)) = read_gguf_header_with_layers(&mut reader, file_len) {
            all_linear_layers.extend(lin);
            all_attn_layers.extend(attn);
            if let Some(ref mut base) = primary {
                base.engram_bytes = base.engram_bytes.saturating_add(info.engram_bytes);
                base.routed_expert_bytes = base
                    .routed_expert_bytes
                    .saturating_add(info.routed_expert_bytes);
                base.non_expert_bytes = base.non_expert_bytes.saturating_add(info.non_expert_bytes);
                base.has_engram_tensors |= info.has_engram_tensors;
                base.has_mtp_tensors |= info.has_mtp_tensors;
                for name in info.engram_tensor_names {
                    if base.engram_tensor_names.len() < 256
                        && !base.engram_tensor_names.contains(&name)
                    {
                        base.engram_tensor_names.push(name);
                    }
                }
            } else {
                primary = Some(info);
            }
        }
    }

    let mut merged = primary?;
    if !all_linear_layers.is_empty() {
        merged.kv_layer_count = if !all_attn_layers.is_empty() {
            all_attn_layers.len() as i32
        } else {
            (merged.block_count - all_linear_layers.len() as i32).max(1)
        }
        .max(1);
    }
    if shard_paths.len() > 1 && total_bytes > 0 {
        merged.param_billions_est =
            estimate_param_billions(total_bytes as i64, &merged.quantization);
    }
    Some(build_moe_model_profile(model_id, &merged, Some(total_bytes)))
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
    let bpw = if q.contains("IQ1") || q.contains("TQ1") {
        1.75
    } else if q.contains("TQ2") {
        2.2
    } else if q.contains("IQ2") || q.contains("Q2") {
        2.5
    } else if q.contains("IQ3") || q.contains("Q3") {
        3.5
    } else if q.contains("MXFP4") {
        4.3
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
    key_lower == "general.alignment"
        || key_lower.ends_with(".block_count")
        || key_lower.ends_with(".leading_dense_block_count")
        || key_lower.ends_with(".encoder.block_count")
        || key_lower.ends_with(".encoder_block_count")
        || key_lower.ends_with(".context_length")
        || key_lower.ends_with(".embedding_length")
        || key_lower.ends_with(".attention.head_count")
        || key_lower.ends_with(".attention.head_count_kv")
        || key_lower.ends_with(".attention.key_length")
        || key_lower.ends_with(".attention.value_length")
        || key_lower.ends_with(".attention.kv_lora_rank")
        || key_lower.ends_with(".attention.key_length_mla")
        || key_lower.ends_with(".attention.sliding_window")
        || key_lower.ends_with(".rope.dimension_count")
        || key_lower.ends_with(".expert_count")
        || key_lower.ends_with(".expert_used_count")
        || key_lower.ends_with(".expert_shared_count")
        || key_lower.ends_with(".shared_expert_count")
        || key_lower.ends_with(".num_shared_experts")
        || key_lower.ends_with(".nextn_predict_layers")
        || key_lower.ends_with(".num_nextn_predict_layers")
        || key_lower.ends_with(".mtp_layers")
        || key_lower.ends_with(".mtp_num_hidden_layers")
}

fn arch_kv_prefixes(prefix: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |p: &str| {
        let clean = p.trim();
        if !clean.is_empty() && !out.iter().any(|existing| existing == clean) {
            out.push(clean.to_string());
        }
    };
    push(prefix);
    let underscored = prefix.replace('-', "_");
    push(&underscored);
    let hyphenated = prefix.replace('_', "-");
    push(&hyphenated);
    if prefix.starts_with("deepseek") {
        push("deepseek2");
        push("deepseek");
    } else if prefix.starts_with("qwen4") {
        push("qwen4");
        push("qwen3moe");
        push("qwen3");
        push("qwen2");
    } else if prefix.starts_with("qwen3") {
        push("qwen3moe");
        push("qwen3");
        push("qwen2");
    } else if prefix.starts_with("qwen") {
        push("qwen2");
    } else if prefix.starts_with("muse") {
        push("muse");
        push("llama");
    }
    out
}

fn get_arch_first_int_kv(
    map: &FxHashMap<String, i64>,
    prefix: &str,
    suffixes: &[&str],
    fallback: i64,
) -> i64 {
    let prefixes = arch_kv_prefixes(prefix);
    for p in &prefixes {
        for suffix in suffixes {
            let key = format!("{p}.{suffix}");
            if let Some(&v) = map.get(&key) {
                if v > 0 {
                    return v;
                }
            }
        }
    }
    // Generic architecture-agnostic fallback (`<arch>.<suffix>` with single-component `<arch>`)
    // so novel GGUF architectures whose metadata prefix differs from `general.architecture` still
    // resolve context length / layer count / expert count cleanly without matching nested keys.
    for suffix in suffixes {
        let dot_suffix = format!(".{suffix}");
        let mut matched: Option<(&str, i64)> = None;
        for (k, &v) in map {
            if v <= 0 {
                continue;
            }
            if let Some(key_prefix) = k.strip_suffix(&dot_suffix) {
                if !key_prefix.is_empty()
                    && !key_prefix.contains('.')
                    && matched.is_none_or(|(best_k, _)| k.as_str() < best_k)
                {
                    matched = Some((k.as_str(), v));
                }
            }
        }
        if let Some((_, v)) = matched {
            return v;
        }
    }
    fallback
}

/// Infers canonical GGUF quantization token (e.g. `IQ1_S`, `Q4_K_M`, `MXFP4`) from a model
/// filename or directory stem when `general.file_type` is absent or generic (`"GGUF"`).
pub fn infer_quant_from_filename(name: &str) -> Option<&'static str> {
    const TOKENS: &[(&str, &str)] = &[
        ("iq1_s", "IQ1_S"),
        ("iq1_m", "IQ1_M"),
        ("iq2_xxs", "IQ2_XXS"),
        ("iq2_xs", "IQ2_XS"),
        ("iq2_s", "IQ2_S"),
        ("iq2_m", "IQ2_M"),
        ("iq3_xxs", "IQ3_XXS"),
        ("iq3_xs", "IQ3_XS"),
        ("iq3_s", "IQ3_S"),
        ("iq3_m", "IQ3_M"),
        ("iq4_xs", "IQ4_XS"),
        ("iq4_nl", "IQ4_NL"),
        ("q2_k_s", "Q2_K_S"),
        ("q2_k_xl", "Q2_K_XL"),
        ("q2_k", "Q2_K"),
        ("q3_k_xl", "Q3_K_XL"),
        ("q3_k_l", "Q3_K_L"),
        ("q3_k_m", "Q3_K_M"),
        ("q3_k_s", "Q3_K_S"),
        ("q4_k_xl", "Q4_K_XL"),
        ("q4_k_m", "Q4_K_M"),
        ("q4_k_s", "Q4_K_S"),
        ("q4_0", "Q4_0"),
        ("q4_1", "Q4_1"),
        ("q5_k_xl", "Q5_K_XL"),
        ("q5_k_m", "Q5_K_M"),
        ("q5_k_s", "Q5_K_S"),
        ("q5_0", "Q5_0"),
        ("q5_1", "Q5_1"),
        ("q6_k_xl", "Q6_K_XL"),
        ("q6_k", "Q6_K"),
        ("q8_k_xl", "Q8_K_XL"),
        ("q8_0", "Q8_0"),
        ("tq1_0", "TQ1_0"),
        ("tq2_0", "TQ2_0"),
        ("mxfp4", "MXFP4"),
        ("bf16", "BF16"),
        ("f16", "F16"),
        ("f32", "F32"),
    ];
    let lower = name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for &(needle, canonical) in TOKENS {
        for (idx, _) in lower.match_indices(needle) {
            let before_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
            let after = idx + needle.len();
            let after_ok = after == bytes.len() || !bytes[after].is_ascii_alphanumeric();
            if before_ok && after_ok {
                return Some(canonical);
            }
        }
    }
    None
}

/// Computes exact tensor byte length from element count and `ggml_type` enum code.
pub fn ggml_tensor_nbytes(n_elem: u64, ggml_type: u32) -> u64 {
    if n_elem == 0 {
        return 0;
    }
    let (block_elems, block_bytes): (u64, u64) = match ggml_type {
        0 => (1, 4),     // F32
        1 => (1, 2),     // F16
        2 => (32, 18),   // Q4_0
        3 => (32, 20),   // Q4_1
        6 => (32, 22),   // Q5_0
        7 => (32, 24),   // Q5_1
        8 => (32, 34),   // Q8_0
        9 => (32, 36),   // Q8_1
        10 => (256, 84), // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66), // IQ2_XXS
        17 => (256, 74), // IQ2_XS
        18 => (256, 98), // IQ3_XXS
        19 => (256, 50), // IQ1_S
        20 => (32, 18),  // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82), // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),    // I8
        25 => (1, 2),    // I16
        26 => (1, 4),    // I32
        27 => (1, 8),    // I64
        28 => (1, 8),    // F64
        29 => (256, 56), // IQ1_M
        30 => (1, 2),    // BF16
        34 => (256, 54), // TQ1_0
        35 => (256, 66), // TQ2_0
        39 => (32, 17),  // MXFP4
        _ => (1, 2),     // Safe F16 default
    };
    let blocks = n_elem.div_ceil(block_elems);
    blocks.saturating_mul(block_bytes)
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

fn read_gguf_string_bounded<R: Read + Seek>(
    r: &mut R,
    max_keep_bytes: usize,
    total_len: u64,
) -> io::Result<String> {
    let len = read_u64(r)?;
    if len == 0 {
        return Ok(String::new());
    }
    let pos = r.stream_position()?;
    let remaining = total_len.saturating_sub(pos);
    if len > remaining {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "GGUF string length exceeds file size",
        ));
    }
    if len > max_keep_bytes as u64 {
        let skip = i64::try_from(len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "GGUF string length overflow"))?;
        r.seek(SeekFrom::Current(skip))?;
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

const MAX_GGUF_SKIP_DEPTH: usize = 8;
const MAX_GGUF_ARRAY_ELEMS: u64 = 4_000_000;

fn skip_gguf_value_bounded<R: Read + Seek>(
    r: &mut R,
    val_type: u32,
    total_len: u64,
    depth: usize,
) -> io::Result<()> {
    if depth > MAX_GGUF_SKIP_DEPTH {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF nested array exceeds maximum depth",
        ));
    }
    let pos = r.stream_position()?;
    let remaining = total_len.saturating_sub(pos);
    if let Some(sz) = fixed_scalar_size(val_type) {
        if (sz as u64) > remaining {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "GGUF scalar exceeds file bounds",
            ));
        }
        r.seek(SeekFrom::Current(sz))?;
        return Ok(());
    }
    if val_type == TYPE_STRING {
        let len = read_u64(r)?;
        let pos_after = r.stream_position()?;
        if len > total_len.saturating_sub(pos_after) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "GGUF string exceeds file bounds",
            ));
        }
        let skip = i64::try_from(len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "GGUF string length overflow"))?;
        r.seek(SeekFrom::Current(skip))?;
        return Ok(());
    }
    if val_type == TYPE_ARRAY {
        let elem_type = read_u32(r)?;
        let count = read_u64(r)?;
        if let Some(elem_sz) = fixed_scalar_size(elem_type) {
            let total_bytes = count
                .checked_mul(elem_sz as u64)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "GGUF array byte overflow"))?;
            let pos_after = r.stream_position()?;
            if total_bytes > total_len.saturating_sub(pos_after) {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "GGUF scalar array exceeds file bounds",
                ));
            }
            let skip = i64::try_from(total_bytes)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "GGUF array skip overflow"))?;
            r.seek(SeekFrom::Current(skip))?;
        } else {
            if count > MAX_GGUF_ARRAY_ELEMS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "GGUF nested/string array exceeds element cap",
                ));
            }
            for _ in 0..count {
                skip_gguf_value_bounded(r, elem_type, total_len, depth + 1)?;
            }
        }
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!("Unknown GGUF metadata value type {val_type}"),
    ))
}

fn map_gguf_file_type(ft: u32) -> &'static str {
    match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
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
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        _ => "GGUF",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&TYPE_STRING.to_le_bytes());
        push_gguf_str(buf, val);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&TYPE_UINT32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn push_tensor(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32) {
        push_gguf_str(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset
    }

    #[test]
    fn gguf_moe_engram_synthetic_fixture_extracts_exact_bytes_and_profile() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes()); // GGUF v3
        buf.extend_from_slice(&7u64.to_le_bytes()); // 7 tensors
        buf.extend_from_slice(&10u64.to_le_bytes()); // 10 KVs

        push_kv_str(&mut buf, "general.architecture", "deepseek2");
        push_kv_u32(&mut buf, "general.file_type", 19); // IQ2_XXS
        push_kv_str(&mut buf, "tokenizer.chat_template", "{{ prompt }}");
        push_kv_u32(&mut buf, "deepseek2.block_count", 40);
        push_kv_u32(&mut buf, "deepseek2.embedding_length", 7168);
        push_kv_u32(&mut buf, "deepseek2.attention.head_count", 64);
        push_kv_u32(&mut buf, "deepseek2.expert_count", 384);
        push_kv_u32(&mut buf, "deepseek2.expert_used_count", 6);
        push_kv_u32(&mut buf, "deepseek2.expert_shared_count", 1);
        push_kv_u32(&mut buf, "deepseek2.encoder.block_count", 2);

        // 1. Engram tables (IQ2_XXS = ggml_type 16 -> 66 bytes per 256 elems)
        push_tensor(&mut buf, "engram.ngram_table.0.weight", &[256, 1024], 16);
        push_tensor(&mut buf, "engram.ngram_table.1.weight", &[256, 512], 16);
        // 2. Routed experts (IQ2_XXS)
        push_tensor(&mut buf, "blk.0.ffn_gate_exps.weight", &[384, 256, 16], 16);
        push_tensor(&mut buf, "blk.0.ffn_up_exps.weight", &[384, 256, 16], 16);
        // 3. Shared expert (F16 = ggml_type 1 -> 2 bytes/elem) -> non-expert
        push_tensor(&mut buf, "blk.0.ffn_gate_shexp.weight", &[512, 128], 1);
        // 4. Attention & MTP (F16) -> non-expert
        push_tensor(&mut buf, "blk.0.attn_k.weight", &[512, 128], 1);
        push_tensor(&mut buf, "blk.0.mtp.head.weight", &[256, 128], 1);

        let total_len = buf.len() as u64;
        let mut cur = Cursor::new(buf);
        let hdr = read_gguf_header(&mut cur, total_len).expect("valid synthetic DeepSeek MoE GGUF");

        assert_eq!(hdr.architecture, "deepseek2");
        assert_eq!(hdr.quantization, "IQ2_XXS");
        assert_eq!(hdr.block_count, 40);
        assert_eq!(hdr.embedding_length, 7168);
        assert_eq!(hdr.expert_count, 384);
        assert_eq!(hdr.expert_used_count, 6);
        assert_eq!(hdr.expert_shared_count, 1);
        assert_eq!(hdr.encoder_block_count, 2);
        assert!(hdr.has_mtp_tensors);
        assert!(hdr.has_engram_tensors);
        assert_eq!(
            hdr.engram_tensor_names,
            vec![
                "engram.ngram_table.0.weight".to_string(),
                "engram.ngram_table.1.weight".to_string()
            ]
        );

        let expected_engram = (1024 + 512) * 66;
        let expected_routed = 2 * (384 * 16) * 66;
        let expected_non_exp = (512 * 128 * 2) * 2 + (256 * 128 * 2);
        assert_eq!(hdr.engram_bytes, expected_engram);
        assert_eq!(hdr.routed_expert_bytes, expected_routed);
        assert_eq!(hdr.non_expert_bytes, expected_non_exp);

        let profile = build_moe_model_profile("deepseek-v4.1-flash:iq2_xxs", &hdr, None);
        assert!(profile.is_moe());
        assert!(profile.has_engram);
        assert_eq!(profile.total_layers, 40);
        assert_eq!(profile.embedding_length, 7168);
        assert_eq!(profile.expert_count, 384);
        assert_eq!(profile.expert_used_count, 6);
        assert_eq!(profile.expert_shared_count, 1);
        assert_eq!(profile.encoder_block_count, 2);
        assert_eq!(profile.engram_bytes, expected_engram);
        assert_eq!(profile.routed_expert_bytes, expected_routed);
        assert_eq!(profile.non_expert_bytes, expected_non_exp);
        assert_eq!(profile.backbone_bytes, expected_routed + expected_non_exp);
        assert_eq!(profile.activation_bytes_per_token, 7168 * 2);
        assert!(profile.engram_lookup_bytes_per_token >= 16_384);
    }

    #[test]
    fn gguf_shared_expert_inferred_from_shexp_tensor_and_dense_fallback() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", "qwen3moe");
        push_kv_u32(&mut buf, "qwen3moe.block_count", 24);
        push_kv_u32(&mut buf, "qwen3moe.expert_count", 128);
        push_kv_u32(&mut buf, "qwen3moe.expert_used_count", 8);

        push_tensor(&mut buf, "blk.0.ffn_gate_exps.weight", &[128, 256], 23); // IQ4_XS
        push_tensor(&mut buf, "blk.0.ffn_up_shexp.weight", &[256, 256], 1);

        let total = buf.len() as u64;
        let hdr = read_gguf_header(&mut Cursor::new(buf), total).unwrap();
        assert_eq!(hdr.expert_shared_count, 1, "shexp tensor should infer shared expert count >= 1");
        assert!(!hdr.has_engram_tensors);
        assert_eq!(hdr.engram_bytes, 0);
        assert_eq!(hdr.routed_expert_bytes, 128 * 136);
        assert_eq!(hdr.non_expert_bytes, 256 * 256 * 2);
    }

    #[test]
    fn gguf_nextn_kv_detects_mtp_without_shard0_tensors_and_resolves_spec_type() {
        assert_eq!(resolve_optimal_spec_type(true), "draft-mtp");
        assert_eq!(resolve_optimal_spec_type(false), "ngram-simple");

        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", "qwen4exp");
        push_kv_u32(&mut buf, "qwen4exp.block_count", 41);
        push_kv_u32(&mut buf, "qwen4exp.nextn_predict_layers", 1);

        push_tensor(&mut buf, "blk.0.attn_k.weight", &[256, 256], 1);

        let total = buf.len() as u64;
        let hdr = read_gguf_header(&mut Cursor::new(buf), total).unwrap();
        assert!(hdr.has_mtp_tensors, "nextn_predict_layers > 0 must mark has_mtp_tensors=true");
    }

    #[test]
    fn gguf_mla_leading_dense_lookup_spans_and_unseen_future_moe_arch() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&6u64.to_le_bytes());
        buf.extend_from_slice(&10u64.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", "future_moe_x");
        push_kv_u32(&mut buf, "general.file_type", 19);
        push_kv_u32(&mut buf, "future_moe_x.block_count", 32);
        push_kv_u32(&mut buf, "future_moe_x.leading_dense_block_count", 2);
        push_kv_u32(&mut buf, "future_moe_x.embedding_length", 4096);
        push_kv_u32(&mut buf, "future_moe_x.attention.head_count", 32);
        push_kv_u32(&mut buf, "future_moe_x.attention.kv_lora_rank", 512);
        push_kv_u32(&mut buf, "future_moe_x.rope.dimension_count", 64);
        push_kv_u32(&mut buf, "future_moe_x.expert_count", 128);
        push_kv_u32(&mut buf, "future_moe_x.expert_used_count", 6);

        push_tensor(&mut buf, "token_embd.weight", &[512, 128], 1);
        push_tensor(&mut buf, "blk.0.ffn_gate.weight", &[256, 256], 1);
        push_tensor(&mut buf, "blk.2.ffn_gate_exps.weight", &[128, 256], 16);
        push_tensor(&mut buf, "blk.2.attn_k.weight", &[256, 128], 1);
        push_tensor(&mut buf, "engram.table.0.weight", &[256, 2048], 16);
        push_tensor(&mut buf, "ple.proj.0.weight", &[256, 512], 1);

        let total = buf.len() as u64;
        let hdr = read_gguf_header(&mut Cursor::new(buf), total).expect("valid future_moe_x GGUF");
        assert_eq!(hdr.architecture, "future_moe_x");
        assert_eq!(hdr.leading_dense_block_count, 2);
        assert_eq!(hdr.kv_lora_rank, 512);
        assert_eq!(hdr.rope_dim, 64);
        assert!(hdr.has_sparse_attn);
        assert!(hdr.has_engram_tensors);
        assert!(hdr.has_ple_tensors);
        assert_eq!(hdr.embd_and_output_bytes, 512 * 128 * 2);
        assert_eq!(hdr.dense_ffn_bytes, 256 * 256 * 2);
        assert_eq!(hdr.routed_expert_bytes, 128 * 66);
        assert_eq!(hdr.engram_bytes, 2048 * 66);
        assert_eq!(hdr.ple_bytes, 256 * 512 * 2);
        assert_eq!(hdr.per_layer.len(), 2);
        assert_eq!(hdr.per_layer[0].layer_index, 0);
        assert_eq!(hdr.per_layer[0].dense_ffn_bytes, 256 * 256 * 2);
        assert_eq!(hdr.per_layer[1].layer_index, 2);
        assert_eq!(hdr.per_layer[1].routed_expert_bytes, 128 * 66);
        assert_eq!(hdr.lookup_spans.len(), 2);
        for span in &hdr.lookup_spans {
            assert_eq!(span.aligned_map_offset % 65_536, 0);
            assert!(span.aligned_map_offset <= span.file_offset);
            assert_eq!(
                span.aligned_map_offset + span.aligned_lead_bytes,
                span.file_offset
            );
            assert!(span.byte_len > 0);
        }

        let geom = crate::strata::from_gguf_header_and_bytes("future-moe-x:iq2", "", &hdr, None);
        assert_eq!(geom.kv_lora_rank, 512);
        assert_eq!(geom.rope_dim, 64);
        assert!(geom.kv_bytes_per_token("q8_0") < 25_000.0, "MLA KV must be compressed");
    }

    #[test]
    fn gguf_v2_and_v3_headers_parse_deepseek41_qwen4exp_muse_glimmer_and_reject_corrupt() {
        // 1. deepseek41 GGUF v3 (including fallback from deepseek2.* keys + IQ1_S file_type)
        let mut ds = Vec::new();
        ds.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        ds.extend_from_slice(&3u32.to_le_bytes());
        ds.extend_from_slice(&1u64.to_le_bytes());
        ds.extend_from_slice(&6u64.to_le_bytes());
        push_kv_str(&mut ds, "general.architecture", "deepseek41");
        push_kv_u32(&mut ds, "general.file_type", 24); // IQ1_S
        push_kv_u32(&mut ds, "deepseek2.block_count", 61);
        push_kv_u32(&mut ds, "deepseek41.context_length", 131_072);
        push_kv_u32(&mut ds, "deepseek41.attention.kv_lora_rank", 512);
        push_kv_u32(&mut ds, "deepseek41.expert_count", 384);
        push_tensor(&mut ds, "blk.0.attn_k.weight", &[256, 256], 1);
        let ds_len = ds.len() as u64;
        let ds_hdr = read_gguf_header(&mut Cursor::new(ds), ds_len).expect("deepseek41 v3 header");
        assert_eq!(ds_hdr.gguf_version, 3);
        assert_eq!(ds_hdr.architecture, "deepseek41");
        assert_eq!(ds_hdr.quantization, "IQ1_S");
        assert_eq!(ds_hdr.block_count, 61);
        assert_eq!(ds_hdr.context_length, 131_072);
        assert_eq!(ds_hdr.kv_lora_rank, 512);
        assert_eq!(ds_hdr.expert_count, 384);

        // 2. qwen4exp GGUF v2 header with Q4_K_M + 262144 context
        let mut q4 = Vec::new();
        q4.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        q4.extend_from_slice(&2u32.to_le_bytes()); // GGUF v2
        q4.extend_from_slice(&2u64.to_le_bytes());
        q4.extend_from_slice(&5u64.to_le_bytes());
        push_kv_str(&mut q4, "general.architecture", "qwen4exp");
        push_kv_u32(&mut q4, "general.file_type", 15); // Q4_K_M
        push_kv_u32(&mut q4, "qwen4exp.block_count", 40);
        push_kv_u32(&mut q4, "qwen4exp.context_length", 262_144);
        push_kv_u32(&mut q4, "qwen4exp.nextn_predict_layers", 2);
        push_tensor(&mut q4, "blk.0.ssm_a.weight", &[256, 64], 1);
        push_tensor(&mut q4, "blk.1.attn_k.weight", &[256, 64], 1);
        let q4_len = q4.len() as u64;
        let q4_hdr = read_gguf_header(&mut Cursor::new(q4), q4_len).expect("qwen4exp v2 header");
        assert_eq!(q4_hdr.gguf_version, 2);
        assert_eq!(q4_hdr.architecture, "qwen4exp");
        assert_eq!(q4_hdr.quantization, "Q4_K_M");
        assert_eq!(q4_hdr.context_length, 262_144);
        assert_eq!(q4_hdr.kv_layer_count, 1);
        assert!(q4_hdr.has_mtp_tensors);

        // 3. muse-glimmer GGUF v3 header with underscore KV prefix + MXFP4 file_type
        let mut mg = Vec::new();
        mg.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        mg.extend_from_slice(&3u32.to_le_bytes());
        mg.extend_from_slice(&1u64.to_le_bytes());
        mg.extend_from_slice(&5u64.to_le_bytes());
        push_kv_str(&mut mg, "general.architecture", "muse-glimmer");
        push_kv_u32(&mut mg, "general.file_type", 38); // MXFP4
        push_kv_u32(&mut mg, "muse_glimmer.block_count", 48);
        push_kv_u32(&mut mg, "muse_glimmer.context_length", 65_536);
        push_kv_u32(&mut mg, "muse_glimmer.embedding_length", 5120);
        push_tensor(&mut mg, "blk.0.attn_k.weight", &[256, 128], 39);
        let mg_len = mg.len() as u64;
        let mg_hdr = read_gguf_header(&mut Cursor::new(mg), mg_len).expect("muse-glimmer v3 header");
        assert_eq!(mg_hdr.architecture, "muse-glimmer");
        assert_eq!(mg_hdr.quantization, "MXFP4");
        assert_eq!(mg_hdr.block_count, 48);
        assert_eq!(mg_hdr.context_length, 65_536);
        assert_eq!(mg_hdr.embedding_length, 5120);

        // 4. Filename quant inference + IQ1 parameter estimation
        assert_eq!(
            infer_quant_from_filename("DeepSeek-V4.1-Flash-1214-UD-IQ1_S"),
            Some("IQ1_S")
        );
        assert_eq!(
            infer_quant_from_filename("muse-glimmer-Q4_K_M"),
            Some("Q4_K_M")
        );
        assert!(estimate_param_billions(20_000_000_000, "IQ1_S") > 80.0);

        // 5. Corrupt/truncated GGUF returns None safely without panicking
        let mut corrupt = Vec::new();
        corrupt.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        corrupt.extend_from_slice(&3u32.to_le_bytes());
        corrupt.extend_from_slice(&0u64.to_le_bytes());
        corrupt.extend_from_slice(&1u64.to_le_bytes());
        push_gguf_str(&mut corrupt, "evil.key");
        corrupt.extend_from_slice(&TYPE_STRING.to_le_bytes());
        corrupt.extend_from_slice(&(u64::MAX / 2).to_le_bytes()); // bogus oversized string length
        let clen = corrupt.len() as u64;
        assert!(read_gguf_header(&mut Cursor::new(corrupt), clen).is_none());
    }
}
