//! Parallel GGUF shard discovery, header metadata extraction, and startup phase management.
//!
//! Handles both standard `.gguf` split shards (`model-00001-of-00002.gguf`) and Ollama-style
//! content-addressed shard directories (`sha256-*` files with `split.no` / `split.count` KV
//! entries, such as local 32.03 GB `Qwen4-35B-A3B`).

use crate::arch::{EngramSpec, HyperConnSpec, ModelArchKind, ModelHyperParams, PleSpec};
use oflo_gguf::{ChatTemplateKind, GgufHeader, GgufTokenizer};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};

/// Observable engine load phase backing `GET /health` HTTP 503 -> 200 readiness transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LoadPhase {
    DiscoveringShards = 0,
    ValidatingGguf = 1,
    BuildingOfloBwCache = 2,
    AllocatingVram = 3,
    WarmingGraphs = 4,
    Ready = 5,
    Failed = 6,
}

impl LoadPhase {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::DiscoveringShards,
            1 => Self::ValidatingGguf,
            2 => Self::BuildingOfloBwCache,
            3 => Self::AllocatingVram,
            4 => Self::WarmingGraphs,
            5 => Self::Ready,
            _ => Self::Failed,
        }
    }

    pub fn is_ready(self) -> bool {
        self == Self::Ready
    }
}

/// Atomic startup state tracker shared with HTTP `/health` handlers.
#[derive(Debug, Default)]
pub struct StartupProgress {
    phase: AtomicU8,
}

impl StartupProgress {
    pub fn new() -> Self {
        Self {
            phase: AtomicU8::new(LoadPhase::DiscoveringShards as u8),
        }
    }

    pub fn set(&self, phase: LoadPhase) {
        self.phase.store(phase as u8, Ordering::Release);
    }

    pub fn get(&self) -> LoadPhase {
        LoadPhase::from_u8(self.phase.load(Ordering::Acquire))
    }

    pub fn is_ready(&self) -> bool {
        self.get().is_ready()
    }
}

/// Summary of one discovered GGUF shard file.
#[derive(Debug, Clone)]
pub struct DiscoveredShard {
    pub path: PathBuf,
    pub byte_len: u64,
    pub split_no: u32,
    pub split_count: u32,
    pub tensor_count: u64,
    pub data_offset: u64,
    pub tensors: Vec<GgufTensorMeta>,
}

/// Metadata for a single tensor inside a GGUF shard.
#[derive(Debug, Clone)]
pub struct GgufTensorMeta {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub rel_offset: u64,
    pub shard_idx: usize,
}

/// Parsed multi-shard GGUF model manifest (metadata + ordered shards + tensor index).
#[derive(Debug, Clone)]
pub struct DiscoveredGgufModel {
    pub shards: Vec<DiscoveredShard>,
    pub hyper: ModelHyperParams,
    pub tensor_index: HashMap<String, GgufTensorMeta>,
    pub vocab_tokens: Vec<String>,
    pub tokenizer: Option<GgufTokenizer>,
    pub chat_template: ChatTemplateKind,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub total_bytes: u64,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum GgufVal {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrU32(Vec<u32>),
    ArrU64(Vec<u64>),
    ArrI32(Vec<i32>),
    ArrBool(Vec<bool>),
    ArrStr(Vec<String>),
    ArrOther,
}

impl GgufVal {
    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(format!("GGUF string length {len} exceeds 64 MiB safety cap"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_gguf_value<R: Read>(r: &mut R, vtype: u32, keep_strings: bool) -> Result<GgufVal, String> {
    match vtype {
        0 => Ok(GgufVal::U8(read_u8(r)?)),
        1 => Ok(GgufVal::I8(read_u8(r)? as i8)),
        2 => Ok(GgufVal::U16(read_u16(r)?)),
        3 => Ok(GgufVal::I16(read_u16(r)? as i16)),
        4 => Ok(GgufVal::U32(read_u32(r)?)),
        5 => Ok(GgufVal::I32(read_u32(r)? as i32)),
        6 => Ok(GgufVal::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufVal::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufVal::Str(read_gguf_string(r)?)),
        10 => Ok(GgufVal::U64(read_u64(r)?)),
        11 => Ok(GgufVal::I64(read_u64(r)? as i64)),
        12 => Ok(GgufVal::F64(f64::from_bits(read_u64(r)?))),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)? as usize;
            match elem_type {
                4 => {
                    let mut v = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        v.push(read_u32(r)?);
                    }
                    Ok(GgufVal::ArrU32(v))
                }
                5 => {
                    let mut v = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        v.push(read_u32(r)? as i32);
                    }
                    Ok(GgufVal::ArrI32(v))
                }
                7 => {
                    let mut v = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        v.push(read_u8(r)? != 0);
                    }
                    Ok(GgufVal::ArrBool(v))
                }
                10 => {
                    let mut v = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        v.push(read_u64(r)?);
                    }
                    Ok(GgufVal::ArrU64(v))
                }
                8 if keep_strings => {
                    let mut v = Vec::with_capacity(count);
                    for _ in 0..count {
                        v.push(read_gguf_string(r)?);
                    }
                    Ok(GgufVal::ArrStr(v))
                }
                other => {
                    for _ in 0..count {
                        let _ = read_gguf_value(r, other, false)?;
                    }
                    Ok(GgufVal::ArrOther)
                }
            }
        }
        other => Err(format!("unknown GGUF KV value type {other}")),
    }
}

fn is_gguf_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

fn parse_single_shard(
    path: &Path,
    load_vocab: bool,
) -> Result<(DiscoveredShard, HashMap<String, GgufVal>), String> {
    let meta = fs::metadata(path).map_err(|e| format!("stat {}: {e}", path.display()))?;
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut r = BufReader::with_capacity(256 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GGUF" {
        return Err(format!("{} is not a GGUF file", path.display()));
    }
    let ver = read_u32(&mut r)?;
    if !(2..=3).contains(&ver) {
        return Err(format!("unsupported GGUF version {ver} in {}", path.display()));
    }
    let tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;

    let mut kvs = HashMap::with_capacity(kv_count as usize);
    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r)?;
        let vtype = read_u32(&mut r)?;
        let keep_str_arr = load_vocab && key == "tokenizer.ggml.tokens";
        let val = read_gguf_value(&mut r, vtype, keep_str_arr)?;
        kvs.insert(key, val);
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut r)?;
        let n_dims = read_u32(&mut r)? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(read_u64(&mut r)?);
        }
        let ggml_type = read_u32(&mut r)?;
        let rel_offset = read_u64(&mut r)?;
        tensors.push(GgufTensorMeta {
            name,
            dims,
            ggml_type,
            rel_offset,
            shard_idx: 0,
        });
    }

    let alignment = kvs
        .get("general.alignment")
        .and_then(GgufVal::as_u64)
        .unwrap_or(32)
        .max(1);
    let pos = std::io::Seek::stream_position(&mut r).map_err(|e| e.to_string())?;
    let data_offset = pos.div_ceil(alignment) * alignment;

    let split_no = kvs
        .get("split.no")
        .and_then(GgufVal::as_u64)
        .unwrap_or(0) as u32;
    let split_count = kvs
        .get("split.count")
        .and_then(GgufVal::as_u64)
        .unwrap_or(1) as u32;

    Ok((
        DiscoveredShard {
            path: path.to_path_buf(),
            byte_len: meta.len(),
            split_no,
            split_count,
            tensor_count,
            data_offset,
            tensors,
        },
        kvs,
    ))
}

/// Discovers and validates all GGUF shards from a single file or a multi-shard directory
/// (including Ollama `sha256-*` blob directories) and extracts [`ModelHyperParams`].
pub fn discover_and_parse_gguf(
    input_path: &Path,
    load_vocab: bool,
) -> Result<DiscoveredGgufModel, String> {
    let mut candidate_paths = Vec::new();
    if input_path.is_dir() {
        let entries = fs::read_dir(input_path)
            .map_err(|e| format!("read_dir {}: {e}", input_path.display()))?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && is_gguf_file(&p) {
                candidate_paths.push(p);
            }
        }
    } else if input_path.is_file() {
        candidate_paths.push(input_path.to_path_buf());
        // Check sibling shards if this file is part of a split GGUF set.
        if let Some(parent) = input_path.parent() {
            if let Ok((first, _)) = parse_single_shard(input_path, false) {
                if first.split_count > 1 {
                    if let Ok(entries) = fs::read_dir(parent) {
                        for entry in entries.flatten() {
                            let p = entry.path();
                            if p != input_path && p.is_file() && is_gguf_file(&p) {
                                candidate_paths.push(p);
                            }
                        }
                    }
                }
            }
        }
    } else {
        return Err(format!("model path does not exist: {}", input_path.display()));
    }

    if candidate_paths.is_empty() {
        return Err(format!(
            "no valid GGUF files found under {}",
            input_path.display()
        ));
    }

    let mut parsed: Vec<(DiscoveredShard, HashMap<String, GgufVal>)> = Vec::new();
    for p in &candidate_paths {
        parsed.push(parse_single_shard(p, load_vocab)?);
    }
    parsed.sort_by_key(|(s, _)| s.split_no);

    let mut merged_kvs: HashMap<String, GgufVal> = HashMap::new();
    let mut shards = Vec::with_capacity(parsed.len());
    let mut tensor_index = HashMap::new();
    let mut total_bytes = 0u64;

    for (shard_idx, (mut shard, kvs)) in parsed.into_iter().enumerate() {
        total_bytes += shard.byte_len;
        for (k, v) in kvs {
            merged_kvs.entry(k).or_insert(v);
        }
        for t in &mut shard.tensors {
            t.shard_idx = shard_idx;
            tensor_index.insert(t.name.clone(), t.clone());
        }
        shards.push(shard);
    }

    let vocab_tokens = match merged_kvs.remove("tokenizer.ggml.tokens") {
        Some(GgufVal::ArrStr(v)) => v,
        _ => Vec::new(),
    };
    let raw_arch = merged_kvs
        .get("general.architecture")
        .and_then(GgufVal::as_str)
        .unwrap_or("llama")
        .to_string();
    let arch = ModelArchKind::from_gguf_arch(&raw_arch)?;
    let prefix = raw_arch.as_str();
    let model_name = merged_kvs
        .get("general.name")
        .and_then(GgufVal::as_str)
        .unwrap_or(&raw_arch)
        .to_string();

    let kv_u64 = |suffix: &str, default: u64| -> usize {
        merged_kvs
            .get(&format!("{prefix}.{suffix}"))
            .and_then(GgufVal::as_u64)
            .unwrap_or(default) as usize
    };
    let kv_f32 = |suffix: &str, default: f32| -> f32 {
        merged_kvs
            .get(&format!("{prefix}.{suffix}"))
            .and_then(GgufVal::as_f32)
            .unwrap_or(default)
    };

    let block_count = kv_u64("block_count", 1);
    let nextn = kv_u64("nextn_predict_layers", 0);
    let backbone_blocks = block_count.saturating_sub(nextn).max(1);
    let embedding_length = kv_u64("embedding_length", 2048);
    let head_count = kv_u64("attention.head_count", 16).max(1);
    let head_count_kv = kv_u64("attention.head_count_kv", head_count as u64).max(1);
    let default_hd = (embedding_length / head_count).max(1) as u64;
    let key_length = kv_u64("attention.key_length", default_hd);
    let value_length = kv_u64("attention.value_length", key_length as u64);

    let vocab_size = if !vocab_tokens.is_empty() {
        vocab_tokens.len()
    } else if let Some(embd) = tensor_index.get("token_embd.weight") {
        embd.dims.get(1).copied().unwrap_or(32_000) as usize
    } else {
        kv_u64("vocab_size", 32_000)
    };

    let bos_token_id = merged_kvs
        .get("tokenizer.ggml.bos_token_id")
        .and_then(GgufVal::as_u64)
        .unwrap_or(1) as u32;
    let eos_token_id = merged_kvs
        .get("tokenizer.ggml.eos_token_id")
        .and_then(GgufVal::as_u64)
        .unwrap_or(2) as u32;

    let recurrent_layers = match merged_kvs.get(&format!("{prefix}.attention.recurrent_layers")) {
        Some(GgufVal::ArrBool(v)) => v.clone(),
        _ => Vec::new(),
    };
    let compress_ratios = match merged_kvs.get(&format!("{prefix}.attention.compress_ratios")) {
        Some(GgufVal::ArrU32(v)) => v.clone(),
        Some(GgufVal::ArrI32(v)) => v.iter().map(|&x| x.max(0) as u32).collect(),
        _ => Vec::new(),
    };
    let mut rope_sections = [0u32; 4];
    if let Some(GgufVal::ArrI32(v)) = merged_kvs.get(&format!("{prefix}.rope.dimension_sections")) {
        for (i, &x) in v.iter().take(4).enumerate() {
            rope_sections[i] = x.max(0) as u32;
        }
    } else if let Some(GgufVal::ArrU32(v)) =
        merged_kvs.get(&format!("{prefix}.rope.dimension_sections"))
    {
        for (i, &x) in v.iter().take(4).enumerate() {
            rope_sections[i] = x;
        }
    }

    let hc_count = kv_u64("hyper_connection.count", 0) as u32;
    let hyper_connection = if hc_count > 1 {
        Some(HyperConnSpec {
            count: hc_count,
            low_rank: kv_u64("hyper_connection.low_rank", 256) as u32,
        })
    } else {
        None
    };

    let ple_layers = match merged_kvs.get(&format!("{prefix}.ple.layers")) {
        Some(GgufVal::ArrU32(v)) => v.clone(),
        Some(GgufVal::ArrI32(v)) => v.iter().map(|&x| x.max(0) as u32).collect(),
        _ => Vec::new(),
    };
    let ple = if !ple_layers.is_empty() {
        let to_u64_vec = |key: &str| -> Vec<u64> {
            match merged_kvs.get(key) {
                Some(GgufVal::ArrU64(v)) => v.clone(),
                Some(GgufVal::ArrU32(v)) => v.iter().map(|&x| x as u64).collect(),
                Some(GgufVal::ArrI32(v)) => v.iter().map(|&x| x.max(0) as u64).collect(),
                _ => Vec::new(),
            }
        };
        Some(PleSpec {
            layers: ple_layers,
            ngram_size: kv_u64("ple.ngram_size", 3) as u32,
            heads_per_ngram: kv_u64("ple.heads_per_ngram", 8) as u32,
            conv_kernel: kv_u64("ple.conv_kernel", 4) as u32,
            embd_dim: kv_u64("embedding_length_per_layer_input", 128) as u32,
            eos_token_id: kv_u64("ple.eos_token_id", eos_token_id as u64) as u32,
            image_token_id: kv_u64("ple.image_token_id", 0) as u32,
            layer_multipliers: to_u64_vec(&format!("{prefix}.ple.layer_multipliers")),
            head_offsets: to_u64_vec(&format!("{prefix}.ple.head_offsets")),
            head_vocab_sizes: to_u64_vec(&format!("{prefix}.ple.head_vocab_sizes")),
        })
    } else {
        None
    };

    let engram_layers = match merged_kvs.get(&format!("{prefix}.engram.layers")) {
        Some(GgufVal::ArrU32(v)) => v.clone(),
        Some(GgufVal::ArrI32(v)) => v.iter().map(|&x| x.max(0) as u32).collect(),
        _ => Vec::new(),
    };
    let engram = if !engram_layers.is_empty() {
        Some(EngramSpec {
            layers: engram_layers,
            ngram_size: kv_u64("engram.ngram_size", 3) as u32,
            num_heads: kv_u64("engram.num_heads", 8) as u32,
            table_dim: kv_u64("engram.dim", 128) as u32,
            vocab_primes: Vec::new(),
        })
    } else {
        None
    };

    let hyper = ModelHyperParams {
        arch,
        raw_arch_name: raw_arch.clone(),
        model_name,
        vocab_size,
        block_count,
        backbone_blocks,
        nextn_predict_layers: nextn,
        context_length: kv_u64("context_length", 32_768),
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        feed_forward_length: kv_u64("feed_forward_length", embedding_length as u64 * 4),
        expert_count: kv_u64("expert_count", 0),
        expert_used_count: kv_u64("expert_used_count", 0),
        expert_ffn_length: kv_u64("expert_feed_forward_length", 0),
        shared_ffn_length: kv_u64("expert_shared_feed_forward_length", 0),
        rope_dim: kv_u64("rope.dimension_count", key_length as u64),
        rope_freq_base: kv_f32("rope.freq_base", 10_000.0),
        rope_sections,
        rms_eps: kv_f32("attention.layer_norm_rms_epsilon", 1e-6),
        ssm_conv_kernel: kv_u64("ssm.conv_kernel", 4),
        ssm_state_size: kv_u64("ssm.state_size", 128),
        ssm_group_count: kv_u64("ssm.group_count", 16),
        ssm_time_step_rank: kv_u64("ssm.time_step_rank", 32),
        ssm_inner_size: kv_u64("ssm.inner_size", 4096),
        recurrent_layers,
        full_attention_interval: kv_u64("full_attention_interval", 4),
        indexer_head_count: kv_u64("attention.indexer.head_count", 0),
        indexer_key_length: kv_u64("attention.indexer.key_length", 0),
        indexer_top_k: kv_u64("attention.indexer.top_k", 0),
        compress_ratios,
        kv_lora_rank: kv_u64("attention.kv_lora_rank", 0),
        q_lora_rank: kv_u64("attention.q_lora_rank", 0),
        leading_dense_blocks: kv_u64("leading_dense_block_count", 0),
        hyper_connection,
        ple,
        engram,
    };

    let (tokenizer, chat_template) = if load_vocab {
        if let Some(primary) = shards.first() {
            match GgufHeader::from_file(&primary.path) {
                Ok(hdr) => {
                    let tmpl = ChatTemplateKind::detect_from_header(&hdr);
                    let tok = GgufTokenizer::from_gguf_header(&hdr).ok();
                    (tok, tmpl)
                }
                Err(_) => (None, ChatTemplateKind::ChatMl),
            }
        } else {
            (None, ChatTemplateKind::ChatMl)
        }
    } else {
        (None, ChatTemplateKind::ChatMl)
    };

    Ok(DiscoveredGgufModel {
        shards,
        hyper,
        tensor_index,
        vocab_tokens,
        tokenizer,
        chat_template,
        bos_token_id,
        eos_token_id,
        total_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_minimal_gguf_shard(
        split_no: u32,
        split_count: u32,
        tensor_name: &str,
        extra_meta: bool,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        let kv_cnt: u64 = if extra_meta { 6 } else { 2 };
        buf.extend_from_slice(&kv_cnt.to_le_bytes());

        // split.no / split.count
        write_gguf_str(&mut buf, "split.no");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&split_no.to_le_bytes());

        write_gguf_str(&mut buf, "split.count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&split_count.to_le_bytes());

        if extra_meta {
            write_gguf_str(&mut buf, "general.architecture");
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_str(&mut buf, "qwen3");

            write_gguf_str(&mut buf, "general.name");
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_str(&mut buf, "Qwen3-Test-Split");

            write_gguf_str(&mut buf, "qwen3.block_count");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&4u32.to_le_bytes());

            write_gguf_str(&mut buf, "qwen3.embedding_length");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&256u32.to_le_bytes());
        }

        // Tensor header
        write_gguf_str(&mut buf, tensor_name);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&256u64.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0

        // Pad to 32-byte alignment
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf
    }

    #[test]
    fn discovers_and_merges_multi_shard_ollama_style_blobs() {
        let dir = std::env::temp_dir().join(format!(
            "oflo-engine-split-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        // Write shard 1 first with an Ollama-like sha256-* name (no .gguf extension)
        let s1 = build_minimal_gguf_shard(1, 2, "blk.3.ffn_down.weight", false);
        let mut f1 = File::create(dir.join("sha256-aaaa1111")).expect("create s1");
        f1.write_all(&s1).expect("write s1");

        let s0 = build_minimal_gguf_shard(0, 2, "token_embd.weight", true);
        let mut f0 = File::create(dir.join("sha256-bbbb2222")).expect("create s0");
        f0.write_all(&s0).expect("write s0");

        let model = discover_and_parse_gguf(&dir, true).expect("discover split dir");
        assert_eq!(model.shards.len(), 2);
        assert_eq!(model.shards[0].split_no, 0);
        assert_eq!(model.shards[1].split_no, 1);
        assert_eq!(model.hyper.arch, ModelArchKind::Qwen3);
        assert_eq!(model.hyper.block_count, 4);
        assert_eq!(model.hyper.embedding_length, 256);
        assert!(model.tensor_index.contains_key("token_embd.weight"));
        assert!(model.tensor_index.contains_key("blk.3.ffn_down.weight"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_real_on_disk_qwen4_35b_a3b_when_present() {
        let qwen4_dir = Path::new(
            r"D:\OfloClusterWorker\model-cache\sha2567ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265",
        );
        if !qwen4_dir.is_dir() {
            return;
        }
        let discovered = discover_and_parse_gguf(qwen4_dir, false).expect("parse real Qwen4-35B");
        assert_eq!(discovered.shards.len(), 2);
        assert_eq!(discovered.shards[0].split_no, 0);
        assert_eq!(discovered.shards[1].split_no, 1);
        assert_eq!(discovered.tensor_index.len(), 912);
        assert_eq!(discovered.hyper.arch, ModelArchKind::Qwen4Exp);
        assert_eq!(discovered.hyper.block_count, 41);
        assert_eq!(discovered.hyper.backbone_blocks, 40);
        assert_eq!(discovered.hyper.num_recurrent_layers(), 30);
        assert_eq!(discovered.hyper.num_attention_layers(), 10);
        assert_eq!(discovered.hyper.vocab_size, 248_320);
        assert_eq!(discovered.hyper.expert_count, 256);
        assert_eq!(discovered.hyper.expert_used_count, 8);
        assert!(discovered.hyper.ple.as_ref().is_some_and(|p| p.head_offsets.len() == 16));
        assert!(discovered.tensor_index.contains_key("per_layer_token_embd.weight"));

        // Verify RTX 5080 16,303 MiB budget compiles with 0 MiB WDDM spill and p_nvme == 0.
        let rtx5080 = crate::graph_compile::HardwareBudgetSpec {
            device_name: "RTX 5080 16GB".into(),
            total_vram_bytes: 16_303 * 1024 * 1024,
            wddm_headroom_bytes: 1_403 * 1024 * 1024,
            pinned_ram_budget_bytes: 24 * 1024 * 1024 * 1024,
            has_cuda: true,
            has_avx512: true,
            max_context_tokens: 65_536,
            ..crate::graph_compile::HardwareBudgetSpec::default()
        };
        let plan = crate::graph_compile::compile_execution_plan(discovered.hyper, &rtx5080, &[]);
        assert_eq!(plan.memory.wddm_spill_bytes, 0);
        assert!(plan.memory.experts_per_layer_in_vram > 100);
        assert_eq!(plan.memory.experts_per_layer_on_nvme, 0);
        assert!(plan.pre_layer0_ple_prefetch);
        assert!(plan.mtp_enabled);
    }
}
