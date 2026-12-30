//! Zero-allowlist GGUF geometry extraction, MLA/GQA KV math, and benchmark model presets.

use crate::cluster::models::MoEModelProfile;
use crate::gguf;
use crate::models::GgufHeaderInfo;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

const MIB: f64 = 1024.0 * 1024.0;
const GIB: u64 = 1024 * 1024 * 1024;
/// Windows `MapViewOfFile` requires 64 KiB allocation granularity alignment.
pub const WINDOWS_MMAP_GRANULARITY: u64 = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ExternalLookupKind {
    Engram,
    PerLayerEmbedding,
}

/// Exact file byte range of an Engram or Per-Layer Embedding (PLE) tensor inside a GGUF shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TensorFileSpan {
    pub shard_index: u16,
    pub shard_path: PathBuf,
    pub tensor_name: String,
    /// Exact byte offset inside `shard_path` (`data_section_offset + tensor_rel_offset`).
    pub file_offset: u64,
    /// 64 KiB-aligned base offset safe for Windows `MapViewOfFile`.
    pub aligned_map_offset: u64,
    /// Byte delta from `aligned_map_offset` to `file_offset`.
    pub aligned_lead_bytes: u64,
    pub byte_len: u64,
    pub kind: ExternalLookupKind,
}

impl TensorFileSpan {
    pub fn new(
        shard_index: u16,
        shard_path: PathBuf,
        tensor_name: String,
        file_offset: u64,
        byte_len: u64,
        kind: ExternalLookupKind,
    ) -> Self {
        let aligned_map_offset = (file_offset / WINDOWS_MMAP_GRANULARITY) * WINDOWS_MMAP_GRANULARITY;
        let aligned_lead_bytes = file_offset.saturating_sub(aligned_map_offset);
        Self {
            shard_index,
            shard_path,
            tensor_name,
            file_offset,
            aligned_map_offset,
            aligned_lead_bytes,
            byte_len,
            kind,
        }
    }
}

/// Per-layer byte breakdown parsed from GGUF tensor tables (eliminating uniform-layer approximations).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct LayerTensorBytes {
    pub layer_index: u32,
    pub attention_and_shared_bytes: u64,
    pub routed_expert_bytes: u64,
    pub dense_ffn_bytes: u64,
    pub is_linear_or_ssm: bool,
}

impl LayerTensorBytes {
    pub fn total_bytes(&self) -> u64 {
        self.attention_and_shared_bytes
            .saturating_add(self.routed_expert_bytes)
            .saturating_add(self.dense_ffn_bytes)
    }

    pub fn non_expert_bytes(&self) -> u64 {
        self.attention_and_shared_bytes
            .saturating_add(self.dense_ffn_bytes)
    }
}

/// Zero-allowlist model geometry parsed strictly from GGUF metadata and shard tensor tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct StrataModelGeometry {
    pub model_id: String,
    pub model_digest: String,
    pub architecture: String,
    pub quantization: String,
    pub total_params_b: f64,
    pub active_params_b: f64,
    pub total_layers: u32,
    pub leading_dense_layers: u32,
    pub moe_layer_count: u32,
    pub dense_ffn_layer_count: u32,
    pub kv_layer_count: u32,
    pub native_context_length: u32,
    pub embedding_length: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    /// MLA compressed KV latent rank (`*.attention.kv_lora_rank`; 0 for GQA/MHA).
    pub kv_lora_rank: u32,
    /// MLA RoPE dimension (`*.rope.dimension_count` or `qk_rope_head_dim`).
    pub rope_dim: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub expert_shared_count: u32,
    pub has_recurrent_ssm: bool,
    pub has_sparse_attn: bool,
    pub has_mtp_tensors: bool,
    pub has_engram: bool,
    pub has_ple: bool,
    pub has_chat_template: bool,
    pub total_model_bytes: u64,
    pub embd_and_output_bytes: u64,
    pub dense_attn_shared_bytes: u64,
    pub dense_ffn_bytes: u64,
    pub routed_expert_bytes: u64,
    pub engram_bytes: u64,
    pub ple_bytes: u64,
    pub engram_lookup_bytes_per_token: u64,
    pub per_layer: Vec<LayerTensorBytes>,
    pub lookup_spans: Vec<TensorFileSpan>,
}

impl StrataModelGeometry {
    pub fn is_moe(&self) -> bool {
        self.expert_count > 1 && self.expert_used_count > 0 && self.routed_expert_bytes > 0
    }

    pub fn is_dense_only(&self) -> bool {
        !self.is_moe()
    }

    pub fn is_mla(&self) -> bool {
        self.kv_lora_rank > 0
    }

    pub fn is_hybrid_recurrent(&self) -> bool {
        self.has_recurrent_ssm || self.kv_layer_count < self.total_layers
    }

    /// Total non-expert backbone bytes (`embd + output + attention + shared + dense_ffn`).
    pub fn non_expert_bytes(&self) -> u64 {
        self.embd_and_output_bytes
            .saturating_add(self.dense_attn_shared_bytes)
            .saturating_add(self.dense_ffn_bytes)
    }

    /// Backbone bytes excluding external O(1) Engram / PLE lookup tables.
    pub fn backbone_bytes(&self) -> u64 {
        self.non_expert_bytes()
            .saturating_add(self.routed_expert_bytes)
    }

    pub fn external_lookup_bytes(&self) -> u64 {
        self.engram_bytes.saturating_add(self.ple_bytes)
    }

    pub fn has_external_lookup_tables(&self) -> bool {
        self.has_engram || self.has_ple || self.external_lookup_bytes() > 0
    }

    /// Exact KV cache bytes per token, supporting both MLA (`kv_lora_rank + rope_dim`) and GQA/MHA.
    pub fn kv_bytes_per_token(&self, kv_type: &str) -> f64 {
        let qf = kv_quant_bytes_per_elem(kv_type);
        let kv_layers = self.kv_layer_count.max(1) as f64;
        if self.is_mla() {
            let latent = (self.kv_lora_rank + self.rope_dim.max(64)) as f64;
            kv_layers * latent * qf
        } else {
            let heads = self.head_count_kv.max(1) as f64;
            let dim_k = self.head_dim_k.max(32) as f64;
            let dim_v = self.head_dim_v.max(32) as f64;
            kv_layers * heads * (dim_k + dim_v) * qf
        }
    }

    /// Exact sum of layer bytes across `[start..end)` using per-layer measurements when populated.
    pub fn layer_range_bytes(&self, start: u32, end: u32) -> (u64, u64, u64) {
        let lo = start.min(self.total_layers);
        let hi = end.min(self.total_layers);
        if lo >= hi {
            return (0, 0, 0);
        }
        if self.per_layer.len() as u32 >= self.total_layers && !self.per_layer.is_empty() {
            let mut non_exp = 0u64;
            let mut routed = 0u64;
            let mut dense_ffn = 0u64;
            for idx in lo..hi {
                if let Some(l) = self.per_layer.get(idx as usize) {
                    non_exp = non_exp.saturating_add(l.attention_and_shared_bytes);
                    routed = routed.saturating_add(l.routed_expert_bytes);
                    dense_ffn = dense_ffn.saturating_add(l.dense_ffn_bytes);
                }
            }
            return (non_exp, routed, dense_ffn);
        }
        let count = (hi - lo) as u64;
        let total_l = self.total_layers.max(1) as u64;
        let per_attn = self.dense_attn_shared_bytes / total_l;
        let per_routed = self.routed_expert_bytes / total_l;
        let per_ffn = self.dense_ffn_bytes / total_l;
        (
            per_attn.saturating_mul(count),
            per_routed.saturating_mul(count),
            per_ffn.saturating_mul(count),
        )
    }

    /// Active FP16 activation vector bytes transferred across one stage boundary per token.
    pub fn activation_bytes_per_token(&self) -> u64 {
        (self.embedding_length.max(2048) as u64).saturating_mul(2)
    }
}

pub fn normalize_kv_cache_mode(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => "auto",
        "f16" | "fp16" | "bf16" => "f16",
        "q4_0" | "q4_1" => "q4_0",
        "q8_0" => "q8_0",
        _ => "q8_0",
    }
}

pub fn resolve_concrete_kv_fallback(
    resolved_kv: Option<&str>,
    requested_kv: Option<&str>,
) -> &'static str {
    for cand in [resolved_kv, requested_kv].into_iter().flatten() {
        match cand.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "bf16" => return "f16",
            "q4_0" | "q4_1" => return "q4_0",
            "q8_0" => return "q8_0",
            _ => {}
        }
    }
    "q8_0"
}

pub fn clamp_manual_context(requested_tokens: i32, native_ctx: i32) -> i32 {
    let max_allowed = native_ctx.clamp(4096, 131_072);
    let clamped = requested_tokens.clamp(4096, max_allowed);
    ((clamped / 4096) * 4096).max(4096)
}

pub fn kv_quant_bytes_per_elem(kv_type: &str) -> f64 {
    match resolve_concrete_kv_fallback(Some(kv_type), None) {
        "f16" => 2.0,
        "q4_0" => 0.5625,
        _ => 1.0625,
    }
}

/// Computes exact KV cache bytes per token from `GgufHeaderInfo` (supporting both MLA and GQA).
pub fn kv_bytes_per_token(gguf: Option<&GgufHeaderInfo>, kv_type: &str) -> f64 {
    let qf = kv_quant_bytes_per_elem(kv_type);
    let kv_layers = gguf
        .map(|g| g.kv_layer_count.max(1))
        .unwrap_or(32) as f64;
    if let Some(g) = gguf {
        if g.kv_lora_rank > 0 {
            let latent = (g.kv_lora_rank + g.rope_dim.max(64)) as f64;
            return kv_layers * latent * qf;
        }
    }
    let kv_heads = gguf.map(|g| g.head_count_kv.max(1)).unwrap_or(8) as f64;
    let dim_k = gguf.map(|g| g.head_dim_k.max(32)).unwrap_or(128) as f64;
    let dim_v = gguf.map(|g| g.head_dim_v.max(32)).unwrap_or(dim_k as i32) as f64;
    kv_layers * kv_heads * (dim_k + dim_v) * qf
}

/// Estimates KV cache MiB for a single worker with `slots * ctx_per_slot` tokens.
pub fn estimate_worker_kv_cache_mb(
    gguf: Option<&GgufHeaderInfo>,
    kv_type: &str,
    slots: u32,
    ctx_per_slot: u32,
) -> u64 {
    let total_tokens = (slots.max(1) as f64) * (ctx_per_slot.max(4096) as f64);
    let bytes = kv_bytes_per_token(gguf, kv_type) * total_tokens;
    (bytes / MIB).ceil().max(64.0) as u64
}

/// Builds `StrataModelGeometry` from an already-parsed `GgufHeaderInfo` plus total disk bytes.
pub fn from_gguf_header_and_bytes(
    model_id: &str,
    digest: &str,
    hdr: &GgufHeaderInfo,
    total_file_bytes: Option<u64>,
) -> StrataModelGeometry {
    let layers = hdr.block_count.max(1) as u32;
    let kv_layers = hdr.kv_layer_count.max(1).min(hdr.block_count.max(1)) as u32;
    let head_count = hdr.head_count.max(1) as u32;
    let head_count_kv = hdr.head_count_kv.max(1) as u32;
    let head_dim_k = hdr.head_dim_k.max(32) as u32;
    let head_dim_v = hdr.head_dim_v.max(32) as u32;
    let emb_len = if hdr.embedding_length > 0 {
        hdr.embedding_length as u32
    } else {
        head_count.saturating_mul(head_dim_k).max(2048)
    };
    let expert_count = hdr.expert_count.max(0) as u32;
    let expert_used_count = if expert_count > 1 {
        hdr.expert_used_count.max(1) as u32
    } else {
        0
    };
    let leading_dense = hdr.leading_dense_block_count.max(0) as u32;
    let summed = hdr
        .engram_bytes
        .saturating_add(hdr.ple_bytes)
        .saturating_add(hdr.routed_expert_bytes)
        .saturating_add(hdr.non_expert_bytes);

    let scale = match total_file_bytes {
        Some(total) if summed > 0 && total > summed.saturating_mul(2) => {
            total as f64 / summed as f64
        }
        _ => 1.0,
    };

    let stale_moe_header =
        expert_count > 1 && hdr.routed_expert_bytes == 0 && total_file_bytes.unwrap_or(0) > 0;
    let (engram_bytes, ple_bytes, routed_expert_bytes, non_expert_total, dense_ffn_bytes, embd_out) =
        if summed > 0 && !stale_moe_header {
            let e_b = (hdr.engram_bytes as f64 * scale).round() as u64;
            let p_b = (hdr.ple_bytes as f64 * scale).round() as u64;
            let r_b = (hdr.routed_expert_bytes as f64 * scale).round() as u64;
            // token_embd.weight and output.weight appear once across all shards, never once per shard.
            let eo = hdr.embd_and_output_bytes;
            let non_exp_without_eo = hdr.non_expert_bytes.saturating_sub(eo);
            let n_b = ((non_exp_without_eo as f64 * scale).round() as u64).saturating_add(eo);
            let d_ffn = (hdr.dense_ffn_bytes as f64 * scale).round() as u64;
            (e_b, p_b, r_b, n_b, d_ffn, eo)
        } else {
            let total = total_file_bytes.unwrap_or(0);
            if expert_count > 1 {
                let r_b = ((total as f64) * 0.88).round() as u64;
                let n_b = total.saturating_sub(r_b);
                let eo = ((n_b as f64) * 0.25).round() as u64;
                (0, 0, r_b, n_b, 0, eo)
            } else {
                let d_ffn = ((total as f64) * 0.66).round() as u64;
                let eo = ((total as f64) * 0.10).round() as u64;
                (0, 0, 0, total, d_ffn, eo)
            }
        };

    let dense_attn_shared_bytes = non_expert_total
        .saturating_sub(dense_ffn_bytes)
        .saturating_sub(embd_out);
    let total_model_bytes = non_expert_total
        .saturating_add(routed_expert_bytes)
        .saturating_add(engram_bytes)
        .saturating_add(ple_bytes)
        .max(total_file_bytes.unwrap_or(0));

    let total_params_b = if hdr.param_billions_est > 0.0 && scale <= 1.15 {
        hdr.param_billions_est
    } else if total_model_bytes > 0 {
        gguf::estimate_param_billions(total_model_bytes as i64, &hdr.quantization)
    } else {
        0.0
    };
    let active_params_b = if expert_count > 1 && total_model_bytes > 0 {
        let active_bytes = non_expert_total.saturating_add(
            ((routed_expert_bytes as f64) * (expert_used_count as f64 / expert_count as f64))
                .round() as u64,
        );
        let ratio = (active_bytes as f64 / total_model_bytes.max(1) as f64).clamp(0.02, 1.0);
        ((total_params_b * ratio) * 10.0).round() / 10.0
    } else {
        total_params_b
    };

    let per_layer: Vec<LayerTensorBytes> = if !hdr.per_layer.is_empty() && (scale - 1.0).abs() < 0.05 {
        hdr.per_layer.clone()
    } else {
        synthesize_per_layer(
            layers,
            leading_dense,
            dense_attn_shared_bytes,
            routed_expert_bytes,
            dense_ffn_bytes,
            kv_layers,
        )
    };
    let moe_layer_count = per_layer
        .iter()
        .filter(|l| l.routed_expert_bytes > 0)
        .count() as u32;
    let dense_ffn_layer_count = per_layer
        .iter()
        .filter(|l| l.dense_ffn_bytes > 0 && l.routed_expert_bytes == 0)
        .count() as u32;
    let arch_low = hdr.architecture.to_ascii_lowercase();
    let id_low = model_id.to_ascii_lowercase();
    let has_engram = hdr.has_engram_tensors
        || engram_bytes > 0
        || arch_low.contains("deepseek4")
        || id_low.contains("deepseek-v4")
        || id_low.contains("deepseek_v4");
    let has_ple = hdr.has_ple_tensors || ple_bytes > 0;

    StrataModelGeometry {
        model_id: model_id.to_string(),
        model_digest: digest.to_string(),
        architecture: hdr.architecture.clone(),
        quantization: hdr.quantization.clone(),
        total_params_b,
        active_params_b,
        total_layers: layers,
        leading_dense_layers: leading_dense,
        moe_layer_count: if expert_count > 1 {
            moe_layer_count.max(layers.saturating_sub(leading_dense))
        } else {
            0
        },
        dense_ffn_layer_count,
        kv_layer_count: kv_layers,
        native_context_length: hdr.context_length.max(4096) as u32,
        embedding_length: emb_len,
        head_count,
        head_count_kv,
        head_dim_k,
        head_dim_v,
        kv_lora_rank: hdr.kv_lora_rank.max(0) as u32,
        rope_dim: hdr.rope_dim.max(0) as u32,
        expert_count,
        expert_used_count,
        expert_shared_count: hdr.expert_shared_count.max(0) as u32,
        has_recurrent_ssm: kv_layers < layers,
        has_sparse_attn: hdr.has_sparse_attn,
        has_mtp_tensors: hdr.has_mtp_tensors,
        has_engram,
        has_ple,
        has_chat_template: hdr.has_chat_template,
        total_model_bytes,
        embd_and_output_bytes: embd_out,
        dense_attn_shared_bytes,
        dense_ffn_bytes,
        routed_expert_bytes,
        engram_bytes,
        ple_bytes,
        engram_lookup_bytes_per_token: if has_engram { 65_536 } else { 0 },
        per_layer,
        lookup_spans: hdr.lookup_spans.clone(),
    }
}

fn synthesize_per_layer(
    layers: u32,
    leading_dense: u32,
    attn_shared_bytes: u64,
    routed_bytes: u64,
    dense_ffn_bytes: u64,
    kv_layers: u32,
) -> Vec<LayerTensorBytes> {
    let l_total = layers.max(1);
    let dense_n = leading_dense.min(l_total);
    let moe_n = l_total.saturating_sub(dense_n).max(1);
    let per_attn = attn_shared_bytes / l_total as u64;
    let per_routed = if routed_bytes > 0 {
        routed_bytes / moe_n as u64
    } else {
        0
    };
    let per_ffn = if dense_ffn_bytes > 0 {
        if dense_n > 0 && routed_bytes > 0 {
            dense_ffn_bytes / dense_n as u64
        } else {
            dense_ffn_bytes / l_total as u64
        }
    } else {
        0
    };
    let linear_count = l_total.saturating_sub(kv_layers);
    let mut out = Vec::with_capacity(l_total as usize);
    for idx in 0..l_total {
        let is_dense_slot = routed_bytes == 0 || idx < dense_n;
        out.push(LayerTensorBytes {
            layer_index: idx,
            attention_and_shared_bytes: per_attn,
            routed_expert_bytes: if is_dense_slot { 0 } else { per_routed },
            dense_ffn_bytes: if is_dense_slot { per_ffn } else { 0 },
            is_linear_or_ssm: idx < linear_count,
        });
    }
    out
}

type MultiShardCacheKey = Vec<(PathBuf, u64, Option<SystemTime>)>;

fn multi_shard_geometry_cache() -> &'static Mutex<FxHashMap<MultiShardCacheKey, StrataModelGeometry>> {
    static CACHE: OnceLock<Mutex<FxHashMap<MultiShardCacheKey, StrataModelGeometry>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(FxHashMap::default()))
}

/// Parses and caches multi-shard GGUF geometry strictly from GGUF headers/tensor tables.
pub fn from_gguf_paths<P: AsRef<Path>>(
    model_id: &str,
    digest: &str,
    paths: &[P],
) -> Option<StrataModelGeometry> {
    if paths.is_empty() {
        return None;
    }
    let mut key: MultiShardCacheKey = Vec::with_capacity(paths.len());
    let mut total_bytes = 0u64;
    for p in paths {
        let pb = p.as_ref().to_path_buf();
        let meta = fs::metadata(&pb).ok()?;
        total_bytes = total_bytes.saturating_add(meta.len());
        key.push((pb, meta.len(), meta.modified().ok()));
    }
    if let Ok(guard) = multi_shard_geometry_cache().lock() {
        if let Some(hit) = guard.get(&key) {
            let mut cloned = hit.clone();
            cloned.model_id = model_id.to_string();
            cloned.model_digest = digest.to_string();
            return Some(cloned);
        }
    }

    let mut merged: Option<GgufHeaderInfo> = None;
    let mut all_spans: Vec<TensorFileSpan> = Vec::new();
    let mut layer_map: FxHashMap<u32, LayerTensorBytes> = FxHashMap::default();

    for (shard_idx, p) in paths.iter().enumerate() {
        let Some(hdr) = gguf::read_gguf_header_from_path(p.as_ref()) else {
            continue;
        };
        for l in &hdr.per_layer {
            let entry = layer_map
                .entry(l.layer_index)
                .or_insert_with(|| LayerTensorBytes {
                    layer_index: l.layer_index,
                    ..Default::default()
                });
            entry.attention_and_shared_bytes = entry
                .attention_and_shared_bytes
                .saturating_add(l.attention_and_shared_bytes);
            entry.routed_expert_bytes = entry
                .routed_expert_bytes
                .saturating_add(l.routed_expert_bytes);
            entry.dense_ffn_bytes = entry.dense_ffn_bytes.saturating_add(l.dense_ffn_bytes);
            entry.is_linear_or_ssm |= l.is_linear_or_ssm;
        }
        for mut sp in hdr.lookup_spans.clone() {
            sp.shard_index = shard_idx as u16;
            sp.shard_path = p.as_ref().to_path_buf();
            all_spans.push(sp);
        }
        match merged.as_mut() {
            None => {
                merged = Some(hdr);
            }
            Some(acc) => {
                acc.engram_bytes = acc.engram_bytes.saturating_add(hdr.engram_bytes);
                acc.ple_bytes = acc.ple_bytes.saturating_add(hdr.ple_bytes);
                acc.routed_expert_bytes = acc
                    .routed_expert_bytes
                    .saturating_add(hdr.routed_expert_bytes);
                acc.non_expert_bytes = acc.non_expert_bytes.saturating_add(hdr.non_expert_bytes);
                acc.dense_ffn_bytes = acc.dense_ffn_bytes.saturating_add(hdr.dense_ffn_bytes);
                acc.embd_and_output_bytes = acc
                    .embd_and_output_bytes
                    .saturating_add(hdr.embd_and_output_bytes);
                acc.has_engram_tensors |= hdr.has_engram_tensors;
                acc.has_ple_tensors |= hdr.has_ple_tensors;
                acc.has_mtp_tensors |= hdr.has_mtp_tensors;
                acc.has_sparse_attn |= hdr.has_sparse_attn;
                acc.has_chat_template |= hdr.has_chat_template;
                if acc.kv_lora_rank == 0 && hdr.kv_lora_rank > 0 {
                    acc.kv_lora_rank = hdr.kv_lora_rank;
                }
                if acc.rope_dim == 0 && hdr.rope_dim > 0 {
                    acc.rope_dim = hdr.rope_dim;
                }
                for n in hdr.engram_tensor_names {
                    if acc.engram_tensor_names.len() < 256 && !acc.engram_tensor_names.contains(&n) {
                        acc.engram_tensor_names.push(n);
                    }
                }
            }
        }
    }

    let mut hdr = merged?;
    if !layer_map.is_empty() {
        let mut layers: Vec<LayerTensorBytes> = layer_map.into_values().collect();
        layers.sort_by_key(|l| l.layer_index);
        hdr.per_layer = layers;
    }
    hdr.lookup_spans = all_spans;
    let geom = from_gguf_header_and_bytes(model_id, digest, &hdr, Some(total_bytes));
    if let Ok(mut guard) = multi_shard_geometry_cache().lock() {
        if guard.len() > 64 {
            guard.clear();
        }
        guard.insert(key, geom.clone());
    }
    Some(geom)
}

/// Built-in reference presets for offline `oflo-mcp strata plan` / Roofline forecasting.
/// Never used as a runtime allowlist: real GGUF files always parse directly via `from_gguf_paths`.
pub fn preset_by_name(name: &str) -> Option<StrataModelGeometry> {
    let key = name.trim().to_ascii_lowercase();
    match key.as_str() {
        "deepseek-v4.1-flash-1214:ud-iq1_s"
        | "deepseek-1214:iq1"
        | "deepseek-1214"
        | "deepseek-v4.1:iq1" => Some(preset_deepseek_1214(
            "deepseek-v4.1-flash-1214:ud-iq1_s",
            "UD-IQ1_S",
            2 * GIB,
            100 * GIB,
            80 * GIB,
            512 * 1024 * 1024,
        )),
        "deepseek-v4.1-flash-1214:ud-iq2_xxs"
        | "deepseek-v4.1-flash"
        | "deepseek-v4.1"
        | "deepseek-1214:iq2" => Some(preset_deepseek_1214(
            "deepseek-v4.1-flash-1214:ud-iq2_xxs",
            "UD-IQ2_XXS",
            2 * GIB,
            133 * GIB,
            110 * GIB,
            600 * 1024 * 1024,
        )),
        "deepseek-v4.1-flash-1214:q4_k_xl" | "deepseek-1214:q4" | "deepseek-v4.1:q4" => {
            Some(preset_deepseek_1214(
                "deepseek-v4.1-flash-1214:q4_k_xl",
                "Q4_K_XL",
                14 * GIB,
                271 * GIB,
                196 * GIB,
                (3.5 * GIB as f64) as u64,
            ))
        }
        "glm-4.5-air:iq4_xs" | "glm-4.5-air" => Some(StrataModelGeometry {
            model_id: "glm-4.5-air-106b:iq4_xs".to_string(),
            architecture: "glm4moe".to_string(),
            quantization: "IQ4_XS".to_string(),
            total_params_b: 106.0,
            active_params_b: 12.0,
            total_layers: 46,
            leading_dense_layers: 1,
            moe_layer_count: 45,
            dense_ffn_layer_count: 1,
            kv_layer_count: 46,
            native_context_length: 131_072,
            embedding_length: 4096,
            head_count: 96,
            head_count_kv: 8,
            head_dim_k: 128,
            head_dim_v: 128,
            expert_count: 128,
            expert_used_count: 8,
            expert_shared_count: 1,
            has_mtp_tensors: true,
            total_model_bytes: 58 * GIB,
            embd_and_output_bytes: 2 * GIB,
            dense_attn_shared_bytes: 5 * GIB,
            dense_ffn_bytes: GIB,
            routed_expert_bytes: 50 * GIB,
            per_layer: synthesize_per_layer(46, 1, 5 * GIB, 50 * GIB, GIB, 46),
            ..Default::default()
        }),
        "llama-4-scout:q4_k_m" | "llama-4-scout" => Some(StrataModelGeometry {
            model_id: "llama-4-scout-109b:q4_k_m".to_string(),
            architecture: "llama4".to_string(),
            quantization: "Q4_K_M".to_string(),
            total_params_b: 109.0,
            active_params_b: 17.0,
            total_layers: 48,
            moe_layer_count: 48,
            kv_layer_count: 48,
            native_context_length: 131_072,
            embedding_length: 5120,
            head_count: 40,
            head_count_kv: 8,
            head_dim_k: 128,
            head_dim_v: 128,
            expert_count: 16,
            expert_used_count: 1,
            expert_shared_count: 1,
            total_model_bytes: 65 * GIB,
            embd_and_output_bytes: 2 * GIB,
            dense_attn_shared_bytes: 8 * GIB,
            routed_expert_bytes: 55 * GIB,
            per_layer: synthesize_per_layer(48, 0, 8 * GIB, 55 * GIB, 0, 48),
            ..Default::default()
        }),
        _ => None,
    }
}

fn preset_deepseek_1214(
    model_id: &str,
    quant: &str,
    non_expert_bytes: u64,
    routed_expert_bytes: u64,
    engram_bytes: u64,
    embd_and_output_bytes: u64,
) -> StrataModelGeometry {
    let dense_attn_shared = non_expert_bytes.saturating_sub(embd_and_output_bytes);
    StrataModelGeometry {
        model_id: model_id.to_string(),
        model_digest: String::new(),
        architecture: "deepseek2".to_string(),
        quantization: quant.to_string(),
        total_params_b: 748.0,
        active_params_b: 16.0,
        total_layers: 40,
        leading_dense_layers: 0,
        moe_layer_count: 40,
        dense_ffn_layer_count: 0,
        kv_layer_count: 40,
        native_context_length: 1_048_576,
        embedding_length: 7168,
        head_count: 128,
        head_count_kv: 128,
        head_dim_k: 192,
        head_dim_v: 128,
        kv_lora_rank: 512,
        rope_dim: 64,
        expert_count: 384,
        expert_used_count: 6,
        expert_shared_count: 1,
        has_recurrent_ssm: false,
        has_sparse_attn: true,
        has_mtp_tensors: true,
        has_engram: true,
        has_ple: false,
        has_chat_template: true,
        total_model_bytes: non_expert_bytes + routed_expert_bytes + engram_bytes,
        embd_and_output_bytes,
        dense_attn_shared_bytes: dense_attn_shared,
        dense_ffn_bytes: 0,
        routed_expert_bytes,
        engram_bytes,
        ple_bytes: 0,
        engram_lookup_bytes_per_token: 65_536,
        per_layer: synthesize_per_layer(40, 0, dense_attn_shared, routed_expert_bytes, 0, 40),
        lookup_spans: Vec::new(),
    }
}

impl StrataModelGeometry {
    /// Converts a legacy [`MoEModelProfile`] into canonical [`StrataModelGeometry`].
    pub fn from_moe_model_profile(m: &MoEModelProfile) -> Self {
        let total_layers = m.total_layers.max(1);
        let is_moe = m.expert_count > 1;
        let non_exp = m.non_expert_bytes;
        let routed = m.routed_expert_bytes;
        let embd_out = (non_exp / 8).min(4 * GIB);
        let attn_shared = non_exp.saturating_sub(embd_out);
        let is_mla = m.architecture.to_ascii_lowercase().contains("deepseek");
        Self {
            model_id: m.model_id.clone(),
            model_digest: String::new(),
            architecture: m.architecture.clone(),
            quantization: m.quantization.clone(),
            total_params_b: m.total_params_b,
            active_params_b: m.active_params_b,
            total_layers,
            leading_dense_layers: 0,
            moe_layer_count: if is_moe { total_layers } else { 0 },
            dense_ffn_layer_count: if is_moe { 0 } else { total_layers },
            kv_layer_count: total_layers,
            native_context_length: 131_072,
            embedding_length: m.embedding_length.max(2048),
            head_count: if is_mla { 128 } else { 32 },
            head_count_kv: if is_mla { 128 } else { 8 },
            head_dim_k: if is_mla { 192 } else { 128 },
            head_dim_v: 128,
            kv_lora_rank: if is_mla { 512 } else { 0 },
            rope_dim: if is_mla { 64 } else { 0 },
            expert_count: m.expert_count,
            expert_used_count: m.expert_used_count,
            expert_shared_count: m.expert_shared_count,
            has_recurrent_ssm: m.architecture.to_ascii_lowercase().contains("qwen35")
                || m.architecture.to_ascii_lowercase().contains("qwen4"),
            has_sparse_attn: is_mla,
            has_mtp_tensors: m.has_mtp_tensors,
            has_engram: m.has_engram || m.engram_bytes > 0,
            has_ple: false,
            has_chat_template: true,
            total_model_bytes: m.total_model_bytes.max(non_exp + routed + m.engram_bytes),
            embd_and_output_bytes: embd_out,
            dense_attn_shared_bytes: attn_shared,
            dense_ffn_bytes: if is_moe { 0 } else { routed },
            routed_expert_bytes: if is_moe { routed } else { 0 },
            engram_bytes: m.engram_bytes,
            ple_bytes: 0,
            engram_lookup_bytes_per_token: m.engram_lookup_bytes_per_token,
            per_layer: synthesize_per_layer(
                total_layers,
                0,
                attn_shared,
                if is_moe { routed } else { 0 },
                if is_moe { 0 } else { routed },
                total_layers,
            ),
            lookup_spans: Vec::new(),
        }
    }

    /// Projects canonical [`StrataModelGeometry`] into [`MoEModelProfile`] for cluster DTO parity.
    pub fn to_moe_model_profile(&self) -> MoEModelProfile {
        MoEModelProfile {
            model_id: self.model_id.clone(),
            architecture: self.architecture.clone(),
            quantization: self.quantization.clone(),
            total_params_b: self.total_params_b,
            active_params_b: self.active_params_b,
            total_layers: self.total_layers,
            embedding_length: self.embedding_length,
            expert_count: self.expert_count,
            expert_used_count: self.expert_used_count,
            expert_shared_count: self.expert_shared_count,
            encoder_block_count: 0,
            has_engram: self.has_engram,
            engram_bytes: self.engram_bytes,
            backbone_bytes: self.backbone_bytes(),
            routed_expert_bytes: self.routed_expert_bytes,
            non_expert_bytes: self.non_expert_bytes(),
            total_model_bytes: self.total_model_bytes,
            activation_bytes_per_token: self.activation_bytes_per_token(),
            engram_lookup_bytes_per_token: self.engram_lookup_bytes_per_token,
            has_mtp_tensors: self.has_mtp_tensors,
            kv_layer_count: self.kv_layer_count,
            bytes_per_layer_routed: self.routed_expert_bytes / self.total_layers.max(1) as u64,
            bytes_per_layer_non_expert: self.non_expert_bytes() / self.total_layers.max(1) as u64,
            ..Default::default()
        }
    }
}

pub fn preset_deepseek_v4_1_flash_ud_iq2_xxs() -> MoEModelProfile {
    preset_by_name("deepseek-v4.1-flash-1214:ud-iq2_xxs")
        .expect("built-in deepseek preset")
        .to_moe_model_profile()
}

pub fn preset_qwen3_30b_a3b_iq4_xs() -> MoEModelProfile {
    MoEModelProfile {
        model_id: "qwen3-30b-a3b:iq4_xs".to_string(),
        architecture: "qwen3moe".to_string(),
        quantization: "IQ4_XS".to_string(),
        total_params_b: 30.5,
        active_params_b: 3.3,
        total_layers: 48,
        kv_layer_count: 48,
        embedding_length: 2048,
        expert_count: 128,
        expert_used_count: 8,
        expert_shared_count: 0,
        encoder_block_count: 0,
        has_engram: false,
        engram_bytes: 0,
        backbone_bytes: 17 * GIB,
        routed_expert_bytes: 15 * GIB,
        non_expert_bytes: 2 * GIB,
        total_model_bytes: 17 * GIB,
        bytes_per_layer_routed: (15 * GIB) / 48,
        bytes_per_layer_non_expert: (2 * GIB) / 48,
        activation_bytes_per_token: 4096,
        engram_lookup_bytes_per_token: 0,
        has_mtp_tensors: false,
        ..Default::default()
    }
}

pub fn preset_catalog_moe() -> Vec<MoEModelProfile> {
    let mut out = vec![
        preset_by_name("deepseek-v4.1-flash-1214:ud-iq1_s").unwrap().to_moe_model_profile(),
        preset_by_name("deepseek-v4.1-flash-1214:ud-iq2_xxs").unwrap().to_moe_model_profile(),
        preset_by_name("deepseek-v4.1-flash-1214:q4_k_xl").unwrap().to_moe_model_profile(),
        preset_by_name("glm-4.5-air:iq4_xs").unwrap().to_moe_model_profile(),
        preset_by_name("llama-4-scout:q4_k_m").unwrap().to_moe_model_profile(),
        preset_qwen3_30b_a3b_iq4_xs(),
    ];
    out.sort_by(|a, b| a.model_id.cmp(&b.model_id));
    out
}

pub fn find_moe_preset(query: &str) -> Option<MoEModelProfile> {
    if let Some(g) = preset_by_name(query) {
        return Some(g.to_moe_model_profile());
    }
    let q = query.trim().to_ascii_lowercase();
    preset_catalog_moe()
        .into_iter()
        .find(|p| p.model_id.to_ascii_lowercase().contains(&q))
}
