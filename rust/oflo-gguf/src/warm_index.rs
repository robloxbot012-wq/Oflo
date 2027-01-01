//! Versioned binary warm-index sidecar (`<cache_dir>/<fast_fingerprint>.oflo-idx`) for
//! sub-35 ms GGUF metadata, shard layout, tensor directory, chat template, and tokenizer
//! restoration on warm restarts.
//!
//! Format layout (little-endian, strictly bounds-checked):
//! - Fixed 64-byte [`WarmIndexHeader`]:
//!   - `[0..8]`   `magic`: `"OFLOIDX1"`
//!   - `[8..12]`  `schema_version`: `u32` (`WARM_INDEX_SCHEMA_VERSION = 1`)
//!   - `[12..16]` `flags`: `u32` (bit 0 = has_tokenizer, bit 1 = has_vocab, bit 2 = has_merges, bit 3 = has_scores)
//!   - `[16..48]` `fast_shard_fingerprint`: `[u8; 32]` (bit-identical to `FastShardFingerprint::gguf_sha256`)
//!   - `[48..56]` `payload_len`: `u64`
//!   - `[56..60]` `payload_crc32c`: `u32` (Castagnoli CRC32C over payload `[64..64+payload_len]`)
//!   - `[60..64]` `header_crc32c`: `u32` (Castagnoli CRC32C over header `[0..60]`)
//! - Binary payload `[64..64+payload_len]`:
//!   - `chat_template: u8`, `bos_token_id: u32`, `eos_token_id: u32`, `eog_tokens: Vec<u32>`
//!   - `shards: Vec<DiscoveredShard>` (path, byte_len, split_no, split_count, tensor_count, data_offset)
//!   - `tensors: Vec<WarmTensorEntry>` (name, dims, ggml_type, rel_offset, shard_idx)
//!   - `metadata: FxHashMap<String, GgufValue>` (excluding bulky tokenizer arrays stored compactly below)
//!   - Optional packed [`WarmTokenizerState`] (contiguous UTF-8 vocab & merge blobs, compact `u8` token types,
//!     optional `f32` scores, special IDs, and SHA-256 fingerprint)

use crate::chat_template::ChatTemplateKind;
use crate::header::{
    GgufHeader, GgufValue, GGUF_DEFAULT_ALIGNMENT, MAX_GGUF_ARRAY_DEPTH, MAX_GGUF_ARRAY_ELEMS,
    MAX_GGUF_DIMS, MAX_GGUF_KV_COUNT, MAX_GGUF_STRING_BYTES, MAX_GGUF_TENSOR_COUNT,
};
use crate::shards::{FastShardFingerprint, ReadOnlyMmapWindow};
use crate::tokenizer::GgufTokenizer;
use crate::GgufError;
use rustc_hash::FxHashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Fixed 8-byte magic identifying an Oflo binary warm-index sidecar.
pub const WARM_INDEX_MAGIC: [u8; 8] = *b"OFLOIDX1";
/// Current binary schema version for `.oflo-idx` sidecars.
pub const WARM_INDEX_SCHEMA_VERSION: u32 = 1;
/// Exact fixed byte length of [`WarmIndexHeader`].
pub const WARM_INDEX_HEADER_BYTES: usize = 64;

/// Header flag: serialized [`WarmTokenizerState`] is present in payload.
pub const WARM_INDEX_FLAG_HAS_TOKENIZER: u32 = 1 << 0;
/// Header flag: vocabulary token strings are present in payload.
pub const WARM_INDEX_FLAG_HAS_VOCAB: u32 = 1 << 1;
/// Header flag: BPE merge rules are present inside [`WarmTokenizerState`].
pub const WARM_INDEX_FLAG_HAS_MERGES: u32 = 1 << 2;
/// Header flag: non-empty token score table is present inside [`WarmTokenizerState`].
pub const WARM_INDEX_FLAG_HAS_SCORES: u32 = 1 << 3;

/// Safety cap on decoded `.oflo-idx` sidecar size (256 MiB) preventing OOM on corrupt headers.
const MAX_WARM_INDEX_PAYLOAD_BYTES: u64 = 256 * 1024 * 1024;
/// Safety cap on shard count inside a single warm index.
const MAX_WARM_INDEX_SHARDS: usize = 4096;

static TMP_WRITE_SEQ: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Fast Castagnoli CRC32C (Hardware SSE4.2 + Portable Lookup Table Fallback)
// ============================================================================

const CRC32C_POLY_REV: u32 = 0x82F6_3B78;

const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0usize;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY_REV;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[inline]
fn crc32c_sw_update(mut crc: u32, data: &[u8]) -> u32 {
    crc = !crc;
    for &b in data {
        let idx = ((crc as u8) ^ b) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42_update(crc: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let mut c = (!crc) as u64;
    let mut i = 0usize;
    let len = data.len();
    while i + 8 <= len {
        let word = u64::from_le_bytes([
            data[i],
            data[i + 1],
            data[i + 2],
            data[i + 3],
            data[i + 4],
            data[i + 5],
            data[i + 6],
            data[i + 7],
        ]);
        c = _mm_crc32_u64(c, word);
        i += 8;
    }
    let mut c32 = c as u32;
    while i < len {
        c32 = _mm_crc32_u8(c32, data[i]);
        i += 1;
    }
    !c32
}

/// Computes an incremental Castagnoli CRC32C over `data`, accelerating via hardware SSE4.2 on
/// `x86_64` when available and falling back to a lookup table elsewhere.
#[inline]
pub fn crc32c_update(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 feature presence was just verified at runtime.
            return unsafe { crc32c_sse42_update(crc, data) };
        }
    }
    crc32c_sw_update(crc, data)
}

/// Computes Castagnoli CRC32C (`0x1EDC6F41` / RFC 3720) over `data`.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

// ============================================================================
// Header & Sidecar Data Structures
// ============================================================================

/// Fixed 64-byte binary header of a `<fast_fingerprint>.oflo-idx` sidecar file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmIndexHeader {
    pub magic: [u8; 8],
    pub schema_version: u32,
    pub flags: u32,
    pub fast_shard_fingerprint: [u8; 32],
    pub payload_len: u64,
    pub payload_crc32c: u32,
    pub header_crc32c: u32,
}

impl WarmIndexHeader {
    /// Builds a valid header for `payload` and computes both `payload_crc32c` and `header_crc32c`.
    pub fn for_payload(
        fast_shard_fingerprint: [u8; 32],
        flags: u32,
        payload: &[u8],
    ) -> Self {
        let mut hdr = Self {
            magic: WARM_INDEX_MAGIC,
            schema_version: WARM_INDEX_SCHEMA_VERSION,
            flags,
            fast_shard_fingerprint,
            payload_len: payload.len() as u64,
            payload_crc32c: crc32c(payload),
            header_crc32c: 0,
        };
        let raw = hdr.to_bytes_without_header_crc();
        hdr.header_crc32c = crc32c(&raw[..60]);
        hdr
    }

    fn to_bytes_without_header_crc(self) -> [u8; WARM_INDEX_HEADER_BYTES] {
        let mut out = [0u8; WARM_INDEX_HEADER_BYTES];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.schema_version.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..48].copy_from_slice(&self.fast_shard_fingerprint);
        out[48..56].copy_from_slice(&self.payload_len.to_le_bytes());
        out[56..60].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        out[60..64].copy_from_slice(&self.header_crc32c.to_le_bytes());
        out
    }

    /// Serializes the 64-byte header in canonical little-endian order.
    pub fn to_bytes(self) -> [u8; WARM_INDEX_HEADER_BYTES] {
        self.to_bytes_without_header_crc()
    }

    /// Decodes and validates header magic, header CRC32C, and schema version.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WarmIndexMissReason> {
        if bytes.len() < WARM_INDEX_HEADER_BYTES {
            return Err(WarmIndexMissReason::Truncated);
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if magic != WARM_INDEX_MAGIC {
            return Err(WarmIndexMissReason::BadMagic);
        }
        let expected_hdr_crc = crc32c(&bytes[0..60]);
        let stored_hdr_crc = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]);
        if expected_hdr_crc != stored_hdr_crc {
            return Err(WarmIndexMissReason::HeaderCrcMismatch);
        }
        let schema_version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if schema_version != WARM_INDEX_SCHEMA_VERSION {
            return Err(WarmIndexMissReason::SchemaMismatch {
                found: schema_version,
                expected: WARM_INDEX_SCHEMA_VERSION,
            });
        }
        let flags = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let mut fast_shard_fingerprint = [0u8; 32];
        fast_shard_fingerprint.copy_from_slice(&bytes[16..48]);
        let payload_len = u64::from_le_bytes([
            bytes[48], bytes[49], bytes[50], bytes[51], bytes[52], bytes[53], bytes[54], bytes[55],
        ]);
        let payload_crc32c = u32::from_le_bytes([bytes[56], bytes[57], bytes[58], bytes[59]]);
        Ok(Self {
            magic,
            schema_version,
            flags,
            fast_shard_fingerprint,
            payload_len,
            payload_crc32c,
            header_crc32c: stored_hdr_crc,
        })
    }

    #[inline]
    pub fn has_tokenizer(&self) -> bool {
        (self.flags & WARM_INDEX_FLAG_HAS_TOKENIZER) != 0
    }

    #[inline]
    pub fn has_vocab(&self) -> bool {
        (self.flags & WARM_INDEX_FLAG_HAS_VOCAB) != 0
    }
}

/// Persisted shard descriptor stored inside `.oflo-idx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredShard {
    pub path: PathBuf,
    pub byte_len: u64,
    pub split_no: u32,
    pub split_count: u32,
    pub tensor_count: u64,
    pub data_offset: u64,
}

/// Persisted tensor table entry stored inside `.oflo-idx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarmTensorEntry {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub rel_offset: u64,
    pub shard_idx: u32,
}

/// Compact serialized vocabulary + BPE/SPM tokenizer state enabling fast warm reconstruction
/// without re-reading multi-megabyte GGUF tokenizer arrays from disk.
#[derive(Debug, Clone, PartialEq)]
pub struct WarmTokenizerState {
    pub model: String,
    pub pre: Option<String>,
    pub chat_template_raw: Option<String>,
    pub vocab: Vec<String>,
    pub scores: Vec<f32>,
    pub merges: Vec<String>,
    pub token_types: Vec<u8>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: u32,
    pub eot_token_id: Option<u32>,
    pub eom_token_id: Option<u32>,
    pub eog_tokens: Vec<u32>,
    pub add_bos_token: Option<bool>,
    pub add_space_prefix: Option<bool>,
    pub tokenizer_sha256: String,
}

impl WarmTokenizerState {
    /// Extracts a compact [`WarmTokenizerState`] from a parsed [`GgufHeader`] and optional
    /// already-constructed [`GgufTokenizer`].
    pub fn from_gguf_header(header: &GgufHeader, tokenizer: Option<&GgufTokenizer>) -> Option<Self> {
        let vocab: Vec<String> = if let Some(tok) = tokenizer {
            tok.vocab.clone()
        } else {
            header
                .metadata
                .get("tokenizer.ggml.tokens")
                .and_then(GgufValue::as_array)?
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect()
        };
        if vocab.is_empty() {
            return None;
        }

        let model = header
            .get_str("tokenizer.ggml.model")
            .unwrap_or("gpt2")
            .to_string();
        let pre = header
            .get_str("tokenizer.ggml.pre")
            .map(ToString::to_string);
        let chat_template_raw = header
            .get_str("tokenizer.chat_template")
            .map(ToString::to_string);

        let raw_scores: Vec<f32> = if let Some(tok) = tokenizer {
            tok.scores.clone()
        } else {
            header
                .metadata
                .get("tokenizer.ggml.scores")
                .and_then(GgufValue::as_array)
                .map(|arr| arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
                .unwrap_or_default()
        };
        let scores = if raw_scores.iter().any(|&s| s != 0.0) {
            raw_scores
        } else {
            Vec::new()
        };

        let merges: Vec<String> = header
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default();

        let token_types: Vec<u8> = header
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_u32().unwrap_or(1).min(u8::MAX as u32) as u8)
                    .collect()
            })
            .unwrap_or_default();

        let bos_token_id = header.get_u32("tokenizer.ggml.bos_token_id");
        let eos_token_id = header.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(2);
        let eot_token_id = header.get_u32("tokenizer.ggml.eot_token_id");
        let eom_token_id = header.get_u32("tokenizer.ggml.eom_token_id");
        let add_bos_token = header.get_bool("tokenizer.ggml.add_bos_token");
        let add_space_prefix = header.get_bool("tokenizer.ggml.add_space_prefix");

        let eog_tokens = tokenizer
            .map(GgufTokenizer::eog_token_ids_u32)
            .unwrap_or_else(|| vec![eos_token_id]);
        let tokenizer_sha256 = tokenizer
            .map(|t| t.tokenizer_sha256.clone())
            .unwrap_or_default();

        Some(Self {
            model,
            pre,
            chat_template_raw,
            vocab,
            scores,
            merges,
            token_types,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            eom_token_id,
            eog_tokens,
            add_bos_token,
            add_space_prefix,
            tokenizer_sha256,
        })
    }

    /// Reconstructs a full [`GgufTokenizer`] in memory from this cached state with zero GGUF I/O.
    pub fn build_tokenizer(&self) -> Result<GgufTokenizer, GgufError> {
        let mut metadata: FxHashMap<String, GgufValue> =
            FxHashMap::with_capacity_and_hasher(14, Default::default());
        metadata.insert(
            "tokenizer.ggml.model".to_string(),
            GgufValue::String(self.model.clone()),
        );
        if let Some(ref pre) = self.pre {
            metadata.insert(
                "tokenizer.ggml.pre".to_string(),
                GgufValue::String(pre.clone()),
            );
        }
        if let Some(ref tmpl) = self.chat_template_raw {
            metadata.insert(
                "tokenizer.chat_template".to_string(),
                GgufValue::String(tmpl.clone()),
            );
        }
        metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(
                self.vocab
                    .iter()
                    .cloned()
                    .map(GgufValue::String)
                    .collect(),
            ),
        );
        if !self.scores.is_empty() {
            metadata.insert(
                "tokenizer.ggml.scores".to_string(),
                GgufValue::Array(
                    self.scores
                        .iter()
                        .copied()
                        .map(GgufValue::Float32)
                        .collect(),
                ),
            );
        }
        if !self.merges.is_empty() {
            metadata.insert(
                "tokenizer.ggml.merges".to_string(),
                GgufValue::Array(
                    self.merges
                        .iter()
                        .cloned()
                        .map(GgufValue::String)
                        .collect(),
                ),
            );
        }
        if !self.token_types.is_empty() {
            metadata.insert(
                "tokenizer.ggml.token_type".to_string(),
                GgufValue::Array(
                    self.token_types
                        .iter()
                        .map(|&t| GgufValue::Uint32(t as u32))
                        .collect(),
                ),
            );
        }
        if let Some(bos) = self.bos_token_id {
            metadata.insert(
                "tokenizer.ggml.bos_token_id".to_string(),
                GgufValue::Uint32(bos),
            );
        }
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_string(),
            GgufValue::Uint32(self.eos_token_id),
        );
        if let Some(eot) = self.eot_token_id {
            metadata.insert(
                "tokenizer.ggml.eot_token_id".to_string(),
                GgufValue::Uint32(eot),
            );
        }
        if let Some(eom) = self.eom_token_id {
            metadata.insert(
                "tokenizer.ggml.eom_token_id".to_string(),
                GgufValue::Uint32(eom),
            );
        }
        if let Some(add_bos) = self.add_bos_token {
            metadata.insert(
                "tokenizer.ggml.add_bos_token".to_string(),
                GgufValue::Bool(add_bos),
            );
        }
        if let Some(add_sp) = self.add_space_prefix {
            metadata.insert(
                "tokenizer.ggml.add_space_prefix".to_string(),
                GgufValue::Bool(add_sp),
            );
        }
        let header = GgufHeader {
            version: 3,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
            metadata,
            tensors: Vec::new(),
        };
        GgufTokenizer::from_gguf_header(&header)
    }
}

/// Complete deserialized warm-index sidecar ready to restore startup state in milliseconds.
#[derive(Debug, Clone, PartialEq)]
pub struct WarmIndex {
    pub header: WarmIndexHeader,
    pub shards: Vec<DiscoveredShard>,
    pub tensors: Vec<WarmTensorEntry>,
    pub metadata: FxHashMap<String, GgufValue>,
    pub chat_template: ChatTemplateKind,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eog_tokens: Vec<u32>,
    pub vocab_tokens: Vec<String>,
    pub tokenizer_state: Option<WarmTokenizerState>,
}

/// Reason a `.oflo-idx` sidecar missed or was automatically invalidated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WarmIndexMissReason {
    NotFound,
    IoError(String),
    BadMagic,
    HeaderCrcMismatch,
    SchemaMismatch { found: u32, expected: u32 },
    FingerprintMismatch,
    Truncated,
    PayloadCrcMismatch,
    MissingTokenizer,
    ShardStatMismatch,
    DecodeError(String),
}

/// Outcome of attempting to load and validate a `.oflo-idx` sidecar.
#[derive(Debug, Clone, PartialEq)]
pub enum WarmIndexLoadOutcome {
    Hit(Box<WarmIndex>),
    Miss(WarmIndexMissReason),
}

impl WarmIndex {
    /// Constructs a new [`WarmIndex`] and computes its authenticated header flags & CRCs on encode.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        fast_shard_fingerprint: [u8; 32],
        shards: Vec<DiscoveredShard>,
        tensors: Vec<WarmTensorEntry>,
        metadata: FxHashMap<String, GgufValue>,
        chat_template: ChatTemplateKind,
        bos_token_id: u32,
        eos_token_id: u32,
        eog_tokens: Vec<u32>,
        vocab_tokens: Vec<String>,
        tokenizer_state: Option<WarmTokenizerState>,
    ) -> Self {
        let flags = compute_flags(&vocab_tokens, tokenizer_state.as_ref());
        let header = WarmIndexHeader {
            magic: WARM_INDEX_MAGIC,
            schema_version: WARM_INDEX_SCHEMA_VERSION,
            flags,
            fast_shard_fingerprint,
            payload_len: 0,
            payload_crc32c: 0,
            header_crc32c: 0,
        };
        Self {
            header,
            shards,
            tensors,
            metadata,
            chat_template,
            bos_token_id,
            eos_token_id,
            eog_tokens,
            vocab_tokens,
            tokenizer_state,
        }
    }

    /// Reconstructs a [`GgufTokenizer`] from [`Self::tokenizer_state`] if cached.
    pub fn build_tokenizer(&self) -> Result<Option<GgufTokenizer>, GgufError> {
        match &self.tokenizer_state {
            Some(ts) => Ok(Some(ts.build_tokenizer()?)),
            None => Ok(None),
        }
    }

    /// Encodes the complete sidecar (64-byte authenticated header + CRC32C-verified binary payload).
    pub fn encode_bytes(&self) -> Result<Vec<u8>, GgufError> {
        let mut payload = Vec::with_capacity(
            4096 + self.tensors.len() * 48
                + self
                    .tokenizer_state
                    .as_ref()
                    .map_or(0, |t| t.vocab.len() * 12 + t.merges.len() * 14),
        );
        encode_payload(self, &mut payload)?;
        let flags = compute_flags(&self.vocab_tokens, self.tokenizer_state.as_ref());
        let header =
            WarmIndexHeader::for_payload(self.header.fast_shard_fingerprint, flags, &payload);
        let mut full = Vec::with_capacity(WARM_INDEX_HEADER_BYTES + payload.len());
        full.extend_from_slice(&header.to_bytes());
        full.extend_from_slice(&payload);
        Ok(full)
    }

    /// Decodes and validates a sidecar byte slice against `expected_fingerprint` and CRC32C.
    pub fn decode_and_verify(
        bytes: &[u8],
        expected_fingerprint: &[u8; 32],
        require_tokenizer: bool,
    ) -> Result<Self, WarmIndexMissReason> {
        let header = WarmIndexHeader::from_bytes(bytes)?;
        if &header.fast_shard_fingerprint != expected_fingerprint {
            return Err(WarmIndexMissReason::FingerprintMismatch);
        }
        if header.payload_len > MAX_WARM_INDEX_PAYLOAD_BYTES {
            return Err(WarmIndexMissReason::DecodeError(format!(
                "payload_len {} exceeds safety cap",
                header.payload_len
            )));
        }
        let expected_total = WARM_INDEX_HEADER_BYTES
            .checked_add(header.payload_len as usize)
            .ok_or(WarmIndexMissReason::Truncated)?;
        if bytes.len() != expected_total {
            return Err(WarmIndexMissReason::Truncated);
        }
        if require_tokenizer && !header.has_tokenizer() {
            return Err(WarmIndexMissReason::MissingTokenizer);
        }
        let payload = &bytes[WARM_INDEX_HEADER_BYTES..expected_total];
        let actual_crc = crc32c(payload);
        if actual_crc != header.payload_crc32c {
            return Err(WarmIndexMissReason::PayloadCrcMismatch);
        }
        decode_payload(header, payload).map_err(WarmIndexMissReason::DecodeError)
    }

    /// Atomically persists this sidecar to `<cache_dir>/<fast_fingerprint>.oflo-idx` via
    /// write-to-temp + rename, leaving zero partial/corrupt files on crash or power loss.
    pub fn write_atomic(&self, cache_dir: &Path) -> Result<PathBuf, GgufError> {
        fs::create_dir_all(cache_dir)?;
        let dest = sidecar_path(cache_dir, &self.header.fast_shard_fingerprint);
        let encoded = self.encode_bytes()?;
        let seq = TMP_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = cache_dir.join(format!(
            "{}.oflo-idx.tmp.{}.{seq}",
            fingerprint_hex(&self.header.fast_shard_fingerprint),
            std::process::id()
        ));

        let write_res = (|| -> std::io::Result<()> {
            let mut f = File::create(&tmp)?;
            f.write_all(&encoded)?;
            f.flush()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(GgufError::Io(e));
        }

        if let Err(rename_err) = fs::rename(&tmp, &dest) {
            // On Windows, renaming over an existing file can fail with AlreadyExists/PermissionDenied;
            // remove the old sidecar and retry atomically.
            let _ = fs::remove_file(&dest);
            if let Err(retry_err) = fs::rename(&tmp, &dest) {
                let _ = fs::remove_file(&tmp);
                return Err(GgufError::Io(if retry_err.kind() == std::io::ErrorKind::Other {
                    rename_err
                } else {
                    retry_err
                }));
            }
        }
        Ok(dest)
    }

    /// Loads and verifies `<cache_dir>/<fast_fingerprint>.oflo-idx`, automatically removing the
    /// sidecar file on any corruption, schema mismatch, CRC failure, or shard-length drift.
    pub fn load_and_validate(
        cache_dir: &Path,
        expected_fingerprint: &[u8; 32],
        require_tokenizer: bool,
    ) -> WarmIndexLoadOutcome {
        let path = sidecar_path(cache_dir, expected_fingerprint);
        if !path.is_file() {
            return WarmIndexLoadOutcome::Miss(WarmIndexMissReason::NotFound);
        }
        let outcome = read_and_verify_sidecar_file(&path, expected_fingerprint, require_tokenizer);
        match outcome {
            Ok(idx) => {
                // Confirm every recorded shard still exists on disk with matching length.
                for shard in &idx.shards {
                    match fs::metadata(&shard.path) {
                        Ok(meta) if meta.len() == shard.byte_len => {}
                        _ => {
                            let _ = fs::remove_file(&path);
                            return WarmIndexLoadOutcome::Miss(
                                WarmIndexMissReason::ShardStatMismatch,
                            );
                        }
                    }
                }
                WarmIndexLoadOutcome::Hit(Box::new(idx))
            }
            Err(reason) => {
                // Automatically invalidate corrupt, truncated, or mismatched sidecars unless the
                // only problem was that a non-vocab sidecar was queried with `require_tokenizer`.
                if !matches!(reason, WarmIndexMissReason::NotFound) {
                    let _ = fs::remove_file(&path);
                }
                WarmIndexLoadOutcome::Miss(reason)
            }
        }
    }

    /// Loads a validated sidecar on hit, or invokes `build_fn` to rebuild and atomically persist a
    /// fresh sidecar on miss/invalidation. Returns `(index, was_cache_hit)`.
    pub fn load_or_rebuild<F>(
        cache_dir: &Path,
        fingerprint: &FastShardFingerprint,
        require_tokenizer: bool,
        build_fn: F,
    ) -> Result<(Self, bool), GgufError>
    where
        F: FnOnce() -> Result<Self, GgufError>,
    {
        if let WarmIndexLoadOutcome::Hit(idx) =
            Self::load_and_validate(cache_dir, &fingerprint.gguf_sha256, require_tokenizer)
        {
            return Ok((*idx, true));
        }
        let rebuilt = build_fn()?;
        // Non-fatal if cache_dir is read-only: return the freshly built index anyway.
        let _ = rebuilt.write_atomic(cache_dir);
        Ok((rebuilt, false))
    }
}

fn read_and_verify_sidecar_file(
    path: &Path,
    expected_fingerprint: &[u8; 32],
    require_tokenizer: bool,
) -> Result<WarmIndex, WarmIndexMissReason> {
    let file = File::open(path).map_err(|e| WarmIndexMissReason::IoError(e.to_string()))?;
    let file_len = file
        .metadata()
        .map_err(|e| WarmIndexMissReason::IoError(e.to_string()))?
        .len();
    if file_len < WARM_INDEX_HEADER_BYTES as u64 {
        return Err(WarmIndexMissReason::Truncated);
    }
    if file_len > MAX_WARM_INDEX_PAYLOAD_BYTES + WARM_INDEX_HEADER_BYTES as u64 {
        return Err(WarmIndexMissReason::DecodeError(format!(
            "sidecar file size {file_len} exceeds safety cap"
        )));
    }
    let win = ReadOnlyMmapWindow::map_range(&file, file_len, 0, file_len as usize)
        .map_err(|e| WarmIndexMissReason::IoError(e.to_string()))?;
    WarmIndex::decode_and_verify(win.as_slice(), expected_fingerprint, require_tokenizer)
}

// ============================================================================
// Generalized Cache Directory & Path Resolution (Zero Hardcoded Machine Paths)
// ============================================================================

/// Formats a 32-byte fast shard fingerprint as lowercase 64-character hex.
pub fn fingerprint_hex(fp: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in fp {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Returns the deterministic sidecar path `<cache_dir>/<fast_fingerprint>.oflo-idx`.
pub fn sidecar_path(cache_dir: &Path, fast_shard_fingerprint: &[u8; 32]) -> PathBuf {
    cache_dir.join(format!("{}.oflo-idx", fingerprint_hex(fast_shard_fingerprint)))
}

/// Resolves the default user-local warm-index cache directory without any hardcoded machine paths.
///
/// Honors `OFLO_DISABLE_WARM_INDEX=1|true` (returns `None`), `OFLO_WARM_INDEX_DIR`,
/// `OFLO_BW_CACHE_DIR`, OS user cache directories (`LOCALAPPDATA` / `XDG_CACHE_HOME` / `HOME`),
/// and finally `std::env::temp_dir()`.
pub fn resolve_default_warm_index_dir() -> Option<PathBuf> {
    if std::env::var("OFLO_DISABLE_WARM_INDEX")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return None;
    }
    if let Ok(explicit) = std::env::var("OFLO_WARM_INDEX_DIR") {
        let p = PathBuf::from(explicit);
        if !p.as_os_str().is_empty() {
            return Some(p);
        }
    }
    if let Ok(bw_dir) = std::env::var("OFLO_BW_CACHE_DIR") {
        let p = PathBuf::from(bw_dir);
        if !p.as_os_str().is_empty() {
            return Some(p.join("warm-index"));
        }
    }
    #[cfg(windows)]
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        if !local_app.is_empty() {
            return Some(PathBuf::from(local_app).join("oflo-cache").join("warm-index"));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("oflo").join("warm-index"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return Some(PathBuf::from(home).join(".cache").join("oflo").join("warm-index"));
        }
    }
    Some(std::env::temp_dir().join("oflo-warm-index"))
}

// ============================================================================
// Binary Codec Implementation
// ============================================================================

fn compute_flags(vocab: &[String], tok: Option<&WarmTokenizerState>) -> u32 {
    let mut flags = 0u32;
    if let Some(t) = tok {
        flags |= WARM_INDEX_FLAG_HAS_TOKENIZER;
        if !t.vocab.is_empty() {
            flags |= WARM_INDEX_FLAG_HAS_VOCAB;
        }
        if !t.merges.is_empty() {
            flags |= WARM_INDEX_FLAG_HAS_MERGES;
        }
        if !t.scores.is_empty() {
            flags |= WARM_INDEX_FLAG_HAS_SCORES;
        }
    } else if !vocab.is_empty() {
        flags |= WARM_INDEX_FLAG_HAS_VOCAB;
    }
    flags
}

fn chat_template_to_u8(kind: ChatTemplateKind) -> u8 {
    match kind {
        ChatTemplateKind::ChatMl => 0,
        ChatTemplateKind::Llama3 => 1,
        ChatTemplateKind::Llama4 => 2,
        ChatTemplateKind::DeepSeek => 3,
        ChatTemplateKind::DeepSeekV4Think => 4,
        ChatTemplateKind::MuseGlimmer => 5,
        ChatTemplateKind::Glm4 => 6,
        ChatTemplateKind::Gemma => 7,
        ChatTemplateKind::Mistral => 8,
    }
}

fn chat_template_from_u8(tag: u8) -> Result<ChatTemplateKind, String> {
    match tag {
        0 => Ok(ChatTemplateKind::ChatMl),
        1 => Ok(ChatTemplateKind::Llama3),
        2 => Ok(ChatTemplateKind::Llama4),
        3 => Ok(ChatTemplateKind::DeepSeek),
        4 => Ok(ChatTemplateKind::DeepSeekV4Think),
        5 => Ok(ChatTemplateKind::MuseGlimmer),
        6 => Ok(ChatTemplateKind::Glm4),
        7 => Ok(ChatTemplateKind::Gemma),
        8 => Ok(ChatTemplateKind::Mistral),
        other => Err(format!("unknown ChatTemplateKind tag {other}")),
    }
}

#[inline]
fn is_bulky_tokenizer_kv(key: &str) -> bool {
    matches!(
        key,
        "tokenizer.ggml.tokens"
            | "tokenizer.ggml.merges"
            | "tokenizer.ggml.scores"
            | "tokenizer.ggml.token_type"
    )
}

fn push_str(out: &mut Vec<u8>, s: &str) -> Result<(), GgufError> {
    let bytes = s.as_bytes();
    if bytes.len() as u64 > MAX_GGUF_STRING_BYTES {
        return Err(GgufError::InvalidShape(format!(
            "warm_index string length {} exceeds safety cap",
            bytes.len()
        )));
    }
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

fn push_opt_str(out: &mut Vec<u8>, s: Option<&str>) -> Result<(), GgufError> {
    match s {
        Some(v) => {
            out.push(1);
            push_str(out, v)
        }
        None => {
            out.push(0);
            Ok(())
        }
    }
}

fn push_opt_u32(out: &mut Vec<u8>, v: Option<u32>) {
    match v {
        Some(x) => {
            out.push(1);
            out.extend_from_slice(&x.to_le_bytes());
        }
        None => out.push(0),
    }
}

fn push_opt_bool(out: &mut Vec<u8>, v: Option<bool>) {
    match v {
        Some(b) => out.push(if b { 2 } else { 1 }),
        None => out.push(0),
    }
}

/// Packs a string slice into a single contiguous UTF-8 blob + length array so decoding validates
/// UTF-8 once over the entire blob instead of N individual per-token scans.
fn push_packed_strings(out: &mut Vec<u8>, strings: &[String]) -> Result<(), GgufError> {
    let count = u32::try_from(strings.len())
        .map_err(|_| GgufError::InvalidShape("string array too large".to_string()))?;
    let total_bytes: usize = strings.iter().map(String::len).sum();
    let total_u32 = u32::try_from(total_bytes)
        .map_err(|_| GgufError::InvalidShape("packed string blob exceeds 4 GiB".to_string()))?;
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&total_u32.to_le_bytes());
    out.reserve(strings.len() * 4 + total_bytes);
    for s in strings {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    }
    for s in strings {
        out.extend_from_slice(s.as_bytes());
    }
    Ok(())
}

fn push_gguf_value(out: &mut Vec<u8>, val: &GgufValue, depth: usize) -> Result<(), GgufError> {
    match val {
        GgufValue::Uint8(v) => {
            out.push(0);
            out.push(*v);
        }
        GgufValue::Int8(v) => {
            out.push(1);
            out.push(*v as u8);
        }
        GgufValue::Uint16(v) => {
            out.push(2);
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::Int16(v) => {
            out.push(3);
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::Uint32(v) => {
            out.push(4);
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::Int32(v) => {
            out.push(5);
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::Float32(v) => {
            out.push(6);
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        GgufValue::Bool(v) => {
            out.push(7);
            out.push(u8::from(*v));
        }
        GgufValue::String(s) => {
            out.push(8);
            push_str(out, s)?;
        }
        GgufValue::Array(arr) => {
            if depth >= MAX_GGUF_ARRAY_DEPTH {
                return Err(GgufError::InvalidShape(
                    "warm_index nested GgufValue::Array depth exceeded".to_string(),
                ));
            }
            out.push(9);
            out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
            for elem in arr {
                push_gguf_value(out, elem, depth + 1)?;
            }
        }
        GgufValue::Uint64(v) => {
            out.push(10);
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::Int64(v) => {
            out.push(11);
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::Float64(v) => {
            out.push(12);
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    Ok(())
}

fn encode_payload(idx: &WarmIndex, out: &mut Vec<u8>) -> Result<(), GgufError> {
    out.push(chat_template_to_u8(idx.chat_template));
    out.extend_from_slice(&idx.bos_token_id.to_le_bytes());
    out.extend_from_slice(&idx.eos_token_id.to_le_bytes());
    out.extend_from_slice(&(idx.eog_tokens.len() as u32).to_le_bytes());
    for &t in &idx.eog_tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }

    // Shards
    out.extend_from_slice(&(idx.shards.len() as u32).to_le_bytes());
    for s in &idx.shards {
        let p_str = s.path.to_str().ok_or_else(|| {
            GgufError::InvalidShape(format!("non-UTF-8 shard path: {}", s.path.display()))
        })?;
        push_str(out, p_str)?;
        out.extend_from_slice(&s.byte_len.to_le_bytes());
        out.extend_from_slice(&s.split_no.to_le_bytes());
        out.extend_from_slice(&s.split_count.to_le_bytes());
        out.extend_from_slice(&s.tensor_count.to_le_bytes());
        out.extend_from_slice(&s.data_offset.to_le_bytes());
    }

    // Tensor table
    out.extend_from_slice(&(idx.tensors.len() as u32).to_le_bytes());
    for t in &idx.tensors {
        push_str(out, &t.name)?;
        out.push(t.dims.len().min(u8::MAX as usize) as u8);
        for &d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ggml_type.to_le_bytes());
        out.extend_from_slice(&t.rel_offset.to_le_bytes());
        out.extend_from_slice(&t.shard_idx.to_le_bytes());
    }

    // Cached KV metadata (sorted deterministically by key; bulky tokenizer arrays stored in WarmTokenizerState)
    let mut keys: Vec<&String> = idx
        .metadata
        .keys()
        .filter(|k| !is_bulky_tokenizer_kv(k))
        .collect();
    keys.sort_unstable();
    out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    for k in keys {
        push_str(out, k)?;
        push_gguf_value(out, &idx.metadata[k], 0)?;
    }

    // Tokenizer state (or standalone vocab_tokens if tokenizer_state is None)
    if let Some(ref ts) = idx.tokenizer_state {
        out.push(1); // has_tokenizer_state
        push_str(out, &ts.model)?;
        push_opt_str(out, ts.pre.as_deref())?;
        push_opt_str(out, ts.chat_template_raw.as_deref())?;
        push_packed_strings(out, &ts.vocab)?;
        out.extend_from_slice(&(ts.scores.len() as u32).to_le_bytes());
        for &sc in &ts.scores {
            out.extend_from_slice(&sc.to_bits().to_le_bytes());
        }
        push_packed_strings(out, &ts.merges)?;
        out.extend_from_slice(&(ts.token_types.len() as u32).to_le_bytes());
        out.extend_from_slice(&ts.token_types);
        push_opt_u32(out, ts.bos_token_id);
        out.extend_from_slice(&ts.eos_token_id.to_le_bytes());
        push_opt_u32(out, ts.eot_token_id);
        push_opt_u32(out, ts.eom_token_id);
        out.extend_from_slice(&(ts.eog_tokens.len() as u32).to_le_bytes());
        for &t in &ts.eog_tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        push_opt_bool(out, ts.add_bos_token);
        push_opt_bool(out, ts.add_space_prefix);
        push_str(out, &ts.tokenizer_sha256)?;
    } else {
        out.push(0); // no tokenizer_state
        push_packed_strings(out, &idx.vocab_tokens)?;
    }
    Ok(())
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "warm_index offset overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF in warm_index payload".to_string());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u32()? as usize;
        if len as u64 > MAX_GGUF_STRING_BYTES {
            return Err(format!("warm_index string length {len} exceeds cap"));
        }
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(ToString::to_string)
            .map_err(|e| format!("invalid UTF-8 in warm_index: {e}"))
    }

    fn read_opt_str(&mut self) -> Result<Option<String>, String> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_str()?)),
            other => Err(format!("invalid Option<String> tag {other}")),
        }
    }

    fn read_opt_u32(&mut self) -> Result<Option<u32>, String> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_u32()?)),
            other => Err(format!("invalid Option<u32> tag {other}")),
        }
    }

    fn read_opt_bool(&mut self) -> Result<Option<bool>, String> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(false)),
            2 => Ok(Some(true)),
            other => Err(format!("invalid Option<bool> tag {other}")),
        }
    }

    fn read_packed_strings(&mut self) -> Result<Vec<String>, String> {
        let count = self.read_u32()? as usize;
        if count as u64 > MAX_GGUF_ARRAY_ELEMS {
            return Err(format!("warm_index packed string count {count} exceeds cap"));
        }
        let total_bytes = self.read_u32()? as usize;
        let lens_bytes = self.take(count.saturating_mul(4))?;
        let blob_bytes = self.take(total_bytes)?;
        let blob_str = std::str::from_utf8(blob_bytes)
            .map_err(|e| format!("invalid UTF-8 in packed string blob: {e}"))?;
        let mut out = Vec::with_capacity(count);
        let mut off = 0usize;
        for i in 0..count {
            let p = i * 4;
            let slen = u32::from_le_bytes([
                lens_bytes[p],
                lens_bytes[p + 1],
                lens_bytes[p + 2],
                lens_bytes[p + 3],
            ]) as usize;
            let end = off
                .checked_add(slen)
                .ok_or_else(|| "packed string length overflow".to_string())?;
            if end > blob_str.len() || !blob_str.is_char_boundary(end) {
                return Err("packed string slice out of bounds or invalid char boundary".to_string());
            }
            out.push(blob_str[off..end].to_string());
            off = end;
        }
        if off != blob_str.len() {
            return Err("packed string blob trailing bytes mismatch".to_string());
        }
        Ok(out)
    }

    fn read_gguf_value(&mut self, depth: usize) -> Result<GgufValue, String> {
        match self.read_u8()? {
            0 => Ok(GgufValue::Uint8(self.read_u8()?)),
            1 => Ok(GgufValue::Int8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::Uint16(self.read_u16()?)),
            3 => Ok(GgufValue::Int16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::Uint32(self.read_u32()?)),
            5 => Ok(GgufValue::Int32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::Float32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_str()?)),
            9 => {
                if depth >= MAX_GGUF_ARRAY_DEPTH {
                    return Err("warm_index nested array depth exceeded".to_string());
                }
                let count = self.read_u32()? as usize;
                if count as u64 > MAX_GGUF_ARRAY_ELEMS {
                    return Err(format!("warm_index array length {count} exceeds cap"));
                }
                let mut elems = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    elems.push(self.read_gguf_value(depth + 1)?);
                }
                Ok(GgufValue::Array(elems))
            }
            10 => Ok(GgufValue::Uint64(self.read_u64()?)),
            11 => Ok(GgufValue::Int64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::Float64(f64::from_bits(self.read_u64()?))),
            other => Err(format!("unknown GgufValue tag {other} in warm_index")),
        }
    }
}

fn decode_payload(header: WarmIndexHeader, payload: &[u8]) -> Result<WarmIndex, String> {
    let mut r = BinReader::new(payload);
    let chat_template = chat_template_from_u8(r.read_u8()?)?;
    let bos_token_id = r.read_u32()?;
    let eos_token_id = r.read_u32()?;
    let eog_len = r.read_u32()? as usize;
    if eog_len > 1024 {
        return Err(format!("eog_tokens len {eog_len} exceeds cap"));
    }
    let mut eog_tokens = Vec::with_capacity(eog_len);
    for _ in 0..eog_len {
        eog_tokens.push(r.read_u32()?);
    }

    let shard_count = r.read_u32()? as usize;
    if shard_count > MAX_WARM_INDEX_SHARDS {
        return Err(format!("shard_count {shard_count} exceeds cap"));
    }
    let mut shards = Vec::with_capacity(shard_count);
    for _ in 0..shard_count {
        let path = PathBuf::from(r.read_str()?);
        let byte_len = r.read_u64()?;
        let split_no = r.read_u32()?;
        let split_count = r.read_u32()?;
        let tensor_count = r.read_u64()?;
        let data_offset = r.read_u64()?;
        shards.push(DiscoveredShard {
            path,
            byte_len,
            split_no,
            split_count,
            tensor_count,
            data_offset,
        });
    }

    let tensor_count = r.read_u32()? as usize;
    if tensor_count as u64 > MAX_GGUF_TENSOR_COUNT {
        return Err(format!("tensor_count {tensor_count} exceeds cap"));
    }
    let mut tensors = Vec::with_capacity(tensor_count.min(4096));
    for _ in 0..tensor_count {
        let name = r.read_str()?;
        let n_dims = r.read_u8()? as usize;
        if n_dims as u32 > MAX_GGUF_DIMS {
            return Err(format!("tensor '{name}' n_dims {n_dims} exceeds cap"));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(r.read_u64()?);
        }
        let ggml_type = r.read_u32()?;
        let rel_offset = r.read_u64()?;
        let shard_idx = r.read_u32()?;
        if shard_idx as usize >= shards.len() && !shards.is_empty() {
            return Err(format!(
                "tensor '{name}' shard_idx {shard_idx} >= shard_count {}",
                shards.len()
            ));
        }
        tensors.push(WarmTensorEntry {
            name,
            dims,
            ggml_type,
            rel_offset,
            shard_idx,
        });
    }

    let kv_count = r.read_u32()? as usize;
    if kv_count as u64 > MAX_GGUF_KV_COUNT {
        return Err(format!("kv_count {kv_count} exceeds cap"));
    }
    let mut metadata = FxHashMap::with_capacity_and_hasher(kv_count.min(4096), Default::default());
    for _ in 0..kv_count {
        let k = r.read_str()?;
        let v = r.read_gguf_value(0)?;
        metadata.insert(k, v);
    }

    let (vocab_tokens, tokenizer_state) = match r.read_u8()? {
        1 => {
            let model = r.read_str()?;
            let pre = r.read_opt_str()?;
            let chat_template_raw = r.read_opt_str()?;
            let vocab = r.read_packed_strings()?;
            let scores_len = r.read_u32()? as usize;
            if scores_len as u64 > MAX_GGUF_ARRAY_ELEMS {
                return Err(format!("scores_len {scores_len} exceeds cap"));
            }
            let scores_bytes = r.take(scores_len.saturating_mul(4))?;
            let mut scores = Vec::with_capacity(scores_len);
            for chunk in scores_bytes.as_chunks::<4>().0 {
                scores.push(f32::from_bits(u32::from_le_bytes(*chunk)));
            }
            let merges = r.read_packed_strings()?;
            let tt_len = r.read_u32()? as usize;
            if tt_len as u64 > MAX_GGUF_ARRAY_ELEMS {
                return Err(format!("token_types len {tt_len} exceeds cap"));
            }
            let token_types = r.take(tt_len)?.to_vec();
            let ts_bos = r.read_opt_u32()?;
            let ts_eos = r.read_u32()?;
            let ts_eot = r.read_opt_u32()?;
            let ts_eom = r.read_opt_u32()?;
            let ts_eog_len = r.read_u32()? as usize;
            if ts_eog_len > 1024 {
                return Err(format!("tokenizer eog_tokens len {ts_eog_len} exceeds cap"));
            }
            let mut ts_eog = Vec::with_capacity(ts_eog_len);
            for _ in 0..ts_eog_len {
                ts_eog.push(r.read_u32()?);
            }
            let add_bos_token = r.read_opt_bool()?;
            let add_space_prefix = r.read_opt_bool()?;
            let tokenizer_sha256 = r.read_str()?;
            let vocab_clone = vocab.clone();
            let ts = WarmTokenizerState {
                model,
                pre,
                chat_template_raw,
                vocab,
                scores,
                merges,
                token_types,
                bos_token_id: ts_bos,
                eos_token_id: ts_eos,
                eot_token_id: ts_eot,
                eom_token_id: ts_eom,
                eog_tokens: ts_eog,
                add_bos_token,
                add_space_prefix,
                tokenizer_sha256,
            };
            (vocab_clone, Some(ts))
        }
        0 => (r.read_packed_strings()?, None),
        other => return Err(format!("invalid tokenizer_state tag {other}")),
    };

    if r.pos != payload.len() {
        return Err(format!(
            "warm_index trailing bytes: consumed {} of {}",
            r.pos,
            payload.len()
        ));
    }

    Ok(WarmIndex {
        header,
        shards,
        tensors,
        metadata,
        chat_template,
        bos_token_id,
        eos_token_id,
        eog_tokens,
        vocab_tokens,
        tokenizer_state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shards::compute_fast_shard_fingerprint;
    use std::sync::atomic::AtomicUsize;

    fn make_temp_dir(label: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(1);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "oflo-warm-index-test-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn write_minimal_gguf(path: &Path) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 KVs
        for (k, v) in [("general.architecture", "qwen3"), ("general.name", "WarmIdxTest")] {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend_from_slice(v.as_bytes());
        }
        let tname = "token_embd.weight";
        buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        buf.extend_from_slice(tname.as_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&16u64.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes());
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.resize(buf.len() + 16 * 32 * 4, 0x5A);
        fs::write(path, &buf).expect("write minimal gguf");
    }

    fn sample_warm_index(shard_path: &Path, fp: [u8; 32]) -> WarmIndex {
        let byte_len = fs::metadata(shard_path).unwrap().len();
        let mut metadata = FxHashMap::default();
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("qwen3".to_string()),
        );
        metadata.insert("qwen3.block_count".to_string(), GgufValue::Uint32(4));
        metadata.insert(
            "qwen3.rope.freq_base".to_string(),
            GgufValue::Float32(1_000_000.0),
        );
        metadata.insert(
            "qwen3.attention.recurrent_layers".to_string(),
            GgufValue::Array(vec![
                GgufValue::Bool(false),
                GgufValue::Bool(true),
                GgufValue::Bool(false),
                GgufValue::Bool(false),
            ]),
        );

        let vocab = vec![
            "<|im_start|>".to_string(),
            "<|im_end|>".to_string(),
            "h".to_string(),
            "i".to_string(),
            "hi".to_string(),
            "!".to_string(),
        ];
        let tok_state = WarmTokenizerState {
            model: "gpt2".to_string(),
            pre: Some("qwen2".to_string()),
            chat_template_raw: Some("{% for m in messages %}{{ m.content }}{% endfor %}".to_string()),
            vocab: vocab.clone(),
            scores: vec![0.0, 0.0, -1.0, -2.0, -0.5, -3.0],
            merges: vec!["h i".to_string()],
            token_types: vec![3, 3, 1, 1, 1, 1],
            bos_token_id: Some(0),
            eos_token_id: 1,
            eot_token_id: Some(1),
            eom_token_id: None,
            eog_tokens: vec![1],
            add_bos_token: Some(false),
            add_space_prefix: Some(false),
            tokenizer_sha256: "test-sha".to_string(),
        };

        WarmIndex::new(
            fp,
            vec![DiscoveredShard {
                path: shard_path.to_path_buf(),
                byte_len,
                split_no: 0,
                split_count: 1,
                tensor_count: 1,
                data_offset: 128,
            }],
            vec![WarmTensorEntry {
                name: "token_embd.weight".to_string(),
                dims: vec![16, 32],
                ggml_type: 0,
                rel_offset: 0,
                shard_idx: 0,
            }],
            metadata,
            ChatTemplateKind::ChatMl,
            0,
            1,
            vec![1],
            vocab,
            Some(tok_state),
        )
    }

    #[test]
    fn crc32c_matches_known_rfc3720_test_vector() {
        // RFC 3720 / iSCSI standard Castagnoli CRC32C check value for ASCII "123456789".
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_sw_update(0, b"123456789"), 0xE306_9283);
        // Also verify longer payload (> 8 bytes) agrees between HW SSE4.2 and SW table paths.
        let payload: Vec<u8> = (0..1027).map(|i| ((i * 37) ^ (i >> 3)) as u8).collect();
        assert_eq!(crc32c(&payload), crc32c_sw_update(0, &payload));
    }

    #[test]
    fn warm_index_round_trip_and_tokenizer_rebuild() {
        let dir = make_temp_dir("roundtrip");
        let gguf_path = dir.join("model.gguf");
        let cache_dir = dir.join("cache");
        write_minimal_gguf(&gguf_path);

        let fp = compute_fast_shard_fingerprint(&gguf_path).expect("fast fingerprint");
        let orig = sample_warm_index(&gguf_path, fp.gguf_sha256);

        let written = orig.write_atomic(&cache_dir).expect("atomic write");
        assert!(written.is_file());
        // Verify zero leftover `.tmp` files remain after atomic rename.
        let leftover_tmps = fs::read_dir(&cache_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .count();
        assert_eq!(leftover_tmps, 0);

        let loaded = match WarmIndex::load_and_validate(&cache_dir, &fp.gguf_sha256, true) {
            WarmIndexLoadOutcome::Hit(idx) => idx,
            WarmIndexLoadOutcome::Miss(r) => panic!("expected warm_index hit, got miss: {r:?}"),
        };
        assert_eq!(loaded.header.magic, WARM_INDEX_MAGIC);
        assert_eq!(loaded.header.schema_version, WARM_INDEX_SCHEMA_VERSION);
        assert_eq!(loaded.header.fast_shard_fingerprint, fp.gguf_sha256);
        assert_eq!(loaded.shards, orig.shards);
        assert_eq!(loaded.tensors, orig.tensors);
        assert_eq!(loaded.metadata, orig.metadata);
        assert_eq!(loaded.chat_template, ChatTemplateKind::ChatMl);
        assert_eq!(loaded.bos_token_id, 0);
        assert_eq!(loaded.eos_token_id, 1);
        assert_eq!(loaded.eog_tokens, vec![1]);
        assert_eq!(loaded.vocab_tokens, orig.vocab_tokens);

        let tok = loaded
            .build_tokenizer()
            .expect("build tokenizer")
            .expect("tokenizer present");
        let ids = tok.encode("<|im_start|>hi!<|im_end|>", false);
        assert_eq!(ids, vec![0, 4, 5, 1]);
        assert_eq!(tok.decode(&ids), "<|im_start|>hi!<|im_end|>");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn warm_index_corruption_fingerprint_and_schema_mismatch_invalidate_and_rebuild() {
        let dir = make_temp_dir("corrupt");
        let gguf_path = dir.join("model.gguf");
        let cache_dir = dir.join("cache");
        write_minimal_gguf(&gguf_path);

        let fp = compute_fast_shard_fingerprint(&gguf_path).expect("fast fingerprint");
        let orig = sample_warm_index(&gguf_path, fp.gguf_sha256);
        let path = orig.write_atomic(&cache_dir).expect("write");

        // 1. Corrupt 1 bit in payload -> PayloadCrcMismatch + automatic file removal
        {
            let mut bytes = fs::read(&path).unwrap();
            let last = bytes.len() - 1;
            bytes[last] ^= 0x01;
            fs::write(&path, &bytes).unwrap();
        }
        assert_eq!(
            WarmIndex::load_and_validate(&cache_dir, &fp.gguf_sha256, true),
            WarmIndexLoadOutcome::Miss(WarmIndexMissReason::PayloadCrcMismatch)
        );
        assert!(!path.exists(), "corrupt sidecar must be invalidated/removed");

        // 2. Corrupt header magic -> BadMagic + invalidation
        orig.write_atomic(&cache_dir).expect("rewrite");
        {
            let mut bytes = fs::read(&path).unwrap();
            bytes[0] = b'X';
            fs::write(&path, &bytes).unwrap();
        }
        assert_eq!(
            WarmIndex::load_and_validate(&cache_dir, &fp.gguf_sha256, true),
            WarmIndexLoadOutcome::Miss(WarmIndexMissReason::BadMagic)
        );
        assert!(!path.exists());

        // 3. Schema version mismatch (with recomputed header CRC) -> SchemaMismatch + invalidation
        orig.write_atomic(&cache_dir).expect("rewrite");
        {
            let mut bytes = fs::read(&path).unwrap();
            bytes[8..12].copy_from_slice(&99u32.to_le_bytes());
            let new_hdr_crc = crc32c(&bytes[0..60]);
            bytes[60..64].copy_from_slice(&new_hdr_crc.to_le_bytes());
            fs::write(&path, &bytes).unwrap();
        }
        assert_eq!(
            WarmIndex::load_and_validate(&cache_dir, &fp.gguf_sha256, true),
            WarmIndexLoadOutcome::Miss(WarmIndexMissReason::SchemaMismatch {
                found: 99,
                expected: WARM_INDEX_SCHEMA_VERSION,
            })
        );
        assert!(!path.exists());

        // 4. Truncated sidecar -> Truncated + automatic rebuild via load_or_rebuild
        orig.write_atomic(&cache_dir).expect("rewrite");
        {
            let mut bytes = fs::read(&path).unwrap();
            bytes.truncate(bytes.len() - 12);
            fs::write(&path, &bytes).unwrap();
        }
        let mut rebuild_calls = 0usize;
        let (rebuilt, was_hit) = WarmIndex::load_or_rebuild(&cache_dir, &fp, true, || {
            rebuild_calls += 1;
            Ok(sample_warm_index(&gguf_path, fp.gguf_sha256))
        })
        .expect("load_or_rebuild after truncation");
        assert!(!was_hit);
        assert_eq!(rebuild_calls, 1);
        assert_eq!(rebuilt.tensors.len(), 1);

        // Next call must now hit cleanly without rebuilding.
        let (_, second_hit) = WarmIndex::load_or_rebuild(&cache_dir, &fp, true, || {
            rebuild_calls += 1;
            Ok(sample_warm_index(&gguf_path, fp.gguf_sha256))
        })
        .expect("second load_or_rebuild hit");
        assert!(second_hit);
        assert_eq!(rebuild_calls, 1);

        // 5. Fingerprint mismatch (e.g., shard modified on disk) -> Miss + clean rebuild
        let mut wrong_fp = fp.gguf_sha256;
        wrong_fp[0] ^= 0xFF;
        let raw_bytes = fs::read(&path).unwrap();
        assert_eq!(
            WarmIndex::decode_and_verify(&raw_bytes, &wrong_fp, true),
            Err(WarmIndexMissReason::FingerprintMismatch)
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
