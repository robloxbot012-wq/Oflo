//! Multi-shard GGUF v3 loader supporting both standard `*-00001-of-00002.gguf` splits
//! AND Oflo content-addressed `sha256-*` shard directories, with exact `TensorFileSpan`
//! extraction and concurrent lock-free slice reads.

use crate::header::{GgufHeader, GgufModelMeta, GgufValue, GGUF_MAGIC};
use crate::GgufError;
use oflo_tensor::{QuantFormat, TensorFileSpan};
use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Metadata about one physical GGUF shard file belonging to a [`GgufModel`].
#[derive(Debug, Clone)]
pub struct ShardFileInfo {
    pub file_id: u16,
    pub path: PathBuf,
    pub file_len: u64,
    pub split_no: u16,
    pub data_offset: u64,
    pub tensor_count: usize,
}

/// Unified tensor directory entry across all shards of a [`GgufModel`].
#[derive(Debug, Clone)]
pub struct ShardTensorEntry {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub quant: Option<QuantFormat>,
    pub span: TensorFileSpan,
}

/// Zero-copy multi-shard GGUF v3 model handle.
pub struct GgufModel {
    pub shards: Vec<ShardFileInfo>,
    pub files: Vec<File>,
    pub primary_header: GgufHeader,
    pub meta: GgufModelMeta,
    pub tensors: FxHashMap<String, ShardTensorEntry>,
    pub tensor_order: Vec<String>,
    pub gguf_sha256: [u8; 32],
}

impl GgufModel {
    /// Opens either a single GGUF file (auto-discovering sibling split shards if `split.count > 1`)
    /// OR a directory containing multi-shard GGUF files (including content-addressed `sha256-*`
    /// shard caches like `D:\OfloClusterWorker\model-cache\...`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let p = path.as_ref();
        let candidate_paths = discover_shard_paths(p)?;
        if candidate_paths.is_empty() {
            return Err(GgufError::NoShardsFound(p.display().to_string()));
        }

        // Parse header of every discovered GGUF shard
        let mut parsed: Vec<(PathBuf, u64, GgufHeader)> = Vec::with_capacity(candidate_paths.len());
        for sp in candidate_paths {
            let flen = fs::metadata(&sp)?.len();
            let hdr = GgufHeader::from_file(&sp)?;
            parsed.push((sp, flen, hdr));
        }

        // Canonical shard ordering:
        // 1. Explicit `split.no` ascending (if different)
        // 2. Primary metadata shard first (has `general.architecture` / `tokenizer.ggml.tokens`)
        // 3. Tensor count descending, then filename ascending
        parsed.sort_by(|a, b| {
            let sa = a.2.get_u32("split.no");
            let sb = b.2.get_u32("split.no");
            let has_arch_a = a.2.get_str("general.architecture").is_some();
            let has_arch_b = b.2.get_str("general.architecture").is_some();
            sa.cmp(&sb)
                .then_with(|| has_arch_b.cmp(&has_arch_a))
                .then_with(|| b.2.tensors.len().cmp(&a.2.tensors.len()))
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut shards = Vec::with_capacity(parsed.len());
        let mut files = Vec::with_capacity(parsed.len());
        let mut tensors: FxHashMap<String, ShardTensorEntry> = FxHashMap::default();
        let mut tensor_order = Vec::new();
        let mut hasher = Sha256::new();

        let mut primary_header_opt: Option<GgufHeader> = None;

        for (idx, (sp, flen, hdr)) in parsed.into_iter().enumerate() {
            let file_id = idx as u16;
            let split_no = hdr.get_u32("split.no").unwrap_or(idx as u32) as u16;
            hasher.update(flen.to_le_bytes());
            hasher.update(hdr.version.to_le_bytes());
            hasher.update((hdr.tensors.len() as u64).to_le_bytes());

            for t in &hdr.tensors {
                hasher.update(t.name.as_bytes());
                hasher.update(t.ggml_type.to_le_bytes());
                hasher.update(t.file_offset.to_le_bytes());
                hasher.update(t.byte_len.to_le_bytes());

                let entry = ShardTensorEntry {
                    name: t.name.clone(),
                    dims: t.dims.clone(),
                    ggml_type: t.ggml_type,
                    quant: t.quant,
                    span: TensorFileSpan::new(file_id, t.file_offset, t.byte_len),
                };
                tensor_order.push(t.name.clone());
                tensors.insert(t.name.clone(), entry);
            }

            shards.push(ShardFileInfo {
                file_id,
                path: sp.clone(),
                file_len: flen,
                split_no,
                data_offset: hdr.data_offset,
                tensor_count: hdr.tensors.len(),
            });
            files.push(File::open(&sp)?);

            if primary_header_opt.is_none() {
                primary_header_opt = Some(hdr);
            } else if let Some(ref mut prim) = primary_header_opt {
                // Merge any metadata keys present only in secondary shards without overwriting primary
                for (k, v) in hdr.metadata {
                    prim.metadata.entry(k).or_insert(v);
                }
            }
        }

        let primary_header = primary_header_opt.unwrap();
        let meta = primary_header.model_meta();
        let gguf_sha256: [u8; 32] = hasher.finalize().into();

        Ok(Self {
            shards,
            files,
            primary_header,
            meta,
            tensors,
            tensor_order,
            gguf_sha256,
        })
    }

    #[inline]
    pub fn tensor(&self, name: &str) -> Option<&ShardTensorEntry> {
        self.tensors.get(name)
    }

    #[inline]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    #[inline]
    pub fn total_disk_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.file_len).sum()
    }

    /// Returns metadata value from the merged primary header.
    #[inline]
    pub fn metadata(&self, key: &str) -> Option<&GgufValue> {
        self.primary_header.metadata.get(key)
    }

    /// Locates `per_layer_token_embd.weight` (PLE Shard 1 on `qwen4exp`).
    #[inline]
    pub fn ple_tensor(&self) -> Option<&ShardTensorEntry> {
        self.tensors.get("per_layer_token_embd.weight")
    }

    /// Returns the exact `TensorFileSpan` for a single routed expert slice inside a packed
    /// 3D expert tensor `[cols, rows, num_experts]` (e.g. `blk.{l}.ffn_gate_exps.weight`).
    pub fn expert_slice_span(
        &self,
        tensor_name: &str,
        expert_id: usize,
    ) -> Result<(TensorFileSpan, QuantFormat), GgufError> {
        let entry = self
            .tensors
            .get(tensor_name)
            .ok_or_else(|| GgufError::TensorNotFound(tensor_name.to_string()))?;
        let quant = entry
            .quant
            .ok_or(GgufError::UnsupportedQuantType(entry.ggml_type))?;
        let n_experts = entry.dims.get(2).copied().unwrap_or(1) as usize;
        if expert_id >= n_experts {
            return Err(GgufError::InvalidShape(format!(
                "expert_id {expert_id} >= n_experts {n_experts} for '{tensor_name}'"
            )));
        }
        let slice_bytes = entry.span.byte_len / (n_experts as u64);
        let slice_offset = entry.span.byte_offset + (expert_id as u64) * slice_bytes;
        Ok((
            TensorFileSpan::new(entry.span.file_id, slice_offset, slice_bytes),
            quant,
        ))
    }

    /// Reads an exact byte slice from any shard at `span.byte_offset + rel_offset` into `dst`.
    /// Thread-safe on Windows (`seek_read`) and Unix (`read_at`) with zero file-cursor mutation!
    pub fn read_span_into(
        &self,
        span: TensorFileSpan,
        rel_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), GgufError> {
        let file = self
            .files
            .get(span.file_id as usize)
            .ok_or_else(|| GgufError::InvalidShape(format!("invalid file_id {}", span.file_id)))?;
        let end = rel_offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| GgufError::InvalidShape("read offset overflow".to_string()))?;
        if end > span.byte_len {
            return Err(GgufError::InvalidShape(format!(
                "read past tensor end: {end} > {}",
                span.byte_len
            )));
        }
        read_exact_at(file, span.byte_offset + rel_offset, dst)
    }

    /// Convenience helper reading an entire tensor into a freshly allocated `Vec<u8>`.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, GgufError> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let mut buf = vec![0u8; entry.span.byte_len as usize];
        self.read_span_into(entry.span, 0, &mut buf)?;
        Ok(buf)
    }

    /// Collects the set of distinct `QuantFormat` types present across all tensors.
    pub fn distinct_quants(&self) -> Vec<QuantFormat> {
        let mut out = Vec::new();
        for entry in self.tensors.values() {
            if let Some(q) = entry.quant {
                if !out.contains(&q) {
                    out.push(q);
                }
            }
        }
        out.sort_by_key(|q| *q as u16);
        out
    }

    /// Counts distinct `blk.{N}.*` layer indices present across all tensors.
    pub fn distinct_block_indices(&self) -> usize {
        let mut max_plus_one = 0usize;
        for name in self.tensors.keys() {
            if let Some(rest) = name.strip_prefix("blk.") {
                if let Some((num_str, _)) = rest.split_once('.') {
                    if let Ok(idx) = num_str.parse::<usize>() {
                        max_plus_one = max_plus_one.max(idx + 1);
                    }
                }
            }
        }
        max_plus_one
    }
}

fn is_gguf_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() {
        return false;
    }
    u32::from_le_bytes(magic) == GGUF_MAGIC
}

fn discover_shard_paths(path: &Path) -> Result<Vec<PathBuf>, GgufError> {
    if path.is_dir() {
        let mut found = Vec::new();
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let ep = entry.path();
            if ep.is_file() && is_gguf_file(&ep) {
                found.push(ep);
            }
        }
        return Ok(found);
    }

    if !path.is_file() {
        return Err(GgufError::NoShardsFound(path.display().to_string()));
    }

    // Check if this single file belongs to a multi-shard split in its parent directory
    let hdr = GgufHeader::from_file(path)?;
    let split_count = hdr.get_u32("split.count").unwrap_or(1);
    if split_count <= 1 {
        return Ok(vec![path.to_path_buf()]);
    }

    // Auto-discover sibling shards matching `-NNNNN-of-MMMMM.gguf` or all GGUFs in cache dir
    if let Some(parent) = path.parent() {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if let Some(of_pos) = fname.rfind("-of-") {
            if of_pos >= 6 {
                let prefix = &fname[..of_pos - 6];
                let mut siblings = Vec::new();
                for entry in fs::read_dir(parent)? {
                    let ep = entry?.path();
                    if ep.is_file() {
                        let ename = ep.file_name().and_then(|s| s.to_str()).unwrap_or("");
                        if ename.starts_with(prefix) && ename.contains("-of-") && is_gguf_file(&ep) {
                            siblings.push(ep);
                        }
                    }
                }
                if !siblings.is_empty() {
                    return Ok(siblings);
                }
            }
        }
    }

    Ok(vec![path.to_path_buf()])
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), GgufError> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(GgufError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during seek_read",
            )));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), GgufError> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(GgufError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during read_at",
            )));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(any(windows, unix)))]
fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> Result<(), GgufError> {
    use std::io::{Seek, SeekFrom};
    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read_exact(buf)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN4_CACHE_DIR: &str = r"D:\OfloClusterWorker\model-cache\sha2567ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265";

    #[test]
    fn live_parse_real_32gb_qwen4_35b_a3b_multi_shard_gguf() {
        let path = Path::new(QWEN4_CACHE_DIR);
        if !path.exists() {
            // Skip gracefully on CI hosts without the local 32 GB cache drive
            return;
        }
        let model = GgufModel::open(path).expect("failed to parse live Qwen4-35B-A3B shards");
        assert_eq!(model.shards.len(), 2, "expected 2 shards (backbone + PLE)");
        assert_eq!(model.tensor_count(), 912, "expected 911 + 1 PLE = 912 tensors");
        assert_eq!(model.shards[0].tensor_count, 911);
        assert_eq!(model.shards[1].tensor_count, 1);
        assert_eq!(model.meta.architecture, "qwen4exp");
        assert_eq!(model.meta.expert_count, 256);
        assert_eq!(model.meta.expert_used_count, 8);
        assert_eq!(model.meta.nextn_predict_layers, 1);
        assert_eq!(model.distinct_block_indices(), 41, "expected 40 backbone + blk.40 MTP = 41 blocks");

        let quants = model.distinct_quants();
        for required in [
            QuantFormat::Q4K,
            QuantFormat::Q5K,
            QuantFormat::IQ3S,
            QuantFormat::IQ4XS,
            QuantFormat::IQ4NL,
        ] {
            assert!(
                quants.contains(&required),
                "missing expected quant {required:?} in Qwen4-35B-A3B (found {quants:?})"
            );
        }

        // Verify PLE Shard 1 tensor exists and is readable at arbitrary row offsets
        let ple = model.ple_tensor().expect("missing per_layer_token_embd.weight");
        assert_eq!(ple.quant, Some(QuantFormat::IQ4NL));
        assert_eq!(ple.span.file_id, 1);
        let mut row0 = [0u8; 72];
        model.read_span_into(ple.span, 0, &mut row0).unwrap();

        // Verify expert slice span calculation on blk.0.ffn_gate_exps.weight
        let (exp0_span, exp_q) = model
            .expert_slice_span("blk.0.ffn_gate_exps.weight", 0)
            .expect("missing blk.0.ffn_gate_exps.weight");
        assert!(exp0_span.byte_len > 0);
        assert!(matches!(exp_q, QuantFormat::IQ3S | QuantFormat::IQ4XS | QuantFormat::Q4K));
    }
}
