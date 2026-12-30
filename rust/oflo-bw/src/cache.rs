//! Content-addressed atomic `.oflo-bw` (`OFLOBW01`) cache manager.
//!
//! Builds repacked `OfloTile128` tensors and contiguous 4 KiB-aligned `[gate, up, down]`
//! MoE expert slabs in parallel via `std::thread::scope`, writes atomically via
//! `.tmp.<pid>` + `sync_all()` + OS atomic rename, preserves PLE/Engram lookup tables
//! verbatim (`TensorFileSpan`), and auto-rebuilds if a cached file is missing or corrupt.

use crate::format::{
    crc32c, OfloBwDirectory, OfloBwExpertSlice, OfloBwHeader, OfloBwLookupEntry,
    OfloBwTensorEntry, TargetSmTrack, OFLO_BW_FLAG_EXPERT_SLAB_4K, OFLO_BW_FLAG_TILE128_SOA,
    OFLO_BW_FLAG_VERBATIM_LOOKUPS, OFLO_BW_HEADER_SECTOR_BYTES, OFLO_BW_MAGIC, OFLO_BW_VERSION,
};
use crate::repack_tile128::{pack_expert_slab_4k, repack_raw_gguf_to_tile128};
use crate::BwError;
use oflo_gguf::GgufModel;
use oflo_tensor::{align_up_4k, ExpertKey, QuantFormat, RepackLayout};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Configuration for content-addressed `.oflo-bw` cache artifacts.
#[derive(Debug, Clone)]
pub struct OfloBwCacheConfig {
    pub cache_dir: PathBuf,
    pub target_track: TargetSmTrack,
    pub num_threads: usize,
    pub verify_directory_crc: bool,
}

impl OfloBwCacheConfig {
    pub fn new(cache_dir: impl Into<PathBuf>, target_track: TargetSmTrack) -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            cache_dir: cache_dir.into(),
            target_track,
            num_threads: threads,
            verify_directory_crc: true,
        }
    }
}

/// Returns true for massive lookup tables (11.52 GB Qwen4 PLE / 110 GB DeepSeek Engram)
/// that must remain verbatim in their source GGUF shard with zero repacking.
pub fn is_verbatim_lookup_tensor(name: &str) -> bool {
    name == "per_layer_token_embd.weight"
        || name.contains("per_layer_token_embd")
        || name.contains("engram")
}

/// Opened `.oflo-bw` cache file with `O(1)` lookup indices for tensors, expert slabs,
/// and verbatim PLE/Engram spans.
#[derive(Debug)]
pub struct OfloBwFile {
    path: PathBuf,
    directory: OfloBwDirectory,
    tensor_index: FxHashMap<String, usize>,
    expert_index: FxHashMap<ExpertKey, usize>,
    lookup_index: FxHashMap<String, usize>,
}

impl OfloBwFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, BwError> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path)?;
        let mut hdr_buf = [0u8; OfloBwHeader::ENCODED_BYTES];
        f.read_exact(&mut hdr_buf)?;
        let header = OfloBwHeader::decode(&hdr_buf)?;

        f.seek(SeekFrom::Start(header.directory_offset))?;
        let mut dir_bytes = vec![0u8; header.directory_len as usize];
        f.read_exact(&mut dir_bytes)?;
        let directory = OfloBwDirectory::decode_tables(header, &dir_bytes)?;

        let mut tensor_index = FxHashMap::default();
        for (i, t) in directory.tensors.iter().enumerate() {
            tensor_index.insert(t.name.clone(), i);
        }
        let mut expert_index = FxHashMap::default();
        for (i, e) in directory.experts.iter().enumerate() {
            expert_index.insert(ExpertKey::new(e.layer_idx, e.expert_idx), i);
        }
        let mut lookup_index = FxHashMap::default();
        for (i, l) in directory.lookups.iter().enumerate() {
            lookup_index.insert(l.name.clone(), i);
        }

        Ok(Self {
            path,
            directory,
            tensor_index,
            expert_index,
            lookup_index,
        })
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn header(&self) -> &OfloBwHeader {
        &self.directory.header
    }

    #[inline]
    pub fn directory(&self) -> &OfloBwDirectory {
        &self.directory
    }

    #[inline]
    pub fn tensor(&self, name: &str) -> Option<&OfloBwTensorEntry> {
        self.tensor_index
            .get(name)
            .map(|&i| &self.directory.tensors[i])
    }

    #[inline]
    pub fn expert(&self, key: ExpertKey) -> Option<&OfloBwExpertSlice> {
        self.expert_index
            .get(&key)
            .map(|&i| &self.directory.experts[i])
    }

    #[inline]
    pub fn lookup(&self, name: &str) -> Option<&OfloBwLookupEntry> {
        self.lookup_index
            .get(name)
            .map(|&i| &self.directory.lookups[i])
    }

    /// Reads and verifies CRC32C of a repacked tensor payload from `.oflo-bw`.
    pub fn read_tensor_bytes(&self, name: &str, verify_crc: bool) -> Result<Vec<u8>, BwError> {
        let entry = self
            .tensor(name)
            .ok_or_else(|| BwError::TensorNotFound(name.to_string()))?;
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(entry.file_offset_4k))?;
        let mut buf = vec![0u8; entry.byte_len as usize];
        f.read_exact(&mut buf)?;
        if verify_crc {
            let actual = crc32c(&buf);
            if actual != entry.crc32c {
                return Err(BwError::ChecksumMismatch {
                    what: format!("tensor '{name}'"),
                    expected: entry.crc32c,
                    actual,
                });
            }
        }
        Ok(buf)
    }

    /// Reads a complete 4 KiB-aligned `[gate, up, down]` MoE expert slab from `.oflo-bw`.
    pub fn read_expert_slab(&self, key: ExpertKey, verify_crc: bool) -> Result<Vec<u8>, BwError> {
        let entry = self.expert(key).ok_or_else(|| {
            BwError::TensorNotFound(format!("expert L{} E{}", key.layer, key.expert_id))
        })?;
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(entry.file_offset_4k))?;
        let mut buf = vec![0u8; entry.slab.aligned_4k_bytes as usize];
        f.read_exact(&mut buf)?;
        if verify_crc {
            let actual = crc32c(&buf[..entry.slab.exact_bytes as usize]);
            if actual != entry.crc32c {
                return Err(BwError::ChecksumMismatch {
                    what: format!("expert L{} E{}", key.layer, key.expert_id),
                    expected: entry.crc32c,
                    actual,
                });
            }
        }
        Ok(buf)
    }
}

/// Input descriptor for synthetic / programmatic `.oflo-bw` artifact construction.
#[derive(Debug, Clone)]
pub struct SyntheticTensorInput {
    pub name: String,
    pub quant: QuantFormat,
    pub rows: usize,
    pub cols: usize,
    pub raw_gguf: Vec<u8>,
}

/// Input descriptor for one synthetic MoE expert triple `[gate, up, down]`.
#[derive(Debug, Clone)]
pub struct SyntheticExpertInput {
    pub layer_idx: u16,
    pub expert_idx: u16,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub gate_up_quant: QuantFormat,
    pub down_quant: QuantFormat,
    pub gate_raw: Vec<u8>,
    pub up_raw: Vec<u8>,
    pub down_raw: Vec<u8>,
}

/// Content-addressed `.oflo-bw` cache builder and loader.
pub struct OfloBwCache;

impl OfloBwCache {
    /// Deterministic filename `<sha256_prefix16>_<track>_v1.oflo-bw`.
    pub fn cache_path(
        cfg: &OfloBwCacheConfig,
        gguf_sha256: &[u8; 32],
    ) -> PathBuf {
        let mut hex = String::with_capacity(16);
        for &b in &gguf_sha256[..8] {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        cfg.cache_dir
            .join(format!("{hex}_{}_v{OFLO_BW_VERSION}.oflo-bw", cfg.target_track.as_tag()))
    }

    /// Opens an existing valid `.oflo-bw` matching `(gguf_sha256, target_track)`, or atomically
    /// builds one from the multi-shard `GgufModel` (keeping PLE/Engram verbatim).
    pub fn open_or_build(
        model: &GgufModel,
        cfg: &OfloBwCacheConfig,
    ) -> Result<OfloBwFile, BwError> {
        let gguf_sha = model.gguf_sha256;
        let target = Self::cache_path(cfg, &gguf_sha);
        if target.exists() {
            if let Ok(opened) = OfloBwFile::open(&target) {
                if opened.header().gguf_sha256 == gguf_sha
                    && opened.header().target_track == cfg.target_track
                {
                    return Ok(opened);
                }
            }
        }
        Self::build_from_gguf(model, cfg, &target)
    }

    /// Builds an `.oflo-bw` file atomically from a multi-shard `GgufModel`.
    pub fn build_from_gguf(
        model: &GgufModel,
        cfg: &OfloBwCacheConfig,
        target_path: &Path,
    ) -> Result<OfloBwFile, BwError> {
        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let gguf_sha = model.gguf_sha256;
        let mut lookups = Vec::new();
        type StackedExpertTriple = (Option<String>, Option<String>, Option<String>);
        let mut stacked_exps: BTreeMap<u16, StackedExpertTriple> = BTreeMap::new();
        let mut regular_names = Vec::new();

        for name in &model.tensor_order {
            let Some(entry) = model.tensor(name) else {
                continue;
            };
            let Some(quant) = entry.quant else {
                continue;
            };
            if is_verbatim_lookup_tensor(name) {
                let cols = entry.dims.first().copied().unwrap_or(1);
                let rows = entry
                    .dims
                    .iter()
                    .skip(1)
                    .copied()
                    .product::<u64>()
                    .max(1);
                lookups.push(OfloBwLookupEntry {
                    name: name.clone(),
                    quant,
                    rows,
                    cols,
                    source_span: entry.span,
                });
                continue;
            }
            if let Some((layer, kind)) = parse_stacked_expert_name(name) {
                let slot = stacked_exps.entry(layer).or_insert((None, None, None));
                match kind {
                    0 => slot.0 = Some(name.clone()),
                    1 => slot.1 = Some(name.clone()),
                    2 => slot.2 = Some(name.clone()),
                    _ => {}
                }
                continue;
            }
            regular_names.push(name.clone());
        }

        let tmp_path = temp_path_for(target_path);
        let mut writer = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_path)?;

        // Reserve 4 KiB header sector at offset 0.
        let zero_sector = vec![0u8; OFLO_BW_HEADER_SECTOR_BYTES as usize];
        writer.write_all(&zero_sector)?;
        let mut cursor_offset = OFLO_BW_HEADER_SECTOR_BYTES;

        let mut tensor_entries = Vec::with_capacity(regular_names.len());
        let mut expert_entries = Vec::new();

        // Pack regular tensors
        for name in &regular_names {
            let te = model
                .tensor(name)
                .ok_or_else(|| BwError::TensorNotFound(name.clone()))?;
            let Some(quant) = te.quant else {
                continue;
            };
            let raw = model.read_tensor_bytes(name)?;
            let cols = te.dims.first().copied().unwrap_or(1) as usize;
            let rows = te
                .dims
                .iter()
                .skip(1)
                .copied()
                .product::<u64>()
                .max(1) as usize;
            let can_tile128 = quant.is_quantized()
                && te.dims.len() == 2
                && rows >= 32
                && cols.is_multiple_of(quant.tile128_k() as usize);

            let (payload, layout) = if can_tile128 {
                (
                    repack_raw_gguf_to_tile128(&raw, rows, cols, quant)?,
                    RepackLayout::Tile128Soa,
                )
            } else {
                (raw, RepackLayout::RawGguf)
            };

            let crc = crc32c(&payload);
            let aligned = align_up_4k(payload.len() as u64);
            writer.write_all(&payload)?;
            let pad = (aligned - payload.len() as u64) as usize;
            if pad > 0 {
                writer.write_all(&zero_sector[..pad])?;
            }
            tensor_entries.push(OfloBwTensorEntry {
                name: name.clone(),
                quant,
                layout,
                rows: rows as u64,
                cols: cols as u64,
                file_offset_4k: cursor_offset,
                byte_len: payload.len() as u64,
                aligned_4k_len: aligned,
                crc32c: crc,
            });
            cursor_offset += aligned;
        }

        // Pack stacked 3D MoE expert tensors into contiguous 4 KiB `[gate, up, down]` slabs
        // using parallel std::thread::scope per layer!
        let n_threads = cfg.num_threads.max(1);
        for (layer_idx, (gate_opt, up_opt, down_opt)) in stacked_exps {
            let (Some(gate_name), Some(up_name), Some(down_name)) = (gate_opt, up_opt, down_opt)
            else {
                continue;
            };
            let g_info = model.tensor(&gate_name).unwrap();
            let u_info = model.tensor(&up_name).unwrap();
            let d_info = model.tensor(&down_name).unwrap();
            if g_info.dims.len() < 3 || u_info.dims.len() < 3 || d_info.dims.len() < 3 {
                continue;
            }
            let (Some(gu_q), Some(dn_q)) = (g_info.quant, d_info.quant) else {
                continue;
            };
            let hidden_dim = g_info.dims[0] as usize;
            let ffn_dim = g_info.dims[1] as usize;
            let n_experts = g_info.dims[2] as usize;

            let gate_all = model.read_tensor_bytes(&gate_name)?;
            let up_all = model.read_tensor_bytes(&up_name)?;
            let down_all = model.read_tensor_bytes(&down_name)?;
            let gate_one = gu_q.raw_matrix_bytes(ffn_dim as u64, hidden_dim as u64) as usize;
            let down_one = dn_q.raw_matrix_bytes(hidden_dim as u64, ffn_dim as u64) as usize;

            let packed_layer = pack_layer_experts_parallel(
                n_experts,
                n_threads,
                |e| {
                    let g_slice = &gate_all[e * gate_one..(e + 1) * gate_one];
                    let u_slice = &up_all[e * gate_one..(e + 1) * gate_one];
                    let d_slice = &down_all[e * down_one..(e + 1) * down_one];
                    pack_expert_slab_4k(g_slice, u_slice, d_slice, ffn_dim, hidden_dim, gu_q, dn_q)
                },
            )?;

            for (e, (slab_bytes, slab_layout)) in packed_layer.into_iter().enumerate() {
                let crc = crc32c(&slab_bytes[..slab_layout.exact_bytes as usize]);
                writer.write_all(&slab_bytes)?;
                expert_entries.push(OfloBwExpertSlice {
                    layer_idx,
                    expert_idx: e as u16,
                    gate_up_quant: gu_q,
                    down_quant: dn_q,
                    layout: RepackLayout::Tile128Soa,
                    hidden_dim: hidden_dim as u32,
                    ffn_dim: ffn_dim as u32,
                    file_offset_4k: cursor_offset,
                    slab: slab_layout,
                    crc32c: crc,
                });
                cursor_offset += slab_bytes.len() as u64;
            }
        }

        finalize_oflo_bw_file(
            writer,
            &tmp_path,
            target_path,
            cfg.target_track,
            gguf_sha,
            cursor_offset,
            tensor_entries,
            expert_entries,
            lookups,
        )
    }

    /// Builds an `.oflo-bw` artifact atomically from in-memory tensors, experts, and
    /// verbatim lookup spans (parallelized across `cfg.num_threads`).
    pub fn build_synthetic(
        cfg: &OfloBwCacheConfig,
        gguf_sha256: [u8; 32],
        tensors: &[SyntheticTensorInput],
        experts: &[SyntheticExpertInput],
        lookups: Vec<OfloBwLookupEntry>,
    ) -> Result<OfloBwFile, BwError> {
        fs::create_dir_all(&cfg.cache_dir)?;
        let target_path = Self::cache_path(cfg, &gguf_sha256);
        let tmp_path = temp_path_for(&target_path);

        let mut writer = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_path)?;

        let zero_sector = vec![0u8; OFLO_BW_HEADER_SECTOR_BYTES as usize];
        writer.write_all(&zero_sector)?;
        let mut cursor_offset = OFLO_BW_HEADER_SECTOR_BYTES;

        // Repack tensors in parallel
        let n_threads = cfg.num_threads.max(1);
        let repacked_tensors = parallel_map(tensors, n_threads, |t| {
            let can_tile128 = t.quant.is_quantized()
                && t.rows >= 32
                && t.cols.is_multiple_of(t.quant.tile128_k() as usize);
            let (bytes, layout) = if can_tile128 {
                (
                    repack_raw_gguf_to_tile128(&t.raw_gguf, t.rows, t.cols, t.quant)?,
                    RepackLayout::Tile128Soa,
                )
            } else {
                (t.raw_gguf.clone(), RepackLayout::RawGguf)
            };
            let crc = crc32c(&bytes);
            Ok((bytes, layout, crc))
        })?;

        let mut tensor_entries = Vec::with_capacity(tensors.len());
        for (t, (bytes, layout, crc)) in tensors.iter().zip(repacked_tensors) {
            let aligned = align_up_4k(bytes.len() as u64);
            writer.write_all(&bytes)?;
            let pad = (aligned - bytes.len() as u64) as usize;
            if pad > 0 {
                writer.write_all(&zero_sector[..pad])?;
            }
            tensor_entries.push(OfloBwTensorEntry {
                name: t.name.clone(),
                quant: t.quant,
                layout,
                rows: t.rows as u64,
                cols: t.cols as u64,
                file_offset_4k: cursor_offset,
                byte_len: bytes.len() as u64,
                aligned_4k_len: aligned,
                crc32c: crc,
            });
            cursor_offset += aligned;
        }

        // Pack expert slabs in parallel
        let packed_experts = parallel_map(experts, n_threads, |e| {
            let (slab_bytes, slab_layout) = pack_expert_slab_4k(
                &e.gate_raw,
                &e.up_raw,
                &e.down_raw,
                e.ffn_dim,
                e.hidden_dim,
                e.gate_up_quant,
                e.down_quant,
            )?;
            let crc = crc32c(&slab_bytes[..slab_layout.exact_bytes as usize]);
            Ok((slab_bytes, slab_layout, crc))
        })?;

        let mut expert_entries = Vec::with_capacity(experts.len());
        for (e, (slab_bytes, slab_layout, crc)) in experts.iter().zip(packed_experts) {
            writer.write_all(&slab_bytes)?;
            expert_entries.push(OfloBwExpertSlice {
                layer_idx: e.layer_idx,
                expert_idx: e.expert_idx,
                gate_up_quant: e.gate_up_quant,
                down_quant: e.down_quant,
                layout: RepackLayout::Tile128Soa,
                hidden_dim: e.hidden_dim as u32,
                ffn_dim: e.ffn_dim as u32,
                file_offset_4k: cursor_offset,
                slab: slab_layout,
                crc32c: crc,
            });
            cursor_offset += slab_bytes.len() as u64;
        }

        finalize_oflo_bw_file(
            writer,
            &tmp_path,
            &target_path,
            cfg.target_track,
            gguf_sha256,
            cursor_offset,
            tensor_entries,
            expert_entries,
            lookups,
        )
    }

    /// Opens an existing cache file if valid and matching `gguf_sha256` & `target_track`,
    /// otherwise invokes `rebuild_fn` to recreate it atomically.
    pub fn open_or_rebuild_with<F>(
        cfg: &OfloBwCacheConfig,
        gguf_sha256: [u8; 32],
        rebuild_fn: F,
    ) -> Result<(OfloBwFile, bool), BwError>
    where
        F: FnOnce() -> Result<OfloBwFile, BwError>,
    {
        let path = Self::cache_path(cfg, &gguf_sha256);
        if path.exists() {
            if let Ok(file) = OfloBwFile::open(&path) {
                if file.header().gguf_sha256 == gguf_sha256
                    && file.header().target_track == cfg.target_track
                {
                    return Ok((file, false));
                }
            }
        }
        let rebuilt = rebuild_fn()?;
        Ok((rebuilt, true))
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_oflo_bw_file(
    mut writer: File,
    tmp_path: &Path,
    target_path: &Path,
    target_track: TargetSmTrack,
    gguf_sha256: [u8; 32],
    directory_offset: u64,
    tensors: Vec<OfloBwTensorEntry>,
    experts: Vec<OfloBwExpertSlice>,
    lookups: Vec<OfloBwLookupEntry>,
) -> Result<OfloBwFile, BwError> {
    let mut dir = OfloBwDirectory {
        header: OfloBwHeader {
            magic: OFLO_BW_MAGIC,
            version: OFLO_BW_VERSION,
            target_track,
            layout_flags: OFLO_BW_FLAG_TILE128_SOA
                | OFLO_BW_FLAG_EXPERT_SLAB_4K
                | OFLO_BW_FLAG_VERBATIM_LOOKUPS,
            gguf_sha256,
            tensor_count: tensors.len() as u32,
            expert_slice_count: experts.len() as u32,
            lookup_count: lookups.len() as u32,
            directory_offset,
            directory_len: 0,
            directory_crc32c: 0,
        },
        tensors,
        experts,
        lookups,
    };

    let dir_bytes = dir.encode_tables()?;
    dir.header.directory_len = dir_bytes.len() as u64;
    dir.header.directory_crc32c = crc32c(&dir_bytes);

    writer.write_all(&dir_bytes)?;
    let end_aligned = align_up_4k(directory_offset + dir_bytes.len() as u64);
    let tail_pad = (end_aligned - (directory_offset + dir_bytes.len() as u64)) as usize;
    if tail_pad > 0 {
        writer.write_all(&vec![0u8; tail_pad])?;
    }

    // Write completed header at offset 0 and flush to disk before atomic rename
    writer.seek(SeekFrom::Start(0))?;
    writer.write_all(&dir.header.encode())?;
    writer.sync_all()?;
    drop(writer);

    atomic_replace_file(tmp_path, target_path)?;
    OfloBwFile::open(target_path)
}

fn temp_path_for(target: &Path) -> PathBuf {
    let pid = std::process::id();
    let mut name = target
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "cache.oflo-bw".into());
    name.push(format!(".tmp.{pid}"));
    target.with_file_name(name)
}

fn atomic_replace_file(src: &Path, dst: &Path) -> Result<(), BwError> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
        const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
        #[link(name = "kernel32")]
        extern "system" {
            fn MoveFileExW(
                lpExistingFileName: *const u16,
                lpNewFileName: *const u16,
                dwFlags: u32,
            ) -> i32;
        }
        let mut s_wide: Vec<u16> = src.as_os_str().encode_wide().collect();
        s_wide.push(0);
        let mut d_wide: Vec<u16> = dst.as_os_str().encode_wide().collect();
        d_wide.push(0);
        let ok = unsafe {
            MoveFileExW(
                s_wide.as_ptr(),
                d_wide.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok == 0 {
            return Err(BwError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        fs::rename(src, dst)?;
        Ok(())
    }
}

fn parse_stacked_expert_name(name: &str) -> Option<(u16, u8)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer = layer_str.parse::<u16>().ok()?;
    match suffix {
        "ffn_gate_exps.weight" => Some((layer, 0)),
        "ffn_up_exps.weight" => Some((layer, 1)),
        "ffn_down_exps.weight" => Some((layer, 2)),
        _ => None,
    }
}

fn parallel_map<T, R, F>(items: &[T], num_threads: usize, f: F) -> Result<Vec<R>, BwError>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R, BwError> + Sync,
{
    if items.len() <= 1 || num_threads <= 1 {
        return items.iter().map(f).collect();
    }
    let workers = num_threads.min(items.len());
    let chunk_size = items.len().div_ceil(workers);
    let mut out = Vec::with_capacity(items.len());
    std::thread::scope(|s| -> Result<(), BwError> {
        let mut handles = Vec::with_capacity(workers);
        for chunk in items.chunks(chunk_size) {
            let f_ref = &f;
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for item in chunk {
                    local.push(f_ref(item)?);
                }
                Ok::<Vec<R>, BwError>(local)
            }));
        }
        for h in handles {
            let part = h
                .join()
                .map_err(|_| BwError::DirectIo("repack worker panicked".into()))??;
            out.extend(part);
        }
        Ok(())
    })?;
    Ok(out)
}

fn pack_layer_experts_parallel<R, F>(
    n_experts: usize,
    num_threads: usize,
    f: F,
) -> Result<Vec<R>, BwError>
where
    R: Send,
    F: Fn(usize) -> Result<R, BwError> + Sync,
{
    let indices: Vec<usize> = (0..n_experts).collect();
    parallel_map(&indices, num_threads, |&idx| f(idx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repack_tile128::unpack_tile128_to_raw_gguf;
    use oflo_tensor::TensorFileSpan;

    #[test]
    fn test_atomic_cache_build_reopen_and_corruption_rebuild() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg = OfloBwCacheConfig::new(dir.path(), TargetSmTrack::Sm120GeForce);
        let sha = [0x42u8; 32];

        let t_rows = 64usize;
        let t_cols = 256usize;
        let t_raw = vec![0x5Au8; QuantFormat::Q4K.raw_matrix_bytes(t_rows as u64, t_cols as u64) as usize];

        let e_ffn = 256usize;
        let e_hid = 256usize;
        let g_raw = vec![0x11u8; QuantFormat::IQ3S.raw_matrix_bytes(e_ffn as u64, e_hid as u64) as usize];
        let u_raw = vec![0x22u8; QuantFormat::IQ3S.raw_matrix_bytes(e_ffn as u64, e_hid as u64) as usize];
        let d_raw = vec![0x33u8; QuantFormat::IQ4XS.raw_matrix_bytes(e_hid as u64, e_ffn as u64) as usize];

        let tensors = vec![SyntheticTensorInput {
            name: "blk.0.attn_q.weight".into(),
            quant: QuantFormat::Q4K,
            rows: t_rows,
            cols: t_cols,
            raw_gguf: t_raw.clone(),
        }];
        let experts = vec![SyntheticExpertInput {
            layer_idx: 0,
            expert_idx: 7,
            hidden_dim: e_hid,
            ffn_dim: e_ffn,
            gate_up_quant: QuantFormat::IQ3S,
            down_quant: QuantFormat::IQ4XS,
            gate_raw: g_raw,
            up_raw: u_raw,
            down_raw: d_raw.clone(),
        }];
        let lookups = vec![OfloBwLookupEntry {
            name: "per_layer_token_embd.weight".into(),
            quant: QuantFormat::IQ4NL,
            rows: 160_003_584,
            cols: 128,
            source_span: TensorFileSpan::new(1, 4096, 11_520_258_048),
        }];

        let built =
            OfloBwCache::build_synthetic(&cfg, sha, &tensors, &experts, lookups.clone()).unwrap();
        assert_eq!(built.header().tensor_count, 1);
        assert_eq!(built.header().expert_slice_count, 1);
        assert_eq!(built.header().lookup_count, 1);
        assert!(built.lookup("per_layer_token_embd.weight").is_some());

        // Cache hit: open_or_rebuild_with must NOT rebuild
        let (reopened, rebuilt_flag) = OfloBwCache::open_or_rebuild_with(&cfg, sha, || {
            panic!("should have hit valid cache!");
        })
        .unwrap();
        assert!(!rebuilt_flag);

        // Verify repacked tensor and 4 KiB-aligned expert slab match bit-for-bit
        let t_bytes = reopened.read_tensor_bytes("blk.0.attn_q.weight", true).unwrap();
        let t_unpacked = unpack_tile128_to_raw_gguf(&t_bytes, t_rows, t_cols, QuantFormat::Q4K).unwrap();
        assert_eq!(t_unpacked, t_raw);

        let key = ExpertKey::new(0, 7);
        let e_meta = reopened.expert(key).unwrap();
        assert_eq!(e_meta.file_offset_4k % 4096, 0);
        assert_eq!(e_meta.slab.aligned_4k_bytes % 4096, 0);
        let slab = reopened.read_expert_slab(key, true).unwrap();
        let d_slice = &slab[e_meta.slab.down_offset as usize
            ..e_meta.slab.down_offset as usize + d_raw.len()];
        assert_eq!(
            unpack_tile128_to_raw_gguf(d_slice, e_hid, e_ffn, QuantFormat::IQ4XS).unwrap(),
            d_raw
        );

        // Corrupt the header magic and verify auto-rebuild kicks in cleanly
        let cache_path = OfloBwCache::cache_path(&cfg, &sha);
        let mut corrupt = fs::read(&cache_path).unwrap();
        corrupt[0] ^= 0xFF;
        fs::write(&cache_path, &corrupt).unwrap();

        let (healed, rebuilt_flag2) = OfloBwCache::open_or_rebuild_with(&cfg, sha, || {
            OfloBwCache::build_synthetic(&cfg, sha, &tensors, &experts, lookups.clone())
        })
        .unwrap();
        assert!(rebuilt_flag2);
        assert_eq!(healed.header().magic, OFLO_BW_MAGIC);
    }
}
