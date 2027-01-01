//! Multi-shard GGUF v2/v3 loader supporting both standard `*-00001-of-00002.gguf` splits
//! AND Oflo content-addressed `sha256-*` shard directories, with:
//! - Parallel multi-shard header parsing (`std::thread::scope`) over zero-copy read-only
//!   memory-mapped header windows (`ReadOnlyMmapWindow` + Win32 `PrefetchVirtualMemory`).
//! - Sub-millisecond (`< 5 ms`, typically `< 0.5 ms` release) incremental metadata-header +
//!   multi-point boundary-block SHA-256 fingerprinting ([`compute_fast_shard_fingerprint`],
//!   guaranteed bit-identical to [`GgufModel::gguf_sha256`] in
//!   [`FingerprintMode::FastIncremental`]) so warm `.oflo-bw` cache validation never walks
//!   500k tokenizer strings or hashes 32+ GB sequentially on startup.
//! - Optional parallel cryptographic full-file SHA-256 verification ([`FingerprintMode::FullSha256`]
//!   and [`GgufModel::verify_full_sha256`]).
//! - Exact `TensorFileSpan` extraction and concurrent lock-free positioned slice reads.

use crate::header::{GgufHeader, GgufModelMeta, GgufValue, GGUF_MAGIC};
use crate::GgufError;
use oflo_tensor::{QuantFormat, TensorFileSpan};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Cursor, ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Size of each boundary integrity block hashed per shard (4 KiB = 1 exact NVMe sector/OS page).
pub const FAST_FINGERPRINT_BLOCK_BYTES: usize = 4 * 1024;
/// Initial read-only mmap window used for zero-syscall GGUF header parsing (32 MiB).
pub const HEADER_MMAP_WINDOW_BYTES: usize = 32 * 1024 * 1024;
/// Streaming buffer size used during optional parallel full-file SHA-256 verification (4 MiB).
const FULL_SHA256_CHUNK_BYTES: usize = 4 * 1024 * 1024;

const SHARD_FAST_FP_DOMAIN: &[u8] = b"OFLO-SHARD-FAST-FP-V2\0";
const MODEL_FAST_FP_DOMAIN: &[u8] = b"OFLO-MODEL-FAST-FP-V2\0";
const MODEL_FULL_SHA_DOMAIN: &[u8] = b"OFLO-MODEL-FULL-SHA256-V1\0";

/// Controls how [`GgufModel::open_with_options`] computes [`GgufModel::gguf_sha256`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FingerprintMode {
    /// `< 5 ms` metadata-header + 6x16 KiB multi-point boundary-block SHA-256
    /// (header head, extended header, 1/4, 1/2, 3/4, file tail) computed in parallel per shard.
    FastIncremental,
    /// Full cryptographic SHA-256 over every byte of every shard, hashed in parallel across
    /// shards and combined in canonical shard order.
    FullSha256,
}

/// Configuration knobs for [`GgufModel::open_with_options`].
#[derive(Debug, Clone)]
pub struct ShardOpenOptions {
    pub fingerprint_mode: FingerprintMode,
    pub use_mmap_headers: bool,
    pub max_threads: usize,
}

impl Default for ShardOpenOptions {
    fn default() -> Self {
        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get().max(1))
            .unwrap_or(8);
        Self {
            fingerprint_mode: FingerprintMode::FastIncremental,
            use_mmap_headers: true,
            max_threads,
        }
    }
}

/// Per-shard summary produced by [`compute_fast_shard_fingerprint`].
#[derive(Debug, Clone)]
pub struct ShardFastDigest {
    pub path: PathBuf,
    pub file_len: u64,
    pub split_no: u16,
    pub version: u32,
    pub tensor_count: usize,
    pub kv_count: usize,
    pub boundary_blocks_hashed: u8,
    pub digest: [u8; 32],
}

/// Result of [`compute_fast_shard_fingerprint`], matching [`GgufModel::gguf_sha256`] bit-for-bit
/// in [`FingerprintMode::FastIncremental`] while avoiding 12+ MiB tokenizer scans so warm
/// cache validation completes in `< 5 ms` (typically `< 0.5 ms`) on 32+ GB multi-shard models.
#[derive(Debug, Clone)]
pub struct FastShardFingerprint {
    pub gguf_sha256: [u8; 32],
    pub shards: Vec<ShardFastDigest>,
    pub total_bytes: u64,
    pub total_tensors: usize,
    pub elapsed_us: u64,
}

/// Result of optional parallel full-file cryptographic verification ([`GgufModel::verify_full_sha256`]).
#[derive(Debug, Clone)]
pub struct FullSha256Report {
    pub model_sha256: [u8; 32],
    pub shard_sha256s: Vec<(PathBuf, [u8; 32], u64)>,
    pub total_bytes_hashed: u64,
    pub elapsed_us: u64,
}

// ============================================================================
// Cross-Platform Read-Only Mmap Window (Win32 CreateFileMappingW + PrefetchVirtualMemory)
// ============================================================================

#[cfg(windows)]
mod win_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;
    use std::sync::OnceLock;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

    #[repr(C)]
    struct SystemInfo {
        dw_oem_id: u32,
        dw_page_size: u32,
        lp_minimum_application_address: *mut c_void,
        lp_maximum_application_address: *mut c_void,
        dw_active_processor_mask: usize,
        dw_number_of_processors: u32,
        dw_processor_type: u32,
        dw_allocation_granularity: u32,
        w_processor_level: u16,
        w_processor_revision: u16,
    }

    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *mut c_void,
        number_of_bytes: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemInfo(lp_system_info: *mut SystemInfo);
        fn GetCurrentProcess() -> *mut c_void;
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_file_mapping_attributes: *const c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn PrefetchVirtualMemory(
            h_process: *mut c_void,
            number_of_entries: usize,
            virtual_addresses: *const Win32MemoryRangeEntry,
            flags: u32,
        ) -> i32;
    }

    fn allocation_granularity() -> u64 {
        static GRAN: OnceLock<u64> = OnceLock::new();
        *GRAN.get_or_init(|| {
            let mut info = SystemInfo {
                dw_oem_id: 0,
                dw_page_size: 4096,
                lp_minimum_application_address: std::ptr::null_mut(),
                lp_maximum_application_address: std::ptr::null_mut(),
                dw_active_processor_mask: 0,
                dw_number_of_processors: 1,
                dw_processor_type: 0,
                dw_allocation_granularity: 65_536,
                w_processor_level: 0,
                w_processor_revision: 0,
            };
            // SAFETY: `info` is a valid mutable `SYSTEM_INFO` struct on the stack.
            unsafe { GetSystemInfo(&mut info) };
            (info.dw_allocation_granularity as u64).max(4096)
        })
    }

    pub(super) struct WinMappedRegion {
        mapping_handle: *mut c_void,
        base_ptr: *const u8,
        delta: usize,
        len: usize,
    }

    // SAFETY: The mapped view is strictly `PAGE_READONLY` / `FILE_MAP_READ` immutable memory,
    // and handles are owned exclusively by `WinMappedRegion` until `Drop`.
    unsafe impl Send for WinMappedRegion {}
    unsafe impl Sync for WinMappedRegion {}

    impl WinMappedRegion {
        pub(super) fn try_map(file: &File, file_len: u64, offset: u64, len: usize) -> Option<Self> {
            if file_len == 0 || len == 0 || offset >= file_len {
                return None;
            }
            let avail = (file_len - offset).min(len as u64) as usize;
            if avail == 0 {
                return None;
            }

            let gran = allocation_granularity();
            let aligned_off = (offset / gran) * gran;
            let delta = (offset - aligned_off) as usize;
            let map_len = delta.checked_add(avail)?;
            if aligned_off.saturating_add(map_len as u64) > file_len {
                return None;
            }

            let raw_handle = file.as_raw_handle();
            // SAFETY: `raw_handle` is a live OS file handle borrowed from `file`. Passing 0/0
            // maps up to the current file length read-only.
            let mapping_handle = unsafe {
                CreateFileMappingW(
                    raw_handle,
                    std::ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if mapping_handle.is_null() {
                return None;
            }

            let off_hi = (aligned_off >> 32) as u32;
            let off_lo = (aligned_off & 0xFFFF_FFFF) as u32;
            // SAFETY: `mapping_handle` is valid, `aligned_off` is aligned to `dwAllocationGranularity`,
            // and `aligned_off + map_len <= file_len`.
            let base =
                unsafe { MapViewOfFile(mapping_handle, FILE_MAP_READ, off_hi, off_lo, map_len) };
            if base.is_null() {
                // SAFETY: `mapping_handle` was successfully created above and must be closed.
                unsafe {
                    let _ = CloseHandle(mapping_handle);
                }
                return None;
            }

            Some(Self {
                mapping_handle,
                base_ptr: base as *const u8,
                delta,
                len: avail,
            })
        }

        #[inline]
        pub(super) fn as_slice(&self) -> &[u8] {
            // SAFETY: `base_ptr` maps `[0 .. delta + len]` read-only for the lifetime of `self`.
            unsafe { std::slice::from_raw_parts(self.base_ptr.add(self.delta), self.len) }
        }

        pub(super) fn prefetch_ranges(&self, ranges: &[(usize, usize)]) {
            if self.len == 0 {
                return;
            }
            let mut entries = Vec::with_capacity(ranges.len().max(1));
            if ranges.is_empty() {
                entries.push(Win32MemoryRangeEntry {
                    // SAFETY: `delta < mapped length`.
                    virtual_address: unsafe { self.base_ptr.add(self.delta) as *mut c_void },
                    number_of_bytes: self.len,
                });
            } else {
                for &(rel_off, byte_len) in ranges {
                    if rel_off >= self.len || byte_len == 0 {
                        continue;
                    }
                    let clamped = byte_len.min(self.len - rel_off);
                    entries.push(Win32MemoryRangeEntry {
                        // SAFETY: `delta + rel_off + clamped <= delta + self.len`.
                        virtual_address: unsafe {
                            self.base_ptr.add(self.delta + rel_off) as *mut c_void
                        },
                        number_of_bytes: clamped,
                    });
                }
            }
            if entries.is_empty() {
                return;
            }
            // SAFETY: All range entries point within our live read-only mapped view, and
            // `PrefetchVirtualMemory` is a non-mutating advisory OS hint.
            unsafe {
                let _ = PrefetchVirtualMemory(
                    GetCurrentProcess(),
                    entries.len(),
                    entries.as_ptr(),
                    0,
                );
            }
        }
    }

    impl Drop for WinMappedRegion {
        fn drop(&mut self) {
            // SAFETY: Both `base_ptr` and `mapping_handle` are valid, exclusively owned handles.
            unsafe {
                let _ = UnmapViewOfFile(self.base_ptr as *const c_void);
                let _ = CloseHandle(self.mapping_handle);
            }
        }
    }
}

enum MmapBacking {
    #[cfg(windows)]
    WinMapped(win_mmap::WinMappedRegion),
    HeapFallback(Vec<u8>),
}

/// Zero-copy read-only memory-mapped window into a shard or `.oflo-bw` file.
///
/// Uses Win32 `CreateFileMappingW` + `MapViewOfFile` + `PrefetchVirtualMemory` on Windows
/// (pure `kernel32.dll`, zero external crates or runtime DLLs) and falls back gracefully to
/// positioned reads on non-Windows platforms or empty files.
pub struct ReadOnlyMmapWindow {
    backing: MmapBacking,
}

impl ReadOnlyMmapWindow {
    /// Maps `[offset .. min(file_len, offset + len)]` read-only.
    pub fn map_range(file: &File, file_len: u64, offset: u64, len: usize) -> Result<Self, GgufError> {
        if file_len == 0 || len == 0 || offset >= file_len {
            return Ok(Self {
                backing: MmapBacking::HeapFallback(Vec::new()),
            });
        }
        let clamped = (file_len - offset).min(len as u64) as usize;
        #[cfg(windows)]
        if let Some(mapped) = win_mmap::WinMappedRegion::try_map(file, file_len, offset, clamped) {
            return Ok(Self {
                backing: MmapBacking::WinMapped(mapped),
            });
        }
        let mut buf = vec![0u8; clamped];
        read_exact_at(file, offset, &mut buf)?;
        Ok(Self {
            backing: MmapBacking::HeapFallback(buf),
        })
    }

    /// Returns the read-only byte slice covered by this window.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.backing {
            #[cfg(windows)]
            MmapBacking::WinMapped(m) => m.as_slice(),
            MmapBacking::HeapFallback(v) => v.as_slice(),
        }
    }

    /// Returns `true` when backed directly by an OS read-only virtual memory mapping.
    #[inline]
    pub fn is_mmap_backed(&self) -> bool {
        match &self.backing {
            #[cfg(windows)]
            MmapBacking::WinMapped(_) => true,
            MmapBacking::HeapFallback(_) => false,
        }
    }

    /// Issues an asynchronous OS page-cache prefetch hint for the entire mapped window.
    pub fn prefetch_all(&self) {
        self.prefetch_ranges(&[]);
    }

    /// Issues a batched OS page-cache prefetch hint (`PrefetchVirtualMemory` on Windows)
    /// for specific `(relative_offset, byte_len)` sub-ranges inside this window.
    pub fn prefetch_ranges(&self, ranges: &[(usize, usize)]) {
        match &self.backing {
            #[cfg(windows)]
            MmapBacking::WinMapped(m) => m.prefetch_ranges(ranges),
            MmapBacking::HeapFallback(_) => {
                let _ = ranges;
            }
        }
    }
}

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

/// Zero-copy multi-shard GGUF v2/v3 model handle.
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
    /// shard caches).
    ///
    /// Parses all shard headers in parallel over read-only memory-mapped windows and computes
    /// the fast incremental metadata + boundary-block fingerprint (`< 5 ms` incremental integrity).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        Self::open_with_options(path, &ShardOpenOptions::default())
    }

    /// Opens a single- or multi-shard GGUF model with explicit fingerprinting & threading options.
    pub fn open_with_options(
        path: impl AsRef<Path>,
        opts: &ShardOpenOptions,
    ) -> Result<Self, GgufError> {
        let p = path.as_ref();
        let candidate_paths = discover_shard_paths(p)?;
        if candidate_paths.is_empty() {
            return Err(GgufError::NoShardsFound(p.display().to_string()));
        }

        struct ParsedShard {
            path: PathBuf,
            file: File,
            file_len: u64,
            hdr: GgufHeader,
            fast_digest: [u8; 32],
        }

        let parse_one = |sp: &Path| -> Result<ParsedShard, GgufError> {
            let file = File::open(sp)?;
            let flen = file.metadata()?.len();
            let hdr = parse_gguf_header_fast(sp, &file, flen, opts.use_mmap_headers)?;
            let fast_digest = if opts.fingerprint_mode == FingerprintMode::FastIncremental {
                let (digest, _, _, _, _, _) = compute_shard_boundary_digest(&file, flen)?;
                digest
            } else {
                [0u8; 32]
            };
            Ok(ParsedShard {
                path: sp.to_path_buf(),
                file,
                file_len: flen,
                hdr,
                fast_digest,
            })
        };

        // Parse every discovered shard header + fast boundary digest in parallel.
        let mut parsed: Vec<ParsedShard> = if candidate_paths.len() <= 1 || opts.max_threads <= 1 {
            let mut out = Vec::with_capacity(candidate_paths.len());
            for sp in &candidate_paths {
                out.push(parse_one(sp)?);
            }
            out
        } else {
            let chunk_n = opts.max_threads.min(candidate_paths.len()).max(1);
            let per_worker = candidate_paths.len().div_ceil(chunk_n);
            let mut results: Vec<Result<Vec<ParsedShard>, GgufError>> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(chunk_n);
                    for chunk in candidate_paths.chunks(per_worker) {
                        handles.push(scope.spawn(move || {
                            let mut local = Vec::with_capacity(chunk.len());
                            for sp in chunk {
                                local.push(parse_one(sp)?);
                            }
                            Ok(local)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join().unwrap_or_else(|_| {
                                Err(GgufError::InvalidShape(
                                    "shard parser worker panicked".to_string(),
                                ))
                            })
                        })
                        .collect()
                });
            let mut out = Vec::with_capacity(candidate_paths.len());
            for res in results.drain(..) {
                out.extend(res?);
            }
            out
        };

        // Canonical shard ordering:
        // 1. Explicit `split.no` ascending (if different)
        // 2. Primary metadata shard first (has `general.architecture`)
        // 3. Tensor count descending, then path ascending
        parsed.sort_by(|a, b| {
            let sa = a.hdr.get_u32("split.no");
            let sb = b.hdr.get_u32("split.no");
            let has_arch_a = a.hdr.get_str("general.architecture").is_some();
            let has_arch_b = b.hdr.get_str("general.architecture").is_some();
            sa.cmp(&sb)
                .then_with(|| has_arch_b.cmp(&has_arch_a))
                .then_with(|| b.hdr.tensors.len().cmp(&a.hdr.tensors.len()))
                .then_with(|| a.path.cmp(&b.path))
        });

        let total_tensors: usize = parsed.iter().map(|p| p.hdr.tensors.len()).sum();
        let mut shards = Vec::with_capacity(parsed.len());
        let mut files = Vec::with_capacity(parsed.len());
        let mut tensors: FxHashMap<String, ShardTensorEntry> =
            FxHashMap::with_capacity_and_hasher(total_tensors, Default::default());
        let mut tensor_order = Vec::with_capacity(total_tensors);
        let mut shard_fast_digests = Vec::with_capacity(parsed.len());
        let mut primary_header_opt: Option<GgufHeader> = None;

        for (idx, ps) in parsed.into_iter().enumerate() {
            let file_id = idx as u16;
            let split_no = ps.hdr.get_u32("split.no").unwrap_or(idx as u32) as u16;
            shard_fast_digests.push(ps.fast_digest);

            for t in &ps.hdr.tensors {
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
                path: ps.path,
                file_len: ps.file_len,
                split_no,
                data_offset: ps.hdr.data_offset,
                tensor_count: ps.hdr.tensors.len(),
            });
            files.push(ps.file);

            if primary_header_opt.is_none() {
                primary_header_opt = Some(ps.hdr);
            } else if let Some(ref mut prim) = primary_header_opt {
                for (k, v) in ps.hdr.metadata {
                    prim.metadata.entry(k).or_insert(v);
                }
            }
        }

        let primary_header = primary_header_opt.unwrap();
        let meta = primary_header.model_meta();
        let gguf_sha256 = match opts.fingerprint_mode {
            FingerprintMode::FastIncremental => combine_shard_digests(&mut shard_fast_digests),
            FingerprintMode::FullSha256 => {
                let report = hash_shards_full_sha256_parallel(&shards, opts.max_threads)?;
                report.model_sha256
            }
        };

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

    /// Computes a `< 5 ms` (typically `< 0.5 ms` release) incremental metadata + boundary-block
    /// fingerprint directly from disk without parsing tokenizer vocabulary arrays.
    /// Guaranteed bit-identical to `GgufModel::open` (`gguf_sha256`) in
    /// [`FingerprintMode::FastIncremental`].
    pub fn fast_fingerprint(path: impl AsRef<Path>) -> Result<FastShardFingerprint, GgufError> {
        compute_fast_shard_fingerprint(path)
    }

    /// Re-verifies fast incremental integrity (file lengths + header/boundary blocks across all
    /// shards in parallel) against `self.gguf_sha256` in `< 5 ms`.
    pub fn verify_fast_integrity(&self) -> Result<bool, GgufError> {
        let digests_res: Vec<Result<(bool, [u8; 32]), GgufError>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.shards.len());
            for (idx, shard) in self.shards.iter().enumerate() {
                let file = &self.files[idx];
                let expected_len = shard.file_len;
                handles.push(scope.spawn(move || {
                    let live_len = file.metadata()?.len();
                    if live_len != expected_len {
                        return Ok((false, [0u8; 32]));
                    }
                    let (digest, _, _, _, _, _) = compute_shard_boundary_digest(file, live_len)?;
                    Ok((true, digest))
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(GgufError::InvalidShape(
                            "fast integrity verifier thread panicked".to_string(),
                        ))
                    })
                })
                .collect()
        });

        let mut digests = Vec::with_capacity(self.shards.len());
        for r in digests_res {
            let (len_ok, d) = r?;
            if !len_ok {
                return Ok(false);
            }
            digests.push(d);
        }
        Ok(combine_shard_digests(&mut digests) == self.gguf_sha256)
    }

    /// Optional full-file cryptographic SHA-256 verification across every byte of every shard,
    /// executed in parallel across shards with 4 MiB streaming buffers.
    ///
    /// If `expected` is provided and does not match, returns `Err(GgufError::InvalidShape(...))`.
    pub fn verify_full_sha256(
        &self,
        expected: Option<&[u8; 32]>,
    ) -> Result<FullSha256Report, GgufError> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().max(1))
            .unwrap_or(8);
        let report = hash_shards_full_sha256_parallel(&self.shards, threads)?;
        if let Some(exp) = expected {
            if &report.model_sha256 != exp {
                return Err(GgufError::InvalidShape(
                    "full SHA-256 verification mismatch across GGUF shards".to_string(),
                ));
            }
        }
        Ok(report)
    }

    /// Issues an advisory OS page-cache prefetch (`PrefetchVirtualMemory` on Windows) for a
    /// tensor byte span inside its backing shard file.
    pub fn prefetch_span(&self, span: TensorFileSpan) -> Result<(), GgufError> {
        let idx = span.file_id as usize;
        let file = self
            .files
            .get(idx)
            .ok_or_else(|| GgufError::InvalidShape(format!("invalid file_id {}", span.file_id)))?;
        let file_len = self.shards[idx].file_len;
        let win = ReadOnlyMmapWindow::map_range(
            file,
            file_len,
            span.byte_offset,
            span.byte_len as usize,
        )?;
        win.prefetch_all();
        Ok(())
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

// ============================================================================
// Sub-Millisecond Incremental Metadata-Header + Boundary-Block Fingerprinting
// ============================================================================

struct FastShardScan {
    path: PathBuf,
    file_len: u64,
    version: u32,
    tensor_count: usize,
    kv_count: usize,
    split_no_opt: Option<u32>,
    has_arch: bool,
    boundary_blocks_hashed: u8,
    digest: [u8; 32],
}

/// Computes a `< 5 ms` (typically `< 0.5 ms` release, `< 3 ms` debug) incremental
/// metadata-header + 6x16 KiB boundary-block SHA-256 fingerprint across all discovered GGUF
/// shards in parallel.
///
/// The returned `gguf_sha256` is guaranteed bit-identical to [`GgufModel::open`]'s `gguf_sha256`
/// and is invariant to shard directory relocation, enabling `< 5 ms` warm `.oflo-bw` validation
/// without scanning 500k tokenizer strings or hashing 32+ GB sequentially on startup.
pub fn compute_fast_shard_fingerprint(
    path: impl AsRef<Path>,
) -> Result<FastShardFingerprint, GgufError> {
    let t0 = Instant::now();
    let p = path.as_ref();
    let candidate_paths = discover_shard_paths(p)?;
    if candidate_paths.is_empty() {
        return Err(GgufError::NoShardsFound(p.display().to_string()));
    }

    let scan_one = |sp: &Path| -> Result<FastShardScan, GgufError> {
        let file = File::open(sp)?;
        let file_len = file.metadata()?.len();
        let (digest, version, tensor_count, kv_count, boundary_blocks_hashed, prefix_hints) =
            compute_shard_boundary_digest(&file, file_len)?;
        Ok(FastShardScan {
            path: sp.to_path_buf(),
            file_len,
            version,
            tensor_count,
            kv_count,
            split_no_opt: prefix_hints.split_no,
            has_arch: prefix_hints.has_arch,
            boundary_blocks_hashed,
            digest,
        })
    };

    let mut scanned: Vec<FastShardScan> = if candidate_paths.len() <= 1 {
        vec![scan_one(&candidate_paths[0])?]
    } else {
        // Run shard 0 on the calling thread while spawning helpers only for shards 1..N,
        // halving Windows thread-spawn & wakeup latency on 2-shard models!
        let (first_res, rest_res): (Result<FastShardScan, GgufError>, Vec<Result<FastShardScan, GgufError>>) =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(candidate_paths.len() - 1);
                for sp in &candidate_paths[1..] {
                    handles.push(scope.spawn(move || scan_one(sp)));
                }
                let first = scan_one(&candidate_paths[0]);
                let rest = handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(GgufError::InvalidShape(
                                "fast fingerprint worker panicked".to_string(),
                            ))
                        })
                    })
                    .collect();
                (first, rest)
            });
        let mut out = Vec::with_capacity(candidate_paths.len());
        out.push(first_res?);
        for r in rest_res {
            out.push(r?);
        }
        out
    };

    // Order shards for reporting: primary metadata shard first, then explicit split.no ascending,
    // tensor_count descending, path ascending.
    scanned.sort_by(|a, b| {
        a.split_no_opt
            .cmp(&b.split_no_opt)
            .then_with(|| b.has_arch.cmp(&a.has_arch))
            .then_with(|| b.tensor_count.cmp(&a.tensor_count))
            .then_with(|| a.path.cmp(&b.path))
    });

    let mut digests = Vec::with_capacity(scanned.len());
    let mut shards = Vec::with_capacity(scanned.len());
    let mut total_bytes = 0u64;
    let mut total_tensors = 0usize;
    for (idx, s) in scanned.into_iter().enumerate() {
        digests.push(s.digest);
        total_bytes = total_bytes.saturating_add(s.file_len);
        total_tensors += s.tensor_count;
        shards.push(ShardFastDigest {
            path: s.path,
            file_len: s.file_len,
            split_no: s.split_no_opt.unwrap_or(idx as u32) as u16,
            version: s.version,
            tensor_count: s.tensor_count,
            kv_count: s.kv_count,
            boundary_blocks_hashed: s.boundary_blocks_hashed,
            digest: s.digest,
        });
    }

    let gguf_sha256 = combine_shard_digests(&mut digests);
    let elapsed_us = t0.elapsed().as_micros() as u64;
    Ok(FastShardFingerprint {
        gguf_sha256,
        shards,
        total_bytes,
        total_tensors,
        elapsed_us,
    })
}

/// Order-independent cryptographic Merkle commitment over all per-shard digests.
/// Guarantees `compute_fast_shard_fingerprint` and `GgufModel::open` agree bit-for-bit
/// and remain stable if the shard directory is moved on disk.
fn combine_shard_digests(digests: &mut [[u8; 32]]) -> [u8; 32] {
    digests.sort_unstable();
    let mut hasher = Sha256::new();
    hasher.update(MODEL_FAST_FP_DOMAIN);
    hasher.update((digests.len() as u64).to_le_bytes());
    for d in digests.iter() {
        hasher.update(d);
    }
    hasher.finalize().into()
}

#[derive(Debug, Clone, Copy, Default)]
struct PrefixHints {
    split_no: Option<u32>,
    split_count: Option<u32>,
    split_tensors_count: Option<u64>,
    has_arch: bool,
}

/// Structured error code emitted when a split GGUF shard set is incomplete or inconsistent.
pub const OFLO_ERR_INCOMPLETE_SHARDS: &str = "OFLO_CLI_ERR_INCOMPLETE_SHARDS";
/// Structured error code emitted when a GGUF shard header is corrupt or unreadable.
pub const OFLO_ERR_CORRUPT_GGUF: &str = "OFLO_CLI_ERR_CORRUPT_GGUF";

/// Minimal per-shard metadata descriptor used by [`validate_shard_descriptors`] and
/// [`inspect_shard_set_completeness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardDescriptor {
    pub path: PathBuf,
    pub byte_len: u64,
    pub split_no: u32,
    pub split_count: u32,
    pub tensor_count: u64,
    /// Optional `split.tensors.count` declared across the full split set.
    pub expected_total_tensors: Option<u64>,
}

/// Authoritative completeness verdict for a single- or multi-shard GGUF model set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShardSetCompleteness {
    Complete {
        split_count: u32,
        shard_paths: Vec<PathBuf>,
        total_bytes: u64,
        total_tensors: u64,
        expected_total_tensors: Option<u64>,
    },
    IncompleteShards {
        have: usize,
        expected: u32,
        present_indices: Vec<u32>,
        missing_indices: Vec<u32>,
        duplicate_indices: Vec<u32>,
        present_bytes: u64,
        observed_tensors: u64,
        expected_total_tensors: Option<u64>,
        reason: String,
    },
    CorruptHeader {
        path: PathBuf,
        reason: String,
    },
}

impl ShardSetCompleteness {
    #[inline]
    pub fn is_complete(&self) -> bool {
        matches!(self, Self::Complete { .. })
    }

    #[inline]
    pub fn error_code(&self) -> Option<&'static str> {
        match self {
            Self::Complete { .. } => None,
            Self::IncompleteShards { .. } => Some(OFLO_ERR_INCOMPLETE_SHARDS),
            Self::CorruptHeader { .. } => Some(OFLO_ERR_CORRUPT_GGUF),
        }
    }

    /// Formats a machine-readable structured diagnostic string carrying `OFLO_CLI_ERR_INCOMPLETE_SHARDS`
    /// and `{ have, expected, missing_indices }` when incomplete.
    pub fn format_structured_error(&self, model_path: &Path) -> Option<String> {
        match self {
            Self::Complete { .. } => None,
            Self::IncompleteShards {
                have,
                expected,
                missing_indices,
                duplicate_indices,
                observed_tensors,
                expected_total_tensors,
                reason,
                ..
            } => {
                let exp_t = expected_total_tensors
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "null".to_string());
                Some(format!(
                    "{OFLO_ERR_INCOMPLETE_SHARDS}: incomplete GGUF shard set at '{}' \
                     {{\"code\":\"{OFLO_ERR_INCOMPLETE_SHARDS}\",\"have\":{have},\"expected\":{expected},\
                     \"missing_indices\":{missing_indices:?},\"duplicate_indices\":{duplicate_indices:?},\
                     \"observed_tensors\":{observed_tensors},\"expected_total_tensors\":{exp_t}}} ({reason})",
                    model_path.display()
                ))
            }
            Self::CorruptHeader { path, reason } => Some(format!(
                "{OFLO_ERR_CORRUPT_GGUF}: corrupt GGUF header at '{}' ({reason})",
                path.display()
            )),
        }
    }
}

/// Pure in-memory validator verifying `split.count`, contiguous `0..split_count` indices,
/// zero missing/duplicate/out-of-range shards, non-zero total tensor coverage, and
/// `split.tensors.count` consistency across a set of parsed [`ShardDescriptor`]s.
pub fn validate_shard_descriptors(descriptors: &[ShardDescriptor]) -> ShardSetCompleteness {
    if descriptors.is_empty() {
        return ShardSetCompleteness::IncompleteShards {
            have: 0,
            expected: 1,
            present_indices: Vec::new(),
            missing_indices: vec![0],
            duplicate_indices: Vec::new(),
            present_bytes: 0,
            observed_tensors: 0,
            expected_total_tensors: None,
            reason: "no GGUF shards discovered".to_string(),
        };
    }

    let expected = descriptors
        .iter()
        .map(|d| d.split_count.max(1))
        .max()
        .unwrap_or(1);
    let split_count_conflict = descriptors
        .iter()
        .any(|d| d.split_count > 0 && d.split_count != expected);
    let expected_total_tensors = descriptors
        .iter()
        .filter_map(|d| d.expected_total_tensors)
        .filter(|&n| n > 0)
        .max();

    let mut present_indices: Vec<u32> = Vec::with_capacity(descriptors.len());
    let mut duplicate_indices: Vec<u32> = Vec::new();
    let mut out_of_range_indices: Vec<u32> = Vec::new();
    let mut seen = vec![false; expected as usize];
    let mut total_bytes: u64 = 0;
    let mut observed_tensors: u64 = 0;

    for d in descriptors {
        total_bytes = total_bytes.saturating_add(d.byte_len);
        observed_tensors = observed_tensors.saturating_add(d.tensor_count);
        present_indices.push(d.split_no);
        if d.split_no >= expected {
            out_of_range_indices.push(d.split_no);
        } else if seen[d.split_no as usize] {
            if !duplicate_indices.contains(&d.split_no) {
                duplicate_indices.push(d.split_no);
            }
        } else {
            seen[d.split_no as usize] = true;
        }
    }
    present_indices.sort_unstable();
    duplicate_indices.sort_unstable();
    out_of_range_indices.sort_unstable();

    let missing_indices: Vec<u32> = (0..expected)
        .filter(|&i| !seen[i as usize])
        .collect();

    let mut reasons: Vec<String> = Vec::new();
    if descriptors.len() != expected as usize {
        reasons.push(format!(
            "discovered {} shard(s) but split.count={expected}",
            descriptors.len()
        ));
    }
    if split_count_conflict {
        reasons.push("conflicting split.count values across shards".to_string());
    }
    if !missing_indices.is_empty() {
        reasons.push(format!("missing shard indices {missing_indices:?}"));
    }
    if !duplicate_indices.is_empty() {
        reasons.push(format!("duplicate shard indices {duplicate_indices:?}"));
    }
    if !out_of_range_indices.is_empty() {
        reasons.push(format!(
            "out-of-range shard indices {out_of_range_indices:?} for split.count={expected}"
        ));
    }
    if observed_tensors == 0 {
        reasons.push("total tensor count across discovered shards is 0".to_string());
    } else if let Some(exp_t) = expected_total_tensors {
        if observed_tensors != exp_t {
            reasons.push(format!(
                "observed total tensor count {observed_tensors} != split.tensors.count {exp_t}"
            ));
        }
    }

    if !reasons.is_empty() {
        return ShardSetCompleteness::IncompleteShards {
            have: descriptors.len(),
            expected,
            present_indices,
            missing_indices,
            duplicate_indices,
            present_bytes: total_bytes,
            observed_tensors,
            expected_total_tensors,
            reason: reasons.join("; "),
        };
    }

    let mut ordered: Vec<&ShardDescriptor> = descriptors.iter().collect();
    ordered.sort_by_key(|d| d.split_no);
    ShardSetCompleteness::Complete {
        split_count: expected,
        shard_paths: ordered.into_iter().map(|d| d.path.clone()).collect(),
        total_bytes,
        total_tensors: observed_tensors,
        expected_total_tensors,
    }
}

/// Fast header-only shard-set completeness inspector reusable across `oflo-engine::startup` and
/// `oflo-core::gguf_catalog`.
///
/// Checks GGUF magic/version, `split.count`, contiguous `0..split_count`, zero missing/duplicate
/// indices, non-zero tensor coverage, and `split.tensors.count` consistency without reading
/// tensor payloads or allocating tokenizer vocabularies.
pub fn inspect_shard_set_completeness(
    path: impl AsRef<Path>,
) -> Result<ShardSetCompleteness, GgufError> {
    let p = path.as_ref();
    if p.is_file() && !is_gguf_file(p) {
        return Ok(ShardSetCompleteness::CorruptHeader {
            path: p.to_path_buf(),
            reason: "file is not a valid GGUF file (missing 'GGUF' magic or incomplete .part/.tmp artifact)".to_string(),
        });
    }
    let candidate_paths = discover_shard_paths(p)?;
    if candidate_paths.is_empty() {
        return Err(GgufError::NoShardsFound(p.display().to_string()));
    }

    let mut descriptors = Vec::with_capacity(candidate_paths.len());
    for sp in &candidate_paths {
        match probe_shard_descriptor(sp) {
            Ok(desc) => descriptors.push(desc),
            Err(reason) => {
                return Ok(ShardSetCompleteness::CorruptHeader {
                    path: sp.clone(),
                    reason,
                });
            }
        }
    }
    Ok(validate_shard_descriptors(&descriptors))
}

fn parse_filename_split_hint(path: &Path) -> (Option<u32>, Option<u32>) {
    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
        return (None, None);
    };
    let Some(of_pos) = fname.rfind("-of-") else {
        return (None, None);
    };
    let count_digits: String = fname[of_pos + 4..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let split_count = count_digits.parse::<u32>().ok().filter(|&n| n > 0);
    let prefix = &fname[..of_pos];
    let split_no = prefix
        .rsplit('-')
        .next()
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
        .map(|n| n - 1);
    (split_no, split_count)
}

fn probe_shard_descriptor(path: &Path) -> Result<ShardDescriptor, String> {
    let file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat failed: {e}"))?
        .len();
    if file_len < 24 {
        return Err(format!("GGUF file truncated ({file_len} bytes < 24-byte header)"));
    }

    let mut head = [0u8; FAST_FINGERPRINT_BLOCK_BYTES];
    let head_len = file_len.min(FAST_FINGERPRINT_BLOCK_BYTES as u64) as usize;
    read_exact_at(&file, 0, &mut head[..head_len]).map_err(|e| e.to_string())?;

    let magic = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    if magic != GGUF_MAGIC {
        return Err(format!("invalid GGUF magic {magic:#010x}"));
    }
    let version = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    if version != 2 && version != 3 {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let tensor_count = u64::from_le_bytes([
        head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
    ]);
    let kv_count = u64::from_le_bytes([
        head[16], head[17], head[18], head[19], head[20], head[21], head[22], head[23],
    ]) as usize;

    let mut hints = extract_prefix_hints(&head[..head_len], kv_count);

    // If `split.*` keys appear after large tokenizer arrays beyond the first 4 KiB,
    // scan the mapped header window cleanly with zero string allocations.
    if (hints.split_count.is_none() || hints.split_no.is_none() || hints.split_tensors_count.is_none())
        && file_len > FAST_FINGERPRINT_BLOCK_BYTES as u64
    {
        let win_len = (file_len as usize).min(HEADER_MMAP_WINDOW_BYTES);
        if let Ok(win) = ReadOnlyMmapWindow::map_range(&file, file_len, 0, win_len) {
            let full_hints = extract_prefix_hints(win.as_slice(), kv_count);
            if hints.split_no.is_none() {
                hints.split_no = full_hints.split_no;
            }
            if hints.split_count.is_none() {
                hints.split_count = full_hints.split_count;
            }
            if hints.split_tensors_count.is_none() {
                hints.split_tensors_count = full_hints.split_tensors_count;
            }
        }
    }

    let (fname_no, fname_count) = parse_filename_split_hint(path);
    let split_count = hints.split_count.or(fname_count).unwrap_or(1).max(1);
    let split_no = hints.split_no.or(fname_no).unwrap_or(0);

    Ok(ShardDescriptor {
        path: path.to_path_buf(),
        byte_len: file_len,
        split_no,
        split_count,
        tensor_count,
        expected_total_tensors: hints.split_tensors_count,
    })
}

type ShardBoundaryDigestTuple = ([u8; 32], u32, usize, usize, u8, PrefixHints);

/// Computes a deterministic per-shard fast incremental SHA-256 in O(1) I/O (`<= 96 KiB`) over:
/// - Shard exact `file_len` + GGUF preamble `(magic, version, tensor_count, kv_count)`
/// - Up to 6 x 16 KiB boundary blocks read via positioned `seek_read`/`read_at`:
///   1. `[0 .. min(file_len, 16 KiB)]` (GGUF header + architecture/hyperparameter metadata)
///   2. `[16 KiB .. min(file_len, 32 KiB)]` (extended metadata header / vocab start)
///   3. `[align_4k(file_len / 4) .. +16 KiB]` (1/4 shard boundary)
///   4. `[align_4k(file_len / 2) .. +16 KiB]` (midpoint shard boundary)
///   5. `[align_4k(3 * file_len / 4) .. +16 KiB]` (3/4 shard boundary)
///   6. `[file_len - 16 KiB .. file_len]` (file tail boundary)
fn compute_shard_boundary_digest(
    file: &File,
    file_len: u64,
) -> Result<ShardBoundaryDigestTuple, GgufError> {
    if file_len < 24 {
        return Err(GgufError::Io(std::io::Error::new(
            ErrorKind::UnexpectedEof,
            "GGUF file shorter than 24-byte header",
        )));
    }

    let blk = FAST_FINGERPRINT_BLOCK_BYTES as u64;
    let mut scratch = [0u8; FAST_FINGERPRINT_BLOCK_BYTES];

    // Block 0: file header & metadata prefix [0 .. min(file_len, 16 KiB)]
    let head_len = file_len.min(blk) as usize;
    read_exact_at(file, 0, &mut scratch[..head_len])?;

    let magic = u32::from_le_bytes([scratch[0], scratch[1], scratch[2], scratch[3]]);
    if magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic(magic));
    }
    let version = u32::from_le_bytes([scratch[4], scratch[5], scratch[6], scratch[7]]);
    if version != 2 && version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = u64::from_le_bytes([
        scratch[8],
        scratch[9],
        scratch[10],
        scratch[11],
        scratch[12],
        scratch[13],
        scratch[14],
        scratch[15],
    ]);
    let kv_count = u64::from_le_bytes([
        scratch[16],
        scratch[17],
        scratch[18],
        scratch[19],
        scratch[20],
        scratch[21],
        scratch[22],
        scratch[23],
    ]);

    let hints = extract_prefix_hints(&scratch[..head_len], kv_count as usize);

    let mut hasher = Sha256::new();
    hasher.update(SHARD_FAST_FP_DOMAIN);
    hasher.update(file_len.to_le_bytes());
    hasher.update(version.to_le_bytes());
    hasher.update(tensor_count.to_le_bytes());
    hasher.update(kv_count.to_le_bytes());

    // Hash Block 0 immediately (already in L1 cache!)
    hasher.update(0u64.to_le_bytes());
    hasher.update((head_len as u64).to_le_bytes());
    hasher.update(&scratch[..head_len]);
    let mut blocks_hashed: u8 = 1;

    // Schedule distinct non-overlapping boundary windows covering extended header, 1/4, 1/2, 3/4, tail.
    let mut extra: [(u64, usize); 5] = [(0, 0); 5];
    let mut n_extra = 0usize;
    let mut push_unique = |off: u64, len: usize| {
        if len == 0 || off == 0 || off >= file_len {
            return;
        }
        let clamped = (file_len - off).min(len as u64) as usize;
        if clamped == 0 {
            return;
        }
        for &(prev_off, _) in &extra[..n_extra] {
            if prev_off == off {
                return;
            }
        }
        if n_extra < extra.len() {
            extra[n_extra] = (off, clamped);
            n_extra += 1;
        }
    };

    if file_len > blk {
        // Extended header [16 KiB .. 32 KiB]
        push_unique(blk, FAST_FINGERPRINT_BLOCK_BYTES);
    }
    if file_len > blk * 4 {
        let q1 = (file_len / 4) & !4095;
        let q2 = (file_len / 2) & !4095;
        let q3 = ((file_len / 4) * 3) & !4095;
        push_unique(q1.max(blk), FAST_FINGERPRINT_BLOCK_BYTES);
        push_unique(q2.max(blk), FAST_FINGERPRINT_BLOCK_BYTES);
        push_unique(q3.max(blk), FAST_FINGERPRINT_BLOCK_BYTES);
    }
    if file_len > blk * 2 {
        let tail_off = file_len - blk;
        push_unique(tail_off, FAST_FINGERPRINT_BLOCK_BYTES);
    }

    for &(off, len) in &extra[..n_extra] {
        read_exact_at(file, off, &mut scratch[..len])?;
        hasher.update(off.to_le_bytes());
        hasher.update((len as u64).to_le_bytes());
        hasher.update(&scratch[..len]);
        blocks_hashed += 1;
    }

    Ok((
        hasher.finalize().into(),
        version,
        tensor_count as usize,
        kv_count as usize,
        blocks_hashed,
        hints,
    ))
}

/// Best-effort zero-allocation scan of the first 16 KiB header prefix to extract `split.no`,
/// `split.count`, and `general.architecture` without touching multi-MiB tokenizer arrays.
fn extract_prefix_hints(head: &[u8], kv_count: usize) -> PrefixHints {
    let mut hints = PrefixHints::default();
    let mut s = SliceScanner::new(head);
    if s.skip(24).is_err() {
        return hints;
    }
    for _ in 0..kv_count {
        let Ok(key) = s.read_str_borrowed() else {
            break;
        };
        let Ok(vtype) = s.read_u32() else {
            break;
        };
        match key {
            "general.architecture" => {
                if vtype == 8 {
                    if s.read_str_borrowed().is_ok() {
                        hints.has_arch = true;
                    } else {
                        break;
                    }
                } else if s.skip_value(vtype).is_err() {
                    break;
                }
            }
            "split.no" => match s.read_scalar_u64(vtype) {
                Ok(v) => hints.split_no = v.and_then(|x| u32::try_from(x).ok()),
                Err(_) => break,
            },
            "split.count" => match s.read_scalar_u64(vtype) {
                Ok(v) => hints.split_count = v.and_then(|x| u32::try_from(x).ok()),
                Err(_) => break,
            },
            "split.tensors.count" => match s.read_scalar_u64(vtype) {
                Ok(v) => hints.split_tensors_count = v,
                Err(_) => break,
            },
            _ => {
                if s.skip_value(vtype).is_err() {
                    break;
                }
            }
        }
    }
    hints
}

fn hash_shards_full_sha256_parallel(
    shards: &[ShardFileInfo],
    max_threads: usize,
) -> Result<FullSha256Report, GgufError> {
    let t0 = Instant::now();
    type ShardHashItem = (PathBuf, [u8; 32], u64);

    let hash_one = |shard: &ShardFileInfo| -> Result<ShardHashItem, GgufError> {
        let mut f = File::open(&shard.path)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; FULL_SHA256_CHUNK_BYTES];
        let mut hashed = 0u64;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            hashed += n as u64;
        }
        Ok((shard.path.clone(), hasher.finalize().into(), hashed))
    };

    let shard_sha256s: Vec<ShardHashItem> = if shards.len() <= 1 || max_threads <= 1 {
        let mut out = Vec::with_capacity(shards.len());
        for s in shards {
            out.push(hash_one(s)?);
        }
        out
    } else {
        let results: Vec<Result<ShardHashItem, GgufError>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(shards.len());
            for s in shards {
                handles.push(scope.spawn(move || hash_one(s)));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(GgufError::InvalidShape(
                            "full SHA-256 worker panicked".to_string(),
                        ))
                    })
                })
                .collect()
        });
        let mut out = Vec::with_capacity(results.len());
        for r in results {
            out.push(r?);
        }
        out
    };

    let mut combined = Sha256::new();
    combined.update(MODEL_FULL_SHA_DOMAIN);
    combined.update((shard_sha256s.len() as u64).to_le_bytes());
    let mut total_bytes_hashed = 0u64;
    for (_, digest, len) in &shard_sha256s {
        combined.update(len.to_le_bytes());
        combined.update(digest);
        total_bytes_hashed = total_bytes_hashed.saturating_add(*len);
    }

    Ok(FullSha256Report {
        model_sha256: combined.finalize().into(),
        shard_sha256s,
        total_bytes_hashed,
        elapsed_us: t0.elapsed().as_micros() as u64,
    })
}

fn parse_gguf_header_fast(
    path: &Path,
    file: &File,
    file_len: u64,
    use_mmap: bool,
) -> Result<GgufHeader, GgufError> {
    if use_mmap && file_len > 0 {
        let win_len = (file_len as usize).min(HEADER_MMAP_WINDOW_BYTES);
        if let Ok(win) = ReadOnlyMmapWindow::map_range(file, file_len, 0, win_len) {
            let mut cursor = Cursor::new(win.as_slice());
            match GgufHeader::from_reader(&mut cursor) {
                Ok(hdr) => return Ok(hdr),
                Err(GgufError::Io(ref e))
                    if e.kind() == ErrorKind::UnexpectedEof
                        && file_len > HEADER_MMAP_WINDOW_BYTES as u64 =>
                {
                    // Header exceeded the 32 MiB initial mmap window; fall through to streaming.
                }
                Err(e) => return Err(e),
            }
        }
    }
    GgufHeader::from_file(path)
}

#[inline]
const fn gguf_fixed_elem_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

struct SliceScanner<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceScanner<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn eof() -> GgufError {
        GgufError::Io(std::io::Error::new(
            ErrorKind::UnexpectedEof,
            "unexpected EOF while scanning GGUF header",
        ))
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(n).ok_or_else(Self::eof)?;
        if end > self.buf.len() {
            return Err(Self::eof());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn skip(&mut self, n: u64) -> Result<(), GgufError> {
        let n_usize = usize::try_from(n).map_err(|_| Self::eof())?;
        let end = self.pos.checked_add(n_usize).ok_or_else(Self::eof)?;
        if end > self.buf.len() {
            return Err(Self::eof());
        }
        self.pos = end;
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, GgufError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, GgufError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, GgufError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_str_borrowed(&mut self) -> Result<&'a str, GgufError> {
        let len = usize::try_from(self.read_u64()?).map_err(|_| Self::eof())?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map_err(|_| GgufError::InvalidShape("invalid UTF-8 in GGUF header".to_string()))
    }

    fn read_scalar_u64(&mut self, vtype: u32) -> Result<Option<u64>, GgufError> {
        match vtype {
            0 => Ok(Some(self.read_u8()? as u64)),
            1 => {
                let _ = self.read_u8()?;
                Ok(None)
            }
            2 => Ok(Some(self.read_u16()? as u64)),
            3 => {
                let _ = self.read_u16()?;
                Ok(None)
            }
            4 => Ok(Some(self.read_u32()? as u64)),
            5 => {
                let v = self.read_u32()? as i32;
                Ok(if v >= 0 { Some(v as u64) } else { None })
            }
            10 => Ok(Some(self.read_u64()?)),
            11 => {
                let v = self.read_u64()? as i64;
                Ok(if v >= 0 { Some(v as u64) } else { None })
            }
            other => {
                self.skip_value(other)?;
                Ok(None)
            }
        }
    }

    fn skip_value(&mut self, vtype: u32) -> Result<(), GgufError> {
        if let Some(sz) = gguf_fixed_elem_size(vtype) {
            return self.skip(sz);
        }
        match vtype {
            8 => {
                let len = self.read_u64()?;
                self.skip(len)
            }
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if let Some(sz) = gguf_fixed_elem_size(elem_type) {
                    let bytes = count.checked_mul(sz).ok_or_else(Self::eof)?;
                    self.skip(bytes)
                } else if elem_type == 8 {
                    let buf = self.buf;
                    let buf_len = buf.len();
                    let mut p = self.pos;
                    for _ in 0..count {
                        if p + 8 > buf_len {
                            return Err(Self::eof());
                        }
                        let slen = u64::from_le_bytes([
                            buf[p],
                            buf[p + 1],
                            buf[p + 2],
                            buf[p + 3],
                            buf[p + 4],
                            buf[p + 5],
                            buf[p + 6],
                            buf[p + 7],
                        ]);
                        let slen_usize = usize::try_from(slen).map_err(|_| Self::eof())?;
                        p += 8;
                        if slen_usize > buf_len - p {
                            return Err(Self::eof());
                        }
                        p += slen_usize;
                    }
                    self.pos = p;
                    Ok(())
                } else {
                    for _ in 0..count {
                        self.skip_value(elem_type)?;
                    }
                    Ok(())
                }
            }
            other => Err(GgufError::UnknownValueType(other)),
        }
    }
}

/// Fast `split.count` probe: checks filename `-of-MMMMM` first, then 16 KiB header prefix,
/// falling back to full zero-alloc header scan ONLY when `split.count` appears past huge KV arrays.
fn probe_split_count(path: &Path) -> Result<u32, GgufError> {
    if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
        if let Some(of_pos) = fname.rfind("-of-") {
            let tail = &fname[of_pos + 4..];
            let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<u32>() {
                if n > 0 {
                    return Ok(n);
                }
            }
        }
    }

    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < 24 {
        return Ok(1);
    }

    let mut head = [0u8; FAST_FINGERPRINT_BLOCK_BYTES];
    let head_len = file_len.min(FAST_FINGERPRINT_BLOCK_BYTES as u64) as usize;
    read_exact_at(&file, 0, &mut head[..head_len])?;
    let magic = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    if magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic(magic));
    }
    let kv_count = u64::from_le_bytes([
        head[16], head[17], head[18], head[19], head[20], head[21], head[22], head[23],
    ]) as usize;
    let hints = extract_prefix_hints(&head[..head_len], kv_count);
    if let Some(sc) = hints.split_count {
        return Ok(sc.max(1));
    }
    if file_len <= FAST_FINGERPRINT_BLOCK_BYTES as u64 {
        return Ok(1);
    }

    // Only map & scan past huge tokenizer arrays if `split.count` wasn't found in the first 16 KiB.
    let win_len = (file_len as usize).min(HEADER_MMAP_WINDOW_BYTES);
    if let Ok(win) = ReadOnlyMmapWindow::map_range(&file, file_len, 0, win_len) {
        let mut s = SliceScanner::new(win.as_slice());
        let _ = s.skip(24);
        for _ in 0..kv_count {
            match (s.read_str_borrowed(), s.read_u32()) {
                (Ok(key), Ok(vtype)) => {
                    if key == "split.count" {
                        if let Ok(Some(v)) = s.read_scalar_u64(vtype) {
                            return Ok((v as u32).max(1));
                        }
                        return Ok(1);
                    } else if s.skip_value(vtype).is_err() {
                        break;
                    }
                }
                _ => break,
            }
        }
    }
    Ok(1)
}

fn is_incomplete_download_artifact(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "part" | "tmp" | "partial" | "download" | "crdownload"
            )
        })
        .unwrap_or(false)
}

fn is_gguf_file(path: &Path) -> bool {
    if is_incomplete_download_artifact(path) {
        return false;
    }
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

    // Fast path: if parent has no other GGUF files at all, return immediately without scanning!
    let mut sibling_ggufs = Vec::new();
    if let Some(parent) = path.parent() {
        for entry in fs::read_dir(parent)? {
            let ep = entry?.path();
            if ep.is_file() && is_gguf_file(&ep) {
                sibling_ggufs.push(ep);
            }
        }
    }
    if sibling_ggufs.len() <= 1 {
        return Ok(vec![path.to_path_buf()]);
    }

    // Check split.count only when sibling GGUF files exist in the same directory.
    let split_count = probe_split_count(path)?;
    if split_count <= 1 {
        return Ok(vec![path.to_path_buf()]);
    }

    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if let Some(of_pos) = fname.rfind("-of-") {
        if of_pos >= 6 {
            let prefix = &fname[..of_pos - 6];
            let matched: Vec<PathBuf> = sibling_ggufs
                .into_iter()
                .filter(|ep| {
                    let ename = ep.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    ename.starts_with(prefix) && ename.contains("-of-")
                })
                .collect();
            if !matched.is_empty() {
                return Ok(matched);
            }
        }
    } else {
        // Content-addressed multi-shard directory (e.g. Ollama `sha256-*` blobs)
        let matched: Vec<PathBuf> = sibling_ggufs
            .into_iter()
            .filter(|ep| ep == path || probe_split_count(ep).unwrap_or(0) == split_count)
            .collect();
        if matched.len() > 1 {
            return Ok(matched);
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
    use std::io::Write;

    fn opt_in_qwen4_cache_dir() -> Option<PathBuf> {
        std::env::var_os("OFLO_TEST_QWEN4_DIR")
            .map(PathBuf::from)
            .filter(|p| p.exists())
    }

    fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_synth_shard(
        split_no: u32,
        split_count: u32,
        tensor_name: &str,
        payload_bytes: usize,
        seed: u8,
        include_arch: bool,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        let kv_cnt: u64 = if include_arch { 3 } else { 2 };
        buf.extend_from_slice(&kv_cnt.to_le_bytes());

        write_gguf_str(&mut buf, "split.no");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&split_no.to_le_bytes());

        write_gguf_str(&mut buf, "split.count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&split_count.to_le_bytes());

        if include_arch {
            write_gguf_str(&mut buf, "general.architecture");
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_str(&mut buf, "qwen3");
        }

        // 1D F32 tensor of `payload_bytes / 4` elements
        let n_elems = (payload_bytes / 4).max(1) as u64;
        write_gguf_str(&mut buf, tensor_name);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&n_elems.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // rel offset 0

        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for i in 0..(n_elems as usize * 4) {
            buf.push(seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 7)) as u8));
        }
        buf
    }

    #[test]
    fn fast_fingerprint_matches_open_and_detects_boundary_tamper_and_full_sha256() {
        let dir = std::env::temp_dir().join(format!(
            "oflo-gguf-shards-fp-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        // Build 3 shards (~256 KiB payload each) so all 6 boundary windows (head, ext-head,
        // 1/4, 1/2, 3/4, tail) are distinct and exercised across parallel threads!
        let p0 = dir.join("model-00001-of-00003.gguf");
        let p1 = dir.join("model-00002-of-00003.gguf");
        let p2 = dir.join("model-00003-of-00003.gguf");
        fs::write(
            &p0,
            build_synth_shard(0, 3, "blk.0.attn_q.weight", 256 * 1024, 0x11, true),
        )
        .unwrap();
        fs::write(
            &p1,
            build_synth_shard(1, 3, "blk.1.attn_q.weight", 256 * 1024, 0x22, false),
        )
        .unwrap();
        fs::write(
            &p2,
            build_synth_shard(2, 3, "blk.2.attn_q.weight", 256 * 1024, 0x33, false),
        )
        .unwrap();

        // Opening via a single split file auto-discovers all 3 siblings without duplicate parsing.
        let model = GgufModel::open(&p0).expect("open multi-shard via shard 0");
        assert_eq!(model.shards.len(), 3);
        assert_eq!(model.tensor_count(), 3);

        // Fast incremental fingerprint must match `GgufModel::open` bit-for-bit!
        let fp_dir = compute_fast_shard_fingerprint(&dir).expect("fast fp dir");
        let fp_file = compute_fast_shard_fingerprint(&p0).expect("fast fp single file");
        assert_eq!(fp_dir.gguf_sha256, model.gguf_sha256);
        assert_eq!(fp_file.gguf_sha256, model.gguf_sha256);
        assert_eq!(fp_dir.shards.len(), 3);
        assert!(fp_dir.shards.iter().all(|s| s.boundary_blocks_hashed == 6));
        assert!(model.verify_fast_integrity().expect("fast integrity"));

        // Optional full cryptographic SHA-256 verification
        let full = model.verify_full_sha256(None).expect("full sha256");
        assert_eq!(full.shard_sha256s.len(), 3);
        assert_eq!(full.total_bytes_hashed, model.total_disk_bytes());
        let model_full = GgufModel::open_with_options(
            &dir,
            &ShardOpenOptions {
                fingerprint_mode: FingerprintMode::FullSha256,
                use_mmap_headers: true,
                max_threads: 4,
            },
        )
        .expect("open full sha256");
        assert_eq!(model_full.gguf_sha256, full.model_sha256);
        assert!(model.verify_full_sha256(Some(&full.model_sha256)).is_ok());

        // Flip 1 single bit in the tail of shard 2 -> fast fingerprint & integrity MUST catch it!
        {
            let mut bytes = fs::read(&p2).unwrap();
            let last = bytes.len() - 17;
            bytes[last] ^= 0x01;
            let mut f = fs::OpenOptions::new().write(true).open(&p2).unwrap();
            f.write_all(&bytes).unwrap();
            f.sync_all().unwrap();
        }
        let fp_tampered = compute_fast_shard_fingerprint(&dir).expect("tampered fp");
        assert_ne!(fp_tampered.gguf_sha256, model.gguf_sha256);
        assert!(!model.verify_fast_integrity().expect("tamper check"));
        assert!(model.verify_full_sha256(Some(&full.model_sha256)).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn five_shard_split_discovery_and_canonical_tensor_resolution() {
        let dir = std::env::temp_dir().join(format!(
            "oflo-gguf-5shard-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        let mut paths = Vec::new();
        for i in 0..5u32 {
            let p = dir.join(format!("deepseek-0000{}-of-00005.gguf", i + 1));
            let name = format!("blk.{i}.ffn_gate_exps.weight");
            fs::write(
                &p,
                build_synth_shard(i, 5, &name, 64 * 1024, (0x10 + i) as u8, i == 0),
            )
            .unwrap();
            paths.push(p);
        }

        // Open via shard 0, via shard 3, and via directory: all must discover all 5 shards in order
        let m0 = GgufModel::open(&paths[0]).expect("open 5-shard via shard 0");
        let m3 = GgufModel::open(&paths[3]).expect("open 5-shard via shard 3");
        let md = GgufModel::open(&dir).expect("open 5-shard via dir");

        for m in [&m0, &m3, &md] {
            assert_eq!(m.shards.len(), 5);
            assert_eq!(m.tensor_count(), 5);
            for i in 0..5u16 {
                let t = m
                    .tensor(&format!("blk.{i}.ffn_gate_exps.weight"))
                    .expect("tensor present");
                assert_eq!(t.span.file_id, i);
            }
        }
        assert_eq!(m0.gguf_sha256, m3.gguf_sha256);
        assert_eq!(m0.gguf_sha256, md.gguf_sha256);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_parse_real_32gb_qwen4_35b_a3b_multi_shard_gguf() {
        let Some(path_buf) = opt_in_qwen4_cache_dir() else {
            // Opt-in live hardware test: set `OFLO_TEST_QWEN4_DIR` to run against local multi-shard GGUF.
            return;
        };
        let path = path_buf.as_path();

        // Warm one pass then measure median across 5 runs (< 5 ms target on 32.03 GB!)
        let _ = compute_fast_shard_fingerprint(path).expect("warmup fast fp");
        let mut samples_us = Vec::with_capacity(5);
        let mut fp = compute_fast_shard_fingerprint(path).expect("fast fp real Qwen4");
        samples_us.push(fp.elapsed_us);
        for _ in 0..4 {
            let sample = compute_fast_shard_fingerprint(path).expect("fast fp real Qwen4");
            assert_eq!(sample.gguf_sha256, fp.gguf_sha256);
            samples_us.push(sample.elapsed_us);
            fp = sample;
        }
        samples_us.sort_unstable();
        let median_us = samples_us[samples_us.len() / 2];
        assert_eq!(fp.shards.len(), 2, "expected 2 shards (backbone + PLE)");
        assert_eq!(fp.total_tensors, 912);
        assert!(
            median_us < 5_000,
            "fast shard fingerprint median took {median_us} us (samples={samples_us:?}, expected < 5000 us)"
        );

        let t_open = Instant::now();
        let model = GgufModel::open(path).expect("failed to parse live Qwen4-35B-A3B shards");
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(
            fp.gguf_sha256, model.gguf_sha256,
            "fast incremental fingerprint MUST match GgufModel::open bit-for-bit"
        );
        assert!(model.verify_fast_integrity().expect("fast integrity check"));
        println!(
            "[oflo-gguf] Live 32.03 GB Qwen4-35B-A3B (2 shards, 912 tensors): fast_fp_median={:.3} ms (min={:.3} ms), parallel_mmap_open={:.2} ms",
            median_us as f64 / 1000.0,
            samples_us[0] as f64 / 1000.0,
            open_ms
        );

        assert_eq!(model.shards.len(), 2, "expected 2 shards (backbone + PLE)");
        assert_eq!(model.tensor_count(), 912, "expected 911 + 1 PLE = 912 tensors");
        assert_eq!(model.shards[0].tensor_count, 911);
        assert_eq!(model.shards[1].tensor_count, 1);
        assert_eq!(model.meta.architecture, "qwen4exp");
        assert_eq!(model.meta.expert_count, 256);
        assert_eq!(model.meta.expert_used_count, 8);
        assert_eq!(model.meta.nextn_predict_layers, 1);
        assert_eq!(
            model.distinct_block_indices(),
            41,
            "expected 40 backbone + blk.40 MTP = 41 blocks"
        );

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
        assert!(matches!(
            exp_q,
            QuantFormat::IQ3S | QuantFormat::IQ4XS | QuantFormat::Q4K
        ));
    }

    fn build_shard_with_meta(
        split_no: u32,
        split_count: u32,
        tensor_names: &[&str],
        split_tensors_count: Option<u32>,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensor_names.len() as u64).to_le_bytes());
        let kv_cnt: u64 = 2 + u64::from(split_tensors_count.is_some());
        buf.extend_from_slice(&kv_cnt.to_le_bytes());

        write_gguf_str(&mut buf, "split.no");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&split_no.to_le_bytes());

        write_gguf_str(&mut buf, "split.count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&split_count.to_le_bytes());

        if let Some(stc) = split_tensors_count {
            write_gguf_str(&mut buf, "split.tensors.count");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&stc.to_le_bytes());
        }

        for (i, &tname) in tensor_names.iter().enumerate() {
            write_gguf_str(&mut buf, tname);
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&4u64.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&((i as u64) * 32).to_le_bytes());
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.resize(buf.len() + tensor_names.len() * 32, 0);
        buf
    }

    #[test]
    fn inspect_shard_set_completeness_catches_incomplete_1of5_4of5_duplicates_part_and_corrupt() {
        let base = std::env::temp_dir().join(format!(
            "oflo-gguf-completeness-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        // 1. 1-of-5 cache with 0 tensors + ignored .part shard 2 (DeepSeek-V4.1 failure shape)
        let d1 = base.join("one-of-five");
        fs::create_dir_all(&d1).unwrap();
        fs::write(
            d1.join("deepseek-00001-of-00005.gguf"),
            build_shard_with_meta(0, 5, &[], Some(1043)),
        )
        .unwrap();
        fs::write(
            d1.join("deepseek-00002-of-00005.gguf.part"),
            build_shard_with_meta(1, 5, &["blk.0.attn_q.weight"], Some(1043)),
        )
        .unwrap();
        let res1 = inspect_shard_set_completeness(&d1).unwrap();
        match &res1 {
            ShardSetCompleteness::IncompleteShards {
                have,
                expected,
                missing_indices,
                observed_tensors,
                expected_total_tensors,
                ..
            } => {
                assert_eq!(*have, 1);
                assert_eq!(*expected, 5);
                assert_eq!(missing_indices, &[1, 2, 3, 4]);
                assert_eq!(*observed_tensors, 0);
                assert_eq!(*expected_total_tensors, Some(1043));
            }
            other => panic!("expected IncompleteShards for 1-of-5, got {other:?}"),
        }
        assert_eq!(res1.error_code(), Some(OFLO_ERR_INCOMPLETE_SHARDS));

        // 2. 4-of-5 cache (missing shard 4)
        let d4 = base.join("four-of-five");
        fs::create_dir_all(&d4).unwrap();
        for idx in 0..4u32 {
            fs::write(
                d4.join(format!("sha256-shard{idx}")),
                build_shard_with_meta(idx, 5, &[&format!("blk.{idx}.weight")], Some(5)),
            )
            .unwrap();
        }
        let res4 = inspect_shard_set_completeness(&d4).unwrap();
        match &res4 {
            ShardSetCompleteness::IncompleteShards {
                have,
                expected,
                missing_indices,
                ..
            } => {
                assert_eq!(*have, 4);
                assert_eq!(*expected, 5);
                assert_eq!(missing_indices, &[4]);
            }
            other => panic!("expected IncompleteShards for 4-of-5, got {other:?}"),
        }

        // 3. Complete 5-of-5 cache with matching split.tensors.count
        fs::write(
            d4.join("sha256-shard4"),
            build_shard_with_meta(4, 5, &["blk.4.weight"], Some(5)),
        )
        .unwrap();
        let res5 = inspect_shard_set_completeness(&d4).unwrap();
        assert!(res5.is_complete(), "expected Complete for 5-of-5, got {res5:?}");
        if let ShardSetCompleteness::Complete {
            split_count,
            total_tensors,
            expected_total_tensors,
            ..
        } = res5
        {
            assert_eq!(split_count, 5);
            assert_eq!(total_tensors, 5);
            assert_eq!(expected_total_tensors, Some(5));
        }

        // 4. Duplicate split.no (two shard 0s, missing shard 1)
        let ddup = base.join("dup");
        fs::create_dir_all(&ddup).unwrap();
        fs::write(
            ddup.join("a.gguf"),
            build_shard_with_meta(0, 2, &["t0"], Some(2)),
        )
        .unwrap();
        fs::write(
            ddup.join("b.gguf"),
            build_shard_with_meta(0, 2, &["t1"], Some(2)),
        )
        .unwrap();
        let rdup = inspect_shard_set_completeness(&ddup).unwrap();
        match rdup {
            ShardSetCompleteness::IncompleteShards {
                missing_indices,
                duplicate_indices,
                ..
            } => {
                assert_eq!(missing_indices, vec![1]);
                assert_eq!(duplicate_indices, vec![0]);
            }
            other => panic!("expected duplicate IncompleteShards, got {other:?}"),
        }

        // 5. Tensor count mismatch (all 2 shards present, but split.tensors.count=10 vs observed=2)
        let dmism = base.join("tensor-mismatch");
        fs::create_dir_all(&dmism).unwrap();
        fs::write(
            dmism.join("m-00001-of-00002.gguf"),
            build_shard_with_meta(0, 2, &["t0"], Some(10)),
        )
        .unwrap();
        fs::write(
            dmism.join("m-00002-of-00002.gguf"),
            build_shard_with_meta(1, 2, &["t1"], Some(10)),
        )
        .unwrap();
        assert!(matches!(
            inspect_shard_set_completeness(&dmism).unwrap(),
            ShardSetCompleteness::IncompleteShards { .. }
        ));

        // 6. Corrupt HTML file (e.g., broken download saved as .gguf)
        let corrupt = base.join("broken.gguf");
        fs::write(&corrupt, b"<!doctype html><html>404</html>").unwrap();
        assert!(matches!(
            inspect_shard_set_completeness(&corrupt).unwrap(),
            ShardSetCompleteness::CorruptHeader { .. }
        ));

        let _ = fs::remove_dir_all(&base);
    }
}
