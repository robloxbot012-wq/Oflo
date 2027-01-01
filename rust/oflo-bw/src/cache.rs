//! Content-addressed atomic `.oflo-bw` (`OFLOBW01`) cache manager.
//!
//! Features:
//! - **Parallel multi-core streaming `.oflo-bw` builder**: single persistent worker pool per build
//!   with lock-free work-stealing over row-tile tensor strips & MoE `[gate, up, down]` expert slabs,
//!   hardware SSE4.2 3-way interleaved Castagnoli CRC32C (+ GF(2) `crc32c_combine`), overlapped
//!   with a dedicated sequential buffered background disk writer (zero NTFS VDL zero-fill penalty,
//!   bounded streaming RAM).
//! - **Atomic crash-safe commits**: `.tmp.<pid>.<seq>` -> explicit Win32 `FlushFileBuffers` ->
//!   `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)` with RAII temp cleanup.
//! - **Fast `< 5 ms` incremental warm-restart validation**: header/bounds sanity check, hardware
//!   CRC32C directory verification, pre-sized `FxHashMap` indices, cached thread-safe file handle
//!   (`seek_read`/`read_at`), and per-entry incremental lazy payload CRC32C caching.
//! - **LRU disk cache eviction guard**: NTFS-safe `FILE_WRITE_ATTRIBUTES`/`SetFileTime` MRU touch,
//!   stale `.tmp.*` pruning, disk quota + free-space headroom enforcement, and in-use file safety.

use crate::format::{
    crc32c as scalar_crc32c, OfloBwDirectory, OfloBwExpertSlice, OfloBwHeader, OfloBwLookupEntry,
    OfloBwTensorEntry, TargetSmTrack, OFLO_BW_FLAG_EXPERT_SLAB_4K, OFLO_BW_FLAG_TILE128_SOA,
    OFLO_BW_FLAG_VERBATIM_LOOKUPS, OFLO_BW_HEADER_SECTOR_BYTES, OFLO_BW_MAGIC, OFLO_BW_VERSION,
};
use crate::repack_tile128::{
    pack_expert_slab_4k_into, repack_raw_gguf_to_tile128_into, OFLO_TILE_ROWS,
};
use crate::BwError;
use oflo_gguf::GgufModel;
use oflo_tensor::{
    align_up_4k, ExpertKey, QuantFormat, RepackLayout, TensorFileSpan, SECTOR_SIZE_4K,
};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// Default streaming buffered writer capacity (8 MiB for sequential NVMe bursts).
pub const DEFAULT_WRITE_BUFFER_BYTES: usize = 8 * 1024 * 1024;
/// Default bounded streaming pipeline queue depth between worker pool and writer thread.
pub const DEFAULT_STREAM_PIPELINE_DEPTH: usize = 32;
/// Hard safety cap on serialized directory size to prevent OOM on corrupt headers (256 MiB).
const MAX_DIRECTORY_BYTES: u64 = 256 * 1024 * 1024;
/// Target raw strip byte size (~1 MiB) when splitting large matrices across worker cores.
const TARGET_STRIP_BYTES: usize = 1024 * 1024;
/// Raw matrix size threshold above which a single tensor is split across row-tile strips.
const ROW_STRIP_PARALLEL_THRESHOLD_BYTES: usize = 512 * 1024;
/// Reflected Castagnoli CRC32C polynomial (`0x82F63B78`).
const CRC32C_POLY: u32 = 0x82F6_3B78;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Hardware-Accelerated Castagnoli CRC32C (SSE4.2 3-Way Interleaved + Combine)
// ============================================================================

#[inline]
fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut idx = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[idx];
        }
        vec >>= 1;
        idx += 1;
    }
    sum
}

#[inline]
fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
    for (n, slot) in square.iter_mut().enumerate() {
        *slot = gf2_matrix_times(mat, mat[n]);
    }
}

/// Combines two independent Castagnoli CRC32C checksums (`crc1 = crc32c(A)`,
/// `crc2 = crc32c(B)`, `len2 = B.len()`) into exact `crc32c(A || B)` in `O(log len2)`.
#[inline]
pub fn crc32c_combine(mut crc1: u32, crc2: u32, mut len2: usize) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    let mut odd = [0u32; 32];
    let mut even = [0u32; 32];
    odd[0] = CRC32C_POLY;
    let mut row = 1u32;
    for slot in odd.iter_mut().skip(1) {
        *slot = row;
        row <<= 1;
    }
    gf2_matrix_square(&mut even, &odd); // 2 zero bits
    gf2_matrix_square(&mut odd, &even); // 4 zero bits

    loop {
        gf2_matrix_square(&mut even, &odd);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&even, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
        gf2_matrix_square(&mut odd, &even);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&odd, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
    }
    crc1 ^ crc2
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
#[inline]
unsafe fn crc32c_sse42_single(mut crc: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let mut ptr = data.as_ptr();
    let mut rem = data.len();

    let misalign = (ptr as usize) & 7;
    if misalign != 0 {
        let prefix = (8 - misalign).min(rem);
        for _ in 0..prefix {
            crc = _mm_crc32_u8(crc, *ptr);
            ptr = ptr.add(1);
        }
        rem -= prefix;
    }

    let mut crc64 = crc as u64;
    while rem >= 32 {
        let w0 = std::ptr::read_unaligned(ptr as *const u64);
        let w1 = std::ptr::read_unaligned(ptr.add(8) as *const u64);
        let w2 = std::ptr::read_unaligned(ptr.add(16) as *const u64);
        let w3 = std::ptr::read_unaligned(ptr.add(24) as *const u64);
        crc64 = _mm_crc32_u64(crc64, w0);
        crc64 = _mm_crc32_u64(crc64, w1);
        crc64 = _mm_crc32_u64(crc64, w2);
        crc64 = _mm_crc32_u64(crc64, w3);
        ptr = ptr.add(32);
        rem -= 32;
    }
    while rem >= 8 {
        let w = std::ptr::read_unaligned(ptr as *const u64);
        crc64 = _mm_crc32_u64(crc64, w);
        ptr = ptr.add(8);
        rem -= 8;
    }

    crc = crc64 as u32;
    while rem > 0 {
        crc = _mm_crc32_u8(crc, *ptr);
        ptr = ptr.add(1);
        rem -= 1;
    }
    crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(data: &[u8]) -> u32 {
    use std::arch::x86_64::_mm_crc32_u64;
    const INTERLEAVE_MIN: usize = 3072;
    if data.len() < INTERLEAVE_MIN {
        return !crc32c_sse42_single(!0u32, data);
    }

    let stripe_qwords = (data.len() / 24).max(1);
    let stripe_bytes = stripe_qwords * 8;
    let p0 = data.as_ptr();
    let p1 = p0.add(stripe_bytes);
    let p2 = p1.add(stripe_bytes);

    let mut c0 = !0u64;
    let mut c1 = !0u64;
    let mut c2 = !0u64;

    let mut off = 0usize;
    while off < stripe_bytes {
        let w0 = std::ptr::read_unaligned(p0.add(off) as *const u64);
        let w1 = std::ptr::read_unaligned(p1.add(off) as *const u64);
        let w2 = std::ptr::read_unaligned(p2.add(off) as *const u64);
        c0 = _mm_crc32_u64(c0, w0);
        c1 = _mm_crc32_u64(c1, w1);
        c2 = _mm_crc32_u64(c2, w2);
        off += 8;
    }

    let combined01 = crc32c_combine(!(c0 as u32), !(c1 as u32), stripe_bytes);
    let combined012 = crc32c_combine(combined01, !(c2 as u32), stripe_bytes);

    let tail_start = stripe_bytes * 3;
    if tail_start < data.len() {
        !crc32c_sse42_single(!combined012, &data[tail_start..])
    } else {
        combined012
    }
}

/// Hardware-accelerated Castagnoli CRC32C (`0x82F63B78`), bit-identical to `format::crc32c`.
#[inline]
pub fn fast_crc32c(data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return unsafe { crc32c_sse42(data) };
        }
    }
    scalar_crc32c(data)
}

// ============================================================================
// Configuration, Telemetry & Validation / Eviction Reports
// ============================================================================

/// Configuration for content-addressed `.oflo-bw` cache artifacts.
#[derive(Debug, Clone)]
pub struct OfloBwCacheConfig {
    pub cache_dir: PathBuf,
    pub target_track: TargetSmTrack,
    pub num_threads: usize,
    pub verify_directory_crc: bool,
    /// Optional LRU disk quota in bytes for `cache_dir` (`None` disables quota eviction).
    pub max_cache_bytes: Option<u64>,
    /// Optional minimum free volume headroom in bytes to preserve via LRU eviction.
    pub min_free_disk_bytes: Option<u64>,
    /// Streaming writer buffer capacity in bytes (default: 8 MiB).
    pub write_buffer_bytes: usize,
    /// Bounded queue depth between worker repackers and the background writer thread.
    pub stream_pipeline_depth: usize,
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
            max_cache_bytes: None,
            min_free_disk_bytes: None,
            write_buffer_bytes: DEFAULT_WRITE_BUFFER_BYTES,
            stream_pipeline_depth: DEFAULT_STREAM_PIPELINE_DEPTH,
        }
    }

    pub fn with_max_cache_bytes(mut self, max_cache_bytes: u64) -> Self {
        self.max_cache_bytes = Some(max_cache_bytes);
        self
    }

    pub fn with_min_free_disk_bytes(mut self, min_free_disk_bytes: u64) -> Self {
        self.min_free_disk_bytes = Some(min_free_disk_bytes);
        self
    }

    pub fn with_num_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = num_threads.max(1);
        self
    }

    pub fn with_write_buffer_bytes(mut self, bytes: usize) -> Self {
        self.write_buffer_bytes = bytes.max(64 * 1024);
        self
    }
}

/// Summary produced by [`LruDiskCacheGuard::enforce`] / [`OfloBwCache::enforce_lru_quota`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EvictionReport {
    pub evicted_files: Vec<PathBuf>,
    pub evicted_bytes: u64,
    pub remaining_cache_bytes: u64,
    pub skipped_in_use: usize,
    pub stale_temps_removed: usize,
}

/// Self-healing outcome reported by [`OfloBwCache::open_or_rebuild_with_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheRecoveryKind {
    /// Existing `.oflo-bw` artifact passed header, directory CRC32C, and extent validation.
    WarmHit,
    /// No cache artifact existed yet; built atomically from scratch.
    CacheMiss,
    /// Existing `.oflo-bw` artifact was corrupt/truncated/mismatched; quarantined and rebuilt atomically.
    CorruptRebuilt,
}

/// Detailed self-healing report for `.oflo-bw` cache open/recovery operations.
#[derive(Debug, Clone)]
pub struct CacheRecoveryReport {
    pub path: PathBuf,
    pub kind: CacheRecoveryKind,
    pub quarantined_path: Option<PathBuf>,
    pub reason: Option<String>,
}

/// Quarantines a corrupt or half-written `.oflo-bw` artifact by atomically renaming it to
/// `<name>.corrupt.<unix_secs>.<pid>` (falling back to deletion if rename fails) and pruning
/// any stale `<name>.tmp.*` siblings so startup is never bricked.
pub fn quarantine_corrupt_cache(path: &Path) -> Option<PathBuf> {
    let mut quarantined = None;
    if path.exists() {
        let ts = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let pid = std::process::id();
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut qname = path
            .file_name()
            .map(|s| s.to_os_string())
            .unwrap_or_else(|| "cache.oflo-bw".into());
        qname.push(format!(".corrupt.{ts}.{pid}.{seq}"));
        let qpath = path.with_file_name(qname);
        if fs::rename(path, &qpath).is_ok() {
            quarantined = Some(qpath);
        } else {
            let _ = fs::remove_file(path);
        }
    }

    // Best-effort cleanup of half-written `.tmp.*` siblings for this cache artifact.
    if let (Some(parent), Some(base)) = (path.parent(), path.file_name().and_then(|s| s.to_str())) {
        let tmp_prefix = format!("{base}.tmp.");
        if let Ok(entries) = fs::read_dir(parent) {
            for de in entries.flatten() {
                let fname = de.file_name();
                if fname.to_string_lossy().starts_with(&tmp_prefix) {
                    let _ = fs::remove_file(de.path());
                }
            }
        }
    }
    quarantined
}

/// Fast warm-restart validation report for an existing `.oflo-bw` artifact.
#[derive(Debug, Clone)]
pub struct CacheValidationReport {
    pub path: PathBuf,
    pub file_len: u64,
    pub tensor_count: u32,
    pub expert_slice_count: u32,
    pub lookup_count: u32,
    pub directory_bytes: u64,
    pub directory_crc_verified: bool,
    pub sampled_payloads_verified: usize,
    pub validation_us: u64,
}

/// Performance telemetry captured during a parallel streaming `.oflo-bw` build.
#[derive(Debug, Clone)]
pub struct BuildTelemetry {
    pub payload_bytes: u64,
    pub file_bytes: u64,
    pub tensors_packed: usize,
    pub experts_packed: usize,
    /// Multi-core streaming repack + CRC32C pipeline elapsed time (excluding final disk sync).
    pub repack_elapsed_secs: f64,
    /// Total end-to-end build time including `FlushFileBuffers`, `MoveFileExW`, and warm open.
    pub total_elapsed_secs: f64,
    /// Parallel repack + hardware CRC32C streaming pipeline throughput (`GB/s`).
    pub repack_gbps: f64,
    /// End-to-end atomic disk commit throughput (`GB/s`).
    pub end_to_end_gbps: f64,
    pub eviction: Option<EvictionReport>,
}

/// Returns true for massive lookup tables (11.52 GB Qwen4 PLE / 110 GB DeepSeek Engram)
/// that must remain verbatim in their source GGUF shard with zero repacking.
pub fn is_verbatim_lookup_tensor(name: &str) -> bool {
    name == "per_layer_token_embd.weight"
        || name.contains("per_layer_token_embd")
        || name.contains("engram")
}

// ============================================================================
// LRU Disk Cache Eviction Guard
// ============================================================================

/// Disk quota & free-space headroom LRU eviction guard for `.oflo-bw` cache directories.
#[derive(Debug, Clone)]
pub struct LruDiskCacheGuard {
    cache_dir: PathBuf,
    max_cache_bytes: Option<u64>,
    min_free_disk_bytes: Option<u64>,
    stale_tmp_max_age: Duration,
}

impl LruDiskCacheGuard {
    pub fn new(cache_dir: impl Into<PathBuf>, max_cache_bytes: u64) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            max_cache_bytes: Some(max_cache_bytes),
            min_free_disk_bytes: None,
            stale_tmp_max_age: Duration::from_secs(3600),
        }
    }

    pub fn from_config(cfg: &OfloBwCacheConfig) -> Option<Self> {
        if cfg.max_cache_bytes.is_none() && cfg.min_free_disk_bytes.is_none() {
            return None;
        }
        Some(Self {
            cache_dir: cfg.cache_dir.clone(),
            max_cache_bytes: cfg.max_cache_bytes,
            min_free_disk_bytes: cfg.min_free_disk_bytes,
            stale_tmp_max_age: Duration::from_secs(3600),
        })
    }

    pub fn with_min_free_disk_bytes(mut self, min_free_disk_bytes: u64) -> Self {
        self.min_free_disk_bytes = Some(min_free_disk_bytes);
        self
    }

    pub fn with_stale_tmp_max_age(mut self, max_age: Duration) -> Self {
        self.stale_tmp_max_age = max_age;
        self
    }

    /// Updates a cached artifact's last-used timestamp (`mtime`) without disturbing concurrent
    /// readers (NTFS disables `atime` by default, so `mtime` is the reliable LRU clock).
    pub fn touch_lru(path: &Path) {
        touch_file_mtime(path);
    }

    /// Enforces `max_cache_bytes` and `min_free_disk_bytes` by evicting oldest-used unprotected
    /// `*.oflo-bw` artifacts (plus stale `.oflo-bw.tmp.*` leftovers) until within budget.
    pub fn enforce(
        &self,
        reserve_bytes: u64,
        protected: &[&Path],
    ) -> Result<EvictionReport, BwError> {
        let mut report = EvictionReport::default();
        if !self.cache_dir.exists() {
            return Ok(report);
        }

        let now = SystemTime::now();
        let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
        let mut total_bytes = 0u64;

        for dir_entry in fs::read_dir(&self.cache_dir)? {
            let Ok(de) = dir_entry else {
                continue;
            };
            let path = de.path();
            let Ok(meta) = de.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };

            if fname.contains(".oflo-bw.tmp.") {
                let is_stale = meta
                    .modified()
                    .ok()
                    .and_then(|m| now.duration_since(m).ok())
                    .map(|age| age >= self.stale_tmp_max_age)
                    .unwrap_or(false);
                if is_stale && !is_protected(&path, protected) && fs::remove_file(&path).is_ok() {
                    report.stale_temps_removed += 1;
                }
                continue;
            }

            if !fname.ends_with(".oflo-bw") {
                continue;
            }

            let len = meta.len();
            total_bytes = total_bytes.saturating_add(len);
            if !is_protected(&path, protected) {
                let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                entries.push((path, len, mtime));
            }
        }

        entries.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

        let mut free_bytes = query_free_disk_bytes(&self.cache_dir);

        for (path, len, _) in entries {
            let over_quota = self
                .max_cache_bytes
                .map(|limit| total_bytes.saturating_add(reserve_bytes) > limit)
                .unwrap_or(false);
            let low_disk = match (self.min_free_disk_bytes, free_bytes) {
                (Some(min_free), Some(avail)) => avail < min_free.saturating_add(reserve_bytes),
                _ => false,
            };
            if !over_quota && !low_disk {
                break;
            }

            match fs::remove_file(&path) {
                Ok(()) => {
                    total_bytes = total_bytes.saturating_sub(len);
                    if let Some(ref mut avail) = free_bytes {
                        *avail = avail.saturating_add(len);
                    }
                    report.evicted_bytes = report.evicted_bytes.saturating_add(len);
                    report.evicted_files.push(path);
                }
                Err(_) => {
                    report.skipped_in_use += 1;
                }
            }
        }

        report.remaining_cache_bytes = total_bytes;
        Ok(report)
    }
}

fn is_protected(candidate: &Path, protected: &[&Path]) -> bool {
    protected.contains(&candidate)
}

// ============================================================================
// Opened `.oflo-bw` File Handle (Fast Warm Open + Incremental CRC Caching)
// ============================================================================

/// Opened `.oflo-bw` cache file with `O(1)` lookup indices for tensors, expert slabs,
/// verbatim PLE/Engram spans, cached thread-safe file handle, and incremental CRC tracking.
#[derive(Debug)]
pub struct OfloBwFile {
    path: PathBuf,
    file: File,
    file_len: u64,
    directory: OfloBwDirectory,
    tensor_index: FxHashMap<String, usize>,
    expert_index: FxHashMap<ExpertKey, usize>,
    lookup_index: FxHashMap<String, usize>,
    verified_tensors: Vec<AtomicBool>,
    verified_experts: Vec<AtomicBool>,
}

impl OfloBwFile {
    /// Opens an `.oflo-bw` cache file with bounds validation, hardware CRC32C directory check,
    /// and pre-sized `O(1)` indices (typically `< 2 ms` even for 10,000+ MoE experts).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, BwError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        if file_len < OFLO_BW_HEADER_SECTOR_BYTES {
            return Err(BwError::CorruptHeader(format!(
                "truncated OFLOBW01 file ({file_len} < {OFLO_BW_HEADER_SECTOR_BYTES})"
            )));
        }

        let mut hdr_buf = [0u8; OfloBwHeader::ENCODED_BYTES];
        read_exact_at(&file, 0, &mut hdr_buf)?;
        let header = OfloBwHeader::decode(&hdr_buf)?;
        validate_header_bounds(&header, file_len)?;

        let mut dir_bytes = vec![0u8; header.directory_len as usize];
        read_exact_at(&file, header.directory_offset, &mut dir_bytes)?;

        let fast_crc = fast_crc32c(&dir_bytes);
        if fast_crc != header.directory_crc32c {
            return Err(BwError::ChecksumMismatch {
                what: "OFLOBW01 directory".into(),
                expected: header.directory_crc32c,
                actual: fast_crc,
            });
        }

        let directory = OfloBwDirectory::decode_tables(header, &dir_bytes)?;
        validate_directory_extents(&directory, file_len)?;

        let mut tensor_index =
            FxHashMap::with_capacity_and_hasher(directory.tensors.len(), Default::default());
        for (i, t) in directory.tensors.iter().enumerate() {
            tensor_index.insert(t.name.clone(), i);
        }
        let mut expert_index =
            FxHashMap::with_capacity_and_hasher(directory.experts.len(), Default::default());
        for (i, e) in directory.experts.iter().enumerate() {
            expert_index.insert(ExpertKey::new(e.layer_idx, e.expert_idx), i);
        }
        let mut lookup_index =
            FxHashMap::with_capacity_and_hasher(directory.lookups.len(), Default::default());
        for (i, l) in directory.lookups.iter().enumerate() {
            lookup_index.insert(l.name.clone(), i);
        }

        let verified_tensors = (0..directory.tensors.len())
            .map(|_| AtomicBool::new(false))
            .collect();
        let verified_experts = (0..directory.experts.len())
            .map(|_| AtomicBool::new(false))
            .collect();

        Ok(Self {
            path,
            file,
            file_len,
            directory,
            tensor_index,
            expert_index,
            lookup_index,
            verified_tensors,
            verified_experts,
        })
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn file_len(&self) -> u64 {
        self.file_len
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

    #[inline]
    pub fn is_tensor_verified(&self, name: &str) -> bool {
        self.tensor_index
            .get(name)
            .map(|&i| self.verified_tensors[i].load(Ordering::Relaxed))
            .unwrap_or(false)
    }

    #[inline]
    pub fn is_expert_verified(&self, key: ExpertKey) -> bool {
        self.expert_index
            .get(&key)
            .map(|&i| self.verified_experts[i].load(Ordering::Relaxed))
            .unwrap_or(false)
    }

    /// Reads and optionally verifies hardware CRC32C of a repacked tensor payload.
    /// Uses the cached thread-safe file handle (`seek_read`/`read_at`) with zero `File::open`.
    pub fn read_tensor_bytes(&self, name: &str, verify_crc: bool) -> Result<Vec<u8>, BwError> {
        let &idx = self
            .tensor_index
            .get(name)
            .ok_or_else(|| BwError::TensorNotFound(name.to_string()))?;
        let entry = &self.directory.tensors[idx];
        let mut buf = vec![0u8; entry.byte_len as usize];
        read_exact_at(&self.file, entry.file_offset_4k, &mut buf)?;
        if verify_crc {
            let actual = fast_crc32c(&buf);
            if actual != entry.crc32c {
                return Err(BwError::ChecksumMismatch {
                    what: format!("tensor '{name}'"),
                    expected: entry.crc32c,
                    actual,
                });
            }
            self.verified_tensors[idx].store(true, Ordering::Relaxed);
        }
        Ok(buf)
    }

    /// Reads a complete 4 KiB-aligned `[gate, up, down]` MoE expert slab from `.oflo-bw`.
    pub fn read_expert_slab(&self, key: ExpertKey, verify_crc: bool) -> Result<Vec<u8>, BwError> {
        let &idx = self.expert_index.get(&key).ok_or_else(|| {
            BwError::TensorNotFound(format!("expert L{} E{}", key.layer, key.expert_id))
        })?;
        let entry = &self.directory.experts[idx];
        let mut buf = vec![0u8; entry.slab.aligned_4k_bytes as usize];
        read_exact_at(&self.file, entry.file_offset_4k, &mut buf)?;
        if verify_crc {
            let actual = fast_crc32c(&buf[..entry.slab.exact_bytes as usize]);
            if actual != entry.crc32c {
                return Err(BwError::ChecksumMismatch {
                    what: format!("expert L{} E{}", key.layer, key.expert_id),
                    expected: entry.crc32c,
                    actual,
                });
            }
            self.verified_experts[idx].store(true, Ordering::Relaxed);
        }
        Ok(buf)
    }

    /// Incrementally validates a tensor payload once and caches its verified status.
    pub fn verify_tensor_incremental(&self, name: &str) -> Result<bool, BwError> {
        if self.is_tensor_verified(name) {
            return Ok(true);
        }
        let _ = self.read_tensor_bytes(name, true)?;
        Ok(true)
    }

    /// Incrementally validates an expert slab once and caches its verified status.
    pub fn verify_expert_incremental(&self, key: ExpertKey) -> Result<bool, BwError> {
        if self.is_expert_verified(key) {
            return Ok(true);
        }
        let _ = self.read_expert_slab(key, true)?;
        Ok(true)
    }
}

fn validate_header_bounds(header: &OfloBwHeader, file_len: u64) -> Result<(), BwError> {
    if header.directory_offset < OFLO_BW_HEADER_SECTOR_BYTES
        || !header.directory_offset.is_multiple_of(SECTOR_SIZE_4K)
    {
        return Err(BwError::CorruptHeader(format!(
            "unaligned or invalid directory_offset {}",
            header.directory_offset
        )));
    }
    if header.directory_len == 0 || header.directory_len > MAX_DIRECTORY_BYTES {
        return Err(BwError::CorruptHeader(format!(
            "invalid directory_len {}",
            header.directory_len
        )));
    }
    let dir_end = header
        .directory_offset
        .checked_add(header.directory_len)
        .ok_or_else(|| BwError::CorruptHeader("directory offset+len overflow".into()))?;
    if dir_end > file_len {
        return Err(BwError::CorruptHeader(format!(
            "truncated directory: end {dir_end} > file_len {file_len}"
        )));
    }
    Ok(())
}

/// Validates that every tensor and expert slab entry in `dir` has aligned, non-overflowing
/// payload bounds strictly inside `[OFLO_BW_HEADER_SECTOR_BYTES .. file_len]` (when payloads
/// are present before `directory_offset`), catching truncated or corrupt `.oflo-bw` files on open.
fn validate_directory_extents(dir: &OfloBwDirectory, file_len: u64) -> Result<(), BwError> {
    let dir_off = dir.header.directory_offset;
    let has_payload_section = dir_off > OFLO_BW_HEADER_SECTOR_BYTES;
    for t in &dir.tensors {
        if t.file_offset_4k < OFLO_BW_HEADER_SECTOR_BYTES
            || !t.file_offset_4k.is_multiple_of(SECTOR_SIZE_4K)
            || !t.aligned_4k_len.is_multiple_of(SECTOR_SIZE_4K)
            || t.byte_len > t.aligned_4k_len
        {
            return Err(BwError::CorruptDirectory(format!(
                "tensor '{}' invalid 4K extent (off={}, byte_len={}, aligned={})",
                t.name, t.file_offset_4k, t.byte_len, t.aligned_4k_len
            )));
        }
        let end = t
            .file_offset_4k
            .checked_add(t.aligned_4k_len)
            .ok_or_else(|| {
                BwError::CorruptDirectory(format!("tensor '{}' offset+len overflow", t.name))
            })?;
        if has_payload_section && (end > file_len || end > dir_off) {
            return Err(BwError::CorruptDirectory(format!(
                "truncated tensor '{}' extent: end {end} > limit {} (file_len={file_len})",
                t.name,
                dir_off.min(file_len)
            )));
        }
    }
    for e in &dir.experts {
        e.validate_layout()?;
        if e.file_offset_4k < OFLO_BW_HEADER_SECTOR_BYTES {
            return Err(BwError::CorruptDirectory(format!(
                "expert L{} E{} offset {} inside header sector",
                e.layer_idx, e.expert_idx, e.file_offset_4k
            )));
        }
        let end = e
            .file_offset_4k
            .checked_add(e.slab.aligned_4k_bytes as u64)
            .ok_or_else(|| {
                BwError::CorruptDirectory(format!(
                    "expert L{} E{} offset+len overflow",
                    e.layer_idx, e.expert_idx
                ))
            })?;
        if has_payload_section && (end > file_len || end > dir_off) {
            return Err(BwError::CorruptDirectory(format!(
                "truncated expert L{} E{} extent: end {end} > limit {} (file_len={file_len})",
                e.layer_idx,
                e.expert_idx,
                dir_off.min(file_len)
            )));
        }
    }
    Ok(())
}

// ============================================================================
// Synthetic Inputs & Persistent-Pool Streaming `.oflo-bw` Builder
// ============================================================================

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

/// Unit of work executed by the single persistent worker pool and streamed in exact sequence order
/// to the sequential buffered writer thread.
enum StreamJobKind {
    /// Whole or row-tile strip of a regular tensor from `SyntheticTensorInput[tensor_idx]`.
    SyntheticTensorStrip {
        tensor_idx: usize,
        row_start: usize,
        row_end: usize,
        can_tile128: bool,
        zero_pad: usize,
    },
    /// One synthetic MoE expert slab from `SyntheticExpertInput[expert_idx]`.
    SyntheticExpert { expert_idx: usize },
    /// Whole or row-tile strip of a regular tensor read directly from `GgufModel`.
    GgufTensorStrip {
        tensor_idx: usize,
        span: TensorFileSpan,
        quant: QuantFormat,
        rows: usize,
        cols: usize,
        row_start: usize,
        row_end: usize,
        can_tile128: bool,
        zero_pad: usize,
    },
    /// One stacked MoE expert `[gate, up, down]` read directly via `GgufModel::read_span_into`.
    GgufExpert {
        expert_entry_idx: usize,
        gate_span: TensorFileSpan,
        up_span: TensorFileSpan,
        down_span: TensorFileSpan,
        gate_rel_off: u64,
        down_rel_off: u64,
        gate_one: usize,
        down_one: usize,
        ffn_dim: usize,
        hidden_dim: usize,
        gu_q: QuantFormat,
        dn_q: QuantFormat,
    },
}

struct StreamJob {
    seq_id: usize,
    kind: StreamJobKind,
}

/// Completed job packet sent from workers to the sequential reorder writer thread.
struct CompletedChunk {
    seq_id: usize,
    buf: Vec<u8>,
    valid_len: usize,
    zero_pad: usize,
}

/// Recycled pre-faulted buffer pool shared between repack workers and the sequential writer
/// thread so steady-state streaming builds avoid OS demand-zero page faults & TLB shootdowns.
struct ChunkBufferPool {
    max_cached: usize,
    free: Mutex<Vec<Vec<u8>>>,
}

impl ChunkBufferPool {
    fn new(max_cached: usize) -> Self {
        Self {
            max_cached: max_cached.max(2),
            free: Mutex::new(Vec::with_capacity(max_cached.max(2))),
        }
    }

    fn take(&self, needed: usize) -> Vec<u8> {
        let mut guard = self.free.lock().unwrap_or_else(|e| e.into_inner());
        // Prefer an existing pre-faulted buffer already >= needed to avoid realloc/page-faults
        if let Some(pos) = guard.iter().position(|b| b.len() >= needed) {
            return guard.swap_remove(pos);
        }
        if let Some(mut b) = guard.pop() {
            drop(guard);
            b.resize(needed, 0);
            return b;
        }
        drop(guard);
        vec![0u8; needed]
    }

    fn put(&self, buf: Vec<u8>) {
        let mut guard = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() < self.max_cached {
            guard.push(buf);
        }
    }
}

/// Per-job CRC32C record returned by workers so multi-strip tensors can combine CRCs in O(log N).
#[derive(Clone, Copy)]
enum JobCrcRecord {
    TensorStrip {
        tensor_idx: usize,
        strip_order: usize,
        crc: u32,
        len: usize,
    },
    Expert {
        expert_idx: usize,
        crc: u32,
    },
}

/// RAII guard removing an incomplete `.tmp.*` file if a build fails or panics before commit.
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(ref p) = self.path {
            let _ = fs::remove_file(p);
        }
    }
}

#[inline]
fn tile128_exact_bytes(rows: usize, cols: usize, quant: QuantFormat) -> u64 {
    if !quant.supports_tile128() {
        return quant.raw_matrix_bytes(rows as u64, cols as u64);
    }
    let row_tiles = rows.div_ceil(OFLO_TILE_ROWS) as u64;
    let k_tiles = (cols as u64) / (quant.tile128_k() as u64);
    row_tiles * k_tiles * (quant.tile128_bytes() as u64)
}

/// Splits a large Tile128-eligible matrix into `32`-row-aligned strip ranges `(row_start, row_end)`
/// targeting `TARGET_STRIP_BYTES` per job so all worker cores stay balanced without oversplitting.
fn plan_row_strips(
    rows: usize,
    raw_len: usize,
    can_tile128: bool,
    n_threads: usize,
) -> Vec<(usize, usize)> {
    if !can_tile128
        || n_threads <= 1
        || rows <= OFLO_TILE_ROWS * 2
        || raw_len < ROW_STRIP_PARALLEL_THRESHOLD_BYTES
    {
        return vec![(0, rows)];
    }
    let row_tiles = rows.div_ceil(OFLO_TILE_ROWS);
    let desired_strips = (raw_len.div_ceil(TARGET_STRIP_BYTES))
        .max(n_threads)
        .min(row_tiles);
    let tiles_per_strip = row_tiles.div_ceil(desired_strips);
    let mut strips = Vec::with_capacity(desired_strips);
    let mut tr = 0usize;
    while tr < row_tiles {
        let tr_end = (tr + tiles_per_strip).min(row_tiles);
        strips.push((tr * OFLO_TILE_ROWS, (tr_end * OFLO_TILE_ROWS).min(rows)));
        tr = tr_end;
    }
    strips
}

/// Content-addressed `.oflo-bw` cache builder and loader.
pub struct OfloBwCache;

impl OfloBwCache {
    /// Deterministic filename `<sha256_prefix16>_<track>_v1.oflo-bw`.
    pub fn cache_path(cfg: &OfloBwCacheConfig, gguf_sha256: &[u8; 32]) -> PathBuf {
        let mut hex = String::with_capacity(16);
        for &b in &gguf_sha256[..8] {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        cfg.cache_dir.join(format!(
            "{hex}_{}_v{OFLO_BW_VERSION}.oflo-bw",
            cfg.target_track.as_tag()
        ))
    }

    /// Fast `< 5 ms` incremental warm-restart validation of an existing `.oflo-bw` artifact:
    /// checks file size, header magic/version/`gguf_sha256`/`target_track`, directory bounds,
    /// hardware SSE4.2 CRC32C of the entire directory table, and optional spot-check CRCs.
    pub fn validate_warm_hit(
        path: &Path,
        expected_sha256: &[u8; 32],
        expected_track: TargetSmTrack,
        spot_check_count: usize,
    ) -> Result<CacheValidationReport, BwError> {
        let t0 = Instant::now();
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < OFLO_BW_HEADER_SECTOR_BYTES {
            return Err(BwError::CorruptHeader(format!(
                "truncated OFLOBW01 file ({file_len} bytes)"
            )));
        }

        let mut hdr_buf = [0u8; OfloBwHeader::ENCODED_BYTES];
        read_exact_at(&file, 0, &mut hdr_buf)?;
        let header = OfloBwHeader::decode(&hdr_buf)?;
        if &header.gguf_sha256 != expected_sha256 {
            return Err(BwError::CorruptHeader(
                "gguf_sha256 mismatch on warm cache candidate".into(),
            ));
        }
        if header.target_track != expected_track {
            return Err(BwError::CorruptHeader(format!(
                "target_track mismatch: got {:?}, expected {:?}",
                header.target_track, expected_track
            )));
        }
        validate_header_bounds(&header, file_len)?;

        let mut dir_bytes = vec![0u8; header.directory_len as usize];
        read_exact_at(&file, header.directory_offset, &mut dir_bytes)?;
        let actual_dir_crc = fast_crc32c(&dir_bytes);
        if actual_dir_crc != header.directory_crc32c {
            return Err(BwError::ChecksumMismatch {
                what: "OFLOBW01 directory".into(),
                expected: header.directory_crc32c,
                actual: actual_dir_crc,
            });
        }

        let mut sampled_payloads_verified = 0usize;
        if spot_check_count > 0 {
            let dir = OfloBwDirectory::decode_tables(header.clone(), &dir_bytes)?;
            validate_directory_extents(&dir, file_len)?;
            let t_len = dir.tensors.len();
            let e_len = dir.experts.len();
            let total_items = t_len + e_len;
            if total_items > 0 {
                let checks = spot_check_count.min(total_items);
                let step = (total_items / checks).max(1);
                let mut scratch = Vec::new();
                for k in 0..checks {
                    let pick = (k * step) % total_items;
                    if pick < t_len {
                        let t = &dir.tensors[pick];
                        scratch.resize(t.byte_len as usize, 0);
                        read_exact_at(&file, t.file_offset_4k, &mut scratch)?;
                        let actual = fast_crc32c(&scratch);
                        if actual != t.crc32c {
                            return Err(BwError::ChecksumMismatch {
                                what: format!("spot-check tensor '{}'", t.name),
                                expected: t.crc32c,
                                actual,
                            });
                        }
                    } else {
                        let e = &dir.experts[pick - t_len];
                        scratch.resize(e.slab.exact_bytes as usize, 0);
                        read_exact_at(&file, e.file_offset_4k, &mut scratch)?;
                        let actual = fast_crc32c(&scratch);
                        if actual != e.crc32c {
                            return Err(BwError::ChecksumMismatch {
                                what: format!(
                                    "spot-check expert L{} E{}",
                                    e.layer_idx, e.expert_idx
                                ),
                                expected: e.crc32c,
                                actual,
                            });
                        }
                    }
                    sampled_payloads_verified += 1;
                }
            }
        }

        let validation_us = t0.elapsed().as_micros() as u64;
        Ok(CacheValidationReport {
            path: path.to_path_buf(),
            file_len,
            tensor_count: header.tensor_count,
            expert_slice_count: header.expert_slice_count,
            lookup_count: header.lookup_count,
            directory_bytes: header.directory_len,
            directory_crc_verified: true,
            sampled_payloads_verified,
            validation_us,
        })
    }

    /// Runs the configured LRU disk cache eviction guard on `cfg.cache_dir`.
    pub fn enforce_lru_quota(
        cfg: &OfloBwCacheConfig,
        reserve_bytes: u64,
        protected: &[&Path],
    ) -> Result<EvictionReport, BwError> {
        match LruDiskCacheGuard::from_config(cfg) {
            Some(guard) => guard.enforce(reserve_bytes, protected),
            None => Ok(EvictionReport::default()),
        }
    }

    /// Opens an existing valid `.oflo-bw` matching `(gguf_sha256, target_track)`, or atomically
    /// builds one from the multi-shard `GgufModel` (keeping PLE/Engram verbatim).
    ///
    /// Self-healing: if an existing `.oflo-bw` artifact is corrupt, truncated, or mismatched,
    /// it is quarantined to `*.corrupt.<ts>.<pid>` and atomically rebuilt without bricking startup.
    pub fn open_or_build(
        model: &GgufModel,
        cfg: &OfloBwCacheConfig,
    ) -> Result<OfloBwFile, BwError> {
        let gguf_sha = model.gguf_sha256;
        let target = Self::cache_path(cfg, &gguf_sha);
        if target.exists() {
            match Self::try_open_warm_hit(&target, &gguf_sha, cfg.target_track) {
                Ok(opened) => {
                    LruDiskCacheGuard::touch_lru(&target);
                    return Ok(opened);
                }
                Err(err) => {
                    let quarantined = quarantine_corrupt_cache(&target);
                    eprintln!(
                        "[oflo-bw] self-heal: detected corrupt/invalid cache {} ({err}); quarantined={:?}, rebuilding atomically",
                        target.display(),
                        quarantined.as_ref().map(|p| p.display().to_string())
                    );
                }
            }
        }
        let built = Self::build_from_gguf(model, cfg, &target)?;
        // Best-effort cleanup of superseded v1 cache sibling for the same (sha, track).
        if OFLO_BW_VERSION > 1 {
            let mut hex = String::with_capacity(16);
            for &b in &gguf_sha[..8] {
                use std::fmt::Write as _;
                let _ = write!(&mut hex, "{b:02x}");
            }
            for old_ver in 1..OFLO_BW_VERSION {
                let stale = cfg.cache_dir.join(format!(
                    "{hex}_{}_v{old_ver}.oflo-bw",
                    cfg.target_track.as_tag()
                ));
                if stale.exists() {
                    let _ = fs::remove_file(&stale);
                }
            }
        }
        Ok(built)
    }

    /// Builds an `.oflo-bw` file atomically from a multi-shard `GgufModel` using a single
    /// persistent worker pool with lock-free work-stealing and overlapped sequential streaming I/O.
    pub fn build_from_gguf(
        model: &GgufModel,
        cfg: &OfloBwCacheConfig,
        target_path: &Path,
    ) -> Result<OfloBwFile, BwError> {
        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent)?;
        }

        if let Some(guard) = LruDiskCacheGuard::from_config(cfg) {
            let _ = guard.enforce(0, &[target_path]);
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

        let n_threads = cfg.num_threads.max(1);
        let mut cursor_offset = OFLO_BW_HEADER_SECTOR_BYTES;
        let mut tensor_entries = Vec::with_capacity(regular_names.len());
        let mut expert_entries = Vec::new();
        let mut jobs: Vec<StreamJob> = Vec::new();

        // Plan exact offsets and strip jobs for regular tensors
        for name in &regular_names {
            let Some(te) = model.tensor(name) else {
                continue;
            };
            let Some(quant) = te.quant else {
                continue;
            };
            let cols = te.dims.first().copied().unwrap_or(1) as usize;
            let rows = te
                .dims
                .iter()
                .skip(1)
                .copied()
                .product::<u64>()
                .max(1) as usize;
            let can_tile128 = quant.supports_tile128()
                && te.dims.len() == 2
                && rows >= OFLO_TILE_ROWS
                && cols.is_multiple_of(quant.tile128_k() as usize);
            let layout = if can_tile128 {
                RepackLayout::Tile128Soa
            } else {
                RepackLayout::RawGguf
            };
            let byte_len = if can_tile128 {
                tile128_exact_bytes(rows, cols, quant)
            } else {
                te.span.byte_len
            };
            let aligned = align_up_4k(byte_len);
            let pad = (aligned - byte_len) as usize;
            let tensor_idx = tensor_entries.len();

            tensor_entries.push(OfloBwTensorEntry {
                name: name.clone(),
                quant,
                layout,
                rows: rows as u64,
                cols: cols as u64,
                file_offset_4k: cursor_offset,
                byte_len,
                aligned_4k_len: aligned,
                crc32c: 0,
            });
            cursor_offset += aligned;

            let strips = plan_row_strips(
                rows,
                te.span.byte_len as usize,
                can_tile128,
                n_threads,
            );
            let last_strip = strips.len() - 1;
            for (s_idx, (r0, r1)) in strips.into_iter().enumerate() {
                let seq_id = jobs.len();
                jobs.push(StreamJob {
                    seq_id,
                    kind: StreamJobKind::GgufTensorStrip {
                        tensor_idx,
                        span: te.span,
                        quant,
                        rows,
                        cols,
                        row_start: r0,
                        row_end: r1,
                        can_tile128,
                        zero_pad: if s_idx == last_strip { pad } else { 0 },
                    },
                });
            }
        }

        // Plan exact offsets and streaming expert jobs for stacked 3D MoE tensors
        for (layer_idx, (gate_opt, up_opt, down_opt)) in stacked_exps {
            let (Some(gate_name), Some(up_name), Some(down_name)) = (gate_opt, up_opt, down_opt)
            else {
                continue;
            };
            let (Some(g_info), Some(u_info), Some(d_info)) = (
                model.tensor(&gate_name),
                model.tensor(&up_name),
                model.tensor(&down_name),
            ) else {
                continue;
            };
            if g_info.dims.len() < 3 || u_info.dims.len() < 3 || d_info.dims.len() < 3 {
                continue;
            }
            let (Some(gu_q), Some(dn_q)) = (g_info.quant, d_info.quant) else {
                continue;
            };
            let hidden_dim = g_info.dims[0] as usize;
            let ffn_dim = g_info.dims[1] as usize;
            let n_experts = g_info.dims[2] as usize;
            let gate_one = gu_q.raw_matrix_bytes(ffn_dim as u64, hidden_dim as u64) as usize;
            let down_one = dn_q.raw_matrix_bytes(hidden_dim as u64, ffn_dim as u64) as usize;
            let slab_layout = OfloBwExpertSlice::compute_slab_layout(
                ffn_dim as u32,
                hidden_dim as u32,
                gu_q,
                dn_q,
                RepackLayout::Tile128Soa,
            );

            for e in 0..n_experts {
                let expert_entry_idx = expert_entries.len();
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
                    crc32c: 0,
                });
                cursor_offset += slab_layout.aligned_4k_bytes as u64;

                let seq_id = jobs.len();
                jobs.push(StreamJob {
                    seq_id,
                    kind: StreamJobKind::GgufExpert {
                        expert_entry_idx,
                        gate_span: g_info.span,
                        up_span: u_info.span,
                        down_span: d_info.span,
                        gate_rel_off: (e * gate_one) as u64,
                        down_rel_off: (e * down_one) as u64,
                        gate_one,
                        down_one,
                        ffn_dim,
                        hidden_dim,
                        gu_q,
                        dn_q,
                    },
                });
            }
        }

        let tmp_path = temp_path_for(target_path);
        let mut tmp_guard = TempFileGuard::new(tmp_path.clone());
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_path)?;
        preallocate_file_extents(&file, cursor_offset);

        let (writer_file, crc_records) = execute_streaming_pipeline(
            file,
            &jobs,
            Some(model),
            &[],
            &[],
            n_threads,
            cfg.write_buffer_bytes,
            cfg.stream_pipeline_depth,
        )?;
        apply_crc_records(&mut tensor_entries, &mut expert_entries, crc_records);

        let opened = finalize_oflo_bw_file(
            writer_file,
            &tmp_path,
            target_path,
            &mut tmp_guard,
            cfg.target_track,
            gguf_sha,
            cursor_offset,
            tensor_entries,
            expert_entries,
            lookups,
        )?;

        if let Some(guard) = LruDiskCacheGuard::from_config(cfg) {
            let _ = guard.enforce(0, &[target_path]);
        }
        Ok(opened)
    }

    /// Builds an `.oflo-bw` artifact atomically from in-memory tensors, experts, and
    /// verbatim lookup spans using the single persistent worker pool + streaming writer.
    pub fn build_synthetic(
        cfg: &OfloBwCacheConfig,
        gguf_sha256: [u8; 32],
        tensors: &[SyntheticTensorInput],
        experts: &[SyntheticExpertInput],
        lookups: Vec<OfloBwLookupEntry>,
    ) -> Result<OfloBwFile, BwError> {
        let (file, _stats) =
            Self::build_synthetic_with_stats(cfg, gguf_sha256, tensors, experts, lookups)?;
        Ok(file)
    }

    /// Same as [`Self::build_synthetic`], also returning repack & end-to-end GB/s telemetry.
    pub fn build_synthetic_with_stats(
        cfg: &OfloBwCacheConfig,
        gguf_sha256: [u8; 32],
        tensors: &[SyntheticTensorInput],
        experts: &[SyntheticExpertInput],
        lookups: Vec<OfloBwLookupEntry>,
    ) -> Result<(OfloBwFile, BuildTelemetry), BwError> {
        let t_total = Instant::now();
        fs::create_dir_all(&cfg.cache_dir)?;
        let target_path = Self::cache_path(cfg, &gguf_sha256);

        if let Some(guard) = LruDiskCacheGuard::from_config(cfg) {
            let _ = guard.enforce(0, &[target_path.as_path()]);
        }

        let n_threads = cfg.num_threads.max(1);
        let mut cursor_offset = OFLO_BW_HEADER_SECTOR_BYTES;
        let mut tensor_entries = Vec::with_capacity(tensors.len());
        let mut expert_entries = Vec::with_capacity(experts.len());
        let mut jobs: Vec<StreamJob> = Vec::with_capacity(tensors.len() + experts.len());
        let mut payload_bytes = 0u64;

        // Plan exact offsets and jobs for all tensors & experts upfront (< 0.05 ms)
        for (tensor_idx, t) in tensors.iter().enumerate() {
            let can_tile128 = t.quant.supports_tile128()
                && t.rows >= OFLO_TILE_ROWS
                && t.cols.is_multiple_of(t.quant.tile128_k() as usize);
            let layout = if can_tile128 {
                RepackLayout::Tile128Soa
            } else {
                RepackLayout::RawGguf
            };
            let byte_len = if can_tile128 {
                tile128_exact_bytes(t.rows, t.cols, t.quant)
            } else {
                t.raw_gguf.len() as u64
            };
            let aligned = align_up_4k(byte_len);
            let pad = (aligned - byte_len) as usize;
            payload_bytes += byte_len;

            tensor_entries.push(OfloBwTensorEntry {
                name: t.name.clone(),
                quant: t.quant,
                layout,
                rows: t.rows as u64,
                cols: t.cols as u64,
                file_offset_4k: cursor_offset,
                byte_len,
                aligned_4k_len: aligned,
                crc32c: 0,
            });
            cursor_offset += aligned;

            // Split tensors > 512 KiB into ~1 MiB cache-hot 32-row strips so every worker reuses
            // L2/L3-resident buffers and stays strictly below inner repack thread thresholds!
            let strips = plan_row_strips(t.rows, t.raw_gguf.len(), can_tile128, n_threads);
            let last_strip = strips.len() - 1;
            for (s_idx, (r0, r1)) in strips.into_iter().enumerate() {
                let seq_id = jobs.len();
                jobs.push(StreamJob {
                    seq_id,
                    kind: StreamJobKind::SyntheticTensorStrip {
                        tensor_idx,
                        row_start: r0,
                        row_end: r1,
                        can_tile128,
                        zero_pad: if s_idx == last_strip { pad } else { 0 },
                    },
                });
            }
        }

        for (expert_idx, e) in experts.iter().enumerate() {
            let slab_layout = OfloBwExpertSlice::compute_slab_layout(
                e.ffn_dim as u32,
                e.hidden_dim as u32,
                e.gate_up_quant,
                e.down_quant,
                RepackLayout::Tile128Soa,
            );
            payload_bytes += slab_layout.exact_bytes as u64;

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
                crc32c: 0,
            });
            cursor_offset += slab_layout.aligned_4k_bytes as u64;

            let seq_id = jobs.len();
            jobs.push(StreamJob {
                seq_id,
                kind: StreamJobKind::SyntheticExpert { expert_idx },
            });
        }

        let tmp_path = temp_path_for(&target_path);
        let mut tmp_guard = TempFileGuard::new(tmp_path.clone());
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_path)?;
        preallocate_file_extents(&file, cursor_offset);

        let t_repack = Instant::now();
        let (writer_file, crc_records) = execute_streaming_pipeline(
            file,
            &jobs,
            None,
            tensors,
            experts,
            n_threads,
            cfg.write_buffer_bytes,
            cfg.stream_pipeline_depth,
        )?;
        let repack_elapsed_secs = t_repack.elapsed().as_secs_f64().max(1e-9);
        apply_crc_records(&mut tensor_entries, &mut expert_entries, crc_records);

        let opened = finalize_oflo_bw_file(
            writer_file,
            &tmp_path,
            &target_path,
            &mut tmp_guard,
            cfg.target_track,
            gguf_sha256,
            cursor_offset,
            tensor_entries,
            expert_entries,
            lookups,
        )?;

        let eviction = match LruDiskCacheGuard::from_config(cfg) {
            Some(guard) => Some(guard.enforce(0, &[target_path.as_path()])?),
            None => None,
        };

        let total_elapsed_secs = t_total.elapsed().as_secs_f64().max(1e-9);
        let stats = BuildTelemetry {
            payload_bytes,
            file_bytes: opened.file_len(),
            tensors_packed: tensors.len(),
            experts_packed: experts.len(),
            repack_elapsed_secs,
            total_elapsed_secs,
            repack_gbps: (payload_bytes as f64) / repack_elapsed_secs / 1e9,
            end_to_end_gbps: (payload_bytes as f64) / total_elapsed_secs / 1e9,
            eviction,
        };
        Ok((opened, stats))
    }

    /// Opens an existing cache file if valid and matching `gguf_sha256` & `target_track`,
    /// otherwise quarantines any corrupt file and invokes `rebuild_fn` to recreate it atomically.
    pub fn open_or_rebuild_with<F>(
        cfg: &OfloBwCacheConfig,
        gguf_sha256: [u8; 32],
        rebuild_fn: F,
    ) -> Result<(OfloBwFile, bool), BwError>
    where
        F: FnOnce() -> Result<OfloBwFile, BwError>,
    {
        let (file, report) = Self::open_or_rebuild_with_report(cfg, gguf_sha256, rebuild_fn)?;
        Ok((file, report.kind != CacheRecoveryKind::WarmHit))
    }

    /// Same as [`Self::open_or_rebuild_with`], returning a structured [`CacheRecoveryReport`]
    /// distinguishing warm hits, clean misses, and self-healed corruption rebuilds.
    pub fn open_or_rebuild_with_report<F>(
        cfg: &OfloBwCacheConfig,
        gguf_sha256: [u8; 32],
        rebuild_fn: F,
    ) -> Result<(OfloBwFile, CacheRecoveryReport), BwError>
    where
        F: FnOnce() -> Result<OfloBwFile, BwError>,
    {
        let path = Self::cache_path(cfg, &gguf_sha256);
        let mut recovery_reason: Option<String> = None;
        let mut quarantined_path: Option<PathBuf> = None;
        let existed = path.exists();

        if existed {
            match Self::try_open_warm_hit(&path, &gguf_sha256, cfg.target_track) {
                Ok(file) => {
                    LruDiskCacheGuard::touch_lru(&path);
                    return Ok((
                        file,
                        CacheRecoveryReport {
                            path,
                            kind: CacheRecoveryKind::WarmHit,
                            quarantined_path: None,
                            reason: None,
                        },
                    ));
                }
                Err(err) => {
                    recovery_reason = Some(err.to_string());
                    quarantined_path = quarantine_corrupt_cache(&path);
                }
            }
        }

        let rebuilt = rebuild_fn()?;
        let kind = if existed {
            CacheRecoveryKind::CorruptRebuilt
        } else {
            CacheRecoveryKind::CacheMiss
        };
        Ok((
            rebuilt,
            CacheRecoveryReport {
                path,
                kind,
                quarantined_path,
                reason: recovery_reason,
            },
        ))
    }

    fn try_open_warm_hit(
        path: &Path,
        expected_sha256: &[u8; 32],
        expected_track: TargetSmTrack,
    ) -> Result<OfloBwFile, BwError> {
        let opened = OfloBwFile::open(path)?;
        if &opened.header().gguf_sha256 != expected_sha256
            || opened.header().target_track != expected_track
        {
            return Err(BwError::CorruptHeader(
                "cache artifact identity mismatch".into(),
            ));
        }
        Ok(opened)
    }
}

// ============================================================================
// Single Persistent Worker Pool + Sequential Reorder Disk Writer
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn execute_streaming_pipeline(
    file: File,
    jobs: &[StreamJob],
    model: Option<&GgufModel>,
    tensors: &[SyntheticTensorInput],
    experts: &[SyntheticExpertInput],
    num_threads: usize,
    write_buf_bytes: usize,
    pipeline_depth: usize,
) -> Result<(File, Vec<JobCrcRecord>), BwError> {
    let write_buf_cap = write_buf_bytes.max(64 * 1024);
    if jobs.is_empty() {
        let mut writer = BufWriter::with_capacity(write_buf_cap, file);
        writer.write_all(&[0u8; OFLO_BW_HEADER_SECTOR_BYTES as usize])?;
        writer.flush()?;
        let f = writer.into_inner().map_err(|e| BwError::Io(e.into_error()))?;
        return Ok((f, Vec::new()));
    }

    let workers = num_threads.min(jobs.len()).clamp(1, 8);
    let total_jobs = jobs.len();
    let chan_depth = pipeline_depth.max(workers * 2);
    let next_job = AtomicUsize::new(0);
    let abort_flag = AtomicBool::new(false);
    let buf_pool = ChunkBufferPool::new(chan_depth + workers);

    std::thread::scope(|scope| -> Result<(File, Vec<JobCrcRecord>), BwError> {
        let (tx, rx) = mpsc::sync_channel::<CompletedChunk>(chan_depth);
        let pool_writer = &buf_pool;
        let writer_handle = scope.spawn(move || {
            run_ordered_stream_writer(file, write_buf_cap, total_jobs, rx, pool_writer)
        });

        let mut worker_handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let tx_w = tx.clone();
            let next_ref = &next_job;
            let abort_ref = &abort_flag;
            let pool_ref = &buf_pool;
            worker_handles.push(scope.spawn(move || -> Result<Vec<JobCrcRecord>, BwError> {
                let mut local_crcs = Vec::new();
                let mut read_scratch_a = Vec::new();
                let mut read_scratch_b = Vec::new();
                let mut read_scratch_c = Vec::new();
                loop {
                    if abort_ref.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= total_jobs {
                        break;
                    }
                    let job = &jobs[idx];
                    match run_single_job(
                        job,
                        model,
                        tensors,
                        experts,
                        pool_ref,
                        &mut read_scratch_a,
                        &mut read_scratch_b,
                        &mut read_scratch_c,
                    ) {
                        Ok((chunk, crc_rec)) => {
                            local_crcs.push(crc_rec);
                            if tx_w.send(chunk).is_err() {
                                abort_ref.store(true, Ordering::Relaxed);
                                return Err(BwError::DirectIo(
                                    "streaming writer thread exited early".into(),
                                ));
                            }
                        }
                        Err(e) => {
                            abort_ref.store(true, Ordering::Relaxed);
                            return Err(e);
                        }
                    }
                }
                Ok(local_crcs)
            }));
        }
        drop(tx);

        let mut all_crcs = Vec::with_capacity(total_jobs);
        let mut first_err: Option<BwError> = None;
        for h in worker_handles {
            match h.join() {
                Ok(Ok(part)) => all_crcs.extend(part),
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(BwError::DirectIo("repack worker panicked".into()));
                    }
                }
            }
        }

        let writer_res = writer_handle
            .join()
            .map_err(|_| BwError::DirectIo("streaming writer thread panicked".into()))?;
        if let Some(err) = first_err {
            return Err(err);
        }
        let finished_file = writer_res?;
        Ok((finished_file, all_crcs))
    })
}

#[allow(clippy::too_many_arguments)]
fn run_single_job(
    job: &StreamJob,
    model: Option<&GgufModel>,
    tensors: &[SyntheticTensorInput],
    experts: &[SyntheticExpertInput],
    buf_pool: &ChunkBufferPool,
    scratch_a: &mut Vec<u8>,
    scratch_b: &mut Vec<u8>,
    scratch_c: &mut Vec<u8>,
) -> Result<(CompletedChunk, JobCrcRecord), BwError> {
    match &job.kind {
        StreamJobKind::SyntheticTensorStrip {
            tensor_idx,
            row_start,
            row_end,
            can_tile128,
            zero_pad,
        } => {
            let t = &tensors[*tensor_idx];
            let (buf, valid_len) = if *can_tile128 {
                let chunk_rows = *row_end - *row_start;
                let row_stride = t.quant.raw_row_bytes(t.cols as u64) as usize;
                let raw_slice = &t.raw_gguf[*row_start * row_stride..*row_end * row_stride];
                let out_len = tile128_exact_bytes(chunk_rows, t.cols, t.quant) as usize;
                let mut buf = buf_pool.take(out_len);
                let written = repack_raw_gguf_to_tile128_into(
                    raw_slice,
                    &mut buf[..out_len],
                    chunk_rows,
                    t.cols,
                    t.quant,
                )?;
                (buf, written)
            } else {
                let out_len = t.raw_gguf.len();
                let mut buf = buf_pool.take(out_len);
                buf[..out_len].copy_from_slice(&t.raw_gguf);
                (buf, out_len)
            };
            let crc = fast_crc32c(&buf[..valid_len]);
            Ok((
                CompletedChunk {
                    seq_id: job.seq_id,
                    buf,
                    valid_len,
                    zero_pad: *zero_pad,
                },
                JobCrcRecord::TensorStrip {
                    tensor_idx: *tensor_idx,
                    strip_order: *row_start,
                    crc,
                    len: valid_len,
                },
            ))
        }
        StreamJobKind::SyntheticExpert { expert_idx } => {
            let e = &experts[*expert_idx];
            let layout = OfloBwExpertSlice::compute_slab_layout(
                e.ffn_dim as u32,
                e.hidden_dim as u32,
                e.gate_up_quant,
                e.down_quant,
                RepackLayout::Tile128Soa,
            );
            let aligned_len = layout.aligned_4k_bytes as usize;
            let mut buf = buf_pool.take(aligned_len);
            let slab_layout = pack_expert_slab_4k_into(
                &e.gate_raw,
                &e.up_raw,
                &e.down_raw,
                &mut buf[..aligned_len],
                e.ffn_dim,
                e.hidden_dim,
                e.gate_up_quant,
                e.down_quant,
            )?;
            let crc = fast_crc32c(&buf[..slab_layout.exact_bytes as usize]);
            Ok((
                CompletedChunk {
                    seq_id: job.seq_id,
                    buf,
                    valid_len: aligned_len,
                    zero_pad: 0,
                },
                JobCrcRecord::Expert {
                    expert_idx: *expert_idx,
                    crc,
                },
            ))
        }
        StreamJobKind::GgufTensorStrip {
            tensor_idx,
            span,
            quant,
            rows,
            cols,
            row_start,
            row_end,
            can_tile128,
            zero_pad,
        } => {
            let m = model.ok_or_else(|| {
                BwError::InvalidShape("GgufModel required for GgufTensorStrip".into())
            })?;
            let (buf, valid_len) = if *can_tile128 {
                let row_stride = quant.raw_row_bytes(*cols as u64) as usize;
                let chunk_rows = *row_end - *row_start;
                let raw_len = chunk_rows * row_stride;
                scratch_a.resize(raw_len, 0);
                m.read_span_into(*span, (*row_start * row_stride) as u64, scratch_a)?;
                let out_len = tile128_exact_bytes(chunk_rows, *cols, *quant) as usize;
                let mut buf = buf_pool.take(out_len);
                let written = repack_raw_gguf_to_tile128_into(
                    scratch_a,
                    &mut buf[..out_len],
                    chunk_rows,
                    *cols,
                    *quant,
                )?;
                (buf, written)
            } else {
                let _ = rows;
                let out_len = span.byte_len as usize;
                let mut buf = buf_pool.take(out_len);
                m.read_span_into(*span, 0, &mut buf[..out_len])?;
                (buf, out_len)
            };
            let crc = fast_crc32c(&buf[..valid_len]);
            Ok((
                CompletedChunk {
                    seq_id: job.seq_id,
                    buf,
                    valid_len,
                    zero_pad: *zero_pad,
                },
                JobCrcRecord::TensorStrip {
                    tensor_idx: *tensor_idx,
                    strip_order: *row_start,
                    crc,
                    len: valid_len,
                },
            ))
        }
        StreamJobKind::GgufExpert {
            expert_entry_idx,
            gate_span,
            up_span,
            down_span,
            gate_rel_off,
            down_rel_off,
            gate_one,
            down_one,
            ffn_dim,
            hidden_dim,
            gu_q,
            dn_q,
        } => {
            let m = model.ok_or_else(|| {
                BwError::InvalidShape("GgufModel required for GgufExpert".into())
            })?;
            scratch_a.resize(*gate_one, 0);
            scratch_b.resize(*gate_one, 0);
            scratch_c.resize(*down_one, 0);
            m.read_span_into(*gate_span, *gate_rel_off, scratch_a)?;
            m.read_span_into(*up_span, *gate_rel_off, scratch_b)?;
            m.read_span_into(*down_span, *down_rel_off, scratch_c)?;
            let layout = OfloBwExpertSlice::compute_slab_layout(
                *ffn_dim as u32,
                *hidden_dim as u32,
                *gu_q,
                *dn_q,
                RepackLayout::Tile128Soa,
            );
            let aligned_len = layout.aligned_4k_bytes as usize;
            let mut buf = buf_pool.take(aligned_len);
            let slab_layout = pack_expert_slab_4k_into(
                scratch_a,
                scratch_b,
                scratch_c,
                &mut buf[..aligned_len],
                *ffn_dim,
                *hidden_dim,
                *gu_q,
                *dn_q,
            )?;
            let crc = fast_crc32c(&buf[..slab_layout.exact_bytes as usize]);
            Ok((
                CompletedChunk {
                    seq_id: job.seq_id,
                    buf,
                    valid_len: aligned_len,
                    zero_pad: 0,
                },
                JobCrcRecord::Expert {
                    expert_idx: *expert_entry_idx,
                    crc,
                },
            ))
        }
    }
}

/// Receives out-of-order completed chunks from the worker pool, writes them strictly sequentially
/// (offset 0 -> EOF) without double-copying large chunks (`>= 512 KiB`), and recycles buffers
/// immediately back to `buf_pool`.
fn run_ordered_stream_writer(
    file: File,
    buf_cap: usize,
    expected_chunks: usize,
    rx: mpsc::Receiver<CompletedChunk>,
    buf_pool: &ChunkBufferPool,
) -> Result<File, BwError> {
    let mut writer = BufWriter::with_capacity(buf_cap, file);
    let zero_sector = [0u8; OFLO_BW_HEADER_SECTOR_BYTES as usize];
    writer.write_all(&zero_sector)?;

    const DIRECT_BYPASS_BYTES: usize = 512 * 1024;
    let write_one = |w: &mut BufWriter<File>, data: &[u8], pad: usize| -> Result<(), BwError> {
        if data.len() >= DIRECT_BYPASS_BYTES && pad == 0 {
            // Avoid copying multi-MiB chunks into BufWriter's user buffer before WriteFile
            w.flush()?;
            w.get_mut().write_all(data)?;
        } else {
            w.write_all(data)?;
            if pad > 0 {
                w.write_all(&zero_sector[..pad])?;
            }
        }
        Ok(())
    };

    let mut next_seq = 0usize;
    let mut pending: BTreeMap<usize, (Vec<u8>, usize, usize)> = BTreeMap::new();

    for chunk in rx {
        if chunk.seq_id == next_seq {
            write_one(&mut writer, &chunk.buf[..chunk.valid_len], chunk.zero_pad)?;
            buf_pool.put(chunk.buf);
            next_seq += 1;
            while let Some((buf, valid_len, pad)) = pending.remove(&next_seq) {
                write_one(&mut writer, &buf[..valid_len], pad)?;
                buf_pool.put(buf);
                next_seq += 1;
            }
        } else {
            pending.insert(chunk.seq_id, (chunk.buf, chunk.valid_len, chunk.zero_pad));
        }
    }

    if next_seq != expected_chunks {
        return Err(BwError::DirectIo(format!(
            "incomplete stream write: wrote {next_seq} of {expected_chunks} chunks"
        )));
    }

    writer.flush()?;
    writer
        .into_inner()
        .map_err(|e| BwError::Io(e.into_error()))
}

fn apply_crc_records(
    tensors: &mut [OfloBwTensorEntry],
    experts: &mut [OfloBwExpertSlice],
    records: Vec<JobCrcRecord>,
) {
    let mut strips_per_tensor: Vec<Vec<(usize, u32, usize)>> = vec![Vec::new(); tensors.len()];
    for rec in records {
        match rec {
            JobCrcRecord::TensorStrip {
                tensor_idx,
                strip_order,
                crc,
                len,
            } => {
                strips_per_tensor[tensor_idx].push((strip_order, crc, len));
            }
            JobCrcRecord::Expert { expert_idx, crc } => {
                experts[expert_idx].crc32c = crc;
            }
        }
    }
    for (t, mut strips) in tensors.iter_mut().zip(strips_per_tensor) {
        if strips.len() == 1 {
            t.crc32c = strips[0].1;
        } else if !strips.is_empty() {
            strips.sort_unstable_by_key(|&(ord, _, _)| ord);
            let mut combined = strips[0].1;
            for &(_, crc, len) in &strips[1..] {
                combined = crc32c_combine(combined, crc, len);
            }
            t.crc32c = combined;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_oflo_bw_file(
    mut writer: File,
    tmp_path: &Path,
    target_path: &Path,
    tmp_guard: &mut TempFileGuard,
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
    dir.header.directory_crc32c = fast_crc32c(&dir_bytes);

    writer.write_all(&dir_bytes)?;
    let end_aligned = align_up_4k(directory_offset + dir_bytes.len() as u64);
    let tail_pad = (end_aligned - (directory_offset + dir_bytes.len() as u64)) as usize;
    if tail_pad > 0 {
        let zero_pad = [0u8; OFLO_BW_HEADER_SECTOR_BYTES as usize];
        writer.write_all(&zero_pad[..tail_pad])?;
    }

    // Write completed header at offset 0 and force explicit FlushFileBuffers before atomic rename
    writer.seek(SeekFrom::Start(0))?;
    writer.write_all(&dir.header.encode())?;
    flush_file_buffers(&writer)?;
    drop(writer);

    atomic_replace_file(tmp_path, target_path)?;
    tmp_guard.disarm();
    OfloBwFile::open(target_path)
}

fn temp_path_for(target: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut name = target
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "cache.oflo-bw".into());
    name.push(format!(".tmp.{pid}.{seq}"));
    target.with_file_name(name)
}

/// Best-effort contiguous disk extent pre-allocation without moving EOF or Valid Data Length
/// (`SetFileInformationByHandle(FileAllocationInfo)` on Windows NTFS).
fn preallocate_file_extents(file: &File, alloc_bytes: u64) {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use std::os::windows::io::AsRawHandle;
        const FILE_ALLOCATION_INFO: i32 = 5;
        #[repr(C)]
        struct FileAllocationInfo {
            allocation_size: i64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn SetFileInformationByHandle(
                hFile: isize,
                FileInformationClass: i32,
                lpFileInformation: *const c_void,
                dwBufferSize: u32,
            ) -> i32;
        }
        let info = FileAllocationInfo {
            allocation_size: alloc_bytes as i64,
        };
        unsafe {
            let _ = SetFileInformationByHandle(
                file.as_raw_handle() as isize,
                FILE_ALLOCATION_INFO,
                (&info as *const FileAllocationInfo) as *const c_void,
                std::mem::size_of::<FileAllocationInfo>() as u32,
            );
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (file, alloc_bytes);
    }
}

/// Explicitly flushes OS write buffers to persistent storage (`FlushFileBuffers` on Windows).
fn flush_file_buffers(file: &File) -> Result<(), BwError> {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        #[link(name = "kernel32")]
        extern "system" {
            fn FlushFileBuffers(hFile: isize) -> i32;
        }
        let handle = file.as_raw_handle() as isize;
        let ok = unsafe { FlushFileBuffers(handle) };
        if ok == 0 {
            return Err(BwError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        file.sync_all()?;
        Ok(())
    }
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

/// Thread-safe positional read (`seek_read` on Windows, `read_at` on Unix) without mutating cursor.
fn read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<(), BwError> {
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;

    while !dst.is_empty() {
        #[cfg(windows)]
        let n = file.seek_read(dst, offset)?;
        #[cfg(unix)]
        let n = file.read_at(dst, offset)?;
        #[cfg(not(any(windows, unix)))]
        let n = {
            let _ = offset;
            return Err(BwError::DirectIo(
                "positional read unsupported on target platform".into(),
            ));
        };
        if n == 0 {
            return Err(BwError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during positional read",
            )));
        }
        offset += n as u64;
        let rest = dst;
        dst = &mut rest[n..];
    }
    Ok(())
}

/// Best-effort NTFS-safe `mtime` update using `FILE_WRITE_ATTRIBUTES` + `SetFileTime` on Windows
/// (does not conflict with concurrent readers holding `FILE_SHARE_READ`).
fn touch_file_mtime(path: &Path) {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use std::os::windows::ffi::OsStrExt;

        const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
        const FILE_SHARE_READ: u32 = 0x0000_0001;
        const FILE_SHARE_WRITE: u32 = 0x0000_0002;
        const FILE_SHARE_DELETE: u32 = 0x0000_0004;
        const OPEN_EXISTING: u32 = 3;
        const INVALID_HANDLE_VALUE: isize = -1;

        #[repr(C)]
        #[derive(Default)]
        struct FileTime {
            low_date_time: u32,
            high_date_time: u32,
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateFileW(
                lpFileName: *const u16,
                dwDesiredAccess: u32,
                dwShareMode: u32,
                lpSecurityAttributes: *const c_void,
                dwCreationDisposition: u32,
                dwFlagsAndAttributes: u32,
                hTemplateFile: isize,
            ) -> isize;
            fn GetSystemTimeAsFileTime(lpSystemTimeAsFileTime: *mut FileTime);
            fn SetFileTime(
                hFile: isize,
                lpCreationTime: *const FileTime,
                lpLastAccessTime: *const FileTime,
                lpLastWriteTime: *const FileTime,
            ) -> i32;
            fn CloseHandle(hObject: isize) -> i32;
        }

        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        wide.push(0);
        let h = unsafe {
            CreateFileW(
                wide.as_ptr(),
                FILE_WRITE_ATTRIBUTES,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                std::ptr::null(),
                OPEN_EXISTING,
                0,
                0,
            )
        };
        if h != 0 && h != INVALID_HANDLE_VALUE {
            let mut now = FileTime::default();
            unsafe {
                GetSystemTimeAsFileTime(&mut now);
                let _ = SetFileTime(h, std::ptr::null(), &now, &now);
                let _ = CloseHandle(h);
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(f) = OpenOptions::new().write(true).open(path) {
            let _ = f.set_modified(SystemTime::now());
        }
    }
}

/// Queries free bytes available to the caller on the volume backing `dir`.
fn query_free_disk_bytes(dir: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDiskFreeSpaceExW(
                lpDirectoryName: *const u16,
                lpFreeBytesAvailableToCaller: *mut u64,
                lpTotalNumberOfBytes: *mut u64,
                lpTotalNumberOfFreeBytes: *mut u64,
            ) -> i32;
        }
        let mut wide: Vec<u16> = dir.as_os_str().encode_wide().collect();
        wide.push(0);
        let mut avail = 0u64;
        let mut total = 0u64;
        let mut total_free = 0u64;
        let ok = unsafe {
            GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut total_free)
        };
        if ok != 0 {
            Some(avail)
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        None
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repack_tile128::{repack_raw_gguf_to_tile128, unpack_tile128_to_raw_gguf};

    #[test]
    fn test_fast_crc32c_and_combine_exact_parity() {
        assert_eq!(fast_crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(fast_crc32c(b""), scalar_crc32c(b""));

        let mut buf = vec![0u8; 16_384];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 3).wrapping_mul(37)) & 0xFF) as u8;
        }
        for &len in &[
            0usize, 1, 7, 8, 15, 31, 32, 33, 255, 1024, 3071, 3072, 3073, 4096, 16_384,
        ] {
            for &off in &[0usize, 1, 3, 7] {
                if off + len <= buf.len() {
                    let s = &buf[off..off + len];
                    assert_eq!(
                        fast_crc32c(s),
                        scalar_crc32c(s),
                        "CRC32C mismatch at off={off} len={len}"
                    );
                }
            }
        }

        for &split in &[0usize, 1, 7, 64, 513, 4096, 9999, 16_384] {
            let c1 = fast_crc32c(&buf[..split]);
            let c2 = fast_crc32c(&buf[split..]);
            let combined = crc32c_combine(c1, c2, buf.len() - split);
            assert_eq!(
                combined,
                scalar_crc32c(&buf),
                "crc32c_combine mismatch at split={split}"
            );
        }
    }

    #[test]
    fn test_atomic_cache_build_reopen_and_corruption_rebuild() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg = OfloBwCacheConfig::new(dir.path(), TargetSmTrack::Sm120GeForce);
        let sha = [0x42u8; 32];

        let t_rows = 64usize;
        let t_cols = 256usize;
        let t_raw = vec![
            0x5Au8;
            QuantFormat::Q4K.raw_matrix_bytes(t_rows as u64, t_cols as u64) as usize
        ];

        let e_ffn = 256usize;
        let e_hid = 256usize;
        let g_raw = vec![
            0x11u8;
            QuantFormat::IQ3S.raw_matrix_bytes(e_ffn as u64, e_hid as u64) as usize
        ];
        let u_raw = vec![
            0x22u8;
            QuantFormat::IQ3S.raw_matrix_bytes(e_ffn as u64, e_hid as u64) as usize
        ];
        let d_raw = vec![
            0x33u8;
            QuantFormat::IQ4XS.raw_matrix_bytes(e_hid as u64, e_ffn as u64) as usize
        ];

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

        let cache_path = OfloBwCache::cache_path(&cfg, &sha);
        let report =
            OfloBwCache::validate_warm_hit(&cache_path, &sha, TargetSmTrack::Sm120GeForce, 2)
                .unwrap();
        assert!(report.directory_crc_verified);
        assert_eq!(report.sampled_payloads_verified, 2);

        let (reopened, rebuilt_flag) = OfloBwCache::open_or_rebuild_with(&cfg, sha, || {
            panic!("should have hit valid cache!");
        })
        .unwrap();
        assert!(!rebuilt_flag);

        assert!(!reopened.is_tensor_verified("blk.0.attn_q.weight"));
        assert!(reopened.verify_tensor_incremental("blk.0.attn_q.weight").unwrap());
        assert!(reopened.is_tensor_verified("blk.0.attn_q.weight"));

        let t_bytes = reopened.read_tensor_bytes("blk.0.attn_q.weight", true).unwrap();
        let t_unpacked =
            unpack_tile128_to_raw_gguf(&t_bytes, t_rows, t_cols, QuantFormat::Q4K).unwrap();
        assert_eq!(t_unpacked, t_raw);

        let key = ExpertKey::new(0, 7);
        let e_meta = reopened.expert(key).unwrap();
        assert!(e_meta.file_offset_4k.is_multiple_of(4096));
        assert!(e_meta.slab.aligned_4k_bytes.is_multiple_of(4096));
        let slab = reopened.read_expert_slab(key, true).unwrap();
        assert!(reopened.is_expert_verified(key));
        let d_slice = &slab[e_meta.slab.down_offset as usize
            ..e_meta.slab.down_offset as usize + d_raw.len()];
        assert_eq!(
            unpack_tile128_to_raw_gguf(d_slice, e_hid, e_ffn, QuantFormat::IQ4XS).unwrap(),
            d_raw
        );

        drop(reopened);
        drop(built);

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

    #[test]
    fn test_strip_parallel_large_tensor_bit_exact_and_fast_warm_validation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg = OfloBwCacheConfig::new(dir.path(), TargetSmTrack::Sm120GeForce);
        let sha = [0x99u8; 32];

        let rows = 1024usize;
        let cols = 1024usize;
        let raw_len = QuantFormat::Q4K.raw_matrix_bytes(rows as u64, cols as u64) as usize;
        let mut raw = vec![0u8; raw_len];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 73 + (i >> 5) * 19) & 0xFF) as u8;
        }
        let expected_tile =
            repack_raw_gguf_to_tile128(&raw, rows, cols, QuantFormat::Q4K).unwrap();

        let tensors = vec![SyntheticTensorInput {
            name: "blk.0.ffn_gate.weight".into(),
            quant: QuantFormat::Q4K,
            rows,
            cols,
            raw_gguf: raw,
        }];

        let (built, stats) =
            OfloBwCache::build_synthetic_with_stats(&cfg, sha, &tensors, &[], Vec::new()).unwrap();
        assert_eq!(stats.tensors_packed, 1);
        assert_eq!(stats.payload_bytes, expected_tile.len() as u64);

        let got = built.read_tensor_bytes("blk.0.ffn_gate.weight", true).unwrap();
        assert_eq!(got, expected_tile, "strip-parallel repack must be bit-identical");

        let cache_path = OfloBwCache::cache_path(&cfg, &sha);
        let report =
            OfloBwCache::validate_warm_hit(&cache_path, &sha, TargetSmTrack::Sm120GeForce, 1)
                .unwrap();
        let max_validation_us = if std::env::var_os("CI").is_some() {
            250_000
        } else {
            5_000
        };
        assert!(
            report.validation_us < max_validation_us,
            "warm restart validation took {} us (>= {} us)",
            report.validation_us,
            max_validation_us
        );
    }

    #[test]
    fn test_lru_disk_cache_eviction_guard() {
        let dir = tempfile::tempdir().expect("tempdir");

        let make_cfg = || OfloBwCacheConfig::new(dir.path(), TargetSmTrack::Sm120GeForce);
        let t_raw = vec![0xAAu8; QuantFormat::Q4K.raw_matrix_bytes(256, 512) as usize];
        let make_tensors = || {
            vec![SyntheticTensorInput {
                name: "w".into(),
                quant: QuantFormat::Q4K,
                rows: 256,
                cols: 512,
                raw_gguf: t_raw.clone(),
            }]
        };

        let sha_a = [0x01u8; 32];
        let sha_b = [0x02u8; 32];
        let sha_c = [0x03u8; 32];

        let cfg = make_cfg();
        let file_a =
            OfloBwCache::build_synthetic(&cfg, sha_a, &make_tensors(), &[], vec![]).unwrap();
        let path_a = file_a.path().to_path_buf();
        let size_one = file_a.file_len();
        drop(file_a);

        std::thread::sleep(Duration::from_millis(25));
        let file_b =
            OfloBwCache::build_synthetic(&cfg, sha_b, &make_tensors(), &[], vec![]).unwrap();
        let path_b = file_b.path().to_path_buf();
        drop(file_b);

        std::thread::sleep(Duration::from_millis(25));
        let file_c =
            OfloBwCache::build_synthetic(&cfg, sha_c, &make_tensors(), &[], vec![]).unwrap();
        let path_c = file_c.path().to_path_buf();
        drop(file_c);

        std::thread::sleep(Duration::from_millis(25));
        LruDiskCacheGuard::touch_lru(&path_a);

        let orphan_tmp = dir.path().join("orphan.oflo-bw.tmp.99999.0");
        fs::write(&orphan_tmp, b"partial").unwrap();

        let guard = LruDiskCacheGuard::new(dir.path(), size_one * 2)
            .with_stale_tmp_max_age(Duration::from_secs(0));
        let report = guard.enforce(0, &[path_c.as_path()]).unwrap();

        assert_eq!(report.stale_temps_removed, 1);
        assert!(!orphan_tmp.exists());
        assert_eq!(report.evicted_files, vec![path_b.clone()]);
        assert!(!path_b.exists(), "LRU entry B should have been evicted");
        assert!(path_a.exists(), "MRU-touched entry A should remain");
        assert!(path_c.exists(), "protected newest entry C should remain");
        assert!(report.remaining_cache_bytes <= size_one * 2);
    }

    #[test]
    fn test_parallel_streaming_builder_throughput_benchmark() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg = OfloBwCacheConfig::new(dir.path(), TargetSmTrack::Sm120GeForce);
        let sha = [0x7Eu8; 32];

        // 72 MiB Q4_K payload (16 x 4.5 MiB tensors) exercising single persistent worker pool
        // + hardware SSE4.2 CRC32C + overlapped sequential buffered disk writes + atomic commit.
        let rows = 4096usize;
        let cols = 2048usize;
        let raw_len = QuantFormat::Q4K.raw_matrix_bytes(rows as u64, cols as u64) as usize;
        let template = vec![0x3Cu8; raw_len];
        let tensors: Vec<SyntheticTensorInput> = (0..16)
            .map(|i| SyntheticTensorInput {
                name: format!("blk.{i}.ffn_gate.weight"),
                quant: QuantFormat::Q4K,
                rows,
                cols,
                raw_gguf: template.clone(),
            })
            .collect();

        // Measure pure multi-core recycled-buffer repack + hardware CRC32C pipeline AND full streaming build
        let workers = cfg.num_threads.min(tensors.len()).clamp(1, 8);
        let mut worker_bufs: Vec<Vec<u8>> = (0..workers).map(|_| vec![0u8; raw_len]).collect();
        let next = AtomicUsize::new(0);
        let t_pure = Instant::now();
        let pure_bytes: usize = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(workers);
            for wbuf in &mut worker_bufs {
                let next_ref = &next;
                let tensors_ref = &tensors;
                hs.push(s.spawn(move || {
                    let mut total = 0usize;
                    let mut crc_acc = 0u32;
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= tensors_ref.len() {
                            break;
                        }
                        let t = &tensors_ref[idx];
                        let n = repack_raw_gguf_to_tile128_into(
                            &t.raw_gguf,
                            wbuf,
                            t.rows,
                            t.cols,
                            t.quant,
                        )
                        .unwrap();
                        crc_acc ^= fast_crc32c(&wbuf[..n]);
                        total += n;
                    }
                    std::hint::black_box(crc_acc);
                    total
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        let pure_dt = t_pure.elapsed().as_secs_f64().max(1e-9);
        let pure_gbps = (pure_bytes as f64) / pure_dt / 1e9;

        let (built, stats) =
            OfloBwCache::build_synthetic_with_stats(&cfg, sha, &tensors, &[], vec![]).unwrap();
        let cache_path = built.path().to_path_buf();
        drop(built);

        let warm = OfloBwCache::validate_warm_hit(
            &cache_path,
            &sha,
            TargetSmTrack::Sm120GeForce,
            0,
        )
        .unwrap();

        println!(
            "[oflo-bw::cache] Streaming build: {:.2} MiB | pure_repack+crc32c={:.2} GB/s ({:.2} ms) | stream_repack+write={:.2} GB/s ({:.2} ms) | e2e(FlushFileBuffers+MoveFileExW)={:.2} GB/s ({:.2} ms) | warm_validate={} us",
            stats.payload_bytes as f64 / (1024.0 * 1024.0),
            pure_gbps,
            pure_dt * 1e3,
            stats.repack_gbps,
            stats.repack_elapsed_secs * 1e3,
            stats.end_to_end_gbps,
            stats.total_elapsed_secs * 1e3,
            warm.validation_us
        );
        assert!(warm.validation_us < 5_000, "warm validation exceeded 5 ms");
        assert!(stats.payload_bytes > 64 * 1024 * 1024);
    }

    #[test]
    fn test_warm_restart_10240_expert_directory_under_5ms() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("qwen4_10240e_sm120_v1.oflo-bw");
        let tmp = temp_path_for(&target);
        let mut guard = TempFileGuard::new(tmp.clone());
        let sha = [0xCDu8; 32];

        // Construct a full Qwen4-35B-A3B scale directory (40 layers x 256 experts = 10,240 entries)
        let slab_layout = OfloBwExpertSlice::compute_slab_layout(
            512,
            2048,
            QuantFormat::IQ3S,
            QuantFormat::IQ4XS,
            RepackLayout::Tile128Soa,
        );
        let mut experts = Vec::with_capacity(40 * 256);
        let mut fake_off = OFLO_BW_HEADER_SECTOR_BYTES;
        for l in 0..40u16 {
            for e in 0..256u16 {
                experts.push(OfloBwExpertSlice {
                    layer_idx: l,
                    expert_idx: e,
                    gate_up_quant: QuantFormat::IQ3S,
                    down_quant: QuantFormat::IQ4XS,
                    layout: RepackLayout::Tile128Soa,
                    hidden_dim: 2048,
                    ffn_dim: 512,
                    file_offset_4k: fake_off,
                    slab: slab_layout,
                    crc32c: 0xDEAD_BEEF,
                });
                fake_off += 4096;
            }
        }
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp)
            .unwrap();
        let mut bw = BufWriter::new(f);
        bw.write_all(&[0u8; OFLO_BW_HEADER_SECTOR_BYTES as usize]).unwrap();
        bw.flush().unwrap();
        let f = bw.into_inner().unwrap();

        let opened = finalize_oflo_bw_file(
            f,
            &tmp,
            &target,
            &mut guard,
            TargetSmTrack::Sm120GeForce,
            sha,
            OFLO_BW_HEADER_SECTOR_BYTES,
            Vec::new(),
            experts,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(opened.header().expert_slice_count, 10_240);
        drop(opened);

        // Measure warm restart validation + full OfloBwFile::open on 10,240-expert directory
        let report =
            OfloBwCache::validate_warm_hit(&target, &sha, TargetSmTrack::Sm120GeForce, 0).unwrap();
        let t_open = Instant::now();
        let reopened = OfloBwFile::open(&target).unwrap();
        let open_us = t_open.elapsed().as_micros() as u64;
        assert!(reopened.expert(ExpertKey::new(39, 255)).is_some());
        println!(
            "[oflo-bw::cache] 10,240-expert warm restart: dir_bytes={} KiB | validate_warm_hit={} us | full_open={} us",
            report.directory_bytes / 1024,
            report.validation_us,
            open_us
        );
        assert!(
            report.validation_us < 5_000,
            "10,240-expert warm validation {} us >= 5 ms",
            report.validation_us
        );
    }

    #[test]
    fn test_stale_v1_cache_triggers_atomic_rebuild_to_v2() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf_path = dir.path().join("tiny-nvfp4.gguf");
        let cache_dir = dir.path().join("cache");
        fs::create_dir_all(&cache_dir).unwrap();

        // Build a minimal valid GGUF v3 file with 1 NVFP4 [128, 32] tensor (2304 bytes)
        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        gguf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        gguf.extend_from_slice(&0u64.to_le_bytes()); // 0 kv pairs
        let name = b"blk.0.attn_q.weight";
        gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        gguf.extend_from_slice(name);
        gguf.extend_from_slice(&2u32.to_le_bytes()); // n_dims = 2
        gguf.extend_from_slice(&128u64.to_le_bytes()); // cols = 128
        gguf.extend_from_slice(&32u64.to_le_bytes()); // rows = 32
        gguf.extend_from_slice(&40u32.to_le_bytes()); // GGML_TYPE_NVFP4 = 40
        gguf.extend_from_slice(&0u64.to_le_bytes()); // data offset 0
        while gguf.len() % 32 != 0 {
            gguf.push(0);
        }
        let mut payload = vec![0u8; 2304];
        for blk in payload.as_chunks_mut::<36>().0 {
            blk[0] = 0x38; // 1.0 in E4M3FN
            blk[1] = 0x38;
            blk[2] = 0x38;
            blk[3] = 0x38;
            for (i, b) in blk[4..36].iter_mut().enumerate() {
                *b = ((i as u8) & 0x0F) | ((((i + 3) as u8) & 0x0F) << 4);
            }
        }
        gguf.extend_from_slice(&payload);
        fs::write(&gguf_path, &gguf).unwrap();

        let model = GgufModel::open(&gguf_path).expect("open tiny nvfp4 gguf");
        let mut cfg = OfloBwCacheConfig::new(cache_dir.clone(), TargetSmTrack::Sm120GeForce);
        cfg.num_threads = 2;

        // 1. Place a stale v1 header right at the v2 target path AND a stale *_v1.oflo-bw sibling
        let target_v2 = OfloBwCache::cache_path(&cfg, &model.gguf_sha256);
        assert!(target_v2.to_string_lossy().ends_with("_v2.oflo-bw"));
        let mut stale_hdr = vec![0u8; OFLO_BW_HEADER_SECTOR_BYTES as usize];
        stale_hdr[0..8].copy_from_slice(&OFLO_BW_MAGIC);
        stale_hdr[8..12].copy_from_slice(&1u32.to_le_bytes()); // version = 1 (stale!)
        fs::write(&target_v2, &stale_hdr).unwrap();

        // Direct open MUST reject v1 with UnsupportedVersion(1)
        assert!(matches!(
            OfloBwFile::open(&target_v2),
            Err(BwError::UnsupportedVersion(1))
        ));

        let mut hex = String::new();
        for &b in &model.gguf_sha256[..8] {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        let stale_v1_sibling = cache_dir.join(format!("{hex}_sm120_v1.oflo-bw"));
        fs::write(&stale_v1_sibling, &stale_hdr).unwrap();
        assert!(stale_v1_sibling.exists());

        // 2. open_or_build MUST cleanly rebuild atomically to v2 and prune the stale v1 sibling
        let rebuilt = OfloBwCache::open_or_build(&model, &cfg).expect("atomic rebuild from stale v1");
        assert_eq!(rebuilt.header().version, OFLO_BW_VERSION);
        assert_eq!(rebuilt.header().version, 2);
        assert!(!stale_v1_sibling.exists(), "stale v1 sibling must be cleaned up");
        let t = rebuilt.tensor("blk.0.attn_q.weight").expect("nvfp4 tensor");
        assert_eq!(t.quant, QuantFormat::NVFP4);
        assert_eq!(t.layout, RepackLayout::Tile128Soa);
        assert_eq!(t.byte_len, 2304);

        // No leftover .tmp.* files
        let leftovers: Vec<_> = fs::read_dir(&cache_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
    }

    #[test]
    fn test_self_healing_quarantines_and_rebuilds_truncated_and_corrupt_cache() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join("cache");
        let cfg = OfloBwCacheConfig::new(cache_dir.clone(), TargetSmTrack::Sm120GeForce)
            .with_num_threads(2);
        let sha = [0x5Au8; 32];
        let tensor = SyntheticTensorInput {
            name: "blk.0.attn_q.weight".into(),
            quant: QuantFormat::Q8_0,
            rows: 32,
            cols: 128,
            raw_gguf: vec![0x22u8; QuantFormat::Q8_0.raw_matrix_bytes(32, 128) as usize],
        };

        // 1. Clean miss builds atomically.
        let (built, rep_miss) = OfloBwCache::open_or_rebuild_with_report(&cfg, sha, || {
            OfloBwCache::build_synthetic(&cfg, sha, std::slice::from_ref(&tensor), &[], Vec::new())
        })
        .expect("initial build");
        assert_eq!(rep_miss.kind, CacheRecoveryKind::CacheMiss);
        assert!(rep_miss.quarantined_path.is_none());
        let cache_path = built.path().to_path_buf();
        drop(built);

        // 2. Warm hit succeeds cleanly without quarantine.
        let (_hit, rep_hit) = OfloBwCache::open_or_rebuild_with_report(&cfg, sha, || {
            panic!("should not rebuild on warm hit")
        })
        .expect("warm hit");
        assert_eq!(rep_hit.kind, CacheRecoveryKind::WarmHit);

        // 3. Simulate half-written/truncated cache file + leftover .tmp.* sibling.
        let mut stale_tmp = cache_path.file_name().unwrap().to_os_string();
        stale_tmp.push(".tmp.99999.0");
        let stale_tmp_path = cache_path.with_file_name(stale_tmp);
        fs::write(&stale_tmp_path, b"partial-write").unwrap();
        let orig_bytes = fs::read(&cache_path).unwrap();
        fs::write(&cache_path, &orig_bytes[..orig_bytes.len() / 2]).unwrap();

        let (healed, rep_trunc) = OfloBwCache::open_or_rebuild_with_report(&cfg, sha, || {
            OfloBwCache::build_synthetic(&cfg, sha, std::slice::from_ref(&tensor), &[], Vec::new())
        })
        .expect("self-heal truncated cache");
        assert_eq!(rep_trunc.kind, CacheRecoveryKind::CorruptRebuilt);
        assert!(rep_trunc.quarantined_path.as_ref().is_some_and(|p| p.exists()));
        assert!(!stale_tmp_path.exists(), "stale .tmp.* must be pruned on self-heal");
        assert!(healed.read_tensor_bytes("blk.0.attn_q.weight", true).is_ok());
        drop(healed);

        // 4. Simulate directory CRC32C bit-rot on disk.
        let mut rotted = fs::read(&cache_path).unwrap();
        let last = rotted.len() - 1;
        rotted[last] ^= 0xFF;
        // Flip a byte inside the directory region as well
        let hdr = OfloBwHeader::decode(&rotted[..OfloBwHeader::ENCODED_BYTES]).unwrap();
        let dir_off = hdr.directory_offset as usize;
        rotted[dir_off] ^= 0xAA;
        fs::write(&cache_path, &rotted).unwrap();

        let (healed2, rep_crc) = OfloBwCache::open_or_rebuild_with_report(&cfg, sha, || {
            OfloBwCache::build_synthetic(&cfg, sha, std::slice::from_ref(&tensor), &[], Vec::new())
        })
        .expect("self-heal bit-rotted directory");
        assert_eq!(rep_crc.kind, CacheRecoveryKind::CorruptRebuilt);
        assert!(rep_crc.reason.as_deref().unwrap_or("").contains("CRC32C"));
        assert!(healed2.read_tensor_bytes("blk.0.attn_q.weight", true).is_ok());
    }
}
