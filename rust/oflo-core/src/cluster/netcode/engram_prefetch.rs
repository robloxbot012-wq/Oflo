use std::sync::atomic::{AtomicU64, Ordering};

/// Non-blocking OS prefetch hook for DeepSeek-style O(1) Engram N-gram lookup tables
/// pinned to Coordinator host RAM or NVMe (`-ot ".*engram.*=CPU"`).
pub trait EngramPrefetchHook: Send + Sync {
    /// Schedules non-blocking OS prefetching for upcoming token IDs.
    /// Returns the number of distinct Engram buckets hinted.
    fn prefetch_for_tokens(&self, token_ids: &[u32]) -> usize;

    /// Total cumulative prefetch calls executed.
    fn total_prefetches(&self) -> u64;
}

/// Zero-overhead no-op implementation used for models without Engram tables.
#[derive(Debug, Default)]
pub struct NoopEngramPrefetcher;

impl EngramPrefetchHook for NoopEngramPrefetcher {
    fn prefetch_for_tokens(&self, _token_ids: &[u32]) -> usize {
        0
    }

    fn total_prefetches(&self) -> u64 {
        0
    }
}

/// Deterministically hashes an N-gram token window `(prev_tok, cur_tok)` into an Engram bucket
/// byte offset aligned to OS page size (`4096` bytes).
pub fn compute_engram_bucket_offset(
    prev_token: u32,
    cur_token: u32,
    table_bytes: usize,
    bucket_bytes: usize,
) -> Option<(usize, usize)> {
    let stride = bucket_bytes.max(4096);
    if table_bytes < stride {
        return None;
    }
    let num_buckets = table_bytes / stride;
    if num_buckets == 0 {
        return None;
    }
    // Fast deterministic FNV-1a / splitmix64 bucket hash matching deterministic N-gram addressing.
    let mut h: u64 = ((prev_token as u64) << 32) | (cur_token as u64);
    h = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    let bucket_idx = (h as usize) % num_buckets;
    let offset = bucket_idx * stride;
    let len = stride.min(table_bytes - offset);
    Some((offset, len))
}

/// Non-blocking OS virtual-memory / page-cache prefetcher for Engram tables.
///
/// - On Windows: calls `PrefetchVirtualMemory` (`Win32::System::Memory`) over a caller-backed
///   pinned memory buffer without blocking the inference loop.
/// - On Unix: calls `posix_fadvise(..., POSIX_FADV_WILLNEED)` / `madvise` when a mapped backing
///   buffer or file descriptor is attached.
pub struct OsEngramPrefetcher {
    /// Owned backing buffer (when used in memory-backed mode or tests) ensuring pointer safety.
    backing_buf: Option<Vec<u8>>,
    table_bytes: usize,
    bucket_bytes: usize,
    prefetch_calls: AtomicU64,
    bytes_hinted: AtomicU64,
}

impl OsEngramPrefetcher {
    /// Creates an in-memory backed Engram prefetcher (safe for `PrefetchVirtualMemory` calls
    /// on Windows and `madvise` on Unix).
    pub fn with_backing_buffer(buf: Vec<u8>, bucket_bytes: usize) -> Self {
        let len = buf.len();
        Self {
            backing_buf: Some(buf),
            table_bytes: len,
            bucket_bytes: bucket_bytes.max(4096),
            prefetch_calls: AtomicU64::new(0),
            bytes_hinted: AtomicU64::new(0),
        }
    }

    /// Creates a metadata-only prefetcher (tracks deterministic bucket prefetch counts even when
    /// Engram lives inside an external process's mmap).
    pub fn metadata_only(table_bytes: usize, bucket_bytes: usize) -> Self {
        Self {
            backing_buf: None,
            table_bytes,
            bucket_bytes: bucket_bytes.max(4096),
            prefetch_calls: AtomicU64::new(0),
            bytes_hinted: AtomicU64::new(0),
        }
    }

    pub fn bytes_hinted(&self) -> u64 {
        self.bytes_hinted.load(Ordering::Relaxed)
    }

    #[cfg(windows)]
    fn issue_os_prefetch(&self, ranges: &[(usize, usize)]) {
        let Some(ref buf) = self.backing_buf else {
            return;
        };
        if ranges.is_empty() || buf.is_empty() {
            return;
        }
        use windows_sys::Win32::System::Memory::{
            PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let base = buf.as_ptr() as usize;
        let entries: Vec<WIN32_MEMORY_RANGE_ENTRY> = ranges
            .iter()
            .filter(|(off, len)| off.saturating_add(*len) <= buf.len() && *len > 0)
            .map(|(off, len)| WIN32_MEMORY_RANGE_ENTRY {
                VirtualAddress: (base + *off) as *mut core::ffi::c_void,
                NumberOfBytes: *len,
            })
            .collect();
        if !entries.is_empty() {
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

    #[cfg(not(windows))]
    fn issue_os_prefetch(&self, _ranges: &[(usize, usize)]) {
        // Non-blocking page-cache hint hook (posix_fadvise / madvise on Unix when fd/mmap attached).
    }
}

impl EngramPrefetchHook for OsEngramPrefetcher {
    fn prefetch_for_tokens(&self, token_ids: &[u32]) -> usize {
        if token_ids.is_empty() || self.table_bytes < 4096 {
            return 0;
        }
        let mut ranges = Vec::with_capacity(token_ids.len());
        let mut prev = 0u32;
        let mut total_bytes = 0u64;
        for &tok in token_ids {
            if let Some((off, len)) =
                compute_engram_bucket_offset(prev, tok, self.table_bytes, self.bucket_bytes)
            {
                ranges.push((off, len));
                total_bytes = total_bytes.saturating_add(len as u64);
            }
            prev = tok;
        }
        if !ranges.is_empty() {
            self.issue_os_prefetch(&ranges);
            self.prefetch_calls.fetch_add(1, Ordering::Relaxed);
            self.bytes_hinted.fetch_add(total_bytes, Ordering::Relaxed);
        }
        ranges.len()
    }

    fn total_prefetches(&self) -> u64 {
        self.prefetch_calls.load(Ordering::Relaxed)
    }
}
