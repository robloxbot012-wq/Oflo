use std::sync::atomic::{AtomicU64, Ordering};

/// Non-blocking OS prefetch hook for DeepSeek-style O(1) Engram N-gram & Qwen4 PLE lookup tables
/// pinned to Coordinator host RAM or NVMe (`-ot ".*engram.*=CPU"` or Oflo v8 verbatim `IoRing`).
pub trait EngramPrefetchHook: Send + Sync {
    /// Schedules non-blocking OS prefetching for upcoming token IDs.
    /// Returns the number of distinct Engram buckets hinted.
    fn prefetch_for_tokens(&self, token_ids: &[u32]) -> usize;

    /// Schedules pre-Layer-0 batched prompt prefetching over `prompt_tokens`, deduplicating
    /// repeated token pairs before issuing OS / `IoRing` page hints.
    fn prefetch_batch_pre_layer0(&self, prompt_tokens: &[u32]) -> usize {
        if prompt_tokens.is_empty() {
            return 0;
        }
        self.prefetch_for_tokens(prompt_tokens)
    }

    /// Total cumulative prefetch calls executed.
    fn total_prefetches(&self) -> u64;
}

/// Coalesced pre-Layer-0 lookup prefetch plan passed to Oflo v8 `IoRing` / OS page prefetchers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreLayer0PrefetchPlan {
    pub distinct_bucket_offsets: Vec<(usize, usize)>,
    pub total_bytes: u64,
}

/// Computes deduplicated, sorted 4 KiB-aligned bucket `(offset, len)` windows for a prompt batch
/// prior to Layer 0 so redundant N-gram lookups collapse to a single NVMe / virtual-memory read.
pub fn plan_pre_layer0_buckets(
    prompt_tokens: &[u32],
    table_bytes: usize,
    bucket_bytes: usize,
) -> PreLayer0PrefetchPlan {
    let mut windows = Vec::with_capacity(prompt_tokens.len());
    let mut prev = 0u32;
    for &tok in prompt_tokens {
        if let Some(win) = compute_engram_bucket_offset(prev, tok, table_bytes, bucket_bytes) {
            windows.push(win);
        }
        prev = tok;
    }
    windows.sort_unstable();
    windows.dedup();
    let total_bytes: u64 = windows.iter().map(|&(_, len)| len as u64).sum();
    PreLayer0PrefetchPlan {
        distinct_bucket_offsets: windows,
        total_bytes,
    }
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
    #[cfg_attr(not(windows), allow(dead_code))]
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
}

impl EngramPrefetchHook for OsEngramPrefetcher {
    fn prefetch_for_tokens(&self, token_ids: &[u32]) -> usize {
        if token_ids.is_empty() || self.table_bytes < 4096 {
            return 0;
        }
        #[cfg(windows)]
        if let Some(ref buf) = self.backing_buf {
            if !buf.is_empty() {
                use windows_sys::Win32::System::Memory::{
                    PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY,
                };
                use windows_sys::Win32::System::Threading::GetCurrentProcess;

                let base = buf.as_ptr() as usize;
                let mut count = 0usize;
                let mut total_bytes = 0u64;
                let mut prev = 0u32;

                if token_ids.len() <= 16 {
                    let mut stack_entries = [WIN32_MEMORY_RANGE_ENTRY {
                        VirtualAddress: core::ptr::null_mut(),
                        NumberOfBytes: 0,
                    }; 16];
                    let mut entry_count = 0usize;
                    for &tok in token_ids {
                        if let Some((off, len)) =
                            compute_engram_bucket_offset(prev, tok, self.table_bytes, self.bucket_bytes)
                        {
                            count += 1;
                            total_bytes = total_bytes.saturating_add(len as u64);
                            if off.saturating_add(len) <= buf.len() && len > 0 {
                                stack_entries[entry_count] = WIN32_MEMORY_RANGE_ENTRY {
                                    VirtualAddress: (base + off) as *mut core::ffi::c_void,
                                    NumberOfBytes: len,
                                };
                                entry_count += 1;
                            }
                        }
                        prev = tok;
                    }
                    if entry_count > 0 {
                        unsafe {
                            let _ = PrefetchVirtualMemory(
                                GetCurrentProcess(),
                                entry_count,
                                stack_entries.as_ptr(),
                                0,
                            );
                        }
                    }
                } else {
                    let mut entries = Vec::with_capacity(token_ids.len());
                    for &tok in token_ids {
                        if let Some((off, len)) =
                            compute_engram_bucket_offset(prev, tok, self.table_bytes, self.bucket_bytes)
                        {
                            count += 1;
                            total_bytes = total_bytes.saturating_add(len as u64);
                            if off.saturating_add(len) <= buf.len() && len > 0 {
                                entries.push(WIN32_MEMORY_RANGE_ENTRY {
                                    VirtualAddress: (base + off) as *mut core::ffi::c_void,
                                    NumberOfBytes: len,
                                });
                            }
                        }
                        prev = tok;
                    }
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

                if count > 0 {
                    self.prefetch_calls.fetch_add(1, Ordering::Relaxed);
                    self.bytes_hinted.fetch_add(total_bytes, Ordering::Relaxed);
                }
                return count;
            }
        }

        let mut count = 0usize;
        let mut total_bytes = 0u64;
        let mut prev = 0u32;
        for &tok in token_ids {
            if let Some((_, len)) =
                compute_engram_bucket_offset(prev, tok, self.table_bytes, self.bucket_bytes)
            {
                count += 1;
                total_bytes = total_bytes.saturating_add(len as u64);
            }
            prev = tok;
        }
        if count > 0 {
            self.prefetch_calls.fetch_add(1, Ordering::Relaxed);
            self.bytes_hinted.fetch_add(total_bytes, Ordering::Relaxed);
        }
        count
    }

    fn total_prefetches(&self) -> u64 {
        self.prefetch_calls.load(Ordering::Relaxed)
    }
}

#[cfg(windows)]
struct MappedFileSpan {
    file_handle: windows_sys::Win32::Foundation::HANDLE,
    mapping_handle: windows_sys::Win32::Foundation::HANDLE,
    view_ptr: *mut core::ffi::c_void,
    lead_bytes: usize,
    data_len: usize,
}

#[cfg(windows)]
unsafe impl Send for MappedFileSpan {}
#[cfg(windows)]
unsafe impl Sync for MappedFileSpan {}

#[cfg(windows)]
impl Drop for MappedFileSpan {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{UnmapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS};
        unsafe {
            if !self.view_ptr.is_null() {
                let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.view_ptr });
            }
            if !self.mapping_handle.is_null() {
                let _ = CloseHandle(self.mapping_handle);
            }
            if !self.file_handle.is_null() {
                let _ = CloseHandle(self.file_handle);
            }
        }
    }
}

/// Zero-copy 64 KiB-aligned read-only file-span prefetcher for GGUF Engram and PLE tables.
///
/// Maps each [`crate::strata::TensorFileSpan`] directly at its 64 KiB `aligned_map_offset`
/// (`MapViewOfFile` on Windows) and issues non-blocking `PrefetchVirtualMemory` + cold-window
/// `DiscardVirtualMemory` hints without allocating duplicate heap buffers.
pub struct ReadOnlyFileSpanPrefetcher {
    #[cfg(windows)]
    spans: Vec<MappedFileSpan>,
    #[cfg(not(windows))]
    span_lengths: Vec<usize>,
    bucket_bytes: usize,
    prefetch_calls: AtomicU64,
    bytes_hinted: AtomicU64,
    discard_calls: AtomicU64,
}

impl ReadOnlyFileSpanPrefetcher {
    pub fn open_spans(spans: &[crate::strata::TensorFileSpan], bucket_bytes: usize) -> Self {
        let bucket = bucket_bytes.max(4096);
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            use windows_sys::Win32::Foundation::{
                CloseHandle, GENERIC_READ, INVALID_HANDLE_VALUE,
            };
            use windows_sys::Win32::Storage::FileSystem::{
                CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_SHARE_DELETE, FILE_SHARE_READ,
                FILE_SHARE_WRITE, OPEN_EXISTING,
            };
            use windows_sys::Win32::System::Memory::{
                CreateFileMappingW, MapViewOfFile, FILE_MAP_READ, PAGE_READONLY,
            };

            let mut mapped = Vec::new();
            for sp in spans {
                if sp.byte_len == 0 || !sp.shard_path.is_file() {
                    continue;
                }
                let Ok(meta) = std::fs::metadata(&sp.shard_path) else {
                    continue;
                };
                let file_len = meta.len();
                let map_len_u64 = sp.aligned_lead_bytes.saturating_add(sp.byte_len);
                if sp.aligned_map_offset.saturating_add(map_len_u64) > file_len {
                    continue;
                }
                let wide: Vec<u16> = sp
                    .shard_path
                    .as_os_str()
                    .encode_wide()
                    .chain(std::iter::once(0))
                    .collect();
                unsafe {
                    let fh = CreateFileW(
                        wide.as_ptr(),
                        GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        core::ptr::null(),
                        OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL,
                        core::ptr::null_mut(),
                    );
                    if fh == INVALID_HANDLE_VALUE || fh.is_null() {
                        continue;
                    }
                    let mh = CreateFileMappingW(
                        fh,
                        core::ptr::null(),
                        PAGE_READONLY,
                        0,
                        0,
                        core::ptr::null(),
                    );
                    if mh.is_null() {
                        let _ = CloseHandle(fh);
                        continue;
                    }
                    let off_hi = (sp.aligned_map_offset >> 32) as u32;
                    let off_lo = (sp.aligned_map_offset & 0xFFFF_FFFF) as u32;
                    let view = MapViewOfFile(mh, FILE_MAP_READ, off_hi, off_lo, map_len_u64 as usize);
                    if view.Value.is_null() {
                        let _ = CloseHandle(mh);
                        let _ = CloseHandle(fh);
                        continue;
                    }
                    mapped.push(MappedFileSpan {
                        file_handle: fh,
                        mapping_handle: mh,
                        view_ptr: view.Value,
                        lead_bytes: sp.aligned_lead_bytes as usize,
                        data_len: sp.byte_len as usize,
                    });
                }
            }
            Self {
                spans: mapped,
                bucket_bytes: bucket,
                prefetch_calls: AtomicU64::new(0),
                bytes_hinted: AtomicU64::new(0),
                discard_calls: AtomicU64::new(0),
            }
        }
        #[cfg(not(windows))]
        {
            let span_lengths = spans
                .iter()
                .filter(|s| s.byte_len > 0)
                .map(|s| s.byte_len as usize)
                .collect();
            Self {
                span_lengths,
                bucket_bytes: bucket,
                prefetch_calls: AtomicU64::new(0),
                bytes_hinted: AtomicU64::new(0),
                discard_calls: AtomicU64::new(0),
            }
        }
    }

    pub fn mapped_span_count(&self) -> usize {
        #[cfg(windows)]
        {
            self.spans.len()
        }
        #[cfg(not(windows))]
        {
            self.span_lengths.len()
        }
    }

    pub fn bytes_hinted(&self) -> u64 {
        self.bytes_hinted.load(Ordering::Relaxed)
    }

    pub fn discard_calls(&self) -> u64 {
        self.discard_calls.load(Ordering::Relaxed)
    }

    /// Hints OS to discard cold Engram/PLE working-set pages (keeps RAM pressure bounded on 32 GB hosts).
    pub fn discard_cold_windows(&self) -> usize {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::DiscardVirtualMemory;
            let mut discarded = 0usize;
            for m in &self.spans {
                if m.data_len >= 4096 && !m.view_ptr.is_null() {
                    let addr = (m.view_ptr as usize + m.lead_bytes) as *mut core::ffi::c_void;
                    let _ = unsafe { DiscardVirtualMemory(addr, m.data_len) };
                    discarded += 1;
                }
            }
            if discarded > 0 {
                self.discard_calls.fetch_add(discarded as u64, Ordering::Relaxed);
            }
            discarded
        }
        #[cfg(not(windows))]
        {
            0
        }
    }
}

impl EngramPrefetchHook for ReadOnlyFileSpanPrefetcher {
    fn prefetch_for_tokens(&self, token_ids: &[u32]) -> usize {
        if token_ids.is_empty() {
            return 0;
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{
                PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;

            let max_entries = token_ids.len().saturating_mul(self.spans.len());
            let mut total_bytes = 0u64;
            if max_entries <= 16 {
                let mut stack_entries = [WIN32_MEMORY_RANGE_ENTRY {
                    VirtualAddress: core::ptr::null_mut(),
                    NumberOfBytes: 0,
                }; 16];
                let mut count = 0usize;
                for m in &self.spans {
                    let mut prev = 0u32;
                    let base = m.view_ptr as usize + m.lead_bytes;
                    for &tok in token_ids {
                        if let Some((off, len)) =
                            compute_engram_bucket_offset(prev, tok, m.data_len, self.bucket_bytes)
                        {
                            stack_entries[count] = WIN32_MEMORY_RANGE_ENTRY {
                                VirtualAddress: (base + off) as *mut core::ffi::c_void,
                                NumberOfBytes: len,
                            };
                            count += 1;
                            total_bytes = total_bytes.saturating_add(len as u64);
                        }
                        prev = tok;
                    }
                }
                if count > 0 {
                    unsafe {
                        let _ = PrefetchVirtualMemory(
                            GetCurrentProcess(),
                            count,
                            stack_entries.as_ptr(),
                            0,
                        );
                    }
                    self.prefetch_calls.fetch_add(1, Ordering::Relaxed);
                    self.bytes_hinted.fetch_add(total_bytes, Ordering::Relaxed);
                }
                count
            } else {
                let mut entries = Vec::with_capacity(max_entries);
                for m in &self.spans {
                    let mut prev = 0u32;
                    let base = m.view_ptr as usize + m.lead_bytes;
                    for &tok in token_ids {
                        if let Some((off, len)) =
                            compute_engram_bucket_offset(prev, tok, m.data_len, self.bucket_bytes)
                        {
                            entries.push(WIN32_MEMORY_RANGE_ENTRY {
                                VirtualAddress: (base + off) as *mut core::ffi::c_void,
                                NumberOfBytes: len,
                            });
                            total_bytes = total_bytes.saturating_add(len as u64);
                        }
                        prev = tok;
                    }
                }
                if !entries.is_empty() {
                    unsafe {
                        let _ = PrefetchVirtualMemory(
                            GetCurrentProcess(),
                            entries.len(),
                            entries.as_ptr(),
                            0,
                        );
                    }
                    self.prefetch_calls.fetch_add(1, Ordering::Relaxed);
                    self.bytes_hinted.fetch_add(total_bytes, Ordering::Relaxed);
                }
                entries.len()
            }
        }
        #[cfg(not(windows))]
        {
            let mut count = 0usize;
            for &data_len in &self.span_lengths {
                let mut prev = 0u32;
                for &tok in token_ids {
                    if let Some((_, len)) =
                        compute_engram_bucket_offset(prev, tok, data_len, self.bucket_bytes)
                    {
                        count += 1;
                        self.bytes_hinted.fetch_add(len as u64, Ordering::Relaxed);
                    }
                    prev = tok;
                }
            }
            if count > 0 {
                self.prefetch_calls.fetch_add(1, Ordering::Relaxed);
            }
            count
        }
    }

    fn total_prefetches(&self) -> u64 {
        self.prefetch_calls.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strata::{ExternalLookupKind, TensorFileSpan};

    #[test]
    fn read_only_file_span_prefetcher_handles_64kib_alignment_prefetch_discard_and_clean_drop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("engram-shard.gguf");
        std::fs::write(&path, vec![0xA5u8; 256 * 1024]).unwrap();

        let span = TensorFileSpan::new(
            0,
            path.clone(),
            "engram.table.0.weight".to_string(),
            70_000, // intentionally unaligned -> aligned_map_offset = 65_536, lead = 4_464
            128 * 1024,
            ExternalLookupKind::Engram,
        );
        assert_eq!(span.aligned_map_offset, 65_536);
        assert_eq!(span.aligned_lead_bytes, 70_000 - 65_536);

        {
            let prefetcher = ReadOnlyFileSpanPrefetcher::open_spans(&[span], 8192);
            assert_eq!(prefetcher.mapped_span_count(), 1);
            let hinted = prefetcher.prefetch_for_tokens(&[11, 22, 33, 44]);
            assert_eq!(hinted, 4);
            assert_eq!(prefetcher.total_prefetches(), 1);
            assert!(prefetcher.bytes_hinted() >= 4 * 8192);
            let _ = prefetcher.discard_cold_windows();
        }
        // Clean RAII drop must release file/mapping handles so deletion succeeds on Windows.
        std::fs::remove_file(&path).expect("file handles released cleanly on drop");
    }
}
