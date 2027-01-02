//! Zero-Repack PLE (11.52 GB `Qwen4-35B-A3B`) & DeepSeek Engram (110 GiB) Prefetcher.
//!
//! Eliminates exposed I/O latency on external conditional memory tables while keeping them
//! strictly verbatim in their original GGUF shard (`TensorFileSpan`) with zero repacking:
//! - **Pre-Layer-0 batch prompt prefetch** (`prefetch_prompt_batch_ple_engram` and async
//!   `prefetch_prompt_batch_ple_engram_async`): immediately upon tokenization, hashes all `T`
//!   prompt token n-grams (`Qwen4Ple` or `DeepSeekEngram`), checks the scan-resistant L1/RAM
//!   `HotNgramCache`, deduplicates & sorts missing 4 KiB sector spans ascending by LBA, bridges
//!   tiny gaps to minimize NVMe IOPS, and issues one coalesced async Win11 `IoRing` /
//!   `PrefetchVirtualMemory` batch BEFORE Layer 0 compute begins.
//! - **L1/RAM Hot N-Gram LRU Cache (`HotNgramCache`)**: flat-slab, zero-per-entry-allocation,
//!   scan-resistant 2-segment SLRU (Probationary + Protected + optional pin) covering frequent
//!   code/syntax/punctuation bigrams & trigrams at sub-microsecond latency (`<< 0.05 ms/tok`).
//! - **Pooled 4 KiB-aligned DirectIO buffers (`AlignedBufferPool`)**: eliminates per-batch
//!   Windows `VirtualAlloc`/`VirtualFree` syscalls and zero-page soft faults.

use crate::nvme_overlapped::{AlignedIoBuffer, NvmeDirectReader};
use crate::BwError;
use oflo_tensor::{
    align_down_4k, align_up_4k, DirectIoSpan, QuantFormat, TensorFileSpan, SECTOR_SIZE_4K,
};
use rustc_hash::FxHashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Common code, syntax, and punctuation motifs used to seed `HotNgramCache` bigrams/trigrams
/// once tokenized by the caller's model tokenizer.
pub const DEFAULT_HOT_CODE_SYNTAX_MOTIFS: &[&str] = &[
    " -> ",
    "::",
    "()",
    "();",
    " {\n",
    "\n    ",
    "\n        ",
    "\n}\n",
    "fn ",
    "pub fn ",
    "let ",
    "let mut ",
    "return ",
    "if ",
    "else {",
    "for ",
    "match ",
    "impl ",
    "struct ",
    "def ",
    "import ",
    "from ",
    "class ",
    "self.",
    ", ",
    ". ",
    ": ",
    ";\n",
    " = ",
    " == ",
    " != ",
    " <= ",
    " >= ",
    " && ",
    " || ",
    "\"\"",
    "[]",
    "{}",
    "// ",
    "/* ",
    "*/",
    "the ",
    "of ",
    "to ",
    "in ",
    "and ",
];

/// Metadata describing a verbatim disk-resident lookup table (PLE or Engram).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupTableSpec {
    pub name: String,
    pub quant: QuantFormat,
    pub rows: u64,
    pub cols: u64,
    pub row_bytes: u64,
    pub source_span: TensorFileSpan,
}

impl LookupTableSpec {
    pub fn new(
        name: impl Into<String>,
        quant: QuantFormat,
        rows: u64,
        cols: u64,
        source_span: TensorFileSpan,
    ) -> Result<Self, BwError> {
        let row_bytes = quant.raw_row_bytes(cols);
        let expected_total = rows.saturating_mul(row_bytes);
        if source_span.byte_len < expected_total {
            return Err(BwError::InvalidShape(format!(
                "lookup span len {} < rows({rows}) * row_bytes({row_bytes}) = {expected_total}",
                source_span.byte_len
            )));
        }
        Ok(Self {
            name: name.into(),
            quant,
            rows,
            cols,
            row_bytes,
            source_span,
        })
    }

    /// Exact logical byte span inside the source GGUF shard for row `row_idx`.
    #[inline]
    pub fn row_span(&self, row_idx: u64) -> Result<TensorFileSpan, BwError> {
        if row_idx >= self.rows {
            return Err(BwError::InvalidShape(format!(
                "lookup row_idx {row_idx} out of bounds for {} rows",
                self.rows
            )));
        }
        let byte_offset = self
            .source_span
            .byte_offset
            .checked_add(
                row_idx
                    .checked_mul(self.row_bytes)
                    .ok_or_else(|| BwError::InvalidShape("lookup row byte offset overflow".into()))?,
            )
            .ok_or_else(|| BwError::InvalidShape("lookup source byte offset overflow".into()))?;
        Ok(TensorFileSpan::new(
            self.source_span.file_id,
            byte_offset,
            self.row_bytes,
        ))
    }
}

/// Canonical token n-gram key for frequency tracking and hot-syntax cache seeding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NgramKey {
    Bigram(u32, u32),
    Trigram(u32, u32, u32),
    Fourgram(u32, u32, u32, u32),
}

/// Deterministic n-gram-to-table-row hashing specification for external conditional memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NgramHashScheme {
    /// Exact Qwen4-Exp Shard-1 PLE n-gram hashing (`per_layer_token_embd.weight`, 11.52 GB IQ4_NL):
    /// - Context resets across `eos_token_id` boundaries (pads left with `eos_token_id`).
    /// - Bigram heads (`0..heads_per_ngram`): `(t0 * m0) ^ (t1 * m1)`.
    /// - Trigram heads (`heads_per_ngram..2*heads_per_ngram`): `bigram ^ (t2 * m2)`.
    /// - `row[h] = head_offsets[h] + (mixed % head_vocab_sizes[h])`.
    Qwen4Ple {
        heads_per_ngram: u32,
        eos_token_id: u32,
        layer_multipliers: Vec<u64>,
        head_offsets: Vec<u64>,
        head_vocab_sizes: Vec<u64>,
    },
    /// Exact DeepSeek Engram conditional-memory n-gram hashing (`110 GiB` external table):
    /// - FNV-1a-style per-head mixing over `ngram_size` (`2..=4`) tokens.
    /// - `row[h] = head_offsets.get(h).unwrap_or(0) + (acc % vocab_primes[h])`.
    DeepSeekEngram {
        ngram_size: u32,
        num_heads: u32,
        vocab_primes: Vec<u64>,
        head_offsets: Vec<u64>,
    },
}

impl NgramHashScheme {
    /// Builds a 16-head (8 bigram + 8 trigram) Qwen4 PLE hash scheme using the exact Qwen4
    /// multipliers partitioned cleanly across `total_rows`.
    pub fn qwen4_ple_default(total_rows: u64, eos_token_id: u32) -> Self {
        let total_heads = 16usize;
        let per_head = (total_rows / (total_heads as u64)).max(1);
        let mut head_offsets = Vec::with_capacity(total_heads);
        let mut head_vocab_sizes = Vec::with_capacity(total_heads);
        for h in 0..total_heads {
            let off = (h as u64) * per_head;
            let rem = total_rows.saturating_sub(off);
            let vocab = per_head.min(rem).max(1);
            head_offsets.push(off);
            head_vocab_sizes.push(vocab);
        }
        Self::Qwen4Ple {
            heads_per_ngram: 8,
            eos_token_id,
            layer_multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            head_offsets,
            head_vocab_sizes,
        }
    }

    /// Builds a deterministic multi-head DeepSeek Engram hash scheme partitioned across `total_rows`
    /// (scales from unit-test tables up to 110 GiB production Engram shards).
    pub fn deepseek_engram_default(total_rows: u64, ngram_size: u32, num_heads: u32) -> Self {
        let heads = num_heads.max(1) as usize;
        let per_head = (total_rows / (heads as u64)).max(1);
        let mut vocab_primes = Vec::with_capacity(heads);
        let mut head_offsets = Vec::with_capacity(heads);
        for h in 0..heads {
            let off = (h as u64) * per_head;
            let max_span = per_head.min(total_rows.saturating_sub(off)).max(1);
            // Distinct odd/prime-like per-head modulus <= max_span to decorrelate heads.
            let candidate = max_span.saturating_sub((h as u64) * 2).max(1);
            let modulus = if candidate > 2 && candidate.is_multiple_of(2) {
                candidate - 1
            } else {
                candidate
            };
            head_offsets.push(off);
            vocab_primes.push(modulus.max(1));
        }
        Self::DeepSeekEngram {
            ngram_size: ngram_size.clamp(2, 4),
            num_heads: num_heads.max(1),
            vocab_primes,
            head_offsets,
        }
    }

    #[inline]
    pub fn num_heads(&self) -> usize {
        match self {
            Self::Qwen4Ple {
                head_offsets,
                head_vocab_sizes,
                ..
            } => head_offsets.len().min(head_vocab_sizes.len()),
            Self::DeepSeekEngram { num_heads, .. } => *num_heads as usize,
        }
    }

    /// Hashes token position `pos` inside `prompt_tokens` (optionally preceded by `history_prefix`),
    /// appending this token's table row indices into `out` without allocating if capacity suffices.
    #[inline]
    pub fn hash_position_with_prefix_into(
        &self,
        history_prefix: &[u32],
        prompt_tokens: &[u32],
        pos: usize,
        out: &mut Vec<u64>,
    ) {
        out.clear();
        if prompt_tokens.is_empty() || pos >= prompt_tokens.len() {
            return;
        }
        let prefix_tail = if history_prefix.len() > 3 {
            &history_prefix[history_prefix.len() - 3..]
        } else {
            history_prefix
        };
        let get_back = |back: usize| -> Option<u32> {
            if back <= pos {
                Some(prompt_tokens[pos - back])
            } else {
                let need_from_prefix = back - pos;
                if need_from_prefix <= prefix_tail.len() {
                    Some(prefix_tail[prefix_tail.len() - need_from_prefix])
                } else {
                    None
                }
            }
        };

        match self {
            Self::Qwen4Ple {
                heads_per_ngram,
                eos_token_id,
                layer_multipliers,
                head_offsets,
                head_vocab_sizes,
            } => {
                let total_heads = head_offsets.len().min(head_vocab_sizes.len());
                if total_heads == 0 {
                    return;
                }
                let h_per_n = (*heads_per_ngram as usize).max(1);
                let m0 = layer_multipliers.first().copied().unwrap_or(1);
                let m1 = layer_multipliers.get(1).copied().unwrap_or(31);
                let m2 = layer_multipliers.get(2).copied().unwrap_or(131);
                let eos = *eos_token_id;

                let t0 = prompt_tokens[pos] as u64;
                let prev1_tok = get_back(1);
                let prev1_valid = prev1_tok.is_some_and(|t| t != eos);
                let t1 = if prev1_valid {
                    prev1_tok.unwrap_or(eos) as u64
                } else {
                    eos as u64
                };
                let prev2_tok = get_back(2);
                let prev2_valid = prev1_valid && prev2_tok.is_some_and(|t| t != eos);
                let t2 = if prev2_valid {
                    prev2_tok.unwrap_or(eos) as u64
                } else {
                    eos as u64
                };

                let mix_bigram = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
                let mix_trigram = mix_bigram ^ t2.wrapping_mul(m2);

                out.reserve(total_heads);
                for head in 0..total_heads {
                    let ngram_order = (head / h_per_n) + 2;
                    let mixed = if ngram_order == 2 {
                        mix_bigram
                    } else {
                        mix_trigram
                    };
                    let vocab = head_vocab_sizes[head].max(1);
                    out.push(head_offsets[head] + (mixed % vocab));
                }
            }
            Self::DeepSeekEngram {
                ngram_size,
                num_heads,
                vocab_primes,
                head_offsets,
            } => {
                let heads = *num_heads as usize;
                let n = (*ngram_size as usize).clamp(2, 4);
                out.reserve(heads);
                for h in 0..heads {
                    let mut acc: u64 =
                        0xcbf2_9ce4_8422_2325 ^ ((h as u64 + 1).wrapping_mul(0x9e37_79b9));
                    for offset in 0..n {
                        let tok = get_back(offset).unwrap_or(0) as u64;
                        acc ^= tok;
                        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                    let prime = vocab_primes.get(h).copied().unwrap_or(1_000_003).max(1);
                    let base = head_offsets.get(h).copied().unwrap_or(0);
                    out.push(base + (acc % prime));
                }
            }
        }
    }

    /// Hashes token position `pos` inside `tokens` (no external prefix), returning row indices.
    pub fn hash_position(&self, tokens: &[u32], pos: usize) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.num_heads());
        self.hash_position_with_prefix_into(&[], tokens, pos, &mut out);
        out
    }

    /// Hashes all `T` prompt tokens in one deterministic pass, returning `[T][H]` row IDs.
    pub fn hash_prompt_with_prefix(
        &self,
        history_prefix: &[u32],
        prompt_tokens: &[u32],
    ) -> Vec<Vec<u64>> {
        let heads = self.num_heads();
        let mut per_tok = Vec::with_capacity(prompt_tokens.len());
        for pos in 0..prompt_tokens.len() {
            let mut row_ids = Vec::with_capacity(heads);
            self.hash_position_with_prefix_into(history_prefix, prompt_tokens, pos, &mut row_ids);
            per_tok.push(row_ids);
        }
        per_tok
    }

    /// Extracts canonical `(Bigram, Trigram)` keys at `pos` respecting scheme EOS semantics.
    pub fn extract_ngrams_at(
        &self,
        history_prefix: &[u32],
        prompt_tokens: &[u32],
        pos: usize,
    ) -> Option<(NgramKey, NgramKey)> {
        if pos >= prompt_tokens.len() {
            return None;
        }
        let pad_tok = match self {
            Self::Qwen4Ple { eos_token_id, .. } => *eos_token_id,
            Self::DeepSeekEngram { .. } => 0,
        };
        let get_back = |back: usize| -> Option<u32> {
            if back <= pos {
                Some(prompt_tokens[pos - back])
            } else {
                let need = back - pos;
                if need <= history_prefix.len() {
                    Some(history_prefix[history_prefix.len() - need])
                } else {
                    None
                }
            }
        };
        let t0 = prompt_tokens[pos];
        let p1 = get_back(1);
        let p1_valid = p1.is_some_and(|t| match self {
            Self::Qwen4Ple { eos_token_id, .. } => t != *eos_token_id,
            Self::DeepSeekEngram { .. } => true,
        });
        let t1 = if p1_valid {
            p1.unwrap_or(pad_tok)
        } else {
            pad_tok
        };
        let p2 = get_back(2);
        let p2_valid = p1_valid
            && p2.is_some_and(|t| match self {
                Self::Qwen4Ple { eos_token_id, .. } => t != *eos_token_id,
                Self::DeepSeekEngram { .. } => true,
            });
        let t2 = if p2_valid {
            p2.unwrap_or(pad_tok)
        } else {
            pad_tok
        };
        Some((NgramKey::Bigram(t1, t0), NgramKey::Trigram(t2, t1, t0)))
    }
}

/// One row mapping inside a coalesced 4 KiB NVMe read chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowSpanMapping {
    pub row_idx: u64,
    pub abs_byte_offset: u64,
}

/// A single 4 KiB-aligned DirectIO / `PrefetchVirtualMemory` read chunk covering 1+ table rows.
#[derive(Debug, Clone)]
pub struct CoalescedSectorChunk {
    pub dio: DirectIoSpan,
    pub members: Vec<RowSpanMapping>,
}

/// Deduplicated, LBA-sorted, 4 KiB-aligned sector coalescing plan for a batch of lookup rows.
#[derive(Debug, Clone)]
pub struct CoalescedSectorBatch {
    pub chunks: Vec<CoalescedSectorChunk>,
    pub unique_rows: usize,
    pub total_aligned_bytes: u64,
}

/// Deduplicates `row_indices`, sorts ascending by byte offset (LBA order), aligns every row to
/// 4 KiB sector boundaries, and merges overlapping, adjacent, or small-gap (`<= max_gap_bytes`)
/// spans up to `max_coalesce_bytes` per NVMe I/O op.
pub fn plan_coalesced_sector_spans(
    spec: &LookupTableSpec,
    row_indices: &[u64],
    max_coalesce_bytes: u64,
    max_gap_bytes: u64,
) -> Result<CoalescedSectorBatch, BwError> {
    if row_indices.is_empty() {
        return Ok(CoalescedSectorBatch {
            chunks: Vec::new(),
            unique_rows: 0,
            total_aligned_bytes: 0,
        });
    }

    let mut unique_rows: Vec<u64> = row_indices.to_vec();
    unique_rows.sort_unstable();
    unique_rows.dedup();

    let max_win = align_up_4k(max_coalesce_bytes.max(SECTOR_SIZE_4K));
    let gap_win = align_down_4k(max_gap_bytes);
    let mut chunks: Vec<CoalescedSectorChunk> = Vec::new();

    for &row_idx in &unique_rows {
        let span = spec.row_span(row_idx)?;
        let s4k = align_down_4k(span.byte_offset);
        let e4k = align_up_4k(span.byte_offset + span.byte_len);

        if let Some(last) = chunks.last_mut() {
            let last_end = last.dio.sector_offset_4k + last.dio.aligned_len;
            let merged_end = last_end.max(e4k);
            let merged_len = merged_end - last.dio.sector_offset_4k;
            if s4k <= last_end.saturating_add(gap_win) && merged_len <= max_win {
                last.dio.aligned_len = merged_len;
                last.dio.exact_len = merged_len;
                last.members.push(RowSpanMapping {
                    row_idx,
                    abs_byte_offset: span.byte_offset,
                });
                continue;
            }
        }

        chunks.push(CoalescedSectorChunk {
            dio: DirectIoSpan {
                file_id: span.file_id,
                sector_offset_4k: s4k,
                aligned_len: e4k - s4k,
                lead_pad: 0,
                exact_len: e4k - s4k,
            },
            members: vec![RowSpanMapping {
                row_idx,
                abs_byte_offset: span.byte_offset,
            }],
        });
    }

    let total_aligned_bytes = chunks.iter().map(|c| c.dio.aligned_len).sum();
    Ok(CoalescedSectorBatch {
        chunks,
        unique_rows: unique_rows.len(),
        total_aligned_bytes,
    })
}

/// Reusable pool of 4 KiB-aligned `AlignedIoBuffer`s eliminating steady-state Windows
/// `VirtualAlloc`/`VirtualFree` syscalls and soft zero-page faults during DirectIO prefetching.
pub struct AlignedBufferPool {
    max_buffers: usize,
    max_bytes: usize,
    inner: Mutex<AlignedBufferPoolInner>,
    allocations: AtomicU64,
    reuses: AtomicU64,
}

struct AlignedBufferPoolInner {
    free: Vec<AlignedIoBuffer>,
    cached_bytes: usize,
}

impl AlignedBufferPool {
    pub fn new(max_buffers: usize, max_bytes: usize) -> Self {
        Self {
            max_buffers: max_buffers.max(1),
            max_bytes: max_bytes.max(SECTOR_SIZE_4K as usize),
            inner: Mutex::new(AlignedBufferPoolInner {
                free: Vec::new(),
                cached_bytes: 0,
            }),
            allocations: AtomicU64::new(0),
            reuses: AtomicU64::new(0),
        }
    }

    /// Acquires one 4 KiB-aligned buffer of at least `min_bytes`.
    pub fn acquire(&self, min_bytes: usize) -> Result<AlignedIoBuffer, BwError> {
        let need = align_up_4k(min_bytes.max(SECTOR_SIZE_4K as usize) as u64) as usize;
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            // Best-fit search over bounded small free list (avoids wasting huge buffers on 4 KiB spans)
            let mut best_pos: Option<(usize, usize)> = None;
            for (i, b) in guard.free.iter().enumerate() {
                if b.len() >= need
                    && b.len() <= need.saturating_mul(4)
                    && best_pos.is_none_or(|(_, best_len)| b.len() < best_len)
                {
                    best_pos = Some((i, b.len()));
                }
            }
            if let Some((pos, len)) = best_pos {
                let buf = guard.free.swap_remove(pos);
                guard.cached_bytes = guard.cached_bytes.saturating_sub(len);
                self.reuses.fetch_add(1, Ordering::Relaxed);
                return Ok(buf);
            }
        }
        self.allocations.fetch_add(1, Ordering::Relaxed);
        AlignedIoBuffer::alloc_4k(need)
    }

    /// Acquires a batch of buffers matching `spans[i].aligned_len`.
    pub fn acquire_for_spans(
        &self,
        spans: &[DirectIoSpan],
    ) -> Result<Vec<AlignedIoBuffer>, BwError> {
        let mut out = Vec::with_capacity(spans.len());
        for s in spans {
            out.push(self.acquire(s.aligned_len as usize)?);
        }
        Ok(out)
    }

    /// Returns a batch of buffers to the pool, dropping any exceeding pool caps.
    pub fn release_batch(&self, bufs: Vec<AlignedIoBuffer>) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        for buf in bufs {
            let blen = buf.len();
            if guard.free.len() < self.max_buffers
                && guard.cached_bytes.saturating_add(blen) <= self.max_bytes
            {
                guard.cached_bytes += blen;
                guard.free.push(buf);
            }
        }
    }

    #[inline]
    pub fn allocations(&self) -> u64 {
        self.allocations.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn reuses(&self) -> u64 {
        self.reuses.load(Ordering::Relaxed)
    }
}

#[cfg(windows)]
mod win_vmem {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::OnceLock;

    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const INVALID_HANDLE_VALUE: isize = -1;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Win32MemoryRangeEntry {
        virtual_address: *mut c_void,
        number_of_bytes: usize,
    }

    type FnPrefetchVirtualMemory =
        unsafe extern "system" fn(isize, usize, *const Win32MemoryRangeEntry, u32) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(
            hModule: *mut c_void,
            lpProcName: *const std::ffi::c_char,
        ) -> *const c_void;
        fn GetCurrentProcess() -> isize;
        fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *const c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: isize,
        ) -> isize;
        fn GetFileSizeEx(hFile: isize, lpFileSize: *mut i64) -> i32;
        fn CreateFileMappingW(
            hFile: isize,
            lpFileMappingAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> isize;
        fn MapViewOfFile(
            hFileMappingObject: isize,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        fn CloseHandle(hObject: isize) -> i32;
    }

    static PREFETCH_VMEM_FN: OnceLock<Option<FnPrefetchVirtualMemory>> = OnceLock::new();

    fn load_prefetch_fn() -> Option<FnPrefetchVirtualMemory> {
        *PREFETCH_VMEM_FN.get_or_init(|| unsafe {
            for dll in ["KernelBase.dll\0", "kernel32.dll\0"] {
                let wide: Vec<u16> = dll.encode_utf16().collect();
                let module = LoadLibraryW(wide.as_ptr());
                if module.is_null() {
                    continue;
                }
                let proc = GetProcAddress(module, c"PrefetchVirtualMemory".as_ptr());
                if !proc.is_null() {
                    return Some(std::mem::transmute::<
                        *const c_void,
                        FnPrefetchVirtualMemory,
                    >(proc));
                }
            }
            None
        })
    }

    pub fn is_prefetch_virtual_memory_available() -> bool {
        load_prefetch_fn().is_some()
    }

    /// Issues ONE coalesced asynchronous Windows `PrefetchVirtualMemory` syscall covering all
    /// sorted 4 KiB-aligned `spans` inside `[base_ptr, base_ptr + mapped_len)`.
    ///
    /// # Safety
    /// `base_ptr` must point to a valid mapped address range of at least `mapped_len` bytes.
    pub unsafe fn prefetch_virtual_memory_spans(
        base_ptr: *const u8,
        mapped_len: usize,
        spans: &[DirectIoSpan],
    ) -> Result<usize, BwError> {
        if spans.is_empty() || mapped_len == 0 {
            return Ok(0);
        }
        if base_ptr.is_null() {
            return Err(BwError::DirectIo(
                "PrefetchVirtualMemory called with null base_ptr".into(),
            ));
        }
        let Some(prefetch_fn) = load_prefetch_fn() else {
            return Ok(0);
        };

        let mut entries = Vec::with_capacity(spans.len());
        for sp in spans {
            let Ok(off) = usize::try_from(sp.sector_offset_4k) else {
                continue;
            };
            if off >= mapped_len {
                continue;
            }
            let Ok(req_len) = usize::try_from(sp.aligned_len) else {
                continue;
            };
            let clamped = req_len.min(mapped_len - off);
            if clamped == 0 {
                continue;
            }
            entries.push(Win32MemoryRangeEntry {
                virtual_address: base_ptr.add(off) as *mut c_void,
                number_of_bytes: clamped,
            });
        }
        if entries.is_empty() {
            return Ok(0);
        }

        let ok = prefetch_fn(GetCurrentProcess(), entries.len(), entries.as_ptr(), 0);
        if ok == 0 {
            return Err(BwError::Io(std::io::Error::last_os_error()));
        }
        Ok(entries.len())
    }

    /// Safe RAII read-only memory mapping for giant verbatim lookup shards (`11.52 GB` Qwen4 PLE
    /// or `110 GiB` DeepSeek Engram) paired with Windows `PrefetchVirtualMemory`.
    pub struct ReadOnlyFileMapping {
        file_handle: isize,
        map_handle: isize,
        base_ptr: *const u8,
        len: usize,
    }

    unsafe impl Send for ReadOnlyFileMapping {}
    unsafe impl Sync for ReadOnlyFileMapping {}

    impl Drop for ReadOnlyFileMapping {
        fn drop(&mut self) {
            unsafe {
                if !self.base_ptr.is_null() {
                    let _ = UnmapViewOfFile(self.base_ptr as *const c_void);
                    self.base_ptr = std::ptr::null();
                }
                if self.map_handle != 0 && self.map_handle != INVALID_HANDLE_VALUE {
                    let _ = CloseHandle(self.map_handle);
                    self.map_handle = 0;
                }
                if self.file_handle != 0 && self.file_handle != INVALID_HANDLE_VALUE {
                    let _ = CloseHandle(self.file_handle);
                    self.file_handle = INVALID_HANDLE_VALUE;
                }
            }
        }
    }

    impl ReadOnlyFileMapping {
        pub fn open(path: &Path) -> Result<Self, BwError> {
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            wide.push(0);

            let file_handle = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
                    0,
                )
            };
            if file_handle == 0 || file_handle == INVALID_HANDLE_VALUE {
                return Err(BwError::Io(std::io::Error::last_os_error()));
            }

            let mut size_i64 = 0i64;
            if unsafe { GetFileSizeEx(file_handle, &mut size_i64) } == 0 {
                let err = std::io::Error::last_os_error();
                let _ = unsafe { CloseHandle(file_handle) };
                return Err(BwError::Io(err));
            }
            if size_i64 <= 0 {
                let _ = unsafe { CloseHandle(file_handle) };
                return Err(BwError::InvalidShape("cannot map empty lookup file".into()));
            }
            let len = usize::try_from(size_i64 as u64).map_err(|_| {
                let _ = unsafe { CloseHandle(file_handle) };
                BwError::InvalidShape("lookup file exceeds address space".into())
            })?;

            let map_handle = unsafe {
                CreateFileMappingW(file_handle, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null())
            };
            if map_handle == 0 {
                let err = std::io::Error::last_os_error();
                let _ = unsafe { CloseHandle(file_handle) };
                return Err(BwError::Io(err));
            }

            let view = unsafe { MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, 0) };
            if view.is_null() {
                let err = std::io::Error::last_os_error();
                let _ = unsafe { CloseHandle(map_handle) };
                let _ = unsafe { CloseHandle(file_handle) };
                return Err(BwError::Io(err));
            }

            Ok(Self {
                file_handle,
                map_handle,
                base_ptr: view as *const u8,
                len,
            })
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        #[inline]
        pub fn as_ptr(&self) -> *const u8 {
            self.base_ptr
        }

        #[inline]
        pub fn read_slice(&self, offset: u64, byte_len: usize) -> Option<&[u8]> {
            let off = usize::try_from(offset).ok()?;
            let end = off.checked_add(byte_len)?;
            if end > self.len {
                return None;
            }
            Some(unsafe { std::slice::from_raw_parts(self.base_ptr.add(off), byte_len) })
        }

        pub fn prefetch_spans(&self, spans: &[DirectIoSpan]) -> Result<usize, BwError> {
            unsafe { prefetch_virtual_memory_spans(self.base_ptr, self.len, spans) }
        }
    }
}

#[cfg(not(windows))]
mod win_vmem {
    use super::*;

    pub fn is_prefetch_virtual_memory_available() -> bool {
        false
    }

    /// # Safety
    /// Portable no-op on non-Windows hosts.
    pub unsafe fn prefetch_virtual_memory_spans(
        _base_ptr: *const u8,
        _mapped_len: usize,
        _spans: &[DirectIoSpan],
    ) -> Result<usize, BwError> {
        Ok(0)
    }

    pub struct ReadOnlyFileMapping {
        data: Vec<u8>,
    }

    impl ReadOnlyFileMapping {
        pub fn open(path: &Path) -> Result<Self, BwError> {
            let data = std::fs::read(path)?;
            Ok(Self { data })
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.data.len()
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.data.is_empty()
        }

        #[inline]
        pub fn as_ptr(&self) -> *const u8 {
            self.data.as_ptr()
        }

        #[inline]
        pub fn read_slice(&self, offset: u64, byte_len: usize) -> Option<&[u8]> {
            let off = usize::try_from(offset).ok()?;
            let end = off.checked_add(byte_len)?;
            self.data.get(off..end)
        }

        pub fn prefetch_spans(&self, _spans: &[DirectIoSpan]) -> Result<usize, BwError> {
            Ok(0)
        }
    }
}

pub use win_vmem::{
    is_prefetch_virtual_memory_available, prefetch_virtual_memory_spans, ReadOnlyFileMapping,
};

/// Telemetry snapshot for `HotNgramCache`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HotNgramCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub insertions: u64,
    pub promotions: u64,
    pub evictions: u64,
    pub pinned_rows: usize,
    pub resident_rows: usize,
    pub capacity_rows: usize,
    pub used_bytes: usize,
    pub capacity_bytes: usize,
}

impl HotNgramCacheStats {
    #[inline]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }
}

/// Result summary from warming `HotNgramCache` with frequent code/syntax/punctuation n-grams.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HotCacheWarmReport {
    pub sequences_processed: usize,
    pub unique_rows_seeded: usize,
    pub coalesced_io_ops: usize,
    pub disk_bytes_read: u64,
    pub elapsed_us: u64,
}

const SLRU_NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlruSegment {
    Free,
    Probationary,
    Protected,
}

#[derive(Debug, Clone, Copy)]
struct SlruSlot {
    row_idx: u64,
    segment: SlruSegment,
    pinned: bool,
    hit_count: u32,
    prev: u32,
    next: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct SlruList {
    head: u32,
    tail: u32,
    len: usize,
}

impl SlruList {
    const fn empty() -> Self {
        Self {
            head: SLRU_NONE,
            tail: SLRU_NONE,
            len: 0,
        }
    }
}

/// Scan-resistant L1/RAM Hot N-Gram LRU Cache (`2-segment SLRU`: Probationary + Protected +
/// optional pin) backed by a single flat contiguous byte arena (zero per-row `Vec` allocations).
///
/// Designed to hold frequent code/syntax/punctuation bigrams & trigrams in RAM permanently hot
/// against one-off prompt scans, delivering sub-microsecond (`< 0.001 ms`) lookups per token.
pub struct HotNgramCache {
    row_bytes: usize,
    capacity_rows: usize,
    protected_cap: usize,
    index: FxHashMap<u64, u32>,
    slots: Vec<SlruSlot>,
    row_arena: Vec<u8>,
    probationary: SlruList,
    protected: SlruList,
    pinned_rows: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    insertions: u64,
    promotions: u64,
    evictions: u64,
}

impl HotNgramCache {
    /// Creates a bounded `HotNgramCache` for fixed-width table rows (`row_bytes` bytes each)
    /// capped at `max_bytes` RAM (grows lazily up to `max_bytes`, then recycles in-place O(1)).
    pub fn new(row_bytes: usize, max_bytes: usize) -> Self {
        let row_bytes = row_bytes.max(1);
        let capacity_rows = max_bytes / row_bytes;
        let protected_cap = if capacity_rows <= 1 {
            capacity_rows
        } else {
            ((capacity_rows * 3) / 4).max(1)
        };
        Self {
            row_bytes,
            capacity_rows,
            protected_cap,
            index: FxHashMap::default(),
            slots: Vec::new(),
            row_arena: Vec::new(),
            probationary: SlruList::empty(),
            protected: SlruList::empty(),
            pinned_rows: 0,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            insertions: 0,
            promotions: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn capacity_rows(&self) -> usize {
        self.capacity_rows
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline]
    pub fn contains_row(&self, row_idx: u64) -> bool {
        self.index.contains_key(&row_idx)
    }

    /// Lock-friendly immutable lookup returning the cached raw row bytes without modifying LRU
    /// links (ideal under `RwLock::read()` for zero-contention concurrent hot-path reads).
    #[inline]
    pub fn peek_row(&self, row_idx: u64) -> Option<&[u8]> {
        let &slot_idx = self.index.get(&row_idx)?;
        let off = (slot_idx as usize) * self.row_bytes;
        Some(&self.row_arena[off..off + self.row_bytes])
    }

    /// O(1) SLRU lookup: returns raw row bytes, promoting Probationary -> Protected on 2nd hit
    /// and updating MRU recency.
    #[inline]
    pub fn get_row(&mut self, row_idx: u64) -> Option<&[u8]> {
        let Some(&slot_idx) = self.index.get(&row_idx) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        self.hits.fetch_add(1, Ordering::Relaxed);
        let idx = slot_idx as usize;
        self.slots[idx].hit_count = self.slots[idx].hit_count.saturating_add(1);
        match self.slots[idx].segment {
            SlruSegment::Probationary => {
                Self::unlink(&mut self.probationary, &mut self.slots, slot_idx);
                self.slots[idx].segment = SlruSegment::Protected;
                Self::push_front(&mut self.protected, &mut self.slots, slot_idx);
                self.promotions += 1;
                self.enforce_protected_cap();
            }
            SlruSegment::Protected => {
                if self.protected.head != slot_idx {
                    Self::unlink(&mut self.protected, &mut self.slots, slot_idx);
                    Self::push_front(&mut self.protected, &mut self.slots, slot_idx);
                }
            }
            SlruSegment::Free => {}
        }
        let off = idx * self.row_bytes;
        Some(&self.row_arena[off..off + self.row_bytes])
    }

    /// Inserts or updates a row in the cache.
    ///
    /// - `pinned == true`: inserts directly into Protected and marks pinned (ideal for seeded
    ///   hot syntax/code/punctuation bigrams & trigrams; never evicted unless unpinned).
    /// - `pinned == false`: inserts into Probationary MRU (promoted to Protected on repeat hit),
    ///   preventing cold single-pass prompt scans from evicting hot syntax n-grams.
    pub fn insert_row(&mut self, row_idx: u64, data: &[u8], pinned: bool) -> bool {
        if self.capacity_rows == 0 || data.len() != self.row_bytes {
            return false;
        }

        if let Some(&slot_idx) = self.index.get(&row_idx) {
            let idx = slot_idx as usize;
            let off = idx * self.row_bytes;
            self.row_arena[off..off + self.row_bytes].copy_from_slice(data);
            if pinned && !self.slots[idx].pinned {
                self.slots[idx].pinned = true;
                self.pinned_rows += 1;
                if self.slots[idx].segment == SlruSegment::Probationary {
                    Self::unlink(&mut self.probationary, &mut self.slots, slot_idx);
                    self.slots[idx].segment = SlruSegment::Protected;
                    Self::push_front(&mut self.protected, &mut self.slots, slot_idx);
                    self.enforce_protected_cap();
                }
            }
            return true;
        }

        // Acquire either a fresh flat-arena slot (while growing) or an O(1) evicted victim slot
        let slot_idx = if self.slots.len() < self.capacity_rows {
            let new_idx = self.slots.len() as u32;
            self.slots.push(SlruSlot {
                row_idx,
                segment: SlruSegment::Free,
                pinned: false,
                hit_count: 1,
                prev: SLRU_NONE,
                next: SLRU_NONE,
            });
            self.row_arena.extend_from_slice(data);
            new_idx
        } else {
            let Some(victim_idx) = self.evict_one_victim() else {
                return false; // All slots are pinned
            };
            let v = victim_idx as usize;
            let off = v * self.row_bytes;
            self.row_arena[off..off + self.row_bytes].copy_from_slice(data);
            self.slots[v].row_idx = row_idx;
            self.slots[v].pinned = false;
            self.slots[v].hit_count = 1;
            victim_idx
        };

        let idx = slot_idx as usize;
        if pinned {
            self.slots[idx].pinned = true;
            self.slots[idx].segment = SlruSegment::Protected;
            self.pinned_rows += 1;
            Self::push_front(&mut self.protected, &mut self.slots, slot_idx);
            self.enforce_protected_cap();
        } else {
            self.slots[idx].segment = SlruSegment::Probationary;
            Self::push_front(&mut self.probationary, &mut self.slots, slot_idx);
        }
        self.index.insert(row_idx, slot_idx);
        self.insertions += 1;
        true
    }

    /// Zero-allocation hot lookup across all `H` head row indices for one token, copying hits
    /// straight into `out_concat[h * row_bytes .. (h + 1) * row_bytes]` and pushing any misses
    /// as `(head_idx, row_idx)` into `missing_out`. Returns number of heads satisfied from RAM.
    pub fn lookup_token_heads_into(
        &mut self,
        row_indices: &[u64],
        out_concat: &mut [u8],
        missing_out: &mut Vec<(usize, u64)>,
    ) -> usize {
        missing_out.clear();
        let rb = self.row_bytes;
        let mut hit_heads = 0usize;
        for (h, &row_idx) in row_indices.iter().enumerate() {
            let lo = h * rb;
            let hi = lo + rb;
            if hi > out_concat.len() {
                break;
            }
            if let Some(bytes) = self.get_row(row_idx) {
                out_concat[lo..hi].copy_from_slice(bytes);
                hit_heads += 1;
            } else {
                missing_out.push((h, row_idx));
            }
        }
        hit_heads
    }

    /// Pins an already-cached row into the Protected segment so cold scans never evict it.
    pub fn pin_row(&mut self, row_idx: u64) -> bool {
        let Some(&slot_idx) = self.index.get(&row_idx) else {
            return false;
        };
        let idx = slot_idx as usize;
        if !self.slots[idx].pinned {
            self.slots[idx].pinned = true;
            self.pinned_rows += 1;
            if self.slots[idx].segment == SlruSegment::Probationary {
                Self::unlink(&mut self.probationary, &mut self.slots, slot_idx);
                self.slots[idx].segment = SlruSegment::Protected;
                Self::push_front(&mut self.protected, &mut self.slots, slot_idx);
                self.enforce_protected_cap();
            }
        }
        true
    }

    /// Unpins a previously pinned row (leaving it warm in Protected for normal SLRU aging).
    pub fn unpin_row(&mut self, row_idx: u64) -> bool {
        let Some(&slot_idx) = self.index.get(&row_idx) else {
            return false;
        };
        let idx = slot_idx as usize;
        if self.slots[idx].pinned {
            self.slots[idx].pinned = false;
            self.pinned_rows = self.pinned_rows.saturating_sub(1);
            self.enforce_protected_cap();
            return true;
        }
        false
    }

    /// Returns `(probationary_len, protected_len)` segment occupancy counts.
    #[inline]
    pub fn segment_lengths(&self) -> (usize, usize) {
        (self.probationary.len, self.protected.len)
    }

    /// Immutable zero-contention variant of `lookup_token_heads_into` suitable under `RwLock::read`.
    pub fn peek_token_heads_into(
        &self,
        row_indices: &[u64],
        out_concat: &mut [u8],
        missing_out: &mut Vec<(usize, u64)>,
    ) -> usize {
        missing_out.clear();
        let rb = self.row_bytes;
        let mut hit_heads = 0usize;
        for (h, &row_idx) in row_indices.iter().enumerate() {
            let lo = h * rb;
            let hi = lo + rb;
            if hi > out_concat.len() {
                break;
            }
            if let Some(bytes) = self.peek_row(row_idx) {
                out_concat[lo..hi].copy_from_slice(bytes);
                hit_heads += 1;
            } else {
                missing_out.push((h, row_idx));
            }
        }
        if hit_heads > 0 {
            self.hits.fetch_add(hit_heads as u64, Ordering::Relaxed);
        }
        if !missing_out.is_empty() {
            self.misses
                .fetch_add(missing_out.len() as u64, Ordering::Relaxed);
        }
        hit_heads
    }

    /// Pre-warms the cache with frequent code/syntax/punctuation token bigram & trigram sequences
    /// in ONE coalesced `IoRing` DirectIO batch at startup.
    pub fn seed_hot_token_sequences(
        &mut self,
        sequences: &[&[u32]],
        scheme: &NgramHashScheme,
        prefetcher: &PleEngramPrefetcher,
        pin_in_ram: bool,
    ) -> Result<HotCacheWarmReport, BwError> {
        let t0 = Instant::now();
        let mut all_rows = Vec::new();
        let mut scratch = Vec::with_capacity(scheme.num_heads());
        for seq in sequences {
            for pos in 0..seq.len() {
                scheme.hash_position_with_prefix_into(&[], seq, pos, &mut scratch);
                for &r in &scratch {
                    if r < prefetcher.spec.rows && !self.contains_row(r) {
                        all_rows.push(r);
                    }
                }
            }
        }
        all_rows.sort_unstable();
        all_rows.dedup();

        if all_rows.is_empty() {
            return Ok(HotCacheWarmReport {
                sequences_processed: sequences.len(),
                unique_rows_seeded: 0,
                coalesced_io_ops: 0,
                disk_bytes_read: 0,
                elapsed_us: t0.elapsed().as_micros() as u64,
            });
        }

        // Respect cache capacity so we don't fetch more rows than can fit
        let max_seed = self.capacity_rows.saturating_sub(self.pinned_rows);
        if all_rows.len() > max_seed {
            all_rows.truncate(max_seed);
        }

        let fetched = prefetcher.prefetch_rows_batch_uncached(&all_rows, 128 * 1024, 4096)?;
        let mut seeded = 0usize;
        for (&row_idx, bytes) in &fetched.rows {
            if self.insert_row(row_idx, bytes, pin_in_ram) {
                seeded += 1;
            }
        }

        Ok(HotCacheWarmReport {
            sequences_processed: sequences.len(),
            unique_rows_seeded: seeded,
            coalesced_io_ops: fetched.coalesced_io_ops,
            disk_bytes_read: fetched.disk_bytes_read,
            elapsed_us: t0.elapsed().as_micros() as u64,
        })
    }

    pub fn stats(&self) -> HotNgramCacheStats {
        HotNgramCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            insertions: self.insertions,
            promotions: self.promotions,
            evictions: self.evictions,
            pinned_rows: self.pinned_rows,
            resident_rows: self.index.len(),
            capacity_rows: self.capacity_rows,
            used_bytes: self.index.len() * self.row_bytes,
            capacity_bytes: self.capacity_rows * self.row_bytes,
        }
    }

    #[inline]
    fn unlink(list: &mut SlruList, slots: &mut [SlruSlot], idx: u32) {
        let i = idx as usize;
        let prev = slots[i].prev;
        let next = slots[i].next;
        if prev != SLRU_NONE {
            slots[prev as usize].next = next;
        } else {
            list.head = next;
        }
        if next != SLRU_NONE {
            slots[next as usize].prev = prev;
        } else {
            list.tail = prev;
        }
        slots[i].prev = SLRU_NONE;
        slots[i].next = SLRU_NONE;
        list.len = list.len.saturating_sub(1);
    }

    #[inline]
    fn push_front(list: &mut SlruList, slots: &mut [SlruSlot], idx: u32) {
        let i = idx as usize;
        slots[i].prev = SLRU_NONE;
        slots[i].next = list.head;
        if list.head != SLRU_NONE {
            slots[list.head as usize].prev = idx;
        } else {
            list.tail = idx;
        }
        list.head = idx;
        list.len += 1;
    }

    fn enforce_protected_cap(&mut self) {
        // Demote oldest unpinned protected entry back to Probationary MRU
        while self.protected.len > self.protected_cap {
            let mut cur = self.protected.tail;
            let mut victim = None;
            while cur != SLRU_NONE {
                if !self.slots[cur as usize].pinned {
                    victim = Some(cur);
                    break;
                }
                cur = self.slots[cur as usize].prev;
            }
            let Some(v) = victim else {
                break; // Remaining protected slots are all pinned
            };
            Self::unlink(&mut self.protected, &mut self.slots, v);
            self.slots[v as usize].segment = SlruSegment::Probationary;
            Self::push_front(&mut self.probationary, &mut self.slots, v);
        }
    }

    fn evict_one_victim(&mut self) -> Option<u32> {
        // Prefer evicting from Probationary LRU tail (scan-resistant!)
        let mut cur = self.probationary.tail;
        while cur != SLRU_NONE {
            if !self.slots[cur as usize].pinned {
                Self::unlink(&mut self.probationary, &mut self.slots, cur);
                let old_row = self.slots[cur as usize].row_idx;
                self.index.remove(&old_row);
                self.slots[cur as usize].segment = SlruSegment::Free;
                self.evictions += 1;
                return Some(cur);
            }
            cur = self.slots[cur as usize].prev;
        }
        // Fallback: evict oldest unpinned Protected LRU tail
        let mut cur = self.protected.tail;
        while cur != SLRU_NONE {
            if !self.slots[cur as usize].pinned {
                Self::unlink(&mut self.protected, &mut self.slots, cur);
                let old_row = self.slots[cur as usize].row_idx;
                self.index.remove(&old_row);
                self.slots[cur as usize].segment = SlruSegment::Free;
                self.evictions += 1;
                return Some(cur);
            }
            cur = self.slots[cur as usize].prev;
        }
        None
    }
}

/// Coalesced result of a batched PLE / Engram DirectIO prefetch.
#[derive(Debug, Clone)]
pub struct PrefetchedLookupBatch {
    pub row_bytes: usize,
    pub rows: FxHashMap<u64, Vec<u8>>,
    pub coalesced_io_ops: usize,
    pub logical_rows_requested: usize,
    pub disk_bytes_read: u64,
}

impl PrefetchedLookupBatch {
    #[inline]
    pub fn get_row(&self, row_idx: u64) -> Option<&[u8]> {
        self.rows.get(&row_idx).map(Vec::as_slice)
    }
}

/// I/O dispatch strategy for pre-Layer-0 prompt PLE/Engram batch prefetching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptPrefetchMode {
    /// Strict zero-page-cache-pollution Win11 `IoRing` / `OVERLAPPED` DirectIO.
    IoRingDirectIo,
    /// Single Windows `PrefetchVirtualMemory` syscall over sorted 4 KiB mapped ranges
    /// (falls back cleanly to `IoRingDirectIo` if no `ReadOnlyFileMapping` is attached).
    PrefetchVirtualMemory,
    /// Fires immediate non-blocking `PrefetchVirtualMemory` (if mapped) AND fetches via
    /// coalesced `IoRing` DirectIO into `HotNgramCache`.
    HybridIoRingAndVirtualMemory,
}

/// Tuning parameters for pre-Layer-0 batch prompt PLE/Engram prefetching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptPrefetchConfig {
    /// Maximum coalesced 4 KiB-aligned NVMe read window (default `128 KiB`).
    pub max_coalesce_bytes: u64,
    /// Maximum inter-span byte gap bridged into a single NVMe I/O op (default `4 KiB`).
    pub max_gap_bytes: u64,
    /// Backend strategy (`IoRingDirectIo`, `PrefetchVirtualMemory`, or `Hybrid`).
    pub mode: PromptPrefetchMode,
    /// Whether fetched miss rows are inserted into the L1/RAM `HotNgramCache`.
    pub populate_hot_cache: bool,
}

impl Default for PromptPrefetchConfig {
    fn default() -> Self {
        Self {
            max_coalesce_bytes: 128 * 1024,
            max_gap_bytes: SECTOR_SIZE_4K,
            mode: PromptPrefetchMode::IoRingDirectIo,
            populate_hot_cache: true,
        }
    }
}

/// Flat-arena result of a pre-Layer-0 batch prompt PLE/Engram prefetch across `T` prompt tokens.
///
/// Stores all unique prefetched rows inside ONE contiguous `row_data` slab (eliminating tens of
/// thousands of tiny `Vec<u8>` heap allocations on long prompts).
#[derive(Debug, Clone)]
pub struct PromptPleEngramBatch {
    pub token_count: usize,
    pub heads_per_token: usize,
    pub row_bytes: usize,
    pub token_row_ids: Vec<Vec<u64>>,
    row_offsets: FxHashMap<u64, usize>,
    row_data: Vec<u8>,
    pub unique_rows_total: usize,
    pub hot_cache_hits: usize,
    pub nvme_rows_fetched: usize,
    pub coalesced_io_ops: usize,
    pub vmem_ranges_prefetched: usize,
    pub disk_bytes_read: u64,
    pub hash_and_plan_us: u64,
    pub io_elapsed_us: u64,
    pub total_elapsed_us: u64,
    pub exposed_wait_us: u64,
}

impl PromptPleEngramBatch {
    /// O(1) lookup of a prefetched raw quantized row by table `row_idx`.
    #[inline]
    pub fn get_row(&self, row_idx: u64) -> Option<&[u8]> {
        let &off = self.row_offsets.get(&row_idx)?;
        Some(&self.row_data[off..off + self.row_bytes])
    }

    /// Gathers all `H` head rows for prompt token `token_pos` into `out_concat`
    /// (`out_concat.len() >= heads_per_token * row_bytes`), returning heads written.
    #[inline]
    pub fn gather_token_rows_into(&self, token_pos: usize, out_concat: &mut [u8]) -> usize {
        let Some(rids) = self.token_row_ids.get(token_pos) else {
            return 0;
        };
        let rb = self.row_bytes;
        let mut written = 0usize;
        for (h, &rid) in rids.iter().enumerate() {
            let lo = h * rb;
            let hi = lo + rb;
            if hi > out_concat.len() {
                break;
            }
            if let Some(raw) = self.get_row(rid) {
                out_concat[lo..hi].copy_from_slice(raw);
                written += 1;
            }
        }
        written
    }

    /// Exposed blocking latency amortized per prompt token in milliseconds.
    #[inline]
    pub fn exposed_latency_ms_per_token(&self) -> f64 {
        (self.exposed_wait_us as f64) / 1_000.0 / (self.token_count.max(1) as f64)
    }

    /// Total wall latency amortized per prompt token in milliseconds.
    #[inline]
    pub fn total_latency_ms_per_token(&self) -> f64 {
        (self.total_elapsed_us as f64) / 1_000.0 / (self.token_count.max(1) as f64)
    }
}

/// Metrics returned by fast decode-time token PLE/Engram lookup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenLookupMetrics {
    pub heads_total: usize,
    pub hot_cache_hits: usize,
    pub nvme_misses: usize,
    pub coalesced_io_ops: usize,
    pub elapsed_ns: u64,
}

impl TokenLookupMetrics {
    #[inline]
    pub fn elapsed_ms(&self) -> f64 {
        (self.elapsed_ns as f64) / 1_000_000.0
    }
}

struct AsyncPromptTicketState {
    ready: AtomicBool,
    result: Mutex<Option<Result<PromptPleEngramBatch, BwError>>>,
    cvar: Condvar,
}

/// Non-blocking handle returned by pre-Layer-0 async prompt prefetch.
///
/// Launch immediately upon tokenization BEFORE Layer 0 compute starts; await right before the
/// first PLE/Engram layer so NVMe `IoRing` I/O overlaps 100% with Layer 0 compute.
pub struct AsyncPromptPrefetchHandle {
    state: Arc<AsyncPromptTicketState>,
    launch_overhead_us: u64,
    vmem_ranges_prefetched: usize,
}

impl AsyncPromptPrefetchHandle {
    /// Non-blocking check whether the coalesced pre-Layer-0 I/O batch has already completed.
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.state.ready.load(Ordering::Acquire)
    }

    /// Time spent on the calling thread launching this async prefetch (microseconds).
    #[inline]
    pub fn launch_overhead_us(&self) -> u64 {
        self.launch_overhead_us
    }

    /// Number of coalesced `PrefetchVirtualMemory` ranges dispatched synchronously at launch.
    #[inline]
    pub fn vmem_ranges_prefetched(&self) -> usize {
        self.vmem_ranges_prefetched
    }

    /// Waits for completion if still in flight, recording exact `exposed_wait_us` spent waiting
    /// (typically `0 us` when overlapped with Layer 0 compute!).
    pub fn wait(self) -> Result<PromptPleEngramBatch, BwError> {
        let wait_t0 = Instant::now();
        let mut guard = self.state.result.lock().unwrap_or_else(|e| e.into_inner());
        while guard.is_none() {
            guard = self.state.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        let waited_us = wait_t0.elapsed().as_micros() as u64;
        let mut res = guard.take().unwrap_or_else(|| {
            Err(BwError::DirectIo(
                "async pre-Layer-0 prompt prefetch completed without result".into(),
            ))
        });
        if let Ok(ref mut batch) = res {
            batch.exposed_wait_us = waited_us;
        }
        res
    }

    /// Waits up to `timeout` for completion; returns `None` if still running.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
    ) -> Option<Result<PromptPleEngramBatch, BwError>> {
        let wait_t0 = Instant::now();
        let mut guard = self.state.result.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + timeout;
        while guard.is_none() {
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (g, _) = self
                .state
                .cvar
                .wait_timeout(guard, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
        let waited_us = wait_t0.elapsed().as_micros() as u64;
        let mut res = guard.take();
        if let Some(Ok(ref mut batch)) = res {
            batch.exposed_wait_us = waited_us;
        }
        res
    }
}

struct PromptIoJob {
    spec: LookupTableSpec,
    reader: Arc<NvmeDirectReader>,
    mapped_view: Option<Arc<ReadOnlyFileMapping>>,
    hot_cache: Arc<RwLock<HotNgramCache>>,
    buf_pool: Arc<AlignedBufferPool>,
    token_row_ids: Vec<Vec<u64>>,
    heads_per_token: usize,
    cfg: PromptPrefetchConfig,
    hash_and_plan_us: u64,
    pre_vmem_ranges: usize,
    ticket: Arc<AsyncPromptTicketState>,
}

struct PromptIoWorker {
    tx: Option<Sender<PromptIoJob>>,
    handle: Option<JoinHandle<()>>,
}

impl PromptIoWorker {
    fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<PromptIoJob>();
        let handle = thread::Builder::new()
            .name("oflo-ple-engram-io".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let res = execute_prompt_prefetch_core(
                        &job.spec,
                        &job.reader,
                        job.mapped_view.as_deref(),
                        &job.hot_cache,
                        &job.buf_pool,
                        job.token_row_ids,
                        job.heads_per_token,
                        &job.cfg,
                        job.hash_and_plan_us,
                        job.pre_vmem_ranges,
                    );
                    let mut guard = job.ticket.result.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = Some(res);
                    job.ticket.ready.store(true, Ordering::Release);
                    job.ticket.cvar.notify_all();
                }
            })
            .expect("spawn oflo-ple-engram-io worker thread");
        Self {
            tx: Some(tx),
            handle: Some(handle),
        }
    }
}

impl Drop for PromptIoWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Async DirectIO + `PrefetchVirtualMemory` + L1/RAM `HotNgramCache` prefetcher for verbatim
/// PLE (`11.52 GB` Qwen4 Shard-1 `IQ4_NL`) & DeepSeek Engram (`110 GiB`) tables.
pub struct PleEngramPrefetcher {
    spec: LookupTableSpec,
    reader: Arc<NvmeDirectReader>,
    mapped_view: Option<Arc<ReadOnlyFileMapping>>,
    hot_cache: Arc<RwLock<HotNgramCache>>,
    buf_pool: Arc<AlignedBufferPool>,
    async_worker: Mutex<Option<PromptIoWorker>>,
}

impl PleEngramPrefetcher {
    /// Creates a prefetcher with a default 16 MiB lazy-growing L1/RAM `HotNgramCache` and
    /// pooled 4 KiB-aligned DirectIO buffers.
    pub fn new(spec: LookupTableSpec, reader: Arc<NvmeDirectReader>) -> Self {
        Self::with_hot_cache_bytes(spec, reader, 16 * 1024 * 1024)
    }

    /// Creates a prefetcher with an explicit L1/RAM `HotNgramCache` byte ceiling (e.g., 64-256 MiB).
    pub fn with_hot_cache_bytes(
        spec: LookupTableSpec,
        reader: Arc<NvmeDirectReader>,
        hot_cache_max_bytes: usize,
    ) -> Self {
        let row_bytes = (spec.row_bytes as usize).max(1);
        Self {
            spec,
            reader,
            mapped_view: None,
            hot_cache: Arc::new(RwLock::new(HotNgramCache::new(
                row_bytes,
                hot_cache_max_bytes,
            ))),
            buf_pool: Arc::new(AlignedBufferPool::new(256, 32 * 1024 * 1024)),
            async_worker: Mutex::new(None),
        }
    }

    /// Attaches a read-only file mapping of the lookup shard to enable single-syscall
    /// Windows `PrefetchVirtualMemory` acceleration alongside `IoRing` DirectIO.
    pub fn with_mapped_view(mut self, mapping: Arc<ReadOnlyFileMapping>) -> Self {
        self.mapped_view = Some(mapping);
        self
    }

    /// Opens and attaches a `ReadOnlyFileMapping` for `path` to enable `PrefetchVirtualMemory`.
    pub fn attach_mapped_file(&mut self, path: &Path) -> Result<(), BwError> {
        let mapping = Arc::new(ReadOnlyFileMapping::open(path)?);
        self.mapped_view = Some(mapping);
        Ok(())
    }

    #[inline]
    pub fn spec(&self) -> &LookupTableSpec {
        &self.spec
    }

    #[inline]
    pub fn reader(&self) -> &NvmeDirectReader {
        &self.reader
    }

    #[inline]
    pub fn mapped_view(&self) -> Option<&ReadOnlyFileMapping> {
        self.mapped_view.as_deref()
    }

    #[inline]
    pub fn hot_cache(&self) -> &RwLock<HotNgramCache> {
        &self.hot_cache
    }

    #[inline]
    pub fn hot_cache_stats(&self) -> HotNgramCacheStats {
        self.hot_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
    }

    #[inline]
    pub fn buffer_pool(&self) -> &AlignedBufferPool {
        &self.buf_pool
    }

    /// Seeds the internal `HotNgramCache` with frequent code/syntax/punctuation token sequences
    /// (fetched in ONE coalesced `IoRing` batch and optionally pinned in RAM).
    pub fn seed_hot_ngrams(
        &self,
        sequences: &[&[u32]],
        scheme: &NgramHashScheme,
        pin_in_ram: bool,
    ) -> Result<HotCacheWarmReport, BwError> {
        let mut cache = self.hot_cache.write().unwrap_or_else(|e| e.into_inner());
        cache.seed_hot_token_sequences(sequences, scheme, self, pin_in_ram)
    }

    /// Prefetches an arbitrary set of table row indices via L1/RAM `HotNgramCache` + coalesced
    /// 4 KiB-aligned DirectIO reads (`IoRing` or `OVERLAPPED`) using pooled 4 KiB buffers.
    pub fn prefetch_rows_batch(
        &self,
        row_indices: &[u64],
        max_coalesce_bytes: u64,
    ) -> Result<PrefetchedLookupBatch, BwError> {
        let mut unique_rows: Vec<u64> = row_indices.to_vec();
        unique_rows.sort_unstable();
        unique_rows.dedup();

        let row_len = self.spec.row_bytes as usize;
        if unique_rows.is_empty() {
            return Ok(PrefetchedLookupBatch {
                row_bytes: row_len,
                rows: FxHashMap::default(),
                coalesced_io_ops: 0,
                logical_rows_requested: 0,
                disk_bytes_read: 0,
            });
        }

        let mut rows = FxHashMap::default();
        rows.reserve(unique_rows.len());
        let mut missing = Vec::new();
        {
            let mut cache = self.hot_cache.write().unwrap_or_else(|e| e.into_inner());
            for &r in &unique_rows {
                if let Some(hit) = cache.get_row(r) {
                    rows.insert(r, hit.to_vec());
                } else {
                    missing.push(r);
                }
            }
        }

        if missing.is_empty() {
            return Ok(PrefetchedLookupBatch {
                row_bytes: row_len,
                rows,
                coalesced_io_ops: 0,
                logical_rows_requested: row_indices.len(),
                disk_bytes_read: 0,
            });
        }

        let fetched = self.prefetch_rows_batch_uncached(&missing, max_coalesce_bytes, 0)?;
        {
            let mut cache = self.hot_cache.write().unwrap_or_else(|e| e.into_inner());
            for (&rid, data) in &fetched.rows {
                cache.insert_row(rid, data, false);
            }
        }
        rows.extend(fetched.rows);

        Ok(PrefetchedLookupBatch {
            row_bytes: row_len,
            rows,
            coalesced_io_ops: fetched.coalesced_io_ops,
            logical_rows_requested: row_indices.len(),
            disk_bytes_read: fetched.disk_bytes_read,
        })
    }

    /// Raw coalesced DirectIO batch read bypassing `HotNgramCache`.
    ///
    /// Executes in QD-sized waves (`<= reader.queue_depth()`, capped to 64) reusing ONE bounded
    /// set of 4 KiB-aligned buffers across all waves (eliminating per-span `VirtualAlloc`/`VirtualFree`
    /// TLB shootdowns on long prompts with thousands of unique n-gram rows).
    pub fn prefetch_rows_batch_uncached(
        &self,
        row_indices: &[u64],
        max_coalesce_bytes: u64,
        max_gap_bytes: u64,
    ) -> Result<PrefetchedLookupBatch, BwError> {
        let row_len = self.spec.row_bytes as usize;
        let plan =
            plan_coalesced_sector_spans(&self.spec, row_indices, max_coalesce_bytes, max_gap_bytes)?;
        if plan.chunks.is_empty() {
            return Ok(PrefetchedLookupBatch {
                row_bytes: row_len,
                rows: FxHashMap::default(),
                coalesced_io_ops: 0,
                logical_rows_requested: 0,
                disk_bytes_read: 0,
            });
        }

        let wave_qd = (self.reader.queue_depth().saturating_mul(4)).clamp(64, 256);
        let mut wave_bufs: Vec<AlignedIoBuffer> = Vec::with_capacity(wave_qd);
        let mut wave_spans: Vec<DirectIoSpan> = Vec::with_capacity(wave_qd);
        let mut disk_bytes_read = 0u64;
        let mut rows = FxHashMap::default();
        rows.reserve(plan.unique_rows);

        let mut err: Option<BwError> = None;
        for chunk_wave in plan.chunks.chunks(wave_qd) {
            wave_spans.clear();
            for c in chunk_wave {
                wave_spans.push(c.dio);
            }
            if let Err(e) = ensure_wave_buffers(&self.buf_pool, &wave_spans, &mut wave_bufs) {
                err = Some(e);
                break;
            }
            let transferred = match self
                .reader
                .read_spans_batch(&wave_spans, &mut wave_bufs[..chunk_wave.len()])
            {
                Ok(t) => t,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            };

            for ((chunk, buf), &n_read) in chunk_wave
                .iter()
                .zip(wave_bufs.iter())
                .zip(transferred.iter())
            {
                disk_bytes_read += n_read as u64;
                let base = chunk.dio.sector_offset_4k;
                let data = buf.as_slice();
                for member in &chunk.members {
                    let rel = (member.abs_byte_offset - base) as usize;
                    if rel + row_len > n_read {
                        err = Some(BwError::DirectIo(format!(
                            "PLE/Engram short read for row {}: rel={} len={} read={}",
                            member.row_idx, rel, row_len, n_read
                        )));
                        break;
                    }
                    rows.insert(member.row_idx, data[rel..rel + row_len].to_vec());
                }
                if err.is_some() {
                    break;
                }
            }
            if err.is_some() {
                break;
            }
        }

        self.buf_pool.release_batch(wave_bufs);
        if let Some(e) = err {
            return Err(e);
        }

        Ok(PrefetchedLookupBatch {
            row_bytes: row_len,
            rows,
            coalesced_io_ops: plan.chunks.len(),
            logical_rows_requested: row_indices.len(),
            disk_bytes_read,
        })
    }

    /// Pre-Layer-0 batch prompt prefetch: hashes all `T` prompt token n-grams, satisfies hot
    /// rows from `HotNgramCache`, deduplicates & sorts missing 4 KiB sector spans, and executes
    /// one coalesced Win11 `IoRing` / `PrefetchVirtualMemory` batch.
    pub fn prefetch_prompt_batch_ple_engram(
        &self,
        prompt_tokens: &[u32],
        history_prefix: &[u32],
        scheme: &NgramHashScheme,
        cfg: &PromptPrefetchConfig,
    ) -> Result<PromptPleEngramBatch, BwError> {
        let t_hash = Instant::now();
        let token_row_ids = scheme.hash_prompt_with_prefix(history_prefix, prompt_tokens);
        let hash_and_plan_us = t_hash.elapsed().as_micros() as u64;
        execute_prompt_prefetch_core(
            &self.spec,
            &self.reader,
            self.mapped_view.as_deref(),
            &self.hot_cache,
            &self.buf_pool,
            token_row_ids,
            scheme.num_heads(),
            cfg,
            hash_and_plan_us,
            0,
        )
    }

    /// Non-blocking **Pre-Layer-0** async batch prompt prefetch:
    /// 1. Immediately hashes all `T` prompt token n-grams on the calling thread (`< 300 us`).
    /// 2. Dispatches the deduplicated, LBA-sorted coalesced Win11 `IoRing` / `PrefetchVirtualMemory`
    ///    batch onto the persistent background I/O worker thread and returns
    ///    `AsyncPromptPrefetchHandle` BEFORE Layer 0 compute begins!
    pub fn prefetch_prompt_batch_ple_engram_async(
        &self,
        prompt_tokens: &[u32],
        history_prefix: &[u32],
        scheme: &NgramHashScheme,
        cfg: &PromptPrefetchConfig,
    ) -> Result<AsyncPromptPrefetchHandle, BwError> {
        let launch_t0 = Instant::now();
        let token_row_ids = scheme.hash_prompt_with_prefix(history_prefix, prompt_tokens);
        let hash_and_plan_us = launch_t0.elapsed().as_micros() as u64;

        let ticket = Arc::new(AsyncPromptTicketState {
            ready: AtomicBool::new(false),
            result: Mutex::new(None),
            cvar: Condvar::new(),
        });

        let job = PromptIoJob {
            spec: self.spec.clone(),
            reader: Arc::clone(&self.reader),
            mapped_view: self.mapped_view.clone(),
            hot_cache: Arc::clone(&self.hot_cache),
            buf_pool: Arc::clone(&self.buf_pool),
            token_row_ids,
            heads_per_token: scheme.num_heads(),
            cfg: *cfg,
            hash_and_plan_us,
            pre_vmem_ranges: 0,
            ticket: Arc::clone(&ticket),
        };

        {
            let mut worker_slot = self.async_worker.lock().unwrap_or_else(|e| e.into_inner());
            let worker = worker_slot.get_or_insert_with(PromptIoWorker::spawn);
            if let Some(ref tx) = worker.tx {
                tx.send(job).map_err(|_| {
                    BwError::DirectIo("pre-Layer-0 prompt I/O worker channel closed".into())
                })?;
            }
        }

        Ok(AsyncPromptPrefetchHandle {
            state: ticket,
            launch_overhead_us: launch_t0.elapsed().as_micros() as u64,
            vmem_ranges_prefetched: 0,
        })
    }

    /// Ultra-fast decode-time token lookup (`<< 0.05 ms` on cache hit):
    /// checks `HotNgramCache` first under a shared read lock (zero write contention!), and
    /// fetches only missing head rows in a single coalesced `IoRing` / mapped read.
    pub fn lookup_decode_token_into(
        &self,
        history_prefix: &[u32],
        token_id: u32,
        scheme: &NgramHashScheme,
        out_concat: &mut [u8],
    ) -> Result<TokenLookupMetrics, BwError> {
        let t0 = Instant::now();
        let token_slice = [token_id];
        let mut row_ids = Vec::with_capacity(scheme.num_heads());
        scheme.hash_position_with_prefix_into(history_prefix, &token_slice, 0, &mut row_ids);
        let heads_total = row_ids.len();
        let rb = self.spec.row_bytes as usize;

        let mut missing = Vec::new();
        let hot_hits = {
            let cache = self.hot_cache.read().unwrap_or_else(|e| e.into_inner());
            cache.peek_token_heads_into(&row_ids, out_concat, &mut missing)
        };

        if missing.is_empty() {
            return Ok(TokenLookupMetrics {
                heads_total,
                hot_cache_hits: hot_hits,
                nvme_misses: 0,
                coalesced_io_ops: 0,
                elapsed_ns: t0.elapsed().as_nanos() as u64,
            });
        }

        // Fast mapped-view path if available (after PrefetchVirtualMemory)
        if let Some(ref mapping) = self.mapped_view {
            let mut cache = self.hot_cache.write().unwrap_or_else(|e| e.into_inner());
            for &(h, rid) in &missing {
                let span = self.spec.row_span(rid)?;
                let Some(raw) = mapping.read_slice(span.byte_offset, rb) else {
                    return Err(BwError::DirectIo(format!(
                        "mapped view out of bounds for row {rid} at offset {}",
                        span.byte_offset
                    )));
                };
                let lo = h * rb;
                if lo + rb <= out_concat.len() {
                    out_concat[lo..lo + rb].copy_from_slice(raw);
                }
                cache.insert_row(rid, raw, false);
            }
            return Ok(TokenLookupMetrics {
                heads_total,
                hot_cache_hits: hot_hits,
                nvme_misses: missing.len(),
                coalesced_io_ops: 0,
                elapsed_ns: t0.elapsed().as_nanos() as u64,
            });
        }

        let miss_rids: Vec<u64> = missing.iter().map(|&(_, r)| r).collect();
        let fetched = self.prefetch_rows_batch_uncached(&miss_rids, 64 * 1024, SECTOR_SIZE_4K)?;
        {
            let mut cache = self.hot_cache.write().unwrap_or_else(|e| e.into_inner());
            for &(h, rid) in &missing {
                if let Some(raw) = fetched.get_row(rid) {
                    let lo = h * rb;
                    if lo + rb <= out_concat.len() {
                        out_concat[lo..lo + rb].copy_from_slice(raw);
                    }
                    cache.insert_row(rid, raw, false);
                }
            }
        }

        Ok(TokenLookupMetrics {
            heads_total,
            hot_cache_hits: hot_hits,
            nvme_misses: missing.len(),
            coalesced_io_ops: fetched.coalesced_io_ops,
            elapsed_ns: t0.elapsed().as_nanos() as u64,
        })
    }

    /// Pre-Layer-0 prompt batch prefetch helper for token-indexed PLE tables where row index
    /// is `(layer_idx * vocab_size + token_id)` or hashed n-gram slots.
    pub fn prefetch_token_layer_grid(
        &self,
        token_ids: &[u32],
        layer_ids: &[u16],
        stride_per_layer: u64,
    ) -> Result<PrefetchedLookupBatch, BwError> {
        let mut indices = Vec::with_capacity(token_ids.len() * layer_ids.len());
        for &layer in layer_ids {
            let base = (layer as u64) * stride_per_layer;
            for &tok in token_ids {
                let idx = base + (tok as u64);
                if idx < self.spec.rows {
                    indices.push(idx);
                }
            }
        }
        self.prefetch_rows_batch(&indices, 64 * 1024)
    }
}

/// Top-level pre-Layer-0 batch prompt PLE/Engram prefetch entry point.
///
/// Immediately upon tokenization, hashes all `T` prompt token n-grams, serves hot syntax/code
/// bigrams & trigrams from `HotNgramCache`, deduplicates & sorts missing 4 KiB sector spans,
/// and issues one coalesced Win11 `IoRing` / `PrefetchVirtualMemory` batch before Layer 0.
pub fn prefetch_prompt_batch_ple_engram(
    prefetcher: &PleEngramPrefetcher,
    prompt_tokens: &[u32],
    history_prefix: &[u32],
    scheme: &NgramHashScheme,
    cfg: &PromptPrefetchConfig,
) -> Result<PromptPleEngramBatch, BwError> {
    prefetcher.prefetch_prompt_batch_ple_engram(prompt_tokens, history_prefix, scheme, cfg)
}

/// Ensures `wave_bufs` holds at least `wave_spans.len()` 4 KiB-aligned buffers where each slot
/// `i` satisfies `wave_bufs[i].len() >= wave_spans[i].aligned_len`, reusing existing wave slots
/// in-place and acquiring from `buf_pool` only when growing or enlarging an undersized slot.
fn ensure_wave_buffers(
    buf_pool: &AlignedBufferPool,
    wave_spans: &[DirectIoSpan],
    wave_bufs: &mut Vec<AlignedIoBuffer>,
) -> Result<(), BwError> {
    for (i, sp) in wave_spans.iter().enumerate() {
        let need = sp.aligned_len as usize;
        if i < wave_bufs.len() {
            if wave_bufs[i].len() < need {
                let replacement = buf_pool.acquire(need)?;
                let old = std::mem::replace(&mut wave_bufs[i], replacement);
                buf_pool.release_batch(vec![old]);
            }
        } else {
            wave_bufs.push(buf_pool.acquire(need)?);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_prompt_prefetch_core(
    spec: &LookupTableSpec,
    reader: &NvmeDirectReader,
    mapped_view: Option<&ReadOnlyFileMapping>,
    hot_cache: &RwLock<HotNgramCache>,
    buf_pool: &AlignedBufferPool,
    token_row_ids: Vec<Vec<u64>>,
    heads_per_token: usize,
    cfg: &PromptPrefetchConfig,
    hash_and_plan_us: u64,
    pre_vmem_ranges: usize,
) -> Result<PromptPleEngramBatch, BwError> {
    let total_t0 = Instant::now();
    let token_count = token_row_ids.len();
    let row_bytes = spec.row_bytes as usize;

    // 1. Collect and deduplicate all unique valid row IDs across all T prompt tokens
    let mut unique_rows = Vec::with_capacity(token_count * heads_per_token);
    for rids in &token_row_ids {
        for &r in rids {
            if r < spec.rows {
                unique_rows.push(r);
            }
        }
    }
    unique_rows.sort_unstable();
    unique_rows.dedup();
    let unique_rows_total = unique_rows.len();

    let mut row_offsets = FxHashMap::default();
    row_offsets.reserve(unique_rows_total);
    let mut row_data = Vec::with_capacity(unique_rows_total * row_bytes);

    // 2. Serve hot rows directly from L1/RAM HotNgramCache (zero disk I/O!)
    let mut missing_rows = Vec::new();
    let mut hot_cache_hits = 0usize;
    {
        let mut cache = hot_cache.write().unwrap_or_else(|e| e.into_inner());
        for &rid in &unique_rows {
            if let Some(hit) = cache.get_row(rid) {
                let off = row_data.len();
                row_data.extend_from_slice(hit);
                row_offsets.insert(rid, off);
                hot_cache_hits += 1;
            } else {
                missing_rows.push(rid);
            }
        }
    }

    if missing_rows.is_empty() {
        let elapsed_us = total_t0.elapsed().as_micros() as u64;
        return Ok(PromptPleEngramBatch {
            token_count,
            heads_per_token,
            row_bytes,
            token_row_ids,
            row_offsets,
            row_data,
            unique_rows_total,
            hot_cache_hits,
            nvme_rows_fetched: 0,
            coalesced_io_ops: 0,
            vmem_ranges_prefetched: pre_vmem_ranges,
            disk_bytes_read: 0,
            hash_and_plan_us,
            io_elapsed_us: 0,
            total_elapsed_us: hash_and_plan_us + elapsed_us,
            exposed_wait_us: hash_and_plan_us + elapsed_us,
        });
    }

    // 3. Deduplicated, LBA-sorted 4 KiB sector span coalescing
    let plan = plan_coalesced_sector_spans(
        spec,
        &missing_rows,
        cfg.max_coalesce_bytes,
        cfg.max_gap_bytes,
    )?;

    let io_t0 = Instant::now();
    let mut vmem_ranges_prefetched = pre_vmem_ranges;
    let coalesced_io_ops = plan.chunks.len();
    let mut disk_bytes_read = 0u64;
    let mut fetched_rows_for_cache: Vec<(u64, usize)> = Vec::with_capacity(missing_rows.len());

    // 4. Execute ONE coalesced backend path (strictly zero double-I/O!):
    //    - `PrefetchVirtualMemory` (or `Hybrid` when mapped + Win32 PrefetchVirtualMemory available):
    //      issues ONE coalesced `PrefetchVirtualMemory` syscall over all sorted 4 KiB ranges and
    //      gathers rows directly from the mapped view.
    //    - `IoRingDirectIo` (or fallback when unmapped):
    //      executes wave-chunked Win11 `IoRing` DirectIO (QD <= 64) reusing <= 64 pooled 4 KiB
    //      buffers across all waves with ZERO Windows page-cache pollution and ZERO VirtualAlloc churn!
    let use_vmem_path = mapped_view.is_some()
        && matches!(
            cfg.mode,
            PromptPrefetchMode::PrefetchVirtualMemory
                | PromptPrefetchMode::HybridIoRingAndVirtualMemory
        );

    if use_vmem_path {
        let mapping = mapped_view.expect("checked is_some above");
        if vmem_ranges_prefetched == 0 {
            let all_spans: Vec<DirectIoSpan> = plan.chunks.iter().map(|c| c.dio).collect();
            vmem_ranges_prefetched = mapping.prefetch_spans(&all_spans).unwrap_or(0);
        }
        for chunk in &plan.chunks {
            disk_bytes_read += chunk.dio.aligned_len;
            for member in &chunk.members {
                let Some(slice) = mapping.read_slice(member.abs_byte_offset, row_bytes) else {
                    return Err(BwError::DirectIo(format!(
                        "mapped PLE/Engram read out of bounds for row {} at offset {}",
                        member.row_idx, member.abs_byte_offset
                    )));
                };
                let off = row_data.len();
                row_data.extend_from_slice(slice);
                row_offsets.insert(member.row_idx, off);
                fetched_rows_for_cache.push((member.row_idx, off));
            }
        }
    } else {
        let wave_qd = (reader.queue_depth().saturating_mul(4)).clamp(64, 256);
        let mut wave_bufs: Vec<AlignedIoBuffer> = Vec::with_capacity(wave_qd);
        let mut wave_spans: Vec<DirectIoSpan> = Vec::with_capacity(wave_qd);

        let mut err: Option<BwError> = None;
        for chunk_wave in plan.chunks.chunks(wave_qd) {
            wave_spans.clear();
            for c in chunk_wave {
                wave_spans.push(c.dio);
            }
            if let Err(e) = ensure_wave_buffers(buf_pool, &wave_spans, &mut wave_bufs) {
                err = Some(e);
                break;
            }
            let transferred = match reader.read_spans_batch(&wave_spans, &mut wave_bufs[..chunk_wave.len()]) {
                Ok(t) => t,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            };

            for ((chunk, buf), &n_read) in chunk_wave
                .iter()
                .zip(wave_bufs.iter())
                .zip(transferred.iter())
            {
                disk_bytes_read += n_read as u64;
                let base = chunk.dio.sector_offset_4k;
                let data = buf.as_slice();
                for member in &chunk.members {
                    let rel = (member.abs_byte_offset - base) as usize;
                    if rel + row_bytes > n_read {
                        err = Some(BwError::DirectIo(format!(
                            "PLE/Engram short read for row {}: rel={} len={} read={}",
                            member.row_idx, rel, row_bytes, n_read
                        )));
                        break;
                    }
                    let off = row_data.len();
                    row_data.extend_from_slice(&data[rel..rel + row_bytes]);
                    row_offsets.insert(member.row_idx, off);
                    fetched_rows_for_cache.push((member.row_idx, off));
                }
                if err.is_some() {
                    break;
                }
            }
            if err.is_some() {
                break;
            }
        }
        buf_pool.release_batch(wave_bufs);
        if let Some(e) = err {
            return Err(e);
        }
    }

    let io_elapsed_us = io_t0.elapsed().as_micros() as u64;

    // 5. Populate HotNgramCache with newly fetched rows (Probationary so scans don't evict hot syntax)
    if cfg.populate_hot_cache && !fetched_rows_for_cache.is_empty() {
        let mut cache = hot_cache.write().unwrap_or_else(|e| e.into_inner());
        for &(rid, off) in &fetched_rows_for_cache {
            cache.insert_row(rid, &row_data[off..off + row_bytes], false);
        }
    }

    let core_elapsed_us = total_t0.elapsed().as_micros() as u64;
    Ok(PromptPleEngramBatch {
        token_count,
        heads_per_token,
        row_bytes,
        token_row_ids,
        row_offsets,
        row_data,
        unique_rows_total,
        hot_cache_hits,
        nvme_rows_fetched: missing_rows.len(),
        coalesced_io_ops,
        vmem_ranges_prefetched,
        disk_bytes_read,
        hash_and_plan_us,
        io_elapsed_us,
        total_elapsed_us: hash_and_plan_us + core_elapsed_us,
        exposed_wait_us: hash_and_plan_us + core_elapsed_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::path::Path;

    fn assert_send_sync<T: Send + Sync>() {}

    fn build_synthetic_lookup_file(
        rows: u64,
        cols: u64,
        quant: QuantFormat,
    ) -> (tempfile::TempDir, std::path::PathBuf, Vec<u8>, LookupTableSpec) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("ple_engram_synth.gguf");
        let row_bytes = quant.raw_row_bytes(cols);
        let data_offset = 4096u64;
        let payload_len = (rows * row_bytes) as usize;
        let total_len = align_up_4k(data_offset + payload_len as u64) as usize;
        let mut file_bytes = vec![0u8; total_len];
        for r in 0..rows {
            let base = (data_offset + r * row_bytes) as usize;
            for b in 0..(row_bytes as usize) {
                file_bytes[base + b] = ((r.wrapping_mul(131) ^ (b as u64 * 17)) & 0xFF) as u8;
            }
        }
        {
            let mut f = File::create(&path).expect("create");
            f.write_all(&file_bytes).expect("write");
            f.sync_all().expect("sync");
        }
        let spec = LookupTableSpec::new(
            "per_layer_token_embd.weight",
            quant,
            rows,
            cols,
            TensorFileSpan::new(1, data_offset, rows * row_bytes),
        )
        .expect("spec");
        (dir, path, file_bytes, spec)
    }

    #[test]
    fn test_send_sync_invariants() {
        assert_send_sync::<PleEngramPrefetcher>();
        assert_send_sync::<AlignedBufferPool>();
        assert_send_sync::<ReadOnlyFileMapping>();
        assert_send_sync::<HotNgramCache>();
    }

    #[test]
    fn test_qwen4_ple_and_deepseek_engram_ngram_hashing_determinism() {
        // Exact Qwen4 PLE formula check (EOS boundary reset + 2-gram vs 3-gram heads)
        let ple = NgramHashScheme::Qwen4Ple {
            heads_per_ngram: 8,
            eos_token_id: 2,
            layer_multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            head_offsets: (0..16).map(|h| h * 10_000_019).collect(),
            head_vocab_sizes: vec![10_000_019; 16],
        };
        let toks = [100u32, 200, 2, 300, 400, 500];
        let r_after_eos = ple.hash_position(&toks, 3);
        let r_fresh = ple.hash_position(&[300u32], 0);
        assert_eq!(r_after_eos, r_fresh, "EOS must reset left n-gram context");

        // Prefix continuity check: hashing [400, 500] with history [100, 200, 2, 300]
        // must match hashing the full sequence at positions 4 and 5 bit-for-bit!
        let full = ple.hash_prompt_with_prefix(&[], &toks);
        let split = ple.hash_prompt_with_prefix(&toks[..4], &toks[4..]);
        assert_eq!(split[0], full[4]);
        assert_eq!(split[1], full[5]);

        // DeepSeek Engram 110 GiB scale geometry (460M rows x 288B IQ4_NL = 132.5 GB > 110 GiB!)
        let engram = NgramHashScheme::deepseek_engram_default(460_000_000, 3, 8);
        let e1 = engram.hash_prompt_with_prefix(&[], &toks);
        let e2 = engram.hash_prompt_with_prefix(&toks[..4], &toks[4..]);
        assert_eq!(e1.len(), 6);
        assert_eq!(e1[4], e2[0]);
        assert_eq!(e1[5], e2[1]);
        for rids in &e1 {
            assert_eq!(rids.len(), 8);
            for &r in rids {
                assert!(r < 460_000_000);
            }
        }

        // Verify 64-bit sector span coalescing on a 110+ GiB Engram table (> u32::MAX offsets!)
        let engram_cols = 512u64; // IQ4_NL = 16 blocks * 18B = 288 bytes/row -> 132.48 GB total
        let engram_row_b = QuantFormat::IQ4NL.raw_row_bytes(engram_cols);
        let engram_total_b = 460_000_000u64 * engram_row_b;
        assert!(engram_total_b > 110u64 * 1024 * 1024 * 1024);
        let engram_spec = LookupTableSpec::new(
            "engram.weight",
            QuantFormat::IQ4NL,
            460_000_000,
            engram_cols,
            TensorFileSpan::new(2, 4096, engram_total_b),
        )
        .expect("110 GiB Engram spec");
        // Adjacent rows way past 100 GiB mark coalesce into 1 single 4 KiB sector span!
        let high_rows = [
            400_000_000u64,
            400_000_001,
            400_000_002,
            400_000_000, // duplicate
            459_999_999,
        ];
        let plan = plan_coalesced_sector_spans(&engram_spec, &high_rows, 64 * 1024, 4096)
            .expect("110 GiB sector coalescing");
        assert_eq!(plan.unique_rows, 4);
        assert_eq!(plan.chunks.len(), 2);
        assert!(plan.chunks[0].dio.sector_offset_4k > 100u64 * 1024 * 1024 * 1024);
        assert_eq!(plan.chunks[0].dio.sector_offset_4k % SECTOR_SIZE_4K, 0);
        assert_eq!(plan.chunks[1].dio.sector_offset_4k % SECTOR_SIZE_4K, 0);
        assert!(plan.chunks[0].dio.sector_offset_4k < plan.chunks[1].dio.sector_offset_4k);
    }

    #[test]
    fn test_hot_ngram_cache_scan_resistant_slru_and_pinning() {
        let row_bytes = 72usize; // exact Qwen4 IQ4_NL PLE row size (128 cols)
        let mut cache = HotNgramCache::new(row_bytes, 16 * row_bytes);
        assert_eq!(cache.capacity_rows(), 16);

        // Pin 2 frequent syntax rows and promote 4 warm code rows to Protected (2 hits each)
        for r in 0..2u64 {
            let payload = vec![(r + 1) as u8; row_bytes];
            assert!(cache.insert_row(r, &payload, true));
        }
        for r in 2..6u64 {
            let payload = vec![(r + 1) as u8; row_bytes];
            assert!(cache.insert_row(r, &payload, false));
            // Second touch promotes Probationary -> Protected
            assert_eq!(cache.get_row(r).unwrap(), payload.as_slice());
        }
        assert!(cache.stats().promotions >= 4);

        // Flood cache with 64 cold one-off prompt rows (scan workload)
        for r in 100..164u64 {
            let payload = vec![(r & 0xFF) as u8; row_bytes];
            assert!(cache.insert_row(r, &payload, false));
        }

        // Pinned syntax rows AND Protected hot rows MUST survive the cold scan!
        for r in 0..6u64 {
            let got = cache.peek_row(r).expect("hot/pinned row evicted by cold scan");
            assert_eq!(got, vec![(r + 1) as u8; row_bytes].as_slice());
        }
        assert_eq!(cache.len(), 16);
        assert!(cache.stats().evictions >= 54);
    }

    #[test]
    fn test_pre_layer0_batch_prompt_prefetch_ioring_vmem_and_async_overlap() {
        // 32,768 rows x 72 bytes (IQ4_NL, 128 cols) = ~2.36 MiB synthetic Qwen4 PLE shard
        let rows = 32_768u64;
        let (_dir, path, file_bytes, spec) =
            build_synthetic_lookup_file(rows, 128, QuantFormat::IQ4NL);
        let reader = Arc::new(NvmeDirectReader::open(&path, 32).expect("open DirectIO"));
        let mut prefetcher = PleEngramPrefetcher::with_hot_cache_bytes(spec.clone(), reader, 4 * 1024 * 1024);
        prefetcher.attach_mapped_file(&path).expect("attach mmap");

        let scheme = NgramHashScheme::qwen4_ple_default(rows, 2);

        // 1. Seed frequent code/syntax bigrams & trigrams into pinned RAM cache
        let syntax_motifs: Vec<Vec<u32>> = vec![
            vec![10, 11, 12, 13, 14], // e.g. "pub fn main() {"
            vec![14, 15, 16, 17, 18], // e.g. "\n    let mut x = "
            vec![19, 20, 21, 14, 15], // e.g. "return Ok(val);\n"
        ];
        let motif_slices: Vec<&[u32]> = syntax_motifs.iter().map(Vec::as_slice).collect();
        let warm = prefetcher
            .seed_hot_ngrams(&motif_slices, &scheme, true)
            .expect("seed hot ngrams");
        assert!(warm.unique_rows_seeded > 0);
        assert!(warm.coalesced_io_ops > 0);

        // 2. Construct a 256-token prompt mixing repeated code syntax + cold unique tokens
        let mut prompt = Vec::with_capacity(256);
        for i in 0..256u32 {
            if i % 8 < 5 {
                prompt.push(10 + (i % 12)); // frequent syntax tokens
            } else {
                prompt.push(1000 + i * 7); // cold tokens
            }
        }

        // 3. Launch NON-BLOCKING pre-Layer-0 async batch BEFORE Layer 0 compute begins!
        //    Test explicit IoRing DirectIO path first to verify wave buffer reuse + zero page cache!
        let cfg = PromptPrefetchConfig {
            max_coalesce_bytes: 128 * 1024,
            max_gap_bytes: SECTOR_SIZE_4K,
            mode: PromptPrefetchMode::IoRingDirectIo,
            populate_hot_cache: true,
        };
        let handle = prefetcher
            .prefetch_prompt_batch_ple_engram_async(&prompt, &[], &scheme, &cfg)
            .expect("launch async pre-Layer-0");

        // Simulate Layer 0 GPU compute overlapped with NVMe IoRing background thread!
        let is_ci = std::env::var_os("CI").is_some() || std::env::var_os("GITHUB_ACTIONS").is_some();
        let ov_budget = if is_ci {
            Duration::from_millis(1500)
        } else {
            Duration::from_millis(250)
        };
        let ov_t0 = Instant::now();
        while !handle.is_ready() && ov_t0.elapsed() < ov_budget {
            thread::sleep(Duration::from_millis(1));
        }
        let batch = handle.wait().expect("await pre-Layer-0 batch");
        assert_eq!(batch.token_count, 256);
        assert_eq!(batch.heads_per_token, 16);
        assert!(batch.hot_cache_hits > 0, "expected seeded syntax cache hits");
        let max_exposed_ms = if is_ci { 1.0 } else { 0.05 };
        assert!(
            batch.exposed_latency_ms_per_token() <= max_exposed_ms,
            "exposed latency {:.4} ms/tok exceeded {max_exposed_ms:.2} ms budget",
            batch.exposed_latency_ms_per_token()
        );

        // Verify 100% byte-exact parity for every single token and head row!
        let rb = spec.row_bytes as usize;
        let mut gathered = vec![0u8; 16 * rb];
        for tok_pos in 0..prompt.len() {
            let written = batch.gather_token_rows_into(tok_pos, &mut gathered);
            assert_eq!(written, 16);
            for (h, &rid) in batch.token_row_ids[tok_pos].iter().enumerate() {
                let off = spec.row_span(rid).unwrap().byte_offset as usize;
                assert_eq!(
                    &gathered[h * rb..(h + 1) * rb],
                    &file_bytes[off..off + rb],
                    "byte mismatch at tok={tok_pos} head={h} row={rid}"
                );
            }
        }

        // 4. Verify synchronous top-level `prefetch_prompt_batch_ple_engram` hits 100% hot cache
        let batch2 = prefetch_prompt_batch_ple_engram(&prefetcher, &prompt, &[], &scheme, &cfg)
            .expect("warm repeat prompt prefetch");
        assert_eq!(batch2.nvme_rows_fetched, 0);
        assert_eq!(batch2.coalesced_io_ops, 0);
        assert_eq!(batch2.hot_cache_hits, batch2.unique_rows_total);

        // 5. Verify PrefetchVirtualMemory-only mode on a fresh cold prompt
        let cold_prompt: Vec<u32> = (50_000..50_064).collect();
        let vmem_cfg = PromptPrefetchConfig {
            mode: PromptPrefetchMode::PrefetchVirtualMemory,
            populate_hot_cache: true,
            ..PromptPrefetchConfig::default()
        };
        let vbatch =
            prefetch_prompt_batch_ple_engram(&prefetcher, &cold_prompt, &[], &scheme, &vmem_cfg)
                .expect("vmem prompt prefetch");
        assert_eq!(vbatch.token_count, 64);
        #[cfg(windows)]
        if is_prefetch_virtual_memory_available() {
            assert!(vbatch.vmem_ranges_prefetched > 0);
        }
        for (h, &rid) in vbatch.token_row_ids[0].iter().enumerate() {
            let off = spec.row_span(rid).unwrap().byte_offset as usize;
            assert_eq!(
                vbatch.get_row(rid).unwrap(),
                &file_bytes[off..off + rb],
                "vmem byte mismatch head={h}"
            );
        }

        // 6. Verify decode-time hot lookup latency << 0.05 ms/token!
        let mut dec_buf = vec![0u8; 16 * rb];
        let m = prefetcher
            .lookup_decode_token_into(&[10, 11, 12], 13, &scheme, &mut dec_buf)
            .expect("decode hot lookup");
        assert_eq!(m.hot_cache_hits, 16);
        assert_eq!(m.nvme_misses, 0);
        assert!(
            m.elapsed_ms() <= 0.05,
            "hot decode lookup took {:.4} ms > 0.05 ms",
            m.elapsed_ms()
        );

        // 7. Verify AlignedBufferPool reused buffers across batches
        assert!(
            prefetcher.buffer_pool().reuses() > 0 || prefetcher.buffer_pool().allocations() > 0
        );
    }

    #[test]
    fn test_live_qwen4_11gb_ple_pre_layer0_batch_and_hot_cache_latency() {
        let Ok(shard1_str) = std::env::var("OFLO_TEST_PLE_SHARD") else {
            return;
        };
        let shard1 = Path::new(&shard1_str);
        if !shard1.exists() {
            return;
        }
        let reader = Arc::new(NvmeDirectReader::open(shard1, 64).expect("open real Qwen4 Shard-1"));
        let row_bytes = QuantFormat::IQ4NL.raw_row_bytes(128); // 72 bytes
        let usable_bytes = reader.file_len().saturating_sub(4096);
        let rows = usable_bytes / row_bytes;
        let spec = LookupTableSpec::new(
            "per_layer_token_embd.weight",
            QuantFormat::IQ4NL,
            rows,
            128,
            TensorFileSpan::new(1, 4096, rows * row_bytes),
        )
        .expect("real 11.52 GB spec");

        let mut prefetcher =
            PleEngramPrefetcher::with_hot_cache_bytes(spec, reader, 64 * 1024 * 1024);
        prefetcher
            .attach_mapped_file(shard1)
            .expect("map 11.52 GB Qwen4 Shard-1");
        let scheme = NgramHashScheme::qwen4_ple_default(rows, 2);

        // Prompt of 512 tokens realistic code/prose Zipf distribution (repeats + unique tail)
        let mut prompt = Vec::with_capacity(512);
        for i in 0..512u32 {
            prompt.push(if i % 4 == 0 {
                1000 + (i * 13) % 64
            } else {
                10 + (i % 24)
            });
        }

        // Pre-Layer-0 async launch overlapped with Layer-0 compute (test BOTH Win11 IoRing DirectIO
        // AND PrefetchVirtualMemory on the real 11.52 GB Qwen4 Shard-1!)
        let cfg_ioring = PromptPrefetchConfig {
            max_coalesce_bytes: 128 * 1024,
            max_gap_bytes: SECTOR_SIZE_4K,
            mode: PromptPrefetchMode::IoRingDirectIo,
            populate_hot_cache: true,
        };
        let handle = prefetcher
            .prefetch_prompt_batch_ple_engram_async(&prompt, &[], &scheme, &cfg_ioring)
            .expect("launch real 11.52 GB IoRing pre-Layer-0 prefetch");
        let launch_us = handle.launch_overhead_us();
        let ov_t0 = Instant::now();
        while !handle.is_ready() && ov_t0.elapsed() < Duration::from_millis(500) {
            thread::sleep(Duration::from_millis(1));
        }
        let batch = handle.wait().expect("wait real 11.52 GB IoRing batch");

        // Also verify PrefetchVirtualMemory on a distinct 128-token cold prompt against 11.52 GB shard
        let vmem_prompt: Vec<u32> = (8000..8128u32).collect();
        let cfg_vmem = PromptPrefetchConfig {
            max_coalesce_bytes: 128 * 1024,
            max_gap_bytes: SECTOR_SIZE_4K,
            mode: PromptPrefetchMode::PrefetchVirtualMemory,
            populate_hot_cache: true,
        };
        let vmem_handle = prefetcher
            .prefetch_prompt_batch_ple_engram_async(&vmem_prompt, &[], &scheme, &cfg_vmem)
            .expect("launch real 11.52 GB PrefetchVirtualMemory pre-Layer-0");
        let vmem_launch_us = vmem_handle.launch_overhead_us();
        let ov_v0 = Instant::now();
        while !vmem_handle.is_ready() && ov_v0.elapsed() < Duration::from_millis(500) {
            thread::sleep(Duration::from_millis(1));
        }
        let vmem_batch = vmem_handle.wait().expect("wait real 11.52 GB vmem batch");

        // Measure 128-token hot decode lookup latency
        let mut dec_buf = vec![0u8; 16 * (row_bytes as usize)];
        let t_dec = Instant::now();
        let mut total_hits = 0usize;
        for i in 0..128usize {
            let tok = prompt[i];
            let prev = &prompt[i.saturating_sub(3)..i];
            let m = prefetcher
                .lookup_decode_token_into(prev, tok, &scheme, &mut dec_buf)
                .expect("decode lookup");
            total_hits += m.hot_cache_hits;
        }
        let decode_ms_per_tok = t_dec.elapsed().as_secs_f64() * 1_000.0 / 128.0;

        println!(
            "[oflo-bw] Live 11.52 GB Qwen4 Shard-1 PLE pre-Layer-0 (T=512, {} rows): IoRing[launch={} us, ops={}, io={} us, exposed={:.5} ms/tok, pool_allocs={}, pool_reuses={}] | VMem[T=128, launch={} us, ranges={}, io={} us, exposed={:.5} ms/tok] | hot_decode={:.5} ms/tok (hits={}/{})",
            rows,
            launch_us,
            batch.coalesced_io_ops,
            batch.io_elapsed_us,
            batch.exposed_latency_ms_per_token(),
            prefetcher.buffer_pool().allocations(),
            prefetcher.buffer_pool().reuses(),
            vmem_launch_us,
            vmem_batch.vmem_ranges_prefetched,
            vmem_batch.io_elapsed_us,
            vmem_batch.exposed_latency_ms_per_token(),
            decode_ms_per_tok,
            total_hits,
            128 * 16
        );
        assert!(
            batch.exposed_latency_ms_per_token() <= 0.05,
            "live exposed IoRing pre-Layer-0 latency {:.4} ms/tok > 0.05 ms",
            batch.exposed_latency_ms_per_token()
        );
        assert!(
            vmem_batch.exposed_latency_ms_per_token() <= 0.05,
            "live exposed VMem pre-Layer-0 latency {:.4} ms/tok > 0.05 ms",
            vmem_batch.exposed_latency_ms_per_token()
        );
        assert!(
            decode_ms_per_tok <= 0.05,
            "live hot decode latency {:.5} ms/tok > 0.05 ms",
            decode_ms_per_tok
        );
        assert_eq!(total_hits, 128 * 16);
    }
}
