//! Zero-Repack PLE (11.52 GB `Qwen4-35B-A3B`) & DeepSeek Engram (110 GB) Prefetcher.
//!
//! Keeps giant lookup tables strictly verbatim in their original GGUF shard (`TensorFileSpan`)
//! without ever copying or repacking them into `.oflo-bw`, coalesces 4 KiB NVMe sectors across
//! prompt tokens and n-gram heads, and issues batched `IoRing` / `OVERLAPPED` DirectIO reads
//! before Layer 0 (pre-Layer-0 batch prefetch) and one token ahead during decode.

use crate::nvme_overlapped::{AlignedIoBuffer, NvmeDirectReader};
use crate::BwError;
use oflo_tensor::{align_down_4k, align_up_4k, DirectIoSpan, QuantFormat, TensorFileSpan, SECTOR_SIZE_4K};
use rustc_hash::FxHashMap;
use std::sync::Arc;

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
        Ok(TensorFileSpan::new(
            self.source_span.file_id,
            self.source_span.byte_offset + row_idx * self.row_bytes,
            self.row_bytes,
        ))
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

/// Async DirectIO prefetcher for verbatim PLE / Engram tables.
pub struct PleEngramPrefetcher {
    spec: LookupTableSpec,
    reader: Arc<NvmeDirectReader>,
}

impl PleEngramPrefetcher {
    pub fn new(spec: LookupTableSpec, reader: Arc<NvmeDirectReader>) -> Self {
        Self { spec, reader }
    }

    #[inline]
    pub fn spec(&self) -> &LookupTableSpec {
        &self.spec
    }

    #[inline]
    pub fn reader(&self) -> &NvmeDirectReader {
        &self.reader
    }

    /// Prefetches an arbitrary set of table row indices via coalesced 4 KiB-aligned DirectIO
    /// reads (`IoRing` or `OVERLAPPED`). Adjacent rows falling within `max_coalesce_bytes`
    /// (default 64 KiB) are merged into a single NVMe read to minimize IOPS.
    pub fn prefetch_rows_batch(
        &self,
        row_indices: &[u64],
        max_coalesce_bytes: u64,
    ) -> Result<PrefetchedLookupBatch, BwError> {
        let mut unique_rows: Vec<u64> = row_indices.to_vec();
        unique_rows.sort_unstable();
        unique_rows.dedup();

        if unique_rows.is_empty() {
            return Ok(PrefetchedLookupBatch {
                row_bytes: self.spec.row_bytes as usize,
                rows: FxHashMap::default(),
                coalesced_io_ops: 0,
                logical_rows_requested: 0,
                disk_bytes_read: 0,
            });
        }

        // Convert every unique row into its exact TensorFileSpan and coalesce contiguous 4 KiB windows.
        let mut row_spans = Vec::with_capacity(unique_rows.len());
        for &r in &unique_rows {
            row_spans.push((r, self.spec.row_span(r)?));
        }

        struct CoalescedChunk {
            dio: DirectIoSpan,
            members: Vec<(u64, u64)>, // (row_idx, absolute_byte_offset)
        }

        let max_win = align_up_4k(max_coalesce_bytes.max(SECTOR_SIZE_4K));
        let mut chunks: Vec<CoalescedChunk> = Vec::new();
        for (row_idx, span) in row_spans {
            let s4k = align_down_4k(span.byte_offset);
            let e4k = align_up_4k(span.byte_offset + span.byte_len);

            if let Some(last) = chunks.last_mut() {
                let last_end = last.dio.sector_offset_4k + last.dio.aligned_len;
                let merged_end = last_end.max(e4k);
                let merged_len = merged_end - last.dio.sector_offset_4k;
                if s4k <= last_end && merged_len <= max_win {
                    last.dio.aligned_len = merged_len;
                    last.members.push((row_idx, span.byte_offset));
                    continue;
                }
            }

            chunks.push(CoalescedChunk {
                dio: DirectIoSpan {
                    file_id: span.file_id,
                    sector_offset_4k: s4k,
                    aligned_len: e4k - s4k,
                    lead_pad: 0,
                    exact_len: e4k - s4k,
                },
                members: vec![(row_idx, span.byte_offset)],
            });
        }

        let dio_spans: Vec<DirectIoSpan> = chunks.iter().map(|c| c.dio).collect();
        let mut bufs = Vec::with_capacity(dio_spans.len());
        for d in &dio_spans {
            bufs.push(AlignedIoBuffer::alloc_4k(d.aligned_len as usize)?);
        }

        let transferred = self.reader.read_spans_batch(&dio_spans, &mut bufs)?;
        let mut disk_bytes_read = 0u64;
        let row_len = self.spec.row_bytes as usize;
        let mut rows = FxHashMap::default();
        rows.reserve(unique_rows.len());

        for ((chunk, buf), &n_read) in chunks.iter().zip(bufs.iter()).zip(transferred.iter()) {
            disk_bytes_read += n_read as u64;
            let base = chunk.dio.sector_offset_4k;
            let data = buf.as_slice();
            for &(row_idx, abs_off) in &chunk.members {
                let rel = (abs_off - base) as usize;
                if rel + row_len > n_read {
                    return Err(BwError::DirectIo(format!(
                        "PLE/Engram short read for row {row_idx}: rel={} len={} read={}",
                        rel, row_len, n_read
                    )));
                }
                rows.insert(row_idx, data[rel..rel + row_len].to_vec());
            }
        }

        Ok(PrefetchedLookupBatch {
            row_bytes: row_len,
            rows,
            coalesced_io_ops: chunks.len(),
            logical_rows_requested: row_indices.len(),
            disk_bytes_read,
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
