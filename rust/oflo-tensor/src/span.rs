//! Multi-shard file spans, 4 KiB DirectIO/IoRing sector alignment, and contiguous
//! `[gate, up, down]` expert slab layout geometry.

use serde::{Deserialize, Serialize};

pub const SECTOR_SIZE_4K: u64 = 4096;

#[inline]
pub const fn align_up_4k(val: u64) -> u64 {
    (val + (SECTOR_SIZE_4K - 1)) & !(SECTOR_SIZE_4K - 1)
}

#[inline]
pub const fn align_down_4k(val: u64) -> u64 {
    val & !(SECTOR_SIZE_4K - 1)
}

/// Exact byte span of a tensor or slice inside a multi-shard GGUF or `.oflo-bw` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorFileSpan {
    pub file_id: u16,
    pub byte_offset: u64,
    pub byte_len: u64,
}

/// 4 KiB-aligned DirectIO / Win11 `IoRing` sector read window wrapping a `TensorFileSpan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DirectIoSpan {
    pub file_id: u16,
    /// Strictly divisible by 4096.
    pub sector_offset_4k: u64,
    /// Strictly divisible by 4096.
    pub aligned_len: u64,
    /// Byte offset inside the aligned read buffer where logical data begins (`0..4095`).
    pub lead_pad: u32,
    pub exact_len: u64,
}

impl TensorFileSpan {
    #[inline]
    pub const fn new(file_id: u16, byte_offset: u64, byte_len: u64) -> Self {
        Self {
            file_id,
            byte_offset,
            byte_len,
        }
    }

    /// Computes the minimal 4 KiB sector-aligned read span for `FILE_FLAG_NO_BUFFERING` / `IoRing`.
    #[inline]
    pub const fn to_direct_io_span(self) -> DirectIoSpan {
        let start = align_down_4k(self.byte_offset);
        let lead_pad = (self.byte_offset - start) as u32;
        let end = align_up_4k(self.byte_offset + self.byte_len);
        DirectIoSpan {
            file_id: self.file_id,
            sector_offset_4k: start,
            aligned_len: end - start,
            lead_pad,
            exact_len: self.byte_len,
        }
    }
}

/// Single-read contiguous `[gate, up, down]` expert slab layout inside `.oflo-bw` (3x fewer NVMe IOPS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExpertSlabLayout {
    pub gate_offset: u64,
    pub up_offset: u64,
    pub down_offset: u64,
    pub exact_bytes: u32,
    pub aligned_4k_bytes: u32,
}

impl ExpertSlabLayout {
    /// Packs `gate`, `up`, and `down` contiguously at 64-byte boundaries inside a single 4 KiB-aligned slab.
    pub const fn from_part_sizes(gate_bytes: u64, up_bytes: u64, down_bytes: u64) -> Self {
        const fn align64(v: u64) -> u64 {
            (v + 63) & !63
        }
        let gate_offset = 0;
        let up_offset = align64(gate_bytes);
        let down_offset = align64(up_offset + up_bytes);
        let exact = down_offset + down_bytes;
        let aligned_4k = align_up_4k(exact);
        Self {
            gate_offset,
            up_offset,
            down_offset,
            exact_bytes: exact as u32,
            aligned_4k_bytes: aligned_4k as u32,
        }
    }
}
