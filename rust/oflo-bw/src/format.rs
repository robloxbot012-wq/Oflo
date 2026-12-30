//! `OFLOBW01` binary artifact format, CRC32C integrity checks, and 4 KiB-aligned
//! directory structures for tensors, contiguous `[gate, up, down]` MoE expert slabs,
//! and verbatim PLE / Engram lookup spans.

use crate::BwError;
use oflo_tensor::{ExpertSlabLayout, QuantFormat, RepackLayout, TensorFileSpan, SECTOR_SIZE_4K};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

pub const OFLO_BW_MAGIC: [u8; 8] = *b"OFLOBW01";
pub const OFLO_BW_VERSION: u32 = 1;
pub const OFLO_BW_HEADER_SECTOR_BYTES: u64 = SECTOR_SIZE_4K;

/// Layout flags bitmask recorded in the `OFLOBW01` file header.
pub const OFLO_BW_FLAG_TILE128_SOA: u32 = 1 << 0;
pub const OFLO_BW_FLAG_EXPERT_SLAB_4K: u32 = 1 << 1;
pub const OFLO_BW_FLAG_VERBATIM_LOOKUPS: u32 = 1 << 2;

/// Target GPU / CPU execution track stored in cache keys and header metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum TargetSmTrack {
    CpuOnly = 0,
    Sm120GeForce = 120,
    Sm100Datacenter = 100,
    Sm89Ada = 89,
    Sm86Ampere = 86,
}

impl TargetSmTrack {
    pub const fn as_tag(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpu",
            Self::Sm120GeForce => "sm120",
            Self::Sm100Datacenter => "sm100",
            Self::Sm89Ada => "sm89",
            Self::Sm86Ampere => "sm86",
        }
    }

    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::CpuOnly),
            120 => Some(Self::Sm120GeForce),
            100 => Some(Self::Sm100Datacenter),
            89 => Some(Self::Sm89Ada),
            86 => Some(Self::Sm86Ampere),
            _ => None,
        }
    }
}

/// Fixed-layout little-endian header at byte 0 of an `.oflo-bw` file (padded to 4096 B).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfloBwHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub target_track: TargetSmTrack,
    pub layout_flags: u32,
    pub gguf_sha256: [u8; 32],
    pub tensor_count: u32,
    pub expert_slice_count: u32,
    pub lookup_count: u32,
    pub directory_offset: u64,
    pub directory_len: u64,
    pub directory_crc32c: u32,
}

impl OfloBwHeader {
    pub const ENCODED_BYTES: usize = 84;

    pub fn encode(&self) -> [u8; Self::ENCODED_BYTES] {
        let mut buf = [0u8; Self::ENCODED_BYTES];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&(self.target_track as u32).to_le_bytes());
        buf[16..20].copy_from_slice(&self.layout_flags.to_le_bytes());
        buf[20..52].copy_from_slice(&self.gguf_sha256);
        buf[52..56].copy_from_slice(&self.tensor_count.to_le_bytes());
        buf[56..60].copy_from_slice(&self.expert_slice_count.to_le_bytes());
        buf[60..64].copy_from_slice(&self.lookup_count.to_le_bytes());
        buf[64..72].copy_from_slice(&self.directory_offset.to_le_bytes());
        buf[72..80].copy_from_slice(&self.directory_len.to_le_bytes());
        buf[80..84].copy_from_slice(&self.directory_crc32c.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self, BwError> {
        if buf.len() < Self::ENCODED_BYTES {
            return Err(BwError::CorruptHeader("truncated OFLOBW01 header".into()));
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        if magic != OFLO_BW_MAGIC {
            return Err(BwError::InvalidMagic(magic));
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if version != OFLO_BW_VERSION {
            return Err(BwError::UnsupportedVersion(version));
        }
        let track_raw = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        let target_track = TargetSmTrack::from_u32(track_raw).ok_or_else(|| {
            BwError::CorruptHeader(format!("unknown target_track {track_raw}"))
        })?;
        let layout_flags = u32::from_le_bytes(buf[16..20].try_into().unwrap());
        let mut gguf_sha256 = [0u8; 32];
        gguf_sha256.copy_from_slice(&buf[20..52]);
        let tensor_count = u32::from_le_bytes(buf[52..56].try_into().unwrap());
        let expert_slice_count = u32::from_le_bytes(buf[56..60].try_into().unwrap());
        let lookup_count = u32::from_le_bytes(buf[60..64].try_into().unwrap());
        let directory_offset = u64::from_le_bytes(buf[64..72].try_into().unwrap());
        let directory_len = u64::from_le_bytes(buf[72..80].try_into().unwrap());
        let directory_crc32c = u32::from_le_bytes(buf[80..84].try_into().unwrap());

        Ok(Self {
            magic,
            version,
            target_track,
            layout_flags,
            gguf_sha256,
            tensor_count,
            expert_slice_count,
            lookup_count,
            directory_offset,
            directory_len,
            directory_crc32c,
        })
    }
}

/// Directory entry for a dense or backbone tensor stored 4 KiB-aligned inside `.oflo-bw`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfloBwTensorEntry {
    pub name: String,
    pub quant: QuantFormat,
    pub layout: RepackLayout,
    pub rows: u64,
    pub cols: u64,
    pub file_offset_4k: u64,
    pub byte_len: u64,
    pub aligned_4k_len: u64,
    pub crc32c: u32,
}

/// Directory entry for one routed MoE expert stored as a single 4 KiB-aligned contiguous
/// `[gate, up, down]` slab (`3x` fewer NVMe IOPS).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfloBwExpertSlice {
    pub layer_idx: u16,
    pub expert_idx: u16,
    pub gate_up_quant: QuantFormat,
    pub down_quant: QuantFormat,
    pub layout: RepackLayout,
    pub hidden_dim: u32,
    pub ffn_dim: u32,
    pub file_offset_4k: u64,
    pub slab: ExpertSlabLayout,
    pub crc32c: u32,
}

/// Verbatim lookup table reference (e.g., 11.52 GB `per_layer_token_embd.weight` PLE or
/// 110 GB DeepSeek Engram) kept untouched in its original GGUF shard with zero repacking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfloBwLookupEntry {
    pub name: String,
    pub quant: QuantFormat,
    pub rows: u64,
    pub cols: u64,
    pub source_span: TensorFileSpan,
}

/// Complete serialized directory stored at `header.directory_offset`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfloBwDirectory {
    pub header: OfloBwHeader,
    pub tensors: Vec<OfloBwTensorEntry>,
    pub experts: Vec<OfloBwExpertSlice>,
    pub lookups: Vec<OfloBwLookupEntry>,
}

fn repack_layout_from_u8(v: u8) -> Result<RepackLayout, BwError> {
    match v {
        0 => Ok(RepackLayout::RawGguf),
        1 => Ok(RepackLayout::Tile128Soa),
        2 => Ok(RepackLayout::Sm120Mxf4Mma),
        3 => Ok(RepackLayout::Sm100Tcgen05),
        _ => Err(BwError::CorruptDirectory(format!("unknown RepackLayout {v}"))),
    }
}

fn write_str(w: &mut impl Write, s: &str) -> Result<(), BwError> {
    let bytes = s.as_bytes();
    w.write_all(&(bytes.len() as u32).to_le_bytes())?;
    w.write_all(bytes)?;
    Ok(())
}

fn read_str(r: &mut impl Read) -> Result<String, BwError> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > 16 * 1024 {
        return Err(BwError::CorruptDirectory(format!(
            "absurd string length {len}"
        )));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| BwError::CorruptDirectory(e.to_string()))
}

fn read_u16(r: &mut impl Read) -> Result<u16, BwError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(r: &mut impl Read) -> Result<u32, BwError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64, BwError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_u8(r: &mut impl Read) -> Result<u8, BwError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

impl OfloBwDirectory {
    /// Serializes the directory tables (tensors, experts, lookups) to an exact little-endian blob.
    pub fn encode_tables(&self) -> Result<Vec<u8>, BwError> {
        let mut out = Vec::with_capacity(
            self.tensors.len() * 64 + self.experts.len() * 64 + self.lookups.len() * 64,
        );
        out.write_all(&(self.tensors.len() as u32).to_le_bytes())?;
        for t in &self.tensors {
            write_str(&mut out, &t.name)?;
            out.write_all(&(t.quant as u16).to_le_bytes())?;
            out.write_all(&[t.layout as u8])?;
            out.write_all(&t.rows.to_le_bytes())?;
            out.write_all(&t.cols.to_le_bytes())?;
            out.write_all(&t.file_offset_4k.to_le_bytes())?;
            out.write_all(&t.byte_len.to_le_bytes())?;
            out.write_all(&t.aligned_4k_len.to_le_bytes())?;
            out.write_all(&t.crc32c.to_le_bytes())?;
        }

        out.write_all(&(self.experts.len() as u32).to_le_bytes())?;
        for e in &self.experts {
            out.write_all(&e.layer_idx.to_le_bytes())?;
            out.write_all(&e.expert_idx.to_le_bytes())?;
            out.write_all(&(e.gate_up_quant as u16).to_le_bytes())?;
            out.write_all(&(e.down_quant as u16).to_le_bytes())?;
            out.write_all(&[e.layout as u8])?;
            out.write_all(&e.hidden_dim.to_le_bytes())?;
            out.write_all(&e.ffn_dim.to_le_bytes())?;
            out.write_all(&e.file_offset_4k.to_le_bytes())?;
            out.write_all(&e.slab.gate_offset.to_le_bytes())?;
            out.write_all(&e.slab.up_offset.to_le_bytes())?;
            out.write_all(&e.slab.down_offset.to_le_bytes())?;
            out.write_all(&e.slab.exact_bytes.to_le_bytes())?;
            out.write_all(&e.slab.aligned_4k_bytes.to_le_bytes())?;
            out.write_all(&e.crc32c.to_le_bytes())?;
        }

        out.write_all(&(self.lookups.len() as u32).to_le_bytes())?;
        for l in &self.lookups {
            write_str(&mut out, &l.name)?;
            out.write_all(&(l.quant as u16).to_le_bytes())?;
            out.write_all(&l.rows.to_le_bytes())?;
            out.write_all(&l.cols.to_le_bytes())?;
            out.write_all(&l.source_span.file_id.to_le_bytes())?;
            out.write_all(&l.source_span.byte_offset.to_le_bytes())?;
            out.write_all(&l.source_span.byte_len.to_le_bytes())?;
        }
        Ok(out)
    }

    pub fn decode_tables(header: OfloBwHeader, bytes: &[u8]) -> Result<Self, BwError> {
        let computed = crc32c(bytes);
        if computed != header.directory_crc32c {
            return Err(BwError::ChecksumMismatch {
                what: "OFLOBW01 directory".into(),
                expected: header.directory_crc32c,
                actual: computed,
            });
        }
        let mut cursor = std::io::Cursor::new(bytes);

        let tensor_count = read_u32(&mut cursor)? as usize;
        if tensor_count != header.tensor_count as usize {
            return Err(BwError::CorruptDirectory(format!(
                "tensor count mismatch: header {} vs table {}",
                header.tensor_count, tensor_count
            )));
        }
        let mut tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = read_str(&mut cursor)?;
            let quant_raw = read_u16(&mut cursor)? as u32;
            let quant = QuantFormat::from_ggml_type(quant_raw).ok_or_else(|| {
                BwError::CorruptDirectory(format!("unknown QuantFormat {quant_raw}"))
            })?;
            let layout = repack_layout_from_u8(read_u8(&mut cursor)?)?;
            let rows = read_u64(&mut cursor)?;
            let cols = read_u64(&mut cursor)?;
            let file_offset_4k = read_u64(&mut cursor)?;
            let byte_len = read_u64(&mut cursor)?;
            let aligned_4k_len = read_u64(&mut cursor)?;
            let crc = read_u32(&mut cursor)?;
            tensors.push(OfloBwTensorEntry {
                name,
                quant,
                layout,
                rows,
                cols,
                file_offset_4k,
                byte_len,
                aligned_4k_len,
                crc32c: crc,
            });
        }

        let expert_count = read_u32(&mut cursor)? as usize;
        if expert_count != header.expert_slice_count as usize {
            return Err(BwError::CorruptDirectory(format!(
                "expert slice count mismatch: header {} vs table {}",
                header.expert_slice_count, expert_count
            )));
        }
        let mut experts = Vec::with_capacity(expert_count);
        for _ in 0..expert_count {
            let layer_idx = read_u16(&mut cursor)?;
            let expert_idx = read_u16(&mut cursor)?;
            let gu_raw = read_u16(&mut cursor)? as u32;
            let dn_raw = read_u16(&mut cursor)? as u32;
            let gate_up_quant = QuantFormat::from_ggml_type(gu_raw).ok_or_else(|| {
                BwError::CorruptDirectory(format!("unknown gate_up QuantFormat {gu_raw}"))
            })?;
            let down_quant = QuantFormat::from_ggml_type(dn_raw).ok_or_else(|| {
                BwError::CorruptDirectory(format!("unknown down QuantFormat {dn_raw}"))
            })?;
            let layout = repack_layout_from_u8(read_u8(&mut cursor)?)?;
            let hidden_dim = read_u32(&mut cursor)?;
            let ffn_dim = read_u32(&mut cursor)?;
            let file_offset_4k = read_u64(&mut cursor)?;
            let gate_offset = read_u64(&mut cursor)?;
            let up_offset = read_u64(&mut cursor)?;
            let down_offset = read_u64(&mut cursor)?;
            let exact_bytes = read_u32(&mut cursor)?;
            let aligned_4k_bytes = read_u32(&mut cursor)?;
            let crc = read_u32(&mut cursor)?;
            experts.push(OfloBwExpertSlice {
                layer_idx,
                expert_idx,
                gate_up_quant,
                down_quant,
                layout,
                hidden_dim,
                ffn_dim,
                file_offset_4k,
                slab: ExpertSlabLayout {
                    gate_offset,
                    up_offset,
                    down_offset,
                    exact_bytes,
                    aligned_4k_bytes,
                },
                crc32c: crc,
            });
        }

        let lookup_count = read_u32(&mut cursor)? as usize;
        if lookup_count != header.lookup_count as usize {
            return Err(BwError::CorruptDirectory(format!(
                "lookup count mismatch: header {} vs table {}",
                header.lookup_count, lookup_count
            )));
        }
        let mut lookups = Vec::with_capacity(lookup_count);
        for _ in 0..lookup_count {
            let name = read_str(&mut cursor)?;
            let quant_raw = read_u16(&mut cursor)? as u32;
            let quant = QuantFormat::from_ggml_type(quant_raw).ok_or_else(|| {
                BwError::CorruptDirectory(format!("unknown lookup QuantFormat {quant_raw}"))
            })?;
            let rows = read_u64(&mut cursor)?;
            let cols = read_u64(&mut cursor)?;
            let file_id = read_u16(&mut cursor)?;
            let byte_offset = read_u64(&mut cursor)?;
            let byte_len = read_u64(&mut cursor)?;
            lookups.push(OfloBwLookupEntry {
                name,
                quant,
                rows,
                cols,
                source_span: TensorFileSpan::new(file_id, byte_offset, byte_len),
            });
        }

        Ok(Self {
            header,
            tensors,
            experts,
            lookups,
        })
    }
}

/// Fast table-driven Castagnoli CRC32C (`0x82F63B78`) with zero external crate dependencies.
const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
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
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crc32c_standard_check_vector() {
        // RFC 3720 / Castagnoli canonical test vector for b"123456789"
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn test_header_and_directory_roundtrip() {
        let mut dir = OfloBwDirectory {
            header: OfloBwHeader {
                magic: OFLO_BW_MAGIC,
                version: OFLO_BW_VERSION,
                target_track: TargetSmTrack::Sm120GeForce,
                layout_flags: OFLO_BW_FLAG_TILE128_SOA
                    | OFLO_BW_FLAG_EXPERT_SLAB_4K
                    | OFLO_BW_FLAG_VERBATIM_LOOKUPS,
                gguf_sha256: [0xAB; 32],
                tensor_count: 1,
                expert_slice_count: 1,
                lookup_count: 1,
                directory_offset: 8192,
                directory_len: 0,
                directory_crc32c: 0,
            },
            tensors: vec![OfloBwTensorEntry {
                name: "blk.0.attn_q.weight".into(),
                quant: QuantFormat::Q4K,
                layout: RepackLayout::Tile128Soa,
                rows: 2048,
                cols: 2048,
                file_offset_4k: 4096,
                byte_len: 2_359_296,
                aligned_4k_len: 2_359_296,
                crc32c: 0x1234_5678,
            }],
            experts: vec![OfloBwExpertSlice {
                layer_idx: 0,
                expert_idx: 42,
                gate_up_quant: QuantFormat::IQ3S,
                down_quant: QuantFormat::IQ4XS,
                layout: RepackLayout::Tile128Soa,
                hidden_dim: 2048,
                ffn_dim: 512,
                file_offset_4k: 4096 * 1024,
                slab: ExpertSlabLayout::from_part_sizes(450_560, 450_560, 557_056),
                crc32c: 0xCAFE_BABE,
            }],
            lookups: vec![OfloBwLookupEntry {
                name: "per_layer_token_embd.weight".into(),
                quant: QuantFormat::IQ4NL,
                rows: 160_003_584,
                cols: 128,
                source_span: TensorFileSpan::new(1, 4096, 11_520_258_048),
            }],
        };

        let table_bytes = dir.encode_tables().expect("encode_tables");
        dir.header.directory_len = table_bytes.len() as u64;
        dir.header.directory_crc32c = crc32c(&table_bytes);

        let hdr_bytes = dir.header.encode();
        let hdr_back = OfloBwHeader::decode(&hdr_bytes).expect("decode header");
        assert_eq!(hdr_back, dir.header);

        let dir_back = OfloBwDirectory::decode_tables(hdr_back, &table_bytes).expect("decode dir");
        assert_eq!(dir_back, dir);
    }
}
