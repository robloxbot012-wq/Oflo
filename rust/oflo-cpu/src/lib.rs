//! `oflo-cpu`: Zen 5 AVX-512 / AVX2 Single-Copy `OfloTile128` Hybrid Compute Engine.
//!
//! Reads the exact same 64-byte-aligned 32-row single-copy `OfloTile128` layout consumed
//! by Blackwell CUDA kernels (`cuda/include/oflo_tile128.cuh` and `oflo-bw`), eliminating
//! duplicate host weight mirrors while saturating dual-channel DDR5 bandwidth across
//! physical Zen 5 cores via a futexless `_mm_pause()` spin-wait thread pool.

pub mod avx2_fallback;
pub mod avx512_lowbit;
pub mod avx512_tile128;
pub mod detect;
pub mod hybrid_exec;
pub mod ple_gather;
pub mod pool;

pub use detect::{
    detect_cpu_features, query_physical_core_topology, CpuFeatures, CpuVendor,
    PhysicalCoreAffinity, SimdTier,
};
pub use hybrid_exec::{
    compute_dense_col_split, compute_dense_split, compute_optimal_dense_col_split,
    compute_optimal_dense_split, execute_dense_cpu_col_split, execute_dense_cpu_col_split_batch,
    execute_dense_cpu_split, execute_dense_cpu_split_batch, execute_dense_layer_strip_gemv,
    execute_dense_layer_strip_gemv_m1, merge_dense_col_split, CpuExpertTask, DenseColSplitPlan,
    DenseLayerStripDesc, DenseSplitBandwidthProfile, DenseSplitPlan, ExpertWeightsView,
    HybridMoeExecutor,
};
pub use ple_gather::{
    dequant_iq4nl_row, gather_engram_ngram, gather_ple_iq4nl_16head_reduced,
    gather_ple_iq4nl_heads, hash_ngram_head, EngramTableConfig, LookupQuant, PleTableConfig,
    IQ4_NL_BLOCK_BYTES, QWEN4_PLE_HEADS, QWEN4_PLE_ROW_DIM,
};
pub use pool::{
    calibrate_hot_spin_iters_uncached, calibrated_hot_spin_iters, cpu_pause, PoolConfig, SpinPool,
};

pub use oflo_tensor::{QuantCapabilityMask, QuantFormat};

/// Output rows packed per single-copy `OfloTile128` SoA tile (exact match to `oflo_abi.h`).
pub const OFLO_TILE_ROWS: usize = 32;

/// Bitmask of all 25 [`QuantFormat`] variants natively supported by `oflo-cpu`.
#[inline]
pub const fn cpu_quant_capability_mask() -> QuantCapabilityMask {
    QuantCapabilityMask::from_formats(QuantFormat::ALL)
}

/// CPU-side convenience helpers on [`QuantFormat`] preserving ergonomic `usize` accessors
/// and compatibility with callers expecting `ALL_SUPPORTED`, `raw_block_bytes`, and `is_dense`.
pub trait QuantFormatCpuExt {
    /// All 25 [`QuantFormat`] variants supported by `oflo-cpu`.
    const ALL_SUPPORTED: &'static [QuantFormat];

    /// Raw GGUF block size in bytes as `usize`.
    fn raw_block_bytes(self) -> usize;

    /// True for unquantized dense formats (`F32`, `F16`, `BF16`, `FP8E4M3`).
    #[allow(clippy::wrong_self_convention)]
    fn is_dense(self) -> bool;

    /// Raw GGUF block element count as `usize`.
    fn block_elems_usize(self) -> usize;

    /// Columns per single-copy 32-row `OfloTile128` tile as `usize`.
    fn tile128_k_usize(self) -> usize;

    /// Byte size of one 32-row `OfloTile128` tile as `usize`.
    fn tile128_bytes_usize(self) -> usize;
}

impl QuantFormatCpuExt for QuantFormat {
    const ALL_SUPPORTED: &'static [QuantFormat] = QuantFormat::ALL;

    #[inline]
    fn raw_block_bytes(self) -> usize {
        self.block_bytes() as usize
    }

    #[inline]
    fn is_dense(self) -> bool {
        !self.is_quantized()
    }

    #[inline]
    fn block_elems_usize(self) -> usize {
        self.block_elems() as usize
    }

    #[inline]
    fn tile128_k_usize(self) -> usize {
        self.tile128_k() as usize
    }

    #[inline]
    fn tile128_bytes_usize(self) -> usize {
        self.tile128_bytes() as usize
    }
}

/// Weight memory layout consumed by `oflo-cpu` microkernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WeightLayout {
    RawGguf = 0,
    Tile128SoA = 1,
}

impl From<oflo_tensor::RepackLayout> for WeightLayout {
    #[inline]
    fn from(layout: oflo_tensor::RepackLayout) -> Self {
        match layout {
            oflo_tensor::RepackLayout::RawGguf => Self::RawGguf,
            _ => Self::Tile128SoA,
        }
    }
}

/// Exact GGUF `IQ4_NL` / `IQ4_XS` 16-entry signed codebook.
pub const IQ4NL_KVALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact OCP `MXFP4` E2M1 doubled signed codebook (multiplied by `e8m0_to_f32_half`).
pub const MXFP4_KVALUES: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

/// IEEE-754 binary16 -> binary32 exact decode.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << shift) & 0x03FF;
            let new_exp = (127 - 14 - shift) << 23;
            sign | new_exp | (norm_mant << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        let new_exp = (exp + (127 - 15)) << 23;
        sign | new_exp | (mant << 13)
    };
    f32::from_bits(out)
}

/// IEEE-754 binary32 -> binary16 round-to-nearest-even encode.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let truncated = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round_up = rem > half || (rem == half && (truncated & 1) != 0);
        return sign | (truncated + u32::from(round_up)) as u16;
    }

    let half_exp = ((unbiased + 15) as u16) << 10;
    let truncated = mant >> 13;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (truncated & 1) != 0);
    let rounded = (half_exp as u32) + truncated + u32::from(round_up);
    if rounded >= 0x7C00 {
        sign | 0x7C00
    } else {
        sign | (rounded as u16)
    }
}

/// BF16 -> FP32 exact decode.
#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// FP32 -> BF16 round-to-nearest-even encode.
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// OCP E8M0 half-scaled exponent -> FP32 (`0.5 * 2^(e - 127)` for doubled `MXFP4_KVALUES`).
#[inline(always)]
pub fn e8m0_to_f32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << e
    } else {
        ((e - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

/// Precomputed 256-entry L1-resident OCP FP8 E4M3FN -> FP32 lookup table (1 KiB).
pub const FP8_E4M3_TO_F32_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let code = i as u8;
        let sign = ((code & 0x80) as u32) << 24;
        let exp = ((code >> 3) & 0x0F) as u32;
        let mant = (code & 0x07) as u32;
        lut[i] = if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                // mant * 2^-9
                let v = (mant as f32) / 512.0f32;
                if sign != 0 { -v } else { v }
            }
        } else if exp == 15 && mant == 7 {
            f32::from_bits(sign | 0x7FC0_0000)
        } else {
            f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
        };
        i += 1;
    }
    lut
};

#[inline(always)]
pub fn fp8_e4m3_to_f32(code: u8) -> f32 {
    FP8_E4M3_TO_F32_LUT[code as usize]
}

/// Computes exact byte offset to `row_start` in a matrix `[rows, cols]`.
#[inline]
pub fn weight_row_range_byte_offset(
    row_start: usize,
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
) -> usize {
    if !quant.supports_tile128() || layout == WeightLayout::RawGguf {
        let blocks_per_row = cols / (quant.block_elems() as usize);
        row_start * blocks_per_row * quant.raw_block_bytes()
    } else {
        debug_assert_eq!(row_start % OFLO_TILE_ROWS, 0);
        let tile_row = row_start / OFLO_TILE_ROWS;
        let k_tiles = cols / (quant.tile128_k() as usize);
        tile_row * k_tiles * (quant.tile128_bytes() as usize)
    }
}

/// Exact bit-for-bit repacker from row-major raw GGUF blocks to single-copy 32-row
/// 64B-aligned `OfloTile128` SoA layout (0.0% bloat, 0 ULP identity with `oflo_tile128.cuh`).
/// Non-Tile128 formats (dense formats and legacy `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q2K`/`Q3K`)
/// are preserved verbatim in raw row-major order consistent with [`QuantFormat::supports_tile128`].
pub fn repack_raw_gguf_to_tile128(
    raw_gguf: &[u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
) -> Vec<u8> {
    if !quant.supports_tile128() {
        return raw_gguf.to_vec();
    }
    let tk = quant.tile128_k() as usize;
    assert_eq!(cols % tk, 0, "cols ({cols}) must be a multiple of tile128_k ({tk})");
    let row_tiles = rows.div_ceil(OFLO_TILE_ROWS);
    let k_tiles = cols / tk;
    let tbytes = quant.tile128_bytes() as usize;
    let bbytes = quant.raw_block_bytes();
    let blocks_per_row = cols / (quant.block_elems() as usize);
    let row_stride = blocks_per_row * bbytes;

    let mut out = vec![0u8; row_tiles * k_tiles * tbytes];

    for tr in 0..row_tiles {
        for kt in 0..k_tiles {
            let tile_base = (tr * k_tiles + kt) * tbytes;
            let tile = &mut out[tile_base..tile_base + tbytes];

            for lr in 0..OFLO_TILE_ROWS {
                let row = tr * OFLO_TILE_ROWS + lr;
                if row >= rows {
                    break;
                }
                let rptr = &raw_gguf[row * row_stride..(row + 1) * row_stride];
                match quant {
                    QuantFormat::Q4K => {
                        let b = &rptr[kt * 144..(kt + 1) * 144];
                        tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]); // d
                        tile[64 + lr * 2..64 + lr * 2 + 2].copy_from_slice(&b[2..4]); // dmin
                        tile[128 + lr * 12..128 + lr * 12 + 12].copy_from_slice(&b[4..16]); // scales
                        tile[512 + lr * 128..512 + lr * 128 + 128].copy_from_slice(&b[16..144]); // qs
                    }
                    QuantFormat::Q5K => {
                        let b = &rptr[kt * 176..(kt + 1) * 176];
                        tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]); // d
                        tile[64 + lr * 2..64 + lr * 2 + 2].copy_from_slice(&b[2..4]); // dmin
                        tile[128 + lr * 12..128 + lr * 12 + 12].copy_from_slice(&b[4..16]); // scales
                        tile[512 + lr * 32..512 + lr * 32 + 32].copy_from_slice(&b[16..48]); // qh
                        tile[1536 + lr * 128..1536 + lr * 128 + 128].copy_from_slice(&b[48..176]); // qs
                    }
                    QuantFormat::Q6K => {
                        let b = &rptr[kt * 210..(kt + 1) * 210];
                        // RawQ6K: ql[128], qh[64], scales[16], d[2]
                        // Tile128Q6K: d[32](64B), scales[32][16](512B), qh[32][64](2048B), ql[32][128](4096B)
                        tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[208..210]); // d
                        tile[64 + lr * 16..64 + lr * 16 + 16].copy_from_slice(&b[192..208]); // scales
                        tile[576 + lr * 64..576 + lr * 64 + 64].copy_from_slice(&b[128..192]); // qh
                        tile[2624 + lr * 128..2624 + lr * 128 + 128].copy_from_slice(&b[0..128]); // ql
                    }
                    QuantFormat::IQ4XS => {
                        let b = &rptr[kt * 136..(kt + 1) * 136];
                        tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]); // d
                        tile[64 + lr * 2..64 + lr * 2 + 2].copy_from_slice(&b[2..4]); // scales_h
                        tile[128 + lr * 4..128 + lr * 4 + 4].copy_from_slice(&b[4..8]); // scales_l
                        tile[256 + lr * 128..256 + lr * 128 + 128].copy_from_slice(&b[8..136]); // qs
                    }
                    QuantFormat::IQ3S => {
                        let b = &rptr[kt * 110..(kt + 1) * 110];
                        // RawIQ3S: d[2], qs[64], qh[8], signs[32], scales[4]
                        // Tile128IQ3S: d[32](64), scales[32][4](128), qh[32][8](256), signs[32][32](1024), qs[32][64](2048)
                        tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]); // d
                        tile[64 + lr * 4..64 + lr * 4 + 4].copy_from_slice(&b[106..110]); // scales
                        tile[192 + lr * 8..192 + lr * 8 + 8].copy_from_slice(&b[66..74]); // qh
                        tile[448 + lr * 32..448 + lr * 32 + 32].copy_from_slice(&b[74..106]); // signs
                        tile[1472 + lr * 64..1472 + lr * 64 + 64].copy_from_slice(&b[2..66]); // qs
                    }
                    QuantFormat::IQ3XXS => {
                        let b = &rptr[kt * 98..(kt + 1) * 98];
                        tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]); // d
                        tile[64 + lr * 96..64 + lr * 96 + 96].copy_from_slice(&b[2..98]); // qs
                    }
                    QuantFormat::IQ2XXS => {
                        let b = &rptr[kt * 66..(kt + 1) * 66];
                        tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]); // d
                        tile[64 + lr * 64..64 + lr * 64 + 64].copy_from_slice(&b[2..66]); // qs
                    }
                    QuantFormat::IQ2XS => {
                        let b = &rptr[kt * 74..(kt + 1) * 74];
                        // RawIQ2XS: d[2], qs[64], scales[8]
                        // Tile128IQ2XS: d[32](64), scales[32][8](256), qs[32][64](2048)
                        tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]); // d
                        tile[64 + lr * 8..64 + lr * 8 + 8].copy_from_slice(&b[66..74]); // scales
                        tile[320 + lr * 64..320 + lr * 64 + 64].copy_from_slice(&b[2..66]); // qs
                    }
                    QuantFormat::IQ2S => {
                        let b = &rptr[kt * 82..(kt + 1) * 82];
                        // RawIQ2S: d[2], qs[64], qh[8], scales[8]
                        // Tile128IQ2S: d[32](64), scales[32][8](256), qh[32][8](256), qs[32][64](2048)
                        tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]); // d
                        tile[64 + lr * 8..64 + lr * 8 + 8].copy_from_slice(&b[74..82]); // scales
                        tile[320 + lr * 8..320 + lr * 8 + 8].copy_from_slice(&b[66..74]); // qh
                        tile[576 + lr * 64..576 + lr * 64 + 64].copy_from_slice(&b[2..66]); // qs
                    }
                    QuantFormat::IQ1S => {
                        let b = &rptr[kt * 50..(kt + 1) * 50];
                        // RawIQ1S: d[2], qs[32], qh[16]
                        // Tile128IQ1S: d[32](64), qh[32][16](512), qs[32][32](1024)
                        tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]); // d
                        tile[64 + lr * 16..64 + lr * 16 + 16].copy_from_slice(&b[34..50]); // qh
                        tile[576 + lr * 32..576 + lr * 32 + 32].copy_from_slice(&b[2..34]); // qs
                    }
                    QuantFormat::IQ1M => {
                        let b = &rptr[kt * 56..(kt + 1) * 56];
                        // RawIQ1M: qs[32], qh[16], scales[8]
                        // Tile128IQ1M: scales[32][8](256), qh[32][16](512), qs[32][32](1024)
                        tile[lr * 8..lr * 8 + 8].copy_from_slice(&b[48..56]); // scales
                        tile[256 + lr * 16..256 + lr * 16 + 16].copy_from_slice(&b[32..48]); // qh
                        tile[768 + lr * 32..768 + lr * 32 + 32].copy_from_slice(&b[0..32]); // qs
                    }
                    QuantFormat::Q8_0 => {
                        // 4 x RawQ8_0 (34B) -> Tile128Q8_0: d[32][4](256B), qs[32][128](4096B)
                        for sub in 0..4 {
                            let b = &rptr[(kt * 4 + sub) * 34..(kt * 4 + sub + 1) * 34];
                            tile[(lr * 4 + sub) * 2..(lr * 4 + sub) * 2 + 2]
                                .copy_from_slice(&b[0..2]);
                            tile[256 + lr * 128 + sub * 32..256 + lr * 128 + (sub + 1) * 32]
                                .copy_from_slice(&b[2..34]);
                        }
                    }
                    QuantFormat::IQ4NL => {
                        // 4 x RawIQ4NL (18B) -> Tile128IQ4NL: d[32][4](256B), qs[32][64](2048B)
                        for sub in 0..4 {
                            let b = &rptr[(kt * 4 + sub) * 18..(kt * 4 + sub + 1) * 18];
                            tile[(lr * 4 + sub) * 2..(lr * 4 + sub) * 2 + 2]
                                .copy_from_slice(&b[0..2]);
                            tile[256 + lr * 64 + sub * 16..256 + lr * 64 + (sub + 1) * 16]
                                .copy_from_slice(&b[2..18]);
                        }
                    }
                    QuantFormat::MXFP4 => {
                        // 4 x RawMxfp4 (17B) -> Tile128Mxfp4: e[32][4](128B), qs[32][64](2048B)
                        for sub in 0..4 {
                            let b = &rptr[(kt * 4 + sub) * 17..(kt * 4 + sub + 1) * 17];
                            tile[lr * 4 + sub] = b[0];
                            tile[128 + lr * 64 + sub * 16..128 + lr * 64 + (sub + 1) * 16]
                                .copy_from_slice(&b[1..17]);
                        }
                    }
                    QuantFormat::NVFP4 => {
                        // 2 x RawNvfp4 (36B) -> Tile128Nvfp4: d[32][8](256B), qs[32][64](2048B)
                        for blk in 0..2 {
                            let b = &rptr[(kt * 2 + blk) * 36..(kt * 2 + blk + 1) * 36];
                            tile[lr * 8 + blk * 4..lr * 8 + (blk + 1) * 4]
                                .copy_from_slice(&b[0..4]);
                            tile[256 + lr * 64 + blk * 32..256 + lr * 64 + (blk + 1) * 32]
                                .copy_from_slice(&b[4..36]);
                        }
                    }
                    QuantFormat::F32
                    | QuantFormat::F16
                    | QuantFormat::BF16
                    | QuantFormat::FP8E4M3
                    | QuantFormat::Q4_0
                    | QuantFormat::Q4_1
                    | QuantFormat::Q5_0
                    | QuantFormat::Q5_1
                    | QuantFormat::Q2K
                    | QuantFormat::Q3K => unreachable!(),
                }
            }
        }
    }

    out
}

/// Top-level runtime-dispatched GEMV `y = W * x` (`W` of shape `[rows, cols]`, `x` of len `cols`,
/// `y` of len `rows`) selecting Zen 5 AVX-512, AVX2+FMA, or scalar automatically.
#[allow(clippy::too_many_arguments)]
pub fn gemv_matrix(
    pool: Option<&SpinPool>,
    weights: &[u8],
    x: &[f32],
    y: &mut [f32],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
) {
    assert_eq!(x.len(), cols);
    assert_eq!(y.len(), rows);
    if rows == 0 || cols == 0 {
        return;
    }

    let tier = detect_cpu_features().tier;

    // Partition along 32-row tile boundaries for OfloTile128, or per-row for RawGguf/non-Tile128
    if quant.supports_tile128() && layout == WeightLayout::Tile128SoA {
        let num_row_tiles = rows.div_ceil(OFLO_TILE_ROWS);
        let k_tiles = cols / (quant.tile128_k() as usize);
        let tile_row_bytes = k_tiles * (quant.tile128_bytes() as usize);

        let run_tile_range = |t_start: usize, t_end: usize, y_ptr: usize| {
            for tr in t_start..t_end {
                let row0 = tr * OFLO_TILE_ROWS;
                let valid_rows = (rows - row0).min(OFLO_TILE_ROWS);
                let tile_slice = &weights[tr * tile_row_bytes..(tr + 1) * tile_row_bytes];
                let y_out = unsafe {
                    std::slice::from_raw_parts_mut((y_ptr as *mut f32).add(row0), valid_rows)
                };
                gemv_tile128_row_strip(tile_slice, x, y_out, cols, quant, tier);
            }
        };

        let y_addr = y.as_mut_ptr() as usize;
        if let Some(p) = pool {
            if num_row_tiles >= 2 && p.num_threads() > 1 {
                p.parallel_for(num_row_tiles, |s, e| run_tile_range(s, e, y_addr));
                return;
            }
        }
        run_tile_range(0, num_row_tiles, y_addr);
    } else {
        let row_bytes = (cols / (quant.block_elems() as usize)) * quant.raw_block_bytes();
        let run_row_range = |r_start: usize, r_end: usize, y_ptr: usize| {
            let y_out = unsafe {
                std::slice::from_raw_parts_mut((y_ptr as *mut f32).add(r_start), r_end - r_start)
            };
            #[cfg(target_arch = "x86_64")]
            if quant == QuantFormat::F32 && tier >= SimdTier::Avx512 {
                let w_slice = &weights[r_start * row_bytes..r_end * row_bytes];
                unsafe {
                    avx512_tile128::gemv_dense_f32_strip_avx512(w_slice, x, y_out, cols);
                }
                return;
            }
            for (local, row) in (r_start..r_end).enumerate() {
                let rbytes = &weights[row * row_bytes..(row + 1) * row_bytes];
                y_out[local] = dot_raw_row(rbytes, x, quant, tier);
            }
        };
        let y_addr = y.as_mut_ptr() as usize;
        if let Some(p) = pool {
            if rows >= 32 && p.num_threads() > 1 {
                p.parallel_for(rows, |s, e| run_row_range(s, e, y_addr));
                return;
            }
        }
        run_row_range(0, rows, y_addr);
    }
}

/// Dispatches a single 32-row `OfloTile128` strip (`[valid_rows <= 32, cols]`) across
/// Zen 5 AVX-512 (`avx512_tile128` + `avx512_lowbit`) or AVX2 / scalar fallback.
#[inline]
pub fn gemv_tile128_row_strip(
    tile_strip: &[u8],
    x: &[f32],
    y_out: &mut [f32],
    cols: usize,
    quant: QuantFormat,
    tier: SimdTier,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if tier >= SimdTier::Avx512 {
            match quant {
                QuantFormat::Q4K
                | QuantFormat::Q5K
                | QuantFormat::Q6K
                | QuantFormat::IQ4XS
                | QuantFormat::IQ4NL
                | QuantFormat::Q8_0
                | QuantFormat::MXFP4
                | QuantFormat::NVFP4 => {
                    unsafe {
                        avx512_tile128::gemv_tile128_strip_avx512(tile_strip, x, y_out, cols, quant);
                    }
                    return;
                }
                QuantFormat::IQ3S
                | QuantFormat::IQ3XXS
                | QuantFormat::IQ2XXS
                | QuantFormat::IQ2XS
                | QuantFormat::IQ2S
                | QuantFormat::IQ1S
                | QuantFormat::IQ1M => {
                    unsafe {
                        avx512_lowbit::gemv_tile128_lowbit_avx512(tile_strip, x, y_out, cols, quant);
                    }
                    return;
                }
                _ => {}
            }
        }
        if tier >= SimdTier::Avx2Fma {
            unsafe {
                avx2_fallback::gemv_tile128_strip_avx2(tile_strip, x, y_out, cols, quant);
            }
            return;
        }
    }
    avx2_fallback::gemv_tile128_strip_scalar(tile_strip, x, y_out, cols, quant);
}

/// Dispatches a single raw GGUF or dense row dot product `dot(row, x)`.
#[inline]
pub fn dot_raw_row(row_bytes: &[u8], x: &[f32], quant: QuantFormat, tier: SimdTier) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if tier >= SimdTier::Avx512 {
            if quant.is_dense() {
                return unsafe { avx512_tile128::dot_dense_avx512(row_bytes, x, quant) };
            }
            if matches!(
                quant,
                QuantFormat::Q4_0
                    | QuantFormat::Q4_1
                    | QuantFormat::Q5_0
                    | QuantFormat::Q5_1
                    | QuantFormat::Q2K
                    | QuantFormat::Q3K
            ) {
                return unsafe { avx512_tile128::dot_legacy_quant_avx512(row_bytes, x, quant) };
            }
        }
        if tier >= SimdTier::Avx2Fma {
            if quant.is_dense() {
                return unsafe { avx2_fallback::dot_dense_avx2(row_bytes, x, quant) };
            }
            if matches!(
                quant,
                QuantFormat::Q4_0
                    | QuantFormat::Q4_1
                    | QuantFormat::Q5_0
                    | QuantFormat::Q5_1
                    | QuantFormat::Q2K
                    | QuantFormat::Q3K
            ) {
                return unsafe { avx2_fallback::dot_legacy_quant_avx2(row_bytes, x, quant) };
            }
        }
    }
    avx2_fallback::dot_raw_row_scalar(row_bytes, x, quant)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Generates deterministic valid raw GGUF test weights for any `QuantFormat`
    /// with finite non-degenerate scales so dot products stay well-conditioned in FP32.
    fn generate_raw_gguf_matrix(rows: usize, cols: usize, quant: QuantFormat) -> Vec<u8> {
        let blocks_per_row = cols / (quant.block_elems() as usize);
        let bbytes = quant.raw_block_bytes();
        let mut out = vec![0u8; rows * blocks_per_row * bbytes];

        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (quant as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mut next_u8 = || -> u8 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
        };

        for r in 0..rows {
            for b in 0..blocks_per_row {
                let off = (r * blocks_per_row + b) * bbytes;
                let blk = &mut out[off..off + bbytes];
                match quant {
                    QuantFormat::F32 => {
                        let v = ((next_u8() as f32) - 128.0) * 0.01;
                        blk.copy_from_slice(&v.to_le_bytes());
                    }
                    QuantFormat::F16 => {
                        let v = ((next_u8() as f32) - 128.0) * 0.01;
                        blk.copy_from_slice(&f32_to_f16(v).to_le_bytes());
                    }
                    QuantFormat::BF16 => {
                        let v = ((next_u8() as f32) - 128.0) * 0.01;
                        blk.copy_from_slice(&f32_to_bf16(v).to_le_bytes());
                    }
                    QuantFormat::FP8E4M3 => {
                        // Well-conditioned OCP FP8 E4M3FN values in [-3.5, +3.5] (exp in 0..=8)
                        let sign = next_u8() & 0x80;
                        let exp = (next_u8() % 9) << 3;
                        let mant = next_u8() & 0x07;
                        blk[0] = sign | exp | mant;
                    }
                    QuantFormat::Q4_0 => {
                        let d = f32_to_f16(0.005 + 0.001 * ((r + b) % 7) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        for byte in &mut blk[2..18] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::Q4_1 => {
                        let d = f32_to_f16(0.004 + 0.0008 * ((r + b) % 7) as f32);
                        let m = f32_to_f16(-0.02 + 0.005 * ((r + b) % 5) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        blk[2..4].copy_from_slice(&m.to_le_bytes());
                        for byte in &mut blk[4..20] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::Q5_0 => {
                        let d = f32_to_f16(0.004 + 0.0008 * ((r + b) % 7) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        for byte in &mut blk[2..22] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::Q5_1 => {
                        let d = f32_to_f16(0.003 + 0.0006 * ((r + b) % 7) as f32);
                        let m = f32_to_f16(-0.02 + 0.005 * ((r + b) % 5) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        blk[2..4].copy_from_slice(&m.to_le_bytes());
                        for byte in &mut blk[4..24] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::Q2K => {
                        for byte in &mut blk[0..80] {
                            *byte = next_u8();
                        }
                        let d = f32_to_f16(0.0008 + 0.0002 * (r % 5) as f32);
                        let dmin = f32_to_f16(0.0004 + 0.0001 * (b % 5) as f32);
                        blk[80..82].copy_from_slice(&d.to_le_bytes());
                        blk[82..84].copy_from_slice(&dmin.to_le_bytes());
                    }
                    QuantFormat::Q3K => {
                        for byte in &mut blk[0..108] {
                            *byte = next_u8();
                        }
                        let d = f32_to_f16(0.0004 + 0.0001 * ((r + b) % 5) as f32);
                        blk[108..110].copy_from_slice(&d.to_le_bytes());
                    }
                    QuantFormat::Q8_0 => {
                        let d = f32_to_f16(0.005 + 0.001 * ((r + b) % 7) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        for byte in &mut blk[2..34] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::IQ4NL => {
                        let d = f32_to_f16(0.004 + 0.0005 * ((r + b) % 5) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        for byte in &mut blk[2..18] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::MXFP4 => {
                        // E8M0 exponent around 120..128 (scales ~2^-7..2^1)
                        blk[0] = 120 + (next_u8() & 7);
                        for byte in &mut blk[1..17] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::NVFP4 => {
                        // Valid positive OCP E4M3FN scales (exp in 1..=7, non-NaN)
                        for s in &mut blk[0..4] {
                            let exp = (1 + (next_u8() % 7)) << 3;
                            let mant = next_u8() & 0x07;
                            *s = exp | mant;
                        }
                        for byte in &mut blk[4..36] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::Q4K => {
                        let d = f32_to_f16(0.0005 + 0.0001 * (r % 5) as f32);
                        let dmin = f32_to_f16(0.0003 + 0.00005 * (b % 5) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        blk[2..4].copy_from_slice(&dmin.to_le_bytes());
                        for byte in &mut blk[4..144] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::Q5K => {
                        let d = f32_to_f16(0.0004 + 0.0001 * (r % 5) as f32);
                        let dmin = f32_to_f16(0.0002 + 0.00005 * (b % 5) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        blk[2..4].copy_from_slice(&dmin.to_le_bytes());
                        for byte in &mut blk[4..176] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::Q6K => {
                        for byte in &mut blk[0..208] {
                            *byte = next_u8();
                        }
                        let d = f32_to_f16(0.0002 + 0.00005 * ((r + b) % 5) as f32);
                        blk[208..210].copy_from_slice(&d.to_le_bytes());
                    }
                    QuantFormat::IQ4XS => {
                        let d = f32_to_f16(0.0003 + 0.00005 * ((r + b) % 5) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        for byte in &mut blk[2..136] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::IQ3S
                    | QuantFormat::IQ3XXS
                    | QuantFormat::IQ2XXS
                    | QuantFormat::IQ2XS
                    | QuantFormat::IQ2S
                    | QuantFormat::IQ1S => {
                        let d = f32_to_f16(0.0008 + 0.0001 * ((r + b) % 5) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        for byte in &mut blk[2..bbytes] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::IQ1M => {
                        for byte in &mut blk[0..48] {
                            *byte = next_u8();
                        }
                        // Encode a valid finite f16 d into the top 4 bits of each u16 scale word
                        let d_bits = f32_to_f16(0.002);
                        let sc0 = ((d_bits & 0x000F) << 12) | ((next_u8() as u16) & 0x0FFF);
                        let sc1 = ((d_bits & 0x00F0) << 8) | ((next_u8() as u16) & 0x0FFF);
                        let sc2 = ((d_bits & 0x0F00) << 4) | ((next_u8() as u16) & 0x0FFF);
                        let sc3 = (d_bits & 0xF000) | ((next_u8() as u16) & 0x0FFF);
                        blk[48..50].copy_from_slice(&sc0.to_le_bytes());
                        blk[50..52].copy_from_slice(&sc1.to_le_bytes());
                        blk[52..54].copy_from_slice(&sc2.to_le_bytes());
                        blk[54..56].copy_from_slice(&sc3.to_le_bytes());
                    }
                }
            }
        }
        out
    }

    #[test]
    fn all_18_quants_match_fp32_reference_within_1e4_across_avx512_avx2_and_scalar() {
        let feat = detect_cpu_features();
        let rows = 37; // Deliberately non-multiple of 32 to test tail row handling!
        let cols = 512; // Multiple of both 128 and 256
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();

        for &quant in QuantFormat::ALL {
            let raw = generate_raw_gguf_matrix(rows, cols, quant);
            let row_bytes = (cols / (quant.block_elems() as usize)) * quant.raw_block_bytes();

            // 1. Exact FP32 scalar reference directly over Raw GGUF blocks
            let mut ref_y = vec![0.0f32; rows];
            for r in 0..rows {
                ref_y[r] = avx2_fallback::dot_raw_row_scalar(
                    &raw[r * row_bytes..(r + 1) * row_bytes],
                    &x,
                    quant,
                );
                assert!(ref_y[r].is_finite(), "non-finite ref output for {quant:?}");
            }

            if !quant.supports_tile128() {
                let mut simd_raw_y = vec![0.0f32; rows];
                gemv_matrix(None, &raw, &x, &mut simd_raw_y, rows, cols, quant, WeightLayout::RawGguf);
                let max_err = ref_y
                    .iter()
                    .zip(simd_raw_y.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err <= 1e-4,
                    "{quant:?} raw SIMD drift {max_err} > 1e-4"
                );
                // Also verify Tile128SoA passthrough path produces identical output
                let passthrough = repack_raw_gguf_to_tile128(&raw, rows, cols, quant);
                assert_eq!(passthrough, raw);
                let mut simd_tile_y = vec![0.0f32; rows];
                gemv_matrix(
                    None,
                    &passthrough,
                    &x,
                    &mut simd_tile_y,
                    rows,
                    cols,
                    quant,
                    WeightLayout::Tile128SoA,
                );
                let max_err_tile = ref_y
                    .iter()
                    .zip(simd_tile_y.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err_tile <= 1e-4,
                    "{quant:?} passthrough Tile128SoA drift {max_err_tile} > 1e-4"
                );
                continue;
            }

            // 2. Repack to single-copy OfloTile128 (0.0% bloat) and verify Scalar, AVX2, AVX-512!
            let tiled = repack_raw_gguf_to_tile128(&raw, rows, cols, quant);
            let k_tiles = cols / (quant.tile128_k() as usize);
            let strip_bytes = k_tiles * (quant.tile128_bytes() as usize);

            let mut scalar_tile_y = vec![0.0f32; rows];
            let mut avx2_tile_y = vec![0.0f32; rows];
            let mut avx512_tile_y = vec![0.0f32; rows];

            for tr in 0..rows.div_ceil(OFLO_TILE_ROWS) {
                let r0 = tr * OFLO_TILE_ROWS;
                let r1 = (r0 + OFLO_TILE_ROWS).min(rows);
                let strip = &tiled[tr * strip_bytes..(tr + 1) * strip_bytes];

                avx2_fallback::gemv_tile128_strip_scalar(
                    strip,
                    &x,
                    &mut scalar_tile_y[r0..r1],
                    cols,
                    quant,
                );

                #[cfg(target_arch = "x86_64")]
                if feat.has_avx2_fma() {
                    unsafe {
                        avx2_fallback::gemv_tile128_strip_avx2(
                            strip,
                            &x,
                            &mut avx2_tile_y[r0..r1],
                            cols,
                            quant,
                        );
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if feat.has_avx512_tile128() {
                    gemv_tile128_row_strip(
                        strip,
                        &x,
                        &mut avx512_tile_y[r0..r1],
                        cols,
                        quant,
                        SimdTier::Avx512,
                    );
                }
            }

            let err_scalar = ref_y
                .iter()
                .zip(scalar_tile_y.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err_scalar <= 1e-4,
                "{quant:?} Tile128 scalar vs raw GGUF error {err_scalar} > 1e-4"
            );

            #[cfg(target_arch = "x86_64")]
            if feat.has_avx2_fma() {
                let err_avx2 = ref_y
                    .iter()
                    .zip(avx2_tile_y.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    err_avx2 <= 1e-4,
                    "{quant:?} Tile128 AVX2 vs FP32 ref error {err_avx2} > 1e-4"
                );
            }

            #[cfg(target_arch = "x86_64")]
            if feat.has_avx512_tile128() {
                let err_avx512 = ref_y
                    .iter()
                    .zip(avx512_tile_y.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    err_avx512 <= 1e-4,
                    "{quant:?} Tile128 AVX-512 vs FP32 ref error {err_avx512} > 1e-4"
                );
            }
        }
    }

    #[test]
    fn quant_discriminants_and_tile_bytes_match_oflo_tensor_exact() {
        let mask = cpu_quant_capability_mask();
        assert_eq!(QuantFormat::ALL.len(), 25);
        assert_eq!(<QuantFormat as QuantFormatCpuExt>::ALL_SUPPORTED.len(), 25);
        for &q in QuantFormat::ALL {
            assert!(mask.contains(q), "cpu_quant_capability_mask missing {q:?}");
            assert_eq!(q.block_elems() as usize, q.block_elems_usize());
            assert_eq!(q.block_bytes() as usize, q.raw_block_bytes());
            assert_eq!(q.tile128_k() as usize, q.tile128_k_usize());
            assert_eq!(q.tile128_bytes() as usize, q.tile128_bytes_usize());
            assert_eq!(!q.is_quantized(), q.is_dense());
        }
    }

    #[test]
    fn all_25_quants_ref_dequant_parity_including_legacy_and_iq1s_iq1m() {
        let feat = detect_cpu_features();
        let rows = 37usize;
        let cols = 512usize;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.031).cos() * 0.5)
            .collect();

        for &quant in QuantFormat::ALL {
            let raw = generate_raw_gguf_matrix(rows, cols, quant);
            let mut ref_w = vec![0.0f32; rows * cols];
            oflo_gguf::ref_dequant::dequant_matrix_raw_gguf(&raw, rows, cols, quant, &mut ref_w)
                .expect("ref_dequant");

            let ref_y: Vec<f32> = (0..rows)
                .map(|r| {
                    ref_w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x.iter())
                        .map(|(&w, &xv)| w * xv)
                        .sum::<f32>()
                })
                .collect();

            let row_bytes = (cols / (quant.block_elems() as usize)) * quant.raw_block_bytes();

            // 1. Scalar raw dot parity against oflo_gguf::ref_dequant (<= 1e-5 absolute/relative)
            for r in 0..rows {
                let got = avx2_fallback::dot_raw_row_scalar(
                    &raw[r * row_bytes..(r + 1) * row_bytes],
                    &x,
                    quant,
                );
                let err = (got - ref_y[r]).abs();
                let tol = 1e-5 * (1.0 + ref_y[r].abs());
                assert!(
                    err <= tol,
                    "{quant:?} scalar raw dot row {r}: got {got}, ref {} (err {err:.3e} > {tol:.3e})",
                    ref_y[r]
                );
            }

            // 2. Runtime dot_raw_row (AVX-512 / AVX2 / scalar) parity against ref_dequant
            for &tier in &[SimdTier::Scalar, SimdTier::Avx2Fma, SimdTier::Avx512] {
                if tier == SimdTier::Avx2Fma && !feat.has_avx2_fma() {
                    continue;
                }
                if tier == SimdTier::Avx512 && !feat.has_avx512_tile128() {
                    continue;
                }
                for r in 0..rows {
                    let got = dot_raw_row(&raw[r * row_bytes..(r + 1) * row_bytes], &x, quant, tier);
                    let err = (got - ref_y[r]).abs();
                    let tol = 1e-5 * (1.0 + ref_y[r].abs());
                    assert!(
                        err <= tol,
                        "{quant:?} dot_raw_row ({tier:?}) row {r}: got {got}, ref {} (err {err:.3e} > {tol:.3e})",
                        ref_y[r]
                    );
                }
            }

            // 3. gemv_matrix (RawGguf and Tile128SoA) parity against ref_dequant
            let mut y_raw = vec![0.0f32; rows];
            gemv_matrix(None, &raw, &x, &mut y_raw, rows, cols, quant, WeightLayout::RawGguf);
            for r in 0..rows {
                let err = (ref_y[r] - y_raw[r]).abs();
                let tol = 1e-5 * (1.0 + ref_y[r].abs());
                assert!(
                    err <= tol,
                    "{quant:?} gemv_matrix RawGguf row {r} vs ref_dequant err {err:.3e} > {tol:.3e}"
                );
            }

            let tiled = repack_raw_gguf_to_tile128(&raw, rows, cols, quant);
            let mut y_tile = vec![0.0f32; rows];
            gemv_matrix(None, &tiled, &x, &mut y_tile, rows, cols, quant, WeightLayout::Tile128SoA);
            for r in 0..rows {
                let err = (ref_y[r] - y_tile[r]).abs();
                let tol = 1e-5 * (1.0 + ref_y[r].abs());
                assert!(
                    err <= tol,
                    "{quant:?} gemv_matrix Tile128SoA row {r} vs ref_dequant err {err:.3e} > {tol:.3e}"
                );
            }

            // 4. Exercise AVX-512 legacy quant strip helper directly for Q4_0..Q3K
            #[cfg(target_arch = "x86_64")]
            if feat.has_avx512_tile128()
                && matches!(
                    quant,
                    QuantFormat::Q4_0
                        | QuantFormat::Q4_1
                        | QuantFormat::Q5_0
                        | QuantFormat::Q5_1
                        | QuantFormat::Q2K
                        | QuantFormat::Q3K
                )
            {
                let mut y_strip = vec![0.0f32; rows];
                unsafe {
                    avx512_tile128::gemv_legacy_quant_strip_avx512(
                        &raw,
                        &x,
                        &mut y_strip,
                        cols,
                        quant,
                    );
                }
                for r in 0..rows {
                    let err = (ref_y[r] - y_strip[r]).abs();
                    let tol = 1e-5 * (1.0 + ref_y[r].abs());
                    assert!(
                        err <= tol,
                        "{quant:?} gemv_legacy_quant_strip_avx512 row {r} err {err:.3e} > {tol:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn zen5_ddr5_bandwidth_smoke_benchmark() {
        let pool = SpinPool::global();
        // Compact 4.5 MiB smoke slab for fast debug `cargo test` while exercising SpinPool + AVX-512
        let rows = 2048;
        let cols = 4096;
        let raw = generate_raw_gguf_matrix(rows, cols, QuantFormat::Q4K);
        let tiled = repack_raw_gguf_to_tile128(&raw, rows, cols, QuantFormat::Q4K);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).sin()).collect();
        let mut y = vec![0.0f32; rows];

        // Warmup
        gemv_matrix(
            Some(pool),
            &tiled,
            &x,
            &mut y,
            rows,
            cols,
            QuantFormat::Q4K,
            WeightLayout::Tile128SoA,
        );
        let t0 = Instant::now();
        let iters = 4;
        for _ in 0..iters {
            gemv_matrix(
                Some(pool),
                &tiled,
                &x,
                &mut y,
                rows,
                cols,
                QuantFormat::Q4K,
                WeightLayout::Tile128SoA,
            );
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let gbps = ((tiled.len() * iters) as f64) / elapsed / 1e9;
        assert!(y.iter().all(|v| v.is_finite()));
        let min_gbps = if cfg!(debug_assertions) { 0.01 } else { 0.1 };
        assert!(gbps > min_gbps, "unexpectedly low throughput: {gbps:.2} GB/s");
    }

    #[test]
    fn nvfp4_and_fp8_e4m3_ref_dequant_parity_avx512_avx2_scalar() {
        let feat = detect_cpu_features();
        let rows = 37usize;
        let cols = 512usize;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.041).cos() * 0.5)
            .collect();

        for quant in [QuantFormat::NVFP4, QuantFormat::FP8E4M3] {
            let raw = generate_raw_gguf_matrix(rows, cols, quant);
            let mut ref_w = vec![0.0f32; rows * cols];
            oflo_gguf::ref_dequant::dequant_matrix_raw_gguf(
                &raw,
                rows,
                cols,
                quant,
                &mut ref_w,
            )
            .expect("ref_dequant");

            let ref_y: Vec<f32> = (0..rows)
                .map(|r| {
                    ref_w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x.iter())
                        .map(|(&w, &xv)| w * xv)
                        .sum::<f32>()
                })
                .collect();

            // 1. Scalar raw dot parity against oflo-gguf ref_dequant
            let row_bytes = (cols / (quant.block_elems() as usize)) * quant.raw_block_bytes();
            for r in 0..rows {
                let got = avx2_fallback::dot_raw_row_scalar(
                    &raw[r * row_bytes..(r + 1) * row_bytes],
                    &x,
                    quant,
                );
                assert!(
                    (got - ref_y[r]).abs() <= 1e-4,
                    "{quant:?} scalar raw dot row {r}: got {got}, ref {}",
                    ref_y[r]
                );
            }

            // 2. Tile128 / Dense AVX2 + AVX-512 parity against oflo-gguf ref_dequant
            if quant.is_dense() {
                let mut y_avx2 = vec![0.0f32; rows];
                let mut y_avx512 = vec![0.0f32; rows];
                #[cfg(target_arch = "x86_64")]
                if feat.has_avx2_fma() {
                    for r in 0..rows {
                        y_avx2[r] = unsafe {
                            avx2_fallback::dot_dense_avx2(
                                &raw[r * row_bytes..(r + 1) * row_bytes],
                                &x,
                                quant,
                            )
                        };
                    }
                    let err = ref_y
                        .iter()
                        .zip(y_avx2.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(err <= 1e-4, "{quant:?} AVX2 vs ref_dequant err {err}");
                }
                #[cfg(target_arch = "x86_64")]
                if feat.has_avx512_tile128() {
                    for r in 0..rows {
                        y_avx512[r] = unsafe {
                            avx512_tile128::dot_dense_avx512(
                                &raw[r * row_bytes..(r + 1) * row_bytes],
                                &x,
                                quant,
                            )
                        };
                    }
                    let err = ref_y
                        .iter()
                        .zip(y_avx512.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(err <= 1e-4, "{quant:?} AVX-512 vs ref_dequant err {err}");
                }
            } else {
                let tiled = repack_raw_gguf_to_tile128(&raw, rows, cols, quant);
                let mut y_scalar = vec![0.0f32; rows];
                let mut y_avx2 = vec![0.0f32; rows];
                let mut y_avx512 = vec![0.0f32; rows];
                let strip_bytes = (cols / (quant.tile128_k() as usize)) * (quant.tile128_bytes() as usize);
                for (s, strip) in tiled.chunks_exact(strip_bytes).enumerate() {
                    let r0 = s * OFLO_TILE_ROWS;
                    let r1 = (r0 + OFLO_TILE_ROWS).min(rows);
                    avx2_fallback::gemv_tile128_strip_scalar(
                        strip,
                        &x,
                        &mut y_scalar[r0..r1],
                        cols,
                        quant,
                    );
                    #[cfg(target_arch = "x86_64")]
                    if feat.has_avx2_fma() {
                        unsafe {
                            avx2_fallback::gemv_tile128_strip_avx2(
                                strip,
                                &x,
                                &mut y_avx2[r0..r1],
                                cols,
                                quant,
                            );
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    if feat.has_avx512_tile128() {
                        unsafe {
                            avx512_tile128::gemv_tile128_strip_avx512(
                                strip,
                                &x,
                                &mut y_avx512[r0..r1],
                                cols,
                                quant,
                            );
                        }
                    }
                }
                let err_s = ref_y
                    .iter()
                    .zip(y_scalar.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(err_s <= 1e-4, "{quant:?} Tile128 scalar vs ref_dequant err {err_s}");
                #[cfg(target_arch = "x86_64")]
                if feat.has_avx2_fma() {
                    let err_2 = ref_y
                        .iter()
                        .zip(y_avx2.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(err_2 <= 1e-4, "{quant:?} Tile128 AVX2 vs ref_dequant err {err_2}");
                }
                #[cfg(target_arch = "x86_64")]
                if feat.has_avx512_tile128() {
                    let err_512 = ref_y
                        .iter()
                        .zip(y_avx512.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(err_512 <= 1e-4, "{quant:?} Tile128 AVX-512 vs ref_dequant err {err_512}");
                }
            }
        }
    }
}
