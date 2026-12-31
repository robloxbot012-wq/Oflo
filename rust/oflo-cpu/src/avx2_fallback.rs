//! Hand-unrolled AVX2 + FMA 256-bit `OfloTile128` GEMV (`M=1`) & batched `M=2..4` GEMM
//! microkernels plus exact FP32 scalar reference microkernels covering ALL 18 `QuantFormat`
//! types on BOTH single-copy `OfloTile128` tiles and dense/raw GGUF matrices for non-AVX-512
//! LAN cluster peers.

use crate::avx512_lowbit::{
    IQ1S_DELTA, IQ1S_GRID_GPU, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KSIGNS_IQ2XS,
};
use crate::{
    bf16_to_f32, detect_cpu_features, e8m0_to_f32_half, f16_to_f32, fp8_e4m3_to_f32, QuantFormat,
    QuantFormatCpuExt, SimdTier, SpinPool, WeightLayout, FP8_E4M3_TO_F32_LUT, IQ4NL_KVALUES,
    MXFP4_KVALUES, OFLO_TILE_ROWS,
};

#[inline(always)]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

#[inline(always)]
fn read_u16_le(slice: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([slice[off], slice[off + 1]])
}

#[inline(always)]
fn read_u32_le(slice: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([
        slice[off],
        slice[off + 1],
        slice[off + 2],
        slice[off + 3],
    ])
}

// ============================================================================
// Exact Bit-Identical Scalar Reference Dequantizers (0 ULP vs cuda/oflo_tile128.cuh)
// ============================================================================

#[inline]
fn dequant_iq1s_8(g32: u32, dl: f32, delta: f32, dst: &mut [f32]) {
    for j in 0..4 {
        let byte = (g32 >> (8 * j)) & 0xFF;
        let v0 = ((byte & 0x0F) as i32 - 1) as f32;
        let v1 = ((byte >> 4) as i32 - 1) as f32;
        dst[j] = dl * (v0 + delta);
        dst[j + 4] = dl * (v1 + delta);
    }
}

/// Bit-exact reference FP32 dot product over ONE raw GGUF row (or dense row).
pub fn dot_raw_row_scalar(row: &[u8], x: &[f32], quant: QuantFormat) -> f32 {
    let cols = x.len();
    match quant {
        QuantFormat::F32 => {
            let mut sum = 0.0f32;
            for (i, &ch) in row.as_chunks::<4>().0.iter().enumerate() {
                sum += f32::from_le_bytes(ch) * x[i];
            }
            sum
        }
        QuantFormat::F16 => {
            let mut sum = 0.0f32;
            for (i, &ch) in row.as_chunks::<2>().0.iter().enumerate() {
                sum += f16_to_f32(u16::from_le_bytes(ch)) * x[i];
            }
            sum
        }
        QuantFormat::BF16 => {
            let mut sum = 0.0f32;
            for (i, &ch) in row.as_chunks::<2>().0.iter().enumerate() {
                sum += bf16_to_f32(u16::from_le_bytes(ch)) * x[i];
            }
            sum
        }
        QuantFormat::FP8E4M3 => {
            let mut sum = 0.0f32;
            for (i, &b) in row.iter().enumerate() {
                sum += fp8_e4m3_to_f32(b) * x[i];
            }
            sum
        }
        QuantFormat::Q4_0 => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<18>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..18];
                let xb = &x[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    sum += (d * ((byte & 0x0F) as i32 - 8) as f32) * xb[j];
                    sum += (d * ((byte >> 4) as i32 - 8) as f32) * xb[j + 16];
                }
            }
            sum
        }
        QuantFormat::Q4_1 => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<20>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let m = f16_to_f32(read_u16_le(blk, 2));
                let qs = &blk[4..20];
                let xb = &x[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    sum += (d * (byte & 0x0F) as f32 + m) * xb[j];
                    sum += (d * (byte >> 4) as f32 + m) * xb[j + 16];
                }
            }
            sum
        }
        QuantFormat::Q5_0 => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<22>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qh = read_u32_le(blk, 2);
                let qs = &blk[6..22];
                let xb = &x[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    sum += (d * (((byte & 0x0F) as u32 | xh0) as i32 - 16) as f32) * xb[j];
                    sum += (d * (((byte >> 4) as u32 | xh1) as i32 - 16) as f32) * xb[j + 16];
                }
            }
            sum
        }
        QuantFormat::Q5_1 => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<24>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let m = f16_to_f32(read_u16_le(blk, 2));
                let qh = read_u32_le(blk, 4);
                let qs = &blk[8..24];
                let xb = &x[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    sum += (d * (((byte & 0x0F) as u32 | xh0) as f32) + m) * xb[j];
                    sum += (d * (((byte >> 4) as u32 | xh1) as f32) + m) * xb[j + 16];
                }
            }
            sum
        }
        QuantFormat::Q2K => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<84>().0.iter().enumerate() {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_to_f32(read_u16_le(blk, 80));
                let dmin = f16_to_f32(read_u16_le(blk, 82));
                let xb = &x[b * 256..(b + 1) * 256];
                let mut is = 0usize;
                let mut y_off = 0usize;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let sc0 = scales[is];
                        is += 1;
                        let dl0 = d * (sc0 & 0x0F) as f32;
                        let ml0 = dmin * (sc0 >> 4) as f32;
                        for l in 0..16 {
                            sum += (dl0 * ((q[l] >> shift) & 3) as f32 - ml0) * xb[y_off + l];
                        }
                        y_off += 16;
                        let sc1 = scales[is];
                        is += 1;
                        let dl1 = d * (sc1 & 0x0F) as f32;
                        let ml1 = dmin * (sc1 >> 4) as f32;
                        for l in 0..16 {
                            sum +=
                                (dl1 * ((q[16 + l] >> shift) & 3) as f32 - ml1) * xb[y_off + l];
                        }
                        y_off += 16;
                    }
                }
            }
            sum
        }
        QuantFormat::Q3K => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<110>().0.iter().enumerate() {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let scales = &blk[96..108];
                let d = f16_to_f32(read_u16_le(blk, 108));
                let a0 = read_u32_le(scales, 0);
                let a1 = read_u32_le(scales, 4);
                let tmp = read_u32_le(scales, 8);
                let mut sc_bytes = [0u8; 16];
                sc_bytes[0..4].copy_from_slice(
                    &((a0 & 0x0f0f_0f0f) | ((tmp & 0x0303_0303) << 4)).to_le_bytes(),
                );
                sc_bytes[4..8].copy_from_slice(
                    &((a1 & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4)).to_le_bytes(),
                );
                sc_bytes[8..12].copy_from_slice(
                    &(((a0 >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4)).to_le_bytes(),
                );
                sc_bytes[12..16].copy_from_slice(
                    &(((a1 >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4)).to_le_bytes(),
                );
                let xb = &x[b * 256..(b + 1) * 256];
                let mut is = 0usize;
                let mut y_off = 0usize;
                let mut m = 1u8;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let dl0 = d * (sc_bytes[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[l] >> shift) & 3) as i32
                                - if (hmask[l] & m) != 0 { 0 } else { 4 };
                            sum += (dl0 * qv as f32) * xb[y_off + l];
                        }
                        y_off += 16;
                        let dl1 = d * (sc_bytes[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[16 + l] >> shift) & 3) as i32
                                - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                            sum += (dl1 * qv as f32) * xb[y_off + l];
                        }
                        y_off += 16;
                        m = m.wrapping_shl(1);
                    }
                }
            }
            sum
        }
        QuantFormat::Q8_0 => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<34>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let xb = &x[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    sum += (d * (blk[2 + j] as i8) as f32) * xb[j];
                }
            }
            sum
        }
        QuantFormat::IQ4NL => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<18>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..18];
                let xb = &x[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    sum += (d * IQ4NL_KVALUES[(byte & 0x0F) as usize] as f32) * xb[j];
                    sum += (d * IQ4NL_KVALUES[(byte >> 4) as usize] as f32) * xb[j + 16];
                }
            }
            sum
        }
        QuantFormat::MXFP4 => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<17>().0.iter().enumerate() {
                let d = e8m0_to_f32_half(blk[0]);
                let qs = &blk[1..17];
                let xb = &x[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    sum += (d * MXFP4_KVALUES[(byte & 0x0F) as usize] as f32) * xb[j];
                    sum += (d * MXFP4_KVALUES[(byte >> 4) as usize] as f32) * xb[j + 16];
                }
            }
            sum
        }
        QuantFormat::NVFP4 => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<36>().0.iter().enumerate() {
                let scales = &blk[0..4];
                let qs = &blk[4..36];
                let xb = &x[b * 64..(b + 1) * 64];
                for sb in 0..4 {
                    let d = fp8_e4m3_to_f32(scales[sb]) * 0.5;
                    let q = &qs[sb * 8..(sb + 1) * 8];
                    let xs = &xb[sb * 16..(sb + 1) * 16];
                    for j in 0..8 {
                        let byte = q[j];
                        sum += (d * MXFP4_KVALUES[(byte & 0x0F) as usize] as f32) * xs[j];
                        sum += (d * MXFP4_KVALUES[(byte >> 4) as usize] as f32) * xs[j + 8];
                    }
                }
            }
            sum
        }
        QuantFormat::Q4K => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<144>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let dmin = f16_to_f32(read_u16_le(blk, 2));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let xb = &x[b * 256..(b + 1) * 256];
                for sub in 0..8 {
                    let (sc, m) = get_scale_min_k4(sub, scales);
                    let dl = d * sc as f32;
                    let ml = dmin * m as f32;
                    let g = sub >> 1;
                    let hi = (sub & 1) != 0;
                    for l in 0..32 {
                        let q = if hi {
                            qs[g * 32 + l] >> 4
                        } else {
                            qs[g * 32 + l] & 0x0F
                        };
                        sum += (dl * q as f32 - ml) * xb[sub * 32 + l];
                    }
                }
            }
            sum
        }
        QuantFormat::Q5K => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<176>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let dmin = f16_to_f32(read_u16_le(blk, 2));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let xb = &x[b * 256..(b + 1) * 256];
                for sub in 0..8 {
                    let (sc, m) = get_scale_min_k4(sub, scales);
                    let dl = d * sc as f32;
                    let ml = dmin * m as f32;
                    let g = sub >> 1;
                    let hi = (sub & 1) != 0;
                    let hmask = 1u8 << sub;
                    for l in 0..32 {
                        let mut q = if hi {
                            qs[g * 32 + l] >> 4
                        } else {
                            qs[g * 32 + l] & 0x0F
                        };
                        if (qh[l] & hmask) != 0 {
                            q += 16;
                        }
                        sum += (dl * q as f32 - ml) * xb[sub * 32 + l];
                    }
                }
            }
            sum
        }
        QuantFormat::Q6K => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<210>().0.iter().enumerate() {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_to_f32(read_u16_le(blk, 208));
                let xb = &x[b * 256..(b + 1) * 256];
                for sub in 0..8 {
                    let half_idx = sub >> 2;
                    let q_in_half = sub & 3;
                    let ql = &ql_all[half_idx * 64 + (q_in_half & 1) * 32..];
                    let qh = &qh_all[half_idx * 32..];
                    let sc = &sc_all[half_idx * 8..];
                    let hi_nib = q_in_half >= 2;
                    let qh_shift = q_in_half * 2;
                    let sc_off = q_in_half * 2;
                    for l in 0..32 {
                        let is = l >> 4;
                        let low4 = if hi_nib { ql[l] >> 4 } else { ql[l] & 0x0F };
                        let hi2 = (qh[l] >> qh_shift) & 3;
                        let q = ((low4 | (hi2 << 4)) as i32) - 32;
                        let s = (sc[is + sc_off] as i8) as f32;
                        sum += (d * s * q as f32) * xb[sub * 32 + l];
                    }
                }
            }
            sum
        }
        QuantFormat::IQ4XS => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<136>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let sh = read_u16_le(blk, 2);
                let sl = &blk[4..8];
                let qs = &blk[8..136];
                let xb = &x[b * 256..(b + 1) * 256];
                for sub in 0..8 {
                    let ls = (((sl[sub >> 1] >> (4 * (sub & 1))) & 0x0F) as i32)
                        | ((((sh >> (2 * sub)) & 3) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let qptr = &qs[sub * 16..(sub + 1) * 16];
                    for j in 0..16 {
                        let byte = qptr[j];
                        sum += (dl * IQ4NL_KVALUES[(byte & 0x0F) as usize] as f32)
                            * xb[sub * 32 + j];
                        sum += (dl * IQ4NL_KVALUES[(byte >> 4) as usize] as f32)
                            * xb[sub * 32 + j + 16];
                    }
                }
            }
            sum
        }
        QuantFormat::IQ3S => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<110>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                let xb = &x[b * 256..(b + 1) * 256];
                sum += dot_iq3s_block_scalar(d, scales, qh, signs, qs, xb);
            }
            sum
        }
        QuantFormat::IQ3XXS => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<98>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..98];
                let xb = &x[b * 256..(b + 1) * 256];
                sum += dot_iq3xxs_block_scalar(d, qs, xb);
            }
            sum
        }
        QuantFormat::IQ2XXS => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<66>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..66];
                let xb = &x[b * 256..(b + 1) * 256];
                sum += dot_iq2xxs_block_scalar(d, qs, xb);
            }
            sum
        }
        QuantFormat::IQ2XS => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<74>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..66];
                let scales = &blk[66..74];
                let xb = &x[b * 256..(b + 1) * 256];
                sum += dot_iq2xs_block_scalar(d, scales, qs, xb);
            }
            sum
        }
        QuantFormat::IQ2S => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<82>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                let xb = &x[b * 256..(b + 1) * 256];
                sum += dot_iq2s_block_scalar(d, scales, qh, qs, xb);
            }
            sum
        }
        QuantFormat::IQ1S => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<50>().0.iter().enumerate() {
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..34];
                let qh = &blk[34..50];
                let xb = &x[b * 256..(b + 1) * 256];
                sum += dot_iq1s_block_scalar(d, qh, qs, xb);
            }
            sum
        }
        QuantFormat::IQ1M => {
            let mut sum = 0.0f32;
            for (b, blk) in row.as_chunks::<56>().0.iter().enumerate() {
                let qs = &blk[0..32];
                let qh = &blk[32..48];
                let scales = &blk[48..56];
                let xb = &x[b * 256..(b + 1) * 256];
                sum += dot_iq1m_block_scalar(scales, qh, qs, xb);
            }
            let _ = cols;
            sum
        }
    }
}

#[inline]
pub(crate) fn dot_iq3s_block_scalar(
    d: f32,
    scales4: &[u8],
    qh8: &[u8],
    signs32: &[u8],
    qs64: &[u8],
    x256: &[f32],
) -> f32 {
    let mut sum = 0.0f32;
    for sub in 0..8 {
        let sc_byte = scales4[sub >> 1];
        let sc_nib = if (sub & 1) != 0 {
            sc_byte >> 4
        } else {
            sc_byte & 0x0F
        };
        let db = d * (1 + 2 * sc_nib as u32) as f32;
        let hbyte = qh8[sub] as usize;
        let qptr = &qs64[sub * 8..(sub + 1) * 8];
        let sptr = &signs32[sub * 4..(sub + 1) * 4];
        let xs = &x256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let idx1 = (qptr[2 * l] as usize) | ((hbyte << (8 - 2 * l)) & 256);
            let idx2 = (qptr[2 * l + 1] as usize) | ((hbyte << (7 - 2 * l)) & 256);
            let g1 = IQ3S_GRID[idx1];
            let g2 = IQ3S_GRID[idx2];
            let sgn = sptr[l];
            for j in 0..4 {
                let v1 = ((g1 >> (8 * j)) & 0xFF) as f32;
                let v2 = ((g2 >> (8 * j)) & 0xFF) as f32;
                let s1 = if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                let s2 = if (sgn & (1u8 << (j + 4))) != 0 {
                    -1.0
                } else {
                    1.0
                };
                sum += db * v1 * s1 * xs[8 * l + j];
                sum += db * v2 * s2 * xs[8 * l + j + 4];
            }
        }
    }
    sum
}

#[inline]
pub(crate) fn dot_iq3xxs_block_scalar(d: f32, qs96: &[u8], x256: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for sub in 0..8 {
        let qptr = &qs96[sub * 8..(sub + 1) * 8];
        let aux32 = read_u32_le(qs96, 64 + sub * 4);
        let db = d * (0.5f32 + (aux32 >> 28) as f32) * 0.5f32;
        let xs = &x256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let sgn = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[qptr[2 * l] as usize];
            let g2 = IQ3XXS_GRID[qptr[2 * l + 1] as usize];
            for j in 0..4 {
                let v1 = ((g1 >> (8 * j)) & 0xFF) as f32;
                let v2 = ((g2 >> (8 * j)) & 0xFF) as f32;
                let s1 = if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                let s2 = if (sgn & (1u8 << (j + 4))) != 0 {
                    -1.0
                } else {
                    1.0
                };
                sum += db * v1 * s1 * xs[8 * l + j];
                sum += db * v2 * s2 * xs[8 * l + j + 4];
            }
        }
    }
    sum
}

#[inline]
pub(crate) fn dot_iq2xxs_block_scalar(d: f32, qs64: &[u8], x256: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for sub in 0..8 {
        let aux0 = read_u32_le(qs64, sub * 8);
        let aux1 = read_u32_le(qs64, sub * 8 + 4);
        let db = d * (0.5f32 + (aux1 >> 28) as f32) * 0.25f32;
        let xs = &x256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let gidx = ((aux0 >> (8 * l)) & 0xFF) as usize;
            let grid = IQ2XXS_GRID[gidx];
            let sgn = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                let gv = ((grid >> (8 * j)) & 0xFF) as f32;
                let s = if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                sum += db * gv * s * xs[8 * l + j];
            }
        }
    }
    sum
}

#[inline]
pub(crate) fn dot_iq2xs_block_scalar(d: f32, scales8: &[u8], qs64: &[u8], x256: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for sub in 0..8 {
        let sb = scales8[sub];
        let db0 = d * (0.5f32 + (sb & 0x0F) as f32) * 0.25f32;
        let db1 = d * (0.5f32 + (sb >> 4) as f32) * 0.25f32;
        let xs = &x256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let q = read_u16_le(qs64, (sub * 4 + l) * 2);
            let grid = IQ2XS_GRID[(q & 511) as usize];
            let sgn = KSIGNS_IQ2XS[(q >> 9) as usize];
            let db = if l < 2 { db0 } else { db1 };
            for j in 0..8 {
                let gv = ((grid >> (8 * j)) & 0xFF) as f32;
                let s = if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                sum += db * gv * s * xs[8 * l + j];
            }
        }
    }
    sum
}

#[inline]
pub(crate) fn dot_iq2s_block_scalar(
    d: f32,
    scales8: &[u8],
    qh8: &[u8],
    qs64: &[u8],
    x256: &[f32],
) -> f32 {
    let mut sum = 0.0f32;
    for sub in 0..8 {
        let sb = scales8[sub];
        let db0 = d * (0.5f32 + (sb & 0x0F) as f32) * 0.25f32;
        let db1 = d * (0.5f32 + (sb >> 4) as f32) * 0.25f32;
        let qptr = &qs64[sub * 4..(sub + 1) * 4];
        let sptr = &qs64[32 + sub * 4..32 + (sub + 1) * 4];
        let h = qh8[sub] as usize;
        let xs = &x256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let db = if l < 2 { db0 } else { db1 };
            let idx = (qptr[l] as usize) | ((h << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[idx];
            let sgn = sptr[l];
            for j in 0..8 {
                let gv = ((grid >> (8 * j)) & 0xFF) as f32;
                let s = if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                sum += db * gv * s * xs[8 * l + j];
            }
        }
    }
    sum
}

#[inline]
pub(crate) fn dot_iq1s_block_scalar(d: f32, qh16: &[u8], qs32: &[u8], x256: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut tmp = [0.0f32; 8];
    for sub in 0..8 {
        let h = read_u16_le(qh16, sub * 2);
        let dl = d * (2 * ((h >> 12) & 7) as u32 + 1) as f32;
        let delta = if (h & 0x8000) != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        let qptr = &qs32[sub * 4..(sub + 1) * 4];
        let xs = &x256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let idx = (qptr[l] as usize) | ((((h >> (3 * l)) & 7) as usize) << 8);
            dequant_iq1s_8(IQ1S_GRID_GPU[idx], dl, delta, &mut tmp);
            for j in 0..8 {
                sum += tmp[j] * xs[8 * l + j];
            }
        }
    }
    sum
}

#[inline]
pub(crate) fn dot_iq1m_block_scalar(scales8: &[u8], qh16: &[u8], qs32: &[u8], x256: &[f32]) -> f32 {
    let sc0 = read_u16_le(scales8, 0);
    let sc1 = read_u16_le(scales8, 2);
    let sc2 = read_u16_le(scales8, 4);
    let sc3 = read_u16_le(scales8, 6);
    let d_bits =
        (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
    let d = f16_to_f32(d_bits);

    let mut sum = 0.0f32;
    let mut tmp = [0.0f32; 8];
    let sc_pairs = [sc0, sc1, sc2, sc3];

    for sub in 0..8 {
        let sc_pair = sc_pairs[sub >> 1];
        let shift = 6 * (sub & 1);
        let dl1 = d * (2 * ((sc_pair >> shift) & 7) as u32 + 1) as f32;
        let dl2 = d * (2 * ((sc_pair >> (shift + 3)) & 7) as u32 + 1) as f32;

        let qptr = &qs32[sub * 4..(sub + 1) * 4];
        let hptr = &qh16[sub * 2..(sub + 1) * 2];
        let idx0 = (qptr[0] as usize) | (((hptr[0] as usize) << 8) & 0x700);
        let idx1 = (qptr[1] as usize) | (((hptr[0] as usize) << 4) & 0x700);
        let idx2 = (qptr[2] as usize) | (((hptr[1] as usize) << 8) & 0x700);
        let idx3 = (qptr[3] as usize) | (((hptr[1] as usize) << 4) & 0x700);
        let d0 = if (hptr[0] & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        let d1 = if (hptr[0] & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        let d2 = if (hptr[1] & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        let d3 = if (hptr[1] & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };

        let xs = &x256[sub * 32..(sub + 1) * 32];
        let specs = [
            (idx0, dl1, d0, 0),
            (idx1, dl1, d1, 8),
            (idx2, dl2, d2, 16),
            (idx3, dl2, d3, 24),
        ];
        for (idx, dl, delta, xoff) in specs {
            dequant_iq1s_8(IQ1S_GRID_GPU[idx], dl, delta, &mut tmp);
            for j in 0..8 {
                sum += tmp[j] * xs[xoff + j];
            }
        }
    }
    sum
}

/// Portable scalar reference GEMV over one 32-row `OfloTile128` strip for all 14 quantized types.
pub fn gemv_tile128_strip_scalar(
    tile_strip: &[u8],
    x: &[f32],
    y_out: &mut [f32],
    cols: usize,
    quant: QuantFormat,
) {
    let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
    y_out[..valid_rows].fill(0.0);
    let tk = quant.tile128_k() as usize;
    let k_tiles = cols / tk;
    let tbytes = quant.tile128_bytes() as usize;

    for kt in 0..k_tiles {
        let tile = &tile_strip[kt * tbytes..(kt + 1) * tbytes];
        let xt = &x[kt * tk..(kt + 1) * tk];

        for (lr, y_slot) in y_out.iter_mut().enumerate().take(valid_rows) {
            let val = match quant {
                QuantFormat::Q4K => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    let dmin = f16_to_f32(read_u16_le(tile, 64 + lr * 2));
                    let scales = &tile[128 + lr * 12..128 + lr * 12 + 12];
                    let qs = &tile[512 + lr * 128..512 + lr * 128 + 128];
                    let mut acc = 0.0f32;
                    for sub in 0..8 {
                        let (sc, m) = get_scale_min_k4(sub, scales);
                        let dl = d * sc as f32;
                        let ml = dmin * m as f32;
                        let g = sub >> 1;
                        let hi = (sub & 1) != 0;
                        for l in 0..32 {
                            let q = if hi {
                                qs[g * 32 + l] >> 4
                            } else {
                                qs[g * 32 + l] & 0x0F
                            };
                            acc += (dl * q as f32 - ml) * xt[sub * 32 + l];
                        }
                    }
                    acc
                }
                QuantFormat::Q5K => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    let dmin = f16_to_f32(read_u16_le(tile, 64 + lr * 2));
                    let scales = &tile[128 + lr * 12..128 + lr * 12 + 12];
                    let qh = &tile[512 + lr * 32..512 + lr * 32 + 32];
                    let qs = &tile[1536 + lr * 128..1536 + lr * 128 + 128];
                    let mut acc = 0.0f32;
                    for sub in 0..8 {
                        let (sc, m) = get_scale_min_k4(sub, scales);
                        let dl = d * sc as f32;
                        let ml = dmin * m as f32;
                        let g = sub >> 1;
                        let hi = (sub & 1) != 0;
                        let hmask = 1u8 << sub;
                        for l in 0..32 {
                            let mut q = if hi {
                                qs[g * 32 + l] >> 4
                            } else {
                                qs[g * 32 + l] & 0x0F
                            };
                            if (qh[l] & hmask) != 0 {
                                q += 16;
                            }
                            acc += (dl * q as f32 - ml) * xt[sub * 32 + l];
                        }
                    }
                    acc
                }
                QuantFormat::Q6K => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    let scales = &tile[64 + lr * 16..64 + lr * 16 + 16];
                    let qh_all = &tile[576 + lr * 64..576 + lr * 64 + 64];
                    let ql_all = &tile[2624 + lr * 128..2624 + lr * 128 + 128];
                    let mut acc = 0.0f32;
                    for sub in 0..8 {
                        let half_idx = sub >> 2;
                        let q_in_half = sub & 3;
                        let ql = &ql_all[half_idx * 64 + (q_in_half & 1) * 32..];
                        let qh = &qh_all[half_idx * 32..];
                        let sc = &scales[half_idx * 8..];
                        let hi_nib = q_in_half >= 2;
                        let qh_shift = q_in_half * 2;
                        let sc_off = q_in_half * 2;
                        for l in 0..32 {
                            let is = l >> 4;
                            let low4 = if hi_nib { ql[l] >> 4 } else { ql[l] & 0x0F };
                            let hi2 = (qh[l] >> qh_shift) & 3;
                            let q = ((low4 | (hi2 << 4)) as i32) - 32;
                            acc +=
                                (d * (sc[is + sc_off] as i8) as f32 * q as f32) * xt[sub * 32 + l];
                        }
                    }
                    acc
                }
                QuantFormat::IQ4XS => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    let sh = read_u16_le(tile, 64 + lr * 2);
                    let sl = &tile[128 + lr * 4..128 + lr * 4 + 4];
                    let qs = &tile[256 + lr * 128..256 + lr * 128 + 128];
                    let mut acc = 0.0f32;
                    for sub in 0..8 {
                        let ls = (((sl[sub >> 1] >> (4 * (sub & 1))) & 0x0F) as i32)
                            | ((((sh >> (2 * sub)) & 3) as i32) << 4);
                        let dl = d * (ls - 32) as f32;
                        let qp = &qs[sub * 16..(sub + 1) * 16];
                        for j in 0..16 {
                            let b = qp[j];
                            acc += (dl * IQ4NL_KVALUES[(b & 0x0F) as usize] as f32)
                                * xt[sub * 32 + j];
                            acc += (dl * IQ4NL_KVALUES[(b >> 4) as usize] as f32)
                                * xt[sub * 32 + j + 16];
                        }
                    }
                    acc
                }
                QuantFormat::IQ3S => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    dot_iq3s_block_scalar(
                        d,
                        &tile[64 + lr * 4..64 + lr * 4 + 4],
                        &tile[192 + lr * 8..192 + lr * 8 + 8],
                        &tile[448 + lr * 32..448 + lr * 32 + 32],
                        &tile[1472 + lr * 64..1472 + lr * 64 + 64],
                        xt,
                    )
                }
                QuantFormat::IQ3XXS => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    dot_iq3xxs_block_scalar(d, &tile[64 + lr * 96..64 + lr * 96 + 96], xt)
                }
                QuantFormat::IQ2XXS => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    dot_iq2xxs_block_scalar(d, &tile[64 + lr * 64..64 + lr * 64 + 64], xt)
                }
                QuantFormat::IQ2XS => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    dot_iq2xs_block_scalar(
                        d,
                        &tile[64 + lr * 8..64 + lr * 8 + 8],
                        &tile[320 + lr * 64..320 + lr * 64 + 64],
                        xt,
                    )
                }
                QuantFormat::IQ2S => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    dot_iq2s_block_scalar(
                        d,
                        &tile[64 + lr * 8..64 + lr * 8 + 8],
                        &tile[320 + lr * 8..320 + lr * 8 + 8],
                        &tile[576 + lr * 64..576 + lr * 64 + 64],
                        xt,
                    )
                }
                QuantFormat::IQ1S => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    dot_iq1s_block_scalar(
                        d,
                        &tile[64 + lr * 16..64 + lr * 16 + 16],
                        &tile[576 + lr * 32..576 + lr * 32 + 32],
                        xt,
                    )
                }
                QuantFormat::IQ1M => dot_iq1m_block_scalar(
                    &tile[lr * 8..lr * 8 + 8],
                    &tile[256 + lr * 16..256 + lr * 16 + 16],
                    &tile[768 + lr * 32..768 + lr * 32 + 32],
                    xt,
                ),
                QuantFormat::Q8_0 => {
                    let mut acc = 0.0f32;
                    for sub in 0..4 {
                        let d = f16_to_f32(read_u16_le(tile, (lr * 4 + sub) * 2));
                        let qs = &tile[256 + lr * 128 + sub * 32..256 + lr * 128 + (sub + 1) * 32];
                        for j in 0..32 {
                            acc += (d * (qs[j] as i8) as f32) * xt[sub * 32 + j];
                        }
                    }
                    acc
                }
                QuantFormat::IQ4NL => {
                    let mut acc = 0.0f32;
                    for sub in 0..4 {
                        let d = f16_to_f32(read_u16_le(tile, (lr * 4 + sub) * 2));
                        let qs = &tile[256 + lr * 64 + sub * 16..256 + lr * 64 + (sub + 1) * 16];
                        for j in 0..16 {
                            let b = qs[j];
                            acc += (d * IQ4NL_KVALUES[(b & 0x0F) as usize] as f32)
                                * xt[sub * 32 + j];
                            acc += (d * IQ4NL_KVALUES[(b >> 4) as usize] as f32)
                                * xt[sub * 32 + j + 16];
                        }
                    }
                    acc
                }
                QuantFormat::MXFP4 => {
                    let mut acc = 0.0f32;
                    for sub in 0..4 {
                        let d = e8m0_to_f32_half(tile[lr * 4 + sub]);
                        let qs = &tile[128 + lr * 64 + sub * 16..128 + lr * 64 + (sub + 1) * 16];
                        for j in 0..16 {
                            let b = qs[j];
                            acc += (d * MXFP4_KVALUES[(b & 0x0F) as usize] as f32)
                                * xt[sub * 32 + j];
                            acc += (d * MXFP4_KVALUES[(b >> 4) as usize] as f32)
                                * xt[sub * 32 + j + 16];
                        }
                    }
                    acc
                }
                QuantFormat::NVFP4 => {
                    let mut acc = 0.0f32;
                    for sb in 0..8 {
                        let d = fp8_e4m3_to_f32(tile[lr * 8 + sb]) * 0.5;
                        let qs = &tile[256 + lr * 64 + sb * 8..256 + lr * 64 + (sb + 1) * 8];
                        for j in 0..8 {
                            let b = qs[j];
                            acc += (d * MXFP4_KVALUES[(b & 0x0F) as usize] as f32)
                                * xt[sb * 16 + j];
                            acc += (d * MXFP4_KVALUES[(b >> 4) as usize] as f32)
                                * xt[sb * 16 + j + 8];
                        }
                    }
                    acc
                }
                _ => 0.0,
            };
            *y_slot += val;
        }
    }
}

/// Portable scalar batched GEMM over one 32-row `OfloTile128` strip (`M >= 1` tokens).
pub fn gemm_tile128_strip_batch_scalar(
    tile_strip: &[u8],
    xs: &[&[f32]],
    ys: &mut [&mut [f32]],
    cols: usize,
    quant: QuantFormat,
) {
    assert_eq!(xs.len(), ys.len());
    for (x, y) in xs.iter().zip(ys.iter_mut()) {
        gemv_tile128_strip_scalar(tile_strip, x, y, cols, quant);
    }
}

// ============================================================================
// Hand-Unrolled AVX2 + FMA 256-Bit Building Blocks
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sign_bits_u8_to_m256(sgn: u8) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // Branchless 8-bit sign mask -> lane j gets 0x8000_0000 (-0.0f32) iff bit j of `sgn` is 1.
    let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    let msb = _mm256_set1_epi32(i32::MIN);
    let shifted = _mm256_sllv_epi32(_mm256_set1_epi32(sgn as i32), shifts);
    _mm256_castsi256_ps(_mm256_and_si256(shifted, msb))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_u8x8_signed_avx2(g64: u64, sgn: u8) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let v8 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(g64 as i64)));
    _mm256_xor_ps(v8, sign_bits_u8_to_m256(sgn))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_iq1s_8_avx2(g32: u32, delta_v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let g = _mm_cvtsi32_si128(g32 as i32);
    let mask = _mm_set1_epi8(0x0F);
    let lo = _mm_and_si128(g, mask);
    let hi = _mm_and_si128(_mm_srli_epi16(g, 4), mask);
    let packed8 = _mm_unpacklo_epi32(lo, hi);
    let i32_8 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(packed8), _mm256_set1_epi32(1));
    _mm256_add_ps(_mm256_cvtepi32_ps(i32_8), delta_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_i8x16_f32_avx2(
    vals: std::arch::x86_64::__m128i,
    xp: *const f32,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals));
    let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals, 8)));
    let p0 = _mm256_mul_ps(v0, _mm256_loadu_ps(xp));
    _mm256_fmadd_ps(v1, _mm256_loadu_ps(xp.add(8)), p0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_u8x16_f32_avx2(
    vals: std::arch::x86_64::__m128i,
    xp: *const f32,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let v0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(vals));
    let v1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(vals, 8)));
    let p0 = _mm256_mul_ps(v0, _mm256_loadu_ps(xp));
    _mm256_fmadd_ps(v1, _mm256_loadu_ps(xp.add(8)), p0)
}

/// Dequantizes 16 signed `i8` weights ONCE into 2 YMM registers and FMAs across `M` tokens.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fma_i8x16_batch_avx2<const M: usize>(
    vals: std::arch::x86_64::__m128i,
    x_ptrs: [*const f32; M],
    x_off: usize,
    acc: &mut [std::arch::x86_64::__m256; M],
) {
    use std::arch::x86_64::*;
    let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals));
    let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals, 8)));
    for m in 0..M {
        let xp = x_ptrs[m].add(x_off);
        acc[m] = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xp), acc[m]);
        acc[m] = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xp.add(8)), acc[m]);
    }
}

/// Dequantizes 16 unsigned `u8` weights ONCE into 2 YMM registers and FMAs across `M` tokens.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fma_u8x16_batch_avx2<const M: usize>(
    vals: std::arch::x86_64::__m128i,
    x_ptrs: [*const f32; M],
    x_off: usize,
    acc: &mut [std::arch::x86_64::__m256; M],
) {
    use std::arch::x86_64::*;
    let v0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(vals));
    let v1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(vals, 8)));
    for m in 0..M {
        let xp = x_ptrs[m].add(x_off);
        acc[m] = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xp), acc[m]);
        acc[m] = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xp.add(8)), acc[m]);
    }
}

/// Computes `sum(x[sub*32 .. (sub+1)*32])` for all 8 sub-blocks across `M` tokens once per K-tile.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn precompute_x_sum32_batch<const M: usize>(x_ptrs: [*const f32; M]) -> [[f32; 8]; M] {
    use std::arch::x86_64::*;
    let mut sums = [[0.0f32; 8]; M];
    for m in 0..M {
        let xp = x_ptrs[m];
        for (s, slot) in sums[m].iter_mut().enumerate() {
            let v0 = _mm256_add_ps(_mm256_loadu_ps(xp.add(s * 32)), _mm256_loadu_ps(xp.add(s * 32 + 8)));
            let v1 = _mm256_add_ps(
                _mm256_loadu_ps(xp.add(s * 32 + 16)),
                _mm256_loadu_ps(xp.add(s * 32 + 24)),
            );
            *slot = hsum256_ps(_mm256_add_ps(v0, v1));
        }
    }
    sums
}

// ============================================================================
// Hand-Unrolled AVX2 + FMA `OfloTile128` GEMV (`M=1`) Microkernels (ALL 14 Tile Quants)
// ============================================================================

/// Hand-unrolled AVX2 + FMA GEMV over one 32-row `OfloTile128` strip covering ALL 14 quantized
/// formats (`Q8_0`, `IQ4_NL`, `MXFP4`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`,
/// `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`) with zero scalar fallbacks.
///
/// # Safety
/// Caller must verify `avx2` and `fma` via [`crate::detect_cpu_features`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_tile128_strip_avx2(
    tile_strip: &[u8],
    x: &[f32],
    y_out: &mut [f32],
    cols: usize,
    quant: QuantFormat,
) {
    let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
    let y = &mut y_out[..valid_rows];
    y.fill(0.0);

    match quant {
        QuantFormat::Q8_0 => gemv_q8_0_tile128_avx2(tile_strip, x, y, cols),
        QuantFormat::IQ4NL => gemv_iq4nl_tile128_avx2(tile_strip, x, y, cols),
        QuantFormat::MXFP4 => gemv_mxfp4_tile128_avx2(tile_strip, x, y, cols),
        QuantFormat::NVFP4 => gemv_nvfp4_tile128_avx2(tile_strip, x, y, cols),
        QuantFormat::Q4K => gemv_q4k_tile128_avx2(tile_strip, x, y, cols),
        QuantFormat::Q5K => gemv_q5k_tile128_avx2(tile_strip, x, y, cols),
        QuantFormat::Q6K => gemv_q6k_tile128_avx2(tile_strip, x, y, cols),
        QuantFormat::IQ4XS => gemv_iq4xs_tile128_avx2(tile_strip, x, y, cols),
        QuantFormat::IQ3S => {
            gemm_iq3s_tile128_avx2_m::<1>(tile_strip, [x.as_ptr()], [y.as_mut_ptr()], valid_rows, cols);
        }
        QuantFormat::IQ3XXS => {
            gemm_iq3xxs_tile128_avx2_m::<1>(tile_strip, [x.as_ptr()], [y.as_mut_ptr()], valid_rows, cols);
        }
        QuantFormat::IQ2XXS => {
            gemm_iq2xxs_tile128_avx2_m::<1>(tile_strip, [x.as_ptr()], [y.as_mut_ptr()], valid_rows, cols);
        }
        QuantFormat::IQ2XS => {
            gemm_iq2xs_tile128_avx2_m::<1>(tile_strip, [x.as_ptr()], [y.as_mut_ptr()], valid_rows, cols);
        }
        QuantFormat::IQ2S => {
            gemm_iq2s_tile128_avx2_m::<1>(tile_strip, [x.as_ptr()], [y.as_mut_ptr()], valid_rows, cols);
        }
        QuantFormat::IQ1S => {
            gemm_iq1s_tile128_avx2_m::<1>(tile_strip, [x.as_ptr()], [y.as_mut_ptr()], valid_rows, cols);
        }
        QuantFormat::IQ1M => {
            gemm_iq1m_tile128_avx2_m::<1>(tile_strip, [x.as_ptr()], [y.as_mut_ptr()], valid_rows, cols);
        }
        _ => {}
    }
}

/// 2-row-unrolled AVX2/FMA `Q8_0` Tile128 GEMV loading each `x` vector once per 2 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q8_0_tile128_avx2(tile_strip: &[u8], x: &[f32], y: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let valid_rows = y.len();
    let k_tiles = cols / 128;
    const TBYTES: usize = 4352;

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            let next = tile.add(TBYTES);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(256) as *const i8, _MM_HINT_T0);
        }
        let x_ptr = x.as_ptr().add(kt * 128);
        let d_base = tile as *const u16;
        let qs_base = tile.add(256);

        let mut lr = 0usize;
        while lr + 2 <= valid_rows {
            let mut acc_a0 = _mm256_setzero_ps();
            let mut acc_a1 = _mm256_setzero_ps();
            let mut acc_b0 = _mm256_setzero_ps();
            let mut acc_b1 = _mm256_setzero_ps();

            for sub in 0..4 {
                let da = _mm256_set1_ps(f16_to_f32(*d_base.add(lr * 4 + sub)));
                let db = _mm256_set1_ps(f16_to_f32(*d_base.add((lr + 1) * 4 + sub)));
                let qa = qs_base.add(lr * 128 + sub * 32);
                let qb = qs_base.add((lr + 1) * 128 + sub * 32);
                let xp = x_ptr.add(sub * 32);

                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let x2 = _mm256_loadu_ps(xp.add(16));
                let x3 = _mm256_loadu_ps(xp.add(24));

                let a_lo = _mm_loadu_si128(qa as *const __m128i);
                let a_hi = _mm_loadu_si128(qa.add(16) as *const __m128i);
                let b_lo = _mm_loadu_si128(qb as *const __m128i);
                let b_hi = _mm_loadu_si128(qb.add(16) as *const __m128i);

                let pa0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a_lo, 8))),
                    x1,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_lo)), x0),
                );
                let pa1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a_hi, 8))),
                    x3,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_hi)), x2),
                );
                let pb0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b_lo, 8))),
                    x1,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_lo)), x0),
                );
                let pb1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b_hi, 8))),
                    x3,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_hi)), x2),
                );
                acc_a0 = _mm256_fmadd_ps(da, pa0, acc_a0);
                acc_a1 = _mm256_fmadd_ps(da, pa1, acc_a1);
                acc_b0 = _mm256_fmadd_ps(db, pb0, acc_b0);
                acc_b1 = _mm256_fmadd_ps(db, pb1, acc_b1);
            }
            y[lr] += hsum256_ps(_mm256_add_ps(acc_a0, acc_a1));
            y[lr + 1] += hsum256_ps(_mm256_add_ps(acc_b0, acc_b1));
            lr += 2;
        }
        while lr < valid_rows {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            for sub in 0..4 {
                let dv = _mm256_set1_ps(f16_to_f32(*d_base.add(lr * 4 + sub)));
                let qp = qs_base.add(lr * 128 + sub * 32);
                acc0 = _mm256_fmadd_ps(
                    dv,
                    dot_i8x16_f32_avx2(_mm_loadu_si128(qp as *const __m128i), x_ptr.add(sub * 32)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    dv,
                    dot_i8x16_f32_avx2(
                        _mm_loadu_si128(qp.add(16) as *const __m128i),
                        x_ptr.add(sub * 32 + 16),
                    ),
                    acc1,
                );
            }
            y[lr] += hsum256_ps(_mm256_add_ps(acc0, acc1));
            lr += 1;
        }
    }
}

/// 2-row-unrolled AVX2/FMA `IQ4_NL` Tile128 GEMV with register `_mm_shuffle_epi8` codebook LUT.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_iq4nl_tile128_avx2(tile_strip: &[u8], x: &[f32], y: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let valid_rows = y.len();
    let k_tiles = cols / 128;
    const TBYTES: usize = 2304;
    let lut = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            let next = tile.add(TBYTES);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(256) as *const i8, _MM_HINT_T0);
        }
        let x_ptr = x.as_ptr().add(kt * 128);
        let d_base = tile as *const u16;
        let qs_base = tile.add(256);

        let mut lr = 0usize;
        while lr + 2 <= valid_rows {
            let mut acc_a = _mm256_setzero_ps();
            let mut acc_b = _mm256_setzero_ps();
            for sub in 0..4 {
                let da = _mm256_set1_ps(f16_to_f32(*d_base.add(lr * 4 + sub)));
                let db = _mm256_set1_ps(f16_to_f32(*d_base.add((lr + 1) * 4 + sub)));
                let ra = _mm_loadu_si128(qs_base.add(lr * 64 + sub * 16) as *const __m128i);
                let rb = _mm_loadu_si128(qs_base.add((lr + 1) * 64 + sub * 16) as *const __m128i);

                let la = _mm_shuffle_epi8(lut, _mm_and_si128(ra, mask_lo));
                let ha = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(ra, 4), mask_lo));
                let lb = _mm_shuffle_epi8(lut, _mm_and_si128(rb, mask_lo));
                let hb = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(rb, 4), mask_lo));

                let xp = x_ptr.add(sub * 32);
                let pa = _mm256_add_ps(dot_i8x16_f32_avx2(la, xp), dot_i8x16_f32_avx2(ha, xp.add(16)));
                let pb = _mm256_add_ps(dot_i8x16_f32_avx2(lb, xp), dot_i8x16_f32_avx2(hb, xp.add(16)));
                acc_a = _mm256_fmadd_ps(da, pa, acc_a);
                acc_b = _mm256_fmadd_ps(db, pb, acc_b);
            }
            y[lr] += hsum256_ps(acc_a);
            y[lr + 1] += hsum256_ps(acc_b);
            lr += 2;
        }
        while lr < valid_rows {
            let mut acc = _mm256_setzero_ps();
            for sub in 0..4 {
                let dv = _mm256_set1_ps(f16_to_f32(*d_base.add(lr * 4 + sub)));
                let raw = _mm_loadu_si128(qs_base.add(lr * 64 + sub * 16) as *const __m128i);
                let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
                let p0 = dot_i8x16_f32_avx2(lo, x_ptr.add(sub * 32));
                let p1 = dot_i8x16_f32_avx2(hi, x_ptr.add(sub * 32 + 16));
                acc = _mm256_fmadd_ps(dv, _mm256_add_ps(p0, p1), acc);
            }
            y[lr] += hsum256_ps(acc);
            lr += 1;
        }
    }
}

/// 2-row-unrolled AVX2/FMA `MXFP4` Tile128 GEMV with E8M0 scales & register LUT.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_mxfp4_tile128_avx2(tile_strip: &[u8], x: &[f32], y: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let valid_rows = y.len();
    let k_tiles = cols / 128;
    const TBYTES: usize = 2176;
    let lut = _mm_loadu_si128(MXFP4_KVALUES.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            let next = tile.add(TBYTES);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(128) as *const i8, _MM_HINT_T0);
        }
        let x_ptr = x.as_ptr().add(kt * 128);
        let qs_base = tile.add(128);

        let mut lr = 0usize;
        while lr + 2 <= valid_rows {
            let mut acc_a = _mm256_setzero_ps();
            let mut acc_b = _mm256_setzero_ps();
            for sub in 0..4 {
                let da = _mm256_set1_ps(e8m0_to_f32_half(*tile.add(lr * 4 + sub)));
                let db = _mm256_set1_ps(e8m0_to_f32_half(*tile.add((lr + 1) * 4 + sub)));
                let ra = _mm_loadu_si128(qs_base.add(lr * 64 + sub * 16) as *const __m128i);
                let rb = _mm_loadu_si128(qs_base.add((lr + 1) * 64 + sub * 16) as *const __m128i);

                let la = _mm_shuffle_epi8(lut, _mm_and_si128(ra, mask_lo));
                let ha = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(ra, 4), mask_lo));
                let lb = _mm_shuffle_epi8(lut, _mm_and_si128(rb, mask_lo));
                let hb = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(rb, 4), mask_lo));

                let xp = x_ptr.add(sub * 32);
                let pa = _mm256_add_ps(dot_i8x16_f32_avx2(la, xp), dot_i8x16_f32_avx2(ha, xp.add(16)));
                let pb = _mm256_add_ps(dot_i8x16_f32_avx2(lb, xp), dot_i8x16_f32_avx2(hb, xp.add(16)));
                acc_a = _mm256_fmadd_ps(da, pa, acc_a);
                acc_b = _mm256_fmadd_ps(db, pb, acc_b);
            }
            y[lr] += hsum256_ps(acc_a);
            y[lr + 1] += hsum256_ps(acc_b);
            lr += 2;
        }
        while lr < valid_rows {
            let mut acc = _mm256_setzero_ps();
            for sub in 0..4 {
                let dv = _mm256_set1_ps(e8m0_to_f32_half(*tile.add(lr * 4 + sub)));
                let raw = _mm_loadu_si128(qs_base.add(lr * 64 + sub * 16) as *const __m128i);
                let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
                let p0 = dot_i8x16_f32_avx2(lo, x_ptr.add(sub * 32));
                let p1 = dot_i8x16_f32_avx2(hi, x_ptr.add(sub * 32 + 16));
                acc = _mm256_fmadd_ps(dv, _mm256_add_ps(p0, p1), acc);
            }
            y[lr] += hsum256_ps(acc);
            lr += 1;
        }
    }
}

/// 2-row-unrolled AVX2/FMA `NVFP4` Tile128 GEMV with OCP E4M3FN sub-block scales & register LUT.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_nvfp4_tile128_avx2(tile_strip: &[u8], x: &[f32], y: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let valid_rows = y.len();
    let k_tiles = cols / 128;
    const TBYTES: usize = 2304;
    let lut = _mm_loadu_si128(MXFP4_KVALUES.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            let next = tile.add(TBYTES);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(256) as *const i8, _MM_HINT_T0);
        }
        let x_ptr = x.as_ptr().add(kt * 128);
        let qs_base = tile.add(256);

        let mut lr = 0usize;
        while lr + 2 <= valid_rows {
            let mut acc_a = _mm256_setzero_ps();
            let mut acc_b = _mm256_setzero_ps();
            for sb in 0..8 {
                let da = _mm256_set1_ps(fp8_e4m3_to_f32(*tile.add(lr * 8 + sb)) * 0.5);
                let db = _mm256_set1_ps(fp8_e4m3_to_f32(*tile.add((lr + 1) * 8 + sb)) * 0.5);
                let ra = _mm_loadl_epi64(qs_base.add(lr * 64 + sb * 8) as *const __m128i);
                let rb = _mm_loadl_epi64(qs_base.add((lr + 1) * 64 + sb * 8) as *const __m128i);

                let la = _mm_shuffle_epi8(lut, _mm_and_si128(ra, mask_lo));
                let ha = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(ra, 4), mask_lo));
                let wa = _mm_unpacklo_epi64(la, ha);

                let lb = _mm_shuffle_epi8(lut, _mm_and_si128(rb, mask_lo));
                let hb = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(rb, 4), mask_lo));
                let wb = _mm_unpacklo_epi64(lb, hb);

                let xp = x_ptr.add(sb * 16);
                acc_a = _mm256_fmadd_ps(da, dot_i8x16_f32_avx2(wa, xp), acc_a);
                acc_b = _mm256_fmadd_ps(db, dot_i8x16_f32_avx2(wb, xp), acc_b);
            }
            y[lr] += hsum256_ps(acc_a);
            y[lr + 1] += hsum256_ps(acc_b);
            lr += 2;
        }
        while lr < valid_rows {
            let mut acc = _mm256_setzero_ps();
            for sb in 0..8 {
                let dv = _mm256_set1_ps(fp8_e4m3_to_f32(*tile.add(lr * 8 + sb)) * 0.5);
                let raw = _mm_loadl_epi64(qs_base.add(lr * 64 + sb * 8) as *const __m128i);
                let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
                let w16 = _mm_unpacklo_epi64(lo, hi);
                acc = _mm256_fmadd_ps(dv, dot_i8x16_f32_avx2(w16, x_ptr.add(sb * 16)), acc);
            }
            y[lr] += hsum256_ps(acc);
            lr += 1;
        }
    }
}

/// Hand-unrolled dual-accumulator AVX2/FMA `Q4_K` Tile128 GEMV with software prefetch.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q4k_tile128_avx2(tile_strip: &[u8], x: &[f32], y: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let valid_rows = y.len();
    let k_tiles = cols / 256;
    const TBYTES: usize = 4608;
    let mask_lo = _mm256_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            let next = tile.add(TBYTES);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(512) as *const i8, _MM_HINT_T0);
        }
        let x_ptr = x.as_ptr().add(kt * 256);
        let x_sum32 = precompute_x_sum32_batch::<1>([x_ptr])[0];

        let d_base = tile as *const u16;
        let dmin_base = tile.add(64) as *const u16;
        let sc_base = tile.add(128);
        let qs_base = tile.add(512);

        for (lr, y_slot) in y.iter_mut().enumerate().take(valid_rows) {
            let d = f16_to_f32(*d_base.add(lr));
            let dmin = f16_to_f32(*dmin_base.add(lr));
            let sc_slice = std::slice::from_raw_parts(sc_base.add(lr * 12), 12);
            let qrow = qs_base.add(lr * 128);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut mcorr = 0.0f32;

            for g in 0..4 {
                let raw = _mm256_loadu_si256(qrow.add(g * 32) as *const __m256i);
                let lo = _mm256_and_si256(raw, mask_lo);
                let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);

                let s0 = g * 2;
                let (sc0, m0) = get_scale_min_k4(s0, sc_slice);
                mcorr += dmin * m0 as f32 * x_sum32[s0];
                let p0 = _mm256_add_ps(
                    dot_u8x16_f32_avx2(_mm256_castsi256_si128(lo), x_ptr.add(s0 * 32)),
                    dot_u8x16_f32_avx2(_mm256_extracti128_si256(lo, 1), x_ptr.add(s0 * 32 + 16)),
                );
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d * sc0 as f32), p0, acc0);

                let s1 = s0 + 1;
                let (sc1, m1) = get_scale_min_k4(s1, sc_slice);
                mcorr += dmin * m1 as f32 * x_sum32[s1];
                let p1 = _mm256_add_ps(
                    dot_u8x16_f32_avx2(_mm256_castsi256_si128(hi), x_ptr.add(s1 * 32)),
                    dot_u8x16_f32_avx2(_mm256_extracti128_si256(hi, 1), x_ptr.add(s1 * 32 + 16)),
                );
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d * sc1 as f32), p1, acc1);
            }
            *y_slot += hsum256_ps(_mm256_add_ps(acc0, acc1)) - mcorr;
        }
    }
}

/// Hand-unrolled branchless AVX2/FMA `Q5_K` Tile128 GEMV (zero scalar fallback).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q5k_tile128_avx2(tile_strip: &[u8], x: &[f32], y: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let valid_rows = y.len();
    let k_tiles = cols / 256;
    const TBYTES: usize = 5632;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            let next = tile.add(TBYTES);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(512) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(1536) as *const i8, _MM_HINT_T0);
        }
        let x_ptr = x.as_ptr().add(kt * 256);
        let x_sum32 = precompute_x_sum32_batch::<1>([x_ptr])[0];

        let d_base = tile as *const u16;
        let dmin_base = tile.add(64) as *const u16;
        let sc_base = tile.add(128);
        let qh_base = tile.add(512);
        let qs_base = tile.add(1536);

        for (lr, y_slot) in y.iter_mut().enumerate().take(valid_rows) {
            let d = f16_to_f32(*d_base.add(lr));
            let dmin = f16_to_f32(*dmin_base.add(lr));
            let sc_slice = std::slice::from_raw_parts(sc_base.add(lr * 12), 12);
            let qh_vec = _mm256_loadu_si256(qh_base.add(lr * 32) as *const __m256i);
            let qrow = qs_base.add(lr * 128);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut mcorr = 0.0f32;

            for g in 0..4 {
                let raw = _mm256_loadu_si256(qrow.add(g * 32) as *const __m256i);
                let lo4 = _mm256_and_si256(raw, mask_lo);
                let hi4 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);

                let s0 = g * 2;
                let hm0 = _mm256_set1_epi8((1u8 << s0) as i8);
                let hb0 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, hm0), hm0),
                    bit16,
                );
                let q5_0 = _mm256_or_si256(lo4, hb0);
                let (sc0, m0) = get_scale_min_k4(s0, sc_slice);
                mcorr += dmin * m0 as f32 * x_sum32[s0];
                let p0 = _mm256_add_ps(
                    dot_u8x16_f32_avx2(_mm256_castsi256_si128(q5_0), x_ptr.add(s0 * 32)),
                    dot_u8x16_f32_avx2(_mm256_extracti128_si256(q5_0, 1), x_ptr.add(s0 * 32 + 16)),
                );
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d * sc0 as f32), p0, acc0);

                let s1 = s0 + 1;
                let hm1 = _mm256_set1_epi8((1u8 << s1) as i8);
                let hb1 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, hm1), hm1),
                    bit16,
                );
                let q5_1 = _mm256_or_si256(hi4, hb1);
                let (sc1, m1) = get_scale_min_k4(s1, sc_slice);
                mcorr += dmin * m1 as f32 * x_sum32[s1];
                let p1 = _mm256_add_ps(
                    dot_u8x16_f32_avx2(_mm256_castsi256_si128(q5_1), x_ptr.add(s1 * 32)),
                    dot_u8x16_f32_avx2(_mm256_extracti128_si256(q5_1, 1), x_ptr.add(s1 * 32 + 16)),
                );
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d * sc1 as f32), p1, acc1);
            }
            *y_slot += hsum256_ps(_mm256_add_ps(acc0, acc1)) - mcorr;
        }
    }
}

/// Hand-unrolled branchless AVX2/FMA `Q6_K` Tile128 GEMV (zero scalar fallback).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q6k_tile128_avx2(tile_strip: &[u8], x: &[f32], y: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let valid_rows = y.len();
    let k_tiles = cols / 256;
    const TBYTES: usize = 6720;
    let m0f = _mm256_set1_epi8(0x0F);
    let m30 = _mm256_set1_epi8(0x30);
    let sub32 = _mm256_set1_epi8(32);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            let next = tile.add(TBYTES);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(576) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(2624) as *const i8, _MM_HINT_T0);
        }
        let x_ptr = x.as_ptr().add(kt * 256);
        let d_base = tile as *const u16;
        let sc_base = tile.add(64);
        let qh_base = tile.add(576);
        let ql_base = tile.add(2624);

        for (lr, y_slot) in y.iter_mut().enumerate().take(valid_rows) {
            let d = f16_to_f32(*d_base.add(lr));
            let sc_row = sc_base.add(lr * 16);
            let qh_row = qh_base.add(lr * 64);
            let ql_row = ql_base.add(lr * 128);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();

            for half in 0..2 {
                let ql0 = _mm256_loadu_si256(ql_row.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql_row.add(half * 64 + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(qh_row.add(half * 32) as *const __m256i);
                let sc = sc_row.add(half * 8);
                let xh = x_ptr.add(half * 128);

                let q0 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql0, m0f),
                        _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30),
                    ),
                    sub32,
                );
                let q1 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, m0f),
                        _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30),
                    ),
                    sub32,
                );
                let q2 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                        _mm256_and_si256(qh, m30),
                    ),
                    sub32,
                );
                let q3 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                        _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30),
                    ),
                    sub32,
                );

                let qs4 = [q0, q1, q2, q3];
                for (q_idx, qv) in qs4.into_iter().enumerate() {
                    let s_lo = _mm256_set1_ps((*sc.add(q_idx * 2) as i8) as f32);
                    let s_hi = _mm256_set1_ps((*sc.add(q_idx * 2 + 1) as i8) as f32);
                    let xsub = xh.add(q_idx * 32);
                    acc0 = _mm256_fmadd_ps(
                        s_lo,
                        dot_i8x16_f32_avx2(_mm256_castsi256_si128(qv), xsub),
                        acc0,
                    );
                    acc1 = _mm256_fmadd_ps(
                        s_hi,
                        dot_i8x16_f32_avx2(_mm256_extracti128_si256(qv, 1), xsub.add(16)),
                        acc1,
                    );
                }
            }
            *y_slot += d * hsum256_ps(_mm256_add_ps(acc0, acc1));
        }
    }
}

/// Hand-unrolled dual-accumulator AVX2/FMA `IQ4_XS` Tile128 GEMV with register LUT.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_iq4xs_tile128_avx2(tile_strip: &[u8], x: &[f32], y: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let valid_rows = y.len();
    let k_tiles = cols / 256;
    const TBYTES: usize = 4352;
    let lut = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            let next = tile.add(TBYTES);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(256) as *const i8, _MM_HINT_T0);
        }
        let x_ptr = x.as_ptr().add(kt * 256);
        let d_base = tile as *const u16;
        let sh_base = tile.add(64) as *const u16;
        let sl_base = tile.add(128);
        let qs_base = tile.add(256);

        for (lr, y_slot) in y.iter_mut().enumerate().take(valid_rows) {
            let d = f16_to_f32(*d_base.add(lr));
            let sh = *sh_base.add(lr);
            let sl = sl_base.add(lr * 4);
            let qrow = qs_base.add(lr * 128);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();

            for sub in 0..8 {
                let ls = (((*sl.add(sub >> 1) >> (4 * (sub & 1))) & 0x0F) as i32)
                    | ((((sh >> (2 * sub)) & 3) as i32) << 4);
                let dv = _mm256_set1_ps(d * (ls - 32) as f32);
                let raw = _mm_loadu_si128(qrow.add(sub * 16) as *const __m128i);
                let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
                acc0 = _mm256_fmadd_ps(dv, dot_i8x16_f32_avx2(lo, x_ptr.add(sub * 32)), acc0);
                acc1 = _mm256_fmadd_ps(dv, dot_i8x16_f32_avx2(hi, x_ptr.add(sub * 32 + 16)), acc1);
            }
            *y_slot += hsum256_ps(_mm256_add_ps(acc0, acc1));
        }
    }
}

// ============================================================================
// Hand-Unrolled AVX2 + FMA Batched `M=2..4` `OfloTile128` GEMM Microkernels (ALL 14 Quants)
// ============================================================================

/// Compile-time-unrolled batched `OfloTile128` AVX2/FMA GEMM microkernel reading and dequantizing
/// each weight superblock ONCE across `M` tokens simultaneously (`M = 1, 2, 3, 4`).
///
/// # Safety
/// Caller must verify `avx2` and `fma` via [`crate::detect_cpu_features`], ensure every `xs[m]`
/// has length `>= cols`, and ensure every `ys[m]` has identical length `<= OFLO_TILE_ROWS`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_tile128_strip_avx2_m<const M: usize>(
    tile_strip: &[u8],
    xs: [&[f32]; M],
    ys: [&mut [f32]; M],
    cols: usize,
    quant: QuantFormat,
) {
    let valid_rows = ys[0].len().min(OFLO_TILE_ROWS);
    let mut x_ptrs = [std::ptr::null::<f32>(); M];
    let mut y_ptrs = [std::ptr::null_mut::<f32>(); M];
    for m in 0..M {
        debug_assert!(xs[m].len() >= cols);
        debug_assert!(ys[m].len() >= valid_rows);
        ys[m][..valid_rows].fill(0.0);
        x_ptrs[m] = xs[m].as_ptr();
        y_ptrs[m] = ys[m].as_mut_ptr();
    }
    gemm_tile128_strip_avx2_ptrs::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols, quant);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_tile128_strip_avx2_ptrs<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
    quant: QuantFormat,
) {
    match quant {
        QuantFormat::Q8_0 => gemm_q8_0_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ4NL => gemm_iq4nl_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::MXFP4 => gemm_mxfp4_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::NVFP4 => gemm_nvfp4_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::Q4K => gemm_q4k_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::Q5K => gemm_q5k_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::Q6K => gemm_q6k_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ4XS => gemm_iq4xs_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ3S => gemm_iq3s_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ3XXS => gemm_iq3xxs_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ2XXS => gemm_iq2xxs_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ2XS => gemm_iq2xs_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ2S => gemm_iq2s_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ1S => gemm_iq1s_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ1M => gemm_iq1m_tile128_avx2_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        _ => {}
    }
}

/// Runtime-dispatched batched `OfloTile128` AVX2/FMA GEMM supporting `M = 1, 2, 3, 4` directly
/// (and arbitrary `M > 4` tiled into `M=4` + remainder `M=3/2/1`) across ALL 14 Tile128 quants.
///
/// # Safety
/// Caller must verify `avx2` and `fma` via [`crate::detect_cpu_features`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_tile128_strip_batch_avx2(
    tile_strip: &[u8],
    xs: &[&[f32]],
    ys: &mut [&mut [f32]],
    cols: usize,
    quant: QuantFormat,
) {
    assert_eq!(xs.len(), ys.len());
    let total_m = xs.len();
    if total_m == 0 {
        return;
    }
    let valid_rows = ys[0].len().min(OFLO_TILE_ROWS);
    for m in 0..total_m {
        assert!(xs[m].len() >= cols);
        assert!(ys[m].len() >= valid_rows);
    }

    let mut off = 0usize;
    while off < total_m {
        let rem = total_m - off;
        if rem >= 4 {
            for k in 0..4 {
                ys[off + k][..valid_rows].fill(0.0);
            }
            let xp = [
                xs[off].as_ptr(),
                xs[off + 1].as_ptr(),
                xs[off + 2].as_ptr(),
                xs[off + 3].as_ptr(),
            ];
            let yp = [
                ys[off].as_mut_ptr(),
                ys[off + 1].as_mut_ptr(),
                ys[off + 2].as_mut_ptr(),
                ys[off + 3].as_mut_ptr(),
            ];
            gemm_tile128_strip_avx2_ptrs::<4>(tile_strip, xp, yp, valid_rows, cols, quant);
            off += 4;
        } else if rem == 3 {
            for k in 0..3 {
                ys[off + k][..valid_rows].fill(0.0);
            }
            let xp = [xs[off].as_ptr(), xs[off + 1].as_ptr(), xs[off + 2].as_ptr()];
            let yp = [
                ys[off].as_mut_ptr(),
                ys[off + 1].as_mut_ptr(),
                ys[off + 2].as_mut_ptr(),
            ];
            gemm_tile128_strip_avx2_ptrs::<3>(tile_strip, xp, yp, valid_rows, cols, quant);
            off += 3;
        } else if rem == 2 {
            ys[off][..valid_rows].fill(0.0);
            ys[off + 1][..valid_rows].fill(0.0);
            let xp = [xs[off].as_ptr(), xs[off + 1].as_ptr()];
            let yp = [ys[off].as_mut_ptr(), ys[off + 1].as_mut_ptr()];
            gemm_tile128_strip_avx2_ptrs::<2>(tile_strip, xp, yp, valid_rows, cols, quant);
            off += 2;
        } else {
            gemv_tile128_strip_avx2(tile_strip, xs[off], &mut ys[off][..valid_rows], cols, quant);
            off += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q8_0_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 128;
    const TBYTES: usize = 4352;
    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            _mm_prefetch(tile.add(TBYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(tile.add(TBYTES + 256) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 128));
        let d_base = tile as *const u16;
        let qs_base = tile.add(256);

        for lr in 0..valid_rows {
            let mut acc = [_mm256_setzero_ps(); M];
            for sub in 0..4 {
                let dv = _mm256_set1_ps(f16_to_f32(*d_base.add(lr * 4 + sub)));
                let qp = qs_base.add(lr * 128 + sub * 32);
                let mut sub_acc = [_mm256_setzero_ps(); M];
                fma_i8x16_batch_avx2::<M>(
                    _mm_loadu_si128(qp as *const __m128i),
                    xt,
                    sub * 32,
                    &mut sub_acc,
                );
                fma_i8x16_batch_avx2::<M>(
                    _mm_loadu_si128(qp.add(16) as *const __m128i),
                    xt,
                    sub * 32 + 16,
                    &mut sub_acc,
                );
                for m in 0..M {
                    acc[m] = _mm256_fmadd_ps(dv, sub_acc[m], acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq4nl_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 128;
    const TBYTES: usize = 2304;
    let lut = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            _mm_prefetch(tile.add(TBYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(tile.add(TBYTES + 256) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 128));
        let d_base = tile as *const u16;
        let qs_base = tile.add(256);

        for lr in 0..valid_rows {
            let mut acc = [_mm256_setzero_ps(); M];
            for sub in 0..4 {
                let dv = _mm256_set1_ps(f16_to_f32(*d_base.add(lr * 4 + sub)));
                let raw = _mm_loadu_si128(qs_base.add(lr * 64 + sub * 16) as *const __m128i);
                let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
                let mut sub_acc = [_mm256_setzero_ps(); M];
                fma_i8x16_batch_avx2::<M>(lo, xt, sub * 32, &mut sub_acc);
                fma_i8x16_batch_avx2::<M>(hi, xt, sub * 32 + 16, &mut sub_acc);
                for m in 0..M {
                    acc[m] = _mm256_fmadd_ps(dv, sub_acc[m], acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_mxfp4_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 128;
    const TBYTES: usize = 2176;
    let lut = _mm_loadu_si128(MXFP4_KVALUES.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            _mm_prefetch(tile.add(TBYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(tile.add(TBYTES + 128) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 128));
        let qs_base = tile.add(128);

        for lr in 0..valid_rows {
            let mut acc = [_mm256_setzero_ps(); M];
            for sub in 0..4 {
                let dv = _mm256_set1_ps(e8m0_to_f32_half(*tile.add(lr * 4 + sub)));
                let raw = _mm_loadu_si128(qs_base.add(lr * 64 + sub * 16) as *const __m128i);
                let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
                let mut sub_acc = [_mm256_setzero_ps(); M];
                fma_i8x16_batch_avx2::<M>(lo, xt, sub * 32, &mut sub_acc);
                fma_i8x16_batch_avx2::<M>(hi, xt, sub * 32 + 16, &mut sub_acc);
                for m in 0..M {
                    acc[m] = _mm256_fmadd_ps(dv, sub_acc[m], acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nvfp4_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 128;
    const TBYTES: usize = 2304;
    let lut = _mm_loadu_si128(MXFP4_KVALUES.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            _mm_prefetch(tile.add(TBYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(tile.add(TBYTES + 256) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 128));
        let qs_base = tile.add(256);

        for lr in 0..valid_rows {
            let mut acc = [_mm256_setzero_ps(); M];
            for sb in 0..8 {
                let dv = _mm256_set1_ps(fp8_e4m3_to_f32(*tile.add(lr * 8 + sb)) * 0.5);
                let raw = _mm_loadl_epi64(qs_base.add(lr * 64 + sb * 8) as *const __m128i);
                let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
                let w16 = _mm_unpacklo_epi64(lo, hi);
                let mut sub_acc = [_mm256_setzero_ps(); M];
                fma_i8x16_batch_avx2::<M>(w16, xt, sb * 16, &mut sub_acc);
                for m in 0..M {
                    acc[m] = _mm256_fmadd_ps(dv, sub_acc[m], acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q4k_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 4608;
    let mask_lo = _mm256_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            _mm_prefetch(tile.add(TBYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(tile.add(TBYTES + 512) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));
        let x_sum32 = precompute_x_sum32_batch::<M>(xt);

        let d_base = tile as *const u16;
        let dmin_base = tile.add(64) as *const u16;
        let sc_base = tile.add(128);
        let qs_base = tile.add(512);

        for lr in 0..valid_rows {
            let d = f16_to_f32(*d_base.add(lr));
            let dmin = f16_to_f32(*dmin_base.add(lr));
            let sc_slice = std::slice::from_raw_parts(sc_base.add(lr * 12), 12);
            let qrow = qs_base.add(lr * 128);
            let mut acc = [_mm256_setzero_ps(); M];
            let mut mcorr = [0.0f32; M];

            for g in 0..4 {
                let raw = _mm256_loadu_si256(qrow.add(g * 32) as *const __m256i);
                let lo = _mm256_and_si256(raw, mask_lo);
                let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);

                let s0 = g * 2;
                let (sc0, m0) = get_scale_min_k4(s0, sc_slice);
                let dl0 = _mm256_set1_ps(d * sc0 as f32);
                let ml0 = dmin * m0 as f32;
                let mut p0 = [_mm256_setzero_ps(); M];
                fma_u8x16_batch_avx2::<M>(_mm256_castsi256_si128(lo), xt, s0 * 32, &mut p0);
                fma_u8x16_batch_avx2::<M>(
                    _mm256_extracti128_si256(lo, 1),
                    xt,
                    s0 * 32 + 16,
                    &mut p0,
                );
                for m in 0..M {
                    mcorr[m] += ml0 * x_sum32[m][s0];
                    acc[m] = _mm256_fmadd_ps(dl0, p0[m], acc[m]);
                }

                let s1 = s0 + 1;
                let (sc1, m1) = get_scale_min_k4(s1, sc_slice);
                let dl1 = _mm256_set1_ps(d * sc1 as f32);
                let ml1 = dmin * m1 as f32;
                let mut p1 = [_mm256_setzero_ps(); M];
                fma_u8x16_batch_avx2::<M>(_mm256_castsi256_si128(hi), xt, s1 * 32, &mut p1);
                fma_u8x16_batch_avx2::<M>(
                    _mm256_extracti128_si256(hi, 1),
                    xt,
                    s1 * 32 + 16,
                    &mut p1,
                );
                for m in 0..M {
                    mcorr[m] += ml1 * x_sum32[m][s1];
                    acc[m] = _mm256_fmadd_ps(dl1, p1[m], acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]) - mcorr[m];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q5k_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 5632;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            _mm_prefetch(tile.add(TBYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(tile.add(TBYTES + 512) as *const i8, _MM_HINT_T0);
            _mm_prefetch(tile.add(TBYTES + 1536) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));
        let x_sum32 = precompute_x_sum32_batch::<M>(xt);

        let d_base = tile as *const u16;
        let dmin_base = tile.add(64) as *const u16;
        let sc_base = tile.add(128);
        let qh_base = tile.add(512);
        let qs_base = tile.add(1536);

        for lr in 0..valid_rows {
            let d = f16_to_f32(*d_base.add(lr));
            let dmin = f16_to_f32(*dmin_base.add(lr));
            let sc_slice = std::slice::from_raw_parts(sc_base.add(lr * 12), 12);
            let qh_vec = _mm256_loadu_si256(qh_base.add(lr * 32) as *const __m256i);
            let qrow = qs_base.add(lr * 128);
            let mut acc = [_mm256_setzero_ps(); M];
            let mut mcorr = [0.0f32; M];

            for g in 0..4 {
                let raw = _mm256_loadu_si256(qrow.add(g * 32) as *const __m256i);
                let lo4 = _mm256_and_si256(raw, mask_lo);
                let hi4 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);

                let s0 = g * 2;
                let hm0 = _mm256_set1_epi8((1u8 << s0) as i8);
                let hb0 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, hm0), hm0),
                    bit16,
                );
                let q5_0 = _mm256_or_si256(lo4, hb0);
                let (sc0, m0) = get_scale_min_k4(s0, sc_slice);
                let dl0 = _mm256_set1_ps(d * sc0 as f32);
                let ml0 = dmin * m0 as f32;
                let mut p0 = [_mm256_setzero_ps(); M];
                fma_u8x16_batch_avx2::<M>(_mm256_castsi256_si128(q5_0), xt, s0 * 32, &mut p0);
                fma_u8x16_batch_avx2::<M>(
                    _mm256_extracti128_si256(q5_0, 1),
                    xt,
                    s0 * 32 + 16,
                    &mut p0,
                );
                for m in 0..M {
                    mcorr[m] += ml0 * x_sum32[m][s0];
                    acc[m] = _mm256_fmadd_ps(dl0, p0[m], acc[m]);
                }

                let s1 = s0 + 1;
                let hm1 = _mm256_set1_epi8((1u8 << s1) as i8);
                let hb1 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, hm1), hm1),
                    bit16,
                );
                let q5_1 = _mm256_or_si256(hi4, hb1);
                let (sc1, m1) = get_scale_min_k4(s1, sc_slice);
                let dl1 = _mm256_set1_ps(d * sc1 as f32);
                let ml1 = dmin * m1 as f32;
                let mut p1 = [_mm256_setzero_ps(); M];
                fma_u8x16_batch_avx2::<M>(_mm256_castsi256_si128(q5_1), xt, s1 * 32, &mut p1);
                fma_u8x16_batch_avx2::<M>(
                    _mm256_extracti128_si256(q5_1, 1),
                    xt,
                    s1 * 32 + 16,
                    &mut p1,
                );
                for m in 0..M {
                    mcorr[m] += ml1 * x_sum32[m][s1];
                    acc[m] = _mm256_fmadd_ps(dl1, p1[m], acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]) - mcorr[m];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q6k_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 6720;
    let m0f = _mm256_set1_epi8(0x0F);
    let m30 = _mm256_set1_epi8(0x30);
    let sub32 = _mm256_set1_epi8(32);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            _mm_prefetch(tile.add(TBYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(tile.add(TBYTES + 576) as *const i8, _MM_HINT_T0);
            _mm_prefetch(tile.add(TBYTES + 2624) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));
        let d_base = tile as *const u16;
        let sc_base = tile.add(64);
        let qh_base = tile.add(576);
        let ql_base = tile.add(2624);

        for lr in 0..valid_rows {
            let d = f16_to_f32(*d_base.add(lr));
            let sc_row = sc_base.add(lr * 16);
            let qh_row = qh_base.add(lr * 64);
            let ql_row = ql_base.add(lr * 128);
            let mut acc = [_mm256_setzero_ps(); M];

            for half in 0..2 {
                let ql0 = _mm256_loadu_si256(ql_row.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql_row.add(half * 64 + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(qh_row.add(half * 32) as *const __m256i);
                let sc = sc_row.add(half * 8);

                let q0 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql0, m0f),
                        _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30),
                    ),
                    sub32,
                );
                let q1 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, m0f),
                        _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30),
                    ),
                    sub32,
                );
                let q2 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                        _mm256_and_si256(qh, m30),
                    ),
                    sub32,
                );
                let q3 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                        _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30),
                    ),
                    sub32,
                );

                for (q_idx, qv) in [q0, q1, q2, q3].into_iter().enumerate() {
                    let s_lo = _mm256_set1_ps((*sc.add(q_idx * 2) as i8) as f32);
                    let s_hi = _mm256_set1_ps((*sc.add(q_idx * 2 + 1) as i8) as f32);
                    let base_off = half * 128 + q_idx * 32;
                    let mut p_lo = [_mm256_setzero_ps(); M];
                    let mut p_hi = [_mm256_setzero_ps(); M];
                    fma_i8x16_batch_avx2::<M>(
                        _mm256_castsi256_si128(qv),
                        xt,
                        base_off,
                        &mut p_lo,
                    );
                    fma_i8x16_batch_avx2::<M>(
                        _mm256_extracti128_si256(qv, 1),
                        xt,
                        base_off + 16,
                        &mut p_hi,
                    );
                    for m in 0..M {
                        acc[m] = _mm256_fmadd_ps(s_lo, p_lo[m], acc[m]);
                        acc[m] = _mm256_fmadd_ps(s_hi, p_hi[m], acc[m]);
                    }
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += d * hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq4xs_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 4352;
    let lut = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * TBYTES);
        if kt + 1 < k_tiles {
            _mm_prefetch(tile.add(TBYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(tile.add(TBYTES + 256) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));
        let d_base = tile as *const u16;
        let sh_base = tile.add(64) as *const u16;
        let sl_base = tile.add(128);
        let qs_base = tile.add(256);

        for lr in 0..valid_rows {
            let d = f16_to_f32(*d_base.add(lr));
            let sh = *sh_base.add(lr);
            let sl = sl_base.add(lr * 4);
            let qrow = qs_base.add(lr * 128);
            let mut acc = [_mm256_setzero_ps(); M];

            for sub in 0..8 {
                let ls = (((*sl.add(sub >> 1) >> (4 * (sub & 1))) & 0x0F) as i32)
                    | ((((sh >> (2 * sub)) & 3) as i32) << 4);
                let dv = _mm256_set1_ps(d * (ls - 32) as f32);
                let raw = _mm_loadu_si128(qrow.add(sub * 16) as *const __m128i);
                let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
                let mut sub_acc = [_mm256_setzero_ps(); M];
                fma_i8x16_batch_avx2::<M>(lo, xt, sub * 32, &mut sub_acc);
                fma_i8x16_batch_avx2::<M>(hi, xt, sub * 32 + 16, &mut sub_acc);
                for m in 0..M {
                    acc[m] = _mm256_fmadd_ps(dv, sub_acc[m], acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq3s_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 3520;

    for kt in 0..k_tiles {
        let tile = &tile_strip[kt * TBYTES..(kt + 1) * TBYTES];
        if kt + 1 < k_tiles {
            let next = tile_strip.as_ptr().add((kt + 1) * TBYTES);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(448) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(1472) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));

        for lr in 0..valid_rows {
            let d = f16_to_f32(read_u16_le(tile, lr * 2));
            let scales = &tile[64 + lr * 4..64 + lr * 4 + 4];
            let qh = &tile[192 + lr * 8..192 + lr * 8 + 8];
            let signs = &tile[448 + lr * 32..448 + lr * 32 + 32];
            let qs = &tile[1472 + lr * 64..1472 + lr * 64 + 64];
            let mut acc = [_mm256_setzero_ps(); M];

            for sub in 0..8 {
                let sc_b = scales[sub >> 1];
                let sc_n = if (sub & 1) != 0 { sc_b >> 4 } else { sc_b & 0x0F };
                let db = _mm256_set1_ps(d * (1 + 2 * sc_n as u32) as f32);
                let hb = qh[sub] as usize;
                let mut sub0 = [_mm256_setzero_ps(); M];
                let mut sub1 = [_mm256_setzero_ps(); M];

                // Hand-unrolled 4x across l=0..4 with dual accumulator chains
                let idx0a = (qs[sub * 8] as usize) | ((hb << 8) & 256);
                let idx0b = (qs[sub * 8 + 1] as usize) | ((hb << 7) & 256);
                let w0 = unpack_u8x8_signed_avx2(
                    (IQ3S_GRID[idx0a] as u64) | ((IQ3S_GRID[idx0b] as u64) << 32),
                    signs[sub * 4],
                );
                let idx1a = (qs[sub * 8 + 2] as usize) | ((hb << 6) & 256);
                let idx1b = (qs[sub * 8 + 3] as usize) | ((hb << 5) & 256);
                let w1 = unpack_u8x8_signed_avx2(
                    (IQ3S_GRID[idx1a] as u64) | ((IQ3S_GRID[idx1b] as u64) << 32),
                    signs[sub * 4 + 1],
                );
                for m in 0..M {
                    let xp = xt[m].add(sub * 32);
                    sub0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), sub0[m]);
                    sub1[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), sub1[m]);
                }

                let idx2a = (qs[sub * 8 + 4] as usize) | ((hb << 4) & 256);
                let idx2b = (qs[sub * 8 + 5] as usize) | ((hb << 3) & 256);
                let w2 = unpack_u8x8_signed_avx2(
                    (IQ3S_GRID[idx2a] as u64) | ((IQ3S_GRID[idx2b] as u64) << 32),
                    signs[sub * 4 + 2],
                );
                let idx3a = (qs[sub * 8 + 6] as usize) | ((hb << 2) & 256);
                let idx3b = (qs[sub * 8 + 7] as usize) | ((hb << 1) & 256);
                let w3 = unpack_u8x8_signed_avx2(
                    (IQ3S_GRID[idx3a] as u64) | ((IQ3S_GRID[idx3b] as u64) << 32),
                    signs[sub * 4 + 3],
                );
                for m in 0..M {
                    let xp = xt[m].add(sub * 32);
                    sub0[m] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp.add(16)), sub0[m]);
                    sub1[m] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp.add(24)), sub1[m]);
                    acc[m] = _mm256_fmadd_ps(db, _mm256_add_ps(sub0[m], sub1[m]), acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq3xxs_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 3136;

    for kt in 0..k_tiles {
        let tile = &tile_strip[kt * TBYTES..(kt + 1) * TBYTES];
        if kt + 1 < k_tiles {
            _mm_prefetch(tile_strip.as_ptr().add((kt + 1) * TBYTES) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));

        for lr in 0..valid_rows {
            let d = f16_to_f32(read_u16_le(tile, lr * 2));
            let qs = &tile[64 + lr * 96..64 + lr * 96 + 96];
            let mut acc = [_mm256_setzero_ps(); M];

            for sub in 0..8 {
                let qptr = &qs[sub * 8..(sub + 1) * 8];
                let aux32 = read_u32_le(qs, 64 + sub * 4);
                let db = _mm256_set1_ps(d * (0.5f32 + (aux32 >> 28) as f32) * 0.5f32);
                let mut sub0 = [_mm256_setzero_ps(); M];
                let mut sub1 = [_mm256_setzero_ps(); M];

                for pair in 0..2 {
                    let l0 = pair * 2;
                    let l1 = l0 + 1;
                    let g0 = (IQ3XXS_GRID[qptr[2 * l0] as usize] as u64)
                        | ((IQ3XXS_GRID[qptr[2 * l0 + 1] as usize] as u64) << 32);
                    let g1 = (IQ3XXS_GRID[qptr[2 * l1] as usize] as u64)
                        | ((IQ3XXS_GRID[qptr[2 * l1 + 1] as usize] as u64) << 32);
                    let w0 = unpack_u8x8_signed_avx2(
                        g0,
                        KSIGNS_IQ2XS[((aux32 >> (7 * l0)) & 127) as usize],
                    );
                    let w1 = unpack_u8x8_signed_avx2(
                        g1,
                        KSIGNS_IQ2XS[((aux32 >> (7 * l1)) & 127) as usize],
                    );
                    for m in 0..M {
                        let xp = xt[m].add(sub * 32 + l0 * 8);
                        sub0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), sub0[m]);
                        sub1[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), sub1[m]);
                    }
                }
                for m in 0..M {
                    acc[m] = _mm256_fmadd_ps(db, _mm256_add_ps(sub0[m], sub1[m]), acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq2xxs_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 2112;

    for kt in 0..k_tiles {
        let tile = &tile_strip[kt * TBYTES..(kt + 1) * TBYTES];
        if kt + 1 < k_tiles {
            _mm_prefetch(tile_strip.as_ptr().add((kt + 1) * TBYTES) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));

        for lr in 0..valid_rows {
            let d = f16_to_f32(read_u16_le(tile, lr * 2));
            let qs = &tile[64 + lr * 64..64 + lr * 64 + 64];
            let mut acc = [_mm256_setzero_ps(); M];

            for sub in 0..8 {
                let aux0 = read_u32_le(qs, sub * 8);
                let aux1 = read_u32_le(qs, sub * 8 + 4);
                let db = _mm256_set1_ps(d * (0.5f32 + (aux1 >> 28) as f32) * 0.25f32);
                let mut sub0 = [_mm256_setzero_ps(); M];
                let mut sub1 = [_mm256_setzero_ps(); M];

                for pair in 0..2 {
                    let l0 = pair * 2;
                    let l1 = l0 + 1;
                    let w0 = unpack_u8x8_signed_avx2(
                        IQ2XXS_GRID[((aux0 >> (8 * l0)) & 0xFF) as usize],
                        KSIGNS_IQ2XS[((aux1 >> (7 * l0)) & 127) as usize],
                    );
                    let w1 = unpack_u8x8_signed_avx2(
                        IQ2XXS_GRID[((aux0 >> (8 * l1)) & 0xFF) as usize],
                        KSIGNS_IQ2XS[((aux1 >> (7 * l1)) & 127) as usize],
                    );
                    for m in 0..M {
                        let xp = xt[m].add(sub * 32 + l0 * 8);
                        sub0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), sub0[m]);
                        sub1[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), sub1[m]);
                    }
                }
                for m in 0..M {
                    acc[m] = _mm256_fmadd_ps(db, _mm256_add_ps(sub0[m], sub1[m]), acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq2xs_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 2368;

    for kt in 0..k_tiles {
        let tile = &tile_strip[kt * TBYTES..(kt + 1) * TBYTES];
        if kt + 1 < k_tiles {
            _mm_prefetch(tile_strip.as_ptr().add((kt + 1) * TBYTES) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));

        for lr in 0..valid_rows {
            let d = f16_to_f32(read_u16_le(tile, lr * 2));
            let scales = &tile[64 + lr * 8..64 + lr * 8 + 8];
            let qs = &tile[320 + lr * 64..320 + lr * 64 + 64];
            let mut acc = [_mm256_setzero_ps(); M];

            for (sub, &sb) in scales.iter().enumerate() {
                let db0 = _mm256_set1_ps(d * (0.5f32 + (sb & 0x0F) as f32) * 0.25f32);
                let db1 = _mm256_set1_ps(d * (0.5f32 + (sb >> 4) as f32) * 0.25f32);

                let q0 = read_u16_le(qs, (sub * 4) * 2);
                let q1 = read_u16_le(qs, (sub * 4 + 1) * 2);
                let w0 = unpack_u8x8_signed_avx2(IQ2XS_GRID[(q0 & 511) as usize], KSIGNS_IQ2XS[(q0 >> 9) as usize]);
                let w1 = unpack_u8x8_signed_avx2(IQ2XS_GRID[(q1 & 511) as usize], KSIGNS_IQ2XS[(q1 >> 9) as usize]);

                let q2 = read_u16_le(qs, (sub * 4 + 2) * 2);
                let q3 = read_u16_le(qs, (sub * 4 + 3) * 2);
                let w2 = unpack_u8x8_signed_avx2(IQ2XS_GRID[(q2 & 511) as usize], KSIGNS_IQ2XS[(q2 >> 9) as usize]);
                let w3 = unpack_u8x8_signed_avx2(IQ2XS_GRID[(q3 & 511) as usize], KSIGNS_IQ2XS[(q3 >> 9) as usize]);

                for m in 0..M {
                    let xp = xt[m].add(sub * 32);
                    let p01 = _mm256_fmadd_ps(
                        w1,
                        _mm256_loadu_ps(xp.add(8)),
                        _mm256_mul_ps(w0, _mm256_loadu_ps(xp)),
                    );
                    let p23 = _mm256_fmadd_ps(
                        w3,
                        _mm256_loadu_ps(xp.add(24)),
                        _mm256_mul_ps(w2, _mm256_loadu_ps(xp.add(16))),
                    );
                    acc[m] = _mm256_fmadd_ps(db0, p01, acc[m]);
                    acc[m] = _mm256_fmadd_ps(db1, p23, acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq2s_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 2624;

    for kt in 0..k_tiles {
        let tile = &tile_strip[kt * TBYTES..(kt + 1) * TBYTES];
        if kt + 1 < k_tiles {
            _mm_prefetch(tile_strip.as_ptr().add((kt + 1) * TBYTES) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));

        for lr in 0..valid_rows {
            let d = f16_to_f32(read_u16_le(tile, lr * 2));
            let scales = &tile[64 + lr * 8..64 + lr * 8 + 8];
            let qh = &tile[320 + lr * 8..320 + lr * 8 + 8];
            let qs = &tile[576 + lr * 64..576 + lr * 64 + 64];
            let mut acc = [_mm256_setzero_ps(); M];

            for sub in 0..8 {
                let sb = scales[sub];
                let db0 = _mm256_set1_ps(d * (0.5f32 + (sb & 0x0F) as f32) * 0.25f32);
                let db1 = _mm256_set1_ps(d * (0.5f32 + (sb >> 4) as f32) * 0.25f32);
                let qptr = &qs[sub * 4..(sub + 1) * 4];
                let sptr = &qs[32 + sub * 4..32 + (sub + 1) * 4];
                let h = qh[sub] as usize;

                let w0 = unpack_u8x8_signed_avx2(
                    IQ2S_GRID[(qptr[0] as usize) | ((h << 8) & 0x300)],
                    sptr[0],
                );
                let w1 = unpack_u8x8_signed_avx2(
                    IQ2S_GRID[(qptr[1] as usize) | ((h << 6) & 0x300)],
                    sptr[1],
                );
                let w2 = unpack_u8x8_signed_avx2(
                    IQ2S_GRID[(qptr[2] as usize) | ((h << 4) & 0x300)],
                    sptr[2],
                );
                let w3 = unpack_u8x8_signed_avx2(
                    IQ2S_GRID[(qptr[3] as usize) | ((h << 2) & 0x300)],
                    sptr[3],
                );

                for m in 0..M {
                    let xp = xt[m].add(sub * 32);
                    let p01 = _mm256_fmadd_ps(
                        w1,
                        _mm256_loadu_ps(xp.add(8)),
                        _mm256_mul_ps(w0, _mm256_loadu_ps(xp)),
                    );
                    let p23 = _mm256_fmadd_ps(
                        w3,
                        _mm256_loadu_ps(xp.add(24)),
                        _mm256_mul_ps(w2, _mm256_loadu_ps(xp.add(16))),
                    );
                    acc[m] = _mm256_fmadd_ps(db0, p01, acc[m]);
                    acc[m] = _mm256_fmadd_ps(db1, p23, acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq1s_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 1600;

    for kt in 0..k_tiles {
        let tile = &tile_strip[kt * TBYTES..(kt + 1) * TBYTES];
        if kt + 1 < k_tiles {
            _mm_prefetch(tile_strip.as_ptr().add((kt + 1) * TBYTES) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));

        for lr in 0..valid_rows {
            let d = f16_to_f32(read_u16_le(tile, lr * 2));
            let qh = &tile[64 + lr * 16..64 + lr * 16 + 16];
            let qs = &tile[576 + lr * 32..576 + lr * 32 + 32];
            let mut acc = [_mm256_setzero_ps(); M];

            for sub in 0..8 {
                let h = read_u16_le(qh, sub * 2);
                let dl = _mm256_set1_ps(d * (2 * ((h >> 12) & 7) as u32 + 1) as f32);
                let delta_v = _mm256_set1_ps(if (h & 0x8000) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                });
                let qptr = &qs[sub * 4..(sub + 1) * 4];

                let w0 = unpack_iq1s_8_avx2(
                    IQ1S_GRID_GPU[(qptr[0] as usize) | (((h & 7) as usize) << 8)],
                    delta_v,
                );
                let w1 = unpack_iq1s_8_avx2(
                    IQ1S_GRID_GPU[(qptr[1] as usize) | ((((h >> 3) & 7) as usize) << 8)],
                    delta_v,
                );
                let w2 = unpack_iq1s_8_avx2(
                    IQ1S_GRID_GPU[(qptr[2] as usize) | ((((h >> 6) & 7) as usize) << 8)],
                    delta_v,
                );
                let w3 = unpack_iq1s_8_avx2(
                    IQ1S_GRID_GPU[(qptr[3] as usize) | ((((h >> 9) & 7) as usize) << 8)],
                    delta_v,
                );

                for m in 0..M {
                    let xp = xt[m].add(sub * 32);
                    let p01 = _mm256_fmadd_ps(
                        w1,
                        _mm256_loadu_ps(xp.add(8)),
                        _mm256_mul_ps(w0, _mm256_loadu_ps(xp)),
                    );
                    let p23 = _mm256_fmadd_ps(
                        w3,
                        _mm256_loadu_ps(xp.add(24)),
                        _mm256_mul_ps(w2, _mm256_loadu_ps(xp.add(16))),
                    );
                    acc[m] = _mm256_fmadd_ps(dl, _mm256_add_ps(p01, p23), acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq1m_tile128_avx2_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = cols / 256;
    const TBYTES: usize = 1792;
    let pos_delta = _mm256_set1_ps(IQ1S_DELTA);
    let neg_delta = _mm256_set1_ps(-IQ1S_DELTA);

    for kt in 0..k_tiles {
        let tile = &tile_strip[kt * TBYTES..(kt + 1) * TBYTES];
        if kt + 1 < k_tiles {
            _mm_prefetch(tile_strip.as_ptr().add((kt + 1) * TBYTES) as *const i8, _MM_HINT_T0);
        }
        let xt: [*const f32; M] = std::array::from_fn(|m| x_ptrs[m].add(kt * 256));

        for lr in 0..valid_rows {
            let scales = &tile[lr * 8..lr * 8 + 8];
            let qh = &tile[256 + lr * 16..256 + lr * 16 + 16];
            let qs = &tile[768 + lr * 32..768 + lr * 32 + 32];

            let sc0 = read_u16_le(scales, 0);
            let sc1 = read_u16_le(scales, 2);
            let sc2 = read_u16_le(scales, 4);
            let sc3 = read_u16_le(scales, 6);
            let d_bits =
                (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
            let d = f16_to_f32(d_bits);
            let sc_pairs = [sc0, sc1, sc2, sc3];

            let mut acc = [_mm256_setzero_ps(); M];
            for sub in 0..8 {
                let sc_pair = sc_pairs[sub >> 1];
                let shift = 6 * (sub & 1);
                let dl1 = _mm256_set1_ps(d * (2 * ((sc_pair >> shift) & 7) as u32 + 1) as f32);
                let dl2 =
                    _mm256_set1_ps(d * (2 * ((sc_pair >> (shift + 3)) & 7) as u32 + 1) as f32);

                let qptr = &qs[sub * 4..(sub + 1) * 4];
                let hptr = &qh[sub * 2..(sub + 1) * 2];
                let idx0 = (qptr[0] as usize) | (((hptr[0] as usize) << 8) & 0x700);
                let idx1 = (qptr[1] as usize) | (((hptr[0] as usize) << 4) & 0x700);
                let idx2 = (qptr[2] as usize) | (((hptr[1] as usize) << 8) & 0x700);
                let idx3 = (qptr[3] as usize) | (((hptr[1] as usize) << 4) & 0x700);

                let w0 = unpack_iq1s_8_avx2(
                    IQ1S_GRID_GPU[idx0],
                    if (hptr[0] & 0x08) != 0 { neg_delta } else { pos_delta },
                );
                let w1 = unpack_iq1s_8_avx2(
                    IQ1S_GRID_GPU[idx1],
                    if (hptr[0] & 0x80) != 0 { neg_delta } else { pos_delta },
                );
                let w2 = unpack_iq1s_8_avx2(
                    IQ1S_GRID_GPU[idx2],
                    if (hptr[1] & 0x08) != 0 { neg_delta } else { pos_delta },
                );
                let w3 = unpack_iq1s_8_avx2(
                    IQ1S_GRID_GPU[idx3],
                    if (hptr[1] & 0x80) != 0 { neg_delta } else { pos_delta },
                );

                for m in 0..M {
                    let xp = xt[m].add(sub * 32);
                    let p01 = _mm256_fmadd_ps(
                        w1,
                        _mm256_loadu_ps(xp.add(8)),
                        _mm256_mul_ps(w0, _mm256_loadu_ps(xp)),
                    );
                    let p23 = _mm256_fmadd_ps(
                        w3,
                        _mm256_loadu_ps(xp.add(24)),
                        _mm256_mul_ps(w2, _mm256_loadu_ps(xp.add(16))),
                    );
                    acc[m] = _mm256_fmadd_ps(dl1, p01, acc[m]);
                    acc[m] = _mm256_fmadd_ps(dl2, p23, acc[m]);
                }
            }
            for m in 0..M {
                *y_ptrs[m].add(lr) += hsum256_ps(acc[m]);
            }
        }
    }
}

// ============================================================================
// Hand-Unrolled AVX2 + FMA Dense GEMV & Batched `M=2..4` GEMM (`F32`, `F16`, `BF16`, `FP8E4M3`)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_avx2_f16c(w_ptr: *const u16, x_ptr: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(i) as *const __m128i));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(i + 8) as *const __m128i));
        let w2 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(i + 16) as *const __m128i));
        let w3 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(i + 24) as *const __m128i));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptr.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptr.add(i + 8)), acc1);
        acc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x_ptr.add(i + 16)), acc2);
        acc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x_ptr.add(i + 24)), acc3);
        i += 32;
    }
    while i + 8 <= n {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(i) as *const __m128i));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptr.add(i)), acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    while i < n {
        sum += f16_to_f32(*w_ptr.add(i)) * *x_ptr.add(i);
        i += 1;
    }
    sum
}

/// Hand-unrolled 4x AVX2 + FMA dense row dot product for `F32`, `F16`, `BF16`, and `FP8E4M3`.
///
/// # Safety
/// Caller must verify `avx2` and `fma` via [`crate::detect_cpu_features`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_dense_avx2(row_bytes: &[u8], x: &[f32], quant: QuantFormat) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let x_ptr = x.as_ptr();

    match quant {
        QuantFormat::F32 => {
            let w_ptr = row_bytes.as_ptr() as *const f32;
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(w_ptr.add(i)),
                    _mm256_loadu_ps(x_ptr.add(i)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(w_ptr.add(i + 8)),
                    _mm256_loadu_ps(x_ptr.add(i + 8)),
                    acc1,
                );
                acc2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(w_ptr.add(i + 16)),
                    _mm256_loadu_ps(x_ptr.add(i + 16)),
                    acc2,
                );
                acc3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(w_ptr.add(i + 24)),
                    _mm256_loadu_ps(x_ptr.add(i + 24)),
                    acc3,
                );
                i += 32;
            }
            while i + 8 <= n {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(w_ptr.add(i)),
                    _mm256_loadu_ps(x_ptr.add(i)),
                    acc0,
                );
                i += 8;
            }
            let mut sum =
                hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
            while i < n {
                sum += *w_ptr.add(i) * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        QuantFormat::BF16 => {
            let w_ptr = row_bytes.as_ptr() as *const u16;
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(i) as *const __m128i)),
                    16,
                ));
                let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(i + 8) as *const __m128i)),
                    16,
                ));
                let w2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(i + 16) as *const __m128i)),
                    16,
                ));
                let w3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(i + 24) as *const __m128i)),
                    16,
                ));
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptr.add(i + 8)), acc1);
                acc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x_ptr.add(i + 16)), acc2);
                acc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x_ptr.add(i + 24)), acc3);
                i += 32;
            }
            while i + 8 <= n {
                let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(i) as *const __m128i)),
                    16,
                ));
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptr.add(i)), acc0);
                i += 8;
            }
            let mut sum =
                hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
            while i < n {
                sum += bf16_to_f32(*w_ptr.add(i)) * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        QuantFormat::FP8E4M3 => {
            let w_ptr = row_bytes.as_ptr();
            let lut_ptr = FP8_E4M3_TO_F32_LUT.as_ptr();
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                let idx0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(w_ptr.add(i) as *const __m128i));
                let idx1 =
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(w_ptr.add(i + 8) as *const __m128i));
                let w0 = _mm256_i32gather_ps(lut_ptr, idx0, 4);
                let w1 = _mm256_i32gather_ps(lut_ptr, idx1, 4);
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptr.add(i + 8)), acc1);
                i += 16;
            }
            while i + 8 <= n {
                let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(w_ptr.add(i) as *const __m128i));
                let w = _mm256_i32gather_ps(lut_ptr, idx, 4);
                acc0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_ptr.add(i)), acc0);
                i += 8;
            }
            let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
            while i < n {
                sum += FP8_E4M3_TO_F32_LUT[*w_ptr.add(i) as usize] * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        QuantFormat::F16 => {
            let w_ptr = row_bytes.as_ptr() as *const u16;
            if std::arch::is_x86_feature_detected!("f16c") {
                return dot_f16_avx2_f16c(w_ptr, x_ptr, n);
            }
            let mut sum = 0.0f32;
            for i in 0..n {
                sum += f16_to_f32(*w_ptr.add(i)) * *x_ptr.add(i);
            }
            sum
        }
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_dense_f16_strip_avx2_f16c(weights: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let rows = y_out.len();
    let row_bytes = cols * 2;
    let x_ptr = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= rows {
        let w0 = weights.as_ptr().add(r * row_bytes) as *const u16;
        let w1 = weights.as_ptr().add((r + 1) * row_bytes) as *const u16;
        let w2 = weights.as_ptr().add((r + 2) * row_bytes) as *const u16;
        let w3 = weights.as_ptr().add((r + 3) * row_bytes) as *const u16;
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 8 <= cols {
            let xv = _mm256_loadu_ps(x_ptr.add(c));
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(w0.add(c) as *const __m128i)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(w1.add(c) as *const __m128i)), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(w2.add(c) as *const __m128i)), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(w3.add(c) as *const __m128i)), xv, a3);
            c += 8;
        }
        let mut s0 = hsum256_ps(a0);
        let mut s1 = hsum256_ps(a1);
        let mut s2 = hsum256_ps(a2);
        let mut s3 = hsum256_ps(a3);
        while c < cols {
            let xv = *x_ptr.add(c);
            s0 += f16_to_f32(*w0.add(c)) * xv;
            s1 += f16_to_f32(*w1.add(c)) * xv;
            s2 += f16_to_f32(*w2.add(c)) * xv;
            s3 += f16_to_f32(*w3.add(c)) * xv;
            c += 1;
        }
        y_out[r] = s0;
        y_out[r + 1] = s1;
        y_out[r + 2] = s2;
        y_out[r + 3] = s3;
        r += 4;
    }
    while r < rows {
        let wp = weights.as_ptr().add(r * row_bytes) as *const u16;
        y_out[r] = dot_f16_avx2_f16c(wp, x_ptr, cols);
        r += 1;
    }
}

/// Exact AVX2 + FMA row dot products for legacy GGUF formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
/// `Q2K`, `Q3K`) directly over canonical raw GGUF row bytes (0 ULP / <= 1e-5 vs `ref_dequant`).
///
/// # Safety
/// Caller must verify `avx2` and `fma` via [`crate::detect_cpu_features`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_legacy_quant_avx2(row_bytes: &[u8], x: &[f32], quant: QuantFormat) -> f32 {
    use std::arch::x86_64::*;

    let x_ptr = x.as_ptr();
    match quant {
        QuantFormat::Q4_0 => {
            let mask0f = _mm_set1_epi8(0x0F);
            let bias8 = _mm_set1_epi8(8);
            let mut acc = _mm256_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<18>().0.iter().enumerate() {
                let d_v = _mm256_set1_ps(f16_to_f32(read_u16_le(blk, 0)));
                let q = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
                let lo = _mm_sub_epi8(_mm_and_si128(q, mask0f), bias8);
                let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask0f), bias8);
                let xp = x_ptr.add(b * 32);
                let p = _mm256_add_ps(
                    dot_i8x16_f32_avx2(lo, xp),
                    dot_i8x16_f32_avx2(hi, xp.add(16)),
                );
                acc = _mm256_fmadd_ps(d_v, p, acc);
            }
            hsum256_ps(acc)
        }
        QuantFormat::Q4_1 => {
            let mask0f = _mm_set1_epi8(0x0F);
            let mut acc = _mm256_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<20>().0.iter().enumerate() {
                let d_v = _mm256_set1_ps(f16_to_f32(read_u16_le(blk, 0)));
                let m_v = _mm256_set1_ps(f16_to_f32(read_u16_le(blk, 2)));
                let q = _mm_loadu_si128(blk.as_ptr().add(4) as *const __m128i);
                let lo = _mm_and_si128(q, mask0f);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
                let xp = x_ptr.add(b * 32);
                let p = _mm256_add_ps(
                    dot_u8x16_f32_avx2(lo, xp),
                    dot_u8x16_f32_avx2(hi, xp.add(16)),
                );
                let sum_x = _mm256_add_ps(
                    _mm256_add_ps(_mm256_loadu_ps(xp), _mm256_loadu_ps(xp.add(8))),
                    _mm256_add_ps(_mm256_loadu_ps(xp.add(16)), _mm256_loadu_ps(xp.add(24))),
                );
                acc = _mm256_fmadd_ps(d_v, p, _mm256_fmadd_ps(m_v, sum_x, acc));
            }
            hsum256_ps(acc)
        }
        QuantFormat::Q5_0 => {
            let mask0f = _mm_set1_epi8(0x0F);
            let bit_masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let v16 = _mm256_set1_epi32(16);
            let mut acc = _mm256_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<22>().0.iter().enumerate() {
                let d_v = _mm256_set1_ps(f16_to_f32(read_u16_le(blk, 0)));
                let qh = read_u32_le(blk, 2);
                let q = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
                let lo = _mm_and_si128(q, mask0f);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
                let xp = x_ptr.add(b * 32);

                let hb0 = _mm256_and_si256(
                    _mm256_cmpeq_epi32(
                        _mm256_and_si256(_mm256_set1_epi32((qh & 0xFF) as i32), bit_masks),
                        bit_masks,
                    ),
                    v16,
                );
                let hb1 = _mm256_and_si256(
                    _mm256_cmpeq_epi32(
                        _mm256_and_si256(_mm256_set1_epi32(((qh >> 8) & 0xFF) as i32), bit_masks),
                        bit_masks,
                    ),
                    v16,
                );
                let hb2 = _mm256_and_si256(
                    _mm256_cmpeq_epi32(
                        _mm256_and_si256(_mm256_set1_epi32(((qh >> 16) & 0xFF) as i32), bit_masks),
                        bit_masks,
                    ),
                    v16,
                );
                let hb3 = _mm256_and_si256(
                    _mm256_cmpeq_epi32(
                        _mm256_and_si256(_mm256_set1_epi32(((qh >> 24) & 0xFF) as i32), bit_masks),
                        bit_masks,
                    ),
                    v16,
                );

                let f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_or_si256(_mm256_cvtepu8_epi32(lo), hb0),
                    v16,
                ));
                let f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), hb1),
                    v16,
                ));
                let f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_or_si256(_mm256_cvtepu8_epi32(hi), hb2),
                    v16,
                ));
                let f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), hb3),
                    v16,
                ));

                let p01 = _mm256_fmadd_ps(
                    f1,
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_mul_ps(f0, _mm256_loadu_ps(xp)),
                );
                let p23 = _mm256_fmadd_ps(
                    f3,
                    _mm256_loadu_ps(xp.add(24)),
                    _mm256_mul_ps(f2, _mm256_loadu_ps(xp.add(16))),
                );
                acc = _mm256_fmadd_ps(d_v, _mm256_add_ps(p01, p23), acc);
            }
            hsum256_ps(acc)
        }
        QuantFormat::Q5_1 => {
            let mask0f = _mm_set1_epi8(0x0F);
            let bit_masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let v16 = _mm256_set1_epi32(16);
            let mut acc = _mm256_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<24>().0.iter().enumerate() {
                let d_v = _mm256_set1_ps(f16_to_f32(read_u16_le(blk, 0)));
                let m_v = _mm256_set1_ps(f16_to_f32(read_u16_le(blk, 2)));
                let qh = read_u32_le(blk, 4);
                let q = _mm_loadu_si128(blk.as_ptr().add(8) as *const __m128i);
                let lo = _mm_and_si128(q, mask0f);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
                let xp = x_ptr.add(b * 32);

                let hb0 = _mm256_and_si256(
                    _mm256_cmpeq_epi32(
                        _mm256_and_si256(_mm256_set1_epi32((qh & 0xFF) as i32), bit_masks),
                        bit_masks,
                    ),
                    v16,
                );
                let hb1 = _mm256_and_si256(
                    _mm256_cmpeq_epi32(
                        _mm256_and_si256(_mm256_set1_epi32(((qh >> 8) & 0xFF) as i32), bit_masks),
                        bit_masks,
                    ),
                    v16,
                );
                let hb2 = _mm256_and_si256(
                    _mm256_cmpeq_epi32(
                        _mm256_and_si256(_mm256_set1_epi32(((qh >> 16) & 0xFF) as i32), bit_masks),
                        bit_masks,
                    ),
                    v16,
                );
                let hb3 = _mm256_and_si256(
                    _mm256_cmpeq_epi32(
                        _mm256_and_si256(_mm256_set1_epi32(((qh >> 24) & 0xFF) as i32), bit_masks),
                        bit_masks,
                    ),
                    v16,
                );

                let f0 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(lo), hb0));
                let f1 = _mm256_cvtepi32_ps(_mm256_or_si256(
                    _mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)),
                    hb1,
                ));
                let f2 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(hi), hb2));
                let f3 = _mm256_cvtepi32_ps(_mm256_or_si256(
                    _mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)),
                    hb3,
                ));

                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let x2 = _mm256_loadu_ps(xp.add(16));
                let x3 = _mm256_loadu_ps(xp.add(24));
                let p01 = _mm256_fmadd_ps(f1, x1, _mm256_mul_ps(f0, x0));
                let p23 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f2, x2));
                let sum_x = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                acc = _mm256_fmadd_ps(d_v, _mm256_add_ps(p01, p23), _mm256_fmadd_ps(m_v, sum_x, acc));
            }
            hsum256_ps(acc)
        }
        QuantFormat::Q2K => {
            let mask3 = _mm_set1_epi8(3);
            let mut acc = _mm256_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<84>().0.iter().enumerate() {
                let scales = &blk[0..16];
                let qs = blk.as_ptr().add(16);
                let d = f16_to_f32(read_u16_le(blk, 80));
                let dmin = f16_to_f32(read_u16_le(blk, 82));
                let xb = x_ptr.add(b * 256);
                let mut is = 0usize;
                let mut y_off = 0usize;
                for n in 0..2 {
                    let q_lo = _mm_loadu_si128(qs.add(n * 32) as *const __m128i);
                    let q_hi = _mm_loadu_si128(qs.add(n * 32 + 16) as *const __m128i);
                    for j in 0..4 {
                        let q0 = match j {
                            0 => _mm_and_si128(q_lo, mask3),
                            1 => _mm_and_si128(_mm_srli_epi16(q_lo, 2), mask3),
                            2 => _mm_and_si128(_mm_srli_epi16(q_lo, 4), mask3),
                            _ => _mm_and_si128(_mm_srli_epi16(q_lo, 6), mask3),
                        };
                        let sc0 = scales[is];
                        is += 1;
                        let dl0 = _mm256_set1_ps(d * (sc0 & 0x0F) as f32);
                        let ml0 = _mm256_set1_ps(dmin * (sc0 >> 4) as f32);
                        let xp0 = xb.add(y_off);
                        let sum_x0 = _mm256_add_ps(_mm256_loadu_ps(xp0), _mm256_loadu_ps(xp0.add(8)));
                        acc = _mm256_fmadd_ps(
                            dl0,
                            dot_u8x16_f32_avx2(q0, xp0),
                            _mm256_fnmadd_ps(ml0, sum_x0, acc),
                        );
                        y_off += 16;

                        let q1 = match j {
                            0 => _mm_and_si128(q_hi, mask3),
                            1 => _mm_and_si128(_mm_srli_epi16(q_hi, 2), mask3),
                            2 => _mm_and_si128(_mm_srli_epi16(q_hi, 4), mask3),
                            _ => _mm_and_si128(_mm_srli_epi16(q_hi, 6), mask3),
                        };
                        let sc1 = scales[is];
                        is += 1;
                        let dl1 = _mm256_set1_ps(d * (sc1 & 0x0F) as f32);
                        let ml1 = _mm256_set1_ps(dmin * (sc1 >> 4) as f32);
                        let xp1 = xb.add(y_off);
                        let sum_x1 = _mm256_add_ps(_mm256_loadu_ps(xp1), _mm256_loadu_ps(xp1.add(8)));
                        acc = _mm256_fmadd_ps(
                            dl1,
                            dot_u8x16_f32_avx2(q1, xp1),
                            _mm256_fnmadd_ps(ml1, sum_x1, acc),
                        );
                        y_off += 16;
                    }
                }
            }
            hsum256_ps(acc)
        }
        QuantFormat::Q3K => {
            let mask3 = _mm_set1_epi8(3);
            let v4 = _mm_set1_epi8(4);
            let mut acc = _mm256_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<110>().0.iter().enumerate() {
                let hm_lo = _mm_loadu_si128(blk.as_ptr() as *const __m128i);
                let hm_hi = _mm_loadu_si128(blk.as_ptr().add(16) as *const __m128i);
                let qs = blk.as_ptr().add(32);
                let scales = &blk[96..108];
                let d = f16_to_f32(read_u16_le(blk, 108));
                let a0 = read_u32_le(scales, 0);
                let a1 = read_u32_le(scales, 4);
                let tmp = read_u32_le(scales, 8);
                let mut sc_bytes = [0u8; 16];
                sc_bytes[0..4].copy_from_slice(
                    &((a0 & 0x0f0f_0f0f) | ((tmp & 0x0303_0303) << 4)).to_le_bytes(),
                );
                sc_bytes[4..8].copy_from_slice(
                    &((a1 & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4)).to_le_bytes(),
                );
                sc_bytes[8..12].copy_from_slice(
                    &(((a0 >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4)).to_le_bytes(),
                );
                sc_bytes[12..16].copy_from_slice(
                    &(((a1 >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4)).to_le_bytes(),
                );
                let xb = x_ptr.add(b * 256);
                let mut is = 0usize;
                let mut y_off = 0usize;
                let mut m = 1u8;
                for n in 0..2 {
                    let q_lo = _mm_loadu_si128(qs.add(n * 32) as *const __m128i);
                    let q_hi = _mm_loadu_si128(qs.add(n * 32 + 16) as *const __m128i);
                    for j in 0..4 {
                        let m_vec = _mm_set1_epi8(m as i8);
                        let sub0 = _mm_andnot_si128(
                            _mm_cmpeq_epi8(_mm_and_si128(hm_lo, m_vec), m_vec),
                            v4,
                        );
                        let q0_u = match j {
                            0 => _mm_and_si128(q_lo, mask3),
                            1 => _mm_and_si128(_mm_srli_epi16(q_lo, 2), mask3),
                            2 => _mm_and_si128(_mm_srli_epi16(q_lo, 4), mask3),
                            _ => _mm_and_si128(_mm_srli_epi16(q_lo, 6), mask3),
                        };
                        let q0_i8 = _mm_sub_epi8(q0_u, sub0);
                        let dl0 = _mm256_set1_ps(d * (sc_bytes[is] as i32 - 32) as f32);
                        is += 1;
                        acc = _mm256_fmadd_ps(dl0, dot_i8x16_f32_avx2(q0_i8, xb.add(y_off)), acc);
                        y_off += 16;

                        let sub1 = _mm_andnot_si128(
                            _mm_cmpeq_epi8(_mm_and_si128(hm_hi, m_vec), m_vec),
                            v4,
                        );
                        let q1_u = match j {
                            0 => _mm_and_si128(q_hi, mask3),
                            1 => _mm_and_si128(_mm_srli_epi16(q_hi, 2), mask3),
                            2 => _mm_and_si128(_mm_srli_epi16(q_hi, 4), mask3),
                            _ => _mm_and_si128(_mm_srli_epi16(q_hi, 6), mask3),
                        };
                        let q1_i8 = _mm_sub_epi8(q1_u, sub1);
                        let dl1 = _mm256_set1_ps(d * (sc_bytes[is] as i32 - 32) as f32);
                        is += 1;
                        acc = _mm256_fmadd_ps(dl1, dot_i8x16_f32_avx2(q1_i8, xb.add(y_off)), acc);
                        y_off += 16;

                        m = m.wrapping_shl(1);
                    }
                }
            }
            hsum256_ps(acc)
        }
        _ => dot_raw_row_scalar(row_bytes, x, quant),
    }
}

/// Hand-unrolled 4-row-blocked AVX2 + FMA dense GEMV (`F32`, `F16`, `BF16`, `FP8E4M3`).
///
/// # Safety
/// Caller must verify `avx2` and `fma` via [`crate::detect_cpu_features`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_dense_strip_avx2(
    weights: &[u8],
    x: &[f32],
    y_out: &mut [f32],
    cols: usize,
    quant: QuantFormat,
) {
    use std::arch::x86_64::*;
    let rows = y_out.len();
    let row_bytes = cols * quant.raw_block_bytes();
    let x_ptr = x.as_ptr();

    match quant {
        QuantFormat::F32 => {
            let mut r = 0usize;
            while r + 4 <= rows {
                let w0 = weights.as_ptr().add(r * row_bytes) as *const f32;
                let w1 = weights.as_ptr().add((r + 1) * row_bytes) as *const f32;
                let w2 = weights.as_ptr().add((r + 2) * row_bytes) as *const f32;
                let w3 = weights.as_ptr().add((r + 3) * row_bytes) as *const f32;
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c + 8 <= cols {
                    let xv = _mm256_loadu_ps(x_ptr.add(c));
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(c)), xv, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(c)), xv, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2.add(c)), xv, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3.add(c)), xv, a3);
                    c += 8;
                }
                let mut s0 = hsum256_ps(a0);
                let mut s1 = hsum256_ps(a1);
                let mut s2 = hsum256_ps(a2);
                let mut s3 = hsum256_ps(a3);
                while c < cols {
                    let xv = *x_ptr.add(c);
                    s0 += *w0.add(c) * xv;
                    s1 += *w1.add(c) * xv;
                    s2 += *w2.add(c) * xv;
                    s3 += *w3.add(c) * xv;
                    c += 1;
                }
                y_out[r] = s0;
                y_out[r + 1] = s1;
                y_out[r + 2] = s2;
                y_out[r + 3] = s3;
                r += 4;
            }
            while r < rows {
                y_out[r] = dot_dense_avx2(&weights[r * row_bytes..(r + 1) * row_bytes], x, quant);
                r += 1;
            }
        }
        QuantFormat::F16 if std::arch::is_x86_feature_detected!("f16c") => {
            gemv_dense_f16_strip_avx2_f16c(weights, x, y_out, cols);
        }
        QuantFormat::BF16 => {
            let mut r = 0usize;
            while r + 4 <= rows {
                let w0 = weights.as_ptr().add(r * row_bytes) as *const u16;
                let w1 = weights.as_ptr().add((r + 1) * row_bytes) as *const u16;
                let w2 = weights.as_ptr().add((r + 2) * row_bytes) as *const u16;
                let w3 = weights.as_ptr().add((r + 3) * row_bytes) as *const u16;
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c + 8 <= cols {
                    let xv = _mm256_loadu_ps(x_ptr.add(c));
                    let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(w0.add(c) as *const __m128i)),
                        16,
                    ));
                    let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(w1.add(c) as *const __m128i)),
                        16,
                    ));
                    let f2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(w2.add(c) as *const __m128i)),
                        16,
                    ));
                    let f3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(w3.add(c) as *const __m128i)),
                        16,
                    ));
                    a0 = _mm256_fmadd_ps(f0, xv, a0);
                    a1 = _mm256_fmadd_ps(f1, xv, a1);
                    a2 = _mm256_fmadd_ps(f2, xv, a2);
                    a3 = _mm256_fmadd_ps(f3, xv, a3);
                    c += 8;
                }
                let mut s0 = hsum256_ps(a0);
                let mut s1 = hsum256_ps(a1);
                let mut s2 = hsum256_ps(a2);
                let mut s3 = hsum256_ps(a3);
                while c < cols {
                    let xv = *x_ptr.add(c);
                    s0 += bf16_to_f32(*w0.add(c)) * xv;
                    s1 += bf16_to_f32(*w1.add(c)) * xv;
                    s2 += bf16_to_f32(*w2.add(c)) * xv;
                    s3 += bf16_to_f32(*w3.add(c)) * xv;
                    c += 1;
                }
                y_out[r] = s0;
                y_out[r + 1] = s1;
                y_out[r + 2] = s2;
                y_out[r + 3] = s3;
                r += 4;
            }
            while r < rows {
                y_out[r] = dot_dense_avx2(&weights[r * row_bytes..(r + 1) * row_bytes], x, quant);
                r += 1;
            }
        }
        _ => {
            for (r, y_slot) in y_out.iter_mut().enumerate().take(rows) {
                *y_slot = dot_dense_avx2(&weights[r * row_bytes..(r + 1) * row_bytes], x, quant);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_dense_f16_avx2_f16c_m<const M: usize>(
    weights: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let row_bytes = cols * 2;
    for r in 0..rows {
        let w_ptr = weights.as_ptr().add(r * row_bytes) as *const u16;
        if r + 1 < rows {
            _mm_prefetch(weights.as_ptr().add((r + 1) * row_bytes) as *const i8, _MM_HINT_T0);
        }
        let mut acc = [_mm256_setzero_ps(); M];
        let mut c = 0usize;
        while c + 16 <= cols {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(c) as *const __m128i));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(c + 8) as *const __m128i));
            for m in 0..M {
                acc[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[m].add(c)), acc[m]);
                acc[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[m].add(c + 8)), acc[m]);
            }
            c += 16;
        }
        while c + 8 <= cols {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(c) as *const __m128i));
            for m in 0..M {
                acc[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[m].add(c)), acc[m]);
            }
            c += 8;
        }
        let mut sums = [0.0f32; M];
        for m in 0..M {
            sums[m] = hsum256_ps(acc[m]);
        }
        while c < cols {
            let w = f16_to_f32(*w_ptr.add(c));
            for m in 0..M {
                sums[m] += w * *x_ptrs[m].add(c);
            }
            c += 1;
        }
        for m in 0..M {
            *y_ptrs[m].add(r) = sums[m];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_dense_strip_avx2_ptrs<const M: usize>(
    weights: &[u8],
    x_ptrs: [*const f32; M],
    y_ptrs: [*mut f32; M],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
) {
    use std::arch::x86_64::*;
    let row_bytes = cols * quant.raw_block_bytes();
    match quant {
        QuantFormat::F32 => {
            for r in 0..rows {
                let w_ptr = weights.as_ptr().add(r * row_bytes) as *const f32;
                let mut acc = [_mm256_setzero_ps(); M];
                let mut c = 0usize;
                while c + 16 <= cols {
                    let w0 = _mm256_loadu_ps(w_ptr.add(c));
                    let w1 = _mm256_loadu_ps(w_ptr.add(c + 8));
                    for m in 0..M {
                        acc[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[m].add(c)), acc[m]);
                        acc[m] =
                            _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[m].add(c + 8)), acc[m]);
                    }
                    c += 16;
                }
                while c + 8 <= cols {
                    let w0 = _mm256_loadu_ps(w_ptr.add(c));
                    for m in 0..M {
                        acc[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[m].add(c)), acc[m]);
                    }
                    c += 8;
                }
                let mut sums = [0.0f32; M];
                for m in 0..M {
                    sums[m] = hsum256_ps(acc[m]);
                }
                while c < cols {
                    let w = *w_ptr.add(c);
                    for m in 0..M {
                        sums[m] += w * *x_ptrs[m].add(c);
                    }
                    c += 1;
                }
                for m in 0..M {
                    *y_ptrs[m].add(r) = sums[m];
                }
            }
        }
        QuantFormat::F16 => {
            if std::arch::is_x86_feature_detected!("f16c") {
                gemm_dense_f16_avx2_f16c_m::<M>(weights, x_ptrs, y_ptrs, rows, cols);
                return;
            }
            for r in 0..rows {
                let w_ptr = weights.as_ptr().add(r * row_bytes) as *const u16;
                let mut sums = [0.0f32; M];
                for c in 0..cols {
                    let w = f16_to_f32(*w_ptr.add(c));
                    for m in 0..M {
                        sums[m] += w * *x_ptrs[m].add(c);
                    }
                }
                for m in 0..M {
                    *y_ptrs[m].add(r) = sums[m];
                }
            }
        }
        QuantFormat::BF16 => {
            for r in 0..rows {
                let w_ptr = weights.as_ptr().add(r * row_bytes) as *const u16;
                let mut acc = [_mm256_setzero_ps(); M];
                let mut c = 0usize;
                while c + 16 <= cols {
                    let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(c) as *const __m128i)),
                        16,
                    ));
                    let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(c + 8) as *const __m128i)),
                        16,
                    ));
                    for m in 0..M {
                        acc[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[m].add(c)), acc[m]);
                        acc[m] =
                            _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[m].add(c + 8)), acc[m]);
                    }
                    c += 16;
                }
                while c + 8 <= cols {
                    let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(c) as *const __m128i)),
                        16,
                    ));
                    for m in 0..M {
                        acc[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[m].add(c)), acc[m]);
                    }
                    c += 8;
                }
                let mut sums = [0.0f32; M];
                for m in 0..M {
                    sums[m] = hsum256_ps(acc[m]);
                }
                while c < cols {
                    let w = bf16_to_f32(*w_ptr.add(c));
                    for m in 0..M {
                        sums[m] += w * *x_ptrs[m].add(c);
                    }
                    c += 1;
                }
                for m in 0..M {
                    *y_ptrs[m].add(r) = sums[m];
                }
            }
        }
        QuantFormat::FP8E4M3 => {
            let lut_ptr = FP8_E4M3_TO_F32_LUT.as_ptr();
            for r in 0..rows {
                let w_ptr = weights.as_ptr().add(r * row_bytes);
                let mut acc = [_mm256_setzero_ps(); M];
                let mut c = 0usize;
                while c + 8 <= cols {
                    let idx =
                        _mm256_cvtepu8_epi32(_mm_loadl_epi64(w_ptr.add(c) as *const __m128i));
                    let w0 = _mm256_i32gather_ps(lut_ptr, idx, 4);
                    for m in 0..M {
                        acc[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[m].add(c)), acc[m]);
                    }
                    c += 8;
                }
                let mut sums = [0.0f32; M];
                for m in 0..M {
                    sums[m] = hsum256_ps(acc[m]);
                }
                while c < cols {
                    let w = FP8_E4M3_TO_F32_LUT[*w_ptr.add(c) as usize];
                    for m in 0..M {
                        sums[m] += w * *x_ptrs[m].add(c);
                    }
                    c += 1;
                }
                for m in 0..M {
                    *y_ptrs[m].add(r) = sums[m];
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Batched AVX2 + FMA dense GEMM (`F32`, `F16`, `BF16`, `FP8E4M3`) reading each weight row ONCE
/// across `M = 2..4` tokens simultaneously (arbitrary `M >= 1` tiled into `4/3/2/1`).
///
/// # Safety
/// Caller must verify `avx2` and `fma` via [`crate::detect_cpu_features`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_dense_strip_batch_avx2(
    weights: &[u8],
    xs: &[&[f32]],
    ys: &mut [&mut [f32]],
    cols: usize,
    quant: QuantFormat,
) {
    assert_eq!(xs.len(), ys.len());
    let total_m = xs.len();
    if total_m == 0 {
        return;
    }
    let rows = ys[0].len();
    let mut off = 0usize;
    while off < total_m {
        let rem = total_m - off;
        if rem >= 4 {
            let xp = [
                xs[off].as_ptr(),
                xs[off + 1].as_ptr(),
                xs[off + 2].as_ptr(),
                xs[off + 3].as_ptr(),
            ];
            let yp = [
                ys[off].as_mut_ptr(),
                ys[off + 1].as_mut_ptr(),
                ys[off + 2].as_mut_ptr(),
                ys[off + 3].as_mut_ptr(),
            ];
            gemm_dense_strip_avx2_ptrs::<4>(weights, xp, yp, rows, cols, quant);
            off += 4;
        } else if rem == 3 {
            let xp = [xs[off].as_ptr(), xs[off + 1].as_ptr(), xs[off + 2].as_ptr()];
            let yp = [
                ys[off].as_mut_ptr(),
                ys[off + 1].as_mut_ptr(),
                ys[off + 2].as_mut_ptr(),
            ];
            gemm_dense_strip_avx2_ptrs::<3>(weights, xp, yp, rows, cols, quant);
            off += 3;
        } else if rem == 2 {
            let xp = [xs[off].as_ptr(), xs[off + 1].as_ptr()];
            let yp = [ys[off].as_mut_ptr(), ys[off + 1].as_mut_ptr()];
            gemm_dense_strip_avx2_ptrs::<2>(weights, xp, yp, rows, cols, quant);
            off += 2;
        } else {
            gemv_dense_strip_avx2(weights, xs[off], ys[off], cols, quant);
            off += 1;
        }
    }
}

/// Top-level multi-threaded or single-threaded AVX2 + FMA batched GEMM (`Y[m] = W * X[m]` for
/// `m = 0..M`) covering ALL 18 `QuantFormat` types on `OfloTile128` and dense/raw layouts for
/// non-AVX-512 LAN cluster peers (with automatic portable scalar fallback on non-AVX2 CPUs).
#[allow(clippy::too_many_arguments)]
pub fn gemm_matrix_avx2(
    pool: Option<&SpinPool>,
    weights: &[u8],
    xs: &[&[f32]],
    ys: &mut [&mut [f32]],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
) {
    assert_eq!(xs.len(), ys.len());
    let batch_m = xs.len();
    if batch_m == 0 || rows == 0 || cols == 0 {
        return;
    }
    for m in 0..batch_m {
        assert_eq!(xs[m].len(), cols);
        assert_eq!(ys[m].len(), rows);
    }

    let has_avx2 = detect_cpu_features().tier >= SimdTier::Avx2Fma;
    let y_addrs: Vec<usize> = ys.iter_mut().map(|y| y.as_mut_ptr() as usize).collect();

    if quant.supports_tile128() && layout == WeightLayout::Tile128SoA {
        let num_row_tiles = rows.div_ceil(OFLO_TILE_ROWS);
        let k_tiles = cols / (quant.tile128_k() as usize);
        let tile_row_bytes = k_tiles * (quant.tile128_bytes() as usize);

        let run_tile_range = |t_start: usize, t_end: usize| {
            let mut y_slices: Vec<&mut [f32]> = Vec::with_capacity(batch_m);
            for tr in t_start..t_end {
                let row0 = tr * OFLO_TILE_ROWS;
                let valid_rows = (rows - row0).min(OFLO_TILE_ROWS);
                let tile_slice = &weights[tr * tile_row_bytes..(tr + 1) * tile_row_bytes];
                y_slices.clear();
                for &addr in &y_addrs {
                    let s = unsafe {
                        std::slice::from_raw_parts_mut((addr as *mut f32).add(row0), valid_rows)
                    };
                    y_slices.push(s);
                }
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    unsafe {
                        gemm_tile128_strip_batch_avx2(tile_slice, xs, &mut y_slices, cols, quant);
                    }
                    continue;
                }
                gemm_tile128_strip_batch_scalar(tile_slice, xs, &mut y_slices, cols, quant);
            }
        };

        if let Some(p) = pool {
            if num_row_tiles >= 2 && p.num_threads() > 1 {
                p.parallel_for(num_row_tiles, run_tile_range);
                return;
            }
        }
        run_tile_range(0, num_row_tiles);
    } else {
        let row_bytes = (cols / (quant.block_elems() as usize)) * quant.raw_block_bytes();
        let run_row_range = |r_start: usize, r_end: usize| {
            let sub_rows = r_end - r_start;
            let w_slice = &weights[r_start * row_bytes..r_end * row_bytes];
            #[cfg(target_arch = "x86_64")]
            if quant.is_dense() && has_avx2 {
                let mut y_slices: Vec<&mut [f32]> = y_addrs
                    .iter()
                    .map(|&addr| unsafe {
                        std::slice::from_raw_parts_mut((addr as *mut f32).add(r_start), sub_rows)
                    })
                    .collect();
                unsafe {
                    gemm_dense_strip_batch_avx2(w_slice, xs, &mut y_slices, cols, quant);
                }
                return;
            }
            let is_legacy_quant = matches!(
                quant,
                QuantFormat::Q4_0
                    | QuantFormat::Q4_1
                    | QuantFormat::Q5_0
                    | QuantFormat::Q5_1
                    | QuantFormat::Q2K
                    | QuantFormat::Q3K
            );
            for (local, row) in (r_start..r_end).enumerate() {
                let rbytes = &weights[row * row_bytes..(row + 1) * row_bytes];
                for m in 0..batch_m {
                    #[cfg(target_arch = "x86_64")]
                    let val = if is_legacy_quant && has_avx2 {
                        unsafe { dot_legacy_quant_avx2(rbytes, xs[m], quant) }
                    } else {
                        dot_raw_row_scalar(rbytes, xs[m], quant)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let val = dot_raw_row_scalar(rbytes, xs[m], quant);
                    unsafe {
                        *((y_addrs[m] as *mut f32).add(r_start + local)) = val;
                    }
                }
            }
        };

        if let Some(p) = pool {
            if rows >= 32 && p.num_threads() > 1 {
                p.parallel_for(rows, run_row_range);
                return;
            }
        }
        run_row_range(0, rows);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{f32_to_bf16, f32_to_f16, repack_raw_gguf_to_tile128};
    use std::time::Instant;

    fn make_test_raw_matrix(rows: usize, cols: usize, quant: QuantFormat) -> Vec<u8> {
        let blocks_per_row = cols / (quant.block_elems() as usize);
        let bbytes = quant.raw_block_bytes();
        let mut out = vec![0u8; rows * blocks_per_row * bbytes];

        let mut rng: u64 =
            0xD1B5_4A32_D192_ED03 ^ (quant as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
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
                        blk[0] = 120 + (next_u8() & 7);
                        for byte in &mut blk[1..17] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::NVFP4 => {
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
    fn avx2_all_18_quants_gemv_and_batched_m2_m3_m4_m5_parity_within_1e4() {
        let rows = 37usize; // Non-multiple of 32 to verify tail row handling across M=1..5
        let cols = 512usize;
        let xs_owned: Vec<Vec<f32>> = (0..5)
            .map(|m| {
                (0..cols)
                    .map(|i| (((i + m * 17) as f32) * 0.041).sin() * 0.5)
                    .collect()
            })
            .collect();

        for &quant in QuantFormat::ALL {
            let raw = make_test_raw_matrix(rows, cols, quant);
            let row_bytes = (cols / (quant.block_elems() as usize)) * quant.raw_block_bytes();

            // Exact FP32 scalar reference per token
            let mut refs = vec![vec![0.0f32; rows]; 5];
            for m in 0..5 {
                for r in 0..rows {
                    refs[m][r] = dot_raw_row_scalar(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &xs_owned[m],
                        quant,
                    );
                    assert!(refs[m][r].is_finite());
                }
            }

            let (weights, layout) = if !quant.supports_tile128() {
                (raw, WeightLayout::RawGguf)
            } else {
                (
                    repack_raw_gguf_to_tile128(&raw, rows, cols, quant),
                    WeightLayout::Tile128SoA,
                )
            };

            // Verify M = 1, 2, 3, 4, 5 via gemm_matrix_avx2 (covering M=1 GEMV, M=2..4 microkernels, and 4+1 tail!)
            for batch_m in 1..=5 {
                let x_refs: Vec<&[f32]> = xs_owned[..batch_m].iter().map(|v| v.as_slice()).collect();
                let mut y_vecs: Vec<Vec<f32>> = (0..batch_m).map(|_| vec![0.0f32; rows]).collect();
                let mut y_refs: Vec<&mut [f32]> =
                    y_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();

                gemm_matrix_avx2(None, &weights, &x_refs, &mut y_refs, rows, cols, quant, layout);

                for m in 0..batch_m {
                    let max_err = refs[m]
                        .iter()
                        .zip(y_vecs[m].iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err <= 1e-4,
                        "AVX2 {quant:?} M={batch_m} token {m} max_err={max_err:.3e} > 1e-4"
                    );
                }
            }
        }
    }

    #[test]
    fn avx2_gemv_vs_batched_m4_speedup_benchmark() {
        if !detect_cpu_features().has_avx2_fma() {
            return;
        }
        let pool = SpinPool::global();
        let (rows, cols, samples) = if cfg!(debug_assertions) {
            (256usize, 512usize, 3usize)
        } else {
            (2048usize, 2048usize, 11usize)
        };
        let xs_owned: Vec<Vec<f32>> = (0..4)
            .map(|m| {
                (0..cols)
                    .map(|i| (((i + m * 23) as f32) * 0.019).cos() * 0.5)
                    .collect()
            })
            .collect();

        for &quant in &[
            QuantFormat::Q4K,
            QuantFormat::Q6K,
            QuantFormat::IQ4XS,
            QuantFormat::IQ3S,
            QuantFormat::IQ2XXS,
            QuantFormat::Q8_0,
            QuantFormat::F16,
            QuantFormat::BF16,
        ] {
            let raw = make_test_raw_matrix(rows, cols, quant);
            let (weights, layout) = if quant.is_dense() {
                (raw, WeightLayout::RawGguf)
            } else {
                (
                    repack_raw_gguf_to_tile128(&raw, rows, cols, quant),
                    WeightLayout::Tile128SoA,
                )
            };

            // Warmup & median-of-N M=1 GEMV (filters OS scheduler preemption jitter)
            let mut y1 = vec![0.0f32; rows];
            for _ in 0..2 {
                let x1 = [xs_owned[0].as_slice()];
                let mut y1_ref = [y1.as_mut_slice()];
                gemm_matrix_avx2(Some(pool), &weights, &x1, &mut y1_ref, rows, cols, quant, layout);
            }
            let mut dts1 = Vec::with_capacity(samples);
            for _ in 0..samples {
                let t = Instant::now();
                let x1 = [xs_owned[0].as_slice()];
                let mut y1_ref = [y1.as_mut_slice()];
                gemm_matrix_avx2(Some(pool), &weights, &x1, &mut y1_ref, rows, cols, quant, layout);
                dts1.push(t.elapsed().as_secs_f64().max(1e-9));
            }
            dts1.sort_by(|a, b| a.total_cmp(b));
            let med1 = dts1[samples / 2];
            let gbps_m1 = (weights.len() as f64) / med1 / 1e9;

            // Warmup & median-of-N M=4 batched GEMM (4 tokens sharing 1 weight read!)
            let mut y4: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0f32; rows]).collect();
            let x4: Vec<&[f32]> = xs_owned.iter().map(|v| v.as_slice()).collect();
            for _ in 0..2 {
                let mut y4_ref: Vec<&mut [f32]> =
                    y4.iter_mut().map(|v| v.as_mut_slice()).collect();
                gemm_matrix_avx2(Some(pool), &weights, &x4, &mut y4_ref, rows, cols, quant, layout);
            }
            let mut dts4 = Vec::with_capacity(samples);
            for _ in 0..samples {
                let t = Instant::now();
                let mut y4_ref: Vec<&mut [f32]> =
                    y4.iter_mut().map(|v| v.as_mut_slice()).collect();
                gemm_matrix_avx2(Some(pool), &weights, &x4, &mut y4_ref, rows, cols, quant, layout);
                dts4.push(t.elapsed().as_secs_f64().max(1e-9));
            }
            dts4.sort_by(|a, b| a.total_cmp(b));
            let med4 = dts4[samples / 2];
            let eff_gbps_m4 = ((weights.len() * 4) as f64) / med4 / 1e9;
            let speedup = eff_gbps_m4 / gbps_m1.max(1e-9);
            println!(
                "[oflo-cpu::avx2] {quant:?} [{rows}x{cols}]: M=1={gbps_m1:.2} GB/s | M=4 eff={eff_gbps_m4:.2} GB/s ({speedup:.2}x per-byte reuse)"
            );
            assert!(y4[0].iter().all(|v| v.is_finite()));
        }
    }
}
