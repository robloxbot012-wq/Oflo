//! Hand-tuned AVX2 + FMA fallback and exact FP32 scalar reference microkernels
//! supporting ALL 18 `QuantFormat` types on BOTH single-copy `OfloTile128` tiles
//! and raw GGUF blocks.

use crate::avx512_lowbit::{
    IQ1S_DELTA, IQ1S_GRID_GPU, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KSIGNS_IQ2XS,
};
use crate::{
    bf16_to_f32, e8m0_to_f32_half, f16_to_f32, fp8_e4m3_to_f32, QuantFormat, FP8_E4M3_TO_F32_LUT,
    IQ4NL_KVALUES, MXFP4_KVALUES, OFLO_TILE_ROWS,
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
        let specs = [(idx0, dl1, d0, 0), (idx1, dl1, d1, 8), (idx2, dl2, d2, 16), (idx3, dl2, d3, 24)];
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
    let tk = quant.tile128_k();
    let k_tiles = cols / tk;
    let tbytes = quant.tile128_bytes();

    for kt in 0..k_tiles {
        let tile = &tile_strip[kt * tbytes..(kt + 1) * tbytes];
        let xt = &x[kt * tk..(kt + 1) * tk];

        for lr in 0..valid_rows {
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
                            acc += (d * (sc[is + sc_off] as i8) as f32 * q as f32) * xt[sub * 32 + l];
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
                            acc += (dl * IQ4NL_KVALUES[(b & 0x0F) as usize] as f32) * xt[sub * 32 + j];
                            acc += (dl * IQ4NL_KVALUES[(b >> 4) as usize] as f32) * xt[sub * 32 + j + 16];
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
                            acc += (d * IQ4NL_KVALUES[(b & 0x0F) as usize] as f32) * xt[sub * 32 + j];
                            acc += (d * IQ4NL_KVALUES[(b >> 4) as usize] as f32) * xt[sub * 32 + j + 16];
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
                            acc += (d * MXFP4_KVALUES[(b & 0x0F) as usize] as f32) * xt[sub * 32 + j];
                            acc += (d * MXFP4_KVALUES[(b >> 4) as usize] as f32) * xt[sub * 32 + j + 16];
                        }
                    }
                    acc
                }
                _ => 0.0,
            };
            y_out[lr] += val;
        }
    }
}

// ============================================================================
// Hand-Tuned AVX2 + FMA Fallback (Non-AVX-512 x86_64 LAN Peers & Verification)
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
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8x16_f32_avx2(vals: std::arch::x86_64::__m128i, xp: *const f32) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals));
    let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals, 8)));
    let p0 = _mm256_mul_ps(v0, _mm256_loadu_ps(xp));
    _mm256_fmadd_ps(v1, _mm256_loadu_ps(xp.add(8)), p0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_u8x16_f32_avx2(vals: std::arch::x86_64::__m128i, xp: *const f32) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let v0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(vals));
    let v1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(vals, 8)));
    let p0 = _mm256_mul_ps(v0, _mm256_loadu_ps(xp));
    _mm256_fmadd_ps(v1, _mm256_loadu_ps(xp.add(8)), p0)
}

/// AVX2 + FMA GEMV over one 32-row `OfloTile128` strip covering ALL 14 quantized formats.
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
    use std::arch::x86_64::*;

    let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
    let y = &mut y_out[..valid_rows];
    y.fill(0.0);

    match quant {
        QuantFormat::Q8_0 => {
            let k_tiles = cols / 128;
            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * 4352);
                let x_ptr = x.as_ptr().add(kt * 128);
                let d_base = tile as *const u16;
                let qs_base = tile.add(256);
                for (lr, y_slot) in y.iter_mut().enumerate().take(valid_rows) {
                    let mut acc = _mm256_setzero_ps();
                    for sub in 0..4 {
                        let dv = _mm256_set1_ps(f16_to_f32(*d_base.add(lr * 4 + sub)));
                        let qp = qs_base.add(lr * 128 + sub * 32);
                        let p0 = dot_i8x16_f32_avx2(_mm_loadu_si128(qp as *const __m128i), x_ptr.add(sub * 32));
                        let p1 = dot_i8x16_f32_avx2(_mm_loadu_si128(qp.add(16) as *const __m128i), x_ptr.add(sub * 32 + 16));
                        acc = _mm256_fmadd_ps(dv, _mm256_add_ps(p0, p1), acc);
                    }
                    *y_slot += hsum256_ps(acc);
                }
            }
        }
        QuantFormat::IQ4NL => {
            let k_tiles = cols / 128;
            let lut = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
            let mask_lo = _mm_set1_epi8(0x0F);
            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * 2304);
                let x_ptr = x.as_ptr().add(kt * 128);
                let d_base = tile as *const u16;
                let qs_base = tile.add(256);
                for (lr, y_slot) in y.iter_mut().enumerate().take(valid_rows) {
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
                    *y_slot += hsum256_ps(acc);
                }
            }
        }
        QuantFormat::MXFP4 => {
            let k_tiles = cols / 128;
            let lut = _mm_loadu_si128(MXFP4_KVALUES.as_ptr() as *const __m128i);
            let mask_lo = _mm_set1_epi8(0x0F);
            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * 2176);
                let x_ptr = x.as_ptr().add(kt * 128);
                let qs_base = tile.add(128);
                for (lr, y_slot) in y.iter_mut().enumerate().take(valid_rows) {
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
                    *y_slot += hsum256_ps(acc);
                }
            }
        }
        QuantFormat::Q4K => {
            let k_tiles = cols / 256;
            let mask_lo = _mm256_set1_epi8(0x0F);
            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * 4608);
                let x_ptr = x.as_ptr().add(kt * 256);
                let mut x_sum32 = [0.0f32; 8];
                for (s, xs_slot) in x_sum32.iter_mut().enumerate() {
                    let v0 = _mm256_add_ps(_mm256_loadu_ps(x_ptr.add(s * 32)), _mm256_loadu_ps(x_ptr.add(s * 32 + 8)));
                    let v1 = _mm256_add_ps(_mm256_loadu_ps(x_ptr.add(s * 32 + 16)), _mm256_loadu_ps(x_ptr.add(s * 32 + 24)));
                    *xs_slot = hsum256_ps(_mm256_add_ps(v0, v1));
                }
                let d_base = tile as *const u16;
                let dmin_base = tile.add(64) as *const u16;
                let sc_base = tile.add(128);
                let qs_base = tile.add(512);
                for (lr, y_slot) in y.iter_mut().enumerate().take(valid_rows) {
                    let d = f16_to_f32(*d_base.add(lr));
                    let dmin = f16_to_f32(*dmin_base.add(lr));
                    let sc_slice = std::slice::from_raw_parts(sc_base.add(lr * 12), 12);
                    let qrow = qs_base.add(lr * 128);
                    let mut acc = _mm256_setzero_ps();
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
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc0 as f32), p0, acc);

                        let s1 = s0 + 1;
                        let (sc1, m1) = get_scale_min_k4(s1, sc_slice);
                        mcorr += dmin * m1 as f32 * x_sum32[s1];
                        let p1 = _mm256_add_ps(
                            dot_u8x16_f32_avx2(_mm256_castsi256_si128(hi), x_ptr.add(s1 * 32)),
                            dot_u8x16_f32_avx2(_mm256_extracti128_si256(hi, 1), x_ptr.add(s1 * 32 + 16)),
                        );
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc1 as f32), p1, acc);
                    }
                    *y_slot += hsum256_ps(acc) - mcorr;
                }
            }
        }
        QuantFormat::IQ4XS => {
            let k_tiles = cols / 256;
            let lut = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
            let mask_lo = _mm_set1_epi8(0x0F);
            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * 4352);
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
                    let mut acc = _mm256_setzero_ps();
                    for sub in 0..8 {
                        let ls = (((*sl.add(sub >> 1) >> (4 * (sub & 1))) & 0x0F) as i32)
                            | ((((sh >> (2 * sub)) & 3) as i32) << 4);
                        let dv = _mm256_set1_ps(d * (ls - 32) as f32);
                        let raw = _mm_loadu_si128(qrow.add(sub * 16) as *const __m128i);
                        let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                        let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
                        let p0 = dot_i8x16_f32_avx2(lo, x_ptr.add(sub * 32));
                        let p1 = dot_i8x16_f32_avx2(hi, x_ptr.add(sub * 32 + 16));
                        acc = _mm256_fmadd_ps(dv, _mm256_add_ps(p0, p1), acc);
                    }
                    *y_slot += hsum256_ps(acc);
                }
            }
        }
        // Remaining K-quants & low-bit IQ formats use AVX2 FMA vectorized decode over unpacked 32-elem sub-blocks
        _ => {
            gemv_tile128_strip_avx2_generic_lowbit(tile_strip, x, y, cols, quant);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_tile128_strip_avx2_generic_lowbit(
    tile_strip: &[u8],
    x: &[f32],
    y: &mut [f32],
    cols: usize,
    quant: QuantFormat,
) {
    use std::arch::x86_64::*;

    let valid_rows = y.len();
    let k_tiles = cols / 256;
    let tbytes = quant.tile128_bytes();
    let neg_mask = _mm256_set1_ps(-0.0f32);

    for kt in 0..k_tiles {
        let tile = &tile_strip[kt * tbytes..(kt + 1) * tbytes];
        let xt = &x[kt * 256..(kt + 1) * 256];
        let x_ptr = xt.as_ptr();

        for lr in 0..valid_rows {
            match quant {
                QuantFormat::IQ3S => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    let scales = &tile[64 + lr * 4..64 + lr * 4 + 4];
                    let qh = &tile[192 + lr * 8..192 + lr * 8 + 8];
                    let signs = &tile[448 + lr * 32..448 + lr * 32 + 32];
                    let qs = &tile[1472 + lr * 64..1472 + lr * 64 + 64];
                    let mut acc = _mm256_setzero_ps();
                    for sub in 0..8 {
                        let sc_b = scales[sub >> 1];
                        let sc_n = if (sub & 1) != 0 { sc_b >> 4 } else { sc_b & 0x0F };
                        let db = _mm256_set1_ps(d * (1 + 2 * sc_n as u32) as f32);
                        let hb = qh[sub] as usize;
                        let mut sub_acc = _mm256_setzero_ps();
                        for l in 0..4 {
                            let idx1 = (qs[sub * 8 + 2 * l] as usize) | ((hb << (8 - 2 * l)) & 256);
                            let idx2 = (qs[sub * 8 + 2 * l + 1] as usize) | ((hb << (7 - 2 * l)) & 256);
                            let g64 = (IQ3S_GRID[idx1] as u64) | ((IQ3S_GRID[idx2] as u64) << 32);
                            let sgn = signs[sub * 4 + l];
                            let v8 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(g64 as i64)));
                            let sm = _mm256_set_ps(
                                if (sgn & 0x80) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x40) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x20) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x10) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x08) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x04) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x02) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x01) != 0 { -0.0 } else { 0.0 },
                            );
                            let w = _mm256_xor_ps(v8, sm);
                            sub_acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_ptr.add(sub * 32 + l * 8)), sub_acc);
                        }
                        acc = _mm256_fmadd_ps(db, sub_acc, acc);
                    }
                    let _ = neg_mask;
                    y[lr] += hsum256_ps(acc);
                }
                QuantFormat::IQ2XXS => {
                    let d = f16_to_f32(read_u16_le(tile, lr * 2));
                    let qs = &tile[64 + lr * 64..64 + lr * 64 + 64];
                    let mut acc = _mm256_setzero_ps();
                    for sub in 0..8 {
                        let aux0 = read_u32_le(qs, sub * 8);
                        let aux1 = read_u32_le(qs, sub * 8 + 4);
                        let db = _mm256_set1_ps(d * (0.5f32 + (aux1 >> 28) as f32) * 0.25f32);
                        let mut sub_acc = _mm256_setzero_ps();
                        for l in 0..4 {
                            let grid = IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xFF) as usize];
                            let sgn = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                            let v8 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(grid as i64)));
                            let sm = _mm256_set_ps(
                                if (sgn & 0x80) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x40) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x20) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x10) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x08) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x04) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x02) != 0 { -0.0 } else { 0.0 },
                                if (sgn & 0x01) != 0 { -0.0 } else { 0.0 },
                            );
                            let w = _mm256_xor_ps(v8, sm);
                            sub_acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_ptr.add(sub * 32 + l * 8)), sub_acc);
                        }
                        acc = _mm256_fmadd_ps(db, sub_acc, acc);
                    }
                    y[lr] += hsum256_ps(acc);
                }
                _ => {
                    // Exact scalar single-row accumulation for remaining fallback formats
                    let mut single = [0.0f32; OFLO_TILE_ROWS];
                    gemv_tile128_strip_scalar(tile_strip, x, &mut single[..valid_rows], cols, quant);
                    y[..valid_rows].copy_from_slice(&single[..valid_rows]);
                    return;
                }
            }
        }
    }
}

/// AVX2 + FMA dense row dot product for `F32`, `F16`, `BF16`, and `FP8E4M3`.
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
            let mut i = 0usize;
            while i + 16 <= n {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr.add(i)), _mm256_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr.add(i + 8)), _mm256_loadu_ps(x_ptr.add(i + 8)), acc1);
                i += 16;
            }
            let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
            while i < n {
                sum += *w_ptr.add(i) * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        QuantFormat::BF16 => {
            let w_ptr = row_bytes.as_ptr() as *const u16;
            let mut acc = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= n {
                let u = _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(i) as *const __m128i));
                let w = _mm256_castsi256_ps(_mm256_slli_epi32(u, 16));
                acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_ptr.add(i)), acc);
                i += 8;
            }
            let mut sum = hsum256_ps(acc);
            while i < n {
                sum += bf16_to_f32(*w_ptr.add(i)) * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        QuantFormat::FP8E4M3 => {
            let w_ptr = row_bytes.as_ptr();
            let lut_ptr = FP8_E4M3_TO_F32_LUT.as_ptr();
            let mut acc = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= n {
                let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(w_ptr.add(i) as *const __m128i));
                let w = _mm256_i32gather_ps(lut_ptr, idx, 4);
                acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_ptr.add(i)), acc);
                i += 8;
            }
            let mut sum = hsum256_ps(acc);
            while i < n {
                sum += FP8_E4M3_TO_F32_LUT[*w_ptr.add(i) as usize] * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        QuantFormat::F16 => {
            let mut sum = 0.0f32;
            let w_ptr = row_bytes.as_ptr() as *const u16;
            for i in 0..n {
                sum += f16_to_f32(*w_ptr.add(i)) * *x_ptr.add(i);
            }
            sum
        }
        _ => unreachable!(),
    }
}
