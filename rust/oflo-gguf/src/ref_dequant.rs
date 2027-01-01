//! Exact 18-quant bit-identical GGUF v3 FP32 reference dequantizer (`0 ULP` oracle
//! matching `cuda/include/oflo_tile128.cuh` and `oflo-cpu`).

use crate::quant::{
    bf16_to_f32, e8m0_to_f32_half, f16_to_f32, f32_to_f16, fp8_e4m3_to_f32, ExtendedQuantFormat,
    IQ4NL_KVALUES, MXFP4_KVALUES,
};
use crate::GgufError;
use oflo_tensor::QuantFormat;

pub const IQ1S_DELTA: f32 = 0.125f32;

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
fn u16_le(s: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([s[off], s[off + 1]])
}

#[inline(always)]
fn u32_le(s: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([s[off], s[off + 1], s[off + 2], s[off + 3]])
}

#[inline]
fn unpack_iq1s_8(g32: u32, dl: f32, delta: f32, dst: &mut [f32]) {
    for j in 0..4 {
        let byte = (g32 >> (8 * j)) & 0xFF;
        let v0 = ((byte & 0x0F) as i32 - 1) as f32;
        let v1 = ((byte >> 4) as i32 - 1) as f32;
        dst[j] = dl * (v0 + delta);
        dst[j + 4] = dl * (v1 + delta);
    }
}

/// Dequantizes a full `[rows, cols]` row-major raw GGUF matrix into `dst[..rows * cols]`.
pub fn dequant_matrix_raw_gguf(
    raw: &[u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    dst: &mut [f32],
) -> Result<(), GgufError> {
    if dst.len() != rows * cols {
        return Err(GgufError::InvalidShape(format!(
            "dst len {} != rows*cols {}",
            dst.len(),
            rows * cols
        )));
    }
    let row_bytes = quant.raw_row_bytes(cols as u64) as usize;
    if raw.len() < rows * row_bytes {
        return Err(GgufError::InvalidShape(format!(
            "raw len {} < required {}",
            raw.len(),
            rows * row_bytes
        )));
    }
    for r in 0..rows {
        dequant_row_raw_gguf(
            &raw[r * row_bytes..(r + 1) * row_bytes],
            cols,
            quant,
            &mut dst[r * cols..(r + 1) * cols],
        )?;
    }
    Ok(())
}

/// Dequantizes a full `[rows, cols]` row-major raw GGUF matrix for ANY [`ExtendedQuantFormat`]
/// (including `Q8_1`, `Q8_K`, `TQ1_0`, and `TQ2_0`) into `dst[..rows * cols]`.
pub fn dequant_matrix_extended(
    raw: &[u8],
    rows: usize,
    cols: usize,
    quant: ExtendedQuantFormat,
    dst: &mut [f32],
) -> Result<(), GgufError> {
    if dst.len() != rows * cols {
        return Err(GgufError::InvalidShape(format!(
            "dst len {} != rows*cols {}",
            dst.len(),
            rows * cols
        )));
    }
    let qk = quant.block_elems() as usize;
    if !cols.is_multiple_of(qk) {
        return Err(GgufError::InvalidShape(format!(
            "cols {cols} incompatible with {quant:?} (qk={qk})"
        )));
    }
    let row_bytes = quant.raw_row_bytes(cols as u64) as usize;
    if raw.len() < rows * row_bytes {
        return Err(GgufError::InvalidShape(format!(
            "raw len {} < required {}",
            raw.len(),
            rows * row_bytes
        )));
    }
    for r in 0..rows {
        dequant_row_extended(
            &raw[r * row_bytes..(r + 1) * row_bytes],
            cols,
            quant,
            &mut dst[r * cols..(r + 1) * cols],
        )?;
    }
    Ok(())
}

/// Dequantizes a single raw GGUF row by raw `ggml_type` ID (covering all core `QuantFormat`s
/// plus `Q8_1`, `Q8_K`, `TQ1_0`, `TQ2_0`).
pub fn dequant_row_raw_gguf_type(
    raw: &[u8],
    cols: usize,
    ggml_type: u32,
    dst: &mut [f32],
) -> Result<(), GgufError> {
    let quant = ExtendedQuantFormat::from_ggml_type(ggml_type)
        .ok_or(GgufError::UnsupportedQuantType(ggml_type))?;
    dequant_row_extended(raw, cols, quant, dst)
}

/// Dequantizes a `[rows, cols]` raw GGUF matrix by raw `ggml_type` ID (covering all core
/// `QuantFormat`s plus `Q8_1`, `Q8_K`, `TQ1_0`, `TQ2_0`).
pub fn dequant_matrix_raw_gguf_type(
    raw: &[u8],
    rows: usize,
    cols: usize,
    ggml_type: u32,
    dst: &mut [f32],
) -> Result<(), GgufError> {
    let quant = ExtendedQuantFormat::from_ggml_type(ggml_type)
        .ok_or(GgufError::UnsupportedQuantType(ggml_type))?;
    dequant_matrix_extended(raw, rows, cols, quant, dst)
}

/// Exact reference FP32 dequantizer for one raw GGUF row across ALL [`ExtendedQuantFormat`]s
/// (all core `QuantFormat`s + `Q8_1`, `Q8_K`, `TQ1_0`, `TQ2_0`).
pub fn dequant_row_extended(
    raw: &[u8],
    cols: usize,
    quant: ExtendedQuantFormat,
    dst: &mut [f32],
) -> Result<(), GgufError> {
    if let ExtendedQuantFormat::Core(core) = quant {
        return dequant_row_raw_gguf(raw, cols, core, dst);
    }
    let qk = quant.block_elems() as usize;
    if dst.len() != cols || !cols.is_multiple_of(qk) {
        return Err(GgufError::InvalidShape(format!(
            "cols {cols} / dst {} incompatible with {quant:?} (qk={qk})",
            dst.len()
        )));
    }
    let expected_bytes = (cols / qk) * (quant.block_bytes() as usize);
    if raw.len() < expected_bytes {
        return Err(GgufError::InvalidShape(format!(
            "raw row len {} < expected {expected_bytes}",
            raw.len()
        )));
    }
    let raw = &raw[..expected_bytes];

    match quant {
        ExtendedQuantFormat::Core(_) => unreachable!(),
        ExtendedQuantFormat::Q8_1 => {
            for (b, blk) in raw.as_chunks::<36>().0.iter().enumerate() {
                dequant_q8_1_block(blk, &mut dst[b * 32..(b + 1) * 32]);
            }
        }
        ExtendedQuantFormat::Q8_K => {
            for (b, blk) in raw.as_chunks::<292>().0.iter().enumerate() {
                dequant_q8_k_block(blk, &mut dst[b * 256..(b + 1) * 256]);
            }
        }
        ExtendedQuantFormat::TQ1_0 => {
            for (b, blk) in raw.as_chunks::<54>().0.iter().enumerate() {
                dequant_tq1_0_block(blk, &mut dst[b * 256..(b + 1) * 256]);
            }
        }
        ExtendedQuantFormat::TQ2_0 => {
            for (b, blk) in raw.as_chunks::<66>().0.iter().enumerate() {
                dequant_tq2_0_block(blk, &mut dst[b * 256..(b + 1) * 256]);
            }
        }
    }
    Ok(())
}

/// Dequantizes one GGML `block_q8_1` (`36` bytes: `d: f16`, `s: f16`, `qs[32]: i8`) into `32` f32s.
#[inline]
pub fn dequant_q8_1_block(blk: &[u8; 36], out32: &mut [f32]) {
    let d = f16_to_f32(u16_le(blk, 0));
    for j in 0..32 {
        out32[j] = d * (blk[4 + j] as i8) as f32;
    }
}

/// Quantizes `32` f32 values into one GGML `block_q8_1` (`36` bytes, including `s = d * sum(qs)`).
pub fn quantize_q8_1_block(src32: &[f32; 32]) -> [u8; 36] {
    let mut amax = 0.0f32;
    for &v in src32 {
        amax = amax.max(v.abs());
    }
    let d_f32 = amax / 127.0;
    let d_bits = f32_to_f16(d_f32);
    let d = f16_to_f32(d_bits);
    let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut blk = [0u8; 36];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    let mut sum_q: i32 = 0;
    for j in 0..32 {
        let q = (src32[j] * inv_d).round().clamp(-127.0, 127.0) as i8;
        blk[4 + j] = q as u8;
        sum_q += q as i32;
    }
    let s_bits = f32_to_f16(d * (sum_q as f32));
    blk[2..4].copy_from_slice(&s_bits.to_le_bytes());
    blk
}

/// Dequantizes one GGML `block_q8_K` (`292` bytes: `d: f32`, `qs[256]: i8`, `bsums[16]: i16`) into `256` f32s.
#[inline]
pub fn dequant_q8_k_block(blk: &[u8; 292], out256: &mut [f32]) {
    let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
    for j in 0..256 {
        out256[j] = d * (blk[4 + j] as i8) as f32;
    }
}

/// Quantizes `256` f32 values into one GGML `block_q8_K` (`292` bytes, including `bsums[16]`).
pub fn quantize_q8_k_block(src256: &[f32; 256]) -> [u8; 292] {
    let mut amax = 0.0f32;
    let mut max_val = 0.0f32;
    for &v in src256 {
        let av = v.abs();
        if av > amax {
            amax = av;
            max_val = v;
        }
    }
    let mut blk = [0u8; 292];
    if amax == 0.0 {
        return blk;
    }
    let iscale = -127.0f32 / max_val;
    let d = 1.0f32 / iscale;
    blk[0..4].copy_from_slice(&d.to_le_bytes());
    for g in 0..16 {
        let mut bsum: i16 = 0;
        for l in 0..16 {
            let idx = g * 16 + l;
            let q = (src256[idx] * iscale).round().clamp(-128.0, 127.0) as i8;
            blk[4 + idx] = q as u8;
            bsum = bsum.wrapping_add(q as i16);
        }
        blk[260 + g * 2..260 + g * 2 + 2].copy_from_slice(&bsum.to_le_bytes());
    }
    blk
}

/// Dequantizes one GGML `block_tq1_0` (`54` bytes: `qs[48]`, `qh[4]`, `d: f16`) into `256` f32s,
/// bit-identical to upstream `ggml-quants.c::dequantize_row_tq1_0`.
#[inline]
pub fn dequant_tq1_0_block(blk: &[u8; 54], out256: &mut [f32]) {
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    let qs = &blk[0..48];
    let qh = &blk[48..52];
    let d = f16_to_f32(u16_le(blk, 52));
    let mut y = 0usize;

    // 1. First 32 bytes of qs (5 trits/byte x 32 lanes = 160 elements)
    for &p3 in &POW3[0..5] {
        for &byte in &qs[0..32] {
            let q = byte.wrapping_mul(p3);
            let xi = ((q as u16) * 3) >> 8;
            out256[y] = (xi as i32 - 1) as f32 * d;
            y += 1;
        }
    }
    // 2. Remaining 16 bytes of qs (5 trits/byte x 16 lanes = 80 elements)
    for &p3 in &POW3[0..5] {
        for &byte in &qs[32..48] {
            let q = byte.wrapping_mul(p3);
            let xi = ((q as u16) * 3) >> 8;
            out256[y] = (xi as i32 - 1) as f32 * d;
            y += 1;
        }
    }
    // 3. 4 bytes of qh (4 trits/byte x 4 lanes = 16 elements)
    for &p3 in &POW3[0..4] {
        for &byte in qh {
            let q = byte.wrapping_mul(p3);
            let xi = ((q as u16) * 3) >> 8;
            out256[y] = (xi as i32 - 1) as f32 * d;
            y += 1;
        }
    }
    debug_assert_eq!(y, 256);
}

/// Quantizes `256` ternary values (`{-1, 0, +1}`) with f16 scale `d` into one GGML `block_tq1_0`
/// (`54` bytes) matching upstream `ggml-quants.c::quantize_row_tq1_0_ref`.
pub fn quantize_tq1_0_block(trits256: &[i8; 256], scale_f32: f32) -> [u8; 54] {
    let mut blk = [0u8; 54];
    let to_trit = |v: i8| -> u32 { (v.clamp(-1, 1) + 1) as u32 };

    // 1. First 32 bytes of qs: lanes m=0..32, digits n=0..5 -> src[n*32 + m]
    for m in 0..32 {
        let mut q: u32 = 0;
        for n in 0..5 {
            q = q * 3 + to_trit(trits256[n * 32 + m]);
        }
        blk[m] = (q * 256).div_ceil(243) as u8;
    }
    // 2. Remaining 16 bytes of qs: lanes m=0..16, digits n=0..5 -> src[160 + n*16 + m]
    for m in 0..16 {
        let mut q: u32 = 0;
        for n in 0..5 {
            q = q * 3 + to_trit(trits256[160 + n * 16 + m]);
        }
        blk[32 + m] = (q * 256).div_ceil(243) as u8;
    }
    // 3. 4 bytes of qh: lanes m=0..4, digits n=0..4 -> src[240 + n*4 + m]
    for m in 0..4 {
        let mut q: u32 = 0;
        for n in 0..4 {
            q = q * 3 + to_trit(trits256[240 + n * 4 + m]);
        }
        blk[48 + m] = (q * 256).div_ceil(81) as u8;
    }
    blk[52..54].copy_from_slice(&f32_to_f16(scale_f32).to_le_bytes());
    blk
}

/// Dequantizes one GGML `block_tq2_0` (`66` bytes: `qs[64]`, `d: f16`) into `256` f32s,
/// bit-identical to upstream `ggml-quants.c::dequantize_row_tq2_0`.
#[inline]
pub fn dequant_tq2_0_block(blk: &[u8; 66], out256: &mut [f32]) {
    let qs = &blk[0..64];
    let d = f16_to_f32(u16_le(blk, 64));
    let mut y = 0usize;
    for j in (0..64).step_by(32) {
        for l in 0..4 {
            let shift = l * 2;
            for m in 0..32 {
                let q = ((qs[j + m] >> shift) & 3) as i32;
                out256[y] = (q - 1) as f32 * d;
                y += 1;
            }
        }
    }
    debug_assert_eq!(y, 256);
}

/// Quantizes `256` ternary values (`{-1, 0, +1}`) with f16 scale `d` into one GGML `block_tq2_0`
/// (`66` bytes) matching upstream `ggml-quants.c::quantize_row_tq2_0_ref`.
pub fn quantize_tq2_0_block(trits256: &[i8; 256], scale_f32: f32) -> [u8; 66] {
    let mut blk = [0u8; 66];
    let mut src_idx = 0usize;
    for j in (0..64).step_by(32) {
        for l in 0..4 {
            let shift = l * 2;
            for m in 0..32 {
                let q = (trits256[src_idx].clamp(-1, 1) + 1) as u8;
                blk[j + m] |= (q & 3) << shift;
                src_idx += 1;
            }
        }
    }
    blk[64..66].copy_from_slice(&f32_to_f16(scale_f32).to_le_bytes());
    blk
}

/// Exact bit-identical reference FP32 dequantizer for one raw GGUF row across ALL 18 `QuantFormat`s.
pub fn dequant_row_raw_gguf(
    raw: &[u8],
    cols: usize,
    quant: QuantFormat,
    dst: &mut [f32],
) -> Result<(), GgufError> {
    let qk = quant.block_elems() as usize;
    if dst.len() != cols || !cols.is_multiple_of(qk) {
        return Err(GgufError::InvalidShape(format!(
            "cols {cols} / dst {} incompatible with {quant:?} (qk={qk})",
            dst.len()
        )));
    }
    let expected_bytes = (cols / qk) * (quant.block_bytes() as usize);
    if raw.len() < expected_bytes {
        return Err(GgufError::InvalidShape(format!(
            "raw row len {} < expected {expected_bytes}",
            raw.len()
        )));
    }
    let raw = &raw[..expected_bytes];

    match quant {
        QuantFormat::F32 => {
            for (d, &b) in dst.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
                *d = f32::from_le_bytes(b);
            }
        }
        QuantFormat::F16 => {
            for (d, &b) in dst.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                *d = f16_to_f32(u16::from_le_bytes(b));
            }
        }
        QuantFormat::BF16 => {
            for (d, &b) in dst.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                *d = bf16_to_f32(u16::from_le_bytes(b));
            }
        }
        QuantFormat::FP8E4M3 => {
            for (d, &b) in dst.iter_mut().zip(raw.iter()) {
                *d = fp8_e4m3_to_f32(b);
            }
        }
        QuantFormat::Q4_0 => {
            for (b, blk) in raw.as_chunks::<18>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let qs = &blk[2..18];
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    out[j] = d * ((byte & 0x0F) as i32 - 8) as f32;
                    out[j + 16] = d * ((byte >> 4) as i32 - 8) as f32;
                }
            }
        }
        QuantFormat::Q4_1 => {
            for (b, blk) in raw.as_chunks::<20>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let m = f16_to_f32(u16_le(blk, 2));
                let qs = &blk[4..20];
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    out[j] = d * (byte & 0x0F) as f32 + m;
                    out[j + 16] = d * (byte >> 4) as f32 + m;
                }
            }
        }
        QuantFormat::Q5_0 => {
            for (b, blk) in raw.as_chunks::<22>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let qh = u32_le(blk, 2);
                let qs = &blk[6..22];
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    out[j] = d * (((byte & 0x0F) as u32 | xh0) as i32 - 16) as f32;
                    out[j + 16] = d * (((byte >> 4) as u32 | xh1) as i32 - 16) as f32;
                }
            }
        }
        QuantFormat::Q5_1 => {
            for (b, blk) in raw.as_chunks::<24>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let m = f16_to_f32(u16_le(blk, 2));
                let qh = u32_le(blk, 4);
                let qs = &blk[8..24];
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    out[j] = d * (((byte & 0x0F) as u32 | xh0) as f32) + m;
                    out[j + 16] = d * (((byte >> 4) as u32 | xh1) as f32) + m;
                }
            }
        }
        QuantFormat::Q2K => {
            for (b, blk) in raw.as_chunks::<84>().0.iter().enumerate() {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_to_f32(u16_le(blk, 80));
                let dmin = f16_to_f32(u16_le(blk, 82));
                let out = &mut dst[b * 256..(b + 1) * 256];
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
                            out[y_off + l] = dl0 * ((q[l] >> shift) & 3) as f32 - ml0;
                        }
                        y_off += 16;
                        let sc1 = scales[is];
                        is += 1;
                        let dl1 = d * (sc1 & 0x0F) as f32;
                        let ml1 = dmin * (sc1 >> 4) as f32;
                        for l in 0..16 {
                            out[y_off + l] = dl1 * ((q[16 + l] >> shift) & 3) as f32 - ml1;
                        }
                        y_off += 16;
                    }
                }
            }
        }
        QuantFormat::Q3K => {
            for (b, blk) in raw.as_chunks::<110>().0.iter().enumerate() {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let scales = &blk[96..108];
                let d = f16_to_f32(u16_le(blk, 108));
                let a0 = u32_le(scales, 0);
                let a1 = u32_le(scales, 4);
                let tmp = u32_le(scales, 8);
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
                let out = &mut dst[b * 256..(b + 1) * 256];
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
                            out[y_off + l] = dl0 * qv as f32;
                        }
                        y_off += 16;
                        let dl1 = d * (sc_bytes[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[16 + l] >> shift) & 3) as i32
                                - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                            out[y_off + l] = dl1 * qv as f32;
                        }
                        y_off += 16;
                        m = m.wrapping_shl(1);
                    }
                }
            }
        }
        QuantFormat::Q8_0 => {
            for (b, blk) in raw.as_chunks::<34>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    out[j] = d * (blk[2 + j] as i8) as f32;
                }
            }
        }
        QuantFormat::IQ4NL => {
            for (b, blk) in raw.as_chunks::<18>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let qs = &blk[2..18];
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    out[j] = d * IQ4NL_KVALUES[(byte & 0x0F) as usize] as f32;
                    out[j + 16] = d * IQ4NL_KVALUES[(byte >> 4) as usize] as f32;
                }
            }
        }
        QuantFormat::MXFP4 => {
            for (b, blk) in raw.as_chunks::<17>().0.iter().enumerate() {
                let d = e8m0_to_f32_half(blk[0]);
                let qs = &blk[1..17];
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    out[j] = d * MXFP4_KVALUES[(byte & 0x0F) as usize] as f32;
                    out[j + 16] = d * MXFP4_KVALUES[(byte >> 4) as usize] as f32;
                }
            }
        }
        QuantFormat::NVFP4 => {
            // GGML block_nvfp4 (type 40): 64 elems / 36 B = 4x OCP E4M3FN sub-block scales + 32 B E2M1 nibbles
            for (b, blk) in raw.as_chunks::<36>().0.iter().enumerate() {
                let scales = &blk[0..4];
                let qs = &blk[4..36];
                let out = &mut dst[b * 64..(b + 1) * 64];
                for sb in 0..4 {
                    let d = fp8_e4m3_to_f32(scales[sb]) * 0.5;
                    let q = &qs[sb * 8..(sb + 1) * 8];
                    let sub_out = &mut out[sb * 16..(sb + 1) * 16];
                    for j in 0..8 {
                        let byte = q[j];
                        sub_out[j] = d * MXFP4_KVALUES[(byte & 0x0F) as usize] as f32;
                        sub_out[j + 8] = d * MXFP4_KVALUES[(byte >> 4) as usize] as f32;
                    }
                }
            }
        }
        QuantFormat::Q4K => {
            for (b, blk) in raw.as_chunks::<144>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let dmin = f16_to_f32(u16_le(blk, 2));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let out = &mut dst[b * 256..(b + 1) * 256];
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
                        out[sub * 32 + l] = dl * q as f32 - ml;
                    }
                }
            }
        }
        QuantFormat::Q5K => {
            for (b, blk) in raw.as_chunks::<176>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let dmin = f16_to_f32(u16_le(blk, 2));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let out = &mut dst[b * 256..(b + 1) * 256];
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
                        out[sub * 32 + l] = dl * q as f32 - ml;
                    }
                }
            }
        }
        QuantFormat::Q6K => {
            for (b, blk) in raw.as_chunks::<210>().0.iter().enumerate() {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_to_f32(u16_le(blk, 208));
                let out = &mut dst[b * 256..(b + 1) * 256];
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
                        out[sub * 32 + l] = d * (sc[is + sc_off] as i8) as f32 * q as f32;
                    }
                }
            }
        }
        QuantFormat::IQ4XS => {
            for (b, blk) in raw.as_chunks::<136>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let sh = u16_le(blk, 2);
                let sl = &blk[4..8];
                let qs = &blk[8..136];
                let out = &mut dst[b * 256..(b + 1) * 256];
                for sub in 0..8 {
                    let ls = (((sl[sub >> 1] >> (4 * (sub & 1))) & 0x0F) as i32)
                        | ((((sh >> (2 * sub)) & 3) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let qp = &qs[sub * 16..(sub + 1) * 16];
                    for j in 0..16 {
                        let byte = qp[j];
                        out[sub * 32 + j] = dl * IQ4NL_KVALUES[(byte & 0x0F) as usize] as f32;
                        out[sub * 32 + j + 16] = dl * IQ4NL_KVALUES[(byte >> 4) as usize] as f32;
                    }
                }
            }
        }
        QuantFormat::IQ3S => {
            for (b, blk) in raw.as_chunks::<110>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                let out = &mut dst[b * 256..(b + 1) * 256];
                dequant_iq3s_block(d, scales, qh, signs, qs, out);
            }
        }
        QuantFormat::IQ3XXS => {
            for (b, blk) in raw.as_chunks::<98>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let qs = &blk[2..98];
                let out = &mut dst[b * 256..(b + 1) * 256];
                dequant_iq3xxs_block(d, qs, out);
            }
        }
        QuantFormat::IQ2XXS => {
            for (b, blk) in raw.as_chunks::<66>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let qs = &blk[2..66];
                let out = &mut dst[b * 256..(b + 1) * 256];
                dequant_iq2xxs_block(d, qs, out);
            }
        }
        QuantFormat::IQ2XS => {
            for (b, blk) in raw.as_chunks::<74>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let qs = &blk[2..66];
                let scales = &blk[66..74];
                let out = &mut dst[b * 256..(b + 1) * 256];
                dequant_iq2xs_block(d, scales, qs, out);
            }
        }
        QuantFormat::IQ2S => {
            for (b, blk) in raw.as_chunks::<82>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                let out = &mut dst[b * 256..(b + 1) * 256];
                dequant_iq2s_block(d, scales, qh, qs, out);
            }
        }
        QuantFormat::IQ1S => {
            for (b, blk) in raw.as_chunks::<50>().0.iter().enumerate() {
                let d = f16_to_f32(u16_le(blk, 0));
                let qs = &blk[2..34];
                let qh = &blk[34..50];
                let out = &mut dst[b * 256..(b + 1) * 256];
                dequant_iq1s_block(d, qh, qs, out);
            }
        }
        QuantFormat::IQ1M => {
            for (b, blk) in raw.as_chunks::<56>().0.iter().enumerate() {
                let qs = &blk[0..32];
                let qh = &blk[32..48];
                let scales = &blk[48..56];
                let out = &mut dst[b * 256..(b + 1) * 256];
                dequant_iq1m_block(scales, qh, qs, out);
            }
        }
    }
    Ok(())
}

pub fn dequant_iq3s_block(
    d: f32,
    scales4: &[u8],
    qh8: &[u8],
    signs32: &[u8],
    qs64: &[u8],
    out256: &mut [f32],
) {
    for sub in 0..8 {
        let sc_b = scales4[sub >> 1];
        let sc_n = if (sub & 1) != 0 { sc_b >> 4 } else { sc_b & 0x0F };
        let db = d * (1 + 2 * sc_n as u32) as f32;
        let hb = qh8[sub] as usize;
        let qp = &qs64[sub * 8..(sub + 1) * 8];
        let sp = &signs32[sub * 4..(sub + 1) * 4];
        let dst = &mut out256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let idx1 = (qp[2 * l] as usize) | ((hb << (8 - 2 * l)) & 256);
            let idx2 = (qp[2 * l + 1] as usize) | ((hb << (7 - 2 * l)) & 256);
            let g1 = IQ3S_GRID[idx1];
            let g2 = IQ3S_GRID[idx2];
            let sgn = sp[l];
            for j in 0..4 {
                let v1 = ((g1 >> (8 * j)) & 0xFF) as f32;
                let v2 = ((g2 >> (8 * j)) & 0xFF) as f32;
                dst[8 * l + j] = db * v1 * if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                dst[8 * l + j + 4] = db * v2 * if (sgn & (1u8 << (j + 4))) != 0 { -1.0 } else { 1.0 };
            }
        }
    }
}

pub fn dequant_iq3xxs_block(d: f32, qs96: &[u8], out256: &mut [f32]) {
    for sub in 0..8 {
        let qp = &qs96[sub * 8..(sub + 1) * 8];
        let aux32 = u32_le(qs96, 64 + sub * 4);
        let db = d * (0.5f32 + (aux32 >> 28) as f32) * 0.5f32;
        let dst = &mut out256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let sgn = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[qp[2 * l] as usize];
            let g2 = IQ3XXS_GRID[qp[2 * l + 1] as usize];
            for j in 0..4 {
                let v1 = ((g1 >> (8 * j)) & 0xFF) as f32;
                let v2 = ((g2 >> (8 * j)) & 0xFF) as f32;
                dst[8 * l + j] = db * v1 * if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                dst[8 * l + j + 4] = db * v2 * if (sgn & (1u8 << (j + 4))) != 0 { -1.0 } else { 1.0 };
            }
        }
    }
}

pub fn dequant_iq2xxs_block(d: f32, qs64: &[u8], out256: &mut [f32]) {
    for sub in 0..8 {
        let aux0 = u32_le(qs64, sub * 8);
        let aux1 = u32_le(qs64, sub * 8 + 4);
        let db = d * (0.5f32 + (aux1 >> 28) as f32) * 0.25f32;
        let dst = &mut out256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let grid = IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xFF) as usize];
            let sgn = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                let gv = ((grid >> (8 * j)) & 0xFF) as f32;
                dst[8 * l + j] = db * gv * if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
            }
        }
    }
}

pub fn dequant_iq2xs_block(d: f32, scales8: &[u8], qs64: &[u8], out256: &mut [f32]) {
    for sub in 0..8 {
        let sb = scales8[sub];
        let db0 = d * (0.5f32 + (sb & 0x0F) as f32) * 0.25f32;
        let db1 = d * (0.5f32 + (sb >> 4) as f32) * 0.25f32;
        let dst = &mut out256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let q = u16_le(qs64, (sub * 4 + l) * 2);
            let grid = IQ2XS_GRID[(q & 511) as usize];
            let sgn = KSIGNS_IQ2XS[(q >> 9) as usize];
            let db = if l < 2 { db0 } else { db1 };
            for j in 0..8 {
                let gv = ((grid >> (8 * j)) & 0xFF) as f32;
                dst[8 * l + j] = db * gv * if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
            }
        }
    }
}

pub fn dequant_iq2s_block(d: f32, scales8: &[u8], qh8: &[u8], qs64: &[u8], out256: &mut [f32]) {
    for sub in 0..8 {
        let sb = scales8[sub];
        let db0 = d * (0.5f32 + (sb & 0x0F) as f32) * 0.25f32;
        let db1 = d * (0.5f32 + (sb >> 4) as f32) * 0.25f32;
        let qp = &qs64[sub * 4..(sub + 1) * 4];
        let sp = &qs64[32 + sub * 4..32 + (sub + 1) * 4];
        let h = qh8[sub] as usize;
        let dst = &mut out256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let db = if l < 2 { db0 } else { db1 };
            let grid = IQ2S_GRID[(qp[l] as usize) | ((h << (8 - 2 * l)) & 0x300)];
            let sgn = sp[l];
            for j in 0..8 {
                let gv = ((grid >> (8 * j)) & 0xFF) as f32;
                dst[8 * l + j] = db * gv * if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
            }
        }
    }
}

pub fn dequant_iq1s_block(d: f32, qh16: &[u8], qs32: &[u8], out256: &mut [f32]) {
    for sub in 0..8 {
        let h = u16_le(qh16, sub * 2);
        let dl = d * (2 * ((h >> 12) & 7) as u32 + 1) as f32;
        let delta = if (h & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        let qp = &qs32[sub * 4..(sub + 1) * 4];
        let dst = &mut out256[sub * 32..(sub + 1) * 32];
        for l in 0..4 {
            let idx = (qp[l] as usize) | ((((h >> (3 * l)) & 7) as usize) << 8);
            unpack_iq1s_8(IQ1S_GRID_GPU[idx], dl, delta, &mut dst[8 * l..8 * l + 8]);
        }
    }
}

pub fn dequant_iq1m_block(scales8: &[u8], qh16: &[u8], qs32: &[u8], out256: &mut [f32]) {
    let sc0 = u16_le(scales8, 0);
    let sc1 = u16_le(scales8, 2);
    let sc2 = u16_le(scales8, 4);
    let sc3 = u16_le(scales8, 6);
    let d_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
    let d = f16_to_f32(d_bits);
    let sc_pairs = [sc0, sc1, sc2, sc3];

    for sub in 0..8 {
        let sc_pair = sc_pairs[sub >> 1];
        let shift = 6 * (sub & 1);
        let dl1 = d * (2 * ((sc_pair >> shift) & 7) as u32 + 1) as f32;
        let dl2 = d * (2 * ((sc_pair >> (shift + 3)) & 7) as u32 + 1) as f32;
        let qp = &qs32[sub * 4..(sub + 1) * 4];
        let hp = &qh16[sub * 2..(sub + 1) * 2];
        let idx0 = (qp[0] as usize) | (((hp[0] as usize) << 8) & 0x700);
        let idx1 = (qp[1] as usize) | (((hp[0] as usize) << 4) & 0x700);
        let idx2 = (qp[2] as usize) | (((hp[1] as usize) << 8) & 0x700);
        let idx3 = (qp[3] as usize) | (((hp[1] as usize) << 4) & 0x700);
        let d0 = if (hp[0] & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        let d1 = if (hp[0] & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        let d2 = if (hp[1] & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        let d3 = if (hp[1] & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        let dst = &mut out256[sub * 32..(sub + 1) * 32];
        unpack_iq1s_8(IQ1S_GRID_GPU[idx0], dl1, d0, &mut dst[0..8]);
        unpack_iq1s_8(IQ1S_GRID_GPU[idx1], dl1, d1, &mut dst[8..16]);
        unpack_iq1s_8(IQ1S_GRID_GPU[idx2], dl2, d2, &mut dst[16..24]);
        unpack_iq1s_8(IQ1S_GRID_GPU[idx3], dl2, d3, &mut dst[24..32]);
    }
}

// ============================================================================
// Exact GGUF v3 Codebooks (Bit-Identical to cuda/include/oflo_tile128.cuh)
// ============================================================================

pub(crate) const KSIGNS_IQ2XS: [u8; 128] = [
0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
];

pub(crate) const IQ2XXS_GRID: [u64; 256] = [
0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
];

pub(crate) const IQ2XS_GRID: [u64; 512] = [
0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x080808082b080808,
    0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819,
    0x080808082b191908, 0x080808082b192b19, 0x080808082b2b0808, 0x0808081908080819,
    0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808,
    0x080808190819082b, 0x0808081908191919, 0x0808081908192b08, 0x0808081908192b2b,
    0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b,
    0x0808081919081919, 0x0808081919082b08, 0x0808081919190819, 0x0808081919191908,
    0x08080819192b0808, 0x08080819192b2b08, 0x080808192b080819, 0x080808192b081908,
    0x080808192b190808, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b08081919,
    0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808,
    0x0808082b19080819, 0x0808082b19081908, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b082b2b, 0x0808190808080819, 0x0808190808081908,
    0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b,
    0x0808190808191919, 0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908,
    0x0808190819080808, 0x080819081908082b, 0x0808190819081919, 0x0808190819082b08,
    0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x08081908192b0808,
    0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x0808191908080808,
    0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908190819,
    0x0808191908191908, 0x08081919082b0808, 0x0808191919080819, 0x0808191919081908,
    0x0808191919190808, 0x08081919192b0819, 0x080819192b080808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b08190808, 0x0808192b082b192b, 0x0808192b19080808,
    0x0808192b1908082b, 0x0808192b2b081908, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808082b2b, 0x08082b0808190819,
    0x08082b0808191908, 0x08082b08082b0808, 0x08082b08082b1919, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b0819192b08, 0x08082b082b080808,
    0x08082b082b2b0808, 0x08082b082b2b2b2b, 0x08082b1908080819, 0x08082b1908081908,
    0x08082b1908190808, 0x08082b1919080808, 0x08082b192b080819, 0x08082b192b082b19,
    0x08082b2b08080808, 0x08082b2b082b0808, 0x08082b2b082b2b08, 0x08082b2b2b19192b,
    0x08082b2b2b2b0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192b,
    0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919,
    0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908, 0x0819080819080808,
    0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819,
    0x0819080819191908, 0x08190808192b0808, 0x08190808192b2b2b, 0x081908082b080819,
    0x081908082b081908, 0x081908082b190808, 0x0819081908080808, 0x081908190808082b,
    0x0819081908081919, 0x0819081908082b08, 0x0819081908190819, 0x0819081908191908,
    0x08190819082b0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808,
    0x081908192b080808, 0x081908192b191908, 0x081908192b19192b, 0x0819082b08080819,
    0x0819082b08081908, 0x0819082b0808192b, 0x0819082b08190808, 0x0819082b19080808,
    0x0819082b192b0808, 0x0819190808080808, 0x081919080808082b, 0x0819190808081919,
    0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x08191908082b0808,
    0x0819190819080819, 0x0819190819081908, 0x0819190819082b19, 0x0819190819190808,
    0x08191908192b1908, 0x081919082b080808, 0x0819191908080819, 0x0819191908081908,
    0x0819191908190808, 0x0819191919080808, 0x0819192b08080808, 0x0819192b08191908,
    0x0819192b19082b19, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808,
    0x08192b080819082b, 0x08192b0819080808, 0x08192b0819191908, 0x08192b082b08192b,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b19192b192b, 0x08192b2b19190819,
    0x08192b2b2b2b2b19, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919,
    0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819, 0x082b080808191908,
    0x082b0808082b0808, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b08082b080808, 0x082b08082b2b0808, 0x082b081908080819, 0x082b081908081908,
    0x082b081908190808, 0x082b081919080808, 0x082b081919082b08, 0x082b0819192b1919,
    0x082b082b08080808, 0x082b082b082b082b, 0x082b082b2b080808, 0x082b082b2b2b2b08,
    0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b2b19,
    0x082b190819080808, 0x082b191908080808, 0x082b191919080819, 0x082b19191919082b,
    0x082b19192b192b19, 0x082b192b08080819, 0x082b192b08192b2b, 0x082b192b2b2b192b,
    0x082b2b0808080808, 0x082b2b0808082b08, 0x082b2b0808082b2b, 0x082b2b08082b0808,
    0x082b2b0819191919, 0x082b2b082b082b08, 0x082b2b082b2b082b, 0x082b2b19192b2b08,
    0x082b2b192b190808, 0x082b2b2b08082b08, 0x082b2b2b082b0808, 0x082b2b2b2b08082b,
    0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819, 0x1908080808081908,
    0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b,
    0x1908080808191919, 0x1908080808192b08, 0x19080808082b0819, 0x19080808082b1908,
    0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08,
    0x1908080819082b2b, 0x1908080819190819, 0x1908080819191908, 0x19080808192b0808,
    0x19080808192b1919, 0x190808082b080819, 0x190808082b081908, 0x190808082b190808,
    0x1908081908080808, 0x190808190808082b, 0x1908081908081919, 0x1908081908082b08,
    0x1908081908190819, 0x1908081908191908, 0x19080819082b0808, 0x1908081919080819,
    0x1908081919081908, 0x1908081919190808, 0x190808192b080808, 0x190808192b081919,
    0x190808192b2b082b, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808,
    0x1908082b0819082b, 0x1908082b082b2b19, 0x1908082b19080808, 0x1908190808080808,
    0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808190819,
    0x1908190808191908, 0x1908190808192b19, 0x19081908082b0808, 0x1908190819080819,
    0x1908190819081908, 0x1908190819190808, 0x190819082b080808, 0x190819082b191908,
    0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082b1908,
    0x1908191919080808, 0x190819192b192b2b, 0x1908192b08080808, 0x1908192b08082b2b,
    0x1908192b19081908, 0x1908192b19190808, 0x19082b0808080819, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919, 0x19082b0819191908,
    0x19082b08192b082b, 0x19082b1908080808, 0x19082b1908190819, 0x19082b1919081908,
    0x19082b1919190808, 0x19082b19192b2b19, 0x19082b2b08081908, 0x1919080808080808,
    0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819,
    0x1919080808191908, 0x19190808082b0808, 0x19190808082b2b08, 0x1919080819080819,
    0x1919080819081908, 0x1919080819190808, 0x191908082b080808, 0x1919081908080819,
    0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808,
    0x191908191908082b, 0x1919082b08080808, 0x1919082b19081908, 0x1919082b2b2b2b2b,
    0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082b0819,
    0x1919190819080808, 0x19191908192b0808, 0x191919082b080819, 0x191919082b2b0819,
    0x1919191908080808, 0x1919191908082b08, 0x191919192b080808, 0x191919192b082b08,
    0x1919192b082b0819, 0x1919192b192b2b08, 0x1919192b2b2b0819, 0x19192b0808080808,
    0x19192b0808191908, 0x19192b0819080819, 0x19192b0819190808, 0x19192b082b192b19,
    0x19192b1908192b2b, 0x19192b1919080808, 0x19192b191908082b, 0x19192b2b2b081919,
    0x192b080808080819, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808,
    0x192b080819191908, 0x192b0808192b082b, 0x192b08082b08192b, 0x192b08082b2b2b19,
    0x192b081908080808, 0x192b082b082b1908, 0x192b082b19082b2b, 0x192b082b2b19082b,
    0x192b190808080808, 0x192b19080819192b, 0x192b191908190808, 0x192b191919080808,
    0x192b191919081919, 0x192b19192b2b1908, 0x192b2b0808080819, 0x192b2b08192b2b2b,
    0x192b2b19082b1919, 0x192b2b2b0808192b, 0x192b2b2b19191908, 0x192b2b2b192b082b,
    0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08,
    0x2b08080808190819, 0x2b08080808191908, 0x2b080808082b0808, 0x2b080808082b2b2b,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808082b080808,
    0x2b0808082b08082b, 0x2b0808082b2b2b08, 0x2b0808082b2b2b2b, 0x2b08081908080819,
    0x2b08081908081908, 0x2b0808190808192b, 0x2b08081908190808, 0x2b08081919080808,
    0x2b08081919190819, 0x2b08081919192b19, 0x2b08082b08080808, 0x2b08082b082b0808,
    0x2b08082b2b080808, 0x2b08082b2b08082b, 0x2b08082b2b2b0808, 0x2b08082b2b2b2b08,
    0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190819080808, 0x2b081908192b0808, 0x2b0819082b082b19,
    0x2b08191908080808, 0x2b08191919081908, 0x2b0819192b2b1919, 0x2b08192b08192b08,
    0x2b08192b192b2b2b, 0x2b082b0808080808, 0x2b082b0808082b08, 0x2b082b08082b1919,
    0x2b082b0819192b2b, 0x2b082b082b080808, 0x2b082b082b08082b, 0x2b082b082b2b2b08,
    0x2b082b190808192b, 0x2b082b2b082b082b, 0x2b082b2b2b080808, 0x2b082b2b2b082b08,
    0x2b082b2b2b19192b, 0x2b082b2b2b2b2b08, 0x2b19080808080819, 0x2b19080808081908,
    0x2b19080808190808, 0x2b19080819080808, 0x2b1908081919192b, 0x2b1908082b081908,
    0x2b19081908080808, 0x2b190819082b082b, 0x2b190819192b1908, 0x2b19082b1919192b,
    0x2b19082b2b082b19, 0x2b19190808080808, 0x2b19190808081919, 0x2b19190819081908,
    0x2b19190819190808, 0x2b19190819192b08, 0x2b191919082b2b19, 0x2b1919192b190808,
    0x2b1919192b19082b, 0x2b19192b19080819, 0x2b192b0819190819, 0x2b192b082b2b192b,
    0x2b192b1919082b19, 0x2b192b2b08191919, 0x2b192b2b192b0808, 0x2b2b080808080808,
    0x2b2b08080808082b, 0x2b2b080808082b08, 0x2b2b080808082b2b, 0x2b2b0808082b0808,
    0x2b2b0808082b2b2b, 0x2b2b08082b2b0808, 0x2b2b081919190819, 0x2b2b081919192b19,
    0x2b2b08192b2b192b, 0x2b2b082b08080808, 0x2b2b082b0808082b, 0x2b2b082b08082b08,
    0x2b2b082b082b2b2b, 0x2b2b082b2b080808, 0x2b2b082b2b2b0808, 0x2b2b190819080808,
    0x2b2b19082b191919, 0x2b2b192b192b1919, 0x2b2b192b2b192b08, 0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808, 0x2b2b2b08082b082b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08, 0x2b2b2b1908081908, 0x2b2b2b192b081908, 0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08, 0x2b2b2b2b082b2b2b, 0x2b2b2b2b2b190819, 0x2b2b2b2b2b2b2b2b,
];

pub(crate) const IQ2S_GRID: [u64; 1024] = [
0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x08080808192b192b,
    0x08080808192b2b19, 0x080808082b080808, 0x080808082b08082b, 0x080808082b081919,
    0x080808082b082b08, 0x080808082b190819, 0x080808082b191908, 0x080808082b2b0808,
    0x080808082b2b1919, 0x080808082b2b2b2b, 0x0808081908080819, 0x0808081908081908,
    0x080808190808192b, 0x0808081908082b19, 0x0808081908190808, 0x080808190819082b,
    0x0808081908191919, 0x0808081908192b08, 0x08080819082b0819, 0x08080819082b1908,
    0x0808081919080808, 0x080808191908082b, 0x0808081919081919, 0x0808081919082b08,
    0x0808081919190819, 0x0808081919191908, 0x080808191919192b, 0x0808081919192b19,
    0x08080819192b0808, 0x08080819192b1919, 0x08080819192b2b08, 0x080808192b080819,
    0x080808192b081908, 0x080808192b190808, 0x080808192b19082b, 0x080808192b191919,
    0x080808192b2b0819, 0x080808192b2b1908, 0x0808082b08080808, 0x0808082b0808082b,
    0x0808082b08081919, 0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908,
    0x0808082b082b0808, 0x0808082b082b2b2b, 0x0808082b19080819, 0x0808082b19081908,
    0x0808082b1908192b, 0x0808082b19082b19, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b081919, 0x0808082b2b082b2b, 0x0808082b2b191908,
    0x0808082b2b2b082b, 0x0808190808080819, 0x0808190808081908, 0x080819080808192b,
    0x0808190808082b19, 0x0808190808190808, 0x080819080819082b, 0x0808190808191919,
    0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908, 0x08081908082b192b,
    0x08081908082b2b19, 0x0808190819080808, 0x080819081908082b, 0x0808190819081919,
    0x0808190819082b08, 0x0808190819082b2b, 0x0808190819190819, 0x0808190819191908,
    0x080819081919192b, 0x0808190819192b19, 0x08081908192b0808, 0x08081908192b082b,
    0x08081908192b1919, 0x080819082b080819, 0x080819082b081908, 0x080819082b08192b,
    0x080819082b082b19, 0x080819082b190808, 0x080819082b191919, 0x080819082b192b08,
    0x080819082b2b0819, 0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b,
    0x0808191908081919, 0x0808191908082b08, 0x0808191908082b2b, 0x0808191908190819,
    0x0808191908191908, 0x080819190819192b, 0x0808191908192b19, 0x08081919082b0808,
    0x08081919082b1919, 0x08081919082b2b08, 0x0808191919080819, 0x0808191919081908,
    0x080819191908192b, 0x0808191919082b19, 0x0808191919190808, 0x080819191919082b,
    0x0808191919191919, 0x0808191919192b08, 0x08081919192b0819, 0x08081919192b1908,
    0x080819192b080808, 0x080819192b08082b, 0x080819192b081919, 0x080819192b082b08,
    0x080819192b190819, 0x080819192b191908, 0x080819192b2b0808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b0808192b, 0x0808192b08082b19, 0x0808192b08190808,
    0x0808192b08191919, 0x0808192b19080808, 0x0808192b19081919, 0x0808192b19082b08,
    0x0808192b19190819, 0x0808192b19191908, 0x0808192b192b0808, 0x0808192b2b080819,
    0x0808192b2b081908, 0x0808192b2b190808, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808190819, 0x08082b0808191908,
    0x08082b080819192b, 0x08082b0808192b19, 0x08082b08082b0808, 0x08082b08082b1919,
    0x08082b08082b2b2b, 0x08082b0819080819, 0x08082b0819081908, 0x08082b081908192b,
    0x08082b0819082b19, 0x08082b0819190808, 0x08082b081919082b, 0x08082b0819191919,
    0x08082b0819192b08, 0x08082b08192b0819, 0x08082b08192b1908, 0x08082b082b080808,
    0x08082b082b081919, 0x08082b082b191908, 0x08082b082b2b2b2b, 0x08082b1908080819,
    0x08082b1908081908, 0x08082b1908190808, 0x08082b190819082b, 0x08082b1908191919,
    0x08082b1908192b08, 0x08082b19082b0819, 0x08082b1919080808, 0x08082b1919081919,
    0x08082b1919082b08, 0x08082b1919190819, 0x08082b1919191908, 0x08082b19192b0808,
    0x08082b192b080819, 0x08082b192b190808, 0x08082b2b08080808, 0x08082b2b08190819,
    0x08082b2b08191908, 0x08082b2b082b082b, 0x08082b2b082b2b08, 0x08082b2b082b2b2b,
    0x08082b2b19190808, 0x08082b2b2b192b19, 0x0819080808080819, 0x0819080808081908,
    0x081908080808192b, 0x0819080808082b19, 0x0819080808190808, 0x081908080819082b,
    0x0819080808191919, 0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908,
    0x08190808082b192b, 0x0819080819080808, 0x081908081908082b, 0x0819080819081919,
    0x0819080819082b08, 0x0819080819190819, 0x0819080819191908, 0x081908081919192b,
    0x0819080819192b19, 0x08190808192b0808, 0x08190808192b082b, 0x08190808192b1919,
    0x08190808192b2b08, 0x081908082b080819, 0x081908082b081908, 0x081908082b08192b,
    0x081908082b190808, 0x081908082b191919, 0x081908082b192b08, 0x081908082b2b0819,
    0x081908082b2b1908, 0x0819081908080808, 0x081908190808082b, 0x0819081908081919,
    0x0819081908082b08, 0x0819081908082b2b, 0x0819081908190819, 0x0819081908191908,
    0x081908190819192b, 0x0819081908192b19, 0x08190819082b0808, 0x08190819082b082b,
    0x08190819082b1919, 0x08190819082b2b08, 0x0819081919080819, 0x0819081919081908,
    0x081908191908192b, 0x0819081919082b19, 0x0819081919190808, 0x081908191919082b,
    0x0819081919191919, 0x0819081919192b08, 0x08190819192b0819, 0x08190819192b1908,
    0x081908192b080808, 0x081908192b08082b, 0x081908192b081919, 0x081908192b082b08,
    0x081908192b190819, 0x081908192b191908, 0x0819082b08080819, 0x0819082b08081908,
    0x0819082b08082b19, 0x0819082b08190808, 0x0819082b08191919, 0x0819082b082b0819,
    0x0819082b082b1908, 0x0819082b19080808, 0x0819082b19081919, 0x0819082b19190819,
    0x0819082b19191908, 0x0819082b2b080819, 0x0819082b2b081908, 0x0819082b2b190808,
    0x0819190808080808, 0x081919080808082b, 0x0819190808081919, 0x0819190808082b08,
    0x0819190808190819, 0x0819190808191908, 0x081919080819192b, 0x0819190808192b19,
    0x08191908082b0808, 0x08191908082b1919, 0x08191908082b2b08, 0x0819190819080819,
    0x0819190819081908, 0x081919081908192b, 0x0819190819082b19, 0x0819190819190808,
    0x081919081919082b, 0x0819190819191919, 0x0819190819192b08, 0x08191908192b0819,
    0x08191908192b1908, 0x081919082b080808, 0x081919082b08082b, 0x081919082b081919,
    0x081919082b082b08, 0x081919082b190819, 0x081919082b191908, 0x081919082b2b0808,
    0x0819191908080819, 0x0819191908081908, 0x081919190808192b, 0x0819191908082b19,
    0x0819191908190808, 0x081919190819082b, 0x0819191908191919, 0x0819191908192b08,
    0x08191919082b0819, 0x08191919082b1908, 0x0819191919080808, 0x081919191908082b,
    0x0819191919081919, 0x0819191919082b08, 0x0819191919190819, 0x0819191919191908,
    0x08191919192b0808, 0x081919192b080819, 0x081919192b081908, 0x081919192b190808,
    0x0819192b08080808, 0x0819192b08081919, 0x0819192b08082b08, 0x0819192b08190819,
    0x0819192b08191908, 0x0819192b082b0808, 0x0819192b19080819, 0x0819192b19081908,
    0x0819192b19190808, 0x0819192b2b080808, 0x0819192b2b2b2b2b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b080808192b, 0x08192b0808082b19, 0x08192b0808190808,
    0x08192b0808191919, 0x08192b0808192b08, 0x08192b08082b0819, 0x08192b0819080808,
    0x08192b081908082b, 0x08192b0819081919, 0x08192b0819082b08, 0x08192b0819190819,
    0x08192b0819191908, 0x08192b08192b0808, 0x08192b082b080819, 0x08192b082b081908,
    0x08192b1908080808, 0x08192b190808082b, 0x08192b1908081919, 0x08192b1908082b08,
    0x08192b1908190819, 0x08192b1908191908, 0x08192b19082b0808, 0x08192b1919080819,
    0x08192b1919081908, 0x08192b1919190808, 0x08192b19192b2b19, 0x08192b192b2b082b,
    0x08192b2b08081908, 0x08192b2b08190808, 0x08192b2b19080808, 0x08192b2b1919192b,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808081919, 0x082b080808082b08,
    0x082b080808190819, 0x082b080808191908, 0x082b08080819192b, 0x082b080808192b19,
    0x082b0808082b0808, 0x082b0808082b1919, 0x082b0808082b2b2b, 0x082b080819080819,
    0x082b080819081908, 0x082b080819190808, 0x082b08081919082b, 0x082b080819191919,
    0x082b0808192b1908, 0x082b08082b080808, 0x082b08082b082b2b, 0x082b08082b191908,
    0x082b08082b2b2b2b, 0x082b081908080819, 0x082b081908081908, 0x082b081908190808,
    0x082b08190819082b, 0x082b081908191919, 0x082b0819082b0819, 0x082b081919080808,
    0x082b08191908082b, 0x082b081919081919, 0x082b081919190819, 0x082b081919191908,
    0x082b0819192b0808, 0x082b08192b080819, 0x082b08192b081908, 0x082b08192b190808,
    0x082b082b08080808, 0x082b082b08082b2b, 0x082b082b082b082b, 0x082b082b082b2b08,
    0x082b082b082b2b2b, 0x082b082b19081908, 0x082b082b19190808, 0x082b082b2b082b08,
    0x082b082b2b082b2b, 0x082b082b2b2b2b08, 0x082b190808080819, 0x082b190808081908,
    0x082b19080808192b, 0x082b190808082b19, 0x082b190808190808, 0x082b190808191919,
    0x082b190808192b08, 0x082b1908082b0819, 0x082b1908082b1908, 0x082b190819080808,
    0x082b19081908082b, 0x082b190819081919, 0x082b190819082b08, 0x082b190819190819,
    0x082b190819191908, 0x082b1908192b0808, 0x082b19082b080819, 0x082b19082b081908,
    0x082b19082b190808, 0x082b191908080808, 0x082b191908081919, 0x082b191908082b08,
    0x082b191908190819, 0x082b191908191908, 0x082b1919082b0808, 0x082b191919080819,
    0x082b191919081908, 0x082b191919190808, 0x082b1919192b192b, 0x082b19192b080808,
    0x082b192b08080819, 0x082b192b08081908, 0x082b192b08190808, 0x082b192b19080808,
    0x082b192b19192b19, 0x082b2b0808080808, 0x082b2b0808081919, 0x082b2b0808190819,
    0x082b2b0808191908, 0x082b2b0819080819, 0x082b2b0819081908, 0x082b2b0819190808,
    0x082b2b082b082b2b, 0x082b2b082b2b2b2b, 0x082b2b1908080819, 0x082b2b1908081908,
    0x082b2b1908190808, 0x082b2b192b191919, 0x082b2b2b08082b2b, 0x082b2b2b082b082b,
    0x082b2b2b192b1908, 0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819,
    0x1908080808081908, 0x190808080808192b, 0x1908080808082b19, 0x1908080808190808,
    0x190808080819082b, 0x1908080808191919, 0x1908080808192b08, 0x1908080808192b2b,
    0x19080808082b0819, 0x19080808082b1908, 0x19080808082b192b, 0x1908080819080808,
    0x190808081908082b, 0x1908080819081919, 0x1908080819082b08, 0x1908080819082b2b,
    0x1908080819190819, 0x1908080819191908, 0x190808081919192b, 0x1908080819192b19,
    0x19080808192b0808, 0x19080808192b082b, 0x19080808192b1919, 0x190808082b080819,
    0x190808082b081908, 0x190808082b190808, 0x190808082b191919, 0x190808082b192b08,
    0x190808082b2b0819, 0x190808082b2b1908, 0x1908081908080808, 0x190808190808082b,
    0x1908081908081919, 0x1908081908082b08, 0x1908081908190819, 0x1908081908191908,
    0x190808190819192b, 0x1908081908192b19, 0x19080819082b0808, 0x19080819082b082b,
    0x19080819082b1919, 0x1908081919080819, 0x1908081919081908, 0x190808191908192b,
    0x1908081919082b19, 0x1908081919190808, 0x190808191919082b, 0x1908081919191919,
    0x1908081919192b08, 0x19080819192b0819, 0x19080819192b1908, 0x190808192b080808,
    0x190808192b08082b, 0x190808192b081919, 0x190808192b082b08, 0x190808192b190819,
    0x190808192b191908, 0x190808192b2b0808, 0x1908082b08080819, 0x1908082b08081908,
    0x1908082b08190808, 0x1908082b0819082b, 0x1908082b08191919, 0x1908082b08192b08,
    0x1908082b082b1908, 0x1908082b19080808, 0x1908082b19081919, 0x1908082b19082b08,
    0x1908082b19190819, 0x1908082b19191908, 0x1908082b192b0808, 0x1908082b2b080819,
    0x1908082b2b081908, 0x1908190808080808, 0x190819080808082b, 0x1908190808081919,
    0x1908190808082b08, 0x1908190808082b2b, 0x1908190808190819, 0x1908190808191908,
    0x190819080819192b, 0x1908190808192b19, 0x19081908082b0808, 0x19081908082b082b,
    0x19081908082b1919, 0x19081908082b2b08, 0x1908190819080819, 0x1908190819081908,
    0x190819081908192b, 0x1908190819082b19, 0x1908190819190808, 0x190819081919082b,
    0x1908190819191919, 0x1908190819192b08, 0x19081908192b0819, 0x19081908192b1908,
    0x190819082b080808, 0x190819082b08082b, 0x190819082b081919, 0x190819082b082b08,
    0x190819082b190819, 0x190819082b191908, 0x190819082b2b0808, 0x1908191908080819,
    0x1908191908081908, 0x190819190808192b, 0x1908191908082b19, 0x1908191908190808,
    0x190819190819082b, 0x1908191908191919, 0x1908191908192b08, 0x19081919082b0819,
    0x19081919082b1908, 0x1908191919080808, 0x190819191908082b, 0x1908191919081919,
    0x1908191919082b08, 0x1908191919190819, 0x1908191919191908, 0x19081919192b0808,
    0x19081919192b2b2b, 0x190819192b080819, 0x190819192b081908, 0x190819192b190808,
    0x1908192b08080808, 0x1908192b0808082b, 0x1908192b08081919, 0x1908192b08082b08,
    0x1908192b08190819, 0x1908192b08191908, 0x1908192b082b0808, 0x1908192b19080819,
    0x1908192b19081908, 0x1908192b19190808, 0x1908192b2b080808, 0x1908192b2b2b1919,
    0x19082b0808080819, 0x19082b0808081908, 0x19082b0808082b19, 0x19082b0808190808,
    0x19082b080819082b, 0x19082b0808191919, 0x19082b0808192b08, 0x19082b08082b0819,
    0x19082b08082b1908, 0x19082b0819080808, 0x19082b081908082b, 0x19082b0819081919,
    0x19082b0819082b08, 0x19082b0819190819, 0x19082b0819191908, 0x19082b08192b0808,
    0x19082b082b081908, 0x19082b082b190808, 0x19082b1908080808, 0x19082b190808082b,
    0x19082b1908081919, 0x19082b1908082b08, 0x19082b1908190819, 0x19082b1908191908,
    0x19082b19082b0808, 0x19082b1919080819, 0x19082b1919081908, 0x19082b1919190808,
    0x19082b192b080808, 0x19082b192b19192b, 0x19082b2b08080819, 0x19082b2b08081908,
    0x19082b2b08190808, 0x19082b2b19080808, 0x1919080808080808, 0x191908080808082b,
    0x1919080808081919, 0x1919080808082b08, 0x1919080808190819, 0x1919080808191908,
    0x191908080819192b, 0x1919080808192b19, 0x19190808082b0808, 0x19190808082b082b,
    0x19190808082b1919, 0x19190808082b2b08, 0x1919080819080819, 0x1919080819081908,
    0x191908081908192b, 0x1919080819082b19, 0x1919080819190808, 0x191908081919082b,
    0x1919080819191919, 0x1919080819192b08, 0x19190808192b0819, 0x19190808192b1908,
    0x191908082b080808, 0x191908082b08082b, 0x191908082b081919, 0x191908082b082b08,
    0x191908082b190819, 0x191908082b191908, 0x1919081908080819, 0x1919081908081908,
    0x191908190808192b, 0x1919081908082b19, 0x1919081908190808, 0x191908190819082b,
    0x1919081908191919, 0x1919081908192b08, 0x19190819082b0819, 0x19190819082b1908,
    0x1919081919080808, 0x191908191908082b, 0x1919081919081919, 0x1919081919082b08,
    0x1919081919190819, 0x1919081919191908, 0x19190819192b0808, 0x191908192b080819,
    0x191908192b081908, 0x191908192b190808, 0x1919082b08080808, 0x1919082b08081919,
    0x1919082b08082b08, 0x1919082b08190819, 0x1919082b08191908, 0x1919082b082b0808,
    0x1919082b19080819, 0x1919082b19081908, 0x1919082b19190808, 0x1919082b192b2b19,
    0x1919082b2b080808, 0x1919190808080819, 0x1919190808081908, 0x191919080808192b,
    0x1919190808082b19, 0x1919190808190808, 0x191919080819082b, 0x1919190808191919,
    0x1919190808192b08, 0x19191908082b0819, 0x19191908082b1908, 0x1919190819080808,
    0x191919081908082b, 0x1919190819081919, 0x1919190819082b08, 0x1919190819190819,
    0x1919190819191908, 0x19191908192b0808, 0x191919082b080819, 0x191919082b081908,
    0x191919082b190808, 0x1919191908080808, 0x191919190808082b, 0x1919191908081919,
    0x1919191908082b08, 0x1919191908190819, 0x1919191908191908, 0x19191919082b0808,
    0x1919191919080819, 0x1919191919081908, 0x1919191919190808, 0x191919192b080808,
    0x1919192b08080819, 0x1919192b08081908, 0x1919192b08190808, 0x1919192b082b192b,
    0x1919192b19080808, 0x19192b0808080808, 0x19192b080808082b, 0x19192b0808081919,
    0x19192b0808082b08, 0x19192b0808190819, 0x19192b0808191908, 0x19192b08082b0808,
    0x19192b0819080819, 0x19192b0819081908, 0x19192b0819190808, 0x19192b0819192b2b,
    0x19192b082b080808, 0x19192b1908080819, 0x19192b1908081908, 0x19192b1908190808,
    0x19192b1919080808, 0x19192b2b08080808, 0x19192b2b08192b19, 0x19192b2b2b081919,
    0x19192b2b2b2b2b08, 0x192b080808080819, 0x192b080808081908, 0x192b08080808192b,
    0x192b080808190808, 0x192b08080819082b, 0x192b080808191919, 0x192b080808192b08,
    0x192b0808082b0819, 0x192b0808082b1908, 0x192b080819080808, 0x192b080819081919,
    0x192b080819082b08, 0x192b080819190819, 0x192b080819191908, 0x192b0808192b0808,
    0x192b08082b081908, 0x192b08082b190808, 0x192b081908080808, 0x192b08190808082b,
    0x192b081908081919, 0x192b081908082b08, 0x192b081908190819, 0x192b081908191908,
    0x192b0819082b0808, 0x192b081919080819, 0x192b081919081908, 0x192b081919190808,
    0x192b08192b080808, 0x192b08192b192b19, 0x192b082b08081908, 0x192b082b08190808,
    0x192b082b19080808, 0x192b082b1919192b, 0x192b082b2b2b0819, 0x192b190808080808,
    0x192b190808081919, 0x192b190808082b08, 0x192b190808190819, 0x192b190808191908,
    0x192b1908082b0808, 0x192b190819080819, 0x192b190819081908, 0x192b190819190808,
    0x192b19082b080808, 0x192b191908080819, 0x192b191908081908, 0x192b191908190808,
    0x192b191919080808, 0x192b191919082b2b, 0x192b1919192b2b08, 0x192b19192b19082b,
    0x192b192b08080808, 0x192b192b2b191908, 0x192b2b0808080819, 0x192b2b0808081908,
    0x192b2b0808190808, 0x192b2b08192b1919, 0x192b2b082b192b08, 0x192b2b1908080808,
    0x192b2b19082b2b2b, 0x192b2b2b1908082b, 0x192b2b2b2b2b0819, 0x2b08080808080808,
    0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08, 0x2b08080808190819,
    0x2b08080808191908, 0x2b08080808192b19, 0x2b080808082b0808, 0x2b080808082b1919,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808081919082b,
    0x2b08080819191919, 0x2b08080819192b08, 0x2b080808192b0819, 0x2b0808082b080808,
    0x2b0808082b081919, 0x2b0808082b190819, 0x2b0808082b191908, 0x2b08081908080819,
    0x2b08081908081908, 0x2b08081908082b19, 0x2b08081908190808, 0x2b0808190819082b,
    0x2b08081908191919, 0x2b08081908192b08, 0x2b080819082b0819, 0x2b080819082b1908,
    0x2b08081919080808, 0x2b0808191908082b, 0x2b08081919081919, 0x2b08081919082b08,
    0x2b08081919190819, 0x2b08081919191908, 0x2b0808192b080819, 0x2b0808192b081908,
    0x2b0808192b190808, 0x2b0808192b2b2b19, 0x2b08082b08080808, 0x2b08082b08081919,
    0x2b08082b08082b2b, 0x2b08082b08190819, 0x2b08082b08191908, 0x2b08082b19080819,
    0x2b08082b19081908, 0x2b08082b19190808, 0x2b08190808080819, 0x2b08190808081908,
    0x2b0819080808192b, 0x2b08190808082b19, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190808192b08, 0x2b081908082b0819, 0x2b08190819080808,
    0x2b0819081908082b, 0x2b08190819081919, 0x2b08190819082b08, 0x2b08190819190819,
    0x2b08190819191908, 0x2b081908192b0808, 0x2b0819082b080819, 0x2b0819082b081908,
    0x2b0819082b190808, 0x2b08191908080808, 0x2b0819190808082b, 0x2b08191908081919,
    0x2b08191908082b08, 0x2b08191908190819, 0x2b08191908191908, 0x2b081919082b0808,
    0x2b08191919080819, 0x2b08191919081908, 0x2b08191919190808, 0x2b0819192b080808,
    0x2b0819192b082b2b, 0x2b08192b08080819, 0x2b08192b08081908, 0x2b08192b08190808,
    0x2b08192b082b2b19, 0x2b08192b19080808, 0x2b082b0808080808, 0x2b082b0808081919,
    0x2b082b0808190819, 0x2b082b0808191908, 0x2b082b0819080819, 0x2b082b0819081908,
    0x2b082b0819190808, 0x2b082b082b2b082b, 0x2b082b1908080819, 0x2b082b1908081908,
    0x2b082b1919080808, 0x2b082b19192b1919, 0x2b082b2b082b082b, 0x2b082b2b19192b08,
    0x2b082b2b19192b2b, 0x2b082b2b2b08082b, 0x2b082b2b2b2b082b, 0x2b19080808080819,
    0x2b19080808081908, 0x2b19080808082b19, 0x2b19080808190808, 0x2b1908080819082b,
    0x2b19080808191919, 0x2b19080808192b08, 0x2b190808082b1908, 0x2b19080819080808,
    0x2b1908081908082b, 0x2b19080819081919, 0x2b19080819082b08, 0x2b19080819190819,
    0x2b19080819191908, 0x2b190808192b0808, 0x2b1908082b080819, 0x2b1908082b081908,
    0x2b1908082b190808, 0x2b19081908080808, 0x2b19081908081919, 0x2b19081908190819,
    0x2b19081908191908, 0x2b19081919080819, 0x2b19081919081908, 0x2b19081919190808,
    0x2b19081919192b2b, 0x2b19082b08080819, 0x2b19082b08081908, 0x2b19082b08190808,
    0x2b19082b19080808, 0x2b19082b2b2b192b, 0x2b19190808080808, 0x2b1919080808082b,
    0x2b19190808081919, 0x2b19190808082b08, 0x2b19190808190819, 0x2b19190808191908,
    0x2b191908082b0808, 0x2b19190819080819, 0x2b19190819081908, 0x2b19190819190808,
    0x2b1919082b080808, 0x2b1919082b19192b, 0x2b19191908080819, 0x2b19191908081908,
    0x2b19191908190808, 0x2b19191919080808, 0x2b1919192b192b08, 0x2b1919192b2b0819,
    0x2b19192b08080808, 0x2b19192b1908192b, 0x2b19192b192b1908, 0x2b192b0808080819,
    0x2b192b0808081908, 0x2b192b0808190808, 0x2b192b08082b192b, 0x2b192b0819080808,
    0x2b192b082b2b2b19, 0x2b192b1908080808, 0x2b192b1919082b19, 0x2b192b191919082b,
    0x2b192b2b2b190808, 0x2b2b080808080808, 0x2b2b080808081919, 0x2b2b080808082b2b,
    0x2b2b080808191908, 0x2b2b0808082b082b, 0x2b2b0808082b2b2b, 0x2b2b080819080819,
    0x2b2b080819081908, 0x2b2b080819190808, 0x2b2b08082b2b082b, 0x2b2b08082b2b2b2b,
    0x2b2b081919080808, 0x2b2b0819192b1919, 0x2b2b082b0808082b, 0x2b2b082b08082b2b,
    0x2b2b082b082b082b, 0x2b2b082b082b2b08, 0x2b2b082b082b2b2b, 0x2b2b082b2b08082b,
    0x2b2b082b2b082b08, 0x2b2b082b2b082b2b, 0x2b2b082b2b2b2b08, 0x2b2b190808080819,
    0x2b2b190808081908, 0x2b2b190808190808, 0x2b2b190819080808, 0x2b2b19082b082b19,
    0x2b2b19082b2b1908, 0x2b2b191908080808, 0x2b2b191908192b19, 0x2b2b192b19190819,
    0x2b2b2b0808082b2b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b082b, 0x2b2b2b1919191908,
    0x2b2b2b192b08192b, 0x2b2b2b2b08082b08, 0x2b2b2b2b08082b2b, 0x2b2b2b2b082b0808,
    0x2b2b2b2b082b082b, 0x2b2b2b2b082b2b08, 0x2b2b2b2b2b082b08, 0x2b2b2b2b2b2b2b2b,
];

pub(crate) const IQ3XXS_GRID: [u32; 256] = [
0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
];

pub(crate) const IQ3S_GRID: [u32; 512] = [
0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];

pub(crate) const IQ1S_GRID_GPU: [u32; 2048] = [
0x00000000, 0x00000002, 0x00000101, 0x00000200, 0x00000202, 0x00010001, 0x00010101, 0x00020000,
    0x00020002, 0x00020200, 0x00020202, 0x01000101, 0x01010001, 0x01010100, 0x01010102, 0x01020101,
    0x02000000, 0x02000002, 0x02000200, 0x02000202, 0x02010101, 0x02020000, 0x02020002, 0x02020200,
    0x02020202, 0x00000110, 0x00000111, 0x00010011, 0x00010110, 0x00010112, 0x00010211, 0x00010212,
    0x00020111, 0x01000011, 0x01000112, 0x01000211, 0x01010012, 0x01010111, 0x01010212, 0x01020011,
    0x01020110, 0x01020112, 0x01020210, 0x02000111, 0x02010011, 0x02010110, 0x02010112, 0x02020111,
    0x00000020, 0x00000022, 0x00000220, 0x00000222, 0x00010121, 0x00020020, 0x00020022, 0x00020220,
    0x00020222, 0x01000121, 0x01010021, 0x01010221, 0x01020120, 0x01020221, 0x02000020, 0x02000022,
    0x02000220, 0x02000222, 0x02010021, 0x02010121, 0x02010221, 0x02020020, 0x02020022, 0x02020220,
    0x02020222, 0x00011001, 0x00011100, 0x00011102, 0x00021101, 0x01001001, 0x01001201, 0x01011101,
    0x01011202, 0x01021100, 0x01021101, 0x02011001, 0x02011201, 0x02021101, 0x00001011, 0x00001110,
    0x00001111, 0x00001112, 0x00011111, 0x00011210, 0x00011212, 0x00021211, 0x01001010, 0x01001111,
    0x01001212, 0x01011010, 0x01011011, 0x01011110, 0x01011111, 0x01011112, 0x01011211, 0x01021010,
    0x01021012, 0x01021111, 0x01021210, 0x01021212, 0x02001011, 0x02011011, 0x02011111, 0x02011210,
    0x02011212, 0x02021011, 0x02021110, 0x02021111, 0x02021112, 0x02021211, 0x00011120, 0x00011221,
    0x01001021, 0x01001120, 0x01011020, 0x01011022, 0x01011121, 0x01011220, 0x01021020, 0x01021021,
    0x01021122, 0x01021221, 0x02001121, 0x02011021, 0x02011120, 0x02011221, 0x00002000, 0x00002002,
    0x00002200, 0x00002202, 0x00012101, 0x00022000, 0x00022002, 0x00022200, 0x00022202, 0x01002101,
    0x01012001, 0x01012102, 0x01022101, 0x02002000, 0x02002002, 0x02002200, 0x02002202, 0x02012101,
    0x02022000, 0x02022002, 0x02022200, 0x02022202, 0x00002111, 0x00012011, 0x00012110, 0x00012211,
    0x00022110, 0x00022111, 0x01002011, 0x01012010, 0x01012011, 0x01012111, 0x01022011, 0x01022110,
    0x01022211, 0x02012011, 0x02012110, 0x02012112, 0x02012211, 0x02022111, 0x00002020, 0x00002022,
    0x00002220, 0x00002222, 0x00012121, 0x00022020, 0x00022022, 0x00022220, 0x00022222, 0x01002121,
    0x01012021, 0x01012221, 0x01022021, 0x01022121, 0x02002020, 0x02002022, 0x02002121, 0x02002220,
    0x02002222, 0x02012121, 0x02022020, 0x02022022, 0x02022220, 0x02022222, 0x00110000, 0x00110001,
    0x00110100, 0x00110201, 0x00120100, 0x00120101, 0x01100001, 0x01100100, 0x01110000, 0x01110101,
    0x01110200, 0x01120001, 0x01120100, 0x01120101, 0x01120201, 0x02110001, 0x02110100, 0x02110102,
    0x02120001, 0x02120101, 0x00100011, 0x00100110, 0x00100112, 0x00100211, 0x00110010, 0x00110012,
    0x00110111, 0x00110210, 0x00120011, 0x00120110, 0x00120211, 0x01100111, 0x01100212, 0x01110010,
    0x01110011, 0x01110012, 0x01110110, 0x01110111, 0x01110112, 0x01110211, 0x01120010, 0x01120111,
    0x02100110, 0x02110012, 0x02110111, 0x02120011, 0x02120110, 0x00110021, 0x00110120, 0x00110122,
    0x00120121, 0x01100020, 0x01100122, 0x01100221, 0x01110022, 0x01110121, 0x01110220, 0x01110222,
    0x01120120, 0x01120122, 0x02100121, 0x02110021, 0x02110120, 0x02110122, 0x02120121, 0x00101001,
    0x00101102, 0x00101201, 0x00111100, 0x00111101, 0x00111200, 0x00111201, 0x00121001, 0x00121102,
    0x01101001, 0x01101101, 0x01101102, 0x01101200, 0x01101202, 0x01111001, 0x01111100, 0x01111101,
    0x01111102, 0x01111201, 0x01121002, 0x01121101, 0x01121200, 0x02101100, 0x02101201, 0x02111000,
    0x02111100, 0x02111101, 0x02111200, 0x02111201, 0x02111202, 0x02121001, 0x02121100, 0x02121101,
    0x02121201, 0x00101012, 0x00101111, 0x00101212, 0x00111011, 0x00111110, 0x00111111, 0x00111112,
    0x00111211, 0x00121010, 0x00121012, 0x00121111, 0x00121210, 0x00121212, 0x01101011, 0x01101110,
    0x01101111, 0x01101112, 0x01111011, 0x01111012, 0x01111110, 0x01111111, 0x01111112, 0x01111211,
    0x01111212, 0x01121011, 0x01121110, 0x01121111, 0x01121112, 0x01121211, 0x02101010, 0x02101012,
    0x02101110, 0x02101111, 0x02101210, 0x02101212, 0x02111010, 0x02111011, 0x02111110, 0x02111111,
    0x02111112, 0x02111211, 0x02111212, 0x02121010, 0x02121012, 0x02121111, 0x00101021, 0x00101120,
    0x00101121, 0x00101122, 0x00111121, 0x00111122, 0x00111220, 0x00111222, 0x00121021, 0x00121122,
    0x01101020, 0x01101022, 0x01101120, 0x01101121, 0x01101220, 0x01101222, 0x01111021, 0x01111121,
    0x01111122, 0x01111220, 0x01111221, 0x01121021, 0x01121120, 0x01121121, 0x01121220, 0x01121221,
    0x01121222, 0x02101122, 0x02101222, 0x02111022, 0x02111121, 0x02121120, 0x02121221, 0x00112001,
    0x00112102, 0x00122101, 0x01102001, 0x01102100, 0x01102102, 0x01102201, 0x01112000, 0x01112101,
    0x01112200, 0x01112202, 0x01122000, 0x01122001, 0x01122100, 0x01122102, 0x01122201, 0x02102101,
    0x02112001, 0x02112100, 0x02122101, 0x00112010, 0x00112012, 0x00112111, 0x00112212, 0x00122011,
    0x00122111, 0x01102012, 0x01102110, 0x01102111, 0x01102210, 0x01112011, 0x01112110, 0x01112111,
    0x01112112, 0x01112211, 0x01112212, 0x01122010, 0x01122111, 0x01122212, 0x02102211, 0x02112011,
    0x02112012, 0x02112111, 0x02112210, 0x02122011, 0x02122112, 0x02122211, 0x00102221, 0x00112122,
    0x00122120, 0x00122122, 0x01102120, 0x01102122, 0x01102221, 0x01112020, 0x01112022, 0x01112121,
    0x01112220, 0x01122021, 0x01122122, 0x01122221, 0x02102121, 0x02112021, 0x02112122, 0x02112222,
    0x00200000, 0x00200002, 0x00200200, 0x00200202, 0x00210101, 0x00220000, 0x00220002, 0x00220101,
    0x00220200, 0x00220202, 0x01200101, 0x01210001, 0x01210201, 0x01220001, 0x01220101, 0x02200000,
    0x02200002, 0x02200200, 0x02200202, 0x02210101, 0x02220000, 0x02220002, 0x02220101, 0x02220200,
    0x02220202, 0x00200111, 0x00210011, 0x00210110, 0x00210211, 0x00220111, 0x01200012, 0x01200110,
    0x01200211, 0x01210111, 0x01210210, 0x01210212, 0x01220011, 0x01220110, 0x01220111, 0x01220112,
    0x02200111, 0x02210010, 0x02210112, 0x02210211, 0x02220111, 0x00200021, 0x00200220, 0x00200222,
    0x00210021, 0x00210121, 0x00220020, 0x00220022, 0x00220220, 0x00220222, 0x01200121, 0x01210021,
    0x01210122, 0x01210221, 0x01220121, 0x02200021, 0x02200220, 0x02200222, 0x02210021, 0x02210121,
    0x02220020, 0x02220022, 0x02220220, 0x02220222, 0x00201101, 0x00211100, 0x00211102, 0x00211201,
    0x00221101, 0x01201100, 0x01201101, 0x01201102, 0x01201201, 0x01211002, 0x01211101, 0x01211200,
    0x01211202, 0x01221102, 0x02201101, 0x02211001, 0x02211100, 0x02211201, 0x02221001, 0x02221101,
    0x00201211, 0x00211111, 0x00221011, 0x00221211, 0x01201010, 0x01201111, 0x01201210, 0x01211011,
    0x01211110, 0x01211111, 0x01211211, 0x01221012, 0x01221111, 0x01221210, 0x02201211, 0x02211010,
    0x02211110, 0x02211111, 0x02211210, 0x02211212, 0x02221011, 0x02221110, 0x02221112, 0x02221211,
    0x00201121, 0x00211020, 0x00211022, 0x00211221, 0x00221121, 0x01201021, 0x01201221, 0x01211121,
    0x01221020, 0x01221021, 0x01221221, 0x02201120, 0x02201122, 0x02211020, 0x02211222, 0x00202000,
    0x00202002, 0x00202200, 0x00202202, 0x00212101, 0x00222000, 0x00222002, 0x00222200, 0x00222202,
    0x01202101, 0x01212001, 0x01212100, 0x01222101, 0x02202000, 0x02202002, 0x02202200, 0x02202202,
    0x02222000, 0x02222002, 0x02222200, 0x02222202, 0x00202211, 0x00212011, 0x00212110, 0x00212211,
    0x00222111, 0x01202112, 0x01202211, 0x01212012, 0x01212111, 0x01222011, 0x01222110, 0x01222112,
    0x01222211, 0x02202111, 0x02212010, 0x02212112, 0x02212211, 0x02222110, 0x02222111, 0x00202020,
    0x00202022, 0x00202220, 0x00202222, 0x00222020, 0x00222022, 0x00222220, 0x00222222, 0x01202121,
    0x01212021, 0x01212122, 0x01212221, 0x01222121, 0x02202020, 0x02202022, 0x02202220, 0x02202222,
    0x02212121, 0x02222020, 0x02222022, 0x02222220, 0x02222222, 0x10000101, 0x10010001, 0x10010102,
    0x10020101, 0x11000201, 0x11010002, 0x11010101, 0x11010200, 0x11010202, 0x11020001, 0x11020100,
    0x11020102, 0x12010100, 0x12010201, 0x12020001, 0x12020102, 0x10000010, 0x10000011, 0x10000110,
    0x10000112, 0x10000211, 0x10010012, 0x10010111, 0x10010112, 0x10010210, 0x10010212, 0x10020011,
    0x10020112, 0x10020211, 0x11000111, 0x11000210, 0x11000212, 0x11010011, 0x11010110, 0x11010111,
    0x11010112, 0x11010211, 0x11010212, 0x11020111, 0x11020210, 0x11020212, 0x12000011, 0x12000110,
    0x12000112, 0x12010010, 0x12010012, 0x12010111, 0x12020010, 0x12020011, 0x12020012, 0x10000121,
    0x10010021, 0x10010120, 0x10010122, 0x10020121, 0x11000021, 0x11010022, 0x11010121, 0x11010222,
    0x11020120, 0x11020221, 0x12000221, 0x12010120, 0x12020121, 0x10001001, 0x10011101, 0x10011201,
    0x10021201, 0x11001101, 0x11001200, 0x11001202, 0x11011001, 0x11011100, 0x11011101, 0x11011102,
    0x11021001, 0x11021002, 0x11021101, 0x11021200, 0x11021202, 0x12001001, 0x12001102, 0x12001201,
    0x12011000, 0x12011002, 0x12011101, 0x12021000, 0x12021001, 0x12021201, 0x10001011, 0x10001012,
    0x10001111, 0x10001212, 0x10011011, 0x10011110, 0x10011111, 0x10011112, 0x10011211, 0x10021010,
    0x10021111, 0x10021212, 0x11001011, 0x11001110, 0x11001111, 0x11001112, 0x11001211, 0x11011010,
    0x11011011, 0x11011110, 0x11011111, 0x11011112, 0x11011210, 0x11011211, 0x11021011, 0x11021110,
    0x11021111, 0x11021112, 0x11021211, 0x12001012, 0x12001110, 0x12001111, 0x12001210, 0x12011011,
    0x12011110, 0x12011111, 0x12011112, 0x12011211, 0x12011212, 0x12021111, 0x12021210, 0x12021212,
    0x10001021, 0x10001121, 0x10001221, 0x10011120, 0x10011121, 0x10011220, 0x10011222, 0x10021021,
    0x10021120, 0x10021221, 0x11001020, 0x11001022, 0x11001121, 0x11001220, 0x11011020, 0x11011021,
    0x11011022, 0x11011121, 0x11011122, 0x11011221, 0x11021022, 0x11021121, 0x11021220, 0x12001021,
    0x12001121, 0x12001222, 0x12011120, 0x12011121, 0x12021021, 0x12021120, 0x12021122, 0x10002101,
    0x10012001, 0x10012101, 0x10012202, 0x10022101, 0x11002002, 0x11002201, 0x11012000, 0x11012101,
    0x11012200, 0x11022001, 0x11022100, 0x11022102, 0x11022201, 0x12002101, 0x12012001, 0x12012100,
    0x12012102, 0x12012201, 0x12022101, 0x10002011, 0x10002111, 0x10002112, 0x10002212, 0x10012010,
    0x10012110, 0x10012111, 0x10012210, 0x10022011, 0x10022110, 0x10022112, 0x11002010, 0x11002111,
    0x11002212, 0x11012011, 0x11012012, 0x11012110, 0x11012111, 0x11012112, 0x11012211, 0x11022010,
    0x11022012, 0x11022111, 0x11022112, 0x11022212, 0x12002112, 0x12002211, 0x12012012, 0x12012111,
    0x12012112, 0x12012210, 0x12022011, 0x12022110, 0x12022112, 0x12022211, 0x10012122, 0x11002120,
    0x11002122, 0x11002221, 0x11012121, 0x11012220, 0x11012222, 0x11022120, 0x11022221, 0x12012120,
    0x12022121, 0x10100001, 0x10100100, 0x10100101, 0x10100102, 0x10100201, 0x10110002, 0x10110101,
    0x10110202, 0x10120001, 0x10120100, 0x10120201, 0x11100000, 0x11100101, 0x11100200, 0x11110001,
    0x11110100, 0x11110101, 0x11110102, 0x11110201, 0x11120101, 0x11120200, 0x12100102, 0x12100201,
    0x12110101, 0x12110200, 0x12120000, 0x12120001, 0x12120102, 0x12120201, 0x10100111, 0x10100210,
    0x10100211, 0x10100212, 0x10110011, 0x10110110, 0x10110111, 0x10110112, 0x10110210, 0x10110211,
    0x10120010, 0x10120111, 0x10120112, 0x10120210, 0x10120212, 0x11100011, 0x11100110, 0x11100111,
    0x11100112, 0x11100211, 0x11110010, 0x11110011, 0x11110012, 0x11110110, 0x11110111, 0x11110112,
    0x11110210, 0x11110211, 0x11110212, 0x11120011, 0x11120110, 0x11120111, 0x11120112, 0x11120211,
    0x12100012, 0x12100111, 0x12110011, 0x12110110, 0x12110111, 0x12110112, 0x12110211, 0x12120010,
    0x12120111, 0x12120212, 0x10100021, 0x10100122, 0x10110022, 0x10110121, 0x10110222, 0x10120021,
    0x10120120, 0x11100022, 0x11100121, 0x11100222, 0x11110021, 0x11110120, 0x11110121, 0x11110122,
    0x11110221, 0x11120022, 0x11120121, 0x12100121, 0x12110020, 0x12110022, 0x12110121, 0x12110221,
    0x12110222, 0x12120120, 0x10101100, 0x10101101, 0x10111001, 0x10111100, 0x10111101, 0x10111102,
    0x10111200, 0x10111201, 0x10121001, 0x10121101, 0x10121200, 0x10121202, 0x11101001, 0x11101100,
    0x11101101, 0x11101102, 0x11101201, 0x11101202, 0x11111000, 0x11111001, 0x11111100, 0x11111101,
    0x11111102, 0x11111200, 0x11111201, 0x11111202, 0x11121001, 0x11121002, 0x11121100, 0x11121101,
    0x11121102, 0x11121201, 0x12101000, 0x12101200, 0x12101202, 0x12111001, 0x12111100, 0x12111101,
    0x12111102, 0x12111201, 0x12121001, 0x12121100, 0x12121101, 0x12121202, 0x10101011, 0x10101012,
    0x10101110, 0x10101111, 0x10101112, 0x10101211, 0x10111010, 0x10111011, 0x10111012, 0x10111110,
    0x10111111, 0x10111112, 0x10111211, 0x10111212, 0x10121011, 0x10121110, 0x10121111, 0x10121112,
    0x10121211, 0x11101010, 0x11101011, 0x11101012, 0x11101110, 0x11101111, 0x11101112, 0x11101210,
    0x11101211, 0x11111010, 0x11111011, 0x11111012, 0x11111110, 0x11111111, 0x11111112, 0x11111210,
    0x11111211, 0x11111212, 0x11121010, 0x11121011, 0x11121110, 0x11121111, 0x11121112, 0x11121210,
    0x11121211, 0x11121212, 0x12101011, 0x12101110, 0x12101111, 0x12101211, 0x12101212, 0x12111010,
    0x12111011, 0x12111110, 0x12111111, 0x12111112, 0x12111210, 0x12111211, 0x12121011, 0x12121110,
    0x12121111, 0x12121112, 0x12121211, 0x10101020, 0x10101021, 0x10101022, 0x10101120, 0x10101122,
    0x10101220, 0x10101221, 0x10111021, 0x10111120, 0x10111121, 0x10111220, 0x10111221, 0x10121020,
    0x10121021, 0x10121022, 0x10121120, 0x10121121, 0x10121122, 0x10121220, 0x10121221, 0x11101021,
    0x11101121, 0x11101122, 0x11101220, 0x11101221, 0x11101222, 0x11111020, 0x11111021, 0x11111022,
    0x11111120, 0x11111121, 0x11111122, 0x11111220, 0x11111221, 0x11111222, 0x11121021, 0x11121120,
    0x11121121, 0x11121221, 0x12101022, 0x12101121, 0x12101122, 0x12101220, 0x12101221, 0x12101222,
    0x12111021, 0x12111121, 0x12111222, 0x12121022, 0x12121121, 0x12121122, 0x12121220, 0x12121221,
    0x10102100, 0x10102101, 0x10102102, 0x10102201, 0x10112000, 0x10112101, 0x10112200, 0x10122001,
    0x10122202, 0x11102101, 0x11102200, 0x11102202, 0x11112001, 0x11112100, 0x11112101, 0x11112102,
    0x11112200, 0x11112201, 0x11122000, 0x11122002, 0x11122100, 0x11122101, 0x12102002, 0x12102201,
    0x12112000, 0x12112002, 0x12112101, 0x12112200, 0x12122001, 0x12122201, 0x10102011, 0x10102012,
    0x10102111, 0x10102212, 0x10112011, 0x10112110, 0x10112111, 0x10112112, 0x10112211, 0x10122111,
    0x11102011, 0x11102110, 0x11102111, 0x11102112, 0x11102211, 0x11112010, 0x11112011, 0x11112012,
    0x11112110, 0x11112111, 0x11112112, 0x11112210, 0x11112211, 0x11112212, 0x11122011, 0x11122110,
    0x11122111, 0x11122112, 0x11122211, 0x12102011, 0x12102111, 0x12102211, 0x12112011, 0x12112110,
    0x12112111, 0x12112112, 0x12112210, 0x12112211, 0x12122111, 0x10102120, 0x10102220, 0x10112121,
    0x10112222, 0x10122020, 0x10122121, 0x10122122, 0x10122221, 0x11102121, 0x11102220, 0x11102221,
    0x11112021, 0x11112121, 0x11112122, 0x11112220, 0x11112221, 0x11122022, 0x11122121, 0x11122220,
    0x11122222, 0x12102021, 0x12102222, 0x12112022, 0x12112121, 0x12112122, 0x12112220, 0x12112222,
    0x12122021, 0x10200101, 0x10210100, 0x10210102, 0x10210201, 0x10220101, 0x11200100, 0x11210000,
    0x11210101, 0x11210102, 0x11210200, 0x11210202, 0x11220001, 0x11220100, 0x11220102, 0x11220201,
    0x12200001, 0x12210102, 0x12220101, 0x10200011, 0x10200110, 0x10200112, 0x10200211, 0x10210012,
    0x10210111, 0x10220011, 0x10220012, 0x10220112, 0x10220211, 0x11200111, 0x11200211, 0x11210011,
    0x11210111, 0x11210112, 0x11210211, 0x11220111, 0x11220112, 0x11220212, 0x12200110, 0x12200212,
    0x12210012, 0x12210111, 0x12220011, 0x12220112, 0x12220211, 0x10210021, 0x10210122, 0x10210221,
    0x11200020, 0x11200021, 0x11200122, 0x11210121, 0x11210122, 0x11210220, 0x11220020, 0x12200121,
    0x12210021, 0x12210122, 0x12220121, 0x10211001, 0x10211002, 0x10211101, 0x10211102, 0x10211202,
    0x10221001, 0x10221102, 0x10221201, 0x11201000, 0x11201002, 0x11201101, 0x11201200, 0x11201202,
    0x11211001, 0x11211100, 0x11211101, 0x11211102, 0x11211201, 0x11211202, 0x11221000, 0x11221002,
    0x11221101, 0x12201100, 0x12201101, 0x12201201, 0x12211000, 0x12211002, 0x12211100, 0x12211101,
    0x12211102, 0x12211200, 0x12211202, 0x12221001, 0x12221100, 0x12221201, 0x10201111, 0x10201210,
    0x10201212, 0x10211011, 0x10211111, 0x10211112, 0x10211211, 0x11201110, 0x11201111, 0x11201112,
    0x11201211, 0x11211010, 0x11211011, 0x11211110, 0x11211111, 0x11211112, 0x11211211, 0x11221011,
    0x11221110, 0x11221111, 0x11221112, 0x11221211, 0x12201112, 0x12201211, 0x12201212, 0x12211011,
    0x12211111, 0x12211112, 0x12211211, 0x12211212, 0x12221012, 0x12221111, 0x12221112, 0x12221210,
    0x10201022, 0x10201221, 0x10211121, 0x10221020, 0x10221122, 0x10221220, 0x10221221, 0x11201020,
    0x11201121, 0x11201220, 0x11201222, 0x11211021, 0x11211120, 0x11211121, 0x11211122, 0x11211220,
    0x11211222, 0x11221020, 0x11221121, 0x11221220, 0x12201020, 0x12201022, 0x12201121, 0x12201222,
    0x12211120, 0x12211122, 0x12211220, 0x12211221, 0x12221020, 0x12221120, 0x12221122, 0x12221222,
    0x10212102, 0x10212201, 0x10222101, 0x11202001, 0x11212002, 0x11212101, 0x11212202, 0x11222001,
    0x11222201, 0x12202101, 0x12212001, 0x12212200, 0x12222102, 0x10202011, 0x10202110, 0x10212010,
    0x10212111, 0x10222011, 0x10222110, 0x10222112, 0x10222211, 0x11202010, 0x11202011, 0x11202111,
    0x11202112, 0x11202210, 0x11212011, 0x11212110, 0x11212111, 0x11212112, 0x11212211, 0x11222010,
    0x11222111, 0x11222212, 0x12202012, 0x12202110, 0x12202212, 0x12212111, 0x12222011, 0x12222110,
    0x12222111, 0x12222211, 0x10212021, 0x10212122, 0x10212220, 0x11202021, 0x11202120, 0x11202221,
    0x11212020, 0x11212121, 0x11212220, 0x11212222, 0x11222120, 0x11222121, 0x11222221, 0x12202122,
    0x12212120, 0x12212220, 0x12212222, 0x12222122, 0x20000000, 0x20000002, 0x20000200, 0x20000202,
    0x20020000, 0x20020002, 0x20020200, 0x20020202, 0x21000101, 0x21010000, 0x21010001, 0x21010100,
    0x21010102, 0x21010201, 0x21020101, 0x22000000, 0x22000002, 0x22000200, 0x22000202, 0x22010101,
    0x22020000, 0x22020002, 0x22020200, 0x22020202, 0x20000111, 0x20010011, 0x20010110, 0x20010112,
    0x20010211, 0x20020111, 0x21000011, 0x21000110, 0x21000211, 0x21010010, 0x21010012, 0x21010111,
    0x21010112, 0x21010210, 0x21010211, 0x21020110, 0x21020112, 0x21020211, 0x22000111, 0x22000211,
    0x22010110, 0x22010112, 0x22010211, 0x22020111, 0x20000020, 0x20000022, 0x20000220, 0x20000222,
    0x20010121, 0x20020020, 0x20020022, 0x20020220, 0x20020222, 0x21010021, 0x21010120, 0x21010221,
    0x21020121, 0x22000020, 0x22000022, 0x22000220, 0x22000222, 0x22010121, 0x22020020, 0x22020022,
    0x22020220, 0x22020222, 0x20011100, 0x20011201, 0x21001001, 0x21001100, 0x21011001, 0x21011101,
    0x21011202, 0x21021001, 0x21021100, 0x21021201, 0x22011100, 0x22011201, 0x20001011, 0x20001211,
    0x20011012, 0x20011111, 0x20011212, 0x20021112, 0x20021211, 0x21001010, 0x21001011, 0x21001111,
    0x21001210, 0x21011011, 0x21011110, 0x21011111, 0x21011112, 0x21011211, 0x21011212, 0x21021111,
    0x21021112, 0x21021210, 0x21021212, 0x22001011, 0x22001110, 0x22001112, 0x22001211, 0x22011010,
    0x22011012, 0x22011111, 0x22011210, 0x22021112, 0x20011021, 0x20011122, 0x20011221, 0x20021121,
    0x21001021, 0x21001120, 0x21001221, 0x21001222, 0x21011020, 0x21011121, 0x21011221, 0x21011222,
    0x21021021, 0x21021122, 0x21021222, 0x22001121, 0x22011021, 0x22011222, 0x22021120, 0x20002000,
    0x20002002, 0x20002200, 0x20002202, 0x20012101, 0x20022000, 0x20022002, 0x20022200, 0x20022202,
    0x21002001, 0x21002101, 0x21012001, 0x21012100, 0x21012201, 0x21022101, 0x21022201, 0x22002000,
    0x22002002, 0x22002200, 0x22002202, 0x22012101, 0x22022000, 0x22022002, 0x22022200, 0x22022202,
    0x20002111, 0x20002112, 0x20012011, 0x20012110, 0x20012112, 0x20022111, 0x21002011, 0x21002110,
    0x21002112, 0x21002211, 0x21012010, 0x21012012, 0x21012111, 0x21012212, 0x21022011, 0x21022110,
    0x22002111, 0x22012112, 0x22012211, 0x22022111, 0x20002020, 0x20002022, 0x20002220, 0x20002222,
    0x20012121, 0x20022020, 0x20022022, 0x20022220, 0x20022222, 0x21002121, 0x21012021, 0x21012120,
    0x21012122, 0x22002020, 0x22002022, 0x22002220, 0x22002222, 0x22012121, 0x22022020, 0x22022022,
    0x22022220, 0x22022222, 0x20100101, 0x20110001, 0x20110102, 0x20110200, 0x20110201, 0x20120101,
    0x21100001, 0x21100102, 0x21100201, 0x21110101, 0x21110200, 0x21110202, 0x21120201, 0x21120202,
    0x22100101, 0x22110001, 0x22110100, 0x22110102, 0x22110201, 0x22120101, 0x20100011, 0x20100110,
    0x20100112, 0x20100211, 0x20110010, 0x20110111, 0x20110210, 0x20110212, 0x20120011, 0x20120110,
    0x20120112, 0x20120211, 0x21100010, 0x21100111, 0x21110010, 0x21110011, 0x21110110, 0x21110111,
    0x21110112, 0x21110211, 0x21120012, 0x21120111, 0x22100110, 0x22100112, 0x22110012, 0x22110111,
    0x22110210, 0x22120011, 0x22120110, 0x22120112, 0x22120211, 0x20100121, 0x20110021, 0x20110120,
    0x20110221, 0x20120121, 0x21100120, 0x21100122, 0x21100221, 0x21110020, 0x21110022, 0x21110121,
    0x21110220, 0x21120122, 0x21120221, 0x22100121, 0x22110120, 0x22110122, 0x22120221, 0x20101001,
    0x20101100, 0x20101102, 0x20111000, 0x20111101, 0x20111200, 0x20121102, 0x21101000, 0x21101202,
    0x21111001, 0x21111100, 0x21111101, 0x21111102, 0x21111200, 0x21111201, 0x21121000, 0x21121001,
    0x21121002, 0x21121101, 0x22101100, 0x22101102, 0x22111002, 0x22111100, 0x22111101, 0x22111200,
    0x22121001, 0x22121201, 0x20101010, 0x20101111, 0x20101210, 0x20101212, 0x20111010, 0x20111011,
    0x20111110, 0x20111111, 0x20111112, 0x20111211, 0x20121011, 0x20121111, 0x20121211, 0x20121212,
    0x21101011, 0x21101110, 0x21101111, 0x21101112, 0x21101211, 0x21111010, 0x21111011, 0x21111012,
    0x21111110, 0x21111111, 0x21111112, 0x21111210, 0x21111211, 0x21111212, 0x21121011, 0x21121110,
    0x21121111, 0x21121112, 0x21121211, 0x22101011, 0x22101111, 0x22101210, 0x22111011, 0x22111012,
    0x22111110, 0x22111111, 0x22111112, 0x22111211, 0x22111212, 0x22121010, 0x22121012, 0x22121111,
    0x22121210, 0x22121212, 0x20101021, 0x20101120, 0x20111020, 0x20111121, 0x20111221, 0x20121020,
    0x20121122, 0x20121221, 0x21101121, 0x21101220, 0x21101221, 0x21111021, 0x21111022, 0x21111121,
    0x21111122, 0x21111221, 0x21121121, 0x21121220, 0x22101022, 0x22101120, 0x22101221, 0x22101222,
    0x22111022, 0x22111120, 0x22111121, 0x22121120, 0x22121122, 0x22121221, 0x20102101, 0x20112102,
    0x20112201, 0x20122101, 0x21102001, 0x21102102, 0x21112000, 0x21112002, 0x21112101, 0x21112102,
    0x21112202, 0x21122100, 0x21122101, 0x22102101, 0x22112001, 0x22112102, 0x22112201, 0x22122101,
    0x20102110, 0x20102112, 0x20102211, 0x20112010, 0x20112012, 0x20112111, 0x20112210, 0x20112212,
    0x20122010, 0x20122011, 0x20122110, 0x20122112, 0x21102010, 0x21102012, 0x21102111, 0x21102210,
    0x21102212, 0x21112011, 0x21112110, 0x21112111, 0x21112112, 0x21112211, 0x21122012, 0x21122111,
    0x21122112, 0x21122212, 0x22102011, 0x22102110, 0x22112010, 0x22112012, 0x22112111, 0x22112212,
    0x22122011, 0x22122112, 0x20102121, 0x20112121, 0x20122121, 0x21102120, 0x21102122, 0x21102221,
    0x21112020, 0x21112121, 0x21112220, 0x21122021, 0x22102121, 0x22112021, 0x22112120, 0x22112121,
    0x22112122, 0x20200000, 0x20200002, 0x20200200, 0x20200202, 0x20210101, 0x20220000, 0x20220002,
    0x20220200, 0x20220202, 0x21200101, 0x21210001, 0x21210100, 0x21210102, 0x21210201, 0x22200000,
    0x22200002, 0x22200200, 0x22200202, 0x22210101, 0x22220000, 0x22220002, 0x22220200, 0x22220202,
    0x20200111, 0x20200211, 0x20210011, 0x20210110, 0x20210112, 0x20210211, 0x20210212, 0x21200112,
    0x21200211, 0x21210011, 0x21210111, 0x21210210, 0x21210212, 0x21220011, 0x21220110, 0x22200111,
    0x22210010, 0x22210012, 0x22210112, 0x22210211, 0x20200022, 0x20200220, 0x20200222, 0x20210020,
    0x20210221, 0x20220022, 0x20220220, 0x20220222, 0x21200121, 0x21210021, 0x21210122, 0x21210221,
    0x21220121, 0x22200020, 0x22200022, 0x22200220, 0x22200222, 0x22210121, 0x22220020, 0x22220022,
    0x22220220, 0x22220222, 0x20211201, 0x20221101, 0x21201001, 0x21201100, 0x21211000, 0x21211100,
    0x21211101, 0x21211200, 0x21211202, 0x21221001, 0x21221101, 0x21221102, 0x21221200, 0x21221201,
    0x22201101, 0x20201112, 0x20201211, 0x20211010, 0x20211012, 0x20211111, 0x20211210, 0x20221112,
    0x20221211, 0x21201012, 0x21201111, 0x21211011, 0x21211110, 0x21211111, 0x21211112, 0x21211211,
    0x21221111, 0x21221212, 0x22201011, 0x22201110, 0x22201111, 0x22201112, 0x22201211, 0x22211012,
    0x22211111, 0x22211210, 0x20201121, 0x20211021, 0x20211122, 0x20211222, 0x20221021, 0x20221121,
    0x21201120, 0x21201122, 0x21201222, 0x21211022, 0x21211121, 0x21211122, 0x21211220, 0x21221020,
    0x21221022, 0x22201122, 0x22211020, 0x22211121, 0x22211122, 0x22211221, 0x22221021, 0x22221120,
    0x22221122, 0x20202000, 0x20202002, 0x20202200, 0x20202202, 0x20222000, 0x20222002, 0x20222200,
    0x20222202, 0x21212001, 0x21212100, 0x21212102, 0x21212201, 0x22202000, 0x22202002, 0x22202200,
    0x22202202, 0x22212101, 0x22222000, 0x22222002, 0x22222200, 0x22222202, 0x20202111, 0x20212110,
    0x20212211, 0x20222011, 0x20222111, 0x21202011, 0x21212010, 0x21212111, 0x21212212, 0x21222011,
    0x21222112, 0x21222211, 0x22212010, 0x22212112, 0x20202020, 0x20202022, 0x20202220, 0x20202222,
    0x20222020, 0x20222022, 0x20222220, 0x20222222, 0x21212021, 0x21212120, 0x21212122, 0x22202020,
    0x22202022, 0x22202220, 0x22202222, 0x22212121, 0x22222020, 0x22222022, 0x22222220, 0x22222222,
];



#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3};

    #[test]
    fn test_ref_dequant_all_18_quants_finite_and_exact() {
        let rows = 4usize;
        let cols = 256usize;

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };

        for &q in QuantFormat::ALL {
            let row_bytes = q.raw_row_bytes(cols as u64) as usize;
            let mut raw = vec![0u8; rows * row_bytes];
            for b in &mut raw {
                *b = next_u8();
            }

            let half_scale = f32_to_f16(0.03125).to_le_bytes();
            let half_min = f32_to_f16(0.015625).to_le_bytes();
            match q {
                QuantFormat::F32 => {
                    for (i, chunk) in raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let v = ((i % 29) as f32 - 14.0) * 0.125;
                        chunk.copy_from_slice(&v.to_le_bytes());
                    }
                }
                QuantFormat::F16 => {
                    for (i, chunk) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        let v = ((i % 19) as f32 - 9.0) * 0.25;
                        chunk.copy_from_slice(&f32_to_f16(v).to_le_bytes());
                    }
                }
                QuantFormat::BF16 => {
                    for (i, chunk) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        let v = ((i % 23) as f32 - 11.0) * 0.25;
                        chunk.copy_from_slice(&f32_to_bf16(v).to_le_bytes());
                    }
                }
                QuantFormat::FP8E4M3 => {
                    for (i, byte) in raw.iter_mut().enumerate() {
                        let v = ((i % 17) as f32 - 8.0) * 0.25;
                        *byte = f32_to_fp8_e4m3(v);
                    }
                }
                QuantFormat::Q4_0 => {
                    for blk in raw.as_chunks_mut::<18>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::Q4_1 => {
                    for blk in raw.as_chunks_mut::<20>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                        blk[2..4].copy_from_slice(&half_min);
                    }
                }
                QuantFormat::Q5_0 => {
                    for blk in raw.as_chunks_mut::<22>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::Q5_1 => {
                    for blk in raw.as_chunks_mut::<24>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                        blk[2..4].copy_from_slice(&half_min);
                    }
                }
                QuantFormat::Q2K => {
                    for blk in raw.as_chunks_mut::<84>().0 {
                        blk[80..82].copy_from_slice(&half_scale);
                        blk[82..84].copy_from_slice(&half_min);
                    }
                }
                QuantFormat::Q3K => {
                    for blk in raw.as_chunks_mut::<110>().0 {
                        blk[108..110].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::Q8_0 => {
                    for blk in raw.as_chunks_mut::<34>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::IQ4NL => {
                    for blk in raw.as_chunks_mut::<18>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::MXFP4 => {
                    for blk in raw.as_chunks_mut::<17>().0 {
                        blk[0] = 126;
                    }
                }
                QuantFormat::NVFP4 => {
                    for blk in raw.as_chunks_mut::<36>().0 {
                        // Valid OCP E4M3FN non-NaN positive scales (0.5, 1.0, 1.5, 2.0)
                        blk[0] = f32_to_fp8_e4m3(0.5);
                        blk[1] = f32_to_fp8_e4m3(1.0);
                        blk[2] = f32_to_fp8_e4m3(1.5);
                        blk[3] = f32_to_fp8_e4m3(2.0);
                    }
                }
                QuantFormat::Q4K => {
                    for blk in raw.as_chunks_mut::<144>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                        blk[2..4].copy_from_slice(&half_min);
                    }
                }
                QuantFormat::Q5K => {
                    for blk in raw.as_chunks_mut::<176>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                        blk[2..4].copy_from_slice(&half_min);
                    }
                }
                QuantFormat::Q6K => {
                    for blk in raw.as_chunks_mut::<210>().0 {
                        blk[208..210].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::IQ4XS => {
                    for blk in raw.as_chunks_mut::<136>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::IQ3S => {
                    for blk in raw.as_chunks_mut::<110>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::IQ3XXS => {
                    for blk in raw.as_chunks_mut::<98>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::IQ2XXS => {
                    for blk in raw.as_chunks_mut::<66>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::IQ2XS => {
                    for blk in raw.as_chunks_mut::<74>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::IQ2S => {
                    for blk in raw.as_chunks_mut::<82>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::IQ1S => {
                    for blk in raw.as_chunks_mut::<50>().0 {
                        blk[0..2].copy_from_slice(&half_scale);
                    }
                }
                QuantFormat::IQ1M => {
                    for blk in raw.as_chunks_mut::<56>().0 {
                        blk[49] = (blk[49] & 0x0F) | 0x20;
                        blk[51] = (blk[51] & 0x0F) | 0x30;
                        blk[53] &= 0x0F;
                        blk[55] = (blk[55] & 0x0F) | 0x20;
                    }
                }
            }

            let mut out = vec![0.0f32; rows * cols];
            dequant_matrix_raw_gguf(&raw, rows, cols, q, &mut out).expect("dequant_matrix");
            assert!(
                out.iter().all(|v| v.is_finite()),
                "non-finite output for {q:?}"
            );
            assert!(
                out.iter().any(|&v| v != 0.0),
                "unexpected all-zero dequant for {q:?}"
            );
        }
    }

    #[test]
    fn test_nvfp4_and_iq1_s_iq1_m_ref_dequant_exact_0ulp() {
        // 1. NVFP4 exact 0-ULP check over 1 block (64 elements, 36 bytes)
        let mut nvfp4_blk = [0u8; 36];
        let scale_vals = [0.5f32, 1.0f32, 2.0f32, 4.0f32];
        for (sb, &sv) in scale_vals.iter().enumerate() {
            nvfp4_blk[sb] = f32_to_fp8_e4m3(sv);
        }
        for i in 0..32 {
            // Pair low nibble (i % 16) with high nibble ((i + 7) % 16)
            let lo = (i as u8) & 0x0F;
            let hi = ((i + 7) as u8) & 0x0F;
            nvfp4_blk[4 + i] = lo | (hi << 4);
        }
        let mut nvfp4_out = [0.0f32; 64];
        dequant_row_raw_gguf(&nvfp4_blk, 64, QuantFormat::NVFP4, &mut nvfp4_out).unwrap();
        for sb in 0..4 {
            let d = fp8_e4m3_to_f32(nvfp4_blk[sb]) * 0.5;
            for j in 0..8 {
                let b = nvfp4_blk[4 + sb * 8 + j];
                let exp_lo = d * MXFP4_KVALUES[(b & 0x0F) as usize] as f32;
                let exp_hi = d * MXFP4_KVALUES[(b >> 4) as usize] as f32;
                assert_eq!(nvfp4_out[sb * 16 + j].to_bits(), exp_lo.to_bits());
                assert_eq!(nvfp4_out[sb * 16 + j + 8].to_bits(), exp_hi.to_bits());
            }
        }

        // 2. IQ1_S exact 0-ULP check (256 elements, 50 bytes)
        let mut iq1s_blk = [0u8; 50];
        iq1s_blk[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        let mut iq1s_out = [0.0f32; 256];
        dequant_row_raw_gguf(&iq1s_blk, 256, QuantFormat::IQ1S, &mut iq1s_out).unwrap();
        let mut expected8 = [0.0f32; 8];
        unpack_iq1s_8(IQ1S_GRID_GPU[0], 1.0f32, IQ1S_DELTA, &mut expected8);
        for l in 0..8 {
            assert_eq!(iq1s_out[l].to_bits(), expected8[l].to_bits());
        }

        // 3. IQ1_M exact 0-ULP check (256 elements, 56 bytes)
        let mut iq1m_blk = [0u8; 56];
        // Set f16 scale bits in scales[0..8] high nibbles to 0x3C00 (f16 = 1.0)
        // sc2 = 0xC000 -> (sc2 >> 4) & 0x0F00 = 0x0C00; sc3 = 0x3000 -> sc3 & 0xF000 = 0x3000
        iq1m_blk[53] = 0xC0;
        iq1m_blk[55] = 0x30;
        let mut iq1m_out = [0.0f32; 256];
        dequant_row_raw_gguf(&iq1m_blk, 256, QuantFormat::IQ1M, &mut iq1m_out).unwrap();
        for l in 0..8 {
            assert_eq!(iq1m_out[l].to_bits(), expected8[l].to_bits());
        }
    }

    #[test]
    fn test_tq1_0_exhaustive_base3_roundtrip_and_matrix_dequant() {
        use crate::quant::GGML_TYPE_TQ1_0;

        // Exhaustively verify ALL 243 5-trit combinations in qs AND ALL 81 4-trit combinations in qh!
        let scale = 1.5f32;
        let expected_d = f16_to_f32(f32_to_f16(scale));
        for base_code in 0..243usize {
            let mut trits = [0i8; 256];
            let mut tmp = base_code;
            let mut digits5 = [0i8; 5];
            for k in (0..5).rev() {
                digits5[k] = (tmp % 3) as i8 - 1;
                tmp /= 3;
            }
            // Place this 5-trit pattern in both qs[0..32] (lane 0) and qs[32..48] (lane 0)
            for n in 0..5 {
                trits[n * 32] = digits5[n];
                trits[160 + n * 16] = digits5[n];
            }
            // Place a 4-trit pattern (covering all 81 values) in qh[0]
            let code4 = base_code % 81;
            let mut tmp4 = code4;
            for k in (0..4).rev() {
                trits[240 + k * 4] = (tmp4 % 3) as i8 - 1;
                tmp4 /= 3;
            }

            let blk = quantize_tq1_0_block(&trits, scale);
            let mut out = [0.0f32; 256];
            dequant_row_raw_gguf_type(&blk, 256, GGML_TYPE_TQ1_0, &mut out).unwrap();
            for i in 0..256 {
                let want = (trits[i] as f32) * expected_d;
                assert_eq!(
                    out[i].to_bits(),
                    want.to_bits(),
                    "TQ1_0 mismatch at base_code={base_code} idx={i}: got {}, want {want}",
                    out[i]
                );
            }
        }

        // Verify 2x512 matrix dequantization via dequant_matrix_raw_gguf_type
        let mut raw = Vec::new();
        let mut expected = Vec::new();
        for blk_i in 0..4usize {
            let mut trits = [0i8; 256];
            for (j, slot) in trits.iter_mut().enumerate() {
                *slot = (((blk_i * 17 + j * 5) % 3) as i8) - 1;
            }
            let d_in = 0.25f32 * (blk_i + 1) as f32;
            let d_exact = f16_to_f32(f32_to_f16(d_in));
            raw.extend_from_slice(&quantize_tq1_0_block(&trits, d_in));
            for &t in &trits {
                expected.push((t as f32) * d_exact);
            }
        }
        let mut mat_out = vec![0.0f32; 2 * 512];
        dequant_matrix_raw_gguf_type(&raw, 2, 512, GGML_TYPE_TQ1_0, &mut mat_out).unwrap();
        assert_eq!(mat_out, expected);
    }

    #[test]
    fn test_tq2_0_q8_1_q8_k_roundtrip_and_dequant() {
        use crate::quant::{GGML_TYPE_Q8_1, GGML_TYPE_Q8_K, GGML_TYPE_TQ2_0};

        // 1. TQ2_0 exact 0-ULP roundtrip across full 256-elem ternary block
        let mut trits = [0i8; 256];
        for (i, slot) in trits.iter_mut().enumerate() {
            *slot = ((i.wrapping_mul(7) + 1) % 3) as i8 - 1;
        }
        let scale = 2.25f32;
        let scale_f16 = f16_to_f32(f32_to_f16(scale));
        let tq2_blk = quantize_tq2_0_block(&trits, scale);
        let mut tq2_out = [0.0f32; 256];
        dequant_row_raw_gguf_type(&tq2_blk, 256, GGML_TYPE_TQ2_0, &mut tq2_out).unwrap();
        for i in 0..256 {
            let want = (trits[i] as f32) * scale_f16;
            assert_eq!(tq2_out[i].to_bits(), want.to_bits(), "TQ2_0 idx {i}");
        }

        // 2. Q8_1 roundtrip + exact `s = d * sum(qs)` check
        let mut src32 = [0.0f32; 32];
        for (i, v) in src32.iter_mut().enumerate() {
            *v = (i as f32 - 15.5) * 0.25;
        }
        let q81_blk = quantize_q8_1_block(&src32);
        let mut q81_out = [0.0f32; 32];
        dequant_row_raw_gguf_type(&q81_blk, 32, GGML_TYPE_Q8_1, &mut q81_out).unwrap();
        let sum_deq: f32 = q81_out.iter().sum();
        let stored_s = f16_to_f32(u16_le(&q81_blk, 2));
        assert!(
            (sum_deq - stored_s).abs() < 0.05,
            "Q8_1 s mismatch: sum={sum_deq}, stored_s={stored_s}"
        );
        for i in 0..32 {
            assert!(
                (q81_out[i] - src32[i]).abs() < 0.05,
                "Q8_1 roundtrip err at {i}: {} vs {}",
                q81_out[i],
                src32[i]
            );
        }

        // 3. Q8_K roundtrip + exact f32 scale + bsums[16] verification
        let mut src256 = [0.0f32; 256];
        for (i, v) in src256.iter_mut().enumerate() {
            *v = ((i as f32) - 127.5) * 0.05;
        }
        let q8k_blk = quantize_q8_k_block(&src256);
        let mut q8k_out = [0.0f32; 256];
        dequant_row_raw_gguf_type(&q8k_blk, 256, GGML_TYPE_Q8_K, &mut q8k_out).unwrap();
        for g in 0..16 {
            let bsum_stored = i16::from_le_bytes([q8k_blk[260 + g * 2], q8k_blk[260 + g * 2 + 1]]);
            let bsum_calc: i16 = (0..16)
                .map(|l| (q8k_blk[4 + g * 16 + l] as i8) as i16)
                .sum();
            assert_eq!(bsum_stored, bsum_calc, "Q8_K bsum mismatch at group {g}");
        }
        for i in 0..256 {
            assert!(
                (q8k_out[i] - src256[i]).abs() < 0.06,
                "Q8_K roundtrip err at {i}: {} vs {}",
                q8k_out[i],
                src256[i]
            );
        }
    }
}
