//! Exact GGUF v3 quantization geometry and IEEE/OCP micro-format bit conversions.

use crate::GgufError;
use oflo_tensor::QuantFormat;
use serde::{Deserialize, Serialize};

/// GGML type ID for `Q8_1` (`32` elements / `36` bytes per block: `d: f16, s: f16, qs[32]`).
pub const GGML_TYPE_Q8_1: u32 = 9;
/// GGML type ID for `Q8_K` (`256` elements / `292` bytes per block: `d: f32, qs[256], bsums[16]`).
pub const GGML_TYPE_Q8_K: u32 = 15;
/// GGML type ID for `TQ1_0` (`256` elements / `54` bytes per block: `qs[48], qh[4], d: f16`).
pub const GGML_TYPE_TQ1_0: u32 = 34;
/// GGML type ID for `TQ2_0` (`256` elements / `66` bytes per block: `qs[64], d: f16`).
pub const GGML_TYPE_TQ2_0: u32 = 35;

/// Extended GGUF quantization enum covering every core [`QuantFormat`] PLUS auxiliary & ternary
/// GGML types (`Q8_1`, `Q8_K`, `TQ1_0`, `TQ2_0`) supported by `oflo-gguf` reference dequantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum ExtendedQuantFormat {
    Core(QuantFormat),
    Q8_1,
    Q8_K,
    TQ1_0,
    TQ2_0,
}

impl ExtendedQuantFormat {
    /// Additional GGUF quant formats beyond `oflo_tensor::QuantFormat`.
    pub const EXTENDED_ONLY: &'static [Self] = &[Self::Q8_1, Self::Q8_K, Self::TQ1_0, Self::TQ2_0];

    /// Maps a raw GGUF `ggml_type` ID to [`ExtendedQuantFormat`].
    #[inline]
    pub const fn from_ggml_type(id: u32) -> Option<Self> {
        if let Some(q) = QuantFormat::from_ggml_type(id) {
            return Some(Self::Core(q));
        }
        match id {
            GGML_TYPE_Q8_1 => Some(Self::Q8_1),
            GGML_TYPE_Q8_K => Some(Self::Q8_K),
            GGML_TYPE_TQ1_0 => Some(Self::TQ1_0),
            GGML_TYPE_TQ2_0 => Some(Self::TQ2_0),
            _ => None,
        }
    }

    /// Canonical GGUF `ggml_type` u32 discriminant.
    #[inline]
    pub const fn ggml_type_id(self) -> u32 {
        match self {
            Self::Core(q) => q as u32,
            Self::Q8_1 => GGML_TYPE_Q8_1,
            Self::Q8_K => GGML_TYPE_Q8_K,
            Self::TQ1_0 => GGML_TYPE_TQ1_0,
            Self::TQ2_0 => GGML_TYPE_TQ2_0,
        }
    }

    /// Returns the inner core [`QuantFormat`] if this type is in `oflo-tensor`.
    #[inline]
    pub const fn as_core(self) -> Option<QuantFormat> {
        match self {
            Self::Core(q) => Some(q),
            _ => None,
        }
    }

    /// Elements per quantization block (`QK`).
    #[inline]
    pub const fn block_elems(self) -> u32 {
        match self {
            Self::Core(q) => q.block_elems(),
            Self::Q8_1 => 32,
            Self::Q8_K | Self::TQ1_0 | Self::TQ2_0 => 256,
        }
    }

    /// Serialized bytes per quantization block.
    #[inline]
    pub const fn block_bytes(self) -> u32 {
        match self {
            Self::Core(q) => q.block_bytes(),
            Self::Q8_1 => 36,
            Self::Q8_K => 292,
            Self::TQ1_0 => 54,
            Self::TQ2_0 => 66,
        }
    }

    /// Exact raw GGUF byte length for a single row of `cols` elements.
    #[inline]
    pub const fn raw_row_bytes(self, cols: u64) -> u64 {
        let qk = self.block_elems() as u64;
        let bb = self.block_bytes() as u64;
        (cols / qk) * bb
    }

    /// True for BitNet / ternary quantization formats (`TQ1_0`, `TQ2_0`).
    #[inline]
    pub const fn is_ternary(self) -> bool {
        matches!(self, Self::TQ1_0 | Self::TQ2_0)
    }
}

/// Maps a GGUF `ggml_type` u32 discriminant to [`ExtendedQuantFormat`].
#[inline]
pub fn ggml_type_to_extended_quant(ggml_type: u32) -> Result<ExtendedQuantFormat, GgufError> {
    ExtendedQuantFormat::from_ggml_type(ggml_type).ok_or(GgufError::UnsupportedQuantType(ggml_type))
}

/// Exact GGUF `IQ4_NL` / `IQ4_XS` 16-entry signed codebook.
pub const IQ4NL_KVALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact OCP `MXFP4` E2M1 doubled signed codebook (multiplied by `e8m0_to_f32_half`).
pub const MXFP4_KVALUES: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

/// Maps a GGUF `ggml_type` u32 discriminant to [`oflo_tensor::QuantFormat`].
#[inline]
pub fn ggml_type_to_quant(ggml_type: u32) -> Result<QuantFormat, GgufError> {
    QuantFormat::from_ggml_type(ggml_type).ok_or(GgufError::UnsupportedQuantType(ggml_type))
}

/// Computes the exact byte length of a GGUF tensor given its dimensions (`ne[0]` innermost)
/// and raw `ggml_type` ID (handling all 19 `QuantFormat` types plus standard integer/legacy types).
pub fn calc_tensor_byte_len(dims: &[u64], ggml_type: u32) -> Result<u64, GgufError> {
    if dims.is_empty() {
        return Ok(0);
    }
    let ne0 = dims[0];
    let outer: u64 = dims[1..].iter().copied().try_fold(1u64, |acc, d| {
        acc.checked_mul(d)
    }).ok_or_else(|| GgufError::InvalidShape("tensor dimension product overflow".to_string()))?;

    let (block_elems, block_bytes): (u64, u64) =
        match ExtendedQuantFormat::from_ggml_type(ggml_type) {
            Some(q) => (q.block_elems() as u64, q.block_bytes() as u64),
            None => match ggml_type {
                // Non-quantized auxiliary integer / f64 scalar types
                24 => (1, 1), // I8
                25 => (1, 2), // I16
                26 => (1, 4), // I32
                27 => (1, 8), // I64
                28 => (1, 8), // F64
                _ => return Err(GgufError::UnsupportedQuantType(ggml_type)),
            },
        };

    if !ne0.is_multiple_of(block_elems) {
        return Err(GgufError::InvalidShape(format!(
            "inner dim {ne0} not divisible by block_elems {block_elems} for ggml_type {ggml_type}"
        )));
    }
    let row_bytes = (ne0 / block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| GgufError::InvalidShape("row byte length overflow".to_string()))?;
    row_bytes
        .checked_mul(outer)
        .ok_or_else(|| GgufError::InvalidShape("tensor byte length overflow".to_string()))
}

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

/// Half-scaled OCP E8M0 exponent (`0.5 * 2^(e - 127)`) for doubled `MXFP4_KVALUES`.
#[inline(always)]
pub fn e8m0_to_f32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << e
    } else {
        ((e - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

/// Precomputed 256-entry OCP FP8 E4M3FN -> FP32 LUT.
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

/// FP32 -> OCP FP8 E4M3FN (saturating to +/- 448.0).
#[inline]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let abs = val.abs();
    if abs == 0.0 {
        return sign;
    }
    if abs >= 448.0 {
        return sign | 0x7E;
    }
    if abs < (1.0f32 / 64.0f32) {
        let q = (abs * 512.0f32).round_ties_even() as u32;
        if q == 0 {
            return sign;
        }
        if q >= 8 {
            return sign | 0x08;
        }
        return sign | (q as u8);
    }
    let bits = abs.to_bits();
    let f_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f_mant = bits & 0x007F_FFFF;
    let e4 = f_exp + 7;
    let m3 = f_mant >> 20;
    let rem = f_mant & 0x000F_FFFF;
    let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0);
    let mut mf = m3 + u32::from(round_up);
    let mut ef = e4;
    if mf >= 8 {
        mf = 0;
        ef += 1;
    }
    if ef > 15 || (ef == 15 && mf >= 7) {
        return sign | 0x7E;
    }
    sign | ((ef as u8) << 3) | (mf as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nvfp4_and_fp8_ggml_type_byte_len() {
        assert_eq!(ggml_type_to_quant(40).unwrap(), QuantFormat::NVFP4);
        assert_eq!(ggml_type_to_quant(43).unwrap(), QuantFormat::FP8E4M3);
        assert!(ggml_type_to_quant(41).is_err());
        assert!(ggml_type_to_quant(42).is_err());

        // NVFP4 (40): 64 elems -> 36 bytes per block; [128, 32] -> 2 * 36 * 32 = 2304 bytes
        assert_eq!(calc_tensor_byte_len(&[128, 32], 40).unwrap(), 2304);
        assert_eq!(calc_tensor_byte_len(&[64], 40).unwrap(), 36);
        assert!(calc_tensor_byte_len(&[32], 40).is_err());

        // FP8_E4M3 (43): 1 elem -> 1 byte; [128, 32] -> 4096 bytes
        assert_eq!(calc_tensor_byte_len(&[128, 32], 43).unwrap(), 4096);
    }

    #[test]
    fn test_ocp_fp8_e4m3fn_spec_0ulp() {
        // Exact OCP E4M3FN boundaries: +/-448.0, 0x7f/0xff = NaN, +/-0.0, subnormals, 1.0
        assert_eq!(fp8_e4m3_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(fp8_e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8_e4m3_to_f32(0x01), 1.0f32 / 512.0f32);
        assert_eq!(fp8_e4m3_to_f32(0x07), 7.0f32 / 512.0f32);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0f32);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0f32);
        assert_eq!(fp8_e4m3_to_f32(0xFE), -448.0f32);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3_to_f32(0xFF).is_nan());

        // Round-trip every finite non-NaN code at 0 ULP
        for code in 0u8..=255 {
            if code == 0x7F || code == 0xFF {
                continue;
            }
            let v = fp8_e4m3_to_f32(code);
            assert!(v.is_finite() && v.abs() <= 448.0);
            assert_eq!(f32_to_fp8_e4m3(v), code, "roundtrip mismatch for 0x{code:02X}");
        }
        // Saturation & NaN encoding
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xFE);
        assert_eq!(f32_to_fp8_e4m3(f32::NAN), 0x7F);
    }

    #[test]
    fn test_extended_quants_q8_1_q8_k_tq1_0_tq2_0_geometry() {
        assert_eq!(
            ggml_type_to_extended_quant(GGML_TYPE_Q8_1).unwrap(),
            ExtendedQuantFormat::Q8_1
        );
        assert_eq!(
            ggml_type_to_extended_quant(GGML_TYPE_Q8_K).unwrap(),
            ExtendedQuantFormat::Q8_K
        );
        assert_eq!(
            ggml_type_to_extended_quant(GGML_TYPE_TQ1_0).unwrap(),
            ExtendedQuantFormat::TQ1_0
        );
        assert_eq!(
            ggml_type_to_extended_quant(GGML_TYPE_TQ2_0).unwrap(),
            ExtendedQuantFormat::TQ2_0
        );
        assert!(ExtendedQuantFormat::TQ1_0.is_ternary());
        assert!(ExtendedQuantFormat::TQ2_0.is_ternary());
        assert!(!ExtendedQuantFormat::Q8_1.is_ternary());
        assert!(!ExtendedQuantFormat::Q8_K.is_ternary());

        // Exact block byte lengths: Q8_1 (32->36B), Q8_K (256->292B), TQ1_0 (256->54B), TQ2_0 (256->66B)
        assert_eq!(calc_tensor_byte_len(&[64, 4], GGML_TYPE_Q8_1).unwrap(), 2 * 36 * 4);
        assert_eq!(calc_tensor_byte_len(&[512, 3], GGML_TYPE_Q8_K).unwrap(), 2 * 292 * 3);
        assert_eq!(calc_tensor_byte_len(&[512, 3], GGML_TYPE_TQ1_0).unwrap(), 2 * 54 * 3);
        assert_eq!(calc_tensor_byte_len(&[512, 3], GGML_TYPE_TQ2_0).unwrap(), 2 * 66 * 3);
        assert!(calc_tensor_byte_len(&[128], GGML_TYPE_TQ1_0).is_err());
        assert!(calc_tensor_byte_len(&[128], GGML_TYPE_TQ2_0).is_err());
        assert!(calc_tensor_byte_len(&[128], GGML_TYPE_Q8_K).is_err());
    }
}
