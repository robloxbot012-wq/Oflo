//! Fast host 16-head `IQ4_NL` PLE n-gram gather (`Qwen4-35B-A3B` Shard 1, 11.52 GB)
//! & DeepSeek-V4 Engram conditional memory gather.
//!
//! Uses Zen 5 AVX-512 / AVX2 `_mm256_shuffle_epi8` 1-cycle LUT decoding of `IQ4_NL`
//! blocks (`18 B / 32 elems` -> `72 B / 128-dim row`), reading 16 rows per token
//! (`1,152 B/token`) with zero hot-path heap allocations.

use crate::detect::detect_cpu_features;
use crate::{bf16_to_f32, f16_to_f32, IQ4NL_KVALUES};

/// Exact byte length of one raw GGUF `IQ4_NL` 32-element block (`u16 f16 d` + `16 x u8 qs`).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;
/// Default number of PLE n-gram lookup heads in `Qwen4-35B-A3B` (`qwen4exp`).
pub const QWEN4_PLE_HEADS: usize = 16;
/// Default row embedding dimension in `Qwen4-35B-A3B` `per_layer_token_embd.weight`.
pub const QWEN4_PLE_ROW_DIM: usize = 128;

/// Row storage format supported by [`EngramTableConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupQuant {
    Iq4Nl,
    Q8_0,
    F16,
    Bf16,
}

impl LookupQuant {
    #[inline]
    pub const fn row_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::Iq4Nl => (row_dim / 32) * IQ4_NL_BLOCK_BYTES,
            Self::Q8_0 => (row_dim / 32) * 34,
            Self::F16 | Self::Bf16 => row_dim * 2,
        }
    }
}

/// Configuration for `Qwen4-35B-A3B` 16-head `IQ4_NL` PLE n-gram lookup table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleTableConfig {
    pub num_heads: usize,
    pub row_dim: usize,
    pub num_rows: usize,
}

impl PleTableConfig {
    /// Exact measured Shard 1 `per_layer_token_embd.weight` shape: `(128, 160_003_584)` `IQ4_NL`.
    pub const fn qwen4_35b_a3b() -> Self {
        Self {
            num_heads: QWEN4_PLE_HEADS,
            row_dim: QWEN4_PLE_ROW_DIM,
            num_rows: 160_003_584,
        }
    }

    #[inline]
    pub const fn row_bytes(&self) -> usize {
        (self.row_dim / 32) * IQ4_NL_BLOCK_BYTES
    }
}

/// Configuration for DeepSeek-V4 Engram N-gram conditional memory table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramTableConfig {
    pub num_heads: usize,
    pub head_dim: usize,
    pub table_rows: usize,
    pub quant: LookupQuant,
    /// Odd prime multipliers per head for deterministic multi-head N-gram hashing.
    pub head_primes: [u64; 16],
}

impl Default for EngramTableConfig {
    fn default() -> Self {
        Self {
            num_heads: 8,
            head_dim: 128,
            table_rows: 1_048_576,
            quant: LookupQuant::Iq4Nl,
            head_primes: [
                0x9E37_79B9_7F4A_7C15,
                0xBF58_476D_1CE4_E5B9,
                0x94D0_49BB_1331_11EB,
                0x517C_C1B7_2722_0A95,
                0xFF51_AFD7_ED55_8CCD,
                0xC4CE_B9FE_1A85_EC53,
                0x2545_F491_4F6C_DD1D,
                0xD6E8_FEB8_6659_FD93,
                0xA076_1D64_78BD_642F,
                0xE703_7ED1_A0B4_28DB,
                0x8EBC_6AF0_9C88_C6E3,
                0x5899_65CC_7537_4CC3,
                0x1D8E_4E27_C47D_124F,
                0xEB44_ACCA_B455_D165,
                0xF135_7AEA_2E62_A9C5,
                0x6C62_272E_07BB_0142,
            ],
        }
    }
}

/// Deterministic 3-gram hash mapping `(t_prev2, t_prev1, t_curr)` to a row index in `0..table_rows`.
#[inline]
pub fn hash_ngram_head(
    t_prev2: i32,
    t_prev1: i32,
    t_curr: i32,
    head_prime: u64,
    table_rows: usize,
) -> usize {
    if table_rows == 0 {
        return 0;
    }
    let mut h = ((t_prev2 as u32) as u64)
        .wrapping_mul(head_prime)
        ^ (((t_prev1 as u32) as u64).wrapping_mul(head_prime.rotate_left(17)))
        ^ (((t_curr as u32) as u64).wrapping_mul(head_prime.rotate_left(37)));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    (h as usize) % table_rows
}

/// Decodes a single raw GGUF `IQ4_NL` row (`row_dim` divisible by 32) into `out_f32[..row_dim]`,
/// automatically dispatching to AVX-512 / AVX2 `vpshufb` LUT intrinsics when available.
#[inline]
pub fn dequant_iq4nl_row(raw_row: &[u8], out_f32: &mut [f32]) {
    debug_assert_eq!(out_f32.len() % 32, 0);
    debug_assert_eq!(raw_row.len(), (out_f32.len() / 32) * IQ4_NL_BLOCK_BYTES);

    #[cfg(target_arch = "x86_64")]
    {
        let feat = detect_cpu_features();
        if feat.has_avx512_tile128() {
            unsafe {
                dequant_iq4nl_row_avx512(raw_row, out_f32);
            }
            return;
        }
        if feat.has_avx2_fma() {
            unsafe {
                dequant_iq4nl_row_avx2(raw_row, out_f32);
            }
            return;
        }
    }
    dequant_iq4nl_row_scalar(raw_row, out_f32);
}

/// Scalar reference decoder for one `IQ4_NL` row (0 ULP vs GGUF v3).
#[inline]
pub fn dequant_iq4nl_row_scalar(raw_row: &[u8], out_f32: &mut [f32]) {
    let n_blocks = out_f32.len() / 32;
    for b in 0..n_blocks {
        let blk = &raw_row[b * IQ4_NL_BLOCK_BYTES..(b + 1) * IQ4_NL_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let dst = &mut out_f32[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = qs[j];
            dst[j] = d * (IQ4NL_KVALUES[(byte & 0x0F) as usize] as f32);
            dst[j + 16] = d * (IQ4NL_KVALUES[(byte >> 4) as usize] as f32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn dequant_iq4nl_row_avx512(raw_row: &[u8], out_f32: &mut [f32]) {
    use std::arch::x86_64::*;

    let lut128 = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_lo = _mm_set1_epi8(0x0F);

    let n_blocks = out_f32.len() / 32;
    for b in 0..n_blocks {
        let blk = raw_row.as_ptr().add(b * IQ4_NL_BLOCK_BYTES);
        let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
        let d_vec = _mm512_set1_ps(f16_to_f32(d_bits));

        let raw16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo_idx = _mm_and_si128(raw16, mask_lo);
        let hi_idx = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
        let idx256 = _mm256_set_m128i(hi_idx, lo_idx);
        let vals_i8 = _mm256_shuffle_epi8(lut256, idx256);

        let lo_i8 = _mm256_castsi256_si128(vals_i8);
        let hi_i8 = _mm256_extracti128_si256(vals_i8, 1);

        let lo_f32 = _mm512_mul_ps(d_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)));
        let hi_f32 = _mm512_mul_ps(d_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)));

        let dst = out_f32.as_mut_ptr().add(b * 32);
        _mm512_storeu_ps(dst, lo_f32);
        _mm512_storeu_ps(dst.add(16), hi_f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_iq4nl_row_avx2(raw_row: &[u8], out_f32: &mut [f32]) {
    use std::arch::x86_64::*;

    let lut128 = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);

    let n_blocks = out_f32.len() / 32;
    for b in 0..n_blocks {
        let blk = raw_row.as_ptr().add(b * IQ4_NL_BLOCK_BYTES);
        let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
        let d_vec = _mm256_set1_ps(f16_to_f32(d_bits));

        let raw16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(raw16, mask_lo));
        let hi_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo));

        let dst = out_f32.as_mut_ptr().add(b * 32);
        let v0 = _mm256_mul_ps(d_vec, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8)));
        let v1 = _mm256_mul_ps(
            d_vec,
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8))),
        );
        let v2 = _mm256_mul_ps(d_vec, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8)));
        let v3 = _mm256_mul_ps(
            d_vec,
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8))),
        );
        _mm256_storeu_ps(dst, v0);
        _mm256_storeu_ps(dst.add(8), v1);
        _mm256_storeu_ps(dst.add(16), v2);
        _mm256_storeu_ps(dst.add(24), v3);
    }
}

/// Fast host 16-head `IQ4_NL` PLE n-gram gather (`Qwen4-35B-A3B` Shard 1).
///
/// For each token `t` in `0..batch_tokens` and each head `h` in `0..num_heads`, fetches row
/// `row_indices[t * num_heads + h]` from `table_bytes` and dequantizes into
/// `out_f32[(t * num_heads + h) * row_dim ..]`.
pub fn gather_ple_iq4nl_heads(
    table_bytes: &[u8],
    row_dim: usize,
    num_heads: usize,
    row_indices: &[usize],
    out_f32: &mut [f32],
) {
    assert!(row_dim > 0 && row_dim.is_multiple_of(32));
    assert!(num_heads > 0 && row_indices.len().is_multiple_of(num_heads));
    assert_eq!(out_f32.len(), row_indices.len() * row_dim);

    let row_bytes = (row_dim / 32) * IQ4_NL_BLOCK_BYTES;
    for (slot, &row_idx) in row_indices.iter().enumerate() {
        let byte_off = row_idx * row_bytes;
        let raw_row = &table_bytes[byte_off..byte_off + row_bytes];
        let dst = &mut out_f32[slot * row_dim..(slot + 1) * row_dim];
        dequant_iq4nl_row(raw_row, dst);
    }
}

/// Convenience 16-head `Qwen4-35B-A3B` PLE gather with optional per-head weighted accumulation
/// into `[batch_tokens, row_dim]`.
pub fn gather_ple_iq4nl_16head_reduced(
    table_bytes: &[u8],
    row_dim: usize,
    head_row_indices: &[[usize; QWEN4_PLE_HEADS]],
    head_weights: Option<&[f32; QWEN4_PLE_HEADS]>,
    out_f32: &mut [f32],
) {
    assert!(row_dim > 0 && row_dim.is_multiple_of(32));
    assert_eq!(out_f32.len(), head_row_indices.len() * row_dim);

    let row_bytes = (row_dim / 32) * IQ4_NL_BLOCK_BYTES;
    let mut tmp = vec![0.0f32; row_dim];

    for (t, heads) in head_row_indices.iter().enumerate() {
        let dst_tok = &mut out_f32[t * row_dim..(t + 1) * row_dim];
        dst_tok.fill(0.0);
        for (h, &row_idx) in heads.iter().enumerate() {
            let w = head_weights.map_or(1.0f32, |ws| ws[h]);
            let byte_off = row_idx * row_bytes;
            dequant_iq4nl_row(&table_bytes[byte_off..byte_off + row_bytes], &mut tmp);
            for d in 0..row_dim {
                dst_tok[d] += w * tmp[d];
            }
        }
    }
}

/// Fast host DeepSeek-V4 Engram N-gram gather across `config.num_heads` hash heads.
///
/// Computes deterministic 3-gram indices from `token_history` at each target position `pos`
/// and gathers concatenated `[head_0, ..., head_{H-1}]` embeddings into
/// `out_f32[i * num_heads * head_dim ..]`.
pub fn gather_engram_ngram(
    table_bytes: &[u8],
    config: &EngramTableConfig,
    token_history: &[i32],
    target_positions: &[usize],
    out_f32: &mut [f32],
) {
    assert!(config.num_heads > 0 && config.num_heads <= 16);
    assert!(config.head_dim > 0 && config.head_dim.is_multiple_of(32));
    let total_dim = config.num_heads * config.head_dim;
    assert_eq!(out_f32.len(), target_positions.len() * total_dim);

    let row_bytes = config.quant.row_bytes(config.head_dim);
    for (ti, &pos) in target_positions.iter().enumerate() {
        let t0 = token_history.get(pos).copied().unwrap_or(0);
        let t1 = pos
            .checked_sub(1)
            .and_then(|p| token_history.get(p).copied())
            .unwrap_or(0);
        let t2 = pos
            .checked_sub(2)
            .and_then(|p| token_history.get(p).copied())
            .unwrap_or(0);

        for h in 0..config.num_heads {
            let row_idx = hash_ngram_head(t2, t1, t0, config.head_primes[h], config.table_rows);
            let off = row_idx * row_bytes;
            let raw = &table_bytes[off..off + row_bytes];
            let dst =
                &mut out_f32[ti * total_dim + h * config.head_dim..ti * total_dim + (h + 1) * config.head_dim];
            match config.quant {
                LookupQuant::Iq4Nl => dequant_iq4nl_row(raw, dst),
                LookupQuant::Q8_0 => {
                    for (b, blk) in raw.as_chunks::<34>().0.iter().enumerate() {
                        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        for j in 0..32 {
                            dst[b * 32 + j] = d * ((blk[2 + j] as i8) as f32);
                        }
                    }
                }
                LookupQuant::F16 => {
                    for (j, &pair) in raw.as_chunks::<2>().0.iter().enumerate() {
                        dst[j] = f16_to_f32(u16::from_le_bytes(pair));
                    }
                }
                LookupQuant::Bf16 => {
                    for (j, &pair) in raw.as_chunks::<2>().0.iter().enumerate() {
                        dst[j] = bf16_to_f32(u16::from_le_bytes(pair));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f32_to_f16;

    fn make_iq4nl_table(num_rows: usize, row_dim: usize) -> Vec<u8> {
        let blocks = row_dim / 32;
        let mut table = Vec::with_capacity(num_rows * blocks * IQ4_NL_BLOCK_BYTES);
        for r in 0..num_rows {
            for b in 0..blocks {
                let d = f32_to_f16(0.01 * ((r % 7) as f32 + 1.0) + 0.002 * (b as f32));
                table.extend_from_slice(&d.to_le_bytes());
                for j in 0..16 {
                    let lo = ((r + b * 3 + j) & 0x0F) as u8;
                    let hi = ((r * 5 + b + j * 3) & 0x0F) as u8;
                    table.push(lo | (hi << 4));
                }
            }
        }
        table
    }

    #[test]
    fn ple_16head_iq4nl_simd_matches_scalar_zero_ulp() {
        let row_dim = 128;
        let num_rows = 64;
        let table = make_iq4nl_table(num_rows, row_dim);
        let row_bytes = (row_dim / 32) * IQ4_NL_BLOCK_BYTES;

        // Verify per-row 0 ULP identity between SIMD and scalar
        for r in 0..num_rows {
            let raw = &table[r * row_bytes..(r + 1) * row_bytes];
            let mut simd_out = vec![0.0f32; row_dim];
            let mut ref_out = vec![0.0f32; row_dim];
            dequant_iq4nl_row(raw, &mut simd_out);
            dequant_iq4nl_row_scalar(raw, &mut ref_out);
            assert_eq!(simd_out, ref_out, "row {r} SIMD vs scalar mismatch");
        }

        // Verify 16-head gather & weighted reduction
        let heads = [[0, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 63]];
        let mut out_flat = vec![0.0f32; 16 * row_dim];
        gather_ple_iq4nl_heads(&table, row_dim, 16, &heads[0], &mut out_flat);

        let mut out_red = vec![0.0f32; row_dim];
        gather_ple_iq4nl_16head_reduced(&table, row_dim, &heads, None, &mut out_red);
        for d in 0..row_dim {
            let expected: f32 = (0..16).map(|h| out_flat[h * row_dim + d]).sum();
            assert!((out_red[d] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn engram_3gram_gather_deterministic() {
        let cfg = EngramTableConfig {
            num_heads: 4,
            head_dim: 64,
            table_rows: 128,
            quant: LookupQuant::Iq4Nl,
            ..EngramTableConfig::default()
        };
        let table = make_iq4nl_table(cfg.table_rows, cfg.head_dim);
        let history = [101, 202, 303, 404, 505];
        let mut out1 = vec![0.0f32; 2 * cfg.num_heads * cfg.head_dim];
        let mut out2 = vec![0.0f32; 2 * cfg.num_heads * cfg.head_dim];
        gather_engram_ngram(&table, &cfg, &history, &[2, 4], &mut out1);
        gather_engram_ngram(&table, &cfg, &history, &[2, 4], &mut out2);
        assert_eq!(out1, out2);
    }
}
