//! Fast host 16-head `IQ4_NL` PLE n-gram gather (`Qwen4-35B-A3B` Shard 1, 11.52 GB)
//! & DeepSeek-V4 Engram conditional memory gather.
//!
//! # Wave 3 (`W3-S10`) Zen 5 AVX-512 Optimizations
//! - **64-Element Dual-Block AVX-512 `vpshufb` + Batch Hardware F16C `_mm_cvtph_ps`:**
//!   Decodes 2 full `IQ4_NL` blocks (`64` floats) per 512-bit `_mm512_shuffle_epi8` pass
//!   and converts 4 FP16 block scales in a single hardware F16C instruction — strictly
//!   **`0 ULP` bit-exact** against `oflo-gguf::ref_dequant` (`d * IQ4NL_KVALUES[nib] as f32`).
//! - **Batched Multi-Token `T = 1..2048` Software Prefetching (`_mm_prefetch`):**
//!   Maintains an 8-row prefetch-ahead window (`_MM_HINT_T0` across all 64B cachelines of
//!   each `72 B` / `row_bytes` entry) to saturate Zen 5's 32+ L1D/L2 MSHRs on random
//!   `11.52 GB` Shard-1 DDR5/mmap accesses, and automatically fans out large batches
//!   (`>= 256` rows, e.g., `T = 16..2048`) across all 8 physical Zen 5 cores via [`SpinPool`].
//! - **Zero-Alloc Scratch Buffers & Fused Weighted Accumulation:**
//!   Eliminates per-call heap allocations via fused AVX-512 register accumulation in
//!   `gather_ple_iq4nl_16head_reduced` (exact `0 ULP` IEEE-754 `dst + w * val` order)
//!   and reusable [`PleGatherScratch`] / thread-local index scratch for Engram 3-gram gathers.

use crate::detect::{detect_cpu_features, SimdTier};
use crate::pool::SpinPool;
use crate::{bf16_to_f32, f16_to_f32, IQ4NL_KVALUES};
use std::cell::RefCell;

/// Exact byte length of one raw GGUF `IQ4_NL` 32-element block (`u16 f16 d` + `16 x u8 qs`).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;
/// Default number of PLE n-gram lookup heads in `Qwen4-35B-A3B` (`qwen4exp`).
pub const QWEN4_PLE_HEADS: usize = 16;
/// Default row embedding dimension in `Qwen4-35B-A3B` `per_layer_token_embd.weight`.
pub const QWEN4_PLE_ROW_DIM: usize = 128;

/// Software prefetch lookahead distance (rows) tuned for Zen 5 MSHR saturation on random DDR5 reads.
const PREFETCH_AHEAD_ROWS: usize = 8;

/// Row-count threshold above which multi-token PLE/Engram gathers fan out across `SpinPool::global()`.
const PARALLEL_ROW_THRESHOLD: usize = 256;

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

/// Reusable zero-allocation scratch buffer for repeated batched PLE / Engram gathers
/// across `T = 1..2048` prefill and decode steps.
#[derive(Debug, Default)]
pub struct PleGatherScratch {
    row_indices: Vec<usize>,
}

impl PleGatherScratch {
    /// Pre-allocates capacity for up to `max_tokens * max_heads` row indices.
    pub fn with_capacity(max_tokens: usize, max_heads: usize) -> Self {
        Self {
            row_indices: Vec::with_capacity(max_tokens.saturating_mul(max_heads)),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.row_indices.capacity()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.row_indices.clear();
    }
}

thread_local! {
    /// Thread-local zero-alloc index buffer for `gather_engram_ngram` pre-hashing & prefetching.
    static ENGRAM_INDEX_SCRATCH: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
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

#[inline(always)]
fn prefetch_row_lines(base: *const u8, row_bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let mut off = 0usize;
        while off < row_bytes {
            _mm_prefetch(base.add(off) as *const i8, _MM_HINT_T0);
            off += 64;
        }
        // For 72-byte Qwen4 PLE rows (1.125 cachelines), ensure the trailing tail byte's
        // cacheline is also prefetched even when `base` is not 64-byte aligned!
        if row_bytes > 0 {
            _mm_prefetch(base.add(row_bytes - 1) as *const i8, _MM_HINT_T0);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (base, row_bytes);
    }
}

/// Decodes a single raw GGUF `IQ4_NL` row (`row_dim` divisible by 32) into `out_f32[..row_dim]`,
/// automatically dispatching to Zen 5 AVX-512 (64-elem dual-block `vpshufb` + hardware F16C)
/// or AVX2 `vpshufb` LUT intrinsics with strict `0 ULP` identity vs `oflo-gguf::ref_dequant`.
#[inline]
pub fn dequant_iq4nl_row(raw_row: &[u8], out_f32: &mut [f32]) {
    debug_assert_eq!(out_f32.len() % 32, 0);
    debug_assert_eq!(raw_row.len(), (out_f32.len() / 32) * IQ4_NL_BLOCK_BYTES);

    #[cfg(target_arch = "x86_64")]
    {
        let tier = detect_cpu_features().tier;
        if tier >= SimdTier::Avx512 {
            unsafe {
                dequant_iq4nl_row_avx512(raw_row, out_f32);
            }
            return;
        }
        if tier >= SimdTier::Avx2Fma {
            unsafe {
                dequant_iq4nl_row_avx2(raw_row, out_f32);
            }
            return;
        }
    }
    dequant_iq4nl_row_scalar(raw_row, out_f32);
}

/// Scalar reference decoder for one `IQ4_NL` row (`0 ULP` exact match to `oflo-gguf::ref_dequant`).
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

/// Zen 5 AVX-512 + F16C dual-block (`64` floats/iter) `IQ4_NL` row decoder (`0 ULP` exact).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn dequant_iq4nl_row_avx512(raw_row: &[u8], out_f32: &mut [f32]) {
    use std::arch::x86_64::*;

    let lut128 = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
    let lut512 = _mm512_broadcast_i32x4(lut128);
    let mask_lo = _mm_set1_epi8(0x0F);

    let n_blocks = out_f32.len() / 32;
    let raw_ptr = raw_row.as_ptr();
    let dst_ptr = out_f32.as_mut_ptr();
    let mut b = 0usize;

    // Unrolled 4-block (128-dim Qwen4 PLE row) / 2-block (64-elem) ZMM fast path
    while b + 2 <= n_blocks {
        let blk0 = raw_ptr.add(b * IQ4_NL_BLOCK_BYTES);
        let blk1 = blk0.add(IQ4_NL_BLOCK_BYTES);

        // Hardware F16C converts both scales simultaneously (0 ULP exact IEEE-754 binary16->32)
        let d0_bits = std::ptr::read_unaligned(blk0 as *const u16) as i16;
        let d1_bits = std::ptr::read_unaligned(blk1 as *const u16) as i16;
        let d_pair = _mm_cvtph_ps(_mm_setr_epi16(d0_bits, d1_bits, 0, 0, 0, 0, 0, 0));
        let d0_vec = _mm512_set1_ps(_mm_cvtss_f32(d_pair));
        let d1_vec = _mm512_set1_ps(_mm_cvtss_f32(_mm_shuffle_ps::<0x55>(d_pair, d_pair)));

        let r0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
        let r1 = _mm_loadu_si128(blk1.add(2) as *const __m128i);

        let lo0 = _mm_and_si128(r0, mask_lo);
        let hi0 = _mm_and_si128(_mm_srli_epi16(r0, 4), mask_lo);
        let lo1 = _mm_and_si128(r1, mask_lo);
        let hi1 = _mm_and_si128(_mm_srli_epi16(r1, 4), mask_lo);

        // Single 512-bit VPSHUFB decodes ALL 64 signed codebook bytes in 1 cycle!
        let idx256_0 = _mm256_set_m128i(hi0, lo0);
        let idx256_1 = _mm256_set_m128i(hi1, lo1);
        let idx512 = _mm512_inserti64x4(_mm512_castsi256_si512(idx256_0), idx256_1, 1);
        let vals512 = _mm512_shuffle_epi8(lut512, idx512);

        let v0 = _mm512_extracti32x4_epi32::<0>(vals512);
        let v1 = _mm512_extracti32x4_epi32::<1>(vals512);
        let v2 = _mm512_extracti32x4_epi32::<2>(vals512);
        let v3 = _mm512_extracti32x4_epi32::<3>(vals512);

        let f0 = _mm512_mul_ps(d0_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v0)));
        let f1 = _mm512_mul_ps(d0_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v1)));
        let f2 = _mm512_mul_ps(d1_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v2)));
        let f3 = _mm512_mul_ps(d1_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v3)));

        let out_b = dst_ptr.add(b * 32);
        _mm512_storeu_ps(out_b, f0);
        _mm512_storeu_ps(out_b.add(16), f1);
        _mm512_storeu_ps(out_b.add(32), f2);
        _mm512_storeu_ps(out_b.add(48), f3);
        b += 2;
    }

    if b < n_blocks {
        let blk = raw_ptr.add(b * IQ4_NL_BLOCK_BYTES);
        let d_bits = std::ptr::read_unaligned(blk as *const u16) as i16;
        let d_vec = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits))));

        let raw16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo_idx = _mm_and_si128(raw16, mask_lo);
        let hi_idx = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
        let lut256 = _mm512_castsi512_si256(lut512);
        let vals_i8 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi_idx, lo_idx));

        let lo_i8 = _mm256_castsi256_si128(vals_i8);
        let hi_i8 = _mm256_extracti128_si256(vals_i8, 1);

        let lo_f32 = _mm512_mul_ps(d_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)));
        let hi_f32 = _mm512_mul_ps(d_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)));

        let out_b = dst_ptr.add(b * 32);
        _mm512_storeu_ps(out_b, lo_f32);
        _mm512_storeu_ps(out_b.add(16), hi_f32);
    }
}

/// Fused zero-alloc Zen 5 AVX-512 `IQ4_NL` row decode + weighted accumulate:
/// `dst[i] = dst[i] + weight * (d * kvalues[nib])` (exact IEEE-754 `0 ULP` parity!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn dequant_iq4nl_row_accum_avx512(raw_row: &[u8], weight: f32, dst_f32: &mut [f32]) {
    use std::arch::x86_64::*;

    let lut128 = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
    let lut512 = _mm512_broadcast_i32x4(lut128);
    let mask_lo = _mm_set1_epi8(0x0F);
    let unit_weight = weight == 1.0f32;
    let w_vec = _mm512_set1_ps(weight);

    let n_blocks = dst_f32.len() / 32;
    let raw_ptr = raw_row.as_ptr();
    let dst_ptr = dst_f32.as_mut_ptr();
    let mut b = 0usize;

    while b + 2 <= n_blocks {
        let blk0 = raw_ptr.add(b * IQ4_NL_BLOCK_BYTES);
        let blk1 = blk0.add(IQ4_NL_BLOCK_BYTES);

        let d0_bits = std::ptr::read_unaligned(blk0 as *const u16) as i16;
        let d1_bits = std::ptr::read_unaligned(blk1 as *const u16) as i16;
        let d_pair = _mm_cvtph_ps(_mm_setr_epi16(d0_bits, d1_bits, 0, 0, 0, 0, 0, 0));
        let d0_vec = _mm512_set1_ps(_mm_cvtss_f32(d_pair));
        let d1_vec = _mm512_set1_ps(_mm_cvtss_f32(_mm_shuffle_ps::<0x55>(d_pair, d_pair)));

        let r0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
        let r1 = _mm_loadu_si128(blk1.add(2) as *const __m128i);

        let lo0 = _mm_and_si128(r0, mask_lo);
        let hi0 = _mm_and_si128(_mm_srli_epi16(r0, 4), mask_lo);
        let lo1 = _mm_and_si128(r1, mask_lo);
        let hi1 = _mm_and_si128(_mm_srli_epi16(r1, 4), mask_lo);

        let idx512 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set_m128i(hi0, lo0)),
            _mm256_set_m128i(hi1, lo1),
            1,
        );
        let vals512 = _mm512_shuffle_epi8(lut512, idx512);

        let v0 = _mm512_extracti32x4_epi32::<0>(vals512);
        let v1 = _mm512_extracti32x4_epi32::<1>(vals512);
        let v2 = _mm512_extracti32x4_epi32::<2>(vals512);
        let v3 = _mm512_extracti32x4_epi32::<3>(vals512);

        let mut f0 = _mm512_mul_ps(d0_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v0)));
        let mut f1 = _mm512_mul_ps(d0_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v1)));
        let mut f2 = _mm512_mul_ps(d1_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v2)));
        let mut f3 = _mm512_mul_ps(d1_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v3)));

        if !unit_weight {
            f0 = _mm512_mul_ps(w_vec, f0);
            f1 = _mm512_mul_ps(w_vec, f1);
            f2 = _mm512_mul_ps(w_vec, f2);
            f3 = _mm512_mul_ps(w_vec, f3);
        }

        let out_b = dst_ptr.add(b * 32);
        _mm512_storeu_ps(out_b, _mm512_add_ps(_mm512_loadu_ps(out_b), f0));
        _mm512_storeu_ps(out_b.add(16), _mm512_add_ps(_mm512_loadu_ps(out_b.add(16)), f1));
        _mm512_storeu_ps(out_b.add(32), _mm512_add_ps(_mm512_loadu_ps(out_b.add(32)), f2));
        _mm512_storeu_ps(out_b.add(48), _mm512_add_ps(_mm512_loadu_ps(out_b.add(48)), f3));
        b += 2;
    }

    if b < n_blocks {
        let blk = raw_ptr.add(b * IQ4_NL_BLOCK_BYTES);
        let d_bits = std::ptr::read_unaligned(blk as *const u16) as i16;
        let d_vec = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits))));

        let raw16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo_idx = _mm_and_si128(raw16, mask_lo);
        let hi_idx = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
        let vals_i8 = _mm256_shuffle_epi8(
            _mm512_castsi512_si256(lut512),
            _mm256_set_m128i(hi_idx, lo_idx),
        );

        let lo_i8 = _mm256_castsi256_si128(vals_i8);
        let hi_i8 = _mm256_extracti128_si256(vals_i8, 1);

        let mut lo_f32 = _mm512_mul_ps(d_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)));
        let mut hi_f32 = _mm512_mul_ps(d_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)));
        if !unit_weight {
            lo_f32 = _mm512_mul_ps(w_vec, lo_f32);
            hi_f32 = _mm512_mul_ps(w_vec, hi_f32);
        }

        let out_b = dst_ptr.add(b * 32);
        _mm512_storeu_ps(out_b, _mm512_add_ps(_mm512_loadu_ps(out_b), lo_f32));
        _mm512_storeu_ps(
            out_b.add(16),
            _mm512_add_ps(_mm512_loadu_ps(out_b.add(16)), hi_f32),
        );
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn dequant_q8_0_row_avx512(raw: &[u8], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n_blocks = dst.len() / 32;
    let raw_ptr = raw.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    for b in 0..n_blocks {
        let blk = raw_ptr.add(b * 34);
        let d_bits = std::ptr::read_unaligned(blk as *const u16) as i16;
        let d_vec = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits))));
        let q0 = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let q1 = _mm_loadu_si128(blk.add(18) as *const __m128i);
        let f0 = _mm512_mul_ps(d_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)));
        let f1 = _mm512_mul_ps(d_vec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)));
        let out_b = dst_ptr.add(b * 32);
        _mm512_storeu_ps(out_b, f0);
        _mm512_storeu_ps(out_b.add(16), f1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn dequant_f16_row_avx512(raw: &[u8], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n_chunks = dst.len() / 16;
    let src = raw.as_ptr() as *const __m256i;
    let out = dst.as_mut_ptr();
    for c in 0..n_chunks {
        let h16 = _mm256_loadu_si256(src.add(c));
        _mm512_storeu_ps(out.add(c * 16), _mm512_cvtph_ps(h16));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dequant_bf16_row_avx512(raw: &[u8], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n_chunks = dst.len() / 16;
    let src = raw.as_ptr() as *const __m256i;
    let out = dst.as_mut_ptr();
    for c in 0..n_chunks {
        let b16 = _mm256_loadu_si256(src.add(c));
        let u32_shifted = _mm512_slli_epi32(_mm512_cvtepu16_epi32(b16), 16);
        _mm512_storeu_ps(out.add(c * 16), _mm512_castsi512_ps(u32_shifted));
    }
}

#[inline]
fn dequant_lookup_row(raw: &[u8], dst: &mut [f32], quant: LookupQuant, tier: SimdTier) {
    match quant {
        LookupQuant::Iq4Nl => dequant_iq4nl_row_with_tier(raw, dst, tier),
        LookupQuant::Q8_0 => {
            #[cfg(target_arch = "x86_64")]
            if tier >= SimdTier::Avx512 {
                unsafe {
                    dequant_q8_0_row_avx512(raw, dst);
                }
                return;
            }
            for (b, blk) in raw.as_chunks::<34>().0.iter().enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    dst[b * 32 + j] = d * ((blk[2 + j] as i8) as f32);
                }
            }
        }
        LookupQuant::F16 => {
            #[cfg(target_arch = "x86_64")]
            if tier >= SimdTier::Avx512 {
                unsafe {
                    dequant_f16_row_avx512(raw, dst);
                }
                return;
            }
            for (j, &pair) in raw.as_chunks::<2>().0.iter().enumerate() {
                dst[j] = f16_to_f32(u16::from_le_bytes(pair));
            }
        }
        LookupQuant::Bf16 => {
            #[cfg(target_arch = "x86_64")]
            if tier >= SimdTier::Avx512 {
                unsafe {
                    dequant_bf16_row_avx512(raw, dst);
                }
                return;
            }
            for (j, &pair) in raw.as_chunks::<2>().0.iter().enumerate() {
                dst[j] = bf16_to_f32(u16::from_le_bytes(pair));
            }
        }
    }
}

#[inline(always)]
fn dequant_iq4nl_row_with_tier(raw_row: &[u8], out_f32: &mut [f32], tier: SimdTier) {
    #[cfg(target_arch = "x86_64")]
    {
        if tier >= SimdTier::Avx512 {
            unsafe {
                dequant_iq4nl_row_avx512(raw_row, out_f32);
            }
            return;
        }
        if tier >= SimdTier::Avx2Fma {
            unsafe {
                dequant_iq4nl_row_avx2(raw_row, out_f32);
            }
            return;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = tier;
    dequant_iq4nl_row_scalar(raw_row, out_f32);
}

#[inline(always)]
fn dequant_iq4nl_row_accum_with_tier(
    raw_row: &[u8],
    weight: f32,
    dst_f32: &mut [f32],
    tier: SimdTier,
) {
    #[cfg(target_arch = "x86_64")]
    if tier >= SimdTier::Avx512 {
        unsafe {
            dequant_iq4nl_row_accum_avx512(raw_row, weight, dst_f32);
        }
        return;
    }

    // Zero-alloc stack fast path for rows <= 1024 floats (covers 128-dim Qwen4 PLE cleanly)
    let row_dim = dst_f32.len();
    if row_dim <= 1024 {
        let mut stack_tmp = [0.0f32; 1024];
        let tmp = &mut stack_tmp[..row_dim];
        dequant_iq4nl_row_with_tier(raw_row, tmp, tier);
        if weight == 1.0f32 {
            for (d, &v) in dst_f32.iter_mut().zip(tmp.iter()) {
                *d += v;
            }
        } else {
            for (d, &v) in dst_f32.iter_mut().zip(tmp.iter()) {
                *d += weight * v;
            }
        }
    } else {
        // Rare oversized row_dim > 1024 fallback: scalar block-at-a-time zero-alloc accumulate
        let n_blocks = row_dim / 32;
        for b in 0..n_blocks {
            let blk = &raw_row[b * IQ4_NL_BLOCK_BYTES..(b + 1) * IQ4_NL_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..18];
            let dst = &mut dst_f32[b * 32..(b + 1) * 32];
            for j in 0..16 {
                let byte = qs[j];
                let v0 = d * (IQ4NL_KVALUES[(byte & 0x0F) as usize] as f32);
                let v1 = d * (IQ4NL_KVALUES[(byte >> 4) as usize] as f32);
                if weight == 1.0f32 {
                    dst[j] += v0;
                    dst[j + 16] += v1;
                } else {
                    dst[j] += weight * v0;
                    dst[j + 16] += weight * v1;
                }
            }
        }
    }
}

/// Issues non-blocking CPU cacheline prefetches (`_mm_prefetch`) for a batch of `row_indices`
/// (`T = 1..2048` tokens) into Zen 5 L1D/L2 before dequantization begins.
#[inline]
pub fn prefetch_ple_iq4nl_rows(table_bytes: &[u8], row_dim: usize, row_indices: &[usize]) {
    let row_bytes = (row_dim / 32) * IQ4_NL_BLOCK_BYTES;
    if row_bytes == 0 {
        return;
    }
    let table_len = table_bytes.len();
    let base = table_bytes.as_ptr();
    for &row_idx in row_indices {
        let off = row_idx.saturating_mul(row_bytes);
        if off + row_bytes <= table_len {
            prefetch_row_lines(unsafe { base.add(off) }, row_bytes);
        }
    }
}

/// Fast host 16-head `IQ4_NL` PLE n-gram gather (`Qwen4-35B-A3B` Shard 1) with an explicit
/// optional [`SpinPool`] for multi-core `T = 1..2048` prefill MLP saturation.
pub fn gather_ple_iq4nl_heads_with_pool(
    pool: Option<&SpinPool>,
    table_bytes: &[u8],
    row_dim: usize,
    num_heads: usize,
    row_indices: &[usize],
    out_f32: &mut [f32],
) {
    assert!(row_dim > 0 && row_dim.is_multiple_of(32));
    assert!(num_heads > 0 && row_indices.len().is_multiple_of(num_heads));
    assert_eq!(out_f32.len(), row_indices.len() * row_dim);

    let total_rows = row_indices.len();
    if total_rows == 0 {
        return;
    }

    let row_bytes = (row_dim / 32) * IQ4_NL_BLOCK_BYTES;
    let tier = detect_cpu_features().tier;
    let out_addr = out_f32.as_mut_ptr() as usize;
    let table_len = table_bytes.len();

    let run_range = |start: usize, end: usize| {
        let table_ptr = table_bytes.as_ptr();
        // Prime the Zen 5 MSHR prefetch pipeline before decoding the first row in this range
        let prime_end = (start + PREFETCH_AHEAD_ROWS).min(end);
        for &ridx in &row_indices[start..prime_end] {
            let off = ridx * row_bytes;
            if off + row_bytes <= table_len {
                prefetch_row_lines(unsafe { table_ptr.add(off) }, row_bytes);
            }
        }

        for slot in start..end {
            let pf_slot = slot + PREFETCH_AHEAD_ROWS;
            if pf_slot < end {
                let pf_off = row_indices[pf_slot] * row_bytes;
                if pf_off + row_bytes <= table_len {
                    prefetch_row_lines(unsafe { table_ptr.add(pf_off) }, row_bytes);
                }
            }
            let byte_off = row_indices[slot] * row_bytes;
            let raw_row = &table_bytes[byte_off..byte_off + row_bytes];
            let dst = unsafe {
                std::slice::from_raw_parts_mut((out_addr as *mut f32).add(slot * row_dim), row_dim)
            };
            dequant_iq4nl_row_with_tier(raw_row, dst, tier);
        }
    };

    if let Some(p) = pool {
        if total_rows >= PARALLEL_ROW_THRESHOLD && p.num_threads() > 1 {
            p.parallel_for(total_rows, run_range);
            return;
        }
    }
    run_range(0, total_rows);
}

/// Fast host 16-head `IQ4_NL` PLE n-gram gather (`Qwen4-35B-A3B` Shard 1).
///
/// For each token `t` in `0..batch_tokens` and each head `h` in `0..num_heads`, fetches row
/// `row_indices[t * num_heads + h]` from `table_bytes` with 8-row `_mm_prefetch` lookahead
/// and dequantizes into `out_f32[(t * num_heads + h) * row_dim ..]`.
/// Automatically fans out across `SpinPool::global()` for large prefill batches (`>= 256` rows).
pub fn gather_ple_iq4nl_heads(
    table_bytes: &[u8],
    row_dim: usize,
    num_heads: usize,
    row_indices: &[usize],
    out_f32: &mut [f32],
) {
    let pool = if row_indices.len() >= PARALLEL_ROW_THRESHOLD {
        Some(SpinPool::global())
    } else {
        None
    };
    gather_ple_iq4nl_heads_with_pool(pool, table_bytes, row_dim, num_heads, row_indices, out_f32);
}

/// Zero-alloc 16-head `Qwen4-35B-A3B` PLE gather with fused AVX-512 weighted accumulation
/// into `[batch_tokens, row_dim]` and explicit optional [`SpinPool`].
pub fn gather_ple_iq4nl_16head_reduced_with_pool(
    pool: Option<&SpinPool>,
    table_bytes: &[u8],
    row_dim: usize,
    head_row_indices: &[[usize; QWEN4_PLE_HEADS]],
    head_weights: Option<&[f32; QWEN4_PLE_HEADS]>,
    out_f32: &mut [f32],
) {
    assert!(row_dim > 0 && row_dim.is_multiple_of(32));
    assert_eq!(out_f32.len(), head_row_indices.len() * row_dim);

    let batch_tokens = head_row_indices.len();
    if batch_tokens == 0 {
        return;
    }

    let row_bytes = (row_dim / 32) * IQ4_NL_BLOCK_BYTES;
    let tier = detect_cpu_features().tier;
    let out_addr = out_f32.as_mut_ptr() as usize;
    let table_len = table_bytes.len();

    let run_tokens = |t_start: usize, t_end: usize| {
        let table_ptr = table_bytes.as_ptr();
        for t in t_start..t_end {
            let heads = &head_row_indices[t];
            // Prefetch first 8 heads of token t immediately
            for &ridx in heads.iter().take(PREFETCH_AHEAD_ROWS.min(QWEN4_PLE_HEADS)) {
                let off = ridx * row_bytes;
                if off + row_bytes <= table_len {
                    prefetch_row_lines(unsafe { table_ptr.add(off) }, row_bytes);
                }
            }

            let dst_tok = unsafe {
                std::slice::from_raw_parts_mut((out_addr as *mut f32).add(t * row_dim), row_dim)
            };
            dst_tok.fill(0.0);

            for h in 0..QWEN4_PLE_HEADS {
                // Keep 8-ahead prefetch pipeline full seamlessly across token boundaries!
                let pf_h = h + PREFETCH_AHEAD_ROWS;
                if pf_h < QWEN4_PLE_HEADS {
                    let pf_off = heads[pf_h] * row_bytes;
                    if pf_off + row_bytes <= table_len {
                        prefetch_row_lines(unsafe { table_ptr.add(pf_off) }, row_bytes);
                    }
                } else if t + 1 < t_end {
                    let next_h = pf_h - QWEN4_PLE_HEADS;
                    let pf_off = head_row_indices[t + 1][next_h] * row_bytes;
                    if pf_off + row_bytes <= table_len {
                        prefetch_row_lines(unsafe { table_ptr.add(pf_off) }, row_bytes);
                    }
                }

                let w = head_weights.map_or(1.0f32, |ws| ws[h]);
                let byte_off = heads[h] * row_bytes;
                let raw_row = &table_bytes[byte_off..byte_off + row_bytes];
                dequant_iq4nl_row_accum_with_tier(raw_row, w, dst_tok, tier);
            }
        }
    };

    if let Some(p) = pool {
        if batch_tokens * QWEN4_PLE_HEADS >= PARALLEL_ROW_THRESHOLD && p.num_threads() > 1 {
            p.parallel_for(batch_tokens, run_tokens);
            return;
        }
    }
    run_tokens(0, batch_tokens);
}

/// Convenience 16-head `Qwen4-35B-A3B` PLE gather with zero-alloc fused AVX-512 weighted
/// accumulation into `[batch_tokens, row_dim]` and 8-ahead cross-token `_mm_prefetch`.
pub fn gather_ple_iq4nl_16head_reduced(
    table_bytes: &[u8],
    row_dim: usize,
    head_row_indices: &[[usize; QWEN4_PLE_HEADS]],
    head_weights: Option<&[f32; QWEN4_PLE_HEADS]>,
    out_f32: &mut [f32],
) {
    let pool = if head_row_indices.len() * QWEN4_PLE_HEADS >= PARALLEL_ROW_THRESHOLD {
        Some(SpinPool::global())
    } else {
        None
    };
    gather_ple_iq4nl_16head_reduced_with_pool(
        pool,
        table_bytes,
        row_dim,
        head_row_indices,
        head_weights,
        out_f32,
    );
}

fn gather_engram_ngram_inner(
    pool: Option<&SpinPool>,
    table_bytes: &[u8],
    config: &EngramTableConfig,
    token_history: &[i32],
    target_positions: &[usize],
    row_indices: &mut Vec<usize>,
    out_f32: &mut [f32],
) {
    assert!(config.num_heads > 0 && config.num_heads <= 16);
    assert!(config.head_dim > 0 && config.head_dim.is_multiple_of(32));
    let total_dim = config.num_heads * config.head_dim;
    assert_eq!(out_f32.len(), target_positions.len() * total_dim);

    let total_rows = target_positions.len() * config.num_heads;
    if total_rows == 0 {
        return;
    }

    // 1. Pre-hash all (token, head) 3-gram indices into reusable zero-alloc scratch
    row_indices.clear();
    if row_indices.capacity() < total_rows {
        row_indices.reserve(total_rows - row_indices.len());
    }
    for &pos in target_positions {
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
            row_indices.push(hash_ngram_head(
                t2,
                t1,
                t0,
                config.head_primes[h],
                config.table_rows,
            ));
        }
    }

    // 2. Gather + prefetch-ahead + AVX-512 dequant (parallel across Zen 5 cores for large batches)
    let row_bytes = config.quant.row_bytes(config.head_dim);
    let head_dim = config.head_dim;
    let quant = config.quant;
    let tier = detect_cpu_features().tier;
    let indices_slice = row_indices.as_slice();
    let out_addr = out_f32.as_mut_ptr() as usize;
    let table_len = table_bytes.len();

    let run_range = |start: usize, end: usize| {
        let table_ptr = table_bytes.as_ptr();
        let prime_end = (start + PREFETCH_AHEAD_ROWS).min(end);
        for &ridx in &indices_slice[start..prime_end] {
            let off = ridx * row_bytes;
            if off + row_bytes <= table_len {
                prefetch_row_lines(unsafe { table_ptr.add(off) }, row_bytes);
            }
        }
        for slot in start..end {
            let pf_slot = slot + PREFETCH_AHEAD_ROWS;
            if pf_slot < end {
                let pf_off = indices_slice[pf_slot] * row_bytes;
                if pf_off + row_bytes <= table_len {
                    prefetch_row_lines(unsafe { table_ptr.add(pf_off) }, row_bytes);
                }
            }
            let off = indices_slice[slot] * row_bytes;
            let raw = &table_bytes[off..off + row_bytes];
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_addr as *mut f32).add(slot * head_dim),
                    head_dim,
                )
            };
            dequant_lookup_row(raw, dst, quant, tier);
        }
    };

    if let Some(p) = pool {
        if total_rows >= PARALLEL_ROW_THRESHOLD && p.num_threads() > 1 {
            p.parallel_for(total_rows, run_range);
            return;
        }
    }
    run_range(0, total_rows);
}

/// Fast host DeepSeek-V4 Engram N-gram gather with caller-owned zero-alloc [`PleGatherScratch`]
/// and optional [`SpinPool`] for multi-token `T = 1..2048` batched prefill prefetching.
#[allow(clippy::too_many_arguments)]
pub fn gather_engram_ngram_with_scratch(
    pool: Option<&SpinPool>,
    table_bytes: &[u8],
    config: &EngramTableConfig,
    token_history: &[i32],
    target_positions: &[usize],
    scratch: &mut PleGatherScratch,
    out_f32: &mut [f32],
) {
    gather_engram_ngram_inner(
        pool,
        table_bytes,
        config,
        token_history,
        target_positions,
        &mut scratch.row_indices,
        out_f32,
    );
}

/// Fast host DeepSeek-V4 Engram N-gram gather across `config.num_heads` hash heads.
///
/// Computes deterministic 3-gram indices from `token_history` at each target position `pos`
/// into reusable thread-local scratch, issues 8-row `_mm_prefetch` lookahead, and gathers
/// concatenated `[head_0, ..., head_{H-1}]` embeddings into
/// `out_f32[i * num_heads * head_dim ..]` (`0 ULP` exact across all 4 `LookupQuant` types).
pub fn gather_engram_ngram(
    table_bytes: &[u8],
    config: &EngramTableConfig,
    token_history: &[i32],
    target_positions: &[usize],
    out_f32: &mut [f32],
) {
    let total_rows = target_positions.len() * config.num_heads;
    let pool = if total_rows >= PARALLEL_ROW_THRESHOLD {
        Some(SpinPool::global())
    } else {
        None
    };
    ENGRAM_INDEX_SCRATCH.with(|cell| {
        let mut idx_buf = cell.borrow_mut();
        gather_engram_ngram_inner(
            pool,
            table_bytes,
            config,
            token_history,
            target_positions,
            &mut idx_buf,
            out_f32,
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{f32_to_bf16, f32_to_f16};
    use std::time::Instant;

    /// Verbatim `oflo-gguf::ref_dequant` formula for `QuantFormat::IQ4NL` (`ref_dequant.rs:131-140`).
    fn gguf_ref_dequant_iq4nl(raw: &[u8], dst: &mut [f32]) {
        for (b, blk) in raw.as_chunks::<18>().0.iter().enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..18];
            let out = &mut dst[b * 32..(b + 1) * 32];
            for j in 0..16 {
                let byte = qs[j];
                out[j] = d * IQ4NL_KVALUES[(byte & 0x0F) as usize] as f32;
                out[j + 16] = d * IQ4NL_KVALUES[(byte >> 4) as usize] as f32;
            }
        }
    }

    fn make_iq4nl_table(num_rows: usize, row_dim: usize) -> Vec<u8> {
        let blocks = row_dim / 32;
        let mut table = Vec::with_capacity(num_rows * blocks * IQ4_NL_BLOCK_BYTES);
        for r in 0..num_rows {
            for b in 0..blocks {
                let sign = if (r + b) % 3 == 0 { -1.0f32 } else { 1.0f32 };
                let d = f32_to_f16(sign * (0.01 * ((r % 7) as f32 + 1.0) + 0.002 * (b as f32)));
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
    fn ple_16head_iq4nl_simd_matches_gguf_ref_zero_ulp() {
        let row_dim = 128;
        let num_rows = 64;
        let table = make_iq4nl_table(num_rows, row_dim);
        let row_bytes = (row_dim / 32) * IQ4_NL_BLOCK_BYTES;

        // Verify per-row 0 ULP bitwise identity (`to_bits`) against verbatim oflo-gguf::ref_dequant
        for r in 0..num_rows {
            let raw = &table[r * row_bytes..(r + 1) * row_bytes];
            let mut simd_out = vec![0.0f32; row_dim];
            let mut ref_out = vec![0.0f32; row_dim];
            dequant_iq4nl_row(raw, &mut simd_out);
            gguf_ref_dequant_iq4nl(raw, &mut ref_out);
            for (d, (&got, &exp)) in simd_out.iter().zip(ref_out.iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "row {r} elem {d} non-zero ULP delta: got={got} exp={exp}"
                );
            }
        }

        // Also test odd-block count (row_dim = 96 = 3 blocks, exercises dual-block + 1-block tail!)
        let odd_dim = 96;
        let odd_table = make_iq4nl_table(8, odd_dim);
        let odd_rb = (odd_dim / 32) * IQ4_NL_BLOCK_BYTES;
        for r in 0..8 {
            let raw = &odd_table[r * odd_rb..(r + 1) * odd_rb];
            let mut simd_out = vec![0.0f32; odd_dim];
            let mut ref_out = vec![0.0f32; odd_dim];
            dequant_iq4nl_row(raw, &mut simd_out);
            gguf_ref_dequant_iq4nl(raw, &mut ref_out);
            for (d, (&got, &exp)) in simd_out.iter().zip(ref_out.iter()).enumerate() {
                assert_eq!(got.to_bits(), exp.to_bits(), "odd row {r} elem {d}");
            }
        }

        // Verify 16-head gather & zero-alloc fused weighted reduction (both unweighted & weighted, 0 ULP!)
        let heads = [[0, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 63]];
        let mut out_flat = vec![0.0f32; 16 * row_dim];
        gather_ple_iq4nl_heads(&table, row_dim, 16, &heads[0], &mut out_flat);

        let mut out_red = vec![0.0f32; row_dim];
        gather_ple_iq4nl_16head_reduced(&table, row_dim, &heads, None, &mut out_red);
        for d in 0..row_dim {
            let mut expected = 0.0f32;
            for h in 0..16 {
                expected += out_flat[h * row_dim + d];
            }
            assert_eq!(out_red[d].to_bits(), expected.to_bits());
        }

        let weights: [f32; 16] = std::array::from_fn(|h| 0.0625f32 * (h as f32 + 1.0));
        let mut out_w = vec![0.0f32; row_dim];
        gather_ple_iq4nl_16head_reduced(&table, row_dim, &heads, Some(&weights), &mut out_w);
        for d in 0..row_dim {
            let mut expected = 0.0f32;
            for h in 0..16 {
                expected += weights[h] * out_flat[h * row_dim + d];
            }
            assert_eq!(out_w[d].to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn ple_batched_t1_to_t2048_parallel_prefetch_zero_ulp_and_latency() {
        let row_dim = QWEN4_PLE_ROW_DIM;
        // 4096 rows = 288 KiB table exercising batched T=1..2048 gather + parallel SpinPool fan-out
        let num_rows = 4096usize;
        let table = make_iq4nl_table(num_rows, row_dim);
        let row_bytes = (row_dim / 32) * IQ4_NL_BLOCK_BYTES;

        // Verify T=2048 batched 16-head gather (`32,768` rows) matches scalar ref 0 ULP
        let batch_t = 2048usize;
        let row_indices: Vec<usize> = (0..batch_t * QWEN4_PLE_HEADS)
            .map(|i| (i.wrapping_mul(2654435761usize) >> 16) % num_rows)
            .collect();
        let mut out_batch = vec![0.0f32; row_indices.len() * row_dim];
        gather_ple_iq4nl_heads(&table, row_dim, QWEN4_PLE_HEADS, &row_indices, &mut out_batch);

        // Spot-check first, middle, and last 64 rows at 0 ULP bitwise identity
        let mut ref_row = vec![0.0f32; row_dim];
        for slot in [0usize, 1, 15, 255, 16_384, 32_766, 32_767] {
            let r = row_indices[slot];
            gguf_ref_dequant_iq4nl(&table[r * row_bytes..(r + 1) * row_bytes], &mut ref_row);
            for d in 0..row_dim {
                assert_eq!(
                    out_batch[slot * row_dim + d].to_bits(),
                    ref_row[d].to_bits(),
                    "T=2048 slot {slot} dim {d} mismatch"
                );
            }
        }

        // Measure T=1 and T=2048 gather latency cleanly
        let mut out_t1 = vec![0.0f32; QWEN4_PLE_HEADS * row_dim];
        for _ in 0..64 {
            gather_ple_iq4nl_heads(
                &table,
                row_dim,
                QWEN4_PLE_HEADS,
                &row_indices[..QWEN4_PLE_HEADS],
                &mut out_t1,
            );
        }
        let iters_t1 = 2_000usize;
        let t0 = Instant::now();
        for _ in 0..iters_t1 {
            gather_ple_iq4nl_heads(
                &table,
                row_dim,
                QWEN4_PLE_HEADS,
                &row_indices[..QWEN4_PLE_HEADS],
                &mut out_t1,
            );
        }
        let t1_us = t0.elapsed().as_secs_f64() * 1e6 / (iters_t1 as f64);

        let iters_t2048 = 10usize;
        let t1 = Instant::now();
        for _ in 0..iters_t2048 {
            gather_ple_iq4nl_heads(&table, row_dim, QWEN4_PLE_HEADS, &row_indices, &mut out_batch);
        }
        let t2048_us = t1.elapsed().as_secs_f64() * 1e6 / (iters_t2048 as f64);
        eprintln!(
            "[W3-S10 ple_gather] T=1 (16h x 128d IQ4_NL): {t1_us:.3} us/tok | T=2048 (32,768 rows parallel+prefetch): {t2048_us:.1} us ({:.3} us/tok)",
            t2048_us / (batch_t as f64)
        );
    }

    #[test]
    fn engram_3gram_gather_all_quants_zero_ulp_and_reusable_scratch() {
        let history: Vec<i32> = (0..128).map(|i| i * 37 + 11).collect();
        let positions: Vec<usize> = (0..64).map(|i| i * 2).collect();
        let mut scratch = PleGatherScratch::with_capacity(64, 8);
        let init_cap = scratch.capacity();

        for quant in [
            LookupQuant::Iq4Nl,
            LookupQuant::Q8_0,
            LookupQuant::F16,
            LookupQuant::Bf16,
        ] {
            let cfg = EngramTableConfig {
                num_heads: 8,
                head_dim: 64,
                table_rows: 128,
                quant,
                ..EngramTableConfig::default()
            };
            let rb = quant.row_bytes(cfg.head_dim);
            let table: Vec<u8> = match quant {
                LookupQuant::Iq4Nl => make_iq4nl_table(cfg.table_rows, cfg.head_dim),
                LookupQuant::Q8_0 => {
                    let mut v = Vec::with_capacity(cfg.table_rows * rb);
                    for r in 0..cfg.table_rows {
                        for b in 0..(cfg.head_dim / 32) {
                            v.extend_from_slice(&f32_to_f16(0.02 * (r % 5 + 1) as f32).to_le_bytes());
                            for j in 0..32 {
                                v.push(((r * 7 + b * 13 + j * 3) % 127) as i8 as u8);
                            }
                        }
                    }
                    v
                }
                LookupQuant::F16 => {
                    let mut v = Vec::with_capacity(cfg.table_rows * rb);
                    for r in 0..cfg.table_rows {
                        for j in 0..cfg.head_dim {
                            let val = ((r * 3 + j) as f32 - 50.0) * 0.01;
                            v.extend_from_slice(&f32_to_f16(val).to_le_bytes());
                        }
                    }
                    v
                }
                LookupQuant::Bf16 => {
                    let mut v = Vec::with_capacity(cfg.table_rows * rb);
                    for r in 0..cfg.table_rows {
                        for j in 0..cfg.head_dim {
                            let val = ((r * 5 + j) as f32 - 40.0) * 0.01;
                            v.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
                        }
                    }
                    v
                }
            };

            let mut out_parallel = vec![0.0f32; positions.len() * cfg.num_heads * cfg.head_dim];
            let mut out_scratch = vec![0.0f32; positions.len() * cfg.num_heads * cfg.head_dim];
            gather_engram_ngram(&table, &cfg, &history, &positions, &mut out_parallel);
            gather_engram_ngram_with_scratch(
                None,
                &table,
                &cfg,
                &history,
                &positions,
                &mut scratch,
                &mut out_scratch,
            );
            assert_eq!(out_parallel, out_scratch, "quant {quant:?} parallel vs scratch mismatch");
            assert_eq!(
                scratch.capacity(),
                init_cap,
                "PleGatherScratch must not reallocate on steady-state reuse"
            );

            // Verify 0 ULP vs scalar reference for each lookup quant
            for (ti, &pos) in positions.iter().enumerate() {
                let t0 = history.get(pos).copied().unwrap_or(0);
                let t1 = pos.checked_sub(1).and_then(|p| history.get(p).copied()).unwrap_or(0);
                let t2 = pos.checked_sub(2).and_then(|p| history.get(p).copied()).unwrap_or(0);
                for h in 0..cfg.num_heads {
                    let r = hash_ngram_head(t2, t1, t0, cfg.head_primes[h], cfg.table_rows);
                    let raw = &table[r * rb..(r + 1) * rb];
                    let got = &out_parallel[(ti * cfg.num_heads + h) * cfg.head_dim
                        ..(ti * cfg.num_heads + h + 1) * cfg.head_dim];
                    let mut exp = vec![0.0f32; cfg.head_dim];
                    dequant_lookup_row(raw, &mut exp, quant, SimdTier::Scalar);
                    for d in 0..cfg.head_dim {
                        assert_eq!(
                            got[d].to_bits(),
                            exp[d].to_bits(),
                            "engram quant={quant:?} ti={ti} h={h} d={d} ULP mismatch"
                        );
                    }
                }
            }
        }
    }
}
