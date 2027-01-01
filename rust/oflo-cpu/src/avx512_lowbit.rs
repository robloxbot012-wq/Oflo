//! Hand-tuned AMD Zen 5 AVX-512 (`avx512f,avx512bw,avx512vl,avx512vbmi,f16c`) low-bit
//! `OfloTile128` GEMV (`M=1`) and multi-token batched GEMM (`M=2..8`) microkernels for
//! `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, and `IQ1_M`.
//!
//! **Zen 5 Microarchitecture Highlights:**
//! - **Pre-unpacked 64B-aligned L1D-resident LUTs** (`4–16 KiB` per format, well inside Zen 5's
//!   `48 KiB` L1D cache): eliminates high-latency `vgather` instructions and integer-to-float
//!   unpack chains while remaining 0-ULP bit-exact vs canonical GGUF v3 codebooks:
//!   - `IQ3S_GRID_F32` (`8 KiB`), `IQ3XXS_GRID_F32` (`4 KiB`, pre-scaled `* 0.5`),
//!   - `IQ2XXS_GRID_F32` (`8 KiB`, `* 0.25`), `IQ2XS_GRID_F32` (`16 KiB`, `* 0.25`),
//!   - `IQ2S_GRID_F16` (`16 KiB`, 0-ULP exact FP16 `* 0.25` + hardware `vcvtph2ps`),
//!   - `IQ1S_GRID_I8` (`16 KiB`, unpacked `{-1, 0, +1}` for both `IQ1_S` and `IQ1_M`).
//! - **VBMI `VPERMT2B` (`_mm512_permutex2var_epi8`)** decodes 64 `KSIGNS_IQ2XS` sign-mask bytes
//!   (= 2 full 256-element rows) in a single instruction for `IQ3_XXS`, `IQ2_XXS`, and `IQ2_XS`
//!   (with runtime `detect_cpu_features().avx512vbmi` dispatch and non-VBMI fallback).
//! - **Pre-shifted `u64`-packed index buffers + `VPERMPS` scale LUTs**: computes all 32–64 grid
//!   offsets for a row in 1–2 ZMM ops, packs 4 `u16` offsets per `u64` (zero `vpextr`, zero
//!   branches, minimal L1D loads), and decodes sub-block scales via single-cycle `vpermps`.
//! - **4-row ZMM register blocking (`M=1`) + 2-row `R x M` batched GEMM (`M=2..8`)**: reads and
//!   dequantizes every low-bit weight superblock ONCE per token batch over a 64B-aligned
//!   `AlignedXPanel256<M>` activation panel, with algebraic delta factoring for `IQ1_S`/`IQ1_M`
//!   and software `_mm_prefetch(_MM_HINT_T0)` lookahead.

#[cfg(target_arch = "x86_64")]
use crate::{QuantFormat, OFLO_TILE_ROWS};

/// Constant ternary offset used by `IQ1_S` and `IQ1_M` (exact match to `kIq1sDelta`).
pub(crate) const IQ1S_DELTA: f32 = 0.125f32;

// ============================================================================
// 64B-Aligned Compile-Time Unpacked L1D-Resident LUTs (0-ULP Exact vs GGUF v3)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Aligned64<T>(T);

/// Exact 0-ULP conversion of `(v as f32) * 0.25` to IEEE-754 binary16 for all `v in 0..=255`.
/// Since `v <= 255` has at most 8 significant bits and FP16 has 11 bits of precision (10 stored
/// mantissa + implicit 1), every `v / 4.0` is an exact normal FP16 number (exponent `13..=20`).
#[cfg(target_arch = "x86_64")]
const fn u8_quarter_to_f16(v: u8) -> u16 {
    if v == 0 {
        return 0;
    }
    let m = v as u32;
    let msb = 31 - m.leading_zeros();
    let exp = msb + 13;
    let mant = (m << (10 - msb)) & 0x03FF;
    ((exp << 10) | mant) as u16
}

#[cfg(target_arch = "x86_64")]
const fn build_iq3s_grid_f32() -> [[f32; 4]; 512] {
    let mut out = [[0.0f32; 4]; 512];
    let mut i = 0usize;
    while i < 512 {
        let g = IQ3S_GRID[i];
        out[i] = [
            (g & 0xFF) as f32,
            ((g >> 8) & 0xFF) as f32,
            ((g >> 16) & 0xFF) as f32,
            ((g >> 24) & 0xFF) as f32,
        ];
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_iq3xxs_grid_f32() -> [[f32; 4]; 256] {
    let mut out = [[0.0f32; 4]; 256];
    let mut i = 0usize;
    while i < 256 {
        let g = IQ3XXS_GRID[i];
        out[i] = [
            ((g & 0xFF) as f32) * 0.5f32,
            (((g >> 8) & 0xFF) as f32) * 0.5f32,
            (((g >> 16) & 0xFF) as f32) * 0.5f32,
            (((g >> 24) & 0xFF) as f32) * 0.5f32,
        ];
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_iq2xxs_grid_f32() -> [[f32; 8]; 256] {
    let mut out = [[0.0f32; 8]; 256];
    let mut i = 0usize;
    while i < 256 {
        let g = IQ2XXS_GRID[i];
        let mut j = 0usize;
        while j < 8 {
            out[i][j] = (((g >> (j * 8)) & 0xFF) as f32) * 0.25f32;
            j += 1;
        }
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_iq2xs_grid_f32() -> [[f32; 8]; 512] {
    let mut out = [[0.0f32; 8]; 512];
    let mut i = 0usize;
    while i < 512 {
        let g = IQ2XS_GRID[i];
        let mut j = 0usize;
        while j < 8 {
            out[i][j] = (((g >> (j * 8)) & 0xFF) as f32) * 0.25f32;
            j += 1;
        }
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_iq2s_grid_f16() -> [[u16; 8]; 1024] {
    let mut out = [[0u16; 8]; 1024];
    let mut i = 0usize;
    while i < 1024 {
        let g = IQ2S_GRID[i];
        let mut j = 0usize;
        while j < 8 {
            out[i][j] = u8_quarter_to_f16(((g >> (j * 8)) & 0xFF) as u8);
            j += 1;
        }
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_iq1s_grid_i8() -> [[i8; 8]; 2048] {
    let mut out = [[0i8; 8]; 2048];
    let mut i = 0usize;
    while i < 2048 {
        let g = IQ1S_GRID_GPU[i];
        out[i] = [
            ((g & 0x0F) as i8) - 1,
            (((g >> 8) & 0x0F) as i8) - 1,
            (((g >> 16) & 0x0F) as i8) - 1,
            (((g >> 24) & 0x0F) as i8) - 1,
            (((g >> 4) & 0x0F) as i8) - 1,
            (((g >> 12) & 0x0F) as i8) - 1,
            (((g >> 20) & 0x0F) as i8) - 1,
            (((g >> 28) & 0x0F) as i8) - 1,
        ];
        i += 1;
    }
    out
}

/// 8 KiB pre-unpacked FP32 LUT for `IQ3_S` (`512 x 4 x f32`).
#[cfg(target_arch = "x86_64")]
static IQ3S_GRID_F32: Aligned64<[[f32; 4]; 512]> = Aligned64(build_iq3s_grid_f32());

/// 4 KiB pre-unpacked `* 0.5` FP32 LUT for `IQ3_XXS` (`256 x 4 x f32`).
#[cfg(target_arch = "x86_64")]
static IQ3XXS_GRID_F32: Aligned64<[[f32; 4]; 256]> = Aligned64(build_iq3xxs_grid_f32());

/// 8 KiB pre-unpacked `* 0.25` FP32 LUT for `IQ2_XXS` (`256 x 8 x f32`).
#[cfg(target_arch = "x86_64")]
static IQ2XXS_GRID_F32: Aligned64<[[f32; 8]; 256]> = Aligned64(build_iq2xxs_grid_f32());

/// 16 KiB pre-unpacked `* 0.25` FP32 LUT for `IQ2_XS` (`512 x 8 x f32`).
#[cfg(target_arch = "x86_64")]
static IQ2XS_GRID_F32: Aligned64<[[f32; 8]; 512]> = Aligned64(build_iq2xs_grid_f32());

/// 16 KiB pre-unpacked `* 0.25` 0-ULP FP16 LUT for `IQ2_S` (`1024 x 8 x f16`).
#[cfg(target_arch = "x86_64")]
static IQ2S_GRID_F16: Aligned64<[[u16; 8]; 1024]> = Aligned64(build_iq2s_grid_f16());

/// 16 KiB pre-unpacked `{-1, 0, +1}` `i8` LUT shared by `IQ1_S` and `IQ1_M` (`2048 x 8 x i8`).
#[cfg(target_arch = "x86_64")]
static IQ1S_GRID_I8: Aligned64<[[i8; 8]; 2048]> = Aligned64(build_iq1s_grid_i8());

/// 64B-aligned copy of `KSIGNS_IQ2XS` (`2 x 64B` ZMM registers for 1-instruction `VPERMT2B`).
#[cfg(target_arch = "x86_64")]
static KSIGNS_ALIGNED: Aligned64<[u8; 128]> = Aligned64(KSIGNS_IQ2XS);

/// `VPERMPS` scale table for `IQ3_S`: `1 + 2 * sc_nib` (`sc_nib in 0..16`).
#[cfg(target_arch = "x86_64")]
static IQ3S_SCALE_LUT: Aligned64<[f32; 16]> = Aligned64([
    1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0, 23.0, 25.0, 27.0, 29.0, 31.0,
]);

/// `VPERMPS` scale table for `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`: `0.5 + nib`.
#[cfg(target_arch = "x86_64")]
static IQ2_SCALE_LUT: Aligned64<[f32; 16]> = Aligned64([
    0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5,
]);

/// `VPERMPS` scale table for `IQ1_S` / `IQ1_M`: `2 * ls + 1` (`ls in 0..8`, repeated).
#[cfg(target_arch = "x86_64")]
static IQ1_SCALE_LUT: Aligned64<[f32; 16]> = Aligned64([
    1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0,
]);

/// `VPERMT2D` indices to extract even `u32` lanes (`aux0`) across two `IQ2_XXS` rows.
#[cfg(target_arch = "x86_64")]
static IQ2XXS_EVEN_IDX: Aligned64<[i32; 16]> =
    Aligned64([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]);

/// `VPERMT2D` indices to extract odd `u32` lanes (`aux1`) across two `IQ2_XXS` rows.
#[cfg(target_arch = "x86_64")]
static IQ2XXS_ODD_IDX: Aligned64<[i32; 16]> =
    Aligned64([1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]);

/// `VPERMW` indices duplicating 8 `u16` values 4x each across 32 `u16` lanes.
#[cfg(target_arch = "x86_64")]
static DUP4_U16_LUT: Aligned64<[i16; 32]> = Aligned64([
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
]);

/// `VPSRLVW` bit-shift counts for `IQ2_S` 2-bit `qh` extraction.
#[cfg(target_arch = "x86_64")]
static IQ2S_SHIFT_U16: Aligned64<[i16; 32]> = Aligned64([
    0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6,
]);

/// `VPSRLVW` bit-shift counts for `IQ1_S` 3-bit `qh` extraction.
#[cfg(target_arch = "x86_64")]
static IQ1S_SHIFT_U16: Aligned64<[i16; 32]> = Aligned64([
    0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9,
]);

/// `VPERMD` indices duplicating 4 `u32` scale words 4x each across 16 lanes for `IQ1_M`.
#[cfg(target_arch = "x86_64")]
static IQ1M_SC_DUP_IDX: Aligned64<[i32; 16]> =
    Aligned64([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]);

/// `VPSRLVD` bit-shift counts extracting 4 x 3-bit scales from each `IQ1_M` `u16` word.
#[cfg(target_arch = "x86_64")]
static IQ1M_SC_SHIFT: Aligned64<[i32; 16]> =
    Aligned64([0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9]);

/// 64B-aligned L1D-resident activation panel for a 256-column tile across `M <= 8` tokens.
/// Layout `data[k16][t]` eliminates 4K-aliasing on power-of-2 `cols` and collapses `M` pointers.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct AlignedXPanel256<const M: usize> {
    data: [[[f32; 16]; M]; 16],
}

// ============================================================================
// Pure `avx512f/bw/vl/f16c` Low-Level Helpers (Zero `avx512dq` Dependencies!)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_u16_ptr(p: *const u8) -> u16 {
    u16::from_le_bytes([*p, *p.add(1)])
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_u32_ptr(p: *const u8) -> u32 {
    u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
}

/// Pure `avx512f` high-256-bit FP32 extraction (`vextractf64x4`, avoids `avx512dq` `vextractf32x8`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn extract_hi256_ps(v: std::arch::x86_64::__m512) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))
}

/// Pure `avx512f` concatenation of two `__m256` -> `__m512` (`vinsertf64x4`, avoids `avx512dq`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn concat_f32x8(
    lo: std::arch::x86_64::__m256,
    hi: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    _mm512_castpd_ps(_mm512_insertf64x4(
        _mm512_castps_pd(_mm512_castps256_ps512(lo)),
        _mm256_castps_pd(hi),
        1,
    ))
}

/// Pure `avx512f` concatenation of four `__m128` -> `__m512`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn concat_f32x4x4(
    a: std::arch::x86_64::__m128,
    b: std::arch::x86_64::__m128,
    c: std::arch::x86_64::__m128,
    d: std::arch::x86_64::__m128,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let lo = _mm256_insertf128_ps(_mm256_castps128_ps256(a), b, 1);
    let hi = _mm256_insertf128_ps(_mm256_castps128_ps256(c), d, 1);
    concat_f32x8(lo, hi)
}

/// Pure `avx512f` concatenation of two `__m256i` -> `__m512i` (`vinserti64x4`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn concat_i64x4(
    lo: std::arch::x86_64::__m256i,
    hi: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1)
}

/// Hardware F16C batch conversion of 32 `u16` FP16 scales into `[f32; 32]` in 2 ZMM ops.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
#[inline]
unsafe fn load_f16x32_lowbit(ptr: *const u16) -> [f32; 32] {
    use std::arch::x86_64::*;
    let mut out = [0.0f32; 32];
    _mm512_storeu_ps(
        out.as_mut_ptr(),
        _mm512_cvtph_ps(_mm256_loadu_si256(ptr as *const __m256i)),
    );
    _mm512_storeu_ps(
        out.as_mut_ptr().add(16),
        _mm512_cvtph_ps(_mm256_loadu_si256(ptr.add(16) as *const __m256i)),
    );
    out
}

/// Branchless horizontal sum of one 256-bit FP32 YMM register -> `f32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn hsum1_ymm_ps(y: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let x = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1));
    let s1 = _mm_add_ps(x, _mm_movehdup_ps(x));
    let s2 = _mm_add_ss(s1, _mm_movehl_ps(s1, s1));
    _mm_cvtss_f32(s2)
}

/// Branchless pure-`avx512f` horizontal sum of one 512-bit FP32 ZMM register -> `f32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn hsum1_zmm_ps(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let y = _mm256_add_ps(_mm512_castps512_ps256(v), extract_hi256_ps(v));
    hsum1_ymm_ps(y)
}

/// Branchless 4-way horizontal sum of four 256-bit FP32 YMM registers -> `__m128`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn hsum4_ymm_ps(
    y0: std::arch::x86_64::__m256,
    y1: std::arch::x86_64::__m256,
    y2: std::arch::x86_64::__m256,
    y3: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let x0 = _mm_add_ps(_mm256_castps256_ps128(y0), _mm256_extractf128_ps(y0, 1));
    let x1 = _mm_add_ps(_mm256_castps256_ps128(y1), _mm256_extractf128_ps(y1, 1));
    let x2 = _mm_add_ps(_mm256_castps256_ps128(y2), _mm256_extractf128_ps(y2, 1));
    let x3 = _mm_add_ps(_mm256_castps256_ps128(y3), _mm256_extractf128_ps(y3, 1));
    let t0 = _mm_unpacklo_ps(x0, x1);
    let t1 = _mm_unpacklo_ps(x2, x3);
    let t2 = _mm_unpackhi_ps(x0, x1);
    let t3 = _mm_unpackhi_ps(x2, x3);
    let s0 = _mm_add_ps(t0, t2);
    let s1 = _mm_add_ps(t1, t3);
    _mm_add_ps(_mm_movelh_ps(s0, s1), _mm_movehl_ps(s1, s0))
}

/// Branchless pure-`avx512f` 4-way horizontal sum of four ZMM registers -> `__m128`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn hsum4_zmm_ps(
    a0: std::arch::x86_64::__m512,
    a1: std::arch::x86_64::__m512,
    a2: std::arch::x86_64::__m512,
    a3: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let y0 = _mm256_add_ps(_mm512_castps512_ps256(a0), extract_hi256_ps(a0));
    let y1 = _mm256_add_ps(_mm512_castps512_ps256(a1), extract_hi256_ps(a1));
    let y2 = _mm256_add_ps(_mm512_castps512_ps256(a2), extract_hi256_ps(a2));
    let y3 = _mm256_add_ps(_mm512_castps512_ps256(a3), extract_hi256_ps(a3));
    hsum4_ymm_ps(y0, y1, y2, y3)
}

/// Reduces four ZMM accumulators and adds `[sum0, sum1, sum2, sum3]` into `y_ptr[0..4]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn hsum4_add_to_y(
    a0: std::arch::x86_64::__m512,
    a1: std::arch::x86_64::__m512,
    a2: std::arch::x86_64::__m512,
    a3: std::arch::x86_64::__m512,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let s = hsum4_zmm_ps(a0, a1, a2, a3);
    _mm_storeu_ps(y_ptr, _mm_add_ps(_mm_loadu_ps(y_ptr), s));
}

/// Reduces `M` ZMM accumulators (`M <= 8`) for one row and adds into `y_acc[t][row]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn reduce_and_accum_m<const M: usize>(
    acc: &[std::arch::x86_64::__m512; M],
    y_acc: &mut [[f32; 32]; M],
    row: usize,
) {
    use std::arch::x86_64::*;
    if M >= 4 {
        let mut s0 = [0.0f32; 4];
        _mm_storeu_ps(s0.as_mut_ptr(), hsum4_zmm_ps(acc[0], acc[1], acc[2], acc[3]));
        y_acc[0][row] += s0[0];
        y_acc[1][row] += s0[1];
        y_acc[2][row] += s0[2];
        y_acc[3][row] += s0[3];
        if M == 8 {
            let mut s1 = [0.0f32; 4];
            _mm_storeu_ps(s1.as_mut_ptr(), hsum4_zmm_ps(acc[4], acc[5], acc[6], acc[7]));
            y_acc[4][row] += s1[0];
            y_acc[5][row] += s1[1];
            y_acc[6][row] += s1[2];
            y_acc[7][row] += s1[3];
        } else {
            let mut t = 4;
            while t < M {
                y_acc[t][row] += hsum1_zmm_ps(acc[t]);
                t += 1;
            }
        }
    } else {
        let mut t = 0;
        while t < M {
            y_acc[t][row] += hsum1_zmm_ps(acc[t]);
            t += 1;
        }
    }
}

/// Applies 1-cycle masked FP32 sign flip (`vpxord`) using a 16-bit `__mmask16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn apply_sign_mask16(
    mag: std::arch::x86_64::__m512,
    sign_mask: u16,
    sign_bit_i32: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let bits = _mm512_castps_si512(mag);
    _mm512_castsi512_ps(_mm512_mask_xor_epi32(bits, sign_mask, bits, sign_bit_i32))
}

/// Loads 16 `f32` magnitudes from a 4-float-entry LUT (`IQ3_S` / `IQ3_XXS`) using 4 pre-shifted
/// `u16` byte-offsets (`idx << 4`) packed inside one `u64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_f32x4x4_packed64(lut_base: *const u8, packed: u64) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let a = _mm_load_ps(lut_base.add((packed & 0xFFFF) as usize) as *const f32);
    let b = _mm_load_ps(lut_base.add(((packed >> 16) & 0xFFFF) as usize) as *const f32);
    let c = _mm_load_ps(lut_base.add(((packed >> 32) & 0xFFFF) as usize) as *const f32);
    let d = _mm_load_ps(lut_base.add((packed >> 48) as usize) as *const f32);
    concat_f32x4x4(a, b, c, d)
}

/// Loads 16 `f32` magnitudes from an 8-float-entry LUT (`IQ2_XXS` / `IQ2_XS`) using two
/// pre-shifted `u16` byte-offsets (`idx << 5`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_f32x8x2_off(
    lut_base: *const u8,
    off0: usize,
    off1: usize,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let lo = _mm256_load_ps(lut_base.add(off0) as *const f32);
    let hi = _mm256_load_ps(lut_base.add(off1) as *const f32);
    concat_f32x8(lo, hi)
}

/// Loads 16 `f32` magnitudes from the 16 KiB `IQ2S_GRID_F16` LUT (`1024 x 8 x f16`) using two
/// pre-shifted `u16` byte-offsets (`idx << 4`) and hardware `vcvtph2ps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
#[inline]
unsafe fn load_iq2s_f16x8x2_off(
    lut_base: *const u8,
    off0: usize,
    off1: usize,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let lo = _mm_load_si128(lut_base.add(off0) as *const __m128i);
    let hi = _mm_load_si128(lut_base.add(off1) as *const __m128i);
    let h16 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    _mm512_cvtph_ps(h16)
}

/// Loads 16 ternary `{-1.0, 0.0, +1.0}` FP32 weights from `IQ1S_GRID_I8` (`2048 x 8 x i8`)
/// using two `0..2047` indices (hardware `*8` SIB scaling).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_iq1_i8x8x2(
    lut_u64: *const u64,
    idx0: usize,
    idx1: usize,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let w0 = *lut_u64.add(idx0) as i64;
    let w1 = *lut_u64.add(idx1) as i64;
    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_set_epi64x(w1, w0)))
}

/// Unpacks 16 `aux32` words (two 256-element rows) into 64 7-bit `KSIGNS_IQ2XS` indices in one ZMM.
/// Bit layout per `aux32`: `[6:0] -> byte 0`, `[13:7] -> byte 1`, `[20:14] -> byte 2`, `[27:21] -> byte 3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn unpack_aux32x16_to_ksign_idx(
    aux16: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let p0 = _mm512_and_si512(aux16, _mm512_set1_epi32(0x0000_007F));
    let p1 = _mm512_and_si512(_mm512_slli_epi32(aux16, 1), _mm512_set1_epi32(0x0000_7F00));
    let p2 = _mm512_and_si512(_mm512_slli_epi32(aux16, 2), _mm512_set1_epi32(0x007F_0000));
    let p3 = _mm512_and_si512(_mm512_slli_epi32(aux16, 3), _mm512_set1_epi32(0x7F00_0000));
    let p012 = _mm512_ternarylogic_epi32(p0, p1, p2, 0xFE);
    _mm512_or_si512(p012, p3)
}

/// Single-instruction VBMI (`vpermt2b`) lookup of 64 `KSIGNS_IQ2XS` sign-mask bytes -> 32 `u16` masks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline]
unsafe fn ksigns_lookup64_vbmi(
    idx64: std::arch::x86_64::__m512i,
    ks_lo: std::arch::x86_64::__m512i,
    ks_hi: std::arch::x86_64::__m512i,
) -> [u16; 32] {
    use std::arch::x86_64::*;
    let masks = _mm512_permutex2var_epi8(ks_lo, idx64, ks_hi);
    let mut out = [0u16; 32];
    _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, masks);
    out
}

/// Non-VBMI fallback lookup of 64 `KSIGNS_IQ2XS` sign-mask bytes -> 32 `u16` masks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn ksigns_lookup64_scalar(idx64: std::arch::x86_64::__m512i) -> [u16; 32] {
    use std::arch::x86_64::*;
    let mut idx = [0u8; 64];
    _mm512_storeu_si512(idx.as_mut_ptr() as *mut __m512i, idx64);
    let ks = KSIGNS_ALIGNED.0.as_ptr();
    let mut out = [0u16; 32];
    for i in 0..32 {
        let s0 = *ks.add((idx[i * 2] & 0x7F) as usize) as u16;
        let s1 = *ks.add((idx[i * 2 + 1] & 0x7F) as usize) as u16;
        out[i] = s0 | (s1 << 8);
    }
    out
}

/// Packs 256 activations for `M` tokens into `AlignedXPanel256<M>`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn pack_x256<const M: usize>(
    x_ptrs: &[*const f32; M],
    k_off: usize,
    panel: &mut AlignedXPanel256<M>,
) {
    use std::arch::x86_64::*;
    for (t, &xp_base) in x_ptrs.iter().enumerate() {
        let xp = xp_base.add(k_off);
        for (k16, row) in panel.data.iter_mut().enumerate() {
            let v = _mm512_loadu_ps(xp.add(k16 * 16));
            _mm512_store_ps(row[t].as_mut_ptr(), v);
        }
    }
}

/// Computes `IQ1S_DELTA * sum(x[sub*32 .. sub*32+32])` for all 8 sub-blocks (`M=1`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn compute_x_sum32_delta(x_ptr: *const f32) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let s0 = _mm512_add_ps(_mm512_loadu_ps(x_ptr), _mm512_loadu_ps(x_ptr.add(16)));
    let s1 = _mm512_add_ps(_mm512_loadu_ps(x_ptr.add(32)), _mm512_loadu_ps(x_ptr.add(48)));
    let s2 = _mm512_add_ps(_mm512_loadu_ps(x_ptr.add(64)), _mm512_loadu_ps(x_ptr.add(80)));
    let s3 = _mm512_add_ps(_mm512_loadu_ps(x_ptr.add(96)), _mm512_loadu_ps(x_ptr.add(112)));
    let s4 = _mm512_add_ps(_mm512_loadu_ps(x_ptr.add(128)), _mm512_loadu_ps(x_ptr.add(144)));
    let s5 = _mm512_add_ps(_mm512_loadu_ps(x_ptr.add(160)), _mm512_loadu_ps(x_ptr.add(176)));
    let s6 = _mm512_add_ps(_mm512_loadu_ps(x_ptr.add(192)), _mm512_loadu_ps(x_ptr.add(208)));
    let s7 = _mm512_add_ps(_mm512_loadu_ps(x_ptr.add(224)), _mm512_loadu_ps(x_ptr.add(240)));
    let lo = hsum4_zmm_ps(s0, s1, s2, s3);
    let hi = hsum4_zmm_ps(s4, s5, s6, s7);
    let v = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
    _mm256_mul_ps(v, _mm256_set1_ps(IQ1S_DELTA))
}

/// Fuses `pack_x256` with `compute_x_sum32_delta` across `M` tokens (`IQ1_S` batched).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn pack_x256_and_sum32_delta<const M: usize>(
    x_ptrs: &[*const f32; M],
    k_off: usize,
    panel: &mut AlignedXPanel256<M>,
) -> [std::arch::x86_64::__m256; M] {
    use std::arch::x86_64::*;
    let delta_v = _mm256_set1_ps(IQ1S_DELTA);
    let mut out = [_mm256_setzero_ps(); M];
    for t in 0..M {
        let xp = x_ptrs[t].add(k_off);
        let mut s = [_mm512_setzero_ps(); 8];
        for (sub, slot) in s.iter_mut().enumerate() {
            let v0 = _mm512_loadu_ps(xp.add(sub * 32));
            let v1 = _mm512_loadu_ps(xp.add(sub * 32 + 16));
            _mm512_store_ps(panel.data[sub * 2][t].as_mut_ptr(), v0);
            _mm512_store_ps(panel.data[sub * 2 + 1][t].as_mut_ptr(), v1);
            *slot = _mm512_add_ps(v0, v1);
        }
        let lo = hsum4_zmm_ps(s[0], s[1], s[2], s[3]);
        let hi = hsum4_zmm_ps(s[4], s[5], s[6], s[7]);
        let full = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
        out[t] = _mm256_mul_ps(full, delta_v);
    }
    out
}

/// Computes split `(xd_even, xd_odd)` where `xd_even[k] = 0.125 * sum(x[k*16..k*16+8])` and
/// `xd_odd[k] = 0.125 * sum(x[k*16+8..k*16+16])` for `k in 0..16` (`IQ1_M` `M=1`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn compute_x_sum8_delta_split(
    x_ptr: *const f32,
) -> (std::arch::x86_64::__m512, std::arch::x86_64::__m512) {
    use std::arch::x86_64::*;
    let delta_v = _mm512_set1_ps(IQ1S_DELTA);
    let mut eq = [_mm_setzero_ps(); 4];
    let mut oq = [_mm_setzero_ps(); 4];
    for blk in 0..4usize {
        let base = blk * 64;
        eq[blk] = hsum4_ymm_ps(
            _mm256_loadu_ps(x_ptr.add(base)),
            _mm256_loadu_ps(x_ptr.add(base + 16)),
            _mm256_loadu_ps(x_ptr.add(base + 32)),
            _mm256_loadu_ps(x_ptr.add(base + 48)),
        );
        oq[blk] = hsum4_ymm_ps(
            _mm256_loadu_ps(x_ptr.add(base + 8)),
            _mm256_loadu_ps(x_ptr.add(base + 24)),
            _mm256_loadu_ps(x_ptr.add(base + 40)),
            _mm256_loadu_ps(x_ptr.add(base + 56)),
        );
    }
    let xd_even = _mm512_mul_ps(concat_f32x4x4(eq[0], eq[1], eq[2], eq[3]), delta_v);
    let xd_odd = _mm512_mul_ps(concat_f32x4x4(oq[0], oq[1], oq[2], oq[3]), delta_v);
    (xd_even, xd_odd)
}

/// Fuses `pack_x256` with `compute_x_sum8_delta_split` across `M` tokens (`IQ1_M` batched).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn pack_x256_and_sum8_delta<const M: usize>(
    x_ptrs: &[*const f32; M],
    k_off: usize,
    panel: &mut AlignedXPanel256<M>,
) -> ([std::arch::x86_64::__m512; M], [std::arch::x86_64::__m512; M]) {
    use std::arch::x86_64::*;
    let delta_v = _mm512_set1_ps(IQ1S_DELTA);
    let mut evens = [_mm512_setzero_ps(); M];
    let mut odds = [_mm512_setzero_ps(); M];
    for t in 0..M {
        let xp = x_ptrs[t].add(k_off);
        let mut eq = [_mm_setzero_ps(); 4];
        let mut oq = [_mm_setzero_ps(); 4];
        for blk in 0..4usize {
            let k0 = blk * 4;
            let v0 = _mm512_loadu_ps(xp.add(k0 * 16));
            let v1 = _mm512_loadu_ps(xp.add((k0 + 1) * 16));
            let v2 = _mm512_loadu_ps(xp.add((k0 + 2) * 16));
            let v3 = _mm512_loadu_ps(xp.add((k0 + 3) * 16));
            _mm512_store_ps(panel.data[k0][t].as_mut_ptr(), v0);
            _mm512_store_ps(panel.data[k0 + 1][t].as_mut_ptr(), v1);
            _mm512_store_ps(panel.data[k0 + 2][t].as_mut_ptr(), v2);
            _mm512_store_ps(panel.data[k0 + 3][t].as_mut_ptr(), v3);
            eq[blk] = hsum4_ymm_ps(
                _mm512_castps512_ps256(v0),
                _mm512_castps512_ps256(v1),
                _mm512_castps512_ps256(v2),
                _mm512_castps512_ps256(v3),
            );
            oq[blk] = hsum4_ymm_ps(
                extract_hi256_ps(v0),
                extract_hi256_ps(v1),
                extract_hi256_ps(v2),
                extract_hi256_ps(v3),
            );
        }
        evens[t] = _mm512_mul_ps(concat_f32x4x4(eq[0], eq[1], eq[2], eq[3]), delta_v);
        odds[t] = _mm512_mul_ps(concat_f32x4x4(oq[0], oq[1], oq[2], oq[3]), delta_v);
    }
    (evens, odds)
}

/// Unpacks 8 scale bytes (`16 x 4-bit` nibbles) into 16 scaled FP32 values via 1-cycle `vpermps`
/// for `IQ2_XS` and `IQ2_S`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn unpack_iq2_16scales(
    sc_row: *const u8,
    d: f32,
    scale_lut: std::arch::x86_64::__m512,
) -> [f32; 16] {
    use std::arch::x86_64::*;
    let raw = _mm_loadl_epi64(sc_row as *const __m128i);
    let mask_f = _mm_set1_epi8(0x0F);
    let lo = _mm_and_si128(raw, mask_f);
    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_f);
    let nib16 = _mm_unpacklo_epi8(lo, hi);
    let sv = _mm512_mul_ps(
        _mm512_set1_ps(d),
        _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib16), scale_lut),
    );
    let mut out = [0.0f32; 16];
    _mm512_storeu_ps(out.as_mut_ptr(), sv);
    out
}

/// Unpacks 4 rows of `IQ3_S` scales (16 contiguous bytes -> 32 nibbles) via 1 `vmovdqu` + 2 `vpermps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn unpack_iq3s_4row_scales(
    sc_quad: *const u8,
    d: &[f32; 32],
    lr: usize,
    scale_lut: std::arch::x86_64::__m512,
) -> ([f32; 16], [f32; 16]) {
    use std::arch::x86_64::*;
    let raw = _mm_loadu_si128(sc_quad as *const __m128i);
    let mask_f = _mm_set1_epi8(0x0F);
    let lo = _mm_and_si128(raw, mask_f);
    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_f);
    let nib01 = _mm_unpacklo_epi8(lo, hi);
    let nib23 = _mm_unpackhi_epi8(lo, hi);
    let dv01 = concat_f32x8(
        _mm256_set1_ps(*d.get_unchecked(lr)),
        _mm256_set1_ps(*d.get_unchecked(lr + 1)),
    );
    let dv23 = concat_f32x8(
        _mm256_set1_ps(*d.get_unchecked(lr + 2)),
        _mm256_set1_ps(*d.get_unchecked(lr + 3)),
    );
    let sv01 = _mm512_mul_ps(
        dv01,
        _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib01), scale_lut),
    );
    let sv23 = _mm512_mul_ps(
        dv23,
        _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib23), scale_lut),
    );
    let mut s01 = [0.0f32; 16];
    let mut s23 = [0.0f32; 16];
    _mm512_storeu_ps(s01.as_mut_ptr(), sv01);
    _mm512_storeu_ps(s23.as_mut_ptr(), sv23);
    (s01, s23)
}

/// Unpacks 2 rows of `IQ3_S` scales (8 bytes -> 16 nibbles = 8 scales/row) via one `vpermps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn unpack_iq3s_2row_scales(
    sc_pair: *const u8,
    d0: f32,
    d1: f32,
    scale_lut: std::arch::x86_64::__m512,
) -> ([f32; 8], [f32; 8]) {
    use std::arch::x86_64::*;
    let raw = _mm_loadl_epi64(sc_pair as *const __m128i);
    let mask_f = _mm_set1_epi8(0x0F);
    let lo = _mm_and_si128(raw, mask_f);
    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_f);
    let nib16 = _mm_unpacklo_epi8(lo, hi);
    let dv = concat_f32x8(_mm256_set1_ps(d0), _mm256_set1_ps(d1));
    let sv = _mm512_mul_ps(
        dv,
        _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib16), scale_lut),
    );
    let mut s0 = [0.0f32; 8];
    let mut s1 = [0.0f32; 8];
    _mm256_storeu_ps(s0.as_mut_ptr(), _mm512_castps512_ps256(sv));
    _mm256_storeu_ps(s1.as_mut_ptr(), extract_hi256_ps(sv));
    (s0, s1)
}

/// Unpacks 1 row of `IQ3_S` scales (4 bytes -> 8 nibbles) via `vpermps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn unpack_iq3s_1row_scales(
    sc_row: *const u8,
    d: f32,
    scale_lut: std::arch::x86_64::__m512,
) -> [f32; 8] {
    use std::arch::x86_64::*;
    let raw = _mm_cvtsi32_si128(read_u32_ptr(sc_row) as i32);
    let mask_f = _mm_set1_epi8(0x0F);
    let lo = _mm_and_si128(raw, mask_f);
    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_f);
    let nib8 = _mm_unpacklo_epi8(lo, hi);
    let sv = _mm512_mul_ps(
        _mm512_set1_ps(d),
        _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib8), scale_lut),
    );
    let mut out = [0.0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), _mm512_castps512_ps256(sv));
    out
}

/// Precomputes all 64 shifted `IQ3_S` LUT byte-offsets (`(q | (h << 8)) << 4`) packed into `[u64; 16]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn precompute_iq3s_offs(qs_row: *const u8, qh_row: *const u8) -> [u64; 16] {
    use std::arch::x86_64::*;
    let v4096 = _mm512_set1_epi16(4096);
    let qh_lo = read_u32_ptr(qh_row);
    let qh_hi = read_u32_ptr(qh_row.add(4));
    let q_lo = _mm512_slli_epi16(
        _mm512_cvtepu8_epi16(_mm256_loadu_si256(qs_row as *const __m256i)),
        4,
    );
    let q_hi = _mm512_slli_epi16(
        _mm512_cvtepu8_epi16(_mm256_loadu_si256(qs_row.add(32) as *const __m256i)),
        4,
    );
    let o_lo = _mm512_mask_add_epi16(q_lo, qh_lo, q_lo, v4096);
    let o_hi = _mm512_mask_add_epi16(q_hi, qh_hi, q_hi, v4096);
    let mut out = [0u64; 16];
    _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, o_lo);
    _mm512_storeu_si512(out.as_mut_ptr().add(8) as *mut __m512i, o_hi);
    out
}

/// Precomputes all 64 shifted `IQ3_XXS` LUT byte-offsets (`q << 4`) packed into `[u64; 16]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn precompute_iq3xxs_offs(qs_row: *const u8) -> [u64; 16] {
    use std::arch::x86_64::*;
    let o_lo = _mm512_slli_epi16(
        _mm512_cvtepu8_epi16(_mm256_loadu_si256(qs_row as *const __m256i)),
        4,
    );
    let o_hi = _mm512_slli_epi16(
        _mm512_cvtepu8_epi16(_mm256_loadu_si256(qs_row.add(32) as *const __m256i)),
        4,
    );
    let mut out = [0u64; 16];
    _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, o_lo);
    _mm512_storeu_si512(out.as_mut_ptr().add(8) as *mut __m512i, o_hi);
    out
}

/// Precomputes all 32 shifted `IQ2_S` LUT byte-offsets (`(q | (h2 << 8)) << 4`) into `[u64; 8]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn precompute_iq2s_offs(
    qs_row: *const u8,
    qh_row: *const u8,
    dup4: std::arch::x86_64::__m512i,
    shifts: std::arch::x86_64::__m512i,
) -> [u64; 8] {
    use std::arch::x86_64::*;
    let qh8 = _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_loadl_epi64(
        qh_row as *const __m128i,
    )));
    let h_dup = _mm512_permutexvar_epi16(dup4, qh8);
    let h_hi = _mm512_slli_epi16(
        _mm512_and_si512(_mm512_srlv_epi16(h_dup, shifts), _mm512_set1_epi16(3)),
        12,
    );
    let q_lo = _mm512_slli_epi16(
        _mm512_cvtepu8_epi16(_mm256_loadu_si256(qs_row as *const __m256i)),
        4,
    );
    let mut out = [0u64; 8];
    _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, _mm512_or_si512(q_lo, h_hi));
    out
}

/// Precomputes all 32 `IQ1_S` LUT indices (`0..2047`) packed into `[u64; 8]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn precompute_iq1s_idxs(
    qs_row: *const u8,
    qh8: std::arch::x86_64::__m128i,
    dup4: std::arch::x86_64::__m512i,
    shifts: std::arch::x86_64::__m512i,
) -> [u64; 8] {
    use std::arch::x86_64::*;
    let h_dup = _mm512_permutexvar_epi16(dup4, _mm512_castsi128_si512(qh8));
    let h_hi = _mm512_slli_epi16(
        _mm512_and_si512(_mm512_srlv_epi16(h_dup, shifts), _mm512_set1_epi16(7)),
        8,
    );
    let q_lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(qs_row as *const __m256i));
    let mut out = [0u64; 8];
    _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, _mm512_or_si512(q_lo, h_hi));
    out
}

/// Precomputes all 32 `IQ1_M` LUT indices (`0..2047`) packed into `[u64; 8]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn precompute_iq1m_idxs(qs_row: *const u8, qh16: std::arch::x86_64::__m128i) -> [u64; 8] {
    use std::arch::x86_64::*;
    let mask7 = _mm_set1_epi8(0x07);
    let lo_n = _mm_and_si128(qh16, mask7);
    let hi_n = _mm_and_si128(_mm_srli_epi16(qh16, 4), mask7);
    let h_lo = _mm_unpacklo_epi8(lo_n, hi_n);
    let h_hi = _mm_unpackhi_epi8(lo_n, hi_n);
    let h32 = _mm256_inserti128_si256(_mm256_castsi128_si256(h_lo), h_hi, 1);
    let h_u16 = _mm512_slli_epi16(_mm512_cvtepu8_epi16(h32), 8);
    let q_u16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(qs_row as *const __m256i));
    let mut out = [0u64; 8];
    _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, _mm512_or_si512(q_u16, h_u16));
    out
}

/// Unpacks 1 row of `IQ1_M` scales (4 `u16` words -> 16 `f32` scales) as one `__m512` + `[f32; 16]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn unpack_iq1m_16scales(
    sc_row: *const u8,
    d: f32,
    dup_idx: std::arch::x86_64::__m512i,
    shift_v: std::arch::x86_64::__m512i,
    scale_lut: std::arch::x86_64::__m512,
) -> (std::arch::x86_64::__m512, [f32; 16]) {
    use std::arch::x86_64::*;
    let sc4 = _mm_cvtepu16_epi32(_mm_loadl_epi64(sc_row as *const __m128i));
    let sc16 = _mm512_permutexvar_epi32(dup_idx, _mm512_castsi128_si512(sc4));
    let ls = _mm512_and_si512(_mm512_srlv_epi32(sc16, shift_v), _mm512_set1_epi32(7));
    let dl_v = _mm512_mul_ps(_mm512_set1_ps(d), _mm512_permutexvar_ps(ls, scale_lut));
    let mut arr = [0.0f32; 16];
    _mm512_storeu_ps(arr.as_mut_ptr(), dl_v);
    (dl_v, arr)
}

/// Extracts the FP16 `d` scale bits from an `IQ1_M` row's 4 `u16` scale words.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn iq1m_row_d_bits(sc_row: *const u8) -> u16 {
    let sc0 = read_u16_ptr(sc_row);
    let sc1 = read_u16_ptr(sc_row.add(2));
    let sc2 = read_u16_ptr(sc_row.add(4));
    let sc3 = read_u16_ptr(sc_row.add(6));
    (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000)
}

// ============================================================================
// Public Entry Points: GEMV (`M=1`) & Batched Multi-Token GEMM (`M >= 1`)
// ============================================================================

/// Dispatches Zen 5 AVX-512 GEMV (`M=1`) over one 32-row low-bit `OfloTile128` strip
/// (`IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`).
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via [`crate::detect_cpu_features`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
pub unsafe fn gemv_tile128_lowbit_avx512(
    tile_strip: &[u8],
    x: &[f32],
    y_out: &mut [f32],
    cols: usize,
    quant: QuantFormat,
) {
    let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
    let y = &mut y_out[..valid_rows];
    if valid_rows == 0 {
        return;
    }
    if cols == 0 {
        y.fill(0.0);
        return;
    }
    let use_vbmi = crate::detect_cpu_features().avx512vbmi;
    match quant {
        QuantFormat::IQ3S => gemv_iq3s_tile128_avx512(tile_strip, x, y, cols),
        QuantFormat::IQ3XXS => {
            if use_vbmi {
                gemv_iq3xxs_tile128_vbmi(tile_strip, x, y, cols);
            } else {
                gemv_iq3xxs_tile128_novbmi(tile_strip, x, y, cols);
            }
        }
        QuantFormat::IQ2XXS => {
            if use_vbmi {
                gemv_iq2xxs_tile128_vbmi(tile_strip, x, y, cols);
            } else {
                gemv_iq2xxs_tile128_novbmi(tile_strip, x, y, cols);
            }
        }
        QuantFormat::IQ2XS => {
            if use_vbmi {
                gemv_iq2xs_tile128_vbmi(tile_strip, x, y, cols);
            } else {
                gemv_iq2xs_tile128_novbmi(tile_strip, x, y, cols);
            }
        }
        QuantFormat::IQ2S => gemv_iq2s_tile128_avx512(tile_strip, x, y, cols),
        QuantFormat::IQ1S => gemv_iq1s_tile128_avx512(tile_strip, x, y, cols),
        QuantFormat::IQ1M => gemv_iq1m_tile128_avx512(tile_strip, x, y, cols),
        _ => unreachable!("non-lowbit quant {quant:?} passed to avx512_lowbit"),
    }
}

/// Dispatches Zen 5 AVX-512 multi-token batched GEMM (`M >= 1`, register-specialized for `M=2..8`)
/// over one 32-row low-bit `OfloTile128` strip, reading and dequantizing every compressed
/// superblock ONCE from DDR5 across all `M` tokens simultaneously.
///
/// Mirrors [`crate::avx512_tile128::gemm_tile128_strip_avx512`]: each `x_batch[t]` must have
/// length `>= cols`, and each `y_batch[t]` must have equal length `valid_rows <= 32`
/// (`y_batch.len() == x_batch.len()`).
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via [`crate::detect_cpu_features`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
pub unsafe fn gemm_tile128_lowbit_avx512(
    tile_strip: &[u8],
    x_batch: &[&[f32]],
    y_batch: &mut [&mut [f32]],
    cols: usize,
    quant: QuantFormat,
) {
    let m = x_batch.len();
    debug_assert_eq!(m, y_batch.len());
    if m == 0 {
        return;
    }
    if m == 1 {
        gemv_tile128_lowbit_avx512(tile_strip, x_batch[0], y_batch[0], cols, quant);
        return;
    }
    let valid_rows = y_batch[0].len().min(OFLO_TILE_ROWS);
    if valid_rows == 0 {
        return;
    }
    if cols == 0 {
        for yb in y_batch.iter_mut() {
            yb[..valid_rows].fill(0.0);
        }
        return;
    }

    let use_vbmi = crate::detect_cpu_features().avx512vbmi;
    let mut off = 0usize;
    while off < m {
        let chunk = (m - off).min(8);
        if chunk == 1 {
            gemv_tile128_lowbit_avx512(tile_strip, x_batch[off], y_batch[off], cols, quant);
            off += 1;
            continue;
        }
        let mut xp = [std::ptr::null::<f32>(); 8];
        let mut yp = [std::ptr::null_mut::<f32>(); 8];
        for t in 0..chunk {
            debug_assert!(x_batch[off + t].len() >= cols);
            debug_assert!(y_batch[off + t].len() >= valid_rows);
            xp[t] = x_batch[off + t].as_ptr();
            yp[t] = y_batch[off + t].as_mut_ptr();
        }
        dispatch_gemm_chunk(
            tile_strip,
            &xp,
            &yp,
            chunk,
            valid_rows,
            cols,
            quant,
            use_vbmi,
        );
        off += chunk;
    }
}

/// Flat strided convenience wrapper for multi-token batched low-bit GEMM (`x_batch: [M, cols]`,
/// `y_batch: [M, y_stride]`, writing `valid_rows <= 32` outputs per token).
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via [`crate::detect_cpu_features`],
/// and ensure `x_batch.len() >= m_tokens * cols` and `y_batch.len() >= m_tokens * y_stride` with
/// `valid_rows <= y_stride`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_tile128_lowbit_batch_avx512(
    tile_strip: &[u8],
    x_batch: &[f32],
    y_batch: &mut [f32],
    m_tokens: usize,
    valid_rows: usize,
    cols: usize,
    y_stride: usize,
    quant: QuantFormat,
) {
    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    if m_tokens == 0 || valid_rows == 0 {
        return;
    }
    if m_tokens == 1 {
        gemv_tile128_lowbit_avx512(
            tile_strip,
            &x_batch[..cols],
            &mut y_batch[..valid_rows],
            cols,
            quant,
        );
        return;
    }
    if cols == 0 {
        for t in 0..m_tokens {
            let base = t * y_stride;
            y_batch[base..base + valid_rows].fill(0.0);
        }
        return;
    }

    let use_vbmi = crate::detect_cpu_features().avx512vbmi;
    let mut off = 0usize;
    while off < m_tokens {
        let chunk = (m_tokens - off).min(8);
        if chunk == 1 {
            let xb = &x_batch[off * cols..(off + 1) * cols];
            let yb = &mut y_batch[off * y_stride..off * y_stride + valid_rows];
            gemv_tile128_lowbit_avx512(tile_strip, xb, yb, cols, quant);
            off += 1;
            continue;
        }
        let mut xp = [std::ptr::null::<f32>(); 8];
        let mut yp = [std::ptr::null_mut::<f32>(); 8];
        for t in 0..chunk {
            xp[t] = x_batch.as_ptr().add((off + t) * cols);
            yp[t] = y_batch.as_mut_ptr().add((off + t) * y_stride);
        }
        dispatch_gemm_chunk(
            tile_strip,
            &xp,
            &yp,
            chunk,
            valid_rows,
            cols,
            quant,
            use_vbmi,
        );
        off += chunk;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_gemm_chunk(
    tile_strip: &[u8],
    xp: &[*const f32; 8],
    yp: &[*mut f32; 8],
    chunk: usize,
    valid_rows: usize,
    cols: usize,
    quant: QuantFormat,
    use_vbmi: bool,
) {
    macro_rules! run_m {
        ($m:literal) => {{
            let mut x_arr = [std::ptr::null::<f32>(); $m];
            let mut y_arr = [std::ptr::null_mut::<f32>(); $m];
            let mut i = 0;
            while i < $m {
                x_arr[i] = xp[i];
                y_arr[i] = yp[i];
                i += 1;
            }
            dispatch_gemm_m::<$m>(tile_strip, &x_arr, &y_arr, valid_rows, cols, quant, use_vbmi);
        }};
    }
    match chunk {
        2 => run_m!(2),
        3 => run_m!(3),
        4 => run_m!(4),
        5 => run_m!(5),
        6 => run_m!(6),
        7 => run_m!(7),
        8 => run_m!(8),
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn dispatch_gemm_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_ptrs: &[*mut f32; M],
    valid_rows: usize,
    cols: usize,
    quant: QuantFormat,
    use_vbmi: bool,
) {
    match quant {
        QuantFormat::IQ3S => gemm_iq3s_tile128_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ3XXS => {
            if use_vbmi {
                gemm_iq3xxs_tile128_m_vbmi::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols);
            } else {
                gemm_iq3xxs_tile128_m_novbmi::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols);
            }
        }
        QuantFormat::IQ2XXS => {
            if use_vbmi {
                gemm_iq2xxs_tile128_m_vbmi::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols);
            } else {
                gemm_iq2xxs_tile128_m_novbmi::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols);
            }
        }
        QuantFormat::IQ2XS => {
            if use_vbmi {
                gemm_iq2xs_tile128_m_vbmi::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols);
            } else {
                gemm_iq2xs_tile128_m_novbmi::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols);
            }
        }
        QuantFormat::IQ2S => gemm_iq2s_tile128_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ1S => gemm_iq1s_tile128_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        QuantFormat::IQ1M => gemm_iq1m_tile128_m::<M>(tile_strip, x_ptrs, y_ptrs, valid_rows, cols),
        _ => unreachable!("non-lowbit quant {quant:?} passed to avx512_lowbit"),
    }
}

/// Copies accumulated `y_acc[0..M][0..valid_rows]` into destination row pointers `y_ptrs`.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn store_y_acc<const M: usize>(
    y_acc: &[[f32; 32]; M],
    y_ptrs: &[*mut f32; M],
    valid_rows: usize,
) {
    for t in 0..M {
        std::ptr::copy_nonoverlapping(y_acc[t].as_ptr(), y_ptrs[t], valid_rows);
    }
}

// ============================================================================
// 1. IQ3_S — 8 KiB FP32 LUT + Pre-Shifted u64-Packed Offsets + 4-Row Blocking
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_iq3s_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
    y_out[..valid_rows].fill(0.0);
    let k_tiles = cols / 256;
    let tbytes = 3520usize;
    let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
    let lut_base = IQ3S_GRID_F32.0.as_ptr() as *const u8;
    let scale_lut = _mm512_load_ps(IQ3S_SCALE_LUT.0.as_ptr());
    let main_rows = valid_rows & !3;

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        if kt + 1 < k_tiles {
            let next = tile.add(tbytes);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(448) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(1472) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(1728) as *const i8, _MM_HINT_T0);
        }

        let d_arr = load_f16x32_lowbit(tile as *const u16);
        let sc_base = tile.add(64);
        let qh_base = tile.add(192);
        let signs_base = tile.add(448);
        let qs_base = tile.add(1472);

        let mut lr = 0usize;
        while lr < main_rows {
            if lr + 4 < valid_rows {
                _mm_prefetch(signs_base.add((lr + 4) * 32) as *const i8, _MM_HINT_T0);
                _mm_prefetch(qs_base.add((lr + 4) * 64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(qs_base.add((lr + 4) * 64 + 128) as *const i8, _MM_HINT_T0);
            }

            let (sc01, sc23) =
                unpack_iq3s_4row_scales(sc_base.add(lr * 4), &d_arr, lr, scale_lut);
            let off0 = precompute_iq3s_offs(qs_base.add(lr * 64), qh_base.add(lr * 8));
            let off1 = precompute_iq3s_offs(qs_base.add((lr + 1) * 64), qh_base.add((lr + 1) * 8));
            let off2 = precompute_iq3s_offs(qs_base.add((lr + 2) * 64), qh_base.add((lr + 2) * 8));
            let off3 = precompute_iq3s_offs(qs_base.add((lr + 3) * 64), qh_base.add((lr + 3) * 8));

            let sp0 = signs_base.add(lr * 32);
            let sp1 = signs_base.add((lr + 1) * 32);
            let sp2 = signs_base.add((lr + 2) * 32);
            let sp3 = signs_base.add((lr + 3) * 32);

            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();

            for sub in 0..8usize {
                let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                let oi = sub * 2;
                let si = sub * 4;

                let w00 = apply_sign_mask16(
                    load_f32x4x4_packed64(lut_base, off0[oi]),
                    read_u16_ptr(sp0.add(si)),
                    sign_bit_i32,
                );
                let w01 = apply_sign_mask16(
                    load_f32x4x4_packed64(lut_base, off0[oi + 1]),
                    read_u16_ptr(sp0.add(si + 2)),
                    sign_bit_i32,
                );
                let p0 = _mm512_fmadd_ps(w01, xv1, _mm512_mul_ps(w00, xv0));
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(sc01[sub]), p0, a0);

                let w10 = apply_sign_mask16(
                    load_f32x4x4_packed64(lut_base, off1[oi]),
                    read_u16_ptr(sp1.add(si)),
                    sign_bit_i32,
                );
                let w11 = apply_sign_mask16(
                    load_f32x4x4_packed64(lut_base, off1[oi + 1]),
                    read_u16_ptr(sp1.add(si + 2)),
                    sign_bit_i32,
                );
                let p1 = _mm512_fmadd_ps(w11, xv1, _mm512_mul_ps(w10, xv0));
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(sc01[8 + sub]), p1, a1);

                let w20 = apply_sign_mask16(
                    load_f32x4x4_packed64(lut_base, off2[oi]),
                    read_u16_ptr(sp2.add(si)),
                    sign_bit_i32,
                );
                let w21 = apply_sign_mask16(
                    load_f32x4x4_packed64(lut_base, off2[oi + 1]),
                    read_u16_ptr(sp2.add(si + 2)),
                    sign_bit_i32,
                );
                let p2 = _mm512_fmadd_ps(w21, xv1, _mm512_mul_ps(w20, xv0));
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(sc23[sub]), p2, a2);

                let w30 = apply_sign_mask16(
                    load_f32x4x4_packed64(lut_base, off3[oi]),
                    read_u16_ptr(sp3.add(si)),
                    sign_bit_i32,
                );
                let w31 = apply_sign_mask16(
                    load_f32x4x4_packed64(lut_base, off3[oi + 1]),
                    read_u16_ptr(sp3.add(si + 2)),
                    sign_bit_i32,
                );
                let p3 = _mm512_fmadd_ps(w31, xv1, _mm512_mul_ps(w30, xv0));
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(sc23[8 + sub]), p3, a3);
            }

            hsum4_add_to_y(a0, a1, a2, a3, y_out.as_mut_ptr().add(lr));
            lr += 4;
        }

        for lr in main_rows..valid_rows {
            let sc = unpack_iq3s_1row_scales(sc_base.add(lr * 4), d_arr[lr], scale_lut);
            let off = precompute_iq3s_offs(qs_base.add(lr * 64), qh_base.add(lr * 8));
            let sp = signs_base.add(lr * 32);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            for sub in 0..8usize {
                let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                let w0 = apply_sign_mask16(
                    load_f32x4x4_packed64(lut_base, off[sub * 2]),
                    read_u16_ptr(sp.add(sub * 4)),
                    sign_bit_i32,
                );
                let w1 = apply_sign_mask16(
                    load_f32x4x4_packed64(lut_base, off[sub * 2 + 1]),
                    read_u16_ptr(sp.add(sub * 4 + 2)),
                    sign_bit_i32,
                );
                let p = _mm512_fmadd_ps(w1, xv1, _mm512_mul_ps(w0, xv0));
                let db = _mm512_set1_ps(sc[sub]);
                if (sub & 1) == 0 {
                    a0 = _mm512_fmadd_ps(db, p, a0);
                } else {
                    a1 = _mm512_fmadd_ps(db, p, a1);
                }
            }
            y_out[lr] += hsum1_zmm_ps(_mm512_add_ps(a0, a1));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemm_iq3s_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_ptrs: &[*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let k_tiles = cols / 256;
    let tbytes = 3520usize;
    let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
    let lut_base = IQ3S_GRID_F32.0.as_ptr() as *const u8;
    let scale_lut = _mm512_load_ps(IQ3S_SCALE_LUT.0.as_ptr());
    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let main_rows = valid_rows & !1;
    let mut y_acc = [[0.0f32; 32]; M];
    let mut panel = AlignedXPanel256::<M> {
        data: [[[0.0f32; 16]; M]; 16],
    };

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        pack_x256(x_ptrs, kt * 256, &mut panel);
        if kt + 1 < k_tiles {
            let next = tile.add(tbytes);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(448) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(1472) as *const i8, _MM_HINT_T0);
        }

        let d_arr = load_f16x32_lowbit(tile as *const u16);
        let sc_base = tile.add(64);
        let qh_base = tile.add(192);
        let signs_base = tile.add(448);
        let qs_base = tile.add(1472);

        let mut lr = 0usize;
        while lr < main_rows {
            let (sc0, sc1) =
                unpack_iq3s_2row_scales(sc_base.add(lr * 4), d_arr[lr], d_arr[lr + 1], scale_lut);
            let off0 = precompute_iq3s_offs(qs_base.add(lr * 64), qh_base.add(lr * 8));
            let off1 = precompute_iq3s_offs(qs_base.add((lr + 1) * 64), qh_base.add((lr + 1) * 8));
            let sp0 = signs_base.add(lr * 32);
            let sp1 = signs_base.add((lr + 1) * 32);

            let mut acc0 = [_mm512_setzero_ps(); M];
            let mut acc1 = [_mm512_setzero_ps(); M];

            for sub in 0..8usize {
                let db0 = _mm512_set1_ps(sc0[sub]);
                let db1 = _mm512_set1_ps(sc1[sub]);
                let oi = sub * 2;
                let si = sub * 4;

                let w00 = _mm512_mul_ps(
                    db0,
                    apply_sign_mask16(
                        load_f32x4x4_packed64(lut_base, off0[oi]),
                        read_u16_ptr(sp0.add(si)),
                        sign_bit_i32,
                    ),
                );
                let w10 = _mm512_mul_ps(
                    db1,
                    apply_sign_mask16(
                        load_f32x4x4_packed64(lut_base, off1[oi]),
                        read_u16_ptr(sp1.add(si)),
                        sign_bit_i32,
                    ),
                );
                let x_slice0 = &panel.data[oi];
                for t in 0..M {
                    let xv = _mm512_load_ps(x_slice0[t].as_ptr());
                    acc0[t] = _mm512_fmadd_ps(w00, xv, acc0[t]);
                    acc1[t] = _mm512_fmadd_ps(w10, xv, acc1[t]);
                }

                let w01 = _mm512_mul_ps(
                    db0,
                    apply_sign_mask16(
                        load_f32x4x4_packed64(lut_base, off0[oi + 1]),
                        read_u16_ptr(sp0.add(si + 2)),
                        sign_bit_i32,
                    ),
                );
                let w11 = _mm512_mul_ps(
                    db1,
                    apply_sign_mask16(
                        load_f32x4x4_packed64(lut_base, off1[oi + 1]),
                        read_u16_ptr(sp1.add(si + 2)),
                        sign_bit_i32,
                    ),
                );
                let x_slice1 = &panel.data[oi + 1];
                for t in 0..M {
                    let xv = _mm512_load_ps(x_slice1[t].as_ptr());
                    acc0[t] = _mm512_fmadd_ps(w01, xv, acc0[t]);
                    acc1[t] = _mm512_fmadd_ps(w11, xv, acc1[t]);
                }
            }

            reduce_and_accum_m(&acc0, &mut y_acc, lr);
            reduce_and_accum_m(&acc1, &mut y_acc, lr + 1);
            lr += 2;
        }

        if main_rows < valid_rows {
            let lr = main_rows;
            let sc = unpack_iq3s_1row_scales(sc_base.add(lr * 4), d_arr[lr], scale_lut);
            let off = precompute_iq3s_offs(qs_base.add(lr * 64), qh_base.add(lr * 8));
            let sp = signs_base.add(lr * 32);
            let mut acc = [_mm512_setzero_ps(); M];
            for sub in 0..8usize {
                let db = _mm512_set1_ps(sc[sub]);
                let w0 = _mm512_mul_ps(
                    db,
                    apply_sign_mask16(
                        load_f32x4x4_packed64(lut_base, off[sub * 2]),
                        read_u16_ptr(sp.add(sub * 4)),
                        sign_bit_i32,
                    ),
                );
                let w1 = _mm512_mul_ps(
                    db,
                    apply_sign_mask16(
                        load_f32x4x4_packed64(lut_base, off[sub * 2 + 1]),
                        read_u16_ptr(sp.add(sub * 4 + 2)),
                        sign_bit_i32,
                    ),
                );
                let x_slice0 = &panel.data[sub * 2];
                let x_slice1 = &panel.data[sub * 2 + 1];
                for t in 0..M {
                    let xv0 = _mm512_load_ps(x_slice0[t].as_ptr());
                    let xv1 = _mm512_load_ps(x_slice1[t].as_ptr());
                    acc[t] = _mm512_fmadd_ps(w0, xv0, acc[t]);
                    acc[t] = _mm512_fmadd_ps(w1, xv1, acc[t]);
                }
            }
            reduce_and_accum_m(&acc, &mut y_acc, lr);
        }
    }
    store_y_acc(&y_acc, y_ptrs, valid_rows);
}

// ============================================================================
// 2. IQ3_XXS — 4 KiB FP32 LUT + VBMI VPERMT2B KSIGNS + u64-Packed Offsets
// ============================================================================

#[cfg(target_arch = "x86_64")]
macro_rules! define_iq3xxs_kernels {
    ($gemv_name:ident, $gemm_name:ident, $feat:literal, $use_vbmi:expr) => {
        #[target_feature(enable = $feat)]
        unsafe fn $gemv_name(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
            use std::arch::x86_64::*;

            let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
            y_out[..valid_rows].fill(0.0);
            let k_tiles = cols / 256;
            let tbytes = 3136usize;
            let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
            let lut_base = IQ3XXS_GRID_F32.0.as_ptr() as *const u8;
            let scale_lut = _mm512_load_ps(IQ2_SCALE_LUT.0.as_ptr());
            let ks_lo = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr() as *const __m512i);
            let ks_hi = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr().add(64) as *const __m512i);
            let main_rows = valid_rows & !3;

            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * tbytes);
                let x_ptr = x.as_ptr().add(kt * 256);

                if kt + 1 < k_tiles {
                    let next = tile.add(tbytes);
                    _mm_prefetch(next as *const i8, _MM_HINT_T0);
                    _mm_prefetch(next.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(next.add(320) as *const i8, _MM_HINT_T0);
                }

                let d_arr = load_f16x32_lowbit(tile as *const u16);
                let qs_base = tile.add(64);

                let mut lr = 0usize;
                while lr < main_rows {
                    if lr + 4 < valid_rows {
                        let pf = qs_base.add((lr + 4) * 96);
                        _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                        _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(pf.add(256) as *const i8, _MM_HINT_T0);
                    }

                    let r0 = qs_base.add(lr * 96);
                    let r1 = qs_base.add((lr + 1) * 96);
                    let r2 = qs_base.add((lr + 2) * 96);
                    let r3 = qs_base.add((lr + 3) * 96);

                    let aux01 = concat_i64x4(
                        _mm256_loadu_si256(r0.add(64) as *const __m256i),
                        _mm256_loadu_si256(r1.add(64) as *const __m256i),
                    );
                    let aux23 = concat_i64x4(
                        _mm256_loadu_si256(r2.add(64) as *const __m256i),
                        _mm256_loadu_si256(r3.add(64) as *const __m256i),
                    );

                    let sv01 = _mm512_mul_ps(
                        concat_f32x8(_mm256_set1_ps(d_arr[lr]), _mm256_set1_ps(d_arr[lr + 1])),
                        _mm512_permutexvar_ps(_mm512_srli_epi32(aux01, 28), scale_lut),
                    );
                    let sv23 = _mm512_mul_ps(
                        concat_f32x8(_mm256_set1_ps(d_arr[lr + 2]), _mm256_set1_ps(d_arr[lr + 3])),
                        _mm512_permutexvar_ps(_mm512_srli_epi32(aux23, 28), scale_lut),
                    );
                    let mut sc01 = [0.0f32; 16];
                    let mut sc23 = [0.0f32; 16];
                    _mm512_storeu_ps(sc01.as_mut_ptr(), sv01);
                    _mm512_storeu_ps(sc23.as_mut_ptr(), sv23);

                    let idx01 = unpack_aux32x16_to_ksign_idx(aux01);
                    let idx23 = unpack_aux32x16_to_ksign_idx(aux23);
                    let sm01 = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx01, ks_lo, ks_hi)
                    } else {
                        let _ = (ks_lo, ks_hi);
                        ksigns_lookup64_scalar(idx01)
                    };
                    let sm23 = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx23, ks_lo, ks_hi)
                    } else {
                        ksigns_lookup64_scalar(idx23)
                    };

                    let off0 = precompute_iq3xxs_offs(r0);
                    let off1 = precompute_iq3xxs_offs(r1);
                    let off2 = precompute_iq3xxs_offs(r2);
                    let off3 = precompute_iq3xxs_offs(r3);

                    let mut a0 = _mm512_setzero_ps();
                    let mut a1 = _mm512_setzero_ps();
                    let mut a2 = _mm512_setzero_ps();
                    let mut a3 = _mm512_setzero_ps();

                    for sub in 0..8usize {
                        let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                        let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                        let oi = sub * 2;

                        let w00 = apply_sign_mask16(
                            load_f32x4x4_packed64(lut_base, off0[oi]),
                            sm01[oi],
                            sign_bit_i32,
                        );
                        let w01 = apply_sign_mask16(
                            load_f32x4x4_packed64(lut_base, off0[oi + 1]),
                            sm01[oi + 1],
                            sign_bit_i32,
                        );
                        let p0 = _mm512_fmadd_ps(w01, xv1, _mm512_mul_ps(w00, xv0));
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(sc01[sub]), p0, a0);

                        let w10 = apply_sign_mask16(
                            load_f32x4x4_packed64(lut_base, off1[oi]),
                            sm01[16 + oi],
                            sign_bit_i32,
                        );
                        let w11 = apply_sign_mask16(
                            load_f32x4x4_packed64(lut_base, off1[oi + 1]),
                            sm01[16 + oi + 1],
                            sign_bit_i32,
                        );
                        let p1 = _mm512_fmadd_ps(w11, xv1, _mm512_mul_ps(w10, xv0));
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(sc01[8 + sub]), p1, a1);

                        let w20 = apply_sign_mask16(
                            load_f32x4x4_packed64(lut_base, off2[oi]),
                            sm23[oi],
                            sign_bit_i32,
                        );
                        let w21 = apply_sign_mask16(
                            load_f32x4x4_packed64(lut_base, off2[oi + 1]),
                            sm23[oi + 1],
                            sign_bit_i32,
                        );
                        let p2 = _mm512_fmadd_ps(w21, xv1, _mm512_mul_ps(w20, xv0));
                        a2 = _mm512_fmadd_ps(_mm512_set1_ps(sc23[sub]), p2, a2);

                        let w30 = apply_sign_mask16(
                            load_f32x4x4_packed64(lut_base, off3[oi]),
                            sm23[16 + oi],
                            sign_bit_i32,
                        );
                        let w31 = apply_sign_mask16(
                            load_f32x4x4_packed64(lut_base, off3[oi + 1]),
                            sm23[16 + oi + 1],
                            sign_bit_i32,
                        );
                        let p3 = _mm512_fmadd_ps(w31, xv1, _mm512_mul_ps(w30, xv0));
                        a3 = _mm512_fmadd_ps(_mm512_set1_ps(sc23[8 + sub]), p3, a3);
                    }

                    hsum4_add_to_y(a0, a1, a2, a3, y_out.as_mut_ptr().add(lr));
                    lr += 4;
                }

                for lr in main_rows..valid_rows {
                    let r = qs_base.add(lr * 96);
                    let aux_y = _mm256_loadu_si256(r.add(64) as *const __m256i);
                    let aux16 = _mm512_castsi256_si512(aux_y);
                    let sv = _mm512_mul_ps(
                        _mm512_set1_ps(d_arr[lr]),
                        _mm512_permutexvar_ps(_mm512_srli_epi32(aux16, 28), scale_lut),
                    );
                    let mut sc = [0.0f32; 8];
                    _mm256_storeu_ps(sc.as_mut_ptr(), _mm512_castps512_ps256(sv));

                    let idx64 = unpack_aux32x16_to_ksign_idx(aux16);
                    let sm = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx64, ks_lo, ks_hi)
                    } else {
                        ksigns_lookup64_scalar(idx64)
                    };
                    let off = precompute_iq3xxs_offs(r);

                    let mut a0 = _mm512_setzero_ps();
                    let mut a1 = _mm512_setzero_ps();
                    for sub in 0..8usize {
                        let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                        let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                        let oi = sub * 2;
                        let w0 = apply_sign_mask16(
                            load_f32x4x4_packed64(lut_base, off[oi]),
                            sm[oi],
                            sign_bit_i32,
                        );
                        let w1 = apply_sign_mask16(
                            load_f32x4x4_packed64(lut_base, off[oi + 1]),
                            sm[oi + 1],
                            sign_bit_i32,
                        );
                        let p = _mm512_fmadd_ps(w1, xv1, _mm512_mul_ps(w0, xv0));
                        let db = _mm512_set1_ps(sc[sub]);
                        if (sub & 1) == 0 {
                            a0 = _mm512_fmadd_ps(db, p, a0);
                        } else {
                            a1 = _mm512_fmadd_ps(db, p, a1);
                        }
                    }
                    y_out[lr] += hsum1_zmm_ps(_mm512_add_ps(a0, a1));
                }
            }
        }

        #[target_feature(enable = $feat)]
        unsafe fn $gemm_name<const M: usize>(
            tile_strip: &[u8],
            x_ptrs: &[*const f32; M],
            y_ptrs: &[*mut f32; M],
            valid_rows: usize,
            cols: usize,
        ) {
            use std::arch::x86_64::*;

            let k_tiles = cols / 256;
            let tbytes = 3136usize;
            let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
            let lut_base = IQ3XXS_GRID_F32.0.as_ptr() as *const u8;
            let scale_lut = _mm512_load_ps(IQ2_SCALE_LUT.0.as_ptr());
            let ks_lo = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr() as *const __m512i);
            let ks_hi = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr().add(64) as *const __m512i);
            let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let main_rows = valid_rows & !1;
            let mut y_acc = [[0.0f32; 32]; M];
            let mut panel = AlignedXPanel256::<M> {
                data: [[[0.0f32; 16]; M]; 16],
            };

            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * tbytes);
                pack_x256(x_ptrs, kt * 256, &mut panel);
                if kt + 1 < k_tiles {
                    let next = tile.add(tbytes);
                    _mm_prefetch(next as *const i8, _MM_HINT_T0);
                    _mm_prefetch(next.add(64) as *const i8, _MM_HINT_T0);
                }

                let d_arr = load_f16x32_lowbit(tile as *const u16);
                let qs_base = tile.add(64);

                let mut lr = 0usize;
                while lr < main_rows {
                    let r0 = qs_base.add(lr * 96);
                    let r1 = qs_base.add((lr + 1) * 96);
                    let aux01 = concat_i64x4(
                        _mm256_loadu_si256(r0.add(64) as *const __m256i),
                        _mm256_loadu_si256(r1.add(64) as *const __m256i),
                    );
                    let sv01 = _mm512_mul_ps(
                        concat_f32x8(_mm256_set1_ps(d_arr[lr]), _mm256_set1_ps(d_arr[lr + 1])),
                        _mm512_permutexvar_ps(_mm512_srli_epi32(aux01, 28), scale_lut),
                    );
                    let mut sc01 = [0.0f32; 16];
                    _mm512_storeu_ps(sc01.as_mut_ptr(), sv01);

                    let idx01 = unpack_aux32x16_to_ksign_idx(aux01);
                    let sm01 = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx01, ks_lo, ks_hi)
                    } else {
                        let _ = (ks_lo, ks_hi);
                        ksigns_lookup64_scalar(idx01)
                    };
                    let off0 = precompute_iq3xxs_offs(r0);
                    let off1 = precompute_iq3xxs_offs(r1);

                    let mut acc0 = [_mm512_setzero_ps(); M];
                    let mut acc1 = [_mm512_setzero_ps(); M];

                    for sub in 0..8usize {
                        let db0 = _mm512_set1_ps(sc01[sub]);
                        let db1 = _mm512_set1_ps(sc01[8 + sub]);
                        let oi = sub * 2;

                        let w00 = _mm512_mul_ps(
                            db0,
                            apply_sign_mask16(
                                load_f32x4x4_packed64(lut_base, off0[oi]),
                                sm01[oi],
                                sign_bit_i32,
                            ),
                        );
                        let w10 = _mm512_mul_ps(
                            db1,
                            apply_sign_mask16(
                                load_f32x4x4_packed64(lut_base, off1[oi]),
                                sm01[16 + oi],
                                sign_bit_i32,
                            ),
                        );
                        let x_slice0 = &panel.data[oi];
                        for t in 0..M {
                            let xv = _mm512_load_ps(x_slice0[t].as_ptr());
                            acc0[t] = _mm512_fmadd_ps(w00, xv, acc0[t]);
                            acc1[t] = _mm512_fmadd_ps(w10, xv, acc1[t]);
                        }

                        let w01 = _mm512_mul_ps(
                            db0,
                            apply_sign_mask16(
                                load_f32x4x4_packed64(lut_base, off0[oi + 1]),
                                sm01[oi + 1],
                                sign_bit_i32,
                            ),
                        );
                        let w11 = _mm512_mul_ps(
                            db1,
                            apply_sign_mask16(
                                load_f32x4x4_packed64(lut_base, off1[oi + 1]),
                                sm01[16 + oi + 1],
                                sign_bit_i32,
                            ),
                        );
                        let x_slice1 = &panel.data[oi + 1];
                        for t in 0..M {
                            let xv = _mm512_load_ps(x_slice1[t].as_ptr());
                            acc0[t] = _mm512_fmadd_ps(w01, xv, acc0[t]);
                            acc1[t] = _mm512_fmadd_ps(w11, xv, acc1[t]);
                        }
                    }

                    reduce_and_accum_m(&acc0, &mut y_acc, lr);
                    reduce_and_accum_m(&acc1, &mut y_acc, lr + 1);
                    lr += 2;
                }

                if main_rows < valid_rows {
                    let lr = main_rows;
                    let r = qs_base.add(lr * 96);
                    let aux16 = _mm512_castsi256_si512(_mm256_loadu_si256(
                        r.add(64) as *const __m256i
                    ));
                    let sv = _mm512_mul_ps(
                        _mm512_set1_ps(d_arr[lr]),
                        _mm512_permutexvar_ps(_mm512_srli_epi32(aux16, 28), scale_lut),
                    );
                    let mut sc = [0.0f32; 8];
                    _mm256_storeu_ps(sc.as_mut_ptr(), _mm512_castps512_ps256(sv));
                    let idx64 = unpack_aux32x16_to_ksign_idx(aux16);
                    let sm = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx64, ks_lo, ks_hi)
                    } else {
                        ksigns_lookup64_scalar(idx64)
                    };
                    let off = precompute_iq3xxs_offs(r);
                    let mut acc = [_mm512_setzero_ps(); M];
                    for sub in 0..8usize {
                        let db = _mm512_set1_ps(sc[sub]);
                        let oi = sub * 2;
                        let w0 = _mm512_mul_ps(
                            db,
                            apply_sign_mask16(
                                load_f32x4x4_packed64(lut_base, off[oi]),
                                sm[oi],
                                sign_bit_i32,
                            ),
                        );
                        let w1 = _mm512_mul_ps(
                            db,
                            apply_sign_mask16(
                                load_f32x4x4_packed64(lut_base, off[oi + 1]),
                                sm[oi + 1],
                                sign_bit_i32,
                            ),
                        );
                        let x_slice0 = &panel.data[oi];
                        let x_slice1 = &panel.data[oi + 1];
                        for t in 0..M {
                            acc[t] = _mm512_fmadd_ps(w0, _mm512_load_ps(x_slice0[t].as_ptr()), acc[t]);
                            acc[t] = _mm512_fmadd_ps(w1, _mm512_load_ps(x_slice1[t].as_ptr()), acc[t]);
                        }
                    }
                    reduce_and_accum_m(&acc, &mut y_acc, lr);
                }
            }
            store_y_acc(&y_acc, y_ptrs, valid_rows);
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_iq3xxs_kernels!(
    gemv_iq3xxs_tile128_vbmi,
    gemm_iq3xxs_tile128_m_vbmi,
    "avx512f,avx512bw,avx512vl,avx512vbmi,f16c",
    true
);
#[cfg(target_arch = "x86_64")]
define_iq3xxs_kernels!(
    gemv_iq3xxs_tile128_novbmi,
    gemm_iq3xxs_tile128_m_novbmi,
    "avx512f,avx512bw,avx512vl,f16c",
    false
);

// ============================================================================
// 3. IQ2_XXS — 8 KiB FP32 LUT + VPERMT2D Deinterleave + VBMI VPERMT2B KSIGNS
// ============================================================================

#[cfg(target_arch = "x86_64")]
macro_rules! define_iq2xxs_kernels {
    ($gemv_name:ident, $gemm_name:ident, $feat:literal, $use_vbmi:expr) => {
        #[target_feature(enable = $feat)]
        unsafe fn $gemv_name(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
            use std::arch::x86_64::*;

            let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
            y_out[..valid_rows].fill(0.0);
            let k_tiles = cols / 256;
            let tbytes = 2112usize;
            let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
            let lut_base = IQ2XXS_GRID_F32.0.as_ptr() as *const u8;
            let scale_lut = _mm512_load_ps(IQ2_SCALE_LUT.0.as_ptr());
            let even_idx = _mm512_load_si512(IQ2XXS_EVEN_IDX.0.as_ptr() as *const __m512i);
            let odd_idx = _mm512_load_si512(IQ2XXS_ODD_IDX.0.as_ptr() as *const __m512i);
            let ks_lo = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr() as *const __m512i);
            let ks_hi = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr().add(64) as *const __m512i);
            let main_rows = valid_rows & !3;

            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * tbytes);
                let x_ptr = x.as_ptr().add(kt * 256);

                if kt + 1 < k_tiles {
                    let next = tile.add(tbytes);
                    _mm_prefetch(next as *const i8, _MM_HINT_T0);
                    _mm_prefetch(next.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(next.add(320) as *const i8, _MM_HINT_T0);
                }

                let d_arr = load_f16x32_lowbit(tile as *const u16);
                let qs_base = tile.add(64);

                let mut lr = 0usize;
                while lr < main_rows {
                    if lr + 4 < valid_rows {
                        let pf = qs_base.add((lr + 4) * 64);
                        _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                        _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                    }

                    let r0 = _mm512_loadu_si512(qs_base.add(lr * 64) as *const __m512i);
                    let r1 = _mm512_loadu_si512(qs_base.add((lr + 1) * 64) as *const __m512i);
                    let r2 = _mm512_loadu_si512(qs_base.add((lr + 2) * 64) as *const __m512i);
                    let r3 = _mm512_loadu_si512(qs_base.add((lr + 3) * 64) as *const __m512i);

                    let aux0_01 = _mm512_permutex2var_epi32(r0, even_idx, r1);
                    let aux1_01 = _mm512_permutex2var_epi32(r0, odd_idx, r1);
                    let aux0_23 = _mm512_permutex2var_epi32(r2, even_idx, r3);
                    let aux1_23 = _mm512_permutex2var_epi32(r2, odd_idx, r3);

                    let sv01 = _mm512_mul_ps(
                        concat_f32x8(_mm256_set1_ps(d_arr[lr]), _mm256_set1_ps(d_arr[lr + 1])),
                        _mm512_permutexvar_ps(_mm512_srli_epi32(aux1_01, 28), scale_lut),
                    );
                    let sv23 = _mm512_mul_ps(
                        concat_f32x8(_mm256_set1_ps(d_arr[lr + 2]), _mm256_set1_ps(d_arr[lr + 3])),
                        _mm512_permutexvar_ps(_mm512_srli_epi32(aux1_23, 28), scale_lut),
                    );
                    let mut sc01 = [0.0f32; 16];
                    let mut sc23 = [0.0f32; 16];
                    _mm512_storeu_ps(sc01.as_mut_ptr(), sv01);
                    _mm512_storeu_ps(sc23.as_mut_ptr(), sv23);

                    let idx01 = unpack_aux32x16_to_ksign_idx(aux1_01);
                    let idx23 = unpack_aux32x16_to_ksign_idx(aux1_23);
                    let sm01 = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx01, ks_lo, ks_hi)
                    } else {
                        let _ = (ks_lo, ks_hi);
                        ksigns_lookup64_scalar(idx01)
                    };
                    let sm23 = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx23, ks_lo, ks_hi)
                    } else {
                        ksigns_lookup64_scalar(idx23)
                    };

                    // Pre-shift 8-bit grid indices << 5 (32 B/entry) into packed u64 arrays.
                    let mut off0 = [0u64; 8];
                    let mut off1 = [0u64; 8];
                    let mut off2 = [0u64; 8];
                    let mut off3 = [0u64; 8];
                    _mm512_storeu_si512(
                        off0.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(aux0_01)), 5),
                    );
                    _mm512_storeu_si512(
                        off1.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(
                            _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(aux0_01, 1)),
                            5,
                        ),
                    );
                    _mm512_storeu_si512(
                        off2.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(aux0_23)), 5),
                    );
                    _mm512_storeu_si512(
                        off3.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(
                            _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(aux0_23, 1)),
                            5,
                        ),
                    );

                    let mut a0 = _mm512_setzero_ps();
                    let mut a1 = _mm512_setzero_ps();
                    let mut a2 = _mm512_setzero_ps();
                    let mut a3 = _mm512_setzero_ps();

                    for sub in 0..8usize {
                        let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                        let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                        let si = sub * 2;

                        let o0 = off0[sub];
                        let w00 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                (o0 & 0xFFFF) as usize,
                                ((o0 >> 16) & 0xFFFF) as usize,
                            ),
                            sm01[si],
                            sign_bit_i32,
                        );
                        let w01 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                ((o0 >> 32) & 0xFFFF) as usize,
                                (o0 >> 48) as usize,
                            ),
                            sm01[si + 1],
                            sign_bit_i32,
                        );
                        let p0 = _mm512_fmadd_ps(w01, xv1, _mm512_mul_ps(w00, xv0));
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(sc01[sub]), p0, a0);

                        let o1 = off1[sub];
                        let w10 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                (o1 & 0xFFFF) as usize,
                                ((o1 >> 16) & 0xFFFF) as usize,
                            ),
                            sm01[16 + si],
                            sign_bit_i32,
                        );
                        let w11 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                ((o1 >> 32) & 0xFFFF) as usize,
                                (o1 >> 48) as usize,
                            ),
                            sm01[16 + si + 1],
                            sign_bit_i32,
                        );
                        let p1 = _mm512_fmadd_ps(w11, xv1, _mm512_mul_ps(w10, xv0));
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(sc01[8 + sub]), p1, a1);

                        let o2 = off2[sub];
                        let w20 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                (o2 & 0xFFFF) as usize,
                                ((o2 >> 16) & 0xFFFF) as usize,
                            ),
                            sm23[si],
                            sign_bit_i32,
                        );
                        let w21 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                ((o2 >> 32) & 0xFFFF) as usize,
                                (o2 >> 48) as usize,
                            ),
                            sm23[si + 1],
                            sign_bit_i32,
                        );
                        let p2 = _mm512_fmadd_ps(w21, xv1, _mm512_mul_ps(w20, xv0));
                        a2 = _mm512_fmadd_ps(_mm512_set1_ps(sc23[sub]), p2, a2);

                        let o3 = off3[sub];
                        let w30 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                (o3 & 0xFFFF) as usize,
                                ((o3 >> 16) & 0xFFFF) as usize,
                            ),
                            sm23[16 + si],
                            sign_bit_i32,
                        );
                        let w31 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                ((o3 >> 32) & 0xFFFF) as usize,
                                (o3 >> 48) as usize,
                            ),
                            sm23[16 + si + 1],
                            sign_bit_i32,
                        );
                        let p3 = _mm512_fmadd_ps(w31, xv1, _mm512_mul_ps(w30, xv0));
                        a3 = _mm512_fmadd_ps(_mm512_set1_ps(sc23[8 + sub]), p3, a3);
                    }

                    hsum4_add_to_y(a0, a1, a2, a3, y_out.as_mut_ptr().add(lr));
                    lr += 4;
                }

                for lr in main_rows..valid_rows {
                    let r = _mm512_loadu_si512(qs_base.add(lr * 64) as *const __m512i);
                    let aux0 = _mm512_permutex2var_epi32(r, even_idx, r);
                    let aux1 = _mm512_permutex2var_epi32(r, odd_idx, r);
                    let sv = _mm512_mul_ps(
                        _mm512_set1_ps(d_arr[lr]),
                        _mm512_permutexvar_ps(_mm512_srli_epi32(aux1, 28), scale_lut),
                    );
                    let mut sc = [0.0f32; 8];
                    _mm256_storeu_ps(sc.as_mut_ptr(), _mm512_castps512_ps256(sv));

                    let idx64 = unpack_aux32x16_to_ksign_idx(aux1);
                    let sm = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx64, ks_lo, ks_hi)
                    } else {
                        ksigns_lookup64_scalar(idx64)
                    };
                    let mut off = [0u64; 8];
                    _mm512_storeu_si512(
                        off.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(aux0)), 5),
                    );

                    let mut a0 = _mm512_setzero_ps();
                    let mut a1 = _mm512_setzero_ps();
                    for sub in 0..8usize {
                        let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                        let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                        let o = off[sub];
                        let w0 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                (o & 0xFFFF) as usize,
                                ((o >> 16) & 0xFFFF) as usize,
                            ),
                            sm[sub * 2],
                            sign_bit_i32,
                        );
                        let w1 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                ((o >> 32) & 0xFFFF) as usize,
                                (o >> 48) as usize,
                            ),
                            sm[sub * 2 + 1],
                            sign_bit_i32,
                        );
                        let p = _mm512_fmadd_ps(w1, xv1, _mm512_mul_ps(w0, xv0));
                        let db = _mm512_set1_ps(sc[sub]);
                        if (sub & 1) == 0 {
                            a0 = _mm512_fmadd_ps(db, p, a0);
                        } else {
                            a1 = _mm512_fmadd_ps(db, p, a1);
                        }
                    }
                    y_out[lr] += hsum1_zmm_ps(_mm512_add_ps(a0, a1));
                }
            }
        }

        #[target_feature(enable = $feat)]
        unsafe fn $gemm_name<const M: usize>(
            tile_strip: &[u8],
            x_ptrs: &[*const f32; M],
            y_ptrs: &[*mut f32; M],
            valid_rows: usize,
            cols: usize,
        ) {
            use std::arch::x86_64::*;

            let k_tiles = cols / 256;
            let tbytes = 2112usize;
            let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
            let lut_base = IQ2XXS_GRID_F32.0.as_ptr() as *const u8;
            let scale_lut = _mm512_load_ps(IQ2_SCALE_LUT.0.as_ptr());
            let even_idx = _mm512_load_si512(IQ2XXS_EVEN_IDX.0.as_ptr() as *const __m512i);
            let odd_idx = _mm512_load_si512(IQ2XXS_ODD_IDX.0.as_ptr() as *const __m512i);
            let ks_lo = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr() as *const __m512i);
            let ks_hi = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr().add(64) as *const __m512i);
            let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let main_rows = valid_rows & !1;
            let mut y_acc = [[0.0f32; 32]; M];
            let mut panel = AlignedXPanel256::<M> {
                data: [[[0.0f32; 16]; M]; 16],
            };

            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * tbytes);
                pack_x256(x_ptrs, kt * 256, &mut panel);
                if kt + 1 < k_tiles {
                    let next = tile.add(tbytes);
                    _mm_prefetch(next as *const i8, _MM_HINT_T0);
                    _mm_prefetch(next.add(64) as *const i8, _MM_HINT_T0);
                }

                let d_arr = load_f16x32_lowbit(tile as *const u16);
                let qs_base = tile.add(64);

                let mut lr = 0usize;
                while lr < main_rows {
                    let r0 = _mm512_loadu_si512(qs_base.add(lr * 64) as *const __m512i);
                    let r1 = _mm512_loadu_si512(qs_base.add((lr + 1) * 64) as *const __m512i);
                    let aux0_01 = _mm512_permutex2var_epi32(r0, even_idx, r1);
                    let aux1_01 = _mm512_permutex2var_epi32(r0, odd_idx, r1);

                    let sv01 = _mm512_mul_ps(
                        concat_f32x8(_mm256_set1_ps(d_arr[lr]), _mm256_set1_ps(d_arr[lr + 1])),
                        _mm512_permutexvar_ps(_mm512_srli_epi32(aux1_01, 28), scale_lut),
                    );
                    let mut sc01 = [0.0f32; 16];
                    _mm512_storeu_ps(sc01.as_mut_ptr(), sv01);

                    let idx01 = unpack_aux32x16_to_ksign_idx(aux1_01);
                    let sm01 = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx01, ks_lo, ks_hi)
                    } else {
                        let _ = (ks_lo, ks_hi);
                        ksigns_lookup64_scalar(idx01)
                    };
                    let mut off0 = [0u64; 8];
                    let mut off1 = [0u64; 8];
                    _mm512_storeu_si512(
                        off0.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(aux0_01)), 5),
                    );
                    _mm512_storeu_si512(
                        off1.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(
                            _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(aux0_01, 1)),
                            5,
                        ),
                    );

                    let mut acc0 = [_mm512_setzero_ps(); M];
                    let mut acc1 = [_mm512_setzero_ps(); M];

                    for sub in 0..8usize {
                        let db0 = _mm512_set1_ps(sc01[sub]);
                        let db1 = _mm512_set1_ps(sc01[8 + sub]);
                        let o0 = off0[sub];
                        let o1 = off1[sub];
                        let si = sub * 2;

                        let w00 = _mm512_mul_ps(
                            db0,
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    (o0 & 0xFFFF) as usize,
                                    ((o0 >> 16) & 0xFFFF) as usize,
                                ),
                                sm01[si],
                                sign_bit_i32,
                            ),
                        );
                        let w10 = _mm512_mul_ps(
                            db1,
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    (o1 & 0xFFFF) as usize,
                                    ((o1 >> 16) & 0xFFFF) as usize,
                                ),
                                sm01[16 + si],
                                sign_bit_i32,
                            ),
                        );
                        let x_slice0 = &panel.data[si];
                        for t in 0..M {
                            let xv = _mm512_load_ps(x_slice0[t].as_ptr());
                            acc0[t] = _mm512_fmadd_ps(w00, xv, acc0[t]);
                            acc1[t] = _mm512_fmadd_ps(w10, xv, acc1[t]);
                        }

                        let w01 = _mm512_mul_ps(
                            db0,
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    ((o0 >> 32) & 0xFFFF) as usize,
                                    (o0 >> 48) as usize,
                                ),
                                sm01[si + 1],
                                sign_bit_i32,
                            ),
                        );
                        let w11 = _mm512_mul_ps(
                            db1,
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    ((o1 >> 32) & 0xFFFF) as usize,
                                    (o1 >> 48) as usize,
                                ),
                                sm01[16 + si + 1],
                                sign_bit_i32,
                            ),
                        );
                        let x_slice1 = &panel.data[si + 1];
                        for t in 0..M {
                            let xv = _mm512_load_ps(x_slice1[t].as_ptr());
                            acc0[t] = _mm512_fmadd_ps(w01, xv, acc0[t]);
                            acc1[t] = _mm512_fmadd_ps(w11, xv, acc1[t]);
                        }
                    }

                    reduce_and_accum_m(&acc0, &mut y_acc, lr);
                    reduce_and_accum_m(&acc1, &mut y_acc, lr + 1);
                    lr += 2;
                }

                if main_rows < valid_rows {
                    let lr = main_rows;
                    let r = _mm512_loadu_si512(qs_base.add(lr * 64) as *const __m512i);
                    let aux0 = _mm512_permutex2var_epi32(r, even_idx, r);
                    let aux1 = _mm512_permutex2var_epi32(r, odd_idx, r);
                    let sv = _mm512_mul_ps(
                        _mm512_set1_ps(d_arr[lr]),
                        _mm512_permutexvar_ps(_mm512_srli_epi32(aux1, 28), scale_lut),
                    );
                    let mut sc = [0.0f32; 8];
                    _mm256_storeu_ps(sc.as_mut_ptr(), _mm512_castps512_ps256(sv));
                    let idx64 = unpack_aux32x16_to_ksign_idx(aux1);
                    let sm = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx64, ks_lo, ks_hi)
                    } else {
                        ksigns_lookup64_scalar(idx64)
                    };
                    let mut off = [0u64; 8];
                    _mm512_storeu_si512(
                        off.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(aux0)), 5),
                    );
                    let mut acc = [_mm512_setzero_ps(); M];
                    for sub in 0..8usize {
                        let db = _mm512_set1_ps(sc[sub]);
                        let o = off[sub];
                        let w0 = _mm512_mul_ps(
                            db,
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    (o & 0xFFFF) as usize,
                                    ((o >> 16) & 0xFFFF) as usize,
                                ),
                                sm[sub * 2],
                                sign_bit_i32,
                            ),
                        );
                        let w1 = _mm512_mul_ps(
                            db,
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    ((o >> 32) & 0xFFFF) as usize,
                                    (o >> 48) as usize,
                                ),
                                sm[sub * 2 + 1],
                                sign_bit_i32,
                            ),
                        );
                        let x_slice0 = &panel.data[sub * 2];
                        let x_slice1 = &panel.data[sub * 2 + 1];
                        for t in 0..M {
                            acc[t] = _mm512_fmadd_ps(w0, _mm512_load_ps(x_slice0[t].as_ptr()), acc[t]);
                            acc[t] = _mm512_fmadd_ps(w1, _mm512_load_ps(x_slice1[t].as_ptr()), acc[t]);
                        }
                    }
                    reduce_and_accum_m(&acc, &mut y_acc, lr);
                }
            }
            store_y_acc(&y_acc, y_ptrs, valid_rows);
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_iq2xxs_kernels!(
    gemv_iq2xxs_tile128_vbmi,
    gemm_iq2xxs_tile128_m_vbmi,
    "avx512f,avx512bw,avx512vl,avx512vbmi,f16c",
    true
);
#[cfg(target_arch = "x86_64")]
define_iq2xxs_kernels!(
    gemv_iq2xxs_tile128_novbmi,
    gemm_iq2xxs_tile128_m_novbmi,
    "avx512f,avx512bw,avx512vl,f16c",
    false
);

// ============================================================================
// 4. IQ2_XS — 16 KiB FP32 LUT + 1-ZMM Row Unpack + VBMI VPERMT2B KSIGNS
// ============================================================================

#[cfg(target_arch = "x86_64")]
macro_rules! define_iq2xs_kernels {
    ($gemv_name:ident, $gemm_name:ident, $feat:literal, $use_vbmi:expr) => {
        #[target_feature(enable = $feat)]
        unsafe fn $gemv_name(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
            use std::arch::x86_64::*;

            let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
            y_out[..valid_rows].fill(0.0);
            let k_tiles = cols / 256;
            let tbytes = 2368usize;
            let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
            let mask511 = _mm512_set1_epi16(511);
            let lut_base = IQ2XS_GRID_F32.0.as_ptr() as *const u8;
            let scale_lut = _mm512_load_ps(IQ2_SCALE_LUT.0.as_ptr());
            let ks_lo = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr() as *const __m512i);
            let ks_hi = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr().add(64) as *const __m512i);
            let main_rows = valid_rows & !3;

            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * tbytes);
                let x_ptr = x.as_ptr().add(kt * 256);

                if kt + 1 < k_tiles {
                    let next = tile.add(tbytes);
                    _mm_prefetch(next as *const i8, _MM_HINT_T0);
                    _mm_prefetch(next.add(320) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(next.add(576) as *const i8, _MM_HINT_T0);
                }

                let d_arr = load_f16x32_lowbit(tile as *const u16);
                let sc_base = tile.add(64);
                let qs_base = tile.add(320);

                let mut lr = 0usize;
                while lr < main_rows {
                    if lr + 4 < valid_rows {
                        let pf = qs_base.add((lr + 4) * 64);
                        _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                        _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                    }

                    let sc0 = unpack_iq2_16scales(sc_base.add(lr * 8), d_arr[lr], scale_lut);
                    let sc1 =
                        unpack_iq2_16scales(sc_base.add((lr + 1) * 8), d_arr[lr + 1], scale_lut);
                    let sc2 =
                        unpack_iq2_16scales(sc_base.add((lr + 2) * 8), d_arr[lr + 2], scale_lut);
                    let sc3 =
                        unpack_iq2_16scales(sc_base.add((lr + 3) * 8), d_arr[lr + 3], scale_lut);

                    let q0 = _mm512_loadu_si512(qs_base.add(lr * 64) as *const __m512i);
                    let q1 = _mm512_loadu_si512(qs_base.add((lr + 1) * 64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(qs_base.add((lr + 2) * 64) as *const __m512i);
                    let q3 = _mm512_loadu_si512(qs_base.add((lr + 3) * 64) as *const __m512i);

                    let mut off0 = [0u64; 8];
                    let mut off1 = [0u64; 8];
                    let mut off2 = [0u64; 8];
                    let mut off3 = [0u64; 8];
                    _mm512_storeu_si512(
                        off0.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_and_si512(q0, mask511), 5),
                    );
                    _mm512_storeu_si512(
                        off1.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_and_si512(q1, mask511), 5),
                    );
                    _mm512_storeu_si512(
                        off2.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_and_si512(q2, mask511), 5),
                    );
                    _mm512_storeu_si512(
                        off3.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_and_si512(q3, mask511), 5),
                    );

                    let idx01 = concat_i64x4(
                        _mm512_cvtepi16_epi8(_mm512_srli_epi16(q0, 9)),
                        _mm512_cvtepi16_epi8(_mm512_srli_epi16(q1, 9)),
                    );
                    let idx23 = concat_i64x4(
                        _mm512_cvtepi16_epi8(_mm512_srli_epi16(q2, 9)),
                        _mm512_cvtepi16_epi8(_mm512_srli_epi16(q3, 9)),
                    );
                    let sm01 = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx01, ks_lo, ks_hi)
                    } else {
                        let _ = (ks_lo, ks_hi);
                        ksigns_lookup64_scalar(idx01)
                    };
                    let sm23 = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx23, ks_lo, ks_hi)
                    } else {
                        ksigns_lookup64_scalar(idx23)
                    };

                    let mut a0 = _mm512_setzero_ps();
                    let mut a1 = _mm512_setzero_ps();
                    let mut a2 = _mm512_setzero_ps();
                    let mut a3 = _mm512_setzero_ps();

                    for sub in 0..8usize {
                        let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                        let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                        let si = sub * 2;

                        let o0 = off0[sub];
                        let w00 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                (o0 & 0xFFFF) as usize,
                                ((o0 >> 16) & 0xFFFF) as usize,
                            ),
                            sm01[si],
                            sign_bit_i32,
                        );
                        let w01 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                ((o0 >> 32) & 0xFFFF) as usize,
                                (o0 >> 48) as usize,
                            ),
                            sm01[si + 1],
                            sign_bit_i32,
                        );
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(sc0[si]), _mm512_mul_ps(w00, xv0), a0);
                        a0 = _mm512_fmadd_ps(
                            _mm512_set1_ps(sc0[si + 1]),
                            _mm512_mul_ps(w01, xv1),
                            a0,
                        );

                        let o1 = off1[sub];
                        let w10 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                (o1 & 0xFFFF) as usize,
                                ((o1 >> 16) & 0xFFFF) as usize,
                            ),
                            sm01[16 + si],
                            sign_bit_i32,
                        );
                        let w11 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                ((o1 >> 32) & 0xFFFF) as usize,
                                (o1 >> 48) as usize,
                            ),
                            sm01[16 + si + 1],
                            sign_bit_i32,
                        );
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(sc1[si]), _mm512_mul_ps(w10, xv0), a1);
                        a1 = _mm512_fmadd_ps(
                            _mm512_set1_ps(sc1[si + 1]),
                            _mm512_mul_ps(w11, xv1),
                            a1,
                        );

                        let o2 = off2[sub];
                        let w20 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                (o2 & 0xFFFF) as usize,
                                ((o2 >> 16) & 0xFFFF) as usize,
                            ),
                            sm23[si],
                            sign_bit_i32,
                        );
                        let w21 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                ((o2 >> 32) & 0xFFFF) as usize,
                                (o2 >> 48) as usize,
                            ),
                            sm23[si + 1],
                            sign_bit_i32,
                        );
                        a2 = _mm512_fmadd_ps(_mm512_set1_ps(sc2[si]), _mm512_mul_ps(w20, xv0), a2);
                        a2 = _mm512_fmadd_ps(
                            _mm512_set1_ps(sc2[si + 1]),
                            _mm512_mul_ps(w21, xv1),
                            a2,
                        );

                        let o3 = off3[sub];
                        let w30 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                (o3 & 0xFFFF) as usize,
                                ((o3 >> 16) & 0xFFFF) as usize,
                            ),
                            sm23[16 + si],
                            sign_bit_i32,
                        );
                        let w31 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                ((o3 >> 32) & 0xFFFF) as usize,
                                (o3 >> 48) as usize,
                            ),
                            sm23[16 + si + 1],
                            sign_bit_i32,
                        );
                        a3 = _mm512_fmadd_ps(_mm512_set1_ps(sc3[si]), _mm512_mul_ps(w30, xv0), a3);
                        a3 = _mm512_fmadd_ps(
                            _mm512_set1_ps(sc3[si + 1]),
                            _mm512_mul_ps(w31, xv1),
                            a3,
                        );
                    }

                    hsum4_add_to_y(a0, a1, a2, a3, y_out.as_mut_ptr().add(lr));
                    lr += 4;
                }

                for lr in main_rows..valid_rows {
                    let sc = unpack_iq2_16scales(sc_base.add(lr * 8), d_arr[lr], scale_lut);
                    let q = _mm512_loadu_si512(qs_base.add(lr * 64) as *const __m512i);
                    let mut off = [0u64; 8];
                    _mm512_storeu_si512(
                        off.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_and_si512(q, mask511), 5),
                    );
                    let idx64 =
                        _mm512_castsi256_si512(_mm512_cvtepi16_epi8(_mm512_srli_epi16(q, 9)));
                    let sm = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx64, ks_lo, ks_hi)
                    } else {
                        ksigns_lookup64_scalar(idx64)
                    };
                    let mut a0 = _mm512_setzero_ps();
                    let mut a1 = _mm512_setzero_ps();
                    for sub in 0..8usize {
                        let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                        let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                        let o = off[sub];
                        let si = sub * 2;
                        let w0 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                (o & 0xFFFF) as usize,
                                ((o >> 16) & 0xFFFF) as usize,
                            ),
                            sm[si],
                            sign_bit_i32,
                        );
                        let w1 = apply_sign_mask16(
                            load_f32x8x2_off(
                                lut_base,
                                ((o >> 32) & 0xFFFF) as usize,
                                (o >> 48) as usize,
                            ),
                            sm[si + 1],
                            sign_bit_i32,
                        );
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(sc[si]), _mm512_mul_ps(w0, xv0), a0);
                        a1 = _mm512_fmadd_ps(
                            _mm512_set1_ps(sc[si + 1]),
                            _mm512_mul_ps(w1, xv1),
                            a1,
                        );
                    }
                    y_out[lr] += hsum1_zmm_ps(_mm512_add_ps(a0, a1));
                }
            }
        }

        #[target_feature(enable = $feat)]
        unsafe fn $gemm_name<const M: usize>(
            tile_strip: &[u8],
            x_ptrs: &[*const f32; M],
            y_ptrs: &[*mut f32; M],
            valid_rows: usize,
            cols: usize,
        ) {
            use std::arch::x86_64::*;

            let k_tiles = cols / 256;
            let tbytes = 2368usize;
            let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
            let mask511 = _mm512_set1_epi16(511);
            let lut_base = IQ2XS_GRID_F32.0.as_ptr() as *const u8;
            let scale_lut = _mm512_load_ps(IQ2_SCALE_LUT.0.as_ptr());
            let ks_lo = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr() as *const __m512i);
            let ks_hi = _mm512_load_si512(KSIGNS_ALIGNED.0.as_ptr().add(64) as *const __m512i);
            let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let main_rows = valid_rows & !1;
            let mut y_acc = [[0.0f32; 32]; M];
            let mut panel = AlignedXPanel256::<M> {
                data: [[[0.0f32; 16]; M]; 16],
            };

            for kt in 0..k_tiles {
                let tile = tile_strip.as_ptr().add(kt * tbytes);
                pack_x256(x_ptrs, kt * 256, &mut panel);
                if kt + 1 < k_tiles {
                    let next = tile.add(tbytes);
                    _mm_prefetch(next as *const i8, _MM_HINT_T0);
                    _mm_prefetch(next.add(320) as *const i8, _MM_HINT_T0);
                }

                let d_arr = load_f16x32_lowbit(tile as *const u16);
                let sc_base = tile.add(64);
                let qs_base = tile.add(320);

                let mut lr = 0usize;
                while lr < main_rows {
                    let sc0 = unpack_iq2_16scales(sc_base.add(lr * 8), d_arr[lr], scale_lut);
                    let sc1 =
                        unpack_iq2_16scales(sc_base.add((lr + 1) * 8), d_arr[lr + 1], scale_lut);
                    let q0 = _mm512_loadu_si512(qs_base.add(lr * 64) as *const __m512i);
                    let q1 = _mm512_loadu_si512(qs_base.add((lr + 1) * 64) as *const __m512i);

                    let mut off0 = [0u64; 8];
                    let mut off1 = [0u64; 8];
                    _mm512_storeu_si512(
                        off0.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_and_si512(q0, mask511), 5),
                    );
                    _mm512_storeu_si512(
                        off1.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_and_si512(q1, mask511), 5),
                    );

                    let idx01 = concat_i64x4(
                        _mm512_cvtepi16_epi8(_mm512_srli_epi16(q0, 9)),
                        _mm512_cvtepi16_epi8(_mm512_srli_epi16(q1, 9)),
                    );
                    let sm01 = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx01, ks_lo, ks_hi)
                    } else {
                        let _ = (ks_lo, ks_hi);
                        ksigns_lookup64_scalar(idx01)
                    };

                    let mut acc0 = [_mm512_setzero_ps(); M];
                    let mut acc1 = [_mm512_setzero_ps(); M];

                    for sub in 0..8usize {
                        let o0 = off0[sub];
                        let o1 = off1[sub];
                        let si = sub * 2;

                        let w00 = _mm512_mul_ps(
                            _mm512_set1_ps(sc0[si]),
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    (o0 & 0xFFFF) as usize,
                                    ((o0 >> 16) & 0xFFFF) as usize,
                                ),
                                sm01[si],
                                sign_bit_i32,
                            ),
                        );
                        let w10 = _mm512_mul_ps(
                            _mm512_set1_ps(sc1[si]),
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    (o1 & 0xFFFF) as usize,
                                    ((o1 >> 16) & 0xFFFF) as usize,
                                ),
                                sm01[16 + si],
                                sign_bit_i32,
                            ),
                        );
                        let x_slice0 = &panel.data[si];
                        for t in 0..M {
                            let xv = _mm512_load_ps(x_slice0[t].as_ptr());
                            acc0[t] = _mm512_fmadd_ps(w00, xv, acc0[t]);
                            acc1[t] = _mm512_fmadd_ps(w10, xv, acc1[t]);
                        }

                        let w01 = _mm512_mul_ps(
                            _mm512_set1_ps(sc0[si + 1]),
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    ((o0 >> 32) & 0xFFFF) as usize,
                                    (o0 >> 48) as usize,
                                ),
                                sm01[si + 1],
                                sign_bit_i32,
                            ),
                        );
                        let w11 = _mm512_mul_ps(
                            _mm512_set1_ps(sc1[si + 1]),
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    ((o1 >> 32) & 0xFFFF) as usize,
                                    (o1 >> 48) as usize,
                                ),
                                sm01[16 + si + 1],
                                sign_bit_i32,
                            ),
                        );
                        let x_slice1 = &panel.data[si + 1];
                        for t in 0..M {
                            let xv = _mm512_load_ps(x_slice1[t].as_ptr());
                            acc0[t] = _mm512_fmadd_ps(w01, xv, acc0[t]);
                            acc1[t] = _mm512_fmadd_ps(w11, xv, acc1[t]);
                        }
                    }

                    reduce_and_accum_m(&acc0, &mut y_acc, lr);
                    reduce_and_accum_m(&acc1, &mut y_acc, lr + 1);
                    lr += 2;
                }

                if main_rows < valid_rows {
                    let lr = main_rows;
                    let sc = unpack_iq2_16scales(sc_base.add(lr * 8), d_arr[lr], scale_lut);
                    let q = _mm512_loadu_si512(qs_base.add(lr * 64) as *const __m512i);
                    let mut off = [0u64; 8];
                    _mm512_storeu_si512(
                        off.as_mut_ptr() as *mut __m512i,
                        _mm512_slli_epi16(_mm512_and_si512(q, mask511), 5),
                    );
                    let idx64 =
                        _mm512_castsi256_si512(_mm512_cvtepi16_epi8(_mm512_srli_epi16(q, 9)));
                    let sm = if $use_vbmi {
                        ksigns_lookup64_vbmi(idx64, ks_lo, ks_hi)
                    } else {
                        ksigns_lookup64_scalar(idx64)
                    };
                    let mut acc = [_mm512_setzero_ps(); M];
                    for sub in 0..8usize {
                        let o = off[sub];
                        let si = sub * 2;
                        let w0 = _mm512_mul_ps(
                            _mm512_set1_ps(sc[si]),
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    (o & 0xFFFF) as usize,
                                    ((o >> 16) & 0xFFFF) as usize,
                                ),
                                sm[si],
                                sign_bit_i32,
                            ),
                        );
                        let w1 = _mm512_mul_ps(
                            _mm512_set1_ps(sc[si + 1]),
                            apply_sign_mask16(
                                load_f32x8x2_off(
                                    lut_base,
                                    ((o >> 32) & 0xFFFF) as usize,
                                    (o >> 48) as usize,
                                ),
                                sm[si + 1],
                                sign_bit_i32,
                            ),
                        );
                        let x_slice0 = &panel.data[si];
                        let x_slice1 = &panel.data[si + 1];
                        for t in 0..M {
                            acc[t] = _mm512_fmadd_ps(w0, _mm512_load_ps(x_slice0[t].as_ptr()), acc[t]);
                            acc[t] = _mm512_fmadd_ps(w1, _mm512_load_ps(x_slice1[t].as_ptr()), acc[t]);
                        }
                    }
                    reduce_and_accum_m(&acc, &mut y_acc, lr);
                }
            }
            store_y_acc(&y_acc, y_ptrs, valid_rows);
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_iq2xs_kernels!(
    gemv_iq2xs_tile128_vbmi,
    gemm_iq2xs_tile128_m_vbmi,
    "avx512f,avx512bw,avx512vl,avx512vbmi,f16c",
    true
);
#[cfg(target_arch = "x86_64")]
define_iq2xs_kernels!(
    gemv_iq2xs_tile128_novbmi,
    gemm_iq2xs_tile128_m_novbmi,
    "avx512f,avx512bw,avx512vl,f16c",
    false
);

// ============================================================================
// 5. IQ2_S — 16 KiB 0-ULP FP16 LUT (`vcvtph2ps`) + Pre-Shifted u64 Offsets
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_iq2s_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
    y_out[..valid_rows].fill(0.0);
    let k_tiles = cols / 256;
    let tbytes = 2624usize;
    let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
    let lut_base = IQ2S_GRID_F16.0.as_ptr() as *const u8;
    let scale_lut = _mm512_load_ps(IQ2_SCALE_LUT.0.as_ptr());
    let dup4 = _mm512_load_si512(DUP4_U16_LUT.0.as_ptr() as *const __m512i);
    let shifts = _mm512_load_si512(IQ2S_SHIFT_U16.0.as_ptr() as *const __m512i);
    let main_rows = valid_rows & !3;

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        if kt + 1 < k_tiles {
            let next = tile.add(tbytes);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(576) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(832) as *const i8, _MM_HINT_T0);
        }

        let d_arr = load_f16x32_lowbit(tile as *const u16);
        let sc_base = tile.add(64);
        let qh_base = tile.add(320);
        let qs_base = tile.add(576);

        let mut lr = 0usize;
        while lr < main_rows {
            if lr + 4 < valid_rows {
                let pf = qs_base.add((lr + 4) * 64);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
            }

            let sc0 = unpack_iq2_16scales(sc_base.add(lr * 8), d_arr[lr], scale_lut);
            let sc1 = unpack_iq2_16scales(sc_base.add((lr + 1) * 8), d_arr[lr + 1], scale_lut);
            let sc2 = unpack_iq2_16scales(sc_base.add((lr + 2) * 8), d_arr[lr + 2], scale_lut);
            let sc3 = unpack_iq2_16scales(sc_base.add((lr + 3) * 8), d_arr[lr + 3], scale_lut);

            let r0 = qs_base.add(lr * 64);
            let r1 = qs_base.add((lr + 1) * 64);
            let r2 = qs_base.add((lr + 2) * 64);
            let r3 = qs_base.add((lr + 3) * 64);

            let off0 = precompute_iq2s_offs(r0, qh_base.add(lr * 8), dup4, shifts);
            let off1 = precompute_iq2s_offs(r1, qh_base.add((lr + 1) * 8), dup4, shifts);
            let off2 = precompute_iq2s_offs(r2, qh_base.add((lr + 2) * 8), dup4, shifts);
            let off3 = precompute_iq2s_offs(r3, qh_base.add((lr + 3) * 8), dup4, shifts);

            let sp0 = r0.add(32);
            let sp1 = r1.add(32);
            let sp2 = r2.add(32);
            let sp3 = r3.add(32);

            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();

            for sub in 0..8usize {
                let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                let si = sub * 2;
                let sbi = sub * 4;

                let o0 = off0[sub];
                let w00 = apply_sign_mask16(
                    load_iq2s_f16x8x2_off(
                        lut_base,
                        (o0 & 0xFFFF) as usize,
                        ((o0 >> 16) & 0xFFFF) as usize,
                    ),
                    read_u16_ptr(sp0.add(sbi)),
                    sign_bit_i32,
                );
                let w01 = apply_sign_mask16(
                    load_iq2s_f16x8x2_off(
                        lut_base,
                        ((o0 >> 32) & 0xFFFF) as usize,
                        (o0 >> 48) as usize,
                    ),
                    read_u16_ptr(sp0.add(sbi + 2)),
                    sign_bit_i32,
                );
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(sc0[si]), _mm512_mul_ps(w00, xv0), a0);
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(sc0[si + 1]), _mm512_mul_ps(w01, xv1), a0);

                let o1 = off1[sub];
                let w10 = apply_sign_mask16(
                    load_iq2s_f16x8x2_off(
                        lut_base,
                        (o1 & 0xFFFF) as usize,
                        ((o1 >> 16) & 0xFFFF) as usize,
                    ),
                    read_u16_ptr(sp1.add(sbi)),
                    sign_bit_i32,
                );
                let w11 = apply_sign_mask16(
                    load_iq2s_f16x8x2_off(
                        lut_base,
                        ((o1 >> 32) & 0xFFFF) as usize,
                        (o1 >> 48) as usize,
                    ),
                    read_u16_ptr(sp1.add(sbi + 2)),
                    sign_bit_i32,
                );
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(sc1[si]), _mm512_mul_ps(w10, xv0), a1);
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(sc1[si + 1]), _mm512_mul_ps(w11, xv1), a1);

                let o2 = off2[sub];
                let w20 = apply_sign_mask16(
                    load_iq2s_f16x8x2_off(
                        lut_base,
                        (o2 & 0xFFFF) as usize,
                        ((o2 >> 16) & 0xFFFF) as usize,
                    ),
                    read_u16_ptr(sp2.add(sbi)),
                    sign_bit_i32,
                );
                let w21 = apply_sign_mask16(
                    load_iq2s_f16x8x2_off(
                        lut_base,
                        ((o2 >> 32) & 0xFFFF) as usize,
                        (o2 >> 48) as usize,
                    ),
                    read_u16_ptr(sp2.add(sbi + 2)),
                    sign_bit_i32,
                );
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(sc2[si]), _mm512_mul_ps(w20, xv0), a2);
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(sc2[si + 1]), _mm512_mul_ps(w21, xv1), a2);

                let o3 = off3[sub];
                let w30 = apply_sign_mask16(
                    load_iq2s_f16x8x2_off(
                        lut_base,
                        (o3 & 0xFFFF) as usize,
                        ((o3 >> 16) & 0xFFFF) as usize,
                    ),
                    read_u16_ptr(sp3.add(sbi)),
                    sign_bit_i32,
                );
                let w31 = apply_sign_mask16(
                    load_iq2s_f16x8x2_off(
                        lut_base,
                        ((o3 >> 32) & 0xFFFF) as usize,
                        (o3 >> 48) as usize,
                    ),
                    read_u16_ptr(sp3.add(sbi + 2)),
                    sign_bit_i32,
                );
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(sc3[si]), _mm512_mul_ps(w30, xv0), a3);
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(sc3[si + 1]), _mm512_mul_ps(w31, xv1), a3);
            }

            hsum4_add_to_y(a0, a1, a2, a3, y_out.as_mut_ptr().add(lr));
            lr += 4;
        }

        for lr in main_rows..valid_rows {
            let sc = unpack_iq2_16scales(sc_base.add(lr * 8), d_arr[lr], scale_lut);
            let r = qs_base.add(lr * 64);
            let off = precompute_iq2s_offs(r, qh_base.add(lr * 8), dup4, shifts);
            let sp = r.add(32);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            for (sub, &o) in off.iter().enumerate() {
                let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                let si = sub * 2;
                let w0 = apply_sign_mask16(
                    load_iq2s_f16x8x2_off(
                        lut_base,
                        (o & 0xFFFF) as usize,
                        ((o >> 16) & 0xFFFF) as usize,
                    ),
                    read_u16_ptr(sp.add(sub * 4)),
                    sign_bit_i32,
                );
                let w1 = apply_sign_mask16(
                    load_iq2s_f16x8x2_off(
                        lut_base,
                        ((o >> 32) & 0xFFFF) as usize,
                        (o >> 48) as usize,
                    ),
                    read_u16_ptr(sp.add(sub * 4 + 2)),
                    sign_bit_i32,
                );
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(sc[si]), _mm512_mul_ps(w0, xv0), a0);
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(sc[si + 1]), _mm512_mul_ps(w1, xv1), a1);
            }
            y_out[lr] += hsum1_zmm_ps(_mm512_add_ps(a0, a1));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemm_iq2s_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_ptrs: &[*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let k_tiles = cols / 256;
    let tbytes = 2624usize;
    let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
    let lut_base = IQ2S_GRID_F16.0.as_ptr() as *const u8;
    let scale_lut = _mm512_load_ps(IQ2_SCALE_LUT.0.as_ptr());
    let dup4 = _mm512_load_si512(DUP4_U16_LUT.0.as_ptr() as *const __m512i);
    let shifts = _mm512_load_si512(IQ2S_SHIFT_U16.0.as_ptr() as *const __m512i);
    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let main_rows = valid_rows & !1;
    let mut y_acc = [[0.0f32; 32]; M];
    let mut panel = AlignedXPanel256::<M> {
        data: [[[0.0f32; 16]; M]; 16],
    };

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        pack_x256(x_ptrs, kt * 256, &mut panel);
        if kt + 1 < k_tiles {
            let next = tile.add(tbytes);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(576) as *const i8, _MM_HINT_T0);
        }

        let d_arr = load_f16x32_lowbit(tile as *const u16);
        let sc_base = tile.add(64);
        let qh_base = tile.add(320);
        let qs_base = tile.add(576);

        let mut lr = 0usize;
        while lr < main_rows {
            let sc0 = unpack_iq2_16scales(sc_base.add(lr * 8), d_arr[lr], scale_lut);
            let sc1 = unpack_iq2_16scales(sc_base.add((lr + 1) * 8), d_arr[lr + 1], scale_lut);
            let r0 = qs_base.add(lr * 64);
            let r1 = qs_base.add((lr + 1) * 64);
            let off0 = precompute_iq2s_offs(r0, qh_base.add(lr * 8), dup4, shifts);
            let off1 = precompute_iq2s_offs(r1, qh_base.add((lr + 1) * 8), dup4, shifts);
            let sp0 = r0.add(32);
            let sp1 = r1.add(32);

            let mut acc0 = [_mm512_setzero_ps(); M];
            let mut acc1 = [_mm512_setzero_ps(); M];

            for sub in 0..8usize {
                let o0 = off0[sub];
                let o1 = off1[sub];
                let si = sub * 2;
                let sbi = sub * 4;

                let w00 = _mm512_mul_ps(
                    _mm512_set1_ps(sc0[si]),
                    apply_sign_mask16(
                        load_iq2s_f16x8x2_off(
                            lut_base,
                            (o0 & 0xFFFF) as usize,
                            ((o0 >> 16) & 0xFFFF) as usize,
                        ),
                        read_u16_ptr(sp0.add(sbi)),
                        sign_bit_i32,
                    ),
                );
                let w10 = _mm512_mul_ps(
                    _mm512_set1_ps(sc1[si]),
                    apply_sign_mask16(
                        load_iq2s_f16x8x2_off(
                            lut_base,
                            (o1 & 0xFFFF) as usize,
                            ((o1 >> 16) & 0xFFFF) as usize,
                        ),
                        read_u16_ptr(sp1.add(sbi)),
                        sign_bit_i32,
                    ),
                );
                let x_slice0 = &panel.data[si];
                for t in 0..M {
                    let xv = _mm512_load_ps(x_slice0[t].as_ptr());
                    acc0[t] = _mm512_fmadd_ps(w00, xv, acc0[t]);
                    acc1[t] = _mm512_fmadd_ps(w10, xv, acc1[t]);
                }

                let w01 = _mm512_mul_ps(
                    _mm512_set1_ps(sc0[si + 1]),
                    apply_sign_mask16(
                        load_iq2s_f16x8x2_off(
                            lut_base,
                            ((o0 >> 32) & 0xFFFF) as usize,
                            (o0 >> 48) as usize,
                        ),
                        read_u16_ptr(sp0.add(sbi + 2)),
                        sign_bit_i32,
                    ),
                );
                let w11 = _mm512_mul_ps(
                    _mm512_set1_ps(sc1[si + 1]),
                    apply_sign_mask16(
                        load_iq2s_f16x8x2_off(
                            lut_base,
                            ((o1 >> 32) & 0xFFFF) as usize,
                            (o1 >> 48) as usize,
                        ),
                        read_u16_ptr(sp1.add(sbi + 2)),
                        sign_bit_i32,
                    ),
                );
                let x_slice1 = &panel.data[si + 1];
                for t in 0..M {
                    let xv = _mm512_load_ps(x_slice1[t].as_ptr());
                    acc0[t] = _mm512_fmadd_ps(w01, xv, acc0[t]);
                    acc1[t] = _mm512_fmadd_ps(w11, xv, acc1[t]);
                }
            }

            reduce_and_accum_m(&acc0, &mut y_acc, lr);
            reduce_and_accum_m(&acc1, &mut y_acc, lr + 1);
            lr += 2;
        }

        if main_rows < valid_rows {
            let lr = main_rows;
            let sc = unpack_iq2_16scales(sc_base.add(lr * 8), d_arr[lr], scale_lut);
            let r = qs_base.add(lr * 64);
            let off = precompute_iq2s_offs(r, qh_base.add(lr * 8), dup4, shifts);
            let sp = r.add(32);
            let mut acc = [_mm512_setzero_ps(); M];
            for (sub, &o) in off.iter().enumerate() {
                let si = sub * 2;
                let w0 = _mm512_mul_ps(
                    _mm512_set1_ps(sc[si]),
                    apply_sign_mask16(
                        load_iq2s_f16x8x2_off(
                            lut_base,
                            (o & 0xFFFF) as usize,
                            ((o >> 16) & 0xFFFF) as usize,
                        ),
                        read_u16_ptr(sp.add(sub * 4)),
                        sign_bit_i32,
                    ),
                );
                let w1 = _mm512_mul_ps(
                    _mm512_set1_ps(sc[si + 1]),
                    apply_sign_mask16(
                        load_iq2s_f16x8x2_off(
                            lut_base,
                            ((o >> 32) & 0xFFFF) as usize,
                            (o >> 48) as usize,
                        ),
                        read_u16_ptr(sp.add(sub * 4 + 2)),
                        sign_bit_i32,
                    ),
                );
                let x_slice0 = &panel.data[si];
                let x_slice1 = &panel.data[si + 1];
                for t in 0..M {
                    acc[t] = _mm512_fmadd_ps(w0, _mm512_load_ps(x_slice0[t].as_ptr()), acc[t]);
                    acc[t] = _mm512_fmadd_ps(w1, _mm512_load_ps(x_slice1[t].as_ptr()), acc[t]);
                }
            }
            reduce_and_accum_m(&acc, &mut y_acc, lr);
        }
    }
    store_y_acc(&y_acc, y_ptrs, valid_rows);
}

// ============================================================================
// 6. IQ1_S — 16 KiB Ternary `i8` LUT + Factored `x_sum32` Delta + 4-Row Blocking
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_iq1s_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
    y_out[..valid_rows].fill(0.0);
    let k_tiles = cols / 256;
    let tbytes = 1600usize;
    let sign_bit_256 = _mm256_set1_epi32(i32::MIN);
    let lut_u64 = IQ1S_GRID_I8.0.as_ptr() as *const u64;
    let scale_lut_256 = _mm256_load_ps(IQ1_SCALE_LUT.0.as_ptr());
    let dup4 = _mm512_load_si512(DUP4_U16_LUT.0.as_ptr() as *const __m512i);
    let shifts = _mm512_load_si512(IQ1S_SHIFT_U16.0.as_ptr() as *const __m512i);
    let main_rows = valid_rows & !3;

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        if kt + 1 < k_tiles {
            let next = tile.add(tbytes);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(576) as *const i8, _MM_HINT_T0);
        }

        let x_sum32_delta = compute_x_sum32_delta(x_ptr);
        let x_sum32_bits = _mm256_castps_si256(x_sum32_delta);

        let d_arr = load_f16x32_lowbit(tile as *const u16);
        let qh_base = tile.add(64);
        let qs_base = tile.add(576);

        let mut lr = 0usize;
        while lr < main_rows {
            if lr + 4 < valid_rows {
                _mm_prefetch(qh_base.add((lr + 4) * 16) as *const i8, _MM_HINT_T0);
                _mm_prefetch(qs_base.add((lr + 4) * 32) as *const i8, _MM_HINT_T0);
            }

            let mut dl_rows = [[0.0f32; 8]; 4];
            let mut delta_corr = [0.0f32; 4];
            let mut idx_rows = [[0u64; 8]; 4];

            for r in 0..4usize {
                let row = lr + r;
                let qh8 = _mm_loadu_si128(qh_base.add(row * 16) as *const __m128i);
                let ls = _mm256_and_si256(
                    _mm256_srli_epi32(_mm256_cvtepu16_epi32(qh8), 12),
                    _mm256_set1_epi32(7),
                );
                let dl_v = _mm256_mul_ps(
                    _mm256_set1_ps(d_arr[row]),
                    _mm256_permutexvar_ps(ls, scale_lut_256),
                );
                _mm256_storeu_ps(dl_rows[r].as_mut_ptr(), dl_v);

                let neg_mask8 = _mm_movepi16_mask(qh8);
                let xd = _mm256_castsi256_ps(_mm256_mask_xor_epi32(
                    x_sum32_bits,
                    neg_mask8,
                    x_sum32_bits,
                    sign_bit_256,
                ));
                delta_corr[r] = hsum1_ymm_ps(_mm256_mul_ps(dl_v, xd));
                idx_rows[r] = precompute_iq1s_idxs(qs_base.add(row * 32), qh8, dup4, shifts);
            }

            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();

            for sub in 0..8usize {
                let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));

                let i0 = idx_rows[0][sub];
                let w00 = load_iq1_i8x8x2(
                    lut_u64,
                    (i0 & 0xFFFF) as usize,
                    ((i0 >> 16) & 0xFFFF) as usize,
                );
                let w01 = load_iq1_i8x8x2(
                    lut_u64,
                    ((i0 >> 32) & 0xFFFF) as usize,
                    (i0 >> 48) as usize,
                );
                let p0 = _mm512_fmadd_ps(w01, xv1, _mm512_mul_ps(w00, xv0));
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(dl_rows[0][sub]), p0, a0);

                let i1 = idx_rows[1][sub];
                let w10 = load_iq1_i8x8x2(
                    lut_u64,
                    (i1 & 0xFFFF) as usize,
                    ((i1 >> 16) & 0xFFFF) as usize,
                );
                let w11 = load_iq1_i8x8x2(
                    lut_u64,
                    ((i1 >> 32) & 0xFFFF) as usize,
                    (i1 >> 48) as usize,
                );
                let p1 = _mm512_fmadd_ps(w11, xv1, _mm512_mul_ps(w10, xv0));
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(dl_rows[1][sub]), p1, a1);

                let i2 = idx_rows[2][sub];
                let w20 = load_iq1_i8x8x2(
                    lut_u64,
                    (i2 & 0xFFFF) as usize,
                    ((i2 >> 16) & 0xFFFF) as usize,
                );
                let w21 = load_iq1_i8x8x2(
                    lut_u64,
                    ((i2 >> 32) & 0xFFFF) as usize,
                    (i2 >> 48) as usize,
                );
                let p2 = _mm512_fmadd_ps(w21, xv1, _mm512_mul_ps(w20, xv0));
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(dl_rows[2][sub]), p2, a2);

                let i3 = idx_rows[3][sub];
                let w30 = load_iq1_i8x8x2(
                    lut_u64,
                    (i3 & 0xFFFF) as usize,
                    ((i3 >> 16) & 0xFFFF) as usize,
                );
                let w31 = load_iq1_i8x8x2(
                    lut_u64,
                    ((i3 >> 32) & 0xFFFF) as usize,
                    (i3 >> 48) as usize,
                );
                let p3 = _mm512_fmadd_ps(w31, xv1, _mm512_mul_ps(w30, xv0));
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(dl_rows[3][sub]), p3, a3);
            }

            let y_ptr = y_out.as_mut_ptr().add(lr);
            let sum4 = _mm_add_ps(hsum4_zmm_ps(a0, a1, a2, a3), _mm_loadu_ps(delta_corr.as_ptr()));
            _mm_storeu_ps(y_ptr, _mm_add_ps(_mm_loadu_ps(y_ptr), sum4));
            lr += 4;
        }

        for lr in main_rows..valid_rows {
            let qh8 = _mm_loadu_si128(qh_base.add(lr * 16) as *const __m128i);
            let ls = _mm256_and_si256(
                _mm256_srli_epi32(_mm256_cvtepu16_epi32(qh8), 12),
                _mm256_set1_epi32(7),
            );
            let dl_v = _mm256_mul_ps(
                _mm256_set1_ps(d_arr[lr]),
                _mm256_permutexvar_ps(ls, scale_lut_256),
            );
            let mut dl = [0.0f32; 8];
            _mm256_storeu_ps(dl.as_mut_ptr(), dl_v);
            let neg_mask8 = _mm_movepi16_mask(qh8);
            let xd = _mm256_castsi256_ps(_mm256_mask_xor_epi32(
                x_sum32_bits,
                neg_mask8,
                x_sum32_bits,
                sign_bit_256,
            ));
            let corr = hsum1_ymm_ps(_mm256_mul_ps(dl_v, xd));
            let idxs = precompute_iq1s_idxs(qs_base.add(lr * 32), qh8, dup4, shifts);

            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            for sub in 0..8usize {
                let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                let iw = idxs[sub];
                let w0 = load_iq1_i8x8x2(
                    lut_u64,
                    (iw & 0xFFFF) as usize,
                    ((iw >> 16) & 0xFFFF) as usize,
                );
                let w1 = load_iq1_i8x8x2(
                    lut_u64,
                    ((iw >> 32) & 0xFFFF) as usize,
                    (iw >> 48) as usize,
                );
                let p = _mm512_fmadd_ps(w1, xv1, _mm512_mul_ps(w0, xv0));
                let db = _mm512_set1_ps(dl[sub]);
                if (sub & 1) == 0 {
                    a0 = _mm512_fmadd_ps(db, p, a0);
                } else {
                    a1 = _mm512_fmadd_ps(db, p, a1);
                }
            }
            y_out[lr] += hsum1_zmm_ps(_mm512_add_ps(a0, a1)) + corr;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemm_iq1s_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_ptrs: &[*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let k_tiles = cols / 256;
    let tbytes = 1600usize;
    let sign_bit_256 = _mm256_set1_epi32(i32::MIN);
    let lut_u64 = IQ1S_GRID_I8.0.as_ptr() as *const u64;
    let scale_lut_256 = _mm256_load_ps(IQ1_SCALE_LUT.0.as_ptr());
    let dup4 = _mm512_load_si512(DUP4_U16_LUT.0.as_ptr() as *const __m512i);
    let shifts = _mm512_load_si512(IQ1S_SHIFT_U16.0.as_ptr() as *const __m512i);
    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let main_rows = valid_rows & !1;
    let mut y_acc = [[0.0f32; 32]; M];
    let mut panel = AlignedXPanel256::<M> {
        data: [[[0.0f32; 16]; M]; 16],
    };

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_sum32_delta = pack_x256_and_sum32_delta(x_ptrs, kt * 256, &mut panel);
        if kt + 1 < k_tiles {
            let next = tile.add(tbytes);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(576) as *const i8, _MM_HINT_T0);
        }

        let d_arr = load_f16x32_lowbit(tile as *const u16);
        let qh_base = tile.add(64);
        let qs_base = tile.add(576);

        let mut lr = 0usize;
        while lr < main_rows {
            let qh0 = _mm_loadu_si128(qh_base.add(lr * 16) as *const __m128i);
            let qh1 = _mm_loadu_si128(qh_base.add((lr + 1) * 16) as *const __m128i);
            let ls0 = _mm256_and_si256(
                _mm256_srli_epi32(_mm256_cvtepu16_epi32(qh0), 12),
                _mm256_set1_epi32(7),
            );
            let ls1 = _mm256_and_si256(
                _mm256_srli_epi32(_mm256_cvtepu16_epi32(qh1), 12),
                _mm256_set1_epi32(7),
            );
            let dl0_v = _mm256_mul_ps(
                _mm256_set1_ps(d_arr[lr]),
                _mm256_permutexvar_ps(ls0, scale_lut_256),
            );
            let dl1_v = _mm256_mul_ps(
                _mm256_set1_ps(d_arr[lr + 1]),
                _mm256_permutexvar_ps(ls1, scale_lut_256),
            );
            let mut dl0 = [0.0f32; 8];
            let mut dl1 = [0.0f32; 8];
            _mm256_storeu_ps(dl0.as_mut_ptr(), dl0_v);
            _mm256_storeu_ps(dl1.as_mut_ptr(), dl1_v);

            let neg0 = _mm_movepi16_mask(qh0);
            let neg1 = _mm_movepi16_mask(qh1);
            for t in 0..M {
                let xb = _mm256_castps_si256(x_sum32_delta[t]);
                let xd0 = _mm256_castsi256_ps(_mm256_mask_xor_epi32(xb, neg0, xb, sign_bit_256));
                let xd1 = _mm256_castsi256_ps(_mm256_mask_xor_epi32(xb, neg1, xb, sign_bit_256));
                y_acc[t][lr] += hsum1_ymm_ps(_mm256_mul_ps(dl0_v, xd0));
                y_acc[t][lr + 1] += hsum1_ymm_ps(_mm256_mul_ps(dl1_v, xd1));
            }

            let idx0 = precompute_iq1s_idxs(qs_base.add(lr * 32), qh0, dup4, shifts);
            let idx1 = precompute_iq1s_idxs(qs_base.add((lr + 1) * 32), qh1, dup4, shifts);

            let mut acc0 = [_mm512_setzero_ps(); M];
            let mut acc1 = [_mm512_setzero_ps(); M];

            for sub in 0..8usize {
                let db0 = _mm512_set1_ps(dl0[sub]);
                let db1 = _mm512_set1_ps(dl1[sub]);
                let i0 = idx0[sub];
                let i1 = idx1[sub];

                let w00 = _mm512_mul_ps(
                    db0,
                    load_iq1_i8x8x2(
                        lut_u64,
                        (i0 & 0xFFFF) as usize,
                        ((i0 >> 16) & 0xFFFF) as usize,
                    ),
                );
                let w10 = _mm512_mul_ps(
                    db1,
                    load_iq1_i8x8x2(
                        lut_u64,
                        (i1 & 0xFFFF) as usize,
                        ((i1 >> 16) & 0xFFFF) as usize,
                    ),
                );
                let x_slice0 = &panel.data[sub * 2];
                for t in 0..M {
                    let xv = _mm512_load_ps(x_slice0[t].as_ptr());
                    acc0[t] = _mm512_fmadd_ps(w00, xv, acc0[t]);
                    acc1[t] = _mm512_fmadd_ps(w10, xv, acc1[t]);
                }

                let w01 = _mm512_mul_ps(
                    db0,
                    load_iq1_i8x8x2(
                        lut_u64,
                        ((i0 >> 32) & 0xFFFF) as usize,
                        (i0 >> 48) as usize,
                    ),
                );
                let w11 = _mm512_mul_ps(
                    db1,
                    load_iq1_i8x8x2(
                        lut_u64,
                        ((i1 >> 32) & 0xFFFF) as usize,
                        (i1 >> 48) as usize,
                    ),
                );
                let x_slice1 = &panel.data[sub * 2 + 1];
                for t in 0..M {
                    let xv = _mm512_load_ps(x_slice1[t].as_ptr());
                    acc0[t] = _mm512_fmadd_ps(w01, xv, acc0[t]);
                    acc1[t] = _mm512_fmadd_ps(w11, xv, acc1[t]);
                }
            }

            reduce_and_accum_m(&acc0, &mut y_acc, lr);
            reduce_and_accum_m(&acc1, &mut y_acc, lr + 1);
            lr += 2;
        }

        if main_rows < valid_rows {
            let lr = main_rows;
            let qh = _mm_loadu_si128(qh_base.add(lr * 16) as *const __m128i);
            let ls = _mm256_and_si256(
                _mm256_srli_epi32(_mm256_cvtepu16_epi32(qh), 12),
                _mm256_set1_epi32(7),
            );
            let dl_v = _mm256_mul_ps(
                _mm256_set1_ps(d_arr[lr]),
                _mm256_permutexvar_ps(ls, scale_lut_256),
            );
            let mut dl = [0.0f32; 8];
            _mm256_storeu_ps(dl.as_mut_ptr(), dl_v);
            let neg = _mm_movepi16_mask(qh);
            for t in 0..M {
                let xb = _mm256_castps_si256(x_sum32_delta[t]);
                let xd = _mm256_castsi256_ps(_mm256_mask_xor_epi32(xb, neg, xb, sign_bit_256));
                y_acc[t][lr] += hsum1_ymm_ps(_mm256_mul_ps(dl_v, xd));
            }
            let idxs = precompute_iq1s_idxs(qs_base.add(lr * 32), qh, dup4, shifts);
            let mut acc = [_mm512_setzero_ps(); M];
            for sub in 0..8usize {
                let db = _mm512_set1_ps(dl[sub]);
                let iw = idxs[sub];
                let w0 = _mm512_mul_ps(
                    db,
                    load_iq1_i8x8x2(
                        lut_u64,
                        (iw & 0xFFFF) as usize,
                        ((iw >> 16) & 0xFFFF) as usize,
                    ),
                );
                let w1 = _mm512_mul_ps(
                    db,
                    load_iq1_i8x8x2(
                        lut_u64,
                        ((iw >> 32) & 0xFFFF) as usize,
                        (iw >> 48) as usize,
                    ),
                );
                let x_slice0 = &panel.data[sub * 2];
                let x_slice1 = &panel.data[sub * 2 + 1];
                for t in 0..M {
                    acc[t] = _mm512_fmadd_ps(w0, _mm512_load_ps(x_slice0[t].as_ptr()), acc[t]);
                    acc[t] = _mm512_fmadd_ps(w1, _mm512_load_ps(x_slice1[t].as_ptr()), acc[t]);
                }
            }
            reduce_and_accum_m(&acc, &mut y_acc, lr);
        }
    }
    store_y_acc(&y_acc, y_ptrs, valid_rows);
}

// ============================================================================
// 7. IQ1_M — 16 KiB Ternary `i8` LUT + Split 32-Delta Factoring + 4-Row Blocking
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_iq1m_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
    y_out[..valid_rows].fill(0.0);
    let k_tiles = cols / 256;
    let tbytes = 1792usize;
    let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
    let lut_u64 = IQ1S_GRID_I8.0.as_ptr() as *const u64;
    let scale_lut = _mm512_load_ps(IQ1_SCALE_LUT.0.as_ptr());
    let sc_dup_idx = _mm512_load_si512(IQ1M_SC_DUP_IDX.0.as_ptr() as *const __m512i);
    let sc_shift = _mm512_load_si512(IQ1M_SC_SHIFT.0.as_ptr() as *const __m512i);
    let main_rows = valid_rows & !3;

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        if kt + 1 < k_tiles {
            let next = tile.add(tbytes);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(768) as *const i8, _MM_HINT_T0);
        }

        let (xd_even, xd_odd) = compute_x_sum8_delta_split(x_ptr);
        let xd_even_bits = _mm512_castps_si512(xd_even);
        let xd_odd_bits = _mm512_castps_si512(xd_odd);

        let sc_base = tile;
        let qh_base = tile.add(256);
        let qs_base = tile.add(768);

        let mut lr = 0usize;
        while lr < main_rows {
            if lr + 4 < valid_rows {
                _mm_prefetch(qh_base.add((lr + 4) * 16) as *const i8, _MM_HINT_T0);
                _mm_prefetch(qs_base.add((lr + 4) * 32) as *const i8, _MM_HINT_T0);
            }

            // Batch F16C conversion of 4 rows' `d` scales in 1 instruction.
            let db4 = (iq1m_row_d_bits(sc_base.add(lr * 8)) as u64)
                | ((iq1m_row_d_bits(sc_base.add((lr + 1) * 8)) as u64) << 16)
                | ((iq1m_row_d_bits(sc_base.add((lr + 2) * 8)) as u64) << 32)
                | ((iq1m_row_d_bits(sc_base.add((lr + 3) * 8)) as u64) << 48);
            let mut d4 = [0.0f32; 4];
            _mm_storeu_ps(d4.as_mut_ptr(), _mm_cvtph_ps(_mm_cvtsi64_si128(db4 as i64)));

            let mut dl_rows = [[0.0f32; 16]; 4];
            let mut delta_corr = [0.0f32; 4];
            let mut idx_rows = [[0u64; 8]; 4];

            for r in 0..4usize {
                let row = lr + r;
                let (dl_v, dl_arr) = unpack_iq1m_16scales(
                    sc_base.add(row * 8),
                    d4[r],
                    sc_dup_idx,
                    sc_shift,
                    scale_lut,
                );
                dl_rows[r] = dl_arr;

                let qh16 = _mm_loadu_si128(qh_base.add(row * 16) as *const __m128i);
                let mask_odd = _mm_movepi8_mask(qh16);
                let mask_even = _mm_movepi8_mask(_mm_slli_epi16(qh16, 4));
                let se = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                    xd_even_bits,
                    mask_even,
                    xd_even_bits,
                    sign_bit_i32,
                ));
                let so = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                    xd_odd_bits,
                    mask_odd,
                    xd_odd_bits,
                    sign_bit_i32,
                ));
                delta_corr[r] = hsum1_zmm_ps(_mm512_mul_ps(dl_v, _mm512_add_ps(se, so)));
                idx_rows[r] = precompute_iq1m_idxs(qs_base.add(row * 32), qh16);
            }

            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();

            let mut sub = 0usize;
            while sub < 8 {
                let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                let si = sub * 2;

                let i0 = idx_rows[0][sub];
                let w00 = load_iq1_i8x8x2(
                    lut_u64,
                    (i0 & 0xFFFF) as usize,
                    ((i0 >> 16) & 0xFFFF) as usize,
                );
                let w01 = load_iq1_i8x8x2(
                    lut_u64,
                    ((i0 >> 32) & 0xFFFF) as usize,
                    (i0 >> 48) as usize,
                );
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(dl_rows[0][si]), _mm512_mul_ps(w00, xv0), a0);
                a0 = _mm512_fmadd_ps(
                    _mm512_set1_ps(dl_rows[0][si + 1]),
                    _mm512_mul_ps(w01, xv1),
                    a0,
                );

                let i1 = idx_rows[1][sub];
                let w10 = load_iq1_i8x8x2(
                    lut_u64,
                    (i1 & 0xFFFF) as usize,
                    ((i1 >> 16) & 0xFFFF) as usize,
                );
                let w11 = load_iq1_i8x8x2(
                    lut_u64,
                    ((i1 >> 32) & 0xFFFF) as usize,
                    (i1 >> 48) as usize,
                );
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(dl_rows[1][si]), _mm512_mul_ps(w10, xv0), a1);
                a1 = _mm512_fmadd_ps(
                    _mm512_set1_ps(dl_rows[1][si + 1]),
                    _mm512_mul_ps(w11, xv1),
                    a1,
                );

                let i2 = idx_rows[2][sub];
                let w20 = load_iq1_i8x8x2(
                    lut_u64,
                    (i2 & 0xFFFF) as usize,
                    ((i2 >> 16) & 0xFFFF) as usize,
                );
                let w21 = load_iq1_i8x8x2(
                    lut_u64,
                    ((i2 >> 32) & 0xFFFF) as usize,
                    (i2 >> 48) as usize,
                );
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(dl_rows[2][si]), _mm512_mul_ps(w20, xv0), a2);
                a2 = _mm512_fmadd_ps(
                    _mm512_set1_ps(dl_rows[2][si + 1]),
                    _mm512_mul_ps(w21, xv1),
                    a2,
                );

                let i3 = idx_rows[3][sub];
                let w30 = load_iq1_i8x8x2(
                    lut_u64,
                    (i3 & 0xFFFF) as usize,
                    ((i3 >> 16) & 0xFFFF) as usize,
                );
                let w31 = load_iq1_i8x8x2(
                    lut_u64,
                    ((i3 >> 32) & 0xFFFF) as usize,
                    (i3 >> 48) as usize,
                );
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(dl_rows[3][si]), _mm512_mul_ps(w30, xv0), a3);
                a3 = _mm512_fmadd_ps(
                    _mm512_set1_ps(dl_rows[3][si + 1]),
                    _mm512_mul_ps(w31, xv1),
                    a3,
                );
                sub += 1;
            }

            let y_ptr = y_out.as_mut_ptr().add(lr);
            let sum4 = _mm_add_ps(hsum4_zmm_ps(a0, a1, a2, a3), _mm_loadu_ps(delta_corr.as_ptr()));
            _mm_storeu_ps(y_ptr, _mm_add_ps(_mm_loadu_ps(y_ptr), sum4));
            lr += 4;
        }

        for (lr, y_slot) in y_out.iter_mut().enumerate().take(valid_rows).skip(main_rows) {
            let d_bits = iq1m_row_d_bits(sc_base.add(lr * 8));
            let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_bits as i32)));
            let (dl_v, dl) =
                unpack_iq1m_16scales(sc_base.add(lr * 8), d, sc_dup_idx, sc_shift, scale_lut);
            let qh16 = _mm_loadu_si128(qh_base.add(lr * 16) as *const __m128i);
            let mask_odd = _mm_movepi8_mask(qh16);
            let mask_even = _mm_movepi8_mask(_mm_slli_epi16(qh16, 4));
            let se = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                xd_even_bits,
                mask_even,
                xd_even_bits,
                sign_bit_i32,
            ));
            let so = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                xd_odd_bits,
                mask_odd,
                xd_odd_bits,
                sign_bit_i32,
            ));
            let corr = hsum1_zmm_ps(_mm512_mul_ps(dl_v, _mm512_add_ps(se, so)));
            let idxs = precompute_iq1m_idxs(qs_base.add(lr * 32), qh16);

            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            for (sub, &iw) in idxs.iter().enumerate() {
                let xv0 = _mm512_loadu_ps(x_ptr.add(sub * 32));
                let xv1 = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                let si = sub * 2;
                let w0 = load_iq1_i8x8x2(
                    lut_u64,
                    (iw & 0xFFFF) as usize,
                    ((iw >> 16) & 0xFFFF) as usize,
                );
                let w1 = load_iq1_i8x8x2(
                    lut_u64,
                    ((iw >> 32) & 0xFFFF) as usize,
                    (iw >> 48) as usize,
                );
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(dl[si]), _mm512_mul_ps(w0, xv0), a0);
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(dl[si + 1]), _mm512_mul_ps(w1, xv1), a1);
            }
            *y_slot += hsum1_zmm_ps(_mm512_add_ps(a0, a1)) + corr;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemm_iq1m_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_ptrs: &[*mut f32; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let k_tiles = cols / 256;
    let tbytes = 1792usize;
    let sign_bit_i32 = _mm512_set1_epi32(i32::MIN);
    let lut_u64 = IQ1S_GRID_I8.0.as_ptr() as *const u64;
    let scale_lut = _mm512_load_ps(IQ1_SCALE_LUT.0.as_ptr());
    let sc_dup_idx = _mm512_load_si512(IQ1M_SC_DUP_IDX.0.as_ptr() as *const __m512i);
    let sc_shift = _mm512_load_si512(IQ1M_SC_SHIFT.0.as_ptr() as *const __m512i);
    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let main_rows = valid_rows & !1;
    let mut y_acc = [[0.0f32; 32]; M];
    let mut panel = AlignedXPanel256::<M> {
        data: [[[0.0f32; 16]; M]; 16],
    };

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let (xd_evens, xd_odds) = pack_x256_and_sum8_delta(x_ptrs, kt * 256, &mut panel);
        if kt + 1 < k_tiles {
            let next = tile.add(tbytes);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(768) as *const i8, _MM_HINT_T0);
        }

        let sc_base = tile;
        let qh_base = tile.add(256);
        let qs_base = tile.add(768);

        let mut lr = 0usize;
        while lr < main_rows {
            let db2 = (iq1m_row_d_bits(sc_base.add(lr * 8)) as u32)
                | ((iq1m_row_d_bits(sc_base.add((lr + 1) * 8)) as u32) << 16);
            let mut d2 = [0.0f32; 4];
            _mm_storeu_ps(d2.as_mut_ptr(), _mm_cvtph_ps(_mm_cvtsi32_si128(db2 as i32)));

            let (dl0_v, dl0) = unpack_iq1m_16scales(
                sc_base.add(lr * 8),
                d2[0],
                sc_dup_idx,
                sc_shift,
                scale_lut,
            );
            let (dl1_v, dl1) = unpack_iq1m_16scales(
                sc_base.add((lr + 1) * 8),
                d2[1],
                sc_dup_idx,
                sc_shift,
                scale_lut,
            );

            let qh0 = _mm_loadu_si128(qh_base.add(lr * 16) as *const __m128i);
            let qh1 = _mm_loadu_si128(qh_base.add((lr + 1) * 16) as *const __m128i);
            let mo0 = _mm_movepi8_mask(qh0);
            let me0 = _mm_movepi8_mask(_mm_slli_epi16(qh0, 4));
            let mo1 = _mm_movepi8_mask(qh1);
            let me1 = _mm_movepi8_mask(_mm_slli_epi16(qh1, 4));

            for t in 0..M {
                let eb = _mm512_castps_si512(xd_evens[t]);
                let ob = _mm512_castps_si512(xd_odds[t]);
                let se0 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(eb, me0, eb, sign_bit_i32));
                let so0 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(ob, mo0, ob, sign_bit_i32));
                let se1 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(eb, me1, eb, sign_bit_i32));
                let so1 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(ob, mo1, ob, sign_bit_i32));
                y_acc[t][lr] += hsum1_zmm_ps(_mm512_mul_ps(dl0_v, _mm512_add_ps(se0, so0)));
                y_acc[t][lr + 1] += hsum1_zmm_ps(_mm512_mul_ps(dl1_v, _mm512_add_ps(se1, so1)));
            }

            let idx0 = precompute_iq1m_idxs(qs_base.add(lr * 32), qh0);
            let idx1 = precompute_iq1m_idxs(qs_base.add((lr + 1) * 32), qh1);

            let mut acc0 = [_mm512_setzero_ps(); M];
            let mut acc1 = [_mm512_setzero_ps(); M];

            for sub in 0..8usize {
                let i0 = idx0[sub];
                let i1 = idx1[sub];
                let si = sub * 2;

                let w00 = _mm512_mul_ps(
                    _mm512_set1_ps(dl0[si]),
                    load_iq1_i8x8x2(
                        lut_u64,
                        (i0 & 0xFFFF) as usize,
                        ((i0 >> 16) & 0xFFFF) as usize,
                    ),
                );
                let w10 = _mm512_mul_ps(
                    _mm512_set1_ps(dl1[si]),
                    load_iq1_i8x8x2(
                        lut_u64,
                        (i1 & 0xFFFF) as usize,
                        ((i1 >> 16) & 0xFFFF) as usize,
                    ),
                );
                let x_slice0 = &panel.data[si];
                for t in 0..M {
                    let xv = _mm512_load_ps(x_slice0[t].as_ptr());
                    acc0[t] = _mm512_fmadd_ps(w00, xv, acc0[t]);
                    acc1[t] = _mm512_fmadd_ps(w10, xv, acc1[t]);
                }

                let w01 = _mm512_mul_ps(
                    _mm512_set1_ps(dl0[si + 1]),
                    load_iq1_i8x8x2(
                        lut_u64,
                        ((i0 >> 32) & 0xFFFF) as usize,
                        (i0 >> 48) as usize,
                    ),
                );
                let w11 = _mm512_mul_ps(
                    _mm512_set1_ps(dl1[si + 1]),
                    load_iq1_i8x8x2(
                        lut_u64,
                        ((i1 >> 32) & 0xFFFF) as usize,
                        (i1 >> 48) as usize,
                    ),
                );
                let x_slice1 = &panel.data[si + 1];
                for t in 0..M {
                    let xv = _mm512_load_ps(x_slice1[t].as_ptr());
                    acc0[t] = _mm512_fmadd_ps(w01, xv, acc0[t]);
                    acc1[t] = _mm512_fmadd_ps(w11, xv, acc1[t]);
                }
            }

            reduce_and_accum_m(&acc0, &mut y_acc, lr);
            reduce_and_accum_m(&acc1, &mut y_acc, lr + 1);
            lr += 2;
        }

        if main_rows < valid_rows {
            let lr = main_rows;
            let d_bits = iq1m_row_d_bits(sc_base.add(lr * 8));
            let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_bits as i32)));
            let (dl_v, dl) =
                unpack_iq1m_16scales(sc_base.add(lr * 8), d, sc_dup_idx, sc_shift, scale_lut);
            let qh = _mm_loadu_si128(qh_base.add(lr * 16) as *const __m128i);
            let mo = _mm_movepi8_mask(qh);
            let me = _mm_movepi8_mask(_mm_slli_epi16(qh, 4));
            for t in 0..M {
                let eb = _mm512_castps_si512(xd_evens[t]);
                let ob = _mm512_castps_si512(xd_odds[t]);
                let se = _mm512_castsi512_ps(_mm512_mask_xor_epi32(eb, me, eb, sign_bit_i32));
                let so = _mm512_castsi512_ps(_mm512_mask_xor_epi32(ob, mo, ob, sign_bit_i32));
                y_acc[t][lr] += hsum1_zmm_ps(_mm512_mul_ps(dl_v, _mm512_add_ps(se, so)));
            }
            let idxs = precompute_iq1m_idxs(qs_base.add(lr * 32), qh);
            let mut acc = [_mm512_setzero_ps(); M];
            for (sub, &iw) in idxs.iter().enumerate() {
                let si = sub * 2;
                let w0 = _mm512_mul_ps(
                    _mm512_set1_ps(dl[si]),
                    load_iq1_i8x8x2(
                        lut_u64,
                        (iw & 0xFFFF) as usize,
                        ((iw >> 16) & 0xFFFF) as usize,
                    ),
                );
                let w1 = _mm512_mul_ps(
                    _mm512_set1_ps(dl[si + 1]),
                    load_iq1_i8x8x2(
                        lut_u64,
                        ((iw >> 32) & 0xFFFF) as usize,
                        (iw >> 48) as usize,
                    ),
                );
                let x_slice0 = &panel.data[si];
                let x_slice1 = &panel.data[si + 1];
                for t in 0..M {
                    acc[t] = _mm512_fmadd_ps(w0, _mm512_load_ps(x_slice0[t].as_ptr()), acc[t]);
                    acc[t] = _mm512_fmadd_ps(w1, _mm512_load_ps(x_slice1[t].as_ptr()), acc[t]);
                }
            }
            reduce_and_accum_m(&acc, &mut y_acc, lr);
        }
    }
    store_y_acc(&y_acc, y_ptrs, valid_rows);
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




#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::{avx2_fallback, detect_cpu_features, repack_raw_gguf_to_tile128, QuantFormatCpuExt};

    const LOWBIT_QUANTS: [QuantFormat; 7] = [
        QuantFormat::IQ3S,
        QuantFormat::IQ3XXS,
        QuantFormat::IQ2XXS,
        QuantFormat::IQ2XS,
        QuantFormat::IQ2S,
        QuantFormat::IQ1S,
        QuantFormat::IQ1M,
    ];

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = bits & 0x007F_FFFF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }

    fn make_raw_lowbit_matrix(rows: usize, cols: usize, quant: QuantFormat, seed: u64) -> Vec<u8> {
        let bbytes = quant.raw_block_bytes();
        let nblocks = cols / 256;
        let mut raw = vec![0u8; rows * nblocks * bbytes];
        let mut st = seed ^ ((quant as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        for r in 0..rows {
            for b in 0..nblocks {
                let off = (r * nblocks + b) * bbytes;
                let blk = &mut raw[off..off + bbytes];
                for byte in blk.iter_mut() {
                    *byte = (xorshift64(&mut st) & 0xFF) as u8;
                }
                // Write valid finite normal FP16 super-scale so tests exercise full numeric range
                // without NaNs/Infs/subnormals.
                let s = (((xorshift64(&mut st) & 0xFF) as f32) / 255.0 - 0.5) * 0.04;
                let d_val = if s.abs() < 0.002 { 0.005 } else { s };
                let d16 = f32_to_f16_bits(d_val);
                match quant {
                    QuantFormat::IQ1M => {
                        // IQ1_M packs d across top nibbles of scales[0..8] (4 u16s at bytes 48..56)
                        for i in 0..4usize {
                            let lo = u16::from_le_bytes([blk[48 + i * 2], blk[48 + i * 2 + 1]]) & 0x0FFF;
                            let nib = (d16 >> (i * 4)) & 0x000F;
                            let w = lo | (nib << 12);
                            let le = w.to_le_bytes();
                            blk[48 + i * 2] = le[0];
                            blk[48 + i * 2 + 1] = le[1];
                        }
                    }
                    _ => {
                        let le = d16.to_le_bytes();
                        blk[0] = le[0];
                        blk[1] = le[1];
                    }
                }
            }
        }
        raw
    }

    fn make_x_vec(cols: usize, seed: u64) -> Vec<f32> {
        let mut st = seed;
        (0..cols)
            .map(|_| {
                let v = (xorshift64(&mut st) & 0xFFFF) as f32 / 32768.0 - 1.0;
                v * 0.75
            })
            .collect()
    }

    #[test]
    fn lowbit_lut_exactness_0_ulp() {
        let feat = detect_cpu_features();
        // Verify u8_quarter_to_f16 is 0-ULP exact for all 0..=255 via F16C when available.
        if feat.has_avx512_tile128() {
            unsafe {
                use std::arch::x86_64::*;
                for v in 0u16..=255 {
                    let h = u8_quarter_to_f16(v as u8);
                    let f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
                    assert_eq!(f.to_bits(), ((v as f32) * 0.25f32).to_bits());
                }
                for (i, &g) in IQ2S_GRID.iter().enumerate() {
                    let mut got = [0.0f32; 8];
                    let v = _mm256_cvtph_ps(_mm_load_si128(
                        IQ2S_GRID_F16.0[i].as_ptr() as *const __m128i
                    ));
                    _mm256_storeu_ps(got.as_mut_ptr(), v);
                    for (j, &val) in got.iter().enumerate() {
                        let exp = (((g >> (j * 8)) & 0xFF) as f32) * 0.25f32;
                        assert_eq!(val.to_bits(), exp.to_bits(), "IQ2S_GRID_F16 mismatch at [{i}][{j}]");
                    }
                }
            }
        }
        // Verify FP32 & i8 unpacked LUTs are 0-ULP exact vs canonical GGUF v3 tables.
        for (i, &g) in IQ3S_GRID.iter().enumerate() {
            for (j, &got) in IQ3S_GRID_F32.0[i].iter().enumerate() {
                assert_eq!(got.to_bits(), (((g >> (j * 8)) & 0xFF) as f32).to_bits());
            }
        }
        for (i, &g) in IQ3XXS_GRID.iter().enumerate() {
            for (j, &got) in IQ3XXS_GRID_F32.0[i].iter().enumerate() {
                let exp = (((g >> (j * 8)) & 0xFF) as f32) * 0.5f32;
                assert_eq!(got.to_bits(), exp.to_bits());
            }
        }
        for (i, &g) in IQ2XXS_GRID.iter().enumerate() {
            for (j, &got) in IQ2XXS_GRID_F32.0[i].iter().enumerate() {
                let exp = (((g >> (j * 8)) & 0xFF) as f32) * 0.25f32;
                assert_eq!(got.to_bits(), exp.to_bits());
            }
        }
        for (i, &g) in IQ2XS_GRID.iter().enumerate() {
            for (j, &got) in IQ2XS_GRID_F32.0[i].iter().enumerate() {
                let exp = (((g >> (j * 8)) & 0xFF) as f32) * 0.25f32;
                assert_eq!(got.to_bits(), exp.to_bits());
            }
        }
        for (i, &g) in IQ1S_GRID_GPU.iter().enumerate() {
            for j in 0..4 {
                assert_eq!(IQ1S_GRID_I8.0[i][j], (((g >> (j * 8)) & 0x0F) as i8) - 1);
                assert_eq!(IQ1S_GRID_I8.0[i][4 + j], (((g >> (j * 8 + 4)) & 0x0F) as i8) - 1);
            }
        }
    }

    #[test]
    fn lowbit_gemv_parity_all_7_quants_and_odd_rows() {
        let feat = detect_cpu_features();
        if !feat.has_avx512_tile128() {
            return;
        }
        for &cols in &[256usize, 512, 1024] {
            let x = make_x_vec(cols, 0xCAFE_BABE_1234_5678 ^ cols as u64);
            for &quant in &LOWBIT_QUANTS {
                let raw_full = make_raw_lowbit_matrix(32, cols, quant, 0xDEAD_BEEF_0001 ^ cols as u64);
                let row_bytes = (cols / 256) * quant.raw_block_bytes();
                let mut ref_y = [0.0f32; 32];
                for r in 0..32 {
                    ref_y[r] = avx2_fallback::dot_raw_row_scalar(
                        &raw_full[r * row_bytes..(r + 1) * row_bytes],
                        &x,
                        quant,
                    );
                    assert!(ref_y[r].is_finite());
                }
                let strip = repack_raw_gguf_to_tile128(&raw_full, 32, cols, quant);

                for &valid_rows in &[1usize, 2, 3, 4, 5, 7, 13, 31, 32] {
                    let mut got = vec![1234.5f32; valid_rows];
                    unsafe {
                        gemv_tile128_lowbit_avx512(&strip, &x, &mut got, cols, quant);
                    }
                    let max_err = got
                        .iter()
                        .zip(ref_y[..valid_rows].iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err <= 1e-4,
                        "{quant:?} M=1 cols={cols} valid_rows={valid_rows} max_err={max_err} > 1e-4"
                    );
                }
            }
        }
    }

    #[test]
    fn lowbit_vbmi_vs_novbmi_bit_parity() {
        let feat = detect_cpu_features();
        if !feat.has_avx512_tile128() || !feat.avx512vbmi {
            return;
        }
        let cols = 512usize;
        let x0 = make_x_vec(cols, 0x1111_2222_3333_4444);
        let x1 = make_x_vec(cols, 0x2222_3333_4444_5555);
        let x2 = make_x_vec(cols, 0x3333_4444_5555_6666);
        let x3 = make_x_vec(cols, 0x4444_5555_6666_7777);
        let x_ptrs4 = [x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr()];

        for &quant in &[QuantFormat::IQ3XXS, QuantFormat::IQ2XXS, QuantFormat::IQ2XS] {
            let raw = make_raw_lowbit_matrix(32, cols, quant, 0x7777_8888_9999_AAAA);
            let strip = repack_raw_gguf_to_tile128(&raw, 32, cols, quant);

            for &rows in &[1usize, 3, 5, 31, 32] {
                let mut y_vbmi = vec![0.0f32; rows];
                let mut y_novbmi = vec![0.0f32; rows];
                unsafe {
                    match quant {
                        QuantFormat::IQ3XXS => {
                            gemv_iq3xxs_tile128_vbmi(&strip, &x0, &mut y_vbmi, cols);
                            gemv_iq3xxs_tile128_novbmi(&strip, &x0, &mut y_novbmi, cols);
                        }
                        QuantFormat::IQ2XXS => {
                            gemv_iq2xxs_tile128_vbmi(&strip, &x0, &mut y_vbmi, cols);
                            gemv_iq2xxs_tile128_novbmi(&strip, &x0, &mut y_novbmi, cols);
                        }
                        QuantFormat::IQ2XS => {
                            gemv_iq2xs_tile128_vbmi(&strip, &x0, &mut y_vbmi, cols);
                            gemv_iq2xs_tile128_novbmi(&strip, &x0, &mut y_novbmi, cols);
                        }
                        _ => unreachable!(),
                    }
                }
                assert_eq!(y_vbmi, y_novbmi, "{quant:?} M=1 rows={rows} VBMI vs non-VBMI mismatch");

                let mut bv = vec![vec![0.0f32; rows]; 4];
                let mut bn = vec![vec![0.0f32; rows]; 4];
                let yp_v = [
                    bv[0].as_mut_ptr(),
                    bv[1].as_mut_ptr(),
                    bv[2].as_mut_ptr(),
                    bv[3].as_mut_ptr(),
                ];
                let yp_n = [
                    bn[0].as_mut_ptr(),
                    bn[1].as_mut_ptr(),
                    bn[2].as_mut_ptr(),
                    bn[3].as_mut_ptr(),
                ];
                unsafe {
                    match quant {
                        QuantFormat::IQ3XXS => {
                            gemm_iq3xxs_tile128_m_vbmi::<4>(&strip, &x_ptrs4, &yp_v, rows, cols);
                            gemm_iq3xxs_tile128_m_novbmi::<4>(&strip, &x_ptrs4, &yp_n, rows, cols);
                        }
                        QuantFormat::IQ2XXS => {
                            gemm_iq2xxs_tile128_m_vbmi::<4>(&strip, &x_ptrs4, &yp_v, rows, cols);
                            gemm_iq2xxs_tile128_m_novbmi::<4>(&strip, &x_ptrs4, &yp_n, rows, cols);
                        }
                        QuantFormat::IQ2XS => {
                            gemm_iq2xs_tile128_m_vbmi::<4>(&strip, &x_ptrs4, &yp_v, rows, cols);
                            gemm_iq2xs_tile128_m_novbmi::<4>(&strip, &x_ptrs4, &yp_n, rows, cols);
                        }
                        _ => unreachable!(),
                    }
                }
                assert_eq!(bv, bn, "{quant:?} M=4 rows={rows} VBMI vs non-VBMI mismatch");
            }
        }
    }

    #[test]
    fn lowbit_gemm_batched_m1_to_m11_parity() {
        let feat = detect_cpu_features();
        if !feat.has_avx512_tile128() {
            return;
        }
        let cols = 512usize;
        let max_m = 11usize;
        let xs: Vec<Vec<f32>> = (0..max_m)
            .map(|t| make_x_vec(cols, 0xABCD_0001_0000_0000 + (t as u64) * 9973))
            .collect();

        for &quant in &LOWBIT_QUANTS {
            let raw = make_raw_lowbit_matrix(32, cols, quant, 0x55AA_1234_5678_9ABC);
            let row_bytes = (cols / 256) * quant.raw_block_bytes();
            let strip = repack_raw_gguf_to_tile128(&raw, 32, cols, quant);

            let mut ref_all = vec![[0.0f32; 32]; max_m];
            for t in 0..max_m {
                for r in 0..32 {
                    ref_all[t][r] = avx2_fallback::dot_raw_row_scalar(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &xs[t],
                        quant,
                    );
                }
            }

            for &m in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 11] {
                for &valid_rows in &[1usize, 7, 31, 32] {
                    // 1. Slice-of-slices API (`gemm_tile128_lowbit_avx512`)
                    let x_refs: Vec<&[f32]> = xs[..m].iter().map(|v| v.as_slice()).collect();
                    let mut y_vecs: Vec<Vec<f32>> = vec![vec![-99.0f32; valid_rows]; m];
                    let mut y_refs: Vec<&mut [f32]> =
                        y_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
                    unsafe {
                        gemm_tile128_lowbit_avx512(&strip, &x_refs, &mut y_refs, cols, quant);
                    }
                    for t in 0..m {
                        let max_err = y_vecs[t]
                            .iter()
                            .zip(ref_all[t][..valid_rows].iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_err <= 1e-4,
                            "{quant:?} gemm slice M={m} t={t} rows={valid_rows} max_err={max_err} > 1e-4"
                        );
                    }

                    // 2. Flat strided API (`gemm_tile128_lowbit_batch_avx512`) with non-unit stride
                    let y_stride = 40usize;
                    let mut x_flat = Vec::with_capacity(m * cols);
                    for x_tok in xs.iter().take(m) {
                        x_flat.extend_from_slice(x_tok);
                    }
                    let mut y_flat = vec![-77.0f32; m * y_stride];
                    unsafe {
                        gemm_tile128_lowbit_batch_avx512(
                            &strip,
                            &x_flat,
                            &mut y_flat,
                            m,
                            valid_rows,
                            cols,
                            y_stride,
                            quant,
                        );
                    }
                    for t in 0..m {
                        let got = &y_flat[t * y_stride..t * y_stride + valid_rows];
                        let max_err = got
                            .iter()
                            .zip(ref_all[t][..valid_rows].iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_err <= 1e-4,
                            "{quant:?} gemm flat M={m} t={t} rows={valid_rows} max_err={max_err} > 1e-4"
                        );
                        // Ensure padding beyond valid_rows was not clobbered.
                        for pad in &y_flat[t * y_stride + valid_rows..(t + 1) * y_stride] {
                            assert_eq!(*pad, -77.0f32);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lowbit_edge_cases_zero_cols_and_empty() {
        let feat = detect_cpu_features();
        if !feat.has_avx512_tile128() {
            return;
        }
        for &quant in &LOWBIT_QUANTS {
            let mut y = vec![42.0f32; 7];
            unsafe {
                gemv_tile128_lowbit_avx512(&[], &[], &mut y, 0, quant);
            }
            assert_eq!(y, vec![0.0f32; 7]);

            let mut empty_y: Vec<f32> = Vec::new();
            unsafe {
                gemv_tile128_lowbit_avx512(&[], &[], &mut empty_y, 256, quant);
            }

            let x_empty: [&[f32]; 0] = [];
            let mut y_empty: [&mut [f32]; 0] = [];
            unsafe {
                gemm_tile128_lowbit_avx512(&[], &x_empty, &mut y_empty, 256, quant);
            }

            let mut y0 = vec![11.0f32; 5];
            let mut y1 = vec![22.0f32; 5];
            let x2: [&[f32]; 2] = [&[], &[]];
            let mut y2: [&mut [f32]; 2] = [&mut y0, &mut y1];
            unsafe {
                gemm_tile128_lowbit_avx512(&[], &x2, &mut y2, 0, quant);
            }
            assert_eq!(y0, vec![0.0f32; 5]);
            assert_eq!(y1, vec![0.0f32; 5]);
        }
    }
}
