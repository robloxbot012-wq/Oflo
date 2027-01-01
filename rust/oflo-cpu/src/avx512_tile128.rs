//! Hand-tuned AMD Zen 5 AVX-512 (`avx512f,avx512bw,avx512vl,f16c`) single-copy `OfloTile128`
//! GEMV (`M=1`) and multi-token batched GEMM (`M=2..8`) microkernels for `Q4_K`, `Q5_K`,
//! `Q6_K`, `IQ4_XS`, `IQ4_NL`, `Q8_0`, `MXFP4`, `FP8`, `BF16`, `F16`, and `F32`.
//!
//! **Zen 5 Memory-Bandwidth & Compute Architecture:**
//! - Walks each 32-row `OfloTile128` strip `kt`-outer, 4-row-blocked `lr`-inner so weights
//!   stream 100% sequentially from dual-channel DDR5 with tuned `_mm_prefetch(_MM_HINT_T0)`
//!   lookahead across tile headers and quant payloads.
//! - Isolates each per-quant microkernel (`#[inline(never)]`) with value-passed 1D ZMM
//!   accumulator registers so LLVM keeps 100% of accumulators in ZMM0..ZMM31 with zero
//!   ZMM stack spills.
//! - Uses 4-row ZMM register blocking with 4 independent row FMA chains (`a0..a3`) — each
//!   sub-block issues 12 independent FP ops (6 cycles > Zen 5's 4-cycle FMA latency), 2x
//!   `kt`-paired accumulation for 128-element tiles (`Q8_0`, `IQ4_NL`, `MXFP4`), and 4-way
//!   horizontal ZMM transposition (`hsum4_zmm_ps`).
//! - Uses native 512-bit Zen 5 dequantizers: `vpmovzxbd` + dual-pipe `vcvtdq2ps` for `Q4_K`,
//!   1-YMM `_mm256_test_epi8_mask` (`vptestmb`) + pipe-balanced `vpermps`/`vpaddd` for `Q5_K`,
//!   algebraic `-32` bias factoring for `Q6_K`, single-instruction `vpermps` FP32 register
//!   LUTs for `IQ4_XS`, `IQ4_NL`, and `MXFP4`, branchless 32-bit SWAR K4/K5 scale unpacking,
//!   branchless E8M0->FP32 conversion, and an 8-uop 0-ULP gather-free ALU FP8 E4M3FN decoder.
//! - Provides const-generic batched `M=2..8` GEMM fast paths (`gemm_tile128_strip_avx512` and
//!   `gemm_dense_strip_avx512`) that read and dequantize each weight superblock ONCE from DDR5
//!   across `M` tokens simultaneously, using per-tile 64B-aligned L1D-contiguous `x` panel
//!   packing (eliminating 4K-aliasing on power-of-2 `cols` and `x_ptrs` GPR spills) with
//!   `R=4` rows for `M=2..3` (8..12 ZMM accs) and `R=2` rows for `M=4..8` (8..16 ZMM accs).
//! - Accumulates in IEEE FP32 (matching scalar FP32 reference within `<= 1e-4`, typically `< 1e-5`).

#[cfg(target_arch = "x86_64")]
use crate::{QuantFormat, QuantFormatCpuExt, FP8_E4M3_TO_F32_LUT, OFLO_TILE_ROWS};

#[cfg(target_arch = "x86_64")]
const Q4_NIBBLE_LUT_F32: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
];

#[cfg(target_arch = "x86_64")]
const IQ4NL_KVALUES_F32: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

#[cfg(target_arch = "x86_64")]
const MXFP4_KVALUES_F32: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

/// 64-byte aligned L1D-resident activation panel for a 256-column tile across `M <= 8` tokens.
/// `data[k16][t]` holds `x[t][k16*16 .. k16*16+16]` contiguously across all `M` tokens.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct AlignedXPanel256<const M: usize> {
    data: std::mem::MaybeUninit<[[[f32; 16]; M]; 16]>,
}

#[cfg(target_arch = "x86_64")]
impl<const M: usize> AlignedXPanel256<M> {
    #[inline(always)]
    const fn uninit() -> Self {
        Self {
            data: std::mem::MaybeUninit::uninit(),
        }
    }

    #[inline(always)]
    unsafe fn k16_ptr(&self, k16: usize) -> *const f32 {
        (self.data.as_ptr() as *const f32).add(k16 * M * 16)
    }

    #[inline(always)]
    unsafe fn k16_token_mut_ptr(&mut self, k16: usize, t: usize) -> *mut f32 {
        (self.data.as_mut_ptr() as *mut f32).add((k16 * M + t) * 16)
    }
}

/// 64-byte aligned L1D-resident activation panel for a 128-column tile across `M <= 8` tokens.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct AlignedXPanel128<const M: usize> {
    data: std::mem::MaybeUninit<[[[f32; 16]; M]; 8]>,
}

#[cfg(target_arch = "x86_64")]
impl<const M: usize> AlignedXPanel128<M> {
    #[inline(always)]
    const fn uninit() -> Self {
        Self {
            data: std::mem::MaybeUninit::uninit(),
        }
    }

    #[inline(always)]
    unsafe fn k16_ptr(&self, k16: usize) -> *const f32 {
        (self.data.as_ptr() as *const f32).add(k16 * M * 16)
    }

    #[inline(always)]
    unsafe fn k16_token_mut_ptr(&mut self, k16: usize, t: usize) -> *mut f32 {
        (self.data.as_mut_ptr() as *mut f32).add((k16 * M + t) * 16)
    }
}

/// Pure AVX-512F upper-256-bit extraction (`vextractf64x4`, avoids `avx512dq` out-of-line call).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn extract_hi256_ps(v: std::arch::x86_64::__m512) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))
}

/// Pure AVX-512F 256-bit pair join (`vinsertf64x4`, avoids `avx512dq` out-of-line call).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn join_ymm_to_zmm_ps(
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

/// Hardware F16C batch conversion of 32 `u16` FP16 scales into `[f32; 32]` in 2 ZMM ops.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
#[inline]
unsafe fn load_f16x32_to_f32(ptr: *const u16) -> [f32; 32] {
    use std::arch::x86_64::*;
    let mut out = [0.0f32; 32];
    let lo = _mm512_cvtph_ps(_mm256_loadu_si256(ptr as *const __m256i));
    let hi = _mm512_cvtph_ps(_mm256_loadu_si256(ptr.add(16) as *const __m256i));
    _mm512_storeu_ps(out.as_mut_ptr(), lo);
    _mm512_storeu_ps(out.as_mut_ptr().add(16), hi);
    out
}

/// Hardware F16C batch conversion of 16 `u16` FP16 scales into `[f32; 16]` in 1 ZMM op.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
#[inline]
unsafe fn load_f16x16_to_f32(ptr: *const u16) -> [f32; 16] {
    use std::arch::x86_64::*;
    let mut out = [0.0f32; 16];
    let v = _mm512_cvtph_ps(_mm256_loadu_si256(ptr as *const __m256i));
    _mm512_storeu_ps(out.as_mut_ptr(), v);
    out
}

/// Hardware F16C single-lane conversion of 4 `u16` FP16 scales into `[f32; 4]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
#[inline]
unsafe fn load_f16x4_to_f32(ptr: *const u16) -> [f32; 4] {
    use std::arch::x86_64::*;
    let raw = _mm_loadl_epi64(ptr as *const __m128i);
    let f4 = _mm_cvtph_ps(raw);
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), f4);
    out
}

/// Branchless AVX-512 conversion of 16 OCP E8M0 exponents into half-scaled FP32 (`0.5 * 2^(e-127)`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn load_e8m0x16_to_f32_half(ptr: *const u8) -> [f32; 16] {
    use std::arch::x86_64::*;
    let ev = _mm512_cvtepu8_epi32(_mm_loadu_si128(ptr as *const __m128i));
    let normal_bits = _mm512_slli_epi32(_mm512_sub_epi32(ev, _mm512_set1_epi32(1)), 23);
    let lt2_mask = _mm512_cmplt_epu32_mask(ev, _mm512_set1_epi32(2));
    let sub_bits = _mm512_sllv_epi32(_mm512_set1_epi32(0x0020_0000), ev);
    let bits = _mm512_mask_mov_epi32(normal_bits, lt2_mask, sub_bits);
    let mut out = [0.0f32; 16];
    _mm512_storeu_ps(out.as_mut_ptr(), _mm512_castsi512_ps(bits));
    out
}

/// Branchless 4-way horizontal sum of four 512-bit FP32 ZMM registers -> `[sum0, sum1, sum2, sum3]`.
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

/// Branchless 4-way horizontal sum of four 256-bit FP32 YMM registers -> `[sum0, sum1, sum2, sum3]`.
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

/// Branchless horizontal sum of one 256-bit FP32 YMM register -> `f32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn hsum1_ymm_ps(y: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let x = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1));
    let shuf = _mm_movehdup_ps(x);
    let s1 = _mm_add_ps(x, shuf);
    let s2 = _mm_add_ss(s1, _mm_movehl_ps(s1, s1));
    _mm_cvtss_f32(s2)
}

/// Branchless 32-bit SWAR unpack of Q4_K/Q5_K 12-byte packed `(scales[8], mins[8])` into two YMM FP32 vectors.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn unpack_k4_scales_f32(
    sc_ptr: *const u8,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    let u0 = std::ptr::read_unaligned(sc_ptr as *const u32);
    let u1 = std::ptr::read_unaligned(sc_ptr.add(4) as *const u32);
    let u2 = std::ptr::read_unaligned(sc_ptr.add(8) as *const u32);

    let sc_lo = u0 & 0x3F3F_3F3F;
    let m_lo = u1 & 0x3F3F_3F3F;
    let sc_hi = (u2 & 0x0F0F_0F0F) | ((u0 >> 2) & 0x3030_3030);
    let m_hi = ((u2 >> 4) & 0x0F0F_0F0F) | ((u1 >> 2) & 0x3030_3030);

    let sc_u64 = (sc_lo as u64) | ((sc_hi as u64) << 32);
    let m_u64 = (m_lo as u64) | ((m_hi as u64) << 32);

    let sc_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(sc_u64 as i64)));
    let m_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(m_u64 as i64)));
    (sc_f, m_f)
}

/// Computes the 8 sub-block 32-element sums of `x[0..256]` into one YMM FP32 vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn compute_x_sum32_ymm(x_ptr: *const f32) -> std::arch::x86_64::__m256 {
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
    _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1)
}

/// Packs 256 activations for `M` tokens into `AlignedXPanel256` while simultaneously computing
/// each token's 8 sub-block 32-element sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn pack_x256_and_sum32<const M: usize>(
    x_ptrs: &[*const f32; M],
    k_off: usize,
    panel: &mut AlignedXPanel256<M>,
) -> [std::arch::x86_64::__m256; M] {
    use std::arch::x86_64::*;
    let mut x_sum = [_mm256_setzero_ps(); M];
    let mut t = 0usize;
    while t < M {
        let xp = (*x_ptrs.get_unchecked(t)).add(k_off);
        let mut s = [_mm512_setzero_ps(); 8];
        for (sub, s_slot) in s.iter_mut().enumerate() {
            let v0 = _mm512_loadu_ps(xp.add(sub * 32));
            let v1 = _mm512_loadu_ps(xp.add(sub * 32 + 16));
            _mm512_store_ps(panel.k16_token_mut_ptr(sub * 2, t), v0);
            _mm512_store_ps(panel.k16_token_mut_ptr(sub * 2 + 1, t), v1);
            *s_slot = _mm512_add_ps(v0, v1);
        }
        let lo = hsum4_zmm_ps(s[0], s[1], s[2], s[3]);
        let hi = hsum4_zmm_ps(s[4], s[5], s[6], s[7]);
        *x_sum.get_unchecked_mut(t) = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
        t += 1;
    }
    x_sum
}

/// Packs 256 activations for `M` tokens into `AlignedXPanel256` while simultaneously computing
/// `-32.0 * sum(x[j*16..+16])` for Q6_K bias factoring.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn pack_x256_and_sum16_neg32<const M: usize>(
    x_ptrs: &[*const f32; M],
    k_off: usize,
    panel: &mut AlignedXPanel256<M>,
) -> [std::arch::x86_64::__m512; M] {
    use std::arch::x86_64::*;
    let neg32 = _mm512_set1_ps(-32.0f32);
    let mut out = [_mm512_setzero_ps(); M];
    let mut t = 0usize;
    while t < M {
        let xp = (*x_ptrs.get_unchecked(t)).add(k_off);
        let mut q = [_mm_setzero_ps(); 4];
        for (blk, q_slot) in q.iter_mut().enumerate() {
            let base = blk * 4;
            let v0 = _mm512_loadu_ps(xp.add(base * 16));
            let v1 = _mm512_loadu_ps(xp.add((base + 1) * 16));
            let v2 = _mm512_loadu_ps(xp.add((base + 2) * 16));
            let v3 = _mm512_loadu_ps(xp.add((base + 3) * 16));
            _mm512_store_ps(panel.k16_token_mut_ptr(base, t), v0);
            _mm512_store_ps(panel.k16_token_mut_ptr(base + 1, t), v1);
            _mm512_store_ps(panel.k16_token_mut_ptr(base + 2, t), v2);
            _mm512_store_ps(panel.k16_token_mut_ptr(base + 3, t), v3);
            *q_slot = hsum4_zmm_ps(v0, v1, v2, v3);
        }
        let y_lo = _mm256_insertf128_ps(_mm256_castps128_ps256(q[0]), q[1], 1);
        let y_hi = _mm256_insertf128_ps(_mm256_castps128_ps256(q[2]), q[3], 1);
        let full = join_ymm_to_zmm_ps(y_lo, y_hi);
        *out.get_unchecked_mut(t) = _mm512_mul_ps(full, neg32);
        t += 1;
    }
    out
}

/// Packs 256 activations for `M` tokens into `AlignedXPanel256`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn pack_x256<const M: usize>(
    x_ptrs: &[*const f32; M],
    k_off: usize,
    panel: &mut AlignedXPanel256<M>,
) {
    use std::arch::x86_64::*;
    let mut t = 0usize;
    while t < M {
        let xp = (*x_ptrs.get_unchecked(t)).add(k_off);
        let mut k16 = 0usize;
        while k16 < 16 {
            let v = _mm512_loadu_ps(xp.add(k16 * 16));
            _mm512_store_ps(panel.k16_token_mut_ptr(k16, t), v);
            k16 += 1;
        }
        t += 1;
    }
}

/// Packs 128 activations for `M` tokens into `AlignedXPanel128`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn pack_x128<const M: usize>(
    x_ptrs: &[*const f32; M],
    k_off: usize,
    panel: &mut AlignedXPanel128<M>,
) {
    use std::arch::x86_64::*;
    let mut t = 0usize;
    while t < M {
        let xp = (*x_ptrs.get_unchecked(t)).add(k_off);
        let mut k16 = 0usize;
        while k16 < 8 {
            let v = _mm512_loadu_ps(xp.add(k16 * 16));
            _mm512_store_ps(panel.k16_token_mut_ptr(k16, t), v);
            k16 += 1;
        }
        t += 1;
    }
}

/// Computes `-32.0 * sum(x[j*16..(j+1)*16])` for all 16 sub-blocks of `x[0..256]` into one ZMM.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn compute_x_sum16_neg32_zmm(x_ptr: *const f32) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let q0 = hsum4_zmm_ps(
        _mm512_loadu_ps(x_ptr),
        _mm512_loadu_ps(x_ptr.add(16)),
        _mm512_loadu_ps(x_ptr.add(32)),
        _mm512_loadu_ps(x_ptr.add(48)),
    );
    let q1 = hsum4_zmm_ps(
        _mm512_loadu_ps(x_ptr.add(64)),
        _mm512_loadu_ps(x_ptr.add(80)),
        _mm512_loadu_ps(x_ptr.add(96)),
        _mm512_loadu_ps(x_ptr.add(112)),
    );
    let q2 = hsum4_zmm_ps(
        _mm512_loadu_ps(x_ptr.add(128)),
        _mm512_loadu_ps(x_ptr.add(144)),
        _mm512_loadu_ps(x_ptr.add(160)),
        _mm512_loadu_ps(x_ptr.add(176)),
    );
    let q3 = hsum4_zmm_ps(
        _mm512_loadu_ps(x_ptr.add(192)),
        _mm512_loadu_ps(x_ptr.add(208)),
        _mm512_loadu_ps(x_ptr.add(224)),
        _mm512_loadu_ps(x_ptr.add(240)),
    );
    let y_lo = _mm256_insertf128_ps(_mm256_castps128_ps256(q0), q1, 1);
    let y_hi = _mm256_insertf128_ps(_mm256_castps128_ps256(q2), q3, 1);
    let full = join_ymm_to_zmm_ps(y_lo, y_hi);
    _mm512_mul_ps(full, _mm512_set1_ps(-32.0f32))
}

/// Branchless SIMD unpack of IQ4_XS 8 sub-block scales (`d * (ls - 32)`) into `[f32; 8]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn unpack_iq4xs_scales(d: f32, sh: u16, sl_ptr: *const u8) -> [f32; 8] {
    use std::arch::x86_64::*;
    let sl32 = std::ptr::read_unaligned(sl_ptr as *const u32) as i32;
    let shift_sl = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let shift_sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let sl_v = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_set1_epi32(sl32), shift_sl),
        _mm256_set1_epi32(0x0F),
    );
    let sh_v = _mm256_slli_epi32(
        _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_set1_epi32(sh as i32), shift_sh),
            _mm256_set1_epi32(0x03),
        ),
        4,
    );
    let ls_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(
        _mm256_or_si256(sl_v, sh_v),
        _mm256_set1_epi32(32),
    ));
    let dl = _mm256_mul_ps(_mm256_set1_ps(d), ls_f);
    let mut out = [0.0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), dl);
    out
}

/// 8-uop gather-free 0-ULP AVX-512 ALU decoder for 16 OCP FP8 E4M3FN bytes -> `__m512`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn decode_fp8_e4m3x16_avx512(bytes16: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let raw_sx = _mm512_cvtepi8_epi32(bytes16);
    let abs_code = _mm512_and_epi32(raw_sx, _mm512_set1_epi32(0x7F));
    let norm_mag = _mm512_castsi512_ps(_mm512_add_epi32(
        _mm512_slli_epi32(abs_code, 20),
        _mm512_set1_epi32(120 << 23),
    ));
    let sub_mask = _mm512_cmplt_epu32_mask(abs_code, _mm512_set1_epi32(8));
    let mag = _mm512_mask_fmadd_ps(
        norm_mag,
        sub_mask,
        _mm512_set1_ps(2.0f32),
        _mm512_set1_ps(-1.0f32 / 64.0f32),
    );
    let mut bits = _mm512_ternarylogic_epi32(
        _mm512_castps_si512(mag),
        raw_sx,
        _mm512_set1_epi32(i32::MIN),
        0xF8,
    );
    let nan_mask = _mm512_cmpeq_epi32_mask(abs_code, _mm512_set1_epi32(0x7F));
    if nan_mask != 0 {
        let nan_bits = _mm512_ternarylogic_epi32(
            _mm512_set1_epi32(0x7FC0_0000),
            raw_sx,
            _mm512_set1_epi32(i32::MIN),
            0xF8,
        );
        bits = _mm512_mask_mov_epi32(bits, nan_mask, nan_bits);
    }
    _mm512_castsi512_ps(bits)
}

/// Fused 4-row x `M`-token outer-product FMA step from 64B-aligned L1D activation panel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn fma4_panel<const M: usize>(
    a0: &mut [std::arch::x86_64::__m512; M],
    a1: &mut [std::arch::x86_64::__m512; M],
    a2: &mut [std::arch::x86_64::__m512; M],
    a3: &mut [std::arch::x86_64::__m512; M],
    w0: std::arch::x86_64::__m512,
    w1: std::arch::x86_64::__m512,
    w2: std::arch::x86_64::__m512,
    w3: std::arch::x86_64::__m512,
    xp: *const f32,
) {
    use std::arch::x86_64::*;
    let mut t = 0usize;
    while t < M {
        let xv = _mm512_load_ps(xp.add(t * 16));
        *a0.get_unchecked_mut(t) = _mm512_fmadd_ps(w0, xv, *a0.get_unchecked(t));
        *a1.get_unchecked_mut(t) = _mm512_fmadd_ps(w1, xv, *a1.get_unchecked(t));
        *a2.get_unchecked_mut(t) = _mm512_fmadd_ps(w2, xv, *a2.get_unchecked(t));
        *a3.get_unchecked_mut(t) = _mm512_fmadd_ps(w3, xv, *a3.get_unchecked(t));
        t += 1;
    }
}

/// Fused 2-row x `M`-token outer-product FMA step from 64B-aligned L1D activation panel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fma2_panel<const M: usize>(
    a0: &mut [std::arch::x86_64::__m512; M],
    a1: &mut [std::arch::x86_64::__m512; M],
    w0: std::arch::x86_64::__m512,
    w1: std::arch::x86_64::__m512,
    xp: *const f32,
) {
    use std::arch::x86_64::*;
    let mut t = 0usize;
    while t < M {
        let xv = _mm512_load_ps(xp.add(t * 16));
        *a0.get_unchecked_mut(t) = _mm512_fmadd_ps(w0, xv, *a0.get_unchecked(t));
        *a1.get_unchecked_mut(t) = _mm512_fmadd_ps(w1, xv, *a1.get_unchecked(t));
        t += 1;
    }
}

/// Fused 1-row x `M`-token FMA step from 64B-aligned L1D activation panel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fma1_panel<const M: usize>(
    a0: &mut [std::arch::x86_64::__m512; M],
    w0: std::arch::x86_64::__m512,
    xp: *const f32,
) {
    use std::arch::x86_64::*;
    let mut t = 0usize;
    while t < M {
        *a0.get_unchecked_mut(t) =
            _mm512_fmadd_ps(w0, _mm512_load_ps(xp.add(t * 16)), *a0.get_unchecked(t));
        t += 1;
    }
}

/// Subtracts `dmin * dot(m_f, x_sum[t])` across all `M` tokens using 4-way SIMD `hsum4_ymm_ps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn sub_min_corr_m<const M: usize>(
    dmin: f32,
    m_f: std::arch::x86_64::__m256,
    x_sum: &[std::arch::x86_64::__m256; M],
    y_acc: &mut [[f32; 32]; M],
    row: usize,
) {
    use std::arch::x86_64::*;
    if M >= 4 {
        let dv = _mm_set1_ps(dmin);
        let mut s0 = [0.0f32; 4];
        _mm_storeu_ps(
            s0.as_mut_ptr(),
            _mm_mul_ps(
                dv,
                hsum4_ymm_ps(
                    _mm256_mul_ps(m_f, *x_sum.get_unchecked(0)),
                    _mm256_mul_ps(m_f, *x_sum.get_unchecked(1)),
                    _mm256_mul_ps(m_f, *x_sum.get_unchecked(2)),
                    _mm256_mul_ps(m_f, *x_sum.get_unchecked(3)),
                ),
            ),
        );
        *y_acc.get_unchecked_mut(0).get_unchecked_mut(row) -= s0[0];
        *y_acc.get_unchecked_mut(1).get_unchecked_mut(row) -= s0[1];
        *y_acc.get_unchecked_mut(2).get_unchecked_mut(row) -= s0[2];
        *y_acc.get_unchecked_mut(3).get_unchecked_mut(row) -= s0[3];
        if M == 8 {
            let mut s1 = [0.0f32; 4];
            _mm_storeu_ps(
                s1.as_mut_ptr(),
                _mm_mul_ps(
                    dv,
                    hsum4_ymm_ps(
                        _mm256_mul_ps(m_f, *x_sum.get_unchecked(4)),
                        _mm256_mul_ps(m_f, *x_sum.get_unchecked(5)),
                        _mm256_mul_ps(m_f, *x_sum.get_unchecked(6)),
                        _mm256_mul_ps(m_f, *x_sum.get_unchecked(7)),
                    ),
                ),
            );
            *y_acc.get_unchecked_mut(4).get_unchecked_mut(row) -= s1[0];
            *y_acc.get_unchecked_mut(5).get_unchecked_mut(row) -= s1[1];
            *y_acc.get_unchecked_mut(6).get_unchecked_mut(row) -= s1[2];
            *y_acc.get_unchecked_mut(7).get_unchecked_mut(row) -= s1[3];
        } else {
            let mut t = 4usize;
            while t < M {
                *y_acc.get_unchecked_mut(t).get_unchecked_mut(row) -=
                    dmin * hsum1_ymm_ps(_mm256_mul_ps(m_f, *x_sum.get_unchecked(t)));
                t += 1;
            }
        }
    } else {
        let mut t = 0usize;
        while t < M {
            *y_acc.get_unchecked_mut(t).get_unchecked_mut(row) -=
                dmin * hsum1_ymm_ps(_mm256_mul_ps(m_f, *x_sum.get_unchecked(t)));
            t += 1;
        }
    }
}

/// Reduces `M` ZMM accumulators (passed by value -> 100% SROA in ZMMs) and adds into `y_acc[t][row]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn reduce_and_accum_m<const M: usize>(
    acc: [std::arch::x86_64::__m512; M],
    y_acc: &mut [[f32; 32]; M],
    row: usize,
) {
    use std::arch::x86_64::*;
    if M >= 4 {
        let mut s0 = [0.0f32; 4];
        _mm_storeu_ps(
            s0.as_mut_ptr(),
            hsum4_zmm_ps(
                *acc.get_unchecked(0),
                *acc.get_unchecked(1),
                *acc.get_unchecked(2),
                *acc.get_unchecked(3),
            ),
        );
        *y_acc.get_unchecked_mut(0).get_unchecked_mut(row) += s0[0];
        *y_acc.get_unchecked_mut(1).get_unchecked_mut(row) += s0[1];
        *y_acc.get_unchecked_mut(2).get_unchecked_mut(row) += s0[2];
        *y_acc.get_unchecked_mut(3).get_unchecked_mut(row) += s0[3];
        if M == 8 {
            let mut s1 = [0.0f32; 4];
            _mm_storeu_ps(
                s1.as_mut_ptr(),
                hsum4_zmm_ps(
                    *acc.get_unchecked(4),
                    *acc.get_unchecked(5),
                    *acc.get_unchecked(6),
                    *acc.get_unchecked(7),
                ),
            );
            *y_acc.get_unchecked_mut(4).get_unchecked_mut(row) += s1[0];
            *y_acc.get_unchecked_mut(5).get_unchecked_mut(row) += s1[1];
            *y_acc.get_unchecked_mut(6).get_unchecked_mut(row) += s1[2];
            *y_acc.get_unchecked_mut(7).get_unchecked_mut(row) += s1[3];
        } else {
            let mut t = 4;
            while t < M {
                *y_acc.get_unchecked_mut(t).get_unchecked_mut(row) +=
                    _mm512_reduce_add_ps(*acc.get_unchecked(t));
                t += 1;
            }
        }
    } else {
        let mut t = 0;
        while t < M {
            *y_acc.get_unchecked_mut(t).get_unchecked_mut(row) +=
                _mm512_reduce_add_ps(*acc.get_unchecked(t));
            t += 1;
        }
    }
}

/// Reduces `M` ZMM accumulators (passed by value), scales by `scale`, and adds into `y_acc[t][row]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn reduce_scaled_accum_m<const M: usize>(
    acc: [std::arch::x86_64::__m512; M],
    scale: f32,
    y_acc: &mut [[f32; 32]; M],
    row: usize,
) {
    use std::arch::x86_64::*;
    if M >= 4 {
        let sv = _mm_set1_ps(scale);
        let mut s0 = [0.0f32; 4];
        _mm_storeu_ps(
            s0.as_mut_ptr(),
            _mm_mul_ps(
                sv,
                hsum4_zmm_ps(
                    *acc.get_unchecked(0),
                    *acc.get_unchecked(1),
                    *acc.get_unchecked(2),
                    *acc.get_unchecked(3),
                ),
            ),
        );
        *y_acc.get_unchecked_mut(0).get_unchecked_mut(row) += s0[0];
        *y_acc.get_unchecked_mut(1).get_unchecked_mut(row) += s0[1];
        *y_acc.get_unchecked_mut(2).get_unchecked_mut(row) += s0[2];
        *y_acc.get_unchecked_mut(3).get_unchecked_mut(row) += s0[3];
        if M == 8 {
            let mut s1 = [0.0f32; 4];
            _mm_storeu_ps(
                s1.as_mut_ptr(),
                _mm_mul_ps(
                    sv,
                    hsum4_zmm_ps(
                        *acc.get_unchecked(4),
                        *acc.get_unchecked(5),
                        *acc.get_unchecked(6),
                        *acc.get_unchecked(7),
                    ),
                ),
            );
            *y_acc.get_unchecked_mut(4).get_unchecked_mut(row) += s1[0];
            *y_acc.get_unchecked_mut(5).get_unchecked_mut(row) += s1[1];
            *y_acc.get_unchecked_mut(6).get_unchecked_mut(row) += s1[2];
            *y_acc.get_unchecked_mut(7).get_unchecked_mut(row) += s1[3];
        } else {
            let mut t = 4;
            while t < M {
                *y_acc.get_unchecked_mut(t).get_unchecked_mut(row) +=
                    scale * _mm512_reduce_add_ps(*acc.get_unchecked(t));
                t += 1;
            }
        }
    } else {
        let mut t = 0;
        while t < M {
            *y_acc.get_unchecked_mut(t).get_unchecked_mut(row) +=
                scale * _mm512_reduce_add_ps(*acc.get_unchecked(t));
            t += 1;
        }
    }
}

/// Dispatches Zen 5 AVX-512 GEMV (`M=1`) over one 32-row `OfloTile128` strip (`[valid_rows, cols]`).
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via [`crate::detect_cpu_features`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
pub unsafe fn gemv_tile128_strip_avx512(
    tile_strip: &[u8],
    x: &[f32],
    y_out: &mut [f32],
    cols: usize,
    quant: QuantFormat,
) {
    let valid_rows = y_out.len().min(OFLO_TILE_ROWS);
    if valid_rows == 0 || cols == 0 {
        return;
    }
    match quant {
        QuantFormat::Q4K => gemv_q4k_tile128_avx512(tile_strip, x, &mut y_out[..valid_rows], cols),
        QuantFormat::Q5K => gemv_q5k_tile128_avx512(tile_strip, x, &mut y_out[..valid_rows], cols),
        QuantFormat::Q6K => gemv_q6k_tile128_avx512(tile_strip, x, &mut y_out[..valid_rows], cols),
        QuantFormat::IQ4XS => {
            gemv_iq4xs_tile128_avx512(tile_strip, x, &mut y_out[..valid_rows], cols)
        }
        QuantFormat::IQ4NL => {
            gemv_iq4nl_tile128_avx512(tile_strip, x, &mut y_out[..valid_rows], cols)
        }
        QuantFormat::Q8_0 => {
            gemv_q8_0_tile128_avx512(tile_strip, x, &mut y_out[..valid_rows], cols)
        }
        QuantFormat::MXFP4 => {
            gemv_mxfp4_tile128_avx512(tile_strip, x, &mut y_out[..valid_rows], cols)
        }
        QuantFormat::NVFP4 => {
            gemv_nvfp4_tile128_avx512(tile_strip, x, &mut y_out[..valid_rows], cols)
        }
        _ => unreachable!("quant {quant:?} handled by avx512_lowbit or dense path"),
    }
}

/// Dispatches Zen 5 AVX-512 multi-token batched GEMM (`M >= 1`, specialized fast paths for `M=2..8`)
/// over one 32-row `OfloTile128` strip, reading and dequantizing every weight superblock ONCE
/// from DDR5 across all `M` tokens simultaneously.
///
/// Each `x_batch[t]` must have length `>= cols`, and each `y_batch[t]` must have equal length
/// `valid_rows <= 32` (`y_batch.len() == x_batch.len()`).
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via [`crate::detect_cpu_features`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
pub unsafe fn gemm_tile128_strip_avx512(
    tile_strip: &[u8],
    x_batch: &[&[f32]],
    y_batch: &mut [&mut [f32]],
    cols: usize,
    quant: QuantFormat,
) {
    let m = x_batch.len();
    debug_assert_eq!(y_batch.len(), m);
    if m == 0 || cols == 0 {
        return;
    }
    if m == 1 {
        gemv_tile128_strip_avx512(tile_strip, x_batch[0], y_batch[0], cols, quant);
        return;
    }

    let mut offset = 0usize;
    while offset < m {
        let chunk = (m - offset).min(8);
        let xb = &x_batch[offset..offset + chunk];
        let yb = &mut y_batch[offset..offset + chunk];
        match chunk {
            1 => gemv_tile128_strip_avx512(tile_strip, xb[0], yb[0], cols, quant),
            2 => gemm_tile128_dispatch_m::<2>(tile_strip, xb, yb, cols, quant),
            3 => gemm_tile128_dispatch_m::<3>(tile_strip, xb, yb, cols, quant),
            4 => gemm_tile128_dispatch_m::<4>(tile_strip, xb, yb, cols, quant),
            5 => gemm_tile128_dispatch_m::<5>(tile_strip, xb, yb, cols, quant),
            6 => gemm_tile128_dispatch_m::<6>(tile_strip, xb, yb, cols, quant),
            7 => gemm_tile128_dispatch_m::<7>(tile_strip, xb, yb, cols, quant),
            8 => gemm_tile128_dispatch_m::<8>(tile_strip, xb, yb, cols, quant),
            _ => unreachable!(),
        }
        offset += chunk;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemm_tile128_dispatch_m<const M: usize>(
    tile_strip: &[u8],
    x_batch: &[&[f32]],
    y_batch: &mut [&mut [f32]],
    cols: usize,
    quant: QuantFormat,
) {
    let valid_rows = y_batch[0].len().min(OFLO_TILE_ROWS);
    if valid_rows == 0 {
        return;
    }
    let mut x_ptrs = [std::ptr::null::<f32>(); M];
    let mut t = 0usize;
    while t < M {
        debug_assert!(x_batch[t].len() >= cols);
        debug_assert!(y_batch[t].len() >= valid_rows);
        x_ptrs[t] = x_batch[t].as_ptr();
        t += 1;
    }

    let mut y_acc = [[0.0f32; 32]; M];
    match quant {
        QuantFormat::Q4K => gemm_q4k_tile128_m::<M>(tile_strip, &x_ptrs, &mut y_acc, valid_rows, cols),
        QuantFormat::Q5K => gemm_q5k_tile128_m::<M>(tile_strip, &x_ptrs, &mut y_acc, valid_rows, cols),
        QuantFormat::Q6K => gemm_q6k_tile128_m::<M>(tile_strip, &x_ptrs, &mut y_acc, valid_rows, cols),
        QuantFormat::IQ4XS => {
            gemm_iq4xs_tile128_m::<M>(tile_strip, &x_ptrs, &mut y_acc, valid_rows, cols)
        }
        QuantFormat::IQ4NL => {
            gemm_iq4nl_tile128_m::<M>(tile_strip, &x_ptrs, &mut y_acc, valid_rows, cols)
        }
        QuantFormat::Q8_0 => {
            gemm_q8_0_tile128_m::<M>(tile_strip, &x_ptrs, &mut y_acc, valid_rows, cols)
        }
        QuantFormat::MXFP4 => {
            gemm_mxfp4_tile128_m::<M>(tile_strip, &x_ptrs, &mut y_acc, valid_rows, cols)
        }
        QuantFormat::NVFP4 => {
            gemm_nvfp4_tile128_m::<M>(tile_strip, &x_ptrs, &mut y_acc, valid_rows, cols)
        }
        _ => unreachable!("quant {quant:?} handled by avx512_lowbit or dense path"),
    }

    let mut t = 0usize;
    while t < M {
        y_batch[t][..valid_rows].copy_from_slice(&y_acc[t][..valid_rows]);
        t += 1;
    }
}

// ============================================================================
// Q4_K — 4-Row Zero-Spill GEMV + L1D x-Packed Zero-Spill M=2..8 Batched GEMM
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_q4k_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    let mut y_acc = [0.0f32; 32];
    let k_tiles = cols / 256;
    let tbytes = 4608usize;
    let mask_0f = _mm512_set1_epi32(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(512) as *const i8, _MM_HINT_T0);
        }

        let x_sum_v = compute_x_sum32_ymm(x_ptr);
        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let dmin_arr = load_f16x32_to_f32(tile.add(64) as *const u16);
        let scales_base = tile.add(128);
        let qs_base = tile.add(512);

        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            if lr + 8 < valid_rows {
                let pf = qs_base.add((lr + 8) * 128);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(192) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(320) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(384) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(448) as *const i8, _MM_HINT_T0);
            } else if kt + 1 < k_tiles {
                let nt = tile.add(tbytes);
                let wrap_lr = (lr + 8).saturating_sub(OFLO_TILE_ROWS);
                if wrap_lr == 0 {
                    _mm_prefetch(nt as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(128) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(192) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(256) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(320) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(384) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(448) as *const i8, _MM_HINT_T0);
                }
                let pf = nt.add(512 + wrap_lr * 128);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(192) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(320) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(384) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(448) as *const i8, _MM_HINT_T0);
            }

            let (sc0, m0) = unpack_k4_scales_f32(scales_base.add(lr * 12));
            let (sc1, m1) = unpack_k4_scales_f32(scales_base.add((lr + 1) * 12));
            let (sc2, m2) = unpack_k4_scales_f32(scales_base.add((lr + 2) * 12));
            let (sc3, m3) = unpack_k4_scales_f32(scales_base.add((lr + 3) * 12));

            let mut dl = [[0.0f32; 8]; 4];
            _mm256_storeu_ps(dl[0].as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr]), sc0));
            _mm256_storeu_ps(dl[1].as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr + 1]), sc1));
            _mm256_storeu_ps(dl[2].as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr + 2]), sc2));
            _mm256_storeu_ps(dl[3].as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr + 3]), sc3));

            let min_dots = hsum4_ymm_ps(
                _mm256_mul_ps(m0, x_sum_v),
                _mm256_mul_ps(m1, x_sum_v),
                _mm256_mul_ps(m2, x_sum_v),
                _mm256_mul_ps(m3, x_sum_v),
            );
            let min_corr4 = _mm_mul_ps(_mm_loadu_ps(dmin_arr.as_ptr().add(lr)), min_dots);

            let q0 = qs_base.add(lr * 128);
            let q1 = qs_base.add((lr + 1) * 128);
            let q2 = qs_base.add((lr + 2) * 128);
            let q3 = qs_base.add((lr + 3) * 128);

            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();

            for g in 0..4usize {
                let x0 = _mm512_loadu_ps(x_ptr.add(g * 64));
                let x1 = _mm512_loadu_ps(x_ptr.add(g * 64 + 16));
                let x2 = _mm512_loadu_ps(x_ptr.add(g * 64 + 32));
                let x3 = _mm512_loadu_ps(x_ptr.add(g * 64 + 48));
                let qoff = g * 32;
                let s0 = g * 2;
                let s1 = s0 + 1;

                macro_rules! q4k_row {
                    ($qp:ident, $row_idx:expr, $acc:ident) => {
                        let raw_a = _mm512_cvtepu8_epi32(_mm_loadu_si128($qp.add(qoff) as *const __m128i));
                        let raw_b = _mm512_cvtepu8_epi32(_mm_loadu_si128($qp.add(qoff + 16) as *const __m128i));
                        let lo_a = _mm512_cvtepi32_ps(_mm512_and_epi32(raw_a, mask_0f));
                        let lo_b = _mm512_cvtepi32_ps(_mm512_and_epi32(raw_b, mask_0f));
                        let p0 = _mm512_fmadd_ps(lo_a, x0, _mm512_mul_ps(lo_b, x1));
                        $acc = _mm512_fmadd_ps(_mm512_set1_ps(dl[$row_idx][s0]), p0, $acc);

                        let hi_a = _mm512_cvtepi32_ps(_mm512_srli_epi32(raw_a, 4));
                        let hi_b = _mm512_cvtepi32_ps(_mm512_srli_epi32(raw_b, 4));
                        let p1 = _mm512_fmadd_ps(hi_a, x2, _mm512_mul_ps(hi_b, x3));
                        $acc = _mm512_fmadd_ps(_mm512_set1_ps(dl[$row_idx][s1]), p1, $acc);
                    };
                }

                q4k_row!(q0, 0, a0);
                q4k_row!(q1, 1, a1);
                q4k_row!(q2, 2, a2);
                q4k_row!(q3, 3, a3);
            }

            let sums4 = hsum4_zmm_ps(a0, a1, a2, a3);
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_add_ps(cur, _mm_sub_ps(sums4, min_corr4)));
            lr += 4;
        }

        while lr < valid_rows {
            let (sc_f, m_f) = unpack_k4_scales_f32(scales_base.add(lr * 12));
            let mut dl = [0.0f32; 8];
            _mm256_storeu_ps(dl.as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr]), sc_f));
            let min_corr = dmin_arr[lr] * hsum1_ymm_ps(_mm256_mul_ps(m_f, x_sum_v));
            let qrow = qs_base.add(lr * 128);

            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            for g in 0..4usize {
                let raw_a = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(g * 32) as *const __m128i));
                let raw_b =
                    _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(g * 32 + 16) as *const __m128i));
                let p0 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_and_epi32(raw_a, mask_0f)),
                    _mm512_loadu_ps(x_ptr.add(g * 64)),
                    _mm512_mul_ps(
                        _mm512_cvtepi32_ps(_mm512_and_epi32(raw_b, mask_0f)),
                        _mm512_loadu_ps(x_ptr.add(g * 64 + 16)),
                    ),
                );
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dl[g * 2]), p0, acc0);

                let p1 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_srli_epi32(raw_a, 4)),
                    _mm512_loadu_ps(x_ptr.add(g * 64 + 32)),
                    _mm512_mul_ps(
                        _mm512_cvtepi32_ps(_mm512_srli_epi32(raw_b, 4)),
                        _mm512_loadu_ps(x_ptr.add(g * 64 + 48)),
                    ),
                );
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(dl[g * 2 + 1]), p1, acc1);
            }
            y_acc[lr] += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) - min_corr;
            lr += 1;
        }
    }

    y_out.copy_from_slice(&y_acc[..valid_rows]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemm_q4k_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_acc: &mut [[f32; 32]; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let k_tiles = cols / 256;
    let tbytes = 4608usize;
    let mask_0f = _mm512_set1_epi32(0x0F);
    let mut x_panel = AlignedXPanel256::<M>::uninit();

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let k_off = kt * 256;

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(512) as *const i8, _MM_HINT_T0);
        }

        let x_sum = pack_x256_and_sum32::<M>(x_ptrs, k_off, &mut x_panel);
        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let dmin_arr = load_f16x32_to_f32(tile.add(64) as *const u16);
        let scales_base = tile.add(128);
        let qs_base = tile.add(512);

        let mut lr = 0usize;
        if M <= 4 {
            // R=4 rows x M=2..4 tokens = 8..16 ZMM accumulators (4 FMAs/x-load, zero spills!)
            while lr + 4 <= valid_rows {
                if lr + 8 < valid_rows {
                    let pf = qs_base.add((lr + 8) * 128);
                    _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(256) as *const i8, _MM_HINT_T0);
                }

                let mut dl = [[0.0f32; 8]; 4];
                for (r, dl_row) in dl.iter_mut().enumerate() {
                    let (sc_f, m_f) = unpack_k4_scales_f32(scales_base.add((lr + r) * 12));
                    _mm256_storeu_ps(
                        dl_row.as_mut_ptr(),
                        _mm256_mul_ps(_mm256_set1_ps(d_arr[lr + r]), sc_f),
                    );
                    sub_min_corr_m::<M>(dmin_arr[lr + r], m_f, &x_sum, y_acc, lr + r);
                }

                let q0 = qs_base.add(lr * 128);
                let q1 = qs_base.add((lr + 1) * 128);
                let q2 = qs_base.add((lr + 2) * 128);
                let q3 = qs_base.add((lr + 3) * 128);
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                let mut a2 = [_mm512_setzero_ps(); M];
                let mut a3 = [_mm512_setzero_ps(); M];

                for g in 0..4usize {
                    let qoff = g * 32;
                    let s0 = g * 2;
                    let s1 = s0 + 1;
                    for half16 in 0..2usize {
                        let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(qoff + half16 * 16) as *const __m128i));
                        let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(qoff + half16 * 16) as *const __m128i));
                        let r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q2.add(qoff + half16 * 16) as *const __m128i));
                        let r3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q3.add(qoff + half16 * 16) as *const __m128i));

                        let w0_lo = _mm512_mul_ps(_mm512_set1_ps(dl[0][s0]), _mm512_cvtepi32_ps(_mm512_and_epi32(r0, mask_0f)));
                        let w1_lo = _mm512_mul_ps(_mm512_set1_ps(dl[1][s0]), _mm512_cvtepi32_ps(_mm512_and_epi32(r1, mask_0f)));
                        let w2_lo = _mm512_mul_ps(_mm512_set1_ps(dl[2][s0]), _mm512_cvtepi32_ps(_mm512_and_epi32(r2, mask_0f)));
                        let w3_lo = _mm512_mul_ps(_mm512_set1_ps(dl[3][s0]), _mm512_cvtepi32_ps(_mm512_and_epi32(r3, mask_0f)));
                        fma4_panel::<M>(&mut a0, &mut a1, &mut a2, &mut a3, w0_lo, w1_lo, w2_lo, w3_lo, x_panel.k16_ptr(g * 4 + half16));

                        let w0_hi = _mm512_mul_ps(_mm512_set1_ps(dl[0][s1]), _mm512_cvtepi32_ps(_mm512_srli_epi32(r0, 4)));
                        let w1_hi = _mm512_mul_ps(_mm512_set1_ps(dl[1][s1]), _mm512_cvtepi32_ps(_mm512_srli_epi32(r1, 4)));
                        let w2_hi = _mm512_mul_ps(_mm512_set1_ps(dl[2][s1]), _mm512_cvtepi32_ps(_mm512_srli_epi32(r2, 4)));
                        let w3_hi = _mm512_mul_ps(_mm512_set1_ps(dl[3][s1]), _mm512_cvtepi32_ps(_mm512_srli_epi32(r3, 4)));
                        fma4_panel::<M>(&mut a0, &mut a1, &mut a2, &mut a3, w0_hi, w1_hi, w2_hi, w3_hi, x_panel.k16_ptr(g * 4 + 2 + half16));
                    }
                }

                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                reduce_and_accum_m::<M>(a2, y_acc, lr + 2);
                reduce_and_accum_m::<M>(a3, y_acc, lr + 3);
                lr += 4;
            }
        } else {
            // R=2 rows x M=5..8 tokens = 10..16 ZMM accumulators (100% FMA pipe saturation, ZERO spills!)
            while lr + 2 <= valid_rows {
                if lr + 6 < valid_rows {
                    let pf = qs_base.add((lr + 6) * 128);
                    _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                }

                let mut dl = [[0.0f32; 8]; 2];
                for (r, dl_row) in dl.iter_mut().enumerate() {
                    let (sc_f, m_f) = unpack_k4_scales_f32(scales_base.add((lr + r) * 12));
                    _mm256_storeu_ps(
                        dl_row.as_mut_ptr(),
                        _mm256_mul_ps(_mm256_set1_ps(d_arr[lr + r]), sc_f),
                    );
                    sub_min_corr_m::<M>(dmin_arr[lr + r], m_f, &x_sum, y_acc, lr + r);
                }

                let q0 = qs_base.add(lr * 128);
                let q1 = qs_base.add((lr + 1) * 128);
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];

                for g in 0..4usize {
                    let qoff = g * 32;
                    let s0 = g * 2;
                    let s1 = s0 + 1;
                    for half16 in 0..2usize {
                        let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(qoff + half16 * 16) as *const __m128i));
                        let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(qoff + half16 * 16) as *const __m128i));
                        let w0_lo = _mm512_mul_ps(_mm512_set1_ps(dl[0][s0]), _mm512_cvtepi32_ps(_mm512_and_epi32(r0, mask_0f)));
                        let w1_lo = _mm512_mul_ps(_mm512_set1_ps(dl[1][s0]), _mm512_cvtepi32_ps(_mm512_and_epi32(r1, mask_0f)));
                        fma2_panel::<M>(&mut a0, &mut a1, w0_lo, w1_lo, x_panel.k16_ptr(g * 4 + half16));

                        let w0_hi = _mm512_mul_ps(_mm512_set1_ps(dl[0][s1]), _mm512_cvtepi32_ps(_mm512_srli_epi32(r0, 4)));
                        let w1_hi = _mm512_mul_ps(_mm512_set1_ps(dl[1][s1]), _mm512_cvtepi32_ps(_mm512_srli_epi32(r1, 4)));
                        fma2_panel::<M>(&mut a0, &mut a1, w0_hi, w1_hi, x_panel.k16_ptr(g * 4 + 2 + half16));
                    }
                }

                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                lr += 2;
            }
        }

        while lr < valid_rows {
            let (sc_f, m_f) = unpack_k4_scales_f32(scales_base.add(lr * 12));
            let mut dl = [0.0f32; 8];
            _mm256_storeu_ps(dl.as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr]), sc_f));
            sub_min_corr_m::<M>(dmin_arr[lr], m_f, &x_sum, y_acc, lr);
            let qrow = qs_base.add(lr * 128);
            let mut acc = [_mm512_setzero_ps(); M];
            for g in 0..4usize {
                let s0 = g * 2;
                let s1 = s0 + 1;
                for half16 in 0..2usize {
                    let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(g * 32 + half16 * 16) as *const __m128i));
                    let w_lo = _mm512_mul_ps(_mm512_set1_ps(dl[s0]), _mm512_cvtepi32_ps(_mm512_and_epi32(raw, mask_0f)));
                    let w_hi = _mm512_mul_ps(_mm512_set1_ps(dl[s1]), _mm512_cvtepi32_ps(_mm512_srli_epi32(raw, 4)));
                    fma1_panel::<M>(&mut acc, w_lo, x_panel.k16_ptr(g * 4 + half16));
                    fma1_panel::<M>(&mut acc, w_hi, x_panel.k16_ptr(g * 4 + 2 + half16));
                }
            }
            reduce_and_accum_m::<M>(acc, y_acc, lr);
            lr += 1;
        }
    }
}

// ============================================================================
// Q5_K — 1-YMM VPTESTMB Pipe-Balanced GEMV + L1D x-Packed Zero-Spill M=2..8 GEMM
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_q5k_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    let mut y_acc = [0.0f32; 32];
    let k_tiles = cols / 256;
    let tbytes = 5632usize;
    let q4_lut = _mm512_loadu_ps(Q4_NIBBLE_LUT_F32.as_ptr());
    let sixteen_f = _mm512_set1_ps(16.0f32);
    let sixteen_i = _mm512_set1_epi32(16);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(512) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(1536) as *const i8, _MM_HINT_T0);
        }

        let x_sum_v = compute_x_sum32_ymm(x_ptr);
        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let dmin_arr = load_f16x32_to_f32(tile.add(64) as *const u16);
        let scales_base = tile.add(128);
        let qh_base = tile.add(512);
        let qs_base = tile.add(1536);

        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            if lr + 8 < valid_rows {
                let pf_q = qs_base.add((lr + 8) * 128);
                let pf_h = qh_base.add((lr + 8) * 32);
                _mm_prefetch(pf_h as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_h.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(192) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(320) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(384) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(448) as *const i8, _MM_HINT_T0);
            } else if kt + 1 < k_tiles {
                let nt = tile.add(tbytes);
                let wrap_lr = (lr + 8).saturating_sub(OFLO_TILE_ROWS);
                if wrap_lr == 0 {
                    _mm_prefetch(nt as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(128) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(192) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(256) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(320) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(384) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(448) as *const i8, _MM_HINT_T0);
                }
                let pf_h = nt.add(512 + wrap_lr * 32);
                let pf_q = nt.add(1536 + wrap_lr * 128);
                _mm_prefetch(pf_h as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_h.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(192) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(320) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(384) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_q.add(448) as *const i8, _MM_HINT_T0);
            }

            let (sc0, m0) = unpack_k4_scales_f32(scales_base.add(lr * 12));
            let (sc1, m1) = unpack_k4_scales_f32(scales_base.add((lr + 1) * 12));
            let (sc2, m2) = unpack_k4_scales_f32(scales_base.add((lr + 2) * 12));
            let (sc3, m3) = unpack_k4_scales_f32(scales_base.add((lr + 3) * 12));

            let mut dl = [[0.0f32; 8]; 4];
            _mm256_storeu_ps(dl[0].as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr]), sc0));
            _mm256_storeu_ps(dl[1].as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr + 1]), sc1));
            _mm256_storeu_ps(dl[2].as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr + 2]), sc2));
            _mm256_storeu_ps(dl[3].as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr + 3]), sc3));

            let min_dots = hsum4_ymm_ps(
                _mm256_mul_ps(m0, x_sum_v),
                _mm256_mul_ps(m1, x_sum_v),
                _mm256_mul_ps(m2, x_sum_v),
                _mm256_mul_ps(m3, x_sum_v),
            );
            let min_corr4 = _mm_mul_ps(_mm_loadu_ps(dmin_arr.as_ptr().add(lr)), min_dots);

            let qh0 = _mm256_loadu_si256(qh_base.add(lr * 32) as *const __m256i);
            let qh1 = _mm256_loadu_si256(qh_base.add((lr + 1) * 32) as *const __m256i);
            let qh2 = _mm256_loadu_si256(qh_base.add((lr + 2) * 32) as *const __m256i);
            let qh3 = _mm256_loadu_si256(qh_base.add((lr + 3) * 32) as *const __m256i);

            let q0 = qs_base.add(lr * 128);
            let q1 = qs_base.add((lr + 1) * 128);
            let q2 = qs_base.add((lr + 2) * 128);
            let q3 = qs_base.add((lr + 3) * 128);

            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();

            for g in 0..4usize {
                let x0 = _mm512_loadu_ps(x_ptr.add(g * 64));
                let x1 = _mm512_loadu_ps(x_ptr.add(g * 64 + 16));
                let x2 = _mm512_loadu_ps(x_ptr.add(g * 64 + 32));
                let x3 = _mm512_loadu_ps(x_ptr.add(g * 64 + 48));
                let qoff = g * 32;
                let s0 = g * 2;
                let s1 = s0 + 1;
                let bit0 = _mm256_set1_epi8((1u8 << s0) as i8);
                let bit1 = _mm256_set1_epi8((1u8 << s1) as i8);

                macro_rules! q5k_row {
                    ($qp:ident, $qh:ident, $row_idx:expr, $acc:ident) => {
                        let raw_a = _mm512_cvtepu8_epi32(_mm_loadu_si128($qp.add(qoff) as *const __m128i));
                        let raw_b = _mm512_cvtepu8_epi32(_mm_loadu_si128($qp.add(qoff + 16) as *const __m128i));

                        // Pipe-balanced: VPERMPS + masked VADDPS for low, VPSRLD + masked VPADDD + VCVTDQ2PS for high
                        let km0 = _mm256_test_epi8_mask($qh, bit0);
                        let lo_a0 = _mm512_permutexvar_ps(raw_a, q4_lut);
                        let lo_b0 = _mm512_permutexvar_ps(raw_b, q4_lut);
                        let lo_a = _mm512_mask_add_ps(lo_a0, km0 as u16, lo_a0, sixteen_f);
                        let lo_b = _mm512_mask_add_ps(lo_b0, (km0 >> 16) as u16, lo_b0, sixteen_f);
                        let p0 = _mm512_fmadd_ps(lo_a, x0, _mm512_mul_ps(lo_b, x1));
                        $acc = _mm512_fmadd_ps(_mm512_set1_ps(dl[$row_idx][s0]), p0, $acc);

                        let km1 = _mm256_test_epi8_mask($qh, bit1);
                        let hi_a_i = _mm512_srli_epi32(raw_a, 4);
                        let hi_b_i = _mm512_srli_epi32(raw_b, 4);
                        let hi_a = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(hi_a_i, km1 as u16, hi_a_i, sixteen_i));
                        let hi_b = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(hi_b_i, (km1 >> 16) as u16, hi_b_i, sixteen_i));
                        let p1 = _mm512_fmadd_ps(hi_a, x2, _mm512_mul_ps(hi_b, x3));
                        $acc = _mm512_fmadd_ps(_mm512_set1_ps(dl[$row_idx][s1]), p1, $acc);
                    };
                }

                q5k_row!(q0, qh0, 0, a0);
                q5k_row!(q1, qh1, 1, a1);
                q5k_row!(q2, qh2, 2, a2);
                q5k_row!(q3, qh3, 3, a3);
            }

            let sums4 = hsum4_zmm_ps(a0, a1, a2, a3);
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_add_ps(cur, _mm_sub_ps(sums4, min_corr4)));
            lr += 4;
        }

        while lr < valid_rows {
            let (sc_f, m_f) = unpack_k4_scales_f32(scales_base.add(lr * 12));
            let mut dl = [0.0f32; 8];
            _mm256_storeu_ps(dl.as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr]), sc_f));
            let min_corr = dmin_arr[lr] * hsum1_ymm_ps(_mm256_mul_ps(m_f, x_sum_v));
            let qh = _mm256_loadu_si256(qh_base.add(lr * 32) as *const __m256i);
            let qrow = qs_base.add(lr * 128);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            for g in 0..4usize {
                let s0 = g * 2;
                let s1 = s0 + 1;
                let raw_a = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(g * 32) as *const __m128i));
                let raw_b =
                    _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(g * 32 + 16) as *const __m128i));
                let km0 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((1u8 << s0) as i8));
                let lo_a0 = _mm512_permutexvar_ps(raw_a, q4_lut);
                let lo_b0 = _mm512_permutexvar_ps(raw_b, q4_lut);
                let lo_a = _mm512_mask_add_ps(lo_a0, km0 as u16, lo_a0, sixteen_f);
                let lo_b = _mm512_mask_add_ps(lo_b0, (km0 >> 16) as u16, lo_b0, sixteen_f);
                let p0 = _mm512_fmadd_ps(
                    lo_a,
                    _mm512_loadu_ps(x_ptr.add(g * 64)),
                    _mm512_mul_ps(lo_b, _mm512_loadu_ps(x_ptr.add(g * 64 + 16))),
                );
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dl[s0]), p0, acc0);

                let km1 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((1u8 << s1) as i8));
                let hi_a_i = _mm512_srli_epi32(raw_a, 4);
                let hi_b_i = _mm512_srli_epi32(raw_b, 4);
                let hi_a = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(hi_a_i, km1 as u16, hi_a_i, sixteen_i));
                let hi_b = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(hi_b_i, (km1 >> 16) as u16, hi_b_i, sixteen_i));
                let p1 = _mm512_fmadd_ps(
                    hi_a,
                    _mm512_loadu_ps(x_ptr.add(g * 64 + 32)),
                    _mm512_mul_ps(hi_b, _mm512_loadu_ps(x_ptr.add(g * 64 + 48))),
                );
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(dl[s1]), p1, acc1);
            }
            y_acc[lr] += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) - min_corr;
            lr += 1;
        }
    }

    y_out.copy_from_slice(&y_acc[..valid_rows]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemm_q5k_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_acc: &mut [[f32; 32]; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let k_tiles = cols / 256;
    let tbytes = 5632usize;
    let q4_lut = _mm512_loadu_ps(Q4_NIBBLE_LUT_F32.as_ptr());
    let sixteen_f = _mm512_set1_ps(16.0f32);
    let sixteen_i = _mm512_set1_epi32(16);
    let mut x_panel = AlignedXPanel256::<M>::uninit();

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let k_off = kt * 256;

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(512) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(1536) as *const i8, _MM_HINT_T0);
        }

        let x_sum = pack_x256_and_sum32::<M>(x_ptrs, k_off, &mut x_panel);
        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let dmin_arr = load_f16x32_to_f32(tile.add(64) as *const u16);
        let scales_base = tile.add(128);
        let qh_base = tile.add(512);
        let qs_base = tile.add(1536);

        let mut lr = 0usize;
        if M <= 3 {
            while lr + 4 <= valid_rows {
                if lr + 8 < valid_rows {
                    _mm_prefetch(qh_base.add((lr + 8) * 32) as *const i8, _MM_HINT_T0);
                    let pf_q = qs_base.add((lr + 8) * 128);
                    _mm_prefetch(pf_q as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf_q.add(256) as *const i8, _MM_HINT_T0);
                }

                let mut dl = [[0.0f32; 8]; 4];
                for (r, dl_row) in dl.iter_mut().enumerate() {
                    let (sc_f, m_f) = unpack_k4_scales_f32(scales_base.add((lr + r) * 12));
                    _mm256_storeu_ps(
                        dl_row.as_mut_ptr(),
                        _mm256_mul_ps(_mm256_set1_ps(d_arr[lr + r]), sc_f),
                    );
                    sub_min_corr_m::<M>(dmin_arr[lr + r], m_f, &x_sum, y_acc, lr + r);
                }

                let qh0 = _mm256_loadu_si256(qh_base.add(lr * 32) as *const __m256i);
                let qh1 = _mm256_loadu_si256(qh_base.add((lr + 1) * 32) as *const __m256i);
                let qh2 = _mm256_loadu_si256(qh_base.add((lr + 2) * 32) as *const __m256i);
                let qh3 = _mm256_loadu_si256(qh_base.add((lr + 3) * 32) as *const __m256i);
                let q0 = qs_base.add(lr * 128);
                let q1 = qs_base.add((lr + 1) * 128);
                let q2 = qs_base.add((lr + 2) * 128);
                let q3 = qs_base.add((lr + 3) * 128);
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                let mut a2 = [_mm512_setzero_ps(); M];
                let mut a3 = [_mm512_setzero_ps(); M];

                for g in 0..4usize {
                    let s0 = g * 2;
                    let s1 = s0 + 1;
                    let bit0 = _mm256_set1_epi8((1u8 << s0) as i8);
                    let bit1 = _mm256_set1_epi8((1u8 << s1) as i8);
                    let km0_0 = _mm256_test_epi8_mask(qh0, bit0);
                    let km0_1 = _mm256_test_epi8_mask(qh1, bit0);
                    let km0_2 = _mm256_test_epi8_mask(qh2, bit0);
                    let km0_3 = _mm256_test_epi8_mask(qh3, bit0);
                    let km1_0 = _mm256_test_epi8_mask(qh0, bit1);
                    let km1_1 = _mm256_test_epi8_mask(qh1, bit1);
                    let km1_2 = _mm256_test_epi8_mask(qh2, bit1);
                    let km1_3 = _mm256_test_epi8_mask(qh3, bit1);

                    for half16 in 0..2usize {
                        let sh = half16 * 16;
                        let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(g * 32 + sh) as *const __m128i));
                        let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(g * 32 + sh) as *const __m128i));
                        let r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q2.add(g * 32 + sh) as *const __m128i));
                        let r3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q3.add(g * 32 + sh) as *const __m128i));

                        let l0 = _mm512_permutexvar_ps(r0, q4_lut);
                        let l1 = _mm512_permutexvar_ps(r1, q4_lut);
                        let l2 = _mm512_permutexvar_ps(r2, q4_lut);
                        let l3 = _mm512_permutexvar_ps(r3, q4_lut);
                        let w0_lo = _mm512_mul_ps(_mm512_set1_ps(dl[0][s0]), _mm512_mask_add_ps(l0, (km0_0 >> sh) as u16, l0, sixteen_f));
                        let w1_lo = _mm512_mul_ps(_mm512_set1_ps(dl[1][s0]), _mm512_mask_add_ps(l1, (km0_1 >> sh) as u16, l1, sixteen_f));
                        let w2_lo = _mm512_mul_ps(_mm512_set1_ps(dl[2][s0]), _mm512_mask_add_ps(l2, (km0_2 >> sh) as u16, l2, sixteen_f));
                        let w3_lo = _mm512_mul_ps(_mm512_set1_ps(dl[3][s0]), _mm512_mask_add_ps(l3, (km0_3 >> sh) as u16, l3, sixteen_f));
                        fma4_panel::<M>(&mut a0, &mut a1, &mut a2, &mut a3, w0_lo, w1_lo, w2_lo, w3_lo, x_panel.k16_ptr(g * 4 + half16));

                        let h0 = _mm512_srli_epi32(r0, 4);
                        let h1 = _mm512_srli_epi32(r1, 4);
                        let h2 = _mm512_srli_epi32(r2, 4);
                        let h3 = _mm512_srli_epi32(r3, 4);
                        let w0_hi = _mm512_mul_ps(_mm512_set1_ps(dl[0][s1]), _mm512_cvtepi32_ps(_mm512_mask_add_epi32(h0, (km1_0 >> sh) as u16, h0, sixteen_i)));
                        let w1_hi = _mm512_mul_ps(_mm512_set1_ps(dl[1][s1]), _mm512_cvtepi32_ps(_mm512_mask_add_epi32(h1, (km1_1 >> sh) as u16, h1, sixteen_i)));
                        let w2_hi = _mm512_mul_ps(_mm512_set1_ps(dl[2][s1]), _mm512_cvtepi32_ps(_mm512_mask_add_epi32(h2, (km1_2 >> sh) as u16, h2, sixteen_i)));
                        let w3_hi = _mm512_mul_ps(_mm512_set1_ps(dl[3][s1]), _mm512_cvtepi32_ps(_mm512_mask_add_epi32(h3, (km1_3 >> sh) as u16, h3, sixteen_i)));
                        fma4_panel::<M>(&mut a0, &mut a1, &mut a2, &mut a3, w0_hi, w1_hi, w2_hi, w3_hi, x_panel.k16_ptr(g * 4 + 2 + half16));
                    }
                }

                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                reduce_and_accum_m::<M>(a2, y_acc, lr + 2);
                reduce_and_accum_m::<M>(a3, y_acc, lr + 3);
                lr += 4;
            }
        } else {
            while lr + 2 <= valid_rows {
                if lr + 6 < valid_rows {
                    _mm_prefetch(qh_base.add((lr + 6) * 32) as *const i8, _MM_HINT_T0);
                    let pf_q = qs_base.add((lr + 6) * 128);
                    _mm_prefetch(pf_q as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf_q.add(128) as *const i8, _MM_HINT_T0);
                }

                let mut dl = [[0.0f32; 8]; 2];
                for (r, dl_row) in dl.iter_mut().enumerate() {
                    let (sc_f, m_f) = unpack_k4_scales_f32(scales_base.add((lr + r) * 12));
                    _mm256_storeu_ps(
                        dl_row.as_mut_ptr(),
                        _mm256_mul_ps(_mm256_set1_ps(d_arr[lr + r]), sc_f),
                    );
                    sub_min_corr_m::<M>(dmin_arr[lr + r], m_f, &x_sum, y_acc, lr + r);
                }

                let qh0 = _mm256_loadu_si256(qh_base.add(lr * 32) as *const __m256i);
                let qh1 = _mm256_loadu_si256(qh_base.add((lr + 1) * 32) as *const __m256i);
                let q0 = qs_base.add(lr * 128);
                let q1 = qs_base.add((lr + 1) * 128);
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];

                for g in 0..4usize {
                    let s0 = g * 2;
                    let s1 = s0 + 1;
                    let bit0 = _mm256_set1_epi8((1u8 << s0) as i8);
                    let bit1 = _mm256_set1_epi8((1u8 << s1) as i8);
                    let km0_0 = _mm256_test_epi8_mask(qh0, bit0);
                    let km0_1 = _mm256_test_epi8_mask(qh1, bit0);
                    let km1_0 = _mm256_test_epi8_mask(qh0, bit1);
                    let km1_1 = _mm256_test_epi8_mask(qh1, bit1);

                    for half16 in 0..2usize {
                        let sh = half16 * 16;
                        let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(g * 32 + sh) as *const __m128i));
                        let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(g * 32 + sh) as *const __m128i));

                        let l0 = _mm512_permutexvar_ps(r0, q4_lut);
                        let l1 = _mm512_permutexvar_ps(r1, q4_lut);
                        let w0_lo = _mm512_mul_ps(_mm512_set1_ps(dl[0][s0]), _mm512_mask_add_ps(l0, (km0_0 >> sh) as u16, l0, sixteen_f));
                        let w1_lo = _mm512_mul_ps(_mm512_set1_ps(dl[1][s0]), _mm512_mask_add_ps(l1, (km0_1 >> sh) as u16, l1, sixteen_f));
                        fma2_panel::<M>(&mut a0, &mut a1, w0_lo, w1_lo, x_panel.k16_ptr(g * 4 + half16));

                        let h0 = _mm512_srli_epi32(r0, 4);
                        let h1 = _mm512_srli_epi32(r1, 4);
                        let w0_hi = _mm512_mul_ps(_mm512_set1_ps(dl[0][s1]), _mm512_cvtepi32_ps(_mm512_mask_add_epi32(h0, (km1_0 >> sh) as u16, h0, sixteen_i)));
                        let w1_hi = _mm512_mul_ps(_mm512_set1_ps(dl[1][s1]), _mm512_cvtepi32_ps(_mm512_mask_add_epi32(h1, (km1_1 >> sh) as u16, h1, sixteen_i)));
                        fma2_panel::<M>(&mut a0, &mut a1, w0_hi, w1_hi, x_panel.k16_ptr(g * 4 + 2 + half16));
                    }
                }

                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                lr += 2;
            }
        }

        while lr < valid_rows {
            let (sc_f, m_f) = unpack_k4_scales_f32(scales_base.add(lr * 12));
            let mut dl = [0.0f32; 8];
            _mm256_storeu_ps(dl.as_mut_ptr(), _mm256_mul_ps(_mm256_set1_ps(d_arr[lr]), sc_f));
            sub_min_corr_m::<M>(dmin_arr[lr], m_f, &x_sum, y_acc, lr);
            let qh = _mm256_loadu_si256(qh_base.add(lr * 32) as *const __m256i);
            let qrow = qs_base.add(lr * 128);
            let mut acc = [_mm512_setzero_ps(); M];
            for g in 0..4usize {
                let s0 = g * 2;
                let s1 = s0 + 1;
                let km0 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((1u8 << s0) as i8));
                let km1 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((1u8 << s1) as i8));
                for half16 in 0..2usize {
                    let sh = half16 * 16;
                    let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(g * 32 + sh) as *const __m128i));
                    let l0 = _mm512_permutexvar_ps(raw, q4_lut);
                    let w_lo = _mm512_mul_ps(_mm512_set1_ps(dl[s0]), _mm512_mask_add_ps(l0, (km0 >> sh) as u16, l0, sixteen_f));
                    let h0 = _mm512_srli_epi32(raw, 4);
                    let w_hi = _mm512_mul_ps(_mm512_set1_ps(dl[s1]), _mm512_cvtepi32_ps(_mm512_mask_add_epi32(h0, (km1 >> sh) as u16, h0, sixteen_i)));
                    fma1_panel::<M>(&mut acc, w_lo, x_panel.k16_ptr(g * 4 + half16));
                    fma1_panel::<M>(&mut acc, w_hi, x_panel.k16_ptr(g * 4 + 2 + half16));
                }
            }
            reduce_and_accum_m::<M>(acc, y_acc, lr);
            lr += 1;
        }
    }
}

// ============================================================================
// Q6_K — Zero-Sub32 4-Row Zero-Spill GEMV + L1D x-Packed Zero-Spill M=2..8 GEMM
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_q6k_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    let mut y_acc = [0.0f32; 32];
    let k_tiles = cols / 256;
    let tbytes = 6720usize;
    let mask_0f = _mm512_set1_epi32(0x0F);
    let mask_30 = _mm512_set1_epi32(0x30);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(576) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(2624) as *const i8, _MM_HINT_T0);
        }

        let x_sum_neg32 = compute_x_sum16_neg32_zmm(x_ptr);
        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let sc_base = tile.add(64);
        let qh_base = tile.add(576);
        let ql_base = tile.add(2624);

        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            if lr + 8 < valid_rows {
                let pf_s = sc_base.add((lr + 8) * 16);
                let pf_h = qh_base.add((lr + 8) * 64);
                let pf_l = ql_base.add((lr + 8) * 128);
                _mm_prefetch(pf_s as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_h as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_h.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_h.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_h.add(192) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(192) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(320) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(384) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(448) as *const i8, _MM_HINT_T0);
            } else if kt + 1 < k_tiles {
                let nt = tile.add(tbytes);
                let wrap_lr = (lr + 8).saturating_sub(OFLO_TILE_ROWS);
                if wrap_lr == 0 {
                    _mm_prefetch(nt as *const i8, _MM_HINT_T0);
                }
                let pf_s = nt.add(64 + wrap_lr * 16);
                let pf_h = nt.add(576 + wrap_lr * 64);
                let pf_l = nt.add(2624 + wrap_lr * 128);
                _mm_prefetch(pf_s as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_h as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_h.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_h.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_h.add(192) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(192) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(320) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(384) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(448) as *const i8, _MM_HINT_T0);
            }

            let sv0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(sc_base.add(lr * 16) as *const __m128i)));
            let sv1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(sc_base.add((lr + 1) * 16) as *const __m128i)));
            let sv2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(sc_base.add((lr + 2) * 16) as *const __m128i)));
            let sv3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(sc_base.add((lr + 3) * 16) as *const __m128i)));

            let mut sc = [[0.0f32; 16]; 4];
            _mm512_storeu_ps(sc[0].as_mut_ptr(), sv0);
            _mm512_storeu_ps(sc[1].as_mut_ptr(), sv1);
            _mm512_storeu_ps(sc[2].as_mut_ptr(), sv2);
            _mm512_storeu_ps(sc[3].as_mut_ptr(), sv3);

            let mut a0 = _mm512_mul_ps(sv0, x_sum_neg32);
            let mut a1 = _mm512_mul_ps(sv1, x_sum_neg32);
            let mut a2 = _mm512_mul_ps(sv2, x_sum_neg32);
            let mut a3 = _mm512_mul_ps(sv3, x_sum_neg32);

            let qh0 = qh_base.add(lr * 64);
            let qh1 = qh_base.add((lr + 1) * 64);
            let qh2 = qh_base.add((lr + 2) * 64);
            let qh3 = qh_base.add((lr + 3) * 64);
            let ql0 = ql_base.add(lr * 128);
            let ql1 = ql_base.add((lr + 1) * 128);
            let ql2 = ql_base.add((lr + 2) * 128);
            let ql3 = ql_base.add((lr + 3) * 128);

            for half_idx in 0..2usize {
                for sub_half in 0..2usize {
                    let x_base = half_idx * 128 + sub_half * 16;
                    let x0 = _mm512_loadu_ps(x_ptr.add(x_base));
                    let x1 = _mm512_loadu_ps(x_ptr.add(x_base + 32));
                    let x2 = _mm512_loadu_ps(x_ptr.add(x_base + 64));
                    let x3 = _mm512_loadu_ps(x_ptr.add(x_base + 96));

                    let sc_base_idx = half_idx * 8 + sub_half;
                    let qh_off = half_idx * 32 + sub_half * 16;
                    let ql_off = half_idx * 64 + sub_half * 16;

                    macro_rules! q6k_row {
                        ($qlp:ident, $qhp:ident, $row_idx:expr, $acc:ident) => {
                            let h = _mm512_cvtepu8_epi32(_mm_loadu_si128($qhp.add(qh_off) as *const __m128i));
                            let l0 = _mm512_cvtepu8_epi32(_mm_loadu_si128($qlp.add(ql_off) as *const __m128i));
                            let v0 = _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(
                                _mm512_and_epi32(l0, mask_0f), _mm512_slli_epi32(h, 4), mask_30, 0xF8,
                            ));
                            $acc = _mm512_fmadd_ps(_mm512_set1_ps(sc[$row_idx][sc_base_idx]), _mm512_mul_ps(v0, x0), $acc);
                            let v2 = _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(
                                _mm512_srli_epi32(l0, 4), h, mask_30, 0xF8,
                            ));
                            $acc = _mm512_fmadd_ps(_mm512_set1_ps(sc[$row_idx][sc_base_idx + 4]), _mm512_mul_ps(v2, x2), $acc);

                            let l1 = _mm512_cvtepu8_epi32(_mm_loadu_si128($qlp.add(ql_off + 32) as *const __m128i));
                            let v1 = _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(
                                _mm512_and_epi32(l1, mask_0f), _mm512_slli_epi32(h, 2), mask_30, 0xF8,
                            ));
                            $acc = _mm512_fmadd_ps(_mm512_set1_ps(sc[$row_idx][sc_base_idx + 2]), _mm512_mul_ps(v1, x1), $acc);
                            let v3 = _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(
                                _mm512_srli_epi32(l1, 4), _mm512_srli_epi32(h, 2), mask_30, 0xF8,
                            ));
                            $acc = _mm512_fmadd_ps(_mm512_set1_ps(sc[$row_idx][sc_base_idx + 6]), _mm512_mul_ps(v3, x3), $acc);
                        };
                    }

                    q6k_row!(ql0, qh0, 0, a0);
                    q6k_row!(ql1, qh1, 1, a1);
                    q6k_row!(ql2, qh2, 2, a2);
                    q6k_row!(ql3, qh3, 3, a3);
                }
            }

            let d4 = _mm_loadu_ps(d_arr.as_ptr().add(lr));
            let sums4 = hsum4_zmm_ps(a0, a1, a2, a3);
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_fmadd_ps(d4, sums4, cur));
            lr += 4;
        }

        while lr < valid_rows {
            let sv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                sc_base.add(lr * 16) as *const __m128i,
            )));
            let mut sc = [0.0f32; 16];
            _mm512_storeu_ps(sc.as_mut_ptr(), sv);
            let qh_row = qh_base.add(lr * 64);
            let ql_row = ql_base.add(lr * 128);
            let mut acc0 = _mm512_mul_ps(sv, x_sum_neg32);
            let mut acc1 = _mm512_setzero_ps();
            for half_idx in 0..2usize {
                for sub_half in 0..2usize {
                    let x_base = half_idx * 128 + sub_half * 16;
                    let sc_base_idx = half_idx * 8 + sub_half;
                    let l0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        ql_row.add(half_idx * 64 + sub_half * 16) as *const __m128i,
                    ));
                    let l1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        ql_row.add(half_idx * 64 + 32 + sub_half * 16) as *const __m128i,
                    ));
                    let h = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        qh_row.add(half_idx * 32 + sub_half * 16) as *const __m128i,
                    ));
                    let v0 = _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(
                        _mm512_and_epi32(l0, mask_0f), _mm512_slli_epi32(h, 4), mask_30, 0xF8,
                    ));
                    let v1 = _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(
                        _mm512_and_epi32(l1, mask_0f), _mm512_slli_epi32(h, 2), mask_30, 0xF8,
                    ));
                    let v2 = _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(
                        _mm512_srli_epi32(l0, 4), h, mask_30, 0xF8,
                    ));
                    let v3 = _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(
                        _mm512_srli_epi32(l1, 4), _mm512_srli_epi32(h, 2), mask_30, 0xF8,
                    ));
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(sc[sc_base_idx]), _mm512_mul_ps(v0, _mm512_loadu_ps(x_ptr.add(x_base))), acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_set1_ps(sc[sc_base_idx + 2]), _mm512_mul_ps(v1, _mm512_loadu_ps(x_ptr.add(x_base + 32))), acc1);
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(sc[sc_base_idx + 4]), _mm512_mul_ps(v2, _mm512_loadu_ps(x_ptr.add(x_base + 64))), acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_set1_ps(sc[sc_base_idx + 6]), _mm512_mul_ps(v3, _mm512_loadu_ps(x_ptr.add(x_base + 96))), acc1);
                }
            }
            y_acc[lr] += d_arr[lr] * _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            lr += 1;
        }
    }

    y_out.copy_from_slice(&y_acc[..valid_rows]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemm_q6k_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_acc: &mut [[f32; 32]; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let k_tiles = cols / 256;
    let tbytes = 6720usize;
    let mask_0f = _mm512_set1_epi32(0x0F);
    let mask_30 = _mm512_set1_epi32(0x30);
    let mut x_panel = AlignedXPanel256::<M>::uninit();

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let k_off = kt * 256;

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(576) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(2624) as *const i8, _MM_HINT_T0);
        }

        let x_sum_neg32 = pack_x256_and_sum16_neg32::<M>(x_ptrs, k_off, &mut x_panel);
        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let sc_base = tile.add(64);
        let qh_base = tile.add(576);
        let ql_base = tile.add(2624);

        let mut lr = 0usize;
        while lr + 2 <= valid_rows {
            if lr + 6 < valid_rows {
                _mm_prefetch(qh_base.add((lr + 6) * 64) as *const i8, _MM_HINT_T0);
                let pf_l = ql_base.add((lr + 6) * 128);
                _mm_prefetch(pf_l as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_l.add(128) as *const i8, _MM_HINT_T0);
            }

            let sv0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(sc_base.add(lr * 16) as *const __m128i)));
            let sv1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(sc_base.add((lr + 1) * 16) as *const __m128i)));
            let mut sc = [[0.0f32; 16]; 2];
            _mm512_storeu_ps(sc[0].as_mut_ptr(), sv0);
            _mm512_storeu_ps(sc[1].as_mut_ptr(), sv1);

            let mut a0 = [_mm512_setzero_ps(); M];
            let mut a1 = [_mm512_setzero_ps(); M];
            let mut t = 0usize;
            while t < M {
                a0[t] = _mm512_mul_ps(sv0, x_sum_neg32[t]);
                a1[t] = _mm512_mul_ps(sv1, x_sum_neg32[t]);
                t += 1;
            }

            let qh0 = qh_base.add(lr * 64);
            let qh1 = qh_base.add((lr + 1) * 64);
            let ql0 = ql_base.add(lr * 128);
            let ql1 = ql_base.add((lr + 1) * 128);

            for half_idx in 0..2usize {
                for sub_half in 0..2usize {
                    let sc_idx = half_idx * 8 + sub_half;
                    let qh_off = half_idx * 32 + sub_half * 16;
                    let ql_off = half_idx * 64 + sub_half * 16;

                    let h_0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qh0.add(qh_off) as *const __m128i));
                    let h_1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qh1.add(qh_off) as *const __m128i));

                    {
                        let l0_0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(ql0.add(ql_off) as *const __m128i));
                        let l0_1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(ql1.add(ql_off) as *const __m128i));

                        let w0 = _mm512_mul_ps(_mm512_set1_ps(sc[0][sc_idx]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_and_epi32(l0_0, mask_0f), _mm512_slli_epi32(h_0, 4), mask_30, 0xF8)));
                        let w1 = _mm512_mul_ps(_mm512_set1_ps(sc[1][sc_idx]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_and_epi32(l0_1, mask_0f), _mm512_slli_epi32(h_1, 4), mask_30, 0xF8)));
                        fma2_panel::<M>(&mut a0, &mut a1, w0, w1, x_panel.k16_ptr(sc_idx));

                        let w0 = _mm512_mul_ps(_mm512_set1_ps(sc[0][sc_idx + 4]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_srli_epi32(l0_0, 4), h_0, mask_30, 0xF8)));
                        let w1 = _mm512_mul_ps(_mm512_set1_ps(sc[1][sc_idx + 4]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_srli_epi32(l0_1, 4), h_1, mask_30, 0xF8)));
                        fma2_panel::<M>(&mut a0, &mut a1, w0, w1, x_panel.k16_ptr(sc_idx + 4));
                    }
                    {
                        let l1_0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(ql0.add(ql_off + 32) as *const __m128i));
                        let l1_1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(ql1.add(ql_off + 32) as *const __m128i));

                        let w0 = _mm512_mul_ps(_mm512_set1_ps(sc[0][sc_idx + 2]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_and_epi32(l1_0, mask_0f), _mm512_slli_epi32(h_0, 2), mask_30, 0xF8)));
                        let w1 = _mm512_mul_ps(_mm512_set1_ps(sc[1][sc_idx + 2]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_and_epi32(l1_1, mask_0f), _mm512_slli_epi32(h_1, 2), mask_30, 0xF8)));
                        fma2_panel::<M>(&mut a0, &mut a1, w0, w1, x_panel.k16_ptr(sc_idx + 2));

                        let w0 = _mm512_mul_ps(_mm512_set1_ps(sc[0][sc_idx + 6]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_srli_epi32(l1_0, 4), _mm512_srli_epi32(h_0, 2), mask_30, 0xF8)));
                        let w1 = _mm512_mul_ps(_mm512_set1_ps(sc[1][sc_idx + 6]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_srli_epi32(l1_1, 4), _mm512_srli_epi32(h_1, 2), mask_30, 0xF8)));
                        fma2_panel::<M>(&mut a0, &mut a1, w0, w1, x_panel.k16_ptr(sc_idx + 6));
                    }
                }
            }

            reduce_scaled_accum_m::<M>(a0, d_arr[lr], y_acc, lr);
            reduce_scaled_accum_m::<M>(a1, d_arr[lr + 1], y_acc, lr + 1);
            lr += 2;
        }

        while lr < valid_rows {
            let sv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                sc_base.add(lr * 16) as *const __m128i,
            )));
            let mut sc = [0.0f32; 16];
            _mm512_storeu_ps(sc.as_mut_ptr(), sv);
            let mut acc = [_mm512_setzero_ps(); M];
            let mut t = 0usize;
            while t < M {
                acc[t] = _mm512_mul_ps(sv, x_sum_neg32[t]);
                t += 1;
            }
            let qh_row = qh_base.add(lr * 64);
            let ql_row = ql_base.add(lr * 128);
            for half_idx in 0..2usize {
                for sub_half in 0..2usize {
                    let sc_idx = half_idx * 8 + sub_half;
                    let l0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        ql_row.add(half_idx * 64 + sub_half * 16) as *const __m128i,
                    ));
                    let l1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        ql_row.add(half_idx * 64 + 32 + sub_half * 16) as *const __m128i,
                    ));
                    let h = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        qh_row.add(half_idx * 32 + sub_half * 16) as *const __m128i,
                    ));
                    let w0 = _mm512_mul_ps(_mm512_set1_ps(sc[sc_idx]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_and_epi32(l0, mask_0f), _mm512_slli_epi32(h, 4), mask_30, 0xF8)));
                    let w1 = _mm512_mul_ps(_mm512_set1_ps(sc[sc_idx + 2]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_and_epi32(l1, mask_0f), _mm512_slli_epi32(h, 2), mask_30, 0xF8)));
                    let w2 = _mm512_mul_ps(_mm512_set1_ps(sc[sc_idx + 4]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_srli_epi32(l0, 4), h, mask_30, 0xF8)));
                    let w3 = _mm512_mul_ps(_mm512_set1_ps(sc[sc_idx + 6]), _mm512_cvtepi32_ps(_mm512_ternarylogic_epi32(_mm512_srli_epi32(l1, 4), _mm512_srli_epi32(h, 2), mask_30, 0xF8)));
                    fma1_panel::<M>(&mut acc, w0, x_panel.k16_ptr(sc_idx));
                    fma1_panel::<M>(&mut acc, w1, x_panel.k16_ptr(sc_idx + 2));
                    fma1_panel::<M>(&mut acc, w2, x_panel.k16_ptr(sc_idx + 4));
                    fma1_panel::<M>(&mut acc, w3, x_panel.k16_ptr(sc_idx + 6));
                }
            }
            reduce_scaled_accum_m::<M>(acc, d_arr[lr], y_acc, lr);
            lr += 1;
        }
    }
}

// ============================================================================
// IQ4_XS — 4-Row Zero-Spill VPERMPS GEMV + L1D x-Packed Zero-Spill M=2..8 GEMM
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_iq4xs_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    let mut y_acc = [0.0f32; 32];
    let k_tiles = cols / 256;
    let tbytes = 4352usize;
    let lut_f32 = _mm512_loadu_ps(IQ4NL_KVALUES_F32.as_ptr());

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(256) as *const i8, _MM_HINT_T0);
        }

        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let sh_base = tile.add(64) as *const u16;
        let sl_base = tile.add(128);
        let qs_base = tile.add(256);

        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            if lr + 8 < valid_rows {
                let pf = qs_base.add((lr + 8) * 128);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(192) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(320) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(384) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(448) as *const i8, _MM_HINT_T0);
            } else if kt + 1 < k_tiles {
                let nt = tile.add(tbytes);
                let wrap_lr = (lr + 8).saturating_sub(OFLO_TILE_ROWS);
                if wrap_lr == 0 {
                    _mm_prefetch(nt as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(128) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nt.add(192) as *const i8, _MM_HINT_T0);
                }
                let pf = nt.add(256 + wrap_lr * 128);
                _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(192) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(320) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(384) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf.add(448) as *const i8, _MM_HINT_T0);
            }

            let dl0 = unpack_iq4xs_scales(d_arr[lr], *sh_base.add(lr), sl_base.add(lr * 4));
            let dl1 = unpack_iq4xs_scales(d_arr[lr + 1], *sh_base.add(lr + 1), sl_base.add((lr + 1) * 4));
            let dl2 = unpack_iq4xs_scales(d_arr[lr + 2], *sh_base.add(lr + 2), sl_base.add((lr + 2) * 4));
            let dl3 = unpack_iq4xs_scales(d_arr[lr + 3], *sh_base.add(lr + 3), sl_base.add((lr + 3) * 4));

            let q0 = qs_base.add(lr * 128);
            let q1 = qs_base.add((lr + 1) * 128);
            let q2 = qs_base.add((lr + 2) * 128);
            let q3 = qs_base.add((lr + 3) * 128);

            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();

            for sub in 0..8usize {
                let xa = _mm512_loadu_ps(x_ptr.add(sub * 32));
                let xb = _mm512_loadu_ps(x_ptr.add(sub * 32 + 16));
                macro_rules! iq4_step {
                    ($qp:ident, $dl:ident, $acc:ident) => {
                        let raw_z = _mm512_cvtepu8_epi32(_mm_loadu_si128($qp.add(sub * 16) as *const __m128i));
                        let va = _mm512_permutexvar_ps(raw_z, lut_f32);
                        let vb = _mm512_permutexvar_ps(_mm512_srli_epi32(raw_z, 4), lut_f32);
                        let p = _mm512_fmadd_ps(va, xa, _mm512_mul_ps(vb, xb));
                        $acc = _mm512_fmadd_ps(_mm512_set1_ps($dl[sub]), p, $acc);
                    };
                }
                iq4_step!(q0, dl0, a0);
                iq4_step!(q1, dl1, a1);
                iq4_step!(q2, dl2, a2);
                iq4_step!(q3, dl3, a3);
            }

            let sums4 = hsum4_zmm_ps(a0, a1, a2, a3);
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_add_ps(cur, sums4));
            lr += 4;
        }

        while lr < valid_rows {
            let dl = unpack_iq4xs_scales(d_arr[lr], *sh_base.add(lr), sl_base.add(lr * 4));
            let qrow = qs_base.add(lr * 128);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            for pair in 0..4usize {
                let s0 = pair * 2;
                let s1 = s0 + 1;
                let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(s0 * 16) as *const __m128i));
                let p0 = _mm512_fmadd_ps(
                    _mm512_permutexvar_ps(r0, lut_f32),
                    _mm512_loadu_ps(x_ptr.add(s0 * 32)),
                    _mm512_mul_ps(
                        _mm512_permutexvar_ps(_mm512_srli_epi32(r0, 4), lut_f32),
                        _mm512_loadu_ps(x_ptr.add(s0 * 32 + 16)),
                    ),
                );
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dl[s0]), p0, acc0);

                let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(s1 * 16) as *const __m128i));
                let p1 = _mm512_fmadd_ps(
                    _mm512_permutexvar_ps(r1, lut_f32),
                    _mm512_loadu_ps(x_ptr.add(s1 * 32)),
                    _mm512_mul_ps(
                        _mm512_permutexvar_ps(_mm512_srli_epi32(r1, 4), lut_f32),
                        _mm512_loadu_ps(x_ptr.add(s1 * 32 + 16)),
                    ),
                );
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(dl[s1]), p1, acc1);
            }
            y_acc[lr] += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            lr += 1;
        }
    }

    y_out.copy_from_slice(&y_acc[..valid_rows]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemm_iq4xs_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_acc: &mut [[f32; 32]; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let k_tiles = cols / 256;
    let tbytes = 4352usize;
    let lut_f32 = _mm512_loadu_ps(IQ4NL_KVALUES_F32.as_ptr());
    let mut x_panel = AlignedXPanel256::<M>::uninit();

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let k_off = kt * 256;

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(256) as *const i8, _MM_HINT_T0);
        }

        pack_x256::<M>(x_ptrs, k_off, &mut x_panel);
        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let sh_base = tile.add(64) as *const u16;
        let sl_base = tile.add(128);
        let qs_base = tile.add(256);

        let mut lr = 0usize;
        if M <= 4 {
            while lr + 4 <= valid_rows {
                if lr + 8 < valid_rows {
                    let pf = qs_base.add((lr + 8) * 128);
                    _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(256) as *const i8, _MM_HINT_T0);
                }

                let dl0 = unpack_iq4xs_scales(d_arr[lr], *sh_base.add(lr), sl_base.add(lr * 4));
                let dl1 = unpack_iq4xs_scales(d_arr[lr + 1], *sh_base.add(lr + 1), sl_base.add((lr + 1) * 4));
                let dl2 = unpack_iq4xs_scales(d_arr[lr + 2], *sh_base.add(lr + 2), sl_base.add((lr + 2) * 4));
                let dl3 = unpack_iq4xs_scales(d_arr[lr + 3], *sh_base.add(lr + 3), sl_base.add((lr + 3) * 4));
                let q0 = qs_base.add(lr * 128);
                let q1 = qs_base.add((lr + 1) * 128);
                let q2 = qs_base.add((lr + 2) * 128);
                let q3 = qs_base.add((lr + 3) * 128);
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                let mut a2 = [_mm512_setzero_ps(); M];
                let mut a3 = [_mm512_setzero_ps(); M];

                for sub in 0..8usize {
                    let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(sub * 16) as *const __m128i));
                    let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(sub * 16) as *const __m128i));
                    let r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q2.add(sub * 16) as *const __m128i));
                    let r3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q3.add(sub * 16) as *const __m128i));
                    let s0 = _mm512_set1_ps(dl0[sub]);
                    let s1 = _mm512_set1_ps(dl1[sub]);
                    let s2 = _mm512_set1_ps(dl2[sub]);
                    let s3 = _mm512_set1_ps(dl3[sub]);

                    let w0a = _mm512_mul_ps(s0, _mm512_permutexvar_ps(r0, lut_f32));
                    let w1a = _mm512_mul_ps(s1, _mm512_permutexvar_ps(r1, lut_f32));
                    let w2a = _mm512_mul_ps(s2, _mm512_permutexvar_ps(r2, lut_f32));
                    let w3a = _mm512_mul_ps(s3, _mm512_permutexvar_ps(r3, lut_f32));
                    fma4_panel::<M>(&mut a0, &mut a1, &mut a2, &mut a3, w0a, w1a, w2a, w3a, x_panel.k16_ptr(sub * 2));

                    let w0b = _mm512_mul_ps(s0, _mm512_permutexvar_ps(_mm512_srli_epi32(r0, 4), lut_f32));
                    let w1b = _mm512_mul_ps(s1, _mm512_permutexvar_ps(_mm512_srli_epi32(r1, 4), lut_f32));
                    let w2b = _mm512_mul_ps(s2, _mm512_permutexvar_ps(_mm512_srli_epi32(r2, 4), lut_f32));
                    let w3b = _mm512_mul_ps(s3, _mm512_permutexvar_ps(_mm512_srli_epi32(r3, 4), lut_f32));
                    fma4_panel::<M>(&mut a0, &mut a1, &mut a2, &mut a3, w0b, w1b, w2b, w3b, x_panel.k16_ptr(sub * 2 + 1));
                }

                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                reduce_and_accum_m::<M>(a2, y_acc, lr + 2);
                reduce_and_accum_m::<M>(a3, y_acc, lr + 3);
                lr += 4;
            }
        } else {
            while lr + 2 <= valid_rows {
                if lr + 6 < valid_rows {
                    let pf = qs_base.add((lr + 6) * 128);
                    _mm_prefetch(pf as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pf.add(128) as *const i8, _MM_HINT_T0);
                }
                let dl0 = unpack_iq4xs_scales(d_arr[lr], *sh_base.add(lr), sl_base.add(lr * 4));
                let dl1 = unpack_iq4xs_scales(d_arr[lr + 1], *sh_base.add(lr + 1), sl_base.add((lr + 1) * 4));
                let q0 = qs_base.add(lr * 128);
                let q1 = qs_base.add((lr + 1) * 128);
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];

                for sub in 0..8usize {
                    let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(sub * 16) as *const __m128i));
                    let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(sub * 16) as *const __m128i));
                    let s0 = _mm512_set1_ps(dl0[sub]);
                    let s1 = _mm512_set1_ps(dl1[sub]);
                    let w0a = _mm512_mul_ps(s0, _mm512_permutexvar_ps(r0, lut_f32));
                    let w1a = _mm512_mul_ps(s1, _mm512_permutexvar_ps(r1, lut_f32));
                    fma2_panel::<M>(&mut a0, &mut a1, w0a, w1a, x_panel.k16_ptr(sub * 2));

                    let w0b = _mm512_mul_ps(s0, _mm512_permutexvar_ps(_mm512_srli_epi32(r0, 4), lut_f32));
                    let w1b = _mm512_mul_ps(s1, _mm512_permutexvar_ps(_mm512_srli_epi32(r1, 4), lut_f32));
                    fma2_panel::<M>(&mut a0, &mut a1, w0b, w1b, x_panel.k16_ptr(sub * 2 + 1));
                }
                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                lr += 2;
            }
        }

        while lr < valid_rows {
            let dl = unpack_iq4xs_scales(d_arr[lr], *sh_base.add(lr), sl_base.add(lr * 4));
            let qrow = qs_base.add(lr * 128);
            let mut acc = [_mm512_setzero_ps(); M];
            for (sub, &dl_sub) in dl.iter().enumerate() {
                let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(sub * 16) as *const __m128i));
                let s = _mm512_set1_ps(dl_sub);
                let wa = _mm512_mul_ps(s, _mm512_permutexvar_ps(raw, lut_f32));
                let wb = _mm512_mul_ps(s, _mm512_permutexvar_ps(_mm512_srli_epi32(raw, 4), lut_f32));
                fma1_panel::<M>(&mut acc, wa, x_panel.k16_ptr(sub * 2));
                fma1_panel::<M>(&mut acc, wb, x_panel.k16_ptr(sub * 2 + 1));
            }
            reduce_and_accum_m::<M>(acc, y_acc, lr);
            lr += 1;
        }
    }
}

// ============================================================================
// IQ4_NL — 2x kt-Paired 4-Row VPERMPS GEMV + L1D x-Packed Zero-Spill M=2..8 GEMM
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_iq4nl_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    let mut y_acc = [0.0f32; 32];
    let k_tiles = cols / 128;
    let tbytes = 2304usize;
    let lut_f32 = _mm512_loadu_ps(IQ4NL_KVALUES_F32.as_ptr());

    macro_rules! iq4nl_tile_4rows {
        ($tile:expr, $xp:expr, $lr:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
            let d16 = load_f16x16_to_f32(($tile as *const u16).add($lr * 4));
            let qs_base = $tile.add(256);
            let q0 = qs_base.add($lr * 64);
            let q1 = qs_base.add(($lr + 1) * 64);
            let q2 = qs_base.add(($lr + 2) * 64);
            let q3 = qs_base.add(($lr + 3) * 64);

            for sub in 0..4usize {
                let xa = _mm512_loadu_ps($xp.add(sub * 32));
                let xb = _mm512_loadu_ps($xp.add(sub * 32 + 16));
                let off = sub * 16;

                let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(off) as *const __m128i));
                let p0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(r0, lut_f32), xa, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(r0, 4), lut_f32), xb));
                $a0 = _mm512_fmadd_ps(_mm512_set1_ps(d16[sub]), p0, $a0);

                let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(off) as *const __m128i));
                let p1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(r1, lut_f32), xa, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(r1, 4), lut_f32), xb));
                $a1 = _mm512_fmadd_ps(_mm512_set1_ps(d16[4 + sub]), p1, $a1);

                let r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q2.add(off) as *const __m128i));
                let p2 = _mm512_fmadd_ps(_mm512_permutexvar_ps(r2, lut_f32), xa, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(r2, 4), lut_f32), xb));
                $a2 = _mm512_fmadd_ps(_mm512_set1_ps(d16[8 + sub]), p2, $a2);

                let r3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q3.add(off) as *const __m128i));
                let p3 = _mm512_fmadd_ps(_mm512_permutexvar_ps(r3, lut_f32), xa, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(r3, 4), lut_f32), xb));
                $a3 = _mm512_fmadd_ps(_mm512_set1_ps(d16[12 + sub]), p3, $a3);
            }
        }};
    }

    let mut kt = 0usize;
    while kt + 2 <= k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let t1 = t0.add(tbytes);
        let x0 = x.as_ptr().add(kt * 128);
        let x1 = x0.add(128);

        if kt + 2 < k_tiles {
            let nt = t1.add(tbytes);
            _mm_prefetch(nt as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes + 256) as *const i8, _MM_HINT_T0);
        }

        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            if lr + 12 < valid_rows {
                let pf0 = t0.add(256 + (lr + 12) * 64);
                let pf1 = t1.add(256 + (lr + 12) * 64);
                _mm_prefetch(pf0 as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf0.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf1 as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf1.add(128) as *const i8, _MM_HINT_T0);
            }
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            iq4nl_tile_4rows!(t0, x0, lr, a0, a1, a2, a3);
            iq4nl_tile_4rows!(t1, x1, lr, a0, a1, a2, a3);
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_add_ps(cur, hsum4_zmm_ps(a0, a1, a2, a3)));
            lr += 4;
        }
        while lr < valid_rows {
            let mut acc = _mm512_setzero_ps();
            for (tile, xp) in [(t0, x0), (t1, x1)] {
                let d4 = load_f16x4_to_f32((tile as *const u16).add(lr * 4));
                let qrow = tile.add(256 + lr * 64);
                for (sub, &d_sub) in d4.iter().enumerate() {
                    let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(sub * 16) as *const __m128i));
                    let p = _mm512_fmadd_ps(
                        _mm512_permutexvar_ps(raw, lut_f32),
                        _mm512_loadu_ps(xp.add(sub * 32)),
                        _mm512_mul_ps(
                            _mm512_permutexvar_ps(_mm512_srli_epi32(raw, 4), lut_f32),
                            _mm512_loadu_ps(xp.add(sub * 32 + 16)),
                        ),
                    );
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(d_sub), p, acc);
                }
            }
            y_acc[lr] += _mm512_reduce_add_ps(acc);
            lr += 1;
        }
        kt += 2;
    }

    while kt < k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let x0 = x.as_ptr().add(kt * 128);
        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            iq4nl_tile_4rows!(t0, x0, lr, a0, a1, a2, a3);
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_add_ps(cur, hsum4_zmm_ps(a0, a1, a2, a3)));
            lr += 4;
        }
        while lr < valid_rows {
            let d4 = load_f16x4_to_f32((t0 as *const u16).add(lr * 4));
            let qrow = t0.add(256 + lr * 64);
            let mut acc = _mm512_setzero_ps();
            for (sub, &d_sub) in d4.iter().enumerate() {
                let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(sub * 16) as *const __m128i));
                let p = _mm512_fmadd_ps(
                    _mm512_permutexvar_ps(raw, lut_f32),
                    _mm512_loadu_ps(x0.add(sub * 32)),
                    _mm512_mul_ps(
                        _mm512_permutexvar_ps(_mm512_srli_epi32(raw, 4), lut_f32),
                        _mm512_loadu_ps(x0.add(sub * 32 + 16)),
                    ),
                );
                acc = _mm512_fmadd_ps(_mm512_set1_ps(d_sub), p, acc);
            }
            y_acc[lr] += _mm512_reduce_add_ps(acc);
            lr += 1;
        }
        kt += 1;
    }

    y_out.copy_from_slice(&y_acc[..valid_rows]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemm_iq4nl_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_acc: &mut [[f32; 32]; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let k_tiles = cols / 128;
    let tbytes = 2304usize;
    let lut_f32 = _mm512_loadu_ps(IQ4NL_KVALUES_F32.as_ptr());
    let mut x_panel256 = AlignedXPanel256::<M>::uninit();

    macro_rules! iq4nl_gemm_tile_4rows {
        ($tile:expr, $lr:expr, $k16_base:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
            let d16 = load_f16x16_to_f32(($tile as *const u16).add($lr * 4));
            let qs_base = $tile.add(256);
            let q0 = qs_base.add($lr * 64);
            let q1 = qs_base.add(($lr + 1) * 64);
            let q2 = qs_base.add(($lr + 2) * 64);
            let q3 = qs_base.add(($lr + 3) * 64);
            for sub in 0..4usize {
                let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(sub * 16) as *const __m128i));
                let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(sub * 16) as *const __m128i));
                let r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q2.add(sub * 16) as *const __m128i));
                let r3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q3.add(sub * 16) as *const __m128i));
                let s0 = _mm512_set1_ps(d16[sub]);
                let s1 = _mm512_set1_ps(d16[4 + sub]);
                let s2 = _mm512_set1_ps(d16[8 + sub]);
                let s3 = _mm512_set1_ps(d16[12 + sub]);
                fma4_panel::<M>(
                    &mut $a0, &mut $a1, &mut $a2, &mut $a3,
                    _mm512_mul_ps(s0, _mm512_permutexvar_ps(r0, lut_f32)),
                    _mm512_mul_ps(s1, _mm512_permutexvar_ps(r1, lut_f32)),
                    _mm512_mul_ps(s2, _mm512_permutexvar_ps(r2, lut_f32)),
                    _mm512_mul_ps(s3, _mm512_permutexvar_ps(r3, lut_f32)),
                    x_panel256.k16_ptr($k16_base + sub * 2),
                );
                fma4_panel::<M>(
                    &mut $a0, &mut $a1, &mut $a2, &mut $a3,
                    _mm512_mul_ps(s0, _mm512_permutexvar_ps(_mm512_srli_epi32(r0, 4), lut_f32)),
                    _mm512_mul_ps(s1, _mm512_permutexvar_ps(_mm512_srli_epi32(r1, 4), lut_f32)),
                    _mm512_mul_ps(s2, _mm512_permutexvar_ps(_mm512_srli_epi32(r2, 4), lut_f32)),
                    _mm512_mul_ps(s3, _mm512_permutexvar_ps(_mm512_srli_epi32(r3, 4), lut_f32)),
                    x_panel256.k16_ptr($k16_base + sub * 2 + 1),
                );
            }
        }};
    }

    macro_rules! iq4nl_gemm_tile_2rows {
        ($tile:expr, $lr:expr, $k16_base:expr, $a0:ident, $a1:ident) => {{
            let d0 = load_f16x4_to_f32(($tile as *const u16).add($lr * 4));
            let d1 = load_f16x4_to_f32(($tile as *const u16).add(($lr + 1) * 4));
            let qs_base = $tile.add(256);
            let q0 = qs_base.add($lr * 64);
            let q1 = qs_base.add(($lr + 1) * 64);
            for sub in 0..4usize {
                let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(sub * 16) as *const __m128i));
                let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(sub * 16) as *const __m128i));
                let s0 = _mm512_set1_ps(d0[sub]);
                let s1 = _mm512_set1_ps(d1[sub]);
                fma2_panel::<M>(
                    &mut $a0, &mut $a1,
                    _mm512_mul_ps(s0, _mm512_permutexvar_ps(r0, lut_f32)),
                    _mm512_mul_ps(s1, _mm512_permutexvar_ps(r1, lut_f32)),
                    x_panel256.k16_ptr($k16_base + sub * 2),
                );
                fma2_panel::<M>(
                    &mut $a0, &mut $a1,
                    _mm512_mul_ps(s0, _mm512_permutexvar_ps(_mm512_srli_epi32(r0, 4), lut_f32)),
                    _mm512_mul_ps(s1, _mm512_permutexvar_ps(_mm512_srli_epi32(r1, 4), lut_f32)),
                    x_panel256.k16_ptr($k16_base + sub * 2 + 1),
                );
            }
        }};
    }

    let mut kt = 0usize;
    while kt + 2 <= k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let t1 = t0.add(tbytes);
        if kt + 2 < k_tiles {
            let nt = t1.add(tbytes);
            _mm_prefetch(nt as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes + 256) as *const i8, _MM_HINT_T0);
        }
        pack_x256::<M>(x_ptrs, kt * 128, &mut x_panel256);

        let mut lr = 0usize;
        if M <= 4 {
            while lr + 4 <= valid_rows {
                if lr + 12 < valid_rows {
                    _mm_prefetch(t0.add(256 + (lr + 12) * 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(t1.add(256 + (lr + 12) * 64) as *const i8, _MM_HINT_T0);
                }
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                let mut a2 = [_mm512_setzero_ps(); M];
                let mut a3 = [_mm512_setzero_ps(); M];
                iq4nl_gemm_tile_4rows!(t0, lr, 0, a0, a1, a2, a3);
                iq4nl_gemm_tile_4rows!(t1, lr, 8, a0, a1, a2, a3);
                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                reduce_and_accum_m::<M>(a2, y_acc, lr + 2);
                reduce_and_accum_m::<M>(a3, y_acc, lr + 3);
                lr += 4;
            }
        } else {
            while lr + 2 <= valid_rows {
                if lr + 10 < valid_rows {
                    _mm_prefetch(t0.add(256 + (lr + 10) * 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(t1.add(256 + (lr + 10) * 64) as *const i8, _MM_HINT_T0);
                }
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                iq4nl_gemm_tile_2rows!(t0, lr, 0, a0, a1);
                iq4nl_gemm_tile_2rows!(t1, lr, 8, a0, a1);
                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                lr += 2;
            }
        }
        while lr < valid_rows {
            let mut acc = [_mm512_setzero_ps(); M];
            for (tile, k16_base) in [(t0, 0usize), (t1, 8usize)] {
                let d4 = load_f16x4_to_f32((tile as *const u16).add(lr * 4));
                let qrow = tile.add(256 + lr * 64);
                for (sub, &d_sub) in d4.iter().enumerate() {
                    let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(sub * 16) as *const __m128i));
                    let s = _mm512_set1_ps(d_sub);
                    fma1_panel::<M>(&mut acc, _mm512_mul_ps(s, _mm512_permutexvar_ps(raw, lut_f32)), x_panel256.k16_ptr(k16_base + sub * 2));
                    fma1_panel::<M>(&mut acc, _mm512_mul_ps(s, _mm512_permutexvar_ps(_mm512_srli_epi32(raw, 4), lut_f32)), x_panel256.k16_ptr(k16_base + sub * 2 + 1));
                }
            }
            reduce_and_accum_m::<M>(acc, y_acc, lr);
            lr += 1;
        }
        kt += 2;
    }

    if kt < k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let mut x_panel = AlignedXPanel128::<M>::uninit();
        pack_x128::<M>(x_ptrs, kt * 128, &mut x_panel);
        let d_base = t0 as *const u16;
        let qs_base = t0.add(256);
        let mut lr = 0usize;
        while lr < valid_rows {
            let d4 = load_f16x4_to_f32(d_base.add(lr * 4));
            let qrow = qs_base.add(lr * 64);
            let mut acc = [_mm512_setzero_ps(); M];
            for (sub, &d_sub) in d4.iter().enumerate() {
                let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(sub * 16) as *const __m128i));
                let s = _mm512_set1_ps(d_sub);
                fma1_panel::<M>(&mut acc, _mm512_mul_ps(s, _mm512_permutexvar_ps(raw, lut_f32)), x_panel.k16_ptr(sub * 2));
                fma1_panel::<M>(&mut acc, _mm512_mul_ps(s, _mm512_permutexvar_ps(_mm512_srli_epi32(raw, 4), lut_f32)), x_panel.k16_ptr(sub * 2 + 1));
            }
            reduce_and_accum_m::<M>(acc, y_acc, lr);
            lr += 1;
        }
    }
}

// ============================================================================
// MXFP4 — 2x kt-Paired 4-Row VPERMPS + E8M0 GEMV + L1D x-Packed Zero-Spill M=2..8
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_mxfp4_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    let mut y_acc = [0.0f32; 32];
    let k_tiles = cols / 128;
    let tbytes = 2176usize;
    let lut_f32 = _mm512_loadu_ps(MXFP4_KVALUES_F32.as_ptr());

    macro_rules! mxfp4_tile_4rows {
        ($tile:expr, $xp:expr, $lr:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
            let d16 = load_e8m0x16_to_f32_half($tile.add($lr * 4));
            let qs_base = $tile.add(128);
            let q0 = qs_base.add($lr * 64);
            let q1 = qs_base.add(($lr + 1) * 64);
            let q2 = qs_base.add(($lr + 2) * 64);
            let q3 = qs_base.add(($lr + 3) * 64);

            for sub in 0..4usize {
                let xa = _mm512_loadu_ps($xp.add(sub * 32));
                let xb = _mm512_loadu_ps($xp.add(sub * 32 + 16));
                let off = sub * 16;

                let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(off) as *const __m128i));
                let p0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(r0, lut_f32), xa, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(r0, 4), lut_f32), xb));
                $a0 = _mm512_fmadd_ps(_mm512_set1_ps(d16[sub]), p0, $a0);

                let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(off) as *const __m128i));
                let p1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(r1, lut_f32), xa, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(r1, 4), lut_f32), xb));
                $a1 = _mm512_fmadd_ps(_mm512_set1_ps(d16[4 + sub]), p1, $a1);

                let r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q2.add(off) as *const __m128i));
                let p2 = _mm512_fmadd_ps(_mm512_permutexvar_ps(r2, lut_f32), xa, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(r2, 4), lut_f32), xb));
                $a2 = _mm512_fmadd_ps(_mm512_set1_ps(d16[8 + sub]), p2, $a2);

                let r3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q3.add(off) as *const __m128i));
                let p3 = _mm512_fmadd_ps(_mm512_permutexvar_ps(r3, lut_f32), xa, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(r3, 4), lut_f32), xb));
                $a3 = _mm512_fmadd_ps(_mm512_set1_ps(d16[12 + sub]), p3, $a3);
            }
        }};
    }

    let mut kt = 0usize;
    while kt + 2 <= k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let t1 = t0.add(tbytes);
        let x0 = x.as_ptr().add(kt * 128);
        let x1 = x0.add(128);

        if kt + 2 < k_tiles {
            let nt = t1.add(tbytes);
            _mm_prefetch(nt as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes + 128) as *const i8, _MM_HINT_T0);
        }

        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            if lr + 12 < valid_rows {
                let pf0 = t0.add(128 + (lr + 12) * 64);
                let pf1 = t1.add(128 + (lr + 12) * 64);
                _mm_prefetch(pf0 as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf0.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf1 as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf1.add(128) as *const i8, _MM_HINT_T0);
            }
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            mxfp4_tile_4rows!(t0, x0, lr, a0, a1, a2, a3);
            mxfp4_tile_4rows!(t1, x1, lr, a0, a1, a2, a3);
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_add_ps(cur, hsum4_zmm_ps(a0, a1, a2, a3)));
            lr += 4;
        }
        while lr < valid_rows {
            let mut acc = _mm512_setzero_ps();
            for (tile, xp) in [(t0, x0), (t1, x1)] {
                let erow = tile.add(lr * 4);
                let qrow = tile.add(128 + lr * 64);
                for sub in 0..4usize {
                    let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(sub * 16) as *const __m128i));
                    let p = _mm512_fmadd_ps(
                        _mm512_permutexvar_ps(raw, lut_f32),
                        _mm512_loadu_ps(xp.add(sub * 32)),
                        _mm512_mul_ps(
                            _mm512_permutexvar_ps(_mm512_srli_epi32(raw, 4), lut_f32),
                            _mm512_loadu_ps(xp.add(sub * 32 + 16)),
                        ),
                    );
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(crate::e8m0_to_f32_half(*erow.add(sub))), p, acc);
                }
            }
            y_acc[lr] += _mm512_reduce_add_ps(acc);
            lr += 1;
        }
        kt += 2;
    }

    while kt < k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let x0 = x.as_ptr().add(kt * 128);
        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            mxfp4_tile_4rows!(t0, x0, lr, a0, a1, a2, a3);
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_add_ps(cur, hsum4_zmm_ps(a0, a1, a2, a3)));
            lr += 4;
        }
        while lr < valid_rows {
            let erow = t0.add(lr * 4);
            let qrow = t0.add(128 + lr * 64);
            let mut acc = _mm512_setzero_ps();
            for sub in 0..4usize {
                let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(sub * 16) as *const __m128i));
                let p = _mm512_fmadd_ps(
                    _mm512_permutexvar_ps(raw, lut_f32),
                    _mm512_loadu_ps(x0.add(sub * 32)),
                    _mm512_mul_ps(
                        _mm512_permutexvar_ps(_mm512_srli_epi32(raw, 4), lut_f32),
                        _mm512_loadu_ps(x0.add(sub * 32 + 16)),
                    ),
                );
                acc = _mm512_fmadd_ps(_mm512_set1_ps(crate::e8m0_to_f32_half(*erow.add(sub))), p, acc);
            }
            y_acc[lr] += _mm512_reduce_add_ps(acc);
            lr += 1;
        }
        kt += 1;
    }

    y_out.copy_from_slice(&y_acc[..valid_rows]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemm_mxfp4_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_acc: &mut [[f32; 32]; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let k_tiles = cols / 128;
    let tbytes = 2176usize;
    let lut_f32 = _mm512_loadu_ps(MXFP4_KVALUES_F32.as_ptr());
    let mut x_panel256 = AlignedXPanel256::<M>::uninit();

    macro_rules! mxfp4_gemm_tile_4rows {
        ($tile:expr, $lr:expr, $k16_base:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
            let d16 = load_e8m0x16_to_f32_half($tile.add($lr * 4));
            let qs_base = $tile.add(128);
            let q0 = qs_base.add($lr * 64);
            let q1 = qs_base.add(($lr + 1) * 64);
            let q2 = qs_base.add(($lr + 2) * 64);
            let q3 = qs_base.add(($lr + 3) * 64);
            for sub in 0..4usize {
                let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(sub * 16) as *const __m128i));
                let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(sub * 16) as *const __m128i));
                let r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q2.add(sub * 16) as *const __m128i));
                let r3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q3.add(sub * 16) as *const __m128i));
                let s0 = _mm512_set1_ps(d16[sub]);
                let s1 = _mm512_set1_ps(d16[4 + sub]);
                let s2 = _mm512_set1_ps(d16[8 + sub]);
                let s3 = _mm512_set1_ps(d16[12 + sub]);
                fma4_panel::<M>(
                    &mut $a0, &mut $a1, &mut $a2, &mut $a3,
                    _mm512_mul_ps(s0, _mm512_permutexvar_ps(r0, lut_f32)),
                    _mm512_mul_ps(s1, _mm512_permutexvar_ps(r1, lut_f32)),
                    _mm512_mul_ps(s2, _mm512_permutexvar_ps(r2, lut_f32)),
                    _mm512_mul_ps(s3, _mm512_permutexvar_ps(r3, lut_f32)),
                    x_panel256.k16_ptr($k16_base + sub * 2),
                );
                fma4_panel::<M>(
                    &mut $a0, &mut $a1, &mut $a2, &mut $a3,
                    _mm512_mul_ps(s0, _mm512_permutexvar_ps(_mm512_srli_epi32(r0, 4), lut_f32)),
                    _mm512_mul_ps(s1, _mm512_permutexvar_ps(_mm512_srli_epi32(r1, 4), lut_f32)),
                    _mm512_mul_ps(s2, _mm512_permutexvar_ps(_mm512_srli_epi32(r2, 4), lut_f32)),
                    _mm512_mul_ps(s3, _mm512_permutexvar_ps(_mm512_srli_epi32(r3, 4), lut_f32)),
                    x_panel256.k16_ptr($k16_base + sub * 2 + 1),
                );
            }
        }};
    }

    macro_rules! mxfp4_gemm_tile_2rows {
        ($tile:expr, $lr:expr, $k16_base:expr, $a0:ident, $a1:ident) => {{
            let d16 = load_e8m0x16_to_f32_half($tile.add($lr * 4));
            let qs_base = $tile.add(128);
            let q0 = qs_base.add($lr * 64);
            let q1 = qs_base.add(($lr + 1) * 64);
            for sub in 0..4usize {
                let r0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q0.add(sub * 16) as *const __m128i));
                let r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(q1.add(sub * 16) as *const __m128i));
                let s0 = _mm512_set1_ps(d16[sub]);
                let s1 = _mm512_set1_ps(d16[4 + sub]);
                fma2_panel::<M>(
                    &mut $a0, &mut $a1,
                    _mm512_mul_ps(s0, _mm512_permutexvar_ps(r0, lut_f32)),
                    _mm512_mul_ps(s1, _mm512_permutexvar_ps(r1, lut_f32)),
                    x_panel256.k16_ptr($k16_base + sub * 2),
                );
                fma2_panel::<M>(
                    &mut $a0, &mut $a1,
                    _mm512_mul_ps(s0, _mm512_permutexvar_ps(_mm512_srli_epi32(r0, 4), lut_f32)),
                    _mm512_mul_ps(s1, _mm512_permutexvar_ps(_mm512_srli_epi32(r1, 4), lut_f32)),
                    x_panel256.k16_ptr($k16_base + sub * 2 + 1),
                );
            }
        }};
    }

    let mut kt = 0usize;
    while kt + 2 <= k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let t1 = t0.add(tbytes);
        if kt + 2 < k_tiles {
            let nt = t1.add(tbytes);
            _mm_prefetch(nt as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes + 128) as *const i8, _MM_HINT_T0);
        }
        pack_x256::<M>(x_ptrs, kt * 128, &mut x_panel256);

        let mut lr = 0usize;
        if M <= 4 {
            while lr + 4 <= valid_rows {
                if lr + 12 < valid_rows {
                    _mm_prefetch(t0.add(128 + (lr + 12) * 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(t1.add(128 + (lr + 12) * 64) as *const i8, _MM_HINT_T0);
                }
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                let mut a2 = [_mm512_setzero_ps(); M];
                let mut a3 = [_mm512_setzero_ps(); M];
                mxfp4_gemm_tile_4rows!(t0, lr, 0, a0, a1, a2, a3);
                mxfp4_gemm_tile_4rows!(t1, lr, 8, a0, a1, a2, a3);
                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                reduce_and_accum_m::<M>(a2, y_acc, lr + 2);
                reduce_and_accum_m::<M>(a3, y_acc, lr + 3);
                lr += 4;
            }
        } else {
            while lr + 2 <= valid_rows {
                if lr + 10 < valid_rows {
                    _mm_prefetch(t0.add(128 + (lr + 10) * 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(t1.add(128 + (lr + 10) * 64) as *const i8, _MM_HINT_T0);
                }
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                mxfp4_gemm_tile_2rows!(t0, lr, 0, a0, a1);
                mxfp4_gemm_tile_2rows!(t1, lr, 8, a0, a1);
                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                lr += 2;
            }
        }
        while lr < valid_rows {
            let mut acc = [_mm512_setzero_ps(); M];
            for (tile, k16_base) in [(t0, 0usize), (t1, 8usize)] {
                let erow = tile.add(lr * 4);
                let qrow = tile.add(128 + lr * 64);
                for sub in 0..4usize {
                    let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(sub * 16) as *const __m128i));
                    let s = _mm512_set1_ps(crate::e8m0_to_f32_half(*erow.add(sub)));
                    fma1_panel::<M>(&mut acc, _mm512_mul_ps(s, _mm512_permutexvar_ps(raw, lut_f32)), x_panel256.k16_ptr(k16_base + sub * 2));
                    fma1_panel::<M>(&mut acc, _mm512_mul_ps(s, _mm512_permutexvar_ps(_mm512_srli_epi32(raw, 4), lut_f32)), x_panel256.k16_ptr(k16_base + sub * 2 + 1));
                }
            }
            reduce_and_accum_m::<M>(acc, y_acc, lr);
            lr += 1;
        }
        kt += 2;
    }

    if kt < k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let mut x_panel = AlignedXPanel128::<M>::uninit();
        pack_x128::<M>(x_ptrs, kt * 128, &mut x_panel);
        let e_base = t0;
        let qs_base = t0.add(128);
        let mut lr = 0usize;
        while lr < valid_rows {
            let erow = e_base.add(lr * 4);
            let qrow = qs_base.add(lr * 64);
            let mut acc = [_mm512_setzero_ps(); M];
            for sub in 0..4usize {
                let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(qrow.add(sub * 16) as *const __m128i));
                let s = _mm512_set1_ps(crate::e8m0_to_f32_half(*erow.add(sub)));
                fma1_panel::<M>(&mut acc, _mm512_mul_ps(s, _mm512_permutexvar_ps(raw, lut_f32)), x_panel.k16_ptr(sub * 2));
                fma1_panel::<M>(&mut acc, _mm512_mul_ps(s, _mm512_permutexvar_ps(_mm512_srli_epi32(raw, 4), lut_f32)), x_panel.k16_ptr(sub * 2 + 1));
            }
            reduce_and_accum_m::<M>(acc, y_acc, lr);
            lr += 1;
        }
    }
}

// ============================================================================
// NVFP4 — 4-Row Zero-Spill GEMV + L1D x-Packed Zero-Spill M=2..8 Batched GEMM
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline]
unsafe fn decode_nvfp4_sub16_avx512(
    q8_ptr: *const u8,
    lut_f32: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let q8 = _mm_loadl_epi64(q8_ptr as *const __m128i);
    let lo8 = _mm256_cvtepu8_epi32(q8);
    let hi8 = _mm256_srli_epi32(lo8, 4);
    let idx16 = _mm512_inserti64x4(_mm512_castsi256_si512(lo8), hi8, 1);
    _mm512_permutexvar_ps(idx16, lut_f32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_nvfp4_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    let mut y_acc = [0.0f32; 32];
    let k_tiles = cols / 128;
    let tbytes = 2304usize;
    let lut_f32 = _mm512_loadu_ps(MXFP4_KVALUES_F32.as_ptr());

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        if kt + 1 < k_tiles {
            let next = tile.add(tbytes);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(256) as *const i8, _MM_HINT_T0);
        }
        let xp = x.as_ptr().add(kt * 128);
        let qs_base = tile.add(256);

        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let d0 = tile.add(lr * 8);
            let d1 = tile.add((lr + 1) * 8);
            let d2 = tile.add((lr + 2) * 8);
            let d3 = tile.add((lr + 3) * 8);
            let q0 = qs_base.add(lr * 64);
            let q1 = qs_base.add((lr + 1) * 64);
            let q2 = qs_base.add((lr + 2) * 64);
            let q3 = qs_base.add((lr + 3) * 64);

            for sb in 0..8usize {
                let xv = _mm512_loadu_ps(xp.add(sb * 16));
                let off = sb * 8;
                let s0 = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*d0.add(sb)) * 0.5);
                let s1 = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*d1.add(sb)) * 0.5);
                let s2 = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*d2.add(sb)) * 0.5);
                let s3 = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*d3.add(sb)) * 0.5);
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(s0, decode_nvfp4_sub16_avx512(q0.add(off), lut_f32)), xv, a0);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(s1, decode_nvfp4_sub16_avx512(q1.add(off), lut_f32)), xv, a1);
                a2 = _mm512_fmadd_ps(_mm512_mul_ps(s2, decode_nvfp4_sub16_avx512(q2.add(off), lut_f32)), xv, a2);
                a3 = _mm512_fmadd_ps(_mm512_mul_ps(s3, decode_nvfp4_sub16_avx512(q3.add(off), lut_f32)), xv, a3);
            }
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_add_ps(cur, hsum4_zmm_ps(a0, a1, a2, a3)));
            lr += 4;
        }
        while lr < valid_rows {
            let mut acc = _mm512_setzero_ps();
            let drow = tile.add(lr * 8);
            let qrow = qs_base.add(lr * 64);
            for sb in 0..8usize {
                let xv = _mm512_loadu_ps(xp.add(sb * 16));
                let sv = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*drow.add(sb)) * 0.5);
                acc = _mm512_fmadd_ps(_mm512_mul_ps(sv, decode_nvfp4_sub16_avx512(qrow.add(sb * 8), lut_f32)), xv, acc);
            }
            y_acc[lr] += _mm512_reduce_add_ps(acc);
            lr += 1;
        }
    }
    y_out.copy_from_slice(&y_acc[..valid_rows]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemm_nvfp4_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_acc: &mut [[f32; 32]; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let k_tiles = cols / 128;
    let tbytes = 2304usize;
    let lut_f32 = _mm512_loadu_ps(MXFP4_KVALUES_F32.as_ptr());
    let mut x_panel = AlignedXPanel128::<M>::uninit();

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        if kt + 1 < k_tiles {
            let next = tile.add(tbytes);
            _mm_prefetch(next as *const i8, _MM_HINT_T0);
            _mm_prefetch(next.add(256) as *const i8, _MM_HINT_T0);
        }
        pack_x128::<M>(x_ptrs, kt * 128, &mut x_panel);
        let qs_base = tile.add(256);

        let mut lr = 0usize;
        if M <= 4 {
            while lr + 4 <= valid_rows {
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                let mut a2 = [_mm512_setzero_ps(); M];
                let mut a3 = [_mm512_setzero_ps(); M];
                let d0 = tile.add(lr * 8);
                let d1 = tile.add((lr + 1) * 8);
                let d2 = tile.add((lr + 2) * 8);
                let d3 = tile.add((lr + 3) * 8);
                let q0 = qs_base.add(lr * 64);
                let q1 = qs_base.add((lr + 1) * 64);
                let q2 = qs_base.add((lr + 2) * 64);
                let q3 = qs_base.add((lr + 3) * 64);
                for sb in 0..8usize {
                    let off = sb * 8;
                    let s0 = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*d0.add(sb)) * 0.5);
                    let s1 = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*d1.add(sb)) * 0.5);
                    let s2 = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*d2.add(sb)) * 0.5);
                    let s3 = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*d3.add(sb)) * 0.5);
                    fma4_panel::<M>(
                        &mut a0, &mut a1, &mut a2, &mut a3,
                        _mm512_mul_ps(s0, decode_nvfp4_sub16_avx512(q0.add(off), lut_f32)),
                        _mm512_mul_ps(s1, decode_nvfp4_sub16_avx512(q1.add(off), lut_f32)),
                        _mm512_mul_ps(s2, decode_nvfp4_sub16_avx512(q2.add(off), lut_f32)),
                        _mm512_mul_ps(s3, decode_nvfp4_sub16_avx512(q3.add(off), lut_f32)),
                        x_panel.k16_ptr(sb),
                    );
                }
                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                reduce_and_accum_m::<M>(a2, y_acc, lr + 2);
                reduce_and_accum_m::<M>(a3, y_acc, lr + 3);
                lr += 4;
            }
        } else {
            while lr + 2 <= valid_rows {
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                let d0 = tile.add(lr * 8);
                let d1 = tile.add((lr + 1) * 8);
                let q0 = qs_base.add(lr * 64);
                let q1 = qs_base.add((lr + 1) * 64);
                for sb in 0..8usize {
                    let off = sb * 8;
                    let s0 = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*d0.add(sb)) * 0.5);
                    let s1 = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*d1.add(sb)) * 0.5);
                    fma2_panel::<M>(
                        &mut a0, &mut a1,
                        _mm512_mul_ps(s0, decode_nvfp4_sub16_avx512(q0.add(off), lut_f32)),
                        _mm512_mul_ps(s1, decode_nvfp4_sub16_avx512(q1.add(off), lut_f32)),
                        x_panel.k16_ptr(sb),
                    );
                }
                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                lr += 2;
            }
        }
        while lr < valid_rows {
            let mut acc = [_mm512_setzero_ps(); M];
            let drow = tile.add(lr * 8);
            let qrow = qs_base.add(lr * 64);
            for sb in 0..8usize {
                let sv = _mm512_set1_ps(crate::fp8_e4m3_to_f32(*drow.add(sb)) * 0.5);
                fma1_panel::<M>(
                    &mut acc,
                    _mm512_mul_ps(sv, decode_nvfp4_sub16_avx512(qrow.add(sb * 8), lut_f32)),
                    x_panel.k16_ptr(sb),
                );
            }
            reduce_and_accum_m::<M>(acc, y_acc, lr);
            lr += 1;
        }
    }
}

// ============================================================================
// Q8_0 — 2x kt-Paired 4-Row GEMV + L1D x-Packed Zero-Spill M=2..8 Batched GEMM
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_q8_0_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    let mut y_acc = [0.0f32; 32];
    let k_tiles = cols / 128;
    let tbytes = 4352usize;

    macro_rules! q8_tile_4rows {
        ($tile:expr, $xp:expr, $lr:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
            let d16 = load_f16x16_to_f32(($tile as *const u16).add($lr * 4));
            let qs_base = $tile.add(256);
            let q0 = qs_base.add($lr * 128);
            let q1 = qs_base.add(($lr + 1) * 128);
            let q2 = qs_base.add(($lr + 2) * 128);
            let q3 = qs_base.add(($lr + 3) * 128);

            for sub in 0..4usize {
                let xa = _mm512_loadu_ps($xp.add(sub * 32));
                let xb = _mm512_loadu_ps($xp.add(sub * 32 + 16));
                let off = sub * 32;

                macro_rules! q8_step {
                    ($qp:ident, $didx:expr, $acc:ident) => {
                        let lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128($qp.add(off) as *const __m128i)));
                        let hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128($qp.add(off + 16) as *const __m128i)));
                        let p = _mm512_fmadd_ps(lo, xa, _mm512_mul_ps(hi, xb));
                        $acc = _mm512_fmadd_ps(_mm512_set1_ps(d16[$didx]), p, $acc);
                    };
                }
                q8_step!(q0, sub, $a0);
                q8_step!(q1, 4 + sub, $a1);
                q8_step!(q2, 8 + sub, $a2);
                q8_step!(q3, 12 + sub, $a3);
            }
        }};
    }

    let mut kt = 0usize;
    while kt + 2 <= k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let t1 = t0.add(tbytes);
        let x0 = x.as_ptr().add(kt * 128);
        let x1 = x0.add(128);

        if kt + 2 < k_tiles {
            let nt = t1.add(tbytes);
            _mm_prefetch(nt as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes + 256) as *const i8, _MM_HINT_T0);
        }

        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            if lr + 8 < valid_rows {
                let pf0 = t0.add(256 + (lr + 8) * 128);
                let pf1 = t1.add(256 + (lr + 8) * 128);
                _mm_prefetch(pf0 as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf0.add(256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf1 as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf1.add(256) as *const i8, _MM_HINT_T0);
            }
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            q8_tile_4rows!(t0, x0, lr, a0, a1, a2, a3);
            q8_tile_4rows!(t1, x1, lr, a0, a1, a2, a3);
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_add_ps(cur, hsum4_zmm_ps(a0, a1, a2, a3)));
            lr += 4;
        }
        while lr < valid_rows {
            let mut acc = _mm512_setzero_ps();
            for (tile, xp) in [(t0, x0), (t1, x1)] {
                let d4 = load_f16x4_to_f32((tile as *const u16).add(lr * 4));
                let qrow = tile.add(256 + lr * 128);
                for (sub, &d_sub) in d4.iter().enumerate() {
                    let lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(qrow.add(sub * 32) as *const __m128i)));
                    let hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(qrow.add(sub * 32 + 16) as *const __m128i)));
                    let p = _mm512_fmadd_ps(lo, _mm512_loadu_ps(xp.add(sub * 32)), _mm512_mul_ps(hi, _mm512_loadu_ps(xp.add(sub * 32 + 16))));
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(d_sub), p, acc);
                }
            }
            y_acc[lr] += _mm512_reduce_add_ps(acc);
            lr += 1;
        }
        kt += 2;
    }

    while kt < k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let x0 = x.as_ptr().add(kt * 128);
        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            q8_tile_4rows!(t0, x0, lr, a0, a1, a2, a3);
            let cur = _mm_loadu_ps(y_acc.as_ptr().add(lr));
            _mm_storeu_ps(y_acc.as_mut_ptr().add(lr), _mm_add_ps(cur, hsum4_zmm_ps(a0, a1, a2, a3)));
            lr += 4;
        }
        while lr < valid_rows {
            let d4 = load_f16x4_to_f32((t0 as *const u16).add(lr * 4));
            let qrow = t0.add(256 + lr * 128);
            let mut acc = _mm512_setzero_ps();
            for (sub, &d_sub) in d4.iter().enumerate() {
                let lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(qrow.add(sub * 32) as *const __m128i)));
                let hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(qrow.add(sub * 32 + 16) as *const __m128i)));
                let p = _mm512_fmadd_ps(lo, _mm512_loadu_ps(x0.add(sub * 32)), _mm512_mul_ps(hi, _mm512_loadu_ps(x0.add(sub * 32 + 16))));
                acc = _mm512_fmadd_ps(_mm512_set1_ps(d_sub), p, acc);
            }
            y_acc[lr] += _mm512_reduce_add_ps(acc);
            lr += 1;
        }
        kt += 1;
    }

    y_out.copy_from_slice(&y_acc[..valid_rows]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemm_q8_0_tile128_m<const M: usize>(
    tile_strip: &[u8],
    x_ptrs: &[*const f32; M],
    y_acc: &mut [[f32; 32]; M],
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;

    let valid_rows = valid_rows.min(OFLO_TILE_ROWS);
    let k_tiles = cols / 128;
    let tbytes = 4352usize;
    let mut x_panel256 = AlignedXPanel256::<M>::uninit();

    macro_rules! q8_gemm_tile_4rows {
        ($tile:expr, $lr:expr, $k16_base:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
            let d16 = load_f16x16_to_f32(($tile as *const u16).add($lr * 4));
            let qs_base = $tile.add(256);
            let q0 = qs_base.add($lr * 128);
            let q1 = qs_base.add(($lr + 1) * 128);
            let q2 = qs_base.add(($lr + 2) * 128);
            let q3 = qs_base.add(($lr + 3) * 128);
            for sub in 0..4usize {
                let s0 = _mm512_set1_ps(d16[sub]);
                let s1 = _mm512_set1_ps(d16[4 + sub]);
                let s2 = _mm512_set1_ps(d16[8 + sub]);
                let s3 = _mm512_set1_ps(d16[12 + sub]);
                for half16 in 0..2usize {
                    let off = sub * 32 + half16 * 16;
                    let w0 = _mm512_mul_ps(s0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q0.add(off) as *const __m128i))));
                    let w1 = _mm512_mul_ps(s1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q1.add(off) as *const __m128i))));
                    let w2 = _mm512_mul_ps(s2, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q2.add(off) as *const __m128i))));
                    let w3 = _mm512_mul_ps(s3, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q3.add(off) as *const __m128i))));
                    fma4_panel::<M>(&mut $a0, &mut $a1, &mut $a2, &mut $a3, w0, w1, w2, w3, x_panel256.k16_ptr($k16_base + sub * 2 + half16));
                }
            }
        }};
    }

    macro_rules! q8_gemm_tile_2rows {
        ($tile:expr, $lr:expr, $k16_base:expr, $a0:ident, $a1:ident) => {{
            let d0 = load_f16x4_to_f32(($tile as *const u16).add($lr * 4));
            let d1 = load_f16x4_to_f32(($tile as *const u16).add(($lr + 1) * 4));
            let qs_base = $tile.add(256);
            let q0 = qs_base.add($lr * 128);
            let q1 = qs_base.add(($lr + 1) * 128);
            for sub in 0..4usize {
                let s0 = _mm512_set1_ps(d0[sub]);
                let s1 = _mm512_set1_ps(d1[sub]);
                for half16 in 0..2usize {
                    let off = sub * 32 + half16 * 16;
                    let w0 = _mm512_mul_ps(s0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q0.add(off) as *const __m128i))));
                    let w1 = _mm512_mul_ps(s1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q1.add(off) as *const __m128i))));
                    fma2_panel::<M>(&mut $a0, &mut $a1, w0, w1, x_panel256.k16_ptr($k16_base + sub * 2 + half16));
                }
            }
        }};
    }

    let mut kt = 0usize;
    while kt + 2 <= k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let t1 = t0.add(tbytes);
        if kt + 2 < k_tiles {
            let nt = t1.add(tbytes);
            _mm_prefetch(nt as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nt.add(tbytes + 256) as *const i8, _MM_HINT_T0);
        }
        pack_x256::<M>(x_ptrs, kt * 128, &mut x_panel256);

        let mut lr = 0usize;
        if M <= 4 {
            while lr + 4 <= valid_rows {
                if lr + 8 < valid_rows {
                    _mm_prefetch(t0.add(256 + (lr + 8) * 128) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(t1.add(256 + (lr + 8) * 128) as *const i8, _MM_HINT_T0);
                }
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                let mut a2 = [_mm512_setzero_ps(); M];
                let mut a3 = [_mm512_setzero_ps(); M];
                q8_gemm_tile_4rows!(t0, lr, 0, a0, a1, a2, a3);
                q8_gemm_tile_4rows!(t1, lr, 8, a0, a1, a2, a3);
                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                reduce_and_accum_m::<M>(a2, y_acc, lr + 2);
                reduce_and_accum_m::<M>(a3, y_acc, lr + 3);
                lr += 4;
            }
        } else {
            while lr + 2 <= valid_rows {
                if lr + 6 < valid_rows {
                    _mm_prefetch(t0.add(256 + (lr + 6) * 128) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(t1.add(256 + (lr + 6) * 128) as *const i8, _MM_HINT_T0);
                }
                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                q8_gemm_tile_2rows!(t0, lr, 0, a0, a1);
                q8_gemm_tile_2rows!(t1, lr, 8, a0, a1);
                reduce_and_accum_m::<M>(a0, y_acc, lr);
                reduce_and_accum_m::<M>(a1, y_acc, lr + 1);
                lr += 2;
            }
        }
        while lr < valid_rows {
            let mut acc = [_mm512_setzero_ps(); M];
            for (tile, k16_base) in [(t0, 0usize), (t1, 8usize)] {
                let d4 = load_f16x4_to_f32((tile as *const u16).add(lr * 4));
                let qrow = tile.add(256 + lr * 128);
                for (sub, &d_sub) in d4.iter().enumerate() {
                    let s = _mm512_set1_ps(d_sub);
                    for half16 in 0..2usize {
                        let off = sub * 32 + half16 * 16;
                        let w = _mm512_mul_ps(s, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(qrow.add(off) as *const __m128i))));
                        fma1_panel::<M>(&mut acc, w, x_panel256.k16_ptr(k16_base + sub * 2 + half16));
                    }
                }
            }
            reduce_and_accum_m::<M>(acc, y_acc, lr);
            lr += 1;
        }
        kt += 2;
    }

    if kt < k_tiles {
        let t0 = tile_strip.as_ptr().add(kt * tbytes);
        let mut x_panel = AlignedXPanel128::<M>::uninit();
        pack_x128::<M>(x_ptrs, kt * 128, &mut x_panel);
        let d_base = t0 as *const u16;
        let qs_base = t0.add(256);
        let mut lr = 0usize;
        while lr < valid_rows {
            let d4 = load_f16x4_to_f32(d_base.add(lr * 4));
            let qrow = qs_base.add(lr * 128);
            let mut acc = [_mm512_setzero_ps(); M];
            for (sub, &d_sub) in d4.iter().enumerate() {
                let s = _mm512_set1_ps(d_sub);
                for half16 in 0..2usize {
                    let off = sub * 32 + half16 * 16;
                    let w = _mm512_mul_ps(s, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(qrow.add(off) as *const __m128i))));
                    fma1_panel::<M>(&mut acc, w, x_panel.k16_ptr(sub * 2 + half16));
                }
            }
            reduce_and_accum_m::<M>(acc, y_acc, lr);
            lr += 1;
        }
    }
}

// ============================================================================
// Dense F32 / F16 / BF16 / FP8E4M3 — Dot, 4-Row GEMV & Batched M=2..8 GEMM
// ============================================================================

/// Zen 5 AVX-512 dense row dot product for `F32`, `F16`, `BF16`, and `FP8E4M3`
/// (4-accumulator unrolled FMA chains, tuned `_mm_prefetch`, 8-uop 0-ULP FP8 ALU).
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via CPUID.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
pub unsafe fn dot_dense_avx512(row_bytes: &[u8], x: &[f32], quant: QuantFormat) -> f32 {
    use std::arch::x86_64::*;

    let n = x.len();
    let x_ptr = x.as_ptr();

    match quant {
        QuantFormat::F32 => {
            let w_ptr = row_bytes.as_ptr() as *const f32;
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 64 <= n {
                _mm_prefetch(w_ptr.add(i + 128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_ptr.add(i + 144) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_ptr.add(i + 160) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_ptr.add(i + 176) as *const i8, _MM_HINT_T0);
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i)), _mm512_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i + 16)), _mm512_loadu_ps(x_ptr.add(i + 16)), acc1);
                acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i + 32)), _mm512_loadu_ps(x_ptr.add(i + 32)), acc2);
                acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i + 48)), _mm512_loadu_ps(x_ptr.add(i + 48)), acc3);
                i += 64;
            }
            while i + 16 <= n {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i)), _mm512_loadu_ps(x_ptr.add(i)), acc0);
                i += 16;
            }
            let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
            while i < n {
                sum += *w_ptr.add(i) * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        QuantFormat::F16 => {
            let w_ptr = row_bytes.as_ptr() as *const u16;
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 64 <= n {
                _mm_prefetch(w_ptr.add(i + 256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_ptr.add(i + 288) as *const i8, _MM_HINT_T0);
                let w0 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add(i) as *const __m256i));
                let w1 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add(i + 16) as *const __m256i));
                let w2 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add(i + 32) as *const __m256i));
                let w3 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add(i + 48) as *const __m256i));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x_ptr.add(i + 16)), acc1);
                acc2 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(x_ptr.add(i + 32)), acc2);
                acc3 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(x_ptr.add(i + 48)), acc3);
                i += 64;
            }
            while i + 16 <= n {
                let w0 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add(i) as *const __m256i));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptr.add(i)), acc0);
                i += 16;
            }
            let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
            while i < n {
                sum += crate::f16_to_f32(*w_ptr.add(i)) * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        QuantFormat::BF16 => {
            let w_ptr = row_bytes.as_ptr() as *const u16;
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 64 <= n {
                _mm_prefetch(w_ptr.add(i + 256) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_ptr.add(i + 288) as *const i8, _MM_HINT_T0);
                let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add(i) as *const __m256i)),
                    16,
                ));
                let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add(i + 16) as *const __m256i)),
                    16,
                ));
                let w2 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add(i + 32) as *const __m256i)),
                    16,
                ));
                let w3 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add(i + 48) as *const __m256i)),
                    16,
                ));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x_ptr.add(i + 16)), acc1);
                acc2 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(x_ptr.add(i + 32)), acc2);
                acc3 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(x_ptr.add(i + 48)), acc3);
                i += 64;
            }
            while i + 16 <= n {
                let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add(i) as *const __m256i)),
                    16,
                ));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptr.add(i)), acc0);
                i += 16;
            }
            let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
            while i < n {
                sum += crate::bf16_to_f32(*w_ptr.add(i)) * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        QuantFormat::FP8E4M3 => {
            let w_ptr = row_bytes.as_ptr();
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 64 <= n {
                _mm_prefetch(w_ptr.add(i + 512) as *const i8, _MM_HINT_T0);
                let w0 = decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w_ptr.add(i) as *const __m128i));
                let w1 = decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w_ptr.add(i + 16) as *const __m128i));
                let w2 = decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w_ptr.add(i + 32) as *const __m128i));
                let w3 = decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w_ptr.add(i + 48) as *const __m128i));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x_ptr.add(i + 16)), acc1);
                acc2 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(x_ptr.add(i + 32)), acc2);
                acc3 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(x_ptr.add(i + 48)), acc3);
                i += 64;
            }
            while i + 16 <= n {
                let w0 = decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w_ptr.add(i) as *const __m128i));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptr.add(i)), acc0);
                i += 16;
            }
            let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
            while i < n {
                sum += FP8_E4M3_TO_F32_LUT[*w_ptr.add(i) as usize] * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        _ => unreachable!("non-dense format passed to dot_dense_avx512"),
    }
}

/// Exact Zen 5 AVX-512F/BW/VL/F16C row dot products for legacy GGUF formats (`Q4_0`, `Q4_1`,
/// `Q5_0`, `Q5_1`, `Q2K`, `Q3K`) directly over canonical raw GGUF row bytes (`<= 1e-5` vs `ref_dequant`).
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via CPUID.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
pub unsafe fn dot_legacy_quant_avx512(row_bytes: &[u8], x: &[f32], quant: QuantFormat) -> f32 {
    use std::arch::x86_64::*;

    let x_ptr = x.as_ptr();
    match quant {
        QuantFormat::Q4_0 => {
            let mask0f = _mm_set1_epi8(0x0F);
            let bias8 = _mm_set1_epi8(8);
            let mut acc = _mm512_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<18>().0.iter().enumerate() {
                let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                let d_v = _mm512_set1_ps(crate::f16_to_f32(d_bits));
                let q = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
                let lo = _mm_sub_epi8(_mm_and_si128(q, mask0f), bias8);
                let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask0f), bias8);
                let lo_f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
                let hi_f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
                let xp = x_ptr.add(b * 32);
                let p = _mm512_fmadd_ps(
                    hi_f,
                    _mm512_loadu_ps(xp.add(16)),
                    _mm512_mul_ps(lo_f, _mm512_loadu_ps(xp)),
                );
                acc = _mm512_fmadd_ps(d_v, p, acc);
            }
            _mm512_reduce_add_ps(acc)
        }
        QuantFormat::Q4_1 => {
            let mask0f = _mm_set1_epi8(0x0F);
            let mut acc = _mm512_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<20>().0.iter().enumerate() {
                let d_v = _mm512_set1_ps(crate::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let m_v = _mm512_set1_ps(crate::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])));
                let q = _mm_loadu_si128(blk.as_ptr().add(4) as *const __m128i);
                let lo_f = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q, mask0f)));
                let hi_f = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(
                    _mm_srli_epi16(q, 4),
                    mask0f,
                )));
                let xp = x_ptr.add(b * 32);
                let x0 = _mm512_loadu_ps(xp);
                let x1 = _mm512_loadu_ps(xp.add(16));
                let dot_q = _mm512_fmadd_ps(hi_f, x1, _mm512_mul_ps(lo_f, x0));
                acc = _mm512_fmadd_ps(
                    d_v,
                    dot_q,
                    _mm512_fmadd_ps(m_v, _mm512_add_ps(x0, x1), acc),
                );
            }
            _mm512_reduce_add_ps(acc)
        }
        QuantFormat::Q5_0 => {
            let mask0f = _mm_set1_epi8(0x0F);
            let v16 = _mm512_set1_epi32(16);
            let mut acc = _mm512_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<22>().0.iter().enumerate() {
                let d_v = _mm512_set1_ps(crate::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let mask_lo = qh as u16;
                let mask_hi = (qh >> 16) as u16;
                let q = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
                let lo_u = _mm512_cvtepu8_epi32(_mm_and_si128(q, mask0f));
                let hi_u = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q, 4), mask0f));
                // (q4 | (bit ? 16 : 0)) - 16 == bit ? q4 : (q4 - 16)
                let lo_f = _mm512_cvtepi32_ps(_mm512_mask_sub_epi32(lo_u, !mask_lo, lo_u, v16));
                let hi_f = _mm512_cvtepi32_ps(_mm512_mask_sub_epi32(hi_u, !mask_hi, hi_u, v16));
                let xp = x_ptr.add(b * 32);
                let p = _mm512_fmadd_ps(
                    hi_f,
                    _mm512_loadu_ps(xp.add(16)),
                    _mm512_mul_ps(lo_f, _mm512_loadu_ps(xp)),
                );
                acc = _mm512_fmadd_ps(d_v, p, acc);
            }
            _mm512_reduce_add_ps(acc)
        }
        QuantFormat::Q5_1 => {
            let mask0f = _mm_set1_epi8(0x0F);
            let v16 = _mm512_set1_epi32(16);
            let mut acc = _mm512_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<24>().0.iter().enumerate() {
                let d_v = _mm512_set1_ps(crate::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let m_v = _mm512_set1_ps(crate::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let mask_lo = qh as u16;
                let mask_hi = (qh >> 16) as u16;
                let q = _mm_loadu_si128(blk.as_ptr().add(8) as *const __m128i);
                let lo_u = _mm512_cvtepu8_epi32(_mm_and_si128(q, mask0f));
                let hi_u = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q, 4), mask0f));
                let lo_f = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(lo_u, mask_lo, lo_u, v16));
                let hi_f = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(hi_u, mask_hi, hi_u, v16));
                let xp = x_ptr.add(b * 32);
                let x0 = _mm512_loadu_ps(xp);
                let x1 = _mm512_loadu_ps(xp.add(16));
                let dot_q = _mm512_fmadd_ps(hi_f, x1, _mm512_mul_ps(lo_f, x0));
                acc = _mm512_fmadd_ps(
                    d_v,
                    dot_q,
                    _mm512_fmadd_ps(m_v, _mm512_add_ps(x0, x1), acc),
                );
            }
            _mm512_reduce_add_ps(acc)
        }
        QuantFormat::Q2K => {
            let v3 = _mm512_set1_epi32(3);
            let mut acc = _mm512_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<84>().0.iter().enumerate() {
                let scales = &blk[0..16];
                let qs = blk.as_ptr().add(16);
                let d = crate::f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
                let dmin = crate::f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
                let xb = x_ptr.add(b * 256);
                let mut is = 0usize;
                let mut y_off = 0usize;
                for n in 0..2 {
                    let ql = _mm512_cvtepu8_epi32(_mm_loadu_si128(qs.add(n * 32) as *const __m128i));
                    let qh = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        qs.add(n * 32 + 16) as *const __m128i,
                    ));
                    for j in 0..4 {
                        let q0 = match j {
                            0 => _mm512_and_si512(ql, v3),
                            1 => _mm512_and_si512(_mm512_srli_epi32(ql, 2), v3),
                            2 => _mm512_and_si512(_mm512_srli_epi32(ql, 4), v3),
                            _ => _mm512_and_si512(_mm512_srli_epi32(ql, 6), v3),
                        };
                        let sc0 = scales[is];
                        is += 1;
                        let dl0 = _mm512_set1_ps(d * (sc0 & 0x0F) as f32);
                        let ml0 = _mm512_set1_ps(dmin * (sc0 >> 4) as f32);
                        let w0 = _mm512_fmsub_ps(dl0, _mm512_cvtepi32_ps(q0), ml0);
                        acc = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb.add(y_off)), acc);
                        y_off += 16;

                        let q1 = match j {
                            0 => _mm512_and_si512(qh, v3),
                            1 => _mm512_and_si512(_mm512_srli_epi32(qh, 2), v3),
                            2 => _mm512_and_si512(_mm512_srli_epi32(qh, 4), v3),
                            _ => _mm512_and_si512(_mm512_srli_epi32(qh, 6), v3),
                        };
                        let sc1 = scales[is];
                        is += 1;
                        let dl1 = _mm512_set1_ps(d * (sc1 & 0x0F) as f32);
                        let ml1 = _mm512_set1_ps(dmin * (sc1 >> 4) as f32);
                        let w1 = _mm512_fmsub_ps(dl1, _mm512_cvtepi32_ps(q1), ml1);
                        acc = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb.add(y_off)), acc);
                        y_off += 16;
                    }
                }
            }
            _mm512_reduce_add_ps(acc)
        }
        QuantFormat::Q3K => {
            let v3 = _mm512_set1_epi32(3);
            let v4 = _mm512_set1_epi32(4);
            let mut acc = _mm512_setzero_ps();
            for (b, blk) in row_bytes.as_chunks::<110>().0.iter().enumerate() {
                let hm_lo = _mm_loadu_si128(blk.as_ptr() as *const __m128i);
                let hm_hi = _mm_loadu_si128(blk.as_ptr().add(16) as *const __m128i);
                let qs = blk.as_ptr().add(32);
                let scales = &blk[96..108];
                let d = crate::f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
                let a0 = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
                let a1 = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
                let tmp = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);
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
                    let ql = _mm512_cvtepu8_epi32(_mm_loadu_si128(qs.add(n * 32) as *const __m128i));
                    let qh = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        qs.add(n * 32 + 16) as *const __m128i,
                    ));
                    for j in 0..4 {
                        let m_vec = _mm_set1_epi8(m as i8);
                        let k0 = _mm_test_epi8_mask(hm_lo, m_vec);
                        let q0 = match j {
                            0 => _mm512_and_si512(ql, v3),
                            1 => _mm512_and_si512(_mm512_srli_epi32(ql, 2), v3),
                            2 => _mm512_and_si512(_mm512_srli_epi32(ql, 4), v3),
                            _ => _mm512_and_si512(_mm512_srli_epi32(ql, 6), v3),
                        };
                        let q0_s = _mm512_cvtepi32_ps(_mm512_mask_sub_epi32(q0, !k0, q0, v4));
                        let dl0 = _mm512_set1_ps(d * (sc_bytes[is] as i32 - 32) as f32);
                        is += 1;
                        acc = _mm512_fmadd_ps(
                            _mm512_mul_ps(dl0, q0_s),
                            _mm512_loadu_ps(xb.add(y_off)),
                            acc,
                        );
                        y_off += 16;

                        let k1 = _mm_test_epi8_mask(hm_hi, m_vec);
                        let q1 = match j {
                            0 => _mm512_and_si512(qh, v3),
                            1 => _mm512_and_si512(_mm512_srli_epi32(qh, 2), v3),
                            2 => _mm512_and_si512(_mm512_srli_epi32(qh, 4), v3),
                            _ => _mm512_and_si512(_mm512_srli_epi32(qh, 6), v3),
                        };
                        let q1_s = _mm512_cvtepi32_ps(_mm512_mask_sub_epi32(q1, !k1, q1, v4));
                        let dl1 = _mm512_set1_ps(d * (sc_bytes[is] as i32 - 32) as f32);
                        is += 1;
                        acc = _mm512_fmadd_ps(
                            _mm512_mul_ps(dl1, q1_s),
                            _mm512_loadu_ps(xb.add(y_off)),
                            acc,
                        );
                        y_off += 16;

                        m = m.wrapping_shl(1);
                    }
                }
            }
            _mm512_reduce_add_ps(acc)
        }
        _ => crate::avx2_fallback::dot_raw_row_scalar(row_bytes, x, quant),
    }
}

/// Zen 5 AVX-512 strip GEMV for raw legacy GGUF formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2K`, `Q3K`).
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via CPUID.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
pub unsafe fn gemv_legacy_quant_strip_avx512(
    weights: &[u8],
    x: &[f32],
    y_out: &mut [f32],
    cols: usize,
    quant: QuantFormat,
) {
    let row_bytes = (cols / (quant.block_elems() as usize)) * quant.raw_block_bytes();
    for (r, slot) in y_out.iter_mut().enumerate() {
        *slot = dot_legacy_quant_avx512(&weights[r * row_bytes..(r + 1) * row_bytes], x, quant);
    }
}

/// 4-row unrolled dual-accumulator Zen 5 AVX-512 GEMV for dense `F32` weight slices
/// (8 ZMM accumulator chains hiding 4-cycle FMA latency + software prefetching).
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via CPUID.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
pub unsafe fn gemv_dense_f32_strip_avx512(weights: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let rows = y_out.len();
    let w_base = weights.as_ptr() as *const f32;
    let x_ptr = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= rows {
        let w0 = w_base.add(r * cols);
        let w1 = w_base.add((r + 1) * cols);
        let w2 = w_base.add((r + 2) * cols);
        let w3 = w_base.add((r + 3) * cols);
        let mut a0 = _mm512_setzero_ps();
        let mut b0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut b1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut b2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut b3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= cols {
            _mm_prefetch(w0.add(i + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1.add(i + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w2.add(i + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3.add(i + 128) as *const i8, _MM_HINT_T0);
            let xv0 = _mm512_loadu_ps(x_ptr.add(i));
            let xv1 = _mm512_loadu_ps(x_ptr.add(i + 16));
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0.add(i)), xv0, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1.add(i)), xv0, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2.add(i)), xv0, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3.add(i)), xv0, a3);
            b0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0.add(i + 16)), xv1, b0);
            b1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1.add(i + 16)), xv1, b1);
            b2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2.add(i + 16)), xv1, b2);
            b3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3.add(i + 16)), xv1, b3);
            i += 32;
        }
        while i + 16 <= cols {
            let xv = _mm512_loadu_ps(x_ptr.add(i));
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0.add(i)), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1.add(i)), xv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2.add(i)), xv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3.add(i)), xv, a3);
            i += 16;
        }
        let mut sums = [0.0f32; 4];
        _mm_storeu_ps(
            sums.as_mut_ptr(),
            hsum4_zmm_ps(
                _mm512_add_ps(a0, b0),
                _mm512_add_ps(a1, b1),
                _mm512_add_ps(a2, b2),
                _mm512_add_ps(a3, b3),
            ),
        );
        while i < cols {
            let xv = *x_ptr.add(i);
            sums[0] += *w0.add(i) * xv;
            sums[1] += *w1.add(i) * xv;
            sums[2] += *w2.add(i) * xv;
            sums[3] += *w3.add(i) * xv;
            i += 1;
        }
        y_out[r..r + 4].copy_from_slice(&sums);
        r += 4;
    }
    while r < rows {
        let row_slice = std::slice::from_raw_parts(weights.as_ptr().add(r * cols * 4), cols * 4);
        y_out[r] = dot_dense_avx512(row_slice, x, QuantFormat::F32);
        r += 1;
    }
}

/// 4-row unrolled dual-accumulator Zen 5 AVX-512 GEMV for any dense format (`F32`, `F16`, `BF16`, `FP8E4M3`).
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via CPUID.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
pub unsafe fn gemv_dense_strip_avx512(
    weights: &[u8],
    x: &[f32],
    y_out: &mut [f32],
    cols: usize,
    quant: QuantFormat,
) {
    let rows = y_out.len();
    if rows == 0 || cols == 0 {
        return;
    }
    match quant {
        QuantFormat::F32 => gemv_dense_f32_strip_avx512(weights, x, y_out, cols),
        QuantFormat::F16 => gemv_dense_f16_strip_avx512(weights, x, y_out, cols),
        QuantFormat::BF16 => gemv_dense_bf16_strip_avx512(weights, x, y_out, cols),
        QuantFormat::FP8E4M3 => gemv_dense_fp8_strip_avx512(weights, x, y_out, cols),
        _ => unreachable!("non-dense format passed to gemv_dense_strip_avx512"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_dense_f16_strip_avx512(weights: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let rows = y_out.len();
    let w_base = weights.as_ptr() as *const u16;
    let x_ptr = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= rows {
        let w0 = w_base.add(r * cols);
        let w1 = w_base.add((r + 1) * cols);
        let w2 = w_base.add((r + 2) * cols);
        let w3 = w_base.add((r + 3) * cols);
        let mut a0 = _mm512_setzero_ps();
        let mut b0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut b1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut b2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut b3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= cols {
            _mm_prefetch(w0.add(i + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1.add(i + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w2.add(i + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3.add(i + 256) as *const i8, _MM_HINT_T0);
            let xv0 = _mm512_loadu_ps(x_ptr.add(i));
            let xv1 = _mm512_loadu_ps(x_ptr.add(i + 16));
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w0.add(i) as *const __m256i)), xv0, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w1.add(i) as *const __m256i)), xv0, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w2.add(i) as *const __m256i)), xv0, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w3.add(i) as *const __m256i)), xv0, a3);
            b0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w0.add(i + 16) as *const __m256i)), xv1, b0);
            b1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w1.add(i + 16) as *const __m256i)), xv1, b1);
            b2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w2.add(i + 16) as *const __m256i)), xv1, b2);
            b3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w3.add(i + 16) as *const __m256i)), xv1, b3);
            i += 32;
        }
        while i + 16 <= cols {
            let xv = _mm512_loadu_ps(x_ptr.add(i));
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w0.add(i) as *const __m256i)), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w1.add(i) as *const __m256i)), xv, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w2.add(i) as *const __m256i)), xv, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(w3.add(i) as *const __m256i)), xv, a3);
            i += 16;
        }
        let mut sums = [0.0f32; 4];
        _mm_storeu_ps(
            sums.as_mut_ptr(),
            hsum4_zmm_ps(
                _mm512_add_ps(a0, b0),
                _mm512_add_ps(a1, b1),
                _mm512_add_ps(a2, b2),
                _mm512_add_ps(a3, b3),
            ),
        );
        while i < cols {
            let xv = *x_ptr.add(i);
            sums[0] += crate::f16_to_f32(*w0.add(i)) * xv;
            sums[1] += crate::f16_to_f32(*w1.add(i)) * xv;
            sums[2] += crate::f16_to_f32(*w2.add(i)) * xv;
            sums[3] += crate::f16_to_f32(*w3.add(i)) * xv;
            i += 1;
        }
        y_out[r..r + 4].copy_from_slice(&sums);
        r += 4;
    }
    while r < rows {
        let row_slice = std::slice::from_raw_parts(weights.as_ptr().add(r * cols * 2), cols * 2);
        y_out[r] = dot_dense_avx512(row_slice, x, QuantFormat::F16);
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_dense_bf16_strip_avx512(weights: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let rows = y_out.len();
    let w_base = weights.as_ptr() as *const u16;
    let x_ptr = x.as_ptr();
    macro_rules! cvt_bf16 {
        ($p:expr) => {
            _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256($p as *const __m256i)),
                16,
            ))
        };
    }
    let mut r = 0usize;
    while r + 4 <= rows {
        let w0 = w_base.add(r * cols);
        let w1 = w_base.add((r + 1) * cols);
        let w2 = w_base.add((r + 2) * cols);
        let w3 = w_base.add((r + 3) * cols);
        let mut a0 = _mm512_setzero_ps();
        let mut b0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut b1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut b2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut b3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= cols {
            _mm_prefetch(w0.add(i + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1.add(i + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w2.add(i + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3.add(i + 256) as *const i8, _MM_HINT_T0);
            let xv0 = _mm512_loadu_ps(x_ptr.add(i));
            let xv1 = _mm512_loadu_ps(x_ptr.add(i + 16));
            a0 = _mm512_fmadd_ps(cvt_bf16!(w0.add(i)), xv0, a0);
            a1 = _mm512_fmadd_ps(cvt_bf16!(w1.add(i)), xv0, a1);
            a2 = _mm512_fmadd_ps(cvt_bf16!(w2.add(i)), xv0, a2);
            a3 = _mm512_fmadd_ps(cvt_bf16!(w3.add(i)), xv0, a3);
            b0 = _mm512_fmadd_ps(cvt_bf16!(w0.add(i + 16)), xv1, b0);
            b1 = _mm512_fmadd_ps(cvt_bf16!(w1.add(i + 16)), xv1, b1);
            b2 = _mm512_fmadd_ps(cvt_bf16!(w2.add(i + 16)), xv1, b2);
            b3 = _mm512_fmadd_ps(cvt_bf16!(w3.add(i + 16)), xv1, b3);
            i += 32;
        }
        while i + 16 <= cols {
            let xv = _mm512_loadu_ps(x_ptr.add(i));
            a0 = _mm512_fmadd_ps(cvt_bf16!(w0.add(i)), xv, a0);
            a1 = _mm512_fmadd_ps(cvt_bf16!(w1.add(i)), xv, a1);
            a2 = _mm512_fmadd_ps(cvt_bf16!(w2.add(i)), xv, a2);
            a3 = _mm512_fmadd_ps(cvt_bf16!(w3.add(i)), xv, a3);
            i += 16;
        }
        let mut sums = [0.0f32; 4];
        _mm_storeu_ps(
            sums.as_mut_ptr(),
            hsum4_zmm_ps(
                _mm512_add_ps(a0, b0),
                _mm512_add_ps(a1, b1),
                _mm512_add_ps(a2, b2),
                _mm512_add_ps(a3, b3),
            ),
        );
        while i < cols {
            let xv = *x_ptr.add(i);
            sums[0] += crate::bf16_to_f32(*w0.add(i)) * xv;
            sums[1] += crate::bf16_to_f32(*w1.add(i)) * xv;
            sums[2] += crate::bf16_to_f32(*w2.add(i)) * xv;
            sums[3] += crate::bf16_to_f32(*w3.add(i)) * xv;
            i += 1;
        }
        y_out[r..r + 4].copy_from_slice(&sums);
        r += 4;
    }
    while r < rows {
        let row_slice = std::slice::from_raw_parts(weights.as_ptr().add(r * cols * 2), cols * 2);
        y_out[r] = dot_dense_avx512(row_slice, x, QuantFormat::BF16);
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemv_dense_fp8_strip_avx512(weights: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;
    let rows = y_out.len();
    let w_base = weights.as_ptr();
    let x_ptr = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= rows {
        let w0 = w_base.add(r * cols);
        let w1 = w_base.add((r + 1) * cols);
        let w2 = w_base.add((r + 2) * cols);
        let w3 = w_base.add((r + 3) * cols);
        let mut a0 = _mm512_setzero_ps();
        let mut b0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut b1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut b2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut b3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= cols {
            _mm_prefetch(w0.add(i + 512) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1.add(i + 512) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w2.add(i + 512) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3.add(i + 512) as *const i8, _MM_HINT_T0);
            let xv0 = _mm512_loadu_ps(x_ptr.add(i));
            let xv1 = _mm512_loadu_ps(x_ptr.add(i + 16));
            a0 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w0.add(i) as *const __m128i)), xv0, a0);
            a1 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w1.add(i) as *const __m128i)), xv0, a1);
            a2 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w2.add(i) as *const __m128i)), xv0, a2);
            a3 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w3.add(i) as *const __m128i)), xv0, a3);
            b0 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w0.add(i + 16) as *const __m128i)), xv1, b0);
            b1 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w1.add(i + 16) as *const __m128i)), xv1, b1);
            b2 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w2.add(i + 16) as *const __m128i)), xv1, b2);
            b3 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w3.add(i + 16) as *const __m128i)), xv1, b3);
            i += 32;
        }
        while i + 16 <= cols {
            let xv = _mm512_loadu_ps(x_ptr.add(i));
            a0 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w0.add(i) as *const __m128i)), xv, a0);
            a1 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w1.add(i) as *const __m128i)), xv, a1);
            a2 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w2.add(i) as *const __m128i)), xv, a2);
            a3 = _mm512_fmadd_ps(decode_fp8_e4m3x16_avx512(_mm_loadu_si128(w3.add(i) as *const __m128i)), xv, a3);
            i += 16;
        }
        let mut sums = [0.0f32; 4];
        _mm_storeu_ps(
            sums.as_mut_ptr(),
            hsum4_zmm_ps(
                _mm512_add_ps(a0, b0),
                _mm512_add_ps(a1, b1),
                _mm512_add_ps(a2, b2),
                _mm512_add_ps(a3, b3),
            ),
        );
        while i < cols {
            let xv = *x_ptr.add(i);
            sums[0] += FP8_E4M3_TO_F32_LUT[*w0.add(i) as usize] * xv;
            sums[1] += FP8_E4M3_TO_F32_LUT[*w1.add(i) as usize] * xv;
            sums[2] += FP8_E4M3_TO_F32_LUT[*w2.add(i) as usize] * xv;
            sums[3] += FP8_E4M3_TO_F32_LUT[*w3.add(i) as usize] * xv;
            i += 1;
        }
        y_out[r..r + 4].copy_from_slice(&sums);
        r += 4;
    }
    while r < rows {
        let row_slice = std::slice::from_raw_parts(weights.as_ptr().add(r * cols), cols);
        y_out[r] = dot_dense_avx512(row_slice, x, QuantFormat::FP8E4M3);
        r += 1;
    }
}

/// Multi-token batched Zen 5 AVX-512 GEMM (`M >= 1`, specialized `M=2..8` fast paths) for dense
/// weight matrices (`F32`, `F16`, `BF16`, `FP8E4M3`), reading each weight row ONCE from DDR5
/// across all `M` tokens simultaneously.
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `f16c` via CPUID.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
pub unsafe fn gemm_dense_strip_avx512(
    weights: &[u8],
    x_batch: &[&[f32]],
    y_batch: &mut [&mut [f32]],
    cols: usize,
    quant: QuantFormat,
) {
    let m = x_batch.len();
    debug_assert_eq!(y_batch.len(), m);
    if m == 0 || cols == 0 {
        return;
    }
    if m == 1 {
        gemv_dense_strip_avx512(weights, x_batch[0], y_batch[0], cols, quant);
        return;
    }
    let mut offset = 0usize;
    while offset < m {
        let chunk = (m - offset).min(8);
        let xb = &x_batch[offset..offset + chunk];
        let yb = &mut y_batch[offset..offset + chunk];
        match chunk {
            1 => gemv_dense_strip_avx512(weights, xb[0], yb[0], cols, quant),
            2 => gemm_dense_dispatch_m::<2>(weights, xb, yb, cols, quant),
            3 => gemm_dense_dispatch_m::<3>(weights, xb, yb, cols, quant),
            4 => gemm_dense_dispatch_m::<4>(weights, xb, yb, cols, quant),
            5 => gemm_dense_dispatch_m::<5>(weights, xb, yb, cols, quant),
            6 => gemm_dense_dispatch_m::<6>(weights, xb, yb, cols, quant),
            7 => gemm_dense_dispatch_m::<7>(weights, xb, yb, cols, quant),
            8 => gemm_dense_dispatch_m::<8>(weights, xb, yb, cols, quant),
            _ => unreachable!(),
        }
        offset += chunk;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
#[inline(never)]
unsafe fn gemm_dense_dispatch_m<const M: usize>(
    weights: &[u8],
    x_batch: &[&[f32]],
    y_batch: &mut [&mut [f32]],
    cols: usize,
    quant: QuantFormat,
) {
    use std::arch::x86_64::*;

    let rows = y_batch[0].len();
    if rows == 0 {
        return;
    }
    let mut x_ptrs = [std::ptr::null::<f32>(); M];
    let mut y_ptrs = [std::ptr::null_mut::<f32>(); M];
    let mut t = 0usize;
    while t < M {
        assert!(x_batch[t].len() >= cols);
        assert!(y_batch[t].len() >= rows);
        x_ptrs[t] = x_batch[t].as_ptr();
        y_ptrs[t] = y_batch[t].as_mut_ptr();
        t += 1;
    }

    macro_rules! dense_gemm_loop {
        ($elem_ty:ty, $pf_elems:expr, $max_m_r4:expr, $load16:expr, $load1:expr) => {{
            let w_base = weights.as_ptr() as *const $elem_ty;
            let mut r = 0usize;
            if M <= $max_m_r4 {
                while r + 4 <= rows {
                    let w0 = w_base.add(r * cols);
                    let w1 = w_base.add((r + 1) * cols);
                    let w2 = w_base.add((r + 2) * cols);
                    let w3 = w_base.add((r + 3) * cols);
                    let mut a0 = [_mm512_setzero_ps(); M];
                    let mut a1 = [_mm512_setzero_ps(); M];
                    let mut a2 = [_mm512_setzero_ps(); M];
                    let mut a3 = [_mm512_setzero_ps(); M];
                    let mut i = 0usize;
                    while i + 16 <= cols {
                        _mm_prefetch(w0.add(i + $pf_elems) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(w1.add(i + $pf_elems) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(w2.add(i + $pf_elems) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(w3.add(i + $pf_elems) as *const i8, _MM_HINT_T0);
                        let v0 = $load16(w0.add(i));
                        let v1 = $load16(w1.add(i));
                        let v2 = $load16(w2.add(i));
                        let v3 = $load16(w3.add(i));
                        let mut t = 0usize;
                        while t < M {
                            let xv = _mm512_loadu_ps((*x_ptrs.get_unchecked(t)).add(i));
                            *a0.get_unchecked_mut(t) = _mm512_fmadd_ps(v0, xv, *a0.get_unchecked(t));
                            *a1.get_unchecked_mut(t) = _mm512_fmadd_ps(v1, xv, *a1.get_unchecked(t));
                            *a2.get_unchecked_mut(t) = _mm512_fmadd_ps(v2, xv, *a2.get_unchecked(t));
                            *a3.get_unchecked_mut(t) = _mm512_fmadd_ps(v3, xv, *a3.get_unchecked(t));
                            t += 1;
                        }
                        i += 16;
                    }
                    let mut s0 = [0.0f32; M];
                    let mut s1 = [0.0f32; M];
                    let mut s2 = [0.0f32; M];
                    let mut s3 = [0.0f32; M];
                    let mut t = 0usize;
                    while t < M {
                        let sums4 = hsum4_zmm_ps(
                            *a0.get_unchecked(t),
                            *a1.get_unchecked(t),
                            *a2.get_unchecked(t),
                            *a3.get_unchecked(t),
                        );
                        let mut tmp = [0.0f32; 4];
                        _mm_storeu_ps(tmp.as_mut_ptr(), sums4);
                        *s0.get_unchecked_mut(t) = tmp[0];
                        *s1.get_unchecked_mut(t) = tmp[1];
                        *s2.get_unchecked_mut(t) = tmp[2];
                        *s3.get_unchecked_mut(t) = tmp[3];
                        t += 1;
                    }
                    while i < cols {
                        let e0 = $load1(w0.add(i));
                        let e1 = $load1(w1.add(i));
                        let e2 = $load1(w2.add(i));
                        let e3 = $load1(w3.add(i));
                        let mut t = 0usize;
                        while t < M {
                            let xv = *(*x_ptrs.get_unchecked(t)).add(i);
                            *s0.get_unchecked_mut(t) += e0 * xv;
                            *s1.get_unchecked_mut(t) += e1 * xv;
                            *s2.get_unchecked_mut(t) += e2 * xv;
                            *s3.get_unchecked_mut(t) += e3 * xv;
                            t += 1;
                        }
                        i += 1;
                    }
                    let mut t = 0usize;
                    while t < M {
                        let yp = (*y_ptrs.get_unchecked(t)).add(r);
                        *yp = *s0.get_unchecked(t);
                        *yp.add(1) = *s1.get_unchecked(t);
                        *yp.add(2) = *s2.get_unchecked(t);
                        *yp.add(3) = *s3.get_unchecked(t);
                        t += 1;
                    }
                    r += 4;
                }
            } else {
                while r + 2 <= rows {
                    let w0 = w_base.add(r * cols);
                    let w1 = w_base.add((r + 1) * cols);
                    let mut a0 = [_mm512_setzero_ps(); M];
                    let mut a1 = [_mm512_setzero_ps(); M];
                    let mut i = 0usize;
                    while i + 16 <= cols {
                        _mm_prefetch(w0.add(i + $pf_elems) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(w1.add(i + $pf_elems) as *const i8, _MM_HINT_T0);
                        let v0 = $load16(w0.add(i));
                        let v1 = $load16(w1.add(i));
                        let mut t = 0usize;
                        while t < M {
                            let xv = _mm512_loadu_ps((*x_ptrs.get_unchecked(t)).add(i));
                            *a0.get_unchecked_mut(t) = _mm512_fmadd_ps(v0, xv, *a0.get_unchecked(t));
                            *a1.get_unchecked_mut(t) = _mm512_fmadd_ps(v1, xv, *a1.get_unchecked(t));
                            t += 1;
                        }
                        i += 16;
                    }
                    let mut s0 = [0.0f32; M];
                    let mut s1 = [0.0f32; M];
                    _mm_storeu_ps(
                        s0.as_mut_ptr(),
                        hsum4_zmm_ps(
                            *a0.get_unchecked(0),
                            *a0.get_unchecked(1),
                            *a0.get_unchecked(2),
                            *a0.get_unchecked(3),
                        ),
                    );
                    _mm_storeu_ps(
                        s1.as_mut_ptr(),
                        hsum4_zmm_ps(
                            *a1.get_unchecked(0),
                            *a1.get_unchecked(1),
                            *a1.get_unchecked(2),
                            *a1.get_unchecked(3),
                        ),
                    );
                    if M == 8 {
                        _mm_storeu_ps(
                            s0.as_mut_ptr().add(4),
                            hsum4_zmm_ps(
                                *a0.get_unchecked(4),
                                *a0.get_unchecked(5),
                                *a0.get_unchecked(6),
                                *a0.get_unchecked(7),
                            ),
                        );
                        _mm_storeu_ps(
                            s1.as_mut_ptr().add(4),
                            hsum4_zmm_ps(
                                *a1.get_unchecked(4),
                                *a1.get_unchecked(5),
                                *a1.get_unchecked(6),
                                *a1.get_unchecked(7),
                            ),
                        );
                    } else {
                        let mut t = 4usize;
                        while t < M {
                            *s0.get_unchecked_mut(t) = _mm512_reduce_add_ps(*a0.get_unchecked(t));
                            *s1.get_unchecked_mut(t) = _mm512_reduce_add_ps(*a1.get_unchecked(t));
                            t += 1;
                        }
                    }
                    while i < cols {
                        let e0 = $load1(w0.add(i));
                        let e1 = $load1(w1.add(i));
                        let mut t = 0usize;
                        while t < M {
                            let xv = *(*x_ptrs.get_unchecked(t)).add(i);
                            *s0.get_unchecked_mut(t) += e0 * xv;
                            *s1.get_unchecked_mut(t) += e1 * xv;
                            t += 1;
                        }
                        i += 1;
                    }
                    let mut t = 0usize;
                    while t < M {
                        let yp = (*y_ptrs.get_unchecked(t)).add(r);
                        *yp = *s0.get_unchecked(t);
                        *yp.add(1) = *s1.get_unchecked(t);
                        t += 1;
                    }
                    r += 2;
                }
            }
            while r < rows {
                let w0 = w_base.add(r * cols);
                let mut acc = [_mm512_setzero_ps(); M];
                let mut i = 0usize;
                while i + 16 <= cols {
                    let v0 = $load16(w0.add(i));
                    let mut t = 0usize;
                    while t < M {
                        *acc.get_unchecked_mut(t) = _mm512_fmadd_ps(
                            v0,
                            _mm512_loadu_ps((*x_ptrs.get_unchecked(t)).add(i)),
                            *acc.get_unchecked(t),
                        );
                        t += 1;
                    }
                    i += 16;
                }
                let mut sums = [0.0f32; M];
                let mut t = 0usize;
                while t < M {
                    *sums.get_unchecked_mut(t) = _mm512_reduce_add_ps(*acc.get_unchecked(t));
                    t += 1;
                }
                while i < cols {
                    let s0 = $load1(w0.add(i));
                    let mut t = 0usize;
                    while t < M {
                        *sums.get_unchecked_mut(t) += s0 * *(*x_ptrs.get_unchecked(t)).add(i);
                        t += 1;
                    }
                    i += 1;
                }
                let mut t = 0usize;
                while t < M {
                    *(*y_ptrs.get_unchecked(t)).add(r) = *sums.get_unchecked(t);
                    t += 1;
                }
                r += 1;
            }
        }};
    }

    match quant {
        QuantFormat::F32 => dense_gemm_loop!(
            f32,
            128,
            4,
            |p: *const f32| _mm512_loadu_ps(p),
            |p: *const f32| *p
        ),
        QuantFormat::F16 => dense_gemm_loop!(
            u16,
            256,
            4,
            |p: *const u16| _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i)),
            |p: *const u16| crate::f16_to_f32(*p)
        ),
        QuantFormat::BF16 => dense_gemm_loop!(
            u16,
            256,
            4,
            |p: *const u16| _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(p as *const __m256i)),
                16,
            )),
            |p: *const u16| crate::bf16_to_f32(*p)
        ),
        QuantFormat::FP8E4M3 => dense_gemm_loop!(
            u8,
            512,
            3,
            |p: *const u8| decode_fp8_e4m3x16_avx512(_mm_loadu_si128(p as *const __m128i)),
            |p: *const u8| FP8_E4M3_TO_F32_LUT[*p as usize]
        ),
        _ => unreachable!("non-dense format passed to gemm_dense_strip_avx512"),
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::{
        avx2_fallback, detect_cpu_features, e8m0_to_f32_half, f32_to_bf16, f32_to_f16,
        repack_raw_gguf_to_tile128, SpinPool, IQ4NL_KVALUES, MXFP4_KVALUES,
    };
    use std::time::Instant;

    fn make_deterministic_raw_matrix(rows: usize, cols: usize, quant: QuantFormat) -> Vec<u8> {
        let blocks_per_row = cols / (quant.block_elems() as usize);
        let bbytes = quant.raw_block_bytes();
        let mut out = vec![0u8; rows * blocks_per_row * bbytes];
        let mut rng: u64 = 0xD1B5_4A32_D192_ED03 ^ (quant as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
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
                        let exp = (next_u8() % 10) << 3;
                        let mant = next_u8() & 0x07;
                        blk[0] = sign | exp | mant;
                    }
                    QuantFormat::Q8_0 => {
                        let d = f32_to_f16(0.004 + 0.001 * ((r + b) % 7) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        for byte in &mut blk[2..34] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::IQ4NL => {
                        let d = f32_to_f16(0.003 + 0.0005 * ((r + b) % 5) as f32);
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        for byte in &mut blk[2..18] {
                            *byte = next_u8();
                        }
                    }
                    QuantFormat::MXFP4 => {
                        blk[0] = if (r + b) % 19 == 0 {
                            (r % 2) as u8
                        } else {
                            118 + (next_u8() & 7)
                        };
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
                    _ => unreachable!(),
                }
            }
        }
        out
    }

    #[test]
    fn avx512_fp8_alu_and_e8m0_and_kvalues_bit_exact() {
        let feat = detect_cpu_features();
        if !feat.has_avx512_tile128() {
            return;
        }
        for i in 0..16 {
            assert_eq!(Q4_NIBBLE_LUT_F32[i], i as f32);
            assert_eq!(IQ4NL_KVALUES_F32[i], IQ4NL_KVALUES[i] as f32);
            assert_eq!(MXFP4_KVALUES_F32[i], MXFP4_KVALUES[i] as f32);
        }

        unsafe {
            use std::arch::x86_64::*;
            for base in (0..256usize).step_by(16) {
                let mut bytes = [0u8; 16];
                for (j, slot) in bytes.iter_mut().enumerate() {
                    *slot = (base + j) as u8;
                }
                let decoded = decode_fp8_e4m3x16_avx512(_mm_loadu_si128(bytes.as_ptr() as *const __m128i));
                let mut out = [0.0f32; 16];
                _mm512_storeu_ps(out.as_mut_ptr(), decoded);
                for (j, &val) in out.iter().enumerate() {
                    let expected = FP8_E4M3_TO_F32_LUT[base + j];
                    assert_eq!(
                        val.to_bits(),
                        expected.to_bits(),
                        "FP8 code 0x{:02X} mismatch: got 0x{:08X}, expected 0x{:08X}",
                        base + j,
                        val.to_bits(),
                        expected.to_bits()
                    );
                }
            }

            for base in (0..256usize).step_by(16) {
                let mut exps = [0u8; 16];
                for (j, slot) in exps.iter_mut().enumerate() {
                    *slot = (base + j) as u8;
                }
                let out = load_e8m0x16_to_f32_half(exps.as_ptr());
                for (j, &val) in out.iter().enumerate() {
                    let expected = e8m0_to_f32_half((base + j) as u8);
                    assert_eq!(
                        val.to_bits(),
                        expected.to_bits(),
                        "E8M0 {} mismatch",
                        base + j
                    );
                }
            }
        }
    }

    #[test]
    fn avx512_tile128_and_dense_batched_gemm_m1_to_m9_parity_within_1e4() {
        let feat = detect_cpu_features();
        if !feat.has_avx512_tile128() {
            return;
        }
        let tile_quants = [
            QuantFormat::Q4K,
            QuantFormat::Q5K,
            QuantFormat::Q6K,
            QuantFormat::IQ4XS,
            QuantFormat::IQ4NL,
            QuantFormat::Q8_0,
            QuantFormat::MXFP4,
            QuantFormat::NVFP4,
        ];
        let dense_quants = [
            QuantFormat::F32,
            QuantFormat::F16,
            QuantFormat::BF16,
            QuantFormat::FP8E4M3,
        ];

        let rows = 35usize;
        let max_m = 9usize;

        for &q in &tile_quants {
            let cols = if q.tile128_k() == 128 { 384usize } else { 512usize };
            let xs: Vec<Vec<f32>> = (0..max_m)
                .map(|t| {
                    (0..cols)
                        .map(|i| (((i + t * 19) as f32) * 0.031).sin() * 0.45)
                        .collect()
                })
                .collect();
            let raw = make_deterministic_raw_matrix(rows, cols, q);
            let tiled = repack_raw_gguf_to_tile128(&raw, rows, cols, q);
            let row_bytes = (cols / (q.block_elems() as usize)) * q.raw_block_bytes();
            let strip_bytes = (cols / (q.tile128_k() as usize)) * (q.tile128_bytes() as usize);

            let mut ref_ys = vec![vec![0.0f32; rows]; max_m];
            for t in 0..max_m {
                for r in 0..rows {
                    ref_ys[t][r] = avx2_fallback::dot_raw_row_scalar(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &xs[t],
                        q,
                    );
                }
            }

            for m in 1..=max_m {
                let x_refs: Vec<&[f32]> = xs[..m].iter().map(|v| v.as_slice()).collect();
                let mut simd_ys = vec![vec![0.0f32; rows]; m];
                for tr in 0..rows.div_ceil(OFLO_TILE_ROWS) {
                    let r0 = tr * OFLO_TILE_ROWS;
                    let r1 = (r0 + OFLO_TILE_ROWS).min(rows);
                    let strip = &tiled[tr * strip_bytes..(tr + 1) * strip_bytes];
                    let mut y_refs: Vec<&mut [f32]> =
                        simd_ys.iter_mut().map(|v| &mut v[r0..r1]).collect();
                    unsafe {
                        gemm_tile128_strip_avx512(strip, &x_refs, &mut y_refs, cols, q);
                    }
                }
                let mut max_err = 0.0f32;
                for t in 0..m {
                    for r in 0..rows {
                        let e = (ref_ys[t][r] - simd_ys[t][r]).abs();
                        if e > max_err {
                            max_err = e;
                        }
                    }
                }
                assert!(
                    max_err <= 1e-4,
                    "{q:?} M={m} batched GEMM error {max_err} > 1e-4"
                );
            }
        }

        let dense_cols = 531usize;
        let dense_xs: Vec<Vec<f32>> = (0..max_m)
            .map(|t| {
                (0..dense_cols)
                    .map(|i| (((i + t * 23) as f32) * 0.029).cos() * 0.4)
                    .collect()
            })
            .collect();
        for &q in &dense_quants {
            let raw = make_deterministic_raw_matrix(rows, dense_cols, q);
            let row_bytes = dense_cols * q.raw_block_bytes();
            let mut ref_ys = vec![vec![0.0f32; rows]; max_m];
            for t in 0..max_m {
                for r in 0..rows {
                    ref_ys[t][r] = avx2_fallback::dot_raw_row_scalar(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &dense_xs[t],
                        q,
                    );
                }
            }
            for m in 1..=max_m {
                let x_refs: Vec<&[f32]> = dense_xs[..m].iter().map(|v| v.as_slice()).collect();
                let mut simd_ys = vec![vec![0.0f32; rows]; m];
                let mut y_refs: Vec<&mut [f32]> =
                    simd_ys.iter_mut().map(|v| v.as_mut_slice()).collect();
                unsafe {
                    gemm_dense_strip_avx512(&raw, &x_refs, &mut y_refs, dense_cols, q);
                }
                let mut max_err = 0.0f32;
                for t in 0..m {
                    for r in 0..rows {
                        let e = (ref_ys[t][r] - simd_ys[t][r]).abs();
                        if e > max_err {
                            max_err = e;
                        }
                    }
                }
                assert!(
                    max_err <= 1e-4,
                    "{q:?} dense M={m} batched GEMM error {max_err} > 1e-4"
                );
            }
        }
    }

    #[test]
    fn avx512_zen5_out_of_l3_bandwidth_and_batched_speedup() {
        let feat = detect_cpu_features();
        if !feat.has_avx512_tile128() {
            return;
        }
        let pool = SpinPool::global();
        let target_bytes: usize = if cfg!(debug_assertions) {
            2 * 1024 * 1024
        } else {
            256 * 1024 * 1024
        };
        let cols = 2048usize;
        let q = QuantFormat::Q4K;
        let k_tiles = cols / (q.tile128_k() as usize);
        let strip_bytes = k_tiles * (q.tile128_bytes() as usize);
        let num_strips = target_bytes.div_ceil(strip_bytes);
        let rows = num_strips * OFLO_TILE_ROWS;
        let bytes = num_strips * strip_bytes;

        let mut tiled = vec![0x5Au8; bytes];
        let f16_small = f32_to_f16(0.001).to_le_bytes();
        for t in 0..(num_strips * k_tiles) {
            let off = t * (q.tile128_bytes() as usize);
            for lr in 0..32 {
                tiled[off + lr * 2..off + lr * 2 + 2].copy_from_slice(&f16_small);
                tiled[off + 64 + lr * 2..off + 64 + lr * 2 + 2].copy_from_slice(&f16_small);
            }
        }

        let xs: Vec<Vec<f32>> = (0..4)
            .map(|t| (0..cols).map(|i| (((i + t * 17) as f32) * 0.013).sin()).collect())
            .collect();
        let mut y1 = vec![0.0f32; rows];
        let mut y4 = vec![vec![0.0f32; rows]; 4];

        let run_m1 = |y_out: &mut [f32]| {
            let y_addr = y_out.as_mut_ptr() as usize;
            pool.parallel_for(num_strips, |s, e| {
                for tr in s..e {
                    let row0 = tr * OFLO_TILE_ROWS;
                    let strip = &tiled[tr * strip_bytes..(tr + 1) * strip_bytes];
                    let ys = unsafe { std::slice::from_raw_parts_mut((y_addr as *mut f32).add(row0), OFLO_TILE_ROWS) };
                    unsafe {
                        gemv_tile128_strip_avx512(strip, &xs[0], ys, cols, q);
                    }
                }
            });
        };

        let run_m4 = |ys_out: &mut [Vec<f32>]| {
            let addrs: [usize; 4] = [
                ys_out[0].as_mut_ptr() as usize,
                ys_out[1].as_mut_ptr() as usize,
                ys_out[2].as_mut_ptr() as usize,
                ys_out[3].as_mut_ptr() as usize,
            ];
            let x_refs: [&[f32]; 4] = [&xs[0], &xs[1], &xs[2], &xs[3]];
            pool.parallel_for(num_strips, |s, e| {
                for tr in s..e {
                    let row0 = tr * OFLO_TILE_ROWS;
                    let strip = &tiled[tr * strip_bytes..(tr + 1) * strip_bytes];
                    let mut y_refs: [&mut [f32]; 4] = unsafe {
                        [
                            std::slice::from_raw_parts_mut((addrs[0] as *mut f32).add(row0), OFLO_TILE_ROWS),
                            std::slice::from_raw_parts_mut((addrs[1] as *mut f32).add(row0), OFLO_TILE_ROWS),
                            std::slice::from_raw_parts_mut((addrs[2] as *mut f32).add(row0), OFLO_TILE_ROWS),
                            std::slice::from_raw_parts_mut((addrs[3] as *mut f32).add(row0), OFLO_TILE_ROWS),
                        ]
                    };
                    unsafe {
                        gemm_tile128_strip_avx512(strip, &x_refs, &mut y_refs, cols, q);
                    }
                }
            });
        };

        run_m1(&mut y1);
        run_m4(&mut y4);

        let iters = if cfg!(debug_assertions) { 1 } else { 10 };
        let mut best_dt1 = f64::INFINITY;
        for _ in 0..iters {
            let t0 = Instant::now();
            run_m1(&mut y1);
            best_dt1 = best_dt1.min(t0.elapsed().as_secs_f64());
        }
        let gbps_m1 = (bytes as f64) / best_dt1 / 1e9;

        let mut best_dt4 = f64::INFINITY;
        for _ in 0..iters {
            let t1 = Instant::now();
            run_m4(&mut y4);
            best_dt4 = best_dt4.min(t1.elapsed().as_secs_f64());
        }
        let eff_gbps_m4 = (4.0 * bytes as f64) / best_dt4 / 1e9;
        let speedup_m4 = (4.0 * best_dt1) / best_dt4;

        let max_diff = y1
            .iter()
            .zip(y4[0].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-4, "M=4 vs M=1 drift {max_diff} > 1e-4");
        assert!(y1.iter().all(|v| v.is_finite()));
        let min_gbps = if cfg!(debug_assertions) { 0.01 } else { 0.1 };
        assert!(gbps_m1 > min_gbps, "unexpectedly low debug/release throughput: {gbps_m1:.3} GB/s");
        if !cfg!(debug_assertions) {
            assert!(
                speedup_m4 > 1.2,
                "expected M=4 speedup > 1.2x in release, got {speedup_m4:.2}x"
            );
        }
        eprintln!(
            "[avx512 Q4_K {:.1} MiB] M=1: {:.2} GB/s | M=4 eff: {:.2} GB/s ({:.2}x speedup vs 4x M=1)",
            bytes as f64 / (1024.0 * 1024.0),
            gbps_m1,
            eff_gbps_m4,
            speedup_m4
        );
    }
}
