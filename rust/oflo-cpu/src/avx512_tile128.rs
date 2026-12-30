//! Hand-tuned AMD Zen 5 AVX-512 (`avx512f,avx512bw,avx512vl,f16c`) single-copy `OfloTile128`
//! microkernels for `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL`, `Q8_0`, `MXFP4`, `FP8`,
//! `BF16`, `F16`, and `F32`.
//!
//! **Memory-Bandwidth Architecture:**
//! - Walks each 32-row `OfloTile128` strip `kt`-outer, `row`-inner so the weight slab
//!   streams 100% sequentially from DDR5 (saturating dual-channel hardware prefetchers).
//! - Batch-converts 16/32 FP16 tile scales in 1-2 hardware `_mm512_cvtph_ps` instructions.
//! - Uses 1-cycle `_mm256_shuffle_epi8` register LUTs for `IQ4_XS`, `IQ4_NL`, and `MXFP4`.
//! - Accumulates in IEEE FP32 (matching scalar FP32 reference within `< 1e-5`).

#[cfg(target_arch = "x86_64")]
use crate::{
    e8m0_to_f32_half, QuantFormat, FP8_E4M3_TO_F32_LUT, IQ4NL_KVALUES, MXFP4_KVALUES,
    OFLO_TILE_ROWS,
};

#[cfg(target_arch = "x86_64")]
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

/// Dispatches Zen 5 AVX-512 GEMV over one 32-row `OfloTile128` strip (`[valid_rows, cols]`).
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
        _ => unreachable!("quant {quant:?} handled by avx512_lowbit or dense path"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_q4k_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    y_out.fill(0.0);
    let k_tiles = cols / 256;
    let tbytes = 4608usize;
    let mask_lo = _mm256_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        let mut xv = [_mm512_setzero_ps(); 16];
        let mut x_sum32 = [0.0f32; 8];
        for s in 0..8 {
            let v0 = _mm512_loadu_ps(x_ptr.add(s * 32));
            let v1 = _mm512_loadu_ps(x_ptr.add(s * 32 + 16));
            xv[s * 2] = v0;
            xv[s * 2 + 1] = v1;
            x_sum32[s] = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1));
        }

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(512) as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(1024) as *const i8, _MM_HINT_T0);
        }

        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let dmin_arr = load_f16x32_to_f32(tile.add(64) as *const u16);
        let scales_base = tile.add(128);
        let qs_base = tile.add(512);

        for lr in 0..valid_rows {
            let d = d_arr[lr];
            let dmin = dmin_arr[lr];
            let sc_slice = std::slice::from_raw_parts(scales_base.add(lr * 12), 12);
            let qrow = qs_base.add(lr * 128);
            if lr + 2 < valid_rows {
                _mm_prefetch(qs_base.add((lr + 2) * 128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(qs_base.add((lr + 2) * 128 + 64) as *const i8, _MM_HINT_T0);
            }

            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut min_corr = 0.0f32;

            for g in 0..4 {
                let raw32 = _mm256_loadu_si256(qrow.add(g * 32) as *const __m256i);
                let lo32 = _mm256_and_si256(raw32, mask_lo);
                let hi32 = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask_lo);

                let s0 = g * 2;
                let (sc0, m0) = get_scale_min_k4(s0, sc_slice);
                let dl0 = _mm512_set1_ps(d * (sc0 as f32));
                min_corr += dmin * (m0 as f32) * x_sum32[s0];

                let lo_a = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(lo32)));
                let lo_b =
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(lo32, 1)));
                let p0 = _mm512_fmadd_ps(lo_a, xv[s0 * 2], _mm512_mul_ps(lo_b, xv[s0 * 2 + 1]));
                acc0 = _mm512_fmadd_ps(dl0, p0, acc0);

                let s1 = s0 + 1;
                let (sc1, m1) = get_scale_min_k4(s1, sc_slice);
                let dl1 = _mm512_set1_ps(d * (sc1 as f32));
                min_corr += dmin * (m1 as f32) * x_sum32[s1];

                let hi_a = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(hi32)));
                let hi_b =
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(hi32, 1)));
                let p1 = _mm512_fmadd_ps(hi_a, xv[s1 * 2], _mm512_mul_ps(hi_b, xv[s1 * 2 + 1]));
                acc1 = _mm512_fmadd_ps(dl1, p1, acc1);
            }

            y_out[lr] += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) - min_corr;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_q5k_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    y_out.fill(0.0);
    let k_tiles = cols / 256;
    let tbytes = 5632usize;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let zero256 = _mm256_setzero_si256();
    let sixteen256 = _mm256_set1_epi8(16);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        let mut xv = [_mm512_setzero_ps(); 16];
        let mut x_sum32 = [0.0f32; 8];
        for s in 0..8 {
            let v0 = _mm512_loadu_ps(x_ptr.add(s * 32));
            let v1 = _mm512_loadu_ps(x_ptr.add(s * 32 + 16));
            xv[s * 2] = v0;
            xv[s * 2 + 1] = v1;
            x_sum32[s] = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1));
        }

        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let dmin_arr = load_f16x32_to_f32(tile.add(64) as *const u16);
        let scales_base = tile.add(128);
        let qh_base = tile.add(512);
        let qs_base = tile.add(1536);

        for lr in 0..valid_rows {
            let d = d_arr[lr];
            let dmin = dmin_arr[lr];
            let sc_slice = std::slice::from_raw_parts(scales_base.add(lr * 12), 12);
            let qh32 = _mm256_loadu_si256(qh_base.add(lr * 32) as *const __m256i);
            let qrow = qs_base.add(lr * 128);

            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut min_corr = 0.0f32;

            for g in 0..4 {
                let raw32 = _mm256_loadu_si256(qrow.add(g * 32) as *const __m256i);

                let s0 = g * 2;
                let hbit0 = _mm256_set1_epi8((1u8 << s0) as i8);
                let hb0 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh32, hbit0), zero256),
                    sixteen256,
                );
                let q0 = _mm256_or_si256(_mm256_and_si256(raw32, mask_lo), hb0);

                let (sc0, m0) = get_scale_min_k4(s0, sc_slice);
                let dl0 = _mm512_set1_ps(d * (sc0 as f32));
                min_corr += dmin * (m0 as f32) * x_sum32[s0];

                let q0_a = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q0)));
                let q0_b =
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q0, 1)));
                let p0 = _mm512_fmadd_ps(q0_a, xv[s0 * 2], _mm512_mul_ps(q0_b, xv[s0 * 2 + 1]));
                acc0 = _mm512_fmadd_ps(dl0, p0, acc0);

                let s1 = s0 + 1;
                let hbit1 = _mm256_set1_epi8((1u8 << s1) as i8);
                let hb1 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh32, hbit1), zero256),
                    sixteen256,
                );
                let q1 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask_lo),
                    hb1,
                );

                let (sc1, m1) = get_scale_min_k4(s1, sc_slice);
                let dl1 = _mm512_set1_ps(d * (sc1 as f32));
                min_corr += dmin * (m1 as f32) * x_sum32[s1];

                let q1_a = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q1)));
                let q1_b =
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q1, 1)));
                let p1 = _mm512_fmadd_ps(q1_a, xv[s1 * 2], _mm512_mul_ps(q1_b, xv[s1 * 2 + 1]));
                acc1 = _mm512_fmadd_ps(dl1, p1, acc1);
            }

            y_out[lr] += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) - min_corr;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_q6k_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    y_out.fill(0.0);
    let k_tiles = cols / 256;
    let tbytes = 6720usize;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_3 = _mm256_set1_epi8(0x03);
    let sub32 = _mm256_set1_epi8(32);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        let mut xv = [_mm512_setzero_ps(); 16];
        for (i, slot) in xv.iter_mut().enumerate() {
            *slot = _mm512_loadu_ps(x_ptr.add(i * 16));
        }

        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let sc_base = tile.add(64) as *const i8;
        let qh_base = tile.add(576);
        let ql_base = tile.add(2624);

        for lr in 0..valid_rows {
            let d = d_arr[lr];
            let sc_row = sc_base.add(lr * 16);
            let qh_row = qh_base.add(lr * 64);
            let ql_row = ql_base.add(lr * 128);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();

            for half_idx in 0..2 {
                let ql0 = _mm256_loadu_si256(ql_row.add(half_idx * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql_row.add(half_idx * 64 + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(qh_row.add(half_idx * 32) as *const __m256i);
                let sc = sc_row.add(half_idx * 8);
                let x_base = half_idx * 8;

                let q0_lo = _mm256_and_si256(ql0, mask_lo);
                let q1_lo = _mm256_and_si256(ql1, mask_lo);
                let q2_lo = _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo);
                let q3_lo = _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo);

                let h0 = _mm256_slli_epi16(_mm256_and_si256(qh, mask_3), 4);
                let h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask_3), 4);
                let h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask_3), 4);
                let h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask_3), 4);

                let quarters = [
                    _mm256_sub_epi8(_mm256_or_si256(q0_lo, h0), sub32),
                    _mm256_sub_epi8(_mm256_or_si256(q1_lo, h1), sub32),
                    _mm256_sub_epi8(_mm256_or_si256(q2_lo, h2), sub32),
                    _mm256_sub_epi8(_mm256_or_si256(q3_lo, h3), sub32),
                ];

                for (qi, &qv) in quarters.iter().enumerate() {
                    let s_a = _mm512_set1_ps(d * (*sc.add(qi * 2) as f32));
                    let s_b = _mm512_set1_ps(d * (*sc.add(qi * 2 + 1) as f32));
                    let va = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(qv)));
                    let vb =
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(qv, 1)));
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(s_a, va), xv[x_base + qi * 2], acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_mul_ps(s_b, vb), xv[x_base + qi * 2 + 1], acc1);
                }
            }

            y_out[lr] += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_iq4xs_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    y_out.fill(0.0);
    let k_tiles = cols / 256;
    let tbytes = 4352usize;
    let lut128 = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 256);

        let mut xv = [_mm512_setzero_ps(); 16];
        for (i, slot) in xv.iter_mut().enumerate() {
            *slot = _mm512_loadu_ps(x_ptr.add(i * 16));
        }

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(256) as *const i8, _MM_HINT_T0);
        }

        let d_arr = load_f16x32_to_f32(tile as *const u16);
        let sh_base = tile.add(64) as *const u16;
        let sl_base = tile.add(128);
        let qs_base = tile.add(256);

        for lr in 0..valid_rows {
            let d = d_arr[lr];
            let sh = *sh_base.add(lr);
            let sl = sl_base.add(lr * 4);
            let qrow = qs_base.add(lr * 128);
            if lr + 2 < valid_rows {
                _mm_prefetch(qs_base.add((lr + 2) * 128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(qs_base.add((lr + 2) * 128 + 64) as *const i8, _MM_HINT_T0);
            }
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();

            for sub in 0..8 {
                let sl_byte = *sl.add(sub >> 1);
                let ls = (((sl_byte >> (4 * (sub & 1))) & 0x0F) as i32)
                    | ((((sh >> (2 * sub)) & 3) as i32) << 4);
                let dl = _mm512_set1_ps(d * ((ls - 32) as f32));

                let raw16 = _mm_loadu_si128(qrow.add(sub * 16) as *const __m128i);
                let lo_idx = _mm_and_si128(raw16, mask_lo);
                let hi_idx = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                let vals_i8 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi_idx, lo_idx));

                let va = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(vals_i8)));
                let vb = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(
                    vals_i8, 1,
                )));
                let p = _mm512_fmadd_ps(va, xv[sub * 2], _mm512_mul_ps(vb, xv[sub * 2 + 1]));
                if (sub & 1) == 0 {
                    acc0 = _mm512_fmadd_ps(dl, p, acc0);
                } else {
                    acc1 = _mm512_fmadd_ps(dl, p, acc1);
                }
            }

            y_out[lr] += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_iq4nl_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    y_out.fill(0.0);
    let k_tiles = cols / 128;
    let tbytes = 2304usize;
    let lut128 = _mm_loadu_si128(IQ4NL_KVALUES.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 128);

        let mut xv = [_mm512_setzero_ps(); 8];
        for (i, slot) in xv.iter_mut().enumerate() {
            *slot = _mm512_loadu_ps(x_ptr.add(i * 16));
        }

        let d_base = tile as *const u16;
        let qs_base = tile.add(256);

        for (lr, y_slot) in y_out.iter_mut().enumerate().take(valid_rows) {
            let d4 = load_f16x4_to_f32(d_base.add(lr * 4));
            let qrow = qs_base.add(lr * 64);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();

            for sub in 0..4 {
                let d = _mm512_set1_ps(d4[sub]);
                let raw16 = _mm_loadu_si128(qrow.add(sub * 16) as *const __m128i);
                let lo_idx = _mm_and_si128(raw16, mask_lo);
                let hi_idx = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                let vals_i8 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi_idx, lo_idx));

                let va = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(vals_i8)));
                let vb = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(
                    vals_i8, 1,
                )));
                let p = _mm512_fmadd_ps(va, xv[sub * 2], _mm512_mul_ps(vb, xv[sub * 2 + 1]));
                if (sub & 1) == 0 {
                    acc0 = _mm512_fmadd_ps(d, p, acc0);
                } else {
                    acc1 = _mm512_fmadd_ps(d, p, acc1);
                }
            }

            *y_slot += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_mxfp4_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    y_out.fill(0.0);
    let k_tiles = cols / 128;
    let tbytes = 2176usize;
    let lut128 = _mm_loadu_si128(MXFP4_KVALUES.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_lo = _mm_set1_epi8(0x0F);

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 128);

        let mut xv = [_mm512_setzero_ps(); 8];
        for (i, slot) in xv.iter_mut().enumerate() {
            *slot = _mm512_loadu_ps(x_ptr.add(i * 16));
        }

        let e_base = tile;
        let qs_base = tile.add(128);

        for (lr, y_slot) in y_out.iter_mut().enumerate().take(valid_rows) {
            let erow = e_base.add(lr * 4);
            let qrow = qs_base.add(lr * 64);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();

            for sub in 0..4 {
                let d = _mm512_set1_ps(e8m0_to_f32_half(*erow.add(sub)));
                let raw16 = _mm_loadu_si128(qrow.add(sub * 16) as *const __m128i);
                let lo_idx = _mm_and_si128(raw16, mask_lo);
                let hi_idx = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);
                let vals_i8 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi_idx, lo_idx));

                let va = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(vals_i8)));
                let vb = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(
                    vals_i8, 1,
                )));
                let p = _mm512_fmadd_ps(va, xv[sub * 2], _mm512_mul_ps(vb, xv[sub * 2 + 1]));
                if (sub & 1) == 0 {
                    acc0 = _mm512_fmadd_ps(d, p, acc0);
                } else {
                    acc1 = _mm512_fmadd_ps(d, p, acc1);
                }
            }

            *y_slot += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn gemv_q8_0_tile128_avx512(tile_strip: &[u8], x: &[f32], y_out: &mut [f32], cols: usize) {
    use std::arch::x86_64::*;

    let valid_rows = y_out.len();
    y_out.fill(0.0);
    let k_tiles = cols / 128;
    let tbytes = 4352usize;

    for kt in 0..k_tiles {
        let tile = tile_strip.as_ptr().add(kt * tbytes);
        let x_ptr = x.as_ptr().add(kt * 128);

        let mut xv = [_mm512_setzero_ps(); 8];
        for (i, slot) in xv.iter_mut().enumerate() {
            *slot = _mm512_loadu_ps(x_ptr.add(i * 16));
        }

        if kt + 1 < k_tiles {
            let next_tile = tile.add(tbytes);
            _mm_prefetch(next_tile as *const i8, _MM_HINT_T0);
            _mm_prefetch(next_tile.add(256) as *const i8, _MM_HINT_T0);
        }

        let d_base = tile as *const u16;
        let qs_base = tile.add(256);

        let mut lr = 0usize;
        while lr + 4 <= valid_rows {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();

            let d0 = load_f16x4_to_f32(d_base.add(lr * 4));
            let d1 = load_f16x4_to_f32(d_base.add((lr + 1) * 4));
            let d2 = load_f16x4_to_f32(d_base.add((lr + 2) * 4));
            let d3 = load_f16x4_to_f32(d_base.add((lr + 3) * 4));
            let q0 = qs_base.add(lr * 128);
            let q1 = qs_base.add((lr + 1) * 128);
            let q2 = qs_base.add((lr + 2) * 128);
            let q3 = qs_base.add((lr + 3) * 128);

            for sub in 0..4 {
                let x0 = xv[sub * 2];
                let x1 = xv[sub * 2 + 1];
                let off = sub * 32;

                macro_rules! accum_row {
                    ($acc:ident, $darr:ident, $qp:ident) => {
                        let dv = _mm512_set1_ps($darr[sub]);
                        let lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            $qp.add(off) as *const __m128i,
                        )));
                        let hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            $qp.add(off + 16) as *const __m128i,
                        )));
                        let p = _mm512_fmadd_ps(lo, x0, _mm512_mul_ps(hi, x1));
                        $acc = _mm512_fmadd_ps(dv, p, $acc);
                    };
                }
                accum_row!(a0, d0, q0);
                accum_row!(a1, d1, q1);
                accum_row!(a2, d2, q2);
                accum_row!(a3, d3, q3);
            }

            y_out[lr] += _mm512_reduce_add_ps(a0);
            y_out[lr + 1] += _mm512_reduce_add_ps(a1);
            y_out[lr + 2] += _mm512_reduce_add_ps(a2);
            y_out[lr + 3] += _mm512_reduce_add_ps(a3);
            lr += 4;
        }
        while lr < valid_rows {
            let d4 = load_f16x4_to_f32(d_base.add(lr * 4));
            let qrow = qs_base.add(lr * 128);
            let mut acc_v = _mm512_setzero_ps();
            for sub in 0..4 {
                let dv = _mm512_set1_ps(d4[sub]);
                let lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    qrow.add(sub * 32) as *const __m128i,
                )));
                let hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    qrow.add(sub * 32 + 16) as *const __m128i,
                )));
                let p = _mm512_fmadd_ps(lo, xv[sub * 2], _mm512_mul_ps(hi, xv[sub * 2 + 1]));
                acc_v = _mm512_fmadd_ps(dv, p, acc_v);
            }
            y_out[lr] += _mm512_reduce_add_ps(acc_v);
            lr += 1;
        }
    }
}

/// Zen 5 AVX-512 dense row dot product for `F32`, `F16`, `BF16`, and `FP8E4M3`.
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
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i)), _mm512_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i + 16)), _mm512_loadu_ps(x_ptr.add(i + 16)), acc1);
                acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i + 32)), _mm512_loadu_ps(x_ptr.add(i + 32)), acc2);
                acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(w_ptr.add(i + 48)), _mm512_loadu_ps(x_ptr.add(i + 48)), acc3);
                i += 64;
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
            let mut i = 0usize;
            while i + 32 <= n {
                let w0 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add(i) as *const __m256i));
                let w1 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add(i + 16) as *const __m256i));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x_ptr.add(i + 16)), acc1);
                i += 32;
            }
            let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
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
            let mut i = 0usize;
            while i + 32 <= n {
                let u0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add(i) as *const __m256i));
                let u1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                    w_ptr.add(i + 16) as *const __m256i,
                ));
                let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(u0, 16));
                let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(u1, 16));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x_ptr.add(i + 16)), acc1);
                i += 32;
            }
            let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            while i < n {
                sum += crate::bf16_to_f32(*w_ptr.add(i)) * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        QuantFormat::FP8E4M3 => {
            let w_ptr = row_bytes.as_ptr();
            let lut_ptr = FP8_E4M3_TO_F32_LUT.as_ptr();
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                let idx0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(w_ptr.add(i) as *const __m128i));
                let idx1 =
                    _mm512_cvtepu8_epi32(_mm_loadu_si128(w_ptr.add(i + 16) as *const __m128i));
                let w0 = _mm512_i32gather_ps(idx0, lut_ptr, 4);
                let w1 = _mm512_i32gather_ps(idx1, lut_ptr, 4);
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptr.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x_ptr.add(i + 16)), acc1);
                i += 32;
            }
            let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            while i < n {
                sum += FP8_E4M3_TO_F32_LUT[*w_ptr.add(i) as usize] * *x_ptr.add(i);
                i += 1;
            }
            sum
        }
        _ => unreachable!("non-dense format passed to dot_dense_avx512"),
    }
}

/// 4-row unrolled Zen 5 AVX-512 GEMV for dense `F32` weight slices (reuses `x` across 4 rows).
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
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= cols {
            let xv = _mm512_loadu_ps(x_ptr.add(i));
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0.add(i)), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1.add(i)), xv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2.add(i)), xv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3.add(i)), xv, a3);
            i += 16;
        }
        let mut s0 = _mm512_reduce_add_ps(a0);
        let mut s1 = _mm512_reduce_add_ps(a1);
        let mut s2 = _mm512_reduce_add_ps(a2);
        let mut s3 = _mm512_reduce_add_ps(a3);
        while i < cols {
            let xv = *x_ptr.add(i);
            s0 += *w0.add(i) * xv;
            s1 += *w1.add(i) * xv;
            s2 += *w2.add(i) * xv;
            s3 += *w3.add(i) * xv;
            i += 1;
        }
        y_out[r] = s0;
        y_out[r + 1] = s1;
        y_out[r + 2] = s2;
        y_out[r + 3] = s3;
        r += 4;
    }
    while r < rows {
        let row_slice = std::slice::from_raw_parts(weights.as_ptr().add(r * cols * 4), cols * 4);
        y_out[r] = dot_dense_avx512(row_slice, x, QuantFormat::F32);
        r += 1;
    }
}
