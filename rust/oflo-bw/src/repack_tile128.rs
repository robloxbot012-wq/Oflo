//! Exact Single-Copy `OfloTile128` 32-row 64-byte-aligned SoA SIMD Repacker & `0 ULP` Verifier.
//!
//! Matches `cuda/include/oflo_tile128.cuh` and `oflo-cpu` bit-for-bit with **0.0% byte bloat**
//! on 32-row aligned matrices across all 18 `QuantFormat` variants.
//!
//! Hot-path formats (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q8_0`, `MXFP4`) use
//! runtime-dispatched AVX-512 VBMI (`VPERMI2B`), AVX-512F/BW/VL (512-bit ZMM), and AVX2 (256-bit
//! YMM) cache-blocked 4-row-unrolled SIMD kernels with portable scalar fallback. Also packs routed
//! MoE `[gate, up, down]` triples directly into a single 4 KiB-aligned slab (`3x` fewer NVMe IOPS)
//! with exact 64B ZMM / 128B Blackwell warp alignment and zero intermediate copies.

use crate::format::OfloBwExpertSlice;
use crate::BwError;
use oflo_gguf::ref_dequant::dequant_matrix_raw_gguf;
use oflo_tensor::{ExpertSlabLayout, QuantFormat, RepackLayout, OFLO_TILE128_ROWS};
use std::ptr;
use std::sync::OnceLock;

pub const OFLO_TILE_ROWS: usize = OFLO_TILE128_ROWS as usize;

/// Active SIMD instruction set used by the `OfloTile128` repacker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepackIsa {
    Scalar,
    Avx2,
    Avx512,
    Avx512Vbmi,
}

static DETECTED_ISA: OnceLock<RepackIsa> = OnceLock::new();

/// Returns the best SIMD ISA supported by the current host CPU (cached once).
#[inline]
pub fn active_repack_isa() -> RepackIsa {
    *DETECTED_ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                if std::arch::is_x86_feature_detected!("avx512vbmi") {
                    return RepackIsa::Avx512Vbmi;
                }
                return RepackIsa::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return RepackIsa::Avx2;
            }
        }
        RepackIsa::Scalar
    })
}

/// Exact bit-for-bit repacker from row-major raw GGUF blocks `[rows, cols]` into a caller-supplied
/// `OfloTile128` SoA output buffer (`0` heap allocations). Returns bytes written.
pub fn repack_raw_gguf_to_tile128_into(
    raw_gguf: &[u8],
    out: &mut [u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
) -> Result<usize, BwError> {
    let expected_raw = quant.raw_matrix_bytes(rows as u64, cols as u64) as usize;
    if raw_gguf.len() < expected_raw {
        return Err(BwError::InvalidShape(format!(
            "raw_gguf len {} < expected {} for [{rows}, {cols}] {quant:?}",
            raw_gguf.len(),
            expected_raw
        )));
    }
    if !quant.supports_tile128() {
        if out.len() < expected_raw {
            return Err(BwError::InvalidShape(format!(
                "tile128 out len {} < expected {} for [{rows}, {cols}] {quant:?}",
                out.len(),
                expected_raw
            )));
        }
        if expected_raw == 0 {
            return Ok(0);
        }
        out[..expected_raw].copy_from_slice(&raw_gguf[..expected_raw]);
        return Ok(expected_raw);
    }
    let expected_out = quant.tile128_matrix_bytes(rows as u64, cols as u64) as usize;
    if out.len() < expected_out {
        return Err(BwError::InvalidShape(format!(
            "tile128 out len {} < expected {} for [{rows}, {cols}] {quant:?}",
            out.len(),
            expected_out
        )));
    }
    if expected_out == 0 {
        return Ok(0);
    }

    let tk = quant.tile128_k() as usize;
    if !cols.is_multiple_of(tk) {
        return Err(BwError::InvalidShape(format!(
            "cols ({cols}) must be a multiple of tile128_k ({tk}) for {quant:?}"
        )));
    }

    unsafe {
        repack_matrix_raw_ptr(
            raw_gguf.as_ptr(),
            out.as_mut_ptr(),
            rows,
            cols,
            quant,
            active_repack_isa(),
            expected_out >= 32 * 1024 * 1024,
        );
    }
    Ok(expected_out)
}

/// Exact bit-for-bit repacker from row-major raw GGUF blocks `[rows, cols]` into
/// single-copy 32-row 64B-aligned `OfloTile128` SoA layout (`0.0%` byte bloat when
/// `rows % 32 == 0`). Dense formats (`F32`/`F16`/`BF16`/`FP8E4M3`) are preserved verbatim.
pub fn repack_raw_gguf_to_tile128(
    raw_gguf: &[u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
) -> Result<Vec<u8>, BwError> {
    repack_raw_gguf_to_tile128_with_isa(raw_gguf, rows, cols, quant, active_repack_isa())
}

fn repack_raw_gguf_to_tile128_with_isa(
    raw_gguf: &[u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    isa: RepackIsa,
) -> Result<Vec<u8>, BwError> {
    let expected_raw = quant.raw_matrix_bytes(rows as u64, cols as u64) as usize;
    if raw_gguf.len() < expected_raw {
        return Err(BwError::InvalidShape(format!(
            "raw_gguf len {} < expected {} for [{rows}, {cols}] {quant:?}",
            raw_gguf.len(),
            expected_raw
        )));
    }
    if !quant.supports_tile128() {
        return Ok(raw_gguf[..expected_raw].to_vec());
    }

    let tk = quant.tile128_k() as usize;
    if !cols.is_multiple_of(tk) {
        return Err(BwError::InvalidShape(format!(
            "cols ({cols}) must be a multiple of tile128_k ({tk}) for {quant:?}"
        )));
    }

    let out_len = quant.tile128_matrix_bytes(rows as u64, cols as u64) as usize;
    if out_len == 0 {
        return Ok(Vec::new());
    }

    // Allocate without redundant zero-fill: every byte in full 32-row strips is overwritten
    // (0.0% internal gaps), and any partial tail strip (< 32 rows) is explicitly zeroed first.
    // For fresh allocations >= 4 MiB, parallelize across physical cores so OS page faults and
    // DDR5 streaming run concurrently (MoE expert matrices < 4 MiB stay zero-overhead single-thread).
    let mut out = Vec::<u8>::with_capacity(out_len);
    unsafe {
        repack_matrix_raw_ptr(
            raw_gguf.as_ptr(),
            out.as_mut_ptr(),
            rows,
            cols,
            quant,
            isa,
            out_len >= 4 * 1024 * 1024,
        );
        out.set_len(out_len);
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct SendConstPtr(*const u8);
unsafe impl Send for SendConstPtr {}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);
unsafe impl Send for SendMutPtr {}

/// Dispatches repacking across all 32-row strips of `[rows, cols]`.
///
/// # Safety
/// - `src` must be valid for reads of `quant.raw_matrix_bytes(rows, cols)` bytes.
/// - `dst` must be valid for writes of `quant.tile128_matrix_bytes(rows, cols)` bytes.
/// - `quant.is_quantized()` must be true and `cols % quant.tile128_k() == 0`.
unsafe fn repack_matrix_raw_ptr(
    src: *const u8,
    dst: *mut u8,
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    isa: RepackIsa,
    allow_parallel: bool,
) {
    let tk = quant.tile128_k() as usize;
    let k_tiles = cols / tk;
    let tbytes = quant.tile128_bytes() as usize;
    let row_stride = quant.raw_row_bytes(cols as u64) as usize;
    let full_strips = rows / OFLO_TILE_ROWS;
    let tail_rows = rows % OFLO_TILE_ROWS;
    let strip_out_bytes = k_tiles * tbytes;

    let workers = if allow_parallel && full_strips >= 16 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(full_strips / 2)
    } else {
        1
    };

    if workers > 1 {
        let strips_per_worker = full_strips.div_ceil(workers);
        let src_base = SendConstPtr(src);
        let dst_base = SendMutPtr(dst);
        std::thread::scope(|scope| {
            let mut tr_start = 0usize;
            while tr_start < full_strips {
                let tr_end = (tr_start + strips_per_worker).min(full_strips);
                scope.spawn(move || {
                    let s_ptr = src_base;
                    let d_ptr = dst_base;
                    for tr in tr_start..tr_end {
                        let strip_src = s_ptr.0.add(tr * OFLO_TILE_ROWS * row_stride);
                        let strip_dst = d_ptr.0.add(tr * strip_out_bytes);
                        dispatch_strip_32(strip_src, strip_dst, row_stride, k_tiles, quant, isa);
                    }
                });
                tr_start = tr_end;
            }
        });
    } else {
        for tr in 0..full_strips {
            let strip_src = src.add(tr * OFLO_TILE_ROWS * row_stride);
            let strip_dst = dst.add(tr * strip_out_bytes);
            dispatch_strip_32(strip_src, strip_dst, row_stride, k_tiles, quant, isa);
        }
    }

    if tail_rows > 0 {
        let strip_src = src.add(full_strips * OFLO_TILE_ROWS * row_stride);
        let strip_dst = dst.add(full_strips * strip_out_bytes);
        ptr::write_bytes(strip_dst, 0, strip_out_bytes);
        repack_strip_partial_scalar(strip_src, strip_dst, row_stride, k_tiles, tail_rows, quant);
    }
}

#[inline]
unsafe fn dispatch_strip_32(
    strip_src: *const u8,
    strip_dst: *mut u8,
    row_stride: usize,
    k_tiles: usize,
    quant: QuantFormat,
    isa: RepackIsa,
) {
    #[cfg(target_arch = "x86_64")]
    match isa {
        RepackIsa::Avx512Vbmi => {
            simd_x86::repack_strip_32_avx512_vbmi(strip_src, strip_dst, row_stride, k_tiles, quant);
            return;
        }
        RepackIsa::Avx512 => {
            simd_x86::repack_strip_32_avx512(strip_src, strip_dst, row_stride, k_tiles, quant);
            return;
        }
        RepackIsa::Avx2 => {
            simd_x86::repack_strip_32_avx2(strip_src, strip_dst, row_stride, k_tiles, quant);
            return;
        }
        RepackIsa::Scalar => {}
    }
    let _ = isa;
    repack_strip_32_scalar(strip_src, strip_dst, row_stride, k_tiles, quant);
}

// ---------------------------------------------------------------------------
// Portable Scalar Repack Kernels (Also Used for Partial Tail Strips & Verification)
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn read_u16_u(p: *const u8) -> u16 {
    (p as *const u16).read_unaligned()
}

#[inline(always)]
unsafe fn read_u32_u(p: *const u8) -> u32 {
    (p as *const u32).read_unaligned()
}

#[inline(always)]
unsafe fn read_u64_u(p: *const u8) -> u64 {
    (p as *const u64).read_unaligned()
}

#[inline(always)]
unsafe fn write_u16_u(p: *mut u8, v: u16) {
    (p as *mut u16).write_unaligned(v);
}

#[inline(always)]
unsafe fn write_u32_u(p: *mut u8, v: u32) {
    (p as *mut u32).write_unaligned(v);
}

#[inline(always)]
unsafe fn write_u64_u(p: *mut u8, v: u64) {
    (p as *mut u64).write_unaligned(v);
}

#[inline(always)]
unsafe fn pack_4x_u16(a: u16, b: u16, c: u16, d: u16) -> u64 {
    (a as u64) | ((b as u64) << 16) | ((c as u64) << 32) | ((d as u64) << 48)
}

#[inline(always)]
unsafe fn pack_4x_u8(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

#[inline(always)]
unsafe fn pack_one_row_tile_ptr(
    b: *const u8,
    tile: *mut u8,
    lr: usize,
    quant: QuantFormat,
) {
    match quant {
        QuantFormat::Q4K => {
            // RawQ4K (144B): d[2], dmin[2], scales[12], qs[128]
            // Tile128Q4K (4608B): d[32](64), dmin[32](64), scales[32*12](384), qs[32*128](4096)
            write_u16_u(tile.add(lr * 2), read_u16_u(b));
            write_u16_u(tile.add(64 + lr * 2), read_u16_u(b.add(2)));
            write_u64_u(tile.add(128 + lr * 12), read_u64_u(b.add(4)));
            write_u32_u(tile.add(128 + lr * 12 + 8), read_u32_u(b.add(12)));
            ptr::copy_nonoverlapping(b.add(16), tile.add(512 + lr * 128), 128);
        }
        QuantFormat::Q5K => {
            // RawQ5K (176B): d[2], dmin[2], scales[12], qh[32], qs[128]
            // Tile128Q5K (5632B): d[32](64), dmin[32](64), scales[32*12](384), qh[32*32](1024), qs[32*128](4096)
            write_u16_u(tile.add(lr * 2), read_u16_u(b));
            write_u16_u(tile.add(64 + lr * 2), read_u16_u(b.add(2)));
            write_u64_u(tile.add(128 + lr * 12), read_u64_u(b.add(4)));
            write_u32_u(tile.add(128 + lr * 12 + 8), read_u32_u(b.add(12)));
            ptr::copy_nonoverlapping(b.add(16), tile.add(512 + lr * 32), 32);
            ptr::copy_nonoverlapping(b.add(48), tile.add(1536 + lr * 128), 128);
        }
        QuantFormat::Q6K => {
            // RawQ6K (210B): ql[128], qh[64], scales[16], d[2]
            // Tile128Q6K (6720B): d[32](64), scales[32*16](512), qh[32*64](2048), ql[32*128](4096)
            write_u16_u(tile.add(lr * 2), read_u16_u(b.add(208)));
            ptr::copy_nonoverlapping(b.add(192), tile.add(64 + lr * 16), 16);
            ptr::copy_nonoverlapping(b.add(128), tile.add(576 + lr * 64), 64);
            ptr::copy_nonoverlapping(b, tile.add(2624 + lr * 128), 128);
        }
        QuantFormat::IQ4XS => {
            // RawIQ4XS (136B): d[2], scales_h[2], scales_l[4], qs[128]
            // Tile128IQ4XS (4352B): d[32](64), scales_h[32](64), scales_l[32*4](128), qs[32*128](4096)
            write_u16_u(tile.add(lr * 2), read_u16_u(b));
            write_u16_u(tile.add(64 + lr * 2), read_u16_u(b.add(2)));
            write_u32_u(tile.add(128 + lr * 4), read_u32_u(b.add(4)));
            ptr::copy_nonoverlapping(b.add(8), tile.add(256 + lr * 128), 128);
        }
        QuantFormat::IQ3S => {
            // RawIQ3S (110B): d[2], qs[64], qh[8], signs[32], scales[4]
            // Tile128IQ3S (3520B): d[32](64), scales[32*4](128), qh[32*8](256), signs[32*32](1024), qs[32*64](2048)
            write_u16_u(tile.add(lr * 2), read_u16_u(b));
            write_u32_u(tile.add(64 + lr * 4), read_u32_u(b.add(106)));
            write_u64_u(tile.add(192 + lr * 8), read_u64_u(b.add(66)));
            ptr::copy_nonoverlapping(b.add(74), tile.add(448 + lr * 32), 32);
            ptr::copy_nonoverlapping(b.add(2), tile.add(1472 + lr * 64), 64);
        }
        QuantFormat::IQ3XXS => {
            // RawIQ3XXS (98B): d[2], qs[96]
            // Tile128IQ3XXS (3136B): d[32](64), qs[32*96](3072)
            write_u16_u(tile.add(lr * 2), read_u16_u(b));
            ptr::copy_nonoverlapping(b.add(2), tile.add(64 + lr * 96), 96);
        }
        QuantFormat::IQ2XXS => {
            // RawIQ2XXS (66B): d[2], qs[64]
            // Tile128IQ2XXS (2112B): d[32](64), qs[32*64](2048)
            write_u16_u(tile.add(lr * 2), read_u16_u(b));
            ptr::copy_nonoverlapping(b.add(2), tile.add(64 + lr * 64), 64);
        }
        QuantFormat::IQ2XS => {
            // RawIQ2XS (74B): d[2], qs[64], scales[8]
            // Tile128IQ2XS (2368B): d[32](64), scales[32*8](256), qs[32*64](2048)
            write_u16_u(tile.add(lr * 2), read_u16_u(b));
            write_u64_u(tile.add(64 + lr * 8), read_u64_u(b.add(66)));
            ptr::copy_nonoverlapping(b.add(2), tile.add(320 + lr * 64), 64);
        }
        QuantFormat::IQ2S => {
            // RawIQ2S (82B): d[2], qs[64], qh[8], scales[8]
            // Tile128IQ2S (2624B): d[32](64), scales[32*8](256), qh[32*8](256), qs[32*64](2048)
            write_u16_u(tile.add(lr * 2), read_u16_u(b));
            write_u64_u(tile.add(64 + lr * 8), read_u64_u(b.add(74)));
            write_u64_u(tile.add(320 + lr * 8), read_u64_u(b.add(66)));
            ptr::copy_nonoverlapping(b.add(2), tile.add(576 + lr * 64), 64);
        }
        QuantFormat::IQ1S => {
            // RawIQ1S (50B): d[2], qs[32], qh[16]
            // Tile128IQ1S (1600B): d[32](64), qh[32*16](512), qs[32*32](1024)
            write_u16_u(tile.add(lr * 2), read_u16_u(b));
            ptr::copy_nonoverlapping(b.add(34), tile.add(64 + lr * 16), 16);
            ptr::copy_nonoverlapping(b.add(2), tile.add(576 + lr * 32), 32);
        }
        QuantFormat::IQ1M => {
            // RawIQ1M (56B): qs[32], qh[16], scales[8]
            // Tile128IQ1M (1792B): scales[32*8](256), qh[32*16](512), qs[32*32](1024)
            write_u64_u(tile.add(lr * 8), read_u64_u(b.add(48)));
            ptr::copy_nonoverlapping(b.add(32), tile.add(256 + lr * 16), 16);
            ptr::copy_nonoverlapping(b, tile.add(768 + lr * 32), 32);
        }
        QuantFormat::Q8_0 => {
            // 4 x RawQ8_0 (34B = 136B) -> Tile128Q8_0 (4352B): d[32*4](256), qs[32*128](4096)
            let d_pack = pack_4x_u16(
                read_u16_u(b),
                read_u16_u(b.add(34)),
                read_u16_u(b.add(68)),
                read_u16_u(b.add(102)),
            );
            write_u64_u(tile.add(lr * 8), d_pack);
            let qdst = tile.add(256 + lr * 128);
            ptr::copy_nonoverlapping(b.add(2), qdst, 32);
            ptr::copy_nonoverlapping(b.add(36), qdst.add(32), 32);
            ptr::copy_nonoverlapping(b.add(70), qdst.add(64), 32);
            ptr::copy_nonoverlapping(b.add(104), qdst.add(96), 32);
        }
        QuantFormat::IQ4NL => {
            // 4 x RawIQ4NL (18B = 72B) -> Tile128IQ4NL (2304B): d[32*4](256), qs[32*64](2048)
            let d_pack = pack_4x_u16(
                read_u16_u(b),
                read_u16_u(b.add(18)),
                read_u16_u(b.add(36)),
                read_u16_u(b.add(54)),
            );
            write_u64_u(tile.add(lr * 8), d_pack);
            let qdst = tile.add(256 + lr * 64);
            ptr::copy_nonoverlapping(b.add(2), qdst, 16);
            ptr::copy_nonoverlapping(b.add(20), qdst.add(16), 16);
            ptr::copy_nonoverlapping(b.add(38), qdst.add(32), 16);
            ptr::copy_nonoverlapping(b.add(56), qdst.add(48), 16);
        }
        QuantFormat::MXFP4 => {
            // 4 x RawMxfp4 (17B = 68B) -> Tile128Mxfp4 (2176B): e[32*4](128), qs[32*64](2048)
            let e_pack = pack_4x_u8(*b, *b.add(17), *b.add(34), *b.add(51));
            write_u32_u(tile.add(lr * 4), e_pack);
            let qdst = tile.add(128 + lr * 64);
            ptr::copy_nonoverlapping(b.add(1), qdst, 16);
            ptr::copy_nonoverlapping(b.add(18), qdst.add(16), 16);
            ptr::copy_nonoverlapping(b.add(35), qdst.add(32), 16);
            ptr::copy_nonoverlapping(b.add(52), qdst.add(48), 16);
        }
        QuantFormat::NVFP4 => {
            // 2 x RawNvfp4 (36B = 72B) -> Tile128Nvfp4 (2304B): d[32*8](256), qs[32*64](2048)
            let d0 = read_u32_u(b) as u64;
            let d1 = read_u32_u(b.add(36)) as u64;
            write_u64_u(tile.add(lr * 8), d0 | (d1 << 32));
            let qdst = tile.add(256 + lr * 64);
            ptr::copy_nonoverlapping(b.add(4), qdst, 32);
            ptr::copy_nonoverlapping(b.add(40), qdst.add(32), 32);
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
        | QuantFormat::Q3K => {
            unreachable!("non-Tile128 format {quant:?} routed to verbatim passthrough")
        }
    }
}

#[inline]
const fn raw_tile_bytes(quant: QuantFormat) -> usize {
    (quant.tile128_bytes() as usize) / OFLO_TILE_ROWS
}

unsafe fn repack_strip_partial_scalar(
    strip_src: *const u8,
    strip_dst: *mut u8,
    row_stride: usize,
    k_tiles: usize,
    valid_rows: usize,
    quant: QuantFormat,
) {
    let tbytes = quant.tile128_bytes() as usize;
    let rbytes = raw_tile_bytes(quant);
    let kt_blk = if tbytes <= 2624 { 8 } else { 4 };
    let mut kt0 = 0usize;
    while kt0 < k_tiles {
        let kt_end = (kt0 + kt_blk).min(k_tiles);
        for lr in 0..valid_rows {
            let row_ptr = strip_src.add(lr * row_stride + kt0 * rbytes);
            for k in 0..(kt_end - kt0) {
                let b = row_ptr.add(k * rbytes);
                let tile = strip_dst.add((kt0 + k) * tbytes);
                pack_one_row_tile_ptr(b, tile, lr, quant);
            }
        }
        kt0 = kt_end;
    }
}

unsafe fn repack_strip_32_scalar(
    strip_src: *const u8,
    strip_dst: *mut u8,
    row_stride: usize,
    k_tiles: usize,
    quant: QuantFormat,
) {
    repack_strip_partial_scalar(
        strip_src,
        strip_dst,
        row_stride,
        k_tiles,
        OFLO_TILE_ROWS,
        quant,
    );
}

// ---------------------------------------------------------------------------
// x86_64 AVX-512 VBMI / AVX-512F+BW+VL / AVX2 Hot-Path SIMD Transposition
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// VBMI permutation indices for `MXFP4` (68B = 4 x (1B e + 16B qs)) using
    /// `v0 = loadu(b + 0)` and `v1 = loadu(b + 4)`.
    #[repr(C, align(64))]
    struct Align64([u8; 64]);

    static VBMI_IDX_MXFP4: Align64 = Align64([
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, // qs0: v0[1..17]
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, // qs1: v0[18..34]
        35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, // qs2: v0[35..51]
        112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126,
        127, // qs3: v1[48..64] = b[52..68]
    ]);

    /// VBMI permutation indices for `IQ4_NL` (72B = 4 x (2B d + 16B qs)) using
    /// `v0 = loadu(b + 0)` and `v1 = loadu(b + 8)`.
    static VBMI_IDX_IQ4NL: Align64 = Align64([
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, // qs0: v0[2..18]
        20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, // qs1: v0[20..36]
        38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, // qs2: v0[38..54]
        112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126,
        127, // qs3: v1[48..64] = b[56..72]
    ]);

    /// VBMI permutation indices for `Q8_0` (136B = 4 x (2B d + 32B qs)) using
    /// `v0 = loadu(b + 0)`, `v1 = loadu(b + 64)`, `v2 = loadu(b + 72)`.
    static VBMI_IDX_Q8_0_LO: Align64 = Align64([
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, // qs0: v0[2..34]
        36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
        58, 59, 60, 61, 62, 63, 64, 65, 66, 67, // qs1: v0[36..64] + v1[0..4]
    ]);

    static VBMI_IDX_Q8_0_HI: Align64 = Align64([
        6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
        29, 30, 31, 32, 33, 34, 35, 36, 37, // qs2: v1[6..38] = b[70..102]
        96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114,
        115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126,
        127, // qs3: v2[32..64] = b[104..136]
    ]);

    #[inline(always)]
    unsafe fn prefetch_4rows(
        strip_src: *const u8,
        row_stride: usize,
        lr_next: usize,
        byte_off: usize,
    ) {
        if lr_next < OFLO_TILE_ROWS {
            let p0 = strip_src.add(lr_next * row_stride + byte_off);
            _mm_prefetch::<_MM_HINT_T0>(p0 as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(p0.add(row_stride) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(p0.add(2 * row_stride) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(p0.add(3 * row_stride) as *const i8);
        }
    }

    // ---- AVX-512 (512-bit ZMM) shared 4-row-unrolled helpers ----

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn copy64_zmm(src: *const u8, dst: *mut u8) {
        let v = _mm512_loadu_si512(src as *const __m512i);
        _mm512_storeu_si512(dst as *mut __m512i, v);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn copy128_zmm(src: *const u8, dst: *mut u8) {
        let v0 = _mm512_loadu_si512(src as *const __m512i);
        let v1 = _mm512_loadu_si512(src.add(64) as *const __m512i);
        _mm512_storeu_si512(dst as *mut __m512i, v0);
        _mm512_storeu_si512(dst.add(64) as *mut __m512i, v1);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn copy32_ymm(src: *const u8, dst: *mut u8) {
        let v = _mm256_loadu_si256(src as *const __m256i);
        _mm256_storeu_si256(dst as *mut __m256i, v);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn copy16_xmm(src: *const u8, dst: *mut u8) {
        let v = _mm_loadu_si128(src as *const __m128i);
        _mm_storeu_si128(dst as *mut __m128i, v);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn repack_q4k_32_avx512(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 144;
        const TBYTES: usize = 4608;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    // Coalesced 4-row d + dmin unpack into 2x 64-bit stores
                    let dd0 = read_u32_u(r0);
                    let dd1 = read_u32_u(r1);
                    let dd2 = read_u32_u(r2);
                    let dd3 = read_u32_u(r3);
                    write_u64_u(
                        tile.add(lr * 2),
                        pack_4x_u16(dd0 as u16, dd1 as u16, dd2 as u16, dd3 as u16),
                    );
                    write_u64_u(
                        tile.add(64 + lr * 2),
                        pack_4x_u16(
                            (dd0 >> 16) as u16,
                            (dd1 >> 16) as u16,
                            (dd2 >> 16) as u16,
                            (dd3 >> 16) as u16,
                        ),
                    );

                    // 4 x 12B scales
                    let sc = tile.add(128 + lr * 12);
                    write_u64_u(sc, read_u64_u(r0.add(4)));
                    write_u32_u(sc.add(8), read_u32_u(r0.add(12)));
                    write_u64_u(sc.add(12), read_u64_u(r1.add(4)));
                    write_u32_u(sc.add(20), read_u32_u(r1.add(12)));
                    write_u64_u(sc.add(24), read_u64_u(r2.add(4)));
                    write_u32_u(sc.add(32), read_u32_u(r2.add(12)));
                    write_u64_u(sc.add(36), read_u64_u(r3.add(4)));
                    write_u32_u(sc.add(44), read_u32_u(r3.add(12)));

                    // 4 x 128B qs via 8 full 512-bit ZMM stores
                    let qs = tile.add(512 + lr * 128);
                    copy128_zmm(r0.add(16), qs);
                    copy128_zmm(r1.add(16), qs.add(128));
                    copy128_zmm(r2.add(16), qs.add(256));
                    copy128_zmm(r3.add(16), qs.add(384));

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn repack_q5k_32_avx512(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 176;
        const TBYTES: usize = 5632;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let dd0 = read_u32_u(r0);
                    let dd1 = read_u32_u(r1);
                    let dd2 = read_u32_u(r2);
                    let dd3 = read_u32_u(r3);
                    write_u64_u(
                        tile.add(lr * 2),
                        pack_4x_u16(dd0 as u16, dd1 as u16, dd2 as u16, dd3 as u16),
                    );
                    write_u64_u(
                        tile.add(64 + lr * 2),
                        pack_4x_u16(
                            (dd0 >> 16) as u16,
                            (dd1 >> 16) as u16,
                            (dd2 >> 16) as u16,
                            (dd3 >> 16) as u16,
                        ),
                    );

                    let sc = tile.add(128 + lr * 12);
                    write_u64_u(sc, read_u64_u(r0.add(4)));
                    write_u32_u(sc.add(8), read_u32_u(r0.add(12)));
                    write_u64_u(sc.add(12), read_u64_u(r1.add(4)));
                    write_u32_u(sc.add(20), read_u32_u(r1.add(12)));
                    write_u64_u(sc.add(24), read_u64_u(r2.add(4)));
                    write_u32_u(sc.add(32), read_u32_u(r2.add(12)));
                    write_u64_u(sc.add(36), read_u64_u(r3.add(4)));
                    write_u32_u(sc.add(44), read_u32_u(r3.add(12)));

                    // 4 x 32B qh -> 2 full 512-bit ZMM stores
                    let qh = tile.add(512 + lr * 32);
                    let qh0 = _mm256_loadu_si256(r0.add(16) as *const __m256i);
                    let qh1 = _mm256_loadu_si256(r1.add(16) as *const __m256i);
                    let qh2 = _mm256_loadu_si256(r2.add(16) as *const __m256i);
                    let qh3 = _mm256_loadu_si256(r3.add(16) as *const __m256i);
                    _mm512_storeu_si512(
                        qh as *mut __m512i,
                        _mm512_inserti64x4(_mm512_castsi256_si512(qh0), qh1, 1),
                    );
                    _mm512_storeu_si512(
                        qh.add(64) as *mut __m512i,
                        _mm512_inserti64x4(_mm512_castsi256_si512(qh2), qh3, 1),
                    );

                    // 4 x 128B qs via 8 full 512-bit ZMM stores
                    let qs = tile.add(1536 + lr * 128);
                    copy128_zmm(r0.add(48), qs);
                    copy128_zmm(r1.add(48), qs.add(128));
                    copy128_zmm(r2.add(48), qs.add(256));
                    copy128_zmm(r3.add(48), qs.add(384));

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn repack_q6k_32_avx512(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 210;
        const TBYTES: usize = 6720;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    write_u64_u(
                        tile.add(lr * 2),
                        pack_4x_u16(
                            read_u16_u(r0.add(208)),
                            read_u16_u(r1.add(208)),
                            read_u16_u(r2.add(208)),
                            read_u16_u(r3.add(208)),
                        ),
                    );

                    // 4 x 16B scales -> 1 full 512-bit ZMM store
                    let sc0 = _mm_loadu_si128(r0.add(192) as *const __m128i);
                    let sc1 = _mm_loadu_si128(r1.add(192) as *const __m128i);
                    let sc2 = _mm_loadu_si128(r2.add(192) as *const __m128i);
                    let sc3 = _mm_loadu_si128(r3.add(192) as *const __m128i);
                    let sc01 = _mm256_inserti128_si256(_mm256_castsi128_si256(sc0), sc1, 1);
                    let sc23 = _mm256_inserti128_si256(_mm256_castsi128_si256(sc2), sc3, 1);
                    _mm512_storeu_si512(
                        tile.add(64 + lr * 16) as *mut __m512i,
                        _mm512_inserti64x4(_mm512_castsi256_si512(sc01), sc23, 1),
                    );

                    // 4 x 64B qh
                    let qh = tile.add(576 + lr * 64);
                    copy64_zmm(r0.add(128), qh);
                    copy64_zmm(r1.add(128), qh.add(64));
                    copy64_zmm(r2.add(128), qh.add(128));
                    copy64_zmm(r3.add(128), qh.add(192));

                    // 4 x 128B ql
                    let ql = tile.add(2624 + lr * 128);
                    copy128_zmm(r0, ql);
                    copy128_zmm(r1, ql.add(128));
                    copy128_zmm(r2, ql.add(256));
                    copy128_zmm(r3, ql.add(384));

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn repack_iq4xs_32_avx512(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 136;
        const TBYTES: usize = 4352;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    // Single 64-bit header read per row: d[0..16] | scales_h[16..32] | scales_l[32..64]
                    let h0 = read_u64_u(r0);
                    let h1 = read_u64_u(r1);
                    let h2 = read_u64_u(r2);
                    let h3 = read_u64_u(r3);
                    write_u64_u(
                        tile.add(lr * 2),
                        pack_4x_u16(h0 as u16, h1 as u16, h2 as u16, h3 as u16),
                    );
                    write_u64_u(
                        tile.add(64 + lr * 2),
                        pack_4x_u16(
                            (h0 >> 16) as u16,
                            (h1 >> 16) as u16,
                            (h2 >> 16) as u16,
                            (h3 >> 16) as u16,
                        ),
                    );
                    let sl = _mm_set_epi32(
                        (h3 >> 32) as i32,
                        (h2 >> 32) as i32,
                        (h1 >> 32) as i32,
                        (h0 >> 32) as i32,
                    );
                    _mm_storeu_si128(tile.add(128 + lr * 4) as *mut __m128i, sl);

                    let qs = tile.add(256 + lr * 128);
                    copy128_zmm(r0.add(8), qs);
                    copy128_zmm(r1.add(8), qs.add(128));
                    copy128_zmm(r2.add(8), qs.add(256));
                    copy128_zmm(r3.add(8), qs.add(384));

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn repack_iq3s_32_avx512(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 110;
        const TBYTES: usize = 3520;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    write_u64_u(
                        tile.add(lr * 2),
                        pack_4x_u16(
                            read_u16_u(r0),
                            read_u16_u(r1),
                            read_u16_u(r2),
                            read_u16_u(r3),
                        ),
                    );
                    let sc = _mm_set_epi32(
                        read_u32_u(r3.add(106)) as i32,
                        read_u32_u(r2.add(106)) as i32,
                        read_u32_u(r1.add(106)) as i32,
                        read_u32_u(r0.add(106)) as i32,
                    );
                    _mm_storeu_si128(tile.add(64 + lr * 4) as *mut __m128i, sc);

                    let qh = _mm256_set_epi64x(
                        read_u64_u(r3.add(66)) as i64,
                        read_u64_u(r2.add(66)) as i64,
                        read_u64_u(r1.add(66)) as i64,
                        read_u64_u(r0.add(66)) as i64,
                    );
                    _mm256_storeu_si256(tile.add(192 + lr * 8) as *mut __m256i, qh);

                    // 4 x 32B signs -> 2 full 512-bit ZMM stores
                    let s0 = _mm256_loadu_si256(r0.add(74) as *const __m256i);
                    let s1 = _mm256_loadu_si256(r1.add(74) as *const __m256i);
                    let s2 = _mm256_loadu_si256(r2.add(74) as *const __m256i);
                    let s3 = _mm256_loadu_si256(r3.add(74) as *const __m256i);
                    let signs = tile.add(448 + lr * 32);
                    _mm512_storeu_si512(
                        signs as *mut __m512i,
                        _mm512_inserti64x4(_mm512_castsi256_si512(s0), s1, 1),
                    );
                    _mm512_storeu_si512(
                        signs.add(64) as *mut __m512i,
                        _mm512_inserti64x4(_mm512_castsi256_si512(s2), s3, 1),
                    );

                    // 4 x 64B qs -> 4 full 512-bit ZMM stores
                    let qs = tile.add(1472 + lr * 64);
                    copy64_zmm(r0.add(2), qs);
                    copy64_zmm(r1.add(2), qs.add(64));
                    copy64_zmm(r2.add(2), qs.add(128));
                    copy64_zmm(r3.add(2), qs.add(192));

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    // ---- AVX-512 VBMI (`VPERMI2B`) sub-block de-interleavers for Q8_0 / IQ4_NL / MXFP4 ----

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    unsafe fn repack_q8_0_32_avx512_vbmi(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 136;
        const TBYTES: usize = 4352;
        const KT_BLK: usize = 4;

        let idx_lo = _mm512_load_si512(VBMI_IDX_Q8_0_LO.0.as_ptr() as *const __m512i);
        let idx_hi = _mm512_load_si512(VBMI_IDX_Q8_0_HI.0.as_ptr() as *const __m512i);

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let d0 = pack_4x_u16(
                        read_u16_u(r0),
                        read_u16_u(r0.add(34)),
                        read_u16_u(r0.add(68)),
                        read_u16_u(r0.add(102)),
                    );
                    let d1 = pack_4x_u16(
                        read_u16_u(r1),
                        read_u16_u(r1.add(34)),
                        read_u16_u(r1.add(68)),
                        read_u16_u(r1.add(102)),
                    );
                    let d2 = pack_4x_u16(
                        read_u16_u(r2),
                        read_u16_u(r2.add(34)),
                        read_u16_u(r2.add(68)),
                        read_u16_u(r2.add(102)),
                    );
                    let d3 = pack_4x_u16(
                        read_u16_u(r3),
                        read_u16_u(r3.add(34)),
                        read_u16_u(r3.add(68)),
                        read_u16_u(r3.add(102)),
                    );
                    _mm256_storeu_si256(
                        tile.add(lr * 8) as *mut __m256i,
                        _mm256_set_epi64x(d3 as i64, d2 as i64, d1 as i64, d0 as i64),
                    );

                    let qs = tile.add(256 + lr * 128);
                    for (ri, &rp) in [r0, r1, r2, r3].iter().enumerate() {
                        let v0 = _mm512_loadu_si512(rp as *const __m512i);
                        let v1 = _mm512_loadu_si512(rp.add(64) as *const __m512i);
                        let v2 = _mm512_loadu_si512(rp.add(72) as *const __m512i);
                        let z0 = _mm512_permutex2var_epi8(v0, idx_lo, v1);
                        let z1 = _mm512_permutex2var_epi8(v1, idx_hi, v2);
                        _mm512_storeu_si512(qs.add(ri * 128) as *mut __m512i, z0);
                        _mm512_storeu_si512(qs.add(ri * 128 + 64) as *mut __m512i, z1);
                    }

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    unsafe fn repack_iq4nl_32_avx512_vbmi(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 72;
        const TBYTES: usize = 2304;
        const KT_BLK: usize = 8;

        let idx = _mm512_load_si512(VBMI_IDX_IQ4NL.0.as_ptr() as *const __m512i);

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let d0 = pack_4x_u16(
                        read_u16_u(r0),
                        read_u16_u(r0.add(18)),
                        read_u16_u(r0.add(36)),
                        read_u16_u(r0.add(54)),
                    );
                    let d1 = pack_4x_u16(
                        read_u16_u(r1),
                        read_u16_u(r1.add(18)),
                        read_u16_u(r1.add(36)),
                        read_u16_u(r1.add(54)),
                    );
                    let d2 = pack_4x_u16(
                        read_u16_u(r2),
                        read_u16_u(r2.add(18)),
                        read_u16_u(r2.add(36)),
                        read_u16_u(r2.add(54)),
                    );
                    let d3 = pack_4x_u16(
                        read_u16_u(r3),
                        read_u16_u(r3.add(18)),
                        read_u16_u(r3.add(36)),
                        read_u16_u(r3.add(54)),
                    );
                    _mm256_storeu_si256(
                        tile.add(lr * 8) as *mut __m256i,
                        _mm256_set_epi64x(d3 as i64, d2 as i64, d1 as i64, d0 as i64),
                    );

                    // Each row: 2 overlapping ZMM loads [0..64] + [8..72] -> 1 VPERMI2B -> 1 ZMM store
                    let qs = tile.add(256 + lr * 64);
                    for (ri, &rp) in [r0, r1, r2, r3].iter().enumerate() {
                        let v0 = _mm512_loadu_si512(rp as *const __m512i);
                        let v1 = _mm512_loadu_si512(rp.add(8) as *const __m512i);
                        let z = _mm512_permutex2var_epi8(v0, idx, v1);
                        _mm512_storeu_si512(qs.add(ri * 64) as *mut __m512i, z);
                    }

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    unsafe fn repack_mxfp4_32_avx512_vbmi(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 68;
        const TBYTES: usize = 2176;
        const KT_BLK: usize = 8;

        let idx = _mm512_load_si512(VBMI_IDX_MXFP4.0.as_ptr() as *const __m512i);

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let e0 = pack_4x_u8(*r0, *r0.add(17), *r0.add(34), *r0.add(51));
                    let e1 = pack_4x_u8(*r1, *r1.add(17), *r1.add(34), *r1.add(51));
                    let e2 = pack_4x_u8(*r2, *r2.add(17), *r2.add(34), *r2.add(51));
                    let e3 = pack_4x_u8(*r3, *r3.add(17), *r3.add(34), *r3.add(51));
                    _mm_storeu_si128(
                        tile.add(lr * 4) as *mut __m128i,
                        _mm_set_epi32(e3 as i32, e2 as i32, e1 as i32, e0 as i32),
                    );

                    // Each row: 2 overlapping ZMM loads [0..64] + [4..68] -> 1 VPERMI2B -> 1 ZMM store
                    let qs = tile.add(128 + lr * 64);
                    for (ri, &rp) in [r0, r1, r2, r3].iter().enumerate() {
                        let v0 = _mm512_loadu_si512(rp as *const __m512i);
                        let v1 = _mm512_loadu_si512(rp.add(4) as *const __m512i);
                        let z = _mm512_permutex2var_epi8(v0, idx, v1);
                        _mm512_storeu_si512(qs.add(ri * 64) as *mut __m512i, z);
                    }

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    // ---- AVX-512F+BW+VL (non-VBMI) for Q8_0 / IQ4_NL / MXFP4 ----

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn repack_q8_0_32_avx512(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 136;
        const TBYTES: usize = 4352;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let d0 = pack_4x_u16(
                        read_u16_u(r0),
                        read_u16_u(r0.add(34)),
                        read_u16_u(r0.add(68)),
                        read_u16_u(r0.add(102)),
                    );
                    let d1 = pack_4x_u16(
                        read_u16_u(r1),
                        read_u16_u(r1.add(34)),
                        read_u16_u(r1.add(68)),
                        read_u16_u(r1.add(102)),
                    );
                    let d2 = pack_4x_u16(
                        read_u16_u(r2),
                        read_u16_u(r2.add(34)),
                        read_u16_u(r2.add(68)),
                        read_u16_u(r2.add(102)),
                    );
                    let d3 = pack_4x_u16(
                        read_u16_u(r3),
                        read_u16_u(r3.add(34)),
                        read_u16_u(r3.add(68)),
                        read_u16_u(r3.add(102)),
                    );
                    _mm256_storeu_si256(
                        tile.add(lr * 8) as *mut __m256i,
                        _mm256_set_epi64x(d3 as i64, d2 as i64, d1 as i64, d0 as i64),
                    );

                    let qs = tile.add(256 + lr * 128);
                    for (ri, &rp) in [r0, r1, r2, r3].iter().enumerate() {
                        let q0 = _mm256_loadu_si256(rp.add(2) as *const __m256i);
                        let q1 = _mm256_loadu_si256(rp.add(36) as *const __m256i);
                        let q2 = _mm256_loadu_si256(rp.add(70) as *const __m256i);
                        let q3 = _mm256_loadu_si256(rp.add(104) as *const __m256i);
                        let z0 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                        let z1 = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);
                        _mm512_storeu_si512(qs.add(ri * 128) as *mut __m512i, z0);
                        _mm512_storeu_si512(qs.add(ri * 128 + 64) as *mut __m512i, z1);
                    }

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn repack_iq4nl_32_avx512(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 72;
        const TBYTES: usize = 2304;
        const KT_BLK: usize = 8;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let d0 = pack_4x_u16(
                        read_u16_u(r0),
                        read_u16_u(r0.add(18)),
                        read_u16_u(r0.add(36)),
                        read_u16_u(r0.add(54)),
                    );
                    let d1 = pack_4x_u16(
                        read_u16_u(r1),
                        read_u16_u(r1.add(18)),
                        read_u16_u(r1.add(36)),
                        read_u16_u(r1.add(54)),
                    );
                    let d2 = pack_4x_u16(
                        read_u16_u(r2),
                        read_u16_u(r2.add(18)),
                        read_u16_u(r2.add(36)),
                        read_u16_u(r2.add(54)),
                    );
                    let d3 = pack_4x_u16(
                        read_u16_u(r3),
                        read_u16_u(r3.add(18)),
                        read_u16_u(r3.add(36)),
                        read_u16_u(r3.add(54)),
                    );
                    _mm256_storeu_si256(
                        tile.add(lr * 8) as *mut __m256i,
                        _mm256_set_epi64x(d3 as i64, d2 as i64, d1 as i64, d0 as i64),
                    );

                    let qs = tile.add(256 + lr * 64);
                    for (ri, &rp) in [r0, r1, r2, r3].iter().enumerate() {
                        let q0 = _mm_loadu_si128(rp.add(2) as *const __m128i);
                        let q1 = _mm_loadu_si128(rp.add(20) as *const __m128i);
                        let q2 = _mm_loadu_si128(rp.add(38) as *const __m128i);
                        let q3 = _mm_loadu_si128(rp.add(56) as *const __m128i);
                        let y0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
                        let y1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q2), q3, 1);
                        let z = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
                        _mm512_storeu_si512(qs.add(ri * 64) as *mut __m512i, z);
                    }

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn repack_mxfp4_32_avx512(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 68;
        const TBYTES: usize = 2176;
        const KT_BLK: usize = 8;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let e0 = pack_4x_u8(*r0, *r0.add(17), *r0.add(34), *r0.add(51));
                    let e1 = pack_4x_u8(*r1, *r1.add(17), *r1.add(34), *r1.add(51));
                    let e2 = pack_4x_u8(*r2, *r2.add(17), *r2.add(34), *r2.add(51));
                    let e3 = pack_4x_u8(*r3, *r3.add(17), *r3.add(34), *r3.add(51));
                    _mm_storeu_si128(
                        tile.add(lr * 4) as *mut __m128i,
                        _mm_set_epi32(e3 as i32, e2 as i32, e1 as i32, e0 as i32),
                    );

                    let qs = tile.add(128 + lr * 64);
                    for (ri, &rp) in [r0, r1, r2, r3].iter().enumerate() {
                        let q0 = _mm_loadu_si128(rp.add(1) as *const __m128i);
                        let q1 = _mm_loadu_si128(rp.add(18) as *const __m128i);
                        let q2 = _mm_loadu_si128(rp.add(35) as *const __m128i);
                        let q3 = _mm_loadu_si128(rp.add(52) as *const __m128i);
                        let y0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
                        let y1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q2), q3, 1);
                        let z = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
                        _mm512_storeu_si512(qs.add(ri * 64) as *mut __m512i, z);
                    }

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    // ---- AVX-512 fast paths for remaining 6 IQ formats (IQ3XXS/IQ2*/IQ1*) ----

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn repack_other_iq_32_avx512(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
        quant: QuantFormat,
    ) {
        let tbytes = quant.tile128_bytes() as usize;
        let rbytes = raw_tile_bytes(quant);
        let kt_blk = if tbytes <= 2624 { 8 } else { 4 };
        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + kt_blk).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * rbytes;
            for lr in 0..OFLO_TILE_ROWS {
                let mut b = strip_src.add(lr * row_stride + src_k_off);
                let mut tile = strip_dst.add(kt0 * tbytes);
                for _ in 0..k_cnt {
                    match quant {
                        QuantFormat::IQ3XXS => {
                            write_u16_u(tile.add(lr * 2), read_u16_u(b));
                            copy64_zmm(b.add(2), tile.add(64 + lr * 96));
                            copy32_ymm(b.add(66), tile.add(64 + lr * 96 + 64));
                        }
                        QuantFormat::IQ2XXS => {
                            write_u16_u(tile.add(lr * 2), read_u16_u(b));
                            copy64_zmm(b.add(2), tile.add(64 + lr * 64));
                        }
                        QuantFormat::IQ2XS => {
                            write_u16_u(tile.add(lr * 2), read_u16_u(b));
                            write_u64_u(tile.add(64 + lr * 8), read_u64_u(b.add(66)));
                            copy64_zmm(b.add(2), tile.add(320 + lr * 64));
                        }
                        QuantFormat::IQ2S => {
                            write_u16_u(tile.add(lr * 2), read_u16_u(b));
                            write_u64_u(tile.add(64 + lr * 8), read_u64_u(b.add(74)));
                            write_u64_u(tile.add(320 + lr * 8), read_u64_u(b.add(66)));
                            copy64_zmm(b.add(2), tile.add(576 + lr * 64));
                        }
                        QuantFormat::IQ1S => {
                            write_u16_u(tile.add(lr * 2), read_u16_u(b));
                            copy16_xmm(b.add(34), tile.add(64 + lr * 16));
                            copy32_ymm(b.add(2), tile.add(576 + lr * 32));
                        }
                        QuantFormat::IQ1M => {
                            write_u64_u(tile.add(lr * 8), read_u64_u(b.add(48)));
                            copy16_xmm(b.add(32), tile.add(256 + lr * 16));
                            copy32_ymm(b, tile.add(768 + lr * 32));
                        }
                        QuantFormat::NVFP4 => {
                            let d0 = read_u32_u(b) as u64;
                            let d1 = read_u32_u(b.add(36)) as u64;
                            write_u64_u(tile.add(lr * 8), d0 | (d1 << 32));
                            copy32_ymm(b.add(4), tile.add(256 + lr * 64));
                            copy32_ymm(b.add(40), tile.add(256 + lr * 64 + 32));
                        }
                        _ => unreachable!(),
                    }
                    b = b.add(rbytes);
                    tile = tile.add(tbytes);
                }
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub unsafe fn repack_strip_32_avx512_vbmi(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
        quant: QuantFormat,
    ) {
        match quant {
            QuantFormat::Q4K => repack_q4k_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::Q5K => repack_q5k_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::Q6K => repack_q6k_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::IQ4XS => repack_iq4xs_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::IQ3S => repack_iq3s_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::Q8_0 => {
                repack_q8_0_32_avx512_vbmi(strip_src, strip_dst, row_stride, k_tiles)
            }
            QuantFormat::IQ4NL => {
                repack_iq4nl_32_avx512_vbmi(strip_src, strip_dst, row_stride, k_tiles)
            }
            QuantFormat::MXFP4 => {
                repack_mxfp4_32_avx512_vbmi(strip_src, strip_dst, row_stride, k_tiles)
            }
            _ => repack_other_iq_32_avx512(strip_src, strip_dst, row_stride, k_tiles, quant),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn repack_strip_32_avx512(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
        quant: QuantFormat,
    ) {
        match quant {
            QuantFormat::Q4K => repack_q4k_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::Q5K => repack_q5k_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::Q6K => repack_q6k_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::IQ4XS => repack_iq4xs_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::IQ3S => repack_iq3s_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::Q8_0 => repack_q8_0_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::IQ4NL => repack_iq4nl_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::MXFP4 => repack_mxfp4_32_avx512(strip_src, strip_dst, row_stride, k_tiles),
            _ => repack_other_iq_32_avx512(strip_src, strip_dst, row_stride, k_tiles, quant),
        }
    }

    // ---- AVX2 (256-bit YMM) hot-path kernels for all 8 hot formats + remaining IQ ----

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn copy64_avx2(src: *const u8, dst: *mut u8) {
        let v0 = _mm256_loadu_si256(src as *const __m256i);
        let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
        _mm256_storeu_si256(dst as *mut __m256i, v0);
        _mm256_storeu_si256(dst.add(32) as *mut __m256i, v1);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn copy128_avx2(src: *const u8, dst: *mut u8) {
        let v0 = _mm256_loadu_si256(src as *const __m256i);
        let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
        let v2 = _mm256_loadu_si256(src.add(64) as *const __m256i);
        let v3 = _mm256_loadu_si256(src.add(96) as *const __m256i);
        _mm256_storeu_si256(dst as *mut __m256i, v0);
        _mm256_storeu_si256(dst.add(32) as *mut __m256i, v1);
        _mm256_storeu_si256(dst.add(64) as *mut __m256i, v2);
        _mm256_storeu_si256(dst.add(96) as *mut __m256i, v3);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn copy32_avx2(src: *const u8, dst: *mut u8) {
        let v = _mm256_loadu_si256(src as *const __m256i);
        _mm256_storeu_si256(dst as *mut __m256i, v);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn copy16_avx2(src: *const u8, dst: *mut u8) {
        let v = _mm_loadu_si128(src as *const __m128i);
        _mm_storeu_si128(dst as *mut __m128i, v);
    }

    #[target_feature(enable = "avx2")]
    unsafe fn repack_q4k_32_avx2(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 144;
        const TBYTES: usize = 4608;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let dd0 = read_u32_u(r0);
                    let dd1 = read_u32_u(r1);
                    let dd2 = read_u32_u(r2);
                    let dd3 = read_u32_u(r3);
                    write_u64_u(
                        tile.add(lr * 2),
                        pack_4x_u16(dd0 as u16, dd1 as u16, dd2 as u16, dd3 as u16),
                    );
                    write_u64_u(
                        tile.add(64 + lr * 2),
                        pack_4x_u16(
                            (dd0 >> 16) as u16,
                            (dd1 >> 16) as u16,
                            (dd2 >> 16) as u16,
                            (dd3 >> 16) as u16,
                        ),
                    );

                    let sc = tile.add(128 + lr * 12);
                    write_u64_u(sc, read_u64_u(r0.add(4)));
                    write_u32_u(sc.add(8), read_u32_u(r0.add(12)));
                    write_u64_u(sc.add(12), read_u64_u(r1.add(4)));
                    write_u32_u(sc.add(20), read_u32_u(r1.add(12)));
                    write_u64_u(sc.add(24), read_u64_u(r2.add(4)));
                    write_u32_u(sc.add(32), read_u32_u(r2.add(12)));
                    write_u64_u(sc.add(36), read_u64_u(r3.add(4)));
                    write_u32_u(sc.add(44), read_u32_u(r3.add(12)));

                    let qs = tile.add(512 + lr * 128);
                    copy128_avx2(r0.add(16), qs);
                    copy128_avx2(r1.add(16), qs.add(128));
                    copy128_avx2(r2.add(16), qs.add(256));
                    copy128_avx2(r3.add(16), qs.add(384));

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn repack_q5k_32_avx2(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 176;
        const TBYTES: usize = 5632;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let dd0 = read_u32_u(r0);
                    let dd1 = read_u32_u(r1);
                    let dd2 = read_u32_u(r2);
                    let dd3 = read_u32_u(r3);
                    write_u64_u(
                        tile.add(lr * 2),
                        pack_4x_u16(dd0 as u16, dd1 as u16, dd2 as u16, dd3 as u16),
                    );
                    write_u64_u(
                        tile.add(64 + lr * 2),
                        pack_4x_u16(
                            (dd0 >> 16) as u16,
                            (dd1 >> 16) as u16,
                            (dd2 >> 16) as u16,
                            (dd3 >> 16) as u16,
                        ),
                    );

                    let sc = tile.add(128 + lr * 12);
                    write_u64_u(sc, read_u64_u(r0.add(4)));
                    write_u32_u(sc.add(8), read_u32_u(r0.add(12)));
                    write_u64_u(sc.add(12), read_u64_u(r1.add(4)));
                    write_u32_u(sc.add(20), read_u32_u(r1.add(12)));
                    write_u64_u(sc.add(24), read_u64_u(r2.add(4)));
                    write_u32_u(sc.add(32), read_u32_u(r2.add(12)));
                    write_u64_u(sc.add(36), read_u64_u(r3.add(4)));
                    write_u32_u(sc.add(44), read_u32_u(r3.add(12)));

                    let qh = tile.add(512 + lr * 32);
                    copy32_avx2(r0.add(16), qh);
                    copy32_avx2(r1.add(16), qh.add(32));
                    copy32_avx2(r2.add(16), qh.add(64));
                    copy32_avx2(r3.add(16), qh.add(96));

                    let qs = tile.add(1536 + lr * 128);
                    copy128_avx2(r0.add(48), qs);
                    copy128_avx2(r1.add(48), qs.add(128));
                    copy128_avx2(r2.add(48), qs.add(256));
                    copy128_avx2(r3.add(48), qs.add(384));

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn repack_q6k_32_avx2(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 210;
        const TBYTES: usize = 6720;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    write_u64_u(
                        tile.add(lr * 2),
                        pack_4x_u16(
                            read_u16_u(r0.add(208)),
                            read_u16_u(r1.add(208)),
                            read_u16_u(r2.add(208)),
                            read_u16_u(r3.add(208)),
                        ),
                    );

                    let sc = tile.add(64 + lr * 16);
                    copy16_avx2(r0.add(192), sc);
                    copy16_avx2(r1.add(192), sc.add(16));
                    copy16_avx2(r2.add(192), sc.add(32));
                    copy16_avx2(r3.add(192), sc.add(48));

                    let qh = tile.add(576 + lr * 64);
                    copy64_avx2(r0.add(128), qh);
                    copy64_avx2(r1.add(128), qh.add(64));
                    copy64_avx2(r2.add(128), qh.add(128));
                    copy64_avx2(r3.add(128), qh.add(192));

                    let ql = tile.add(2624 + lr * 128);
                    copy128_avx2(r0, ql);
                    copy128_avx2(r1, ql.add(128));
                    copy128_avx2(r2, ql.add(256));
                    copy128_avx2(r3, ql.add(384));

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn repack_iq4xs_32_avx2(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 136;
        const TBYTES: usize = 4352;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let h0 = read_u64_u(r0);
                    let h1 = read_u64_u(r1);
                    let h2 = read_u64_u(r2);
                    let h3 = read_u64_u(r3);
                    write_u64_u(
                        tile.add(lr * 2),
                        pack_4x_u16(h0 as u16, h1 as u16, h2 as u16, h3 as u16),
                    );
                    write_u64_u(
                        tile.add(64 + lr * 2),
                        pack_4x_u16(
                            (h0 >> 16) as u16,
                            (h1 >> 16) as u16,
                            (h2 >> 16) as u16,
                            (h3 >> 16) as u16,
                        ),
                    );
                    let sl = _mm_set_epi32(
                        (h3 >> 32) as i32,
                        (h2 >> 32) as i32,
                        (h1 >> 32) as i32,
                        (h0 >> 32) as i32,
                    );
                    _mm_storeu_si128(tile.add(128 + lr * 4) as *mut __m128i, sl);

                    let qs = tile.add(256 + lr * 128);
                    copy128_avx2(r0.add(8), qs);
                    copy128_avx2(r1.add(8), qs.add(128));
                    copy128_avx2(r2.add(8), qs.add(256));
                    copy128_avx2(r3.add(8), qs.add(384));

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn repack_iq3s_32_avx2(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 110;
        const TBYTES: usize = 3520;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    write_u64_u(
                        tile.add(lr * 2),
                        pack_4x_u16(
                            read_u16_u(r0),
                            read_u16_u(r1),
                            read_u16_u(r2),
                            read_u16_u(r3),
                        ),
                    );
                    let sc = _mm_set_epi32(
                        read_u32_u(r3.add(106)) as i32,
                        read_u32_u(r2.add(106)) as i32,
                        read_u32_u(r1.add(106)) as i32,
                        read_u32_u(r0.add(106)) as i32,
                    );
                    _mm_storeu_si128(tile.add(64 + lr * 4) as *mut __m128i, sc);

                    let qh = _mm256_set_epi64x(
                        read_u64_u(r3.add(66)) as i64,
                        read_u64_u(r2.add(66)) as i64,
                        read_u64_u(r1.add(66)) as i64,
                        read_u64_u(r0.add(66)) as i64,
                    );
                    _mm256_storeu_si256(tile.add(192 + lr * 8) as *mut __m256i, qh);

                    let signs = tile.add(448 + lr * 32);
                    copy32_avx2(r0.add(74), signs);
                    copy32_avx2(r1.add(74), signs.add(32));
                    copy32_avx2(r2.add(74), signs.add(64));
                    copy32_avx2(r3.add(74), signs.add(96));

                    let qs = tile.add(1472 + lr * 64);
                    copy64_avx2(r0.add(2), qs);
                    copy64_avx2(r1.add(2), qs.add(64));
                    copy64_avx2(r2.add(2), qs.add(128));
                    copy64_avx2(r3.add(2), qs.add(192));

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn repack_q8_0_32_avx2(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 136;
        const TBYTES: usize = 4352;
        const KT_BLK: usize = 4;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let d0 = pack_4x_u16(
                        read_u16_u(r0),
                        read_u16_u(r0.add(34)),
                        read_u16_u(r0.add(68)),
                        read_u16_u(r0.add(102)),
                    );
                    let d1 = pack_4x_u16(
                        read_u16_u(r1),
                        read_u16_u(r1.add(34)),
                        read_u16_u(r1.add(68)),
                        read_u16_u(r1.add(102)),
                    );
                    let d2 = pack_4x_u16(
                        read_u16_u(r2),
                        read_u16_u(r2.add(34)),
                        read_u16_u(r2.add(68)),
                        read_u16_u(r2.add(102)),
                    );
                    let d3 = pack_4x_u16(
                        read_u16_u(r3),
                        read_u16_u(r3.add(34)),
                        read_u16_u(r3.add(68)),
                        read_u16_u(r3.add(102)),
                    );
                    _mm256_storeu_si256(
                        tile.add(lr * 8) as *mut __m256i,
                        _mm256_set_epi64x(d3 as i64, d2 as i64, d1 as i64, d0 as i64),
                    );

                    let qs = tile.add(256 + lr * 128);
                    for (ri, &rp) in [r0, r1, r2, r3].iter().enumerate() {
                        let dst_r = qs.add(ri * 128);
                        copy32_avx2(rp.add(2), dst_r);
                        copy32_avx2(rp.add(36), dst_r.add(32));
                        copy32_avx2(rp.add(70), dst_r.add(64));
                        copy32_avx2(rp.add(104), dst_r.add(96));
                    }

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn repack_iq4nl_32_avx2(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 72;
        const TBYTES: usize = 2304;
        const KT_BLK: usize = 8;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let d0 = pack_4x_u16(
                        read_u16_u(r0),
                        read_u16_u(r0.add(18)),
                        read_u16_u(r0.add(36)),
                        read_u16_u(r0.add(54)),
                    );
                    let d1 = pack_4x_u16(
                        read_u16_u(r1),
                        read_u16_u(r1.add(18)),
                        read_u16_u(r1.add(36)),
                        read_u16_u(r1.add(54)),
                    );
                    let d2 = pack_4x_u16(
                        read_u16_u(r2),
                        read_u16_u(r2.add(18)),
                        read_u16_u(r2.add(36)),
                        read_u16_u(r2.add(54)),
                    );
                    let d3 = pack_4x_u16(
                        read_u16_u(r3),
                        read_u16_u(r3.add(18)),
                        read_u16_u(r3.add(36)),
                        read_u16_u(r3.add(54)),
                    );
                    _mm256_storeu_si256(
                        tile.add(lr * 8) as *mut __m256i,
                        _mm256_set_epi64x(d3 as i64, d2 as i64, d1 as i64, d0 as i64),
                    );

                    let qs = tile.add(256 + lr * 64);
                    for (ri, &rp) in [r0, r1, r2, r3].iter().enumerate() {
                        let q0 = _mm_loadu_si128(rp.add(2) as *const __m128i);
                        let q1 = _mm_loadu_si128(rp.add(20) as *const __m128i);
                        let q2 = _mm_loadu_si128(rp.add(38) as *const __m128i);
                        let q3 = _mm_loadu_si128(rp.add(56) as *const __m128i);
                        let y0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
                        let y1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q2), q3, 1);
                        _mm256_storeu_si256(qs.add(ri * 64) as *mut __m256i, y0);
                        _mm256_storeu_si256(qs.add(ri * 64 + 32) as *mut __m256i, y1);
                    }

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn repack_mxfp4_32_avx2(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
    ) {
        const RBYTES: usize = 68;
        const TBYTES: usize = 2176;
        const KT_BLK: usize = 8;

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + KT_BLK).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * RBYTES;

            let mut lr = 0usize;
            while lr < OFLO_TILE_ROWS {
                prefetch_4rows(strip_src, row_stride, lr + 4, src_k_off);
                let mut r0 = strip_src.add(lr * row_stride + src_k_off);
                let mut r1 = r0.add(row_stride);
                let mut r2 = r1.add(row_stride);
                let mut r3 = r2.add(row_stride);
                let mut tile = strip_dst.add(kt0 * TBYTES);

                for _ in 0..k_cnt {
                    let e0 = pack_4x_u8(*r0, *r0.add(17), *r0.add(34), *r0.add(51));
                    let e1 = pack_4x_u8(*r1, *r1.add(17), *r1.add(34), *r1.add(51));
                    let e2 = pack_4x_u8(*r2, *r2.add(17), *r2.add(34), *r2.add(51));
                    let e3 = pack_4x_u8(*r3, *r3.add(17), *r3.add(34), *r3.add(51));
                    _mm_storeu_si128(
                        tile.add(lr * 4) as *mut __m128i,
                        _mm_set_epi32(e3 as i32, e2 as i32, e1 as i32, e0 as i32),
                    );

                    let qs = tile.add(128 + lr * 64);
                    for (ri, &rp) in [r0, r1, r2, r3].iter().enumerate() {
                        let q0 = _mm_loadu_si128(rp.add(1) as *const __m128i);
                        let q1 = _mm_loadu_si128(rp.add(18) as *const __m128i);
                        let q2 = _mm_loadu_si128(rp.add(35) as *const __m128i);
                        let q3 = _mm_loadu_si128(rp.add(52) as *const __m128i);
                        let y0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
                        let y1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q2), q3, 1);
                        _mm256_storeu_si256(qs.add(ri * 64) as *mut __m256i, y0);
                        _mm256_storeu_si256(qs.add(ri * 64 + 32) as *mut __m256i, y1);
                    }

                    r0 = r0.add(RBYTES);
                    r1 = r1.add(RBYTES);
                    r2 = r2.add(RBYTES);
                    r3 = r3.add(RBYTES);
                    tile = tile.add(TBYTES);
                }
                lr += 4;
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn repack_other_iq_32_avx2(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
        quant: QuantFormat,
    ) {
        let tbytes = quant.tile128_bytes() as usize;
        let rbytes = raw_tile_bytes(quant);
        let kt_blk = if tbytes <= 2624 { 8 } else { 4 };
        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + kt_blk).min(k_tiles);
            let k_cnt = kt_end - kt0;
            let src_k_off = kt0 * rbytes;
            for lr in 0..OFLO_TILE_ROWS {
                let mut b = strip_src.add(lr * row_stride + src_k_off);
                let mut tile = strip_dst.add(kt0 * tbytes);
                for _ in 0..k_cnt {
                    match quant {
                        QuantFormat::IQ3XXS => {
                            write_u16_u(tile.add(lr * 2), read_u16_u(b));
                            copy64_avx2(b.add(2), tile.add(64 + lr * 96));
                            copy32_avx2(b.add(66), tile.add(64 + lr * 96 + 64));
                        }
                        QuantFormat::IQ2XXS => {
                            write_u16_u(tile.add(lr * 2), read_u16_u(b));
                            copy64_avx2(b.add(2), tile.add(64 + lr * 64));
                        }
                        QuantFormat::IQ2XS => {
                            write_u16_u(tile.add(lr * 2), read_u16_u(b));
                            write_u64_u(tile.add(64 + lr * 8), read_u64_u(b.add(66)));
                            copy64_avx2(b.add(2), tile.add(320 + lr * 64));
                        }
                        QuantFormat::IQ2S => {
                            write_u16_u(tile.add(lr * 2), read_u16_u(b));
                            write_u64_u(tile.add(64 + lr * 8), read_u64_u(b.add(74)));
                            write_u64_u(tile.add(320 + lr * 8), read_u64_u(b.add(66)));
                            copy64_avx2(b.add(2), tile.add(576 + lr * 64));
                        }
                        QuantFormat::IQ1S => {
                            write_u16_u(tile.add(lr * 2), read_u16_u(b));
                            copy16_avx2(b.add(34), tile.add(64 + lr * 16));
                            copy32_avx2(b.add(2), tile.add(576 + lr * 32));
                        }
                        QuantFormat::IQ1M => {
                            write_u64_u(tile.add(lr * 8), read_u64_u(b.add(48)));
                            copy16_avx2(b.add(32), tile.add(256 + lr * 16));
                            copy32_avx2(b, tile.add(768 + lr * 32));
                        }
                        QuantFormat::NVFP4 => {
                            let d0 = read_u32_u(b) as u64;
                            let d1 = read_u32_u(b.add(36)) as u64;
                            write_u64_u(tile.add(lr * 8), d0 | (d1 << 32));
                            copy32_avx2(b.add(4), tile.add(256 + lr * 64));
                            copy32_avx2(b.add(40), tile.add(256 + lr * 64 + 32));
                        }
                        _ => unreachable!(),
                    }
                    b = b.add(rbytes);
                    tile = tile.add(tbytes);
                }
            }
            kt0 = kt_end;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn repack_strip_32_avx2(
        strip_src: *const u8,
        strip_dst: *mut u8,
        row_stride: usize,
        k_tiles: usize,
        quant: QuantFormat,
    ) {
        match quant {
            QuantFormat::Q4K => repack_q4k_32_avx2(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::Q5K => repack_q5k_32_avx2(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::Q6K => repack_q6k_32_avx2(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::IQ4XS => repack_iq4xs_32_avx2(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::IQ3S => repack_iq3s_32_avx2(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::Q8_0 => repack_q8_0_32_avx2(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::IQ4NL => repack_iq4nl_32_avx2(strip_src, strip_dst, row_stride, k_tiles),
            QuantFormat::MXFP4 => repack_mxfp4_32_avx2(strip_src, strip_dst, row_stride, k_tiles),
            _ => repack_other_iq_32_avx2(strip_src, strip_dst, row_stride, k_tiles, quant),
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Lossless Inverse Unpacker (`OfloTile128` -> Canonical Raw GGUF)
// ---------------------------------------------------------------------------

/// Exact lossless inverse mapping from `OfloTile128` SoA layout back to canonical raw GGUF
/// blocks into a caller-supplied output buffer (`0` heap allocations). Returns bytes written.
pub fn unpack_tile128_to_raw_gguf_into(
    tile128: &[u8],
    out: &mut [u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
) -> Result<usize, BwError> {
    let expected_raw = quant.raw_matrix_bytes(rows as u64, cols as u64) as usize;
    if out.len() < expected_raw {
        return Err(BwError::InvalidShape(format!(
            "raw out len {} < expected {} for [{rows}, {cols}] {quant:?}",
            out.len(),
            expected_raw
        )));
    }
    if !quant.supports_tile128() {
        if tile128.len() < expected_raw {
            return Err(BwError::InvalidShape(format!(
                "tile128 len {} < expected {} for [{rows}, {cols}] {quant:?}",
                tile128.len(),
                expected_raw
            )));
        }
        if expected_raw == 0 {
            return Ok(0);
        }
        out[..expected_raw].copy_from_slice(&tile128[..expected_raw]);
        return Ok(expected_raw);
    }
    let expected_tile = quant.tile128_matrix_bytes(rows as u64, cols as u64) as usize;
    if tile128.len() < expected_tile {
        return Err(BwError::InvalidShape(format!(
            "tile128 len {} < expected {} for [{rows}, {cols}] {quant:?}",
            tile128.len(),
            expected_tile
        )));
    }
    if expected_raw == 0 {
        return Ok(0);
    }

    let tk = quant.tile128_k() as usize;
    if !cols.is_multiple_of(tk) {
        return Err(BwError::InvalidShape(format!(
            "cols ({cols}) must be a multiple of tile128_k ({tk}) for {quant:?}"
        )));
    }

    unsafe {
        unpack_matrix_raw_ptr(tile128.as_ptr(), out.as_mut_ptr(), rows, cols, quant);
    }
    Ok(expected_raw)
}

/// Exact lossless inverse mapping from `OfloTile128` SoA layout back to canonical raw GGUF
/// blocks (used for bit-exact verification and fallback paths).
pub fn unpack_tile128_to_raw_gguf(
    tile128: &[u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
) -> Result<Vec<u8>, BwError> {
    if !quant.supports_tile128() {
        let expected_raw = quant.raw_matrix_bytes(rows as u64, cols as u64) as usize;
        if tile128.len() < expected_raw {
            return Err(BwError::InvalidShape(format!(
                "tile128 len {} < expected {} for [{rows}, {cols}] {quant:?}",
                tile128.len(),
                expected_raw
            )));
        }
        return Ok(tile128[..expected_raw].to_vec());
    }
    let expected_tile = quant.tile128_matrix_bytes(rows as u64, cols as u64) as usize;
    if tile128.len() < expected_tile {
        return Err(BwError::InvalidShape(format!(
            "tile128 len {} < expected {} for [{rows}, {cols}] {quant:?}",
            tile128.len(),
            expected_tile
        )));
    }

    let tk = quant.tile128_k() as usize;
    if !cols.is_multiple_of(tk) {
        return Err(BwError::InvalidShape(format!(
            "cols ({cols}) must be a multiple of tile128_k ({tk}) for {quant:?}"
        )));
    }

    let raw_len = quant.raw_matrix_bytes(rows as u64, cols as u64) as usize;
    if raw_len == 0 {
        return Ok(Vec::new());
    }

    let mut raw = Vec::<u8>::with_capacity(raw_len);
    unsafe {
        unpack_matrix_raw_ptr(tile128.as_ptr(), raw.as_mut_ptr(), rows, cols, quant);
        raw.set_len(raw_len);
    }
    Ok(raw)
}

unsafe fn unpack_matrix_raw_ptr(
    src: *const u8,
    dst: *mut u8,
    rows: usize,
    cols: usize,
    quant: QuantFormat,
) {
    let tk = quant.tile128_k() as usize;
    let row_tiles = rows.div_ceil(OFLO_TILE_ROWS);
    let k_tiles = cols / tk;
    let tbytes = quant.tile128_bytes() as usize;
    let rbytes = raw_tile_bytes(quant);
    let row_stride = quant.raw_row_bytes(cols as u64) as usize;
    let kt_blk = if tbytes <= 2624 { 8 } else { 4 };

    for tr in 0..row_tiles {
        let valid_rows = (rows - tr * OFLO_TILE_ROWS).min(OFLO_TILE_ROWS);
        let strip_src = src.add(tr * k_tiles * tbytes);
        let strip_dst = dst.add(tr * OFLO_TILE_ROWS * row_stride);

        let mut kt0 = 0usize;
        while kt0 < k_tiles {
            let kt_end = (kt0 + kt_blk).min(k_tiles);
            for lr in 0..valid_rows {
                let row_dst = strip_dst.add(lr * row_stride + kt0 * rbytes);
                for k in 0..(kt_end - kt0) {
                    let tile = strip_src.add((kt0 + k) * tbytes);
                    let b = row_dst.add(k * rbytes);
                    unpack_one_row_tile_ptr(tile, b, lr, quant);
                }
            }
            kt0 = kt_end;
        }
    }
}

#[inline(always)]
unsafe fn unpack_one_row_tile_ptr(tile: *const u8, b: *mut u8, lr: usize, quant: QuantFormat) {
    match quant {
        QuantFormat::Q4K => {
            write_u16_u(b, read_u16_u(tile.add(lr * 2)));
            write_u16_u(b.add(2), read_u16_u(tile.add(64 + lr * 2)));
            write_u64_u(b.add(4), read_u64_u(tile.add(128 + lr * 12)));
            write_u32_u(b.add(12), read_u32_u(tile.add(128 + lr * 12 + 8)));
            ptr::copy_nonoverlapping(tile.add(512 + lr * 128), b.add(16), 128);
        }
        QuantFormat::Q5K => {
            write_u16_u(b, read_u16_u(tile.add(lr * 2)));
            write_u16_u(b.add(2), read_u16_u(tile.add(64 + lr * 2)));
            write_u64_u(b.add(4), read_u64_u(tile.add(128 + lr * 12)));
            write_u32_u(b.add(12), read_u32_u(tile.add(128 + lr * 12 + 8)));
            ptr::copy_nonoverlapping(tile.add(512 + lr * 32), b.add(16), 32);
            ptr::copy_nonoverlapping(tile.add(1536 + lr * 128), b.add(48), 128);
        }
        QuantFormat::Q6K => {
            write_u16_u(b.add(208), read_u16_u(tile.add(lr * 2)));
            ptr::copy_nonoverlapping(tile.add(64 + lr * 16), b.add(192), 16);
            ptr::copy_nonoverlapping(tile.add(576 + lr * 64), b.add(128), 64);
            ptr::copy_nonoverlapping(tile.add(2624 + lr * 128), b, 128);
        }
        QuantFormat::IQ4XS => {
            write_u16_u(b, read_u16_u(tile.add(lr * 2)));
            write_u16_u(b.add(2), read_u16_u(tile.add(64 + lr * 2)));
            write_u32_u(b.add(4), read_u32_u(tile.add(128 + lr * 4)));
            ptr::copy_nonoverlapping(tile.add(256 + lr * 128), b.add(8), 128);
        }
        QuantFormat::IQ3S => {
            write_u16_u(b, read_u16_u(tile.add(lr * 2)));
            write_u32_u(b.add(106), read_u32_u(tile.add(64 + lr * 4)));
            write_u64_u(b.add(66), read_u64_u(tile.add(192 + lr * 8)));
            ptr::copy_nonoverlapping(tile.add(448 + lr * 32), b.add(74), 32);
            ptr::copy_nonoverlapping(tile.add(1472 + lr * 64), b.add(2), 64);
        }
        QuantFormat::IQ3XXS => {
            write_u16_u(b, read_u16_u(tile.add(lr * 2)));
            ptr::copy_nonoverlapping(tile.add(64 + lr * 96), b.add(2), 96);
        }
        QuantFormat::IQ2XXS => {
            write_u16_u(b, read_u16_u(tile.add(lr * 2)));
            ptr::copy_nonoverlapping(tile.add(64 + lr * 64), b.add(2), 64);
        }
        QuantFormat::IQ2XS => {
            write_u16_u(b, read_u16_u(tile.add(lr * 2)));
            write_u64_u(b.add(66), read_u64_u(tile.add(64 + lr * 8)));
            ptr::copy_nonoverlapping(tile.add(320 + lr * 64), b.add(2), 64);
        }
        QuantFormat::IQ2S => {
            write_u16_u(b, read_u16_u(tile.add(lr * 2)));
            write_u64_u(b.add(74), read_u64_u(tile.add(64 + lr * 8)));
            write_u64_u(b.add(66), read_u64_u(tile.add(320 + lr * 8)));
            ptr::copy_nonoverlapping(tile.add(576 + lr * 64), b.add(2), 64);
        }
        QuantFormat::IQ1S => {
            write_u16_u(b, read_u16_u(tile.add(lr * 2)));
            ptr::copy_nonoverlapping(tile.add(64 + lr * 16), b.add(34), 16);
            ptr::copy_nonoverlapping(tile.add(576 + lr * 32), b.add(2), 32);
        }
        QuantFormat::IQ1M => {
            write_u64_u(b.add(48), read_u64_u(tile.add(lr * 8)));
            ptr::copy_nonoverlapping(tile.add(256 + lr * 16), b.add(32), 16);
            ptr::copy_nonoverlapping(tile.add(768 + lr * 32), b, 32);
        }
        QuantFormat::Q8_0 => {
            let d = read_u64_u(tile.add(lr * 8));
            let qsrc = tile.add(256 + lr * 128);
            write_u16_u(b, d as u16);
            ptr::copy_nonoverlapping(qsrc, b.add(2), 32);
            write_u16_u(b.add(34), (d >> 16) as u16);
            ptr::copy_nonoverlapping(qsrc.add(32), b.add(36), 32);
            write_u16_u(b.add(68), (d >> 32) as u16);
            ptr::copy_nonoverlapping(qsrc.add(64), b.add(70), 32);
            write_u16_u(b.add(102), (d >> 48) as u16);
            ptr::copy_nonoverlapping(qsrc.add(96), b.add(104), 32);
        }
        QuantFormat::IQ4NL => {
            let d = read_u64_u(tile.add(lr * 8));
            let qsrc = tile.add(256 + lr * 64);
            write_u16_u(b, d as u16);
            ptr::copy_nonoverlapping(qsrc, b.add(2), 16);
            write_u16_u(b.add(18), (d >> 16) as u16);
            ptr::copy_nonoverlapping(qsrc.add(16), b.add(20), 16);
            write_u16_u(b.add(36), (d >> 32) as u16);
            ptr::copy_nonoverlapping(qsrc.add(32), b.add(38), 16);
            write_u16_u(b.add(54), (d >> 48) as u16);
            ptr::copy_nonoverlapping(qsrc.add(48), b.add(56), 16);
        }
        QuantFormat::MXFP4 => {
            let e = read_u32_u(tile.add(lr * 4));
            let qsrc = tile.add(128 + lr * 64);
            *b = e as u8;
            ptr::copy_nonoverlapping(qsrc, b.add(1), 16);
            *b.add(17) = (e >> 8) as u8;
            ptr::copy_nonoverlapping(qsrc.add(16), b.add(18), 16);
            *b.add(34) = (e >> 16) as u8;
            ptr::copy_nonoverlapping(qsrc.add(32), b.add(35), 16);
            *b.add(51) = (e >> 24) as u8;
            ptr::copy_nonoverlapping(qsrc.add(48), b.add(52), 16);
        }
        QuantFormat::NVFP4 => {
            let d = read_u64_u(tile.add(lr * 8));
            let qsrc = tile.add(256 + lr * 64);
            write_u32_u(b, d as u32);
            ptr::copy_nonoverlapping(qsrc, b.add(4), 32);
            write_u32_u(b.add(36), (d >> 32) as u32);
            ptr::copy_nonoverlapping(qsrc.add(32), b.add(40), 32);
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
        | QuantFormat::Q3K => {
            unreachable!("non-Tile128 format {quant:?} routed to verbatim passthrough")
        }
    }
}

/// Dequantizes an `OfloTile128` SoA matrix directly into FP32 (`0 ULP` exact identity with
/// `oflo_gguf::ref_dequant::dequant_matrix_raw_gguf`).
pub fn dequant_tile128_matrix(
    tile128: &[u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    out: &mut [f32],
) -> Result<(), BwError> {
    let raw = unpack_tile128_to_raw_gguf(tile128, rows, cols, quant)?;
    dequant_matrix_raw_gguf(&raw, rows, cols, quant, out)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Single-Extent 4 KiB Contiguous `[gate, up, down]` MoE Expert Slab Packer
// ---------------------------------------------------------------------------

/// Packs one MoE expert's `[gate, up, down]` matrices (`gate`: `[ffn_dim, hidden_dim]`,
/// `up`: `[ffn_dim, hidden_dim]`, `down`: `[hidden_dim, ffn_dim]`) directly into a caller-supplied
/// 4 KiB-aligned slab buffer with **zero intermediate allocations** and exact 64B ZMM / 128B
/// Blackwell warp alignment.
#[allow(clippy::too_many_arguments)]
pub fn pack_expert_slab_4k_into(
    gate_raw: &[u8],
    up_raw: &[u8],
    down_raw: &[u8],
    slab_out: &mut [u8],
    ffn_dim: usize,
    hidden_dim: usize,
    gate_up_quant: QuantFormat,
    down_quant: QuantFormat,
) -> Result<ExpertSlabLayout, BwError> {
    let layout = OfloBwExpertSlice::compute_slab_layout(
        ffn_dim as u32,
        hidden_dim as u32,
        gate_up_quant,
        down_quant,
        RepackLayout::Tile128Soa,
    );
    let total = layout.aligned_4k_bytes as usize;
    if slab_out.len() < total {
        return Err(BwError::InvalidShape(format!(
            "slab_out len {} < aligned_4k_bytes {}",
            slab_out.len(),
            total
        )));
    }

    let g_off = layout.gate_offset as usize;
    let u_off = layout.up_offset as usize;
    let d_off = layout.down_offset as usize;
    let g_len = if gate_up_quant.supports_tile128() {
        gate_up_quant.tile128_matrix_bytes(ffn_dim as u64, hidden_dim as u64) as usize
    } else {
        gate_up_quant.raw_matrix_bytes(ffn_dim as u64, hidden_dim as u64) as usize
    };
    let u_len = g_len;
    let d_len = if down_quant.supports_tile128() {
        down_quant.tile128_matrix_bytes(hidden_dim as u64, ffn_dim as u64) as usize
    } else {
        down_quant.raw_matrix_bytes(hidden_dim as u64, ffn_dim as u64) as usize
    };

    repack_raw_gguf_to_tile128_into(
        gate_raw,
        &mut slab_out[g_off..g_off + g_len],
        ffn_dim,
        hidden_dim,
        gate_up_quant,
    )?;
    if u_off > g_off + g_len {
        slab_out[g_off + g_len..u_off].fill(0);
    }

    repack_raw_gguf_to_tile128_into(
        up_raw,
        &mut slab_out[u_off..u_off + u_len],
        ffn_dim,
        hidden_dim,
        gate_up_quant,
    )?;
    if d_off > u_off + u_len {
        slab_out[u_off + u_len..d_off].fill(0);
    }

    repack_raw_gguf_to_tile128_into(
        down_raw,
        &mut slab_out[d_off..d_off + d_len],
        hidden_dim,
        ffn_dim,
        down_quant,
    )?;
    if total > d_off + d_len {
        slab_out[d_off + d_len..total].fill(0);
    }

    Ok(layout)
}

/// Packs one MoE expert's `[gate, up, down]` matrices (`gate`: `[ffn_dim, hidden_dim]`,
/// `up`: `[ffn_dim, hidden_dim]`, `down`: `[hidden_dim, ffn_dim]`) into a single contiguous
/// 4 KiB-aligned `OfloTile128` slab (`gate`, `up`, `down` each 64B ZMM & 128B Blackwell warp
/// aligned inside, with single-pass zero-intermediate-copy packing).
#[allow(clippy::too_many_arguments)]
pub fn pack_expert_slab_4k(
    gate_raw: &[u8],
    up_raw: &[u8],
    down_raw: &[u8],
    ffn_dim: usize,
    hidden_dim: usize,
    gate_up_quant: QuantFormat,
    down_quant: QuantFormat,
) -> Result<(Vec<u8>, ExpertSlabLayout), BwError> {
    validate_repack_inputs(gate_raw, ffn_dim, hidden_dim, gate_up_quant)?;
    validate_repack_inputs(up_raw, ffn_dim, hidden_dim, gate_up_quant)?;
    validate_repack_inputs(down_raw, hidden_dim, ffn_dim, down_quant)?;

    let layout = OfloBwExpertSlice::compute_slab_layout(
        ffn_dim as u32,
        hidden_dim as u32,
        gate_up_quant,
        down_quant,
        RepackLayout::Tile128Soa,
    );
    let total = layout.aligned_4k_bytes as usize;
    let g_off = layout.gate_offset as usize;
    let u_off = layout.up_offset as usize;
    let d_off = layout.down_offset as usize;
    let g_len = if gate_up_quant.supports_tile128() {
        gate_up_quant.tile128_matrix_bytes(ffn_dim as u64, hidden_dim as u64) as usize
    } else {
        gate_up_quant.raw_matrix_bytes(ffn_dim as u64, hidden_dim as u64) as usize
    };
    let u_len = g_len;
    let d_len = if down_quant.supports_tile128() {
        down_quant.tile128_matrix_bytes(hidden_dim as u64, ffn_dim as u64) as usize
    } else {
        down_quant.raw_matrix_bytes(hidden_dim as u64, ffn_dim as u64) as usize
    };
    let isa = active_repack_isa();

    // Single allocation without redundant full-slab zeroing: every payload byte is overwritten
    // directly by the SIMD repacker and any alignment / 4 KiB tail bytes are explicitly zeroed.
    let mut slab = Vec::<u8>::with_capacity(total);
    unsafe {
        let base = slab.as_mut_ptr();
        if gate_up_quant.supports_tile128() {
            repack_matrix_raw_ptr(
                gate_raw.as_ptr(),
                base.add(g_off),
                ffn_dim,
                hidden_dim,
                gate_up_quant,
                isa,
                false,
            );
        } else {
            ptr::copy_nonoverlapping(gate_raw.as_ptr(), base.add(g_off), g_len);
        }
        if u_off > g_off + g_len {
            ptr::write_bytes(base.add(g_off + g_len), 0, u_off - (g_off + g_len));
        }

        if gate_up_quant.supports_tile128() {
            repack_matrix_raw_ptr(
                up_raw.as_ptr(),
                base.add(u_off),
                ffn_dim,
                hidden_dim,
                gate_up_quant,
                isa,
                false,
            );
        } else {
            ptr::copy_nonoverlapping(up_raw.as_ptr(), base.add(u_off), u_len);
        }
        if d_off > u_off + u_len {
            ptr::write_bytes(base.add(u_off + u_len), 0, d_off - (u_off + u_len));
        }

        if down_quant.supports_tile128() {
            repack_matrix_raw_ptr(
                down_raw.as_ptr(),
                base.add(d_off),
                hidden_dim,
                ffn_dim,
                down_quant,
                isa,
                false,
            );
        } else {
            ptr::copy_nonoverlapping(down_raw.as_ptr(), base.add(d_off), d_len);
        }
        if total > d_off + d_len {
            ptr::write_bytes(base.add(d_off + d_len), 0, total - (d_off + d_len));
        }
        slab.set_len(total);
    }

    Ok((slab, layout))
}

fn validate_repack_inputs(
    raw_gguf: &[u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
) -> Result<(), BwError> {
    let expected_raw = quant.raw_matrix_bytes(rows as u64, cols as u64) as usize;
    if raw_gguf.len() < expected_raw {
        return Err(BwError::InvalidShape(format!(
            "raw_gguf len {} < expected {} for [{rows}, {cols}] {quant:?}",
            raw_gguf.len(),
            expected_raw
        )));
    }
    if quant.supports_tile128() {
        let tk = quant.tile128_k() as usize;
        if !cols.is_multiple_of(tk) {
            return Err(BwError::InvalidShape(format!(
                "cols ({cols}) must be a multiple of tile128_k ({tk}) for {quant:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oflo_gguf::quant::{f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3};
    use std::time::Instant;

    fn make_valid_raw_matrix(rows: usize, cols: usize, q: QuantFormat, seed_init: u64) -> Vec<u8> {
        let mut seed = seed_init;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };
        let row_bytes = q.raw_row_bytes(cols as u64) as usize;
        let mut raw = vec![0u8; rows * row_bytes];
        for b in &mut raw {
            *b = next_u8();
        }
        let s_d = f32_to_f16(0.03125).to_le_bytes();
        let s_m = f32_to_f16(0.015625).to_le_bytes();
        match q {
            QuantFormat::F32 => {
                for (i, c) in raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let v = ((i % 37) as f32 - 18.0) * 0.0625;
                    c.copy_from_slice(&v.to_le_bytes());
                }
            }
            QuantFormat::F16 => {
                for (i, c) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let v = ((i % 29) as f32 - 14.0) * 0.125;
                    c.copy_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
            QuantFormat::BF16 => {
                for (i, c) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let v = ((i % 31) as f32 - 15.0) * 0.125;
                    c.copy_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
            }
            QuantFormat::FP8E4M3 => {
                for (i, b) in raw.iter_mut().enumerate() {
                    let v = ((i % 19) as f32 - 9.0) * 0.25;
                    *b = f32_to_fp8_e4m3(v);
                }
            }
            QuantFormat::Q4_0 => {
                for blk in raw.as_chunks_mut::<18>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                }
            }
            QuantFormat::Q4_1 => {
                for blk in raw.as_chunks_mut::<20>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                    blk[2..4].copy_from_slice(&s_m);
                }
            }
            QuantFormat::Q5_0 => {
                for blk in raw.as_chunks_mut::<22>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                }
            }
            QuantFormat::Q5_1 => {
                for blk in raw.as_chunks_mut::<24>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                    blk[2..4].copy_from_slice(&s_m);
                }
            }
            QuantFormat::Q2K => {
                for blk in raw.as_chunks_mut::<84>().0 {
                    blk[80..82].copy_from_slice(&s_d);
                    blk[82..84].copy_from_slice(&s_m);
                }
            }
            QuantFormat::Q3K => {
                for blk in raw.as_chunks_mut::<110>().0 {
                    blk[108..110].copy_from_slice(&s_d);
                }
            }
            QuantFormat::Q8_0 => {
                for blk in raw.as_chunks_mut::<34>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                }
            }
            QuantFormat::IQ4NL => {
                for blk in raw.as_chunks_mut::<18>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                }
            }
            QuantFormat::MXFP4 => {
                for blk in raw.as_chunks_mut::<17>().0 {
                    blk[0] = 126;
                }
            }
            QuantFormat::NVFP4 => {
                for blk in raw.as_chunks_mut::<36>().0 {
                    blk[0] = f32_to_fp8_e4m3(0.5);
                    blk[1] = f32_to_fp8_e4m3(1.0);
                    blk[2] = f32_to_fp8_e4m3(1.5);
                    blk[3] = f32_to_fp8_e4m3(2.0);
                }
            }
            QuantFormat::Q4K => {
                for blk in raw.as_chunks_mut::<144>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                    blk[2..4].copy_from_slice(&s_m);
                }
            }
            QuantFormat::Q5K => {
                for blk in raw.as_chunks_mut::<176>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                    blk[2..4].copy_from_slice(&s_m);
                }
            }
            QuantFormat::Q6K => {
                for blk in raw.as_chunks_mut::<210>().0 {
                    blk[208..210].copy_from_slice(&s_d);
                }
            }
            QuantFormat::IQ4XS => {
                for blk in raw.as_chunks_mut::<136>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                }
            }
            QuantFormat::IQ3S => {
                for blk in raw.as_chunks_mut::<110>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                }
            }
            QuantFormat::IQ3XXS => {
                for blk in raw.as_chunks_mut::<98>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                }
            }
            QuantFormat::IQ2XXS => {
                for blk in raw.as_chunks_mut::<66>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                }
            }
            QuantFormat::IQ2XS => {
                for blk in raw.as_chunks_mut::<74>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                }
            }
            QuantFormat::IQ2S => {
                for blk in raw.as_chunks_mut::<82>().0 {
                    blk[0..2].copy_from_slice(&s_d);
                }
            }
            QuantFormat::IQ1S => {
                for blk in raw.as_chunks_mut::<50>().0 {
                    blk[0..2].copy_from_slice(&s_d);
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
        raw
    }

    fn supported_isas() -> Vec<RepackIsa> {
        let mut out = vec![RepackIsa::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                out.push(RepackIsa::Avx2);
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                out.push(RepackIsa::Avx512);
                if std::arch::is_x86_feature_detected!("avx512vbmi") {
                    out.push(RepackIsa::Avx512Vbmi);
                }
            }
        }
        out
    }

    #[test]
    fn test_tile128_zero_ulp_identity_all_18_quants() {
        let isas = supported_isas();
        // Verify both 32-row aligned (64x1280 -> exercises KT_BLK=4/8 + tail kt) and
        // non-32-row-aligned (37x768 -> exercises full strip + zero-padded tail strip).
        for &(rows, cols) in &[(64usize, 1280usize), (37usize, 768usize)] {
            for (qi, &q) in QuantFormat::ALL.iter().enumerate() {
                let raw = make_valid_raw_matrix(
                    rows,
                    cols,
                    q,
                    0xCAFE_0000_0000_0001 + (qi as u64) * 97 + (rows as u64) * 13,
                );
                let scalar_tile =
                    repack_raw_gguf_to_tile128_with_isa(&raw, rows, cols, q, RepackIsa::Scalar)
                        .expect("scalar repack");

                // Prove 0.0% byte bloat on 32-row aligned matrices
                if rows.is_multiple_of(OFLO_TILE_ROWS) {
                    assert_eq!(
                        scalar_tile.len(),
                        raw.len(),
                        "expected 0.0% byte bloat for {q:?}: tile128={} vs raw={}",
                        scalar_tile.len(),
                        raw.len()
                    );
                }

                // Prove bit-for-bit ISA equivalence across Scalar / AVX2 / AVX-512 / AVX-512 VBMI
                for &isa in &isas {
                    let simd_tile = repack_raw_gguf_to_tile128_with_isa(&raw, rows, cols, q, isa)
                        .expect("simd repack");
                    assert_eq!(
                        simd_tile, scalar_tile,
                        "ISA {isa:?} != Scalar for {q:?} [{rows}x{cols}]"
                    );
                }

                // Prove zero-alloc `_into` variant matches bit-for-bit
                let mut into_buf = vec![0xAAu8; scalar_tile.len()];
                let written =
                    repack_raw_gguf_to_tile128_into(&raw, &mut into_buf, rows, cols, q)
                        .expect("repack_into");
                assert_eq!(written, scalar_tile.len());
                assert_eq!(into_buf, scalar_tile);

                // Prove exact bit-for-bit reversibility
                let unpacked = unpack_tile128_to_raw_gguf(&scalar_tile, rows, cols, q)
                    .expect("unpack_tile128_to_raw_gguf");
                assert_eq!(unpacked, raw, "roundtrip raw bytes mismatch for {q:?}");

                // Prove 0 ULP (exact bit equality + max_abs_diff == 0.0) against oflo-gguf ref_dequant
                let mut ref_fp32 = vec![0.0f32; rows * cols];
                let mut tile_fp32 = vec![0.0f32; rows * cols];
                dequant_matrix_raw_gguf(&raw, rows, cols, q, &mut ref_fp32).expect("ref dequant");
                dequant_tile128_matrix(&scalar_tile, rows, cols, q, &mut tile_fp32)
                    .expect("tile128 dequant");

                let mut max_abs_diff = 0.0f32;
                for i in 0..(rows * cols) {
                    let d = (ref_fp32[i] - tile_fp32[i]).abs();
                    if d > max_abs_diff {
                        max_abs_diff = d;
                    }
                    assert_eq!(
                        ref_fp32[i].to_bits(),
                        tile_fp32[i].to_bits(),
                        "0 ULP violated for {q:?} at idx {i}: {} vs {}",
                        ref_fp32[i],
                        tile_fp32[i]
                    );
                }
                assert_eq!(max_abs_diff, 0.0);
            }
        }
    }

    #[test]
    fn test_pack_expert_slab_4k_qwen4_geometry() {
        // Real Qwen4-35B-A3B expert geometry: ffn_dim=512, hidden_dim=2048,
        // gate/up=IQ3_S, down=IQ4_XS.
        let ffn_dim = 512usize;
        let hidden_dim = 2048usize;
        let gate_raw = make_valid_raw_matrix(ffn_dim, hidden_dim, QuantFormat::IQ3S, 11);
        let up_raw = make_valid_raw_matrix(ffn_dim, hidden_dim, QuantFormat::IQ3S, 22);
        let down_raw = make_valid_raw_matrix(hidden_dim, ffn_dim, QuantFormat::IQ4XS, 33);

        let (slab, layout) = pack_expert_slab_4k(
            &gate_raw,
            &up_raw,
            &down_raw,
            ffn_dim,
            hidden_dim,
            QuantFormat::IQ3S,
            QuantFormat::IQ4XS,
        )
        .expect("pack_expert_slab_4k");

        assert_eq!(slab.len(), layout.aligned_4k_bytes as usize);
        assert_eq!(slab.len() % 4096, 0);
        assert_eq!(layout.gate_offset % 128, 0);
        assert_eq!(layout.up_offset % 128, 0);
        assert_eq!(layout.down_offset % 128, 0);
        assert_eq!(
            layout.exact_bytes as usize,
            gate_raw.len() + up_raw.len() + down_raw.len(),
            "expected 0.0% internal byte bloat"
        );

        let slice_meta = OfloBwExpertSlice {
            layer_idx: 0,
            expert_idx: 0,
            gate_up_quant: QuantFormat::IQ3S,
            down_quant: QuantFormat::IQ4XS,
            layout: RepackLayout::Tile128Soa,
            hidden_dim: hidden_dim as u32,
            ffn_dim: ffn_dim as u32,
            file_offset_4k: 4096,
            slab: layout,
            crc32c: 0,
        };
        assert!(slice_meta.is_aligned_zmm_and_warp128());
        assert!(slice_meta.has_zero_internal_bloat());
        slice_meta.validate_layout().expect("validate_layout");

        let (g_sl, u_sl, d_sl) = slice_meta.part_slices(&slab).expect("part_slices");
        assert_eq!(
            unpack_tile128_to_raw_gguf(g_sl, ffn_dim, hidden_dim, QuantFormat::IQ3S).unwrap(),
            gate_raw
        );
        assert_eq!(
            unpack_tile128_to_raw_gguf(u_sl, ffn_dim, hidden_dim, QuantFormat::IQ3S).unwrap(),
            up_raw
        );
        assert_eq!(
            unpack_tile128_to_raw_gguf(d_sl, hidden_dim, ffn_dim, QuantFormat::IQ4XS).unwrap(),
            down_raw
        );

        // Verify zero-alloc `_into` variant matches bit-for-bit
        let mut slab2 = vec![0xFFu8; layout.aligned_4k_bytes as usize];
        let layout2 = pack_expert_slab_4k_into(
            &gate_raw,
            &up_raw,
            &down_raw,
            &mut slab2,
            ffn_dim,
            hidden_dim,
            QuantFormat::IQ3S,
            QuantFormat::IQ4XS,
        )
        .expect("pack_expert_slab_4k_into");
        assert_eq!(layout2, layout);
        assert_eq!(slab2, slab);
    }

    #[test]
    fn test_repack_simd_throughput_all_hot_quants() {
        let isa = active_repack_isa();
        let hot_formats = [
            QuantFormat::Q4K,
            QuantFormat::Q5K,
            QuantFormat::Q6K,
            QuantFormat::IQ4XS,
            QuantFormat::IQ4NL,
            QuantFormat::IQ3S,
            QuantFormat::Q8_0,
            QuantFormat::MXFP4,
        ];
        let rows = if cfg!(debug_assertions) { 256usize } else { 4096usize };
        let cols = if cfg!(debug_assertions) { 512usize } else { 4096usize };
        let iters = if cfg!(debug_assertions) { 1usize } else { 8usize };

        println!("[repack_bench] Active ISA = {isa:?}, shape = [{rows}x{cols}], iters = {iters}");
        for &q in &hot_formats {
            let raw = vec![0x5Au8; q.raw_matrix_bytes(rows as u64, cols as u64) as usize];
            let mut dst = vec![0u8; q.tile128_matrix_bytes(rows as u64, cols as u64) as usize];

            // Warmup
            repack_raw_gguf_to_tile128_into(&raw, &mut dst, rows, cols, q).unwrap();

            let t0 = Instant::now();
            for _ in 0..iters {
                repack_raw_gguf_to_tile128_into(&raw, &mut dst, rows, cols, q).unwrap();
            }
            let dt_into = t0.elapsed().as_secs_f64();
            let gb_into = (raw.len() as f64 * iters as f64) / dt_into / 1e9;

            // Fresh-allocation cold repack_raw_gguf_to_tile128
            let t1 = Instant::now();
            let mut checksum = 0usize;
            for _ in 0..iters {
                let out = repack_raw_gguf_to_tile128(&raw, rows, cols, q).unwrap();
                checksum ^= out[0] as usize ^ out[out.len() - 1] as usize;
            }
            let dt_alloc = t1.elapsed().as_secs_f64();
            let gb_alloc = (raw.len() as f64 * iters as f64) / dt_alloc / 1e9;

            // Single-thread scalar baseline comparison
            let mut scalar_dst = vec![0u8; dst.len()];
            let t2 = Instant::now();
            unsafe {
                repack_matrix_raw_ptr(
                    raw.as_ptr(),
                    scalar_dst.as_mut_ptr(),
                    rows,
                    cols,
                    q,
                    RepackIsa::Scalar,
                    false,
                );
            }
            let dt_scalar = t2.elapsed().as_secs_f64();
            let gb_scalar = (raw.len() as f64) / dt_scalar / 1e9;
            assert_eq!(dst, scalar_dst, "bench parity mismatch for {q:?}");

            println!(
                "  {q:?}: size={:.2} MiB | into={gb_into:.2} GB/s | cold_alloc={gb_alloc:.2} GB/s | scalar_into={gb_scalar:.2} GB/s (chk={checksum})",
                raw.len() as f64 / (1024.0 * 1024.0),
            );
        }

        // True out-of-L3 (> 96 MiB 3D V-Cache) cold DDR5 streaming test (release only)
        if !cfg!(debug_assertions) {
            let big_rows = 16384usize;
            let big_cols = 16384usize;
            for &q in &[QuantFormat::Q4K, QuantFormat::IQ3S, QuantFormat::Q8_0, QuantFormat::MXFP4] {
                let raw = vec![0x3Cu8; q.raw_matrix_bytes(big_rows as u64, big_cols as u64) as usize];
                let mut dst = vec![0u8; q.tile128_matrix_bytes(big_rows as u64, big_cols as u64) as usize];

                // Cold DDR5 into (out-of-L3, > 100 MiB working set)
                let t0 = Instant::now();
                repack_raw_gguf_to_tile128_into(&raw, &mut dst, big_rows, big_cols, q).unwrap();
                let dt_into = t0.elapsed().as_secs_f64();
                let gb_into = (raw.len() as f64) / dt_into / 1e9;

                // Cold DDR5 fresh alloc
                let t1 = Instant::now();
                let out = repack_raw_gguf_to_tile128(&raw, big_rows, big_cols, q).unwrap();
                let dt_alloc = t1.elapsed().as_secs_f64();
                let gb_alloc = (raw.len() as f64) / dt_alloc / 1e9;
                assert_eq!(out[0], dst[0]);
                assert_eq!(out[out.len() - 1], dst[dst.len() - 1]);

                println!(
                    "  [out-of-L3] {q:?} [{big_rows}x{big_cols}] ({:.1} MiB): into={gb_into:.2} GB/s | cold_alloc={gb_alloc:.2} GB/s",
                    raw.len() as f64 / (1024.0 * 1024.0),
                );
            }

            // Real Qwen4-35B-A3B expert slab packing throughput (512x2048 IQ3S gate/up + 2048x512 Q4K down)
            let g_raw = vec![0x11u8; QuantFormat::IQ3S.raw_matrix_bytes(512, 2048) as usize];
            let u_raw = vec![0x22u8; QuantFormat::IQ3S.raw_matrix_bytes(512, 2048) as usize];
            let d_raw = vec![0x33u8; QuantFormat::Q4K.raw_matrix_bytes(2048, 512) as usize];
            let total_slab = g_raw.len() + u_raw.len() + d_raw.len();
            let mut slab_buf = vec![0u8; total_slab];
            pack_expert_slab_4k_into(
                &g_raw,
                &u_raw,
                &d_raw,
                &mut slab_buf,
                512,
                2048,
                QuantFormat::IQ3S,
                QuantFormat::Q4K,
            )
            .unwrap();
            let slab_iters = 64usize;
            let t0 = Instant::now();
            for _ in 0..slab_iters {
                pack_expert_slab_4k_into(
                    &g_raw,
                    &u_raw,
                    &d_raw,
                    &mut slab_buf,
                    512,
                    2048,
                    QuantFormat::IQ3S,
                    QuantFormat::Q4K,
                )
                .unwrap();
            }
            let dt_slab_into = t0.elapsed().as_secs_f64();
            let gb_slab_into = (total_slab as f64 * slab_iters as f64) / dt_slab_into / 1e9;

            let t1 = Instant::now();
            let mut s_chk = 0usize;
            for _ in 0..slab_iters {
                let (s, _) = pack_expert_slab_4k(
                    &g_raw,
                    &u_raw,
                    &d_raw,
                    512,
                    2048,
                    QuantFormat::IQ3S,
                    QuantFormat::Q4K,
                )
                .unwrap();
                s_chk ^= s[0] as usize ^ s[s.len() - 1] as usize;
            }
            let dt_slab_alloc = t1.elapsed().as_secs_f64();
            let gb_slab_alloc = (total_slab as f64 * slab_iters as f64) / dt_slab_alloc / 1e9;
            println!(
                "  [Qwen4 expert slab 1456 KiB] into={gb_slab_into:.2} GB/s | alloc={gb_slab_alloc:.2} GB/s (chk={s_chk})"
            );
        }
    }
}
