//! Exact Single-Copy `OfloTile128` 32-row 64-byte-aligned SoA Repacker & `0 ULP` Verifier.
//!
//! Matches `cuda/include/oflo_tile128.cuh` and `oflo-cpu` bit-for-bit with **0.0% byte bloat**
//! on 32-row aligned matrices across all 18 `QuantFormat` variants. Also packs routed MoE
//! `[gate, up, down]` triples into single 4 KiB-aligned slabs (`3x` fewer NVMe IOPS).

use crate::BwError;
use oflo_gguf::ref_dequant::dequant_matrix_raw_gguf;
use oflo_tensor::{ExpertSlabLayout, QuantFormat, OFLO_TILE128_ROWS};

pub const OFLO_TILE_ROWS: usize = OFLO_TILE128_ROWS as usize;

/// Exact bit-for-bit repacker from row-major raw GGUF blocks `[rows, cols]` into
/// single-copy 32-row 64B-aligned `OfloTile128` SoA layout (`0.0%` byte bloat when
/// `rows % 32 == 0`). Dense formats (`F32`/`F16`/`BF16`/`FP8E4M3`) are preserved verbatim.
pub fn repack_raw_gguf_to_tile128(
    raw_gguf: &[u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
) -> Result<Vec<u8>, BwError> {
    let expected_raw = quant.raw_matrix_bytes(rows as u64, cols as u64) as usize;
    if raw_gguf.len() < expected_raw {
        return Err(BwError::InvalidShape(format!(
            "raw_gguf len {} < expected {} for [{rows}, {cols}] {quant:?}",
            raw_gguf.len(),
            expected_raw
        )));
    }
    if !quant.is_quantized() {
        return Ok(raw_gguf[..expected_raw].to_vec());
    }

    let tk = quant.tile128_k() as usize;
    if !cols.is_multiple_of(tk) {
        return Err(BwError::InvalidShape(format!(
            "cols ({cols}) must be a multiple of tile128_k ({tk}) for {quant:?}"
        )));
    }

    let row_tiles = rows.div_ceil(OFLO_TILE_ROWS);
    let k_tiles = cols / tk;
    let tbytes = quant.tile128_bytes() as usize;
    let row_stride = quant.raw_row_bytes(cols as u64) as usize;
    let mut out = vec![0u8; row_tiles * k_tiles * tbytes];

    for tr in 0..row_tiles {
        for kt in 0..k_tiles {
            let tile_base = (tr * k_tiles + kt) * tbytes;
            let tile = &mut out[tile_base..tile_base + tbytes];

            for lr in 0..OFLO_TILE_ROWS {
                let row = tr * OFLO_TILE_ROWS + lr;
                if row >= rows {
                    break;
                }
                let rptr = &raw_gguf[row * row_stride..(row + 1) * row_stride];
                pack_one_row_tile(rptr, tile, kt, lr, quant);
            }
        }
    }

    Ok(out)
}

#[inline]
fn pack_one_row_tile(rptr: &[u8], tile: &mut [u8], kt: usize, lr: usize, quant: QuantFormat) {
    match quant {
        QuantFormat::Q4K => {
            // RawQ4K (144B): d[2], dmin[2], scales[12], qs[128]
            // Tile128Q4K (4608B): d[32](64), dmin[32](64), scales[32*12](384), qs[32*128](4096)
            let b = &rptr[kt * 144..(kt + 1) * 144];
            tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]);
            tile[64 + lr * 2..64 + lr * 2 + 2].copy_from_slice(&b[2..4]);
            tile[128 + lr * 12..128 + lr * 12 + 12].copy_from_slice(&b[4..16]);
            tile[512 + lr * 128..512 + lr * 128 + 128].copy_from_slice(&b[16..144]);
        }
        QuantFormat::Q5K => {
            // RawQ5K (176B): d[2], dmin[2], scales[12], qh[32], qs[128]
            // Tile128Q5K (5632B): d[32](64), dmin[32](64), scales[32*12](384), qh[32*32](1024), qs[32*128](4096)
            let b = &rptr[kt * 176..(kt + 1) * 176];
            tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]);
            tile[64 + lr * 2..64 + lr * 2 + 2].copy_from_slice(&b[2..4]);
            tile[128 + lr * 12..128 + lr * 12 + 12].copy_from_slice(&b[4..16]);
            tile[512 + lr * 32..512 + lr * 32 + 32].copy_from_slice(&b[16..48]);
            tile[1536 + lr * 128..1536 + lr * 128 + 128].copy_from_slice(&b[48..176]);
        }
        QuantFormat::Q6K => {
            // RawQ6K (210B): ql[128], qh[64], scales[16], d[2]
            // Tile128Q6K (6720B): d[32](64), scales[32*16](512), qh[32*64](2048), ql[32*128](4096)
            let b = &rptr[kt * 210..(kt + 1) * 210];
            tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[208..210]);
            tile[64 + lr * 16..64 + lr * 16 + 16].copy_from_slice(&b[192..208]);
            tile[576 + lr * 64..576 + lr * 64 + 64].copy_from_slice(&b[128..192]);
            tile[2624 + lr * 128..2624 + lr * 128 + 128].copy_from_slice(&b[0..128]);
        }
        QuantFormat::IQ4XS => {
            // RawIQ4XS (136B): d[2], scales_h[2], scales_l[4], qs[128]
            // Tile128IQ4XS (4352B): d[32](64), scales_h[32](64), scales_l[32*4](128), qs[32*128](4096)
            let b = &rptr[kt * 136..(kt + 1) * 136];
            tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]);
            tile[64 + lr * 2..64 + lr * 2 + 2].copy_from_slice(&b[2..4]);
            tile[128 + lr * 4..128 + lr * 4 + 4].copy_from_slice(&b[4..8]);
            tile[256 + lr * 128..256 + lr * 128 + 128].copy_from_slice(&b[8..136]);
        }
        QuantFormat::IQ3S => {
            // RawIQ3S (110B): d[2], qs[64], qh[8], signs[32], scales[4]
            // Tile128IQ3S (3520B): d[32](64), scales[32*4](128), qh[32*8](256), signs[32*32](1024), qs[32*64](2048)
            let b = &rptr[kt * 110..(kt + 1) * 110];
            tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]);
            tile[64 + lr * 4..64 + lr * 4 + 4].copy_from_slice(&b[106..110]);
            tile[192 + lr * 8..192 + lr * 8 + 8].copy_from_slice(&b[66..74]);
            tile[448 + lr * 32..448 + lr * 32 + 32].copy_from_slice(&b[74..106]);
            tile[1472 + lr * 64..1472 + lr * 64 + 64].copy_from_slice(&b[2..66]);
        }
        QuantFormat::IQ3XXS => {
            // RawIQ3XXS (98B): d[2], qs[96]
            // Tile128IQ3XXS (3136B): d[32](64), qs[32*96](3072)
            let b = &rptr[kt * 98..(kt + 1) * 98];
            tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]);
            tile[64 + lr * 96..64 + lr * 96 + 96].copy_from_slice(&b[2..98]);
        }
        QuantFormat::IQ2XXS => {
            // RawIQ2XXS (66B): d[2], qs[64]
            // Tile128IQ2XXS (2112B): d[32](64), qs[32*64](2048)
            let b = &rptr[kt * 66..(kt + 1) * 66];
            tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]);
            tile[64 + lr * 64..64 + lr * 64 + 64].copy_from_slice(&b[2..66]);
        }
        QuantFormat::IQ2XS => {
            // RawIQ2XS (74B): d[2], qs[64], scales[8]
            // Tile128IQ2XS (2368B): d[32](64), scales[32*8](256), qs[32*64](2048)
            let b = &rptr[kt * 74..(kt + 1) * 74];
            tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]);
            tile[64 + lr * 8..64 + lr * 8 + 8].copy_from_slice(&b[66..74]);
            tile[320 + lr * 64..320 + lr * 64 + 64].copy_from_slice(&b[2..66]);
        }
        QuantFormat::IQ2S => {
            // RawIQ2S (82B): d[2], qs[64], qh[8], scales[8]
            // Tile128IQ2S (2624B): d[32](64), scales[32*8](256), qh[32*8](256), qs[32*64](2048)
            let b = &rptr[kt * 82..(kt + 1) * 82];
            tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]);
            tile[64 + lr * 8..64 + lr * 8 + 8].copy_from_slice(&b[74..82]);
            tile[320 + lr * 8..320 + lr * 8 + 8].copy_from_slice(&b[66..74]);
            tile[576 + lr * 64..576 + lr * 64 + 64].copy_from_slice(&b[2..66]);
        }
        QuantFormat::IQ1S => {
            // RawIQ1S (50B): d[2], qs[32], qh[16]
            // Tile128IQ1S (1600B): d[32](64), qh[32*16](512), qs[32*32](1024)
            let b = &rptr[kt * 50..(kt + 1) * 50];
            tile[lr * 2..lr * 2 + 2].copy_from_slice(&b[0..2]);
            tile[64 + lr * 16..64 + lr * 16 + 16].copy_from_slice(&b[34..50]);
            tile[576 + lr * 32..576 + lr * 32 + 32].copy_from_slice(&b[2..34]);
        }
        QuantFormat::IQ1M => {
            // RawIQ1M (56B): qs[32], qh[16], scales[8]
            // Tile128IQ1M (1792B): scales[32*8](256), qh[32*16](512), qs[32*32](1024)
            let b = &rptr[kt * 56..(kt + 1) * 56];
            tile[lr * 8..lr * 8 + 8].copy_from_slice(&b[48..56]);
            tile[256 + lr * 16..256 + lr * 16 + 16].copy_from_slice(&b[32..48]);
            tile[768 + lr * 32..768 + lr * 32 + 32].copy_from_slice(&b[0..32]);
        }
        QuantFormat::Q8_0 => {
            // 4 x RawQ8_0 (34B) -> Tile128Q8_0 (4352B): d[32*4](256), qs[32*128](4096)
            for sub in 0..4 {
                let b = &rptr[(kt * 4 + sub) * 34..(kt * 4 + sub + 1) * 34];
                tile[(lr * 4 + sub) * 2..(lr * 4 + sub) * 2 + 2].copy_from_slice(&b[0..2]);
                tile[256 + lr * 128 + sub * 32..256 + lr * 128 + (sub + 1) * 32]
                    .copy_from_slice(&b[2..34]);
            }
        }
        QuantFormat::IQ4NL => {
            // 4 x RawIQ4NL (18B) -> Tile128IQ4NL (2304B): d[32*4](256), qs[32*64](2048)
            for sub in 0..4 {
                let b = &rptr[(kt * 4 + sub) * 18..(kt * 4 + sub + 1) * 18];
                tile[(lr * 4 + sub) * 2..(lr * 4 + sub) * 2 + 2].copy_from_slice(&b[0..2]);
                tile[256 + lr * 64 + sub * 16..256 + lr * 64 + (sub + 1) * 16]
                    .copy_from_slice(&b[2..18]);
            }
        }
        QuantFormat::MXFP4 => {
            // 4 x RawMxfp4 (17B) -> Tile128Mxfp4 (2176B): e[32*4](128), qs[32*64](2048)
            for sub in 0..4 {
                let b = &rptr[(kt * 4 + sub) * 17..(kt * 4 + sub + 1) * 17];
                tile[lr * 4 + sub] = b[0];
                tile[128 + lr * 64 + sub * 16..128 + lr * 64 + (sub + 1) * 16]
                    .copy_from_slice(&b[1..17]);
            }
        }
        QuantFormat::F32 | QuantFormat::F16 | QuantFormat::BF16 | QuantFormat::FP8E4M3 => {
            unreachable!()
        }
    }
}

/// Exact lossless inverse mapping from `OfloTile128` SoA layout back to canonical raw GGUF
/// blocks (used for bit-exact verification and fallback paths).
pub fn unpack_tile128_to_raw_gguf(
    tile128: &[u8],
    rows: usize,
    cols: usize,
    quant: QuantFormat,
) -> Result<Vec<u8>, BwError> {
    let expected_tile = quant.tile128_matrix_bytes(rows as u64, cols as u64) as usize;
    if tile128.len() < expected_tile {
        return Err(BwError::InvalidShape(format!(
            "tile128 len {} < expected {} for [{rows}, {cols}] {quant:?}",
            tile128.len(),
            expected_tile
        )));
    }
    if !quant.is_quantized() {
        return Ok(tile128[..expected_tile].to_vec());
    }

    let tk = quant.tile128_k() as usize;
    if !cols.is_multiple_of(tk) {
        return Err(BwError::InvalidShape(format!(
            "cols ({cols}) must be a multiple of tile128_k ({tk}) for {quant:?}"
        )));
    }

    let row_tiles = rows.div_ceil(OFLO_TILE_ROWS);
    let k_tiles = cols / tk;
    let tbytes = quant.tile128_bytes() as usize;
    let row_stride = quant.raw_row_bytes(cols as u64) as usize;
    let mut raw = vec![0u8; rows * row_stride];

    for tr in 0..row_tiles {
        for kt in 0..k_tiles {
            let tile_base = (tr * k_tiles + kt) * tbytes;
            let tile = &tile128[tile_base..tile_base + tbytes];

            for lr in 0..OFLO_TILE_ROWS {
                let row = tr * OFLO_TILE_ROWS + lr;
                if row >= rows {
                    break;
                }
                let rptr = &mut raw[row * row_stride..(row + 1) * row_stride];
                unpack_one_row_tile(tile, rptr, kt, lr, quant);
            }
        }
    }

    Ok(raw)
}

#[inline]
fn unpack_one_row_tile(tile: &[u8], rptr: &mut [u8], kt: usize, lr: usize, quant: QuantFormat) {
    match quant {
        QuantFormat::Q4K => {
            let b = &mut rptr[kt * 144..(kt + 1) * 144];
            b[0..2].copy_from_slice(&tile[lr * 2..lr * 2 + 2]);
            b[2..4].copy_from_slice(&tile[64 + lr * 2..64 + lr * 2 + 2]);
            b[4..16].copy_from_slice(&tile[128 + lr * 12..128 + lr * 12 + 12]);
            b[16..144].copy_from_slice(&tile[512 + lr * 128..512 + lr * 128 + 128]);
        }
        QuantFormat::Q5K => {
            let b = &mut rptr[kt * 176..(kt + 1) * 176];
            b[0..2].copy_from_slice(&tile[lr * 2..lr * 2 + 2]);
            b[2..4].copy_from_slice(&tile[64 + lr * 2..64 + lr * 2 + 2]);
            b[4..16].copy_from_slice(&tile[128 + lr * 12..128 + lr * 12 + 12]);
            b[16..48].copy_from_slice(&tile[512 + lr * 32..512 + lr * 32 + 32]);
            b[48..176].copy_from_slice(&tile[1536 + lr * 128..1536 + lr * 128 + 128]);
        }
        QuantFormat::Q6K => {
            let b = &mut rptr[kt * 210..(kt + 1) * 210];
            b[208..210].copy_from_slice(&tile[lr * 2..lr * 2 + 2]);
            b[192..208].copy_from_slice(&tile[64 + lr * 16..64 + lr * 16 + 16]);
            b[128..192].copy_from_slice(&tile[576 + lr * 64..576 + lr * 64 + 64]);
            b[0..128].copy_from_slice(&tile[2624 + lr * 128..2624 + lr * 128 + 128]);
        }
        QuantFormat::IQ4XS => {
            let b = &mut rptr[kt * 136..(kt + 1) * 136];
            b[0..2].copy_from_slice(&tile[lr * 2..lr * 2 + 2]);
            b[2..4].copy_from_slice(&tile[64 + lr * 2..64 + lr * 2 + 2]);
            b[4..8].copy_from_slice(&tile[128 + lr * 4..128 + lr * 4 + 4]);
            b[8..136].copy_from_slice(&tile[256 + lr * 128..256 + lr * 128 + 128]);
        }
        QuantFormat::IQ3S => {
            let b = &mut rptr[kt * 110..(kt + 1) * 110];
            b[0..2].copy_from_slice(&tile[lr * 2..lr * 2 + 2]);
            b[106..110].copy_from_slice(&tile[64 + lr * 4..64 + lr * 4 + 4]);
            b[66..74].copy_from_slice(&tile[192 + lr * 8..192 + lr * 8 + 8]);
            b[74..106].copy_from_slice(&tile[448 + lr * 32..448 + lr * 32 + 32]);
            b[2..66].copy_from_slice(&tile[1472 + lr * 64..1472 + lr * 64 + 64]);
        }
        QuantFormat::IQ3XXS => {
            let b = &mut rptr[kt * 98..(kt + 1) * 98];
            b[0..2].copy_from_slice(&tile[lr * 2..lr * 2 + 2]);
            b[2..98].copy_from_slice(&tile[64 + lr * 96..64 + lr * 96 + 96]);
        }
        QuantFormat::IQ2XXS => {
            let b = &mut rptr[kt * 66..(kt + 1) * 66];
            b[0..2].copy_from_slice(&tile[lr * 2..lr * 2 + 2]);
            b[2..66].copy_from_slice(&tile[64 + lr * 64..64 + lr * 64 + 64]);
        }
        QuantFormat::IQ2XS => {
            let b = &mut rptr[kt * 74..(kt + 1) * 74];
            b[0..2].copy_from_slice(&tile[lr * 2..lr * 2 + 2]);
            b[66..74].copy_from_slice(&tile[64 + lr * 8..64 + lr * 8 + 8]);
            b[2..66].copy_from_slice(&tile[320 + lr * 64..320 + lr * 64 + 64]);
        }
        QuantFormat::IQ2S => {
            let b = &mut rptr[kt * 82..(kt + 1) * 82];
            b[0..2].copy_from_slice(&tile[lr * 2..lr * 2 + 2]);
            b[74..82].copy_from_slice(&tile[64 + lr * 8..64 + lr * 8 + 8]);
            b[66..74].copy_from_slice(&tile[320 + lr * 8..320 + lr * 8 + 8]);
            b[2..66].copy_from_slice(&tile[576 + lr * 64..576 + lr * 64 + 64]);
        }
        QuantFormat::IQ1S => {
            let b = &mut rptr[kt * 50..(kt + 1) * 50];
            b[0..2].copy_from_slice(&tile[lr * 2..lr * 2 + 2]);
            b[34..50].copy_from_slice(&tile[64 + lr * 16..64 + lr * 16 + 16]);
            b[2..34].copy_from_slice(&tile[576 + lr * 32..576 + lr * 32 + 32]);
        }
        QuantFormat::IQ1M => {
            let b = &mut rptr[kt * 56..(kt + 1) * 56];
            b[48..56].copy_from_slice(&tile[lr * 8..lr * 8 + 8]);
            b[32..48].copy_from_slice(&tile[256 + lr * 16..256 + lr * 16 + 16]);
            b[0..32].copy_from_slice(&tile[768 + lr * 32..768 + lr * 32 + 32]);
        }
        QuantFormat::Q8_0 => {
            for sub in 0..4 {
                let b = &mut rptr[(kt * 4 + sub) * 34..(kt * 4 + sub + 1) * 34];
                b[0..2].copy_from_slice(&tile[(lr * 4 + sub) * 2..(lr * 4 + sub) * 2 + 2]);
                b[2..34].copy_from_slice(
                    &tile[256 + lr * 128 + sub * 32..256 + lr * 128 + (sub + 1) * 32],
                );
            }
        }
        QuantFormat::IQ4NL => {
            for sub in 0..4 {
                let b = &mut rptr[(kt * 4 + sub) * 18..(kt * 4 + sub + 1) * 18];
                b[0..2].copy_from_slice(&tile[(lr * 4 + sub) * 2..(lr * 4 + sub) * 2 + 2]);
                b[2..18].copy_from_slice(
                    &tile[256 + lr * 64 + sub * 16..256 + lr * 64 + (sub + 1) * 16],
                );
            }
        }
        QuantFormat::MXFP4 => {
            for sub in 0..4 {
                let b = &mut rptr[(kt * 4 + sub) * 17..(kt * 4 + sub + 1) * 17];
                b[0] = tile[lr * 4 + sub];
                b[1..17].copy_from_slice(
                    &tile[128 + lr * 64 + sub * 16..128 + lr * 64 + (sub + 1) * 16],
                );
            }
        }
        QuantFormat::F32 | QuantFormat::F16 | QuantFormat::BF16 | QuantFormat::FP8E4M3 => {
            unreachable!()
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

/// Packs one MoE expert's `[gate, up, down]` matrices (`gate`: `[ffn_dim, hidden_dim]`,
/// `up`: `[ffn_dim, hidden_dim]`, `down`: `[hidden_dim, ffn_dim]`) into a single contiguous
/// 4 KiB-aligned `OfloTile128` slab (`gate`, `up`, `down` each 64-byte aligned inside).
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
    let gate_t = repack_raw_gguf_to_tile128(gate_raw, ffn_dim, hidden_dim, gate_up_quant)?;
    let up_t = repack_raw_gguf_to_tile128(up_raw, ffn_dim, hidden_dim, gate_up_quant)?;
    let down_t = repack_raw_gguf_to_tile128(down_raw, hidden_dim, ffn_dim, down_quant)?;

    let layout = ExpertSlabLayout::from_part_sizes(
        gate_t.len() as u64,
        up_t.len() as u64,
        down_t.len() as u64,
    );

    let mut slab = vec![0u8; layout.aligned_4k_bytes as usize];
    let g_off = layout.gate_offset as usize;
    let u_off = layout.up_offset as usize;
    let d_off = layout.down_offset as usize;
    slab[g_off..g_off + gate_t.len()].copy_from_slice(&gate_t);
    slab[u_off..u_off + up_t.len()].copy_from_slice(&up_t);
    slab[d_off..d_off + down_t.len()].copy_from_slice(&down_t);

    Ok((slab, layout))
}

#[cfg(test)]
mod tests {
    use super::*;
    use oflo_gguf::quant::{f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3};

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

    #[test]
    fn test_tile128_zero_ulp_identity_all_18_quants() {
        let rows = 64usize;
        let cols = 512usize;

        for (qi, &q) in QuantFormat::ALL.iter().enumerate() {
            let raw = make_valid_raw_matrix(rows, cols, q, 0xCAFE_0000_0000_0001 + qi as u64 * 97);
            let tile128 = repack_raw_gguf_to_tile128(&raw, rows, cols, q)
                .expect("repack_raw_gguf_to_tile128");

            // Prove 0.0% byte bloat on 32-row aligned matrices
            assert_eq!(
                tile128.len(),
                raw.len(),
                "expected 0.0% byte bloat for {q:?}: tile128={} vs raw={}",
                tile128.len(),
                raw.len()
            );

            // Prove exact bit-for-bit reversibility
            let unpacked = unpack_tile128_to_raw_gguf(&tile128, rows, cols, q)
                .expect("unpack_tile128_to_raw_gguf");
            assert_eq!(unpacked, raw, "roundtrip raw bytes mismatch for {q:?}");

            // Prove 0 ULP (exact bit equality + max_abs_diff == 0.0) against oflo-gguf ref_dequant
            let mut ref_fp32 = vec![0.0f32; rows * cols];
            let mut tile_fp32 = vec![0.0f32; rows * cols];
            dequant_matrix_raw_gguf(&raw, rows, cols, q, &mut ref_fp32).expect("ref dequant");
            dequant_tile128_matrix(&tile128, rows, cols, q, &mut tile_fp32)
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
        assert_eq!(layout.gate_offset % 64, 0);
        assert_eq!(layout.up_offset % 64, 0);
        assert_eq!(layout.down_offset % 64, 0);
        // Verify exact unpacked match for down projection from inside slab
        let down_slice = &slab[layout.down_offset as usize..layout.down_offset as usize + down_raw.len()];
        let down_back = unpack_tile128_to_raw_gguf(down_slice, hidden_dim, ffn_dim, QuantFormat::IQ4XS)
            .expect("unpack down");
        assert_eq!(down_back, down_raw);
    }
}
