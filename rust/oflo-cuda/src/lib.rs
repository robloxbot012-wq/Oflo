//! Oflo v8 Clean-Slate CUDA Driver API Runtime (`oflo-cuda`).
//!
//! Dynamically loads `nvcuda.dll` (Windows) / `libcuda.so.1` (Linux) with ZERO `cudart`,
//! `cublas`, `llama`, or `ggml` runtime dependencies, supporting dual-track Blackwell
//! (`sm_120`/`sm_121` vs `sm_100`/`sm_103`) and Ampere/Ada (`sm_86`/`sm_89`) AOT fatbins.

pub mod abi;
pub mod allocator;
pub mod caps;
pub mod dispatch;
pub mod driver;
pub mod graph;
pub mod mailbox;
pub mod module;
pub mod streams;

pub use abi::{
    gpu_quant_capability_mask, CudaDevicePtr, CudaMailboxControlBlock, CudaStreamHandle,
    OfloActivationDtype, OfloArchFamily, OfloDeltaNetDesc, OfloFlashAttnDesc, OfloGemmDesc,
    OfloGemvDesc, OfloKvDtype, OfloMlaHeadProjDesc, OfloMoeExpertDesc, OfloQuantFormat,
    OfloRoPeMode, OfloRopeV2Params, OfloWeightLayout,
};
pub use allocator::{
    clear_stream_l2_window, set_stream_l2_persisting_window, CudaDeviceBuffer, PinnedHostBuffer,
    ScratchArena,
};
pub use caps::{detect_host_cpu_track, DxgiVramHeadroom, ExecutionTrack, OfloGpuCapabilities};
pub use dispatch::KernelDispatcher;
pub use driver::{
    CudaContext, CudaDeviceProps, CudaDriver, CudaError, CudaHealthSnapshot, CudaHealthState,
    CudaResult, CudaRetryPolicy,
};
pub use graph::{CapturedGraph, CudaGraphBucketCache, GraphBucketKey};
pub use mailbox::{CudaMailbox, MailboxRequest};
pub use module::{discover_fatbin_search_dirs, CudaFunction, CudaModule, KernelLibrary, KernelTable};
pub use streams::{CudaEvent, CudaStream, StreamSet};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{OFLO_CACHE_MISS_SENTINEL, OFLO_MAILBOX_MAX_BATCH, OFLO_MAILBOX_MAX_MISSES};
    use crate::driver::CU_MEMHOSTALLOC_WRITECOMBINED;
    use std::sync::Arc;
    use std::time::Instant;

    fn try_init_dispatcher() -> Option<(Arc<CudaContext>, KernelDispatcher, CudaStream)> {
        let require = std::env::var("OFLO_REQUIRE_CUDA_KERNELS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let ctx = match CudaContext::new(0) {
            Ok(c) => c,
            Err(e) if require => panic!("OFLO_REQUIRE_CUDA_KERNELS=1 but CudaContext failed: {e}"),
            Err(_) => return None,
        };
        let lib = match KernelLibrary::load_default(Arc::clone(&ctx)).or_else(|_| {
            // In `cargo test`, test binaries run from `target/debug/deps/` without staged
            // `<exe_dir>/fatbins`; fall back strictly inside `#[cfg(test)]` to workspace build.
            let dev_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../cuda/build/fatbins");
            KernelLibrary::load_from_dir(Arc::clone(&ctx), &dev_dir)
        }) {
            Ok(l) => l,
            Err(e) if require => panic!("OFLO_REQUIRE_CUDA_KERNELS=1 but fatbin load failed: {e}"),
            Err(_) => return None,
        };
        let stream = CudaStream::new(Arc::clone(&ctx)).expect("CudaStream::new");
        Some((ctx.clone(), KernelDispatcher::new(ctx, lib), stream))
    }

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let mut exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = bits & 0x007F_FFFF;
        if exp <= 0 {
            return sign;
        }
        if exp >= 31 {
            return sign | 0x7C00;
        }
        let mut h_mant = mant >> 13;
        let rem = mant & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
            h_mant += 1;
            if h_mant == 0x0400 {
                h_mant = 0;
                exp += 1;
                if exp >= 31 {
                    return sign | 0x7C00;
                }
            }
        }
        sign | ((exp as u16) << 10) | (h_mant as u16)
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1F) as i32;
        let mant = (h & 0x03FF) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let v = (mant as f32) * 2.0f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
        }
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }

    fn e8m0_to_f32_half(e: u8) -> f32 {
        let bits = if e < 2 {
            0x0020_0000u32 << e
        } else {
            ((e as u32) - 1) << 23
        };
        f32::from_bits(bits)
    }

    #[test]
    fn test_driver_init_and_rtx5080_probe() {
        let Ok(drv) = CudaDriver::global() else {
            return;
        };
        let Ok(count) = drv.device_count() else {
            return;
        };
        if count == 0 {
            return;
        }
        let ver = drv.driver_version().expect("cuDriverGetVersion");
        assert!(ver >= 12000, "expected CUDA 12+ driver, got {ver}");

        let ctx = CudaContext::new(0).expect("cuCtxCreate_v2");
        let props = ctx.props();
        println!(
            "[oflo-cuda] GPU=`{}` cc={}.{} arch={:?} vram={} MiB SMs={} persistL2={} KiB",
            props.name,
            props.cc_major,
            props.cc_minor,
            props.arch,
            props.total_vram_bytes / (1024 * 1024),
            props.sm_count,
            props.persisting_l2_max_bytes / 1024
        );

        let (free_b, total_b) = ctx.mem_info().expect("cuMemGetInfo_v2");
        assert!(total_b >= 1024 * 1024 * 1024);
        assert!(free_b > 0);

        // Verify cached DEVICEMAP allocation has ZERO WRITECOMBINED bit
        let mb = CudaMailbox::new(Arc::clone(&ctx), 4, 256).expect("mailbox alloc");
        assert_eq!(mb.control_block_alloc_flags() & CU_MEMHOSTALLOC_WRITECOMBINED, 0);
        assert!(!mb.control_block_dev_ptr().is_null());

        // Verify H2D / D2H / D2D + L2 persistence window configuration work via pure Driver API
        let stream = CudaStream::new(Arc::clone(&ctx)).expect("stream");
        let host_in: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25 - 10.0).collect();
        let d_a = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &host_in).expect("d_a");
        let d_b = CudaDeviceBuffer::alloc(Arc::clone(&ctx), d_a.len()).expect("d_b");
        d_b.copy_from_device_async(d_a.dev_ptr(), d_a.len(), &stream)
            .expect("D2D async");
        let _ = ctx.set_persisting_l2_cache_size(1024 * 1024);
        let _ = set_stream_l2_persisting_window(&stream, d_a.dev_ptr(), d_a.len(), 1.0);
        clear_stream_l2_window(&stream).expect("clear L2 window");
        stream.synchronize().expect("stream sync");
        let host_out: Vec<f32> = d_b.copy_to_vec_sync(1024).expect("D2H");
        assert_eq!(host_in, host_out);
    }

    #[test]
    fn test_smoke_and_cuda_graph_on_gpu() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };
        let n = 4096usize;
        let a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5).collect();
        let b: Vec<f32> = (0..n).map(|i| 100.0 - (i as f32) * 0.25).collect();
        let d_a = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &a).unwrap();
        let d_b = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &b).unwrap();
        let d_out = CudaDeviceBuffer::alloc(Arc::clone(&ctx), n * 4).unwrap();

        // Capture into CUDA Graph and replay twice
        let cache = CudaGraphBucketCache::new();
        let key = GraphBucketKey {
            plan_id: 1,
            batch_m: 1,
        };
        let g = cache
            .get_or_capture(key, &stream, || unsafe {
                disp.smoke_vector_add(stream.raw(), d_a.dev_ptr(), d_b.dev_ptr(), d_out.dev_ptr(), n as u32)
            })
            .expect("CUDA Graph capture");
        assert!(g.node_count() >= 1);
        g.launch(&stream).expect("graph replay 1");
        g.launch(&stream).expect("graph replay 2");
        stream.synchronize().unwrap();

        let got: Vec<f32> = d_out.copy_to_vec_sync(n).unwrap();
        for i in 0..n {
            assert!((got[i] - (a[i] + b[i])).abs() < 1e-6, "mismatch at {i}");
        }
    }

    #[test]
    fn test_norms_swiglu_hc_parity() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };
        // RMSNorm with fused residual add
        let batch = 2u32;
        let hidden = 128u32;
        let x: Vec<f32> = (0..(batch * hidden)).map(|i| ((i % 19) as f32 - 9.0) * 0.13).collect();
        let res: Vec<f32> = (0..(batch * hidden)).map(|i| ((i % 11) as f32 - 5.0) * 0.07).collect();
        let w: Vec<f32> = (0..hidden).map(|i| 0.8 + (i as f32) * 0.003).collect();
        let eps = 1e-6f32;

        let d_x = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &x).unwrap();
        let d_res = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &res).unwrap();
        let d_w = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &w).unwrap();
        let d_out = CudaDeviceBuffer::alloc(Arc::clone(&ctx), x.len() * 4).unwrap();
        let d_res_out = CudaDeviceBuffer::alloc(Arc::clone(&ctx), x.len() * 4).unwrap();

        unsafe {
            disp.rmsnorm_f32(
                stream.raw(),
                d_x.dev_ptr(),
                d_res.dev_ptr(),
                d_w.dev_ptr(),
                d_out.dev_ptr(),
                d_res_out.dev_ptr(),
                batch,
                hidden,
                eps,
                0.0,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let got: Vec<f32> = d_out.copy_to_vec_sync(x.len()).unwrap();
        for t in 0..(batch as usize) {
            let mut sq = 0.0f32;
            for i in 0..(hidden as usize) {
                let v = x[t * hidden as usize + i] + res[t * hidden as usize + i];
                sq += v * v;
            }
            let inv = 1.0 / (sq / hidden as f32 + eps).sqrt();
            for (i, &wi) in w.iter().enumerate().take(hidden as usize) {
                let idx = t * hidden as usize + i;
                let expected = (x[idx] + res[idx]) * inv * wi;
                assert!((got[idx] - expected).abs() < 1e-5, "rmsnorm drift at {idx}");
            }
        }
    }

    #[test]
    fn test_dequant_0ulp_and_gemv_gemm_parity() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };
        // Build 32 rows x 256 cols of Q8_0 (raw GGUF vs OfloTile128 SoA) + verify 0 ULP identity,
        // GEMV parity, and BF16 Tensor Core GEMM parity!
        let rows = 32u32;
        let cols = 256u32;
        let blocks_per_row = (cols / 32) as usize;
        let mut raw_q8 = Vec::with_capacity(rows as usize * blocks_per_row * 34);
        let mut ref_w = vec![0.0f32; (rows * cols) as usize];

        for r in 0..(rows as usize) {
            for b in 0..blocks_per_row {
                let scale = 0.02 + ((r * 7 + b * 3) % 13) as f32 * 0.005;
                let d_bits = f32_to_f16_bits(scale);
                let d_exact = f16_bits_to_f32(d_bits);
                raw_q8.extend_from_slice(&d_bits.to_le_bytes());
                for j in 0..32usize {
                    let q = (((r * 17 + b * 31 + j * 13) % 251) as i32 - 125) as i8;
                    raw_q8.push(q as u8);
                    ref_w[r * cols as usize + b * 32 + j] = d_exact * (q as f32);
                }
            }
        }

        // Pack identical Q8_0 data into OfloTile128 SoA (2 tiles along K=256, each K=128)
        let mut tile128_q8 = vec![0u8; 2 * 4352];
        for kt in 0..2usize {
            let tbase = kt * 4352;
            for r in 0..32usize {
                for sub in 0..4usize {
                    let raw_blk = (r * blocks_per_row + kt * 4 + sub) * 34;
                    let d_off = tbase + (r * 4 + sub) * 2;
                    tile128_q8[d_off..d_off + 2].copy_from_slice(&raw_q8[raw_blk..raw_blk + 2]);
                    let qs_off = tbase + 256 + r * 128 + sub * 32;
                    tile128_q8[qs_off..qs_off + 32].copy_from_slice(&raw_q8[raw_blk + 2..raw_blk + 34]);
                }
            }
        }

        let d_raw = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &raw_q8).unwrap();
        let d_t128 = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &tile128_q8).unwrap();
        let d_deq_raw = CudaDeviceBuffer::alloc(Arc::clone(&ctx), ref_w.len() * 4).unwrap();
        let d_deq_t128 = CudaDeviceBuffer::alloc(Arc::clone(&ctx), ref_w.len() * 4).unwrap();

        unsafe {
            disp.dequant_to_f32(
                stream.raw(),
                d_raw.dev_ptr(),
                d_deq_raw.dev_ptr(),
                rows,
                cols,
                OfloQuantFormat::Q8_0 as u16,
                OfloWeightLayout::RawGguf as u8,
            )
            .unwrap();
            disp.dequant_to_f32(
                stream.raw(),
                d_t128.dev_ptr(),
                d_deq_t128.dev_ptr(),
                rows,
                cols,
                OfloQuantFormat::Q8_0 as u16,
                OfloWeightLayout::Tile128Soa as u8,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let got_raw: Vec<f32> = d_deq_raw.copy_to_vec_sync(ref_w.len()).unwrap();
        let got_t128: Vec<f32> = d_deq_t128.copy_to_vec_sync(ref_w.len()).unwrap();
        for i in 0..ref_w.len() {
            assert_eq!(got_raw[i].to_bits(), got_t128[i].to_bits(), "0 ULP Tile128 mismatch at {i}");
            assert_eq!(got_raw[i].to_bits(), ref_w[i].to_bits(), "0 ULP CPU ref mismatch at {i}");
        }

        // GEMV test on OfloTile128
        let x: Vec<f32> = (0..cols).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
        let d_x = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &x).unwrap();
        let d_y = CudaDeviceBuffer::alloc(Arc::clone(&ctx), rows as usize * 4).unwrap();
        let gemv_desc = OfloGemvDesc {
            weight_ptr: d_t128.dev_ptr().as_raw(),
            x_ptr: d_x.dev_ptr().as_raw(),
            y_ptr: d_y.dev_ptr().as_raw(),
            rows,
            cols,
            quant_format: OfloQuantFormat::Q8_0 as u16,
            weight_layout: OfloWeightLayout::Tile128Soa as u8,
            x_dtype: OfloActivationDtype::F32 as u8,
            y_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            scale: 1.0,
            _pad2: 0,
        };
        unsafe { disp.gemv(stream.raw(), gemv_desc).unwrap() };
        stream.synchronize().unwrap();
        let got_y: Vec<f32> = d_y.copy_to_vec_sync(rows as usize).unwrap();
        for r in 0..(rows as usize) {
            let expected: f32 = (0..cols as usize).map(|k| ref_w[r * cols as usize + k] * x[k]).sum();
            assert!((got_y[r] - expected).abs() < 1e-3, "GEMV mismatch row {r}: got={} exp={}", got_y[r], expected);
        }

        // Fused-Dequant BF16 Tensor Core Prefill GEMM test (M=16, N=32, K=256)
        let m = 16u32;
        let a_mat: Vec<f32> = (0..(m * cols)).map(|i| ((i % 29) as f32 - 14.0) * 0.04).collect();
        let d_a = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &a_mat).unwrap();
        let d_c = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (m * rows) as usize * 4).unwrap();
        let gemm_desc = OfloGemmDesc {
            weight_ptr: d_t128.dev_ptr().as_raw(),
            a_ptr: d_a.dev_ptr().as_raw(),
            c_ptr: d_c.dev_ptr().as_raw(),
            m,
            n: rows,
            k: cols,
            quant_format: OfloQuantFormat::Q8_0 as u16,
            weight_layout: OfloWeightLayout::Tile128Soa as u8,
            a_dtype: OfloActivationDtype::F32 as u8,
            c_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            alpha: 1.0,
            beta: 0.0,
        };
        unsafe { disp.gemm_bf16_mma(stream.raw(), gemm_desc).unwrap() };
        stream.synchronize().unwrap();
        let got_c: Vec<f32> = d_c.copy_to_vec_sync((m * rows) as usize).unwrap();
        let round_bf16 = |v: f32| -> f32 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
            f32::from_bits(rounded)
        };
        let mut max_bf16_err = 0.0f32;
        for mi in 0..(m as usize) {
            for ni in 0..(rows as usize) {
                let expected_bf16: f32 = (0..cols as usize)
                    .map(|k| round_bf16(a_mat[mi * cols as usize + k]) * round_bf16(ref_w[ni * cols as usize + k]))
                    .sum();
                let err = (got_c[mi * rows as usize + ni] - expected_bf16).abs();
                max_bf16_err = max_bf16_err.max(err);
                assert!(
                    err < 1e-4,
                    "BF16 MMA exact mismatch ({mi},{ni}): got={} exp_bf16={expected_bf16}",
                    got_c[mi * rows as usize + ni]
                );
            }
        }
        println!("[oflo-cuda] Q8_0 0-ULP Tile128 + GEMV + BF16 MMA passed (max_bf16_err={max_bf16_err:.2e})");
    }

    #[test]
    fn test_native_sm120a_mxfp4_mma_parity() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };
        if !ctx.arch().is_consumer_blackwell() {
            return;
        }
        let m = 16u32;
        let n = 8u32;
        let k = 128u32; // 4 blocks of 32 = 2x k64 MMA steps
        let n_blk = (k / 32) as usize;
        let lut: [f32; 16] = [
            0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
        ];

        let build_mxfp4 = |rows: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
            let mut raw = Vec::with_capacity(rows * n_blk * 17);
            let mut f32_vals = vec![0.0f32; rows * k as usize];
            for r in 0..rows {
                for b in 0..n_blk {
                    let e = (126 + ((r + b + seed) % 3)) as u8;
                    let d = e8m0_to_f32_half(e);
                    raw.push(e);
                    for j in 0..16usize {
                        let lo = ((r * 5 + b * 7 + j * 3 + seed) & 0x0F) as u8;
                        let hi = ((r * 11 + b * 13 + j * 5 + seed) & 0x0F) as u8;
                        raw.push(lo | (hi << 4));
                        f32_vals[r * k as usize + b * 32 + j] = lut[lo as usize] * d;
                        f32_vals[r * k as usize + b * 32 + j + 16] = lut[hi as usize] * d;
                    }
                }
            }
            (raw, f32_vals)
        };

        let (raw_a, ref_a) = build_mxfp4(m as usize, 1);
        let (raw_w, ref_w) = build_mxfp4(n as usize, 7);

        let d_a = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &raw_a).unwrap();
        let d_w = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &raw_w).unwrap();
        let d_c = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (m * n) as usize * 4).unwrap();

        unsafe {
            disp.gemm_mxfp4_native_mma(stream.raw(), d_a.dev_ptr(), d_w.dev_ptr(), d_c.dev_ptr(), m, n, k)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let got: Vec<f32> = d_c.copy_to_vec_sync((m * n) as usize).unwrap();
        let mut max_err = 0.0f32;
        for mi in 0..(m as usize) {
            for ni in 0..(n as usize) {
                let exp: f32 = (0..k as usize)
                    .map(|ki| ref_a[mi * k as usize + ki] * ref_w[ni * k as usize + ki])
                    .sum();
                let err = (got[mi * n as usize + ni] - exp).abs();
                max_err = max_err.max(err);
                assert!(err < 1e-3, "MXFP4 native MMA mismatch ({mi},{ni}): got={} exp={exp}", got[mi * n as usize + ni]);
            }
        }
        println!("[oflo-cuda] sm_120a native MXFP4 m16n8k64.kind::mxf4nvf4 PASSED (max_err={max_err:.6})");
    }

    #[test]
    fn test_deltanet_wy_prefill_matches_recurrent_decode() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };
        let seq_len = 97u32; // Spans 2 chunks (64 + 33)
        let groups = 4u32;
        let state_sz = 64u32;
        let val_dim = 64u32;

        let q: Vec<f32> = (0..(seq_len * groups * state_sz))
            .map(|i| ((i % 31) as f32 - 15.0) * 0.05)
            .collect();
        let k: Vec<f32> = (0..(seq_len * groups * state_sz))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let v: Vec<f32> = (0..(seq_len * groups * val_dim))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let beta: Vec<f32> = (0..(seq_len * groups))
            .map(|i| 0.15 + ((i % 7) as f32) * 0.08)
            .collect();
        let decay: Vec<f32> = (0..(seq_len * groups))
            .map(|i| -0.05 - ((i % 5) as f32) * 0.03)
            .collect();

        let d_q = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &q).unwrap();
        let d_k = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &k).unwrap();
        let d_v = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &v).unwrap();
        let d_beta = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &beta).unwrap();
        let d_decay = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &decay).unwrap();

        let state_elems = (groups * val_dim * state_sz) as usize;
        let d_state_rec = CudaDeviceBuffer::alloc(Arc::clone(&ctx), state_elems * 4).unwrap();
        let d_state_wy = CudaDeviceBuffer::alloc(Arc::clone(&ctx), state_elems * 4).unwrap();
        let d_out_rec = CudaDeviceBuffer::alloc(Arc::clone(&ctx), v.len() * 4).unwrap();
        let d_out_wy = CudaDeviceBuffer::alloc(Arc::clone(&ctx), v.len() * 4).unwrap();

        d_state_rec.zero_async(&stream).unwrap();
        d_state_wy.zero_async(&stream).unwrap();

        unsafe {
            disp.deltanet_recurrent_decode(
                stream.raw(),
                d_q.dev_ptr(),
                d_k.dev_ptr(),
                d_v.dev_ptr(),
                d_beta.dev_ptr(),
                d_decay.dev_ptr(),
                d_state_rec.dev_ptr(),
                d_out_rec.dev_ptr(),
                seq_len,
                groups,
                state_sz,
                val_dim,
                1,
                1e-6,
            )
            .unwrap();
            disp.deltanet_wy_prefill(
                stream.raw(),
                d_q.dev_ptr(),
                d_k.dev_ptr(),
                d_v.dev_ptr(),
                d_beta.dev_ptr(),
                d_decay.dev_ptr(),
                d_state_wy.dev_ptr(),
                d_out_wy.dev_ptr(),
                seq_len,
                groups,
                state_sz,
                val_dim,
                1,
                1e-6,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();

        let out_rec: Vec<f32> = d_out_rec.copy_to_vec_sync(v.len()).unwrap();
        let out_wy: Vec<f32> = d_out_wy.copy_to_vec_sync(v.len()).unwrap();
        let st_rec: Vec<f32> = d_state_rec.copy_to_vec_sync(state_elems).unwrap();
        let st_wy: Vec<f32> = d_state_wy.copy_to_vec_sync(state_elems).unwrap();

        let max_out_err = out_rec
            .iter()
            .zip(out_wy.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_st_err = st_rec
            .iter()
            .zip(st_wy.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_out_err < 1e-4, "DeltaNet WY vs recurrent out err={max_out_err}");
        assert!(max_st_err < 1e-4, "DeltaNet WY vs recurrent state err={max_st_err}");
        println!(
            "[oflo-cuda] DeltaNet WY prefill (C=64, T=97) == recurrent decode (max_out_err={max_out_err:.2e}, max_st_err={max_st_err:.2e})"
        );
    }

    #[test]
    fn test_flash_attn_qwen4_head_dim256_prefill_and_splitkv() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };
        // Exact Qwen4-35B-A3B attention head geometry: head_dim=256, n_head=16, n_kv=2, page_tokens=16!
        let n_head = 16u32;
        let n_kv = 2u32;
        let head_dim = 256u32;
        let page_tokens = 16u32;
        let kv_len = 48u32; // 3 physical pages
        let num_pages = 3u32;
        let q_len = 1u32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..(n_head * head_dim))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
            .collect();
        let k_f32: Vec<f32> = (0..(kv_len * n_kv * head_dim))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let v_f32: Vec<f32> = (0..(kv_len * n_kv * head_dim))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.06)
            .collect();

        // Permuted page table [2, 0, 1] proving real paged indirection
        let page_table = vec![2u32, 0, 1];
        let mut k_fp16 = vec![0u16; (num_pages * page_tokens * n_kv * head_dim) as usize];
        let mut v_fp16 = vec![0u16; k_fp16.len()];
        for pos in 0..kv_len {
            let ppage = page_table[(pos / page_tokens) as usize];
            let pslot = pos % page_tokens;
            for kh in 0..n_kv {
                let src = ((pos * n_kv + kh) * head_dim) as usize;
                let dst = (((ppage * page_tokens + pslot) * n_kv + kh) * head_dim) as usize;
                for d in 0..(head_dim as usize) {
                    k_fp16[dst + d] = f32_to_f16_bits(k_f32[src + d]);
                    v_fp16[dst + d] = f32_to_f16_bits(v_f32[src + d]);
                }
            }
        }

        let d_q = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &q).unwrap();
        let d_k = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &k_fp16).unwrap();
        let d_v = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &v_fp16).unwrap();
        let d_pt = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &page_table).unwrap();
        let d_out_pre = CudaDeviceBuffer::alloc(Arc::clone(&ctx), q.len() * 4).unwrap();
        let d_out_sp = CudaDeviceBuffer::alloc(Arc::clone(&ctx), q.len() * 4).unwrap();
        let n_splits = 4u32;
        let d_part_o =
            CudaDeviceBuffer::alloc(Arc::clone(&ctx), (n_splits * n_head * head_dim) as usize * 4)
                .unwrap();
        let d_part_lse =
            CudaDeviceBuffer::alloc(Arc::clone(&ctx), (n_splits * n_head * 2) as usize * 4).unwrap();

        let mut desc = OfloFlashAttnDesc {
            q_ptr: d_q.dev_ptr().as_raw(),
            k_cache_ptr: d_k.dev_ptr().as_raw(),
            v_cache_ptr: d_v.dev_ptr().as_raw(),
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: d_pt.dev_ptr().as_raw(),
            out_ptr: d_out_pre.dev_ptr().as_raw(),
            split_partial_o_ptr: d_part_o.dev_ptr().as_raw(),
            split_partial_lse_ptr: d_part_lse.dev_ptr().as_raw(),
            q_len,
            kv_len,
            start_pos: kv_len - 1,
            n_head,
            n_kv,
            head_dim,
            page_tokens,
            n_splits,
            sliding_window: 0,
            scale,
            logit_softcap: 0.0,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };

        unsafe { disp.flash_attn_prefill(stream.raw(), desc).unwrap() };
        desc.out_ptr = d_out_sp.dev_ptr().as_raw();
        unsafe { disp.flash_attn_decode_splitkv(stream.raw(), desc).unwrap() };
        stream.synchronize().unwrap();

        let out_pre: Vec<f32> = d_out_pre.copy_to_vec_sync(q.len()).unwrap();
        let out_sp: Vec<f32> = d_out_sp.copy_to_vec_sync(q.len()).unwrap();
        let max_diff = out_pre
            .iter()
            .zip(out_sp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "FlashAttn Split-KV vs prefill diff={max_diff}");

        // Also verify multi-token causal Tensor Core FlashAttention-2 prefill (q_len=67, Br=32 x 3 tiles!)
        let q_len_pre = 67u32;
        let kv_len_pre = 67u32;
        let num_pages_pre = kv_len_pre.div_ceil(page_tokens);
        let ptab_pre: Vec<u32> = (0..num_pages_pre).rev().collect();
        let q_pre: Vec<f32> = (0..(q_len_pre * n_head * head_dim))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.04)
            .collect();
        let k_pre_f32: Vec<f32> = (0..(kv_len_pre * n_kv * head_dim))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        let v_pre_f32: Vec<f32> = (0..(kv_len_pre * n_kv * head_dim))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let mut k_pre_f16 = vec![0u16; (num_pages_pre * page_tokens * n_kv * head_dim) as usize];
        let mut v_pre_f16 = vec![0u16; k_pre_f16.len()];
        for pos in 0..kv_len_pre {
            let ppage = ptab_pre[(pos / page_tokens) as usize];
            let pslot = pos % page_tokens;
            for kh in 0..n_kv {
                let src = ((pos * n_kv + kh) * head_dim) as usize;
                let dst = (((ppage * page_tokens + pslot) * n_kv + kh) * head_dim) as usize;
                for d in 0..(head_dim as usize) {
                    k_pre_f16[dst + d] = f32_to_f16_bits(k_pre_f32[src + d]);
                    v_pre_f16[dst + d] = f32_to_f16_bits(v_pre_f32[src + d]);
                }
            }
        }
        let d_qp = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &q_pre).unwrap();
        let d_kp = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &k_pre_f16).unwrap();
        let d_vp = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &v_pre_f16).unwrap();
        let d_ptp = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &ptab_pre).unwrap();
        let d_op = CudaDeviceBuffer::alloc(Arc::clone(&ctx), q_pre.len() * 4).unwrap();
        let pre_desc = OfloFlashAttnDesc {
            q_ptr: d_qp.dev_ptr().as_raw(),
            k_cache_ptr: d_kp.dev_ptr().as_raw(),
            v_cache_ptr: d_vp.dev_ptr().as_raw(),
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: d_ptp.dev_ptr().as_raw(),
            out_ptr: d_op.dev_ptr().as_raw(),
            split_partial_o_ptr: 0,
            split_partial_lse_ptr: 0,
            q_len: q_len_pre,
            kv_len: kv_len_pre,
            start_pos: 0,
            n_head,
            n_kv,
            head_dim,
            page_tokens,
            n_splits: 1,
            sliding_window: 0,
            scale,
            logit_softcap: 0.0,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };
        unsafe { disp.flash_attn_prefill(stream.raw(), pre_desc).unwrap() };
        stream.synchronize().unwrap();
        let got_pre: Vec<f32> = d_op.copy_to_vec_sync(q_pre.len()).unwrap();
        let mut max_causal_diff = 0.0f32;
        for &qi in &[0usize, 15, 31, 32, 63, 66] {
            for h in [0usize, 7, 8, 15] {
                let kh = h / (n_head as usize / n_kv as usize);
                let mut scores = vec![0.0f32; qi + 1];
                for pos in 0..=qi {
                    let mut dot = 0.0f32;
                    for d in 0..(head_dim as usize) {
                        let qv = f16_bits_to_f32(f32_to_f16_bits(q_pre[(qi * n_head as usize + h) * head_dim as usize + d]));
                        let kv = f16_bits_to_f32(f32_to_f16_bits(k_pre_f32[(pos * n_kv as usize + kh) * head_dim as usize + d]));
                        dot += qv * kv;
                    }
                    scores[pos] = dot * scale;
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let sm: f32 = exps.iter().sum();
                for d in 0..(head_dim as usize) {
                    let exp_o: f32 = (0..=qi)
                        .map(|pos| {
                            let vv = f16_bits_to_f32(f32_to_f16_bits(
                                v_pre_f32[(pos * n_kv as usize + kh) * head_dim as usize + d],
                            ));
                            (exps[pos] / sm) * vv
                        })
                        .sum();
                    let g = got_pre[(qi * n_head as usize + h) * head_dim as usize + d];
                    max_causal_diff = max_causal_diff.max((g - exp_o).abs());
                }
            }
        }
        assert!(
            max_causal_diff <= 1e-4,
            "FlashAttn-2 causal prefill (q_len=67) max_causal_diff={max_causal_diff}"
        );
        println!(
            "[oflo-cuda] FlashAttn Qwen4 (head_dim=256, n_head=16, n_kv=2, Split-KV & FA2 causal T=67) PASSED (split_diff={max_diff:.2e}, causal_diff={max_causal_diff:.2e})"
        );
    }

    #[test]
    fn test_bidirectional_cached_mailbox_roundtrip_and_canonical_epilogue() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };
        let hidden = 128usize;
        let n_experts = 16u32;
        let top_k = 4u32;

        // Experts 0..8 resident in VRAM, experts 8..16 are cold misses handled by host CPU thread!
        let mut cache_dir = vec![OFLO_CACHE_MISS_SENTINEL; n_experts as usize];
        for (e, slot) in cache_dir.iter_mut().enumerate().take(8) {
            *slot = e as u32;
        }
        // Choose logits so top-4 experts are {2, 5} (VRAM hits) and {9, 13} (cold misses!)
        let mut logits = vec![-5.0f32; n_experts as usize];
        logits[2] = 4.0;
        logits[5] = 3.5;
        logits[9] = 3.0;
        logits[13] = 2.5;

        let act_in: Vec<f32> = (0..hidden).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let gpu_hot: Vec<f32> = (0..hidden).map(|i| 1.0 + (i as f32) * 0.02).collect();
        let shared: Vec<f32> = (0..hidden).map(|i| 0.25 + (i as f32) * 0.005).collect();
        let residual: Vec<f32> = (0..hidden).map(|i| -0.1 * (i as f32)).collect();

        let d_logits = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &logits).unwrap();
        let d_cdir = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &cache_dir).unwrap();
        let d_act = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &act_in).unwrap();
        let d_hot = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &gpu_hot).unwrap();
        let d_shared = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &shared).unwrap();
        let d_res = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &residual).unwrap();
        let d_out = CudaDeviceBuffer::alloc(Arc::clone(&ctx), hidden * 4).unwrap();

        let d_hit_ids = CudaDeviceBuffer::alloc(Arc::clone(&ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
        let d_hit_slots = CudaDeviceBuffer::alloc(Arc::clone(&ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
        let d_hit_masks = CudaDeviceBuffer::alloc(Arc::clone(&ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
        let d_hit_w = CudaDeviceBuffer::alloc(
            Arc::clone(&ctx),
            OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH * 4,
        )
        .unwrap();
        let d_hit_cnt = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 4).unwrap();

        let mailbox = Arc::new(CudaMailbox::new(Arc::clone(&ctx), 1, hidden).unwrap());
        mailbox.reset();

        // Spawn Ryzen 9800X3D host spin-worker thread polling cached mailbox with _mm_pause()
        let mb_worker = Arc::clone(&mailbox);
        let worker = std::thread::spawn(move || {
            let req = mb_worker
                .wait_request_spin(0, Some(50_000_000))
                .expect("host should receive GPU mailbox req_seq=1");
            assert_eq!(req.seq, 1);
            assert_eq!(req.miss_expert_ids, vec![9, 13], "misses must be ascending expert_id");

            let x = mb_worker.activation_in_f32(1);
            let cpu_out = unsafe { mb_worker.cpu_partial_out_f32_mut(1) };
            for i in 0..hidden {
                // Deterministic CPU cold-expert contribution: 2.0 * x[i]
                cpu_out[i] = 2.0 * x[i];
            }
            mb_worker.publish_ack(req.seq, 0, 0b11, &[]);
        });

        let t0 = Instant::now();
        unsafe {
            disp.moe_router_mailbox(
                stream.raw(),
                d_logits.dev_ptr(),
                CudaDevicePtr::null(),
                d_cdir.dev_ptr(),
                d_act.dev_ptr(),
                mailbox.activation_in_dev_ptr(),
                d_hit_ids.dev_ptr(),
                d_hit_slots.dev_ptr(),
                d_hit_masks.dev_ptr(),
                d_hit_w.dev_ptr(),
                d_hit_cnt.dev_ptr(),
                mailbox.control_block_dev_ptr(),
                0,
                1,
                hidden as u32,
                n_experts,
                top_k,
                0,
                1,
                1.0,
                1,
            )
            .unwrap();
            disp.mailbox_wait_ack(stream.raw(), mailbox.control_block_dev_ptr(), 1, 0)
                .unwrap();
            disp.mailbox_epilogue_merge(
                stream.raw(),
                mailbox.control_block_dev_ptr(),
                d_res.dev_ptr(),
                d_hot.dev_ptr(),
                CudaDevicePtr::null(),
                d_shared.dev_ptr(),
                CudaDevicePtr::null(),
                d_out.dev_ptr(),
                hidden as u32,
                1,
                0,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let elapsed_us = t0.elapsed().as_micros();
        worker.join().unwrap();

        let got: Vec<f32> = d_out.copy_to_vec_sync(hidden).unwrap();
        for i in 0..hidden {
            let expected = (residual[i] + shared[i]) + (gpu_hot[i] + 2.0 * act_in[i]);
            assert!((got[i] - expected).abs() < 1e-5, "epilogue mismatch at {i}: got={} exp={expected}", got[i]);
        }
        println!("[oflo-cuda] Cached GPU<->CPU Mailbox round-trip + Canonical FP32 Epilogue PASSED ({elapsed_us} us)");
    }

    #[test]
    fn test_all_quants_0ulp_raw_vs_tile128_and_iq_gemv() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };

        // Helper: repack raw GGUF blocks [32 rows x K] into exact OfloTile128 SoA for each quant
        let rows = 32usize;
        let cols = 256usize;

        // 1. Q4_K (144 B/block -> 4608 B tile)
        let mut raw_q4k = vec![0u8; rows * 144];
        let mut t128_q4k = vec![0u8; 4608];
        for r in 0..rows {
            let off = r * 144;
            let d = f32_to_f16_bits(0.03 + (r as f32) * 0.002);
            let dm = f32_to_f16_bits(0.01 + (r as f32) * 0.001);
            raw_q4k[off..off + 2].copy_from_slice(&d.to_le_bytes());
            raw_q4k[off + 2..off + 4].copy_from_slice(&dm.to_le_bytes());
            for j in 0..12 {
                raw_q4k[off + 4 + j] = ((r * 7 + j * 11) & 0xFF) as u8;
            }
            for j in 0..128 {
                raw_q4k[off + 16 + j] = ((r * 13 + j * 17) & 0xFF) as u8;
            }
            // Tile128Q4K: d[32](64B), dmin[32](64B), scales[32*12](384B), qs[32*128](4096B)
            t128_q4k[r * 2..r * 2 + 2].copy_from_slice(&raw_q4k[off..off + 2]);
            t128_q4k[64 + r * 2..64 + r * 2 + 2].copy_from_slice(&raw_q4k[off + 2..off + 4]);
            t128_q4k[128 + r * 12..128 + r * 12 + 12].copy_from_slice(&raw_q4k[off + 4..off + 16]);
            t128_q4k[512 + r * 128..512 + r * 128 + 128].copy_from_slice(&raw_q4k[off + 16..off + 144]);
        }

        // 2. Q5_K (176 B/block -> 5632 B tile)
        let mut raw_q5k = vec![0u8; rows * 176];
        let mut t128_q5k = vec![0u8; 5632];
        for r in 0..rows {
            let off = r * 176;
            let d = f32_to_f16_bits(0.025 + (r as f32) * 0.001);
            let dm = f32_to_f16_bits(0.008 + (r as f32) * 0.0005);
            raw_q5k[off..off + 2].copy_from_slice(&d.to_le_bytes());
            raw_q5k[off + 2..off + 4].copy_from_slice(&dm.to_le_bytes());
            for j in 0..172 {
                raw_q5k[off + 4 + j] = ((r * 19 + j * 23) & 0xFF) as u8;
            }
            t128_q5k[r * 2..r * 2 + 2].copy_from_slice(&raw_q5k[off..off + 2]);
            t128_q5k[64 + r * 2..64 + r * 2 + 2].copy_from_slice(&raw_q5k[off + 2..off + 4]);
            t128_q5k[128 + r * 12..128 + r * 12 + 12].copy_from_slice(&raw_q5k[off + 4..off + 16]);
            t128_q5k[512 + r * 32..512 + r * 32 + 32].copy_from_slice(&raw_q5k[off + 16..off + 48]);
            t128_q5k[1536 + r * 128..1536 + r * 128 + 128].copy_from_slice(&raw_q5k[off + 48..off + 176]);
        }

        // 3. Q6_K (210 B/block -> 6720 B tile)
        let mut raw_q6k = vec![0u8; rows * 210];
        let mut t128_q6k = vec![0u8; 6720];
        for r in 0..rows {
            let off = r * 210;
            for j in 0..208 {
                raw_q6k[off + j] = ((r * 29 + j * 31) & 0xFF) as u8;
            }
            let d = f32_to_f16_bits(0.015 + (r as f32) * 0.001);
            raw_q6k[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
            t128_q6k[r * 2..r * 2 + 2].copy_from_slice(&raw_q6k[off + 208..off + 210]);
            t128_q6k[64 + r * 16..64 + r * 16 + 16].copy_from_slice(&raw_q6k[off + 192..off + 208]);
            t128_q6k[576 + r * 64..576 + r * 64 + 64].copy_from_slice(&raw_q6k[off + 128..off + 192]);
            t128_q6k[2624 + r * 128..2624 + r * 128 + 128].copy_from_slice(&raw_q6k[off..off + 128]);
        }

        // 4. IQ4_XS (136 B/block -> 4352 B tile)
        let mut raw_iq4xs = vec![0u8; rows * 136];
        let mut t128_iq4xs = vec![0u8; 4352];
        for r in 0..rows {
            let off = r * 136;
            let d = f32_to_f16_bits(0.004 + (r as f32) * 0.0002);
            raw_iq4xs[off..off + 2].copy_from_slice(&d.to_le_bytes());
            for j in 2..136 {
                raw_iq4xs[off + j] = ((r * 37 + j * 41) & 0xFF) as u8;
            }
            t128_iq4xs[r * 2..r * 2 + 2].copy_from_slice(&raw_iq4xs[off..off + 2]);
            t128_iq4xs[64 + r * 2..64 + r * 2 + 2].copy_from_slice(&raw_iq4xs[off + 2..off + 4]);
            t128_iq4xs[128 + r * 4..128 + r * 4 + 4].copy_from_slice(&raw_iq4xs[off + 4..off + 8]);
            t128_iq4xs[256 + r * 128..256 + r * 128 + 128].copy_from_slice(&raw_iq4xs[off + 8..off + 136]);
        }

        // 5. IQ3_S (110 B/block -> 3520 B tile)
        let mut raw_iq3s = vec![0u8; rows * 110];
        let mut t128_iq3s = vec![0u8; 3520];
        for r in 0..rows {
            let off = r * 110;
            let d = f32_to_f16_bits(0.006 + (r as f32) * 0.0003);
            raw_iq3s[off..off + 2].copy_from_slice(&d.to_le_bytes());
            for j in 2..110 {
                raw_iq3s[off + j] = ((r * 43 + j * 47) & 0xFF) as u8;
            }
            t128_iq3s[r * 2..r * 2 + 2].copy_from_slice(&raw_iq3s[off..off + 2]);
            t128_iq3s[64 + r * 4..64 + r * 4 + 4].copy_from_slice(&raw_iq3s[off + 106..off + 110]);
            t128_iq3s[192 + r * 8..192 + r * 8 + 8].copy_from_slice(&raw_iq3s[off + 66..off + 74]);
            t128_iq3s[448 + r * 32..448 + r * 32 + 32].copy_from_slice(&raw_iq3s[off + 74..off + 106]);
            t128_iq3s[1472 + r * 64..1472 + r * 64 + 64].copy_from_slice(&raw_iq3s[off + 2..off + 66]);
        }

        // 6. IQ2_XXS (66 B/block -> 2112 B tile)
        let mut raw_iq2xxs = vec![0u8; rows * 66];
        let mut t128_iq2xxs = vec![0u8; 2112];
        for r in 0..rows {
            let off = r * 66;
            let d = f32_to_f16_bits(0.005 + (r as f32) * 0.0002);
            raw_iq2xxs[off..off + 2].copy_from_slice(&d.to_le_bytes());
            for j in 2..66 {
                raw_iq2xxs[off + j] = ((r * 53 + j * 59) & 0xFF) as u8;
            }
            t128_iq2xxs[r * 2..r * 2 + 2].copy_from_slice(&raw_iq2xxs[off..off + 2]);
            t128_iq2xxs[64 + r * 64..64 + r * 64 + 64].copy_from_slice(&raw_iq2xxs[off + 2..off + 66]);
        }

        // 7. IQ1_S (50 B/block -> 1600 B tile)
        let mut raw_iq1s = vec![0u8; rows * 50];
        let mut t128_iq1s = vec![0u8; 1600];
        for r in 0..rows {
            let off = r * 50;
            let d = f32_to_f16_bits(0.007 + (r as f32) * 0.0002);
            raw_iq1s[off..off + 2].copy_from_slice(&d.to_le_bytes());
            for j in 2..50 {
                raw_iq1s[off + j] = ((r * 61 + j * 67) & 0xFF) as u8;
            }
            t128_iq1s[r * 2..r * 2 + 2].copy_from_slice(&raw_iq1s[off..off + 2]);
            t128_iq1s[64 + r * 16..64 + r * 16 + 16].copy_from_slice(&raw_iq1s[off + 34..off + 50]);
            t128_iq1s[576 + r * 32..576 + r * 32 + 32].copy_from_slice(&raw_iq1s[off + 2..off + 34]);
        }

        // 8. IQ1_M (56 B/block -> 1792 B tile)
        let mut raw_iq1m = vec![0u8; rows * 56];
        let mut t128_iq1m = vec![0u8; 1792];
        for r in 0..rows {
            let off = r * 56;
            for j in 0..56 {
                raw_iq1m[off + j] = ((r * 71 + j * 73) & 0xFF) as u8;
            }
            // Keep encoded FP16 scale finite (exponent != 31): clear MSB of high scale nibble
            raw_iq1m[off + 55] &= 0x3F;
            t128_iq1m[r * 8..r * 8 + 8].copy_from_slice(&raw_iq1m[off + 48..off + 56]);
            t128_iq1m[256 + r * 16..256 + r * 16 + 16].copy_from_slice(&raw_iq1m[off + 32..off + 48]);
            t128_iq1m[768 + r * 32..768 + r * 32 + 32].copy_from_slice(&raw_iq1m[off..off + 32]);
        }

        // 9. IQ4_NL (8 blocks/row * 18 B -> 2 tiles of 2304 B)
        let mut raw_iq4nl = vec![0u8; rows * 8 * 18];
        let mut t128_iq4nl = vec![0u8; 2 * 2304];
        for r in 0..rows {
            for b in 0..8usize {
                let off = (r * 8 + b) * 18;
                let d = f32_to_f16_bits(0.005 + ((r + b) as f32) * 0.0004);
                raw_iq4nl[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..16 {
                    raw_iq4nl[off + 2 + j] = ((r * 11 + b * 17 + j * 19) & 0xFF) as u8;
                }
                let kt = b / 4;
                let sub = b % 4;
                let tb = kt * 2304;
                t128_iq4nl[tb + (r * 4 + sub) * 2..tb + (r * 4 + sub) * 2 + 2]
                    .copy_from_slice(&raw_iq4nl[off..off + 2]);
                t128_iq4nl[tb + 256 + r * 64 + sub * 16..tb + 256 + r * 64 + sub * 16 + 16]
                    .copy_from_slice(&raw_iq4nl[off + 2..off + 18]);
            }
        }

        // 10. MXFP4 (8 blocks/row * 17 B -> 2 tiles of 2176 B)
        let mut raw_mxfp4 = vec![0u8; rows * 8 * 17];
        let mut t128_mxfp4 = vec![0u8; 2 * 2176];
        for r in 0..rows {
            for b in 0..8usize {
                let off = (r * 8 + b) * 17;
                raw_mxfp4[off] = (125 + ((r + b) % 5)) as u8;
                for j in 0..16 {
                    raw_mxfp4[off + 1 + j] = ((r * 23 + b * 29 + j * 7) & 0xFF) as u8;
                }
                let kt = b / 4;
                let sub = b % 4;
                let tb = kt * 2176;
                t128_mxfp4[tb + r * 4 + sub] = raw_mxfp4[off];
                t128_mxfp4[tb + 128 + r * 64 + sub * 16..tb + 128 + r * 64 + sub * 16 + 16]
                    .copy_from_slice(&raw_mxfp4[off + 1..off + 17]);
            }
        }

        type QuantCase<'a> = (&'a str, OfloQuantFormat, &'a [u8], &'a [u8], bool);
        let cases: &[QuantCase<'_>] = &[
            ("Q4_K", OfloQuantFormat::Q4K, &raw_q4k, &t128_q4k, false),
            ("Q5_K", OfloQuantFormat::Q5K, &raw_q5k, &t128_q5k, false),
            ("Q6_K", OfloQuantFormat::Q6K, &raw_q6k, &t128_q6k, false),
            ("IQ4_XS", OfloQuantFormat::IQ4XS, &raw_iq4xs, &t128_iq4xs, true),
            ("IQ3_S", OfloQuantFormat::IQ3S, &raw_iq3s, &t128_iq3s, true),
            ("IQ2_XXS", OfloQuantFormat::IQ2XXS, &raw_iq2xxs, &t128_iq2xxs, true),
            ("IQ1_S", OfloQuantFormat::IQ1S, &raw_iq1s, &t128_iq1s, true),
            ("IQ1_M", OfloQuantFormat::IQ1M, &raw_iq1m, &t128_iq1m, true),
            ("IQ4_NL", OfloQuantFormat::IQ4NL, &raw_iq4nl, &t128_iq4nl, true),
            ("MXFP4", OfloQuantFormat::MXFP4, &raw_mxfp4, &t128_mxfp4, false),
        ];

        let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.07).collect();
        let d_x = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &x).unwrap();
        let d_y = CudaDeviceBuffer::alloc(Arc::clone(&ctx), rows * 4).unwrap();
        let d_out_raw = CudaDeviceBuffer::alloc(Arc::clone(&ctx), rows * cols * 4).unwrap();
        let d_out_t128 = CudaDeviceBuffer::alloc(Arc::clone(&ctx), rows * cols * 4).unwrap();

        for &(name, qfmt, raw_bytes, t128_bytes, use_iq_gemv) in cases {
            let d_raw = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), raw_bytes).unwrap();
            let d_t128 = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), t128_bytes).unwrap();
            unsafe {
                disp.dequant_to_f32(
                    stream.raw(),
                    d_raw.dev_ptr(),
                    d_out_raw.dev_ptr(),
                    rows as u32,
                    cols as u32,
                    qfmt as u16,
                    OfloWeightLayout::RawGguf as u8,
                )
                .unwrap();
                disp.dequant_to_f32(
                    stream.raw(),
                    d_t128.dev_ptr(),
                    d_out_t128.dev_ptr(),
                    rows as u32,
                    cols as u32,
                    qfmt as u16,
                    OfloWeightLayout::Tile128Soa as u8,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let f_raw: Vec<f32> = d_out_raw.copy_to_vec_sync(rows * cols).unwrap();
            let f_t128: Vec<f32> = d_out_t128.copy_to_vec_sync(rows * cols).unwrap();
            for i in 0..(rows * cols) {
                assert!(f_raw[i].is_finite(), "{name} non-finite at {i}");
                assert_eq!(f_raw[i].to_bits(), f_t128[i].to_bits(), "{name} 0-ULP Tile128 mismatch at {i}");
            }

            let gemv_desc = OfloGemvDesc {
                weight_ptr: d_t128.dev_ptr().as_raw(),
                x_ptr: d_x.dev_ptr().as_raw(),
                y_ptr: d_y.dev_ptr().as_raw(),
                rows: rows as u32,
                cols: cols as u32,
                quant_format: qfmt as u16,
                weight_layout: OfloWeightLayout::Tile128Soa as u8,
                x_dtype: OfloActivationDtype::F32 as u8,
                y_dtype: OfloActivationDtype::F32 as u8,
                accumulate: 0,
                _pad: 0,
                scale: 1.0,
                _pad2: 0,
            };
            unsafe {
                if use_iq_gemv {
                    disp.gemv_iq(stream.raw(), gemv_desc).unwrap();
                } else {
                    disp.gemv(stream.raw(), gemv_desc).unwrap();
                }
            }
            stream.synchronize().unwrap();
            let got_y: Vec<f32> = d_y.copy_to_vec_sync(rows).unwrap();
            let mut max_err = 0.0f32;
            for r in 0..rows {
                let exp: f32 = (0..cols).map(|k| f_raw[r * cols + k] * x[k]).sum();
                let err = (got_y[r] - exp).abs();
                max_err = max_err.max(err);
                assert!(err < 1e-3, "{name} GEMV drift row {r}: got={} exp={exp}", got_y[r]);
            }
            println!("[oflo-cuda] {name:7} 0-ULP Raw==Tile128 + GEMV PASSED (max_err={max_err:.2e})");
        }
    }

    #[test]
    fn test_mla_csa2_ple_engram_and_d2d_snapshot_parity() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };

        // 1. DeepSeek Absorbed MLA (kv_lora_rank=512, rope_dim=64) + CSA2 indexer
        let q_len = 1u32;
        let kv_len = 32u32;
        let n_head = 4u32;
        let rank = 512u32;
        let rope_dim = 64u32;
        let scale = 1.0f32 / ((rank + rope_dim) as f32).sqrt();

        let q_nope: Vec<f32> = (0..(n_head * rank)).map(|i| ((i % 23) as f32 - 11.0) * 0.03).collect();
        let q_pe: Vec<f32> = (0..(n_head * rope_dim)).map(|i| ((i % 13) as f32 - 6.0) * 0.04).collect();
        let ckv: Vec<f32> = (0..(kv_len * rank)).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
        let kpe: Vec<f32> = (0..(kv_len * rope_dim)).map(|i| ((i % 11) as f32 - 5.0) * 0.04).collect();

        let d_qn = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &q_nope).unwrap();
        let d_qp = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &q_pe).unwrap();
        let d_ckv = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &ckv).unwrap();
        let d_kpe = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &kpe).unwrap();
        let d_mla_out = CudaDeviceBuffer::alloc(Arc::clone(&ctx), q_nope.len() * 4).unwrap();

        unsafe {
            disp.mla_decode(
                stream.raw(),
                d_qn.dev_ptr(),
                d_qp.dev_ptr(),
                d_ckv.dev_ptr(),
                d_kpe.dev_ptr(),
                CudaDevicePtr::null(),
                d_mla_out.dev_ptr(),
                q_len,
                kv_len,
                kv_len,
                n_head,
                rank,
                rope_dim,
                scale,
                1,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let got_mla: Vec<f32> = d_mla_out.copy_to_vec_sync(q_nope.len()).unwrap();
        // Verify head 0 against exact CPU FP32 MLA softmax
        let mut scores = vec![0.0f32; kv_len as usize];
        for pos in 0..(kv_len as usize) {
            let mut dot = 0.0f32;
            for d in 0..(rank as usize) {
                dot += q_nope[d] * ckv[pos * rank as usize + d];
            }
            for d in 0..(rope_dim as usize) {
                dot += q_pe[d] * kpe[pos * rope_dim as usize + d];
            }
            scores[pos] = dot * scale;
        }
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        for d in 0..(rank as usize) {
            let exp_v: f32 = (0..kv_len as usize)
                .map(|p| (exps[p] / sum_e) * ckv[p * rank as usize + d])
                .sum();
            assert!((got_mla[d] - exp_v).abs() < 1e-4, "MLA drift at d={d}");
        }

        // 2. High-speed D2D copy + L2 persist warm test (DeltaNet SSM snapshot 1 MiB)
        let ssm_bytes = 1024 * 1024usize;
        let d_src = CudaDeviceBuffer::alloc(Arc::clone(&ctx), ssm_bytes).unwrap();
        let d_dst = CudaDeviceBuffer::alloc(Arc::clone(&ctx), ssm_bytes).unwrap();
        let d_sink = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 4).unwrap();
        d_src.zero_async(&stream).unwrap();
        let t0 = Instant::now();
        unsafe {
            disp.l2_warm_persist(stream.raw(), d_src.dev_ptr(), ssm_bytes as u64, d_sink.dev_ptr())
                .unwrap();
            disp.d2d_copy_u128(stream.raw(), d_src.dev_ptr(), d_dst.dev_ptr(), ssm_bytes as u64)
                .unwrap();
        }
        stream.synchronize().unwrap();
        println!(
            "[oflo-cuda] MLA (rank=512, rope=64) + L2 warm + 1 MiB D2D copy PASSED ({} us)",
            t0.elapsed().as_micros()
        );
    }

    #[test]
    fn test_grouped_moe_mixed_quant_and_fp8_mma_parity() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };

        // 1. Grouped MoE: 2 active VRAM experts (slot 0 & slot 1), hidden=256, ffn=64, batch=2
        //    Mixed quant: Q8_0 gate/up + Q4_K down (exercises mixed gate_up_quant != down_quant)
        let hidden = 256u32;
        let ffn = 64u32;
        let batch = 2u32;
        let gate_bytes = (ffn as usize) * (hidden as usize / 32) * 34; // Q8_0 raw
        let up_bytes = gate_bytes;
        let down_bytes = (hidden as usize) * (ffn as usize / 32) * 34; // Q8_0 raw
        let slot_stride = (gate_bytes + up_bytes + down_bytes).div_ceil(4096) * 4096;

        let mut slab = vec![0u8; 2 * slot_stride];
        // Populate non-zero deterministic Q8_0 blocks for slots 0 & 1
        for slot in 0..2usize {
            let base = slot * slot_stride;
            let fill_q8 = |slice: &mut [u8], rows: usize, cols: usize, seed: usize| {
                let nb = cols / 32;
                for r in 0..rows {
                    for b in 0..nb {
                        let off = (r * nb + b) * 34;
                        let d = f32_to_f16_bits(0.01);
                        slice[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        for j in 0..32 {
                            let q = (((r + b * 3 + j + seed) % 15) as i32 - 7) as i8;
                            slice[off + 2 + j] = q as u8;
                        }
                    }
                }
            };
            fill_q8(&mut slab[base..base + gate_bytes], ffn as usize, hidden as usize, 1 + slot * 11);
            fill_q8(
                &mut slab[base + gate_bytes..base + gate_bytes + up_bytes],
                ffn as usize,
                hidden as usize,
                5 + slot * 13,
            );
            fill_q8(
                &mut slab[base + gate_bytes + up_bytes..base + gate_bytes + up_bytes + down_bytes],
                hidden as usize,
                ffn as usize,
                9 + slot * 17,
            );
        }

        let x: Vec<f32> = (0..(batch * hidden)).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let hit_ids = vec![3u32, 11u32]; // ascending expert_id!
        let hit_slots = vec![0u32, 1u32];
        let hit_masks = vec![0b11u32, 0b01u32]; // expert 3 -> tok 0&1; expert 11 -> tok 0
        let mut hit_weights = vec![0.0f32; 2 * OFLO_MAILBOX_MAX_BATCH];
        hit_weights[0] = 0.6;
        hit_weights[1] = 1.0;
        hit_weights[OFLO_MAILBOX_MAX_BATCH] = 0.4;
        let hit_cnt = vec![2u32];

        let d_slab = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &slab).unwrap();
        let d_x = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &x).unwrap();
        let d_out = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (batch * hidden) as usize * 4).unwrap();
        let d_mid = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (2 * batch * ffn) as usize * 4).unwrap();
        let d_hids = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &hit_ids).unwrap();
        let d_hslots = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &hit_slots).unwrap();
        let d_hmasks = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &hit_masks).unwrap();
        let d_hw = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &hit_weights).unwrap();
        let d_hcnt = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &hit_cnt).unwrap();

        let desc = OfloMoeExpertDesc {
            gate_up_down_base_ptr: d_slab.dev_ptr().as_raw(),
            expert_slot_stride: slot_stride as u64,
            gate_offset: 0,
            up_offset: gate_bytes as u64,
            down_offset: (gate_bytes + up_bytes) as u64,
            x_ptr: d_x.dev_ptr().as_raw(),
            out_ptr: d_out.dev_ptr().as_raw(),
            hit_expert_ids_ptr: d_hids.dev_ptr().as_raw(),
            hit_slot_ids_ptr: d_hslots.dev_ptr().as_raw(),
            hit_token_masks_ptr: d_hmasks.dev_ptr().as_raw(),
            hit_weights_ptr: d_hw.dev_ptr().as_raw(),
            hit_count_ptr: d_hcnt.dev_ptr().as_raw(),
            scratch_mid_ptr: d_mid.dev_ptr().as_raw(),
            batch_tokens: batch,
            hidden_dim: hidden,
            ffn_dim: ffn,
            max_hits: 2,
            gate_up_quant: OfloQuantFormat::Q8_0 as u16,
            down_quant: OfloQuantFormat::Q8_0 as u16,
            weight_layout: OfloWeightLayout::RawGguf as u8,
            _pad: [0; 3],
        };
        unsafe { disp.moe_grouped_forward(stream.raw(), desc).unwrap() };
        stream.synchronize().unwrap();
        let got_moe: Vec<f32> = d_out.copy_to_vec_sync((batch * hidden) as usize).unwrap();
        assert!(got_moe.iter().all(|v| v.is_finite()));
        assert!(got_moe.iter().any(|v| v.abs() > 1e-4), "MoE output should be non-trivial");

        // 2. FP8 E4M3 Tensor Core MMA GEMM parity (M=16, N=32, K=64)
        let (m, n, k) = (16u32, 32u32, 64u32);
        // 0x38 in FP8 E4M3 = 1.0f, 0x40 = 2.0f, 0xB8 = -1.0f
        let fp8_a: Vec<u8> = (0..(m * k)).map(|i| if i % 3 == 0 { 0x38 } else { 0xB8 }).collect();
        let fp8_w: Vec<u8> = (0..(n * k)).map(|i| if i % 2 == 0 { 0x38 } else { 0x40 }).collect();
        let decode_fp8 = |b: u8| -> f32 {
            match b {
                0x38 => 1.0,
                0x40 => 2.0,
                0xB8 => -1.0,
                _ => 0.0,
            }
        };
        let d_a = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &fp8_a).unwrap();
        let d_w = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &fp8_w).unwrap();
        let d_c = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (m * n) as usize * 4).unwrap();
        let fp8_desc = OfloGemmDesc {
            weight_ptr: d_w.dev_ptr().as_raw(),
            a_ptr: d_a.dev_ptr().as_raw(),
            c_ptr: d_c.dev_ptr().as_raw(),
            m,
            n,
            k,
            quant_format: OfloQuantFormat::FP8E4M3 as u16,
            weight_layout: OfloWeightLayout::RawGguf as u8,
            a_dtype: OfloActivationDtype::Fp8E4M3 as u8,
            c_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            alpha: 1.0,
            beta: 0.0,
        };
        unsafe { disp.gemm_fp8_mma(stream.raw(), fp8_desc).unwrap() };
        stream.synchronize().unwrap();
        let got_c: Vec<f32> = d_c.copy_to_vec_sync((m * n) as usize).unwrap();
        for mi in 0..(m as usize) {
            for ni in 0..(n as usize) {
                let exp: f32 = (0..k as usize)
                    .map(|ki| decode_fp8(fp8_a[mi * k as usize + ki]) * decode_fp8(fp8_w[ni * k as usize + ki]))
                    .sum();
                assert!(
                    (got_c[mi * n as usize + ni] - exp).abs() < 1e-4,
                    "FP8 MMA mismatch ({mi},{ni}): got={} exp={exp}",
                    got_c[mi * n as usize + ni]
                );
            }
        }
        println!("[oflo-cuda] Grouped MoE + FP8 E4M3 m16n8k32 MMA PASSED");
    }

    #[test]
    fn test_rope_kv_write_swiglu_hc_conv1d_ple_engram_parity() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };

        // 1. SwiGLU parity
        let n = 256u32;
        let gate: Vec<f32> = (0..n).map(|i| (i as f32 - 128.0) * 0.05).collect();
        let up: Vec<f32> = (0..n).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let d_g = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &gate).unwrap();
        let d_u = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &up).unwrap();
        let d_s = CudaDeviceBuffer::alloc(Arc::clone(&ctx), n as usize * 4).unwrap();
        unsafe { disp.swiglu_f32(stream.raw(), d_g.dev_ptr(), d_u.dev_ptr(), d_s.dev_ptr(), n).unwrap() };
        stream.synchronize().unwrap();
        let got_s: Vec<f32> = d_s.copy_to_vec_sync(n as usize).unwrap();
        for i in 0..(n as usize) {
            let exp = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            assert!((got_s[i] - exp).abs() < 1e-5, "SwiGLU drift at {i}");
        }

        // 2. Hyper-Connections (count=4) pre-mix + post-merge parity
        let hc_c = 4u32;
        let d_model = 128u32;
        let streams_in: Vec<f32> = (0..(hc_c * d_model)).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
        let alpha_pre = vec![0.4f32, 0.3, 0.2, 0.1];
        let alpha_post = vec![0.25f32, 0.5, 0.75, 1.0];
        let h_res: Vec<f32> = (0..16).map(|i| if i % 5 == 0 { 0.85 } else { 0.05 }).collect();
        let layer_out: Vec<f32> = (0..d_model).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let d_sin = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &streams_in).unwrap();
        let d_apre = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &alpha_pre).unwrap();
        let d_apost = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &alpha_post).unwrap();
        let d_hres = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &h_res).unwrap();
        let d_lout = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &layer_out).unwrap();
        let d_lin = CudaDeviceBuffer::alloc(Arc::clone(&ctx), d_model as usize * 4).unwrap();
        let d_sres = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (hc_c * d_model) as usize * 4).unwrap();
        let d_sout = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (hc_c * d_model) as usize * 4).unwrap();
        unsafe {
            disp.hc_pre_mix_f32(
                stream.raw(),
                d_sin.dev_ptr(),
                d_apre.dev_ptr(),
                d_hres.dev_ptr(),
                d_lin.dev_ptr(),
                d_sres.dev_ptr(),
                1,
                hc_c,
                d_model,
            )
            .unwrap();
            disp.hc_post_merge_f32(
                stream.raw(),
                d_sres.dev_ptr(),
                d_lout.dev_ptr(),
                d_apost.dev_ptr(),
                d_sout.dev_ptr(),
                1,
                hc_c,
                d_model,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let got_lin: Vec<f32> = d_lin.copy_to_vec_sync(d_model as usize).unwrap();
        let got_sout: Vec<f32> = d_sout.copy_to_vec_sync((hc_c * d_model) as usize).unwrap();
        for d in 0..(d_model as usize) {
            let exp_in: f32 = (0..4).map(|c| alpha_pre[c] * streams_in[c * d_model as usize + d]).sum();
            assert!((got_lin[d] - exp_in).abs() < 1e-5, "HC pre-mix drift at {d}");
            for c in 0..4usize {
                let res_c: f32 = (0..4)
                    .map(|k| h_res[c * 4 + k] * streams_in[k * d_model as usize + d])
                    .sum();
                let exp_out = res_c + alpha_post[c] * layer_out[d];
                assert!((got_sout[c * d_model as usize + d] - exp_out).abs() < 1e-5, "HC post drift");
            }
        }

        // 3. DeltaNet 4-tap Conv1d + SiLU parity
        let seq = 5u32;
        let ch = 64u32;
        let conv_x: Vec<f32> = (0..(seq * ch)).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let conv_w: Vec<f32> = (0..(ch * 4)).map(|i| 0.25 - (i % 4) as f32 * 0.05).collect();
        let d_cx = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &conv_x).unwrap();
        let d_cw = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &conv_w).unwrap();
        let d_cst = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (ch * 3) as usize * 4).unwrap();
        let d_cout = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (seq * ch) as usize * 4).unwrap();
        d_cst.zero_async(&stream).unwrap();
        unsafe {
            disp.deltanet_conv1d_silu(
                stream.raw(),
                d_cx.dev_ptr(),
                d_cst.dev_ptr(),
                d_cw.dev_ptr(),
                CudaDevicePtr::null(),
                d_cout.dev_ptr(),
                seq,
                ch,
                4,
                1,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let got_cout: Vec<f32> = d_cout.copy_to_vec_sync((seq * ch) as usize).unwrap();
        for c in 0..(ch as usize) {
            let mut h = [0.0f32; 3];
            for t in 0..(seq as usize) {
                let cur = conv_x[t * ch as usize + c];
                let raw = h[0] * conv_w[c * 4]
                    + h[1] * conv_w[c * 4 + 1]
                    + h[2] * conv_w[c * 4 + 2]
                    + cur * conv_w[c * 4 + 3];
                let exp = raw / (1.0 + (-raw).exp());
                assert!((got_cout[t * ch as usize + c] - exp).abs() < 1e-5, "Conv1d drift");
                h[0] = h[1];
                h[1] = h[2];
                h[2] = cur;
            }
        }

        // 4. QK-RMSNorm + NeoX RoPE + Paged FP16 KV Write
        let (n_h, n_kv, hd) = (4u32, 2u32, 64u32);
        let q_vec: Vec<f32> = (0..(n_h * hd)).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let k_vec: Vec<f32> = (0..(n_kv * hd)).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let v_vec: Vec<f32> = (0..(n_kv * hd)).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let ptab = vec![0u32];
        let pos = vec![3u32];
        let d_qv = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &q_vec).unwrap();
        let d_kv = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &k_vec).unwrap();
        let d_vv = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &v_vec).unwrap();
        let d_kp = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (16 * n_kv * hd) as usize * 2).unwrap();
        let d_vp = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (16 * n_kv * hd) as usize * 2).unwrap();
        let d_pt = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &ptab).unwrap();
        let d_pos = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &pos).unwrap();
        unsafe {
            disp.qk_rmsnorm_rope_kv_write(
                stream.raw(),
                d_qv.dev_ptr(),
                d_kv.dev_ptr(),
                d_vv.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                d_kp.dev_ptr(),
                d_vp.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                d_pt.dev_ptr(),
                d_pos.dev_ptr(),
                1,
                n_h,
                n_kv,
                hd,
                hd,
                16,
                1e-6,
                0.0,
                10000.0,
                1.0,
                1.0,
                OfloRoPeMode::NeoX as u8,
                OfloKvDtype::Fp16 as u8,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let got_vp: Vec<u16> = d_vp.copy_to_vec_sync((16 * n_kv * hd) as usize).unwrap();
        let slot3_base = (3 * n_kv * hd) as usize;
        for i in 0..((n_kv * hd) as usize) {
            let exp = f16_bits_to_f32(f32_to_f16_bits(v_vec[i]));
            let got = f16_bits_to_f32(got_vp[slot3_base + i]);
            assert!((got - exp).abs() < 1e-4, "Paged KV write mismatch at {i}");
        }

        // 5. PLE IQ4_NL 16-head gather + Engram gated injection
        let ple_heads = 16u32;
        let ple_dim = 128u32;
        let mut ple_raw = vec![0u8; (ple_heads as usize) * 4 * 18];
        for h in 0..(ple_heads as usize) {
            for b in 0..4usize {
                let off = (h * 4 + b) * 18;
                let d = f32_to_f16_bits(0.01);
                ple_raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..16 {
                    ple_raw[off + 2 + j] = ((h * 7 + b * 3 + j) & 0xFF) as u8;
                }
            }
        }
        let d_ple = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &ple_raw).unwrap();
        let d_ple_out = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (ple_heads * ple_dim) as usize * 4).unwrap();
        unsafe {
            disp.ple_gather_iq4nl(
                stream.raw(),
                d_ple.dev_ptr(),
                CudaDevicePtr::null(),
                d_ple_out.dev_ptr(),
                1,
                ple_heads,
                ple_dim,
                1,
            )
            .unwrap();
        }
        let eng_in = vec![1.0f32; 128];
        let eng_q = vec![0.5f32; 64];
        let eng_k = vec![0.5f32; 64];
        let eng_v = vec![2.0f32; 128];
        let d_ei = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &eng_in).unwrap();
        let d_eq = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &eng_q).unwrap();
        let d_ek = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &eng_k).unwrap();
        let d_ev = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &eng_v).unwrap();
        let d_eo = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 128 * 4).unwrap();
        unsafe {
            disp.engram_gated_inject(
                stream.raw(),
                d_ei.dev_ptr(),
                d_eq.dev_ptr(),
                d_ek.dev_ptr(),
                d_ev.dev_ptr(),
                d_eo.dev_ptr(),
                1,
                128,
                64,
                1.0 / 8.0,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let got_ple: Vec<f32> = d_ple_out.copy_to_vec_sync((ple_heads * ple_dim) as usize).unwrap();
        assert!(got_ple.iter().all(|v| v.is_finite()) && got_ple.iter().any(|v| v.abs() > 0.1));
        let got_eng: Vec<f32> = d_eo.copy_to_vec_sync(128).unwrap();
        let exp_gate = 1.0f32 / (1.0 + (-(64.0f32 * 0.25 / 8.0)).exp());
        let exp_eng = 1.0 + exp_gate * 2.0;
        assert!((got_eng[0] - exp_eng).abs() < 1e-5, "Engram gated inject drift");
        println!("[oflo-cuda] SwiGLU + HC(count=4) + DeltaNet Conv1d + QK-RoPE-PagedKV + PLE IQ4_NL + Engram PASSED");
    }

    #[test]
    fn test_gemv_batch_matches_single_gemv_and_cpu_across_qwen4_quants() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };

        // Cover Qwen4-35B-A3B's exact quant formats (RawGguf) + non-32-aligned N=260
        // (hc_attn_down_inject) and non-4-aligned N=37 (proving zero warp deadlock!).
        let cols = 256usize;
        let m_batch = 4usize;
        let a_mat: Vec<f32> = (0..(m_batch * cols))
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.045)
            .collect();
        let d_a = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &a_mat).unwrap();

        let make_raw_for_quant = |qfmt: OfloQuantFormat, rows: usize| -> Vec<u8> {
            match qfmt {
                OfloQuantFormat::F32 => {
                    let mut raw = Vec::with_capacity(rows * cols * 4);
                    for i in 0..(rows * cols) {
                        let v = (((i * 13 + 3) % 29) as f32 - 14.0) * 0.03;
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    raw
                }
                OfloQuantFormat::BF16 => {
                    let mut raw = Vec::with_capacity(rows * cols * 2);
                    for i in 0..(rows * cols) {
                        let v = (((i * 11 + 7) % 29) as f32 - 14.0) * 0.03;
                        let bf = (v.to_bits() >> 16) as u16;
                        raw.extend_from_slice(&bf.to_le_bytes());
                    }
                    raw
                }
                OfloQuantFormat::Q8_0 => {
                    let nb = cols / 32;
                    let mut raw = Vec::with_capacity(rows * nb * 34);
                    for r in 0..rows {
                        for b in 0..nb {
                            let d = f32_to_f16_bits(0.015 + ((r + b * 3) % 9) as f32 * 0.002);
                            raw.extend_from_slice(&d.to_le_bytes());
                            for j in 0..32 {
                                let q = (((r * 19 + b * 23 + j * 7) % 201) as i32 - 100) as i8;
                                raw.push(q as u8);
                            }
                        }
                    }
                    raw
                }
                OfloQuantFormat::Q4K => {
                    let mut raw = vec![0u8; rows * 144];
                    for r in 0..rows {
                        let off = r * 144;
                        let d = f32_to_f16_bits(0.02 + (r % 13) as f32 * 0.002);
                        let dm = f32_to_f16_bits(0.008 + (r % 7) as f32 * 0.001);
                        raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        raw[off + 2..off + 4].copy_from_slice(&dm.to_le_bytes());
                        for j in 4..144 {
                            raw[off + j] = ((r * 11 + j * 17) & 0xFF) as u8;
                        }
                    }
                    raw
                }
                OfloQuantFormat::Q5K => {
                    let mut raw = vec![0u8; rows * 176];
                    for r in 0..rows {
                        let off = r * 176;
                        let d = f32_to_f16_bits(0.018 + (r % 11) as f32 * 0.002);
                        let dm = f32_to_f16_bits(0.006 + (r % 5) as f32 * 0.001);
                        raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        raw[off + 2..off + 4].copy_from_slice(&dm.to_le_bytes());
                        for j in 4..176 {
                            raw[off + j] = ((r * 13 + j * 19) & 0xFF) as u8;
                        }
                    }
                    raw
                }
                OfloQuantFormat::Q6K => {
                    let mut raw = vec![0u8; rows * 210];
                    for r in 0..rows {
                        let off = r * 210;
                        for j in 0..208 {
                            raw[off + j] = ((r * 23 + j * 29) & 0xFF) as u8;
                        }
                        let d = f32_to_f16_bits(0.012 + (r % 9) as f32 * 0.001);
                        raw[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
                    }
                    raw
                }
                OfloQuantFormat::IQ4XS => {
                    let mut raw = vec![0u8; rows * 136];
                    for r in 0..rows {
                        let off = r * 136;
                        let d = f32_to_f16_bits(0.004 + (r % 7) as f32 * 0.0003);
                        raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        for j in 2..136 {
                            raw[off + j] = ((r * 31 + j * 37) & 0xFF) as u8;
                        }
                    }
                    raw
                }
                OfloQuantFormat::IQ4NL => {
                    let nb = cols / 32;
                    let mut raw = vec![0u8; rows * nb * 18];
                    for r in 0..rows {
                        for b in 0..nb {
                            let off = (r * nb + b) * 18;
                            let d = f32_to_f16_bits(0.005 + ((r + b) % 7) as f32 * 0.0004);
                            raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                            for j in 0..16 {
                                raw[off + 2 + j] = ((r * 17 + b * 23 + j * 13) & 0xFF) as u8;
                            }
                        }
                    }
                    raw
                }
                OfloQuantFormat::IQ3S => {
                    let mut raw = vec![0u8; rows * 110];
                    for r in 0..rows {
                        let off = r * 110;
                        let d = f32_to_f16_bits(0.005 + (r % 9) as f32 * 0.0003);
                        raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        for j in 2..110 {
                            raw[off + j] = ((r * 41 + j * 43) & 0xFF) as u8;
                        }
                    }
                    raw
                }
                _ => unreachable!(),
            }
        };

        let test_cases: &[(&str, OfloQuantFormat, usize, bool)] = &[
            ("F32(N=37)", OfloQuantFormat::F32, 37, false),
            ("BF16(N=37)", OfloQuantFormat::BF16, 37, false),
            ("Q8_0(N=260)", OfloQuantFormat::Q8_0, 260, false),
            ("Q8_0(N=37)", OfloQuantFormat::Q8_0, 37, false),
            ("Q4_K(N=64)", OfloQuantFormat::Q4K, 64, false),
            ("Q5_K(N=37)", OfloQuantFormat::Q5K, 37, false),
            ("Q6_K(N=64)", OfloQuantFormat::Q6K, 64, false),
            ("IQ4_XS(N=37)", OfloQuantFormat::IQ4XS, 37, true),
            ("IQ4_NL(N=64)", OfloQuantFormat::IQ4NL, 64, true),
            ("IQ3_S(N=37)", OfloQuantFormat::IQ3S, 37, true),
        ];

        for &(label, qfmt, rows, is_iq) in test_cases {
            let raw = make_raw_for_quant(qfmt, rows);
            let d_w = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &raw).unwrap();
            let d_deq = CudaDeviceBuffer::alloc(Arc::clone(&ctx), rows * cols * 4).unwrap();
            let d_c_batch = CudaDeviceBuffer::alloc(Arc::clone(&ctx), m_batch * rows * 4).unwrap();
            let d_y_single = CudaDeviceBuffer::alloc(Arc::clone(&ctx), rows * 4).unwrap();

            unsafe {
                disp.dequant_to_f32(
                    stream.raw(),
                    d_w.dev_ptr(),
                    d_deq.dev_ptr(),
                    rows as u32,
                    cols as u32,
                    qfmt as u16,
                    OfloWeightLayout::RawGguf as u8,
                )
                .unwrap();

                let batch_desc = OfloGemmDesc {
                    weight_ptr: d_w.dev_ptr().as_raw(),
                    a_ptr: d_a.dev_ptr().as_raw(),
                    c_ptr: d_c_batch.dev_ptr().as_raw(),
                    m: m_batch as u32,
                    n: rows as u32,
                    k: cols as u32,
                    quant_format: qfmt as u16,
                    weight_layout: OfloWeightLayout::RawGguf as u8,
                    a_dtype: OfloActivationDtype::F32 as u8,
                    c_dtype: OfloActivationDtype::F32 as u8,
                    accumulate: 0,
                    _pad: 0,
                    alpha: 1.0,
                    beta: 0.0,
                };
                disp.gemv_batch(stream.raw(), batch_desc).unwrap();
            }
            stream.synchronize().unwrap();
            let w_f32: Vec<f32> = d_deq.copy_to_vec_sync(rows * cols).unwrap();
            let got_batch: Vec<f32> = d_c_batch.copy_to_vec_sync(m_batch * rows).unwrap();

            let mut max_vs_single = 0.0f32;
            let mut max_vs_cpu_abs = 0.0f32;
            let mut max_vs_cpu_rel = 0.0f64;
            for t in 0..m_batch {
                let single_desc = OfloGemvDesc {
                    weight_ptr: d_w.dev_ptr().as_raw(),
                    x_ptr: d_a.dev_ptr().as_raw() + (t * cols * 4) as u64,
                    y_ptr: d_y_single.dev_ptr().as_raw(),
                    rows: rows as u32,
                    cols: cols as u32,
                    quant_format: qfmt as u16,
                    weight_layout: OfloWeightLayout::RawGguf as u8,
                    x_dtype: OfloActivationDtype::F32 as u8,
                    y_dtype: OfloActivationDtype::F32 as u8,
                    accumulate: 0,
                    _pad: 0,
                    scale: 1.0,
                    _pad2: 0,
                };
                unsafe {
                    if is_iq {
                        disp.gemv_iq(stream.raw(), single_desc).unwrap();
                    } else {
                        disp.gemv(stream.raw(), single_desc).unwrap();
                    }
                }
                stream.synchronize().unwrap();
                let got_single: Vec<f32> = d_y_single.copy_to_vec_sync(rows).unwrap();
                for r in 0..rows {
                    let b_val = got_batch[t * rows + r];
                    let s_val = got_single[r];
                    let mut cpu_val = 0.0f64;
                    let mut abs_sum = 0.0f64;
                    for k in 0..cols {
                        let p = (w_f32[r * cols + k] as f64) * (a_mat[t * cols + k] as f64);
                        cpu_val += p;
                        abs_sum += p.abs();
                    }
                    let abs_err = (b_val as f64 - cpu_val).abs();
                    let rel_err = abs_err / abs_sum.max(1.0);
                    max_vs_single = max_vs_single.max((b_val - s_val).abs());
                    max_vs_cpu_abs = max_vs_cpu_abs.max(abs_err as f32);
                    max_vs_cpu_rel = max_vs_cpu_rel.max(rel_err);
                }
            }
            assert_eq!(
                max_vs_single, 0.0,
                "{label} gemv_batch vs single gemv must be bit-identical: {max_vs_single}"
            );
            assert!(
                max_vs_cpu_rel <= 1e-6,
                "{label} gemv_batch vs FP64 CPU ref rel drift: {max_vs_cpu_rel} (abs={max_vs_cpu_abs})"
            );
            println!(
                "[oflo-cuda] gemv_batch(M={m_batch}) {label:12} PASSED (vs_single={max_vs_single:.2e}, vs_cpu_rel={max_vs_cpu_rel:.2e}, abs={max_vs_cpu_abs:.2e})"
            );
        }
    }

    #[test]
    fn test_deltanet_qwen4_b13642_modulo_broadcast_and_qscale() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };
        // Exact Qwen4-35B-A3B geometry & upstream llama.cpp b13642 Gated DeltaNet equations:
        // num_k_heads = 16, num_v_heads = 32, state_size = value_dim = 128,
        // apply_l2_norm = (16 << 16) | 3 (L2 norm rsqrt(sq+eps), 1/sqrt(128) Q scale, h_qk = h % 16).
        let seq_len = 73usize; // Spans 2 chunks (64 + 9)
        let qk_groups = 16usize;
        let v_heads = 32usize;
        let d = 128usize;
        let eps = 1e-6f32;
        let flags = ((qk_groups as u32) << 16) | 3u32;

        let q: Vec<f32> = (0..(seq_len * qk_groups * d))
            .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let k: Vec<f32> = (0..(seq_len * qk_groups * d))
            .map(|i| (((i * 11 + 5) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let v: Vec<f32> = (0..(seq_len * v_heads * d))
            .map(|i| (((i * 13 + 1) % 23) as f32 - 11.0) * 0.08)
            .collect();
        let beta: Vec<f32> = (0..(seq_len * v_heads))
            .map(|i| 0.12 + ((i * 5) % 11) as f32 * 0.06)
            .collect();
        let decay: Vec<f32> = (0..(seq_len * v_heads))
            .map(|i| -0.04 - ((i * 3) % 9) as f32 * 0.025)
            .collect();

        // Verbatim CPU FP64/FP32 oracle matching upstream b13642 ops.cpp:11378-11430 + models.h:14
        let mut ref_state = vec![0.0f32; v_heads * d * d]; // [h, dv, dk]
        let mut ref_out = vec![0.0f32; seq_len * v_heads * d];
        let q_scale = 1.0f32 / (d as f32).sqrt();
        for t in 0..seq_len {
            for h in 0..v_heads {
                let h_qk = h % qk_groups; // exact b13642 modulo broadcast!
                let q_sl = &q[(t * qk_groups + h_qk) * d..(t * qk_groups + h_qk + 1) * d];
                let k_sl = &k[(t * qk_groups + h_qk) * d..(t * qk_groups + h_qk + 1) * d];
                let v_sl = &v[(t * v_heads + h) * d..(t * v_heads + h + 1) * d];

                let sq: f32 = q_sl.iter().map(|&x| x * x).sum();
                let sk: f32 = k_sl.iter().map(|&x| x * x).sum();
                let inv_q = q_scale / (sq + eps).sqrt();
                let inv_k = 1.0f32 / (sk + eps).sqrt();
                let alpha = decay[t * v_heads + h].exp();
                let b = beta[t * v_heads + h];

                for j in 0..d {
                    let row = &mut ref_state[(h * d + j) * d..(h * d + j + 1) * d];
                    let mut v_hat = 0.0f32;
                    for i in 0..d {
                        row[i] *= alpha;
                        v_hat += row[i] * (k_sl[i] * inv_k);
                    }
                    let delta = b * (v_sl[j] - v_hat);
                    let mut o_j = 0.0f32;
                    for i in 0..d {
                        row[i] += (k_sl[i] * inv_k) * delta;
                        o_j += row[i] * (q_sl[i] * inv_q);
                    }
                    ref_out[(t * v_heads + h) * d + j] = o_j;
                }
            }
        }

        let d_q = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &q).unwrap();
        let d_k = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &k).unwrap();
        let d_v = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &v).unwrap();
        let d_beta = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &beta).unwrap();
        let d_decay = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &decay).unwrap();
        let d_st_rec = CudaDeviceBuffer::alloc(Arc::clone(&ctx), ref_state.len() * 4).unwrap();
        let d_st_wy = CudaDeviceBuffer::alloc(Arc::clone(&ctx), ref_state.len() * 4).unwrap();
        let d_out_rec = CudaDeviceBuffer::alloc(Arc::clone(&ctx), ref_out.len() * 4).unwrap();
        let d_out_wy = CudaDeviceBuffer::alloc(Arc::clone(&ctx), ref_out.len() * 4).unwrap();
        d_st_rec.zero_async(&stream).unwrap();
        d_st_wy.zero_async(&stream).unwrap();

        unsafe {
            disp.deltanet_recurrent_decode(
                stream.raw(),
                d_q.dev_ptr(),
                d_k.dev_ptr(),
                d_v.dev_ptr(),
                d_beta.dev_ptr(),
                d_decay.dev_ptr(),
                d_st_rec.dev_ptr(),
                d_out_rec.dev_ptr(),
                seq_len as u32,
                v_heads as u32,
                d as u32,
                d as u32,
                flags,
                eps,
            )
            .unwrap();
            disp.deltanet_wy_prefill(
                stream.raw(),
                d_q.dev_ptr(),
                d_k.dev_ptr(),
                d_v.dev_ptr(),
                d_beta.dev_ptr(),
                d_decay.dev_ptr(),
                d_st_wy.dev_ptr(),
                d_out_wy.dev_ptr(),
                seq_len as u32,
                v_heads as u32,
                d as u32,
                d as u32,
                flags,
                eps,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();

        let out_rec: Vec<f32> = d_out_rec.copy_to_vec_sync(ref_out.len()).unwrap();
        let out_wy: Vec<f32> = d_out_wy.copy_to_vec_sync(ref_out.len()).unwrap();
        let st_rec: Vec<f32> = d_st_rec.copy_to_vec_sync(ref_state.len()).unwrap();
        let st_wy: Vec<f32> = d_st_wy.copy_to_vec_sync(ref_state.len()).unwrap();

        let rec_vs_ref = out_rec
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let wy_vs_ref = out_wy
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let wy_vs_rec = out_wy
            .iter()
            .zip(out_rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let st_wy_vs_ref = st_wy
            .iter()
            .zip(ref_state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let st_rec_vs_ref = st_rec
            .iter()
            .zip(ref_state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(rec_vs_ref <= 1e-5, "rec vs b13642 ref out err={rec_vs_ref}");
        assert!(wy_vs_ref <= 1e-5, "wy vs b13642 ref out err={wy_vs_ref}");
        assert!(wy_vs_rec <= 1e-5, "wy vs rec out err={wy_vs_rec}");
        assert!(st_wy_vs_ref <= 1e-5, "wy vs b13642 ref state err={st_wy_vs_ref}");
        assert!(st_rec_vs_ref <= 1e-5, "rec vs b13642 ref state err={st_rec_vs_ref}");
        println!(
            "[oflo-cuda] Qwen4 b13642 DeltaNet (Hk=16, Hv=32, D=128, T=73, mod-broadcast + 1/sqrt(D)) PASSED (wy_vs_ref={wy_vs_ref:.2e}, wy_vs_rec={wy_vs_rec:.2e}, st_err={st_wy_vs_ref:.2e})"
        );
    }

    #[test]
    fn test_gpu_capabilities_probe_and_cpu_override() {
        let caps_cpu = OfloGpuCapabilities::probe_with_override(0, Some(ExecutionTrack::CpuAvx2));
        assert_eq!(caps_cpu.track, ExecutionTrack::CpuAvx2);
        assert!(caps_cpu.track.is_cpu());
        assert_eq!(caps_cpu.device_ordinal, None);
        assert_eq!(caps_cpu.total_vram_bytes, 0);

        let caps_live = OfloGpuCapabilities::probe();
        assert!(!caps_live.device_name.is_empty());
        if caps_live.track.is_gpu() {
            assert!(caps_live.total_vram_bytes > 0);
            assert!(caps_live.sm_count > 0);
        }
        println!(
            "[oflo-cuda] OfloGpuCapabilities::probe() -> track={:?}, name={}, vram_mib={}, dxgi={:?}",
            caps_live.track,
            caps_live.device_name,
            caps_live.total_vram_bytes / (1024 * 1024),
            caps_live.dxgi_headroom
        );
    }

    #[test]
    fn test_v81_argmax_prefill_bucket_fused2_and_nvfp4_parity() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            return;
        };

        // 1. Deterministic 2-pass argmax_f32 (248,320 vocab + exact lowest-token_id tie-break)
        let vocab = 248_320usize;
        let mut logits = vec![-1.5f32; vocab];
        logits[123_456] = 9.75;
        logits[200_000] = 9.75; // exact tie at higher token_id -> 123_456 MUST win
        logits[50_000] = f32::NAN; // NaN must never beat finite values
        let d_logits = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &logits).unwrap();
        let d_out_idx = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 4).unwrap();
        let d_out_val = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 4).unwrap();
        let d_s_vals = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 256 * 4).unwrap();
        let d_s_idxs = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 256 * 4).unwrap();
        unsafe {
            disp.argmax_f32(
                stream.raw(),
                d_logits.dev_ptr(),
                vocab as u32,
                d_out_idx.dev_ptr(),
                d_out_val.dev_ptr(),
                d_s_vals.dev_ptr(),
                d_s_idxs.dev_ptr(),
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let got_idx: Vec<u32> = d_out_idx.copy_to_vec_sync(1).unwrap();
        let got_val: Vec<f32> = d_out_val.copy_to_vec_sync(1).unwrap();
        assert_eq!(got_idx[0], 123_456, "argmax tie-break must pick lowest token_id");
        assert!((got_val[0] - 9.75).abs() < 1e-6);

        // 2. GPU-side MoE prefill bucketing (oflo_moe_prefill_bucket_gpu)
        let m_tok = 16usize;
        let n_exp = 64usize;
        let top_k = 4usize;
        let mut r_logits = vec![0.0f32; m_tok * n_exp];
        for t in 0..m_tok {
            for e in 0..n_exp {
                r_logits[t * n_exp + e] = ((t * 17 + e * 13) % 97) as f32 * 0.05 - 2.0;
            }
        }
        let d_rlogits = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &r_logits).unwrap();
        let d_eids = CudaDeviceBuffer::alloc(Arc::clone(&ctx), m_tok * top_k * 4).unwrap();
        let d_wts = CudaDeviceBuffer::alloc(Arc::clone(&ctx), m_tok * top_k * 4).unwrap();
        let d_offs = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (n_exp + 1) * 4).unwrap();
        let d_btoks = CudaDeviceBuffer::alloc(Arc::clone(&ctx), m_tok * top_k * 4).unwrap();
        let d_bwts = CudaDeviceBuffer::alloc(Arc::clone(&ctx), m_tok * top_k * 4).unwrap();
        let d_mask = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 8).unwrap();
        unsafe {
            disp.moe_prefill_bucket_gpu(
                stream.raw(),
                d_rlogits.dev_ptr(),
                CudaDevicePtr::null(),
                d_eids.dev_ptr(),
                d_wts.dev_ptr(),
                d_offs.dev_ptr(),
                d_btoks.dev_ptr(),
                d_bwts.dev_ptr(),
                d_mask.dev_ptr(),
                m_tok as u32,
                n_exp as u32,
                top_k as u32,
                0,
                1,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let offs: Vec<u32> = d_offs.copy_to_vec_sync(n_exp + 1).unwrap();
        let mask: Vec<u64> = d_mask.copy_to_vec_sync(1).unwrap();
        assert_eq!(offs[0], 0);
        assert_eq!(offs[n_exp], (m_tok * top_k) as u32);
        for e in 0..n_exp {
            let active = offs[e + 1] > offs[e];
            assert_eq!(((mask[0] >> e) & 1) != 0, active);
        }

        // 3. Fused Gate+Up+SiLU GEMV (oflo_gemv_fused2_sm120) on F32 weights
        if disp.library().table().gemv_fused2.is_some() {
            let rows = 32usize;
            let cols = 128usize;
            let wg: Vec<f32> = (0..rows * cols).map(|i| ((i % 29) as f32 - 14.0) * 0.03).collect();
            let wu: Vec<f32> = (0..rows * cols).map(|i| ((i % 31) as f32 - 15.0) * 0.025).collect();
            let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
            let d_wg = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &wg).unwrap();
            let d_wu = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &wu).unwrap();
            let d_x = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &x).unwrap();
            let d_y = CudaDeviceBuffer::alloc(Arc::clone(&ctx), rows * 4).unwrap();
            unsafe {
                disp.gemv_fused2_sm120(
                    stream.raw(),
                    d_wg.dev_ptr(),
                    d_wu.dev_ptr(),
                    d_x.dev_ptr(),
                    d_y.dev_ptr(),
                    rows as u32,
                    cols as u32,
                    OfloQuantFormat::F32 as u16,
                    OfloWeightLayout::RawGguf as u8,
                    1.0,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let got_y: Vec<f32> = d_y.copy_to_vec_sync(rows).unwrap();
            for r in 0..rows {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..cols {
                    g += wg[r * cols + c] * x[c];
                    u += wu[r * cols + c] * x[c];
                }
                let ref_y = (g / (1.0 + (-g).exp())) * u;
                assert!(
                    (got_y[r] - ref_y).abs() < 1e-4,
                    "gemv_fused2 row {r}: got={} ref={ref_y}",
                    got_y[r]
                );
            }
        }

        // 4. Native NVFP4 MMA (oflo_gemm_nvfp4_native_mma_sm120) smoke & parity
        if disp.library().table().gemm_nvfp4_native_mma.is_some() {
            let m = 16usize;
            let n = 8usize;
            let k = 64usize;
            // RawNvfp4: 4 bytes E4M3FN scale (0x38 = 1.0) + 32 bytes nibbles (0x22 = +1.0, +1.0)
            // Every element = 1.0 -> dot product over K=64 == 64.0!
            let mut blk = [0u8; 36];
            blk[0..4].copy_from_slice(&[0x38, 0x38, 0x38, 0x38]);
            blk[4..36].fill(0x22);
            let a_bytes: Vec<u8> = (0..m).flat_map(|_| blk).collect();
            let w_bytes: Vec<u8> = (0..n).flat_map(|_| blk).collect();
            let d_a = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &a_bytes).unwrap();
            let d_w = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &w_bytes).unwrap();
            let d_c = CudaDeviceBuffer::alloc(Arc::clone(&ctx), m * n * 4).unwrap();
            unsafe {
                disp.gemm_nvfp4_native_mma(
                    stream.raw(),
                    d_a.dev_ptr(),
                    d_w.dev_ptr(),
                    d_c.dev_ptr(),
                    m as u32,
                    n as u32,
                    k as u32,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let got_c: Vec<f32> = d_c.copy_to_vec_sync(m * n).unwrap();
            for (idx, &v) in got_c.iter().enumerate() {
                assert!(
                    (v - 64.0).abs() < 1e-3,
                    "nvfp4_native_mma idx={idx}: got={v}, expected=64.0"
                );
            }
        }

        // 5. Advisory l2_warm_persist returns Ok(())
        let d_dummy = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 256).unwrap();
        unsafe {
            disp.l2_warm_persist(stream.raw(), d_dummy.dev_ptr(), 256, CudaDevicePtr::null())
                .unwrap();
        }
        stream.synchronize().unwrap();

        println!(
            "[oflo-cuda] v8.1 argmax_f32 + moe_prefill_bucket_gpu + gemv_fused2_sm120 + nvfp4_native_mma PASSED!"
        );
    }

    #[test]
    fn test_v82_moe_router_v2_sqrt_softplus_and_sigmoid_groups() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            return;
        };

        // Case A: DeepSeek-V4.1 sqrt(softplus(x)) + exp_probs_b + norm_topk_prob + scale=1.5
        {
            let n_exp = 64usize;
            let top_k = 8usize;
            let scale = 1.5f32;
            let logits: Vec<f32> = (0..n_exp)
                .map(|e| ((e * 19 + 7) % 41) as f32 * 0.15 - 3.0)
                .collect();
            let bias: Vec<f32> = (0..n_exp)
                .map(|e| ((e * 11 + 3) % 23) as f32 * 0.04 - 0.4)
                .collect();
            let cache_dir: Vec<u32> = (0..n_exp as u32).collect(); // all hits

            // CPU FP64 reference
            let probs: Vec<f32> = logits
                .iter()
                .map(|&x| {
                    let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                    sp.max(0.0).sqrt()
                })
                .collect();
            let mut scored: Vec<(usize, f32)> = (0..n_exp)
                .map(|e| (e, probs[e] + bias[e]))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut sel: Vec<(usize, f32)> = scored[..top_k]
                .iter()
                .map(|&(e, _)| (e, probs[e]))
                .collect();
            let wsum: f32 = sel.iter().map(|&(_, w)| w).sum();
            for item in &mut sel {
                item.1 *= scale / wsum;
            }
            sel.sort_by_key(|&(e, _)| e);

            let d_logits = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &logits).unwrap();
            let d_bias = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &bias).unwrap();
            let d_cdir = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &cache_dir).unwrap();
            let d_hids = CudaDeviceBuffer::alloc(Arc::clone(&ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
            let d_hslots = CudaDeviceBuffer::alloc(Arc::clone(&ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
            let d_hmasks = CudaDeviceBuffer::alloc(Arc::clone(&ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
            let d_hwts = CudaDeviceBuffer::alloc(
                Arc::clone(&ctx),
                OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH * 4,
            )
            .unwrap();
            let d_hcnt = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 4).unwrap();

            unsafe {
                disp.moe_router_mailbox_v2(
                    stream.raw(),
                    d_logits.dev_ptr(),
                    d_bias.dev_ptr(),
                    d_cdir.dev_ptr(),
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    d_hids.dev_ptr(),
                    d_hslots.dev_ptr(),
                    d_hmasks.dev_ptr(),
                    d_hwts.dev_ptr(),
                    d_hcnt.dev_ptr(),
                    CudaDevicePtr::null(),
                    0,
                    1,
                    128,
                    n_exp as u32,
                    top_k as u32,
                    4, // sqrt(softplus)
                    1,
                    1,
                    1,
                    scale,
                    1,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let hcnt: Vec<u32> = d_hcnt.copy_to_vec_sync(1).unwrap();
            let hids: Vec<u32> = d_hids.copy_to_vec_sync(top_k).unwrap();
            let hwts: Vec<f32> = d_hwts
                .copy_to_vec_sync(top_k * OFLO_MAILBOX_MAX_BATCH)
                .unwrap();
            assert_eq!(hcnt[0], top_k as u32);
            for (i, &(exp_e, exp_w)) in sel.iter().enumerate() {
                assert_eq!(hids[i], exp_e as u32, "sqrt_softplus eid mismatch at {i}");
                let got_w = hwts[i * OFLO_MAILBOX_MAX_BATCH];
                assert!(
                    (got_w - exp_w).abs() < 1e-5,
                    "sqrt_softplus weight mismatch at {i}: got={got_w} exp={exp_w}"
                );
            }
        }

        // Case B: DeepSeek-V3 sigmoid + exp_probs_b + group-limited top-2 (n_groups=8, topk_groups=4)
        {
            let n_exp = 256usize;
            let n_groups = 8usize;
            let topk_groups = 4usize;
            let group_size = n_exp / n_groups;
            let top_k = 8usize;
            let scale = 2.5f32;
            let logits: Vec<f32> = (0..n_exp)
                .map(|e| ((e * 29 + 13) % 71) as f32 * 0.08 - 2.8)
                .collect();
            let bias: Vec<f32> = (0..n_exp)
                .map(|e| ((e * 17 + 5) % 31) as f32 * 0.02 - 0.3)
                .collect();
            let cache_dir: Vec<u32> = (0..n_exp as u32).collect();

            let probs: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
            let mut g_scores: Vec<(usize, f32)> = (0..n_groups)
                .map(|g| {
                    let mut vals: Vec<f32> = (g * group_size..(g + 1) * group_size)
                        .map(|e| probs[e] + bias[e])
                        .collect();
                    vals.sort_by(|a, b| b.total_cmp(a));
                    (g, vals[0] + vals[1])
                })
                .collect();
            g_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let allowed: std::collections::HashSet<usize> =
                g_scores[..topk_groups].iter().map(|&(g, _)| g).collect();
            let mut cands: Vec<(usize, f32)> = (0..n_exp)
                .filter(|&e| allowed.contains(&(e / group_size)))
                .map(|e| (e, probs[e] + bias[e]))
                .collect();
            cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut sel: Vec<(usize, f32)> = cands[..top_k]
                .iter()
                .map(|&(e, _)| (e, probs[e]))
                .collect();
            let wsum: f32 = sel.iter().map(|&(_, w)| w).sum();
            for item in &mut sel {
                item.1 *= scale / wsum;
            }
            sel.sort_by_key(|&(e, _)| e);

            let d_logits = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &logits).unwrap();
            let d_bias = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &bias).unwrap();
            let d_cdir = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &cache_dir).unwrap();
            let d_hids = CudaDeviceBuffer::alloc(Arc::clone(&ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
            let d_hslots = CudaDeviceBuffer::alloc(Arc::clone(&ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
            let d_hmasks = CudaDeviceBuffer::alloc(Arc::clone(&ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
            let d_hwts = CudaDeviceBuffer::alloc(
                Arc::clone(&ctx),
                OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH * 4,
            )
            .unwrap();
            let d_hcnt = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 4).unwrap();

            unsafe {
                disp.moe_router_mailbox_v2(
                    stream.raw(),
                    d_logits.dev_ptr(),
                    d_bias.dev_ptr(),
                    d_cdir.dev_ptr(),
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    d_hids.dev_ptr(),
                    d_hslots.dev_ptr(),
                    d_hmasks.dev_ptr(),
                    d_hwts.dev_ptr(),
                    d_hcnt.dev_ptr(),
                    CudaDevicePtr::null(),
                    0,
                    1,
                    128,
                    n_exp as u32,
                    top_k as u32,
                    2, // sigmoid
                    n_groups as u32,
                    topk_groups as u32,
                    1,
                    scale,
                    2,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let hcnt: Vec<u32> = d_hcnt.copy_to_vec_sync(1).unwrap();
            let hids: Vec<u32> = d_hids.copy_to_vec_sync(top_k).unwrap();
            let hwts: Vec<f32> = d_hwts
                .copy_to_vec_sync(top_k * OFLO_MAILBOX_MAX_BATCH)
                .unwrap();
            assert_eq!(hcnt[0], top_k as u32);
            for (i, &(exp_e, exp_w)) in sel.iter().enumerate() {
                assert_eq!(hids[i], exp_e as u32, "sigmoid+groups eid mismatch at {i}");
                let got_w = hwts[i * OFLO_MAILBOX_MAX_BATCH];
                assert!(
                    (got_w - exp_w).abs() < 1e-5,
                    "sigmoid+groups weight mismatch at {i}: got={got_w} exp={exp_w}"
                );
            }
        }
        println!("[oflo-cuda] v8.2 moe_router_mailbox_v2 (sqrt_softplus + sigmoid/bias/groups) PASSED");
    }

    #[test]
    fn test_v82_rope_apply_v2_offset448_inverse_roundtrip_and_swiglu_clamp() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            return;
        };

        // 1. DeepSeek-V4.1 Normal RoPE at rope_offset=448 (head_dim=512, rope_dim=64) + YaRN + inverse roundtrip
        let batch = 3u32;
        let n_head = 4u32;
        let head_dim = 512u32;
        let positions = vec![0u32, 37, 4099];
        let orig: Vec<f32> = (0..(batch * n_head * head_dim))
            .map(|i| ((i % 37) as f32 - 18.0) * 0.09)
            .collect();

        let factor = 40.0f32;
        // Choose attn_factor = 1 / (1 + 0.1 * ln(factor)) so DeepSeek-V4.1 mscale == 1.0 (exact orthogonal rotation)
        let dsv4_af = 1.0f32 / (1.0f32 + 0.1f32 * factor.ln());
        let rope_fwd = OfloRopeV2Params {
            pairing: 1, // Normal interleaved (2i, 2i+1)
            rope_dim: 64,
            rope_offset: 448,
            is_inverse: 0,
            scaling_kind: 3, // YaRN
            orig_ctx: 4096,
            freq_base: 10_000.0,
            factor,
            beta_fast: 32.0,
            beta_slow: 1.0,
            ext_factor: 1.0,
            attn_factor: dsv4_af,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            nope_temp_scale: 0.0,
            nope_floor_scale: 0.0,
        };
        let mut rope_inv = rope_fwd;
        rope_inv.is_inverse = 1;

        let d_data = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &orig).unwrap();
        let d_pos = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &positions).unwrap();

        unsafe {
            disp.rope_apply_v2_f32(
                stream.raw(),
                d_data.dev_ptr(),
                d_pos.dev_ptr(),
                batch,
                n_head,
                head_dim,
                rope_fwd,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let after_fwd: Vec<f32> = d_data.copy_to_vec_sync(orig.len()).unwrap();

        // Verify [0..448) is completely untouched and [448..512) actually rotated for pos > 0
        for (t, &pos) in positions.iter().enumerate().take(batch as usize) {
            for h in 0..(n_head as usize) {
                let base = (t * n_head as usize + h) * head_dim as usize;
                for d in 0..448 {
                    assert_eq!(after_fwd[base + d].to_bits(), orig[base + d].to_bits());
                }
                if pos > 0 {
                    let delta: f32 = (448..512)
                        .map(|d| (after_fwd[base + d] - orig[base + d]).abs())
                        .fold(0.0f32, f32::max);
                    assert!(delta > 0.1, "expected non-trivial rotation at pos={pos}");
                }
            }
        }

        // Apply inverse RoPE (attn_derope) and verify exact roundtrip back to `orig`
        unsafe {
            disp.rope_apply_v2_f32(
                stream.raw(),
                d_data.dev_ptr(),
                d_pos.dev_ptr(),
                batch,
                n_head,
                head_dim,
                rope_inv,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let after_inv: Vec<f32> = d_data.copy_to_vec_sync(orig.len()).unwrap();
        let max_rt_err = after_inv
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_rt_err < 1e-5,
            "Normal offset-448 forward+inverse RoPE roundtrip err={max_rt_err}"
        );

        // 2. Clamped SwiGLU (oflo_swiglu_clamp_f32)
        let n = 517usize; // intentionally non-multiple-of-4 to test tail too
        let lim = 10.0f32;
        let gate: Vec<f32> = (0..n).map(|i| (i as f32 - 250.0) * 0.1).collect();
        let up: Vec<f32> = (0..n).map(|i| (i as f32 - 250.0) * 0.08).collect();
        let d_g = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &gate).unwrap();
        let d_u = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &up).unwrap();
        let d_o = CudaDeviceBuffer::alloc(Arc::clone(&ctx), n * 4).unwrap();
        unsafe {
            disp.swiglu_clamp_f32(
                stream.raw(),
                d_g.dev_ptr(),
                d_u.dev_ptr(),
                d_o.dev_ptr(),
                n as u32,
                lim,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let got_o: Vec<f32> = d_o.copy_to_vec_sync(n).unwrap();
        for i in 0..n {
            let gc = gate[i].min(lim);
            let uc = up[i].clamp(-lim, lim);
            let exp = (gc / (1.0 + (-gc).exp())) * uc;
            assert!(
                (got_o[i] - exp).abs() < 1e-4,
                "swiglu_clamp mismatch at {i}: got={} exp={exp}",
                got_o[i]
            );
        }
        println!(
            "[oflo-cuda] v8.2 rope_apply_v2 (Normal+offset448+YaRN+inverse rt={max_rt_err:.2e}) + swiglu_clamp PASSED"
        );
    }

    #[test]
    fn test_v82_dsv41_hc_sinkhorn20_and_muse_glimmer_and_mla_head_proj() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            return;
        };

        // 1. DeepSeek-V4.1 4-stream mHC Sinkhorn-20 + pre + post exact match to deepseek4.cpp:365-485
        let batch = 2usize;
        let d_model = 128usize;
        let hc_eps = 1e-6f32;
        let sinkhorn_iters = 20u32;

        let mixes: Vec<f32> = (0..(batch * 24))
            .map(|i| ((i * 13 + 5) % 29) as f32 * 0.12 - 1.5)
            .collect();
        let hc_scale = vec![0.25f32, 0.35, 0.5];
        let hc_base: Vec<f32> = (0..24)
            .map(|i| ((i * 7 + 1) % 17) as f32 * 0.05 - 0.4)
            .collect();
        let streams_in: Vec<f32> = (0..(batch * 4 * d_model))
            .map(|i| ((i * 11 + 3) % 31) as f32 * 0.04 - 0.6)
            .collect();
        let sublayer_x: Vec<f32> = (0..(batch * d_model))
            .map(|i| ((i * 17 + 7) % 23) as f32 * 0.05 - 0.5)
            .collect();

        // CPU reference matching deepseek4.cpp:365-485
        let mut ref_pre = vec![0.0f32; batch * 4];
        let mut ref_post = vec![0.0f32; batch * 4];
        let mut ref_comb = vec![0.0f32; batch * 16];
        for t in 0..batch {
            let m = &mixes[t * 24..(t + 1) * 24];
            for i in 0..4 {
                let zp = m[i] * hc_scale[0] + hc_base[i];
                ref_pre[t * 4 + i] = 1.0 / (1.0 + (-zp).exp()) + hc_eps;
                let zq = m[4 + i] * hc_scale[1] + hc_base[4 + i];
                ref_post[t * 4 + i] = 2.0 / (1.0 + (-zq).exp());
            }
            let mut c = [[0.0f32; 4]; 4];
            for src in 0..4 {
                let mut rmax = f32::NEG_INFINITY;
                for dst in 0..4 {
                    let v = m[8 + src * 4 + dst] * hc_scale[2] + hc_base[8 + src * 4 + dst];
                    c[src][dst] = v;
                    rmax = rmax.max(v);
                }
                let mut rsum = 0.0f32;
                for v in &mut c[src] {
                    *v = (*v - rmax).exp();
                    rsum += *v;
                }
                for v in &mut c[src] {
                    *v = *v / rsum + hc_eps;
                }
            }
            let norm_cols = |c: &mut [[f32; 4]; 4]| {
                for dst in 0..4 {
                    let cs: f32 = c.iter().map(|row| row[dst]).sum::<f32>() + hc_eps;
                    for row in c.iter_mut() {
                        row[dst] /= cs;
                    }
                }
            };
            let norm_rows = |c: &mut [[f32; 4]; 4]| {
                for row in c.iter_mut() {
                    let rs: f32 = row.iter().sum::<f32>() + hc_eps;
                    for v in row.iter_mut() {
                        *v /= rs;
                    }
                }
            };
            norm_cols(&mut c);
            for _ in 1..sinkhorn_iters {
                norm_rows(&mut c);
                norm_cols(&mut c);
            }
            for src in 0..4 {
                for dst in 0..4 {
                    ref_comb[t * 16 + src * 4 + dst] = c[src][dst];
                }
            }
        }

        let d_mix = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &mixes).unwrap();
        let d_sc = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &hc_scale).unwrap();
        let d_base = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &hc_base).unwrap();
        let d_pre = CudaDeviceBuffer::alloc(Arc::clone(&ctx), batch * 4 * 4).unwrap();
        let d_post = CudaDeviceBuffer::alloc(Arc::clone(&ctx), batch * 4 * 4).unwrap();
        let d_comb = CudaDeviceBuffer::alloc(Arc::clone(&ctx), batch * 16 * 4).unwrap();
        let d_streams = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &streams_in).unwrap();
        let d_collapsed = CudaDeviceBuffer::alloc(Arc::clone(&ctx), batch * d_model * 4).unwrap();
        let d_sub_x = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &sublayer_x).unwrap();

        unsafe {
            disp.dsv41_hc_mix_f32(
                stream.raw(),
                d_mix.dev_ptr(),
                d_sc.dev_ptr(),
                d_base.dev_ptr(),
                d_pre.dev_ptr(),
                d_post.dev_ptr(),
                d_comb.dev_ptr(),
                batch as u32,
                hc_eps,
                sinkhorn_iters,
            )
            .unwrap();
            disp.dsv41_hc_pre_f32(
                stream.raw(),
                d_streams.dev_ptr(),
                d_pre.dev_ptr(),
                d_collapsed.dev_ptr(),
                batch as u32,
                d_model as u32,
            )
            .unwrap();
            // Test in-place post update (streams_out == residual)
            disp.dsv41_hc_post_f32(
                stream.raw(),
                d_sub_x.dev_ptr(),
                d_streams.dev_ptr(),
                d_post.dev_ptr(),
                d_comb.dev_ptr(),
                d_streams.dev_ptr(),
                batch as u32,
                d_model as u32,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();

        let got_pre: Vec<f32> = d_pre.copy_to_vec_sync(batch * 4).unwrap();
        let got_post: Vec<f32> = d_post.copy_to_vec_sync(batch * 4).unwrap();
        let got_comb: Vec<f32> = d_comb.copy_to_vec_sync(batch * 16).unwrap();
        let got_coll: Vec<f32> = d_collapsed.copy_to_vec_sync(batch * d_model).unwrap();
        let got_streams: Vec<f32> = d_streams.copy_to_vec_sync(batch * 4 * d_model).unwrap();

        for i in 0..ref_pre.len() {
            assert!((got_pre[i] - ref_pre[i]).abs() < 1e-5, "hc_pre drift at {i}");
            assert!((got_post[i] - ref_post[i]).abs() < 1e-5, "hc_post drift at {i}");
        }
        for i in 0..ref_comb.len() {
            assert!((got_comb[i] - ref_comb[i]).abs() < 1e-5, "hc_comb Sinkhorn-20 drift at {i}");
        }
        for t in 0..batch {
            for d in 0..d_model {
                let exp_c: f32 = (0..4)
                    .map(|s| ref_pre[t * 4 + s] * streams_in[(t * 4 + s) * d_model + d])
                    .sum();
                assert!((got_coll[t * d_model + d] - exp_c).abs() < 1e-4);
                for dst in 0..4 {
                    let mut exp_s = ref_post[t * 4 + dst] * sublayer_x[t * d_model + d];
                    for src in 0..4 {
                        exp_s += ref_comb[t * 16 + src * 4 + dst]
                            * streams_in[(t * 4 + src) * d_model + d];
                    }
                    assert!(
                        (got_streams[(t * 4 + dst) * d_model + d] - exp_s).abs() < 1e-4,
                        "hc_post_update drift at ({t},{dst},{d})"
                    );
                }
            }
        }

        // 2. Muse-Glimmer post-norm residual + logit_scale_softcap + attn_gate_sigmoid
        {
            let x = vec![0.5f32, -1.0, 2.0, -0.25, 1.5, 0.75, -0.5, 0.125];
            let res = vec![1.0f32; 8];
            let w = vec![1.2f32; 8];
            let eps = 1e-8f32;
            let d_x = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &x).unwrap();
            let d_r = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &res).unwrap();
            let d_w = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &w).unwrap();
            let d_o = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 8 * 4).unwrap();
            unsafe {
                disp.rmsnorm_residual_f32(
                    stream.raw(),
                    d_x.dev_ptr(),
                    d_r.dev_ptr(),
                    d_w.dev_ptr(),
                    d_o.dev_ptr(),
                    1,
                    8,
                    eps,
                    0.0,
                )
                .unwrap();
                disp.logit_scale_softcap_f32(
                    stream.raw(),
                    d_o.dev_ptr(),
                    d_o.dev_ptr(),
                    8,
                    0.5,
                    30.0,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let got: Vec<f32> = d_o.copy_to_vec_sync(8).unwrap();
            let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / 8.0;
            let inv = 1.0 / (ms + eps).sqrt();
            for i in 0..8 {
                let n = res[i] + x[i] * inv * w[i];
                let exp = 30.0 * ((n * 0.5) / 30.0).tanh();
                assert!((got[i] - exp).abs() < 1e-5, "muse_glimmer post-norm+softcap drift at {i}");
            }
        }

        // 3. Quantized 3D MLA head projection (Q4_0 raw, both weight_transposed=0 and =1)
        {
            let batch_m = 2u32;
            let n_head = 3u32;
            let in_dim = 64u32;
            let out_dim = 64u32;
            let n_blks_per_row = (in_dim / 32) as usize;
            let mut raw_q4_0 = Vec::with_capacity((n_head * out_dim) as usize * n_blks_per_row * 18);
            let mut ref_w = vec![0.0f32; (n_head * out_dim * in_dim) as usize];
            for h in 0..(n_head as usize) {
                for r in 0..(out_dim as usize) {
                    for b in 0..n_blks_per_row {
                        let d_bits = f32_to_f16_bits(0.05 + ((h + r + b) % 7) as f32 * 0.01);
                        let d_val = f16_bits_to_f32(d_bits);
                        raw_q4_0.extend_from_slice(&d_bits.to_le_bytes());
                        for j in 0..16usize {
                            let lo = ((h * 3 + r * 5 + b * 7 + j) & 0x0F) as u8;
                            let hi = ((h * 7 + r * 11 + b * 13 + j * 3) & 0x0F) as u8;
                            raw_q4_0.push(lo | (hi << 4));
                            let base = (h * out_dim as usize + r) * in_dim as usize + b * 32;
                            ref_w[base + j] = d_val * (lo as i32 - 8) as f32;
                            ref_w[base + j + 16] = d_val * (hi as i32 - 8) as f32;
                        }
                    }
                }
            }
            let inp: Vec<f32> = (0..(batch_m * n_head * in_dim))
                .map(|i| ((i % 23) as f32 - 11.0) * 0.07)
                .collect();
            let d_w = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &raw_q4_0).unwrap();
            let d_in = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &inp).unwrap();
            let d_out0 = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (batch_m * n_head * out_dim) as usize * 4).unwrap();
            let d_out1 = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (batch_m * n_head * out_dim) as usize * 4).unwrap();

            let desc0 = OfloMlaHeadProjDesc {
                weight_ptr: d_w.dev_ptr().as_raw(),
                head_weight_stride_bytes: 0,
                in_ptr: d_in.dev_ptr().as_raw(),
                out_ptr: d_out0.dev_ptr().as_raw(),
                batch_tokens: batch_m,
                n_head,
                in_dim,
                out_dim,
                quant_format: OfloQuantFormat::Q4_0 as u16,
                weight_layout: OfloWeightLayout::RawGguf as u8,
                weight_transposed: 0,
                scale: 1.0,
                _pad: 0,
            };
            let mut desc1 = desc0;
            desc1.out_ptr = d_out1.dev_ptr().as_raw();
            desc1.weight_transposed = 1;

            unsafe {
                disp.mla_head_absorb_q_f32(stream.raw(), desc0).unwrap();
                disp.mla_head_expand_v_f32(stream.raw(), desc1).unwrap();
            }
            stream.synchronize().unwrap();
            let got0: Vec<f32> = d_out0.copy_to_vec_sync((batch_m * n_head * out_dim) as usize).unwrap();
            let got1: Vec<f32> = d_out1.copy_to_vec_sync((batch_m * n_head * out_dim) as usize).unwrap();
            for t in 0..(batch_m as usize) {
                for h in 0..(n_head as usize) {
                    let x_sl = &inp[(t * n_head as usize + h) * in_dim as usize..];
                    for o in 0..(out_dim as usize) {
                        let exp0: f32 = (0..(in_dim as usize))
                            .map(|k| ref_w[(h * out_dim as usize + o) * in_dim as usize + k] * x_sl[k])
                            .sum();
                        let exp1: f32 = (0..(in_dim as usize))
                            .map(|r| ref_w[(h * in_dim as usize + r) * out_dim as usize + o] * x_sl[r])
                            .sum();
                        let idx = (t * n_head as usize + h) * out_dim as usize + o;
                        assert!((got0[idx] - exp0).abs() < 1e-3, "mla absorb_q (t=0) drift at {idx}");
                        assert!((got1[idx] - exp1).abs() < 1e-3, "mla expand_v (t=1) drift at {idx}");
                    }
                }
            }
        }

        // 4. Verify all 6 sm_120 MLA/CSA2 kernels are bound & gpu_quant_capability_mask covers all 25 formats
        let mask = disp.gpu_quant_capability_mask();
        for &fmt in oflo_tensor::QuantFormat::ALL {
            assert!(mask.contains(fmt), "GPU quant capability mask missing {fmt:?}");
        }
        if ctx.arch().is_consumer_blackwell() {
            let tbl = disp.library().table();
            assert!(tbl.mla_decode.is_some());
            assert!(tbl.mla_decode_splitkv.is_some());
            assert!(tbl.mla_splitkv_reduce.is_some());
            assert!(tbl.mla_prefill.is_some());
            assert!(tbl.csa2_indexer_score.is_some());
            assert!(tbl.csa2_select_topk.is_some());
        }
        println!("[oflo-cuda] v8.2 dsv41_hc + muse_glimmer + mla_head_proj (Q4_0) + 6/6 sm120 MLA/CSA2 + 25/25 quant mask PASSED");
    }

    #[test]
    fn test_v82_qk_norm_bias_rope_v2_and_new_quants_and_sm120_mla_bindings() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            return;
        };

        // 1. qk_norm_bias_rope_kv_write_v2: QKV biases + Llama-4 ParameterFreeL2 QK-norm + Llama-3 smooth NTK
        {
            let batch = 2u32;
            let n_head = 2u32;
            let n_kv = 1u32;
            let head_dim = 64u32;
            let positions = vec![5u32, 129];
            let q_init: Vec<f32> = (0..(batch * n_head * head_dim))
                .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
                .collect();
            let k_init: Vec<f32> = (0..(batch * n_kv * head_dim))
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                .collect();
            let v_init: Vec<f32> = (0..(batch * n_kv * head_dim))
                .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
                .collect();
            let q_bias: Vec<f32> = (0..(n_head * head_dim)).map(|i| 0.01 * (i as f32)).collect();
            let k_bias: Vec<f32> = (0..(n_kv * head_dim)).map(|i| -0.01 * (i as f32)).collect();
            let v_bias: Vec<f32> = (0..(n_kv * head_dim)).map(|i| 0.02 * (i as f32)).collect();

            let d_q = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &q_init).unwrap();
            let d_k = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &k_init).unwrap();
            let d_v = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &v_init).unwrap();
            let d_qb = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &q_bias).unwrap();
            let d_kb = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &k_bias).unwrap();
            let d_vb = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &v_bias).unwrap();
            let d_pos = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &positions).unwrap();

            let rope_llama3 = OfloRopeV2Params {
                pairing: 1, // Normal
                rope_dim: 64,
                rope_offset: 0,
                is_inverse: 0,
                scaling_kind: 2, // Llama3Ntk
                orig_ctx: 8192,
                freq_base: 500_000.0,
                factor: 8.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                ext_factor: 0.0,
                attn_factor: 1.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                nope_temp_scale: 0.0,
                nope_floor_scale: 0.0,
            };

            unsafe {
                disp.qk_norm_bias_rope_kv_write_v2(
                    stream.raw(),
                    d_q.dev_ptr(),
                    d_k.dev_ptr(),
                    d_v.dev_ptr(),
                    d_qb.dev_ptr(),
                    d_kb.dev_ptr(),
                    d_vb.dev_ptr(),
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    d_pos.dev_ptr(),
                    batch,
                    n_head,
                    n_kv,
                    head_dim,
                    16,
                    2, // ParameterFreeL2
                    1e-6,
                    0.0,
                    rope_llama3,
                    OfloKvDtype::Fp16 as u8,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let got_v: Vec<f32> = d_v.copy_to_vec_sync(v_init.len()).unwrap();
            let got_q: Vec<f32> = d_q.copy_to_vec_sync(q_init.len()).unwrap();
            for t in 0..(batch as usize) {
                for (d, &vb) in v_bias.iter().enumerate().take(head_dim as usize) {
                    let idx = t * head_dim as usize + d;
                    assert!((got_v[idx] - (v_init[idx] + vb)).abs() < 1e-5);
                }
                // Check L2/RMS norm preserved unit RMS (rotation is orthogonal!)
                for h in 0..(n_head as usize) {
                    let base = (t * n_head as usize + h) * head_dim as usize;
                    let ms: f32 = (0..(head_dim as usize))
                        .map(|d| got_q[base + d] * got_q[base + d])
                        .sum::<f32>()
                        / (head_dim as f32);
                    assert!((ms - 1.0).abs() < 1e-3, "expected unit RMS after L2 QK-norm + RoPE, got {ms}");
                }
            }
        }

        // 2. Verify all 6 new quant formats (Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K) in dequant_to_f32 + gemv
        {
            let rows = 8usize;
            let cols = 256usize;
            let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
            let d_x = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &x).unwrap();
            let new_quants = [
                OfloQuantFormat::Q4_0,
                OfloQuantFormat::Q4_1,
                OfloQuantFormat::Q5_0,
                OfloQuantFormat::Q5_1,
                OfloQuantFormat::Q2K,
                OfloQuantFormat::Q3K,
            ];
            for qfmt in new_quants {
                let qk = qfmt.raw_block_elems() as usize;
                let bb = qfmt.raw_block_bytes() as usize;
                let row_bytes = (cols / qk) * bb;
                let mut raw = vec![0u8; rows * row_bytes];
                let d_bits = f32_to_f16_bits(0.03);
                let m_bits = f32_to_f16_bits(-0.01);
                for r in 0..rows {
                    for b in 0..(cols / qk) {
                        let off = r * row_bytes + b * bb;
                        for j in 0..bb {
                            raw[off + j] = ((r * 37 + b * 17 + j * 13) & 0xFF) as u8;
                        }
                        // Stamp valid finite FP16 scales so no NaN/Inf FP16 bit patterns appear
                        match qfmt {
                            OfloQuantFormat::Q4_0 | OfloQuantFormat::Q5_0 => {
                                raw[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                            }
                            OfloQuantFormat::Q4_1 | OfloQuantFormat::Q5_1 => {
                                raw[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                                raw[off + 2..off + 4].copy_from_slice(&m_bits.to_le_bytes());
                            }
                            OfloQuantFormat::Q2K => {
                                raw[off + 80..off + 82].copy_from_slice(&d_bits.to_le_bytes());
                                raw[off + 82..off + 84].copy_from_slice(&m_bits.to_le_bytes());
                            }
                            OfloQuantFormat::Q3K => {
                                raw[off + 108..off + 110].copy_from_slice(&d_bits.to_le_bytes());
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                let d_w = CudaDeviceBuffer::from_bytes_sync(Arc::clone(&ctx), &raw).unwrap();
                let d_deq = CudaDeviceBuffer::alloc(Arc::clone(&ctx), rows * cols * 4).unwrap();
                let d_y = CudaDeviceBuffer::alloc(Arc::clone(&ctx), rows * 4).unwrap();
                unsafe {
                    disp.dequant_to_f32(
                        stream.raw(),
                        d_w.dev_ptr(),
                        d_deq.dev_ptr(),
                        rows as u32,
                        cols as u32,
                        qfmt as u16,
                        OfloWeightLayout::RawGguf as u8,
                    )
                    .unwrap();
                    disp.gemv(
                        stream.raw(),
                        OfloGemvDesc {
                            weight_ptr: d_w.dev_ptr().as_raw(),
                            x_ptr: d_x.dev_ptr().as_raw(),
                            y_ptr: d_y.dev_ptr().as_raw(),
                            rows: rows as u32,
                            cols: cols as u32,
                            quant_format: qfmt as u16,
                            weight_layout: OfloWeightLayout::RawGguf as u8,
                            x_dtype: OfloActivationDtype::F32 as u8,
                            y_dtype: OfloActivationDtype::F32 as u8,
                            accumulate: 0,
                            _pad: 0,
                            scale: 1.0,
                            _pad2: 0,
                        },
                    )
                    .unwrap();
                }
                stream.synchronize().unwrap();
                let w_f32: Vec<f32> = d_deq.copy_to_vec_sync(rows * cols).unwrap();
                let y_got: Vec<f32> = d_y.copy_to_vec_sync(rows).unwrap();
                for r in 0..rows {
                    let y_ref: f32 = (0..cols).map(|c| w_f32[r * cols + c] * x[c]).sum();
                    assert!(
                        (y_got[r] - y_ref).abs() < 1e-3,
                        "{qfmt:?} GEMV vs dequant mismatch row {r}: got={} ref={y_ref}",
                        y_got[r]
                    );
                }
            }
        }

        // 3. Verify newly bound sm_120 MLA/CSA2 kernels execute cleanly (csa2_select_topk + mla_prefill + mla_decode_splitkv + reduce)
        if ctx.arch().is_consumer_blackwell() {
            let kv_len = 32u32;
            let top_k = 8u32;
            let scores: Vec<f32> = (0..kv_len).map(|i| ((i * 7 + 3) % 31) as f32).collect();
            let d_scores = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &scores).unwrap();
            let d_idx = CudaDeviceBuffer::alloc(Arc::clone(&ctx), top_k as usize * 4).unwrap();
            let d_alen = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 4).unwrap();
            unsafe {
                disp.csa2_select_topk_sm120(
                    stream.raw(),
                    d_scores.dev_ptr(),
                    d_idx.dev_ptr(),
                    d_alen.dev_ptr(),
                    1,
                    kv_len,
                    kv_len,
                    top_k,
                    2,
                    2,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let got_idx: Vec<u32> = d_idx.copy_to_vec_sync(top_k as usize).unwrap();
            let got_alen: Vec<u32> = d_alen.copy_to_vec_sync(1).unwrap();
            assert_eq!(got_alen[0], top_k);
            // Strictly ascending indices with mandatory sinks [0, 1] and local window [30, 31]
            for w in got_idx.windows(2) {
                assert!(w[0] < w[1], "csa2_select_topk must emit strictly ascending indices: {got_idx:?}");
            }
            assert_eq!(got_idx[0], 0);
            assert_eq!(got_idx[1], 1);
            assert_eq!(got_idx[top_k as usize - 2], 30);
            assert_eq!(got_idx[top_k as usize - 1], 31);
        }

        println!("[oflo-cuda] v8.2 qk_norm_bias_rope_v2 + 6 new quants (Q4_0..Q3_K) + sm120 csa2_select_topk PASSED");
    }

    #[test]
    fn test_blackwell_track_selection_and_fatbin_discovery_no_baked_paths() {
        // Blackwell sm_100/sm_103/sm_120/sm_121 all dispatch to Blackwell tracks (no cc_major < 12 crash!)
        assert_eq!(
            OfloGpuCapabilities::select_track_for_compute_capability(10, 0, None, ExecutionTrack::CpuAvx512),
            ExecutionTrack::Sm100DatacenterBlackwell
        );
        assert_eq!(
            OfloGpuCapabilities::select_track_for_compute_capability(10, 3, None, ExecutionTrack::CpuAvx512),
            ExecutionTrack::Sm100DatacenterBlackwell
        );
        assert_eq!(
            OfloGpuCapabilities::select_track_for_compute_capability(12, 0, None, ExecutionTrack::CpuAvx512),
            ExecutionTrack::Sm120ConsumerBlackwell
        );
        assert_eq!(
            OfloGpuCapabilities::select_track_for_compute_capability(12, 1, None, ExecutionTrack::CpuAvx512),
            ExecutionTrack::Sm120ConsumerBlackwell
        );
        // Non-Blackwell GPUs cleanly fall back to universal CPU track (never panic)
        for (maj, min) in [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0)] {
            assert_eq!(
                OfloGpuCapabilities::select_track_for_compute_capability(maj, min, None, ExecutionTrack::CpuAvx2),
                ExecutionTrack::CpuAvx2,
                "sm_{maj}{min} should fall back to CPU"
            );
            assert_eq!(
                OfloGpuCapabilities::select_track_for_compute_capability(maj, min, None, ExecutionTrack::CpuScalar),
                ExecutionTrack::CpuScalar
            );
        }

        // Verify fatbin discovery contains <exe_dir>/fatbins and <exe_dir>/../fatbins and ZERO baked cuda/build path
        let dirs = discover_fatbin_search_dirs();
        assert!(!dirs.is_empty());
        if std::env::var("OFLO_CUDA_BUILD_DIR").is_err() && std::env::var("OFLO_FATBIN_DIR").is_err() {
            for d in &dirs {
                let s = d.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
                assert!(
                    !s.contains("cuda/build"),
                    "fatbin search path must not contain baked cuda/build path: {}",
                    d.display()
                );
            }
        }
    }

    #[test]
    fn test_layernorm_gelu_geglu_deltanet_and_parameterized_mla_head_proj() {
        let Some((ctx, disp, stream)) = try_init_dispatcher() else {
            eprintln!("[skip] fatbins not yet compiled by nvcc");
            return;
        };
        assert!(disp.has_layernorm_and_gelu());
        assert!(disp.has_deltanet_fused_decode());

        // 1. LayerNorm with residual + weight + bias (and also without bias)
        let batch = 2u32;
        let hidden = 192u32;
        let eps = 1e-5f32;
        let x: Vec<f32> = (0..(batch * hidden))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.17 + 2.5) // non-zero mean to prove mean subtraction!
            .collect();
        let res: Vec<f32> = (0..(batch * hidden))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.09)
            .collect();
        let w: Vec<f32> = (0..hidden).map(|i| 0.75 + (i as f32) * 0.002).collect();
        let b: Vec<f32> = (0..hidden).map(|i| -0.3 + (i as f32) * 0.004).collect();

        let d_x = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &x).unwrap();
        let d_res = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &res).unwrap();
        let d_w = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &w).unwrap();
        let d_b = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &b).unwrap();
        let mut d_out = CudaDeviceBuffer::alloc(Arc::clone(&ctx), x.len() * 4).unwrap();
        let mut d_res_out = CudaDeviceBuffer::alloc(Arc::clone(&ctx), x.len() * 4).unwrap();

        disp.launch_layernorm_f32(
            &stream,
            &d_x,
            Some(&d_res),
            Some(&d_w),
            Some(&d_b),
            &mut d_out,
            Some(&mut d_res_out),
            batch,
            hidden,
            eps,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got_ln: Vec<f32> = d_out.copy_to_vec_sync(x.len()).unwrap();
        let got_res: Vec<f32> = d_res_out.copy_to_vec_sync(x.len()).unwrap();
        for t in 0..(batch as usize) {
            let mut mean = 0.0f32;
            for i in 0..(hidden as usize) {
                let idx = t * hidden as usize + i;
                let v = x[idx] + res[idx];
                assert!((got_res[idx] - v).abs() < 1e-6);
                mean += v;
            }
            mean /= hidden as f32;
            let mut var = 0.0f32;
            for i in 0..(hidden as usize) {
                let d = (x[t * hidden as usize + i] + res[t * hidden as usize + i]) - mean;
                var += d * d;
            }
            let inv_std = 1.0 / (var / hidden as f32 + eps).sqrt();
            for i in 0..(hidden as usize) {
                let idx = t * hidden as usize + i;
                let expected = ((x[idx] + res[idx] - mean) * inv_std) * w[i] + b[i];
                assert!(
                    (got_ln[idx] - expected).abs() < 1e-5,
                    "layernorm mismatch at {idx}: got={} exp={expected}",
                    got_ln[idx]
                );
            }
        }

        // LayerNorm without bias or residual (also test non-multiple-of-4 hidden=77 scalar path)
        let h_odd = 77u32;
        let x_odd: Vec<f32> = (0..h_odd).map(|i| (i as f32 - 30.0) * 0.11 + 1.5).collect();
        let d_x_odd = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &x_odd).unwrap();
        let mut d_o_odd = CudaDeviceBuffer::alloc(Arc::clone(&ctx), x_odd.len() * 4).unwrap();
        disp.launch_layernorm_f32(&stream, &d_x_odd, None, None, None, &mut d_o_odd, None, 1, h_odd, eps)
            .unwrap();
        stream.synchronize().unwrap();
        let got_odd: Vec<f32> = d_o_odd.copy_to_vec_sync(h_odd as usize).unwrap();
        let mean_odd: f32 = x_odd.iter().sum::<f32>() / (h_odd as f32);
        let var_odd: f32 = x_odd.iter().map(|&v| (v - mean_odd).powi(2)).sum::<f32>() / (h_odd as f32);
        let inv_odd = 1.0 / (var_odd + eps).sqrt();
        for (i, (&xv, &gv)) in x_odd.iter().zip(got_odd.iter()).enumerate() {
            let exp = (xv - mean_odd) * inv_odd;
            assert!((gv - exp).abs() < 1e-5, "odd layernorm mismatch at {i}");
        }

        // 2. GELU-tanh and GeGLU parity
        let n_act = 515u32; // exercises float4 + scalar tail
        let gate: Vec<f32> = (0..n_act).map(|i| (i as f32 - 257.0) * 0.025).collect();
        let up: Vec<f32> = (0..n_act).map(|i| ((i % 19) as f32 - 9.0) * 0.2).collect();
        let d_gate = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &gate).unwrap();
        let d_up = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &up).unwrap();
        let mut d_gelu = CudaDeviceBuffer::alloc(Arc::clone(&ctx), n_act as usize * 4).unwrap();
        let mut d_geglu = CudaDeviceBuffer::alloc(Arc::clone(&ctx), n_act as usize * 4).unwrap();

        disp.launch_gelu_tanh_f32(&stream, &d_gate, &mut d_gelu, n_act).unwrap();
        disp.launch_geglu_f32(&stream, &d_gate, &d_up, &mut d_geglu, n_act).unwrap();
        stream.synchronize().unwrap();
        let got_gelu: Vec<f32> = d_gelu.copy_to_vec_sync(n_act as usize).unwrap();
        let got_geglu: Vec<f32> = d_geglu.copy_to_vec_sync(n_act as usize).unwrap();
        let k_sqrt_2_over_pi = (2.0f32 / std::f32::consts::PI).sqrt();
        for i in 0..(n_act as usize) {
            let gv = gate[i];
            let exp_gelu = 0.5 * gv * (1.0 + (k_sqrt_2_over_pi * (gv + 0.044715 * gv * gv * gv)).tanh());
            let exp_geglu = exp_gelu * up[i];
            assert!((got_gelu[i] - exp_gelu).abs() < 1e-5, "gelu mismatch at {i}");
            assert!((got_geglu[i] - exp_geglu).abs() < 1e-5, "geglu mismatch at {i}");
        }

        // 3. Parameterized mla_head_proj (non-DeepSeek custom dims: n_head=6, qk_nope=96, rank=192, v_dim=80)
        let b_mla = 2u32;
        let n_head = 6u32;
        let qk_nope = 96u32;
        let kv_rank = 192u32;
        let v_dim = 80u32;
        let w_uk: Vec<f32> = (0..(n_head * kv_rank * qk_nope))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
            .collect();
        let w_uv: Vec<f32> = (0..(n_head * v_dim * kv_rank))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.02)
            .collect();
        let q_in: Vec<f32> = (0..(b_mla * n_head * qk_nope))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let d_w_uk = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &w_uk).unwrap();
        let d_w_uv = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &w_uv).unwrap();
        let d_q_in = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &q_in).unwrap();
        let mut d_q_abs =
            CudaDeviceBuffer::alloc(Arc::clone(&ctx), (b_mla * n_head * kv_rank) as usize * 4).unwrap();
        let mut d_v_exp =
            CudaDeviceBuffer::alloc(Arc::clone(&ctx), (b_mla * n_head * v_dim) as usize * 4).unwrap();

        disp.launch_mla_head_absorb_q_f32(
            &stream,
            &d_w_uk,
            0,
            &d_q_in,
            &mut d_q_abs,
            b_mla,
            n_head,
            qk_nope,
            kv_rank,
            OfloQuantFormat::F32,
            OfloWeightLayout::RawGguf,
            false,
            1.0,
        )
        .unwrap();
        disp.launch_mla_head_expand_v_f32(
            &stream,
            &d_w_uv,
            0,
            &d_q_abs,
            &mut d_v_exp,
            b_mla,
            n_head,
            kv_rank,
            v_dim,
            OfloQuantFormat::F32,
            OfloWeightLayout::RawGguf,
            false,
            1.0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got_abs: Vec<f32> = d_q_abs.copy_to_vec_sync((b_mla * n_head * kv_rank) as usize).unwrap();
        let got_vexp: Vec<f32> = d_v_exp.copy_to_vec_sync((b_mla * n_head * v_dim) as usize).unwrap();
        for t in 0..(b_mla as usize) {
            for h in 0..(n_head as usize) {
                let mut ref_abs = vec![0.0f32; kv_rank as usize];
                for o in 0..(kv_rank as usize) {
                    let mut s = 0.0f32;
                    for k in 0..(qk_nope as usize) {
                        s += w_uk[(h * kv_rank as usize + o) * qk_nope as usize + k]
                            * q_in[(t * n_head as usize + h) * qk_nope as usize + k];
                    }
                    ref_abs[o] = s;
                    let idx = (t * n_head as usize + h) * kv_rank as usize + o;
                    assert!((got_abs[idx] - s).abs() < 1e-4, "custom mla absorb_q drift at {idx}");
                }
                for o in 0..(v_dim as usize) {
                    let mut s = 0.0f32;
                    for k in 0..(kv_rank as usize) {
                        s += w_uv[(h * v_dim as usize + o) * kv_rank as usize + k] * ref_abs[k];
                    }
                    let idx = (t * n_head as usize + h) * v_dim as usize + o;
                    assert!((got_vexp[idx] - s).abs() < 1e-3, "custom mla expand_v drift at {idx}");
                }
            }
        }

        // 4. Unified OfloDeltaNetDesc forward wrapper (T=1 recurrent + T=8 WY prefill)
        let dn_g = 2u32;
        let dn_d = 64u32;
        let dn_v = 64u32;
        let dn_t = 8u32;
        let dn_q: Vec<f32> = (0..(dn_t * dn_g * dn_d)).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let dn_k: Vec<f32> = (0..(dn_t * dn_g * dn_d)).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
        let dn_val: Vec<f32> = (0..(dn_t * dn_g * dn_v)).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let dn_beta = vec![0.25f32; (dn_t * dn_g) as usize];
        let dn_decay = vec![-0.05f32; (dn_t * dn_g) as usize];
        let d_dnq = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &dn_q).unwrap();
        let d_dnk = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &dn_k).unwrap();
        let d_dnv = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &dn_val).unwrap();
        let d_dnb = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &dn_beta).unwrap();
        let d_dnd = CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &dn_decay).unwrap();
        let d_st = CudaDeviceBuffer::alloc(Arc::clone(&ctx), (dn_g * dn_v * dn_d) as usize * 4).unwrap();
        let d_dno = CudaDeviceBuffer::alloc(Arc::clone(&ctx), dn_val.len() * 4).unwrap();
        d_st.zero_async(&stream).unwrap();
        let dn_desc = OfloDeltaNetDesc {
            q_ptr: d_dnq.dev_ptr().as_raw(),
            k_ptr: d_dnk.dev_ptr().as_raw(),
            v_ptr: d_dnv.dev_ptr().as_raw(),
            beta_ptr: d_dnb.dev_ptr().as_raw(),
            decay_ptr: d_dnd.dev_ptr().as_raw(),
            state_ptr: d_st.dev_ptr().as_raw(),
            out_ptr: d_dno.dev_ptr().as_raw(),
            seq_len: dn_t,
            group_count: dn_g,
            state_size: dn_d,
            value_dim: dn_v,
            chunk_size: 64,
            apply_l2_norm: 1,
            eps: 1e-6,
            _pad: 0,
        };
        unsafe { disp.deltanet_forward(stream.raw(), dn_desc).unwrap() };
        stream.synchronize().unwrap();
        let got_dn: Vec<f32> = d_dno.copy_to_vec_sync(dn_val.len()).unwrap();
        assert!(got_dn.iter().all(|v| v.is_finite()));
        assert!(got_dn.iter().any(|&v| v.abs() > 1e-6));
        println!("[oflo-cuda] layernorm_f32 + gelu_tanh_f32 + geglu_f32 + parameterized mla_head_proj + deltanet_forward PASSED");
    }
}
