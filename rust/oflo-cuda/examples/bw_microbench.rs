//! Pre-Wave-1 Real RTX 5080 Blackwell (`sm_120`) Silicon Microbenchmark Harness.
//!
//! Measures real hardware CUDA-event timings (10 warmup + 50 timed iters, median + p95):
//! 1. Out-of-L2 (`>= 256 MiB`, exceeding 64 MiB L2) decode GEMV GDDR7 GB/s across all core quants
//! 2. Tensor Core prefill GEMM TFLOPS (`M=512, 2048`: BF16 fused-dequant Q4_K, FP8, native MXFP4)
//! 3. Gated DeltaNet SSM WY chunked prefill (`T=512, 2048`) vs recurrent decode (Qwen4 30-layer)
//! 4. FlashAttention Qwen4 shape (`head_dim=256, n_head=16, n_kv=2`) prefill & Split-KV decode
//! 5. Live RTX 5080 <-> Ryzen 7 9800X3D cached `CudaMailbox` round-trip latency (us, p50/p95)

use oflo_cuda::abi::{OFLO_CACHE_MISS_SENTINEL, OFLO_MAILBOX_MAX_BATCH, OFLO_MAILBOX_MAX_MISSES};
use oflo_cuda::{
    CudaContext, CudaDeviceBuffer, CudaDevicePtr, CudaEvent, CudaMailbox, CudaStream,
    KernelDispatcher, KernelLibrary, OfloActivationDtype, OfloFlashAttnDesc, OfloGemmDesc,
    OfloGemvDesc, OfloKvDtype, OfloQuantFormat, OfloWeightLayout,
};
use std::sync::Arc;
use std::time::Instant;

const WARMUP: usize = 10;
const ITERS: usize = 50;
const RTX5080_PEAK_GBPS: f64 = 960.0;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn time_gpu_ms<F>(
    ctx: &Arc<CudaContext>,
    stream: &CudaStream,
    warmup: usize,
    iters: usize,
    mut launch: F,
) -> (f64, f64)
where
    F: FnMut(),
{
    let ev_start = CudaEvent::new(Arc::clone(ctx), true).expect("start event");
    let ev_end = CudaEvent::new(Arc::clone(ctx), true).expect("end event");

    for _ in 0..warmup {
        launch();
    }
    stream.synchronize().expect("warmup sync");

    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        stream.record_event(&ev_start).unwrap();
        launch();
        stream.record_event(&ev_end).unwrap();
        ev_end.synchronize().unwrap();
        samples.push(ev_end.elapsed_ms_since(&ev_start).unwrap() as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    (percentile(&samples, 0.50), percentile(&samples, 0.95))
}

fn bench_gemv_out_of_l2(ctx: &Arc<CudaContext>, disp: &KernelDispatcher, stream: &CudaStream) {
    println!("\n=== 1. Out-of-L2 Decode GEMV GDDR7 Bandwidth (>= 256 MiB weights, K=4096) ===");
    println!(
        "{:<8} {:>12} {:>9} {:>10} {:>10} {:>10} {:>8}",
        "Quant", "Shape(N,K)", "MiB", "p50 (ms)", "p95 (ms)", "GB/s", "%960GB/s"
    );

    let cols = 4096u32;
    let target_bytes: u64 = 256 * 1024 * 1024; // 256 MiB > 64 MiB L2

    let x = vec![0.01f32; cols as usize];
    let d_x = CudaDeviceBuffer::from_slice_sync(Arc::clone(ctx), &x).unwrap();

    let formats: &[(&str, OfloQuantFormat, bool)] = &[
        ("Q4_K", OfloQuantFormat::Q4K, false),
        ("Q5_K", OfloQuantFormat::Q5K, false),
        ("IQ4_XS", OfloQuantFormat::IQ4XS, false),
        ("IQ3_S", OfloQuantFormat::IQ3S, true),
        ("IQ4_NL", OfloQuantFormat::IQ4NL, false),
        ("Q8_0", OfloQuantFormat::Q8_0, false),
        ("MXFP4", OfloQuantFormat::MXFP4, false),
    ];

    for &(name, qfmt, use_iq) in formats {
        let tk = qfmt.tile128_k() as u64;
        let tbytes = qfmt.tile128_bytes() as u64;
        let k_tiles = (cols as u64) / tk;
        let bytes_per_32rows = k_tiles * tbytes;
        let row_tiles = target_bytes.div_ceil(bytes_per_32rows);
        let rows = (row_tiles * 32) as u32;
        let total_w_bytes = (row_tiles * bytes_per_32rows) as usize;

        let d_w = CudaDeviceBuffer::alloc(Arc::clone(ctx), total_w_bytes).unwrap();
        d_w.zero_async(stream).unwrap();
        let d_y = CudaDeviceBuffer::alloc(Arc::clone(ctx), rows as usize * 4).unwrap();
        stream.synchronize().unwrap();

        let desc = OfloGemvDesc {
            weight_ptr: d_w.dev_ptr().as_raw(),
            x_ptr: d_x.dev_ptr().as_raw(),
            y_ptr: d_y.dev_ptr().as_raw(),
            rows,
            cols,
            quant_format: qfmt as u16,
            weight_layout: OfloWeightLayout::Tile128Soa as u8,
            x_dtype: OfloActivationDtype::F32 as u8,
            y_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            scale: 1.0,
            _pad2: 0,
        };

        let (p50, p95) = time_gpu_ms(ctx, stream, WARMUP, ITERS, || unsafe {
            if use_iq {
                disp.gemv_iq(stream.raw(), desc).unwrap();
            } else {
                disp.gemv(stream.raw(), desc).unwrap();
            }
        });

        let total_io_bytes = (total_w_bytes + cols as usize * 4 + rows as usize * 4) as f64;
        let gbps = total_io_bytes / (p50 * 1e6);
        let pct = (gbps / RTX5080_PEAK_GBPS) * 100.0;
        println!(
            "{:<8} {:>12} {:>9.1} {:>10.3} {:>10.3} {:>10.1} {:>7.1}%",
            name,
            format!("{rows}x{cols}"),
            total_w_bytes as f64 / (1024.0 * 1024.0),
            p50,
            p95,
            gbps,
            pct
        );
    }
}

fn bench_gemm_prefill(ctx: &Arc<CudaContext>, disp: &KernelDispatcher, stream: &CudaStream) {
    println!("\n=== 2. Blackwell sm_120 Tensor Core Prefill GEMM (N=4096, K=2048) ===");
    println!(
        "{:<24} {:>6} {:>10} {:>10} {:>10}",
        "Kernel", "M", "p50 (ms)", "p95 (ms)", "TFLOPS"
    );

    let n = 4096u32;
    let k = 2048u32;
    let max_m = 2048u32;

    // BF16 fused-dequant Q4_K Tile128
    let q4k_bytes = ((n as usize / 32) * (k as usize / 256)) * 4608;
    let d_w_q4k = CudaDeviceBuffer::alloc(Arc::clone(ctx), q4k_bytes).unwrap();
    d_w_q4k.zero_async(stream).unwrap();
    let d_a_f32 = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_m * k) as usize * 4).unwrap();
    d_a_f32.zero_async(stream).unwrap();
    let d_c_f32 = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_m * n) as usize * 4).unwrap();

    // FP8 E4M3 buffers
    let d_w_fp8 = CudaDeviceBuffer::alloc(Arc::clone(ctx), (n * k) as usize).unwrap();
    d_w_fp8.zero_async(stream).unwrap();
    let d_a_fp8 = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_m * k) as usize).unwrap();
    d_a_fp8.zero_async(stream).unwrap();

    // Native MXFP4 buffers (17 B per 32 elems)
    let d_w_mxf4 = CudaDeviceBuffer::alloc(Arc::clone(ctx), (n as usize) * (k as usize / 32) * 17).unwrap();
    d_w_mxf4.zero_async(stream).unwrap();
    let d_a_mxf4 = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_m as usize) * (k as usize / 32) * 17).unwrap();
    d_a_mxf4.zero_async(stream).unwrap();
    stream.synchronize().unwrap();

    for &m in &[512u32, 2048u32] {
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);

        let desc_bf16 = OfloGemmDesc {
            weight_ptr: d_w_q4k.dev_ptr().as_raw(),
            a_ptr: d_a_f32.dev_ptr().as_raw(),
            c_ptr: d_c_f32.dev_ptr().as_raw(),
            m,
            n,
            k,
            quant_format: OfloQuantFormat::Q4K as u16,
            weight_layout: OfloWeightLayout::Tile128Soa as u8,
            a_dtype: OfloActivationDtype::F32 as u8,
            c_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            alpha: 1.0,
            beta: 0.0,
        };
        let (p50, p95) = time_gpu_ms(ctx, stream, WARMUP, ITERS, || unsafe {
            disp.gemm_bf16_mma(stream.raw(), desc_bf16).unwrap();
        });
        println!(
            "{:<24} {:>6} {:>10.3} {:>10.3} {:>10.2}",
            "BF16 fused-deq (Q4_K)",
            m,
            p50,
            p95,
            flops / (p50 * 1e9)
        );

        let desc_fp8 = OfloGemmDesc {
            weight_ptr: d_w_fp8.dev_ptr().as_raw(),
            a_ptr: d_a_fp8.dev_ptr().as_raw(),
            c_ptr: d_c_f32.dev_ptr().as_raw(),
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
        let (p50, p95) = time_gpu_ms(ctx, stream, WARMUP, ITERS, || unsafe {
            disp.gemm_fp8_mma(stream.raw(), desc_fp8).unwrap();
        });
        println!(
            "{:<24} {:>6} {:>10.3} {:>10.3} {:>10.2}",
            "FP8 E4M3 m16n8k32",
            m,
            p50,
            p95,
            flops / (p50 * 1e9)
        );

        let (p50, p95) = time_gpu_ms(ctx, stream, WARMUP, ITERS, || unsafe {
            disp.gemm_mxfp4_native_mma(
                stream.raw(),
                d_a_mxf4.dev_ptr(),
                d_w_mxf4.dev_ptr(),
                d_c_f32.dev_ptr(),
                m,
                n,
                k,
            )
            .unwrap();
        });
        println!(
            "{:<24} {:>6} {:>10.3} {:>10.3} {:>10.2}",
            "MXFP4 m16n8k64 sm120a",
            m,
            p50,
            p95,
            flops / (p50 * 1e9)
        );
    }
}

fn bench_deltanet_ssm(ctx: &Arc<CudaContext>, disp: &KernelDispatcher, stream: &CudaStream) {
    println!("\n=== 3. Gated DeltaNet SSM (Qwen4: 16 groups, 128x128 state, 30 layers) ===");
    println!(
        "{:<26} {:>6} {:>11} {:>11} {:>12}",
        "Mode", "SeqT", "1L p50 (ms)", "1L p95 (ms)", "30L est (ms)"
    );

    let groups = 16u32;
    let state_sz = 128u32;
    let val_dim = 128u32;
    let max_t = 2048u32;

    let d_q = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_t * groups * state_sz) as usize * 4).unwrap();
    let d_k = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_t * groups * state_sz) as usize * 4).unwrap();
    let d_v = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_t * groups * val_dim) as usize * 4).unwrap();
    let d_beta = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_t * groups) as usize * 4).unwrap();
    let d_decay = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_t * groups) as usize * 4).unwrap();
    let d_state = CudaDeviceBuffer::alloc(Arc::clone(ctx), (groups * val_dim * state_sz) as usize * 4).unwrap();
    let d_out = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_t * groups * val_dim) as usize * 4).unwrap();
    for b in [&d_q, &d_k, &d_v, &d_beta, &d_decay, &d_state] {
        b.zero_async(stream).unwrap();
    }
    stream.synchronize().unwrap();

    // Decode T=1
    let (p50, p95) = time_gpu_ms(ctx, stream, WARMUP, ITERS, || unsafe {
        disp.deltanet_recurrent_decode(
            stream.raw(),
            d_q.dev_ptr(),
            d_k.dev_ptr(),
            d_v.dev_ptr(),
            d_beta.dev_ptr(),
            d_decay.dev_ptr(),
            d_state.dev_ptr(),
            d_out.dev_ptr(),
            1,
            groups,
            state_sz,
            val_dim,
            1,
            1e-6,
        )
        .unwrap();
    });
    println!(
        "{:<26} {:>6} {:>11.4} {:>11.4} {:>12.3}",
        "Recurrent decode (T=1)",
        1,
        p50,
        p95,
        p50 * 30.0
    );

    // WY chunked prefill T=512, 2048 vs serial recurrent baseline at T=512
    for &t in &[512u32, 2048u32] {
        let (p50, p95) = time_gpu_ms(ctx, stream, 5, 20, || unsafe {
            disp.deltanet_wy_prefill(
                stream.raw(),
                d_q.dev_ptr(),
                d_k.dev_ptr(),
                d_v.dev_ptr(),
                d_beta.dev_ptr(),
                d_decay.dev_ptr(),
                d_state.dev_ptr(),
                d_out.dev_ptr(),
                t,
                groups,
                state_sz,
                val_dim,
                1,
                1e-6,
            )
            .unwrap();
        });
        println!(
            "{:<26} {:>6} {:>11.3} {:>11.3} {:>12.2}",
            "WY chunked prefill (C=64)",
            t,
            p50,
            p95,
            p50 * 30.0
        );
    }

    let (p50_rec512, p95_rec512) = time_gpu_ms(ctx, stream, 3, 10, || unsafe {
        disp.deltanet_recurrent_decode(
            stream.raw(),
            d_q.dev_ptr(),
            d_k.dev_ptr(),
            d_v.dev_ptr(),
            d_beta.dev_ptr(),
            d_decay.dev_ptr(),
            d_state.dev_ptr(),
            d_out.dev_ptr(),
            512,
            groups,
            state_sz,
            val_dim,
            1,
            1e-6,
        )
        .unwrap();
    });
    println!(
        "{:<26} {:>6} {:>11.3} {:>11.3} {:>12.2}",
        "Recurrent serial (T=512)",
        512,
        p50_rec512,
        p95_rec512,
        p50_rec512 * 30.0
    );
}

fn bench_flash_attn_qwen4(ctx: &Arc<CudaContext>, disp: &KernelDispatcher, stream: &CudaStream) {
    println!("\n=== 4. FlashAttention Qwen4 (head_dim=256, n_head=16, n_kv=2, FP16 paged KV) ===");
    println!(
        "{:<26} {:>7} {:>7} {:>10} {:>10} {:>12}",
        "Mode", "Q_len", "KV_len", "p50 (ms)", "p95 (ms)", "10L est (ms)"
    );

    let n_head = 16u32;
    let n_kv = 2u32;
    let head_dim = 256u32;
    let page_tokens = 16u32;
    let max_kv = 32768u32;
    let max_pages = max_kv / page_tokens;
    let max_q = 2048u32;
    let max_splits = 32u32;

    let kv_elems = (max_kv * n_kv * head_dim) as usize;
    let d_k = CudaDeviceBuffer::alloc(Arc::clone(ctx), kv_elems * 2).unwrap();
    let d_v = CudaDeviceBuffer::alloc(Arc::clone(ctx), kv_elems * 2).unwrap();
    let page_table: Vec<u32> = (0..max_pages).collect();
    let d_pt = CudaDeviceBuffer::from_slice_sync(Arc::clone(ctx), &page_table).unwrap();
    let d_q = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_q * n_head * head_dim) as usize * 4).unwrap();
    let d_out = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_q * n_head * head_dim) as usize * 4).unwrap();
    let d_po = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_splits * n_head * head_dim) as usize * 4).unwrap();
    let d_pl = CudaDeviceBuffer::alloc(Arc::clone(ctx), (max_splits * n_head * 2) as usize * 4).unwrap();
    for b in [&d_k, &d_v, &d_q] {
        b.zero_async(stream).unwrap();
    }
    stream.synchronize().unwrap();

    // Prefill T=512, 2048
    for &t in &[512u32, 2048u32] {
        let desc = OfloFlashAttnDesc {
            q_ptr: d_q.dev_ptr().as_raw(),
            k_cache_ptr: d_k.dev_ptr().as_raw(),
            v_cache_ptr: d_v.dev_ptr().as_raw(),
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: d_pt.dev_ptr().as_raw(),
            out_ptr: d_out.dev_ptr().as_raw(),
            split_partial_o_ptr: d_po.dev_ptr().as_raw(),
            split_partial_lse_ptr: d_pl.dev_ptr().as_raw(),
            q_len: t,
            kv_len: t,
            start_pos: 0,
            n_head,
            n_kv,
            head_dim,
            page_tokens,
            n_splits: 1,
            sliding_window: 0,
            scale: 1.0 / (head_dim as f32).sqrt(),
            logit_softcap: 0.0,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };
        let (p50, p95) = time_gpu_ms(ctx, stream, 5, 20, || unsafe {
            disp.flash_attn_prefill(stream.raw(), desc).unwrap();
        });
        println!(
            "{:<26} {:>7} {:>7} {:>10.3} {:>10.3} {:>12.2}",
            "Causal prefill",
            t,
            t,
            p50,
            p95,
            p50 * 10.0
        );
    }

    // Split-KV Paged Decode ctx=4096, 32768
    for &(kv_len, n_splits) in &[(4096u32, 16u32), (32768u32, 32u32)] {
        let desc = OfloFlashAttnDesc {
            q_ptr: d_q.dev_ptr().as_raw(),
            k_cache_ptr: d_k.dev_ptr().as_raw(),
            v_cache_ptr: d_v.dev_ptr().as_raw(),
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: d_pt.dev_ptr().as_raw(),
            out_ptr: d_out.dev_ptr().as_raw(),
            split_partial_o_ptr: d_po.dev_ptr().as_raw(),
            split_partial_lse_ptr: d_pl.dev_ptr().as_raw(),
            q_len: 1,
            kv_len,
            start_pos: kv_len - 1,
            n_head,
            n_kv,
            head_dim,
            page_tokens,
            n_splits,
            sliding_window: 0,
            scale: 1.0 / (head_dim as f32).sqrt(),
            logit_softcap: 0.0,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };
        let (p50, p95) = time_gpu_ms(ctx, stream, WARMUP, ITERS, || unsafe {
            disp.flash_attn_decode_splitkv(stream.raw(), desc).unwrap();
        });
        println!(
            "{:<26} {:>7} {:>7} {:>10.4} {:>10.4} {:>12.3}",
            format!("Split-KV decode (sp={n_splits})"),
            1,
            kv_len,
            p50,
            p95,
            p50 * 10.0
        );
    }
}

fn bench_cached_mailbox_roundtrip(
    ctx: &Arc<CudaContext>,
    disp: &KernelDispatcher,
    stream: &CudaStream,
) {
    println!("\n=== 5. Live RTX 5080 <-> Ryzen 7 9800X3D Cached CudaMailbox Round-Trip ===");
    let hidden = 2048usize; // Exact Qwen4 embedding_length
    let n_experts = 256u32;
    let top_k = 8u32;

    let mut cache_dir = vec![OFLO_CACHE_MISS_SENTINEL; n_experts as usize];
    for (e, slot) in cache_dir.iter_mut().enumerate().take(172) {
        *slot = e as u32;
    }
    let mut logits = vec![-5.0f32; n_experts as usize];
    for &e in &[1usize, 5, 10, 20, 30, 40, 200, 210] {
        logits[e] = 4.0;
    }

    let d_logits = CudaDeviceBuffer::from_slice_sync(Arc::clone(ctx), &logits).unwrap();
    let d_cdir = CudaDeviceBuffer::from_slice_sync(Arc::clone(ctx), &cache_dir).unwrap();
    let d_act = CudaDeviceBuffer::alloc(Arc::clone(ctx), hidden * 4).unwrap();
    let d_hot = CudaDeviceBuffer::alloc(Arc::clone(ctx), hidden * 4).unwrap();
    let d_out = CudaDeviceBuffer::alloc(Arc::clone(ctx), hidden * 4).unwrap();
    let d_hids = CudaDeviceBuffer::alloc(Arc::clone(ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
    let d_hslots = CudaDeviceBuffer::alloc(Arc::clone(ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
    let d_hmasks = CudaDeviceBuffer::alloc(Arc::clone(ctx), OFLO_MAILBOX_MAX_MISSES * 4).unwrap();
    let d_hw = CudaDeviceBuffer::alloc(
        Arc::clone(ctx),
        OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH * 4,
    )
    .unwrap();
    let d_hcnt = CudaDeviceBuffer::alloc(Arc::clone(ctx), 4).unwrap();
    for b in [&d_act, &d_hot] {
        b.zero_async(stream).unwrap();
    }
    stream.synchronize().unwrap();

    let mailbox = Arc::new(CudaMailbox::new(Arc::clone(ctx), 1, hidden).unwrap());
    mailbox.reset();

    let total_steps = (WARMUP + ITERS) as u64;
    let mb_worker = Arc::clone(&mailbox);
    let worker = std::thread::spawn(move || {
        let mut last = 0u64;
        while last < total_steps {
            if let Some(req) = mb_worker.wait_request_spin(last, None) {
                last = req.seq;
                mb_worker.publish_ack(req.seq, 0, 0b11, &[]);
            } else {
                break;
            }
        }
    });

    let ev_start = CudaEvent::new(Arc::clone(ctx), true).unwrap();
    let ev_end = CudaEvent::new(Arc::clone(ctx), true).unwrap();

    let mut gpu_us = Vec::with_capacity(ITERS);
    let mut wall_us = Vec::with_capacity(ITERS);

    for step in 1..=total_steps {
        let t0 = Instant::now();
        stream.record_event(&ev_start).unwrap();
        unsafe {
            disp.moe_router_mailbox(
                stream.raw(),
                d_logits.dev_ptr(),
                CudaDevicePtr::null(),
                d_cdir.dev_ptr(),
                d_act.dev_ptr(),
                mailbox.activation_in_dev_ptr(),
                d_hids.dev_ptr(),
                d_hslots.dev_ptr(),
                d_hmasks.dev_ptr(),
                d_hw.dev_ptr(),
                d_hcnt.dev_ptr(),
                mailbox.control_block_dev_ptr(),
                0,
                1,
                hidden as u32,
                n_experts,
                top_k,
                0,
                1,
                1.0,
                step,
            )
            .unwrap();
            disp.mailbox_wait_ack(stream.raw(), mailbox.control_block_dev_ptr(), step, 0)
                .unwrap();
            disp.mailbox_epilogue_merge(
                stream.raw(),
                mailbox.control_block_dev_ptr(),
                CudaDevicePtr::null(),
                d_hot.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                d_out.dev_ptr(),
                hidden as u32,
                step,
                0,
            )
            .unwrap();
        }
        stream.record_event(&ev_end).unwrap();
        ev_end.synchronize().unwrap();
        let w = t0.elapsed().as_secs_f64() * 1e6;
        let g = (ev_end.elapsed_ms_since(&ev_start).unwrap() as f64) * 1e3;
        if step as usize > WARMUP {
            gpu_us.push(g);
            wall_us.push(w);
        }
    }

    mailbox.request_shutdown();
    worker.join().unwrap();

    gpu_us.sort_by(|a, b| a.total_cmp(b));
    wall_us.sort_by(|a, b| a.total_cmp(b));
    println!(
        "256E top-8 router + GPU->Host->GPU cached mailbox + epilogue (d=2048):\n  GPU event latency : p50 = {:.2} us, p95 = {:.2} us\n  Wall-clock (+sync): p50 = {:.2} us, p95 = {:.2} us",
        percentile(&gpu_us, 0.50),
        percentile(&gpu_us, 0.95),
        percentile(&wall_us, 0.50),
        percentile(&wall_us, 0.95)
    );
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA context");
    let props = ctx.props();
    println!(
        "=== Oflo v8 Pre-Wave-1 Silicon Microbenchmark ===\nGPU: {} (cc {}.{}, {:?}, {} SMs, {} MiB VRAM, {} KiB persist L2)",
        props.name,
        props.cc_major,
        props.cc_minor,
        props.arch,
        props.sm_count,
        props.total_vram_bytes / (1024 * 1024),
        props.persisting_l2_max_bytes / 1024
    );

    let lib = KernelLibrary::load_default(Arc::clone(&ctx)).expect("load AOT fatbins");
    println!(
        "Loaded {} fatbin modules ({} resolved symbols) via pure nvcuda.dll Driver API.",
        lib.module_count(),
        lib.resolved_symbol_count()
    );
    let disp = KernelDispatcher::new(Arc::clone(&ctx), lib);
    let stream = CudaStream::new(Arc::clone(&ctx)).expect("stream");

    bench_gemv_out_of_l2(&ctx, &disp, &stream);
    bench_gemm_prefill(&ctx, &disp, &stream);
    bench_deltanet_ssm(&ctx, &disp, &stream);
    bench_flash_attn_qwen4(&ctx, &disp, &stream);
    bench_cached_mailbox_roundtrip(&ctx, &disp, &stream);
}
