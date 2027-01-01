//! `oflo-bw`: Single-Copy `OfloTile128` Repacker, Content-Addressed Atomic `OFLOBW01` Cache,
//! Windows 11 `IoRing` + `OVERLAPPED` DirectIO NVMe Backend, and Zero-Repack PLE/Engram Prefetcher.
//!
//! Strictly acyclic: depends ONLY on `oflo-tensor` and `oflo-gguf` (NEVER `oflo-cuda` or `oflo-cpu`).

pub mod cache;
pub mod engram_ple;
pub mod format;
pub mod multi_shard_expert;
pub mod nvme_ioring;
pub mod nvme_overlapped;
pub mod repack_tile128;

pub use cache::{
    is_verbatim_lookup_tensor, quarantine_corrupt_cache, CacheRecoveryKind, CacheRecoveryReport,
    OfloBwCache, OfloBwCacheConfig, OfloBwFile, SyntheticExpertInput, SyntheticTensorInput,
};
pub use engram_ple::{LookupTableSpec, PleEngramPrefetcher, PrefetchedLookupBatch};
pub use format::{
    crc32c, OfloBwDirectory, OfloBwExpertSlice, OfloBwHeader, OfloBwLookupEntry,
    OfloBwTensorEntry, TargetSmTrack, OFLO_BW_FLAG_EXPERT_SLAB_4K, OFLO_BW_FLAG_TILE128_SOA,
    OFLO_BW_FLAG_VERBATIM_LOOKUPS, OFLO_BW_HEADER_SECTOR_BYTES, OFLO_BW_MAGIC, OFLO_BW_VERSION,
};
pub use multi_shard_expert::{
    IoRingBatchStats, IoRingMultiShardExpertReader, MultiShardExpertReaderConfig, ShardReadRequest,
    DEFAULT_EXPERT_SLAB_BYTES, DEFAULT_EXPERT_SLAB_COUNT, MAX_EXPERT_SLAB_COUNT,
};
pub use nvme_ioring::{
    bg_warm_qd_cap, capabilities as ioring_capabilities, is_available as ioring_is_available,
    IoRingCapabilities, IoRingConfig, IoRingDirectIoReader, IoRingPriority, IoRingStats,
    PrioritizedIoSpan, RegisteredSlabDesc, RegisteredSlabRing,
};
pub use nvme_overlapped::{
    AlignedIoBuffer, DirectIoBackendKind, NvmeDirectReader, OverlappedDirectIoReader,
};
pub use repack_tile128::{
    dequant_tile128_matrix, pack_expert_slab_4k, repack_raw_gguf_to_tile128,
    unpack_tile128_to_raw_gguf, OFLO_TILE_ROWS,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum BwError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("GGUF error: {0}")]
    Gguf(#[from] oflo_gguf::GgufError),
    #[error("invalid OFLOBW01 magic: {0:?}")]
    InvalidMagic([u8; 8]),
    #[error("unsupported OFLOBW01 version {0}")]
    UnsupportedVersion(u32),
    #[error("corrupt OFLOBW01 header: {0}")]
    CorruptHeader(String),
    #[error("corrupt OFLOBW01 directory: {0}")]
    CorruptDirectory(String),
    #[error("CRC32C mismatch for {what}: expected {expected:#010x}, actual {actual:#010x}")]
    ChecksumMismatch {
        what: String,
        expected: u32,
        actual: u32,
    },
    #[error("invalid shape or buffer size: {0}")]
    InvalidShape(String),
    #[error("tensor or expert not found: {0}")]
    TensorNotFound(String),
    #[error("DirectIO/IoRing error: {0}")]
    DirectIo(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use oflo_tensor::{QuantFormat, TensorFileSpan};
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;

    #[test]
    fn test_direct_io_ioring_and_overlapped_temp_file_byte_exact() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("direct_io_test.bin");

        // Create a 1 MiB deterministic file (256 x 4 KiB sectors)
        let total = 1024 * 1024usize;
        let mut payload = vec![0u8; total];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 131 + (i >> 8) * 17) & 0xFF) as u8;
        }
        {
            let mut f = File::create(&path).expect("create");
            f.write_all(&payload).expect("write");
            f.sync_all().expect("sync");
        }

        // Test OVERLAPPED DirectIO explicitly
        let ov_reader = NvmeDirectReader::open_with_preference(&path, 32, false)
            .expect("open OVERLAPPED DirectIO");
        assert_eq!(ov_reader.file_len(), total as u64);

        let spans = vec![
            TensorFileSpan::new(0, 0, 4096),
            TensorFileSpan::new(0, 7777, 13_579),
            TensorFileSpan::new(0, 524_288 + 123, 65_536),
        ];
        for &sp in &spans {
            let got = ov_reader.read_logical_span(sp).expect("OVERLAPPED read");
            let off = sp.byte_offset as usize;
            let len = sp.byte_len as usize;
            assert_eq!(got, &payload[off..off + len]);
        }

        // Test Win11 IoRing explicitly when available on host
        if ioring_is_available() {
            let caps = ioring_capabilities().expect("IoRing caps");
            println!(
                "[oflo-bw] Win11 IoRing capabilities: max_ver={} max_sq={} max_cq={} flags={:#x}",
                caps.max_version,
                caps.max_submission_queue_size,
                caps.max_completion_queue_size,
                caps.feature_flags
            );
            let ring_reader = NvmeDirectReader::open_with_preference(&path, 32, true)
                .expect("open IoRing DirectIO");
            assert_eq!(ring_reader.backend_kind(), DirectIoBackendKind::Win11IoRing);

            let dio_spans: Vec<_> = (0..16u64)
                .map(|i| TensorFileSpan::new(0, i * 65_536, 65_536).to_direct_io_span())
                .collect();
            let mut bufs: Vec<_> = dio_spans
                .iter()
                .map(|d| AlignedIoBuffer::alloc_4k(d.aligned_len as usize).unwrap())
                .collect();
            let read_lens = ring_reader
                .read_spans_batch(&dio_spans, &mut bufs)
                .expect("IoRing batch read");
            for (i, (buf, &n)) in bufs.iter().zip(read_lens.iter()).enumerate() {
                assert_eq!(n, 65_536);
                let off = i * 65_536;
                assert_eq!(&buf.as_slice()[..65_536], &payload[off..off + 65_536]);
            }
            assert_eq!(ring_reader.total_ops_completed(), 16);
        }

        // Verify PLE/Engram prefetcher coalesces adjacent rows cleanly
        let reader = Arc::new(NvmeDirectReader::open(&path, 32).expect("open reader"));
        let row_bytes = QuantFormat::IQ4NL.raw_row_bytes(128); // 72 bytes per row (exact Qwen4 PLE!)
        let rows = (total as u64 - 4096) / row_bytes;
        let spec = LookupTableSpec::new(
            "per_layer_token_embd.weight",
            QuantFormat::IQ4NL,
            rows,
            128,
            TensorFileSpan::new(0, 4096, rows * row_bytes),
        )
        .unwrap();
        let prefetcher = PleEngramPrefetcher::new(spec, reader);
        let batch = prefetcher
            .prefetch_rows_batch(&[0, 1, 2, 100, 101, 5000], 64 * 1024)
            .expect("prefetch batch");
        assert!(batch.coalesced_io_ops <= 3, "expected sector coalescing");
        for &r in &[0u64, 1, 2, 100, 101, 5000] {
            let off = (4096 + r * row_bytes) as usize;
            assert_eq!(
                batch.get_row(r).unwrap(),
                &payload[off..off + row_bytes as usize]
            );
        }
    }

    #[test]
    fn test_live_nvme_direct_io_on_real_qwen4_ple_shard() {
        let Ok(shard1_str) = std::env::var("OFLO_TEST_PLE_SHARD") else {
            return;
        };
        let shard1 = Path::new(&shard1_str);
        if !shard1.exists() {
            eprintln!("[skip] PLE shard not present at {}", shard1.display());
            return;
        }

        let reader = Arc::new(NvmeDirectReader::open(shard1, 32).expect("open real PLE shard"));
        println!(
            "[oflo-bw] Live DirectIO backend on D: NVMe = {} (file={} MiB)",
            reader.backend_name(),
            reader.file_len() / (1024 * 1024)
        );

        // Read 32 x 256 KiB = 8 MiB batch via DirectIO/IoRing and compare first & last spans
        // byte-for-byte against std::fs::File!
        let chunk_sz = 256 * 1024u64;
        let dio_spans: Vec<_> = (0..32u64)
            .map(|i| TensorFileSpan::new(1, 4096 + i * chunk_sz, chunk_sz).to_direct_io_span())
            .collect();
        let mut bufs: Vec<_> = dio_spans
            .iter()
            .map(|d| AlignedIoBuffer::alloc_4k(d.aligned_len as usize).unwrap())
            .collect();

        let t0 = Instant::now();
        let lens = reader
            .read_spans_batch(&dio_spans, &mut bufs)
            .expect("live NVMe batch read");
        let dt = t0.elapsed().as_secs_f64();
        let total_b: usize = lens.iter().sum();
        assert_eq!(total_b, 32 * chunk_sz as usize);
        println!(
            "[oflo-bw] Live DirectIO D: NVMe read {} MiB in {:.3} ms ({:.2} GB/s)",
            total_b / (1024 * 1024),
            dt * 1e3,
            (total_b as f64) / dt / 1e9
        );

        // Byte-exact comparison against standard File::read at first & last span
        let mut f = File::open(shard1).unwrap();
        for &check_i in &[0usize, 31] {
            let mut ref_buf = vec![0u8; chunk_sz as usize];
            f.seek(SeekFrom::Start(dio_spans[check_i].sector_offset_4k))
                .unwrap();
            f.read_exact(&mut ref_buf).unwrap();
            assert_eq!(
                &bufs[check_i].as_slice()[..chunk_sz as usize],
                ref_buf.as_slice(),
                "DirectIO vs std::fs::File byte mismatch on chunk {check_i}"
            );
        }
    }

    #[test]
    fn test_live_qwen4_real_expert_slab_repack_zero_ulp() {
        let Ok(model_dir_str) = std::env::var("OFLO_TEST_QWEN4_DIR") else {
            return;
        };
        let model_dir = Path::new(&model_dir_str);
        if !model_dir.exists() {
            return;
        }
        let model = oflo_gguf::GgufModel::open(model_dir).expect("open real Qwen4");
        let (g_span, g_q) = model
            .expert_slice_span("blk.0.ffn_gate_exps.weight", 0)
            .expect("gate expert 0");
        let (u_span, u_q) = model
            .expert_slice_span("blk.0.ffn_up_exps.weight", 0)
            .expect("up expert 0");
        let (d_span, d_q) = model
            .expert_slice_span("blk.0.ffn_down_exps.weight", 0)
            .expect("down expert 0");
        assert_eq!(g_q, u_q);

        let g_info = model.tensor("blk.0.ffn_gate_exps.weight").unwrap();
        let hidden_dim = g_info.dims[0] as usize;
        let ffn_dim = g_info.dims[1] as usize;

        let mut gate_raw = vec![0u8; g_span.byte_len as usize];
        let mut up_raw = vec![0u8; u_span.byte_len as usize];
        let mut down_raw = vec![0u8; d_span.byte_len as usize];
        model.read_span_into(g_span, 0, &mut gate_raw).unwrap();
        model.read_span_into(u_span, 0, &mut up_raw).unwrap();
        model.read_span_into(d_span, 0, &mut down_raw).unwrap();

        let (slab, layout) =
            pack_expert_slab_4k(&gate_raw, &up_raw, &down_raw, ffn_dim, hidden_dim, g_q, d_q)
                .expect("pack real Qwen4 expert 0");
        assert_eq!(slab.len() % 4096, 0);

        // Verify 0 ULP identity on real Qwen4 blk.0 expert 0 gate (IQ3_S) and down (IQ4_XS)!
        let mut g_ref = vec![0.0f32; ffn_dim * hidden_dim];
        let mut g_tile = vec![0.0f32; ffn_dim * hidden_dim];
        oflo_gguf::dequant_matrix_raw_gguf(&gate_raw, ffn_dim, hidden_dim, g_q, &mut g_ref)
            .unwrap();
        dequant_tile128_matrix(
            &slab[layout.gate_offset as usize..layout.gate_offset as usize + gate_raw.len()],
            ffn_dim,
            hidden_dim,
            g_q,
            &mut g_tile,
        )
        .unwrap();
        for i in 0..g_ref.len() {
            assert_eq!(g_ref[i].to_bits(), g_tile[i].to_bits(), "gate 0-ULP drift at {i}");
        }

        let mut d_ref = vec![0.0f32; hidden_dim * ffn_dim];
        let mut d_tile = vec![0.0f32; hidden_dim * ffn_dim];
        oflo_gguf::dequant_matrix_raw_gguf(&down_raw, hidden_dim, ffn_dim, d_q, &mut d_ref)
            .unwrap();
        dequant_tile128_matrix(
            &slab[layout.down_offset as usize..layout.down_offset as usize + down_raw.len()],
            hidden_dim,
            ffn_dim,
            d_q,
            &mut d_tile,
        )
        .unwrap();
        for i in 0..d_ref.len() {
            assert_eq!(d_ref[i].to_bits(), d_tile[i].to_bits(), "down 0-ULP drift at {i}");
        }
        println!(
            "[oflo-bw] Real Qwen4-35B-A3B blk.0 E0 [{ffn_dim}x{hidden_dim} {g_q:?}/{d_q:?}] slab={} KiB: 0 ULP bit-exact!",
            slab.len() / 1024
        );
    }
}
