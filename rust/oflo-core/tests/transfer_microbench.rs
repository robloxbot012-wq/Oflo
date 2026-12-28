use axum::routing::{get, post};
use axum::Router;
use oflo_core::cluster::lease::send_worker_wake;
use oflo_core::cluster::model_relay::{download_file_resumable, stream_file_response, streaming_file_sha256};
use oflo_core::cluster::models::LinkClass;
use oflo_core::cluster::netcode::engram_prefetch::{EngramPrefetchHook, ReadOnlyFileSpanPrefetcher};
use oflo_core::cluster::profiler::probe_peer_link;
use oflo_core::cluster::rpc_guard::{start_rpc_guard, RpcGuardConfig};
use oflo_core::lan_pairing::LanPairingManager;
use oflo_core::lan_server::{start_lan_server, LanServerState};
use oflo_core::ollama::OllamaCatalogService;
use oflo_core::server_mode::ServerModeController;
use oflo_core::strata::{ExternalLookupKind, TensorFileSpan};
use oflo_core::telemetry::TelemetryStore;
use oflo_core::OfloConfigStore;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn percentile_us(sorted_us: &[f64], p: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_us.len() - 1) as f64) * p).round() as usize;
    sorted_us[idx.min(sorted_us.len() - 1)]
}

#[tokio::test]
async fn transfer_microbench_suite() {
    // 1. Direct Ethernet ("offline" cable) RPC guard: 200 x 256B small frames + 32 MiB tensor stream
    {
        let backend = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backend_addr = backend.local_addr().unwrap();
        let echo_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = backend.accept().await {
                let _ = sock.set_nodelay(true);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 256 * 1024];
                    loop {
                        match sock.read(&mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                if sock.write_all(&buf[..n]).await.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                });
            }
        });

        let guard = start_rpc_guard(RpcGuardConfig::new(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            backend_addr,
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            LinkClass::WiredEthernet,
        ))
        .await
        .unwrap();

        let mut client = TcpStream::connect(guard.local_addr()).await.unwrap();
        let _ = client.set_nodelay(true);
        let frame = [0x5Au8; 256];
        let mut reply = [0u8; 256];
        // Warmup
        for _ in 0..10 {
            client.write_all(&frame).await.unwrap();
            client.read_exact(&mut reply).await.unwrap();
        }
        let mut rtts_us = Vec::with_capacity(200);
        for _ in 0..200 {
            let t0 = Instant::now();
            client.write_all(&frame).await.unwrap();
            client.read_exact(&mut reply).await.unwrap();
            rtts_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
        rtts_us.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile_us(&rtts_us, 0.50);
        let p99 = percentile_us(&rtts_us, 0.99);

        // 32 MiB bulk tensor echo
        const TOTAL_BYTES: usize = 32 * 1024 * 1024;
        let payload = vec![0xA3u8; 512 * 1024];
        let (mut rd, mut wr) = client.into_split();
        let t_bulk = Instant::now();
        let writer = tokio::spawn(async move {
            let mut sent = 0usize;
            while sent < TOTAL_BYTES {
                let n = (TOTAL_BYTES - sent).min(payload.len());
                wr.write_all(&payload[..n]).await.unwrap();
                sent += n;
            }
        });
        let mut rbuf = vec![0u8; 512 * 1024];
        let mut recvd = 0usize;
        while recvd < TOTAL_BYTES {
            let n = rd.read(&mut rbuf).await.unwrap();
            assert!(n > 0);
            recvd += n;
        }
        writer.await.unwrap();
        let bulk_s = t_bulk.elapsed().as_secs_f64();
        let bulk_mbps = (TOTAL_BYTES as f64 / (1024.0 * 1024.0)) / bulk_s.max(1e-6);
        println!(
            "[BENCH rpc_guard] frame_256b_p50={p50:.1}us frame_256b_p99={p99:.1}us bulk_32mb={bulk_mbps:.1}MB/s"
        );
        guard.shutdown().await;
        echo_task.abort();
    }

    // 2. Bulk GGUF relay (`stream_file_response` + `download_file_resumable`) 32 MiB
    {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("shard-32m.gguf");
        let dst = dir.path().join("downloaded.gguf");
        let data = vec![0x3Cu8; 32 * 1024 * 1024];
        std::fs::write(&src, &data).unwrap();
        let (sha, len) = streaming_file_sha256(&src).unwrap();

        let src_clone = src.clone();
        let sha_clone = sha.clone();
        let app = Router::new().route(
            "/relay",
            get(move || {
                let p = src_clone.clone();
                let s = sha_clone.clone();
                async move { stream_file_response(p, Some(s), None, "application/octet-stream").await }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder()
            .tcp_nodelay(true)
            .no_proxy()
            .build()
            .unwrap();
        let t0 = Instant::now();
        let got = download_file_resumable(
            &client,
            &format!("http://{addr}/relay"),
            "",
            &dst,
            &sha,
            len,
            |_, _| {},
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64();
        assert_eq!(got, len);
        let mbps = (len as f64 / (1024.0 * 1024.0)) / dt.max(1e-6);
        println!("[BENCH model_relay] bulk_32mb={mbps:.1}MB/s elapsed_ms={:.1}", dt * 1000.0);
        srv.abort();
    }

    // 3. Switched LAN worker wake (`send_worker_wake`) + `start_lan_server` + `probe_peer_link`
    {
        let app = Router::new().route("/oflo/cluster/worker/wake", post(|| async { "ok" }));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Warmup
        assert!(send_worker_wake("127.0.0.1", addr.port(), "", 1, "bench").await);
        let mut wake_us = Vec::with_capacity(60);
        let t_all = Instant::now();
        for i in 0..60 {
            let t0 = Instant::now();
            assert!(send_worker_wake("127.0.0.1", addr.port(), "", i + 2, "bench").await);
            wake_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        wake_us.sort_by(|a, b| a.total_cmp(b));
        println!(
            "[BENCH worker_wake] count=60 p50={:.1}us p99={:.1}us total={total_ms:.1}ms",
            percentile_us(&wake_us, 0.50),
            percentile_us(&wake_us, 0.99)
        );
        srv.abort();

        // Live start_lan_server + probe_peer_link RTT
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        std::fs::create_dir_all(&state_dir).unwrap();
        let cfg_store = Arc::new(OfloConfigStore::new(&state_dir, Some(tmp.path().to_path_buf())));
        let tel_store = Arc::new(TelemetryStore::new(&state_dir, None));
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&cfg_store)));
        let catalog = Arc::new(OllamaCatalogService::new(Arc::clone(&cfg_store)));
        let sm = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let lan_state = Arc::new(LanServerState::new(tel_store, cfg_store, pairing, catalog, sm));
        let (lan_addr, shutdown_tx, lan_handle) = start_lan_server(lan_state, 0).await.unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        let metrics = probe_peer_link(
            "coord",
            "peer",
            lan_addr.ip(),
            lan_addr.port(),
            LinkClass::WiredEthernet,
            2500,
            None,
            15,
        )
        .await
        .unwrap();
        println!(
            "[BENCH lan_probe] rtt_p50={:.3}ms rtt_p95={:.3}ms goodput={:.1}Mbps",
            metrics.rtt_ms_p50, metrics.rtt_ms_p95, metrics.goodput_mbps
        );
        let _ = shutdown_tx.send(());
        let _ = lan_handle.await;
    }

    // 4. Engram/PLE prefetcher hot decode path (10,000 calls x 4 tokens)
    {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("engram-bench.gguf");
        std::fs::write(&path, vec![0xA5u8; 512 * 1024]).unwrap();
        let span = TensorFileSpan::new(
            0,
            path.clone(),
            "engram.table.0.weight".to_string(),
            70_000,
            256 * 1024,
            ExternalLookupKind::Engram,
        );
        let prefetcher = ReadOnlyFileSpanPrefetcher::open_spans(&[span], 8192);
        let tokens = [11u32, 22, 33, 44];
        for _ in 0..100 {
            let _ = prefetcher.prefetch_for_tokens(&tokens);
        }
        let t0 = Instant::now();
        for _ in 0..10_000 {
            let _ = prefetcher.prefetch_for_tokens(&tokens);
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        let ns_per_call = (elapsed_us * 1000.0) / 10_000.0;
        println!(
            "[BENCH engram_prefetch] calls=10000 total_us={elapsed_us:.1} ns_per_call={ns_per_call:.1}"
        );
    }
}
