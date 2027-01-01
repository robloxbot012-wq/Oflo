//! `oflo-rpc`: Zero-copy `OFRP` Stage Activation RPC transport & worker server for Oflo v8.
//!
//! Replaces `ggml-rpc-server.exe` with single-hop stage activation frames, `cluster_epoch`
//! fencing, `TCP_NODELAY` + Windows `SIO_TCP_SET_ACK_FREQUENCY` disabled Delayed ACK, and
//! `O(1)` remote `KvRollback` + CoW DeltaNet `CheckpointSsm`.

pub mod client;
pub mod failover;
pub mod pipeline;
pub mod protocol;
pub mod server;

pub use client::{MicroBatchStageReq, OfloRpcClient, OfloRpcClientConfig, OfloRpcClientStats};
pub use failover::{
    FailoverAction, PeerFailoverConfig, PeerFailoverSnapshot, PeerFailoverStateMachine,
    PeerHealthState,
};
pub use oflo_kv::{KvDtype, SeqId};
pub use oflo_tensor::{ArchFamily, DeviceCaps};
pub use pipeline::{
    PipelinedStageTransport, PipelinedTransportConfig, DEFAULT_PIPELINE_DEPTH,
    DEFAULT_PREFILL_MICRO_BATCH_TOKENS,
};
pub use protocol::{
    configure_ofrp_socket, decode_activations, decode_activations_for_header,
    decode_activations_for_header_into, decode_scaled_fp8_e4m3_into, decode_with_token_ids,
    encode_activations, encode_scaled_fp8_e4m3_into, encode_with_token_ids, flags,
    is_direct_ethernet_link_local_ip, is_rfc1918_ip, is_tailscale_cgnat_ip,
    is_trusted_rpc_peer_ip, normalize_rpc_ip, split_token_ids_prefix, validate_rpc_bind_ip,
    validate_rpc_peer_ip, AlignedFrameBuffer, CheckpointSsmPayload, ErrorPayload, HeartbeatPayload,
    KvRollbackPayload, LanLinkProfile, LoadPlanRequest, LoadPlanResponse, NegotiateCapsRequest,
    NegotiateCapsResponse, OfrpWireCodec, OpKind, PingPayload, ProtocolError, RpcErrorCode,
    RpcStageFrameHeader, WireDtype, OFRP_FLAG_SCALED_FP8, OFRP_FLAG_WITH_TOKEN_IDS,
    OFRP_HEADER_BYTES, OFRP_MAGIC, OFRP_PROTOCOL_VER, OFRP_PROTOCOL_VER_V1,
};
pub use server::{
    spawn_rpc_server, PassthroughStageExecutor, RpcServerConfig, RpcServerHandle, RpcServerMetrics,
    StageExecutor,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;
    use std::sync::Arc;

    #[tokio::test]
    async fn loopback_ofrp_ping_load_forward_rollback_and_epoch_fencing() {
        let exec = Arc::new(PassthroughStageExecutor::new("CUDA0"));
        let cfg = RpcServerConfig {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            min_cluster_epoch: 5,
            ratchet_epoch: true,
            device_label: "CUDA0".to_string(),
            threads: 8,
            cache_dir: None,
        };
        let handle = spawn_rpc_server(cfg, exec.clone()).await.expect("spawn server");

        // 1. Stale epoch client must be fenced cleanly.
        let mut stale_client = OfloRpcClient::connect(handle.local_addr, 3)
            .await
            .expect("connect stale");
        let stale_err = stale_client.ping().await.expect_err("stale epoch must fail");
        assert!(matches!(
            stale_err,
            ProtocolError::StaleEpoch {
                got: 3,
                expected_min: 5
            }
        ));

        // 2. Valid epoch client succeeds on Ping, LoadPlan, ForwardStage, CheckpointSsm, KvRollback.
        let mut client = OfloRpcClient::connect(handle.local_addr, 7)
            .await
            .expect("connect valid");
        let pong = client.ping().await.expect("ping");
        assert_eq!(pong.server_epoch, 7);
        assert_eq!(pong.protocol_ver, OFRP_PROTOCOL_VER);
        assert_eq!(pong.device, "CUDA0");

        let plan_resp = client
            .load_plan(&LoadPlanRequest {
                model_path: "test.gguf".to_string(),
                stage_id: 1,
                layer_start: 20,
                layer_end: 40,
                max_context: 32768,
                wire_dtype: WireDtype::Fp16,
                device_hint: "CUDA0".to_string(),
                vram_budget_mb: 14000,
                contract_digest: [0xAB; 32],
            })
            .await
            .expect("load_plan");
        assert!(plan_resp.ready);
        assert_eq!(plan_resp.layer_start, 20);
        assert_eq!(plan_resp.layer_end, 40);
        assert_eq!(plan_resp.contract_digest, [0xAB; 32]);

        // Verify batched forward stage across Fp16, Bf16, Fp8E4M3, and F32.
        let input: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.5).collect();
        let mut out = Vec::new();
        for dt in [WireDtype::F32, WireDtype::Fp16, WireDtype::Bf16, WireDtype::Fp8E4M3] {
            let hdr = client
                .forward_stage_f32(1, 99, 10, 2, 8, dt, flags::CAPTURE_SSM_CKPT, &input, &mut out)
                .await
                .expect("forward_stage");
            assert_eq!(hdr.op_kind, OpKind::ResponseOk);
            assert_eq!(hdr.batch_tokens, 2);
            assert_eq!(hdr.hidden_dim, 8);
            assert_eq!(out.len(), 16);
            if dt == WireDtype::F32 {
                assert_eq!(out, input);
            }
        }
        assert_eq!(exec.kv_len(99), 12);

        // Checkpoint & rollback.
        let ckpt_slot = client.checkpoint_ssm(99, 3, false).await.expect("checkpoint");
        assert_eq!(ckpt_slot, 3);
        client.kv_rollback(99, 10, 3).await.expect("kv_rollback");
        assert_eq!(exec.kv_len(99), 10);
        assert_eq!(exec.active_ssm_slot(99), Some(3));

        // Ratcheted epoch rejects earlier epoch=6.
        let mut old_client = OfloRpcClient::connect(handle.local_addr, 6)
            .await
            .expect("connect old");
        assert!(matches!(
            old_client.ping().await,
            Err(ProtocolError::StaleEpoch {
                got: 6,
                expected_min: 7
            })
        ));

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn rpc_ip_boundary_allows_direct_ethernet_169_254_and_rfc1918_while_blocking_tailscale_and_public() {
        use std::net::IpAddr;

        for allowed in [
            "127.0.0.1",
            "::1",
            "192.168.1.10",
            "10.0.0.5",
            "172.16.10.4",
            "169.254.42.10",
            "::ffff:169.254.42.10",
        ] {
            let ip: IpAddr = allowed.parse().unwrap();
            assert!(
                validate_rpc_peer_ip(ip).is_ok(),
                "expected RPC peer {allowed} to be allowed"
            );
            assert!(
                validate_rpc_bind_ip(ip).is_ok(),
                "expected RPC bind {allowed} to be allowed"
            );
        }
        assert!(validate_rpc_bind_ip("0.0.0.0".parse().unwrap()).is_ok());

        for blocked in [
            "100.64.0.1",
            "100.127.255.254",
            "::ffff:100.64.10.20",
            "8.8.8.8",
            "1.1.1.1",
            "169.254.169.254",
        ] {
            let ip: IpAddr = blocked.parse().unwrap();
            assert!(
                validate_rpc_peer_ip(ip).is_err(),
                "expected RPC peer {blocked} to be rejected"
            );
            assert!(
                validate_rpc_bind_ip(ip).is_err(),
                "expected RPC bind {blocked} to be rejected"
            );
        }

        // Client connect must refuse Tailscale & public IPs immediately with PermissionDenied
        // BEFORE touching the network.
        for blocked_addr in ["100.64.0.5:50052", "8.8.8.8:50052", "169.254.169.254:50052"] {
            let addr: SocketAddr = blocked_addr.parse().unwrap();
            let err = match OfloRpcClient::connect(addr, 1).await {
                Ok(_) => panic!("expected connect to {blocked_addr} to be blocked"),
                Err(e) => e,
            };
            assert!(
                matches!(err, ProtocolError::Io(ref io_e) if io_e.kind() == std::io::ErrorKind::PermissionDenied),
                "expected PermissionDenied for {blocked_addr}, got {err:?}"
            );
            assert_eq!(
                err.diagnostic_code(),
                "OFLO_ERR_FORBIDDEN_PEER",
                "blocked peer {blocked_addr} must not be reported as RPC disconnect"
            );
            assert!(
                err.remediation_hint().contains("Tailscale"),
                "blocked peer hint must mention Tailscale policy, got {}",
                err.remediation_hint()
            );
        }

        // Server spawn must refuse Tailscale & public bind IPs immediately with PermissionDenied.
        let exec = Arc::new(PassthroughStageExecutor::new("CPU"));
        for blocked_bind in ["100.64.0.5:0", "8.8.8.8:0"] {
            let cfg = RpcServerConfig {
                bind_addr: blocked_bind.parse().unwrap(),
                ..RpcServerConfig::default()
            };
            let err = match spawn_rpc_server(cfg, exec.clone()).await {
                Ok(_) => panic!("expected bind {blocked_bind} to be blocked"),
                Err(e) => e,
            };
            assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
        }
    }

    #[tokio::test]
    async fn load_plan_strict_digest_stage_range_and_explicit_framing_errors() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        struct MismatchDigestExecutor;
        impl StageExecutor for MismatchDigestExecutor {
            fn device_name(&self) -> String {
                "TestWorker".to_string()
            }
            fn free_vram_mb(&self) -> u64 {
                8192
            }
            fn load_plan(
                &self,
                plan: &LoadPlanRequest,
            ) -> Result<LoadPlanResponse, (RpcErrorCode, String)> {
                Ok(LoadPlanResponse {
                    stage_id: plan.stage_id,
                    layer_start: plan.layer_start,
                    layer_end: plan.layer_end,
                    hidden_dim: 2048,
                    vocab_size: 32000,
                    arch_name: "test".to_string(),
                    device_name: "TestWorker".to_string(),
                    ready: true,
                    // Intentionally return a different contract_digest than requested.
                    contract_digest: [0x22; 32],
                })
            }
            fn forward_stage(
                &self,
                header: &RpcStageFrameHeader,
                input_payload: &[u8],
                out_payload: &mut Vec<u8>,
            ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
                out_payload.clear();
                out_payload.extend_from_slice(input_payload);
                let mut resp = *header;
                resp.op_kind = OpKind::ResponseOk;
                resp.flags |= flags::IS_RESPONSE;
                resp.payload_bytes = input_payload.len() as u32;
                Ok(resp)
            }
            fn kv_rollback(
                &self,
                _seq_id: u32,
                _payload: KvRollbackPayload,
            ) -> Result<(), (RpcErrorCode, String)> {
                Ok(())
            }
            fn checkpoint_ssm(
                &self,
                _seq_id: u32,
                _payload: CheckpointSsmPayload,
            ) -> Result<u16, (RpcErrorCode, String)> {
                Ok(0)
            }
        }

        let server = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: "127.0.0.1:0".parse().unwrap(),
                min_cluster_epoch: 1,
                ratchet_epoch: true,
                ..RpcServerConfig::default()
            },
            Arc::new(MismatchDigestExecutor),
        )
        .await
        .expect("spawn server");

        let mut client = OfloRpcClient::connect(server.local_addr, 1)
            .await
            .expect("connect");

        // 1. Invalid layer_start >= layer_end is rejected cleanly.
        let bad_range = client
            .load_plan(&LoadPlanRequest {
                stage_id: 1,
                model_path: "model.gguf".into(),
                layer_start: 20,
                layer_end: 20,
                max_context: 8192,
                wire_dtype: WireDtype::F32,
                device_hint: "CPU".into(),
                vram_budget_mb: 0,
                contract_digest: [0x11; 32],
            })
            .await;
        assert!(
            matches!(bad_range, Err(ProtocolError::InvalidPayload(_))),
            "expected InvalidPayload for empty layer range, got {bad_range:?}"
        );

        // 2. Strict contract_digest mismatch returns ContractMismatch (OFLO_ERR_CONTRACT_MISMATCH).
        let mismatch = client
            .load_plan(&LoadPlanRequest {
                stage_id: 1,
                model_path: "model.gguf".into(),
                layer_start: 10,
                layer_end: 20,
                max_context: 8192,
                wire_dtype: WireDtype::F32,
                device_hint: "CPU".into(),
                vram_budget_mb: 0,
                contract_digest: [0x11; 32],
            })
            .await;
        match mismatch {
            Err(ProtocolError::RemoteError(err)) => {
                assert_eq!(err.code, RpcErrorCode::ContractMismatch);
                assert_eq!(err.code.diagnostic_code(), "OFLO_ERR_CONTRACT_MISMATCH");
            }
            other => panic!("expected RemoteError(ContractMismatch), got {other:?}"),
        }

        // 3. Malformed wire header receives an explicit ResponseErr frame instead of silent EOF.
        let mut raw = tokio::net::TcpStream::connect(server.local_addr)
            .await
            .expect("raw connect");
        let mut bad_hdr = [0u8; OFRP_HEADER_BYTES];
        bad_hdr[0..4].copy_from_slice(b"NOPE");
        raw.write_all(&bad_hdr).await.unwrap();
        let mut resp_hdr_bytes = [0u8; OFRP_HEADER_BYTES];
        raw.read_exact(&mut resp_hdr_bytes)
            .await
            .expect("server must send explicit error frame on bad magic");
        let resp_hdr = RpcStageFrameHeader::decode(&resp_hdr_bytes).expect("decode error header");
        assert_eq!(resp_hdr.op_kind, OpKind::ResponseErr);
        assert!(
            server
                .metrics
                .protocol_errors
                .load(std::sync::atomic::Ordering::Relaxed)
                >= 1
        );

        // 4. Truncated mid-frame drop (recv returned 0) increments unexpected_eof_drops.
        let mut trunc = tokio::net::TcpStream::connect(server.local_addr)
            .await
            .expect("trunc connect");
        trunc.write_all(b"OFRP\x02\x00").await.unwrap();
        drop(trunc);
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(
            server
                .metrics
                .unexpected_eof_drops
                .load(std::sync::atomic::Ordering::Relaxed)
                >= 1
        );

        server.shutdown().await;
    }
}
