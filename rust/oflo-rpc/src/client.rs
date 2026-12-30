//! Persistent low-latency `OFRP` TCP client with reusable scratch buffers and `cluster_epoch`
//! fencing for pipeline-parallel stage hops.

use crate::protocol::{
    configure_ofrp_socket, decode_activations, encode_activations, CheckpointSsmPayload,
    ErrorPayload, KvRollbackPayload, LoadPlanRequest, LoadPlanResponse, OpKind, PingPayload,
    ProtocolError, RpcStageFrameHeader, WireDtype, OFRP_HEADER_BYTES, OFRP_PROTOCOL_VER,
};
use std::net::SocketAddr;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpSocket, TcpStream};

/// Client connection to a remote or loopback `oflo-rpc` stage worker.
pub struct OfloRpcClient {
    addr: SocketAddr,
    stream: TcpStream,
    cluster_epoch: u64,
    tx_scratch: Vec<u8>,
    rx_scratch: Vec<u8>,
    last_rtt_us: u64,
    frames_sent: u64,
}

impl OfloRpcClient {
    /// Connects to `addr` with `TCP_NODELAY`, Windows Delayed-ACK disabled, and 4 MiB buffers.
    pub async fn connect(addr: SocketAddr, cluster_epoch: u64) -> Result<Self, ProtocolError> {
        let sock = if addr.is_ipv4() {
            TcpSocket::new_v4()?
        } else {
            TcpSocket::new_v6()?
        };
        let _ = sock.set_nodelay(true);
        let stream = sock.connect(addr).await?;
        configure_ofrp_socket(&stream)?;
        Ok(Self {
            addr,
            stream,
            cluster_epoch,
            tx_scratch: Vec::with_capacity(64 * 1024),
            rx_scratch: Vec::with_capacity(64 * 1024),
            last_rtt_us: 0,
            frames_sent: 0,
        })
    }

    pub fn peer_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn cluster_epoch(&self) -> u64 {
        self.cluster_epoch
    }

    pub fn set_cluster_epoch(&mut self, epoch: u64) {
        self.cluster_epoch = epoch;
    }

    pub fn last_rtt_us(&self) -> u64 {
        self.last_rtt_us
    }

    pub fn frames_sent(&self) -> u64 {
        self.frames_sent
    }

    async fn roundtrip(
        &mut self,
        header: &RpcStageFrameHeader,
        payload: &[u8],
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        let t0 = Instant::now();
        let encoded = header.encode();
        self.stream.write_all(&encoded).await?;
        if !payload.is_empty() {
            self.stream.write_all(payload).await?;
        }
        self.stream.flush().await?;
        self.frames_sent += 1;

        let mut resp_hdr_buf = [0u8; OFRP_HEADER_BYTES];
        self.stream.read_exact(&mut resp_hdr_buf).await?;
        let resp_hdr = RpcStageFrameHeader::decode(&resp_hdr_buf)?;
        let plen = resp_hdr.payload_bytes as usize;
        self.rx_scratch.resize(plen, 0);
        if plen > 0 {
            self.stream.read_exact(&mut self.rx_scratch).await?;
        }
        self.last_rtt_us = t0.elapsed().as_micros() as u64;

        if resp_hdr.op_kind == OpKind::ResponseErr {
            let err_payload = serde_json::from_slice::<ErrorPayload>(&self.rx_scratch)
                .unwrap_or_else(|_| ErrorPayload {
                    code: crate::protocol::RpcErrorCode::ExecutionFailed,
                    server_epoch: resp_hdr.cluster_epoch,
                    message: String::from_utf8_lossy(&self.rx_scratch).into_owned(),
                });
            if err_payload.code == crate::protocol::RpcErrorCode::StaleClusterEpoch {
                return Err(ProtocolError::StaleEpoch {
                    got: self.cluster_epoch,
                    expected_min: err_payload.server_epoch,
                });
            }
            return Err(ProtocolError::RemoteError(err_payload));
        }

        Ok(resp_hdr)
    }

    /// Probes server readiness, RTT, device identity, and active `cluster_epoch`.
    pub async fn ping(&mut self) -> Result<PingPayload, ProtocolError> {
        let now_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_micros() as u64)
            .unwrap_or(0);
        let req = PingPayload {
            client_ts_us: now_us,
            server_ts_us: 0,
            server_epoch: self.cluster_epoch,
            protocol_ver: OFRP_PROTOCOL_VER,
            device: String::new(),
            free_vram_mb: 0,
        };
        let payload = serde_json::to_vec(&req)
            .map_err(|e| ProtocolError::InvalidPayload(format!("serialize Ping: {e}")))?;
        let mut hdr = RpcStageFrameHeader::new(OpKind::Ping, self.cluster_epoch);
        hdr.payload_bytes = payload.len() as u32;
        self.roundtrip(&hdr, &payload).await?;
        serde_json::from_slice::<PingPayload>(&self.rx_scratch)
            .map_err(|e| ProtocolError::InvalidPayload(format!("parse Ping response: {e}")))
    }

    /// Instructs the worker to load a contiguous layer range for `stage_id`.
    pub async fn load_plan(
        &mut self,
        plan: &LoadPlanRequest,
    ) -> Result<LoadPlanResponse, ProtocolError> {
        let payload = serde_json::to_vec(plan)
            .map_err(|e| ProtocolError::InvalidPayload(format!("serialize LoadPlan: {e}")))?;
        let mut hdr = RpcStageFrameHeader::new(OpKind::LoadPlan, self.cluster_epoch);
        hdr.stage_id = plan.stage_id;
        hdr.wire_dtype = plan.wire_dtype;
        hdr.payload_bytes = payload.len() as u32;
        self.roundtrip(&hdr, &payload).await?;
        serde_json::from_slice::<LoadPlanResponse>(&self.rx_scratch)
            .map_err(|e| ProtocolError::InvalidPayload(format!("parse LoadPlan response: {e}")))
    }

    /// Sends raw pre-encoded wire activation bytes (`[batch_tokens, hidden_dim]` in `wire_dtype`)
    /// and returns a slice into the client's reusable receive buffer alongside the response header.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_stage_raw(
        &mut self,
        stage_id: u16,
        seq_id: u32,
        start_pos: u32,
        batch_tokens: u16,
        hidden_dim: u16,
        wire_dtype: WireDtype,
        frame_flags: u8,
        raw_input: &[u8],
    ) -> Result<(RpcStageFrameHeader, &[u8]), ProtocolError> {
        let mut hdr = RpcStageFrameHeader::new(OpKind::ForwardStage, self.cluster_epoch);
        hdr.stage_id = stage_id;
        hdr.seq_id = seq_id;
        hdr.start_pos = start_pos;
        hdr.batch_tokens = batch_tokens;
        hdr.hidden_dim = hidden_dim;
        hdr.wire_dtype = wire_dtype;
        hdr.flags = frame_flags;
        hdr.payload_bytes = raw_input.len() as u32;
        let resp = self.roundtrip(&hdr, raw_input).await?;
        Ok((resp, &self.rx_scratch))
    }

    /// Encodes `f32` activations into `wire_dtype`, executes one `ForwardStage` hop, and decodes
    /// the returned tensor into `out_f32` without extra allocations.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_stage_f32(
        &mut self,
        stage_id: u16,
        seq_id: u32,
        start_pos: u32,
        batch_tokens: u16,
        hidden_dim: u16,
        wire_dtype: WireDtype,
        frame_flags: u8,
        input_f32: &[f32],
        out_f32: &mut Vec<f32>,
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        let expected_elems = (batch_tokens as usize).saturating_mul(hidden_dim as usize);
        if input_f32.len() != expected_elems {
            return Err(ProtocolError::InvalidPayload(format!(
                "input_f32 len {} != batch_tokens ({}) * hidden_dim ({})",
                input_f32.len(),
                batch_tokens,
                hidden_dim
            )));
        }
        let mut tx = std::mem::take(&mut self.tx_scratch);
        encode_activations(input_f32, wire_dtype, &mut tx);
        let decoded_res = match self
            .forward_stage_raw(
                stage_id,
                seq_id,
                start_pos,
                batch_tokens,
                hidden_dim,
                wire_dtype,
                frame_flags,
                &tx,
            )
            .await
        {
            Ok((resp_hdr, raw_out)) => decode_activations(raw_out, resp_hdr.wire_dtype, out_f32)
                .map(|()| resp_hdr),
            Err(e) => Err(e),
        };
        self.tx_scratch = tx;
        decoded_res
    }

    /// Performs an `O(1)` remote KV + CoW DeltaNet SSM rollback on `seq_id`.
    pub async fn kv_rollback(
        &mut self,
        seq_id: u32,
        new_kv_len: u32,
        ssm_snapshot_slot: u16,
    ) -> Result<(), ProtocolError> {
        let body = KvRollbackPayload {
            new_kv_len,
            ssm_snapshot_slot,
            flags: 0,
        }
        .encode();
        let mut hdr = RpcStageFrameHeader::new(OpKind::KvRollback, self.cluster_epoch);
        hdr.seq_id = seq_id;
        hdr.start_pos = new_kv_len;
        hdr.payload_bytes = body.len() as u32;
        self.roundtrip(&hdr, &body).await?;
        Ok(())
    }

    /// Captures (`restore=false`) or restores (`restore=true`) a CoW DeltaNet SSM snapshot slot.
    pub async fn checkpoint_ssm(
        &mut self,
        seq_id: u32,
        snapshot_slot: u16,
        restore: bool,
    ) -> Result<u16, ProtocolError> {
        let body = CheckpointSsmPayload {
            snapshot_slot,
            restore: u8::from(restore),
            reserved: 0,
        }
        .encode();
        let mut hdr = RpcStageFrameHeader::new(OpKind::CheckpointSsm, self.cluster_epoch);
        hdr.seq_id = seq_id;
        hdr.payload_bytes = body.len() as u32;
        self.roundtrip(&hdr, &body).await?;
        let resp = CheckpointSsmPayload::decode(&self.rx_scratch)?;
        Ok(resp.snapshot_slot)
    }
}
