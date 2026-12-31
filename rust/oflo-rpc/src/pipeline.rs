//! Pipelined OFRP v2 stage activation transport (`PipelinedStageTransport`).
//!
//! Wraps a persistent `TCP_NODELAY` + Windows `SIO_TCP_SET_ACK_FREQUENCY = 1` TCP connection
//! backed by double-buffered `VirtualLock`-pinned [`AlignedFrameBuffer`]s for:
//! - Strict-lossless exact `F32Exact` `m=1` decode hops (`L_inf == 0.0` by default)
//! - Overlapped micro-batch prefill (`4x512` default) with `Bf16Exact` or `ScaledFp8E4M3`
//!   (`OFRP_FLAG_SCALED_FP8`) wire codecs
//! - OFRP v2 `NegotiateCaps` handshake and monotonic `Heartbeat` liveness probes

use crate::client::{MicroBatchStageReq, OfloRpcClient, OfloRpcClientConfig, OfloRpcClientStats};
use crate::protocol::{
    HeartbeatPayload, LanLinkProfile, LoadPlanRequest, LoadPlanResponse, NegotiateCapsRequest,
    NegotiateCapsResponse, OfrpWireCodec, ProtocolError, RpcStageFrameHeader, OFRP_PROTOCOL_VER,
};
use std::net::SocketAddr;

/// Default micro-batch token size for overlapped prefill pipelining (`4 x 512` for `pp2048`).
pub const DEFAULT_PREFILL_MICRO_BATCH_TOKENS: usize = 512;

/// Default pipeline depth for overlapped prefill micro-batch TX/RX.
pub const DEFAULT_PIPELINE_DEPTH: usize = 4;

/// Configuration for [`PipelinedStageTransport::connect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelinedTransportConfig {
    pub cluster_epoch: u64,
    pub link_profile: LanLinkProfile,
    /// Wire codec for `m=1` decode hops (strict-lossless `F32Exact` by default, `L_inf == 0.0`).
    pub decode_codec: OfrpWireCodec,
    /// Wire codec for overlapped prefill micro-batches (`Bf16Exact` or `ScaledFp8E4M3` / `F32Exact`).
    pub prefill_codec: OfrpWireCodec,
    /// Maximum tokens per prefill micro-batch (default `512` -> `4x512` for `pp2048`).
    pub prefill_micro_batch_tokens: usize,
    /// Maximum in-flight micro-batch frames (`1..=16`, default `4`).
    pub pipeline_depth: usize,
    /// Pin double-buffered TX/RX `AlignedFrameBuffer`s in physical RAM via `VirtualLock`.
    pub pin_frame_buffers: bool,
    /// Reject any response frame with `cluster_epoch < self.cluster_epoch`.
    pub strict_epoch_fence: bool,
}

impl PipelinedTransportConfig {
    pub fn for_epoch(cluster_epoch: u64) -> Self {
        Self {
            cluster_epoch,
            link_profile: LanLinkProfile::EthernetDirect,
            decode_codec: OfrpWireCodec::default_for_decode(),
            prefill_codec: OfrpWireCodec::Bf16Exact,
            prefill_micro_batch_tokens: DEFAULT_PREFILL_MICRO_BATCH_TOKENS,
            pipeline_depth: DEFAULT_PIPELINE_DEPTH,
            pin_frame_buffers: true,
            strict_epoch_fence: true,
        }
    }

    pub fn with_decode_codec(mut self, codec: OfrpWireCodec) -> Self {
        self.decode_codec = codec;
        self
    }

    pub fn with_prefill_codec(mut self, codec: OfrpWireCodec) -> Self {
        self.prefill_codec = codec;
        self
    }

    pub fn with_prefill_micro_batch_tokens(mut self, tokens: usize) -> Self {
        self.prefill_micro_batch_tokens = tokens.max(1);
        self
    }

    pub fn with_pipeline_depth(mut self, depth: usize) -> Self {
        self.pipeline_depth = depth.clamp(1, 16);
        self
    }

    pub fn with_link_profile(mut self, profile: LanLinkProfile) -> Self {
        self.link_profile = profile;
        self
    }
}

/// Persistent pipelined OFRP v2 transport over a single tuned TCP connection with
/// double-buffered `VirtualLock`-pinned `AlignedFrameBuffer`s.
pub struct PipelinedStageTransport {
    client: OfloRpcClient,
    config: PipelinedTransportConfig,
    negotiated: NegotiateCapsResponse,
    heartbeat_seq: u64,
}

impl PipelinedStageTransport {
    /// Connects to an OFRP v2 stage worker, tunes `TCP_NODELAY` + `SIO_TCP_SET_ACK_FREQUENCY = 1`,
    /// allocates `VirtualLock`-pinned double-buffered frame slots, and negotiates capabilities.
    pub async fn connect(
        addr: SocketAddr,
        config: PipelinedTransportConfig,
    ) -> Result<Self, ProtocolError> {
        let client_cfg = OfloRpcClientConfig::for_epoch(config.cluster_epoch)
            .with_link_profile(config.link_profile)
            .with_pipeline_depth(config.pipeline_depth)
            .with_strict_epoch_fence(config.strict_epoch_fence);
        let client_cfg = OfloRpcClientConfig {
            pin_frame_buffers: config.pin_frame_buffers,
            ..client_cfg
        };
        let mut client = OfloRpcClient::connect_with_config(addr, client_cfg).await?;
        let caps_req = NegotiateCapsRequest {
            client_protocol_ver: OFRP_PROTOCOL_VER,
            requested_decode_codec: config.decode_codec,
            requested_prefill_codec: config.prefill_codec,
            pipeline_depth: config.pipeline_depth.clamp(1, 16) as u16,
        };
        let negotiated = client.negotiate_caps(&caps_req).await?;
        Ok(Self {
            client,
            config,
            negotiated,
            heartbeat_seq: 0,
        })
    }

    /// Returns the peer's negotiated OFRP v2 capabilities.
    pub fn negotiated_caps(&self) -> &NegotiateCapsResponse {
        &self.negotiated
    }

    /// Returns the active decode codec (defaults to strict-lossless `OfrpWireCodec::F32Exact`).
    pub fn decode_codec(&self) -> OfrpWireCodec {
        self.negotiated.negotiated_decode_codec
    }

    /// Returns the active prefill codec (`Bf16Exact`, `ScaledFp8E4M3`, or `F32Exact`).
    pub fn prefill_codec(&self) -> OfrpWireCodec {
        self.negotiated.negotiated_prefill_codec
    }

    /// Returns the current fenced `cluster_epoch`.
    pub fn cluster_epoch(&self) -> u64 {
        self.client.cluster_epoch()
    }

    /// Advances the local `cluster_epoch` (monotonically fenced).
    pub fn set_cluster_epoch(&mut self, epoch: u64) {
        self.client.set_cluster_epoch(epoch);
    }

    /// Loads a stage layer-range plan on the remote worker.
    pub async fn load_plan(
        &mut self,
        plan: &LoadPlanRequest,
    ) -> Result<LoadPlanResponse, ProtocolError> {
        self.client.load_plan(plan).await
    }

    /// Sends an OFRP v2 liveness `Heartbeat` probe with a monotonic sequence number.
    pub async fn heartbeat(&mut self) -> Result<HeartbeatPayload, ProtocolError> {
        self.heartbeat_seq = self.heartbeat_seq.saturating_add(1);
        self.client.heartbeat(self.heartbeat_seq).await
    }

    /// Executes a single `m=1` decode hop using the negotiated decode codec
    /// (`OfrpWireCodec::F32Exact` by default -> `L_inf == 0.0`).
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_decode_f32(
        &mut self,
        stage_id: u16,
        seq_id: u32,
        start_pos: u32,
        hidden_dim: u16,
        frame_flags: u8,
        input_f32: &[f32],
        out_f32: &mut Vec<f32>,
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        let codec = self.decode_codec();
        self.client
            .forward_stage_with_codec(
                stage_id,
                seq_id,
                start_pos,
                1,
                hidden_dim,
                codec,
                frame_flags,
                input_f32,
                out_f32,
            )
            .await
    }

    /// Executes an overlapped pipelined prefill across `total_tokens` by splitting into
    /// `prefill_micro_batch_tokens` micro-batches (default `512`, e.g. `4x512` for `pp2048`)
    /// and overlapping TX/RX over the persistent `VirtualLock`-pinned double-buffered socket.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_prefill_pipelined(
        &mut self,
        stage_id: u16,
        seq_id: u32,
        start_pos: u32,
        total_tokens: usize,
        hidden_dim: u16,
        frame_flags: u8,
        input_f32: &[f32],
        out_f32: &mut Vec<f32>,
    ) -> Result<Vec<RpcStageFrameHeader>, ProtocolError> {
        let h = hidden_dim as usize;
        let expected = total_tokens
            .checked_mul(h)
            .ok_or_else(|| ProtocolError::InvalidPayload("prefill shape overflow".into()))?;
        if input_f32.len() != expected {
            return Err(ProtocolError::InvalidPayload(format!(
                "prefill input len {} != {}x{}",
                input_f32.len(),
                total_tokens,
                hidden_dim
            )));
        }
        if total_tokens == 0 {
            out_f32.clear();
            return Ok(Vec::new());
        }

        let mb_tokens = self
            .config
            .prefill_micro_batch_tokens
            .clamp(1, u16::MAX as usize);
        let codec = self.prefill_codec();
        let wire_dtype = codec.wire_dtype();
        let extra_flags = codec.extra_flags();

        let mut reqs = Vec::with_capacity(total_tokens.div_ceil(mb_tokens));
        let mut offset_tok = 0usize;
        while offset_tok < total_tokens {
            let chunk_tok = (total_tokens - offset_tok).min(mb_tokens);
            let elem_start = offset_tok * h;
            let elem_end = (offset_tok + chunk_tok) * h;
            reqs.push(MicroBatchStageReq {
                stage_id,
                seq_id,
                start_pos: start_pos.saturating_add(offset_tok as u32),
                batch_tokens: chunk_tok as u16,
                hidden_dim,
                wire_dtype,
                frame_flags: frame_flags | extra_flags,
                input_f32: &input_f32[elem_start..elem_end],
            });
            offset_tok += chunk_tok;
        }

        let mut chunk_outputs: Vec<Vec<f32>> = (0..reqs.len()).map(|_| Vec::new()).collect();
        let headers = self
            .client
            .forward_microbatch_pipelined(&reqs, &mut chunk_outputs)
            .await?;

        out_f32.clear();
        out_f32.reserve(expected);
        for chunk in chunk_outputs {
            out_f32.extend_from_slice(&chunk);
        }
        Ok(headers)
    }

    /// Issues an `O(1)` remote KV rollback + DeltaNet SSM snapshot restore.
    pub async fn kv_rollback(
        &mut self,
        seq_id: u32,
        new_kv_len: u32,
        ssm_snapshot_slot: u16,
    ) -> Result<(), ProtocolError> {
        self.client
            .kv_rollback(seq_id, new_kv_len, ssm_snapshot_slot)
            .await
    }

    /// Captures or restores a CoW DeltaNet SSM snapshot on the remote worker.
    pub async fn checkpoint_ssm(
        &mut self,
        seq_id: u32,
        snapshot_slot: u16,
        restore: bool,
    ) -> Result<u16, ProtocolError> {
        self.client
            .checkpoint_ssm(seq_id, snapshot_slot, restore)
            .await
    }

    /// Returns live transport & socket tuning telemetry (`TCP_NODELAY`, `VirtualLock` pinning, RTT).
    pub fn stats(&self) -> OfloRpcClientStats {
        self.client.stats()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{spawn_rpc_server, PassthroughStageExecutor, RpcServerConfig};
    use std::sync::Arc;

    #[tokio::test]
    async fn pipelined_transport_negotiates_v2_decode_exact_f32_and_overlapped_prefill() {
        let exec = Arc::new(PassthroughStageExecutor::new("CUDA0"));
        let cfg = RpcServerConfig {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            min_cluster_epoch: 10,
            ratchet_epoch: true,
            device_label: "CUDA0".into(),
            threads: 4,
            cache_dir: None,
        };
        let handle = spawn_rpc_server(cfg, exec.clone()).await.unwrap();

        let tcfg = PipelinedTransportConfig::for_epoch(10)
            .with_decode_codec(OfrpWireCodec::F32Exact)
            .with_prefill_codec(OfrpWireCodec::ScaledFp8E4M3)
            .with_prefill_micro_batch_tokens(4)
            .with_pipeline_depth(4);
        let mut transport = PipelinedStageTransport::connect(handle.local_addr, tcfg)
            .await
            .expect("connect pipelined transport");

        assert_eq!(transport.negotiated_caps().server_protocol_ver, OFRP_PROTOCOL_VER);
        assert!(transport.negotiated_caps().supports_scaled_fp8);
        assert_eq!(transport.decode_codec(), OfrpWireCodec::F32Exact);
        assert_eq!(transport.prefill_codec(), OfrpWireCodec::ScaledFp8E4M3);

        // Heartbeat probe
        let hb = transport.heartbeat().await.expect("heartbeat");
        assert_eq!(hb.seq_num, 1);
        assert_eq!(hb.server_epoch, 10);

        // m=1 strict-lossless F32Exact decode (L_inf == 0.0)
        let decode_in: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.125).collect();
        let mut decode_out = Vec::new();
        transport
            .forward_decode_f32(1, 7, 0, 16, 0, &decode_in, &mut decode_out)
            .await
            .expect("decode hop");
        assert_eq!(decode_out, decode_in);

        // Overlapped 4x4 micro-batch prefill (16 tokens x 8 hidden) using ScaledFp8E4M3
        let prefill_in: Vec<f32> = (0..16 * 8)
            .map(|i| ((i % 17) as f32 - 8.0) * 2.5)
            .collect();
        let mut prefill_out = Vec::new();
        let hdrs = transport
            .forward_prefill_pipelined(1, 7, 1, 16, 8, 0, &prefill_in, &mut prefill_out)
            .await
            .expect("pipelined prefill");
        assert_eq!(hdrs.len(), 4);
        assert_eq!(prefill_out.len(), prefill_in.len());
        for (a, b) in prefill_in.iter().zip(prefill_out.iter()) {
            let err = (a - b).abs();
            assert!(err < 1.5, "scaled fp8 roundtrip err {err} too large ({a} vs {b})");
        }

        let st = transport.stats();
        assert!(st.socket_tuning.nodelay);
        assert!(st.tx_buffers_page_aligned);
        assert!(st.rx_buffer_page_aligned);

        handle.shutdown().await;
    }
}
