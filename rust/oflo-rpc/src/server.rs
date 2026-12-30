//! Low-latency `OFRP` TCP server and pluggable [`StageExecutor`] trait.
//!
//! Runs behind `oflo-core::cluster::rpc_guard` (`:50052 -> :50053`) or standalone over
//! EthernetDirect/LAN, enforcing `cluster_epoch` fencing and reusing per-connection
//! buffers so steady-state `ForwardStage` hops perform zero heap allocations.

use crate::protocol::{
    configure_ofrp_socket, flags, CheckpointSsmPayload, ErrorPayload, KvRollbackPayload,
    LoadPlanRequest, LoadPlanResponse, OpKind, PingPayload, ProtocolError, RpcErrorCode,
    RpcStageFrameHeader, OFRP_HEADER_BYTES, OFRP_PROTOCOL_VER,
};
use std::collections::HashMap;
use std::io;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;

/// Configuration for [`OfloRpcServer`].
#[derive(Debug, Clone)]
pub struct RpcServerConfig {
    pub bind_addr: SocketAddr,
    /// Minimum accepted `cluster_epoch`; frames with `cluster_epoch < min_cluster_epoch`
    /// are rejected with [`RpcErrorCode::StaleClusterEpoch`].
    pub min_cluster_epoch: u64,
    /// If true, dynamically ratchets `min_cluster_epoch` upward when a higher epoch is seen.
    pub ratchet_epoch: bool,
    pub device_label: String,
    pub threads: usize,
    pub cache_dir: Option<String>,
}

impl Default for RpcServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 50052)),
            min_cluster_epoch: 0,
            ratchet_epoch: true,
            device_label: "CPU".to_string(),
            threads: 8,
            cache_dir: None,
        }
    }
}

/// Pluggable backend that executes pipeline stages, KV rollbacks, and CoW SSM checkpoints.
///
/// `oflo-engine` plugs in its real GPU/Hybrid stage executor; standalone tests can use
/// [`PassthroughStageExecutor`] for loopback protocol verification.
pub trait StageExecutor: Send + Sync {
    fn device_name(&self) -> String;

    fn free_vram_mb(&self) -> u64 {
        0
    }

    fn load_plan(&self, plan: &LoadPlanRequest) -> Result<LoadPlanResponse, (RpcErrorCode, String)>;

    /// Executes a stage forward pass for `header.batch_tokens` tokens (`m = k + 1`).
    ///
    /// Writes the output wire activation bytes directly into `out_payload` (caller clears
    /// and reuses capacity across frames) and returns the response header fields
    /// (`batch_tokens`, `hidden_dim`, `wire_dtype`, `flags`).
    fn forward_stage(
        &self,
        header: &RpcStageFrameHeader,
        input_payload: &[u8],
        out_payload: &mut Vec<u8>,
    ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)>;

    fn kv_rollback(
        &self,
        seq_id: u32,
        payload: KvRollbackPayload,
    ) -> Result<(), (RpcErrorCode, String)>;

    fn checkpoint_ssm(
        &self,
        seq_id: u32,
        payload: CheckpointSsmPayload,
    ) -> Result<u16, (RpcErrorCode, String)>;
}

/// Built-in stateful stage executor used by standalone `oflo-rpc` before an engine stage is
/// attached (and by loopback wire tests): tracks loaded plans, per-seq KV lengths, and SSM
/// snapshot slots cleanly and echoes activation bytes with deterministic integrity.
pub struct PassthroughStageExecutor {
    device: String,
    plans: Mutex<HashMap<u16, LoadPlanResponse>>,
    seq_kv_len: Mutex<HashMap<u32, u32>>,
    seq_ssm_slots: Mutex<HashMap<u32, u16>>,
}

impl PassthroughStageExecutor {
    pub fn new(device: impl Into<String>) -> Self {
        Self {
            device: device.into(),
            plans: Mutex::new(HashMap::new()),
            seq_kv_len: Mutex::new(HashMap::new()),
            seq_ssm_slots: Mutex::new(HashMap::new()),
        }
    }

    pub fn kv_len(&self, seq_id: u32) -> u32 {
        self.seq_kv_len
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&seq_id)
            .copied()
            .unwrap_or(0)
    }

    pub fn active_ssm_slot(&self, seq_id: u32) -> Option<u16> {
        self.seq_ssm_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&seq_id)
            .copied()
    }
}

impl StageExecutor for PassthroughStageExecutor {
    fn device_name(&self) -> String {
        self.device.clone()
    }

    fn load_plan(&self, plan: &LoadPlanRequest) -> Result<LoadPlanResponse, (RpcErrorCode, String)> {
        let resp = LoadPlanResponse {
            stage_id: plan.stage_id,
            layer_start: plan.layer_start,
            layer_end: plan.layer_end,
            hidden_dim: 2048,
            vocab_size: 151_936,
            arch_name: "passthrough".to_string(),
            device_name: self.device.clone(),
            ready: true,
        };
        self.plans
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(plan.stage_id, resp.clone());
        Ok(resp)
    }

    fn forward_stage(
        &self,
        header: &RpcStageFrameHeader,
        input_payload: &[u8],
        out_payload: &mut Vec<u8>,
    ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
        let expected = header.expected_activation_bytes();
        if input_payload.len() != expected {
            return Err((
                RpcErrorCode::ShapeMismatch,
                format!(
                    "expected {} activation bytes for {}x{} {:?}, got {}",
                    expected,
                    header.batch_tokens,
                    header.hidden_dim,
                    header.wire_dtype,
                    input_payload.len()
                ),
            ));
        }
        let end_pos = header.start_pos.saturating_add(header.batch_tokens as u32);
        self.seq_kv_len
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(header.seq_id, end_pos);
        out_payload.clear();
        out_payload.extend_from_slice(input_payload);
        let mut resp = *header;
        resp.op_kind = OpKind::ResponseOk;
        resp.flags |= flags::IS_RESPONSE;
        resp.payload_bytes = out_payload.len() as u32;
        Ok(resp)
    }

    fn kv_rollback(
        &self,
        seq_id: u32,
        payload: KvRollbackPayload,
    ) -> Result<(), (RpcErrorCode, String)> {
        self.seq_kv_len
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(seq_id, payload.new_kv_len);
        self.seq_ssm_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(seq_id, payload.ssm_snapshot_slot);
        Ok(())
    }

    fn checkpoint_ssm(
        &self,
        seq_id: u32,
        payload: CheckpointSsmPayload,
    ) -> Result<u16, (RpcErrorCode, String)> {
        let mut guard = self
            .seq_ssm_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if payload.restore == 0 {
            guard.insert(seq_id, payload.snapshot_slot);
            Ok(payload.snapshot_slot)
        } else {
            let slot = guard.get(&seq_id).copied().unwrap_or(payload.snapshot_slot);
            Ok(slot)
        }
    }
}

/// Live telemetry counters for [`OfloRpcServer`].
#[derive(Debug, Default)]
pub struct RpcServerMetrics {
    pub connections_accepted: AtomicU64,
    pub frames_processed: AtomicU64,
    pub frames_rejected_epoch: AtomicU64,
    pub bytes_rx: AtomicU64,
    pub bytes_tx: AtomicU64,
}

/// Running handle to a spawned `OfloRpcServer`.
pub struct RpcServerHandle {
    pub local_addr: SocketAddr,
    pub epoch: Arc<AtomicU64>,
    pub metrics: Arc<RpcServerMetrics>,
    shutdown_tx: watch::Sender<bool>,
    join_handle: tokio::task::JoinHandle<()>,
}

impl RpcServerHandle {
    /// Updates the minimum fenced `cluster_epoch` (never decreases).
    pub fn advance_cluster_epoch(&self, new_epoch: u64) {
        let _ = self.epoch.fetch_max(new_epoch, Ordering::SeqCst);
    }

    pub async fn shutdown(self) {
        let _ = self.shutdown_tx.send(true);
        let _ = self.join_handle.await;
    }
}

/// Spawns an `OFRP` TCP server on `cfg.bind_addr` backed by `executor`.
pub async fn spawn_rpc_server(
    cfg: RpcServerConfig,
    executor: Arc<dyn StageExecutor>,
) -> io::Result<RpcServerHandle> {
    let listener = TcpListener::bind(cfg.bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let epoch = Arc::new(AtomicU64::new(cfg.min_cluster_epoch));
    let metrics = Arc::new(RpcServerMetrics::default());
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

    let epoch_clone = Arc::clone(&epoch);
    let metrics_clone = Arc::clone(&metrics);
    let ratchet = cfg.ratchet_epoch;

    let join_handle = tokio::spawn(async move {
        loop {
            tokio::select! {
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
                accepted = listener.accept() => {
                    match accepted {
                        Ok((stream, _peer)) => {
                            let _ = configure_ofrp_socket(&stream);
                            metrics_clone.connections_accepted.fetch_add(1, Ordering::Relaxed);
                            let exec = Arc::clone(&executor);
                            let ep = Arc::clone(&epoch_clone);
                            let met = Arc::clone(&metrics_clone);
                            let conn_shutdown = shutdown_rx.clone();
                            tokio::spawn(async move {
                                let _ = handle_connection(stream, exec, ep, ratchet, met, conn_shutdown).await;
                            });
                        }
                        Err(_) => break,
                    }
                }
            }
        }
    });

    Ok(RpcServerHandle {
        local_addr,
        epoch,
        metrics,
        shutdown_tx,
        join_handle,
    })
}

fn unix_now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as u64)
        .unwrap_or(0)
}

async fn handle_connection(
    mut stream: TcpStream,
    executor: Arc<dyn StageExecutor>,
    epoch: Arc<AtomicU64>,
    ratchet_epoch: bool,
    metrics: Arc<RpcServerMetrics>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<(), ProtocolError> {
    // Reusable per-connection buffers eliminate heap allocations during hot ForwardStage hops.
    let mut header_buf = [0u8; OFRP_HEADER_BYTES];
    let mut req_payload = Vec::<u8>::with_capacity(64 * 1024);
    let mut resp_payload = Vec::<u8>::with_capacity(64 * 1024);

    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    return Ok(());
                }
            }
            read_res = stream.read_exact(&mut header_buf) => {
                match read_res {
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                    Err(e) => return Err(ProtocolError::Io(e)),
                }
            }
        }

        let header = RpcStageFrameHeader::decode(&header_buf)?;
        let plen = header.payload_bytes as usize;
        req_payload.resize(plen, 0);
        if plen > 0 {
            stream.read_exact(&mut req_payload).await?;
        }
        metrics
            .bytes_rx
            .fetch_add((OFRP_HEADER_BYTES + plen) as u64, Ordering::Relaxed);
        metrics.frames_processed.fetch_add(1, Ordering::Relaxed);

        // Enforce cluster_epoch fencing on every request frame.
        let floor_epoch = epoch.load(Ordering::Acquire);
        if header.cluster_epoch < floor_epoch {
            metrics
                .frames_rejected_epoch
                .fetch_add(1, Ordering::Relaxed);
            write_error_frame(
                &mut stream,
                &header,
                floor_epoch,
                RpcErrorCode::StaleClusterEpoch,
                format!(
                    "stale cluster_epoch {} < server epoch {}",
                    header.cluster_epoch, floor_epoch
                ),
                &mut resp_payload,
                &metrics,
            )
            .await?;
            continue;
        }
        if ratchet_epoch && header.cluster_epoch > floor_epoch {
            epoch.fetch_max(header.cluster_epoch, Ordering::AcqRel);
        }
        let active_epoch = epoch.load(Ordering::Acquire);

        resp_payload.clear();
        match header.op_kind {
            OpKind::Ping => {
                let client_ts = serde_json::from_slice::<PingPayload>(&req_payload)
                    .map(|p| p.client_ts_us)
                    .unwrap_or(0);
                let pong = PingPayload {
                    client_ts_us: client_ts,
                    server_ts_us: unix_now_us(),
                    server_epoch: active_epoch,
                    protocol_ver: OFRP_PROTOCOL_VER,
                    device: executor.device_name(),
                    free_vram_mb: executor.free_vram_mb(),
                };
                if let Ok(bytes) = serde_json::to_vec(&pong) {
                    resp_payload.extend_from_slice(&bytes);
                }
                let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                rh.flags = flags::IS_RESPONSE;
                rh.payload_bytes = resp_payload.len() as u32;
                write_frame(&mut stream, &rh, &resp_payload, &metrics).await?;
            }
            OpKind::LoadPlan => match serde_json::from_slice::<LoadPlanRequest>(&req_payload) {
                Ok(plan_req) => match executor.load_plan(&plan_req) {
                    Ok(plan_resp) => {
                        let bytes = serde_json::to_vec(&plan_resp).unwrap_or_default();
                        resp_payload.extend_from_slice(&bytes);
                        let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                        rh.stage_id = plan_resp.stage_id;
                        rh.flags = flags::IS_RESPONSE;
                        rh.payload_bytes = resp_payload.len() as u32;
                        write_frame(&mut stream, &rh, &resp_payload, &metrics).await?;
                    }
                    Err((code, msg)) => {
                        write_error_frame(
                            &mut stream,
                            &header,
                            active_epoch,
                            code,
                            msg,
                            &mut resp_payload,
                            &metrics,
                        )
                        .await?;
                    }
                },
                Err(e) => {
                    write_error_frame(
                        &mut stream,
                        &header,
                        active_epoch,
                        RpcErrorCode::InvalidRequest,
                        format!("invalid LoadPlan JSON: {e}"),
                        &mut resp_payload,
                        &metrics,
                    )
                    .await?;
                }
            },
            OpKind::ForwardStage => match executor.forward_stage(&header, &req_payload, &mut resp_payload) {
                Ok(mut rh) => {
                    rh.op_kind = OpKind::ResponseOk;
                    rh.cluster_epoch = active_epoch;
                    rh.flags |= flags::IS_RESPONSE;
                    rh.payload_bytes = resp_payload.len() as u32;
                    write_frame(&mut stream, &rh, &resp_payload, &metrics).await?;
                }
                Err((code, msg)) => {
                    write_error_frame(
                        &mut stream,
                        &header,
                        active_epoch,
                        code,
                        msg,
                        &mut resp_payload,
                        &metrics,
                    )
                    .await?;
                }
            },
            OpKind::KvRollback => match KvRollbackPayload::decode(&req_payload) {
                Ok(rb) => match executor.kv_rollback(header.seq_id, rb) {
                    Ok(()) => {
                        let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                        rh.seq_id = header.seq_id;
                        rh.start_pos = rb.new_kv_len;
                        rh.flags = flags::IS_RESPONSE;
                        write_frame(&mut stream, &rh, &[], &metrics).await?;
                    }
                    Err((code, msg)) => {
                        write_error_frame(
                            &mut stream,
                            &header,
                            active_epoch,
                            code,
                            msg,
                            &mut resp_payload,
                            &metrics,
                        )
                        .await?;
                    }
                },
                Err(e) => {
                    write_error_frame(
                        &mut stream,
                        &header,
                        active_epoch,
                        RpcErrorCode::InvalidRequest,
                        e.to_string(),
                        &mut resp_payload,
                        &metrics,
                    )
                    .await?;
                }
            },
            OpKind::CheckpointSsm => match CheckpointSsmPayload::decode(&req_payload) {
                Ok(ckpt) => match executor.checkpoint_ssm(header.seq_id, ckpt) {
                    Ok(slot) => {
                        let out = CheckpointSsmPayload {
                            snapshot_slot: slot,
                            restore: ckpt.restore,
                            reserved: 0,
                        };
                        let bytes = out.encode();
                        let mut rh = RpcStageFrameHeader::new(OpKind::ResponseOk, active_epoch);
                        rh.seq_id = header.seq_id;
                        rh.flags = flags::IS_RESPONSE;
                        rh.payload_bytes = bytes.len() as u32;
                        write_frame(&mut stream, &rh, &bytes, &metrics).await?;
                    }
                    Err((code, msg)) => {
                        write_error_frame(
                            &mut stream,
                            &header,
                            active_epoch,
                            code,
                            msg,
                            &mut resp_payload,
                            &metrics,
                        )
                        .await?;
                    }
                },
                Err(e) => {
                    write_error_frame(
                        &mut stream,
                        &header,
                        active_epoch,
                        RpcErrorCode::InvalidRequest,
                        e.to_string(),
                        &mut resp_payload,
                        &metrics,
                    )
                    .await?;
                }
            },
            OpKind::ResponseOk | OpKind::ResponseErr => {
                write_error_frame(
                    &mut stream,
                    &header,
                    active_epoch,
                    RpcErrorCode::InvalidRequest,
                    "unexpected response op sent to server".to_string(),
                    &mut resp_payload,
                    &metrics,
                )
                .await?;
            }
        }
    }
}

async fn write_frame(
    stream: &mut TcpStream,
    header: &RpcStageFrameHeader,
    payload: &[u8],
    metrics: &RpcServerMetrics,
) -> io::Result<()> {
    let encoded = header.encode();
    stream.write_all(&encoded).await?;
    if !payload.is_empty() {
        stream.write_all(payload).await?;
    }
    stream.flush().await?;
    metrics
        .bytes_tx
        .fetch_add((OFRP_HEADER_BYTES + payload.len()) as u64, Ordering::Relaxed);
    Ok(())
}

async fn write_error_frame(
    stream: &mut TcpStream,
    req_header: &RpcStageFrameHeader,
    server_epoch: u64,
    code: RpcErrorCode,
    message: String,
    scratch: &mut Vec<u8>,
    metrics: &RpcServerMetrics,
) -> io::Result<()> {
    scratch.clear();
    let err = ErrorPayload {
        code,
        server_epoch,
        message,
    };
    if let Ok(bytes) = serde_json::to_vec(&err) {
        scratch.extend_from_slice(&bytes);
    }
    let mut rh = RpcStageFrameHeader::new(OpKind::ResponseErr, server_epoch);
    rh.seq_id = req_header.seq_id;
    rh.stage_id = req_header.stage_id;
    rh.flags = flags::IS_RESPONSE;
    rh.payload_bytes = scratch.len() as u32;
    write_frame(stream, &rh, scratch, metrics).await
}
