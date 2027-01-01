//! Persistent low-latency `OFRP` TCP client with double-buffered aligned frame buffers,
//! pipelined micro-batch framing, `TCP_NODELAY` + Windows `SIO_TCP_SET_ACK_FREQUENCY`, and
//! `cluster_epoch` fencing for 1GbE / 2.5GbE / 10GbE / `EthernetDirect` clusters.

use crate::protocol::{
    configure_ofrp_pre_connect_socket, configure_ofrp_socket_with_profile,
    decode_activations_for_header, decode_activations_for_header_into, validate_rpc_peer_ip,
    AlignedFrameBuffer, CheckpointSsmPayload, ErrorPayload, HeartbeatPayload, KvRollbackPayload,
    LanLinkProfile, LoadPlanRequest, LoadPlanResponse, NegotiateCapsRequest,
    NegotiateCapsResponse, OfrpWireCodec, OpKind, PingPayload, ProtocolError, RpcErrorCode,
    RpcStageFrameHeader, SocketTuningReport, WireDtype, OFRP_DEFAULT_FRAME_CAPACITY,
    OFRP_HEADER_BYTES, OFRP_PROTOCOL_VER,
};
use std::io;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpSocket, TcpStream};
use tokio::sync::{mpsc, Semaphore};

/// Maximum TX payload size coalesced into a single aligned TX frame buffer (4 MiB).
/// Larger diagnostic/prefill frames fall back to header + slice streaming to bound RAM.
const MAX_COALESCED_RAW_TX_BYTES: usize = 4 * 1024 * 1024;
/// Default TCP connect timeout for OFRP v2 peers.
pub const DEFAULT_OFRP_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Default per-frame socket read/write timeout for OFRP v2 peers.
pub const DEFAULT_OFRP_IO_TIMEOUT: Duration = Duration::from_secs(15);
/// Bounded reconnect attempts when healing a dropped/timed-out OFRP stream.
const MAX_STREAM_HEAL_ATTEMPTS: u32 = 3;
/// Initial backoff between stream-heal reconnect probes.
const STREAM_HEAL_BACKOFF_MIN: Duration = Duration::from_millis(25);

/// Configuration for [`OfloRpcClient::connect_with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OfloRpcClientConfig {
    pub cluster_epoch: u64,
    pub link_profile: LanLinkProfile,
    /// Double-buffered micro-batch pipeline depth (`1..=16`; default `2` for `EthernetDirect`).
    pub pipeline_depth: usize,
    /// Initial 4 KiB page-aligned TX/RX frame buffer capacity in bytes.
    pub initial_frame_capacity: usize,
    /// Attempts OS physical page pinning (`VirtualLock` on Windows) for TX/RX frame buffers.
    pub pin_frame_buffers: bool,
    /// When `true`, also rejects `ResponseOk` frames whose `cluster_epoch < client.cluster_epoch`.
    pub strict_epoch_fence: bool,
    /// Bounded TCP connect timeout (default `5 s`).
    pub connect_timeout: Duration,
    /// Bounded per-frame socket write/read timeout (default `15 s`).
    pub io_timeout: Duration,
}

impl OfloRpcClientConfig {
    pub fn for_epoch(cluster_epoch: u64) -> Self {
        Self {
            cluster_epoch,
            link_profile: LanLinkProfile::EthernetDirect,
            pipeline_depth: LanLinkProfile::EthernetDirect.default_pipeline_depth(),
            initial_frame_capacity: OFRP_DEFAULT_FRAME_CAPACITY,
            pin_frame_buffers: true,
            strict_epoch_fence: false,
            connect_timeout: DEFAULT_OFRP_CONNECT_TIMEOUT,
            io_timeout: DEFAULT_OFRP_IO_TIMEOUT,
        }
    }

    pub fn with_link_profile(mut self, profile: LanLinkProfile) -> Self {
        self.link_profile = profile;
        self.pipeline_depth = profile.default_pipeline_depth();
        self
    }

    pub fn with_pipeline_depth(mut self, depth: usize) -> Self {
        self.pipeline_depth = depth.clamp(1, 16);
        self
    }

    pub fn with_strict_epoch_fence(mut self, strict: bool) -> Self {
        self.strict_epoch_fence = strict;
        self
    }

    pub fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout.max(Duration::from_millis(10));
        self
    }

    pub fn with_io_timeout(mut self, timeout: Duration) -> Self {
        self.io_timeout = timeout.max(Duration::from_millis(10));
        self
    }
}

/// One micro-batch stage execution descriptor submitted to [`OfloRpcClient::forward_microbatch_pipelined`].
#[derive(Debug, Clone, Copy)]
pub struct MicroBatchStageReq<'a> {
    pub stage_id: u16,
    pub seq_id: u32,
    pub start_pos: u32,
    pub batch_tokens: u16,
    pub hidden_dim: u16,
    pub wire_dtype: WireDtype,
    pub frame_flags: u8,
    pub input_f32: &'a [f32],
}

/// Live client telemetry snapshot for SLA verification (`< 10 us` framing, `<= 0.85 ms` hop).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OfloRpcClientStats {
    pub frames_sent: u64,
    pub frames_received: u64,
    pub bytes_tx: u64,
    pub bytes_rx: u64,
    pub last_rtt_us: u64,
    pub last_framing_ns: u64,
    pub max_framing_ns: u64,
    pub epoch_rejections: u64,
    pub hop_budget_us: u64,
    pub hop_budget_breaches: u64,
    pub tx_buffer_allocs: u64,
    pub rx_buffer_allocs: u64,
    pub tx_buffers_aligned_64: bool,
    pub rx_buffer_aligned_64: bool,
    pub tx_buffers_page_aligned: bool,
    pub rx_buffer_page_aligned: bool,
    pub tx_buffers_pinned: bool,
    pub rx_buffer_pinned: bool,
    pub reconnect_count: u64,
    pub io_timeout_count: u64,
    pub socket_reset_count: u64,
    pub socket_tuning: SocketTuningReport,
}

/// Single-syscall buffered reader backed by a reusable 4 KiB page-aligned [`AlignedFrameBuffer`].
///
/// Pulls header + payload (and any pipelined follow-on responses already queued in the kernel
/// socket buffer) in a single `read()` syscall without redundant zero-fills or heap allocations.
struct AlignedRxStream {
    buf: AlignedFrameBuffer,
    read_pos: usize,
    write_pos: usize,
    last_payload_start: usize,
    last_payload_end: usize,
}

impl AlignedRxStream {
    fn new(initial_cap: usize, pin: bool) -> Self {
        let cap = initial_cap.max(OFRP_DEFAULT_FRAME_CAPACITY);
        let buf = if pin {
            AlignedFrameBuffer::with_capacity_pinned(cap)
        } else {
            AlignedFrameBuffer::with_capacity(cap)
        };
        Self {
            buf,
            read_pos: 0,
            write_pos: 0,
            last_payload_start: 0,
            last_payload_end: 0,
        }
    }

    #[inline]
    fn last_payload(&self) -> &[u8] {
        &self.buf.as_capacity_slice()[self.last_payload_start..self.last_payload_end]
    }

    /// Discards any unread or partial bytes so a reconnected TCP stream starts cleanly aligned.
    #[inline]
    fn reset(&mut self) {
        self.read_pos = 0;
        self.write_pos = 0;
        self.last_payload_start = 0;
        self.last_payload_end = 0;
    }

    #[inline]
    fn compact_if_needed(&mut self, needed_total: usize) {
        if self.read_pos == self.write_pos {
            self.read_pos = 0;
            self.write_pos = 0;
            return;
        }
        let available_tail = self.buf.capacity().saturating_sub(self.read_pos);
        if self.read_pos > 0 && available_tail < needed_total {
            let unread = self.write_pos - self.read_pos;
            self.buf
                .as_capacity_mut()
                .copy_within(self.read_pos..self.write_pos, 0);
            self.read_pos = 0;
            self.write_pos = unread;
        }
    }

    async fn read_next_frame<R: AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
    ) -> Result<(RpcStageFrameHeader, usize), ProtocolError> {
        if self.read_pos == self.write_pos {
            self.read_pos = 0;
            self.write_pos = 0;
        }

        // 1. Ensure at least OFRP_HEADER_BYTES are buffered (usually satisfied in 1 read syscall).
        while self.write_pos - self.read_pos < OFRP_HEADER_BYTES {
            self.compact_if_needed(OFRP_HEADER_BYTES);
            if self.buf.capacity() < self.read_pos + OFRP_HEADER_BYTES {
                self.buf.reserve(self.read_pos + OFRP_HEADER_BYTES);
            }
            let cap = self.buf.capacity();
            let dst = &mut self.buf.as_capacity_mut()[self.write_pos..cap];
            let n = reader.read(dst).await?;
            if n == 0 {
                return Err(ProtocolError::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "peer closed OFRP stream (recv returned 0) while reading frame header",
                )));
            }
            self.write_pos += n;
        }

        let header = RpcStageFrameHeader::decode_slice(
            &self.buf.as_capacity_slice()[self.read_pos..self.read_pos + OFRP_HEADER_BYTES],
        )?;
        let plen = header.payload_bytes as usize;
        let total = OFRP_HEADER_BYTES
            .checked_add(plen)
            .ok_or_else(|| ProtocolError::InvalidPayload("RX frame size overflow".into()))?;

        // 2. Ensure capacity and read remaining payload bytes (0 syscalls if already buffered!).
        self.compact_if_needed(total);
        if self.buf.capacity() < self.read_pos + total {
            // Preserve buffered bytes across growth by setting logical len temporarily.
            self.buf.set_len(self.write_pos);
            self.buf.reserve(self.read_pos + total);
        }
        while self.write_pos - self.read_pos < total {
            let cap = self.buf.capacity();
            let dst = &mut self.buf.as_capacity_mut()[self.write_pos..cap];
            let n = reader.read(dst).await?;
            if n == 0 {
                return Err(ProtocolError::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "peer closed OFRP stream (recv returned 0) while reading frame payload",
                )));
            }
            self.write_pos += n;
        }

        self.last_payload_start = self.read_pos + OFRP_HEADER_BYTES;
        self.last_payload_end = self.read_pos + total;
        self.read_pos += total;
        Ok((header, total))
    }
}

/// Client connection to a remote or loopback `oflo-rpc` stage worker.
pub struct OfloRpcClient {
    addr: SocketAddr,
    stream: TcpStream,
    cluster_epoch: u64,
    min_observed_server_epoch: u64,
    strict_epoch_fence: bool,
    link_profile: LanLinkProfile,
    pipeline_depth: usize,
    connect_timeout: Duration,
    io_timeout: Duration,
    socket_tuning: SocketTuningReport,
    /// Double-buffered 4 KiB page-aligned / 64B cache-line-aligned TX frame slots.
    tx_slots: [AlignedFrameBuffer; 2],
    tx_active: usize,
    /// Single-syscall aligned RX frame stream.
    rx_stream: AlignedRxStream,
    last_rtt_us: u64,
    last_framing_ns: u64,
    max_framing_ns: u64,
    frames_sent: u64,
    frames_received: u64,
    bytes_tx: u64,
    bytes_rx: u64,
    epoch_rejections: u64,
    hop_budget_breaches: u64,
    reconnect_count: u64,
    io_timeout_count: u64,
    socket_reset_count: u64,
    /// Set after a timeout, RST, EOF, or broken pipe so the next RPC heals via reconnect.
    stream_broken: bool,
}

impl OfloRpcClient {
    /// Connects to `addr` with `TCP_NODELAY`, Windows Delayed-ACK disabled, and 4 MiB buffers
    /// tuned for `EthernetDirect` (`<= 0.85 ms` hop budget).
    pub async fn connect(addr: SocketAddr, cluster_epoch: u64) -> Result<Self, ProtocolError> {
        let mut cfg = OfloRpcClientConfig::for_epoch(cluster_epoch);
        if addr.ip().is_loopback() {
            cfg.link_profile = LanLinkProfile::Loopback;
            cfg.pipeline_depth = LanLinkProfile::Loopback.default_pipeline_depth();
        }
        Self::connect_with_config(addr, cfg).await
    }

    async fn establish_tuned_stream(
        addr: SocketAddr,
        link_profile: LanLinkProfile,
        connect_timeout: Duration,
    ) -> Result<(TcpStream, SocketTuningReport), ProtocolError> {
        validate_rpc_peer_ip(addr.ip()).map_err(|reason| {
            ProtocolError::Io(io::Error::new(io::ErrorKind::PermissionDenied, reason))
        })?;
        let sock = if addr.is_ipv4() {
            TcpSocket::new_v4()?
        } else {
            TcpSocket::new_v6()?
        };
        // Set TCP_NODELAY and SO_SNDBUF/SO_RCVBUF BEFORE connect() so TCP SYN window scaling
        // negotiates the full 2–8 MiB window immediately.
        configure_ofrp_pre_connect_socket(&sock, link_profile);
        let stream = tokio::time::timeout(connect_timeout, sock.connect(addr))
            .await
            .map_err(|_| ProtocolError::Timeout {
                op: "connect",
                timeout_ms: connect_timeout.as_millis() as u64,
            })??;
        let socket_tuning = configure_ofrp_socket_with_profile(&stream, link_profile)?;
        Ok((stream, socket_tuning))
    }

    /// Connects to `addr` with explicit [`OfloRpcClientConfig`] (link profile, pipeline depth,
    /// buffer pinning, bounded timeouts, and strict epoch fencing).
    pub async fn connect_with_config(
        addr: SocketAddr,
        config: OfloRpcClientConfig,
    ) -> Result<Self, ProtocolError> {
        let (stream, socket_tuning) =
            Self::establish_tuned_stream(addr, config.link_profile, config.connect_timeout).await?;

        let make_tx = || {
            if config.pin_frame_buffers {
                AlignedFrameBuffer::with_capacity_pinned(config.initial_frame_capacity)
            } else {
                AlignedFrameBuffer::with_capacity(config.initial_frame_capacity)
            }
        };

        Ok(Self {
            addr,
            stream,
            cluster_epoch: config.cluster_epoch,
            min_observed_server_epoch: 0,
            strict_epoch_fence: config.strict_epoch_fence,
            link_profile: config.link_profile,
            pipeline_depth: config.pipeline_depth.clamp(1, 16),
            connect_timeout: config.connect_timeout,
            io_timeout: config.io_timeout,
            socket_tuning,
            tx_slots: [make_tx(), make_tx()],
            tx_active: 0,
            rx_stream: AlignedRxStream::new(
                config.initial_frame_capacity,
                config.pin_frame_buffers,
            ),
            last_rtt_us: 0,
            last_framing_ns: 0,
            max_framing_ns: 0,
            frames_sent: 0,
            frames_received: 0,
            bytes_tx: 0,
            bytes_rx: 0,
            epoch_rejections: 0,
            hop_budget_breaches: 0,
            reconnect_count: 0,
            io_timeout_count: 0,
            socket_reset_count: 0,
            stream_broken: false,
        })
    }

    /// Performs a clean, epoch-fenced reconnect after a socket reset, EOF, or I/O timeout:
    /// - Enforces monotonic `new_epoch >= self.cluster_epoch` (rejecting regressions).
    /// - Opens a fresh tuned TCP connection with bounded `connect_timeout` **before** dropping
    ///   the previous socket, so a failed connect leaves the caller able to retry.
    /// - Discards any partial/stale RX bytes (`rx_stream.reset()`).
    /// - Executes an epoch-fenced `OpKind::Ping` handshake to verify the peer is healthy.
    pub async fn reconnect_with_epoch(
        &mut self,
        new_epoch: u64,
    ) -> Result<PingPayload, ProtocolError> {
        if new_epoch < self.cluster_epoch {
            self.epoch_rejections += 1;
            return Err(ProtocolError::StaleEpoch {
                got: new_epoch,
                expected_min: self.cluster_epoch,
            });
        }
        let (stream, tuning) =
            match Self::establish_tuned_stream(self.addr, self.link_profile, self.connect_timeout)
                .await
            {
                Ok(pair) => pair,
                Err(err) => {
                    if err.is_reconnectable() {
                        self.stream_broken = true;
                    }
                    return Err(err);
                }
            };
        let _ = tokio::time::timeout(Duration::from_millis(50), self.stream.shutdown()).await;
        self.stream = stream;
        self.socket_tuning = tuning;
        self.cluster_epoch = new_epoch;
        if self.strict_epoch_fence {
            self.min_observed_server_epoch = self.min_observed_server_epoch.max(new_epoch);
        }
        self.rx_stream.reset();
        self.stream_broken = false;
        self.reconnect_count = self.reconnect_count.saturating_add(1);
        match self.ping_inner().await {
            Ok(pong) => Ok(pong),
            Err(err) => {
                self.mark_stream_broken(&err);
                Err(err)
            }
        }
    }

    fn mark_stream_broken(&mut self, err: &ProtocolError) {
        if err.is_reconnectable() {
            self.stream_broken = true;
        }
    }

    /// Reconnects with a bumped epoch when a previous RPC left the TCP stream poisoned
    /// (timeout, RST, EOF). Retries connect/handshake with short backoff so a worker that is
    /// still binding can be reached.
    async fn heal_if_broken(&mut self) -> Result<(), ProtocolError> {
        if !self.stream_broken {
            return Ok(());
        }
        let next_epoch = self.cluster_epoch.saturating_add(1);
        let mut delay = STREAM_HEAL_BACKOFF_MIN;
        let mut last_err: Option<ProtocolError> = None;
        for attempt in 0..MAX_STREAM_HEAL_ATTEMPTS {
            match self.reconnect_with_epoch(next_epoch).await {
                Ok(_) => return Ok(()),
                Err(err) if err.is_reconnectable() => {
                    last_err = Some(err);
                    if attempt + 1 < MAX_STREAM_HEAL_ATTEMPTS {
                        tokio::time::sleep(delay).await;
                        delay = delay.saturating_mul(2).min(Duration::from_millis(200));
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            ProtocolError::Io(io::Error::new(
                io::ErrorKind::NotConnected,
                "OFRP stream broken; heal reconnects exhausted",
            ))
        }))
    }

    fn patch_tx_slot_epoch(&mut self, slot: usize) {
        let epoch = self.cluster_epoch;
        let slice = self.tx_slots[slot].as_mut_slice();
        if slice.len() >= OFRP_HEADER_BYTES {
            slice[8..16].copy_from_slice(&epoch.to_le_bytes());
        }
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

    pub fn link_profile(&self) -> LanLinkProfile {
        self.link_profile
    }

    pub fn hop_budget_us(&self) -> u64 {
        self.link_profile.hop_budget_us()
    }

    pub fn pipeline_depth(&self) -> usize {
        self.pipeline_depth
    }

    pub fn set_pipeline_depth(&mut self, depth: usize) {
        self.pipeline_depth = depth.clamp(1, 16);
    }

    pub fn stats(&self) -> OfloRpcClientStats {
        OfloRpcClientStats {
            frames_sent: self.frames_sent,
            frames_received: self.frames_received,
            bytes_tx: self.bytes_tx,
            bytes_rx: self.bytes_rx,
            last_rtt_us: self.last_rtt_us,
            last_framing_ns: self.last_framing_ns,
            max_framing_ns: self.max_framing_ns,
            epoch_rejections: self.epoch_rejections,
            hop_budget_us: self.link_profile.hop_budget_us(),
            hop_budget_breaches: self.hop_budget_breaches,
            tx_buffer_allocs: self.tx_slots[0].alloc_count() + self.tx_slots[1].alloc_count(),
            rx_buffer_allocs: self.rx_stream.buf.alloc_count(),
            tx_buffers_aligned_64: self.tx_slots[0].is_aligned_64()
                && self.tx_slots[1].is_aligned_64(),
            rx_buffer_aligned_64: self.rx_stream.buf.is_aligned_64(),
            tx_buffers_page_aligned: self.tx_slots[0].is_page_aligned()
                && self.tx_slots[1].is_page_aligned(),
            rx_buffer_page_aligned: self.rx_stream.buf.is_page_aligned(),
            tx_buffers_pinned: self.tx_slots[0].is_pinned() && self.tx_slots[1].is_pinned(),
            rx_buffer_pinned: self.rx_stream.buf.is_pinned(),
            reconnect_count: self.reconnect_count,
            io_timeout_count: self.io_timeout_count,
            socket_reset_count: self.socket_reset_count,
            socket_tuning: self.socket_tuning,
        }
    }

    #[inline]
    fn record_framing_ns(&mut self, ns: u64) {
        self.last_framing_ns = ns;
        if ns > self.max_framing_ns {
            self.max_framing_ns = ns;
        }
    }

    #[inline]
    fn record_hop_rtt_us(&mut self, rtt_us: u64) {
        self.last_rtt_us = rtt_us;
        if rtt_us > self.link_profile.hop_budget_us() {
            self.hop_budget_breaches += 1;
        }
    }

    /// Interprets response header + payload and enforces `cluster_epoch` fencing cleanly.
    fn inspect_response(
        client_epoch: u64,
        strict_epoch_fence: bool,
        min_observed_server_epoch: &mut u64,
        epoch_rejections: &mut u64,
        resp_hdr: RpcStageFrameHeader,
        payload: &[u8],
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        if resp_hdr.op_kind == OpKind::ResponseErr {
            let err_payload = serde_json::from_slice::<ErrorPayload>(payload).unwrap_or_else(|_| {
                ErrorPayload {
                    code: RpcErrorCode::ExecutionFailed,
                    server_epoch: resp_hdr.cluster_epoch,
                    message: String::from_utf8_lossy(payload).into_owned(),
                }
            });
            if err_payload.code == RpcErrorCode::StaleClusterEpoch {
                *epoch_rejections += 1;
                *min_observed_server_epoch =
                    (*min_observed_server_epoch).max(err_payload.server_epoch);
                return Err(ProtocolError::StaleEpoch {
                    got: client_epoch,
                    expected_min: err_payload.server_epoch,
                });
            }
            return Err(ProtocolError::RemoteError(err_payload));
        }

        // Guard against split-brain / downgraded server epoch regression on an established session.
        if resp_hdr.cluster_epoch < *min_observed_server_epoch {
            *epoch_rejections += 1;
            return Err(ProtocolError::StaleEpoch {
                got: resp_hdr.cluster_epoch,
                expected_min: *min_observed_server_epoch,
            });
        }
        if strict_epoch_fence && resp_hdr.cluster_epoch < client_epoch {
            *epoch_rejections += 1;
            return Err(ProtocolError::StaleEpoch {
                got: resp_hdr.cluster_epoch,
                expected_min: client_epoch,
            });
        }
        *min_observed_server_epoch = (*min_observed_server_epoch).max(resp_hdr.cluster_epoch);
        Ok(resp_hdr)
    }

    /// Sends a pre-encoded contiguous frame stored in `self.tx_slots[slot]` in ONE write syscall,
    /// reads the response in ONE buffered read syscall with bounded `io_timeout`, and validates
    /// epoch fencing.
    async fn roundtrip_prepared_slot(
        &mut self,
        slot: usize,
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        self.heal_if_broken().await?;
        self.roundtrip_prepared_slot_once(slot).await
    }

    async fn roundtrip_prepared_slot_once(
        &mut self,
        slot: usize,
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        self.patch_tx_slot_epoch(slot);
        let t0 = Instant::now();
        let tx_len = self.tx_slots[slot].len();
        let write_res = tokio::time::timeout(
            self.io_timeout,
            self.stream.write_all(self.tx_slots[slot].as_slice()),
        )
        .await;
        match write_res {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                self.socket_reset_count = self.socket_reset_count.saturating_add(1);
                let err = ProtocolError::Io(e);
                self.mark_stream_broken(&err);
                return Err(err);
            }
            Err(_) => {
                self.io_timeout_count = self.io_timeout_count.saturating_add(1);
                let err = ProtocolError::Timeout {
                    op: "write_frame",
                    timeout_ms: self.io_timeout.as_millis() as u64,
                };
                self.mark_stream_broken(&err);
                return Err(err);
            }
        }
        self.frames_sent += 1;
        self.bytes_tx += tx_len as u64;

        let read_res = tokio::time::timeout(
            self.io_timeout,
            self.rx_stream.read_next_frame(&mut self.stream),
        )
        .await;
        let (resp_hdr, rx_wire_bytes) = match read_res {
            Ok(Ok(pair)) => pair,
            Ok(Err(e)) => {
                if e.is_reconnectable() {
                    self.socket_reset_count = self.socket_reset_count.saturating_add(1);
                }
                self.mark_stream_broken(&e);
                return Err(e);
            }
            Err(_) => {
                self.io_timeout_count = self.io_timeout_count.saturating_add(1);
                let err = ProtocolError::Timeout {
                    op: "read_frame",
                    timeout_ms: self.io_timeout.as_millis() as u64,
                };
                self.mark_stream_broken(&err);
                return Err(err);
            }
        };
        self.frames_received += 1;
        self.bytes_rx += rx_wire_bytes as u64;
        self.record_hop_rtt_us(t0.elapsed().as_micros() as u64);

        let payload = self.rx_stream.last_payload();
        Self::inspect_response(
            self.cluster_epoch,
            self.strict_epoch_fence,
            &mut self.min_observed_server_epoch,
            &mut self.epoch_rejections,
            resp_hdr,
            payload,
        )
    }

    async fn roundtrip_raw(
        &mut self,
        header: &RpcStageFrameHeader,
        payload: &[u8],
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        self.heal_if_broken().await?;
        self.roundtrip_raw_once(header, payload).await
    }

    async fn roundtrip_raw_once(
        &mut self,
        header: &RpcStageFrameHeader,
        payload: &[u8],
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        let mut header = *header;
        header.cluster_epoch = self.cluster_epoch;
        if payload.len() <= MAX_COALESCED_RAW_TX_BYTES {
            let slot = self.tx_active;
            self.tx_active ^= 1;
            let tf0 = Instant::now();
            self.tx_slots[slot].write_frame_raw(&header, payload)?;
            self.record_framing_ns(tf0.elapsed().as_nanos() as u64);
            return self.roundtrip_prepared_slot_once(slot).await;
        }

        // Streaming fallback only for > 4 MiB raw payloads so TX buffer RAM stays bounded.
        let t0 = Instant::now();
        let encoded = header.encode();
        if let Err(err) = self.timed_write_all(&encoded, "write_frame").await {
            self.mark_stream_broken(&err);
            return Err(err);
        }
        if !payload.is_empty() {
            if let Err(err) = self.timed_write_all(payload, "write_frame").await {
                self.mark_stream_broken(&err);
                return Err(err);
            }
        }
        self.frames_sent += 1;
        self.bytes_tx += (OFRP_HEADER_BYTES + payload.len()) as u64;

        let read_res = tokio::time::timeout(
            self.io_timeout,
            self.rx_stream.read_next_frame(&mut self.stream),
        )
        .await;
        let (resp_hdr, rx_wire_bytes) = match read_res {
            Ok(Ok(pair)) => pair,
            Ok(Err(e)) => {
                if e.is_reconnectable() {
                    self.socket_reset_count = self.socket_reset_count.saturating_add(1);
                }
                self.mark_stream_broken(&e);
                return Err(e);
            }
            Err(_) => {
                self.io_timeout_count = self.io_timeout_count.saturating_add(1);
                let err = ProtocolError::Timeout {
                    op: "read_frame",
                    timeout_ms: self.io_timeout.as_millis() as u64,
                };
                self.mark_stream_broken(&err);
                return Err(err);
            }
        };
        self.frames_received += 1;
        self.bytes_rx += rx_wire_bytes as u64;
        self.record_hop_rtt_us(t0.elapsed().as_micros() as u64);

        let rx_payload = self.rx_stream.last_payload();
        Self::inspect_response(
            self.cluster_epoch,
            self.strict_epoch_fence,
            &mut self.min_observed_server_epoch,
            &mut self.epoch_rejections,
            resp_hdr,
            rx_payload,
        )
    }

    async fn timed_write_all(
        &mut self,
        bytes: &[u8],
        op: &'static str,
    ) -> Result<(), ProtocolError> {
        match tokio::time::timeout(self.io_timeout, self.stream.write_all(bytes)).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => {
                self.socket_reset_count = self.socket_reset_count.saturating_add(1);
                Err(ProtocolError::Io(e))
            }
            Err(_) => {
                self.io_timeout_count = self.io_timeout_count.saturating_add(1);
                Err(ProtocolError::Timeout {
                    op,
                    timeout_ms: self.io_timeout.as_millis() as u64,
                })
            }
        }
    }

    /// Probes server readiness, RTT, device identity, and active `cluster_epoch`.
    pub async fn ping(&mut self) -> Result<PingPayload, ProtocolError> {
        if self.stream_broken {
            let next_epoch = self.cluster_epoch.saturating_add(1);
            return self.reconnect_with_epoch(next_epoch).await;
        }
        self.ping_inner().await
    }

    async fn ping_inner(&mut self) -> Result<PingPayload, ProtocolError> {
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
        self.roundtrip_raw_once(&hdr, &payload).await?;
        serde_json::from_slice::<PingPayload>(self.rx_stream.last_payload())
            .map_err(|e| ProtocolError::InvalidPayload(format!("parse Ping response: {e}")))
    }

    /// Negotiates OFRP v2 capabilities (`OpKind::NegotiateCaps`) with the remote stage worker.
    pub async fn negotiate_caps(
        &mut self,
        req: &NegotiateCapsRequest,
    ) -> Result<NegotiateCapsResponse, ProtocolError> {
        let payload = serde_json::to_vec(req)
            .map_err(|e| ProtocolError::InvalidPayload(format!("serialize NegotiateCaps: {e}")))?;
        let mut hdr = RpcStageFrameHeader::new(OpKind::NegotiateCaps, self.cluster_epoch);
        hdr.payload_bytes = payload.len() as u32;
        self.roundtrip_raw(&hdr, &payload).await?;
        serde_json::from_slice::<NegotiateCapsResponse>(self.rx_stream.last_payload()).map_err(
            |e| ProtocolError::InvalidPayload(format!("parse NegotiateCaps response: {e}")),
        )
    }

    /// Sends an OFRP v2 liveness `OpKind::Heartbeat` frame and returns the server's epoch & VRAM ack.
    pub async fn heartbeat(&mut self, seq_num: u64) -> Result<HeartbeatPayload, ProtocolError> {
        let now_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_micros() as u64)
            .unwrap_or(0);
        let req = HeartbeatPayload {
            seq_num,
            client_ts_us: now_us,
            server_ts_us: 0,
            server_epoch: self.cluster_epoch,
            free_vram_mb: 0,
        };
        let payload = serde_json::to_vec(&req)
            .map_err(|e| ProtocolError::InvalidPayload(format!("serialize Heartbeat: {e}")))?;
        let mut hdr = RpcStageFrameHeader::new(OpKind::Heartbeat, self.cluster_epoch);
        hdr.payload_bytes = payload.len() as u32;
        self.roundtrip_raw(&hdr, &payload).await?;
        serde_json::from_slice::<HeartbeatPayload>(self.rx_stream.last_payload())
            .map_err(|e| ProtocolError::InvalidPayload(format!("parse Heartbeat response: {e}")))
    }

    /// Executes one `ForwardStage` hop using an [`OfrpWireCodec`] (`F32Exact` default for `m=1`,
    /// `Bf16Exact`, `ScaledFp8E4M3` with `OFRP_FLAG_SCALED_FP8`, or `Fp16`).
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_stage_with_codec(
        &mut self,
        stage_id: u16,
        seq_id: u32,
        start_pos: u32,
        batch_tokens: u16,
        hidden_dim: u16,
        codec: OfrpWireCodec,
        frame_flags: u8,
        input_f32: &[f32],
        out_f32: &mut Vec<f32>,
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        self.forward_stage_f32(
            stage_id,
            seq_id,
            start_pos,
            batch_tokens,
            hidden_dim,
            codec.wire_dtype(),
            frame_flags | codec.extra_flags(),
            input_f32,
            out_f32,
        )
        .await
    }

    /// Instructs the worker to load a contiguous layer range for `stage_id`.
    /// Enforces `layer_start < layer_end` and strict `contract_digest` parity when non-zero.
    pub async fn load_plan(
        &mut self,
        plan: &LoadPlanRequest,
    ) -> Result<LoadPlanResponse, ProtocolError> {
        if plan.layer_start >= plan.layer_end {
            return Err(ProtocolError::InvalidPayload(format!(
                "invalid LoadPlan layer range [{}..{}): layer_start must be < layer_end",
                plan.layer_start, plan.layer_end
            )));
        }
        let payload = serde_json::to_vec(plan)
            .map_err(|e| ProtocolError::InvalidPayload(format!("serialize LoadPlan: {e}")))?;
        let mut hdr = RpcStageFrameHeader::new(OpKind::LoadPlan, self.cluster_epoch);
        hdr.stage_id = plan.stage_id;
        hdr.wire_dtype = plan.wire_dtype;
        hdr.payload_bytes = payload.len() as u32;
        self.roundtrip_raw(&hdr, &payload).await?;
        let resp = serde_json::from_slice::<LoadPlanResponse>(self.rx_stream.last_payload())
            .map_err(|e| ProtocolError::InvalidPayload(format!("parse LoadPlan response: {e}")))?;
        if resp.stage_id != plan.stage_id
            || resp.layer_start != plan.layer_start
            || resp.layer_end != plan.layer_end
        {
            return Err(ProtocolError::InvalidPayload(format!(
                "LoadPlan stage range mismatch: requested stage {} [{}..{}), got stage {} [{}..{})",
                plan.stage_id,
                plan.layer_start,
                plan.layer_end,
                resp.stage_id,
                resp.layer_start,
                resp.layer_end
            )));
        }
        if plan.contract_digest != [0u8; 32] && resp.contract_digest != plan.contract_digest {
            return Err(ProtocolError::RemoteError(
                crate::protocol::ErrorPayload {
                    code: crate::protocol::RpcErrorCode::ContractMismatch,
                    server_epoch: self.min_observed_server_epoch.max(self.cluster_epoch),
                    message: format!(
                        "LoadPlan contract_digest mismatch on stage {}: worker returned a different contract digest",
                        plan.stage_id
                    ),
                },
            ));
        }
        Ok(resp)
    }

    /// Sends raw pre-encoded wire activation bytes (`[batch_tokens, hidden_dim]` in `wire_dtype`)
    /// and returns a zero-copy slice into the client's aligned receive buffer alongside the header.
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
        let resp = self.roundtrip_raw(&hdr, raw_input).await?;
        Ok((resp, self.rx_stream.last_payload()))
    }

    /// Encodes `f32` activations directly into a 4 KiB page-aligned TX frame slot (zero staging
    /// `Vec`), executes one contiguous `ForwardStage` hop, and decodes directly into `out_f32`.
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
        let slot = self.tx_active;
        self.tx_active ^= 1;

        let mut hdr = RpcStageFrameHeader::new(OpKind::ForwardStage, self.cluster_epoch);
        hdr.stage_id = stage_id;
        hdr.seq_id = seq_id;
        hdr.start_pos = start_pos;
        hdr.batch_tokens = batch_tokens;
        hdr.hidden_dim = hidden_dim;
        hdr.wire_dtype = wire_dtype;
        hdr.flags = frame_flags;

        let tf_enc = Instant::now();
        self.tx_slots[slot].encode_forward_stage_f32(&hdr, input_f32)?;
        let enc_ns = tf_enc.elapsed().as_nanos() as u64;

        let resp_hdr = self.roundtrip_prepared_slot(slot).await?;

        let tf_dec = Instant::now();
        decode_activations_for_header(&resp_hdr, self.rx_stream.last_payload(), out_f32)?;
        let dec_ns = tf_dec.elapsed().as_nanos() as u64;
        self.record_framing_ns(enc_ns.saturating_add(dec_ns));
        Ok(resp_hdr)
    }

    /// Encodes `[batch_tokens * 4 B LE u32 token_ids | wire activations]` into a 4 KiB
    /// page-aligned TX frame slot with `flags::WITH_TOKEN_IDS`, executes one contiguous
    /// `ForwardStage` hop, and decodes the response activations into `out_f32`.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_stage_f32_with_token_ids(
        &mut self,
        stage_id: u16,
        seq_id: u32,
        start_pos: u32,
        batch_tokens: u16,
        hidden_dim: u16,
        wire_dtype: WireDtype,
        frame_flags: u8,
        token_ids: &[u32],
        input_f32: &[f32],
        out_f32: &mut Vec<f32>,
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        let slot = self.tx_active;
        self.tx_active ^= 1;

        let mut hdr = RpcStageFrameHeader::new(OpKind::ForwardStage, self.cluster_epoch);
        hdr.stage_id = stage_id;
        hdr.seq_id = seq_id;
        hdr.start_pos = start_pos;
        hdr.batch_tokens = batch_tokens;
        hdr.hidden_dim = hidden_dim;
        hdr.wire_dtype = wire_dtype;
        hdr.flags = frame_flags | crate::protocol::flags::WITH_TOKEN_IDS;

        let tf_enc = Instant::now();
        self.tx_slots[slot].encode_forward_stage_with_token_ids(&hdr, token_ids, input_f32)?;
        let enc_ns = tf_enc.elapsed().as_nanos() as u64;

        let resp_hdr = self.roundtrip_prepared_slot(slot).await?;

        let tf_dec = Instant::now();
        if resp_hdr.has_token_ids() {
            let mut _ignored_tokens = Vec::new();
            crate::protocol::decode_with_token_ids(
                &resp_hdr,
                self.rx_stream.last_payload(),
                &mut _ignored_tokens,
                out_f32,
            )?;
        } else {
            decode_activations_for_header(&resp_hdr, self.rx_stream.last_payload(), out_f32)?;
        }
        let dec_ns = tf_dec.elapsed().as_nanos() as u64;
        self.record_framing_ns(enc_ns.saturating_add(dec_ns));
        Ok(resp_hdr)
    }

    /// Resilient wrapper around [`Self::forward_stage_f32`]: on a transient socket reset, EOF,
    /// or I/O timeout, automatically bumps `cluster_epoch`, executes an epoch-fenced reconnect
    /// (`reconnect_with_epoch`), and retries up to `max_reconnects` times.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_stage_f32_resilient(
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
        max_reconnects: u32,
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        let mut attempts = 0u32;
        loop {
            match self
                .forward_stage_f32(
                    stage_id,
                    seq_id,
                    start_pos,
                    batch_tokens,
                    hidden_dim,
                    wire_dtype,
                    frame_flags,
                    input_f32,
                    out_f32,
                )
                .await
            {
                Ok(hdr) => return Ok(hdr),
                Err(err) if err.is_reconnectable() && attempts < max_reconnects => {
                    attempts = attempts.saturating_add(1);
                    self.mark_stream_broken(&err);
                    let next_epoch = self.cluster_epoch.saturating_add(1);
                    match self.reconnect_with_epoch(next_epoch).await {
                        Ok(_) => {}
                        Err(re) if re.is_reconnectable() && attempts < max_reconnects => {
                            let backoff = STREAM_HEAL_BACKOFF_MIN.saturating_mul(attempts);
                            tokio::time::sleep(backoff).await;
                        }
                        Err(re) => return Err(re),
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Zero-allocation slice-to-slice `ForwardStage` hop decoding directly into a pre-sized
    /// caller `out_f32: &mut [f32]` buffer.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_stage_into_slice(
        &mut self,
        stage_id: u16,
        seq_id: u32,
        start_pos: u32,
        batch_tokens: u16,
        hidden_dim: u16,
        wire_dtype: WireDtype,
        frame_flags: u8,
        input_f32: &[f32],
        out_f32: &mut [f32],
    ) -> Result<RpcStageFrameHeader, ProtocolError> {
        let slot = self.tx_active;
        self.tx_active ^= 1;

        let mut hdr = RpcStageFrameHeader::new(OpKind::ForwardStage, self.cluster_epoch);
        hdr.stage_id = stage_id;
        hdr.seq_id = seq_id;
        hdr.start_pos = start_pos;
        hdr.batch_tokens = batch_tokens;
        hdr.hidden_dim = hidden_dim;
        hdr.wire_dtype = wire_dtype;
        hdr.flags = frame_flags;

        let tf_enc = Instant::now();
        self.tx_slots[slot].encode_forward_stage_f32(&hdr, input_f32)?;
        let enc_ns = tf_enc.elapsed().as_nanos() as u64;

        let resp_hdr = self.roundtrip_prepared_slot(slot).await?;

        let tf_dec = Instant::now();
        decode_activations_for_header_into(&resp_hdr, self.rx_stream.last_payload(), out_f32)?;
        let dec_ns = tf_dec.elapsed().as_nanos() as u64;
        self.record_framing_ns(enc_ns.saturating_add(dec_ns));
        Ok(resp_hdr)
    }

    /// Executes a sequence of micro-batch `ForwardStage` hops using **pipelined double-buffered
    /// framing** over the persistent TCP connection.
    ///
    /// Concurrently drives:
    /// - **TX pipeline**: alternates aligned double-buffered TX slots (`tx_slots[0]` / `tx_slots[1]`),
    ///   keeping up to `self.pipeline_depth` frames in flight so encoding and wire transmission
    ///   of micro-batch `i + 1` overlap with remote execution and RTT of micro-batch `i`.
    /// - **RX pipeline**: reads responses via [`AlignedRxStream`] (extracting back-to-back
    ///   pipelined frames with zero extra syscalls) and decodes directly into `outputs[i]`.
    /// - **Clean epoch-mismatch recovery**: if any in-flight frame is rejected with
    ///   `StaleClusterEpoch` (or any `ResponseErr`), TX stops immediately and RX drains all
    ///   remaining already-transmitted frames so the TCP stream stays 100% synchronized!
    pub async fn forward_microbatch_pipelined(
        &mut self,
        requests: &[MicroBatchStageReq<'_>],
        outputs: &mut [Vec<f32>],
    ) -> Result<Vec<RpcStageFrameHeader>, ProtocolError> {
        if requests.len() != outputs.len() {
            return Err(ProtocolError::InvalidPayload(format!(
                "forward_microbatch_pipelined requests len {} != outputs len {}",
                requests.len(),
                outputs.len()
            )));
        }
        if requests.is_empty() {
            return Ok(Vec::new());
        }

        // Pre-validate dimensions before writing any frame onto the wire.
        for (idx, req) in requests.iter().enumerate() {
            let expected = (req.batch_tokens as usize)
                .checked_mul(req.hidden_dim as usize)
                .ok_or_else(|| {
                    ProtocolError::InvalidPayload(format!("microbatch[{idx}] shape overflow"))
                })?;
            if req.input_f32.len() != expected {
                return Err(ProtocolError::InvalidPayload(format!(
                    "microbatch[{idx}] input_f32 len {} != {}x{}",
                    req.input_f32.len(),
                    req.batch_tokens,
                    req.hidden_dim
                )));
            }
        }

        self.heal_if_broken().await?;
        let depth = self.pipeline_depth.clamp(1, 16);
        let client_epoch = self.cluster_epoch;
        let strict_fence = self.strict_epoch_fence;
        let hop_budget_us = self.link_profile.hop_budget_us();
        let io_timeout = self.io_timeout;
        let abort_tx = Arc::new(AtomicBool::new(false));
        let in_flight_credits = Arc::new(Semaphore::new(depth));
        let (inflight_tx, mut inflight_rx) = mpsc::channel::<(usize, Instant, u64)>(depth + 1);

        let (mut rx_half, mut tx_half) = self.stream.split();
        let tx_slots = &mut self.tx_slots;
        let rx_stream = &mut self.rx_stream;
        let min_observed_epoch = &mut self.min_observed_server_epoch;
        let epoch_rejections = &mut self.epoch_rejections;

        let abort_tx_writer = Arc::clone(&abort_tx);
        let credits_writer = Arc::clone(&in_flight_credits);
        let tx_fut = async move {
            let mut tx_frames: u64 = 0;
            let mut tx_bytes: u64 = 0;
            for (idx, req) in requests.iter().enumerate() {
                let permit = credits_writer
                    .acquire()
                    .await
                    .map_err(|_| ProtocolError::InvalidPayload("pipeline credit closed".into()))?;
                if abort_tx_writer.load(Ordering::Acquire) {
                    drop(permit);
                    break;
                }
                let slot = idx & 1;
                let mut hdr = RpcStageFrameHeader::new(OpKind::ForwardStage, client_epoch);
                hdr.stage_id = req.stage_id;
                hdr.seq_id = req.seq_id;
                hdr.start_pos = req.start_pos;
                hdr.batch_tokens = req.batch_tokens;
                hdr.hidden_dim = req.hidden_dim;
                hdr.wire_dtype = req.wire_dtype;
                hdr.flags = req.frame_flags;

                let tf_enc = Instant::now();
                tx_slots[slot].encode_forward_stage_f32(&hdr, req.input_f32)?;
                let enc_ns = tf_enc.elapsed().as_nanos() as u64;

                let t_send = Instant::now();
                let frame_slice = tx_slots[slot].as_slice();
                tokio::time::timeout(io_timeout, tx_half.write_all(frame_slice))
                    .await
                    .map_err(|_| ProtocolError::Timeout {
                        op: "write_frame",
                        timeout_ms: io_timeout.as_millis() as u64,
                    })??;
                tx_frames += 1;
                tx_bytes += frame_slice.len() as u64;

                // Hand off credit ownership to RX before forgetting permit so credit is released
                // only after the matching response is completely read from the socket.
                if inflight_tx.send((idx, t_send, enc_ns)).await.is_err() {
                    drop(permit);
                    break;
                }
                permit.forget();
            }
            drop(inflight_tx);
            Ok::<(u64, u64), ProtocolError>((tx_frames, tx_bytes))
        };

        let abort_tx_reader = Arc::clone(&abort_tx);
        let credits_reader = Arc::clone(&in_flight_credits);
        let rx_fut = async move {
            let mut resp_headers = Vec::with_capacity(requests.len());
            let mut rx_frames: u64 = 0;
            let mut rx_bytes: u64 = 0;
            let mut last_rtt_us: u64 = 0;
            let mut last_framing_ns: u64 = 0;
            let mut max_framing_ns: u64 = 0;
            let mut breaches: u64 = 0;
            let mut first_err: Option<ProtocolError> = None;

            while let Some((idx, send_ts, enc_ns)) = inflight_rx.recv().await {
                let read_res = tokio::time::timeout(
                    io_timeout,
                    rx_stream.read_next_frame(&mut rx_half),
                )
                .await
                .map_err(|_| ProtocolError::Timeout {
                    op: "read_frame",
                    timeout_ms: io_timeout.as_millis() as u64,
                })
                .and_then(|r| r);
                credits_reader.add_permits(1);
                let (resp_hdr, wire_len) = match read_res {
                    Ok(v) => v,
                    Err(e) => {
                        abort_tx_reader.store(true, Ordering::Release);
                        return Err(e);
                    }
                };
                rx_frames += 1;
                rx_bytes += wire_len as u64;
                last_rtt_us = send_ts.elapsed().as_micros() as u64;
                if last_rtt_us > hop_budget_us {
                    breaches += 1;
                }

                if first_err.is_some() {
                    // Drain remaining already-transmitted frames to keep TCP framing synchronized.
                    continue;
                }

                let payload = rx_stream.last_payload();
                match Self::inspect_response(
                    client_epoch,
                    strict_fence,
                    min_observed_epoch,
                    epoch_rejections,
                    resp_hdr,
                    payload,
                ) {
                    Ok(valid_hdr) => {
                        let tf_dec = Instant::now();
                        if let Err(e) = decode_activations_for_header(
                            &valid_hdr,
                            payload,
                            &mut outputs[idx],
                        ) {
                            abort_tx_reader.store(true, Ordering::Release);
                            first_err = Some(e);
                            continue;
                        }
                        let total_frame_ns = enc_ns.saturating_add(tf_dec.elapsed().as_nanos() as u64);
                        last_framing_ns = total_frame_ns;
                        if total_frame_ns > max_framing_ns {
                            max_framing_ns = total_frame_ns;
                        }
                        resp_headers.push(valid_hdr);
                    }
                    Err(e) => {
                        abort_tx_reader.store(true, Ordering::Release);
                        first_err = Some(e);
                    }
                }
            }

            Ok::<_, ProtocolError>((
                resp_headers,
                rx_frames,
                rx_bytes,
                last_rtt_us,
                last_framing_ns,
                max_framing_ns,
                breaches,
                first_err,
            ))
        };

        let joined = tokio::try_join!(tx_fut, rx_fut);
        let ((tx_frames, tx_bytes), (headers, rx_frames, rx_bytes, last_rtt, last_fr, max_fr, breaches, first_err)) =
            match joined {
                Ok(pair) => pair,
                Err(err) => {
                    if matches!(err, ProtocolError::Timeout { .. }) {
                        self.io_timeout_count = self.io_timeout_count.saturating_add(1);
                    } else if err.is_reconnectable() {
                        self.socket_reset_count = self.socket_reset_count.saturating_add(1);
                    }
                    self.mark_stream_broken(&err);
                    return Err(err);
                }
            };

        self.frames_sent += tx_frames;
        self.bytes_tx += tx_bytes;
        self.frames_received += rx_frames;
        self.bytes_rx += rx_bytes;
        self.last_rtt_us = last_rtt;
        self.hop_budget_breaches += breaches;
        if max_fr > 0 {
            self.last_framing_ns = last_fr;
            if max_fr > self.max_framing_ns {
                self.max_framing_ns = max_fr;
            }
        }
        self.tx_active = (self.tx_active + tx_frames as usize) & 1;

        if let Some(err) = first_err {
            self.mark_stream_broken(&err);
            return Err(err);
        }
        Ok(headers)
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
        self.roundtrip_raw(&hdr, &body).await?;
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
        self.roundtrip_raw(&hdr, &body).await?;
        let resp = CheckpointSsmPayload::decode(self.rx_stream.last_payload())?;
        Ok(resp.snapshot_slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{flags, OFRP_ETHERNET_DIRECT_HOP_BUDGET_US};
    use crate::server::{spawn_rpc_server, PassthroughStageExecutor, RpcServerConfig};
    use std::net::SocketAddr;
    use std::sync::Arc;

    async fn spawn_test_server(
        min_epoch: u64,
        ratchet: bool,
    ) -> (crate::server::RpcServerHandle, Arc<PassthroughStageExecutor>) {
        let exec = Arc::new(PassthroughStageExecutor::new("CUDA0"));
        let cfg = RpcServerConfig {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            min_cluster_epoch: min_epoch,
            ratchet_epoch: ratchet,
            device_label: "CUDA0".to_string(),
            threads: 4,
            cache_dir: None,
        };
        let handle = spawn_rpc_server(cfg, exec.clone())
            .await
            .expect("spawn test rpc server");
        (handle, exec)
    }

    #[tokio::test]
    async fn client_enforces_tcp_nodelay_windows_ack_freq_and_aligned_buffers() {
        let (handle, _exec) = spawn_test_server(1, true).await;
        let cfg = OfloRpcClientConfig::for_epoch(1)
            .with_link_profile(LanLinkProfile::EthernetDirect)
            .with_pipeline_depth(2);
        let client = OfloRpcClient::connect_with_config(handle.local_addr, cfg)
            .await
            .expect("connect");

        let stats = client.stats();
        assert!(stats.socket_tuning.nodelay, "TCP_NODELAY must be enforced");
        assert_eq!(
            stats.hop_budget_us, OFRP_ETHERNET_DIRECT_HOP_BUDGET_US,
            "EthernetDirect hop budget must be 850 us (0.85 ms)"
        );
        assert!(stats.tx_buffers_aligned_64);
        assert!(stats.rx_buffer_aligned_64);
        assert!(stats.tx_buffers_page_aligned);
        assert!(stats.rx_buffer_page_aligned);
        assert_eq!(client.pipeline_depth(), 2);
        #[cfg(windows)]
        assert!(
            stats.socket_tuning.windows_ack_frequency_applied,
            "Windows SIO_TCP_SET_ACK_FREQUENCY=1 must succeed on active TCP stream"
        );

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn client_zero_steady_state_allocs_and_slice_roundtrip() {
        let (handle, _exec) = spawn_test_server(10, true).await;
        let cfg = OfloRpcClientConfig::for_epoch(10)
            .with_link_profile(LanLinkProfile::EthernetDirect);
        let mut client = OfloRpcClient::connect_with_config(handle.local_addr, cfg)
            .await
            .expect("connect");

        const BATCH: u16 = 1;
        const HIDDEN: u16 = 2048;
        let input: Vec<f32> = (0..(BATCH as usize * HIDDEN as usize))
            .map(|i| ((i % 64) as f32 - 32.0) * 0.125)
            .collect();
        let mut out_vec = Vec::with_capacity(input.len());
        let mut out_slice = vec![0.0_f32; input.len()];

        // Warmup hop
        let _ = client
            .forward_stage_f32(
                1,
                7,
                0,
                BATCH,
                HIDDEN,
                WireDtype::Fp16,
                flags::CAPTURE_SSM_CKPT,
                &input,
                &mut out_vec,
            )
            .await
            .expect("warmup hop");
        let allocs_tx_before = client.stats().tx_buffer_allocs;
        let allocs_rx_before = client.stats().rx_buffer_allocs;

        let t0 = Instant::now();
        const HOPS: usize = 64;
        for step in 0..HOPS {
            let hdr = client
                .forward_stage_into_slice(
                    1,
                    7,
                    step as u32,
                    BATCH,
                    HIDDEN,
                    WireDtype::Fp16,
                    0,
                    &input,
                    &mut out_slice,
                )
                .await
                .expect("steady-state hop");
            assert_eq!(hdr.op_kind, OpKind::ResponseOk);
            assert_eq!(out_slice, input);
        }
        let avg_hop_us = (t0.elapsed().as_secs_f64() * 1e6) / (HOPS as f64);
        let stats = client.stats();
        assert_eq!(
            stats.tx_buffer_allocs, allocs_tx_before,
            "zero TX buffer reallocations during steady-state hops"
        );
        assert_eq!(
            stats.rx_buffer_allocs, allocs_rx_before,
            "zero RX buffer reallocations during steady-state hops"
        );
        eprintln!(
            "[OFRP client sync] {HOPS} hops m={BATCH} hidden={HIDDEN} Fp16: avg={avg_hop_us:.1} us/hop, last_framing={:.2} us, pinned=(tx:{}, rx:{})",
            stats.last_framing_ns as f64 / 1000.0,
            stats.tx_buffers_pinned,
            stats.rx_buffer_pinned
        );
        let max_allowed_us = if cfg!(debug_assertions) {
            5_000.0
        } else {
            OFRP_ETHERNET_DIRECT_HOP_BUDGET_US as f64
        };
        assert!(
            avg_hop_us <= max_allowed_us,
            "avg hop {avg_hop_us:.1} us exceeded <= {max_allowed_us} us budget"
        );

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn client_pipelined_double_buffered_microbatch_parity_and_budget() {
        let (handle, exec) = spawn_test_server(3, true).await;
        let cfg = OfloRpcClientConfig::for_epoch(3)
            .with_link_profile(LanLinkProfile::EthernetDirect)
            .with_pipeline_depth(4);
        let mut client = OfloRpcClient::connect_with_config(handle.local_addr, cfg)
            .await
            .expect("connect");

        const MICROBATCHES: usize = 16;
        const BATCH: u16 = 2;
        const HIDDEN: u16 = 2048;
        let inputs: Vec<Vec<f32>> = (0..MICROBATCHES)
            .map(|mb| {
                (0..(BATCH as usize * HIDDEN as usize))
                    .map(|i| (((i + mb * 13) % 61) as f32 - 30.0) * 0.25)
                    .collect()
            })
            .collect();

        for dt in [
            WireDtype::F32,
            WireDtype::Fp16,
            WireDtype::Bf16,
            WireDtype::Fp8E4M3,
        ] {
            let reqs: Vec<MicroBatchStageReq<'_>> = inputs
                .iter()
                .enumerate()
                .map(|(mb, inp)| MicroBatchStageReq {
                    stage_id: 1,
                    seq_id: 100 + mb as u32,
                    start_pos: (mb as u32) * (BATCH as u32),
                    batch_tokens: BATCH,
                    hidden_dim: HIDDEN,
                    wire_dtype: dt,
                    frame_flags: flags::CAPTURE_SSM_CKPT,
                    input_f32: inp,
                })
                .collect();
            let mut outputs: Vec<Vec<f32>> = (0..MICROBATCHES)
                .map(|_| Vec::with_capacity(BATCH as usize * HIDDEN as usize))
                .collect();

            let t0 = Instant::now();
            let headers = client
                .forward_microbatch_pipelined(&reqs, &mut outputs)
                .await
                .expect("pipelined microbatch");
            let avg_us = (t0.elapsed().as_secs_f64() * 1e6) / (MICROBATCHES as f64);

            assert_eq!(headers.len(), MICROBATCHES);
            for (mb, (hdr, out)) in headers.iter().zip(outputs.iter()).enumerate() {
                assert_eq!(hdr.op_kind, OpKind::ResponseOk);
                assert_eq!(hdr.seq_id, 100 + mb as u32);
                assert_eq!(hdr.batch_tokens, BATCH);
                assert_eq!(hdr.hidden_dim, HIDDEN);
                assert_eq!(out.len(), inputs[mb].len());
                if matches!(dt, WireDtype::F32 | WireDtype::Fp16) {
                    assert_eq!(out, &inputs[mb], "exact parity mismatch mb={mb} dt={dt:?}");
                }
                assert_eq!(
                    exec.kv_len(100 + mb as u32),
                    (mb as u32 + 1) * (BATCH as u32)
                );
            }
            eprintln!(
                "[OFRP client pipelined] {MICROBATCHES}x(m={BATCH},h={HIDDEN}) {dt:?}: {avg_us:.1} us/microbatch (framing {:.2} us)",
                client.stats().last_framing_ns as f64 / 1000.0
            );
            let max_allowed_us = if cfg!(debug_assertions) {
                5_000.0
            } else {
                OFRP_ETHERNET_DIRECT_HOP_BUDGET_US as f64
            };
            assert!(
                avg_us <= max_allowed_us,
                "pipelined microbatch {avg_us:.1} us exceeded <= {max_allowed_us} us budget for {dt:?}"
            );
        }

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn client_epoch_mismatch_rejection_and_mid_pipeline_stream_recovery() {
        let (handle, _exec) = spawn_test_server(5, true).await;
        let cfg = OfloRpcClientConfig::for_epoch(5)
            .with_link_profile(LanLinkProfile::EthernetDirect)
            .with_pipeline_depth(4);
        let mut client = OfloRpcClient::connect_with_config(handle.local_addr, cfg)
            .await
            .expect("connect");

        // Initial ping succeeds at epoch 5.
        let pong = client.ping().await.expect("initial ping");
        assert_eq!(pong.server_epoch, 5);

        // Advance server epoch floor to 9 (simulating lease renewal / coordinator failover).
        handle.advance_cluster_epoch(9);

        // Submit an 8-frame pipelined micro-batch while client still holds stale epoch 5.
        let input = vec![1.0_f32; 256];
        let reqs: Vec<MicroBatchStageReq<'_>> = (0..8)
            .map(|i| MicroBatchStageReq {
                stage_id: 1,
                seq_id: 50 + i,
                start_pos: i * 2,
                batch_tokens: 2,
                hidden_dim: 128,
                wire_dtype: WireDtype::Fp16,
                frame_flags: 0,
                input_f32: &input,
            })
            .collect();
        let mut outs: Vec<Vec<f32>> = (0..8).map(|_| Vec::new()).collect();

        let err = client
            .forward_microbatch_pipelined(&reqs, &mut outs)
            .await
            .expect_err("stale epoch must be rejected cleanly");
        assert!(matches!(
            err,
            ProtocolError::StaleEpoch {
                got: 5,
                expected_min: 9
            }
        ));
        assert!(client.stats().epoch_rejections >= 1);

        // Crucially, all in-flight rejected responses were drained so the SAME TCP connection
        // remains 100% framed and recovers immediately once cluster_epoch advances to 9!
        client.set_cluster_epoch(9);
        let recovered_pong = client.ping().await.expect("stream must remain synchronized");
        assert_eq!(recovered_pong.server_epoch, 9);

        let ok_hdrs = client
            .forward_microbatch_pipelined(&reqs[..4], &mut outs[..4])
            .await
            .expect("pipelined microbatch succeeds after epoch update");
        assert_eq!(ok_hdrs.len(), 4);
        for out in &outs[..4] {
            assert_eq!(out, &input);
        }

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn client_strict_epoch_fence_rejects_lower_server_epoch() {
        // Server has ratchet_epoch = false and fixed floor 2.
        let (handle, _exec) = spawn_test_server(2, false).await;
        let cfg = OfloRpcClientConfig::for_epoch(10).with_strict_epoch_fence(true);
        let mut client = OfloRpcClient::connect_with_config(handle.local_addr, cfg)
            .await
            .expect("connect");

        let err = client
            .ping()
            .await
            .expect_err("strict fence must reject server epoch 2 < client epoch 10");
        assert!(matches!(
            err,
            ProtocolError::StaleEpoch {
                got: 2,
                expected_min: 10
            }
        ));
        assert_eq!(client.stats().epoch_rejections, 1);

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn client_detects_io_timeout_with_structured_code() {
        // Bind a silent TCP listener that accepts connections but never replies.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accept_task = tokio::spawn(async move {
            let (_stream, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(2)).await;
        });

        let cfg = OfloRpcClientConfig::for_epoch(1)
            .with_connect_timeout(Duration::from_secs(2))
            .with_io_timeout(Duration::from_millis(80));
        let mut client = OfloRpcClient::connect_with_config(addr, cfg)
            .await
            .expect("connect to silent listener");

        let err = client.ping().await.expect_err("silent peer must time out");
        assert!(matches!(err, ProtocolError::Timeout { op: "read_frame", .. }));
        assert_eq!(err.diagnostic_code(), "OFLO_ERR_RPC_TIMEOUT");
        assert!(err.is_reconnectable());
        assert_eq!(client.stats().io_timeout_count, 1);

        accept_task.abort();
    }

    #[tokio::test]
    async fn client_resilient_epoch_fenced_reconnect_recovers_from_socket_reset() {
        // Bind a fixed loopback port, spawn server #1, connect, then kill server #1 and
        // restart server #2 on the same port to simulate a mid-session socket reset / worker restart.
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let fixed_addr = probe.local_addr().unwrap();
        drop(probe);

        let exec1 = Arc::new(PassthroughStageExecutor::new("CUDA0"));
        let srv1 = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: fixed_addr,
                min_cluster_epoch: 1,
                ratchet_epoch: true,
                device_label: "CUDA0".to_string(),
                threads: 2,
                cache_dir: None,
            },
            exec1,
        )
        .await
        .expect("spawn srv1");

        let cfg = OfloRpcClientConfig::for_epoch(1)
            .with_connect_timeout(Duration::from_secs(2))
            .with_io_timeout(Duration::from_secs(2));
        let mut client = OfloRpcClient::connect_with_config(fixed_addr, cfg)
            .await
            .expect("connect srv1");
        assert_eq!(client.ping().await.unwrap().server_epoch, 1);

        // Shut down srv1 so existing TCP stream hits EOF/reset, then bring up srv2 on fixed_addr.
        srv1.shutdown().await;
        let exec2 = Arc::new(PassthroughStageExecutor::new("CUDA0"));
        let srv2 = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: fixed_addr,
                min_cluster_epoch: 2,
                ratchet_epoch: true,
                device_label: "CUDA0".to_string(),
                threads: 2,
                cache_dir: None,
            },
            exec2,
        )
        .await
        .expect("spawn srv2");

        // Resilient forward_stage automatically detects the dead socket, bumps epoch 1 -> 2,
        // reconnects cleanly, and completes the hop!
        let input = vec![0.5_f32; 64];
        let mut out = Vec::new();
        let hdr = client
            .forward_stage_f32_resilient(
                1,
                9,
                0,
                1,
                64,
                WireDtype::Fp16,
                0,
                &input,
                &mut out,
                1,
            )
            .await
            .expect("resilient forward must recover via epoch-fenced reconnect");
        assert_eq!(hdr.op_kind, OpKind::ResponseOk);
        assert_eq!(client.cluster_epoch(), 2);
        assert_eq!(client.stats().reconnect_count, 1);
        assert_eq!(out, input);

        // Reconnect must refuse epoch regression (1 < 2)
        let reg_err = client
            .reconnect_with_epoch(1)
            .await
            .expect_err("epoch regression on reconnect must be rejected");
        assert!(matches!(
            reg_err,
            ProtocolError::StaleEpoch {
                got: 1,
                expected_min: 2
            }
        ));

        srv2.shutdown().await;
    }

    #[tokio::test]
    async fn client_heals_dropped_link_on_next_ping() {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let fixed_addr = probe.local_addr().unwrap();
        drop(probe);

        let exec1 = Arc::new(PassthroughStageExecutor::new("CUDA0"));
        let srv1 = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: fixed_addr,
                min_cluster_epoch: 1,
                ratchet_epoch: true,
                device_label: "CUDA0".to_string(),
                threads: 2,
                cache_dir: None,
            },
            exec1,
        )
        .await
        .expect("spawn srv1");

        let cfg = OfloRpcClientConfig::for_epoch(1)
            .with_connect_timeout(Duration::from_secs(2))
            .with_io_timeout(Duration::from_secs(2));
        let mut client = OfloRpcClient::connect_with_config(fixed_addr, cfg)
            .await
            .expect("connect srv1");
        assert_eq!(client.ping().await.unwrap().server_epoch, 1);

        srv1.shutdown().await;

        let drop_err = client
            .ping()
            .await
            .expect_err("dead socket must fail the in-flight ping");
        assert!(drop_err.is_reconnectable());

        let exec2 = Arc::new(PassthroughStageExecutor::new("CUDA0"));
        let srv2 = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: fixed_addr,
                min_cluster_epoch: 2,
                ratchet_epoch: true,
                device_label: "CUDA0".to_string(),
                threads: 2,
                cache_dir: None,
            },
            exec2,
        )
        .await
        .expect("spawn srv2");

        let pong = client
            .ping()
            .await
            .expect("next ping must epoch-fence reconnect onto the recovered peer");
        assert_eq!(pong.server_epoch, 2);
        assert!(client.stats().reconnect_count >= 1);
        assert_eq!(client.cluster_epoch(), 2);

        srv2.shutdown().await;
    }

    #[tokio::test]
    async fn pipelined_microbatch_times_out_on_silent_peer() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accept_task = tokio::spawn(async move {
            let (_stream, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(3)).await;
        });

        let cfg = OfloRpcClientConfig::for_epoch(1)
            .with_connect_timeout(Duration::from_secs(2))
            .with_io_timeout(Duration::from_millis(80))
            .with_pipeline_depth(2);
        let mut client = OfloRpcClient::connect_with_config(addr, cfg)
            .await
            .expect("connect to silent listener");

        let input = vec![0.25_f32; 8];
        let reqs = [MicroBatchStageReq {
            stage_id: 1,
            seq_id: 1,
            start_pos: 0,
            batch_tokens: 1,
            hidden_dim: 8,
            wire_dtype: WireDtype::F32,
            frame_flags: 0,
            input_f32: &input,
        }];
        let mut outs = [Vec::new()];
        let err = client
            .forward_microbatch_pipelined(&reqs, &mut outs)
            .await
            .expect_err("silent peer must time out pipelined TX/RX");
        assert!(
            matches!(err, ProtocolError::Timeout { .. }),
            "expected Timeout, got {err:?}"
        );
        assert!(err.is_reconnectable());
        assert!(client.stats().io_timeout_count >= 1);

        accept_task.abort();
    }

    #[tokio::test]
    async fn resilient_forward_retries_failed_reconnect_until_peer_returns() {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let fixed_addr = probe.local_addr().unwrap();
        drop(probe);

        let exec1 = Arc::new(PassthroughStageExecutor::new("CUDA0"));
        let srv1 = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: fixed_addr,
                min_cluster_epoch: 1,
                ratchet_epoch: true,
                device_label: "CUDA0".to_string(),
                threads: 2,
                cache_dir: None,
            },
            exec1,
        )
        .await
        .expect("spawn srv1");

        let cfg = OfloRpcClientConfig::for_epoch(1)
            .with_connect_timeout(Duration::from_millis(120))
            .with_io_timeout(Duration::from_millis(400));
        let mut client = OfloRpcClient::connect_with_config(fixed_addr, cfg)
            .await
            .expect("connect srv1");
        assert_eq!(client.ping().await.unwrap().server_epoch, 1);
        srv1.shutdown().await;

        let delayed = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(180)).await;
            let exec2 = Arc::new(PassthroughStageExecutor::new("CUDA0"));
            spawn_rpc_server(
                RpcServerConfig {
                    bind_addr: fixed_addr,
                    min_cluster_epoch: 1,
                    ratchet_epoch: true,
                    device_label: "CUDA0".to_string(),
                    threads: 2,
                    cache_dir: None,
                },
                exec2,
            )
            .await
            .expect("spawn delayed srv2")
        });

        let input = vec![1.0_f32; 8];
        let mut out = Vec::new();
        let hdr = client
            .forward_stage_f32_resilient(
                1,
                3,
                0,
                1,
                8,
                WireDtype::F32,
                0,
                &input,
                &mut out,
                3,
            )
            .await
            .expect("resilient forward must retry reconnect until the peer rebinds");
        assert_eq!(hdr.op_kind, OpKind::ResponseOk);
        assert_eq!(out, input);
        assert!(client.stats().reconnect_count >= 1);

        delayed.await.unwrap().shutdown().await;
    }
}
