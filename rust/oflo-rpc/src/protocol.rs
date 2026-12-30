//! Safe, explicit little-endian wire framing for Oflo v8 Stage Activation RPC (`OFRP`).
//!
//! Zero `#[repr(C, packed)]` reference UB: every field of [`RpcStageFrameHeader`] is encoded
//! and decoded through explicit little-endian byte slices (`from_le_bytes` / `to_le_bytes`).
//!
//! Also provides low-latency socket tuning (`TCP_NODELAY`, Windows `SIO_TCP_SET_ACK_FREQUENCY`,
//! 4 MiB send/recv buffers, keepalive) and wire activation codecs (`Fp16`, `Bf16`, `Fp8E4M3`, `F32`).

use serde::{Deserialize, Serialize};
use std::fmt;
use std::io;
use std::time::Duration;
use tokio::net::TcpStream;

/// Magic header bytes identifying Oflo v8 Stage Activation RPC frames.
pub const OFRP_MAGIC: [u8; 4] = *b"OFRP";

/// Wire protocol version.
pub const OFRP_PROTOCOL_VER: u16 = 1;

/// Fixed little-endian header size in bytes (4-byte aligned so tensor payloads start aligned).
pub const OFRP_HEADER_BYTES: usize = 36;

/// Upper bound on a single RPC frame payload (256 MiB) guarding against corrupt length fields.
pub const OFRP_MAX_PAYLOAD_BYTES: u32 = 256 * 1024 * 1024;

/// 4 MiB kernel TCP send/recv buffers matching `rpc_guard.rs` for 2.5GbE/10GbE activation bursts.
pub const OFRP_SOCKET_BUF_BYTES: u32 = 4 * 1024 * 1024;

/// Frame flags bitmask.
pub mod flags {
    /// Capture an `O(1)` CoW DeltaNet SSM snapshot before advancing stage state.
    pub const CAPTURE_SSM_CKPT: u8 = 1 << 0;
    /// Request Multi-Token Prediction (`blk.40`) verification output alongside main logits.
    pub const MTP_VERIFY: u8 = 1 << 1;
    /// Request final vocabulary logits instead of intermediate hidden states.
    pub const FINAL_LOGITS: u8 = 1 << 2;
    /// Marks a frame as a response from server to coordinator.
    pub const IS_RESPONSE: u8 = 1 << 7;
}

/// RPC operation discriminant encoded as little-endian `u16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u16)]
pub enum OpKind {
    ForwardStage = 1,
    KvRollback = 2,
    CheckpointSsm = 3,
    Ping = 4,
    LoadPlan = 5,
    ResponseOk = 0x8000,
    ResponseErr = 0x8001,
}

impl OpKind {
    pub fn from_u16(raw: u16) -> Result<Self, ProtocolError> {
        match raw {
            1 => Ok(Self::ForwardStage),
            2 => Ok(Self::KvRollback),
            3 => Ok(Self::CheckpointSsm),
            4 => Ok(Self::Ping),
            5 => Ok(Self::LoadPlan),
            0x8000 => Ok(Self::ResponseOk),
            0x8001 => Ok(Self::ResponseErr),
            other => Err(ProtocolError::UnknownOpKind(other)),
        }
    }
}

/// Wire tensor element format for inter-stage activation transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum WireDtype {
    /// IEEE-754 binary16 (default lossless activation wire format).
    Fp16 = 0,
    /// Brain float16 (wider dynamic range, exact exponent alignment with FP32).
    Bf16 = 1,
    /// E4M3 FP8 (opt-in 2x bandwidth reduction over constrained links).
    Fp8E4M3 = 2,
    /// Full IEEE-754 binary32 (exact bit-for-bit diagnostic / loopback parity mode).
    F32 = 3,
}

impl WireDtype {
    pub fn from_u8(raw: u8) -> Result<Self, ProtocolError> {
        match raw {
            0 => Ok(Self::Fp16),
            1 => Ok(Self::Bf16),
            2 => Ok(Self::Fp8E4M3),
            3 => Ok(Self::F32),
            other => Err(ProtocolError::UnknownWireDtype(other)),
        }
    }

    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::Fp16 | Self::Bf16 => 2,
            Self::Fp8E4M3 => 1,
            Self::F32 => 4,
        }
    }

    pub fn from_cli_str(s: &str) -> Result<Self, ProtocolError> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "bf16" => Ok(Self::Bf16),
            "fp8" | "fp8_e4m3" | "fp8e4m3" => Ok(Self::Fp8E4M3),
            "fp32" | "f32" => Ok(Self::F32),
            _ => Err(ProtocolError::InvalidPayload(format!(
                "unsupported wire dtype '{s}'"
            ))),
        }
    }
}

/// Fixed 36-byte stage RPC frame header (explicitly encoded/decoded in little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RpcStageFrameHeader {
    pub magic: [u8; 4],
    pub protocol_ver: u16,
    pub op_kind: OpKind,
    /// Fenced against `oflo-core` LeaseManager `cluster_epoch`.
    pub cluster_epoch: u64,
    pub seq_id: u32,
    pub start_pos: u32,
    /// `m = k + 1` tokens carried in ONE network hop (speculative or prefill chunk).
    pub batch_tokens: u16,
    pub hidden_dim: u16,
    pub wire_dtype: WireDtype,
    pub flags: u8,
    pub stage_id: u16,
    pub payload_bytes: u32,
}

impl RpcStageFrameHeader {
    pub fn new(op_kind: OpKind, cluster_epoch: u64) -> Self {
        Self {
            magic: OFRP_MAGIC,
            protocol_ver: OFRP_PROTOCOL_VER,
            op_kind,
            cluster_epoch,
            seq_id: 0,
            start_pos: 0,
            batch_tokens: 0,
            hidden_dim: 0,
            wire_dtype: WireDtype::Fp16,
            flags: 0,
            stage_id: 0,
            payload_bytes: 0,
        }
    }

    /// Explicitly encodes this header into 36 little-endian bytes (100% safe, zero UB).
    pub fn encode(&self) -> [u8; OFRP_HEADER_BYTES] {
        let mut buf = [0u8; OFRP_HEADER_BYTES];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..6].copy_from_slice(&self.protocol_ver.to_le_bytes());
        buf[6..8].copy_from_slice(&(self.op_kind as u16).to_le_bytes());
        buf[8..16].copy_from_slice(&self.cluster_epoch.to_le_bytes());
        buf[16..20].copy_from_slice(&self.seq_id.to_le_bytes());
        buf[20..24].copy_from_slice(&self.start_pos.to_le_bytes());
        buf[24..26].copy_from_slice(&self.batch_tokens.to_le_bytes());
        buf[26..28].copy_from_slice(&self.hidden_dim.to_le_bytes());
        buf[28] = self.wire_dtype as u8;
        buf[29] = self.flags;
        buf[30..32].copy_from_slice(&self.stage_id.to_le_bytes());
        buf[32..36].copy_from_slice(&self.payload_bytes.to_le_bytes());
        buf
    }

    /// Explicitly decodes 36 little-endian bytes and validates magic, version, enums, and bounds.
    pub fn decode(buf: &[u8; OFRP_HEADER_BYTES]) -> Result<Self, ProtocolError> {
        let magic: [u8; 4] = [buf[0], buf[1], buf[2], buf[3]];
        if magic != OFRP_MAGIC {
            return Err(ProtocolError::BadMagic(magic));
        }
        let protocol_ver = u16::from_le_bytes([buf[4], buf[5]]);
        if protocol_ver != OFRP_PROTOCOL_VER {
            return Err(ProtocolError::UnsupportedVersion(protocol_ver));
        }
        let op_kind = OpKind::from_u16(u16::from_le_bytes([buf[6], buf[7]]))?;
        let cluster_epoch = u64::from_le_bytes([
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
        ]);
        let seq_id = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let start_pos = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        let batch_tokens = u16::from_le_bytes([buf[24], buf[25]]);
        let hidden_dim = u16::from_le_bytes([buf[26], buf[27]]);
        let wire_dtype = WireDtype::from_u8(buf[28])?;
        let flags = buf[29];
        let stage_id = u16::from_le_bytes([buf[30], buf[31]]);
        let payload_bytes = u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]);
        if payload_bytes > OFRP_MAX_PAYLOAD_BYTES {
            return Err(ProtocolError::PayloadTooLarge {
                bytes: payload_bytes,
                max: OFRP_MAX_PAYLOAD_BYTES,
            });
        }
        Ok(Self {
            magic,
            protocol_ver,
            op_kind,
            cluster_epoch,
            seq_id,
            start_pos,
            batch_tokens,
            hidden_dim,
            wire_dtype,
            flags,
            stage_id,
            payload_bytes,
        })
    }

    /// Expected activation tensor byte size for a `ForwardStage` frame.
    pub fn expected_activation_bytes(&self) -> usize {
        (self.batch_tokens as usize)
            .saturating_mul(self.hidden_dim as usize)
            .saturating_mul(self.wire_dtype.elem_bytes())
    }
}

/// Control payload for `OpKind::LoadPlan`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadPlanRequest {
    pub model_path: String,
    pub stage_id: u16,
    pub layer_start: u16,
    pub layer_end: u16,
    pub max_context: u32,
    pub wire_dtype: WireDtype,
    pub device_hint: String,
    pub vram_budget_mb: u64,
}

/// Response payload for `OpKind::LoadPlan`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadPlanResponse {
    pub stage_id: u16,
    pub layer_start: u16,
    pub layer_end: u16,
    pub hidden_dim: u32,
    pub vocab_size: u32,
    pub arch_name: String,
    pub device_name: String,
    pub ready: bool,
}

/// Binary payload for `OpKind::KvRollback` (8 bytes LE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvRollbackPayload {
    pub new_kv_len: u32,
    pub ssm_snapshot_slot: u16,
    pub flags: u16,
}

impl KvRollbackPayload {
    pub const BYTES: usize = 8;

    pub fn encode(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[0..4].copy_from_slice(&self.new_kv_len.to_le_bytes());
        out[4..6].copy_from_slice(&self.ssm_snapshot_slot.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() != Self::BYTES {
            return Err(ProtocolError::InvalidPayload(format!(
                "KvRollback payload expected {} bytes, got {}",
                Self::BYTES,
                buf.len()
            )));
        }
        Ok(Self {
            new_kv_len: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            ssm_snapshot_slot: u16::from_le_bytes([buf[4], buf[5]]),
            flags: u16::from_le_bytes([buf[6], buf[7]]),
        })
    }
}

/// Binary payload for `OpKind::CheckpointSsm` (4 bytes LE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointSsmPayload {
    pub snapshot_slot: u16,
    /// `0` = capture CoW snapshot; `1` = restore CoW snapshot.
    pub restore: u8,
    pub reserved: u8,
}

impl CheckpointSsmPayload {
    pub const BYTES: usize = 4;

    pub fn encode(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[0..2].copy_from_slice(&self.snapshot_slot.to_le_bytes());
        out[2] = self.restore;
        out[3] = self.reserved;
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() != Self::BYTES {
            return Err(ProtocolError::InvalidPayload(format!(
                "CheckpointSsm payload expected {} bytes, got {}",
                Self::BYTES,
                buf.len()
            )));
        }
        Ok(Self {
            snapshot_slot: u16::from_le_bytes([buf[0], buf[1]]),
            restore: buf[2],
            reserved: buf[3],
        })
    }
}

/// JSON payload for `OpKind::Ping` request/response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PingPayload {
    pub client_ts_us: u64,
    pub server_ts_us: u64,
    pub server_epoch: u64,
    pub protocol_ver: u16,
    pub device: String,
    pub free_vram_mb: u64,
}

/// Structured RPC error codes returned inside `OpKind::ResponseErr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u16)]
pub enum RpcErrorCode {
    InvalidRequest = 1,
    StaleClusterEpoch = 2,
    StageNotLoaded = 3,
    ShapeMismatch = 4,
    ExecutionFailed = 5,
    RollbackFailed = 6,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorPayload {
    pub code: RpcErrorCode,
    pub server_epoch: u64,
    pub message: String,
}

/// Protocol and framing errors.
#[derive(Debug)]
pub enum ProtocolError {
    BadMagic([u8; 4]),
    UnsupportedVersion(u16),
    UnknownOpKind(u16),
    UnknownWireDtype(u8),
    PayloadTooLarge { bytes: u32, max: u32 },
    InvalidPayload(String),
    StaleEpoch { got: u64, expected_min: u64 },
    RemoteError(ErrorPayload),
    Io(io::Error),
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic(m) => write!(f, "invalid OFRP frame magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported OFRP protocol version: {v}"),
            Self::UnknownOpKind(op) => write!(f, "unknown OFRP op kind: {op}"),
            Self::UnknownWireDtype(dt) => write!(f, "unknown OFRP wire dtype: {dt}"),
            Self::PayloadTooLarge { bytes, max } => {
                write!(f, "OFRP payload {bytes} bytes exceeds limit {max}")
            }
            Self::InvalidPayload(msg) => write!(f, "invalid OFRP payload: {msg}"),
            Self::StaleEpoch { got, expected_min } => write!(
                f,
                "fenced stale cluster_epoch {got} (server epoch floor {expected_min})"
            ),
            Self::RemoteError(err) => {
                write!(
                    f,
                    "remote OFRP error {:?} (epoch {}): {}",
                    err.code, err.server_epoch, err.message
                )
            }
            Self::Io(e) => write!(f, "OFRP I/O error: {e}"),
        }
    }
}

impl std::error::Error for ProtocolError {}

impl From<io::Error> for ProtocolError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

// ============================================================================
// Low-Latency Socket Tuning (TCP_NODELAY + Windows SIO_TCP_SET_ACK_FREQUENCY)
// ============================================================================

#[cfg(windows)]
pub fn disable_windows_delayed_ack(stream: &TcpStream) {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{WSAIoctl, SOCKET};
    const SIO_TCP_SET_ACK_FREQUENCY: u32 = 0x9800_0017;
    let freq: i32 = 1;
    let mut bytes_returned: u32 = 0;
    // SAFETY: Valid WinSock SOCKET handle for the lifetime of `stream`; input points to
    // initialized `i32` with exact size and null overlapped/completion pointers.
    unsafe {
        let _ = WSAIoctl(
            stream.as_raw_socket() as SOCKET,
            SIO_TCP_SET_ACK_FREQUENCY,
            (&freq as *const i32).cast(),
            std::mem::size_of::<i32>() as u32,
            std::ptr::null_mut(),
            0,
            &mut bytes_returned,
            std::ptr::null_mut(),
            None,
        );
    }
}

#[cfg(not(windows))]
pub fn disable_windows_delayed_ack(_stream: &TcpStream) {}

/// Configures an `OFRP` TCP stream for minimal LAN RTT: `TCP_NODELAY`, Windows Delayed-ACK
/// disabled (`SIO_TCP_SET_ACK_FREQUENCY = 1`), 4 MiB socket buffers, and 30s keepalive.
pub fn configure_ofrp_socket(stream: &TcpStream) -> io::Result<()> {
    stream.set_nodelay(true)?;
    disable_windows_delayed_ack(stream);
    let sock_ref = socket2::SockRef::from(stream);
    let _ = sock_ref.set_send_buffer_size(OFRP_SOCKET_BUF_BYTES as usize);
    let _ = sock_ref.set_recv_buffer_size(OFRP_SOCKET_BUF_BYTES as usize);
    let ka = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(30))
        .with_interval(Duration::from_secs(10));
    let _ = sock_ref.set_tcp_keepalive(&ka);
    Ok(())
}

// ============================================================================
// Pure-Rust IEEE-754 FP16 / BF16 / FP8-E4M3 Wire Activation Codecs
// ============================================================================

/// Round-to-nearest-even IEEE-754 `f32 -> f16` bits.
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7c00 | ((mant >> 13) as u16).max(1);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00; // overflow to Inf
    }
    if unbiased < -24 {
        return sign; // underflow to signed zero
    }
    if unbiased < -14 {
        // Subnormal f16
        let shift = (-14 - unbiased) as u32;
        let m = 0x0080_0000 | mant;
        let shifted = m >> (shift + 13);
        let rem_mask = (1u32 << (shift + 13)) - 1;
        let half = 1u32 << (shift + 12);
        let rem = m & rem_mask;
        let round = if rem > half || (rem == half && (shifted & 1) != 0) {
            1
        } else {
            0
        };
        return sign | ((shifted + round) as u16);
    }

    let f16_exp = ((unbiased + 15) as u16) << 10;
    let shifted = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    let round = if rem > 0x1000 || (rem == 0x1000 && (shifted & 1) != 0) {
        1u16
    } else {
        0u16
    };
    sign | (f16_exp + shifted + round)
}

/// Exact IEEE-754 `f16` bits -> `f32`.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Round-to-nearest-even `f32 -> bf16` bits.
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN -> quiet NaN
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Exact `bf16` bits -> `f32`.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts `f32` to FP8 E4M3FN (`S=1, E=4, M=3, bias=7`, max finite `448.0`).
#[inline]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7f;
    }
    let sign: u8 = if val.is_sign_negative() { 0x80 } else { 0x00 };
    let abs = val.abs();
    if abs >= 448.0 {
        return sign | 0x7e; // max finite E4M3FN = 448.0
    }
    if abs < 1.0 / 512.0 {
        return sign;
    }
    let bits = abs.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp < -6 {
        // Subnormal E4M3: value = (m / 8) * 2^-6 = m * 2^-9
        let scaled = (abs * 512.0).round() as u8;
        return sign | scaled.min(7);
    }
    let e4 = (exp + 7) as u8;
    let m3 = (mant >> 20) as u8;
    let rem = mant & 0x000f_ffff;
    let round = if rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0) {
        1u8
    } else {
        0u8
    };
    let raw = ((e4 << 3) | m3).wrapping_add(round);
    sign | raw.min(0x7e)
}

/// Converts FP8 E4M3FN byte to `f32`.
#[inline]
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = (byte >> 3) & 0x0f;
    let mant = byte & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        return sign * (mant as f32) * (1.0_f32 / 512.0_f32);
    }
    let val = (1.0_f32 + (mant as f32) / 8.0_f32) * 2.0_f32.powi((exp as i32) - 7);
    sign * val
}

/// Encodes an `f32` activation slice into `dst` (clearing `dst` first, reusing allocation).
pub fn encode_activations(src: &[f32], dtype: WireDtype, dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(src.len() * dtype.elem_bytes());
    match dtype {
        WireDtype::Fp16 => {
            for &v in src {
                dst.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
        }
        WireDtype::Bf16 => {
            for &v in src {
                dst.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        WireDtype::Fp8E4M3 => {
            for &v in src {
                dst.push(f32_to_fp8_e4m3(v));
            }
        }
        WireDtype::F32 => {
            for &v in src {
                dst.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
}

/// Decodes raw wire activation bytes into `dst` (clearing `dst` first, reusing allocation).
pub fn decode_activations(
    src: &[u8],
    dtype: WireDtype,
    dst: &mut Vec<f32>,
) -> Result<(), ProtocolError> {
    let eb = dtype.elem_bytes();
    if !src.len().is_multiple_of(eb) {
        return Err(ProtocolError::InvalidPayload(format!(
            "wire activation byte length {} not divisible by elem size {} ({:?})",
            src.len(),
            eb,
            dtype
        )));
    }
    let count = src.len() / eb;
    dst.clear();
    dst.reserve(count);
    match dtype {
        WireDtype::Fp16 => {
            for &chunk in src.as_chunks::<2>().0 {
                dst.push(f16_bits_to_f32(u16::from_le_bytes(chunk)));
            }
        }
        WireDtype::Bf16 => {
            for &chunk in src.as_chunks::<2>().0 {
                dst.push(bf16_bits_to_f32(u16::from_le_bytes(chunk)));
            }
        }
        WireDtype::Fp8E4M3 => {
            for &b in src {
                dst.push(fp8_e4m3_to_f32(b));
            }
        }
        WireDtype::F32 => {
            for &chunk in src.as_chunks::<4>().0 {
                dst.push(f32::from_le_bytes(chunk));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip_all_fields() {
        let mut h = RpcStageFrameHeader::new(OpKind::ForwardStage, 0x0123_4567_89ab_cdef);
        h.seq_id = 42;
        h.start_pos = 1024;
        h.batch_tokens = 4;
        h.hidden_dim = 2048;
        h.wire_dtype = WireDtype::Bf16;
        h.flags = flags::CAPTURE_SSM_CKPT | flags::MTP_VERIFY;
        h.stage_id = 2;
        h.payload_bytes = (4 * 2048 * 2) as u32;

        let encoded = h.encode();
        assert_eq!(&encoded[0..4], b"OFRP");
        let decoded = RpcStageFrameHeader::decode(&encoded).expect("decode valid header");
        assert_eq!(h, decoded);
        assert_eq!(decoded.expected_activation_bytes(), 16384);
    }

    #[test]
    fn header_rejects_bad_magic_and_oversized_payload() {
        let mut raw = RpcStageFrameHeader::new(OpKind::Ping, 1).encode();
        raw[0] = b'X';
        assert!(matches!(
            RpcStageFrameHeader::decode(&raw),
            Err(ProtocolError::BadMagic(_))
        ));

        let mut big = RpcStageFrameHeader::new(OpKind::ForwardStage, 1);
        big.payload_bytes = OFRP_MAX_PAYLOAD_BYTES + 1;
        let big_raw = big.encode();
        assert!(matches!(
            RpcStageFrameHeader::decode(&big_raw),
            Err(ProtocolError::PayloadTooLarge { .. })
        ));
    }

    #[test]
    fn wire_dtype_codecs_roundtrip() {
        let sample = vec![-12.5_f32, -0.25, 0.0, 0.125, 1.0, 3.5, 42.0, 128.0];
        for (dt, rel_tol, abs_tol) in [
            (WireDtype::F32, 0.0_f32, 0.0_f32),
            (WireDtype::Fp16, 1e-3_f32, 1e-2_f32),
            (WireDtype::Bf16, 1e-2_f32, 1e-1_f32),
            (WireDtype::Fp8E4M3, 0.07_f32, 0.05_f32),
        ] {
            let mut wire = Vec::new();
            encode_activations(&sample, dt, &mut wire);
            assert_eq!(wire.len(), sample.len() * dt.elem_bytes());
            let mut decoded = Vec::new();
            decode_activations(&wire, dt, &mut decoded).expect("decode");
            assert_eq!(decoded.len(), sample.len());
            for (a, b) in sample.iter().zip(decoded.iter()) {
                let tol = (a.abs() * rel_tol).max(abs_tol);
                assert!(
                    (a - b).abs() <= tol,
                    "dtype={dt:?} expected {a} got {b} (tol {tol})"
                );
            }
        }
    }
}
