//! Safe, explicit little-endian wire framing for Oflo v8 Stage Activation RPC (`OFRP`).
//!
//! Zero `#[repr(C, packed)]` reference UB: every field of [`RpcStageFrameHeader`] is encoded
//! and decoded through explicit little-endian byte slices (`from_le_bytes` / `to_le_bytes`).
//!
//! Provides:
//! - Zero-copy header encode/decode directly into reusable 4 KiB page-aligned / 64-byte
//!   AVX-512-aligned (and Windows `VirtualLock` page-lockable) [`AlignedFrameBuffer`]s
//! - Hardware-accelerated F16C (`Fp16`), AVX2 (`Bf16`), compile-time L1 LUT (`Fp8E4M3`), and
//!   memcpy-speed little-endian (`F32`) activation codecs (`< 10 us` framing overhead)
//! - Low-latency LAN socket tuning (`TCP_NODELAY`, Windows `SIO_TCP_SET_ACK_FREQUENCY = 1`,
//!   pre-connect TCP window-scale buffer sizing for 1GbE / 2.5GbE / 10GbE / `EthernetDirect`)

use serde::{Deserialize, Serialize};
use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::fmt;
use std::io;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::time::Duration;
use tokio::net::{TcpSocket, TcpStream};

/// Magic header bytes identifying Oflo v8 Stage Activation RPC frames.
pub const OFRP_MAGIC: [u8; 4] = *b"OFRP";

/// Legacy OFRP v1 wire protocol version (still accepted on decode for backward compatibility).
pub const OFRP_PROTOCOL_VER_V1: u16 = 1;

/// Wire protocol version (`OFRP v2`: adds `NegotiateCaps`, `Heartbeat`, and `OFRP_FLAG_SCALED_FP8`).
pub const OFRP_PROTOCOL_VER: u16 = 2;

/// Fixed little-endian header size in bytes (4-byte aligned so tensor payloads start aligned).
pub const OFRP_HEADER_BYTES: usize = 36;

/// Upper bound on a single RPC frame payload (256 MiB) guarding against corrupt length fields.
pub const OFRP_MAX_PAYLOAD_BYTES: u32 = 256 * 1024 * 1024;

/// 4 MiB kernel TCP send/recv buffers matching `rpc_guard.rs` for 2.5GbE/10GbE activation bursts.
pub const OFRP_SOCKET_BUF_BYTES: u32 = 4 * 1024 * 1024;

/// Cache-line & AVX-512 ZMM alignment in bytes for reusable frame buffers.
pub const OFRP_FRAME_CACHELINE_ALIGN: usize = 64;

/// OS page alignment in bytes (strictly satisfies 64-byte AVX-512 and NIC DMA boundaries).
pub const OFRP_FRAME_PAGE_ALIGN: usize = 4096;

/// Default reusable aligned frame buffer capacity (64 KiB covers up to `m=8, hidden=4096` FP16
/// with zero steady-state reallocations).
pub const OFRP_DEFAULT_FRAME_CAPACITY: usize = 64 * 1024;

/// Target single-hop budget in microseconds on `EthernetDirect` links (`<= 0.85 ms`).
pub const OFRP_ETHERNET_DIRECT_HOP_BUDGET_US: u64 = 850;

/// Target CPU framing overhead budget in microseconds (`< 10 us`).
pub const OFRP_FRAMING_OVERHEAD_BUDGET_US: u64 = 10;

/// Frame flags bitmask.
pub mod flags {
    /// Capture an `O(1)` CoW DeltaNet SSM snapshot before advancing stage state.
    pub const CAPTURE_SSM_CKPT: u8 = 1 << 0;
    /// Request Multi-Token Prediction (`blk.40`) verification output alongside main logits.
    pub const MTP_VERIFY: u8 = 1 << 1;
    /// Request final vocabulary logits instead of intermediate hidden states.
    pub const FINAL_LOGITS: u8 = 1 << 2;
    /// Signals per-row FP32 absmax scales prefixed to `WireDtype::Fp8E4M3` payloads
    /// (`[batch_tokens * 4 B scales | batch_tokens * hidden_dim B E4M3]`) inside the existing 36-byte header.
    pub const SCALED_FP8: u8 = 1 << 3;
    /// Signals `batch_tokens * 4 B` little-endian `u32` token IDs prefixed before standard
    /// wire activation bytes (`[batch_tokens * 4 B LE u32 token_ids | standard activation bytes]`).
    pub const WITH_TOKEN_IDS: u8 = 1 << 4;
    /// Marks a frame as a response from server to coordinator.
    pub const IS_RESPONSE: u8 = 1 << 7;
}

/// Top-level alias for `flags::SCALED_FP8` (`1 << 3`).
pub const OFRP_FLAG_SCALED_FP8: u8 = flags::SCALED_FP8;

/// Top-level alias for `flags::WITH_TOKEN_IDS` (`1 << 4`).
pub const OFRP_FLAG_WITH_TOKEN_IDS: u8 = flags::WITH_TOKEN_IDS;

/// RPC operation discriminant encoded as little-endian `u16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u16)]
pub enum OpKind {
    ForwardStage = 1,
    KvRollback = 2,
    CheckpointSsm = 3,
    Ping = 4,
    LoadPlan = 5,
    NegotiateCaps = 6,
    Heartbeat = 7,
    ResponseOk = 0x8000,
    ResponseErr = 0x8001,
}

impl OpKind {
    #[inline]
    pub fn from_u16(raw: u16) -> Result<Self, ProtocolError> {
        match raw {
            1 => Ok(Self::ForwardStage),
            2 => Ok(Self::KvRollback),
            3 => Ok(Self::CheckpointSsm),
            4 => Ok(Self::Ping),
            5 => Ok(Self::LoadPlan),
            6 => Ok(Self::NegotiateCaps),
            7 => Ok(Self::Heartbeat),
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
    #[inline]
    pub fn from_u8(raw: u8) -> Result<Self, ProtocolError> {
        match raw {
            0 => Ok(Self::Fp16),
            1 => Ok(Self::Bf16),
            2 => Ok(Self::Fp8E4M3),
            3 => Ok(Self::F32),
            other => Err(ProtocolError::UnknownWireDtype(other)),
        }
    }

    #[inline]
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
    #[inline]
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

    /// Zero-copy little-endian header encoding directly into a caller-owned 36-byte array
    /// (100% safe, zero packed-struct UB).
    #[inline]
    pub fn encode_into(&self, dst: &mut [u8; OFRP_HEADER_BYTES]) {
        dst[0..4].copy_from_slice(&self.magic);
        dst[4..6].copy_from_slice(&self.protocol_ver.to_le_bytes());
        dst[6..8].copy_from_slice(&(self.op_kind as u16).to_le_bytes());
        dst[8..16].copy_from_slice(&self.cluster_epoch.to_le_bytes());
        dst[16..20].copy_from_slice(&self.seq_id.to_le_bytes());
        dst[20..24].copy_from_slice(&self.start_pos.to_le_bytes());
        dst[24..26].copy_from_slice(&self.batch_tokens.to_le_bytes());
        dst[26..28].copy_from_slice(&self.hidden_dim.to_le_bytes());
        dst[28] = self.wire_dtype as u8;
        dst[29] = self.flags;
        dst[30..32].copy_from_slice(&self.stage_id.to_le_bytes());
        dst[32..36].copy_from_slice(&self.payload_bytes.to_le_bytes());
    }

    /// Zero-copy little-endian header encoding directly into the first 36 bytes of `dst`.
    #[inline]
    pub fn encode_into_slice(&self, dst: &mut [u8]) -> Result<(), ProtocolError> {
        let dst_len = dst.len();
        let hdr_dst: &mut [u8; OFRP_HEADER_BYTES] = dst
            .get_mut(..OFRP_HEADER_BYTES)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| {
                ProtocolError::InvalidPayload(format!(
                    "OFRP header destination slice too small: {dst_len} < {OFRP_HEADER_BYTES}"
                ))
            })?;
        self.encode_into(hdr_dst);
        Ok(())
    }

    /// Explicitly encodes this header into 36 little-endian bytes (100% safe, zero UB).
    #[inline]
    pub fn encode(&self) -> [u8; OFRP_HEADER_BYTES] {
        let mut buf = [0u8; OFRP_HEADER_BYTES];
        self.encode_into(&mut buf);
        buf
    }

    /// Explicitly decodes 36 little-endian bytes and validates magic, version, enums, and bounds.
    #[inline]
    pub fn decode(buf: &[u8; OFRP_HEADER_BYTES]) -> Result<Self, ProtocolError> {
        let magic: [u8; 4] = [buf[0], buf[1], buf[2], buf[3]];
        if magic != OFRP_MAGIC {
            return Err(ProtocolError::BadMagic(magic));
        }
        let protocol_ver = u16::from_le_bytes([buf[4], buf[5]]);
        if protocol_ver != OFRP_PROTOCOL_VER && protocol_ver != OFRP_PROTOCOL_VER_V1 {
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

    /// Zero-copy decodes an `OFRP` header from the first 36 bytes of `buf`.
    #[inline]
    pub fn decode_slice(buf: &[u8]) -> Result<Self, ProtocolError> {
        let hdr_src: &[u8; OFRP_HEADER_BYTES] = buf
            .get(..OFRP_HEADER_BYTES)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| {
                ProtocolError::InvalidPayload(format!(
                    "OFRP header slice too short: {} < {OFRP_HEADER_BYTES}",
                    buf.len()
                ))
            })?;
        Self::decode(hdr_src)
    }

    /// Returns `true` when this frame carries per-row FP32 absmax scaled E4M3 activations.
    #[inline]
    pub const fn is_scaled_fp8(&self) -> bool {
        self.wire_dtype as u8 == WireDtype::Fp8E4M3 as u8
            && (self.flags & OFRP_FLAG_SCALED_FP8) != 0
    }

    /// Returns `true` when this `ForwardStage` frame prefixes `batch_tokens * 4 B` little-endian
    /// `u32` token IDs ahead of the standard wire activation bytes.
    #[inline]
    pub const fn has_token_ids(&self) -> bool {
        (self.flags & flags::WITH_TOKEN_IDS) != 0
    }

    /// Returns the effective [`OfrpWireCodec`] encoded by `(wire_dtype, flags)`.
    #[inline]
    pub const fn wire_codec(&self) -> OfrpWireCodec {
        OfrpWireCodec::from_header(self)
    }

    /// Checked expected activation tensor byte size for a `ForwardStage` frame (excluding any
    /// optional `flags::WITH_TOKEN_IDS` prefix).
    #[inline]
    pub fn checked_expected_activation_bytes(&self) -> Option<usize> {
        if self.is_scaled_fp8() {
            OfrpWireCodec::ScaledFp8E4M3
                .payload_bytes(self.batch_tokens as usize, self.hidden_dim as usize)
        } else {
            (self.batch_tokens as usize)
                .checked_mul(self.hidden_dim as usize)?
                .checked_mul(self.wire_dtype.elem_bytes())
        }
    }

    /// Expected activation tensor byte size for a `ForwardStage` frame (excluding any optional
    /// `flags::WITH_TOKEN_IDS` prefix).
    #[inline]
    pub fn expected_activation_bytes(&self) -> usize {
        self.checked_expected_activation_bytes()
            .unwrap_or(usize::MAX)
    }

    /// Checked total expected payload byte size for a `ForwardStage` frame, including the
    /// `batch_tokens * 4 B` little-endian `u32` token-ID prefix when `flags::WITH_TOKEN_IDS` is set.
    #[inline]
    pub fn checked_expected_forward_stage_payload_bytes(&self) -> Option<usize> {
        let act_bytes = self.checked_expected_activation_bytes()?;
        if self.has_token_ids() {
            let tok_bytes = (self.batch_tokens as usize).checked_mul(4)?;
            tok_bytes.checked_add(act_bytes)
        } else {
            Some(act_bytes)
        }
    }

    /// Total expected payload byte size for a `ForwardStage` frame, including any
    /// `flags::WITH_TOKEN_IDS` token-ID prefix.
    #[inline]
    pub fn expected_forward_stage_payload_bytes(&self) -> usize {
        self.checked_expected_forward_stage_payload_bytes()
            .unwrap_or(usize::MAX)
    }

    /// Validates that `payload_bytes` matches the expected `ForwardStage` payload size
    /// (including any `flags::WITH_TOKEN_IDS` prefix).
    #[inline]
    pub fn validate_forward_payload_len(&self) -> Result<usize, ProtocolError> {
        let expected = self
            .checked_expected_forward_stage_payload_bytes()
            .ok_or_else(|| {
                ProtocolError::InvalidPayload(
                    "ForwardStage tensor dimensions overflow usize".into(),
                )
            })?;
        if expected > OFRP_MAX_PAYLOAD_BYTES as usize {
            return Err(ProtocolError::PayloadTooLarge {
                bytes: expected.min(u32::MAX as usize) as u32,
                max: OFRP_MAX_PAYLOAD_BYTES,
            });
        }
        if self.payload_bytes as usize != expected {
            return Err(ProtocolError::InvalidPayload(format!(
                "ForwardStage payload_bytes {} != expected {} ({}x{} {:?}, with_token_ids={})",
                self.payload_bytes,
                expected,
                self.batch_tokens,
                self.hidden_dim,
                self.wire_dtype,
                self.has_token_ids()
            )));
        }
        Ok(expected)
    }

    /// Enforces `cluster_epoch >= min_cluster_epoch`, returning `ProtocolError::StaleEpoch` on violation.
    #[inline]
    pub fn check_epoch(&self, min_cluster_epoch: u64) -> Result<(), ProtocolError> {
        if self.cluster_epoch < min_cluster_epoch {
            return Err(ProtocolError::StaleEpoch {
                got: self.cluster_epoch,
                expected_min: min_cluster_epoch,
            });
        }
        Ok(())
    }

    #[inline]
    pub const fn is_response(&self) -> bool {
        (self.flags & flags::IS_RESPONSE) != 0
            || matches!(self.op_kind, OpKind::ResponseOk | OpKind::ResponseErr)
    }

    #[inline]
    pub const fn is_error(&self) -> bool {
        matches!(self.op_kind, OpKind::ResponseErr)
    }
}

/// Zero-copy borrowed view of an encoded `OFRP` wire frame (`[36-byte header | payload]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameEnvelope<'a> {
    pub header: RpcStageFrameHeader,
    pub payload: &'a [u8],
}

impl<'a> FrameEnvelope<'a> {
    /// Parses a complete wire frame without copying its payload.
    #[inline]
    pub fn parse(raw: &'a [u8]) -> Result<Self, ProtocolError> {
        let header = RpcStageFrameHeader::decode_slice(raw)?;
        let plen = header.payload_bytes as usize;
        let total = OFRP_HEADER_BYTES
            .checked_add(plen)
            .ok_or_else(|| ProtocolError::InvalidPayload("frame length overflow".into()))?;
        if raw.len() < total {
            return Err(ProtocolError::InvalidPayload(format!(
                "truncated OFRP frame: have {} bytes, need {} (header {} + payload {})",
                raw.len(),
                total,
                OFRP_HEADER_BYTES,
                plen
            )));
        }
        Ok(Self {
            header,
            payload: &raw[OFRP_HEADER_BYTES..total],
        })
    }

    /// Total wire bytes consumed by this frame (`OFRP_HEADER_BYTES + payload.len()`).
    #[inline]
    pub const fn wire_bytes(&self) -> usize {
        OFRP_HEADER_BYTES + self.payload.len()
    }
}

// ============================================================================
// Reusable 4 KiB Page-Aligned / 64-Byte AVX-512 Aligned Pinned Frame Buffers
// ============================================================================

#[cfg(windows)]
mod win_pin {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualLock(lp_address: *const c_void, dw_size: usize) -> i32;
        fn VirtualUnlock(lp_address: *const c_void, dw_size: usize) -> i32;
    }

    #[inline]
    pub unsafe fn lock_pages(ptr: *const u8, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        VirtualLock(ptr.cast::<c_void>(), len) != 0
    }

    #[inline]
    pub unsafe fn unlock_pages(ptr: *const u8, len: usize) {
        if len > 0 {
            let _ = VirtualUnlock(ptr.cast::<c_void>(), len);
        }
    }
}

/// Reusable 4 KiB page-aligned (and 64-byte AVX-512 cache-line aligned), optionally OS-pinned
/// contiguous frame buffer for zero-copy `OFRP` wire framing.
///
/// Backing pages are prefaulted via `alloc_zeroed` once on allocation/growth so steady-state
/// activation hops execute with **zero heap allocations, zero page faults, and zero redundant
/// memsets**, emitting `[36-byte header | payload]` in a single contiguous socket write.
pub struct AlignedFrameBuffer {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
    layout: Option<Layout>,
    pinned: bool,
    alloc_count: u64,
}

// SAFETY: `AlignedFrameBuffer` uniquely owns its backing heap allocation (identical to `Vec<u8>`)
// with no interior mutability.
unsafe impl Send for AlignedFrameBuffer {}
unsafe impl Sync for AlignedFrameBuffer {}

impl Drop for AlignedFrameBuffer {
    fn drop(&mut self) {
        self.unpin();
        if let Some(layout) = self.layout.take() {
            // SAFETY: `self.ptr` was allocated with `alloc_zeroed(layout)` and is uniquely owned.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

impl Default for AlignedFrameBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for AlignedFrameBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedFrameBuffer")
            .field("len", &self.len)
            .field("cap", &self.cap)
            .field("pinned", &self.pinned)
            .field("alloc_count", &self.alloc_count)
            .field("aligned_64", &self.is_aligned_64())
            .field("page_aligned", &self.is_page_aligned())
            .finish()
    }
}

impl AlignedFrameBuffer {
    /// Creates an empty aligned frame buffer without allocating until first use.
    pub const fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
            layout: None,
            pinned: false,
            alloc_count: 0,
        }
    }

    /// Allocates a 4 KiB page-aligned (64-byte AVX-512 aligned), prefaulted frame buffer.
    pub fn with_capacity(min_bytes: usize) -> Self {
        let mut buf = Self::new();
        if min_bytes > 0 {
            buf.reserve(min_bytes);
        }
        buf
    }

    /// Allocates a 4 KiB page-aligned frame buffer and attempts to pin pages in physical RAM
    /// (falling back gracefully if the OS working-set lock quota is reached).
    pub fn with_capacity_pinned(min_bytes: usize) -> Self {
        let mut buf = Self::with_capacity(min_bytes);
        let _ = buf.try_pin();
        buf
    }

    /// Attempts to lock backing pages in physical RAM (`VirtualLock` on Windows).
    pub fn try_pin(&mut self) -> bool {
        if self.cap == 0 {
            return false;
        }
        if self.pinned {
            return true;
        }
        #[cfg(windows)]
        {
            // SAFETY: `self.ptr..self.ptr + self.cap` is a live page-aligned allocation.
            let ok = unsafe { win_pin::lock_pages(self.ptr.as_ptr(), self.cap) };
            self.pinned = ok;
            ok
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    /// Unlocks pinned pages if currently locked.
    pub fn unpin(&mut self) {
        if self.pinned && self.cap > 0 {
            #[cfg(windows)]
            {
                // SAFETY: Matches the exact `(ptr, cap)` previously locked by `try_pin`.
                unsafe { win_pin::unlock_pages(self.ptr.as_ptr(), self.cap) };
            }
            self.pinned = false;
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub const fn is_pinned(&self) -> bool {
        self.pinned
    }

    #[inline]
    pub const fn alloc_count(&self) -> u64 {
        self.alloc_count
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn is_aligned_64(&self) -> bool {
        self.cap == 0 || (self.ptr.as_ptr() as usize).is_multiple_of(OFRP_FRAME_CACHELINE_ALIGN)
    }

    #[inline]
    pub fn is_page_aligned(&self) -> bool {
        self.cap == 0 || (self.ptr.as_ptr() as usize).is_multiple_of(OFRP_FRAME_PAGE_ALIGN)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Ensures capacity for at least `min_cap` bytes with 4 KiB page alignment.
    /// Does nothing (zero syscalls, zero allocations) when `min_cap <= self.cap`.
    pub fn reserve(&mut self, min_cap: usize) {
        if min_cap <= self.cap {
            return;
        }
        let was_pinned = self.pinned;
        let grown = min_cap.max(self.cap.saturating_mul(2));
        let new_cap = grown
            .checked_next_multiple_of(OFRP_FRAME_PAGE_ALIGN)
            .expect("AlignedFrameBuffer capacity overflow");
        let new_layout = Layout::from_size_align(new_cap, OFRP_FRAME_PAGE_ALIGN)
            .expect("invalid AlignedFrameBuffer layout");
        // SAFETY: `new_cap > 0` and alignment is a valid power of two; `alloc_zeroed` prefaults.
        let raw = unsafe { alloc_zeroed(new_layout) };
        let Some(new_nn) = NonNull::new(raw) else {
            handle_alloc_error(new_layout);
        };
        if self.len > 0 {
            // SAFETY: Both buffers are valid, non-overlapping, and `self.len <= self.cap < new_cap`.
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), new_nn.as_ptr(), self.len);
            }
        }
        self.unpin();
        if let Some(old_layout) = self.layout.take() {
            // SAFETY: `self.ptr` was allocated with `old_layout`.
            unsafe { dealloc(self.ptr.as_ptr(), old_layout) };
        }
        self.ptr = new_nn;
        self.cap = new_cap;
        self.layout = Some(new_layout);
        self.alloc_count += 1;
        if was_pinned {
            let _ = self.try_pin();
        }
    }

    /// Sets `len = new_len` (growing if needed) without re-zeroing already-initialized capacity.
    #[inline]
    pub fn resize_reuse(&mut self, new_len: usize) -> &mut [u8] {
        self.reserve(new_len);
        self.len = new_len;
        self.as_mut_slice()
    }

    /// Sets logical length within initialized capacity (`new_len <= self.cap`).
    #[inline]
    pub fn set_len(&mut self, new_len: usize) {
        assert!(
            new_len <= self.cap,
            "AlignedFrameBuffer::set_len({new_len}) exceeds capacity {}",
            self.cap
        );
        self.len = new_len;
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `0..self.len <= self.cap` is always initialized via `alloc_zeroed`.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `0..self.len <= self.cap` is always initialized and uniquely borrowed.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    /// Exposes the entire initialized backing capacity (`0..self.cap`) for direct socket reads.
    #[inline]
    pub fn as_capacity_mut(&mut self) -> &mut [u8] {
        if self.cap == 0 {
            &mut []
        } else {
            // SAFETY: Entire `0..self.cap` range was initialized by `alloc_zeroed`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.cap) }
        }
    }

    /// Exposes the entire initialized backing capacity (`0..self.cap`) as a shared byte slice.
    #[inline]
    pub fn as_capacity_slice(&self) -> &[u8] {
        if self.cap == 0 {
            &[]
        } else {
            // SAFETY: Entire `0..self.cap` range was initialized by `alloc_zeroed`.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.cap) }
        }
    }

    /// Copies `src` into this aligned buffer, reusing existing allocation without zeroing.
    #[inline]
    pub fn copy_from_slice(&mut self, src: &[u8]) {
        let dst = self.resize_reuse(src.len());
        dst.copy_from_slice(src);
    }

    /// Encodes `[36-byte OFRP header | raw payload]` contiguously into this aligned buffer so
    /// TCP transmission emits ONE write syscall and avoids split header/payload packets.
    #[inline]
    pub fn write_frame_raw(
        &mut self,
        header: &RpcStageFrameHeader,
        payload: &[u8],
    ) -> Result<&[u8], ProtocolError> {
        if payload.len() > OFRP_MAX_PAYLOAD_BYTES as usize {
            return Err(ProtocolError::PayloadTooLarge {
                bytes: payload.len().min(u32::MAX as usize) as u32,
                max: OFRP_MAX_PAYLOAD_BYTES,
            });
        }
        let mut hdr = *header;
        hdr.payload_bytes = payload.len() as u32;
        let total = OFRP_HEADER_BYTES + payload.len();
        let buf = self.resize_reuse(total);
        hdr.encode_into_slice(&mut buf[..OFRP_HEADER_BYTES])?;
        if !payload.is_empty() {
            buf[OFRP_HEADER_BYTES..].copy_from_slice(payload);
        }
        Ok(self.as_slice())
    }

    /// Zero-copy contiguous `ForwardStage` framing: encodes the 36-byte header at `[0..36]` and
    /// converts `input_f32` directly into `[36..36+payload_bytes]` in `header.wire_dtype` without
    /// any intermediate staging `Vec`.
    #[inline]
    pub fn encode_forward_stage_f32(
        &mut self,
        header: &RpcStageFrameHeader,
        input_f32: &[f32],
    ) -> Result<&[u8], ProtocolError> {
        let expected_elems = (header.batch_tokens as usize)
            .checked_mul(header.hidden_dim as usize)
            .ok_or_else(|| {
                ProtocolError::InvalidPayload("batch_tokens * hidden_dim overflow".into())
            })?;
        if input_f32.len() != expected_elems {
            return Err(ProtocolError::InvalidPayload(format!(
                "input_f32 len {} != batch_tokens ({}) * hidden_dim ({})",
                input_f32.len(),
                header.batch_tokens,
                header.hidden_dim
            )));
        }
        let payload_bytes = header
            .checked_expected_activation_bytes()
            .ok_or_else(|| ProtocolError::InvalidPayload("activation byte size overflow".into()))?;
        if payload_bytes > OFRP_MAX_PAYLOAD_BYTES as usize {
            return Err(ProtocolError::PayloadTooLarge {
                bytes: payload_bytes.min(u32::MAX as usize) as u32,
                max: OFRP_MAX_PAYLOAD_BYTES,
            });
        }
        let mut hdr = *header;
        hdr.payload_bytes = payload_bytes as u32;
        let total = OFRP_HEADER_BYTES + payload_bytes;
        let buf = self.resize_reuse(total);
        hdr.encode_into_slice(&mut buf[..OFRP_HEADER_BYTES])?;
        if hdr.is_scaled_fp8() {
            encode_scaled_fp8_e4m3_into(
                input_f32,
                hdr.batch_tokens as usize,
                hdr.hidden_dim as usize,
                &mut buf[OFRP_HEADER_BYTES..],
            )?;
        } else {
            encode_activations_into(input_f32, hdr.wire_dtype, &mut buf[OFRP_HEADER_BYTES..])?;
        }
        Ok(self.as_slice())
    }

    /// Zero-copy contiguous `ForwardStage` framing with `flags::WITH_TOKEN_IDS`: encodes the
    /// 36-byte header at `[0..36]`, `batch_tokens * 4 B` LE `u32` token IDs immediately after,
    /// and standard wire activation bytes immediately following.
    #[inline]
    pub fn encode_forward_stage_with_token_ids(
        &mut self,
        header: &RpcStageFrameHeader,
        token_ids: &[u32],
        input_f32: &[f32],
    ) -> Result<&[u8], ProtocolError> {
        let batch_tokens = header.batch_tokens as usize;
        if token_ids.len() != batch_tokens {
            return Err(ProtocolError::InvalidPayload(format!(
                "token_ids len {} != batch_tokens ({batch_tokens})",
                token_ids.len()
            )));
        }
        let expected_elems = batch_tokens
            .checked_mul(header.hidden_dim as usize)
            .ok_or_else(|| {
                ProtocolError::InvalidPayload("batch_tokens * hidden_dim overflow".into())
            })?;
        if input_f32.len() != expected_elems {
            return Err(ProtocolError::InvalidPayload(format!(
                "input_f32 len {} != batch_tokens ({}) * hidden_dim ({})",
                input_f32.len(),
                header.batch_tokens,
                header.hidden_dim
            )));
        }
        let mut hdr = *header;
        hdr.flags |= flags::WITH_TOKEN_IDS;
        let payload_bytes = hdr
            .checked_expected_forward_stage_payload_bytes()
            .ok_or_else(|| ProtocolError::InvalidPayload("payload byte size overflow".into()))?;
        if payload_bytes > OFRP_MAX_PAYLOAD_BYTES as usize {
            return Err(ProtocolError::PayloadTooLarge {
                bytes: payload_bytes.min(u32::MAX as usize) as u32,
                max: OFRP_MAX_PAYLOAD_BYTES,
            });
        }
        hdr.payload_bytes = payload_bytes as u32;
        let tok_bytes = batch_tokens * 4;
        let total = OFRP_HEADER_BYTES + payload_bytes;
        let buf = self.resize_reuse(total);
        hdr.encode_into_slice(&mut buf[..OFRP_HEADER_BYTES])?;
        let payload_dst = &mut buf[OFRP_HEADER_BYTES..];
        for (i, &tid) in token_ids.iter().enumerate() {
            payload_dst[i * 4..(i + 1) * 4].copy_from_slice(&tid.to_le_bytes());
        }
        let act_dst = &mut payload_dst[tok_bytes..];
        if hdr.is_scaled_fp8() {
            encode_scaled_fp8_e4m3_into(
                input_f32,
                batch_tokens,
                hdr.hidden_dim as usize,
                act_dst,
            )?;
        } else {
            encode_activations_into(input_f32, hdr.wire_dtype, act_dst)?;
        }
        Ok(self.as_slice())
    }
}

/// Thread-safe LIFO pool of reusable [`AlignedFrameBuffer`] slabs for zero-allocation pipeline stages.
pub struct FrameBufferPool {
    default_capacity: usize,
    pin_buffers: bool,
    max_pooled: usize,
    free_list: Mutex<Vec<AlignedFrameBuffer>>,
}

impl FrameBufferPool {
    pub fn new(default_capacity: usize, pin_buffers: bool, max_pooled: usize) -> Self {
        Self {
            default_capacity: default_capacity.max(OFRP_FRAME_PAGE_ALIGN),
            pin_buffers,
            max_pooled: max_pooled.max(1),
            free_list: Mutex::new(Vec::new()),
        }
    }

    pub fn acquire(&self, min_capacity: usize) -> AlignedFrameBuffer {
        let mut buf = self
            .free_list
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_else(|| {
                let cap = self.default_capacity.max(min_capacity);
                if self.pin_buffers {
                    AlignedFrameBuffer::with_capacity_pinned(cap)
                } else {
                    AlignedFrameBuffer::with_capacity(cap)
                }
            });
        buf.clear();
        if min_capacity > buf.capacity() {
            buf.reserve(min_capacity);
        }
        buf
    }

    pub fn release(&self, mut buf: AlignedFrameBuffer) {
        buf.clear();
        let mut guard = self.free_list.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() < self.max_pooled {
            guard.push(buf);
        }
    }

    pub fn pooled_count(&self) -> usize {
        self.free_list
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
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
    /// Optional SHA-256 `ValidatedModelContract` digest enforced across Coordinator and Worker
    /// (all-zero disables strict digest verification for backward compatibility).
    #[serde(default)]
    pub contract_digest: [u8; 32],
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
    /// SHA-256 `ValidatedModelContract` digest of the loaded worker model stage.
    #[serde(default)]
    pub contract_digest: [u8; 32],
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

    #[inline]
    pub fn encode(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[0..4].copy_from_slice(&self.new_kv_len.to_le_bytes());
        out[4..6].copy_from_slice(&self.ssm_snapshot_slot.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    #[inline]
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

    #[inline]
    pub fn encode(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[0..2].copy_from_slice(&self.snapshot_slot.to_le_bytes());
        out[2] = self.restore;
        out[3] = self.reserved;
        out
    }

    #[inline]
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

/// OFRP v2 activation wire codec selection.
///
/// Keeps exact IEEE-754 `F32Exact` (`L_inf == 0.0`) as the strict-lossless `m=1` decode default,
/// with `Bf16Exact` and per-row FP32 absmax `ScaledFp8E4M3` (signaled via `OFRP_FLAG_SCALED_FP8`
/// inside the existing 36-byte header) available for prefill chunks and opt-in constrained links.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum OfrpWireCodec {
    /// Strict-lossless exact IEEE-754 binary32 (`L_inf == 0.0`). Default for `m=1` decode.
    #[default]
    F32Exact,
    /// Brain float16 exact exponent alignment (`2x` wire reduction for prefill/opt-in links).
    Bf16Exact,
    /// Per-row FP32 absmax scaled OCP E4M3FN (`4x` wire reduction for prefill/opt-in links).
    /// Payload layout: `[batch_tokens * 4 B little-endian f32 row scales | batch_tokens * hidden_dim B E4M3]`.
    ScaledFp8E4M3,
    /// Legacy IEEE-754 binary16.
    Fp16,
}

impl OfrpWireCodec {
    /// Strict-lossless default codec for `m=1` decode hops (`L_inf == 0.0`).
    #[inline]
    pub const fn default_for_decode() -> Self {
        Self::F32Exact
    }

    #[inline]
    pub const fn wire_dtype(self) -> WireDtype {
        match self {
            Self::F32Exact => WireDtype::F32,
            Self::Bf16Exact => WireDtype::Bf16,
            Self::ScaledFp8E4M3 => WireDtype::Fp8E4M3,
            Self::Fp16 => WireDtype::Fp16,
        }
    }

    #[inline]
    pub const fn extra_flags(self) -> u8 {
        match self {
            Self::ScaledFp8E4M3 => OFRP_FLAG_SCALED_FP8,
            _ => 0,
        }
    }

    #[inline]
    pub const fn from_header(hdr: &RpcStageFrameHeader) -> Self {
        match hdr.wire_dtype {
            WireDtype::F32 => Self::F32Exact,
            WireDtype::Bf16 => Self::Bf16Exact,
            WireDtype::Fp8E4M3 if (hdr.flags & OFRP_FLAG_SCALED_FP8) != 0 => Self::ScaledFp8E4M3,
            WireDtype::Fp8E4M3 => Self::Fp16, // handled as raw unscaled fp8 via WireDtype path below
            WireDtype::Fp16 => Self::Fp16,
        }
    }

    #[inline]
    pub fn payload_bytes(self, batch_tokens: usize, hidden_dim: usize) -> Option<usize> {
        let elems = batch_tokens.checked_mul(hidden_dim)?;
        match self {
            Self::F32Exact => elems.checked_mul(4),
            Self::Bf16Exact | Self::Fp16 => elems.checked_mul(2),
            Self::ScaledFp8E4M3 => {
                let scale_bytes = batch_tokens.checked_mul(4)?;
                scale_bytes.checked_add(elems)
            }
        }
    }

    /// Encodes `batch_tokens x hidden_dim` FP32 activations into `dst` using this codec.
    pub fn encode_into(
        self,
        input_f32: &[f32],
        batch_tokens: usize,
        hidden_dim: usize,
        dst: &mut [u8],
    ) -> Result<usize, ProtocolError> {
        let elems = batch_tokens
            .checked_mul(hidden_dim)
            .ok_or_else(|| ProtocolError::InvalidPayload("activation shape overflow".into()))?;
        if input_f32.len() != elems {
            return Err(ProtocolError::InvalidPayload(format!(
                "encode_into input len {} != {}x{}",
                input_f32.len(),
                batch_tokens,
                hidden_dim
            )));
        }
        match self {
            Self::F32Exact => {
                let bytes = elems
                    .checked_mul(4)
                    .ok_or_else(|| ProtocolError::InvalidPayload("f32 byte size overflow".into()))?;
                encode_activations_into(input_f32, WireDtype::F32, &mut dst[..bytes])?;
                Ok(bytes)
            }
            Self::Bf16Exact => {
                let bytes = elems
                    .checked_mul(2)
                    .ok_or_else(|| ProtocolError::InvalidPayload("bf16 byte size overflow".into()))?;
                encode_activations_into(input_f32, WireDtype::Bf16, &mut dst[..bytes])?;
                Ok(bytes)
            }
            Self::Fp16 => {
                let bytes = elems
                    .checked_mul(2)
                    .ok_or_else(|| ProtocolError::InvalidPayload("fp16 byte size overflow".into()))?;
                encode_activations_into(input_f32, WireDtype::Fp16, &mut dst[..bytes])?;
                Ok(bytes)
            }
            Self::ScaledFp8E4M3 => {
                encode_scaled_fp8_e4m3_into(input_f32, batch_tokens, hidden_dim, dst)
            }
        }
    }

    /// Decodes a wire payload back into pre-sized `out_f32` (`batch_tokens * hidden_dim`).
    pub fn decode_into(
        self,
        payload: &[u8],
        batch_tokens: usize,
        hidden_dim: usize,
        out_f32: &mut [f32],
    ) -> Result<(), ProtocolError> {
        match self {
            Self::F32Exact => decode_activations_into(payload, WireDtype::F32, out_f32),
            Self::Bf16Exact => decode_activations_into(payload, WireDtype::Bf16, out_f32),
            Self::Fp16 => decode_activations_into(payload, WireDtype::Fp16, out_f32),
            Self::ScaledFp8E4M3 => {
                decode_scaled_fp8_e4m3_into(payload, batch_tokens, hidden_dim, out_f32)
            }
        }
    }

    /// Decodes a wire payload into `out_f32` (resizing `out_f32` to `batch_tokens * hidden_dim`).
    pub fn decode_vec(
        self,
        payload: &[u8],
        batch_tokens: usize,
        hidden_dim: usize,
        out_f32: &mut Vec<f32>,
    ) -> Result<(), ProtocolError> {
        let elems = batch_tokens
            .checked_mul(hidden_dim)
            .ok_or_else(|| ProtocolError::InvalidPayload("activation shape overflow".into()))?;
        out_f32.resize(elems, 0.0);
        self.decode_into(payload, batch_tokens, hidden_dim, out_f32)
    }
}

/// OCP E4M3FN maximum finite representable magnitude (`448.0`).
const FP8_E4M3_MAX_FINITE: f32 = 448.0;

/// Encodes `[batch_tokens, hidden_dim]` FP32 rows into per-row FP32 absmax scaled E4M3FN:
/// `[batch_tokens * 4 B LE f32 scales | batch_tokens * hidden_dim B E4M3FN]`.
pub fn encode_scaled_fp8_e4m3_into(
    input_f32: &[f32],
    batch_tokens: usize,
    hidden_dim: usize,
    dst: &mut [u8],
) -> Result<usize, ProtocolError> {
    let scale_bytes = batch_tokens
        .checked_mul(4)
        .ok_or_else(|| ProtocolError::InvalidPayload("scaled fp8 scale_bytes overflow".into()))?;
    let elems = batch_tokens
        .checked_mul(hidden_dim)
        .ok_or_else(|| ProtocolError::InvalidPayload("scaled fp8 elems overflow".into()))?;
    let needed = scale_bytes
        .checked_add(elems)
        .ok_or_else(|| ProtocolError::InvalidPayload("scaled fp8 payload overflow".into()))?;
    if input_f32.len() != elems {
        return Err(ProtocolError::InvalidPayload(format!(
            "scaled fp8 input len {} != {}x{}",
            input_f32.len(),
            batch_tokens,
            hidden_dim
        )));
    }
    if dst.len() < needed {
        return Err(ProtocolError::InvalidPayload(format!(
            "scaled fp8 dst len {} < needed {needed}",
            dst.len()
        )));
    }

    let (scales_dst, data_dst) = dst[..needed].split_at_mut(scale_bytes);
    for row in 0..batch_tokens {
        let row_src = &input_f32[row * hidden_dim..(row + 1) * hidden_dim];
        let mut absmax = 0.0f32;
        for &v in row_src {
            let a = v.abs();
            if a.is_finite() && a > absmax {
                absmax = a;
            }
        }
        let scale = if absmax > 0.0 {
            absmax / FP8_E4M3_MAX_FINITE
        } else {
            1.0
        };
        let inv_scale = 1.0 / scale;
        scales_dst[row * 4..(row + 1) * 4].copy_from_slice(&scale.to_le_bytes());
        let row_dst = &mut data_dst[row * hidden_dim..(row + 1) * hidden_dim];
        for (s, d) in row_src.iter().zip(row_dst.iter_mut()) {
            *d = f32_to_fp8_e4m3(*s * inv_scale);
        }
    }
    Ok(needed)
}

/// Decodes per-row FP32 absmax scaled E4M3FN payload back into `out_f32`.
pub fn decode_scaled_fp8_e4m3_into(
    payload: &[u8],
    batch_tokens: usize,
    hidden_dim: usize,
    out_f32: &mut [f32],
) -> Result<(), ProtocolError> {
    let scale_bytes = batch_tokens
        .checked_mul(4)
        .ok_or_else(|| ProtocolError::InvalidPayload("scaled fp8 scale_bytes overflow".into()))?;
    let elems = batch_tokens
        .checked_mul(hidden_dim)
        .ok_or_else(|| ProtocolError::InvalidPayload("scaled fp8 elems overflow".into()))?;
    let expected = scale_bytes
        .checked_add(elems)
        .ok_or_else(|| ProtocolError::InvalidPayload("scaled fp8 payload overflow".into()))?;
    if payload.len() != expected {
        return Err(ProtocolError::InvalidPayload(format!(
            "scaled fp8 payload len {} != expected {expected} ({batch_tokens}x{hidden_dim})",
            payload.len()
        )));
    }
    if out_f32.len() != elems {
        return Err(ProtocolError::InvalidPayload(format!(
            "scaled fp8 output len {} != expected {elems}",
            out_f32.len()
        )));
    }

    let (scales_src, data_src) = payload.split_at(scale_bytes);
    for row in 0..batch_tokens {
        let scale = f32::from_le_bytes([
            scales_src[row * 4],
            scales_src[row * 4 + 1],
            scales_src[row * 4 + 2],
            scales_src[row * 4 + 3],
        ]);
        let row_src = &data_src[row * hidden_dim..(row + 1) * hidden_dim];
        let row_dst = &mut out_f32[row * hidden_dim..(row + 1) * hidden_dim];
        for (&b, d) in row_src.iter().zip(row_dst.iter_mut()) {
            *d = fp8_e4m3_to_f32(b) * scale;
        }
    }
    Ok(())
}

/// Decodes a `ForwardStage` activation payload respecting both `wire_dtype` and
/// `OFRP_FLAG_SCALED_FP8` in `header`.
pub fn decode_activations_for_header(
    header: &RpcStageFrameHeader,
    payload: &[u8],
    out_f32: &mut Vec<f32>,
) -> Result<(), ProtocolError> {
    if header.is_scaled_fp8() {
        OfrpWireCodec::ScaledFp8E4M3.decode_vec(
            payload,
            header.batch_tokens as usize,
            header.hidden_dim as usize,
            out_f32,
        )
    } else {
        decode_activations(payload, header.wire_dtype, out_f32)
    }
}

/// Zero-allocation decode of a `ForwardStage` activation payload respecting both `wire_dtype`
/// and `OFRP_FLAG_SCALED_FP8` in `header`.
pub fn decode_activations_for_header_into(
    header: &RpcStageFrameHeader,
    payload: &[u8],
    out_f32: &mut [f32],
) -> Result<(), ProtocolError> {
    if header.is_scaled_fp8() {
        decode_scaled_fp8_e4m3_into(
            payload,
            header.batch_tokens as usize,
            header.hidden_dim as usize,
            out_f32,
        )
    } else {
        decode_activations_into(payload, header.wire_dtype, out_f32)
    }
}

/// Splits an optional `flags::WITH_TOKEN_IDS` prefix (`batch_tokens * 4 B` little-endian `u32`
/// token IDs) from a `ForwardStage` wire payload, returning `(token_ids, activation_bytes)`.
pub fn split_token_ids_prefix<'a>(
    header: &RpcStageFrameHeader,
    payload: &'a [u8],
) -> Result<(Vec<u32>, &'a [u8]), ProtocolError> {
    if !header.has_token_ids() {
        return Ok((Vec::new(), payload));
    }
    let batch_tokens = header.batch_tokens as usize;
    let tok_bytes = batch_tokens
        .checked_mul(4)
        .ok_or_else(|| ProtocolError::InvalidPayload("token_ids byte length overflow".into()))?;
    if payload.len() < tok_bytes {
        return Err(ProtocolError::InvalidPayload(format!(
            "WITH_TOKEN_IDS payload len {} < required token prefix {} ({batch_tokens} tokens)",
            payload.len(),
            tok_bytes
        )));
    }
    let (tok_slice, act_slice) = payload.split_at(tok_bytes);
    let mut token_ids = Vec::with_capacity(batch_tokens);
    for &chunk in tok_slice.as_chunks::<4>().0 {
        token_ids.push(u32::from_le_bytes(chunk));
    }
    Ok((token_ids, act_slice))
}

/// Encodes `[batch_tokens * 4 B LE u32 token_ids | standard activation bytes]` into `dst`
/// for `ForwardStage` frames carrying `flags::WITH_TOKEN_IDS`.
pub fn encode_with_token_ids(
    header: &RpcStageFrameHeader,
    token_ids: &[u32],
    activations_f32: &[f32],
    dst: &mut Vec<u8>,
) -> Result<(), ProtocolError> {
    let batch_tokens = header.batch_tokens as usize;
    let hidden_dim = header.hidden_dim as usize;
    if token_ids.len() != batch_tokens {
        return Err(ProtocolError::InvalidPayload(format!(
            "encode_with_token_ids token_ids len {} != batch_tokens ({batch_tokens})",
            token_ids.len()
        )));
    }
    let expected_elems = batch_tokens
        .checked_mul(hidden_dim)
        .ok_or_else(|| ProtocolError::InvalidPayload("activation shape overflow".into()))?;
    if activations_f32.len() != expected_elems {
        return Err(ProtocolError::InvalidPayload(format!(
            "encode_with_token_ids activations len {} != {}x{}",
            activations_f32.len(),
            batch_tokens,
            hidden_dim
        )));
    }
    let tok_bytes = batch_tokens
        .checked_mul(4)
        .ok_or_else(|| ProtocolError::InvalidPayload("token_ids byte length overflow".into()))?;
    let act_bytes = header
        .checked_expected_activation_bytes()
        .ok_or_else(|| ProtocolError::InvalidPayload("activation byte length overflow".into()))?;
    let total = tok_bytes
        .checked_add(act_bytes)
        .ok_or_else(|| ProtocolError::InvalidPayload("payload byte length overflow".into()))?;
    dst.resize(total, 0);
    for (i, &tid) in token_ids.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&tid.to_le_bytes());
    }
    if header.is_scaled_fp8() {
        encode_scaled_fp8_e4m3_into(activations_f32, batch_tokens, hidden_dim, &mut dst[tok_bytes..])?;
    } else {
        encode_activations_into(activations_f32, header.wire_dtype, &mut dst[tok_bytes..])?;
    }
    Ok(())
}

/// Decodes a `ForwardStage` payload into `(out_token_ids, out_activations_f32)`, stripping
/// the `batch_tokens * 4 B` LE `u32` prefix when `(header.flags & flags::WITH_TOKEN_IDS) != 0`.
pub fn decode_with_token_ids(
    header: &RpcStageFrameHeader,
    payload: &[u8],
    out_token_ids: &mut Vec<u32>,
    out_activations_f32: &mut Vec<f32>,
) -> Result<(), ProtocolError> {
    out_token_ids.clear();
    let act_payload = if header.has_token_ids() {
        let batch_tokens = header.batch_tokens as usize;
        let tok_bytes = batch_tokens
            .checked_mul(4)
            .ok_or_else(|| ProtocolError::InvalidPayload("token_ids byte length overflow".into()))?;
        if payload.len() < tok_bytes {
            return Err(ProtocolError::InvalidPayload(format!(
                "WITH_TOKEN_IDS payload len {} < required token prefix {} ({batch_tokens} tokens)",
                payload.len(),
                tok_bytes
            )));
        }
        let (tok_slice, act_slice) = payload.split_at(tok_bytes);
        out_token_ids.reserve(batch_tokens);
        for &chunk in tok_slice.as_chunks::<4>().0 {
            out_token_ids.push(u32::from_le_bytes(chunk));
        }
        act_slice
    } else {
        payload
    };
    decode_activations_for_header(header, act_payload, out_activations_f32)
}

/// JSON request payload for `OpKind::NegotiateCaps` (OFRP v2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NegotiateCapsRequest {
    pub client_protocol_ver: u16,
    pub requested_decode_codec: OfrpWireCodec,
    pub requested_prefill_codec: OfrpWireCodec,
    pub pipeline_depth: u16,
}

/// JSON response payload for `OpKind::NegotiateCaps` (OFRP v2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NegotiateCapsResponse {
    pub server_protocol_ver: u16,
    pub server_epoch: u64,
    pub device: String,
    pub free_vram_mb: u64,
    pub negotiated_decode_codec: OfrpWireCodec,
    pub negotiated_prefill_codec: OfrpWireCodec,
    pub supports_scaled_fp8: bool,
    pub max_pipeline_depth: u16,
}

/// JSON payload for `OpKind::Heartbeat` (OFRP v2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeartbeatPayload {
    pub seq_num: u64,
    pub client_ts_us: u64,
    pub server_ts_us: u64,
    pub server_epoch: u64,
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
    ContractMismatch = 8,
}

impl RpcErrorCode {
    /// Converts a raw little-endian `u16` wire code into an [`RpcErrorCode`].
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::InvalidRequest),
            2 => Some(Self::StaleClusterEpoch),
            3 => Some(Self::StageNotLoaded),
            4 => Some(Self::ShapeMismatch),
            5 => Some(Self::ExecutionFailed),
            6 => Some(Self::RollbackFailed),
            8 => Some(Self::ContractMismatch),
            _ => None,
        }
    }

    /// Returns the structured `OFLO_ERR_*` diagnostic code for this RPC error.
    #[inline]
    pub const fn diagnostic_code(self) -> &'static str {
        match self {
            Self::InvalidRequest | Self::ShapeMismatch => "OFLO_ERR_BAD_REQUEST",
            Self::StaleClusterEpoch => "OFLO_ERR_RPC_STALE_EPOCH",
            Self::StageNotLoaded => "OFLO_ERR_ENGINE_UNAVAILABLE",
            Self::ExecutionFailed | Self::RollbackFailed => "OFLO_ERR_INTERNAL",
            Self::ContractMismatch => "OFLO_ERR_CONTRACT_MISMATCH",
        }
    }

    /// Returns an actionable remediation hint for operators and UI diagnostics.
    #[inline]
    pub const fn remediation_hint(self) -> &'static str {
        match self {
            Self::InvalidRequest => "Verify the OFRP v2 frame payload schema and retry.",
            Self::StaleClusterEpoch => {
                "Advance the client cluster_epoch to the latest lease epoch and reconnect."
            }
            Self::StageNotLoaded => {
                "Send OpKind::LoadPlan for the target stage_id before dispatching ForwardStage hops."
            }
            Self::ShapeMismatch => {
                "Ensure input activation elements match batch_tokens * hidden_dim and wire_dtype."
            }
            Self::ExecutionFailed => {
                "Inspect worker-rpc.log for GPU/CUDA/CPU execution errors and verify free VRAM."
            }
            Self::RollbackFailed => {
                "Reset the sequence KV/SSM state or start a fresh sequence ID on the worker."
            }
            Self::ContractMismatch => {
                "Ensure Coordinator and Worker load the exact same GGUF model and ValidatedModelContract digest."
            }
        }
    }
}

impl fmt::Display for RpcErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::InvalidRequest => "InvalidRequest",
            Self::StaleClusterEpoch => "StaleClusterEpoch",
            Self::StageNotLoaded => "StageNotLoaded",
            Self::ShapeMismatch => "ShapeMismatch",
            Self::ExecutionFailed => "ExecutionFailed",
            Self::RollbackFailed => "RollbackFailed",
            Self::ContractMismatch => "ContractMismatch",
        };
        write!(f, "{name}({})", *self as u16)
    }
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
    Timeout { op: &'static str, timeout_ms: u64 },
    Io(io::Error),
}

impl ProtocolError {
    /// Returns the structured `OFLO_ERR_*` diagnostic code for this protocol/transport error.
    #[inline]
    pub fn diagnostic_code(&self) -> &'static str {
        match self {
            Self::BadMagic(_)
            | Self::UnsupportedVersion(_)
            | Self::UnknownOpKind(_)
            | Self::UnknownWireDtype(_)
            | Self::PayloadTooLarge { .. }
            | Self::InvalidPayload(_) => "OFLO_ERR_BAD_REQUEST",
            Self::StaleEpoch { .. } => "OFLO_ERR_RPC_STALE_EPOCH",
            Self::RemoteError(err) => err.code.diagnostic_code(),
            Self::Timeout { .. } => "OFLO_ERR_RPC_TIMEOUT",
            Self::Io(e) if e.kind() == io::ErrorKind::TimedOut => "OFLO_ERR_RPC_TIMEOUT",
            Self::Io(_) => "OFLO_ERR_RPC_DISCONNECTED",
        }
    }

    /// Returns an actionable remediation hint for this error.
    #[inline]
    pub fn remediation_hint(&self) -> &'static str {
        match self {
            Self::BadMagic(_)
            | Self::UnsupportedVersion(_)
            | Self::UnknownOpKind(_)
            | Self::UnknownWireDtype(_)
            | Self::PayloadTooLarge { .. }
            | Self::InvalidPayload(_) => {
                "Verify both Coordinator and Worker run matching OFRP v2 binaries and reconnect cleanly."
            }
            Self::StaleEpoch { .. } => {
                "Reconnect with the server's active cluster_epoch to fence stale in-flight frames."
            }
            Self::RemoteError(err) => err.code.remediation_hint(),
            Self::Timeout { .. } => {
                "Remote oflo-rpc worker timed out; check LAN cable/link health and reconnect with a bumped epoch."
            }
            Self::Io(_) => {
                "TCP connection to oflo-rpc worker was reset or closed; reconnect with a bumped cluster_epoch."
            }
        }
    }

    /// Returns `true` when the error represents a transient socket reset/EOF/timeout that can be
    /// healed by dropping the broken stream and performing an epoch-fenced reconnect.
    #[inline]
    pub fn is_reconnectable(&self) -> bool {
        match self {
            Self::Timeout { .. } => true,
            Self::Io(e) => io_error_is_reconnectable(e),
            _ => false,
        }
    }
}

/// `true` when `e` is a mid-session dropped TCP link (RST, FIN, broken pipe, idle timeout).
///
/// Used by the OFRP server idle-boundary reader so a peer abort is a clean disconnect rather
/// than a protocol error, and by the client reconnect classifier.
#[inline]
pub fn io_error_is_dropped_link(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::UnexpectedEof
            | io::ErrorKind::TimedOut
            | io::ErrorKind::NotConnected
            | io::ErrorKind::WriteZero
    ) || io_error_matches_dropped_link_os_code(e)
}

/// `true` when `e` is a dropped link **or** a connect-time refusal/unreachable that a reconnect
/// with backoff can heal.
#[inline]
pub fn io_error_is_reconnectable(e: &io::Error) -> bool {
    if io_error_is_dropped_link(e) {
        return true;
    }
    matches!(
        e.kind(),
        io::ErrorKind::ConnectionRefused
            | io::ErrorKind::NetworkUnreachable
            | io::ErrorKind::HostUnreachable
            | io::ErrorKind::AddrNotAvailable
    ) || matches!(
        e.raw_os_error(),
        Some(
            111 // ECONNREFUSED (Linux)
            | 101 // ENETUNREACH (Linux)
            | 113 // EHOSTUNREACH (Linux)
            | 10061 // WSAECONNREFUSED
            | 10051 // WSAENETUNREACH
            | 10065 // WSAEHOSTUNREACH
        )
    )
}

#[inline]
fn io_error_matches_dropped_link_os_code(e: &io::Error) -> bool {
    matches!(
        e.raw_os_error(),
        Some(
            32 // ERROR_BROKEN_PIPE / EPIPE
            | 64 // ERROR_NETNAME_DELETED (Windows dropped SMB/TCP name)
            | 103 // ECONNABORTED (Linux)
            | 104 // ECONNRESET (Linux)
            | 110 // ETIMEDOUT (Linux)
            | 1236 // ERROR_CONNECTION_ABORTED (Windows)
            | 10053 // WSAECONNABORTED
            | 10054 // WSAECONNRESET
            | 10060 // WSAETIMEDOUT
        )
    )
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
            Self::Timeout { op, timeout_ms } => {
                write!(
                    f,
                    "[OFLO_ERR_RPC_TIMEOUT] OFRP {op} timed out after {timeout_ms}ms"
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

/// Transport tuning profile for LAN / direct-wired Oflo v8 clusters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LanLinkProfile {
    /// Local loopback (`127.0.0.1` / `::1`) parity & benchmark link.
    Loopback,
    /// Direct Ethernet cable (`EthernetDirect`, 2.5GbE/10GbE point-to-point, `<= 0.85 ms` hop).
    EthernetDirect,
    /// Standard 1GbE switched LAN cluster.
    Lan1GbE,
    /// 2.5GbE switched LAN cluster.
    Lan2p5GbE,
    /// 10GbE switched / SFP+ LAN cluster.
    Lan10GbE,
}

impl LanLinkProfile {
    /// Recommended kernel TCP send/recv buffer size in bytes for this link class.
    #[inline]
    pub const fn socket_buf_bytes(self) -> u32 {
        match self {
            Self::Lan1GbE => 2 * 1024 * 1024,
            Self::Loopback | Self::EthernetDirect | Self::Lan2p5GbE => OFRP_SOCKET_BUF_BYTES,
            Self::Lan10GbE => 8 * 1024 * 1024,
        }
    }

    /// Target single-hop RTT budget in microseconds for telemetry and SLA checks.
    #[inline]
    pub const fn hop_budget_us(self) -> u64 {
        match self {
            Self::Loopback => 250,
            Self::Lan10GbE => 500,
            Self::EthernetDirect => OFRP_ETHERNET_DIRECT_HOP_BUDGET_US,
            Self::Lan2p5GbE => 1000,
            Self::Lan1GbE => 1500,
        }
    }

    /// Recommended default double-buffered pipeline depth for micro-batch streaming.
    #[inline]
    pub const fn default_pipeline_depth(self) -> usize {
        match self {
            Self::Loopback | Self::EthernetDirect | Self::Lan1GbE => 2,
            Self::Lan2p5GbE => 3,
            Self::Lan10GbE => 4,
        }
    }
}

/// Normalizes IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) into plain `IpAddr::V4`.
#[inline]
pub fn normalize_rpc_ip(ip: std::net::IpAddr) -> std::net::IpAddr {
    match ip {
        std::net::IpAddr::V6(v6) => v6
            .to_ipv4_mapped()
            .map(std::net::IpAddr::V4)
            .unwrap_or(std::net::IpAddr::V6(v6)),
        v4 => v4,
    }
}

/// Returns `true` if `ip` is inside Tailscale / RFC 6598 CGNAT (`100.64.0.0/10`),
/// which is strictly forbidden for high-bandwidth OFRP stage RPC.
#[inline]
pub fn is_tailscale_cgnat_ip(ip: std::net::IpAddr) -> bool {
    match normalize_rpc_ip(ip) {
        std::net::IpAddr::V4(v4) => {
            let [a, b, _, _] = v4.octets();
            a == 100 && (64..=127).contains(&b)
        }
        std::net::IpAddr::V6(_) => false,
    }
}

/// Returns `true` if `ip` is an RFC 1918 private LAN IPv4 address (`10/8`, `172.16/12`, `192.168/16`).
#[inline]
pub fn is_rfc1918_ip(ip: std::net::IpAddr) -> bool {
    match normalize_rpc_ip(ip) {
        std::net::IpAddr::V4(v4) => v4.is_private(),
        std::net::IpAddr::V6(_) => false,
    }
}

/// Returns `true` if `ip` is an RFC 3927 Direct-Ethernet link-local IPv4 address (`169.254.0.0/16`)
/// excluding cloud instance metadata (`169.254.169.254`).
#[inline]
pub fn is_direct_ethernet_link_local_ip(ip: std::net::IpAddr) -> bool {
    match normalize_rpc_ip(ip) {
        std::net::IpAddr::V4(v4) => {
            v4.is_link_local() && v4 != std::net::Ipv4Addr::new(169, 254, 169, 254)
        }
        std::net::IpAddr::V6(_) => false,
    }
}

/// Returns `true` if `ip` is permitted as an OFRP RPC peer: loopback, RFC 1918 private LAN,
/// or Direct-Ethernet `169.254.0.0/16` (excluding cloud metadata `169.254.169.254`).
/// Strictly rejects Tailscale `100.64.0.0/10`, public IPs, and unspecified addresses.
#[inline]
pub fn is_trusted_rpc_peer_ip(ip: std::net::IpAddr) -> bool {
    let norm = normalize_rpc_ip(ip);
    if norm.is_unspecified() || is_tailscale_cgnat_ip(norm) {
        return false;
    }
    norm.is_loopback() || is_rfc1918_ip(norm) || is_direct_ethernet_link_local_ip(norm)
}

/// Validates an outbound/inbound OFRP RPC peer IP against the private LAN + Direct-Ethernet boundary.
pub fn validate_rpc_peer_ip(ip: std::net::IpAddr) -> Result<std::net::IpAddr, String> {
    let norm = normalize_rpc_ip(ip);
    if is_tailscale_cgnat_ip(norm) {
        return Err(format!(
            "Tailscale / CGNAT IP {norm} (100.64.0.0/10) is strictly forbidden for OFRP RPC"
        ));
    }
    if norm == std::net::IpAddr::V4(std::net::Ipv4Addr::new(169, 254, 169, 254)) {
        return Err("Cloud metadata IP 169.254.169.254 is strictly forbidden for OFRP RPC".into());
    }
    if !is_trusted_rpc_peer_ip(norm) {
        return Err(format!(
            "Public or non-private IP {norm} is forbidden for OFRP RPC (only loopback, RFC1918, and Direct-Ethernet 169.254.0.0/16 are permitted)"
        ));
    }
    Ok(norm)
}

/// Validates an OFRP server bind IP (permits `0.0.0.0` / `::` wildcard bind plus all trusted
/// loopback, RFC 1918, and Direct-Ethernet `169.254.0.0/16` addresses; rejects Tailscale & public IPs).
pub fn validate_rpc_bind_ip(ip: std::net::IpAddr) -> Result<std::net::IpAddr, String> {
    let norm = normalize_rpc_ip(ip);
    if norm.is_unspecified() {
        return Ok(norm);
    }
    validate_rpc_peer_ip(norm)
}

/// Verified socket tuning outcome captured during `OFRP` connection setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SocketTuningReport {
    pub link_profile: LanLinkProfile,
    pub nodelay: bool,
    pub windows_ack_frequency_applied: bool,
    pub send_buf_bytes: usize,
    pub recv_buf_bytes: usize,
}

#[cfg(windows)]
pub fn try_disable_windows_delayed_ack(stream: &TcpStream) -> bool {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{WSAIoctl, SOCKET};
    const SIO_TCP_SET_ACK_FREQUENCY: u32 = 0x9800_0017;
    let freq: i32 = 1;
    let mut bytes_returned: u32 = 0;
    // SAFETY: Valid WinSock SOCKET handle for the lifetime of `stream`; input points to
    // initialized `i32` with exact size and null overlapped/completion pointers.
    let rc = unsafe {
        WSAIoctl(
            stream.as_raw_socket() as SOCKET,
            SIO_TCP_SET_ACK_FREQUENCY,
            (&freq as *const i32).cast(),
            std::mem::size_of::<i32>() as u32,
            std::ptr::null_mut(),
            0,
            &mut bytes_returned,
            std::ptr::null_mut(),
            None,
        )
    };
    rc == 0
}

#[cfg(not(windows))]
pub fn try_disable_windows_delayed_ack(_stream: &TcpStream) -> bool {
    false
}

/// Disables Windows TCP Delayed ACK (`SIO_TCP_SET_ACK_FREQUENCY = 1`) on `stream`.
pub fn disable_windows_delayed_ack(stream: &TcpStream) {
    let _ = try_disable_windows_delayed_ack(stream);
}

/// Applies pre-connect `TCP_NODELAY` and send/recv window buffer sizing on `TcpSocket` BEFORE
/// `connect()` so TCP SYN window scaling negotiates full 2–8 MiB windows immediately.
pub fn configure_ofrp_pre_connect_socket(sock: &TcpSocket, profile: LanLinkProfile) {
    let buf = profile.socket_buf_bytes();
    let _ = sock.set_nodelay(true);
    let _ = sock.set_send_buffer_size(buf);
    let _ = sock.set_recv_buffer_size(buf);
}

/// Configures an established `OFRP` TCP stream for minimal LAN RTT using `profile` and returns
/// a verified [`SocketTuningReport`].
pub fn configure_ofrp_socket_with_profile(
    stream: &TcpStream,
    profile: LanLinkProfile,
) -> io::Result<SocketTuningReport> {
    stream.set_nodelay(true)?;
    let nodelay = stream.nodelay().unwrap_or(false);
    let ack_applied = try_disable_windows_delayed_ack(stream);
    let target_buf = profile.socket_buf_bytes() as usize;
    let sock_ref = socket2::SockRef::from(stream);
    let _ = sock_ref.set_send_buffer_size(target_buf);
    let _ = sock_ref.set_recv_buffer_size(target_buf);
    let ka = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(30))
        .with_interval(Duration::from_secs(10));
    let _ = sock_ref.set_tcp_keepalive(&ka);
    let send_buf_bytes = sock_ref.send_buffer_size().unwrap_or(target_buf);
    let recv_buf_bytes = sock_ref.recv_buffer_size().unwrap_or(target_buf);
    Ok(SocketTuningReport {
        link_profile: profile,
        nodelay,
        windows_ack_frequency_applied: ack_applied,
        send_buf_bytes,
        recv_buf_bytes,
    })
}

/// Configures an `OFRP` TCP stream for minimal LAN RTT: `TCP_NODELAY`, Windows Delayed-ACK
/// disabled (`SIO_TCP_SET_ACK_FREQUENCY = 1`), 4 MiB socket buffers, and 30s keepalive.
pub fn configure_ofrp_socket(stream: &TcpStream) -> io::Result<()> {
    let _ = configure_ofrp_socket_with_profile(stream, LanLinkProfile::EthernetDirect)?;
    Ok(())
}

// ============================================================================
// Pure-Rust + Hardware-Accelerated (F16C / AVX2 / L1-LUT) Wire Codecs
// ============================================================================

/// Round-to-nearest-even IEEE-754 `f32 -> f16` bits (exact bit-for-bit parity with x86 F16C).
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
    if unbiased < -25 {
        return sign; // underflow to signed zero
    }
    if unbiased < -14 {
        // Subnormal f16 (including tie-to-even boundary at unbiased == -25)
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

/// Compile-time 1 KiB L1-resident lookup table decoding every FP8 E4M3FN byte to exact `f32`.
const FP8_E4M3_DECODE_LUT: [f32; 256] = {
    let mut lut = [0.0_f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let byte = i as u8;
        let sign_bit = ((byte & 0x80) as u32) << 24;
        let exp = (byte >> 3) & 0x0f;
        let mant = byte & 0x07;
        lut[i] = if exp == 0x0f && mant == 0x07 {
            f32::NAN
        } else if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign_bit)
            } else {
                let mut m = mant as u32;
                let mut e = 127 - 6;
                while (m & 0x08) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                f32::from_bits(sign_bit | (e << 23) | ((m & 0x07) << 20))
            }
        } else {
            let f32_exp = (exp as u32) + (127 - 7);
            let f32_mant = (mant as u32) << 20;
            f32::from_bits(sign_bit | (f32_exp << 23) | f32_mant)
        };
        i += 1;
    }
    lut
};

/// Converts `f32` to FP8 E4M3FN (`S=1, E=4, M=3, bias=7`, max finite `448.0`) using
/// branch-minimal integer bit operations.
#[inline]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    let bits = val.to_bits();
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits > 0x7f80_0000 {
        return 0x7f; // NaN
    }
    let sign = ((bits >> 24) & 0x80) as u8;
    // 448.0_f32.to_bits() == 0x43e0_0000 (saturates >= 448.0 and +/-Inf to max finite E4M3FN)
    if abs_bits >= 0x43e0_0000 {
        return sign | 0x7e;
    }
    // (1.0 / 512.0)_f32.to_bits() == 0x3b00_0000
    if abs_bits < 0x3b00_0000 {
        return sign;
    }
    // (1.0 / 64.0)_f32.to_bits() == 0x3c80_0000 (subnormal E4M3 boundary: exp < -6)
    if abs_bits < 0x3c80_0000 {
        let scaled = (f32::from_bits(abs_bits) * 512.0).round() as u8;
        return sign | scaled.min(7);
    }
    let e4 = ((abs_bits >> 23) - 120) as u8;
    let mant = abs_bits & 0x007f_ffff;
    let m3 = (mant >> 20) as u8;
    let rem = mant & 0x000f_ffff;
    let round = u8::from(rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0));
    let raw = ((e4 << 3) | m3).wrapping_add(round);
    sign | raw.min(0x7e)
}

/// Converts FP8 E4M3FN byte to exact `f32` via L1-resident compile-time LUT.
#[inline]
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    FP8_E4M3_DECODE_LUT[byte as usize]
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx,f16c")]
unsafe fn encode_fp16_f16c(src: &[f32], dst: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m128i, _mm256_cvtps_ph, _mm256_loadu_ps, _mm_storeu_si128, _MM_FROUND_TO_NEAREST_INT,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m128i, _mm256_cvtps_ph, _mm256_loadu_ps, _mm_storeu_si128, _MM_FROUND_TO_NEAREST_INT,
    };

    const ROUND_RNE: i32 = _MM_FROUND_TO_NEAREST_INT;
    let n = src.len();
    let mut i = 0usize;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    while i + 16 <= n {
        let v0 = _mm256_loadu_ps(src_ptr.add(i));
        let v1 = _mm256_loadu_ps(src_ptr.add(i + 8));
        let h0 = _mm256_cvtps_ph::<ROUND_RNE>(v0);
        let h1 = _mm256_cvtps_ph::<ROUND_RNE>(v1);
        _mm_storeu_si128(dst_ptr.add(i * 2).cast::<__m128i>(), h0);
        _mm_storeu_si128(dst_ptr.add((i + 8) * 2).cast::<__m128i>(), h1);
        i += 16;
    }
    while i + 8 <= n {
        let v = _mm256_loadu_ps(src_ptr.add(i));
        let h = _mm256_cvtps_ph::<ROUND_RNE>(v);
        _mm_storeu_si128(dst_ptr.add(i * 2).cast::<__m128i>(), h);
        i += 8;
    }
    while i < n {
        let b = f32_to_f16_bits(*src_ptr.add(i)).to_le_bytes();
        *dst_ptr.add(i * 2) = b[0];
        *dst_ptr.add(i * 2 + 1) = b[1];
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx,f16c")]
unsafe fn decode_fp16_f16c(src: &[u8], dst: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{__m128i, _mm256_cvtph_ps, _mm256_storeu_ps, _mm_loadu_si128};
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{__m128i, _mm256_cvtph_ps, _mm256_storeu_ps, _mm_loadu_si128};

    let n = dst.len();
    let mut i = 0usize;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    while i + 16 <= n {
        let h0 = _mm_loadu_si128(src_ptr.add(i * 2).cast::<__m128i>());
        let h1 = _mm_loadu_si128(src_ptr.add((i + 8) * 2).cast::<__m128i>());
        let v0 = _mm256_cvtph_ps(h0);
        let v1 = _mm256_cvtph_ps(h1);
        _mm256_storeu_ps(dst_ptr.add(i), v0);
        _mm256_storeu_ps(dst_ptr.add(i + 8), v1);
        i += 16;
    }
    while i + 8 <= n {
        let h = _mm_loadu_si128(src_ptr.add(i * 2).cast::<__m128i>());
        let v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst_ptr.add(i), v);
        i += 8;
    }
    while i < n {
        let lo = *src_ptr.add(i * 2);
        let hi = *src_ptr.add(i * 2 + 1);
        *dst_ptr.add(i) = f16_bits_to_f32(u16::from_le_bytes([lo, hi]));
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn encode_bf16_avx2(src: &[f32], dst: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_blendv_epi8,
        _mm256_castsi256_si128, _mm256_cmpgt_epi32, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_or_si256, _mm256_packus_epi32, _mm256_permute4x64_epi64, _mm256_set1_epi32,
        _mm256_srli_epi32, _mm256_storeu_si256, _mm_packus_epi32, _mm_storeu_si128,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_blendv_epi8,
        _mm256_castsi256_si128, _mm256_cmpgt_epi32, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_or_si256, _mm256_packus_epi32, _mm256_permute4x64_epi64, _mm256_set1_epi32,
        _mm256_srli_epi32, _mm256_storeu_si256, _mm_packus_epi32, _mm_storeu_si128,
    };

    let abs_mask = _mm256_set1_epi32(0x7fff_ffff_u32 as i32);
    let inf_bits = _mm256_set1_epi32(0x7f80_0000_u32 as i32);
    let round_base = _mm256_set1_epi32(0x7fff);
    let ones = _mm256_set1_epi32(1);
    let qnan_bit = _mm256_set1_epi32(0x0040);

    let convert8 = |bits: __m256i| -> __m256i {
        let is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, abs_mask), inf_bits);
        let shifted = _mm256_srli_epi32(bits, 16);
        let lsb = _mm256_and_si256(shifted, ones);
        let bias = _mm256_add_epi32(round_base, lsb);
        let rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
        let qnan = _mm256_or_si256(shifted, qnan_bit);
        _mm256_blendv_epi8(rounded, qnan, is_nan)
    };

    let n = src.len();
    let mut i = 0usize;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    while i + 16 <= n {
        let b0 = _mm256_loadu_si256(src_ptr.add(i).cast::<__m256i>());
        let b1 = _mm256_loadu_si256(src_ptr.add(i + 8).cast::<__m256i>());
        let bf0 = convert8(b0);
        let bf1 = convert8(b1);
        let packed = _mm256_packus_epi32(bf0, bf1);
        let ordered = _mm256_permute4x64_epi64::<0xD8>(packed);
        _mm256_storeu_si256(dst_ptr.add(i * 2).cast::<__m256i>(), ordered);
        i += 16;
    }
    while i + 8 <= n {
        let b0 = _mm256_loadu_si256(src_ptr.add(i).cast::<__m256i>());
        let bf0 = convert8(b0);
        let lo = _mm256_castsi256_si128(bf0);
        let hi = _mm256_extracti128_si256::<1>(bf0);
        let packed = _mm_packus_epi32(lo, hi);
        _mm_storeu_si128(dst_ptr.add(i * 2).cast::<__m128i>(), packed);
        i += 8;
    }
    while i < n {
        let b = f32_to_bf16_bits(*src_ptr.add(i)).to_le_bytes();
        *dst_ptr.add(i * 2) = b[0];
        *dst_ptr.add(i * 2 + 1) = b[1];
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn decode_bf16_avx2(src: &[u8], dst: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m128i, __m256i, _mm256_cvtepu16_epi32, _mm256_slli_epi32, _mm256_storeu_si256,
        _mm_loadu_si128,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_cvtepu16_epi32, _mm256_slli_epi32, _mm256_storeu_si256,
        _mm_loadu_si128,
    };

    let n = dst.len();
    let mut i = 0usize;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    while i + 16 <= n {
        let h0 = _mm_loadu_si128(src_ptr.add(i * 2).cast::<__m128i>());
        let h1 = _mm_loadu_si128(src_ptr.add((i + 8) * 2).cast::<__m128i>());
        let v0 = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h0));
        let v1 = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h1));
        _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), v0);
        _mm256_storeu_si256(dst_ptr.add(i + 8).cast::<__m256i>(), v1);
        i += 16;
    }
    while i + 8 <= n {
        let h = _mm_loadu_si128(src_ptr.add(i * 2).cast::<__m128i>());
        let v = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h));
        _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), v);
        i += 8;
    }
    while i < n {
        let lo = *src_ptr.add(i * 2);
        let hi = *src_ptr.add(i * 2 + 1);
        *dst_ptr.add(i) = bf16_bits_to_f32(u16::from_le_bytes([lo, hi]));
        i += 1;
    }
}

/// Zero-copy encodes an `f32` activation slice directly into a caller-provided pre-sized `dst`
/// byte slice (e.g. inside an [`AlignedFrameBuffer`] payload region).
pub fn encode_activations_into(
    src: &[f32],
    dtype: WireDtype,
    dst: &mut [u8],
) -> Result<(), ProtocolError> {
    let expected_bytes = src
        .len()
        .checked_mul(dtype.elem_bytes())
        .ok_or_else(|| ProtocolError::InvalidPayload("encode byte length overflow".into()))?;
    if dst.len() != expected_bytes {
        return Err(ProtocolError::InvalidPayload(format!(
            "encode_activations_into dst len {} != expected {} ({} elems x {:?})",
            dst.len(),
            expected_bytes,
            src.len(),
            dtype
        )));
    }
    if src.is_empty() {
        return Ok(());
    }
    match dtype {
        WireDtype::Fp16 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                // SAFETY: AVX + F16C runtime-checked; `dst.len() == src.len() * 2`.
                unsafe { encode_fp16_f16c(src, dst) };
                return Ok(());
            }
            for (&v, out) in src.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
                *out = f32_to_f16_bits(v).to_le_bytes();
            }
        }
        WireDtype::Bf16 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 runtime-checked; `dst.len() == src.len() * 2`.
                unsafe { encode_bf16_avx2(src, dst) };
                return Ok(());
            }
            for (&v, out) in src.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
                *out = f32_to_bf16_bits(v).to_le_bytes();
            }
        }
        WireDtype::Fp8E4M3 => {
            let mut i = 0usize;
            let n = src.len();
            while i + 4 <= n {
                dst[i] = f32_to_fp8_e4m3(src[i]);
                dst[i + 1] = f32_to_fp8_e4m3(src[i + 1]);
                dst[i + 2] = f32_to_fp8_e4m3(src[i + 2]);
                dst[i + 3] = f32_to_fp8_e4m3(src[i + 3]);
                i += 4;
            }
            while i < n {
                dst[i] = f32_to_fp8_e4m3(src[i]);
                i += 1;
            }
        }
        WireDtype::F32 => {
            #[cfg(target_endian = "little")]
            {
                // SAFETY: `src` is initialized `&[f32]`, `dst` is uniquely borrowed `&mut [u8]`
                // of exact length `src.len() * 4`; byte copy has alignment 1 (zero UB).
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr().cast::<u8>(),
                        dst.as_mut_ptr(),
                        expected_bytes,
                    );
                }
            }
            #[cfg(not(target_endian = "little"))]
            {
                for (&v, out) in src.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
                    *out = v.to_le_bytes();
                }
            }
        }
    }
    Ok(())
}

/// Zero-copy decodes raw wire activation bytes directly into a caller-provided pre-sized `dst`
/// `f32` slice.
pub fn decode_activations_into(
    src: &[u8],
    dtype: WireDtype,
    dst: &mut [f32],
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
    if dst.len() != count {
        return Err(ProtocolError::InvalidPayload(format!(
            "decode_activations_into dst len {} != expected {} ({} wire bytes, {:?})",
            dst.len(),
            count,
            src.len(),
            dtype
        )));
    }
    if count == 0 {
        return Ok(());
    }
    match dtype {
        WireDtype::Fp16 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                // SAFETY: AVX + F16C runtime-checked; `src.len() == dst.len() * 2`.
                unsafe { decode_fp16_f16c(src, dst) };
                return Ok(());
            }
            for (&chunk, out) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *out = f16_bits_to_f32(u16::from_le_bytes(chunk));
            }
        }
        WireDtype::Bf16 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 runtime-checked; `src.len() == dst.len() * 2`.
                unsafe { decode_bf16_avx2(src, dst) };
                return Ok(());
            }
            for (&chunk, out) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *out = bf16_bits_to_f32(u16::from_le_bytes(chunk));
            }
        }
        WireDtype::Fp8E4M3 => {
            let mut i = 0usize;
            while i + 4 <= count {
                dst[i] = FP8_E4M3_DECODE_LUT[src[i] as usize];
                dst[i + 1] = FP8_E4M3_DECODE_LUT[src[i + 1] as usize];
                dst[i + 2] = FP8_E4M3_DECODE_LUT[src[i + 2] as usize];
                dst[i + 3] = FP8_E4M3_DECODE_LUT[src[i + 3] as usize];
                i += 4;
            }
            while i < count {
                dst[i] = FP8_E4M3_DECODE_LUT[src[i] as usize];
                i += 1;
            }
        }
        WireDtype::F32 => {
            #[cfg(target_endian = "little")]
            {
                // SAFETY: `src` is valid `&[u8]` of exact length `dst.len() * 4` and non-overlapping
                // with `dst`; `copy_nonoverlapping` operates at byte alignment (safe for unaligned `src`).
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        dst.as_mut_ptr().cast::<u8>(),
                        src.len(),
                    );
                }
            }
            #[cfg(not(target_endian = "little"))]
            {
                for (&chunk, out) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                    *out = f32::from_le_bytes(chunk);
                }
            }
        }
    }
    Ok(())
}

/// Encodes an `f32` activation slice into `dst` (reusing allocation, accelerated via F16C/AVX2/LUT).
pub fn encode_activations(src: &[f32], dtype: WireDtype, dst: &mut Vec<u8>) {
    let needed = src.len() * dtype.elem_bytes();
    dst.resize(needed, 0);
    let _ = encode_activations_into(src, dtype, dst);
}

/// Decodes raw wire activation bytes into `dst` (reusing allocation, accelerated via F16C/AVX2/LUT).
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
    dst.resize(count, 0.0);
    decode_activations_into(src, dtype, dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;
    use std::time::Instant;

    #[test]
    fn dropped_link_and_reconnectable_io_kinds() {
        for kind in [
            io::ErrorKind::ConnectionReset,
            io::ErrorKind::ConnectionAborted,
            io::ErrorKind::BrokenPipe,
            io::ErrorKind::UnexpectedEof,
            io::ErrorKind::TimedOut,
            io::ErrorKind::NotConnected,
            io::ErrorKind::WriteZero,
        ] {
            let e = io::Error::new(kind, "dropped");
            assert!(io_error_is_dropped_link(&e), "{kind:?} must be a dropped link");
            assert!(io_error_is_reconnectable(&e), "{kind:?} must be reconnectable");
            assert!(ProtocolError::Io(e).is_reconnectable());
        }
        for kind in [
            io::ErrorKind::ConnectionRefused,
            io::ErrorKind::NetworkUnreachable,
            io::ErrorKind::HostUnreachable,
        ] {
            let e = io::Error::new(kind, "connect");
            assert!(
                !io_error_is_dropped_link(&e),
                "{kind:?} is connect-time, not a mid-session drop"
            );
            assert!(io_error_is_reconnectable(&e), "{kind:?} must be reconnectable");
        }
        let netname = io::Error::from_raw_os_error(64);
        assert!(io_error_is_dropped_link(&netname));
        assert!(io_error_is_reconnectable(&netname));
        assert!(!ProtocolError::StaleEpoch {
            got: 1,
            expected_min: 2
        }
        .is_reconnectable());
        assert!(ProtocolError::Timeout {
            op: "read_frame",
            timeout_ms: 15
        }
        .is_reconnectable());
    }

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
        assert_eq!(decoded.validate_forward_payload_len().unwrap(), 16384);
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
    fn header_rejects_bad_version_unknown_op_unknown_dtype_and_stale_epoch() {
        let mut raw = RpcStageFrameHeader::new(OpKind::LoadPlan, 10).encode();
        raw[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert!(matches!(
            RpcStageFrameHeader::decode(&raw),
            Err(ProtocolError::UnsupportedVersion(99))
        ));

        let mut raw_op = RpcStageFrameHeader::new(OpKind::LoadPlan, 10).encode();
        raw_op[6..8].copy_from_slice(&0x1234u16.to_le_bytes());
        assert!(matches!(
            RpcStageFrameHeader::decode(&raw_op),
            Err(ProtocolError::UnknownOpKind(0x1234))
        ));

        let mut raw_dt = RpcStageFrameHeader::new(OpKind::ForwardStage, 10).encode();
        raw_dt[28] = 99;
        assert!(matches!(
            RpcStageFrameHeader::decode(&raw_dt),
            Err(ProtocolError::UnknownWireDtype(99))
        ));

        let h = RpcStageFrameHeader::new(OpKind::KvRollback, 4);
        assert!(matches!(
            h.check_epoch(5),
            Err(ProtocolError::StaleEpoch {
                got: 4,
                expected_min: 5
            })
        ));
        assert!(h.check_epoch(4).is_ok());
    }

    #[test]
    fn header_encode_decode_slice_and_frame_envelope_zero_copy() {
        let mut buf = AlignedFrameBuffer::with_capacity_pinned(OFRP_DEFAULT_FRAME_CAPACITY);
        assert!(buf.is_aligned_64());
        assert!(buf.is_page_aligned());

        let mut h = RpcStageFrameHeader::new(OpKind::ForwardStage, 77);
        h.stage_id = 1;
        h.seq_id = 7;
        h.start_pos = 128;
        h.batch_tokens = 2;
        h.hidden_dim = 8;
        h.wire_dtype = WireDtype::Fp16;
        h.flags = flags::CAPTURE_SSM_CKPT;

        let input: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.25).collect();
        let frame = buf
            .encode_forward_stage_f32(&h, &input)
            .expect("encode contiguous frame");
        assert_eq!(frame.len(), OFRP_HEADER_BYTES + 32);

        let env = FrameEnvelope::parse(frame).expect("zero-copy parse");
        assert_eq!(env.header.cluster_epoch, 77);
        assert_eq!(env.header.payload_bytes, 32);
        assert_eq!(env.payload.len(), 32);
        assert_eq!(env.wire_bytes(), OFRP_HEADER_BYTES + 32);

        let mut decoded = [0.0_f32; 16];
        decode_activations_into(env.payload, env.header.wire_dtype, &mut decoded)
            .expect("decode into slice");
        assert_eq!(decoded.as_slice(), input.as_slice());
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

    #[test]
    fn fp16_codec_matches_scalar_all_65536_decode_and_edge_encodes() {
        // Exhaustive all-65,536 u16 bit patterns decode parity between F16C/SIMD and scalar.
        let mut wire = Vec::with_capacity(65536 * 2);
        for bits in 0u16..=u16::MAX {
            wire.extend_from_slice(&bits.to_le_bytes());
        }
        let mut simd_decoded = Vec::new();
        decode_activations(&wire, WireDtype::Fp16, &mut simd_decoded).expect("decode all 65536");
        assert_eq!(simd_decoded.len(), 65536);
        for bits in 0u16..=u16::MAX {
            let scalar = f16_bits_to_f32(bits);
            let got = simd_decoded[bits as usize];
            if scalar.is_nan() {
                assert!(got.is_nan(), "bits={bits:#06x} expected NaN got {got}");
            } else {
                assert_eq!(
                    scalar.to_bits(),
                    got.to_bits(),
                    "f16 decode mismatch at bits={bits:#06x}: scalar={scalar} got={got}"
                );
            }
        }

        // Edge-case encode parity (normals, subnormals, RNE ties, -0.0, +/-Inf, overflow, odd tail).
        let mut edge_vals: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            65504.0,
            -65504.0,
            65520.0, // overflows f16 to +Inf
            -65520.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            2.0_f32.powi(-14),        // smallest normal f16
            2.0_f32.powi(-15),        // largest subnormal f16
            2.0_f32.powi(-24),        // smallest subnormal f16
            2.0_f32.powi(-25),        // exact tie -> rounds to 0
            1.5 * 2.0_f32.powi(-25),  // rounds up to 0x0001
            2.0_f32.powi(-26),        // underflows to 0
            -1.5 * 2.0_f32.powi(-25), // negative subnormal round up
            1.0 + 2.0_f32.powi(-11),  // exact RNE tie (even -> round down)
            1.0 + 3.0 * 2.0_f32.powi(-11), // exact RNE tie (odd -> round up)
        ];
        // Add 37 extra non-power-of-two values to test 16-wide, 8-wide, and scalar tail paths.
        for k in -18..=18 {
            edge_vals.push((k as f32) * 0.371_25 + 0.001_953_125);
        }
        let mut encoded = Vec::new();
        encode_activations(&edge_vals, WireDtype::Fp16, &mut encoded);
        for (idx, (&val, &chunk)) in edge_vals
            .iter()
            .zip(encoded.as_chunks::<2>().0.iter())
            .enumerate()
        {
            let got_bits = u16::from_le_bytes(chunk);
            let exp_bits = f32_to_f16_bits(val);
            if val.is_nan() {
                assert!(
                    f16_bits_to_f32(got_bits).is_nan(),
                    "idx={idx} expected NaN f16 bits, got {got_bits:#06x}"
                );
            } else {
                assert_eq!(
                    got_bits, exp_bits,
                    "f16 encode mismatch idx={idx} val={val} ({:#010x}): got={got_bits:#06x} exp={exp_bits:#06x}",
                    val.to_bits()
                );
            }
        }
    }

    #[test]
    fn bf16_codec_matches_scalar_exact_bit_for_bit() {
        let mut vals = vec![
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x3f80_8000), // exact RNE tie (even -> 0x3f80)
            f32::from_bits(0x3f81_8000), // exact RNE tie (odd -> 0x3f82)
            f32::from_bits(0x3f80_8001), // above tie -> 0x3f81
            f32::from_bits(0xbf81_8000), // negative tie (odd -> 0xbf82)
            f32::from_bits(0x7fc0_0001), // qNaN
            f32::from_bits(0x7f80_0001), // sNaN -> qNaN
        ];
        for i in 0..73 {
            vals.push(((i as f32) - 36.5) * 1.337_123);
        }

        let mut encoded = Vec::new();
        encode_activations(&vals, WireDtype::Bf16, &mut encoded);
        for (idx, (&val, &chunk)) in vals
            .iter()
            .zip(encoded.as_chunks::<2>().0.iter())
            .enumerate()
        {
            let got = u16::from_le_bytes(chunk);
            let exp = f32_to_bf16_bits(val);
            assert_eq!(
                got, exp,
                "bf16 encode mismatch idx={idx} val={val} ({:#010x}): got={got:#06x} exp={exp:#06x}",
                val.to_bits()
            );
        }

        let mut decoded = Vec::new();
        decode_activations(&encoded, WireDtype::Bf16, &mut decoded).expect("decode bf16");
        for (idx, (&chunk, &got)) in encoded
            .as_chunks::<2>()
            .0
            .iter()
            .zip(decoded.iter())
            .enumerate()
        {
            let exp = bf16_bits_to_f32(u16::from_le_bytes(chunk));
            if exp.is_nan() {
                assert!(got.is_nan(), "bf16 decode idx={idx} expected NaN");
            } else {
                assert_eq!(got.to_bits(), exp.to_bits(), "bf16 decode mismatch idx={idx}");
            }
        }
    }

    #[test]
    fn fp8_e4m3_lut_matches_reference_all_256_values() {
        fn ref_fp8_to_f32(byte: u8) -> f32 {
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

        for b in 0u8..=u8::MAX {
            let lut_val = fp8_e4m3_to_f32(b);
            let ref_val = ref_fp8_to_f32(b);
            if ref_val.is_nan() {
                assert!(lut_val.is_nan(), "byte={b:#04x} expected NaN");
            } else {
                assert_eq!(
                    lut_val.to_bits(),
                    ref_val.to_bits(),
                    "FP8 LUT mismatch at byte={b:#04x}: lut={lut_val} ref={ref_val}"
                );
                // Re-encoding every representable finite E4M3 value must round-trip exactly.
                let reencoded = f32_to_fp8_e4m3(lut_val);
                assert_eq!(
                    reencoded, b,
                    "FP8 roundtrip mismatch byte={b:#04x} val={lut_val} -> {reencoded:#04x}"
                );
            }
        }
    }

    #[test]
    fn aligned_frame_buffer_alignment_growth_and_zero_steady_state_reallocs() {
        let mut buf = AlignedFrameBuffer::with_capacity_pinned(OFRP_DEFAULT_FRAME_CAPACITY);
        assert!(buf.is_aligned_64());
        assert!(buf.is_page_aligned());
        assert_eq!(buf.capacity(), OFRP_DEFAULT_FRAME_CAPACITY);
        assert_eq!(buf.alloc_count(), 1);

        let mut hdr = RpcStageFrameHeader::new(OpKind::ForwardStage, 9);
        hdr.batch_tokens = 4;
        hdr.hidden_dim = 2048;
        hdr.wire_dtype = WireDtype::Fp16;
        let input = vec![1.25_f32; 4 * 2048];

        for _ in 0..512 {
            let bytes = buf
                .encode_forward_stage_f32(&hdr, &input)
                .expect("steady-state encode");
            assert_eq!(bytes.len(), OFRP_HEADER_BYTES + 4 * 2048 * 2);
        }
        assert_eq!(
            buf.alloc_count(),
            1,
            "steady-state frames within capacity must perform ZERO heap allocations"
        );

        // Growth must preserve existing bytes and maintain 4 KiB / 64 B alignment.
        let big_len = OFRP_DEFAULT_FRAME_CAPACITY + 8192;
        buf.reserve(big_len);
        assert!(buf.capacity() >= big_len);
        assert!(buf.is_aligned_64());
        assert!(buf.is_page_aligned());
        assert_eq!(buf.alloc_count(), 2);
        let env = FrameEnvelope::parse(buf.as_slice()).expect("preserved frame after grow");
        assert_eq!(env.header.cluster_epoch, 9);

        // Pool reuses buffers without re-allocating.
        let pool = FrameBufferPool::new(OFRP_DEFAULT_FRAME_CAPACITY, true, 4);
        let b1 = pool.acquire(4096);
        let a1 = b1.alloc_count();
        pool.release(b1);
        assert_eq!(pool.pooled_count(), 1);
        let b2 = pool.acquire(4096);
        assert_eq!(b2.alloc_count(), a1);
    }

    #[test]
    fn measure_zero_copy_ofrp_framing_overhead_us() {
        // Measure Qwen4-35B-A3B realistic decode (m=1, h=2048) and speculative (m=4, h=2048)
        // zero-copy framing across Fp16, Bf16, Fp8E4M3, and F32.
        const HIDDEN: u16 = 2048;
        const ITERS: usize = 2000;

        let mut frame_buf = AlignedFrameBuffer::with_capacity_pinned(OFRP_DEFAULT_FRAME_CAPACITY);

        for batch in [1u16, 4u16] {
            let input: Vec<f32> = (0..(batch as usize * HIDDEN as usize))
                .map(|i| ((i % 97) as f32 - 48.0) * 0.0625)
                .collect();
            let mut out = vec![0.0_f32; input.len()];

            for dt in [
                WireDtype::Fp16,
                WireDtype::Bf16,
                WireDtype::Fp8E4M3,
                WireDtype::F32,
            ] {
                let mut hdr = RpcStageFrameHeader::new(OpKind::ForwardStage, 42);
                hdr.stage_id = 1;
                hdr.seq_id = 1;
                hdr.batch_tokens = batch;
                hdr.hidden_dim = HIDDEN;
                hdr.wire_dtype = dt;

                // Warmup
                for _ in 0..64 {
                    let raw = frame_buf.encode_forward_stage_f32(&hdr, &input).unwrap();
                    let env = FrameEnvelope::parse(raw).unwrap();
                    decode_activations_into(env.payload, env.header.wire_dtype, &mut out).unwrap();
                }
                let allocs_before = frame_buf.alloc_count();

                let t0 = Instant::now();
                for step in 0..ITERS {
                    hdr.start_pos = step as u32;
                    let raw = frame_buf.encode_forward_stage_f32(&hdr, &input).unwrap();
                    let env = FrameEnvelope::parse(raw).unwrap();
                    decode_activations_into(env.payload, env.header.wire_dtype, &mut out).unwrap();
                }
                let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
                let avg_us = elapsed_us / (ITERS as f64);
                assert_eq!(frame_buf.alloc_count(), allocs_before);
                eprintln!(
                    "[OFRP framing bench] m={batch} hidden={HIDDEN} dtype={dt:?}: {avg_us:.3} us/frame (encode+hdr+decode, aligned_64={}, page_aligned={}, pinned={})",
                    frame_buf.is_aligned_64(),
                    frame_buf.is_page_aligned(),
                    frame_buf.is_pinned(),
                );
                // Enforce strict < 10 us framing budget on m=1 decode (and Fp16/Bf16/F32 on m=4) in release.
                if !cfg!(debug_assertions) && (batch == 1 || dt != WireDtype::Fp8E4M3) {
                    assert!(
                        avg_us < OFRP_FRAMING_OVERHEAD_BUDGET_US as f64,
                        "OFRP framing overhead {avg_us:.3} us exceeded < {OFRP_FRAMING_OVERHEAD_BUDGET_US} us budget for m={batch} {dt:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn ofrp_v2_backward_compat_v1_decode_new_ops_and_wire_codecs() {
        // 1. OFRP v2 default version & backward-compatible v1 decode
        assert_eq!(OFRP_PROTOCOL_VER, 2);
        let mut h_v1 = RpcStageFrameHeader::new(OpKind::Ping, 42);
        h_v1.protocol_ver = OFRP_PROTOCOL_VER_V1;
        let bytes_v1 = h_v1.encode();
        let decoded_v1 = RpcStageFrameHeader::decode(&bytes_v1).expect("v1 header must decode");
        assert_eq!(decoded_v1.protocol_ver, 1);
        assert_eq!(decoded_v1.op_kind, OpKind::Ping);

        // Unsupported version 99 must fail
        let mut h_bad = h_v1;
        h_bad.protocol_ver = 99;
        assert!(matches!(
            RpcStageFrameHeader::decode(&h_bad.encode()),
            Err(ProtocolError::UnsupportedVersion(99))
        ));

        // 2. OpKind::NegotiateCaps = 6, OpKind::Heartbeat = 7
        assert_eq!(OpKind::from_u16(6).unwrap(), OpKind::NegotiateCaps);
        assert_eq!(OpKind::from_u16(7).unwrap(), OpKind::Heartbeat);

        // 3. OfrpWireCodec default is strict-lossless F32Exact (L_inf == 0.0)
        assert_eq!(OfrpWireCodec::default(), OfrpWireCodec::F32Exact);
        assert_eq!(OfrpWireCodec::default_for_decode(), OfrpWireCodec::F32Exact);

        let input: Vec<f32> = vec![-1200.0, -3.25, 0.0, 0.5, 42.125, 800.0, -0.001, 1500.0];
        let mut buf = vec![0u8; 64];
        let n = OfrpWireCodec::F32Exact
            .encode_into(&input, 2, 4, &mut buf)
            .unwrap();
        let mut out_f32 = vec![0.0f32; 8];
        OfrpWireCodec::F32Exact
            .decode_into(&buf[..n], 2, 4, &mut out_f32)
            .unwrap();
        assert_eq!(out_f32, input);

        // 4. ScaledFp8E4M3 preserves large dynamic range (> 448.0) via per-row FP32 absmax scales
        let n_fp8 = OfrpWireCodec::ScaledFp8E4M3
            .encode_into(&input, 2, 4, &mut buf)
            .unwrap();
        assert_eq!(n_fp8, 2 * 4 + 8);
        let mut out_fp8 = Vec::new();
        OfrpWireCodec::ScaledFp8E4M3
            .decode_vec(&buf[..n_fp8], 2, 4, &mut out_fp8)
            .unwrap();
        assert_eq!(out_fp8.len(), 8);
        // Row 0 peak = -1200.0, Row 1 peak = 1500.0 (unscaled FP8 clips at 448.0!)
        assert!((out_fp8[0] - (-1200.0)).abs() < 40.0);
        assert!((out_fp8[7] - 1500.0).abs() < 60.0);
    }

    #[test]
    fn with_token_ids_flag_contract_mismatch_and_load_plan_digest_roundtrip() {
        assert_eq!(flags::WITH_TOKEN_IDS, 1 << 4);
        assert_eq!(RpcErrorCode::ContractMismatch as u16, 8);
        assert_eq!(RpcErrorCode::from_u16(8), Some(RpcErrorCode::ContractMismatch));
        assert_eq!(RpcErrorCode::from_u16(7), None);
        assert_eq!(RpcErrorCode::ContractMismatch.to_string(), "ContractMismatch(8)");
        assert_eq!(
            RpcErrorCode::ContractMismatch.diagnostic_code(),
            "OFLO_ERR_CONTRACT_MISMATCH"
        );

        let mut hdr = RpcStageFrameHeader::new(OpKind::ForwardStage, 12);
        hdr.batch_tokens = 3;
        hdr.hidden_dim = 4;
        hdr.wire_dtype = WireDtype::F32;
        assert_eq!(hdr.expected_activation_bytes(), 48);
        assert_eq!(hdr.expected_forward_stage_payload_bytes(), 48);

        hdr.flags = flags::WITH_TOKEN_IDS;
        assert!(hdr.has_token_ids());
        assert_eq!(hdr.expected_activation_bytes(), 48);
        assert_eq!(hdr.expected_forward_stage_payload_bytes(), 12 + 48);

        let token_ids = [101u32, 202, 303];
        let acts: Vec<f32> = (0..12).map(|i| (i as f32 - 5.5) * 0.25).collect();
        let mut wire = Vec::new();
        encode_with_token_ids(&hdr, &token_ids, &acts, &mut wire).expect("encode_with_token_ids");
        assert_eq!(wire.len(), 60);
        hdr.payload_bytes = wire.len() as u32;
        assert_eq!(hdr.validate_forward_payload_len().unwrap(), 60);

        let mut dec_tokens = Vec::new();
        let mut dec_acts = Vec::new();
        decode_with_token_ids(&hdr, &wire, &mut dec_tokens, &mut dec_acts)
            .expect("decode_with_token_ids");
        assert_eq!(dec_tokens, token_ids);
        assert_eq!(dec_acts, acts);

        // Zero-copy AlignedFrameBuffer roundtrip with WITH_TOKEN_IDS + SCALED_FP8
        let mut scaled_hdr = RpcStageFrameHeader::new(OpKind::ForwardStage, 13);
        scaled_hdr.batch_tokens = 2;
        scaled_hdr.hidden_dim = 4;
        scaled_hdr.wire_dtype = WireDtype::Fp8E4M3;
        scaled_hdr.flags = flags::SCALED_FP8 | flags::WITH_TOKEN_IDS;
        let mut buf = AlignedFrameBuffer::with_capacity(4096);
        let scaled_acts = vec![-100.0_f32, 0.0, 50.0, 200.0, -500.0, 25.0, 10.0, 1000.0];
        let frame = buf
            .encode_forward_stage_with_token_ids(&scaled_hdr, &[7, 9], &scaled_acts)
            .expect("encode_forward_stage_with_token_ids");
        let env = FrameEnvelope::parse(frame).expect("parse envelope");
        assert!(env.header.has_token_ids());
        assert!(env.header.is_scaled_fp8());
        assert_eq!(env.header.validate_forward_payload_len().unwrap(), 8 + 8 + 8);
        decode_with_token_ids(&env.header, env.payload, &mut dec_tokens, &mut dec_acts)
            .expect("decode scaled with tokens");
        assert_eq!(dec_tokens, vec![7, 9]);
        assert_eq!(dec_acts.len(), 8);

        // LoadPlanRequest / LoadPlanResponse backward-compat serde without contract_digest
        let legacy_req_json = r#"{
            "model_path": "m.gguf",
            "stage_id": 1,
            "layer_start": 0,
            "layer_end": 10,
            "max_context": 4096,
            "wire_dtype": "Fp16",
            "device_hint": "CUDA0",
            "vram_budget_mb": 14000
        }"#;
        let parsed_req: LoadPlanRequest =
            serde_json::from_str(legacy_req_json).expect("legacy LoadPlanRequest");
        assert_eq!(parsed_req.contract_digest, [0u8; 32]);

        let digest = [0x5Au8; 32];
        let resp = LoadPlanResponse {
            stage_id: 1,
            layer_start: 0,
            layer_end: 10,
            hidden_dim: 2048,
            vocab_size: 32000,
            arch_name: "llama".into(),
            device_name: "CUDA0".into(),
            ready: true,
            contract_digest: digest,
        };
        let encoded_resp = serde_json::to_string(&resp).expect("serialize resp");
        let decoded_resp: LoadPlanResponse =
            serde_json::from_str(&encoded_resp).expect("deserialize resp");
        assert_eq!(decoded_resp.contract_digest, digest);
    }
}
