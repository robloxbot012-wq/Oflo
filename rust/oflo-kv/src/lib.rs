//! `oflo-kv`: Unified Paged KV Pool, Lock-Free Radix Prefix Tree, O(1) CoW Gated DeltaNet
//! SSM Snapshot Ring, DeepSeek-V3/V4 Absorbed MLA + CSA2 Indexer Cache, and Dynamic
//! Idle-KV-to-MoE VRAM Rebalancer.
//!
//! Device memory operations flow through [`KvDeviceBackend`] using raw [`DevicePtr`] and
//! [`StreamHandle`] values compatible with `oflo-cuda`'s CUDA Driver API (`CUdeviceptr` /
//! `CUstream`), while [`HostMemoryBackend`] provides a real contiguous host-memory
//! implementation for CPU execution and bit-exact unit testing.

pub mod balancer;
pub mod mla_cache;
pub mod paged_pool;
pub mod radix_cache;
pub mod ssm_snapshot;

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

pub use balancer::{
    RebalanceAction, VramBalanceConfig, VramBalancer, VramBalancerMetrics, VramTelemetrySample,
};
pub use mla_cache::{MlaCache, MlaConfig, MlaDtype, MLA_PAGE_TOKENS};
pub use paged_pool::{
    KvDtype, PageId, PagedKvConfig, PagedKvPool, PagedKvStats, SequenceKvView, KV_PAGE_TOKENS,
};
pub use radix_cache::{
    EvictedRadixEntry, PrefixMatch, RadixNodeHandle, RadixPrefixTree, RadixSsmHit, RadixStats,
};
pub use ssm_snapshot::{
    SsmCheckpointId, SsmLayerSpec, SsmSnapshotRing, SsmSnapshotStats, SsmSlotId, SsmStateDtype,
};

/// Opaque 64-bit device address compatible with CUDA Driver API `CUdeviceptr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct DevicePtr(pub u64);

impl DevicePtr {
    pub const NULL: Self = Self(0);

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn as_raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn byte_add(self, offset: usize) -> Self {
        Self(self.0.wrapping_add(offset as u64))
    }

    #[inline]
    pub const fn offset(self, bytes: usize) -> Self {
        self.byte_add(bytes)
    }
}

/// Opaque stream handle compatible with CUDA Driver API `CUstream` (`*mut c_void as usize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct StreamHandle(pub usize);

impl StreamHandle {
    pub const DEFAULT: Self = Self(0);

    #[inline]
    pub const fn raw(self) -> usize {
        self.0
    }

    #[inline]
    pub fn from_ptr(ptr: *mut std::ffi::c_void) -> Self {
        Self(ptr as usize)
    }

    #[inline]
    pub const fn as_ptr(self) -> *mut std::ffi::c_void {
        self.0 as *mut std::ffi::c_void
    }
}

/// Logical inference sequence/slot identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct SeqId(pub u64);

/// Errors emitted by `oflo-kv` allocators, caches, and snapshot rings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    OutOfPages { requested: usize, available: usize },
    OutOfSsmSlots { capacity: usize },
    InvalidSequence(SeqId),
    SequenceAlreadyExists(SeqId),
    InvalidPage(PageId),
    InvalidLayer { layer: usize, max_layers: usize },
    InvalidPosition { pos: usize, kv_len: usize },
    InvalidRollback { requested: usize, current: usize },
    InvariantViolation(&'static str),
    SsmSnapshotNotFound { seq_id: SeqId, target_kv_len: usize },
    StaleSsmSlot { slot: SsmSlotId },
    InvalidDimension(&'static str),
    BackendError(String),
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfPages {
                requested,
                available,
            } => write!(
                f,
                "KV pool out of pages: requested {requested}, available {available}"
            ),
            Self::OutOfSsmSlots { capacity } => {
                write!(f, "SSM snapshot ring out of slots (capacity {capacity})")
            }
            Self::InvalidSequence(id) => write!(f, "unknown sequence id {}", id.0),
            Self::SequenceAlreadyExists(id) => write!(f, "sequence id {} already exists", id.0),
            Self::InvalidPage(p) => write!(f, "invalid KV page id {}", p.0),
            Self::InvalidLayer { layer, max_layers } => {
                write!(f, "layer {layer} out of range (max {max_layers})")
            }
            Self::InvalidPosition { pos, kv_len } => {
                write!(f, "token position {pos} out of range (kv_len {kv_len})")
            }
            Self::InvalidRollback { requested, current } => {
                write!(
                    f,
                    "cannot rollback to kv_len {requested} > current {current}"
                )
            }
            Self::InvariantViolation(msg) => write!(f, "KV invariant violation: {msg}"),
            Self::SsmSnapshotNotFound {
                seq_id,
                target_kv_len,
            } => write!(
                f,
                "no SSM snapshot for seq {} at kv_len {target_kv_len}",
                seq_id.0
            ),
            Self::StaleSsmSlot { slot } => write!(
                f,
                "stale SSM slot (index {}, gen {})",
                slot.index, slot.generation
            ),
            Self::InvalidDimension(msg) => write!(f, "invalid dimension: {msg}"),
            Self::BackendError(msg) => write!(f, "KV device backend error: {msg}"),
        }
    }
}

impl std::error::Error for KvError {}

/// Device memory operations required by `oflo-kv` pools and CoW snapshot rings.
///
/// Implemented over `oflo-cuda`'s CUDA Driver API (`cuMemAlloc_v2`, `cuMemcpyDtoDAsync_v2`,
/// etc.) in GPU runtimes and by [`HostMemoryBackend`] for CPU / verification tests.
pub trait KvDeviceBackend: Send + Sync {
    fn alloc(&self, bytes: usize) -> Result<DevicePtr, KvError>;
    fn free(&self, ptr: DevicePtr) -> Result<(), KvError>;
    fn copy_d2d_async(
        &self,
        dst: DevicePtr,
        src: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), KvError>;
    fn copy_h2d_async(
        &self,
        dst: DevicePtr,
        src: &[u8],
        stream: StreamHandle,
    ) -> Result<(), KvError>;
    fn copy_d2h_sync(&self, dst: &mut [u8], src: DevicePtr) -> Result<(), KvError>;
    fn memset_zero_async(
        &self,
        dst: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), KvError>;
}

const REGION_SHIFT: u32 = 48;
const OFFSET_MASK: u64 = (1u64 << REGION_SHIFT) - 1;

/// Contiguous host-memory implementation of [`KvDeviceBackend`].
///
/// Encodes `(region_id << 48) | byte_offset` in [`DevicePtr`] so `byte_add` works
/// identically to raw GPU virtual addresses up to 256 TiB per allocation.
pub struct HostMemoryBackend {
    next_region_id: AtomicU64,
    regions: RwLock<HashMap<u16, Vec<u8>>>,
    d2d_copies: AtomicU64,
    d2d_bytes: AtomicU64,
    live_bytes: AtomicU64,
}

impl Default for HostMemoryBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl HostMemoryBackend {
    pub fn new() -> Self {
        Self {
            next_region_id: AtomicU64::new(1),
            regions: RwLock::new(HashMap::new()),
            d2d_copies: AtomicU64::new(0),
            d2d_bytes: AtomicU64::new(0),
            live_bytes: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn d2d_copy_count(&self) -> u64 {
        self.d2d_copies.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn d2d_bytes_copied(&self) -> u64 {
        self.d2d_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn live_allocated_bytes(&self) -> u64 {
        self.live_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    fn decode_ptr(ptr: DevicePtr) -> Result<(u16, usize), KvError> {
        if ptr.is_null() {
            return Err(KvError::BackendError("null DevicePtr".to_string()));
        }
        let region_id = (ptr.0 >> REGION_SHIFT) as u16;
        let offset = (ptr.0 & OFFSET_MASK) as usize;
        if region_id == 0 {
            return Err(KvError::BackendError("invalid region_id 0".to_string()));
        }
        Ok((region_id, offset))
    }
}

impl KvDeviceBackend for HostMemoryBackend {
    fn alloc(&self, bytes: usize) -> Result<DevicePtr, KvError> {
        let id = self.next_region_id.fetch_add(1, Ordering::Relaxed);
        if id == 0 || id > u16::MAX as u64 {
            return Err(KvError::BackendError(
                "HostMemoryBackend region id exhausted".to_string(),
            ));
        }
        let region_id = id as u16;
        let buf = vec![0u8; bytes];
        {
            let mut guard = self
                .regions
                .write()
                .map_err(|_| KvError::BackendError("regions lock poisoned".to_string()))?;
            guard.insert(region_id, buf);
        }
        self.live_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(DevicePtr((region_id as u64) << REGION_SHIFT))
    }

    fn free(&self, ptr: DevicePtr) -> Result<(), KvError> {
        let (region_id, offset) = Self::decode_ptr(ptr)?;
        if offset != 0 {
            return Err(KvError::BackendError(
                "cannot free non-base DevicePtr".to_string(),
            ));
        }
        let removed = {
            let mut guard = self
                .regions
                .write()
                .map_err(|_| KvError::BackendError("regions lock poisoned".to_string()))?;
            guard.remove(&region_id)
        };
        match removed {
            Some(buf) => {
                self.live_bytes
                    .fetch_sub(buf.len() as u64, Ordering::Relaxed);
                Ok(())
            }
            None => Err(KvError::BackendError(format!(
                "double free or unknown region {region_id}"
            ))),
        }
    }

    fn copy_d2d_async(
        &self,
        dst: DevicePtr,
        src: DevicePtr,
        bytes: usize,
        _stream: StreamHandle,
    ) -> Result<(), KvError> {
        if bytes == 0 {
            return Ok(());
        }
        let (dst_id, dst_off) = Self::decode_ptr(dst)?;
        let (src_id, src_off) = Self::decode_ptr(src)?;
        let mut guard = self
            .regions
            .write()
            .map_err(|_| KvError::BackendError("regions lock poisoned".to_string()))?;

        if dst_id == src_id {
            let buf = guard
                .get_mut(&dst_id)
                .ok_or_else(|| KvError::BackendError(format!("unknown region {dst_id}")))?;
            if src_off.checked_add(bytes).is_none_or(|end| end > buf.len())
                || dst_off.checked_add(bytes).is_none_or(|end| end > buf.len())
            {
                return Err(KvError::BackendError(
                    "D2D copy out of bounds in same region".to_string(),
                ));
            }
            buf.copy_within(src_off..src_off + bytes, dst_off);
        } else {
            let src_bytes = {
                let sbuf = guard
                    .get(&src_id)
                    .ok_or_else(|| KvError::BackendError(format!("unknown src region {src_id}")))?;
                if src_off
                    .checked_add(bytes)
                    .is_none_or(|end| end > sbuf.len())
                {
                    return Err(KvError::BackendError("D2D src out of bounds".to_string()));
                }
                sbuf[src_off..src_off + bytes].to_vec()
            };
            let dbuf = guard
                .get_mut(&dst_id)
                .ok_or_else(|| KvError::BackendError(format!("unknown dst region {dst_id}")))?;
            if dst_off
                .checked_add(bytes)
                .is_none_or(|end| end > dbuf.len())
            {
                return Err(KvError::BackendError("D2D dst out of bounds".to_string()));
            }
            dbuf[dst_off..dst_off + bytes].copy_from_slice(&src_bytes);
        }
        self.d2d_copies.fetch_add(1, Ordering::Relaxed);
        self.d2d_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(())
    }

    fn copy_h2d_async(
        &self,
        dst: DevicePtr,
        src: &[u8],
        _stream: StreamHandle,
    ) -> Result<(), KvError> {
        if src.is_empty() {
            return Ok(());
        }
        let (dst_id, dst_off) = Self::decode_ptr(dst)?;
        let mut guard = self
            .regions
            .write()
            .map_err(|_| KvError::BackendError("regions lock poisoned".to_string()))?;
        let dbuf = guard
            .get_mut(&dst_id)
            .ok_or_else(|| KvError::BackendError(format!("unknown dst region {dst_id}")))?;
        let end = dst_off
            .checked_add(src.len())
            .ok_or_else(|| KvError::BackendError("H2D offset overflow".to_string()))?;
        if end > dbuf.len() {
            return Err(KvError::BackendError("H2D dst out of bounds".to_string()));
        }
        dbuf[dst_off..end].copy_from_slice(src);
        Ok(())
    }

    fn copy_d2h_sync(&self, dst: &mut [u8], src: DevicePtr) -> Result<(), KvError> {
        if dst.is_empty() {
            return Ok(());
        }
        let (src_id, src_off) = Self::decode_ptr(src)?;
        let guard = self
            .regions
            .read()
            .map_err(|_| KvError::BackendError("regions lock poisoned".to_string()))?;
        let sbuf = guard
            .get(&src_id)
            .ok_or_else(|| KvError::BackendError(format!("unknown src region {src_id}")))?;
        let end = src_off
            .checked_add(dst.len())
            .ok_or_else(|| KvError::BackendError("D2H offset overflow".to_string()))?;
        if end > sbuf.len() {
            return Err(KvError::BackendError("D2H src out of bounds".to_string()));
        }
        dst.copy_from_slice(&sbuf[src_off..end]);
        Ok(())
    }

    fn memset_zero_async(
        &self,
        dst: DevicePtr,
        bytes: usize,
        _stream: StreamHandle,
    ) -> Result<(), KvError> {
        if bytes == 0 {
            return Ok(());
        }
        let (dst_id, dst_off) = Self::decode_ptr(dst)?;
        let mut guard = self
            .regions
            .write()
            .map_err(|_| KvError::BackendError("regions lock poisoned".to_string()))?;
        let dbuf = guard
            .get_mut(&dst_id)
            .ok_or_else(|| KvError::BackendError(format!("unknown dst region {dst_id}")))?;
        let end = dst_off
            .checked_add(bytes)
            .ok_or_else(|| KvError::BackendError("memset offset overflow".to_string()))?;
        if end > dbuf.len() {
            return Err(KvError::BackendError("memset out of bounds".to_string()));
        }
        dbuf[dst_off..end].fill(0);
        Ok(())
    }
}

/// Align `val` up to a power-of-two `align`.
#[inline]
pub const fn align_up(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

/// IEEE-754 binary16 -> binary32 exact decode.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << shift) & 0x03FF;
            let new_exp = (127 - 14 - shift) << 23;
            sign | new_exp | (norm_mant << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        let new_exp = (exp + (127 - 15)) << 23;
        sign | new_exp | (mant << 13)
    };
    f32::from_bits(out)
}

/// IEEE-754 binary32 -> binary16 round-to-nearest-even encode.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal f16
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let truncated = full_mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let half = 1u32 << (shift - 1);
        let round_up = rem > half || (rem == half && (truncated & 1) != 0);
        return sign | (truncated + u32::from(round_up)) as u16;
    }

    let half_exp = ((unbiased + 15) as u16) << 10;
    let truncated = mant >> 13;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (truncated & 1) != 0);
    let rounded = (half_exp as u32) + truncated + u32::from(round_up);
    if rounded >= 0x7C00 {
        sign | 0x7C00
    } else {
        sign | (rounded as u16)
    }
}

/// BF16 -> binary32 exact decode.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// binary32 -> BF16 round-to-nearest-even encode.
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// OCP FP8 E4M3FN max representable finite value (`1.75 * 2^8 = 448.0`).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Decode OCP FP8 E4M3FN byte to `f32`.
#[inline]
pub fn fp8_e4m3_to_f32(code: u8) -> f32 {
    let sign = if (code & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((code >> 3) & 0x0F) as i32;
    let mant = (code & 0x07) as u32;
    if exp == 0 {
        // Subnormal: mant * 2^-9
        sign * (mant as f32) * (1.0f32 / 512.0f32)
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        // Normal: (1 + mant/8) * 2^(exp - 7)
        let signif = 1.0f32 + (mant as f32) * 0.125f32;
        let scale = f32::from_bits(((exp - 7 + 127) as u32) << 23);
        sign * signif * scale
    }
}

/// Encode `f32` to nearest OCP FP8 E4M3FN byte (clamping finite overflow to +/- 448.0).
#[inline]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign_bit = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let abs = val.abs();
    if abs == 0.0 {
        return sign_bit;
    }
    if abs >= FP8_E4M3_MAX {
        return sign_bit | 0x7E; // +/- 448.0
    }
    if abs < (1.0f32 / 64.0f32) {
        // Subnormal range: steps of 2^-9 = 1/512
        let q = (abs * 512.0f32).round_ties_even() as u32;
        if q == 0 {
            return sign_bit;
        }
        if q >= 8 {
            return sign_bit | 0x08; // smallest normal 2^-6
        }
        return sign_bit | (q as u8);
    }

    let bits = abs.to_bits();
    let f_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f_mant = bits & 0x007F_FFFF;
    let e4 = f_exp + 7; // in [1..=15]

    // Round 23-bit mantissa down to 3 bits (shift 20), ties to even
    let m3 = f_mant >> 20;
    let rem = f_mant & 0x000F_FFFF;
    let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0);
    let mut m_final = m3 + u32::from(round_up);
    let mut e_final = e4;
    if m_final >= 8 {
        m_final = 0;
        e_final += 1;
    }
    if e_final > 15 || (e_final == 15 && m_final >= 7) {
        return sign_bit | 0x7E;
    }
    sign_bit | ((e_final as u8) << 3) | (m_final as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_bf16_fp8_roundtrip_edge_cases() {
        for &v in &[
            0.0f32, -0.0, 1.0, -1.0, 0.5, -3.25, 65504.0, 1.0 / 64.0, 1.0 / 512.0,
        ] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!(
                (back - v).abs() <= 1e-3 * v.abs().max(1.0),
                "f16 mismatch for {v}: got {back}"
            );
        }
        assert_eq!(f16_to_f32(f32_to_f16(1.5)), 1.5);
        assert_eq!(bf16_to_f32(f32_to_bf16(-7.5)), -7.5);
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(448.0)), 448.0);
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(-448.0)), -448.0);
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(1.5)), 1.5);
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(1.0 / 512.0)), 1.0 / 512.0);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
    }

    #[test]
    fn arbitrary_ctx_4k_to_128k_multi_seq_quantized_kv_mla_radix_ssm_and_dynamic_balancer() {
        use std::sync::Arc;

        // 1. PagedKvPool: verify Q8_0, Fp8E4M3, and Fp16 across arbitrary ctx_size up to 131,072
        //    (8192 pages * 16 tok/page) and multi-sequence slots (seq_id >= 1) + prefix rollback.
        for &dtype in &[KvDtype::Q8_0, KvDtype::Fp8E4M3, KvDtype::Fp16] {
            let cfg = PagedKvConfig {
                num_attn_layers: 2,
                n_kv_heads: 2,
                head_dim: 64,
                dtype,
                max_pages: 8192, // 131,072 tokens capacity (zero 4096 cap!)
            };
            let backend = Arc::new(HostMemoryBackend::new());
            let mut pool = PagedKvPool::new(backend, cfg).expect("create 128K PagedKvPool");
            let k = vec![0.25f32; 2 * 64];
            let v = vec![-0.5f32; 2 * 64];
            for raw_id in [1u64, 2u64, 3u64] {
                let seq_id = SeqId(raw_id);
                pool.create_sequence(seq_id).expect("create seq");
                pool.reserve_for_tokens(seq_id, 32, StreamHandle::DEFAULT)
                    .expect("reserve 32 tokens");
                for pos in 0..32usize {
                    pool.write_token_kv(seq_id, 0, pos, &k, &v, StreamHandle::DEFAULT)
                        .expect("append kv");
                    pool.write_token_kv(seq_id, 1, pos, &k, &v, StreamHandle::DEFAULT)
                        .expect("append kv");
                }
                let prompt: Vec<i32> = (1..=32).collect();
                pool.commit_prefill(seq_id, &prompt, 100)
                    .expect("commit prefill");
                let freed = pool.rollback(seq_id, 16).expect("prefix rollback");
                assert_eq!(freed, 1);
            }
        }

        // 2. MlaCache: arbitrary ctx_size (131,072 tokens = 8192 pages), non-default latent dims,
        //    Fp8E4M3 & Fp16, multi-sequence slots (seq_id >= 1), and rollback.
        for &mla_dtype in &[MlaDtype::Fp8E4M3, MlaDtype::Fp16] {
            let mla_cfg = MlaConfig {
                num_layers: 2,
                kv_lora_rank: 128,
                qk_rope_head_dim: 32,
                indexer_heads: 2,
                indexer_dim: 16,
                csa2_top_k: 64,
                local_window: 32,
                sink_tokens: 4,
                dtype: mla_dtype,
                max_pages: 8192, // 131,072 tokens
            };
            let backend = Arc::new(HostMemoryBackend::new());
            let mut mla = MlaCache::new(backend, mla_cfg).expect("create 128K MlaCache");
            let c_kv = vec![0.5f32; 128];
            let k_r = vec![-0.25f32; 32];
            for raw_id in [1u64, 2u64] {
                let seq_id = SeqId(raw_id);
                mla.create_sequence(seq_id).expect("create mla seq");
                for pos in 0..24usize {
                    mla.write_token_latent(seq_id, 0, pos, &c_kv, &k_r, None, StreamHandle::DEFAULT)
                        .expect("append mla");
                }
                assert_eq!(mla.kv_len(seq_id).unwrap(), 24);
                let _ = mla.rollback(seq_id, 12).expect("mla rollback");
                assert_eq!(mla.kv_len(seq_id).unwrap(), 12);
            }
        }

        // 3. RadixPrefixTree: supports 131,072 tokens (> 4096) cleanly.
        let tree = RadixPrefixTree::new(131_072);
        let tokens: Vec<i32> = (0..8192).collect();
        let pages: Vec<PageId> = (0..512).map(|i| PageId(i as u32)).collect();
        let _ = tree.insert_prefix(&tokens, &pages, &[]);
        let m = tree.match_prefix(&tokens);
        assert_eq!(m.matched_kv_tokens, 8192);

        // 4. SsmSnapshotRing: arbitrary layer count + F16 + multi-sequence rollback.
        let ssm_backend = Arc::new(HostMemoryBackend::new());
        let ssm_spec = SsmLayerSpec {
            num_ssm_layers: 4,
            num_heads: 4,
            state_dim_k: 32,
            state_dim_v: 32,
            conv_taps: 4,
            conv_channels: 128,
            dtype: SsmStateDtype::F16,
        };
        let mut ssm = SsmSnapshotRing::new(ssm_backend, ssm_spec, 16, 4)
            .expect("create SsmSnapshotRing");
        for raw_id in [1u64, 2u64] {
            let seq_id = SeqId(raw_id);
            ssm.alloc_sequence(seq_id, StreamHandle::DEFAULT)
                .expect("alloc ssm seq");
            let snap = ssm.take_snapshot(seq_id, 16, raw_id).expect("take snapshot");
            let restored = ssm.rollback(seq_id, 16).expect("rollback ssm");
            assert_eq!(restored, snap.slot);
        }

        // 5. Dynamic VramBalanceConfig scales cleanly from 4 GiB to 80 GiB shared pools.
        let mib = 1024u64 * 1024;
        for &pool_gib in &[4u64, 8, 12, 24, 48, 80] {
            let cfg = VramBalanceConfig::dynamic_default(pool_gib * 1024 * mib);
            assert!(cfg.min_kv_bytes + cfg.min_moe_bytes < cfg.total_shared_pool_bytes);
        }
    }
}
