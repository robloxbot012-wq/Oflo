//! 16-token paged KV allocator supporting `Fp16`, `Bf16`, `Fp8E4M3`, and `Q8_0`
//! with Copy-on-Write shared prefix pages, O(1) zero-alloc free-page slab recycling,
//! compact GPU page-table delta uploads (zero full-table H2D re-uploads per token),
//! SoA per-page scale metadata doubling effective context length, and strict `O(1)`
//! rollback maintaining the `oflo-netcode` invariant
//! `committed_tokens.len() == backbone_kv_len + 1`.

use crate::{
    align_up, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3, fp8_e4m3_to_f32,
    DevicePtr, KvDeviceBackend, KvError, SeqId, StreamHandle, FP8_E4M3_MAX,
};
use std::collections::HashMap;
use std::sync::Arc;

/// Number of tokens stored in each physical KV page.
pub const KV_PAGE_TOKENS: usize = 16;

/// Sentinel stored in `refcounts` for pages currently lent out to the MoE cache.
const PAGE_LENT_SENTINEL: u32 = u32::MAX;

/// Smallest positive normal IEEE-754 binary16 value (`2^-14`).
const FP16_MIN_NORMAL: f32 = 6.103_515_6e-5;

/// Physical KV page identifier inside a [`PagedKvPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct PageId(pub u32);

/// Supported KV cache quantization / storage formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvDtype {
    Fp16,
    Bf16,
    /// OCP FP8 E4M3FN dense 1-byte payload (`[16, n_kv_heads, head_dim]`) paired with
    /// a dedicated 64B-aligned per-page FP16 scale metadata slab (`[16, n_kv_heads]`).
    Fp8E4M3,
    /// Symmetric 8-bit signed integer dense 1-byte payload (`[16, n_kv_heads, head_dim]`)
    /// paired with a dedicated 64B-aligned per-page FP16 scale metadata slab (`[16, n_kv_heads]`),
    /// matching `OfloFlashAttnDesc` (`k_cache_ptr` + `k_scales_ptr`) byte-for-byte.
    Q8_0,
}

impl KvDtype {
    /// Dense KV payload storage bytes for one `(layer, K or V)` 16-token page slice,
    /// 64-byte aligned.
    ///
    /// For `Fp8E4M3` and `Q8_0`, payload is exactly 1 byte/element (`2.0x` denser than
    /// `Fp16`/`Bf16`), while per-page FP16 scale metadata lives in the companion scale
    /// slab sized by [`Self::scale_slice_bytes`].
    pub fn slice_bytes(self, n_kv_heads: usize, head_dim: usize) -> Result<usize, KvError> {
        if n_kv_heads == 0 || head_dim == 0 {
            return Err(KvError::InvalidDimension(
                "n_kv_heads and head_dim must be non-zero",
            ));
        }
        let raw = match self {
            Self::Fp16 | Self::Bf16 => KV_PAGE_TOKENS * n_kv_heads * head_dim * 2,
            Self::Fp8E4M3 => KV_PAGE_TOKENS * n_kv_heads * head_dim,
            Self::Q8_0 => {
                if !head_dim.is_multiple_of(32) {
                    return Err(KvError::InvalidDimension(
                        "Q8_0 KV requires head_dim divisible by 32",
                    ));
                }
                KV_PAGE_TOKENS * n_kv_heads * head_dim
            }
        };
        Ok(align_up(raw, 64))
    }

    /// Companion per-page FP16 scale metadata bytes for one `(layer, K or V)` 16-token slice,
    /// 64-byte aligned (`0` for unquantized `Fp16`/`Bf16`).
    pub fn scale_slice_bytes(self, n_kv_heads: usize) -> Result<usize, KvError> {
        if n_kv_heads == 0 {
            return Err(KvError::InvalidDimension("n_kv_heads must be non-zero"));
        }
        match self {
            Self::Fp16 | Self::Bf16 => Ok(0),
            Self::Fp8E4M3 | Self::Q8_0 => Ok(align_up(KV_PAGE_TOKENS * n_kv_heads * 2, 64)),
        }
    }

    /// Returns `true` if this KV dtype uses the companion per-page scale metadata slab.
    #[inline]
    pub const fn has_scale_metadata(self) -> bool {
        matches!(self, Self::Fp8E4M3 | Self::Q8_0)
    }

    /// Bytes per single `(token, head)` vector inside its dense payload region.
    #[inline]
    pub fn head_vec_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::Fp16 | Self::Bf16 => head_dim * 2,
            Self::Fp8E4M3 | Self::Q8_0 => head_dim,
        }
    }

    /// Maps to the canonical `oflo_tensor::QuantFormat`.
    #[inline]
    pub const fn to_quant_format(self) -> oflo_tensor::QuantFormat {
        match self {
            Self::Fp16 => oflo_tensor::QuantFormat::F16,
            Self::Bf16 => oflo_tensor::QuantFormat::BF16,
            Self::Fp8E4M3 => oflo_tensor::QuantFormat::FP8E4M3,
            Self::Q8_0 => oflo_tensor::QuantFormat::Q8_0,
        }
    }
}

impl From<oflo_tensor::KvDtype> for KvDtype {
    #[inline]
    fn from(d: oflo_tensor::KvDtype) -> Self {
        match d {
            oflo_tensor::KvDtype::Fp16 => Self::Fp16,
            oflo_tensor::KvDtype::Bf16 => Self::Bf16,
            oflo_tensor::KvDtype::Fp8E4M3 => Self::Fp8E4M3,
            oflo_tensor::KvDtype::Q8_0 => Self::Q8_0,
        }
    }
}

impl From<KvDtype> for oflo_tensor::KvDtype {
    #[inline]
    fn from(d: KvDtype) -> Self {
        match d {
            KvDtype::Fp16 => Self::Fp16,
            KvDtype::Bf16 => Self::Bf16,
            KvDtype::Fp8E4M3 => Self::Fp8E4M3,
            KvDtype::Q8_0 => Self::Q8_0,
        }
    }
}

/// Geometry and memory footprint summary for a page's dense KV payload + scale metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageScaleLayout {
    pub dtype: KvDtype,
    pub payload_slice_bytes: usize,
    pub payload_page_stride_bytes: usize,
    pub scale_slice_bytes: usize,
    pub scale_page_stride_bytes: usize,
    pub total_bytes_per_page: usize,
    pub fp16_baseline_bytes_per_page: usize,
}

impl KvPageScaleLayout {
    /// Effective context-length multiplier vs an `Fp16` KV cache under an identical VRAM budget.
    #[inline]
    pub fn context_length_multiplier(&self) -> f64 {
        self.fp16_baseline_bytes_per_page as f64 / self.total_bytes_per_page.max(1) as f64
    }

    /// Pure payload compression factor vs `Fp16` (`2.0` exact for `Fp8E4M3` and `Q8_0`).
    #[inline]
    pub fn payload_compression_ratio(&self) -> f64 {
        self.fp16_baseline_bytes_per_page as f64 / self.payload_page_stride_bytes.max(1) as f64
    }
}

/// Geometry and capacity configuration for a [`PagedKvPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvConfig {
    pub num_attn_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: KvDtype,
    pub max_pages: usize,
}

impl PagedKvConfig {
    /// Measured geometry of local `Qwen4-35B-A3B` (`qwen4exp`): 10 attention layers,
    /// `n_kv_heads = 2`, `head_dim = 256` (the other 30 layers are Gated DeltaNet SSM).
    pub fn qwen4_35b_a3b(max_pages: usize, dtype: KvDtype) -> Self {
        Self {
            num_attn_layers: 10,
            n_kv_heads: 2,
            head_dim: 256,
            dtype,
            max_pages,
        }
    }

    /// Total dense KV payload bytes per physical page across K + V and all attention layers
    /// (256-byte aligned).
    pub fn page_stride_bytes(&self) -> Result<usize, KvError> {
        if self.num_attn_layers == 0 || self.max_pages == 0 {
            return Err(KvError::InvalidDimension(
                "num_attn_layers and max_pages must be non-zero",
            ));
        }
        let slice = self.dtype.slice_bytes(self.n_kv_heads, self.head_dim)?;
        Ok(align_up(self.num_attn_layers * 2 * slice, 256))
    }

    /// Total companion scale-metadata bytes per physical page across K + V and all attention
    /// layers (64-byte aligned; `0` for `Fp16`/`Bf16`).
    pub fn scale_page_stride_bytes(&self) -> Result<usize, KvError> {
        if self.num_attn_layers == 0 || self.max_pages == 0 {
            return Err(KvError::InvalidDimension(
                "num_attn_layers and max_pages must be non-zero",
            ));
        }
        let scale_slice = self.dtype.scale_slice_bytes(self.n_kv_heads)?;
        if scale_slice == 0 {
            Ok(0)
        } else {
            Ok(align_up(self.num_attn_layers * 2 * scale_slice, 64))
        }
    }

    /// Backing device allocation bytes for the dense KV payload slab across `max_pages`.
    pub fn data_slab_bytes(&self) -> Result<usize, KvError> {
        self.page_stride_bytes()?
            .checked_mul(self.max_pages)
            .ok_or(KvError::InvalidDimension("KV data slab byte size overflow"))
    }

    /// Backing device allocation bytes for the companion per-page scale metadata slab.
    pub fn scale_slab_bytes(&self) -> Result<usize, KvError> {
        self.scale_page_stride_bytes()?
            .checked_mul(self.max_pages)
            .ok_or(KvError::InvalidDimension("KV scale slab byte size overflow"))
    }

    /// Total backing device allocation bytes (payload slab + companion scale slab) for `max_pages`.
    pub fn total_pool_bytes(&self) -> Result<usize, KvError> {
        self.data_slab_bytes()?
            .checked_add(self.scale_slab_bytes()?)
            .ok_or(KvError::InvalidDimension("KV total pool byte size overflow"))
    }

    /// Computes full payload + per-page scale layout descriptors and FP16 comparison metrics.
    pub fn scale_layout(&self) -> Result<KvPageScaleLayout, KvError> {
        let payload_slice_bytes = self.dtype.slice_bytes(self.n_kv_heads, self.head_dim)?;
        let payload_page_stride_bytes = self.page_stride_bytes()?;
        let scale_slice_bytes = self.dtype.scale_slice_bytes(self.n_kv_heads)?;
        let scale_page_stride_bytes = self.scale_page_stride_bytes()?;
        let fp16_slice = KvDtype::Fp16.slice_bytes(self.n_kv_heads, self.head_dim)?;
        let fp16_baseline_bytes_per_page = align_up(self.num_attn_layers * 2 * fp16_slice, 256);
        Ok(KvPageScaleLayout {
            dtype: self.dtype,
            payload_slice_bytes,
            payload_page_stride_bytes,
            scale_slice_bytes,
            scale_page_stride_bytes,
            total_bytes_per_page: payload_page_stride_bytes + scale_page_stride_bytes,
            fp16_baseline_bytes_per_page,
        })
    }

    /// Maximum physical pages fitting inside `budget_bytes` (including scale metadata).
    pub fn max_pages_for_vram_budget(&self, budget_bytes: usize) -> Result<usize, KvError> {
        let layout = self.scale_layout()?;
        Ok(budget_bytes / layout.total_bytes_per_page)
    }
}

/// Read-only view of a sequence's KV allocation state.
#[derive(Debug, Clone)]
pub struct SequenceKvView<'a> {
    pub seq_id: SeqId,
    pub committed_tokens: &'a [i32],
    pub backbone_kv_len: usize,
    pub page_table: &'a [PageId],
}

/// Live pool telemetry exposed to `VramBalancer` and Prometheus `/metrics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvStats {
    pub total_pages: usize,
    pub active_capacity_pages: usize,
    pub free_pages: usize,
    pub allocated_pages: usize,
    pub page_stride_bytes: usize,
    pub active_sequences: usize,
    pub cow_page_copies: u64,
    pub rollbacks_executed: u64,
}

/// Zero-allocation borrowed view of a contiguous GPU page-table delta patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageTableDeltaRef<'a> {
    /// First logical page index modified since the last GPU sync.
    pub start_logical_page: usize,
    /// Contiguous slice of physical [`PageId`] entries to upload starting at `start_logical_page`.
    pub physical_pages: &'a [PageId],
    /// Total valid logical pages in the sequence's page table after applying this delta.
    pub total_logical_pages: usize,
}

impl PageTableDeltaRef<'_> {
    /// Byte offset inside the GPU `uint32_t page_table[]` buffer.
    #[inline]
    pub const fn byte_offset(&self) -> usize {
        self.start_logical_page * std::mem::size_of::<u32>()
    }

    /// Number of bytes to upload via H2D DMA (`physical_pages.len() * 4`).
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.physical_pages.len() * std::mem::size_of::<u32>()
    }
}

/// Cumulative GPU page-table delta sync & O(1) free-page slab recycling telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PageTableSyncStats {
    pub delta_uploads: u64,
    pub delta_entries_uploaded: u64,
    pub delta_bytes_uploaded: u64,
    pub skipped_clean_syncs: u64,
    pub full_table_bytes_avoided: u64,
    pub pages_recycled: u64,
    pub cow_scale_copies: u64,
}

/// Decoded per-head FP16 scale metadata for a single `(layer, token_pos)` slot.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenKvScales {
    pub k_scales: Vec<f32>,
    pub v_scales: Vec<f32>,
}

/// Fixed-capacity O(1) LIFO free-page slab & MoE-lending manager (zero runtime heap growth).
struct FreePageSlab {
    free_stack: Vec<PageId>,
    lent_stack: Vec<PageId>,
    refcounts: Vec<u32>,
    pages_recycled: u64,
}

impl FreePageSlab {
    fn new(max_pages: usize) -> Self {
        let mut free_stack = Vec::with_capacity(max_pages);
        // LIFO stack with lowest physical page IDs popped first for initial spatial locality
        for id in (0..max_pages as u32).rev() {
            free_stack.push(PageId(id));
        }
        Self {
            free_stack,
            lent_stack: Vec::with_capacity(max_pages),
            refcounts: vec![0; max_pages],
            pages_recycled: 0,
        }
    }

    #[inline]
    fn free_len(&self) -> usize {
        self.free_stack.len()
    }

    #[inline]
    fn lent_len(&self) -> usize {
        self.lent_stack.len()
    }

    #[inline]
    fn refcount(&self, page: PageId) -> Result<u32, KvError> {
        let rc = self
            .refcounts
            .get(page.0 as usize)
            .copied()
            .ok_or(KvError::InvalidPage(page))?;
        Ok(if rc == PAGE_LENT_SENTINEL { 0 } else { rc })
    }

    #[inline]
    fn is_shared(&self, page: PageId) -> bool {
        let rc = self.refcounts[page.0 as usize];
        rc > 1 && rc != PAGE_LENT_SENTINEL
    }

    #[inline]
    fn alloc_one(&mut self) -> Result<PageId, KvError> {
        let page = self.free_stack.pop().ok_or(KvError::OutOfPages {
            requested: 1,
            available: 0,
        })?;
        self.refcounts[page.0 as usize] = 1;
        Ok(page)
    }

    /// Pops `count` free pages directly into `dst` with zero temporary heap allocation.
    fn alloc_batch_into(&mut self, count: usize, dst: &mut Vec<PageId>) -> Result<(), KvError> {
        if count == 0 {
            return Ok(());
        }
        if count > self.free_stack.len() {
            return Err(KvError::OutOfPages {
                requested: count,
                available: self.free_stack.len(),
            });
        }
        dst.reserve(count);
        for _ in 0..count {
            let page = self.free_stack.pop().unwrap();
            self.refcounts[page.0 as usize] = 1;
            dst.push(page);
        }
        Ok(())
    }

    #[inline]
    fn pin(&mut self, page: PageId) -> Result<u32, KvError> {
        let rc = self
            .refcounts
            .get_mut(page.0 as usize)
            .ok_or(KvError::InvalidPage(page))?;
        if *rc == 0 || *rc == PAGE_LENT_SENTINEL {
            return Err(KvError::InvariantViolation("cannot pin an unallocated page"));
        }
        if *rc >= PAGE_LENT_SENTINEL - 1 {
            return Err(KvError::InvariantViolation("KV page refcount overflow"));
        }
        *rc += 1;
        Ok(*rc)
    }

    #[inline]
    fn unpin(&mut self, page: PageId) -> Result<u32, KvError> {
        let idx = page.0 as usize;
        let rc = self
            .refcounts
            .get_mut(idx)
            .ok_or(KvError::InvalidPage(page))?;
        if *rc == 0 || *rc == PAGE_LENT_SENTINEL {
            return Err(KvError::InvariantViolation(
                "double release of KV page (refcount already 0)",
            ));
        }
        *rc -= 1;
        let remaining = *rc;
        if remaining == 0 {
            self.free_stack.push(page);
            self.pages_recycled += 1;
        }
        Ok(remaining)
    }

    /// Transfers up to `max_pages` free pages into `lent_stack` in O(count) with zero allocation.
    fn lend_batch(&mut self, max_pages: usize) -> usize {
        let count = max_pages.min(self.free_stack.len());
        if count == 0 {
            return 0;
        }
        let split = self.free_stack.len() - count;
        for &p in &self.free_stack[split..] {
            self.refcounts[p.0 as usize] = PAGE_LENT_SENTINEL;
        }
        self.lent_stack.extend_from_slice(&self.free_stack[split..]);
        self.free_stack.truncate(split);
        count
    }

    /// Reclaims up to `max_pages` lent pages back onto `free_stack` in O(count) with zero allocation.
    fn reclaim_batch(&mut self, max_pages: usize) -> usize {
        let count = max_pages.min(self.lent_stack.len());
        if count == 0 {
            return 0;
        }
        let split = self.lent_stack.len() - count;
        for &p in &self.lent_stack[split..] {
            self.refcounts[p.0 as usize] = 0;
        }
        self.free_stack.extend_from_slice(&self.lent_stack[split..]);
        self.lent_stack.truncate(split);
        count
    }
}

#[derive(Debug, Clone)]
struct SequenceKv {
    committed_tokens: Vec<i32>,
    backbone_kv_len: usize,
    page_table: Vec<PageId>,
    /// Inclusive lower bound of logical page indices dirty vs GPU mirror (`usize::MAX` when clean).
    dirty_lo: usize,
    /// Exclusive upper bound of logical page indices dirty vs GPU mirror (`0` when clean).
    dirty_hi: usize,
    /// Logical page count currently mirrored on the GPU page table.
    gpu_synced_len: usize,
    /// Optional pool-managed GPU page table `(dev_ptr, capacity_pages)`.
    managed_gpu_ptable: Option<(DevicePtr, usize)>,
}

impl SequenceKv {
    fn new() -> Self {
        Self {
            committed_tokens: Vec::new(),
            backbone_kv_len: 0,
            page_table: Vec::new(),
            dirty_lo: usize::MAX,
            dirty_hi: 0,
            gpu_synced_len: 0,
            managed_gpu_ptable: None,
        }
    }

    #[inline]
    fn mark_dirty_range(&mut self, lo: usize, hi: usize) {
        if lo >= hi {
            return;
        }
        if self.dirty_lo >= self.dirty_hi {
            self.dirty_lo = lo;
            self.dirty_hi = hi;
        } else {
            self.dirty_lo = self.dirty_lo.min(lo);
            self.dirty_hi = self.dirty_hi.max(hi);
        }
    }

    #[inline]
    fn truncate_dirty(&mut self, new_len: usize) {
        self.gpu_synced_len = self.gpu_synced_len.min(new_len);
        if self.dirty_lo >= new_len {
            self.dirty_lo = usize::MAX;
            self.dirty_hi = 0;
        } else if self.dirty_hi > new_len {
            self.dirty_hi = new_len;
        }
    }

    #[inline]
    fn clear_dirty(&mut self) {
        self.dirty_lo = usize::MAX;
        self.dirty_hi = 0;
        self.gpu_synced_len = self.page_table.len();
    }

    #[inline]
    fn pending_delta(&self) -> Option<PageTableDeltaRef<'_>> {
        if self.dirty_lo < self.dirty_hi && self.dirty_hi <= self.page_table.len() {
            Some(PageTableDeltaRef {
                start_logical_page: self.dirty_lo,
                physical_pages: &self.page_table[self.dirty_lo..self.dirty_hi],
                total_logical_pages: self.page_table.len(),
            })
        } else {
            None
        }
    }
}

/// Converts a positive FP32 scale to IEEE-754 binary16 rounded UP if needed so
/// `f16_to_f32(scale_f16) * max_q >= absmax` (eliminating peak saturation clipping)
/// while avoiding FP16 subnormal precision collapse whenever `absmax` remains inside
/// the normal FP8/INT8 quantization range.
#[inline]
fn encode_safe_kv_scale_f16(absmax: f32, max_q: f32, prefer_normal_f16: bool) -> u16 {
    if absmax <= 0.0 || !absmax.is_finite() {
        return 0u16;
    }
    let mut raw = (absmax / max_q).max(1e-7);
    if prefer_normal_f16 && raw < FP16_MIN_NORMAL && absmax >= 16.0 * FP16_MIN_NORMAL {
        raw = FP16_MIN_NORMAL;
    }
    let mut bits = f32_to_f16(raw);
    // Guarantee zero peak clipping: bump 1 f16 ULP upward if nearest-even rounded down.
    if bits < 0x7BFF && f16_to_f32(bits) * max_q < absmax {
        bits = bits.saturating_add(1);
    }
    bits
}

/// 16-token paged KV cache pool with CoW refcounting, O(1) zero-alloc slab recycling,
/// compact GPU page-table delta uploads, SoA per-page scale metadata, and O(1) rollback.
pub struct PagedKvPool<B: KvDeviceBackend> {
    backend: Arc<B>,
    config: PagedKvConfig,
    slab_base: DevicePtr,
    scale_slab_base: Option<DevicePtr>,
    slice_bytes: usize,
    scale_slice_bytes: usize,
    page_stride_bytes: usize,
    scale_page_stride_bytes: usize,
    slab: FreePageSlab,
    sequences: HashMap<SeqId, SequenceKv>,
    cow_page_copies: u64,
    cow_scale_copies: u64,
    rollbacks_executed: u64,
    sync_stats: PageTableSyncStats,
    /// Reusable zero-alloc staging buffers for token encode and GPU page-table deltas.
    encode_scratch: Vec<u8>,
    scale_scratch: Vec<u8>,
    ptable_scratch: Vec<u8>,
}

impl<B: KvDeviceBackend> PagedKvPool<B> {
    pub fn new(backend: Arc<B>, config: PagedKvConfig) -> Result<Self, KvError> {
        let slice_bytes = config.dtype.slice_bytes(config.n_kv_heads, config.head_dim)?;
        let scale_slice_bytes = config.dtype.scale_slice_bytes(config.n_kv_heads)?;
        let page_stride_bytes = config.page_stride_bytes()?;
        let scale_page_stride_bytes = config.scale_page_stride_bytes()?;
        let data_bytes = config.data_slab_bytes()?;
        let scale_bytes = config.scale_slab_bytes()?;

        let slab_base = backend.alloc(data_bytes)?;
        let scale_slab_base = if scale_bytes > 0 {
            match backend.alloc(scale_bytes) {
                Ok(ptr) => Some(ptr),
                Err(err) => {
                    let _ = backend.free(slab_base);
                    return Err(err);
                }
            }
        } else {
            None
        };

        let row_bytes = config.n_kv_heads * config.dtype.head_vec_bytes(config.head_dim);
        let token_scale_bytes = if config.dtype.has_scale_metadata() {
            config.n_kv_heads * 2
        } else {
            0
        };

        Ok(Self {
            backend,
            config,
            slab_base,
            scale_slab_base,
            slice_bytes,
            scale_slice_bytes,
            page_stride_bytes,
            scale_page_stride_bytes,
            slab: FreePageSlab::new(config.max_pages),
            sequences: HashMap::new(),
            cow_page_copies: 0,
            cow_scale_copies: 0,
            rollbacks_executed: 0,
            sync_stats: PageTableSyncStats::default(),
            encode_scratch: Vec::with_capacity(row_bytes),
            scale_scratch: Vec::with_capacity(token_scale_bytes),
            ptable_scratch: Vec::with_capacity(64),
        })
    }

    #[inline]
    pub fn config(&self) -> PagedKvConfig {
        self.config
    }

    #[inline]
    pub fn slab_base_ptr(&self) -> DevicePtr {
        self.slab_base
    }

    /// Base device pointer for the companion per-page FP16 scale metadata slab
    /// (`Some` for `Fp8E4M3` and `Q8_0`, `None` for `Fp16`/`Bf16`).
    #[inline]
    pub fn scale_slab_base_ptr(&self) -> Option<DevicePtr> {
        self.scale_slab_base
    }

    #[inline]
    pub fn page_stride_bytes(&self) -> usize {
        self.page_stride_bytes
    }

    #[inline]
    pub fn scale_page_stride_bytes(&self) -> usize {
        self.scale_page_stride_bytes
    }

    /// Returns layout geometry and effective context-length multiplier vs FP16 KV.
    pub fn scale_layout(&self) -> KvPageScaleLayout {
        self.config
            .scale_layout()
            .expect("validated PagedKvConfig has valid scale layout")
    }

    #[inline]
    pub fn stats(&self) -> PagedKvStats {
        let active_capacity = self.config.max_pages - self.slab.lent_len();
        let free = self.slab.free_len();
        PagedKvStats {
            total_pages: self.config.max_pages,
            active_capacity_pages: active_capacity,
            free_pages: free,
            allocated_pages: active_capacity.saturating_sub(free),
            page_stride_bytes: self.page_stride_bytes,
            active_sequences: self.sequences.len(),
            cow_page_copies: self.cow_page_copies,
            rollbacks_executed: self.rollbacks_executed,
        }
    }

    /// Returns cumulative compact GPU page-table delta sync & slab recycling counters.
    #[inline]
    pub fn page_table_sync_stats(&self) -> PageTableSyncStats {
        PageTableSyncStats {
            pages_recycled: self.slab.pages_recycled,
            cow_scale_copies: self.cow_scale_copies,
            ..self.sync_stats
        }
    }

    /// Returns the device pointer for `(page, layer, is_value)` inside the contiguous KV payload slab.
    #[inline]
    pub fn page_slice_ptr(
        &self,
        page: PageId,
        layer: usize,
        is_value: bool,
    ) -> Result<DevicePtr, KvError> {
        let idx = page.0 as usize;
        if idx >= self.config.max_pages {
            return Err(KvError::InvalidPage(page));
        }
        if layer >= self.config.num_attn_layers {
            return Err(KvError::InvalidLayer {
                layer,
                max_layers: self.config.num_attn_layers,
            });
        }
        let page_off = idx * self.page_stride_bytes;
        let kv_idx = layer * 2 + usize::from(is_value);
        Ok(self.slab_base.byte_add(page_off + kv_idx * self.slice_bytes))
    }

    /// Returns the device pointer for `(page, layer, is_value)` inside the companion per-page
    /// FP16 scale metadata slab (`Ok(None)` for `Fp16`/`Bf16`).
    #[inline]
    pub fn page_scale_slice_ptr(
        &self,
        page: PageId,
        layer: usize,
        is_value: bool,
    ) -> Result<Option<DevicePtr>, KvError> {
        let idx = page.0 as usize;
        if idx >= self.config.max_pages {
            return Err(KvError::InvalidPage(page));
        }
        if layer >= self.config.num_attn_layers {
            return Err(KvError::InvalidLayer {
                layer,
                max_layers: self.config.num_attn_layers,
            });
        }
        let Some(base) = self.scale_slab_base else {
            return Ok(None);
        };
        let page_off = idx * self.scale_page_stride_bytes;
        let kv_idx = layer * 2 + usize::from(is_value);
        Ok(Some(
            base.byte_add(page_off + kv_idx * self.scale_slice_bytes),
        ))
    }

    #[inline]
    pub fn page_refcount(&self, page: PageId) -> Result<u32, KvError> {
        self.slab.refcount(page)
    }

    /// Increments refcount on a live physical page (used by `RadixPrefixTree`).
    #[inline]
    pub fn pin_page(&mut self, page: PageId) -> Result<u32, KvError> {
        self.slab.pin(page)
    }

    /// Decrements refcount on a page; recycles it to the O(1) free-page slab if refcount hits 0.
    #[inline]
    pub fn unpin_page(&mut self, page: PageId) -> Result<u32, KvError> {
        self.slab.unpin(page)
    }

    pub fn create_sequence(&mut self, seq_id: SeqId) -> Result<(), KvError> {
        if self.sequences.contains_key(&seq_id) {
            return Err(KvError::SequenceAlreadyExists(seq_id));
        }
        self.sequences.insert(seq_id, SequenceKv::new());
        Ok(())
    }

    pub fn remove_sequence(&mut self, seq_id: SeqId) -> Result<(), KvError> {
        let seq = self
            .sequences
            .remove(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        if let Some((pt_ptr, _)) = seq.managed_gpu_ptable {
            let _ = self.backend.free(pt_ptr);
        }
        for page in seq.page_table {
            self.slab.unpin(page)?;
        }
        Ok(())
    }

    pub fn sequence_view(&self, seq_id: SeqId) -> Result<SequenceKvView<'_>, KvError> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        Ok(SequenceKvView {
            seq_id,
            committed_tokens: &seq.committed_tokens,
            backbone_kv_len: seq.backbone_kv_len,
            page_table: &seq.page_table,
        })
    }

    /// Allocates and binds a pool-managed GPU `uint32_t page_table[capacity_pages]` buffer
    /// to `seq_id`. Freed automatically on [`Self::remove_sequence`] or pool drop.
    pub fn attach_gpu_page_table(
        &mut self,
        seq_id: SeqId,
        capacity_pages: usize,
    ) -> Result<DevicePtr, KvError> {
        if capacity_pages == 0 {
            return Err(KvError::InvalidDimension(
                "GPU page table capacity_pages must be non-zero",
            ));
        }
        let existing_len = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?
            .page_table
            .len();
        if capacity_pages < existing_len {
            return Err(KvError::InvalidDimension(
                "GPU page table capacity smaller than existing sequence page_table",
            ));
        }
        let bytes = capacity_pages
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or(KvError::InvalidDimension("GPU page table byte overflow"))?;
        let ptr = self.backend.alloc(bytes)?;
        let seq = self.sequences.get_mut(&seq_id).unwrap();
        if let Some((old_ptr, _)) = seq.managed_gpu_ptable.replace((ptr, capacity_pages)) {
            let _ = self.backend.free(old_ptr);
        }
        seq.gpu_synced_len = 0;
        if !seq.page_table.is_empty() {
            seq.dirty_lo = 0;
            seq.dirty_hi = seq.page_table.len();
        }
        Ok(ptr)
    }

    /// Returns the pool-managed GPU page-table pointer for `seq_id`, if attached.
    #[inline]
    pub fn gpu_page_table_ptr(&self, seq_id: SeqId) -> Result<Option<DevicePtr>, KvError> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        Ok(seq.managed_gpu_ptable.map(|(ptr, _)| ptr))
    }

    /// Returns the minimal contiguous logical-page delta that must be uploaded to bring
    /// `seq_id`'s GPU page table up to date, or `None` when zero H2D bytes are needed.
    #[inline]
    pub fn pending_page_table_delta(
        &self,
        seq_id: SeqId,
    ) -> Result<Option<PageTableDeltaRef<'_>>, KvError> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        Ok(seq.pending_delta())
    }

    /// Marks the entire active page table of `seq_id` dirty so the next delta sync uploads
    /// all `page_table.len()` entries (e.g. when rebinding to a fresh device buffer).
    pub fn invalidate_gpu_page_table(&mut self, seq_id: SeqId) -> Result<(), KvError> {
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        seq.gpu_synced_len = 0;
        if seq.page_table.is_empty() {
            seq.dirty_lo = usize::MAX;
            seq.dirty_hi = 0;
        } else {
            seq.dirty_lo = 0;
            seq.dirty_hi = seq.page_table.len();
        }
        Ok(())
    }

    /// Streams ONLY the dirty contiguous page-table delta into `gpu_page_table_base`
    /// (`0` H2D bytes on steady-state in-page decode tokens and rollbacks, `4` bytes on
    /// single-page append or CoW tail replacement). Returns the exact H2D byte count uploaded.
    pub fn sync_page_table_delta(
        &mut self,
        seq_id: SeqId,
        gpu_page_table_base: DevicePtr,
        stream: StreamHandle,
    ) -> Result<usize, KvError> {
        let (full_bytes, delta_range) = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvError::InvalidSequence(seq_id))?;
            let full_bytes = seq.page_table.len() * std::mem::size_of::<u32>();
            let range = seq
                .pending_delta()
                .map(|d| (d.start_logical_page, d.start_logical_page + d.physical_pages.len()));
            (full_bytes, range)
        };

        let Some((lo, hi)) = delta_range else {
            self.sync_stats.skipped_clean_syncs += 1;
            self.sync_stats.full_table_bytes_avoided += full_bytes as u64;
            return Ok(0);
        };

        let count = hi - lo;
        let byte_len = count * std::mem::size_of::<u32>();
        let byte_off = lo * std::mem::size_of::<u32>();

        self.ptable_scratch.clear();
        self.ptable_scratch.reserve(byte_len);
        {
            let seq = self.sequences.get(&seq_id).unwrap();
            for &PageId(pid) in &seq.page_table[lo..hi] {
                self.ptable_scratch.extend_from_slice(&pid.to_le_bytes());
            }
        }

        self.backend.copy_h2d_async(
            gpu_page_table_base.byte_add(byte_off),
            &self.ptable_scratch,
            stream,
        )?;

        self.sequences.get_mut(&seq_id).unwrap().clear_dirty();
        self.sync_stats.delta_uploads += 1;
        self.sync_stats.delta_entries_uploaded += count as u64;
        self.sync_stats.delta_bytes_uploaded += byte_len as u64;
        self.sync_stats.full_table_bytes_avoided += full_bytes.saturating_sub(byte_len) as u64;
        Ok(byte_len)
    }

    /// Synchronizes `seq_id`'s pending page-table delta into its pool-managed GPU page table.
    pub fn sync_managed_page_table(
        &mut self,
        seq_id: SeqId,
        stream: StreamHandle,
    ) -> Result<usize, KvError> {
        let (ptr, cap, needed) = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvError::InvalidSequence(seq_id))?;
            let (ptr, cap) = seq.managed_gpu_ptable.ok_or(KvError::InvariantViolation(
                "sync_managed_page_table called before attach_gpu_page_table",
            ))?;
            (ptr, cap, seq.page_table.len())
        };
        if needed > cap {
            return Err(KvError::OutOfPages {
                requested: needed,
                available: cap,
            });
        }
        self.sync_page_table_delta(seq_id, ptr, stream)
    }

    /// Attaches shared full-page radix prefix pages to a freshly created empty sequence.
    /// Increments refcounts on every shared page (zero device copy!) and marks `[0..P)` dirty
    /// for the next compact GPU page-table delta sync.
    pub fn attach_shared_prefix(
        &mut self,
        seq_id: SeqId,
        prefix_tokens: &[i32],
        shared_pages: &[PageId],
    ) -> Result<(), KvError> {
        let expected_tokens = shared_pages.len() * KV_PAGE_TOKENS;
        if prefix_tokens.len() != expected_tokens {
            return Err(KvError::InvariantViolation(
                "shared prefix_tokens length must equal shared_pages.len() * KV_PAGE_TOKENS",
            ));
        }
        {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvError::InvalidSequence(seq_id))?;
            if !seq.page_table.is_empty() || seq.backbone_kv_len != 0 {
                return Err(KvError::InvariantViolation(
                    "can only attach shared prefix to an empty sequence",
                ));
            }
        }
        // Validate & pin all pages before mutating sequence
        for (i, &p) in shared_pages.iter().enumerate() {
            if let Err(err) = self.slab.pin(p) {
                for &prev in &shared_pages[..i] {
                    let _ = self.slab.unpin(prev);
                }
                return Err(err);
            }
        }
        let seq = self.sequences.get_mut(&seq_id).unwrap();
        seq.page_table.extend_from_slice(shared_pages);
        seq.committed_tokens.extend_from_slice(prefix_tokens);
        seq.backbone_kv_len = expected_tokens;
        seq.mark_dirty_range(0, shared_pages.len());
        Ok(())
    }

    /// Ensures the sequence has private writable capacity up to `target_kv_len` tokens.
    ///
    /// Performs Copy-on-Write (payload + per-page scale metadata) if the current partial tail
    /// page is shared (`refcount > 1`) so shared radix pages are never mutated, and records
    /// ONLY the mutated/appended logical page indices in the compact GPU page-table delta tracker
    /// with zero temporary heap allocations.
    pub fn reserve_for_tokens(
        &mut self,
        seq_id: SeqId,
        target_kv_len: usize,
        stream: StreamHandle,
    ) -> Result<&[PageId], KvError> {
        let (cur_len, cur_pages, tail_page_opt) = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvError::InvalidSequence(seq_id))?;
            (
                seq.backbone_kv_len,
                seq.page_table.len(),
                seq.page_table.last().copied(),
            )
        };

        // Check CoW on partially filled shared tail page
        let needs_cow_tail = if target_kv_len > cur_len && !cur_len.is_multiple_of(KV_PAGE_TOKENS) {
            tail_page_opt.is_some_and(|tail_page| self.slab.is_shared(tail_page))
        } else {
            false
        };

        let needed_pages = target_kv_len.div_ceil(KV_PAGE_TOKENS);
        let extra_pages = needed_pages.saturating_sub(cur_pages);
        let total_alloc = extra_pages + usize::from(needs_cow_tail);
        if total_alloc > self.slab.free_len() {
            return Err(KvError::OutOfPages {
                requested: total_alloc,
                available: self.slab.free_len(),
            });
        }

        if needs_cow_tail {
            let old_tail = tail_page_opt.unwrap();
            let new_tail = self.slab.alloc_one()?;
            let src_ptr = self
                .slab_base
                .byte_add(old_tail.0 as usize * self.page_stride_bytes);
            let dst_ptr = self
                .slab_base
                .byte_add(new_tail.0 as usize * self.page_stride_bytes);
            if let Err(err) =
                self.backend
                    .copy_d2d_async(dst_ptr, src_ptr, self.page_stride_bytes, stream)
            {
                let _ = self.slab.unpin(new_tail);
                return Err(err);
            }
            if let Some(scale_base) = self.scale_slab_base {
                let s_src = scale_base.byte_add(old_tail.0 as usize * self.scale_page_stride_bytes);
                let s_dst = scale_base.byte_add(new_tail.0 as usize * self.scale_page_stride_bytes);
                if let Err(err) = self.backend.copy_d2d_async(
                    s_dst,
                    s_src,
                    self.scale_page_stride_bytes,
                    stream,
                ) {
                    let _ = self.slab.unpin(new_tail);
                    return Err(err);
                }
                self.cow_scale_copies += 1;
            }
            self.slab.unpin(old_tail)?;
            let seq = self.sequences.get_mut(&seq_id).unwrap();
            let tail_idx = seq.page_table.len() - 1;
            seq.page_table[tail_idx] = new_tail;
            seq.mark_dirty_range(tail_idx, tail_idx + 1);
            self.cow_page_copies += 1;
        }

        if extra_pages > 0 {
            let seq = self.sequences.get_mut(&seq_id).unwrap();
            let old_len = seq.page_table.len();
            self.slab.alloc_batch_into(extra_pages, &mut seq.page_table)?;
            let new_len = seq.page_table.len();
            seq.mark_dirty_range(old_len, new_len);
        }

        Ok(&self.sequences.get(&seq_id).unwrap().page_table)
    }

    /// Commits a prompt prefill and first sampled token, establishing the exact
    /// `oflo-netcode` invariant `committed_tokens.len() == backbone_kv_len + 1`.
    ///
    /// `new_prompt_tokens` are the suffix tokens newly materialized in KV beyond any
    /// already-attached shared prefix; `sampled_next_token` is the first generated token
    /// pending KV materialization on the next decode step.
    pub fn commit_prefill(
        &mut self,
        seq_id: SeqId,
        new_prompt_tokens: &[i32],
        sampled_next_token: i32,
    ) -> Result<(), KvError> {
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        if seq.committed_tokens.len() != seq.backbone_kv_len {
            return Err(KvError::InvariantViolation(
                "commit_prefill called on a sequence that already has a pending sampled token",
            ));
        }
        let new_kv_len = seq.backbone_kv_len + new_prompt_tokens.len();
        let req_pages = new_kv_len.div_ceil(KV_PAGE_TOKENS);
        if seq.page_table.len() < req_pages {
            return Err(KvError::InvariantViolation(
                "commit_prefill called before reserve_for_tokens",
            ));
        }
        seq.committed_tokens.extend_from_slice(new_prompt_tokens);
        seq.committed_tokens.push(sampled_next_token);
        seq.backbone_kv_len = new_kv_len;
        debug_assert_eq!(seq.committed_tokens.len(), seq.backbone_kv_len + 1);
        Ok(())
    }

    /// Commits a decode or speculative verification step.
    ///
    /// `kv_advanced_tokens` is the number of tokens materialized into KV (1 for single-token
    /// decode, or `1 + accepted_draft_count` for speculative verify). `accepted_draft_tokens`
    /// has length `kv_advanced_tokens - 1` (because the first token of the step was already
    /// sitting as the pending tail of `committed_tokens`), and `next_pending_token` is the
    /// newly sampled bonus/rejection token appended to preserve
    /// `committed_tokens.len() == backbone_kv_len + 1`.
    pub fn commit_decode_step(
        &mut self,
        seq_id: SeqId,
        accepted_draft_tokens: &[i32],
        next_pending_token: i32,
    ) -> Result<(), KvError> {
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        if seq.committed_tokens.len() != seq.backbone_kv_len + 1 {
            return Err(KvError::InvariantViolation(
                "pre-step invariant broken: committed_tokens.len() != backbone_kv_len + 1",
            ));
        }
        let kv_advance = 1 + accepted_draft_tokens.len();
        let new_kv_len = seq.backbone_kv_len + kv_advance;
        let req_pages = new_kv_len.div_ceil(KV_PAGE_TOKENS);
        if seq.page_table.len() < req_pages {
            return Err(KvError::InvariantViolation(
                "commit_decode_step called before reserve_for_tokens",
            ));
        }
        seq.committed_tokens.extend_from_slice(accepted_draft_tokens);
        seq.committed_tokens.push(next_pending_token);
        seq.backbone_kv_len = new_kv_len;
        debug_assert_eq!(seq.committed_tokens.len(), seq.backbone_kv_len + 1);
        Ok(())
    }

    /// Verifies the strict `oflo-netcode` invariant `committed_tokens.len() == backbone_kv_len + 1`
    /// and page-table consistency.
    pub fn verify_netcode_invariant(&self, seq_id: SeqId) -> Result<(), KvError> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        if seq.committed_tokens.len() != seq.backbone_kv_len + 1 {
            return Err(KvError::InvariantViolation(
                "committed_tokens.len() != backbone_kv_len + 1",
            ));
        }
        let expected_pages = seq.backbone_kv_len.div_ceil(KV_PAGE_TOKENS);
        if seq.page_table.len() != expected_pages {
            return Err(KvError::InvariantViolation(
                "page_table.len() does not match backbone_kv_len",
            ));
        }
        Ok(())
    }

    /// `O(1)` amortized zero-allocation sequence rollback to `new_kv_len`.
    ///
    /// Recycles trailing physical pages past `ceil(new_kv_len / 16)` straight back into the
    /// O(1) free-page slab (zero temporary heap allocations, zero H2D page-table traffic!),
    /// truncates `committed_tokens` to `new_kv_len + 1` (preserving the exact invariant
    /// `committed_tokens.len() == backbone_kv_len + 1`), and leaves all prefix pages untouched.
    /// Returns the number of physical pages unpinned/recycled.
    pub fn rollback(&mut self, seq_id: SeqId, new_kv_len: usize) -> Result<usize, KvError> {
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        if new_kv_len > seq.backbone_kv_len {
            return Err(KvError::InvalidRollback {
                requested: new_kv_len,
                current: seq.backbone_kv_len,
            });
        }
        let keep_pages = new_kv_len.div_ceil(KV_PAGE_TOKENS);
        let released_count = seq.page_table.len().saturating_sub(keep_pages);
        if released_count > 0 {
            for &page in &seq.page_table[keep_pages..] {
                self.slab.unpin(page)?;
            }
            seq.page_table.truncate(keep_pages);
        }
        seq.truncate_dirty(keep_pages);
        seq.backbone_kv_len = new_kv_len;
        if seq.committed_tokens.len() > new_kv_len + 1 {
            seq.committed_tokens.truncate(new_kv_len + 1);
        }
        self.rollbacks_executed += 1;
        Ok(released_count)
    }

    /// Writes quantized K and V vectors for `(seq_id, layer, token_pos)` into the paged slab
    /// (and companion per-page scale slab for `Fp8E4M3` / `Q8_0`) with zero heap allocations.
    /// `k` and `v` each have length `n_kv_heads * head_dim`.
    pub fn write_token_kv(
        &mut self,
        seq_id: SeqId,
        layer: usize,
        token_pos: usize,
        k: &[f32],
        v: &[f32],
        stream: StreamHandle,
    ) -> Result<(), KvError> {
        let expected = self.config.n_kv_heads * self.config.head_dim;
        if k.len() != expected || v.len() != expected {
            return Err(KvError::InvalidDimension(
                "K/V vector length must equal n_kv_heads * head_dim",
            ));
        }
        let page_idx = token_pos / KV_PAGE_TOKENS;
        let slot_in_page = token_pos % KV_PAGE_TOKENS;
        let page = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvError::InvalidSequence(seq_id))?;
            *seq.page_table
                .get(page_idx)
                .ok_or(KvError::InvalidPosition {
                    pos: token_pos,
                    kv_len: seq.page_table.len() * KV_PAGE_TOKENS,
                })?
        };
        if self.slab.is_shared(page) {
            return Err(KvError::InvariantViolation(
                "refusing in-place write to shared radix KV page (call reserve_for_tokens first)",
            ));
        }

        let k_base = self.page_slice_ptr(page, layer, false)?;
        let v_base = self.page_slice_ptr(page, layer, true)?;
        let k_scale_base = self.page_scale_slice_ptr(page, layer, false)?;
        let v_scale_base = self.page_scale_slice_ptr(page, layer, true)?;
        self.write_encoded_slot(k_base, k_scale_base, slot_in_page, k, stream)?;
        self.write_encoded_slot(v_base, v_scale_base, slot_in_page, v, stream)?;
        Ok(())
    }

    /// Writes a contiguous batch of tokens starting at `start_pos` for `(seq_id, layer)`,
    /// coalescing H2D uploads per physical page (up to 16x fewer H2D calls during prefill).
    /// `k_batch` and `v_batch` must have equal length `count * n_kv_heads * head_dim`.
    pub fn write_tokens_kv_batch(
        &mut self,
        seq_id: SeqId,
        layer: usize,
        start_pos: usize,
        k_batch: &[f32],
        v_batch: &[f32],
        stream: StreamHandle,
    ) -> Result<(), KvError> {
        let token_elems = self.config.n_kv_heads * self.config.head_dim;
        if k_batch.len() != v_batch.len() || !k_batch.len().is_multiple_of(token_elems) {
            return Err(KvError::InvalidDimension(
                "K/V batch lengths must match and be a multiple of n_kv_heads * head_dim",
            ));
        }
        let count = k_batch.len() / token_elems;
        if count == 0 {
            return Ok(());
        }
        let end_pos = start_pos + count;
        let first_page_idx = start_pos / KV_PAGE_TOKENS;
        let last_page_idx = (end_pos - 1) / KV_PAGE_TOKENS;
        {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvError::InvalidSequence(seq_id))?;
            if last_page_idx >= seq.page_table.len() {
                return Err(KvError::InvalidPosition {
                    pos: end_pos - 1,
                    kv_len: seq.page_table.len() * KV_PAGE_TOKENS,
                });
            }
            for &page in &seq.page_table[first_page_idx..=last_page_idx] {
                if self.slab.is_shared(page) {
                    return Err(KvError::InvariantViolation(
                        "refusing in-place write to shared radix KV page (call reserve_for_tokens first)",
                    ));
                }
            }
        }

        let mut offset_tok = 0usize;
        while offset_tok < count {
            let pos = start_pos + offset_tok;
            let page_idx = pos / KV_PAGE_TOKENS;
            let slot_in_page = pos % KV_PAGE_TOKENS;
            let chunk = (KV_PAGE_TOKENS - slot_in_page).min(count - offset_tok);
            let page = self.sequences.get(&seq_id).unwrap().page_table[page_idx];

            let k_base = self.page_slice_ptr(page, layer, false)?;
            let v_base = self.page_slice_ptr(page, layer, true)?;
            let k_scale_base = self.page_scale_slice_ptr(page, layer, false)?;
            let v_scale_base = self.page_scale_slice_ptr(page, layer, true)?;

            let k_slice = &k_batch[offset_tok * token_elems..(offset_tok + chunk) * token_elems];
            let v_slice = &v_batch[offset_tok * token_elems..(offset_tok + chunk) * token_elems];
            self.write_encoded_chunk(k_base, k_scale_base, slot_in_page, chunk, k_slice, stream)?;
            self.write_encoded_chunk(v_base, v_scale_base, slot_in_page, chunk, v_slice, stream)?;
            offset_tok += chunk;
        }
        Ok(())
    }

    /// Reads and dequantizes K and V vectors for `(seq_id, layer, token_pos)`.
    pub fn read_token_kv(
        &self,
        seq_id: SeqId,
        layer: usize,
        token_pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), KvError> {
        let total = self.config.n_kv_heads * self.config.head_dim;
        let mut k = vec![0.0f32; total];
        let mut v = vec![0.0f32; total];
        self.read_token_kv_into(seq_id, layer, token_pos, &mut k, &mut v)?;
        Ok((k, v))
    }

    /// Reads and dequantizes K and V vectors for `(seq_id, layer, token_pos)` directly into
    /// caller-owned slices `k_out` and `v_out`.
    pub fn read_token_kv_into(
        &self,
        seq_id: SeqId,
        layer: usize,
        token_pos: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), KvError> {
        let expected = self.config.n_kv_heads * self.config.head_dim;
        if k_out.len() != expected || v_out.len() != expected {
            return Err(KvError::InvalidDimension(
                "K/V output buffer length must equal n_kv_heads * head_dim",
            ));
        }
        let page_idx = token_pos / KV_PAGE_TOKENS;
        let slot_in_page = token_pos % KV_PAGE_TOKENS;
        let page = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvError::InvalidSequence(seq_id))?;
            *seq.page_table
                .get(page_idx)
                .ok_or(KvError::InvalidPosition {
                    pos: token_pos,
                    kv_len: seq.backbone_kv_len,
                })?
        };
        let k_base = self.page_slice_ptr(page, layer, false)?;
        let v_base = self.page_slice_ptr(page, layer, true)?;
        let k_scale_base = self.page_scale_slice_ptr(page, layer, false)?;
        let v_scale_base = self.page_scale_slice_ptr(page, layer, true)?;
        self.read_decoded_slot_into(k_base, k_scale_base, slot_in_page, k_out)?;
        self.read_decoded_slot_into(v_base, v_scale_base, slot_in_page, v_out)?;
        Ok(())
    }

    /// Reads the raw FP16 per-(token, head) scale metadata values for `(seq_id, layer, token_pos)`
    /// (`Ok(None)` for unquantized `Fp16`/`Bf16`).
    pub fn read_token_scales(
        &self,
        seq_id: SeqId,
        layer: usize,
        token_pos: usize,
    ) -> Result<Option<TokenKvScales>, KvError> {
        if !self.config.dtype.has_scale_metadata() {
            return Ok(None);
        }
        let page_idx = token_pos / KV_PAGE_TOKENS;
        let slot_in_page = token_pos % KV_PAGE_TOKENS;
        let page = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvError::InvalidSequence(seq_id))?;
            *seq.page_table
                .get(page_idx)
                .ok_or(KvError::InvalidPosition {
                    pos: token_pos,
                    kv_len: seq.backbone_kv_len,
                })?
        };
        let n_heads = self.config.n_kv_heads;
        let k_sb = self.page_scale_slice_ptr(page, layer, false)?.unwrap();
        let v_sb = self.page_scale_slice_ptr(page, layer, true)?.unwrap();
        let off = slot_in_page * n_heads * 2;
        let mut raw_k = vec![0u8; n_heads * 2];
        let mut raw_v = vec![0u8; n_heads * 2];
        self.backend.copy_d2h_sync(&mut raw_k, k_sb.byte_add(off))?;
        self.backend.copy_d2h_sync(&mut raw_v, v_sb.byte_add(off))?;
        let k_scales = raw_k
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
            .collect();
        let v_scales = raw_v
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
            .collect();
        Ok(Some(TokenKvScales { k_scales, v_scales }))
    }

    fn encode_token_into_scratch(&mut self, src: &[f32]) {
        let n_heads = self.config.n_kv_heads;
        let head_dim = self.config.head_dim;

        match self.config.dtype {
            KvDtype::Fp16 => {
                for &x in src {
                    self.encode_scratch
                        .extend_from_slice(&f32_to_f16(x).to_le_bytes());
                }
            }
            KvDtype::Bf16 => {
                for &x in src {
                    self.encode_scratch
                        .extend_from_slice(&f32_to_bf16(x).to_le_bytes());
                }
            }
            KvDtype::Fp8E4M3 => {
                for h in 0..n_heads {
                    let slice = &src[h * head_dim..(h + 1) * head_dim];
                    let absmax = slice.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                    let scale_f16 = encode_safe_kv_scale_f16(absmax, FP8_E4M3_MAX, true);
                    let inv_scale = if scale_f16 == 0 {
                        0.0f32
                    } else {
                        1.0f32 / f16_to_f32(scale_f16)
                    };
                    self.scale_scratch
                        .extend_from_slice(&scale_f16.to_le_bytes());
                    for &x in slice {
                        self.encode_scratch.push(f32_to_fp8_e4m3(x * inv_scale));
                    }
                }
            }
            KvDtype::Q8_0 => {
                for h in 0..n_heads {
                    let slice = &src[h * head_dim..(h + 1) * head_dim];
                    let absmax = slice.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                    let scale_f16 = encode_safe_kv_scale_f16(absmax, 127.0f32, false);
                    let inv_scale = if scale_f16 == 0 {
                        0.0f32
                    } else {
                        1.0f32 / f16_to_f32(scale_f16)
                    };
                    self.scale_scratch
                        .extend_from_slice(&scale_f16.to_le_bytes());
                    for &x in slice {
                        let q = (x * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                        self.encode_scratch.push(q as u8);
                    }
                }
            }
        }
    }

    fn write_encoded_slot(
        &mut self,
        slice_base: DevicePtr,
        scale_slice_base: Option<DevicePtr>,
        slot_in_page: usize,
        src: &[f32],
        stream: StreamHandle,
    ) -> Result<(), KvError> {
        self.write_encoded_chunk(slice_base, scale_slice_base, slot_in_page, 1, src, stream)
    }

    fn write_encoded_chunk(
        &mut self,
        slice_base: DevicePtr,
        scale_slice_base: Option<DevicePtr>,
        slot_in_page: usize,
        chunk_tokens: usize,
        src: &[f32],
        stream: StreamHandle,
    ) -> Result<(), KvError> {
        let n_heads = self.config.n_kv_heads;
        let head_dim = self.config.head_dim;
        let token_elems = n_heads * head_dim;
        let row_bytes = n_heads * self.config.dtype.head_vec_bytes(head_dim);
        let payload_off = slot_in_page * row_bytes;

        self.encode_scratch.clear();
        self.encode_scratch.reserve(chunk_tokens * row_bytes);
        self.scale_scratch.clear();
        if self.config.dtype.has_scale_metadata() {
            self.scale_scratch.reserve(chunk_tokens * n_heads * 2);
        }

        for t in 0..chunk_tokens {
            let tok_src = &src[t * token_elems..(t + 1) * token_elems];
            self.encode_token_into_scratch(tok_src);
        }

        self.backend.copy_h2d_async(
            slice_base.byte_add(payload_off),
            &self.encode_scratch,
            stream,
        )?;
        if let Some(scale_base) = scale_slice_base {
            let scale_slot_off = slot_in_page * n_heads * 2;
            self.backend.copy_h2d_async(
                scale_base.byte_add(scale_slot_off),
                &self.scale_scratch,
                stream,
            )?;
        }
        Ok(())
    }

    fn read_decoded_slot_into(
        &self,
        slice_base: DevicePtr,
        scale_slice_base: Option<DevicePtr>,
        slot_in_page: usize,
        out: &mut [f32],
    ) -> Result<(), KvError> {
        const STACK_RAW_CAP: usize = 1024;
        const STACK_SCALE_CAP: usize = 64;

        let n_heads = self.config.n_kv_heads;
        let head_dim = self.config.head_dim;
        let row_bytes = n_heads * self.config.dtype.head_vec_bytes(head_dim);
        let payload_off = slot_in_page * row_bytes;

        let mut stack_raw = [0u8; STACK_RAW_CAP];
        let mut heap_raw = Vec::new();
        let raw: &mut [u8] = if row_bytes <= STACK_RAW_CAP {
            &mut stack_raw[..row_bytes]
        } else {
            heap_raw.resize(row_bytes, 0u8);
            &mut heap_raw
        };
        self.backend
            .copy_d2h_sync(raw, slice_base.byte_add(payload_off))?;

        match self.config.dtype {
            KvDtype::Fp16 => {
                for (dst, &pair) in out.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                    *dst = f16_to_f32(u16::from_le_bytes(pair));
                }
            }
            KvDtype::Bf16 => {
                for (dst, &pair) in out.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                    *dst = bf16_to_f32(u16::from_le_bytes(pair));
                }
            }
            KvDtype::Fp8E4M3 | KvDtype::Q8_0 => {
                let scale_base = scale_slice_base.ok_or(KvError::InvariantViolation(
                    "missing quantized KV scale metadata slab",
                ))?;
                let scale_bytes = n_heads * 2;
                let scale_slot_off = slot_in_page * scale_bytes;
                let mut stack_sc = [0u8; STACK_SCALE_CAP];
                let mut heap_sc = Vec::new();
                let scale_raw: &mut [u8] = if scale_bytes <= STACK_SCALE_CAP {
                    &mut stack_sc[..scale_bytes]
                } else {
                    heap_sc.resize(scale_bytes, 0u8);
                    &mut heap_sc
                };
                self.backend
                    .copy_d2h_sync(scale_raw, scale_base.byte_add(scale_slot_off))?;
                for h in 0..n_heads {
                    let scale =
                        f16_to_f32(u16::from_le_bytes([scale_raw[h * 2], scale_raw[h * 2 + 1]]));
                    let row = &raw[h * head_dim..(h + 1) * head_dim];
                    let dst_row = &mut out[h * head_dim..(h + 1) * head_dim];
                    if self.config.dtype == KvDtype::Fp8E4M3 {
                        for (dst, &b) in dst_row.iter_mut().zip(row.iter()) {
                            *dst = fp8_e4m3_to_f32(b) * scale;
                        }
                    } else {
                        for (dst, &b) in dst_row.iter_mut().zip(row.iter()) {
                            *dst = (b as i8) as f32 * scale;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Temporarily lends up to `max_pages` currently free KV pages to the MoE VRAM cache
    /// under [`crate::VramBalancer`] coordination in O(count) with zero heap allocations.
    /// Returns `(pages_lent, bytes_lent)`.
    pub fn lend_free_pages(&mut self, max_pages: usize) -> (usize, u64) {
        let count = self.slab.lend_batch(max_pages);
        let bytes = (count * (self.page_stride_bytes + self.scale_page_stride_bytes)) as u64;
        (count, bytes)
    }

    /// Reclaims up to `max_pages` previously lent pages back into the O(1) KV free slab
    /// with zero heap allocations. Returns `(pages_reclaimed, bytes_reclaimed)`.
    pub fn reclaim_lent_pages(&mut self, max_pages: usize) -> (usize, u64) {
        let count = self.slab.reclaim_batch(max_pages);
        let bytes = (count * (self.page_stride_bytes + self.scale_page_stride_bytes)) as u64;
        (count, bytes)
    }
}

impl<B: KvDeviceBackend> Drop for PagedKvPool<B> {
    fn drop(&mut self) {
        for seq in self.sequences.values() {
            if let Some((pt_ptr, _)) = seq.managed_gpu_ptable {
                let _ = self.backend.free(pt_ptr);
            }
        }
        if let Some(scale_base) = self.scale_slab_base {
            let _ = self.backend.free(scale_base);
        }
        let _ = self.backend.free(self.slab_base);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HostMemoryBackend;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Counting wrapper around `HostMemoryBackend` to assert exact H2D call counts and bytes.
    struct CountingBackend {
        inner: HostMemoryBackend,
        h2d_calls: AtomicU64,
        h2d_bytes: AtomicU64,
    }

    impl CountingBackend {
        fn new() -> Self {
            Self {
                inner: HostMemoryBackend::new(),
                h2d_calls: AtomicU64::new(0),
                h2d_bytes: AtomicU64::new(0),
            }
        }

        fn h2d_calls(&self) -> u64 {
            self.h2d_calls.load(Ordering::Relaxed)
        }

        fn h2d_bytes(&self) -> u64 {
            self.h2d_bytes.load(Ordering::Relaxed)
        }

        fn reset_h2d_counters(&self) {
            self.h2d_calls.store(0, Ordering::Relaxed);
            self.h2d_bytes.store(0, Ordering::Relaxed);
        }
    }

    impl KvDeviceBackend for CountingBackend {
        fn alloc(&self, bytes: usize) -> Result<DevicePtr, KvError> {
            self.inner.alloc(bytes)
        }
        fn free(&self, ptr: DevicePtr) -> Result<(), KvError> {
            self.inner.free(ptr)
        }
        fn copy_d2d_async(
            &self,
            dst: DevicePtr,
            src: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> Result<(), KvError> {
            self.inner.copy_d2d_async(dst, src, bytes, stream)
        }
        fn copy_h2d_async(
            &self,
            dst: DevicePtr,
            src: &[u8],
            stream: StreamHandle,
        ) -> Result<(), KvError> {
            self.h2d_calls.fetch_add(1, Ordering::Relaxed);
            self.h2d_bytes.fetch_add(src.len() as u64, Ordering::Relaxed);
            self.inner.copy_h2d_async(dst, src, stream)
        }
        fn copy_d2h_sync(&self, dst: &mut [u8], src: DevicePtr) -> Result<(), KvError> {
            self.inner.copy_d2h_sync(dst, src)
        }
        fn memset_zero_async(
            &self,
            dst: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> Result<(), KvError> {
            self.inner.memset_zero_async(dst, bytes, stream)
        }
    }

    #[test]
    fn all_four_kv_dtypes_roundtrip_accurately() {
        let backend = Arc::new(HostMemoryBackend::new());
        let n_heads = 2;
        let head_dim = 64;
        let k_src: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| ((i as f32) * 0.137).sin() * 2.5)
            .collect();
        let v_src: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| ((i as f32) * 0.091).cos() * 1.75)
            .collect();

        for (dtype, tol) in [
            (KvDtype::Fp16, 2e-3f32),
            (KvDtype::Bf16, 2e-2f32),
            (KvDtype::Q8_0, 2.5e-2f32),
            (KvDtype::Fp8E4M3, 0.25f32),
        ] {
            let cfg = PagedKvConfig {
                num_attn_layers: 2,
                n_kv_heads: n_heads,
                head_dim,
                dtype,
                max_pages: 8,
            };
            let mut pool = PagedKvPool::new(backend.clone(), cfg).unwrap();
            let seq = SeqId(1);
            pool.create_sequence(seq).unwrap();
            pool.reserve_for_tokens(seq, 20, StreamHandle::DEFAULT)
                .unwrap();
            pool.write_token_kv(seq, 1, 17, &k_src, &v_src, StreamHandle::DEFAULT)
                .unwrap();
            let (k_out, v_out) = pool.read_token_kv(seq, 1, 17).unwrap();
            for i in 0..k_src.len() {
                assert!(
                    (k_out[i] - k_src[i]).abs() <= tol,
                    "{dtype:?} K[{i}] drift: got {} expected {}",
                    k_out[i],
                    k_src[i]
                );
                assert!(
                    (v_out[i] - v_src[i]).abs() <= tol,
                    "{dtype:?} V[{i}] drift: got {} expected {}",
                    v_out[i],
                    v_src[i]
                );
            }
        }
    }

    #[test]
    fn o1_rollback_preserves_netcode_invariant_and_frees_tail_pages() {
        let backend = Arc::new(HostMemoryBackend::new());
        let cfg = PagedKvConfig::qwen4_35b_a3b(16, KvDtype::Fp8E4M3);
        let mut pool = PagedKvPool::new(backend, cfg).unwrap();
        let seq = SeqId(42);
        pool.create_sequence(seq).unwrap();

        // Prefill 30 tokens -> 2 pages allocated; sampled token 100 pending
        let prompt: Vec<i32> = (1..=30).collect();
        pool.reserve_for_tokens(seq, 30, StreamHandle::DEFAULT)
            .unwrap();
        pool.commit_prefill(seq, &prompt, 100).unwrap();
        pool.verify_netcode_invariant(seq).unwrap();
        assert_eq!(pool.stats().allocated_pages, 2);

        // Speculative verify advances by 5 tokens (1 pending + 4 accepted drafts -> kv_len=35 -> 3 pages)
        pool.reserve_for_tokens(seq, 35, StreamHandle::DEFAULT)
            .unwrap();
        pool.commit_decode_step(seq, &[101, 102, 103, 104], 105)
            .unwrap();
        pool.verify_netcode_invariant(seq).unwrap();
        assert_eq!(pool.sequence_view(seq).unwrap().backbone_kv_len, 35);
        assert_eq!(pool.sequence_view(seq).unwrap().committed_tokens.len(), 36);
        assert_eq!(pool.stats().allocated_pages, 3);

        // Rollback to kv_len = 31 (drops page 2 cleanly -> 2 pages remain, committed_tokens.len() == 32)
        let freed = pool.rollback(seq, 31).unwrap();
        assert_eq!(freed, 1);
        pool.verify_netcode_invariant(seq).unwrap();
        let view = pool.sequence_view(seq).unwrap();
        assert_eq!(view.backbone_kv_len, 31);
        assert_eq!(view.committed_tokens.len(), 32);
        assert_eq!(*view.committed_tokens.last().unwrap(), 101);
        assert_eq!(pool.stats().allocated_pages, 2);
        assert_eq!(pool.page_table_sync_stats().pages_recycled, 1);
    }

    #[test]
    fn shared_prefix_tail_triggers_cow_without_mutating_original() {
        let backend = Arc::new(HostMemoryBackend::new());
        for dtype in [KvDtype::Fp16, KvDtype::Fp8E4M3, KvDtype::Q8_0] {
            let cfg = PagedKvConfig {
                num_attn_layers: 1,
                n_kv_heads: 1,
                head_dim: 32,
                dtype,
                max_pages: 8,
            };
            let mut pool = PagedKvPool::new(backend.clone(), cfg).unwrap();

            let seq1 = SeqId(1);
            pool.create_sequence(seq1).unwrap();
            pool.reserve_for_tokens(seq1, 16, StreamHandle::DEFAULT)
                .unwrap();
            let k0 = vec![1.25f32; 32];
            let v0 = vec![-0.75f32; 32];
            pool.write_token_kv(seq1, 0, 0, &k0, &v0, StreamHandle::DEFAULT)
                .unwrap();
            let prefix: Vec<i32> = (10..26).collect();
            pool.commit_prefill(seq1, &prefix, 99).unwrap();
            let shared_page = pool.sequence_view(seq1).unwrap().page_table[0];

            // Attach same page to seq2
            let seq2 = SeqId(2);
            pool.create_sequence(seq2).unwrap();
            pool.attach_shared_prefix(seq2, &prefix, &[shared_page])
                .unwrap();
            assert_eq!(pool.page_refcount(shared_page).unwrap(), 2);

            // Rollback seq2 to 10 tokens (mid-page!) and reserve to 12 -> triggers CoW on shared_page!
            pool.rollback(seq2, 10).unwrap();
            pool.reserve_for_tokens(seq2, 12, StreamHandle::DEFAULT)
                .unwrap();
            assert_eq!(pool.stats().cow_page_copies, 1);
            if dtype.has_scale_metadata() {
                assert_eq!(pool.page_table_sync_stats().cow_scale_copies, 1);
            }
            assert_eq!(pool.page_refcount(shared_page).unwrap(), 1);
            let new_page = pool.sequence_view(seq2).unwrap().page_table[0];
            assert_ne!(new_page, shared_page);

            // Overwriting token 10 on seq2 must NOT corrupt seq1's token 0 or token 10
            let k_new = vec![4.0f32; 32];
            let v_new = vec![-4.0f32; 32];
            pool.write_token_kv(seq2, 0, 10, &k_new, &v_new, StreamHandle::DEFAULT)
                .unwrap();
            let (k1_0, _) = pool.read_token_kv(seq1, 0, 0).unwrap();
            let (k2_0, _) = pool.read_token_kv(seq2, 0, 0).unwrap();
            let (k1_10, _) = pool.read_token_kv(seq1, 0, 10).unwrap();
            assert_eq!(k1_0, k2_0, "{dtype:?} CoW must preserve payload + scale metadata");
            for (&a, &b) in k1_0.iter().zip(k0.iter()) {
                assert!((a - b).abs() <= 0.1, "{dtype:?} mismatch: {a} vs {b}");
            }
            assert_eq!(k1_10, vec![0.0f32; 32]);
        }
        assert_eq!(backend.live_allocated_bytes(), 0);
    }

    #[test]
    fn compact_gpu_page_table_delta_avoids_full_reuploads_across_decode_and_rollback() {
        let backend = Arc::new(CountingBackend::new());
        let cfg = PagedKvConfig::qwen4_35b_a3b(64, KvDtype::Fp8E4M3);
        let mut pool = PagedKvPool::new(backend.clone(), cfg).unwrap();

        let seq = SeqId(7);
        pool.create_sequence(seq).unwrap();
        let gpu_pt = pool.attach_gpu_page_table(seq, 64).unwrap();

        // Prefill 48 tokens (3 pages) -> single 12-byte H2D upload
        let prompt: Vec<i32> = (0..48).collect();
        pool.reserve_for_tokens(seq, 48, StreamHandle::DEFAULT)
            .unwrap();
        let delta0 = pool.pending_page_table_delta(seq).unwrap().unwrap();
        assert_eq!(delta0.start_logical_page, 0);
        assert_eq!(delta0.physical_pages.len(), 3);
        assert_eq!(delta0.byte_len(), 12);

        backend.reset_h2d_counters();
        let up0 = pool
            .sync_managed_page_table(seq, StreamHandle::DEFAULT)
            .unwrap();
        assert_eq!(up0, 12);
        assert_eq!(backend.h2d_calls(), 1);
        assert_eq!(backend.h2d_bytes(), 12);
        assert!(pool.pending_page_table_delta(seq).unwrap().is_none());

        pool.commit_prefill(seq, &prompt, 1000).unwrap();
        pool.verify_netcode_invariant(seq).unwrap();

        // Decode 32 tokens one by one (spanning 2 new pages: page 3 at tok 49, page 4 at tok 65).
        // Only 2 out of 32 steps should trigger a 4-byte H2D upload (30 steps = 0 bytes H2D!).
        backend.reset_h2d_counters();
        for step in 0..32usize {
            let target_len = 49 + step;
            pool.reserve_for_tokens(seq, target_len, StreamHandle::DEFAULT)
                .unwrap();
            let uploaded = pool
                .sync_managed_page_table(seq, StreamHandle::DEFAULT)
                .unwrap();
            if step == 0 || step == 16 {
                assert_eq!(uploaded, 4, "step {step} should upload exactly 4 bytes");
            } else {
                assert_eq!(uploaded, 0, "step {step} must upload 0 bytes");
            }
            pool.commit_decode_step(seq, &[], 2000 + step as i32)
                .unwrap();
            pool.verify_netcode_invariant(seq).unwrap();
        }
        assert_eq!(backend.h2d_calls(), 2);
        assert_eq!(backend.h2d_bytes(), 8);

        // Verify device mirror matches host page_table byte-for-byte
        let host_pt = pool.sequence_view(seq).unwrap().page_table.to_vec();
        let mut dev_raw = vec![0u8; host_pt.len() * 4];
        backend.copy_d2h_sync(&mut dev_raw, gpu_pt).unwrap();
        for (i, &PageId(expected)) in host_pt.iter().enumerate() {
            let got = u32::from_le_bytes(dev_raw[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(got, expected, "GPU page_table[{i}] mismatch");
        }

        // Rollback from 80 -> 49 tokens (drops 1 page): MUST require 0 H2D bytes!
        backend.reset_h2d_counters();
        let freed = pool.rollback(seq, 49).unwrap();
        assert_eq!(freed, 1);
        pool.verify_netcode_invariant(seq).unwrap();
        assert_eq!(
            pool.sync_managed_page_table(seq, StreamHandle::DEFAULT)
                .unwrap(),
            0
        );
        assert_eq!(backend.h2d_calls(), 0);

        // Re-grow to 66 tokens -> allocates 1 new page at slot 4 -> ONLY 4 bytes H2D!
        pool.reserve_for_tokens(seq, 66, StreamHandle::DEFAULT)
            .unwrap();
        let up_regrow = pool
            .sync_managed_page_table(seq, StreamHandle::DEFAULT)
            .unwrap();
        assert_eq!(up_regrow, 4);
        assert_eq!(backend.h2d_calls(), 1);

        let sync_stats = pool.page_table_sync_stats();
        assert_eq!(sync_stats.delta_uploads, 4); // prefill(12B) + 2 decode(4B) + regrow(4B)
        assert_eq!(sync_stats.delta_bytes_uploaded, 24);
        assert!(sync_stats.skipped_clean_syncs >= 31);
        assert!(sync_stats.full_table_bytes_avoided > 500);

        // Verify device mirror still matches host page_table exactly after rollback + regrow
        let host_pt2 = pool.sequence_view(seq).unwrap().page_table.to_vec();
        let mut dev_raw2 = vec![0u8; host_pt2.len() * 4];
        backend.copy_d2h_sync(&mut dev_raw2, gpu_pt).unwrap();
        for (i, &PageId(expected)) in host_pt2.iter().enumerate() {
            let got = u32::from_le_bytes(dev_raw2[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(got, expected, "GPU page_table[{i}] mismatch after regrow");
        }

        drop(pool);
        assert_eq!(backend.inner.live_allocated_bytes(), 0);
    }

    #[test]
    fn o1_slab_recycling_and_moe_lending_under_churn() {
        let backend = Arc::new(HostMemoryBackend::new());
        let cfg = PagedKvConfig::qwen4_35b_a3b(32, KvDtype::Q8_0);
        let mut pool = PagedKvPool::new(backend.clone(), cfg).unwrap();

        // Churn 200 sequence lifecycles + rollbacks + MoE lending/reclaiming
        for round in 0..200u64 {
            let seq = SeqId(round + 1);
            pool.create_sequence(seq).unwrap();
            pool.reserve_for_tokens(seq, 64, StreamHandle::DEFAULT)
                .unwrap();
            let prompt: Vec<i32> = (0..64).collect();
            pool.commit_prefill(seq, &prompt, 777).unwrap();
            pool.verify_netcode_invariant(seq).unwrap();

            // Lend 16 idle pages to MoE cache, verify lent pages cannot be pinned
            let (lent, lent_bytes) = pool.lend_free_pages(16);
            assert_eq!(lent, 16);
            assert_eq!(
                lent_bytes,
                (16 * (cfg.page_stride_bytes().unwrap() + cfg.scale_page_stride_bytes().unwrap()))
                    as u64
            );
            assert_eq!(pool.stats().active_capacity_pages, 16);
            assert_eq!(pool.stats().free_pages, 12);

            // Rollback half of sequence and immediately recycle those 2 pages on next reserve
            let freed = pool.rollback(seq, 32).unwrap();
            assert_eq!(freed, 2);
            pool.verify_netcode_invariant(seq).unwrap();
            assert_eq!(pool.stats().free_pages, 14);

            // Reclaim all lent pages and tear down sequence
            let (reclaimed, _) = pool.reclaim_lent_pages(32);
            assert_eq!(reclaimed, 16);
            assert_eq!(pool.stats().active_capacity_pages, 32);

            pool.remove_sequence(seq).unwrap();
            assert_eq!(pool.stats().allocated_pages, 0);
            assert_eq!(pool.stats().free_pages, 32);
        }

        // Every round freed 2 pages on rollback + 2 on remove_sequence = 800 recycled pages!
        assert_eq!(pool.page_table_sync_stats().pages_recycled, 800);
        drop(pool);
        assert_eq!(backend.live_allocated_bytes(), 0);
    }

    #[test]
    fn fp8_and_q8_0_double_effective_context_and_preserve_sub_1e3_attention_delta_vs_fp16() {
        let backend = Arc::new(HostMemoryBackend::new());

        // 1. Verify ~2x effective context length on Qwen4-35B-A3B geometry
        let budget = 256 * 1024 * 1024; // 256 MiB KV budget
        let fp16_cfg = PagedKvConfig::qwen4_35b_a3b(1, KvDtype::Fp16);
        let fp8_cfg = PagedKvConfig::qwen4_35b_a3b(1, KvDtype::Fp8E4M3);
        let q8_cfg = PagedKvConfig::qwen4_35b_a3b(1, KvDtype::Q8_0);

        let fp16_pages = fp16_cfg.max_pages_for_vram_budget(budget).unwrap();
        let fp8_pages = fp8_cfg.max_pages_for_vram_budget(budget).unwrap();
        let q8_pages = q8_cfg.max_pages_for_vram_budget(budget).unwrap();
        assert_eq!(fp8_cfg.scale_layout().unwrap().payload_compression_ratio(), 2.0);
        assert_eq!(q8_cfg.scale_layout().unwrap().payload_compression_ratio(), 2.0);
        assert!(
            fp8_cfg.scale_layout().unwrap().context_length_multiplier() >= 1.98,
            "expected ~2x FP8 context length multiplier, got {}",
            fp8_cfg.scale_layout().unwrap().context_length_multiplier()
        );
        assert!(
            q8_cfg.scale_layout().unwrap().context_length_multiplier() >= 1.98,
            "expected ~2x Q8_0 context length multiplier, got {}",
            q8_cfg.scale_layout().unwrap().context_length_multiplier()
        );
        assert!(fp8_pages * 100 >= fp16_pages * 198);
        assert!(q8_pages * 100 >= fp16_pages * 198);

        // 2. Verify realistic Qwen4 attention output & score logit delta <= 1e-3 vs FP16 KV
        //    (n_kv_heads=2, head_dim=256, kv_len=128 tokens = 8 pages, batched page writes)
        let n_kv = 2usize;
        let head_dim = 256usize;
        let kv_len = 128usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // Deterministic pseudo-normal activations (RMS ~ 0.12, realistic post-QK-RMSNorm projections)
        let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_norm = || -> f32 {
            // Box-Muller-like sum of 6 uniforms -> smooth zero-mean Gaussian approximation
            let mut s = 0.0f32;
            for _ in 0..6 {
                rng_state = rng_state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((rng_state >> 40) as f32) * (1.0 / 16_777_216.0);
                s += u - 0.5;
            }
            s * 0.16
        };

        let q: Vec<f32> = (0..n_kv * head_dim).map(|_| next_norm()).collect();
        let k_all: Vec<f32> = (0..kv_len * n_kv * head_dim).map(|_| next_norm()).collect();
        let v_all: Vec<f32> = (0..kv_len * n_kv * head_dim).map(|_| next_norm()).collect();

        let eval_attn = |dtype: KvDtype| -> (Vec<f32>, Vec<f32>) {
            let cfg = PagedKvConfig {
                num_attn_layers: 1,
                n_kv_heads: n_kv,
                head_dim,
                dtype,
                max_pages: 16,
            };
            let mut pool = PagedKvPool::new(backend.clone(), cfg).unwrap();
            let seq = SeqId(1);
            pool.create_sequence(seq).unwrap();
            pool.reserve_for_tokens(seq, kv_len, StreamHandle::DEFAULT)
                .unwrap();
            pool.write_tokens_kv_batch(seq, 0, 0, &k_all, &v_all, StreamHandle::DEFAULT)
                .unwrap();
            let prompt: Vec<i32> = (0..kv_len as i32).collect();
            pool.commit_prefill(seq, &prompt, 999).unwrap();
            pool.verify_netcode_invariant(seq).unwrap();

            let mut all_scores = Vec::with_capacity(n_kv * kv_len);
            let mut out = vec![0.0f32; n_kv * head_dim];
            let mut k_buf = vec![0.0f32; n_kv * head_dim];
            let mut v_buf = vec![0.0f32; n_kv * head_dim];

            for h in 0..n_kv {
                let mut scores = vec![0.0f32; kv_len];
                let mut vs = vec![0.0f32; kv_len * head_dim];
                for pos in 0..kv_len {
                    pool.read_token_kv_into(seq, 0, pos, &mut k_buf, &mut v_buf)
                        .unwrap();
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[h * head_dim + d] * k_buf[h * head_dim + d];
                    }
                    scores[pos] = dot * scale;
                    vs[pos * head_dim..(pos + 1) * head_dim]
                        .copy_from_slice(&v_buf[h * head_dim..(h + 1) * head_dim]);
                }
                all_scores.extend_from_slice(&scores);
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                let mut probs = vec![0.0f32; kv_len];
                for (p, &s) in probs.iter_mut().zip(scores.iter()) {
                    let e = (s - mx).exp();
                    *p = e;
                    sum += e;
                }
                for pos in 0..kv_len {
                    let w = probs[pos] / sum;
                    for d in 0..head_dim {
                        out[h * head_dim + d] += w * vs[pos * head_dim + d];
                    }
                }
            }
            (all_scores, out)
        };

        let (scores_fp16, out_fp16) = eval_attn(KvDtype::Fp16);
        let (scores_q8, out_q8) = eval_attn(KvDtype::Q8_0);
        let (scores_fp8, out_fp8) = eval_attn(KvDtype::Fp8E4M3);

        let max_score_q8 = scores_fp16
            .iter()
            .zip(scores_q8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_out_q8 = out_fp16
            .iter()
            .zip(out_q8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_score_fp8 = scores_fp16
            .iter()
            .zip(scores_fp8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_out_fp8 = out_fp16
            .iter()
            .zip(out_fp8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        eprintln!(
            "[paged_pool] Qwen4 128-tok delta vs FP16: Q8_0 score={max_score_q8:.3e} out={max_out_q8:.3e} | FP8_E4M3 score={max_score_fp8:.3e} out={max_out_fp8:.3e} | ctx_mult={:.4}x",
            fp8_cfg.scale_layout().unwrap().context_length_multiplier()
        );
        assert!(
            max_score_q8 <= 1e-3 && max_out_q8 <= 1e-3,
            "Q8_0 delta vs FP16 exceeded 1e-3: score={max_score_q8:.6e}, out={max_out_q8:.6e}"
        );
        assert!(
            max_score_fp8 <= 1e-3 && max_out_fp8 <= 1e-3,
            "FP8_E4M3 delta vs FP16 exceeded 1e-3: score={max_score_fp8:.6e}, out={max_out_fp8:.6e}"
        );
        assert_eq!(backend.live_allocated_bytes(), 0);
    }

    #[test]
    fn cow_tail_and_batched_prefill_emit_minimal_h2d_deltas() {
        let backend = Arc::new(CountingBackend::new());
        let cfg = PagedKvConfig {
            num_attn_layers: 1,
            n_kv_heads: 2,
            head_dim: 64,
            dtype: KvDtype::Fp8E4M3,
            max_pages: 16,
        };
        let mut pool = PagedKvPool::new(backend.clone(), cfg).unwrap();

        let seq1 = SeqId(1);
        pool.create_sequence(seq1).unwrap();
        pool.reserve_for_tokens(seq1, 48, StreamHandle::DEFAULT)
            .unwrap();
        let batch_k = vec![0.25f32; 48 * 128];
        let batch_v = vec![-0.25f32; 48 * 128];
        backend.reset_h2d_counters();
        pool.write_tokens_kv_batch(seq1, 0, 0, &batch_k, &batch_v, StreamHandle::DEFAULT)
            .unwrap();
        // 3 pages x (K payload + K scales + V payload + V scales) = 12 H2D calls (16x fewer than 192!)
        assert_eq!(backend.h2d_calls(), 12);
        let p1: Vec<i32> = (0..48).collect();
        pool.commit_prefill(seq1, &p1, 900).unwrap();
        let shared = pool.sequence_view(seq1).unwrap().page_table.to_vec();

        // Attach 3-page shared prefix to seq2, sync once, rollback mid-page, then CoW + append 1 page
        let seq2 = SeqId(2);
        pool.create_sequence(seq2).unwrap();
        let pt2 = pool.attach_gpu_page_table(seq2, 16).unwrap();
        pool.attach_shared_prefix(seq2, &p1, &shared).unwrap();
        assert_eq!(
            pool.sync_managed_page_table(seq2, StreamHandle::DEFAULT)
                .unwrap(),
            12
        );
        pool.rollback(seq2, 40).unwrap(); // mid-page 2 (still 3 pages)
        backend.reset_h2d_counters();
        pool.reserve_for_tokens(seq2, 50, StreamHandle::DEFAULT)
            .unwrap(); // CoW page 2 + append page 3 -> ONLY logical pages [2..4) dirty (8 bytes!)
        let delta = pool.pending_page_table_delta(seq2).unwrap().unwrap();
        assert_eq!(delta.start_logical_page, 2);
        assert_eq!(delta.byte_offset(), 8);
        assert_eq!(delta.byte_len(), 8);
        let uploaded = pool
            .sync_managed_page_table(seq2, StreamHandle::DEFAULT)
            .unwrap();
        assert_eq!(uploaded, 8);
        assert_eq!(backend.h2d_calls(), 1);
        assert_eq!(backend.h2d_bytes(), 8);

        // Verify device mirror matches host page table across all 4 pages
        let host = pool.sequence_view(seq2).unwrap().page_table.to_vec();
        let mut dev = vec![0u8; host.len() * 4];
        backend.copy_d2h_sync(&mut dev, pt2).unwrap();
        for (i, &PageId(exp)) in host.iter().enumerate() {
            let got = u32::from_le_bytes(dev[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(got, exp);
        }
        drop(pool);
        assert_eq!(backend.inner.live_allocated_bytes(), 0);
    }

    #[test]
    fn scale_metadata_avoids_peak_clipping_and_subnormal_collapse() {
        let backend = Arc::new(HostMemoryBackend::new());
        for dtype in [KvDtype::Fp8E4M3, KvDtype::Q8_0] {
            let cfg = PagedKvConfig {
                num_attn_layers: 1,
                n_kv_heads: 2,
                head_dim: 64,
                dtype,
                max_pages: 4,
            };
            let mut pool = PagedKvPool::new(backend.clone(), cfg).unwrap();
            let seq = SeqId(99);
            pool.create_sequence(seq).unwrap();
            pool.reserve_for_tokens(seq, 16, StreamHandle::DEFAULT)
                .unwrap();

            // Tiny-magnitude head 0 (testing subnormal scale guard) + larger head 1
            let mut k = vec![0.0f32; 128];
            let mut v = vec![0.0f32; 128];
            for d in 0..64 {
                k[d] = ((d as f32) - 31.5) * 1e-4; // absmax ~ 3.15e-3
                k[64 + d] = ((d as f32) - 31.5) * 0.08; // absmax ~ 2.52
                v[d] = ((d as f32) - 31.5) * 2e-4;
                v[64 + d] = ((d as f32) - 31.5) * 0.05;
            }
            pool.write_token_kv(seq, 0, 0, &k, &v, StreamHandle::DEFAULT)
                .unwrap();
            let scales = pool.read_token_scales(seq, 0, 0).unwrap().unwrap();
            assert!(
                scales.k_scales[0] > 0.0
                    && scales.k_scales[1] > 0.0
                    && scales.v_scales[0] > 0.0
                    && scales.v_scales[1] > 0.0
            );
            if dtype == KvDtype::Fp8E4M3 {
                assert!(
                    scales.k_scales[0] >= FP16_MIN_NORMAL,
                    "FP8 scale should avoid FP16 subnormal collapse: got {}",
                    scales.k_scales[0]
                );
            }
            let (rk, rv) = pool.read_token_kv(seq, 0, 0).unwrap();
            for d in 0..64 {
                assert!((rk[d] - k[d]).abs() <= 3e-4, "{dtype:?} tiny K[{d}] drift");
                assert!((rv[d] - v[d]).abs() <= 6e-4, "{dtype:?} tiny V[{d}] drift");
            }
        }
        assert_eq!(backend.live_allocated_bytes(), 0);
    }
}
