//! 16-token paged KV allocator supporting `Fp16`, `Bf16`, `Fp8E4M3`, and `Q8_0`
//! with Copy-on-Write shared prefix pages and strict `O(1)` rollback maintaining
//! the `oflo-netcode` invariant `committed_tokens.len() == backbone_kv_len + 1`.

use crate::{
    align_up, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3, fp8_e4m3_to_f32,
    DevicePtr, KvDeviceBackend, KvError, SeqId, StreamHandle, FP8_E4M3_MAX,
};
use std::collections::HashMap;
use std::sync::Arc;

/// Number of tokens stored in each physical KV page.
pub const KV_PAGE_TOKENS: usize = 16;

/// Physical KV page identifier inside a [`PagedKvPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct PageId(pub u32);

/// Supported KV cache quantization / storage formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvDtype {
    Fp16,
    Bf16,
    /// OCP FP8 E4M3FN with per-(token, head) FP16 scale table at the tail of each page slice.
    Fp8E4M3,
    /// Block-32 symmetric 8-bit integer (`[f16 scale, 32 x i8]` = 34 B/32 elems, GGUF `Q8_0`).
    Q8_0,
}

impl KvDtype {
    /// Storage bytes for one `(layer, K or V)` 16-token page slice, 64-byte aligned.
    pub fn slice_bytes(self, n_kv_heads: usize, head_dim: usize) -> Result<usize, KvError> {
        if n_kv_heads == 0 || head_dim == 0 {
            return Err(KvError::InvalidDimension(
                "n_kv_heads and head_dim must be non-zero",
            ));
        }
        let raw = match self {
            Self::Fp16 | Self::Bf16 => KV_PAGE_TOKENS * n_kv_heads * head_dim * 2,
            Self::Fp8E4M3 => {
                // Contiguous [16, n_kv_heads, head_dim] u8 payload + [16, n_kv_heads] u16 scales
                let payload = align_up(KV_PAGE_TOKENS * n_kv_heads * head_dim, 16);
                let scales = KV_PAGE_TOKENS * n_kv_heads * 2;
                payload + scales
            }
            Self::Q8_0 => {
                if !head_dim.is_multiple_of(32) {
                    return Err(KvError::InvalidDimension(
                        "Q8_0 KV requires head_dim divisible by 32",
                    ));
                }
                let blocks_per_head = head_dim / 32;
                KV_PAGE_TOKENS * n_kv_heads * blocks_per_head * 34
            }
        };
        Ok(align_up(raw, 64))
    }

    /// Bytes per single `(token, head)` vector inside its payload region.
    #[inline]
    pub fn head_vec_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::Fp16 | Self::Bf16 => head_dim * 2,
            Self::Fp8E4M3 => head_dim,
            Self::Q8_0 => (head_dim / 32) * 34,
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

    /// Total bytes per physical page across K + V and all attention layers (256-byte aligned).
    pub fn page_stride_bytes(&self) -> Result<usize, KvError> {
        if self.num_attn_layers == 0 || self.max_pages == 0 {
            return Err(KvError::InvalidDimension(
                "num_attn_layers and max_pages must be non-zero",
            ));
        }
        let slice = self.dtype.slice_bytes(self.n_kv_heads, self.head_dim)?;
        Ok(align_up(self.num_attn_layers * 2 * slice, 256))
    }

    /// Total backing device allocation bytes for `max_pages`.
    pub fn total_pool_bytes(&self) -> Result<usize, KvError> {
        Ok(self.page_stride_bytes()? * self.max_pages)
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

#[derive(Debug, Clone)]
struct SequenceKv {
    committed_tokens: Vec<i32>,
    backbone_kv_len: usize,
    page_table: Vec<PageId>,
}

/// 16-token paged KV cache pool with CoW refcounting, O(1) rollback, and dynamic capacity bounds.
pub struct PagedKvPool<B: KvDeviceBackend> {
    backend: Arc<B>,
    config: PagedKvConfig,
    slab_base: DevicePtr,
    slice_bytes: usize,
    page_stride_bytes: usize,
    page_refcounts: Vec<u32>,
    free_pages: Vec<PageId>,
    /// Pages currently lent to MoE cache via `VramBalancer` (must stay unallocated while lent).
    lent_pages: Vec<PageId>,
    sequences: HashMap<SeqId, SequenceKv>,
    cow_page_copies: u64,
    rollbacks_executed: u64,
}

impl<B: KvDeviceBackend> PagedKvPool<B> {
    pub fn new(backend: Arc<B>, config: PagedKvConfig) -> Result<Self, KvError> {
        let slice_bytes = config.dtype.slice_bytes(config.n_kv_heads, config.head_dim)?;
        let page_stride_bytes = config.page_stride_bytes()?;
        let total_bytes = page_stride_bytes
            .checked_mul(config.max_pages)
            .ok_or(KvError::InvalidDimension("KV pool byte size overflow"))?;
        let slab_base = backend.alloc(total_bytes)?;

        // LIFO stack with lowest page IDs popped first for cache locality
        let mut free_pages = Vec::with_capacity(config.max_pages);
        for id in (0..config.max_pages as u32).rev() {
            free_pages.push(PageId(id));
        }

        Ok(Self {
            backend,
            config,
            slab_base,
            slice_bytes,
            page_stride_bytes,
            page_refcounts: vec![0; config.max_pages],
            free_pages,
            lent_pages: Vec::new(),
            sequences: HashMap::new(),
            cow_page_copies: 0,
            rollbacks_executed: 0,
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

    #[inline]
    pub fn page_stride_bytes(&self) -> usize {
        self.page_stride_bytes
    }

    #[inline]
    pub fn stats(&self) -> PagedKvStats {
        let active_capacity = self.config.max_pages - self.lent_pages.len();
        let free = self.free_pages.len();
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

    /// Returns the device pointer for `(page, layer, is_value)` inside the contiguous KV slab.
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

    #[inline]
    pub fn page_refcount(&self, page: PageId) -> Result<u32, KvError> {
        self.page_refcounts
            .get(page.0 as usize)
            .copied()
            .ok_or(KvError::InvalidPage(page))
    }

    /// Increments refcount on a live physical page (used by `RadixPrefixTree`).
    pub fn pin_page(&mut self, page: PageId) -> Result<u32, KvError> {
        let rc = self
            .page_refcounts
            .get_mut(page.0 as usize)
            .ok_or(KvError::InvalidPage(page))?;
        if *rc == 0 {
            return Err(KvError::InvariantViolation("cannot pin an unallocated page"));
        }
        *rc += 1;
        Ok(*rc)
    }

    /// Decrements refcount on a page; returns it to `free_pages` if refcount reaches 0.
    pub fn unpin_page(&mut self, page: PageId) -> Result<u32, KvError> {
        let idx = page.0 as usize;
        let rc = self
            .page_refcounts
            .get_mut(idx)
            .ok_or(KvError::InvalidPage(page))?;
        if *rc == 0 {
            return Err(KvError::InvariantViolation(
                "double release of KV page (refcount already 0)",
            ));
        }
        *rc -= 1;
        let remaining = *rc;
        if remaining == 0 {
            self.free_pages.push(page);
        }
        Ok(remaining)
    }

    fn alloc_page(&mut self) -> Result<PageId, KvError> {
        let page = self.free_pages.pop().ok_or(KvError::OutOfPages {
            requested: 1,
            available: 0,
        })?;
        self.page_refcounts[page.0 as usize] = 1;
        Ok(page)
    }

    pub fn create_sequence(&mut self, seq_id: SeqId) -> Result<(), KvError> {
        if self.sequences.contains_key(&seq_id) {
            return Err(KvError::SequenceAlreadyExists(seq_id));
        }
        self.sequences.insert(
            seq_id,
            SequenceKv {
                committed_tokens: Vec::new(),
                backbone_kv_len: 0,
                page_table: Vec::new(),
            },
        );
        Ok(())
    }

    pub fn remove_sequence(&mut self, seq_id: SeqId) -> Result<(), KvError> {
        let seq = self
            .sequences
            .remove(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        for page in seq.page_table {
            self.unpin_page(page)?;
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

    /// Attaches shared full-page radix prefix pages to a freshly created empty sequence.
    /// Increments refcounts on every shared page (zero device copy!).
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
            if let Err(err) = self.pin_page(p) {
                for &prev in &shared_pages[..i] {
                    let _ = self.unpin_page(prev);
                }
                return Err(err);
            }
        }
        let seq = self.sequences.get_mut(&seq_id).unwrap();
        seq.page_table.extend_from_slice(shared_pages);
        seq.committed_tokens.extend_from_slice(prefix_tokens);
        seq.backbone_kv_len = expected_tokens;
        Ok(())
    }

    /// Ensures the sequence has private writable capacity up to `target_kv_len` tokens.
    ///
    /// Performs Copy-on-Write if the current partial tail page is shared (`refcount > 1`)
    /// so shared radix pages are never mutated.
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
            if let Some(tail_page) = tail_page_opt {
                self.page_refcounts[tail_page.0 as usize] > 1
            } else {
                false
            }
        } else {
            false
        };

        let needed_pages = target_kv_len.div_ceil(KV_PAGE_TOKENS);
        let extra_pages = needed_pages.saturating_sub(cur_pages);
        let total_alloc = extra_pages + usize::from(needs_cow_tail);
        if total_alloc > self.free_pages.len() {
            return Err(KvError::OutOfPages {
                requested: total_alloc,
                available: self.free_pages.len(),
            });
        }

        if needs_cow_tail {
            let old_tail = tail_page_opt.unwrap();
            let new_tail = self.alloc_page()?;
            let src_ptr = self
                .slab_base
                .byte_add(old_tail.0 as usize * self.page_stride_bytes);
            let dst_ptr = self
                .slab_base
                .byte_add(new_tail.0 as usize * self.page_stride_bytes);
            self.backend
                .copy_d2d_async(dst_ptr, src_ptr, self.page_stride_bytes, stream)?;
            self.unpin_page(old_tail)?;
            let seq = self.sequences.get_mut(&seq_id).unwrap();
            *seq.page_table.last_mut().unwrap() = new_tail;
            self.cow_page_copies += 1;
        }

        if extra_pages > 0 {
            let mut allocated = Vec::with_capacity(extra_pages);
            for _ in 0..extra_pages {
                allocated.push(self.alloc_page()?);
            }
            let seq = self.sequences.get_mut(&seq_id).unwrap();
            seq.page_table.extend_from_slice(&allocated);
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

    /// `O(1)` amortized sequence rollback to `new_kv_len`.
    ///
    /// Releases trailing physical pages past `ceil(new_kv_len / 16)` in O(freed_pages),
    /// truncates `committed_tokens` to `new_kv_len + 1` (preserving the exact invariant
    /// `committed_tokens.len() == backbone_kv_len + 1`), and leaves all prefix pages untouched.
    /// Returns the number of physical pages unpinned/freed.
    pub fn rollback(&mut self, seq_id: SeqId, new_kv_len: usize) -> Result<usize, KvError> {
        let to_release: Vec<PageId> = {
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
            let released = if seq.page_table.len() > keep_pages {
                seq.page_table.split_off(keep_pages)
            } else {
                Vec::new()
            };
            seq.backbone_kv_len = new_kv_len;
            if seq.committed_tokens.len() > new_kv_len + 1 {
                seq.committed_tokens.truncate(new_kv_len + 1);
            }
            released
        };

        let released_count = to_release.len();
        for page in to_release {
            self.unpin_page(page)?;
        }
        self.rollbacks_executed += 1;
        Ok(released_count)
    }

    /// Writes quantized K and V vectors for `(seq_id, layer, token_pos)` into the paged slab.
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
        if self.page_refcounts[page.0 as usize] > 1 {
            return Err(KvError::InvariantViolation(
                "refusing in-place write to shared radix KV page (call reserve_for_tokens first)",
            ));
        }

        let k_base = self.page_slice_ptr(page, layer, false)?;
        let v_base = self.page_slice_ptr(page, layer, true)?;
        self.write_encoded_slot(k_base, slot_in_page, k, stream)?;
        self.write_encoded_slot(v_base, slot_in_page, v, stream)?;
        Ok(())
    }

    /// Reads and dequantizes K and V vectors for `(seq_id, layer, token_pos)`.
    pub fn read_token_kv(
        &self,
        seq_id: SeqId,
        layer: usize,
        token_pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), KvError> {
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
        let k = self.read_decoded_slot(k_base, slot_in_page)?;
        let v = self.read_decoded_slot(v_base, slot_in_page)?;
        Ok((k, v))
    }

    fn write_encoded_slot(
        &self,
        slice_base: DevicePtr,
        slot_in_page: usize,
        src: &[f32],
        stream: StreamHandle,
    ) -> Result<(), KvError> {
        let n_heads = self.config.n_kv_heads;
        let head_dim = self.config.head_dim;
        let row_bytes = n_heads * self.config.dtype.head_vec_bytes(head_dim);
        let payload_off = slot_in_page * row_bytes;

        match self.config.dtype {
            KvDtype::Fp16 => {
                let mut buf = Vec::with_capacity(row_bytes);
                for &x in src {
                    buf.extend_from_slice(&f32_to_f16(x).to_le_bytes());
                }
                self.backend
                    .copy_h2d_async(slice_base.byte_add(payload_off), &buf, stream)
            }
            KvDtype::Bf16 => {
                let mut buf = Vec::with_capacity(row_bytes);
                for &x in src {
                    buf.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
                }
                self.backend
                    .copy_h2d_async(slice_base.byte_add(payload_off), &buf, stream)
            }
            KvDtype::Fp8E4M3 => {
                let mut payload = Vec::with_capacity(row_bytes);
                let mut scales = Vec::with_capacity(n_heads * 2);
                for h in 0..n_heads {
                    let slice = &src[h * head_dim..(h + 1) * head_dim];
                    let absmax = slice.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                    let scale_f16 = if absmax == 0.0 {
                        0u16
                    } else {
                        f32_to_f16((absmax / FP8_E4M3_MAX).max(1e-7))
                    };
                    let inv_scale = if scale_f16 == 0 {
                        0.0f32
                    } else {
                        1.0f32 / f16_to_f32(scale_f16)
                    };
                    scales.extend_from_slice(&scale_f16.to_le_bytes());
                    for &x in slice {
                        payload.push(f32_to_fp8_e4m3(x * inv_scale));
                    }
                }
                self.backend
                    .copy_h2d_async(slice_base.byte_add(payload_off), &payload, stream)?;
                let scales_table_off = align_up(KV_PAGE_TOKENS * n_heads * head_dim, 16);
                let scale_slot_off = scales_table_off + slot_in_page * n_heads * 2;
                self.backend
                    .copy_h2d_async(slice_base.byte_add(scale_slot_off), &scales, stream)
            }
            KvDtype::Q8_0 => {
                let mut buf = Vec::with_capacity(row_bytes);
                for block in src.as_chunks::<32>().0 {
                    let absmax = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                    let d = absmax / 127.0f32;
                    let d_f16 = f32_to_f16(d);
                    let d_actual = f16_to_f32(d_f16);
                    let inv_d = if d_actual == 0.0 { 0.0 } else { 1.0 / d_actual };
                    buf.extend_from_slice(&d_f16.to_le_bytes());
                    for &x in block {
                        let q = (x * inv_d).round().clamp(-127.0, 127.0) as i8;
                        buf.push(q as u8);
                    }
                }
                self.backend
                    .copy_h2d_async(slice_base.byte_add(payload_off), &buf, stream)
            }
        }
    }

    fn read_decoded_slot(
        &self,
        slice_base: DevicePtr,
        slot_in_page: usize,
    ) -> Result<Vec<f32>, KvError> {
        let n_heads = self.config.n_kv_heads;
        let head_dim = self.config.head_dim;
        let total = n_heads * head_dim;
        let row_bytes = n_heads * self.config.dtype.head_vec_bytes(head_dim);
        let payload_off = slot_in_page * row_bytes;
        let mut raw = vec![0u8; row_bytes];
        self.backend
            .copy_d2h_sync(&mut raw, slice_base.byte_add(payload_off))?;

        let mut out = Vec::with_capacity(total);
        match self.config.dtype {
            KvDtype::Fp16 => {
                for &pair in raw.as_chunks::<2>().0 {
                    out.push(f16_to_f32(u16::from_le_bytes(pair)));
                }
            }
            KvDtype::Bf16 => {
                for &pair in raw.as_chunks::<2>().0 {
                    out.push(bf16_to_f32(u16::from_le_bytes(pair)));
                }
            }
            KvDtype::Fp8E4M3 => {
                let scales_table_off = align_up(KV_PAGE_TOKENS * n_heads * head_dim, 16);
                let scale_slot_off = scales_table_off + slot_in_page * n_heads * 2;
                let mut scale_raw = vec![0u8; n_heads * 2];
                self.backend
                    .copy_d2h_sync(&mut scale_raw, slice_base.byte_add(scale_slot_off))?;
                for h in 0..n_heads {
                    let scale =
                        f16_to_f32(u16::from_le_bytes([scale_raw[h * 2], scale_raw[h * 2 + 1]]));
                    let row = &raw[h * head_dim..(h + 1) * head_dim];
                    for &b in row {
                        out.push(fp8_e4m3_to_f32(b) * scale);
                    }
                }
            }
            KvDtype::Q8_0 => {
                for blk in raw.as_chunks::<34>().0 {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for &q in &blk[2..34] {
                        out.push((q as i8) as f32 * d);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Temporarily lends up to `max_pages` currently free KV pages to the MoE VRAM cache
    /// under [`crate::VramBalancer`] coordination. Returns `(pages_lent, bytes_lent)`.
    pub fn lend_free_pages(&mut self, max_pages: usize) -> (usize, u64) {
        let count = max_pages.min(self.free_pages.len());
        for _ in 0..count {
            if let Some(p) = self.free_pages.pop() {
                self.lent_pages.push(p);
            }
        }
        (count, (count * self.page_stride_bytes) as u64)
    }

    /// Reclaims up to `max_pages` previously lent pages back into the KV free list.
    /// Returns `(pages_reclaimed, bytes_reclaimed)`.
    pub fn reclaim_lent_pages(&mut self, max_pages: usize) -> (usize, u64) {
        let count = max_pages.min(self.lent_pages.len());
        for _ in 0..count {
            if let Some(p) = self.lent_pages.pop() {
                self.free_pages.push(p);
            }
        }
        (count, (count * self.page_stride_bytes) as u64)
    }
}

impl<B: KvDeviceBackend> Drop for PagedKvPool<B> {
    fn drop(&mut self) {
        let _ = self.backend.free(self.slab_base);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HostMemoryBackend;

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
    }

    #[test]
    fn shared_prefix_tail_triggers_cow_without_mutating_original() {
        let backend = Arc::new(HostMemoryBackend::new());
        let cfg = PagedKvConfig {
            num_attn_layers: 1,
            n_kv_heads: 1,
            head_dim: 32,
            dtype: KvDtype::Fp16,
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
        assert_eq!(k1_0, k0);
        assert_eq!(k2_0, k0);
        assert_eq!(k1_10, vec![0.0f32; 32]);
    }
}
