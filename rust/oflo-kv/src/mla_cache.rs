//! DeepSeek-V3/V4 Absorbed Multi-Head Latent Attention (MLA) compressed `c_KV` cache
//! + CSA2 (Compressed Sparse Attention v2 / Lightning Indexer) deterministic top-k index.
//!
//! Instead of storing full `n_heads * (d_nope + d_v)` KV pairs, caches ONLY the compressed
//! latent vector `c_KV` (`kv_lora_rank = 512`) and decoupled RoPE key `k_R`
//! (`qk_rope_head_dim = 64`) in 16-token paged slabs:
//! - **FP16**: `1,152 B/tok` (`71.1x` smaller than 128-head FP16 MHA, `>= 7.1x` vs 16-KV GQA).
//! - **FP8 E4M3 (dual per-token FP16 scales for `c_KV` & `k_R`)**: `592 B/tok` (`138.4x`
//!   smaller than 128-head FP16 MHA, **`13.8x` smaller than 16-KV-head FP16 GQA**!).
//!
//! Physical page layout matches `cuda/kernels/sm120/mla_csa2_sm120.cu` (`oflo_mla_decode_splitkv_sm120`
//! and `oflo_mla_prefill_sm120`) byte-for-byte for zero-copy GPU paged attention, with:
//! - Zero per-token heap allocations via reusable staging buffers & page-coalesced batch writes.
//! - `O(1)` reference-counted Copy-on-Write (`fork_sequence`), `O(1)` rollback, and compact
//!   incremental GPU page-table delta updates (`MlaPageDelta`).
//! - Per-16-token-page CSA2 sparse block metadata (`Csa2BlockMeta`) with Cauchy-Schwarz
//!   upper bounds + zero-alloc `O(N)` deterministic top-k selection (`csa2_select_topk_into`).

use crate::{
    align_up, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3, fp8_e4m3_to_f32,
    DevicePtr, KvDeviceBackend, KvError, PageId, SeqId, StreamHandle, FP8_E4M3_MAX,
};
use std::collections::HashMap;
use std::sync::Arc;

/// Tokens per physical MLA latent page (matches `kMlaPageTokens = 16` in `mla_csa2_sm120.cu`).
pub const MLA_PAGE_TOKENS: usize = 16;

/// Storage dtype for compressed `c_KV` + `k_R` latent vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MlaDtype {
    Fp16,
    Bf16,
    /// OCP FP8 E4M3FN with dual per-token FP16 scales (`[c_KV | k_R | sc_ckv_f16 | sc_kr_f16]`).
    Fp8E4M3,
}

impl MlaDtype {
    /// ABI enum matching `OfloKvDtype` in `cuda/include/oflo_abi.h`.
    #[inline]
    pub const fn abi_code(self) -> u32 {
        match self {
            Self::Fp16 => 0,
            Self::Bf16 => 1,
            Self::Fp8E4M3 => 2,
        }
    }

    /// Byte stride of one compressed token `[c_KV | k_R | (optional 4B dual f16 scales)]`.
    /// Always 16-byte aligned for `cp.async.cg.16` / `LDG.128` coalescing on Blackwell `sm_120`.
    #[inline]
    pub const fn token_latent_bytes(self, kv_lora_rank: usize, qk_rope_head_dim: usize) -> usize {
        let dims = kv_lora_rank + qk_rope_head_dim;
        match self {
            Self::Fp16 | Self::Bf16 => align_up(dims * 2, 16),
            // Payload FP8 bytes + 2B f16 c_KV scale + 2B f16 k_R scale, padded to 16B
            // (512 + 64 + 4 = 580 -> 592 B exact!).
            Self::Fp8E4M3 => align_up(dims + 4, 16),
        }
    }
}

/// Geometry for DeepSeek-V3/V4 absorbed MLA + CSA2 sparse top-k cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaConfig {
    pub num_layers: usize,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub csa2_top_k: usize,
    pub local_window: usize,
    pub sink_tokens: usize,
    pub dtype: MlaDtype,
    pub max_pages: usize,
}

impl MlaConfig {
    /// DeepSeek-V4.1 / V3 absorbed MLA + CSA2 preset (`kv_lora_rank=512`, `rope_dim=64`).
    pub const fn deepseek_v4_1(max_pages: usize, dtype: MlaDtype) -> Self {
        Self {
            num_layers: 40,
            kv_lora_rank: 512,
            qk_rope_head_dim: 64,
            indexer_heads: 16,
            indexer_dim: 128,
            csa2_top_k: 2048,
            local_window: 128,
            sink_tokens: 4,
            dtype,
            max_pages,
        }
    }

    /// DeepSeek-V3 61-layer absorbed MLA preset (`kv_lora_rank=512`, `rope_dim=64`).
    pub const fn deepseek_v3(max_pages: usize, dtype: MlaDtype) -> Self {
        Self {
            num_layers: 61,
            kv_lora_rank: 512,
            qk_rope_head_dim: 64,
            indexer_heads: 4,
            indexer_dim: 128,
            csa2_top_k: 2048,
            local_window: 128,
            sink_tokens: 4,
            dtype,
            max_pages,
        }
    }

    #[inline]
    pub const fn latent_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    #[inline]
    pub const fn token_stride_bytes(&self) -> usize {
        self.dtype
            .token_latent_bytes(self.kv_lora_rank, self.qk_rope_head_dim)
    }

    #[inline]
    pub const fn layer_page_bytes(&self) -> usize {
        align_up(MLA_PAGE_TOKENS * self.token_stride_bytes(), 64)
    }

    #[inline]
    pub const fn page_stride_bytes(&self) -> usize {
        align_up(self.num_layers * self.layer_page_bytes(), 256)
    }

    /// Computes KV memory compression factor vs uncompressed standard MHA (`K + V` in FP16).
    pub fn compression_ratio_vs_fp16_mha(
        &self,
        n_heads: usize,
        head_dim_nope: usize,
        head_dim_v: usize,
    ) -> f64 {
        let mha_bytes = n_heads * (head_dim_nope + self.qk_rope_head_dim + head_dim_v) * 2;
        let mla_bytes = self.token_stride_bytes();
        mha_bytes as f64 / mla_bytes.max(1) as f64
    }

    /// Computes KV memory compression factor vs standard FP16 GQA (`n_kv_heads * (d_k + d_v) * 2`).
    pub fn compression_ratio_vs_fp16_gqa(
        &self,
        n_kv_heads: usize,
        head_dim_k: usize,
        head_dim_v: usize,
    ) -> f64 {
        let gqa_bytes = n_kv_heads * (head_dim_k + head_dim_v) * 2;
        let mla_bytes = self.token_stride_bytes();
        gqa_bytes as f64 / mla_bytes.max(1) as f64
    }
}

/// Incremental GPU page-table update emitted when a logical page is allocated or CoW-replaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaPageDelta {
    pub logical_page_idx: u32,
    pub physical_page_id: PageId,
}

/// Direct device-memory layout view for dispatching `oflo_mla_decode_splitkv_sm120`
/// and `oflo_mla_prefill_sm120` on a `(seq_id, layer)` with zero intermediate copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaLayerGpuView {
    pub layer_slab_base: DevicePtr,
    pub page_stride_bytes: u32,
    pub tok_stride_bytes: u32,
    pub kv_len: u32,
    pub page_count: u32,
    pub kv_lora_rank: u32,
    pub qk_rope_head_dim: u32,
    pub kv_dtype_abi: u32,
    pub dtype: MlaDtype,
}

/// Per-16-token-page CSA2 sparse block metadata enabling coarse block-level pruning
/// via exact Cauchy-Schwarz score upper bounds (`sum_h max(0, w_h) * ||q_h||_2 * max_t ||k_{t,h}||_2`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Csa2BlockMeta {
    pub logical_page_idx: u32,
    pub valid_tokens: u16,
    /// Maximum `||k_idx[t, h]||_2` across all valid tokens `t` and heads `h` in this 16-token block.
    pub max_head_l2: f32,
    /// Maximum `sum_h ||k_idx[t, h]||_2` across tokens `t` in this 16-token block.
    pub max_token_l2_sum: f32,
    /// Maximum absolute indexer key value in this block (useful for quantization/overflow telemetry).
    pub max_abs: f32,
}

impl Default for Csa2BlockMeta {
    fn default() -> Self {
        Self {
            logical_page_idx: 0,
            valid_tokens: 0,
            max_head_l2: 0.0,
            max_token_l2_sum: 0.0,
            max_abs: 0.0,
        }
    }
}

/// Reusable zero-allocation scratch buffer for [`MlaCache::csa2_select_topk_into`].
#[derive(Debug, Default, Clone)]
pub struct Csa2SelectScratch {
    scored: Vec<(f32, usize)>,
}

impl Csa2SelectScratch {
    pub fn with_capacity(max_tokens: usize) -> Self {
        Self {
            scored: Vec::with_capacity(max_tokens),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.scored.capacity()
    }
}

/// Live memory and Copy-on-Write utilization statistics for [`MlaCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaCacheStats {
    pub total_pages: usize,
    pub used_pages: usize,
    pub free_pages: usize,
    pub shared_cow_pages: usize,
    pub active_sequences: usize,
    pub total_cached_tokens: usize,
    pub slab_bytes: usize,
}

struct SeqMlaState {
    kv_len: usize,
    pages: Vec<PageId>,
    /// Compact incremental GPU page-table updates since last `take_dirty_page_deltas`.
    dirty_deltas: Vec<MlaPageDelta>,
    /// Per-layer CSA2 indexer keys stored as `[layer][pos * indexer_heads * indexer_dim]` FP16.
    indexer_keys: Vec<Vec<u16>>,
    /// Per-layer CSA2 16-token-page block metadata (`[layer][logical_page_idx]`).
    block_meta: Vec<Vec<Csa2BlockMeta>>,
}

/// Paged DeepSeek MLA absorbed latent cache with integrated CSA2 Lightning Indexer,
/// O(1) CoW sequence forking, O(1) rollback, and dual-scale FP8 E4M3 support.
pub struct MlaCache<B: KvDeviceBackend> {
    backend: Arc<B>,
    config: MlaConfig,
    slab_base: DevicePtr,
    slab_bytes: usize,
    layer_page_bytes: usize,
    page_stride_bytes: usize,
    tok_stride_bytes: usize,
    free_pages: Vec<PageId>,
    /// Per-physical-page reference count (`0` = free, `1` = exclusive, `>= 2` = CoW shared).
    page_refcounts: Vec<u32>,
    sequences: HashMap<SeqId, SeqMlaState>,
    /// Reusable single-token staging buffer (eliminates per-token heap allocation).
    encode_scratch: Vec<u8>,
    /// Reusable 16-token full-page batch staging buffer for prefill H2D coalescing.
    batch_scratch: Vec<u8>,
}

impl<B: KvDeviceBackend> MlaCache<B> {
    pub fn new(backend: Arc<B>, config: MlaConfig) -> Result<Self, KvError> {
        if config.num_layers == 0
            || config.kv_lora_rank == 0
            || config.max_pages == 0
            || config.indexer_heads == 0
            || config.indexer_dim == 0
        {
            return Err(KvError::InvalidDimension(
                "MLA config dimensions must be non-zero",
            ));
        }
        let tok_stride_bytes = config.token_stride_bytes();
        let layer_page_bytes = config.layer_page_bytes();
        let page_stride_bytes = config.page_stride_bytes();
        let slab_bytes = page_stride_bytes
            .checked_mul(config.max_pages)
            .ok_or(KvError::InvalidDimension("MLA slab byte size overflow"))?;
        let slab_base = backend.alloc(slab_bytes)?;

        let mut free_pages = Vec::with_capacity(config.max_pages);
        for id in (0..config.max_pages as u32).rev() {
            free_pages.push(PageId(id));
        }

        Ok(Self {
            backend,
            config,
            slab_base,
            slab_bytes,
            layer_page_bytes,
            page_stride_bytes,
            tok_stride_bytes,
            free_pages,
            page_refcounts: vec![0u32; config.max_pages],
            sequences: HashMap::new(),
            encode_scratch: vec![0u8; tok_stride_bytes],
            batch_scratch: vec![0u8; MLA_PAGE_TOKENS * tok_stride_bytes],
        })
    }

    #[inline]
    pub fn config(&self) -> MlaConfig {
        self.config
    }

    #[inline]
    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    #[inline]
    pub fn page_refcount(&self, page: PageId) -> Result<u32, KvError> {
        let idx = page.0 as usize;
        if idx >= self.config.max_pages {
            return Err(KvError::InvalidPage(page));
        }
        Ok(self.page_refcounts[idx])
    }

    #[inline]
    pub fn is_page_shared(&self, page: PageId) -> Result<bool, KvError> {
        Ok(self.page_refcount(page)? > 1)
    }

    pub fn stats(&self) -> MlaCacheStats {
        let free_pages = self.free_pages.len();
        let used_pages = self.config.max_pages.saturating_sub(free_pages);
        let shared_cow_pages = self.page_refcounts.iter().filter(|&&rc| rc > 1).count();
        let total_cached_tokens = self.sequences.values().map(|s| s.kv_len).sum();
        MlaCacheStats {
            total_pages: self.config.max_pages,
            used_pages,
            free_pages,
            shared_cow_pages,
            active_sequences: self.sequences.len(),
            total_cached_tokens,
            slab_bytes: self.slab_bytes,
        }
    }

    #[inline]
    pub fn layer_page_ptr(&self, page: PageId, layer: usize) -> Result<DevicePtr, KvError> {
        let idx = page.0 as usize;
        if idx >= self.config.max_pages {
            return Err(KvError::InvalidPage(page));
        }
        if layer >= self.config.num_layers {
            return Err(KvError::InvalidLayer {
                layer,
                max_layers: self.config.num_layers,
            });
        }
        Ok(self
            .slab_base
            .byte_add(idx * self.page_stride_bytes + layer * self.layer_page_bytes))
    }

    /// Returns a direct device-memory descriptor for launching `oflo_mla_decode_splitkv_sm120`
    /// or `oflo_mla_prefill_sm120` on `(seq_id, layer)`.
    pub fn gpu_layer_view(
        &self,
        seq_id: SeqId,
        layer: usize,
    ) -> Result<MlaLayerGpuView, KvError> {
        if layer >= self.config.num_layers {
            return Err(KvError::InvalidLayer {
                layer,
                max_layers: self.config.num_layers,
            });
        }
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        Ok(MlaLayerGpuView {
            layer_slab_base: self.slab_base.byte_add(layer * self.layer_page_bytes),
            page_stride_bytes: self.page_stride_bytes as u32,
            tok_stride_bytes: self.tok_stride_bytes as u32,
            kv_len: seq.kv_len as u32,
            page_count: seq.pages.len() as u32,
            kv_lora_rank: self.config.kv_lora_rank as u32,
            qk_rope_head_dim: self.config.qk_rope_head_dim as u32,
            kv_dtype_abi: self.config.dtype.abi_code(),
            dtype: self.config.dtype,
        })
    }

    #[inline]
    fn alloc_page_raw(&mut self) -> Result<PageId, KvError> {
        let page = self.free_pages.pop().ok_or(KvError::OutOfPages {
            requested: 1,
            available: 0,
        })?;
        self.page_refcounts[page.0 as usize] = 1;
        Ok(page)
    }

    #[inline]
    fn release_page_raw(&mut self, page: PageId) -> bool {
        let idx = page.0 as usize;
        debug_assert!(self.page_refcounts[idx] > 0);
        self.page_refcounts[idx] -= 1;
        if self.page_refcounts[idx] == 0 {
            self.free_pages.push(page);
            true
        } else {
            false
        }
    }

    /// Ensures logical page `page_idx` of `seq_id` has exclusive ownership (`refcount == 1`),
    /// transparently performing a single async D2D page copy if shared via `fork_sequence`.
    fn ensure_exclusive_page(
        &mut self,
        seq_id: SeqId,
        page_idx: usize,
        stream: StreamHandle,
    ) -> Result<PageId, KvError> {
        let old_page = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?
            .pages[page_idx];
        if self.page_refcounts[old_page.0 as usize] <= 1 {
            return Ok(old_page);
        }
        let new_page = self.alloc_page_raw()?;
        let src = self
            .slab_base
            .byte_add(old_page.0 as usize * self.page_stride_bytes);
        let dst = self
            .slab_base
            .byte_add(new_page.0 as usize * self.page_stride_bytes);
        let copy_bytes = self.config.num_layers * self.layer_page_bytes;
        if let Err(err) = self.backend.copy_d2d_async(dst, src, copy_bytes, stream) {
            self.release_page_raw(new_page);
            return Err(err);
        }
        self.release_page_raw(old_page);
        let seq = self.sequences.get_mut(&seq_id).unwrap();
        seq.pages[page_idx] = new_page;
        seq.dirty_deltas.push(MlaPageDelta {
            logical_page_idx: page_idx as u32,
            physical_page_id: new_page,
        });
        Ok(new_page)
    }

    pub fn create_sequence(&mut self, seq_id: SeqId) -> Result<(), KvError> {
        if self.sequences.contains_key(&seq_id) {
            return Err(KvError::SequenceAlreadyExists(seq_id));
        }
        self.sequences.insert(
            seq_id,
            SeqMlaState {
                kv_len: 0,
                pages: Vec::new(),
                dirty_deltas: Vec::new(),
                indexer_keys: (0..self.config.num_layers).map(|_| Vec::new()).collect(),
                block_meta: (0..self.config.num_layers).map(|_| Vec::new()).collect(),
            },
        );
        Ok(())
    }

    /// `O(1)`-per-page Copy-on-Write sequence fork sharing all resident physical latent pages
    /// with zero GPU memory copies (deferred CoW only if either branch mutates a shared page).
    pub fn fork_sequence(&mut self, src_seq: SeqId, dst_seq: SeqId) -> Result<usize, KvError> {
        if self.sequences.contains_key(&dst_seq) {
            return Err(KvError::SequenceAlreadyExists(dst_seq));
        }
        let (kv_len, pages, indexer_keys, block_meta) = {
            let src = self
                .sequences
                .get(&src_seq)
                .ok_or(KvError::InvalidSequence(src_seq))?;
            (
                src.kv_len,
                src.pages.clone(),
                src.indexer_keys.clone(),
                src.block_meta.clone(),
            )
        };
        let mut dirty_deltas = Vec::with_capacity(pages.len());
        for (logical_idx, &page) in pages.iter().enumerate() {
            self.page_refcounts[page.0 as usize] += 1;
            dirty_deltas.push(MlaPageDelta {
                logical_page_idx: logical_idx as u32,
                physical_page_id: page,
            });
        }
        let shared = pages.len();
        self.sequences.insert(
            dst_seq,
            SeqMlaState {
                kv_len,
                pages,
                dirty_deltas,
                indexer_keys,
                block_meta,
            },
        );
        Ok(shared)
    }

    pub fn remove_sequence(&mut self, seq_id: SeqId) -> Result<(), KvError> {
        let seq = self
            .sequences
            .remove(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        for page in seq.pages {
            self.release_page_raw(page);
        }
        Ok(())
    }

    pub fn kv_len(&self, seq_id: SeqId) -> Result<usize, KvError> {
        self.sequences
            .get(&seq_id)
            .map(|s| s.kv_len)
            .ok_or(KvError::InvalidSequence(seq_id))
    }

    pub fn page_table(&self, seq_id: SeqId) -> Result<&[PageId], KvError> {
        self.sequences
            .get(&seq_id)
            .map(|s| s.pages.as_slice())
            .ok_or(KvError::InvalidSequence(seq_id))
    }

    /// Returns count of pending incremental GPU page-table updates for `seq_id`.
    pub fn dirty_page_delta_count(&self, seq_id: SeqId) -> Result<usize, KvError> {
        self.sequences
            .get(&seq_id)
            .map(|s| s.dirty_deltas.len())
            .ok_or(KvError::InvalidSequence(seq_id))
    }

    /// Drains pending incremental GPU page-table updates for `seq_id` (avoids full H2D re-upload).
    pub fn take_dirty_page_deltas(&mut self, seq_id: SeqId) -> Result<Vec<MlaPageDelta>, KvError> {
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        Ok(std::mem::take(&mut seq.dirty_deltas))
    }

    /// Returns per-16-token-page CSA2 sparse block metadata for `(seq_id, layer)`.
    pub fn csa2_block_meta(
        &self,
        seq_id: SeqId,
        layer: usize,
    ) -> Result<&[Csa2BlockMeta], KvError> {
        if layer >= self.config.num_layers {
            return Err(KvError::InvalidLayer {
                layer,
                max_layers: self.config.num_layers,
            });
        }
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        Ok(seq.block_meta[layer].as_slice())
    }

    /// Reserves physical latent pages for `target_kv_len` tokens.
    pub fn reserve(&mut self, seq_id: SeqId, target_kv_len: usize) -> Result<(), KvError> {
        let cur_pages = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?
            .pages
            .len();
        let need_pages = target_kv_len.div_ceil(MLA_PAGE_TOKENS);
        let extra = need_pages.saturating_sub(cur_pages);
        if extra > self.free_pages.len() {
            return Err(KvError::OutOfPages {
                requested: extra,
                available: self.free_pages.len(),
            });
        }
        for i in 0..extra {
            let page = self.alloc_page_raw()?;
            let logical_idx = (cur_pages + i) as u32;
            let seq = self.sequences.get_mut(&seq_id).unwrap();
            seq.pages.push(page);
            seq.dirty_deltas.push(MlaPageDelta {
                logical_page_idx: logical_idx,
                physical_page_id: page,
            });
        }
        Ok(())
    }

    /// Writes compressed latent `c_KV` (`kv_lora_rank`) + decoupled RoPE key `k_R`
    /// (`qk_rope_head_dim`) + optional CSA2 indexer key `k_idx` (`indexer_heads * indexer_dim`)
    /// at `(seq_id, layer, pos)` with zero per-token heap allocation and automatic CoW safety.
    #[allow(clippy::too_many_arguments)]
    pub fn write_token_latent(
        &mut self,
        seq_id: SeqId,
        layer: usize,
        pos: usize,
        c_kv: &[f32],
        k_r: &[f32],
        k_idx: Option<&[f32]>,
        stream: StreamHandle,
    ) -> Result<(), KvError> {
        if layer >= self.config.num_layers {
            return Err(KvError::InvalidLayer {
                layer,
                max_layers: self.config.num_layers,
            });
        }
        if c_kv.len() != self.config.kv_lora_rank || k_r.len() != self.config.qk_rope_head_dim {
            return Err(KvError::InvalidDimension(
                "c_kv or k_r length does not match MlaConfig",
            ));
        }
        let idx_stride = self.config.indexer_heads * self.config.indexer_dim;
        if let Some(ki) = k_idx {
            if ki.len() != idx_stride {
                return Err(KvError::InvalidDimension(
                    "k_idx length must equal indexer_heads * indexer_dim",
                ));
            }
        }

        self.reserve(seq_id, pos + 1)?;
        let page_idx = pos / MLA_PAGE_TOKENS;
        let slot_in_page = pos % MLA_PAGE_TOKENS;
        let page = self.ensure_exclusive_page(seq_id, page_idx, stream)?;

        let config = self.config;
        Self::encode_latent_into(config, c_kv, k_r, &mut self.encode_scratch);
        let dst = self
            .layer_page_ptr(page, layer)?
            .byte_add(slot_in_page * self.tok_stride_bytes);
        self.backend.copy_h2d_async(dst, &self.encode_scratch, stream)?;

        let seq = self.sequences.get_mut(&seq_id).unwrap();
        if pos + 1 > seq.kv_len {
            seq.kv_len = pos + 1;
        }
        if let Some(ki) = k_idx {
            Self::record_indexer_key_and_meta(
                config,
                &mut seq.indexer_keys[layer],
                &mut seq.block_meta[layer],
                pos,
                ki,
            );
        }
        Ok(())
    }

    /// Bulk page-coalesced prefill writer: encodes `num_tokens` contiguous tokens starting at
    /// `start_pos` and submits **at most 1 async H2D transfer per 16-token page** (up to 16x fewer
    /// transfers than per-token writes).
    #[allow(clippy::too_many_arguments)]
    pub fn write_token_latent_batch(
        &mut self,
        seq_id: SeqId,
        layer: usize,
        start_pos: usize,
        c_kv_batch: &[f32],
        k_r_batch: &[f32],
        k_idx_batch: Option<&[f32]>,
        stream: StreamHandle,
    ) -> Result<usize, KvError> {
        if layer >= self.config.num_layers {
            return Err(KvError::InvalidLayer {
                layer,
                max_layers: self.config.num_layers,
            });
        }
        let rank = self.config.kv_lora_rank;
        let rope = self.config.qk_rope_head_dim;
        if !c_kv_batch.len().is_multiple_of(rank) || !k_r_batch.len().is_multiple_of(rope) {
            return Err(KvError::InvalidDimension(
                "batch c_kv or k_r length must be an exact multiple of rank/rope_dim",
            ));
        }
        let num_tokens = c_kv_batch.len() / rank;
        if k_r_batch.len() / rope != num_tokens {
            return Err(KvError::InvalidDimension(
                "batch c_kv and k_r token counts must match",
            ));
        }
        let idx_stride = self.config.indexer_heads * self.config.indexer_dim;
        if let Some(ki) = k_idx_batch {
            if ki.len() != num_tokens * idx_stride {
                return Err(KvError::InvalidDimension(
                    "batch k_idx length must equal num_tokens * indexer_heads * indexer_dim",
                ));
            }
        }
        if num_tokens == 0 {
            return Ok(0);
        }

        let end_pos = start_pos + num_tokens;
        self.reserve(seq_id, end_pos)?;

        let config = self.config;
        let tok_stride = self.tok_stride_bytes;
        let mut cur_tok = 0usize;
        while cur_tok < num_tokens {
            let pos = start_pos + cur_tok;
            let page_idx = pos / MLA_PAGE_TOKENS;
            let slot0 = pos % MLA_PAGE_TOKENS;
            let chunk = (MLA_PAGE_TOKENS - slot0).min(num_tokens - cur_tok);
            let page = self.ensure_exclusive_page(seq_id, page_idx, stream)?;

            let chunk_bytes = chunk * tok_stride;
            for j in 0..chunk {
                let t = cur_tok + j;
                let c_slice = &c_kv_batch[t * rank..(t + 1) * rank];
                let k_slice = &k_r_batch[t * rope..(t + 1) * rope];
                let dst_slice = &mut self.batch_scratch[j * tok_stride..(j + 1) * tok_stride];
                Self::encode_latent_into(config, c_slice, k_slice, dst_slice);
            }
            let dst = self
                .layer_page_ptr(page, layer)?
                .byte_add(slot0 * tok_stride);
            self.backend
                .copy_h2d_async(dst, &self.batch_scratch[..chunk_bytes], stream)?;
            cur_tok += chunk;
        }

        let seq = self.sequences.get_mut(&seq_id).unwrap();
        if end_pos > seq.kv_len {
            seq.kv_len = end_pos;
        }
        if let Some(ki_all) = k_idx_batch {
            let kvec = &mut seq.indexer_keys[layer];
            let needed = end_pos * idx_stride;
            if kvec.len() < needed {
                kvec.resize(needed, 0);
            }
            for t in 0..num_tokens {
                Self::record_indexer_key_and_meta(
                    config,
                    kvec,
                    &mut seq.block_meta[layer],
                    start_pos + t,
                    &ki_all[t * idx_stride..(t + 1) * idx_stride],
                );
            }
        }
        Ok(num_tokens)
    }

    fn record_indexer_key_and_meta(
        config: MlaConfig,
        kvec: &mut Vec<u16>,
        meta: &mut Vec<Csa2BlockMeta>,
        pos: usize,
        ki: &[f32],
    ) {
        let h_cnt = config.indexer_heads;
        let h_dim = config.indexer_dim;
        let idx_stride = h_cnt * h_dim;
        let needed = (pos + 1) * idx_stride;
        if kvec.len() < needed {
            kvec.resize(needed, 0);
        }
        let base = pos * idx_stride;
        let mut max_head_l2 = 0.0f32;
        let mut tok_l2_sum = 0.0f32;
        let mut tok_abs = 0.0f32;
        for h in 0..h_cnt {
            let mut sq = 0.0f32;
            let h_off = h * h_dim;
            for d in 0..h_dim {
                let raw_val = ki[h_off + d];
                let h16 = f32_to_f16(raw_val);
                kvec[base + h_off + d] = h16;
                let v = f16_to_f32(h16);
                let a = v.abs();
                if a > tok_abs {
                    tok_abs = a;
                }
                sq += v * v;
            }
            let l2 = sq.sqrt();
            if l2 > max_head_l2 {
                max_head_l2 = l2;
            }
            tok_l2_sum += l2;
        }

        let page_idx = pos / MLA_PAGE_TOKENS;
        let slot = pos % MLA_PAGE_TOKENS;
        if meta.len() <= page_idx {
            let old_len = meta.len();
            meta.resize(page_idx + 1, Csa2BlockMeta::default());
            for (i, m) in meta.iter_mut().enumerate().skip(old_len) {
                m.logical_page_idx = i as u32;
            }
        }
        let bm = &mut meta[page_idx];
        bm.logical_page_idx = page_idx as u32;
        if (slot as u16 + 1) > bm.valid_tokens {
            bm.valid_tokens = slot as u16 + 1;
        }
        if max_head_l2 > bm.max_head_l2 {
            bm.max_head_l2 = max_head_l2;
        }
        if tok_l2_sum > bm.max_token_l2_sum {
            bm.max_token_l2_sum = tok_l2_sum;
        }
        if tok_abs > bm.max_abs {
            bm.max_abs = tok_abs;
        }
    }

    fn recompute_block_meta_page(
        config: MlaConfig,
        kvec: &[u16],
        page_idx: usize,
        valid_tokens: usize,
    ) -> Csa2BlockMeta {
        let h_cnt = config.indexer_heads;
        let h_dim = config.indexer_dim;
        let stride = h_cnt * h_dim;
        let mut bm = Csa2BlockMeta {
            logical_page_idx: page_idx as u32,
            valid_tokens: valid_tokens as u16,
            ..Csa2BlockMeta::default()
        };
        for slot in 0..valid_tokens {
            let pos = page_idx * MLA_PAGE_TOKENS + slot;
            let base = pos * stride;
            if base + stride > kvec.len() {
                break;
            }
            let mut tok_l2_sum = 0.0f32;
            for h in 0..h_cnt {
                let mut sq = 0.0f32;
                let off = base + h * h_dim;
                for d in 0..h_dim {
                    let v = f16_to_f32(kvec[off + d]);
                    let a = v.abs();
                    if a > bm.max_abs {
                        bm.max_abs = a;
                    }
                    sq += v * v;
                }
                let l2 = sq.sqrt();
                if l2 > bm.max_head_l2 {
                    bm.max_head_l2 = l2;
                }
                tok_l2_sum += l2;
            }
            if tok_l2_sum > bm.max_token_l2_sum {
                bm.max_token_l2_sum = tok_l2_sum;
            }
        }
        bm
    }

    /// Reads and decodes `(c_KV, k_R)` at `(seq_id, layer, pos)`.
    pub fn read_token_latent(
        &self,
        seq_id: SeqId,
        layer: usize,
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), KvError> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        if pos >= seq.kv_len {
            return Err(KvError::InvalidPosition {
                pos,
                kv_len: seq.kv_len,
            });
        }
        let page = seq.pages[pos / MLA_PAGE_TOKENS];
        let slot_in_page = pos % MLA_PAGE_TOKENS;
        let src = self
            .layer_page_ptr(page, layer)?
            .byte_add(slot_in_page * self.tok_stride_bytes);
        let mut raw = vec![0u8; self.tok_stride_bytes];
        self.backend.copy_d2h_sync(&mut raw, src)?;
        Ok(self.decode_latent(&raw))
    }

    /// `O(1)` sequence rollback truncating paged `c_KV` slabs (with CoW refcount reclamation),
    /// CSA2 indexer keys, and per-page block metadata cleanly.
    ///
    /// Returns the number of physical pages newly returned to the free pool.
    pub fn rollback(&mut self, seq_id: SeqId, new_kv_len: usize) -> Result<usize, KvError> {
        let tail_pages = {
            let seq = self
                .sequences
                .get_mut(&seq_id)
                .ok_or(KvError::InvalidSequence(seq_id))?;
            if new_kv_len > seq.kv_len {
                return Err(KvError::InvalidRollback {
                    requested: new_kv_len,
                    current: seq.kv_len,
                });
            }
            let keep_pages = new_kv_len.div_ceil(MLA_PAGE_TOKENS);
            let tail = if seq.pages.len() > keep_pages {
                seq.pages.split_off(keep_pages)
            } else {
                Vec::new()
            };
            seq.dirty_deltas
                .retain(|d| (d.logical_page_idx as usize) < keep_pages);

            let idx_stride = self.config.indexer_heads * self.config.indexer_dim;
            let rem_in_last = new_kv_len % MLA_PAGE_TOKENS;
            for l in 0..self.config.num_layers {
                let target = new_kv_len * idx_stride;
                if seq.indexer_keys[l].len() > target {
                    seq.indexer_keys[l].truncate(target);
                }
                if seq.block_meta[l].len() > keep_pages {
                    seq.block_meta[l].truncate(keep_pages);
                }
                if rem_in_last > 0 && keep_pages > 0 && seq.block_meta[l].len() == keep_pages {
                    seq.block_meta[l][keep_pages - 1] = Self::recompute_block_meta_page(
                        self.config,
                        &seq.indexer_keys[l],
                        keep_pages - 1,
                        rem_in_last,
                    );
                }
            }
            seq.kv_len = new_kv_len;
            tail
        };

        let mut freed = 0usize;
        for page in tail_pages {
            if self.release_page_raw(page) {
                freed += 1;
            }
        }
        Ok(freed)
    }

    /// Coarse page-level CSA2 sparse block selection using exact Cauchy-Schwarz upper bounds
    /// stored in [`Csa2BlockMeta`]. Always preserves sink & local-window pages and returns
    /// strictly ascending logical page indices.
    pub fn csa2_select_topk_blocks(
        &self,
        seq_id: SeqId,
        layer: usize,
        q_idx: &[f32],
        head_weights: &[f32],
        causal_len: usize,
        top_k_blocks: usize,
    ) -> Result<Vec<usize>, KvError> {
        if layer >= self.config.num_layers {
            return Err(KvError::InvalidLayer {
                layer,
                max_layers: self.config.num_layers,
            });
        }
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        let n_tokens = causal_len.min(seq.kv_len);
        let n_blocks = n_tokens.div_ceil(MLA_PAGE_TOKENS);
        if n_blocks <= top_k_blocks {
            return Ok((0..n_blocks).collect());
        }
        let h_cnt = self.config.indexer_heads;
        let h_dim = self.config.indexer_dim;
        if q_idx.len() != h_cnt * h_dim || head_weights.len() != h_cnt {
            return Err(KvError::InvalidDimension(
                "q_idx or head_weights shape mismatch for CSA2 block selector",
            ));
        }
        let meta = &seq.block_meta[layer];
        if meta.len() < n_blocks {
            return Err(KvError::InvariantViolation(
                "CSA2 block metadata missing for requested causal_len",
            ));
        }

        // Exact Cauchy-Schwarz scalar multiplier: sum_{h: w_h > 0} w_h * ||q_idx[h]||_2
        let mut q_weighted_norm = 0.0f32;
        for h in 0..h_cnt {
            if head_weights[h] <= 0.0 {
                continue;
            }
            let qh = &q_idx[h * h_dim..(h + 1) * h_dim];
            let mut sq = 0.0f32;
            for &v in qh {
                sq += v * v;
            }
            q_weighted_norm += head_weights[h] * sq.sqrt();
        }

        let sink_blocks = self
            .config
            .sink_tokens
            .div_ceil(MLA_PAGE_TOKENS)
            .min(n_blocks);
        let local_start_tok = n_tokens.saturating_sub(self.config.local_window);
        let local_start_blk = (local_start_tok / MLA_PAGE_TOKENS).max(sink_blocks);
        let mandatory = sink_blocks + (n_blocks - local_start_blk);
        let budget = top_k_blocks.saturating_sub(mandatory);

        let mut selected = Vec::with_capacity(top_k_blocks.max(mandatory));
        for b in 0..sink_blocks {
            selected.push(b);
        }
        if budget > 0 && local_start_blk > sink_blocks {
            let mut scored: Vec<(f32, usize)> = Vec::with_capacity(local_start_blk - sink_blocks);
            for (b, bm) in meta
                .iter()
                .enumerate()
                .take(local_start_blk)
                .skip(sink_blocks)
            {
                let upper = q_weighted_norm * bm.max_head_l2;
                scored.push((upper, b));
            }
            let cmp = |a: &(f32, usize), b: &(f32, usize)| {
                b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
            };
            if budget < scored.len() {
                scored.select_nth_unstable_by(budget - 1, cmp);
                scored.truncate(budget);
            }
            for &(_, b) in &scored {
                selected.push(b);
            }
        }
        for b in local_start_blk..n_blocks {
            selected.push(b);
        }
        selected.sort_unstable();
        Ok(selected)
    }

    /// Zero-allocation `O(N)` CSA2 Lightning Indexer deterministic sparse top-k selection
    /// over causal tokens `0..causal_len`.
    ///
    /// Computes `score[t] = sum_{h=0..H} head_weights[h] * max(0.0, dot(q_idx[h], k_idx[t, h]))`.
    /// Always retains `[0..sink_tokens]` and `[causal_len - local_window..causal_len]`, selects
    /// the remaining budget via `select_nth_unstable_by` under a strict total order (descending
    /// score, ascending `pos` tie-break -> 100% bit-identical to full sort & GPU
    /// `oflo_csa2_select_topk_sm120`), and emits strictly ascending indices into `out_indices`.
    #[allow(clippy::too_many_arguments)]
    pub fn csa2_select_topk_into(
        &self,
        seq_id: SeqId,
        layer: usize,
        q_idx: &[f32],
        head_weights: &[f32],
        causal_len: usize,
        scratch: &mut Csa2SelectScratch,
        out_indices: &mut Vec<usize>,
    ) -> Result<(), KvError> {
        out_indices.clear();
        if layer >= self.config.num_layers {
            return Err(KvError::InvalidLayer {
                layer,
                max_layers: self.config.num_layers,
            });
        }
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        let n_tokens = causal_len.min(seq.kv_len);
        if n_tokens <= self.config.csa2_top_k {
            out_indices.extend(0..n_tokens);
            return Ok(());
        }
        let h_cnt = self.config.indexer_heads;
        let h_dim = self.config.indexer_dim;
        if q_idx.len() != h_cnt * h_dim || head_weights.len() != h_cnt {
            return Err(KvError::InvalidDimension(
                "q_idx or head_weights shape mismatch for CSA2 indexer",
            ));
        }
        let k_all = &seq.indexer_keys[layer];
        let stride = h_cnt * h_dim;
        if k_all.len() < n_tokens * stride {
            return Err(KvError::InvariantViolation(
                "CSA2 indexer keys missing for requested causal_len",
            ));
        }

        let sink_end = self.config.sink_tokens.min(n_tokens);
        let local_start = n_tokens.saturating_sub(self.config.local_window).max(sink_end);
        let mandatory_count = sink_end + (n_tokens - local_start);

        out_indices.reserve(self.config.csa2_top_k.max(mandatory_count));
        out_indices.extend(0..sink_end);

        let remaining_budget = self.config.csa2_top_k.saturating_sub(mandatory_count);
        if remaining_budget > 0 && local_start > sink_end {
            scratch.scored.clear();
            let cand_count = local_start - sink_end;
            if scratch.scored.capacity() < cand_count {
                scratch.scored.reserve(cand_count - scratch.scored.len());
            }
            for pos in sink_end..local_start {
                let k_base = pos * stride;
                let mut total = 0.0f32;
                for h in 0..h_cnt {
                    let qh = &q_idx[h * h_dim..(h + 1) * h_dim];
                    let kh = &k_all[k_base + h * h_dim..k_base + (h + 1) * h_dim];
                    let mut dot = 0.0f32;
                    let mut d = 0usize;
                    while d + 4 <= h_dim {
                        dot += qh[d] * f16_to_f32(kh[d])
                            + qh[d + 1] * f16_to_f32(kh[d + 1])
                            + qh[d + 2] * f16_to_f32(kh[d + 2])
                            + qh[d + 3] * f16_to_f32(kh[d + 3]);
                        d += 4;
                    }
                    while d < h_dim {
                        dot += qh[d] * f16_to_f32(kh[d]);
                        d += 1;
                    }
                    if dot > 0.0 {
                        total += head_weights[h] * dot;
                    }
                }
                scratch.scored.push((total, pos));
            }
            // Strict total order: descending score, ascending pos tie-break
            let cmp = |a: &(f32, usize), b: &(f32, usize)| {
                b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
            };
            if remaining_budget < scratch.scored.len() {
                scratch.scored.select_nth_unstable_by(remaining_budget - 1, cmp);
                for &(_, pos) in &scratch.scored[..remaining_budget] {
                    out_indices.push(pos);
                }
            } else {
                for &(_, pos) in &scratch.scored {
                    out_indices.push(pos);
                }
            }
        }

        out_indices.extend(local_start..n_tokens);
        out_indices.sort_unstable();
        Ok(())
    }

    /// CSA2 Lightning Indexer deterministic sparse top-k selection over causal tokens `0..causal_len`.
    pub fn csa2_select_topk(
        &self,
        seq_id: SeqId,
        layer: usize,
        q_idx: &[f32],
        head_weights: &[f32],
        causal_len: usize,
    ) -> Result<Vec<usize>, KvError> {
        let mut scratch = Csa2SelectScratch::default();
        let mut selected = Vec::new();
        self.csa2_select_topk_into(
            seq_id,
            layer,
            q_idx,
            head_weights,
            causal_len,
            &mut scratch,
            &mut selected,
        )?;
        Ok(selected)
    }

    /// Reference absorbed MLA attention dot products `(q_absorbed · c_KV[t] + q_rope · k_R[t])`
    /// over CSA2-selected token positions.
    pub fn absorbed_attention_scores(
        &self,
        seq_id: SeqId,
        layer: usize,
        q_absorbed_nope: &[f32],
        q_rope: &[f32],
        selected_positions: &[usize],
    ) -> Result<Vec<f32>, KvError> {
        if q_absorbed_nope.len() != self.config.kv_lora_rank
            || q_rope.len() != self.config.qk_rope_head_dim
        {
            return Err(KvError::InvalidDimension(
                "absorbed query vector dimensions mismatch MlaConfig",
            ));
        }
        let mut scores = Vec::with_capacity(selected_positions.len());
        for &pos in selected_positions {
            let (c_kv, k_r) = self.read_token_latent(seq_id, layer, pos)?;
            let mut acc = 0.0f32;
            for i in 0..self.config.kv_lora_rank {
                acc += q_absorbed_nope[i] * c_kv[i];
            }
            for i in 0..self.config.qk_rope_head_dim {
                acc += q_rope[i] * k_r[i];
            }
            scores.push(acc);
        }
        Ok(scores)
    }

    fn encode_latent_into(config: MlaConfig, c_kv: &[f32], k_r: &[f32], out: &mut [u8]) {
        out.fill(0);
        match config.dtype {
            MlaDtype::Fp16 => {
                let mut w = 0;
                for &x in c_kv.iter().chain(k_r.iter()) {
                    let b = f32_to_f16(x).to_le_bytes();
                    out[w] = b[0];
                    out[w + 1] = b[1];
                    w += 2;
                }
            }
            MlaDtype::Bf16 => {
                let mut w = 0;
                for &x in c_kv.iter().chain(k_r.iter()) {
                    let b = f32_to_bf16(x).to_le_bytes();
                    out[w] = b[0];
                    out[w + 1] = b[1];
                    w += 2;
                }
            }
            MlaDtype::Fp8E4M3 => {
                // Independent FP16 scales for `c_KV` and `k_R` (matches `mla_csa2_sm120.cu`!)
                let absmax_ckv = c_kv.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let absmax_kr = k_r.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));

                let scale_ckv_f16 = if absmax_ckv == 0.0 {
                    0u16
                } else {
                    f32_to_f16((absmax_ckv / FP8_E4M3_MAX).max(1e-7))
                };
                let scale_kr_f16 = if absmax_kr == 0.0 {
                    0u16
                } else {
                    f32_to_f16((absmax_kr / FP8_E4M3_MAX).max(1e-7))
                };

                let inv_ckv = if scale_ckv_f16 == 0 {
                    0.0
                } else {
                    1.0 / f16_to_f32(scale_ckv_f16)
                };
                let inv_kr = if scale_kr_f16 == 0 {
                    0.0
                } else {
                    1.0 / f16_to_f32(scale_kr_f16)
                };

                let rank = config.kv_lora_rank;
                let dims = config.latent_dim();
                for (i, &x) in c_kv.iter().enumerate() {
                    out[i] = f32_to_fp8_e4m3(x * inv_ckv);
                }
                for (i, &x) in k_r.iter().enumerate() {
                    out[rank + i] = f32_to_fp8_e4m3(x * inv_kr);
                }
                let sc_ckv_bytes = scale_ckv_f16.to_le_bytes();
                let sc_kr_bytes = scale_kr_f16.to_le_bytes();
                out[dims] = sc_ckv_bytes[0];
                out[dims + 1] = sc_ckv_bytes[1];
                out[dims + 2] = sc_kr_bytes[0];
                out[dims + 3] = sc_kr_bytes[1];
            }
        }
    }

    fn decode_latent(&self, raw: &[u8]) -> (Vec<f32>, Vec<f32>) {
        let rank = self.config.kv_lora_rank;
        let rope = self.config.qk_rope_head_dim;
        let dims = rank + rope;
        let mut c_kv = Vec::with_capacity(rank);
        let mut k_r = Vec::with_capacity(rope);
        match self.config.dtype {
            MlaDtype::Fp16 => {
                for i in 0..rank {
                    c_kv.push(f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])));
                }
                for i in 0..rope {
                    let off = (rank + i) * 2;
                    k_r.push(f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]])));
                }
            }
            MlaDtype::Bf16 => {
                for i in 0..rank {
                    c_kv.push(bf16_to_f32(u16::from_le_bytes([
                        raw[i * 2],
                        raw[i * 2 + 1],
                    ])));
                }
                for i in 0..rope {
                    let off = (rank + i) * 2;
                    k_r.push(bf16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]])));
                }
            }
            MlaDtype::Fp8E4M3 => {
                let sc_ckv = f16_to_f32(u16::from_le_bytes([raw[dims], raw[dims + 1]]));
                let sc_kr = f16_to_f32(u16::from_le_bytes([raw[dims + 2], raw[dims + 3]]));
                for &b in &raw[..rank] {
                    c_kv.push(fp8_e4m3_to_f32(b) * sc_ckv);
                }
                for &b in &raw[rank..dims] {
                    k_r.push(fp8_e4m3_to_f32(b) * sc_kr);
                }
            }
        }
        (c_kv, k_r)
    }
}

impl<B: KvDeviceBackend> Drop for MlaCache<B> {
    fn drop(&mut self) {
        let _ = self.backend.free(self.slab_base);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HostMemoryBackend;

    #[test]
    fn deepseek_mla_compression_and_csa2_topk_selection_with_rollback() {
        let preset_fp16 = MlaConfig::deepseek_v4_1(32, MlaDtype::Fp16);
        let ratio_mha_fp16 = preset_fp16.compression_ratio_vs_fp16_mha(128, 128, 128);
        assert!(
            ratio_mha_fp16 > 70.0,
            "expected >70x FP16 MLA compression vs MHA, got {ratio_mha_fp16:.1}x"
        );

        let preset_fp8 = MlaConfig::deepseek_v4_1(32, MlaDtype::Fp8E4M3);
        assert_eq!(preset_fp8.token_stride_bytes(), 592);
        let ratio_mha_fp8 = preset_fp8.compression_ratio_vs_fp16_mha(128, 128, 128);
        let ratio_gqa16_fp8 = preset_fp8.compression_ratio_vs_fp16_gqa(16, 128, 128);
        assert!(
            ratio_mha_fp8 > 135.0,
            "expected >135x FP8 MLA compression vs MHA, got {ratio_mha_fp8:.1}x"
        );
        assert!(
            ratio_gqa16_fp8 > 13.0,
            "expected >13x FP8 MLA compression vs 16-KV GQA, got {ratio_gqa16_fp8:.1}x"
        );

        let backend = Arc::new(HostMemoryBackend::new());
        let cfg = MlaConfig {
            num_layers: 2,
            kv_lora_rank: 16,
            qk_rope_head_dim: 8,
            indexer_heads: 2,
            indexer_dim: 4,
            csa2_top_k: 10,
            local_window: 3,
            sink_tokens: 2,
            dtype: MlaDtype::Fp16,
            max_pages: 8,
        };
        let mut cache = MlaCache::new(backend, cfg).unwrap();
        let seq = SeqId(5);
        cache.create_sequence(seq).unwrap();

        let q_idx = vec![1.0f32; 8];
        let head_w = vec![1.0f32; 2];
        for pos in 0..40 {
            let c_kv: Vec<f32> = (0..16)
                .map(|i| (pos as f32 * 0.01) + (i as f32 * 0.1))
                .collect();
            let k_r = vec![0.25f32; 8];
            let k_idx = if pos == 7 || pos == 15 || pos == 23 {
                vec![5.0f32; 8]
            } else {
                vec![0.1f32; 8]
            };
            cache
                .write_token_latent(seq, 0, pos, &c_kv, &k_r, Some(&k_idx), StreamHandle::DEFAULT)
                .unwrap();
        }

        let topk = cache.csa2_select_topk(seq, 0, &q_idx, &head_w, 40).unwrap();
        assert_eq!(topk.len(), 10);
        assert!(topk.contains(&0) && topk.contains(&1));
        assert!(topk.contains(&7) && topk.contains(&15) && topk.contains(&23));
        assert!(topk.contains(&37) && topk.contains(&38) && topk.contains(&39));
        assert!(topk.windows(2).all(|w| w[0] < w[1]));

        let scores = cache
            .absorbed_attention_scores(seq, 0, &[1.0; 16], &[1.0; 8], &topk)
            .unwrap();
        assert_eq!(scores.len(), 10);

        let freed = cache.rollback(seq, 16).unwrap();
        assert_eq!(freed, 2);
        assert_eq!(cache.kv_len(seq).unwrap(), 16);
        assert_eq!(cache.csa2_block_meta(seq, 0).unwrap().len(), 1);
    }

    #[test]
    fn dual_scale_fp8_bf16_fp16_roundtrip_and_batch_write_parity() {
        for &dtype in &[MlaDtype::Fp16, MlaDtype::Bf16, MlaDtype::Fp8E4M3] {
            let backend = Arc::new(HostMemoryBackend::new());
            let cfg = MlaConfig {
                num_layers: 2,
                kv_lora_rank: 512,
                qk_rope_head_dim: 64,
                indexer_heads: 4,
                indexer_dim: 16,
                csa2_top_k: 32,
                local_window: 8,
                sink_tokens: 2,
                dtype,
                max_pages: 16,
            };
            let mut cache = MlaCache::new(Arc::clone(&backend), cfg).unwrap();
            let s_single = SeqId(1);
            let s_batch = SeqId(2);
            cache.create_sequence(s_single).unwrap();
            cache.create_sequence(s_batch).unwrap();

            // 37 tokens spanning 3 pages; deliberate 50x dynamic-range gap between c_KV and k_R!
            let n_tok = 37usize;
            let mut c_all = Vec::with_capacity(n_tok * 512);
            let mut r_all = Vec::with_capacity(n_tok * 64);
            let mut idx_all = Vec::with_capacity(n_tok * 64);
            for t in 0..n_tok {
                for d in 0..512 {
                    c_all.push((((t * 17 + d * 13) % 41) as f32 - 20.0) * 0.01); // ~[-0.2, 0.2]
                }
                for d in 0..64 {
                    r_all.push((((t * 11 + d * 7) % 29) as f32 - 14.0) * 0.75); // ~[-10.5, 10.5]
                }
                for d in 0..64 {
                    idx_all.push((((t * 5 + d * 3) % 19) as f32 - 9.0) * 0.1);
                }
            }

            for t in 0..n_tok {
                cache
                    .write_token_latent(
                        s_single,
                        1,
                        t,
                        &c_all[t * 512..(t + 1) * 512],
                        &r_all[t * 64..(t + 1) * 64],
                        Some(&idx_all[t * 64..(t + 1) * 64]),
                        StreamHandle::DEFAULT,
                    )
                    .unwrap();
            }
            let written = cache
                .write_token_latent_batch(
                    s_batch,
                    1,
                    0,
                    &c_all,
                    &r_all,
                    Some(&idx_all),
                    StreamHandle::DEFAULT,
                )
                .unwrap();
            assert_eq!(written, n_tok);

            let tol_ckv = match dtype {
                MlaDtype::Fp16 => 2e-4,
                MlaDtype::Bf16 => 2e-3,
                MlaDtype::Fp8E4M3 => 0.02, // dual-scale preserves full FP8 precision on 0.2-scale c_KV!
            };
            let tol_kr = match dtype {
                MlaDtype::Fp16 => 1e-2,
                MlaDtype::Bf16 => 0.1,
                MlaDtype::Fp8E4M3 => 0.8,
            };

            for t in [0usize, 15, 16, 31, 36] {
                let (c1, r1) = cache.read_token_latent(s_single, 1, t).unwrap();
                let (c2, r2) = cache.read_token_latent(s_batch, 1, t).unwrap();
                // Single-token and batch writes must be bit-identical
                assert_eq!(c1, c2);
                assert_eq!(r1, r2);
                for d in 0..512 {
                    let err = (c1[d] - c_all[t * 512 + d]).abs();
                    assert!(err <= tol_ckv, "{dtype:?} c_KV err={err} > {tol_ckv}");
                }
                for d in 0..64 {
                    let err = (r1[d] - r_all[t * 64 + d]).abs();
                    assert!(err <= tol_kr, "{dtype:?} k_R err={err} > {tol_kr}");
                }
            }

            // Verify GPU layer view offsets match `mla_csa2_sm120.cu` expectations
            let view = cache.gpu_layer_view(s_batch, 1).unwrap();
            assert_eq!(view.kv_len, n_tok as u32);
            assert_eq!(view.page_count, 3);
            assert_eq!(view.kv_dtype_abi, dtype.abi_code());
            assert_eq!(view.tok_stride_bytes as usize, cfg.token_stride_bytes());
        }
    }

    #[test]
    fn cow_fork_isolation_dirty_deltas_and_o1_rollback_refcount_reclaim() {
        let backend = Arc::new(HostMemoryBackend::new());
        let cfg = MlaConfig {
            num_layers: 2,
            kv_lora_rank: 16,
            qk_rope_head_dim: 8,
            indexer_heads: 2,
            indexer_dim: 4,
            csa2_top_k: 16,
            local_window: 4,
            sink_tokens: 2,
            dtype: MlaDtype::Fp16,
            max_pages: 10,
        };
        let mut cache = MlaCache::new(Arc::clone(&backend), cfg).unwrap();
        let parent = SeqId(10);
        let child = SeqId(11);
        cache.create_sequence(parent).unwrap();

        // Populate 20 tokens (2 pages: page 0 full [0..16], page 1 partial [16..20])
        for pos in 0..20 {
            let c = vec![pos as f32 * 0.5; 16];
            let r = vec![pos as f32 * 0.25; 8];
            let k = vec![1.0 + pos as f32 * 0.1; 8];
            cache
                .write_token_latent(parent, 0, pos, &c, &r, Some(&k), StreamHandle::DEFAULT)
                .unwrap();
        }
        assert_eq!(cache.free_page_count(), 8);
        let d_parent = cache.take_dirty_page_deltas(parent).unwrap();
        assert_eq!(d_parent.len(), 2);
        assert_eq!(cache.dirty_page_delta_count(parent).unwrap(), 0);

        // O(1) CoW fork: 0 D2D copies, both pages now refcount=2
        let d2d_before = backend.d2d_copy_count();
        let shared = cache.fork_sequence(parent, child).unwrap();
        assert_eq!(shared, 2);
        assert_eq!(backend.d2d_copy_count(), d2d_before);
        assert_eq!(cache.free_page_count(), 8);
        assert_eq!(cache.stats().shared_cow_pages, 2);

        let d_child = cache.take_dirty_page_deltas(child).unwrap();
        assert_eq!(d_child.len(), 2);

        // Mutating pos=20 in child triggers CoW ONLY on partial page 1 (page 0 stays shared!)
        let child_c20 = vec![99.0f32; 16];
        let child_r20 = vec![-7.0f32; 8];
        cache
            .write_token_latent(
                child,
                0,
                20,
                &child_c20,
                &child_r20,
                None,
                StreamHandle::DEFAULT,
            )
            .unwrap();
        assert_eq!(backend.d2d_copy_count(), d2d_before + 1);
        assert_eq!(cache.free_page_count(), 7);
        assert_eq!(cache.stats().shared_cow_pages, 1);

        // Dirty delta on child reports ONLY the CoW-replaced logical page 1
        let cow_deltas = cache.take_dirty_page_deltas(child).unwrap();
        assert_eq!(cow_deltas.len(), 1);
        assert_eq!(cow_deltas[0].logical_page_idx, 1);
        assert_ne!(
            cache.page_table(parent).unwrap()[1],
            cache.page_table(child).unwrap()[1]
        );
        assert_eq!(
            cache.page_table(parent).unwrap()[0],
            cache.page_table(child).unwrap()[0]
        );

        // Parent token 19 is untouched; child token 19 preserved via D2D CoW copy & token 20 is new
        let (p19, _) = cache.read_token_latent(parent, 0, 19).unwrap();
        let (c19, _) = cache.read_token_latent(child, 0, 19).unwrap();
        let (c20, _) = cache.read_token_latent(child, 0, 20).unwrap();
        assert_eq!(p19, c19);
        assert_eq!(c20[0], 99.0);

        // Rollback child 21 -> 10 frees child's exclusive page 1 (freed=1), keeps shared page 0
        let freed_child = cache.rollback(child, 10).unwrap();
        assert_eq!(freed_child, 1);
        assert_eq!(cache.free_page_count(), 8);

        // Rollback parent 20 -> 0 frees parent's exclusive page 1 (freed=1); page 0 still held by child
        let freed_parent = cache.rollback(parent, 0).unwrap();
        assert_eq!(freed_parent, 1);
        assert_eq!(cache.free_page_count(), 9);
        assert_eq!(cache.stats().shared_cow_pages, 0);

        // Removing child returns final page 0 -> all 10 pages cleanly reclaimed!
        cache.remove_sequence(child).unwrap();
        cache.remove_sequence(parent).unwrap();
        assert_eq!(cache.free_page_count(), 10);
        assert_eq!(cache.stats().used_pages, 0);
    }

    #[test]
    fn csa2_zero_alloc_on_select_matches_full_sort_with_ties_and_block_meta() {
        let backend = Arc::new(HostMemoryBackend::new());
        let cfg = MlaConfig {
            num_layers: 1,
            kv_lora_rank: 16,
            qk_rope_head_dim: 8,
            indexer_heads: 4,
            indexer_dim: 8,
            csa2_top_k: 48,
            local_window: 12,
            sink_tokens: 4,
            dtype: MlaDtype::Fp8E4M3,
            max_pages: 32,
        };
        let mut cache = MlaCache::new(backend, cfg).unwrap();
        let seq = SeqId(7);
        cache.create_sequence(seq).unwrap();

        let n_tok = 256usize;
        let stride = cfg.indexer_heads * cfg.indexer_dim;
        let c = vec![0.1f32; 16];
        let r = vec![0.2f32; 8];
        let mut k_idx_all = vec![0.0f32; n_tok * stride];
        for pos in 0..n_tok {
            // Deliberately quantize key amplitudes into 8 buckets to create heavy score ties!
            let tier = ((pos * 13 + 5) % 8) as f32 * 0.5;
            for d in 0..stride {
                k_idx_all[pos * stride + d] = tier;
            }
            cache
                .write_token_latent(
                    seq,
                    0,
                    pos,
                    &c,
                    &r,
                    Some(&k_idx_all[pos * stride..(pos + 1) * stride]),
                    StreamHandle::DEFAULT,
                )
                .unwrap();
        }

        let q_idx = vec![0.5f32; stride];
        let head_w = vec![0.25f32, 0.5, 0.75, 1.0];

        // Zero-alloc scratch stability check across back-to-back calls
        let mut scratch = Csa2SelectScratch::with_capacity(n_tok);
        let mut out1 = Vec::with_capacity(cfg.csa2_top_k);
        let cap_before = scratch.capacity();
        let out_ptr_before = out1.as_ptr();
        cache
            .csa2_select_topk_into(seq, 0, &q_idx, &head_w, n_tok, &mut scratch, &mut out1)
            .unwrap();
        assert_eq!(scratch.capacity(), cap_before);
        assert_eq!(out1.as_ptr(), out_ptr_before);
        assert_eq!(out1.len(), cfg.csa2_top_k);
        assert!(out1.windows(2).all(|w| w[0] < w[1]));

        // Verify 100% bit-identical to naive O(N log N) full sort
        let mut naive: Vec<(f32, usize)> = (4..n_tok - 12)
            .map(|pos| {
                let mut tot = 0.0f32;
                for h in 0..cfg.indexer_heads {
                    let mut dot = 0.0f32;
                    for d in 0..cfg.indexer_dim {
                        let kv = f16_to_f32(f32_to_f16(
                            k_idx_all[pos * stride + h * cfg.indexer_dim + d],
                        ));
                        dot += q_idx[h * cfg.indexer_dim + d] * kv;
                    }
                    if dot > 0.0 {
                        tot += head_w[h] * dot;
                    }
                }
                (tot, pos)
            })
            .collect();
        naive.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut expected: Vec<usize> = (0..4).collect();
        expected.extend(naive.iter().take(48 - 16).map(|x| x.1));
        expected.extend((n_tok - 12)..n_tok);
        expected.sort_unstable();
        assert_eq!(out1, expected);

        // Verify block metadata populated & coarse block selector preserves sinks/local/sorted order
        let meta = cache.csa2_block_meta(seq, 0).unwrap();
        assert_eq!(meta.len(), n_tok / MLA_PAGE_TOKENS);
        assert!(meta.iter().all(|m| m.valid_tokens == MLA_PAGE_TOKENS as u16 && m.max_head_l2 > 0.0));

        let top_blocks = cache
            .csa2_select_topk_blocks(seq, 0, &q_idx, &head_w, n_tok, 6)
            .unwrap();
        assert_eq!(top_blocks.len(), 6);
        assert!(top_blocks.contains(&0));
        assert!(top_blocks.contains(&(meta.len() - 1)));
        assert!(top_blocks.windows(2).all(|w| w[0] < w[1]));

        // Rollback into middle of a page updates partial-page valid_tokens cleanly
        cache.rollback(seq, 37).unwrap();
        let meta_after = cache.csa2_block_meta(seq, 0).unwrap();
        assert_eq!(meta_after.len(), 3);
        assert_eq!(meta_after[2].valid_tokens, 5);
    }
}
