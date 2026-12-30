//! DeepSeek-V3/V4 Absorbed Multi-Head Latent Attention (MLA) compressed `c_KV` cache
//! + CSA2 (Compressed Sparse Attention v2 / Lightning Indexer) deterministic top-k index.
//!
//! Instead of storing full `n_heads * (d_nope + d_v)` KV pairs, caches ONLY the compressed
//! latent vector `c_KV` (`kv_lora_rank = 512`) and decoupled RoPE key `k_R`
//! (`qk_rope_head_dim = 64`) in 16-token paged slabs (~56x KV memory reduction vs MHA),
//! plus compact CSA2 indexer keys `k_idx` with `O(1)` sequence rollback.

use crate::{
    align_up, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3, fp8_e4m3_to_f32,
    DevicePtr, KvDeviceBackend, KvError, PageId, SeqId, StreamHandle, FP8_E4M3_MAX,
};
use std::collections::HashMap;
use std::sync::Arc;

/// Tokens per physical MLA latent page.
pub const MLA_PAGE_TOKENS: usize = 16;

/// Storage dtype for compressed `c_KV` + `k_R` latent vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MlaDtype {
    Fp16,
    Bf16,
    /// OCP FP8 E4M3FN with per-token FP16 scale.
    Fp8E4M3,
}

impl MlaDtype {
    #[inline]
    pub const fn token_latent_bytes(self, kv_lora_rank: usize, qk_rope_head_dim: usize) -> usize {
        let dims = kv_lora_rank + qk_rope_head_dim;
        match self {
            Self::Fp16 | Self::Bf16 => dims * 2,
            Self::Fp8E4M3 => align_up(dims + 2, 16), // payload bytes + 2B f16 scale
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

    #[inline]
    pub const fn latent_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    #[inline]
    pub const fn layer_page_bytes(&self) -> usize {
        align_up(
            MLA_PAGE_TOKENS
                * self
                    .dtype
                    .token_latent_bytes(self.kv_lora_rank, self.qk_rope_head_dim),
            64,
        )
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
        let mla_bytes = self
            .dtype
            .token_latent_bytes(self.kv_lora_rank, self.qk_rope_head_dim);
        mha_bytes as f64 / mla_bytes.max(1) as f64
    }
}

struct SeqMlaState {
    kv_len: usize,
    pages: Vec<PageId>,
    /// Per-layer CSA2 indexer keys stored as `[layer][pos * indexer_heads * indexer_dim]` FP16.
    indexer_keys: Vec<Vec<u16>>,
}

/// Paged DeepSeek MLA absorbed latent cache with integrated CSA2 Lightning Indexer.
pub struct MlaCache<B: KvDeviceBackend> {
    backend: Arc<B>,
    config: MlaConfig,
    slab_base: DevicePtr,
    layer_page_bytes: usize,
    page_stride_bytes: usize,
    free_pages: Vec<PageId>,
    sequences: HashMap<SeqId, SeqMlaState>,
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
        let layer_page_bytes = config.layer_page_bytes();
        let page_stride_bytes = config.page_stride_bytes();
        let total_bytes = page_stride_bytes
            .checked_mul(config.max_pages)
            .ok_or(KvError::InvalidDimension("MLA slab byte size overflow"))?;
        let slab_base = backend.alloc(total_bytes)?;

        let mut free_pages = Vec::with_capacity(config.max_pages);
        for id in (0..config.max_pages as u32).rev() {
            free_pages.push(PageId(id));
        }

        Ok(Self {
            backend,
            config,
            slab_base,
            layer_page_bytes,
            page_stride_bytes,
            free_pages,
            sequences: HashMap::new(),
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

    pub fn create_sequence(&mut self, seq_id: SeqId) -> Result<(), KvError> {
        if self.sequences.contains_key(&seq_id) {
            return Err(KvError::SequenceAlreadyExists(seq_id));
        }
        self.sequences.insert(
            seq_id,
            SeqMlaState {
                kv_len: 0,
                pages: Vec::new(),
                indexer_keys: (0..self.config.num_layers).map(|_| Vec::new()).collect(),
            },
        );
        Ok(())
    }

    pub fn remove_sequence(&mut self, seq_id: SeqId) -> Result<(), KvError> {
        let seq = self
            .sequences
            .remove(&seq_id)
            .ok_or(KvError::InvalidSequence(seq_id))?;
        self.free_pages.extend(seq.pages);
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
        let seq = self.sequences.get_mut(&seq_id).unwrap();
        for _ in 0..extra {
            seq.pages.push(self.free_pages.pop().unwrap());
        }
        Ok(())
    }

    /// Writes compressed latent `c_KV` (`kv_lora_rank`) + decoupled RoPE key `k_R`
    /// (`qk_rope_head_dim`) + optional CSA2 indexer key `k_idx` (`indexer_heads * indexer_dim`)
    /// at `(seq_id, layer, pos)`.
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
        let page = self.sequences.get(&seq_id).unwrap().pages[page_idx];

        let encoded = self.encode_latent(c_kv, k_r);
        let tok_stride = self
            .config
            .dtype
            .token_latent_bytes(self.config.kv_lora_rank, self.config.qk_rope_head_dim);
        let dst = self
            .layer_page_ptr(page, layer)?
            .byte_add(slot_in_page * tok_stride);
        self.backend.copy_h2d_async(dst, &encoded, stream)?;

        let seq = self.sequences.get_mut(&seq_id).unwrap();
        if pos + 1 > seq.kv_len {
            seq.kv_len = pos + 1;
        }
        if let Some(ki) = k_idx {
            let kvec = &mut seq.indexer_keys[layer];
            let needed = (pos + 1) * idx_stride;
            if kvec.len() < needed {
                kvec.resize(needed, 0);
            }
            let base = pos * idx_stride;
            for (i, &val) in ki.iter().enumerate() {
                kvec[base + i] = f32_to_f16(val);
            }
        }
        Ok(())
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
        let tok_stride = self
            .config
            .dtype
            .token_latent_bytes(self.config.kv_lora_rank, self.config.qk_rope_head_dim);
        let src = self
            .layer_page_ptr(page, layer)?
            .byte_add(slot_in_page * tok_stride);
        let mut raw = vec![0u8; tok_stride];
        self.backend.copy_d2h_sync(&mut raw, src)?;
        Ok(self.decode_latent(&raw))
    }

    /// `O(1)` sequence rollback truncating both paged `c_KV` slabs and CSA2 indexer keys.
    pub fn rollback(&mut self, seq_id: SeqId, new_kv_len: usize) -> Result<usize, KvError> {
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
        let freed = if seq.pages.len() > keep_pages {
            let tail = seq.pages.split_off(keep_pages);
            let n = tail.len();
            self.free_pages.extend(tail);
            n
        } else {
            0
        };
        let idx_stride = self.config.indexer_heads * self.config.indexer_dim;
        for layer_keys in &mut seq.indexer_keys {
            let target = new_kv_len * idx_stride;
            if layer_keys.len() > target {
                layer_keys.truncate(target);
            }
        }
        seq.kv_len = new_kv_len;
        Ok(freed)
    }

    /// CSA2 Lightning Indexer deterministic sparse top-k selection over causal tokens `0..causal_len`.
    ///
    /// Computes `score[t] = sum_{h=0..H} head_weights[h] * max(0.0, dot(q_idx[h], k_idx[t, h]))`.
    /// Always retains `[0..sink_tokens]` and `[causal_len - local_window..causal_len]`, fills the
    /// remaining budget up to `csa2_top_k` with the highest-scoring tokens (deterministic tie-break
    /// by ascending position), and returns indices sorted in ascending order for coalesced GPU gather.
    pub fn csa2_select_topk(
        &self,
        seq_id: SeqId,
        layer: usize,
        q_idx: &[f32],
        head_weights: &[f32],
        causal_len: usize,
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
        if n_tokens <= self.config.csa2_top_k {
            return Ok((0..n_tokens).collect());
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

        let mut selected = Vec::with_capacity(self.config.csa2_top_k.max(mandatory_count));
        for pos in 0..sink_end {
            selected.push(pos);
        }

        let remaining_budget = self.config.csa2_top_k.saturating_sub(mandatory_count);
        if remaining_budget > 0 && local_start > sink_end {
            let mut scored: Vec<(f32, usize)> = Vec::with_capacity(local_start - sink_end);
            for pos in sink_end..local_start {
                let k_base = pos * stride;
                let mut total = 0.0f32;
                for h in 0..h_cnt {
                    let qh = &q_idx[h * h_dim..(h + 1) * h_dim];
                    let kh = &k_all[k_base + h * h_dim..k_base + (h + 1) * h_dim];
                    let mut dot = 0.0f32;
                    for d in 0..h_dim {
                        dot += qh[d] * f16_to_f32(kh[d]);
                    }
                    if dot > 0.0 {
                        total += head_weights[h] * dot;
                    }
                }
                scored.push((total, pos));
            }
            // Deterministic descending score, ascending pos tie-break
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, pos) in scored.iter().take(remaining_budget) {
                selected.push(pos);
            }
        }

        for pos in local_start..n_tokens {
            selected.push(pos);
        }
        selected.sort_unstable();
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

    fn encode_latent(&self, c_kv: &[f32], k_r: &[f32]) -> Vec<u8> {
        let tok_stride = self
            .config
            .dtype
            .token_latent_bytes(self.config.kv_lora_rank, self.config.qk_rope_head_dim);
        let mut out = vec![0u8; tok_stride];
        match self.config.dtype {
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
                let absmax = c_kv
                    .iter()
                    .chain(k_r.iter())
                    .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale_f16 = if absmax == 0.0 {
                    0u16
                } else {
                    f32_to_f16((absmax / FP8_E4M3_MAX).max(1e-7))
                };
                let inv = if scale_f16 == 0 {
                    0.0
                } else {
                    1.0 / f16_to_f32(scale_f16)
                };
                let dims = self.config.latent_dim();
                for (i, &x) in c_kv.iter().chain(k_r.iter()).enumerate() {
                    out[i] = f32_to_fp8_e4m3(x * inv);
                }
                let sb = scale_f16.to_le_bytes();
                out[dims] = sb[0];
                out[dims + 1] = sb[1];
            }
        }
        out
    }

    fn decode_latent(&self, raw: &[u8]) -> (Vec<f32>, Vec<f32>) {
        let rank = self.config.kv_lora_rank;
        let rope = self.config.qk_rope_head_dim;
        let dims = rank + rope;
        let mut all = Vec::with_capacity(dims);
        match self.config.dtype {
            MlaDtype::Fp16 => {
                for i in 0..dims {
                    all.push(f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])));
                }
            }
            MlaDtype::Bf16 => {
                for i in 0..dims {
                    all.push(bf16_to_f32(u16::from_le_bytes([
                        raw[i * 2],
                        raw[i * 2 + 1],
                    ])));
                }
            }
            MlaDtype::Fp8E4M3 => {
                let scale = f16_to_f32(u16::from_le_bytes([raw[dims], raw[dims + 1]]));
                for &b in &raw[..dims] {
                    all.push(fp8_e4m3_to_f32(b) * scale);
                }
            }
        }
        let k_r = all.split_off(rank);
        (all, k_r)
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
        let preset = MlaConfig::deepseek_v4_1(32, MlaDtype::Fp16);
        let ratio = preset.compression_ratio_vs_fp16_mha(128, 128, 128);
        assert!(ratio > 50.0, "expected >50x MLA compression, got {ratio:.1}x");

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

        // Populate 40 tokens; make tokens 7, 15, 23 strongly aligned with query indexer vector
        let q_idx = vec![1.0f32; 8];
        let head_w = vec![1.0f32; 2];
        for pos in 0..40 {
            let c_kv: Vec<f32> = (0..16).map(|i| (pos as f32 * 0.01) + (i as f32 * 0.1)).collect();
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
        // Must preserve sinks (0, 1), local window (37, 38, 39), and top sparse hits (7, 15, 23)
        assert!(topk.contains(&0) && topk.contains(&1));
        assert!(topk.contains(&7) && topk.contains(&15) && topk.contains(&23));
        assert!(topk.contains(&37) && topk.contains(&38) && topk.contains(&39));
        // Must be strictly sorted ascending for coalesced GPU gather
        assert!(topk.windows(2).all(|w| w[0] < w[1]));

        let scores = cache
            .absorbed_attention_scores(seq, 0, &[1.0; 16], &[1.0; 8], &topk)
            .unwrap();
        assert_eq!(scores.len(), 10);

        // O(1) rollback from 40 -> 16 drops 2 pages cleanly
        let freed = cache.rollback(seq, 16).unwrap();
        assert_eq!(freed, 2);
        assert_eq!(cache.kv_len(seq).unwrap(), 16);
    }
}
