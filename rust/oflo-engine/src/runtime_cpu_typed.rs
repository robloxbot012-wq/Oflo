//! Zero-alloc canonical CPU inference runtime (`CpuTypedScratch` + `CpuTypedState` +
//! `forward_token_typed`) executing every architecture validated by [`ValidatedModelContract`].
//!
//! Covers all repaired Oflo v8.2 architectures from one canonical FP32/quantized execution path:
//! - **DeepSeek-V4.1**: single-pass lagged 4-stream mHC Sinkhorn-20, Engram rolling XOR hash,
//!   512-dim K==V MQA + Q-LoRA + offset-448 Normal/YaRN RoPE + `attn_sinks` + SWA-128 + ratio-2
//!   compressed KV + ReLU Lightning Indexer + candidate blocks + inverse RoPE + grouped `wo_a`/`wo_b`,
//!   `sqrt_softplus` + `exp_probs_b` + `swiglu_clamp`.
//! - **DeepSeek-V2 / V3**: matrix-absorbed MLA (`W_UK` absorbed into `q_nope`, compressed `c_KV`+`k_pe`
//!   cache, `W_UV` expansion, legacy `JointKvB` fallback), CSA2 sparse indexer, Normal/YaRN RoPE,
//!   group-limited sigmoid+bias MoE + shared expert.
//! - **Muse-Glimmer**: unweighted embd RMSNorm before layer 0, `[T,T,T,F]` SWA Normal RoPE / global
//!   NoPE, separate `attn_gate` sigmoid before `wo`, sandwich post-norms with `eps = 1e-8`,
//!   `logit_scale` + `final_logit_softcapping`.
//! - **Llama 3 / Llama 4 / Qwen2 / Qwen3 / Qwen3-MoE / Qwen3.5 / GLM-4 / GLM-4.5-Air / Mixtral / Gemma**:
//!   Gemma `embd_scale` & `+1.0` RMSNorm offset, QKV & `attn_output` biases, weighted RMS / parameter-free
//!   L2 QK-norm, orthogonal Normal/NeoX/YaRN/Llama-3 smooth NTK/NoPE temp scaling, Qwen3.5 split
//!   DeltaNet (`silu` gate) & Qwen4Exp fused DeltaNet (`sigmoid` gate), GLM-4 fused `ffn_up`,
//!   Mixtral unfused per-expert tensors, and Llama-4 nonlinear input-scale MoE.

use crate::arch::deepseek41::{
    dsv41_compress_kv_group_f32, dsv41_engram_apply_f32, dsv41_hc_init, dsv41_hc_mix_f32,
    dsv41_hc_post_f32, dsv41_hc_pre_f32, dsv41_lightning_indexer_select_parallel_f32,
    dsv41_mqa_sinks_and_derope_parallel_f32, DeepSeek41LayerKvCache,
};
use crate::arch::{
    apply_rope_f32, logit_scale_softcap_f32, rms_norm_offset_f32, rms_norm_unweighted_f32,
    route_moe_canonical_with_scratch_f32, sigmoid_f32, silu_f32, softplus_f32, swiglu_clamp_f32,
    MoeGatingFunc, MoeRouterScratch,
};
use crate::contract::{
    DeltaNetLayerBinding, DeltaNetLayout, DenseFfnBinding, ExpertStorageBinding, FfnActivationKind,
    GqaLayerBinding, MlaKvUpBinding, MlaLayerBinding, MlaQueryBinding, NormKind, PostNormMode,
    QkNormSpec, TensorId, ValidatedFfn, ValidatedLayerContract, ValidatedMixer,
    ValidatedModelContract,
};
use std::ops::Range;
use crate::parity_tap::{
    emit_moe_router_tap, emit_parity_tap, ParityStage, ParityTapSink,
};

/// Zero-alloc weight access abstraction for [`forward_token_typed`].
///
/// Implemented over `GgufWeightStore` (production quantized GEMV via `oflo-cpu`) and in-memory
/// FP32 weight banks (unit tests & synthetic parity fixtures).
pub trait CpuTypedWeightReader {
    /// Gathers row `row_idx` of a 2D embedding table `[d_row, n_rows]` into `out[..d_row]`.
    fn gather_row_f32(&self, id: TensorId, row_idx: usize, out: &mut [f32]) -> Result<(), String>;

    /// Copies a 1D tensor (norm / bias / sink / scale) into `out`.
    fn read_1d_f32(&self, id: TensorId, out: &mut [f32]) -> Result<(), String>;

    /// Optional length (first dim) of a 1D tensor, used to distinguish full-vector QK-Norm
    /// (`[n_head * head_dim]`, e.g. OLMoE/OLMo2) from per-head QK-Norm (`[head_dim]`, e.g. Qwen3).
    fn tensor_1d_len(&self, _id: TensorId) -> Option<usize> {
        None
    }

    /// Computes `out = W @ x` for a 2D weight matrix `[in_dim, out_dim]` (GGML `[ne0, ne1]`).
    fn matvec_2d(&self, id: TensorId, x: &[f32], out: &mut [f32]) -> Result<(), String>;

    /// Computes `out += scale * (W @ x)` for a 2D weight matrix `[in_dim, out_dim]`.
    fn matvec_2d_scaled_add(
        &self,
        id: TensorId,
        x: &[f32],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String>;

    /// Computes `out = W[slice] @ x` for a 3D tensor `[ne0, ne1, ne2]`:
    /// - When `transposed == false`: `W[slice]` is `[in_dim=ne0, out_dim=ne1]` (`out[r] = dot(W[slice, r, :], x)`).
    /// - When `transposed == true`: `W[slice]` is `[out_dim=ne0, in_dim=ne1]` (`out[c] = sum_r W[slice, r, c] * x[r]`).
    fn matvec_3d_slice(
        &self,
        id: TensorId,
        slice_idx: usize,
        transposed: bool,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String>;

    /// Computes `out += scale * (W[slice] @ x)` for a 3D tensor `[in_dim, out_dim, n_slices]`.
    fn matvec_3d_slice_scaled_add(
        &self,
        id: TensorId,
        slice_idx: usize,
        x: &[f32],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String>;

    /// Optional fast-path accessor returning raw/Tile128 2D weight bytes for PCIe-streamed
    /// batched GPU prefill of RAM-resident overflow layers (`StandardGpuRuntime`).
    fn load_2d_raw_for_gpu(
        &self,
        _id: TensorId,
    ) -> Result<Option<crate::runtime_std_gpu::LoadedMatrix2d>, String> {
        Ok(None)
    }

    /// Optional CPU [`oflo_cpu::SpinPool`] for parallelizing compute-heavy CPU stages
    /// (e.g., 64-head DeepSeek-V4.1 MQA and 32-head ReLU Lightning Indexer).
    fn cpu_pool(&self) -> Option<&oflo_cpu::SpinPool> {
        None
    }

    /// Optional parallel prefetch hint for routed MoE expert triples `(gate, up, down)` so
    /// cold Tier-2/Tier-3 NVMe slices load concurrently at high queue depth before compute.
    fn prefetch_moe_slices(
        &self,
        _gate: TensorId,
        _up: TensorId,
        _down: TensorId,
        _expert_ids: &[usize],
    ) {
    }
}

// ============================================================================
// Per-Layer KV / SSM State Bank
// ============================================================================

/// Per-layer recurrent or KV cache state for [`CpuTypedState`].
#[derive(Debug, Clone)]
pub enum LayerKvState {
    /// FP16 (`u16` IEEE-754 binary16) GQA KV cache — halves host RAM usage vs FP32.
    Gqa {
        k: Vec<u16>,
        v: Vec<u16>,
        k_stride: usize,
        v_stride: usize,
        max_len: usize,
        len: usize,
    },
    Mla {
        c_kv: Vec<f32>,
        k_pe: Vec<f32>,
        idx_k: Vec<f32>,
        kv_lora_rank: usize,
        rope_dim: usize,
        idx_dim: usize,
        max_len: usize,
        len: usize,
    },
    DeepSeek41(Box<DeepSeek41LayerKvCache>),
    DeltaNet {
        /// `[time_step_rank * state_size * state_size]`
        recurrent: Vec<f32>,
        /// Optional causal Conv1D ring buffer `[conv_kernel * qkv_dim]`
        conv_ring: Vec<f32>,
        conv_pos: usize,
    },
}

/// Complete sequence state across all layers (allocated once per sequence).
#[derive(Debug, Clone)]
pub struct CpuTypedState {
    pub layers: Vec<LayerKvState>,
    /// Recent token history ring for DeepSeek-V4.1 Engram rolling XOR hash.
    pub token_history: Vec<i32>,
}

impl CpuTypedState {
    pub fn new(contract: &ValidatedModelContract, max_seq_len: usize) -> Self {
        Self::new_for_layer_range(contract, max_seq_len, None)
    }

    /// Allocates per-layer KV/SSM state only for layers inside `active_layers` (or all layers
    /// when `None`), saving host RAM on `oflo-rpc` stage workers.
    pub fn new_for_layer_range(
        contract: &ValidatedModelContract,
        max_seq_len: usize,
        active_layers: Option<Range<usize>>,
    ) -> Self {
        let mut layers = Vec::with_capacity(contract.n_layer);
        for (il, l) in contract.layers.iter().enumerate() {
            let is_active = active_layers
                .as_ref()
                .is_none_or(|r| r.contains(&il));
            let layer_max = if is_active { max_seq_len } else { 0 };
            match &l.mixer {
                ValidatedMixer::Gqa(g) => {
                    let ks = g.n_kv_head * g.key_head_dim;
                    let vs = g.n_kv_head * g.value_head_dim;
                    layers.push(LayerKvState::Gqa {
                        k: vec![0u16; layer_max * ks],
                        v: vec![0u16; layer_max * vs],
                        k_stride: ks,
                        v_stride: vs,
                        max_len: layer_max,
                        len: 0,
                    });
                }
                ValidatedMixer::Mla(m) => {
                    let idx_dim = m.csa2.map_or(0, |c| c.head_dim);
                    layers.push(LayerKvState::Mla {
                        c_kv: vec![0.0; layer_max * m.kv_lora_rank],
                        k_pe: vec![0.0; layer_max * m.rope_dim],
                        idx_k: vec![0.0; layer_max * idx_dim],
                        kv_lora_rank: m.kv_lora_rank,
                        rope_dim: m.rope_dim,
                        idx_dim,
                        max_len: layer_max,
                        len: 0,
                    });
                }
                ValidatedMixer::DeepSeek41(d) => {
                    let ratio = (d.compress_ratio as usize).max(1);
                    let max_comp = if d.compress_ratio > 0
                        && d.kv_source_layer == il as i32
                        && layer_max > 0
                    {
                        layer_max.div_ceil(ratio)
                    } else {
                        0
                    };
                    layers.push(LayerKvState::DeepSeek41(Box::new(
                        DeepSeek41LayerKvCache::new(
                            d.head_dim,
                            d.indexer_head_size,
                            layer_max,
                            max_comp,
                            ratio,
                        ),
                    )));
                }
                ValidatedMixer::DeltaNet(dn) => {
                    let rec_len = if is_active {
                        dn.time_step_rank * dn.state_size * dn.state_size
                    } else {
                        0
                    };
                    let qkv_dim = (2 * dn.group_count + dn.time_step_rank) * dn.state_size;
                    let conv_len = if is_active {
                        dn.conv_kernel * qkv_dim
                    } else {
                        0
                    };
                    layers.push(LayerKvState::DeltaNet {
                        recurrent: vec![0.0; rec_len],
                        conv_ring: vec![0.0; conv_len],
                        conv_pos: 0,
                    });
                }
            }
        }
        Self {
            layers,
            token_history: Vec::with_capacity(max_seq_len),
        }
    }

    pub fn rollback(&mut self, contract: &ValidatedModelContract, new_len: usize) {
        let _ = self.try_rollback(contract, new_len);
    }

    /// Atomically rolls back all per-layer KV/SSM state to `new_len`.
    ///
    /// Pre-validates every DeepSeek-V4.1 layer before mutating any state so a rejected deep
    /// odd-position rollback never partially wipes `kv_source` layers while leaving sibling
    /// layers truncated — allowing callers to retry cleanly at `new_len & !1` without desync.
    pub fn try_rollback(
        &mut self,
        contract: &ValidatedModelContract,
        new_len: usize,
    ) -> Result<(), String> {
        if new_len > 0 {
            for (st, l) in self.layers.iter().zip(&contract.layers) {
                if let (LayerKvState::DeepSeek41(c), ValidatedMixer::DeepSeek41(d)) = (st, &l.mixer)
                {
                    let eff_ratio = if d.kv_source_layer == l.layer_idx as i32 {
                        d.compress_ratio as usize
                    } else {
                        0
                    };
                    if !c.can_rollback(new_len, eff_ratio) {
                        return Err(format!(
                            "DeepSeek41 layer {} cannot roll back to odd new_len={} \
                             (ratio={}, ring_cap={}); state preserved for aligned retry",
                            l.layer_idx, new_len, eff_ratio, c.pending_rollback_ring.capacity
                        ));
                    }
                }
            }
        }
        self.token_history.truncate(new_len);
        let mut first_err: Option<String> = None;
        for (st, l) in self.layers.iter_mut().zip(&contract.layers) {
            match (st, &l.mixer) {
                (LayerKvState::Gqa { len, .. }, _) | (LayerKvState::Mla { len, .. }, _) => {
                    *len = (*len).min(new_len);
                }
                (LayerKvState::DeepSeek41(c), ValidatedMixer::DeepSeek41(d)) => {
                    let eff_ratio = if d.kv_source_layer == l.layer_idx as i32 {
                        d.compress_ratio as usize
                    } else {
                        0
                    };
                    if let Err(err) = c.rollback(new_len, eff_ratio) {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
                (
                    LayerKvState::DeltaNet {
                        recurrent,
                        conv_ring,
                        conv_pos,
                    },
                    _,
                ) if new_len == 0 => {
                    recurrent.fill(0.0);
                    conv_ring.fill(0.0);
                    *conv_pos = 0;
                }
                _ => {}
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

// ============================================================================
// Zero-Alloc Reusable Scratch Workspace
// ============================================================================

/// Pointer + capacity snapshot proving `alloc_count == 0` across forward steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTypedScratchFingerprint {
    pub ptrs_and_caps: Vec<(usize, usize)>,
}

/// Unified zero-alloc scratch workspace sized once from [`ValidatedModelContract`].
#[derive(Debug, Clone)]
pub struct CpuTypedScratch {
    pub hidden: Vec<f32>,
    pub residual: Vec<f32>,
    pub normed: Vec<f32>,
    pub norm_w: Vec<f32>,
    pub post_norm_w: Vec<f32>,
    pub post_norm_tmp: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub bias_tmp: Vec<f32>,
    // Attention / MLA / DeltaNet buffers
    pub q_raw: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub q_gate: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub q_norm_w: Vec<f32>,
    pub k_norm_w: Vec<f32>,
    pub attn_ctx: Vec<f32>,
    pub q_latent: Vec<f32>,
    pub q_latent_norm: Vec<f32>,
    pub q_absorbed: Vec<f32>,
    pub q_rope: Vec<f32>,
    pub kv_a: Vec<f32>,
    pub c_kv: Vec<f32>,
    pub k_pe: Vec<f32>,
    pub mla_latent_ctx: Vec<f32>,
    pub mla_kv_b_out: Vec<f32>,
    pub wo_a_out: Vec<f32>,
    pub attn_sinks: Vec<f32>,
    // DeltaNet buffers
    pub ssm_qkv: Vec<f32>,
    pub ssm_gate: Vec<f32>,
    pub ssm_alpha: Vec<f32>,
    pub ssm_beta: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub ssm_dt_bias: Vec<f32>,
    pub ssm_norm_w: Vec<f32>,
    pub ssm_pred: Vec<f32>,
    pub ssm_raw_out: Vec<f32>,
    pub ssm_normed: Vec<f32>,
    pub ssm_concat: Vec<f32>,
    // DeepSeek-V4.1 mHC + compressor + indexer + Engram buffers
    pub hc_streams: Vec<f32>,
    pub hc_residual: Vec<f32>,
    pub hc_flat_norm: Vec<f32>,
    pub hc_mixes: Vec<f32>,
    pub hc_scale: Vec<f32>,
    pub hc_base: Vec<f32>,
    pub comp_state_kv: Vec<f32>,
    pub comp_state_score: Vec<f32>,
    pub comp_latent: Vec<f32>,
    pub comp_norm_w: Vec<f32>,
    pub comp_ik: Vec<f32>,
    pub comp_ik_norm_w: Vec<f32>,
    pub idx_q: Vec<f32>,
    pub idx_w: Vec<f32>,
    pub idx_scores: Vec<f32>,
    pub idx_ranked: Vec<(f32, usize)>,
    pub cand_block_scores: Vec<(f32, usize)>,
    /// Reusable per-token top-k compressed row indices for layer-major batched prefill.
    pub batch_topk: Vec<Vec<usize>>,
    /// Source layer index currently populating `batch_topk`.
    pub batch_topk_layer: Option<usize>,
    /// Reusable per-token candidate block indices for layer-major batched prefill.
    pub batch_cand_blocks: Vec<Vec<usize>>,
    /// Source layer index currently populating `batch_cand_blocks`.
    pub batch_cand_layer: Option<usize>,
    /// Scratch buffer for unused candidate block output when `is_cand_source == false`.
    pub cand_blocks_scratch: Vec<usize>,
    pub engram_ids: Vec<i32>,
    pub engram_rows: Vec<f32>,
    pub engram_kv_out: Vec<f32>,
    pub engram_gate_w: Vec<f32>,
    pub engram_x_norm: Vec<f32>,
    pub engram_k_norm: Vec<f32>,
    // FFN / MoE buffers
    pub router_logits: Vec<f32>,
    pub router_bias: Vec<f32>,
    pub router_scratch: MoeRouterScratch,
    pub routed_selected: Vec<(usize, f32)>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_fused_gu: Vec<f32>,
    pub ffn_acc: Vec<f32>,
    pub shexp_gate_inp: Vec<f32>,
    pub scaled_in: Vec<f32>,
}

impl CpuTypedScratch {
    pub fn new(contract: &ValidatedModelContract, max_seq_len: usize) -> Self {
        let d_emb = contract.d_emb;
        let mut max_q_raw = d_emb;
        let mut max_q = d_emb;
        let mut max_k = d_emb;
        let mut max_v = d_emb;
        let mut max_hd = 64usize;
        let mut max_qlora = 1usize;
        let mut max_kvlora = 1usize;
        let mut max_rope = 1usize;
        let mut max_nh = 1usize;
        let mut max_kvb = 1usize;
        let mut max_wo_a = 1usize;
        let mut max_ffn = 1usize;
        let mut max_experts = 1usize;
        let mut max_topk = 1usize;
        let mut max_groups = 1usize;
        let mut max_idx_q = 1usize;
        let mut max_idx_h = 1usize;
        let mut max_idx_d = 1usize;
        let mut max_ssm_d = 1usize;
        let mut max_ssm_r = 1usize;
        let mut max_ssm_qkv = 1usize;

        for l in &contract.layers {
            match &l.mixer {
                ValidatedMixer::Gqa(g) => {
                    let qd = g.n_head * g.key_head_dim;
                    max_q = max_q.max(qd).max(g.n_head * g.value_head_dim);
                    max_q_raw = max_q_raw.max(if g.gated_q_interleaved { 2 * qd } else { qd });
                    max_k = max_k.max(g.n_kv_head * g.key_head_dim);
                    max_v = max_v.max(g.n_kv_head * g.value_head_dim);
                    max_hd = max_hd.max(g.key_head_dim).max(g.value_head_dim);
                    max_nh = max_nh.max(g.n_head);
                }
                ValidatedMixer::Mla(m) => {
                    let qkd = m.qk_nope_head_dim + m.rope_dim;
                    max_q_raw = max_q_raw.max(m.n_head * qkd);
                    max_q = max_q.max(m.n_head * m.v_head_dim).max(m.n_head * qkd);
                    max_nh = max_nh.max(m.n_head);
                    max_kvlora = max_kvlora.max(m.kv_lora_rank);
                    max_rope = max_rope.max(m.rope_dim);
                    if let MlaQueryBinding::LoRa { q_lora_rank, .. } = m.q_proj {
                        max_qlora = max_qlora.max(q_lora_rank);
                    }
                    max_kvb = max_kvb.max(m.n_head * (m.qk_nope_head_dim + m.v_head_dim));
                }
                ValidatedMixer::DeepSeek41(d) => {
                    max_nh = max_nh.max(d.n_head);
                    max_hd = max_hd.max(d.head_dim);
                    max_qlora = max_qlora.max(d.q_lora_rank);
                    max_q = max_q.max(d.n_head * d.head_dim);
                    max_wo_a = max_wo_a.max(d.o_group_count * d.o_lora_rank);
                    max_idx_h = max_idx_h.max(d.indexer_n_head);
                    max_idx_d = max_idx_d.max(d.indexer_head_size);
                    max_idx_q = max_idx_q.max(d.indexer_n_head * d.indexer_head_size);
                }
                ValidatedMixer::DeltaNet(dn) => {
                    max_ssm_d = max_ssm_d.max(dn.state_size);
                    max_ssm_r = max_ssm_r.max(dn.time_step_rank);
                    max_ssm_qkv = max_ssm_qkv
                        .max((2 * dn.group_count + dn.time_step_rank) * dn.state_size);
                }
            }
            match &l.ffn {
                ValidatedFfn::Dense { binding, .. } => {
                    let fd = match *binding {
                        DenseFfnBinding::Split { ffn_dim, .. }
                        | DenseFfnBinding::FusedGateUp { ffn_dim, .. } => ffn_dim,
                    };
                    max_ffn = max_ffn.max(fd);
                }
                ValidatedFfn::Moe {
                    n_experts,
                    expert_dim,
                    router_cfg,
                    shared,
                    ..
                } => {
                    max_experts = max_experts.max(*n_experts);
                    max_topk = max_topk.max(router_cfg.top_k);
                    max_groups = max_groups.max(router_cfg.n_groups);
                    max_ffn = max_ffn.max(*expert_dim);
                    if let Some(sh) = shared {
                        max_ffn = max_ffn.max(sh.shared_dim);
                    }
                }
            }
        }

        let hc_mult = contract.dsv41_hc_mult.unwrap_or(1);
        let (e_cols, e_row_dim) = contract
            .dsv41_engram
            .as_ref()
            .map(|e| (e.n_cols(), e.n_cols() * e.head_dim))
            .unwrap_or((0, 0));

        Self {
            hidden: vec![0.0; d_emb],
            residual: vec![0.0; d_emb],
            normed: vec![0.0; d_emb],
            norm_w: vec![0.0; d_emb.max(max_qlora).max(max_kvlora).max(max_hd)],
            post_norm_w: vec![0.0; d_emb],
            post_norm_tmp: vec![0.0; d_emb],
            proj_out: vec![0.0; d_emb],
            bias_tmp: vec![0.0; max_q.max(max_k).max(max_v).max(d_emb)],
            q_raw: vec![0.0; max_q_raw],
            q_buf: vec![0.0; max_q],
            q_gate: vec![0.0; max_q],
            k_buf: vec![0.0; max_k.max(max_hd)],
            v_buf: vec![0.0; max_v],
            q_norm_w: vec![0.0; max_q.max(max_hd)],
            k_norm_w: vec![0.0; max_k.max(max_hd)],
            attn_ctx: vec![0.0; max_q],
            q_latent: vec![0.0; max_qlora],
            q_latent_norm: vec![0.0; max_qlora],
            q_absorbed: vec![0.0; max_nh * max_kvlora],
            q_rope: vec![0.0; max_nh * max_rope],
            kv_a: vec![0.0; max_kvlora + max_rope],
            c_kv: vec![0.0; max_kvlora],
            k_pe: vec![0.0; max_rope],
            mla_latent_ctx: vec![0.0; max_nh * max_kvlora],
            mla_kv_b_out: vec![0.0; max_kvb],
            wo_a_out: vec![0.0; max_wo_a],
            attn_sinks: vec![0.0; max_nh],
            ssm_qkv: vec![0.0; max_ssm_qkv],
            ssm_gate: vec![0.0; max_ssm_r * max_ssm_d],
            ssm_alpha: vec![0.0; max_ssm_r],
            ssm_beta: vec![0.0; max_ssm_r],
            ssm_a: vec![0.0; max_ssm_r],
            ssm_dt_bias: vec![0.0; max_ssm_r],
            ssm_norm_w: vec![0.0; max_ssm_d],
            ssm_pred: vec![0.0; max_ssm_d],
            ssm_raw_out: vec![0.0; max_ssm_d],
            ssm_normed: vec![0.0; max_ssm_d],
            ssm_concat: vec![0.0; max_ssm_r * max_ssm_d],
            hc_streams: vec![0.0; hc_mult * d_emb],
            hc_residual: vec![0.0; hc_mult * d_emb],
            hc_flat_norm: vec![0.0; hc_mult * d_emb],
            hc_mixes: vec![0.0; (2 + hc_mult) * hc_mult],
            hc_scale: vec![0.0; 3],
            hc_base: vec![0.0; (2 + hc_mult) * hc_mult],
            comp_state_kv: vec![0.0; max_hd],
            comp_state_score: vec![0.0; max_hd],
            comp_latent: vec![0.0; max_hd],
            comp_norm_w: vec![0.0; max_hd],
            comp_ik: vec![0.0; max_idx_d],
            comp_ik_norm_w: vec![0.0; max_idx_d],
            idx_q: vec![0.0; max_idx_q],
            idx_w: vec![0.0; max_idx_h],
            idx_scores: vec![0.0; max_seq_len.max(1)],
            idx_ranked: Vec::with_capacity(max_seq_len.max(1)),
            cand_block_scores: Vec::with_capacity(max_seq_len.max(1)),
            batch_topk: Vec::new(),
            batch_topk_layer: None,
            batch_cand_blocks: Vec::new(),
            batch_cand_layer: None,
            cand_blocks_scratch: Vec::new(),
            engram_ids: vec![0; e_cols],
            engram_rows: vec![0.0; e_row_dim],
            engram_kv_out: vec![0.0; (hc_mult + 1) * d_emb],
            engram_gate_w: vec![0.0; hc_mult * d_emb],
            engram_x_norm: vec![0.0; d_emb],
            engram_k_norm: vec![0.0; d_emb],
            router_logits: vec![0.0; max_experts],
            router_bias: vec![0.0; max_experts],
            router_scratch: MoeRouterScratch::with_capacity(max_experts, max_groups),
            routed_selected: Vec::with_capacity(max_topk),
            ffn_gate: vec![0.0; max_ffn],
            ffn_up: vec![0.0; max_ffn],
            ffn_fused_gu: vec![0.0; 2 * max_ffn],
            ffn_acc: vec![0.0; d_emb],
            shexp_gate_inp: vec![0.0; d_emb],
            scaled_in: vec![0.0; d_emb],
        }
    }

    pub fn fingerprint(&self) -> CpuTypedScratchFingerprint {
        CpuTypedScratchFingerprint {
            ptrs_and_caps: vec![
                (self.hidden.as_ptr() as usize, self.hidden.capacity()),
                (self.normed.as_ptr() as usize, self.normed.capacity()),
                (self.q_buf.as_ptr() as usize, self.q_buf.capacity()),
                (self.k_buf.as_ptr() as usize, self.k_buf.capacity()),
                (self.v_buf.as_ptr() as usize, self.v_buf.capacity()),
                (self.attn_ctx.as_ptr() as usize, self.attn_ctx.capacity()),
                (self.ffn_gate.as_ptr() as usize, self.ffn_gate.capacity()),
                (self.ffn_up.as_ptr() as usize, self.ffn_up.capacity()),
                (self.hc_streams.as_ptr() as usize, self.hc_streams.capacity()),
                (
                    self.routed_selected.as_ptr() as usize,
                    self.routed_selected.capacity(),
                ),
            ],
        }
    }
}

// ============================================================================
// Top-Level Canonical Token Forward Pass (Zero Heap Allocations!)
// ============================================================================

/// Applies either RMSNorm (with optional weight offset) or mean-centering LayerNorm (with optional bias).
#[inline]
pub(crate) fn apply_norm_kind_f32<W: CpuTypedWeightReader>(
    x: &[f32],
    weight_id: TensorId,
    norm_kind: NormKind,
    weights: &W,
    norm_w: &mut [f32],
    bias_tmp: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    let n = x.len();
    weights.read_1d_f32(weight_id, &mut norm_w[..n])?;
    match norm_kind {
        NormKind::RmsNorm { eps, weight_offset } => {
            rms_norm_offset_f32(x, &norm_w[..n], eps, weight_offset, &mut out[..n]);
        }
        NormKind::LayerNorm { eps, bias } => {
            let mut mean = 0.0_f64;
            for &v in x {
                mean += v as f64;
            }
            mean /= n.max(1) as f64;
            let mut var = 0.0_f64;
            for &v in x {
                let d = (v as f64) - mean;
                var += d * d;
            }
            var /= n.max(1) as f64;
            let inv_std = (1.0_f64 / (var + eps as f64).sqrt()) as f32;
            let mean_f32 = mean as f32;
            if let Some(bias_id) = bias {
                weights.read_1d_f32(bias_id, &mut bias_tmp[..n])?;
                for i in 0..n {
                    out[i] = (x[i] - mean_f32) * inv_std * norm_w[i] + bias_tmp[i];
                }
            } else {
                for i in 0..n {
                    out[i] = (x[i] - mean_f32) * inv_std * norm_w[i];
                }
            }
        }
    }
    Ok(())
}

/// Tanh-approximated GELU activation matching PyTorch/GGML `gelu_tanh`.
#[inline]
pub(crate) fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).tanh())
}

/// Applies the layer's FFN activation function (`SwiGlu`, `GeGlu`, `Gelu`, `Silu`).
#[inline]
pub(crate) fn apply_ffn_activation_f32(
    kind: FfnActivationKind,
    gate: f32,
    up: f32,
    swiglu_clamp: f32,
) -> f32 {
    match kind {
        FfnActivationKind::SwiGlu => swiglu_clamp_f32(gate, up, swiglu_clamp),
        FfnActivationKind::GeGlu => {
            let mut g = gelu_tanh_f32(gate);
            let mut u = up;
            if swiglu_clamp > 0.0 {
                g = g.min(swiglu_clamp);
                u = u.clamp(-swiglu_clamp, swiglu_clamp);
            }
            g * u
        }
        FfnActivationKind::Gelu => gelu_tanh_f32(gate) * up,
        FfnActivationKind::Silu => silu_f32(gate) * up,
    }
}

/// Embeds `tokens` into `hidden_out[..tokens.len() * stream_w]` using the validated contract
/// (applying `embd_scale`, Muse-Glimmer unweighted RMSNorm, or DeepSeek-V4.1 4-stream mHC init).
pub fn embed_tokens_typed<W: CpuTypedWeightReader>(
    contract: &ValidatedModelContract,
    weights: &W,
    tokens: &[u32],
    hidden_out: &mut [f32],
) -> Result<(), String> {
    let d_emb = contract.d_emb;
    let hc_mult = contract.dsv41_hc_mult.unwrap_or(1);
    let stream_w = d_emb * hc_mult;
    if hidden_out.len() < tokens.len() * stream_w {
        return Err(format!(
            "embed_tokens_typed: hidden_out len {} < {}",
            hidden_out.len(),
            tokens.len() * stream_w
        ));
    }
    let mut row = vec![0.0_f32; d_emb];
    for (ti, &tok) in tokens.iter().enumerate() {
        weights.gather_row_f32(contract.tok_embd, tok as usize, &mut row)?;
        if (contract.embd_scale - 1.0).abs() > 0.0 {
            for v in &mut row {
                *v *= contract.embd_scale;
            }
        }
        if contract.embd_unweighted_rms_norm {
            let mut ssq = 0.0_f64;
            for &v in &row {
                ssq += (v as f64) * (v as f64);
            }
            let inv = (1.0_f64 / ((ssq / (d_emb as f64)) + (contract.rms_eps as f64)).sqrt()) as f32;
            for v in &mut row {
                *v *= inv;
            }
        }
        if hc_mult == 4 {
            dsv41_hc_init(&row, &mut hidden_out[ti * stream_w..(ti + 1) * stream_w]);
        } else {
            hidden_out[ti * stream_w..ti * stream_w + d_emb].copy_from_slice(&row);
        }
    }
    Ok(())
}

/// Computes final output norm + LM head + `logit_scale` + `final_logit_softcap` over `hidden_in`.
pub fn lm_head_typed<W: CpuTypedWeightReader>(
    contract: &ValidatedModelContract,
    weights: &W,
    scratch: &mut CpuTypedScratch,
    hidden_in: &[f32],
    batch_tokens: usize,
    logits_out: &mut [f32],
) -> Result<(), String> {
    let d_emb = contract.d_emb;
    let hc_mult = contract.dsv41_hc_mult.unwrap_or(1);
    let stream_w = d_emb * hc_mult;
    let vocab = contract.vocab_size;
    if hidden_in.len() < batch_tokens * stream_w {
        return Err(format!(
            "lm_head_typed: hidden_in len {} < {}",
            hidden_in.len(),
            batch_tokens * stream_w
        ));
    }
    if logits_out.len() < batch_tokens * vocab {
        return Err(format!(
            "lm_head_typed: logits_out len {} < {}",
            logits_out.len(),
            batch_tokens * vocab
        ));
    }
    for ti in 0..batch_tokens {
        let h_slice = &hidden_in[ti * stream_w..ti * stream_w + d_emb];
        apply_norm_kind_f32(
            h_slice,
            contract.output_norm,
            contract.output_norm_kind,
            weights,
            &mut scratch.norm_w,
            &mut scratch.bias_tmp,
            &mut scratch.normed,
        )?;
        let logits = &mut logits_out[ti * vocab..(ti + 1) * vocab];
        weights.matvec_2d(contract.lm_head, &scratch.normed[..d_emb], logits)?;
        logit_scale_softcap_f32(logits, contract.logit_scale, contract.final_logit_softcap);
    }
    Ok(())
}

/// Executes a contiguous slice of validated layers `layer_range` in-place on `hidden_io`
/// (`[batch_tokens * stream_w]`) for distributed `--rpc` stages and local stage dispatch.
///
/// Supports ALL validated architectures (GQA, MLA, DeepSeek-V4.1 mHC, DeltaNet, Dense, MoE).
/// When `compute_lm_head` is `true` and `logits_out` is `Some`, writes `[batch_tokens * vocab]`
/// logits after executing `layer_range`.
#[allow(clippy::too_many_arguments)]
pub fn forward_contract_layer_range<W: CpuTypedWeightReader>(
    contract: &ValidatedModelContract,
    weights: &W,
    state: &mut CpuTypedState,
    scratch: &mut CpuTypedScratch,
    start_pos: usize,
    layer_range: Range<usize>,
    hidden_io: &mut [f32],
    batch_tokens: usize,
    compute_lm_head: bool,
    logits_out: Option<&mut Vec<f32>>,
) -> Result<(), String> {
    if batch_tokens == 0 {
        if let Some(out) = logits_out {
            out.clear();
        }
        return Ok(());
    }
    let d_emb = contract.d_emb;
    let hc_mult = contract.dsv41_hc_mult.unwrap_or(1);
    let stream_w = d_emb * hc_mult;
    if hidden_io.len() < batch_tokens * stream_w {
        return Err(format!(
            "forward_contract_layer_range: hidden_io len {} < {} (batch={batch_tokens}, stream_w={stream_w})",
            hidden_io.len(),
            batch_tokens * stream_w
        ));
    }
    let lo = layer_range.start.min(contract.n_layer);
    let hi = layer_range.end.min(contract.n_layer);

    if contract.dsv41_hc_mult.is_some() {
        let hc_dim = 4 * d_emb;
        for ti in 0..batch_tokens {
            let pos = start_pos + ti;
            let token_id = state.token_history.get(pos).copied().unwrap_or(0) as u32;
            scratch.hc_streams[..hc_dim]
                .copy_from_slice(&hidden_io[ti * stream_w..ti * stream_w + hc_dim]);
            forward_dsv41_layer_range(
                contract,
                weights,
                state,
                scratch,
                token_id,
                pos,
                lo..hi,
                &mut None,
            )?;
            hidden_io[ti * stream_w..ti * stream_w + hc_dim]
                .copy_from_slice(&scratch.hc_streams[..hc_dim]);
            if hi == contract.n_layer {
                // Collapsed single-stream hidden state placed in stream 0 for lm_head
                hidden_io[ti * stream_w..ti * stream_w + d_emb]
                    .copy_from_slice(&scratch.hidden[..d_emb]);
            }
        }
    } else {
        for ti in 0..batch_tokens {
            let pos = start_pos + ti;
            scratch.hidden[..d_emb]
                .copy_from_slice(&hidden_io[ti * stream_w..ti * stream_w + d_emb]);
            for il in lo..hi {
                forward_standard_layer(
                    &contract.layers[il],
                    weights,
                    &mut state.layers[il],
                    scratch,
                    pos,
                    &mut None,
                )?;
            }
            hidden_io[ti * stream_w..ti * stream_w + d_emb]
                .copy_from_slice(&scratch.hidden[..d_emb]);
        }
    }

    if compute_lm_head {
        if let Some(out) = logits_out {
            out.resize(batch_tokens * contract.vocab_size, 0.0);
            lm_head_typed(contract, weights, scratch, hidden_io, batch_tokens, out)?;
        }
    }
    Ok(())
}

/// Executes a single token through a subset of DeepSeek-V4.1 mHC layers `layer_range`
/// starting from `scratch.hc_streams[..4 * d_emb]`.
#[allow(clippy::too_many_arguments)]
fn forward_dsv41_layer_range<W: CpuTypedWeightReader>(
    contract: &ValidatedModelContract,
    weights: &W,
    state: &mut CpuTypedState,
    scratch: &mut CpuTypedScratch,
    token_id: u32,
    pos: usize,
    layer_range: Range<usize>,
    tap: &mut Option<&mut dyn ParityTapSink>,
) -> Result<(), String> {
    let d_emb = contract.d_emb;
    let hc_dim = 4 * d_emb;
    let mut pre_prev = [0.25_f32; 4];
    let mut has_pre_prev = layer_range.start > 0;
    let mut attn_pre = [0.0_f32; 4];
    let mut attn_post = [0.0_f32; 4];
    let mut attn_comb = [0.0_f32; 16];
    let mut ffn_pre = [0.0_f32; 4];
    let mut ffn_post = [0.0_f32; 4];
    let mut ffn_comb = [0.0_f32; 16];

    for il in layer_range.clone() {
        let layer = &contract.layers[il];
        let ValidatedMixer::DeepSeek41(ref d41) = layer.mixer else {
            return Err(format!("expected DeepSeek41 mixer at layer {il}"));
        };

        // 1. Attention mHC mix
        scratch.hc_residual[..hc_dim].copy_from_slice(&scratch.hc_streams[..hc_dim]);
        rms_norm_unweighted_f32(
            &scratch.hc_streams[..hc_dim],
            contract.rms_eps,
            &mut scratch.hc_flat_norm[..hc_dim],
        );
        weights.matvec_2d(
            d41.hc_attn_fn,
            &scratch.hc_flat_norm[..hc_dim],
            &mut scratch.hc_mixes[..24],
        )?;
        weights.read_1d_f32(d41.hc_attn_scale, &mut scratch.hc_scale[..3])?;
        weights.read_1d_f32(d41.hc_attn_base, &mut scratch.hc_base[..24])?;
        dsv41_hc_mix_f32(
            &scratch.hc_mixes[..24],
            &scratch.hc_scale[..3],
            &scratch.hc_base[..24],
            contract.dsv41_hc_eps,
            contract.dsv41_hc_sinkhorn_iters,
            &mut attn_pre,
            &mut attn_post,
            &mut attn_comb,
        );
        if has_pre_prev {
            dsv41_hc_pre_f32(&scratch.hc_streams[..hc_dim], &pre_prev, &mut scratch.hidden[..d_emb]);
        } else {
            scratch.hidden[..d_emb].copy_from_slice(&scratch.hc_streams[..d_emb]);
        }

        // 2. Attention RMSNorm + Q/KV projections
        apply_norm_kind_f32(
            &scratch.hidden[..d_emb],
            layer.attn_norm,
            layer.attn_norm_kind,
            weights,
            &mut scratch.norm_w,
            &mut scratch.bias_tmp,
            &mut scratch.normed,
        )?;
        let ql = d41.q_lora_rank;
        let hd = d41.head_dim;
        let nh = d41.n_head;
        weights.matvec_2d(d41.wq_a, &scratch.normed[..d_emb], &mut scratch.q_latent[..ql])?;
        weights.read_1d_f32(d41.attn_q_a_norm, &mut scratch.norm_w[..ql])?;
        rms_norm_offset_f32(
            &scratch.q_latent[..ql],
            &scratch.norm_w[..ql],
            contract.rms_eps,
            0.0,
            &mut scratch.q_latent_norm[..ql],
        );
        weights.matvec_2d(d41.wq_b, &scratch.q_latent_norm[..ql], &mut scratch.q_buf[..nh * hd])?;
        apply_rope_f32(&mut scratch.q_buf[..nh * hd], nh, hd, pos, &d41.rope_fwd);

        weights.matvec_2d(d41.wkv, &scratch.normed[..d_emb], &mut scratch.k_buf[..hd])?;
        weights.read_1d_f32(d41.attn_kv_norm, &mut scratch.k_norm_w[..hd])?;
        rms_norm_offset_f32(
            &scratch.k_buf[..hd],
            &scratch.k_norm_w[..hd],
            contract.rms_eps,
            0.0,
            &mut scratch.v_buf[..hd],
        );
        apply_rope_f32(&mut scratch.v_buf[..hd], 1, hd, pos, &d41.rope_fwd);

        let kv_src_idx = if d41.kv_source_layer >= 0 {
            d41.kv_source_layer as usize
        } else {
            il
        };
        if kv_src_idx == il {
            if let LayerKvState::DeepSeek41(ref mut cache) = state.layers[il] {
                if pos < cache.max_raw_len {
                    cache.raw_k[pos * hd..(pos + 1) * hd].copy_from_slice(&scratch.v_buf[..hd]);
                    if pos + 1 > cache.raw_len {
                        cache.raw_len = pos + 1;
                    }
                }
            }
        }
        weights.read_1d_f32(d41.attn_sinks, &mut scratch.attn_sinks[..nh])?;
        if let LayerKvState::DeepSeek41(ref raw_c) = state.layers[kv_src_idx] {
            dsv41_mqa_sinks_and_derope_parallel_f32(
                &scratch.q_buf[..nh * hd],
                &raw_c.raw_k[..raw_c.raw_len * hd],
                pos,
                d41.swa_window,
                None,
                &[],
                &scratch.attn_sinks[..nh],
                nh,
                hd,
                &d41.rope_inv,
                &mut scratch.attn_ctx[..nh * hd],
                weights.cpu_pool(),
            );
        }
        let og = d41.o_group_count;
        let ol = d41.o_lora_rank;
        let g_in = (nh / og) * hd;
        for g in 0..og {
            weights.matvec_3d_slice(
                d41.wo_a,
                g,
                false,
                &scratch.attn_ctx[g * g_in..(g + 1) * g_in],
                &mut scratch.wo_a_out[g * ol..(g + 1) * ol],
            )?;
        }
        weights.matvec_2d(
            d41.wo_b,
            &scratch.wo_a_out[..og * ol],
            &mut scratch.proj_out[..d_emb],
        )?;
        dsv41_hc_post_f32(
            &scratch.proj_out[..d_emb],
            &scratch.hc_residual[..hc_dim],
            &attn_post,
            &attn_comb,
            &mut scratch.hc_streams[..hc_dim],
        );

        // 4. FFN mHC mix + FFN
        scratch.hc_residual[..hc_dim].copy_from_slice(&scratch.hc_streams[..hc_dim]);
        rms_norm_unweighted_f32(
            &scratch.hc_streams[..hc_dim],
            contract.rms_eps,
            &mut scratch.hc_flat_norm[..hc_dim],
        );
        weights.matvec_2d(
            d41.hc_ffn_fn,
            &scratch.hc_flat_norm[..hc_dim],
            &mut scratch.hc_mixes[..24],
        )?;
        weights.read_1d_f32(d41.hc_ffn_scale, &mut scratch.hc_scale[..3])?;
        weights.read_1d_f32(d41.hc_ffn_base, &mut scratch.hc_base[..24])?;
        dsv41_hc_mix_f32(
            &scratch.hc_mixes[..24],
            &scratch.hc_scale[..3],
            &scratch.hc_base[..24],
            contract.dsv41_hc_eps,
            contract.dsv41_hc_sinkhorn_iters,
            &mut ffn_pre,
            &mut ffn_post,
            &mut ffn_comb,
        );
        pre_prev = ffn_pre;
        has_pre_prev = true;
        dsv41_hc_pre_f32(&scratch.hc_streams[..hc_dim], &attn_pre, &mut scratch.hidden[..d_emb]);
        apply_norm_kind_f32(
            &scratch.hidden[..d_emb],
            layer.ffn_norm,
            layer.ffn_norm_kind,
            weights,
            &mut scratch.norm_w,
            &mut scratch.bias_tmp,
            &mut scratch.normed,
        )?;
        execute_ffn(layer, weights, scratch, d_emb, pos, tap)?;
        dsv41_hc_post_f32(
            &scratch.ffn_acc[..d_emb],
            &scratch.hc_residual[..hc_dim],
            &ffn_post,
            &ffn_comb,
            &mut scratch.hc_streams[..hc_dim],
        );
        let _ = token_id;
    }

    if layer_range.end >= contract.n_layer {
        dsv41_hc_pre_f32(&scratch.hc_streams[..hc_dim], &pre_prev, &mut scratch.hidden[..d_emb]);
    }
    Ok(())
}

/// Executes a full canonical CPU forward pass for a single token `token_id` at sequence position
/// `pos`, writing vocabulary logits into `logits_out[..contract.vocab_size]`.
///
/// Reuses `scratch` and `state` with **zero per-layer heap allocations** and optional zero-overhead
/// `T1..T6` parity taps.
#[allow(clippy::too_many_arguments)]
pub fn forward_token_typed<W: CpuTypedWeightReader>(
    contract: &ValidatedModelContract,
    weights: &W,
    state: &mut CpuTypedState,
    scratch: &mut CpuTypedScratch,
    token_id: u32,
    pos: usize,
    logits_out: &mut [f32],
    mut tap: Option<&mut dyn ParityTapSink>,
) -> Result<(), String> {
    let d_emb = contract.d_emb;
    if logits_out.len() < contract.vocab_size {
        return Err(format!(
            "logits_out len {} < vocab_size {}",
            logits_out.len(),
            contract.vocab_size
        ));
    }

    // Track token history for Engram n-gram hashing
    if state.token_history.len() <= pos {
        state.token_history.resize(pos + 1, 0);
    }
    state.token_history[pos] = token_id as i32;

    // 1. Token embedding + Gemma scale + Muse-Glimmer unweighted embd RMSNorm
    weights.gather_row_f32(contract.tok_embd, token_id as usize, &mut scratch.hidden[..d_emb])?;
    if (contract.embd_scale - 1.0).abs() > 0.0 {
        for v in &mut scratch.hidden[..d_emb] {
            *v *= contract.embd_scale;
        }
    }
    if contract.embd_unweighted_rms_norm {
        let mut ssq = 0.0_f64;
        for &v in &scratch.hidden[..d_emb] {
            ssq += (v as f64) * (v as f64);
        }
        let inv = (1.0_f64 / ((ssq / (d_emb as f64)) + (contract.rms_eps as f64)).sqrt()) as f32;
        for v in &mut scratch.hidden[..d_emb] {
            *v *= inv;
        }
    }
    emit_parity_tap(
        &mut tap,
        ParityStage::T1Embedding,
        None,
        "embd",
        pos,
        &scratch.hidden[..d_emb],
    );

    // 2. Dispatch DeepSeek-V4.1 lagged 4-stream mHC trunk vs standard single-stream trunk
    if contract.dsv41_hc_mult.is_some() {
        forward_dsv41_trunk(contract, weights, state, scratch, token_id, pos, &mut tap)?;
    } else {
        for il in 0..contract.n_layer {
            forward_standard_layer(
                &contract.layers[il],
                weights,
                &mut state.layers[il],
                scratch,
                pos,
                &mut tap,
            )?;
            emit_parity_tap(
                &mut tap,
                ParityStage::T5LayerOut,
                Some(il),
                "l_out",
                pos,
                &scratch.hidden[..d_emb],
            );
        }
    }

    // 3. Final output RMSNorm / LayerNorm + LM Head + logit_scale + final_logit_softcap
    apply_norm_kind_f32(
        &scratch.hidden[..d_emb],
        contract.output_norm,
        contract.output_norm_kind,
        weights,
        &mut scratch.norm_w,
        &mut scratch.bias_tmp,
        &mut scratch.normed,
    )?;
    emit_parity_tap(
        &mut tap,
        ParityStage::T6Logits,
        None,
        "result_norm",
        pos,
        &scratch.normed[..d_emb],
    );

    let logits = &mut logits_out[..contract.vocab_size];
    weights.matvec_2d(contract.lm_head, &scratch.normed[..d_emb], logits)?;
    logit_scale_softcap_f32(logits, contract.logit_scale, contract.final_logit_softcap);
    emit_parity_tap(&mut tap, ParityStage::T6Logits, None, "result_output", pos, logits);
    Ok(())
}

// ============================================================================
// DeepSeek-V4.1 Trunk (Lagged 4-Stream mHC + Engram + 512-dim K==V + Lightning Indexer)
// ============================================================================

pub(crate) fn forward_dsv41_trunk<W: CpuTypedWeightReader>(
    contract: &ValidatedModelContract,
    weights: &W,
    state: &mut CpuTypedState,
    scratch: &mut CpuTypedScratch,
    token_id: u32,
    pos: usize,
    tap: &mut Option<&mut dyn ParityTapSink>,
) -> Result<(), String> {
    let d_emb = contract.d_emb;
    let hc_dim = 4 * d_emb;
    dsv41_hc_init(&scratch.hidden[..d_emb], &mut scratch.hc_streams[..hc_dim]);

    let mut pre_prev = [0.0_f32; 4];
    let mut has_pre_prev = false;
    let mut attn_pre = [0.0_f32; 4];
    let mut attn_post = [0.0_f32; 4];
    let mut attn_comb = [0.0_f32; 16];
    let mut ffn_pre = [0.0_f32; 4];
    let mut ffn_post = [0.0_f32; 4];
    let mut ffn_comb = [0.0_f32; 16];

    for il in 0..contract.n_layer {
        let layer = &contract.layers[il];
        let ValidatedMixer::DeepSeek41(ref d41) = layer.mixer else {
            return Err(format!("expected DeepSeek41 mixer at layer {il}"));
        };

        // Optional DeepSeek-V4.1 Engram injection directly on 4-stream `hc_streams`
        if let (Some(e_idx), Some(ekv_id), Some(eg_id), Some(ecfg), Some(ple_id)) = (
            d41.engram_module_idx,
            d41.engram_kv,
            d41.engram_gate,
            contract.dsv41_engram.as_ref(),
            contract.per_layer_tok_embd,
        ) {
            let n_prev = ecfg.ngram_size.saturating_sub(1);
            let hist_start = pos.saturating_sub(n_prev);
            let prev_slice = &state.token_history[hist_start..pos];
            // Build right-aligned prev slice of length n_prev if pos < n_prev (hash_token_into guards pos < s)
            let n_cols = ecfg.n_cols();
            if pos >= n_prev {
                ecfg.hash_token_into(
                    e_idx,
                    Some(token_id as i32),
                    pos,
                    prev_slice,
                    &mut scratch.engram_ids[..n_cols],
                );
            } else {
                // Zero-alloc small stack buffer for prefix tokens (n_prev <= 8)
                let mut tmp_prev = [-1_i32; 16];
                let pad_left = n_prev - pos;
                tmp_prev[pad_left..(pos + pad_left)].copy_from_slice(&state.token_history[..pos]);
                ecfg.hash_token_into(
                    e_idx,
                    Some(token_id as i32),
                    pos,
                    &tmp_prev[..n_prev],
                    &mut scratch.engram_ids[..n_cols],
                );
            }

            let hdim = ecfg.head_dim;
            for c in 0..n_cols {
                let row_id = scratch.engram_ids[c] as usize;
                weights.gather_row_f32(
                    ple_id,
                    row_id,
                    &mut scratch.engram_rows[c * hdim..(c + 1) * hdim],
                )?;
            }
            weights.matvec_2d(
                ekv_id,
                &scratch.engram_rows[..n_cols * hdim],
                &mut scratch.engram_kv_out[..5 * d_emb],
            )?;
            weights.read_1d_f32(eg_id, &mut scratch.engram_gate_w[..4 * d_emb])?;
            dsv41_engram_apply_f32(
                &mut scratch.hc_streams[..hc_dim],
                &scratch.engram_kv_out[..5 * d_emb],
                &scratch.engram_gate_w[..4 * d_emb],
                contract.rms_eps,
                1.0,
                &mut scratch.engram_x_norm[..d_emb],
                &mut scratch.engram_k_norm[..d_emb],
            );
        }

        // 1. Attention mHC mix (computed on current 4-stream state) + LAGGED pre_prev collapse
        scratch.hc_residual[..hc_dim].copy_from_slice(&scratch.hc_streams[..hc_dim]);
        rms_norm_unweighted_f32(
            &scratch.hc_streams[..hc_dim],
            contract.rms_eps,
            &mut scratch.hc_flat_norm[..hc_dim],
        );
        weights.matvec_2d(
            d41.hc_attn_fn,
            &scratch.hc_flat_norm[..hc_dim],
            &mut scratch.hc_mixes[..24],
        )?;
        weights.read_1d_f32(d41.hc_attn_scale, &mut scratch.hc_scale[..3])?;
        weights.read_1d_f32(d41.hc_attn_base, &mut scratch.hc_base[..24])?;
        dsv41_hc_mix_f32(
            &scratch.hc_mixes[..24],
            &scratch.hc_scale[..3],
            &scratch.hc_base[..24],
            contract.dsv41_hc_eps,
            contract.dsv41_hc_sinkhorn_iters,
            &mut attn_pre,
            &mut attn_post,
            &mut attn_comb,
        );

        if has_pre_prev {
            dsv41_hc_pre_f32(&scratch.hc_streams[..hc_dim], &pre_prev, &mut scratch.hidden[..d_emb]);
        } else {
            // Layer 0 attention collapses with identity pre-mix: stream 0
            scratch.hidden[..d_emb].copy_from_slice(&scratch.hc_streams[..d_emb]);
        }

        // 2. Attention RMSNorm + DeepSeek-V4.1 512-dim K==V + compressor/indexer + derope + wo_a/wo_b
        weights.read_1d_f32(layer.attn_norm, &mut scratch.norm_w[..d_emb])?;
        rms_norm_offset_f32(
            &scratch.hidden[..d_emb],
            &scratch.norm_w[..d_emb],
            layer.attn_norm_spec.eps,
            layer.attn_norm_spec.weight_offset,
            &mut scratch.normed[..d_emb],
        );
        emit_parity_tap(
            tap,
            ParityStage::T2PostNorm,
            Some(il),
            "attn_norm",
            pos,
            &scratch.normed[..d_emb],
        );

        // Q-LoRA + Normal/YaRN RoPE at offset = head_dim - rope_dim (448)
        let ql = d41.q_lora_rank;
        let hd = d41.head_dim;
        let nh = d41.n_head;
        weights.matvec_2d(d41.wq_a, &scratch.normed[..d_emb], &mut scratch.q_latent[..ql])?;
        weights.read_1d_f32(d41.attn_q_a_norm, &mut scratch.norm_w[..ql])?;
        rms_norm_offset_f32(
            &scratch.q_latent[..ql],
            &scratch.norm_w[..ql],
            contract.rms_eps,
            0.0,
            &mut scratch.q_latent_norm[..ql],
        );
        weights.matvec_2d(d41.wq_b, &scratch.q_latent_norm[..ql], &mut scratch.q_buf[..nh * hd])?;
        apply_rope_f32(&mut scratch.q_buf[..nh * hd], nh, hd, pos, &d41.rope_fwd);

        // Single-head KV (K==V, 512 dims) + RMSNorm + offset-448 Normal/YaRN RoPE
        weights.matvec_2d(d41.wkv, &scratch.normed[..d_emb], &mut scratch.k_buf[..hd])?;
        weights.read_1d_f32(d41.attn_kv_norm, &mut scratch.norm_w[..hd])?;
        {
            let mut ssq = 0.0_f64;
            for &v in &scratch.k_buf[..hd] {
                ssq += (v as f64) * (v as f64);
            }
            let inv = (1.0_f64 / ((ssq / (hd as f64)) + (contract.rms_eps as f64)).sqrt()) as f32;
            for d in 0..hd {
                scratch.k_buf[d] *= inv * scratch.norm_w[d];
            }
        }
        apply_rope_f32(&mut scratch.k_buf[..hd], 1, hd, pos, &d41.rope_fwd);

        // Write raw K==V row to this layer's SWA cache
        {
            let LayerKvState::DeepSeek41(ref mut kv_c) = state.layers[il] else {
                return Err(format!("expected DeepSeek41 KV cache at layer {il}"));
            };
            kv_c.write_raw(pos, &scratch.k_buf[..hd])?;
        }

        // Ratio-2 KV compression on `kv_source_layer == il`
        if d41.compress_ratio > 0 && d41.kv_source_layer == il as i32 {
            let ratio = d41.compress_ratio as usize;
            let cw = d41.comp_wkv.ok_or("missing comp_wkv")?;
            let cn = d41.comp_norm.ok_or("missing comp_norm")?;
            let ik_id = d41.indexer_attn_k.ok_or("missing indexer_attn_k")?;
            let ikn_id = d41.indexer_k_norm.ok_or("missing indexer_k_norm")?;

            weights.matvec_2d(cw, &scratch.normed[..d_emb], &mut scratch.comp_state_kv[..hd])?;
            if let Some(cg) = d41.comp_wgate {
                weights.matvec_2d(
                    cg,
                    &scratch.normed[..d_emb],
                    &mut scratch.comp_state_score[..hd],
                )?;
            } else {
                scratch.comp_state_score[..hd].fill(0.0);
            }

            let LayerKvState::DeepSeek41(ref mut kv_c) = state.layers[il] else {
                return Err(format!("expected DeepSeek41 KV cache at layer {il}"));
            };
            if kv_c.push_pending(
                pos,
                ratio,
                &scratch.comp_state_kv[..hd],
                &scratch.comp_state_score[..hd],
            ) {
                let first_pos = kv_c.pending_first_pos;
                let idxd = d41.indexer_head_size;
                weights.read_1d_f32(cn, &mut scratch.comp_norm_w[..hd])?;
                weights.read_1d_f32(ikn_id, &mut scratch.comp_ik_norm_w[..idxd])?;
                dsv41_compress_kv_group_f32(
                    &kv_c.pending_kv[..ratio * hd],
                    &kv_c.pending_score[..ratio * hd],
                    ratio,
                    hd,
                    &scratch.comp_norm_w[..hd],
                    &scratch.comp_ik_norm_w[..idxd],
                    contract.rms_eps,
                    first_pos,
                    &d41.rope_fwd,
                    &d41.rope_idx,
                    |lat, out_ik| weights.matvec_2d(ik_id, lat, out_ik),
                    &mut scratch.comp_latent[..hd],
                    &mut scratch.comp_ik[..idxd],
                )?;
                let cidx = kv_c.comp_len;
                kv_c.comp_k[cidx * hd..(cidx + 1) * hd]
                    .copy_from_slice(&scratch.comp_latent[..hd]);
                kv_c.comp_ik[cidx * idxd..(cidx + 1) * idxd]
                    .copy_from_slice(&scratch.comp_ik[..idxd]);
                kv_c.comp_pos.push(first_pos);
                kv_c.comp_len += 1;
                kv_c.pending_count = 0;
            }
        }

        // Lightning Indexer top-k selection on `topk_source_layer == il`
        if d41.compress_ratio > 0 && d41.topk_source_layer == il as i32 {
            let kv_src = d41.kv_source_layer as usize;
            let iq_id = d41.indexer_attn_q_b.ok_or("missing indexer_attn_q_b")?;
            let iw_id = d41.indexer_proj.ok_or("missing indexer_proj")?;
            let idxh = d41.indexer_n_head;
            let idxd = d41.indexer_head_size;

            weights.matvec_2d(
                iq_id,
                &scratch.q_latent_norm[..ql],
                &mut scratch.idx_q[..idxh * idxd],
            )?;
            apply_rope_f32(&mut scratch.idx_q[..idxh * idxd], idxh, idxd, pos, &d41.rope_idx);
            weights.matvec_2d(iw_id, &scratch.normed[..d_emb], &mut scratch.idx_w[..idxh])?;

            // Exact llama.cpp (`llama-kv-cache-dsv4.cpp:521`) & DeepSeek-V4.1 reference
            // (`inference/model.py:565`): `n_visible = (pos + 1) / ratio`, i.e. every causally
            // completed compressed group (`cp + ratio <= pos + 1`) is visible alongside raw SWA KV.
            let (n_comp, n_vis) = {
                let LayerKvState::DeepSeek41(ref kv_src_c) = state.layers[kv_src] else {
                    return Err("invalid kv_src cache".into());
                };
                let ratio = d41.compress_ratio as usize;
                let vis = kv_src_c
                    .comp_pos
                    .iter()
                    .take(kv_src_c.comp_len)
                    .take_while(|&&cp| cp + ratio <= pos + 1)
                    .count();
                (kv_src_c.comp_len, vis)
            };

            // Snapshot allowed candidate blocks if level-2 pruning is active
            let mut cand_blocks_copy = Vec::new();
            let allowed_cand = if d41.uses_cand_blocks {
                let cs_layer = contract
                    .layers
                    .iter()
                    .position(|cl| matches!(&cl.mixer, ValidatedMixer::DeepSeek41(x) if x.is_cand_source));
                if let Some(csl) = cs_layer {
                    if let LayerKvState::DeepSeek41(ref csc) = state.layers[csl] {
                        cand_blocks_copy.extend_from_slice(&csc.last_cand_blocks);
                    }
                    Some(cand_blocks_copy.as_slice())
                } else {
                    None
                }
            } else {
                None
            };

            let mut topk_tmp = Vec::new();
            let mut cand_out_tmp = Vec::new();
            {
                let LayerKvState::DeepSeek41(ref kv_src_c) = state.layers[kv_src] else {
                    return Err("invalid kv_src cache".into());
                };
                dsv41_lightning_indexer_select_parallel_f32(
                    &scratch.idx_q[..idxh * idxd],
                    &scratch.idx_w[..idxh],
                    &kv_src_c.comp_ik[..n_comp * idxd],
                    n_comp,
                    n_vis,
                    idxh,
                    idxd,
                    d41.indexer_top_k,
                    d41.is_cand_source,
                    d41.cand_block_size,
                    d41.cand_topk_blocks,
                    allowed_cand,
                    &mut scratch.idx_scores[..n_vis.max(1)],
                    &mut scratch.idx_ranked,
                    &mut scratch.cand_block_scores,
                    &mut cand_out_tmp,
                    &mut topk_tmp,
                    weights.cpu_pool(),
                );
            }
            if let LayerKvState::DeepSeek41(ref mut self_c) = state.layers[il] {
                self_c.last_topk = topk_tmp;
                if d41.is_cand_source {
                    self_c.last_cand_blocks = cand_out_tmp;
                }
            }
        }

        // MQA over [raw SWA window | selected compressed rows] + attn_sinks + inverse RoPE
        weights.read_1d_f32(d41.attn_sinks, &mut scratch.attn_sinks[..nh])?;
        {
            let LayerKvState::DeepSeek41(ref raw_c) = state.layers[il] else {
                return Err("invalid raw cache".into());
            };
            let (comp_slice, sel_slice): (Option<&[f32]>, &[usize]) =
                if d41.compress_ratio > 0 && d41.kv_source_layer >= 0 && d41.topk_source_layer >= 0
                {
                    let LayerKvState::DeepSeek41(ref kvs) =
                        state.layers[d41.kv_source_layer as usize]
                    else {
                        return Err("invalid kv source cache".into());
                    };
                    let LayerKvState::DeepSeek41(ref tks) =
                        state.layers[d41.topk_source_layer as usize]
                    else {
                        return Err("invalid topk source cache".into());
                    };
                    (
                        Some(&kvs.comp_k[..kvs.comp_len * hd]),
                        tks.last_topk.as_slice(),
                    )
                } else {
                    (None, &[])
                };

            dsv41_mqa_sinks_and_derope_parallel_f32(
                &scratch.q_buf[..nh * hd],
                &raw_c.raw_k[..raw_c.raw_len * hd],
                pos,
                d41.swa_window,
                comp_slice,
                sel_slice,
                &scratch.attn_sinks[..nh],
                nh,
                hd,
                &d41.rope_inv,
                &mut scratch.attn_ctx[..nh * hd],
                weights.cpu_pool(),
            );
        }
        emit_parity_tap(
            tap,
            ParityStage::T3Attention,
            Some(il),
            "attn_derope",
            pos,
            &scratch.attn_ctx[..nh * hd],
        );

        // Grouped wo_a -> wo_b output projection
        let og = d41.o_group_count;
        let ol = d41.o_lora_rank;
        let g_in = (nh / og) * hd;
        for g in 0..og {
            weights.matvec_3d_slice(
                d41.wo_a,
                g,
                false,
                &scratch.attn_ctx[g * g_in..(g + 1) * g_in],
                &mut scratch.wo_a_out[g * ol..(g + 1) * ol],
            )?;
        }
        weights.matvec_2d(
            d41.wo_b,
            &scratch.wo_a_out[..og * ol],
            &mut scratch.proj_out[..d_emb],
        )?;

        // 3. Attention mHC post-update
        dsv41_hc_post_f32(
            &scratch.proj_out[..d_emb],
            &scratch.hc_residual[..hc_dim],
            &attn_post,
            &attn_comb,
            &mut scratch.hc_streams[..hc_dim],
        );

        // 4. FFN mHC mix + LAGGED collapse using `attn_pre`
        scratch.hc_residual[..hc_dim].copy_from_slice(&scratch.hc_streams[..hc_dim]);
        rms_norm_unweighted_f32(
            &scratch.hc_streams[..hc_dim],
            contract.rms_eps,
            &mut scratch.hc_flat_norm[..hc_dim],
        );
        weights.matvec_2d(
            d41.hc_ffn_fn,
            &scratch.hc_flat_norm[..hc_dim],
            &mut scratch.hc_mixes[..24],
        )?;
        weights.read_1d_f32(d41.hc_ffn_scale, &mut scratch.hc_scale[..3])?;
        weights.read_1d_f32(d41.hc_ffn_base, &mut scratch.hc_base[..24])?;
        dsv41_hc_mix_f32(
            &scratch.hc_mixes[..24],
            &scratch.hc_scale[..3],
            &scratch.hc_base[..24],
            contract.dsv41_hc_eps,
            contract.dsv41_hc_sinkhorn_iters,
            &mut ffn_pre,
            &mut ffn_post,
            &mut ffn_comb,
        );
        pre_prev = ffn_pre;
        has_pre_prev = true;

        dsv41_hc_pre_f32(&scratch.hc_streams[..hc_dim], &attn_pre, &mut scratch.hidden[..d_emb]);
        weights.read_1d_f32(layer.ffn_norm, &mut scratch.norm_w[..d_emb])?;
        rms_norm_offset_f32(
            &scratch.hidden[..d_emb],
            &scratch.norm_w[..d_emb],
            layer.ffn_norm_spec.eps,
            layer.ffn_norm_spec.weight_offset,
            &mut scratch.normed[..d_emb],
        );

        execute_ffn(layer, weights, scratch, d_emb, pos, tap)?;

        // 5. FFN mHC post-update
        dsv41_hc_post_f32(
            &scratch.ffn_acc[..d_emb],
            &scratch.hc_residual[..hc_dim],
            &ffn_post,
            &ffn_comb,
            &mut scratch.hc_streams[..hc_dim],
        );
        emit_parity_tap(
            tap,
            ParityStage::T5LayerOut,
            Some(il),
            "l_out",
            pos,
            &scratch.hc_streams[..hc_dim],
        );
    }

    // Final collapse via last FFN's `pre_prev` (`deepseek41.cpp:1228`, no hc_head!)
    dsv41_hc_pre_f32(&scratch.hc_streams[..hc_dim], &pre_prev, &mut scratch.hidden[..d_emb]);
    Ok(())
}

/// Layer-major grouped-MoE batched prefill trunk for DeepSeek-V4.1 (`deepseek41`):
/// produces bit-for-bit identical activations and KV/Engram/Indexer state as calling
/// [`forward_dsv41_trunk`] sequentially for each token in `tokens`, while grouping all tokens
/// per layer by `expert_id` so every cold NVMe/DDR5 expert loads ONCE per batch instead of
/// `tokens.len()` separate times (`3-15x` faster prefill TTFT!).
///
/// Writes the collapsed final hidden states `[tokens.len(), d_emb]` into `hidden_out_flat`
/// (and copies the last token's hidden state into `scratch.hidden[..d_emb]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_dsv41_trunk_batch<W: CpuTypedWeightReader>(
    contract: &ValidatedModelContract,
    weights: &W,
    state: &mut CpuTypedState,
    scratch: &mut CpuTypedScratch,
    tokens: &[u32],
    start_pos: usize,
    hidden_out_flat: &mut [f32],
) -> Result<(), String> {
    let n_tok = tokens.len();
    if n_tok == 0 {
        return Ok(());
    }
    let d_emb = contract.d_emb;
    let hc_dim = 4 * d_emb;
    if hidden_out_flat.len() < n_tok * d_emb {
        return Err("forward_dsv41_trunk_batch: hidden_out_flat too small".to_string());
    }

    let end_pos = start_pos + n_tok;
    if state.token_history.len() < end_pos {
        state.token_history.resize(end_pos, 0);
    }
    for (ti, &tok) in tokens.iter().enumerate() {
        state.token_history[start_pos + ti] = tok as i32;
    }

    let mut hc_streams_batch = vec![0.0_f32; n_tok * hc_dim];
    for (ti, &tok) in tokens.iter().enumerate() {
        weights.gather_row_f32(contract.tok_embd, tok as usize, &mut scratch.hidden[..d_emb])?;
        dsv41_hc_init(
            &scratch.hidden[..d_emb],
            &mut hc_streams_batch[ti * hc_dim..(ti + 1) * hc_dim],
        );
    }

    let mut pre_prev_batch = vec![[0.0_f32; 4]; n_tok];
    let mut has_pre_prev = false;
    let mut hc_res_batch = vec![0.0_f32; n_tok * hc_dim];
    let mut ffn_post_batch = vec![[0.0_f32; 4]; n_tok];
    let mut ffn_comb_batch = vec![[0.0_f32; 16]; n_tok];
    let mut normed_batch = vec![0.0_f32; n_tok * d_emb];
    let mut ffn_acc_batch = vec![0.0_f32; n_tok * d_emb];
    let mut routed_per_tok: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_tok];
    let mut expert_buckets: std::collections::BTreeMap<usize, Vec<(usize, f32)>> =
        std::collections::BTreeMap::new();

    if scratch.batch_topk.len() < n_tok {
        scratch.batch_topk.resize_with(n_tok, Vec::new);
    }
    if scratch.batch_cand_blocks.len() < n_tok {
        scratch.batch_cand_blocks.resize_with(n_tok, Vec::new);
    }
    scratch.batch_topk_layer = None;
    scratch.batch_cand_layer = None;

    for il in 0..contract.n_layer {
        let layer = &contract.layers[il];
        let ValidatedMixer::DeepSeek41(ref d41) = layer.mixer else {
            return Err(format!("expected DeepSeek41 mixer at layer {il}"));
        };

        // Load per-layer 1D norms/scales once per layer instead of `n_tok` times
        let mut attn_pre = [0.0_f32; 4];
        let mut attn_post = [0.0_f32; 4];
        let mut attn_comb = [0.0_f32; 16];
        let mut ffn_pre = [0.0_f32; 4];

        // 1. Attention sublayer (all static matrices are GDDR7-resident; sequential pos order preserves KV/compressor/indexer exactness)
        for ti in 0..n_tok {
            let pos = start_pos + ti;
            let token_id = tokens[ti];
            let hc_cur = &mut hc_streams_batch[ti * hc_dim..(ti + 1) * hc_dim];

            if let (Some(e_idx), Some(ekv_id), Some(eg_id), Some(ecfg), Some(ple_id)) = (
                d41.engram_module_idx,
                d41.engram_kv,
                d41.engram_gate,
                contract.dsv41_engram.as_ref(),
                contract.per_layer_tok_embd,
            ) {
                let n_prev = ecfg.ngram_size.saturating_sub(1);
                let n_cols = ecfg.n_cols();
                if pos >= n_prev {
                    let prev_slice = &state.token_history[pos - n_prev..pos];
                    ecfg.hash_token_into(
                        e_idx,
                        Some(token_id as i32),
                        pos,
                        prev_slice,
                        &mut scratch.engram_ids[..n_cols],
                    );
                } else {
                    let mut tmp_prev = [-1_i32; 16];
                    let pad_left = n_prev - pos;
                    tmp_prev[pad_left..(pos + pad_left)]
                        .copy_from_slice(&state.token_history[..pos]);
                    ecfg.hash_token_into(
                        e_idx,
                        Some(token_id as i32),
                        pos,
                        &tmp_prev[..n_prev],
                        &mut scratch.engram_ids[..n_cols],
                    );
                }
                let hdim = ecfg.head_dim;
                for c in 0..n_cols {
                    let row_id = scratch.engram_ids[c] as usize;
                    weights.gather_row_f32(
                        ple_id,
                        row_id,
                        &mut scratch.engram_rows[c * hdim..(c + 1) * hdim],
                    )?;
                }
                weights.matvec_2d(
                    ekv_id,
                    &scratch.engram_rows[..n_cols * hdim],
                    &mut scratch.engram_kv_out[..5 * d_emb],
                )?;
                weights.read_1d_f32(eg_id, &mut scratch.engram_gate_w[..4 * d_emb])?;
                dsv41_engram_apply_f32(
                    hc_cur,
                    &scratch.engram_kv_out[..5 * d_emb],
                    &scratch.engram_gate_w[..4 * d_emb],
                    contract.rms_eps,
                    1.0,
                    &mut scratch.engram_x_norm[..d_emb],
                    &mut scratch.engram_k_norm[..d_emb],
                );
            }

            scratch.hc_residual[..hc_dim].copy_from_slice(hc_cur);
            rms_norm_unweighted_f32(hc_cur, contract.rms_eps, &mut scratch.hc_flat_norm[..hc_dim]);
            weights.matvec_2d(
                d41.hc_attn_fn,
                &scratch.hc_flat_norm[..hc_dim],
                &mut scratch.hc_mixes[..24],
            )?;
            weights.read_1d_f32(d41.hc_attn_scale, &mut scratch.hc_scale[..3])?;
            weights.read_1d_f32(d41.hc_attn_base, &mut scratch.hc_base[..24])?;
            dsv41_hc_mix_f32(
                &scratch.hc_mixes[..24],
                &scratch.hc_scale[..3],
                &scratch.hc_base[..24],
                contract.dsv41_hc_eps,
                contract.dsv41_hc_sinkhorn_iters,
                &mut attn_pre,
                &mut attn_post,
                &mut attn_comb,
            );

            if has_pre_prev {
                dsv41_hc_pre_f32(hc_cur, &pre_prev_batch[ti], &mut scratch.hidden[..d_emb]);
            } else {
                scratch.hidden[..d_emb].copy_from_slice(&hc_cur[..d_emb]);
            }

            weights.read_1d_f32(layer.attn_norm, &mut scratch.norm_w[..d_emb])?;
            rms_norm_offset_f32(
                &scratch.hidden[..d_emb],
                &scratch.norm_w[..d_emb],
                layer.attn_norm_spec.eps,
                layer.attn_norm_spec.weight_offset,
                &mut scratch.normed[..d_emb],
            );

            let ql = d41.q_lora_rank;
            let hd = d41.head_dim;
            let nh = d41.n_head;
            weights.matvec_2d(d41.wq_a, &scratch.normed[..d_emb], &mut scratch.q_latent[..ql])?;
            weights.read_1d_f32(d41.attn_q_a_norm, &mut scratch.norm_w[..ql])?;
            rms_norm_offset_f32(
                &scratch.q_latent[..ql],
                &scratch.norm_w[..ql],
                contract.rms_eps,
                0.0,
                &mut scratch.q_latent_norm[..ql],
            );
            weights.matvec_2d(
                d41.wq_b,
                &scratch.q_latent_norm[..ql],
                &mut scratch.q_buf[..nh * hd],
            )?;
            apply_rope_f32(&mut scratch.q_buf[..nh * hd], nh, hd, pos, &d41.rope_fwd);

            weights.matvec_2d(d41.wkv, &scratch.normed[..d_emb], &mut scratch.k_buf[..hd])?;
            weights.read_1d_f32(d41.attn_kv_norm, &mut scratch.norm_w[..hd])?;
            {
                let mut ssq = 0.0_f64;
                for &v in &scratch.k_buf[..hd] {
                    ssq += (v as f64) * (v as f64);
                }
                let inv =
                    (1.0_f64 / ((ssq / (hd as f64)) + (contract.rms_eps as f64)).sqrt()) as f32;
                for d in 0..hd {
                    scratch.k_buf[d] *= inv * scratch.norm_w[d];
                }
            }
            apply_rope_f32(&mut scratch.k_buf[..hd], 1, hd, pos, &d41.rope_fwd);

            {
                let LayerKvState::DeepSeek41(ref mut kv_c) = state.layers[il] else {
                    return Err(format!("expected DeepSeek41 KV cache at layer {il}"));
                };
                kv_c.write_raw(pos, &scratch.k_buf[..hd])?;
            }

            if d41.compress_ratio > 0 && d41.kv_source_layer == il as i32 {
                let ratio = d41.compress_ratio as usize;
                let cw = d41.comp_wkv.ok_or("missing comp_wkv")?;
                let cn = d41.comp_norm.ok_or("missing comp_norm")?;
                let ik_id = d41.indexer_attn_k.ok_or("missing indexer_attn_k")?;
                let ikn_id = d41.indexer_k_norm.ok_or("missing indexer_k_norm")?;

                weights.matvec_2d(cw, &scratch.normed[..d_emb], &mut scratch.comp_state_kv[..hd])?;
                if let Some(cg) = d41.comp_wgate {
                    weights.matvec_2d(
                        cg,
                        &scratch.normed[..d_emb],
                        &mut scratch.comp_state_score[..hd],
                    )?;
                } else {
                    scratch.comp_state_score[..hd].fill(0.0);
                }

                let LayerKvState::DeepSeek41(ref mut kv_c) = state.layers[il] else {
                    return Err(format!("expected DeepSeek41 KV cache at layer {il}"));
                };
                if kv_c.push_pending(
                    pos,
                    ratio,
                    &scratch.comp_state_kv[..hd],
                    &scratch.comp_state_score[..hd],
                ) {
                    let first_pos = kv_c.pending_first_pos;
                    let idxd = d41.indexer_head_size;
                    weights.read_1d_f32(cn, &mut scratch.comp_norm_w[..hd])?;
                    weights.read_1d_f32(ikn_id, &mut scratch.comp_ik_norm_w[..idxd])?;
                    dsv41_compress_kv_group_f32(
                        &kv_c.pending_kv[..ratio * hd],
                        &kv_c.pending_score[..ratio * hd],
                        ratio,
                        hd,
                        &scratch.comp_norm_w[..hd],
                        &scratch.comp_ik_norm_w[..idxd],
                        contract.rms_eps,
                        first_pos,
                        &d41.rope_fwd,
                        &d41.rope_idx,
                        |lat, out_ik| weights.matvec_2d(ik_id, lat, out_ik),
                        &mut scratch.comp_latent[..hd],
                        &mut scratch.comp_ik[..idxd],
                    )?;
                    let cidx = kv_c.comp_len;
                    kv_c.comp_k[cidx * hd..(cidx + 1) * hd]
                        .copy_from_slice(&scratch.comp_latent[..hd]);
                    kv_c.comp_ik[cidx * idxd..(cidx + 1) * idxd]
                        .copy_from_slice(&scratch.comp_ik[..idxd]);
                    kv_c.comp_pos.push(first_pos);
                    kv_c.comp_len += 1;
                    kv_c.pending_count = 0;
                }
            }

            if d41.compress_ratio > 0 && d41.topk_source_layer == il as i32 {
                let kv_src = d41.kv_source_layer as usize;
                let iq_id = d41.indexer_attn_q_b.ok_or("missing indexer_attn_q_b")?;
                let iw_id = d41.indexer_proj.ok_or("missing indexer_proj")?;
                let idxh = d41.indexer_n_head;
                let idxd = d41.indexer_head_size;

                weights.matvec_2d(
                    iq_id,
                    &scratch.q_latent_norm[..ql],
                    &mut scratch.idx_q[..idxh * idxd],
                )?;
                apply_rope_f32(&mut scratch.idx_q[..idxh * idxd], idxh, idxd, pos, &d41.rope_idx);
                weights.matvec_2d(iw_id, &scratch.normed[..d_emb], &mut scratch.idx_w[..idxh])?;

                // Exact llama.cpp (`llama-kv-cache-dsv4.cpp:521`) & DeepSeek-V4.1 reference
                // (`inference/model.py:565`): `n_visible = (pos + 1) / ratio` (`cp + ratio <= pos + 1`).
                let (n_comp, n_vis) = {
                    let LayerKvState::DeepSeek41(ref kv_src_c) = state.layers[kv_src] else {
                        return Err("invalid kv_src cache".into());
                    };
                    let ratio = d41.compress_ratio as usize;
                    let vis = kv_src_c
                        .comp_pos
                        .iter()
                        .take(kv_src_c.comp_len)
                        .take_while(|&&cp| cp + ratio <= pos + 1)
                        .count();
                    (kv_src_c.comp_len, vis)
                };

                if d41.is_cand_source {
                    let LayerKvState::DeepSeek41(ref kv_src_c) = state.layers[kv_src] else {
                        return Err("invalid kv_src cache".into());
                    };
                    dsv41_lightning_indexer_select_parallel_f32(
                        &scratch.idx_q[..idxh * idxd],
                        &scratch.idx_w[..idxh],
                        &kv_src_c.comp_ik[..n_comp * idxd],
                        n_comp,
                        n_vis,
                        idxh,
                        idxd,
                        d41.indexer_top_k,
                        true,
                        d41.cand_block_size,
                        d41.cand_topk_blocks,
                        None,
                        &mut scratch.idx_scores[..n_vis.max(1)],
                        &mut scratch.idx_ranked,
                        &mut scratch.cand_block_scores,
                        &mut scratch.batch_cand_blocks[ti],
                        &mut scratch.batch_topk[ti],
                        weights.cpu_pool(),
                    );
                    scratch.batch_cand_layer = Some(il);
                } else {
                    let allowed_cand = if d41.uses_cand_blocks {
                        let cs_layer = contract.layers.iter().position(|cl| {
                            matches!(&cl.mixer, ValidatedMixer::DeepSeek41(x) if x.is_cand_source)
                        });
                        if let Some(csl) = cs_layer {
                            if scratch.batch_cand_layer == Some(csl) {
                                Some(scratch.batch_cand_blocks[ti].as_slice())
                            } else if let LayerKvState::DeepSeek41(ref csc) = state.layers[csl] {
                                Some(csc.last_cand_blocks.as_slice())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let LayerKvState::DeepSeek41(ref kv_src_c) = state.layers[kv_src] else {
                        return Err("invalid kv_src cache".into());
                    };
                    dsv41_lightning_indexer_select_parallel_f32(
                        &scratch.idx_q[..idxh * idxd],
                        &scratch.idx_w[..idxh],
                        &kv_src_c.comp_ik[..n_comp * idxd],
                        n_comp,
                        n_vis,
                        idxh,
                        idxd,
                        d41.indexer_top_k,
                        false,
                        d41.cand_block_size,
                        d41.cand_topk_blocks,
                        allowed_cand,
                        &mut scratch.idx_scores[..n_vis.max(1)],
                        &mut scratch.idx_ranked,
                        &mut scratch.cand_block_scores,
                        &mut scratch.cand_blocks_scratch,
                        &mut scratch.batch_topk[ti],
                        weights.cpu_pool(),
                    );
                }
                scratch.batch_topk_layer = Some(il);

                // Persist final token `n_tok - 1` into `state.layers[il]` after processing the batch.
                if ti + 1 == n_tok {
                    if let LayerKvState::DeepSeek41(ref mut self_c) = state.layers[il] {
                        self_c.last_topk.clear();
                        self_c.last_topk.extend_from_slice(&scratch.batch_topk[ti]);
                        if d41.is_cand_source {
                            self_c.last_cand_blocks.clear();
                            self_c
                                .last_cand_blocks
                                .extend_from_slice(&scratch.batch_cand_blocks[ti]);
                        }
                    }
                }
            }

            weights.read_1d_f32(d41.attn_sinks, &mut scratch.attn_sinks[..nh])?;
            {
                let LayerKvState::DeepSeek41(ref raw_c) = state.layers[il] else {
                    return Err("invalid raw cache".into());
                };
                let (comp_slice, sel_slice): (Option<&[f32]>, &[usize]) = if d41.compress_ratio > 0
                    && d41.kv_source_layer >= 0
                    && d41.topk_source_layer >= 0
                {
                    let LayerKvState::DeepSeek41(ref kvs) =
                        state.layers[d41.kv_source_layer as usize]
                    else {
                        return Err("invalid kv source cache".into());
                    };
                    let topk_src = d41.topk_source_layer as usize;
                    let sel = if scratch.batch_topk_layer == Some(topk_src) {
                        scratch.batch_topk[ti].as_slice()
                    } else {
                        let LayerKvState::DeepSeek41(ref tks) = state.layers[topk_src] else {
                            return Err("invalid topk source cache".into());
                        };
                        tks.last_topk.as_slice()
                    };
                    (Some(&kvs.comp_k[..kvs.comp_len * hd]), sel)
                } else {
                    (None, &[])
                };
                dsv41_mqa_sinks_and_derope_parallel_f32(
                    &scratch.q_buf[..nh * hd],
                    &raw_c.raw_k[..raw_c.raw_len * hd],
                    pos,
                    d41.swa_window,
                    comp_slice,
                    sel_slice,
                    &scratch.attn_sinks[..nh],
                    nh,
                    hd,
                    &d41.rope_inv,
                    &mut scratch.attn_ctx[..nh * hd],
                    weights.cpu_pool(),
                );
            }

            let og = d41.o_group_count;
            let ol = d41.o_lora_rank;
            let g_in = (nh / og) * hd;
            for g in 0..og {
                weights.matvec_3d_slice(
                    d41.wo_a,
                    g,
                    false,
                    &scratch.attn_ctx[g * g_in..(g + 1) * g_in],
                    &mut scratch.wo_a_out[g * ol..(g + 1) * ol],
                )?;
            }
            weights.matvec_2d(
                d41.wo_b,
                &scratch.wo_a_out[..og * ol],
                &mut scratch.proj_out[..d_emb],
            )?;

            dsv41_hc_post_f32(
                &scratch.proj_out[..d_emb],
                &scratch.hc_residual[..hc_dim],
                &attn_post,
                &attn_comb,
                hc_cur,
            );

            // Prepare FFN mHC mix + pre-FFN norm for this token
            hc_res_batch[ti * hc_dim..(ti + 1) * hc_dim].copy_from_slice(hc_cur);
            rms_norm_unweighted_f32(hc_cur, contract.rms_eps, &mut scratch.hc_flat_norm[..hc_dim]);
            weights.matvec_2d(
                d41.hc_ffn_fn,
                &scratch.hc_flat_norm[..hc_dim],
                &mut scratch.hc_mixes[..24],
            )?;
            weights.read_1d_f32(d41.hc_ffn_scale, &mut scratch.hc_scale[..3])?;
            weights.read_1d_f32(d41.hc_ffn_base, &mut scratch.hc_base[..24])?;
            dsv41_hc_mix_f32(
                &scratch.hc_mixes[..24],
                &scratch.hc_scale[..3],
                &scratch.hc_base[..24],
                contract.dsv41_hc_eps,
                contract.dsv41_hc_sinkhorn_iters,
                &mut ffn_pre,
                &mut ffn_post_batch[ti],
                &mut ffn_comb_batch[ti],
            );
            pre_prev_batch[ti] = ffn_pre;

            dsv41_hc_pre_f32(hc_cur, &attn_pre, &mut scratch.hidden[..d_emb]);
            weights.read_1d_f32(layer.ffn_norm, &mut scratch.norm_w[..d_emb])?;
            rms_norm_offset_f32(
                &scratch.hidden[..d_emb],
                &scratch.norm_w[..d_emb],
                layer.ffn_norm_spec.eps,
                layer.ffn_norm_spec.weight_offset,
                &mut normed_batch[ti * d_emb..(ti + 1) * d_emb],
            );
        }
        has_pre_prev = true;

        // 2. Grouped MoE / Dense FFN across ALL `n_tok` tokens (each cold expert loaded ONCE!)
        ffn_acc_batch.fill(0.0);
        match &layer.ffn {
            ValidatedFfn::Dense { .. } => {
                for ti in 0..n_tok {
                    scratch.normed[..d_emb]
                        .copy_from_slice(&normed_batch[ti * d_emb..(ti + 1) * d_emb]);
                    execute_ffn(layer, weights, scratch, d_emb, start_pos + ti, &mut None)?;
                    ffn_acc_batch[ti * d_emb..(ti + 1) * d_emb]
                        .copy_from_slice(&scratch.ffn_acc[..d_emb]);
                }
            }
            ValidatedFfn::Moe {
                router_w,
                router_bias,
                router_cfg,
                experts,
                n_experts,
                expert_dim,
                swiglu_clamp_exp,
                shared,
                swiglu_clamp_shexp,
            } => {
                let n_exp = *n_experts;
                let ed = *expert_dim;
                let bias_opt = if let Some(rb) = router_bias {
                    weights.read_1d_f32(*rb, &mut scratch.router_bias[..n_exp])?;
                    Some(scratch.router_bias[..n_exp].to_vec())
                } else {
                    None
                };

                expert_buckets.clear();
                for ti in 0..n_tok {
                    let norm_t = &normed_batch[ti * d_emb..(ti + 1) * d_emb];
                    weights.matvec_2d(*router_w, norm_t, &mut scratch.router_logits[..n_exp])?;
                    route_moe_canonical_with_scratch_f32(
                        &scratch.router_logits[..n_exp],
                        bias_opt.as_deref(),
                        router_cfg,
                        &mut scratch.router_scratch,
                        &mut routed_per_tok[ti],
                    );
                    for &(eid, w) in &routed_per_tok[ti] {
                        expert_buckets.entry(eid).or_default().push((ti, w));
                    }
                }

                let is_llama4_input_scale =
                    router_cfg.gating_func == MoeGatingFunc::Llama4InputScale;
                match experts {
                    ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        let unique_eids: Vec<usize> = expert_buckets.keys().copied().collect();
                        weights.prefetch_moe_slices(*gate_exps, *up_exps, *down_exps, &unique_eids);
                        for (&eid, assignments) in &expert_buckets {
                            for &(ti, w) in assignments {
                                let norm_t = &normed_batch[ti * d_emb..(ti + 1) * d_emb];
                                let x_in: &[f32] = if is_llama4_input_scale {
                                    for (dst, &v) in scratch.scaled_in[..d_emb].iter_mut().zip(norm_t.iter()) {
                                        *dst = v * w;
                                    }
                                    &scratch.scaled_in[..d_emb]
                                } else {
                                    norm_t
                                };
                                let out_scale = if is_llama4_input_scale { 1.0 } else { w };
                                weights.matvec_3d_slice(
                                    *gate_exps,
                                    eid,
                                    false,
                                    x_in,
                                    &mut scratch.ffn_gate[..ed],
                                )?;
                                weights.matvec_3d_slice(
                                    *up_exps,
                                    eid,
                                    false,
                                    x_in,
                                    &mut scratch.ffn_up[..ed],
                                )?;
                                for i in 0..ed {
                                    scratch.ffn_gate[i] = swiglu_clamp_f32(
                                        scratch.ffn_gate[i],
                                        scratch.ffn_up[i],
                                        *swiglu_clamp_exp,
                                    );
                                }
                                weights.matvec_3d_slice_scaled_add(
                                    *down_exps,
                                    eid,
                                    &scratch.ffn_gate[..ed],
                                    out_scale,
                                    &mut ffn_acc_batch[ti * d_emb..(ti + 1) * d_emb],
                                )?;
                            }
                        }
                    }
                    ExpertStorageBinding::UnfusedPerExpert {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        for (&eid, assignments) in &expert_buckets {
                            for &(ti, w) in assignments {
                                let norm_t = &normed_batch[ti * d_emb..(ti + 1) * d_emb];
                                let x_in: &[f32] = if is_llama4_input_scale {
                                    for (dst, &v) in scratch.scaled_in[..d_emb].iter_mut().zip(norm_t.iter()) {
                                        *dst = v * w;
                                    }
                                    &scratch.scaled_in[..d_emb]
                                } else {
                                    norm_t
                                };
                                let out_scale = if is_llama4_input_scale { 1.0 } else { w };
                                weights.matvec_2d(
                                    gate_exps[eid],
                                    x_in,
                                    &mut scratch.ffn_gate[..ed],
                                )?;
                                weights.matvec_2d(
                                    up_exps[eid],
                                    x_in,
                                    &mut scratch.ffn_up[..ed],
                                )?;
                                for i in 0..ed {
                                    scratch.ffn_gate[i] = swiglu_clamp_f32(
                                        scratch.ffn_gate[i],
                                        scratch.ffn_up[i],
                                        *swiglu_clamp_exp,
                                    );
                                }
                                weights.matvec_2d_scaled_add(
                                    down_exps[eid],
                                    &scratch.ffn_gate[..ed],
                                    out_scale,
                                    &mut ffn_acc_batch[ti * d_emb..(ti + 1) * d_emb],
                                )?;
                            }
                        }
                    }
                }

                // Shared expert across all `n_tok` tokens (100% GDDR7-resident)
                if let Some(sh) = shared {
                    let sd = sh.shared_dim;
                    for ti in 0..n_tok {
                        let norm_t = &normed_batch[ti * d_emb..(ti + 1) * d_emb];
                        weights.matvec_2d(sh.gate, norm_t, &mut scratch.ffn_gate[..sd])?;
                        weights.matvec_2d(sh.up, norm_t, &mut scratch.ffn_up[..sd])?;
                        for i in 0..sd {
                            scratch.ffn_gate[i] = swiglu_clamp_f32(
                                scratch.ffn_gate[i],
                                scratch.ffn_up[i],
                                *swiglu_clamp_shexp,
                            );
                        }
                        let sh_scale = if let Some(gs_id) = sh.gate_inp_sigmoid {
                            weights.read_1d_f32(gs_id, &mut scratch.shexp_gate_inp[..d_emb])?;
                            let mut dot = 0.0_f64;
                            for (&gw, &nv) in scratch.shexp_gate_inp[..d_emb].iter().zip(norm_t.iter()) {
                                dot += (gw as f64) * (nv as f64);
                            }
                            sigmoid_f32(dot as f32)
                        } else {
                            1.0
                        };
                        weights.matvec_2d_scaled_add(
                            sh.down,
                            &scratch.ffn_gate[..sd],
                            sh_scale,
                            &mut ffn_acc_batch[ti * d_emb..(ti + 1) * d_emb],
                        )?;
                    }
                }
            }
        }

        // 3. FFN mHC post-update for all `n_tok` tokens
        for ti in 0..n_tok {
            dsv41_hc_post_f32(
                &ffn_acc_batch[ti * d_emb..(ti + 1) * d_emb],
                &hc_res_batch[ti * hc_dim..(ti + 1) * hc_dim],
                &ffn_post_batch[ti],
                &ffn_comb_batch[ti],
                &mut hc_streams_batch[ti * hc_dim..(ti + 1) * hc_dim],
            );
        }
    }

    // Final collapse via last FFN's `pre_prev` for every token
    for ti in 0..n_tok {
        dsv41_hc_pre_f32(
            &hc_streams_batch[ti * hc_dim..(ti + 1) * hc_dim],
            &pre_prev_batch[ti],
            &mut hidden_out_flat[ti * d_emb..(ti + 1) * d_emb],
        );
    }
    scratch.hidden[..d_emb]
        .copy_from_slice(&hidden_out_flat[(n_tok - 1) * d_emb..n_tok * d_emb]);
    Ok(())
}

// ============================================================================
// Standard / MLA / DeltaNet Single-Stream Layer Executor
// ============================================================================

pub(crate) fn forward_standard_layer<W: CpuTypedWeightReader>(
    layer: &ValidatedLayerContract,
    weights: &W,
    kv_state: &mut LayerKvState,
    scratch: &mut CpuTypedScratch,
    pos: usize,
    tap: &mut Option<&mut dyn ParityTapSink>,
) -> Result<(), String> {
    let d_emb = scratch.hidden.len();
    scratch.residual[..d_emb].copy_from_slice(&scratch.hidden[..d_emb]);

    // 1. Pre-attention RMSNorm / LayerNorm
    apply_norm_kind_f32(
        &scratch.residual[..d_emb],
        layer.attn_norm,
        layer.attn_norm_kind,
        weights,
        &mut scratch.norm_w,
        &mut scratch.bias_tmp,
        &mut scratch.normed,
    )?;
    emit_parity_tap(
        tap,
        ParityStage::T2PostNorm,
        Some(layer.layer_idx),
        "attn_norm",
        pos,
        &scratch.normed[..d_emb],
    );

    // 2. Mixer execution -> writes `scratch.proj_out[..d_emb]`
    match (&layer.mixer, kv_state) {
        (ValidatedMixer::Gqa(g), LayerKvState::Gqa { k, v, k_stride, v_stride, max_len, len }) => {
            execute_gqa(g, weights, k, v, *k_stride, *v_stride, *max_len, len, scratch, d_emb, pos)?;
        }
        (
            ValidatedMixer::Mla(m),
            LayerKvState::Mla {
                c_kv,
                k_pe,
                idx_k: _,
                kv_lora_rank,
                rope_dim,
                max_len,
                len,
                ..
            },
        ) => {
            execute_mla(
                m,
                weights,
                c_kv,
                k_pe,
                *kv_lora_rank,
                *rope_dim,
                *max_len,
                len,
                scratch,
                d_emb,
                layer.attn_norm_spec.eps,
                pos,
            )?;
        }
        (
            ValidatedMixer::DeltaNet(dn),
            LayerKvState::DeltaNet {
                recurrent,
                conv_ring,
                conv_pos,
            },
        ) => {
            execute_deltanet(
                dn,
                weights,
                recurrent,
                conv_ring,
                conv_pos,
                scratch,
                d_emb,
                layer.attn_norm_spec.eps,
            )?;
        }
        _ => return Err(format!("mismatched mixer/state at layer {}", layer.layer_idx)),
    }
    emit_parity_tap(
        tap,
        ParityStage::T3Attention,
        Some(layer.layer_idx),
        "attn_o_proj",
        pos,
        &scratch.proj_out[..d_emb],
    );

    // 3. Residual merge (optional sandwich attn_post_norm BEFORE residual add)
    match layer.post_norm {
        PostNormMode::PreNormOnly => {
            for i in 0..d_emb {
                scratch.hidden[i] = scratch.residual[i] + scratch.proj_out[i];
            }
        }
        PostNormMode::Sandwich {
            attn_post_norm,
            eps,
            weight_offset,
            ..
        } => {
            weights.read_1d_f32(attn_post_norm, &mut scratch.post_norm_w[..d_emb])?;
            rms_norm_offset_f32(
                &scratch.proj_out[..d_emb],
                &scratch.post_norm_w[..d_emb],
                eps,
                weight_offset,
                &mut scratch.post_norm_tmp[..d_emb],
            );
            for i in 0..d_emb {
                scratch.hidden[i] = scratch.residual[i] + scratch.post_norm_tmp[i];
            }
        }
    }

    // 4. Pre-FFN RMSNorm / LayerNorm + FFN execution -> `scratch.ffn_acc[..d_emb]`
    scratch.residual[..d_emb].copy_from_slice(&scratch.hidden[..d_emb]);
    apply_norm_kind_f32(
        &scratch.residual[..d_emb],
        layer.ffn_norm,
        layer.ffn_norm_kind,
        weights,
        &mut scratch.norm_w,
        &mut scratch.bias_tmp,
        &mut scratch.normed,
    )?;
    emit_parity_tap(
        tap,
        ParityStage::T2PostNorm,
        Some(layer.layer_idx),
        "ffn_norm",
        pos,
        &scratch.normed[..d_emb],
    );

    execute_ffn(layer, weights, scratch, d_emb, pos, tap)?;

    // 5. FFN residual merge (optional sandwich ffn_post_norm BEFORE residual add)
    match layer.post_norm {
        PostNormMode::PreNormOnly => {
            for i in 0..d_emb {
                scratch.hidden[i] = scratch.residual[i] + scratch.ffn_acc[i];
            }
        }
        PostNormMode::Sandwich {
            ffn_post_norm,
            eps,
            weight_offset,
            ..
        } => {
            weights.read_1d_f32(ffn_post_norm, &mut scratch.post_norm_w[..d_emb])?;
            rms_norm_offset_f32(
                &scratch.ffn_acc[..d_emb],
                &scratch.post_norm_w[..d_emb],
                eps,
                weight_offset,
                &mut scratch.post_norm_tmp[..d_emb],
            );
            for i in 0..d_emb {
                scratch.hidden[i] = scratch.residual[i] + scratch.post_norm_tmp[i];
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_gqa<W: CpuTypedWeightReader>(
    g: &GqaLayerBinding,
    weights: &W,
    k_cache: &mut [u16],
    v_cache: &mut [u16],
    k_stride: usize,
    v_stride: usize,
    max_len: usize,
    cache_len: &mut usize,
    scratch: &mut CpuTypedScratch,
    d_emb: usize,
    pos: usize,
) -> Result<(), String> {
    if pos >= max_len {
        return Err(format!("GQA KV cache overflow: pos={pos} >= max_len={max_len}"));
    }
    let khd = g.key_head_dim;
    let vhd = g.value_head_dim;
    let q_dim = g.n_head * khd;
    let k_dim = g.n_kv_head * khd;
    let v_dim = g.n_kv_head * vhd;

    if g.gated_q_interleaved {
        weights.matvec_2d(g.q, &scratch.normed[..d_emb], &mut scratch.q_raw[..2 * q_dim])?;
        for h in 0..g.n_head {
            let src = &scratch.q_raw[h * 2 * khd..(h + 1) * 2 * khd];
            scratch.q_buf[h * khd..(h + 1) * khd].copy_from_slice(&src[..khd]);
            scratch.q_gate[h * khd..(h + 1) * khd].copy_from_slice(&src[khd..2 * khd]);
        }
    } else {
        weights.matvec_2d(g.q, &scratch.normed[..d_emb], &mut scratch.q_buf[..q_dim])?;
    }
    weights.matvec_2d(g.k, &scratch.normed[..d_emb], &mut scratch.k_buf[..k_dim])?;
    weights.matvec_2d(g.v, &scratch.normed[..d_emb], &mut scratch.v_buf[..v_dim])?;

    // Optional QKV biases (Qwen2 / GLM-4)
    if let Some(qb) = g.q_bias {
        weights.read_1d_f32(qb, &mut scratch.bias_tmp[..q_dim])?;
        for i in 0..q_dim {
            scratch.q_buf[i] += scratch.bias_tmp[i];
        }
    }
    if let Some(kb) = g.k_bias {
        weights.read_1d_f32(kb, &mut scratch.bias_tmp[..k_dim])?;
        for i in 0..k_dim {
            scratch.k_buf[i] += scratch.bias_tmp[i];
        }
    }
    if let Some(vb) = g.v_bias {
        weights.read_1d_f32(vb, &mut scratch.bias_tmp[..v_dim])?;
        for i in 0..v_dim {
            scratch.v_buf[i] += scratch.bias_tmp[i];
        }
    }

    // QK-Norm (Weighted RMS or Llama-4 Parameter-Free L2)
    match g.qk_norm {
        QkNormSpec::None => {}
        QkNormSpec::WeightedRms {
            q_norm,
            k_norm,
            eps,
            weight_offset,
        } => {
            let full_vec_q = weights.tensor_1d_len(q_norm) == Some(q_dim) && q_dim > khd;
            let full_vec_k = weights.tensor_1d_len(k_norm) == Some(k_dim) && k_dim > khd;
            if full_vec_q {
                // Full-vector Q-RMSNorm across all `q_dim = n_head * head_dim` (OLMoE / OLMo2)
                weights.read_1d_f32(q_norm, &mut scratch.q_norm_w[..q_dim])?;
                let mut ssq = 0.0_f64;
                for &x in &scratch.q_buf[..q_dim] {
                    ssq += (x as f64) * (x as f64);
                }
                let inv = (1.0_f64 / ((ssq / (q_dim as f64)) + (eps as f64)).sqrt()) as f32;
                for d in 0..q_dim {
                    scratch.q_buf[d] *= inv * (scratch.q_norm_w[d] + weight_offset);
                }
            } else {
                weights.read_1d_f32(q_norm, &mut scratch.q_norm_w[..khd])?;
                for h in 0..g.n_head {
                    let qh = &mut scratch.q_buf[h * khd..(h + 1) * khd];
                    let mut ssq = 0.0_f64;
                    for &x in qh.iter() {
                        ssq += (x as f64) * (x as f64);
                    }
                    let inv = (1.0_f64 / ((ssq / (khd as f64)) + (eps as f64)).sqrt()) as f32;
                    for (d, qv) in qh.iter_mut().enumerate().take(khd) {
                        *qv *= inv * (scratch.q_norm_w[d] + weight_offset);
                    }
                }
            }
            if full_vec_k {
                // Full-vector K-RMSNorm across all `k_dim = n_kv_head * head_dim` (OLMoE / OLMo2)
                weights.read_1d_f32(k_norm, &mut scratch.k_norm_w[..k_dim])?;
                let mut ssq = 0.0_f64;
                for &x in &scratch.k_buf[..k_dim] {
                    ssq += (x as f64) * (x as f64);
                }
                let inv = (1.0_f64 / ((ssq / (k_dim as f64)) + (eps as f64)).sqrt()) as f32;
                for d in 0..k_dim {
                    scratch.k_buf[d] *= inv * (scratch.k_norm_w[d] + weight_offset);
                }
            } else {
                weights.read_1d_f32(k_norm, &mut scratch.k_norm_w[..khd])?;
                for h in 0..g.n_kv_head {
                    let kh = &mut scratch.k_buf[h * khd..(h + 1) * khd];
                    let mut ssq = 0.0_f64;
                    for &x in kh.iter() {
                        ssq += (x as f64) * (x as f64);
                    }
                    let inv = (1.0_f64 / ((ssq / (khd as f64)) + (eps as f64)).sqrt()) as f32;
                    for (d, kv) in kh.iter_mut().enumerate().take(khd) {
                        *kv *= inv * (scratch.k_norm_w[d] + weight_offset);
                    }
                }
            }
        }
        QkNormSpec::ParameterFreeL2 { eps } => {
            for h in 0..g.n_head {
                let qh = &mut scratch.q_buf[h * khd..(h + 1) * khd];
                let mut ssq = 0.0_f64;
                for &x in qh.iter() {
                    ssq += (x as f64) * (x as f64);
                }
                let inv = (1.0_f64 / ((ssq / (khd as f64)) + (eps as f64)).sqrt()) as f32;
                for x in qh.iter_mut() {
                    *x *= inv;
                }
            }
            for h in 0..g.n_kv_head {
                let kh = &mut scratch.k_buf[h * khd..(h + 1) * khd];
                let mut ssq = 0.0_f64;
                for &x in kh.iter() {
                    ssq += (x as f64) * (x as f64);
                }
                let inv = (1.0_f64 / ((ssq / (khd as f64)) + (eps as f64)).sqrt()) as f32;
                for x in kh.iter_mut() {
                    *x *= inv;
                }
            }
        }
    }

    // Orthogonal RoPE (or NoPE + Llama-4 temperature scale on Q only)
    apply_rope_f32(&mut scratch.q_buf[..q_dim], g.n_head, khd, pos, &g.rope);
    if g.rope.pairing != crate::arch::RopePairing::None {
        apply_rope_f32(&mut scratch.k_buf[..k_dim], g.n_kv_head, khd, pos, &g.rope);
    }

    // Write FP16 KV cache (2 bytes/elem — halves host RAM vs FP32)
    let k_dst = &mut k_cache[pos * k_stride..pos * k_stride + k_dim];
    for (dst, &val) in k_dst.iter_mut().zip(scratch.k_buf[..k_dim].iter()) {
        *dst = oflo_cpu::f32_to_f16(val);
    }
    let v_dst = &mut v_cache[pos * v_stride..pos * v_stride + v_dim];
    for (dst, &val) in v_dst.iter_mut().zip(scratch.v_buf[..v_dim].iter()) {
        *dst = oflo_cpu::f32_to_f16(val);
    }
    if pos + 1 > *cache_len {
        *cache_len = pos + 1;
    }

    // Causal GQA with sliding window / chunked attention / optional attn_logit_softcap
    let mut start = 0usize;
    if let Some(win) = g.sliding_window {
        if win > 0 && pos + 1 > win {
            start = start.max(pos + 1 - win);
        }
    }
    if let Some(cs) = g.chunk_size.and_then(std::num::NonZeroUsize::new) {
        start = start.max((pos / cs) * cs.get());
    }
    let scale = g.attn_scale as f64;
    let softcap = g.attn_logit_softcap as f64;
    let group = (g.n_head / g.n_kv_head.max(1)).max(1);
    let out_dim = g.n_head * vhd;

    for h in 0..g.n_head {
        let kvh = (h / group).min(g.n_kv_head - 1);
        let qh = &scratch.q_buf[h * khd..(h + 1) * khd];
        let oh = &mut scratch.attn_ctx[h * vhd..(h + 1) * vhd];
        oh.fill(0.0);
        let mut r_max = f64::NEG_INFINITY;
        let mut r_sum = 0.0_f64;

        for p in start..=pos {
            let kp = &k_cache[p * k_stride + kvh * khd..p * k_stride + (kvh + 1) * khd];
            let vp = &v_cache[p * v_stride + kvh * vhd..p * v_stride + (kvh + 1) * vhd];
            let mut dot = 0.0_f64;
            for d in 0..khd {
                dot += (qh[d] as f64) * (oflo_cpu::f16_to_f32(kp[d]) as f64);
            }
            let mut logit = dot * scale;
            if softcap > 0.0 {
                logit = softcap * (logit / softcap).tanh();
            }
            if logit > r_max {
                let sc = if r_sum > 0.0 { (r_max - logit).exp() } else { 0.0 };
                r_sum = r_sum * sc + 1.0;
                let scf = sc as f32;
                for d in 0..vhd {
                    oh[d] = oh[d] * scf + oflo_cpu::f16_to_f32(vp[d]);
                }
                r_max = logit;
            } else {
                let w = (logit - r_max).exp();
                r_sum += w;
                let wf = w as f32;
                for d in 0..vhd {
                    oh[d] += wf * oflo_cpu::f16_to_f32(vp[d]);
                }
            }
        }
        let inv = if r_sum > 0.0 { (1.0 / r_sum) as f32 } else { 0.0 };
        for v in oh.iter_mut() {
            *v *= inv;
        }
    }

    // Output gating (Qwen3.5 interleaved gated_q OR Muse-Glimmer separate attn_gate)
    if let Some(gate_id) = g.separate_attn_gate {
        weights.matvec_2d(gate_id, &scratch.normed[..d_emb], &mut scratch.q_gate[..out_dim])?;
        for i in 0..out_dim {
            scratch.attn_ctx[i] *= sigmoid_f32(scratch.q_gate[i]);
        }
    } else if g.gated_q_interleaved {
        for i in 0..out_dim {
            scratch.attn_ctx[i] *= sigmoid_f32(scratch.q_gate[i]);
        }
    }

    weights.matvec_2d(g.wo, &scratch.attn_ctx[..out_dim], &mut scratch.proj_out[..d_emb])?;
    if let Some(ob) = g.wo_bias {
        weights.read_1d_f32(ob, &mut scratch.bias_tmp[..d_emb])?;
        for i in 0..d_emb {
            scratch.proj_out[i] += scratch.bias_tmp[i];
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_mla<W: CpuTypedWeightReader>(
    m: &MlaLayerBinding,
    weights: &W,
    c_kv_cache: &mut [f32],
    k_pe_cache: &mut [f32],
    r: usize,
    rd: usize,
    max_len: usize,
    cache_len: &mut usize,
    scratch: &mut CpuTypedScratch,
    d_emb: usize,
    rms_eps: f32,
    pos: usize,
) -> Result<(), String> {
    if pos >= max_len {
        return Err(format!("MLA KV cache overflow: pos={pos} >= max_len={max_len}"));
    }
    let nh = m.n_head;
    let nope = m.qk_nope_head_dim;
    let vhd = m.v_head_dim;
    let qkd = nope + rd;

    // 1. Q projection (LoRA or Direct) -> [n_head * (nope + rd)]
    match m.q_proj {
        MlaQueryBinding::LoRa {
            q_a,
            q_a_norm,
            q_b,
            q_lora_rank,
        } => {
            weights.matvec_2d(q_a, &scratch.normed[..d_emb], &mut scratch.q_latent[..q_lora_rank])?;
            weights.read_1d_f32(q_a_norm, &mut scratch.norm_w[..q_lora_rank])?;
            rms_norm_offset_f32(
                &scratch.q_latent[..q_lora_rank],
                &scratch.norm_w[..q_lora_rank],
                rms_eps,
                0.0,
                &mut scratch.q_latent_norm[..q_lora_rank],
            );
            weights.matvec_2d(
                q_b,
                &scratch.q_latent_norm[..q_lora_rank],
                &mut scratch.q_raw[..nh * qkd],
            )?;
        }
        MlaQueryBinding::Direct { q } => {
            weights.matvec_2d(q, &scratch.normed[..d_emb], &mut scratch.q_raw[..nh * qkd])?;
        }
    }

    // Extract q_rope and apply Normal/YaRN RoPE
    for h in 0..nh {
        scratch.q_rope[h * rd..(h + 1) * rd]
            .copy_from_slice(&scratch.q_raw[h * qkd + nope..h * qkd + qkd]);
    }
    apply_rope_f32(&mut scratch.q_rope[..nh * rd], nh, rd, pos, &m.rope);

    // 2. Compressed KV latent projection + RMSNorm(c_KV) + Normal/YaRN RoPE(k_pe)
    weights.matvec_2d(m.kv_a_mqa, &scratch.normed[..d_emb], &mut scratch.kv_a[..r + rd])?;
    weights.read_1d_f32(m.kv_a_norm, &mut scratch.norm_w[..r])?;
    rms_norm_offset_f32(
        &scratch.kv_a[..r],
        &scratch.norm_w[..r],
        rms_eps,
        0.0,
        &mut scratch.c_kv[..r],
    );
    scratch.k_pe[..rd].copy_from_slice(&scratch.kv_a[r..r + rd]);
    apply_rope_f32(&mut scratch.k_pe[..rd], 1, rd, pos, &m.rope);

    c_kv_cache[pos * r..(pos + 1) * r].copy_from_slice(&scratch.c_kv[..r]);
    k_pe_cache[pos * rd..(pos + 1) * rd].copy_from_slice(&scratch.k_pe[..rd]);
    if pos + 1 > *cache_len {
        *cache_len = pos + 1;
    }

    let scale = m.attn_scale as f64;
    match m.kv_up {
        MlaKvUpBinding::Split3D {
            k_b,
            v_b,
            k_b_cols_is_nope,
            v_b_cols_is_lora,
        } => {
            // Matrix-absorbed query: q_absorbed[h] = W_UK[h] @ q_nope[h] ([r])
            for h in 0..nh {
                weights.matvec_3d_slice(
                    k_b,
                    h,
                    !k_b_cols_is_nope,
                    &scratch.q_raw[h * qkd..h * qkd + nope],
                    &mut scratch.q_absorbed[h * r..(h + 1) * r],
                )?;
            }

            // Attend directly in compressed latent space (MQA over c_KV + k_pe)
            for h in 0..nh {
                let qa = &scratch.q_absorbed[h * r..(h + 1) * r];
                let qr = &scratch.q_rope[h * rd..(h + 1) * rd];
                let oh = &mut scratch.mla_latent_ctx[h * r..(h + 1) * r];
                oh.fill(0.0);
                let mut r_max = f64::NEG_INFINITY;
                let mut r_sum = 0.0_f64;

                for p in 0..=pos {
                    let ck = &c_kv_cache[p * r..(p + 1) * r];
                    let kp = &k_pe_cache[p * rd..(p + 1) * rd];
                    let mut dot = 0.0_f64;
                    for i in 0..r {
                        dot += (qa[i] as f64) * (ck[i] as f64);
                    }
                    for i in 0..rd {
                        dot += (qr[i] as f64) * (kp[i] as f64);
                    }
                    let logit = dot * scale;
                    if logit > r_max {
                        let sc = if r_sum > 0.0 { (r_max - logit).exp() } else { 0.0 };
                        r_sum = r_sum * sc + 1.0;
                        let scf = sc as f32;
                        for i in 0..r {
                            oh[i] = oh[i] * scf + ck[i];
                        }
                        r_max = logit;
                    } else {
                        let w = (logit - r_max).exp();
                        r_sum += w;
                        let wf = w as f32;
                        for i in 0..r {
                            oh[i] += wf * ck[i];
                        }
                    }
                }
                let inv = if r_sum > 0.0 { (1.0 / r_sum) as f32 } else { 0.0 };
                for v in oh.iter_mut() {
                    *v *= inv;
                }
            }

            // Expand latent context via W_UV[h]: attn_ctx[h] = W_UV[h] @ mla_latent_ctx[h] ([vhd])
            for h in 0..nh {
                weights.matvec_3d_slice(
                    v_b,
                    h,
                    !v_b_cols_is_lora,
                    &scratch.mla_latent_ctx[h * r..(h + 1) * r],
                    &mut scratch.attn_ctx[h * vhd..(h + 1) * vhd],
                )?;
            }
        }
        MlaKvUpBinding::JointKvB { kv_b } => {
            // Legacy unsplit kv_b fallback: decompress per cached step on-the-fly with 0 allocations
            let kv_b_len = nh * (nope + vhd);
            for h in 0..nh {
                scratch.attn_ctx[h * vhd..(h + 1) * vhd].fill(0.0);
            }
            let mut r_max = vec![f64::NEG_INFINITY; nh];
            let mut r_sum = vec![0.0_f64; nh];
            for p in 0..=pos {
                weights.matvec_2d(
                    kv_b,
                    &c_kv_cache[p * r..(p + 1) * r],
                    &mut scratch.mla_kv_b_out[..kv_b_len],
                )?;
                let kp = &k_pe_cache[p * rd..(p + 1) * rd];
                for h in 0..nh {
                    let qn = &scratch.q_raw[h * qkd..h * qkd + nope];
                    let qr = &scratch.q_rope[h * rd..(h + 1) * rd];
                    let kn = &scratch.mla_kv_b_out[h * (nope + vhd)..h * (nope + vhd) + nope];
                    let vp = &scratch.mla_kv_b_out[h * (nope + vhd) + nope..(h + 1) * (nope + vhd)];
                    let mut dot = 0.0_f64;
                    for i in 0..nope {
                        dot += (qn[i] as f64) * (kn[i] as f64);
                    }
                    for i in 0..rd {
                        dot += (qr[i] as f64) * (kp[i] as f64);
                    }
                    let logit = dot * scale;
                    let oh = &mut scratch.attn_ctx[h * vhd..(h + 1) * vhd];
                    if logit > r_max[h] {
                        let sc = if r_sum[h] > 0.0 {
                            (r_max[h] - logit).exp()
                        } else {
                            0.0
                        };
                        r_sum[h] = r_sum[h] * sc + 1.0;
                        let scf = sc as f32;
                        for i in 0..vhd {
                            oh[i] = oh[i] * scf + vp[i];
                        }
                        r_max[h] = logit;
                    } else {
                        let w = (logit - r_max[h]).exp();
                        r_sum[h] += w;
                        let wf = w as f32;
                        for i in 0..vhd {
                            oh[i] += wf * vp[i];
                        }
                    }
                }
            }
            for (h, &rs) in r_sum.iter().enumerate().take(nh) {
                let inv = if rs > 0.0 { (1.0 / rs) as f32 } else { 0.0 };
                for v in &mut scratch.attn_ctx[h * vhd..(h + 1) * vhd] {
                    *v *= inv;
                }
            }
        }
    }

    weights.matvec_2d(m.wo, &scratch.attn_ctx[..nh * vhd], &mut scratch.proj_out[..d_emb])
}

#[allow(clippy::too_many_arguments)]
fn execute_deltanet<W: CpuTypedWeightReader>(
    dn: &DeltaNetLayerBinding,
    weights: &W,
    recurrent: &mut [f32],
    conv_ring: &mut [f32],
    conv_pos: &mut usize,
    scratch: &mut CpuTypedScratch,
    d_emb: usize,
    rms_eps: f32,
) -> Result<(), String> {
    let d = dn.state_size;
    let g_cnt = dn.group_count.max(1);
    let r_cnt = dn.time_step_rank.max(1);
    let q_total = g_cnt * d;
    let v_total = r_cnt * d;
    let qkv_total = 2 * q_total + v_total;

    let use_silu_gate = match dn.layout {
        DeltaNetLayout::Qwen35SplitSilu {
            qkv,
            gate,
            alpha,
            beta,
        } => {
            weights.matvec_2d(qkv, &scratch.normed[..d_emb], &mut scratch.ssm_qkv[..qkv_total])?;
            weights.matvec_2d(gate, &scratch.normed[..d_emb], &mut scratch.ssm_gate[..v_total])?;
            weights.matvec_2d(alpha, &scratch.normed[..d_emb], &mut scratch.ssm_alpha[..r_cnt])?;
            weights.matvec_2d(beta, &scratch.normed[..d_emb], &mut scratch.ssm_beta[..r_cnt])?;
            true
        }
        DeltaNetLayout::Qwen4FusedSigmoid {
            qkv_gate,
            beta_alpha,
        } => {
            // Fused [qkv || gate] and [beta || alpha]
            let fused_len = qkv_total + v_total;
            if scratch.q_raw.len() < fused_len {
                return Err("scratch.q_raw too small for fused DeltaNet".into());
            }
            weights.matvec_2d(qkv_gate, &scratch.normed[..d_emb], &mut scratch.q_raw[..fused_len])?;
            scratch.ssm_qkv[..qkv_total].copy_from_slice(&scratch.q_raw[..qkv_total]);
            scratch.ssm_gate[..v_total].copy_from_slice(&scratch.q_raw[qkv_total..fused_len]);
            weights.matvec_2d(beta_alpha, &scratch.normed[..d_emb], &mut scratch.q_raw[..2 * r_cnt])?;
            scratch.ssm_beta[..r_cnt].copy_from_slice(&scratch.q_raw[..r_cnt]);
            scratch.ssm_alpha[..r_cnt].copy_from_slice(&scratch.q_raw[r_cnt..2 * r_cnt]);
            false
        }
    };

    // Causal depthwise Conv1D with persistent `conv_ring` / `conv_pos` state across tokens
    if let Some(conv_id) = dn.conv1d {
        let k_sz = dn.conv_kernel;
        if k_sz > 0 && conv_ring.len() >= k_sz * qkv_total {
            let slot = *conv_pos % k_sz;
            conv_ring[slot * qkv_total..(slot + 1) * qkv_total]
                .copy_from_slice(&scratch.ssm_qkv[..qkv_total]);
            let mut conv_w = vec![0.0_f32; k_sz * qkv_total];
            if weights.read_1d_f32(conv_id, &mut conv_w).is_ok() {
                for ch in 0..qkv_total {
                    let mut acc = 0.0_f32;
                    for tap in 0..k_sz {
                        // Oldest tap is `(slot + 1 + tap) % k_sz`, newest is `slot` (tap = k_sz - 1)
                        let ring_slot = (slot + 1 + tap) % k_sz;
                        acc += conv_ring[ring_slot * qkv_total + ch] * conv_w[ch * k_sz + tap];
                    }
                    scratch.ssm_qkv[ch] = silu_f32(acc);
                }
            }
            *conv_pos = (slot + 1) % k_sz;
        }
    }

    weights.read_1d_f32(dn.ssm_a, &mut scratch.ssm_a[..r_cnt])?;
    weights.read_1d_f32(dn.ssm_dt_bias, &mut scratch.ssm_dt_bias[..r_cnt])?;
    weights.read_1d_f32(dn.ssm_norm, &mut scratch.ssm_norm_w[..d])?;

    let heads_per_group = (r_cnt / g_cnt).max(1);
    for h in 0..r_cnt {
        let g = (h / heads_per_group).min(g_cnt - 1);
        let q = &scratch.ssm_qkv[g * d..(g + 1) * d];
        let k = &scratch.ssm_qkv[q_total + g * d..q_total + (g + 1) * d];
        let v = &scratch.ssm_qkv[2 * q_total + h * d..2 * q_total + (h + 1) * d];
        let gate = &scratch.ssm_gate[h * d..(h + 1) * d];
        let st = &mut recurrent[h * d * d..(h + 1) * d * d];
        let out_h = &mut scratch.ssm_concat[h * d..(h + 1) * d];

        let q_norm = (q.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() + (rms_eps as f64))
            .sqrt() as f32;
        let k_norm = (k.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() + (rms_eps as f64))
            .sqrt() as f32;
        let inv_q = 1.0 / (q_norm * (d as f32).sqrt());
        let inv_k = 1.0 / k_norm;
        let neg_a = if scratch.ssm_a[h] <= 0.0 {
            scratch.ssm_a[h]
        } else {
            -scratch.ssm_a[h].exp()
        };
        let decay = (neg_a * softplus_f32(scratch.ssm_alpha[h] + scratch.ssm_dt_bias[h])).exp();
        let beta = sigmoid_f32(scratch.ssm_beta[h]);

        scratch.ssm_pred[..d].fill(0.0);
        scratch.ssm_raw_out[..d].fill(0.0);
        for dk in 0..d {
            let kh = k[dk] * inv_k;
            let row = &mut st[dk * d..(dk + 1) * d];
            for (dv, rv) in row.iter_mut().enumerate().take(d) {
                *rv *= decay;
                scratch.ssm_pred[dv] += *rv * kh;
            }
        }
        for dk in 0..d {
            let kh = k[dk] * inv_k;
            let qh = q[dk] * inv_q;
            let row = &mut st[dk * d..(dk + 1) * d];
            for (dv, rv) in row.iter_mut().enumerate().take(d) {
                let delta = v[dv] - scratch.ssm_pred[dv];
                *rv += beta * kh * delta;
                scratch.ssm_raw_out[dv] += *rv * qh;
            }
        }
        rms_norm_offset_f32(
            &scratch.ssm_raw_out[..d],
            &scratch.ssm_norm_w[..d],
            rms_eps,
            0.0,
            &mut scratch.ssm_normed[..d],
        );
        if use_silu_gate {
            for dv in 0..d {
                out_h[dv] = scratch.ssm_normed[dv] * silu_f32(gate[dv]);
            }
        } else {
            for dv in 0..d {
                out_h[dv] = scratch.ssm_normed[dv] * sigmoid_f32(gate[dv]);
            }
        }
    }

    weights.matvec_2d(
        dn.ssm_out,
        &scratch.ssm_concat[..v_total],
        &mut scratch.proj_out[..d_emb],
    )
}

fn execute_ffn<W: CpuTypedWeightReader>(
    layer: &ValidatedLayerContract,
    weights: &W,
    scratch: &mut CpuTypedScratch,
    d_emb: usize,
    pos: usize,
    tap: &mut Option<&mut dyn ParityTapSink>,
) -> Result<(), String> {
    scratch.ffn_acc[..d_emb].fill(0.0);
    let act_kind = layer.ffn_activation;
    match &layer.ffn {
        ValidatedFfn::Dense {
            binding,
            swiglu_clamp,
        } => match *binding {
            DenseFfnBinding::Split {
                gate,
                up,
                down,
                ffn_dim,
            } => {
                weights.matvec_2d(gate, &scratch.normed[..d_emb], &mut scratch.ffn_gate[..ffn_dim])?;
                if let Some(gb) = layer.ffn_gate_bias {
                    let mut b = vec![0.0_f32; ffn_dim];
                    weights.read_1d_f32(gb, &mut b)?;
                    for (dst, &bv) in scratch.ffn_gate[..ffn_dim].iter_mut().zip(b.iter()) {
                        *dst += bv;
                    }
                }
                if gate == up && matches!(act_kind, FfnActivationKind::Gelu | FfnActivationKind::Silu) {
                    // Single-projection GELU/SiLU MLP (e.g., GPT-2/Falcon/BERT-style)
                    for g in &mut scratch.ffn_gate[..ffn_dim] {
                        *g = match act_kind {
                            FfnActivationKind::Gelu => gelu_tanh_f32(*g),
                            _ => silu_f32(*g),
                        };
                    }
                } else {
                    weights.matvec_2d(up, &scratch.normed[..d_emb], &mut scratch.ffn_up[..ffn_dim])?;
                    if let Some(ub) = layer.ffn_up_bias {
                        let mut b = vec![0.0_f32; ffn_dim];
                        weights.read_1d_f32(ub, &mut b)?;
                        for (dst, &bv) in scratch.ffn_up[..ffn_dim].iter_mut().zip(b.iter()) {
                            *dst += bv;
                        }
                    }
                    for i in 0..ffn_dim {
                        scratch.ffn_gate[i] = apply_ffn_activation_f32(
                            act_kind,
                            scratch.ffn_gate[i],
                            scratch.ffn_up[i],
                            *swiglu_clamp,
                        );
                    }
                }
                weights.matvec_2d(down, &scratch.ffn_gate[..ffn_dim], &mut scratch.ffn_acc[..d_emb])?;
                if let Some(db) = layer.ffn_down_bias {
                    weights.read_1d_f32(db, &mut scratch.bias_tmp[..d_emb])?;
                    for i in 0..d_emb {
                        scratch.ffn_acc[i] += scratch.bias_tmp[i];
                    }
                }
            }
            DenseFfnBinding::FusedGateUp {
                gate_up,
                down,
                ffn_dim,
            } => {
                weights.matvec_2d(
                    gate_up,
                    &scratch.normed[..d_emb],
                    &mut scratch.ffn_fused_gu[..2 * ffn_dim],
                )?;
                for i in 0..ffn_dim {
                    scratch.ffn_gate[i] = apply_ffn_activation_f32(
                        act_kind,
                        scratch.ffn_fused_gu[i],
                        scratch.ffn_fused_gu[ffn_dim + i],
                        *swiglu_clamp,
                    );
                }
                weights.matvec_2d(down, &scratch.ffn_gate[..ffn_dim], &mut scratch.ffn_acc[..d_emb])?;
                if let Some(db) = layer.ffn_down_bias {
                    weights.read_1d_f32(db, &mut scratch.bias_tmp[..d_emb])?;
                    for i in 0..d_emb {
                        scratch.ffn_acc[i] += scratch.bias_tmp[i];
                    }
                }
            }
        },
        ValidatedFfn::Moe {
            router_w,
            router_bias,
            router_cfg,
            experts,
            n_experts,
            expert_dim,
            swiglu_clamp_exp,
            shared,
            swiglu_clamp_shexp,
        } => {
            let n_exp = *n_experts;
            let ed = *expert_dim;
            weights.matvec_2d(
                *router_w,
                &scratch.normed[..d_emb],
                &mut scratch.router_logits[..n_exp],
            )?;
            let bias_opt = if let Some(rb) = router_bias {
                weights.read_1d_f32(*rb, &mut scratch.router_bias[..n_exp])?;
                Some(&scratch.router_bias[..n_exp])
            } else {
                None
            };
            route_moe_canonical_with_scratch_f32(
                &scratch.router_logits[..n_exp],
                bias_opt,
                router_cfg,
                &mut scratch.router_scratch,
                &mut scratch.routed_selected,
            );
            emit_moe_router_tap(
                tap,
                layer.layer_idx,
                pos,
                &scratch.router_logits[..n_exp],
                &scratch.routed_selected,
            );

            let is_llama4_input_scale =
                router_cfg.gating_func == MoeGatingFunc::Llama4InputScale;
            if let ExpertStorageBinding::Packed3D {
                gate_exps,
                up_exps,
                down_exps,
            } = experts
            {
                let mut eids = [0usize; 16];
                let n = scratch.routed_selected.len().min(eids.len());
                for (i, &(eid, _)) in scratch.routed_selected.iter().take(n).enumerate() {
                    eids[i] = eid;
                }
                weights.prefetch_moe_slices(*gate_exps, *up_exps, *down_exps, &eids[..n]);
            }
            for idx in 0..scratch.routed_selected.len() {
                let (eid, w) = scratch.routed_selected[idx];
                let x_in: &[f32] = if is_llama4_input_scale {
                    for i in 0..d_emb {
                        scratch.scaled_in[i] = scratch.normed[i] * w;
                    }
                    &scratch.scaled_in[..d_emb]
                } else {
                    &scratch.normed[..d_emb]
                };
                let out_scale = if is_llama4_input_scale { 1.0 } else { w };

                match experts {
                    ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        weights.matvec_3d_slice(
                            *gate_exps,
                            eid,
                            false,
                            x_in,
                            &mut scratch.ffn_gate[..ed],
                        )?;
                        weights.matvec_3d_slice(
                            *up_exps,
                            eid,
                            false,
                            x_in,
                            &mut scratch.ffn_up[..ed],
                        )?;
                        for i in 0..ed {
                            scratch.ffn_gate[i] = swiglu_clamp_f32(
                                scratch.ffn_gate[i],
                                scratch.ffn_up[i],
                                *swiglu_clamp_exp,
                            );
                        }
                        weights.matvec_3d_slice_scaled_add(
                            *down_exps,
                            eid,
                            &scratch.ffn_gate[..ed],
                            out_scale,
                            &mut scratch.ffn_acc[..d_emb],
                        )?;
                    }
                    ExpertStorageBinding::UnfusedPerExpert {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        weights.matvec_2d(gate_exps[eid], x_in, &mut scratch.ffn_gate[..ed])?;
                        weights.matvec_2d(up_exps[eid], x_in, &mut scratch.ffn_up[..ed])?;
                        for i in 0..ed {
                            scratch.ffn_gate[i] = swiglu_clamp_f32(
                                scratch.ffn_gate[i],
                                scratch.ffn_up[i],
                                *swiglu_clamp_exp,
                            );
                        }
                        weights.matvec_2d_scaled_add(
                            down_exps[eid],
                            &scratch.ffn_gate[..ed],
                            out_scale,
                            &mut scratch.ffn_acc[..d_emb],
                        )?;
                    }
                }
            }

            // Optional shared expert (unconditional or sigmoid-gated)
            if let Some(sh) = shared {
                let sdim = sh.shared_dim;
                let sh_scale = if let Some(gi) = sh.gate_inp_sigmoid {
                    weights.read_1d_f32(gi, &mut scratch.shexp_gate_inp[..d_emb])?;
                    let mut dot = 0.0_f64;
                    for i in 0..d_emb {
                        dot += (scratch.shexp_gate_inp[i] as f64) * (scratch.normed[i] as f64);
                    }
                    sigmoid_f32(dot as f32)
                } else {
                    1.0
                };
                weights.matvec_2d(sh.gate, &scratch.normed[..d_emb], &mut scratch.ffn_gate[..sdim])?;
                weights.matvec_2d(sh.up, &scratch.normed[..d_emb], &mut scratch.ffn_up[..sdim])?;
                for i in 0..sdim {
                    scratch.ffn_gate[i] = swiglu_clamp_f32(
                        scratch.ffn_gate[i],
                        scratch.ffn_up[i],
                        *swiglu_clamp_shexp,
                    );
                }
                weights.matvec_2d_scaled_add(
                    sh.down,
                    &scratch.ffn_gate[..sdim],
                    sh_scale,
                    &mut scratch.ffn_acc[..d_emb],
                )?;
            }
        }
    }
    Ok(())
}

/// Simple in-memory FP32 [`CpuTypedWeightReader`] for deterministic unit tests and parity fixtures.
#[derive(Debug, Default, Clone)]
pub struct InMemoryF32Weights {
    pub data: Vec<Vec<f32>>,
    pub dims: Vec<Vec<usize>>,
}

impl CpuTypedWeightReader for InMemoryF32Weights {
    fn gather_row_f32(&self, id: TensorId, row_idx: usize, out: &mut [f32]) -> Result<(), String> {
        let d = self.dims[id.index()][0];
        let src = &self.data[id.index()][row_idx * d..(row_idx + 1) * d];
        out[..d].copy_from_slice(src);
        Ok(())
    }

    fn read_1d_f32(&self, id: TensorId, out: &mut [f32]) -> Result<(), String> {
        let src = &self.data[id.index()];
        out[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn matvec_2d(&self, id: TensorId, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let in_dim = self.dims[id.index()][0];
        let out_dim = self.dims[id.index()][1];
        let w = &self.data[id.index()];
        for (r, dst) in out.iter_mut().take(out_dim).enumerate() {
            let row = &w[r * in_dim..(r + 1) * in_dim];
            let mut acc = 0.0_f64;
            for c in 0..in_dim {
                acc += (row[c] as f64) * (x[c] as f64);
            }
            *dst = acc as f32;
        }
        Ok(())
    }

    fn matvec_2d_scaled_add(
        &self,
        id: TensorId,
        x: &[f32],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let in_dim = self.dims[id.index()][0];
        let out_dim = self.dims[id.index()][1];
        let w = &self.data[id.index()];
        let sc = scale as f64;
        for (r, dst) in out.iter_mut().take(out_dim).enumerate() {
            let row = &w[r * in_dim..(r + 1) * in_dim];
            let mut acc = 0.0_f64;
            for c in 0..in_dim {
                acc += (row[c] as f64) * (x[c] as f64);
            }
            *dst = ((*dst as f64) + sc * acc) as f32;
        }
        Ok(())
    }

    fn matvec_3d_slice(
        &self,
        id: TensorId,
        slice_idx: usize,
        transposed: bool,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let ne0 = self.dims[id.index()][0];
        let ne1 = self.dims[id.index()][1];
        let slice = &self.data[id.index()][slice_idx * ne0 * ne1..(slice_idx + 1) * ne0 * ne1];
        if !transposed {
            for (r, dst) in out.iter_mut().take(ne1).enumerate() {
                let row = &slice[r * ne0..(r + 1) * ne0];
                let mut acc = 0.0_f64;
                for c in 0..ne0 {
                    acc += (row[c] as f64) * (x[c] as f64);
                }
                *dst = acc as f32;
            }
        } else {
            out[..ne0].fill(0.0);
            for r in 0..ne1 {
                let xr = x[r] as f64;
                let row = &slice[r * ne0..(r + 1) * ne0];
                for c in 0..ne0 {
                    out[c] = ((out[c] as f64) + xr * (row[c] as f64)) as f32;
                }
            }
        }
        Ok(())
    }

    fn matvec_3d_slice_scaled_add(
        &self,
        id: TensorId,
        slice_idx: usize,
        x: &[f32],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let ne0 = self.dims[id.index()][0];
        let ne1 = self.dims[id.index()][1];
        let slice = &self.data[id.index()][slice_idx * ne0 * ne1..(slice_idx + 1) * ne0 * ne1];
        let sc = scale as f64;
        for (r, dst) in out.iter_mut().take(ne1).enumerate() {
            let row = &slice[r * ne0..(r + 1) * ne0];
            let mut acc = 0.0_f64;
            for c in 0..ne0 {
                acc += (row[c] as f64) * (x[c] as f64);
            }
            *dst = ((*dst as f64) + sc * acc) as f32;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{ContractValidationInput, ContractValidator};
    use crate::parity_tap::RecordingParityTapSink;
    use crate::startup::GgufTensorMeta;
    use oflo_gguf::GgufModelMeta;
    use oflo_tensor::{QuantCapabilityMask, QuantFormat};
    use rustc_hash::FxHashMap;
    use std::collections::HashMap;

    fn det_data(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / 16_777_216.0;
                (u - 0.5) * 2.0 * scale
            })
            .collect()
    }

    #[test]
    fn muse_glimmer_typed_runtime_is_zero_alloc_and_emits_taps() {
        let meta = GgufModelMeta {
            architecture: "muse-glimmer".into(),
            name: None,
            file_type: None,
            block_count: 2,
            embedding_length: 8,
            context_length: 64,
            head_count: 2,
            head_count_kv: 1,
            key_length: 4,
            value_length: 4,
            key_length_mla: 0,
            value_length_mla: 0,
            feed_forward_length: 16,
            rope_dim: 4,
            expert_count: 0,
            expert_used_count: 0,
            expert_ffn_length: 0,
            shared_ffn_length: 0,
            expert_shared_count: 0,
            leading_dense_block_count: 0,
            nextn_predict_layers: 0,
            full_attention_interval: 0,
            ssm_inner_size: 0,
            ssm_state_size: 0,
            ssm_conv_kernel: 0,
            ssm_group_count: 0,
            hyper_connection_count: 0,
            kv_lora_rank: 0,
            q_lora_rank: 0,
            rope_scaling_type: None,
            rope_scaling_factor: 1.0,
            rope_scaling_orig_ctx: 0,
            rope_scaling_yarn_beta_fast: 32.0,
            rope_scaling_yarn_beta_slow: 1.0,
            rope_scaling_yarn_ext_factor: -1.0,
            rope_scaling_yarn_attn_factor: 1.0,
            rope_scaling_yarn_log_multiplier: 0.0,
            expert_gating_func: 0,
            expert_weights_scale: 0.0,
            expert_weights_norm: None,
            expert_group_count: 0,
            expert_group_used_count: 0,
            sliding_window: 16,
            attention_scale: 0.0,
            logit_scale: 0.75,
            attn_logit_softcap: 0.0,
            final_logit_softcap: 30.0,
            eot_token_id: None,
            add_bos_token: None,
            add_space_prefix: None,
            split_no: 0,
            split_count: 1,
        };
        let mut idx = HashMap::new();
        let mut add = |name: &str, dims: &[u64]| {
            idx.insert(
                name.to_string(),
                GgufTensorMeta {
                    name: name.to_string(),
                    dims: dims.to_vec(),
                    ggml_type: 0,
                    rel_offset: 0,
                    shard_idx: 0,
                },
            );
        };
        add("token_embd.weight", &[8, 32]);
        add("output_norm.weight", &[8]);
        add("output.weight", &[8, 32]);
        for l in 0..2 {
            add(&format!("blk.{l}.attn_norm.weight"), &[8]);
            add(&format!("blk.{l}.post_attention_norm.weight"), &[8]);
            add(&format!("blk.{l}.attn_q.weight"), &[8, 8]);
            add(&format!("blk.{l}.attn_k.weight"), &[8, 4]);
            add(&format!("blk.{l}.attn_v.weight"), &[8, 4]);
            add(&format!("blk.{l}.attn_q_norm.weight"), &[4]);
            add(&format!("blk.{l}.attn_k_norm.weight"), &[4]);
            add(&format!("blk.{l}.attn_gate.weight"), &[8, 8]);
            add(&format!("blk.{l}.attn_output.weight"), &[8, 8]);
            add(&format!("blk.{l}.ffn_norm.weight"), &[8]);
            add(&format!("blk.{l}.post_ffw_norm.weight"), &[8]);
            add(&format!("blk.{l}.ffn_gate.weight"), &[8, 16]);
            add(&format!("blk.{l}.ffn_up.weight"), &[8, 16]);
            add(&format!("blk.{l}.ffn_down.weight"), &[16, 8]);
        }
        let raw_kv = FxHashMap::default();
        let contract = ContractValidator::validate(ContractValidationInput {
            meta: &meta,
            raw_kv: &raw_kv,
            tensor_index: &idx,
            eog_tokens: &[1],
            backend_quant_caps: QuantCapabilityMask::from_formats(QuantFormat::ALL),
        })
        .expect("muse-glimmer contract");

        let mut bank = InMemoryF32Weights::default();
        for (i, t) in contract.tensors.iter().enumerate() {
            let elems: usize = t.dims.iter().product::<u64>() as usize;
            let data = if t.dims.len() == 1 {
                vec![1.0_f32; elems]
            } else {
                det_data(100 + i as u64, elems, 0.2)
            };
            bank.data.push(data);
            bank.dims.push(t.dims.iter().map(|&d| d as usize).collect());
        }

        let mut state = CpuTypedState::new(&contract, 32);
        let mut scratch = CpuTypedScratch::new(&contract, 32);
        let fp = scratch.fingerprint();
        let mut logits = vec![0.0_f32; contract.vocab_size];
        let mut rec = RecordingParityTapSink::all();

        for pos in 0..4 {
            forward_token_typed(
                &contract,
                &bank,
                &mut state,
                &mut scratch,
                (pos as u32) + 1,
                pos,
                &mut logits,
                Some(&mut rec),
            )
            .expect("muse-glimmer forward");
            assert!(logits.iter().all(|v| v.is_finite() && v.abs() <= 30.0));
        }
        assert_eq!(scratch.fingerprint(), fp);
        assert!(rec.find(ParityStage::T1Embedding, None, "embd").is_some());
        assert!(rec.find(ParityStage::T6Logits, None, "result_output").is_some());
    }

    #[test]
    fn deepseek41_lagged_mhc_engram_ratio2_indexer_typed_runtime_is_zero_alloc() {
        let meta = GgufModelMeta {
            architecture: "deepseek41".into(),
            name: None,
            file_type: None,
            block_count: 2,
            embedding_length: 8,
            context_length: 64,
            head_count: 2,
            head_count_kv: 1,
            key_length: 16,
            value_length: 16,
            key_length_mla: 0,
            value_length_mla: 0,
            feed_forward_length: 16,
            rope_dim: 4,
            expert_count: 4,
            expert_used_count: 2,
            expert_ffn_length: 8,
            shared_ffn_length: 8,
            expert_shared_count: 1,
            leading_dense_block_count: 0,
            nextn_predict_layers: 0,
            full_attention_interval: 0,
            ssm_inner_size: 0,
            ssm_state_size: 0,
            ssm_conv_kernel: 0,
            ssm_group_count: 0,
            hyper_connection_count: 4,
            kv_lora_rank: 0,
            q_lora_rank: 6,
            rope_scaling_type: None,
            rope_scaling_factor: 1.0,
            rope_scaling_orig_ctx: 0,
            rope_scaling_yarn_beta_fast: 32.0,
            rope_scaling_yarn_beta_slow: 1.0,
            rope_scaling_yarn_ext_factor: -1.0,
            rope_scaling_yarn_attn_factor: 1.0,
            rope_scaling_yarn_log_multiplier: 0.0,
            expert_gating_func: 4,
            expert_weights_scale: 1.5,
            expert_weights_norm: Some(true),
            expert_group_count: 1,
            expert_group_used_count: 1,
            sliding_window: 2,
            attention_scale: 0.0,
            logit_scale: 0.0,
            attn_logit_softcap: 0.0,
            final_logit_softcap: 0.0,
            eot_token_id: None,
            add_bos_token: None,
            add_space_prefix: None,
            split_no: 0,
            split_count: 1,
        };
        let mut raw_kv = FxHashMap::default();
        use oflo_gguf::GgufValue;
        raw_kv.insert("deepseek41.attention.output_group_count".into(), GgufValue::Uint32(2));
        raw_kv.insert("deepseek41.attention.output_lora_rank".into(), GgufValue::Uint32(4));
        raw_kv.insert("deepseek41.attention.indexer.head_count".into(), GgufValue::Uint32(2));
        raw_kv.insert("deepseek41.attention.indexer.key_length".into(), GgufValue::Uint32(8));
        raw_kv.insert("deepseek41.attention.indexer.top_k".into(), GgufValue::Uint32(4));
        raw_kv.insert(
            "deepseek41.attention.compress_ratios".into(),
            GgufValue::Array(vec![GgufValue::Uint32(2), GgufValue::Uint32(2)]),
        );
        raw_kv.insert(
            "deepseek41.attention.kv_source_layers".into(),
            GgufValue::Array(vec![GgufValue::Uint32(0)]),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer_source_layers".into(),
            GgufValue::Array(vec![GgufValue::Uint32(0)]),
        );
        raw_kv.insert("deepseek41.swiglu_clamp_exp".into(), GgufValue::Float32(10.0));
        // Engram on layer 1
        raw_kv.insert(
            "deepseek41.ple.layers".into(),
            GgufValue::Array(vec![GgufValue::Uint32(1)]),
        );
        raw_kv.insert("deepseek41.ple.ngram_size".into(), GgufValue::Uint32(2));
        raw_kv.insert("deepseek41.ple.heads_per_ngram".into(), GgufValue::Uint32(2));
        raw_kv.insert("deepseek41.embedding_length_per_layer".into(), GgufValue::Uint32(4));
        raw_kv.insert("deepseek41.engram.pad_token_id".into(), GgufValue::Uint32(0));
        raw_kv.insert(
            "deepseek41.engram.token_map".into(),
            GgufValue::Array((0..16).map(GgufValue::Int64).collect()),
        );
        raw_kv.insert(
            "deepseek41.ple.layer_multipliers".into(),
            GgufValue::Array(vec![GgufValue::Uint64(3), GgufValue::Uint64(5)]),
        );
        raw_kv.insert(
            "deepseek41.ple.head_offsets".into(),
            GgufValue::Array(vec![GgufValue::Uint64(0), GgufValue::Uint64(7)]),
        );
        raw_kv.insert(
            "deepseek41.ple.head_vocab_sizes".into(),
            GgufValue::Array(vec![GgufValue::Uint64(7), GgufValue::Uint64(7)]),
        );

        let mut idx = HashMap::new();
        let mut add = |name: &str, dims: &[u64]| {
            idx.insert(
                name.to_string(),
                GgufTensorMeta {
                    name: name.to_string(),
                    dims: dims.to_vec(),
                    ggml_type: 0,
                    rel_offset: 0,
                    shard_idx: 0,
                },
            );
        };
        add("token_embd.weight", &[8, 16]);
        add("output_norm.weight", &[8]);
        add("output.weight", &[8, 16]);
        add("per_layer_token_embd.weight", &[4, 16]);
        for l in 0..2 {
            add(&format!("blk.{l}.attn_norm.weight"), &[8]);
            add(&format!("blk.{l}.attn_sinks.weight"), &[2]);
            add(&format!("blk.{l}.attn_q_a.weight"), &[8, 6]);
            add(&format!("blk.{l}.attn_q_a_norm.weight"), &[6]);
            add(&format!("blk.{l}.attn_q_b.weight"), &[6, 32]);
            add(&format!("blk.{l}.attn_kv.weight"), &[8, 16]);
            add(&format!("blk.{l}.attn_kv_norm.weight"), &[16]);
            add(&format!("blk.{l}.attn_out_a.weight"), &[16, 4, 2]);
            add(&format!("blk.{l}.attn_out_b.weight"), &[8, 8]);
            add(&format!("blk.{l}.hc_attn_fn.weight"), &[32, 24]);
            add(&format!("blk.{l}.hc_attn_scale.weight"), &[3]);
            add(&format!("blk.{l}.hc_attn_base.weight"), &[24]);
            add(&format!("blk.{l}.hc_ffn_fn.weight"), &[32, 24]);
            add(&format!("blk.{l}.hc_ffn_scale.weight"), &[3]);
            add(&format!("blk.{l}.hc_ffn_base.weight"), &[24]);
            add(&format!("blk.{l}.ffn_norm.weight"), &[8]);
            add(&format!("blk.{l}.ffn_gate_inp.weight"), &[8, 4]);
            add(&format!("blk.{l}.exp_probs_b.bias"), &[4]);
            add(&format!("blk.{l}.ffn_gate_exps.weight"), &[8, 8, 4]);
            add(&format!("blk.{l}.ffn_up_exps.weight"), &[8, 8, 4]);
            add(&format!("blk.{l}.ffn_down_exps.weight"), &[8, 8, 4]);
            add(&format!("blk.{l}.ffn_gate_shexp.weight"), &[8, 8]);
            add(&format!("blk.{l}.ffn_up_shexp.weight"), &[8, 8]);
            add(&format!("blk.{l}.ffn_down_shexp.weight"), &[8, 8]);
        }
        // Layer 0 is kv & topk source
        add("blk.0.attn_compressor_kv.weight", &[8, 16]);
        add("blk.0.attn_compressor_gate.weight", &[8, 16]);
        add("blk.0.attn_compressor_norm.weight", &[16]);
        add("blk.0.indexer.attn_k.weight", &[16, 8]);
        add("blk.0.indexer.k_norm.weight", &[8]);
        add("blk.0.indexer.attn_q_b.weight", &[6, 16]);
        add("blk.0.indexer.proj.weight", &[8, 2]);
        // Layer 1 has Engram
        add("blk.1.engram_kv.weight", &[8, 40]);
        add("blk.1.engram_gate.weight", &[8, 4]);

        let contract = ContractValidator::validate(ContractValidationInput {
            meta: &meta,
            raw_kv: &raw_kv,
            tensor_index: &idx,
            eog_tokens: &[1],
            backend_quant_caps: QuantCapabilityMask::from_formats(QuantFormat::ALL),
        })
        .expect("deepseek41 contract");

        let mut bank = InMemoryF32Weights::default();
        for (i, t) in contract.tensors.iter().enumerate() {
            let elems: usize = t.dims.iter().product::<u64>() as usize;
            let data = if t.dims.len() == 1 && !t.name.contains("bias") && !t.name.contains("base")
            {
                vec![0.5_f32; elems]
            } else {
                det_data(500 + i as u64, elems, 0.15)
            };
            bank.data.push(data);
            bank.dims.push(t.dims.iter().map(|&d| d as usize).collect());
        }

        let mut state = CpuTypedState::new(&contract, 16);
        let mut scratch = CpuTypedScratch::new(&contract, 16);
        let fp = scratch.fingerprint();
        let mut logits = vec![0.0_f32; contract.vocab_size];

        // Run 6 positions so ratio-2 compressor flushes 3 compressed blocks and indexer activates!
        for pos in 0..6 {
            forward_token_typed(
                &contract,
                &bank,
                &mut state,
                &mut scratch,
                (pos as u32) + 1,
                pos,
                &mut logits,
                None,
            )
            .expect("dsv41 forward");
            assert!(logits.iter().all(|v| v.is_finite()));
        }
        assert_eq!(scratch.fingerprint(), fp);
        if let LayerKvState::DeepSeek41(ref kv0) = state.layers[0] {
            assert_eq!(kv0.comp_len, 3);
            assert!(!kv0.last_topk.is_empty());
        } else {
            panic!("expected DeepSeek41 cache");
        }
    }

    #[test]
    fn deepseek41_batched_prefill_matches_serial_decode_across_pos_ge_128_and_odd_rollback() {
        use oflo_gguf::GgufValue;

        // 3-layer DeepSeek-V4.1 model with SWA=128, compress_ratio=2:
        // - Layer 0: kv_source=0, topk_source=0, cand_source=0
        // - Layer 1: consumer of Layer 0's kv_source & topk_source (exercises Bug #1 batch_topk)
        // - Layer 2: topk_source=2 with uses_cand_blocks=true (exercises Bug #1 batch_cand_blocks)
        let meta = GgufModelMeta {
            architecture: "deepseek41".into(),
            block_count: 3,
            embedding_length: 8,
            context_length: 256,
            head_count: 2,
            head_count_kv: 1,
            key_length: 16,
            value_length: 16,
            feed_forward_length: 16,
            rope_dim: 4,
            expert_count: 4,
            expert_used_count: 2,
            expert_ffn_length: 8,
            shared_ffn_length: 8,
            expert_shared_count: 1,
            hyper_connection_count: 4,
            q_lora_rank: 6,
            expert_gating_func: 4,
            expert_weights_scale: 1.5,
            expert_weights_norm: Some(true),
            expert_group_count: 1,
            expert_group_used_count: 1,
            sliding_window: 128,
            ..GgufModelMeta::default()
        };

        let mut raw_kv = FxHashMap::default();
        raw_kv.insert(
            "deepseek41.attention.output_group_count".into(),
            GgufValue::Uint32(2),
        );
        raw_kv.insert(
            "deepseek41.attention.output_lora_rank".into(),
            GgufValue::Uint32(4),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.head_count".into(),
            GgufValue::Uint32(2),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.key_length".into(),
            GgufValue::Uint32(8),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.top_k".into(),
            GgufValue::Uint32(4),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.candidate_source_layer".into(),
            GgufValue::Int32(0),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.candidate_block_size".into(),
            GgufValue::Uint32(2),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.candidate_top_k_blocks".into(),
            GgufValue::Uint32(2),
        );
        raw_kv.insert(
            "deepseek41.attention.compress_ratios".into(),
            GgufValue::Array(vec![
                GgufValue::Uint32(2),
                GgufValue::Uint32(2),
                GgufValue::Uint32(2),
            ]),
        );
        raw_kv.insert(
            "deepseek41.attention.kv_source_layers".into(),
            GgufValue::Array(vec![GgufValue::Uint32(0)]),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.source_layers".into(),
            GgufValue::Array(vec![GgufValue::Uint32(0), GgufValue::Uint32(2)]),
        );
        raw_kv.insert(
            "deepseek41.swiglu_clamp_exp".into(),
            GgufValue::Float32(10.0),
        );

        let mut idx = HashMap::new();
        let mut add = |name: &str, dims: &[u64]| {
            idx.insert(
                name.to_string(),
                GgufTensorMeta {
                    name: name.to_string(),
                    dims: dims.to_vec(),
                    ggml_type: 0,
                    rel_offset: 0,
                    shard_idx: 0,
                },
            );
        };
        add("token_embd.weight", &[8, 32]);
        add("output_norm.weight", &[8]);
        add("output.weight", &[8, 32]);
        for l in 0..3 {
            add(&format!("blk.{l}.attn_norm.weight"), &[8]);
            add(&format!("blk.{l}.attn_sinks.weight"), &[2]);
            add(&format!("blk.{l}.attn_q_a.weight"), &[8, 6]);
            add(&format!("blk.{l}.attn_q_a_norm.weight"), &[6]);
            add(&format!("blk.{l}.attn_q_b.weight"), &[6, 32]);
            add(&format!("blk.{l}.attn_kv.weight"), &[8, 16]);
            add(&format!("blk.{l}.attn_kv_a_norm.weight"), &[16]);
            add(&format!("blk.{l}.attn_output_a.weight"), &[16, 4, 2]);
            add(&format!("blk.{l}.attn_output_b.weight"), &[8, 8]);
            add(&format!("blk.{l}.hc_attn_fn.weight"), &[32, 24]);
            add(&format!("blk.{l}.hc_attn_scale.weight"), &[3]);
            add(&format!("blk.{l}.hc_attn_base.weight"), &[24]);
            add(&format!("blk.{l}.hc_ffn_fn.weight"), &[32, 24]);
            add(&format!("blk.{l}.hc_ffn_scale.weight"), &[3]);
            add(&format!("blk.{l}.hc_ffn_base.weight"), &[24]);
            add(&format!("blk.{l}.ffn_norm.weight"), &[8]);
            add(&format!("blk.{l}.ffn_gate_inp.weight"), &[8, 4]);
            add(&format!("blk.{l}.exp_probs_b.bias"), &[4]);
            add(&format!("blk.{l}.ffn_gate_exps.weight"), &[8, 8, 4]);
            add(&format!("blk.{l}.ffn_up_exps.weight"), &[8, 8, 4]);
            add(&format!("blk.{l}.ffn_down_exps.weight"), &[8, 8, 4]);
            add(&format!("blk.{l}.ffn_gate_shexp.weight"), &[8, 8]);
            add(&format!("blk.{l}.ffn_up_shexp.weight"), &[8, 8]);
            add(&format!("blk.{l}.ffn_down_shexp.weight"), &[8, 8]);
        }
        // Layer 0: kv_source + topk_source + cand_source
        add("blk.0.attn_compressor_kv.weight", &[8, 16]);
        add("blk.0.attn_compressor_gate.weight", &[8, 16]);
        add("blk.0.attn_compressor_norm.weight", &[16]);
        add("blk.0.indexer.attn_k.weight", &[16, 8]);
        add("blk.0.indexer.k_norm.weight", &[8]);
        add("blk.0.indexer.attn_q_b.weight", &[6, 16]);
        add("blk.0.indexer.proj.weight", &[8, 2]);
        // Layer 2: secondary topk_source consuming Layer 0 cand_blocks
        add("blk.2.indexer.attn_q_b.weight", &[6, 16]);
        add("blk.2.indexer.proj.weight", &[8, 2]);

        let contract = ContractValidator::validate(ContractValidationInput {
            meta: &meta,
            raw_kv: &raw_kv,
            tensor_index: &idx,
            eog_tokens: &[1],
            backend_quant_caps: QuantCapabilityMask::from_formats(QuantFormat::ALL),
        })
        .expect("3-layer deepseek41 contract");

        let mut bank = InMemoryF32Weights::default();
        for (i, t) in contract.tensors.iter().enumerate() {
            let elems: usize = t.dims.iter().product::<u64>() as usize;
            let data = if t.dims.len() == 1 && !t.name.contains("bias") && !t.name.contains("base")
            {
                vec![0.5_f32; elems]
            } else {
                det_data(900 + i as u64, elems, 0.15)
            };
            bank.data.push(data);
            bank.dims.push(t.dims.iter().map(|&d| d as usize).collect());
        }

        let seq_len = 140usize;
        let tokens: Vec<u32> = (0..seq_len).map(|i| ((i * 7 + 3) % 31 + 1) as u32).collect();

        // Path A: Serial token-by-token decode across pos = 0..140 (crossing SWA=128!)
        let mut state_serial = CpuTypedState::new(&contract, 160);
        let mut scratch_serial = CpuTypedScratch::new(&contract, 160);
        let mut serial_logits_by_pos: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        for (pos, &tok) in tokens.iter().enumerate() {
            let mut logits = vec![0.0_f32; contract.vocab_size];
            forward_token_typed(
                &contract,
                &bank,
                &mut state_serial,
                &mut scratch_serial,
                tok,
                pos,
                &mut logits,
                None,
            )
            .expect("serial forward");
            // Exact llama.cpp (`llama-kv-cache-dsv4.cpp:521`) & DeepSeek-V4.1 reference
            // (`inference/model.py:565`) visibility invariant: `n_visible = (pos + 1) / ratio`.
            // With `ratio = 2`, pos=0 has 0 completed compressed rows, pos=1 exposes row 0 ([0,1]),
            // pos=3 exposes rows [0, 1], and pos=129 selects `top_k = 4` rows out of 65 visible.
            if pos == 0 {
                if let LayerKvState::DeepSeek41(ref kv0) = state_serial.layers[0] {
                    assert!(
                        kv0.last_topk.is_empty(),
                        "pos=0 (ratio=2) has no completed compressed row yet"
                    );
                }
            } else if pos == 1 {
                if let LayerKvState::DeepSeek41(ref kv0) = state_serial.layers[0] {
                    assert_eq!(
                        kv0.last_topk,
                        vec![0],
                        "pos=1 (ratio=2) must immediately attend to completed compressed row 0"
                    );
                }
            } else if pos == 3 {
                if let LayerKvState::DeepSeek41(ref kv0) = state_serial.layers[0] {
                    assert_eq!(
                        kv0.last_topk,
                        vec![0, 1],
                        "pos=3 (ratio=2) must attend to completed compressed rows [0, 1]"
                    );
                }
            } else if pos == 129 {
                if let LayerKvState::DeepSeek41(ref kv0) = state_serial.layers[0] {
                    assert_eq!(
                        kv0.last_topk.len(),
                        4,
                        "pos=129 (ratio=2) must select top_k=4 rows out of 65 visible compressed rows"
                    );
                }
            }
            serial_logits_by_pos.push(logits);
        }

        // Path B: Batched prefill in two chunks ([0..126], [126..140] crossing pos=128)
        let mut state_batch = CpuTypedState::new(&contract, 160);
        let mut scratch_batch = CpuTypedScratch::new(&contract, 160);
        let mut hidden_chunk1 = vec![0.0_f32; 126 * contract.d_emb];
        forward_dsv41_trunk_batch(
            &contract,
            &bank,
            &mut state_batch,
            &mut scratch_batch,
            &tokens[..126],
            0,
            &mut hidden_chunk1,
        )
        .expect("batch chunk 1");

        let mut hidden_chunk2 = vec![0.0_f32; 14 * contract.d_emb];
        forward_dsv41_trunk_batch(
            &contract,
            &bank,
            &mut state_batch,
            &mut scratch_batch,
            &tokens[126..140],
            126,
            &mut hidden_chunk2,
        )
        .expect("batch chunk 2");

        // Compare logits for EVERY token across pos = 126..140 (including consumer layers 1 & 2!)
        for ti in 0..14 {
            let pos = 126 + ti;
            let mut batch_logits = vec![0.0_f32; contract.vocab_size];
            let h = &hidden_chunk2[ti * contract.d_emb..(ti + 1) * contract.d_emb];
            weights_lm_head_single(&contract, &bank, &mut scratch_batch, h, &mut batch_logits);
            let max_diff = batch_logits
                .iter()
                .zip(serial_logits_by_pos[pos].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "batched vs serial parity drift at pos={pos}: max_diff={max_diff}"
            );
        }

        // Verify final token state matches serial state exactly
        if let (LayerKvState::DeepSeek41(ref s0), LayerKvState::DeepSeek41(ref b0)) =
            (&state_serial.layers[0], &state_batch.layers[0])
        {
            assert_eq!(s0.comp_len, b0.comp_len);
            assert_eq!(s0.comp_pos, b0.comp_pos);
            assert_eq!(s0.last_topk, b0.last_topk);
            assert_eq!(s0.last_cand_blocks, b0.last_cand_blocks);
        } else {
            panic!("expected DeepSeek41 caches");
        }

        // Bug #2 regression: Speculative overshoot (pos 140, 141, 142 -> raw_len=143) followed by
        // odd-position rollback to new_raw_len=139 (139 % 2 == 1) must match a clean serial run!
        let extra_draft = [5u32, 9, 13];
        let mut tmp_logits = vec![0.0_f32; contract.vocab_size];
        for (k, &dtok) in extra_draft.iter().enumerate() {
            forward_token_typed(
                &contract,
                &bank,
                &mut state_batch,
                &mut scratch_batch,
                dtok,
                140 + k,
                &mut tmp_logits,
                None,
            )
            .expect("draft overshoot");
        }
        state_batch
            .try_rollback(&contract, 139)
            .expect("odd rollback to 139 within ring depth must succeed");
        if let LayerKvState::DeepSeek41(ref kv0) = state_batch.layers[0] {
            assert_eq!(kv0.raw_len, 139);
            assert_eq!(kv0.comp_len, 69);
            assert_eq!(kv0.pending_first_pos, 138);
            assert_eq!(kv0.pending_count, 1);
        }

        // Decode continuation [pos=139, 140, 141] from rolled-back state vs clean reference state
        let cont_tokens = [tokens[139], 11u32, 17u32];
        let mut ref_state = CpuTypedState::new(&contract, 160);
        let mut ref_scratch = CpuTypedScratch::new(&contract, 160);
        let mut ref_logits = vec![0.0_f32; contract.vocab_size];
        for (pos, &tok) in tokens[..139].iter().enumerate() {
            forward_token_typed(
                &contract,
                &bank,
                &mut ref_state,
                &mut ref_scratch,
                tok,
                pos,
                &mut ref_logits,
                None,
            )
            .expect("ref prefix");
        }

        for (step, &tok) in cont_tokens.iter().enumerate() {
            let pos = 139 + step;
            let mut rb_logits = vec![0.0_f32; contract.vocab_size];
            forward_token_typed(
                &contract,
                &bank,
                &mut state_batch,
                &mut scratch_batch,
                tok,
                pos,
                &mut rb_logits,
                None,
            )
            .expect("post-rollback decode");
            forward_token_typed(
                &contract,
                &bank,
                &mut ref_state,
                &mut ref_scratch,
                tok,
                pos,
                &mut ref_logits,
                None,
            )
            .expect("ref decode");

            let diff = rb_logits
                .iter()
                .zip(ref_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                diff < 1e-5,
                "post odd-rollback logits drifted at pos={pos}: max_diff={diff}"
            );
        }

        // Atomic rollback regression: deep odd rollback (pos=25, far beyond ring depth from 142)
        // must fail WITHOUT corrupting/wiping any layer so an immediate retry at even boundary 24
        // preserves exact compressed KV and matches a clean reference prefill bit-for-bit!
        assert!(
            state_batch.try_rollback(&contract, 25).is_err(),
            "deep odd rollback to 25 beyond ring depth must return Err"
        );
        state_batch
            .try_rollback(&contract, 24)
            .expect("aligned even retry to 24 after rejected deep odd rollback must succeed");
        if let LayerKvState::DeepSeek41(ref kv0) = state_batch.layers[0] {
            assert_eq!(kv0.raw_len, 24);
            assert_eq!(kv0.comp_len, 12);
            assert_eq!(kv0.pending_count, 0);
        }
        let mut ref24_state = CpuTypedState::new(&contract, 160);
        let mut ref24_scratch = CpuTypedScratch::new(&contract, 160);
        let mut ref24_logits = vec![0.0_f32; contract.vocab_size];
        for (pos, &tok) in tokens[..24].iter().enumerate() {
            forward_token_typed(
                &contract,
                &bank,
                &mut ref24_state,
                &mut ref24_scratch,
                tok,
                pos,
                &mut ref24_logits,
                None,
            )
            .expect("ref24 prefix");
        }
        let mut retry_logits = vec![0.0_f32; contract.vocab_size];
        forward_token_typed(
            &contract,
            &bank,
            &mut state_batch,
            &mut scratch_batch,
            tokens[24],
            24,
            &mut retry_logits,
            None,
        )
        .expect("post even-retry decode");
        forward_token_typed(
            &contract,
            &bank,
            &mut ref24_state,
            &mut ref24_scratch,
            tokens[24],
            24,
            &mut ref24_logits,
            None,
        )
        .expect("ref24 decode");
        let retry_diff = retry_logits
            .iter()
            .zip(ref24_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            retry_diff < 1e-5,
            "even retry after rejected deep odd rollback drifted: max_diff={retry_diff}"
        );
    }

    fn weights_lm_head_single(
        contract: &ValidatedModelContract,
        bank: &InMemoryF32Weights,
        scratch: &mut CpuTypedScratch,
        hidden: &[f32],
        logits_out: &mut [f32],
    ) {
        let d_emb = contract.d_emb;
        apply_norm_kind_f32(
            hidden,
            contract.output_norm,
            contract.output_norm_kind,
            bank,
            &mut scratch.norm_w[..d_emb],
            &mut scratch.bias_tmp[..d_emb],
            &mut scratch.normed[..d_emb],
        )
        .expect("output norm");
        bank.matvec_2d(contract.lm_head, &scratch.normed[..d_emb], logits_out)
            .expect("lm head");
        logit_scale_softcap_f32(logits_out, contract.logit_scale, contract.final_logit_softcap);
    }

    #[test]
    fn deepseek41_ratio1_compressed_kv_visible_from_pos0_and_matches_batched_prefill() {
        use oflo_gguf::GgufValue;

        // 2-layer DeepSeek-V4.1 model matching layers 20..39 of DeepSeek-V4.1-Flash-1214
        // (`compress_ratio = 1`, no `attn_compressor_gate`, kv_source=0, topk_source=0).
        let meta = GgufModelMeta {
            architecture: "deepseek41".into(),
            block_count: 2,
            embedding_length: 8,
            context_length: 64,
            head_count: 2,
            head_count_kv: 1,
            key_length: 16,
            value_length: 16,
            feed_forward_length: 16,
            rope_dim: 4,
            expert_count: 4,
            expert_used_count: 2,
            expert_ffn_length: 8,
            shared_ffn_length: 8,
            expert_shared_count: 1,
            hyper_connection_count: 4,
            q_lora_rank: 6,
            expert_gating_func: 4,
            expert_weights_scale: 1.5,
            expert_weights_norm: Some(true),
            expert_group_count: 1,
            expert_group_used_count: 1,
            sliding_window: 128,
            ..GgufModelMeta::default()
        };

        let mut raw_kv = FxHashMap::default();
        raw_kv.insert(
            "deepseek41.attention.output_group_count".into(),
            GgufValue::Uint32(2),
        );
        raw_kv.insert(
            "deepseek41.attention.output_lora_rank".into(),
            GgufValue::Uint32(4),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.head_count".into(),
            GgufValue::Uint32(2),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.key_length".into(),
            GgufValue::Uint32(8),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.top_k".into(),
            GgufValue::Uint32(4),
        );
        raw_kv.insert(
            "deepseek41.attention.compress_ratios".into(),
            GgufValue::Array(vec![GgufValue::Uint32(1), GgufValue::Uint32(1)]),
        );
        raw_kv.insert(
            "deepseek41.attention.kv_source_layers".into(),
            GgufValue::Array(vec![GgufValue::Uint32(0)]),
        );
        raw_kv.insert(
            "deepseek41.attention.indexer.source_layers".into(),
            GgufValue::Array(vec![GgufValue::Uint32(0)]),
        );
        raw_kv.insert(
            "deepseek41.swiglu_clamp_exp".into(),
            GgufValue::Float32(10.0),
        );

        let mut idx = HashMap::new();
        let mut add = |name: &str, dims: &[u64]| {
            idx.insert(
                name.to_string(),
                GgufTensorMeta {
                    name: name.to_string(),
                    dims: dims.to_vec(),
                    ggml_type: 0,
                    rel_offset: 0,
                    shard_idx: 0,
                },
            );
        };
        add("token_embd.weight", &[8, 32]);
        add("output_norm.weight", &[8]);
        add("output.weight", &[8, 32]);
        for l in 0..2 {
            add(&format!("blk.{l}.attn_norm.weight"), &[8]);
            add(&format!("blk.{l}.attn_sinks.weight"), &[2]);
            add(&format!("blk.{l}.attn_q_a.weight"), &[8, 6]);
            add(&format!("blk.{l}.attn_q_a_norm.weight"), &[6]);
            add(&format!("blk.{l}.attn_q_b.weight"), &[6, 32]);
            add(&format!("blk.{l}.attn_kv.weight"), &[8, 16]);
            add(&format!("blk.{l}.attn_kv_a_norm.weight"), &[16]);
            add(&format!("blk.{l}.attn_output_a.weight"), &[16, 4, 2]);
            add(&format!("blk.{l}.attn_output_b.weight"), &[8, 8]);
            add(&format!("blk.{l}.hc_attn_fn.weight"), &[32, 24]);
            add(&format!("blk.{l}.hc_attn_scale.weight"), &[3]);
            add(&format!("blk.{l}.hc_attn_base.weight"), &[24]);
            add(&format!("blk.{l}.hc_ffn_fn.weight"), &[32, 24]);
            add(&format!("blk.{l}.hc_ffn_scale.weight"), &[3]);
            add(&format!("blk.{l}.hc_ffn_base.weight"), &[24]);
            add(&format!("blk.{l}.ffn_norm.weight"), &[8]);
            add(&format!("blk.{l}.ffn_gate_inp.weight"), &[8, 4]);
            add(&format!("blk.{l}.exp_probs_b.bias"), &[4]);
            add(&format!("blk.{l}.ffn_gate_exps.weight"), &[8, 8, 4]);
            add(&format!("blk.{l}.ffn_up_exps.weight"), &[8, 8, 4]);
            add(&format!("blk.{l}.ffn_down_exps.weight"), &[8, 8, 4]);
            add(&format!("blk.{l}.ffn_gate_shexp.weight"), &[8, 8]);
            add(&format!("blk.{l}.ffn_up_shexp.weight"), &[8, 8]);
            add(&format!("blk.{l}.ffn_down_shexp.weight"), &[8, 8]);
        }
        // Layer 0 (ratio = 1): NO attn_compressor_gate tensor
        add("blk.0.attn_compressor_kv.weight", &[8, 16]);
        add("blk.0.attn_compressor_norm.weight", &[16]);
        add("blk.0.indexer.attn_k.weight", &[16, 8]);
        add("blk.0.indexer.k_norm.weight", &[8]);
        add("blk.0.indexer.attn_q_b.weight", &[6, 16]);
        add("blk.0.indexer.proj.weight", &[8, 2]);

        let contract = ContractValidator::validate(ContractValidationInput {
            meta: &meta,
            raw_kv: &raw_kv,
            tensor_index: &idx,
            eog_tokens: &[1],
            backend_quant_caps: QuantCapabilityMask::from_formats(QuantFormat::ALL),
        })
        .expect("ratio=1 deepseek41 contract");

        let mut bank = InMemoryF32Weights::default();
        for (i, t) in contract.tensors.iter().enumerate() {
            let elems: usize = t.dims.iter().product::<u64>() as usize;
            let data = if t.dims.len() == 1 && !t.name.contains("bias") && !t.name.contains("base")
            {
                vec![0.5_f32; elems]
            } else {
                det_data(1200 + i as u64, elems, 0.15)
            };
            bank.data.push(data);
            bank.dims.push(t.dims.iter().map(|&d| d as usize).collect());
        }

        let tokens = [3u32, 7, 11, 15, 19, 23];
        let mut state_serial = CpuTypedState::new(&contract, 16);
        let mut scratch_serial = CpuTypedScratch::new(&contract, 16);
        let mut serial_logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let mut logits = vec![0.0_f32; contract.vocab_size];
            forward_token_typed(
                &contract,
                &bank,
                &mut state_serial,
                &mut scratch_serial,
                tok,
                pos,
                &mut logits,
                None,
            )
            .expect("ratio=1 serial forward");
            if let LayerKvState::DeepSeek41(ref kv0) = state_serial.layers[0] {
                assert_eq!(kv0.comp_len, pos + 1);
                assert_eq!(
                    kv0.last_topk.len(),
                    (pos + 1).min(4),
                    "ratio=1 layer must attend to compressed KV immediately at pos={pos}"
                );
            }
            serial_logits.push(logits);
        }

        let mut state_batch = CpuTypedState::new(&contract, 16);
        let mut scratch_batch = CpuTypedScratch::new(&contract, 16);
        let mut hidden_batch = vec![0.0_f32; tokens.len() * contract.d_emb];
        forward_dsv41_trunk_batch(
            &contract,
            &bank,
            &mut state_batch,
            &mut scratch_batch,
            &tokens,
            0,
            &mut hidden_batch,
        )
        .expect("ratio=1 batch prefill");

        for (pos, expected) in serial_logits.iter().enumerate() {
            let mut got = vec![0.0_f32; contract.vocab_size];
            let h = &hidden_batch[pos * contract.d_emb..(pos + 1) * contract.d_emb];
            weights_lm_head_single(&contract, &bank, &mut scratch_batch, h, &mut got);
            let max_diff = got
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "ratio=1 batched vs serial drift at pos={pos}: max_diff={max_diff}"
            );
        }
    }
}
