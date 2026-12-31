//! Parse-don't-validate model contract (`ValidatedModelContract`, `ContractValidator`,
//! `TensorId(u32)`, shape reconciliation, `QuantCapabilityMask` gating, and `contract_digest`).
//!
//! Guarantees that once a model passes [`ContractValidator::validate`]:
//! - Every required tensor is bound to a non-optional O(1) [`TensorId`] (eliminating `.ok()` /
//!   `unwrap_or(null)` silent skips in forward passes).
//! - Every bound tensor's [`QuantFormat`] is supported by the active backend's
//!   [`QuantCapabilityMask`].
//! - Missing or contradictory GGUF metadata (e.g. `kv_lora_rank == 0` on DeepSeek, 3D
//!   `attn_k_b`/`attn_v_b` orientation, unfused Mixtral per-expert tensors, Qwen3.5 split
//!   DeltaNet vs Qwen4Exp fused DeltaNet) is reconciled directly against actual GGUF tensor
//!   shapes or rejected loudly via [`ModelContractError`].
//! - A deterministic SHA-256 `contract_digest: [u8; 32]` uniquely identifies the validated
//!   execution contract across local and `oflo-rpc` cluster peers.

use crate::arch::deepseek41::DeepSeek41EngramConfig;
use crate::arch::muse_glimmer::{MUSE_GLIMMER_POST_NORM_EPS, MUSE_GLIMMER_SWA_PERIOD};
use crate::arch::{
    ModelArchKind, MoeGatingFunc, MoeRouterConfig, RopePairing, RopeScaling, RopeSpec,
};
use crate::startup::GgufTensorMeta;
use oflo_gguf::{GgufModelMeta, GgufValue};
use oflo_tensor::{QuantCapabilityMask, QuantFormat};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt;

/// O(1) validated tensor handle indexing into [`ValidatedModelContract::tensors`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorId(pub u32);

impl TensorId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Validated metadata for a single bound GGUF tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundTensor {
    pub id: TensorId,
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub quant: QuantFormat,
    pub shard_idx: usize,
    pub rel_offset: u64,
}

/// Fail-loud contract validation errors (no silent stubs or zero fallbacks).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelContractError {
    UnsupportedArchitecture(String),
    InvalidGeometry(String),
    MissingTensor {
        role: &'static str,
        expected_name: String,
    },
    ShapeMismatch {
        tensor: String,
        expected: String,
        actual: Vec<u64>,
    },
    UnsupportedQuant {
        tensor: String,
        ggml_type: u32,
        quant: Option<QuantFormat>,
    },
}

impl fmt::Display for ModelContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedArchitecture(a) => write!(f, "unsupported architecture '{a}'"),
            Self::InvalidGeometry(msg) => write!(f, "invalid model geometry: {msg}"),
            Self::MissingTensor {
                role,
                expected_name,
            } => write!(f, "missing required tensor '{expected_name}' (role: {role})"),
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' shape mismatch: expected {expected}, actual {actual:?}"
            ),
            Self::UnsupportedQuant {
                tensor,
                ggml_type,
                quant,
            } => write!(
                f,
                "tensor '{tensor}' uses unsupported quant ggml_type={ggml_type} ({quant:?}) for active backend"
            ),
        }
    }
}

impl std::error::Error for ModelContractError {}

/// RMSNorm specification for a layer or output norm.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormSpec {
    pub eps: f32,
    pub weight_offset: f32,
}

/// Per-head QK-Norm specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum QkNormSpec {
    None,
    WeightedRms {
        q_norm: TensorId,
        k_norm: TensorId,
        eps: f32,
        weight_offset: f32,
    },
    ParameterFreeL2 {
        eps: f32,
    },
}

/// DeepSeek-V2/V3 MLA query projection binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MlaQueryBinding {
    LoRa {
        q_a: TensorId,
        q_a_norm: TensorId,
        q_b: TensorId,
        q_lora_rank: usize,
    },
    Direct {
        q: TensorId,
    },
}

/// DeepSeek-V2/V3 MLA KV up-projection binding (reconciled from actual GGUF tensor shapes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MlaKvUpBinding {
    /// Modern absorbed split 3D `attn_k_b` + `attn_v_b`.
    Split3D {
        k_b: TensorId,
        v_b: TensorId,
        /// `true` when `k_b.dims[0] == qk_nope_head_dim` and `k_b.dims[1] == kv_lora_rank`
        /// (standard `llama.cpp` GGUF layout `[nope, kv_lora, n_head]`).
        k_b_cols_is_nope: bool,
        /// `true` when `v_b.dims[0] == kv_lora_rank` and `v_b.dims[1] == v_head_dim`
        /// (standard `llama.cpp` GGUF layout `[kv_lora, v_head_dim, n_head]`).
        v_b_cols_is_lora: bool,
    },
    /// Legacy unsplit 2D `attn_kv_b` (`[kv_lora_rank, n_head * (nope + v_head_dim)]`).
    JointKvB {
        kv_b: TensorId,
    },
}

/// Optional DeepSeek-V3.2 CSA2 sparse indexer binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Csa2Binding {
    pub q_proj: TensorId,
    pub k_proj: TensorId,
    pub k_norm: Option<TensorId>,
    pub weights_proj: TensorId,
    pub n_head: usize,
    pub head_dim: usize,
    pub top_k: usize,
}

/// DeepSeek-V2/V3 absorbed MLA specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlaLayerBinding {
    pub n_head: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub rope_dim: usize,
    pub v_head_dim: usize,
    pub attn_scale: f32,
    pub rope: RopeSpec,
    pub q_proj: MlaQueryBinding,
    pub kv_a_mqa: TensorId,
    pub kv_a_norm: TensorId,
    pub kv_up: MlaKvUpBinding,
    pub wo: TensorId,
    pub csa2: Option<Csa2Binding>,
}

/// DeepSeek-V4.1 layer attention + mHC + optional compressor/indexer/engram bindings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepSeek41LayerBinding {
    pub n_head: usize,
    pub head_dim: usize, // 512 (K==V)
    pub rope_dim: usize, // 64
    pub q_lora_rank: usize,
    pub o_group_count: usize,
    pub o_lora_rank: usize,
    pub swa_window: usize,
    pub compress_ratio: u32,
    pub kv_source_layer: i32,
    pub topk_source_layer: i32,
    pub is_cand_source: bool,
    pub uses_cand_blocks: bool,
    pub cand_block_size: usize,
    pub cand_topk_blocks: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub rope_fwd: RopeSpec,
    pub rope_inv: RopeSpec,
    pub rope_idx: RopeSpec,
    // Attention tensors
    pub attn_sinks: TensorId,
    pub wq_a: TensorId,
    pub attn_q_a_norm: TensorId,
    pub wq_b: TensorId,
    pub wkv: TensorId,
    pub attn_kv_norm: TensorId,
    pub wo_a: TensorId,
    pub wo_b: TensorId,
    // 4-stream mHC Sinkhorn-20 tensors
    pub hc_attn_fn: TensorId,
    pub hc_attn_scale: TensorId,
    pub hc_attn_base: TensorId,
    pub hc_ffn_fn: TensorId,
    pub hc_ffn_scale: TensorId,
    pub hc_ffn_base: TensorId,
    // Optional KV compressor + indexer K (on kv_source_layer == il)
    pub comp_wkv: Option<TensorId>,
    pub comp_wgate: Option<TensorId>,
    pub comp_norm: Option<TensorId>,
    pub indexer_attn_k: Option<TensorId>,
    pub indexer_k_norm: Option<TensorId>,
    // Optional indexer Q + weights (on topk_source_layer == il)
    pub indexer_attn_q_b: Option<TensorId>,
    pub indexer_proj: Option<TensorId>,
    // Optional Engram module (when layer has Engram)
    pub engram_module_idx: Option<usize>,
    pub engram_kv: Option<TensorId>,
    pub engram_gate: Option<TensorId>,
}

/// DeltaNet tensor layout distinguishing Qwen4Exp (fused + sigmoid) from Qwen3.5 (split + silu).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeltaNetLayout {
    Qwen4FusedSigmoid {
        qkv_gate: TensorId,
        beta_alpha: TensorId,
    },
    Qwen35SplitSilu {
        qkv: TensorId,
        gate: TensorId,
        alpha: TensorId,
        beta: TensorId,
    },
}

/// Validated Gated DeltaNet SSM layer binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaNetLayerBinding {
    pub layout: DeltaNetLayout,
    pub conv1d: Option<TensorId>,
    pub ssm_a: TensorId,
    pub ssm_dt_bias: TensorId,
    pub ssm_norm: TensorId,
    pub ssm_out: TensorId,
    pub state_size: usize,
    pub group_count: usize,
    pub time_step_rank: usize,
    pub conv_kernel: usize,
}

/// Validated GQA / MHA attention layer binding (Llama3/4, Qwen2/3/3.5, GLM-4/4.5, Mixtral, Gemma, Muse-Glimmer).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GqaLayerBinding {
    pub n_head: usize,
    pub n_kv_head: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub attn_scale: f32,
    pub attn_logit_softcap: f32,
    pub sliding_window: Option<usize>,
    pub chunk_size: Option<usize>,
    pub rope: RopeSpec,
    pub q: TensorId,
    pub k: TensorId,
    pub v: TensorId,
    pub q_bias: Option<TensorId>,
    pub k_bias: Option<TensorId>,
    pub v_bias: Option<TensorId>,
    pub qk_norm: QkNormSpec,
    /// Qwen3.5 fused `[q || q_gate]` layout inside `attn_q`.
    pub gated_q_interleaved: bool,
    /// Muse-Glimmer separate `attn_gate` projection from pre-attn hidden state.
    pub separate_attn_gate: Option<TensorId>,
    pub wo: TensorId,
    pub wo_bias: Option<TensorId>,
}

/// Per-layer mixer binding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ValidatedMixer {
    Gqa(GqaLayerBinding),
    Mla(MlaLayerBinding),
    DeepSeek41(Box<DeepSeek41LayerBinding>),
    DeltaNet(DeltaNetLayerBinding),
}

/// Dense SwiGLU projection storage layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DenseFfnBinding {
    Split {
        gate: TensorId,
        up: TensorId,
        down: TensorId,
        ffn_dim: usize,
    },
    /// Dense GLM-4 fused `ffn_up` (`[d_emb, 2 * ffn_dim]` storing `[gate || up]`).
    FusedGateUp {
        gate_up: TensorId,
        down: TensorId,
        ffn_dim: usize,
    },
}

/// Routed MoE expert weight storage layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpertStorageBinding {
    Packed3D {
        gate_exps: TensorId,
        up_exps: TensorId,
        down_exps: TensorId,
    },
    /// Unfused Mixtral per-expert tensors (`blk.{l}.ffn_{gate,up,down}.{e}.weight`).
    UnfusedPerExpert {
        gate_exps: Vec<TensorId>,
        up_exps: Vec<TensorId>,
        down_exps: Vec<TensorId>,
    },
}

/// Shared expert binding for MoE layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedExpertBinding {
    pub gate: TensorId,
    pub up: TensorId,
    pub down: TensorId,
    pub shared_dim: usize,
    pub gate_inp_sigmoid: Option<TensorId>,
}

/// Per-layer FFN binding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ValidatedFfn {
    Dense {
        binding: DenseFfnBinding,
        swiglu_clamp: f32,
    },
    Moe {
        router_w: TensorId,
        router_bias: Option<TensorId>,
        router_cfg: MoeRouterConfig,
        experts: ExpertStorageBinding,
        n_experts: usize,
        expert_dim: usize,
        swiglu_clamp_exp: f32,
        shared: Option<SharedExpertBinding>,
        swiglu_clamp_shexp: f32,
    },
}

/// Post-sublayer normalization pattern for a layer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PostNormMode {
    /// Standard Pre-Norm residual (`h = h + attn_out`, `h = h + ffn_out`).
    PreNormOnly,
    /// Sandwich post-norms applied BEFORE residual add (Muse-Glimmer `eps=1e-8`, GLM-4 dense, Gemma2/3).
    Sandwich {
        attn_post_norm: TensorId,
        ffn_post_norm: TensorId,
        eps: f32,
        weight_offset: f32,
    },
}

/// Validated execution contract for one transformer block (`blk.{layer_idx}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidatedLayerContract {
    pub layer_idx: usize,
    pub attn_norm: TensorId,
    pub attn_norm_spec: NormSpec,
    /// Pre-FFN norm (note: on GLM-4.5 MoE this binds `blk.{l}.post_attention_norm.weight`!).
    pub ffn_norm: TensorId,
    pub ffn_norm_spec: NormSpec,
    pub post_norm: PostNormMode,
    pub mixer: ValidatedMixer,
    pub ffn: ValidatedFfn,
}

/// Complete, immutable, parse-don't-validate execution contract for an entire GGUF model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidatedModelContract {
    pub arch: ModelArchKind,
    pub raw_arch_name: String,
    pub vocab_size: usize,
    pub d_emb: usize,
    pub n_layer: usize,
    pub context_length: usize,
    /// Optional embedding multiplier (`sqrt(d_emb)` for Gemma, `1.0` otherwise).
    pub embd_scale: f32,
    /// Muse-Glimmer unweighted RMSNorm on embeddings before layer 0.
    pub embd_unweighted_rms_norm: bool,
    pub rms_eps: f32,
    pub norm_weight_offset: f32,
    /// DeepSeek-V4.1 4-stream mHC parameters (`None` for non-mHC models).
    pub dsv41_hc_mult: Option<usize>,
    pub dsv41_hc_sinkhorn_iters: usize,
    pub dsv41_hc_eps: f32,
    pub dsv41_engram: Option<DeepSeek41EngramConfig>,
    pub per_layer_tok_embd: Option<TensorId>,
    // Core I/O tensor bindings
    pub tok_embd: TensorId,
    pub output_norm: TensorId,
    pub output_norm_spec: NormSpec,
    pub lm_head: TensorId,
    pub logit_scale: f32,
    pub final_logit_softcap: f32,
    pub eog_tokens: Vec<u32>,
    pub layers: Vec<ValidatedLayerContract>,
    pub tensors: Vec<BoundTensor>,
    pub contract_digest: [u8; 32],
}

impl ValidatedModelContract {
    #[inline]
    pub fn tensor(&self, id: TensorId) -> &BoundTensor {
        &self.tensors[id.index()]
    }
}

/// Input bundle for [`ContractValidator::validate`].
pub struct ContractValidationInput<'a> {
    pub meta: &'a GgufModelMeta,
    pub raw_kv: &'a FxHashMap<String, GgufValue>,
    pub tensor_index: &'a HashMap<String, GgufTensorMeta>,
    pub eog_tokens: &'a [u32],
    pub backend_quant_caps: QuantCapabilityMask,
}

/// Parse-don't-validate GGUF model contract builder & reconciler.
pub struct ContractValidator;

impl ContractValidator {
    /// Validates every required tensor, shape, quant capability, and architecture invariant,
    /// reconciling missing GGUF metadata (e.g., `kv_lora_rank == 0` and 3D `attn_k_b`/`attn_v_b`
    /// orientation) directly from tensor dimensions, and computing a deterministic SHA-256
    /// `contract_digest`.
    pub fn validate(
        input: ContractValidationInput<'_>,
    ) -> Result<ValidatedModelContract, ModelContractError> {
        let meta = input.meta;
        let arch = ModelArchKind::from_gguf_arch(&meta.architecture)
            .map_err(|_| ModelContractError::UnsupportedArchitecture(meta.architecture.clone()))?;

        let d_emb = meta.embedding_length as usize;
        let n_layer = meta.block_count as usize;
        if d_emb == 0 || n_layer == 0 {
            return Err(ModelContractError::InvalidGeometry(format!(
                "embedding_length={d_emb}, block_count={n_layer} must be > 0"
            )));
        }

        let mut binder = TensorBinder::new(input.tensor_index, input.backend_quant_caps);

        let tok_embd = binder.require("token_embd", "token_embd.weight")?;
        let tok_dims = binder.dims(tok_embd).to_vec();
        if tok_dims.len() < 2 || tok_dims[0] as usize != d_emb {
            return Err(ModelContractError::ShapeMismatch {
                tensor: "token_embd.weight".into(),
                expected: format!("[{d_emb}, vocab_size]"),
                actual: tok_dims,
            });
        }
        let vocab_size = tok_dims[1] as usize;

        let output_norm = binder.require("output_norm", "output_norm.weight")?;
        binder.expect_1d(output_norm, d_emb)?;
        let lm_head = match binder.optional("output.weight")? {
            Some(id) => id,
            None => tok_embd, // Tied embeddings
        };

        let raw_arch = meta.architecture.as_str();
        let rms_eps = kv_arch_f32(input.raw_kv, raw_arch, "attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-5);
        // Upstream llama.cpp GGUF conversion folds `+1.0` into Gemma norm weights by default;
        // only apply an additive `+1.0` offset if a GGUF explicitly signals unfolded weights.
        let norm_weight_offset = if arch == ModelArchKind::Gemma
            && kv_arch_bool(input.raw_kv, raw_arch, "norm_weight_unfolded").unwrap_or(false)
        {
            1.0
        } else {
            0.0
        };
        let embd_scale = if arch == ModelArchKind::Gemma {
            (d_emb as f32).sqrt()
        } else {
            1.0
        };
        let embd_unweighted_rms_norm = arch == ModelArchKind::MuseGlimmer;

        let rope_freq_base =
            kv_arch_f32(input.raw_kv, raw_arch, "rope.freq_base").unwrap_or(10_000.0);
        let rope_freq_base_swa =
            kv_arch_f32(input.raw_kv, raw_arch, "rope.freq_base_swa").unwrap_or(rope_freq_base);
        let context_length = (meta.context_length as usize).max(2048);

        let logit_scale = if meta.logit_scale != 0.0 {
            meta.logit_scale
        } else {
            1.0
        };
        let final_logit_softcap = meta.final_logit_softcap;

        // Parse DeepSeek-V4.1 mHC & Engram globals if applicable
        let (dsv41_hc_mult, dsv41_hc_sinkhorn_iters, dsv41_hc_eps, dsv41_engram, per_layer_tok_embd) =
            if arch == ModelArchKind::DeepSeek41 {
                let hc_mult = kv_arch_u32(input.raw_kv, raw_arch, "hyper_connection.count")
                    .or(if meta.hyper_connection_count > 0 {
                        Some(meta.hyper_connection_count)
                    } else {
                        None
                    })
                    .unwrap_or(4) as usize;
                let sinkhorn_iters = kv_arch_u32(
                    input.raw_kv,
                    raw_arch,
                    "hyper_connection.sinkhorn_iterations",
                )
                .unwrap_or(20) as usize;
                let hc_eps =
                    kv_arch_f32(input.raw_kv, raw_arch, "hyper_connection.epsilon").unwrap_or(1e-6);

                let engram_cfg = parse_dsv41_engram_config(input.raw_kv, raw_arch, n_layer)?;
                let ple_tok = if engram_cfg.is_some() {
                    Some(binder.require("per_layer_token_embd", "per_layer_token_embd.weight")?)
                } else {
                    None
                };
                (
                    Some(hc_mult),
                    sinkhorn_iters,
                    hc_eps,
                    engram_cfg,
                    ple_tok,
                )
            } else {
                (None, 0, 0.0, None, None)
            };

        let mut layers = Vec::with_capacity(n_layer);
        if arch == ModelArchKind::DeepSeek41 {
            validate_dsv41_layers(
                &mut binder,
                meta,
                input.raw_kv,
                raw_arch,
                d_emb,
                n_layer,
                rms_eps,
                rope_freq_base,
                dsv41_engram.as_ref(),
                &mut layers,
            )?;
        } else {
            for il in 0..n_layer {
                let layer = validate_non_dsv41_layer(
                    &mut binder,
                    arch,
                    meta,
                    input.raw_kv,
                    raw_arch,
                    il,
                    d_emb,
                    rms_eps,
                    norm_weight_offset,
                    rope_freq_base,
                    rope_freq_base_swa,
                )?;
                layers.push(layer);
            }
        }

        let tensors = binder.into_tensors();
        let eog_tokens = input.eog_tokens.to_vec();
        let mut contract = ValidatedModelContract {
            arch,
            raw_arch_name: meta.architecture.clone(),
            vocab_size,
            d_emb,
            n_layer,
            context_length,
            embd_scale,
            embd_unweighted_rms_norm,
            rms_eps,
            norm_weight_offset,
            dsv41_hc_mult,
            dsv41_hc_sinkhorn_iters,
            dsv41_hc_eps,
            dsv41_engram,
            per_layer_tok_embd,
            tok_embd,
            output_norm,
            output_norm_spec: NormSpec {
                eps: rms_eps,
                weight_offset: norm_weight_offset,
            },
            lm_head,
            logit_scale,
            final_logit_softcap,
            eog_tokens,
            layers,
            tensors,
            contract_digest: [0u8; 32],
        };
        contract.contract_digest = compute_contract_digest(&contract);
        Ok(contract)
    }
}

// ============================================================================
// Tensor Binder & Shape Helpers
// ============================================================================

struct TensorBinder<'a> {
    index: &'a HashMap<String, GgufTensorMeta>,
    caps: QuantCapabilityMask,
    name_to_id: HashMap<String, TensorId>,
    tensors: Vec<BoundTensor>,
}

impl<'a> TensorBinder<'a> {
    fn new(index: &'a HashMap<String, GgufTensorMeta>, caps: QuantCapabilityMask) -> Self {
        Self {
            index,
            caps,
            name_to_id: HashMap::new(),
            tensors: Vec::new(),
        }
    }

    fn bind_meta(&mut self, meta: &GgufTensorMeta) -> Result<TensorId, ModelContractError> {
        if let Some(&id) = self.name_to_id.get(&meta.name) {
            return Ok(id);
        }
        let quant = QuantFormat::from_ggml_type(meta.ggml_type).ok_or_else(|| {
            ModelContractError::UnsupportedQuant {
                tensor: meta.name.clone(),
                ggml_type: meta.ggml_type,
                quant: None,
            }
        })?;
        if !self.caps.contains(quant) {
            return Err(ModelContractError::UnsupportedQuant {
                tensor: meta.name.clone(),
                ggml_type: meta.ggml_type,
                quant: Some(quant),
            });
        }
        let id = TensorId(self.tensors.len() as u32);
        self.name_to_id.insert(meta.name.clone(), id);
        self.tensors.push(BoundTensor {
            id,
            name: meta.name.clone(),
            dims: meta.dims.clone(),
            ggml_type: meta.ggml_type,
            quant,
            shard_idx: meta.shard_idx,
            rel_offset: meta.rel_offset,
        });
        Ok(id)
    }

    fn require(&mut self, role: &'static str, name: &str) -> Result<TensorId, ModelContractError> {
        let meta = self.index.get(name).ok_or_else(|| ModelContractError::MissingTensor {
            role,
            expected_name: name.to_string(),
        })?;
        self.bind_meta(meta)
    }

    fn optional(&mut self, name: &str) -> Result<Option<TensorId>, ModelContractError> {
        match self.index.get(name) {
            Some(meta) => Ok(Some(self.bind_meta(meta)?)),
            None => Ok(None),
        }
    }

    fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn dims(&self, id: TensorId) -> &[u64] {
        &self.tensors[id.index()].dims
    }

    fn expect_1d(&self, id: TensorId, expected_len: usize) -> Result<(), ModelContractError> {
        let t = &self.tensors[id.index()];
        let total: u64 = t.dims.iter().product();
        if total as usize != expected_len {
            return Err(ModelContractError::ShapeMismatch {
                tensor: t.name.clone(),
                expected: format!("[{expected_len}]"),
                actual: t.dims.clone(),
            });
        }
        Ok(())
    }

    fn into_tensors(self) -> Vec<BoundTensor> {
        self.tensors
    }
}

// ============================================================================
// Metadata Lookup Helpers
// ============================================================================

fn kv_arch_value<'a>(
    raw_kv: &'a FxHashMap<String, GgufValue>,
    arch: &str,
    suffix: &str,
) -> Option<&'a GgufValue> {
    for pfx in oflo_gguf::header::arch_metadata_prefixes(arch) {
        if let Some(v) = raw_kv.get(&format!("{pfx}.{suffix}")) {
            return Some(v);
        }
    }
    None
}

fn kv_arch_u32(raw_kv: &FxHashMap<String, GgufValue>, arch: &str, suffix: &str) -> Option<u32> {
    kv_arch_value(raw_kv, arch, suffix).and_then(GgufValue::as_u32_or_max)
}

fn kv_arch_i32(raw_kv: &FxHashMap<String, GgufValue>, arch: &str, suffix: &str) -> Option<i32> {
    kv_arch_value(raw_kv, arch, suffix)
        .and_then(GgufValue::as_i64)
        .and_then(|v| i32::try_from(v).ok())
}

fn kv_arch_f32(raw_kv: &FxHashMap<String, GgufValue>, arch: &str, suffix: &str) -> Option<f32> {
    kv_arch_value(raw_kv, arch, suffix).and_then(GgufValue::as_f32)
}

fn kv_arch_bool(raw_kv: &FxHashMap<String, GgufValue>, arch: &str, suffix: &str) -> Option<bool> {
    kv_arch_value(raw_kv, arch, suffix).and_then(GgufValue::as_bool)
}

fn kv_arch_u32_vec(raw_kv: &FxHashMap<String, GgufValue>, arch: &str, suffix: &str) -> Vec<u32> {
    kv_arch_value(raw_kv, arch, suffix)
        .and_then(GgufValue::as_array)
        .map(|arr| arr.iter().filter_map(GgufValue::as_u32).collect())
        .unwrap_or_default()
}

fn kv_arch_u64_vec(raw_kv: &FxHashMap<String, GgufValue>, arch: &str, suffix: &str) -> Vec<u64> {
    kv_arch_value(raw_kv, arch, suffix)
        .and_then(GgufValue::as_array)
        .map(|arr| arr.iter().filter_map(GgufValue::as_u64).collect())
        .unwrap_or_default()
}

fn kv_arch_i64_vec(raw_kv: &FxHashMap<String, GgufValue>, arch: &str, suffix: &str) -> Vec<i64> {
    kv_arch_value(raw_kv, arch, suffix)
        .and_then(GgufValue::as_array)
        .map(|arr| arr.iter().filter_map(GgufValue::as_i64).collect())
        .unwrap_or_default()
}

fn kv_arch_f32_at(
    raw_kv: &FxHashMap<String, GgufValue>,
    arch: &str,
    suffix: &str,
    layer_idx: usize,
) -> Option<f32> {
    let val = kv_arch_value(raw_kv, arch, suffix)?;
    if let Some(f) = val.as_f32() {
        return Some(f);
    }
    val.as_array()
        .and_then(|arr| arr.get(layer_idx).or_else(|| arr.first()))
        .and_then(GgufValue::as_f32)
}

fn build_rope_scaling(meta: &GgufModelMeta, raw_kv: &FxHashMap<String, GgufValue>, raw_arch: &str) -> RopeScaling {
    let kind = meta
        .rope_scaling_type
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let factor = if meta.rope_scaling_factor > 0.0 {
        meta.rope_scaling_factor
    } else {
        1.0
    };
    let orig_ctx = meta.rope_scaling_orig_ctx as usize;
    match kind.as_str() {
        "linear" if factor > 1.0 => RopeScaling::Linear { factor },
        "yarn" if factor > 1.0 => {
            let ext = if meta.rope_scaling_yarn_ext_factor < 0.0 {
                1.0
            } else {
                meta.rope_scaling_yarn_ext_factor
            };
            RopeScaling::Yarn {
                factor,
                orig_ctx: if orig_ctx > 0 { orig_ctx } else { 4096 },
                beta_fast: meta.rope_scaling_yarn_beta_fast,
                beta_slow: meta.rope_scaling_yarn_beta_slow,
                ext_factor: ext,
                attn_factor: meta.rope_scaling_yarn_attn_factor,
            }
        }
        "llama3" | "ntk" if factor > 1.0 => RopeScaling::Llama3SmoothNtk {
            factor,
            orig_ctx: if orig_ctx > 0 { orig_ctx } else { 8192 },
            low_freq_factor: kv_arch_f32(raw_kv, raw_arch, "rope.scaling.low_freq_factor")
                .unwrap_or(1.0),
            high_freq_factor: kv_arch_f32(raw_kv, raw_arch, "rope.scaling.high_freq_factor")
                .unwrap_or(4.0),
        },
        _ => RopeScaling::None,
    }
}

// ============================================================================
// DeepSeek-V4.1 Contract Validation
// ============================================================================

fn parse_dsv41_engram_config(
    raw_kv: &FxHashMap<String, GgufValue>,
    raw_arch: &str,
    n_layer: usize,
) -> Result<Option<DeepSeek41EngramConfig>, ModelContractError> {
    let e_layers_u32 = kv_arch_u32_vec(raw_kv, raw_arch, "ple.layers");
    if e_layers_u32.is_empty() {
        return Ok(None);
    }
    let engram_layers: Vec<usize> = e_layers_u32.iter().map(|&l| l as usize).collect();
    for (idx, &l) in engram_layers.iter().enumerate() {
        if l >= n_layer || (idx > 0 && l <= engram_layers[idx - 1]) {
            return Err(ModelContractError::InvalidGeometry(format!(
                "DeepSeek-V4.1 engram layer {l} out of range or out of order"
            )));
        }
    }
    let ngram_size = kv_arch_u32(raw_kv, raw_arch, "ple.ngram_size").unwrap_or(0) as usize;
    let heads_per_ngram =
        kv_arch_u32(raw_kv, raw_arch, "ple.heads_per_ngram").unwrap_or(0) as usize;
    let head_dim = kv_arch_u32(raw_kv, raw_arch, "embedding_length_per_layer_input")
        .or_else(|| kv_arch_u32(raw_kv, raw_arch, "embedding_length_per_layer"))
        .unwrap_or(0) as usize;
    let pad_token_id = kv_arch_u32(raw_kv, raw_arch, "engram.pad_token_id").unwrap_or(0) as usize;
    let token_map = kv_arch_i64_vec(raw_kv, raw_arch, "engram.token_map");
    let layer_multipliers = kv_arch_u64_vec(raw_kv, raw_arch, "ple.layer_multipliers");
    let head_offsets: Vec<u32> = kv_arch_u64_vec(raw_kv, raw_arch, "ple.head_offsets")
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let head_vocab_sizes: Vec<u32> = kv_arch_u64_vec(raw_kv, raw_arch, "ple.head_vocab_sizes")
        .into_iter()
        .map(|v| v as u32)
        .collect();

    let n_e = engram_layers.len();
    let n_cols = if ngram_size >= 2 {
        (ngram_size - 1) * heads_per_ngram
    } else {
        0
    };
    if n_cols == 0
        || head_dim == 0
        || layer_multipliers.len() != n_e * ngram_size
        || head_offsets.len() != n_e * n_cols
        || head_vocab_sizes.len() != n_e * n_cols
        || pad_token_id >= token_map.len()
    {
        return Err(ModelContractError::InvalidGeometry(
            "DeepSeek-V4.1 engram metadata arrays are inconsistent".into(),
        ));
    }

    Ok(Some(DeepSeek41EngramConfig {
        engram_layers,
        ngram_size,
        heads_per_ngram,
        head_dim,
        pad_token_id,
        token_map,
        layer_multipliers,
        head_offsets,
        head_vocab_sizes,
    }))
}

#[allow(clippy::too_many_arguments)]
fn validate_dsv41_layers(
    binder: &mut TensorBinder<'_>,
    meta: &GgufModelMeta,
    raw_kv: &FxHashMap<String, GgufValue>,
    raw_arch: &str,
    d_emb: usize,
    n_layer: usize,
    rms_eps: f32,
    rope_freq_base: f32,
    engram_cfg: Option<&DeepSeek41EngramConfig>,
    out_layers: &mut Vec<ValidatedLayerContract>,
) -> Result<(), ModelContractError> {
    let n_head = meta.head_count as usize;
    if n_head == 0 {
        return Err(ModelContractError::InvalidGeometry(
            "DeepSeek-V4.1 head_count must be > 0".into(),
        ));
    }

    // Reconcile head_dim & q_lora_rank from actual blk.0 tensors when metadata is 0
    // Upstream llama.cpp (`llama-arch.cpp:746`) names `LLM_TENSOR_ATTN_KV_NORM` -> `blk.%d.attn_kv_a_norm.weight`.
    let blk0_kv_norm = match binder.optional("blk.0.attn_kv_a_norm.weight")? {
        Some(id) => id,
        None => binder.require("attn_kv_a_norm", "blk.0.attn_kv_norm.weight")?,
    };
    let head_dim = if meta.key_length > 0 {
        meta.key_length as usize
    } else {
        binder.dims(blk0_kv_norm).first().copied().unwrap_or(512) as usize
    };
    let blk0_qa_norm = binder.require("attn_q_a_norm", "blk.0.attn_q_a_norm.weight")?;
    let q_lora_rank = if meta.q_lora_rank > 0 {
        meta.q_lora_rank as usize
    } else {
        binder.dims(blk0_qa_norm).first().copied().unwrap_or(1280) as usize
    };
    let rope_dim = if meta.rope_dim > 0 {
        meta.rope_dim as usize
    } else {
        64
    };
    if rope_dim > head_dim {
        return Err(ModelContractError::InvalidGeometry(format!(
            "DeepSeek-V4.1 rope_dim ({rope_dim}) > head_dim ({head_dim})"
        )));
    }

    let o_group_count =
        kv_arch_u32(raw_kv, raw_arch, "attention.output_group_count").unwrap_or(1) as usize;
    let o_lora_rank =
        kv_arch_u32(raw_kv, raw_arch, "attention.output_lora_rank").unwrap_or(0) as usize;
    let swa_window = meta.sliding_window as usize;
    let compress_rope_base =
        kv_arch_f32(raw_kv, raw_arch, "attention.compress_rope_freq_base").unwrap_or(rope_freq_base);
    let compress_ratios = kv_arch_u32_vec(raw_kv, raw_arch, "attention.compress_ratios");
    let kv_src_arr = kv_arch_u32_vec(raw_kv, raw_arch, "attention.kv_source_layers");
    // Upstream llama.cpp (`llama-arch.cpp:360`) uses dotted `attention.indexer.source_layers`.
    let idx_src_arr = {
        let dotted = kv_arch_u32_vec(raw_kv, raw_arch, "attention.indexer.source_layers");
        if !dotted.is_empty() {
            dotted
        } else {
            kv_arch_u32_vec(raw_kv, raw_arch, "attention.indexer_source_layers")
        }
    };
    let cand_src = kv_arch_i32(raw_kv, raw_arch, "attention.indexer.candidate_source_layer")
        .unwrap_or(-1);
    let cand_block_size =
        kv_arch_u32(raw_kv, raw_arch, "attention.indexer.candidate_block_size").unwrap_or(0)
            as usize;
    let cand_topk_blocks =
        kv_arch_u32(raw_kv, raw_arch, "attention.indexer.candidate_top_k_blocks").unwrap_or(0)
            as usize;
    let indexer_n_head =
        kv_arch_u32(raw_kv, raw_arch, "attention.indexer.head_count").unwrap_or(0) as usize;
    let indexer_head_size =
        kv_arch_u32(raw_kv, raw_arch, "attention.indexer.key_length").unwrap_or(0) as usize;
    let indexer_top_k =
        kv_arch_u32(raw_kv, raw_arch, "attention.indexer.top_k").unwrap_or(512) as usize;

    // Resolve per-layer kv_src & topk_src tables matching deepseek41.cpp:42-60
    let mut kv_src_per_layer = vec![-1_i32; n_layer];
    let mut topk_src_per_layer = vec![-1_i32; n_layer];
    let mut last_kv = -1_i32;
    let mut last_idx = -1_i32;
    for il in 0..n_layer {
        let ratio = compress_ratios.get(il).copied().unwrap_or(0);
        let is_kv = kv_src_arr.contains(&(il as u32));
        let is_idx = idx_src_arr.contains(&(il as u32));
        if is_kv {
            last_kv = il as i32;
        }
        if is_idx {
            last_idx = il as i32;
        }
        if ratio > 0 {
            kv_src_per_layer[il] = last_kv;
            topk_src_per_layer[il] = last_idx;
        }
    }

    let yarn_scaling_base = build_rope_scaling(meta, raw_kv, raw_arch);
    let comp_yarn = match yarn_scaling_base {
        RopeScaling::Yarn {
            factor,
            orig_ctx,
            beta_fast,
            beta_slow,
            ext_factor,
            ..
        } if factor > 1.0 && ext_factor != 0.0 => RopeScaling::Yarn {
            factor,
            orig_ctx,
            beta_fast,
            beta_slow,
            ext_factor,
            attn_factor: 1.0 / (1.0 + 0.1 * factor.ln()),
        },
        other => other,
    };

    let n_experts = meta.expert_count as usize;
    let top_k = (meta.expert_used_count as usize).max(1);
    let expert_weights_norm = meta.expert_weights_norm.unwrap_or(true);
    let expert_weights_scale = if meta.expert_weights_scale != 0.0 {
        meta.expert_weights_scale
    } else {
        1.5
    };

    for il in 0..n_layer {
        let attn_norm = binder.require("attn_norm", &format!("blk.{il}.attn_norm.weight"))?;
        let ffn_norm = binder.require("ffn_norm", &format!("blk.{il}.ffn_norm.weight"))?;
        binder.expect_1d(attn_norm, d_emb)?;
        binder.expect_1d(ffn_norm, d_emb)?;

        let attn_sinks = binder.require("attn_sinks", &format!("blk.{il}.attn_sinks.weight"))?;
        let wq_a = binder.require("attn_q_a", &format!("blk.{il}.attn_q_a.weight"))?;
        let attn_q_a_norm =
            binder.require("attn_q_a_norm", &format!("blk.{il}.attn_q_a_norm.weight"))?;
        let wq_b = binder.require("attn_q_b", &format!("blk.{il}.attn_q_b.weight"))?;
        let wkv = binder.require("attn_kv", &format!("blk.{il}.attn_kv.weight"))?;
        let attn_kv_norm = match binder.optional(&format!("blk.{il}.attn_kv_a_norm.weight"))? {
            Some(id) => id,
            None => binder.require("attn_kv_a_norm", &format!("blk.{il}.attn_kv_norm.weight"))?,
        };
        let wo_a = match binder.optional(&format!("blk.{il}.attn_output_a.weight"))? {
            Some(id) => id,
            None => binder.require("attn_output_a", &format!("blk.{il}.attn_out_a.weight"))?,
        };
        let wo_b = match binder.optional(&format!("blk.{il}.attn_output_b.weight"))? {
            Some(id) => id,
            None => binder.require("attn_output_b", &format!("blk.{il}.attn_out_b.weight"))?,
        };

        // Reconcile o_lora_rank from wo_b if metadata omitted it
        let eff_o_lora = if o_lora_rank > 0 {
            o_lora_rank
        } else {
            let wo_b_in = binder.dims(wo_b).first().copied().unwrap_or(0) as usize;
            wo_b_in / o_group_count.max(1)
        };

        let hc_attn_fn = binder.require("hc_attn_fn", &format!("blk.{il}.hc_attn_fn.weight"))?;
        let hc_attn_scale =
            binder.require("hc_attn_scale", &format!("blk.{il}.hc_attn_scale.weight"))?;
        let hc_attn_base =
            binder.require("hc_attn_base", &format!("blk.{il}.hc_attn_base.weight"))?;
        let hc_ffn_fn = binder.require("hc_ffn_fn", &format!("blk.{il}.hc_ffn_fn.weight"))?;
        let hc_ffn_scale =
            binder.require("hc_ffn_scale", &format!("blk.{il}.hc_ffn_scale.weight"))?;
        let hc_ffn_base =
            binder.require("hc_ffn_base", &format!("blk.{il}.hc_ffn_base.weight"))?;

        let ratio = compress_ratios.get(il).copied().unwrap_or(0);
        let (comp_wkv, comp_wgate, comp_norm, indexer_attn_k, indexer_k_norm) =
            if kv_src_per_layer[il] == il as i32 {
                let cw = binder.require(
                    "attn_compressor_kv",
                    &format!("blk.{il}.attn_compressor_kv.weight"),
                )?;
                let cg = if ratio > 1 {
                    Some(binder.require(
                        "attn_compressor_gate",
                        &format!("blk.{il}.attn_compressor_gate.weight"),
                    )?)
                } else {
                    None
                };
                let cn = binder.require(
                    "attn_compressor_norm",
                    &format!("blk.{il}.attn_compressor_norm.weight"),
                )?;
                let ik = binder.require(
                    "indexer_attn_k",
                    &format!("blk.{il}.indexer.attn_k.weight"),
                )?;
                let ikn = binder.require(
                    "indexer_k_norm",
                    &format!("blk.{il}.indexer.k_norm.weight"),
                )?;
                (Some(cw), cg, Some(cn), Some(ik), Some(ikn))
            } else {
                (None, None, None, None, None)
            };

        let (indexer_attn_q_b, indexer_proj) = if topk_src_per_layer[il] == il as i32 {
            let iq = binder.require(
                "indexer_attn_q_b",
                &format!("blk.{il}.indexer.attn_q_b.weight"),
            )?;
            let ip = binder.require("indexer_proj", &format!("blk.{il}.indexer.proj.weight"))?;
            (Some(iq), Some(ip))
        } else {
            (None, None)
        };

        let (engram_module_idx, engram_kv, engram_gate) =
            if let Some(e_idx) = engram_cfg.and_then(|e| e.engram_index(il)) {
                let ekv = binder.require("engram_kv", &format!("blk.{il}.engram_kv.weight"))?;
                let eg = binder.require("engram_gate", &format!("blk.{il}.engram_gate.weight"))?;
                (Some(e_idx), Some(ekv), Some(eg))
            } else {
                (None, None, None)
            };

        let comp_rope = ratio != 0;
        let layer_freq_base = if comp_rope {
            compress_rope_base
        } else {
            rope_freq_base
        };
        let layer_scaling = if comp_rope {
            comp_yarn
        } else {
            RopeScaling::None
        };
        let rope_fwd = RopeSpec {
            pairing: RopePairing::Normal,
            scaling: layer_scaling,
            rope_dim,
            rope_offset: head_dim - rope_dim,
            freq_base: layer_freq_base,
            is_inverse: false,
            nope_temp_scale: 0.0,
            nope_floor_scale: 0.0,
        };
        let rope_inv = RopeSpec {
            is_inverse: true,
            ..rope_fwd
        };
        let rope_idx = RopeSpec {
            rope_offset: indexer_head_size.saturating_sub(rope_dim),
            ..rope_fwd
        };

        // MoE FFN with sqrt_softplus + exp_probs_b + swiglu_clamp
        let router_w = binder.require("ffn_gate_inp", &format!("blk.{il}.ffn_gate_inp.weight"))?;
        let router_bias = binder
            .optional(&format!("blk.{il}.exp_probs_b.bias"))?
            .or(binder.optional(&format!("blk.{il}.ffn_exp_probs_b.bias"))?);
        let gate_exps =
            binder.require("ffn_gate_exps", &format!("blk.{il}.ffn_gate_exps.weight"))?;
        let up_exps = binder.require("ffn_up_exps", &format!("blk.{il}.ffn_up_exps.weight"))?;
        let down_exps =
            binder.require("ffn_down_exps", &format!("blk.{il}.ffn_down_exps.weight"))?;
        let expert_dim = if meta.expert_ffn_length > 0 {
            meta.expert_ffn_length as usize
        } else {
            binder.dims(gate_exps).get(1).copied().unwrap_or(0) as usize
        };
        let eff_n_experts = if n_experts > 0 {
            n_experts
        } else {
            binder.dims(gate_exps).get(2).copied().unwrap_or(0) as usize
        };

        let shared = if let (Some(sg), Some(su), Some(sd)) = (
            binder.optional(&format!("blk.{il}.ffn_gate_shexp.weight"))?,
            binder.optional(&format!("blk.{il}.ffn_up_shexp.weight"))?,
            binder.optional(&format!("blk.{il}.ffn_down_shexp.weight"))?,
        ) {
            let sdim = binder.dims(sg).get(1).copied().unwrap_or(0) as usize;
            Some(SharedExpertBinding {
                gate: sg,
                up: su,
                down: sd,
                shared_dim: sdim,
                gate_inp_sigmoid: None,
            })
        } else {
            None
        };

        let clamp_exp = kv_arch_f32_at(raw_kv, raw_arch, "swiglu_clamp_exp", il).unwrap_or(10.0);
        let clamp_shexp =
            kv_arch_f32_at(raw_kv, raw_arch, "swiglu_clamp_shexp", il).unwrap_or(clamp_exp);

        out_layers.push(ValidatedLayerContract {
            layer_idx: il,
            attn_norm,
            attn_norm_spec: NormSpec {
                eps: rms_eps,
                weight_offset: 0.0,
            },
            ffn_norm,
            ffn_norm_spec: NormSpec {
                eps: rms_eps,
                weight_offset: 0.0,
            },
            post_norm: PostNormMode::PreNormOnly,
            mixer: ValidatedMixer::DeepSeek41(Box::new(DeepSeek41LayerBinding {
                n_head,
                head_dim,
                rope_dim,
                q_lora_rank,
                o_group_count: o_group_count.max(1),
                o_lora_rank: eff_o_lora,
                swa_window,
                compress_ratio: ratio,
                kv_source_layer: kv_src_per_layer[il],
                topk_source_layer: topk_src_per_layer[il],
                is_cand_source: cand_src == il as i32,
                uses_cand_blocks: cand_src >= 0
                    && cand_src < il as i32
                    && topk_src_per_layer[il] == il as i32,
                cand_block_size,
                cand_topk_blocks,
                indexer_n_head,
                indexer_head_size,
                indexer_top_k,
                rope_fwd,
                rope_inv,
                rope_idx,
                attn_sinks,
                wq_a,
                attn_q_a_norm,
                wq_b,
                wkv,
                attn_kv_norm,
                wo_a,
                wo_b,
                hc_attn_fn,
                hc_attn_scale,
                hc_attn_base,
                hc_ffn_fn,
                hc_ffn_scale,
                hc_ffn_base,
                comp_wkv,
                comp_wgate,
                comp_norm,
                indexer_attn_k,
                indexer_k_norm,
                indexer_attn_q_b,
                indexer_proj,
                engram_module_idx,
                engram_kv,
                engram_gate,
            })),
            ffn: ValidatedFfn::Moe {
                router_w,
                router_bias,
                router_cfg: MoeRouterConfig {
                    gating_func: MoeGatingFunc::SqrtSoftplus,
                    top_k,
                    n_groups: 1,
                    topk_groups: 1,
                    norm_topk_prob: expert_weights_norm && top_k > 1,
                    routed_scaling_factor: expert_weights_scale,
                },
                experts: ExpertStorageBinding::Packed3D {
                    gate_exps,
                    up_exps,
                    down_exps,
                },
                n_experts: eff_n_experts,
                expert_dim,
                swiglu_clamp_exp: clamp_exp,
                shared,
                swiglu_clamp_shexp: clamp_shexp,
            },
        });
    }
    Ok(())
}

// ============================================================================
// Standard, MLA (DeepSeek V2/V3), DeltaNet, Muse-Glimmer, GLM, Mixtral, Llama, Gemma
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn validate_non_dsv41_layer(
    binder: &mut TensorBinder<'_>,
    arch: ModelArchKind,
    meta: &GgufModelMeta,
    raw_kv: &FxHashMap<String, GgufValue>,
    raw_arch: &str,
    il: usize,
    d_emb: usize,
    rms_eps: f32,
    norm_weight_offset: f32,
    rope_freq_base: f32,
    rope_freq_base_swa: f32,
) -> Result<ValidatedLayerContract, ModelContractError> {
    let attn_norm = binder.require("attn_norm", &format!("blk.{il}.attn_norm.weight"))?;
    binder.expect_1d(attn_norm, d_emb)?;

    // Note: GLM-4.5 MoE (`glm4-moe.cpp:365`) and Qwen3.5 (`qwen35.cpp:75`) use
    // `post_attention_norm.weight` as the pre-FFN norm!
    let (ffn_norm, post_norm) = if matches!(arch, ModelArchKind::Glm4Moe | ModelArchKind::Qwen35) {
        let pan = binder.optional(&format!("blk.{il}.post_attention_norm.weight"))?;
        let fn_id = match pan {
            Some(id) => id,
            None => binder.require("ffn_norm", &format!("blk.{il}.ffn_norm.weight"))?,
        };
        binder.expect_1d(fn_id, d_emb)?;
        (fn_id, PostNormMode::PreNormOnly)
    } else if arch == ModelArchKind::MuseGlimmer {
        let ffn_n = binder.require("ffn_norm", &format!("blk.{il}.ffn_norm.weight"))?;
        let apn = binder.require(
            "post_attention_norm",
            &format!("blk.{il}.post_attention_norm.weight"),
        )?;
        let fpn = binder.require("post_ffw_norm", &format!("blk.{il}.post_ffw_norm.weight"))?;
        binder.expect_1d(ffn_n, d_emb)?;
        binder.expect_1d(apn, d_emb)?;
        binder.expect_1d(fpn, d_emb)?;
        (
            ffn_n,
            PostNormMode::Sandwich {
                attn_post_norm: apn,
                ffn_post_norm: fpn,
                eps: MUSE_GLIMMER_POST_NORM_EPS,
                weight_offset: 0.0,
            },
        )
    } else {
        let ffn_n = binder.require("ffn_norm", &format!("blk.{il}.ffn_norm.weight"))?;
        binder.expect_1d(ffn_n, d_emb)?;
        let post = if let (Some(apn), Some(fpn)) = (
            binder.optional(&format!("blk.{il}.post_attention_norm.weight"))?,
            binder.optional(&format!("blk.{il}.post_ffw_norm.weight"))?,
        ) {
            binder.expect_1d(apn, d_emb)?;
            binder.expect_1d(fpn, d_emb)?;
            PostNormMode::Sandwich {
                attn_post_norm: apn,
                ffn_post_norm: fpn,
                eps: rms_eps,
                weight_offset: norm_weight_offset,
            }
        } else {
            PostNormMode::PreNormOnly
        };
        (ffn_n, post)
    };

    let n_head = meta.head_count as usize;
    if n_head == 0 {
        return Err(ModelContractError::InvalidGeometry(
            "attention.head_count must be > 0".into(),
        ));
    }

    // 1. Validate Mixer (DeepSeek MLA vs DeltaNet SSM vs GQA)
    let mixer = if arch == ModelArchKind::DeepSeek {
        validate_mla_mixer(binder, meta, raw_kv, raw_arch, il, n_head, rope_freq_base)?
    } else if binder.has(&format!("blk.{il}.ssm_out.weight")) {
        validate_deltanet_mixer(binder, meta, il)?
    } else {
        validate_gqa_mixer(
            binder,
            arch,
            meta,
            raw_kv,
            raw_arch,
            il,
            d_emb,
            n_head,
            rms_eps,
            norm_weight_offset,
            rope_freq_base,
            rope_freq_base_swa,
        )?
    };

    // 2. Validate FFN (MoE vs Dense)
    let ffn = validate_non_dsv41_ffn(binder, arch, meta, raw_kv, raw_arch, il)?;

    Ok(ValidatedLayerContract {
        layer_idx: il,
        attn_norm,
        attn_norm_spec: NormSpec {
            eps: rms_eps,
            weight_offset: norm_weight_offset,
        },
        ffn_norm,
        ffn_norm_spec: NormSpec {
            eps: rms_eps,
            weight_offset: norm_weight_offset,
        },
        post_norm,
        mixer,
        ffn,
    })
}

fn validate_mla_mixer(
    binder: &mut TensorBinder<'_>,
    meta: &GgufModelMeta,
    raw_kv: &FxHashMap<String, GgufValue>,
    raw_arch: &str,
    il: usize,
    n_head: usize,
    rope_freq_base: f32,
) -> Result<ValidatedMixer, ModelContractError> {
    let kv_a_mqa = binder.require("attn_kv_a_mqa", &format!("blk.{il}.attn_kv_a_mqa.weight"))?;
    let kv_a_norm =
        binder.require("attn_kv_a_norm", &format!("blk.{il}.attn_kv_a_norm.weight"))?;
    let wo = binder.require("attn_output", &format!("blk.{il}.attn_output.weight"))?;

    // Reconcile kv_lora_rank directly from attn_kv_a_norm.dims[0] (fixes kv_lora_rank == 0!)
    let kv_lora_from_tensor = binder.dims(kv_a_norm).first().copied().unwrap_or(0) as usize;
    let kv_lora_rank = if meta.kv_lora_rank > 0 {
        if kv_lora_from_tensor > 0 && kv_lora_from_tensor != meta.kv_lora_rank as usize {
            return Err(ModelContractError::ShapeMismatch {
                tensor: format!("blk.{il}.attn_kv_a_norm.weight"),
                expected: format!("[{}]", meta.kv_lora_rank),
                actual: binder.dims(kv_a_norm).to_vec(),
            });
        }
        meta.kv_lora_rank as usize
    } else if kv_lora_from_tensor > 0 {
        kv_lora_from_tensor
    } else {
        return Err(ModelContractError::InvalidGeometry(format!(
            "layer {il}: kv_lora_rank could not be reconciled from metadata or attn_kv_a_norm"
        )));
    };

    let kv_a_rows = binder.dims(kv_a_mqa).get(1).copied().unwrap_or(0) as usize;
    let rope_dim = if meta.rope_dim > 0 {
        meta.rope_dim as usize
    } else if kv_a_rows > kv_lora_rank {
        kv_a_rows - kv_lora_rank
    } else {
        64
    };
    if kv_a_rows != kv_lora_rank + rope_dim {
        return Err(ModelContractError::ShapeMismatch {
            tensor: format!("blk.{il}.attn_kv_a_mqa.weight"),
            expected: format!("[d_emb, {}]", kv_lora_rank + rope_dim),
            actual: binder.dims(kv_a_mqa).to_vec(),
        });
    }

    let q_proj = if let Some(q_a) = binder.optional(&format!("blk.{il}.attn_q_a.weight"))? {
        let q_a_norm =
            binder.require("attn_q_a_norm", &format!("blk.{il}.attn_q_a_norm.weight"))?;
        let q_b = binder.require("attn_q_b", &format!("blk.{il}.attn_q_b.weight"))?;
        let q_lora_rank = binder.dims(q_a_norm).first().copied().unwrap_or(0) as usize;
        MlaQueryBinding::LoRa {
            q_a,
            q_a_norm,
            q_b,
            q_lora_rank,
        }
    } else {
        let q = binder.require("attn_q", &format!("blk.{il}.attn_q.weight"))?;
        MlaQueryBinding::Direct { q }
    };

    let q_out_rows = match q_proj {
        MlaQueryBinding::LoRa { q_b, .. } => binder.dims(q_b).get(1).copied().unwrap_or(0) as usize,
        MlaQueryBinding::Direct { q } => binder.dims(q).get(1).copied().unwrap_or(0) as usize,
    };
    let qk_head_dim = q_out_rows / n_head;
    if qk_head_dim <= rope_dim {
        return Err(ModelContractError::InvalidGeometry(format!(
            "layer {il}: qk_head_dim ({qk_head_dim}) <= rope_dim ({rope_dim})"
        )));
    }
    let qk_nope_head_dim = qk_head_dim - rope_dim;

    let wo_in_cols = binder.dims(wo).first().copied().unwrap_or(0) as usize;
    let v_head_dim = wo_in_cols / n_head;
    if v_head_dim == 0 || v_head_dim * n_head != wo_in_cols {
        return Err(ModelContractError::ShapeMismatch {
            tensor: format!("blk.{il}.attn_output.weight"),
            expected: format!("[n_head({n_head}) * v_head_dim, d_emb]"),
            actual: binder.dims(wo).to_vec(),
        });
    }

    // Reconcile 3D attn_k_b / attn_v_b shapes vs legacy joint attn_kv_b
    let kv_up = if let (Some(k_b), Some(v_b)) = (
        binder.optional(&format!("blk.{il}.attn_k_b.weight"))?,
        binder.optional(&format!("blk.{il}.attn_v_b.weight"))?,
    ) {
        let kd = binder.dims(k_b);
        let vd = binder.dims(v_b);
        if kd.len() != 3 || kd[2] as usize != n_head {
            return Err(ModelContractError::ShapeMismatch {
                tensor: format!("blk.{il}.attn_k_b.weight"),
                expected: format!(
                    "3D [{qk_nope_head_dim}, {kv_lora_rank}, {n_head}] or [{kv_lora_rank}, {qk_nope_head_dim}, {n_head}]"
                ),
                actual: kd.to_vec(),
            });
        }
        let k_b_cols_is_nope = if kd[0] as usize == qk_nope_head_dim && kd[1] as usize == kv_lora_rank
        {
            true
        } else if kd[0] as usize == kv_lora_rank && kd[1] as usize == qk_nope_head_dim {
            false
        } else {
            return Err(ModelContractError::ShapeMismatch {
                tensor: format!("blk.{il}.attn_k_b.weight"),
                expected: format!(
                    "[{qk_nope_head_dim}, {kv_lora_rank}, {n_head}] or [{kv_lora_rank}, {qk_nope_head_dim}, {n_head}]"
                ),
                actual: kd.to_vec(),
            });
        };

        if vd.len() != 3 || vd[2] as usize != n_head {
            return Err(ModelContractError::ShapeMismatch {
                tensor: format!("blk.{il}.attn_v_b.weight"),
                expected: format!(
                    "3D [{kv_lora_rank}, {v_head_dim}, {n_head}] or [{v_head_dim}, {kv_lora_rank}, {n_head}]"
                ),
                actual: vd.to_vec(),
            });
        }
        let v_b_cols_is_lora = if vd[0] as usize == kv_lora_rank && vd[1] as usize == v_head_dim {
            true
        } else if vd[0] as usize == v_head_dim && vd[1] as usize == kv_lora_rank {
            false
        } else {
            return Err(ModelContractError::ShapeMismatch {
                tensor: format!("blk.{il}.attn_v_b.weight"),
                expected: format!(
                    "[{kv_lora_rank}, {v_head_dim}, {n_head}] or [{v_head_dim}, {kv_lora_rank}, {n_head}]"
                ),
                actual: vd.to_vec(),
            });
        };

        MlaKvUpBinding::Split3D {
            k_b,
            v_b,
            k_b_cols_is_nope,
            v_b_cols_is_lora,
        }
    } else {
        let kv_b = binder.require("attn_kv_b", &format!("blk.{il}.attn_kv_b.weight"))?;
        MlaKvUpBinding::JointKvB { kv_b }
    };

    // DeepSeek-V2/V3 YaRN mscale^2 / sqrt(qk_head_dim) attention scale (`deepseek2.cpp:447-452`)
    let scaling = build_rope_scaling(meta, raw_kv, raw_arch);
    let attn_scale = if meta.attention_scale > 0.0 {
        meta.attention_scale
    } else {
        let mscale = match scaling {
            RopeScaling::Yarn {
                factor,
                attn_factor,
                ..
            } if factor > 1.0 => {
                let af = if attn_factor > 0.0 { attn_factor } else { 1.0 };
                let log_mul = if meta.rope_scaling_yarn_log_multiplier > 0.0 {
                    meta.rope_scaling_yarn_log_multiplier
                } else {
                    0.1
                };
                af * (1.0 + log_mul * factor.ln())
            }
            _ => 1.0,
        };
        (mscale * mscale) / (qk_head_dim as f32).sqrt()
    };

    let csa2 = if let (Some(iq), Some(ik), Some(iw)) = (
        binder.optional(&format!("blk.{il}.indexer.q_proj.weight"))?,
        binder.optional(&format!("blk.{il}.indexer.k_proj.weight"))?,
        binder.optional(&format!("blk.{il}.indexer.weights_proj.weight"))?,
    ) {
        let ikn = binder.optional(&format!("blk.{il}.indexer.k_norm.weight"))?;
        let idx_h = binder.dims(iw).get(1).copied().unwrap_or(1) as usize;
        let idx_d = (binder.dims(iq).get(1).copied().unwrap_or(0) as usize) / idx_h.max(1);
        let top_k = kv_arch_u32(raw_kv, raw_arch, "attention.indexer.top_k").unwrap_or(2048) as usize;
        Some(Csa2Binding {
            q_proj: iq,
            k_proj: ik,
            k_norm: ikn,
            weights_proj: iw,
            n_head: idx_h,
            head_dim: idx_d,
            top_k,
        })
    } else {
        None
    };

    // Cancel YaRN mscale inside apply_rope_f32 because `attn_scale` already carries `mscale^2`
    // (`deepseek2.cpp:3-13, 433-439`), preventing double-application (`mscale^4`).
    let rope_scaling = match scaling {
        RopeScaling::Yarn {
            factor,
            orig_ctx,
            beta_fast,
            beta_slow,
            ext_factor,
            attn_factor,
        } if factor > 1.0 => {
            let log_mul = if meta.rope_scaling_yarn_log_multiplier > 0.0 {
                meta.rope_scaling_yarn_log_multiplier
            } else {
                0.1
            };
            let mscale = 1.0 + log_mul * factor.ln();
            let _ = attn_factor;
            RopeScaling::Yarn {
                factor,
                orig_ctx,
                beta_fast,
                beta_slow,
                ext_factor,
                attn_factor: 1.0 / mscale,
            }
        }
        other => other,
    };

    let rope = RopeSpec {
        pairing: RopePairing::Normal,
        scaling: rope_scaling,
        rope_dim,
        rope_offset: 0,
        freq_base: rope_freq_base,
        is_inverse: false,
        nope_temp_scale: 0.0,
        nope_floor_scale: 0.0,
    };

    Ok(ValidatedMixer::Mla(MlaLayerBinding {
        n_head,
        kv_lora_rank,
        qk_nope_head_dim,
        rope_dim,
        v_head_dim,
        attn_scale,
        rope,
        q_proj,
        kv_a_mqa,
        kv_a_norm,
        kv_up,
        wo,
        csa2,
    }))
}

fn validate_deltanet_mixer(
    binder: &mut TensorBinder<'_>,
    meta: &GgufModelMeta,
    il: usize,
) -> Result<ValidatedMixer, ModelContractError> {
    let ssm_out = binder.require("ssm_out", &format!("blk.{il}.ssm_out.weight"))?;
    let ssm_a = binder.require("ssm_a", &format!("blk.{il}.ssm_a"))?;
    let ssm_dt_bias = binder.require("ssm_dt_bias", &format!("blk.{il}.ssm_dt.bias"))?;
    let ssm_norm = binder.require("ssm_norm", &format!("blk.{il}.ssm_norm.weight"))?;
    let conv1d = binder.optional(&format!("blk.{il}.ssm_conv1d.weight"))?;

    let layout = if let Some(qkv_gate) = binder.optional(&format!("blk.{il}.attn_qkv_gate.weight"))?
    {
        let beta_alpha = binder.require("ssm_ba", &format!("blk.{il}.ssm_ba.weight"))?;
        DeltaNetLayout::Qwen4FusedSigmoid {
            qkv_gate,
            beta_alpha,
        }
    } else {
        let qkv = binder.require("attn_qkv", &format!("blk.{il}.attn_qkv.weight"))?;
        let gate = binder.require("attn_gate", &format!("blk.{il}.attn_gate.weight"))?;
        let alpha = binder.require("ssm_alpha", &format!("blk.{il}.ssm_alpha.weight"))?;
        let beta = binder.require("ssm_beta", &format!("blk.{il}.ssm_beta.weight"))?;
        DeltaNetLayout::Qwen35SplitSilu {
            qkv,
            gate,
            alpha,
            beta,
        }
    };

    let state_size = (meta.ssm_state_size as usize).max(
        binder.dims(ssm_norm).first().copied().unwrap_or(128) as usize,
    );
    let time_step_rank = binder.dims(ssm_a).first().copied().unwrap_or(16) as usize;
    let group_count = (meta.ssm_group_count as usize).max(1);
    let conv_kernel = (meta.ssm_conv_kernel as usize).max(4);

    Ok(ValidatedMixer::DeltaNet(DeltaNetLayerBinding {
        layout,
        conv1d,
        ssm_a,
        ssm_dt_bias,
        ssm_norm,
        ssm_out,
        state_size,
        group_count,
        time_step_rank,
        conv_kernel,
    }))
}

#[allow(clippy::too_many_arguments)]
fn validate_gqa_mixer(
    binder: &mut TensorBinder<'_>,
    arch: ModelArchKind,
    meta: &GgufModelMeta,
    raw_kv: &FxHashMap<String, GgufValue>,
    raw_arch: &str,
    il: usize,
    d_emb: usize,
    n_head: usize,
    rms_eps: f32,
    norm_weight_offset: f32,
    rope_freq_base: f32,
    rope_freq_base_swa: f32,
) -> Result<ValidatedMixer, ModelContractError> {
    let q = binder.require("attn_q", &format!("blk.{il}.attn_q.weight"))?;
    let k = binder.require("attn_k", &format!("blk.{il}.attn_k.weight"))?;
    let v = binder.require("attn_v", &format!("blk.{il}.attn_v.weight"))?;
    let wo = binder.require("attn_output", &format!("blk.{il}.attn_output.weight"))?;

    let q_bias = binder.optional(&format!("blk.{il}.attn_q.bias"))?;
    let k_bias = binder.optional(&format!("blk.{il}.attn_k.bias"))?;
    let v_bias = binder.optional(&format!("blk.{il}.attn_v.bias"))?;
    let wo_bias = binder.optional(&format!("blk.{il}.attn_output.bias"))?;
    let separate_attn_gate = if arch == ModelArchKind::MuseGlimmer {
        Some(binder.require("attn_gate", &format!("blk.{il}.attn_gate.weight"))?)
    } else {
        binder.optional(&format!("blk.{il}.attn_gate.weight"))?
    };

    let n_kv_head = if meta.head_count_kv > 0 {
        meta.head_count_kv as usize
    } else {
        n_head
    };
    let k_rows = binder.dims(k).get(1).copied().unwrap_or(0) as usize;
    let v_rows = binder.dims(v).get(1).copied().unwrap_or(0) as usize;
    let q_rows = binder.dims(q).get(1).copied().unwrap_or(0) as usize;
    let key_head_dim = if k_rows > 0 && k_rows.is_multiple_of(n_kv_head) {
        k_rows / n_kv_head
    } else if meta.key_length > 0 {
        meta.key_length as usize
    } else {
        d_emb / n_head
    };
    let value_head_dim = if v_rows > 0 && v_rows.is_multiple_of(n_kv_head) {
        v_rows / n_kv_head
    } else if meta.value_length > 0 {
        meta.value_length as usize
    } else {
        key_head_dim
    };
    let gated_q_interleaved = q_rows == 2 * n_head * key_head_dim;

    // Determine SWA / chunked / NoPE patterns
    let is_llama4 = arch == ModelArchKind::Llama4;
    let is_muse = arch == ModelArchKind::MuseGlimmer;
    let nope_interval = if is_llama4 {
        if meta.full_attention_interval > 0 {
            meta.full_attention_interval as usize
        } else {
            4
        }
    } else if is_muse {
        MUSE_GLIMMER_SWA_PERIOD
    } else {
        0
    };
    let is_nope = nope_interval > 0 && (il + 1).is_multiple_of(nope_interval);

    let qk_norm = if let (Some(qn), Some(kn)) = (
        binder.optional(&format!("blk.{il}.attn_q_norm.weight"))?,
        binder.optional(&format!("blk.{il}.attn_k_norm.weight"))?,
    ) {
        QkNormSpec::WeightedRms {
            q_norm: qn,
            k_norm: kn,
            eps: rms_eps,
            weight_offset: norm_weight_offset,
        }
    } else if is_llama4 && !is_nope {
        QkNormSpec::ParameterFreeL2 { eps: rms_eps }
    } else {
        QkNormSpec::None
    };

    let rope_dim = if meta.rope_dim > 0 {
        (meta.rope_dim as usize).min(key_head_dim)
    } else {
        key_head_dim
    };
    let scaling = build_rope_scaling(meta, raw_kv, raw_arch);
    let (nope_temp_scale, nope_floor_scale) = if is_llama4 && is_nope {
        (
            kv_arch_f32(raw_kv, raw_arch, "attention.temperature_scale").unwrap_or(0.1),
            kv_arch_f32(raw_kv, raw_arch, "attention.temperature_length").unwrap_or(8192.0),
        )
    } else {
        (0.0, 0.0)
    };
    let rope = if is_nope {
        RopeSpec {
            pairing: RopePairing::None,
            scaling: RopeScaling::None,
            rope_dim: 0,
            rope_offset: 0,
            freq_base: rope_freq_base,
            is_inverse: false,
            nope_temp_scale,
            nope_floor_scale,
        }
    } else {
        RopeSpec {
            pairing: arch.default_rope_pairing(),
            scaling,
            rope_dim,
            rope_offset: 0,
            freq_base: if is_muse {
                rope_freq_base_swa
            } else {
                rope_freq_base
            },
            is_inverse: false,
            nope_temp_scale: 0.0,
            nope_floor_scale: 0.0,
        }
    };

    let sliding_window = if meta.sliding_window > 0 && (!is_muse || !is_nope) {
        Some(meta.sliding_window as usize)
    } else {
        None
    };
    let chunk_size = if is_llama4 && !is_nope {
        Some(
            kv_arch_u32(raw_kv, raw_arch, "attention.chunk_size").unwrap_or(8192) as usize,
        )
    } else {
        None
    };
    let attn_scale = if meta.attention_scale > 0.0 {
        meta.attention_scale
    } else {
        1.0 / (key_head_dim as f32).sqrt()
    };

    Ok(ValidatedMixer::Gqa(GqaLayerBinding {
        n_head,
        n_kv_head,
        key_head_dim,
        value_head_dim,
        attn_scale,
        attn_logit_softcap: meta.attn_logit_softcap,
        sliding_window,
        chunk_size,
        rope,
        q,
        k,
        v,
        q_bias,
        k_bias,
        v_bias,
        qk_norm,
        gated_q_interleaved,
        separate_attn_gate,
        wo,
        wo_bias,
    }))
}

fn validate_non_dsv41_ffn(
    binder: &mut TensorBinder<'_>,
    arch: ModelArchKind,
    meta: &GgufModelMeta,
    raw_kv: &FxHashMap<String, GgufValue>,
    raw_arch: &str,
    il: usize,
) -> Result<ValidatedFfn, ModelContractError> {
    let has_router = binder.has(&format!("blk.{il}.ffn_gate_inp.weight"));
    if has_router && meta.expert_count > 1 && il >= meta.leading_dense_block_count as usize {
        let router_w = binder.require("ffn_gate_inp", &format!("blk.{il}.ffn_gate_inp.weight"))?;
        let router_bias = binder
            .optional(&format!("blk.{il}.exp_probs_b.bias"))?
            .or(binder.optional(&format!("blk.{il}.ffn_exp_probs_b.bias"))?);

        let n_experts = meta.expert_count as usize;
        let top_k = (meta.expert_used_count as usize).max(1);

        let (experts, expert_dim) =
            if let Some(ge) = binder.optional(&format!("blk.{il}.ffn_gate_exps.weight"))? {
                let ue = binder.require("ffn_up_exps", &format!("blk.{il}.ffn_up_exps.weight"))?;
                let de =
                    binder.require("ffn_down_exps", &format!("blk.{il}.ffn_down_exps.weight"))?;
                let ed = binder.dims(ge).get(1).copied().unwrap_or(0) as usize;
                (
                    ExpertStorageBinding::Packed3D {
                        gate_exps: ge,
                        up_exps: ue,
                        down_exps: de,
                    },
                    ed,
                )
            } else {
                // Unfused Mixtral per-expert layout (`blk.{il}.ffn_{gate,up,down}.{e}.weight`)
                let mut g_ids = Vec::with_capacity(n_experts);
                let mut u_ids = Vec::with_capacity(n_experts);
                let mut d_ids = Vec::with_capacity(n_experts);
                for e in 0..n_experts {
                    g_ids.push(binder.require(
                        "ffn_gate_exp_e",
                        &format!("blk.{il}.ffn_gate.{e}.weight"),
                    )?);
                    u_ids.push(binder.require(
                        "ffn_up_exp_e",
                        &format!("blk.{il}.ffn_up.{e}.weight"),
                    )?);
                    d_ids.push(binder.require(
                        "ffn_down_exp_e",
                        &format!("blk.{il}.ffn_down.{e}.weight"),
                    )?);
                }
                let ed = binder.dims(g_ids[0]).get(1).copied().unwrap_or(0) as usize;
                (
                    ExpertStorageBinding::UnfusedPerExpert {
                        gate_exps: g_ids,
                        up_exps: u_ids,
                        down_exps: d_ids,
                    },
                    ed,
                )
            };

        let gating_func = if arch == ModelArchKind::Llama4 {
            MoeGatingFunc::Llama4InputScale
        } else if let Some(g) = MoeGatingFunc::from_gguf_u32(meta.expert_gating_func) {
            g
        } else if matches!(arch, ModelArchKind::Glm4Moe) || router_bias.is_some() {
            MoeGatingFunc::Sigmoid
        } else {
            MoeGatingFunc::Softmax
        };
        let n_groups = (meta.expert_group_count as usize).max(1);
        let topk_groups = if meta.expert_group_used_count > 0 {
            meta.expert_group_used_count as usize
        } else {
            n_groups
        };
        let norm_topk_prob = meta.expert_weights_norm.unwrap_or(
            !matches!(arch, ModelArchKind::Llama4),
        );
        let routed_scaling_factor = if meta.expert_weights_scale != 0.0 {
            meta.expert_weights_scale
        } else {
            1.0
        };

        let shared = if let (Some(sg), Some(su), Some(sd)) = (
            binder.optional(&format!("blk.{il}.ffn_gate_shexp.weight"))?,
            binder.optional(&format!("blk.{il}.ffn_up_shexp.weight"))?,
            binder.optional(&format!("blk.{il}.ffn_down_shexp.weight"))?,
        ) {
            let sdim = binder.dims(sg).get(1).copied().unwrap_or(0) as usize;
            let gate_inp_sigmoid =
                binder.optional(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
            Some(SharedExpertBinding {
                gate: sg,
                up: su,
                down: sd,
                shared_dim: sdim,
                gate_inp_sigmoid,
            })
        } else {
            None
        };

        let clamp_exp = kv_arch_f32_at(raw_kv, raw_arch, "swiglu_clamp_exp", il).unwrap_or(0.0);
        let clamp_shexp =
            kv_arch_f32_at(raw_kv, raw_arch, "swiglu_clamp_shexp", il).unwrap_or(clamp_exp);

        return Ok(ValidatedFfn::Moe {
            router_w,
            router_bias,
            router_cfg: MoeRouterConfig {
                gating_func,
                top_k,
                n_groups,
                topk_groups,
                norm_topk_prob,
                routed_scaling_factor,
            },
            experts,
            n_experts,
            expert_dim,
            swiglu_clamp_exp: clamp_exp,
            shared,
            swiglu_clamp_shexp: clamp_shexp,
        });
    }

    // Dense SwiGLU (split gate/up vs GLM-4 dense fused ffn_up)
    let down = binder.require("ffn_down", &format!("blk.{il}.ffn_down.weight"))?;
    let ffn_dim = binder.dims(down).first().copied().unwrap_or(0) as usize;
    let binding = if let Some(gate) = binder.optional(&format!("blk.{il}.ffn_gate.weight"))? {
        let up = binder.require("ffn_up", &format!("blk.{il}.ffn_up.weight"))?;
        DenseFfnBinding::Split {
            gate,
            up,
            down,
            ffn_dim,
        }
    } else {
        let gate_up = binder.require("ffn_up", &format!("blk.{il}.ffn_up.weight"))?;
        let up_rows = binder.dims(gate_up).get(1).copied().unwrap_or(0) as usize;
        if up_rows != 2 * ffn_dim {
            return Err(ModelContractError::ShapeMismatch {
                tensor: format!("blk.{il}.ffn_up.weight"),
                expected: format!("[d_emb, {}] (fused gate+up)", 2 * ffn_dim),
                actual: binder.dims(gate_up).to_vec(),
            });
        }
        DenseFfnBinding::FusedGateUp {
            gate_up,
            down,
            ffn_dim,
        }
    };
    let clamp = kv_arch_f32_at(raw_kv, raw_arch, "swiglu_clamp", il).unwrap_or(0.0);
    Ok(ValidatedFfn::Dense {
        binding,
        swiglu_clamp: clamp,
    })
}

fn compute_contract_digest(c: &ValidatedModelContract) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"oflo-contract-v1:");
    h.update(c.raw_arch_name.as_bytes());
    h.update((c.arch as u32).to_le_bytes());
    h.update((c.vocab_size as u64).to_le_bytes());
    h.update((c.d_emb as u64).to_le_bytes());
    h.update((c.n_layer as u64).to_le_bytes());
    h.update(c.rms_eps.to_le_bytes());
    h.update(c.norm_weight_offset.to_le_bytes());
    h.update(c.embd_scale.to_le_bytes());
    h.update(c.logit_scale.to_le_bytes());
    h.update(c.final_logit_softcap.to_le_bytes());
    h.update([u8::from(c.embd_unweighted_rms_norm)]);
    for &t in &c.eog_tokens {
        h.update(t.to_le_bytes());
    }
    for t in &c.tensors {
        h.update(t.id.0.to_le_bytes());
        h.update(t.name.as_bytes());
        h.update((t.quant as u16).to_le_bytes());
        for &d in &t.dims {
            h.update(d.to_le_bytes());
        }
    }
    let out = h.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&out);
    digest
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta_tensor(name: &str, dims: &[u64], ggml_type: u32) -> (String, GgufTensorMeta) {
        (
            name.to_string(),
            GgufTensorMeta {
                name: name.to_string(),
                dims: dims.to_vec(),
                ggml_type,
                rel_offset: 0,
                shard_idx: 0,
            },
        )
    }

    #[test]
    fn reconciles_deepseek_zero_kv_lora_rank_and_3d_shapes_and_fails_loud_on_missing() {
        let mut meta = GgufModelMeta {
            architecture: "deepseek2".into(),
            name: None,
            file_type: None,
            block_count: 1,
            embedding_length: 16,
            context_length: 4096,
            head_count: 2,
            head_count_kv: 2,
            key_length: 0,
            value_length: 0,
            key_length_mla: 0,
            value_length_mla: 0,
            feed_forward_length: 32,
            rope_dim: 4,
            expert_count: 0,
            expert_used_count: 0,
            expert_ffn_length: 0,
            shared_ffn_length: 0,
            expert_shared_count: 0,
            leading_dense_block_count: 1,
            nextn_predict_layers: 0,
            full_attention_interval: 0,
            ssm_inner_size: 0,
            ssm_state_size: 0,
            ssm_conv_kernel: 0,
            ssm_group_count: 0,
            hyper_connection_count: 0,
            kv_lora_rank: 0, // Intentionally 0! Must reconcile from attn_kv_a_norm!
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
            sliding_window: 0,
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
        let raw_kv = FxHashMap::default();
        let mut idx: HashMap<String, GgufTensorMeta> = [
            meta_tensor("token_embd.weight", &[16, 64], 0),
            meta_tensor("output_norm.weight", &[16], 0),
            meta_tensor("blk.0.attn_norm.weight", &[16], 0),
            meta_tensor("blk.0.ffn_norm.weight", &[16], 0),
            meta_tensor("blk.0.attn_q.weight", &[16, 2 * 12], 0), // nope=8, rope=4
            meta_tensor("blk.0.attn_kv_a_mqa.weight", &[16, 10 + 4], 0),
            meta_tensor("blk.0.attn_kv_a_norm.weight", &[10], 0), // kv_lora_rank=10!
            meta_tensor("blk.0.attn_k_b.weight", &[8, 10, 2], 0), // [nope, lora, n_head]
            meta_tensor("blk.0.attn_v_b.weight", &[10, 8, 2], 0), // [lora, v_dim, n_head]
            meta_tensor("blk.0.attn_output.weight", &[2 * 8, 16], 0),
            meta_tensor("blk.0.ffn_gate.weight", &[16, 32], 0),
            meta_tensor("blk.0.ffn_up.weight", &[16, 32], 0),
            meta_tensor("blk.0.ffn_down.weight", &[32, 16], 0),
        ]
        .into_iter()
        .collect();

        let caps = QuantCapabilityMask::from_formats(QuantFormat::ALL);
        let c = ContractValidator::validate(ContractValidationInput {
            meta: &meta,
            raw_kv: &raw_kv,
            tensor_index: &idx,
            eog_tokens: &[1, 2],
            backend_quant_caps: caps,
        })
        .expect("reconcile MLA");
        match &c.layers[0].mixer {
            ValidatedMixer::Mla(m) => {
                assert_eq!(m.kv_lora_rank, 10);
                assert_eq!(m.qk_nope_head_dim, 8);
                assert_eq!(m.rope_dim, 4);
                assert_eq!(m.v_head_dim, 8);
                assert_eq!(m.rope.pairing, RopePairing::Normal);
                assert!(matches!(
                    m.kv_up,
                    MlaKvUpBinding::Split3D {
                        k_b_cols_is_nope: true,
                        v_b_cols_is_lora: true,
                        ..
                    }
                ));
            }
            other => panic!("expected MLA, got {other:?}"),
        }
        assert_ne!(c.contract_digest, [0u8; 32]);

        // Reject unsupported quant capability
        let empty_caps = QuantCapabilityMask::EMPTY;
        let err = ContractValidator::validate(ContractValidationInput {
            meta: &meta,
            raw_kv: &raw_kv,
            tensor_index: &idx,
            eog_tokens: &[1],
            backend_quant_caps: empty_caps,
        })
        .unwrap_err();
        assert!(matches!(err, ModelContractError::UnsupportedQuant { .. }));

        // Fail loud when attn_norm is missing (no silent identity copy!)
        idx.remove("blk.0.attn_norm.weight");
        let err2 = ContractValidator::validate(ContractValidationInput {
            meta: &meta,
            raw_kv: &raw_kv,
            tensor_index: &idx,
            eog_tokens: &[1],
            backend_quant_caps: caps,
        })
        .unwrap_err();
        assert!(matches!(
            err2,
            ModelContractError::MissingTensor {
                role: "attn_norm",
                ..
            }
        ));
        meta.architecture = "unknown_bogus_xyz".into();
        assert!(matches!(
            ContractValidator::validate(ContractValidationInput {
                meta: &meta,
                raw_kv: &raw_kv,
                tensor_index: &idx,
                eog_tokens: &[],
                backend_quant_caps: caps,
            }),
            Err(ModelContractError::UnsupportedArchitecture(_))
        ));
    }
}
