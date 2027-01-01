//! Unified Stage Dispatch (`ActiveStageRuntime` + `forward_layer_range`).
//!
//! Eliminates the `forward.rs:17521` MLA `--rpc` HTTP 500 bug structurally by ensuring that
//! local standalone execution, distributed `--rpc` coordinator stages (`forward_tokens_distributed`),
//! failover loops, and `oflo-rpc` stage workers (`EngineStageRpcExecutor::forward_stage`) ALL
//! execute layer ranges through ONE canonical dispatch path:
//! - `ValidatedStdGpu` (`StandardGpuRuntime::forward_layer_range`)
//! - `ValidatedMlaGpu` (`MlaGpuRuntime::forward_layer_range`)
//! - `ValidatedCpuOnly` (`runtime_cpu_typed::forward_contract_layer_range`)
//! - `LegacyQwen4Exp` (bit-exact `Qwen4Exp` fast path when `validated_contract.is_none()`)

use crate::http_server::EngineTelemetry;
use std::ops::Range;

/// Identifies which runtime owns layer-range execution for the active loaded model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActiveStageRuntime {
    /// Standard GQA / Dense / MoE / Hybrid GPU runtime (`StandardGpuRuntime`).
    ValidatedStdGpu,
    /// DeepSeek-V2 / V3 absorbed MLA & DeepSeek-V4.1 mHC GPU runtime (`MlaGpuRuntime`).
    ValidatedMlaGpu,
    /// Canonical zero-alloc CPU runtime (`runtime_cpu_typed::forward_contract_layer_range`).
    ValidatedCpuOnly,
    /// Legacy bit-exact `Qwen4Exp` fast path (`validated_contract.is_none()`).
    LegacyQwen4Exp,
}

impl ActiveStageRuntime {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ValidatedStdGpu => "validated-std-gpu",
            Self::ValidatedMlaGpu => "validated-mla-gpu",
            Self::ValidatedCpuOnly => "validated-cpu-only",
            Self::LegacyQwen4Exp => "legacy-qwen4exp",
        }
    }

    #[inline]
    pub const fn is_validated(self) -> bool {
        !matches!(self, Self::LegacyQwen4Exp)
    }
}

/// Backend contract for unified stage execution across local and distributed `--rpc` stages.
pub trait StageDispatchBackend {
    /// Reports which runtime handles stage execution for this backend.
    fn active_stage_runtime(&self) -> ActiveStageRuntime;

    /// Embeds `tokens` into a flat `[tokens.len() * stream_w]` activation buffer honoring
    /// `ValidatedModelContract` (`embd_scale`, `embd_unweighted_rms_norm`, `dsv41_hc_init`)
    /// when validated, or the legacy `Qwen4Exp` embedding path otherwise.
    fn embed_tokens_for_stage(&self, tokens: &[u32], stream_w: usize) -> Result<Vec<f32>, String>;

    /// Executes layers in `layer_range` in-place on `hidden_io` (`[batch_tokens * stream_w]`).
    ///
    /// When `compute_lm_head` is `true` and `logits_out` is `Some`, writes final vocabulary logits
    /// (`[batch_tokens * vocab]`) after completing `layer_range`.
    #[allow(clippy::too_many_arguments)]
    fn forward_layer_range(
        &self,
        seq_id: u32,
        start_pos: usize,
        layer_range: Range<usize>,
        hidden_io: &mut [f32],
        batch_tokens: usize,
        ple_rows: Option<&[f32]>,
        vram_cache_fraction: f32,
        compute_lm_head: bool,
        logits_out: Option<&mut Vec<f32>>,
        telemetry: Option<&EngineTelemetry>,
    ) -> Result<(), String>;

    /// Computes final output norm + LM head + optional logit scale/softcap over `hidden`.
    fn lm_head_for_stage(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        stream_w: usize,
        vocab: usize,
    ) -> Result<Vec<f32>, String>;
}

/// Executes a contiguous layer range `[layer_range.start..layer_range.end)` through the
/// active runtime (`ValidatedStdGpu` | `ValidatedMlaGpu` | `ValidatedCpuOnly` | `LegacyQwen4Exp`).
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_range<B: StageDispatchBackend + ?Sized>(
    backend: &B,
    seq_id: u32,
    start_pos: usize,
    layer_range: Range<usize>,
    hidden_io: &mut [f32],
    batch_tokens: usize,
    ple_rows: Option<&[f32]>,
    vram_cache_fraction: f32,
    compute_lm_head: bool,
    logits_out: Option<&mut Vec<f32>>,
    telemetry: Option<&EngineTelemetry>,
) -> Result<(), String> {
    backend.forward_layer_range(
        seq_id,
        start_pos,
        layer_range,
        hidden_io,
        batch_tokens,
        ple_rows,
        vram_cache_fraction,
        compute_lm_head,
        logits_out,
        telemetry,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{ModelArchKind, RopePairing, RopeScaling, RopeSpec};
    use crate::contract::{
        BoundTensor, DenseFfnBinding, FfnActivationKind, MlaKvUpBinding, MlaLayerBinding,
        MlaQueryBinding, NormKind, NormSpec, PostNormMode, TensorId, ValidatedFfn,
        ValidatedLayerContract, ValidatedMixer, ValidatedModelContract,
    };
    use crate::forward::compare_logits_parity;
    use crate::runtime_cpu_typed::{
        embed_tokens_typed, forward_contract_layer_range, forward_token_typed, lm_head_typed,
        CpuTypedScratch, CpuTypedState, CpuTypedWeightReader,
    };
    use oflo_tensor::QuantFormat;
    use std::sync::Mutex;

    struct SyntheticMlaWeights {
        tensors: Vec<(Vec<u64>, Vec<f32>)>,
    }

    impl SyntheticMlaWeights {
        fn new() -> Self {
            Self {
                tensors: Vec::new(),
            }
        }

        fn push_tensor(&mut self, dims: Vec<u64>, seed: u64, scale: f32) -> TensorId {
            let id = TensorId(self.tensors.len() as u32);
            let n: usize = dims.iter().copied().product::<u64>() as usize;
            let mut vals = Vec::with_capacity(n);
            let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            for _ in 0..n {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f32) / (u32::MAX as f32) - 0.5;
                vals.push(u * scale);
            }
            self.tensors.push((dims, vals));
            id
        }

        fn push_ones(&mut self, len: usize) -> TensorId {
            let id = TensorId(self.tensors.len() as u32);
            self.tensors.push((vec![len as u64], vec![1.0_f32; len]));
            id
        }
    }

    impl CpuTypedWeightReader for SyntheticMlaWeights {
        fn gather_row_f32(
            &self,
            id: TensorId,
            row_idx: usize,
            out: &mut [f32],
        ) -> Result<(), String> {
            let (dims, data) = &self.tensors[id.index()];
            let cols = dims[0] as usize;
            let start = row_idx * cols;
            out[..cols].copy_from_slice(&data[start..start + cols]);
            Ok(())
        }

        fn read_1d_f32(&self, id: TensorId, out: &mut [f32]) -> Result<(), String> {
            let (_, data) = &self.tensors[id.index()];
            out[..data.len()].copy_from_slice(data);
            Ok(())
        }

        fn matvec_2d(&self, id: TensorId, x: &[f32], out: &mut [f32]) -> Result<(), String> {
            let (dims, data) = &self.tensors[id.index()];
            let cols = dims[0] as usize;
            let rows = dims[1] as usize;
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                let row = &data[r * cols..(r + 1) * cols];
                let mut acc = 0.0_f64;
                for c in 0..cols {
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
            let mut tmp = vec![0.0_f32; out.len()];
            self.matvec_2d(id, x, &mut tmp)?;
            for (dst, &v) in out.iter_mut().zip(tmp.iter()) {
                *dst += scale * v;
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
            let (dims, data) = &self.tensors[id.index()];
            let ne0 = dims[0] as usize;
            let ne1 = dims[1] as usize;
            let base = slice_idx * ne0 * ne1;
            if !transposed {
                for (r, dst) in out.iter_mut().enumerate().take(ne1) {
                    let row = &data[base + r * ne0..base + (r + 1) * ne0];
                    let mut acc = 0.0_f64;
                    for c in 0..ne0 {
                        acc += (row[c] as f64) * (x[c] as f64);
                    }
                    *dst = acc as f32;
                }
            } else {
                out[..ne0].fill(0.0);
                for (r, &xr) in x.iter().enumerate().take(ne1) {
                    let row = &data[base + r * ne0..base + (r + 1) * ne0];
                    for c in 0..ne0 {
                        out[c] += row[c] * xr;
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
            let mut tmp = vec![0.0_f32; out.len()];
            self.matvec_3d_slice(id, slice_idx, false, x, &mut tmp)?;
            for (dst, &v) in out.iter_mut().zip(tmp.iter()) {
                *dst += scale * v;
            }
            Ok(())
        }
    }

    struct StageMlaBackend<'a> {
        contract: &'a ValidatedModelContract,
        weights: &'a SyntheticMlaWeights,
        state: Mutex<CpuTypedState>,
        scratch: Mutex<CpuTypedScratch>,
    }

    impl<'a> StageMlaBackend<'a> {
        fn new(
            contract: &'a ValidatedModelContract,
            weights: &'a SyntheticMlaWeights,
            active_layers: Range<usize>,
            max_seq: usize,
        ) -> Self {
            Self {
                contract,
                weights,
                state: Mutex::new(CpuTypedState::new_for_layer_range(
                    contract,
                    max_seq,
                    Some(active_layers),
                )),
                scratch: Mutex::new(CpuTypedScratch::new(contract, max_seq)),
            }
        }
    }

    impl StageDispatchBackend for StageMlaBackend<'_> {
        fn active_stage_runtime(&self) -> ActiveStageRuntime {
            ActiveStageRuntime::ValidatedCpuOnly
        }

        fn embed_tokens_for_stage(
            &self,
            tokens: &[u32],
            stream_w: usize,
        ) -> Result<Vec<f32>, String> {
            let mut out = vec![0.0_f32; tokens.len() * stream_w];
            embed_tokens_typed(self.contract, self.weights, tokens, &mut out)?;
            Ok(out)
        }

        fn forward_layer_range(
            &self,
            _seq_id: u32,
            start_pos: usize,
            layer_range: Range<usize>,
            hidden_io: &mut [f32],
            batch_tokens: usize,
            _ple_rows: Option<&[f32]>,
            _vram_cache_fraction: f32,
            compute_lm_head: bool,
            logits_out: Option<&mut Vec<f32>>,
            _telemetry: Option<&EngineTelemetry>,
        ) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            let mut sc = self.scratch.lock().unwrap();
            forward_contract_layer_range(
                self.contract,
                self.weights,
                &mut st,
                &mut sc,
                start_pos,
                layer_range,
                hidden_io,
                batch_tokens,
                compute_lm_head,
                logits_out,
            )
        }

        fn lm_head_for_stage(
            &self,
            hidden: &[f32],
            batch_tokens: usize,
            _stream_w: usize,
            vocab: usize,
        ) -> Result<Vec<f32>, String> {
            let mut sc = self.scratch.lock().unwrap();
            let mut out = vec![0.0_f32; batch_tokens * vocab];
            lm_head_typed(self.contract, self.weights, &mut sc, hidden, batch_tokens, &mut out)?;
            Ok(out)
        }
    }

    fn build_synthetic_mla_contract(
        n_layer: usize,
    ) -> (ValidatedModelContract, SyntheticMlaWeights) {
        let d_emb = 32usize;
        let vocab_size = 64usize;
        let n_head = 2usize;
        let q_lora_rank = 16usize;
        let kv_lora_rank = 16usize;
        let nope = 8usize;
        let rope_dim = 8usize;
        let v_head_dim = 8usize;
        let ffn_dim = 48usize;

        let mut w = SyntheticMlaWeights::new();
        let tok_embd = w.push_tensor(vec![d_emb as u64, vocab_size as u64], 1, 0.2);
        let output_norm = w.push_ones(d_emb);
        let lm_head = w.push_tensor(vec![d_emb as u64, vocab_size as u64], 2, 0.2);

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let s = (il as u64 + 1) * 100;
            let attn_norm = w.push_ones(d_emb);
            let ffn_norm = w.push_ones(d_emb);
            let q_a = w.push_tensor(vec![d_emb as u64, q_lora_rank as u64], s + 1, 0.15);
            let q_a_norm = w.push_ones(q_lora_rank);
            let q_b = w.push_tensor(
                vec![q_lora_rank as u64, (n_head * (nope + rope_dim)) as u64],
                s + 2,
                0.15,
            );
            let kv_a_mqa =
                w.push_tensor(vec![d_emb as u64, (kv_lora_rank + rope_dim) as u64], s + 3, 0.15);
            let kv_a_norm = w.push_ones(kv_lora_rank);
            let k_b = w.push_tensor(
                vec![nope as u64, kv_lora_rank as u64, n_head as u64],
                s + 4,
                0.15,
            );
            let v_b = w.push_tensor(
                vec![kv_lora_rank as u64, v_head_dim as u64, n_head as u64],
                s + 5,
                0.15,
            );
            let wo = w.push_tensor(vec![(n_head * v_head_dim) as u64, d_emb as u64], s + 6, 0.15);
            let fg = w.push_tensor(vec![d_emb as u64, ffn_dim as u64], s + 7, 0.15);
            let fu = w.push_tensor(vec![d_emb as u64, ffn_dim as u64], s + 8, 0.15);
            let fd = w.push_tensor(vec![ffn_dim as u64, d_emb as u64], s + 9, 0.15);

            layers.push(ValidatedLayerContract {
                layer_idx: il,
                attn_norm,
                attn_norm_spec: NormSpec {
                    eps: 1e-6,
                    weight_offset: 0.0,
                },
                attn_norm_kind: NormKind::RmsNorm {
                    eps: 1e-6,
                    weight_offset: 0.0,
                },
                ffn_norm,
                ffn_norm_spec: NormSpec {
                    eps: 1e-6,
                    weight_offset: 0.0,
                },
                ffn_norm_kind: NormKind::RmsNorm {
                    eps: 1e-6,
                    weight_offset: 0.0,
                },
                post_norm: PostNormMode::PreNormOnly,
                mixer: ValidatedMixer::Mla(MlaLayerBinding {
                    n_head,
                    kv_lora_rank,
                    qk_nope_head_dim: nope,
                    rope_dim,
                    v_head_dim,
                    attn_scale: 1.0 / ((nope + rope_dim) as f32).sqrt(),
                    rope: RopeSpec {
                        pairing: RopePairing::Normal,
                        rope_dim,
                        rope_offset: 0,
                        freq_base: 10000.0,
                        scaling: RopeScaling::None,
                        nope_temp_scale: 0.0,
                        nope_floor_scale: 0.0,
                        is_inverse: false,
                    },
                    q_proj: MlaQueryBinding::LoRa {
                        q_a,
                        q_a_norm,
                        q_b,
                        q_lora_rank,
                    },
                    kv_a_mqa,
                    kv_a_norm,
                    kv_up: MlaKvUpBinding::Split3D {
                        k_b,
                        v_b,
                        k_b_cols_is_nope: true,
                        v_b_cols_is_lora: true,
                    },
                    wo,
                    csa2: None,
                }),
                ffn: ValidatedFfn::Dense {
                    binding: DenseFfnBinding::Split {
                        gate: fg,
                        up: fu,
                        down: fd,
                        ffn_dim,
                    },
                    swiglu_clamp: 0.0,
                },
                ffn_activation: FfnActivationKind::SwiGlu,
                ffn_gate_bias: None,
                ffn_up_bias: None,
                ffn_down_bias: None,
            });
        }

        let tensors: Vec<BoundTensor> = w
            .tensors
            .iter()
            .enumerate()
            .map(|(idx, (dims, _))| BoundTensor {
                id: TensorId(idx as u32),
                name: format!("t{idx}"),
                dims: dims.clone(),
                ggml_type: 0,
                quant: QuantFormat::F32,
                shard_idx: 0,
                rel_offset: 0,
            })
            .collect();

        let contract = ValidatedModelContract {
            arch: ModelArchKind::DeepSeek,
            raw_arch_name: "deepseek2".to_string(),
            vocab_size,
            d_emb,
            n_layer,
            context_length: 128,
            embd_scale: 1.0,
            embd_unweighted_rms_norm: false,
            rms_eps: 1e-6,
            norm_weight_offset: 0.0,
            dsv41_hc_mult: None,
            dsv41_hc_sinkhorn_iters: 0,
            dsv41_hc_eps: 0.0,
            dsv41_engram: None,
            tok_embd,
            per_layer_tok_embd: None,
            output_norm,
            output_norm_spec: NormSpec {
                eps: 1e-6,
                weight_offset: 0.0,
            },
            output_norm_kind: NormKind::RmsNorm {
                eps: 1e-6,
                weight_offset: 0.0,
            },
            lm_head,
            logit_scale: 1.0,
            final_logit_softcap: 0.0,
            layers,
            tensors,
            eog_tokens: Vec::new(),
            contract_digest: [0xAB; 32],
        };
        (contract, w)
    }

    #[test]
    fn mla_two_stage_distributed_dispatch_matches_single_stage_exact_parity() {
        let n_layer = 4usize;
        let mid = n_layer / 2;
        let (contract, weights) = build_synthetic_mla_contract(n_layer);
        let d_emb = contract.d_emb;
        let vocab = contract.vocab_size;

        // Reference single-stage execution across [0..4)
        let mut ref_state = CpuTypedState::new(&contract, 64);
        let mut ref_scratch = CpuTypedScratch::new(&contract, 64);
        let prompt = [3u32, 11, 27];
        let decode_tok = 42u32;

        let mut ref_prefill_logits = vec![0.0_f32; prompt.len() * vocab];
        for (pos, &tok) in prompt.iter().enumerate() {
            forward_token_typed(
                &contract,
                &weights,
                &mut ref_state,
                &mut ref_scratch,
                tok,
                pos,
                &mut ref_prefill_logits[pos * vocab..(pos + 1) * vocab],
                None,
            )
            .expect("ref prefill");
        }
        let mut ref_decode_logits = vec![0.0_f32; vocab];
        forward_token_typed(
            &contract,
            &weights,
            &mut ref_state,
            &mut ref_scratch,
            decode_tok,
            prompt.len(),
            &mut ref_decode_logits,
            None,
        )
        .expect("ref decode");

        // Two-stage distributed execution: coordinator [0..mid) + worker [mid..n_layer)
        let stage0 = StageMlaBackend::new(&contract, &weights, 0..mid, 64);
        let stage1 = StageMlaBackend::new(&contract, &weights, mid..n_layer, 64);
        assert!(stage0.active_stage_runtime().is_validated());
        assert_eq!(stage0.active_stage_runtime().as_str(), "validated-cpu-only");

        // Prefill chunk across both stages via stage_dispatch::forward_layer_range
        let mut hidden = stage0
            .embed_tokens_for_stage(&prompt, d_emb)
            .expect("stage0 embed");
        forward_layer_range(
            &stage0,
            1,
            0,
            0..mid,
            &mut hidden,
            prompt.len(),
            None,
            1.0,
            false,
            None,
            None,
        )
        .expect("stage0 prefill [0..mid) must not hit forward.rs:17521");
        let mut dist_prefill_logits = Vec::new();
        forward_layer_range(
            &stage1,
            1,
            0,
            mid..n_layer,
            &mut hidden,
            prompt.len(),
            None,
            1.0,
            true,
            Some(&mut dist_prefill_logits),
            None,
        )
        .expect("stage1 prefill [mid..n_layer) must not hit forward.rs:17521");

        let (li_pre, cos_pre) = compare_logits_parity(&dist_prefill_logits, &ref_prefill_logits);
        assert!(
            li_pre <= 1e-6 && cos_pre >= 0.999999,
            "MLA 2-stage prefill parity mismatch: l_inf={li_pre} cos={cos_pre}"
        );

        // Single-token decode step across both stages
        let mut dec_hidden = stage0
            .embed_tokens_for_stage(&[decode_tok], d_emb)
            .expect("stage0 decode embed");
        forward_layer_range(
            &stage0,
            1,
            prompt.len(),
            0..mid,
            &mut dec_hidden,
            1,
            None,
            1.0,
            false,
            None,
            None,
        )
        .expect("stage0 decode");
        forward_layer_range(
            &stage1,
            1,
            prompt.len(),
            mid..n_layer,
            &mut dec_hidden,
            1,
            None,
            1.0,
            false,
            None,
            None,
        )
        .expect("stage1 decode");
        let dist_decode_logits = stage1
            .lm_head_for_stage(&dec_hidden, 1, d_emb, vocab)
            .expect("stage1 lm_head");

        let (li_dec, cos_dec) = compare_logits_parity(&dist_decode_logits, &ref_decode_logits);
        assert!(
            li_dec <= 1e-6 && cos_dec >= 0.999999,
            "MLA 2-stage decode parity mismatch: l_inf={li_dec} cos={cos_dec}"
        );
    }
}
