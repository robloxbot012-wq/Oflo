//! Zero-overhead differential parity tap instrumentation (`T0..T6`) for comparing `oflo-engine`
//! stage-by-stage against external `llama.cpp` or across CPU/GPU/Cluster backends.
//!
//! When `sink` is `None` (all production paths), [`emit_parity_tap`] compiles down to a single
//! untaken branch with zero heap allocations, zero string formatting, and zero copy overhead.

/// Ordered inference pipeline tap stages (`T0..T6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ParityStage {
    /// `T0`: Token IDs & sequence positions after prompt formatting and tokenization.
    T0Tokens = 0,
    /// `T1`: Post-embedding hidden state (after Gemma `embd_scale`, Muse-Glimmer unweighted
    /// RMSNorm, or DeepSeek-V4.1 `hc_init`).
    T1Embedding = 1,
    /// `T2`: Post-RMSNorm hidden state entering attention (`sublayer=0`) or FFN (`sublayer=1`).
    T2PostNorm = 2,
    /// `T3`: Attention / SSM intermediates (`q`, `k`, `v`, `attn_out`, `attn_derope`, `attn_o_proj`).
    T3Attention = 3,
    /// `T4`: MoE router logits, canonical selected `(expert_id, weight)` pairs, and MoE/shared FFN outputs.
    T4MoeRouter = 4,
    /// `T5`: Residual stream exiting transformer block `layer_idx` (`l_out`).
    T5LayerOut = 5,
    /// `T6`: Final norm (`result_norm`) and final vocabulary logits (`result_output`, post softcap).
    T6Logits = 6,
}

/// Borrowed event delivered synchronously to a [`ParityTapSink`].
#[derive(Debug, Clone, Copy)]
pub struct ParityTapEvent<'a> {
    pub stage: ParityStage,
    pub layer_idx: Option<usize>,
    pub name: &'static str,
    pub pos: usize,
    pub values: &'a [f32],
    pub token_ids: Option<&'a [u32]>,
    pub routed: Option<&'a [(usize, f32)]>,
}

/// Zero-overhead observer trait implemented by `oflo-bench` parity harnesses and unit tests.
pub trait ParityTapSink {
    /// Fast filter checked before gathering or copying tap values.
    #[inline]
    fn is_interested(&self, _stage: ParityStage, _layer_idx: Option<usize>) -> bool {
        true
    }

    /// Receives a borrowed tensor slice / routing trace at a pipeline stage.
    fn on_event(&mut self, event: ParityTapEvent<'_>);
}

/// Emits a float tensor tap iff `sink` is `Some` and interested in `(stage, layer_idx)`.
#[inline(always)]
pub fn emit_parity_tap(
    sink: &mut Option<&mut dyn ParityTapSink>,
    stage: ParityStage,
    layer_idx: Option<usize>,
    name: &'static str,
    pos: usize,
    values: &[f32],
) {
    if let Some(s) = sink.as_deref_mut() {
        if s.is_interested(stage, layer_idx) {
            s.on_event(ParityTapEvent {
                stage,
                layer_idx,
                name,
                pos,
                values,
                token_ids: None,
                routed: None,
            });
        }
    }
}

/// Emits a `T0` token-ID tap iff `sink` is `Some` and interested in `T0Tokens`.
#[inline(always)]
pub fn emit_token_tap(
    sink: &mut Option<&mut dyn ParityTapSink>,
    pos: usize,
    token_ids: &[u32],
) {
    if let Some(s) = sink.as_deref_mut() {
        if s.is_interested(ParityStage::T0Tokens, None) {
            s.on_event(ParityTapEvent {
                stage: ParityStage::T0Tokens,
                layer_idx: None,
                name: "tokens",
                pos,
                values: &[],
                token_ids: Some(token_ids),
                routed: None,
            });
        }
    }
}

/// Emits a `T4` MoE router tap carrying both router logits and canonical selected experts.
#[inline(always)]
pub fn emit_moe_router_tap(
    sink: &mut Option<&mut dyn ParityTapSink>,
    layer_idx: usize,
    pos: usize,
    router_logits: &[f32],
    routed: &[(usize, f32)],
) {
    if let Some(s) = sink.as_deref_mut() {
        if s.is_interested(ParityStage::T4MoeRouter, Some(layer_idx)) {
            s.on_event(ParityTapEvent {
                stage: ParityStage::T4MoeRouter,
                layer_idx: Some(layer_idx),
                name: "moe_router",
                pos,
                values: router_logits,
                token_ids: None,
                routed: Some(routed),
            });
        }
    }
}

/// Owned snapshot of one recorded parity tap event.
#[derive(Debug, Clone)]
pub struct RecordedTap {
    pub stage: ParityStage,
    pub layer_idx: Option<usize>,
    pub name: &'static str,
    pub pos: usize,
    pub values: Vec<f32>,
    pub token_ids: Option<Vec<u32>>,
    pub routed: Option<Vec<(usize, f32)>>,
}

/// Simple in-memory [`ParityTapSink`] for unit tests and differential parity diagnostics.
#[derive(Debug, Default, Clone)]
pub struct RecordingParityTapSink {
    pub stage_mask: u8,
    pub events: Vec<RecordedTap>,
}

impl RecordingParityTapSink {
    /// Records all stages `T0..T6`.
    pub fn all() -> Self {
        Self {
            stage_mask: 0x7F,
            events: Vec::new(),
        }
    }

    /// Records only stages selected by `stages`.
    pub fn for_stages(stages: &[ParityStage]) -> Self {
        let mut mask = 0u8;
        for &st in stages {
            mask |= 1u8 << (st as u8);
        }
        Self {
            stage_mask: mask,
            events: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.events.clear();
    }

    pub fn find(&self, stage: ParityStage, layer_idx: Option<usize>, name: &str) -> Option<&RecordedTap> {
        self.events
            .iter()
            .find(|e| e.stage == stage && e.layer_idx == layer_idx && e.name == name)
    }
}

impl ParityTapSink for RecordingParityTapSink {
    #[inline]
    fn is_interested(&self, stage: ParityStage, _layer_idx: Option<usize>) -> bool {
        (self.stage_mask & (1u8 << (stage as u8))) != 0
    }

    fn on_event(&mut self, event: ParityTapEvent<'_>) {
        self.events.push(RecordedTap {
            stage: event.stage,
            layer_idx: event.layer_idx,
            name: event.name,
            pos: event.pos,
            values: event.values.to_vec(),
            token_ids: event.token_ids.map(|s| s.to_vec()),
            routed: event.routed.map(|s| s.to_vec()),
        });
    }
}

/// Quantitative comparison metrics between two FP32 stage tensors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageParityMetrics {
    pub len: usize,
    pub max_abs_err: f32,
    pub mean_abs_err: f32,
    pub cosine_sim: f64,
    pub l2_rel_err: f64,
    pub has_non_finite: bool,
}

/// Computes `L_inf`, mean absolute error, cosine similarity, and relative L2 error between two
/// equal-length FP32 stage tensors.
pub fn compare_stage_tensors(a: &[f32], b: &[f32]) -> StageParityMetrics {
    let len = a.len().min(b.len());
    if len == 0 {
        return StageParityMetrics {
            len: 0,
            max_abs_err: 0.0,
            mean_abs_err: 0.0,
            cosine_sim: 1.0,
            l2_rel_err: 0.0,
            has_non_finite: false,
        };
    }
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    let mut diff_sq = 0.0_f64;
    let mut has_non_finite = false;

    for i in 0..len {
        let va = a[i];
        let vb = b[i];
        if !va.is_finite() || !vb.is_finite() {
            has_non_finite = true;
            continue;
        }
        let d = (va - vb).abs();
        if d > max_abs {
            max_abs = d;
        }
        let fa = va as f64;
        let fb = vb as f64;
        let fd = fa - fb;
        sum_abs += fd.abs();
        dot += fa * fb;
        norm_a += fa * fa;
        norm_b += fb * fb;
        diff_sq += fd * fd;
    }

    let denom = (norm_a * norm_b).sqrt();
    let cosine_sim = if denom > 0.0 {
        (dot / denom).clamp(-1.0, 1.0)
    } else if diff_sq == 0.0 {
        1.0
    } else {
        0.0
    };
    let ref_norm = norm_b.sqrt();
    let l2_rel_err = if ref_norm > 0.0 {
        diff_sq.sqrt() / ref_norm
    } else {
        diff_sq.sqrt()
    };

    StageParityMetrics {
        len,
        max_abs_err: max_abs,
        mean_abs_err: (sum_abs / (len as f64)) as f32,
        cosine_sim,
        l2_rel_err,
        has_non_finite,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn none_sink_is_noop_and_recording_sink_filters_stages() {
        let mut none_sink: Option<&mut dyn ParityTapSink> = None;
        emit_parity_tap(&mut none_sink, ParityStage::T1Embedding, None, "emb", 0, &[1.0, 2.0]);

        let mut rec = RecordingParityTapSink::for_stages(&[ParityStage::T4MoeRouter, ParityStage::T6Logits]);
        {
            let mut s: Option<&mut dyn ParityTapSink> = Some(&mut rec);
            emit_parity_tap(&mut s, ParityStage::T1Embedding, None, "emb", 0, &[1.0]);
            emit_moe_router_tap(&mut s, 3, 7, &[0.1, 0.9], &[(1, 1.5)]);
            emit_parity_tap(&mut s, ParityStage::T6Logits, None, "result_output", 7, &[2.0, -1.0]);
        }
        assert_eq!(rec.events.len(), 2);
        assert_eq!(rec.events[0].stage, ParityStage::T4MoeRouter);
        assert_eq!(rec.events[0].layer_idx, Some(3));
        assert_eq!(rec.events[0].routed.as_deref(), Some(&[(1, 1.5)][..]));
        assert!(rec.find(ParityStage::T6Logits, None, "result_output").is_some());

        let m = compare_stage_tensors(&[1.0, 2.0, 3.0], &[1.0, 2.001, 3.0]);
        assert!(m.max_abs_err <= 1.1e-3);
        assert!(m.cosine_sim > 0.999999);
        assert!(!m.has_non_finite);
    }
}
