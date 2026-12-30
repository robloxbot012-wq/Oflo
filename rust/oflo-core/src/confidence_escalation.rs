//! Logit-confidence early cloud escalation (`< 50 ms` first-token entropy & margin probe).
//!
//! Because `oflo-engine` exposes full-vocabulary FP32 logits in-process at zero HTTP cost,
//! `jstack-router` can inspect Shannon entropy (bits) and top-1/top-2 probability margin
//! across the first few generated tokens. If the local model is clearly uncertain on a hard
//! reasoning turn, generation aborts within `< 50 ms` and records an escalation entry in
//! [`crate::routing::EscalationTracker`] so the request routes immediately to cloud.

use crate::routing::EscalationTracker;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConfidenceProbeConfig {
    pub max_probe_tokens: usize,
    pub max_probe_elapsed_ms: u64,
    pub entropy_bits_threshold: f32,
    pub min_top1_top2_margin: f32,
    pub min_consecutive_uncertain: usize,
    pub enabled: bool,
}

impl Default for ConfidenceProbeConfig {
    fn default() -> Self {
        Self {
            max_probe_tokens: 4,
            max_probe_elapsed_ms: 50,
            entropy_bits_threshold: 3.5,
            min_top1_top2_margin: 0.12,
            min_consecutive_uncertain: 2,
            enabled: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LogitConfidenceSample {
    pub entropy_bits: f32,
    pub top1_prob: f32,
    pub top2_prob: f32,
    pub top1_top2_margin: f32,
    pub top1_token_id: u32,
    pub numeric_invalid: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum EarlyEscalationVerdict {
    ContinueLocal,
    CommitLocal,
    EscalateToCloud {
        reason: String,
        mean_entropy_bits: f32,
        min_margin: f32,
        probe_tokens: usize,
        elapsed_ms: u64,
    },
}

/// Zero-allocation two-pass numerically stable softmax over full-vocab FP32 logits.
///
/// Computes exact Shannon entropy in bits (`H = -sum(p * log2(p))`) and top-1/top-2
/// probability margin without allocating any temporary vector. Guards cleanly against
/// empty slices, NaN, or non-finite values.
pub fn compute_logit_confidence(logits: &[f32]) -> LogitConfidenceSample {
    if logits.is_empty() {
        return LogitConfidenceSample {
            entropy_bits: f32::INFINITY,
            top1_prob: 0.0,
            top2_prob: 0.0,
            top1_top2_margin: 0.0,
            top1_token_id: 0,
            numeric_invalid: true,
        };
    }

    let mut max_val = f32::NEG_INFINITY;
    let mut top1_idx: usize = 0;
    let mut top2_val = f32::NEG_INFINITY;

    for (i, &x) in logits.iter().enumerate() {
        if !x.is_finite() {
            return LogitConfidenceSample {
                entropy_bits: f32::INFINITY,
                top1_prob: 0.0,
                top2_prob: 0.0,
                top1_top2_margin: 0.0,
                top1_token_id: 0,
                numeric_invalid: true,
            };
        }
        if x > max_val {
            top2_val = max_val;
            max_val = x;
            top1_idx = i;
        } else if x > top2_val {
            top2_val = x;
        }
    }

    // Pass 2: sum exp(x - max) and sum (x - max) * exp(x - max) in f64 for precision.
    // Note: H_nats = ln(Z) - (1 / Z) * sum((x - max) * exp(x - max)), H_bits = H_nats / ln(2).
    let max_f64 = max_val as f64;
    let mut sum_exp = 0.0_f64;
    let mut sum_shifted_exp = 0.0_f64;
    for &x in logits {
        let shifted = (x as f64) - max_f64;
        let e = shifted.exp();
        sum_exp += e;
        sum_shifted_exp += shifted * e;
    }

    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return LogitConfidenceSample {
            entropy_bits: f32::INFINITY,
            top1_prob: 0.0,
            top2_prob: 0.0,
            top1_top2_margin: 0.0,
            top1_token_id: top1_idx as u32,
            numeric_invalid: true,
        };
    }

    let inv_z = 1.0_f64 / sum_exp;
    let top1_prob = (inv_z).clamp(0.0, 1.0) as f32;
    let top2_prob = if logits.len() >= 2 && top2_val.is_finite() {
        (((top2_val as f64) - max_f64).exp() * inv_z).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let h_nats = (sum_exp.ln() - (sum_shifted_exp * inv_z)).max(0.0);
    let entropy_bits = (h_nats * std::f64::consts::LOG2_E) as f32;

    LogitConfidenceSample {
        entropy_bits,
        top1_prob,
        top2_prob,
        top1_top2_margin: (top1_prob - top2_prob).max(0.0),
        top1_token_id: top1_idx as u32,
        numeric_invalid: false,
    }
}

/// Stateful per-request early-exit probe evaluating the first `1..=max_probe_tokens` tokens.
#[derive(Debug, Clone)]
pub struct ConfidenceEscalationProbe {
    cfg: ConfidenceProbeConfig,
    tokens_seen: usize,
    consecutive_uncertain: usize,
    entropy_sum: f32,
    min_margin: f32,
    committed: bool,
}

impl ConfidenceEscalationProbe {
    pub fn new(cfg: ConfidenceProbeConfig) -> Self {
        Self {
            cfg,
            tokens_seen: 0,
            consecutive_uncertain: 0,
            entropy_sum: 0.0,
            min_margin: 1.0,
            committed: false,
        }
    }

    pub fn observe_logits(&mut self, logits: &[f32], elapsed_ms: u64) -> EarlyEscalationVerdict {
        let sample = compute_logit_confidence(logits);
        self.observe_sample(sample, elapsed_ms)
    }

    pub fn observe_sample(
        &mut self,
        sample: LogitConfidenceSample,
        elapsed_ms: u64,
    ) -> EarlyEscalationVerdict {
        if !self.cfg.enabled || self.committed {
            return EarlyEscalationVerdict::CommitLocal;
        }

        self.tokens_seen = self.tokens_seen.saturating_add(1);
        if sample.numeric_invalid {
            return EarlyEscalationVerdict::EscalateToCloud {
                reason: "invalid_or_nan_logits".to_string(),
                mean_entropy_bits: f32::INFINITY,
                min_margin: 0.0,
                probe_tokens: self.tokens_seen,
                elapsed_ms,
            };
        }

        self.entropy_sum += sample.entropy_bits;
        self.min_margin = self.min_margin.min(sample.top1_top2_margin);

        let is_uncertain = sample.entropy_bits >= self.cfg.entropy_bits_threshold
            && sample.top1_top2_margin <= self.cfg.min_top1_top2_margin;

        if is_uncertain {
            self.consecutive_uncertain = self.consecutive_uncertain.saturating_add(1);
        } else {
            self.consecutive_uncertain = 0;
        }

        let mean_entropy = self.entropy_sum / (self.tokens_seen as f32);
        let min_consec = self.cfg.min_consecutive_uncertain.max(1);

        if self.consecutive_uncertain >= min_consec {
            return EarlyEscalationVerdict::EscalateToCloud {
                reason: format!(
                    "low_logit_confidence(H={:.2}b >= {:.2}b, margin={:.3} <= {:.3}, {} tok in {}ms)",
                    mean_entropy,
                    self.cfg.entropy_bits_threshold,
                    self.min_margin,
                    self.cfg.min_top1_top2_margin,
                    self.tokens_seen,
                    elapsed_ms
                ),
                mean_entropy_bits: mean_entropy,
                min_margin: self.min_margin,
                probe_tokens: self.tokens_seen,
                elapsed_ms,
            };
        }

        if self.tokens_seen >= self.cfg.max_probe_tokens.max(1)
            || elapsed_ms >= self.cfg.max_probe_elapsed_ms
        {
            self.committed = true;
            return EarlyEscalationVerdict::CommitLocal;
        }

        EarlyEscalationVerdict::ContinueLocal
    }

    /// Observes logits and automatically records an escalation into [`EscalationTracker`]
    /// when `EscalateToCloud` triggers so retries bypass local execution immediately.
    pub fn observe_and_record(
        &mut self,
        logits: &[f32],
        elapsed_ms: u64,
        tracker: &EscalationTracker,
        chat_id: &str,
        task_key: &str,
    ) -> EarlyEscalationVerdict {
        let verdict = self.observe_logits(logits, elapsed_ms);
        if let EarlyEscalationVerdict::EscalateToCloud {
            mean_entropy_bits, ..
        } = &verdict
        {
            let _ = tracker.record_low_confidence_escalation(chat_id, task_key, *mean_entropy_bits);
        }
        verdict
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn sharp_confident_logits_commit_local() {
        let mut logits = vec![-6.0_f32; 1024];
        logits[42] = 9.0;
        let sample = compute_logit_confidence(&logits);
        assert!(!sample.numeric_invalid);
        assert_eq!(sample.top1_token_id, 42);
        assert!(sample.top1_prob > 0.99);
        assert!(sample.top1_top2_margin > 0.98);
        assert!(sample.entropy_bits < 0.1);

        let mut probe = ConfidenceEscalationProbe::new(ConfidenceProbeConfig::default());
        assert_eq!(
            probe.observe_logits(&logits, 8),
            EarlyEscalationVerdict::ContinueLocal
        );
        assert_eq!(
            probe.observe_logits(&logits, 16),
            EarlyEscalationVerdict::ContinueLocal
        );
        assert_eq!(
            probe.observe_logits(&logits, 24),
            EarlyEscalationVerdict::ContinueLocal
        );
        assert_eq!(
            probe.observe_logits(&logits, 32),
            EarlyEscalationVerdict::CommitLocal
        );
    }

    #[test]
    fn flat_uncertain_logits_escalate_within_50ms_and_update_tracker() {
        // Uniform logits over 256 tokens => H = log2(256) = 8.0 bits, margin = 0.0.
        let logits = vec![0.0_f32; 256];
        let sample = compute_logit_confidence(&logits);
        assert!(!sample.numeric_invalid);
        assert!((sample.entropy_bits - 8.0).abs() < 1e-3);
        assert!(sample.top1_top2_margin < 1e-5);

        let tmp = TempDir::new().expect("tempdir");
        let tracker = EscalationTracker::new(tmp.path());
        let mut probe = ConfidenceEscalationProbe::new(ConfidenceProbeConfig::default());

        assert_eq!(
            probe.observe_and_record(&logits, 12, &tracker, "chat-1", "hard-arch"),
            EarlyEscalationVerdict::ContinueLocal
        );
        let v2 = probe.observe_and_record(&logits, 24, &tracker, "chat-1", "hard-arch");
        assert!(matches!(
            v2,
            EarlyEscalationVerdict::EscalateToCloud {
                probe_tokens: 2,
                elapsed_ms: 24,
                ..
            }
        ));
        assert!(tracker.is_escalated("chat-1", "hard-arch"));
    }

    #[test]
    fn empty_and_nan_logits_are_safe_and_escalate() {
        let empty = compute_logit_confidence(&[]);
        assert!(empty.numeric_invalid);

        let nan_sample = compute_logit_confidence(&[1.0, f32::NAN, 0.5]);
        assert!(nan_sample.numeric_invalid);

        let mut probe = ConfidenceEscalationProbe::new(ConfidenceProbeConfig::default());
        let verdict = probe.observe_logits(&[1.0, f32::INFINITY], 5);
        assert!(matches!(
            verdict,
            EarlyEscalationVerdict::EscalateToCloud { .. }
        ));
    }
}
