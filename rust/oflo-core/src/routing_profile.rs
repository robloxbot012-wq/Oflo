use crate::models::{ActiveModelSelection, SlotConfig, VramFitStatus};
use crate::routing::{has_hard_reasoning_keywords, is_high_risk_path, TaskTier};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Multi-domain 13-class task taxonomy spanning coding, tool use, math, and graduate reasoning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskClass {
    DeterministicZeroLlm,
    ContextCompression,
    ScopedCodeRead,
    BoilerplateAndDocs,
    TestAndLintLoop,
    LocalizedVerifiedEdit,
    SingleFileReview,
    RoutineMathAndQa,
    MultiFileRefactor,
    AmbiguousDebugging,
    ArchitectureAndDesign,
    ConcurrencyAndSecurity,
    FrontierMathAndReasoning,
}

impl TaskClass {
    pub const ALL: [TaskClass; 13] = [
        TaskClass::DeterministicZeroLlm,
        TaskClass::ContextCompression,
        TaskClass::ScopedCodeRead,
        TaskClass::BoilerplateAndDocs,
        TaskClass::TestAndLintLoop,
        TaskClass::LocalizedVerifiedEdit,
        TaskClass::SingleFileReview,
        TaskClass::RoutineMathAndQa,
        TaskClass::MultiFileRefactor,
        TaskClass::AmbiguousDebugging,
        TaskClass::ArchitectureAndDesign,
        TaskClass::ConcurrencyAndSecurity,
        TaskClass::FrontierMathAndReasoning,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            TaskClass::DeterministicZeroLlm => "deterministic_zero_llm",
            TaskClass::ContextCompression => "context_compression",
            TaskClass::ScopedCodeRead => "scoped_code_read",
            TaskClass::BoilerplateAndDocs => "boilerplate_and_docs",
            TaskClass::TestAndLintLoop => "test_and_lint_loop",
            TaskClass::LocalizedVerifiedEdit => "localized_verified_edit",
            TaskClass::SingleFileReview => "single_file_review",
            TaskClass::RoutineMathAndQa => "routine_math_and_qa",
            TaskClass::MultiFileRefactor => "multi_file_refactor",
            TaskClass::AmbiguousDebugging => "ambiguous_debugging",
            TaskClass::ArchitectureAndDesign => "architecture_and_design",
            TaskClass::ConcurrencyAndSecurity => "concurrency_and_security",
            TaskClass::FrontierMathAndReasoning => "frontier_math_and_reasoning",
        }
    }

    /// Hard frontier-only classes that MUST always remain on Cloud across every routing mode.
    pub fn is_hard_cloud_only(self) -> bool {
        matches!(
            self,
            TaskClass::ArchitectureAndDesign
                | TaskClass::ConcurrencyAndSecurity
                | TaskClass::FrontierMathAndReasoning
        )
    }

    /// Classes eligible for AutoMix verifier uplift behind deterministic verification oracles.
    pub fn is_verifiable(self) -> bool {
        matches!(
            self,
            TaskClass::TestAndLintLoop
                | TaskClass::LocalizedVerifiedEdit
                | TaskClass::ScopedCodeRead
                | TaskClass::RoutineMathAndQa
        )
    }

    /// Maps the 13-class taxonomy back to the legacy 5-tier scale for backward compatibility.
    pub fn to_legacy_tier(self) -> TaskTier {
        match self {
            TaskClass::DeterministicZeroLlm => TaskTier::Trivial,
            TaskClass::ContextCompression => TaskTier::Easy,
            TaskClass::ScopedCodeRead
            | TaskClass::BoilerplateAndDocs
            | TaskClass::TestAndLintLoop
            | TaskClass::LocalizedVerifiedEdit
            | TaskClass::SingleFileReview
            | TaskClass::RoutineMathAndQa => TaskTier::Routine,
            TaskClass::MultiFileRefactor => TaskTier::Complex,
            TaskClass::AmbiguousDebugging
            | TaskClass::ArchitectureAndDesign
            | TaskClass::ConcurrencyAndSecurity
            | TaskClass::FrontierMathAndReasoning => TaskTier::Hard,
        }
    }
}

impl std::fmt::Display for TaskClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Unified swarm / subagent classification resolving migration & high-risk contradictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwarmTaskClass {
    TrivialZeroLlm,
    EasyLocal,
    RoutineLocal,
    ComplexLocal,
    HardCloudOnly,
}

impl SwarmTaskClass {
    pub fn is_cloud_only(self) -> bool {
        matches!(self, SwarmTaskClass::HardCloudOnly)
    }

    pub fn to_legacy_tier(self) -> TaskTier {
        match self {
            SwarmTaskClass::TrivialZeroLlm => TaskTier::Trivial,
            SwarmTaskClass::EasyLocal => TaskTier::Easy,
            SwarmTaskClass::RoutineLocal => TaskTier::Routine,
            SwarmTaskClass::ComplexLocal => TaskTier::Complex,
            SwarmTaskClass::HardCloudOnly => TaskTier::Hard,
        }
    }
}

/// Model-agnostic UniRoute-style capability profile derived from active GGUF & slot metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCapabilityProfile {
    pub model_id: String,
    pub model_fingerprint: String,
    pub total_params_b: f64,
    pub active_params_b: f64,
    pub is_moe: bool,
    pub is_instruct: bool,
    pub quant_label: String,
    pub quant_fidelity: f64,
    pub fit_status: VramFitStatus,
    pub fit_factor: f64,
    pub instruct_factor: f64,
    pub breadth_score: f64,
    pub reasoning_score: f64,
    pub effective_kv_tokens: u32,
    pub hybrid_kv_ratio: f64,
    pub prior_by_class: BTreeMap<TaskClass, f64>,
}

struct ClassCurveParams {
    w_breadth: f64,
    w_reason: f64,
    eta_quant: f64,
    bias_b: f64,
}

fn class_curve(class: TaskClass) -> ClassCurveParams {
    match class {
        TaskClass::DeterministicZeroLlm => ClassCurveParams {
            w_breadth: 1.0,
            w_reason: 0.0,
            eta_quant: 0.0,
            bias_b: 5.0,
        },
        TaskClass::ContextCompression => ClassCurveParams {
            w_breadth: 0.85,
            w_reason: 0.15,
            eta_quant: 0.35,
            bias_b: 2.15,
        },
        TaskClass::ScopedCodeRead => ClassCurveParams {
            w_breadth: 0.75,
            w_reason: 0.25,
            eta_quant: 0.50,
            bias_b: 1.45,
        },
        TaskClass::BoilerplateAndDocs => ClassCurveParams {
            w_breadth: 0.80,
            w_reason: 0.20,
            eta_quant: 0.50,
            bias_b: 1.40,
        },
        TaskClass::TestAndLintLoop => ClassCurveParams {
            w_breadth: 0.65,
            w_reason: 0.35,
            eta_quant: 0.65,
            bias_b: 1.40,
        },
        TaskClass::LocalizedVerifiedEdit => ClassCurveParams {
            w_breadth: 0.60,
            w_reason: 0.40,
            eta_quant: 0.75,
            bias_b: 1.25,
        },
        TaskClass::SingleFileReview => ClassCurveParams {
            w_breadth: 0.60,
            w_reason: 0.40,
            eta_quant: 0.75,
            bias_b: 1.15,
        },
        TaskClass::RoutineMathAndQa => ClassCurveParams {
            w_breadth: 0.55,
            w_reason: 0.45,
            eta_quant: 0.75,
            bias_b: 1.35,
        },
        TaskClass::MultiFileRefactor => ClassCurveParams {
            w_breadth: 0.40,
            w_reason: 0.60,
            eta_quant: 0.95,
            bias_b: 0.45,
        },
        TaskClass::AmbiguousDebugging => ClassCurveParams {
            w_breadth: 0.25,
            w_reason: 0.75,
            eta_quant: 1.10,
            bias_b: -0.45,
        },
        TaskClass::ArchitectureAndDesign => ClassCurveParams {
            w_breadth: 0.20,
            w_reason: 0.80,
            eta_quant: 1.20,
            bias_b: -1.00,
        },
        TaskClass::ConcurrencyAndSecurity => ClassCurveParams {
            w_breadth: 0.15,
            w_reason: 0.85,
            eta_quant: 1.25,
            bias_b: -1.15,
        },
        TaskClass::FrontierMathAndReasoning => ClassCurveParams {
            w_breadth: 0.10,
            w_reason: 0.90,
            eta_quant: 1.30,
            bias_b: -1.25,
        },
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Maps quantization strings to fidelity multipliers.
pub fn quant_fidelity_factor(quant: &str) -> f64 {
    let q = quant.trim().to_ascii_uppercase();
    if q.is_empty() {
        return 0.88;
    }
    if q.contains("FP32")
        || q.contains("F32")
        || q.contains("FP16")
        || q.contains("F16")
        || q.contains("BF16")
        || q.contains("Q8_0")
        || q.contains("Q8_K")
        || q == "Q8"
    {
        1.0
    } else if q.contains("Q6_K") || q.contains("Q6") {
        0.98
    } else if q.contains("Q5") {
        0.96
    } else if q.contains("Q4_K_M") || q.contains("Q4_K_L") || q.contains("IQ4_NL") {
        0.93
    } else if q.contains("IQ4_XS")
        || q.contains("Q4_0")
        || q.contains("Q4_1")
        || q.contains("Q4_K_S")
        || q.contains("Q4")
        || q.contains("IQ4")
    {
        0.90
    } else if q.contains("Q3") || q.contains("IQ3") {
        0.81
    } else if q.contains("Q2") || q.contains("IQ2") || q.contains("IQ1") {
        0.66
    } else {
        0.88
    }
}

/// Maps VRAM fit status to a capability reliability factor.
pub fn vram_fit_factor(status: VramFitStatus) -> f64 {
    match status {
        VramFitStatus::FitsVram => 1.0,
        VramFitStatus::ClusterPooled => 0.98,
        VramFitStatus::TightReducedCtx | VramFitStatus::StrataTiered => 0.94,
        VramFitStatus::UnknownHardware => 0.90,
        VramFitStatus::CpuOffloadRisk => 0.85,
    }
}

fn parse_billions_token(raw: &str) -> Option<f64> {
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            let mut saw_dot = false;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || (!saw_dot && bytes[i] == b'.')) {
                if bytes[i] == b'.' {
                    saw_dot = true;
                }
                i += 1;
            }
            if i < bytes.len() && matches!(bytes[i], b'b' | b'B') {
                // Avoid matching active parameter suffix like "-a3b" when looking for total params
                let preceded_by_a = start > 0 && matches!(bytes[start - 1], b'a' | b'A');
                if !preceded_by_a {
                    if let Ok(v) = raw[start..i].parse::<f64>() {
                        if (0.3..=2000.0).contains(&v) {
                            return Some(v);
                        }
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    None
}

fn parse_active_moe_billions(raw: &str) -> Option<f64> {
    let lower = raw.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for idx in 0..bytes.len() {
        if bytes[idx] == b'a' && (idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric()) {
            let start = idx + 1;
            let mut end = start;
            let mut saw_dot = false;
            while end < bytes.len()
                && (bytes[end].is_ascii_digit() || (!saw_dot && bytes[end] == b'.'))
            {
                if bytes[end] == b'.' {
                    saw_dot = true;
                }
                end += 1;
            }
            if end > start && end < bytes.len() && bytes[end] == b'b' {
                if let Ok(v) = lower[start..end].parse::<f64>() {
                    if (0.2..=500.0).contains(&v) {
                        return Some(v);
                    }
                }
            }
        }
    }
    None
}

fn extract_quant_from_tag(tag: &str) -> String {
    let upper = tag.to_ascii_uppercase();
    for pat in [
        "IQ4_XS", "IQ4_NL", "Q4_K_M", "Q4_K_S", "Q4_K_L", "Q4_0", "Q5_K_M", "Q5_K_S", "Q6_K",
        "Q8_0", "FP16", "BF16", "Q3_K_M", "Q3_K_S", "Q2_K", "IQ3_XS", "IQ2_XS",
    ] {
        if upper.contains(pat) {
            return pat.to_string();
        }
    }
    if upper.contains("IQ4XS") {
        return "IQ4_XS".to_string();
    }
    if upper.contains("Q4KM") {
        return "Q4_K_M".to_string();
    }
    String::new()
}

fn compute_fingerprint(
    model_id: &str,
    digest: &str,
    quant: &str,
    effective_kv_tokens: u32,
    fit_status: VramFitStatus,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(model_id.trim().to_ascii_lowercase().as_bytes());
    hasher.update(b"|");
    hasher.update(digest.trim().to_ascii_lowercase().as_bytes());
    hasher.update(b"|");
    hasher.update(quant.trim().to_ascii_uppercase().as_bytes());
    hasher.update(b"|");
    hasher.update(effective_kv_tokens.to_le_bytes());
    hasher.update(b"|");
    hasher.update(format!("{fit_status:?}").as_bytes());
    let full = hex::encode(hasher.finalize());
    full[..16].to_string()
}

impl ModelCapabilityProfile {
    /// Derives a structural capability profile directly from `ActiveModelSelection` + `SlotConfig`
    /// plus an optional live slot KV context cap queried from the active inference engine.
    pub fn from_config(
        active: &ActiveModelSelection,
        slots: &SlotConfig,
        live_slot_ctx_cap: Option<u32>,
    ) -> Self {
        let model_id = if active.tag.trim().is_empty() {
            "unknown-local".to_string()
        } else {
            active.tag.trim().to_string()
        };

        let gguf = active.gguf.as_ref();
        let total_params_b = gguf
            .map(|g| g.param_billions_est)
            .filter(|&p| p > 0.1)
            .or_else(|| parse_billions_token(&active.param_size))
            .or_else(|| parse_billions_token(&active.tag))
            .unwrap_or(8.0);

        let expert_count = gguf.map(|g| g.expert_count).unwrap_or(0);
        let expert_used = gguf.map(|g| g.expert_used_count).unwrap_or(0);
        let tag_active = parse_active_moe_billions(&active.tag)
            .or_else(|| parse_active_moe_billions(&active.param_size));
        let is_moe = active.capabilities.is_moe
            || expert_count > 1
            || tag_active.is_some()
            || active.tag.to_ascii_lowercase().contains("moe")
            || active.tag.to_ascii_lowercase().contains("mixtral");

        // Sparse MoE active parameter formula:
        // P_act = P_tot * min(1.0, 0.08 + 0.92 * used / max(1, experts)) when MoE else P_tot
        let active_params_b = if is_moe {
            if expert_count > 1 && expert_used > 0 {
                let ratio = (0.08 + 0.92 * (expert_used as f64) / (expert_count.max(1) as f64))
                    .min(1.0);
                (total_params_b * ratio).max(0.5)
            } else if let Some(a) = tag_active {
                a.max(total_params_b * 0.08).min(total_params_b)
            } else {
                (total_params_b * 0.20).max(0.5)
            }
        } else {
            total_params_b
        };

        let quant_label = if !active.quant.trim().is_empty() {
            active.quant.trim().to_string()
        } else if let Some(g) = gguf.filter(|g| !g.quantization.trim().is_empty()) {
            g.quantization.trim().to_string()
        } else {
            extract_quant_from_tag(&active.tag)
        };
        let quant_fidelity = quant_fidelity_factor(&quant_label);

        let is_instruct = active.capabilities.is_instruct && !active.capabilities.is_base_model;
        let instruct_factor = if is_instruct { 1.0 } else { 0.55 };
        let fit_status = slots.fit_status;
        let fit_factor = vram_fit_factor(fit_status);

        // Effective per-slot KV cap: never let a hardcoded 131072 override a 4096 slot cap.
        let slot_kv = if slots.kv_per_slot_tokens > 0 {
            Some(slots.kv_per_slot_tokens as u32)
        } else {
            None
        };
        let native_kv = gguf
            .map(|g| g.context_length)
            .filter(|&c| c > 0)
            .or_else(|| (active.native_context_length > 0).then_some(active.native_context_length))
            .map(|c| c as u32);
        let mut effective_kv_tokens = match (live_slot_ctx_cap.filter(|&c| c > 0), slot_kv) {
            (Some(live), Some(slot)) => live.min(slot),
            (Some(live), None) => live,
            (None, Some(slot)) => slot,
            (None, None) => native_kv.unwrap_or(32_768).min(32_768),
        };
        if let Some(n) = native_kv {
            if n >= 2048 {
                effective_kv_tokens = effective_kv_tokens.min(n);
            }
        }
        effective_kv_tokens = effective_kv_tokens.max(512);

        let hybrid_kv_ratio = gguf
            .filter(|g| g.block_count > 0 && g.kv_layer_count > 0)
            .map(|g| ((g.kv_layer_count as f64) / (g.block_count as f64)).clamp(0.1, 1.0))
            .unwrap_or(1.0);

        let breadth_score =
            sigmoid((total_params_b.max(0.5).ln() - 10.0_f64.ln()) / 0.85).clamp(0.15, 0.98);
        let reasoning_score =
            sigmoid((active_params_b.max(0.5).ln() - 7.0_f64.ln()) / 0.85).clamp(0.15, 0.98);

        let mut prior_by_class = BTreeMap::new();
        for class in TaskClass::ALL {
            let p = if class == TaskClass::DeterministicZeroLlm {
                0.99
            } else {
                let c = class_curve(class);
                let raw_cap = c.w_breadth * breadth_score + c.w_reason * reasoning_score;
                let q_eff = (1.0 - c.eta_quant * (1.0 - quant_fidelity)).clamp(0.35, 1.0);
                let logit = c.bias_b + 2.1 * (raw_cap - 0.50);
                (sigmoid(logit) * q_eff * instruct_factor * fit_factor).clamp(0.02, 0.98)
            };
            prior_by_class.insert(class, p);
        }

        let model_fingerprint = compute_fingerprint(
            &model_id,
            &active.digest,
            &quant_label,
            effective_kv_tokens,
            fit_status,
        );

        Self {
            model_id,
            model_fingerprint,
            total_params_b,
            active_params_b,
            is_moe,
            is_instruct,
            quant_label,
            quant_fidelity,
            fit_status,
            fit_factor,
            instruct_factor,
            breadth_score,
            reasoning_score,
            effective_kv_tokens,
            hybrid_kv_ratio,
            prior_by_class,
        }
    }

    /// Healthy baseline 35B-A3B IQ4_XS 32k-slot profile used for backward-compatible callers
    /// that do not supply a live `ActiveModelSelection`.
    pub fn default_healthy_32k() -> Self {
        let active = ActiveModelSelection {
            tag: "qwen4-35b-a3b:iq4xs".to_string(),
            param_size: "35B-A3B".to_string(),
            quant: "IQ4_XS".to_string(),
            native_context_length: 131_072,
            capabilities: crate::models::ModelCapabilityFlags {
                is_instruct: true,
                is_base_model: false,
                is_moe: true,
                ..Default::default()
            },
            ..Default::default()
        };

        let slots = SlotConfig {
            kv_per_slot_tokens: 32_768,
            fit_status: VramFitStatus::FitsVram,
            ..Default::default()
        };

        Self::from_config(&active, &slots, None)
    }

    /// Returns the structural capability prior `p_0(class)` for the given `TaskClass`.
    pub fn prior(&self, class: TaskClass) -> f64 {
        self.prior_by_class
            .get(&class)
            .copied()
            .unwrap_or(if class == TaskClass::DeterministicZeroLlm {
                0.99
            } else {
                0.50
            })
    }
}

/// Tokenizes a shell command while respecting single/double quotes so flag checks never false-match
/// inside commit messages such as `git commit -m "fix -f handling"`.
fn tokenize_shell_unquoted(cmd: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut token_was_quoted = false;

    for ch in cmd.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && !in_single {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            token_was_quoted = true;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            token_was_quoted = true;
            continue;
        }
        if ch.is_whitespace() && !in_single && !in_double {
            if !cur.is_empty() {
                out.push((std::mem::take(&mut cur), token_was_quoted));
                token_was_quoted = false;
            }
            continue;
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        out.push((cur, token_was_quoted));
    }
    out
}

/// Splits a shell command into segments on `;`, `&&`, `||`, `|`, or `\n` outside quotes.
fn split_shell_segments(cmd: &str) -> Vec<String> {
    let mut segs = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if escaped {
            cur.push(ch);
            escaped = false;
            i += 1;
            continue;
        }
        if ch == '\\' && !in_single {
            cur.push(ch);
            escaped = true;
            i += 1;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            cur.push(ch);
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            cur.push(ch);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            if ch == ';' || ch == '\n' {
                let s = cur.trim().to_string();
                if !s.is_empty() {
                    segs.push(s);
                }
                cur.clear();
                i += 1;
                continue;
            }
            if ch == '&' && i + 1 < chars.len() && chars[i + 1] == '&' {
                let s = cur.trim().to_string();
                if !s.is_empty() {
                    segs.push(s);
                }
                cur.clear();
                i += 2;
                continue;
            }
            if ch == '|' {
                let s = cur.trim().to_string();
                if !s.is_empty() {
                    segs.push(s);
                }
                cur.clear();
                i += if i + 1 < chars.len() && chars[i + 1] == '|' {
                    2
                } else {
                    1
                };
                continue;
            }
        }
        cur.push(ch);
        i += 1;
    }
    let s = cur.trim().to_string();
    if !s.is_empty() {
        segs.push(s);
    }
    segs
}

/// Returns the git subcommand and remaining `(token, quoted)` slice if `segment` invokes `git`.
fn parse_git_segment(segment: &str) -> Option<(String, Vec<(String, bool)>)> {
    let toks = tokenize_shell_unquoted(segment);
    if toks.is_empty() {
        return None;
    }
    let first = toks[0].0.to_ascii_lowercase();
    if first == "commit_and_push" {
        return Some(("commit_and_push".to_string(), toks[1..].to_vec()));
    }
    if first != "git" && first != "git.exe" {
        return None;
    }
    // Skip leading global git options like `-C <dir>`, `--git-dir <dir>`, `-c k=v`, `--no-pager`
    let mut i = 1;
    while i < toks.len() {
        let t = toks[i].0.as_str();
        if matches!(t, "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace") {
            i += 2;
            continue;
        }
        if t.starts_with('-') {
            i += 1;
            continue;
        }
        return Some((t.to_ascii_lowercase(), toks[i + 1..].to_vec()));
    }
    None
}

/// Returns `true` when `cmd` contains destructive or force git operations that MUST stay on Cloud:
/// `--force`, `--force-with-lease`, `-f`, `push --delete`, `reset --hard`, `clean -fd`, `filter-branch`, etc.
/// Quoted flags/refspecs (e.g. `git push "--force"`, `git push origin "+main"`, `git reset "--hard"`)
/// are strictly inspected; ONLY `-m`/`--message` argument values are skipped.
pub fn is_destructive_or_force_git(cmd: &str) -> bool {
    for seg in split_shell_segments(cmd) {
        let Some((sub, args)) = parse_git_segment(&seg) else {
            continue;
        };
        if matches!(sub.as_str(), "filter-branch" | "filter-repo") {
            return true;
        }
        let mut skip_next_value = false;
        for (tok, _quoted) in &args {
            if skip_next_value {
                skip_next_value = false;
                continue;
            }
            let lower = tok.to_ascii_lowercase();
            // Skip ONLY message argument values following `-m` / `--message` (and inline `--message=...` / `-m...` / `-am`)
            if matches!(sub.as_str(), "commit" | "tag" | "notes") {
                if lower == "-m" || lower == "--message" {
                    skip_next_value = true;
                    continue;
                }
                if lower.starts_with("--message=") {
                    continue;
                }
                if sub == "commit" && lower.starts_with('-') && !lower.starts_with("--") {
                    if lower.starts_with("-m") && lower.len() > 2 {
                        continue;
                    }
                    if lower.ends_with('m') && !lower[1..].contains('f') {
                        skip_next_value = true;
                        continue;
                    }
                }
            }
            if lower == "--force"
                || lower == "--force-with-lease"
                || lower.starts_with("--force-with-lease=")
                || lower == "--force-if-includes"
                || lower == "-f"
            {
                return true;
            }
            // Combined short flags like `-fd`, `-fx`, `-df`, `-rf` on clean/push/branch/rm
            if lower.starts_with('-')
                && !lower.starts_with("--")
                && lower.len() >= 2
                && lower[1..].contains('f')
                && matches!(
                    sub.as_str(),
                    "push" | "clean" | "branch" | "checkout" | "switch" | "tag" | "rm" | "reset"
                )
            {
                return true;
            }
            if sub == "push"
                && (lower == "--delete"
                    || lower == "-d"
                    || lower.starts_with(':')
                    || lower.starts_with('+'))
            {
                return true;
            }
            if sub == "reset" && (lower == "--hard" || lower == "--merge") {
                return true;
            }
            if sub == "branch" && tok == "-D" {
                return true;
            }
            if sub == "rebase" && (lower == "-i" || lower == "--interactive" || lower == "--onto") {
                return true;
            }
            if sub == "reflog" && (lower == "expire" || lower == "delete") {
                return true;
            }
        }
    }
    false
}

/// Returns `true` for routine non-force `git add` / `git commit` / `git push` / `commit_and_push`
/// commands that should ALWAYS route locally across all modes (`Low`, `Medium`, `Aggressive`).
pub fn is_routine_git_push_or_commit(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty() || is_destructive_or_force_git(trimmed) {
        return false;
    }
    let segs = split_shell_segments(trimmed);
    if segs.is_empty() {
        return false;
    }
    let mut saw_commit_or_push = false;
    for seg in &segs {
        let Some((sub, _args)) = parse_git_segment(seg) else {
            return false;
        };
        match sub.as_str() {
            "add" | "stage" | "commit" | "push" | "commit_and_push" => {
                saw_commit_or_push = true;
            }
            "status" | "diff" | "log" | "branch" | "rev-parse" | "fetch" => {}
            _ => return false,
        }
    }
    saw_commit_or_push
}

/// Returns `true` when a routine git command requires ZERO LLM generation (e.g. plain `git push`,
/// `git add`, `git status`, or `git commit -m "..."` with an explicit message already provided).
pub fn is_git_zero_llm_only(cmd: &str) -> bool {
    if !is_routine_git_push_or_commit(cmd) {
        return false;
    }
    for seg in split_shell_segments(cmd) {
        let Some((sub, args)) = parse_git_segment(&seg) else {
            return false;
        };
        if sub == "commit_and_push" {
            // commit_and_push auto-generates a commit message via LocalGpu (falling back to LocalZeroLlm)
            return false;
        }
        if sub == "commit" {
            let has_explicit_msg = args.iter().any(|(t, quoted)| {
                !*quoted
                    && (t == "-m"
                        || t == "--message"
                        || t.starts_with("--message=")
                        || t == "--no-edit")
            });
            if !has_explicit_msg {
                return false;
            }
        }
    }
    true
}

/// Unified swarm / subagent brief classifier resolving the `migration` contradiction:
/// migrations, security/auth/crypto, concurrency/deadlocks, architecture/design, and frontier
/// competition math/PhD reasoning ALWAYS classify as `SwarmTaskClass::HardCloudOnly`.
pub fn classify_swarm_brief(worker_name: &str, sub_type: &str, brief: &str) -> SwarmTaskClass {
    let combined = format!("{worker_name} {sub_type} {brief}");
    let lower = combined.to_ascii_lowercase();

    // 1. Hard Cloud-Only checks (including ALL migration variants!)
    if has_hard_reasoning_keywords(&lower) || has_frontier_math_or_reasoning_keywords(&lower) {
        return SwarmTaskClass::HardCloudOnly;
    }
    const SWARM_HARD_PATTERNS: &[&str] = &[
        "migration",
        "migrations",
        "migrate db",
        "migrate schema",
        "migrate database",
        "schema change",
        "security",
        "architecture",
        "concurrency",
        "deadlock",
        "race condition",
        "cryptograph",
        "auth",
        "payment",
        "billing",
    ];
    if SWARM_HARD_PATTERNS.iter().any(|p| lower.contains(p)) {
        return SwarmTaskClass::HardCloudOnly;
    }
    // Check explicit file paths mentioned in brief
    for word in brief.split_whitespace() {
        let trimmed =
            word.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ',' | ';' | '(' | ')'));
        if (trimmed.contains('/') || trimmed.contains('\\')) && is_high_risk_path(trimmed) {
            return SwarmTaskClass::HardCloudOnly;
        }
    }

    let st = sub_type.trim().to_ascii_lowercase();
    if matches!(
        st.as_str(),
        "security" | "architecture" | "design" | "migration" | "audit"
    ) {
        return SwarmTaskClass::HardCloudOnly;
    }
    if matches!(st.as_str(), "explore" | "search" | "outline" | "index")
        && !lower.contains("refactor")
        && !lower.contains("implement")
    {
        return SwarmTaskClass::TrivialZeroLlm;
    }

    // 2. Complex multi-file refactors / feature scaffolding
    const COMPLEX_PATTERNS: &[&str] = &[
        "multi-file",
        "multifile",
        "across files",
        "across modules",
        "refactor",
        "scaffold",
        "rewrite",
        "new feature",
        "end-to-end",
    ];
    if COMPLEX_PATTERNS.iter().any(|p| lower.contains(p)) {
        return SwarmTaskClass::ComplexLocal;
    }

    // 3. Routine single-file tests, lint, boilerplate, reviews (checked before Easy formatting!)
    const ROUTINE_PATTERNS: &[&str] = &[
        "unit test",
        "unit tests",
        "write test",
        "add test",
        "code review",
        "lint fix",
        "clippy",
        "triage",
        "boilerplate",
    ];
    if ROUTINE_PATTERNS.iter().any(|p| lower.contains(p)) {
        return SwarmTaskClass::RoutineLocal;
    }

    // 4. Easy compression / formatting / docstrings
    const EASY_PATTERNS: &[&str] = &[
        "summarize",
        "summary",
        "compress",
        "compact",
        "docstring",
        "reformat",
        "formatting",
        "format ",
        "typo",
    ];
    if EASY_PATTERNS.iter().any(|p| lower.contains(p)) {
        return SwarmTaskClass::EasyLocal;
    }

    SwarmTaskClass::RoutineLocal
}

/// Returns `true` when `text` targets frontier competition mathematics (AIME/IMO/Putnam/hard MATH-500)
/// or PhD-level graduate STEM reasoning (GPQA Diamond, formal theorem proving).
pub fn has_frontier_math_or_reasoning_keywords(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    const FRONTIER_PHRASES: &[&str] = &[
        "aime",
        "putnam",
        "math olympiad",
        "imo problem",
        "math-500",
        "gpqa",
        "gpqa diamond",
        "phd-level",
        "graduate-level",
        "formal proof",
        "prove that",
        "prove by induction",
        "rigorous proof",
        "theorem proof",
        "galois",
        "cohomology",
        "topological invariant",
        "quantum field",
        "hamiltonian derivation",
        "molecular orbital",
        "organic synthesis pathway",
        "diophantine",
        "combinatorial proof",
        "np-complete reduction",
        "asymptotic proof",
        "counterexample proof",
    ];
    FRONTIER_PHRASES.iter().any(|p| lower.contains(p))
}

#[cfg(test)]
mod a09_tests {
    use super::*;

    #[test]
    fn destructive_git_catches_quoted_flags_refspecs_pipes_and_newlines_while_allowing_commit_messages() {
        // Quoted flags & refspecs MUST be caught
        assert!(is_destructive_or_force_git(r#"git push "--force""#));
        assert!(is_destructive_or_force_git(r#"git push '--force-with-lease'"#));
        assert!(is_destructive_or_force_git(r#"git push origin "+main""#));
        assert!(is_destructive_or_force_git(r#"git push origin ":old-branch""#));
        assert!(is_destructive_or_force_git(r#"git reset "--hard" HEAD~1"#));
        assert!(is_destructive_or_force_git(r#"git clean "-fd""#));
        assert!(is_destructive_or_force_git(r#"git branch "-D" feature"#));

        // Pipes and newlines outside quotes MUST split segments
        assert!(is_destructive_or_force_git("git status | git push --force"));
        assert!(is_destructive_or_force_git("git status\ngit reset --hard"));
        assert!(is_destructive_or_force_git("echo ok\ngit push origin +main"));

        // Commit messages via -m / --message MUST NOT false-positive
        assert!(!is_destructive_or_force_git(
            r#"git commit -m "fix --force and reset --hard handling""#
        ));
        assert!(!is_destructive_or_force_git(
            r#"git commit --message "handle +main | pipe""#
        ));
        assert!(!is_destructive_or_force_git(
            r#"git commit --message="fix --force flag""#
        ));
        assert!(!is_destructive_or_force_git(
            r#"git commit -am "fix --force handling""#
        ));
        assert!(is_routine_git_push_or_commit(
            r#"git add -A && git commit -m "safe --force text" && git push"#
        ));
    }
}
