use crate::gguf;
use crate::models::{
    ActiveModelSelection, DatasetPackSelection, MethodFeasibility, TrainingAdvisorRecommendation,
    TrainingMethod,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingMethodSpec {
    #[serde(default)]
    pub id: String,
    pub display_name: String,
    pub short_label: String,
    pub trainer: String,
    pub vram_multiplier: f64,
    pub vram_overhead_gb: f64,
    pub requires_preference_pairs: bool,
    pub requires_verifiable_rewards: bool,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetPackSpec {
    pub id: String,
    pub display_name: String,
    pub description: String,
    pub verifiability: String,
    pub has_preference_pairs: bool,
    pub default_reward_fn: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdvisorPolicyConfig {
    pub verifiable_weight_threshold: f64,
    pub stylistic_weight_threshold: f64,
    pub preference_weight_threshold: f64,
    pub low_verifiable_ceiling_for_dpo: f64,
    pub moe_offload_bonus_gb: f64,
    pub moe_offload_min_gpu_gb: f64,
    pub vram_safety_margin_gb: f64,
    pub tight_grpo_headroom_gb: f64,
    pub consecutive_rejection_recovery_count: i32,
}

impl Default for AdvisorPolicyConfig {
    fn default() -> Self {
        Self {
            verifiable_weight_threshold: 0.50,
            stylistic_weight_threshold: 0.50,
            preference_weight_threshold: 0.50,
            low_verifiable_ceiling_for_dpo: 0.30,
            moe_offload_bonus_gb: 2.5,
            moe_offload_min_gpu_gb: 20.0,
            vram_safety_margin_gb: 0.5,
            tight_grpo_headroom_gb: 2.5,
            consecutive_rejection_recovery_count: 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrainingPacksCatalog {
    pub schema_version: u32,
    pub methods: BTreeMap<String, TrainingMethodSpec>,
    pub packs: Vec<DatasetPackSpec>,
    pub advisor_policy: AdvisorPolicyConfig,
    pub source_path: String,
}

impl TrainingPacksCatalog {
    pub fn default_embedded() -> Self {
        let mut methods = BTreeMap::new();
        methods.insert(
            "sft".to_string(),
            TrainingMethodSpec {
                id: "sft".to_string(),
                display_name: "SFT (rsLoRA)".to_string(),
                short_label: "SFT".to_string(),
                trainer: "SFTTrainer".to_string(),
                vram_multiplier: 1.08,
                vram_overhead_gb: 2.4,
                requires_preference_pairs: false,
                requires_verifiable_rewards: false,
                description: "Supervised fine-tuning with rank-stabilized LoRA. Lowest VRAM footprint; ideal for base models, new domains, and cold starts.".to_string(),
            },
        );
        methods.insert(
            "grpo".to_string(),
            TrainingMethodSpec {
                id: "grpo".to_string(),
                display_name: "RL — GRPO".to_string(),
                short_label: "GRPO".to_string(),
                trainer: "GRPOTrainer".to_string(),
                vram_multiplier: 1.20,
                vram_overhead_gb: 4.2,
                requires_preference_pairs: false,
                requires_verifiable_rewards: true,
                description: "Group Relative Policy Optimization using real executable code tests and exact math verifiers as ground-truth RL rewards.".to_string(),
            },
        );
        methods.insert(
            "dpo".to_string(),
            TrainingMethodSpec {
                id: "dpo".to_string(),
                display_name: "Preference RL — DPO".to_string(),
                short_label: "DPO".to_string(),
                trainer: "DPOTrainer".to_string(),
                vram_multiplier: 1.14,
                vram_overhead_gb: 3.0,
                requires_preference_pairs: true,
                requires_verifiable_rewards: false,
                description: "Direct Preference Optimization (implicit PEFT reference, ref_model=None) for prose, literature, style, and pairwise alignment.".to_string(),
            },
        );

        let packs = vec![
            DatasetPackSpec {
                id: "coding".to_string(),
                display_name: "Coding".to_string(),
                description: "Multi-language coding tasks with executable unit tests and AST checks.".to_string(),
                verifiability: "executable_tests".to_string(),
                has_preference_pairs: true,
                default_reward_fn: Some("code_execution_reward".to_string()),
            },
            DatasetPackSpec {
                id: "literature".to_string(),
                display_name: "Literature & Writing".to_string(),
                description: "Prose composition, literary critique, editing, and stylistic preference pairs.".to_string(),
                verifiability: "stylistic_rubric".to_string(),
                has_preference_pairs: true,
                default_reward_fn: None,
            },
            DatasetPackSpec {
                id: "math".to_string(),
                display_name: "Math & Reasoning".to_string(),
                description: "Step-by-step math and logic problems with exact verifiable answers.".to_string(),
                verifiability: "symbolic_answer".to_string(),
                has_preference_pairs: false,
                default_reward_fn: Some("math_exact_reward".to_string()),
            },
            DatasetPackSpec {
                id: "general".to_string(),
                display_name: "General / Local Logs".to_string(),
                description: "Balanced assistant dialogue, science QA, and redacted local offload logs.".to_string(),
                verifiability: "mixed".to_string(),
                has_preference_pairs: true,
                default_reward_fn: None,
            },
            DatasetPackSpec {
                id: "custom".to_string(),
                display_name: "Custom (JSONL / HF)".to_string(),
                description: "Your own local .jsonl file or HuggingFace dataset repo with auto schema detection.".to_string(),
                verifiability: "auto_detect".to_string(),
                has_preference_pairs: false,
                default_reward_fn: Some("auto_detect".to_string()),
            },
        ];

        Self {
            schema_version: 1,
            methods,
            packs,
            advisor_policy: AdvisorPolicyConfig::default(),
            source_path: "embedded".to_string(),
        }
    }

    pub fn load_from_repo(repo_root: Option<&Path>) -> Self {
        let mut catalog = Self::default_embedded();
        let Some(root) = repo_root else {
            return catalog;
        };
        let path = root
            .join("local-aide")
            .join("training-staging")
            .join("training-packs.json");
        let Ok(raw) = fs::read_to_string(&path) else {
            return catalog;
        };
        let Ok(val) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) else {
            return catalog;
        };
        if let Some(methods_obj) = val.get("methods").and_then(Value::as_object) {
            for (k, v) in methods_obj {
                let key = k.trim().to_ascii_lowercase();
                if let Ok(mut spec) = serde_json::from_value::<TrainingMethodSpec>(v.clone()) {
                    spec.id = key.clone();
                    catalog.methods.insert(key, spec);
                }
            }
        }
        if let Some(packs_arr) = val.get("packs").and_then(Value::as_array) {
            let mut loaded_packs = Vec::new();
            for p in packs_arr {
                if let Ok(mut spec) = serde_json::from_value::<DatasetPackSpec>(p.clone()) {
                    spec.id = spec.id.trim().to_ascii_lowercase();
                    loaded_packs.push(spec);
                }
            }
            if !loaded_packs.is_empty() {
                catalog.packs = loaded_packs;
            }
        }
        if let Some(pol_val) = val.get("advisorPolicy") {
            if let Ok(pol) = serde_json::from_value::<AdvisorPolicyConfig>(pol_val.clone()) {
                catalog.advisor_policy = pol;
            }
        }
        catalog.source_path = path.to_string_lossy().to_string();
        catalog
    }

    pub fn get_pack(&self, pack_id: &str) -> Option<&DatasetPackSpec> {
        let needle = pack_id.trim();
        self.packs.iter().find(|p| p.id.eq_ignore_ascii_case(needle))
    }

    pub fn get_method_spec(&self, method: TrainingMethod) -> &TrainingMethodSpec {
        let key = method.as_key();
        self.methods
            .get(key)
            .unwrap_or_else(|| self.methods.get("sft").expect("sft spec present"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingAdvisorModelInfo {
    pub tag: String,
    pub param_billions: f64,
    pub is_instruct: bool,
    pub is_base_model: bool,
    #[serde(default)]
    pub architecture: String,
    pub is_moe: bool,
    pub size_gb: f64,
}

impl TrainingAdvisorModelInfo {
    pub fn from_active_model(model: Option<&ActiveModelSelection>, fallback_tag: Option<&str>) -> Self {
        let Some(m) = model.filter(|m| !m.tag.trim().is_empty()) else {
            let tag = fallback_tag
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("unknown:8b-instruct")
                .to_string();
            let mut params_b = gguf::parse_param_billions_from_tag(&tag, 0, "Q4_K_M");
            if params_b <= 0.0 {
                params_b = 8.0;
            }
            let flags = gguf::classify_model(&tag, None, false);
            return Self {
                tag,
                param_billions: params_b,
                is_instruct: flags.is_instruct,
                is_base_model: flags.is_base_model,
                architecture: String::new(),
                is_moe: flags.is_moe,
                size_gb: round2(params_b * 0.60),
            };
        };

        let mut size_gb = if m.size_bytes > 0 {
            round2(m.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
        } else {
            0.0
        };
        let mut param_b = m
            .gguf
            .as_ref()
            .map(|g| g.param_billions_est)
            .filter(|&p| p > 0.0)
            .unwrap_or_else(|| gguf::parse_param_billions_from_tag(&m.tag, m.size_bytes, &m.quant));
        if param_b <= 0.0 && size_gb > 0.0 {
            param_b = (size_gb / 0.60 * 10.0).round() / 10.0;
        }
        if size_gb <= 0.0 && param_b > 0.0 {
            size_gb = round2(param_b * 0.60);
        }
        let is_moe = m.capabilities.is_moe || m.gguf.as_ref().is_some_and(|g| g.expert_count > 1);
        let arch = m
            .gguf
            .as_ref()
            .map(|g| g.architecture.clone())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| m.family.clone());

        Self {
            tag: m.tag.clone(),
            param_billions: param_b,
            is_instruct: m.capabilities.is_instruct,
            is_base_model: m.capabilities.is_base_model,
            architecture: arch,
            is_moe,
            size_gb,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingAdvisorHistorySummary {
    #[serde(default)]
    pub prior_sft_rounds: i32,
    #[serde(default = "default_none_state")]
    pub fit_state: String,
    #[serde(default)]
    pub consecutive_rejections: i32,
}

fn default_none_state() -> String {
    "none".to_string()
}

impl Default for TrainingAdvisorHistorySummary {
    fn default() -> Self {
        Self {
            prior_sft_rounds: 0,
            fit_state: default_none_state(),
            consecutive_rejections: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingAdvisorInput {
    pub model: TrainingAdvisorModelInfo,
    #[serde(default)]
    pub datasets: Vec<DatasetPackSelection>,
    pub gpu_vram_gb: f64,
    #[serde(default)]
    pub history: Option<TrainingAdvisorHistorySummary>,
}

/// Pure deterministic Training Method Advisor with 15/15 golden parity against
/// `test/fixtures/training-advisor-cases.json` and `TrainingMethodAdvisor.cs`.
pub fn recommend(
    input: &TrainingAdvisorInput,
    catalog: Option<&TrainingPacksCatalog>,
) -> TrainingAdvisorRecommendation {
    let default_cat;
    let cat = match catalog {
        Some(c) => c,
        None => {
            default_cat = TrainingPacksCatalog::default_embedded();
            &default_cat
        }
    };
    let policy = &cat.advisor_policy;
    let model = &input.model;
    let history = input.history.clone().unwrap_or_default();

    let size_gb = if model.size_gb > 0.0 {
        model.size_gb
    } else if model.param_billions > 0.0 {
        round2(model.param_billions * 0.60)
    } else {
        4.5
    };

    let has_gpu = input.gpu_vram_gb > 0.0 && input.gpu_vram_gb.is_finite();
    let moe_bonus_applied =
        has_gpu && model.is_moe && input.gpu_vram_gb >= policy.moe_offload_min_gpu_gb;
    let effective_vram_gb = if has_gpu {
        input.gpu_vram_gb + if moe_bonus_applied { policy.moe_offload_bonus_gb } else { 0.0 }
    } else {
        0.0
    };
    let usable_vram_gb = (effective_vram_gb - policy.vram_safety_margin_gb).max(0.0);

    let sft_spec = cat.get_method_spec(TrainingMethod::Sft);
    let grpo_spec = cat.get_method_spec(TrainingMethod::Grpo);
    let dpo_spec = cat.get_method_spec(TrainingMethod::Dpo);

    let sft_est_gb = round2(size_gb * sft_spec.vram_multiplier + sft_spec.vram_overhead_gb);
    let grpo_est_gb = round2(size_gb * grpo_spec.vram_multiplier + grpo_spec.vram_overhead_gb);
    let dpo_est_gb = round2(size_gb * dpo_spec.vram_multiplier + dpo_spec.vram_overhead_gb);

    let sft_fits = has_gpu && sft_est_gb <= usable_vram_gb + 1e-6;
    let grpo_fits = has_gpu && grpo_est_gb <= usable_vram_gb + 1e-6;
    let dpo_fits = has_gpu && dpo_est_gb <= usable_vram_gb + 1e-6;

    let fallback_ds = vec![DatasetPackSelection {
        pack_id: "general".to_string(),
        weight: 1.0,
        custom_path: None,
        custom_hf_repo: None,
        custom_format: None,
    }];
    let raw_datasets = if input.datasets.is_empty() {
        &fallback_ds
    } else {
        &input.datasets
    };

    let total_weight: f64 = raw_datasets
        .iter()
        .filter(|d| d.weight > 0.0 && d.weight.is_finite())
        .map(|d| d.weight)
        .sum();
    let use_uniform = total_weight <= 0.0;
    let denom = if use_uniform {
        raw_datasets.len().max(1) as f64
    } else {
        total_weight
    };

    let mut verifiable_weight = 0.0;
    let mut stylistic_weight = 0.0;
    let mut preference_weight = 0.0;
    let mut custom_dpo_weight = 0.0;
    let mut custom_grpo_weight = 0.0;

    for ds in raw_datasets {
        let w = if use_uniform {
            1.0 / denom
        } else if ds.weight > 0.0 && ds.weight.is_finite() {
            ds.weight / denom
        } else {
            0.0
        };
        if w <= 0.0 {
            continue;
        }
        let pid = ds.pack_id.trim().to_ascii_lowercase();
        let fmt = normalize_custom_format(ds.custom_format.as_deref());

        if pid == "custom" {
            if fmt == "dpo_pairs" {
                preference_weight += w;
                custom_dpo_weight += w;
            } else if fmt == "grpo_verifiable" {
                verifiable_weight += w;
                custom_grpo_weight += w;
            }
        } else if let Some(pack_spec) = cat.get_pack(&pid) {
            if pack_spec.verifiability.eq_ignore_ascii_case("executable_tests")
                || pack_spec.verifiability.eq_ignore_ascii_case("symbolic_answer")
            {
                verifiable_weight += w;
            } else if pack_spec.verifiability.eq_ignore_ascii_case("stylistic_rubric") {
                stylistic_weight += w;
            }
            if pack_spec.has_preference_pairs {
                preference_weight += w;
            }
        }
    }

    const EPS: f64 = 1e-9;
    let sft_supported = true;
    let grpo_supported = verifiable_weight > EPS;
    let dpo_supported = preference_weight > EPS;

    let grpo_headroom_gb = usable_vram_gb - grpo_est_gb;
    let dpo_headroom_gb = usable_vram_gb - dpo_est_gb;

    let mut matrix = BTreeMap::new();
    matrix.insert(
        "sft".to_string(),
        MethodFeasibility {
            supported_by_packs: sft_supported,
            fits_vram: sft_fits,
            estimated_vram_gb: sft_est_gb,
            note: build_feasibility_note(
                "SFT",
                sft_supported,
                sft_fits,
                has_gpu,
                sft_est_gb,
                usable_vram_gb,
                false,
                "",
            ),
        },
    );
    matrix.insert(
        "grpo".to_string(),
        MethodFeasibility {
            supported_by_packs: grpo_supported,
            fits_vram: grpo_fits,
            estimated_vram_gb: grpo_est_gb,
            note: build_feasibility_note(
                "GRPO",
                grpo_supported,
                grpo_fits,
                has_gpu,
                grpo_est_gb,
                usable_vram_gb,
                grpo_fits && grpo_headroom_gb < policy.tight_grpo_headroom_gb,
                "Needs verifiable packs (Coding/Math/Custom RL)",
            ),
        },
    );
    matrix.insert(
        "dpo".to_string(),
        MethodFeasibility {
            supported_by_packs: dpo_supported,
            fits_vram: dpo_fits,
            estimated_vram_gb: dpo_est_gb,
            note: build_feasibility_note(
                "DPO",
                dpo_supported,
                dpo_fits,
                has_gpu,
                dpo_est_gb,
                usable_vram_gb,
                dpo_fits && dpo_headroom_gb < 1.5,
                "Needs preference pairs (Literature/Coding/General/Custom DPO)",
            ),
        },
    );

    let mut warnings = Vec::new();
    let fit_state = history.fit_state.trim().to_ascii_lowercase();
    let is_base = model.is_base_model || !model.is_instruct;
    let is_overfitting = fit_state == "overfitting";
    let is_plateau = fit_state == "plateau";
    let has_rejection_streak =
        history.consecutive_rejections >= policy.consecutive_rejection_recovery_count;
    let needs_recovery = is_overfitting || is_plateau || has_rejection_streak;
    let model_label = if model.tag.trim().is_empty() {
        "active model"
    } else {
        model.tag.as_str()
    };

    let (recommended, confidence, headline, rationale): (TrainingMethod, f64, String, String) =
        if !has_gpu {
            warnings.push(
                "No GPU VRAM detected (0 GB); single-GPU training fit cannot be verified."
                    .to_string(),
            );
            (
                TrainingMethod::Sft,
                0.55,
                "No GPU detected — defaulting to SFT (rsLoRA)".to_string(),
                format!(
                    "No CUDA GPU VRAM was detected for {model_label}; defaulting to lowest-footprint SFT (~{sft_est_gb:.1} GB est.) until a GPU host is connected."
                ),
            )
        } else if is_base {
            (
                TrainingMethod::Sft,
                0.94,
                "Base model detected — start with SFT (rsLoRA)".to_string(),
                format!(
                    "{model_label} is a base/pretrained checkpoint without instruction alignment. Run supervised fine-tuning (SFT) first (~{sft_est_gb:.1} GB est.) before applying RL (GRPO/DPO)."
                ),
            )
        } else if custom_dpo_weight + EPS >= policy.preference_weight_threshold {
            if dpo_fits {
                (
                    TrainingMethod::Dpo,
                    0.95,
                    "Custom preference-pair dataset — Preference RL (DPO)".to_string(),
                    format!(
                        "Selected custom dataset provides pairwise chosen/rejected preferences (dpo_pairs). DPO with implicit PEFT reference fits within {:.1} GB GPU (~{dpo_est_gb:.1} GB est.).",
                        input.gpu_vram_gb
                    ),
                )
            } else {
                warnings.push(format!(
                    "DPO requires ~{dpo_est_gb:.1} GB VRAM (usable budget {usable_vram_gb:.1} GB); fell back to SFT."
                ));
                (
                    TrainingMethod::Sft,
                    0.78,
                    "DPO exceeds GPU VRAM — fallback to SFT (rsLoRA)".to_string(),
                    format!(
                        "Custom dpo_pairs dataset prefers DPO (~{dpo_est_gb:.1} GB est.), which exceeds usable VRAM ({usable_vram_gb:.1} GB). Falling back to lower-VRAM SFT (~{sft_est_gb:.1} GB est.)."
                    ),
                )
            }
        } else if custom_grpo_weight + EPS >= policy.verifiable_weight_threshold {
            if grpo_fits {
                (
                    TrainingMethod::Grpo,
                    0.95,
                    "Custom verifiable dataset — RL (GRPO)".to_string(),
                    format!(
                        "Selected custom dataset provides executable/verifiable ground-truth rewards (grpo_verifiable). GRPO fits within {:.1} GB GPU (~{grpo_est_gb:.1} GB est.).",
                        input.gpu_vram_gb
                    ),
                )
            } else {
                warnings.push(format!(
                    "GRPO requires ~{grpo_est_gb:.1} GB VRAM (usable budget {usable_vram_gb:.1} GB); fell back to SFT."
                ));
                (
                    TrainingMethod::Sft,
                    0.78,
                    "GRPO exceeds GPU VRAM — fallback to SFT (rsLoRA)".to_string(),
                    format!(
                        "Custom grpo_verifiable dataset prefers GRPO (~{grpo_est_gb:.1} GB est.), which exceeds usable VRAM ({usable_vram_gb:.1} GB). Falling back to SFT (~{sft_est_gb:.1} GB est.)."
                    ),
                )
            }
        } else if needs_recovery && verifiable_weight + EPS >= policy.verifiable_weight_threshold {
            if grpo_supported && grpo_fits {
                (
                    TrainingMethod::Grpo,
                    0.93,
                    "SFT plateau/recovery on verifiable tasks — switch to RL (GRPO)".to_string(),
                    format!(
                        "After {} SFT round(s) ({}), verifiable packs ({:.0}% weight) benefit from ground-truth code/math reward optimization via GRPO (~{grpo_est_gb:.1} GB est.).",
                        history.prior_sft_rounds,
                        describe_recovery_trigger(&fit_state, history.consecutive_rejections),
                        verifiable_weight * 100.0
                    ),
                )
            } else {
                warnings.push(format!(
                    "GRPO (~{grpo_est_gb:.1} GB) does not fit usable VRAM ({usable_vram_gb:.1} GB); falling back to SFT."
                ));
                (
                    TrainingMethod::Sft,
                    0.79,
                    "Tight VRAM for GRPO — stay on SFT (rsLoRA)".to_string(),
                    format!(
                        "History ({}) and verifiable packs favor GRPO (~{grpo_est_gb:.1} GB est.), but GPU usable budget is {usable_vram_gb:.1} GB. Retaining SFT (~{sft_est_gb:.1} GB est.) to avoid OOM.",
                        describe_recovery_trigger(&fit_state, history.consecutive_rejections)
                    ),
                )
            }
        } else if needs_recovery
            && verifiable_weight <= policy.low_verifiable_ceiling_for_dpo + EPS
            && preference_weight + EPS >= policy.preference_weight_threshold
        {
            if dpo_fits {
                (
                    TrainingMethod::Dpo,
                    0.91,
                    "Overfitting/rejection recovery — switch to Preference RL (DPO)".to_string(),
                    format!(
                        "History shows {} after {} SFT round(s) on non-verifiable preference packs ({:.0}% pref weight). Switching to DPO (~{dpo_est_gb:.1} GB est., ref_model=None) regularizes outputs against chosen/rejected pairs.",
                        describe_recovery_trigger(&fit_state, history.consecutive_rejections),
                        history.prior_sft_rounds,
                        preference_weight * 100.0
                    ),
                )
            } else {
                warnings.push(format!(
                    "DPO (~{dpo_est_gb:.1} GB) exceeds usable VRAM ({usable_vram_gb:.1} GB); falling back to SFT."
                ));
                (
                    TrainingMethod::Sft,
                    0.77,
                    "DPO exceeds GPU VRAM — stay on SFT (rsLoRA)".to_string(),
                    format!(
                        "Recovery on preference packs favors DPO (~{dpo_est_gb:.1} GB est.), which exceeds usable VRAM ({usable_vram_gb:.1} GB). Staying on SFT (~{sft_est_gb:.1} GB est.)."
                    ),
                )
            }
        } else if verifiable_weight + EPS >= policy.verifiable_weight_threshold {
            if grpo_supported && grpo_fits {
                (
                    TrainingMethod::Grpo,
                    if history.prior_sft_rounds > 0 { 0.92 } else { 0.87 },
                    "Verifiable coding/math packs — RL (GRPO) recommended".to_string(),
                    format!(
                        "Instruct model {model_label} with {:.0}% verifiable pack weight (executable code tests / exact math answers) gains highest accuracy from GRPO RL (~{grpo_est_gb:.1} GB est.).",
                        verifiable_weight * 100.0
                    ),
                )
            } else {
                warnings.push(format!(
                    "GRPO requires ~{grpo_est_gb:.1} GB VRAM (usable budget {usable_vram_gb:.1} GB); fell back to SFT."
                ));
                (
                    TrainingMethod::Sft,
                    0.79,
                    "GRPO exceeds GPU VRAM — fallback to SFT (rsLoRA)".to_string(),
                    format!(
                        "Verifiable packs ({:.0}% weight) prefer GRPO (~{grpo_est_gb:.1} GB est.), but usable VRAM is {usable_vram_gb:.1} GB. Falling back to SFT (~{sft_est_gb:.1} GB est.).",
                        verifiable_weight * 100.0
                    ),
                )
            }
        } else if stylistic_weight + EPS >= policy.stylistic_weight_threshold
            && preference_weight + EPS >= policy.preference_weight_threshold
            && verifiable_weight <= policy.low_verifiable_ceiling_for_dpo + EPS
        {
            if dpo_supported && dpo_fits {
                (
                    TrainingMethod::Dpo,
                    0.91,
                    "Literature & writing mix — Preference RL (DPO) recommended".to_string(),
                    format!(
                        "Stylistic/prose tasks ({:.0}% literature weight) have no binary code/math oracle; DPO pairwise alignment (~{dpo_est_gb:.1} GB est., implicit PEFT ref) optimizes writing quality directly.",
                        stylistic_weight * 100.0
                    ),
                )
            } else {
                warnings.push(format!(
                    "DPO requires ~{dpo_est_gb:.1} GB VRAM (usable budget {usable_vram_gb:.1} GB); fell back to SFT."
                ));
                (
                    TrainingMethod::Sft,
                    0.78,
                    "DPO unavailable for VRAM — fallback to SFT (rsLoRA)".to_string(),
                    format!(
                        "Stylistic packs favor DPO (~{dpo_est_gb:.1} GB est.), which exceeds usable VRAM ({usable_vram_gb:.1} GB). Falling back to SFT (~{sft_est_gb:.1} GB est.)."
                    ),
                )
            }
        } else if preference_weight + EPS >= policy.preference_weight_threshold
            && verifiable_weight <= policy.low_verifiable_ceiling_for_dpo + EPS
        {
            if history.prior_sft_rounds <= 0 {
                (
                    TrainingMethod::Sft,
                    0.86,
                    "Cold start on general mix — start with SFT (rsLoRA)".to_string(),
                    format!(
                        "No prior SFT rounds recorded for {model_label} on general/mixed data. Establish domain baseline with SFT (~{sft_est_gb:.1} GB est.) first, then advance to DPO."
                    ),
                )
            } else if dpo_supported && dpo_fits {
                (
                    TrainingMethod::Dpo,
                    0.88,
                    "Post-SFT general alignment — advance to Preference RL (DPO)".to_string(),
                    format!(
                        "After {} prior SFT round(s) on general/preference data, DPO (~{dpo_est_gb:.1} GB est.) sharpens response helpfulness and style without full reference-model duplication.",
                        history.prior_sft_rounds
                    ),
                )
            } else {
                warnings.push(format!(
                    "DPO requires ~{dpo_est_gb:.1} GB VRAM (usable budget {usable_vram_gb:.1} GB); continuing with SFT."
                ));
                (
                    TrainingMethod::Sft,
                    0.78,
                    "DPO exceeds GPU VRAM — continue with SFT (rsLoRA)".to_string(),
                    format!(
                        "Post-SFT general mix favors DPO (~{dpo_est_gb:.1} GB est.), which exceeds usable VRAM ({usable_vram_gb:.1} GB). Continuing with SFT (~{sft_est_gb:.1} GB est.)."
                    ),
                )
            }
        } else {
            (
                TrainingMethod::Sft,
                0.88,
                "Supervised dataset mix — SFT (rsLoRA) recommended".to_string(),
                format!(
                    "Selected dataset mix uses standard supervised chat/text examples without dominant verifiable rewards or preference pairs. SFT (rsLoRA, ~{sft_est_gb:.1} GB est.) is the safest fit."
                ),
            )
        };

    // Post-selection VRAM headroom & rollout safety warnings
    if has_gpu && recommended == TrainingMethod::Grpo && grpo_headroom_gb < policy.tight_grpo_headroom_gb {
        let moe_suffix = if moe_bonus_applied {
            " with MoE expert offload"
        } else {
            ""
        };
        warnings.push(format!(
            "Tight GRPO VRAM headroom ({:.1} GB free{moe_suffix}; est. {grpo_est_gb:.1} GB). Trainer will auto-reduce num_generations (4 -> 2) and rollout steps may take longer.",
            grpo_headroom_gb.max(0.0)
        ));
    } else if has_gpu && recommended == TrainingMethod::Dpo && dpo_headroom_gb < 1.5 {
        warnings.push(format!(
            "Tight DPO VRAM headroom ({:.1} GB free; est. {dpo_est_gb:.1} GB). Implicit PEFT reference (ref_model=None) is enforced.",
            dpo_headroom_gb.max(0.0)
        ));
    } else if has_gpu && recommended == TrainingMethod::Sft && !sft_fits {
        warnings.push(format!(
            "SFT estimate (~{sft_est_gb:.1} GB) exceeds usable GPU VRAM ({usable_vram_gb:.1} GB); expect CPU layer offload or OOM."
        ));
    }

    TrainingAdvisorRecommendation {
        recommended_method: recommended,
        confidence: round2(confidence.clamp(0.0, 1.0)),
        headline,
        rationale,
        warnings,
        method_matrix: matrix,
        evaluated_utc: Utc::now(),
    }
}

pub fn detect_custom_jsonl_schema(path: &Path) -> &'static str {
    let Ok(file) = File::open(path) else {
        return "unknown";
    };
    let reader = BufReader::new(file);
    let mut inspected = 0usize;
    for line_res in reader.lines() {
        if inspected >= 5 {
            break;
        }
        let Ok(line) = line_res else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        inspected += 1;
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let has = |k: &str| map.keys().any(|mk| mk.eq_ignore_ascii_case(k));
        if has("chosen") && has("rejected") {
            return "dpo_pairs";
        }
        let has_prompt = has("prompt") || has("question") || has("problem");
        let has_verifier = has("tests")
            || has("test_code")
            || has("unit_tests")
            || has("expected_answer")
            || has("ground_truth")
            || has("answer");
        if has_prompt && has_verifier {
            return "grpo_verifiable";
        }
        if has("messages") || has("conversations") {
            return "messages";
        }
        if has_prompt && (has("completion") || has("response") || has("output")) {
            return "prompt_completion";
        }
        if has("text") {
            return "text";
        }
    }
    "unknown"
}

fn normalize_custom_format(raw: Option<&str>) -> &'static str {
    match raw.unwrap_or("").trim().to_ascii_lowercase().as_str() {
        "dpo_pairs" | "dpo" | "preference" | "preference_pairs" | "chosen_rejected"
        | "pairwise" => "dpo_pairs",
        "grpo_verifiable" | "grpo" | "verifiable" | "rl_verifiable" | "code_tests"
        | "math_exact" => "grpo_verifiable",
        "messages" | "chat" | "sft" => "messages",
        "prompt_completion" => "prompt_completion",
        "text" => "text",
        _ => "",
    }
}

fn describe_recovery_trigger(fit_state: &str, consecutive_rejections: i32) -> String {
    if fit_state == "overfitting" && consecutive_rejections > 0 {
        format!("overfitting + {consecutive_rejections} rejections")
    } else if fit_state == "overfitting" {
        "overfitting".to_string()
    } else if fit_state == "plateau" {
        "plateau".to_string()
    } else {
        format!("{consecutive_rejections} consecutive rejections")
    }
}

#[allow(clippy::too_many_arguments)]
fn build_feasibility_note(
    short_label: &str,
    supported: bool,
    fits: bool,
    has_gpu: bool,
    est_gb: f64,
    usable_gb: f64,
    tight: bool,
    unsupported_hint: &str,
) -> String {
    if !has_gpu {
        format!("No GPU detected (~{est_gb:.1} GB est.)")
    } else if !fits {
        format!("Exceeds VRAM (~{est_gb:.1} GB > {usable_gb:.1} GB usable)")
    } else if !supported {
        format!("{unsupported_hint} (~{est_gb:.1} GB est.)")
    } else if tight {
        format!("{short_label} fits tightly (~{est_gb:.1} / {usable_gb:.1} GB usable)")
    } else {
        format!("{short_label} fits (~{est_gb:.1} / {usable_gb:.1} GB usable)")
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
