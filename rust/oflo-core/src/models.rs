use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;
use std::fmt;

pub(crate) fn secret_debug_flag(value: &str) -> &'static str {
    if value.trim().is_empty() {
        "empty"
    } else {
        "[redacted]"
    }
}

fn de_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

fn de_string_or_vec_default<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    match val {
        serde_json::Value::Null => Ok(Vec::new()),
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![trimmed.to_string()])
            }
        }
        serde_json::Value::Array(arr) => Ok(arr
            .into_iter()
            .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
            .filter(|s| !s.is_empty())
            .collect()),
        _ => Ok(Vec::new()),
    }
}

pub(crate) fn de_opt_lossy<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    T: for<'a> Deserialize<'a>,
    D: Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    if val.is_null() {
        return Ok(None);
    }
    Ok(serde_json::from_value::<T>(val).ok())
}

// ============================================================================
// Core Role, Engine Target, Slots, Training & Config Models
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum OfloRole {
    #[default]
    Standalone,
    Host,
    Client,
    Cluster,
}

impl OfloRole {
    pub fn display_label(self) -> &'static str {
        match self {
            OfloRole::Standalone => "THIS PC ONLY",
            OfloRole::Host => "GPU SERVER",
            OfloRole::Client => "CLIENT PC",
            OfloRole::Cluster => "LAN CLUSTER",
        }
    }

    pub fn is_host_or_standalone(self) -> bool {
        matches!(self, OfloRole::Standalone | OfloRole::Host)
    }

    pub fn is_cluster(self) -> bool {
        matches!(self, OfloRole::Cluster)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EngineTargetMode {
    Local,
    RemotePaired,
    ClientUnpaired,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SlotAllocationMode {
    #[default]
    Auto,
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum VramFitStatus {
    FitsVram,
    TightReducedCtx,
    CpuOffloadRisk,
    StrataTiered,
    ClusterPooled,
    #[default]
    UnknownHardware,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum TrainingMethod {
    #[default]
    #[serde(alias = "sft", alias = "SFT")]
    Sft,
    #[serde(alias = "grpo", alias = "GRPO")]
    Grpo,
    #[serde(alias = "dpo", alias = "DPO")]
    Dpo,
}

impl TrainingMethod {
    pub fn as_key(self) -> &'static str {
        match self {
            TrainingMethod::Sft => "sft",
            TrainingMethod::Grpo => "grpo",
            TrainingMethod::Dpo => "dpo",
        }
    }

    pub fn parse_loose(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "grpo" | "rl" | "rl_grpo" => TrainingMethod::Grpo,
            "dpo" | "preference" | "preference_dpo" => TrainingMethod::Dpo,
            _ => TrainingMethod::Sft,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LanHostBinding {
    pub ip: String,
    #[serde(default)]
    pub host_name: String,
    #[serde(default = "default_router_port")]
    pub router_port: u16,
    #[serde(default = "default_monitor_port")]
    pub monitor_port: u16,
    #[serde(default = "Utc::now")]
    pub paired_at_utc: DateTime<Utc>,
}

fn default_router_port() -> u16 {
    11434
}

fn default_monitor_port() -> u16 {
    11435
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCapabilityFlags {
    #[serde(default)]
    pub supports_draft_mtp: bool,
    #[serde(default = "default_true")]
    pub supports_flash_attn: bool,
    #[serde(default = "default_true")]
    pub supports_unified_kv: bool,
    #[serde(default = "default_true")]
    pub can_stage_for_llama_server: bool,
    #[serde(default = "default_true")]
    pub is_instruct: bool,
    #[serde(default)]
    pub is_base_model: bool,
    #[serde(default)]
    pub is_moe: bool,
    #[serde(default)]
    pub fallback_reason: Option<String>,
}

impl Default for ModelCapabilityFlags {
    fn default() -> Self {
        Self {
            supports_draft_mtp: false,
            supports_flash_attn: true,
            supports_unified_kv: true,
            can_stage_for_llama_server: true,
            is_instruct: true,
            is_base_model: false,
            is_moe: false,
            fallback_reason: None,
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GgufHeaderInfo {
    pub gguf_version: u32,
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub quantization: String,
    #[serde(default)]
    pub block_count: i32,
    #[serde(default)]
    pub kv_layer_count: i32,
    #[serde(default)]
    pub head_count: i32,
    #[serde(default)]
    pub head_count_kv: i32,
    #[serde(default)]
    pub head_dim_k: i32,
    #[serde(default)]
    pub head_dim_v: i32,
    #[serde(default)]
    pub context_length: i32,
    #[serde(default)]
    pub expert_count: i32,
    #[serde(default)]
    pub expert_used_count: i32,
    #[serde(default)]
    pub embedding_length: i32,
    #[serde(default)]
    pub expert_shared_count: i32,
    #[serde(default)]
    pub encoder_block_count: i32,
    #[serde(default)]
    pub has_engram_tensors: bool,
    #[serde(default)]
    pub engram_bytes: u64,
    #[serde(default, deserialize_with = "de_null_default")]
    pub engram_tensor_names: Vec<String>,
    #[serde(default)]
    pub routed_expert_bytes: u64,
    #[serde(default)]
    pub non_expert_bytes: u64,
    #[serde(default)]
    pub has_mtp_tensors: bool,
    #[serde(default)]
    pub has_chat_template: bool,
    #[serde(default)]
    pub param_billions_est: f64,
    #[serde(default)]
    pub leading_dense_block_count: i32,
    #[serde(default)]
    pub kv_lora_rank: i32,
    #[serde(default)]
    pub rope_dim: i32,
    #[serde(default)]
    pub has_sparse_attn: bool,
    #[serde(default)]
    pub has_ple_tensors: bool,
    #[serde(default)]
    pub ple_bytes: u64,
    #[serde(default)]
    pub dense_ffn_bytes: u64,
    #[serde(default)]
    pub embd_and_output_bytes: u64,
    #[serde(default, deserialize_with = "de_null_default")]
    pub per_layer: Vec<crate::strata::LayerTensorBytes>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub lookup_spans: Vec<crate::strata::TensorFileSpan>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveModelSelection {
    #[serde(default)]
    pub tag: String,
    #[serde(default)]
    pub digest: String,
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub param_size: String,
    #[serde(default)]
    pub quant: String,
    #[serde(default)]
    pub size_bytes: i64,
    #[serde(default)]
    pub native_context_length: i32,
    #[serde(default, deserialize_with = "de_null_default")]
    pub gguf_paths: Vec<String>,
    #[serde(default)]
    pub capabilities: ModelCapabilityFlags,
    #[serde(default = "default_engine_mode")]
    pub engine_mode: String,
    #[serde(default, deserialize_with = "de_opt_lossy")]
    pub gguf: Option<GgufHeaderInfo>,
}

fn default_engine_mode() -> String {
    "oflo-engine".to_string()
}

impl Default for ActiveModelSelection {
    fn default() -> Self {
        Self {
            tag: String::new(),
            digest: String::new(),
            family: String::new(),
            param_size: String::new(),
            quant: String::new(),
            size_bytes: 0,
            native_context_length: 0,
            gguf_paths: Vec::new(),
            capabilities: ModelCapabilityFlags::default(),
            engine_mode: default_engine_mode(),
            gguf: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ContextWindowMode {
    #[default]
    Auto,
    Manual,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SlotConfig {
    #[serde(default)]
    pub mode: SlotAllocationMode,
    #[serde(default = "default_slots_four")]
    pub manual_count: i32,
    #[serde(default = "default_slots_four")]
    pub resolved_count: i32,
    #[serde(default = "default_kv_per_slot")]
    pub kv_per_slot_tokens: i32,
    #[serde(default = "default_ctx_total")]
    pub ctx_total_tokens: i32,
    #[serde(default = "default_kv_cache_type")]
    pub kv_cache_type: String,
    #[serde(default = "default_resolved_kv_cache_type")]
    pub resolved_kv_cache_type: String,
    #[serde(default)]
    pub context_mode: ContextWindowMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manual_context_tokens: Option<i32>,
    #[serde(default)]
    pub fit_status: VramFitStatus,
    #[serde(default)]
    pub rationale: String,
    #[serde(default, deserialize_with = "de_opt_lossy", skip_serializing_if = "Option::is_none")]
    pub strata_summary: Option<crate::strata::StrataPlanSummary>,
}

impl SlotConfig {
    pub fn effective_kv_cache_type(&self) -> &'static str {
        crate::strata::resolve_concrete_kv_fallback(
            Some(self.resolved_kv_cache_type.as_str()),
            Some(self.kv_cache_type.as_str()),
        )
    }
}

fn default_slots_four() -> i32 {
    4
}
fn default_kv_per_slot() -> i32 {
    32768
}
fn default_ctx_total() -> i32 {
    131072
}
fn default_kv_cache_type() -> String {
    "auto".to_string()
}
fn default_resolved_kv_cache_type() -> String {
    "q8_0".to_string()
}

impl Default for SlotConfig {
    fn default() -> Self {
        Self {
            mode: SlotAllocationMode::Auto,
            manual_count: 4,
            resolved_count: 4,
            kv_per_slot_tokens: 32768,
            ctx_total_tokens: 131072,
            kv_cache_type: "auto".to_string(),
            resolved_kv_cache_type: "q8_0".to_string(),
            context_mode: ContextWindowMode::Auto,
            manual_context_tokens: None,
            fit_status: VramFitStatus::UnknownHardware,
            rationale: "Pending GPU VRAM probe".to_string(),
            strata_summary: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SlotOptionPreview {
    pub slots: i32,
    pub kv_per_slot_tokens: i32,
    pub ctx_total_tokens: i32,
    pub estimated_total_vram_mb: i64,
    pub fit_status: VramFitStatus,
    pub rationale: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OllamaModelDescriptor {
    pub tag: String,
    pub digest: String,
    pub family: String,
    pub param_size: String,
    pub quant: String,
    pub size_bytes: i64,
    pub native_context_length: i32,
    #[serde(default)]
    pub shard_paths: Vec<String>,
    #[serde(default)]
    pub shard_digests: Vec<String>,
    pub capabilities: ModelCapabilityFlags,
    pub gguf: Option<GgufHeaderInfo>,
    pub auto_slot_preview: SlotConfig,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPullState {
    pub in_progress: bool,
    #[serde(default)]
    pub tag: String,
    #[serde(default)]
    pub status_text: String,
    #[serde(default)]
    pub completed_bytes: u64,
    #[serde(default)]
    pub total_bytes: u64,
    #[serde(default)]
    pub progress_pct: f64,
    #[serde(default)]
    pub speed_mbps: f64,
    #[serde(default)]
    pub phase: String,
    #[serde(default)]
    pub succeeded: Option<bool>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default = "Utc::now")]
    pub updated_utc: DateTime<Utc>,
}

impl Default for ModelPullState {
    fn default() -> Self {
        Self {
            in_progress: false,
            tag: String::new(),
            status_text: "Idle".to_string(),
            completed_bytes: 0,
            total_bytes: 0,
            progress_pct: 0.0,
            speed_mbps: 0.0,
            phase: "idle".to_string(),
            succeeded: None,
            error: None,
            updated_utc: Utc::now(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetPackSelection {
    pub pack_id: String,
    pub weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_hf_repo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_format: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MethodFeasibility {
    pub supported_by_packs: bool,
    pub fits_vram: bool,
    pub estimated_vram_gb: f64,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingAdvisorRecommendation {
    pub recommended_method: TrainingMethod,
    pub confidence: f64,
    pub headline: String,
    pub rationale: String,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub method_matrix: BTreeMap<String, MethodFeasibility>,
    #[serde(default = "Utc::now")]
    pub evaluated_utc: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingScheduleConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_schedule_start")]
    pub start_time_local: String,
    #[serde(default = "default_schedule_end")]
    pub end_time_local: String,
    #[serde(default = "default_all_days")]
    pub days_of_week: Vec<String>,
    #[serde(default = "default_true")]
    pub pause_on_active_query: bool,
}

fn default_schedule_start() -> String {
    "08:00".to_string()
}

fn default_schedule_end() -> String {
    "12:00".to_string()
}

fn default_all_days() -> Vec<String> {
    vec![
        "Mon".to_string(),
        "Tue".to_string(),
        "Wed".to_string(),
        "Thu".to_string(),
        "Fri".to_string(),
        "Sat".to_string(),
        "Sun".to_string(),
    ]
}

impl Default for TrainingScheduleConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            start_time_local: default_schedule_start(),
            end_time_local: default_schedule_end(),
            days_of_week: default_all_days(),
            pause_on_active_query: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingScheduleStatus {
    pub enabled: bool,
    pub active: bool,
    pub remaining_secs: i64,
    pub next_start_label: String,
    pub window_label: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingSelectionConfig {
    #[serde(default)]
    pub method: TrainingMethod,
    #[serde(default = "default_dataset_packs")]
    pub datasets: Vec<DatasetPackSelection>,
    #[serde(default)]
    pub auto_dataset_packs: bool,
    #[serde(default)]
    pub auto_pack_rationale: String,
    #[serde(default)]
    pub schedule: TrainingScheduleConfig,
    #[serde(default)]
    pub base_model_tag: String,
    #[serde(default)]
    pub base_model_digest: String,
    #[serde(default, deserialize_with = "de_opt_lossy")]
    pub last_advisor_snapshot: Option<TrainingAdvisorRecommendation>,
}

fn default_dataset_packs() -> Vec<DatasetPackSelection> {
    vec![
        DatasetPackSelection {
            pack_id: "coding".to_string(),
            weight: 0.6,
            custom_path: None,
            custom_hf_repo: None,
            custom_format: None,
        },
        DatasetPackSelection {
            pack_id: "general".to_string(),
            weight: 0.4,
            custom_path: None,
            custom_hf_repo: None,
            custom_format: None,
        },
    ]
}

impl Default for TrainingSelectionConfig {
    fn default() -> Self {
        Self {
            method: TrainingMethod::Sft,
            datasets: default_dataset_packs(),
            auto_dataset_packs: false,
            auto_pack_rationale: String::new(),
            schedule: TrainingScheduleConfig::default(),
            base_model_tag: String::new(),
            base_model_digest: String::new(),
            last_advisor_snapshot: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum RoutingMode {
    #[serde(alias = "Low", alias = "LOW")]
    Low,
    #[default]
    #[serde(alias = "Medium", alias = "MEDIUM", alias = "med", alias = "MED")]
    Medium,
    #[serde(alias = "Aggressive", alias = "AGGRESSIVE", alias = "agg", alias = "AGG")]
    Aggressive,
}

impl RoutingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            RoutingMode::Low => "low",
            RoutingMode::Medium => "medium",
            RoutingMode::Aggressive => "aggressive",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            RoutingMode::Low => "LOW (CLOUD-FIRST)",
            RoutingMode::Medium => "MEDIUM (RECOMMENDED)",
            RoutingMode::Aggressive => "AGGRESSIVE (MAX OFFLOAD)",
        }
    }

    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" | "cloud" | "cloud-first" | "minimal" => Some(RoutingMode::Low),
            "medium" | "med" | "balanced" | "default" | "recommended" => Some(RoutingMode::Medium),
            "aggressive" | "agg" | "max" | "local-first" => Some(RoutingMode::Aggressive),
            _ => None,
        }
    }
}

impl std::fmt::Display for RoutingMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingConfig {
    #[serde(default)]
    pub mode: RoutingMode,
    #[serde(default = "default_true")]
    pub auto_escalate_on_failure: bool,
    #[serde(default = "default_max_local_retries")]
    pub max_local_retries: u8,
    #[serde(default = "default_true")]
    pub zero_llm_always_on: bool,
    #[serde(default = "default_safe_kv_percent")]
    pub safe_kv_percent: u8,
    #[serde(default = "default_true")]
    pub calibration_enabled: bool,
    #[serde(default = "default_true")]
    pub oscillation_guard_enabled: bool,
    #[serde(default = "default_net_token_margin")]
    pub net_token_margin: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_override_bps: Option<u32>,
}

fn default_max_local_retries() -> u8 {
    1
}

fn default_safe_kv_percent() -> u8 {
    80
}

fn default_net_token_margin() -> u32 {
    40
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            mode: RoutingMode::Medium,
            auto_escalate_on_failure: true,
            max_local_retries: 1,
            zero_llm_always_on: true,
            safe_kv_percent: 80,
            calibration_enabled: true,
            oscillation_guard_enabled: true,
            net_token_margin: 40,
            lambda_override_bps: None,
        }
    }
}

impl RoutingConfig {
    pub fn with_mode(mode: RoutingMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerModeConfig {
    #[serde(default = "default_server_mode_level")]
    pub level: String,
    #[serde(default = "default_true")]
    pub auto_restore_on_reboot: bool,
}

fn default_server_mode_level() -> String {
    "medium".to_string()
}

impl Default for ServerModeConfig {
    fn default() -> Self {
        Self {
            level: default_server_mode_level(),
            auto_restore_on_reboot: true,
        }
    }
}

impl ServerModeConfig {
    pub fn normalize_level(raw: &str) -> String {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" | "light" => "low".to_string(),
            "aggressive" | "agg" | "dedicatedai" | "dedicated" | "max" => "aggressive".to_string(),
            _ => "medium".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloConfig {
    #[serde(default = "default_schema_v2")]
    pub schema_version: u32,
    #[serde(default = "default_config_version")]
    pub config_version: u64,
    #[serde(default)]
    pub role: OfloRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connectivity_role: Option<ConnectivityRole>,
    #[serde(default)]
    pub network_link_mode: crate::cluster::models::ClusterNetworkLinkMode,
    #[serde(default = "default_machine_name")]
    pub machine_name: String,
    #[serde(default)]
    pub lan_host: Option<LanHostBinding>,
    #[serde(default)]
    pub last_known_lan_host: Option<LanHostBinding>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub connected_harnesses: Vec<String>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub opted_out_harnesses: Vec<String>,
    #[serde(default)]
    pub server_mode: ServerModeConfig,
    #[serde(default)]
    pub active_model: ActiveModelSelection,
    #[serde(default)]
    pub slots: SlotConfig,
    #[serde(default)]
    pub training: TrainingSelectionConfig,
    #[serde(default)]
    pub routing: RoutingConfig,
    #[serde(default)]
    pub strata_mode: crate::strata::StrataMode,
    #[serde(default)]
    pub cluster: crate::cluster::models::ClusterConfig,
    #[serde(default, deserialize_with = "de_string_or_vec_default")]
    pub model_dirs: Vec<String>,
    #[serde(default)]
    pub ollama_models_dir: String,
    #[serde(default)]
    pub training_dir: String,
    #[serde(default = "Utc::now")]
    pub updated_utc: DateTime<Utc>,
}

impl OfloConfig {
    /// Returns the canonical 5-role [`ConnectivityRole`], migrating seamlessly from legacy
    /// `{ role, cluster.isCoordinator, cluster.nodeMode }` fields when `connectivityRole` is absent.
    pub fn effective_connectivity_role(&self) -> ConnectivityRole {
        if let Some(role) = self.connectivity_role {
            return role;
        }
        ConnectivityRole::from_legacy(
            self.role,
            self.cluster.is_coordinator,
            self.cluster.effective_node_mode(),
        )
    }

    /// Updates `connectivity_role` and keeps legacy `{ role, cluster.enabled, cluster.is_coordinator,
    /// cluster.node_mode }` fields synchronized for full backwards compatibility.
    pub fn set_connectivity_role(&mut self, role: ConnectivityRole) {
        self.connectivity_role = Some(role);
        let (legacy_role, is_coord, node_mode) = role.to_legacy();
        self.role = legacy_role;
        self.cluster.enabled = matches!(
            role,
            ConnectivityRole::ClusterServer | ConnectivityRole::ClusterWorker
        );
        self.cluster.set_node_mode(node_mode);
        self.cluster.is_coordinator = is_coord;
    }
}

fn default_schema_v2() -> u32 {
    2
}

fn default_config_version() -> u64 {
    1
}

fn default_machine_name() -> String {
    std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "oflo-pc".to_string())
}

impl Default for OfloConfig {
    fn default() -> Self {
        Self {
            schema_version: 2,
            config_version: 1,
            role: OfloRole::Standalone,
            connectivity_role: None,
            network_link_mode: crate::cluster::models::ClusterNetworkLinkMode::Lan,
            machine_name: default_machine_name(),
            lan_host: None,
            last_known_lan_host: None,
            connected_harnesses: Vec::new(),
            opted_out_harnesses: Vec::new(),
            server_mode: ServerModeConfig::default(),
            active_model: ActiveModelSelection::default(),
            slots: SlotConfig::default(),
            training: TrainingSelectionConfig::default(),
            routing: RoutingConfig::default(),
            strata_mode: crate::strata::StrataMode::default(),
            cluster: crate::cluster::models::ClusterConfig::default(),
            model_dirs: Vec::new(),
            ollama_models_dir: String::new(),
            training_dir: String::new(),
            updated_utc: Utc::now(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConfigSaveResult {
    pub config: OfloConfig,
    pub changed: bool,
}

// ============================================================================
// DPAPI Secrets
// ============================================================================

#[derive(Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloSecrets {
    #[serde(default, alias = "HostAuthToken")]
    pub host_auth_token: String,
    #[serde(default, alias = "PairedHostToken")]
    pub paired_host_token: String,
    #[serde(default, alias = "AnthropicApiKey")]
    pub anthropic_api_key: String,
    #[serde(default, alias = "OpenaiApiKey")]
    pub openai_api_key: String,
    #[serde(default, alias = "GeminiApiKey")]
    pub gemini_api_key: String,
    #[serde(default, alias = "XaiApiKey")]
    pub xai_api_key: String,
    #[serde(default, alias = "OpenrouterApiKey")]
    pub openrouter_api_key: String,
    #[serde(default, alias = "DeepseekApiKey")]
    pub deepseek_api_key: String,
    #[serde(default, alias = "GithubAccessToken")]
    pub github_access_token: String,
    #[serde(default, alias = "GithubAuthMode")]
    pub github_auth_mode: String,
    #[serde(default, alias = "GithubLogin")]
    pub github_login: String,
    #[serde(default, alias = "HfToken", alias = "HuggingFaceToken")]
    pub hf_token: String,
    #[serde(default, flatten)]
    pub extra_fields: BTreeMap<String, serde_json::Value>,
}

impl fmt::Debug for OfloSecrets {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OfloSecrets")
            .field("host_auth_token", &secret_debug_flag(&self.host_auth_token))
            .field(
                "paired_host_token",
                &secret_debug_flag(&self.paired_host_token),
            )
            .field(
                "anthropic_api_key",
                &secret_debug_flag(&self.anthropic_api_key),
            )
            .field("openai_api_key", &secret_debug_flag(&self.openai_api_key))
            .field("gemini_api_key", &secret_debug_flag(&self.gemini_api_key))
            .field("xai_api_key", &secret_debug_flag(&self.xai_api_key))
            .field(
                "openrouter_api_key",
                &secret_debug_flag(&self.openrouter_api_key),
            )
            .field(
                "deepseek_api_key",
                &secret_debug_flag(&self.deepseek_api_key),
            )
            .field(
                "github_access_token",
                &secret_debug_flag(&self.github_access_token),
            )
            .field("github_auth_mode", &self.github_auth_mode)
            .field("github_login", &self.github_login)
            .field("hf_token", &secret_debug_flag(&self.hf_token))
            .field("extra_field_keys", &self.extra_fields.keys())
            .finish()
    }
}

// ============================================================================
// LAN Discovery, Pairing & Control Plane Wire Models
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LanBeaconPacket {
    pub proto: String,
    #[serde(default)]
    pub host_name: String,
    #[serde(default)]
    pub lan_ip: String,
    #[serde(default = "default_router_port")]
    pub router_port: u16,
    #[serde(default = "default_monitor_port")]
    pub monitor_port: u16,
    #[serde(default)]
    pub gpu_name: String,
    #[serde(default)]
    pub vram_total_mb: i32,
    #[serde(default)]
    pub active_model: String,
    #[serde(default)]
    pub slots: i32,
    #[serde(default)]
    pub pairing_open: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveredLanHost {
    pub host_name: String,
    pub lan_ip: String,
    pub router_port: u16,
    pub monitor_port: u16,
    pub gpu_name: String,
    pub vram_total_mb: i32,
    pub active_model: String,
    pub slots: i32,
    pub pairing_open: bool,
    pub last_seen_utc: DateTime<Utc>,
    #[serde(default)]
    pub cluster_capable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_port: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_class: Option<crate::cluster::models::LinkClass>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PairedClientRecord {
    pub id: String,
    pub client_name: String,
    pub remote_ip: String,
    pub paired_at_utc: DateTime<Utc>,
    pub last_seen_utc: DateTime<Utc>,
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActivePinInfo {
    pub active: bool,
    pub pin: String,
    pub expires_at_utc: Option<DateTime<Utc>>,
    pub remaining_attempts: u32,
    pub lan_ips: Vec<String>,
}

impl fmt::Debug for ActivePinInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActivePinInfo")
            .field("active", &self.active)
            .field("pin", &secret_debug_flag(&self.pin))
            .field("expires_at_utc", &self.expires_at_utc)
            .field("remaining_attempts", &self.remaining_attempts)
            .field("lan_ips", &self.lan_ips)
            .finish()
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PairStartResponse {
    pub pin: String,
    pub expires_at_utc: DateTime<Utc>,
    pub lan_ips: Vec<String>,
    pub host_name: String,
    pub monitor_port: u16,
    pub router_port: u16,
}

impl fmt::Debug for PairStartResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairStartResponse")
            .field("pin", &secret_debug_flag(&self.pin))
            .field("expires_at_utc", &self.expires_at_utc)
            .field("lan_ips", &self.lan_ips)
            .field("host_name", &self.host_name)
            .field("monitor_port", &self.monitor_port)
            .field("router_port", &self.router_port)
            .finish()
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PairClaimRequest {
    pub pin: String,
    #[serde(default)]
    pub client_name: String,
}

impl fmt::Debug for PairClaimRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairClaimRequest")
            .field("pin", &secret_debug_flag(&self.pin))
            .field("client_name", &self.client_name)
            .finish()
    }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PairClaimResponse {
    pub token: String,
    pub host_name: String,
    pub lan_ip: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lan_ips: Vec<String>,
    pub router_port: u16,
    pub monitor_port: u16,
    pub paired_at_utc: DateTime<Utc>,
    pub config: OfloConfig,
}

impl fmt::Debug for PairClaimResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairClaimResponse")
            .field("token", &secret_debug_flag(&self.token))
            .field("host_name", &self.host_name)
            .field("lan_ip", &self.lan_ip)
            .field("lan_ips", &self.lan_ips)
            .field("router_port", &self.router_port)
            .field("monitor_port", &self.monitor_port)
            .field("paired_at_utc", &self.paired_at_utc)
            .field("config", &"<omitted>")
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloHostInfo {
    pub app: String,
    pub host_name: String,
    pub role: OfloRole,
    pub lan_ips: Vec<String>,
    pub router_port: u16,
    pub monitor_port: u16,
    pub gpu_name: String,
    pub vram_total_mb: i32,
    pub active_model: String,
    pub slots: i32,
    pub pairing_open: bool,
    pub config_version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloRevokeResponse {
    pub ok: bool,
    pub revoked_clients: usize,
    pub token_rotated: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloModelsResponse {
    pub models: Vec<OllamaModelDescriptor>,
    pub active_model_tag: String,
    pub gpu_vram_total_mb: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloModelPullRequest {
    pub tag: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloModelPullStartResponse {
    pub ok: bool,
    pub tag: String,
    pub message: String,
    pub state: Option<ModelPullState>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloApplyModelRequest {
    pub tag: String,
    #[serde(default)]
    pub slot_mode: Option<SlotAllocationMode>,
    #[serde(default)]
    pub manual_slots: Option<i32>,
    #[serde(default)]
    pub kv_cache_type: Option<String>,
    #[serde(default = "default_true")]
    pub allow_ollama_fallback: bool,
    #[serde(default = "default_true")]
    pub restart_engine: bool,
    #[serde(default)]
    pub context_mode: Option<ContextWindowMode>,
    #[serde(default)]
    pub manual_context_tokens: Option<i32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloApplySlotsRequest {
    pub mode: SlotAllocationMode,
    #[serde(default)]
    pub manual_count: Option<i32>,
    #[serde(default)]
    pub kv_cache_type: Option<String>,
    #[serde(default = "default_true")]
    pub restart_engine: bool,
    #[serde(default)]
    pub context_mode: Option<ContextWindowMode>,
    #[serde(default)]
    pub manual_context_tokens: Option<i32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineApplyResult {
    pub ok: bool,
    pub message: String,
    pub config: OfloConfig,
    #[serde(default)]
    pub rolled_back: bool,
    #[serde(default)]
    pub error_detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloTrainingConfigResponse {
    pub ok: bool,
    pub message: String,
    pub config: Option<OfloConfig>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfloRoutingConfigResponse {
    pub ok: bool,
    pub message: String,
    pub routing: RoutingConfig,
    #[serde(default)]
    pub config: Option<OfloConfig>,
}

// ============================================================================
// Harnesses Registry v2
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HarnessConfigTarget {
    pub path: String,
    #[serde(default = "default_json_format")]
    pub format: String,
    #[serde(default)]
    pub pointer: String,
    #[serde(default)]
    pub entry_key: String,
    #[serde(default)]
    pub entry_shape: String,
    #[serde(default)]
    pub openai_provider_pointer: Option<String>,
}

fn default_json_format() -> String {
    "json".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HarnessSessionSource {
    pub kind: String,
    pub path: String,
    #[serde(default)]
    pub aux_path: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HarnessUsageSource {
    pub kind: String,
    pub path: String,
    #[serde(default)]
    pub aux_path: Option<String>,
    #[serde(default)]
    pub provenance: String,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HarnessDescriptor {
    pub id: String,
    pub display_name: String,
    #[serde(default)]
    pub short_badge: String,
    pub category: String,
    pub connect_mode: String,
    #[serde(default = "default_dark_accent")]
    pub accent_color_dark: String,
    #[serde(default = "default_light_accent")]
    pub accent_color_light: String,
    #[serde(default)]
    pub detect_paths: Vec<String>,
    #[serde(default)]
    pub executables: Vec<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default = "default_mcp_key")]
    pub mcp_server_key: String,
    #[serde(default)]
    pub openai_compatible: bool,
    #[serde(default)]
    pub cloud_usage_provider: String,
    #[serde(default)]
    pub config_targets: Vec<HarnessConfigTarget>,
    /// Legacy v1 fallback
    #[serde(default)]
    pub config_target: Option<HarnessConfigTarget>,
    #[serde(default)]
    pub session_sources: Vec<HarnessSessionSource>,
    #[serde(default)]
    pub usage_sources: Vec<HarnessUsageSource>,
}

fn default_dark_accent() -> String {
    "#4DA6FF".to_string()
}
fn default_light_accent() -> String {
    "#0057B8".to_string()
}
fn default_mcp_key() -> String {
    "local-aide".to_string()
}

impl HarnessDescriptor {
    pub fn primary_config_target(&self) -> Option<&HarnessConfigTarget> {
        self.config_targets
            .first()
            .or(self.config_target.as_ref())
    }

    pub fn all_config_targets(&self) -> Vec<&HarnessConfigTarget> {
        if !self.config_targets.is_empty() {
            self.config_targets.iter().collect()
        } else {
            self.config_target.as_ref().into_iter().collect()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UniversalHarnessTemplate {
    pub openai_base_url_template: String,
    pub api_key_placeholder: String,
    pub mcp_server_name: String,
    #[serde(default)]
    pub mcp_binary_name: String,
    #[serde(default)]
    pub mcp_script_rel_path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HarnessRegistryDocument {
    pub schema_version: u32,
    pub universal: UniversalHarnessTemplate,
    pub harnesses: Vec<HarnessDescriptor>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HarnessStatus {
    pub id: String,
    pub display_name: String,
    pub short_badge: String,
    pub category: String,
    pub connect_mode: String,
    pub accent_color_dark: String,
    pub accent_color_light: String,
    pub installed: bool,
    pub connected: bool,
    pub detected_path: String,
    pub resolved_config_path: String,
    pub capabilities: Vec<String>,
    pub status_note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HarnessActionResult {
    pub ok: bool,
    pub harness_id: String,
    pub action: String,
    pub message: String,
    #[serde(default)]
    pub backup_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UniversalHarnessSnippet {
    pub openai_base_url: String,
    pub ollama_base_url: String,
    pub api_key_placeholder: String,
    pub active_model_tag: String,
    pub mcp_json: String,
    pub openai_env_snippet: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenAiEndpointTestResult {
    pub ok: bool,
    pub status_code: u16,
    pub message: String,
    pub models: Vec<String>,
}

// ============================================================================
// Telemetry v3, ActiveJob, Pricing, StatsSnapshot & TrainingStatus
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum PricingSource {
    UserOverride,
    LiteLlmCache,
    EmbeddedBaseline,
    #[default]
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum PricingMatchKind {
    Exact,
    Normalized,
    FamilyLatest,
    #[default]
    Unavailable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ModelRate {
    #[serde(rename = "inputPer1MUsd", alias = "inputPer1mUsd")]
    pub input_per_1m_usd: f64,
    #[serde(rename = "outputPer1MUsd", alias = "outputPer1mUsd")]
    pub output_per_1m_usd: f64,
    #[serde(default, rename = "cacheReadPer1MUsd", alias = "cacheReadPer1mUsd")]
    pub cache_read_per_1m_usd: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct PricingResolution {
    pub requested_model: String,
    pub matched_model: String,
    pub rate: ModelRate,
    pub source: PricingSource,
    pub match_kind: PricingMatchKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryEvent {
    #[serde(default)]
    pub ts: String,
    #[serde(default)]
    pub job_id: String,
    #[serde(default)]
    pub slot: i32,
    #[serde(default)]
    pub source_host: String,
    #[serde(default)]
    pub caller: String,
    #[serde(default)]
    pub caller_harness: String,
    #[serde(default)]
    pub caller_model: String,
    #[serde(default)]
    pub caller_chat_id: String,
    #[serde(default)]
    pub workspace_root: String,
    #[serde(default)]
    pub target_host: String,
    #[serde(default)]
    pub model: String,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub prompt_tokens: i64,
    #[serde(default)]
    pub completion_tokens: i64,
    #[serde(default)]
    pub tokens_per_sec: f64,
    #[serde(default)]
    pub duration_ms: i64,
    #[serde(default)]
    pub cache_hit: bool,
    #[serde(default = "default_done_status")]
    pub status: String,
    #[serde(default = "default_telemetry_schema_v3")]
    pub schema_version: u32,
    #[serde(default)]
    pub tier: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_prompt_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_kv_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unique_context_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub returned_cloud_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net_cloud_tokens_saved: Option<i64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        rename = "resolvedInputPer1M",
        alias = "resolvedInputPer1m"
    )]
    pub resolved_input_per_1m: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        rename = "resolvedOutputPer1M",
        alias = "resolvedOutputPer1m"
    )]
    pub resolved_output_per_1m: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        rename = "resolvedCacheReadPer1M",
        alias = "resolvedCacheReadPer1m"
    )]
    pub resolved_cache_read_per_1m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing_source: Option<PricingSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing_match_kind: Option<PricingMatchKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avoided_cloud_usd: Option<f64>,
    #[serde(default)]
    pub synthetic: bool,
    #[serde(default)]
    pub plugin_overhead: bool,
}

fn default_mode() -> String {
    "prompt".to_string()
}
fn default_done_status() -> String {
    "done".to_string()
}
fn default_telemetry_schema_v3() -> u32 {
    3
}

impl Default for TelemetryEvent {
    fn default() -> Self {
        Self {
            ts: String::new(),
            job_id: String::new(),
            slot: 0,
            source_host: String::new(),
            caller: String::new(),
            caller_harness: String::new(),
            caller_model: String::new(),
            caller_chat_id: String::new(),
            workspace_root: String::new(),
            target_host: String::new(),
            model: String::new(),
            mode: default_mode(),
            summary: String::new(),
            prompt_tokens: 0,
            completion_tokens: 0,
            tokens_per_sec: 0.0,
            duration_ms: 0,
            cache_hit: false,
            status: default_done_status(),
            schema_version: 3,
            tier: String::new(),
            raw_prompt_tokens: None,
            cached_kv_tokens: None,
            unique_context_tokens: None,
            returned_cloud_tokens: None,
            net_cloud_tokens_saved: None,
            resolved_input_per_1m: None,
            resolved_output_per_1m: None,
            resolved_cache_read_per_1m: None,
            pricing_source: None,
            pricing_match_kind: None,
            avoided_cloud_usd: None,
            synthetic: false,
            plugin_overhead: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveJob {
    pub job_id: String,
    pub slot: i32,
    #[serde(default)]
    pub source_host: String,
    #[serde(default)]
    pub caller: String,
    #[serde(default)]
    pub caller_model: String,
    #[serde(default)]
    pub caller_chat_id: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub summary: String,
    pub started_utc: DateTime<Utc>,
    #[serde(default)]
    pub elapsed_sec: i64,
    #[serde(default)]
    pub live_tps: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    #[serde(default)]
    pub available: bool,
    #[serde(default = "default_unavailable")]
    pub name: String,
    #[serde(default)]
    pub utilization_pct: i32,
    #[serde(default)]
    pub vram_used_mb: i32,
    #[serde(default)]
    pub vram_total_mb: i32,
    #[serde(default)]
    pub temp_c: f64,
}

fn default_unavailable() -> String {
    "Unavailable".to_string()
}

impl Default for GpuInfo {
    fn default() -> Self {
        Self {
            available: false,
            name: default_unavailable(),
            utilization_pct: 0,
            vram_used_mb: 0,
            vram_total_mb: 0,
            temp_c: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct OllamaModelInfo {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub size_vram_mb: i64,
    #[serde(default)]
    pub context_length: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ModeStat {
    pub mode: String,
    pub count: usize,
    pub tokens_saved: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct IntelligenceBreakdown {
    #[serde(default)]
    pub coding: f64,
    #[serde(default)]
    pub knowledge_work: f64,
    #[serde(default)]
    pub science: f64,
    #[serde(default)]
    pub general: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct TestingLossCategoryModel {
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub count: i32,
    #[serde(default)]
    pub macro_loss: f64,
    #[serde(default)]
    pub micro_loss: f64,
    #[serde(default)]
    pub weight: f64,
    #[serde(default)]
    pub paired_delta: Option<f64>,
    #[serde(default)]
    pub paired_se: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct FitStatusModel {
    #[serde(default)]
    pub round: i32,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub subtype: Option<String>,
    #[serde(default)]
    pub severity: String,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub explanation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingStatus {
    #[serde(default = "default_idle")]
    pub state: String,
    #[serde(default)]
    pub stage: String,
    #[serde(default)]
    pub stage_detail: String,
    #[serde(default)]
    pub stage_index: i32,
    #[serde(default = "default_five")]
    pub stage_total: i32,
    #[serde(default)]
    pub started_utc: String,
    #[serde(default)]
    pub updated_utc: String,
    #[serde(default)]
    pub elapsed_sec: i64,
    #[serde(default)]
    pub eta_sec: Option<i64>,
    #[serde(default)]
    pub step: i32,
    #[serde(default)]
    pub total_steps: i32,
    #[serde(default)]
    pub epoch: f64,
    #[serde(default)]
    pub total_epochs: f64,
    #[serde(default)]
    pub progress_pct: f64,
    #[serde(default)]
    pub loss: Option<f64>,
    #[serde(default)]
    pub start_loss: Option<f64>,
    #[serde(default)]
    pub best_loss: Option<f64>,
    #[serde(default)]
    pub eval_loss: Option<f64>,
    #[serde(default)]
    pub learning_rate: Option<f64>,
    #[serde(default)]
    pub grad_norm: Option<f64>,
    #[serde(default)]
    pub train_tokens_per_sec: f64,
    #[serde(default)]
    pub samples_per_sec: f64,
    #[serde(default, deserialize_with = "de_null_default")]
    pub loss_history: Vec<f64>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub eval_loss_history: Vec<f64>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub testing_loss_history: Vec<f64>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub testing_loss_step_indices: Vec<i32>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub loss_step_indices: Vec<i32>,
    #[serde(default)]
    pub dataset_rows: i32,
    #[serde(default)]
    pub holdout_rows: i32,
    #[serde(default)]
    pub adapter_version: String,
    #[serde(default)]
    pub base_model_label: String,
    #[serde(default)]
    pub lora_config_summary: String,
    #[serde(default)]
    pub base_intelligence_score: Option<f64>,
    #[serde(default)]
    pub current_intelligence_score: Option<f64>,
    #[serde(default)]
    pub intelligence_breakdown: Option<IntelligenceBreakdown>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub log_tail: Vec<String>,
    #[serde(default)]
    pub last_result: String,
    #[serde(default = "default_base_ver")]
    pub active_version: String,
    #[serde(default)]
    pub pid: Option<u32>,
    #[serde(default)]
    pub continuous_enabled: bool,
    #[serde(default)]
    pub stop_requested: bool,
    #[serde(default)]
    pub round: i32,
    #[serde(default)]
    pub promoted_count: i32,
    #[serde(default)]
    pub testing_loss: Option<f64>,
    #[serde(default)]
    pub base_testing_loss: Option<f64>,
    #[serde(default)]
    pub best_testing_loss: Option<f64>,
    #[serde(default)]
    pub live_testing_loss: Option<f64>,
    #[serde(default)]
    pub audit_testing_loss: Option<f64>,
    #[serde(default)]
    pub global_step: i32,
    #[serde(default)]
    pub completed_rounds: i32,
    #[serde(default)]
    pub highest_version_num: i32,
    #[serde(default)]
    pub consecutive_rejections: i32,
    #[serde(default = "default_three")]
    pub max_consecutive_rejections: i32,
    #[serde(default)]
    pub loop_health: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_eval_loss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_adapter_version: Option<String>,
    #[serde(default)]
    pub rollback_count: u32,
    #[serde(default)]
    pub consecutive_failures: u32,
    #[serde(default)]
    pub restart_count: u32,
    #[serde(default)]
    pub active_model_digest: String,
    #[serde(default)]
    pub fit: Option<FitStatusModel>,
    #[serde(default)]
    pub method: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub datasets: Vec<String>,
    #[serde(default)]
    pub base_model_tag: String,
    #[serde(default)]
    pub base_model_digest: String,
    #[serde(default)]
    pub grpo_mean_reward: Option<f64>,
    #[serde(default)]
    pub grpo_pass_rate: Option<f64>,
    #[serde(default)]
    pub grpo_kl_divergence: Option<f64>,
    #[serde(default)]
    pub dpo_reward_margin: Option<f64>,
    #[serde(default)]
    pub dpo_win_accuracy: Option<f64>,
    #[serde(default)]
    pub training_session_id: String,
    #[serde(default)]
    pub run_origin: String,
    #[serde(default)]
    pub fresh_session: bool,
    #[serde(default)]
    pub parallelism_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degraded_solo_reason: Option<String>,
    #[serde(default)]
    pub fresh_testing_loss: Option<f64>,
    #[serde(default)]
    pub micro_testing_loss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub testing_loss_categories: Option<serde_json::Value>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub fit_timeline: Vec<serde_json::Value>,
    #[serde(default)]
    pub candidate_version: String,
    #[serde(default)]
    pub cluster_training_active: bool,
    #[serde(default, deserialize_with = "de_null_default")]
    pub participating_nodes: Vec<String>,
    #[serde(default)]
    pub sync_strategy: String,
    #[serde(default)]
    pub combined_vram_mb: u64,
    #[serde(default)]
    pub cluster_sync_round: i32,
    #[serde(default)]
    pub cluster_coordinator_url: String,
    #[serde(default)]
    pub container_engine: bool,
    #[serde(default)]
    pub trainer_backend: String,
    #[serde(default)]
    pub hardware_backend: String,
    #[serde(default)]
    pub runtime_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_link_class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtt_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goodput_mbps: Option<f64>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub devices: Vec<crate::cluster::container_train::ContainerNodeTelemetryDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strata_training: Option<crate::strata::StrataTrainingTelemetryDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exported_gguf_lora_path: Option<String>,
}

fn default_idle() -> String {
    "idle".to_string()
}
fn default_five() -> i32 {
    5
}
fn default_three() -> i32 {
    3
}
fn default_base_ver() -> String {
    "base".to_string()
}

impl Default for TrainingStatus {
    fn default() -> Self {
        Self {
            state: default_idle(),
            stage: String::new(),
            stage_detail: String::new(),
            stage_index: 0,
            stage_total: 5,
            started_utc: String::new(),
            updated_utc: String::new(),
            elapsed_sec: 0,
            eta_sec: None,
            step: 0,
            total_steps: 0,
            epoch: 0.0,
            total_epochs: 0.0,
            progress_pct: 0.0,
            loss: None,
            start_loss: None,
            best_loss: None,
            eval_loss: None,
            learning_rate: None,
            grad_norm: None,
            train_tokens_per_sec: 0.0,
            samples_per_sec: 0.0,
            loss_history: Vec::new(),
            eval_loss_history: Vec::new(),
            testing_loss_history: Vec::new(),
            testing_loss_step_indices: Vec::new(),
            loss_step_indices: Vec::new(),
            dataset_rows: 0,
            holdout_rows: 0,
            adapter_version: String::new(),
            base_model_label: String::new(),
            lora_config_summary: String::new(),
            base_intelligence_score: None,
            current_intelligence_score: None,
            intelligence_breakdown: None,
            log_tail: Vec::new(),
            last_result: String::new(),
            active_version: default_base_ver(),
            pid: Some(0),
            continuous_enabled: false,
            stop_requested: false,
            round: 0,
            promoted_count: 0,
            testing_loss: None,
            base_testing_loss: None,
            best_testing_loss: None,
            live_testing_loss: None,
            audit_testing_loss: None,
            global_step: 0,
            completed_rounds: 0,
            highest_version_num: 0,
            consecutive_rejections: 0,
            max_consecutive_rejections: 3,
            loop_health: String::new(),
            pause_reason: None,
            best_eval_loss: None,
            best_adapter_version: None,
            rollback_count: 0,
            consecutive_failures: 0,
            restart_count: 0,
            active_model_digest: String::new(),
            fit: None,
            method: String::new(),
            datasets: Vec::new(),
            base_model_tag: String::new(),
            base_model_digest: String::new(),
            grpo_mean_reward: None,
            grpo_pass_rate: None,
            grpo_kl_divergence: None,
            dpo_reward_margin: None,
            dpo_win_accuracy: None,
            training_session_id: String::new(),
            run_origin: String::new(),
            fresh_session: false,
            parallelism_mode: String::new(),
            cluster_error: None,
            degraded_solo_reason: None,
            fresh_testing_loss: None,
            micro_testing_loss: None,
            testing_loss_categories: None,
            fit_timeline: Vec::new(),
            candidate_version: String::new(),
            cluster_training_active: false,
            participating_nodes: Vec::new(),
            sync_strategy: String::new(),
            combined_vram_mb: 0,
            cluster_sync_round: 0,
            cluster_coordinator_url: String::new(),
            container_engine: false,
            trainer_backend: String::new(),
            hardware_backend: String::new(),
            runtime_mode: String::new(),
            active_link_class: None,
            rtt_ms: None,
            goodput_mbps: None,
            devices: Vec::new(),
            strata_training: None,
            exported_gguf_lora_path: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct RouterSlotInfo {
    pub id: i32,
    pub busy: bool,
    #[serde(default)]
    pub lane: Option<String>,
    #[serde(default)]
    pub has_prefix: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct RouterStatusSnapshot {
    #[serde(default)]
    pub engine: String,
    #[serde(default)]
    pub upstream: String,
    #[serde(default)]
    pub locked: bool,
    #[serde(default)]
    pub lock_reason: Option<String>,
    #[serde(default = "default_five")]
    pub max_slots: i32,
    #[serde(default)]
    pub queue_depth: i32,
    #[serde(default)]
    pub slots: Vec<RouterSlotInfo>,
    #[serde(default)]
    pub load_mode: String,
    #[serde(default)]
    pub cache_ram_mib: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PauseForQueryState {
    pub paused_at_utc: String,
    pub last_touch_utc: String,
    #[serde(default = "default_query_reason")]
    pub reason: String,
    #[serde(default = "default_idle_resume_secs")]
    pub idle_resume_secs: i32,
    #[serde(default)]
    pub was_continuous: bool,
    #[serde(default)]
    pub was_in_scheduled_window: bool,
}

fn default_query_reason() -> String {
    "query".to_string()
}
fn default_idle_resume_secs() -> i32 {
    120
}

// ============================================================================
// Server Mode Models (with ReclaimedMetrics)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ServerModePhase {
    #[default]
    NotInstalled,
    NormalDesktop,
    Applying,
    ServerModeSafe,
    #[serde(rename = "ServerModeDedicatedAI_RebootPending")]
    ServerModeDedicatedAiRebootPending,
    #[serde(rename = "ServerModeDedicatedAI_Active")]
    ServerModeDedicatedAiActive,
    Restoring,
    #[serde(rename = "NormalDesktop_RebootPending")]
    NormalDesktopRebootPending,
    Degraded,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ServerModeProfile {
    Safe,
    #[serde(rename = "DedicatedAI")]
    DedicatedAi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ServerModeLevel {
    Low,
    #[default]
    Medium,
    Aggressive,
}

impl ServerModeLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            ServerModeLevel::Low => "low",
            ServerModeLevel::Medium => "medium",
            ServerModeLevel::Aggressive => "aggressive",
        }
    }

    pub fn ps_arg(self) -> &'static str {
        match self {
            ServerModeLevel::Low => "Low",
            ServerModeLevel::Medium => "Medium",
            ServerModeLevel::Aggressive => "Aggressive",
        }
    }

    pub fn parse_strict(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" | "light" => Some(ServerModeLevel::Low),
            "medium" | "med" | "safe" | "balanced" => Some(ServerModeLevel::Medium),
            "aggressive" | "agg" | "dedicatedai" | "dedicated" | "max" => {
                Some(ServerModeLevel::Aggressive)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ServerModeActionKind {
    ApplySafe,
    #[serde(rename = "ApplyDedicatedAI")]
    ApplyDedicatedAi,
    ApplyClusterAppliance,
    SweepProcesses,
    RestoreLive,
    RestoreFull,
    Reconcile,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ReclaimedMetrics {
    #[serde(default)]
    pub before_ram_used_mb: f64,
    #[serde(default)]
    pub after_ram_used_mb: f64,
    #[serde(default)]
    pub ram_reclaimed_mb: f64,
    #[serde(default)]
    pub cpu_delta_pct: f64,
    #[serde(default)]
    pub gpu_vram_freed_mb: f64,
    #[serde(default)]
    pub processes_trimmed_count: i32,
    #[serde(default)]
    pub services_suspended_count: i32,
    #[serde(default)]
    pub active_power_plan: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ServerModeSummary {
    #[serde(default)]
    pub ram_freed_mb: f64,
    #[serde(default)]
    pub services_modified: i32,
    #[serde(default)]
    pub tasks_disabled: i32,
    #[serde(default)]
    pub defender_exclusions_added: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerModeSnapshot {
    #[serde(default = "default_schema_v2")]
    pub schema_version: u32,
    #[serde(default = "default_not_installed")]
    pub phase: String,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub active_profile: Option<String>,
    #[serde(default)]
    pub boot_tier_applied: bool,
    #[serde(default)]
    pub reboot_pending: bool,
    #[serde(default, deserialize_with = "de_null_default")]
    pub reboot_reasons: Vec<String>,
    #[serde(default)]
    pub applied_at_utc: Option<String>,
    #[serde(default)]
    pub applied_at_boot_utc: Option<String>,
    #[serde(default)]
    pub restored_at_utc: Option<String>,
    #[serde(default)]
    pub restored_at_boot_utc: Option<String>,
    #[serde(default)]
    pub last_updated_utc: Option<String>,
    #[serde(default)]
    pub machine_name: String,
    #[serde(default)]
    pub helper_installed: bool,
    #[serde(default, deserialize_with = "de_null_default")]
    pub failed_modules: Vec<String>,
    #[serde(default)]
    pub summary: Option<ServerModeSummary>,
    #[serde(default)]
    pub reclaimed: Option<ReclaimedMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<ReclaimedMetrics>,
    // Flat metrics fields emitted by PowerShell ServerMode.Core.psm1 v2:
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_ram_used_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_ram_used_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_reclaimed_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_delta_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_vram_freed_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processes_trimmed_count: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub services_suspended_count: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_power_plan: Option<String>,
    // V2.1 3-mode live hardware & safety telemetry
    #[serde(default)]
    pub active_level: String,
    #[serde(default)]
    pub gpu_vram_total_mb: f64,
    #[serde(default)]
    pub gpu_vram_used_mb: f64,
    #[serde(default)]
    pub gpu_vram_free_mb: f64,
    #[serde(default)]
    pub gpu_temp_c: f64,
    #[serde(default)]
    pub gpu_util_pct: f64,
    #[serde(default)]
    pub ram_total_gb: f64,
    #[serde(default)]
    pub ram_free_gb: f64,
    #[serde(default)]
    pub paired_client_count: i32,
    #[serde(default = "default_true")]
    pub reboot_safe: bool,
    #[serde(default)]
    pub stopped_service_count: i32,
    #[serde(default)]
    pub trimmed_process_count: i32,
}

fn default_not_installed() -> String {
    "NotInstalled".to_string()
}

impl Default for ServerModeSnapshot {
    fn default() -> Self {
        Self {
            schema_version: 2,
            phase: default_not_installed(),
            enabled: false,
            active_profile: None,
            boot_tier_applied: false,
            reboot_pending: false,
            reboot_reasons: Vec::new(),
            applied_at_utc: None,
            applied_at_boot_utc: None,
            restored_at_utc: None,
            restored_at_boot_utc: None,
            last_updated_utc: None,
            machine_name: default_machine_name(),
            helper_installed: false,
            failed_modules: Vec::new(),
            summary: None,
            reclaimed: None,
            metrics: None,
            before_ram_used_mb: None,
            after_ram_used_mb: None,
            ram_reclaimed_mb: None,
            cpu_delta_pct: None,
            gpu_vram_freed_mb: None,
            processes_trimmed_count: None,
            services_suspended_count: None,
            active_power_plan: None,
            active_level: String::new(),
            gpu_vram_total_mb: 0.0,
            gpu_vram_used_mb: 0.0,
            gpu_vram_free_mb: 0.0,
            gpu_temp_c: 0.0,
            gpu_util_pct: 0.0,
            ram_total_gb: 0.0,
            ram_free_gb: 0.0,
            paired_client_count: 0,
            reboot_safe: true,
            stopped_service_count: 0,
            trimmed_process_count: 0,
        }
    }
}

impl ServerModeSnapshot {
    pub fn parsed_phase(&self) -> ServerModePhase {
        match self.phase.trim().to_ascii_lowercase().as_str() {
            "notinstalled" => ServerModePhase::NotInstalled,
            "normaldesktop" => ServerModePhase::NormalDesktop,
            "applying" => ServerModePhase::Applying,
            "servermodesafe" => ServerModePhase::ServerModeSafe,
            "servermodededicatedai_rebootpending" => {
                ServerModePhase::ServerModeDedicatedAiRebootPending
            }
            "servermodededicatedai_active" => ServerModePhase::ServerModeDedicatedAiActive,
            "restoring" => ServerModePhase::Restoring,
            "normaldesktop_rebootpending" => ServerModePhase::NormalDesktopRebootPending,
            "degraded" => ServerModePhase::Degraded,
            _ => ServerModePhase::Unknown,
        }
    }

    pub fn effective_reclaimed(&self) -> ReclaimedMetrics {
        if let Some(ref r) = self.reclaimed {
            return r.clone();
        }
        if let Some(ref m) = self.metrics {
            return m.clone();
        }
        ReclaimedMetrics {
            before_ram_used_mb: self.before_ram_used_mb.unwrap_or(0.0),
            after_ram_used_mb: self.after_ram_used_mb.unwrap_or(0.0),
            ram_reclaimed_mb: self
                .ram_reclaimed_mb
                .or_else(|| self.summary.as_ref().map(|s| s.ram_freed_mb))
                .unwrap_or(0.0),
            cpu_delta_pct: self.cpu_delta_pct.unwrap_or(0.0),
            gpu_vram_freed_mb: self.gpu_vram_freed_mb.unwrap_or(0.0),
            processes_trimmed_count: self.processes_trimmed_count.unwrap_or(0),
            services_suspended_count: self
                .services_suspended_count
                .or_else(|| self.summary.as_ref().map(|s| s.services_modified))
                .unwrap_or(0),
            active_power_plan: self.active_power_plan.clone().unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ServerModeSweptProcess {
    #[serde(default)]
    pub pid: i32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub ram_mb: f64,
    #[serde(default)]
    pub vram_mb: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ServerModeClusterSweepSummary {
    #[serde(default)]
    pub would_kill_count: i32,
    #[serde(default)]
    pub killed_count: i32,
    #[serde(default)]
    pub estimated_reclaimed_mb: f64,
    #[serde(default, deserialize_with = "de_null_default")]
    pub would_kill: Vec<ServerModeSweptProcess>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub killed: Vec<ServerModeSweptProcess>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ServerModeOperationResult {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub operation_id: String,
    #[serde(default)]
    pub action: String,
    #[serde(default)]
    pub exit_code: i32,
    #[serde(default)]
    pub phase_after: String,
    #[serde(default)]
    pub reboot_pending: bool,
    #[serde(default)]
    pub summary: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub errors: Vec<String>,
    #[serde(default)]
    pub finished_utc: Option<String>,
    #[serde(default)]
    pub cancelled_by_user: bool,
    #[serde(default)]
    pub reclaimed: Option<ReclaimedMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<ReclaimedMetrics>,
    #[serde(default)]
    pub would_kill_count: i32,
    #[serde(default)]
    pub killed_count: i32,
    #[serde(default)]
    pub estimated_reclaimed_mb: f64,
    #[serde(default, deserialize_with = "de_null_default")]
    pub would_kill: Vec<ServerModeSweptProcess>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub killed: Vec<ServerModeSweptProcess>,
    #[serde(default)]
    pub cluster_sweep: Option<ServerModeClusterSweepSummary>,
}

impl ServerModeOperationResult {
    pub fn effective_would_kill_count(&self) -> i32 {
        if let Some(ref cs) = self.cluster_sweep {
            if cs.would_kill_count > 0 {
                return cs.would_kill_count;
            }
            if cs.killed_count > 0 {
                return cs.killed_count;
            }
            if !cs.would_kill.is_empty() {
                return cs.would_kill.len() as i32;
            }
            if !cs.killed.is_empty() {
                return cs.killed.len() as i32;
            }
        }
        if self.would_kill_count > 0 {
            self.would_kill_count
        } else if self.killed_count > 0 {
            self.killed_count
        } else if !self.would_kill.is_empty() {
            self.would_kill.len() as i32
        } else {
            self.killed.len() as i32
        }
    }

    pub fn effective_estimated_reclaimed_mb(&self) -> f64 {
        if let Some(ref cs) = self.cluster_sweep {
            if cs.estimated_reclaimed_mb > 0.0 {
                return cs.estimated_reclaimed_mb;
            }
        }
        if self.estimated_reclaimed_mb > 0.0 {
            return self.estimated_reclaimed_mb;
        }
        self.reclaimed
            .as_ref()
            .or(self.metrics.as_ref())
            .map(|r| r.ram_reclaimed_mb + r.gpu_vram_freed_mb)
            .unwrap_or(0.0)
    }

    pub fn effective_swept_processes(&self, dry_run: bool) -> Vec<ServerModeSweptProcess> {
        if let Some(ref cs) = self.cluster_sweep {
            let list = if dry_run { &cs.would_kill } else { &cs.killed };
            if !list.is_empty() {
                return list.clone();
            }
            let alt = if dry_run { &cs.killed } else { &cs.would_kill };
            if !alt.is_empty() {
                return alt.clone();
            }
        }
        let primary = if dry_run { &self.would_kill } else { &self.killed };
        if !primary.is_empty() {
            return primary.clone();
        }
        if dry_run {
            self.killed.clone()
        } else {
            self.would_kill.clone()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerModeActionRequest {
    pub action: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerModeApplyRequest {
    #[serde(default)]
    pub action: Option<String>,
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub level: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StatsSnapshot {
    pub generated_utc: DateTime<Utc>,
    #[serde(default = "default_local")]
    pub source: String,
    #[serde(default)]
    pub server_online: bool,
    #[serde(default)]
    pub quiet_hours: bool,
    #[serde(default)]
    pub active_locked: bool,
    #[serde(default)]
    pub pid_alive: bool,
    #[serde(default)]
    pub paused_for_query: bool,
    #[serde(default)]
    pub server_host: String,
    #[serde(default = "default_five")]
    pub max_slots: i32,
    #[serde(default)]
    pub active_slots: i32,
    #[serde(default)]
    pub current_tps: f64,
    #[serde(default)]
    pub avg_tps: f64,
    #[serde(default)]
    pub peak_tps: f64,
    #[serde(default)]
    pub tps_history: Vec<f64>,
    #[serde(default)]
    pub gpu_history: Vec<f64>,
    #[serde(default)]
    pub vram_history: Vec<f64>,
    #[serde(default)]
    pub total_calls: usize,
    #[serde(default)]
    pub cache_hits: usize,
    #[serde(default)]
    pub cache_hit_rate_pct: f64,
    #[serde(default)]
    pub today_tokens_saved: i64,
    #[serde(default)]
    pub total_tokens_saved: i64,
    #[serde(default)]
    pub total_avoided_cloud_usd: f64,
    #[serde(default)]
    pub gpu: GpuInfo,
    #[serde(default)]
    pub loaded_models: Vec<OllamaModelInfo>,
    #[serde(default)]
    pub active_jobs: Vec<ActiveJob>,
    #[serde(default)]
    pub mode_breakdown: Vec<ModeStat>,
    #[serde(default)]
    pub recent_jobs: Vec<TelemetryEvent>,
    #[serde(default)]
    pub training_status: TrainingStatus,
    #[serde(default)]
    pub server_mode: Option<ServerModeSnapshot>,
    #[serde(default)]
    pub router_status: Option<RouterStatusSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster: Option<crate::cluster::models::NetcodeTelemetry>,
    #[serde(default)]
    pub config_version: u64,
}

fn default_local() -> String {
    "local".to_string()
}

impl Default for StatsSnapshot {
    fn default() -> Self {
        Self {
            generated_utc: Utc::now(),
            source: default_local(),
            server_online: false,
            quiet_hours: false,
            active_locked: false,
            pid_alive: false,
            paused_for_query: false,
            server_host: String::new(),
            max_slots: 5,
            active_slots: 0,
            current_tps: 0.0,
            avg_tps: 0.0,
            peak_tps: 0.0,
            tps_history: Vec::new(),
            gpu_history: Vec::new(),
            vram_history: Vec::new(),
            total_calls: 0,
            cache_hits: 0,
            cache_hit_rate_pct: 0.0,
            today_tokens_saved: 0,
            total_tokens_saved: 0,
            total_avoided_cloud_usd: 0.0,
            gpu: GpuInfo::default(),
            loaded_models: Vec::new(),
            active_jobs: Vec::new(),
            mode_breakdown: Vec::new(),
            recent_jobs: Vec::new(),
            training_status: TrainingStatus::default(),
            server_mode: None,
            router_status: None,
            cluster: None,
            config_version: 0,
        }
    }
}

// ============================================================================
// Unified Usage, Cloud Dashboard & GitHub Models (Open String harness_id!)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TimeWindow {
    Today,
    Days7,
    Days30,
    AllTime,
}

impl TimeWindow {
    pub const ALL: [TimeWindow; 4] = [
        TimeWindow::Today,
        TimeWindow::Days7,
        TimeWindow::Days30,
        TimeWindow::AllTime,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DataProvenance {
    Exact,
    Estimated,
    Hybrid,
    #[default]
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ModelFamily {
    Local,
    Gemini,
    Grok,
    Claude,
    OpenAi,
    DeepSeek,
    Qwen,
    #[default]
    Other,
}

/// Canonical normalized usage event keyed by open `harness_id: String` (zero closed 5-tool enum!).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UsageRecord {
    pub timestamp_utc: DateTime<Utc>,
    pub harness_id: String,
    pub family: ModelFamily,
    pub raw_model_id: String,
    pub canonical_model_name: String,
    pub project_name: String,
    pub uncached_input_tokens: i64,
    pub cache_read_tokens: i64,
    pub output_tokens: i64,
    pub request_count: i32,
    pub exact_cost_usd: Option<f64>,
    pub estimated_cost_usd: f64,
    pub avoided_cloud_usd: f64,
    pub provenance: DataProvenance,
    pub pricing_match_kind: PricingMatchKind,
    pub source_id: String,
}

impl UsageRecord {
    pub fn is_local(&self) -> bool {
        self.harness_id.eq_ignore_ascii_case("local-aide") || self.family == ModelFamily::Local
    }

    pub fn main_tokens(&self) -> i64 {
        self.uncached_input_tokens + self.output_tokens
    }

    pub fn total_input_tokens(&self) -> i64 {
        self.uncached_input_tokens + self.cache_read_tokens
    }

    pub fn total_tokens(&self) -> i64 {
        self.uncached_input_tokens + self.cache_read_tokens + self.output_tokens
    }

    pub fn effective_cost_usd(&self) -> f64 {
        if self.is_local() {
            0.0
        } else {
            self.exact_cost_usd.unwrap_or(self.estimated_cost_usd)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct TokenTotals {
    pub uncached_input_tokens: i64,
    pub cache_read_tokens: i64,
    pub output_tokens: i64,
    pub request_count: i32,
    pub effective_cost_usd: f64,
    pub has_estimated_cost: bool,
}

impl TokenTotals {
    pub fn main_tokens(&self) -> i64 {
        self.uncached_input_tokens + self.output_tokens
    }
    pub fn total_input_tokens(&self) -> i64 {
        self.uncached_input_tokens + self.cache_read_tokens
    }
    pub fn total_tokens(&self) -> i64 {
        self.uncached_input_tokens + self.cache_read_tokens + self.output_tokens
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HarnessUsageSummary {
    pub harness_id: String,
    pub display_name: String,
    pub short_badge: String,
    pub totals: TokenTotals,
    pub delegated_savings_usd: f64,
    pub provenance: DataProvenance,
    pub provenance_note: String,
    pub is_available: bool,
    pub last_activity_utc: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LeaderboardEntry {
    pub key: String,
    pub display_name: String,
    pub subtitle: String,
    pub family: ModelFamily,
    pub primary_harness_id: String,
    pub total_tokens: i64,
    pub input_tokens: i64,
    pub cache_read_tokens: i64,
    pub output_tokens: i64,
    pub request_count: i32,
    pub effective_cost_usd: f64,
    pub avoided_cloud_usd: f64,
    pub share_pct: f64,
    pub provenance: DataProvenance,
    pub pricing_match_kind: PricingMatchKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DailyUsagePoint {
    pub local_date: NaiveDate,
    pub local_tokens: i64,
    pub cloud_tokens: i64,
    pub input_tokens: i64,
    pub cache_read_tokens: i64,
    pub output_tokens: i64,
    pub cost_usd: f64,
    pub avoided_cloud_usd: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PeakBucket {
    pub label: String,
    pub detail_label: String,
    pub main_tokens: i64,
    pub cache_read_tokens: i64,
    pub requests: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowAggregate {
    pub window: TimeWindow,
    pub local_totals: TokenTotals,
    pub cloud_totals: TokenTotals,
    pub estimated_cloud_savings_usd: f64,
    pub harness_summaries: Vec<HarnessUsageSummary>,
    pub top_models: Vec<LeaderboardEntry>,
    pub top_harnesses: Vec<LeaderboardEntry>,
    pub top_projects: Vec<LeaderboardEntry>,
    pub daily_series: Vec<DailyUsagePoint>,
    pub hourly_activity_24: Vec<i64>,
    pub peak_hour_local: usize,
    pub current_streak_days: i32,
    pub longest_streak_days: i32,
    pub overall_cloud_provenance: DataProvenance,
    pub peak_series: Vec<PeakBucket>,
    pub peak_title: String,
    pub peak_summary: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CloudDashboardSnapshot {
    pub generated_utc: DateTime<Utc>,
    pub by_window: BTreeMap<TimeWindow, WindowAggregate>,
    pub filtered_records_sample: Vec<UsageRecord>,
    pub warnings: Vec<String>,
    pub last_scan_duration_ms: u64,
}

impl Default for CloudDashboardSnapshot {
    fn default() -> Self {
        Self {
            generated_utc: Utc::now(),
            by_window: BTreeMap::new(),
            filtered_records_sample: Vec::new(),
            warnings: Vec::new(),
            last_scan_duration_ms: 0,
        }
    }
}

// ============================================================================
// GitHub Models
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum GitHubAuthMode {
    #[default]
    SignedOut,
    GhCli,
    DeviceFlow,
    PersonalAccessToken,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GitHubAuthState {
    pub authenticated: bool,
    pub mode: GitHubAuthMode,
    pub login: String,
    pub device_flow_available: bool,
    pub gh_cli_available: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitHubRepoStat {
    pub name_with_owner: String,
    pub commits: i32,
    pub pushes: i32,
    pub prs_opened: i32,
    pub prs_merged: i32,
    pub last_pushed_utc: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitHubPrItem {
    pub repo_name: String,
    pub number: i32,
    pub title: String,
    pub state: String,
    pub created_utc: DateTime<Utc>,
    pub merged_utc: Option<DateTime<Utc>>,
    pub url: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitHubPushItem {
    pub repo_name: String,
    pub branch: String,
    pub commit_count: i32,
    pub head_message: String,
    pub timestamp_utc: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DailyGitHubPoint {
    pub local_date: NaiveDate,
    pub commits: i32,
    pub pushes: i32,
    pub prs_opened: i32,
    pub prs_merged: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitHubWindowStats {
    pub window: TimeWindow,
    pub pushes: i32,
    pub commits: i32,
    pub prs_opened: i32,
    pub prs_merged: i32,
    pub top_repos: Vec<GitHubRepoStat>,
    pub daily_cadence: Vec<DailyGitHubPoint>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitHubCalendarDay {
    pub date: NaiveDate,
    pub count: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitHubSnapshot {
    pub account_login: String,
    pub last_refreshed_utc: Option<DateTime<Utc>>,
    pub is_from_cache: bool,
    pub error: Option<String>,
    pub by_window: BTreeMap<TimeWindow, GitHubWindowStats>,
    pub recent_prs: Vec<GitHubPrItem>,
    pub recent_pushes: Vec<GitHubPushItem>,
    pub contribution_calendar: Vec<GitHubCalendarDay>,
    pub total_year_contributions: i32,
}

// ============================================================================
// Multi-Chat Workflow Graph Models (Zero Translator Tier!)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum CorrelationConfidence {
    ExactId,
    RepoWindow,
    RepoShared,
    #[default]
    FleetOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChildSubagentNode {
    pub conversation_id: String,
    pub agent_name: String,
    pub title: String,
    pub model_id: String,
    pub is_active: bool,
    pub step_count: i32,
    pub focus: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatSession {
    pub chat_id: String,
    pub harness_id: String,
    pub short_badge: String,
    pub title: String,
    pub preview: String,
    pub workspace_root: String,
    pub transcript_path: String,
    pub model_id: String,
    pub step_count: i32,
    pub is_active: bool,
    pub is_pinned: bool,
    pub last_modified_utc: DateTime<Utc>,
    pub provenance: DataProvenance,
    pub provenance_note: String,
    #[serde(default)]
    pub child_subagents: Vec<ChildSubagentNode>,
}

impl ChatSession {
    pub const FLEET_CHAT_ID: &'static str = "__all__";
    pub fn is_fleet(&self) -> bool {
        self.chat_id == Self::FLEET_CHAT_ID
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CloudLeadNode {
    pub chat_id: String,
    pub harness_id: String,
    pub harness_display_name: String,
    pub short_badge: String,
    pub accent_color_dark: String,
    pub accent_color_light: String,
    pub title: String,
    pub model_display: String,
    pub raw_model_id: String,
    pub current_focus: String,
    pub current_step_title: String,
    pub steps_done: u32,
    pub steps_total: u32,
    pub input_tokens: u64,
    pub cache_read_tokens: u64,
    pub output_tokens: u64,
    pub turns: u32,
    pub repo_label: String,
    pub is_running: bool,
    pub assigned_slot_numbers: Vec<usize>,
    pub child_subagents: Vec<ChildSubagentNode>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalSlotCardState {
    pub slot_number: usize,
    pub label: String,
    pub status: String,
    pub is_active: bool,
    pub is_locked: bool,
    pub lock_reason: String,
    pub lane: String,
    pub has_prefix_cache: bool,
    pub agent_or_mode_name: String,
    pub action_summary: String,
    pub step: u32,
    pub max_steps: u32,
    pub progress_pct: f64,
    pub live_tps: f64,
    pub elapsed_sec: i64,
    pub owner_harness_id: String,
    pub owner_chat_id: String,
    pub owner_accent_dark: String,
    pub owner_accent_light: String,
    pub confidence: CorrelationConfidence,
    pub confidence_badge: String,
    pub recent_actions: Vec<String>,
    pub files_changed: Vec<String>,
    pub job_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ZeroLlmToolsState {
    pub parser_calls: u64,
    pub parser_tokens_saved: u64,
    pub skeleton_calls: u64,
    pub repomap_calls: u64,
    pub read_smart_zero_llm_calls: u64,
    pub fast_direct_calls: u64,
    pub triage_direct_calls: u64,
    pub post_compress_calls: u64,
    pub tool_cache_files: u64,
    pub cache_hits: u64,
    pub cache_hit_pct: f64,
    pub graphify_queried_sessions: u64,
    pub graphify_full_reads: u64,
    pub hook_offloads: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ReturnVerifyState {
    pub status_text: String,
    pub files_touched_count: usize,
    pub local_tokens_saved: i64,
    pub repo_root: String,
    pub has_graphify_graph: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SupervisorAlertTrigger {
    pub label: String,
    pub detail: String,
    pub severity: String,
    pub target_tier: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct SupervisorRailState {
    pub total_hook_blocks: u64,
    pub blocks_by_hook: BTreeMap<String, u64>,
    pub last_hook_age_sec: i64,
    pub local_aide_circuit_state: String,
    pub training_lockout: bool,
    pub server_online: bool,
    pub server_host: String,
    pub active_lora_version: String,
    pub training_state: String,
    pub rejection_streak: String,
    pub gpu_summary: String,
    pub router_queue_depth: i32,
    pub tool_cache_files: u64,
    pub active_alert: Option<SupervisorAlertTrigger>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkflowChatSnapshot {
    pub tab: ChatSession,
    pub supervisor: SupervisorRailState,
    pub active_cloud_leads: Vec<CloudLeadNode>,
    pub local_slots: Vec<LocalSlotCardState>,
    pub zero_llm_tools: ZeroLlmToolsState,
    pub verify_footer: ReturnVerifyState,
    pub touched_files: Vec<crate::graph_engine::models::TouchedFileInput>,
    pub session_logs: Vec<crate::graph_engine::models::TerminalLogDto>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkflowFleetSnapshot {
    pub revision: u64,
    pub generated_utc: DateTime<Utc>,
    pub engine_available: bool,
    pub engine_error: String,
    pub supervisor: SupervisorRailState,
    pub tabs: Vec<ChatSession>,
    pub by_chat_id: BTreeMap<String, WorkflowChatSnapshot>,
}

impl Default for WorkflowFleetSnapshot {
    fn default() -> Self {
        Self {
            revision: 0,
            generated_utc: Utc::now(),
            engine_available: false,
            engine_error: String::new(),
            supervisor: SupervisorRailState::default(),
            tabs: Vec::new(),
            by_chat_id: BTreeMap::new(),
        }
    }
}

// ============================================================================
// Environment Auto-Discovery Models
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiscoveryStatus {
    Verified,
    AutoDetected,
    NotFound,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveredPathItem {
    pub id: String,
    pub label: String,
    pub path: String,
    pub status: DiscoveryStatus,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct EnvironmentDiscoveryReport {
    pub items: Vec<DiscoveredPathItem>,
    pub harnesses: Vec<HarnessStatus>,
}

// ============================================================================
// Canonical 5-Role Control Plane, Native GGUF Catalog & HF Downloader Models
// ============================================================================

/// Canonical 5-role connectivity model replacing ambiguous `{ role, isCoordinator, nodeMode }` combinations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ConnectivityRole {
    #[default]
    Standalone,
    LanHost,
    LanClient,
    ClusterServer,
    ClusterWorker,
}

impl ConnectivityRole {
    /// Returns `true` when this PC owns and serves local inference (`:11434` -> `:11436`).
    /// Invariant: when true, `controlOnline` is derived strictly from local `:11438` and
    /// inference traffic targets `127.0.0.1:11434` ONLY (never gated by remote peers).
    pub const fn owns_local_inference(self) -> bool {
        matches!(
            self,
            ConnectivityRole::Standalone
                | ConnectivityRole::LanHost
                | ConnectivityRole::ClusterServer
        )
    }

    /// Returns `true` when this PC delegates inference prompts to a paired remote host/server.
    /// Invariant: never falls back to dead `127.0.0.1:11434`.
    pub const fn delegates_to_remote_server(self) -> bool {
        matches!(
            self,
            ConnectivityRole::LanClient | ConnectivityRole::ClusterWorker
        )
    }

    /// Returns `true` when this PC runs the authoritative Rust control daemon (`oflo-mcp daemon :11438`).
    pub const fn runs_local_daemon(self) -> bool {
        matches!(
            self,
            ConnectivityRole::Standalone
                | ConnectivityRole::LanHost
                | ConnectivityRole::ClusterServer
                | ConnectivityRole::ClusterWorker
        )
    }

    /// Returns `true` when `:11438` and `:11434` bind `0.0.0.0` with `LanAddressPolicy` accept-filtering.
    pub const fn binds_lan(self) -> bool {
        matches!(
            self,
            ConnectivityRole::LanHost
                | ConnectivityRole::ClusterServer
                | ConnectivityRole::ClusterWorker
        )
    }

    /// Returns `true` when the desktop Settings -> Server tab is available.
    pub const fn should_show_server_tab(self) -> bool {
        !matches!(self, ConnectivityRole::LanClient)
    }

    pub fn display_label(self) -> &'static str {
        match self {
            ConnectivityRole::Standalone => "STANDALONE",
            ConnectivityRole::LanHost => "LAN HOST",
            ConnectivityRole::LanClient => "LAN CLIENT",
            ConnectivityRole::ClusterServer => "CLUSTER SERVER",
            ConnectivityRole::ClusterWorker => "CLUSTER WORKER",
        }
    }

    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_', ' '], "")
            .as_str()
        {
            "standalone" | "solo" | "local" => Some(ConnectivityRole::Standalone),
            "lanhost" | "host" | "gpuserver" => Some(ConnectivityRole::LanHost),
            "lanclient" | "client" | "clientpc" => Some(ConnectivityRole::LanClient),
            "clusterserver" | "coordinator" | "server" => Some(ConnectivityRole::ClusterServer),
            "clusterworker" | "worker" | "node" => Some(ConnectivityRole::ClusterWorker),
            _ => None,
        }
    }

    pub fn from_legacy(
        role: OfloRole,
        is_coordinator: bool,
        node_mode: crate::cluster::models::ClusterMachineRole,
    ) -> Self {
        match role {
            OfloRole::Standalone => ConnectivityRole::Standalone,
            OfloRole::Host => ConnectivityRole::LanHost,
            OfloRole::Client => ConnectivityRole::LanClient,
            OfloRole::Cluster => {
                if is_coordinator || node_mode == crate::cluster::models::ClusterMachineRole::Server
                {
                    ConnectivityRole::ClusterServer
                } else {
                    ConnectivityRole::ClusterWorker
                }
            }
        }
    }

    pub fn to_legacy(self) -> (OfloRole, bool, crate::cluster::models::ClusterMachineRole) {
        use crate::cluster::models::ClusterMachineRole;
        match self {
            ConnectivityRole::Standalone => (OfloRole::Standalone, false, ClusterMachineRole::Host),
            ConnectivityRole::LanHost => (OfloRole::Host, false, ClusterMachineRole::Server),
            ConnectivityRole::LanClient => (OfloRole::Client, false, ClusterMachineRole::Host),
            ConnectivityRole::ClusterServer => {
                (OfloRole::Cluster, true, ClusterMachineRole::Server)
            }
            ConnectivityRole::ClusterWorker => {
                (OfloRole::Cluster, false, ClusterMachineRole::Host)
            }
        }
    }
}

/// Real observable readiness of the local inference stack supervised by `:11438`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum InferenceReadiness {
    Ready,
    Loading,
    Degraded,
    #[default]
    Stopped,
    TrainingLocked,
}

/// Compile-time explicit completeness state of a discovered GGUF model (single or multi-shard).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum GgufShardSetState {
    Complete {
        split_count: u16,
        present_count: u16,
        total_bytes: u64,
        verified_tensor_count: u64,
    },
    IncompleteShards {
        have: u16,
        expected: u16,
        missing_indices: Vec<u16>,
        present_bytes: u64,
        root_dir: String,
    },
    CorruptHeader {
        path: String,
        reason: String,
    },
}

impl Default for GgufShardSetState {
    fn default() -> Self {
        Self::Complete {
            split_count: 1,
            present_count: 0,
            total_bytes: 0,
            verified_tensor_count: 0,
        }
    }
}

impl GgufShardSetState {
    pub fn is_complete(&self) -> bool {
        matches!(self, Self::Complete { present_count, .. } if *present_count > 0)
    }

    pub fn diagnostic_summary(&self) -> String {
        match self {
            Self::Complete {
                split_count,
                verified_tensor_count,
                ..
            } => format!("Complete ({split_count} shard(s), {verified_tensor_count} tensors)"),
            Self::IncompleteShards {
                have,
                expected,
                missing_indices,
                ..
            } => format!(
                "Incomplete shards ({have}/{expected} present; missing shards {:?})",
                missing_indices
            ),
            Self::CorruptHeader { path, reason } => {
                format!("Corrupt GGUF header ({path}): {reason}")
            }
        }
    }
}

/// Four canonical model execution classes relative to local GPU VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ModelExecutionClass {
    RegularDense,
    RegularMoe,
    OversizedDense,
    OversizedMoe,
    #[default]
    Unknown,
}

/// Unified GGUF model catalog entry returned by `:11438` (`GET /oflo/models`, `GET /oflo/control/snapshot`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnifiedModelEntry {
    pub id: String,
    pub display_name: String,
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub quant: String,
    pub total_bytes: u64,
    pub param_count: u64,
    pub param_billions: f64,
    pub context_length: i32,
    pub block_count: i32,
    pub expert_count: i32,
    pub expert_used_count: i32,
    pub is_moe: bool,
    pub primary_path: String,
    #[serde(default)]
    pub shard_paths: Vec<String>,
    pub root_dir: String,
    pub shard_state: GgufShardSetState,
    pub model_class: ModelExecutionClass,
    pub fit_status: VramFitStatus,
    pub has_chat_template: bool,
    pub has_mtp_tensors: bool,
    pub modified_utc: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gguf: Option<GgufHeaderInfo>,
    pub auto_slot_preview: SlotConfig,
}

impl UnifiedModelEntry {
    /// Converts into a legacy-compatible `OllamaModelDescriptor` projection for existing callers
    /// that still inspect basic tag/size/shard/slot metadata.
    pub fn to_legacy_descriptor(&self) -> OllamaModelDescriptor {
        let param_size = if self.param_billions > 0.0 {
            format!("{:.1}B", self.param_billions).replace(".0B", "B")
        } else {
            "unknown".to_string()
        };
        OllamaModelDescriptor {
            tag: self.id.clone(),
            digest: String::new(),
            family: self.family.clone(),
            param_size,
            quant: self.quant.clone(),
            size_bytes: self.total_bytes as i64,
            native_context_length: self.context_length,
            shard_paths: self.shard_paths.clone(),
            shard_digests: Vec::new(),
            capabilities: ModelCapabilityFlags {
                supports_draft_mtp: self.has_mtp_tensors,
                supports_flash_attn: true,
                supports_unified_kv: true,
                can_stage_for_llama_server: self.shard_state.is_complete(),
                is_instruct: true,
                is_base_model: false,
                is_moe: self.is_moe,
                fallback_reason: if self.shard_state.is_complete() {
                    None
                } else {
                    Some(self.shard_state.diagnostic_summary())
                },
            },
            gguf: self.gguf.clone(),
            auto_slot_preview: self.auto_slot_preview.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelsCatalogResponse {
    pub catalog_version: u64,
    pub model_dirs: Vec<String>,
    pub active_model_id: String,
    pub gpu_vram_total_mb: i64,
    pub models: Vec<UnifiedModelEntry>,
}

/// Metadata for a single GGUF shard file discovered in a HuggingFace repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfShardInfo {
    pub path: String,
    pub filename: String,
    pub shard_index: u16,
    pub shard_count: u16,
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub download_url: String,
}

/// Selectable single-file or multi-shard GGUF variant inside a HuggingFace repo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfModelVariant {
    pub variant_id: String,
    pub display_name: String,
    pub quant: String,
    pub total_bytes: u64,
    pub shard_count: u16,
    pub complete_on_remote: bool,
    pub shards: Vec<HfShardInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfRepoInspectRequest {
    pub repo_id: String,
    #[serde(default = "default_hf_revision")]
    pub revision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_token: Option<String>,
}

fn default_hf_revision() -> String {
    "main".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfRepoInspectResponse {
    pub ok: bool,
    pub repo_id: String,
    pub revision: String,
    pub variants: Vec<HfModelVariant>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfDownloadRequest {
    pub repo_id: String,
    #[serde(default = "default_hf_revision")]
    pub revision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_token: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfShardProgress {
    pub filename: String,
    pub shard_index: u16,
    pub shard_count: u16,
    pub completed_bytes: u64,
    pub total_bytes: u64,
    pub sha256_verified: bool,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfDownloadProgress {
    pub job_id: String,
    pub repo_id: String,
    pub revision: String,
    pub variant_id: String,
    /// `queued | downloading | verifying | committing | completed | cancelled | failed`
    pub status: String,
    pub status_text: String,
    pub completed_bytes: u64,
    pub total_bytes: u64,
    pub progress_pct: f64,
    pub speed_mbps: f64,
    pub current_shard: u16,
    pub total_shards: u16,
    pub shards: Vec<HfShardProgress>,
    pub target_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_primary_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub updated_utc: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineEnsureRequest {
    #[serde(default = "default_true", alias = "run_micro_probe")]
    pub run_micro_probe: bool,
    #[serde(default, alias = "force_restart")]
    pub force_restart: bool,
    #[serde(default, alias = "force_cpu")]
    pub force_cpu: bool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "id",
        alias = "tag",
        alias = "model",
        alias = "model_id",
        alias = "modelPath",
        alias = "path"
    )]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "timeout_secs")]
    pub timeout_secs: Option<u64>,
}

impl Default for EngineEnsureRequest {
    fn default() -> Self {
        Self {
            run_micro_probe: true,
            force_restart: false,
            force_cpu: false,
            model_id: None,
            timeout_secs: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineEnsureResponse {
    pub ok: bool,
    pub recovered: bool,
    pub micro_probe_ok: bool,
    pub micro_probe_status: u16,
    pub daemon_epoch: u64,
    pub readiness: InferenceReadiness,
    pub forced_cpu_track: bool,
    pub consecutive_gpu_faults: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_state: Option<GgufShardSetState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fenced_peers: Vec<String>,
}

/// Authoritative control-plane snapshot emitted by `GET :11438/oflo/control/snapshot`
/// and pushed over `GET :11438/oflo/events` SSE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ControlPlaneSnapshot {
    pub state_version: u64,
    pub daemon_epoch: u64,
    pub generated_utc: DateTime<Utc>,
    pub local_utc_offset_sec: i32,
    pub machine_name: String,
    pub connectivity_role: ConnectivityRole,
    pub owns_local_inference: bool,
    pub control_online: bool,
    pub inference_readiness: InferenceReadiness,
    pub readiness_detail: String,
    pub active_model_id: String,
    pub active_model_path: String,
    pub active_model_shard_state: GgufShardSetState,
    pub router_port: u16,
    pub engine_port: u16,
    pub control_port: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpc_pid: Option<u32>,
    pub forced_cpu_track: bool,
    pub consecutive_gpu_faults: u32,
    pub catalog_version: u64,
    pub model_dirs: Vec<String>,
    pub models: Vec<UnifiedModelEntry>,
    pub active_downloads: Vec<HfDownloadProgress>,
    pub cluster_peers: Vec<crate::cluster::supervisor::ClusterPeerSummary>,
    pub lan_ips: Vec<String>,
    pub gpu: GpuInfo,
    pub ram_total_mb: u64,
    pub ram_free_mb: u64,
    pub physical_cores: u32,
}

/// Typed push-snapshot events broadcast on `GET :11438/oflo/events`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum ControlPlaneEvent {
    Snapshot {
        snapshot: Box<ControlPlaneSnapshot>,
    },
    CatalogUpdated {
        state_version: u64,
        catalog_version: u64,
        models: Vec<UnifiedModelEntry>,
    },
    DownloadProgress {
        state_version: u64,
        download: Box<HfDownloadProgress>,
    },
    ReadinessChanged {
        state_version: u64,
        daemon_epoch: u64,
        inference_readiness: InferenceReadiness,
        readiness_detail: String,
        forced_cpu_track: bool,
    },
    ConfigUpdated {
        state_version: u64,
        connectivity_role: ConnectivityRole,
        active_model_id: String,
    },
    PeerUpdated {
        state_version: u64,
        cluster_peers: Vec<crate::cluster::supervisor::ClusterPeerSummary>,
    },
}

impl ControlPlaneEvent {
    pub fn state_version(&self) -> u64 {
        match self {
            Self::Snapshot { snapshot } => snapshot.state_version,
            Self::CatalogUpdated { state_version, .. }
            | Self::DownloadProgress { state_version, .. }
            | Self::ReadinessChanged { state_version, .. }
            | Self::ConfigUpdated { state_version, .. }
            | Self::PeerUpdated { state_version, .. } => *state_version,
        }
    }

    pub fn sse_event_name(&self) -> &'static str {
        match self {
            Self::Snapshot { .. } => "snapshot",
            Self::CatalogUpdated { .. } => "catalog_updated",
            Self::DownloadProgress { .. } => "download_progress",
            Self::ReadinessChanged { .. } => "readiness_changed",
            Self::ConfigUpdated { .. } => "config_updated",
            Self::PeerUpdated { .. } => "peer_updated",
        }
    }
}
