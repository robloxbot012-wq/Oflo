//! Pure-Rust, self-verifying 4-tier CUDA GPU-parallelism & memory offload solver
//! (`LocalVram -> LocalMultiGpuVram -> ClusterRpcVram -> VramRam -> VramRamNvme`)
//! for ANY MoE or dense GGUF / Ollama model running on Oflo's `llama-server` + `ggml-rpc` stack.
//!
//! Design invariants:
//! - Multi-GPU / dual-GPU PCs and wired LAN clusters offload overflow GPU-to-GPU over CUDA
//!   (`CUDA0,CUDA1[,RPC0]`) first before spilling remaining layers/experts to Host RAM -> NVMe.
//! - Regular 1-GPU PCs pin 100% of attention, norms, embeddings, routers, shared experts (`shexp`),
//!   and quantized KV cache in VRAM while spilling cold routed experts / Engram tables to RAM -> NVMe.
//! - `SafeLoadMode` makes `mlock` / `mmap+mlock` unrepresentable at compile time; `VramRamNvme`
//!   always enforces `--load-mode mmap`.
//! - `TieredOffloadPlanner::solve()` self-verifies all invariants via `verify_invariants()` before returning.

use crate::army::ModelTier;
use crate::cluster::halda::{select_coordinator_drive, solve_placement};
use crate::cluster::models::{
    ClusterConfig, FastestDrivePolicy, GpuDeviceSpec, MoEModelProfile, NodeHardwareProfile,
    StorageBusType, StorageDriveProfile,
};
use crate::cluster::roofline::{
    engram_exposed_latency_ms, expected_tokens_per_step, lookup_gpu_bandwidth_gbps, u_eff,
    RooflineParams,
};
use crate::gguf::DEFAULT_MTP_DRAFT_N_MAX;
use crate::models::{ContextWindowMode, GgufHeaderInfo, SlotAllocationMode};
use crate::slots::{
    calculate_slots_with_context, clamp_manual_context, kv_bytes_per_token,
    resolve_concrete_kv_fallback,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

const MIB: f64 = 1024.0 * 1024.0;
const DEFAULT_VRAM_RESERVE_MB: u64 = 1024;
const DEFAULT_SAFE_RAM_FRACTION: f64 = 0.75;
const MAX_OT_LAYERS_PER_RULE: usize = 32;

/// User-configurable offload policy persisted on `OfloConfig.tiered_offload`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TieredOffloadPolicy {
    #[default]
    Auto,
    VramOnly,
    VramRam,
    VramRamNvme,
}

impl TieredOffloadPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::VramOnly => "vram-only",
            Self::VramRam => "vram-ram",
            Self::VramRamNvme => "vram-ram-nvme",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "vram-only" | "vram_only" | "vram" => Self::VramOnly,
            "vram-ram" | "vram_ram" | "ram" => Self::VramRam,
            "vram-ram-nvme" | "vram_ram_nvme" | "nvme" | "ssd" => Self::VramRamNvme,
            _ => Self::Auto,
        }
    }
}

/// Concrete resolved execution tier produced by `TieredOffloadPlanner::solve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolvedMemoryTier {
    LocalVram,
    LocalMultiGpuVram,
    ClusterRpcVram,
    VramRam,
    VramRamNvme,
}

impl ResolvedMemoryTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalVram => "local_vram",
            Self::LocalMultiGpuVram => "local_multi_gpu_vram",
            Self::ClusterRpcVram => "cluster_rpc_vram",
            Self::VramRam => "vram_ram",
            Self::VramRamNvme => "vram_ram_nvme",
        }
    }

    pub fn is_host_offloaded(self) -> bool {
        matches!(self, Self::VramRam | Self::VramRamNvme)
    }

    pub fn requires_mmap(self) -> bool {
        matches!(self, Self::VramRamNvme)
    }

    pub fn default_army_tier(self) -> ModelTier {
        match self {
            Self::VramRam | Self::VramRamNvme | Self::ClusterRpcVram => ModelTier::Heavy,
            Self::LocalVram | Self::LocalMultiGpuVram => ModelTier::Auto,
        }
    }
}

/// Ordering strategy for packing hot MoE routed-expert layers into VRAM first.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", content = "layers", rename_all = "kebab-case")]
pub enum HotLayerPriority {
    /// Early + late edge layers first: `[0, L-1, 1, L-2, 2, L-3, ...]`.
    #[default]
    EdgeFirst,
    /// Front-to-back contiguous layers: `[0, 1, 2, ..., L-1]`.
    Sequential,
    /// Explicit priority list loaded from `<state_dir>/expert-profiles/<key>.json`.
    Profiled(Vec<u32>),
}

impl HotLayerPriority {
    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sequential" | "seq" => Self::Sequential,
            _ => Self::EdgeFirst,
        }
    }
}

/// Safe subset of `llama-server.exe` b13642 `--load-mode` values.
/// `mlock` and `mmap+mlock` are unrepresentable at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SafeLoadMode {
    #[default]
    None,
    Mmap,
    Auto,
}

impl SafeLoadMode {
    pub fn as_cli_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Mmap => "mmap",
            Self::Auto => "auto",
        }
    }
}

/// Verified `llama-server.exe` b13642 `--spec-type` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum SpeculativeSelection {
    DraftMtp { draft_n_max: u32 },
    NgramCache,
    None,
}

impl SpeculativeSelection {
    pub fn as_llama_spec_type(self) -> &'static str {
        match self {
            Self::DraftMtp { .. } => "draft-mtp",
            Self::NgramCache => "ngram-cache",
            Self::None => "none",
        }
    }

    pub fn draft_n_max(self) -> Option<u32> {
        match self {
            Self::DraftMtp { draft_n_max } => Some(draft_n_max),
            _ => None,
        }
    }
}

/// Concrete KV cache quantization rung.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvQuantRung {
    F16,
    Q8_0,
    Q4_0,
}

impl KvQuantRung {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    pub fn parse_concrete(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Some(Self::F16),
            "q8_0" | "q8" => Some(Self::Q8_0),
            "q4_0" | "q4" => Some(Self::Q4_0),
            _ => None,
        }
    }
}

/// Persistent config block stored under `OfloConfig.tiered_offload`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TieredOffloadConfig {
    #[serde(default)]
    pub policy: TieredOffloadPolicy,
    #[serde(default = "default_vram_reserve_mb")]
    pub vram_reserve_mb: u64,
    #[serde(default = "default_safe_ram_fraction")]
    pub safe_ram_fraction: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_budget_mb_override: Option<u64>,
    #[serde(default)]
    pub hot_layer_priority: HotLayerPriority,
    #[serde(default = "default_true")]
    pub adaptive_kv: bool,
    #[serde(default = "default_true")]
    pub auto_speculative: bool,
    #[serde(default = "default_true")]
    pub enable_multi_gpu_cuda_split: bool,
    #[serde(default = "default_true")]
    pub enable_cluster_rpc_escalation: bool,
    #[serde(default)]
    pub fastest_drive_policy: FastestDrivePolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_profile_dir: Option<String>,
}

fn default_vram_reserve_mb() -> u64 {
    DEFAULT_VRAM_RESERVE_MB
}

fn default_safe_ram_fraction() -> f64 {
    DEFAULT_SAFE_RAM_FRACTION
}

fn default_true() -> bool {
    true
}

impl Default for TieredOffloadConfig {
    fn default() -> Self {
        Self {
            policy: TieredOffloadPolicy::Auto,
            vram_reserve_mb: DEFAULT_VRAM_RESERVE_MB,
            safe_ram_fraction: DEFAULT_SAFE_RAM_FRACTION,
            ram_budget_mb_override: None,
            hot_layer_priority: HotLayerPriority::EdgeFirst,
            adaptive_kv: true,
            auto_speculative: true,
            enable_multi_gpu_cuda_split: true,
            enable_cluster_rpc_escalation: true,
            fastest_drive_policy: FastestDrivePolicy::default(),
            expert_profile_dir: None,
        }
    }
}

impl TieredOffloadConfig {
    pub fn sanitized(&self) -> Self {
        let mut out = self.clone();
        out.vram_reserve_mb = out.vram_reserve_mb.clamp(512, 8192);
        out.safe_ram_fraction = if out.safe_ram_fraction.is_finite() {
            out.safe_ram_fraction.clamp(0.35, 0.88)
        } else {
            DEFAULT_SAFE_RAM_FRACTION
        };
        if let Some(ov) = out.ram_budget_mb_override {
            out.ram_budget_mb_override = Some(ov.max(1024));
        }
        out
    }
}

/// Optional per-model hot-layer file stored at `<state_dir>/expert-profiles/<key>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExpertLayerProfile {
    #[serde(default = "default_profile_schema")]
    pub schema_version: u32,
    #[serde(default)]
    pub model_key: String,
    #[serde(default)]
    pub block_count: u32,
    #[serde(default, alias = "hotLayers")]
    pub hot_layers_desc: Vec<u32>,
    #[serde(default)]
    pub source: String,
}

fn default_profile_schema() -> u32 {
    1
}

/// Boundary loader for `<state_dir>/expert-profiles/<sanitized-model-key>.json`.
pub struct ExpertProfileStore;

impl ExpertProfileStore {
    pub fn sanitize_model_key(model_tag: &str) -> String {
        let mut out = String::with_capacity(model_tag.len());
        for ch in model_tag.trim().to_ascii_lowercase().chars() {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_') {
                out.push(ch);
            } else {
                out.push('_');
            }
        }
        let trimmed = out.trim_matches(|c| c == '.' || c == '_');
        if trimmed.is_empty() {
            "default-model".to_string()
        } else {
            trimmed.to_string()
        }
    }

    pub fn profile_path(state_dir: &Path, custom_dir: Option<&str>, model_tag: &str) -> PathBuf {
        let base = custom_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| state_dir.join("expert-profiles"));
        base.join(format!("{}.json", Self::sanitize_model_key(model_tag)))
    }

    pub fn load_for_model(
        state_dir: &Path,
        custom_dir: Option<&str>,
        model_tag: &str,
    ) -> Option<ExpertLayerProfile> {
        let path = Self::profile_path(state_dir, custom_dir, model_tag);
        let raw = fs::read_to_string(&path).ok()?;
        serde_json::from_str::<ExpertLayerProfile>(raw.trim_start_matches('\u{feff}')).ok()
    }
}

/// Computed hardware memory budget (MiB).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryBudget {
    pub local_gpu_count: usize,
    pub per_gpu_usable_vram_mb: Vec<u64>,
    pub vram_total_mb: u64,
    pub vram_reserve_mb: u64,
    pub compute_scratch_mb: u64,
    pub vram_budget_mb: u64,
    pub ram_total_mb: u64,
    pub ram_free_mb: u64,
    pub ram_budget_mb: u64,
    pub nvme_drive_path: Option<String>,
    pub nvme_free_mb: u64,
    pub nvme_seq_read_mbps: f64,
    pub nvme_is_non_nvme: bool,
}

/// Mutually exclusive Dense vs MoE offload strategy (illegal flag mixing is unrepresentable).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelOffloadStrategy {
    Moe {
        vram_expert_layers: Vec<u32>,
        ram_expert_layers: Vec<u32>,
        nvme_expert_layers: Vec<u32>,
        pinned_non_expert_mb: u64,
        engram_offloaded_to_cpu: bool,
        tensor_overrides: Vec<String>,
    },
    Dense {
        gpu_layers: u32,
        ram_layers: u32,
        nvme_layers: u32,
    },
}

/// Pure, I/O-free input snapshot to `TieredOffloadPlanner::solve`.
pub struct TieredOffloadInput<'a> {
    pub model: &'a MoEModelProfile,
    pub gguf: Option<&'a GgufHeaderInfo>,
    pub local_gpus: &'a [GpuDeviceSpec],
    pub ram_total_mb: u64,
    pub ram_free_mb: u64,
    pub ram_bw_gbps: f64,
    pub drives: &'a [StorageDriveProfile],
    pub cluster_nodes: &'a [NodeHardwareProfile],
    pub cluster_config: Option<&'a ClusterConfig>,
    pub logical_cores: usize,
    pub slot_mode: SlotAllocationMode,
    pub manual_slots: Option<i32>,
    pub requested_kv: Option<&'a str>,
    pub context_mode: ContextWindowMode,
    pub manual_context_tokens: Option<i32>,
    pub config: &'a TieredOffloadConfig,
    pub profile_override: Option<&'a ExpertLayerProfile>,
    pub tier_override: Option<ModelTier>,
}

/// Self-verified 4-tier offload plan consumed by `engine.rs`, `oflo-mcp`, `jstack-router`,
/// `worker_agent.rs`, and `Oflo.exe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TieredOffloadPlan {
    pub model_tag: String,
    pub architecture: String,
    pub is_moe: bool,
    pub block_count: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub resolved_tier: ResolvedMemoryTier,
    pub policy_requested: TieredOffloadPolicy,
    pub vram_budget_mb: u64,
    pub vram_used_mb: u64,
    pub vram_reserve_mb: u64,
    pub ram_budget_mb: u64,
    pub ram_used_mb: u64,
    pub nvme_spill_mb: u64,
    pub nvme_drive_path: Option<String>,
    pub load_mode: SafeLoadMode,
    pub use_mmap: bool,
    pub disable_llama_fit: bool,
    pub n_gpu_layers: u32,
    pub vram_expert_layers: Vec<u32>,
    pub ram_expert_layers: Vec<u32>,
    pub nvme_expert_layers: Vec<u32>,
    pub tensor_overrides: Vec<String>,
    pub rpc_endpoints: Vec<String>,
    pub device_order: Vec<String>,
    pub split_mode: Option<String>,
    pub tensor_split: Option<String>,
    pub strategy: ModelOffloadStrategy,
    pub recommended_kv_type: String,
    pub recommended_slots: i32,
    pub recommended_ctx_per_slot: i32,
    pub recommended_ctx_total: i32,
    pub recommended_spec_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_draft_n_max: Option<u32>,
    pub recommended_army_tier: ModelTier,
    pub decode_threads: usize,
    pub batch_threads: usize,
    pub estimated_decode_tok_s: f64,
    pub estimated_prefill_tok_s: f64,
    pub limiting_bottleneck: String,
    pub advisories: Vec<String>,
}

/// Generates a deterministic bijection over `0..block_count` ordered by VRAM priority.
pub fn order_layers_by_priority(
    block_count: u32,
    priority: &HotLayerPriority,
    profile_override: Option<&ExpertLayerProfile>,
) -> Vec<u32> {
    if block_count == 0 {
        return Vec::new();
    }
    let edge_order = build_edge_first_order(block_count);
    let custom_hot: Option<&[u32]> = if let Some(prof) = profile_override {
        if !prof.hot_layers_desc.is_empty() {
            Some(&prof.hot_layers_desc)
        } else {
            None
        }
    } else if let HotLayerPriority::Profiled(ref layers) = priority {
        if !layers.is_empty() {
            Some(layers)
        } else {
            None
        }
    } else {
        None
    };

    if let Some(hot) = custom_hot {
        let mut seen = HashSet::with_capacity(block_count as usize);
        let mut out = Vec::with_capacity(block_count as usize);
        for &l in hot {
            if l < block_count && seen.insert(l) {
                out.push(l);
            }
        }
        for l in edge_order {
            if seen.insert(l) {
                out.push(l);
            }
        }
        return out;
    }

    match priority {
        HotLayerPriority::Sequential => (0..block_count).collect(),
        HotLayerPriority::EdgeFirst | HotLayerPriority::Profiled(_) => edge_order,
    }
}

fn build_edge_first_order(block_count: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(block_count as usize);
    let mut lo = 0u32;
    let mut hi = block_count - 1;
    while lo <= hi {
        out.push(lo);
        if lo != hi {
            out.push(hi);
        }
        if hi == 0 {
            break;
        }
        lo += 1;
        hi -= 1;
    }
    out
}

/// Emits chunked (`<=32` layer IDs per rule) `llama-server -ot` regexes targeting ONLY routed MoE
/// expert tensors (`ffn_(up|down|gate|gate_up)_exps`) and optional Engram tables — strictly sparing
/// attention, norms, embeddings, shared experts (`shexp`), and routers (`ffn_gate_inp`).
pub fn build_moe_cpu_tensor_overrides(cpu_layers: &[u32], has_engram: bool) -> Vec<String> {
    let mut rules = Vec::new();
    if has_engram {
        rules.push(".*engram.*=CPU".to_string());
    }
    let mut sorted: Vec<u32> = cpu_layers.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    for chunk in sorted.chunks(MAX_OT_LAYERS_PER_RULE) {
        let alt = chunk
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join("|");
        rules.push(format!(
            r"blk\.({alt})\.ffn_(up|down|gate|gate_up)_exps\..*=CPU"
        ));
    }
    rules
}

/// Checks whether a simplified `llama-server -ot` pattern (`<pattern>=<device>`) matches a tensor
/// name (used by `verify_invariants()` so zero pinned tensors can ever be matched by a CPU rule).
fn ot_rule_matches_tensor(rule: &str, tensor_name: &str) -> bool {
    let Some((pattern, _dev)) = rule.rsplit_once('=') else {
        return false;
    };
    if pattern == ".*engram.*" {
        return tensor_name.contains("engram");
    }
    // Check our structured `blk\.(a|b|...)\.ffn_(up|down|gate|gate_up)_exps\..*` rule exactly.
    if let Some(rest) = pattern.strip_prefix(r"blk\.(") {
        if let Some((nums, suffix)) = rest.split_once(r")\.ffn_(up|down|gate|gate_up)_exps\.") {
            let _ = suffix;
            let Some(after_blk) = tensor_name.strip_prefix("blk.") else {
                return false;
            };
            let Some((layer_str, tensor_tail)) = after_blk.split_once('.') else {
                return false;
            };
            let layer_match = nums.split('|').any(|n| n == layer_str);
            let exp_match = tensor_tail.starts_with("ffn_up_exps.")
                || tensor_tail.starts_with("ffn_down_exps.")
                || tensor_tail.starts_with("ffn_gate_exps.")
                || tensor_tail.starts_with("ffn_gate_up_exps.");
            return layer_match && exp_match;
        }
    }
    false
}

/// Synthesizes a minimal `GgufHeaderInfo` from a `MoEModelProfile` when running offline presets.
pub fn synthetic_gguf_from_profile(model: &MoEModelProfile) -> GgufHeaderInfo {
    let heads = (model.embedding_length / 128).clamp(8, 128) as i32;
    let kv_heads = (heads / 8).clamp(1, heads);
    GgufHeaderInfo {
        gguf_version: 3,
        architecture: model.architecture.clone(),
        quantization: model.quantization.clone(),
        block_count: model.total_layers as i32,
        kv_layer_count: model.kv_layer_count.max(1) as i32,
        head_count: heads,
        head_count_kv: kv_heads,
        embedding_length: model.embedding_length as i32,
        context_length: 131_072,
        head_dim_k: 128,
        head_dim_v: 128,
        expert_count: model.expert_count as i32,
        expert_used_count: model.expert_used_count as i32,
        expert_shared_count: model.expert_shared_count as i32,
        encoder_block_count: model.encoder_block_count as i32,
        has_engram_tensors: model.has_engram || model.engram_bytes > 0,
        engram_bytes: model.engram_bytes,
        engram_tensor_names: model.engram_tensor_names.clone(),
        routed_expert_bytes: model.routed_expert_bytes,
        non_expert_bytes: model.non_expert_bytes,
        has_mtp_tensors: model.has_mtp_tensors,
        has_chat_template: true,
        param_billions_est: model.total_params_b,
    }
}

impl TieredOffloadPlan {
    /// Self-verifies every domain invariant before returning a plan to callers.
    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.use_mmap != (self.load_mode == SafeLoadMode::Mmap) {
            return Err("Invariant violation: use_mmap disagrees with load_mode".into());
        }
        let lm_str = self.load_mode.as_cli_str();
        if lm_str.contains("mlock") {
            return Err("Invariant violation: mlock load_mode is forbidden".into());
        }
        if self.resolved_tier == ResolvedMemoryTier::VramRamNvme {
            if self.load_mode != SafeLoadMode::Mmap || !self.use_mmap {
                return Err("Invariant violation: VramRamNvme requires SafeLoadMode::Mmap".into());
            }
            if self.nvme_spill_mb == 0 {
                return Err("Invariant violation: VramRamNvme must have nvme_spill_mb > 0".into());
            }
        }
        if self.resolved_tier == ResolvedMemoryTier::VramRam && self.nvme_spill_mb != 0 {
            return Err("Invariant violation: VramRam must have nvme_spill_mb == 0".into());
        }
        if self.recommended_slots < 1 {
            return Err("Invariant violation: recommended_slots must be >= 1".into());
        }
        if !matches!(self.recommended_kv_type.as_str(), "f16" | "q8_0" | "q4_0") {
            return Err(format!(
                "Invariant violation: invalid KV type '{}'",
                self.recommended_kv_type
            ));
        }
        if !matches!(
            self.recommended_spec_type.as_str(),
            "draft-mtp" | "ngram-cache" | "none"
        ) {
            return Err(format!(
                "Invariant violation: invalid spec type '{}'",
                self.recommended_spec_type
            ));
        }

        match &self.strategy {
            ModelOffloadStrategy::Moe {
                vram_expert_layers,
                ram_expert_layers,
                nvme_expert_layers,
                tensor_overrides,
                ..
            } => {
                if !self.is_moe {
                    return Err("Invariant violation: Moe strategy on non-MoE model".into());
                }
                if self.n_gpu_layers != 999 {
                    return Err("Invariant violation: MoE plan must keep n_gpu_layers == 999".into());
                }
                if self.resolved_tier != ResolvedMemoryTier::ClusterRpcVram {
                    let mut seen = BTreeSet::new();
                    for list in [vram_expert_layers, ram_expert_layers, nvme_expert_layers] {
                        for &l in list {
                            if l >= self.block_count || !seen.insert(l) {
                                return Err(format!(
                                    "Invariant violation: invalid or duplicate layer {l} (block_count={})",
                                    self.block_count
                                ));
                            }
                        }
                    }
                    if seen.len() != self.block_count as usize {
                        return Err(format!(
                            "Invariant violation: layer partition covers {}/{} layers",
                            seen.len(),
                            self.block_count
                        ));
                    }
                }
                // Verify zero pinned tensors match any CPU -ot override!
                let sample_layers = [0u32, self.block_count / 2, self.block_count.saturating_sub(1)];
                for rule in tensor_overrides {
                    if !rule.ends_with("=CPU") {
                        continue;
                    }
                    for global_pinned in ["token_embd.weight", "output.weight", "output_norm.weight"] {
                        if ot_rule_matches_tensor(rule, global_pinned) {
                            return Err(format!(
                                "Invariant violation: -ot rule '{rule}' matched pinned tensor '{global_pinned}'"
                            ));
                        }
                    }
                    for &l in &sample_layers {
                        for suffix in [
                            "attn_q.weight",
                            "attn_k.weight",
                            "attn_v.weight",
                            "attn_output.weight",
                            "attn_norm.weight",
                            "ffn_norm.weight",
                            "ffn_gate_inp.weight",
                            "ffn_up_shexp.weight",
                            "ffn_down_shexp.weight",
                            "ffn_gate_shexp.weight",
                        ] {
                            let tname = format!("blk.{l}.{suffix}");
                            if ot_rule_matches_tensor(rule, &tname) {
                                return Err(format!(
                                    "Invariant violation: -ot rule '{rule}' matched pinned tensor '{tname}'"
                                ));
                            }
                        }
                    }
                }
            }
            ModelOffloadStrategy::Dense {
                gpu_layers,
                ram_layers,
                nvme_layers,
            } => {
                if self.is_moe {
                    return Err("Invariant violation: Dense strategy on MoE model".into());
                }
                if !self.tensor_overrides.is_empty() {
                    return Err("Invariant violation: Dense plan must have empty tensor_overrides".into());
                }
                if !self.vram_expert_layers.is_empty()
                    || !self.ram_expert_layers.is_empty()
                    || !self.nvme_expert_layers.is_empty()
                {
                    return Err("Invariant violation: Dense plan must have empty MoE layer lists".into());
                }
                if self.resolved_tier != ResolvedMemoryTier::ClusterRpcVram
                    && gpu_layers + ram_layers + nvme_layers != self.block_count
                {
                    return Err("Invariant violation: Dense layer split does not sum to block_count".into());
                }
            }
        }

        if self.resolved_tier == ResolvedMemoryTier::ClusterRpcVram && self.rpc_endpoints.is_empty() {
            return Err("Invariant violation: ClusterRpcVram requires non-empty rpc_endpoints".into());
        }
        if self.resolved_tier == ResolvedMemoryTier::LocalMultiGpuVram
            && (self.device_order.len() < 2 || self.tensor_split.is_none())
        {
            return Err(
                "Invariant violation: LocalMultiGpuVram requires >=2 devices and tensor_split"
                    .into(),
            );
        }

        Ok(())
    }
}

/// Pure, deterministic 4-tier offload planner.
pub struct TieredOffloadPlanner;

impl TieredOffloadPlanner {
    pub fn compute_budget(input: &TieredOffloadInput<'_>) -> MemoryBudget {
        let cfg = input.config.sanitized();
        let model = input.model;
        let total_model_mb = ceil_mb(model.total_model_bytes);
        let compute_scratch_mb = if model.is_moe() {
            let active_mb = model.active_backbone_bytes_1tok() as f64 / MIB;
            (active_mb * 0.06 + 384.0).clamp(384.0, 1024.0).round() as u64
        } else {
            ((total_model_mb as f64) * 0.04 + 256.0)
                .clamp(384.0, 1280.0)
                .round() as u64
        };

        let gpus = if cfg.enable_multi_gpu_cuda_split {
            input.local_gpus
        } else {
            &input.local_gpus[..input.local_gpus.len().min(1)]
        };

        let mut per_gpu_usable = Vec::with_capacity(gpus.len());
        let mut vram_total_mb = 0u64;
        for (idx, g) in gpus.iter().enumerate() {
            vram_total_mb = vram_total_mb.saturating_add(g.vram_total_mb);
            let pct_res = ((g.vram_total_mb as f64) * 0.06).round() as u64;
            let res = if idx == 0 {
                cfg.vram_reserve_mb.max(pct_res).clamp(512, 8192)
            } else {
                512u64.max(pct_res).clamp(512, 4096)
            };
            per_gpu_usable.push(g.vram_total_mb.saturating_sub(res));
        }

        let raw_vram_sum: u64 = per_gpu_usable.iter().sum();
        let vram_budget_mb = if gpus.is_empty() {
            0
        } else {
            raw_vram_sum.saturating_sub(compute_scratch_mb)
        };

        // Safe RAM budget: min(free * fraction, free - OS floor) so we never overcommit Windows.
        let os_floor_mb = if input.ram_free_mb <= 8192 {
            2048
        } else {
            4096
        };
        let safe_frac_mb = ((input.ram_free_mb as f64) * cfg.safe_ram_fraction).floor() as u64;
        let safe_floor_cap = input.ram_free_mb.saturating_sub(os_floor_mb);
        let ram_budget_mb = cfg
            .ram_budget_mb_override
            .unwrap_or_else(|| safe_frac_mb.min(safe_floor_cap))
            .min(input.ram_total_mb.saturating_sub(2048));

        let drive_sel =
            select_coordinator_drive(input.drives, model.total_model_bytes, &cfg.fastest_drive_policy);
        let chosen_drive = drive_sel
            .selected_drive_root
            .as_deref()
            .and_then(|root| input.drives.iter().find(|d| d.drive_root == root))
            .or_else(|| input.drives.first());

        let (nvme_drive_path, nvme_free_mb, nvme_seq_read_mbps, nvme_is_non_nvme) =
            if let Some(d) = chosen_drive {
                (
                    Some(d.drive_root.clone()),
                    d.free_bytes / (1024 * 1024),
                    d.seq_read_mbps.max(250.0),
                    matches!(d.bus_type, StorageBusType::SataSsd | StorageBusType::Hdd),
                )
            } else {
                (None, 0, 3500.0, false)
            };

        MemoryBudget {
            local_gpu_count: gpus.len(),
            per_gpu_usable_vram_mb: per_gpu_usable,
            vram_total_mb,
            vram_reserve_mb: cfg.vram_reserve_mb,
            compute_scratch_mb,
            vram_budget_mb,
            ram_total_mb: input.ram_total_mb,
            ram_free_mb: input.ram_free_mb,
            ram_budget_mb,
            nvme_drive_path,
            nvme_free_mb,
            nvme_seq_read_mbps,
            nvme_is_non_nvme,
        }
    }

    pub fn solve(input: &TieredOffloadInput<'_>) -> Result<TieredOffloadPlan, String> {
        let cfg = input.config.sanitized();
        let model = input.model;
        let block_count = model.total_layers.max(1);
        let is_moe = model.is_moe();
        let fallback_gguf = synthetic_gguf_from_profile(model);
        let gguf = input.gguf.unwrap_or(&fallback_gguf);
        let budget = Self::compute_budget(input);
        let mut advisories: Vec<String> = Vec::new();

        if budget.local_gpu_count == 0 {
            advisories.push(
                "No local CUDA GPU detected; degrading cleanly to host RAM / NVMe offload."
                    .to_string(),
            );
        }

        let total_model_mb = ceil_mb(model.total_model_bytes);
        let engram_mb = ceil_mb(model.engram_bytes);
        let backbone_mb = ceil_mb(model.backbone_bytes.max(model.total_model_bytes.saturating_sub(model.engram_bytes)));

        let logical = input.logical_cores.max(2);
        let physical = (logical / 2).max(2);
        let decode_threads = physical.clamp(4, 16);
        let batch_threads = logical.clamp(4, 32);

        let target_ctx_vram = resolve_target_ctx(
            gguf.context_length,
            input.context_mode,
            input.manual_context_tokens,
            32_768,
        );
        let target_ctx_offload = resolve_target_ctx(
            gguf.context_length,
            input.context_mode,
            input.manual_context_tokens,
            16_384,
        );

        let local_cuda_devices: Vec<String> = (0..budget.local_gpu_count)
            .map(|i| format!("CUDA{i}"))
            .collect();
        let local_multi_split = if budget.local_gpu_count >= 2 {
            Some(format_tensor_split(&budget.per_gpu_usable_vram_mb))
        } else {
            None
        };

        // ------------------------------------------------------------------
        // TIER 0a (LocalVram) / TIER 0b (LocalMultiGpuVram)
        // ------------------------------------------------------------------
        let kv_min_fit = kv_cost_mb(gguf, KvQuantRung::Q4_0, target_ctx_vram, 1);
        if engram_mb == 0 && budget.vram_budget_mb > 0 && backbone_mb + kv_min_fit <= budget.vram_budget_mb
        {
            let resolved_tier = if budget.local_gpu_count >= 2 {
                ResolvedMemoryTier::LocalMultiGpuVram
            } else {
                ResolvedMemoryTier::LocalVram
            };
            let free_for_kv = budget.vram_budget_mb.saturating_sub(backbone_mb);
            let kv_rung = pick_vram_fit_kv_rung(
                gguf,
                target_ctx_vram,
                free_for_kv,
                input.requested_kv,
                cfg.adaptive_kv,
            );
            let slot_calc = calculate_slots_with_context(
                model.total_model_bytes as i64,
                Some(gguf),
                budget.vram_total_mb as i64,
                logical,
                input.ram_free_mb as i64,
                input.slot_mode,
                input.manual_slots.unwrap_or(4),
                kv_rung.as_str(),
                input.context_mode,
                input.manual_context_tokens,
            );
            let rec_slots = slot_calc.resolved_count.max(1);
            let rec_ctx_per_slot = slot_calc.kv_per_slot_tokens.max(4096);
            let rec_ctx_total = slot_calc.ctx_total_tokens.max(rec_ctx_per_slot);
            let kv_used_mb = kv_cost_mb(gguf, kv_rung, rec_ctx_per_slot, rec_slots);
            let spec = select_speculative(model, resolved_tier, 0.0, cfg.auto_speculative);
            let (dec_tps, pref_tps, bottleneck) = estimate_local_roofline(
                model,
                input.local_gpus,
                input.ram_bw_gbps,
                budget.nvme_seq_read_mbps,
                block_count,
                0,
                0,
                0,
                spec,
            );
            let army_tier = input.tier_override.unwrap_or_else(|| {
                if model.total_params_b <= 14.0 && rec_slots >= 4 {
                    ModelTier::Fast
                } else {
                    resolved_tier.default_army_tier()
                }
            });
            let (strategy, vram_layers) = if is_moe {
                let all: Vec<u32> = (0..block_count).collect();
                (
                    ModelOffloadStrategy::Moe {
                        vram_expert_layers: all.clone(),
                        ram_expert_layers: Vec::new(),
                        nvme_expert_layers: Vec::new(),
                        pinned_non_expert_mb: ceil_mb(model.non_expert_bytes),
                        engram_offloaded_to_cpu: false,
                        tensor_overrides: Vec::new(),
                    },
                    all,
                )
            } else {
                (
                    ModelOffloadStrategy::Dense {
                        gpu_layers: block_count,
                        ram_layers: 0,
                        nvme_layers: 0,
                    },
                    Vec::new(),
                )
            };
            let is_mgpu = resolved_tier == ResolvedMemoryTier::LocalMultiGpuVram;
            let plan = TieredOffloadPlan {
                model_tag: model.model_id.clone(),
                architecture: model.architecture.clone(),
                is_moe,
                block_count,
                expert_count: model.expert_count,
                expert_used_count: model.expert_used_count,
                resolved_tier,
                policy_requested: cfg.policy,
                vram_budget_mb: budget.vram_budget_mb,
                vram_used_mb: (backbone_mb + kv_used_mb).min(budget.vram_budget_mb),
                vram_reserve_mb: budget.vram_reserve_mb,
                ram_budget_mb: budget.ram_budget_mb,
                ram_used_mb: 0,
                nvme_spill_mb: 0,
                nvme_drive_path: budget.nvme_drive_path.clone(),
                load_mode: SafeLoadMode::None,
                use_mmap: false,
                disable_llama_fit: is_mgpu,
                n_gpu_layers: 999,
                vram_expert_layers: vram_layers,
                ram_expert_layers: Vec::new(),
                nvme_expert_layers: Vec::new(),
                tensor_overrides: Vec::new(),
                rpc_endpoints: Vec::new(),
                device_order: if is_mgpu { local_cuda_devices } else { Vec::new() },
                split_mode: if is_mgpu {
                    Some("layer".to_string())
                } else {
                    None
                },
                tensor_split: local_multi_split,
                strategy,
                recommended_kv_type: kv_rung.as_str().to_string(),
                recommended_slots: rec_slots,
                recommended_ctx_per_slot: rec_ctx_per_slot,
                recommended_ctx_total: rec_ctx_total,
                recommended_spec_type: spec.as_llama_spec_type().to_string(),
                spec_draft_n_max: spec.draft_n_max(),
                recommended_army_tier: army_tier,
                decode_threads: physical.clamp(4, 12),
                batch_threads: logical.clamp(4, 24),
                estimated_decode_tok_s: dec_tps,
                estimated_prefill_tok_s: pref_tps,
                limiting_bottleneck: bottleneck,
                advisories,
            };
            plan.verify_invariants()?;
            return Ok(plan);
        }

        // ------------------------------------------------------------------
        // TIER 1 — ClusterRpcVram (Wired LAN Cluster GPUs before Host RAM!)
        // ------------------------------------------------------------------
        let wired_remote_peers: Vec<&NodeHardwareProfile> = input
            .cluster_nodes
            .iter()
            .filter(|n| !n.is_coordinator && n.online && n.contributes_hardware() && n.link_class.is_wired_or_loopback() && n.usable_vram_mb() >= 4096)
            .collect();

        if cfg.enable_cluster_rpc_escalation
            && matches!(cfg.policy, TieredOffloadPolicy::Auto | TieredOffloadPolicy::VramOnly)
            && !wired_remote_peers.is_empty()
        {
            let default_ccfg = ClusterConfig::default();
            let ccfg = input.cluster_config.unwrap_or(&default_ccfg);
            let placement =
                solve_placement(model, input.cluster_nodes, ccfg, RooflineParams::default());
            if !placement.rpc_endpoints.is_empty() {
                let mut devices = local_cuda_devices.clone();
                if devices.is_empty() {
                    devices.push("CUDA0".to_string());
                }
                for idx in 0..placement.rpc_endpoints.len() {
                    devices.push(format!("RPC{idx}"));
                }
                let mut split_weights = budget.per_gpu_usable_vram_mb.clone();
                if split_weights.is_empty() {
                    split_weights.push(budget.vram_budget_mb.max(1024));
                }
                for peer in &wired_remote_peers {
                    split_weights.push(peer.usable_vram_mb().max(1024));
                }
                let pooled_vram_mb: u64 = split_weights.iter().sum();
                let rpc_spill_mb = total_model_mb.saturating_sub(pooled_vram_mb);
                let rpc_load_mode = if rpc_spill_mb > budget.ram_budget_mb {
                    SafeLoadMode::Mmap
                } else {
                    SafeLoadMode::None
                };
                let kv_rung = KvQuantRung::Q8_0;
                let rec_slots = input.manual_slots.unwrap_or(2).clamp(1, 4);
                let spec = select_speculative(model, ResolvedMemoryTier::ClusterRpcVram, 0.0, cfg.auto_speculative);
                let ot_rules: Vec<String> = if is_moe {
                    placement
                        .tensor_overrides
                        .iter()
                        .map(|r| format!("{}={}", r.pattern, r.device))
                        .collect()
                } else {
                    Vec::new()
                };
                let strategy = if is_moe {
                    ModelOffloadStrategy::Moe {
                        vram_expert_layers: (0..block_count).collect(),
                        ram_expert_layers: Vec::new(),
                        nvme_expert_layers: Vec::new(),
                        pinned_non_expert_mb: ceil_mb(model.non_expert_bytes),
                        engram_offloaded_to_cpu: model.has_engram || engram_mb > 0,
                        tensor_overrides: ot_rules.clone(),
                    }
                } else {
                    ModelOffloadStrategy::Dense {
                        gpu_layers: block_count,
                        ram_layers: 0,
                        nvme_layers: 0,
                    }
                };
                let mut rpc_advisories = advisories.clone();
                rpc_advisories.extend(placement.advisories.clone());
                let plan = TieredOffloadPlan {
                    model_tag: model.model_id.clone(),
                    architecture: model.architecture.clone(),
                    is_moe,
                    block_count,
                    expert_count: model.expert_count,
                    expert_used_count: model.expert_used_count,
                    resolved_tier: ResolvedMemoryTier::ClusterRpcVram,
                    policy_requested: cfg.policy,
                    vram_budget_mb: pooled_vram_mb,
                    vram_used_mb: total_model_mb.min(pooled_vram_mb),
                    vram_reserve_mb: budget.vram_reserve_mb,
                    ram_budget_mb: budget.ram_budget_mb,
                    ram_used_mb: rpc_spill_mb.min(budget.ram_budget_mb),
                    nvme_spill_mb: rpc_spill_mb.saturating_sub(budget.ram_budget_mb),
                    nvme_drive_path: placement
                        .drive_selection
                        .selected_drive_root
                        .or_else(|| budget.nvme_drive_path.clone()),
                    load_mode: rpc_load_mode,
                    use_mmap: rpc_load_mode == SafeLoadMode::Mmap,
                    disable_llama_fit: true,
                    n_gpu_layers: 999,
                    vram_expert_layers: if is_moe {
                        (0..block_count).collect()
                    } else {
                        Vec::new()
                    },
                    ram_expert_layers: Vec::new(),
                    nvme_expert_layers: Vec::new(),
                    tensor_overrides: ot_rules,
                    rpc_endpoints: placement.rpc_endpoints,
                    device_order: devices,
                    split_mode: Some("layer".to_string()),
                    tensor_split: Some(format_tensor_split(&split_weights)),
                    strategy,
                    recommended_kv_type: kv_rung.as_str().to_string(),
                    recommended_slots: rec_slots,
                    recommended_ctx_per_slot: target_ctx_vram,
                    recommended_ctx_total: target_ctx_vram.saturating_mul(rec_slots),
                    recommended_spec_type: spec.as_llama_spec_type().to_string(),
                    spec_draft_n_max: spec.draft_n_max(),
                    recommended_army_tier: input
                        .tier_override
                        .unwrap_or(ResolvedMemoryTier::ClusterRpcVram.default_army_tier()),
                    decode_threads,
                    batch_threads,
                    estimated_decode_tok_s: round2(placement.roofline.sync_1tok_rpc_tps.max(0.1)),
                    estimated_prefill_tok_s: round2(
                        (placement.roofline.sync_1tok_rpc_tps * 8.0).max(1.0),
                    ),
                    limiting_bottleneck: "Wired LAN RPC activation RTT / cluster VRAM bandwidth"
                        .to_string(),
                    advisories: rpc_advisories,
                };
                plan.verify_invariants()?;
                return Ok(plan);
            }
        }

        if cfg.policy == TieredOffloadPolicy::VramOnly {
            return Err(format!(
                "Model '{}' ({total_model_mb} MiB) exceeds usable CUDA VRAM ({} MiB) under policy=vram-only; use policy=auto|vram-ram|vram-ram-nvme.",
                model.model_id, budget.vram_budget_mb
            ));
        }

        // ------------------------------------------------------------------
        // TIER 2 (VramRam) vs TIER 3 (VramRamNvme) — Hybrid Local CUDA + RAM + NVMe
        // Preserves `--device CUDA0,CUDA1 --split-mode layer --tensor-split` if >=2 local GPUs!
        // ------------------------------------------------------------------
        let is_mgpu = budget.local_gpu_count >= 2;
        if is_moe {
            let pinned_non_expert_mb = ceil_mb(model.non_expert_bytes);
            let layer_routed_mb = (model
                .bytes_per_layer_routed
                .max(model.routed_expert_bytes / block_count as u64) as f64
                / MIB)
                .max(1.0);

            // Preliminary check to determine whether Tier 3 (VramRamNvme) is needed.
            let min_kv_mb = kv_cost_mb(gguf, KvQuantRung::Q4_0, target_ctx_offload, 1);
            let prelim_vram_experts = budget
                .vram_budget_mb
                .saturating_sub(pinned_non_expert_mb.saturating_add(min_kv_mb));
            let prelim_vram_layers =
                ((prelim_vram_experts as f64 / layer_routed_mb).floor() as u32).min(block_count);
            let prelim_rem_layers = block_count.saturating_sub(prelim_vram_layers);
            let prelim_spill_mb =
                ((prelim_rem_layers as f64 * layer_routed_mb).ceil() as u64).saturating_add(engram_mb);
            let will_spill_nvme = prelim_spill_mb > budget.ram_budget_mb;

            if will_spill_nvme && cfg.policy == TieredOffloadPolicy::VramRam {
                return Err(format!(
                    "Model '{}' host spill ({prelim_spill_mb} MiB) exceeds safe RAM budget ({} MiB) under policy=vram-ram; use policy=auto|vram-ram-nvme.",
                    model.model_id, budget.ram_budget_mb
                ));
            }

            let resolved_tier = if will_spill_nvme || cfg.policy == TieredOffloadPolicy::VramRamNvme && prelim_spill_mb > budget.ram_budget_mb {
                ResolvedMemoryTier::VramRamNvme
            } else {
                ResolvedMemoryTier::VramRam
            };

            let kv_rung = pick_offload_kv_rung(
                gguf,
                target_ctx_offload,
                budget.vram_budget_mb,
                pinned_non_expert_mb,
                layer_routed_mb,
                resolved_tier,
                input.requested_kv,
                cfg.adaptive_kv,
                &mut advisories,
            );
            let kv_1slot_mb = kv_cost_mb(gguf, kv_rung, target_ctx_offload, 1);

            if pinned_non_expert_mb.saturating_add(kv_1slot_mb) > budget.vram_budget_mb {
                advisories.push(format!(
                    "Pinned non-expert weights ({pinned_non_expert_mb} MiB) + KV ({kv_1slot_mb} MiB) exceed usable VRAM ({} MiB); zero routed expert layers placed in VRAM.",
                    budget.vram_budget_mb
                ));
            }

            let vram_for_experts_1 = budget
                .vram_budget_mb
                .saturating_sub(pinned_non_expert_mb.saturating_add(kv_1slot_mb));
            let n_vram_1 =
                ((vram_for_experts_1 as f64 / layer_routed_mb).floor() as u32).min(block_count);

            // Tier-aware slot cap: 1 on VramRamNvme, 1..=2 on VramRam (only 2 if it costs <=1 GPU layer).
            let rec_slots = match (resolved_tier, input.slot_mode, input.manual_slots) {
                (ResolvedMemoryTier::VramRamNvme, SlotAllocationMode::Manual, Some(m)) => {
                    let s = m.clamp(1, 2);
                    if s > 1 {
                        advisories.push(
                            "Manual slots > 1 on VramRamNvme increases NVMe page-in contention."
                                .to_string(),
                        );
                    }
                    s
                }
                (ResolvedMemoryTier::VramRamNvme, _, _) => 1,
                (ResolvedMemoryTier::VramRam, SlotAllocationMode::Manual, Some(m)) => m.clamp(1, 4),
                (ResolvedMemoryTier::VramRam, _, _) => {
                    let kv_2slot_mb = kv_cost_mb(gguf, kv_rung, target_ctx_offload, 2);
                    let vram_for_experts_2 = budget
                        .vram_budget_mb
                        .saturating_sub(pinned_non_expert_mb.saturating_add(kv_2slot_mb));
                    let n_vram_2 = ((vram_for_experts_2 as f64 / layer_routed_mb).floor() as u32)
                        .min(block_count);
                    if n_vram_1.saturating_sub(n_vram_2) <= 1
                        && vram_for_experts_2 >= budget.vram_budget_mb / 5
                    {
                        2
                    } else {
                        1
                    }
                }
                _ => 1,
            };

            let kv_mb = kv_cost_mb(gguf, kv_rung, target_ctx_offload, rec_slots);
            let vram_for_experts = budget
                .vram_budget_mb
                .saturating_sub(pinned_non_expert_mb.saturating_add(kv_mb));
            let n_vram =
                ((vram_for_experts as f64 / layer_routed_mb).floor() as u32).min(block_count);
            let rem_layers = block_count.saturating_sub(n_vram);
            let rem_routed_mb = (rem_layers as f64 * layer_routed_mb).ceil() as u64;
            let spill_total_mb = rem_routed_mb.saturating_add(engram_mb);

            let (final_tier, n_ram, n_nvme, ram_used_mb, nvme_spill_mb, load_mode) =
                if spill_total_mb <= budget.ram_budget_mb {
                    (
                        ResolvedMemoryTier::VramRam,
                        rem_layers,
                        0u32,
                        spill_total_mb,
                        0u64,
                        SafeLoadMode::None,
                    )
                } else {
                    if cfg.policy == TieredOffloadPolicy::VramRam {
                        return Err(format!(
                            "Model '{}' host spill ({spill_total_mb} MiB) exceeds safe RAM budget ({} MiB) under policy=vram-ram.",
                            model.model_id, budget.ram_budget_mb
                        ));
                    }
                    let n_ram_l =
                        ((budget.ram_budget_mb as f64 / layer_routed_mb).floor() as u32).min(rem_layers);
                    let n_nvme_l = rem_layers.saturating_sub(n_ram_l);
                    let ram_layers_mb = (n_ram_l as f64 * layer_routed_mb).round() as u64;
                    let nvme_mb = spill_total_mb.saturating_sub(ram_layers_mb);
                    (
                        ResolvedMemoryTier::VramRamNvme,
                        n_ram_l,
                        n_nvme_l,
                        ram_layers_mb.min(budget.ram_budget_mb),
                        nvme_mb.max(1),
                        SafeLoadMode::Mmap,
                    )
                };

            let ordered = order_layers_by_priority(
                block_count,
                &cfg.hot_layer_priority,
                input.profile_override,
            );
            let mut vram_expert_layers = ordered[..n_vram as usize].to_vec();
            let mut ram_expert_layers =
                ordered[n_vram as usize..(n_vram + n_ram) as usize].to_vec();
            let mut nvme_expert_layers = ordered[(n_vram + n_ram) as usize..].to_vec();
            vram_expert_layers.sort_unstable();
            ram_expert_layers.sort_unstable();
            nvme_expert_layers.sort_unstable();

            let mut cpu_layers = Vec::with_capacity((n_ram + n_nvme) as usize);
            cpu_layers.extend_from_slice(&ram_expert_layers);
            cpu_layers.extend_from_slice(&nvme_expert_layers);
            let has_engram = model.has_engram || engram_mb > 0;
            let tensor_overrides = build_moe_cpu_tensor_overrides(&cpu_layers, has_engram);

            if final_tier == ResolvedMemoryTier::VramRamNvme && budget.nvme_is_non_nvme {
                advisories.push(
                    "Selected storage drive is SATA/HDD (non-NVMe); cold expert mmap page-in will be severely bottlenecked."
                        .to_string(),
                );
            }
            if final_tier == ResolvedMemoryTier::VramRamNvme && budget.nvme_free_mb < total_model_mb
            {
                advisories.push(format!(
                    "Selected drive '{}' has {} MiB free (< {} MiB model size); verify staging space.",
                    budget.nvme_drive_path.as_deref().unwrap_or("unknown"),
                    budget.nvme_free_mb,
                    total_model_mb
                ));
            }

            let ssd_ratio = if total_model_mb > 0 {
                nvme_spill_mb as f64 / total_model_mb as f64
            } else {
                0.0
            };
            let spec = select_speculative(model, final_tier, ssd_ratio, cfg.auto_speculative);
            let (dec_tps, pref_tps, bottleneck) = estimate_local_roofline(
                model,
                input.local_gpus,
                input.ram_bw_gbps,
                budget.nvme_seq_read_mbps,
                n_vram,
                n_ram,
                n_nvme,
                if final_tier == ResolvedMemoryTier::VramRamNvme {
                    model.engram_bytes
                } else {
                    0
                },
                spec,
            );
            let vram_used_mb = pinned_non_expert_mb
                .saturating_add(kv_mb)
                .saturating_add((n_vram as f64 * layer_routed_mb).round() as u64)
                .min(budget.vram_budget_mb);

            let strategy = ModelOffloadStrategy::Moe {
                vram_expert_layers: vram_expert_layers.clone(),
                ram_expert_layers: ram_expert_layers.clone(),
                nvme_expert_layers: nvme_expert_layers.clone(),
                pinned_non_expert_mb,
                engram_offloaded_to_cpu: has_engram,
                tensor_overrides: tensor_overrides.clone(),
            };

            let plan = TieredOffloadPlan {
                model_tag: model.model_id.clone(),
                architecture: model.architecture.clone(),
                is_moe: true,
                block_count,
                expert_count: model.expert_count,
                expert_used_count: model.expert_used_count,
                resolved_tier: final_tier,
                policy_requested: cfg.policy,
                vram_budget_mb: budget.vram_budget_mb,
                vram_used_mb,
                vram_reserve_mb: budget.vram_reserve_mb,
                ram_budget_mb: budget.ram_budget_mb,
                ram_used_mb,
                nvme_spill_mb,
                nvme_drive_path: budget.nvme_drive_path.clone(),
                load_mode,
                use_mmap: load_mode == SafeLoadMode::Mmap,
                disable_llama_fit: true,
                n_gpu_layers: 999,
                vram_expert_layers,
                ram_expert_layers,
                nvme_expert_layers,
                tensor_overrides,
                rpc_endpoints: Vec::new(),
                device_order: if is_mgpu { local_cuda_devices } else { Vec::new() },
                split_mode: if is_mgpu {
                    Some("layer".to_string())
                } else {
                    None
                },
                tensor_split: local_multi_split,
                strategy,
                recommended_kv_type: kv_rung.as_str().to_string(),
                recommended_slots: rec_slots,
                recommended_ctx_per_slot: target_ctx_offload,
                recommended_ctx_total: target_ctx_offload.saturating_mul(rec_slots),
                recommended_spec_type: spec.as_llama_spec_type().to_string(),
                spec_draft_n_max: spec.draft_n_max(),
                recommended_army_tier: input
                    .tier_override
                    .unwrap_or_else(|| final_tier.default_army_tier()),
                decode_threads,
                batch_threads,
                estimated_decode_tok_s: dec_tps,
                estimated_prefill_tok_s: pref_tps,
                limiting_bottleneck: bottleneck,
                advisories,
            };
            plan.verify_invariants()?;
            return Ok(plan);
        }

        // ------------------------------------------------------------------
        // BRANCH B — Dense Model (`-ngl <K>`, ZERO `-ot` rules)
        // ------------------------------------------------------------------
        let emb_head_mb = ((total_model_mb as f64) * 0.06)
            .clamp(384.0, 2048.0)
            .round() as u64;
        let per_layer_mb = ((total_model_mb.saturating_sub(emb_head_mb)) as f64
            / block_count as f64)
            .max(1.0);

        let prelim_kv_mb = kv_cost_mb(gguf, KvQuantRung::Q4_0, target_ctx_offload, 1);
        let prelim_gpu = ((budget
            .vram_budget_mb
            .saturating_sub(emb_head_mb.saturating_add(prelim_kv_mb)) as f64
            / per_layer_mb)
            .floor() as u32)
            .min(block_count);
        let prelim_spill_mb =
            ((block_count.saturating_sub(prelim_gpu) as f64) * per_layer_mb).ceil() as u64;
        let will_spill_nvme = prelim_spill_mb > budget.ram_budget_mb;

        if will_spill_nvme && cfg.policy == TieredOffloadPolicy::VramRam {
            return Err(format!(
                "Dense model '{}' spill ({prelim_spill_mb} MiB) exceeds safe RAM budget ({} MiB) under policy=vram-ram.",
                model.model_id, budget.ram_budget_mb
            ));
        }

        let prelim_tier = if will_spill_nvme {
            ResolvedMemoryTier::VramRamNvme
        } else {
            ResolvedMemoryTier::VramRam
        };
        let kv_rung = pick_offload_kv_rung(
            gguf,
            target_ctx_offload,
            budget.vram_budget_mb,
            emb_head_mb,
            per_layer_mb,
            prelim_tier,
            input.requested_kv,
            cfg.adaptive_kv,
            &mut advisories,
        );
        let rec_slots = match (prelim_tier, input.slot_mode, input.manual_slots) {
            (ResolvedMemoryTier::VramRamNvme, _, _) => 1,
            (ResolvedMemoryTier::VramRam, SlotAllocationMode::Manual, Some(m)) => m.clamp(1, 2),
            _ => 1,
        };
        let kv_mb = kv_cost_mb(gguf, kv_rung, target_ctx_offload, rec_slots);
        let gpu_layers = ((budget
            .vram_budget_mb
            .saturating_sub(emb_head_mb.saturating_add(kv_mb)) as f64
            / per_layer_mb)
            .floor() as u32)
            .min(block_count);
        let spill_layers = block_count.saturating_sub(gpu_layers);
        let spill_mb = ((spill_layers as f64) * per_layer_mb).ceil() as u64;

        let (final_tier, ram_layers, nvme_layers, ram_used_mb, nvme_spill_mb, load_mode) =
            if spill_mb <= budget.ram_budget_mb {
                (
                    ResolvedMemoryTier::VramRam,
                    spill_layers,
                    0u32,
                    spill_mb,
                    0u64,
                    SafeLoadMode::None,
                )
            } else {
                if cfg.policy == TieredOffloadPolicy::VramRam {
                    return Err(format!(
                        "Dense model '{}' spill ({spill_mb} MiB) exceeds safe RAM budget ({} MiB) under policy=vram-ram.",
                        model.model_id, budget.ram_budget_mb
                    ));
                }
                let r_layers =
                    ((budget.ram_budget_mb as f64 / per_layer_mb).floor() as u32).min(spill_layers);
                let n_layers = spill_layers.saturating_sub(r_layers);
                let r_mb = ((r_layers as f64) * per_layer_mb).round() as u64;
                let n_mb = spill_mb.saturating_sub(r_mb).max(1);
                advisories.push(
                    "Dense model spills to NVMe mmap; every generated token reads cold dense layers from SSD."
                        .to_string(),
                );
                (
                    ResolvedMemoryTier::VramRamNvme,
                    r_layers,
                    n_layers,
                    r_mb.min(budget.ram_budget_mb),
                    n_mb,
                    SafeLoadMode::Mmap,
                )
            };

        let ssd_ratio = if total_model_mb > 0 {
            nvme_spill_mb as f64 / total_model_mb as f64
        } else {
            0.0
        };
        let spec = select_speculative(model, final_tier, ssd_ratio, cfg.auto_speculative);
        let (dec_tps, pref_tps, bottleneck) = estimate_local_roofline(
            model,
            input.local_gpus,
            input.ram_bw_gbps,
            budget.nvme_seq_read_mbps,
            gpu_layers,
            ram_layers,
            nvme_layers,
            0,
            spec,
        );
        let vram_used_mb = emb_head_mb
            .saturating_add(kv_mb)
            .saturating_add(((gpu_layers as f64) * per_layer_mb).round() as u64)
            .min(budget.vram_budget_mb);

        let plan = TieredOffloadPlan {
            model_tag: model.model_id.clone(),
            architecture: model.architecture.clone(),
            is_moe: false,
            block_count,
            expert_count: 0,
            expert_used_count: 0,
            resolved_tier: final_tier,
            policy_requested: cfg.policy,
            vram_budget_mb: budget.vram_budget_mb,
            vram_used_mb,
            vram_reserve_mb: budget.vram_reserve_mb,
            ram_budget_mb: budget.ram_budget_mb,
            ram_used_mb,
            nvme_spill_mb,
            nvme_drive_path: budget.nvme_drive_path.clone(),
            load_mode,
            use_mmap: load_mode == SafeLoadMode::Mmap,
            disable_llama_fit: true,
            n_gpu_layers: gpu_layers,
            vram_expert_layers: Vec::new(),
            ram_expert_layers: Vec::new(),
            nvme_expert_layers: Vec::new(),
            tensor_overrides: Vec::new(),
            rpc_endpoints: Vec::new(),
            device_order: if is_mgpu { local_cuda_devices } else { Vec::new() },
            split_mode: if is_mgpu {
                Some("layer".to_string())
            } else {
                None
            },
            tensor_split: local_multi_split,
            strategy: ModelOffloadStrategy::Dense {
                gpu_layers,
                ram_layers,
                nvme_layers,
            },
            recommended_kv_type: kv_rung.as_str().to_string(),
            recommended_slots: rec_slots,
            recommended_ctx_per_slot: target_ctx_offload,
            recommended_ctx_total: target_ctx_offload.saturating_mul(rec_slots),
            recommended_spec_type: spec.as_llama_spec_type().to_string(),
            spec_draft_n_max: spec.draft_n_max(),
            recommended_army_tier: input
                .tier_override
                .unwrap_or_else(|| final_tier.default_army_tier()),
            decode_threads,
            batch_threads,
            estimated_decode_tok_s: dec_tps,
            estimated_prefill_tok_s: pref_tps,
            limiting_bottleneck: bottleneck,
            advisories,
        };
        plan.verify_invariants()?;
        Ok(plan)
    }
}

fn ceil_mb(bytes: u64) -> u64 {
    bytes.div_ceil(1024 * 1024)
}

fn round2(v: f64) -> f64 {
    if v.is_finite() {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

fn format_tensor_split(usable_per_gpu: &[u64]) -> String {
    let total: f64 = usable_per_gpu.iter().sum::<u64>().max(1) as f64;
    usable_per_gpu
        .iter()
        .map(|&u| format!("{:.2}", ((u as f64) / total).max(0.05)))
        .collect::<Vec<_>>()
        .join(",")
}

fn resolve_target_ctx(
    native_ctx: i32,
    mode: ContextWindowMode,
    manual: Option<i32>,
    default_cap: i32,
) -> i32 {
    let native = if native_ctx > 0 { native_ctx } else { 32_768 };
    match (mode, manual) {
        (ContextWindowMode::Manual, Some(m)) if m > 0 => clamp_manual_context(m, native),
        _ => native.min(default_cap).max(4096),
    }
}

fn kv_cost_mb(gguf: &GgufHeaderInfo, rung: KvQuantRung, ctx_per_slot: i32, slots: i32) -> u64 {
    let bpt = kv_bytes_per_token(Some(gguf), rung.as_str());
    let total_bytes = bpt * (ctx_per_slot.max(1) as f64) * (slots.max(1) as f64);
    (total_bytes / MIB).ceil() as u64
}

fn pick_vram_fit_kv_rung(
    gguf: &GgufHeaderInfo,
    ctx_per_slot: i32,
    free_for_kv_mb: u64,
    requested_kv: Option<&str>,
    adaptive: bool,
) -> KvQuantRung {
    if let Some(raw) = requested_kv.map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")) {
        let concrete = resolve_concrete_kv_fallback(Some(raw), None);
        if let Some(r) = KvQuantRung::parse_concrete(concrete) {
            return r;
        }
    }
    if !adaptive {
        return KvQuantRung::Q8_0;
    }
    let f16_4 = kv_cost_mb(gguf, KvQuantRung::F16, ctx_per_slot, 4);
    if f16_4 <= (free_for_kv_mb * 70 / 100) {
        return KvQuantRung::F16;
    }
    let q8_2 = kv_cost_mb(gguf, KvQuantRung::Q8_0, ctx_per_slot, 2);
    if q8_2 <= free_for_kv_mb {
        return KvQuantRung::Q8_0;
    }
    KvQuantRung::Q4_0
}

#[allow(clippy::too_many_arguments)]
fn pick_offload_kv_rung(
    gguf: &GgufHeaderInfo,
    ctx_per_slot: i32,
    vram_budget_mb: u64,
    pinned_mb: u64,
    layer_cost_mb: f64,
    tier: ResolvedMemoryTier,
    requested_kv: Option<&str>,
    adaptive: bool,
    advisories: &mut Vec<String>,
) -> KvQuantRung {
    if let Some(raw) = requested_kv.map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")) {
        let concrete = resolve_concrete_kv_fallback(Some(raw), None);
        if let Some(r) = KvQuantRung::parse_concrete(concrete) {
            let cost = kv_cost_mb(gguf, r, ctx_per_slot, 1);
            if pinned_mb.saturating_add(cost) <= vram_budget_mb || r == KvQuantRung::Q4_0 {
                return r;
            }
            advisories.push(format!(
                "Manual KV '{}' ({cost} MiB) plus pinned weights ({pinned_mb} MiB) exceeded VRAM ({vram_budget_mb} MiB); stepping down to q4_0.",
                r.as_str()
            ));
            return KvQuantRung::Q4_0;
        }
    }
    if !adaptive {
        return KvQuantRung::Q8_0;
    }

    let kv_f16 = kv_cost_mb(gguf, KvQuantRung::F16, ctx_per_slot, 1);
    let kv_q8 = kv_cost_mb(gguf, KvQuantRung::Q8_0, ctx_per_slot, 1);
    let kv_q4 = kv_cost_mb(gguf, KvQuantRung::Q4_0, ctx_per_slot, 1);
    let layer_u64 = layer_cost_mb.ceil().max(1.0) as u64;

    let mut cur = KvQuantRung::F16;
    if pinned_mb.saturating_add(kv_f16) > (vram_budget_mb / 2)
        || kv_f16.saturating_sub(kv_q8) >= layer_u64
        || kv_f16 > (vram_budget_mb * 15 / 100)
    {
        cur = KvQuantRung::Q8_0;
    }
    if cur == KvQuantRung::Q8_0
        && (tier == ResolvedMemoryTier::VramRamNvme
            || pinned_mb.saturating_add(kv_q8) > (vram_budget_mb * 45 / 100)
            || kv_q8.saturating_sub(kv_q4) >= layer_u64)
    {
        cur = KvQuantRung::Q4_0;
    }
    cur
}

fn select_speculative(
    model: &MoEModelProfile,
    tier: ResolvedMemoryTier,
    ssd_spill_ratio: f64,
    auto_spec: bool,
) -> SpeculativeSelection {
    if !auto_spec {
        return SpeculativeSelection::None;
    }
    if model.has_mtp_tensors {
        return SpeculativeSelection::DraftMtp {
            draft_n_max: DEFAULT_MTP_DRAFT_N_MAX,
        };
    }
    if tier != ResolvedMemoryTier::VramRamNvme || (model.is_moe() && ssd_spill_ratio <= 0.35) {
        return SpeculativeSelection::NgramCache;
    }
    SpeculativeSelection::None
}

#[allow(clippy::too_many_arguments)]
fn estimate_local_roofline(
    model: &MoEModelProfile,
    local_gpus: &[GpuDeviceSpec],
    ram_bw_gbps: f64,
    nvme_seq_read_mbps: f64,
    vram_layers: u32,
    ram_layers: u32,
    nvme_layers: u32,
    engram_nvme_bytes: u64,
    spec: SpeculativeSelection,
) -> (f64, f64, String) {
    let total_layers = model.total_layers.max(1) as f64;
    let raw_gpu_bw: f64 = if local_gpus.is_empty() {
        0.0
    } else {
        local_gpus
            .iter()
            .map(|g| {
                if g.mem_bw_gbps > 10.0 {
                    g.mem_bw_gbps
                } else {
                    lookup_gpu_bandwidth_gbps(&g.name)
                }
            })
            .sum()
    };
    let eff_gpu_bw_gbps = (raw_gpu_bw * 0.80).max(50.0);
    let eff_ram_bw_gbps = (ram_bw_gbps.max(25.0) * 0.65).max(16.0);
    let eff_nvme_bw_gbps = (nvme_seq_read_mbps.max(250.0) / 1000.0).max(0.25);

    let (batch_m, alpha) = match spec {
        SpeculativeSelection::DraftMtp { draft_n_max } => ((draft_n_max as usize) + 1, 0.72),
        SpeculativeSelection::NgramCache => (3usize, 0.45),
        SpeculativeSelection::None => (1usize, 0.0),
    };
    let expected_toks = if batch_m > 1 {
        expected_tokens_per_step(batch_m - 1, alpha)
    } else {
        1.0
    };

    let (vram_bytes, ram_bytes, nvme_bytes) = if model.is_moe() {
        let active_routed_ratio =
            u_eff(model.expert_count, model.expert_used_count, batch_m, 0.12)
                / (model.expert_count.max(1) as f64);
        let routed_per_layer = model
            .bytes_per_layer_routed
            .max(model.routed_expert_bytes / model.total_layers.max(1) as u64) as f64;
        let vram_b = (model.non_expert_bytes as f64)
            + (vram_layers as f64) * routed_per_layer * active_routed_ratio;
        let ram_b = (ram_layers as f64) * routed_per_layer * active_routed_ratio;
        let nvme_b = (nvme_layers as f64) * routed_per_layer * active_routed_ratio;
        (vram_b, ram_b, nvme_b)
    } else {
        let per_layer = (model.total_model_bytes as f64) / total_layers;
        (
            (vram_layers as f64) * per_layer,
            (ram_layers as f64) * per_layer,
            (nvme_layers as f64) * per_layer,
        )
    };

    let vram_ms = (vram_bytes / 1e9) / eff_gpu_bw_gbps * 1000.0;
    let ram_ms = (ram_bytes / 1e9) / eff_ram_bw_gbps * 1000.0;
    let nvme_ms = (nvme_bytes / 1e9) / eff_nvme_bw_gbps * 1000.0;
    let engram_ms = if engram_nvme_bytes > 0 {
        engram_exposed_latency_ms(
            model,
            batch_m,
            eff_nvme_bw_gbps,
            (vram_ms + ram_ms).max(0.5),
            true,
        )
    } else {
        0.0
    };

    let step_ms = (vram_ms + ram_ms + nvme_ms + engram_ms).max(0.5);
    let decode_tps = round2((1000.0 / step_ms) * expected_toks);

    // Prefill roofline (batch_m = 512 reads active weights once per micro-batch).
    let prefill_step_ms = if model.is_moe() {
        let p_ratio = u_eff(model.expert_count, model.expert_used_count, 512, 0.12)
            / (model.expert_count.max(1) as f64);
        let routed_per_layer = model
            .bytes_per_layer_routed
            .max(model.routed_expert_bytes / model.total_layers.max(1) as u64) as f64;
        let pv = ((model.non_expert_bytes as f64) + (vram_layers as f64) * routed_per_layer * p_ratio)
            / 1e9
            / eff_gpu_bw_gbps
            * 1000.0;
        let pr = ((ram_layers as f64) * routed_per_layer * p_ratio) / 1e9 / eff_ram_bw_gbps * 1000.0;
        let pn = ((nvme_layers as f64) * routed_per_layer * p_ratio) / 1e9 / eff_nvme_bw_gbps * 1000.0;
        (pv + pr + pn).max(1.0)
    } else {
        step_ms.max(1.0)
    };
    let gpu_tflops: f64 = local_gpus
        .iter()
        .map(|g| g.compute_tflops_fp16.max(40.0))
        .sum::<f64>()
        .max(20.0);
    let active_params_b = model.active_params_b.max(model.total_params_b.min(16.0)).max(1.0);
    let compute_prefill_tps = (gpu_tflops * 0.50 * 1e12) / (2.0 * active_params_b * 1e9);
    let bw_prefill_tps = (512.0 * 1000.0) / prefill_step_ms;
    let prefill_tps = round2(bw_prefill_tps.min(compute_prefill_tps).max(decode_tps));

    let bottleneck = if nvme_ms >= ram_ms && nvme_ms >= vram_ms && nvme_ms >= engram_ms && nvme_ms > 0.01
    {
        "NVMe mmap page-in bandwidth"
    } else if engram_ms >= ram_ms && engram_ms >= vram_ms && engram_ms > 0.01 {
        "Engram SSD lookup bandwidth"
    } else if ram_ms >= vram_ms && ram_ms > 0.01 {
        "Host DDR5 GEMV bandwidth"
    } else {
        "CUDA VRAM bandwidth"
    };

    (decode_tps, prefill_tps, bottleneck.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::models::LinkClass;
    use crate::cluster::roofline::{
        preset_deepseek_v4_1_1214_iq1_s, preset_llama_3_3_70b_q4_k_m, preset_qwen3_30b_a3b_iq4_xs,
    };

    fn rtx_5080(index: u32) -> GpuDeviceSpec {
        GpuDeviceSpec {
            index,
            name: "NVIDIA GeForce RTX 5080".to_string(),
            vram_total_mb: 16_303,
            vram_free_mb: 14_500,
            mem_bw_gbps: 960.0,
            compute_tflops_fp16: 112.0,
            pcie_gen: 5,
            pcie_lanes: 16,
            bw_provenance: "measured".to_string(),
        }
    }

    fn gen4_nvme() -> StorageDriveProfile {
        StorageDriveProfile {
            drive_root: "C:\\".to_string(),
            volume_label: "OS-NVMe".to_string(),
            bus_type: StorageBusType::Nvme,
            total_bytes: 2 * 1024 * 1024 * 1024 * 1024,
            free_bytes: 500 * 1024 * 1024 * 1024,
            seq_read_mbps: 6500.0,
            rand4k_iops: 600_000.0,
            is_selected_fastest: true,
            provenance: "measured".to_string(),
        }
    }

    fn base_input<'a>(
        model: &'a MoEModelProfile,
        gpus: &'a [GpuDeviceSpec],
        drives: &'a [StorageDriveProfile],
        cluster_nodes: &'a [NodeHardwareProfile],
        cfg: &'a TieredOffloadConfig,
        ram_total_mb: u64,
        ram_free_mb: u64,
    ) -> TieredOffloadInput<'a> {
        TieredOffloadInput {
            model,
            gguf: None,
            local_gpus: gpus,
            ram_total_mb,
            ram_free_mb,
            ram_bw_gbps: 80.0,
            drives,
            cluster_nodes,
            cluster_config: None,
            logical_cores: 16,
            slot_mode: SlotAllocationMode::Auto,
            manual_slots: None,
            requested_kv: Some("auto"),
            context_mode: ContextWindowMode::Auto,
            manual_context_tokens: None,
            config: cfg,
            profile_override: None,
            tier_override: None,
        }
    }

    #[test]
    fn deepseek_1214_97gb_on_16gb_vram_32gb_ram_resolves_vram_ram_nvme_and_verifies_invariants() {
        let model = preset_deepseek_v4_1_1214_iq1_s();
        let gpus = vec![rtx_5080(0)];
        let drives = vec![gen4_nvme()];
        let cfg = TieredOffloadConfig::default();
        let input = base_input(&model, &gpus, &drives, &[], &cfg, 32_768, 24_000);
        let plan = TieredOffloadPlanner::solve(&input).unwrap();

        assert_eq!(plan.resolved_tier, ResolvedMemoryTier::VramRamNvme);
        assert_eq!(plan.load_mode, SafeLoadMode::Mmap);
        assert!(plan.use_mmap);
        assert_eq!(plan.n_gpu_layers, 999);
        assert_eq!(plan.recommended_slots, 1);
        assert_eq!(plan.recommended_spec_type, "draft-mtp");
        assert!(plan.disable_llama_fit);
        assert!(plan.tensor_overrides.iter().any(|r| r == ".*engram.*=CPU"));
        // EdgeFirst must place layer 0 and layer 39 in VRAM!
        assert!(plan.vram_expert_layers.contains(&0));
        assert!(plan.vram_expert_layers.contains(&39));
        assert!(!plan.ram_expert_layers.is_empty());
        assert!(!plan.nvme_expert_layers.is_empty());
        assert_eq!(
            plan.vram_expert_layers.len()
                + plan.ram_expert_layers.len()
                + plan.nvme_expert_layers.len(),
            40
        );
        assert!(plan.estimated_decode_tok_s > 0.0);
        assert!(plan.verify_invariants().is_ok());
    }

    #[test]
    fn dense_70b_escalates_vram_ram_on_64gb_and_vram_ram_nvme_on_32gb_with_zero_ot_rules() {
        let model = preset_llama_3_3_70b_q4_k_m();
        let gpus = vec![rtx_5080(0)];
        let drives = vec![gen4_nvme()];
        let cfg = TieredOffloadConfig::default();

        let p64 = TieredOffloadPlanner::solve(&base_input(
            &model, &gpus, &drives, &[], &cfg, 65_536, 52_000,
        ))
        .unwrap();
        assert_eq!(p64.resolved_tier, ResolvedMemoryTier::VramRam);
        assert_eq!(p64.load_mode, SafeLoadMode::None);
        assert!(p64.tensor_overrides.is_empty());
        assert!(p64.n_gpu_layers > 0 && p64.n_gpu_layers < 80);

        let p32 = TieredOffloadPlanner::solve(&base_input(
            &model, &gpus, &drives, &[], &cfg, 32_768, 22_000,
        ))
        .unwrap();
        assert_eq!(p32.resolved_tier, ResolvedMemoryTier::VramRamNvme);
        assert_eq!(p32.load_mode, SafeLoadMode::Mmap);
        assert!(p32.tensor_overrides.is_empty());
        assert!(p32.n_gpu_layers > 0 && p32.n_gpu_layers < 80);
    }

    #[test]
    fn dual_gpu_cuda_offloads_gpu_to_gpu_first_and_keeps_cuda_split_on_hybrid_spill() {
        let qwen30 = preset_qwen3_30b_a3b_iq4_xs();
        let two_gpus = vec![rtx_5080(0), rtx_5080(1)];
        let drives = vec![gen4_nvme()];
        let cfg = TieredOffloadConfig::default();

        // 16.9 GiB model overflows 1x 16 GB GPU -> fits cleanly in 2x 16 GB CUDA multi-GPU VRAM!
        let plan_mgpu = TieredOffloadPlanner::solve(&base_input(
            &qwen30, &two_gpus, &drives, &[], &cfg, 32_768, 24_000,
        ))
        .unwrap();
        assert_eq!(plan_mgpu.resolved_tier, ResolvedMemoryTier::LocalMultiGpuVram);
        assert_eq!(plan_mgpu.device_order, vec!["CUDA0", "CUDA1"]);
        assert_eq!(plan_mgpu.split_mode.as_deref(), Some("layer"));
        assert!(plan_mgpu.tensor_split.is_some());
        assert_eq!(plan_mgpu.ram_used_mb, 0);

        // 97 GiB DeepSeek on 2x 16 GB GPUs keeps CUDA0,CUDA1 split AND packs more layers in VRAM!
        let ds = preset_deepseek_v4_1_1214_iq1_s();
        let one_gpu = vec![rtx_5080(0)];
        let plan_1gpu = TieredOffloadPlanner::solve(&base_input(
            &ds, &one_gpu, &drives, &[], &cfg, 32_768, 24_000,
        ))
        .unwrap();
        let plan_2gpu = TieredOffloadPlanner::solve(&base_input(
            &ds, &two_gpus, &drives, &[], &cfg, 32_768, 24_000,
        ))
        .unwrap();
        assert_eq!(plan_2gpu.device_order, vec!["CUDA0", "CUDA1"]);
        assert!(plan_2gpu.tensor_split.is_some());
        assert!(plan_2gpu.vram_expert_layers.len() > plan_1gpu.vram_expert_layers.len());
    }

    #[test]
    fn wired_cluster_peer_escalates_to_cluster_rpc_vram_while_wifi_peer_is_ignored() {
        let model = preset_qwen3_30b_a3b_iq4_xs();
        let gpus = vec![rtx_5080(0)];
        let drives = vec![gen4_nvme()];
        let cfg = TieredOffloadConfig::default();

        let coord = NodeHardwareProfile {
            node_id: "coord".into(),
            lan_ip: "192.168.137.1".into(),
            is_coordinator: true,
            link_class: LinkClass::WiredEthernet,
            gpus: vec![rtx_5080(0)],
            ram_total_mb: 32_768,
            ram_free_mb: 24_000,
            storage_drives: drives.clone(),
            online: true,
            ..NodeHardwareProfile::default()
        };
        let wired_peer = NodeHardwareProfile {
            node_id: "server-2".into(),
            lan_ip: "192.168.137.2".into(),
            is_coordinator: false,
            link_class: LinkClass::WiredEthernet,
            gpus: vec![rtx_5080(0)],
            ram_total_mb: 32_768,
            ram_free_mb: 24_000,
            online: true,
            ..NodeHardwareProfile::default()
        };
        let nodes = vec![coord.clone(), wired_peer];
        let plan = TieredOffloadPlanner::solve(&base_input(
            &model, &gpus, &drives, &nodes, &cfg, 32_768, 24_000,
        ))
        .unwrap();
        assert_eq!(plan.resolved_tier, ResolvedMemoryTier::ClusterRpcVram);
        assert!(!plan.rpc_endpoints.is_empty());
        assert_eq!(plan.device_order, vec!["CUDA0", "RPC0"]);

        // Wi-Fi peer must NOT trigger ClusterRpcVram!
        let wifi_peer = NodeHardwareProfile {
            node_id: "wifi-laptop".into(),
            lan_ip: "192.168.1.99".into(),
            is_coordinator: false,
            link_class: LinkClass::Wifi,
            gpus: vec![rtx_5080(0)],
            ram_total_mb: 32_768,
            ram_free_mb: 24_000,
            online: true,
            ..NodeHardwareProfile::default()
        };
        let wifi_nodes = vec![coord, wifi_peer];
        let plan_wifi = TieredOffloadPlanner::solve(&base_input(
            &model, &gpus, &drives, &wifi_nodes, &cfg, 32_768, 24_000,
        ))
        .unwrap();
        assert_ne!(plan_wifi.resolved_tier, ResolvedMemoryTier::ClusterRpcVram);
    }

    #[test]
    fn profiled_hot_layers_and_policy_gates_work_deterministically() {
        let model = preset_deepseek_v4_1_1214_iq1_s();
        let gpus = vec![rtx_5080(0)];
        let drives = vec![gen4_nvme()];

        // Strict VramOnly rejects 97 GiB model on 16 GB GPU.
        let vram_only = TieredOffloadConfig {
            policy: TieredOffloadPolicy::VramOnly,
            ..TieredOffloadConfig::default()
        };
        assert!(TieredOffloadPlanner::solve(&base_input(
            &model, &gpus, &drives, &[], &vram_only, 32_768, 24_000
        ))
        .is_err());

        // ExpertProfileStore loads custom hot layers from temp state_dir safely.
        let tmp = tempfile::tempdir().unwrap();
        let prof_path = ExpertProfileStore::profile_path(tmp.path(), None, &model.model_id);
        fs::create_dir_all(prof_path.parent().unwrap()).unwrap();
        fs::write(
            &prof_path,
            r#"{"schemaVersion":1,"modelKey":"ds","blockCount":40,"hotLayersDesc":[15,16,17,15,999],"source":"trace"}"#,
        )
        .unwrap();
        let loaded = ExpertProfileStore::load_for_model(tmp.path(), None, &model.model_id).unwrap();

        let cfg = TieredOffloadConfig::default();
        let mut input = base_input(&model, &gpus, &drives, &[], &cfg, 32_768, 24_000);
        input.profile_override = Some(&loaded);
        let plan = TieredOffloadPlanner::solve(&input).unwrap();
        assert!(plan.vram_expert_layers.contains(&15));
        assert!(plan.vram_expert_layers.contains(&16));
        assert!(plan.vram_expert_layers.contains(&17));
    }
}
