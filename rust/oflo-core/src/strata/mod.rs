//! Native generalized Strata 3-tier MoE engine (`VRAM + RAM + NVMe + Multi-PC LAN Cluster`).
//!
//! Single source of truth for zero-allowlist GGUF geometry, Server-PC-first $N \ge 1$ topology
//! planning, Roofline throughput forecasting, canonical `llama-server` / `oflo-verifyd` CLI
//! emission, and closed-loop `/metrics` calibration.

pub mod args;
pub mod binary_probe;
pub mod calibration;
pub mod envelope;
pub mod geometry;
pub mod roofline;
pub mod solver;

use crate::cluster::models::{
    DriveSelectionResult, InferencePoolMode, NodeActivitySummary, PipelineInferenceStage,
    RouterBackendsPushPayload, TensorOverrideRule,
};
use crate::models::{ContextWindowMode, SlotAllocationMode, SlotConfig, VramFitStatus};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub use args::{
    apply_plan_to_engine_config, emit_llama_server_args, emit_llama_server_env,
    emit_oflo_v8_engine_args, emit_oflo_v8_engine_env, emit_oflo_v8_rpc_args, emit_verifyd_args,
};
pub use binary_probe::{
    parse_oflo_v8_caps_json, probe_binary_caps, resolve_oflo_v8_or_strata_exe,
    resolve_oflo_v8_or_strata_rpc_exe, resolve_strata_or_standard_exe,
    resolve_strata_or_standard_rpc_exe, MoeCacheSplitBehavior, StrataBinaryCaps,
};
pub use calibration::{
    invert_zipf_s, StrataCalibrationEntry, StrataCalibrationStore, StrataTelemetrySample,
    CALIBRATION_SCHEMA_VERSION, MAX_OOM_BACKOFF_STEP,
};
pub use envelope::{
    calibrated_usable_vram_mb, hardware_preset_cluster_server24_host16,
    hardware_preset_host_5080_solo, hardware_preset_server_blackwell_solo,
    lookup_gpu_bandwidth_gbps, rank_drives_fastest_first, safe_usable_ram_mb, safe_usable_vram_mb,
    select_coordinator_drive, select_primary_coordinator_index, ClusterTopology, NvmeGen,
    TopologyNode,
};
pub use geometry::{
    clamp_manual_context, estimate_worker_kv_cache_mb, find_moe_preset, from_gguf_header_and_bytes,
    from_gguf_paths, kv_bytes_per_token, normalize_kv_cache_mode, preset_by_name,
    preset_catalog_moe, preset_deepseek_v4_1_flash_ud_iq2_xxs, preset_qwen3_30b_a3b_iq4_xs,
    resolve_concrete_kv_fallback, ExternalLookupKind, LayerTensorBytes, StrataModelGeometry,
    TensorFileSpan,
};
pub use roofline::{
    engram_exposed_latency_ms, estimate_prespec_hit_rate, expected_tokens_per_step,
    forecast_oflo_v8_plan, forecast_strata_plan, optimal_cpu_share, saguaro_fanout_budget, u_eff,
    u_eff_ratio, u_uniform, zipf_harmonic, RooflineEngineMode, RooflineParams,
    DEFAULT_ACCEPTANCE_ALPHA, DEFAULT_DRAFT_MS_PER_TOK, DEFAULT_LOCALITY_ETA, DEFAULT_ZIPF_SKEW,
    HELPER_TIMEOUT_MAX_MS, HELPER_TIMEOUT_MIN_MS, HELPER_TIMEOUT_VERIFY_FRACTION,
};
pub use solver::{
    calculate_slots, calculate_slots_with_context, rebalance_after_node_drop,
    rebalance_topology_after_node_drop, solve_placement, solve_topology_plan,
};

/// User-facing Strata engine toggle persisted in `OfloConfig` (default: `Auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum StrataMode {
    /// Automatically engages VRAM / RAM / NVMe / Cluster tiering whenever needed.
    #[default]
    Auto,
    /// Disables Strata MoE cache / FFN / NVMe streaming flags (standard VRAM/RPC only).
    Off,
}

impl StrataMode {
    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "disabled" | "false" | "0" | "none" => Self::Off,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }
}

/// Closed-world execution tier making illegal placement combinations unrepresentable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum StrataFitTier {
    #[default]
    VramOnly,
    VramRamHybrid,
    VramRamNvmeStream,
    ClusterPooledVram,
    ClusterHaldaStrata,
}

impl StrataFitTier {
    pub fn badge_label(self) -> &'static str {
        match self {
            Self::VramOnly => "VRAM",
            Self::VramRamHybrid => "Strata VRAM+RAM",
            Self::VramRamNvmeStream => "Strata NVMe",
            Self::ClusterPooledVram => "Cluster VRAM",
            Self::ClusterHaldaStrata => "Cluster Strata",
        }
    }

    pub fn to_vram_fit_status(self) -> VramFitStatus {
        match self {
            Self::VramOnly => VramFitStatus::FitsVram,
            Self::VramRamHybrid | Self::VramRamNvmeStream => VramFitStatus::StrataTiered,
            Self::ClusterPooledVram | Self::ClusterHaldaStrata => VramFitStatus::ClusterPooled,
        }
    }
}

/// Verified `llama-server b13642` `--load-mode` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum StrataLoadMode {
    #[default]
    Auto,
    None,
    Mmap,
    MmapMlock,
    Dio,
}

impl StrataLoadMode {
    pub fn as_cli_value(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Mmap => "mmap",
            Self::MmapMlock => "mmap+mlock",
            Self::Dio => "dio",
        }
    }
}

/// Verified `llama-server b13642` `--lazy-mode` values (`on` strictly requires `mmap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum StrataLazyMode {
    #[default]
    Auto,
    On,
    Off,
}

impl StrataLazyMode {
    pub fn as_cli_value(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

/// Exact MoE or dense-FFN offload directive mapped 1-to-1 to `llama-server` flags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum StrataOffloadDirective {
    /// All model weights live in GPU VRAM (single GPU or pooled RPC GPUs).
    FullGpu,
    /// MoE routed experts offloaded on Coordinator layers with dynamic GPU cache + parallel CPU miss share.
    MoeTiered {
        /// True emits `-cmoe`; false emits `-ncmoe n_cpu_moe_layers`.
        all_cpu_moe: bool,
        /// Number of leading layers whose routed experts stay on host CPU/RAM/NVMe (0..N_coord).
        n_cpu_moe_layers: u32,
        /// `--moe-cache-mib` total value passed to stock `b13642` (already guarded for RPC split).
        moe_cache_mib: u64,
        /// Per-device cache MiB list emitted when `engine/strata/` drop-in supports `PerDeviceList`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        per_device_cache_mib: Option<Vec<u64>>,
        /// Effective hot-expert cache MiB resident on Coordinator GPU.
        effective_coord_cache_mib: u64,
        /// Roofline-solved fraction `[0.0, 1.0]` of RAM cache misses computed on CPU in parallel.
        moe_cache_cpu_share: f32,
        /// Emits `--strata-mailbox` when `engine/strata/` drop-in supports 3 us CUDA mailbox.
        #[serde(default)]
        use_cuda_mailbox: bool,
    },
    /// Oversized dense model fallback: keep attention + KV in VRAM, offload first N FFN blocks (`-ncffn`).
    DenseFfnTiered { n_cpu_ffn_layers: u32 },
}

/// Solver inputs controlling user slot, KV, context, and Strata mode preferences.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataSolvePolicy {
    pub strata_mode: StrataMode,
    pub slot_mode: SlotAllocationMode,
    pub manual_slots: i32,
    pub kv_cache_type: String,
    pub context_mode: ContextWindowMode,
    pub manual_context_tokens: Option<i32>,
    pub allow_wifi_backbone_override: bool,
    pub os_is_windows: bool,
}

impl Default for StrataSolvePolicy {
    fn default() -> Self {
        Self {
            strata_mode: StrataMode::Auto,
            slot_mode: SlotAllocationMode::Auto,
            manual_slots: 4,
            kv_cache_type: "auto".to_string(),
            context_mode: ContextWindowMode::Auto,
            manual_context_tokens: None,
            allow_wifi_backbone_override: false,
            os_is_windows: cfg!(windows),
        }
    }
}

/// Closed-form Roofline benchmark forecast surfaced in CLI (`oflo-mcp strata plan`) and UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct StrataForecast {
    pub decode_tok_per_sec: f64,
    pub decode_tok_per_sec_mtp: f64,
    pub decode_tok_per_sec_uniform_floor: f64,
    pub prefill_tok_per_sec_2k: f64,
    pub ttft_2k_ms: f64,
    pub expected_vram_hit_rate: f64,
    pub expected_ram_hit_rate: f64,
    pub expected_nvme_miss_rate: f64,
    pub nvme_mb_per_tok: f64,
    pub ram_mb_per_tok: f64,
    pub pcie_mb_per_tok: f64,
    pub bottleneck_tier: String,
    pub zipf_exponent_used: f64,
    pub provenance: String,
}

/// Compact UI/status summary persisted into `engine-config.json` and `/api/status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct StrataPlanSummary {
    pub mode: StrataMode,
    pub fit_tier: StrataFitTier,
    #[serde(alias = "badgeLabel")]
    pub badge: String,
    #[serde(alias = "primaryHostName")]
    pub streaming_host: String,
    pub is_server_primary: bool,
    #[serde(alias = "remoteLayers")]
    pub remote_gpu_layers: u32,
    #[serde(alias = "moeCacheMib")]
    pub coord_moe_cache_mib: u64,
    pub moe_cache_cpu_share: f32,
    pub load_mode: StrataLoadMode,
    pub lazy_mode: StrataLazyMode,
    pub is_strata_accelerated_binary: bool,
    pub predicted_decode_tps: f64,
    pub predicted_mtp_tps: f64,
    pub predicted_floor_tps: f64,
    pub predicted_prefill_2k_tps: f64,
    pub predicted_ttft_2k_ms: f64,
    #[serde(alias = "vramHitRate")]
    pub expected_vram_hit_rate: f64,
    pub ram_hit_rate: f64,
    pub nvme_miss_rate: f64,
    pub bottleneck_tier: String,
    pub selected_drive_root: Option<String>,
    pub provenance: String,
    /// Active DirectIO queue depth emitted via `--strata-dio-qd` (when supported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dio_queue_depth: Option<u32>,
    /// Active speculative decoding strategy (`draft-mtp`, `ngram-mod,ngram-simple`, or `none`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_type: Option<String>,
    /// Persisted OOM backoff step (`0` = tight 92–94% pack, `3` = conservative floor).
    #[serde(default)]
    pub oom_backoff_step: u32,
    /// Effective Coordinator NVMe DirectIO bandwidth (GB/s) used by the solver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_nvme_dio_gbps: Option<f64>,
}

/// Single authoritative placement plan consumed across Standalone, LAN, Cluster, `oflo-verifyd`,
/// `jstack-router`, `local-aide/engine/switch-engine.mjs`, and WPF UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataTopologyPlan {
    pub strata_mode: StrataMode,
    pub fit_tier: StrataFitTier,
    pub pool_mode: InferencePoolMode,
    pub primary_node_id: String,
    pub primary_host_name: String,
    pub is_server_primary: bool,
    pub offload: StrataOffloadDirective,
    pub n_gpu_layers: i32,
    pub load_mode: StrataLoadMode,
    pub lazy_mode: StrataLazyMode,
    pub kv_offload_dir: Option<PathBuf>,
    pub batch_size: u32,
    pub ubatch_size: u32,
    pub decode_threads: u32,
    pub batch_threads: u32,
    pub spec_type: String,
    pub spec_draft_n_max: Option<u32>,
    pub slot_plan: SlotConfig,
    pub vram_kv_budget_mb: u64,
    pub coord_layers: u32,
    pub remote_layers: u32,
    pub embd_offloaded_to_rpc0: bool,
    pub device_order: Vec<String>,
    pub rpc_endpoints: Vec<String>,
    pub split_mode: Option<String>,
    pub tensor_split: Vec<f64>,
    pub tensor_overrides: Vec<TensorOverrideRule>,
    pub pipeline_stages: Vec<PipelineInferenceStage>,
    pub node_activities: Vec<NodeActivitySummary>,
    pub router_payload: RouterBackendsPushPayload,
    pub selected_drive: DriveSelectionResult,
    pub backend_binary: PathBuf,
    pub is_strata_accelerated_binary: bool,
    /// Pooled DirectIO queue depth (`16` Gen 4 / `32` Gen 5) emitted when Patch `0003` is present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dio_queue_depth: Option<u32>,
    /// Persisted OOM backoff step (`0..=3`) applied while sizing VRAM budgets.
    #[serde(default)]
    pub oom_backoff_step: u32,
    /// Effective Coordinator NVMe DirectIO throughput (GB/s) used by the solver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_nvme_dio_gbps: Option<f64>,
    pub topology_fingerprint: String,
    pub forecast: StrataForecast,
    pub advisories: Vec<String>,
    pub solve_time_us: u64,
}

impl StrataTopologyPlan {
    pub fn summary(&self) -> StrataPlanSummary {
        let (coord_moe_cache_mib, moe_cache_cpu_share) = match &self.offload {
            StrataOffloadDirective::MoeTiered {
                effective_coord_cache_mib,
                moe_cache_cpu_share,
                ..
            } => (*effective_coord_cache_mib, *moe_cache_cpu_share),
            _ => (0, 0.0),
        };
        let measured_nvme_dio_gbps = self
            .effective_nvme_dio_gbps
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| (v * 100.0).round() / 100.0);
        StrataPlanSummary {
            mode: self.strata_mode,
            fit_tier: self.fit_tier,
            badge: self.fit_tier.badge_label().to_string(),
            streaming_host: self.primary_host_name.clone(),
            is_server_primary: self.is_server_primary,
            remote_gpu_layers: self.remote_layers,
            coord_moe_cache_mib,
            moe_cache_cpu_share,
            load_mode: self.load_mode,
            lazy_mode: self.lazy_mode,
            is_strata_accelerated_binary: self.is_strata_accelerated_binary,
            predicted_decode_tps: self.forecast.decode_tok_per_sec,
            predicted_mtp_tps: self.forecast.decode_tok_per_sec_mtp,
            predicted_floor_tps: self.forecast.decode_tok_per_sec_uniform_floor,
            predicted_prefill_2k_tps: self.forecast.prefill_tok_per_sec_2k,
            predicted_ttft_2k_ms: self.forecast.ttft_2k_ms,
            expected_vram_hit_rate: self.forecast.expected_vram_hit_rate,
            ram_hit_rate: self.forecast.expected_ram_hit_rate,
            nvme_miss_rate: self.forecast.expected_nvme_miss_rate,
            bottleneck_tier: self.forecast.bottleneck_tier.clone(),
            selected_drive_root: self.selected_drive.selected_drive_root.clone(),
            provenance: self.forecast.provenance.clone(),
            dio_queue_depth: self.dio_queue_depth,
            spec_type: (!self.spec_type.is_empty() && self.spec_type != "none")
                .then(|| self.spec_type.clone()),
            oom_backoff_step: self.oom_backoff_step,
            measured_nvme_dio_gbps,
        }
    }
}

fn default_strata_train_offload_mode() -> String {
    "auto".to_string()
}

fn default_strata_nvme_cap_gb() -> u32 {
    96
}

fn default_true_strata() -> bool {
    true
}

/// Phase 2 Strata 3-tier MoE/FFN training offload policy mirrored 1-to-1 across Rust, Python, and WPF.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataTrainingPolicy {
    #[serde(default = "default_strata_train_offload_mode")]
    pub strata_offload: String,
    #[serde(default)]
    pub strata_vram_cache_mb: u32,
    #[serde(default)]
    pub strata_ram_cache_mb: u32,
    #[serde(default)]
    pub strata_nvme_cache_dir: String,
    #[serde(default = "default_strata_nvme_cap_gb")]
    pub strata_nvme_cache_cap_gb: u32,
    #[serde(default)]
    pub routed_expert_lora: bool,
    #[serde(default = "default_true_strata")]
    pub auto_export_gguf_lora: bool,
    #[serde(default = "default_true_strata")]
    pub hot_reload_strata_inference: bool,
}

impl Default for StrataTrainingPolicy {
    fn default() -> Self {
        Self {
            strata_offload: default_strata_train_offload_mode(),
            strata_vram_cache_mb: 0,
            strata_ram_cache_mb: 0,
            strata_nvme_cache_dir: String::new(),
            strata_nvme_cache_cap_gb: default_strata_nvme_cap_gb(),
            routed_expert_lora: false,
            auto_export_gguf_lora: true,
            hot_reload_strata_inference: true,
        }
    }
}

/// Live 3-tier Strata training cache hit-rate & NVMe streaming telemetry DTO (accepts snake_case & camelCase).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct StrataTrainingTelemetryDto {
    #[serde(default)]
    pub active: bool,
    #[serde(default, alias = "fit_tier")]
    pub fit_tier: String,
    #[serde(default, alias = "vram_hit_rate")]
    pub vram_hit_rate: f64,
    #[serde(default, alias = "ram_hit_rate")]
    pub ram_hit_rate: f64,
    #[serde(default, alias = "nvme_hit_rate")]
    pub nvme_hit_rate: f64,
    #[serde(default, alias = "nvme_read_mbps")]
    pub nvme_read_mbps: f64,
    #[serde(default, alias = "h2d_overlap_pct")]
    pub h2d_overlap_pct: f64,
    #[serde(default, alias = "vram_cache_used_mb")]
    pub vram_cache_used_mb: f64,
    #[serde(default, alias = "vram_cache_budget_mb")]
    pub vram_cache_budget_mb: f64,
    #[serde(default, alias = "ram_cache_used_mb")]
    pub ram_cache_used_mb: f64,
    #[serde(default, alias = "ram_cache_budget_mb")]
    pub ram_cache_budget_mb: f64,
    #[serde(default, alias = "nvme_cache_used_mb")]
    pub nvme_cache_used_mb: f64,
    #[serde(default, alias = "cache_oom_evictions")]
    pub cache_oom_evictions: u32,
    #[serde(default, alias = "routed_expert_lora")]
    pub routed_expert_lora: bool,
    #[serde(
        default,
        alias = "exported_gguf_lora_path",
        skip_serializing_if = "Option::is_none"
    )]
    pub exported_gguf_lora_path: Option<String>,
}

/// Resolves the fastest local NVMe Strata training cache directory using `envelope::select_coordinator_drive`.
pub fn resolve_fastest_strata_train_cache_dir(
    drives: &[crate::cluster::models::StorageDriveProfile],
    explicit_dir: &str,
    fallback_state_dir: &std::path::Path,
) -> PathBuf {
    let trimmed = explicit_dir.trim();
    if !trimmed.is_empty() {
        return PathBuf::from(trimmed);
    }
    const MIN_STRATA_CACHE_BYTES: u64 = 16 * 1024 * 1024 * 1024;
    let sel = select_coordinator_drive(
        drives,
        MIN_STRATA_CACHE_BYTES,
        &crate::cluster::models::FastestDrivePolicy::Auto,
    );
    if let Some(root) = sel.selected_drive_root {
        let p = PathBuf::from(root);
        return p.join("Oflo").join("strata-train-cache");
    }
    fallback_state_dir.join("strata-train-cache")
}

/// Returns the OS-safe `PYTORCH_CUDA_ALLOC_CONF` string (`expandable_segments:True` is rejected on Windows).
pub fn os_safe_pytorch_cuda_alloc_conf(is_docker_linux: bool) -> &'static str {
    if is_docker_linux || !cfg!(windows) {
        "expandable_segments:True,max_split_size_mb:128"
    } else {
        "max_split_size_mb:128,garbage_collection_threshold:0.8"
    }
}

#[cfg(test)]
mod phase2_strata_training_tests {
    use super::*;
    use crate::cluster::compute_planner::{
        classify_node_training_fit, compute_max_safe_lora_r, ModelArchitectureSpec,
    };
    use crate::cluster::models::{
        ClusterNodeCapability, StorageBusType, StorageDriveProfile, TrainingTier,
    };

    #[test]
    fn strata_training_telemetry_dto_accepts_both_snake_and_camel_case() {
        let snake_json = r#"{
            "active": true,
            "fit_tier": "cluster_strata_1f1b",
            "vram_hit_rate": 0.62,
            "ram_hit_rate": 0.21,
            "nvme_hit_rate": 0.17,
            "nvme_read_mbps": 6120.5,
            "h2d_overlap_pct": 88.4,
            "vram_cache_used_mb": 14200.0,
            "vram_cache_budget_mb": 15000.0,
            "ram_cache_used_mb": 10000.0,
            "ram_cache_budget_mb": 12288.0,
            "nvme_cache_used_mb": 48000.0,
            "cache_oom_evictions": 1,
            "routed_expert_lora": true,
            "exported_gguf_lora_path": "C:\\Oflo\\adapter-lora-f16.gguf"
        }"#;
        let dto: StrataTrainingTelemetryDto = serde_json::from_str(snake_json).unwrap();
        assert!(dto.active);
        assert_eq!(dto.fit_tier, "cluster_strata_1f1b");
        assert!((dto.nvme_read_mbps - 6120.5).abs() < 1e-6);
        assert!(dto.routed_expert_lora);

        let camel_roundtrip = serde_json::to_string(&dto).unwrap();
        assert!(camel_roundtrip.contains("\"vramHitRate\""));
        assert!(camel_roundtrip.contains("\"exportedGgufLoraPath\""));
        let dto2: StrataTrainingTelemetryDto = serde_json::from_str(&camel_roundtrip).unwrap();
        assert_eq!(dto, dto2);
    }

    #[test]
    fn os_safe_allocator_conf_gates_expandable_segments_by_platform() {
        assert!(os_safe_pytorch_cuda_alloc_conf(true).contains("expandable_segments:True"));
        #[cfg(windows)]
        assert!(!os_safe_pytorch_cuda_alloc_conf(false).contains("expandable_segments"));
    }

    #[test]
    fn resolve_fastest_strata_train_cache_dir_picks_gen5_nvme() {
        let drives = vec![
            StorageDriveProfile {
                drive_root: "D:\\".to_string(),
                volume_label: "SATA".to_string(),
                bus_type: StorageBusType::SataSsd,
                seq_read_mbps: 520.0,
                rand4k_iops: 60_000.0,
                total_bytes: 2_000_000_000_000,
                free_bytes: 1_000_000_000_000,
                is_selected_fastest: false,
                provenance: "measured".to_string(),
            },
            StorageDriveProfile {
                drive_root: "E:\\".to_string(),
                volume_label: "Samsung 9100 Pro".to_string(),
                bus_type: StorageBusType::Nvme,
                seq_read_mbps: 13_500.0,
                rand4k_iops: 1_500_000.0,
                total_bytes: 4_000_000_000_000,
                free_bytes: 2_000_000_000_000,
                is_selected_fastest: true,
                provenance: "measured".to_string(),
            },
        ];
        let dir = resolve_fastest_strata_train_cache_dir(&drives, "", std::path::Path::new("C:\\fallback"));
        assert!(dir.to_string_lossy().starts_with("E:\\"));
        assert!(dir.to_string_lossy().contains("strata-train-cache"));
    }

    #[test]
    fn compute_planner_admits_frontier_moe_via_strata_resident_fit() {
        let moe = ModelArchitectureSpec {
            model_tag: "deepseek-v4.1-flash-1214".to_string(),
            model_digest: "sha256:test".to_string(),
            param_count_b: 400.0,
            active_param_count_b: 14.0,
            num_layers: 40,
            hidden_size: 4096,
            intermediate_size: 2048,
            num_experts: 384,
            active_experts: 6,
            vocab_size: 129_280,
            quant_bits: 4.5,
            gguf_size_mb: 230_000,
        };
        let node = ClusterNodeCapability {
            node_id: "server-blackwell".to_string(),
            online: true,
            contribute_hardware: true,
            training_venv_ready: true,
            vram_total_mb: 24_576,
            vram_free_mb: 23_000,
            ram_total_mb: 32_768,
            ram_free_mb: 24_000,
            free_disk_gb: 800.0,
            disk_offload_allowed: true,
            ..Default::default()
        };

        let safe_r = compute_max_safe_lora_r(&node, &moe, 32, 2048);
        assert!(safe_r >= 16, "Frontier MoE should not be crushed to r=4 under Strata, got {safe_r}");
        let fit = classify_node_training_fit(&node, &moe, safe_r, 2048, 8);
        assert_eq!(fit.tier, TrainingTier::CpuOffload);
        assert!(fit.reason.contains("tier2_strata_3tier_moe_offload"), "unexpected reason: {}", fit.reason);
    }
}
