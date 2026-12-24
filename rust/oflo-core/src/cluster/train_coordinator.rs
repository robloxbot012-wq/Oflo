use crate::cluster::compute_planner::{
    plan_training_round_with_options, update_ema_samples_per_sec, update_ema_steps_per_sec,
    DemotionStage, ModelArchitectureSpec, NodeDemotionRecord, NodeThroughputEma,
    PlannedRoundParticipant, RoundPlanOptions, ThroughputMetricKey, TrainingRoundPlan,
    DEFAULT_THROUGHPUT_EMA_ALPHA, SLOW_TIER2_DEMOTION_RATIO,
};
use crate::cluster::lease::{ClusterLeaseRegistry, TopologyChangedEvent};
use crate::cluster::models::{
    ClusterNodeCapability, InferenceRole, ParallelismMode, RoundTrainingRecipe, TrainMethod,
    TrainingTier, WorkUnitSpec, WorkerPhase,
};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;

pub const KEEP_FINALIZED_ROUND_DIRS: usize = 5;
const MAX_ROUNDS_IN_MEMORY: usize = 16;
const MAX_CHECKPOINTS_IN_MEMORY: usize = 32;
const MAX_WORKUNITS_IN_MEMORY: usize = 512;
const ROUND_STATE_FILENAME: &str = "round-state.json";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BeginRoundRequest {
    #[serde(default)]
    pub session_id: String,
    pub round: u32,
    #[serde(default)]
    pub model: Option<ModelArchitectureSpec>,
    #[serde(default)]
    pub base_model_tag: Option<String>,
    #[serde(default)]
    pub base_model_digest: Option<String>,
    #[serde(default)]
    pub dataset_path: Option<String>,
    #[serde(default = "default_lora_r")]
    pub lora_r: u32,
    #[serde(default = "default_lora_alpha")]
    pub lora_alpha: u32,
    #[serde(default)]
    pub target_modules: Vec<String>,
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: u32,
    #[serde(default = "default_target_eff_batch")]
    pub target_effective_batch: u32,
    #[serde(default = "default_sync_steps")]
    pub sync_every_steps: u32,
    #[serde(default)]
    pub total_samples: u64,
    #[serde(default)]
    pub sample_count: Option<u64>,
    #[serde(default)]
    pub coordinator_node_id: Option<String>,
    #[serde(default)]
    pub coordinator_base_url: Option<String>,
    #[serde(default)]
    pub tier3_workunits: Vec<Tier3WorkUnitSpec>,
    // Shared Wire Contract A optional recipe / parallelism fields
    #[serde(default)]
    pub train_method: Option<String>,
    #[serde(default)]
    pub parallelism_mode: Option<String>,
    #[serde(default)]
    pub learning_rate: Option<f64>,
    #[serde(default)]
    pub learning_rate_end: Option<f64>,
    #[serde(default)]
    pub weight_decay: Option<f64>,
    #[serde(default)]
    pub max_grad_norm: Option<f64>,
    #[serde(default)]
    pub train_on_responses_only: Option<bool>,
    #[serde(default)]
    pub packing: Option<bool>,
    #[serde(default)]
    pub grpo_beta: Option<f64>,
    #[serde(default)]
    pub dpo_beta: Option<f64>,
    #[serde(default)]
    pub base_checkpoint_round: Option<u32>,
    #[serde(default)]
    pub base_checkpoint_sha256: Option<String>,
    #[serde(default)]
    pub session_seed: Option<u64>,
    #[serde(default)]
    pub global_step_start: Option<u64>,
    #[serde(default)]
    pub warmup_steps_remaining: Option<u64>,
    #[serde(default)]
    pub require_cluster: Option<bool>,
    #[serde(default)]
    pub master_addr: Option<String>,
    #[serde(default)]
    pub master_port: Option<u16>,
    #[serde(default)]
    pub pipeline_stage0_supported: Option<bool>,
}

fn default_lora_r() -> u32 { 16 }
fn default_lora_alpha() -> u32 { 32 }
fn default_max_seq_len() -> u32 { 2048 }
fn default_target_eff_batch() -> u32 { 8 }
fn default_sync_steps() -> u32 { 20 }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BeginRoundResponse {
    pub ok: bool,
    pub round: u32,
    pub solo_mode: bool,
    pub expected_trainer_node_ids: Vec<String>,
    pub plan: TrainingRoundPlan,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShardAssignmentResponse {
    pub ok: bool,
    pub session_id: String,
    pub round: u32,
    pub participant: PlannedRoundParticipant,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoundDeltaSubmission {
    pub node_id: String,
    pub sample_count: u64,
    #[serde(default)]
    pub actual_trained_samples: Option<u64>,
    #[serde(default)]
    pub steps_completed: Option<u32>,
    #[serde(default)]
    pub observed_samples_per_sec: Option<f64>,
    #[serde(default)]
    pub observed_steps_per_sec: Option<f64>,
    #[serde(default)]
    pub observed_tokens_per_sec: Option<f64>,
    #[serde(default)]
    pub base_checkpoint_sha256: Option<String>,
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub payload_base64: String,
    #[serde(default)]
    pub metrics: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoundDeltaMetadata {
    pub actual_trained_samples: Option<u64>,
    pub steps_completed: Option<u32>,
    pub observed_samples_per_sec: Option<f64>,
    pub observed_steps_per_sec: Option<f64>,
    pub observed_tokens_per_sec: Option<f64>,
    pub base_checkpoint_sha256: Option<String>,
}

impl Default for RoundDeltaMetadata {
    fn default() -> Self {
        Self {
            actual_trained_samples: None,
            steps_completed: None,
            observed_samples_per_sec: None,
            observed_steps_per_sec: None,
            observed_tokens_per_sec: None,
            base_checkpoint_sha256: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoundDeltaResponse {
    pub ok: bool,
    pub round: u32,
    pub node_id: String,
    pub sha256: String,
    pub bytes_stored: usize,
    pub received_count: usize,
    pub updated_ema_steps_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_ema_samples_per_sec: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoundDeltaError {
    BadRequest(String),
    Conflict(String),
}

impl std::fmt::Display for RoundDeltaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RoundDeltaError::BadRequest(s) | RoundDeltaError::Conflict(s) => f.write_str(s),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StoredRoundDeltaMeta {
    pub node_id: String,
    pub sample_count: u64,
    #[serde(default)]
    pub actual_trained_samples: u64,
    #[serde(default)]
    pub steps_completed: u32,
    pub sha256: String,
    pub format: String,
    pub file_path: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BarrierStatusResponse {
    pub ok: bool,
    pub round: u32,
    pub ready: bool,
    pub solo_fallback: bool,
    pub expected_node_ids: Vec<String>,
    pub received_node_ids: Vec<String>,
    pub evicted_node_ids: Vec<String>,
    pub dropped_node_ids: Vec<String>,
    pub pending_node_ids: Vec<String>,
    #[serde(default)]
    pub deltas: Vec<StoredRoundDeltaMeta>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StoredRoundCheckpointMeta {
    pub round: u32,
    pub sha256: String,
    pub byte_length: u64,
    pub contributor_node_ids: Vec<String>,
    pub total_sample_count: u64,
    pub created_utc: DateTime<Utc>,
    #[serde(default)]
    pub file_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier3WorkUnitSpec {
    pub id: String,
    pub task_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_round: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_sha256: Option<String>,
    #[serde(default)]
    pub base_model_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_sec: Option<u64>,
    #[serde(default)]
    pub payload: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier3WorkUnitRecord {
    pub id: String,
    pub round: u32,
    pub task_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_round: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_sha256: Option<String>,
    #[serde(default)]
    pub base_model_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_sec: Option<u64>,
    pub payload: serde_json::Value,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claimed_by_node_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claimed_utc: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_utc: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    pub requeue_count: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkUnitClaimRequest {
    pub node_id: String,
    #[serde(default)]
    pub task_kinds: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkUnitCompleteRequest {
    pub node_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_sha256: Option<String>,
    #[serde(default)]
    pub result: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkUnitEnqueueRequest {
    pub round: u32,
    pub workunits: Vec<Tier3WorkUnitSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkUnitCompleteError {
    BadRequest(String),
    Conflict(String),
}

impl std::fmt::Display for WorkUnitCompleteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkUnitCompleteError::BadRequest(s) | WorkUnitCompleteError::Conflict(s) => {
                f.write_str(s)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DemoteNodeRequest {
    pub node_id: String,
    #[serde(default)]
    pub model_digest: String,
    #[serde(default)]
    pub from_tier: Option<String>,
    pub to_tier: String,
    #[serde(default)]
    pub max_seq_len_cap: Option<u32>,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedDeltaEntry {
    sample_count: u64,
    #[serde(default)]
    actual_trained_samples: u64,
    #[serde(default)]
    steps_completed: u32,
    sha256: String,
    format: String,
    file_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedShardEntry {
    file_path: String,
    sha256: String,
    sample_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedRoundState {
    #[serde(default)]
    session_id: String,
    plan: TrainingRoundPlan,
    expected_trainers: Vec<String>,
    #[serde(default)]
    demoted_nodes: Vec<String>,
    coordinator_node_id: String,
    #[serde(default)]
    base_model_digest: String,
    #[serde(default)]
    expected_base_checkpoint_sha256: Option<String>,
    received_deltas: BTreeMap<String, PersistedDeltaEntry>,
    shard_files: BTreeMap<String, PersistedShardEntry>,
    started_utc: DateTime<Utc>,
    finalized: bool,
}

#[derive(Debug, Clone)]
struct RoundState {
    plan: TrainingRoundPlan,
    expected_trainers: BTreeSet<String>,
    demoted_nodes: BTreeSet<String>,
    coordinator_node_id: String,
    base_model_digest: String,
    expected_base_checkpoint_sha256: Option<String>,
    received_deltas: BTreeMap<String, (u64, u64, u32, String, String, PathBuf)>,
    shard_files: BTreeMap<String, (PathBuf, String, u64)>,
    started_utc: DateTime<Utc>,
    finalized: bool,
}

impl RoundState {
    fn to_persisted(&self) -> PersistedRoundState {
        PersistedRoundState {
            session_id: self.plan.session_id.clone(),
            plan: self.plan.clone(),
            expected_trainers: self.expected_trainers.iter().cloned().collect(),
            demoted_nodes: self.demoted_nodes.iter().cloned().collect(),
            coordinator_node_id: self.coordinator_node_id.clone(),
            base_model_digest: self.base_model_digest.clone(),
            expected_base_checkpoint_sha256: self.expected_base_checkpoint_sha256.clone(),
            received_deltas: self
                .received_deltas
                .iter()
                .map(|(k, (sc, actual, steps, sha, fmt, p))| {
                    (
                        k.clone(),
                        PersistedDeltaEntry {
                            sample_count: *sc,
                            actual_trained_samples: *actual,
                            steps_completed: *steps,
                            sha256: sha.clone(),
                            format: fmt.clone(),
                            file_path: p.to_string_lossy().to_string(),
                        },
                    )
                })
                .collect(),
            shard_files: self
                .shard_files
                .iter()
                .map(|(k, (p, sha, sc))| {
                    (
                        k.clone(),
                        PersistedShardEntry {
                            file_path: p.to_string_lossy().to_string(),
                            sha256: sha.clone(),
                            sample_count: *sc,
                        },
                    )
                })
                .collect(),
            started_utc: self.started_utc,
            finalized: self.finalized,
        }
    }

    fn from_persisted(p: PersistedRoundState) -> Self {
        Self {
            plan: p.plan,
            expected_trainers: p.expected_trainers.into_iter().collect(),
            demoted_nodes: p.demoted_nodes.into_iter().collect(),
            coordinator_node_id: p.coordinator_node_id,
            base_model_digest: p.base_model_digest,
            expected_base_checkpoint_sha256: p.expected_base_checkpoint_sha256,
            received_deltas: p
                .received_deltas
                .into_iter()
                .map(|(k, v)| {
                    (
                        k,
                        (
                            v.sample_count,
                            if v.actual_trained_samples > 0 {
                                v.actual_trained_samples
                            } else {
                                v.sample_count
                            },
                            v.steps_completed,
                            v.sha256,
                            v.format,
                            PathBuf::from(v.file_path),
                        ),
                    )
                })
                .collect(),
            shard_files: p
                .shard_files
                .into_iter()
                .map(|(k, v)| (k, (PathBuf::from(v.file_path), v.sha256, v.sample_count)))
                .collect(),
            started_utc: p.started_utc,
            finalized: p.finalized,
        }
    }
}

fn write_json_atomic(path: &Path, json: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating dir: {e}"))?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, json).map_err(|e| format!("Failed writing {}: {e}", tmp.display()))?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| format!("Failed renaming {}: {e}", path.display()))
}

pub struct TrainRoundCoordinator {
    storage_dir: PathBuf,
    rounds: Mutex<BTreeMap<u32, RoundState>>,
    checkpoints: Mutex<BTreeMap<u32, StoredRoundCheckpointMeta>>,
    ema_steps_per_sec: Mutex<BTreeMap<String, f64>>,
    scoped_ema: Mutex<BTreeMap<ThroughputMetricKey, NodeThroughputEma>>,
    demotions: Mutex<BTreeMap<String, NodeDemotionRecord>>,
    pinned_rollback_rounds: Mutex<BTreeSet<u32>>,
    workunits: Mutex<BTreeMap<String, Tier3WorkUnitRecord>>,
    barrier_notify: Arc<Notify>,
    workunit_notify: Arc<Notify>,
}

impl TrainRoundCoordinator {
    pub fn new(storage_dir: impl Into<PathBuf>) -> Self {
        let coord = Self {
            storage_dir: storage_dir.into(),
            rounds: Mutex::new(BTreeMap::new()),
            checkpoints: Mutex::new(BTreeMap::new()),
            ema_steps_per_sec: Mutex::new(BTreeMap::new()),
            scoped_ema: Mutex::new(BTreeMap::new()),
            demotions: Mutex::new(BTreeMap::new()),
            pinned_rollback_rounds: Mutex::new(BTreeSet::new()),
            workunits: Mutex::new(BTreeMap::new()),
            barrier_notify: Arc::new(Notify::new()),
            workunit_notify: Arc::new(Notify::new()),
        };
        coord.reload_from_disk();
        coord
    }

    fn round_state_path(&self, round: u32) -> PathBuf {
        self.storage_dir
            .join(format!("round-{round}"))
            .join(ROUND_STATE_FILENAME)
    }

    fn persist_round_state(&self, round: u32, st: &RoundState) {
        if let Ok(json) = serde_json::to_string_pretty(&st.to_persisted()) {
            let _ = write_json_atomic(&self.round_state_path(round), &json);
        }
    }

    fn load_round_state_from_disk(&self, round: u32) -> Option<RoundState> {
        let path = self.round_state_path(round);
        let raw = fs::read_to_string(&path).ok()?;
        let persisted = serde_json::from_str::<PersistedRoundState>(&raw).ok()?;
        Some(RoundState::from_persisted(persisted))
    }

    /// Ensures `round` is loaded in RAM (lazily recovering `round-state.json` after restart).
    fn ensure_round_loaded(&self, round: u32) {
        {
            let rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            if rounds.contains_key(&round) {
                return;
            }
        }
        if let Some(recovered) = self.load_round_state_from_disk(round) {
            let mut rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            rounds.entry(round).or_insert(recovered);
            self.bound_rounds_locked(&mut rounds);
        }
    }

    fn reload_from_disk(&self) {
        let Ok(entries) = fs::read_dir(&self.storage_dir) else {
            return;
        };
        let mut recovered_rounds = Vec::new();
        let mut recovered_ckpts = Vec::new();
        for entry in entries.flatten() {
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(num_str) = name.strip_prefix("round-") else {
                continue;
            };
            let Ok(round_num) = num_str.parse::<u32>() else {
                continue;
            };
            let state_path = dir.join(ROUND_STATE_FILENAME);
            if state_path.is_file() {
                if let Some(rs) = self.load_round_state_from_disk(round_num) {
                    if !rs.finalized {
                        recovered_rounds.push((round_num, rs));
                    }
                }
            }
            let cp_meta_path = dir.join(format!("merged-round-{round_num}.meta.json"));
            let cp_bin_path = dir.join(format!("merged-round-{round_num}.bin"));
            if cp_meta_path.is_file() && cp_bin_path.is_file() {
                if let Ok(raw) = fs::read_to_string(&cp_meta_path) {
                    if let Ok(mut meta) = serde_json::from_str::<StoredRoundCheckpointMeta>(&raw) {
                        meta.file_path = cp_bin_path;
                        recovered_ckpts.push((round_num, meta));
                    }
                }
            }
        }
        if !recovered_rounds.is_empty() {
            let mut rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            for (r, rs) in recovered_rounds {
                rounds.insert(r, rs);
            }
            self.bound_rounds_locked(&mut rounds);
        }
        if !recovered_ckpts.is_empty() {
            let mut ckpts = self.checkpoints.lock().unwrap_or_else(|e| e.into_inner());
            for (r, meta) in recovered_ckpts {
                ckpts.insert(r, meta);
            }
            self.bound_checkpoints_locked(&mut ckpts);
        }
    }

    fn bound_rounds_locked(&self, rounds: &mut BTreeMap<u32, RoundState>) {
        while rounds.len() > MAX_ROUNDS_IN_MEMORY {
            let drop_key = rounds
                .iter()
                .find(|(_, r)| r.finalized)
                .map(|(&k, _)| k)
                .or_else(|| rounds.keys().next().copied());
            if let Some(k) = drop_key {
                rounds.remove(&k);
            } else {
                break;
            }
        }
    }

    fn bound_checkpoints_locked(&self, ckpts: &mut BTreeMap<u32, StoredRoundCheckpointMeta>) {
        let pinned = self
            .pinned_rollback_rounds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        while ckpts.len() > MAX_CHECKPOINTS_IN_MEMORY {
            let drop_key = ckpts
                .keys()
                .copied()
                .find(|k| *k != 0 && !pinned.contains(k));
            if let Some(k) = drop_key {
                ckpts.remove(&k);
            } else {
                break;
            }
        }
    }

    fn bound_workunits_locked(wu: &mut BTreeMap<String, Tier3WorkUnitRecord>) {
        while wu.len() > MAX_WORKUNITS_IN_MEMORY {
            let drop_key = wu
                .iter()
                .find(|(_, r)| r.status == "completed" || r.status == "fallback_local")
                .map(|(k, _)| k.clone())
                .or_else(|| wu.keys().next().cloned());
            if let Some(k) = drop_key {
                wu.remove(&k);
            } else {
                break;
            }
        }
    }

    pub fn pin_rollback_round(&self, round: u32) {
        self.pinned_rollback_rounds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(round);
    }

    /// Rolling disk GC: deletes finalized `storage_dir/round-{r}` directories beyond the last
    /// `keep_last` finalized rounds, strictly preserving Round 0, active unfinalized rounds, and
    /// any pinned rollback anchor checkpoints.
    pub fn gc_old_round_dirs(&self, keep_last: usize) -> Vec<u32> {
        let mut removed = Vec::new();
        let active_rounds: BTreeSet<u32> = self
            .rounds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(_, r)| !r.finalized)
            .map(|(&k, _)| k)
            .collect();
        let pinned = self
            .pinned_rollback_rounds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        let Ok(entries) = fs::read_dir(&self.storage_dir) else {
            return removed;
        };
        let mut finalized_dirs: Vec<(u32, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(num_str) = name.strip_prefix("round-") else {
                continue;
            };
            let Ok(round_num) = num_str.parse::<u32>() else {
                continue;
            };
            if round_num == 0 || active_rounds.contains(&round_num) || pinned.contains(&round_num) {
                continue;
            }
            let state_path = dir.join(ROUND_STATE_FILENAME);
            let is_finalized = if state_path.is_file() {
                fs::read_to_string(&state_path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<PersistedRoundState>(&s).ok())
                    .map(|p| p.finalized)
                    .unwrap_or(true)
            } else {
                true
            };
            if is_finalized {
                finalized_dirs.push((round_num, dir));
            }
        }
        finalized_dirs.sort_by_key(|(r, _)| *r);
        if finalized_dirs.len() > keep_last {
            let delete_count = finalized_dirs.len() - keep_last;
            for (r, dir) in finalized_dirs.into_iter().take(delete_count) {
                if fs::remove_dir_all(&dir).is_ok() {
                    removed.push(r);
                    self.rounds
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&r);
                    self.checkpoints
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&r);
                }
            }
        }
        removed
    }

    pub fn notify_topology_change(&self) {
        self.barrier_notify.notify_waiters();
    }

    pub fn has_active_round(&self) -> bool {
        self.has_active_round_at(Utc::now())
    }

    pub fn has_active_round_at(&self, now: DateTime<Utc>) -> bool {
        let cutoff = now - ChronoDuration::minutes(30);
        let rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
        rounds
            .values()
            .any(|r| !r.finalized && r.started_utc >= cutoff)
    }

    pub fn active_session_id(&self) -> Option<String> {
        let rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
        rounds
            .values()
            .rev()
            .find(|r| !r.finalized)
            .map(|r| r.plan.session_id.clone())
    }

    /// Session-ID-scoped clear: refuses to wipe a different active in-flight session.
    /// Returns `true` if cleared, `false` if skipped due to `expected_session_id` mismatch.
    pub fn clear_active_session_scoped(&self, expected_session_id: Option<&str>) -> bool {
        let expected = expected_session_id
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let cleared = {
            let mut rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(exp_sid) = expected {
                let has_different_active = rounds
                    .values()
                    .any(|r| !r.finalized && r.plan.session_id != exp_sid);
                if has_different_active {
                    return false;
                }
                let mut touched = false;
                let to_remove: Vec<u32> = rounds
                    .iter()
                    .filter(|(_, r)| r.plan.session_id == exp_sid)
                    .map(|(&k, _)| k)
                    .collect();
                for k in to_remove {
                    if let Some(mut r) = rounds.remove(&k) {
                        r.finalized = true;
                        self.persist_round_state(k, &r);
                        touched = true;
                    }
                }
                touched
            } else {
                for (&k, r) in rounds.iter_mut() {
                    r.finalized = true;
                    self.persist_round_state(k, r);
                }
                rounds.clear();
                true
            }
        };
        if cleared || expected.is_none() {
            if let Some(exp_sid) = expected {
                // Only drop work units belonging to rounds that were just cleared
                let active_rounds: BTreeSet<u32> = self
                    .rounds
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .keys()
                    .copied()
                    .collect();
                let mut wu = self.workunits.lock().unwrap_or_else(|e| e.into_inner());
                let _ = exp_sid;
                wu.retain(|_, u| active_rounds.contains(&u.round));
            } else {
                self.workunits
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
            }
            self.barrier_notify.notify_waiters();
            self.workunit_notify.notify_waiters();
        }
        cleared
    }

    pub fn clear_active_session(&self) {
        let _ = self.clear_active_session_scoped(None);
    }

    pub fn ema_snapshot(&self) -> BTreeMap<String, f64> {
        self.ema_steps_per_sec
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn scoped_ema_snapshot(&self) -> BTreeMap<ThroughputMetricKey, NodeThroughputEma> {
        self.scoped_ema
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn demotions_snapshot(&self) -> BTreeMap<String, NodeDemotionRecord> {
        self.demotions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Records a model-scoped node demotion, immediately evicts the node from the active round
    /// barrier (persisting `round-state.json`), and wakes `barrier_notify`.
    pub fn record_demotion(
        &self,
        round: u32,
        req: DemoteNodeRequest,
    ) -> NodeDemotionRecord {
        self.ensure_round_loaded(round);
        let stage = match req.to_tier.trim().to_ascii_lowercase().as_str() {
            "reduced_seq_len" | "reducedseqlen" => DemotionStage::ReducedSeqLen,
            "aggressive_offload" | "aggressiveoffload" => DemotionStage::AggressiveOffload,
            "eval_offload" | "evaloffload" | "tier3" => DemotionStage::EvalOffload,
            "normal" => DemotionStage::Normal,
            _ => DemotionStage::EvalOffload,
        };
        let model_digest = if !req.model_digest.trim().is_empty() {
            req.model_digest.trim().to_string()
        } else {
            self.rounds
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&round)
                .map(|r| r.base_model_digest.clone())
                .unwrap_or_default()
        };
        let rec = NodeDemotionRecord {
            node_id: req.node_id.clone(),
            model_digest,
            stage,
            max_seq_len_cap: req.max_seq_len_cap,
            consecutive_slow_rounds: 0,
            reason: req.reason,
            last_round: round,
        };
        self.demotions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(req.node_id.clone(), rec.clone());
        {
            let mut rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(st) = rounds.get_mut(&round) {
                st.demoted_nodes.insert(req.node_id.clone());
                self.persist_round_state(round, st);
            }
        }
        self.barrier_notify.notify_waiters();
        rec
    }

    pub fn begin_round(
        &self,
        req: BeginRoundRequest,
        local_coordinator_cap: ClusterNodeCapability,
        registry: &ClusterLeaseRegistry,
        now: DateTime<Utc>,
    ) -> BeginRoundResponse {
        let session_id = if req.session_id.trim().is_empty() {
            format!("session-r{}", req.round)
        } else {
            req.session_id.clone()
        };
        let model_spec = req.model.clone().unwrap_or_else(|| {
            ModelArchitectureSpec::infer_from_tag_and_bytes(
                req.base_model_tag.as_deref().unwrap_or(""),
                req.base_model_digest.as_deref().unwrap_or(""),
                0,
            )
        });
        let base_model_digest = model_spec.model_digest.clone();

        // Auto-reset demotion records whenever the base model digest changes.
        if !base_model_digest.trim().is_empty() {
            let mut dem = self.demotions.lock().unwrap_or_else(|e| e.into_inner());
            dem.retain(|_, rec| rec.model_digest.is_empty() || rec.model_digest == base_model_digest);
        }

        let dataset_lines: Vec<String> = req
            .dataset_path
            .as_deref()
            .filter(|p| !p.trim().is_empty())
            .and_then(|p| fs::read_to_string(p).ok())
            .map(|raw| {
                raw.lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        let req_samples = if req.total_samples > 0 {
            req.total_samples
        } else {
            req.sample_count.unwrap_or(0)
        };
        let effective_total_samples = if req_samples > 0 {
            req_samples
        } else if !dataset_lines.is_empty() {
            dataset_lines.len() as u64
        } else {
            160
        };
        let coord_id = req
            .coordinator_node_id
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| local_coordinator_cap.node_id.clone());
        let coord_url = req
            .coordinator_base_url
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:11438".to_string());
        let mut participants_caps = vec![local_coordinator_cap.clone()];
        let mut warm_training_nodes: BTreeSet<String> = BTreeSet::new();
        // `continuous_trainer.py` invokes `begin_round` after loading the model into ServerPC VRAM.
        warm_training_nodes.insert(coord_id.clone());
        warm_training_nodes.insert(local_coordinator_cap.node_id.clone());
        let prev_round_trainers: BTreeSet<String> = {
            let rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            rounds
                .iter()
                .rev()
                .find(|(r, rs)| {
                    **r <= req.round
                        && (rs.base_model_digest.is_empty()
                            || base_model_digest.is_empty()
                            || rs.base_model_digest == base_model_digest)
                })
                .map(|(_, rs)| {
                    rs.plan
                        .participants
                        .iter()
                        .filter(|p| {
                            matches!(p.fit.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload)
                        })
                        .map(|p| p.node_id.clone())
                        .collect()
                })
                .unwrap_or_default()
        };
        for lease in registry.active_leases(now) {
            if lease.node_id != coord_id {
                let holds_matching_train_unit = matches!(
                    &lease.assigned_work_unit,
                    WorkUnitSpec::TrainShard { base_model_digest: d, .. }
                        | WorkUnitSpec::TrainPipelineStage { base_model_digest: d, .. }
                    if d.is_empty() || base_model_digest.is_empty() || d == &base_model_digest
                );
                let warm_from_prev_round = matches!(
                    lease.capability.worker_phase,
                    WorkerPhase::Training
                        | WorkerPhase::PullingShard
                        | WorkerPhase::UploadingDelta
                        | WorkerPhase::Ready
                        | WorkerPhase::Probing
                ) && prev_round_trainers.contains(&lease.node_id);
                if holds_matching_train_unit || warm_from_prev_round {
                    warm_training_nodes.insert(lease.node_id.clone());
                }
                participants_caps.push(lease.capability);
            }
        }
        let ema = self.ema_snapshot();
        let scoped_ema = self.scoped_ema_snapshot();
        let demotions = self.demotions_snapshot();
        let recipe = RoundTrainingRecipe {
            train_method: req
                .train_method
                .as_deref()
                .map(TrainMethod::parse_loose)
                .unwrap_or(TrainMethod::Sft),
            learning_rate: req.learning_rate,
            learning_rate_end: req.learning_rate_end,
            weight_decay: req.weight_decay,
            max_grad_norm: req.max_grad_norm,
            train_on_responses_only: req.train_on_responses_only,
            packing: req.packing,
            grpo_beta: req.grpo_beta,
            dpo_beta: req.dpo_beta,
            session_seed: req.session_seed,
            global_step_start: req.global_step_start,
            warmup_steps_remaining: req.warmup_steps_remaining,
            require_cluster: req.require_cluster.unwrap_or(false),
        };
        let parallelism_mode = req
            .parallelism_mode
            .as_deref()
            .map(ParallelismMode::parse_loose)
            .unwrap_or(ParallelismMode::Auto);
        let opts = RoundPlanOptions {
            parallelism_mode,
            recipe: Some(recipe),
            base_checkpoint_round: req.base_checkpoint_round,
            base_checkpoint_sha256: req.base_checkpoint_sha256.clone(),
            master_addr: req.master_addr.clone(),
            master_port: req.master_port,
            scoped_ema,
            demotions,
            warm_training_nodes,
            pipeline_stage0_supported: req.pipeline_stage0_supported.unwrap_or(false),
        };
        let plan = plan_training_round_with_options(
            &session_id,
            req.round,
            &coord_url,
            &participants_caps,
            &model_spec,
            req.lora_r,
            req.lora_alpha,
            req.target_modules.clone(),
            req.max_seq_len,
            req.target_effective_batch,
            req.sync_every_steps,
            effective_total_samples,
            &ema,
            &opts,
        );
        let mut expected_trainers = BTreeSet::new();
        let mut shard_files: BTreeMap<String, (PathBuf, String, u64)> = BTreeMap::new();
        let round_dir = self.storage_dir.join(format!("round-{}", req.round));
        let mut cursor: usize = 0;
        let is_pipeline = !plan.pipeline_stages.is_empty();
        let trainer_count = plan
            .participants
            .iter()
            .filter(|p| {
                if is_pipeline {
                    plan.pipeline_stages.iter().any(|s| s.node_id == p.node_id)
                } else {
                    matches!(p.fit.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload)
                }
            })
            .count();
        let mut trainer_seen: usize = 0;
        for p in &plan.participants {
            let is_trainer = if is_pipeline {
                plan.pipeline_stages.iter().any(|s| s.node_id == p.node_id)
            } else {
                matches!(p.fit.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload)
            };
            if is_trainer {
                if !is_pipeline || p.sample_count > 0 {
                    expected_trainers.insert(p.node_id.clone());
                }
                trainer_seen += 1;
                if !dataset_lines.is_empty() && (!is_pipeline || p.sample_count > 0) {
                    let take_n = if is_pipeline || trainer_seen == trainer_count {
                        dataset_lines.len().saturating_sub(cursor)
                    } else {
                        (p.sample_count as usize).min(dataset_lines.len().saturating_sub(cursor))
                    };
                    let slice = if take_n > 0 {
                        &dataset_lines[cursor..cursor + take_n]
                    } else {
                        &dataset_lines[..dataset_lines.len().min(2)]
                    };
                    cursor = (cursor + take_n).min(dataset_lines.len());
                    if fs::create_dir_all(&round_dir).is_ok() {
                        let safe_id: String = p
                            .node_id
                            .chars()
                            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                            .collect();
                        let shard_path = round_dir.join(format!("shard-{safe_id}.jsonl"));
                        let payload = format!("{}\n", slice.join("\n"));
                        if fs::write(&shard_path, payload.as_bytes()).is_ok() {
                            let sha = hex::encode(Sha256::digest(payload.as_bytes()));
                            shard_files.insert(p.node_id.clone(), (shard_path, sha, slice.len() as u64));
                        }
                    }
                }
            }
            if p.node_id != coord_id {
                let work_id = format!("{session_id}-r{}-{}", req.round, p.node_id);
                let _ = registry.assign_work_unit(
                    &p.node_id,
                    p.fit.tier,
                    InferenceRole::Offline,
                    Some(work_id),
                    p.work_unit.clone(),
                );
            }
        }
        if !req.tier3_workunits.is_empty() {
            self.enqueue_workunits(req.round, req.tier3_workunits);
        }
        let expected_vec: Vec<String> = expected_trainers.iter().cloned().collect();
        let round_state = RoundState {
            plan: plan.clone(),
            expected_trainers,
            demoted_nodes: BTreeSet::new(),
            coordinator_node_id: coord_id,
            base_model_digest,
            expected_base_checkpoint_sha256: req
                .base_checkpoint_sha256
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty()),
            received_deltas: BTreeMap::new(),
            shard_files,
            started_utc: now,
            finalized: false,
        };
        self.persist_round_state(req.round, &round_state);
        {
            let mut rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            rounds.insert(req.round, round_state);
            self.bound_rounds_locked(&mut rounds);
        }
        self.barrier_notify.notify_waiters();
        BeginRoundResponse {
            ok: true,
            round: req.round,
            solo_mode: plan.solo_mode,
            expected_trainer_node_ids: expected_vec,
            plan,
        }
    }

    pub fn get_shard(&self, round: u32, node_id: &str) -> Option<ShardAssignmentResponse> {
        self.ensure_round_loaded(round);
        let rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
        let st = rounds.get(&round)?;
        let participant = st.plan.participants.iter().find(|p| p.node_id == node_id)?.clone();
        Some(ShardAssignmentResponse {
            ok: true,
            session_id: st.plan.session_id.clone(),
            round,
            participant,
        })
    }

    pub fn get_shard_file(&self, round: u32, node_id: &str) -> Option<(PathBuf, String, u64)> {
        self.ensure_round_loaded(round);
        let rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
        let st = rounds.get(&round)?;
        st.shard_files.get(node_id).cloned()
    }

    pub fn submit_delta(
        &self,
        round: u32,
        node_id: &str,
        sample_count: u64,
        observed_steps_per_sec: Option<f64>,
        expected_sha256: Option<&str>,
        payload_bytes: &[u8],
    ) -> Result<RoundDeltaResponse, String> {
        self.submit_delta_with_format(
            round,
            node_id,
            sample_count,
            observed_steps_per_sec,
            expected_sha256,
            "safetensors",
            payload_bytes,
        )
    }

    pub fn submit_delta_with_format(
        &self,
        round: u32,
        node_id: &str,
        sample_count: u64,
        observed_steps_per_sec: Option<f64>,
        expected_sha256: Option<&str>,
        format: &str,
        payload_bytes: &[u8],
    ) -> Result<RoundDeltaResponse, String> {
        let meta = RoundDeltaMetadata {
            observed_steps_per_sec,
            ..RoundDeltaMetadata::default()
        };
        self.submit_delta_checked(
            round,
            node_id,
            sample_count,
            expected_sha256,
            format,
            payload_bytes,
            &meta,
        )
        .map_err(|e| e.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_delta_checked(
        &self,
        round: u32,
        node_id: &str,
        sample_count: u64,
        expected_sha256: Option<&str>,
        format: &str,
        payload_bytes: &[u8],
        meta: &RoundDeltaMetadata,
    ) -> Result<RoundDeltaResponse, RoundDeltaError> {
        self.ensure_round_loaded(round);
        let actual_sha = hex::encode(Sha256::digest(payload_bytes));
        if let Some(exp) = expected_sha256.filter(|s| !s.trim().is_empty()) {
            if !actual_sha.eq_ignore_ascii_case(exp.trim()) {
                return Err(RoundDeltaError::BadRequest(format!(
                    "Delta SHA-256 mismatch for '{node_id}' round {round}"
                )));
            }
        }

        // Verify expected base checkpoint SHA-256 before writing (returns 409 Conflict on mismatch).
        let (model_digest, node_tier) = {
            let rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            let st = rounds
                .get(&round)
                .ok_or_else(|| RoundDeltaError::BadRequest(format!("Round {round} not initialized")))?;
            if let Some(ref expected_ckpt_sha) = st.expected_base_checkpoint_sha256 {
                if let Some(ref provided_ckpt_sha) = meta
                    .base_checkpoint_sha256
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    if !provided_ckpt_sha.eq_ignore_ascii_case(expected_ckpt_sha) {
                        return Err(RoundDeltaError::Conflict(format!(
                            "base_checkpoint_sha256 mismatch for '{node_id}' round {round}: expected {expected_ckpt_sha}, got {provided_ckpt_sha}"
                        )));
                    }
                }
            }
            let tier = st
                .plan
                .participants
                .iter()
                .find(|p| p.node_id == node_id)
                .map(|p| p.fit.tier)
                .unwrap_or(TrainingTier::FullGpu);
            (st.base_model_digest.clone(), tier)
        };

        let round_dir = self.storage_dir.join(format!("round-{round}"));
        fs::create_dir_all(&round_dir)
            .map_err(|e| RoundDeltaError::BadRequest(format!("Failed creating delta dir: {e}")))?;
        let safe_id: String = node_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let file_path = round_dir.join(format!("delta-{safe_id}.bin"));
        let tmp_path = round_dir.join(format!("delta-{safe_id}.bin.tmp"));
        fs::write(&tmp_path, payload_bytes)
            .map_err(|e| RoundDeltaError::BadRequest(format!("Failed writing delta: {e}")))?;
        if file_path.exists() {
            let _ = fs::remove_file(&file_path);
        }
        fs::rename(&tmp_path, &file_path)
            .map_err(|e| RoundDeltaError::BadRequest(format!("Failed committing delta: {e}")))?;

        let updated_ema_steps = meta.observed_steps_per_sec.map(|obs| {
            let mut ema = self
                .ema_steps_per_sec
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let next = update_ema_steps_per_sec(
                ema.get(node_id).copied(),
                obs,
                DEFAULT_THROUGHPUT_EMA_ALPHA,
            );
            ema.insert(node_id.to_string(), next);
            next
        });
        let updated_ema_samples = meta.observed_samples_per_sec.map(|obs| {
            let key = ThroughputMetricKey::new(node_id, &model_digest, node_tier);
            let mut sema = self.scoped_ema.lock().unwrap_or_else(|e| e.into_inner());
            let prev = sema.get(&key).cloned();
            let next_sps = update_ema_samples_per_sec(
                prev.as_ref().map(|e| e.ema_samples_per_sec),
                obs,
                DEFAULT_THROUGHPUT_EMA_ALPHA,
            );
            let next_steps = meta
                .observed_steps_per_sec
                .map(|s| update_ema_steps_per_sec(prev.as_ref().map(|e| e.ema_steps_per_sec), s, DEFAULT_THROUGHPUT_EMA_ALPHA))
                .unwrap_or_else(|| prev.as_ref().map(|e| e.ema_steps_per_sec).unwrap_or(0.0));
            let next_tps = meta
                .observed_tokens_per_sec
                .unwrap_or_else(|| prev.as_ref().map(|e| e.ema_tokens_per_sec).unwrap_or(0.0));
            let actual = meta.actual_trained_samples.unwrap_or(sample_count);
            sema.insert(
                key,
                NodeThroughputEma {
                    ema_samples_per_sec: next_sps,
                    ema_steps_per_sec: next_steps,
                    ema_tokens_per_sec: next_tps,
                    sample_count: prev.as_ref().map(|e| e.sample_count).unwrap_or(0).saturating_add(actual),
                    last_round: round,
                },
            );
            next_sps
        });

        let norm_fmt = if format.trim().is_empty() {
            "safetensors".to_string()
        } else {
            format.trim().to_ascii_lowercase()
        };
        let actual_samples = meta.actual_trained_samples.unwrap_or(sample_count);
        let steps_done = meta.steps_completed.unwrap_or(0);

        let received_count = {
            let mut rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            let st = rounds
                .get_mut(&round)
                .ok_or_else(|| RoundDeltaError::BadRequest(format!("Round {round} not initialized")))?;
            st.received_deltas.insert(
                node_id.to_string(),
                (
                    sample_count,
                    actual_samples,
                    steps_done,
                    actual_sha.clone(),
                    norm_fmt,
                    file_path,
                ),
            );
            self.persist_round_state(round, st);
            st.received_deltas.len()
        };

        // Check slow Tier-2 (<0.12x fastest over 2 consecutive rounds) auto-demotion rule.
        if node_tier == TrainingTier::CpuOffload {
            if let Some(obs_sps) = updated_ema_samples {
                let fastest = {
                    let sema = self.scoped_ema.lock().unwrap_or_else(|e| e.into_inner());
                    sema.iter()
                        .filter(|(k, _)| k.model_digest == model_digest)
                        .map(|(_, v)| v.ema_samples_per_sec)
                        .fold(0.0f64, f64::max)
                };
                if fastest > 0.0 && obs_sps < fastest * SLOW_TIER2_DEMOTION_RATIO {
                    let mut dem = self.demotions.lock().unwrap_or_else(|e| e.into_inner());
                    let entry = dem.entry(node_id.to_string()).or_insert(NodeDemotionRecord {
                        node_id: node_id.to_string(),
                        model_digest: model_digest.clone(),
                        stage: DemotionStage::Normal,
                        max_seq_len_cap: None,
                        consecutive_slow_rounds: 0,
                        reason: String::new(),
                        last_round: round,
                    });
                    entry.consecutive_slow_rounds = entry.consecutive_slow_rounds.saturating_add(1);
                    entry.last_round = round;
                    if entry.consecutive_slow_rounds >= 2 {
                        entry.stage = entry.stage.next_stage();
                        entry.reason = format!(
                            "slow_tier2_under_12pct ({obs_sps:.4} vs fastest {fastest:.4} samples/s)"
                        );
                        entry.consecutive_slow_rounds = 0;
                    }
                }
            }
        }

        self.barrier_notify.notify_waiters();
        Ok(RoundDeltaResponse {
            ok: true,
            round,
            node_id: node_id.to_string(),
            sha256: actual_sha,
            bytes_stored: payload_bytes.len(),
            received_count,
            updated_ema_steps_per_sec: updated_ema_steps,
            updated_ema_samples_per_sec: updated_ema_samples,
        })
    }

    pub fn evaluate_barrier(
        &self,
        round: u32,
        registry: &ClusterLeaseRegistry,
        now: DateTime<Utc>,
    ) -> Option<BarrierStatusResponse> {
        self.ensure_round_loaded(round);
        let rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
        let st = rounds.get(&round)?;
        let expected: Vec<String> = st.expected_trainers.iter().cloned().collect();
        let received: Vec<String> = st.received_deltas.keys().cloned().collect();
        let mut evicted = Vec::new();
        let mut pending = Vec::new();
        for nid in &st.expected_trainers {
            if st.received_deltas.contains_key(nid) {
                continue;
            }
            if st.demoted_nodes.contains(nid) {
                evicted.push(nid.clone());
                continue;
            }
            if nid == &st.coordinator_node_id || registry.is_node_active(nid, now) {
                pending.push(nid.clone());
            } else {
                evicted.push(nid.clone());
            }
        }
        let deltas: Vec<StoredRoundDeltaMeta> = st
            .received_deltas
            .iter()
            .map(|(nid, (sc, actual, steps, sha, fmt, fp))| StoredRoundDeltaMeta {
                node_id: nid.clone(),
                sample_count: *sc,
                actual_trained_samples: *actual,
                steps_completed: *steps,
                sha256: sha.clone(),
                format: fmt.clone(),
                file_path: fp.to_string_lossy().to_string(),
            })
            .collect();
        let ready = pending.is_empty();
        let solo_fallback = !evicted.is_empty()
            && st
                .expected_trainers
                .iter()
                .filter(|n| !evicted.contains(n))
                .count()
                <= 1;
        Some(BarrierStatusResponse {
            ok: true,
            round,
            ready,
            solo_fallback,
            expected_node_ids: expected,
            received_node_ids: received,
            dropped_node_ids: evicted.clone(),
            evicted_node_ids: evicted,
            pending_node_ids: pending,
            deltas,
        })
    }

    pub async fn wait_barrier(
        &self,
        round: u32,
        wait_sec: u64,
        registry: &ClusterLeaseRegistry,
    ) -> Option<BarrierStatusResponse> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(wait_sec.clamp(0, 30));
        let mut topo_rx = registry.subscribe();
        loop {
            let status = self.evaluate_barrier(round, registry, Utc::now())?;
            if status.ready || tokio::time::Instant::now() >= deadline {
                return Some(status);
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            let notified = self.barrier_notify.notified();
            tokio::select! {
                _ = notified => {}
                ev = topo_rx.recv() => {
                    let _ = matches!(ev, Ok(TopologyChangedEvent::NodeExpired { .. } | TopologyChangedEvent::NodeOptedOut { .. } | TopologyChangedEvent::NodeDraining { .. }));
                }
                _ = tokio::time::sleep(remaining.min(Duration::from_millis(250))) => {}
            }
        }
    }

    /// Stores (or overwrites on rollback / Round-0 anchor) the merged checkpoint for `round`.
    pub fn store_checkpoint(
        &self,
        round: u32,
        contributor_node_ids: Vec<String>,
        total_sample_count: u64,
        bytes: &[u8],
    ) -> Result<StoredRoundCheckpointMeta, String> {
        let round_dir = self.storage_dir.join(format!("round-{round}"));
        fs::create_dir_all(&round_dir).map_err(|e| format!("Failed creating checkpoint dir: {e}"))?;
        let cp_path = round_dir.join(format!("merged-round-{round}.bin"));
        let tmp_path = round_dir.join(format!("merged-round-{round}.bin.tmp"));
        fs::write(&tmp_path, bytes).map_err(|e| format!("Failed writing checkpoint: {e}"))?;
        if cp_path.exists() {
            let _ = fs::remove_file(&cp_path);
        }
        fs::rename(&tmp_path, &cp_path).map_err(|e| format!("Failed committing checkpoint: {e}"))?;
        let meta = StoredRoundCheckpointMeta {
            round,
            sha256: hex::encode(Sha256::digest(bytes)),
            byte_length: bytes.len() as u64,
            contributor_node_ids,
            total_sample_count,
            created_utc: Utc::now(),
            file_path: cp_path,
        };
        if let Ok(meta_json) = serde_json::to_string_pretty(&meta) {
            let _ = write_json_atomic(
                &round_dir.join(format!("merged-round-{round}.meta.json")),
                &meta_json,
            );
        }
        {
            let mut ckpts = self.checkpoints.lock().unwrap_or_else(|e| e.into_inner());
            ckpts.insert(round, meta.clone());
            self.bound_checkpoints_locked(&mut ckpts);
        }
        if round > 0 {
            let mut rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(st) = rounds.get_mut(&round) {
                st.finalized = true;
                self.persist_round_state(round, st);
            }
        }
        let _ = self.gc_old_round_dirs(KEEP_FINALIZED_ROUND_DIRS);
        Ok(meta)
    }

    pub fn get_checkpoint(&self, round: u32) -> Option<StoredRoundCheckpointMeta> {
        {
            if let Some(meta) = self
                .checkpoints
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&round)
                .cloned()
            {
                return Some(meta);
            }
        }
        // Lazy disk recovery for checkpoint metadata.
        let round_dir = self.storage_dir.join(format!("round-{round}"));
        let cp_bin_path = round_dir.join(format!("merged-round-{round}.bin"));
        if !cp_bin_path.is_file() {
            return None;
        }
        let meta_path = round_dir.join(format!("merged-round-{round}.meta.json"));
        let meta = if let Ok(raw) = fs::read_to_string(&meta_path) {
            serde_json::from_str::<StoredRoundCheckpointMeta>(&raw)
                .ok()
                .map(|mut m| {
                    m.file_path = cp_bin_path.clone();
                    m
                })
        } else {
            None
        }
        .or_else(|| {
            let bytes = fs::read(&cp_bin_path).ok()?;
            Some(StoredRoundCheckpointMeta {
                round,
                sha256: hex::encode(Sha256::digest(&bytes)),
                byte_length: bytes.len() as u64,
                contributor_node_ids: Vec::new(),
                total_sample_count: 0,
                created_utc: Utc::now(),
                file_path: cp_bin_path,
            })
        })?;
        self.checkpoints
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(round, meta.clone());
        Some(meta)
    }

    pub fn list_delta_paths(&self, round: u32) -> Vec<(String, u64, PathBuf)> {
        self.ensure_round_loaded(round);
        self.rounds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&round)
            .map(|r| {
                r.received_deltas
                    .iter()
                    .map(|(nid, (cnt, _, _, _, _, p))| (nid.clone(), *cnt, p.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn enqueue_workunits(&self, round: u32, specs: Vec<Tier3WorkUnitSpec>) {
        {
            let mut wu = self.workunits.lock().unwrap_or_else(|e| e.into_inner());
            for spec in specs {
                wu.insert(
                    spec.id.clone(),
                    Tier3WorkUnitRecord {
                        id: spec.id,
                        round,
                        task_kind: spec.task_kind,
                        checkpoint_round: spec.checkpoint_round,
                        checkpoint_sha256: spec.checkpoint_sha256,
                        base_model_digest: spec.base_model_digest,
                        timeout_sec: spec.timeout_sec,
                        payload: spec.payload,
                        status: "queued".to_string(),
                        claimed_by_node_id: None,
                        claimed_utc: None,
                        completed_utc: None,
                        result: None,
                        requeue_count: 0,
                    },
                );
            }
            Self::bound_workunits_locked(&mut wu);
        }
        self.workunit_notify.notify_waiters();
    }

    pub fn list_round_workunits(&self, round: u32) -> Vec<Tier3WorkUnitRecord> {
        self.workunits
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|u| u.round == round)
            .cloned()
            .collect()
    }

    pub async fn wait_round_workunits(&self, round: u32, wait_sec: u64) -> Vec<Tier3WorkUnitRecord> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(wait_sec.clamp(0, 30));
        loop {
            let list = self.list_round_workunits(round);
            let all_settled = !list.is_empty()
                && list
                    .iter()
                    .all(|u| u.status == "completed" || u.status == "fallback_local");
            if all_settled || tokio::time::Instant::now() >= deadline {
                return list;
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            let notified = self.workunit_notify.notified();
            tokio::select! {
                _ = notified => {}
                _ = tokio::time::sleep(remaining.min(Duration::from_millis(250))) => {}
            }
        }
    }

    pub fn claim_workunit(
        &self,
        node_id: &str,
        task_kinds: &[String],
        now: DateTime<Utc>,
    ) -> Option<Tier3WorkUnitRecord> {
        let mut wu = self.workunits.lock().unwrap_or_else(|e| e.into_inner());
        let found_id = wu
            .values()
            .find(|u| {
                u.status == "queued"
                    && (task_kinds.is_empty() || task_kinds.iter().any(|k| k == &u.task_kind))
            })
            .map(|u| u.id.clone())?;
        let rec = wu.get_mut(&found_id)?;
        rec.status = "claimed".to_string();
        rec.claimed_by_node_id = Some(node_id.to_string());
        rec.claimed_utc = Some(now);
        Some(rec.clone())
    }

    pub fn complete_workunit(
        &self,
        workunit_id: &str,
        node_id: &str,
        result: serde_json::Value,
        now: DateTime<Utc>,
    ) -> Result<Tier3WorkUnitRecord, String> {
        self.complete_workunit_checked(workunit_id, node_id, None, result, now)
            .map_err(|e| e.to_string())
    }

    pub fn complete_workunit_checked(
        &self,
        workunit_id: &str,
        node_id: &str,
        provided_checkpoint_sha256: Option<&str>,
        result: serde_json::Value,
        now: DateTime<Utc>,
    ) -> Result<Tier3WorkUnitRecord, WorkUnitCompleteError> {
        let out = {
            let mut wu = self.workunits.lock().unwrap_or_else(|e| e.into_inner());
            let rec = wu
                .get_mut(workunit_id)
                .ok_or_else(|| WorkUnitCompleteError::BadRequest(format!("Work unit '{workunit_id}' not found")))?;
            if rec.status == "completed" {
                return Ok(rec.clone());
            }
            if let Some(ref exp_sha) = rec
                .checkpoint_sha256
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if let Some(got_sha) = provided_checkpoint_sha256
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    if !got_sha.eq_ignore_ascii_case(exp_sha) {
                        return Err(WorkUnitCompleteError::Conflict(format!(
                            "Stale checkpointSha256 for work unit '{workunit_id}': expected {exp_sha}, got {got_sha}"
                        )));
                    }
                }
            }
            if let Some(ref owner) = rec.claimed_by_node_id {
                if owner != node_id {
                    return Err(WorkUnitCompleteError::BadRequest(format!(
                        "Work unit '{workunit_id}' is claimed by '{owner}', not '{node_id}'"
                    )));
                }
            }
            rec.status = "completed".to_string();
            rec.completed_utc = Some(now);
            rec.result = Some(result);
            rec.clone()
        };
        self.workunit_notify.notify_waiters();
        Ok(out)
    }

    pub fn requeue_expired_workunits(
        &self,
        registry: &ClusterLeaseRegistry,
        now: DateTime<Utc>,
    ) -> Vec<String> {
        let mut requeued = Vec::new();
        let mut changed = false;
        {
            let mut wu = self.workunits.lock().unwrap_or_else(|e| e.into_inner());
            for rec in wu.values_mut() {
                if rec.status == "claimed" {
                    let alive = rec
                        .claimed_by_node_id
                        .as_deref()
                        .is_some_and(|nid| registry.is_node_active(nid, now));
                    let timed_out = match (rec.claimed_utc, rec.timeout_sec) {
                        (Some(started), Some(t)) if t > 0 => {
                            (now - started).num_seconds() >= t as i64
                        }
                        _ => false,
                    };
                    if !alive || timed_out {
                        rec.claimed_by_node_id = None;
                        rec.claimed_utc = None;
                        rec.requeue_count += 1;
                        if rec.requeue_count >= 2 {
                            rec.status = "fallback_local".to_string();
                        } else {
                            rec.status = "queued".to_string();
                        }
                        requeued.push(rec.id.clone());
                        changed = true;
                    }
                }
            }
        }
        if changed {
            self.workunit_notify.notify_waiters();
        }
        requeued
    }

    pub fn storage_dir(&self) -> &Path {
        &self.storage_dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::models::WireLinkClass;
    use chrono::Duration as ChronoDuration;
    use tempfile::tempdir;

    fn make_node(id: &str, role: &str, vram_mb: u64, ram_mb: u64) -> ClusterNodeCapability {
        ClusterNodeCapability {
            node_id: id.into(),
            host_name: id.to_uppercase(),
            role: role.into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: vram_mb,
            vram_free_mb: vram_mb.saturating_sub(1000),
            ram_total_mb: ram_mb,
            ram_free_mb: ram_mb.saturating_sub(8192),
            link_class: WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.137.2".into(),
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            ..ClusterNodeCapability::default()
        }
    }

    fn model_35b() -> ModelArchitectureSpec {
        ModelArchitectureSpec {
            model_tag: "qwen4-35b-a3b:iq4xs".into(),
            model_digest: "d35b".into(),
            param_count_b: 35.0,
            active_param_count_b: 3.0,
            num_layers: 40,
            hidden_size: 2048,
            intermediate_size: 1024,
            num_experts: 128,
            active_experts: 8,
            vocab_size: 151_936,
            quant_bits: 4.0,
            gguf_size_mb: 19_400,
        }
    }

    fn make_req(round: u32, session_id: &str, wus: Vec<Tier3WorkUnitSpec>) -> BeginRoundRequest {
        BeginRoundRequest {
            session_id: session_id.into(),
            round,
            model: Some(model_35b()),
            base_model_tag: None,
            base_model_digest: None,
            dataset_path: None,
            lora_r: 16,
            lora_alpha: 32,
            target_modules: vec![],
            max_seq_len: 2048,
            target_effective_batch: 8,
            sync_every_steps: 20,
            total_samples: 400,
            sample_count: None,
            coordinator_node_id: Some("server-pc".into()),
            coordinator_base_url: Some("http://192.168.137.1:11438".into()),
            tier3_workunits: wus,
            train_method: Some("sft".into()),
            parallelism_mode: Some("data_parallel".into()),
            learning_rate: None,
            learning_rate_end: None,
            weight_decay: None,
            max_grad_norm: None,
            train_on_responses_only: None,
            packing: None,
            grpo_beta: None,
            dpo_beta: None,
            base_checkpoint_round: None,
            base_checkpoint_sha256: None,
            session_seed: None,
            global_step_start: None,
            warmup_steps_remaining: None,
            require_cluster: None,
            master_addr: None,
            master_port: None,
            pipeline_stage0_supported: None,
        }
    }

    #[tokio::test]
    async fn three_round_drop_and_hot_rejoin_barrier_plus_tier3_requeue() {
        let tmp = tempdir().unwrap();
        let coord = Arc::new(TrainRoundCoordinator::new(tmp.path()));
        let reg = Arc::new(ClusterLeaseRegistry::new(10));
        let server_cap = make_node("server-pc", "server", 24_467, 65_536);
        let host_cap = make_node("host-pc", "host", 16_303, 65_536);
        let eval_cap = make_node("eval-node", "node", 8_192, 16_384);
        let t0 = Utc::now();
        reg.upsert_heartbeat(t0, host_cap.clone(), None, Some(10)).unwrap();
        reg.upsert_heartbeat(t0, eval_cap.clone(), None, Some(10)).unwrap();

        // Round 1: 2 trainers + 1 Tier-3 EvalOffload
        let r1 = coord.begin_round(
            make_req(1, "sess-3r", vec![Tier3WorkUnitSpec {
                id: "wu-1".into(),
                task_kind: "grpo_rollout".into(),
                checkpoint_round: None,
                checkpoint_sha256: None,
                base_model_digest: "d35b".into(),
                timeout_sec: None,
                payload: serde_json::json!({ "p": 1 }),
            }]),
            server_cap.clone(),
            &reg,
            t0,
        );
        assert!(!r1.solo_mode);
        assert_eq!(r1.expected_trainer_node_ids.len(), 2);
        assert_eq!(coord.claim_workunit("eval-node", &[], t0).unwrap().id, "wu-1");
        coord.submit_delta(1, "server-pc", 250, Some(3.0), None, b"d1-s").unwrap();
        coord.submit_delta(1, "host-pc", 150, Some(1.5), None, b"d1-h").unwrap();
        assert!(coord.evaluate_barrier(1, &reg, t0).unwrap().ready);
        let _ = coord.store_checkpoint(1, vec!["server-pc".into(), "host-pc".into()], 400, b"cp1").unwrap();

        // Round 2: Mid-round host-pc + eval-node die -> barrier unblocks immediately on lease expiry
        let t1 = Utc::now();
        reg.upsert_heartbeat(t1, host_cap.clone(), None, Some(6)).unwrap();
        let _ = coord.begin_round(make_req(2, "sess-3r", vec![]), server_cap.clone(), &reg, t1);
        coord.submit_delta(2, "server-pc", 267, Some(3.0), None, b"d2-s").unwrap();
        let cw = Arc::clone(&coord);
        let rw = Arc::clone(&reg);
        let wt = tokio::spawn(async move { cw.wait_barrier(2, 10, &rw).await });
        tokio::time::sleep(Duration::from_millis(80)).await;
        reg.reap_expired(t1 + ChronoDuration::seconds(11));
        coord.notify_topology_change();
        let b2 = tokio::time::timeout(Duration::from_secs(2), wt).await.unwrap().unwrap().unwrap();
        assert!(b2.ready && b2.solo_fallback && b2.evicted_node_ids == vec!["host-pc".to_string()]);
        assert_eq!(coord.requeue_expired_workunits(&reg, t1 + ChronoDuration::seconds(11)), vec!["wu-1".to_string()]);

        // Round 3: host-pc hot-rejoins automatically
        let t2 = Utc::now();
        reg.upsert_heartbeat(t2, host_cap, None, Some(12)).unwrap();
        let r3 = coord.begin_round(make_req(3, "sess-3r", vec![]), server_cap, &reg, t2);
        assert!(!r3.solo_mode && r3.expected_trainer_node_ids.len() == 2);
        assert!(coord.get_shard(3, "server-pc").unwrap().participant.sample_count > coord.get_shard(3, "host-pc").unwrap().participant.sample_count);
    }

    #[test]
    fn durable_round_state_recovery_and_scoped_clear_and_gc_and_conflict_checks() {
        let tmp = tempdir().unwrap();
        let reg = ClusterLeaseRegistry::new(10);
        let server_cap = make_node("server-pc", "server", 24_467, 65_536);
        let host_cap = make_node("host-pc", "host", 16_303, 65_536);
        let t0 = Utc::now();
        reg.upsert_heartbeat(t0, host_cap.clone(), None, Some(12)).unwrap();

        let coord1 = TrainRoundCoordinator::new(tmp.path());
        // Round-0 anchor checkpoint
        let cp0 = coord1.store_checkpoint(0, vec!["server-pc".into()], 0, b"anchor-v0").unwrap();
        assert_eq!(cp0.round, 0);

        let mut req13 = make_req(13, "sess-A", vec![]);
        req13.base_checkpoint_round = Some(0);
        req13.base_checkpoint_sha256 = Some(cp0.sha256.clone());
        let _ = coord1.begin_round(req13, server_cap.clone(), &reg, t0);
        // Refuses to wipe sess-A when asked to clear sess-B
        assert!(!coord1.clear_active_session_scoped(Some("sess-B")));
        assert!(coord1.has_active_round_at(t0));
        drop(coord1);

        // Simulated restart: fresh TrainRoundCoordinator recovers Round 13 & Round 0 seamlessly
        let coord2 = TrainRoundCoordinator::new(tmp.path());
        assert!(coord2.get_shard(13, "host-pc").is_some());
        assert!(coord2.get_checkpoint(0).is_some());

        // Stale base_checkpoint_sha256 MUST return Conflict (409)
        let bad_meta = RoundDeltaMetadata {
            base_checkpoint_sha256: Some("deadbeef".into()),
            ..RoundDeltaMetadata::default()
        };
        assert!(matches!(
            coord2.submit_delta_checked(13, "host-pc", 100, None, "safetensors", b"x", &bad_meta),
            Err(RoundDeltaError::Conflict(_))
        ));

        // Valid delta succeeds against recovered Round 13 (NO "Round 13 not initialized"!)
        let good_meta = RoundDeltaMetadata {
            base_checkpoint_sha256: Some(cp0.sha256.clone()),
            observed_samples_per_sec: Some(2.5),
            ..RoundDeltaMetadata::default()
        };
        assert!(coord2.submit_delta_checked(13, "host-pc", 100, None, "safetensors", b"ok", &good_meta).is_ok());

        // Demotion immediately evicts node from active barrier
        let _ = coord2.record_demotion(13, DemoteNodeRequest {
            node_id: "server-pc".into(),
            model_digest: "d35b".into(),
            from_tier: Some("full_gpu".into()),
            to_tier: "eval_offload".into(),
            max_seq_len_cap: Some(768),
            reason: "oom".into(),
        });
        let b13 = coord2.evaluate_barrier(13, &reg, t0).unwrap();
        assert!(b13.ready);
        assert!(b13.evicted_node_ids.contains(&"server-pc".to_string()));

        // Tier-3 stale SHA -> 409 Conflict; requeue_count >= 2 -> fallback_local
        coord2.enqueue_workunits(13, vec![Tier3WorkUnitSpec {
            id: "wu-sha".into(),
            task_kind: "anchor_eval".into(),
            checkpoint_round: Some(0),
            checkpoint_sha256: Some(cp0.sha256.clone()),
            base_model_digest: "d35b".into(),
            timeout_sec: Some(10),
            payload: serde_json::json!({}),
        }]);
        let _ = coord2.claim_workunit("host-pc", &[], t0).unwrap();
        assert!(matches!(
            coord2.complete_workunit_checked("wu-sha", "host-pc", Some("wrong"), serde_json::json!({}), t0),
            Err(WorkUnitCompleteError::Conflict(_))
        ));
        let _ = coord2.requeue_expired_workunits(&reg, t0 + ChronoDuration::seconds(15));
        let _ = coord2.claim_workunit("host-pc", &[], t0 + ChronoDuration::seconds(16)).unwrap();
        let _ = coord2.requeue_expired_workunits(&reg, t0 + ChronoDuration::seconds(40));
        let list = coord2.list_round_workunits(13);
        assert_eq!(list[0].status, "fallback_local");

        // Rolling disk GC keeps last 5 finalized round dirs and preserves Round 0
        for r in 1..=8u32 {
            let _ = coord2.store_checkpoint(r, vec!["server-pc".into()], 10, b"ckpt").unwrap();
        }
        assert!(tmp.path().join("round-0").exists());
        assert!(!tmp.path().join("round-1").exists());
        assert!(!tmp.path().join("round-2").exists());
        assert!(!tmp.path().join("round-3").exists());
        for r in 4..=8u32 {
            assert!(tmp.path().join(format!("round-{r}")).exists(), "round-{r} must be kept");
        }
        // Rollback overwrite succeeds
        let overwritten = coord2.store_checkpoint(8, vec!["server-pc".into()], 10, b"rollback-8").unwrap();
        assert_ne!(overwritten.sha256, hex::encode(Sha256::digest(b"ckpt")));
    }

    #[test]
    fn round2_warm_post_load_vram_keeps_both_trainers_and_distinct_shards() {
        let tmp = tempdir().unwrap();
        let ds_path = tmp.path().join("dataset.jsonl");
        let lines: Vec<String> = (0..40)
            .map(|i| format!(r#"{{"text":"sample-{i}"}}"#))
            .collect();
        fs::write(&ds_path, format!("{}\n", lines.join("\n"))).unwrap();

        let coord = TrainRoundCoordinator::new(tmp.path());
        let reg = ClusterLeaseRegistry::new(60);
        let mut server_cap = make_node("node-serverpc", "server", 24_576, 65_536);
        server_cap.vram_free_mb = 23_800;
        let mut host_cap = make_node("node-desktop-ug77e1i", "host", 16_303, 31_860);
        host_cap.vram_free_mb = 15_600;
        host_cap.ram_free_mb = 17_200;

        let t0 = Utc::now();
        reg.upsert_heartbeat(t0, host_cap.clone(), None, Some(60))
            .unwrap();

        let mut req1 = make_req(1, "sess-warm-r2", vec![]);
        req1.coordinator_node_id = Some("node-serverpc".into());
        req1.dataset_path = Some(ds_path.to_string_lossy().to_string());
        req1.total_samples = 40;
        req1.parallelism_mode = Some("auto".into());
        let r1 = coord.begin_round(req1, server_cap.clone(), &reg, t0);
        assert_eq!(r1.expected_trainer_node_ids.len(), 2);
        assert_eq!(r1.plan.parallelism_mode, ParallelismMode::DataParallel);

        coord
            .submit_delta(1, "node-serverpc", 24, Some(2.0), None, b"d1-s")
            .unwrap();
        coord
            .submit_delta(1, "node-desktop-ug77e1i", 16, Some(1.2), None, b"d1-h")
            .unwrap();

        // Round 2: both nodes report post-load leftover vram_free_mb = 2200 MiB.
        let t1 = t0 + ChronoDuration::seconds(5);
        server_cap.vram_free_mb = 2_200;
        host_cap.vram_free_mb = 2_200;
        host_cap.worker_phase = WorkerPhase::Ready;
        reg.upsert_heartbeat(t1, host_cap, None, Some(60)).unwrap();

        let mut req2 = make_req(2, "sess-warm-r2", vec![]);
        req2.coordinator_node_id = Some("node-serverpc".into());
        req2.dataset_path = Some(ds_path.to_string_lossy().to_string());
        req2.total_samples = 40;
        req2.parallelism_mode = Some("auto".into());
        let r2 = coord.begin_round(req2, server_cap, &reg, t1);

        assert!(!r2.solo_mode);
        assert_eq!(r2.plan.parallelism_mode, ParallelismMode::DataParallel);
        assert!(r2
            .expected_trainer_node_ids
            .contains(&"node-serverpc".to_string()));
        assert!(r2
            .expected_trainer_node_ids
            .contains(&"node-desktop-ug77e1i".to_string()));

        let p_srv = r2
            .plan
            .participants
            .iter()
            .find(|p| p.node_id == "node-serverpc")
            .unwrap();
        let p_host = r2
            .plan
            .participants
            .iter()
            .find(|p| p.node_id == "node-desktop-ug77e1i")
            .unwrap();
        assert_eq!(p_srv.fit.tier, TrainingTier::FullGpu);
        assert_eq!(p_host.fit.tier, TrainingTier::CpuOffload);
        assert!(matches!(p_host.work_unit, WorkUnitSpec::TrainShard { .. }));

        let s_srv = coord.get_shard_file(2, "node-serverpc").unwrap();
        let s_host = coord.get_shard_file(2, "node-desktop-ug77e1i").unwrap();
        let b_srv = fs::read_to_string(&s_srv.0).unwrap();
        let b_host = fs::read_to_string(&s_host.0).unwrap();
        assert!(!b_srv.trim().is_empty() && !b_host.trim().is_empty());
        assert_ne!(b_srv, b_host);
    }
}
