use crate::cluster::compute_planner::{
    default_lora_target_modules, plan_training_round, update_ema_steps_per_sec,
    ModelArchitectureSpec, PlannedRoundParticipant, TrainingRoundPlan,
    DEFAULT_THROUGHPUT_EMA_ALPHA,
};
use crate::cluster::lease::{ClusterLeaseRegistry, TopologyChangedEvent};
use crate::cluster::models::{ClusterNodeCapability, InferenceRole, TrainingTier};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BeginRoundRequest {
    pub session_id: String,
    pub round: u32,
    pub model: ModelArchitectureSpec,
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
    pub total_samples: u64,
    #[serde(default)]
    pub coordinator_node_id: Option<String>,
    #[serde(default)]
    pub coordinator_base_url: Option<String>,
    #[serde(default)]
    pub tier3_workunits: Vec<Tier3WorkUnitSpec>,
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
    pub observed_steps_per_sec: Option<f64>,
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub payload_base64: String,
    #[serde(default)]
    pub metrics: serde_json::Value,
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
    pub pending_node_ids: Vec<String>,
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
    #[serde(skip)]
    pub file_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier3WorkUnitSpec {
    pub id: String,
    pub task_kind: String,
    pub payload: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier3WorkUnitRecord {
    pub id: String,
    pub round: u32,
    pub task_kind: String,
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
    pub result: serde_json::Value,
}

#[derive(Debug, Clone)]
struct RoundState {
    plan: TrainingRoundPlan,
    expected_trainers: BTreeSet<String>,
    coordinator_node_id: String,
    received_deltas: BTreeMap<String, (u64, String, PathBuf)>,
}

pub struct TrainRoundCoordinator {
    storage_dir: PathBuf,
    rounds: Mutex<BTreeMap<u32, RoundState>>,
    checkpoints: Mutex<BTreeMap<u32, StoredRoundCheckpointMeta>>,
    ema_steps_per_sec: Mutex<BTreeMap<String, f64>>,
    workunits: Mutex<BTreeMap<String, Tier3WorkUnitRecord>>,
    barrier_notify: Arc<Notify>,
}

impl TrainRoundCoordinator {
    pub fn new(storage_dir: impl Into<PathBuf>) -> Self {
        Self {
            storage_dir: storage_dir.into(),
            rounds: Mutex::new(BTreeMap::new()),
            checkpoints: Mutex::new(BTreeMap::new()),
            ema_steps_per_sec: Mutex::new(BTreeMap::new()),
            workunits: Mutex::new(BTreeMap::new()),
            barrier_notify: Arc::new(Notify::new()),
        }
    }

    pub fn notify_topology_change(&self) {
        self.barrier_notify.notify_waiters();
    }

    pub fn ema_snapshot(&self) -> BTreeMap<String, f64> {
        self.ema_steps_per_sec.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn begin_round(
        &self,
        req: BeginRoundRequest,
        local_coordinator_cap: ClusterNodeCapability,
        registry: &ClusterLeaseRegistry,
        now: DateTime<Utc>,
    ) -> BeginRoundResponse {
        let coord_id = req.coordinator_node_id.clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| local_coordinator_cap.node_id.clone());
        let coord_url = req.coordinator_base_url.clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:11438".to_string());
        let mut participants_caps = vec![local_coordinator_cap];
        for lease in registry.active_leases(now) {
            if lease.node_id != coord_id {
                participants_caps.push(lease.capability);
            }
        }
        let ema = self.ema_snapshot();
        let target_modules = if req.target_modules.is_empty() { default_lora_target_modules() } else { req.target_modules.clone() };
        let plan = plan_training_round(
            &req.session_id, req.round, &coord_url, &participants_caps, &req.model,
            req.lora_r, req.lora_alpha, target_modules, req.max_seq_len,
            req.target_effective_batch, req.sync_every_steps, req.total_samples, &ema,
        );
        let mut expected_trainers = BTreeSet::new();
        for p in &plan.participants {
            if matches!(p.fit.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload) {
                expected_trainers.insert(p.node_id.clone());
            }
            if p.node_id != coord_id {
                let work_id = format!("{}-r{}-{}", req.session_id, req.round, p.node_id);
                let _ = registry.assign_work_unit(&p.node_id, p.fit.tier, InferenceRole::Offline, Some(work_id), p.work_unit.clone());
            }
        }
        if !req.tier3_workunits.is_empty() {
            let mut wu = self.workunits.lock().unwrap_or_else(|e| e.into_inner());
            for spec in req.tier3_workunits {
                wu.insert(spec.id.clone(), Tier3WorkUnitRecord {
                    id: spec.id, round: req.round, task_kind: spec.task_kind, payload: spec.payload,
                    status: "queued".to_string(), claimed_by_node_id: None, claimed_utc: None,
                    completed_utc: None, result: None, requeue_count: 0,
                });
            }
        }
        let expected_vec: Vec<String> = expected_trainers.iter().cloned().collect();
        self.rounds.lock().unwrap_or_else(|e| e.into_inner()).insert(req.round, RoundState {
            plan: plan.clone(), expected_trainers, coordinator_node_id: coord_id, received_deltas: BTreeMap::new(),
        });
        self.barrier_notify.notify_waiters();
        BeginRoundResponse { ok: true, round: req.round, solo_mode: plan.solo_mode, expected_trainer_node_ids: expected_vec, plan }
    }

    pub fn get_shard(&self, round: u32, node_id: &str) -> Option<ShardAssignmentResponse> {
        let rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
        let st = rounds.get(&round)?;
        let participant = st.plan.participants.iter().find(|p| p.node_id == node_id)?.clone();
        Some(ShardAssignmentResponse { ok: true, session_id: st.plan.session_id.clone(), round, participant })
    }

    pub fn submit_delta(
        &self, round: u32, node_id: &str, sample_count: u64,
        observed_steps_per_sec: Option<f64>, expected_sha256: Option<&str>, payload_bytes: &[u8],
    ) -> Result<RoundDeltaResponse, String> {
        let actual_sha = hex::encode(Sha256::digest(payload_bytes));
        if let Some(exp) = expected_sha256.filter(|s| !s.trim().is_empty()) {
            if !actual_sha.eq_ignore_ascii_case(exp.trim()) {
                return Err(format!("Delta SHA-256 mismatch for '{node_id}' round {round}"));
            }
        }
        let round_dir = self.storage_dir.join(format!("round-{round}"));
        fs::create_dir_all(&round_dir).map_err(|e| format!("Failed creating delta dir: {e}"))?;
        let safe_id: String = node_id.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
        let file_path = round_dir.join(format!("delta-{safe_id}.bin"));
        let tmp_path = round_dir.join(format!("delta-{safe_id}.bin.tmp"));
        fs::write(&tmp_path, payload_bytes).map_err(|e| format!("Failed writing delta: {e}"))?;
        if file_path.exists() { let _ = fs::remove_file(&file_path); }
        fs::rename(&tmp_path, &file_path).map_err(|e| format!("Failed committing delta: {e}"))?;

        let updated_ema = observed_steps_per_sec.map(|obs| {
            let mut ema = self.ema_steps_per_sec.lock().unwrap_or_else(|e| e.into_inner());
            let next = update_ema_steps_per_sec(ema.get(node_id).copied(), obs, DEFAULT_THROUGHPUT_EMA_ALPHA);
            ema.insert(node_id.to_string(), next);
            next
        });
        let received_count = {
            let mut rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
            let st = rounds.get_mut(&round).ok_or_else(|| format!("Round {round} not initialized"))?;
            st.received_deltas.insert(node_id.to_string(), (sample_count, actual_sha.clone(), file_path));
            st.received_deltas.len()
        };
        self.barrier_notify.notify_waiters();
        Ok(RoundDeltaResponse {
            ok: true, round, node_id: node_id.to_string(), sha256: actual_sha,
            bytes_stored: payload_bytes.len(), received_count, updated_ema_steps_per_sec: updated_ema,
        })
    }

    pub fn evaluate_barrier(
        &self,
        round: u32,
        registry: &ClusterLeaseRegistry,
        now: DateTime<Utc>,
    ) -> Option<BarrierStatusResponse> {
        let rounds = self.rounds.lock().unwrap_or_else(|e| e.into_inner());
        let st = rounds.get(&round)?;
        let expected: Vec<String> = st.expected_trainers.iter().cloned().collect();
        let received: Vec<String> = st.received_deltas.keys().cloned().collect();
        let mut evicted = Vec::new();
        let mut pending = Vec::new();
        for nid in &st.expected_trainers {
            if st.received_deltas.contains_key(nid) { continue; }
            if nid == &st.coordinator_node_id || registry.is_node_active(nid, now) {
                pending.push(nid.clone());
            } else {
                evicted.push(nid.clone());
            }
        }
        let ready = pending.is_empty();
        let solo_fallback = !evicted.is_empty()
            && st.expected_trainers.iter().filter(|n| !evicted.contains(n)).count() <= 1;
        Some(BarrierStatusResponse {
            ok: true, round, ready, solo_fallback,
            expected_node_ids: expected, received_node_ids: received,
            evicted_node_ids: evicted, pending_node_ids: pending,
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

    pub fn store_checkpoint(
        &self, round: u32, contributor_node_ids: Vec<String>, total_sample_count: u64, bytes: &[u8],
    ) -> Result<StoredRoundCheckpointMeta, String> {
        let round_dir = self.storage_dir.join(format!("round-{round}"));
        fs::create_dir_all(&round_dir).map_err(|e| format!("Failed creating checkpoint dir: {e}"))?;
        let cp_path = round_dir.join(format!("merged-round-{round}.bin"));
        let tmp_path = round_dir.join(format!("merged-round-{round}.bin.tmp"));
        fs::write(&tmp_path, bytes).map_err(|e| format!("Failed writing checkpoint: {e}"))?;
        if cp_path.exists() { let _ = fs::remove_file(&cp_path); }
        fs::rename(&tmp_path, &cp_path).map_err(|e| format!("Failed committing checkpoint: {e}"))?;
        let meta = StoredRoundCheckpointMeta {
            round, sha256: hex::encode(Sha256::digest(bytes)), byte_length: bytes.len() as u64,
            contributor_node_ids, total_sample_count, created_utc: Utc::now(), file_path: cp_path,
        };
        self.checkpoints.lock().unwrap_or_else(|e| e.into_inner()).insert(round, meta.clone());
        Ok(meta)
    }

    pub fn get_checkpoint(&self, round: u32) -> Option<StoredRoundCheckpointMeta> {
        self.checkpoints.lock().unwrap_or_else(|e| e.into_inner()).get(&round).cloned()
    }

    pub fn list_delta_paths(&self, round: u32) -> Vec<(String, u64, PathBuf)> {
        self.rounds.lock().unwrap_or_else(|e| e.into_inner()).get(&round)
            .map(|r| r.received_deltas.iter().map(|(nid, (cnt, _, p))| (nid.clone(), *cnt, p.clone())).collect())
            .unwrap_or_default()
    }

    pub fn enqueue_workunits(&self, round: u32, specs: Vec<Tier3WorkUnitSpec>) {
        let mut wu = self.workunits.lock().unwrap_or_else(|e| e.into_inner());
        for spec in specs {
            wu.insert(spec.id.clone(), Tier3WorkUnitRecord {
                id: spec.id, round, task_kind: spec.task_kind, payload: spec.payload,
                status: "queued".to_string(), claimed_by_node_id: None, claimed_utc: None,
                completed_utc: None, result: None, requeue_count: 0,
            });
        }
    }

    pub fn claim_workunit(&self, node_id: &str, task_kinds: &[String], now: DateTime<Utc>) -> Option<Tier3WorkUnitRecord> {
        let mut wu = self.workunits.lock().unwrap_or_else(|e| e.into_inner());
        let found_id = wu.values()
            .find(|u| u.status == "queued" && (task_kinds.is_empty() || task_kinds.iter().any(|k| k == &u.task_kind)))
            .map(|u| u.id.clone())?;
        let rec = wu.get_mut(&found_id)?;
        rec.status = "claimed".to_string();
        rec.claimed_by_node_id = Some(node_id.to_string());
        rec.claimed_utc = Some(now);
        Some(rec.clone())
    }

    pub fn complete_workunit(
        &self, workunit_id: &str, node_id: &str, result: serde_json::Value, now: DateTime<Utc>,
    ) -> Result<Tier3WorkUnitRecord, String> {
        let mut wu = self.workunits.lock().unwrap_or_else(|e| e.into_inner());
        let rec = wu.get_mut(workunit_id).ok_or_else(|| format!("Work unit '{workunit_id}' not found"))?;
        if rec.status == "completed" { return Ok(rec.clone()); }
        if let Some(ref owner) = rec.claimed_by_node_id {
            if owner != node_id {
                return Err(format!("Work unit '{workunit_id}' is claimed by '{owner}', not '{node_id}'"));
            }
        }
        rec.status = "completed".to_string();
        rec.completed_utc = Some(now);
        rec.result = Some(result);
        Ok(rec.clone())
    }

    pub fn requeue_expired_workunits(&self, registry: &ClusterLeaseRegistry, now: DateTime<Utc>) -> Vec<String> {
        let mut requeued = Vec::new();
        let mut wu = self.workunits.lock().unwrap_or_else(|e| e.into_inner());
        for rec in wu.values_mut() {
            if rec.status == "claimed" {
                let alive = rec.claimed_by_node_id.as_deref().is_some_and(|nid| registry.is_node_active(nid, now));
                if !alive {
                    rec.status = "queued".to_string();
                    rec.claimed_by_node_id = None;
                    rec.claimed_utc = None;
                    rec.requeue_count += 1;
                    requeued.push(rec.id.clone());
                }
            }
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
            node_id: id.into(), host_name: id.to_uppercase(), role: role.into(),
            contribute_hardware: true, online: true, vram_total_mb: vram_mb,
            vram_free_mb: vram_mb.saturating_sub(1000), ram_total_mb: ram_mb,
            ram_free_mb: ram_mb.saturating_sub(8192), link_class: WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.137.2".into(), training_venv_ready: true,
            unsloth_available: true, llama_cpp_ready: true, ..ClusterNodeCapability::default()
        }
    }

    fn model_35b() -> ModelArchitectureSpec {
        ModelArchitectureSpec {
            model_tag: "qwen4-35b-a3b:iq4xs".into(), model_digest: "d35b".into(),
            param_count_b: 35.0, active_param_count_b: 3.0, num_layers: 40,
            hidden_size: 2048, intermediate_size: 1024, num_experts: 128,
            active_experts: 8, vocab_size: 151_936, quant_bits: 4.0, gguf_size_mb: 19_400,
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

        let make_req = |round: u32, wus: Vec<Tier3WorkUnitSpec>| BeginRoundRequest {
            session_id: "sess-3r".into(), round, model: model_35b(), lora_r: 16, lora_alpha: 32,
            target_modules: vec![], max_seq_len: 2048, target_effective_batch: 8, sync_every_steps: 20,
            total_samples: 400, coordinator_node_id: Some("server-pc".into()),
            coordinator_base_url: Some("http://192.168.137.1:11438".into()), tier3_workunits: wus,
        };

        // Round 1: 2 trainers + 1 Tier-3 EvalOffload
        let r1 = coord.begin_round(make_req(1, vec![Tier3WorkUnitSpec {
            id: "wu-1".into(), task_kind: "grpo_rollout".into(), payload: serde_json::json!({ "p": 1 }),
        }]), server_cap.clone(), &reg, t0);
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
        let _ = coord.begin_round(make_req(2, vec![]), server_cap.clone(), &reg, t1);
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
        let r3 = coord.begin_round(make_req(3, vec![]), server_cap, &reg, t2);
        assert!(!r3.solo_mode && r3.expected_trainer_node_ids.len() == 2);
        assert!(coord.get_shard(3, "server-pc").unwrap().participant.sample_count > coord.get_shard(3, "host-pc").unwrap().participant.sample_count);
    }
}
