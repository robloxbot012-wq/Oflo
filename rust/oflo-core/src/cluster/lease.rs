use crate::cluster::models::{
    ClusterErrorEntry, ClusterLeaseRecord, ClusterNodeCapability, HeartbeatDirective,
    InferenceRole, LeaseState, TrainingTier, WorkUnitSpec, DEFAULT_HEARTBEAT_INTERVAL_SEC,
    DEFAULT_LEASE_TTL_SEC, MAX_LEASE_TTL_SEC, MIN_LEASE_TTL_SEC,
};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::broadcast;

/// Background lease reaper tick interval (250 ms guarantees sub-second expiry detection).
pub const REAPER_INTERVAL_MS: u64 = 250;

/// Clamps requested lease TTL into `[MIN_LEASE_TTL_SEC, MAX_LEASE_TTL_SEC]` (`6..=15s`).
pub fn clamp_lease_ttl_sec(raw: u64) -> u64 {
    raw.clamp(MIN_LEASE_TTL_SEC, MAX_LEASE_TTL_SEC)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LeaseFenceError {
    pub current_epoch: u64,
    pub requested_epoch: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum TopologyChangedEvent {
    NodeJoined {
        node_id: String,
        cluster_epoch: u64,
    },
    NodeUpdated {
        node_id: String,
        cluster_epoch: u64,
    },
    NodeOptedOut {
        node_id: String,
        reason: String,
        cluster_epoch: u64,
    },
    NodeDraining {
        node_id: String,
        cluster_epoch: u64,
    },
    NodeExpired {
        node_id: String,
        cluster_epoch: u64,
    },
    EpochAdvanced {
        cluster_epoch: u64,
    },
    ConfigUpdated {
        cluster_epoch: u64,
    },
}

/// Authoritative `:11438` Cluster Lease Registry.
/// Tracks every node's live capability, lease TTL (`6..=15s`), `cluster_epoch` fencing,
/// assigned `WorkUnitSpec`, and broadcasts `TopologyChangedEvent`s on every state transition.
pub struct ClusterLeaseRegistry {
    leases: Mutex<BTreeMap<String, ClusterLeaseRecord>>,
    cluster_epoch: AtomicU64,
    default_lease_ttl_sec: AtomicU64,
    events_tx: broadcast::Sender<TopologyChangedEvent>,
    cluster_errors: Mutex<Vec<ClusterErrorEntry>>,
}

impl Default for ClusterLeaseRegistry {
    fn default() -> Self {
        Self::new(DEFAULT_LEASE_TTL_SEC)
    }
}

impl ClusterLeaseRegistry {
    pub fn new(default_lease_ttl_sec: u64) -> Self {
        let (events_tx, _) = broadcast::channel(256);
        Self {
            leases: Mutex::new(BTreeMap::new()),
            cluster_epoch: AtomicU64::new(1),
            default_lease_ttl_sec: AtomicU64::new(clamp_lease_ttl_sec(default_lease_ttl_sec)),
            events_tx,
            cluster_errors: Mutex::new(Vec::new()),
        }
    }

    pub fn current_epoch(&self) -> u64 {
        self.cluster_epoch.load(Ordering::SeqCst)
    }

    pub fn advance_epoch(&self) -> u64 {
        let next = self.cluster_epoch.fetch_add(1, Ordering::SeqCst) + 1;
        let _ = self
            .events_tx
            .send(TopologyChangedEvent::EpochAdvanced { cluster_epoch: next });
        next
    }

    pub fn set_default_lease_ttl_sec(&self, ttl_sec: u64) -> u64 {
        let clamped = clamp_lease_ttl_sec(ttl_sec);
        self.default_lease_ttl_sec.store(clamped, Ordering::SeqCst);
        let epoch = self.current_epoch();
        let _ = self
            .events_tx
            .send(TopologyChangedEvent::ConfigUpdated { cluster_epoch: epoch });
        clamped
    }

    pub fn default_lease_ttl_sec(&self) -> u64 {
        self.default_lease_ttl_sec.load(Ordering::SeqCst)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<TopologyChangedEvent> {
        self.events_tx.subscribe()
    }

    pub fn notify_config_updated(&self) {
        let epoch = self.current_epoch();
        let _ = self
            .events_tx
            .send(TopologyChangedEvent::ConfigUpdated { cluster_epoch: epoch });
    }

    /// Upserts a node heartbeat, enforcing `cluster_epoch` fencing (`409 Conflict` when stale).
    /// - If `cap.contribute_hardware == false`, immediately transitions to `LeaseState::OptedOut`
    ///   and clears the work unit to `WorkUnitSpec::Standby`.
    /// - Otherwise renews `LeaseState::Active` for `clamp(ttl_sec, 6..=15)` seconds.
    pub fn upsert_heartbeat(
        &self,
        now: DateTime<Utc>,
        mut cap: ClusterNodeCapability,
        requested_epoch: Option<u64>,
        requested_ttl_sec: Option<u64>,
    ) -> Result<ClusterLeaseRecord, LeaseFenceError> {
        let cur_epoch = self.current_epoch();
        if let Some(req_ep) = requested_epoch {
            if req_ep > 0 && req_ep < cur_epoch {
                return Err(LeaseFenceError {
                    current_epoch: cur_epoch,
                    requested_epoch: req_ep,
                });
            }
        }

        let ttl_sec = clamp_lease_ttl_sec(
            requested_ttl_sec.unwrap_or_else(|| self.default_lease_ttl_sec()),
        );
        cap.last_heartbeat_utc = now;

        if let Some(ref err_msg) = cap.worker_error {
            if !err_msg.trim().is_empty() {
                self.record_error(&cap.node_id, "worker_error", err_msg, now);
            }
        } else {
            self.clear_node_errors(&cap.node_id);
        }

        let (record, event_opt) = {
            let mut map = self.leases.lock().unwrap_or_else(|e| e.into_inner());
            let prev = map.get(&cap.node_id).cloned();

            if !cap.contribute_hardware || !cap.online {
                let rec = ClusterLeaseRecord {
                    node_id: cap.node_id.clone(),
                    lease_state: LeaseState::OptedOut,
                    cluster_epoch: cur_epoch,
                    issued_utc: now,
                    expires_utc: now,
                    lease_ttl_sec: ttl_sec,
                    assigned_training_tier: TrainingTier::SoloExcluded,
                    assigned_inference_role: InferenceRole::Offline,
                    active_work_unit_id: None,
                    assigned_work_unit: WorkUnitSpec::Standby,
                    capability: cap.clone(),
                };
                map.insert(cap.node_id.clone(), rec.clone());
                let changed = prev
                    .as_ref()
                    .map(|p| p.lease_state != LeaseState::OptedOut)
                    .unwrap_or(true);
                let ev = if changed {
                    Some(TopologyChangedEvent::NodeOptedOut {
                        node_id: cap.node_id.clone(),
                        reason: if !cap.contribute_hardware {
                            "contribute_hardware_false".to_string()
                        } else {
                            "node_offline".to_string()
                        },
                        cluster_epoch: cur_epoch,
                    })
                } else {
                    None
                };
                (rec, ev)
            } else {
                let was_active = prev
                    .as_ref()
                    .is_some_and(|p| p.lease_state == LeaseState::Active);
                let (tier, inf_role, work_id, work_unit) = match prev {
                    Some(ref p) if p.lease_state == LeaseState::Active => (
                        p.assigned_training_tier,
                        p.assigned_inference_role,
                        p.active_work_unit_id.clone(),
                        p.assigned_work_unit.clone(),
                    ),
                    _ => (
                        TrainingTier::SoloExcluded,
                        if cap.role.eq_ignore_ascii_case("server") {
                            InferenceRole::Primary
                        } else {
                            InferenceRole::Offline
                        },
                        None,
                        WorkUnitSpec::Standby,
                    ),
                };

                let rec = ClusterLeaseRecord {
                    node_id: cap.node_id.clone(),
                    lease_state: LeaseState::Active,
                    cluster_epoch: cur_epoch,
                    issued_utc: now,
                    expires_utc: now + ChronoDuration::seconds(ttl_sec as i64),
                    lease_ttl_sec: ttl_sec,
                    assigned_training_tier: tier,
                    assigned_inference_role: inf_role,
                    active_work_unit_id: work_id,
                    assigned_work_unit: work_unit,
                    capability: cap.clone(),
                };
                map.insert(cap.node_id.clone(), rec.clone());
                let ev = if !was_active {
                    Some(TopologyChangedEvent::NodeJoined {
                        node_id: cap.node_id.clone(),
                        cluster_epoch: cur_epoch,
                    })
                } else {
                    Some(TopologyChangedEvent::NodeUpdated {
                        node_id: cap.node_id.clone(),
                        cluster_epoch: cur_epoch,
                    })
                };
                (rec, ev)
            }
        };

        if let Some(ev) = event_opt {
            let _ = self.events_tx.send(ev);
        }
        Ok(record)
    }

    /// Voluntarily releases a node's lease (`<100ms` opt-out on toggle OFF or clean shutdown).
    pub fn release_lease(
        &self,
        node_id: &str,
        requested_epoch: Option<u64>,
        reason: &str,
        now: DateTime<Utc>,
    ) -> Result<Option<ClusterLeaseRecord>, LeaseFenceError> {
        let cur_epoch = self.current_epoch();
        if let Some(req_ep) = requested_epoch {
            if req_ep > 0 && req_ep < cur_epoch {
                return Err(LeaseFenceError {
                    current_epoch: cur_epoch,
                    requested_epoch: req_ep,
                });
            }
        }

        let updated = {
            let mut map = self.leases.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(rec) = map.get_mut(node_id) {
                rec.lease_state = LeaseState::OptedOut;
                rec.expires_utc = now;
                rec.assigned_training_tier = TrainingTier::SoloExcluded;
                rec.assigned_inference_role = InferenceRole::Offline;
                rec.active_work_unit_id = None;
                rec.assigned_work_unit = WorkUnitSpec::Standby;
                rec.capability.contribute_hardware = false;
                rec.capability.last_heartbeat_utc = now;
                Some(rec.clone())
            } else {
                None
            }
        };

        if updated.is_some() {
            let _ = self.events_tx.send(TopologyChangedEvent::NodeOptedOut {
                node_id: node_id.to_string(),
                reason: if reason.trim().is_empty() {
                    "voluntary_release".to_string()
                } else {
                    reason.trim().to_string()
                },
                cluster_epoch: cur_epoch,
            });
        }
        Ok(updated)
    }

    /// Marks an active node as draining (mode transition).
    pub fn mark_draining(&self, node_id: &str) -> Option<ClusterLeaseRecord> {
        let cur_epoch = self.current_epoch();
        let updated = {
            let mut map = self.leases.lock().unwrap_or_else(|e| e.into_inner());
            let rec = map.get_mut(node_id)?;
            if rec.lease_state == LeaseState::Active {
                rec.lease_state = LeaseState::Draining;
                rec.assigned_work_unit = WorkUnitSpec::Standby;
                Some(rec.clone())
            } else {
                None
            }
        };
        if updated.is_some() {
            let _ = self.events_tx.send(TopologyChangedEvent::NodeDraining {
                node_id: node_id.to_string(),
                cluster_epoch: cur_epoch,
            });
        }
        updated
    }

    /// Assigns a single-tenant `WorkUnitSpec` + tier/role to a node lease.
    pub fn assign_work_unit(
        &self,
        node_id: &str,
        tier: TrainingTier,
        inference_role: InferenceRole,
        work_unit_id: Option<String>,
        spec: WorkUnitSpec,
    ) -> Option<ClusterLeaseRecord> {
        let mut map = self.leases.lock().unwrap_or_else(|e| e.into_inner());
        let rec = map.get_mut(node_id)?;
        if rec.lease_state != LeaseState::Active {
            return None;
        }
        rec.assigned_training_tier = tier;
        rec.assigned_inference_role = inference_role;
        rec.active_work_unit_id = work_unit_id;
        rec.assigned_work_unit = spec;
        Some(rec.clone())
    }

    /// Scans all leases and expires any `Active` or `Draining` lease with `expires_utc <= now`.
    /// Returns the list of newly expired `node_id`s and broadcasts `TopologyChangedEvent::NodeExpired`.
    pub fn reap_expired(&self, now: DateTime<Utc>) -> Vec<String> {
        let cur_epoch = self.current_epoch();
        let mut expired_ids = Vec::new();
        {
            let mut map = self.leases.lock().unwrap_or_else(|e| e.into_inner());
            for (node_id, rec) in map.iter_mut() {
                if matches!(rec.lease_state, LeaseState::Active | LeaseState::Draining)
                    && rec.expires_utc <= now
                {
                    rec.lease_state = LeaseState::Expired;
                    rec.assigned_training_tier = TrainingTier::SoloExcluded;
                    rec.assigned_inference_role = InferenceRole::Offline;
                    rec.active_work_unit_id = None;
                    rec.assigned_work_unit = WorkUnitSpec::Standby;
                    rec.capability.online = false;
                    expired_ids.push(node_id.clone());
                }
            }
        }
        for node_id in &expired_ids {
            let _ = self.events_tx.send(TopologyChangedEvent::NodeExpired {
                node_id: node_id.clone(),
                cluster_epoch: cur_epoch,
            });
        }
        expired_ids
    }

    pub fn get_lease(&self, node_id: &str) -> Option<ClusterLeaseRecord> {
        self.leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(node_id)
            .cloned()
    }

    pub fn is_node_active(&self, node_id: &str, now: DateTime<Utc>) -> bool {
        self.leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(node_id)
            .is_some_and(|r| r.lease_state == LeaseState::Active && r.expires_utc > now)
    }

    pub fn active_leases(&self, now: DateTime<Utc>) -> Vec<ClusterLeaseRecord> {
        self.leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|r| r.lease_state == LeaseState::Active && r.expires_utc > now)
            .cloned()
            .collect()
    }

    pub fn all_leases(&self) -> Vec<ClusterLeaseRecord> {
        self.leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect()
    }

    pub fn build_directive(
        &self,
        rec: &ClusterLeaseRecord,
        training_bundle_version: Option<String>,
        desired_model_digest: Option<String>,
        desired_model_tag: Option<String>,
    ) -> HeartbeatDirective {
        HeartbeatDirective {
            ok: true,
            cluster_epoch: rec.cluster_epoch,
            lease_state: rec.lease_state,
            lease_ttl_sec: rec.lease_ttl_sec,
            expires_utc: rec.expires_utc,
            next_heartbeat_sec: DEFAULT_HEARTBEAT_INTERVAL_SEC,
            assigned_training_tier: rec.assigned_training_tier,
            assigned_inference_role: rec.assigned_inference_role,
            work_unit_id: rec.active_work_unit_id.clone(),
            work_unit: rec.assigned_work_unit.clone(),
            training_bundle_version,
            desired_model_digest,
            desired_model_tag,
            message: format!(
                "Lease {:?} (epoch #{}, TTL {}s).",
                rec.lease_state, rec.cluster_epoch, rec.lease_ttl_sec
            ),
        }
    }

    pub fn record_error(&self, node_id: &str, code: &str, message: &str, now: DateTime<Utc>) {
        let mut errs = self.cluster_errors.lock().unwrap_or_else(|e| e.into_inner());
        errs.retain(|e| !(e.node_id == node_id && e.code == code));
        errs.push(ClusterErrorEntry {
            node_id: node_id.to_string(),
            code: code.to_string(),
            message: message.to_string(),
            observed_utc: now,
        });
        if errs.len() > 64 {
            let excess = errs.len() - 64;
            errs.drain(0..excess);
        }
    }

    pub fn clear_node_errors(&self, node_id: &str) {
        let mut errs = self.cluster_errors.lock().unwrap_or_else(|e| e.into_inner());
        errs.retain(|e| e.node_id != node_id);
    }

    pub fn cluster_errors(&self) -> Vec<ClusterErrorEntry> {
        self.cluster_errors
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

/// Spawns the `250ms` Tokio reaper task for `ClusterLeaseRegistry`.
pub fn spawn_lease_reaper(registry: Arc<ClusterLeaseRegistry>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(REAPER_INTERVAL_MS));
        loop {
            interval.tick().await;
            let _ = registry.reap_expired(Utc::now());
        }
    })
}

/// Best-effort async `<200ms` preemption hint (`POST /oflo/cluster/worker/wake`) to a worker's `:11438` endpoint.
pub async fn send_worker_wake(
    worker_ip: &str,
    worker_port: u16,
    auth_token: &str,
    cluster_epoch: u64,
    reason: &str,
) -> bool {
    let url = format!("http://{worker_ip}:{worker_port}/oflo/cluster/worker/wake");
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_millis(200))
        .build()
    {
        Ok(c) => c,
        Err(_) => return false,
    };
    let mut req = client.post(&url).json(&serde_json::json!({
        "clusterEpoch": cluster_epoch,
        "reason": reason,
    }));
    if !auth_token.trim().is_empty() {
        req = req.header("Authorization", format!("Bearer {}", auth_token.trim()));
    }
    req.send().await.is_ok_and(|r| r.status().is_success())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::models::{WireLinkClass, WorkerPhase};

    fn make_cap(node_id: &str, contribute: bool) -> ClusterNodeCapability {
        ClusterNodeCapability {
            node_id: node_id.to_string(),
            host_name: format!("HOST-{node_id}"),
            role: "host".to_string(),
            contribute_hardware: contribute,
            online: true,
            gpu_vendor: "NVIDIA".to_string(),
            gpu_name: "Test GPU".to_string(),
            vram_total_mb: 16_384,
            vram_free_mb: 15_000,
            gpu_util_pct: 5.0,
            ram_total_mb: 65_536,
            ram_free_mb: 48_000,
            fastest_drive_path: "D:\\".to_string(),
            free_disk_gb: 250.0,
            link_class: WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.137.2".to_string(),
            estimated_bandwidth_mbps: 2500.0,
            cached_model_digests: vec![],
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            worker_phase: WorkerPhase::Ready,
            ..ClusterNodeCapability::default()
        }
    }

    #[test]
    fn lease_ttl_clamps_6_to_15_and_enforces_epoch_409_fencing() {
        let reg = ClusterLeaseRegistry::new(12);
        assert_eq!(clamp_lease_ttl_sec(1), 6);
        assert_eq!(clamp_lease_ttl_sec(12), 12);
        assert_eq!(clamp_lease_ttl_sec(90), 15);

        let now = Utc::now();
        let rec = reg
            .upsert_heartbeat(now, make_cap("w1", true), Some(1), Some(60))
            .expect("heartbeat ok");
        assert_eq!(rec.lease_state, LeaseState::Active);
        assert_eq!(rec.lease_ttl_sec, 15);
        assert_eq!(rec.expires_utc, now + ChronoDuration::seconds(15));

        let next_epoch = reg.advance_epoch();
        assert_eq!(next_epoch, 2);

        // Stale epoch 1 must be fenced with LeaseFenceError (HTTP 409)
        let err = reg
            .upsert_heartbeat(now, make_cap("w1", true), Some(1), Some(12))
            .expect_err("stale epoch must fail");
        assert_eq!(err.current_epoch, 2);
        assert_eq!(err.requested_epoch, 1);
    }

    #[test]
    fn lease_expires_within_ttl_and_releases_instantly_on_opt_out() {
        let reg = ClusterLeaseRegistry::new(10);
        let mut rx = reg.subscribe();
        let t0 = Utc::now();

        let rec = reg
            .upsert_heartbeat(t0, make_cap("w1", true), None, Some(10))
            .unwrap();
        assert_eq!(rec.lease_state, LeaseState::Active);
        assert_eq!(reg.active_leases(t0).len(), 1);
        assert!(matches!(
            rx.try_recv().unwrap(),
            TopologyChangedEvent::NodeJoined { .. }
        ));

        // 9s later: still active
        assert!(reg.reap_expired(t0 + ChronoDuration::seconds(9)).is_empty());
        assert_eq!(reg.active_leases(t0 + ChronoDuration::seconds(9)).len(), 1);

        // 10s later: reaped -> Expired!
        let expired = reg.reap_expired(t0 + ChronoDuration::seconds(10));
        assert_eq!(expired, vec!["w1".to_string()]);
        assert!(reg.active_leases(t0 + ChronoDuration::seconds(10)).is_empty());
        assert_eq!(
            reg.get_lease("w1").unwrap().lease_state,
            LeaseState::Expired
        );
        assert!(matches!(
            rx.try_recv().unwrap(),
            TopologyChangedEvent::NodeExpired { .. }
        ));

        // Hot-rejoin on next heartbeat
        let t_rejoin = t0 + ChronoDuration::seconds(12);
        let rejoined = reg
            .upsert_heartbeat(t_rejoin, make_cap("w1", true), None, Some(12))
            .unwrap();
        assert_eq!(rejoined.lease_state, LeaseState::Active);
        assert!(matches!(
            rx.try_recv().unwrap(),
            TopologyChangedEvent::NodeJoined { .. }
        ));

        // Voluntary release -> OptedOut immediately (<1ms)
        let released = reg
            .release_lease("w1", None, "user_toggle_off", t_rejoin)
            .unwrap()
            .unwrap();
        assert_eq!(released.lease_state, LeaseState::OptedOut);
        assert_eq!(released.assigned_work_unit, WorkUnitSpec::Standby);
        assert!(matches!(
            rx.try_recv().unwrap(),
            TopologyChangedEvent::NodeOptedOut { .. }
        ));
    }

    #[tokio::test]
    async fn background_250ms_reaper_expires_lease_automatically() {
        let reg = Arc::new(ClusterLeaseRegistry::new(6));
        let mut rx = reg.subscribe();
        let now = Utc::now();

        // Insert a lease that expires in 400ms by backdating issued time
        let _ = reg
            .upsert_heartbeat(
                now - ChronoDuration::milliseconds(5600),
                make_cap("fast-drop", true),
                None,
                Some(6),
            )
            .unwrap();
        let _ = rx.try_recv(); // consume NodeJoined

        let reaper = spawn_lease_reaper(Arc::clone(&reg));
        let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("reaper should emit NodeExpired within 2s")
            .expect("channel open");
        assert!(matches!(
            ev,
            TopologyChangedEvent::NodeExpired { ref node_id, .. } if node_id == "fast-drop"
        ));
        reaper.abort();
    }
}
