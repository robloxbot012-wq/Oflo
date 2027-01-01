use crate::cluster::models::{
    ClusterErrorEntry, ClusterLeaseRecord, ClusterNodeCapability, HeartbeatDirective,
    InferenceRole, LeaseState, SyncCoupling, TrainingTier, WireLinkClass, WorkUnitSpec,
    DEFAULT_CLUSTER_DAEMON_PORT, DEFAULT_HEARTBEAT_INTERVAL_SEC, DEFAULT_LEASE_TTL_SEC,
    DEFAULT_WIFI_LEASE_TTL_SEC, MAX_LEASE_TTL_SEC, MAX_WIFI_LEASE_TTL_SEC, MIN_LEASE_TTL_SEC,
    MIN_WIFI_LEASE_TTL_SEC, WIFI_GRACE_RECONNECT_WINDOW_SEC,
};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::net::IpAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::broadcast;

/// Background lease reaper tick interval (250 ms guarantees sub-second expiry detection).
pub const REAPER_INTERVAL_MS: u64 = 250;

/// Minimum consecutive healthy heartbeats before promoting a remote worker into RPC placement.
pub const PROMOTION_HYSTERESIS_HEARTBEATS: u32 = 2;

/// Grace window during which a momentarily expired wired training lease can reconnect and retain
/// its in-flight `TrainShard`/`TrainPipelineStage`/`TrainEvalOffload` without killing its worker.
pub const GRACE_RECONNECT_WINDOW_SEC: i64 = 10;

/// Clamps requested wired lease TTL into `[MIN_LEASE_TTL_SEC, MAX_LEASE_TTL_SEC]` (`10..=30s`).
/// Preserved untouched for backward compatibility with wired Ethernet lease tests.
pub fn clamp_lease_ttl_sec(raw: u64) -> u64 {
    raw.clamp(MIN_LEASE_TTL_SEC, MAX_LEASE_TTL_SEC)
}

/// Resolves link-class-aware lease TTL:
/// - `WireLinkClass::LanWifi`: defaults to `35s` and clamps into `20..=45s` (auto-upgrading
///   legacy/wired default `<= 20s` requests over Wi-Fi to `35s` so 2–3s wireless hiccups survive).
/// - `WireLinkClass::EthernetDirect | EthernetSwitch`: preserves `10..=30s` (`20s` default).
pub fn resolve_lease_ttl_for_link(
    link_class: WireLinkClass,
    requested: Option<u64>,
    default_wired: u64,
) -> u64 {
    match link_class {
        WireLinkClass::LanWifi => {
            let target = match requested {
                None => DEFAULT_WIFI_LEASE_TTL_SEC,
                Some(v) if v <= DEFAULT_LEASE_TTL_SEC => DEFAULT_WIFI_LEASE_TTL_SEC,
                Some(v) => v,
            };
            target.clamp(MIN_WIFI_LEASE_TTL_SEC, MAX_WIFI_LEASE_TTL_SEC)
        }
        WireLinkClass::EthernetDirect | WireLinkClass::EthernetSwitch => {
            clamp_lease_ttl_sec(requested.unwrap_or(default_wired))
        }
    }
}

/// Returns the reconnect grace window for a given link class: `20s` for Wi-Fi, `10s` for wired.
pub fn grace_reconnect_window_for_link(link_class: WireLinkClass) -> i64 {
    match link_class {
        WireLinkClass::LanWifi => WIFI_GRACE_RECONNECT_WINDOW_SEC,
        WireLinkClass::EthernetDirect | WireLinkClass::EthernetSwitch => GRACE_RECONNECT_WINDOW_SEC,
    }
}

fn infer_sync_coupling(link_class: WireLinkClass, spec: &WorkUnitSpec) -> SyncCoupling {
    match spec {
        WorkUnitSpec::TrainShard { sync_coupling, .. } => *sync_coupling,
        WorkUnitSpec::TrainPipelineStage { .. } => SyncCoupling::SynchronousWired,
        WorkUnitSpec::TrainEvalOffload { .. } => SyncCoupling::Tier3Offload,
        _ => match link_class {
            WireLinkClass::LanWifi => SyncCoupling::BoundedAsyncWifi,
            WireLinkClass::EthernetDirect | WireLinkClass::EthernetSwitch => {
                SyncCoupling::SynchronousWired
            }
        },
    }
}

fn is_non_loopback_ip(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty()
        && trimmed
            .parse::<IpAddr>()
            .ok()
            .is_some_and(|ip| !ip.is_loopback() && !ip.is_unspecified())
}

fn normalize_machine_name(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

pub(crate) fn canonical_machine_slug(node_id: &str, host_name: &str) -> String {
    let raw = if !host_name.trim().is_empty() {
        host_name.trim().to_ascii_lowercase()
    } else {
        let lower = node_id.trim().to_ascii_lowercase();
        lower
            .strip_prefix("node-")
            .or_else(|| lower.strip_prefix("host-"))
            .unwrap_or(&lower)
            .to_string()
    };
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect()
}

/// Resolves the canonical, node-rename-invariant device slot identity used by BOTH
/// `upsert_heartbeat_with_route` and `is_same_physical_machine`.
///
/// - Ignores default single-GPU echoes where `device_slot_id == node_id` so renaming a single-GPU
///   worker still evicts its stale lease.
/// - Strips a leading `{node_id}:` prefix (e.g. `node-old:gpu0` -> `gpu0`) so multi-GPU slot
///   identity stays stable across node renames while keeping distinct GPUs (`gpu0` vs `gpu1`)
///   strictly separated even on the same IP or blank `host_name`.
fn normalize_device_slot_token(node_id: &str, raw_slot: &str) -> Option<String> {
    let node_id = node_id.trim();
    let raw_slot = raw_slot.trim();
    if raw_slot.is_empty() || (!node_id.is_empty() && raw_slot.eq_ignore_ascii_case(node_id)) {
        return None;
    }
    let stripped = if !node_id.is_empty()
        && raw_slot.len() > node_id.len() + 1
        && raw_slot[..node_id.len()].eq_ignore_ascii_case(node_id)
        && raw_slot.as_bytes()[node_id.len()] == b':'
    {
        raw_slot[node_id.len() + 1..].trim()
    } else {
        raw_slot
    };
    if stripped.is_empty() {
        None
    } else {
        Some(stripped.to_ascii_lowercase())
    }
}

fn resolve_device_slot_identity(cap: &ClusterNodeCapability) -> Option<String> {
    normalize_device_slot_token(&cap.node_id, &cap.device_slot_id)
        .or_else(|| cap.gpu_device_index.map(|i| format!("gpu{i}")))
}

fn resolve_record_device_slot_identity(rec: &ClusterLeaseRecord) -> Option<String> {
    rec.device_slot_id
        .as_deref()
        .and_then(|s| normalize_device_slot_token(&rec.node_id, s))
        .or_else(|| resolve_device_slot_identity(&rec.capability))
}

fn is_same_physical_machine(
    existing: &ClusterLeaseRecord,
    incoming: &ClusterNodeCapability,
    now: DateTime<Utc>,
) -> bool {
    let ex_id = existing.node_id.trim();
    let in_id = incoming.node_id.trim();
    if !ex_id.is_empty() && ex_id.eq_ignore_ascii_case(in_id) {
        return true;
    }

    // Distinct GPU device slots / indices on the same physical host or shared IP MUST coexist
    // as separate leases regardless of whether `host_name` matches or is blank.
    if existing.capability.gpu_device_index.is_some()
        && incoming.gpu_device_index.is_some()
        && existing.capability.gpu_device_index != incoming.gpu_device_index
    {
        return false;
    }
    let ex_slot = resolve_record_device_slot_identity(existing);
    let in_slot = resolve_device_slot_identity(incoming);
    if ex_slot != in_slot {
        return false;
    }

    let ex_host = normalize_machine_name(&existing.capability.host_name);
    let in_host = normalize_machine_name(&incoming.host_name);
    if !ex_host.is_empty() && !in_host.is_empty() && ex_host == in_host {
        return true;
    }

    let ex_slug = canonical_machine_slug(ex_id, &existing.capability.host_name);
    let in_slug = canonical_machine_slug(in_id, &incoming.host_name);
    if !ex_slug.is_empty() && !in_slug.is_empty() && ex_slug == in_slug {
        return true;
    }

    let ex_ip = existing.capability.preferred_ip.trim();
    let in_ip = incoming.preferred_ip.trim();
    let same_lan_ip = is_non_loopback_ip(ex_ip) && is_non_loopback_ip(in_ip) && ex_ip == in_ip;
    if same_lan_ip
        && (ex_host.is_empty()
            || in_host.is_empty()
            || existing.lease_state != LeaseState::Active
            || existing.expires_utc <= now
            || (existing.capability.role.eq_ignore_ascii_case(&incoming.role)
                && existing.capability.vram_total_mb == incoming.vram_total_mb))
    {
        return true;
    }

    false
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

type GraceAssignmentEntry = (
    DateTime<Utc>,
    WireLinkClass,
    TrainingTier,
    InferenceRole,
    Option<String>,
    WorkUnitSpec,
);

/// Authoritative `:11438` Cluster Lease Registry.
/// Tracks every node's live capability, link-aware lease TTL (`10..=30s` wired, `20..=45s` Wi-Fi),
/// `cluster_epoch` fencing, assigned `WorkUnitSpec`, and broadcasts `TopologyChangedEvent`s on every state transition.
pub struct ClusterLeaseRegistry {
    leases: Mutex<BTreeMap<String, ClusterLeaseRecord>>,
    grace_assignments: Mutex<BTreeMap<String, GraceAssignmentEntry>>,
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
            grace_assignments: Mutex::new(BTreeMap::new()),
            cluster_epoch: AtomicU64::new(1),
            default_lease_ttl_sec: AtomicU64::new(clamp_lease_ttl_sec(default_lease_ttl_sec)),
            events_tx,
            cluster_errors: Mutex::new(Vec::new()),
        }
    }

    pub fn clear_grace_assignments(&self) {
        self.grace_assignments
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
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
    /// - Otherwise renews `LeaseState::Active` for `clamp(ttl_sec, 10..=30)` seconds.
    pub fn upsert_heartbeat(
        &self,
        now: DateTime<Utc>,
        cap: ClusterNodeCapability,
        requested_epoch: Option<u64>,
        requested_ttl_sec: Option<u64>,
    ) -> Result<ClusterLeaseRecord, LeaseFenceError> {
        self.upsert_heartbeat_with_route(now, cap, requested_epoch, requested_ttl_sec, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_heartbeat_with_route(
        &self,
        now: DateTime<Utc>,
        mut cap: ClusterNodeCapability,
        requested_epoch: Option<u64>,
        requested_ttl_sec: Option<u64>,
        observed_peer_ip: Option<String>,
        coordinator_route_ip: Option<String>,
        last_rtt_ms: Option<f64>,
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

        let effective_link_class = cap.link_class;
        let ttl_sec = resolve_lease_ttl_for_link(
            effective_link_class,
            requested_ttl_sec,
            self.default_lease_ttl_sec(),
        );
        cap.last_heartbeat_utc = now;
        let device_slot_id = resolve_device_slot_identity(&cap);

        if let Some(ref err_msg) = cap.worker_error {
            if !err_msg.trim().is_empty() {
                self.record_error(&cap.node_id, "worker_error", err_msg, now);
            }
        } else {
            self.clear_node_errors(&cap.node_id);
        }

        let (record, event_opt, pruned_ids) = {
            let mut map = self.leases.lock().unwrap_or_else(|e| e.into_inner());
            let mut grace = self
                .grace_assignments
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            grace.retain(|_, (exp_at, lc, _, _, _, _)| {
                (now - *exp_at).num_seconds() <= grace_reconnect_window_for_link(*lc)
            });

            let pruned_ids: Vec<String> = map
                .iter()
                .filter(|(k, rec)| {
                    k.as_str() != cap.node_id.as_str()
                        && is_same_physical_machine(rec, &cap, now)
                })
                .map(|(k, _)| k.clone())
                .collect();
            for stale_id in &pruned_ids {
                map.remove(stale_id);
                grace.remove(stale_id);
            }
            let prev = map.get(&cap.node_id).cloned();

            if !cap.contribute_hardware || !cap.online {
                grace.remove(&cap.node_id);
                let rec = ClusterLeaseRecord {
                    node_id: cap.node_id.clone(),
                    lease_state: LeaseState::OptedOut,
                    cluster_epoch: cur_epoch,
                    issued_utc: now,
                    expires_utc: now,
                    lease_ttl_sec: ttl_sec,
                    effective_link_class,
                    sync_coupling: infer_sync_coupling(effective_link_class, &WorkUnitSpec::Standby),
                    assigned_training_tier: TrainingTier::SoloExcluded,
                    assigned_inference_role: InferenceRole::Offline,
                    active_work_unit_id: None,
                    assigned_work_unit: WorkUnitSpec::Standby,
                    observed_peer_ip: observed_peer_ip.or_else(|| prev.as_ref().and_then(|p| p.observed_peer_ip.clone())),
                    coordinator_route_ip: coordinator_route_ip.or_else(|| prev.as_ref().and_then(|p| p.coordinator_route_ip.clone())),
                    last_rtt_ms: last_rtt_ms.or_else(|| prev.as_ref().and_then(|p| p.last_rtt_ms)),
                    device_slot_id,
                    consecutive_healthy_heartbeats: 0,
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
                (rec, ev, pruned_ids)
            } else {
                let was_active = prev
                    .as_ref()
                    .is_some_and(|p| p.lease_state == LeaseState::Active);
                let grace_restore = if matches!(prev.as_ref().map(|p| p.lease_state), Some(LeaseState::Expired)) {
                    grace.remove(&cap.node_id)
                } else {
                    grace.remove(&cap.node_id);
                    None
                };
                let (tier, inf_role, work_id, work_unit) = match (prev.as_ref(), grace_restore) {
                    (Some(p), _) if p.lease_state == LeaseState::Active => (
                        p.assigned_training_tier,
                        p.assigned_inference_role,
                        p.active_work_unit_id.clone(),
                        p.assigned_work_unit.clone(),
                    ),
                    (_, Some((_, _, gt, gi, gid, gw))) => (gt, gi, gid, gw),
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

                let sync_coupling = infer_sync_coupling(effective_link_class, &work_unit);
                let next_healthy_streak = if was_active {
                    prev.as_ref()
                        .map(|p| p.consecutive_healthy_heartbeats.saturating_add(1))
                        .unwrap_or(1)
                } else {
                    1
                };
                let rec = ClusterLeaseRecord {
                    node_id: cap.node_id.clone(),
                    lease_state: LeaseState::Active,
                    cluster_epoch: cur_epoch,
                    issued_utc: now,
                    expires_utc: now + ChronoDuration::seconds(ttl_sec as i64),
                    lease_ttl_sec: ttl_sec,
                    effective_link_class,
                    sync_coupling,
                    assigned_training_tier: tier,
                    assigned_inference_role: inf_role,
                    active_work_unit_id: work_id,
                    assigned_work_unit: work_unit,
                    observed_peer_ip: observed_peer_ip.or_else(|| prev.as_ref().and_then(|p| p.observed_peer_ip.clone())),
                    coordinator_route_ip: coordinator_route_ip.or_else(|| prev.as_ref().and_then(|p| p.coordinator_route_ip.clone())),
                    last_rtt_ms: last_rtt_ms.or_else(|| prev.as_ref().and_then(|p| p.last_rtt_ms)),
                    device_slot_id,
                    consecutive_healthy_heartbeats: next_healthy_streak,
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
                (rec, ev, pruned_ids)
            }
        };

        for stale_id in &pruned_ids {
            self.clear_node_errors(stale_id);
        }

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
            self.grace_assignments
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(node_id);
            if let Some(rec) = map.get_mut(node_id) {
                rec.lease_state = LeaseState::OptedOut;
                rec.expires_utc = now;
                rec.assigned_training_tier = TrainingTier::SoloExcluded;
                rec.assigned_inference_role = InferenceRole::Offline;
                rec.active_work_unit_id = None;
                rec.assigned_work_unit = WorkUnitSpec::Standby;
                rec.consecutive_healthy_heartbeats = 0;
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
        rec.sync_coupling = infer_sync_coupling(rec.effective_link_class, &spec);
        rec.assigned_work_unit = spec;
        Some(rec.clone())
    }

    /// Returns the earliest `expires_utc` among all `Active` or `Draining` leases so the
    /// coordinator reaper can sleep precisely until the next deadline instead of polling at 4 Hz.
    pub fn next_expiry_utc(&self) -> Option<DateTime<Utc>> {
        let map = self.leases.lock().unwrap_or_else(|e| e.into_inner());
        map.values()
            .filter(|rec| matches!(rec.lease_state, LeaseState::Active | LeaseState::Draining))
            .map(|rec| rec.expires_utc)
            .min()
    }

    /// Scans all leases and expires any `Active` or `Draining` lease with `expires_utc <= now`.
    /// Returns the list of newly expired `node_id`s and broadcasts `TopologyChangedEvent::NodeExpired`.
    pub fn reap_expired(&self, now: DateTime<Utc>) -> Vec<String> {
        let cur_epoch = self.current_epoch();
        let mut expired_ids = Vec::new();
        {
            let mut map = self.leases.lock().unwrap_or_else(|e| e.into_inner());
            let mut grace = self
                .grace_assignments
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            grace.retain(|_, (exp_at, lc, _, _, _, _)| {
                (now - *exp_at).num_seconds() <= grace_reconnect_window_for_link(*lc)
            });
            for (node_id, rec) in map.iter_mut() {
                if matches!(rec.lease_state, LeaseState::Active | LeaseState::Draining)
                    && rec.expires_utc <= now
                {
                    if matches!(
                        rec.assigned_work_unit,
                        WorkUnitSpec::TrainShard { .. }
                            | WorkUnitSpec::TrainPipelineStage { .. }
                            | WorkUnitSpec::TrainEvalOffload { .. }
                            | WorkUnitSpec::ContainerTrainWorker { .. }
                            | WorkUnitSpec::RpcBackbone { .. }
                            | WorkUnitSpec::SlotWorker { .. }
                            | WorkUnitSpec::DraftHelper { .. }
                    ) {
                        grace.insert(
                            node_id.clone(),
                            (
                                now,
                                rec.effective_link_class,
                                rec.assigned_training_tier,
                                rec.assigned_inference_role,
                                rec.active_work_unit_id.clone(),
                                rec.assigned_work_unit.clone(),
                            ),
                        );
                    }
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
        engine_bundle_version: Option<String>,
        desired_model_digest: Option<String>,
        desired_model_tag: Option<String>,
    ) -> HeartbeatDirective {
        self.build_directive_with_url(
            rec,
            training_bundle_version,
            engine_bundle_version,
            desired_model_digest,
            desired_model_tag,
            rec.coordinator_route_ip
                .as_deref()
                .filter(|ip| !ip.trim().is_empty())
                .map(|ip| format!("http://{}:{DEFAULT_CLUSTER_DAEMON_PORT}", ip.trim())),
        )
    }

    pub fn build_directive_with_url(
        &self,
        rec: &ClusterLeaseRecord,
        training_bundle_version: Option<String>,
        engine_bundle_version: Option<String>,
        desired_model_digest: Option<String>,
        desired_model_tag: Option<String>,
        coordinator_base_url: Option<String>,
    ) -> HeartbeatDirective {
        self.build_directive_with_endpoints(
            rec,
            training_bundle_version,
            engine_bundle_version,
            desired_model_digest,
            desired_model_tag,
            coordinator_base_url,
            Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_directive_with_endpoints(
        &self,
        rec: &ClusterLeaseRecord,
        training_bundle_version: Option<String>,
        engine_bundle_version: Option<String>,
        desired_model_digest: Option<String>,
        desired_model_tag: Option<String>,
        coordinator_base_url: Option<String>,
        mut coordinator_endpoints: Vec<String>,
    ) -> HeartbeatDirective {
        if let Some(ref base) = coordinator_base_url {
            let trimmed = base.trim().trim_end_matches('/').to_string();
            if !trimmed.is_empty()
                && !coordinator_endpoints
                    .iter()
                    .any(|e| e.eq_ignore_ascii_case(&trimmed))
            {
                coordinator_endpoints.insert(0, trimmed);
            }
        }
        let preferred_delta_format = match rec.effective_link_class {
            WireLinkClass::LanWifi => {
                if rec.capability.supported_delta_formats.is_empty()
                    || rec
                        .capability
                        .supported_delta_formats
                        .iter()
                        .any(|f| f.eq_ignore_ascii_case("safetensors+zstd"))
                {
                    Some("safetensors+zstd".to_string())
                } else {
                    Some("safetensors".to_string())
                }
            }
            WireLinkClass::EthernetDirect | WireLinkClass::EthernetSwitch => {
                Some("safetensors".to_string())
            }
        };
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
            engine_bundle_version,
            desired_model_digest,
            desired_model_tag,
            coordinator_base_url,
            coordinator_endpoints,
            observed_peer_ip: rec.observed_peer_ip.clone(),
            effective_link_class: Some(rec.effective_link_class),
            preferred_delta_format,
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

/// Spawns the `250ms` Tokio reaper task for `ClusterLeaseRegistry` (test helper only;
/// production cluster daemon runs a single deadline-driven reaper in `supervisor`).
#[cfg(test)]
pub fn spawn_lease_reaper(registry: std::sync::Arc<ClusterLeaseRegistry>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(REAPER_INTERVAL_MS));
        loop {
            interval.tick().await;
            let _ = registry.reap_expired(Utc::now());
        }
    })
}

fn shared_wake_client() -> &'static reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(1))
            .timeout(Duration::from_secs(2))
            .tcp_nodelay(true)
            .no_proxy()
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .pool_max_idle_per_host(8)
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

/// Best-effort async preemption hint (`POST /oflo/cluster/worker/wake`) to a worker's `:11438` endpoint.
/// Uses a 2s client timeout so LAN peers wake within `<200ms` without spurious TCP connect timeouts.
pub async fn send_worker_wake(
    worker_ip: &str,
    worker_port: u16,
    auth_token: &str,
    cluster_epoch: u64,
    reason: &str,
) -> bool {
    let url = format!("http://{worker_ip}:{worker_port}/oflo/cluster/worker/wake");
    let mut req = shared_wake_client().post(&url).json(&serde_json::json!({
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
    use std::sync::Arc;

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
            rpc_server_ready: true,
            worker_phase: WorkerPhase::Ready,
            ..ClusterNodeCapability::default()
        }
    }

    #[test]
    fn lease_ttl_clamps_10_to_30_and_enforces_epoch_409_fencing() {
        let reg = ClusterLeaseRegistry::new(20);
        assert_eq!(clamp_lease_ttl_sec(1), 10);
        assert_eq!(clamp_lease_ttl_sec(20), 20);
        assert_eq!(clamp_lease_ttl_sec(90), 30);

        let now = Utc::now();
        let rec = reg
            .upsert_heartbeat(now, make_cap("w1", true), Some(1), Some(60))
            .expect("heartbeat ok");
        assert_eq!(rec.lease_state, LeaseState::Active);
        assert_eq!(rec.lease_ttl_sec, 30);
        assert_eq!(rec.expires_utc, now + ChronoDuration::seconds(30));
        assert_eq!(rec.consecutive_healthy_heartbeats, 1);
        assert!(!rec.is_promoted_for_placement(), "1st heartbeat must require 2-heartbeat promotion hysteresis");

        let rec2 = reg
            .upsert_heartbeat(now + ChronoDuration::seconds(3), make_cap("w1", true), Some(1), Some(20))
            .expect("2nd heartbeat ok");
        assert_eq!(rec2.consecutive_healthy_heartbeats, 2);
        assert!(rec2.is_promoted_for_placement(), "2nd consecutive healthy heartbeat must promote node");

        let next_epoch = reg.advance_epoch();
        assert_eq!(next_epoch, 2);

        // Stale epoch 1 must be fenced with LeaseFenceError (HTTP 409)
        let err = reg
            .upsert_heartbeat(now, make_cap("w1", true), Some(1), Some(20))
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
        let reg = Arc::new(ClusterLeaseRegistry::new(10));
        let mut rx = reg.subscribe();
        let now = Utc::now();

        // Insert a lease that expires in 400ms by backdating issued time (10s TTL - 9600ms = 400ms)
        let _ = reg
            .upsert_heartbeat(
                now - ChronoDuration::milliseconds(9600),
                make_cap("fast-drop", true),
                None,
                Some(10),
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

    #[test]
    fn reconnect_same_machine_under_different_node_id_prunes_stale_duplicate_lease() {
        let reg = ClusterLeaseRegistry::new(12);
        let t0 = Utc::now();

        // Initial connection under raw uppercase machine name
        let mut c1 = make_cap("DESKTOP-UG77E1I", true);
        c1.host_name = "DESKTOP-UG77E1I".to_string();
        c1.preferred_ip = "192.168.1.99".to_string();
        c1.worker_error = Some("transient_startup_warn".to_string());
        reg.upsert_heartbeat(t0, c1, None, Some(12)).unwrap();
        assert_eq!(reg.all_leases().len(), 1);
        assert_eq!(reg.cluster_errors().len(), 1);

        // Same physical PC reconnects under canonical `node-desktop-ug77e1i`
        let mut c2 = make_cap("node-desktop-ug77e1i", true);
        c2.host_name = "DESKTOP-UG77E1I".to_string();
        c2.preferred_ip = "192.168.1.99".to_string();
        let rec2 = reg
            .upsert_heartbeat(t0 + ChronoDuration::seconds(2), c2, None, Some(12))
            .unwrap();
        assert_eq!(reg.all_leases().len(), 1);
        assert_eq!(reg.active_leases(t0 + ChronoDuration::seconds(2)).len(), 1);
        assert!(reg.get_lease("DESKTOP-UG77E1I").is_none());
        assert!(reg.get_lease("node-desktop-ug77e1i").is_some());
        assert!(
            reg.cluster_errors().is_empty(),
            "stale errors on pruned node_id must be cleared"
        );

        // Same physical PC switches NIC IP but keeps case-insensitive host_name
        let mut c3 = make_cap("host-desktop-ug77e1i", true);
        c3.host_name = "desktop-ug77e1i".to_string();
        c3.preferred_ip = "169.254.10.2".to_string();
        reg.upsert_heartbeat(t0 + ChronoDuration::seconds(4), c3, None, Some(12))
            .unwrap();
        assert_eq!(reg.all_leases().len(), 1);
        assert!(reg.get_lease("node-desktop-ug77e1i").is_none());
        assert!(reg.get_lease("host-desktop-ug77e1i").is_some());

        // Same IP reconnect with blank host_name under renamed node_id still prunes stale entry
        let mut c4 = make_cap("worker-renamed", true);
        c4.host_name = String::new();
        c4.preferred_ip = "169.254.10.2".to_string();
        let rec4 = reg
            .upsert_heartbeat(t0 + ChronoDuration::seconds(6), c4, None, Some(12))
            .unwrap();
        assert_eq!(reg.all_leases().len(), 1);
        assert!(reg.get_lease("host-desktop-ug77e1i").is_none());
        assert!(reg.get_lease("worker-renamed").is_some());

        // Distinct second physical PC must NOT be pruned
        let mut other = make_cap("node-other-rig", true);
        other.host_name = "OTHER-RIG".to_string();
        other.preferred_ip = "192.168.1.105".to_string();
        reg.upsert_heartbeat(t0 + ChronoDuration::seconds(7), other, None, Some(12))
            .unwrap();
        assert_eq!(reg.all_leases().len(), 2);

        // Verify build_directive forwards engine_bundle_version
        let dir = reg.build_directive(
            &rec4,
            Some("train-sha".to_string()),
            Some("engine-sha".to_string()),
            Some("model-digest".to_string()),
            Some("qwen:q4".to_string()),
        );
        assert_eq!(dir.training_bundle_version.as_deref(), Some("train-sha"));
        assert_eq!(dir.engine_bundle_version.as_deref(), Some("engine-sha"));
        assert_eq!(rec2.node_id, "node-desktop-ug77e1i");
    }

    #[test]
    fn wifi_lease_ttl_35s_survives_25s_while_wired_20s_expires_at_21s_and_20s_wifi_grace() {
        // Link-aware lease TTLs: Wired 20s (10..=30s), Wi-Fi 35s (20..=45s)
        assert_eq!(MIN_LEASE_TTL_SEC, 10);
        assert_eq!(DEFAULT_LEASE_TTL_SEC, 20);
        assert_eq!(MAX_LEASE_TTL_SEC, 30);
        assert_eq!(clamp_lease_ttl_sec(40), 30);

        // Link-class TTL resolution: Wi-Fi 35s (20..=45s), Wired 10..=30s
        assert_eq!(resolve_lease_ttl_for_link(WireLinkClass::LanWifi, None, 20), 35);
        assert_eq!(resolve_lease_ttl_for_link(WireLinkClass::LanWifi, Some(12), 20), 35);
        assert_eq!(resolve_lease_ttl_for_link(WireLinkClass::LanWifi, Some(28), 20), 28);
        assert_eq!(resolve_lease_ttl_for_link(WireLinkClass::LanWifi, Some(60), 20), 45);
        assert_eq!(resolve_lease_ttl_for_link(WireLinkClass::EthernetDirect, None, 20), 20);
        assert_eq!(resolve_lease_ttl_for_link(WireLinkClass::EthernetDirect, Some(40), 20), 30);
        assert_eq!(resolve_lease_ttl_for_link(WireLinkClass::EthernetSwitch, Some(4), 20), 10);
        assert_eq!(grace_reconnect_window_for_link(WireLinkClass::LanWifi), 20);
        assert_eq!(grace_reconnect_window_for_link(WireLinkClass::EthernetDirect), 10);

        let reg = ClusterLeaseRegistry::new(20);
        let t0 = Utc::now();

        let wired_cap = make_cap("wired-peer", true);
        let mut wifi_cap = make_cap("wifi-peer", true);
        wifi_cap.link_class = WireLinkClass::LanWifi;
        wifi_cap.preferred_ip = "192.168.1.44".to_string();

        let wired_rec = reg.upsert_heartbeat(t0, wired_cap.clone(), None, Some(20)).unwrap();
        let wifi_rec = reg.upsert_heartbeat(t0, wifi_cap.clone(), None, Some(20)).unwrap();
        assert_eq!(wired_rec.lease_ttl_sec, 20);
        assert_eq!(wired_rec.effective_link_class, WireLinkClass::EthernetDirect);
        assert_eq!(wired_rec.sync_coupling, SyncCoupling::SynchronousWired);
        assert_eq!(wifi_rec.lease_ttl_sec, 35);
        assert_eq!(wifi_rec.effective_link_class, WireLinkClass::LanWifi);
        assert_eq!(wifi_rec.sync_coupling, SyncCoupling::BoundedAsyncWifi);

        // Assign active work units to test grace reconnect restoration
        let wu = WorkUnitSpec::TrainEvalOffload {
            session_id: "s-grace".into(),
            round: 1,
            base_model_tag: "qwen:q4".into(),
            base_model_digest: "d1".into(),
            task_kinds: vec!["anchor_eval".into()],
            checkpoint_round: None,
            checkpoint_sha256: None,
            gpu_device_index: None,
            coordinator_base_url: Some("http://192.168.1.10:11438".into()),
        };
        reg.assign_work_unit("wired-peer", TrainingTier::FullGpu, InferenceRole::Offline, Some("w1".into()), wu.clone());
        reg.assign_work_unit("wifi-peer", TrainingTier::FullGpu, InferenceRole::Offline, Some("w2".into()), wu.clone());

        // At t0 + 21s: wired lease (20s) expires, Wi-Fi lease (35s) stays Active!
        let exp_21 = reg.reap_expired(t0 + ChronoDuration::seconds(21));
        assert_eq!(exp_21, vec!["wired-peer".to_string()]);
        assert_eq!(reg.get_lease("wired-peer").unwrap().lease_state, LeaseState::Expired);
        assert_eq!(reg.get_lease("wifi-peer").unwrap().lease_state, LeaseState::Active);

        // At t0 + 28s: Wi-Fi lease still survives 28s silence!
        assert!(reg.reap_expired(t0 + ChronoDuration::seconds(28)).is_empty());
        assert_eq!(reg.active_leases(t0 + ChronoDuration::seconds(28)).len(), 1);

        // At t0 + 35s: Wi-Fi lease expires into 20s grace window.
        let exp_35 = reg.reap_expired(t0 + ChronoDuration::seconds(35));
        assert_eq!(exp_35, vec!["wifi-peer".to_string()]);

        // Wired reconnects at t0 + 35s (14s after its expiry at t0+21s > 10s wired grace) -> Standby
        let wired_rejoined = reg.upsert_heartbeat(t0 + ChronoDuration::seconds(35), wired_cap, None, Some(20)).unwrap();
        assert_eq!(wired_rejoined.assigned_work_unit, WorkUnitSpec::Standby);

        // Wi-Fi reconnects at t0 + 50s (15s after its expiry at t0+35s <= 20s Wi-Fi grace) -> work unit preserved!
        let wifi_rejoined = reg.upsert_heartbeat(t0 + ChronoDuration::seconds(50), wifi_cap, None, None).unwrap();
        assert_eq!(wifi_rejoined.assigned_work_unit, wu);

        // HeartbeatDirective emits coordinatorBaseUrl, effectiveLinkClass, and preferredDeltaFormat
        let dir = reg.build_directive_with_url(
            &wifi_rejoined,
            None,
            None,
            None,
            None,
            Some("http://192.168.1.10:11438".into()),
        );
        assert_eq!(dir.coordinator_base_url.as_deref(), Some("http://192.168.1.10:11438"));
        assert_eq!(dir.effective_link_class, Some(WireLinkClass::LanWifi));
        assert_eq!(dir.preferred_delta_format.as_deref(), Some("safetensors+zstd"));
        assert_eq!(dir.lease_ttl_sec, 35);
    }

    #[test]
    fn multi_gpu_siblings_on_same_ip_coexist_while_renamed_nodes_evict_stale_leases() {
        let reg = ClusterLeaseRegistry::new(12);
        let t0 = Utc::now();

        // Two multi-GPU sibling workers on the SAME IP (even with blank host_name and identical VRAM/role)
        // must coexist without evicting each other.
        let mut gpu0 = make_cap("rig-gpu0", true);
        gpu0.host_name = String::new();
        gpu0.preferred_ip = "192.168.1.77".to_string();
        gpu0.gpu_device_index = Some(0);
        gpu0.device_slot_id = "rig-gpu0:gpu0".to_string();

        let mut gpu1 = make_cap("rig-gpu1", true);
        gpu1.host_name = String::new();
        gpu1.preferred_ip = "192.168.1.77".to_string();
        gpu1.gpu_device_index = Some(1);
        gpu1.device_slot_id = "rig-gpu1:gpu1".to_string();

        reg.upsert_heartbeat(t0, gpu0, None, Some(12)).unwrap();
        reg.upsert_heartbeat(t0 + ChronoDuration::seconds(1), gpu1, None, Some(12))
            .unwrap();
        assert_eq!(reg.all_leases().len(), 2);
        assert!(reg.get_lease("rig-gpu0").is_some());
        assert!(reg.get_lease("rig-gpu1").is_some());

        // Renaming gpu0 (same IP + same slot gpu0) evicts stale rig-gpu0 while preserving rig-gpu1.
        let mut gpu0_renamed = make_cap("node-rig-gpu0-v2", true);
        gpu0_renamed.host_name = String::new();
        gpu0_renamed.preferred_ip = "192.168.1.77".to_string();
        gpu0_renamed.gpu_device_index = Some(0);
        gpu0_renamed.device_slot_id = "node-rig-gpu0-v2:gpu0".to_string();
        reg.upsert_heartbeat(t0 + ChronoDuration::seconds(2), gpu0_renamed, None, Some(12))
            .unwrap();
        assert_eq!(reg.all_leases().len(), 2);
        assert!(reg.get_lease("rig-gpu0").is_none());
        assert!(reg.get_lease("node-rig-gpu0-v2").is_some());
        assert!(reg.get_lease("rig-gpu1").is_some());

        // Single-GPU WorkerAgent echoing device_slot_id == node_id must still evict stale lease on rename.
        let mut single_old = make_cap("DESKTOP-OLD", true);
        single_old.host_name = "WORKSTATION-A".to_string();
        single_old.preferred_ip = "192.168.1.88".to_string();
        single_old.gpu_device_index = None;
        single_old.device_slot_id = "DESKTOP-OLD".to_string();
        reg.upsert_heartbeat(t0 + ChronoDuration::seconds(3), single_old, None, Some(12))
            .unwrap();

        let mut single_new = make_cap("node-workstation-a", true);
        single_new.host_name = "WORKSTATION-A".to_string();
        single_new.preferred_ip = "192.168.1.88".to_string();
        single_new.gpu_device_index = None;
        single_new.device_slot_id = "node-workstation-a".to_string();
        reg.upsert_heartbeat(t0 + ChronoDuration::seconds(4), single_new, None, Some(12))
            .unwrap();

        assert!(reg.get_lease("DESKTOP-OLD").is_none());
        assert!(reg.get_lease("node-workstation-a").is_some());
        assert_eq!(reg.all_leases().len(), 3);
    }
}
