//! Epoch-fenced peer failover state machine (`PeerFailoverStateMachine`).
//!
//! Manages remote stage peer liveness transitions:
//! `Healthy -> Suspect -> Draining -> FailedOver -> Reconnecting -> Healthy`
//!
//! Guarantees:
//! - Monotonic `cluster_epoch` fencing: any frame with `frame_epoch < current_epoch` is dropped
//!   with `ProtocolError::StaleEpoch` and counted in `stale_epoch_drops`.
//! - Local-shard-availability guard: NEVER promotes local fallback if `local_shards_available`
//!   is `false` (returns `FailoverAction::PauseAndAwaitReconnect` instead of crashing on
//!   missing local weight shards).

use crate::protocol::ProtocolError;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

/// Peer liveness and failover lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PeerHealthState {
    /// Peer is actively serving stage hops and acknowledging heartbeats.
    Healthy,
    /// First heartbeat/transport anomaly detected; probing before draining.
    Suspect,
    /// Peer exceeded suspect threshold; draining in-flight frames and fencing epoch.
    Draining,
    /// Local fallback promoted after confirming local shards are available.
    FailedOver,
    /// Peer is unavailable (or recovering from `FailedOver`); awaiting reconnect & re-plan.
    Reconnecting,
}

/// Action emitted by [`PeerFailoverStateMachine`] on state transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FailoverAction {
    /// Peer is healthy; continue dispatching remote stage hops.
    ContinueRemote,
    /// Peer is suspect; send an immediate `OpKind::Heartbeat` probe.
    ProbePeer,
    /// Peer is draining; stop submitting new micro-batches and await/abort in-flight frames.
    DrainInflight,
    /// Local shards are verified present; promote local execution with a bumped `cluster_epoch`
    /// and roll back KV/SSM state to `rollback_kv_len` / `ssm_snapshot_slot`.
    PromoteLocalFallback {
        new_epoch: u64,
        rollback_kv_len: u32,
        ssm_snapshot_slot: u16,
    },
    /// Local shards are NOT available on this node; refuse unsafe local promotion and pause
    /// until the remote peer reconnects.
    PauseAndAwaitReconnect { reason: String },
    /// Remote peer reconnected and passed handshake; re-load stage plan under `new_epoch`.
    RestoreRemoteStage { new_epoch: u64 },
    /// Incoming frame carries a stale `cluster_epoch` and must be dropped.
    DropStaleFrame { got_epoch: u64, active_epoch: u64 },
}

/// Configuration for [`PeerFailoverStateMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerFailoverConfig {
    /// Consecutive failures before moving `Healthy -> Suspect` (default `1`).
    pub suspect_failure_threshold: u32,
    /// Consecutive failures before moving `Suspect -> Draining` (default `2`).
    pub drain_failure_threshold: u32,
    /// Heartbeat silence timeout before flagging `Suspect` (default `1500 ms`).
    pub heartbeat_timeout: Duration,
    /// Minimum reconnect probe backoff (default `500 ms`).
    pub reconnect_backoff_min: Duration,
    /// Maximum reconnect probe backoff (default `10 s`).
    pub reconnect_backoff_max: Duration,
}

impl Default for PeerFailoverConfig {
    fn default() -> Self {
        Self {
            suspect_failure_threshold: 1,
            drain_failure_threshold: 2,
            heartbeat_timeout: Duration::from_millis(1500),
            reconnect_backoff_min: Duration::from_millis(500),
            reconnect_backoff_max: Duration::from_secs(10),
        }
    }
}

/// Serializable diagnostic snapshot of a [`PeerFailoverStateMachine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PeerFailoverSnapshot {
    pub peer_id: String,
    pub state: PeerHealthState,
    pub cluster_epoch: u64,
    pub local_shards_available: bool,
    pub consecutive_failures: u32,
    pub stale_epoch_drops: u64,
    pub failover_count: u64,
    pub reconnect_count: u64,
}

/// Deterministic, epoch-fenced failover state machine for a single remote OFRP v2 stage peer.
pub struct PeerFailoverStateMachine {
    peer_id: String,
    state: PeerHealthState,
    cluster_epoch: u64,
    local_shards_available: bool,
    config: PeerFailoverConfig,
    consecutive_failures: u32,
    stale_epoch_drops: u64,
    failover_count: u64,
    reconnect_count: u64,
    last_heartbeat_ok: Option<Instant>,
    reconnect_attempts: u32,
}

impl PeerFailoverStateMachine {
    pub fn new(
        peer_id: impl Into<String>,
        initial_epoch: u64,
        local_shards_available: bool,
        config: PeerFailoverConfig,
    ) -> Self {
        Self {
            peer_id: peer_id.into(),
            state: PeerHealthState::Healthy,
            cluster_epoch: initial_epoch.max(1),
            local_shards_available,
            config,
            consecutive_failures: 0,
            stale_epoch_drops: 0,
            failover_count: 0,
            reconnect_count: 0,
            last_heartbeat_ok: Some(Instant::now()),
            reconnect_attempts: 0,
        }
    }

    pub fn peer_id(&self) -> &str {
        &self.peer_id
    }

    pub fn state(&self) -> PeerHealthState {
        self.state
    }

    pub fn cluster_epoch(&self) -> u64 {
        self.cluster_epoch
    }

    pub fn local_shards_available(&self) -> bool {
        self.local_shards_available
    }

    /// Updates whether the coordinator has all required model shards locally to serve fallback.
    pub fn set_local_shards_available(&mut self, available: bool) {
        self.local_shards_available = available;
    }

    /// Monotonically bumps `cluster_epoch` to fence any late frames from a prior epoch.
    pub fn bump_epoch(&mut self) -> u64 {
        self.cluster_epoch = self.cluster_epoch.saturating_add(1);
        self.cluster_epoch
    }

    /// Enforces `frame_epoch >= self.cluster_epoch`. Stale frames are rejected with
    /// `ProtocolError::StaleEpoch` and counted in `stale_epoch_drops`.
    pub fn validate_frame_epoch(&mut self, frame_epoch: u64) -> Result<(), ProtocolError> {
        if frame_epoch < self.cluster_epoch {
            self.stale_epoch_drops = self.stale_epoch_drops.saturating_add(1);
            return Err(ProtocolError::StaleEpoch {
                got: frame_epoch,
                expected_min: self.cluster_epoch,
            });
        }
        Ok(())
    }

    /// Same as [`Self::validate_frame_epoch`], returning [`FailoverAction::DropStaleFrame`] on mismatch.
    pub fn fence_frame_epoch(&mut self, frame_epoch: u64) -> Option<FailoverAction> {
        if frame_epoch < self.cluster_epoch {
            self.stale_epoch_drops = self.stale_epoch_drops.saturating_add(1);
            Some(FailoverAction::DropStaleFrame {
                got_epoch: frame_epoch,
                active_epoch: self.cluster_epoch,
            })
        } else {
            None
        }
    }

    /// Records a successful `OpKind::Heartbeat` acknowledgment from the peer.
    pub fn record_heartbeat_ok(&mut self, server_epoch: u64, now: Instant) -> FailoverAction {
        if let Some(drop_action) = self.fence_frame_epoch(server_epoch) {
            return drop_action;
        }
        if server_epoch > self.cluster_epoch {
            self.cluster_epoch = server_epoch;
        }
        self.consecutive_failures = 0;
        self.last_heartbeat_ok = Some(now);
        match self.state {
            PeerHealthState::Healthy => FailoverAction::ContinueRemote,
            PeerHealthState::Suspect => {
                self.state = PeerHealthState::Healthy;
                FailoverAction::ContinueRemote
            }
            PeerHealthState::Draining | PeerHealthState::FailedOver => {
                self.state = PeerHealthState::Reconnecting;
                self.reconnect_attempts = 0;
                let new_epoch = self.bump_epoch();
                FailoverAction::RestoreRemoteStage { new_epoch }
            }
            PeerHealthState::Reconnecting => {
                self.state = PeerHealthState::Healthy;
                self.reconnect_count = self.reconnect_count.saturating_add(1);
                self.reconnect_attempts = 0;
                FailoverAction::RestoreRemoteStage {
                    new_epoch: self.cluster_epoch,
                }
            }
        }
    }

    /// Records a transport error or heartbeat timeout, advancing the state machine:
    /// `Healthy -> Suspect -> Draining -> (FailedOver | Reconnecting)`.
    ///
    /// Before promoting `FailedOver`, verifies `self.local_shards_available`. When local shards
    /// are absent, refuses unsafe local promotion and transitions to `Reconnecting` with
    /// [`FailoverAction::PauseAndAwaitReconnect`].
    pub fn record_transport_failure(
        &mut self,
        reason: &str,
        rollback_kv_len: u32,
        ssm_snapshot_slot: u16,
    ) -> FailoverAction {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        match self.state {
            PeerHealthState::Healthy => {
                if self.consecutive_failures >= self.config.suspect_failure_threshold {
                    self.state = PeerHealthState::Suspect;
                    FailoverAction::ProbePeer
                } else {
                    FailoverAction::ContinueRemote
                }
            }
            PeerHealthState::Suspect => {
                if self.consecutive_failures >= self.config.drain_failure_threshold {
                    self.state = PeerHealthState::Draining;
                    FailoverAction::DrainInflight
                } else {
                    FailoverAction::ProbePeer
                }
            }
            PeerHealthState::Draining => {
                self.finalize_drain(reason, rollback_kv_len, ssm_snapshot_slot)
            }
            PeerHealthState::FailedOver => FailoverAction::PromoteLocalFallback {
                new_epoch: self.cluster_epoch,
                rollback_kv_len,
                ssm_snapshot_slot,
            },
            PeerHealthState::Reconnecting => {
                self.reconnect_attempts = self.reconnect_attempts.saturating_add(1);
                FailoverAction::PauseAndAwaitReconnect {
                    reason: format!(
                        "peer '{}' reconnect attempt {} failed: {reason}",
                        self.peer_id, self.reconnect_attempts
                    ),
                }
            }
        }
    }

    /// Completes `Draining` once in-flight frames have been canceled/drained, checking local
    /// shard availability before promoting `FailedOver`.
    pub fn finalize_drain(
        &mut self,
        reason: &str,
        rollback_kv_len: u32,
        ssm_snapshot_slot: u16,
    ) -> FailoverAction {
        let new_epoch = self.bump_epoch();
        if self.local_shards_available {
            self.state = PeerHealthState::FailedOver;
            self.failover_count = self.failover_count.saturating_add(1);
            FailoverAction::PromoteLocalFallback {
                new_epoch,
                rollback_kv_len,
                ssm_snapshot_slot,
            }
        } else {
            self.state = PeerHealthState::Reconnecting;
            self.reconnect_attempts = self.reconnect_attempts.saturating_add(1);
            FailoverAction::PauseAndAwaitReconnect {
                reason: format!(
                    "peer '{}' lost ({reason}) and local shards are unavailable; refusing unsafe local fallback",
                    self.peer_id
                ),
            }
        }
    }

    /// Transitions `FailedOver` (or `Draining`) into `Reconnecting` when a peer probe succeeds
    /// and the coordinator prepares to restore remote execution under a fenced `cluster_epoch`.
    pub fn begin_reconnect(&mut self) -> Option<u64> {
        match self.state {
            PeerHealthState::FailedOver | PeerHealthState::Draining => {
                self.state = PeerHealthState::Reconnecting;
                self.reconnect_attempts = 0;
                Some(self.bump_epoch())
            }
            PeerHealthState::Reconnecting => Some(self.cluster_epoch),
            _ => None,
        }
    }

    /// Completes reconnection after `NegotiateCaps` + `LoadPlan` succeed on the recovered peer.
    pub fn complete_reconnect(&mut self, now: Instant) -> Result<FailoverAction, String> {
        if self.state != PeerHealthState::Reconnecting {
            return Err(format!(
                "cannot complete reconnect for peer '{}' in state {:?}",
                self.peer_id, self.state
            ));
        }
        self.state = PeerHealthState::Healthy;
        self.consecutive_failures = 0;
        self.reconnect_attempts = 0;
        self.last_heartbeat_ok = Some(now);
        self.reconnect_count = self.reconnect_count.saturating_add(1);
        Ok(FailoverAction::RestoreRemoteStage {
            new_epoch: self.cluster_epoch,
        })
    }

    /// Checks whether the heartbeat silence window has elapsed and advances failover if needed.
    pub fn check_heartbeat_deadline(
        &mut self,
        now: Instant,
        rollback_kv_len: u32,
        ssm_snapshot_slot: u16,
    ) -> FailoverAction {
        if !matches!(
            self.state,
            PeerHealthState::Healthy | PeerHealthState::Suspect
        ) {
            return match self.state {
                PeerHealthState::Draining => {
                    self.finalize_drain("heartbeat timeout", rollback_kv_len, ssm_snapshot_slot)
                }
                PeerHealthState::FailedOver => FailoverAction::PromoteLocalFallback {
                    new_epoch: self.cluster_epoch,
                    rollback_kv_len,
                    ssm_snapshot_slot,
                },
                PeerHealthState::Reconnecting => FailoverAction::PauseAndAwaitReconnect {
                    reason: format!("peer '{}' awaiting reconnect", self.peer_id),
                },
                _ => FailoverAction::ContinueRemote,
            };
        }
        if let Some(last_ok) = self.last_heartbeat_ok {
            if now.saturating_duration_since(last_ok) >= self.config.heartbeat_timeout {
                let action = self.record_transport_failure(
                    "heartbeat timeout",
                    rollback_kv_len,
                    ssm_snapshot_slot,
                );
                // Advance the silence window so a fast poller does not count the same miss twice
                // (Healthy -> Suspect -> Draining on a single dropped heartbeat).
                self.last_heartbeat_ok = Some(now);
                return action;
            }
        }
        FailoverAction::ContinueRemote
    }

    /// Computes exponential reconnect backoff clamped to `[reconnect_backoff_min, reconnect_backoff_max]`.
    pub fn next_reconnect_backoff(&self) -> Duration {
        let shift = self.reconnect_attempts.min(10);
        let mult = 1u32 << shift;
        self.config
            .reconnect_backoff_min
            .saturating_mul(mult)
            .min(self.config.reconnect_backoff_max)
    }

    pub fn snapshot(&self) -> PeerFailoverSnapshot {
        PeerFailoverSnapshot {
            peer_id: self.peer_id.clone(),
            state: self.state,
            cluster_epoch: self.cluster_epoch,
            local_shards_available: self.local_shards_available,
            consecutive_failures: self.consecutive_failures,
            stale_epoch_drops: self.stale_epoch_drops,
            failover_count: self.failover_count,
            reconnect_count: self.reconnect_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_lifecycle_healthy_suspect_draining_failed_over_reconnecting_healthy() {
        let mut fsm = PeerFailoverStateMachine::new(
            "peer-1",
            10,
            true,
            PeerFailoverConfig::default(),
        );
        assert_eq!(fsm.state(), PeerHealthState::Healthy);
        assert_eq!(fsm.cluster_epoch(), 10);

        // 1st failure -> Suspect
        let a1 = fsm.record_transport_failure("tcp reset", 128, 2);
        assert_eq!(a1, FailoverAction::ProbePeer);
        assert_eq!(fsm.state(), PeerHealthState::Suspect);

        // 2nd failure -> Draining
        let a2 = fsm.record_transport_failure("probe timeout", 128, 2);
        assert_eq!(a2, FailoverAction::DrainInflight);
        assert_eq!(fsm.state(), PeerHealthState::Draining);

        // 3rd failure / finalize_drain -> FailedOver with bumped epoch (11)
        let a3 = fsm.record_transport_failure("drain complete", 128, 2);
        assert_eq!(
            a3,
            FailoverAction::PromoteLocalFallback {
                new_epoch: 11,
                rollback_kv_len: 128,
                ssm_snapshot_slot: 2,
            }
        );
        assert_eq!(fsm.state(), PeerHealthState::FailedOver);
        assert_eq!(fsm.cluster_epoch(), 11);

        // Stale epoch 10 frame MUST be dropped!
        let stale_err = fsm.validate_frame_epoch(10).expect_err("stale epoch");
        assert!(matches!(
            stale_err,
            ProtocolError::StaleEpoch {
                got: 10,
                expected_min: 11
            }
        ));
        assert_eq!(fsm.snapshot().stale_epoch_drops, 1);

        // Reconnect bumps epoch to 12 -> Reconnecting -> Healthy
        let new_epoch = fsm.begin_reconnect().expect("begin reconnect");
        assert_eq!(new_epoch, 12);
        assert_eq!(fsm.state(), PeerHealthState::Reconnecting);

        let restored = fsm.complete_reconnect(Instant::now()).expect("complete reconnect");
        assert_eq!(restored, FailoverAction::RestoreRemoteStage { new_epoch: 12 });
        assert_eq!(fsm.state(), PeerHealthState::Healthy);
        let snap = fsm.snapshot();
        assert_eq!(snap.failover_count, 1);
        assert_eq!(snap.reconnect_count, 1);
    }

    #[test]
    fn refuses_local_fallback_when_local_shards_unavailable() {
        let mut fsm = PeerFailoverStateMachine::new(
            "peer-remote-only",
            5,
            false,
            PeerFailoverConfig::default(),
        );
        assert_eq!(
            fsm.record_transport_failure("err1", 64, 1),
            FailoverAction::ProbePeer
        );
        assert_eq!(
            fsm.record_transport_failure("err2", 64, 1),
            FailoverAction::DrainInflight
        );
        let action = fsm.record_transport_failure("err3", 64, 1);
        assert!(matches!(
            action,
            FailoverAction::PauseAndAwaitReconnect { .. }
        ));
        assert_eq!(fsm.state(), PeerHealthState::Reconnecting);
        assert_eq!(fsm.cluster_epoch(), 6);
        assert_eq!(fsm.snapshot().failover_count, 0);
    }

    #[test]
    fn stale_heartbeat_is_dropped_without_resetting_state() {
        let mut fsm = PeerFailoverStateMachine::new(
            "peer-2",
            20,
            true,
            PeerFailoverConfig::default(),
        );
        let act = fsm.record_heartbeat_ok(19, Instant::now());
        assert_eq!(
            act,
            FailoverAction::DropStaleFrame {
                got_epoch: 19,
                active_epoch: 20
            }
        );
        assert_eq!(fsm.snapshot().stale_epoch_drops, 1);
    }

    #[test]
    fn heartbeat_timeout_counts_once_per_silence_window() {
        let mut fsm = PeerFailoverStateMachine::new(
            "peer-timeout",
            1,
            true,
            PeerFailoverConfig::default(),
        );
        let t0 = Instant::now();
        assert_eq!(
            fsm.record_heartbeat_ok(1, t0),
            FailoverAction::ContinueRemote
        );

        let t1 = t0 + Duration::from_millis(1500);
        assert_eq!(
            fsm.check_heartbeat_deadline(t1, 0, 0),
            FailoverAction::ProbePeer
        );
        assert_eq!(fsm.state(), PeerHealthState::Suspect);

        // Same miss, 10 ms later: must not immediately drain.
        assert_eq!(
            fsm.check_heartbeat_deadline(t1 + Duration::from_millis(10), 0, 0),
            FailoverAction::ContinueRemote
        );
        assert_eq!(fsm.state(), PeerHealthState::Suspect);

        let t2 = t1 + Duration::from_millis(1500);
        assert_eq!(
            fsm.check_heartbeat_deadline(t2, 0, 0),
            FailoverAction::DrainInflight
        );
        assert_eq!(fsm.state(), PeerHealthState::Draining);
    }
}
