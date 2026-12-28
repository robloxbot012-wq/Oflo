//! Generalized multi-GPU / cluster army scheduling primitives, KV/VRAM hysteresis
//! backpressure gating, and live pool capacity snapshots shared across `oflo-core`,
//! `jstack-router`, `oflo-node`, `oflo-mcp`, and `Oflo.exe`.

use crate::models::EngineKind;
use serde::{Deserialize, Serialize};

pub const DEFAULT_ARMY_HARD_UPPER_CAP: usize = 32;
pub const MAX_ARMY_HARD_UPPER_CAP: usize = 64;
pub const DEFAULT_KV_SOFT_THROTTLE_PCT: f32 = 80.0;
pub const DEFAULT_KV_SHED_PCT: f32 = 92.0;
pub const DEFAULT_KV_RECOVER_SOFT_PCT: f32 = 82.0;
pub const DEFAULT_KV_RECOVER_OPEN_PCT: f32 = 70.0;
pub const DEFAULT_VRAM_SOFT_FLOOR_MB: u64 = 1024;
pub const DEFAULT_VRAM_SHED_FLOOR_MB: u64 = 512;
pub const DEFAULT_VRAM_RECOVER_SOFT_MB: u64 = 768;
pub const DEFAULT_VRAM_RECOVER_OPEN_MB: u64 = 1536;

/// Execution tier for heterogeneous multi-engine / multi-node agent armies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTier {
    #[default]
    Auto,
    Fast,
    Heavy,
}

impl ModelTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fast => "fast",
            Self::Heavy => "heavy",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast" | "worker" | "easy" | "routine" | "light" => Self::Fast,
            "heavy" | "moe" | "complex" | "hard" | "frontier" => Self::Heavy,
            _ => Self::Auto,
        }
    }

    /// Derive a preferred tier from an `X-Oflo-Task-Tier` header when explicit tier is `Auto`.
    pub fn from_task_tier(task_tier: &str) -> Self {
        match task_tier.trim().to_ascii_lowercase().as_str() {
            "complex" | "hard" => Self::Heavy,
            "easy" | "routine" => Self::Fast,
            _ => Self::Auto,
        }
    }
}

/// Pure hysteresis admission state per backend node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum BackpressureState {
    #[default]
    Open,
    SoftThrottle {
        /// Reduced effective slot ceiling while pressure is elevated.
        admit_limit: usize,
    },
    Shed,
}

impl BackpressureState {
    pub fn is_shed(self) -> bool {
        matches!(self, Self::Shed)
    }

    pub fn is_pressured(self) -> bool {
        !matches!(self, Self::Open)
    }

    pub fn as_header_value(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::SoftThrottle { .. } => "soft_throttle",
            Self::Shed => "shed",
        }
    }
}

/// Configuration for dynamic army scaling and KV/VRAM backpressure gating.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArmyConfig {
    #[serde(default = "default_true")]
    pub dynamic_scaling: bool,
    #[serde(default = "default_army_hard_upper_cap")]
    pub hard_upper_cap: usize,
    #[serde(default = "default_kv_soft_throttle_pct")]
    pub kv_soft_throttle_pct: f32,
    #[serde(default = "default_kv_shed_pct")]
    pub kv_shed_pct: f32,
    #[serde(default = "default_vram_headroom_floor_mb")]
    pub vram_headroom_floor_mb: u64,
    #[serde(default)]
    pub default_tier: ModelTier,
}

fn default_true() -> bool {
    true
}

fn default_army_hard_upper_cap() -> usize {
    DEFAULT_ARMY_HARD_UPPER_CAP
}

fn default_kv_soft_throttle_pct() -> f32 {
    DEFAULT_KV_SOFT_THROTTLE_PCT
}

fn default_kv_shed_pct() -> f32 {
    DEFAULT_KV_SHED_PCT
}

fn default_vram_headroom_floor_mb() -> u64 {
    DEFAULT_VRAM_SOFT_FLOOR_MB
}

impl Default for ArmyConfig {
    fn default() -> Self {
        Self {
            dynamic_scaling: true,
            hard_upper_cap: DEFAULT_ARMY_HARD_UPPER_CAP,
            kv_soft_throttle_pct: DEFAULT_KV_SOFT_THROTTLE_PCT,
            kv_shed_pct: DEFAULT_KV_SHED_PCT,
            vram_headroom_floor_mb: DEFAULT_VRAM_SOFT_FLOOR_MB,
            default_tier: ModelTier::Auto,
        }
    }
}

impl ArmyConfig {
    pub fn sanitized(&self) -> Self {
        let mut out = self.clone();
        out.hard_upper_cap = out.hard_upper_cap.clamp(1, MAX_ARMY_HARD_UPPER_CAP);
        out.kv_soft_throttle_pct = out.kv_soft_throttle_pct.clamp(40.0, 95.0);
        out.kv_shed_pct = out
            .kv_shed_pct
            .clamp((out.kv_soft_throttle_pct + 4.0).min(99.0), 99.0);
        out.vram_headroom_floor_mb = out.vram_headroom_floor_mb.clamp(256, 8192);
        out
    }
}

/// Deterministic hysteresis evaluator for per-node KV & VRAM backpressure.
#[derive(Debug, Clone, PartialEq)]
pub struct BackpressureGate {
    pub kv_soft_enter_pct: f32,
    pub kv_shed_enter_pct: f32,
    pub kv_recover_soft_pct: f32,
    pub kv_recover_open_pct: f32,
    pub vram_soft_enter_mb: u64,
    pub vram_shed_enter_mb: u64,
    pub vram_recover_soft_mb: u64,
    pub vram_recover_open_mb: u64,
}

impl Default for BackpressureGate {
    fn default() -> Self {
        Self::from_config(&ArmyConfig::default())
    }
}

impl BackpressureGate {
    pub fn from_config(cfg: &ArmyConfig) -> Self {
        Self::for_memory_tier(cfg, None, None)
    }

    /// Tier-aware constructor preventing idle false-throttling on properly packed `VramRam` /
    /// `VramRamNvme` nodes whose planned VRAM reserve is `<= cfg.vram_headroom_floor_mb`.
    pub fn for_memory_tier(
        cfg: &ArmyConfig,
        tier: Option<crate::tiered_offload::ResolvedMemoryTier>,
        plan_reserve_mb: Option<u64>,
    ) -> Self {
        let c = cfg.sanitized();
        let (vram_soft, vram_shed, vram_rec_soft, vram_rec_open) = match tier {
            Some(
                crate::tiered_offload::ResolvedMemoryTier::VramRam
                | crate::tiered_offload::ResolvedMemoryTier::VramRamNvme,
            ) => {
                let res = plan_reserve_mb.unwrap_or(1024).clamp(512, 8192);
                let soft = res.saturating_sub(256).clamp(512, c.vram_headroom_floor_mb);
                let shed = (soft / 2).max(384);
                let rec_soft = (shed + (soft - shed) / 2).max(shed + 64);
                let rec_open = res.saturating_sub(64).max(soft + 128);
                (soft, shed, rec_soft, rec_open)
            }
            _ => {
                let soft = c.vram_headroom_floor_mb;
                let shed = (soft / 2).max(256);
                let rec_soft = (shed + (soft - shed) / 2).max(shed + 128);
                let rec_open = soft.saturating_add(soft / 2);
                (soft, shed, rec_soft, rec_open)
            }
        };
        Self {
            kv_soft_enter_pct: c.kv_soft_throttle_pct,
            kv_shed_enter_pct: c.kv_shed_pct,
            kv_recover_soft_pct: (c.kv_shed_pct - 10.0).max(c.kv_soft_throttle_pct),
            kv_recover_open_pct: (c.kv_soft_throttle_pct - 10.0).max(30.0),
            vram_soft_enter_mb: vram_soft,
            vram_shed_enter_mb: vram_shed,
            vram_recover_soft_mb: vram_rec_soft,
            vram_recover_open_mb: vram_rec_open,
        }
    }

    /// Evaluate the next `BackpressureState` with hysteresis so metrics near a threshold
    /// do not flap between states.
    pub fn evaluate(
        &self,
        prev: BackpressureState,
        max_slots: usize,
        kv_occupancy_pct: f32,
        vram_free_mb: Option<u64>,
    ) -> BackpressureState {
        let soft_limit = (max_slots / 2).max(1);
        let kv = kv_occupancy_pct.clamp(0.0, 100.0);

        let shed_hit =
            kv >= self.kv_shed_enter_pct || vram_free_mb.is_some_and(|v| v < self.vram_shed_enter_mb);
        if shed_hit {
            return BackpressureState::Shed;
        }

        let soft_hit = kv >= self.kv_soft_enter_pct
            || vram_free_mb.is_some_and(|v| v < self.vram_soft_enter_mb);

        match prev {
            BackpressureState::Open => {
                if soft_hit {
                    BackpressureState::SoftThrottle {
                        admit_limit: soft_limit,
                    }
                } else {
                    BackpressureState::Open
                }
            }
            BackpressureState::SoftThrottle { .. } => {
                let recovered_open = kv < self.kv_recover_open_pct
                    && vram_free_mb.is_none_or(|v| v >= self.vram_recover_open_mb);
                if recovered_open {
                    BackpressureState::Open
                } else {
                    BackpressureState::SoftThrottle {
                        admit_limit: soft_limit,
                    }
                }
            }
            BackpressureState::Shed => {
                let recovered_soft = kv < self.kv_recover_soft_pct
                    && vram_free_mb.is_none_or(|v| v >= self.vram_recover_soft_mb);
                if recovered_soft {
                    BackpressureState::SoftThrottle {
                        admit_limit: soft_limit,
                    }
                } else {
                    BackpressureState::Shed
                }
            }
        }
    }
}

/// Live capability & slot snapshot for a single backend node in the router pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeCapabilitySnapshot {
    pub node_id: String,
    pub base_url: String,
    pub is_primary: bool,
    #[serde(default)]
    pub engine_kind: EngineKind,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub tier: ModelTier,
    #[serde(default = "default_one_u32")]
    pub mgpu_device_count: u32,
    pub max_slots: usize,
    pub healthy_slots: usize,
    pub active_slots: usize,
    pub queued_requests: usize,
    pub kv_occupancy_pct: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_free_mb: Option<u64>,
    #[serde(default)]
    pub backpressure: BackpressureState,
    pub rolling_tok_per_sec: f64,
    pub healthy: bool,
    pub circuit_open: bool,
    pub link_class: String,
}

fn default_one_u32() -> u32 {
    1
}

impl NodeCapabilitySnapshot {
    /// Effective admittable slot capacity for this node accounting for health, circuit breaker,
    /// and current hysteresis backpressure state.
    pub fn effective_admittable_slots(&self) -> usize {
        if !self.healthy || self.circuit_open {
            return 0;
        }
        match self.backpressure {
            BackpressureState::Open => self.max_slots,
            BackpressureState::SoftThrottle { admit_limit } => admit_limit.min(self.max_slots),
            BackpressureState::Shed => 0,
        }
    }
}

/// Aggregated live capacity snapshot across all pooled GPUs / LAN nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodePoolSnapshot {
    pub cluster_epoch: u64,
    pub total_healthy_slots: usize,
    pub total_active_slots: usize,
    pub fast_tier_healthy_slots: usize,
    pub heavy_tier_healthy_slots: usize,
    pub effective_max_parallel_agents: usize,
    pub army_upper_cap: usize,
    pub any_backpressure: bool,
    pub all_shed: bool,
    pub nodes: Vec<NodeCapabilitySnapshot>,
}

/// Pure function computing `NodePoolSnapshot` from per-node snapshots and `ArmyConfig`.
pub fn compute_effective_army_capacity(
    cluster_epoch: u64,
    nodes: Vec<NodeCapabilitySnapshot>,
    cfg: &ArmyConfig,
) -> NodePoolSnapshot {
    let c = cfg.sanitized();
    let mut total_healthy_slots = 0usize;
    let mut total_active_slots = 0usize;
    let mut fast_tier_healthy_slots = 0usize;
    let mut heavy_tier_healthy_slots = 0usize;
    let mut any_backpressure = false;
    let mut any_healthy_node = false;
    let mut all_healthy_shed = true;

    for n in &nodes {
        total_active_slots = total_active_slots.saturating_add(n.active_slots);
        if n.backpressure.is_pressured() {
            any_backpressure = true;
        }
        if n.healthy && !n.circuit_open {
            any_healthy_node = true;
            if !n.backpressure.is_shed() {
                all_healthy_shed = false;
            }
        }
        let adm = n.effective_admittable_slots();
        total_healthy_slots = total_healthy_slots.saturating_add(adm);
        match n.tier {
            ModelTier::Fast => fast_tier_healthy_slots = fast_tier_healthy_slots.saturating_add(adm),
            ModelTier::Heavy => {
                heavy_tier_healthy_slots = heavy_tier_healthy_slots.saturating_add(adm);
            }
            ModelTier::Auto => {
                fast_tier_healthy_slots = fast_tier_healthy_slots.saturating_add(adm);
                heavy_tier_healthy_slots = heavy_tier_healthy_slots.saturating_add(adm);
            }
        }
    }

    let all_shed = any_healthy_node && all_healthy_shed;
    let effective_max_parallel_agents = if all_shed {
        0
    } else if !c.dynamic_scaling {
        total_healthy_slots.clamp(1, 5.min(c.hard_upper_cap))
    } else if total_healthy_slots == 0 {
        0
    } else {
        total_healthy_slots.clamp(1, c.hard_upper_cap)
    };

    NodePoolSnapshot {
        cluster_epoch,
        total_healthy_slots,
        total_active_slots,
        fast_tier_healthy_slots,
        heavy_tier_healthy_slots,
        effective_max_parallel_agents,
        army_upper_cap: c.hard_upper_cap,
        any_backpressure,
        all_shed,
        nodes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_node(
        id: &str,
        engine: EngineKind,
        tier: ModelTier,
        max_slots: usize,
        bp: BackpressureState,
    ) -> NodeCapabilitySnapshot {
        NodeCapabilitySnapshot {
            node_id: id.to_string(),
            base_url: format!("http://127.0.0.1:1143{}", max_slots),
            is_primary: id == "primary",
            engine_kind: engine,
            model_id: "test-model".to_string(),
            tier,
            mgpu_device_count: 1,
            max_slots,
            healthy_slots: max_slots,
            active_slots: 0,
            queued_requests: 0,
            kv_occupancy_pct: 10.0,
            vram_free_mb: Some(8192),
            backpressure: bp,
            rolling_tok_per_sec: 42.0,
            healthy: true,
            circuit_open: false,
            link_class: "loopback".to_string(),
        }
    }

    #[test]
    fn backpressure_gate_hysteresis_transitions_cleanly_without_flapping() {
        let gate = BackpressureGate::default();
        // Open stays Open at 79% KV
        let s = gate.evaluate(BackpressureState::Open, 6, 79.0, Some(2048));
        assert_eq!(s, BackpressureState::Open);

        // Open -> SoftThrottle at 80% KV
        let s = gate.evaluate(s, 6, 80.0, Some(2048));
        assert_eq!(s, BackpressureState::SoftThrottle { admit_limit: 3 });

        // SoftThrottle does NOT flap back to Open at 75% KV (hysteresis band 70..80)
        let s = gate.evaluate(s, 6, 75.0, Some(2048));
        assert_eq!(s, BackpressureState::SoftThrottle { admit_limit: 3 });

        // SoftThrottle -> Shed at 92% KV
        let s = gate.evaluate(s, 6, 92.0, Some(2048));
        assert_eq!(s, BackpressureState::Shed);

        // Shed does NOT recover at 85% KV (needs < 82%)
        let s = gate.evaluate(s, 6, 85.0, Some(2048));
        assert_eq!(s, BackpressureState::Shed);

        // Shed -> SoftThrottle at 81% KV
        let s = gate.evaluate(s, 6, 81.0, Some(2048));
        assert_eq!(s, BackpressureState::SoftThrottle { admit_limit: 3 });

        // SoftThrottle -> Open at 69% KV and >= 1536 MiB free VRAM
        let s = gate.evaluate(s, 6, 69.0, Some(1600));
        assert_eq!(s, BackpressureState::Open);
    }

    #[test]
    fn backpressure_gate_triggers_on_low_vram() {
        let gate = BackpressureGate::default();
        let s = gate.evaluate(BackpressureState::Open, 4, 20.0, Some(900));
        assert_eq!(s, BackpressureState::SoftThrottle { admit_limit: 2 });
        let s = gate.evaluate(s, 4, 20.0, Some(400));
        assert_eq!(s, BackpressureState::Shed);
    }

    #[test]
    fn compute_effective_army_capacity_scales_past_five_and_clamps_to_cap() {
        let cfg = ArmyConfig {
            hard_upper_cap: 16,
            ..ArmyConfig::default()
        };
        let nodes = vec![
            mk_node("primary", EngineKind::LlamaServer, ModelTier::Heavy, 6, BackpressureState::Open),
            mk_node("worker-1", EngineKind::LlamaServer, ModelTier::Fast, 6, BackpressureState::Open),
            mk_node("worker-2", EngineKind::LlamaServer, ModelTier::Fast, 6, BackpressureState::Open),
        ];
        let snap = compute_effective_army_capacity(3, nodes, &cfg);
        assert_eq!(snap.total_healthy_slots, 18);
        assert_eq!(snap.heavy_tier_healthy_slots, 6);
        assert_eq!(snap.fast_tier_healthy_slots, 12);
        assert_eq!(snap.effective_max_parallel_agents, 16);
        assert!(!snap.any_backpressure);
        assert!(!snap.all_shed);
    }

    #[test]
    fn compute_effective_army_capacity_respects_shed_and_soft_throttle() {
        let cfg = ArmyConfig::default();
        let nodes = vec![
            mk_node(
                "primary",
                EngineKind::LlamaServer,
                ModelTier::Heavy,
                4,
                BackpressureState::SoftThrottle { admit_limit: 2 },
            ),
            mk_node(
                "worker-1",
                EngineKind::LlamaServer,
                ModelTier::Fast,
                6,
                BackpressureState::Shed,
            ),
        ];
        let snap = compute_effective_army_capacity(1, nodes, &cfg);
        assert_eq!(snap.total_healthy_slots, 2);
        assert_eq!(snap.effective_max_parallel_agents, 2);
        assert!(snap.any_backpressure);
        assert!(!snap.all_shed);
    }
}
