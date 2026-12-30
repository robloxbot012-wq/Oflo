//! Live hardware-pressure cluster node steering for `jstack-router`.
//!
//! Feeds atomic per-node hardware telemetry (`free_vram_mib`, `wddm_shared_spill_mib`,
//! `moe_cache_hit_rate`, `nvme_ioring_qd`, `active_prefill_tokens`, `cpu_spin_util`)
//! into workload-aware steering decisions:
//! - `WorkloadClass::HeavyPrefill` (`>= 2048` uncached prompt tokens) steers toward nodes
//!   with idle Tensor Core throughput (e.g. Host `RTX 5080`, 168 FP16 TFLOPS / 960 GB/s).
//! - `WorkloadClass::LatencyDecode` steers toward nodes with hot KV/expert VRAM residency
//!   and low active decode load (e.g. Server `RTX PRO 4000 Blackwell 24 GB`).
//! - Nodes suffering WDDM shared-memory spill, critically low free VRAM, or saturated
//!   NVMe `IoRing` queues are automatically penalized or excluded.

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const HEAVY_PREFILL_UNCACHED_THRESHOLD: u32 = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnginePressureSnapshot {
    pub free_vram_mib: u32,
    pub total_vram_mib: u32,
    pub wddm_shared_spill_mib: u32,
    pub moe_cache_hit_rate: f32,
    pub nvme_ioring_qd: u16,
    pub active_prefill_tokens: u32,
    pub active_decode_slots: u16,
    pub max_slots: u16,
    pub cpu_spin_util: f32,
    pub tensor_core_tflops_fp16: f32,
    pub mem_bw_gbps: f32,
    pub updated_epoch_ms: u64,
}

impl Default for EnginePressureSnapshot {
    fn default() -> Self {
        Self {
            free_vram_mib: 0,
            total_vram_mib: 0,
            wddm_shared_spill_mib: 0,
            moe_cache_hit_rate: 0.0,
            nvme_ioring_qd: 0,
            active_prefill_tokens: 0,
            active_decode_slots: 0,
            max_slots: 1,
            cpu_spin_util: 0.0,
            tensor_core_tflops_fp16: 0.0,
            mem_bw_gbps: 0.0,
            updated_epoch_ms: 0,
        }
    }
}

/// Lock-free atomic store for live engine pressure telemetry read on every routing decision.
pub struct AtomicEnginePressure {
    free_vram_mib: AtomicU32,
    total_vram_mib: AtomicU32,
    wddm_shared_spill_mib: AtomicU32,
    moe_cache_hit_rate_bits: AtomicU32,
    nvme_ioring_qd: AtomicU16,
    active_prefill_tokens: AtomicU32,
    active_decode_slots: AtomicU16,
    max_slots: AtomicU16,
    cpu_spin_util_bits: AtomicU32,
    tensor_core_tflops_bits: AtomicU32,
    mem_bw_gbps_bits: AtomicU32,
    updated_epoch_ms: AtomicU64,
}

impl Default for AtomicEnginePressure {
    fn default() -> Self {
        Self::new(EnginePressureSnapshot::default())
    }
}

impl AtomicEnginePressure {
    pub fn new(initial: EnginePressureSnapshot) -> Self {
        let store = Self {
            free_vram_mib: AtomicU32::new(0),
            total_vram_mib: AtomicU32::new(0),
            wddm_shared_spill_mib: AtomicU32::new(0),
            moe_cache_hit_rate_bits: AtomicU32::new(0),
            nvme_ioring_qd: AtomicU16::new(0),
            active_prefill_tokens: AtomicU32::new(0),
            active_decode_slots: AtomicU16::new(0),
            max_slots: AtomicU16::new(1),
            cpu_spin_util_bits: AtomicU32::new(0),
            tensor_core_tflops_bits: AtomicU32::new(0),
            mem_bw_gbps_bits: AtomicU32::new(0),
            updated_epoch_ms: AtomicU64::new(0),
        };
        store.store(&initial);
        store
    }

    pub fn store(&self, snap: &EnginePressureSnapshot) {
        self.free_vram_mib
            .store(snap.free_vram_mib, Ordering::Relaxed);
        self.total_vram_mib
            .store(snap.total_vram_mib, Ordering::Relaxed);
        self.wddm_shared_spill_mib
            .store(snap.wddm_shared_spill_mib, Ordering::Relaxed);
        self.moe_cache_hit_rate_bits.store(
            snap.moe_cache_hit_rate.clamp(0.0, 1.0).to_bits(),
            Ordering::Relaxed,
        );
        self.nvme_ioring_qd
            .store(snap.nvme_ioring_qd, Ordering::Relaxed);
        self.active_prefill_tokens
            .store(snap.active_prefill_tokens, Ordering::Relaxed);
        self.active_decode_slots
            .store(snap.active_decode_slots, Ordering::Relaxed);
        self.max_slots
            .store(snap.max_slots.max(1), Ordering::Relaxed);
        self.cpu_spin_util_bits.store(
            snap.cpu_spin_util.clamp(0.0, 1.0).to_bits(),
            Ordering::Relaxed,
        );
        self.tensor_core_tflops_bits.store(
            snap.tensor_core_tflops_fp16.max(0.0).to_bits(),
            Ordering::Relaxed,
        );
        self.mem_bw_gbps_bits
            .store(snap.mem_bw_gbps.max(0.0).to_bits(), Ordering::Relaxed);
        let ts = if snap.updated_epoch_ms > 0 {
            snap.updated_epoch_ms
        } else {
            now_epoch_ms()
        };
        self.updated_epoch_ms.store(ts, Ordering::Release);
    }

    pub fn load(&self) -> EnginePressureSnapshot {
        let updated_epoch_ms = self.updated_epoch_ms.load(Ordering::Acquire);
        EnginePressureSnapshot {
            free_vram_mib: self.free_vram_mib.load(Ordering::Relaxed),
            total_vram_mib: self.total_vram_mib.load(Ordering::Relaxed),
            wddm_shared_spill_mib: self.wddm_shared_spill_mib.load(Ordering::Relaxed),
            moe_cache_hit_rate: f32::from_bits(
                self.moe_cache_hit_rate_bits.load(Ordering::Relaxed),
            ),
            nvme_ioring_qd: self.nvme_ioring_qd.load(Ordering::Relaxed),
            active_prefill_tokens: self.active_prefill_tokens.load(Ordering::Relaxed),
            active_decode_slots: self.active_decode_slots.load(Ordering::Relaxed),
            max_slots: self.max_slots.load(Ordering::Relaxed).max(1),
            cpu_spin_util: f32::from_bits(self.cpu_spin_util_bits.load(Ordering::Relaxed)),
            tensor_core_tflops_fp16: f32::from_bits(
                self.tensor_core_tflops_bits.load(Ordering::Relaxed),
            ),
            mem_bw_gbps: f32::from_bits(self.mem_bw_gbps_bits.load(Ordering::Relaxed)),
            updated_epoch_ms,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadClass {
    HeavyPrefill { prompt_tokens: u32 },
    LatencyDecode { expected_output_tokens: u32, cached_prefix_ratio: f32 },
    Balanced { prompt_tokens: u32 },
}

pub fn classify_request(
    prompt_tokens: u32,
    max_tokens: u32,
    cached_prefix_ratio: f32,
) -> WorkloadClass {
    let clamped_ratio = cached_prefix_ratio.clamp(0.0, 1.0);
    let uncached_prompt = ((prompt_tokens as f64) * (1.0 - clamped_ratio as f64)).round() as u32;
    if uncached_prompt >= HEAVY_PREFILL_UNCACHED_THRESHOLD {
        WorkloadClass::HeavyPrefill {
            prompt_tokens: uncached_prompt,
        }
    } else if clamped_ratio >= 0.5 || max_tokens <= 256 || uncached_prompt <= 512 {
        WorkloadClass::LatencyDecode {
            expected_output_tokens: max_tokens.max(1),
            cached_prefix_ratio: clamped_ratio,
        }
    } else {
        WorkloadClass::Balanced {
            prompt_tokens: uncached_prompt,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PressureSteeringPolicy {
    pub min_free_vram_mib: u32,
    pub max_ioring_qd: u16,
    pub wddm_spill_penalty: f64,
    pub ioring_saturation_penalty: f64,
    pub low_vram_penalty: f64,
    pub rtt_penalty_per_ms: f64,
}

impl Default for PressureSteeringPolicy {
    fn default() -> Self {
        Self {
            min_free_vram_mib: 768,
            max_ioring_qd: 48,
            wddm_spill_penalty: 100.0,
            ioring_saturation_penalty: 45.0,
            low_vram_penalty: 60.0,
            rtt_penalty_per_ms: 0.65,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeSteeringCandidate {
    pub node_id: String,
    pub healthy: bool,
    pub circuit_open: bool,
    pub rtt_ms: f32,
    pub cached_prefix_ratio: f32,
    pub pressure: EnginePressureSnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeSteeringScore {
    pub node_id: String,
    pub score: f64,
    pub penalized_wddm_spill: bool,
    pub penalized_ioring: bool,
    pub penalized_low_vram: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SteeringDecision {
    pub selected_node_id: String,
    pub workload: WorkloadClass,
    pub reason: String,
    pub ranked: Vec<NodeSteeringScore>,
}

pub fn steer_node(
    workload: WorkloadClass,
    candidates: &[NodeSteeringCandidate],
    policy: &PressureSteeringPolicy,
) -> Option<SteeringDecision> {
    let mut scored: Vec<NodeSteeringScore> = candidates
        .iter()
        .filter(|c| c.healthy && !c.circuit_open)
        .map(|c| score_candidate(workload, c, policy))
        .collect();

    if scored.is_empty() {
        return None;
    }

    scored.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    let winner = &scored[0];
    let reason = match workload {
        WorkloadClass::HeavyPrefill { prompt_tokens } => format!(
            "heavy_prefill({prompt_tokens} uncached tok) steered to {} (score={:.2})",
            winner.node_id, winner.score
        ),
        WorkloadClass::LatencyDecode {
            cached_prefix_ratio,
            ..
        } => format!(
            "latency_decode(prefix={:.0}%) steered to {} (score={:.2})",
            cached_prefix_ratio * 100.0,
            winner.node_id,
            winner.score
        ),
        WorkloadClass::Balanced { prompt_tokens } => format!(
            "balanced({prompt_tokens} tok) steered to {} (score={:.2})",
            winner.node_id, winner.score
        ),
    };

    Some(SteeringDecision {
        selected_node_id: winner.node_id.clone(),
        workload,
        reason,
        ranked: scored,
    })
}

fn score_candidate(
    workload: WorkloadClass,
    c: &NodeSteeringCandidate,
    policy: &PressureSteeringPolicy,
) -> NodeSteeringScore {
    let p = &c.pressure;
    let max_slots = p.max_slots.max(1) as f64;
    let slot_headroom = (1.0 - (p.active_decode_slots as f64 / max_slots)).clamp(0.0, 1.0);
    let prefill_load = 1.0 + (p.active_prefill_tokens as f64 / 2048.0);
    let idle_tflops = (p.tensor_core_tflops_fp16.max(1.0) as f64) / prefill_load;
    let bw_norm = (p.mem_bw_gbps.max(1.0) as f64) / 100.0;
    let moe_hit = p.moe_cache_hit_rate.clamp(0.0, 1.0) as f64;
    let prefix_hit = c.cached_prefix_ratio.clamp(0.0, 1.0) as f64;
    let cpu_headroom = (1.0 - p.cpu_spin_util.clamp(0.0, 1.0)) as f64;

    let mut score = match workload {
        WorkloadClass::HeavyPrefill { .. } => {
            // Prioritize idle Tensor Core compute and raw memory bandwidth; moderate prefix credit.
            (idle_tflops * 0.35) + (bw_norm * 2.2) + (prefix_hit * 12.0) + (slot_headroom * 8.0)
                - (c.rtt_ms.max(0.0) as f64 * (policy.rtt_penalty_per_ms * 0.25))
        }
        WorkloadClass::LatencyDecode { .. } => {
            // Prioritize hot KV prefix residency, hot MoE cache hit rate, low slot contention, and low RTT.
            (prefix_hit * 35.0)
                + (moe_hit * 30.0)
                + (slot_headroom * 18.0)
                + (cpu_headroom * 6.0)
                + (bw_norm * 1.2)
                - (c.rtt_ms.max(0.0) as f64 * policy.rtt_penalty_per_ms)
        }
        WorkloadClass::Balanced { .. } => {
            (idle_tflops * 0.16)
                + (prefix_hit * 20.0)
                + (moe_hit * 18.0)
                + (slot_headroom * 14.0)
                + (bw_norm * 1.5)
                - (c.rtt_ms.max(0.0) as f64 * (policy.rtt_penalty_per_ms * 0.6))
        }
    };

    let penalized_wddm_spill = p.wddm_shared_spill_mib > 0;
    if penalized_wddm_spill {
        score -= policy.wddm_spill_penalty + (p.wddm_shared_spill_mib as f64 * 0.1);
    }

    let penalized_low_vram = p.total_vram_mib > 0 && p.free_vram_mib < policy.min_free_vram_mib;
    if penalized_low_vram {
        score -= policy.low_vram_penalty;
    }

    let penalized_ioring = p.nvme_ioring_qd >= policy.max_ioring_qd;
    if penalized_ioring {
        score -= policy.ioring_saturation_penalty
            + ((p.nvme_ioring_qd - policy.max_ioring_qd) as f64 * 0.5);
    }

    NodeSteeringScore {
        node_id: c.node_id.clone(),
        score,
        penalized_wddm_spill,
        penalized_ioring,
        penalized_low_vram,
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host_rtx5080() -> NodeSteeringCandidate {
        NodeSteeringCandidate {
            node_id: "host-rtx5080-16g".to_string(),
            healthy: true,
            circuit_open: false,
            rtt_ms: 0.1,
            cached_prefix_ratio: 0.15,
            pressure: EnginePressureSnapshot {
                free_vram_mib: 4200,
                total_vram_mib: 16303,
                wddm_shared_spill_mib: 0,
                moe_cache_hit_rate: 0.64,
                nvme_ioring_qd: 4,
                active_prefill_tokens: 0,
                active_decode_slots: 0,
                max_slots: 4,
                cpu_spin_util: 0.15,
                tensor_core_tflops_fp16: 168.0,
                mem_bw_gbps: 960.0,
                updated_epoch_ms: 1_700_000_000_000,
            },
        }
    }

    fn server_rtx_pro_4000_24g() -> NodeSteeringCandidate {
        NodeSteeringCandidate {
            node_id: "server-rtxpro4000-24g".to_string(),
            healthy: true,
            circuit_open: false,
            rtt_ms: 0.75,
            cached_prefix_ratio: 0.90,
            pressure: EnginePressureSnapshot {
                free_vram_mib: 6800,
                total_vram_mib: 24576,
                wddm_shared_spill_mib: 0,
                moe_cache_hit_rate: 0.92,
                nvme_ioring_qd: 2,
                active_prefill_tokens: 0,
                active_decode_slots: 1,
                max_slots: 5,
                cpu_spin_util: 0.20,
                tensor_core_tflops_fp16: 120.0,
                mem_bw_gbps: 672.0,
                updated_epoch_ms: 1_700_000_000_000,
            },
        }
    }

    #[test]
    fn heavy_prefill_steers_to_idle_rtx5080_tensor_cores() {
        let policy = PressureSteeringPolicy::default();
        let workload = classify_request(3072, 256, 0.10);
        assert!(matches!(workload, WorkloadClass::HeavyPrefill { .. }));

        let decision = steer_node(
            workload,
            &[server_rtx_pro_4000_24g(), host_rtx5080()],
            &policy,
        )
        .expect("steering decision");
        assert_eq!(decision.selected_node_id, "host-rtx5080-16g");
    }

    #[test]
    fn latency_decode_steers_to_hot_residency_server_24g() {
        let policy = PressureSteeringPolicy::default();
        let workload = classify_request(2048, 128, 0.85);
        assert!(matches!(workload, WorkloadClass::LatencyDecode { .. }));

        let decision = steer_node(
            workload,
            &[host_rtx5080(), server_rtx_pro_4000_24g()],
            &policy,
        )
        .expect("steering decision");
        assert_eq!(decision.selected_node_id, "server-rtxpro4000-24g");
    }

    #[test]
    fn wddm_spill_and_saturated_ioring_divert_traffic_immediately() {
        let policy = PressureSteeringPolicy::default();

        // Case 1: RTX 5080 suffers WDDM shared-memory spill during heavy prefill -> divert to Server 24G.
        let mut spilled_5080 = host_rtx5080();
        spilled_5080.pressure.wddm_shared_spill_mib = 256;
        let d1 = steer_node(
            WorkloadClass::HeavyPrefill {
                prompt_tokens: 4096,
            },
            &[spilled_5080, server_rtx_pro_4000_24g()],
            &policy,
        )
        .expect("decision");
        assert_eq!(d1.selected_node_id, "server-rtxpro4000-24g");
        assert!(
            d1.ranked
                .iter()
                .find(|r| r.node_id == "host-rtx5080-16g")
                .unwrap()
                .penalized_wddm_spill
        );

        // Case 2: Server 24G saturates NVMe IoRing QD=60 -> divert decode to Host RTX 5080.
        let mut busy_server = server_rtx_pro_4000_24g();
        busy_server.pressure.nvme_ioring_qd = 60;
        let d2 = steer_node(
            WorkloadClass::LatencyDecode {
                expected_output_tokens: 128,
                cached_prefix_ratio: 0.85,
            },
            &[host_rtx5080(), busy_server],
            &policy,
        )
        .expect("decision");
        assert_eq!(d2.selected_node_id, "host-rtx5080-16g");
        assert!(
            d2.ranked
                .iter()
                .find(|r| r.node_id == "server-rtxpro4000-24g")
                .unwrap()
                .penalized_ioring
        );
    }

    #[test]
    fn atomic_engine_pressure_round_trip() {
        let initial = host_rtx5080().pressure;
        let atomic = AtomicEnginePressure::new(initial);
        let loaded = atomic.load();
        assert_eq!(loaded.free_vram_mib, 4200);
        assert_eq!(loaded.nvme_ioring_qd, 4);
        assert!((loaded.moe_cache_hit_rate - 0.64).abs() < 1e-6);
        assert!((loaded.tensor_core_tflops_fp16 - 168.0).abs() < 1e-6);
        assert!((loaded.mem_bw_gbps - 960.0).abs() < 1e-6);

        let mut updated = loaded;
        updated.wddm_shared_spill_mib = 128;
        updated.nvme_ioring_qd = 32;
        updated.active_prefill_tokens = 2048;
        atomic.store(&updated);

        let loaded2 = atomic.load();
        assert_eq!(loaded2.wddm_shared_spill_mib, 128);
        assert_eq!(loaded2.nvme_ioring_qd, 32);
        assert_eq!(loaded2.active_prefill_tokens, 2048);
    }
}
