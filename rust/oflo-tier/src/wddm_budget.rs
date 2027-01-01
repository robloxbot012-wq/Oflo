//! Real Windows DXGI `IDXGIAdapter3::QueryVideoMemoryInfo` WDDM elastic zero-spill VRAM governor.
//!
//! Dynamically loads `dxgi.dll` (zero static SDK link deps), caches the primary hardware
//! `IDXGIAdapter3` handle for zero-allocation queries of both
//! `DXGI_MEMORY_SEGMENT_GROUP_LOCAL` (dedicated GDDR7 VRAM) and
//! `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL` (Windows WDDM Shared GPU Memory spill), and drives:
//! - Tight-pack elastic VRAM budgeting (`~93%` of dedicated VRAM with minimal safe idle WDDM
//!   margin below live DXGI `Budget`, maximizing RTX 5080 resident `Qwen4-35B-A3B` experts while
//!   explicitly accounting for `blk.40` MTP `566 MiB`, static backbone, KV/30L DeltaNet SSM,
//!   and CUDA Graph workspace).
//! - Fast lock-free periodic DXGI headroom polling (`refresh_if_stale`) with adaptive cadence.
//! - Elastic shrink/grow watermark signals (`VramPressureAction::Hold | ShrinkCache | GrowCache`)
//!   with hysteresis and cooldown so desktop apps never trigger Windows Shared GPU Memory spill
//!   (`NonLocalUsageDelta == 0 MiB` invariant).

use crate::TierError;
use oflo_tensor::{BudgetError, VramAllocationKind, WddmVramBudget};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

pub const MIB: u64 = 1024 * 1024;
pub const NVIDIA_VENDOR_ID: u32 = 0x10DE;

/// Minimum dynamic WDDM reserve floor (`384 MiB`) protecting DWM/compositor on 8 GB GPUs.
pub const DYNAMIC_WDDM_MIN_RESERVE_BYTES: u64 = 384 * MIB;
/// Maximum dynamic WDDM reserve cap (`2,048 MiB`) preventing excessive reserve waste on 32-96 GB GPUs.
pub const DYNAMIC_WDDM_MAX_RESERVE_BYTES: u64 = 2_048 * MIB;
/// Fixed extra safety margin (`256 MiB`) applied in dynamic WDDM floor & DXGI live budget calculations.
pub const DYNAMIC_WDDM_EXTRA_MARGIN_BYTES: u64 = 256 * MIB;

/// Default tight-pack utilization cap in basis points (`9,300` = `93.00%` of dedicated VRAM).
pub const DEFAULT_TIGHT_PACK_BPS: u32 = 9_300;
/// Minimal safe live DXGI safety margin below `DXGI_MEMORY_SEGMENT_GROUP_LOCAL.Budget` when idle (`256 MiB`).
pub const DEFAULT_IDLE_DXGI_MARGIN_BYTES: u64 = 256 * MIB;
/// Elevated safety margin below live DXGI `Budget` when external desktop apps contend for VRAM (`512 MiB`).
pub const DEFAULT_CONTENTION_DXGI_MARGIN_BYTES: u64 = 512 * MIB;
/// Emergency safety margin below live DXGI `Budget` if non-local shared GPU memory spill is detected (`768 MiB`).
pub const DEFAULT_SPILL_RECOVERY_MARGIN_BYTES: u64 = 768 * MIB;
/// Conservative legacy WDDM headroom fallback (`1,400 MiB`).
pub const DEFAULT_CONSERVATIVE_HEADROOM_BYTES: u64 = 1_400 * MIB;

/// Safe dynamic WDDM reserve floor formula:
/// `floor = clamp((total_vram * 6 / 100) + 256 MiB, 384 MiB, 2048 MiB)`.
#[inline]
pub const fn dynamic_wddm_reserve_floor(total_vram_bytes: u64) -> u64 {
    if total_vram_bytes == 0 {
        return 0;
    }
    let six_pct = ((total_vram_bytes as u128 * 6) / 100) as u64;
    let raw = six_pct.saturating_add(DYNAMIC_WDDM_EXTRA_MARGIN_BYTES);
    if raw < DYNAMIC_WDDM_MIN_RESERVE_BYTES {
        DYNAMIC_WDDM_MIN_RESERVE_BYTES
    } else if raw > DYNAMIC_WDDM_MAX_RESERVE_BYTES {
        DYNAMIC_WDDM_MAX_RESERVE_BYTES
    } else {
        raw
    }
}

/// Computes dynamic usable VRAM under Windows WDDM:
/// `usable_vram = min(total_vram - floor, dxgi_budget - dxgi_current_usage - 256 MiB)`,
/// falling back gracefully to `total_vram - floor` when DXGI is unavailable.
#[inline]
pub const fn compute_dynamic_usable_vram(
    total_vram_bytes: u64,
    dxgi_budget_bytes: Option<u64>,
    dxgi_current_usage_bytes: u64,
) -> u64 {
    if total_vram_bytes == 0 {
        return 0;
    }
    let floor = dynamic_wddm_reserve_floor(total_vram_bytes);
    let by_total = total_vram_bytes.saturating_sub(floor);
    match dxgi_budget_bytes {
        Some(budget) if budget > 0 => {
            let by_dxgi = budget
                .saturating_sub(dxgi_current_usage_bytes)
                .saturating_sub(DYNAMIC_WDDM_EXTRA_MARGIN_BYTES);
            min_u64(by_total, by_dxgi)
        }
        _ => by_total,
    }
}

const NS_PER_MS: u64 = 1_000_000;
const SLAB_ALIGN_4K: u64 = 4096;

static MONOTONIC_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Returns monotonic nanoseconds since process telemetry epoch, always `>= 1` so `0` cleanly
/// acts as an "unset / never polled" sentinel in lock-free `AtomicU64` slots.
#[inline]
fn monotonic_now_ns() -> u64 {
    let elapsed = MONOTONIC_EPOCH.get_or_init(Instant::now).elapsed().as_nanos();
    let clamped = elapsed.min((u64::MAX - 1) as u128) as u64;
    clamped + 1
}

#[inline]
const fn align_down_4k(bytes: u64) -> u64 {
    bytes & !(SLAB_ALIGN_4K - 1)
}

#[inline]
const fn bps_of(bytes: u64, bps: u32) -> u64 {
    ((bytes as u128 * bps as u128) / 10_000) as u64
}

#[inline]
const fn min_u64(a: u64, b: u64) -> u64 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline]
const fn max_u64(a: u64, b: u64) -> u64 {
    if a > b {
        a
    } else {
        b
    }
}

/// Snapshot returned by live Windows DXGI `IDXGIAdapter3::QueryVideoMemoryInfo`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DxgiVideoMemorySample {
    pub adapter_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub dedicated_vram_bytes: u64,
    pub shared_system_memory_bytes: u64,
    pub local_budget_bytes: u64,
    pub local_usage_bytes: u64,
    pub non_local_budget_bytes: u64,
    pub non_local_usage_bytes: u64,
}

/// Zero-allocation live counter snapshot returned by the cached `IDXGIAdapter3` handle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct DxgiLiveCounters {
    dedicated_vram_bytes: u64,
    shared_system_memory_bytes: u64,
    local_budget_bytes: u64,
    local_usage_bytes: u64,
    non_local_budget_bytes: u64,
    non_local_usage_bytes: u64,
}

/// Current WDDM VRAM contention state derived from live DXGI telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum VramPressureLevel {
    /// Desktop is idle and `NonLocalUsageDelta == 0`; tight-pack elastic ceiling active.
    Idle = 0,
    /// External desktop applications lowered live DXGI local budget; elevated margin active.
    Contention = 1,
    /// Non-zero `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL` spill detected; emergency shrink + backoff active.
    SpillRecovery = 2,
}

impl VramPressureLevel {
    #[inline]
    const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Idle,
            1 => Self::Contention,
            _ => Self::SpillRecovery,
        }
    }
}

/// Elastic watermark control signal emitted by `WddmBudgetGuard::refresh_if_stale` / `pressure_action`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VramPressureAction {
    /// Allocations sit cleanly inside the hysteresis deadband; keep current MoE cache size.
    Hold,
    /// Evict at least `bytes` from the dynamic `VramCached` MoE expert pool (and cold KV if needed)
    /// to stay below the live WDDM safe ceiling and maintain `NonLocalUsageDelta == 0`.
    ShrinkCache(u64),
    /// Stable idle DXGI headroom has recovered above the grow watermark; up to `bytes` may be
    /// reclaimed for dynamic `VramCached` MoE expert slots.
    GrowCache(u64),
}

impl VramPressureAction {
    #[inline]
    pub const fn is_hold(self) -> bool {
        matches!(self, Self::Hold)
    }

    #[inline]
    pub const fn shrink_bytes(self) -> u64 {
        match self {
            Self::ShrinkCache(b) => b,
            _ => 0,
        }
    }

    #[inline]
    pub const fn grow_bytes(self) -> u64 {
        match self {
            Self::GrowCache(b) => b,
            _ => 0,
        }
    }
}

/// Tuning policy for the elastic tight-pack Windows 11 WDDM VRAM governor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElasticWddmPolicy {
    /// Target maximum utilization of dedicated VRAM in basis points when idle (default `9_300` = `93.0%`).
    pub tight_pack_bps: u32,
    /// Target maximum utilization of live DXGI local budget in basis points when desktop contention is active
    /// (default `9_300` = `93.0%` of live DXGI budget).
    pub contention_budget_bps: u32,
    /// Minimal safe cushion strictly below live DXGI `local_budget_bytes` when idle (default `320 MiB`).
    pub idle_dxgi_margin_bytes: u64,
    /// Elevated cushion strictly below live DXGI `local_budget_bytes` under desktop contention (default `512 MiB`).
    pub contention_dxgi_margin_bytes: u64,
    /// Emergency cushion strictly below live DXGI `local_budget_bytes` when non-local spill > 0 (default `768 MiB`).
    pub spill_recovery_margin_bytes: u64,
    /// Conservative ceiling fallback headroom at max backoff step (default `1,400 MiB`).
    pub conservative_headroom_bytes: u64,
    /// Budget drop below observed idle DXGI peak that switches from `Idle` to `Contention` (default `256 MiB`).
    pub contention_drop_threshold_bytes: u64,
    /// Extra breathing room shed when `ShrinkCache` triggers so tiny jitter cannot immediately re-trigger (default `64 MiB`).
    pub shrink_hysteresis_bytes: u64,
    /// Minimum stable free headroom above current usage required before emitting `GrowCache` (default `128 MiB`).
    pub grow_hysteresis_bytes: u64,
    /// Steady-state DXGI polling period in milliseconds (default `100 ms`).
    pub poll_interval_ms: u64,
    /// Accelerated DXGI polling period in milliseconds under contention or spill recovery (default `25 ms`).
    pub pressure_poll_interval_ms: u64,
    /// Cooldown in milliseconds after a shrink/spill event before `GrowCache` is permitted (default `1,500 ms`).
    pub grow_cooldown_ms: u64,
    /// When true, strictly respects `idle_dxgi_margin_bytes` as a fixed headroom floor (legacy mode).
    pub fixed_headroom_mode: bool,
}

impl Default for ElasticWddmPolicy {
    fn default() -> Self {
        Self::tight_pack()
    }
}

impl ElasticWddmPolicy {
    /// Dynamically scales tight-pack VRAM utilization cap to `total_vram_bytes` using
    /// [`dynamic_wddm_reserve_floor`] so 8 GB through 96 GB+ GPUs retain safe WDDM headroom
    /// without wasting gigabytes on workstation cards.
    pub const fn dynamic_for_vram(total_vram_bytes: u64) -> Self {
        let floor = dynamic_wddm_reserve_floor(total_vram_bytes);
        let tight_bps = if total_vram_bytes > 0 {
            let usable = total_vram_bytes.saturating_sub(floor);
            let bps = ((usable as u128 * 10_000) / total_vram_bytes as u128) as u32;
            if bps > 9_800 {
                9_800
            } else if bps < 7_500 {
                7_500
            } else {
                bps
            }
        } else {
            DEFAULT_TIGHT_PACK_BPS
        };
        Self {
            tight_pack_bps: tight_bps,
            contention_budget_bps: DEFAULT_TIGHT_PACK_BPS,
            idle_dxgi_margin_bytes: DYNAMIC_WDDM_EXTRA_MARGIN_BYTES,
            contention_dxgi_margin_bytes: DEFAULT_CONTENTION_DXGI_MARGIN_BYTES,
            spill_recovery_margin_bytes: DEFAULT_SPILL_RECOVERY_MARGIN_BYTES,
            conservative_headroom_bytes: floor,
            contention_drop_threshold_bytes: 256 * MIB,
            shrink_hysteresis_bytes: 64 * MIB,
            grow_hysteresis_bytes: 128 * MIB,
            poll_interval_ms: 100,
            pressure_poll_interval_ms: 25,
            grow_cooldown_ms: 1_500,
            fixed_headroom_mode: false,
        }
    }

    /// Tight-pack elastic WDDM policy targeting safe dynamic headroom below live DXGI `Budget`
    /// while enforcing `NonLocalUsageDelta == 0 MiB`.
    pub const fn tight_pack() -> Self {
        Self {
            tight_pack_bps: DEFAULT_TIGHT_PACK_BPS,
            contention_budget_bps: DEFAULT_TIGHT_PACK_BPS,
            idle_dxgi_margin_bytes: DEFAULT_IDLE_DXGI_MARGIN_BYTES,
            contention_dxgi_margin_bytes: DEFAULT_CONTENTION_DXGI_MARGIN_BYTES,
            spill_recovery_margin_bytes: DEFAULT_SPILL_RECOVERY_MARGIN_BYTES,
            conservative_headroom_bytes: DEFAULT_CONSERVATIVE_HEADROOM_BYTES,
            contention_drop_threshold_bytes: 256 * MIB,
            shrink_hysteresis_bytes: 64 * MIB,
            grow_hysteresis_bytes: 128 * MIB,
            poll_interval_ms: 100,
            pressure_poll_interval_ms: 25,
            grow_cooldown_ms: 1_500,
            fixed_headroom_mode: false,
        }
    }

    /// Legacy conservative WDDM policy (`1,400 MiB` fixed headroom below effective DXGI budget).
    pub const fn conservative() -> Self {
        Self::fixed_headroom(DEFAULT_CONSERVATIVE_HEADROOM_BYTES)
    }

    /// Fixed-headroom policy preserving explicit caller-specified `wddm_headroom_bytes` while
    /// still enabling lock-free periodic DXGI polling and shrink/grow watermark actions.
    pub const fn fixed_headroom(headroom_bytes: u64) -> Self {
        let contention = max_u64(headroom_bytes, DEFAULT_CONTENTION_DXGI_MARGIN_BYTES);
        let spill = max_u64(headroom_bytes, DEFAULT_SPILL_RECOVERY_MARGIN_BYTES);
        Self {
            tight_pack_bps: 10_000,
            contention_budget_bps: 10_000,
            idle_dxgi_margin_bytes: headroom_bytes,
            contention_dxgi_margin_bytes: contention,
            spill_recovery_margin_bytes: spill,
            conservative_headroom_bytes: headroom_bytes,
            contention_drop_threshold_bytes: 256 * MIB,
            shrink_hysteresis_bytes: 64 * MIB,
            grow_hysteresis_bytes: 128 * MIB,
            poll_interval_ms: 100,
            pressure_poll_interval_ms: 25,
            grow_cooldown_ms: 1_500,
            fixed_headroom_mode: true,
        }
    }

    /// Computes `(hard_ceiling_bytes, effective_headroom_bytes, pressure_level)` from live DXGI
    /// telemetry and backoff state.
    ///
    /// Guarantees:
    /// - `hard_ceiling_bytes <= min(total_vram_bytes, live_dxgi_budget_bytes)`
    /// - `effective_headroom_bytes == min(total_vram_bytes, live_dxgi_budget_bytes) - hard_ceiling_bytes`
    /// - When idle on a 16 GiB RTX 5080 (`15,977 MiB` dedicated, `15,209 MiB` live DXGI budget),
    ///   `tight_pack()` yields `14,858 MiB` (`93.0%` of dedicated VRAM, `351 MiB` cushion strictly
    ///   below live DXGI budget on top of WDDM's `768 MiB` OS reserve).
    pub const fn compute_ceiling(
        &self,
        total_vram_bytes: u64,
        live_dxgi_budget_bytes: u64,
        peak_dxgi_budget_bytes: u64,
        non_local_spill_delta_bytes: u64,
        backoff_step: u32,
    ) -> (u64, u64, VramPressureLevel) {
        let effective_total = min_u64(live_dxgi_budget_bytes, total_vram_bytes);
        if effective_total == 0 {
            return (0, 0, VramPressureLevel::SpillRecovery);
        }

        if self.fixed_headroom_mode {
            let extra_backoff = match backoff_step {
                0 => 0,
                1 => 256 * MIB,
                2 => 512 * MIB,
                _ => 768 * MIB,
            };
            let level = if non_local_spill_delta_bytes > 0 {
                VramPressureLevel::SpillRecovery
            } else if peak_dxgi_budget_bytes.saturating_sub(effective_total)
                >= self.contention_drop_threshold_bytes
            {
                VramPressureLevel::Contention
            } else {
                VramPressureLevel::Idle
            };
            let margin = if non_local_spill_delta_bytes > 0 {
                self.spill_recovery_margin_bytes
                    .saturating_add(non_local_spill_delta_bytes)
                    .saturating_add(extra_backoff)
            } else {
                self.idle_dxgi_margin_bytes.saturating_add(extra_backoff)
            };
            let ceiling = effective_total.saturating_sub(margin);
            let headroom = effective_total.saturating_sub(ceiling);
            return (ceiling, headroom, level);
        }

        let idle_floor_bps: u32 = if total_vram_bytes >= 12 * 1024 * MIB {
            9_000
        } else {
            8_200
        };
        let idle_floor = bps_of(total_vram_bytes, idle_floor_bps);
        let drop_from_peak = peak_dxgi_budget_bytes.saturating_sub(effective_total);

        let level = if non_local_spill_delta_bytes > 0 {
            VramPressureLevel::SpillRecovery
        } else if drop_from_peak >= self.contention_drop_threshold_bytes
            || effective_total < idle_floor
        {
            VramPressureLevel::Contention
        } else {
            VramPressureLevel::Idle
        };

        let backoff_add = match backoff_step {
            0 => 0,
            1 => 256 * MIB,
            2 => 512 * MIB,
            _ => self.conservative_headroom_bytes,
        };

        let dedicated_cap = bps_of(total_vram_bytes, self.tight_pack_bps);

        let raw_ceiling = match level {
            VramPressureLevel::Idle => {
                let margin = if backoff_step >= 3 {
                    self.conservative_headroom_bytes
                } else {
                    self.idle_dxgi_margin_bytes.saturating_add(backoff_add)
                };
                let max_margin = effective_total / 4;
                let bounded_margin = if margin > max_margin && backoff_step == 0 {
                    max_margin
                } else {
                    margin
                };
                let dxgi_cap = effective_total.saturating_sub(bounded_margin);
                let base_cap = min_u64(dedicated_cap, dxgi_cap);
                if backoff_step >= 3 {
                    let cons_cap = effective_total.saturating_sub(self.conservative_headroom_bytes);
                    min_u64(cons_cap, base_cap)
                } else {
                    base_cap.saturating_sub(backoff_add)
                }
            }
            VramPressureLevel::Contention => {
                let margin = if backoff_step >= 3 {
                    self.conservative_headroom_bytes
                } else {
                    self.contention_dxgi_margin_bytes.saturating_add(backoff_add)
                };
                let pct_cap = bps_of(effective_total, self.contention_budget_bps);
                let margin_cap = effective_total.saturating_sub(margin);
                min_u64(dedicated_cap, min_u64(pct_cap, margin_cap))
            }
            VramPressureLevel::SpillRecovery => {
                let margin = self
                    .spill_recovery_margin_bytes
                    .saturating_add(non_local_spill_delta_bytes)
                    .saturating_add(if backoff_step >= 3 {
                        self.conservative_headroom_bytes
                            .saturating_sub(self.spill_recovery_margin_bytes)
                    } else {
                        backoff_add
                    });
                let pct_cap = bps_of(effective_total, 9_000);
                let margin_cap = effective_total.saturating_sub(margin);
                min_u64(pct_cap, margin_cap)
            }
        };

        let aligned_ceiling = min_u64(align_down_4k(raw_ceiling), effective_total);
        let effective_headroom = effective_total.saturating_sub(aligned_ceiling);
        (aligned_ceiling, effective_headroom, level)
    }
}

/// Explicit per-component VRAM plan parameterized from measured hardware budgets and model
/// component footprints (zero hardcoded GPU SKU or model size defaults).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelVramPlan {
    pub total_vram_bytes: u64,
    pub wddm_headroom_bytes: u64,
    pub static_backbone_bytes: u64,
    pub mtp_blk40_bytes: u64,
    pub kv_and_ssm_bytes: u64,
    pub graph_workspace_bytes: u64,
    pub moe_cache_budget_bytes: u64,
}

impl ModelVramPlan {
    /// Builds a parameterized VRAM plan from explicit component byte budgets and an
    /// [`ElasticWddmPolicy`] for any GPU size (8 GB RTX 5050 through 96 GB RTX PRO / 128 GB GB10).
    #[allow(clippy::too_many_arguments)]
    pub fn from_components(
        total_vram_bytes: u64,
        live_dxgi_budget_bytes: u64,
        static_backbone_bytes: u64,
        mtp_blk40_bytes: u64,
        kv_and_ssm_bytes: u64,
        graph_workspace_bytes: u64,
        policy: &ElasticWddmPolicy,
    ) -> Self {
        let (hard_ceiling, wddm_headroom_bytes, _) = policy.compute_ceiling(
            total_vram_bytes,
            live_dxgi_budget_bytes,
            live_dxgi_budget_bytes,
            0,
            0,
        );
        let non_cache = static_backbone_bytes
            .saturating_add(mtp_blk40_bytes)
            .saturating_add(kv_and_ssm_bytes)
            .saturating_add(graph_workspace_bytes);
        let moe_cache_budget_bytes = hard_ceiling.saturating_sub(non_cache);

        Self {
            total_vram_bytes,
            wddm_headroom_bytes,
            static_backbone_bytes,
            mtp_blk40_bytes,
            kv_and_ssm_bytes,
            graph_workspace_bytes,
            moe_cache_budget_bytes,
        }
    }

    /// Parameterized constructor driven directly by measured startup bandwidths and probed
    /// dynamic VRAM/RAM budgets (`ddr_gbps`, `pcie_gbps`, `usable_vram`, `ram_avail`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_measured_bandwidth(
        ddr_gbps: f32,
        pcie_gbps: f32,
        usable_vram: u64,
        ram_avail: u64,
        static_backbone_bytes: u64,
        mtp_blk40_bytes: u64,
        kv_and_ssm_bytes: u64,
        graph_workspace_bytes: u64,
    ) -> Self {
        let _ = (ddr_gbps, pcie_gbps, ram_avail);
        let aligned_usable = align_down_4k(usable_vram);
        let reserve = dynamic_wddm_reserve_floor(aligned_usable.saturating_add(DYNAMIC_WDDM_MIN_RESERVE_BYTES));
        let non_cache = static_backbone_bytes
            .saturating_add(mtp_blk40_bytes)
            .saturating_add(kv_and_ssm_bytes)
            .saturating_add(graph_workspace_bytes);
        let moe_cache_budget_bytes = aligned_usable.saturating_sub(non_cache);

        Self {
            total_vram_bytes: aligned_usable.saturating_add(reserve),
            wddm_headroom_bytes: reserve,
            static_backbone_bytes,
            mtp_blk40_bytes,
            kv_and_ssm_bytes,
            graph_workspace_bytes,
            moe_cache_budget_bytes,
        }
    }

    /// Sum of fixed non-MoE-cache reservations (`static + blk.40 MTP + KV/SSM + CUDA Graph`).
    #[inline]
    pub const fn fixed_non_cache_bytes(&self) -> u64 {
        self.static_backbone_bytes
            .saturating_add(self.mtp_blk40_bytes)
            .saturating_add(self.kv_and_ssm_bytes)
            .saturating_add(self.graph_workspace_bytes)
    }

    /// Effective hard VRAM ceiling represented by this plan (`fixed_non_cache + moe_cache_budget`).
    #[inline]
    pub const fn hard_ceiling_bytes(&self) -> u64 {
        self.fixed_non_cache_bytes()
            .saturating_add(self.moe_cache_budget_bytes)
    }

    /// Exact count of 4 KiB-aligned MoE expert slots fitting inside `moe_cache_budget_bytes`.
    #[inline]
    pub fn total_resident_expert_slots(
        &self,
        expert_slab_bytes: u64,
        max_total_experts: usize,
    ) -> usize {
        if expert_slab_bytes == 0 || max_total_experts == 0 {
            return 0;
        }
        let stride = (expert_slab_bytes.saturating_add(SLAB_ALIGN_4K - 1)) & !(SLAB_ALIGN_4K - 1);
        if stride == 0 {
            return 0;
        }
        ((self.moe_cache_budget_bytes / stride) as usize).min(max_total_experts)
    }

    /// Mean resident experts per MoE layer fitting inside `moe_cache_budget_bytes`.
    #[inline]
    pub fn resident_experts_per_layer(
        &self,
        expert_slab_bytes: u64,
        num_moe_layers: u64,
        experts_per_layer: u32,
    ) -> u32 {
        if expert_slab_bytes == 0 || num_moe_layers == 0 || experts_per_layer == 0 {
            return 0;
        }
        let max_total = (num_moe_layers as usize).saturating_mul(experts_per_layer as usize);
        let slots = self.total_resident_expert_slots(expert_slab_bytes, max_total);
        ((slots as u64) / num_moe_layers).min(experts_per_layer as u64) as u32
    }
}

/// Lock-free diagnostic snapshot of the live WDDM DXGI telemetry and governor state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DxgiPollTelemetry {
    pub local_budget_bytes: u64,
    pub local_usage_bytes: u64,
    pub non_local_budget_bytes: u64,
    pub non_local_usage_bytes: u64,
    pub non_local_spill_delta_bytes: u64,
    pub hard_ceiling_bytes: u64,
    pub effective_headroom_bytes: u64,
    pub pressure_level: VramPressureLevel,
    pub backoff_step: u32,
    pub poll_count: u64,
    pub fast_skip_count: u64,
}

/// RAII guard resetting `poll_in_flight` even if a DXGI query panics or returns early.
struct PollFlightGuard<'a>(&'a AtomicBool);

impl Drop for PollFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Lock-free atomic state shared across `&self` hot-path `refresh_if_stale` callers.
#[derive(Debug)]
struct AtomicDxgiState {
    last_poll_ns: AtomicU64,
    poll_interval_ns: AtomicU64,
    poll_in_flight: AtomicBool,
    local_budget_bytes: AtomicU64,
    local_usage_bytes: AtomicU64,
    non_local_budget_bytes: AtomicU64,
    non_local_usage_bytes: AtomicU64,
    peak_dxgi_budget_bytes: AtomicU64,
    hard_ceiling_bytes: AtomicU64,
    effective_headroom_bytes: AtomicU64,
    last_shrink_ns: AtomicU64,
    last_spill_delta_bytes: AtomicU64,
    pressure_level: AtomicU32,
    backoff_step: AtomicU32,
    poll_count: AtomicU64,
    fast_skip_count: AtomicU64,
}

impl AtomicDxgiState {
    fn new(
        total_vram_bytes: u64,
        live_dxgi_budget_bytes: u64,
        policy: &ElasticWddmPolicy,
        initial_sample: Option<&DxgiVideoMemorySample>,
    ) -> Self {
        let local_budget = initial_sample
            .map(|s| s.local_budget_bytes)
            .unwrap_or(live_dxgi_budget_bytes);
        let local_usage = initial_sample.map(|s| s.local_usage_bytes).unwrap_or(0);
        let non_local_budget = initial_sample.map(|s| s.non_local_budget_bytes).unwrap_or(0);
        let non_local_usage = initial_sample.map(|s| s.non_local_usage_bytes).unwrap_or(0);
        let last_poll_ns = if initial_sample.is_some() {
            monotonic_now_ns()
        } else {
            0
        };
        let (hard_ceiling, headroom, level) =
            policy.compute_ceiling(total_vram_bytes, local_budget, local_budget, 0, 0);

        Self {
            last_poll_ns: AtomicU64::new(last_poll_ns),
            poll_interval_ns: AtomicU64::new(policy.poll_interval_ms.saturating_mul(NS_PER_MS)),
            poll_in_flight: AtomicBool::new(false),
            local_budget_bytes: AtomicU64::new(local_budget),
            local_usage_bytes: AtomicU64::new(local_usage),
            non_local_budget_bytes: AtomicU64::new(non_local_budget),
            non_local_usage_bytes: AtomicU64::new(non_local_usage),
            peak_dxgi_budget_bytes: AtomicU64::new(local_budget),
            hard_ceiling_bytes: AtomicU64::new(hard_ceiling),
            effective_headroom_bytes: AtomicU64::new(headroom),
            last_shrink_ns: AtomicU64::new(0),
            last_spill_delta_bytes: AtomicU64::new(0),
            pressure_level: AtomicU32::new(level as u32),
            backoff_step: AtomicU32::new(0),
            poll_count: AtomicU64::new(u64::from(initial_sample.is_some())),
            fast_skip_count: AtomicU64::new(0),
        }
    }

    fn clone_snapshot(&self) -> Self {
        Self {
            last_poll_ns: AtomicU64::new(self.last_poll_ns.load(Ordering::Acquire)),
            poll_interval_ns: AtomicU64::new(self.poll_interval_ns.load(Ordering::Acquire)),
            poll_in_flight: AtomicBool::new(false),
            local_budget_bytes: AtomicU64::new(self.local_budget_bytes.load(Ordering::Acquire)),
            local_usage_bytes: AtomicU64::new(self.local_usage_bytes.load(Ordering::Acquire)),
            non_local_budget_bytes: AtomicU64::new(
                self.non_local_budget_bytes.load(Ordering::Acquire),
            ),
            non_local_usage_bytes: AtomicU64::new(
                self.non_local_usage_bytes.load(Ordering::Acquire),
            ),
            peak_dxgi_budget_bytes: AtomicU64::new(
                self.peak_dxgi_budget_bytes.load(Ordering::Acquire),
            ),
            hard_ceiling_bytes: AtomicU64::new(self.hard_ceiling_bytes.load(Ordering::Acquire)),
            effective_headroom_bytes: AtomicU64::new(
                self.effective_headroom_bytes.load(Ordering::Acquire),
            ),
            last_shrink_ns: AtomicU64::new(self.last_shrink_ns.load(Ordering::Acquire)),
            last_spill_delta_bytes: AtomicU64::new(
                self.last_spill_delta_bytes.load(Ordering::Acquire),
            ),
            pressure_level: AtomicU32::new(self.pressure_level.load(Ordering::Acquire)),
            backoff_step: AtomicU32::new(self.backoff_step.load(Ordering::Acquire)),
            poll_count: AtomicU64::new(self.poll_count.load(Ordering::Acquire)),
            fast_skip_count: AtomicU64::new(self.fast_skip_count.load(Ordering::Acquire)),
        }
    }
}

/// Live WDDM elastic zero-spill guard wrapping `oflo_tensor::WddmVramBudget` with lock-free
/// periodic DXGI telemetry and `VramPressureAction` shrink/grow watermark signals.
#[derive(Debug)]
pub struct WddmBudgetGuard {
    budget: WddmVramBudget,
    policy: ElasticWddmPolicy,
    mtp_reserved_bytes: u64,
    baseline_non_local_usage: AtomicU64,
    target_moe_cache_cap_bytes: Option<u64>,
    last_sample: Option<DxgiVideoMemorySample>,
    telemetry: AtomicDxgiState,
}

/// Alias matching the architecture spec name (`WddmVramGuard`).
pub type WddmVramGuard = WddmBudgetGuard;

impl Clone for WddmBudgetGuard {
    fn clone(&self) -> Self {
        Self {
            budget: self.budget,
            policy: self.policy,
            mtp_reserved_bytes: self.mtp_reserved_bytes,
            baseline_non_local_usage: AtomicU64::new(
                self.baseline_non_local_usage.load(Ordering::Acquire),
            ),
            target_moe_cache_cap_bytes: self.target_moe_cache_cap_bytes,
            last_sample: self.last_sample.clone(),
            telemetry: self.telemetry.clone_snapshot(),
        }
    }
}

impl WddmBudgetGuard {
    /// Creates a guard with an explicit fixed WDDM headroom floor (preserving legacy behavior)
    /// plus lock-free periodic DXGI polling and elastic watermark evaluation.
    pub fn new(device_id: u8, total_vram_bytes: u64, wddm_headroom_bytes: u64) -> Self {
        let policy = ElasticWddmPolicy::fixed_headroom(wddm_headroom_bytes);
        Self::with_policy(device_id, total_vram_bytes, total_vram_bytes, policy)
    }

    /// Creates a deterministic guard parameterized from measured host bandwidths and dynamically
    /// probed usable VRAM and available host RAM (`ddr_gbps`, `pcie_gbps`, `usable_vram`, `ram_avail`).
    pub fn from_measured_bandwidth(
        device_id: u8,
        ddr_gbps: f32,
        pcie_gbps: f32,
        usable_vram: u64,
        ram_avail: u64,
    ) -> Self {
        let _ = (ddr_gbps, pcie_gbps, ram_avail);
        let aligned_usable = align_down_4k(usable_vram);
        let policy = ElasticWddmPolicy::fixed_headroom(0);
        Self::with_policy(device_id, aligned_usable, aligned_usable, policy)
    }

    /// Creates a deterministic tight-pack elastic guard without calling live DXGI.
    pub fn new_tight_pack(
        device_id: u8,
        total_vram_bytes: u64,
        live_dxgi_budget_bytes: u64,
    ) -> Self {
        Self::with_policy(
            device_id,
            total_vram_bytes,
            live_dxgi_budget_bytes,
            ElasticWddmPolicy::dynamic_for_vram(total_vram_bytes),
        )
    }

    /// Creates a deterministic guard with a custom `ElasticWddmPolicy`.
    pub fn with_policy(
        device_id: u8,
        total_vram_bytes: u64,
        live_dxgi_budget_bytes: u64,
        policy: ElasticWddmPolicy,
    ) -> Self {
        let (_, headroom, _) = policy.compute_ceiling(
            total_vram_bytes,
            live_dxgi_budget_bytes,
            live_dxgi_budget_bytes,
            0,
            0,
        );
        let mut budget = WddmVramBudget::new(device_id, total_vram_bytes, headroom);
        budget.update_live_dxgi_budget(live_dxgi_budget_bytes);
        let telemetry = AtomicDxgiState::new(total_vram_bytes, live_dxgi_budget_bytes, &policy, None);
        Self {
            budget,
            policy,
            mtp_reserved_bytes: 0,
            baseline_non_local_usage: AtomicU64::new(0),
            target_moe_cache_cap_bytes: None,
            last_sample: None,
            telemetry,
        }
    }

    /// Initializes the guard from the live Windows DXGI primary discrete adapter using an explicit
    /// headroom floor (backward-compatible constructor).
    pub fn from_live_dxgi(device_id: u8, wddm_headroom_bytes: u64) -> Result<Self, TierError> {
        let policy = ElasticWddmPolicy::fixed_headroom(wddm_headroom_bytes);
        Self::from_live_dxgi_with_policy(device_id, policy)
    }

    /// Initializes the guard from the live Windows DXGI primary discrete adapter using the
    /// tight-pack elastic WDDM policy (`~93%` dedicated VRAM, `>= 320 MiB` live DXGI idle margin).
    pub fn from_live_dxgi_tight_pack(device_id: u8) -> Result<Self, TierError> {
        Self::from_live_dxgi_with_policy(device_id, ElasticWddmPolicy::tight_pack())
    }

    /// Initializes the guard from the live Windows DXGI primary discrete adapter with a custom
    /// `ElasticWddmPolicy`.
    pub fn from_live_dxgi_with_policy(
        device_id: u8,
        policy: ElasticWddmPolicy,
    ) -> Result<Self, TierError> {
        let sample = query_primary_dxgi_memory_info()?;
        let (_, headroom, _) = policy.compute_ceiling(
            sample.dedicated_vram_bytes,
            sample.local_budget_bytes,
            sample.local_budget_bytes,
            0,
            0,
        );
        let mut budget = WddmVramBudget::new(device_id, sample.dedicated_vram_bytes, headroom);
        budget.update_live_dxgi_budget(sample.local_budget_bytes);
        let baseline_non_local_usage = sample.non_local_usage_bytes;
        let telemetry = AtomicDxgiState::new(
            sample.dedicated_vram_bytes,
            sample.local_budget_bytes,
            &policy,
            Some(&sample),
        );
        Ok(Self {
            budget,
            policy,
            mtp_reserved_bytes: 0,
            baseline_non_local_usage: AtomicU64::new(baseline_non_local_usage),
            target_moe_cache_cap_bytes: None,
            last_sample: Some(sample),
            telemetry,
        })
    }

    /// Re-queries `IDXGIAdapter3::QueryVideoMemoryInfo` (LOCAL + NON_LOCAL) using the cached
    /// adapter handle, updates the elastic ceiling and `WddmVramBudget`, and returns the sample.
    pub fn refresh_from_dxgi(&mut self) -> Result<DxgiVideoMemorySample, TierError> {
        let sample = query_primary_dxgi_memory_info()?;
        let _ = self.ingest_dxgi_sample(sample.clone());
        Ok(sample)
    }

    /// Fast lock-free periodic DXGI headroom poller safe to call on `&self` from hot decode/prefill
    /// paths across multiple threads.
    ///
    /// - **Fast path (within TTL):** performs a single monotonic clock read + `AtomicU64::load`
    ///   with zero locks, zero syscalls, and zero heap allocations, returning the current
    ///   `VramPressureAction`.
    /// - **Stale path (TTL expired):** uses a lock-free `compare_exchange` gate so only one thread
    ///   queries the cached `IDXGIAdapter3` handle (zero allocations), updates all atomic ceilings
    ///   and hysteresis timestamps, and returns the fresh `VramPressureAction`. Concurrent threads
    ///   never block or spin.
    pub fn refresh_if_stale(&self) -> Result<VramPressureAction, TierError> {
        let now_ns = monotonic_now_ns();
        let last_ns = self.telemetry.last_poll_ns.load(Ordering::Acquire);
        let interval_ns = self.effective_poll_interval_ns();

        if last_ns != 0 && now_ns.saturating_sub(last_ns) < interval_ns {
            self.telemetry
                .fast_skip_count
                .fetch_add(1, Ordering::Relaxed);
            return Ok(self.evaluate_pressure_at(now_ns));
        }

        // Lock-free single-flight gate: if another thread is mid-query, return immediately without blocking.
        if self
            .telemetry
            .poll_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.telemetry
                .fast_skip_count
                .fetch_add(1, Ordering::Relaxed);
            return Ok(self.evaluate_pressure_at(now_ns));
        }
        let _flight = PollFlightGuard(&self.telemetry.poll_in_flight);

        // Re-check timestamp after acquiring the single-flight slot to avoid back-to-back redundant queries.
        let latest_ns = self.telemetry.last_poll_ns.load(Ordering::Acquire);
        if latest_ns != 0 && now_ns.saturating_sub(latest_ns) < interval_ns {
            self.telemetry
                .fast_skip_count
                .fetch_add(1, Ordering::Relaxed);
            return Ok(self.evaluate_pressure_at(now_ns));
        }

        let counters = win_dxgi::query_cached_dxgi_counters()?;
        Ok(self.ingest_live_counters_at(
            counters.local_budget_bytes,
            counters.local_usage_bytes,
            counters.non_local_budget_bytes,
            counters.non_local_usage_bytes,
            now_ns,
        ))
    }

    /// Mutable counterpart to `refresh_if_stale` that also synchronizes any freshly polled live
    /// DXGI budget and elastic headroom back into `self.budget` (`WddmVramBudget`).
    pub fn refresh_if_stale_mut(&mut self) -> Result<VramPressureAction, TierError> {
        let before_polls = self.telemetry.poll_count.load(Ordering::Acquire);
        let action = self.refresh_if_stale()?;
        let after_polls = self.telemetry.poll_count.load(Ordering::Acquire);
        if after_polls != before_polls {
            self.sync_budget_from_telemetry();
        }
        Ok(action)
    }

    /// Synchronizes the latest lock-free atomic DXGI telemetry into `self.budget` and `self.last_sample`.
    pub fn sync_budget_from_telemetry(&mut self) {
        let local_budget = self.telemetry.local_budget_bytes.load(Ordering::Acquire);
        let local_usage = self.telemetry.local_usage_bytes.load(Ordering::Acquire);
        let non_local_budget = self.telemetry.non_local_budget_bytes.load(Ordering::Acquire);
        let non_local_usage = self.telemetry.non_local_usage_bytes.load(Ordering::Acquire);
        let headroom = self
            .telemetry
            .effective_headroom_bytes
            .load(Ordering::Acquire);

        self.budget.update_live_dxgi_budget(local_budget);
        self.budget.wddm_headroom_bytes = headroom;
        if let Some(ref mut sample) = self.last_sample {
            sample.local_budget_bytes = local_budget;
            sample.local_usage_bytes = local_usage;
            sample.non_local_budget_bytes = non_local_budget;
            sample.non_local_usage_bytes = non_local_usage;
        }
    }

    /// Rebases the expected `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL` usage baseline to the latest
    /// live DXGI sample (call after intentionally allocating `CU_MEMHOSTALLOC_DEVICEMAP` pinned
    /// host DDR5 pools so only subsequent unexpected WDDM GPU spills count as spill delta).
    pub fn rebase_non_local_baseline(&self) -> Result<u64, TierError> {
        let counters = win_dxgi::query_cached_dxgi_counters()?;
        self.baseline_non_local_usage
            .store(counters.non_local_usage_bytes, Ordering::Release);
        self.telemetry
            .non_local_usage_bytes
            .store(counters.non_local_usage_bytes, Ordering::Release);
        self.telemetry
            .last_spill_delta_bytes
            .store(0, Ordering::Release);
        Ok(counters.non_local_usage_bytes)
    }

    /// Ingests an explicit `DxgiVideoMemorySample` (used by `refresh_from_dxgi` and deterministic
    /// desktop-pressure tests), updating both `self.budget` and lock-free atomic telemetry.
    pub fn ingest_dxgi_sample(&mut self, sample: DxgiVideoMemorySample) -> VramPressureAction {
        if self.last_sample.is_none() && self.telemetry.poll_count.load(Ordering::Acquire) == 0 {
            self.baseline_non_local_usage
                .store(sample.non_local_usage_bytes, Ordering::Release);
        }
        let now_ns = monotonic_now_ns();
        let action = self.ingest_live_counters_at(
            sample.local_budget_bytes,
            sample.local_usage_bytes,
            sample.non_local_budget_bytes,
            sample.non_local_usage_bytes,
            now_ns,
        );
        self.last_sample = Some(sample);
        self.sync_budget_from_telemetry();
        action
    }

    /// Lock-free core state transition ingesting live DXGI counters at a caller-provided monotonic
    /// timestamp (`now_ns >= 1`). Used both by `refresh_if_stale` and deterministic unit tests.
    pub fn ingest_live_counters_at(
        &self,
        local_budget_bytes: u64,
        local_usage_bytes: u64,
        non_local_budget_bytes: u64,
        non_local_usage_bytes: u64,
        now_ns: u64,
    ) -> VramPressureAction {
        let clamped_budget = local_budget_bytes.min(self.budget.total_vram_bytes);
        let is_first_poll = self.telemetry.poll_count.load(Ordering::Acquire) == 0;
        let peak_budget = if is_first_poll {
            self.telemetry
                .peak_dxgi_budget_bytes
                .store(clamped_budget, Ordering::Release);
            clamped_budget
        } else {
            self.telemetry
                .peak_dxgi_budget_bytes
                .fetch_max(clamped_budget, Ordering::AcqRel)
                .max(clamped_budget)
        };

        let baseline_non_local = self.baseline_non_local_usage.load(Ordering::Acquire);
        let spill_delta = non_local_usage_bytes.saturating_sub(baseline_non_local);
        let prev_spill = self
            .telemetry
            .last_spill_delta_bytes
            .swap(spill_delta, Ordering::AcqRel);

        let mut backoff_step = self.telemetry.backoff_step.load(Ordering::Acquire);
        if spill_delta > prev_spill {
            backoff_step = (backoff_step + 1).min(3);
            self.telemetry
                .backoff_step
                .store(backoff_step, Ordering::Release);
            self.telemetry
                .last_shrink_ns
                .store(now_ns, Ordering::Release);
        } else if spill_delta == 0 && backoff_step > 0 {
            let last_shrink = self.telemetry.last_shrink_ns.load(Ordering::Acquire);
            let cooldown_ns = self.policy.grow_cooldown_ms.saturating_mul(NS_PER_MS);
            if last_shrink == 0 || now_ns.saturating_sub(last_shrink) >= cooldown_ns {
                backoff_step = backoff_step.saturating_sub(1);
                self.telemetry
                    .backoff_step
                    .store(backoff_step, Ordering::Release);
                self.telemetry
                    .last_shrink_ns
                    .store(now_ns, Ordering::Release);
            }
        }

        let (hard_ceiling, effective_headroom, level) = self.policy.compute_ceiling(
            self.budget.total_vram_bytes,
            clamped_budget,
            peak_budget,
            spill_delta,
            backoff_step,
        );

        self.telemetry
            .local_budget_bytes
            .store(clamped_budget, Ordering::Release);
        self.telemetry
            .local_usage_bytes
            .store(local_usage_bytes, Ordering::Release);
        self.telemetry
            .non_local_budget_bytes
            .store(non_local_budget_bytes, Ordering::Release);
        self.telemetry
            .non_local_usage_bytes
            .store(non_local_usage_bytes, Ordering::Release);
        self.telemetry
            .hard_ceiling_bytes
            .store(hard_ceiling, Ordering::Release);
        self.telemetry
            .effective_headroom_bytes
            .store(effective_headroom, Ordering::Release);
        self.telemetry
            .pressure_level
            .store(level as u32, Ordering::Release);
        self.telemetry.last_poll_ns.store(now_ns, Ordering::Release);
        self.telemetry.poll_count.fetch_add(1, Ordering::Relaxed);

        let action = self.evaluate_pressure_at(now_ns);
        if matches!(action, VramPressureAction::ShrinkCache(_)) {
            self.telemetry
                .last_shrink_ns
                .store(now_ns, Ordering::Release);
        }
        action
    }

    /// Evaluates the current elastic watermark signal (`Hold | ShrinkCache | GrowCache`) without
    /// querying DXGI, using the latest lock-free telemetry and committed reservations.
    #[inline]
    pub fn pressure_action(&self) -> VramPressureAction {
        self.evaluate_pressure_at(monotonic_now_ns())
    }

    /// Evaluates the elastic watermark signal at an explicit monotonic timestamp (`now_ns`).
    pub fn evaluate_pressure_at(&self, now_ns: u64) -> VramPressureAction {
        let hard_ceiling = self.live_hard_ceiling_bytes();
        let local_usage = self.telemetry.local_usage_bytes.load(Ordering::Acquire);
        let committed = self.budget.committed_bytes();
        let moe_cache = self.budget.moe_cache_pool_bytes;
        let effective_used = committed.max(local_usage);
        let spill_delta = self.non_local_spill_delta_bytes();

        // 1. Shrink watermark: enforce zero Windows Shared GPU Memory spill (`NonLocalUsageDelta == 0`)
        //    and keep effective usage strictly at or below the elastic hard ceiling.
        if spill_delta > 0 || effective_used > hard_ceiling {
            let excess = effective_used.saturating_sub(hard_ceiling);
            let base_shrink = excess.max(spill_delta);
            let with_hysteresis = base_shrink.saturating_add(self.policy.shrink_hysteresis_bytes);
            let shrink_bytes = if moe_cache > 0 {
                if base_shrink >= moe_cache {
                    base_shrink
                } else {
                    with_hysteresis.min(moe_cache)
                }
            } else {
                base_shrink
            };
            if shrink_bytes > 0 {
                return VramPressureAction::ShrinkCache(shrink_bytes);
            }
        }

        // 2. Grow watermark: never grow while any non-local spill exists or during post-shrink cooldown.
        if spill_delta > 0 {
            return VramPressureAction::Hold;
        }
        let last_shrink = self.telemetry.last_shrink_ns.load(Ordering::Acquire);
        let cooldown_ns = self.policy.grow_cooldown_ms.saturating_mul(NS_PER_MS);
        if last_shrink != 0 && now_ns.saturating_sub(last_shrink) < cooldown_ns {
            return VramPressureAction::Hold;
        }

        let mut available_headroom = align_down_4k(hard_ceiling.saturating_sub(effective_used));
        if let Some(cap) = self.target_moe_cache_cap_bytes {
            let remaining_model_need = cap.saturating_sub(moe_cache);
            available_headroom = available_headroom.min(remaining_model_need);
        }

        if available_headroom >= self.policy.grow_hysteresis_bytes {
            VramPressureAction::GrowCache(available_headroom)
        } else {
            VramPressureAction::Hold
        }
    }

    /// Applies an explicit `ModelVramPlan` transactionally (reserving static backbone + `blk.40`
    /// MTP, KV/DeltaNet SSM, and CUDA Graph workspace) and returns remaining bytes available for
    /// dynamic `VramCached` MoE expert slots. Rolls back all partial reservations on error.
    pub fn apply_model_plan(&mut self, plan: &ModelVramPlan) -> Result<u64, BudgetError> {
        self.sync_budget_from_telemetry();
        let snapshot = self.budget;
        let prev_mtp = self.mtp_reserved_bytes;

        let res = (|| -> Result<u64, BudgetError> {
            self.budget.try_reserve(
                VramAllocationKind::StaticWeights,
                plan.static_backbone_bytes + plan.mtp_blk40_bytes,
            )?;
            self.mtp_reserved_bytes = plan.mtp_blk40_bytes;
            self.budget
                .try_reserve(VramAllocationKind::KvAndSsmState, plan.kv_and_ssm_bytes)?;
            self.budget
                .try_reserve(VramAllocationKind::GraphWorkspace, plan.graph_workspace_bytes)?;
            Ok(self.budget.available_for_moe_cache())
        })();

        if res.is_err() {
            self.budget = snapshot;
            self.mtp_reserved_bytes = prev_mtp;
        }
        res
    }

    /// Syncs the latest live DXGI ceiling into `self.budget` and attempts a hard-bounded reservation.
    pub fn try_reserve(&mut self, kind: VramAllocationKind, bytes: u64) -> Result<(), BudgetError> {
        self.sync_budget_from_telemetry();
        self.budget.try_reserve(kind, bytes)
    }

    /// Releases previously reserved VRAM bytes (e.g. after honoring `VramPressureAction::ShrinkCache`).
    pub fn release(&mut self, kind: VramAllocationKind, bytes: u64) {
        self.budget.release(kind, bytes);
    }

    /// Optional upper bound on total MoE cache bytes useful to the loaded model (so `GrowCache`
    /// transitions to `Hold` once 100% of model routed experts fit in VRAM).
    pub fn set_target_moe_cache_cap(&mut self, cap_bytes: Option<u64>) {
        self.target_moe_cache_cap_bytes = cap_bytes;
    }

    /// Dynamically updates the steady-state DXGI polling interval (lock-free).
    pub fn set_poll_interval_ms(&self, interval_ms: u64) {
        self.telemetry
            .poll_interval_ns
            .store(interval_ms.saturating_mul(NS_PER_MS), Ordering::Release);
    }

    #[inline]
    pub fn policy(&self) -> &ElasticWddmPolicy {
        &self.policy
    }

    #[inline]
    pub fn budget(&self) -> &WddmVramBudget {
        &self.budget
    }

    #[inline]
    pub fn budget_mut(&mut self) -> &mut WddmVramBudget {
        &mut self.budget
    }

    #[inline]
    pub fn mtp_reserved_bytes(&self) -> u64 {
        self.mtp_reserved_bytes
    }

    #[inline]
    pub fn last_sample(&self) -> Option<&DxgiVideoMemorySample> {
        self.last_sample.as_ref()
    }

    /// Live hard VRAM ceiling incorporating the latest lock-free DXGI poll.
    #[inline]
    pub fn live_hard_ceiling_bytes(&self) -> u64 {
        if self.telemetry.poll_count.load(Ordering::Acquire) > 0 {
            self.telemetry.hard_ceiling_bytes.load(Ordering::Acquire)
        } else {
            self.budget.hard_ceiling_bytes()
        }
    }

    /// Exact remaining VRAM bytes safe to commit to dynamic `VramCached` MoE slots under the
    /// latest lock-free DXGI telemetry.
    #[inline]
    pub fn live_available_for_moe_cache(&self) -> u64 {
        let local_usage = self.telemetry.local_usage_bytes.load(Ordering::Acquire);
        let used = self.budget.committed_bytes().max(local_usage);
        self.live_hard_ceiling_bytes().saturating_sub(used)
    }

    /// Positive delta in `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL` usage since initialization
    /// (must remain `0` to guarantee zero Windows Shared GPU Memory spill).
    #[inline]
    pub fn non_local_spill_delta_bytes(&self) -> u64 {
        let baseline = self.baseline_non_local_usage.load(Ordering::Acquire);
        if self.telemetry.poll_count.load(Ordering::Acquire) > 0 {
            self.telemetry
                .non_local_usage_bytes
                .load(Ordering::Acquire)
                .saturating_sub(baseline)
        } else {
            self.last_sample
                .as_ref()
                .map(|s| s.non_local_usage_bytes.saturating_sub(baseline))
                .unwrap_or(0)
        }
    }

    /// Bytes of `VramCached` MoE cache that must be evicted if desktop VRAM pressure lowered
    /// the live DXGI budget below current committed allocations.
    #[inline]
    pub fn eviction_bytes_required(&self) -> u64 {
        let local_usage = self.telemetry.local_usage_bytes.load(Ordering::Acquire);
        let used = self.budget.committed_bytes().max(local_usage);
        let live_excess = used.saturating_sub(self.live_hard_ceiling_bytes());
        self.budget.excess_over_ceiling().max(live_excess)
    }

    /// Returns a lock-free diagnostic snapshot of DXGI polling and governor state.
    pub fn telemetry(&self) -> DxgiPollTelemetry {
        DxgiPollTelemetry {
            local_budget_bytes: self.telemetry.local_budget_bytes.load(Ordering::Acquire),
            local_usage_bytes: self.telemetry.local_usage_bytes.load(Ordering::Acquire),
            non_local_budget_bytes: self.telemetry.non_local_budget_bytes.load(Ordering::Acquire),
            non_local_usage_bytes: self.telemetry.non_local_usage_bytes.load(Ordering::Acquire),
            non_local_spill_delta_bytes: self.non_local_spill_delta_bytes(),
            hard_ceiling_bytes: self.live_hard_ceiling_bytes(),
            effective_headroom_bytes: self
                .telemetry
                .effective_headroom_bytes
                .load(Ordering::Acquire),
            pressure_level: VramPressureLevel::from_u32(
                self.telemetry.pressure_level.load(Ordering::Acquire),
            ),
            backoff_step: self.telemetry.backoff_step.load(Ordering::Acquire),
            poll_count: self.telemetry.poll_count.load(Ordering::Acquire),
            fast_skip_count: self.telemetry.fast_skip_count.load(Ordering::Acquire),
        }
    }

    #[inline]
    fn effective_poll_interval_ns(&self) -> u64 {
        let steady_ns = self.telemetry.poll_interval_ns.load(Ordering::Acquire);
        let level = VramPressureLevel::from_u32(
            self.telemetry.pressure_level.load(Ordering::Acquire),
        );
        match level {
            VramPressureLevel::Idle => steady_ns,
            VramPressureLevel::Contention => steady_ns.min(
                self.policy
                    .pressure_poll_interval_ms
                    .saturating_mul(NS_PER_MS),
            ),
            VramPressureLevel::SpillRecovery => steady_ns.min(
                (self.policy.pressure_poll_interval_ms / 2)
                    .max(5)
                    .saturating_mul(NS_PER_MS),
            ),
        }
    }
}

#[cfg(windows)]
mod win_dxgi {
    use super::*;
    use std::ffi::c_void;

    const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;
    const DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL: u32 = 1;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    const IID_IDXGIADAPTER3: Guid = Guid {
        data1: 0x6459_67a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid_low: u32,
        adapter_luid_high: i32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct DxgiQueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    type FnCreateDxgiFactory1 = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
    type FnQueryInterface =
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
    type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
    type FnEnumAdapters1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type FnGetDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
    type FnQueryVideoMemoryInfo =
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut DxgiQueryVideoMemoryInfo) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(
            hModule: *mut c_void,
            lpProcName: *const std::ffi::c_char,
        ) -> *const c_void;
    }

    struct ComGuard(*mut c_void);

    impl ComGuard {
        #[inline]
        fn into_raw(mut self) -> *mut c_void {
            let ptr = self.0;
            self.0 = std::ptr::null_mut();
            ptr
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let vtbl = *(self.0 as *const *const *const c_void);
                    let release = std::mem::transmute::<*const c_void, FnRelease>(*vtbl.add(2));
                    let _ = release(self.0);
                }
                self.0 = std::ptr::null_mut();
            }
        }
    }

    #[inline]
    unsafe fn vtbl_entry(obj: *mut c_void, index: usize) -> *const c_void {
        let vtbl = *(obj as *const *const *const c_void);
        *vtbl.add(index)
    }

    /// Process-lifetime cached primary hardware `IDXGIAdapter3` handle so periodic
    /// `refresh_if_stale()` calls execute direct zero-allocation `QueryVideoMemoryInfo`
    /// kernel thunks instead of recreating `IDXGIFactory1` and re-enumerating adapters.
    struct CachedDxgiAdapter {
        adapter3_raw: *mut c_void,
        query_mem: FnQueryVideoMemoryInfo,
        adapter_name: String,
        vendor_id: u32,
        device_id: u32,
        dedicated_vram_bytes: u64,
        shared_system_memory_bytes: u64,
    }

    // SAFETY: `IDXGIAdapter3::QueryVideoMemoryInfo` is a read-only DXGI 1.4 kernel query
    // (`D3DKMTQueryVideoMemoryInfo`) with no unsynchronized mutable user-mode state, and the
    // COM interface holds refcount >= 1 for the entire process lifetime inside `OnceLock`.
    unsafe impl Send for CachedDxgiAdapter {}
    unsafe impl Sync for CachedDxgiAdapter {}

    impl CachedDxgiAdapter {
        #[inline]
        fn query_counters(&self) -> Result<DxgiLiveCounters, TierError> {
            unsafe {
                let mut local_info = DxgiQueryVideoMemoryInfo::default();
                let mut non_local_info = DxgiQueryVideoMemoryInfo::default();
                let hr = (self.query_mem)(
                    self.adapter3_raw,
                    0,
                    DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                    &mut local_info,
                );
                if hr < 0 {
                    return Err(TierError::Dxgi(format!(
                        "IDXGIAdapter3::QueryVideoMemoryInfo(LOCAL) failed with HRESULT {hr:#010x}"
                    )));
                }
                let _ = (self.query_mem)(
                    self.adapter3_raw,
                    0,
                    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
                    &mut non_local_info,
                );
                Ok(DxgiLiveCounters {
                    dedicated_vram_bytes: self.dedicated_vram_bytes,
                    shared_system_memory_bytes: self.shared_system_memory_bytes,
                    local_budget_bytes: local_info.budget,
                    local_usage_bytes: local_info.current_usage,
                    non_local_budget_bytes: non_local_info.budget,
                    non_local_usage_bytes: non_local_info.current_usage,
                })
            }
        }

        fn query_sample(&self) -> Result<DxgiVideoMemorySample, TierError> {
            let counters = self.query_counters()?;
            Ok(DxgiVideoMemorySample {
                adapter_name: self.adapter_name.clone(),
                vendor_id: self.vendor_id,
                device_id: self.device_id,
                dedicated_vram_bytes: counters.dedicated_vram_bytes,
                shared_system_memory_bytes: counters.shared_system_memory_bytes,
                local_budget_bytes: counters.local_budget_bytes,
                local_usage_bytes: counters.local_usage_bytes,
                non_local_budget_bytes: counters.non_local_budget_bytes,
                non_local_usage_bytes: counters.non_local_usage_bytes,
            })
        }
    }

    static CACHED_PRIMARY_ADAPTER: OnceLock<Result<CachedDxgiAdapter, String>> = OnceLock::new();

    fn enumerate_primary_adapter() -> Result<CachedDxgiAdapter, String> {
        unsafe {
            let wide: Vec<u16> = "dxgi.dll\0".encode_utf16().collect();
            let module = LoadLibraryW(wide.as_ptr());
            if module.is_null() {
                return Err("failed to load dxgi.dll".into());
            }
            let proc = GetProcAddress(module, c"CreateDXGIFactory1".as_ptr());
            if proc.is_null() {
                return Err("CreateDXGIFactory1 missing in dxgi.dll".into());
            }
            let create_factory = std::mem::transmute::<*const c_void, FnCreateDxgiFactory1>(proc);

            let mut factory_raw: *mut c_void = std::ptr::null_mut();
            let hr = create_factory(&IID_IDXGIFACTORY1, &mut factory_raw);
            if hr < 0 || factory_raw.is_null() {
                return Err(format!(
                    "CreateDXGIFactory1 failed with HRESULT {hr:#010x}"
                ));
            }
            let _factory = ComGuard(factory_raw);
            let enum_adapters1 =
                std::mem::transmute::<*const c_void, FnEnumAdapters1>(vtbl_entry(factory_raw, 12));

            struct Candidate {
                adapter3: ComGuard,
                query_mem: FnQueryVideoMemoryInfo,
                adapter_name: String,
                vendor_id: u32,
                device_id: u32,
                dedicated_vram_bytes: u64,
                shared_system_memory_bytes: u64,
            }

            let mut best: Option<Candidate> = None;
            let mut idx = 0u32;
            loop {
                let mut adapter_raw: *mut c_void = std::ptr::null_mut();
                let hr = enum_adapters1(factory_raw, idx, &mut adapter_raw);
                if hr == DXGI_ERROR_NOT_FOUND || hr < 0 || adapter_raw.is_null() {
                    break;
                }
                let _adapter1 = ComGuard(adapter_raw);
                idx += 1;

                let get_desc1 =
                    std::mem::transmute::<*const c_void, FnGetDesc1>(vtbl_entry(adapter_raw, 10));
                let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
                if get_desc1(adapter_raw, &mut desc) < 0 {
                    continue;
                }
                if (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 {
                    continue;
                }

                // QueryInterface for IDXGIAdapter3
                let qi = std::mem::transmute::<*const c_void, FnQueryInterface>(vtbl_entry(
                    adapter_raw,
                    0,
                ));
                let mut adapter3_raw: *mut c_void = std::ptr::null_mut();
                if qi(adapter_raw, &IID_IDXGIADAPTER3, &mut adapter3_raw) < 0
                    || adapter3_raw.is_null()
                {
                    continue;
                }
                let adapter3 = ComGuard(adapter3_raw);

                // IDXGIAdapter3::QueryVideoMemoryInfo is vtable index 14
                let query_mem = std::mem::transmute::<*const c_void, FnQueryVideoMemoryInfo>(
                    vtbl_entry(adapter3_raw, 14),
                );
                let mut probe_local = DxgiQueryVideoMemoryInfo::default();
                if query_mem(
                    adapter3_raw,
                    0,
                    DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                    &mut probe_local,
                ) < 0
                {
                    continue;
                }

                let nul_pos = desc
                    .description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.description.len());
                let adapter_name = String::from_utf16_lossy(&desc.description[..nul_pos]);
                let dedicated_vram_bytes = desc.dedicated_video_memory as u64;

                // Prefer NVIDIA discrete GPU, else largest dedicated VRAM adapter
                let take = match &best {
                    None => true,
                    Some(prev) => {
                        let new_nv = desc.vendor_id == NVIDIA_VENDOR_ID;
                        let old_nv = prev.vendor_id == NVIDIA_VENDOR_ID;
                        (new_nv && !old_nv)
                            || (new_nv == old_nv && dedicated_vram_bytes > prev.dedicated_vram_bytes)
                    }
                };
                if take {
                    best = Some(Candidate {
                        adapter3,
                        query_mem,
                        adapter_name,
                        vendor_id: desc.vendor_id,
                        device_id: desc.device_id,
                        dedicated_vram_bytes,
                        shared_system_memory_bytes: desc.shared_system_memory as u64,
                    });
                }
            }

            let chosen = best.ok_or_else(|| "no hardware IDXGIAdapter3 adapter found".to_string())?;
            Ok(CachedDxgiAdapter {
                adapter3_raw: chosen.adapter3.into_raw(),
                query_mem: chosen.query_mem,
                adapter_name: chosen.adapter_name,
                vendor_id: chosen.vendor_id,
                device_id: chosen.device_id,
                dedicated_vram_bytes: chosen.dedicated_vram_bytes,
                shared_system_memory_bytes: chosen.shared_system_memory_bytes,
            })
        }
    }

    fn cached_primary_adapter() -> Result<&'static CachedDxgiAdapter, TierError> {
        CACHED_PRIMARY_ADAPTER
            .get_or_init(enumerate_primary_adapter)
            .as_ref()
            .map_err(|e| TierError::Dxgi(e.clone()))
    }

    pub(super) fn query_cached_dxgi_counters() -> Result<DxgiLiveCounters, TierError> {
        let adapter = cached_primary_adapter()?;
        match adapter.query_counters() {
            Ok(c) => Ok(c),
            Err(_) => {
                // Fallback re-enumeration in case of GPU TDR / driver reset
                let fresh = enumerate_primary_adapter().map_err(TierError::Dxgi)?;
                let _release_fresh = ComGuard(fresh.adapter3_raw);
                fresh.query_counters()
            }
        }
    }

    pub fn query_primary_dxgi_memory_info() -> Result<DxgiVideoMemorySample, TierError> {
        let adapter = cached_primary_adapter()?;
        match adapter.query_sample() {
            Ok(s) => Ok(s),
            Err(_) => {
                let fresh = enumerate_primary_adapter().map_err(TierError::Dxgi)?;
                let _release_fresh = ComGuard(fresh.adapter3_raw);
                fresh.query_sample()
            }
        }
    }
}

#[cfg(not(windows))]
mod win_dxgi {
    use super::*;

    pub(super) fn query_cached_dxgi_counters() -> Result<DxgiLiveCounters, TierError> {
        Err(TierError::Dxgi(
            "DXGI QueryVideoMemoryInfo is only available on Windows".into(),
        ))
    }

    pub fn query_primary_dxgi_memory_info() -> Result<DxgiVideoMemorySample, TierError> {
        Err(TierError::Dxgi(
            "DXGI QueryVideoMemoryInfo is only available on Windows".into(),
        ))
    }
}

pub use win_dxgi::query_primary_dxgi_memory_info;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn assert_send_sync<T: Send + Sync>() {}

    // Test fixture model geometry (40-layer MoE with 256 experts/layer + MTP block)
    const TEST_MOE_STATIC_BYTES: u64 = 2_658 * MIB;
    const TEST_MOE_MTP_BYTES: u64 = 566 * MIB;
    const TEST_MOE_KV_64K_BYTES: u64 = 670 * MIB;
    const TEST_MOE_KV_32K_BYTES: u64 = 350 * MIB;
    const TEST_MOE_GRAPH_BYTES: u64 = 512 * MIB;
    const TEST_MOE_LAYERS: u64 = 40;
    const TEST_MOE_EXPERTS_PER_LAYER: u32 = 256;
    const TEST_MOE_EXPERT_SLAB_BYTES: u64 = 1_458_176;

    #[test]
    fn test_dynamic_wddm_reserve_formula_across_gpu_matrix() {
        let gib = 1024 * MIB;
        // 8 GiB -> 6% = 491.52 MiB + 256 MiB = 747.52 MiB (within [384, 2048] MiB)
        let f8 = dynamic_wddm_reserve_floor(8 * gib);
        assert!(f8 > 747 * MIB && f8 < 748 * MIB);
        assert_eq!(compute_dynamic_usable_vram(8 * gib, None, 0), 8 * gib - f8);

        // Tiny 2 GiB -> 6% = 122.88 MiB + 256 MiB = 378.88 MiB -> clamped up to 384 MiB
        assert_eq!(dynamic_wddm_reserve_floor(2 * gib), 384 * MIB);

        // 32 GiB -> 6% = 1966 MiB + 256 MiB = 2222 MiB -> clamped down to 2048 MiB
        assert_eq!(dynamic_wddm_reserve_floor(32 * gib), 2_048 * MIB);
        assert_eq!(compute_dynamic_usable_vram(32 * gib, None, 0), 30 * gib);

        // 96 GiB -> clamped at 2048 MiB -> 94 GiB usable when DXGI unavailable
        assert_eq!(dynamic_wddm_reserve_floor(96 * gib), 2_048 * MIB);
        assert_eq!(compute_dynamic_usable_vram(96 * gib, None, 0), 94 * gib);

        // Live DXGI tighter than total-floor bounds usable_vram cleanly
        let usable_contended = compute_dynamic_usable_vram(16 * gib, Some(14 * gib), gib);
        assert_eq!(usable_contended, 13 * gib - 256 * MIB);

        // Guard from_measured_bandwidth honors usable_vram ceiling strictly
        let mut guard = WddmBudgetGuard::from_measured_bandwidth(0, 60.0, 40.0, usable_contended, 24 * gib);
        assert_eq!(guard.live_hard_ceiling_bytes(), usable_contended);
        assert!(guard.try_reserve(VramAllocationKind::StaticWeights, usable_contended).is_ok());
        assert!(guard.try_reserve(VramAllocationKind::KvAndSsmState, MIB).is_err());
    }

    #[test]
    fn test_live_dxgi_query_video_memory_info_and_parameterized_budget() {
        assert_send_sync::<WddmBudgetGuard>();
        assert_send_sync::<WddmVramGuard>();

        let Ok(mut guard) = WddmBudgetGuard::from_live_dxgi_tight_pack(0) else {
            // Gracefully skip on headless / non-Windows / CPU-only hosts.
            return;
        };
        let sample = guard.last_sample().expect("sample").clone();
        if sample.dedicated_vram_bytes == 0 {
            // Gracefully skip on headless VMs exposing only Microsoft Basic Render Driver (0 MiB dedicated VRAM).
            return;
        }
        assert!(sample.dedicated_vram_bytes > 0);
        assert!(
            sample.local_budget_bytes > 0,
            "expected positive live DXGI local budget, got 0"
        );

        let mut zero_spill_observed = false;
        for _ in 0..4 {
            let _ = guard.refresh_from_dxgi().expect("refresh DXGI");
            if guard.non_local_spill_delta_bytes() == 0 {
                zero_spill_observed = true;
                break;
            }
            let _ = guard.rebase_non_local_baseline().expect("rebase baseline");
        }
        assert!(
            zero_spill_observed,
            "expected NonLocalUsageDelta == 0 on steady-state DXGI refresh"
        );

        let dyn_policy = ElasticWddmPolicy::dynamic_for_vram(sample.dedicated_vram_bytes);
        let conservative_live = ModelVramPlan::from_components(
            sample.dedicated_vram_bytes,
            sample.local_budget_bytes,
            TEST_MOE_STATIC_BYTES,
            TEST_MOE_MTP_BYTES,
            TEST_MOE_KV_64K_BYTES,
            TEST_MOE_GRAPH_BYTES,
            &ElasticWddmPolicy::conservative(),
        );
        let tight_live_64k = ModelVramPlan::from_components(
            sample.dedicated_vram_bytes,
            sample.local_budget_bytes,
            TEST_MOE_STATIC_BYTES,
            TEST_MOE_MTP_BYTES,
            TEST_MOE_KV_64K_BYTES,
            TEST_MOE_GRAPH_BYTES,
            &dyn_policy,
        );
        let tight_live_32k = ModelVramPlan::from_components(
            sample.dedicated_vram_bytes,
            sample.local_budget_bytes,
            TEST_MOE_STATIC_BYTES,
            TEST_MOE_MTP_BYTES,
            TEST_MOE_KV_32K_BYTES,
            TEST_MOE_GRAPH_BYTES,
            &dyn_policy,
        );

        let cons_experts = conservative_live.resident_experts_per_layer(
            TEST_MOE_EXPERT_SLAB_BYTES,
            TEST_MOE_LAYERS,
            TEST_MOE_EXPERTS_PER_LAYER,
        );
        let tight_64k_experts = tight_live_64k.resident_experts_per_layer(
            TEST_MOE_EXPERT_SLAB_BYTES,
            TEST_MOE_LAYERS,
            TEST_MOE_EXPERTS_PER_LAYER,
        );
        let tight_32k_experts = tight_live_32k.resident_experts_per_layer(
            TEST_MOE_EXPERT_SLAB_BYTES,
            TEST_MOE_LAYERS,
            TEST_MOE_EXPERTS_PER_LAYER,
        );

        println!(
            "[oflo-tier] Live DXGI Adapter: `{}` (vid={:#06x} did={:#06x}) dedicated={} MiB local_budget={} MiB local_usage={} MiB non_local_usage={} MiB",
            sample.adapter_name,
            sample.vendor_id,
            sample.device_id,
            sample.dedicated_vram_bytes / MIB,
            sample.local_budget_bytes / MIB,
            sample.local_usage_bytes / MIB,
            sample.non_local_usage_bytes / MIB
        );
        println!(
            "[oflo-tier] Parameterized MoE Plan: conservative={} MiB ({}/256) | dynamic 64K={} MiB ({}/256) | dynamic 32K={} MiB ({}/256)",
            conservative_live.moe_cache_budget_bytes / MIB,
            cons_experts,
            tight_live_64k.moe_cache_budget_bytes / MIB,
            tight_64k_experts,
            tight_live_32k.moe_cache_budget_bytes / MIB,
            tight_32k_experts,
        );

        assert!(tight_live_64k.moe_cache_budget_bytes >= conservative_live.moe_cache_budget_bytes);

        let idle_dxgi_budget = sample.dedicated_vram_bytes.saturating_sub(768 * MIB);
        let mut idle_guard =
            WddmVramGuard::new_tight_pack(0, sample.dedicated_vram_bytes, idle_dxgi_budget);
        let plan = ModelVramPlan::from_components(
            sample.dedicated_vram_bytes,
            idle_dxgi_budget,
            TEST_MOE_STATIC_BYTES,
            TEST_MOE_MTP_BYTES,
            TEST_MOE_KV_64K_BYTES,
            TEST_MOE_GRAPH_BYTES,
            &dyn_policy,
        );
        let avail = idle_guard.apply_model_plan(&plan).expect("apply model plan");
        assert_eq!(idle_guard.mtp_reserved_bytes(), TEST_MOE_MTP_BYTES);
        assert_eq!(avail, plan.moe_cache_budget_bytes);
        let err = idle_guard.try_reserve(VramAllocationKind::MoeExpertCache, avail + MIB);
        assert!(matches!(err, Err(BudgetError::VramBudgetExceeded { .. })));
    }

    #[test]
    fn test_lock_free_refresh_if_stale_fast_path_and_concurrent_polls() {
        let Ok(raw_guard) = WddmVramGuard::from_live_dxgi_tight_pack(0) else {
            return;
        };
        let guard = Arc::new(raw_guard);
        guard.set_poll_interval_ms(10_000);
        let initial_polls = guard.telemetry().poll_count;

        let t0 = Instant::now();
        for _ in 0..10_000 {
            let action = guard.refresh_if_stale().expect("lock-free fast path");
            assert!(!matches!(action, VramPressureAction::ShrinkCache(_)));
        }
        let elapsed_ns = t0.elapsed().as_nanos();
        let after = guard.telemetry();
        assert_eq!(
            after.poll_count, initial_polls,
            "fresh TTL window must execute zero DXGI syscalls"
        );
        assert_eq!(after.fast_skip_count, 10_000);
        println!(
            "[oflo-tier] Lock-free refresh_if_stale fast path: {:.1} ns/call (10,000 calls, 0 DXGI syscalls)",
            elapsed_ns as f64 / 10_000.0
        );

        guard.set_poll_interval_ms(1);
        std::thread::sleep(std::time::Duration::from_millis(5));
        let t_live = Instant::now();
        let _ = guard.refresh_if_stale().expect("stale live DXGI refresh");
        let live_us = t_live.elapsed().as_nanos() as f64 / 1_000.0;
        assert!(
            guard.telemetry().poll_count > initial_polls,
            "stale TTL must issue a real cached DXGI refresh"
        );
        println!(
            "[oflo-tier] Live cached IDXGIAdapter3 stale refresh: {:.1} us (NonLocalUsageDelta={} B)",
            live_us,
            guard.non_local_spill_delta_bytes()
        );

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let g = Arc::clone(&guard);
                std::thread::spawn(move || {
                    for _ in 0..200 {
                        let _ = g.refresh_if_stale().expect("concurrent refresh_if_stale");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("worker join");
        }
        let final_tel = guard.telemetry();
        assert!(final_tel.poll_count > initial_polls);
        if final_tel.non_local_spill_delta_bytes > 0 {
            assert_eq!(final_tel.pressure_level, VramPressureLevel::SpillRecovery);
            let _ = guard.rebase_non_local_baseline().expect("rebase baseline");
            assert_eq!(guard.non_local_spill_delta_bytes(), 0);
        } else {
            assert_eq!(guard.non_local_spill_delta_bytes(), 0);
        }
    }

    #[test]
    fn test_elastic_shrink_hold_grow_watermarks_and_cooldown_hysteresis() {
        let dedicated = 15_977 * MIB;
        let idle_budget = 15_209 * MIB;
        let policy = ElasticWddmPolicy::dynamic_for_vram(dedicated);
        let mut guard = WddmVramGuard::with_policy(0, dedicated, idle_budget, policy);
        let plan = ModelVramPlan::from_components(
            dedicated,
            idle_budget,
            TEST_MOE_STATIC_BYTES,
            TEST_MOE_MTP_BYTES,
            TEST_MOE_KV_64K_BYTES,
            TEST_MOE_GRAPH_BYTES,
            &policy,
        );

        let experts_64k = plan.resident_experts_per_layer(
            TEST_MOE_EXPERT_SLAB_BYTES,
            TEST_MOE_LAYERS,
            TEST_MOE_EXPERTS_PER_LAYER,
        );
        assert!(experts_64k >= 180, "got {experts_64k}/256");

        let avail = guard.apply_model_plan(&plan).expect("apply plan");
        assert_eq!(avail, plan.moe_cache_budget_bytes);
        guard
            .try_reserve(VramAllocationKind::MoeExpertCache, avail)
            .expect("commit full MoE pool");

        let t0 = 10_000 * NS_PER_MS;
        let a_idle = guard.ingest_live_counters_at(idle_budget, plan.hard_ceiling_bytes(), 0, 0, t0);
        assert_eq!(a_idle, VramPressureAction::Hold);
        assert_eq!(guard.telemetry().pressure_level, VramPressureLevel::Idle);

        // Desktop app allocates 2,500 MiB -> DXGI local_budget drops to 12,709 MiB -> ShrinkCache
        let contended_budget = 12_709 * MIB;
        let t1 = t0 + 100 * NS_PER_MS;
        let a_shrink =
            guard.ingest_live_counters_at(contended_budget, plan.hard_ceiling_bytes(), 0, 0, t1);
        assert_eq!(
            guard.telemetry().pressure_level,
            VramPressureLevel::Contention
        );
        let shrink_bytes = a_shrink.shrink_bytes();
        assert!(
            shrink_bytes >= 2_400 * MIB,
            "expected ShrinkCache >= 2400 MiB under 2500 MiB desktop pressure, got {} MiB",
            shrink_bytes / MIB
        );

        guard.sync_budget_from_telemetry();
        guard.release(VramAllocationKind::MoeExpertCache, shrink_bytes);
        let used_after_shrink = guard.budget().committed_bytes();
        let t2 = t1 + 50 * NS_PER_MS;
        let a_settled =
            guard.ingest_live_counters_at(contended_budget, used_after_shrink, 0, 0, t2);
        assert_eq!(a_settled, VramPressureAction::Hold);
        assert_eq!(guard.eviction_bytes_required(), 0);

        // Desktop app exits -> grow cooldown (1500 ms) holds first
        let t3 = t1 + 500 * NS_PER_MS;
        let a_cooldown = guard.ingest_live_counters_at(idle_budget, used_after_shrink, 0, 0, t3);
        assert_eq!(
            a_cooldown,
            VramPressureAction::Hold,
            "grow cooldown must prevent immediate oscillation"
        );

        // After cooldown elapses -> GrowCache reclaims headroom
        let t4 = t1 + 2_000 * NS_PER_MS;
        let a_grow = guard.ingest_live_counters_at(idle_budget, used_after_shrink, 0, 0, t4);
        let grow_bytes = a_grow.grow_bytes();
        assert!(
            grow_bytes >= 2_400 * MIB,
            "expected GrowCache >= 2400 MiB once idle stabilized, got {} MiB",
            grow_bytes / MIB
        );
        guard.sync_budget_from_telemetry();
        guard
            .try_reserve(VramAllocationKind::MoeExpertCache, grow_bytes)
            .expect("re-expand MoE cache");
        let a_repacked = guard.ingest_live_counters_at(
            idle_budget,
            guard.budget().committed_bytes(),
            0,
            0,
            t4 + 100 * NS_PER_MS,
        );
        assert_eq!(a_repacked, VramPressureAction::Hold);
    }

    #[test]
    fn test_non_local_spill_triggers_emergency_shrink_and_blocks_growth() {
        let dedicated = 15_977 * MIB;
        let idle_budget = 15_209 * MIB;
        let policy = ElasticWddmPolicy::dynamic_for_vram(dedicated);
        let mut guard = WddmVramGuard::with_policy(0, dedicated, idle_budget, policy);
        let plan = ModelVramPlan::from_components(
            dedicated,
            idle_budget,
            TEST_MOE_STATIC_BYTES,
            TEST_MOE_MTP_BYTES,
            TEST_MOE_KV_64K_BYTES,
            TEST_MOE_GRAPH_BYTES,
            &policy,
        );
        let avail = guard.apply_model_plan(&plan).expect("apply plan");
        guard
            .try_reserve(VramAllocationKind::MoeExpertCache, avail - 512 * MIB)
            .expect("reserve MoE cache");

        let t0 = 5_000 * NS_PER_MS;
        let action = guard.ingest_live_counters_at(
            idle_budget,
            guard.budget().committed_bytes(),
            16_384 * MIB,
            64 * MIB,
            t0,
        );
        assert_eq!(guard.non_local_spill_delta_bytes(), 64 * MIB);
        assert_eq!(
            guard.telemetry().pressure_level,
            VramPressureLevel::SpillRecovery
        );
        assert_eq!(guard.telemetry().backoff_step, 1);
        assert!(
            matches!(action, VramPressureAction::ShrinkCache(b) if b >= 64 * MIB),
            "non-local spill must immediately trigger ShrinkCache, got {action:?}"
        );

        guard.release(VramAllocationKind::MoeExpertCache, 4 * 1024 * MIB);
        let a_still_spilling = guard.ingest_live_counters_at(
            idle_budget,
            guard.budget().committed_bytes(),
            16_384 * MIB,
            64 * MIB,
            t0 + 5_000 * NS_PER_MS,
        );
        assert!(
            !matches!(a_still_spilling, VramPressureAction::GrowCache(_)),
            "GrowCache must never fire while NonLocalUsageDelta > 0"
        );
    }

    #[test]
    fn test_apply_model_plan_transactional_rollback_and_target_cap() {
        let mut tiny = WddmVramGuard::new_tight_pack(0, 4_096 * MIB, 3_600 * MIB);
        let big_plan = ModelVramPlan::from_components(
            15_977 * MIB,
            15_209 * MIB,
            TEST_MOE_STATIC_BYTES,
            TEST_MOE_MTP_BYTES,
            TEST_MOE_KV_64K_BYTES,
            TEST_MOE_GRAPH_BYTES,
            &ElasticWddmPolicy::dynamic_for_vram(15_977 * MIB),
        );
        assert!(tiny.apply_model_plan(&big_plan).is_err());
        assert_eq!(tiny.budget().committed_bytes(), 0);
        assert_eq!(tiny.mtp_reserved_bytes(), 0);

        let mut guard = WddmVramGuard::new_tight_pack(0, 24_576 * MIB, 23_500 * MIB);
        guard.set_target_moe_cache_cap(Some(2_048 * MIB));
        guard
            .try_reserve(VramAllocationKind::MoeExpertCache, 2_048 * MIB)
            .expect("reserve full model cap");
        let action = guard.ingest_live_counters_at(23_500 * MIB, 2_048 * MIB, 0, 0, 10_000 * NS_PER_MS);
        assert_eq!(action, VramPressureAction::Hold);
    }
}
