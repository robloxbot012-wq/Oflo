//! Bounded Windows WDDM VRAM Budget enforcing 0 MiB Windows Shared GPU Memory spill.

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VramAllocationKind {
    StaticWeights,
    KvAndSsmState,
    GraphWorkspace,
    MoeExpertCache,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum BudgetError {
    #[error("WDDM VRAM budget exceeded for {kind:?}: requested {requested} B, remaining {remaining} B (hard ceiling {hard_ceiling} B)")]
    VramBudgetExceeded {
        kind: VramAllocationKind,
        requested: u64,
        remaining: u64,
        hard_ceiling: u64,
    },
}

/// Hard-bounded WDDM VRAM budget explicitly accounting for:
/// - `static_weights_bytes` (backbone + embeddings/LM head + `blk.40` MTP)
/// - `kv_and_ssm_state_bytes` (paged KV + 30-layer DeltaNet SSM states)
/// - `graph_workspace_bytes` (CUDA Graph scratch + staging)
/// - `moe_cache_pool_bytes` (dynamic `VramCached` hot-expert slots)
///
/// Invariant: `committed_bytes() <= hard_ceiling_bytes()` at all times so Windows WDDM
/// never silently migrates GPU allocations into slow shared system RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WddmVramBudget {
    pub device_id: u8,
    pub total_vram_bytes: u64,
    pub wddm_headroom_bytes: u64,
    pub live_dxgi_budget_bytes: u64,
    pub static_weights_bytes: u64,
    pub kv_and_ssm_state_bytes: u64,
    pub graph_workspace_bytes: u64,
    pub moe_cache_pool_bytes: u64,
}

impl WddmVramBudget {
    /// Computes a safe dynamic WDDM desktop headroom reservation for any GPU VRAM size:
    /// `clamp(6% of total_vram + 256 MiB, 384 MiB ..= 2048 MiB)`.
    #[inline]
    pub const fn dynamic_wddm_headroom_bytes(total_vram_bytes: u64) -> u64 {
        const MIB: u64 = 1024 * 1024;
        const MIN_HEADROOM: u64 = 384 * MIB;
        const MAX_HEADROOM: u64 = 2048 * MIB;
        let est = (total_vram_bytes / 100) * 6 + 256 * MIB;
        if est < MIN_HEADROOM {
            MIN_HEADROOM
        } else if est > MAX_HEADROOM {
            MAX_HEADROOM
        } else {
            est
        }
    }

    /// Creates a new WDDM budget with dynamically scaled headroom for `total_vram_bytes`.
    pub fn new_dynamic(device_id: u8, total_vram_bytes: u64) -> Self {
        let headroom = Self::dynamic_wddm_headroom_bytes(total_vram_bytes);
        Self::new(device_id, total_vram_bytes, headroom)
    }

    /// Creates a new WDDM budget with an explicit headroom floor.
    pub fn new(device_id: u8, total_vram_bytes: u64, wddm_headroom_bytes: u64) -> Self {
        Self {
            device_id,
            total_vram_bytes,
            wddm_headroom_bytes,
            live_dxgi_budget_bytes: total_vram_bytes,
            static_weights_bytes: 0,
            kv_and_ssm_state_bytes: 0,
            graph_workspace_bytes: 0,
            moe_cache_pool_bytes: 0,
        }
    }

    /// Updates the live DXGI local video memory budget (from `IDXGIAdapter3::QueryVideoMemoryInfo`).
    pub fn update_live_dxgi_budget(&mut self, local_budget_bytes: u64) {
        self.live_dxgi_budget_bytes = local_budget_bytes.min(self.total_vram_bytes);
    }

    #[inline]
    pub const fn hard_ceiling_bytes(&self) -> u64 {
        let effective_total = if self.live_dxgi_budget_bytes < self.total_vram_bytes {
            self.live_dxgi_budget_bytes
        } else {
            self.total_vram_bytes
        };
        effective_total.saturating_sub(self.wddm_headroom_bytes)
    }

    #[inline]
    pub const fn committed_bytes(&self) -> u64 {
        self.static_weights_bytes
            .saturating_add(self.kv_and_ssm_state_bytes)
            .saturating_add(self.graph_workspace_bytes)
            .saturating_add(self.moe_cache_pool_bytes)
    }

    #[inline]
    pub const fn remaining_bytes(&self) -> u64 {
        self.hard_ceiling_bytes().saturating_sub(self.committed_bytes())
    }

    /// Exact remaining VRAM bytes safe to commit to dynamic `VramCached` MoE expert slots.
    #[inline]
    pub const fn available_for_moe_cache(&self) -> u64 {
        self.remaining_bytes()
    }

    pub fn try_reserve(&mut self, kind: VramAllocationKind, bytes: u64) -> Result<(), BudgetError> {
        let rem = self.remaining_bytes();
        if bytes > rem {
            return Err(BudgetError::VramBudgetExceeded {
                kind,
                requested: bytes,
                remaining: rem,
                hard_ceiling: self.hard_ceiling_bytes(),
            });
        }
        match kind {
            VramAllocationKind::StaticWeights => {
                self.static_weights_bytes = self.static_weights_bytes.saturating_add(bytes);
            }
            VramAllocationKind::KvAndSsmState => {
                self.kv_and_ssm_state_bytes = self.kv_and_ssm_state_bytes.saturating_add(bytes);
            }
            VramAllocationKind::GraphWorkspace => {
                self.graph_workspace_bytes = self.graph_workspace_bytes.saturating_add(bytes);
            }
            VramAllocationKind::MoeExpertCache => {
                self.moe_cache_pool_bytes = self.moe_cache_pool_bytes.saturating_add(bytes);
            }
        }
        Ok(())
    }

    pub fn release(&mut self, kind: VramAllocationKind, bytes: u64) {
        match kind {
            VramAllocationKind::StaticWeights => {
                self.static_weights_bytes = self.static_weights_bytes.saturating_sub(bytes);
            }
            VramAllocationKind::KvAndSsmState => {
                self.kv_and_ssm_state_bytes = self.kv_and_ssm_state_bytes.saturating_sub(bytes);
            }
            VramAllocationKind::GraphWorkspace => {
                self.graph_workspace_bytes = self.graph_workspace_bytes.saturating_sub(bytes);
            }
            VramAllocationKind::MoeExpertCache => {
                self.moe_cache_pool_bytes = self.moe_cache_pool_bytes.saturating_sub(bytes);
            }
        }
    }

    /// Returns how many bytes of `VramCached` MoE pool should be evicted if desktop VRAM usage
    /// lowered the live DXGI budget below current committed usage.
    pub const fn excess_over_ceiling(&self) -> u64 {
        self.committed_bytes().saturating_sub(self.hard_ceiling_bytes())
    }
}
