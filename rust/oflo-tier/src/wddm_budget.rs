//! Real Windows DXGI `IDXGIAdapter3::QueryVideoMemoryInfo` WDDM zero-spill VRAM budget guard.
//!
//! Dynamically loads `dxgi.dll` (zero static SDK link deps) and queries both
//! `DXGI_MEMORY_SEGMENT_GROUP_LOCAL` (dedicated GDDR7 VRAM) and
//! `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL` (Windows WDDM Shared GPU Memory spill) so
//! `oflo-tier` enforces `NonLocalUsageDelta == 0` and explicitly accounts for `blk.40` MTP
//! (`566 MiB`) alongside static backbone, KV/30L DeltaNet SSM, and CUDA Graph workspace.

use crate::TierError;
use oflo_tensor::{BudgetError, VramAllocationKind, WddmVramBudget};
use serde::{Deserialize, Serialize};

pub const MIB: u64 = 1024 * 1024;
pub const NVIDIA_VENDOR_ID: u32 = 0x10DE;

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

/// Explicit per-component VRAM plan for Qwen4-35B-A3B on a 16 GiB WDDM RTX 5080,
/// explicitly accounting for `blk.40` MTP (`566 MiB`).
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
    /// Canonical RTX 5080 16 GiB WDDM budget plan for `Qwen4-35B-A3B` (40 backbone layers +
    /// `blk.40` MTP `566 MiB` + 30-layer Gated DeltaNet SSM + 10-layer paged KV + CUDA Graph scratch).
    pub fn qwen4_35b_rtx5080(total_vram_bytes: u64, live_dxgi_budget_bytes: u64) -> Self {
        let wddm_headroom_bytes = 1400 * MIB;
        let static_backbone_bytes = 2658 * MIB;
        let mtp_blk40_bytes = 566 * MIB;
        let kv_and_ssm_bytes = 670 * MIB;
        let graph_workspace_bytes = 512 * MIB;

        let effective = total_vram_bytes.min(live_dxgi_budget_bytes.max(1));
        let hard_ceiling = effective.saturating_sub(wddm_headroom_bytes);
        let non_cache = static_backbone_bytes
            + mtp_blk40_bytes
            + kv_and_ssm_bytes
            + graph_workspace_bytes;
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
}

/// Live WDDM zero-spill guard wrapping `oflo_tensor::WddmVramBudget` with real DXGI telemetry.
#[derive(Debug, Clone)]
pub struct WddmBudgetGuard {
    budget: WddmVramBudget,
    mtp_reserved_bytes: u64,
    baseline_non_local_usage: u64,
    last_sample: Option<DxgiVideoMemorySample>,
}

impl WddmBudgetGuard {
    pub fn new(device_id: u8, total_vram_bytes: u64, wddm_headroom_bytes: u64) -> Self {
        Self {
            budget: WddmVramBudget::new(device_id, total_vram_bytes, wddm_headroom_bytes),
            mtp_reserved_bytes: 0,
            baseline_non_local_usage: 0,
            last_sample: None,
        }
    }

    /// Initializes the guard from the live Windows DXGI primary discrete adapter.
    pub fn from_live_dxgi(device_id: u8, wddm_headroom_bytes: u64) -> Result<Self, TierError> {
        let sample = query_primary_dxgi_memory_info()?;
        let mut guard = Self::new(device_id, sample.dedicated_vram_bytes, wddm_headroom_bytes);
        guard.budget.update_live_dxgi_budget(sample.local_budget_bytes);
        guard.baseline_non_local_usage = sample.non_local_usage_bytes;
        guard.last_sample = Some(sample);
        Ok(guard)
    }

    /// Re-queries `IDXGIAdapter3::QueryVideoMemoryInfo` (LOCAL + NON_LOCAL) and updates the
    /// hard VRAM ceiling; returns the fresh sample.
    pub fn refresh_from_dxgi(&mut self) -> Result<DxgiVideoMemorySample, TierError> {
        let sample = query_primary_dxgi_memory_info()?;
        self.budget.update_live_dxgi_budget(sample.local_budget_bytes);
        if self.last_sample.is_none() {
            self.baseline_non_local_usage = sample.non_local_usage_bytes;
        }
        self.last_sample = Some(sample.clone());
        Ok(sample)
    }

    /// Applies an explicit `ModelVramPlan` (reserving static backbone + `blk.40` MTP,
    /// KV/DeltaNet SSM, and CUDA Graph workspace) and returns remaining bytes available for
    /// dynamic `VramCached` MoE expert slots.
    pub fn apply_model_plan(&mut self, plan: &ModelVramPlan) -> Result<u64, BudgetError> {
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

    /// Positive delta in `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL` usage since initialization
    /// (must remain `0` to guarantee zero Windows Shared GPU Memory spill).
    #[inline]
    pub fn non_local_spill_delta_bytes(&self) -> u64 {
        self.last_sample
            .as_ref()
            .map(|s| s.non_local_usage_bytes.saturating_sub(self.baseline_non_local_usage))
            .unwrap_or(0)
    }

    /// Bytes of `VramCached` MoE cache that must be evicted if desktop VRAM pressure lowered
    /// the live DXGI budget below current committed allocations.
    #[inline]
    pub fn eviction_bytes_required(&self) -> u64 {
        self.budget.excess_over_ceiling()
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

    pub fn query_primary_dxgi_memory_info() -> Result<DxgiVideoMemorySample, TierError> {
        unsafe {
            let wide: Vec<u16> = "dxgi.dll\0".encode_utf16().collect();
            let module = LoadLibraryW(wide.as_ptr());
            if module.is_null() {
                return Err(TierError::Dxgi("failed to load dxgi.dll".into()));
            }
            let proc = GetProcAddress(module, c"CreateDXGIFactory1".as_ptr());
            if proc.is_null() {
                return Err(TierError::Dxgi(
                    "CreateDXGIFactory1 missing in dxgi.dll".into(),
                ));
            }
            let create_factory = std::mem::transmute::<*const c_void, FnCreateDxgiFactory1>(proc);

            let mut factory_raw: *mut c_void = std::ptr::null_mut();
            let hr = create_factory(&IID_IDXGIFACTORY1, &mut factory_raw);
            if hr < 0 || factory_raw.is_null() {
                return Err(TierError::Dxgi(format!(
                    "CreateDXGIFactory1 failed with HRESULT {hr:#010x}"
                )));
            }
            let _factory = ComGuard(factory_raw);
            let enum_adapters1 =
                std::mem::transmute::<*const c_void, FnEnumAdapters1>(vtbl_entry(factory_raw, 12));

            let mut best: Option<DxgiVideoMemorySample> = None;
            let mut idx = 0u32;
            loop {
                let mut adapter_raw: *mut c_void = std::ptr::null_mut();
                let hr = enum_adapters1(factory_raw, idx, &mut adapter_raw);
                if hr == DXGI_ERROR_NOT_FOUND {
                    break;
                }
                if hr < 0 || adapter_raw.is_null() {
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
                let qi =
                    std::mem::transmute::<*const c_void, FnQueryInterface>(vtbl_entry(adapter_raw, 0));
                let mut adapter3_raw: *mut c_void = std::ptr::null_mut();
                if qi(adapter_raw, &IID_IDXGIADAPTER3, &mut adapter3_raw) < 0
                    || adapter3_raw.is_null()
                {
                    continue;
                }
                let _adapter3 = ComGuard(adapter3_raw);

                // IDXGIAdapter3::QueryVideoMemoryInfo is vtable index 14
                let query_mem = std::mem::transmute::<*const c_void, FnQueryVideoMemoryInfo>(
                    vtbl_entry(adapter3_raw, 14),
                );
                let mut local_info = DxgiQueryVideoMemoryInfo::default();
                let mut non_local_info = DxgiQueryVideoMemoryInfo::default();
                if query_mem(
                    adapter3_raw,
                    0,
                    DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                    &mut local_info,
                ) < 0
                {
                    continue;
                }
                let _ = query_mem(
                    adapter3_raw,
                    0,
                    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
                    &mut non_local_info,
                );

                let nul_pos = desc
                    .description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.description.len());
                let adapter_name = String::from_utf16_lossy(&desc.description[..nul_pos]);

                let sample = DxgiVideoMemorySample {
                    adapter_name,
                    vendor_id: desc.vendor_id,
                    device_id: desc.device_id,
                    dedicated_vram_bytes: desc.dedicated_video_memory as u64,
                    shared_system_memory_bytes: desc.shared_system_memory as u64,
                    local_budget_bytes: local_info.budget,
                    local_usage_bytes: local_info.current_usage,
                    non_local_budget_bytes: non_local_info.budget,
                    non_local_usage_bytes: non_local_info.current_usage,
                };

                // Prefer NVIDIA discrete GPU, else largest dedicated VRAM adapter
                let take = match &best {
                    None => true,
                    Some(prev) => {
                        let new_nv = sample.vendor_id == NVIDIA_VENDOR_ID;
                        let old_nv = prev.vendor_id == NVIDIA_VENDOR_ID;
                        (new_nv && !old_nv)
                            || (new_nv == old_nv
                                && sample.dedicated_vram_bytes > prev.dedicated_vram_bytes)
                    }
                };
                if take {
                    best = Some(sample);
                }
            }

            best.ok_or_else(|| TierError::Dxgi("no hardware IDXGIAdapter3 adapter found".into()))
        }
    }
}

#[cfg(not(windows))]
mod win_dxgi {
    use super::*;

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

    #[test]
    fn test_live_dxgi_query_video_memory_info_and_qwen4_budget() {
        let mut guard = WddmBudgetGuard::from_live_dxgi(0, 1400 * MIB)
            .expect("live DXGI QueryVideoMemoryInfo should succeed on Windows RTX 5080");
        let sample = guard.last_sample().expect("sample").clone();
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

        assert!(sample.dedicated_vram_bytes >= 8 * 1024 * MIB);
        assert!(
            sample.local_budget_bytes > 0,
            "expected positive live DXGI local budget, got 0"
        );

        // Re-query live DXGI and confirm zero non-local WDDM spill delta
        let _ = guard.refresh_from_dxgi().expect("refresh DXGI");
        assert_eq!(guard.non_local_spill_delta_bytes(), 0);

        // Deterministically validate Qwen4 RTX 5080 budget plan and oversubscription hard-reject
        // using the adapter's real dedicated capacity as an idle budget (immune to external apps
        // such as cluster rpc-server holding VRAM during concurrent test runs).
        let synthetic_idle_budget = sample.dedicated_vram_bytes;
        let mut idle_guard = WddmBudgetGuard::new(0, sample.dedicated_vram_bytes, 1400 * MIB);
        idle_guard
            .budget_mut()
            .update_live_dxgi_budget(synthetic_idle_budget);

        let plan =
            ModelVramPlan::qwen4_35b_rtx5080(sample.dedicated_vram_bytes, synthetic_idle_budget);
        assert_eq!(plan.mtp_blk40_bytes, 566 * MIB);

        let avail = idle_guard.apply_model_plan(&plan).expect("apply Qwen4 plan");
        assert_eq!(idle_guard.mtp_reserved_bytes(), 566 * MIB);
        assert!(
            avail >= 6 * 1024 * MIB,
            "expected multi-GiB MoE cache budget on idle RTX 5080, got {} MiB",
            avail / MIB
        );
        // Oversubscription MUST fail hard (zero WDDM spill)
        let err = idle_guard
            .budget_mut()
            .try_reserve(VramAllocationKind::MoeExpertCache, avail + MIB);
        assert!(err.is_err());
    }
}
