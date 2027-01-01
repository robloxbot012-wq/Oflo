//! Heterogeneous SM capability probing, DXGI WDDM headroom telemetry, and graceful CPU fallback.
//!
//! Probes `nvcuda.dll` / `libcuda.so.1` via the Driver API (zero `cudart`/`cublas` dependency),
//! queries live Windows DXGI `IDXGIAdapter3::QueryVideoMemoryInfo` headroom via `dxgi.dll`,
//! honors `OFLO_FORCE_TRACK`, and degrades gracefully to `CpuAvx512` / `CpuAvx2` when no GPU
//! is present (never panics).

use crate::abi::OfloArchFamily;
use crate::driver::{CudaContext, CudaDriver};
use serde::{Deserialize, Serialize};

/// Canonical execution track selected at runtime for Blackwell SM / universal CPU dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionTrack {
    Sm120ConsumerBlackwell,
    Sm100DatacenterBlackwell,
    Sm89Ada,
    Sm86Ampere,
    CpuAvx512,
    CpuAvx2,
    CpuScalar,
}

impl ExecutionTrack {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sm120ConsumerBlackwell => "sm120",
            Self::Sm100DatacenterBlackwell => "sm100",
            Self::Sm89Ada => "sm89",
            Self::Sm86Ampere => "sm86",
            Self::CpuAvx512 => "cpu_avx512",
            Self::CpuAvx2 => "cpu_avx2",
            Self::CpuScalar => "cpu_scalar",
        }
    }

    pub const fn is_gpu(self) -> bool {
        !self.is_cpu()
    }

    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::CpuAvx512 | Self::CpuAvx2 | Self::CpuScalar)
    }

    /// True on any supported NVIDIA Blackwell GPU track (`sm_100`/`sm_103`/`sm_120`/`sm_121`).
    pub const fn is_blackwell(self) -> bool {
        matches!(
            self,
            Self::Sm120ConsumerBlackwell | Self::Sm100DatacenterBlackwell
        )
    }

    pub const fn to_arch_family(self) -> OfloArchFamily {
        match self {
            Self::Sm120ConsumerBlackwell => OfloArchFamily::BlackwellSm120,
            Self::Sm100DatacenterBlackwell => OfloArchFamily::BlackwellSm100,
            Self::Sm89Ada => OfloArchFamily::AdaSm89,
            Self::Sm86Ampere => OfloArchFamily::AmpereSm86,
            Self::CpuAvx512 => OfloArchFamily::CpuAvx512,
            Self::CpuAvx2 | Self::CpuScalar => OfloArchFamily::CpuAvx2,
        }
    }

    pub const fn from_arch_family(arch: OfloArchFamily) -> Self {
        match arch {
            OfloArchFamily::BlackwellSm120 | OfloArchFamily::BlackwellSm121 => {
                Self::Sm120ConsumerBlackwell
            }
            OfloArchFamily::BlackwellSm100 | OfloArchFamily::BlackwellSm103 => {
                Self::Sm100DatacenterBlackwell
            }
            OfloArchFamily::AdaSm89 => Self::Sm89Ada,
            OfloArchFamily::AmpereSm86 => Self::Sm86Ampere,
            OfloArchFamily::CpuAvx512 => Self::CpuAvx512,
            OfloArchFamily::CpuAvx2 => Self::CpuAvx2,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sm120" | "sm120a" | "sm121" | "sm121a" | "blackwell_consumer" => {
                Some(Self::Sm120ConsumerBlackwell)
            }
            "sm100" | "sm100a" | "sm103" | "sm103a" | "blackwell_datacenter" => {
                Some(Self::Sm100DatacenterBlackwell)
            }
            "sm89" | "ada" => Some(Self::Sm89Ada),
            "sm86" | "sm8x" | "ampere" => Some(Self::Sm86Ampere),
            "cpu_avx512" | "avx512" => Some(Self::CpuAvx512),
            "cpu_avx2" | "avx2" => Some(Self::CpuAvx2),
            "cpu_scalar" | "scalar" => Some(Self::CpuScalar),
            "cpu" => Some(detect_host_cpu_track()),
            _ => None,
        }
    }
}

/// Live Windows DXGI local video memory telemetry (prevents WDDM spill).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DxgiVramHeadroom {
    pub budget_bytes: u64,
    pub current_usage_bytes: u64,
    pub headroom_bytes: u64,
}

/// Full hardware capability profile for a local or remote Oflo node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfloGpuCapabilities {
    pub track: ExecutionTrack,
    pub native_track: ExecutionTrack,
    pub forced_track: Option<ExecutionTrack>,
    pub device_ordinal: Option<i32>,
    pub device_name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub driver_version: i32,
    pub sm_count: u32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub l2_cache_bytes: u32,
    pub persisting_l2_max_bytes: u32,
    pub max_shared_mem_optin: u32,
    pub supports_fp8_mma: bool,
    pub supports_nvfp4_mma: bool,
    pub supports_tcgen05_tmem: bool,
    /// True on unified-memory Blackwell SoCs such as DGX Spark / NVIDIA GB10 (`sm_121`).
    pub is_unified_memory: bool,
    pub dxgi_headroom: Option<DxgiVramHeadroom>,
}

impl OfloGpuCapabilities {
    /// Selects the runtime execution track from a GPU compute capability `(major, minor)`.
    ///
    /// - Blackwell `sm_100`/`sm_103` -> `Sm100DatacenterBlackwell`
    /// - Blackwell `sm_120`/`sm_121` (and `major > 12`) -> `Sm120ConsumerBlackwell`
    /// - Non-Blackwell GPUs (`sm_86`, `sm_89`, `sm_90`, `sm_75`, etc.) cleanly fall back to
    ///   `cpu_track` unless explicitly overridden via `forced_track`.
    pub fn select_track_for_compute_capability(
        major: i32,
        minor: i32,
        forced_track: Option<ExecutionTrack>,
        cpu_track: ExecutionTrack,
    ) -> ExecutionTrack {
        if let Some(ft) = forced_track {
            return ft;
        }
        match OfloArchFamily::from_compute_capability(major, minor) {
            Some(arch) if arch.is_blackwell() => ExecutionTrack::from_arch_family(arch),
            _ => cpu_track,
        }
    }

    /// Probes the local system using `OFLO_FORCE_TRACK` (if set), `nvcuda.dll` Driver API,
    /// and Windows DXGI `IDXGIAdapter3::QueryVideoMemoryInfo`. Never panics without a GPU.
    pub fn probe() -> Self {
        let env_force = std::env::var("OFLO_FORCE_TRACK")
            .ok()
            .and_then(|v| ExecutionTrack::parse(&v));
        Self::probe_with_override(0, env_force)
    }

    /// Probes `device_ordinal` with an explicit optional `force_track` override.
    pub fn probe_with_override(device_ordinal: i32, forced_track: Option<ExecutionTrack>) -> Self {
        let cpu_track = detect_host_cpu_track();

        // If explicitly forced to CPU, skip CUDA driver init completely for clean CPU-only runs.
        if let Some(ft) = forced_track {
            if ft.is_cpu() {
                return Self::cpu_fallback(cpu_track, Some(ft));
            }
        }

        let Ok(drv) = CudaDriver::global() else {
            return Self::cpu_fallback(cpu_track, forced_track);
        };
        let count = drv.device_count().unwrap_or(0);
        if count <= 0 || device_ordinal < 0 || device_ordinal >= count {
            return Self::cpu_fallback(cpu_track, forced_track);
        }
        let Ok(props) = drv.query_device_props(device_ordinal) else {
            return Self::cpu_fallback(cpu_track, forced_track);
        };

        let effective_track = Self::select_track_for_compute_capability(
            props.cc_major,
            props.cc_minor,
            forced_track,
            cpu_track,
        );
        // Non-Blackwell GPUs cleanly fall back to universal CPU execution unless forced.
        if effective_track.is_cpu() {
            tracing::info!(
                device = %props.name,
                cc = %format!("{}.{}", props.cc_major, props.cc_minor),
                fallback_track = effective_track.as_str(),
                "non-Blackwell GPU detected; falling back cleanly to universal CPU execution"
            );
            return Self::cpu_fallback_with_note(
                cpu_track,
                forced_track,
                format!(
                    "CPU ({}, non-Blackwell GPU `{}` sm_{}{} skipped)",
                    effective_track.as_str(),
                    props.name,
                    props.cc_major,
                    props.cc_minor
                ),
            );
        }

        let driver_version = drv.driver_version().unwrap_or(0);
        let native_track = ExecutionTrack::from_arch_family(props.arch);
        let is_unified_memory = props.is_integrated
            || props.arch.is_gb10()
            || props.name.to_ascii_uppercase().contains("GB10");

        let free_vram_bytes = CudaContext::new(device_ordinal)
            .ok()
            .and_then(|ctx| ctx.mem_info().ok())
            .map(|(free, _total)| free)
            .unwrap_or(props.total_vram_bytes);

        let dxgi_headroom = query_dxgi_vram_headroom(device_ordinal as u32);

        Self {
            track: effective_track,
            native_track,
            forced_track,
            device_ordinal: Some(device_ordinal),
            device_name: props.name,
            compute_major: props.cc_major,
            compute_minor: props.cc_minor,
            driver_version,
            sm_count: props.sm_count,
            total_vram_bytes: props.total_vram_bytes,
            free_vram_bytes,
            l2_cache_bytes: props.max_access_policy_window_bytes as u32,
            persisting_l2_max_bytes: props.persisting_l2_max_bytes as u32,
            max_shared_mem_optin: props.max_shared_mem_optin,
            supports_fp8_mma: matches!(
                effective_track,
                ExecutionTrack::Sm120ConsumerBlackwell
                    | ExecutionTrack::Sm100DatacenterBlackwell
                    | ExecutionTrack::Sm89Ada
            ),
            supports_nvfp4_mma: matches!(
                effective_track,
                ExecutionTrack::Sm120ConsumerBlackwell | ExecutionTrack::Sm100DatacenterBlackwell
            ),
            supports_tcgen05_tmem: matches!(
                effective_track,
                ExecutionTrack::Sm100DatacenterBlackwell
            ),
            is_unified_memory,
            dxgi_headroom,
        }
    }

    /// Safe VRAM budget (bytes) accounting for live DXGI WDDM headroom when available.
    pub fn safe_vram_headroom_bytes(&self) -> u64 {
        match self.dxgi_headroom {
            Some(dxgi) if dxgi.headroom_bytes > 0 => dxgi.headroom_bytes.min(self.free_vram_bytes),
            _ => self.free_vram_bytes,
        }
    }

    fn cpu_fallback(native_cpu: ExecutionTrack, forced_track: Option<ExecutionTrack>) -> Self {
        let track = forced_track.filter(|t| t.is_cpu()).unwrap_or(native_cpu);
        Self::cpu_fallback_with_note(native_cpu, forced_track, format!("CPU ({})", track.as_str()))
    }

    fn cpu_fallback_with_note(
        native_cpu: ExecutionTrack,
        forced_track: Option<ExecutionTrack>,
        device_name: String,
    ) -> Self {
        let track = forced_track.filter(|t| t.is_cpu()).unwrap_or(native_cpu);
        Self {
            track,
            native_track: native_cpu,
            forced_track,
            device_ordinal: None,
            device_name,
            compute_major: 0,
            compute_minor: 0,
            driver_version: 0,
            sm_count: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
            l2_cache_bytes: 0,
            persisting_l2_max_bytes: 0,
            max_shared_mem_optin: 0,
            supports_fp8_mma: false,
            supports_nvfp4_mma: false,
            supports_tcgen05_tmem: false,
            is_unified_memory: false,
            dxgi_headroom: None,
        }
    }
}

/// Detects host CPU SIMD capability (`CpuAvx512` | `CpuAvx2` | `CpuScalar`).
pub fn detect_host_cpu_track() -> ExecutionTrack {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return ExecutionTrack::CpuAvx512;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return ExecutionTrack::CpuAvx2;
        }
    }
    ExecutionTrack::CpuScalar
}

#[cfg(target_os = "windows")]
fn query_dxgi_vram_headroom(nvidia_ordinal: u32) -> Option<DxgiVramHeadroom> {
    use libloading::Library;
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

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
        adapter_luid: Luid,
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

    // IID_IDXGIFactory1: {770aae78-f26f-4dba-a829-253c83d1b387}
    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770aae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    // IID_IDXGIAdapter3: {645967a4-1392-4310-a798-8053ce3e93fd}
    const IID_IDXGIADAPTER3: Guid = Guid {
        data1: 0x645967a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };

    const DXGI_VENDOR_NVIDIA: u32 = 0x10DE;
    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;

    type FnCreateDxgiFactory1 = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
    type FnQueryInterface =
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
    type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
    type FnEnumAdapters1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type FnGetDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
    type FnQueryVideoMemoryInfo =
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut DxgiQueryVideoMemoryInfo) -> i32;

    unsafe {
        let lib = Library::new("dxgi.dll").ok()?;
        let create_factory: libloading::Symbol<FnCreateDxgiFactory1> =
            lib.get(b"CreateDXGIFactory1\0").ok()?;

        let mut factory: *mut c_void = std::ptr::null_mut();
        if create_factory(&IID_IDXGIFACTORY1, &mut factory) < 0 || factory.is_null() {
            return None;
        }

        let factory_vtbl = *(factory as *const *const *const c_void);
        let factory_release: FnRelease = std::mem::transmute(*factory_vtbl.add(2));
        let enum_adapters1: FnEnumAdapters1 = std::mem::transmute(*factory_vtbl.add(12));

        let mut result = None;
        let mut nv_seen = 0u32;
        for idx in 0u32..16u32 {
            let mut adapter1: *mut c_void = std::ptr::null_mut();
            let hr = enum_adapters1(factory, idx, &mut adapter1);
            if hr < 0 || adapter1.is_null() {
                break;
            }

            let a1_vtbl = *(adapter1 as *const *const *const c_void);
            let a1_qi: FnQueryInterface = std::mem::transmute(*a1_vtbl.add(0));
            let a1_release: FnRelease = std::mem::transmute(*a1_vtbl.add(2));
            let a1_get_desc1: FnGetDesc1 = std::mem::transmute(*a1_vtbl.add(10));

            let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
            if a1_get_desc1(adapter1, &mut desc) >= 0 && desc.vendor_id == DXGI_VENDOR_NVIDIA {
                if nv_seen == nvidia_ordinal {
                    let mut adapter3: *mut c_void = std::ptr::null_mut();
                    if a1_qi(adapter1, &IID_IDXGIADAPTER3, &mut adapter3) >= 0
                        && !adapter3.is_null()
                    {
                        let a3_vtbl = *(adapter3 as *const *const *const c_void);
                        let a3_release: FnRelease = std::mem::transmute(*a3_vtbl.add(2));
                        let query_mem: FnQueryVideoMemoryInfo =
                            std::mem::transmute(*a3_vtbl.add(14));

                        let mut info = DxgiQueryVideoMemoryInfo::default();
                        if query_mem(adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) >= 0
                        {
                            result = Some(DxgiVramHeadroom {
                                budget_bytes: info.budget,
                                current_usage_bytes: info.current_usage,
                                headroom_bytes: info.budget.saturating_sub(info.current_usage),
                            });
                        }
                        a3_release(adapter3);
                    }
                    a1_release(adapter1);
                    break;
                }
                nv_seen += 1;
            }
            a1_release(adapter1);
        }

        factory_release(factory);
        result
    }
}

#[cfg(not(target_os = "windows"))]
fn query_dxgi_vram_headroom(_nvidia_ordinal: u32) -> Option<DxgiVramHeadroom> {
    None
}
