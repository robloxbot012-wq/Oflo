//! Dynamic Blackwell GPU, DXGI WDDM, unclamped CPU/RAM topology, and ~5 ms bandwidth micro-probe.
//!
//! Eliminates all static GPU-SKU and CPU-architecture assumptions by dynamically probing:
//! - Any NVIDIA Blackwell GPU (`sm_100` B100/B200/GB200, `sm_103` B300, `sm_120` RTX 5050 8 GB
//!   through RTX PRO 6000 Blackwell 96 GB, and `sm_121` DGX Spark / GB10 unified memory) via
//!   `oflo-cuda` Driver API + Windows DXGI `IDXGIAdapter3::QueryVideoMemoryInfo`.
//! - Universal CPU fallback (`Avx512` | `Avx2` | `Scalar`) when no Blackwell GPU is present or
//!   when CPU execution is requested.
//! - Safe dynamic WDDM reserve formula:
//!   `floor = clamp((total_vram * 6 / 100) + 256 MiB, 384 MiB, 2048 MiB)`
//!   `usable_vram = min(total_vram - floor, dxgi_budget - dxgi_current_usage - 256 MiB)`
//!   (falling back cleanly to `total_vram - floor` when DXGI is unavailable).
//! - True physical CPU core detection (unclamped, >64 cores supported), live host RAM total &
//!   available bytes, calibrated ~250 us futexless spin count, and fast (~5 ms) startup DDR &
//!   PCIe H2D bandwidth micro-probes.

use oflo_cpu::{
    calibrated_hot_spin_iters, detect_cpu_features, DenseSplitBandwidthProfile, SimdTier, SpinPool,
};
use oflo_cuda::{
    CudaContext, CudaDeviceBuffer, CudaEvent, CudaStream, ExecutionTrack, OfloArchFamily,
    OfloGpuCapabilities, PinnedHostBuffer,
};
use oflo_tier::{
    compute_dynamic_usable_vram, dynamic_wddm_reserve_floor, query_primary_dxgi_memory_info,
    OnlineSplitController, WddmBudgetGuard, DYNAMIC_WDDM_EXTRA_MARGIN_BYTES, MIB,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;

/// Universal CPU SIMD execution tier selected when running on CPU or hybrid DDR offload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CpuSimdBackend {
    Avx512,
    Avx2,
    Scalar,
}

impl From<SimdTier> for CpuSimdBackend {
    #[inline]
    fn from(tier: SimdTier) -> Self {
        match tier {
            SimdTier::Avx512Vnni | SimdTier::Avx512 => Self::Avx512,
            SimdTier::Avx2Fma => Self::Avx2,
            SimdTier::Scalar => Self::Scalar,
        }
    }
}

impl CpuSimdBackend {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512 => "avx512",
            Self::Avx2 => "avx2",
            Self::Scalar => "scalar",
        }
    }
}

/// Supported NVIDIA Blackwell architecture tier probed from CUDA compute capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlackwellArchTier {
    /// Datacenter Blackwell (`sm_100` B100/B200/GB200, `sm_103` B300) with `tcgen05` + TMEM.
    DatacenterSm100 { minor: i32 },
    /// Consumer / Workstation Blackwell (`sm_120` RTX 5050..5090, RTX PRO Blackwell).
    ConsumerSm120,
    /// Integrated / Unified-Memory Blackwell SoC (`sm_121` DGX Spark / GB10).
    UnifiedGb10Sm121,
}

impl BlackwellArchTier {
    /// Resolves a Blackwell architecture tier strictly for Blackwell compute capabilities
    /// (`sm_100`, `sm_103`, `sm_120`, `sm_121`, and future `major > 12`); returns `None` for
    /// non-Blackwell GPUs so callers cleanly fall back to universal CPU execution.
    #[inline]
    pub const fn from_compute_capability(major: i32, minor: i32) -> Option<Self> {
        match (major, minor) {
            (10, m) => Some(Self::DatacenterSm100 { minor: m }),
            (12, 1) => Some(Self::UnifiedGb10Sm121),
            (12, _) => Some(Self::ConsumerSm120),
            (m, _) if m > 12 => Some(Self::ConsumerSm120),
            _ => None,
        }
    }

    #[inline]
    pub const fn kernel_track_str(self) -> &'static str {
        match self {
            Self::DatacenterSm100 { .. } => "sm100",
            Self::ConsumerSm120 | Self::UnifiedGb10Sm121 => "sm120",
        }
    }

    #[inline]
    pub const fn execution_track(self) -> ExecutionTrack {
        match self {
            Self::DatacenterSm100 { .. } => ExecutionTrack::Sm100DatacenterBlackwell,
            Self::ConsumerSm120 | Self::UnifiedGb10Sm121 => ExecutionTrack::Sm120ConsumerBlackwell,
        }
    }

    #[inline]
    pub const fn arch_family(self) -> OfloArchFamily {
        match self {
            Self::DatacenterSm100 { minor: 3 } => OfloArchFamily::BlackwellSm103,
            Self::DatacenterSm100 { .. } => OfloArchFamily::BlackwellSm100,
            Self::ConsumerSm120 => OfloArchFamily::BlackwellSm120,
            Self::UnifiedGb10Sm121 => OfloArchFamily::BlackwellSm121,
        }
    }

    #[inline]
    pub const fn supports_tcgen05_tmem(self) -> bool {
        matches!(self, Self::DatacenterSm100 { .. })
    }
}

/// Live Windows DXGI `IDXGIAdapter3::QueryVideoMemoryInfo` local + non-local memory snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DxgiBudgetSnapshot {
    pub local_budget_bytes: u64,
    pub local_usage_bytes: u64,
    pub non_local_budget_bytes: u64,
    pub non_local_usage_bytes: u64,
}

/// Live measured (or fallback) startup host DDR and PCIe H2D bandwidths.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BandwidthProbeResult {
    /// Measured multi-core host DDR streaming read bandwidth (`GB/s`).
    pub ddr_read_gbps: f32,
    /// Measured async pinned-host -> GPU VRAM PCIe H2D bandwidth (`GB/s`), or `0.0` on CPU-only.
    pub pcie_h2d_gbps: f32,
    /// Total wall-clock time spent running startup bandwidth micro-probes (milliseconds).
    pub probe_elapsed_ms: f32,
    /// True when `ddr_read_gbps` came from an actual runtime micro-probe.
    pub measured_ddr: bool,
    /// True when `pcie_h2d_gbps` came from an actual runtime CUDA H2D micro-probe.
    pub measured_pcie: bool,
}

/// Dynamically probed NVIDIA Blackwell GPU hardware & safe WDDM VRAM budget profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlackwellGpuProfile {
    pub device_ordinal: i32,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub driver_version: i32,
    pub arch_tier: BlackwellArchTier,
    pub sm_count: u32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    /// Safe WDDM reserve floor: `clamp((total_vram * 6 / 100) + 256 MiB, 384 MiB, 2048 MiB)`.
    pub wddm_reserve_floor_bytes: u64,
    /// Safe usable VRAM: `min(total_vram - floor, dxgi_budget - dxgi_current_usage - 256 MiB)`
    /// (falling back gracefully to `total_vram - floor` when DXGI is unavailable; bounded against
    /// available unified memory on GB10 when `is_unified_memory` is true).
    pub usable_vram_bytes: u64,
    pub persisting_l2_max_bytes: u32,
    pub max_shared_mem_optin: u32,
    /// True on unified-memory Blackwell SoCs such as NVIDIA GB10 / DGX Spark (`sm_121`).
    pub is_unified_memory: bool,
    pub supports_fp8_mma: bool,
    pub supports_nvfp4_mma: bool,
    pub supports_tcgen05_tmem: bool,
    pub dxgi: Option<DxgiBudgetSnapshot>,
    /// Measured sustained PCIe H2D bandwidth (`GB/s`) or unified effective copy bandwidth.
    pub measured_pcie_h2d_gbps: f32,
}

impl BlackwellGpuProfile {
    /// Computes `(wddm_reserve_floor_bytes, usable_vram_bytes)` using the canonical dynamic WDDM
    /// reserve formula:
    /// - `floor = clamp((total_vram * 6 / 100) + 256 MiB, 384 MiB, 2048 MiB)`
    /// - `usable = min(total_vram - floor, dxgi_budget - dxgi_current_usage - 256 MiB)`
    ///   (falling back gracefully to `total_vram - floor` when `dxgi` is `None`).
    /// - On unified-memory SoCs (`is_unified_memory == true`, e.g., 128 GB GB10 without DXGI),
    ///   also bounds `usable` against `available_host_ram - floor` when host RAM availability is
    ///   known so the host OS is never starved.
    #[inline]
    pub const fn compute_vram_budget(
        total_vram_bytes: u64,
        dxgi: Option<DxgiBudgetSnapshot>,
        is_unified_memory: bool,
        available_host_ram_bytes: u64,
    ) -> (u64, u64) {
        if total_vram_bytes == 0 {
            return (0, 0);
        }
        let floor = dynamic_wddm_reserve_floor(total_vram_bytes);
        let (dxgi_budget, dxgi_usage) = match dxgi {
            Some(d) if d.local_budget_bytes > 0 => (Some(d.local_budget_bytes), d.local_usage_bytes),
            _ => (None, 0),
        };
        let mut usable = compute_dynamic_usable_vram(total_vram_bytes, dxgi_budget, dxgi_usage);
        if is_unified_memory && dxgi_budget.is_none() && available_host_ram_bytes > 0 {
            let unified_cap = available_host_ram_bytes.saturating_sub(floor);
            if unified_cap < usable {
                usable = unified_cap;
            }
        }
        (floor, usable)
    }
}

/// Complete dynamically probed host hardware profile powering engine placement, KV sizing,
/// WDDM zero-spill budgeting, and DDR-vs-PCIe split controllers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicHardwareProfile {
    /// Probed NVIDIA Blackwell GPU profile, or `None` on CPU-only / non-Blackwell hosts.
    pub gpu: Option<BlackwellGpuProfile>,
    /// Universal host CPU SIMD tier (`Avx512` | `Avx2` | `Scalar`).
    pub cpu_simd: CpuSimdBackend,
    /// Host CPU brand string from CPUID.
    pub cpu_brand: String,
    /// True unclamped physical CPU core count (>64 cores supported across processor groups / sysfs).
    pub physical_cores: usize,
    /// True unclamped logical CPU thread count.
    pub logical_cores: usize,
    /// Startup-calibrated futexless hot-spin iteration count (~250 us window on this host CPU).
    pub calibrated_hot_spin_iters: u32,
    /// Total physical host RAM (bytes).
    pub total_host_ram_bytes: u64,
    /// Currently available physical host RAM (bytes).
    pub available_host_ram_bytes: u64,
    /// Safe host RAM budget usable for pinned slabs / CPU offload without OS paging thrash.
    pub usable_host_ram_bytes: u64,
    /// Startup measured (or fallback) DDR & PCIe H2D bandwidths.
    pub bandwidth: BandwidthProbeResult,
    /// Diagnostic explanation when running in CPU fallback mode.
    pub fallback_reason: Option<String>,
}

/// Deterministic hardware simulation descriptor for unit tests covering all Blackwell SKUs,
/// unified-memory GB10, non-Blackwell GPUs, and CPU-only hosts.
#[derive(Debug, Clone)]
pub struct SimulatedGpuInput {
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub sm_count: u32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub is_unified_memory: bool,
    pub dxgi: Option<DxgiBudgetSnapshot>,
    pub persisting_l2_max_bytes: u32,
    pub max_shared_mem_optin: u32,
}

#[derive(Debug, Clone)]
pub struct SimulatedHardwareInput {
    pub gpu: Option<SimulatedGpuInput>,
    pub cpu_simd: CpuSimdBackend,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub total_host_ram_bytes: u64,
    pub available_host_ram_bytes: u64,
    pub ddr_read_gbps: f32,
    pub pcie_h2d_gbps: f32,
}

impl DynamicHardwareProfile {
    /// Probes the live local host hardware (Blackwell GPU via `oflo-cuda`, DXGI `IDXGIAdapter3`,
    /// unclamped physical CPU topology, live host RAM, calibrated spin count, and ~5 ms DDR +
    /// PCIe H2D micro-probes). Honors `OFLO_FORCE_TRACK=cpu*`. Never panics without a GPU.
    pub fn probe() -> Self {
        let env_force = std::env::var("OFLO_FORCE_TRACK")
            .ok()
            .and_then(|v| ExecutionTrack::parse(&v));
        let force_cpu = env_force.map(|t| t.is_cpu()).unwrap_or(false);
        Self::probe_with_options(0, force_cpu, true)
    }

    /// Probes hardware with explicit control over `device_ordinal`, `force_cpu`, and whether to
    /// run the ~5 ms startup DDR + PCIe bandwidth micro-probes.
    pub fn probe_with_options(device_ordinal: i32, force_cpu: bool, run_bw_probe: bool) -> Self {
        let cpu = detect_cpu_features();
        let cpu_simd = CpuSimdBackend::from(cpu.tier);
        let calibrated_hot_spin_iters = calibrated_hot_spin_iters();
        let (total_host_ram_bytes, available_host_ram_bytes) = query_host_memory_bytes();

        let forced_track = if force_cpu {
            Some(oflo_cuda::detect_host_cpu_track())
        } else {
            None
        };
        let gpu_caps = OfloGpuCapabilities::probe_with_override(device_ordinal, forced_track);

        let mut fallback_reason: Option<String> = None;
        let mut gpu_profile: Option<BlackwellGpuProfile> = None;

        if force_cpu {
            fallback_reason = Some("forced CPU execution track".to_string());
        } else if gpu_caps.track.is_blackwell() && gpu_caps.total_vram_bytes > 0 {
            if let Some(arch_tier) = BlackwellArchTier::from_compute_capability(
                gpu_caps.compute_major,
                gpu_caps.compute_minor,
            ) {
                let dxgi = probe_dxgi_snapshot(&gpu_caps);
                let is_unified = gpu_caps.is_unified_memory
                    || matches!(arch_tier, BlackwellArchTier::UnifiedGb10Sm121);
                let (wddm_reserve_floor_bytes, usable_vram_bytes) =
                    BlackwellGpuProfile::compute_vram_budget(
                        gpu_caps.total_vram_bytes,
                        dxgi,
                        is_unified,
                        available_host_ram_bytes,
                    );
                gpu_profile = Some(BlackwellGpuProfile {
                    device_ordinal: gpu_caps.device_ordinal.unwrap_or(device_ordinal),
                    name: gpu_caps.device_name.clone(),
                    compute_major: gpu_caps.compute_major,
                    compute_minor: gpu_caps.compute_minor,
                    driver_version: gpu_caps.driver_version,
                    arch_tier,
                    sm_count: gpu_caps.sm_count,
                    total_vram_bytes: gpu_caps.total_vram_bytes,
                    free_vram_bytes: gpu_caps.free_vram_bytes,
                    wddm_reserve_floor_bytes,
                    usable_vram_bytes,
                    persisting_l2_max_bytes: gpu_caps.persisting_l2_max_bytes,
                    max_shared_mem_optin: gpu_caps.max_shared_mem_optin,
                    is_unified_memory: is_unified,
                    supports_fp8_mma: gpu_caps.supports_fp8_mma,
                    supports_nvfp4_mma: gpu_caps.supports_nvfp4_mma,
                    supports_tcgen05_tmem: arch_tier.supports_tcgen05_tmem(),
                    dxgi,
                    measured_pcie_h2d_gbps: 0.0,
                });
            } else {
                fallback_reason = Some(format!(
                    "non-Blackwell GPU `{}` (sm_{}{}); using CPU ({})",
                    gpu_caps.device_name,
                    gpu_caps.compute_major,
                    gpu_caps.compute_minor,
                    cpu_simd.as_str()
                ));
            }
        } else {
            fallback_reason = Some(format!(
                "no NVIDIA Blackwell GPU active ({}); using CPU ({})",
                gpu_caps.device_name,
                cpu_simd.as_str()
            ));
        }

        let bandwidth = if run_bw_probe {
            run_startup_bandwidth_micro_probes(gpu_profile.as_ref().map(|g| g.device_ordinal))
        } else {
            BandwidthProbeResult {
                ddr_read_gbps: 40.0,
                pcie_h2d_gbps: if gpu_profile.is_some() { 32.0 } else { 0.0 },
                probe_elapsed_ms: 0.0,
                measured_ddr: false,
                measured_pcie: false,
            }
        };

        if let Some(ref mut g) = gpu_profile {
            g.measured_pcie_h2d_gbps = bandwidth.pcie_h2d_gbps;
        }

        let usable_host_ram_bytes = compute_usable_host_ram_bytes(
            available_host_ram_bytes,
            gpu_profile.as_ref(),
        );

        Self {
            gpu: gpu_profile,
            cpu_simd,
            cpu_brand: cpu.brand.clone(),
            physical_cores: cpu.physical_cores,
            logical_cores: cpu.logical_cores,
            calibrated_hot_spin_iters,
            total_host_ram_bytes,
            available_host_ram_bytes,
            usable_host_ram_bytes,
            bandwidth,
            fallback_reason,
        }
    }

    /// Deterministic constructor from simulated hardware inputs (used for exhaustive unit tests
    /// across RTX 5050..RTX PRO 6000 Blackwell, GB10 unified, B200/B300, non-Blackwell GPUs, and
    /// CPU-only hosts).
    pub fn from_simulated(input: SimulatedHardwareInput) -> Self {
        let mut fallback_reason = None;
        let gpu = match input.gpu {
            Some(sim) => match BlackwellArchTier::from_compute_capability(
                sim.compute_major,
                sim.compute_minor,
            ) {
                Some(arch_tier) => {
                    let is_unified = sim.is_unified_memory
                        || matches!(arch_tier, BlackwellArchTier::UnifiedGb10Sm121);
                    let (wddm_reserve_floor_bytes, usable_vram_bytes) =
                        BlackwellGpuProfile::compute_vram_budget(
                            sim.total_vram_bytes,
                            sim.dxgi,
                            is_unified,
                            input.available_host_ram_bytes,
                        );
                    Some(BlackwellGpuProfile {
                        device_ordinal: 0,
                        name: sim.name,
                        compute_major: sim.compute_major,
                        compute_minor: sim.compute_minor,
                        driver_version: 12090,
                        arch_tier,
                        sm_count: sim.sm_count,
                        total_vram_bytes: sim.total_vram_bytes,
                        free_vram_bytes: sim.free_vram_bytes,
                        wddm_reserve_floor_bytes,
                        usable_vram_bytes,
                        persisting_l2_max_bytes: sim.persisting_l2_max_bytes,
                        max_shared_mem_optin: sim.max_shared_mem_optin,
                        is_unified_memory: is_unified,
                        supports_fp8_mma: true,
                        supports_nvfp4_mma: true,
                        supports_tcgen05_tmem: arch_tier.supports_tcgen05_tmem(),
                        dxgi: sim.dxgi,
                        measured_pcie_h2d_gbps: input.pcie_h2d_gbps.max(0.0),
                    })
                }
                None => {
                    fallback_reason = Some(format!(
                        "non-Blackwell GPU `{}` (sm_{}{}) skipped; universal CPU ({}) fallback",
                        sim.name,
                        sim.compute_major,
                        sim.compute_minor,
                        input.cpu_simd.as_str()
                    ));
                    None
                }
            },
            None => {
                fallback_reason = Some(format!(
                    "no Blackwell GPU present; universal CPU ({}) fallback",
                    input.cpu_simd.as_str()
                ));
                None
            }
        };

        let pcie_gbps = if gpu.is_some() {
            input.pcie_h2d_gbps.max(0.0)
        } else {
            0.0
        };
        let usable_host_ram_bytes =
            compute_usable_host_ram_bytes(input.available_host_ram_bytes, gpu.as_ref());

        Self {
            gpu,
            cpu_simd: input.cpu_simd,
            cpu_brand: input.cpu_brand,
            physical_cores: input.physical_cores.max(1),
            logical_cores: input.logical_cores.max(input.physical_cores.max(1)),
            calibrated_hot_spin_iters: 16_000,
            total_host_ram_bytes: input.total_host_ram_bytes,
            available_host_ram_bytes: input.available_host_ram_bytes,
            usable_host_ram_bytes,
            bandwidth: BandwidthProbeResult {
                ddr_read_gbps: input.ddr_read_gbps.max(0.0),
                pcie_h2d_gbps: pcie_gbps,
                probe_elapsed_ms: 0.0,
                measured_ddr: true,
                measured_pcie: pcie_gbps > 0.0,
            },
            fallback_reason,
        }
    }

    #[inline]
    pub fn has_blackwell_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    #[inline]
    pub fn usable_vram_bytes(&self) -> u64 {
        self.gpu.as_ref().map_or(0, |g| g.usable_vram_bytes)
    }

    #[inline]
    pub fn total_vram_bytes(&self) -> u64 {
        self.gpu.as_ref().map_or(0, |g| g.total_vram_bytes)
    }

    #[inline]
    pub fn wddm_reserve_floor_bytes(&self) -> u64 {
        self.gpu.as_ref().map_or(0, |g| g.wddm_reserve_floor_bytes)
    }

    #[inline]
    pub fn is_unified_memory(&self) -> bool {
        self.gpu.as_ref().is_some_and(|g| g.is_unified_memory)
    }

    /// Constructs a dynamically calibrated [`OnlineSplitController`] from this profile's measured
    /// DDR and PCIe bandwidths plus probed VRAM and RAM budgets.
    pub fn build_split_controller(&self) -> OnlineSplitController {
        OnlineSplitController::from_measured_bandwidth(
            self.bandwidth.ddr_read_gbps,
            self.bandwidth.pcie_h2d_gbps,
            self.usable_vram_bytes(),
            self.usable_host_ram_bytes,
        )
    }

    /// Constructs a dynamically calibrated [`DenseSplitBandwidthProfile`] for oversized dense layers.
    pub fn build_dense_split_profile(&self) -> DenseSplitBandwidthProfile {
        DenseSplitBandwidthProfile::from_measured_bandwidth(
            self.bandwidth.ddr_read_gbps,
            self.bandwidth.pcie_h2d_gbps,
        )
    }

    /// Constructs a [`WddmBudgetGuard`] strictly capped at this profile's dynamic `usable_vram_bytes`.
    pub fn build_wddm_guard(&self) -> Option<WddmBudgetGuard> {
        let g = self.gpu.as_ref()?;
        Some(WddmBudgetGuard::from_measured_bandwidth(
            g.device_ordinal.max(0) as u8,
            self.bandwidth.ddr_read_gbps,
            self.bandwidth.pcie_h2d_gbps,
            g.usable_vram_bytes,
            self.usable_host_ram_bytes,
        ))
    }

    /// Concise human-readable diagnostic summary line for startup logs and telemetry.
    pub fn summary_line(&self) -> String {
        match &self.gpu {
            Some(g) => format!(
                "GPU=`{}` sm_{}{} ({} SMs, usable={}/{} MiB, wddm_floor={} MiB, unified={}, pcie={:.1} GB/s) | CPU=`{}` ({}P/{}L, {}, ddr={:.1} GB/s, ram_avail={} MiB)",
                g.name,
                g.compute_major,
                g.compute_minor,
                g.sm_count,
                g.usable_vram_bytes / MIB,
                g.total_vram_bytes / MIB,
                g.wddm_reserve_floor_bytes / MIB,
                g.is_unified_memory,
                self.bandwidth.pcie_h2d_gbps,
                self.cpu_brand,
                self.physical_cores,
                self.logical_cores,
                self.cpu_simd.as_str(),
                self.bandwidth.ddr_read_gbps,
                self.available_host_ram_bytes / MIB
            ),
            None => format!(
                "GPU=none ({}) | CPU=`{}` ({}P/{}L, {}, ddr={:.1} GB/s, ram_avail={} MiB)",
                self.fallback_reason.as_deref().unwrap_or("cpu-only"),
                self.cpu_brand,
                self.physical_cores,
                self.logical_cores,
                self.cpu_simd.as_str(),
                self.bandwidth.ddr_read_gbps,
                self.available_host_ram_bytes / MIB
            ),
        }
    }
}

/// Computes safe host RAM available for pinned buffers / CPU offloading without inducing OS swap.
fn compute_usable_host_ram_bytes(
    available_host_ram_bytes: u64,
    gpu: Option<&BlackwellGpuProfile>,
) -> u64 {
    if available_host_ram_bytes == 0 {
        return 0;
    }
    // Keep at least 15% (clamped to [1 GiB, 4 GiB]) free for the OS & desktop applications.
    let os_reserve = ((available_host_ram_bytes as u128 * 15) / 100) as u64;
    let os_reserve = os_reserve.clamp(1_024 * MIB, 4_096 * MIB);
    let base_usable = available_host_ram_bytes.saturating_sub(os_reserve);

    // On unified-memory SoCs (e.g. GB10), avoid double-counting memory already budgeted for GPU.
    if let Some(g) = gpu {
        if g.is_unified_memory {
            return available_host_ram_bytes
                .saturating_sub(g.usable_vram_bytes)
                .saturating_sub(DYNAMIC_WDDM_EXTRA_MARGIN_BYTES);
        }
    }
    base_usable
}

fn probe_dxgi_snapshot(caps: &OfloGpuCapabilities) -> Option<DxgiBudgetSnapshot> {
    if let Ok(sample) = query_primary_dxgi_memory_info() {
        return Some(DxgiBudgetSnapshot {
            local_budget_bytes: sample.local_budget_bytes,
            local_usage_bytes: sample.local_usage_bytes,
            non_local_budget_bytes: sample.non_local_budget_bytes,
            non_local_usage_bytes: sample.non_local_usage_bytes,
        });
    }
    caps.dxgi_headroom.map(|h| DxgiBudgetSnapshot {
        local_budget_bytes: h.budget_bytes,
        local_usage_bytes: h.current_usage_bytes,
        non_local_budget_bytes: 0,
        non_local_usage_bytes: 0,
    })
}

/// Fast (~2-5 ms total) startup micro-probes measuring host multi-core DDR read bandwidth and
/// (when a Blackwell GPU is present) async pinned-host -> VRAM PCIe H2D bandwidth.
pub fn run_startup_bandwidth_micro_probes(gpu_ordinal: Option<i32>) -> BandwidthProbeResult {
    let ctx = gpu_ordinal.and_then(|ord| CudaContext::new(ord).ok());
    run_startup_bandwidth_micro_probes_with_ctx(ctx.as_ref())
}

/// Variant reusing an existing [`CudaContext`] to avoid redundant CUDA context creation latency.
pub fn run_startup_bandwidth_micro_probes_with_ctx(
    ctx: Option<&Arc<CudaContext>>,
) -> BandwidthProbeResult {
    let t_total = Instant::now();
    let (ddr_read_gbps, measured_ddr) = probe_ddr_read_bandwidth_gbps();
    let (pcie_h2d_gbps, measured_pcie) = match ctx {
        Some(c) => probe_pcie_h2d_bandwidth_gbps_with_ctx(c),
        None => (0.0, false),
    };
    let probe_elapsed_ms = t_total.elapsed().as_secs_f32() * 1_000.0;
    BandwidthProbeResult {
        ddr_read_gbps,
        pcie_h2d_gbps,
        probe_elapsed_ms,
        measured_ddr,
        measured_pcie,
    }
}

/// Measures host multi-core streaming memory read bandwidth in ~1-3 ms across physical CPU cores
/// by touching every 64-byte cache line (`stride = 8 * u64`) across a 16 MiB buffer.
fn probe_ddr_read_bandwidth_gbps() -> (f32, bool) {
    const BUF_BYTES: usize = 16 * 1024 * 1024;
    const LINE_WORDS: usize = 64 / std::mem::size_of::<u64>(); // 8 u64s = 1 cache line
    const NUM_LINES: usize = BUF_BYTES / 64;
    const PASSES: usize = 2;

    let mut buf = vec![0u64; NUM_LINES * LINE_WORDS];
    let pool = SpinPool::global();
    // Commit physical pages in parallel (1 store per 4 KiB page = 64 cache lines).
    let buf_addr = buf.as_mut_ptr() as usize;
    let num_pages = BUF_BYTES / 4096;
    pool.parallel_for(num_pages, |ps, pe| {
        let base = buf_addr as *mut u64;
        for p in ps..pe {
            unsafe {
                *base.add(p * 512) = (p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            }
        }
    });

    let slice = buf.as_slice();
    let t0 = Instant::now();
    let sink = std::sync::atomic::AtomicU64::new(0);
    for _ in 0..PASSES {
        pool.parallel_for(NUM_LINES, |ls, le| {
            let mut acc0 = 0u64;
            let mut acc1 = 0u64;
            let mut acc2 = 0u64;
            let mut acc3 = 0u64;
            let mut line = ls;
            let ptr = slice.as_ptr();
            while line + 4 <= le {
                unsafe {
                    acc0 = acc0.wrapping_add(*ptr.add(line * LINE_WORDS));
                    acc1 = acc1.wrapping_add(*ptr.add((line + 1) * LINE_WORDS));
                    acc2 = acc2.wrapping_add(*ptr.add((line + 2) * LINE_WORDS));
                    acc3 = acc3.wrapping_add(*ptr.add((line + 3) * LINE_WORDS));
                }
                line += 4;
            }
            while line < le {
                unsafe {
                    acc0 = acc0.wrapping_add(*ptr.add(line * LINE_WORDS));
                }
                line += 1;
            }
            sink.fetch_xor(acc0 ^ acc1 ^ acc2 ^ acc3, std::sync::atomic::Ordering::Relaxed);
        });
    }
    let _ = std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
    let elapsed_s = t0.elapsed().as_secs_f64();
    if elapsed_s <= 1e-9 {
        return (40.0, false);
    }
    let total_bytes = (BUF_BYTES * PASSES) as f64;
    let gbps = (total_bytes / elapsed_s / 1e9) as f32;
    if gbps.is_finite() && gbps > 0.0 {
        (gbps.clamp(4.0, 1_000.0), true)
    } else {
        (40.0, false)
    }
}

/// Measures pinned-host -> GPU VRAM async PCIe H2D bandwidth in ~1-2 ms using CUDA Driver events.
fn probe_pcie_h2d_bandwidth_gbps_with_ctx(ctx: &Arc<CudaContext>) -> (f32, bool) {
    const SLAB_BYTES: usize = 4 * 1024 * 1024; // 4 MiB pinned slab
    const ITERS: usize = 4; // 16 MiB total timed transfer (~0.35 ms @ Gen5, ~1.5 ms @ Gen3)

    let Ok(host) = PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(ctx), SLAB_BYTES) else {
        return (0.0, false);
    };
    let Ok(dev) = CudaDeviceBuffer::alloc(Arc::clone(ctx), SLAB_BYTES) else {
        return (0.0, false);
    };
    let Ok(stream) = CudaStream::new(Arc::clone(ctx)) else {
        return (0.0, false);
    };
    let Ok(ev_start) = CudaEvent::new(Arc::clone(ctx), true) else {
        return (0.0, false);
    };
    let Ok(ev_end) = CudaEvent::new(Arc::clone(ctx), true) else {
        return (0.0, false);
    };

    // 1 warmup transfer to establish PCIe link state & TLB entries.
    if dev.copy_from_host_async(host.as_slice(), &stream).is_err() || stream.synchronize().is_err() {
        return (0.0, false);
    }

    if stream.record_event(&ev_start).is_err() {
        return (0.0, false);
    }
    for _ in 0..ITERS {
        if dev.copy_from_host_async(host.as_slice(), &stream).is_err() {
            return (0.0, false);
        }
    }
    if stream.record_event(&ev_end).is_err() || ev_end.synchronize().is_err() {
        return (0.0, false);
    }
    let Ok(elapsed_ms) = ev_end.elapsed_ms_since(&ev_start) else {
        return (0.0, false);
    };
    if !elapsed_ms.is_finite() || elapsed_ms <= 1e-4 {
        return (0.0, false);
    }
    let total_bytes = (SLAB_BYTES * ITERS) as f64;
    let gbps = (total_bytes / ((elapsed_ms as f64) * 1e6)) as f32;
    if gbps.is_finite() && gbps > 0.0 {
        (gbps.clamp(2.0, 1_000.0), true)
    } else {
        (0.0, false)
    }
}

/// Queries live OS physical host memory `(total_bytes, available_bytes)`.
pub fn query_host_memory_bytes() -> (u64, u64) {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }

        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }

        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 && status.ull_total_phys > 0 {
            return (status.ull_total_phys, status.ull_avail_phys);
        }
        (16 * 1024 * MIB, 8 * 1024 * MIB)
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            let (total, avail) = parse_linux_proc_meminfo(&text);
            if total > 0 {
                return (total, avail);
            }
        }
        (16 * 1024 * MIB, 8 * 1024 * MIB)
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        (16 * 1024 * MIB, 8 * 1024 * MIB)
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_proc_meminfo(text: &str) -> (u64, u64) {
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    let mut free_kb = 0u64;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val_str) = parts.next() else { continue };
        let Ok(val) = val_str.parse::<u64>() else {
            continue;
        };
        match key {
            "MemTotal:" => total_kb = val,
            "MemAvailable:" => avail_kb = val,
            "MemFree:" => free_kb = val,
            _ => {}
        }
    }
    let eff_avail = if avail_kb > 0 { avail_kb } else { free_kb };
    (total_kb.saturating_mul(1024), eff_avail.saturating_mul(1024))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * MIB;

    #[allow(clippy::too_many_arguments)]
    fn sim_discrete(
        name: &str,
        major: i32,
        minor: i32,
        sms: u32,
        vram_gib: u64,
        dxgi: Option<DxgiBudgetSnapshot>,
        ram_gib: u64,
        ddr_gbps: f32,
        pcie_gbps: f32,
    ) -> DynamicHardwareProfile {
        DynamicHardwareProfile::from_simulated(SimulatedHardwareInput {
            gpu: Some(SimulatedGpuInput {
                name: name.to_string(),
                compute_major: major,
                compute_minor: minor,
                sm_count: sms,
                total_vram_bytes: vram_gib * GIB,
                free_vram_bytes: vram_gib * GIB,
                is_unified_memory: false,
                dxgi,
                persisting_l2_max_bytes: 32 * 1024 * 1024,
                max_shared_mem_optin: 101_376,
            }),
            cpu_simd: CpuSimdBackend::Avx512,
            cpu_brand: "Simulated x86_64 CPU".to_string(),
            physical_cores: 16,
            logical_cores: 32,
            total_host_ram_bytes: ram_gib * GIB,
            available_host_ram_bytes: (ram_gib * 85 / 100) * GIB,
            ddr_read_gbps: ddr_gbps,
            pcie_h2d_gbps: pcie_gbps,
        })
    }

    #[test]
    fn test_simulated_blackwell_matrix_rtx5050_through_rtx_pro_6000_and_gb10() {
        // 1. 8 GB RTX 5050 (sm_120) — idle DXGI budget = 7,680 MiB, usage = 256 MiB
        let p5050 = sim_discrete(
            "NVIDIA GeForce RTX 5050",
            12,
            0,
            20,
            8,
            Some(DxgiBudgetSnapshot {
                local_budget_bytes: 7_680 * MIB,
                local_usage_bytes: 256 * MIB,
                non_local_budget_bytes: 8 * GIB,
                non_local_usage_bytes: 0,
            }),
            32,
            48.0,
            24.0,
        );
        assert!(p5050.has_blackwell_gpu());
        assert!(!p5050.is_unified_memory());
        let expected_floor_8g = ((8 * GIB) as u128 * 6 / 100) as u64 + 256 * MIB;
        assert_eq!(p5050.wddm_reserve_floor_bytes(), expected_floor_8g);
        // min(8192 - 747.52 MiB = 7444.48 MiB, 7680 - 256 - 256 = 7168 MiB) -> 7168 MiB
        assert_eq!(p5050.usable_vram_bytes(), 7_168 * MIB);
        let split_5050 = p5050.build_split_controller();
        assert!((split_5050.c_star() - (48.0 / 72.0)).abs() < 1e-4);

        // 2. 12 GB RTX 5070 (sm_120) — DXGI unavailable fallback
        let p5070 = sim_discrete("NVIDIA GeForce RTX 5070", 12, 0, 48, 12, None, 32, 55.0, 42.0);
        let expected_floor_12g = ((12 * GIB) as u128 * 6 / 100) as u64 + 256 * MIB;
        assert_eq!(p5070.wddm_reserve_floor_bytes(), expected_floor_12g);
        assert_eq!(p5070.usable_vram_bytes(), 12 * GIB - expected_floor_12g);

        // 3. 16 GB RTX 5080 (sm_120) — idle DXGI vs contended DXGI
        let p5080_idle = sim_discrete(
            "NVIDIA GeForce RTX 5080",
            12,
            0,
            84,
            16,
            Some(DxgiBudgetSnapshot {
                local_budget_bytes: 15_500 * MIB,
                local_usage_bytes: 200 * MIB,
                non_local_budget_bytes: 16 * GIB,
                non_local_usage_bytes: 0,
            }),
            32,
            53.0,
            45.0,
        );
        let expected_floor_16g = ((16 * GIB) as u128 * 6 / 100) as u64 + 256 * MIB;
        assert_eq!(p5080_idle.wddm_reserve_floor_bytes(), expected_floor_16g);
        let by_total_16 = 16 * GIB - expected_floor_16g;
        let by_dxgi_16 = 15_500 * MIB - 200 * MIB - 256 * MIB;
        assert_eq!(p5080_idle.usable_vram_bytes(), by_total_16.min(by_dxgi_16));

        let p5080_contended = sim_discrete(
            "NVIDIA GeForce RTX 5080",
            12,
            0,
            84,
            16,
            Some(DxgiBudgetSnapshot {
                local_budget_bytes: 12_000 * MIB,
                local_usage_bytes: 1_500 * MIB,
                non_local_budget_bytes: 16 * GIB,
                non_local_usage_bytes: 0,
            }),
            32,
            53.0,
            45.0,
        );
        assert_eq!(
            p5080_contended.usable_vram_bytes(),
            12_000 * MIB - 1_500 * MIB - 256 * MIB
        );

        // 4. 32 GB RTX 5090 (sm_120) — floor clamps cleanly at 2048 MiB
        let p5090 = sim_discrete("NVIDIA GeForce RTX 5090", 12, 0, 170, 32, None, 64, 68.0, 52.0);
        assert_eq!(p5090.wddm_reserve_floor_bytes(), 2_048 * MIB);
        assert_eq!(p5090.usable_vram_bytes(), 30 * GIB);

        // 5. 96 GB RTX PRO 6000 Blackwell (sm_120) — floor clamps at 2048 MiB -> 94 GiB usable
        let p6000 = sim_discrete(
            "NVIDIA RTX PRO 6000 Blackwell",
            12,
            0,
            188,
            96,
            None,
            192,
            120.0,
            56.0,
        );
        assert_eq!(p6000.wddm_reserve_floor_bytes(), 2_048 * MIB);
        assert_eq!(p6000.usable_vram_bytes(), 94 * GIB);
        let guard_6000 = p6000.build_wddm_guard().expect("guard");
        assert_eq!(guard_6000.live_hard_ceiling_bytes(), 94 * GIB);

        // 6. 128 GB NVIDIA GB10 unified memory (sm_121)
        let p_gb10 = DynamicHardwareProfile::from_simulated(SimulatedHardwareInput {
            gpu: Some(SimulatedGpuInput {
                name: "NVIDIA GB10".to_string(),
                compute_major: 12,
                compute_minor: 1,
                sm_count: 48,
                total_vram_bytes: 128 * GIB,
                free_vram_bytes: 118 * GIB,
                is_unified_memory: true,
                dxgi: None,
                persisting_l2_max_bytes: 16 * 1024 * 1024,
                max_shared_mem_optin: 101_376,
            }),
            cpu_simd: CpuSimdBackend::Scalar,
            cpu_brand: "ARM Grace GB10".to_string(),
            physical_cores: 20,
            logical_cores: 20,
            total_host_ram_bytes: 128 * GIB,
            available_host_ram_bytes: 118 * GIB,
            ddr_read_gbps: 273.0,
            pcie_h2d_gbps: 273.0,
        });
        assert!(p_gb10.has_blackwell_gpu());
        assert!(p_gb10.is_unified_memory());
        assert_eq!(
            p_gb10.gpu.as_ref().unwrap().arch_tier,
            BlackwellArchTier::UnifiedGb10Sm121
        );
        assert_eq!(p_gb10.wddm_reserve_floor_bytes(), 2_048 * MIB);
        // Bounded by available unified RAM (118 GiB - 2 GiB floor = 116 GiB) so OS isn't OOM'd
        assert_eq!(p_gb10.usable_vram_bytes(), 116 * GIB);

        // 7. Datacenter Blackwell B200 (sm_100) & B300 (sm_103) — no cc_major < 12 crash!
        let p_b200 = sim_discrete("NVIDIA B200", 10, 0, 148, 192, None, 512, 300.0, 64.0);
        let p_b300 = sim_discrete("NVIDIA B300", 10, 3, 160, 288, None, 512, 300.0, 64.0);
        assert!(p_b200.gpu.as_ref().unwrap().supports_tcgen05_tmem);
        assert!(p_b300.gpu.as_ref().unwrap().supports_tcgen05_tmem);
        assert_eq!(p_b200.gpu.as_ref().unwrap().arch_tier.kernel_track_str(), "sm100");
        assert_eq!(p_b300.gpu.as_ref().unwrap().arch_tier.kernel_track_str(), "sm100");
    }

    #[test]
    fn test_cpu_only_non_blackwell_fallback_and_over_64_core_host() {
        // 1. CPU-only 96-physical / 192-logical EPYC host (verifies >64 cores unclamped!)
        for simd in [CpuSimdBackend::Avx512, CpuSimdBackend::Avx2, CpuSimdBackend::Scalar] {
            let cpu_host = DynamicHardwareProfile::from_simulated(SimulatedHardwareInput {
                gpu: None,
                cpu_simd: simd,
                cpu_brand: "AMD EPYC 9654 96-Core Processor".to_string(),
                physical_cores: 96,
                logical_cores: 192,
                total_host_ram_bytes: 256 * GIB,
                available_host_ram_bytes: 220 * GIB,
                ddr_read_gbps: 180.0,
                pcie_h2d_gbps: 0.0,
            });
            assert!(!cpu_host.has_blackwell_gpu());
            assert_eq!(cpu_host.cpu_simd, simd);
            assert_eq!(cpu_host.physical_cores, 96);
            assert_eq!(cpu_host.logical_cores, 192);
            assert_eq!(cpu_host.usable_vram_bytes(), 0);
            assert!(cpu_host.build_wddm_guard().is_none());
            assert_eq!(cpu_host.build_split_controller().c_star(), 1.0);
            assert!(cpu_host.usable_host_ram_bytes >= 216 * GIB);
            assert!(cpu_host.fallback_reason.is_some());
        }

        // 2. Non-Blackwell GPU (Ada sm_89 RTX 4090 / Hopper sm_90) cleanly falls back to CPU
        let non_bw = sim_discrete("NVIDIA GeForce RTX 4090", 8, 9, 128, 24, None, 64, 52.0, 26.0);
        assert!(!non_bw.has_blackwell_gpu());
        assert_eq!(non_bw.usable_vram_bytes(), 0);
        assert_eq!(non_bw.build_split_controller().c_star(), 1.0);
        assert!(non_bw
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("sm_89"));

        // 3. Linux /proc/meminfo parser test
        let meminfo = "MemTotal:       131072000 kB\nMemFree:        12000000 kB\nMemAvailable:   110000000 kB\n";
        let (tot, avail) = parse_linux_proc_meminfo(meminfo);
        assert_eq!(tot, 131_072_000 * 1024);
        assert_eq!(avail, 110_000_000 * 1024);
    }

    #[test]
    fn test_live_host_dynamic_hardware_probe_and_micro_probes() {
        let prof = DynamicHardwareProfile::probe();
        assert!(prof.physical_cores >= 1);
        assert!(prof.logical_cores >= prof.physical_cores);
        assert!(prof.total_host_ram_bytes > 0);
        assert!(prof.available_host_ram_bytes > 0);
        assert!(prof.bandwidth.measured_ddr);
        assert!(prof.bandwidth.ddr_read_gbps > 0.0);
        if prof.has_blackwell_gpu() {
            assert!(prof.usable_vram_bytes() > 0);
            assert!(prof.usable_vram_bytes() < prof.total_vram_bytes());
            assert!(prof.bandwidth.pcie_h2d_gbps > 0.0);
        }
        let summary = prof.summary_line();
        assert!(!summary.is_empty());
        println!("[hw_profile] {summary} (probe={:.2} ms)", prof.bandwidth.probe_elapsed_ms);
    }
}
