//! Closed-Loop Online `c*` Host DDR vs PCIe DMA Split Controller.
//!
//! Dynamically balances cold-expert MoE execution and dense split rows between host CPU
//! DDR GEMV (`B_ram_gemv`) and GPU PCIe H2D DMA + compute (`B_pcie_eff`):
//!
//! ```text
//!     c*_bw = B_ram_gemv / (B_ram_gemv + B_pcie_eff)
//!     c*    = clamp(c*_bw + wait_trim, min_cpu_fraction, max_cpu_fraction)
//! ```
//!
//! Parameterized from measured startup DDR & PCIe bandwidths plus probed VRAM/RAM budgets via
//! [`OnlineSplitController::from_measured_bandwidth`], and continuously adapted from real
//! per-step microsecond execution and barrier-wait telemetry (`gpu_wait_us` vs `cpu_wait_us`) with:
//! - Winsorized outlier clamping (immune to single-step OS/WDDM/DPC preemption spikes
//!   while still converging rapidly on genuine thermal/bandwidth regime shifts),
//! - Wait-imbalance deadband + anti-windup bounded trim (eliminates micro-oscillation and
//!   captures GPU hot-expert overlap headroom),
//! - Slew-rate bounded EWMA smoothing so neither host DDR nor PCIe DMA stalls the critical path,
//! - Exact discrete makespan minimizer (`partition_cold_makespan`) for small cold-expert counts
//!   (`N_cold = 1..32`) accounting for CPU pool wake vs PCIe DMA launch latency.

use oflo_tensor::OFLO_TILE128_ROWS;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::Instant;

/// Generic neutral fallback host DDR GEMV bandwidth (`GB/s`) when unmeasured.
pub const DEFAULT_FALLBACK_RAM_GEMV_GBPS: f32 = 40.0;
/// Default aggregate DDR5 headroom fraction (`0.85 * B_ddr5_measured`) enforced by
/// [`Ddr5ContentionGovernor`] so concurrent `IoRing` DMA writes, PCIe H2D reads, and CPU GEMV
/// reads never saturate host memory controllers into latency collapse.
pub const DEFAULT_DDR5_HEADROOM_FRACTION: f32 = 0.85;
/// Generic neutral fallback PCIe effective H2D+compute bandwidth (`GB/s`) when unmeasured.
pub const DEFAULT_FALLBACK_PCIE_EFF_GBPS: f32 = 32.0;
/// Default CPU `SpinPool` physical-core wakeup overhead (microseconds).
pub const DEFAULT_CPU_WAKE_US: f32 = 0.5;
/// Default PCIe H2D DMA + kernel launch latency floor (microseconds).
pub const DEFAULT_PCIE_LAUNCH_US: f32 = 6.0;

const MIN_BW_GBPS: f32 = 1.0;
const MAX_BW_GBPS: f32 = 2_000.0;
const MAX_WAIT_TRIM: f32 = 0.30;
const OUTLIER_WARMUP_STEPS: u64 = 4;

fn default_b_ram_gbps() -> f32 {
    DEFAULT_FALLBACK_RAM_GEMV_GBPS
}
fn default_b_pcie_gbps() -> f32 {
    DEFAULT_FALLBACK_PCIE_EFF_GBPS
}
fn default_deadband_us() -> f32 {
    2.0
}
fn default_max_slew_per_step() -> f32 {
    0.06
}
fn default_outlier_clamp_ratio() -> f32 {
    4.0
}
fn default_cpu_wake_us() -> f32 {
    DEFAULT_CPU_WAKE_US
}
fn default_pcie_launch_us() -> f32 {
    DEFAULT_PCIE_LAUNCH_US
}

/// Configuration for [`OnlineSplitController`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SplitControllerConfig {
    pub initial_c_star: f32,
    pub min_cpu_fraction: f32,
    pub max_cpu_fraction: f32,
    pub ema_alpha: f32,
    pub wait_gain: f32,
    pub deadband_us: f32,
    pub max_slew_per_step: f32,
    pub outlier_clamp_ratio: f32,
    pub initial_b_ram_gbps: f32,
    pub initial_b_pcie_gbps: f32,
    pub cpu_wake_us: f32,
    pub pcie_launch_us: f32,
}

impl Default for SplitControllerConfig {
    fn default() -> Self {
        Self::from_measured_bandwidth(
            DEFAULT_FALLBACK_RAM_GEMV_GBPS,
            DEFAULT_FALLBACK_PCIE_EFF_GBPS,
            12 * 1024 * 1024 * 1024,
            16 * 1024 * 1024 * 1024,
        )
    }
}

impl SplitControllerConfig {
    /// Builds a hardware-calibrated split controller configuration from live measured host DDR
    /// and PCIe H2D bandwidths (`GB/s`) plus dynamically probed usable VRAM and available host RAM
    /// budgets (`bytes`).
    ///
    /// - When `usable_vram == 0` (CPU-only host) or `pcie_gbps <= 0.0`, pins `c* = 1.0`.
    /// - When `ram_avail == 0` or `ddr_gbps <= 0.0`, pins `c* = 0.0`.
    /// - Otherwise computes `c* = clamp(ddr_gbps / (ddr_gbps + pcie_gbps), min, max)`.
    pub fn from_measured_bandwidth(
        ddr_gbps: f32,
        pcie_gbps: f32,
        usable_vram: u64,
        ram_avail: u64,
    ) -> Self {
        let b_ram_raw = sanitize_finite(ddr_gbps, 0.0).max(0.0);
        let b_pcie_raw = sanitize_finite(pcie_gbps, 0.0).max(0.0);

        if usable_vram == 0 || b_pcie_raw <= 0.0 {
            let b_ram = if b_ram_raw > 0.0 {
                b_ram_raw.clamp(MIN_BW_GBPS, MAX_BW_GBPS)
            } else {
                DEFAULT_FALLBACK_RAM_GEMV_GBPS
            };
            return Self {
                initial_c_star: 1.0,
                min_cpu_fraction: 1.0,
                max_cpu_fraction: 1.0,
                ema_alpha: 0.20,
                wait_gain: 0.15,
                deadband_us: 2.0,
                max_slew_per_step: 0.06,
                outlier_clamp_ratio: 4.0,
                initial_b_ram_gbps: b_ram,
                initial_b_pcie_gbps: MIN_BW_GBPS,
                cpu_wake_us: DEFAULT_CPU_WAKE_US,
                pcie_launch_us: DEFAULT_PCIE_LAUNCH_US,
            };
        }

        if ram_avail == 0 || b_ram_raw <= 0.0 {
            let b_pcie = b_pcie_raw.clamp(MIN_BW_GBPS, MAX_BW_GBPS);
            return Self {
                initial_c_star: 0.0,
                min_cpu_fraction: 0.0,
                max_cpu_fraction: 0.0,
                ema_alpha: 0.20,
                wait_gain: 0.15,
                deadband_us: 2.0,
                max_slew_per_step: 0.06,
                outlier_clamp_ratio: 4.0,
                initial_b_ram_gbps: MIN_BW_GBPS,
                initial_b_pcie_gbps: b_pcie,
                cpu_wake_us: DEFAULT_CPU_WAKE_US,
                pcie_launch_us: DEFAULT_PCIE_LAUNCH_US,
            };
        }

        let b_ram = b_ram_raw.clamp(MIN_BW_GBPS, MAX_BW_GBPS);
        let b_pcie = b_pcie_raw.clamp(MIN_BW_GBPS, MAX_BW_GBPS);
        let max_cpu_fraction = if ram_avail < 2 * 1024 * 1024 * 1024 {
            0.50
        } else {
            0.85
        };
        let c_bw = (b_ram / (b_ram + b_pcie)).clamp(0.0, max_cpu_fraction);

        Self {
            initial_c_star: c_bw,
            min_cpu_fraction: 0.0,
            max_cpu_fraction,
            ema_alpha: 0.20,
            wait_gain: 0.15,
            deadband_us: 2.0,
            max_slew_per_step: 0.06,
            outlier_clamp_ratio: 4.0,
            initial_b_ram_gbps: b_ram,
            initial_b_pcie_gbps: b_pcie,
            cpu_wake_us: DEFAULT_CPU_WAKE_US,
            pcie_launch_us: DEFAULT_PCIE_LAUNCH_US,
        }
    }
}

/// Per-step real microsecond execution and barrier-wait telemetry fed into [`OnlineSplitController`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepSplitTelemetry {
    /// Wall-clock microseconds spent executing cold experts on host CPU (`HybridMoeExecutor`).
    pub cpu_exec_us: f32,
    /// Wall-clock microseconds spent on PCIe H2D DMA + GPU compute for PCIe-routed cold experts.
    pub pcie_gpu_exec_us: f32,
    /// Microseconds the GPU stalled at the canonical merge barrier waiting for CPU cold experts.
    pub gpu_wait_us: f32,
    /// Microseconds the CPU sat idle waiting for PCIe H2D / GPU compute to finish.
    pub cpu_wait_us: f32,
    /// Exact cold-expert weight bytes processed by host CPU this step (`0` if unavailable).
    pub cpu_bytes: u64,
    /// Exact cold-expert weight bytes transferred over PCIe H2D this step (`0` if unavailable).
    pub pcie_bytes: u64,
    /// Number of cold experts executed by CPU this step (`0` if unavailable).
    pub cpu_experts: u32,
    /// Number of cold experts transferred over PCIe H2D this step (`0` if unavailable).
    pub pcie_experts: u32,
    /// Optional GPU hot-expert + shared-expert compute duration overlapped with CPU (microseconds).
    pub gpu_hot_us: f32,
}

impl StepSplitTelemetry {
    /// Constructs a pure byte + timing telemetry sample, deriving barrier waits automatically
    /// from `(cpu_exec_us, gpu_hot_us.max(pcie_gpu_exec_us))`.
    #[inline]
    pub fn from_bytes_and_us(
        cpu_bytes: u64,
        cpu_exec_us: f32,
        pcie_bytes: u64,
        pcie_gpu_exec_us: f32,
        gpu_hot_us: f32,
    ) -> Self {
        let gpu_side = pcie_gpu_exec_us.max(gpu_hot_us).max(0.0);
        let cpu_side = cpu_exec_us.max(0.0);
        Self {
            cpu_exec_us: cpu_side,
            pcie_gpu_exec_us: pcie_gpu_exec_us.max(0.0),
            gpu_wait_us: (cpu_side - gpu_side).max(0.0),
            cpu_wait_us: (gpu_side - cpu_side).max(0.0),
            cpu_bytes,
            pcie_bytes,
            cpu_experts: 0,
            pcie_experts: 0,
            gpu_hot_us: gpu_hot_us.max(0.0),
        }
    }
}

/// Live telemetry snapshot of the closed-loop `c*` controller state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitTelemetrySnapshot {
    pub c_star: f32,
    pub c_star_bandwidth: f32,
    pub wait_trim: f32,
    pub b_ram_gemv_gbps: f32,
    pub b_pcie_eff_gbps: f32,
    pub ema_cpu_us: f32,
    pub ema_pcie_gpu_us: f32,
    pub ema_gpu_wait_us: f32,
    pub ema_cpu_wait_us: f32,
    /// Fraction of step critical-path time spent in cross-device wait (`0.0` = perfect overlap).
    pub critical_path_stall_ratio: f32,
    pub outliers_clamped: u64,
    pub observations: u64,
}

/// Discrete makespan-optimal cold-expert split decision returned by
/// [`OnlineSplitController::partition_cold_makespan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColdPartitionDecision {
    pub cpu_count: usize,
    pub pcie_dma_count: usize,
    pub est_cpu_us: f32,
    pub est_gpu_side_us: f32,
    pub est_makespan_us: f32,
}

/// Closed-loop online adaptive split controller balancing host DDR5 Zen 5 AVX-512 compute
/// (`B_ram_gemv`) against RTX 5080 PCIe Gen 5 H2D DMA + GPU compute (`B_pcie_eff`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineSplitController {
    c_star: f32,
    min_cpu_fraction: f32,
    max_cpu_fraction: f32,
    ema_alpha: f32,
    gain: f32,
    ema_cpu_ms: f32,
    ema_pcie_gpu_ms: f32,
    observations: u64,
    #[serde(default = "default_b_ram_gbps")]
    b_ram_gemv_gbps: f32,
    #[serde(default = "default_b_pcie_gbps")]
    b_pcie_eff_gbps: f32,
    #[serde(default)]
    ema_gpu_wait_us: f32,
    #[serde(default)]
    ema_cpu_wait_us: f32,
    #[serde(default)]
    wait_trim: f32,
    #[serde(default = "default_deadband_us")]
    deadband_us: f32,
    #[serde(default = "default_max_slew_per_step")]
    max_slew_per_step: f32,
    #[serde(default = "default_outlier_clamp_ratio")]
    outlier_clamp_ratio: f32,
    #[serde(default = "default_cpu_wake_us")]
    cpu_wake_us: f32,
    #[serde(default = "default_pcie_launch_us")]
    pcie_launch_us: f32,
    #[serde(default)]
    ram_bw_obs: u64,
    #[serde(default)]
    pcie_bw_obs: u64,
    #[serde(default)]
    wait_obs: u64,
    #[serde(default)]
    outliers_clamped: u64,
}

impl OnlineSplitController {
    /// Primary parameterized constructor calibrated from measured host DDR bandwidth (`GB/s`),
    /// measured PCIe H2D bandwidth (`GB/s`), usable GPU VRAM (`bytes`), and available host RAM (`bytes`).
    pub fn from_measured_bandwidth(
        ddr_gbps: f32,
        pcie_gbps: f32,
        usable_vram: u64,
        ram_avail: u64,
    ) -> Self {
        Self::from_config(SplitControllerConfig::from_measured_bandwidth(
            ddr_gbps,
            pcie_gbps,
            usable_vram,
            ram_avail,
        ))
    }

    /// Deprecated compatibility alias retained until `oflo-engine/src/forward.rs` migrates
    /// to [`Self::from_measured_bandwidth`].
    #[deprecated(note = "use OnlineSplitController::from_measured_bandwidth(ddr_gbps, pcie_gbps, usable_vram, ram_avail)")]
    pub fn new_rtx5080_zen5() -> Self {
        Self::from_config(SplitControllerConfig::default())
    }

    pub fn from_config(cfg: SplitControllerConfig) -> Self {
        let min_f = sanitize_finite(cfg.min_cpu_fraction, 0.0).clamp(0.0, 1.0);
        let max_f = sanitize_finite(cfg.max_cpu_fraction, 0.85).clamp(min_f, 1.0);
        let b_ram = sanitize_finite(cfg.initial_b_ram_gbps, DEFAULT_FALLBACK_RAM_GEMV_GBPS)
            .clamp(MIN_BW_GBPS, MAX_BW_GBPS);
        let b_pcie = sanitize_finite(cfg.initial_b_pcie_gbps, DEFAULT_FALLBACK_PCIE_EFF_GBPS)
            .clamp(MIN_BW_GBPS, MAX_BW_GBPS);
        let fallback_c = (b_ram / (b_ram + b_pcie)).clamp(min_f, max_f);
        let c_init = sanitize_finite(cfg.initial_c_star, fallback_c).clamp(min_f, max_f);

        Self {
            c_star: c_init,
            min_cpu_fraction: min_f,
            max_cpu_fraction: max_f,
            ema_alpha: sanitize_finite(cfg.ema_alpha, 0.20).clamp(0.01, 1.0),
            gain: sanitize_finite(cfg.wait_gain, 0.15).clamp(0.01, 0.50),
            ema_cpu_ms: 0.0,
            ema_pcie_gpu_ms: 0.0,
            observations: 0,
            b_ram_gemv_gbps: b_ram,
            b_pcie_eff_gbps: b_pcie,
            ema_gpu_wait_us: 0.0,
            ema_cpu_wait_us: 0.0,
            wait_trim: 0.0,
            deadband_us: sanitize_finite(cfg.deadband_us, 2.0).max(0.0),
            max_slew_per_step: sanitize_finite(cfg.max_slew_per_step, 0.06).clamp(0.005, 0.50),
            outlier_clamp_ratio: sanitize_finite(cfg.outlier_clamp_ratio, 4.0).clamp(1.5, 50.0),
            cpu_wake_us: sanitize_finite(cfg.cpu_wake_us, DEFAULT_CPU_WAKE_US).max(0.0),
            pcie_launch_us: sanitize_finite(cfg.pcie_launch_us, DEFAULT_PCIE_LAUNCH_US).max(0.0),
            ram_bw_obs: 0,
            pcie_bw_obs: 0,
            wait_obs: 0,
            outliers_clamped: 0,
        }
    }

    pub fn new(
        initial_c_star: f32,
        min_cpu_fraction: f32,
        max_cpu_fraction: f32,
        ema_alpha: f32,
        gain: f32,
    ) -> Self {
        let min_f = sanitize_finite(min_cpu_fraction, 0.0).clamp(0.0, 1.0);
        let max_f = sanitize_finite(max_cpu_fraction, 0.85).clamp(min_f, 1.0);
        let c_init = sanitize_finite(initial_c_star, 0.50).clamp(min_f, max_f);
        let total_bw = DEFAULT_FALLBACK_RAM_GEMV_GBPS + DEFAULT_FALLBACK_PCIE_EFF_GBPS;
        let b_ram = (total_bw * c_init).clamp(MIN_BW_GBPS, MAX_BW_GBPS);
        let b_pcie = (total_bw * (1.0 - c_init)).clamp(MIN_BW_GBPS, MAX_BW_GBPS);
        Self::from_config(SplitControllerConfig {
            initial_c_star: c_init,
            min_cpu_fraction: min_f,
            max_cpu_fraction: max_f,
            ema_alpha,
            wait_gain: gain,
            initial_b_ram_gbps: b_ram,
            initial_b_pcie_gbps: b_pcie,
            ..SplitControllerConfig::default()
        })
    }

    #[inline]
    pub fn c_star(&self) -> f32 {
        self.c_star
    }

    /// Physical bandwidth ratio `B_ram_gemv / (B_ram_gemv + B_pcie_eff)` prior to wait-trim.
    #[inline]
    pub fn c_star_bandwidth(&self) -> f32 {
        let denom = (self.b_ram_gemv_gbps + self.b_pcie_eff_gbps).max(1e-6);
        (self.b_ram_gemv_gbps / denom).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn b_ram_gemv_gbps(&self) -> f32 {
        self.b_ram_gemv_gbps
    }

    #[inline]
    pub fn b_pcie_eff_gbps(&self) -> f32 {
        self.b_pcie_eff_gbps
    }

    #[inline]
    pub fn ema_cpu_ms(&self) -> f32 {
        self.ema_cpu_ms
    }

    #[inline]
    pub fn ema_pcie_gpu_ms(&self) -> f32 {
        self.ema_pcie_gpu_ms
    }

    #[inline]
    pub fn ema_gpu_wait_us(&self) -> f32 {
        self.ema_gpu_wait_us
    }

    #[inline]
    pub fn ema_cpu_wait_us(&self) -> f32 {
        self.ema_cpu_wait_us
    }

    #[inline]
    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// Returns a full diagnostic telemetry snapshot of the online `c*` controller.
    pub fn snapshot(&self) -> SplitTelemetrySnapshot {
        let ema_cpu_us = self.ema_cpu_ms * 1_000.0;
        let ema_pcie_gpu_us = self.ema_pcie_gpu_ms * 1_000.0;
        let crit_us = ema_cpu_us.max(ema_pcie_gpu_us).max(1e-3);
        let stall_us = self.ema_gpu_wait_us.max(self.ema_cpu_wait_us);
        let critical_path_stall_ratio = if self.wait_obs == 0 {
            0.0
        } else {
            (stall_us / crit_us).clamp(0.0, 1.0)
        };
        SplitTelemetrySnapshot {
            c_star: self.c_star,
            c_star_bandwidth: self.c_star_bandwidth(),
            wait_trim: self.wait_trim,
            b_ram_gemv_gbps: self.b_ram_gemv_gbps,
            b_pcie_eff_gbps: self.b_pcie_eff_gbps,
            ema_cpu_us,
            ema_pcie_gpu_us,
            ema_gpu_wait_us: self.ema_gpu_wait_us,
            ema_cpu_wait_us: self.ema_cpu_wait_us,
            critical_path_stall_ratio,
            outliers_clamped: self.outliers_clamped,
            observations: self.observations,
        }
    }

    /// Resets dynamic EWMA telemetry while retaining calibrated bandwidth priors and bounds.
    pub fn reset_telemetry(&mut self) {
        self.ema_cpu_ms = 0.0;
        self.ema_pcie_gpu_ms = 0.0;
        self.ema_gpu_wait_us = 0.0;
        self.ema_cpu_wait_us = 0.0;
        self.wait_trim = 0.0;
        self.observations = 0;
        self.ram_bw_obs = 0;
        self.pcie_bw_obs = 0;
        self.wait_obs = 0;
        self.outliers_clamped = 0;
        self.c_star = self
            .c_star_bandwidth()
            .clamp(self.min_cpu_fraction, self.max_cpu_fraction);
    }

    /// Winsorizes a positive timing measurement against its running EWMA after warmup to reject
    /// single-step Windows 11 WDDM/DPC preemption spikes while still tracking permanent shifts.
    #[inline]
    fn winsorize_duration(&mut self, raw: f32, ema: f32, floor: f32) -> f32 {
        let v = raw.max(floor);
        if self.observations >= OUTLIER_WARMUP_STEPS && ema > floor * 2.0 {
            let cap = ema * self.outlier_clamp_ratio;
            if v > cap {
                self.outliers_clamped = self.outliers_clamped.saturating_add(1);
                return cap;
            }
        }
        v
    }

    /// Updates online `c*` from observed CPU and PCIe+GPU step durations (milliseconds).
    ///
    /// Uses the exact algebraic bandwidth ratio implied by `(c*, t_cpu, t_pcie_gpu)`:
    /// `c*_implied = (c* * t_pcie) / (c* * t_pcie + (1 - c*) * t_cpu) == B_ram / (B_ram + B_pcie)`
    /// smoothed with EWMA and slew-rate bounds so it converges rapidly to exact equilibrium
    /// with zero oscillation.
    pub fn observe_step(&mut self, t_cpu_ms: f32, t_pcie_gpu_ms: f32) -> f32 {
        if !t_cpu_ms.is_finite() || !t_pcie_gpu_ms.is_finite() {
            return self.c_star;
        }
        let t_cpu = self.winsorize_duration(t_cpu_ms, self.ema_cpu_ms, 1e-6);
        let t_gpu = self.winsorize_duration(t_pcie_gpu_ms, self.ema_pcie_gpu_ms, 1e-6);
        let a = self.ema_alpha;

        if self.observations == 0 {
            self.ema_cpu_ms = t_cpu;
            self.ema_pcie_gpu_ms = t_gpu;
        } else {
            self.ema_cpu_ms = a * t_cpu + (1.0 - a) * self.ema_cpu_ms;
            self.ema_pcie_gpu_ms = a * t_gpu + (1.0 - a) * self.ema_pcie_gpu_ms;
        }
        self.observations = self.observations.saturating_add(1);

        // Update synthetic wait EWMAs from duration skew
        let cpu_us = t_cpu * 1_000.0;
        let gpu_us = t_gpu * 1_000.0;
        let gpu_wait = (cpu_us - gpu_us).max(0.0);
        let cpu_wait = (gpu_us - cpu_us).max(0.0);
        if self.wait_obs == 0 {
            self.ema_gpu_wait_us = gpu_wait;
            self.ema_cpu_wait_us = cpu_wait;
        } else {
            self.ema_gpu_wait_us = a * gpu_wait + (1.0 - a) * self.ema_gpu_wait_us;
            self.ema_cpu_wait_us = a * cpu_wait + (1.0 - a) * self.ema_cpu_wait_us;
        }
        self.wait_obs = self.wait_obs.saturating_add(1);

        let c = self.c_star;
        let next_c = if c > 0.005 && c < 0.995 {
            // Exact implied bandwidth split: B_ram / (B_ram + B_pcie)
            let num = c * t_gpu;
            let den = (num + (1.0 - c) * t_cpu).max(1e-12);
            let implied = (num / den).clamp(self.min_cpu_fraction, self.max_cpu_fraction);
            let blend = a.max(self.gain);
            let delta = (blend * (implied - c)).clamp(-self.max_slew_per_step, self.max_slew_per_step);
            // Keep internal bandwidth ratio coherent with implied throughput
            let total_bw = (self.b_ram_gemv_gbps + self.b_pcie_eff_gbps).max(2.0);
            let target_ram = (total_bw * implied).clamp(MIN_BW_GBPS, MAX_BW_GBPS);
            let target_pcie = (total_bw - target_ram).clamp(MIN_BW_GBPS, MAX_BW_GBPS);
            self.b_ram_gemv_gbps = a * target_ram + (1.0 - a) * self.b_ram_gemv_gbps;
            self.b_pcie_eff_gbps = a * target_pcie + (1.0 - a) * self.b_pcie_eff_gbps;
            c + delta
        } else {
            let denom = (self.ema_cpu_ms + self.ema_pcie_gpu_ms).max(1e-6);
            let imbalance = (self.ema_pcie_gpu_ms - self.ema_cpu_ms) / denom;
            let delta = (self.gain * imbalance).clamp(-self.max_slew_per_step, self.max_slew_per_step);
            c + delta
        };

        self.c_star = next_c.clamp(self.min_cpu_fraction, self.max_cpu_fraction);
        self.c_star
    }

    /// Lightweight microsecond closed-loop update driven directly by per-step execution and
    /// cross-device barrier wait telemetry (`gpu_wait_us` vs `cpu_wait_us`).
    pub fn observe_us(
        &mut self,
        cpu_exec_us: f32,
        pcie_gpu_exec_us: f32,
        gpu_wait_us: f32,
        cpu_wait_us: f32,
    ) -> f32 {
        let sample = StepSplitTelemetry {
            cpu_exec_us,
            pcie_gpu_exec_us,
            gpu_wait_us,
            cpu_wait_us,
            ..StepSplitTelemetry::default()
        };
        self.observe_telemetry(&sample)
    }

    /// Full closed-loop update from real per-step microsecond telemetry:
    /// 1. Independently updates physical `B_ram_gemv` (`GB/s`) and `B_pcie_eff` (`GB/s`) EWMAs
    ///    whenever `cpu_bytes` / `pcie_bytes` (or `cpu_experts` / `pcie_experts`) are observed —
    ///    so one-sided steps (`N_cpu = 1, N_pcie = 0`) refine the active side without corrupting
    ///    the idle side!
    /// 2. Computes `c*_bw = B_ram_gemv / (B_ram_gemv + B_pcie_eff)`.
    /// 3. Applies deadband-filtered, anti-windup bounded `gpu_wait_us` vs `cpu_wait_us` trim so
    ///    GPU hot-expert overlap headroom is exploited without stalling either device.
    /// 4. Smoothly updates `c*` within `[min_cpu_fraction, max_cpu_fraction]` and slew limits.
    pub fn observe_telemetry(&mut self, sample: &StepSplitTelemetry) -> f32 {
        if !sample.cpu_exec_us.is_finite()
            || !sample.pcie_gpu_exec_us.is_finite()
            || !sample.gpu_wait_us.is_finite()
            || !sample.cpu_wait_us.is_finite()
        {
            return self.c_star;
        }

        let a = self.ema_alpha;
        let cpu_us_raw = sample.cpu_exec_us.max(0.0);
        let pcie_us_raw = sample.pcie_gpu_exec_us.max(0.0);
        let gpu_wait_raw = sample.gpu_wait_us.max(0.0);
        let cpu_wait_raw = sample.cpu_wait_us.max(0.0);

        let cpu_us = if cpu_us_raw > 0.0 {
            self.winsorize_duration(cpu_us_raw, self.ema_cpu_ms * 1_000.0, 0.1)
        } else {
            0.0
        };
        let pcie_us = if pcie_us_raw > 0.0 {
            self.winsorize_duration(pcie_us_raw, self.ema_pcie_gpu_ms * 1_000.0, 0.1)
        } else {
            0.0
        };

        // Update execution-duration EWMAs only on active channels (prevents 0-work side poisoning)
        if cpu_us > 0.0 {
            let cpu_ms = cpu_us * 1e-3;
            if self.ema_cpu_ms == 0.0 {
                self.ema_cpu_ms = cpu_ms;
            } else {
                self.ema_cpu_ms = a * cpu_ms + (1.0 - a) * self.ema_cpu_ms;
            }
        }
        if pcie_us > 0.0 {
            let pcie_ms = pcie_us * 1e-3;
            if self.ema_pcie_gpu_ms == 0.0 {
                self.ema_pcie_gpu_ms = pcie_ms;
            } else {
                self.ema_pcie_gpu_ms = a * pcie_ms + (1.0 - a) * self.ema_pcie_gpu_ms;
            }
        }

        // Winsorize wait telemetry against critical path scale
        let wait_cap = (self.ema_cpu_ms.max(self.ema_pcie_gpu_ms) * 1_000.0)
            .max(50.0)
            * self.outlier_clamp_ratio;
        let gpu_wait = if self.observations >= OUTLIER_WARMUP_STEPS && gpu_wait_raw > wait_cap {
            self.outliers_clamped = self.outliers_clamped.saturating_add(1);
            wait_cap
        } else {
            gpu_wait_raw
        };
        let cpu_wait = if self.observations >= OUTLIER_WARMUP_STEPS && cpu_wait_raw > wait_cap {
            self.outliers_clamped = self.outliers_clamped.saturating_add(1);
            wait_cap
        } else {
            cpu_wait_raw
        };

        if self.wait_obs == 0 {
            self.ema_gpu_wait_us = gpu_wait;
            self.ema_cpu_wait_us = cpu_wait;
        } else {
            self.ema_gpu_wait_us = a * gpu_wait + (1.0 - a) * self.ema_gpu_wait_us;
            self.ema_cpu_wait_us = a * cpu_wait + (1.0 - a) * self.ema_cpu_wait_us;
        }
        self.wait_obs = self.wait_obs.saturating_add(1);
        self.observations = self.observations.saturating_add(1);

        // 1. Physical bandwidth estimation: B = bytes / (us * 1000) in SI GB/s
        let mut has_explicit_bw = false;
        let cpu_work_bytes = if sample.cpu_bytes > 0 {
            sample.cpu_bytes
        } else if sample.cpu_experts > 0 {
            // Proxy work bytes (1.5 MiB/expert) preserving exact relative CPU vs PCIe ratio
            (sample.cpu_experts as u64) * (1536 * 1024)
        } else {
            0
        };
        let pcie_work_bytes = if sample.pcie_bytes > 0 {
            sample.pcie_bytes
        } else if sample.pcie_experts > 0 {
            (sample.pcie_experts as u64) * (1536 * 1024)
        } else {
            0
        };

        if cpu_work_bytes > 0 && cpu_us > 0.0 {
            let obs_gbps = ((cpu_work_bytes as f64) / ((cpu_us as f64) * 1_000.0)) as f32;
            let obs_clamped = obs_gbps.clamp(MIN_BW_GBPS, MAX_BW_GBPS);
            self.b_ram_gemv_gbps = a * obs_clamped + (1.0 - a) * self.b_ram_gemv_gbps;
            self.ram_bw_obs = self.ram_bw_obs.saturating_add(1);
            has_explicit_bw = true;
        }
        if pcie_work_bytes > 0 && pcie_us > 0.0 {
            let obs_gbps = ((pcie_work_bytes as f64) / ((pcie_us as f64) * 1_000.0)) as f32;
            let obs_clamped = obs_gbps.clamp(MIN_BW_GBPS, MAX_BW_GBPS);
            self.b_pcie_eff_gbps = a * obs_clamped + (1.0 - a) * self.b_pcie_eff_gbps;
            self.pcie_bw_obs = self.pcie_bw_obs.saturating_add(1);
            has_explicit_bw = true;
        }

        // Fallback implied-bandwidth update when bytes/experts are omitted but both timings exist
        if !has_explicit_bw && cpu_us > 0.0 && pcie_us > 0.0 && self.c_star > 0.005 && self.c_star < 0.995 {
            let num = self.c_star * pcie_us;
            let den = (num + (1.0 - self.c_star) * cpu_us).max(1e-9);
            let implied = (num / den).clamp(0.01, 0.99);
            let total_bw = (self.b_ram_gemv_gbps + self.b_pcie_eff_gbps).max(2.0);
            let target_ram = (total_bw * implied).clamp(MIN_BW_GBPS, MAX_BW_GBPS);
            let target_pcie = (total_bw - target_ram).clamp(MIN_BW_GBPS, MAX_BW_GBPS);
            self.b_ram_gemv_gbps = a * target_ram + (1.0 - a) * self.b_ram_gemv_gbps;
            self.b_pcie_eff_gbps = a * target_pcie + (1.0 - a) * self.b_pcie_eff_gbps;
        }

        // 2. Closed-loop wait-imbalance trim with deadband + anti-windup
        // Only apply wait trim when both sides participated or GPU hot-overlap created real wait
        let both_active = (cpu_us > 0.0 && pcie_us > 0.0)
            || sample.gpu_hot_us > 0.0
            || (!has_explicit_bw && (gpu_wait > 0.0 || cpu_wait > 0.0));
        if both_active {
            let net_wait_us = self.ema_cpu_wait_us - self.ema_gpu_wait_us;
            if net_wait_us.abs() > self.deadband_us {
                let excess = net_wait_us - net_wait_us.signum() * self.deadband_us;
                let scale_us = (self.ema_cpu_ms * 1_000.0 + self.ema_pcie_gpu_ms * 1_000.0)
                    .max(sample.gpu_hot_us)
                    .max(10.0);
                let norm_err = (excess / scale_us).clamp(-1.0, 1.0);
                // Anti-windup: never push wait_trim further into an already saturated bound
                let saturated_high =
                    self.c_star >= self.max_cpu_fraction - 1e-4 && norm_err > 0.0;
                let saturated_low =
                    self.c_star <= self.min_cpu_fraction + 1e-4 && norm_err < 0.0;
                if !saturated_high && !saturated_low {
                    let eff_gain = if has_explicit_bw {
                        self.gain * 0.5
                    } else {
                        self.gain
                    };
                    self.wait_trim =
                        (self.wait_trim + eff_gain * norm_err).clamp(-MAX_WAIT_TRIM, MAX_WAIT_TRIM);
                }
            }
        }

        // 3. Combine physical c*_bw + wait_trim, clamp to [min, max], and slew-rate limit
        let c_bw = self.c_star_bandwidth();
        let target_c = (c_bw + self.wait_trim).clamp(self.min_cpu_fraction, self.max_cpu_fraction);
        let delta = (target_c - self.c_star).clamp(-self.max_slew_per_step, self.max_slew_per_step);
        self.c_star = (self.c_star + delta).clamp(self.min_cpu_fraction, self.max_cpu_fraction);
        self.c_star
    }

    /// Partitions `total_cold_experts` Tier-2 `PinnedRam` experts into `(cpu_count, pcie_dma_count)`.
    #[inline]
    pub fn partition_cold_count(&self, total_cold_experts: usize) -> (usize, usize) {
        if total_cold_experts == 0 {
            return (0, 0);
        }
        let cpu = ((total_cold_experts as f32) * self.c_star).round() as usize;
        let cpu = cpu.min(total_cold_experts);
        (cpu, total_cold_experts - cpu)
    }

    /// Exact discrete makespan minimizer for small cold-expert batches (`N_cold = 1..32`).
    ///
    /// Evaluates every feasible integer split `k in [min_k..=max_k]` against live measured
    /// `(B_ram_gemv, B_pcie_eff)`, fixed Zen 5 wake (`cpu_wake_us`) vs WDDM PCIe launch latency
    /// (`pcie_launch_us`), and overlapped `gpu_hot_overlap_us`, selecting the exact integer split
    /// minimizing `max(est_cpu_us(k), est_gpu_side_us(N - k))`.
    pub fn partition_cold_makespan(
        &self,
        total_cold_experts: usize,
        expert_bytes: usize,
        gpu_hot_overlap_us: f32,
    ) -> ColdPartitionDecision {
        if total_cold_experts == 0 {
            let hot = gpu_hot_overlap_us.max(0.0);
            return ColdPartitionDecision {
                cpu_count: 0,
                pcie_dma_count: 0,
                est_cpu_us: 0.0,
                est_gpu_side_us: hot,
                est_makespan_us: hot,
            };
        }

        let hot_us = sanitize_finite(gpu_hot_overlap_us, 0.0).max(0.0);
        let bytes_per_exp = expert_bytes.max(1) as f64;
        let ram_us_per_exp = (bytes_per_exp / ((self.b_ram_gemv_gbps as f64) * 1_000.0)) as f32;
        let pcie_us_per_exp = (bytes_per_exp / ((self.b_pcie_eff_gbps as f64) * 1_000.0)) as f32;

        // Respect min/max fraction bounds while always allowing at least one feasible discrete split
        let min_k = ((total_cold_experts as f32) * self.min_cpu_fraction).floor() as usize;
        let max_k = if self.max_cpu_fraction <= 0.0 {
            0
        } else {
            (((total_cold_experts as f32) * self.max_cpu_fraction).ceil() as usize)
                .min(total_cold_experts)
                .max(min_k)
        };

        let mut best: Option<ColdPartitionDecision> = None;
        for cpu_k in min_k..=max_k {
            let pcie_k = total_cold_experts - cpu_k;
            let est_cpu_us = if cpu_k == 0 {
                0.0
            } else {
                self.cpu_wake_us + (cpu_k as f32) * ram_us_per_exp
            };
            let est_pcie_us = if pcie_k == 0 {
                0.0
            } else {
                self.pcie_launch_us + (pcie_k as f32) * pcie_us_per_exp
            };
            // PCIe H2D overlaps with GPU hot-expert compute on Stream::DmaH2D
            let est_gpu_side_us = hot_us.max(est_pcie_us);
            let est_makespan_us = est_cpu_us.max(est_gpu_side_us);

            let cand = ColdPartitionDecision {
                cpu_count: cpu_k,
                pcie_dma_count: pcie_k,
                est_cpu_us,
                est_gpu_side_us,
                est_makespan_us,
            };

            let better = match best {
                None => true,
                Some(prev) => {
                    if (cand.est_makespan_us - prev.est_makespan_us).abs() > 1e-3 {
                        cand.est_makespan_us < prev.est_makespan_us
                    } else {
                        // On exact makespan tie (e.g. both hidden inside GPU hot compute), prefer
                        // fewer PCIe DMA transfers to preserve PCIe Gen 5 headroom for lookahead!
                        cand.pcie_dma_count < prev.pcie_dma_count
                    }
                }
            };
            if better {
                best = Some(cand);
            }
        }

        best.unwrap_or(ColdPartitionDecision {
            cpu_count: 0,
            pcie_dma_count: total_cold_experts,
            est_cpu_us: 0.0,
            est_gpu_side_us: hot_us,
            est_makespan_us: hot_us,
        })
    }

    /// Byte-weighted prefix split for heterogeneous-quant cold experts (`expert_byte_sizes`),
    /// returning `(cpu_count, pcie_dma_count)` whose byte share best matches `c*`.
    pub fn partition_cold_by_bytes(&self, expert_byte_sizes: &[usize]) -> (usize, usize) {
        let n = expert_byte_sizes.len();
        if n == 0 {
            return (0, 0);
        }
        let total_bytes: u64 = expert_byte_sizes.iter().map(|&b| b as u64).sum();
        if total_bytes == 0 {
            return self.partition_cold_count(n);
        }
        let target_bytes = (total_bytes as f64) * (self.c_star as f64);
        let mut best_k = 0usize;
        let mut best_err = target_bytes.abs();
        let mut prefix = 0u64;
        for (i, &sz) in expert_byte_sizes.iter().enumerate() {
            prefix += sz as u64;
            let err = ((prefix as f64) - target_bytes).abs();
            if err < best_err {
                best_err = err;
                best_k = i + 1;
            }
        }
        (best_k, n - best_k)
    }

    /// Partitions a dense matrix's `total_rows` into `(cpu_rows, pcie_gpu_rows)` snapped to
    /// `OfloTile128` 32-row tile boundaries (`oflo_cpu::DenseSplitPlan` compatible).
    #[inline]
    pub fn partition_dense_rows(&self, total_rows: usize) -> (usize, usize) {
        let tile = OFLO_TILE128_ROWS as usize;
        let raw_cpu = ((total_rows as f32) * self.c_star).round() as usize;
        let aligned = ((raw_cpu + tile / 2) / tile) * tile;
        let cpu = aligned.min(total_rows);
        (cpu, total_rows - cpu)
    }

    /// Makespan-optimal cold-expert split constrained by [`Ddr5ContentionGovernor`].
    ///
    /// When `B_ioring_write + B_h2d_read + B_cpu_gemv_read > 0.85 * B_ddr5_measured`, throttles
    /// `Ddr5GpuPromoteDma` (`pcie_dma_count`) FIRST so `IoRing` NVMe writes and `Ddr5CpuDirect`
    /// host GEMV reads remain unstarved.
    pub fn partition_cold_with_ddr5_governor(
        &self,
        total_cold_experts: usize,
        expert_bytes: usize,
        gpu_hot_overlap_us: f32,
        governor: &Ddr5ContentionGovernor,
    ) -> ColdPartitionDecision {
        let mut decision =
            self.partition_cold_makespan(total_cold_experts, expert_bytes, gpu_hot_overlap_us);
        if decision.pcie_dma_count == 0 {
            return decision;
        }
        let allowed_dma = governor.throttle_gpu_promote_count(decision.pcie_dma_count);
        if allowed_dma < decision.pcie_dma_count {
            let shifted = decision.pcie_dma_count - allowed_dma;
            decision.pcie_dma_count = allowed_dma;
            decision.cpu_count += shifted;
            let bytes_per_exp = expert_bytes.max(1) as f64;
            let ram_us_per_exp = (bytes_per_exp / ((self.b_ram_gemv_gbps as f64) * 1_000.0)) as f32;
            let pcie_us_per_exp =
                (bytes_per_exp / ((self.b_pcie_eff_gbps as f64) * 1_000.0)) as f32;
            decision.est_cpu_us = if decision.cpu_count == 0 {
                0.0
            } else {
                self.cpu_wake_us + (decision.cpu_count as f32) * ram_us_per_exp
            };
            let est_pcie_us = if decision.pcie_dma_count == 0 {
                0.0
            } else {
                self.pcie_launch_us + (decision.pcie_dma_count as f32) * pcie_us_per_exp
            };
            let hot_us = sanitize_finite(gpu_hot_overlap_us, 0.0).max(0.0);
            decision.est_gpu_side_us = hot_us.max(est_pcie_us);
            decision.est_makespan_us = decision.est_cpu_us.max(decision.est_gpu_side_us);
        }
        decision
    }
}

/// Probes live host DRAM streaming bandwidth (`GB/s`) dynamically once per process via a short
/// sequential read/copy sweep over a 16 MiB scratch buffer (zero hardcoded DDR4/DDR5 assumptions).
pub fn probe_ddr5_bandwidth_gbps() -> f32 {
    static PROBED_GBPS: OnceLock<f32> = OnceLock::new();
    *PROBED_GBPS.get_or_init(|| {
        const PROBE_BYTES: usize = 16 * 1024 * 1024;
        const PASSES: usize = 3;
        let words = PROBE_BYTES / std::mem::size_of::<u64>();
        let mut src = vec![0x5A5A_A5A5_1234_5678u64; words];
        let mut dst = vec![0u64; words];
        // Pre-fault both buffers so page faults do not skew the bandwidth probe.
        for i in (0..words).step_by(512) {
            src[i] = i as u64;
            dst[i] = 0;
        }
        let mut best_gbps = DEFAULT_FALLBACK_RAM_GEMV_GBPS;
        let mut sink = 0u64;
        for _ in 0..PASSES {
            let t0 = Instant::now();
            dst.copy_from_slice(&src);
            sink ^= dst[words - 1];
            let dt = t0.elapsed().as_secs_f64();
            if dt > 1e-6 {
                // `copy_from_slice` performs 1 read stream + 1 write stream = 2 * PROBE_BYTES.
                let gbps = ((2 * PROBE_BYTES) as f64 / dt / 1e9) as f32;
                if gbps.is_finite() && gbps > best_gbps {
                    best_gbps = gbps;
                }
            }
        }
        std::hint::black_box(sink);
        best_gbps.clamp(4.0, MAX_BW_GBPS)
    })
}

/// Measured per-window host DDR5 traffic split across the 3 concurrent memory consumers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Ddr5TrafficSample {
    /// NVMe `IoRing` DirectIO DMA writes landing in DDR5 (`GB/s`).
    pub b_ioring_write_gbps: f32,
    /// PCIe H2D DMA reads out of DDR5 (including `Ddr5GpuPromoteDma` promotions, `GB/s`).
    pub b_h2d_read_gbps: f32,
    /// Host CPU `Ddr5CpuDirect` AVX-512/AVX2 GEMV reads from DDR5 (`GB/s`).
    pub b_cpu_gemv_read_gbps: f32,
}

impl Ddr5TrafficSample {
    /// Converts exact byte counts transferred during `window_us` microseconds into SI `GB/s`.
    #[inline]
    pub fn from_bytes_and_us(
        ioring_write_bytes: u64,
        h2d_read_bytes: u64,
        cpu_gemv_read_bytes: u64,
        window_us: f32,
    ) -> Self {
        let w = sanitize_finite(window_us, 0.0);
        if w <= 1e-3 {
            return Self::default();
        }
        let denom = (w as f64) * 1_000.0;
        Self {
            b_ioring_write_gbps: ((ioring_write_bytes as f64) / denom) as f32,
            b_h2d_read_gbps: ((h2d_read_bytes as f64) / denom) as f32,
            b_cpu_gemv_read_gbps: ((cpu_gemv_read_bytes as f64) / denom) as f32,
        }
    }

    #[inline]
    pub fn total_gbps(&self) -> f32 {
        sanitize_finite(self.b_ioring_write_gbps, 0.0).max(0.0)
            + sanitize_finite(self.b_h2d_read_gbps, 0.0).max(0.0)
            + sanitize_finite(self.b_cpu_gemv_read_gbps, 0.0).max(0.0)
    }
}

/// Output decision from [`Ddr5ContentionGovernor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ddr5GovernorDecision {
    /// Aggregate DDR5 cap (`headroom_fraction * B_ddr5_measured`, default `0.85 * B_ddr5_measured`).
    pub budget_gbps: f32,
    /// Current EWMA aggregate demand `B_ioring_write + B_h2d_read + B_cpu_gemv_read`.
    pub total_demand_gbps: f32,
    /// Fraction of `B_ddr5_measured` currently demanded (`total_demand_gbps / B_ddr5_measured`).
    pub utilization: f32,
    /// `true` iff `Ddr5GpuPromoteDma` promotions have positive remaining DDR5 headroom.
    pub allow_gpu_promote_dma: bool,
    /// Remaining DDR5 bandwidth (`GB/s`) available to `Ddr5GpuPromoteDma` after protecting
    /// `IoRing` writes and `Ddr5CpuDirect` reads.
    pub max_gpu_promote_gbps: f32,
    /// Throttle multiplier in `[0.0, 1.0]` applied ONLY to `Ddr5GpuPromoteDma` promotions
    /// (`1.0` = unthrottled, `0.0` = fully paused so `IoRing` and `Ddr5CpuDirect` stay unstarved).
    pub promote_throttle_scale: f32,
    /// Protected `IoRing` write bandwidth (`GB/s`, never starved by promotions).
    pub ioring_protected_gbps: f32,
    /// Protected `Ddr5CpuDirect` GEMV read bandwidth (`GB/s`, never starved by promotions).
    pub cpu_direct_protected_gbps: f32,
}

/// Dynamic host DDR5 contention governor enforcing:
///
/// ```text
///     B_ioring_write + B_h2d_read + B_cpu_gemv_read <= 0.85 * B_ddr5_measured
/// ```
///
/// Throttles `Ddr5GpuPromoteDma` promotions FIRST whenever aggregate demand approaches or exceeds
/// the 85% host memory bandwidth ceiling so `IoRing` DirectIO writes and `Ddr5CpuDirect` host GEMV
/// reads remain completely unstarved.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ddr5ContentionGovernor {
    b_ddr5_measured_gbps: f32,
    headroom_fraction: f32,
    ema_alpha: f32,
    ema_ioring_write_gbps: f32,
    ema_h2d_read_gbps: f32,
    ema_cpu_gemv_read_gbps: f32,
    throttle_events: u64,
    observations: u64,
}

impl Default for Ddr5ContentionGovernor {
    fn default() -> Self {
        Self::new_probed()
    }
}

impl Ddr5ContentionGovernor {
    /// Creates a governor calibrated from a live dynamic probe of host DRAM bandwidth (`0.85` cap).
    pub fn new_probed() -> Self {
        Self::from_measured_ddr5(probe_ddr5_bandwidth_gbps())
    }

    /// Creates a governor from an externally measured host DRAM bandwidth (`GB/s`) at `0.85` cap.
    pub fn from_measured_ddr5(b_ddr5_measured_gbps: f32) -> Self {
        Self::with_headroom(b_ddr5_measured_gbps, DEFAULT_DDR5_HEADROOM_FRACTION)
    }

    /// Creates a governor with an explicit headroom cap in `[0.50, 0.98]`.
    pub fn with_headroom(b_ddr5_measured_gbps: f32, headroom_fraction: f32) -> Self {
        let bw = sanitize_finite(b_ddr5_measured_gbps, DEFAULT_FALLBACK_RAM_GEMV_GBPS)
            .clamp(MIN_BW_GBPS, MAX_BW_GBPS);
        let frac = sanitize_finite(headroom_fraction, DEFAULT_DDR5_HEADROOM_FRACTION).clamp(0.50, 0.98);
        Self {
            b_ddr5_measured_gbps: bw,
            headroom_fraction: frac,
            ema_alpha: 0.25,
            ema_ioring_write_gbps: 0.0,
            ema_h2d_read_gbps: 0.0,
            ema_cpu_gemv_read_gbps: 0.0,
            throttle_events: 0,
            observations: 0,
        }
    }

    #[inline]
    pub fn b_ddr5_measured_gbps(&self) -> f32 {
        self.b_ddr5_measured_gbps
    }

    #[inline]
    pub fn headroom_fraction(&self) -> f32 {
        self.headroom_fraction
    }

    #[inline]
    pub fn budget_gbps(&self) -> f32 {
        self.b_ddr5_measured_gbps * self.headroom_fraction
    }

    #[inline]
    pub fn throttle_events(&self) -> u64 {
        self.throttle_events
    }

    #[inline]
    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// Updates `B_ddr5_measured` if live telemetry proves higher sustained host DRAM throughput.
    pub fn update_measured_ddr5_gbps(&mut self, measured_gbps: f32) {
        if measured_gbps.is_finite() && measured_gbps >= MIN_BW_GBPS {
            self.b_ddr5_measured_gbps = measured_gbps.clamp(MIN_BW_GBPS, MAX_BW_GBPS);
        }
    }

    /// Feeds one traffic window into the governor and returns the updated throttling decision.
    pub fn observe(&mut self, sample: Ddr5TrafficSample) -> Ddr5GovernorDecision {
        let io_w = sanitize_finite(sample.b_ioring_write_gbps, 0.0).clamp(0.0, MAX_BW_GBPS);
        let h2d_r = sanitize_finite(sample.b_h2d_read_gbps, 0.0).clamp(0.0, MAX_BW_GBPS);
        let cpu_r = sanitize_finite(sample.b_cpu_gemv_read_gbps, 0.0).clamp(0.0, MAX_BW_GBPS);

        if self.observations == 0 {
            self.ema_ioring_write_gbps = io_w;
            self.ema_h2d_read_gbps = h2d_r;
            self.ema_cpu_gemv_read_gbps = cpu_r;
        } else {
            let a = self.ema_alpha;
            self.ema_ioring_write_gbps = a * io_w + (1.0 - a) * self.ema_ioring_write_gbps;
            self.ema_h2d_read_gbps = a * h2d_r + (1.0 - a) * self.ema_h2d_read_gbps;
            self.ema_cpu_gemv_read_gbps = a * cpu_r + (1.0 - a) * self.ema_cpu_gemv_read_gbps;
        }
        self.observations = self.observations.saturating_add(1);

        let decision = self.evaluate();
        if decision.promote_throttle_scale < 0.999 {
            self.throttle_events = self.throttle_events.saturating_add(1);
        }
        decision
    }

    /// Evaluates the current `0.85 * B_ddr5_measured` budget without mutating EWMA state.
    pub fn evaluate(&self) -> Ddr5GovernorDecision {
        let budget = self.budget_gbps();
        let ioring_protected = self.ema_ioring_write_gbps;
        let cpu_protected = self.ema_cpu_gemv_read_gbps;
        let protected = ioring_protected + cpu_protected;
        let h2d = self.ema_h2d_read_gbps;
        let total = protected + h2d;
        let max_promote = (budget - protected).max(0.0);

        let promote_throttle_scale = if total <= budget {
            1.0
        } else if h2d > 1e-3 {
            (max_promote / h2d).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let allow_gpu_promote_dma = max_promote > 0.25 && promote_throttle_scale > 0.05;

        Ddr5GovernorDecision {
            budget_gbps: budget,
            total_demand_gbps: total,
            utilization: (total / self.b_ddr5_measured_gbps.max(1e-3)).max(0.0),
            allow_gpu_promote_dma,
            max_gpu_promote_gbps: max_promote,
            promote_throttle_scale,
            ioring_protected_gbps: ioring_protected,
            cpu_direct_protected_gbps: cpu_protected,
        }
    }

    /// Scales a requested `Ddr5GpuPromoteDma` expert count by the current throttle factor.
    #[inline]
    pub fn throttle_gpu_promote_count(&self, requested_promotions: usize) -> usize {
        if requested_promotions == 0 {
            return 0;
        }
        let dec = self.evaluate();
        if !dec.allow_gpu_promote_dma {
            return 0;
        }
        if dec.promote_throttle_scale >= 0.999 {
            return requested_promotions;
        }
        ((requested_promotions as f32) * dec.promote_throttle_scale)
            .floor()
            .max(0.0) as usize
    }

    /// Caps `Ddr5GpuPromoteDma` bytes for a `window_us` interval so aggregate DDR5 stays `<= 0.85 * B_ddr5_measured`.
    #[inline]
    pub fn throttle_gpu_promote_bytes(&self, requested_bytes: u64, window_us: f32) -> u64 {
        if requested_bytes == 0 {
            return 0;
        }
        let dec = self.evaluate();
        if !dec.allow_gpu_promote_dma {
            return 0;
        }
        let w = sanitize_finite(window_us, 0.0);
        if w <= 0.0 {
            return ((requested_bytes as f64) * (dec.promote_throttle_scale as f64))
                .floor()
                .max(0.0) as u64;
        }
        let max_bytes = ((dec.max_gpu_promote_gbps as f64) * (w as f64) * 1_000.0).floor() as u64;
        requested_bytes.min(max_bytes)
    }

    /// Returns `true` iff `partition` should be throttled under current DDR5 pressure.
    /// Only `Ddr5GpuPromoteDma` is throttled; `IoRing` and `Ddr5CpuDirect` stay unstarved.
    #[inline]
    pub fn should_throttle_gpu_promote(&self) -> bool {
        self.evaluate().promote_throttle_scale < 0.999
    }
}

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn test_from_measured_bandwidth_across_hardware_profiles() {
        // 1. CPU-only host (usable_vram == 0) -> c* pinned to 1.0
        let cpu_only = OnlineSplitController::from_measured_bandwidth(42.0, 0.0, 0, 32 * GIB);
        assert_eq!(cpu_only.c_star(), 1.0);
        assert_eq!(cpu_only.partition_cold_count(8), (8, 0));

        // 2. GPU-only host (ram_avail == 0) -> c* pinned to 0.0
        let gpu_only = OnlineSplitController::from_measured_bandwidth(50.0, 48.0, 30 * GIB, 0);
        assert_eq!(gpu_only.c_star(), 0.0);
        assert_eq!(gpu_only.partition_cold_count(8), (0, 8));

        // 3. Fast DDR5 (80 GB/s) + PCIe Gen4 (20 GB/s) -> c* = 0.80
        let gen4 = OnlineSplitController::from_measured_bandwidth(80.0, 20.0, 8 * GIB, 48 * GIB);
        assert!((gen4.c_star() - 0.80).abs() < 1e-4);

        // 4. Slower DDR4 (25 GB/s) + PCIe Gen5 (50 GB/s) -> c* = 0.3333
        let ddr4 = OnlineSplitController::from_measured_bandwidth(25.0, 50.0, 14 * GIB, 16 * GIB);
        assert!((ddr4.c_star() - (25.0 / 75.0)).abs() < 1e-4);
    }

    #[test]
    fn test_online_split_controller_converges_to_equal_times() {
        let mut ctrl = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * GIB, 24 * GIB);
        assert!((ctrl.c_star() - (53.0 / 98.0)).abs() < 1e-4);

        // Simulate CPU faster (2x BW) than PCIe+GPU -> c* should increase toward ~0.67
        let true_cpu_rate = 60.0f32;
        let true_pcie_rate = 30.0f32;
        for _ in 0..80 {
            let c = ctrl.c_star();
            let t_cpu = c / true_cpu_rate;
            let t_gpu = (1.0 - c) / true_pcie_rate;
            ctrl.observe_step(t_cpu, t_gpu);
        }
        let optimal = true_cpu_rate / (true_cpu_rate + true_pcie_rate); // 0.6667
        assert!(
            (ctrl.c_star() - optimal).abs() < 0.02,
            "expected c* near {optimal:.4}, got {:.4}",
            ctrl.c_star()
        );

        let (cpu_r, gpu_r) = ctrl.partition_dense_rows(2048);
        assert_eq!(cpu_r + gpu_r, 2048);
        assert_eq!(cpu_r % 32, 0);
    }

    #[test]
    fn test_ram_pcie_split_closed_loop_microsecond_bandwidth_and_stall_elimination() {
        let mut ctrl = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * GIB, 24 * GIB);
        // True system: Zen 5 IQ3_S GEMV = 56 GB/s, RTX 5080 PCIe Gen 5 effective = 38 GB/s
        // -> exact physical optimum c* = 56 / (56 + 38) = 0.5957
        let true_b_ram = 56.0f32;
        let true_b_pcie = 38.0f32;
        let total_cold_bytes = 8 * 1_536_000u64; // 8 cold experts @ ~1.5 MB each

        for _ in 0..40 {
            let c = ctrl.c_star();
            let cpu_bytes = ((total_cold_bytes as f64) * (c as f64)).round() as u64;
            let pcie_bytes = total_cold_bytes - cpu_bytes;
            let cpu_us = (cpu_bytes as f64 / (true_b_ram as f64 * 1_000.0)) as f32;
            let pcie_us = (pcie_bytes as f64 / (true_b_pcie as f64 * 1_000.0)) as f32;
            let sample = StepSplitTelemetry::from_bytes_and_us(
                cpu_bytes, cpu_us, pcie_bytes, pcie_us, 0.0,
            );
            ctrl.observe_telemetry(&sample);
        }

        let expected = true_b_ram / (true_b_ram + true_b_pcie);
        let snap = ctrl.snapshot();
        assert!(
            (snap.b_ram_gemv_gbps - true_b_ram).abs() < 0.5,
            "expected B_ram ~{true_b_ram}, got {:.2}",
            snap.b_ram_gemv_gbps
        );
        assert!(
            (snap.b_pcie_eff_gbps - true_b_pcie).abs() < 0.5,
            "expected B_pcie ~{true_b_pcie}, got {:.2}",
            snap.b_pcie_eff_gbps
        );
        assert!(
            (snap.c_star_bandwidth - expected).abs() < 0.01,
            "expected c*_bw ~{expected:.4}, got {:.4}",
            snap.c_star_bandwidth
        );
        assert!(
            (snap.c_star - expected).abs() < 0.025,
            "expected converged c* ~{expected:.4}, got {:.4}",
            snap.c_star
        );
        assert!(
            snap.ema_gpu_wait_us < 5.0 && snap.ema_cpu_wait_us < 5.0,
            "expected near-zero critical-path waits, got gpu_wait={:.2}us cpu_wait={:.2}us",
            snap.ema_gpu_wait_us,
            snap.ema_cpu_wait_us
        );
    }

    #[test]
    fn test_ram_pcie_split_one_sided_steps_and_outlier_spike_rejection() {
        let mut ctrl = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * GIB, 24 * GIB);
        // Warm up with balanced 54 / 46 GB/s steps
        for _ in 0..10 {
            let s = StepSplitTelemetry::from_bytes_and_us(
                3_000_000,
                3_000.0 / 54.0,
                3_000_000,
                3_000.0 / 46.0,
                0.0,
            );
            ctrl.observe_telemetry(&s);
        }
        let pre_spike_c = ctrl.c_star();
        let pre_spike_pcie_bw = ctrl.b_pcie_eff_gbps();

        // 1. One-sided step (1 cold expert on CPU, 0 on PCIe) must NOT corrupt PCIe bandwidth!
        ctrl.observe_telemetry(&StepSplitTelemetry {
            cpu_exec_us: 1_500.0 / 54.0,
            pcie_gpu_exec_us: 0.0,
            gpu_wait_us: 0.0,
            cpu_wait_us: 0.0,
            cpu_bytes: 1_500_000,
            pcie_bytes: 0,
            cpu_experts: 1,
            pcie_experts: 0,
            gpu_hot_us: 0.0,
        });
        assert!(
            (ctrl.b_pcie_eff_gbps() - pre_spike_pcie_bw).abs() < 1e-5,
            "one-sided CPU step corrupted PCIe BW!"
        );

        // 2. Single 15.6 ms Windows DPC preemption spike on CPU must be Winsorized & slew-bounded!
        ctrl.observe_telemetry(&StepSplitTelemetry::from_bytes_and_us(
            3_000_000,
            15_600.0, // 15.6 ms OS preemption stall!
            3_000_000,
            3_000.0 / 46.0,
            0.0,
        ));
        let post_spike_c = ctrl.c_star();
        assert!(
            (pre_spike_c - post_spike_c).abs() <= 0.061,
            "single spike caused unbounded c* jump: {pre_spike_c:.4} -> {post_spike_c:.4}"
        );
        assert!(ctrl.snapshot().outliers_clamped >= 1);

        // 3. NaN/Inf telemetry must be safely ignored without tainting state
        ctrl.observe_step(f32::NAN, 1.0);
        ctrl.observe_us(f32::INFINITY, 50.0, f32::NAN, 0.0);
        assert!(ctrl.c_star().is_finite());
        assert!((0.0..=0.85).contains(&ctrl.c_star()));
    }

    #[test]
    fn test_ram_pcie_split_gpu_hot_overlap_headroom_and_makespan_partitioner() {
        let mut ctrl = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * GIB, 24 * GIB);
        // With 100 us of GPU hot-expert compute overlapping CPU, 2 cold experts @ 1.5 MiB (~28.3 us each
        // on 53 GB/s Zen 5) finish in 56.85 us < 100 us -> 100% hidden on CPU with ZERO PCIe traffic!
        let d2 = ctrl.partition_cold_makespan(2, 1_500_000, 100.0);
        assert_eq!(d2.cpu_count, 2);
        assert_eq!(d2.pcie_dma_count, 0);
        assert!((d2.est_makespan_us - 100.0).abs() < 1e-3);

        // With 0 us GPU hot overlap and 1 cold expert, Zen 5 (0.25 us wake + 28.3 us) beats
        // PCIe Gen 5 (6.0 us WDDM launch + 33.3 us) -> routes to CPU!
        let d1 = ctrl.partition_cold_makespan(1, 1_500_000, 0.0);
        assert_eq!(d1.cpu_count, 1);
        assert_eq!(d1.pcie_dma_count, 0);
        assert!(d1.est_cpu_us < 30.0);

        // With 0 us GPU hot overlap and 6 cold experts, splits 3/3 or 4/2 minimizing makespan!
        let d6 = ctrl.partition_cold_makespan(6, 1_500_000, 0.0);
        assert_eq!(d6.cpu_count + d6.pcie_dma_count, 6);
        assert!(d6.cpu_count >= 3 && d6.pcie_dma_count >= 2);
        let all_cpu = 0.25 + 6.0 * (1_500.0 / 53.0);
        assert!(
            d6.est_makespan_us < all_cpu * 0.65,
            "hybrid split makespan {:.1}us should strongly beat all-CPU {:.1}us",
            d6.est_makespan_us,
            all_cpu
        );

        // Closed-loop wait feedback adapts upward when CPU consistently waits on GPU hot overlap
        let c0 = ctrl.c_star();
        for _ in 0..25 {
            ctrl.observe_us(60.0, 120.0, 0.0, 60.0);
        }
        assert!(
            ctrl.c_star() > c0 + 0.05,
            "expected c* to rise from {c0:.3} when CPU waits on GPU, got {:.3}",
            ctrl.c_star()
        );

        // Heterogeneous byte-weighted split (e.g. mixed IQ3_S + Q6_K slabs)
        let sizes = [1_000_000usize, 1_000_000, 2_000_000, 2_000_000];
        let (cpu_n, pcie_n) = ctrl.partition_cold_by_bytes(&sizes);
        assert_eq!(cpu_n + pcie_n, 4);
        assert!(cpu_n >= 2);
    }

    #[test]
    fn test_ram_pcie_split_regime_shift_tracking_and_reset() {
        // Verify Serialize + Deserialize bounds remain satisfied on OnlineSplitController
        fn assert_serde<T: Serialize + for<'de> Deserialize<'de>>() {}
        assert_serde::<OnlineSplitController>();
        assert_serde::<SplitControllerConfig>();

        let mut ctrl = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * GIB, 24 * GIB);
        let total_cold_bytes = 8 * 1_536_000u64;

        // Regime 1: Zen 5 55 GB/s vs PCIe Gen5 45 GB/s -> c* ~ 0.55
        for _ in 0..25 {
            let c = ctrl.c_star();
            let cpu_b = ((total_cold_bytes as f64) * (c as f64)).round() as u64;
            let pcie_b = total_cold_bytes - cpu_b;
            let sample = StepSplitTelemetry::from_bytes_and_us(
                cpu_b,
                (cpu_b as f64 / 55_000.0) as f32,
                pcie_b,
                (pcie_b as f64 / 45_000.0) as f32,
                0.0,
            );
            ctrl.observe_telemetry(&sample);
        }
        assert!((ctrl.c_star() - 0.55).abs() < 0.03);

        // Regime 2: Sudden permanent 4.5x PCIe congestion (45 -> 10 GB/s) — Winsorized clamping
        // must NOT freeze; controller must smoothly adapt upward to max_cpu_fraction (~0.846)!
        for _ in 0..60 {
            let c = ctrl.c_star();
            let cpu_b = ((total_cold_bytes as f64) * (c as f64)).round() as u64;
            let pcie_b = total_cold_bytes - cpu_b;
            let sample = StepSplitTelemetry::from_bytes_and_us(
                cpu_b,
                (cpu_b as f64 / 55_000.0) as f32,
                pcie_b,
                (pcie_b as f64 / 10_000.0) as f32,
                0.0,
            );
            ctrl.observe_telemetry(&sample);
        }
        let target_r2 = (55.0f32 / (55.0 + 10.0)).min(0.85);
        assert!(
            (ctrl.c_star() - target_r2).abs() < 0.03,
            "expected regime-2 c* near {target_r2:.4}, got {:.4}",
            ctrl.c_star()
        );

        ctrl.reset_telemetry();
        assert_eq!(ctrl.observations(), 0);
        assert_eq!(ctrl.ema_gpu_wait_us(), 0.0);
        assert_eq!(ctrl.ema_cpu_wait_us(), 0.0);
    }

    #[test]
    fn test_ddr5_contention_governor_throttles_gpu_promote_first() {
        let probed = probe_ddr5_bandwidth_gbps();
        assert!(probed.is_finite() && (4.0..=2000.0).contains(&probed));

        // 100 GB/s measured DDR5 -> 85 GB/s aggregate cap
        let mut gov = Ddr5ContentionGovernor::from_measured_ddr5(100.0);
        assert!((gov.budget_gbps() - 85.0).abs() < 1e-4);

        // Uncontended: 14 GB/s IoRing + 20 GB/s H2D + 30 GB/s CPU GEMV = 64 GB/s <= 85 GB/s
        let d_ok = gov.observe(Ddr5TrafficSample {
            b_ioring_write_gbps: 14.0,
            b_h2d_read_gbps: 20.0,
            b_cpu_gemv_read_gbps: 30.0,
        });
        assert!(d_ok.allow_gpu_promote_dma);
        assert!((d_ok.promote_throttle_scale - 1.0).abs() < 1e-5);
        assert_eq!(gov.throttle_gpu_promote_count(4), 4);

        // Contended: 14 GB/s IoRing + 55 GB/s CPU GEMV = 69 GB/s protected -> only 16 GB/s left for H2D!
        // With 32 GB/s H2D demand, total = 101 GB/s > 85 GB/s -> throttle H2D by ~0.50!
        let mut gov2 = Ddr5ContentionGovernor::from_measured_ddr5(100.0);
        let d_mid = gov2.observe(Ddr5TrafficSample {
            b_ioring_write_gbps: 14.0,
            b_h2d_read_gbps: 32.0,
            b_cpu_gemv_read_gbps: 55.0,
        });
        assert!(d_mid.allow_gpu_promote_dma);
        assert!((d_mid.max_gpu_promote_gbps - 16.0).abs() < 1e-3);
        assert!((d_mid.promote_throttle_scale - 0.5).abs() < 1e-3);
        assert!((d_mid.ioring_protected_gbps - 14.0).abs() < 1e-3);
        assert!((d_mid.cpu_direct_protected_gbps - 55.0).abs() < 1e-3);
        assert_eq!(gov2.throttle_gpu_promote_count(4), 2);
        assert!(gov2.throttle_events() >= 1);

        // Saturated by IoRing (15) + CPU GEMV (72) = 87 GB/s >= 85 GB/s -> pause Ddr5GpuPromoteDma completely!
        let mut gov3 = Ddr5ContentionGovernor::from_measured_ddr5(100.0);
        let d_full = gov3.observe(Ddr5TrafficSample {
            b_ioring_write_gbps: 15.0,
            b_h2d_read_gbps: 25.0,
            b_cpu_gemv_read_gbps: 72.0,
        });
        assert!(!d_full.allow_gpu_promote_dma);
        assert_eq!(d_full.promote_throttle_scale, 0.0);
        assert_eq!(gov3.throttle_gpu_promote_count(6), 0);

        // Integration with OnlineSplitController shifts throttled PCIe promotions to Ddr5CpuDirect
        let split = OnlineSplitController::from_measured_bandwidth(53.0, 45.0, 14 * GIB, 24 * GIB);
        let d_unthrottled = split.partition_cold_makespan(6, 1_500_000, 0.0);
        assert!(d_unthrottled.pcie_dma_count >= 2);
        let d_throttled = split.partition_cold_with_ddr5_governor(6, 1_500_000, 0.0, &gov3);
        assert_eq!(d_throttled.pcie_dma_count, 0);
        assert_eq!(d_throttled.cpu_count, 6);
    }
}
