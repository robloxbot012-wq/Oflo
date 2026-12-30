//! Online `c*` Dual-Channel DDR5 AVX-512 vs PCIe Gen5 DMA Split Controller.
//!
//! Calibrated from hardware bandwidth envelope (`c* = BW_RAM / (BW_RAM + BW_PCIE) ≈ 0.54`
//! on Ryzen 7 9800X3D + RTX 5080 PCIe Gen 5) and adapted online via exponential moving
//! average so `t_cpu_ms ≈ t_pcie_gpu_ms`, saturating DDR5 and PCIe simultaneously without
//! either side idling.

use oflo_tensor::OFLO_TILE128_ROWS;
use serde::{Deserialize, Serialize};

/// Online adaptive split controller balancing host DDR5 Zen 5 AVX-512 compute against
/// PCIe Gen 5 H2D DMA + GPU compute.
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
}

impl OnlineSplitController {
    /// Hardware-calibrated initial default for AMD Ryzen 7 9800X3D (`~53 GB/s` DDR5) +
    /// NVIDIA RTX 5080 PCIe Gen 5 (`~45 GB/s` effective H2D) -> `c* = 0.54`.
    pub fn new_rtx5080_zen5() -> Self {
        Self::new(0.54, 0.0, 0.85, 0.20, 0.15)
    }

    pub fn new(
        initial_c_star: f32,
        min_cpu_fraction: f32,
        max_cpu_fraction: f32,
        ema_alpha: f32,
        gain: f32,
    ) -> Self {
        let min_f = min_cpu_fraction.clamp(0.0, 1.0);
        let max_f = max_cpu_fraction.clamp(min_f, 1.0);
        Self {
            c_star: initial_c_star.clamp(min_f, max_f),
            min_cpu_fraction: min_f,
            max_cpu_fraction: max_f,
            ema_alpha: ema_alpha.clamp(0.01, 1.0),
            gain: gain.clamp(0.01, 0.5),
            ema_cpu_ms: 0.0,
            ema_pcie_gpu_ms: 0.0,
            observations: 0,
        }
    }

    #[inline]
    pub fn c_star(&self) -> f32 {
        self.c_star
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
    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// Updates online `c*` from observed CPU and PCIe+GPU step durations (milliseconds).
    /// - If `t_cpu > t_pcie_gpu`, CPU is the bottleneck -> decrease `c*`.
    /// - If `t_pcie_gpu > t_cpu`, PCIe+GPU is the bottleneck -> increase `c*`.
    pub fn observe_step(&mut self, t_cpu_ms: f32, t_pcie_gpu_ms: f32) -> f32 {
        let t_cpu = t_cpu_ms.max(1e-6);
        let t_gpu = t_pcie_gpu_ms.max(1e-6);
        if self.observations == 0 {
            self.ema_cpu_ms = t_cpu;
            self.ema_pcie_gpu_ms = t_gpu;
        } else {
            let a = self.ema_alpha;
            self.ema_cpu_ms = a * t_cpu + (1.0 - a) * self.ema_cpu_ms;
            self.ema_pcie_gpu_ms = a * t_gpu + (1.0 - a) * self.ema_pcie_gpu_ms;
        }
        self.observations += 1;

        let denom = (self.ema_cpu_ms + self.ema_pcie_gpu_ms).max(1e-6);
        let imbalance = (self.ema_pcie_gpu_ms - self.ema_cpu_ms) / denom;
        self.c_star = (self.c_star + self.gain * imbalance)
            .clamp(self.min_cpu_fraction, self.max_cpu_fraction);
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_online_split_controller_converges_to_equal_times() {
        let mut ctrl = OnlineSplitController::new_rtx5080_zen5();
        assert!((ctrl.c_star() - 0.54).abs() < 1e-6);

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
}
