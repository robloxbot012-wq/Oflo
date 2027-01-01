//! Hardware envelope, Server-PC-first coordinator selection, drive ranking, and reference presets.
//!
//! Models Standalone inference strictly as the `N = 1` case of [`ClusterTopology`] so Standalone,
//! LAN Server/Client, and multi-PC Cluster share one canonical VRAM/RAM/storage envelope.

use crate::cluster::models::{
    ClusterMachineRole, ClusterNodeCapability, ClusterTransportMode, DraftModelDescriptor,
    DriveSelectionResult, FastestDrivePolicy, GpuDeviceSpec, LinkClass, NodeHardwareProfile,
    StorageBusType, StorageDriveProfile, WireLinkClass, WorkerPhase,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

const GIB_BYTES: u64 = 1024 * 1024 * 1024;
const TIB_BYTES: u64 = 1024 * GIB_BYTES;

/// Storage tier classification used for offline Roofline modeling and NVMe bandwidth fallbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum NvmeGen {
    Gen5,
    #[default]
    Gen4,
    Gen3,
    Sata,
    Hdd,
}

impl NvmeGen {
    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "gen5" | "pcie5" | "5" | "nvme5" | "9100" => Self::Gen5,
            "gen4" | "pcie4" | "4" | "nvme4" => Self::Gen4,
            "gen3" | "pcie3" | "3" | "nvme3" => Self::Gen3,
            "sata" | "ssd" | "satassd" => Self::Sata,
            "hdd" | "spin" | "disk" => Self::Hdd,
            _ => Self::Gen4,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gen5 => "gen5",
            Self::Gen4 => "gen4",
            Self::Gen3 => "gen3",
            Self::Sata => "sata",
            Self::Hdd => "hdd",
        }
    }

    /// Reference sequential read throughput (MB/s).
    pub fn seq_read_mbps(self) -> f64 {
        match self {
            Self::Gen5 => 14_750.0,
            Self::Gen4 => 7_000.0,
            Self::Gen3 => 3_500.0,
            Self::Sata => 550.0,
            Self::Hdd => 180.0,
        }
    }

    /// Effective DirectIO random-expert decode throughput (GB/s).
    pub fn effective_dio_gbps(self) -> f64 {
        match self {
            Self::Gen5 => 12.6,
            Self::Gen4 => 5.6,
            Self::Gen3 => 2.8,
            Self::Sata => 0.45,
            Self::Hdd => 0.12,
        }
    }

    /// Effective sequential 1-sweep prefill throughput (GB/s).
    pub fn seq_prefill_gbps(self) -> f64 {
        match self {
            Self::Gen5 => 13.5,
            Self::Gen4 => 6.2,
            Self::Gen3 => 3.1,
            Self::Sata => 0.50,
            Self::Hdd => 0.15,
        }
    }

    pub fn rand4k_iops(self) -> f64 {
        match self {
            Self::Gen5 => 2_000_000.0,
            Self::Gen4 => 1_000_000.0,
            Self::Gen3 => 500_000.0,
            Self::Sata => 90_000.0,
            Self::Hdd => 250.0,
        }
    }

    pub fn bus_type(self) -> StorageBusType {
        match self {
            Self::Gen5 | Self::Gen4 | Self::Gen3 => StorageBusType::Nvme,
            Self::Sata => StorageBusType::SataSsd,
            Self::Hdd => StorageBusType::Hdd,
        }
    }

    pub fn from_drive(drive: &StorageDriveProfile) -> Self {
        match drive.bus_type {
            StorageBusType::Hdd => Self::Hdd,
            StorageBusType::SataSsd => Self::Sata,
            StorageBusType::Nvme | StorageBusType::Unknown => {
                if drive.seq_read_mbps >= 10_000.0 {
                    Self::Gen5
                } else if drive.seq_read_mbps >= 4_500.0 {
                    Self::Gen4
                } else if drive.seq_read_mbps >= 1_000.0 {
                    Self::Gen3
                } else if drive.seq_read_mbps >= 250.0 {
                    Self::Sata
                } else if drive.bus_type == StorageBusType::Nvme {
                    Self::Gen4
                } else {
                    Self::Hdd
                }
            }
        }
    }

    pub fn effective_dio_gbps_for_drive(drive: &StorageDriveProfile) -> f64 {
        let gen = Self::from_drive(drive);
        if drive.seq_read_mbps <= 0.0 {
            return gen.effective_dio_gbps();
        }
        let seq_gbps = drive.seq_read_mbps / 1000.0;
        let is_measured_dio = drive.provenance.eq_ignore_ascii_case("measured_dio_qd16")
            || drive.provenance.eq_ignore_ascii_case("measured_dio");
        if is_measured_dio {
            // QD=16 DirectIO micro-bench already reflects unbuffered NVMe transfer; retain 95% net factor.
            return (seq_gbps * 0.95).clamp(0.15, 28.0);
        }
        match gen {
            Self::Gen5 => (seq_gbps * (12.6 / 14.75)).clamp(8.0, 28.0),
            Self::Gen4 => (seq_gbps * 0.80).clamp(3.0, 9.5),
            Self::Gen3 => (seq_gbps * 0.80).clamp(1.2, 4.2),
            Self::Sata => (seq_gbps * 0.82).clamp(0.25, 0.60),
            Self::Hdd => (seq_gbps * 0.67).clamp(0.06, 0.25),
        }
    }

    pub fn seq_prefill_gbps_for_drive(drive: &StorageDriveProfile) -> f64 {
        let gen = Self::from_drive(drive);
        if drive.seq_read_mbps <= 0.0 {
            return gen.seq_prefill_gbps();
        }
        let seq_gbps = drive.seq_read_mbps / 1000.0;
        match gen {
            Self::Gen5 => (seq_gbps * (13.5 / 14.75)).clamp(9.0, 28.0),
            Self::Gen4 => (seq_gbps * 0.885).clamp(3.5, 10.5),
            Self::Gen3 => (seq_gbps * 0.885).clamp(1.5, 4.6),
            Self::Sata => (seq_gbps * 0.90).clamp(0.30, 0.65),
            Self::Hdd => (seq_gbps * 0.80).clamp(0.08, 0.30),
        }
    }

    pub fn to_drive_profile(self, drive_root: &str, free_bytes: u64) -> StorageDriveProfile {
        let label = match self {
            Self::Gen5 => "Samsung 9100 Pro Gen5",
            Self::Gen4 => "PCIe Gen4 NVMe",
            Self::Gen3 => "PCIe Gen3 NVMe",
            Self::Sata => "SATA SSD",
            Self::Hdd => "SATA HDD",
        };
        StorageDriveProfile {
            drive_root: drive_root.to_string(),
            volume_label: label.to_string(),
            bus_type: self.bus_type(),
            seq_read_mbps: self.seq_read_mbps(),
            rand4k_iops: self.rand4k_iops(),
            total_bytes: (2 * TIB_BYTES).max(free_bytes),
            free_bytes,
            is_selected_fastest: true,
            provenance: "datasheet".to_string(),
        }
    }
}

/// Canonical safe usable VRAM (MiB) after WDDM desktop/driver reserve and CUDA compute scratch.
///
/// - Headless server GPU (`is_headless_server == true`): 8% WDDM reserve + 768 MiB scratch
///   (24,576 MiB RTX PRO 4000 Blackwell -> 21,842 MiB = 21.33 GiB).
/// - Display workstation GPU (`is_headless_server == false`): 14% WDDM reserve + 768 MiB scratch
///   (16,303 MiB RTX 5080 -> 13,253 MiB = 12.94 GiB).
pub fn safe_usable_vram_mb(total_vram_mb: u64, is_headless_server: bool) -> u64 {
    if total_vram_mb == 0 {
        return 0;
    }
    let wddm_pct = if is_headless_server { 0.08 } else { 0.14 };
    let wddm_reserve = (total_vram_mb as f64 * wddm_pct).round() as u64;
    let cuda_scratch = if total_vram_mb >= 4096 {
        768
    } else {
        (total_vram_mb / 8).min(512)
    };
    total_vram_mb
        .saturating_sub(wddm_reserve)
        .saturating_sub(cuda_scratch)
}

/// Adaptive tight-pack usable VRAM (MiB) driven by persisted OOM backoff step (`0..=3`)
/// and optional empirical per-device reserve floor:
/// - `step == 0`: ~92–94% VRAM (`4.5% + 384 MiB` headless, `6.0% + 384 MiB` display workstation).
/// - `step == 1`: tight reserve + `1024 MiB`.
/// - `step == 2`: tight reserve + `2048 MiB`.
/// - `step >= 3`: exact conservative `safe_usable_vram_mb` floor.
pub fn calibrated_usable_vram_mb(
    total_vram_mb: u64,
    is_headless_server: bool,
    oom_backoff_step: u32,
    empirical_reserve_mb: Option<u64>,
) -> u64 {
    if total_vram_mb == 0 {
        return 0;
    }
    let conservative_usable = safe_usable_vram_mb(total_vram_mb, is_headless_server);
    let conservative_reserve = total_vram_mb.saturating_sub(conservative_usable);
    // Keep headless coordinator GPU at ~93.5% Dedicated VRAM (1.5 GiB clean WDDM margin; zero Shared Memory spill)
    // and display workstation RPC GPUs at ~91.6% Dedicated VRAM (live-verified 4 full layers on RTX 5080).
    let tight_pct = if is_headless_server { 0.08 } else { 0.06 };
    let tight_scratch = if total_vram_mb >= 4096 {
        if is_headless_server { 512 } else { 384 }
    } else {
        (total_vram_mb / 10).min(256)
    };
    let tight_reserve = ((total_vram_mb as f64) * tight_pct).round() as u64 + tight_scratch;
    let step_reserve = match oom_backoff_step {
        0 => tight_reserve,
        1 => tight_reserve.saturating_add(1024).min(conservative_reserve),
        2 => tight_reserve.saturating_add(2048).min(conservative_reserve),
        _ => conservative_reserve,
    };
    let final_reserve = step_reserve.max(empirical_reserve_mb.unwrap_or(0));
    total_vram_mb.saturating_sub(final_reserve)
}

/// Canonical safe usable host RAM (MiB) available to Strata expert tiers and Engram windows.
///
/// - Headless server (`is_headless_server == true`): reserves `max(3072 MiB, 18%)`
///   (32,768 MiB -> 26,870 MiB = 26.24 GiB).
/// - Display workstation (`is_headless_server == false`): reserves `max(4096 MiB, 21.5%)`
///   (32,768 MiB -> 25,723 MiB = 25.12 GiB).
pub fn safe_usable_ram_mb(total_ram_mb: u64, is_headless_server: bool) -> u64 {
    if total_ram_mb == 0 {
        return 0;
    }
    let os_reserve = if is_headless_server {
        ((total_ram_mb as f64) * 0.18).round().max(3072.0) as u64
    } else {
        ((total_ram_mb as f64) * 0.215).round().max(4096.0) as u64
    };
    total_ram_mb.saturating_sub(os_reserve)
}

/// Fallback GPU raw memory bandwidth catalog (GB/s) used when live micro-bench data is absent.
pub fn lookup_gpu_bandwidth_gbps(gpu_name: &str) -> f64 {
    let lower = gpu_name.to_ascii_lowercase();
    if lower.contains("5090") {
        1792.0
    } else if lower.contains("5080") {
        960.0
    } else if lower.contains("5070 ti")
        || lower.contains("pro 4000")
        || lower.contains("rtx 4000")
        || lower.contains("5070")
    {
        672.0
    } else if lower.contains("4090") {
        1008.0
    } else if lower.contains("4080") {
        717.0
    } else if lower.contains("4070 ti") || lower.contains("4070 super") || lower.contains("4070") {
        504.0
    } else if lower.contains("4060") {
        272.0
    } else if lower.contains("3090") {
        936.0
    } else if lower.contains("3080") {
        760.0
    } else if lower.contains("3070") || lower.contains("3060 ti") {
        448.0
    } else if lower.contains("3060") && lower.contains('8') {
        240.0
    } else if lower.contains("3060") {
        360.0
    } else if lower.contains("b300")
        || lower.contains("gb300")
        || lower.contains("b200")
        || lower.contains("gb200")
    {
        8000.0
    } else if lower.contains("gb10") || lower.contains("sm_121") || lower.contains("dgx spark") {
        273.0
    } else if lower.contains("pro 6000") {
        1792.0
    } else if lower.contains("h200") {
        4800.0
    } else if lower.contains("h100") {
        3350.0
    } else if lower.contains("a100") {
        2000.0
    } else if lower.contains("7900 xtx") {
        960.0
    } else if lower.contains("7900 xt") {
        800.0
    } else {
        400.0
    }
}

/// Estimates effective PCIe H2D transfer bandwidth (GB/s) from link generation and lane width.
pub fn estimate_pcie_eff_gbps(pcie_gen: u8, pcie_lanes: u8) -> f64 {
    let lanes = (pcie_lanes.max(1) as f64 / 16.0).clamp(0.0625, 1.0);
    let x16_gbps = match pcie_gen {
        5.. => 46.0,
        4 => 24.0,
        3 => 12.0,
        2 => 6.0,
        _ => 24.0,
    };
    (x16_gbps * lanes).clamp(4.0, 46.0)
}

/// Unified hardware + network capability descriptor for a single machine in an `N >= 1` topology.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TopologyNode {
    pub node_id: String,
    pub host_name: String,
    pub lan_ip: String,
    pub role: ClusterMachineRole,
    pub is_local: bool,
    pub is_online: bool,
    pub is_headless_server: bool,
    pub contribute_hardware: bool,
    pub link_class: WireLinkClass,
    /// One-way / half-RTT link latency in milliseconds (`0.375 ms` -> `0.75 ms` 2-way hop).
    pub rtt_ms: f64,
    pub goodput_mbps: f64,
    pub gpus: Vec<GpuDeviceSpec>,
    pub total_ram_mb: u64,
    pub free_ram_mb: u64,
    /// Shared host DDR5 peak memory bandwidth (GB/s), bounding parallel CPU+PCIe misses.
    pub ram_peak_gbps: f64,
    /// Effective CPU GEMV read bandwidth (GB/s).
    pub ram_gemv_gbps: f64,
    /// Effective PCIe H2D transfer bandwidth (GB/s).
    pub pcie_eff_gbps: f64,
    pub physical_cores: u32,
    pub logical_cores: u32,
    pub drives: Vec<StorageDriveProfile>,
    pub rpc_port: u16,
    pub engine_port: u16,
    pub router_port: u16,
    pub auth_token: String,
    pub available_drafts: Vec<DraftModelDescriptor>,
    pub worker_phase: WorkerPhase,
}

impl Default for TopologyNode {
    fn default() -> Self {
        Self {
            node_id: "local-node".to_string(),
            host_name: "LOCALHOST".to_string(),
            lan_ip: "127.0.0.1".to_string(),
            role: ClusterMachineRole::Server,
            is_local: true,
            is_online: true,
            is_headless_server: false,
            contribute_hardware: true,
            link_class: WireLinkClass::EthernetDirect,
            rtt_ms: 0.0,
            goodput_mbps: 100_000.0,
            gpus: Vec::new(),
            total_ram_mb: 32_768,
            free_ram_mb: 24_576,
            ram_peak_gbps: 76.0,
            ram_gemv_gbps: 50.0,
            pcie_eff_gbps: 46.0,
            physical_cores: 8,
            logical_cores: 16,
            drives: Vec::new(),
            rpc_port: 50052,
            engine_port: 11435,
            router_port: 11434,
            auth_token: String::new(),
            available_drafts: Vec::new(),
            worker_phase: WorkerPhase::Ready,
        }
    }
}

impl TopologyNode {
    pub fn primary_gpu(&self) -> Option<&GpuDeviceSpec> {
        self.gpus
            .iter()
            .max_by_key(|g| (g.vram_total_mb, g.mem_bw_gbps as u64))
    }

    pub fn total_vram_mb(&self) -> u64 {
        self.gpus
            .iter()
            .fold(0u64, |acc, g| acc.saturating_add(g.vram_total_mb))
    }

    pub fn usable_vram_mb(&self) -> u64 {
        self.calibrated_usable_vram_mb(0, None)
    }

    pub fn calibrated_usable_vram_mb(
        &self,
        oom_backoff_step: u32,
        empirical_reserve_mb: Option<u64>,
    ) -> u64 {
        self.gpus.iter().fold(0u64, |acc, g| {
            acc.saturating_add(calibrated_usable_vram_mb(
                g.vram_total_mb,
                self.is_headless_server,
                oom_backoff_step,
                empirical_reserve_mb,
            ))
        })
    }

    pub fn usable_ram_mb(&self) -> u64 {
        safe_usable_ram_mb(self.total_ram_mb, self.is_headless_server)
    }

    /// Effective GPU memory bandwidth (0.80x datasheet derating).
    pub fn gpu_eff_bw_gbps(&self) -> f64 {
        let raw = self
            .primary_gpu()
            .map(|g| {
                if g.mem_bw_gbps > 0.0 {
                    g.mem_bw_gbps
                } else {
                    lookup_gpu_bandwidth_gbps(&g.name)
                }
            })
            .unwrap_or(0.0);
        raw * 0.80
    }

    pub fn fastest_drive(&self) -> Option<StorageDriveProfile> {
        rank_drives_fastest_first(&self.drives).into_iter().next()
    }

    pub fn fastest_nvme_mbps(&self) -> f64 {
        self.fastest_drive()
            .map(|d| d.seq_read_mbps)
            .unwrap_or(0.0)
    }

    pub fn effective_nvme_dio_gbps(&self) -> f64 {
        self.fastest_drive()
            .map(|d| NvmeGen::effective_dio_gbps_for_drive(&d))
            .unwrap_or_else(|| NvmeGen::Gen4.effective_dio_gbps())
    }

    pub fn effective_nvme_prefill_gbps(&self) -> f64 {
        self.fastest_drive()
            .map(|d| NvmeGen::seq_prefill_gbps_for_drive(&d))
            .unwrap_or_else(|| NvmeGen::Gen4.seq_prefill_gbps())
    }

    pub fn rpc_endpoint(&self) -> Option<String> {
        let ip = self.lan_ip.trim();
        if ip.is_empty() || self.rpc_port == 0 {
            None
        } else {
            Some(format!("{ip}:{}", self.rpc_port))
        }
    }

    pub fn is_eligible_for_cluster_pool(&self) -> bool {
        self.is_online
            && (self.role.is_server() || self.contribute_hardware)
            && !matches!(self.worker_phase, WorkerPhase::Draining | WorkerPhase::Error)
    }

    pub fn with_nvme_gen(mut self, gen: NvmeGen) -> Self {
        let free_bytes = self
            .fastest_drive()
            .map(|d| d.free_bytes)
            .unwrap_or(1_500 * GIB_BYTES);
        let root = self
            .fastest_drive()
            .map(|d| d.drive_root)
            .unwrap_or_else(|| "C:\\".to_string());
        self.drives = vec![gen.to_drive_profile(&root, free_bytes)];
        self
    }

    pub fn from_hardware_profile(p: &NodeHardwareProfile, is_local: bool) -> Self {
        let link_class = match p.link_class {
            LinkClass::Loopback => WireLinkClass::EthernetDirect,
            LinkClass::WiredEthernet => {
                let is_direct = p
                    .lan_ip
                    .trim()
                    .parse::<std::net::IpAddr>()
                    .ok()
                    .is_some_and(|addr| {
                        crate::lan_policy::is_rfc3927_link_local(addr)
                            || crate::lan_policy::is_ics_direct_ethernet(addr)
                    });
                if is_direct {
                    WireLinkClass::EthernetDirect
                } else {
                    WireLinkClass::EthernetSwitch
                }
            }
            LinkClass::Wifi | LinkClass::Unknown => {
                if is_local {
                    WireLinkClass::EthernetDirect
                } else {
                    WireLinkClass::LanWifi
                }
            }
        };
        let eff_role = p.effective_node_mode();
        let is_headless_server =
            eff_role.is_server() && !p.host_name.to_ascii_lowercase().contains("laptop");
        let ram_peak = if p.ram_bw_gbps > 0.0 {
            p.ram_bw_gbps
        } else {
            76.0
        };
        let rtt_ms = p
            .peer_links
            .first()
            .map(|l| l.rtt_ms_p50.max(0.05))
            .unwrap_or(if is_local {
                0.0
            } else if matches!(link_class, WireLinkClass::EthernetDirect) {
                0.35
            } else if matches!(link_class, WireLinkClass::EthernetSwitch) {
                0.55
            } else {
                3.5
            });
        let goodput_mbps = p
            .peer_links
            .first()
            .map(|l| l.goodput_mbps.max(10.0))
            .unwrap_or_else(|| {
                if is_local {
                    100_000.0
                } else if p.link_speed_mbps > 0 {
                    (p.link_speed_mbps as f64) * 0.85
                } else {
                    940.0
                }
            });
        let pcie_eff_gbps = p
            .gpus
            .first()
            .map(|g| estimate_pcie_eff_gbps(g.pcie_gen, g.pcie_lanes))
            .unwrap_or(24.0);
        let (phys_cores, log_cores) = if is_local {
            crate::cluster::profiler::probe_local_cpu_core_counts()
        } else {
            (8, 16)
        };
        Self {
            node_id: p.node_id.clone(),
            host_name: p.host_name.clone(),
            lan_ip: p.lan_ip.clone(),
            role: eff_role,
            is_local,
            is_online: p.online,
            is_headless_server,
            contribute_hardware: eff_role.is_server() || p.contribute_host_hardware,
            link_class,
            rtt_ms,
            goodput_mbps,
            gpus: p.gpus.clone(),
            total_ram_mb: p.ram_total_mb.max(8192),
            free_ram_mb: p.ram_free_mb.max(4096),
            ram_peak_gbps: ram_peak,
            ram_gemv_gbps: (ram_peak * 0.65).max(20.0),
            pcie_eff_gbps,
            physical_cores: phys_cores,
            logical_cores: log_cores,
            drives: p.storage_drives.clone(),
            rpc_port: 50052,
            engine_port: 11436,
            router_port: 11434,
            auth_token: String::new(),
            available_drafts: Vec::new(),
            worker_phase: WorkerPhase::Ready,
        }
    }

    pub fn from_capability(c: &ClusterNodeCapability, is_local: bool, auth_token: &str) -> Self {
        let bw = c
            .gpu_bw_gbps
            .filter(|&v| v > 0.0)
            .unwrap_or_else(|| lookup_gpu_bandwidth_gbps(&c.gpu_name));
        let gpus = if !c.gpus.is_empty() {
            c.gpus.clone()
        } else if c.vram_total_mb > 0 {
            vec![GpuDeviceSpec {
                index: c.gpu_device_index.unwrap_or(0),
                name: if c.gpu_name.is_empty() {
                    "GPU".to_string()
                } else {
                    c.gpu_name.clone()
                },
                vram_total_mb: c.vram_total_mb,
                vram_free_mb: if c.vram_free_mb > 0 {
                    c.vram_free_mb
                } else {
                    c.vram_total_mb
                },
                mem_bw_gbps: bw,
                compute_tflops_fp16: (bw * 0.14).clamp(12.0, 400.0),
                pcie_gen: 5,
                pcie_lanes: 16,
                bw_provenance: "catalog".to_string(),
            }]
        } else {
            Vec::new()
        };
        let role = if c.role.eq_ignore_ascii_case("server")
            || c.role.eq_ignore_ascii_case("coordinator")
        {
            ClusterMachineRole::Server
        } else {
            ClusterMachineRole::Host
        };
        let is_headless_server =
            role.is_server() && !c.host_name.to_ascii_lowercase().contains("laptop");
        let rtt_ms = if is_local {
            0.0
        } else if matches!(c.link_class, WireLinkClass::EthernetDirect) {
            0.35
        } else if matches!(c.link_class, WireLinkClass::EthernetSwitch) {
            0.55
        } else {
            3.5
        };
        let goodput_mbps = if is_local {
            100_000.0
        } else {
            c.measured_goodput_mbps
                .filter(|&v| v > 0.0)
                .unwrap_or_else(|| c.estimated_bandwidth_mbps.max(940.0))
        };
        let drive_root = if c.fastest_drive_path.is_empty() {
            "C:\\"
        } else {
            c.fastest_drive_path.as_str()
        };
        let free_b = if c.free_disk_gb > 0.0 {
            (c.free_disk_gb * (GIB_BYTES as f64)) as u64
        } else {
            2 * TIB_BYTES
        };
        let drive_gen = c
            .nvme_gen
            .as_deref()
            .map(NvmeGen::parse_loose)
            .unwrap_or(NvmeGen::Gen4);
        let mut drive_prof = drive_gen.to_drive_profile(drive_root, free_b);
        if let Some(mbps) = c.nvme_seq_read_mbps.filter(|&v| v > 50.0) {
            drive_prof.seq_read_mbps = mbps;
            drive_prof.provenance = "measured".to_string();
        }
        let pcie_eff_gbps = gpus
            .first()
            .map(|g| estimate_pcie_eff_gbps(g.pcie_gen, g.pcie_lanes))
            .unwrap_or(24.0);
        let (phys_cores, log_cores) = if is_local {
            crate::cluster::profiler::probe_local_cpu_core_counts()
        } else {
            (8, 16)
        };
        Self {
            node_id: c.node_id.clone(),
            host_name: if c.host_name.is_empty() {
                c.node_id.clone()
            } else {
                c.host_name.clone()
            },
            lan_ip: c.preferred_ip.clone(),
            role,
            is_local,
            is_online: c.online,
            is_headless_server,
            contribute_hardware: role.is_server() || c.contribute_hardware,
            link_class: c.link_class,
            rtt_ms,
            goodput_mbps,
            gpus,
            total_ram_mb: c.ram_total_mb.max(8192),
            free_ram_mb: c.ram_free_mb.max(4096),
            ram_peak_gbps: 76.0,
            ram_gemv_gbps: 50.0,
            pcie_eff_gbps,
            physical_cores: phys_cores,
            logical_cores: log_cores,
            drives: vec![drive_prof],
            rpc_port: c.rpc_server_port,
            engine_port: c.local_inference_port,
            router_port: 11434,
            auth_token: auth_token.to_string(),
            available_drafts: c.available_draft_models.clone(),
            worker_phase: c.worker_phase,
        }
    }
}

/// Complete `N >= 1` hardware topology consumed by [`crate::strata::solve_topology_plan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTopology {
    pub cluster_epoch: u64,
    pub transport_mode: ClusterTransportMode,
    pub drive_policy: FastestDrivePolicy,
    pub nodes: Vec<TopologyNode>,
}

impl Default for ClusterTopology {
    fn default() -> Self {
        Self {
            cluster_epoch: 1,
            transport_mode: ClusterTransportMode::Auto,
            drive_policy: FastestDrivePolicy::Auto,
            nodes: Vec::new(),
        }
    }
}

impl ClusterTopology {
    pub fn solo(node: TopologyNode) -> Self {
        Self {
            cluster_epoch: 1,
            transport_mode: ClusterTransportMode::Auto,
            drive_policy: FastestDrivePolicy::Auto,
            nodes: vec![node],
        }
    }

    pub fn with_nvme_override(mut self, gen: NvmeGen) -> Self {
        if let Some(idx) = select_primary_coordinator_index(&self) {
            let updated = self.nodes[idx].clone().with_nvme_gen(gen);
            self.nodes[idx] = updated;
        }
        self
    }

    /// Returns a cloned topology with `dead_node_id` marked offline and epoch incremented.
    pub fn without_node(&self, dead_node_id: &str) -> Self {
        let mut next = self.clone();
        next.cluster_epoch = next.cluster_epoch.saturating_add(1);
        for node in &mut next.nodes {
            if node.node_id == dead_node_id {
                node.is_online = false;
                node.worker_phase = WorkerPhase::OfflineSolo;
            }
        }
        next
    }
}

/// Enforces the **Server-PC-First Invariant**:
/// Whenever any node with `ClusterMachineRole::Server` is online, it ALWAYS wins primary
/// Coordinator ownership (inference + NVMe streaming), regardless of slice ordering.
/// Within the same role tier, ranks deterministically by `(usable_vram_mb, fastest_nvme_mbps,
/// usable_ram_mb, is_local, node_id)`. Falls back cleanly to the best online Host node only when
/// all Server nodes are offline.
pub fn select_primary_coordinator_index(topology: &ClusterTopology) -> Option<usize> {
    if topology.nodes.is_empty() {
        return None;
    }
    let has_online = topology.nodes.iter().any(|n| n.is_online);
    topology
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| !has_online || n.is_online)
        .max_by(|(_, a), (_, b)| {
            let a_srv = u8::from(a.role.is_server());
            let b_srv = u8::from(b.role.is_server());
            a_srv
                .cmp(&b_srv)
                .then_with(|| a.usable_vram_mb().cmp(&b.usable_vram_mb()))
                .then_with(|| {
                    (a.fastest_nvme_mbps().round() as u64)
                        .cmp(&(b.fastest_nvme_mbps().round() as u64))
                })
                .then_with(|| a.usable_ram_mb().cmp(&b.usable_ram_mb()))
                .then_with(|| u8::from(a.is_local).cmp(&u8::from(b.is_local)))
                .then_with(|| b.node_id.cmp(&a.node_id))
        })
        .map(|(idx, _)| idx)
}

/// Ranks storage drives fastest-first:
/// Bus type (`Nvme > SataSsd > Unknown > Hdd`), sequential read MB/s, random 4K IOPS, free space.
pub fn rank_drives_fastest_first(drives: &[StorageDriveProfile]) -> Vec<StorageDriveProfile> {
    let mut ranked = drives.to_vec();
    ranked.sort_by(|a, b| {
        b.bus_type
            .rank()
            .cmp(&a.bus_type.rank())
            .then_with(|| {
                b.seq_read_mbps
                    .partial_cmp(&a.seq_read_mbps)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                b.rand4k_iops
                    .partial_cmp(&a.rand4k_iops)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| b.free_bytes.cmp(&a.free_bytes))
            .then_with(|| a.drive_root.cmp(&b.drive_root))
    });
    for (idx, d) in ranked.iter_mut().enumerate() {
        d.is_selected_fastest = idx == 0;
    }
    ranked
}

/// Selects the active model & Engram storage drive on the Coordinator PC.
/// Never silently hides fallback onto a slower drive when the fastest drive lacks capacity.
pub fn select_coordinator_drive(
    drives: &[StorageDriveProfile],
    required_bytes: u64,
    policy: &FastestDrivePolicy,
) -> DriveSelectionResult {
    let ranked = rank_drives_fastest_first(drives);
    if ranked.is_empty() {
        return DriveSelectionResult {
            selected_drive_root: None,
            policy_used: policy.clone(),
            required_bytes,
            available_bytes: 0,
            is_fastest_drive: false,
            low_space_advisory: Some(
                "No fixed local drives profiled on Coordinator PC; run storage probe before staging."
                    .to_string(),
            ),
        };
    }

    let fastest = &ranked[0];
    let req_gb = required_bytes as f64 / (GIB_BYTES as f64);

    match policy {
        FastestDrivePolicy::Auto => {
            if fastest.free_bytes >= required_bytes {
                DriveSelectionResult {
                    selected_drive_root: Some(fastest.drive_root.clone()),
                    policy_used: FastestDrivePolicy::Auto,
                    required_bytes,
                    available_bytes: fastest.free_bytes,
                    is_fastest_drive: true,
                    low_space_advisory: None,
                }
            } else {
                let fastest_free_gb = fastest.free_bytes as f64 / (GIB_BYTES as f64);
                if let Some(fallback) = ranked
                    .iter()
                    .skip(1)
                    .find(|d| d.free_bytes >= required_bytes)
                {
                    let fb_free_gb = fallback.free_bytes as f64 / (GIB_BYTES as f64);
                    DriveSelectionResult {
                        selected_drive_root: Some(fallback.drive_root.clone()),
                        policy_used: FastestDrivePolicy::Auto,
                        required_bytes,
                        available_bytes: fallback.free_bytes,
                        is_fastest_drive: false,
                        low_space_advisory: Some(format!(
                            "Fastest drive {} ({:?}, {:.0} MB/s) has only {:.1} GB free for {:.1} GB model; fallback to {} ({:?}, {:.0} MB/s, {:.1} GB free).",
                            fastest.drive_root,
                            fastest.bus_type,
                            fastest.seq_read_mbps,
                            fastest_free_gb,
                            req_gb,
                            fallback.drive_root,
                            fallback.bus_type,
                            fallback.seq_read_mbps,
                            fb_free_gb
                        )),
                    }
                } else {
                    DriveSelectionResult {
                        selected_drive_root: None,
                        policy_used: FastestDrivePolicy::Auto,
                        required_bytes,
                        available_bytes: fastest.free_bytes,
                        is_fastest_drive: false,
                        low_space_advisory: Some(format!(
                            "Insufficient free space on all Coordinator drives for {:.1} GB model (fastest drive {} has {:.1} GB free).",
                            req_gb, fastest.drive_root, fastest_free_gb
                        )),
                    }
                }
            }
        }
        FastestDrivePolicy::Manual { drive_root } => {
            let norm_req = drive_root
                .trim()
                .trim_end_matches(['\\', '/'])
                .to_ascii_lowercase();
            if let Some(chosen) = ranked.iter().find(|d| {
                d.drive_root
                    .trim()
                    .trim_end_matches(['\\', '/'])
                    .to_ascii_lowercase()
                    == norm_req
            }) {
                let is_fastest = chosen.drive_root == fastest.drive_root;
                let free_gb = chosen.free_bytes as f64 / (GIB_BYTES as f64);
                let advisory = if chosen.free_bytes < required_bytes {
                    Some(format!(
                        "Manually selected drive {} has only {:.1} GB free for {:.1} GB model.",
                        chosen.drive_root, free_gb, req_gb
                    ))
                } else if !is_fastest {
                    Some(format!(
                        "Manual drive override {} ({:?}, {:.0} MB/s) is slower than fastest drive {} ({:?}, {:.0} MB/s).",
                        chosen.drive_root,
                        chosen.bus_type,
                        chosen.seq_read_mbps,
                        fastest.drive_root,
                        fastest.bus_type,
                        fastest.seq_read_mbps
                    ))
                } else {
                    None
                };
                DriveSelectionResult {
                    selected_drive_root: Some(chosen.drive_root.clone()),
                    policy_used: policy.clone(),
                    required_bytes,
                    available_bytes: chosen.free_bytes,
                    is_fastest_drive: is_fastest,
                    low_space_advisory: advisory,
                }
            } else {
                DriveSelectionResult {
                    selected_drive_root: None,
                    policy_used: policy.clone(),
                    required_bytes,
                    available_bytes: 0,
                    is_fastest_drive: false,
                    low_space_advisory: Some(format!(
                        "Manually requested drive '{}' was not found on Coordinator PC.",
                        drive_root
                    )),
                }
            }
        }
    }
}

fn server_blackwell_node(lan_ip: &str, is_local: bool) -> TopologyNode {
    TopologyNode {
        node_id: "primary-gpu-node".to_string(),
        host_name: "oflo-primary".to_string(),
        lan_ip: lan_ip.to_string(),
        role: ClusterMachineRole::Server,
        is_local,
        is_online: true,
        is_headless_server: true,
        contribute_hardware: true,
        link_class: WireLinkClass::EthernetDirect,
        rtt_ms: 0.0,
        goodput_mbps: 100_000.0,
        gpus: vec![GpuDeviceSpec {
            index: 0,
            name: "NVIDIA RTX PRO 4000 Blackwell".to_string(),
            vram_total_mb: 24_576,
            vram_free_mb: 23_800,
            mem_bw_gbps: 672.0,
            compute_tflops_fp16: 120.0,
            pcie_gen: 5,
            pcie_lanes: 16,
            bw_provenance: "datasheet".to_string(),
        }],
        total_ram_mb: 32_768,
        free_ram_mb: 28_672,
        ram_peak_gbps: 76.0,
        ram_gemv_gbps: 50.0,
        pcie_eff_gbps: 46.0,
        physical_cores: 8,
        logical_cores: 16,
        drives: vec![NvmeGen::Gen5.to_drive_profile("C:\\", 1_500 * GIB_BYTES)],
        rpc_port: 50052,
        engine_port: 11435,
        router_port: 11434,
        auth_token: String::new(),
        available_drafts: Vec::new(),
        worker_phase: WorkerPhase::Ready,
    }
}

fn host_5080_node(lan_ip: &str, is_local: bool, rtt_ms: f64, goodput_mbps: f64) -> TopologyNode {
    TopologyNode {
        node_id: "peer-gpu-node".to_string(),
        host_name: "oflo-peer".to_string(),
        lan_ip: lan_ip.to_string(),
        role: ClusterMachineRole::Host,
        is_local,
        is_online: true,
        is_headless_server: false,
        contribute_hardware: true,
        link_class: WireLinkClass::EthernetDirect,
        rtt_ms,
        goodput_mbps,
        gpus: vec![GpuDeviceSpec {
            index: 0,
            name: "NVIDIA GeForce RTX 5080".to_string(),
            vram_total_mb: 16_303,
            vram_free_mb: 15_200,
            mem_bw_gbps: 960.0,
            compute_tflops_fp16: 168.0,
            pcie_gen: 5,
            pcie_lanes: 16,
            bw_provenance: "measured".to_string(),
        }],
        total_ram_mb: 32_768,
        free_ram_mb: 26_624,
        ram_peak_gbps: 76.0,
        ram_gemv_gbps: 50.0,
        pcie_eff_gbps: 46.0,
        physical_cores: 8,
        logical_cores: 16,
        drives: vec![NvmeGen::Gen5.to_drive_profile("C:\\", 1_200 * GIB_BYTES)],
        rpc_port: 50052,
        engine_port: 11435,
        router_port: 11434,
        auth_token: String::new(),
        available_drafts: Vec::new(),
        worker_phase: WorkerPhase::Ready,
    }
}

/// Reference preset: headless Server PC with RTX PRO 4000 Blackwell (24,576 MiB, 672 GB/s),
/// 32,768 MiB DDR5 RAM, and Samsung 9100 Pro Gen 5 NVMe (14,750 MB/s, 2M IOPS).
pub fn hardware_preset_server_blackwell_solo() -> ClusterTopology {
    ClusterTopology::solo(server_blackwell_node("127.0.0.1", true))
}

/// Reference preset: Server PC Blackwell 24 GB Coordinator paired over direct Ethernet
/// (`EthernetDirect`, 0.75 ms 2-way activation hop) with Host PC RTX 5080 16 GB peer.
pub fn hardware_preset_cluster_server24_host16() -> ClusterTopology {
    ClusterTopology {
        cluster_epoch: 1,
        transport_mode: ClusterTransportMode::EthernetDirect,
        drive_policy: FastestDrivePolicy::Auto,
        nodes: vec![
            server_blackwell_node("169.254.42.1", true),
            host_5080_node("169.254.42.2", false, 0.375, 2_350.0),
        ],
    }
}

/// Reference preset: Host PC offline fallback solo with RTX 5080 (16,303 MiB, 960 GB/s),
/// 32,768 MiB DDR5 RAM, and PCIe Gen 5 NVMe.
pub fn hardware_preset_host_5080_solo() -> ClusterTopology {
    ClusterTopology::solo(host_5080_node("127.0.0.1", true, 0.0, 100_000.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_gpu_bandwidth_covers_blackwell_b200_b300_and_gb10_sm121() {
        assert!((lookup_gpu_bandwidth_gbps("NVIDIA B200 192GB HBM3e") - 8000.0).abs() < 1e-6);
        assert!((lookup_gpu_bandwidth_gbps("NVIDIA GB200 NVL72") - 8000.0).abs() < 1e-6);
        assert!((lookup_gpu_bandwidth_gbps("NVIDIA B300 SXM") - 8000.0).abs() < 1e-6);
        assert!((lookup_gpu_bandwidth_gbps("NVIDIA GB10 Grace Blackwell") - 273.0).abs() < 1e-6);
        assert!((lookup_gpu_bandwidth_gbps("Blackwell sm_121 Spark") - 273.0).abs() < 1e-6);
        assert!((lookup_gpu_bandwidth_gbps("NVIDIA GeForce RTX 5080") - 960.0).abs() < 1e-6);
        assert!((lookup_gpu_bandwidth_gbps("NVIDIA GeForce RTX 5090") - 1792.0).abs() < 1e-6);
    }
}
