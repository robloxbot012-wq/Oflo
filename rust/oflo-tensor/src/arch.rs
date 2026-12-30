//! Hardware architecture taxonomy, capability descriptors, and model architecture kinds.
//!
//! Invariant: `has_tmem` is `true` EXCLUSIVELY on datacenter Blackwell (`BlackwellSm100` /
//! `BlackwellSm103`) and NEVER on consumer/workstation Blackwell (`BlackwellSm120` / `BlackwellSm121`).

use serde::{Deserialize, Serialize};

/// Selected once at device initialization. Exact `u8` discriminants match `cuda/include/oflo_abi.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ArchFamily {
    /// Legacy x86-64 LAN peer fallback.
    CpuAvx2 = 5,
    /// AMD Zen 5 / AVX-512 hybrid cold-expert offload & CPU peer.
    CpuAvx512 = 10,
    /// Ampere LAN cluster peer fallback (`sm_86`).
    AmpereSm86 = 86,
    /// Ada Lovelace LAN cluster peer fallback (`sm_89`).
    AdaSm89 = 89,
    /// Datacenter Blackwell B100/B200/GB200 (`sm_100a`: `tcgen05.mma` + TMEM + TMA).
    BlackwellSm100 = 100,
    /// Datacenter Blackwell Ultra B300 (`sm_103a`: enhanced `tcgen05` + TMEM).
    BlackwellSm103 = 103,
    /// Consumer/Workstation Blackwell RTX 5060-5090 / RTX PRO (`sm_120a`: `mma.sync.mxf4nvf4`, NO TMEM).
    BlackwellSm120 = 120,
    /// DGX Spark GB10 Blackwell (`sm_121a`: `mma.sync.mxf4nvf4` + UMA, NO TMEM).
    BlackwellSm121 = 121,
}

impl ArchFamily {
    pub const fn from_compute_capability(major: i32, minor: i32) -> Option<Self> {
        match (major, minor) {
            (12, 0) => Some(Self::BlackwellSm120),
            (12, 1) => Some(Self::BlackwellSm121),
            (12, _) => Some(Self::BlackwellSm120),
            (10, 0) => Some(Self::BlackwellSm100),
            (10, 3) => Some(Self::BlackwellSm103),
            (10, _) => Some(Self::BlackwellSm100),
            (8, 9) => Some(Self::AdaSm89),
            (8, 6) | (8, 7) | (8, 0) => Some(Self::AmpereSm86),
            _ if major > 12 => Some(Self::BlackwellSm120),
            _ => None,
        }
    }

    pub const fn has_tmem(self) -> bool {
        matches!(self, Self::BlackwellSm100 | Self::BlackwellSm103)
    }

    pub const fn has_tma(self) -> bool {
        matches!(
            self,
            Self::BlackwellSm100
                | Self::BlackwellSm103
                | Self::BlackwellSm120
                | Self::BlackwellSm121
        )
    }

    pub const fn has_mxfp4_mma(self) -> bool {
        self.has_tma()
    }

    pub const fn has_fp8_mma(self) -> bool {
        matches!(
            self,
            Self::AdaSm89
                | Self::BlackwellSm100
                | Self::BlackwellSm103
                | Self::BlackwellSm120
                | Self::BlackwellSm121
        )
    }

    pub const fn is_cuda(self) -> bool {
        !matches!(self, Self::CpuAvx512 | Self::CpuAvx2)
    }

    pub const fn is_blackwell(self) -> bool {
        self.has_tma()
    }

    pub const fn sm_track_name(self) -> &'static str {
        match self {
            Self::BlackwellSm120 | Self::BlackwellSm121 => "sm120",
            Self::BlackwellSm100 | Self::BlackwellSm103 => "sm100",
            Self::AdaSm89 | Self::AmpereSm86 => "sm8x",
            Self::CpuAvx512 => "avx512",
            Self::CpuAvx2 => "avx2",
        }
    }
}

/// Hardware capability descriptor resolved once at device initialization.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeviceCaps {
    pub arch: ArchFamily,
    pub device_ordinal: i32,
    pub sm_count: u32,
    pub vram_total_bytes: u64,
    /// Strictly `true` ONLY for `BlackwellSm100` / `BlackwellSm103`.
    pub has_tmem: bool,
    pub has_tma: bool,
    pub has_mxfp4_mma: bool,
    pub has_fp8_mma: bool,
    pub persisting_l2_max_bytes: usize,
    pub measured_mem_gbps: f64,
    pub measured_pcie_h2d_gbps: f64,
}

impl DeviceCaps {
    pub fn new(
        arch: ArchFamily,
        device_ordinal: i32,
        sm_count: u32,
        vram_total_bytes: u64,
        persisting_l2_max_bytes: usize,
    ) -> Self {
        Self {
            arch,
            device_ordinal,
            sm_count,
            vram_total_bytes,
            has_tmem: arch.has_tmem(),
            has_tma: arch.has_tma(),
            has_mxfp4_mma: arch.has_mxfp4_mma(),
            has_fp8_mma: arch.has_fp8_mma(),
            persisting_l2_max_bytes,
            measured_mem_gbps: 0.0,
            measured_pcie_h2d_gbps: 0.0,
        }
    }
}

/// Target model architecture families supported cleanly by Oflo v8.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelArchKind {
    Qwen3,
    Qwen3Moe,
    Qwen35,
    Qwen4Exp,
    DeepSeekV3,
    DeepSeekV4,
    Llama3,
    Llama4Moe,
    Glm45Air,
    Mixtral,
    Unknown,
}

impl ModelArchKind {
    pub fn from_gguf_arch(arch: &str) -> Self {
        match arch.trim().to_ascii_lowercase().as_str() {
            "qwen4exp" | "qwen4" => Self::Qwen4Exp,
            "qwen35" | "qwen3.5" | "qwen35moe" => Self::Qwen35,
            "qwen3moe" => Self::Qwen3Moe,
            "qwen3" | "qwen2" | "qwen2moe" => Self::Qwen3,
            "deepseek4" | "deepseek_v4" => Self::DeepSeekV4,
            "deepseek2" | "deepseek3" | "deepseek_v3" => Self::DeepSeekV3,
            "llama4" => Self::Llama4Moe,
            "llama" | "llama3" => Self::Llama3,
            "glm4" | "glm4moe" | "glm45" | "chatglm" => Self::Glm45Air,
            "mixtral" | "mistral" => Self::Mixtral,
            _ => Self::Unknown,
        }
    }

    pub const fn has_hybrid_deltanet_ssm(self) -> bool {
        matches!(self, Self::Qwen4Exp | Self::Qwen35)
    }

    pub const fn has_mla(self) -> bool {
        matches!(self, Self::DeepSeekV3 | Self::DeepSeekV4)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyperConnSpec {
    pub count: u32,
    pub low_rank: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerBlockKind {
    GqaFullAttention {
        n_head: u32,
        n_kv: u32,
        head_dim: u32,
        rope_dim: u32,
        sparse_indexer_topk: u32,
    },
    MlaCompressedAttention {
        n_head: u32,
        kv_lora_rank: u32,
        q_lora_rank: u32,
        rope_dim: u32,
        csa2_topk: u32,
    },
    GatedDeltaNetSsm {
        inner_size: u32,
        state_size: u32,
        conv_kernel: u32,
        group_count: u32,
        dt_rank: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FfnBlockKind {
    DenseSwiGlu {
        ffn_dim: u32,
    },
    RoutedMoe {
        n_experts: u32,
        top_k: u32,
        expert_dim: u32,
        shared_dim: u32,
        norm_topk_prob: bool,
        hyper_connections: Option<HyperConnSpec>,
    },
}
