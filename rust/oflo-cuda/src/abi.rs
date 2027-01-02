//! Frozen C/C++20 ABI mirrors matching `cuda/include/oflo_abi.h` byte-for-byte.

use oflo_tensor::{
    ActivationDtype, ArchFamily, KvDtype, QuantCapabilityMask, QuantFormat, RepackLayout, RoPeMode,
};
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};

pub const OFLO_TILE_ROWS: u32 = 32;
pub const OFLO_TILE_K_256: u32 = 256;
pub const OFLO_TILE_K_128: u32 = 128;

pub const OFLO_MAILBOX_MAX_MISSES: usize = 64;
pub const OFLO_MAILBOX_MAX_BATCH: usize = 8;
pub const OFLO_CACHE_MISS_SENTINEL: u32 = 0xFFFF_FFFF;

/// Strongly typed GPU virtual device address (`CUdeviceptr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct CudaDevicePtr(pub u64);

impl CudaDevicePtr {
    #[inline]
    pub const fn null() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn as_raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn offset(self, bytes: u64) -> Self {
        Self(self.0.wrapping_add(bytes))
    }
}

/// Non-owning raw CUDA stream handle (`CUstream`), safe to pass across threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct CudaStreamHandle(pub *mut c_void);

impl CudaStreamHandle {
    #[inline]
    pub const fn null() -> Self {
        Self(std::ptr::null_mut())
    }

    #[inline]
    pub const fn as_raw(self) -> *mut c_void {
        self.0
    }
}

// CUDA stream handles are thread-safe opaque driver tokens per the CUDA Driver API spec.
unsafe impl Send for CudaStreamHandle {}
unsafe impl Sync for CudaStreamHandle {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum OfloArchFamily {
    CpuAvx2 = 5,
    CpuAvx512 = 10,
    AmpereSm86 = 86,
    AdaSm89 = 89,
    BlackwellSm100 = 100,
    BlackwellSm103 = 103,
    BlackwellSm120 = 120,
    BlackwellSm121 = 121,
}

impl OfloArchFamily {
    pub fn from_compute_capability(major: i32, minor: i32) -> Option<Self> {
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

    /// True on ANY NVIDIA Blackwell architecture (`sm_100`/`sm_103` datacenter or
    /// `sm_120`/`sm_121` consumer/workstation/GB10).
    pub const fn is_blackwell(self) -> bool {
        matches!(
            self,
            Self::BlackwellSm100
                | Self::BlackwellSm103
                | Self::BlackwellSm120
                | Self::BlackwellSm121
        )
    }

    /// True ONLY on datacenter Blackwell (`sm_100` / `sm_103`) where `tcgen05` + TMEM exist.
    pub const fn has_datacenter_tmem(self) -> bool {
        matches!(self, Self::BlackwellSm100 | Self::BlackwellSm103)
    }

    /// True on consumer/workstation Blackwell (`sm_120` / `sm_121`) using `mma.sync.mxf4nvf4`.
    pub const fn is_consumer_blackwell(self) -> bool {
        matches!(self, Self::BlackwellSm120 | Self::BlackwellSm121)
    }

    /// True on NVIDIA GB10 unified-memory Blackwell SoC (`sm_121`).
    pub const fn is_gb10(self) -> bool {
        matches!(self, Self::BlackwellSm121)
    }

    pub const fn kernel_track_suffix(self) -> &'static str {
        match self {
            Self::BlackwellSm120 | Self::BlackwellSm121 => "sm120",
            Self::BlackwellSm100 | Self::BlackwellSm103 => "sm100",
            Self::AdaSm89 | Self::AmpereSm86 => "sm8x",
            Self::CpuAvx512 | Self::CpuAvx2 => "cpu",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum OfloQuantFormat {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    IQ1M = 29,
    BF16 = 30,
    MXFP4 = 39,
    NVFP4 = 40,
    FP8E4M3 = 43,
}

impl OfloQuantFormat {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            16 => Some(Self::IQ2XXS),
            17 => Some(Self::IQ2XS),
            18 => Some(Self::IQ3XXS),
            19 => Some(Self::IQ1S),
            20 => Some(Self::IQ4NL),
            21 => Some(Self::IQ3S),
            22 => Some(Self::IQ2S),
            23 => Some(Self::IQ4XS),
            29 => Some(Self::IQ1M),
            30 => Some(Self::BF16),
            39 => Some(Self::MXFP4),
            40 => Some(Self::NVFP4),
            43 => Some(Self::FP8E4M3),
            _ => None,
        }
    }

    pub const fn raw_block_elems(self) -> u32 {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::FP8E4M3 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::IQ4NL
            | Self::MXFP4 => 32,
            Self::NVFP4 => 64,
            _ => 256,
        }
    }

    pub const fn raw_block_bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::FP8E4M3 => 1,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::IQ4NL => 18,
            Self::MXFP4 => 17,
            Self::NVFP4 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::IQ4XS => 136,
            Self::IQ3S => 110,
            Self::IQ3XXS => 98,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ2S => 82,
            Self::IQ1S => 50,
            Self::IQ1M => 56,
        }
    }

    pub const fn tile128_k(self) -> u32 {
        match self {
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::IQ4NL
            | Self::MXFP4
            | Self::NVFP4 => OFLO_TILE_K_128,
            _ => OFLO_TILE_K_256,
        }
    }

    pub const fn tile128_bytes(self) -> u32 {
        match self {
            Self::Q2K => 2688,
            Self::Q3K => 3520,
            Self::Q4K => 4608,
            Self::Q5K => 5632,
            Self::Q6K => 6720,
            Self::IQ4XS => 4352,
            Self::IQ3S => 3520,
            Self::IQ3XXS => 3136,
            Self::IQ2XXS => 2112,
            Self::IQ2XS => 2368,
            Self::IQ2S => 2624,
            Self::IQ1S => 1600,
            Self::IQ1M => 1792,
            Self::Q4_0 => 2304,
            Self::Q4_1 => 2560,
            Self::Q5_0 => 2816,
            Self::Q5_1 => 3072,
            Self::Q8_0 => 4352,
            Self::IQ4NL => 2304,
            Self::MXFP4 => 2176,
            Self::NVFP4 => 2304,
            Self::F32 | Self::F16 | Self::BF16 | Self::FP8E4M3 => 0,
        }
    }
}

/// Bitmask of [`QuantFormat`]s natively supported on the given GPU architecture track.
pub const fn gpu_quant_capability_mask(arch: OfloArchFamily) -> QuantCapabilityMask {
    match arch {
        OfloArchFamily::BlackwellSm120
        | OfloArchFamily::BlackwellSm121
        | OfloArchFamily::BlackwellSm100
        | OfloArchFamily::BlackwellSm103
        | OfloArchFamily::AdaSm89
        | OfloArchFamily::AmpereSm86 => QuantCapabilityMask::from_formats(QuantFormat::ALL),
        OfloArchFamily::CpuAvx512 | OfloArchFamily::CpuAvx2 => QuantCapabilityMask::EMPTY,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum OfloWeightLayout {
    RawGguf = 0,
    Tile128Soa = 1,
    Sm120Mxf4Mma = 2,
    Sm100Tcgen05 = 3,
}

impl OfloWeightLayout {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::RawGguf),
            1 => Some(Self::Tile128Soa),
            2 => Some(Self::Sm120Mxf4Mma),
            3 => Some(Self::Sm100Tcgen05),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum OfloActivationDtype {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    Fp8E4M3 = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum OfloKvDtype {
    Fp16 = 0,
    Bf16 = 1,
    Fp8E4M3 = 2,
    Q8_0 = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum OfloRoPeMode {
    NeoX = 0,
    Normal = 1,
    MRoPe = 2,
    YaRN = 3,
}

/// Cached bidirectional GPU <-> CPU mailbox control block (`2944` bytes, 64-byte aligned).
/// Mirrors `struct CudaMailboxControlBlock` in `cuda/include/oflo_abi.h`.
#[repr(C, align(64))]
pub struct CudaMailboxControlBlock {
    // Cache line 0 (offsets 0..63): GPU -> Host header
    pub req_seq: u64,
    pub layer_idx: u32,
    pub batch_tokens: u32,
    pub hidden_dim: u32,
    pub miss_count: u32,
    pub shutdown_flag: u32,
    pub _pad0: u32,
    pub activation_pinned_dev_ptr: u64,
    pub _pad1: [u64; 3],

    // Cache lines 1..40 (offsets 64..2623)
    pub miss_expert_ids: [u32; OFLO_MAILBOX_MAX_MISSES],
    pub miss_token_masks: [u32; OFLO_MAILBOX_MAX_MISSES],
    pub miss_router_weights: [f32; OFLO_MAILBOX_MAX_MISSES * OFLO_MAILBOX_MAX_BATCH],

    // Cache line 41 (offsets 2624..2687): Host -> GPU completion header
    pub ack_seq: u64,
    pub dma_loaded_mask: u64,
    pub cpu_computed_mask: u64,
    pub cpu_partial_out_dev_ptr: u64,
    pub _pad2: [u64; 4],

    // Cache lines 42..45 (offsets 2688..2943)
    pub staged_vram_slots: [u32; OFLO_MAILBOX_MAX_MISSES],
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct OfloGemvDesc {
    pub weight_ptr: u64,
    pub x_ptr: u64,
    pub y_ptr: u64,
    pub rows: u32,
    pub cols: u32,
    pub quant_format: u16,
    pub weight_layout: u8,
    pub x_dtype: u8,
    pub y_dtype: u8,
    pub accumulate: u8,
    pub _pad: u16,
    pub scale: f32,
    pub _pad2: u32,
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct OfloGemmDesc {
    pub weight_ptr: u64,
    pub a_ptr: u64,
    pub c_ptr: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub quant_format: u16,
    pub weight_layout: u8,
    pub a_dtype: u8,
    pub c_dtype: u8,
    pub accumulate: u8,
    pub _pad: u16,
    pub alpha: f32,
    pub beta: f32,
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct OfloMoeExpertDesc {
    pub gate_up_down_base_ptr: u64,
    pub expert_slot_stride: u64,
    pub gate_offset: u64,
    pub up_offset: u64,
    pub down_offset: u64,
    pub x_ptr: u64,
    pub out_ptr: u64,
    pub hit_expert_ids_ptr: u64,
    pub hit_slot_ids_ptr: u64,
    pub hit_token_masks_ptr: u64,
    pub hit_weights_ptr: u64,
    pub hit_count_ptr: u64,
    pub scratch_mid_ptr: u64,
    pub batch_tokens: u32,
    pub hidden_dim: u32,
    pub ffn_dim: u32,
    pub max_hits: u32,
    pub gate_up_quant: u16,
    pub down_quant: u16,
    pub weight_layout: u8,
    pub _pad: [u8; 3],
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct OfloFlashAttnDesc {
    pub q_ptr: u64,
    pub k_cache_ptr: u64,
    pub v_cache_ptr: u64,
    pub k_scales_ptr: u64,
    pub v_scales_ptr: u64,
    pub page_table_ptr: u64,
    pub out_ptr: u64,
    pub split_partial_o_ptr: u64,
    pub split_partial_lse_ptr: u64,
    pub q_len: u32,
    pub kv_len: u32,
    pub start_pos: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub page_tokens: u32,
    pub n_splits: u32,
    pub sliding_window: u32,
    pub scale: f32,
    pub logit_softcap: f32,
    pub kv_dtype: u8,
    pub q_is_fp16: u8,
    pub causal: u8,
    pub _pad: u8,
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct OfloDeltaNetDesc {
    pub q_ptr: u64,
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub beta_ptr: u64,
    pub decay_ptr: u64,
    pub state_ptr: u64,
    pub out_ptr: u64,
    pub seq_len: u32,
    pub group_count: u32,
    pub state_size: u32,
    pub value_dim: u32,
    pub chunk_size: u32,
    pub apply_l2_norm: u32,
    pub eps: f32,
    pub _pad: u32,
}

/// Orthogonal RoPE v2 descriptor matching `struct OfloRopeV2Params` in `cuda/include/oflo_abi.h`.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct OfloRopeV2Params {
    /// 0 = None (NoPE), 1 = Normal `(2i, 2i+1)`, 2 = NeoX `(i, i + rope_dim/2)`.
    pub pairing: u32,
    /// Rotary dimension count (even; e.g. 64 or 128).
    pub rope_dim: u32,
    /// Starting dim offset within head (e.g. 448 for DeepSeek-V4.1 `head_dim=512, rope_dim=64`).
    pub rope_offset: u32,
    /// 0 = forward, 1 = inverse (`attn_derope`).
    pub is_inverse: u32,
    /// 0 = None, 1 = Linear, 2 = Llama3Ntk, 3 = Yarn.
    pub scaling_kind: u32,
    /// Original context length (YaRN / Llama3 smooth NTK).
    pub orig_ctx: u32,
    /// RoPE base theta (e.g. 10000.0, 500000.0, 1e6).
    pub freq_base: f32,
    /// Scaling factor (e.g. 8.0 for Llama-3.1, 40.0 for DeepSeek YaRN).
    pub factor: f32,
    /// YaRN `beta_fast` (e.g. 32.0).
    pub beta_fast: f32,
    /// YaRN `beta_slow` (e.g. 1.0).
    pub beta_slow: f32,
    /// YaRN extrapolation mix factor (0.0 = off, 1.0 = full).
    pub ext_factor: f32,
    /// YaRN attention magnitude scale (`<= 0.0` -> `1.0`).
    pub attn_factor: f32,
    /// Llama-3 smooth NTK `low_freq_factor` (e.g. 1.0).
    pub low_freq_factor: f32,
    /// Llama-3 smooth NTK `high_freq_factor` (e.g. 4.0).
    pub high_freq_factor: f32,
    /// Llama-4 NoPE attention scale slope (`0.0` = disabled).
    pub nope_temp_scale: f32,
    /// Llama-4 NoPE floor denominator (e.g. `8192.0`).
    pub nope_floor_scale: f32,
}

/// Quantized 3D MLA head projection descriptor matching `struct OfloMlaHeadProjDesc`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct OfloMlaHeadProjDesc {
    pub weight_ptr: u64,
    pub head_weight_stride_bytes: u64,
    pub in_ptr: u64,
    pub out_ptr: u64,
    pub batch_tokens: u32,
    pub n_head: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub quant_format: u16,
    pub weight_layout: u8,
    pub weight_transposed: u8,
    pub scale: f32,
    pub _pad: u32,
}

/// CUDA Driver API `CUaccessPolicyWindow` (exact 32-byte layout for L2 persistence).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct CuAccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: u32,
    pub miss_prop: u32,
    pub _pad: u32,
}

/// CUDA Driver API `CUstreamAttrValue` union (64 bytes, holds `CUaccessPolicyWindow`).
#[derive(Clone, Copy)]
#[repr(C)]
pub union CuStreamAttrValue {
    pub access_policy_window: CuAccessPolicyWindow,
    pub pad: [u64; 8],
}

// Compile-time ABI layout verification against cuda/include/oflo_abi.h
const _: () = {
    assert!(size_of::<CudaMailboxControlBlock>() == 2944);
    assert!(align_of::<CudaMailboxControlBlock>() == 64);
    assert!(offset_of!(CudaMailboxControlBlock, req_seq) == 0);
    assert!(offset_of!(CudaMailboxControlBlock, miss_expert_ids) == 64);
    assert!(offset_of!(CudaMailboxControlBlock, ack_seq) == 2624);
    assert!(offset_of!(CudaMailboxControlBlock, staged_vram_slots) == 2688);
    assert!(size_of::<CuStreamAttrValue>() == 64);
    assert!(OfloQuantFormat::NVFP4 as u16 == 40);
    assert!(OfloQuantFormat::FP8E4M3 as u16 == 43);
    assert!(OfloQuantFormat::NVFP4.raw_block_elems() == 64);
    assert!(OfloQuantFormat::NVFP4.raw_block_bytes() == 36);
    assert!(OfloQuantFormat::NVFP4.tile128_bytes() == 2304);
    assert!(OfloQuantFormat::Q4_0 as u16 == QuantFormat::Q4_0 as u16);
    assert!(OfloQuantFormat::Q4_1 as u16 == QuantFormat::Q4_1 as u16);
    assert!(OfloQuantFormat::Q5_0 as u16 == QuantFormat::Q5_0 as u16);
    assert!(OfloQuantFormat::Q5_1 as u16 == QuantFormat::Q5_1 as u16);
    assert!(OfloQuantFormat::Q2K as u16 == QuantFormat::Q2K as u16);
    assert!(OfloQuantFormat::Q3K as u16 == QuantFormat::Q3K as u16);
    assert!(OfloQuantFormat::NVFP4 as u16 == QuantFormat::NVFP4 as u16);
    assert!(OfloQuantFormat::FP8E4M3 as u16 == QuantFormat::FP8E4M3 as u16);
    assert!(size_of::<OfloRopeV2Params>() == 64);
    assert!(size_of::<OfloMlaHeadProjDesc>() == 64);
};

// Zero-cost conversions with oflo-tensor domain enums (strictly identical discriminants)
impl From<ArchFamily> for OfloArchFamily {
    #[inline]
    fn from(v: ArchFamily) -> Self {
        match v {
            ArchFamily::CpuAvx2 => Self::CpuAvx2,
            ArchFamily::CpuAvx512 => Self::CpuAvx512,
            ArchFamily::AmpereSm86 => Self::AmpereSm86,
            ArchFamily::AdaSm89 => Self::AdaSm89,
            ArchFamily::BlackwellSm100 => Self::BlackwellSm100,
            ArchFamily::BlackwellSm103 => Self::BlackwellSm103,
            ArchFamily::BlackwellSm120 => Self::BlackwellSm120,
            ArchFamily::BlackwellSm121 => Self::BlackwellSm121,
        }
    }
}

impl From<OfloArchFamily> for ArchFamily {
    #[inline]
    fn from(v: OfloArchFamily) -> Self {
        match v {
            OfloArchFamily::CpuAvx2 => Self::CpuAvx2,
            OfloArchFamily::CpuAvx512 => Self::CpuAvx512,
            OfloArchFamily::AmpereSm86 => Self::AmpereSm86,
            OfloArchFamily::AdaSm89 => Self::AdaSm89,
            OfloArchFamily::BlackwellSm100 => Self::BlackwellSm100,
            OfloArchFamily::BlackwellSm103 => Self::BlackwellSm103,
            OfloArchFamily::BlackwellSm120 => Self::BlackwellSm120,
            OfloArchFamily::BlackwellSm121 => Self::BlackwellSm121,
        }
    }
}

impl From<QuantFormat> for OfloQuantFormat {
    #[inline]
    fn from(v: QuantFormat) -> Self {
        match v {
            QuantFormat::F32 => Self::F32,
            QuantFormat::F16 => Self::F16,
            QuantFormat::Q4_0 => Self::Q4_0,
            QuantFormat::Q4_1 => Self::Q4_1,
            QuantFormat::Q5_0 => Self::Q5_0,
            QuantFormat::Q5_1 => Self::Q5_1,
            QuantFormat::Q8_0 => Self::Q8_0,
            QuantFormat::Q2K => Self::Q2K,
            QuantFormat::Q3K => Self::Q3K,
            QuantFormat::Q4K => Self::Q4K,
            QuantFormat::Q5K => Self::Q5K,
            QuantFormat::Q6K => Self::Q6K,
            QuantFormat::IQ2XXS => Self::IQ2XXS,
            QuantFormat::IQ2XS => Self::IQ2XS,
            QuantFormat::IQ3XXS => Self::IQ3XXS,
            QuantFormat::IQ1S => Self::IQ1S,
            QuantFormat::IQ4NL => Self::IQ4NL,
            QuantFormat::IQ3S => Self::IQ3S,
            QuantFormat::IQ2S => Self::IQ2S,
            QuantFormat::IQ4XS => Self::IQ4XS,
            QuantFormat::IQ1M => Self::IQ1M,
            QuantFormat::BF16 => Self::BF16,
            QuantFormat::MXFP4 => Self::MXFP4,
            QuantFormat::NVFP4 => Self::NVFP4,
            QuantFormat::FP8E4M3 => Self::FP8E4M3,
        }
    }
}

impl From<RepackLayout> for OfloWeightLayout {
    #[inline]
    fn from(v: RepackLayout) -> Self {
        match v {
            RepackLayout::RawGguf => Self::RawGguf,
            RepackLayout::Tile128Soa => Self::Tile128Soa,
            RepackLayout::Sm120Mxf4Mma => Self::Sm120Mxf4Mma,
            RepackLayout::Sm100Tcgen05 => Self::Sm100Tcgen05,
        }
    }
}

impl From<ActivationDtype> for OfloActivationDtype {
    #[inline]
    fn from(v: ActivationDtype) -> Self {
        match v {
            ActivationDtype::F32 => Self::F32,
            ActivationDtype::F16 => Self::F16,
            ActivationDtype::Bf16 => Self::Bf16,
            ActivationDtype::Fp8E4M3 => Self::Fp8E4M3,
        }
    }
}

impl From<KvDtype> for OfloKvDtype {
    #[inline]
    fn from(v: KvDtype) -> Self {
        match v {
            KvDtype::Fp16 => Self::Fp16,
            KvDtype::Bf16 => Self::Bf16,
            KvDtype::Fp8E4M3 => Self::Fp8E4M3,
            KvDtype::Q8_0 => Self::Q8_0,
        }
    }
}

impl From<RoPeMode> for OfloRoPeMode {
    #[inline]
    fn from(v: RoPeMode) -> Self {
        match v {
            RoPeMode::NeoX => Self::NeoX,
            RoPeMode::Normal => Self::Normal,
            RoPeMode::MRoPe => Self::MRoPe,
            RoPeMode::YaRN => Self::YaRN,
        }
    }
}
