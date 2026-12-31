//! Canonical lossless quantization formats and single-copy `OfloTile128` geometry.
//!
//! Exact `u16` discriminants match GGUF v3 / GGML type IDs and `cuda/include/oflo_abi.h`.

use serde::{Deserialize, Serialize};

pub const OFLO_TILE128_ROWS: u32 = 32;
pub const OFLO_TILE128_K_256: u32 = 256;
pub const OFLO_TILE128_K_128: u32 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u16)]
pub enum QuantFormat {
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

impl QuantFormat {
    pub const ALL: &'static [Self] = &[
        Self::F32,
        Self::F16,
        Self::BF16,
        Self::FP8E4M3,
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q2K,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::IQ2XXS,
        Self::IQ2XS,
        Self::IQ3XXS,
        Self::IQ1S,
        Self::IQ4NL,
        Self::IQ3S,
        Self::IQ2S,
        Self::IQ4XS,
        Self::IQ1M,
        Self::MXFP4,
        Self::NVFP4,
    ];

    pub const fn from_ggml_type(id: u32) -> Option<Self> {
        match id {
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

    pub const fn block_elems(self) -> u32 {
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

    pub const fn block_bytes(self) -> u32 {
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

    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16 | Self::FP8E4M3)
    }

    /// True strictly for native OCP MXFP4 (eligible for hardware `mma.sync.mxf4nvf4`).
    pub const fn is_native_mxfp4(self) -> bool {
        matches!(self, Self::MXFP4)
    }

    /// K-tile width in `OfloTile128` 32-row SoA layout (`128` for 32/64-elem quants, `256` for K/IQ quants).
    pub const fn tile128_k(self) -> u32 {
        match self {
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::IQ4NL
            | Self::MXFP4
            | Self::NVFP4 => OFLO_TILE128_K_128,
            _ => OFLO_TILE128_K_256,
        }
    }

    /// Exact byte size of one 32-row x `tile128_k()` `OfloTile128` SoA tile (0.0% bloat vs GGUF).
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

    /// Bit position inside [`QuantCapabilityMask`].
    #[inline]
    pub const fn capability_bit(self) -> u64 {
        1u64 << (self as u16)
    }

    /// True when this quant format supports `OfloTile128` SoA repacking.
    #[inline]
    pub const fn supports_tile128(self) -> bool {
        !matches!(
            self,
            Self::F32
                | Self::F16
                | Self::BF16
                | Self::FP8E4M3
                | Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q2K
                | Self::Q3K
        )
    }
}

/// Bitmask advertising which [`QuantFormat`]s a backend can execute without silent fallbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QuantCapabilityMask(pub u64);

impl QuantCapabilityMask {
    pub const EMPTY: Self = Self(0);

    pub const fn from_formats(formats: &[QuantFormat]) -> Self {
        let mut bits = 0u64;
        let mut i = 0;
        while i < formats.len() {
            bits |= formats[i].capability_bit();
            i += 1;
        }
        Self(bits)
    }

    pub const fn contains(self, fmt: QuantFormat) -> bool {
        (self.0 & fmt.capability_bit()) != 0
    }

    pub const fn with(self, fmt: QuantFormat) -> Self {
        Self(self.0 | fmt.capability_bit())
    }
}

impl QuantFormat {

    /// Exact raw GGUF byte length for a single row of `cols` elements.
    pub const fn raw_row_bytes(self, cols: u64) -> u64 {
        let qk = self.block_elems() as u64;
        let bb = self.block_bytes() as u64;
        (cols / qk) * bb
    }

    /// Exact raw GGUF byte length for a `[rows, cols]` matrix.
    pub const fn raw_matrix_bytes(self, rows: u64, cols: u64) -> u64 {
        rows * self.raw_row_bytes(cols)
    }

    /// Exact `OfloTile128` byte length for a `[rows, cols]` matrix (rows rounded up to 32).
    pub const fn tile128_matrix_bytes(self, rows: u64, cols: u64) -> u64 {
        if !self.is_quantized() {
            return self.raw_matrix_bytes(rows, cols);
        }
        let r_tiles = rows.div_ceil(OFLO_TILE128_ROWS as u64);
        let k_tiles = cols / (self.tile128_k() as u64);
        r_tiles * k_tiles * (self.tile128_bytes() as u64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum RepackLayout {
    RawGguf = 0,
    Tile128Soa = 1,
    Sm120Mxf4Mma = 2,
    Sm100Tcgen05 = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ActivationDtype {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    Fp8E4M3 = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum KvDtype {
    Fp16 = 0,
    Bf16 = 1,
    Fp8E4M3 = 2,
    Q8_0 = 3,
}

impl KvDtype {
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::Fp16 | Self::Bf16 => 2,
            Self::Fp8E4M3 | Self::Q8_0 => 1,
        }
    }

    pub const fn needs_scale(self) -> bool {
        matches!(self, Self::Fp8E4M3 | Self::Q8_0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum RoPeMode {
    NeoX = 0,
    Normal = 1,
    MRoPe = 2,
    YaRN = 3,
}

/// Orthogonal RoPE coordinate pairing convention matching `llama.cpp` `llama_model_rope_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum RopePairing {
    /// No RoPE rotation (NoPE layer).
    None = 0,
    /// Interleaved adjacent pairs `(2i, 2i+1)` (`LLAMA_ROPE_TYPE_NORM`: Llama, Llama4, Mistral/Mixtral, DeepSeek2/3/4/41, MuseGlimmer, GLM-4 dense).
    Normal = 1,
    /// Half-split pairs `(i, i + rope_dim/2)` (`LLAMA_ROPE_TYPE_NEOX`: Qwen2/3, GLM-4.5 MoE, Gemma, Phi).
    NeoX = 2,
    /// Multi-axis M-RoPE / Interleaved M-RoPE (`Qwen3.5`, `Qwen4Exp`).
    IMRoPe = 3,
}

/// Orthogonal RoPE frequency scaling convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum RopeScalingKind {
    None = 0,
    Linear = 1,
    Llama3SmoothNtk = 2,
    Yarn = 3,
}
