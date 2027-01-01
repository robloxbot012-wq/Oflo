//! Parallel mmap GGUF shard discovery, fast `< 5 ms` warm `.oflo-bw` cache validation,
//! parallel static-weight prefetch, lazy cold-tier binding, optional async CUDA Graph
//! pre-warm, and startup phase management.
//!
//! Handles both standard `.gguf` split shards (`model-00001-of-00002.gguf`) and Ollama-style
//! content-addressed shard directories (`sha256-*` files with `split.no` / `split.count` KV
//! entries, such as local 32.03 GB `Qwen4-35B-A3B`).

use crate::arch::{
    EngramSpec, GgufArchHints, HyperConnSpec, ModelArchKind, ModelHyperParams, PleSpec,
};
use crate::contract::{ContractValidationInput, ContractValidator, ValidatedModelContract};
use oflo_bw::cache::CacheValidationReport;
use oflo_bw::{NvmeDirectReader, OfloBwCache, OfloBwCacheConfig, OfloBwFile, TargetSmTrack};
use oflo_cuda::{
    CudaContext, CudaDeviceBuffer, CudaGraphBucketCache, CudaStream, GraphBucketKey,
    KernelDispatcher, KernelLibrary,
};
use oflo_gguf::shards::{
    compute_fast_shard_fingerprint, validate_shard_descriptors, FastShardFingerprint, GgufModel,
    ReadOnlyMmapWindow, ShardDescriptor, ShardSetCompleteness, HEADER_MMAP_WINDOW_BYTES,
    OFLO_ERR_INCOMPLETE_SHARDS,
};
use oflo_gguf::warm_index::{
    resolve_default_warm_index_dir, DiscoveredShard as WarmDiscoveredShard, WarmIndex,
    WarmIndexLoadOutcome, WarmTensorEntry, WarmTokenizerState,
};
use oflo_gguf::{
    calc_tensor_byte_len, ChatTemplateKind, GgufHeader, GgufTokenizer, GgufValue,
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC,
};
use oflo_tensor::{ExpertKey, QuantFormat, RepackLayout, TensorFileSpan};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// Structured error code emitted when multi-shard GGUF discovery detects missing, duplicate,
/// non-contiguous, or zero-tensor shard caches BEFORE `ContractValidator` runs.
pub const OFLO_CLI_ERR_INCOMPLETE_SHARDS: &str = OFLO_ERR_INCOMPLETE_SHARDS;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Large-tensor threshold (64 MiB): static tensors at or above this size are scheduled FIRST
/// in the parallel work-stealing queue so big matrices like `output.weight` never become tail
/// stragglers.
const LARGE_STATIC_TENSOR_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum contiguous byte span mapped per `MmapPageWarm` batch window (256 MiB).
const MMAP_WARM_WINDOW_BYTES: usize = 256 * 1024 * 1024;
/// Page stride used to fault static weight pages into physical RAM (4 KiB).
const PAGE_TOUCH_STRIDE: usize = 4096;

/// Observable engine load phase backing `GET /health` and `GET /v1/health` HTTP 503 -> 200
/// readiness transitions (with `ReadyStreaming` flipping HTTP 200 as soon as Wave 0 is hot).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LoadPhase {
    DiscoveringShards = 0,
    ValidatingGguf = 1,
    BuildingOfloBwCache = 2,
    AllocatingVram = 3,
    WarmingGraphs = 4,
    Ready = 5,
    Failed = 6,
    ReadyStreaming = 7,
}

impl LoadPhase {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::DiscoveringShards,
            1 => Self::ValidatingGguf,
            2 => Self::BuildingOfloBwCache,
            3 => Self::AllocatingVram,
            4 => Self::WarmingGraphs,
            5 => Self::Ready,
            7 => Self::ReadyStreaming,
            _ => Self::Failed,
        }
    }

    #[inline]
    pub fn is_ready(self) -> bool {
        matches!(self, Self::ReadyStreaming | Self::Ready)
    }

    #[inline]
    pub fn is_fully_ready(self) -> bool {
        self == Self::Ready
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DiscoveringShards => "discovering_shards",
            Self::ValidatingGguf => "validating_gguf",
            Self::BuildingOfloBwCache => "building_oflo_bw_cache",
            Self::AllocatingVram => "allocating_vram",
            Self::WarmingGraphs => "warming_graphs",
            Self::ReadyStreaming => "ready_streaming",
            Self::Ready => "ready",
            Self::Failed => "failed",
        }
    }
}

/// Lock-free per-layer weight residency state for progressive Wave 0/1/2 boot across Standalone,
/// LAN, and Cluster stage ranges (`AtomicU8`: `Unloaded=0`, `InPinnedRam=1`, `InVram=2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum LayerResidencyState {
    Unloaded = 0,
    InPinnedRam = 1,
    InVram = 2,
}

impl LayerResidencyState {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::InPinnedRam,
            2 => Self::InVram,
            _ => Self::Unloaded,
        }
    }
}

/// Lock-free array of per-layer [`LayerResidencyState`] slots backed strictly by `AtomicU8`
/// (zero mutexes on the decode or progressive-boot hot paths).
#[derive(Debug)]
pub struct LayerResidencyTable {
    states: Vec<AtomicU8>,
}

impl LayerResidencyTable {
    pub fn new(num_layers: usize) -> Self {
        let mut states = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            states.push(AtomicU8::new(LayerResidencyState::Unloaded as u8));
        }
        Self { states }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.states.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    #[inline]
    pub fn get(&self, layer_idx: usize) -> LayerResidencyState {
        self.states
            .get(layer_idx)
            .map(|a| LayerResidencyState::from_u8(a.load(Ordering::Acquire)))
            .unwrap_or(LayerResidencyState::Unloaded)
    }

    #[inline]
    pub fn set(&self, layer_idx: usize, state: LayerResidencyState) {
        if let Some(slot) = self.states.get(layer_idx) {
            slot.store(state as u8, Ordering::Release);
        }
    }

    /// Monotonically promotes `layer_idx` to `target` using a lock-free CAS loop if its current
    /// state is strictly lower (`Unloaded -> InPinnedRam -> InVram`). Returns `true` if updated.
    pub fn promote_if_lower(&self, layer_idx: usize, target: LayerResidencyState) -> bool {
        let Some(slot) = self.states.get(layer_idx) else {
            return false;
        };
        let target_u8 = target as u8;
        let mut cur = slot.load(Ordering::Acquire);
        while cur < target_u8 {
            match slot.compare_exchange_weak(
                cur,
                target_u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
        false
    }

    pub fn count_in_state(&self, state: LayerResidencyState) -> usize {
        let s = state as u8;
        self.states
            .iter()
            .filter(|a| a.load(Ordering::Acquire) == s)
            .count()
    }

    pub fn count_at_least(&self, min_state: LayerResidencyState) -> usize {
        let m = min_state as u8;
        self.states
            .iter()
            .filter(|a| a.load(Ordering::Acquire) >= m)
            .count()
    }

    pub fn all_at_least(&self, range: Range<usize>, min_state: LayerResidencyState) -> bool {
        let m = min_state as u8;
        let end = range.end.min(self.states.len());
        self.states[range.start.min(end)..end]
            .iter()
            .all(|a| a.load(Ordering::Acquire) >= m)
    }

    pub fn snapshot(&self) -> Vec<LayerResidencyState> {
        self.states
            .iter()
            .map(|a| LayerResidencyState::from_u8(a.load(Ordering::Acquire)))
            .collect()
    }
}

/// Deterministic startup timing telemetry (`ready_streaming_ms`, `ready_full_ms`, `.oflo-idx`
/// warm hit status, and layer residency counts) emitted on `/health`, `/v1/health`, and profiling.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StartupTimingReport {
    pub ready_streaming_ms: f64,
    pub ready_full_ms: f64,
    pub fingerprint_ms: f64,
    pub discover_parse_ms: f64,
    pub warm_index_hit: bool,
    pub bw_cache_hit: bool,
    pub static_prefetch_ms: f64,
    pub lazy_bind_ms: f64,
    pub graph_prewarm_launch_ms: f64,
    pub static_bytes_prefetched: u64,
    pub cold_bytes_deferred: u64,
    pub layers_total: usize,
    pub layers_in_pinned_ram: usize,
    pub layers_in_vram: usize,
}

/// Atomic startup state tracker shared with HTTP `/health` handlers, with per-phase microsecond
/// telemetry and progressive `ready_streaming_us` / `ready_full_us` milestones.
#[derive(Debug, Default)]
pub struct StartupProgress {
    phase: AtomicU8,
    phase_elapsed_us: [AtomicU64; 8],
    ready_streaming_us: AtomicU64,
    ready_full_us: AtomicU64,
    total_startup_us: AtomicU64,
    warm_index_hit: AtomicBool,
}

impl StartupProgress {
    pub fn new() -> Self {
        Self {
            phase: AtomicU8::new(LoadPhase::DiscoveringShards as u8),
            phase_elapsed_us: Default::default(),
            ready_streaming_us: AtomicU64::new(0),
            ready_full_us: AtomicU64::new(0),
            total_startup_us: AtomicU64::new(0),
            warm_index_hit: AtomicBool::new(false),
        }
    }

    pub fn set(&self, phase: LoadPhase) {
        self.phase.store(phase as u8, Ordering::Release);
    }

    pub fn get(&self) -> LoadPhase {
        LoadPhase::from_u8(self.phase.load(Ordering::Acquire))
    }

    pub fn is_ready(&self) -> bool {
        self.get().is_ready()
    }

    pub fn is_fully_ready(&self) -> bool {
        self.get().is_fully_ready()
    }

    /// Records the measured duration in microseconds for a startup phase.
    pub fn record_phase_us(&self, phase: LoadPhase, elapsed_us: u64) {
        let idx = (phase as usize).min(7);
        self.phase_elapsed_us[idx].store(elapsed_us, Ordering::Relaxed);
    }

    /// Returns the last recorded duration in microseconds for `phase`.
    pub fn phase_us(&self, phase: LoadPhase) -> u64 {
        let idx = (phase as usize).min(7);
        self.phase_elapsed_us[idx].load(Ordering::Relaxed)
    }

    pub fn record_ready_streaming_us(&self, elapsed_us: u64) {
        self.ready_streaming_us.store(elapsed_us, Ordering::Release);
    }

    pub fn ready_streaming_us(&self) -> u64 {
        self.ready_streaming_us.load(Ordering::Acquire)
    }

    pub fn record_ready_full_us(&self, elapsed_us: u64) {
        self.ready_full_us.store(elapsed_us, Ordering::Release);
    }

    pub fn ready_full_us(&self) -> u64 {
        self.ready_full_us.load(Ordering::Acquire)
    }

    pub fn set_warm_index_hit(&self, hit: bool) {
        self.warm_index_hit.store(hit, Ordering::Release);
    }

    pub fn warm_index_hit(&self) -> bool {
        self.warm_index_hit.load(Ordering::Acquire)
    }

    /// Records total end-to-end startup duration in microseconds.
    pub fn set_total_startup_us(&self, elapsed_us: u64) {
        self.total_startup_us.store(elapsed_us, Ordering::Relaxed);
    }

    /// Returns total recorded end-to-end startup duration in microseconds.
    pub fn total_startup_us(&self) -> u64 {
        self.total_startup_us.load(Ordering::Relaxed)
    }
}

/// Summary of one discovered GGUF shard file.
#[derive(Debug, Clone)]
pub struct DiscoveredShard {
    pub path: PathBuf,
    pub byte_len: u64,
    pub split_no: u32,
    pub split_count: u32,
    pub tensor_count: u64,
    pub data_offset: u64,
    pub tensors: Vec<GgufTensorMeta>,
}

/// Metadata for a single tensor inside a GGUF shard.
#[derive(Debug, Clone)]
pub struct GgufTensorMeta {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub rel_offset: u64,
    pub shard_idx: usize,
}

/// Parsed multi-shard GGUF model manifest (metadata + ordered shards + tensor index).
#[derive(Debug, Clone)]
pub struct DiscoveredGgufModel {
    pub shards: Vec<DiscoveredShard>,
    pub hyper: ModelHyperParams,
    pub tensor_index: HashMap<String, GgufTensorMeta>,
    pub vocab_tokens: Vec<String>,
    pub tokenizer: Option<GgufTokenizer>,
    pub chat_template: ChatTemplateKind,
    /// Raw embedded GGUF `tokenizer.chat_template` Jinja2 source when present in GGUF metadata
    /// (or restored from `.oflo-idx`), enabling exact `llama.cpp --jinja` prompt parity.
    pub raw_chat_template: Option<String>,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eog_tokens: Vec<u32>,
    pub raw_kv: FxHashMap<String, GgufValue>,
    pub validated_contract: Option<ValidatedModelContract>,
    pub total_bytes: u64,
    /// Optional assigned layer range for distributed `oflo-rpc` workers (`None` = all layers active).
    pub active_layer_range: Option<Range<usize>>,
}

impl DiscoveredGgufModel {
    /// Returns `true` when `layer_idx` falls inside [`Self::active_layer_range`] (or when all
    /// layers are active).
    #[inline]
    pub fn is_layer_active(&self, layer_idx: usize) -> bool {
        match &self.active_layer_range {
            Some(range) => range.contains(&layer_idx),
            None => true,
        }
    }
}

// ============================================================================
// Single-Pass Zero-Copy Mmap GGUF Shard Header Parser
// ============================================================================

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum GgufVal {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrU32(Vec<u32>),
    ArrU64(Vec<u64>),
    ArrI32(Vec<i32>),
    ArrI64(Vec<i64>),
    ArrF32(Vec<f32>),
    ArrBool(Vec<bool>),
    ArrStr(Vec<String>),
    ArrOther,
}

impl GgufVal {
    fn to_gguf_value(&self) -> Option<GgufValue> {
        match self {
            Self::U8(v) => Some(GgufValue::Uint8(*v)),
            Self::I8(v) => Some(GgufValue::Int8(*v)),
            Self::U16(v) => Some(GgufValue::Uint16(*v)),
            Self::I16(v) => Some(GgufValue::Int16(*v)),
            Self::U32(v) => Some(GgufValue::Uint32(*v)),
            Self::I32(v) => Some(GgufValue::Int32(*v)),
            Self::F32(v) => Some(GgufValue::Float32(*v)),
            Self::Bool(v) => Some(GgufValue::Bool(*v)),
            Self::Str(s) => Some(GgufValue::String(s.clone())),
            Self::U64(v) => Some(GgufValue::Uint64(*v)),
            Self::I64(v) => Some(GgufValue::Int64(*v)),
            Self::F64(v) => Some(GgufValue::Float64(*v)),
            Self::ArrU32(v) => Some(GgufValue::Array(
                v.iter().copied().map(GgufValue::Uint32).collect(),
            )),
            Self::ArrU64(v) => Some(GgufValue::Array(
                v.iter().copied().map(GgufValue::Uint64).collect(),
            )),
            Self::ArrI32(v) => Some(GgufValue::Array(
                v.iter().copied().map(GgufValue::Int32).collect(),
            )),
            Self::ArrI64(v) => Some(GgufValue::Array(
                v.iter().copied().map(GgufValue::Int64).collect(),
            )),
            Self::ArrF32(v) => Some(GgufValue::Array(
                v.iter().copied().map(GgufValue::Float32).collect(),
            )),
            Self::ArrBool(v) => Some(GgufValue::Array(
                v.iter().copied().map(GgufValue::Bool).collect(),
            )),
            Self::ArrStr(v) => Some(GgufValue::Array(
                v.iter().cloned().map(GgufValue::String).collect(),
            )),
            Self::ArrOther => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    /// Returns scalar `u64` or maximum non-negative element when stored as a per-layer array
    /// (e.g., Nemotron `attention.head_count_kv` or `feed_forward_length`).
    fn as_u64_or_max(&self) -> Option<u64> {
        if let Some(v) = self.as_u64() {
            return Some(v);
        }
        match self {
            Self::ArrU32(v) => v.iter().copied().max().map(u64::from),
            Self::ArrU64(v) => v.iter().copied().max(),
            Self::ArrI32(v) => v.iter().copied().filter(|&x| x >= 0).max().map(|x| x as u64),
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[inline]
const fn gguf_fixed_elem_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// Returns `true` only for hyperparameter array KV keys actually inspected by `startup.rs`.
/// All other huge arrays (e.g. 248k `tokenizer.ggml.token_type` / `scores` / `merges` when
/// `!load_vocab`) are skipped in O(1) without allocating a single byte!
#[inline]
fn is_hyper_array_key(key: &str) -> bool {
    key.ends_with(".attention.recurrent_layers")
        || key.ends_with(".attention.compress_ratios")
        || key.ends_with(".attention.kv_source_layers")
        || key.ends_with(".attention.indexer.source_layers")
        || key.ends_with(".attention.indexer_source_layers")
        || key.ends_with(".attention.sliding_window_pattern")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".feed_forward_length")
        || key.ends_with(".expert_feed_forward_length")
        || key.ends_with(".swiglu_clamp_exp")
        || key.ends_with(".swiglu_clamp_shexp")
        || key.ends_with(".swiglu_clamp")
        || key.ends_with(".rope.dimension_sections")
        || key.ends_with(".ple.layers")
        || key.ends_with(".ple.layer_multipliers")
        || key.ends_with(".ple.head_offsets")
        || key.ends_with(".ple.head_vocab_sizes")
        || key.ends_with(".engram.layers")
        || key.ends_with(".engram.vocab_primes")
        || key.ends_with(".engram.token_map")
}

#[inline]
fn is_tokenizer_header_key(key: &str) -> bool {
    key.starts_with("tokenizer.") || key == "general.architecture"
}

struct SliceHeaderParser<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceHeaderParser<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn eof() -> String {
        "unexpected EOF parsing GGUF header".to_string()
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(Self::eof)?;
        if end > self.buf.len() {
            return Err(Self::eof());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn skip(&mut self, n: u64) -> Result<(), String> {
        let n_usize = usize::try_from(n).map_err(|_| Self::eof())?;
        let end = self.pos.checked_add(n_usize).ok_or_else(Self::eof)?;
        if end > self.buf.len() {
            return Err(Self::eof());
        }
        self.pos = end;
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_str_borrowed(&mut self) -> Result<&'a str, String> {
        let len = usize::try_from(self.read_u64()?).map_err(|_| Self::eof())?;
        if len > 64 * 1024 * 1024 {
            return Err(format!("GGUF string length {len} exceeds 64 MiB safety cap"));
        }
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 in GGUF key/string: {e}"))
    }

    #[inline]
    fn read_string_lossy(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.read_u64()?).map_err(|_| Self::eof())?;
        if len > 64 * 1024 * 1024 {
            return Err(format!("GGUF string length {len} exceeds 64 MiB safety cap"));
        }
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_value(&mut self, vtype: u32) -> Result<(), String> {
        if let Some(sz) = gguf_fixed_elem_size(vtype) {
            return self.skip(sz);
        }
        match vtype {
            8 => {
                let len = self.read_u64()?;
                self.skip(len)
            }
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if let Some(sz) = gguf_fixed_elem_size(elem_type) {
                    let bytes = count.checked_mul(sz).ok_or_else(Self::eof)?;
                    self.skip(bytes)
                } else if elem_type == 8 {
                    let buf = self.buf;
                    let buf_len = buf.len();
                    let mut p = self.pos;
                    for _ in 0..count {
                        if p + 8 > buf_len {
                            return Err(Self::eof());
                        }
                        let slen = u64::from_le_bytes([
                            buf[p],
                            buf[p + 1],
                            buf[p + 2],
                            buf[p + 3],
                            buf[p + 4],
                            buf[p + 5],
                            buf[p + 6],
                            buf[p + 7],
                        ]);
                        let slen_usize = usize::try_from(slen).map_err(|_| Self::eof())?;
                        p += 8;
                        if slen_usize > buf_len - p {
                            return Err(Self::eof());
                        }
                        p += slen_usize;
                    }
                    self.pos = p;
                    Ok(())
                } else {
                    for _ in 0..count {
                        self.skip_value(elem_type)?;
                    }
                    Ok(())
                }
            }
            other => Err(format!("unknown GGUF KV value type {other}")),
        }
    }

    fn read_gguf_value_full(&mut self, vtype: u32, depth: usize) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::Uint8(self.read_u8()?)),
            1 => Ok(GgufValue::Int8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::Uint16(self.read_u16()?)),
            3 => Ok(GgufValue::Int16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::Uint32(self.read_u32()?)),
            5 => Ok(GgufValue::Int32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::Float32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string_lossy()?)),
            10 => Ok(GgufValue::Uint64(self.read_u64()?)),
            11 => Ok(GgufValue::Int64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::Float64(f64::from_bits(self.read_u64()?))),
            9 => {
                if depth >= 4 {
                    return Err("GGUF nested array depth exceeded safety cap (4)".to_string());
                }
                let elem_type = self.read_u32()?;
                let count_u64 = self.read_u64()?;
                if count_u64 > 16_777_216 {
                    return Err(format!(
                        "GGUF array length {count_u64} exceeds 16M safety cap"
                    ));
                }
                let count = count_u64 as usize;
                let mut elems = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    elems.push(self.read_gguf_value_full(elem_type, depth + 1)?);
                }
                Ok(GgufValue::Array(elems))
            }
            other => Err(format!("unknown GGUF KV value type {other}")),
        }
    }

    fn read_hyper_value(&mut self, vtype: u32, keep_array: bool) -> Result<GgufVal, String> {
        match vtype {
            0 => Ok(GgufVal::U8(self.read_u8()?)),
            1 => Ok(GgufVal::I8(self.read_u8()? as i8)),
            2 => Ok(GgufVal::U16(self.read_u16()?)),
            3 => Ok(GgufVal::I16(self.read_u16()? as i16)),
            4 => Ok(GgufVal::U32(self.read_u32()?)),
            5 => Ok(GgufVal::I32(self.read_u32()? as i32)),
            6 => Ok(GgufVal::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufVal::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufVal::Str(self.read_string_lossy()?)),
            10 => Ok(GgufVal::U64(self.read_u64()?)),
            11 => Ok(GgufVal::I64(self.read_u64()? as i64)),
            12 => Ok(GgufVal::F64(f64::from_bits(self.read_u64()?))),
            9 => {
                if !keep_array {
                    // Rewind 0 bytes: handle array skip directly!
                    let elem_type = self.read_u32()?;
                    let count = self.read_u64()?;
                    if let Some(sz) = gguf_fixed_elem_size(elem_type) {
                        let bytes = count.checked_mul(sz).ok_or_else(Self::eof)?;
                        self.skip(bytes)?;
                    } else if elem_type == 8 {
                        let buf = self.buf;
                        let buf_len = buf.len();
                        let mut p = self.pos;
                        for _ in 0..count {
                            if p + 8 > buf_len {
                                return Err(Self::eof());
                            }
                            let slen = u64::from_le_bytes([
                                buf[p],
                                buf[p + 1],
                                buf[p + 2],
                                buf[p + 3],
                                buf[p + 4],
                                buf[p + 5],
                                buf[p + 6],
                                buf[p + 7],
                            ]);
                            let slen_usize = usize::try_from(slen).map_err(|_| Self::eof())?;
                            p += 8;
                            if slen_usize > buf_len - p {
                                return Err(Self::eof());
                            }
                            p += slen_usize;
                        }
                        self.pos = p;
                    } else {
                        for _ in 0..count {
                            self.skip_value(elem_type)?;
                        }
                    }
                    return Ok(GgufVal::ArrOther);
                }

                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                match elem_type {
                    4 => {
                        let mut v = Vec::with_capacity(count.min(4096));
                        for _ in 0..count {
                            v.push(self.read_u32()?);
                        }
                        Ok(GgufVal::ArrU32(v))
                    }
                    5 => {
                        let mut v = Vec::with_capacity(count.min(4096));
                        for _ in 0..count {
                            v.push(self.read_u32()? as i32);
                        }
                        Ok(GgufVal::ArrI32(v))
                    }
                    6 => {
                        let mut v = Vec::with_capacity(count.min(4096));
                        for _ in 0..count {
                            v.push(f32::from_bits(self.read_u32()?));
                        }
                        Ok(GgufVal::ArrF32(v))
                    }
                    7 => {
                        let mut v = Vec::with_capacity(count.min(4096));
                        for _ in 0..count {
                            v.push(self.read_u8()? != 0);
                        }
                        Ok(GgufVal::ArrBool(v))
                    }
                    10 => {
                        let mut v = Vec::with_capacity(count.min(4096));
                        for _ in 0..count {
                            v.push(self.read_u64()?);
                        }
                        Ok(GgufVal::ArrU64(v))
                    }
                    11 => {
                        let mut v = Vec::with_capacity(count.min(4096));
                        for _ in 0..count {
                            v.push(self.read_u64()? as i64);
                        }
                        Ok(GgufVal::ArrI64(v))
                    }
                    8 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_string_lossy()?);
                        }
                        Ok(GgufVal::ArrStr(v))
                    }
                    other => {
                        for _ in 0..count {
                            self.skip_value(other)?;
                        }
                        Ok(GgufVal::ArrOther)
                    }
                }
            }
            other => Err(format!("unknown GGUF KV value type {other}")),
        }
    }
}

fn gguf_value_to_val_full(v: &GgufValue) -> GgufVal {
    match v {
        GgufValue::Uint8(x) => GgufVal::U8(*x),
        GgufValue::Int8(x) => GgufVal::I8(*x),
        GgufValue::Uint16(x) => GgufVal::U16(*x),
        GgufValue::Int16(x) => GgufVal::I16(*x),
        GgufValue::Uint32(x) => GgufVal::U32(*x),
        GgufValue::Int32(x) => GgufVal::I32(*x),
        GgufValue::Float32(x) => GgufVal::F32(*x),
        GgufValue::Bool(x) => GgufVal::Bool(*x),
        GgufValue::String(s) => GgufVal::Str(s.clone()),
        GgufValue::Uint64(x) => GgufVal::U64(*x),
        GgufValue::Int64(x) => GgufVal::I64(*x),
        GgufValue::Float64(x) => GgufVal::F64(*x),
        GgufValue::Array(arr) => match arr.first() {
            Some(GgufValue::Uint32(_)) => GgufVal::ArrU32(
                arr.iter()
                    .filter_map(|e| e.as_u32())
                    .collect(),
            ),
            Some(GgufValue::Uint64(_)) => GgufVal::ArrU64(
                arr.iter()
                    .filter_map(|e| e.as_u64())
                    .collect(),
            ),
            Some(GgufValue::Int32(_)) => GgufVal::ArrI32(
                arr.iter()
                    .filter_map(|e| e.as_i64().map(|x| x as i32))
                    .collect(),
            ),
            Some(GgufValue::Int64(_)) => GgufVal::ArrI64(
                arr.iter()
                    .filter_map(|e| e.as_i64())
                    .collect(),
            ),
            Some(GgufValue::Float32(_)) => GgufVal::ArrF32(
                arr.iter()
                    .filter_map(|e| e.as_f32())
                    .collect(),
            ),
            Some(GgufValue::Bool(_)) => GgufVal::ArrBool(
                arr.iter()
                    .filter_map(|e| e.as_bool())
                    .collect(),
            ),
            Some(GgufValue::String(_)) => GgufVal::ArrStr(
                arr.iter()
                    .filter_map(|e| e.as_str().map(ToString::to_string))
                    .collect(),
            ),
            _ => GgufVal::ArrOther,
        },
    }
}

fn gguf_value_to_val_scalar(v: &GgufValue) -> Option<GgufVal> {
    match v {
        GgufValue::Uint8(x) => Some(GgufVal::U8(*x)),
        GgufValue::Int8(x) => Some(GgufVal::I8(*x)),
        GgufValue::Uint16(x) => Some(GgufVal::U16(*x)),
        GgufValue::Int16(x) => Some(GgufVal::I16(*x)),
        GgufValue::Uint32(x) => Some(GgufVal::U32(*x)),
        GgufValue::Int32(x) => Some(GgufVal::I32(*x)),
        GgufValue::Float32(x) => Some(GgufVal::F32(*x)),
        GgufValue::Bool(x) => Some(GgufVal::Bool(*x)),
        GgufValue::String(s) => Some(GgufVal::Str(s.clone())),
        GgufValue::Uint64(x) => Some(GgufVal::U64(*x)),
        GgufValue::Int64(x) => Some(GgufVal::I64(*x)),
        GgufValue::Float64(x) => Some(GgufVal::F64(*x)),
        GgufValue::Array(_) => None,
    }
}

struct ParsedShardBundle {
    shard: DiscoveredShard,
    kvs: HashMap<String, GgufVal>,
    tokenizer_header: Option<GgufHeader>,
}

fn parse_shard_from_slice(
    path: &Path,
    file_len: u64,
    slice: &[u8],
    load_vocab: bool,
) -> Result<ParsedShardBundle, String> {
    let mut p = SliceHeaderParser::new(slice);
    let magic = p.read_u32()?;
    if magic != GGUF_MAGIC {
        return Err(format!("{} is not a GGUF file", path.display()));
    }
    let ver = p.read_u32()?;
    if !(2..=3).contains(&ver) {
        return Err(format!("unsupported GGUF version {ver} in {}", path.display()));
    }
    let tensor_count = p.read_u64()?;
    if tensor_count > 1_000_000 {
        return Err(format!(
            "GGUF tensor_count {tensor_count} exceeds safety cap in {}",
            path.display()
        ));
    }
    let kv_count = p.read_u64()?;
    if kv_count > 1_000_000 {
        return Err(format!(
            "GGUF kv_count {kv_count} exceeds safety cap in {}",
            path.display()
        ));
    }

    let mut kvs = HashMap::with_capacity((kv_count as usize).min(256));
    let mut tok_meta: FxHashMap<String, GgufValue> = FxHashMap::default();
    let mut has_tok_tokens = false;

    for _ in 0..kv_count {
        let key_str = p.read_str_borrowed()?;
        let vtype = p.read_u32()?;

        if load_vocab && is_tokenizer_header_key(key_str) {
            let full_val = p.read_gguf_value_full(vtype, 0)?;
            if key_str == "tokenizer.ggml.tokens" {
                has_tok_tokens = true;
            }
            if let Some(scalar) = gguf_value_to_val_scalar(&full_val) {
                kvs.insert(key_str.to_string(), scalar);
            }
            tok_meta.insert(key_str.to_string(), full_val);
            continue;
        }

        if vtype == 9 && !is_hyper_array_key(key_str) {
            let _ = p.read_hyper_value(9, false)?;
            continue;
        }

        let key_owned = key_str.to_string();
        let val = p.read_hyper_value(vtype, true)?;
        kvs.insert(key_owned, val);
    }

    let mut tensors = Vec::with_capacity((tensor_count as usize).min(4096));
    for _ in 0..tensor_count {
        let name = p.read_string_lossy()?;
        let n_dims_u32 = p.read_u32()?;
        if n_dims_u32 > 16 {
            return Err(format!(
                "GGUF tensor '{name}' n_dims {n_dims_u32} exceeds safety cap (16)"
            ));
        }
        let n_dims = n_dims_u32 as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(p.read_u64()?);
        }
        let ggml_type = p.read_u32()?;
        let rel_offset = p.read_u64()?;
        tensors.push(GgufTensorMeta {
            name,
            dims,
            ggml_type,
            rel_offset,
            shard_idx: 0,
        });
    }

    let alignment = kvs
        .get("general.alignment")
        .and_then(GgufVal::as_u64)
        .unwrap_or(GGUF_DEFAULT_ALIGNMENT)
        .max(1);
    let data_offset = (p.pos as u64).div_ceil(alignment) * alignment;

    let split_no = kvs
        .get("split.no")
        .and_then(GgufVal::as_u64)
        .unwrap_or(0) as u32;
    let split_count = kvs
        .get("split.count")
        .and_then(GgufVal::as_u64)
        .unwrap_or(1) as u32;

    let tokenizer_header = if load_vocab && has_tok_tokens {
        Some(GgufHeader {
            version: ver,
            alignment,
            data_offset,
            metadata: tok_meta,
            tensors: Vec::new(),
        })
    } else {
        None
    };

    Ok(ParsedShardBundle {
        shard: DiscoveredShard {
            path: path.to_path_buf(),
            byte_len: file_len,
            split_no,
            split_count,
            tensor_count,
            data_offset,
            tensors,
        },
        kvs,
        tokenizer_header,
    })
}

fn read_u8_stream<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}

fn read_u16_stream<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32_stream<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_stream<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string_stream<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64_stream(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(format!("GGUF string length {len} exceeds 64 MiB safety cap"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_value_stream<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<(), String> {
    if let Some(sz) = gguf_fixed_elem_size(vtype) {
        r.seek(SeekFrom::Current(sz as i64))
            .map_err(|e| e.to_string())?;
        return Ok(());
    }
    match vtype {
        8 => {
            let len = read_u64_stream(r)?;
            r.seek(SeekFrom::Current(len as i64))
                .map_err(|e| e.to_string())?;
            Ok(())
        }
        9 => {
            let elem_type = read_u32_stream(r)?;
            let count = read_u64_stream(r)?;
            if let Some(sz) = gguf_fixed_elem_size(elem_type) {
                let bytes = count
                    .checked_mul(sz)
                    .ok_or_else(|| "GGUF array skip overflow".to_string())?;
                r.seek(SeekFrom::Current(bytes as i64))
                    .map_err(|e| e.to_string())?;
            } else if elem_type == 8 {
                for _ in 0..count {
                    let len = read_u64_stream(r)?;
                    r.seek(SeekFrom::Current(len as i64))
                        .map_err(|e| e.to_string())?;
                }
            } else {
                for _ in 0..count {
                    skip_gguf_value_stream(r, elem_type)?;
                }
            }
            Ok(())
        }
        other => Err(format!("unknown GGUF KV value type {other}")),
    }
}

fn read_gguf_value_stream<R: Read + Seek>(
    r: &mut R,
    vtype: u32,
    keep_array: bool,
) -> Result<GgufVal, String> {
    match vtype {
        0 => Ok(GgufVal::U8(read_u8_stream(r)?)),
        1 => Ok(GgufVal::I8(read_u8_stream(r)? as i8)),
        2 => Ok(GgufVal::U16(read_u16_stream(r)?)),
        3 => Ok(GgufVal::I16(read_u16_stream(r)? as i16)),
        4 => Ok(GgufVal::U32(read_u32_stream(r)?)),
        5 => Ok(GgufVal::I32(read_u32_stream(r)? as i32)),
        6 => Ok(GgufVal::F32(f32::from_bits(read_u32_stream(r)?))),
        7 => Ok(GgufVal::Bool(read_u8_stream(r)? != 0)),
        8 => Ok(GgufVal::Str(read_gguf_string_stream(r)?)),
        10 => Ok(GgufVal::U64(read_u64_stream(r)?)),
        11 => Ok(GgufVal::I64(read_u64_stream(r)? as i64)),
        12 => Ok(GgufVal::F64(f64::from_bits(read_u64_stream(r)?))),
        9 => {
            if !keep_array {
                let elem_type = read_u32_stream(r)?;
                let count = read_u64_stream(r)?;
                if let Some(sz) = gguf_fixed_elem_size(elem_type) {
                    let bytes = count
                        .checked_mul(sz)
                        .ok_or_else(|| "GGUF array skip overflow".to_string())?;
                    r.seek(SeekFrom::Current(bytes as i64))
                        .map_err(|e| e.to_string())?;
                } else if elem_type == 8 {
                    for _ in 0..count {
                        let len = read_u64_stream(r)?;
                        r.seek(SeekFrom::Current(len as i64))
                            .map_err(|e| e.to_string())?;
                    }
                } else {
                    for _ in 0..count {
                        skip_gguf_value_stream(r, elem_type)?;
                    }
                }
                return Ok(GgufVal::ArrOther);
            }
            let elem_type = read_u32_stream(r)?;
            let count = read_u64_stream(r)? as usize;
            match elem_type {
                4 => {
                    let mut v = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        v.push(read_u32_stream(r)?);
                    }
                    Ok(GgufVal::ArrU32(v))
                }
                5 => {
                    let mut v = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        v.push(read_u32_stream(r)? as i32);
                    }
                    Ok(GgufVal::ArrI32(v))
                }
                6 => {
                    let mut v = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        v.push(f32::from_bits(read_u32_stream(r)?));
                    }
                    Ok(GgufVal::ArrF32(v))
                }
                7 => {
                    let mut v = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        v.push(read_u8_stream(r)? != 0);
                    }
                    Ok(GgufVal::ArrBool(v))
                }
                10 => {
                    let mut v = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        v.push(read_u64_stream(r)?);
                    }
                    Ok(GgufVal::ArrU64(v))
                }
                11 => {
                    let mut v = Vec::with_capacity(count.min(4096));
                    for _ in 0..count {
                        v.push(read_u64_stream(r)? as i64);
                    }
                    Ok(GgufVal::ArrI64(v))
                }
                8 => {
                    let mut v = Vec::with_capacity(count);
                    for _ in 0..count {
                        v.push(read_gguf_string_stream(r)?);
                    }
                    Ok(GgufVal::ArrStr(v))
                }
                other => {
                    for _ in 0..count {
                        skip_gguf_value_stream(r, other)?;
                    }
                    Ok(GgufVal::ArrOther)
                }
            }
        }
        other => Err(format!("unknown GGUF KV value type {other}")),
    }
}

fn parse_single_shard_streaming(
    path: &Path,
    file_len: u64,
    load_vocab: bool,
) -> Result<ParsedShardBundle, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut r = BufReader::with_capacity(256 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GGUF" {
        return Err(format!("{} is not a GGUF file", path.display()));
    }
    let ver = read_u32_stream(&mut r)?;
    if !(2..=3).contains(&ver) {
        return Err(format!("unsupported GGUF version {ver} in {}", path.display()));
    }
    let tensor_count = read_u64_stream(&mut r)?;
    let kv_count = read_u64_stream(&mut r)?;

    let mut kvs = HashMap::with_capacity((kv_count as usize).min(256));
    let mut has_tok_tokens = false;
    for _ in 0..kv_count {
        let key = read_gguf_string_stream(&mut r)?;
        let vtype = read_u32_stream(&mut r)?;
        if key == "tokenizer.ggml.tokens" {
            has_tok_tokens = true;
        }
        let keep_arr =
            is_hyper_array_key(&key) || (load_vocab && key == "tokenizer.ggml.tokens");
        let val = read_gguf_value_stream(&mut r, vtype, keep_arr)?;
        if keep_arr || vtype != 9 {
            kvs.insert(key, val);
        }
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = read_gguf_string_stream(&mut r)?;
        let n_dims = read_u32_stream(&mut r)? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(read_u64_stream(&mut r)?);
        }
        let ggml_type = read_u32_stream(&mut r)?;
        let rel_offset = read_u64_stream(&mut r)?;
        tensors.push(GgufTensorMeta {
            name,
            dims,
            ggml_type,
            rel_offset,
            shard_idx: 0,
        });
    }

    let alignment = kvs
        .get("general.alignment")
        .and_then(GgufVal::as_u64)
        .unwrap_or(GGUF_DEFAULT_ALIGNMENT)
        .max(1);
    let pos = r.stream_position().map_err(|e| e.to_string())?;
    let data_offset = pos.div_ceil(alignment) * alignment;

    let split_no = kvs
        .get("split.no")
        .and_then(GgufVal::as_u64)
        .unwrap_or(0) as u32;
    let split_count = kvs
        .get("split.count")
        .and_then(GgufVal::as_u64)
        .unwrap_or(1) as u32;

    let tokenizer_header = if load_vocab && has_tok_tokens {
        GgufHeader::from_file(path).ok()
    } else {
        None
    };

    Ok(ParsedShardBundle {
        shard: DiscoveredShard {
            path: path.to_path_buf(),
            byte_len: file_len,
            split_no,
            split_count,
            tensor_count,
            data_offset,
            tensors,
        },
        kvs,
        tokenizer_header,
    })
}

fn parse_single_shard(path: &Path, load_vocab: bool) -> Result<ParsedShardBundle, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    if file_len > 0 {
        let win_len = (file_len as usize).min(HEADER_MMAP_WINDOW_BYTES);
        if let Ok(win) = ReadOnlyMmapWindow::map_range(&file, file_len, 0, win_len) {
            match parse_shard_from_slice(path, file_len, win.as_slice(), load_vocab) {
                Ok(parsed) => return Ok(parsed),
                Err(_) if file_len > HEADER_MMAP_WINDOW_BYTES as u64 => {
                    // Header exceeded the 32 MiB initial mmap window; fall back to streaming.
                }
                Err(e) => return Err(e),
            }
        }
    }
    parse_single_shard_streaming(path, file_len, load_vocab)
}

fn is_incomplete_download_artifact(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "part" | "tmp" | "partial" | "download" | "crdownload"
            )
        })
        .unwrap_or(false)
}

fn is_gguf_file(path: &Path) -> bool {
    if is_incomplete_download_artifact(path) {
        return false;
    }
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

/// Discovers and validates all GGUF shards in parallel over read-only memory-mapped header
/// windows (supporting single files, `-00001-of-0000N.gguf` splits, and content-addressed
/// `sha256-*` blob directories) and extracts [`ModelHyperParams`] + optional [`GgufTokenizer`]
/// in a single pass.
///
/// Enforces strict multi-shard completeness (`split.count`, contiguous `0..split_count`, zero
/// missing/duplicate shards, non-zero tensor coverage, and `split.tensors.count` consistency)
/// BEFORE `ContractValidator::validate`, failing fast with [`OFLO_CLI_ERR_INCOMPLETE_SHARDS`].
pub fn discover_and_parse_gguf(
    input_path: &Path,
    load_vocab: bool,
) -> Result<DiscoveredGgufModel, String> {
    discover_and_parse_gguf_for_layers(input_path, load_vocab, None)
}

/// Same as [`discover_and_parse_gguf`], recording an optional `active_layer_range` so distributed
/// `oflo-rpc` workers can load/prefetch ONLY their assigned transformer layers while still
/// producing the identical SHA-256 `ValidatedModelContract::contract_digest` as the coordinator.
pub fn discover_and_parse_gguf_for_layers(
    input_path: &Path,
    load_vocab: bool,
    active_layer_range: Option<Range<usize>>,
) -> Result<DiscoveredGgufModel, String> {
    let (discovered, _) = discover_and_parse_gguf_for_layers_internal(
        input_path,
        load_vocab,
        active_layer_range,
        false,
    )?;
    Ok(discovered)
}

fn discover_and_parse_gguf_for_layers_internal(
    input_path: &Path,
    load_vocab: bool,
    active_layer_range: Option<Range<usize>>,
    capture_warm_tok_state: bool,
) -> Result<(DiscoveredGgufModel, Option<WarmTokenizerState>), String> {
    let mut candidate_paths = Vec::new();
    let mut pre_parsed_first: Option<ParsedShardBundle> = None;

    if input_path.is_dir() {
        let entries = fs::read_dir(input_path)
            .map_err(|e| format!("read_dir {}: {e}", input_path.display()))?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && is_gguf_file(&p) {
                candidate_paths.push(p);
            }
        }
    } else if input_path.is_file() {
        // Parse the requested shard ONCE and reuse its result instead of re-parsing!
        let first = parse_single_shard(input_path, load_vocab)?;
        if first.shard.split_count > 1 {
            if let Some(parent) = input_path.parent() {
                if let Ok(entries) = fs::read_dir(parent) {
                    let fname = input_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("");
                    let split_prefix = fname
                        .rfind("-of-")
                        .filter(|&pos| pos >= 6)
                        .map(|pos| &fname[..pos - 6]);
                    let mut all_siblings = Vec::new();
                    let mut prefix_siblings = Vec::new();
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if p != input_path && p.is_file() && is_gguf_file(&p) {
                            if let Some(pfx) = split_prefix {
                                let ename = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                                if ename.starts_with(pfx) && ename.contains("-of-") {
                                    prefix_siblings.push(p.clone());
                                }
                            }
                            all_siblings.push(p);
                        }
                    }
                    candidate_paths = if !prefix_siblings.is_empty() {
                        prefix_siblings
                    } else {
                        all_siblings
                    };
                }
            }
        }
        pre_parsed_first = Some(first);
    } else {
        return Err(format!("model path does not exist: {}", input_path.display()));
    }

    if candidate_paths.is_empty() && pre_parsed_first.is_none() {
        return Err(format!(
            "no valid GGUF files found under {}",
            input_path.display()
        ));
    }

    // Parse remaining shards in parallel across threads!
    let mut parsed: Vec<ParsedShardBundle> = if candidate_paths.len() <= 1 {
        let mut out = Vec::with_capacity(candidate_paths.len() + usize::from(pre_parsed_first.is_some()));
        if let Some(first) = pre_parsed_first {
            out.push(first);
        }
        for p in &candidate_paths {
            out.push(parse_single_shard(p, load_vocab)?);
        }
        out
    } else {
        let results: Vec<Result<ParsedShardBundle, String>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(candidate_paths.len());
            for p in &candidate_paths {
                handles.push(scope.spawn(move || parse_single_shard(p, load_vocab)));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("shard parser thread panicked".to_string()))
                })
                .collect()
        });
        let mut out = Vec::with_capacity(results.len() + usize::from(pre_parsed_first.is_some()));
        if let Some(first) = pre_parsed_first {
            out.push(first);
        }
        for res in results {
            out.push(res?);
        }
        out
    };

    parsed.sort_by_key(|b| b.shard.split_no);

    // Enforce strict multi-shard completeness BEFORE merging or ContractValidator::validate!
    // Prevents incomplete 1-of-5 or 4-of-5 caches (e.g. DeepSeek-V4.1) from crash-looping on
    // downstream `missing required tensor` errors.
    let expected_total_tensors = parsed
        .iter()
        .find_map(|b| b.kvs.get("split.tensors.count").and_then(GgufVal::as_u64));
    let shard_descriptors: Vec<ShardDescriptor> = parsed
        .iter()
        .map(|b| ShardDescriptor {
            path: b.shard.path.clone(),
            byte_len: b.shard.byte_len,
            split_no: b.shard.split_no,
            split_count: b.shard.split_count,
            tensor_count: b.shard.tensor_count,
            expected_total_tensors,
        })
        .collect();
    let shard_completeness = validate_shard_descriptors(&shard_descriptors);
    if !matches!(shard_completeness, ShardSetCompleteness::Complete { .. }) {
        return Err(shard_completeness
            .format_structured_error(input_path)
            .unwrap_or_else(|| {
                format!(
                    "{OFLO_CLI_ERR_INCOMPLETE_SHARDS}: incomplete GGUF shard set at '{}'",
                    input_path.display()
                )
            }));
    }

    let total_tensors: usize = parsed.iter().map(|b| b.shard.tensors.len()).sum();
    let mut merged_kvs: HashMap<String, GgufVal> = HashMap::with_capacity(128);
    let mut shards = Vec::with_capacity(parsed.len());
    let mut tensor_index = HashMap::with_capacity(total_tensors);
    let mut total_bytes = 0u64;
    let mut tok_header_opt: Option<GgufHeader> = None;

    for (shard_idx, mut bundle) in parsed.into_iter().enumerate() {
        total_bytes = total_bytes.saturating_add(bundle.shard.byte_len);
        for (k, v) in bundle.kvs {
            merged_kvs.entry(k).or_insert(v);
        }
        if tok_header_opt.is_none() && bundle.tokenizer_header.is_some() {
            tok_header_opt = bundle.tokenizer_header;
        }
        for t in &mut bundle.shard.tensors {
            t.shard_idx = shard_idx;
            tensor_index.insert(t.name.clone(), t.clone());
        }
        shards.push(bundle.shard);
    }

    // Build tokenizer & chat template directly from the single-pass `tok_header_opt` (ZERO second
    // file open, ZERO duplicate 11 MiB GGUF header re-parse, ZERO 248k-String vocab clone!).
    let (tokenizer, chat_template, raw_chat_template, mut vocab_tokens, warm_tok_state) =
        if load_vocab {
            if let Some(mut hdr) = tok_header_opt {
                let tmpl = ChatTemplateKind::detect_from_header(&hdr);
                let raw_tmpl = hdr
                    .get_str("tokenizer.chat_template")
                    .map(ToString::to_string);
                let tok = GgufTokenizer::from_gguf_header(&hdr).ok();
                let warm_ts = if capture_warm_tok_state {
                    WarmTokenizerState::from_gguf_header(&hdr, tok.as_ref())
                } else {
                    None
                };
                let vocab = if let Some(GgufValue::Array(arr)) =
                    hdr.metadata.remove("tokenizer.ggml.tokens")
                {
                    arr.into_iter()
                        .map(|v| match v {
                            GgufValue::String(s) => s,
                            _ => String::new(),
                        })
                        .collect()
                } else if let Some(ref t) = tok {
                    t.vocab.clone()
                } else {
                    Vec::new()
                };
                (tok, tmpl, raw_tmpl, vocab, warm_ts)
            } else {
                (None, ChatTemplateKind::ChatMl, None, Vec::new(), None)
            }
        } else {
            (None, ChatTemplateKind::ChatMl, None, Vec::new(), None)
        };

    if vocab_tokens.is_empty() {
        if let Some(GgufVal::ArrStr(v)) = merged_kvs.remove("tokenizer.ggml.tokens") {
            vocab_tokens = v;
        }
    }

    let discovered = finalize_discovered_from_parts(
        shards,
        tensor_index,
        merged_kvs,
        vocab_tokens,
        tokenizer,
        chat_template,
        raw_chat_template,
        total_bytes,
        active_layer_range,
    )?;
    Ok((discovered, warm_tok_state))
}

/// Constructs a binary [`WarmIndex`] sidecar from a discovered model and optional tokenizer state.
pub fn build_warm_index_from_discovered(
    fast_shard_fingerprint: [u8; 32],
    discovered: &DiscoveredGgufModel,
    tokenizer_state: Option<WarmTokenizerState>,
) -> WarmIndex {
    let shards: Vec<WarmDiscoveredShard> = discovered
        .shards
        .iter()
        .map(|s| WarmDiscoveredShard {
            path: s.path.clone(),
            byte_len: s.byte_len,
            split_no: s.split_no,
            split_count: s.split_count,
            tensor_count: s.tensor_count,
            data_offset: s.data_offset,
        })
        .collect();

    let mut tensors = Vec::with_capacity(discovered.tensor_index.len());
    for s in &discovered.shards {
        for t in &s.tensors {
            tensors.push(WarmTensorEntry {
                name: t.name.clone(),
                dims: t.dims.clone(),
                ggml_type: t.ggml_type,
                rel_offset: t.rel_offset,
                shard_idx: t.shard_idx as u32,
            });
        }
    }

    WarmIndex::new(
        fast_shard_fingerprint,
        shards,
        tensors,
        discovered.raw_kv.clone(),
        discovered.chat_template,
        discovered.bos_token_id,
        discovered.eos_token_id,
        discovered.eog_tokens.clone(),
        discovered.vocab_tokens.clone(),
        tokenizer_state,
    )
}

/// Restores a complete [`DiscoveredGgufModel`] directly from a verified `.oflo-idx` [`WarmIndex`]
/// without re-reading or re-parsing any GGUF shard headers on disk.
pub fn discovered_from_warm_index(
    warm_idx: &WarmIndex,
    load_vocab: bool,
    active_layer_range: Option<Range<usize>>,
) -> Result<DiscoveredGgufModel, String> {
    let mut shards: Vec<DiscoveredShard> = warm_idx
        .shards
        .iter()
        .map(|s| DiscoveredShard {
            path: s.path.clone(),
            byte_len: s.byte_len,
            split_no: s.split_no,
            split_count: s.split_count,
            tensor_count: s.tensor_count,
            data_offset: s.data_offset,
            tensors: Vec::with_capacity(s.tensor_count as usize),
        })
        .collect();
    let total_bytes: u64 = shards
        .iter()
        .fold(0u64, |acc, s| acc.saturating_add(s.byte_len));

    let mut tensor_index = HashMap::with_capacity(warm_idx.tensors.len());
    for t in &warm_idx.tensors {
        let sidx = t.shard_idx as usize;
        let meta = GgufTensorMeta {
            name: t.name.clone(),
            dims: t.dims.clone(),
            ggml_type: t.ggml_type,
            rel_offset: t.rel_offset,
            shard_idx: sidx,
        };
        if let Some(shard) = shards.get_mut(sidx) {
            shard.tensors.push(meta.clone());
        }
        tensor_index.insert(t.name.clone(), meta);
    }

    let mut merged_kvs: HashMap<String, GgufVal> = HashMap::with_capacity(warm_idx.metadata.len());
    for (k, v) in &warm_idx.metadata {
        merged_kvs.insert(k.clone(), gguf_value_to_val_full(v));
    }

    let (tokenizer, vocab_tokens) = if load_vocab {
        let tok = warm_idx
            .build_tokenizer()
            .map_err(|e| format!("rebuild tokenizer from warm_index: {e}"))?;
        let vocab = if !warm_idx.vocab_tokens.is_empty() {
            warm_idx.vocab_tokens.clone()
        } else if let Some(ref t) = tok {
            t.vocab.clone()
        } else {
            Vec::new()
        };
        (tok, vocab)
    } else {
        (None, Vec::new())
    };

    let raw_chat_template = warm_idx
        .tokenizer_state
        .as_ref()
        .and_then(|ts| ts.chat_template_raw.clone())
        .or_else(|| {
            warm_idx
                .metadata
                .get("tokenizer.chat_template")
                .and_then(GgufValue::as_str)
                .map(ToString::to_string)
        });

    let mut discovered = finalize_discovered_from_parts(
        shards,
        tensor_index,
        merged_kvs,
        vocab_tokens,
        tokenizer,
        warm_idx.chat_template,
        raw_chat_template,
        total_bytes,
        active_layer_range,
    )?;
    discovered.bos_token_id = warm_idx.bos_token_id;
    discovered.eos_token_id = warm_idx.eos_token_id;
    for &t in &warm_idx.eog_tokens {
        if !discovered.eog_tokens.contains(&t) {
            discovered.eog_tokens.push(t);
        }
    }
    Ok(discovered)
}

#[allow(clippy::too_many_arguments)]
fn finalize_discovered_from_parts(
    shards: Vec<DiscoveredShard>,
    tensor_index: HashMap<String, GgufTensorMeta>,
    merged_kvs: HashMap<String, GgufVal>,
    vocab_tokens: Vec<String>,
    tokenizer: Option<GgufTokenizer>,
    chat_template: ChatTemplateKind,
    raw_chat_template: Option<String>,
    total_bytes: u64,
    active_layer_range: Option<Range<usize>>,
) -> Result<DiscoveredGgufModel, String> {
    let raw_chat_template = raw_chat_template.or_else(|| {
        merged_kvs
            .get("tokenizer.chat_template")
            .and_then(GgufVal::as_str)
            .map(ToString::to_string)
    });

    let raw_arch = merged_kvs
        .get("general.architecture")
        .and_then(GgufVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("llama")
        .to_string();
    let prefixes = oflo_gguf::arch_metadata_prefixes(&raw_arch);
    let model_name = merged_kvs
        .get("general.name")
        .and_then(GgufVal::as_str)
        .unwrap_or(&raw_arch)
        .to_string();

    let kv_val = |suffix: &str| -> Option<&GgufVal> {
        for pfx in &prefixes {
            if let Some(v) = merged_kvs.get(&format!("{pfx}.{suffix}")) {
                return Some(v);
            }
        }
        None
    };
    let kv_u64_opt = |suffix: &str| -> Option<usize> {
        kv_val(suffix)
            .and_then(GgufVal::as_u64_or_max)
            .map(|v| v as usize)
    };
    let kv_first_u64_opt = |suffixes: &[&str]| -> Option<usize> {
        for pfx in &prefixes {
            for &suffix in suffixes {
                if let Some(v) = merged_kvs
                    .get(&format!("{pfx}.{suffix}"))
                    .and_then(GgufVal::as_u64_or_max)
                {
                    return Some(v as usize);
                }
            }
        }
        None
    };
    let kv_u64 = |suffix: &str, default: u64| -> usize {
        kv_u64_opt(suffix).unwrap_or(default as usize)
    };
    let kv_f32_opt = |suffix: &str| -> Option<f32> { kv_val(suffix).and_then(GgufVal::as_f32) };
    let kv_f32 = |suffix: &str, default: f32| -> f32 { kv_f32_opt(suffix).unwrap_or(default) };

    let explicit_block_count = kv_u64_opt("block_count").unwrap_or(0);
    let explicit_embedding_length = kv_u64_opt("embedding_length").unwrap_or(0);
    let explicit_head_count = kv_u64_opt("attention.head_count").unwrap_or(0);
    let explicit_rope_dim = kv_u64_opt("rope.dimension_count").unwrap_or(0);
    let key_length_mla = kv_u64_opt("attention.key_length_mla").unwrap_or(0);
    let value_length_mla = kv_u64_opt("attention.value_length_mla").unwrap_or(0);
    let raw_kv_lora_rank = kv_u64_opt("attention.kv_lora_rank").unwrap_or(0);
    let kv_lora_rank = if raw_kv_lora_rank > 0 {
        raw_kv_lora_rank
    } else if value_length_mla > 0 {
        value_length_mla
    } else if key_length_mla > 0 {
        if explicit_rope_dim > 0 && key_length_mla > explicit_rope_dim {
            key_length_mla - explicit_rope_dim
        } else if key_length_mla > 64 {
            key_length_mla - 64
        } else {
            key_length_mla
        }
    } else {
        0
    };
    let q_lora_rank = kv_u64_opt("attention.q_lora_rank").unwrap_or(0);
    let expert_count = kv_u64_opt("expert_count").unwrap_or(0);

    let recurrent_layers = match kv_val("attention.recurrent_layers") {
        Some(GgufVal::ArrBool(v)) => v.clone(),
        _ => Vec::new(),
    };
    let has_qk_norm_tensors = tensor_index
        .keys()
        .any(|k| k.ends_with(".attn_q_norm.weight") || k.ends_with(".attn_k_norm.weight"));

    let arch_hints = GgufArchHints {
        block_count: explicit_block_count,
        embedding_length: explicit_embedding_length,
        head_count: explicit_head_count,
        expert_count,
        kv_lora_rank,
        has_recurrent_layers: recurrent_layers.iter().any(|&b| b),
        has_qk_norm_tensors,
    };
    let arch = ModelArchKind::from_gguf_arch_with_hints(&raw_arch, arch_hints)?;

    let block_count = if explicit_block_count > 0 {
        explicit_block_count
    } else {
        1
    };
    let nextn = kv_first_u64_opt(&[
        "nextn_predict_layers",
        "num_nextn_predict_layers",
        "mtp_layers",
        "mtp_num_hidden_layers",
    ])
    .unwrap_or(0);
    let backbone_blocks = block_count.saturating_sub(nextn).max(1);
    let embedding_length = if explicit_embedding_length > 0 {
        explicit_embedding_length
    } else {
        2048
    };
    let head_count = if explicit_head_count > 0 {
        explicit_head_count
    } else {
        16
    };
    let head_count_kv = kv_u64_opt("attention.head_count_kv")
        .filter(|&v| v > 0)
        .unwrap_or(head_count);
    let default_hd = (embedding_length / head_count).max(1);
    let key_length = kv_u64_opt("attention.key_length")
        .filter(|&v| v > 0)
        .or_else(|| (key_length_mla > 0).then_some(key_length_mla))
        .unwrap_or(default_hd);
    let value_length = kv_u64_opt("attention.value_length")
        .filter(|&v| v > 0)
        .or_else(|| (value_length_mla > 0).then_some(value_length_mla))
        .unwrap_or(key_length);

    let vocab_size = if !vocab_tokens.is_empty() {
        vocab_tokens.len()
    } else if let Some(embd) = tensor_index.get("token_embd.weight") {
        embd.dims.get(1).copied().unwrap_or(32_000) as usize
    } else {
        kv_u64("vocab_size", 32_000)
    };

    let bos_token_id = merged_kvs
        .get("tokenizer.ggml.bos_token_id")
        .and_then(GgufVal::as_u64)
        .unwrap_or(1) as u32;
    let eos_token_id = merged_kvs
        .get("tokenizer.ggml.eos_token_id")
        .and_then(GgufVal::as_u64)
        .unwrap_or(2) as u32;

    let compress_ratios = match kv_val("attention.compress_ratios") {
        Some(GgufVal::ArrU32(v)) => v.clone(),
        Some(GgufVal::ArrI32(v)) => v.iter().map(|&x| x.max(0) as u32).collect(),
        _ => Vec::new(),
    };
    let mut rope_sections = [0u32; 4];
    if let Some(GgufVal::ArrI32(v)) = kv_val("rope.dimension_sections") {
        for (i, &x) in v.iter().take(4).enumerate() {
            rope_sections[i] = x.max(0) as u32;
        }
    } else if let Some(GgufVal::ArrU32(v)) = kv_val("rope.dimension_sections") {
        for (i, &x) in v.iter().take(4).enumerate() {
            rope_sections[i] = x;
        }
    }

    let hc_count = kv_u64("hyper_connection.count", 0) as u32;
    let hyper_connection = if hc_count > 1 {
        Some(HyperConnSpec {
            count: hc_count,
            low_rank: kv_u64("hyper_connection.low_rank", 256) as u32,
        })
    } else {
        None
    };

    let ple_layers = match kv_val("ple.layers") {
        Some(GgufVal::ArrU32(v)) => v.clone(),
        Some(GgufVal::ArrI32(v)) => v.iter().map(|&x| x.max(0) as u32).collect(),
        _ => Vec::new(),
    };
    let ple = if !ple_layers.is_empty() {
        let to_u64_vec = |suffix: &str| -> Vec<u64> {
            match kv_val(suffix) {
                Some(GgufVal::ArrU64(v)) => v.clone(),
                Some(GgufVal::ArrU32(v)) => v.iter().map(|&x| x as u64).collect(),
                Some(GgufVal::ArrI32(v)) => v.iter().map(|&x| x.max(0) as u64).collect(),
                _ => Vec::new(),
            }
        };
        Some(PleSpec {
            layers: ple_layers,
            ngram_size: kv_u64("ple.ngram_size", 3) as u32,
            heads_per_ngram: kv_u64("ple.heads_per_ngram", 8) as u32,
            conv_kernel: kv_u64("ple.conv_kernel", 4) as u32,
            embd_dim: kv_u64("embedding_length_per_layer_input", 128) as u32,
            eos_token_id: kv_u64("ple.eos_token_id", eos_token_id as u64) as u32,
            image_token_id: kv_u64("ple.image_token_id", 0) as u32,
            layer_multipliers: to_u64_vec("ple.layer_multipliers"),
            head_offsets: to_u64_vec("ple.head_offsets"),
            head_vocab_sizes: to_u64_vec("ple.head_vocab_sizes"),
        })
    } else {
        None
    };

    let engram_layers = match kv_val("engram.layers") {
        Some(GgufVal::ArrU32(v)) => v.clone(),
        Some(GgufVal::ArrI32(v)) => v.iter().map(|&x| x.max(0) as u32).collect(),
        _ => Vec::new(),
    };
    let engram = if !engram_layers.is_empty() {
        let vocab_primes = match kv_val("engram.vocab_primes") {
            Some(GgufVal::ArrU64(v)) => v.clone(),
            Some(GgufVal::ArrU32(v)) => v.iter().map(|&x| x as u64).collect(),
            Some(GgufVal::ArrI32(v)) => v.iter().map(|&x| x.max(0) as u64).collect(),
            _ => Vec::new(),
        };
        Some(EngramSpec {
            layers: engram_layers,
            ngram_size: kv_u64("engram.ngram_size", 3) as u32,
            num_heads: kv_u64("engram.num_heads", 8) as u32,
            table_dim: kv_u64("engram.dim", 128) as u32,
            vocab_primes,
        })
    } else {
        None
    };

    let feed_forward_length = kv_u64("feed_forward_length", embedding_length as u64 * 4);
    let expert_ffn_length = kv_u64("expert_feed_forward_length", 0);
    let expert_shared_count = kv_first_u64_opt(&[
        "expert_shared_count",
        "shared_expert_count",
        "num_shared_experts",
    ])
    .unwrap_or(0);
    let shared_ffn_length = kv_u64_opt("expert_shared_feed_forward_length")
        .filter(|&v| v > 0)
        .unwrap_or_else(|| {
            if expert_shared_count > 0 {
                let unit = if expert_ffn_length > 0 {
                    expert_ffn_length
                } else {
                    feed_forward_length
                };
                expert_shared_count.saturating_mul(unit)
            } else {
                0
            }
        });
    let rope_dim = if explicit_rope_dim > 0 {
        explicit_rope_dim
    } else if kv_lora_rank > 0 && key_length_mla > kv_lora_rank {
        key_length_mla - kv_lora_rank
    } else {
        key_length
    };
    let rms_eps = kv_f32_opt("attention.layer_norm_rms_epsilon")
        .or_else(|| kv_f32_opt("attention.layer_norm_epsilon"))
        .unwrap_or(1e-6);
    let indexer_head_count =
        kv_first_u64_opt(&["attention.indexer.head_count", "indexer.head_count"]).unwrap_or(0);
    let indexer_key_length =
        kv_first_u64_opt(&["attention.indexer.key_length", "indexer.key_length"]).unwrap_or(0);
    let indexer_top_k =
        kv_first_u64_opt(&["attention.indexer.top_k", "indexer.top_k"]).unwrap_or(0);

    let hyper = ModelHyperParams {
        arch,
        raw_arch_name: raw_arch.clone(),
        model_name,
        vocab_size,
        block_count,
        backbone_blocks,
        nextn_predict_layers: nextn,
        context_length: kv_u64("context_length", 32_768),
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        feed_forward_length,
        expert_count,
        expert_used_count: kv_u64("expert_used_count", 0),
        expert_ffn_length,
        shared_ffn_length,
        rope_dim,
        rope_freq_base: kv_f32("rope.freq_base", 10_000.0),
        rope_sections,
        rms_eps,
        ssm_conv_kernel: kv_u64("ssm.conv_kernel", 4),
        ssm_state_size: kv_u64("ssm.state_size", 128),
        ssm_group_count: kv_u64("ssm.group_count", 16),
        ssm_time_step_rank: kv_u64("ssm.time_step_rank", 32),
        ssm_inner_size: kv_u64("ssm.inner_size", 4096),
        recurrent_layers,
        full_attention_interval: kv_u64("full_attention_interval", 4),
        indexer_head_count,
        indexer_key_length,
        indexer_top_k,
        compress_ratios,
        kv_lora_rank,
        q_lora_rank,
        leading_dense_blocks: kv_u64("leading_dense_block_count", 0),
        hyper_connection,
        ple,
        engram,
    };

    // Collect full EOG token ID set (eos, eot, tokenizer eog_token_ids_u32)
    let mut eog_tokens: Vec<u32> = if let Some(ref tok) = tokenizer {
        tok.eog_token_ids_u32()
    } else {
        vec![eos_token_id]
    };
    if !eog_tokens.contains(&eos_token_id) {
        eog_tokens.push(eos_token_id);
    }
    if let Some(eot) = merged_kvs
        .get("tokenizer.ggml.eot_token_id")
        .and_then(GgufVal::as_u64)
        .map(|v| v as u32)
    {
        if !eog_tokens.contains(&eot) {
            eog_tokens.push(eot);
        }
    }

    // Build canonical `raw_kv` and `GgufModelMeta` for fail-loud `ContractValidator::validate`
    let mut raw_kv: FxHashMap<String, GgufValue> = FxHashMap::default();
    for (k, v) in &merged_kvs {
        if let Some(gv) = v.to_gguf_value() {
            raw_kv.insert(k.clone(), gv);
        }
    }
    let synthetic_header = GgufHeader {
        version: 3,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: shards.first().map_or(0, |s| s.data_offset),
        metadata: raw_kv.clone(),
        tensors: Vec::new(),
    };
    let gguf_meta = synthetic_header.model_meta();

    // Validate contract for all non-Qwen4Exp models that carry real tensor weight payloads
    // (Qwen4Exp keeps its bit-exact untouched GPU/MTP path; header-only synthetic fixtures skip).
    let has_real_weights = tensor_index.contains_key("token_embd.weight")
        && shards
            .iter()
            .any(|s| s.byte_len > s.data_offset);
    let validated_contract = if has_real_weights && arch != ModelArchKind::Qwen4Exp {
        let contract = ContractValidator::validate_with_hints(
            ContractValidationInput {
                meta: &gguf_meta,
                raw_kv: &raw_kv,
                tensor_index: &tensor_index,
                eog_tokens: &eog_tokens,
                backend_quant_caps: oflo_cpu::cpu_quant_capability_mask(),
            },
            Some(arch_hints),
        )
        .map_err(|e| format!("GGUF model contract validation failed for '{raw_arch}': {e}"))?;
        Some(contract)
    } else {
        None
    };

    let normalized_layer_range = if let Some(range) = active_layer_range {
        let start = range.start.min(hyper.block_count);
        let end = range.end.min(hyper.block_count);
        if start >= end {
            return Err(format!(
                "invalid active_layer_range {:?} for model with {} block(s)",
                range, hyper.block_count
            ));
        }
        Some(start..end)
    } else {
        None
    };

    Ok(DiscoveredGgufModel {
        shards,
        hyper,
        tensor_index,
        vocab_tokens,
        tokenizer,
        chat_template,
        raw_chat_template,
        bos_token_id,
        eos_token_id,
        eog_tokens,
        raw_kv,
        validated_contract,
        total_bytes,
        active_layer_range: normalized_layer_range,
    })
}

// ============================================================================
// Warm Startup Acceleration Architecture:
//   1. Tensor Tier Classification (StaticHot vs LazyColdExpert vs LazyVerbatimLookup)
//   2. Parallel Static-Weight Prefetch (MmapPageWarm & HeapCopy with work-stealing)
//   3. Lazy Cold-Tier Binding (< 1 ms manifest, 0 startup I/O on MoE experts & PLE)
//   4. Optional Async CUDA Graph Pre-Warm (non-blocking background bucket capture)
// ============================================================================

/// Startup placement tier determining whether a tensor is prefetched eagerly at startup or
/// bound lazily for on-demand Tier-2/Tier-3 execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupTensorTier {
    /// Static backbone weights (attention, DeltaNet SSM, HC, routers, shared experts, norms,
    /// `output.weight`) prefetched in parallel during startup.
    StaticHot,
    /// Routed MoE expert weight packs (`ffn_*_exps.weight` or per-expert slices): bound lazily
    /// in `< 1 ms` with 0 startup disk I/O.
    LazyColdExpert,
    /// Huge verbatim row-lookup tables (`per_layer_token_embd.weight` 11.52 GB PLE Shard 1,
    /// `token_embd.weight`, `engram*`): bound lazily via DirectIO / positioned row reads.
    LazyVerbatimLookup,
    /// Optional Multi-Token Prediction (`blk.{>=backbone_blocks}.*`) tensors deferred when MTP
    /// preloading is disabled.
    LazyDeferredMtp,
}

fn parse_blk_layer_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (num, _) = rest.split_once('.')?;
    num.parse::<usize>().ok()
}

fn is_routed_expert_tensor_name(name: &str) -> bool {
    if name.ends_with("ffn_gate_exps.weight")
        || name.ends_with("ffn_up_exps.weight")
        || name.ends_with("ffn_down_exps.weight")
        || (name.contains("ffn_") && name.contains("_exps"))
    {
        return true;
    }
    // Also recognize unfused per-expert naming `blk.{l}.ffn_{gate,up,down}.{e}.weight`.
    for pat in [".ffn_gate.", ".ffn_up.", ".ffn_down."] {
        if let Some(pos) = name.find(pat) {
            let tail = &name[pos + pat.len()..];
            if let Some(id_str) = tail.strip_suffix(".weight") {
                if !id_str.is_empty() && id_str.bytes().all(|b| b.is_ascii_digit()) {
                    return true;
                }
            }
        }
    }
    false
}

/// Classifies a GGUF / `.oflo-bw` tensor into eager static prefetch vs lazy cold-tier binding.
///
/// Guarantees `token_embd`, `per_layer_token_embd`, `engram*`, and `ffn_*_exps` stay strictly
/// lazy (`0 ms` boot I/O).
pub fn classify_tensor_tier(
    name: &str,
    backbone_blocks: usize,
    preload_mtp: bool,
) -> StartupTensorTier {
    if oflo_bw::is_verbatim_lookup_tensor(name)
        || name == "token_embd.weight"
        || name == "per_layer_token_embd.weight"
        || name.starts_with("engram")
        || name.contains(".engram")
    {
        return StartupTensorTier::LazyVerbatimLookup;
    }
    if !preload_mtp {
        if let Some(layer_idx) = parse_blk_layer_index(name) {
            if layer_idx >= backbone_blocks {
                return StartupTensorTier::LazyDeferredMtp;
            }
        }
    }
    if is_routed_expert_tensor_name(name) {
        return StartupTensorTier::LazyColdExpert;
    }
    StartupTensorTier::StaticHot
}

/// Strategy used by [`WarmStartupLoader`] to prefetch `StaticHot` backbone tensors in parallel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticPrefetchMode {
    /// Zero-copy OS page-cache prefetch (`PrefetchVirtualMemory` + parallel 4 KiB page-stride
    /// touch over read-only mmap windows): warms all static backbone pages into physical RAM
    /// with zero duplicate heap allocation.
    MmapPageWarm,
    /// Parallel work-stealing copy of all `StaticHot` tensors into owned `Arc<Vec<u8>>` host
    /// buffers (ready for immediate GPU H2D DMA / CPU GEMV).
    HeapCopy,
}

/// One eagerly prefetched static weight tensor (populated in [`StaticPrefetchMode::HeapCopy`]).
#[derive(Debug, Clone)]
pub struct PrefetchedTensorEntry {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub quant: Option<QuantFormat>,
    pub layout: RepackLayout,
    pub bytes: Arc<Vec<u8>>,
}

/// Output of the parallel static-weight prefetch stage.
#[derive(Debug, Clone)]
pub struct PrefetchedStaticWeights {
    pub mode: StaticPrefetchMode,
    pub from_oflo_bw: bool,
    pub tensor_count: usize,
    pub bytes_prefetched: u64,
    pub pages_warmed: u64,
    pub crc_verified_tensors: usize,
    pub elapsed_us: u64,
    pub buffers: HashMap<String, PrefetchedTensorEntry>,
}

impl PrefetchedStaticWeights {
    /// Effective aggregate prefetch bandwidth in GB/s.
    pub fn throughput_gb_s(&self) -> f64 {
        if self.elapsed_us == 0 {
            return 0.0;
        }
        (self.bytes_prefetched as f64) / ((self.elapsed_us as f64) * 1e-6) / 1e9
    }
}

/// Lazy binding descriptor for one routed MoE expert `(layer_idx, expert_idx)`.
#[derive(Debug)]
pub struct LazyExpertBinding {
    pub layer_idx: u16,
    pub expert_idx: u16,
    pub is_oflo_bw_slab: bool,
    pub gate_span: TensorFileSpan,
    pub up_span: Option<TensorFileSpan>,
    pub down_span: Option<TensorFileSpan>,
    pub total_bytes: u64,
    pub gate_quant: Option<QuantFormat>,
    pub down_quant: Option<QuantFormat>,
    pub materialized_hits: AtomicU64,
}

/// Lazy binding descriptor for a verbatim row-lookup table (`per_layer_token_embd.weight`,
/// `token_embd.weight`, `engram*`).
pub struct LazyLookupBinding {
    pub name: String,
    pub shard_path: PathBuf,
    pub span: TensorFileSpan,
    pub rows: u64,
    pub cols: u64,
    pub row_bytes: u64,
    pub quant: Option<QuantFormat>,
    direct_reader: OnceLock<Option<Arc<NvmeDirectReader>>>,
    materialized_rows: AtomicU64,
}

impl LazyLookupBinding {
    /// Number of rows materialized on demand from this lookup table since startup.
    pub fn materialized_rows(&self) -> u64 {
        self.materialized_rows.load(Ordering::Relaxed)
    }
}

/// Lightweight cold-tier binding manifest built in `< 1 ms` with ZERO startup disk reads on
/// routed MoE experts or verbatim PLE/Engram lookup tables.
pub struct LazyColdTierManifest {
    bw_file: Option<Arc<OfloBwFile>>,
    shard_files: Vec<Arc<File>>,
    pub experts: Vec<LazyExpertBinding>,
    expert_index: FxHashMap<(u16, u16), usize>,
    pub lookups: HashMap<String, LazyLookupBinding>,
    pub deferred_expert_bytes: u64,
    pub deferred_lookup_bytes: u64,
    pub deferred_mtp_bytes: u64,
    pub bind_elapsed_us: u64,
    materialized_expert_ops: AtomicU64,
    materialized_bytes: AtomicU64,
}

impl LazyColdTierManifest {
    /// Total cold-tier bytes lazily bound without being read at startup.
    #[inline]
    pub fn total_deferred_bytes(&self) -> u64 {
        self.deferred_expert_bytes
            .saturating_add(self.deferred_lookup_bytes)
            .saturating_add(self.deferred_mtp_bytes)
    }

    #[inline]
    pub fn expert_binding(&self, layer_idx: u16, expert_idx: u16) -> Option<&LazyExpertBinding> {
        let &idx = self.expert_index.get(&(layer_idx, expert_idx))?;
        self.experts.get(idx)
    }

    #[inline]
    pub fn materialized_expert_ops(&self) -> u64 {
        self.materialized_expert_ops.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn materialized_bytes(&self) -> u64 {
        self.materialized_bytes.load(Ordering::Relaxed)
    }

    /// Materializes a single routed expert `(layer_idx, expert_idx)` on demand from either the
    /// cached `.oflo-bw` 4 KiB slab or the underlying GGUF shard spans.
    pub fn read_expert_slab(
        &self,
        layer_idx: u16,
        expert_idx: u16,
        verify_crc: bool,
    ) -> Result<Vec<u8>, String> {
        let binding = self
            .expert_binding(layer_idx, expert_idx)
            .ok_or_else(|| format!("lazy expert L{layer_idx} E{expert_idx} not bound"))?;
        let out = if binding.is_oflo_bw_slab {
            let bw = self
                .bw_file
                .as_ref()
                .ok_or_else(|| "missing OfloBwFile handle for lazy slab".to_string())?;
            bw.read_expert_slab(ExpertKey::new(layer_idx, expert_idx), verify_crc)
                .map_err(|e| format!("read .oflo-bw slab L{layer_idx} E{expert_idx}: {e}"))?
        } else {
            let mut buf = vec![0u8; binding.total_bytes as usize];
            let mut off = 0usize;
            for sp in [Some(binding.gate_span), binding.up_span, binding.down_span]
                .into_iter()
                .flatten()
            {
                let file = self
                    .shard_files
                    .get(sp.file_id as usize)
                    .ok_or_else(|| format!("invalid shard file_id {}", sp.file_id))?;
                let len = sp.byte_len as usize;
                read_exact_at_file(file, sp.byte_offset, &mut buf[off..off + len])?;
                off += len;
            }
            buf
        };
        binding.materialized_hits.fetch_add(1, Ordering::Relaxed);
        self.materialized_expert_ops.fetch_add(1, Ordering::Relaxed);
        self.materialized_bytes
            .fetch_add(out.len() as u64, Ordering::Relaxed);
        Ok(out)
    }

    /// Lazily reads one raw quantized row from a bound verbatim lookup table
    /// (e.g. `per_layer_token_embd.weight` on Qwen4 Shard 1).
    pub fn read_lookup_row(&self, tensor_name: &str, row_idx: u64) -> Result<Vec<u8>, String> {
        let binding = self
            .lookups
            .get(tensor_name)
            .ok_or_else(|| format!("lazy lookup table '{tensor_name}' not bound"))?;
        if row_idx >= binding.rows {
            return Err(format!(
                "row_idx {row_idx} >= rows {} for '{tensor_name}'",
                binding.rows
            ));
        }
        let byte_off = binding
            .span
            .byte_offset
            .saturating_add(row_idx.saturating_mul(binding.row_bytes));
        let row_len = binding.row_bytes as usize;

        // Lazily initialize Win11 IoRing / OVERLAPPED DirectIO reader on first lookup for large
        // shard tables (>= 1 MiB); fall back cleanly to positioned File read for tiny fixtures.
        let bytes = if binding.span.byte_len >= 1024 * 1024 {
            let reader_opt = binding
                .direct_reader
                .get_or_init(|| NvmeDirectReader::open(&binding.shard_path, 32).ok().map(Arc::new));
            if let Some(reader) = reader_opt {
                reader
                    .read_logical_span(TensorFileSpan::new(
                        binding.span.file_id,
                        byte_off,
                        binding.row_bytes,
                    ))
                    .map_err(|e| format!("DirectIO read '{tensor_name}' row {row_idx}: {e}"))?
            } else {
                let file = self
                    .shard_files
                    .get(binding.span.file_id as usize)
                    .ok_or_else(|| format!("invalid shard file_id {}", binding.span.file_id))?;
                let mut buf = vec![0u8; row_len];
                read_exact_at_file(file, byte_off, &mut buf)?;
                buf
            }
        } else {
            let file = self
                .shard_files
                .get(binding.span.file_id as usize)
                .ok_or_else(|| format!("invalid shard file_id {}", binding.span.file_id))?;
            let mut buf = vec![0u8; row_len];
            read_exact_at_file(file, byte_off, &mut buf)?;
            buf
        };

        binding.materialized_rows.fetch_add(1, Ordering::Relaxed);
        self.materialized_bytes
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(bytes)
    }
}

// ============================================================================
// Optional Async CUDA Graph Pre-Warm (`oflo-cuda` Driver API)
// ============================================================================

/// Configuration for optional async CUDA Graph & kernel library pre-warming during startup.
#[derive(Debug, Clone)]
pub struct GraphPrewarmConfig {
    pub enabled: bool,
    /// When `true` (default), executes CUDA fatbin loading & bucket graph capture on a
    /// non-blocking background thread so `/health` reaches `LoadPhase::Ready` immediately.
    pub async_background: bool,
    /// Decode / speculative batch buckets to warm (default `[1, 2, 4, 8]`).
    pub batch_buckets: Vec<u32>,
    /// Target CUDA device ordinal (default `0`).
    pub device_index: i32,
    /// Optional bounded foreground wait (ms) when `async_background == true` (`0` = non-blocking).
    pub foreground_wait_ms: u64,
}

impl Default for GraphPrewarmConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            async_background: true,
            batch_buckets: vec![1, 2, 4, 8],
            device_index: 0,
            foreground_wait_ms: 0,
        }
    }
}

/// Atomic lifecycle state of [`GraphPrewarmHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum GraphPrewarmState {
    Pending = 0,
    Warming = 1,
    Completed = 2,
    Skipped = 3,
    Failed = 4,
}

impl GraphPrewarmState {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Pending,
            1 => Self::Warming,
            2 => Self::Completed,
            3 => Self::Skipped,
            _ => Self::Failed,
        }
    }
}

/// Summary produced when an async or synchronous CUDA Graph pre-warm finishes.
#[derive(Debug, Clone)]
pub struct GraphPrewarmReport {
    pub state: GraphPrewarmState,
    pub cuda_available: bool,
    pub buckets_warmed: Vec<u32>,
    pub nodes_captured: usize,
    pub elapsed_us: u64,
    pub detail: String,
}

struct GraphPrewarmShared {
    state: AtomicU8,
    done: AtomicBool,
    warmed_bucket_mask: AtomicU32,
    elapsed_us: AtomicU64,
}

/// Non-blocking handle to an in-flight (or completed) CUDA Graph pre-warm task.
pub struct GraphPrewarmHandle {
    shared: Arc<GraphPrewarmShared>,
    join_handle: Option<JoinHandle<GraphPrewarmReport>>,
    completed_report: Option<GraphPrewarmReport>,
}

impl GraphPrewarmHandle {
    #[inline]
    pub fn state(&self) -> GraphPrewarmState {
        GraphPrewarmState::from_u8(self.shared.state.load(Ordering::Acquire))
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.shared.done.load(Ordering::Acquire)
    }

    #[inline]
    pub fn warmed_bucket_mask(&self) -> u32 {
        self.shared.warmed_bucket_mask.load(Ordering::Acquire)
    }

    #[inline]
    pub fn elapsed_us(&self) -> u64 {
        self.shared.elapsed_us.load(Ordering::Acquire)
    }

    /// Waits for the background CUDA Graph pre-warm to finish and returns its report.
    pub fn wait(mut self) -> GraphPrewarmReport {
        if let Some(report) = self.completed_report.take() {
            return report;
        }
        if let Some(handle) = self.join_handle.take() {
            return handle.join().unwrap_or_else(|_| GraphPrewarmReport {
                state: GraphPrewarmState::Failed,
                cuda_available: false,
                buckets_warmed: Vec::new(),
                nodes_captured: 0,
                elapsed_us: self.elapsed_us(),
                detail: "CUDA Graph pre-warm thread panicked".to_string(),
            });
        }
        GraphPrewarmReport {
            state: self.state(),
            cuda_available: false,
            buckets_warmed: Vec::new(),
            nodes_captured: 0,
            elapsed_us: self.elapsed_us(),
            detail: "pre-warm handle already consumed".to_string(),
        }
    }
}

/// Runs real `oflo-cuda` Driver API kernel-library load + bucketed CUDA Graph capture/instantiation
/// (`m in {1, 2, 4, 8}`) on tiny scratch buffers (`<= 16 KiB` VRAM, 0 WDDM spill) so driver
/// fatbin JIT/load & graph allocator pools are hot before the first decode token arrives.
fn execute_cuda_graph_prewarm(
    cfg: &GraphPrewarmConfig,
    shared: &GraphPrewarmShared,
) -> GraphPrewarmReport {
    let t0 = Instant::now();
    shared
        .state
        .store(GraphPrewarmState::Warming as u8, Ordering::Release);

    let ctx = match CudaContext::new(cfg.device_index) {
        Ok(c) => c,
        Err(e) => {
            let us = t0.elapsed().as_micros() as u64;
            shared.elapsed_us.store(us, Ordering::Release);
            shared
                .state
                .store(GraphPrewarmState::Skipped as u8, Ordering::Release);
            shared.done.store(true, Ordering::Release);
            return GraphPrewarmReport {
                state: GraphPrewarmState::Skipped,
                cuda_available: false,
                buckets_warmed: Vec::new(),
                nodes_captured: 0,
                elapsed_us: us,
                detail: format!("CUDA unavailable ({e}); skipped graph pre-warm"),
            };
        }
    };

    let lib = match KernelLibrary::load_default(Arc::clone(&ctx)) {
        Ok(l) => l,
        Err(e) => {
            let us = t0.elapsed().as_micros() as u64;
            shared.elapsed_us.store(us, Ordering::Release);
            shared
                .state
                .store(GraphPrewarmState::Skipped as u8, Ordering::Release);
            shared.done.store(true, Ordering::Release);
            return GraphPrewarmReport {
                state: GraphPrewarmState::Skipped,
                cuda_available: true,
                buckets_warmed: Vec::new(),
                nodes_captured: 0,
                elapsed_us: us,
                detail: format!("CUDA fatbins unavailable ({e}); context warmed"),
            };
        }
    };

    let disp = KernelDispatcher::new(Arc::clone(&ctx), lib);
    let stream = match CudaStream::new(Arc::clone(&ctx)) {
        Ok(s) => s,
        Err(e) => {
            let us = t0.elapsed().as_micros() as u64;
            shared.elapsed_us.store(us, Ordering::Release);
            shared
                .state
                .store(GraphPrewarmState::Failed as u8, Ordering::Release);
            shared.done.store(true, Ordering::Release);
            return GraphPrewarmReport {
                state: GraphPrewarmState::Failed,
                cuda_available: true,
                buckets_warmed: Vec::new(),
                nodes_captured: 0,
                elapsed_us: us,
                detail: format!("CudaStream::new failed: {e}"),
            };
        }
    };

    // Tiny 4 KiB scratch buffers (1024 f32s) -> negligible VRAM, 0 MiB WDDM spill.
    let n_elems = 1024usize;
    let zeros = vec![0.0_f32; n_elems];
    let (Ok(d_a), Ok(d_b), Ok(d_out)) = (
        CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &zeros),
        CudaDeviceBuffer::from_slice_sync(Arc::clone(&ctx), &zeros),
        CudaDeviceBuffer::alloc(Arc::clone(&ctx), n_elems * 4),
    ) else {
        let us = t0.elapsed().as_micros() as u64;
        shared.elapsed_us.store(us, Ordering::Release);
        shared
            .state
            .store(GraphPrewarmState::Failed as u8, Ordering::Release);
        shared.done.store(true, Ordering::Release);
        return GraphPrewarmReport {
            state: GraphPrewarmState::Failed,
            cuda_available: true,
            buckets_warmed: Vec::new(),
            nodes_captured: 0,
            elapsed_us: us,
            detail: "failed allocating 4 KiB graph pre-warm scratch".to_string(),
        };
    };

    let cache = CudaGraphBucketCache::new();
    let mut warmed = Vec::with_capacity(cfg.batch_buckets.len());
    let mut total_nodes = 0usize;
    let mut mask = 0u32;

    for (idx, &bucket_m) in cfg.batch_buckets.iter().enumerate() {
        let m = bucket_m.max(1);
        let elem_count = (m as usize * 128).min(n_elems) as u32;
        let key = GraphBucketKey {
            plan_id: 0x0F10_57A7,
            batch_m: m,
        };
        match cache.get_or_capture(key, &stream, || {
            // SAFETY: `d_a`, `d_b`, `d_out` are valid device buffers of `n_elems >= elem_count` f32s.
            unsafe {
                disp.smoke_vector_add(
                    stream.raw(),
                    d_a.dev_ptr(),
                    d_b.dev_ptr(),
                    d_out.dev_ptr(),
                    elem_count,
                )
            }
        }) {
            Ok(graph) => {
                total_nodes += graph.node_count();
                let _ = graph.launch(&stream);
                warmed.push(m);
                if idx < 32 {
                    mask |= 1u32 << idx;
                    shared.warmed_bucket_mask.store(mask, Ordering::Release);
                }
            }
            Err(_) => break,
        }
    }
    let _ = stream.synchronize();

    let us = t0.elapsed().as_micros() as u64;
    shared.elapsed_us.store(us, Ordering::Release);
    let final_state = if !warmed.is_empty() || cfg.batch_buckets.is_empty() {
        GraphPrewarmState::Completed
    } else {
        GraphPrewarmState::Failed
    };
    shared.state.store(final_state as u8, Ordering::Release);
    shared.done.store(true, Ordering::Release);

    GraphPrewarmReport {
        state: final_state,
        cuda_available: true,
        buckets_warmed: warmed,
        nodes_captured: total_nodes,
        elapsed_us: us,
        detail: format!("pre-warmed {} CUDA Graph bucket(s)", cfg.batch_buckets.len()),
    }
}

/// Launches optional synchronous or asynchronous CUDA Graph pre-warming.
pub fn spawn_cuda_graph_prewarm(cfg: GraphPrewarmConfig) -> Option<GraphPrewarmHandle> {
    if !cfg.enabled {
        return None;
    }
    let shared = Arc::new(GraphPrewarmShared {
        state: AtomicU8::new(GraphPrewarmState::Pending as u8),
        done: AtomicBool::new(false),
        warmed_bucket_mask: AtomicU32::new(0),
        elapsed_us: AtomicU64::new(0),
    });

    if !cfg.async_background {
        let report = execute_cuda_graph_prewarm(&cfg, &shared);
        return Some(GraphPrewarmHandle {
            shared,
            join_handle: None,
            completed_report: Some(report),
        });
    }

    let wait_ms = cfg.foreground_wait_ms;
    let shared_bg = Arc::clone(&shared);
    let join_handle = std::thread::Builder::new()
        .name("oflo-graph-prewarm".to_string())
        .spawn(move || execute_cuda_graph_prewarm(&cfg, &shared_bg))
        .ok();

    if wait_ms > 0 {
        let deadline = Instant::now() + Duration::from_millis(wait_ms);
        while !shared.done.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    Some(GraphPrewarmHandle {
        shared,
        join_handle,
        completed_report: None,
    })
}

// ============================================================================
// End-to-End Warm Startup Loader (`WarmStartupLoader`)
// ============================================================================

/// Configuration for [`WarmStartupLoader::load`].
#[derive(Debug, Clone)]
pub struct WarmStartupConfig {
    /// Directory storing versioned binary `<fast_fingerprint>.oflo-idx` sidecar caches.
    /// Defaults to [`resolve_default_warm_index_dir()`] (zero hardcoded machine paths).
    pub warm_index_dir: Option<PathBuf>,
    /// Directory storing content-addressed `.oflo-bw` warm cache artifacts (if any).
    pub bw_cache_dir: Option<PathBuf>,
    /// Target Blackwell / Ampere SM track for `.oflo-bw` cache selection.
    pub target_track: TargetSmTrack,
    /// Number of payload spot-checks during `< 5 ms` `.oflo-bw` warm validation (`0` = header +
    /// full directory SSE4.2 CRC32C only; `2` = directory CRC + 2 sampled payloads).
    pub bw_spot_check_count: usize,
    /// When `true` and no valid `.oflo-bw` exists, atomically builds one before continuing.
    /// Defaults to `false` so startup falls back immediately to parallel GGUF mmap loading.
    pub build_bw_cache_on_miss: bool,
    /// When `true`, also runs optional full-file cryptographic SHA-256 verification over all
    /// shards (disabled on the `< 5 ms` warm path).
    pub verify_full_sha256: bool,
    /// Whether to parse & build the full BPE/SPM tokenizer during discovery.
    pub load_vocab: bool,
    /// Whether to include `blk.{>=backbone}` MTP weights in static prefetch.
    pub preload_mtp: bool,
    /// Static weight prefetch strategy (`MmapPageWarm` or `HeapCopy`).
    pub static_prefetch_mode: StaticPrefetchMode,
    /// Verify per-tensor CRC32C during `.oflo-bw` static `HeapCopy` prefetch.
    pub verify_static_crc: bool,
    /// Maximum host RAM budget for `HeapCopy` static prefetch (default `4 GiB`).
    pub max_static_heap_bytes: u64,
    /// Worker thread count for parallel shard parsing & static prefetch.
    pub num_threads: usize,
    /// Optional assigned layer range for `oflo-rpc` workers (`None` = load all layers).
    pub active_layer_range: Option<Range<usize>>,
    /// Number of leading active layers warmed in Wave 0 before marking `LoadPhase::ReadyStreaming`
    /// (default `4` = `K_boot = 4`).
    pub wave0_boot_layers: usize,
    /// Optional async CUDA Graph pre-warm configuration.
    pub graph_prewarm: GraphPrewarmConfig,
}

impl Default for WarmStartupConfig {
    fn default() -> Self {
        let num_threads = oflo_cpu::detect_cpu_features().physical_cores.max(1);
        Self {
            warm_index_dir: resolve_default_warm_index_dir(),
            bw_cache_dir: None,
            target_track: TargetSmTrack::Sm120GeForce,
            bw_spot_check_count: 2,
            build_bw_cache_on_miss: false,
            verify_full_sha256: false,
            load_vocab: true,
            preload_mtp: false,
            static_prefetch_mode: StaticPrefetchMode::MmapPageWarm,
            verify_static_crc: false,
            max_static_heap_bytes: 4 * 1024 * 1024 * 1024,
            num_threads,
            active_layer_range: None,
            wave0_boot_layers: 4,
            graph_prewarm: GraphPrewarmConfig::default(),
        }
    }
}

/// Complete microsecond-resolution breakdown of a warm or cold startup execution.
#[derive(Debug, Clone)]
pub struct WarmStartupTimings {
    pub fingerprint_us: u64,
    pub discover_parse_us: u64,
    pub bw_validate_us: u64,
    pub bw_build_us: u64,
    pub static_prefetch_us: u64,
    pub lazy_bind_us: u64,
    pub graph_prewarm_launch_us: u64,
    pub ready_streaming_us: u64,
    pub ready_full_us: u64,
    pub total_startup_us: u64,
    pub warm_index_hit: bool,
    pub bw_cache_hit: bool,
    pub static_bytes_prefetched: u64,
    pub cold_bytes_deferred: u64,
}

impl WarmStartupTimings {
    #[inline]
    pub fn total_ms(&self) -> f64 {
        (self.total_startup_us as f64) / 1000.0
    }

    #[inline]
    pub fn ready_streaming_ms(&self) -> f64 {
        (self.ready_streaming_us as f64) / 1000.0
    }

    #[inline]
    pub fn ready_full_ms(&self) -> f64 {
        (self.ready_full_us as f64) / 1000.0
    }

    #[inline]
    pub fn fingerprint_ms(&self) -> f64 {
        (self.fingerprint_us as f64) / 1000.0
    }

    #[inline]
    pub fn bw_validate_ms(&self) -> f64 {
        (self.bw_validate_us as f64) / 1000.0
    }

    #[inline]
    pub fn static_prefetch_ms(&self) -> f64 {
        (self.static_prefetch_us as f64) / 1000.0
    }
}

/// Complete warm-startup bundle returned by [`WarmStartupLoader::load`].
pub struct WarmStartupResult {
    pub discovered: DiscoveredGgufModel,
    pub fingerprint: FastShardFingerprint,
    pub bw_file: Option<Arc<OfloBwFile>>,
    pub bw_validation: Option<CacheValidationReport>,
    pub static_weights: PrefetchedStaticWeights,
    pub cold_tier: LazyColdTierManifest,
    pub graph_prewarm: Option<GraphPrewarmHandle>,
    pub layer_residency: Arc<LayerResidencyTable>,
    pub timings: WarmStartupTimings,
    pub timing_report: StartupTimingReport,
}

/// High-throughput warm startup orchestrator uniting:
/// 1. `< 5 ms` parallel shard boundary-block fingerprinting (`oflo-gguf`)
/// 2. `< 35 ms` binary `.oflo-idx` sidecar restore with automatic invalidation & atomic rebuild
/// 3. `< 5 ms` `.oflo-bw` directory SSE4.2 CRC32C warm validation (`oflo-bw`)
/// 4. Progressive Wave 0 (`K_boot = 4` -> `ReadyStreaming`) / Wave 1 static-weight prefetch
///    tracked via lock-free [`LayerResidencyTable`] (`AtomicU8`: `Unloaded -> InPinnedRam -> InVram`)
/// 5. `< 1 ms` lazy cold-tier binding (`0 ms` boot I/O on `token_embd`, `per_layer_token_embd`,
///    `engram*`, and `ffn_*_exps`)
/// 6. Optional non-blocking async CUDA Graph pre-warm (`oflo-cuda`)
pub struct WarmStartupLoader;

impl WarmStartupLoader {
    pub fn load(
        model_path: &Path,
        cfg: &WarmStartupConfig,
        progress: &StartupProgress,
    ) -> Result<WarmStartupResult, String> {
        let total_t0 = Instant::now();
        progress.set(LoadPhase::DiscoveringShards);

        // Stage 1: Compute `< 5 ms` fast shard fingerprint, then restore from `.oflo-idx`
        // binary sidecar on warm hit or fall back cleanly to parallel mmap GGUF discovery +
        // atomic sidecar persistence on cold miss / invalidation.
        let t_fp = Instant::now();
        let fingerprint = match compute_fast_shard_fingerprint(model_path) {
            Ok(fp) => fp,
            Err(e) => {
                progress.set(LoadPhase::Failed);
                return Err(format!(
                    "fast shard fingerprint {}: {e}",
                    model_path.display()
                ));
            }
        };
        let fingerprint_us = t_fp.elapsed().as_micros() as u64;

        let t_disc = Instant::now();
        let mut warm_index_hit = false;
        let mut discovered_opt: Option<DiscoveredGgufModel> = None;

        if let Some(ref idx_dir) = cfg.warm_index_dir {
            if let WarmIndexLoadOutcome::Hit(warm_idx) =
                WarmIndex::load_and_validate(idx_dir, &fingerprint.gguf_sha256, cfg.load_vocab)
            {
                match discovered_from_warm_index(
                    warm_idx.as_ref(),
                    cfg.load_vocab,
                    cfg.active_layer_range.clone(),
                ) {
                    Ok(d) => {
                        warm_index_hit = true;
                        discovered_opt = Some(d);
                    }
                    Err(_) => {
                        // Fall through cleanly to full GGUF discovery and overwrite stale sidecar.
                    }
                }
            }
        }

        let discovered = if let Some(d) = discovered_opt {
            d
        } else {
            let capture_ts = cfg.warm_index_dir.is_some();
            let (d, warm_ts) = match discover_and_parse_gguf_for_layers_internal(
                model_path,
                cfg.load_vocab,
                cfg.active_layer_range.clone(),
                capture_ts,
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    progress.set(LoadPhase::Failed);
                    return Err(e);
                }
            };
            if let Some(ref idx_dir) = cfg.warm_index_dir {
                let sidecar =
                    build_warm_index_from_discovered(fingerprint.gguf_sha256, &d, warm_ts);
                let _ = sidecar.write_atomic(idx_dir);
            }
            d
        };
        let discover_parse_us = t_disc.elapsed().as_micros() as u64;
        progress.set_warm_index_hit(warm_index_hit);
        progress.record_phase_us(LoadPhase::DiscoveringShards, discover_parse_us);

        // Stage 2: Fast `< 5 ms` `.oflo-bw` warm-cache validation (+ optional full SHA-256).
        progress.set(LoadPhase::ValidatingGguf);
        let t_val = Instant::now();

        if cfg.verify_full_sha256 {
            let gguf_model = GgufModel::open(model_path)
                .map_err(|e| format!("open GgufModel for full SHA-256: {e}"))?;
            let _ = gguf_model
                .verify_full_sha256(None)
                .map_err(|e| format!("full SHA-256 verification failed: {e}"))?;
        }

        let mut bw_file: Option<Arc<OfloBwFile>> = None;
        let mut bw_validation: Option<CacheValidationReport> = None;
        let mut bw_cache_hit = false;
        let mut bw_validate_us = 0u64;
        let mut bw_build_us = 0u64;

        if let Some(ref cache_dir) = cfg.bw_cache_dir {
            let mut bw_cfg = OfloBwCacheConfig::new(cache_dir, cfg.target_track);
            bw_cfg.num_threads = cfg.num_threads.max(1);
            let candidate = OfloBwCache::cache_path(&bw_cfg, &fingerprint.gguf_sha256);
            if candidate.is_file() {
                let tv = Instant::now();
                match OfloBwCache::validate_warm_hit(
                    &candidate,
                    &fingerprint.gguf_sha256,
                    cfg.target_track,
                    cfg.bw_spot_check_count,
                ) {
                    Ok(report) => match OfloBwFile::open(&candidate) {
                        Ok(opened) => {
                            bw_validate_us = tv.elapsed().as_micros() as u64;
                            bw_validation = Some(report);
                            bw_file = Some(Arc::new(opened));
                            bw_cache_hit = true;
                        }
                        Err(err) => {
                            let q = oflo_bw::quarantine_corrupt_cache(&candidate);
                            eprintln!(
                                "[oflo-engine] self-heal: corrupt .oflo-bw open failure at {} ({err}); quarantined={:?}",
                                candidate.display(),
                                q
                            );
                        }
                    },
                    Err(err) => {
                        let q = oflo_bw::quarantine_corrupt_cache(&candidate);
                        eprintln!(
                            "[oflo-engine] self-heal: corrupt/truncated .oflo-bw warm cache at {} ({err}); quarantined={:?}",
                            candidate.display(),
                            q
                        );
                    }
                }
            }

            if !bw_cache_hit && cfg.build_bw_cache_on_miss {
                progress.set(LoadPhase::BuildingOfloBwCache);
                let tb = Instant::now();
                let gguf_model = GgufModel::open(model_path)
                    .map_err(|e| format!("open GgufModel for .oflo-bw build: {e}"))?;
                let built = OfloBwCache::open_or_build(&gguf_model, &bw_cfg)
                    .map_err(|e| format!("build .oflo-bw cache: {e}"))?;
                bw_build_us = tb.elapsed().as_micros() as u64;
                progress.record_phase_us(LoadPhase::BuildingOfloBwCache, bw_build_us);
                bw_file = Some(Arc::new(built));
            }
        }
        progress.record_phase_us(
            LoadPhase::ValidatingGguf,
            t_val.elapsed().as_micros() as u64,
        );

        // Stage 3: Lock-free `LayerResidencyTable` + parallel static-weight prefetch (Wave 0 ->
        // `ReadyStreaming`, Wave 1 -> full) overlapped with `< 1 ms` lazy cold-tier binding.
        progress.set(LoadPhase::AllocatingVram);
        let layer_residency = Arc::new(LayerResidencyTable::new(discovered.hyper.block_count));
        let active_range = discovered
            .active_layer_range
            .clone()
            .unwrap_or(0..discovered.hyper.backbone_blocks);
        let k_boot = cfg.wave0_boot_layers.max(1);
        let wave0_end = active_range.start.saturating_add(k_boot).min(active_range.end);

        let shard_files: Vec<Arc<File>> = discovered
            .shards
            .iter()
            .map(|s| {
                File::open(&s.path)
                    .map(Arc::new)
                    .map_err(|e| format!("open shard {}: {e}", s.path.display()))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let (static_weights, cold_tier, ready_streaming_us) = std::thread::scope(|scope| {
            let cold_handle = scope.spawn(|| {
                build_lazy_cold_tier_manifest(
                    &discovered,
                    &shard_files,
                    bw_file.as_ref(),
                    cfg.preload_mtp,
                )
            });

            // Wave 0: warm non-block static weights + leading `K_boot` active layers first,
            // promoting their residency to `InPinnedRam` and signalling `LoadPhase::ReadyStreaming`.
            let wave0_res = if let Some(ref bw) = bw_file {
                prefetch_static_from_oflo_bw_filtered(bw, &discovered, cfg, |layer_opt| {
                    layer_opt.is_none_or(|l| l >= active_range.start && l < wave0_end)
                })
            } else {
                prefetch_static_from_gguf_filtered(&discovered, &shard_files, cfg, |layer_opt| {
                    layer_opt.is_none_or(|l| l >= active_range.start && l < wave0_end)
                })
            };

            let static_res = match wave0_res {
                Ok(mut w0) => {
                    for l in active_range.start..wave0_end {
                        layer_residency.promote_if_lower(l, LayerResidencyState::InPinnedRam);
                    }
                    let rs_us = total_t0.elapsed().as_micros() as u64;
                    progress.record_ready_streaming_us(rs_us);
                    progress.set(LoadPhase::ReadyStreaming);

                    // Wave 1: warm remaining active layers (`wave0_end..active_range.end`).
                    if wave0_end < active_range.end {
                        let w1_res = if let Some(ref bw) = bw_file {
                            prefetch_static_from_oflo_bw_filtered(
                                bw,
                                &discovered,
                                cfg,
                                |layer_opt| {
                                    layer_opt.is_some_and(|l| l >= wave0_end && l < active_range.end)
                                },
                            )
                        } else {
                            prefetch_static_from_gguf_filtered(
                                &discovered,
                                &shard_files,
                                cfg,
                                |layer_opt| {
                                    layer_opt.is_some_and(|l| l >= wave0_end && l < active_range.end)
                                },
                            )
                        };
                        match w1_res {
                            Ok(w1) => {
                                w0.tensor_count += w1.tensor_count;
                                w0.bytes_prefetched =
                                    w0.bytes_prefetched.saturating_add(w1.bytes_prefetched);
                                w0.pages_warmed =
                                    w0.pages_warmed.saturating_add(w1.pages_warmed);
                                w0.crc_verified_tensors += w1.crc_verified_tensors;
                                w0.elapsed_us = w0.elapsed_us.saturating_add(w1.elapsed_us);
                                w0.buffers.extend(w1.buffers);
                                for l in wave0_end..active_range.end {
                                    layer_residency
                                        .promote_if_lower(l, LayerResidencyState::InPinnedRam);
                                }
                                Ok((w0, rs_us))
                            }
                            Err(e) => Err(e),
                        }
                    } else {
                        Ok((w0, rs_us))
                    }
                }
                Err(e) => Err(e),
            };

            let cold_res = cold_handle
                .join()
                .unwrap_or_else(|_| Err("lazy cold-tier binder panicked".to_string()));
            match static_res {
                Ok((w, rs_us)) => (Ok(w), cold_res, rs_us),
                Err(e) => (Err(e), cold_res, 0),
            }
        });

        let static_weights = match static_weights {
            Ok(w) => w,
            Err(e) => {
                progress.set(LoadPhase::Failed);
                return Err(e);
            }
        };
        let cold_tier = match cold_tier {
            Ok(c) => c,
            Err(e) => {
                progress.set(LoadPhase::Failed);
                return Err(e);
            }
        };
        progress.record_phase_us(
            LoadPhase::AllocatingVram,
            static_weights.elapsed_us.max(cold_tier.bind_elapsed_us),
        );

        // Stage 4: Optional async CUDA Graph pre-warm (non-blocking background thread by default!).
        let t_graph = Instant::now();
        let graph_prewarm = spawn_cuda_graph_prewarm(cfg.graph_prewarm.clone());
        let graph_prewarm_launch_us = t_graph.elapsed().as_micros() as u64;
        progress.record_phase_us(LoadPhase::WarmingGraphs, graph_prewarm_launch_us);

        let ready_full_us = total_t0.elapsed().as_micros() as u64;
        let total_startup_us = ready_full_us;
        progress.record_ready_full_us(ready_full_us);
        progress.set_total_startup_us(total_startup_us);
        progress.set(LoadPhase::Ready);

        let timings = WarmStartupTimings {
            fingerprint_us,
            discover_parse_us,
            bw_validate_us,
            bw_build_us,
            static_prefetch_us: static_weights.elapsed_us,
            lazy_bind_us: cold_tier.bind_elapsed_us,
            graph_prewarm_launch_us,
            ready_streaming_us,
            ready_full_us,
            total_startup_us,
            warm_index_hit,
            bw_cache_hit,
            static_bytes_prefetched: static_weights.bytes_prefetched,
            cold_bytes_deferred: cold_tier.total_deferred_bytes(),
        };

        let timing_report = StartupTimingReport {
            ready_streaming_ms: timings.ready_streaming_ms(),
            ready_full_ms: timings.ready_full_ms(),
            fingerprint_ms: timings.fingerprint_ms(),
            discover_parse_ms: (timings.discover_parse_us as f64) / 1000.0,
            warm_index_hit,
            bw_cache_hit,
            static_prefetch_ms: timings.static_prefetch_ms(),
            lazy_bind_ms: (timings.lazy_bind_us as f64) / 1000.0,
            graph_prewarm_launch_ms: (timings.graph_prewarm_launch_us as f64) / 1000.0,
            static_bytes_prefetched: timings.static_bytes_prefetched,
            cold_bytes_deferred: timings.cold_bytes_deferred,
            layers_total: layer_residency.len(),
            layers_in_pinned_ram: layer_residency
                .count_in_state(LayerResidencyState::InPinnedRam),
            layers_in_vram: layer_residency.count_in_state(LayerResidencyState::InVram),
        };

        Ok(WarmStartupResult {
            discovered,
            fingerprint,
            bw_file,
            bw_validation,
            static_weights,
            cold_tier,
            graph_prewarm,
            layer_residency,
            timings,
            timing_report,
        })
    }
}

// ============================================================================
// Parallel Static-Weight Prefetchers (`.oflo-bw` & Direct GGUF Mmap)
// ============================================================================

struct PrefetchJob {
    name: String,
    file_idx: usize,
    offset: u64,
    byte_len: u64,
    rows: usize,
    cols: usize,
    quant: Option<QuantFormat>,
    layout: RepackLayout,
}

fn schedule_prefetch_jobs(jobs: &mut [PrefetchJob]) {
    // Schedule large static tensors (>= 64 MiB, e.g. `output.weight`) FIRST so worker 0 starts
    // them immediately with zero tail straggler, and order remaining tensors by `(file_idx, offset)`
    // ascending for sequential NVMe read-ahead!
    jobs.sort_by(|a, b| {
        let big_a = a.byte_len >= LARGE_STATIC_TENSOR_BYTES;
        let big_b = b.byte_len >= LARGE_STATIC_TENSOR_BYTES;
        big_b
            .cmp(&big_a)
            .then_with(|| {
                if big_a && big_b {
                    b.byte_len.cmp(&a.byte_len)
                } else {
                    a.file_idx.cmp(&b.file_idx).then_with(|| a.offset.cmp(&b.offset))
                }
            })
    });
}

fn prefetch_static_from_oflo_bw_filtered<F>(
    bw: &Arc<OfloBwFile>,
    discovered: &DiscoveredGgufModel,
    cfg: &WarmStartupConfig,
    layer_filter: F,
) -> Result<PrefetchedStaticWeights, String>
where
    F: Fn(Option<usize>) -> bool,
{
    let t0 = Instant::now();
    let backbone = discovered.hyper.backbone_blocks;
    let mut jobs = Vec::with_capacity(bw.directory().tensors.len());

    for entry in &bw.directory().tensors {
        if classify_tensor_tier(&entry.name, backbone, cfg.preload_mtp)
            != StartupTensorTier::StaticHot
        {
            continue;
        }
        let layer_opt = parse_blk_layer_index(&entry.name);
        if let Some(layer_idx) = layer_opt {
            if !discovered.is_layer_active(layer_idx) {
                continue;
            }
        }
        if !layer_filter(layer_opt) {
            continue;
        }
        jobs.push(PrefetchJob {
            name: entry.name.clone(),
            file_idx: 0,
            offset: entry.file_offset_4k,
            byte_len: entry.byte_len,
            rows: entry.rows as usize,
            cols: entry.cols as usize,
            quant: Some(entry.quant),
            layout: entry.layout,
        });
    }
    schedule_prefetch_jobs(&mut jobs);

    match cfg.static_prefetch_mode {
        StaticPrefetchMode::MmapPageWarm => {
            let file = File::open(bw.path())
                .map_err(|e| format!("open .oflo-bw {}: {e}", bw.path().display()))?;
            let file_len = file
                .metadata()
                .map_err(|e| format!("stat .oflo-bw {}: {e}", bw.path().display()))?
                .len();
            let (bytes_warmed, pages_warmed) = warm_spans_mmap_parallel(
                &[Arc::new(file)],
                &[file_len],
                &jobs,
                cfg.num_threads.max(1),
            )?;
            Ok(PrefetchedStaticWeights {
                mode: StaticPrefetchMode::MmapPageWarm,
                from_oflo_bw: true,
                tensor_count: jobs.len(),
                bytes_prefetched: bytes_warmed,
                pages_warmed,
                crc_verified_tensors: 0,
                elapsed_us: t0.elapsed().as_micros() as u64,
                buffers: HashMap::new(),
            })
        }
        StaticPrefetchMode::HeapCopy => {
            let mut capped_jobs = Vec::with_capacity(jobs.len());
            let mut budget = 0u64;
            for j in jobs {
                if budget.saturating_add(j.byte_len) <= cfg.max_static_heap_bytes {
                    budget = budget.saturating_add(j.byte_len);
                    capped_jobs.push(j);
                }
            }

            let next_idx = AtomicUsize::new(0);
            let n_workers = cfg.num_threads.max(1).min(capped_jobs.len().max(1));
            let verify_crc = cfg.verify_static_crc;
            let jobs_ref = &capped_jobs;

            let worker_results: Vec<Result<Vec<PrefetchedTensorEntry>, String>> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(n_workers);
                    for _ in 0..n_workers {
                        handles.push(scope.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                                if i >= jobs_ref.len() {
                                    break;
                                }
                                let j = &jobs_ref[i];
                                let data = bw
                                    .read_tensor_bytes(&j.name, verify_crc)
                                    .map_err(|e| format!("read .oflo-bw tensor '{}': {e}", j.name))?;
                                local.push(PrefetchedTensorEntry {
                                    name: j.name.clone(),
                                    rows: j.rows,
                                    cols: j.cols,
                                    quant: j.quant,
                                    layout: j.layout,
                                    bytes: Arc::new(data),
                                });
                            }
                            Ok(local)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join()
                                .unwrap_or_else(|_| Err("oflo-bw prefetch worker panicked".into()))
                        })
                        .collect()
                });

            let mut buffers = HashMap::with_capacity(capped_jobs.len());
            let mut total_bytes = 0u64;
            for batch in worker_results {
                for entry in batch? {
                    total_bytes = total_bytes.saturating_add(entry.bytes.len() as u64);
                    buffers.insert(entry.name.clone(), entry);
                }
            }
            let tensor_count = buffers.len();
            Ok(PrefetchedStaticWeights {
                mode: StaticPrefetchMode::HeapCopy,
                from_oflo_bw: true,
                tensor_count,
                bytes_prefetched: total_bytes,
                pages_warmed: total_bytes.div_ceil(PAGE_TOUCH_STRIDE as u64),
                crc_verified_tensors: if verify_crc { tensor_count } else { 0 },
                elapsed_us: t0.elapsed().as_micros() as u64,
                buffers,
            })
        }
    }
}

fn prefetch_static_from_gguf_filtered<F>(
    discovered: &DiscoveredGgufModel,
    shard_files: &[Arc<File>],
    cfg: &WarmStartupConfig,
    layer_filter: F,
) -> Result<PrefetchedStaticWeights, String>
where
    F: Fn(Option<usize>) -> bool,
{
    let t0 = Instant::now();
    let backbone = discovered.hyper.backbone_blocks;
    let shard_lens: Vec<u64> = discovered.shards.iter().map(|s| s.byte_len).collect();
    let mut jobs = Vec::with_capacity(discovered.tensor_index.len());

    for (name, meta) in &discovered.tensor_index {
        if classify_tensor_tier(name, backbone, cfg.preload_mtp) != StartupTensorTier::StaticHot {
            continue;
        }
        let layer_opt = parse_blk_layer_index(name);
        if let Some(layer_idx) = layer_opt {
            if !discovered.is_layer_active(layer_idx) {
                continue;
            }
        }
        if !layer_filter(layer_opt) {
            continue;
        }
        let Some(shard) = discovered.shards.get(meta.shard_idx) else {
            continue;
        };
        let Ok(byte_len) = calc_tensor_byte_len(&meta.dims, meta.ggml_type) else {
            continue;
        };
        let abs_off = shard.data_offset.saturating_add(meta.rel_offset);
        if abs_off.saturating_add(byte_len) > shard.byte_len {
            // Synthetic header-only test GGUF without payload bytes: skip cleanly.
            continue;
        }
        let cols = meta.dims.first().copied().unwrap_or(1) as usize;
        let rows = meta
            .dims
            .iter()
            .skip(1)
            .copied()
            .product::<u64>()
            .max(1) as usize;
        jobs.push(PrefetchJob {
            name: name.clone(),
            file_idx: meta.shard_idx,
            offset: abs_off,
            byte_len,
            rows,
            cols,
            quant: QuantFormat::from_ggml_type(meta.ggml_type),
            layout: RepackLayout::RawGguf,
        });
    }
    schedule_prefetch_jobs(&mut jobs);

    match cfg.static_prefetch_mode {
        StaticPrefetchMode::MmapPageWarm => {
            let (bytes_warmed, pages_warmed) =
                warm_spans_mmap_parallel(shard_files, &shard_lens, &jobs, cfg.num_threads.max(1))?;
            Ok(PrefetchedStaticWeights {
                mode: StaticPrefetchMode::MmapPageWarm,
                from_oflo_bw: false,
                tensor_count: jobs.len(),
                bytes_prefetched: bytes_warmed,
                pages_warmed,
                crc_verified_tensors: 0,
                elapsed_us: t0.elapsed().as_micros() as u64,
                buffers: HashMap::new(),
            })
        }
        StaticPrefetchMode::HeapCopy => {
            let mut capped_jobs = Vec::with_capacity(jobs.len());
            let mut budget = 0u64;
            for j in jobs {
                if budget.saturating_add(j.byte_len) <= cfg.max_static_heap_bytes {
                    budget = budget.saturating_add(j.byte_len);
                    capped_jobs.push(j);
                }
            }

            let next_idx = AtomicUsize::new(0);
            let n_workers = cfg.num_threads.max(1).min(capped_jobs.len().max(1));
            let jobs_ref = &capped_jobs;

            let worker_results: Vec<Result<Vec<PrefetchedTensorEntry>, String>> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(n_workers);
                    for _ in 0..n_workers {
                        handles.push(scope.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                                if i >= jobs_ref.len() {
                                    break;
                                }
                                let j = &jobs_ref[i];
                                let mut data = vec![0u8; j.byte_len as usize];
                                read_exact_at_file(&shard_files[j.file_idx], j.offset, &mut data)?;
                                local.push(PrefetchedTensorEntry {
                                    name: j.name.clone(),
                                    rows: j.rows,
                                    cols: j.cols,
                                    quant: j.quant,
                                    layout: j.layout,
                                    bytes: Arc::new(data),
                                });
                            }
                            Ok(local)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join()
                                .unwrap_or_else(|_| Err("gguf prefetch worker panicked".into()))
                        })
                        .collect()
                });

            let mut buffers = HashMap::with_capacity(capped_jobs.len());
            let mut total_bytes = 0u64;
            for batch in worker_results {
                for entry in batch? {
                    total_bytes = total_bytes.saturating_add(entry.bytes.len() as u64);
                    buffers.insert(entry.name.clone(), entry);
                }
            }
            let tensor_count = buffers.len();
            Ok(PrefetchedStaticWeights {
                mode: StaticPrefetchMode::HeapCopy,
                from_oflo_bw: false,
                tensor_count,
                bytes_prefetched: total_bytes,
                pages_warmed: total_bytes.div_ceil(PAGE_TOUCH_STRIDE as u64),
                crc_verified_tensors: 0,
                elapsed_us: t0.elapsed().as_micros() as u64,
                buffers,
            })
        }
    }
}

/// Coalesces static-tensor byte ranges into bounded read-only mmap windows (`<= 256 MiB` each),
/// submits batched Win32 `PrefetchVirtualMemory` hints, and touches 1 byte per 4 KiB page in
/// parallel across worker threads so every static weight page sits hot in OS page cache with
/// zero heap duplication.
fn warm_spans_mmap_parallel(
    files: &[Arc<File>],
    file_lens: &[u64],
    jobs: &[PrefetchJob],
    num_threads: usize,
) -> Result<(u64, u64), String> {
    if jobs.is_empty() {
        return Ok((0, 0));
    }

    // Group and sort static spans by (file_idx, offset), coalescing gaps <= 64 KiB.
    let mut by_file: Vec<Vec<(u64, u64)>> = vec![Vec::new(); files.len()];
    let mut total_static_bytes = 0u64;
    for j in jobs {
        if j.byte_len == 0 || j.file_idx >= files.len() {
            continue;
        }
        by_file[j.file_idx].push((j.offset, j.offset.saturating_add(j.byte_len)));
        total_static_bytes = total_static_bytes.saturating_add(j.byte_len);
    }

    struct WarmChunk {
        file_idx: usize,
        win_start: u64,
        win_len: usize,
        sub_ranges: Vec<(usize, usize)>,
    }

    let mut chunks: Vec<WarmChunk> = Vec::new();
    for (file_idx, spans) in by_file.iter_mut().enumerate() {
        if spans.is_empty() {
            continue;
        }
        spans.sort_unstable_by_key(|&(s, _)| s);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
        for &(s, e) in spans.iter() {
            if let Some(last) = merged.last_mut() {
                if s <= last.1.saturating_add(64 * 1024) {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }

        // Pack merged spans into <= 256 MiB windows so we never map 20+ GB contiguously just for
        // scattered static tensors separated by 18 GB of cold MoE experts!
        let mut i = 0usize;
        while i < merged.len() {
            let mut cur_s = merged[i].0;
            let cur_e = merged[i].1;
            if cur_e - cur_s > MMAP_WARM_WINDOW_BYTES as u64 {
                while cur_s < cur_e {
                    let seg = ((cur_e - cur_s) as usize).min(MMAP_WARM_WINDOW_BYTES);
                    chunks.push(WarmChunk {
                        file_idx,
                        win_start: cur_s,
                        win_len: seg,
                        sub_ranges: vec![(0, seg)],
                    });
                    cur_s += seg as u64;
                }
                i += 1;
                continue;
            }

            let win_start = cur_s;
            let mut win_end = cur_e;
            let mut sub_ranges = vec![(0usize, (cur_e - cur_s) as usize)];
            i += 1;
            while i < merged.len() {
                let (ns, ne) = merged[i];
                let gap = ns.saturating_sub(win_end);
                let new_span = ne.saturating_sub(win_start);
                // Keep cold MoE expert gaps (> 2 MiB) out of our mapped window!
                if gap <= 2 * 1024 * 1024 && new_span <= MMAP_WARM_WINDOW_BYTES as u64 {
                    sub_ranges.push(((ns - win_start) as usize, (ne - ns) as usize));
                    win_end = ne;
                    i += 1;
                } else {
                    break;
                }
            }
            chunks.push(WarmChunk {
                file_idx,
                win_start,
                win_len: (win_end - win_start) as usize,
                sub_ranges,
            });
        }
    }

    let next_chunk = AtomicUsize::new(0);
    let pages_touched = AtomicU64::new(0);
    let checksum_sink = AtomicU64::new(0);
    let n_workers = num_threads.max(1).min(chunks.len().max(1));
    let chunks_ref = &chunks;

    let res: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            handles.push(scope.spawn(|| {
                let mut local_pages = 0u64;
                let mut local_xor = 0u64;
                loop {
                    let idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if idx >= chunks_ref.len() {
                        break;
                    }
                    let ch = &chunks_ref[idx];
                    let win = ReadOnlyMmapWindow::map_range(
                        &files[ch.file_idx],
                        file_lens[ch.file_idx],
                        ch.win_start,
                        ch.win_len,
                    )
                    .map_err(|e| format!("mmap static warm window: {e}"))?;
                    win.prefetch_ranges(&ch.sub_ranges);
                    let data = win.as_slice();
                    for &(rel_off, len) in &ch.sub_ranges {
                        let end = rel_off.saturating_add(len).min(data.len());
                        let mut pos = rel_off;
                        while pos < end {
                            local_xor ^= data[pos] as u64;
                            local_pages += 1;
                            pos += PAGE_TOUCH_STRIDE;
                        }
                    }
                }
                pages_touched.fetch_add(local_pages, Ordering::Relaxed);
                checksum_sink.fetch_xor(local_xor, Ordering::Relaxed);
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("mmap warm worker panicked".to_string()))
            })
            .collect()
    });
    for r in res {
        r?;
    }
    std::hint::black_box(checksum_sink.load(Ordering::Relaxed));
    Ok((total_static_bytes, pages_touched.load(Ordering::Relaxed)))
}

// ============================================================================
// `< 1 ms` Lazy Cold-Tier Manifest Builder
// ============================================================================

fn build_lazy_cold_tier_manifest(
    discovered: &DiscoveredGgufModel,
    shard_files: &[Arc<File>],
    bw_file: Option<&Arc<OfloBwFile>>,
    preload_mtp: bool,
) -> Result<LazyColdTierManifest, String> {
    let t0 = Instant::now();
    let backbone = discovered.hyper.backbone_blocks;
    let mut experts = Vec::new();
    let mut expert_index: FxHashMap<(u16, u16), usize> = FxHashMap::default();
    let mut lookups = HashMap::new();
    let mut deferred_expert_bytes = 0u64;
    let mut deferred_lookup_bytes = 0u64;
    let mut deferred_mtp_bytes = 0u64;

    if let Some(bw) = bw_file {
        let dir = bw.directory();
        experts.reserve(dir.experts.len());
        expert_index.reserve(dir.experts.len());
        for e in &dir.experts {
            if !discovered.is_layer_active(e.layer_idx as usize) {
                continue;
            }
            let idx = experts.len();
            let slab_bytes = e.slab.aligned_4k_bytes as u64;
            deferred_expert_bytes = deferred_expert_bytes.saturating_add(slab_bytes);
            experts.push(LazyExpertBinding {
                layer_idx: e.layer_idx,
                expert_idx: e.expert_idx,
                is_oflo_bw_slab: true,
                gate_span: TensorFileSpan::new(0, e.file_offset_4k, slab_bytes),
                up_span: None,
                down_span: None,
                total_bytes: slab_bytes,
                gate_quant: Some(e.gate_up_quant),
                down_quant: Some(e.down_quant),
                materialized_hits: AtomicU64::new(0),
            });
            expert_index.insert((e.layer_idx, e.expert_idx), idx);
        }
        for lk in &dir.lookups {
            if let Some(shard) = discovered.shards.get(lk.source_span.file_id as usize) {
                let row_bytes = lk.quant.raw_row_bytes(lk.cols);
                deferred_lookup_bytes =
                    deferred_lookup_bytes.saturating_add(lk.source_span.byte_len);
                lookups.insert(
                    lk.name.clone(),
                    LazyLookupBinding {
                        name: lk.name.clone(),
                        shard_path: shard.path.clone(),
                        span: lk.source_span,
                        rows: lk.rows,
                        cols: lk.cols,
                        row_bytes,
                        quant: Some(lk.quant),
                        direct_reader: OnceLock::new(),
                        materialized_rows: AtomicU64::new(0),
                    },
                );
            }
        }
    } else {
        // Group stacked 3D AND unfused per-expert tensors `(gate, up, down)` per active layer
        // without reading a single byte.
        type LayerTriple<'a> = (
            Option<&'a GgufTensorMeta>,
            Option<&'a GgufTensorMeta>,
            Option<&'a GgufTensorMeta>,
        );
        let mut by_layer: HashMap<u16, LayerTriple<'_>> = HashMap::new();
        let mut unfused_by_key: HashMap<(u16, u16), LayerTriple<'_>> = HashMap::new();

        for (name, meta) in &discovered.tensor_index {
            match classify_tensor_tier(name, backbone, preload_mtp) {
                StartupTensorTier::LazyVerbatimLookup => {
                    let Some(shard) = discovered.shards.get(meta.shard_idx) else {
                        continue;
                    };
                    let Ok(byte_len) = calc_tensor_byte_len(&meta.dims, meta.ggml_type) else {
                        continue;
                    };
                    let cols = meta.dims.first().copied().unwrap_or(1);
                    let rows = meta.dims.iter().skip(1).copied().product::<u64>().max(1);
                    let quant = QuantFormat::from_ggml_type(meta.ggml_type);
                    let row_bytes = quant
                        .map(|q| q.raw_row_bytes(cols))
                        .unwrap_or_else(|| byte_len / rows.max(1));
                    let span = TensorFileSpan::new(
                        meta.shard_idx as u16,
                        shard.data_offset.saturating_add(meta.rel_offset),
                        byte_len,
                    );
                    deferred_lookup_bytes = deferred_lookup_bytes.saturating_add(byte_len);
                    lookups.insert(
                        name.clone(),
                        LazyLookupBinding {
                            name: name.clone(),
                            shard_path: shard.path.clone(),
                            span,
                            rows,
                            cols,
                            row_bytes,
                            quant,
                            direct_reader: OnceLock::new(),
                            materialized_rows: AtomicU64::new(0),
                        },
                    );
                }
                StartupTensorTier::LazyDeferredMtp => {
                    if let Ok(byte_len) = calc_tensor_byte_len(&meta.dims, meta.ggml_type) {
                        deferred_mtp_bytes = deferred_mtp_bytes.saturating_add(byte_len);
                    }
                }
                StartupTensorTier::LazyColdExpert => {
                    if let Some(layer_idx) = parse_blk_layer_index(name) {
                        if !discovered.is_layer_active(layer_idx) {
                            continue;
                        }
                        if name.ends_with("ffn_gate_exps.weight") {
                            by_layer.entry(layer_idx as u16).or_insert((None, None, None)).0 =
                                Some(meta);
                        } else if name.ends_with("ffn_up_exps.weight") {
                            by_layer.entry(layer_idx as u16).or_insert((None, None, None)).1 =
                                Some(meta);
                        } else if name.ends_with("ffn_down_exps.weight") {
                            by_layer.entry(layer_idx as u16).or_insert((None, None, None)).2 =
                                Some(meta);
                        } else if let Some((slot_kind, eid)) = parse_unfused_expert_suffix(name) {
                            let entry = unfused_by_key
                                .entry((layer_idx as u16, eid))
                                .or_insert((None, None, None));
                            match slot_kind {
                                0 => entry.0 = Some(meta),
                                1 => entry.1 = Some(meta),
                                _ => entry.2 = Some(meta),
                            }
                        }
                    }
                }
                StartupTensorTier::StaticHot => {}
            }
        }

        let mut unfused_keys: Vec<(u16, u16)> = unfused_by_key.keys().copied().collect();
        unfused_keys.sort_unstable();
        for (layer_idx, eid) in unfused_keys {
            let (Some(gm), Some(um), Some(dm)) = unfused_by_key[&(layer_idx, eid)] else {
                continue;
            };
            let (Ok(g_len), Ok(u_len), Ok(d_len)) = (
                calc_tensor_byte_len(&gm.dims, gm.ggml_type),
                calc_tensor_byte_len(&um.dims, um.ggml_type),
                calc_tensor_byte_len(&dm.dims, dm.ggml_type),
            ) else {
                continue;
            };
            let (Some(gs), Some(us), Some(ds)) = (
                discovered.shards.get(gm.shard_idx),
                discovered.shards.get(um.shard_idx),
                discovered.shards.get(dm.shard_idx),
            ) else {
                continue;
            };
            let total = g_len + u_len + d_len;
            deferred_expert_bytes = deferred_expert_bytes.saturating_add(total);
            let idx = experts.len();
            experts.push(LazyExpertBinding {
                layer_idx,
                expert_idx: eid,
                is_oflo_bw_slab: false,
                gate_span: TensorFileSpan::new(
                    gm.shard_idx as u16,
                    gs.data_offset.saturating_add(gm.rel_offset),
                    g_len,
                ),
                up_span: Some(TensorFileSpan::new(
                    um.shard_idx as u16,
                    us.data_offset.saturating_add(um.rel_offset),
                    u_len,
                )),
                down_span: Some(TensorFileSpan::new(
                    dm.shard_idx as u16,
                    ds.data_offset.saturating_add(dm.rel_offset),
                    d_len,
                )),
                total_bytes: total,
                gate_quant: QuantFormat::from_ggml_type(gm.ggml_type),
                down_quant: QuantFormat::from_ggml_type(dm.ggml_type),
                materialized_hits: AtomicU64::new(0),
            });
            expert_index.insert((layer_idx, eid), idx);
        }

        let mut layer_keys: Vec<u16> = by_layer.keys().copied().collect();
        layer_keys.sort_unstable();
        for layer_idx in layer_keys {
            let (Some(gm), Some(um), Some(dm)) = by_layer[&layer_idx] else {
                continue;
            };
            let n_experts = gm.dims.get(2).copied().unwrap_or(1) as usize;
            let (Ok(g_tot), Ok(u_tot), Ok(d_tot)) = (
                calc_tensor_byte_len(&gm.dims, gm.ggml_type),
                calc_tensor_byte_len(&um.dims, um.ggml_type),
                calc_tensor_byte_len(&dm.dims, dm.ggml_type),
            ) else {
                continue;
            };
            let (Some(gs), Some(us), Some(ds)) = (
                discovered.shards.get(gm.shard_idx),
                discovered.shards.get(um.shard_idx),
                discovered.shards.get(dm.shard_idx),
            ) else {
                continue;
            };
            let g_slice = g_tot / (n_experts as u64).max(1);
            let u_slice = u_tot / (n_experts as u64).max(1);
            let d_slice = d_tot / (n_experts as u64).max(1);
            let g_base = gs.data_offset.saturating_add(gm.rel_offset);
            let u_base = us.data_offset.saturating_add(um.rel_offset);
            let d_base = ds.data_offset.saturating_add(dm.rel_offset);
            let g_q = QuantFormat::from_ggml_type(gm.ggml_type);
            let d_q = QuantFormat::from_ggml_type(dm.ggml_type);

            experts.reserve(n_experts);
            expert_index.reserve(n_experts);
            for eid in 0..n_experts {
                let e_u64 = eid as u64;
                let total = g_slice + u_slice + d_slice;
                deferred_expert_bytes = deferred_expert_bytes.saturating_add(total);
                let idx = experts.len();
                experts.push(LazyExpertBinding {
                    layer_idx,
                    expert_idx: eid as u16,
                    is_oflo_bw_slab: false,
                    gate_span: TensorFileSpan::new(
                        gm.shard_idx as u16,
                        g_base + e_u64 * g_slice,
                        g_slice,
                    ),
                    up_span: Some(TensorFileSpan::new(
                        um.shard_idx as u16,
                        u_base + e_u64 * u_slice,
                        u_slice,
                    )),
                    down_span: Some(TensorFileSpan::new(
                        dm.shard_idx as u16,
                        d_base + e_u64 * d_slice,
                        d_slice,
                    )),
                    total_bytes: total,
                    gate_quant: g_q,
                    down_quant: d_q,
                    materialized_hits: AtomicU64::new(0),
                });
                expert_index.insert((layer_idx, eid as u16), idx);
            }
        }
    }

    // Ensure `token_embd.weight` is always lazily bound even on `.oflo-bw` hits (since
    // `OfloBwDirectory::lookups` tracks PLE/Engram while `token_embd` can be row-fetched).
    if !lookups.contains_key("token_embd.weight") {
        if let Some(meta) = discovered.tensor_index.get("token_embd.weight") {
            if let (Some(shard), Ok(byte_len)) = (
                discovered.shards.get(meta.shard_idx),
                calc_tensor_byte_len(&meta.dims, meta.ggml_type),
            ) {
                let cols = meta.dims.first().copied().unwrap_or(1);
                let rows = meta.dims.iter().skip(1).copied().product::<u64>().max(1);
                let quant = QuantFormat::from_ggml_type(meta.ggml_type);
                let row_bytes = quant
                    .map(|q| q.raw_row_bytes(cols))
                    .unwrap_or_else(|| byte_len / rows.max(1));
                deferred_lookup_bytes = deferred_lookup_bytes.saturating_add(byte_len);
                lookups.insert(
                    "token_embd.weight".to_string(),
                    LazyLookupBinding {
                        name: "token_embd.weight".to_string(),
                        shard_path: shard.path.clone(),
                        span: TensorFileSpan::new(
                            meta.shard_idx as u16,
                            shard.data_offset.saturating_add(meta.rel_offset),
                            byte_len,
                        ),
                        rows,
                        cols,
                        row_bytes,
                        quant,
                        direct_reader: OnceLock::new(),
                        materialized_rows: AtomicU64::new(0),
                    },
                );
            }
        }
    }

    Ok(LazyColdTierManifest {
        bw_file: bw_file.cloned(),
        shard_files: shard_files.to_vec(),
        experts,
        expert_index,
        lookups,
        deferred_expert_bytes,
        deferred_lookup_bytes,
        deferred_mtp_bytes,
        bind_elapsed_us: t0.elapsed().as_micros() as u64,
        materialized_expert_ops: AtomicU64::new(0),
        materialized_bytes: AtomicU64::new(0),
    })
}

fn parse_unfused_expert_suffix(name: &str) -> Option<(u8, u16)> {
    for (kind, pat) in [
        (0u8, ".ffn_gate."),
        (1u8, ".ffn_up."),
        (2u8, ".ffn_down."),
        (0u8, ".ffn_gate_exp."),
        (1u8, ".ffn_up_exp."),
        (2u8, ".ffn_down_exp."),
    ] {
        if let Some(pos) = name.find(pat) {
            let tail = &name[pos + pat.len()..];
            if let Some(id_str) = tail.strip_suffix(".weight") {
                if let Ok(eid) = id_str.parse::<u16>() {
                    return Some((kind, eid));
                }
            }
        }
    }
    None
}

#[cfg(windows)]
fn read_exact_at_file(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), String> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file
            .seek_read(buf, offset)
            .map_err(|e| format!("seek_read at {offset}: {e}"))?;
        if n == 0 {
            return Err(format!("unexpected EOF during seek_read at {offset}"));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at_file(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file
            .read_at(buf, offset)
            .map_err(|e| format!("read_at at {offset}: {e}"))?;
        if n == 0 {
            return Err(format!("unexpected EOF during read_at at {offset}"));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(any(windows, unix)))]
fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    let mut cloned = file.try_clone().map_err(|e| e.to_string())?;
    cloned
        .seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    cloned.read_exact(buf).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_minimal_gguf_shard(
        split_no: u32,
        split_count: u32,
        tensor_name: &str,
        extra_meta: bool,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        let kv_cnt: u64 = if extra_meta { 6 } else { 2 };
        buf.extend_from_slice(&kv_cnt.to_le_bytes());

        // split.no / split.count
        write_gguf_str(&mut buf, "split.no");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&split_no.to_le_bytes());

        write_gguf_str(&mut buf, "split.count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&split_count.to_le_bytes());

        if extra_meta {
            write_gguf_str(&mut buf, "general.architecture");
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_str(&mut buf, "qwen3");

            write_gguf_str(&mut buf, "general.name");
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_str(&mut buf, "Qwen3-Test-Split");

            write_gguf_str(&mut buf, "qwen3.block_count");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&4u32.to_le_bytes());

            write_gguf_str(&mut buf, "qwen3.embedding_length");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&256u32.to_le_bytes());
        }

        // Tensor header
        write_gguf_str(&mut buf, tensor_name);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&256u64.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0

        // Pad to 32-byte alignment
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf
    }

    fn build_full_moe_gguf_shard_with_payloads(
        split_no: u32,
        split_count: u32,
        include_ple: bool,
    ) -> Vec<u8> {
        // Real Q8_0 quantized tensors (block_elems=32, block_bytes=34, tile128_k=128) so
        // `OfloBwCache::open_or_build` builds real Tile128 static tensors + 4K expert slabs + PLE!
        let cols: u64 = 128;
        let rows: u64 = 32;
        let n_experts: u64 = 4;
        let q8_type: u32 = 8; // Q8_0
        let iq4nl_type: u32 = 20; // IQ4_NL

        let static_bytes = calc_tensor_byte_len(&[cols, rows], q8_type).unwrap();
        let exp_bytes = calc_tensor_byte_len(&[cols, rows, n_experts], q8_type).unwrap();
        let ple_bytes = calc_tensor_byte_len(&[128, 64], iq4nl_type).unwrap();

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());

        if !include_ple {
            // Shard 0: 2 static Q8_0 matrices + 3 stacked MoE expert packs (4 experts)
            buf.extend_from_slice(&5u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());

            write_gguf_str(&mut buf, "split.no");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&split_no.to_le_bytes());

            write_gguf_str(&mut buf, "split.count");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&split_count.to_le_bytes());

            write_gguf_str(&mut buf, "general.architecture");
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_str(&mut buf, "qwen3moe");

            write_gguf_str(&mut buf, "general.name");
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_str(&mut buf, "Qwen3-MoE-WarmTest");

            write_gguf_str(&mut buf, "qwen3moe.block_count");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&1u32.to_le_bytes());

            write_gguf_str(&mut buf, "qwen3moe.embedding_length");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&128u32.to_le_bytes());

            write_gguf_str(&mut buf, "qwen3moe.expert_count");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&(n_experts as u32).to_le_bytes());

            write_gguf_str(&mut buf, "qwen3moe.expert_used_count");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&2u32.to_le_bytes());

            let mut rel = 0u64;
            for name in ["blk.0.attn_q.weight", "output.weight"] {
                write_gguf_str(&mut buf, name);
                buf.extend_from_slice(&2u32.to_le_bytes());
                buf.extend_from_slice(&cols.to_le_bytes());
                buf.extend_from_slice(&rows.to_le_bytes());
                buf.extend_from_slice(&q8_type.to_le_bytes());
                buf.extend_from_slice(&rel.to_le_bytes());
                rel = (rel + static_bytes).div_ceil(32) * 32;
            }
            for name in [
                "blk.0.ffn_gate_exps.weight",
                "blk.0.ffn_up_exps.weight",
                "blk.0.ffn_down_exps.weight",
            ] {
                write_gguf_str(&mut buf, name);
                buf.extend_from_slice(&3u32.to_le_bytes());
                buf.extend_from_slice(&cols.to_le_bytes());
                buf.extend_from_slice(&rows.to_le_bytes());
                buf.extend_from_slice(&n_experts.to_le_bytes());
                buf.extend_from_slice(&q8_type.to_le_bytes());
                buf.extend_from_slice(&rel.to_le_bytes());
                rel = (rel + exp_bytes).div_ceil(32) * 32;
            }
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
            let payload_len = rel as usize;
            let start = buf.len();
            buf.resize(start + payload_len, 0);
            for (i, b) in buf[start..].iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37) ^ (i >> 5)) & 0xFF) as u8;
            }
        } else {
            // Shard 1: verbatim PLE lookup table `per_layer_token_embd.weight`
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&2u64.to_le_bytes());

            write_gguf_str(&mut buf, "split.no");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&split_no.to_le_bytes());

            write_gguf_str(&mut buf, "split.count");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&split_count.to_le_bytes());

            write_gguf_str(&mut buf, "per_layer_token_embd.weight");
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&128u64.to_le_bytes());
            buf.extend_from_slice(&64u64.to_le_bytes());
            buf.extend_from_slice(&iq4nl_type.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
            let start = buf.len();
            buf.resize(start + ple_bytes as usize, 0);
            for (i, b) in buf[start..].iter_mut().enumerate() {
                *b = ((i.wrapping_mul(19) + 7) & 0xFF) as u8;
            }
        }
        buf
    }

    #[test]
    fn discovers_and_merges_multi_shard_ollama_style_blobs() {
        let dir = std::env::temp_dir().join(format!(
            "oflo-engine-split-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        // Write shard 1 first with an Ollama-like sha256-* name (no .gguf extension)
        let s1 = build_minimal_gguf_shard(1, 2, "blk.3.ffn_down.weight", false);
        let mut f1 = File::create(dir.join("sha256-aaaa1111")).expect("create s1");
        f1.write_all(&s1).expect("write s1");

        let s0 = build_minimal_gguf_shard(0, 2, "token_embd.weight", true);
        let mut f0 = File::create(dir.join("sha256-bbbb2222")).expect("create s0");
        f0.write_all(&s0).expect("write s0");

        let model = discover_and_parse_gguf(&dir, true).expect("discover split dir");
        assert_eq!(model.shards.len(), 2);
        assert_eq!(model.shards[0].split_no, 0);
        assert_eq!(model.shards[1].split_no, 1);
        assert_eq!(model.hyper.arch, ModelArchKind::Qwen3);
        assert_eq!(model.hyper.block_count, 4);
        assert_eq!(model.hyper.embedding_length, 256);
        assert!(model.tensor_index.contains_key("token_embd.weight"));
        assert!(model.tensor_index.contains_key("blk.3.ffn_down.weight"));

        let _ = fs::remove_dir_all(&dir);
    }

    fn write_kv_str_raw(out: &mut Vec<u8>, key: &str, val: &str) {
        write_gguf_str(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(out, val);
    }

    fn write_kv_u32_raw(out: &mut Vec<u8>, key: &str, val: u32) {
        write_gguf_str(out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }

    fn write_kv_u32_arr_raw(out: &mut Vec<u8>, key: &str, vals: &[u32]) {
        write_gguf_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes()); // array
        out.extend_from_slice(&4u32.to_le_bytes()); // u32 elem
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn build_custom_gguf_bytes(kv_count: u64, kv_bytes: &[u8], tensor_names: &[&str]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensor_names.len() as u64).to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());
        buf.extend_from_slice(kv_bytes);
        for (i, &tname) in tensor_names.iter().enumerate() {
            write_gguf_str(&mut buf, tname);
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&64u64.to_le_bytes());
            buf.extend_from_slice(&64u64.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&((i as u64) * 16_384).to_le_bytes());
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf
    }

    #[test]
    fn discovers_deepseek41_multi_shard_mla_moe_and_deepseek2_fallback_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "oflo-engine-deepseek41-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        // Shard 1 of 2: full native `deepseek41.*` keys (MLA + 384E MoE + leading dense + MTP + CSA2)
        let mut kv0 = Vec::new();
        write_kv_u32_raw(&mut kv0, "split.no", 0);
        write_kv_u32_raw(&mut kv0, "split.count", 2);
        write_kv_str_raw(&mut kv0, "general.architecture", "deepseek41");
        write_kv_str_raw(&mut kv0, "general.name", "DeepSeek-V4.1-Flash-1214-UD-IQ1_S");
        write_kv_u32_raw(&mut kv0, "deepseek41.block_count", 62);
        write_kv_u32_raw(&mut kv0, "deepseek41.embedding_length", 7168);
        write_kv_u32_raw(&mut kv0, "deepseek41.context_length", 163_840);
        write_kv_u32_raw(&mut kv0, "deepseek41.feed_forward_length", 18_432);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.head_count", 128);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.head_count_kv", 128);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.key_length", 192);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.value_length", 128);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.key_length_mla", 576);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.value_length_mla", 512);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.kv_lora_rank", 512);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.q_lora_rank", 1536);
        write_kv_u32_raw(&mut kv0, "deepseek41.rope.dimension_count", 64);
        write_kv_u32_raw(&mut kv0, "deepseek41.expert_count", 384);
        write_kv_u32_raw(&mut kv0, "deepseek41.expert_used_count", 8);
        write_kv_u32_raw(&mut kv0, "deepseek41.expert_feed_forward_length", 2048);
        write_kv_u32_raw(&mut kv0, "deepseek41.expert_shared_count", 1);
        write_kv_u32_raw(&mut kv0, "deepseek41.leading_dense_block_count", 3);
        write_kv_u32_raw(&mut kv0, "deepseek41.nextn_predict_layers", 1);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.indexer.head_count", 4);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.indexer.key_length", 128);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.indexer.top_k", 2048);
        let shard1_path = dir.join("DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00002.gguf");
        fs::write(
            &shard1_path,
            build_custom_gguf_bytes(26, &kv0, &["token_embd.weight", "blk.0.attn_kv_a_mqa.weight"]),
        )
        .unwrap();

        // Shard 2 of 2
        let mut kv1 = Vec::new();
        write_kv_u32_raw(&mut kv1, "split.no", 1);
        write_kv_u32_raw(&mut kv1, "split.count", 2);
        let shard2_path = dir.join("DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00002.gguf");
        fs::write(
            &shard2_path,
            build_custom_gguf_bytes(2, &kv1, &["blk.61.nextn.eh_proj.weight", "output.weight"]),
        )
        .unwrap();

        // Unrelated sibling GGUF in the same folder must NOT be pulled into DeepSeek split shards!
        let mut unrelated_kv = Vec::new();
        write_kv_str_raw(&mut unrelated_kv, "general.architecture", "llama");
        write_kv_u32_raw(&mut unrelated_kv, "llama.block_count", 2);
        fs::write(
            dir.join("OtherModel.gguf"),
            build_custom_gguf_bytes(2, &unrelated_kv, &["unrelated.tensor"]),
        )
        .unwrap();

        let model = discover_and_parse_gguf(&shard1_path, false).expect("discover deepseek41");
        assert_eq!(model.shards.len(), 2);
        assert!(!model.tensor_index.contains_key("unrelated.tensor"));
        assert!(model.tensor_index.contains_key("blk.61.nextn.eh_proj.weight"));
        assert_eq!(model.hyper.arch, ModelArchKind::DeepSeek41);
        assert_eq!(model.hyper.raw_arch_name, "deepseek41");
        assert_eq!(model.hyper.block_count, 62);
        assert_eq!(model.hyper.backbone_blocks, 61);
        assert_eq!(model.hyper.nextn_predict_layers, 1);
        assert_eq!(model.hyper.embedding_length, 7168);
        assert_eq!(model.hyper.head_count, 128);
        assert_eq!(model.hyper.head_count_kv, 128);
        assert_eq!(model.hyper.key_length, 192);
        assert_eq!(model.hyper.value_length, 128);
        assert_eq!(model.hyper.kv_lora_rank, 512);
        assert_eq!(model.hyper.q_lora_rank, 1536);
        assert_eq!(model.hyper.rope_dim, 64);
        assert_eq!(model.hyper.expert_count, 384);
        assert_eq!(model.hyper.expert_used_count, 8);
        assert_eq!(model.hyper.expert_ffn_length, 2048);
        assert_eq!(model.hyper.shared_ffn_length, 2048);
        assert_eq!(model.hyper.leading_dense_blocks, 3);
        assert_eq!(model.hyper.indexer_top_k, 2048);

        let plan = crate::graph_compile::compile_execution_plan(
            model.hyper,
            &crate::graph_compile::HardwareBudgetSpec::default(),
            &[],
        );
        assert_eq!(plan.layers.len(), 62);
        assert!(plan.mtp_enabled);
        assert!(matches!(
            plan.layers[0].ffn,
            crate::arch::LayerFfnKind::DenseSwiGlu { ffn_dim: 18_432 }
        ));
        assert!(matches!(
            plan.layers[3].mixer,
            crate::arch::LayerMixerKind::MlaAttention {
                kv_lora_rank: 512,
                q_lora_rank: 1536,
                csa2_topk: 2048
            }
        ));
        assert!(matches!(
            plan.layers[3].ffn,
            crate::arch::LayerFfnKind::RoutedMoe {
                n_experts: 384,
                top_k: 8,
                expert_dim: 2048,
                shared_dim: 2048,
                ..
            }
        ));

        // Mixed `deepseek41.*` + `deepseek2.*`/`deepseek.*` fallback keys with MLA derived from
        // `key_length_mla` and `value_length_mla` (no explicit `kv_lora_rank`).
        let mut fb_kv = Vec::new();
        write_kv_str_raw(&mut fb_kv, "general.architecture", "deepseek41");
        write_kv_u32_raw(&mut fb_kv, "deepseek41.block_count", 16);
        write_kv_u32_raw(&mut fb_kv, "deepseek2.block_count", 61);
        write_kv_u32_raw(&mut fb_kv, "deepseek2.embedding_length", 4096);
        write_kv_u32_raw(&mut fb_kv, "deepseek.attention.head_count", 32);
        write_kv_u32_raw(&mut fb_kv, "deepseek2.attention.key_length_mla", 576);
        write_kv_u32_raw(&mut fb_kv, "deepseek2.attention.value_length_mla", 512);
        write_kv_u32_raw(&mut fb_kv, "deepseek2.expert_count", 64);
        write_kv_u32_raw(&mut fb_kv, "deepseek2.expert_used_count", 6);
        write_kv_u32_raw(&mut fb_kv, "deepseek.leading_dense_block_count", 1);
        let fb_path = dir.join("deepseek41-fallback.gguf");
        fs::write(&fb_path, build_custom_gguf_bytes(10, &fb_kv, &["token_embd.weight"])).unwrap();
        let fb_model = discover_and_parse_gguf(&fb_path, false).expect("discover fallback");
        assert_eq!(fb_model.hyper.arch, ModelArchKind::DeepSeek41);
        assert_eq!(fb_model.hyper.block_count, 16);
        assert_eq!(fb_model.hyper.embedding_length, 4096);
        assert_eq!(fb_model.hyper.head_count, 32);
        assert_eq!(fb_model.hyper.kv_lora_rank, 512);
        assert_eq!(fb_model.hyper.rope_dim, 64);
        assert_eq!(fb_model.hyper.expert_count, 64);
        assert_eq!(fb_model.hyper.leading_dense_blocks, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn discovers_unknown_generic_dense_moe_mla_and_hf_ollama_gguf_families() {
        let dir = std::env::temp_dir().join(format!(
            "oflo-engine-universal-arch-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        // 1. Unknown generic dense GGUF -> Llama
        let mut dense_kv = Vec::new();
        write_kv_str_raw(&mut dense_kv, "general.architecture", "acme_custom_dense_v1");
        write_kv_u32_raw(&mut dense_kv, "acme_custom_dense_v1.block_count", 12);
        write_kv_u32_raw(&mut dense_kv, "acme_custom_dense_v1.embedding_length", 2048);
        write_kv_u32_raw(&mut dense_kv, "acme_custom_dense_v1.attention.head_count", 16);
        write_kv_u32_raw(&mut dense_kv, "acme_custom_dense_v1.attention.head_count_kv", 4);
        let dense_p = dir.join("unknown-dense.gguf");
        fs::write(&dense_p, build_custom_gguf_bytes(5, &dense_kv, &["token_embd.weight"])).unwrap();
        let dense_m = discover_and_parse_gguf(&dense_p, false).expect("generic dense");
        assert_eq!(dense_m.hyper.arch, ModelArchKind::Llama);
        assert_eq!(dense_m.hyper.raw_arch_name, "acme_custom_dense_v1");
        assert_eq!(dense_m.hyper.block_count, 12);
        assert_eq!(dense_m.hyper.head_count_kv, 4);
        let dense_specs = crate::arch::build_layer_specs(&dense_m.hyper);
        assert_eq!(dense_specs.len(), 12);
        assert!(matches!(
            dense_specs[0].ffn,
            crate::arch::LayerFfnKind::DenseSwiGlu { .. }
        ));

        // 2. Unknown generic MoE GGUF (no QK-norm -> Mixtral; with QK-norm -> Qwen3Moe)
        let mut moe_kv = Vec::new();
        write_kv_str_raw(&mut moe_kv, "general.architecture", "acme_custom_moe_v2");
        write_kv_u32_raw(&mut moe_kv, "acme_custom_moe_v2.block_count", 8);
        write_kv_u32_raw(&mut moe_kv, "acme_custom_moe_v2.embedding_length", 2048);
        write_kv_u32_raw(&mut moe_kv, "acme_custom_moe_v2.attention.head_count", 16);
        write_kv_u32_raw(&mut moe_kv, "acme_custom_moe_v2.expert_count", 16);
        write_kv_u32_raw(&mut moe_kv, "acme_custom_moe_v2.expert_used_count", 2);
        let moe_p = dir.join("unknown-moe.gguf");
        fs::write(&moe_p, build_custom_gguf_bytes(6, &moe_kv, &["token_embd.weight"])).unwrap();
        let moe_m = discover_and_parse_gguf(&moe_p, false).expect("generic moe");
        assert_eq!(moe_m.hyper.arch, ModelArchKind::Mixtral);
        let moe_specs = crate::arch::build_layer_specs(&moe_m.hyper);
        assert!(matches!(
            moe_specs[0].ffn,
            crate::arch::LayerFfnKind::RoutedMoe {
                n_experts: 16,
                top_k: 2,
                ..
            }
        ));

        let moe_qk_p = dir.join("unknown-moe-qknorm.gguf");
        fs::write(
            &moe_qk_p,
            build_custom_gguf_bytes(6, &moe_kv, &["token_embd.weight", "blk.0.attn_q_norm.weight"]),
        )
        .unwrap();
        let moe_qk_m = discover_and_parse_gguf(&moe_qk_p, false).expect("generic moe qk-norm");
        assert_eq!(moe_qk_m.hyper.arch, ModelArchKind::Qwen3Moe);

        // 3. Unknown generic MLA GGUF -> DeepSeek
        let mut mla_kv = Vec::new();
        write_kv_str_raw(&mut mla_kv, "general.architecture", "acme_custom_mla_v3");
        write_kv_u32_raw(&mut mla_kv, "acme_custom_mla_v3.block_count", 6);
        write_kv_u32_raw(&mut mla_kv, "acme_custom_mla_v3.embedding_length", 1024);
        write_kv_u32_raw(&mut mla_kv, "acme_custom_mla_v3.attention.head_count", 8);
        write_kv_u32_raw(&mut mla_kv, "acme_custom_mla_v3.attention.kv_lora_rank", 256);
        let mla_p = dir.join("unknown-mla.gguf");
        fs::write(&mla_p, build_custom_gguf_bytes(5, &mla_kv, &["token_embd.weight"])).unwrap();
        let mla_m = discover_and_parse_gguf(&mla_p, false).expect("generic mla");
        assert_eq!(mla_m.hyper.arch, ModelArchKind::DeepSeek);
        assert_eq!(mla_m.hyper.kv_lora_rank, 256);

        // 4. Unknown GGUF missing standard keys -> rejected cleanly
        let mut bad_kv = Vec::new();
        write_kv_str_raw(&mut bad_kv, "general.architecture", "bogus_non_transformer");
        write_kv_u32_raw(&mut bad_kv, "bogus_non_transformer.block_count", 4);
        let bad_p = dir.join("unknown-incomplete.gguf");
        fs::write(&bad_p, build_custom_gguf_bytes(2, &bad_kv, &["token_embd.weight"])).unwrap();
        assert!(discover_and_parse_gguf(&bad_p, false).is_err());

        // 5. Common HF / Ollama families including Nemotron per-layer array `head_count_kv`
        let cases: &[(&str, u32, u32, ModelArchKind)] = &[
            ("gemma3", 0, 0, ModelArchKind::Gemma),
            ("phi4", 0, 0, ModelArchKind::Llama),
            ("command-r", 0, 0, ModelArchKind::Llama),
            ("granite", 0, 0, ModelArchKind::Llama),
            ("internlm2", 0, 0, ModelArchKind::Llama),
            ("yi", 0, 0, ModelArchKind::Llama),
            ("olmo2", 0, 0, ModelArchKind::Qwen3),
            ("falcon3", 0, 0, ModelArchKind::Llama),
            ("starcoder2", 0, 0, ModelArchKind::Llama),
            ("baichuan", 0, 0, ModelArchKind::Llama),
            ("gpt-oss", 32, 0, ModelArchKind::Mixtral),
            ("minimax-m2", 32, 0, ModelArchKind::Mixtral),
            ("kimi-k2", 384, 512, ModelArchKind::DeepSeek),
        ];
        for (idx, &(arch_name, experts, kv_lora, expected_kind)) in cases.iter().enumerate() {
            let mut kvs = Vec::new();
            let mut cnt = 4u64;
            write_kv_str_raw(&mut kvs, "general.architecture", arch_name);
            write_kv_u32_raw(&mut kvs, &format!("{arch_name}.block_count"), 4);
            write_kv_u32_raw(&mut kvs, &format!("{arch_name}.embedding_length"), 512);
            write_kv_u32_raw(&mut kvs, &format!("{arch_name}.attention.head_count"), 8);
            if experts > 0 {
                write_kv_u32_raw(&mut kvs, &format!("{arch_name}.expert_count"), experts);
                write_kv_u32_raw(&mut kvs, &format!("{arch_name}.expert_used_count"), 2);
                cnt += 2;
            }
            if kv_lora > 0 {
                write_kv_u32_raw(&mut kvs, &format!("{arch_name}.attention.kv_lora_rank"), kv_lora);
                cnt += 1;
            }
            let p = dir.join(format!("family-{idx}.gguf"));
            fs::write(&p, build_custom_gguf_bytes(cnt, &kvs, &["token_embd.weight"])).unwrap();
            let m = discover_and_parse_gguf(&p, false)
                .unwrap_or_else(|e| panic!("failed to discover HF arch '{arch_name}': {e}"));
            assert_eq!(m.hyper.arch, expected_kind, "arch mismatch for '{arch_name}'");
        }

        // Nemotron-H MoE with per-layer array `attention.head_count_kv`
        let mut nem_kv = Vec::new();
        write_kv_str_raw(&mut nem_kv, "general.architecture", "nemotron_h_moe");
        write_kv_u32_raw(&mut nem_kv, "nemotron_h_moe.block_count", 4);
        write_kv_u32_raw(&mut nem_kv, "nemotron_h_moe.embedding_length", 1024);
        write_kv_u32_raw(&mut nem_kv, "nemotron_h_moe.attention.head_count", 16);
        write_kv_u32_arr_raw(
            &mut nem_kv,
            "nemotron_h_moe.attention.head_count_kv",
            &[0, 8, 0, 8],
        );
        write_kv_u32_raw(&mut nem_kv, "nemotron_h_moe.expert_count", 16);
        write_kv_u32_raw(&mut nem_kv, "nemotron_h_moe.expert_used_count", 2);
        let nem_p = dir.join("nemotron-h-moe.gguf");
        fs::write(&nem_p, build_custom_gguf_bytes(7, &nem_kv, &["token_embd.weight"])).unwrap();
        let nem_m = discover_and_parse_gguf(&nem_p, false).expect("nemotron_h_moe");
        assert_eq!(nem_m.hyper.arch, ModelArchKind::Mixtral);
        assert_eq!(nem_m.hyper.head_count_kv, 8);
        assert_eq!(nem_m.hyper.expert_count, 16);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn warm_startup_cached_oflo_bw_prefetch_lazy_cold_tier_and_tamper_invalidation() {
        let base = std::env::temp_dir().join(format!(
            "oflo-engine-warm-startup-test-{}",
            std::process::id()
        ));
        let model_dir = base.join("model");
        let cache_dir = base.join("bw-cache");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&model_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        let s0_path = model_dir.join("sha256-shard0");
        let s1_path = model_dir.join("sha256-shard1");
        fs::write(&s0_path, build_full_moe_gguf_shard_with_payloads(0, 2, false)).unwrap();
        fs::write(&s1_path, build_full_moe_gguf_shard_with_payloads(1, 2, true)).unwrap();

        // Cold build populates the `.oflo-bw` cache atomically
        let cold_cfg = WarmStartupConfig {
            bw_cache_dir: Some(cache_dir.clone()),
            build_bw_cache_on_miss: true,
            load_vocab: false,
            static_prefetch_mode: StaticPrefetchMode::HeapCopy,
            verify_static_crc: true,
            graph_prewarm: GraphPrewarmConfig {
                enabled: false,
                ..GraphPrewarmConfig::default()
            },
            ..WarmStartupConfig::default()
        };
        let p_cold = StartupProgress::new();
        let cold = WarmStartupLoader::load(&model_dir, &cold_cfg, &p_cold).expect("cold load");
        assert!(p_cold.is_ready());
        assert!(!cold.timings.bw_cache_hit);
        assert!(cold.bw_file.is_some());
        assert_eq!(cold.static_weights.tensor_count, 2); // blk.0.attn_q + output.weight
        assert_eq!(cold.static_weights.crc_verified_tensors, 2);
        assert_eq!(cold.cold_tier.experts.len(), 4);
        assert!(cold.cold_tier.lookups.contains_key("per_layer_token_embd.weight"));
        assert_eq!(cold.cold_tier.materialized_expert_ops(), 0);

        // Warm restart hits `.oflo-bw` cache with `< 5 ms` validation + parallel static prefetch +
        // lazy cold-tier binding + optional async CUDA Graph pre-warm!
        let warm_cfg = WarmStartupConfig {
            bw_cache_dir: Some(cache_dir.clone()),
            build_bw_cache_on_miss: false,
            load_vocab: false,
            static_prefetch_mode: StaticPrefetchMode::HeapCopy,
            verify_static_crc: true,
            graph_prewarm: GraphPrewarmConfig {
                enabled: true,
                async_background: true,
                batch_buckets: vec![1, 2],
                device_index: 0,
                foreground_wait_ms: 0,
            },
            ..WarmStartupConfig::default()
        };
        let p_warm = StartupProgress::new();
        let warm = WarmStartupLoader::load(&model_dir, &warm_cfg, &p_warm).expect("warm load");
        assert!(p_warm.is_ready());
        assert!(warm.timings.bw_cache_hit, "expected warm .oflo-bw hit");
        assert!(warm.bw_validation.is_some());
        assert_eq!(warm.static_weights.tensor_count, 2);
        assert!(warm.static_weights.buffers.contains_key("output.weight"));
        assert_eq!(warm.cold_tier.experts.len(), 4);
        assert_eq!(warm.cold_tier.materialized_expert_ops(), 0);

        // Verify lazy on-demand materialization of Expert 2 and PLE Row 3!
        let slab = warm.cold_tier.read_expert_slab(0, 2, true).expect("lazy slab read");
        assert!(!slab.is_empty());
        assert_eq!(warm.cold_tier.materialized_expert_ops(), 1);
        let ple_row = warm
            .cold_tier
            .read_lookup_row("per_layer_token_embd.weight", 3)
            .expect("lazy PLE row read");
        assert_eq!(ple_row.len(), 72); // IQ4_NL cols=128 -> 72 bytes/row

        // Wait cleanly for optional async CUDA Graph pre-warm (Completed on GPU, Skipped on CPU-only)
        if let Some(handle) = warm.graph_prewarm {
            let report = handle.wait();
            assert!(
                matches!(
                    report.state,
                    GraphPrewarmState::Completed | GraphPrewarmState::Skipped
                ),
                "unexpected prewarm state: {report:?}"
            );
        }

        // Tamper 1 bit in Shard 0 tail -> fast fingerprint MUST change and reject stale `.oflo-bw`!
        drop(cold);
        {
            let mut bytes = fs::read(&s0_path).unwrap();
            let idx = bytes.len() - 9;
            bytes[idx] ^= 0x80;
            fs::write(&s0_path, &bytes).unwrap();
        }
        let p_tamper = StartupProgress::new();
        let tampered = WarmStartupLoader::load(&model_dir, &warm_cfg, &p_tamper).expect("fallback");
        assert!(
            !tampered.timings.bw_cache_hit,
            "tampered shard MUST NOT hit stale .oflo-bw cache"
        );
        assert_ne!(tampered.fingerprint.gguf_sha256, warm.fingerprint.gguf_sha256);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn parses_real_on_disk_qwen4_35b_a3b_when_present() {
        let Some(qwen4_buf) = std::env::var_os("OFLO_TEST_QWEN4_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
        else {
            return;
        };
        let qwen4_dir = qwen4_buf.as_path();
        let discovered = discover_and_parse_gguf(qwen4_dir, false).expect("parse real Qwen4-35B");
        assert_eq!(discovered.shards.len(), 2);
        assert_eq!(discovered.shards[0].split_no, 0);
        assert_eq!(discovered.shards[1].split_no, 1);
        assert_eq!(discovered.tensor_index.len(), 912);
        assert_eq!(discovered.hyper.arch, ModelArchKind::Qwen4Exp);
        assert_eq!(discovered.hyper.block_count, 41);
        assert_eq!(discovered.hyper.backbone_blocks, 40);
        assert_eq!(discovered.hyper.num_recurrent_layers(), 30);
        assert_eq!(discovered.hyper.num_attention_layers(), 10);
        assert_eq!(discovered.hyper.vocab_size, 248_320);
        assert_eq!(discovered.hyper.expert_count, 256);
        assert_eq!(discovered.hyper.expert_used_count, 8);
        assert!(discovered
            .hyper
            .ple
            .as_ref()
            .is_some_and(|p| p.head_offsets.len() == 16));
        assert!(discovered
            .tensor_index
            .contains_key("per_layer_token_embd.weight"));

        // Verify a 16 GiB Blackwell GPU budget compiles dynamically with 0 MiB WDDM spill and p_nvme == 0.
        let mut gpu16 = crate::graph_compile::HardwareBudgetSpec::from_dynamic_hardware(
            "16GB Blackwell GPU",
            16_303 * 1024 * 1024,
            None,
            32 * 1024 * 1024 * 1024,
            8,
            true,
            true,
        );
        gpu16.max_context_tokens = 65_536;
        let plan = crate::graph_compile::compile_execution_plan(discovered.hyper, &gpu16, &[]);
        assert_eq!(plan.memory.wddm_spill_bytes, 0);
        assert!(plan.memory.experts_per_layer_in_vram > 100);
        assert_eq!(plan.memory.experts_per_layer_on_nvme, 0);
        assert!(plan.pre_layer0_ple_prefetch);
        assert!(plan.mtp_enabled);
    }

    #[test]
    fn live_qwen4_35b_a3b_warm_startup_under_budget_with_lazy_cold_tier() {
        let Some(qwen4_buf) = std::env::var_os("OFLO_TEST_QWEN4_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
        else {
            return;
        };
        let qwen4_dir = qwen4_buf.as_path();

        // Prime OS metadata once, then measure warm startup end-to-end on real 32.03 GB Qwen4-35B-A3B!
        let cfg = WarmStartupConfig {
            bw_cache_dir: None,
            load_vocab: true,
            preload_mtp: false,
            static_prefetch_mode: StaticPrefetchMode::MmapPageWarm,
            graph_prewarm: GraphPrewarmConfig {
                enabled: true,
                async_background: true,
                batch_buckets: vec![1, 2, 4, 8],
                device_index: 0,
                foreground_wait_ms: 0,
            },
            ..WarmStartupConfig::default()
        };
        let p_warm = StartupProgress::new();
        let res = WarmStartupLoader::load(qwen4_dir, &cfg, &p_warm).expect("live Qwen4 warm load");

        assert!(p_warm.is_ready());
        assert_eq!(res.discovered.tensor_index.len(), 912);
        assert!(res.discovered.tokenizer.is_some());
        assert_eq!(res.cold_tier.experts.len(), 40 * 256);
        assert!(res.cold_tier.lookups.contains_key("per_layer_token_embd.weight"));
        assert!(res.cold_tier.lookups.contains_key("token_embd.weight"));
        assert!(
            res.cold_tier.total_deferred_bytes() > 27 * 1024 * 1024 * 1024,
            "expected > 27 GiB (> 90% of 32.03 GB Qwen4) deferred lazily, got {} bytes",
            res.cold_tier.total_deferred_bytes()
        );
        assert!(
            res.static_weights.bytes_prefetched > 512 * 1024 * 1024,
            "expected > 512 MiB static weights warmed, got {} bytes",
            res.static_weights.bytes_prefetched
        );
        assert!(
            res.timings.total_ms() <= 2500.0,
            "live 32.03 GB Qwen4 warm startup took {:.2} ms (target <= 2500 ms)",
            res.timings.total_ms()
        );

        // Exercise real on-demand lazy materialization on Qwen4 blk.0 E0 + PLE Shard 1 row 0!
        let exp0 = res
            .cold_tier
            .read_expert_slab(0, 0, false)
            .expect("lazy read Qwen4 blk.0 E0");
        assert!(exp0.len() > 256 * 1024);
        let ple0 = res
            .cold_tier
            .read_lookup_row("per_layer_token_embd.weight", 0)
            .expect("lazy DirectIO read Qwen4 PLE row 0");
        assert_eq!(ple0.len(), 72);

        let graph_report = res.graph_prewarm.map(GraphPrewarmHandle::wait);
        println!(
            "[oflo-engine::startup] Live 32.03 GB Qwen4-35B-A3B warm startup: total={:.1} ms \
             (fp={:.2} ms, discover+tok={:.1} ms, static_prefetch={:.1} ms [{:.2} GiB @ {:.2} GB/s], \
             lazy_bind={:.2} ms [{:.2} GiB deferred, {} experts], graph_launch={:.2} ms, graph_bg={:?})",
            res.timings.total_ms(),
            res.timings.fingerprint_ms(),
            res.timings.discover_parse_us as f64 / 1000.0,
            res.timings.static_prefetch_ms(),
            res.static_weights.bytes_prefetched as f64 / (1024.0 * 1024.0 * 1024.0),
            res.static_weights.throughput_gb_s(),
            res.timings.lazy_bind_us as f64 / 1000.0,
            res.cold_tier.total_deferred_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            res.cold_tier.experts.len(),
            res.timings.graph_prewarm_launch_us as f64 / 1000.0,
            graph_report
                .as_ref()
                .map(|r| (r.state, r.buckets_warmed.len(), r.elapsed_us / 1000)),
        );
    }

    #[test]
    fn incomplete_shards_fail_fast_with_structured_error_before_contract_validation() {
        let base = std::env::temp_dir().join(format!(
            "oflo-engine-incomplete-shards-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        // 1. 1-of-5 DeepSeek-V4.1 shape (0 tensors in shard 0 + `.part` shard 1)
        let d1 = base.join("dsv41-1of5");
        fs::create_dir_all(&d1).unwrap();
        let mut kv0 = Vec::new();
        write_kv_u32_raw(&mut kv0, "split.no", 0);
        write_kv_u32_raw(&mut kv0, "split.count", 5);
        write_kv_u32_raw(&mut kv0, "split.tensors.count", 1043);
        write_kv_str_raw(&mut kv0, "general.architecture", "deepseek41");
        write_kv_u32_raw(&mut kv0, "deepseek41.block_count", 40);
        write_kv_u32_raw(&mut kv0, "deepseek41.embedding_length", 4096);
        write_kv_u32_raw(&mut kv0, "deepseek41.attention.head_count", 32);
        fs::write(
            d1.join("DeepSeek-V4.1-00001-of-00005.gguf"),
            build_custom_gguf_bytes(7, &kv0, &[]),
        )
        .unwrap();
        // Partial download file must be ignored rather than corrupting discovery
        fs::write(
            d1.join("DeepSeek-V4.1-00002-of-00005.gguf.part"),
            build_minimal_gguf_shard(1, 5, "blk.0.attn_q.weight", false),
        )
        .unwrap();

        let err1 = discover_and_parse_gguf(&d1, false).unwrap_err();
        assert!(
            err1.contains(OFLO_CLI_ERR_INCOMPLETE_SHARDS),
            "expected {OFLO_CLI_ERR_INCOMPLETE_SHARDS}, got: {err1}"
        );
        assert!(err1.contains("\"have\":1"), "err={err1}");
        assert!(err1.contains("\"expected\":5"), "err={err1}");
        assert!(err1.contains("[1, 2, 3, 4]"), "err={err1}");
        assert!(
            !err1.contains("missing required tensor"),
            "must fail fast BEFORE ContractValidator: {err1}"
        );

        // 2. 4-of-5 cache missing shard index 4
        let d4 = base.join("dsv41-4of5");
        fs::create_dir_all(&d4).unwrap();
        for idx in 0..4u32 {
            fs::write(
                d4.join(format!("sha256-shard{idx}")),
                build_minimal_gguf_shard(idx, 5, &format!("blk.{idx}.attn_q.weight"), idx == 0),
            )
            .unwrap();
        }
        let err4 = discover_and_parse_gguf(&d4, false).unwrap_err();
        assert!(err4.contains(OFLO_CLI_ERR_INCOMPLETE_SHARDS), "err={err4}");
        assert!(err4.contains("\"have\":4"), "err={err4}");
        assert!(err4.contains("\"expected\":5"), "err={err4}");
        assert!(err4.contains("\"missing_indices\":[4]"), "err={err4}");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn active_layer_range_filters_warm_prefetch_and_preserves_contract_digest() {
        let base = std::env::temp_dir().join(format!(
            "oflo-engine-layer-range-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // Build a complete 2-layer unknown custom GGUF with real F32 tensor payloads
        // so ContractValidator::validate_with_hints runs AND WarmStartupLoader filters layers!
        let mut kvs = Vec::new();
        write_kv_str_raw(&mut kvs, "general.architecture", "acme_rpc_worker_arch");
        write_kv_u32_raw(&mut kvs, "acme_rpc_worker_arch.block_count", 2);
        write_kv_u32_raw(&mut kvs, "acme_rpc_worker_arch.embedding_length", 16);
        write_kv_u32_raw(&mut kvs, "acme_rpc_worker_arch.attention.head_count", 2);
        write_kv_u32_raw(&mut kvs, "acme_rpc_worker_arch.attention.head_count_kv", 2);
        write_kv_u32_raw(&mut kvs, "acme_rpc_worker_arch.feed_forward_length", 32);

        let tensor_specs: Vec<(String, Vec<u64>)> = vec![
            ("token_embd.weight".into(), vec![16, 32]),
            ("output_norm.weight".into(), vec![16]),
            ("blk.0.attn_norm.weight".into(), vec![16]),
            ("blk.0.ffn_norm.weight".into(), vec![16]),
            ("blk.0.attn_q.weight".into(), vec![16, 16]),
            ("blk.0.attn_k.weight".into(), vec![16, 16]),
            ("blk.0.attn_v.weight".into(), vec![16, 16]),
            ("blk.0.attn_output.weight".into(), vec![16, 16]),
            ("blk.0.ffn_gate.weight".into(), vec![16, 32]),
            ("blk.0.ffn_up.weight".into(), vec![16, 32]),
            ("blk.0.ffn_down.weight".into(), vec![32, 16]),
            ("blk.1.attn_norm.weight".into(), vec![16]),
            ("blk.1.ffn_norm.weight".into(), vec![16]),
            ("blk.1.attn_q.weight".into(), vec![16, 16]),
            ("blk.1.attn_k.weight".into(), vec![16, 16]),
            ("blk.1.attn_v.weight".into(), vec![16, 16]),
            ("blk.1.attn_output.weight".into(), vec![16, 16]),
            ("blk.1.ffn_gate.weight".into(), vec![16, 32]),
            ("blk.1.ffn_up.weight".into(), vec![16, 32]),
            ("blk.1.ffn_down.weight".into(), vec![32, 16]),
        ];

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&6u64.to_le_bytes());
        buf.extend_from_slice(&kvs);
        let mut rel = 0u64;
        for (name, dims) in &tensor_specs {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&rel.to_le_bytes());
            let blen = calc_tensor_byte_len(dims, 0).unwrap();
            rel = (rel + blen).div_ceil(32) * 32;
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.resize(buf.len() + rel as usize, 0);
        let p = base.join("custom-2l.gguf");
        fs::write(&p, &buf).unwrap();

        let full = discover_and_parse_gguf(&p, false).expect("full discovery + contract");
        let full_digest = full
            .validated_contract
            .as_ref()
            .expect("contract validated for unknown arch")
            .contract_digest;

        let worker_cfg = WarmStartupConfig {
            load_vocab: false,
            static_prefetch_mode: StaticPrefetchMode::HeapCopy,
            active_layer_range: Some(1..2),
            graph_prewarm: GraphPrewarmConfig {
                enabled: false,
                ..GraphPrewarmConfig::default()
            },
            ..WarmStartupConfig::default()
        };
        let prog = StartupProgress::new();
        let worker = WarmStartupLoader::load(&p, &worker_cfg, &prog).expect("worker warm load");
        assert_eq!(worker.discovered.active_layer_range, Some(1..2));
        assert!(!worker.discovered.is_layer_active(0));
        assert!(worker.discovered.is_layer_active(1));
        assert_eq!(
            worker
                .discovered
                .validated_contract
                .as_ref()
                .unwrap()
                .contract_digest,
            full_digest,
            "worker contract_digest must match coordinator bit-for-bit"
        );
        // Only layer 1 + non-block static weights (output_norm) should be prefetched!
        assert!(worker.static_weights.buffers.contains_key("blk.1.attn_q.weight"));
        assert!(!worker.static_weights.buffers.contains_key("blk.0.attn_q.weight"));
        assert!(worker.static_weights.buffers.contains_key("output_norm.weight"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn warm_index_sidecar_hit_invalidation_residency_and_lazy_boot_tiers() {
        let base = std::env::temp_dir().join(format!(
            "oflo-engine-warm-idx-integration-{}",
            std::process::id()
        ));
        let model_dir = base.join("model");
        let idx_dir = base.join("warm-index");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&model_dir).unwrap();
        fs::create_dir_all(&idx_dir).unwrap();

        fs::write(
            model_dir.join("sha256-shard0"),
            build_full_moe_gguf_shard_with_payloads(0, 2, false),
        )
        .unwrap();
        fs::write(
            model_dir.join("sha256-shard1"),
            build_full_moe_gguf_shard_with_payloads(1, 2, true),
        )
        .unwrap();

        // Verify lazy tier invariants (`0 ms` boot I/O on token_embd, PLE, engram*, ffn_*_exps)
        assert_eq!(
            classify_tensor_tier("token_embd.weight", 40, false),
            StartupTensorTier::LazyVerbatimLookup
        );
        assert_eq!(
            classify_tensor_tier("per_layer_token_embd.weight", 40, false),
            StartupTensorTier::LazyVerbatimLookup
        );
        assert_eq!(
            classify_tensor_tier("engram.table.weight", 40, false),
            StartupTensorTier::LazyVerbatimLookup
        );
        assert_eq!(
            classify_tensor_tier("blk.2.engram_proj.weight", 40, false),
            StartupTensorTier::LazyVerbatimLookup
        );
        assert_eq!(
            classify_tensor_tier("blk.5.ffn_gate_exps.weight", 40, false),
            StartupTensorTier::LazyColdExpert
        );
        assert_eq!(
            classify_tensor_tier("blk.5.ffn_up_exps.weight", 40, false),
            StartupTensorTier::LazyColdExpert
        );
        assert_eq!(
            classify_tensor_tier("blk.5.ffn_down_exps.weight", 40, false),
            StartupTensorTier::LazyColdExpert
        );

        let cfg = WarmStartupConfig {
            warm_index_dir: Some(idx_dir.clone()),
            bw_cache_dir: None,
            load_vocab: false,
            static_prefetch_mode: StaticPrefetchMode::HeapCopy,
            graph_prewarm: GraphPrewarmConfig {
                enabled: false,
                ..GraphPrewarmConfig::default()
            },
            ..WarmStartupConfig::default()
        };

        // 1. Cold load writes `.oflo-idx` atomically
        let p_cold = StartupProgress::new();
        let cold = WarmStartupLoader::load(&model_dir, &cfg, &p_cold).expect("cold load");
        assert!(!cold.timings.warm_index_hit);
        assert!(cold.timing_report.ready_streaming_ms <= cold.timing_report.ready_full_ms + 0.01);
        assert_eq!(
            cold.layer_residency.get(0),
            LayerResidencyState::InPinnedRam
        );

        // Lock-free monotonic residency promotion Unloaded(0) -> InPinnedRam(1) -> InVram(2)
        assert!(cold
            .layer_residency
            .promote_if_lower(0, LayerResidencyState::InVram));
        assert_eq!(cold.layer_residency.get(0), LayerResidencyState::InVram);
        assert!(!cold
            .layer_residency
            .promote_if_lower(0, LayerResidencyState::InPinnedRam));
        assert_eq!(cold.layer_residency.get(0), LayerResidencyState::InVram);

        // 2. Warm restart hits `.oflo-idx` sidecar
        let p_warm = StartupProgress::new();
        let warm = WarmStartupLoader::load(&model_dir, &cfg, &p_warm).expect("warm load");
        assert!(warm.timings.warm_index_hit, "expected .oflo-idx warm hit");
        assert!(warm.timing_report.warm_index_hit);
        assert_eq!(warm.discovered.tensor_index.len(), cold.discovered.tensor_index.len());
        assert_eq!(warm.discovered.hyper.arch, cold.discovered.hyper.arch);
        assert_eq!(warm.discovered.shards.len(), cold.discovered.shards.len());

        // 3. Corrupt `.oflo-idx` sidecar -> auto-invalidates and rebuilds cleanly!
        let idx_file =
            oflo_gguf::warm_index_sidecar_path(&idx_dir, &warm.fingerprint.gguf_sha256);
        assert!(idx_file.is_file());
        {
            let mut raw = fs::read(&idx_file).unwrap();
            let last = raw.len() - 1;
            raw[last] ^= 0x55;
            fs::write(&idx_file, &raw).unwrap();
        }
        let p_heal = StartupProgress::new();
        let healed = WarmStartupLoader::load(&model_dir, &cfg, &p_heal).expect("self-heal load");
        assert!(!healed.timings.warm_index_hit, "corrupt sidecar must rebuild");
        assert!(idx_file.is_file(), "rebuilt sidecar must be persisted atomically");

        let p_after = StartupProgress::new();
        let after = WarmStartupLoader::load(&model_dir, &cfg, &p_after).expect("post-heal hit");
        assert!(after.timings.warm_index_hit, "post-heal load must hit again");

        let _ = fs::remove_dir_all(&base);
    }
}
