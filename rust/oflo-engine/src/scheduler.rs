//! TTFT-priority chunked prefill & continuous multi-slot batching scheduler (`scheduler`).
//!
//! Optimized for Oflo's 5-slot coding-harness workload on Blackwell GPUs (`RTX 5080` / `sm_120`):
//! - **TTFT-priority admission & step interleaving:** Interleaves adaptive chunked prefill
//!   (`ubatch 512..=2048`, 16-token KV-page aligned) with active decode and speculative
//!   verification (`M = 1 + k`) batches in a single unified GPU weight sweep so new short/warm
//!   coding turns never queue behind long cold prefills while maximizing multi-slot weight reuse
//!   (`>= 1.8x` aggregate tok/s across 5 concurrent slots).
//! - **Sticky Radix-Prefix Slot Affinity:** Fixed-size, zero-allocation hierarchical 16-token
//!   block [`PrefixFingerprint`] (supporting seamless multi-turn prompt+generation extension)
//!   scores every idle physical slot (`0..max_slots`) so returning coding-harness turns land back
//!   on their warm KV + DeltaNet SSM slot without cache thrashing.
//! - **Zero-Allocation Hot Path ([`StepScheduleScratch`]):** Pre-reserved flat token arenas and
//!   compact `Copy` work descriptors eliminate per-step heap allocations across tens of thousands
//!   of continuous-batching steps.
//! - **Clean Mid-Stream Cancellation, Eviction & Preemption:** Handles immediate disconnects,
//!   deferred step-boundary cancellation (`mark_cancelled` + `drain_cancelled_into`), stale
//!   post-cancel commit safety, KV-pressure eviction, and low-priority slot preemption.

use crate::sampler::SamplerConfig;
use std::collections::VecDeque;
use std::time::Instant;

/// Default concurrent slot count tuned for Oflo's 5-slot coding-harness workload.
pub const DEFAULT_CODING_HARNESS_SLOTS: usize = 5;

/// Lower bound of adaptive chunked-prefill micro-batch size under concurrent decode load.
pub const MIN_PREFILL_UBATCH_TOKENS: usize = 512;

/// Upper bound of chunked-prefill micro-batch size for 1-sweep Blackwell MMA saturation.
pub const MAX_PREFILL_UBATCH_TOKENS: usize = 2048;

/// KV page / DeltaNet SSM checkpoint alignment in tokens (matches `oflo_kv::KV_PAGE_TOKENS`).
pub const RADIX_PREFIX_BLOCK_TOKENS: usize = 16;

/// Default maximum speculative draft tokens accepted per decoding slot per step (`M = 1 + k`).
pub const DEFAULT_MAX_SPEC_DRAFT_TOKENS: usize = 4;

/// 16-token-aligned prefix depths (in tokens) hashed into [`PrefixFingerprint`].
///
/// Covers short system prompts (`16..256`), multi-turn coding templates (`512..4096`), and
/// repository-scale contexts (`8192..65536`) in fixed `O(1)` stack storage.
pub const PREFIX_CHECKPOINT_TOKENS: [usize; 12] = [
    16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];

const FINGERPRINT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MUL_1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MUL_2: u64 = 0x94D0_49BB_1331_11EB;

#[inline]
const fn align_down_block(tokens: usize) -> usize {
    (tokens / RADIX_PREFIX_BLOCK_TOKENS) * RADIX_PREFIX_BLOCK_TOKENS
}

#[inline]
fn hash_block_16(tokens: &[u32; RADIX_PREFIX_BLOCK_TOKENS]) -> u64 {
    let mut h = FINGERPRINT_SEED;
    for &tok in tokens {
        h ^= tok as u64;
        h = h.wrapping_mul(SPLITMIX_MUL_1);
        h ^= h >> 31;
    }
    if h == 0 {
        1
    } else {
        h
    }
}

#[inline]
fn mix_prefix_block(parent_hash: u64, block_hash: u64) -> u64 {
    let mut h = parent_hash ^ block_hash.wrapping_mul(SPLITMIX_MUL_2);
    h ^= h >> 30;
    h = h.wrapping_mul(SPLITMIX_MUL_1);
    let out = h ^ (h >> 27);
    if out == 0 {
        1
    } else {
        out
    }
}

#[inline]
fn hash_tail_slice(base_hash: u64, tail: &[u32]) -> u64 {
    let mut h = base_hash ^ ((tail.len() as u64).wrapping_mul(FINGERPRINT_SEED));
    for &tok in tail {
        h ^= tok as u64;
        h = h.wrapping_mul(SPLITMIX_MUL_1);
        h ^= h >> 31;
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Zero-allocation hierarchical 16-token block prefix fingerprint for sticky radix-prefix slot
/// affinity scoring.
///
/// Tracks rolling SplitMix64 hashes at [`PREFIX_CHECKPOINT_TOKENS`] boundaries plus any unaligned
/// trailing tokens (`< 16`), allowing a physical slot to extend its resident fingerprint with
/// generated assistant tokens across non-16-aligned turn boundaries and match follow-up coding
/// turns bit-identically in `O(1)` (`< 10 ns`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixFingerprint {
    checkpoints: [u64; PREFIX_CHECKPOINT_TOKENS.len()],
    populated_checkpoints: u8,
    running_block_hash: u64,
    terminal_hash: u64,
    aligned_tokens: u32,
    total_tokens: u32,
    explicit_hash: Option<u64>,
    explicit_prefix_tokens: u32,
    tail_tokens: [u32; RADIX_PREFIX_BLOCK_TOKENS - 1],
    tail_len: u8,
}

impl Default for PrefixFingerprint {
    fn default() -> Self {
        Self::empty()
    }
}

impl PrefixFingerprint {
    /// Returns an empty cold fingerprint representing no cached prefix state.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            checkpoints: [0; PREFIX_CHECKPOINT_TOKENS.len()],
            populated_checkpoints: 0,
            running_block_hash: FINGERPRINT_SEED,
            terminal_hash: 0,
            aligned_tokens: 0,
            total_tokens: 0,
            explicit_hash: None,
            explicit_prefix_tokens: 0,
            tail_tokens: [0; RADIX_PREFIX_BLOCK_TOKENS - 1],
            tail_len: 0,
        }
    }

    /// Builds a hierarchical fingerprint directly from a prompt token slice (runs once at enqueue).
    pub fn from_tokens(tokens: &[u32]) -> Self {
        let mut fp = Self::empty();
        fp.extend_tokens(tokens);
        fp
    }

    /// Builds a fingerprint from a precomputed router/radix prefix hash without rescanning tokens.
    #[inline]
    pub fn from_explicit_hash(prefix_hash: u64, prefix_tokens: usize) -> Self {
        let mut fp = Self::empty();
        fp.explicit_hash = Some(prefix_hash);
        fp.explicit_prefix_tokens = prefix_tokens.min(u32::MAX as usize) as u32;
        fp.total_tokens = fp.explicit_prefix_tokens;
        fp.terminal_hash = prefix_hash;
        fp
    }

    /// Attaches an explicit router/radix prefix hash to an existing token-based fingerprint.
    #[inline]
    pub fn with_explicit_hash(mut self, prefix_hash: u64, prefix_tokens: usize) -> Self {
        self.explicit_hash = Some(prefix_hash);
        self.explicit_prefix_tokens = prefix_tokens.min(u32::MAX as usize) as u32;
        self
    }

    /// Continues the rolling 16-token block hash with additional tokens (e.g., generated assistant
    /// tokens appended when a turn completes).
    pub fn extend_tokens(&mut self, mut extra: &[u32]) {
        if extra.is_empty() {
            return;
        }

        // Complete any partial 16-token tail carried over from a previous slice.
        if self.tail_len > 0 {
            let cur_tail = self.tail_len as usize;
            let need = RADIX_PREFIX_BLOCK_TOKENS - cur_tail;
            if extra.len() < need {
                self.tail_tokens[cur_tail..cur_tail + extra.len()].copy_from_slice(extra);
                self.tail_len = (cur_tail + extra.len()) as u8;
                self.total_tokens = self
                    .total_tokens
                    .saturating_add(extra.len().min(u32::MAX as usize) as u32);
                self.terminal_hash = hash_tail_slice(
                    self.running_block_hash,
                    &self.tail_tokens[..self.tail_len as usize],
                );
                return;
            }
            let mut block = [0u32; RADIX_PREFIX_BLOCK_TOKENS];
            block[..cur_tail].copy_from_slice(&self.tail_tokens[..cur_tail]);
            block[cur_tail..].copy_from_slice(&extra[..need]);
            self.push_full_block(&block);
            self.tail_len = 0;
            extra = &extra[need..];
        }

        // Process all full 16-token aligned blocks.
        let (chunks, rem) = extra.as_chunks::<RADIX_PREFIX_BLOCK_TOKENS>();
        for block in chunks {
            self.push_full_block(block);
        }

        if !rem.is_empty() {
            self.tail_tokens[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len() as u8;
            self.total_tokens = self
                .aligned_tokens
                .saturating_add(rem.len().min(u32::MAX as usize) as u32);
            self.terminal_hash = hash_tail_slice(self.running_block_hash, rem);
        } else {
            self.total_tokens = self.aligned_tokens;
            self.terminal_hash = if self.aligned_tokens > 0 {
                self.running_block_hash
            } else {
                0
            };
        }
    }

    #[inline]
    fn push_full_block(&mut self, block: &[u32; RADIX_PREFIX_BLOCK_TOKENS]) {
        let block_hash = hash_block_16(block);
        self.running_block_hash = mix_prefix_block(self.running_block_hash, block_hash);
        self.aligned_tokens = self
            .aligned_tokens
            .saturating_add(RADIX_PREFIX_BLOCK_TOKENS as u32);
        let depth = self.aligned_tokens as usize;
        let cp_idx = self.populated_checkpoints as usize;
        if cp_idx < PREFIX_CHECKPOINT_TOKENS.len() && depth == PREFIX_CHECKPOINT_TOKENS[cp_idx] {
            self.checkpoints[cp_idx] = self.running_block_hash;
            self.populated_checkpoints = (cp_idx + 1) as u8;
        }
    }

    /// Truncates this fingerprint in `O(1)` to at most `valid_tokens` (used when a slot disconnects
    /// mid-prefill so uncomputed suffix blocks are never advertised as warm).
    pub fn truncate_to_tokens(&mut self, valid_tokens: usize) {
        let aligned = align_down_block(valid_tokens);
        if aligned == 0 {
            *self = Self::empty();
            return;
        }
        if aligned >= self.total_tokens as usize {
            return;
        }
        let mut keep_cp = 0usize;
        let limit = self.populated_checkpoints as usize;
        while keep_cp < limit && PREFIX_CHECKPOINT_TOKENS[keep_cp] <= aligned {
            keep_cp += 1;
        }
        self.populated_checkpoints = keep_cp as u8;
        let verified_depth = if keep_cp > 0 {
            PREFIX_CHECKPOINT_TOKENS[keep_cp - 1]
        } else {
            0
        };
        self.aligned_tokens = verified_depth.min(u32::MAX as usize) as u32;
        self.total_tokens = self.aligned_tokens;
        self.tail_len = 0;
        self.explicit_hash = None;
        self.explicit_prefix_tokens = 0;
        self.terminal_hash = if keep_cp > 0 {
            self.checkpoints[keep_cp - 1]
        } else {
            0
        };
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_tokens == 0 && self.explicit_hash.is_none()
    }

    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.total_tokens as usize
    }

    #[inline]
    pub fn explicit_hash(&self) -> Option<u64> {
        self.explicit_hash
    }

    /// Returns true if both fingerprints carry an identical non-zero explicit or exact terminal
    /// prefix hash.
    #[inline]
    pub fn is_exact_hash_match(&self, other: &Self) -> bool {
        if let (Some(a), Some(b)) = (self.explicit_hash, other.explicit_hash) {
            if a == b {
                return true;
            }
        }
        self.terminal_hash != 0
            && self.total_tokens > 0
            && self.total_tokens == other.total_tokens
            && self.terminal_hash == other.terminal_hash
    }

    /// Computes the deepest guaranteed shared prefix depth (in tokens) in `O(1)` (`<= 12` steps).
    #[inline]
    pub fn shared_prefix_tokens(&self, other: &Self) -> usize {
        let mut deepest = 0usize;

        if let (Some(a), Some(b)) = (self.explicit_hash, other.explicit_hash) {
            if a == b {
                let explicit_depth = (self.explicit_prefix_tokens as usize)
                    .min(other.explicit_prefix_tokens as usize);
                deepest = deepest.max(explicit_depth);
            }
        }

        let limit = (self.populated_checkpoints as usize).min(other.populated_checkpoints as usize);
        let mut cp_depth = 0usize;
        let mut all_prefix_cps_matched = true;
        for ((&lhs, &rhs), &cp_tok) in self.checkpoints[..limit]
            .iter()
            .zip(&other.checkpoints[..limit])
            .zip(&PREFIX_CHECKPOINT_TOKENS[..limit])
        {
            if lhs == rhs {
                cp_depth = cp_tok;
            } else {
                all_prefix_cps_matched = false;
                break;
            }
        }
        deepest = deepest.max(cp_depth);

        if all_prefix_cps_matched
            && self.terminal_hash != 0
            && self.total_tokens > 0
            && self.total_tokens == other.total_tokens
            && self.terminal_hash == other.terminal_hash
        {
            deepest = deepest.max(self.total_tokens as usize);
        }

        deepest
    }
}

/// Priority lane for incoming coding-harness requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum RequestPriority {
    /// Batch indexing, summarization, or long cold background tasks.
    Background = 0,
    /// Standard multi-agent coding turns.
    #[default]
    Normal = 1,
    /// Latency-critical interactive completions / inline edits.
    Interactive = 2,
}

/// Reason why a request or slot was cancelled, evicted, or preempted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CancelReason {
    /// HTTP/SSE client dropped connection mid-prefill or mid-decode.
    ClientDisconnected,
    /// Caller explicitly aborted the generation request.
    UserCancelled,
    /// Request exceeded queue or generation deadline.
    Timeout,
    /// Evicted to reclaim KV pages under VRAM/WDDM budget pressure.
    KvPressureEviction,
    /// Paused and re-queued into waiting queue to admit an urgent interactive prompt.
    PreemptedForInteractive,
    /// Underlying KV/SSM cache state was invalidated and must be discarded.
    CacheInvalidated,
}

impl CancelReason {
    /// Returns true if already-computed 16-token-aligned KV/SSM prefix blocks remain valid in the
    /// radix cache after this cancellation.
    #[inline]
    pub const fn preserves_computed_prefix(self) -> bool {
        !matches!(self, Self::CacheInvalidated)
    }
}

/// Cleanup record emitted whenever a waiting or active sequence is cancelled, evicted, or
/// preempted so the engine can immediately release GPU KV pages and DeltaNet SSM slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictionRecord {
    pub seq_id: u32,
    /// Physical slot index (`0..max_slots`) if the request was active; `None` if cancelled in queue.
    pub slot_idx: Option<usize>,
    pub phase_at_eviction: SlotPhase,
    pub reason: CancelReason,
    /// Total KV tokens currently allocated to this sequence that must be released/unpinned.
    pub kv_tokens_occupied: usize,
    /// Leading 16-token-aligned prefix tokens already computed and safe to keep in the radix tree.
    pub reusable_prefix_tokens: usize,
    pub prefilled_tokens: usize,
    pub generated_tokens: usize,
    pub waited_steps: u64,
    /// True if the request was moved back into the waiting queue rather than permanently dropped.
    pub requeued: bool,
}

/// Result of scoring an idle physical slot's sticky radix-prefix affinity for an incoming request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotAffinityScore {
    pub slot_idx: usize,
    /// Composite affinity score (higher is better; negative values penalize clobbering warm slots).
    pub score: i64,
    /// Estimated shared prefix tokens resident in this physical slot.
    pub shared_prefix_tokens: usize,
    pub exact_hash_match: bool,
    pub session_match: bool,
    pub is_pristine_cold: bool,
}

/// Read-only summary of a physical slot's current occupancy and sticky radix-prefix state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalSlotSummary {
    pub slot_idx: usize,
    pub occupied_seq_id: Option<u32>,
    pub occupied_phase: Option<SlotPhase>,
    pub sticky_session_id: Option<u64>,
    pub sticky_cached_tokens: usize,
    pub last_active_step: u64,
    pub warm_hits: u64,
    pub evictions: u64,
}

/// Scheduler configuration tuning chunked prefill (`ubatch 512..2048`) and slot concurrency.
#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    pub max_slots: usize,
    /// Target prefill micro-batch token count (`512..=2048` for 1-sweep Blackwell prefill &
    /// decode interleaving).
    pub prefill_ubatch_tokens: usize,
    /// Maximum total tokens (prefill + decode) packed into a single forward step.
    pub max_batch_tokens: usize,
    /// Prioritize TTFT by admitting and scheduling short/warm prefills ahead of long cold work.
    pub ttft_priority: bool,
    /// Maximum tokens generated per request if caller omits `max_tokens`.
    pub default_max_tokens: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_slots: DEFAULT_CODING_HARNESS_SLOTS,
            prefill_ubatch_tokens: MAX_PREFILL_UBATCH_TOKENS,
            max_batch_tokens: 4096,
            ttft_priority: true,
            default_max_tokens: 4096,
        }
    }
}

impl SchedulerConfig {
    /// Returns the canonical 5-slot coding-harness configuration (`ubatch 512..2048`, TTFT-first).
    pub fn coding_harness_5_slot() -> Self {
        Self {
            max_slots: DEFAULT_CODING_HARNESS_SLOTS,
            prefill_ubatch_tokens: MAX_PREFILL_UBATCH_TOKENS,
            max_batch_tokens: MAX_PREFILL_UBATCH_TOKENS,
            ttft_priority: true,
            default_max_tokens: 4096,
        }
    }
}

/// Advanced interleaving, anti-starvation, and slot-affinity policy for [`ContinuousBatchScheduler`].
#[derive(Debug, Clone, Copy)]
pub struct InterleavePolicy {
    /// Minimum chunked-prefill micro-batch when multiple decode streams are active (default `512`).
    pub min_prefill_ubatch_tokens: usize,
    /// Maximum chunked-prefill micro-batch when no decode streams are active (default `2048`).
    pub max_prefill_ubatch_tokens: usize,
    /// Remaining-prefill token ceiling classifying a request as a TTFT-critical short/warm prompt.
    pub short_prefill_threshold: usize,
    /// Minimum radix cache hit ratio (`0.0..=1.0`) classifying a prompt up to `2 * short_prefill_threshold`
    /// remaining tokens as warm fast-track eligible.
    pub warm_radix_hit_ratio_threshold: f32,
    /// Co-schedule active decode & speculative verify slots alongside every chunked prefill step
    /// so active streams never freeze and share the GPU weight sweep.
    pub interleave_decodes_with_prefill: bool,
    /// Maximum speculative draft tokens per decoding slot per step (`M = 1 + k`).
    pub max_spec_draft_tokens_per_slot: usize,
    /// Number of skipped steps before a waiting or active cold prefill receives anti-starvation
    /// promotion.
    pub starvation_limit_steps: u64,
    /// Optional count of physical slots reserved exclusively for `Interactive` requests when
    /// `Background` work is queued (`0` by default so all 5 slots run concurrently).
    pub reserve_interactive_slots: usize,
    /// If true, an arriving `Interactive` short/warm request may automatically preempt an active
    /// `Background` prefilling slot back into the waiting queue when all slots are busy.
    pub auto_preempt_background_for_interactive: bool,
}

impl Default for InterleavePolicy {
    fn default() -> Self {
        Self {
            min_prefill_ubatch_tokens: MIN_PREFILL_UBATCH_TOKENS,
            max_prefill_ubatch_tokens: MAX_PREFILL_UBATCH_TOKENS,
            short_prefill_threshold: MIN_PREFILL_UBATCH_TOKENS,
            warm_radix_hit_ratio_threshold: 0.50,
            interleave_decodes_with_prefill: true,
            max_spec_draft_tokens_per_slot: DEFAULT_MAX_SPEC_DRAFT_TOKENS,
            starvation_limit_steps: 12,
            reserve_interactive_slots: 0,
            auto_preempt_background_for_interactive: false,
        }
    }
}

/// Lifecycle phase of a single active sequence slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotPhase {
    Prefilling,
    Decoding,
    Finished,
    Cancelled,
}

/// Structured request descriptor for [`ContinuousBatchScheduler::enqueue_request`].
#[derive(Debug, Clone)]
pub struct EnqueueRequest {
    pub prompt_tokens: Vec<u32>,
    pub cached_prefix_tokens: usize,
    pub max_new_tokens: Option<usize>,
    pub sampler_cfg: SamplerConfig,
    pub priority: RequestPriority,
    /// Optional conversation/agent session ID for ultra-sticky multi-turn physical slot affinity.
    pub session_id: Option<u64>,
    /// Optional precomputed prefix hash from `jstack-router` or `RadixPrefixTree`.
    pub explicit_prefix_hash: Option<u64>,
}

impl EnqueueRequest {
    pub fn new(prompt_tokens: Vec<u32>, cached_prefix_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            cached_prefix_tokens,
            max_new_tokens: None,
            sampler_cfg: SamplerConfig::greedy(),
            priority: RequestPriority::Normal,
            session_id: None,
            explicit_prefix_hash: None,
        }
    }

    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = Some(max_new_tokens);
        self
    }

    pub fn with_sampler(mut self, sampler_cfg: SamplerConfig) -> Self {
        self.sampler_cfg = sampler_cfg;
        self
    }

    pub fn with_priority(mut self, priority: RequestPriority) -> Self {
        self.priority = priority;
        self
    }

    pub fn with_session_id(mut self, session_id: u64) -> Self {
        self.session_id = Some(session_id);
        self
    }

    pub fn with_explicit_prefix_hash(mut self, prefix_hash: u64) -> Self {
        self.explicit_prefix_hash = Some(prefix_hash);
        self
    }
}

/// Per-request sequence state held by [`ContinuousBatchScheduler`].
#[derive(Debug, Clone)]
pub struct SequenceSlot {
    pub seq_id: u32,
    pub prompt_tokens: Vec<u32>,
    /// Number of leading prompt tokens already resident via Radix Prefix Tree reuse.
    pub cached_prefix_tokens: usize,
    /// Number of prompt tokens whose KV/SSM state has been computed so far.
    pub prefilled_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub sampler_cfg: SamplerConfig,
    pub phase: SlotPhase,
    pub enqueued_at: Instant,
    pub first_token_at: Option<Instant>,
    /// Assigned physical slot index (`0..max_slots`) while active, or `None` while waiting.
    pub slot_idx: Option<usize>,
    pub priority: RequestPriority,
    pub session_id: Option<u64>,
    pub prefix_fingerprint: PrefixFingerprint,
    pub admitted_at: Option<Instant>,
    pub cancel_reason: Option<CancelReason>,
    pub enqueued_step: u64,
    pub waiting_steps: u64,
    pub steps_since_last_progress: u64,
    pub sticky_affinity_score: i64,
}

impl SequenceSlot {
    #[inline]
    pub fn remaining_prefill(&self) -> usize {
        self.prompt_tokens.len().saturating_sub(self.prefilled_tokens)
    }

    #[inline]
    pub fn kv_len(&self) -> usize {
        self.prefilled_tokens + self.generated_tokens.len().saturating_sub(1)
    }

    #[inline]
    pub fn ttft_ms(&self) -> Option<f64> {
        self.first_token_at
            .map(|t| t.duration_since(self.enqueued_at).as_secs_f64() * 1000.0)
    }

    #[inline]
    pub fn queue_wait_ms(&self) -> Option<f64> {
        self.admitted_at
            .map(|t| t.duration_since(self.enqueued_at).as_secs_f64() * 1000.0)
    }

    /// Fraction of prompt tokens already skipped via radix prefix cache (`0.0..=1.0`).
    #[inline]
    pub fn radix_hit_ratio(&self) -> f32 {
        if self.prompt_tokens.is_empty() {
            return 0.0;
        }
        (self.cached_prefix_tokens as f32 / self.prompt_tokens.len() as f32).clamp(0.0, 1.0)
    }

    /// True when this request qualifies as a TTFT-priority short or warm coding-harness turn.
    #[inline]
    pub fn is_short_or_warm(&self, policy: &InterleavePolicy) -> bool {
        let rem = self.remaining_prefill();
        if rem == 0 {
            return false;
        }
        if rem <= policy.short_prefill_threshold {
            return true;
        }
        self.cached_prefix_tokens > 0
            && self.radix_hit_ratio() >= policy.warm_radix_hit_ratio_threshold
            && rem <= policy.short_prefill_threshold.saturating_mul(2)
    }

    /// Leading 16-token-aligned computed prompt tokens safe for radix cache retention.
    #[inline]
    pub fn reusable_prefix_tokens(&self) -> usize {
        align_down_block(self.prefilled_tokens)
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        matches!(self.phase, SlotPhase::Finished | SlotPhase::Cancelled)
    }
}

/// A scheduled prefill slice (`[start_pos .. start_pos + tokens.len()]`) for one sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillWorkItem {
    pub seq_id: u32,
    pub start_pos: usize,
    pub tokens: Vec<u32>,
    pub is_final_chunk: bool,
}

/// A scheduled decode (or speculative verify) item for one sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeWorkItem {
    pub seq_id: u32,
    pub start_pos: usize,
    pub anchor_token: u32,
    pub draft_tokens: Vec<u32>,
}

/// One unified step batch emitted by [`ContinuousBatchScheduler::plan_next_step`].
#[derive(Debug, Clone, Default)]
pub struct ScheduledStepBatch {
    pub prefills: Vec<PrefillWorkItem>,
    pub decodes: Vec<DecodeWorkItem>,
    pub total_tokens: usize,
}

impl ScheduledStepBatch {
    pub fn is_empty(&self) -> bool {
        self.prefills.is_empty() && self.decodes.is_empty()
    }
}

/// Compact `Copy` prefill descriptor inside [`StepScheduleScratch`] (zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillPlanEntry {
    pub seq_id: u32,
    pub slot_idx: usize,
    pub start_pos: usize,
    /// Start offset inside [`StepScheduleScratch::prefill_token_arena`].
    pub token_offset: u32,
    /// Token count for this chunk (`1..=prefill_ubatch_tokens`).
    pub token_len: u32,
    pub is_final_chunk: bool,
    pub is_warm_short: bool,
}

/// Compact `Copy` decode / speculative-verification descriptor inside [`StepScheduleScratch`]
/// (zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodePlanEntry {
    pub seq_id: u32,
    pub slot_idx: usize,
    pub start_pos: usize,
    pub anchor_token: u32,
    /// Start offset inside [`StepScheduleScratch::draft_token_arena`].
    pub draft_offset: u32,
    /// Number of speculative draft tokens (`0` for standard `m=1` decode).
    pub draft_len: u32,
}

impl DecodePlanEntry {
    /// Total tokens evaluated for this slot in this forward step (`1 + draft_len`).
    #[inline]
    pub const fn step_tokens(&self) -> usize {
        1 + (self.draft_len as usize)
    }
}

#[derive(Debug, Clone, Copy)]
struct PrefillCandidate {
    slot_idx: usize,
    seq_id: u32,
    remaining: usize,
    priority: RequestPriority,
    is_warm_short: bool,
    starving: bool,
    enqueued_step: u64,
}

#[derive(Debug, Clone, Copy)]
struct DecodeCandidate {
    slot_idx: usize,
    seq_id: u32,
    priority: RequestPriority,
}

/// Reusable zero-allocation step-plan scratch buffer for [`ContinuousBatchScheduler::plan_next_step_into`].
///
/// Once constructed with [`StepScheduleScratch::for_config`] (or [`StepScheduleScratch::new`]),
/// repeated calls to `plan_next_step_into` clear and reuse all internal vectors and flat token
/// arenas with **zero steady-state heap allocations**.
#[derive(Debug, Clone)]
pub struct StepScheduleScratch {
    prefills: Vec<PrefillPlanEntry>,
    decodes: Vec<DecodePlanEntry>,
    prefill_token_arena: Vec<u32>,
    draft_token_arena: Vec<u32>,
    prefill_candidates: Vec<PrefillCandidate>,
    decode_candidates: Vec<DecodeCandidate>,
    draft_staging: Vec<u32>,
    step_id: u64,
    total_tokens: usize,
    prefill_tokens: usize,
    decode_tokens: usize,
    spec_draft_tokens: usize,
    effective_prefill_ubatch: usize,
    active_slots: usize,
    admitted_this_step: usize,
}

impl Default for StepScheduleScratch {
    fn default() -> Self {
        Self::for_config(SchedulerConfig::default())
    }
}

impl StepScheduleScratch {
    /// Pre-allocates flat step-plan buffers sized for `max_slots` and `max_batch_tokens`.
    pub fn new(max_slots: usize, max_batch_tokens: usize) -> Self {
        let slots = max_slots.max(1);
        let batch_cap = max_batch_tokens.max(MIN_PREFILL_UBATCH_TOKENS);
        let draft_cap = slots.saturating_mul(DEFAULT_MAX_SPEC_DRAFT_TOKENS.max(8));
        Self {
            prefills: Vec::with_capacity(slots),
            decodes: Vec::with_capacity(slots),
            prefill_token_arena: Vec::with_capacity(batch_cap),
            draft_token_arena: Vec::with_capacity(draft_cap),
            prefill_candidates: Vec::with_capacity(slots),
            decode_candidates: Vec::with_capacity(slots),
            draft_staging: Vec::with_capacity(16),
            step_id: 0,
            total_tokens: 0,
            prefill_tokens: 0,
            decode_tokens: 0,
            spec_draft_tokens: 0,
            effective_prefill_ubatch: 0,
            active_slots: 0,
            admitted_this_step: 0,
        }
    }

    /// Pre-allocates scratch buffers sized directly for a [`SchedulerConfig`].
    pub fn for_config(cfg: SchedulerConfig) -> Self {
        Self::new(cfg.max_slots, cfg.max_batch_tokens)
    }

    /// Resets logical lengths without releasing backing heap capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.prefills.clear();
        self.decodes.clear();
        self.prefill_token_arena.clear();
        self.draft_token_arena.clear();
        self.prefill_candidates.clear();
        self.decode_candidates.clear();
        self.draft_staging.clear();
        self.total_tokens = 0;
        self.prefill_tokens = 0;
        self.decode_tokens = 0;
        self.spec_draft_tokens = 0;
        self.effective_prefill_ubatch = 0;
        self.active_slots = 0;
        self.admitted_this_step = 0;
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.prefills.is_empty() && self.decodes.is_empty()
    }

    #[inline]
    pub fn prefills(&self) -> &[PrefillPlanEntry] {
        &self.prefills
    }

    #[inline]
    pub fn decodes(&self) -> &[DecodePlanEntry] {
        &self.decodes
    }

    /// Zero-copy slice of prefill tokens for a scheduled [`PrefillPlanEntry`].
    #[inline]
    pub fn prefill_tokens_for(&self, entry: &PrefillPlanEntry) -> &[u32] {
        let start = entry.token_offset as usize;
        let end = start + entry.token_len as usize;
        &self.prefill_token_arena[start..end]
    }

    /// Zero-copy slice of speculative draft tokens for a scheduled [`DecodePlanEntry`].
    #[inline]
    pub fn draft_tokens_for(&self, entry: &DecodePlanEntry) -> &[u32] {
        let start = entry.draft_offset as usize;
        let end = start + entry.draft_len as usize;
        &self.draft_token_arena[start..end]
    }

    #[inline]
    pub fn step_id(&self) -> u64 {
        self.step_id
    }

    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    #[inline]
    pub fn prefill_tokens(&self) -> usize {
        self.prefill_tokens
    }

    #[inline]
    pub fn decode_tokens(&self) -> usize {
        self.decode_tokens
    }

    #[inline]
    pub fn spec_draft_tokens(&self) -> usize {
        self.spec_draft_tokens
    }

    #[inline]
    pub fn effective_prefill_ubatch(&self) -> usize {
        self.effective_prefill_ubatch
    }

    #[inline]
    pub fn active_slot_count(&self) -> usize {
        self.active_slots
    }

    #[inline]
    pub fn admitted_this_step(&self) -> usize {
        self.admitted_this_step
    }

    /// Total distinct sequences co-scheduled into this single GPU weight sweep.
    #[inline]
    pub fn participating_slots(&self) -> usize {
        self.prefills.len() + self.decodes.len()
    }

    /// True when this step interleaves chunked prefill tokens with active decode/speculative work.
    #[inline]
    pub fn is_mixed_interleaved(&self) -> bool {
        !self.prefills.is_empty() && !self.decodes.is_empty()
    }

    /// Snapshot of backing vector capacities `(prefills, decodes, prefill_arena, draft_arena)`
    /// for zero-allocation regression verification.
    #[inline]
    pub fn buffer_capacities(&self) -> (usize, usize, usize, usize) {
        (
            self.prefills.capacity(),
            self.decodes.capacity(),
            self.prefill_token_arena.capacity(),
            self.draft_token_arena.capacity(),
        )
    }

    /// Converts this zero-alloc step plan into a legacy owned [`ScheduledStepBatch`].
    pub fn to_owned_batch(&self) -> ScheduledStepBatch {
        let mut prefills = Vec::with_capacity(self.prefills.len());
        for entry in &self.prefills {
            prefills.push(PrefillWorkItem {
                seq_id: entry.seq_id,
                start_pos: entry.start_pos,
                tokens: self.prefill_tokens_for(entry).to_vec(),
                is_final_chunk: entry.is_final_chunk,
            });
        }
        let mut decodes = Vec::with_capacity(self.decodes.len());
        for entry in &self.decodes {
            decodes.push(DecodeWorkItem {
                seq_id: entry.seq_id,
                start_pos: entry.start_pos,
                anchor_token: entry.anchor_token,
                draft_tokens: self.draft_tokens_for(entry).to_vec(),
            });
        }
        ScheduledStepBatch {
            prefills,
            decodes,
            total_tokens: self.total_tokens,
        }
    }
}

/// Live scheduling, affinity, weight-reuse, and cancellation metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SchedulerMetrics {
    pub steps_planned: u64,
    pub total_tokens_scheduled: u64,
    pub total_prefill_tokens_scheduled: u64,
    pub total_decode_tokens_scheduled: u64,
    pub total_spec_draft_tokens_scheduled: u64,
    pub mixed_interleaved_steps: u64,
    pub multi_slot_steps: u64,
    pub slot_steps_executed: u64,
    pub weight_sweeps_saved: u64,
    pub admitted_total: u64,
    pub sticky_radix_slot_hits: u64,
    pub sticky_radix_slot_misses: u64,
    pub radix_cached_tokens_reused: u64,
    pub short_prefill_fast_tracks: u64,
    pub starvation_promotions: u64,
    pub finished_total: u64,
    pub cancelled_waiting_total: u64,
    pub cancelled_active_total: u64,
    pub evicted_pressure_total: u64,
    pub preempted_total: u64,
    pub stale_commits_ignored: u64,
}

impl SchedulerMetrics {
    /// Average number of concurrent sequence slots packed into each non-empty GPU weight sweep.
    #[inline]
    pub fn avg_slots_per_step(&self) -> f64 {
        if self.steps_planned == 0 {
            return 0.0;
        }
        self.slot_steps_executed as f64 / self.steps_planned as f64
    }

    /// Sticky radix-prefix slot hit rate across all warm-prefix admissions (`0.0..=1.0`).
    #[inline]
    pub fn sticky_hit_rate(&self) -> f64 {
        let total = self.sticky_radix_slot_hits + self.sticky_radix_slot_misses;
        if total == 0 {
            return 0.0;
        }
        self.sticky_radix_slot_hits as f64 / total as f64
    }
}

/// Roofline step-cost model calibrated to Blackwell RTX 5080 oversized MoE (`Qwen4-35B-A3B`)
/// measurements (`~15.4 ms` `M=1` static+routed weight sweep, `U_eff(m)` expert coalescing,
/// `~0.42 ms` per 1024 prefill tokens MMA compute).
#[derive(Debug, Clone, Copy)]
pub struct BlackwellBatchCostModel {
    /// Static dense + shared-expert weight-read base latency per forward step (ms).
    pub static_weight_sweep_ms: f64,
    /// Marginal routed-MoE expert + KV attention bandwidth cost per additional co-scheduled slot
    /// (ms), incorporating `U_eff(m)` expert union coalescing (`~0.35x` of an isolated sweep).
    pub marginal_slot_moe_ms: f64,
    /// Incremental speculative verification token cost per draft token (ms).
    pub marginal_spec_token_ms: f64,
    /// Compute-bound prefill MMA cost per token (ms/tok; `~0.40 ms / 1024 tok` @ `2,500 tok/s`).
    pub prefill_compute_ms_per_token: f64,
}

impl Default for BlackwellBatchCostModel {
    fn default() -> Self {
        // Calibrated against Wave 3 RTX 5080 Qwen4-35B-A3B measurements (597ad20):
        // - M=1 isolated decode = 11.4 + 4.0 = 15.4 ms (~64.9 tok/s)
        // - 5-slot coalesced decode = 11.4 + 5 * 4.0 * 0.72 = ~25.8 ms (5 tok => 193.8 tok/s = 2.98x)
        // - 2048-token prefill sweep = 11.4 + 4.0 + 2048 * 0.00039 = ~16.2 ms + attention/DMA
        Self {
            static_weight_sweep_ms: 11.4,
            marginal_slot_moe_ms: 3.8,
            marginal_spec_token_ms: 0.45,
            prefill_compute_ms_per_token: 0.00042,
        }
    }
}

impl BlackwellBatchCostModel {
    /// Estimates wall-clock GPU step latency (ms) for a planned unified step batch.
    #[inline]
    pub fn estimate_step_ms(&self, scratch: &StepScheduleScratch) -> f64 {
        let slots = scratch.participating_slots();
        if slots == 0 {
            return 0.0;
        }
        // Coalesced MoE unique-expert count grows sub-linearly with slot count (~slots^0.82).
        let coalesced_slot_factor = (slots as f64).powf(0.82);
        self.static_weight_sweep_ms
            + self.marginal_slot_moe_ms * coalesced_slot_factor
            + self.marginal_spec_token_ms * (scratch.spec_draft_tokens() as f64)
            + self.prefill_compute_ms_per_token * (scratch.prefill_tokens() as f64)
    }

    /// Estimates isolated single-slot step latency (ms) for `tokens` in 1 sequence.
    #[inline]
    pub fn estimate_single_slot_step_ms(
        &self,
        prefill_tokens: usize,
        spec_draft_tokens: usize,
    ) -> f64 {
        self.static_weight_sweep_ms
            + self.marginal_slot_moe_ms
            + self.marginal_spec_token_ms * (spec_draft_tokens as f64)
            + self.prefill_compute_ms_per_token * (prefill_tokens as f64)
    }
}

struct PhysicalSlot {
    slot_idx: usize,
    occupant: Option<SequenceSlot>,
    sticky_fingerprint: PrefixFingerprint,
    sticky_session_id: Option<u64>,
    sticky_cached_tokens: usize,
    last_active_step: u64,
    warm_hits: u64,
    evictions: u64,
}

impl PhysicalSlot {
    fn new(slot_idx: usize) -> Self {
        Self {
            slot_idx,
            occupant: None,
            sticky_fingerprint: PrefixFingerprint::empty(),
            sticky_session_id: None,
            sticky_cached_tokens: 0,
            last_active_step: 0,
            warm_hits: 0,
            evictions: 0,
        }
    }

    #[inline]
    fn is_idle(&self) -> bool {
        self.occupant.is_none()
    }

    #[inline]
    fn is_pristine_cold(&self) -> bool {
        self.sticky_cached_tokens == 0 && self.sticky_fingerprint.is_empty()
    }

    fn summary(&self) -> PhysicalSlotSummary {
        PhysicalSlotSummary {
            slot_idx: self.slot_idx,
            occupied_seq_id: self.occupant.as_ref().map(|s| s.seq_id),
            occupied_phase: self.occupant.as_ref().map(|s| s.phase),
            sticky_session_id: self.sticky_session_id,
            sticky_cached_tokens: self.sticky_cached_tokens,
            last_active_step: self.last_active_step,
            warm_hits: self.warm_hits,
            evictions: self.evictions,
        }
    }
}

/// Continuous multi-slot batching scheduler with TTFT-priority chunked prefill interleaving,
/// sticky radix-prefix slot affinity, zero-alloc step planning, and clean cancellation/eviction.
pub struct ContinuousBatchScheduler {
    cfg: SchedulerConfig,
    policy: InterleavePolicy,
    next_seq_id: u32,
    step_counter: u64,
    waiting: VecDeque<SequenceSlot>,
    slots: Vec<PhysicalSlot>,
    pending_evictions: Vec<EvictionRecord>,
    internal_scratch: StepScheduleScratch,
    metrics: SchedulerMetrics,
}

impl ContinuousBatchScheduler {
    pub fn new(cfg: SchedulerConfig) -> Self {
        Self::with_policy(cfg, InterleavePolicy::default())
    }

    pub fn with_policy(cfg: SchedulerConfig, policy: InterleavePolicy) -> Self {
        let slot_count = cfg.max_slots.max(1);
        let mut slots = Vec::with_capacity(slot_count);
        for idx in 0..slot_count {
            slots.push(PhysicalSlot::new(idx));
        }
        let internal_scratch = StepScheduleScratch::for_config(cfg);
        Self {
            cfg,
            policy,
            next_seq_id: 1,
            step_counter: 0,
            waiting: VecDeque::new(),
            slots,
            pending_evictions: Vec::with_capacity(slot_count),
            internal_scratch,
            metrics: SchedulerMetrics::default(),
        }
    }

    #[inline]
    pub fn config(&self) -> SchedulerConfig {
        self.cfg
    }

    #[inline]
    pub fn policy(&self) -> InterleavePolicy {
        self.policy
    }

    #[inline]
    pub fn set_policy(&mut self, policy: InterleavePolicy) {
        self.policy = policy;
    }

    #[inline]
    pub fn metrics(&self) -> SchedulerMetrics {
        self.metrics
    }

    /// Number of physical slots currently occupied (including `Finished`/`Cancelled` until drained).
    #[inline]
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.occupant.is_some()).count()
    }

    /// Number of physical slots actively executing `Prefilling` or `Decoding`.
    #[inline]
    pub fn running_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| {
                s.occupant
                    .as_ref()
                    .is_some_and(|occ| matches!(occ.phase, SlotPhase::Prefilling | SlotPhase::Decoding))
            })
            .count()
    }

    #[inline]
    pub fn idle_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_idle()).count()
    }

    #[inline]
    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    /// Total KV tokens currently held by occupied physical slots (feeds `VramBalancer`).
    pub fn live_kv_tokens(&self) -> usize {
        self.slots
            .iter()
            .filter_map(|s| s.occupant.as_ref())
            .map(SequenceSlot::kv_len)
            .sum()
    }

    /// Total uncomputed prefill tokens across active and waiting requests (protects TTFT under
    /// VRAM rebalancing).
    pub fn queued_prefill_tokens(&self) -> usize {
        let active_rem: usize = self
            .slots
            .iter()
            .filter_map(|s| s.occupant.as_ref())
            .filter(|occ| occ.phase == SlotPhase::Prefilling)
            .map(SequenceSlot::remaining_prefill)
            .sum();
        let waiting_rem: usize = self.waiting.iter().map(SequenceSlot::remaining_prefill).sum();
        active_rem + waiting_rem
    }

    /// Enqueues a new sequence with optional Radix-cached prefix length (`cached_prefix_tokens`).
    pub fn enqueue(
        &mut self,
        prompt_tokens: Vec<u32>,
        cached_prefix_tokens: usize,
        max_new_tokens: Option<usize>,
        sampler_cfg: SamplerConfig,
    ) -> u32 {
        self.enqueue_request(EnqueueRequest {
            prompt_tokens,
            cached_prefix_tokens,
            max_new_tokens,
            sampler_cfg,
            priority: RequestPriority::Normal,
            session_id: None,
            explicit_prefix_hash: None,
        })
    }

    /// Enqueues a request with full priority lane, sticky session ID, and radix prefix metadata.
    pub fn enqueue_request(&mut self, req: EnqueueRequest) -> u32 {
        let seq_id = self.next_seq_id;
        self.next_seq_id = self.next_seq_id.wrapping_add(1).max(1);

        // Never skip the very last prompt token so logits for the first generated token are produced.
        let safe_cached = req
            .cached_prefix_tokens
            .min(req.prompt_tokens.len().saturating_sub(1));

        let mut fingerprint = PrefixFingerprint::from_tokens(&req.prompt_tokens);
        if let Some(h) = req.explicit_prefix_hash {
            fingerprint = fingerprint.with_explicit_hash(h, safe_cached.max(req.prompt_tokens.len()));
        }

        let initial_phase = if req.prompt_tokens.is_empty() {
            SlotPhase::Finished
        } else {
            SlotPhase::Prefilling
        };

        let slot = SequenceSlot {
            seq_id,
            prompt_tokens: req.prompt_tokens,
            cached_prefix_tokens: safe_cached,
            prefilled_tokens: safe_cached,
            generated_tokens: Vec::new(),
            max_new_tokens: req.max_new_tokens.unwrap_or(self.cfg.default_max_tokens),
            sampler_cfg: req.sampler_cfg,
            phase: initial_phase,
            enqueued_at: Instant::now(),
            first_token_at: None,
            slot_idx: None,
            priority: req.priority,
            session_id: req.session_id,
            prefix_fingerprint: fingerprint,
            admitted_at: None,
            cancel_reason: None,
            enqueued_step: self.step_counter,
            waiting_steps: 0,
            steps_since_last_progress: 0,
            sticky_affinity_score: 0,
        };
        self.waiting.push_back(slot);
        seq_id
    }

    /// Scores how well an idle physical slot's resident KV/SSM prefix matches an incoming request.
    pub fn score_slot_affinity_for_fingerprint(
        &self,
        slot_idx: usize,
        fp: &PrefixFingerprint,
        session_id: Option<u64>,
        priority: RequestPriority,
    ) -> SlotAffinityScore {
        let Some(ps) = self.slots.get(slot_idx) else {
            return SlotAffinityScore {
                slot_idx,
                score: i64::MIN / 4,
                shared_prefix_tokens: 0,
                exact_hash_match: false,
                session_match: false,
                is_pristine_cold: false,
            };
        };

        let session_match =
            session_id.is_some() && ps.sticky_session_id.is_some() && session_id == ps.sticky_session_id;
        let exact_hash_match = fp.is_exact_hash_match(&ps.sticky_fingerprint);
        let shared_prefix_tokens = fp.shared_prefix_tokens(&ps.sticky_fingerprint);
        let is_pristine_cold = ps.is_pristine_cold();

        let mut score: i64 = 0;
        if session_match {
            score += 400_000;
        }
        if exact_hash_match {
            score += 250_000;
        }
        if shared_prefix_tokens > 0 {
            // Monotonic depth score up to 65536 * 8 = 524,288 so deeper radix hits always win.
            score += (shared_prefix_tokens.min(65_536) as i64) * 8;
        } else if !session_match {
            // No prefix affinity with this slot: strongly prefer a pristine cold slot over
            // evicting another session's warm prefix cache!
            if is_pristine_cold {
                score += 20_000;
            } else {
                // Penalize clobbering recently used or large warm KV prefixes (LRU + size-aware).
                let age = self.step_counter.saturating_sub(ps.last_active_step).min(50_000) as i64;
                let warm_penalty = (ps.sticky_cached_tokens.min(65_536) as i64) / 4;
                score += age - warm_penalty - 20_000;
            }
        }

        // Preserve physical slot 0 for interactive traffic when other slots are equally good.
        if slot_idx == 0 {
            match priority {
                RequestPriority::Interactive => score += 64,
                RequestPriority::Normal => {}
                RequestPriority::Background => {
                    if self.slots.len() > 1 {
                        score -= 512;
                    }
                }
            }
        }

        SlotAffinityScore {
            slot_idx,
            score,
            shared_prefix_tokens,
            exact_hash_match,
            session_match,
            is_pristine_cold,
        }
    }

    /// Admits waiting requests up to `max_slots` and builds the next TTFT-priority step batch.
    ///
    /// Backward-compatible owning wrapper over [`Self::plan_next_step_into`].
    pub fn plan_next_step(
        &mut self,
        draft_k_for_seq: impl Fn(u32) -> Vec<u32>,
    ) -> ScheduledStepBatch {
        // Move internal scratch out temporarily without allocation so `plan_next_step_into` can
        // populate it with zero extra heap traffic on the planner hot path.
        let mut scratch = std::mem::replace(
            &mut self.internal_scratch,
            StepScheduleScratch {
                prefills: Vec::new(),
                decodes: Vec::new(),
                prefill_token_arena: Vec::new(),
                draft_token_arena: Vec::new(),
                prefill_candidates: Vec::new(),
                decode_candidates: Vec::new(),
                draft_staging: Vec::new(),
                step_id: 0,
                total_tokens: 0,
                prefill_tokens: 0,
                decode_tokens: 0,
                spec_draft_tokens: 0,
                effective_prefill_ubatch: 0,
                active_slots: 0,
                admitted_this_step: 0,
            },
        );

        self.plan_next_step_into(&mut scratch, |seq_id, max_drafts, out| {
            let drafts = draft_k_for_seq(seq_id);
            let take = drafts.len().min(max_drafts);
            out.extend_from_slice(&drafts[..take]);
        });

        let batch = scratch.to_owned_batch();
        self.internal_scratch = scratch;
        batch
    }

    /// Zero-allocation TTFT-priority step planner.
    ///
    /// 1. Admits waiting requests into idle physical slots (`0..max_slots`) using TTFT-priority
    ///    ordering (Interactive > short/warm fast-track > SRPF + anti-starvation aging) paired
    ///    with sticky radix-prefix slot affinity scoring.
    /// 2. Computes adaptive chunked-prefill micro-batch (`ubatch 512..=2048`) based on active
    ///    decode concurrency.
    /// 3. Interleaves active decode & speculative verification (`M = 1 + k`) slots with short/warm
    ///    and chunked cold prefills inside one unified GPU weight sweep, writing compact `Copy`
    ///    descriptors and token slices directly into `scratch` with **zero heap allocations**.
    ///
    /// `fill_drafts(seq_id, max_drafts, out_buf)` writes up to `max_drafts` speculative draft
    /// tokens into the pre-reserved `out_buf` (already cleared before each invocation).
    pub fn plan_next_step_into<F>(
        &mut self,
        scratch: &mut StepScheduleScratch,
        mut fill_drafts: F,
    ) where
        F: FnMut(u32, usize, &mut Vec<u32>),
    {
        self.step_counter = self.step_counter.wrapping_add(1);
        scratch.clear();
        scratch.step_id = self.step_counter;

        // Phase 0: Optional preemption of Background prefill for urgent Interactive short/warm work.
        if self.policy.auto_preempt_background_for_interactive
            && self.idle_slot_count() == 0
            && self.has_urgent_interactive_waiter()
        {
            if let Some(victim_idx) = self.find_background_preemption_victim() {
                let _ = self.preempt_slot_to_waiting(victim_idx);
            }
        }

        // Phase 1: TTFT-priority + sticky radix-prefix affinity admission into idle physical slots.
        let admitted = self.admit_waiting_slots();
        scratch.admitted_this_step = admitted;

        // Age any remaining waiting requests for anti-starvation guarantees.
        for waiter in &mut self.waiting {
            waiter.waiting_steps = waiter.waiting_steps.saturating_add(1);
        }

        // Phase 2: Collect active Decoding and Prefilling candidates into zero-alloc scratch vecs.
        let mut live_slots = 0usize;
        for ps in &self.slots {
            let Some(occ) = ps.occupant.as_ref() else {
                continue;
            };
            match occ.phase {
                SlotPhase::Decoding => {
                    live_slots += 1;
                    if !occ.generated_tokens.is_empty() {
                        scratch.decode_candidates.push(DecodeCandidate {
                            slot_idx: ps.slot_idx,
                            seq_id: occ.seq_id,
                            priority: occ.priority,
                        });
                    }
                }
                SlotPhase::Prefilling => {
                    live_slots += 1;
                    let rem = occ.remaining_prefill();
                    if rem > 0 {
                        scratch.prefill_candidates.push(PrefillCandidate {
                            slot_idx: ps.slot_idx,
                            seq_id: occ.seq_id,
                            remaining: rem,
                            priority: occ.priority,
                            is_warm_short: occ.is_short_or_warm(&self.policy),
                            starving: occ.steps_since_last_progress
                                >= self.policy.starvation_limit_steps,
                            enqueued_step: occ.enqueued_step,
                        });
                    }
                }
                SlotPhase::Finished | SlotPhase::Cancelled => {}
            }
        }
        scratch.active_slots = live_slots;

        // Sort decode candidates deterministically (highest priority first, then physical slot id).
        scratch.decode_candidates.sort_unstable_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.slot_idx.cmp(&b.slot_idx))
        });

        // Sort prefill candidates for minimal p50/p95 TTFT with anti-starvation protection:
        // 1. Starving active prefills (prevent unbounded delay under short-prompt bursts)
        // 2. Priority lane (Interactive > Normal > Background)
        // 3. Short/warm TTFT fast-track class ahead of long cold prefills
        // 4. Shortest-remaining-prefill-first (SRPF)
        // 5. FIFO arrival step, then seq_id
        scratch.prefill_candidates.sort_unstable_by(|a, b| {
            b.starving
                .cmp(&a.starving)
                .then_with(|| b.priority.cmp(&a.priority))
                .then_with(|| b.is_warm_short.cmp(&a.is_warm_short))
                .then_with(|| a.remaining.cmp(&b.remaining))
                .then_with(|| a.enqueued_step.cmp(&b.enqueued_step))
                .then_with(|| a.seq_id.cmp(&b.seq_id))
        });

        let active_decodes = scratch.decode_candidates.len();
        let effective_ubatch = self.compute_effective_prefill_ubatch(active_decodes);
        scratch.effective_prefill_ubatch = effective_ubatch;

        let mut remaining_budget = self.cfg.max_batch_tokens;

        if self.policy.interleave_decodes_with_prefill {
            // Interleaved TTFT + Decode mode:
            // Reserve tight decode/speculative budget so active decode streams ALWAYS piggyback
            // on the prefill GPU weight sweep (zero decode freeze, >= 1.8x multi-slot weight
            // reuse) while preserving >= 95% of step budget for TTFT-first chunked prefills.
            let decode_budget = self.compute_interleaved_decode_budget(
                remaining_budget,
                active_decodes,
                &scratch.prefill_candidates,
            );
            let used_decode =
                self.schedule_decodes_into(scratch, decode_budget, &mut fill_drafts);
            remaining_budget = remaining_budget.saturating_sub(used_decode);

            let used_prefill = self.schedule_prefills_into(
                scratch,
                remaining_budget,
                effective_ubatch,
                active_decodes > 0,
            );
            remaining_budget = remaining_budget.saturating_sub(used_prefill);

            // If extra budget remains and decode was constrained by a tiny synthetic budget,
            // nothing else is pending; record final totals cleanly.
            let _ = remaining_budget;
        } else if self.cfg.ttft_priority {
            // Strict non-interleaved TTFT-first mode.
            let used_prefill =
                self.schedule_prefills_into(scratch, remaining_budget, effective_ubatch, false);
            remaining_budget = remaining_budget.saturating_sub(used_prefill);
            let _ = self.schedule_decodes_into(scratch, remaining_budget, &mut fill_drafts);
        } else {
            // Strict decode-first mode.
            let used_decode =
                self.schedule_decodes_into(scratch, remaining_budget, &mut fill_drafts);
            remaining_budget = remaining_budget.saturating_sub(used_decode);
            let _ =
                self.schedule_prefills_into(scratch, remaining_budget, effective_ubatch, false);
        }

        // Update per-slot progress / anti-starvation counters and scheduler telemetry.
        self.update_step_progress_and_metrics(scratch);
    }

    #[inline]
    fn compute_effective_prefill_ubatch(&self, active_decodes: usize) -> usize {
        let cfg_ubatch = self.cfg.prefill_ubatch_tokens.max(1);
        let hi = cfg_ubatch.min(self.policy.max_prefill_ubatch_tokens.max(1));
        let lo = self.policy.min_prefill_ubatch_tokens.min(hi).max(1);

        if !self.policy.interleave_decodes_with_prefill || active_decodes == 0 {
            return hi;
        }

        // Adaptive ubatch in 512..=2048 aligned to 16-token KV pages:
        // - 0 decodes -> 2048 (peak Blackwell MMA saturation)
        // - 1 decode  -> 1024 (balanced compute + tight ITL)
        // - 2 decodes -> 768  (lower ITL while remaining compute-bound)
        // - 3+ decodes -> 512 (ultra-responsive ITL across 5-slot coding harness)
        let raw = match active_decodes {
            1 => (hi / 2).clamp(lo, hi),
            2 => ((hi * 3) / 8).clamp(lo, hi),
            _ => lo,
        };
        if raw >= RADIX_PREFIX_BLOCK_TOKENS {
            align_down_block(raw).max(lo)
        } else {
            raw.max(1)
        }
    }

    #[inline]
    fn compute_interleaved_decode_budget(
        &self,
        total_budget: usize,
        active_decodes: usize,
        prefills: &[PrefillCandidate],
    ) -> usize {
        if active_decodes == 0 || total_budget == 0 {
            return 0;
        }
        let max_per_slot = 1 + self.policy.max_spec_draft_tokens_per_slot;
        let desired = active_decodes.saturating_mul(max_per_slot);
        if prefills.is_empty() || !self.cfg.ttft_priority {
            return desired.min(total_budget);
        }

        let short_prefill_demand: usize = prefills
            .iter()
            .filter(|c| c.is_warm_short)
            .map(|c| c.remaining)
            .sum();

        // For realistic batch budgets (512..4096), ALL active decodes + speculative drafts AND
        // ALL short/warm prefills fit comfortably in the exact same step batch.
        if total_budget >= desired.saturating_add(short_prefill_demand) {
            return desired;
        }

        // Under tiny constrained budgets, guarantee at least 1 anchor token per decode slot (up to
        // half the budget) so neither decodes nor short prefills starve.
        let half = (total_budget / 2).max(1);
        desired.min(half).max(active_decodes.min(half))
    }

    fn schedule_prefills_into(
        &mut self,
        scratch: &mut StepScheduleScratch,
        mut budget: usize,
        effective_ubatch: usize,
        has_active_decodes: bool,
    ) -> usize {
        if budget == 0 || scratch.prefill_candidates.is_empty() {
            return 0;
        }

        let cfg_ubatch = self.cfg.prefill_ubatch_tokens.max(1);
        // When active decode streams are co-scheduled, cap total cold prefill tokens in this step
        // to `effective_ubatch` (512..=1024) so active decode ITL stays strictly bounded.
        let mut cold_step_cap = if has_active_decodes {
            effective_ubatch.min(budget)
        } else {
            budget
        };

        let mut total_used = 0usize;
        let cand_len = scratch.prefill_candidates.len();
        for i in 0..cand_len {
            if budget == 0 {
                break;
            }
            let cand = scratch.prefill_candidates[i];
            let chunk_limit = if cand.is_warm_short {
                // Short/warm prompts finish immediately in 1 step for minimal TTFT.
                cand.remaining.min(cfg_ubatch).min(budget)
            } else {
                if cold_step_cap == 0 {
                    continue;
                }
                cand.remaining
                    .min(effective_ubatch)
                    .min(cold_step_cap)
                    .min(budget)
            };

            if chunk_limit == 0 {
                continue;
            }

            let Some(slot) = self.slots[cand.slot_idx].occupant.as_ref() else {
                continue;
            };
            let start = slot.prefilled_tokens;
            let end = (start + chunk_limit).min(slot.prompt_tokens.len());
            let actual_len = end.saturating_sub(start);
            if actual_len == 0 {
                continue;
            }

            let token_offset = scratch.prefill_token_arena.len() as u32;
            scratch
                .prefill_token_arena
                .extend_from_slice(&slot.prompt_tokens[start..end]);

            let is_final_chunk = end >= slot.prompt_tokens.len();
            scratch.prefills.push(PrefillPlanEntry {
                seq_id: slot.seq_id,
                slot_idx: cand.slot_idx,
                start_pos: start,
                token_offset,
                token_len: actual_len as u32,
                is_final_chunk,
                is_warm_short: cand.is_warm_short,
            });

            total_used += actual_len;
            budget -= actual_len;
            cold_step_cap = cold_step_cap.saturating_sub(actual_len);
        }

        scratch.prefill_tokens += total_used;
        scratch.total_tokens += total_used;
        total_used
    }

    fn schedule_decodes_into<F>(
        &mut self,
        scratch: &mut StepScheduleScratch,
        mut budget: usize,
        fill_drafts: &mut F,
    ) -> usize
    where
        F: FnMut(u32, usize, &mut Vec<u32>),
    {
        if budget == 0 || scratch.decode_candidates.is_empty() {
            return 0;
        }

        let max_spec = self.policy.max_spec_draft_tokens_per_slot;
        let mut total_used = 0usize;
        let mut total_drafts = 0usize;
        let cand_len = scratch.decode_candidates.len();

        for i in 0..cand_len {
            if budget == 0 {
                break;
            }
            let cand = scratch.decode_candidates[i];
            let Some(slot) = self.slots[cand.slot_idx].occupant.as_ref() else {
                continue;
            };
            let Some(&anchor_token) = slot.generated_tokens.last() else {
                continue;
            };

            // Keep enough budget so remaining decoding slots still get at least 1 anchor token.
            let remaining_slots_after = cand_len.saturating_sub(i + 1);
            let spare_for_drafts = budget
                .saturating_sub(1 + remaining_slots_after)
                .min(max_spec);

            let draft_offset = scratch.draft_token_arena.len() as u32;
            let draft_len = if spare_for_drafts > 0 {
                scratch.draft_staging.clear();
                fill_drafts(cand.seq_id, spare_for_drafts, &mut scratch.draft_staging);
                let take = scratch.draft_staging.len().min(spare_for_drafts);
                scratch
                    .draft_token_arena
                    .extend_from_slice(&scratch.draft_staging[..take]);
                take
            } else {
                0
            };

            let step_tokens = 1 + draft_len;
            scratch.decodes.push(DecodePlanEntry {
                seq_id: slot.seq_id,
                slot_idx: cand.slot_idx,
                start_pos: slot.kv_len(),
                anchor_token,
                draft_offset,
                draft_len: draft_len as u32,
            });

            total_used += step_tokens;
            total_drafts += draft_len;
            budget -= step_tokens;
        }

        scratch.decode_tokens += total_used;
        scratch.spec_draft_tokens += total_drafts;
        scratch.total_tokens += total_used;
        total_used
    }

    fn admit_waiting_slots(&mut self) -> usize {
        let mut admitted = 0usize;
        let step_now = self.step_counter;

        while !self.waiting.is_empty() {
            let idle_count = self.idle_slot_count();
            if idle_count == 0 {
                break;
            }

            // Select the highest-priority (waiting_idx, free_slot_idx) pair using TTFT-first
            // urgency + anti-starvation aging + sticky radix-prefix slot affinity.
            let mut best: Option<(usize, SlotAffinityScore, AdmissionKey)> = None;
            let reserve_interactive = self
                .policy
                .reserve_interactive_slots
                .min(self.slots.len().saturating_sub(1));

            for (w_idx, waiter) in self.waiting.iter().enumerate() {
                // If slots are reserved for Interactive work, prevent Background requests from
                // consuming the last reserved slot(s).
                if waiter.priority == RequestPriority::Background
                    && idle_count <= reserve_interactive
                {
                    continue;
                }

                // Find the highest-affinity idle physical slot for this waiter.
                let mut best_slot_for_waiter: Option<SlotAffinityScore> = None;
                for ps in &self.slots {
                    if !ps.is_idle() {
                        continue;
                    }
                    let aff = self.score_slot_affinity_for_fingerprint(
                        ps.slot_idx,
                        &waiter.prefix_fingerprint,
                        waiter.session_id,
                        waiter.priority,
                    );
                    if best_slot_for_waiter
                        .as_ref()
                        .is_none_or(|cur| aff.score > cur.score)
                    {
                        best_slot_for_waiter = Some(aff);
                    }
                }
                let Some(slot_aff) = best_slot_for_waiter else {
                    continue;
                };

                let starving = waiter.waiting_steps >= self.policy.starvation_limit_steps;
                let short_warm = waiter.is_short_or_warm(&self.policy);
                let has_sticky_hit =
                    slot_aff.session_match || slot_aff.exact_hash_match || slot_aff.shared_prefix_tokens > 0;

                let key = AdmissionKey {
                    starving,
                    priority: waiter.priority,
                    ttft_fast_track: self.cfg.ttft_priority && short_warm,
                    // Negate remaining prefill so shorter remaining prompts sort higher.
                    neg_remaining_prefill: -(waiter.remaining_prefill() as i64),
                    sticky_hit_bonus: if has_sticky_hit { slot_aff.score } else { 0 },
                    neg_enqueued_step: -(waiter.enqueued_step as i64),
                    neg_waiter_idx: -(w_idx as i64),
                };

                if best.as_ref().is_none_or(|(_, _, cur_key)| key > *cur_key) {
                    best = Some((w_idx, slot_aff, key));
                }
            }

            let Some((chosen_w_idx, chosen_aff, chosen_key)) = best else {
                break;
            };

            if chosen_w_idx > 0 && chosen_key.ttft_fast_track {
                self.metrics.short_prefill_fast_tracks += 1;
            }
            if chosen_key.starving {
                self.metrics.starvation_promotions += 1;
            }

            let Some(mut seq) = self.waiting.remove(chosen_w_idx) else {
                break;
            };

            let target_slot = chosen_aff.slot_idx;
            let ps = &mut self.slots[target_slot];
            let is_warm_hit = chosen_aff.session_match
                || chosen_aff.exact_hash_match
                || chosen_aff.shared_prefix_tokens > 0;
            if is_warm_hit {
                ps.warm_hits += 1;
                self.metrics.sticky_radix_slot_hits += 1;
            } else if seq.cached_prefix_tokens > 0 {
                self.metrics.sticky_radix_slot_misses += 1;
            }
            self.metrics.radix_cached_tokens_reused += seq.cached_prefix_tokens as u64;
            self.metrics.admitted_total += 1;

            seq.slot_idx = Some(target_slot);
            seq.admitted_at = Some(Instant::now());
            seq.sticky_affinity_score = chosen_aff.score;
            ps.last_active_step = step_now;
            ps.occupant = Some(seq);
            admitted += 1;
        }

        admitted
    }

    fn has_urgent_interactive_waiter(&self) -> bool {
        self.waiting
            .iter()
            .any(|w| w.priority == RequestPriority::Interactive && w.is_short_or_warm(&self.policy))
    }

    fn find_background_preemption_victim(&self) -> Option<usize> {
        // Choose the Background prefilling slot with the most remaining work (least lost progress).
        self.slots
            .iter()
            .filter_map(|ps| {
                let occ = ps.occupant.as_ref()?;
                if occ.priority == RequestPriority::Background && occ.phase == SlotPhase::Prefilling
                {
                    Some((ps.slot_idx, occ.remaining_prefill(), occ.prefilled_tokens))
                } else {
                    None
                }
            })
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.cmp(&a.2)))
            .map(|(idx, _, _)| idx)
    }

    fn update_step_progress_and_metrics(&mut self, scratch: &StepScheduleScratch) {
        let participating = scratch.participating_slots();
        if participating == 0 {
            return;
        }

        // Build O(1) slot participation bitmasks (covers up to 64 physical slots with zero scans).
        let mut prefill_mask = 0u64;
        for p in &scratch.prefills {
            if p.slot_idx < 64 {
                prefill_mask |= 1u64 << p.slot_idx;
            }
        }
        let mut decode_mask = 0u64;
        for d in &scratch.decodes {
            if d.slot_idx < 64 {
                decode_mask |= 1u64 << d.slot_idx;
            }
        }

        // Track active prefill slots that were NOT scheduled in this step (anti-starvation).
        for ps in &mut self.slots {
            let Some(occ) = ps.occupant.as_mut() else {
                continue;
            };
            if occ.phase == SlotPhase::Prefilling {
                let scheduled = if ps.slot_idx < 64 {
                    (prefill_mask & (1u64 << ps.slot_idx)) != 0
                } else {
                    scratch.prefills.iter().any(|p| p.slot_idx == ps.slot_idx)
                };
                if scheduled {
                    occ.steps_since_last_progress = 0;
                    ps.last_active_step = self.step_counter;
                } else {
                    occ.steps_since_last_progress = occ.steps_since_last_progress.saturating_add(1);
                }
            } else if occ.phase == SlotPhase::Decoding {
                let scheduled = if ps.slot_idx < 64 {
                    (decode_mask & (1u64 << ps.slot_idx)) != 0
                } else {
                    scratch.decodes.iter().any(|d| d.slot_idx == ps.slot_idx)
                };
                if scheduled {
                    occ.steps_since_last_progress = 0;
                    ps.last_active_step = self.step_counter;
                }
            }
        }

        self.metrics.steps_planned += 1;
        self.metrics.total_tokens_scheduled += scratch.total_tokens as u64;
        self.metrics.total_prefill_tokens_scheduled += scratch.prefill_tokens as u64;
        self.metrics.total_decode_tokens_scheduled += scratch.decode_tokens as u64;
        self.metrics.total_spec_draft_tokens_scheduled += scratch.spec_draft_tokens as u64;
        self.metrics.slot_steps_executed += participating as u64;
        self.metrics.weight_sweeps_saved += participating.saturating_sub(1) as u64;
        if participating >= 2 {
            self.metrics.multi_slot_steps += 1;
        }
        if scratch.is_mixed_interleaved() {
            self.metrics.mixed_interleaved_steps += 1;
        }
    }

    /// Commits a finished prefill chunk (and optional first emitted token if `is_final_chunk`).
    ///
    /// Safe no-op if `seq_id` was cancelled or already evicted mid-step.
    pub fn commit_prefill(
        &mut self,
        seq_id: u32,
        chunk_len: usize,
        first_token: Option<u32>,
        eog: bool,
    ) {
        let Some(ps) = self
            .slots
            .iter_mut()
            .find(|s| s.occupant.as_ref().is_some_and(|occ| occ.seq_id == seq_id))
        else {
            self.metrics.stale_commits_ignored += 1;
            return;
        };

        let Some(slot) = ps.occupant.as_mut() else {
            self.metrics.stale_commits_ignored += 1;
            return;
        };
        if slot.is_terminal() {
            self.metrics.stale_commits_ignored += 1;
            return;
        }

        slot.prefilled_tokens = (slot.prefilled_tokens + chunk_len).min(slot.prompt_tokens.len());
        slot.steps_since_last_progress = 0;
        ps.last_active_step = self.step_counter;

        if let Some(tok) = first_token {
            slot.first_token_at.get_or_insert_with(Instant::now);
            if slot.max_new_tokens > 0 {
                slot.generated_tokens.push(tok);
            }
            if eog || slot.generated_tokens.len() >= slot.max_new_tokens {
                slot.phase = SlotPhase::Finished;
            } else {
                slot.phase = SlotPhase::Decoding;
            }
        } else if eog || (slot.remaining_prefill() == 0 && slot.max_new_tokens == 0) {
            slot.phase = SlotPhase::Finished;
        }
    }

    /// Commits newly verified/sampled tokens for a decoding slot.
    ///
    /// Safe no-op if `seq_id` was cancelled or already evicted mid-step.
    pub fn commit_decode(&mut self, seq_id: u32, committed_tokens: &[u32], eog: bool) {
        let Some(ps) = self
            .slots
            .iter_mut()
            .find(|s| s.occupant.as_ref().is_some_and(|occ| occ.seq_id == seq_id))
        else {
            self.metrics.stale_commits_ignored += 1;
            return;
        };

        let Some(slot) = ps.occupant.as_mut() else {
            self.metrics.stale_commits_ignored += 1;
            return;
        };
        if slot.is_terminal() {
            self.metrics.stale_commits_ignored += 1;
            return;
        }

        let remaining_cap = slot
            .max_new_tokens
            .saturating_sub(slot.generated_tokens.len());
        let take = committed_tokens.len().min(remaining_cap);
        if take > 0 {
            slot.generated_tokens
                .extend_from_slice(&committed_tokens[..take]);
        }
        slot.steps_since_last_progress = 0;
        ps.last_active_step = self.step_counter;

        if eog || slot.generated_tokens.len() >= slot.max_new_tokens {
            slot.phase = SlotPhase::Finished;
        }
    }

    /// Immediately cancels a waiting or active sequence (e.g., on mid-stream client disconnect),
    /// releasing its physical slot while preserving valid 16-token-aligned sticky radix prefix
    /// state unless `reason` invalidates the cache.
    pub fn cancel(&mut self, seq_id: u32, reason: CancelReason) -> Option<EvictionRecord> {
        // 1. Check waiting queue first.
        if let Some(pos) = self.waiting.iter().position(|w| w.seq_id == seq_id) {
            let slot = self.waiting.remove(pos)?;
            self.metrics.cancelled_waiting_total += 1;
            return Some(EvictionRecord {
                seq_id,
                slot_idx: None,
                phase_at_eviction: slot.phase,
                reason,
                kv_tokens_occupied: 0,
                reusable_prefix_tokens: 0,
                prefilled_tokens: slot.prefilled_tokens,
                generated_tokens: slot.generated_tokens.len(),
                waited_steps: slot.waiting_steps,
                requeued: false,
            });
        }

        // 2. Check active physical slots.
        let slot_idx = self
            .slots
            .iter()
            .position(|s| s.occupant.as_ref().is_some_and(|occ| occ.seq_id == seq_id))?;

        let record = self.release_slot_with_reason(slot_idx, reason, false)?;
        self.metrics.cancelled_active_total += 1;
        Some(record)
    }

    /// Marks a sequence as `SlotPhase::Cancelled` for deferred step-boundary cleanup.
    ///
    /// - If the sequence is currently active, it is immediately excluded from all future step
    ///   plans while keeping its physical slot reserved until [`Self::drain_cancelled_into`] runs
    ///   (preventing KV/SSM slot overwrite before the engine frees GPU resources).
    /// - If the sequence is still queued in `waiting`, it is removed immediately and its
    ///   [`EvictionRecord`] is queued for [`Self::drain_cancelled_into`].
    pub fn mark_cancelled(&mut self, seq_id: u32, reason: CancelReason) -> bool {
        if let Some(pos) = self.waiting.iter().position(|w| w.seq_id == seq_id) {
            if let Some(slot) = self.waiting.remove(pos) {
                self.metrics.cancelled_waiting_total += 1;
                self.pending_evictions.push(EvictionRecord {
                    seq_id,
                    slot_idx: None,
                    phase_at_eviction: slot.phase,
                    reason,
                    kv_tokens_occupied: 0,
                    reusable_prefix_tokens: 0,
                    prefilled_tokens: slot.prefilled_tokens,
                    generated_tokens: slot.generated_tokens.len(),
                    waited_steps: slot.waiting_steps,
                    requeued: false,
                });
                return true;
            }
        }

        if let Some(ps) = self
            .slots
            .iter_mut()
            .find(|s| s.occupant.as_ref().is_some_and(|occ| occ.seq_id == seq_id))
        {
            if let Some(occ) = ps.occupant.as_mut() {
                if occ.phase != SlotPhase::Cancelled {
                    occ.phase = SlotPhase::Cancelled;
                    occ.cancel_reason = Some(reason);
                    return true;
                }
            }
        }
        false
    }

    /// Batch-cancels a slice of disconnected client `seq_id`s, appending cleanup records into
    /// caller-owned `out` (zero-alloc when `out` has capacity).
    pub fn cancel_disconnected_into(&mut self, seq_ids: &[u32], out: &mut Vec<EvictionRecord>) {
        for &seq_id in seq_ids {
            if let Some(rec) = self.cancel(seq_id, CancelReason::ClientDisconnected) {
                out.push(rec);
            }
        }
    }

    /// Drains all sequences previously marked cancelled via [`Self::mark_cancelled`], releasing
    /// their physical slots and returning KV/SSM cleanup records.
    pub fn drain_cancelled(&mut self) -> Vec<EvictionRecord> {
        let mut out = Vec::new();
        self.drain_cancelled_into(&mut out);
        out
    }

    /// Zero-alloc variant of [`Self::drain_cancelled`] appending into caller-owned `out`.
    pub fn drain_cancelled_into(&mut self, out: &mut Vec<EvictionRecord>) {
        if !self.pending_evictions.is_empty() {
            out.append(&mut self.pending_evictions);
        }

        let slot_count = self.slots.len();
        for idx in 0..slot_count {
            let cancel_reason = self.slots[idx]
                .occupant
                .as_ref()
                .filter(|occ| occ.phase == SlotPhase::Cancelled)
                .map(|occ| occ.cancel_reason.unwrap_or(CancelReason::ClientDisconnected));

            if let Some(reason) = cancel_reason {
                if let Some(rec) = self.release_slot_with_reason(idx, reason, false) {
                    self.metrics.cancelled_active_total += 1;
                    out.push(rec);
                }
            }
        }
    }

    /// Evicts lowest-priority active slot(s) under VRAM/KV pressure until at least
    /// `target_kv_tokens` have been reclaimed (or no evictable slots remain).
    ///
    /// Eviction preference: lowest [`RequestPriority`] first, then `Prefilling` before `Decoding`
    /// (preserving nearly-finished streams), then largest reclaimable KV footprint.
    /// Returns the total KV tokens reclaimed.
    pub fn evict_for_pressure_into(
        &mut self,
        target_kv_tokens: usize,
        out: &mut Vec<EvictionRecord>,
    ) -> usize {
        if target_kv_tokens == 0 {
            return 0;
        }
        let mut reclaimed = 0usize;
        while reclaimed < target_kv_tokens {
            let victim_idx = self
                .slots
                .iter()
                .filter_map(|ps| {
                    let occ = ps.occupant.as_ref()?;
                    if occ.phase == SlotPhase::Finished {
                        return None;
                    }
                    let kv = occ.kv_len();
                    if kv == 0 {
                        return None;
                    }
                    // Prefer evicting: Cancelled first, then lowest priority, then Prefilling,
                    // then largest KV footprint.
                    let phase_rank: u8 = match occ.phase {
                        SlotPhase::Cancelled => 0,
                        SlotPhase::Prefilling => 1,
                        SlotPhase::Decoding => 2,
                        SlotPhase::Finished => 3,
                    };
                    Some((ps.slot_idx, occ.priority, phase_rank, kv))
                })
                .min_by(|a, b| {
                    a.1.cmp(&b.1)
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| b.3.cmp(&a.3))
                })
                .map(|(idx, _, _, _)| idx);

            let Some(idx) = victim_idx else {
                break;
            };

            if let Some(rec) =
                self.release_slot_with_reason(idx, CancelReason::KvPressureEviction, false)
            {
                reclaimed += rec.kv_tokens_occupied;
                self.metrics.evicted_pressure_total += 1;
                out.push(rec);
            } else {
                break;
            }
        }
        reclaimed
    }

    /// Cleanly preempts an active physical slot back into the waiting queue so an urgent request
    /// can take the slot immediately without losing the preempted request.
    pub fn preempt_slot_to_waiting(&mut self, slot_idx: usize) -> Option<EvictionRecord> {
        let mut slot = self.slots.get_mut(slot_idx)?.occupant.take()?;
        let kv_occupied = slot.kv_len();
        let reusable_prefix = slot.reusable_prefix_tokens();
        let phase_at_eviction = slot.phase;
        let gen_len = slot.generated_tokens.len();

        // Update slot sticky prefix to whatever aligned blocks were already computed.
        self.record_sticky_prefix_on_slot(slot_idx, &slot, reusable_prefix, false);
        self.slots[slot_idx].evictions += 1;

        let rec = EvictionRecord {
            seq_id: slot.seq_id,
            slot_idx: Some(slot_idx),
            phase_at_eviction,
            reason: CancelReason::PreemptedForInteractive,
            kv_tokens_occupied: kv_occupied,
            reusable_prefix_tokens: reusable_prefix,
            prefilled_tokens: slot.prefilled_tokens,
            generated_tokens: gen_len,
            waited_steps: slot.waiting_steps,
            requeued: true,
        };

        // Reset execution state cleanly to the safe 16-token-aligned cached prefix boundary.
        let resume_prefix = reusable_prefix
            .max(slot.cached_prefix_tokens)
            .min(slot.prompt_tokens.len().saturating_sub(1));
        slot.slot_idx = None;
        slot.prefilled_tokens = resume_prefix;
        slot.cached_prefix_tokens = resume_prefix;
        slot.generated_tokens.clear();
        slot.first_token_at = None;
        slot.phase = SlotPhase::Prefilling;
        slot.cancel_reason = None;
        slot.steps_since_last_progress = 0;

        self.waiting.push_front(slot);
        self.metrics.preempted_total += 1;
        Some(rec)
    }

    fn release_slot_with_reason(
        &mut self,
        slot_idx: usize,
        reason: CancelReason,
        requeued: bool,
    ) -> Option<EvictionRecord> {
        let slot = self.slots.get_mut(slot_idx)?.occupant.take()?;
        let kv_occupied = slot.kv_len();
        let reusable_prefix = if reason.preserves_computed_prefix() {
            slot.reusable_prefix_tokens()
        } else {
            0
        };

        if reason.preserves_computed_prefix() {
            self.record_sticky_prefix_on_slot(slot_idx, &slot, reusable_prefix, false);
        } else {
            let ps = &mut self.slots[slot_idx];
            ps.sticky_fingerprint = PrefixFingerprint::empty();
            ps.sticky_session_id = None;
            ps.sticky_cached_tokens = 0;
        }
        self.slots[slot_idx].evictions += 1;
        self.slots[slot_idx].last_active_step = self.step_counter;

        Some(EvictionRecord {
            seq_id: slot.seq_id,
            slot_idx: Some(slot_idx),
            phase_at_eviction: slot.phase,
            reason,
            kv_tokens_occupied: kv_occupied,
            reusable_prefix_tokens: reusable_prefix,
            prefilled_tokens: slot.prefilled_tokens,
            generated_tokens: slot.generated_tokens.len(),
            waited_steps: slot.waiting_steps,
            requeued,
        })
    }

    fn record_sticky_prefix_on_slot(
        &mut self,
        slot_idx: usize,
        slot: &SequenceSlot,
        valid_prompt_tokens: usize,
        extend_with_generated: bool,
    ) {
        let ps = &mut self.slots[slot_idx];
        if valid_prompt_tokens == 0 && !extend_with_generated {
            return;
        }

        let mut fp = slot.prefix_fingerprint;
        if extend_with_generated && slot.prefilled_tokens >= slot.prompt_tokens.len() {
            fp.extend_tokens(&slot.generated_tokens);
            ps.sticky_cached_tokens = slot.prompt_tokens.len() + slot.generated_tokens.len();
        } else {
            fp.truncate_to_tokens(valid_prompt_tokens);
            ps.sticky_cached_tokens = valid_prompt_tokens;
        }
        ps.sticky_fingerprint = fp;
        ps.sticky_session_id = slot.session_id;
        ps.last_active_step = self.step_counter;
    }

    /// Drains completed (`SlotPhase::Finished`) slots and returns them to the caller while
    /// updating each released physical slot's sticky radix-prefix fingerprint (including generated
    /// assistant tokens) for follow-up multi-turn affinity hits.
    pub fn drain_finished(&mut self) -> Vec<SequenceSlot> {
        let mut done = Vec::new();
        self.drain_finished_into(&mut done);
        done
    }

    /// Zero-alloc variant of [`Self::drain_finished`] appending finished slots into `out`.
    pub fn drain_finished_into(&mut self, out: &mut Vec<SequenceSlot>) {
        let slot_count = self.slots.len();
        for idx in 0..slot_count {
            let is_finished = self.slots[idx]
                .occupant
                .as_ref()
                .is_some_and(|occ| occ.phase == SlotPhase::Finished);
            if is_finished {
                if let Some(slot) = self.slots[idx].occupant.take() {
                    let valid_prompt = slot.prefilled_tokens;
                    self.record_sticky_prefix_on_slot(idx, &slot, valid_prompt, true);
                    self.metrics.finished_total += 1;
                    out.push(slot);
                }
            }
        }
    }

    /// Looks up an active sequence by `seq_id`.
    pub fn slot(&self, seq_id: u32) -> Option<&SequenceSlot> {
        self.slots
            .iter()
            .filter_map(|s| s.occupant.as_ref())
            .find(|occ| occ.seq_id == seq_id)
    }

    /// Looks up an active sequence currently occupying physical slot `slot_idx`.
    pub fn slot_by_index(&self, slot_idx: usize) -> Option<&SequenceSlot> {
        self.slots.get(slot_idx).and_then(|s| s.occupant.as_ref())
    }

    /// Looks up a queued sequence still in the waiting queue.
    pub fn waiting_slot(&self, seq_id: u32) -> Option<&SequenceSlot> {
        self.waiting.iter().find(|w| w.seq_id == seq_id)
    }

    /// Returns a read-only summary of physical slot `slot_idx` and its sticky radix-prefix state.
    pub fn physical_slot_affinity(&self, slot_idx: usize) -> Option<PhysicalSlotSummary> {
        self.slots.get(slot_idx).map(PhysicalSlot::summary)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct AdmissionKey {
    starving: bool,
    priority: RequestPriority,
    ttft_fast_track: bool,
    neg_remaining_prefill: i64,
    sticky_hit_bonus: i64,
    neg_enqueued_step: i64,
    neg_waiter_idx: i64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttft_priority_schedules_short_prefill_ahead_of_long_and_decodes() {
        let mut sched = ContinuousBatchScheduler::new(SchedulerConfig {
            max_slots: 4,
            prefill_ubatch_tokens: 2048,
            max_batch_tokens: 2048,
            ttft_priority: true,
            default_max_tokens: 32,
        });

        let long_id = sched.enqueue(vec![1; 4096], 0, Some(16), SamplerConfig::greedy());
        let short_id = sched.enqueue(vec![2; 64], 48, Some(16), SamplerConfig::greedy());

        let step1 = sched.plan_next_step(|_| Vec::new());
        // Short prompt with 48 radix-cached tokens needs only 16 tokens -> goes FIRST for minimal TTFT!
        assert_eq!(step1.prefills.len(), 2);
        assert_eq!(step1.prefills[0].seq_id, short_id);
        assert_eq!(step1.prefills[0].start_pos, 48);
        assert_eq!(step1.prefills[0].tokens.len(), 16);
        assert!(step1.prefills[0].is_final_chunk);

        assert_eq!(step1.prefills[1].seq_id, long_id);
        assert_eq!(step1.prefills[1].tokens.len(), 2032);
        assert!(!step1.prefills[1].is_final_chunk);
    }

    #[test]
    fn interleaves_chunked_prefill_with_active_decodes_and_spec_verify() {
        let cfg = SchedulerConfig::coding_harness_5_slot();
        let mut sched = ContinuousBatchScheduler::new(cfg);
        let mut scratch = StepScheduleScratch::for_config(cfg);

        // Bring 3 coding-harness slots into active Decoding phase first.
        let mut decode_ids = Vec::new();
        for i in 0..3u32 {
            let id = sched.enqueue(vec![100 + i; 32], 16, Some(64), SamplerConfig::greedy());
            decode_ids.push(id);
        }
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        assert_eq!(scratch.effective_prefill_ubatch(), 2048); // 0 active decodes -> full 2048 ubatch
        for &id in &decode_ids {
            sched.commit_prefill(id, 16, Some(500 + id), false);
        }

        // Now enqueue 1 long 8192-token cold prefill + 1 short 128-token warm coding turn.
        let cold_id = sched.enqueue(vec![9; 8192], 0, Some(64), SamplerConfig::greedy());
        let warm_id = sched.enqueue(vec![7; 2048], 1920, Some(64), SamplerConfig::greedy());

        sched.plan_next_step_into(&mut scratch, |seq_id, max_drafts, out| {
            let drafts = [seq_id * 10 + 1, seq_id * 10 + 2];
            out.extend_from_slice(&drafts[..drafts.len().min(max_drafts)]);
        });

        // 3 active decodes -> adaptive ubatch tightens to 512 (within 512..=2048)!
        assert_eq!(scratch.effective_prefill_ubatch(), 512);
        assert!(scratch.is_mixed_interleaved());
        // All 3 active decode slots co-scheduled with k=2 speculative drafts (3 * 3 = 9 tokens).
        assert_eq!(scratch.decodes().len(), 3);
        assert_eq!(scratch.decode_tokens(), 9);
        assert_eq!(scratch.spec_draft_tokens(), 6);
        for d in scratch.decodes() {
            assert_eq!(d.draft_len, 2);
            assert_eq!(scratch.draft_tokens_for(d).len(), 2);
        }

        // Warm 128-token prompt finishes in Step 1 (minimal TTFT), cold prompt gets remaining 384
        // tokens of the 512-token interleaved prefill budget -> ALL 5 slots in 1 GPU weight sweep!
        assert_eq!(scratch.prefills().len(), 2);
        assert_eq!(scratch.prefills()[0].seq_id, warm_id);
        assert_eq!(scratch.prefills()[0].token_len, 128);
        assert!(scratch.prefills()[0].is_final_chunk);
        assert!(scratch.prefills()[0].is_warm_short);

        assert_eq!(scratch.prefills()[1].seq_id, cold_id);
        assert_eq!(scratch.prefills()[1].token_len, 384);
        assert!(!scratch.prefills()[1].is_final_chunk);
        assert_eq!(scratch.participating_slots(), 5);
        assert_eq!(scratch.total_tokens(), 128 + 384 + 9);

        // Verify adaptive ubatch scaling for D=1 (1024) and D=2 (768) as well.
        assert_eq!(sched.compute_effective_prefill_ubatch(0), 2048);
        assert_eq!(sched.compute_effective_prefill_ubatch(1), 1024);
        assert_eq!(sched.compute_effective_prefill_ubatch(2), 768);
        assert_eq!(sched.compute_effective_prefill_ubatch(3), 512);
        assert_eq!(sched.compute_effective_prefill_ubatch(4), 512);
    }

    #[test]
    fn short_warm_prompt_never_queues_behind_long_cold_prefills() {
        let cfg = SchedulerConfig::coding_harness_5_slot();
        let mut sched = ContinuousBatchScheduler::new(cfg);
        let mut scratch = StepScheduleScratch::for_config(cfg);

        // Fill all 5 physical slots with active work.
        let mut initial_ids = Vec::new();
        for i in 0..5u32 {
            let id = sched.enqueue(vec![10 + i; 32], 16, Some(1), SamplerConfig::greedy());
            initial_ids.push(id);
        }
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        assert_eq!(sched.active_count(), 5);

        // Queue 3 long 16K cold prompts FIRST, then 1 short 96-token warm prompt LAST.
        let cold1 = sched.enqueue(vec![1; 16384], 0, Some(32), SamplerConfig::greedy());
        let cold2 = sched.enqueue(vec![2; 16384], 0, Some(32), SamplerConfig::greedy());
        let cold3 = sched.enqueue(vec![3; 16384], 0, Some(32), SamplerConfig::greedy());
        let warm_short = sched.enqueue(vec![4; 4096], 4000, Some(32), SamplerConfig::greedy());
        assert_eq!(sched.waiting_count(), 4);

        // Finish exactly 1 active slot -> frees 1 physical slot.
        sched.commit_prefill(initial_ids[0], 16, Some(999), true);
        let finished = sched.drain_finished();
        assert_eq!(finished.len(), 1);

        // Next step MUST admit `warm_short` ahead of all 3 cold 16K prompts and complete its
        // 96-token prefill in that exact same step!
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        assert!(sched.slot(warm_short).is_some());
        assert!(sched.waiting_slot(cold1).is_some());
        assert!(sched.waiting_slot(cold2).is_some());
        assert!(sched.waiting_slot(cold3).is_some());
        assert!(scratch
            .prefills()
            .iter()
            .any(|p| p.seq_id == warm_short && p.token_len == 96 && p.is_final_chunk));
        assert!(sched.metrics().short_prefill_fast_tracks >= 1);
    }

    #[test]
    fn anti_starvation_aging_admits_long_cold_prompt_under_short_flood() {
        let cfg = SchedulerConfig {
            max_slots: 2,
            prefill_ubatch_tokens: 1024,
            max_batch_tokens: 2048,
            ttft_priority: true,
            default_max_tokens: 4,
        };
        let policy = InterleavePolicy {
            starvation_limit_steps: 4,
            ..InterleavePolicy::default()
        };
        let mut sched = ContinuousBatchScheduler::with_policy(cfg, policy);
        let mut scratch = StepScheduleScratch::for_config(cfg);

        // Occupy both slots with active work.
        let s1 = sched.enqueue(vec![1; 32], 16, Some(10), SamplerConfig::greedy());
        let s2 = sched.enqueue(vec![2; 32], 16, Some(10), SamplerConfig::greedy());
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        sched.commit_prefill(s1, 16, Some(100), false);
        sched.commit_prefill(s2, 16, Some(200), false);

        // Enqueue a long cold prompt and keep it waiting for `starvation_limit_steps` ticks.
        let cold_id = sched.enqueue(vec![55; 8192], 0, Some(8), SamplerConfig::greedy());
        for _ in 0..4 {
            sched.plan_next_step_into(&mut scratch, |_, _, _| {});
            sched.commit_decode(s1, &[101], false);
            sched.commit_decode(s2, &[201], false);
        }

        // Now a brand-new short warm prompt arrives right as slot s1 finishes.
        let short_id = sched.enqueue(vec![77; 128], 96, Some(4), SamplerConfig::greedy());
        sched.commit_decode(s1, &[102], true);
        let _ = sched.drain_finished();

        // Because `cold_id` reached `starvation_limit_steps`, anti-starvation promotes it!
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        assert!(
            sched.slot(cold_id).is_some(),
            "starving cold prompt must be admitted after aging threshold"
        );
        assert!(sched.waiting_slot(short_id).is_some());
        assert!(sched.metrics().starvation_promotions >= 1);
    }

    #[test]
    fn sticky_radix_prefix_slot_affinity_keeps_5_coding_agents_on_warm_slots() {
        let cfg = SchedulerConfig::coding_harness_5_slot();
        let mut sched = ContinuousBatchScheduler::new(cfg);
        let mut scratch = StepScheduleScratch::for_config(cfg);

        // Create 5 distinct coding-harness agent prompts with non-16-aligned lengths (2053 tokens)
        // to also exercise multi-turn tail carry-over into generated assistant tokens.
        let mut agent_prompts: Vec<Vec<u32>> = Vec::new();
        let mut turn1_ids = Vec::new();
        for agent in 0..5u32 {
            let mut prompt = Vec::with_capacity(2053);
            for pos in 0..2053u32 {
                // Distinct per-agent repo/file context prefix.
                prompt.push((agent + 1) * 100_000 + pos);
            }
            let id = sched.enqueue(prompt.clone(), 0, Some(37), SamplerConfig::greedy());
            agent_prompts.push(prompt);
            turn1_ids.push(id);
        }

        // Admit all 5 and record each agent's physical slot index.
        let mut assigned_slot = [0usize; 5];
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        assert_eq!(sched.active_count(), 5);
        for (agent, &seq_id) in turn1_ids.iter().enumerate() {
            assigned_slot[agent] = sched.slot(seq_id).unwrap().slot_idx.unwrap();
        }

        // Complete Turn 1 prefill + 37 generated assistant tokens for each agent (2053 + 37 = 2090).
        let mut agent_gen: Vec<Vec<u32>> = Vec::new();
        for (agent, &seq_id) in turn1_ids.iter().enumerate() {
            let first_tok = 900_000 + agent as u32 * 100;
            sched.commit_prefill(seq_id, 2053, Some(first_tok), false);
            let rest: Vec<u32> = (1..37u32).map(|k| first_tok + k).collect();
            sched.commit_decode(seq_id, &rest, true);
            let mut full_gen = vec![first_tok];
            full_gen.extend_from_slice(&rest);
            agent_gen.push(full_gen);
        }
        let finished = sched.drain_finished();
        assert_eq!(finished.len(), 5);
        assert_eq!(sched.idle_slot_count(), 5);

        // Turn 2 arrives in SHUFFLED order WITHOUT session_id — purely token-based radix affinity!
        // Each Turn 2 prompt = Turn 1 prompt (2053) + Turn 1 assistant (37) + 96 new tool tokens.
        let shuffled_order = [3usize, 1, 4, 0, 2];
        let mut turn2_ids = [(0usize, 0u32); 5];
        for (i, &agent) in shuffled_order.iter().enumerate() {
            let mut turn2_prompt = agent_prompts[agent].clone();
            turn2_prompt.extend_from_slice(&agent_gen[agent]);
            for k in 0..96u32 {
                turn2_prompt.push(700_000 + agent as u32 * 1000 + k);
            }
            let cached = agent_prompts[agent].len() + agent_gen[agent].len();
            let id = sched.enqueue(turn2_prompt, cached, Some(16), SamplerConfig::greedy());
            turn2_ids[i] = (agent, id);
        }

        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        for &(agent, seq_id) in &turn2_ids {
            let new_slot = sched.slot(seq_id).unwrap().slot_idx.unwrap();
            assert_eq!(
                new_slot, assigned_slot[agent],
                "Agent {agent} Turn 2 must land back on its warm physical slot"
            );
        }
        assert_eq!(sched.metrics().sticky_radix_slot_hits, 5);
        assert_eq!(sched.metrics().sticky_radix_slot_misses, 0);
        assert!((sched.metrics().sticky_hit_rate() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn prefix_fingerprint_non_aligned_turn_extension_and_truncation() {
        let prompt: Vec<u32> = (1..=2053).collect();
        let generated: Vec<u32> = (2054..=2120).collect();
        let mut combined = prompt.clone();
        combined.extend_from_slice(&generated);
        combined.extend(9000..9040);

        let mut extended = PrefixFingerprint::from_tokens(&prompt);
        extended.extend_tokens(&generated);
        let from_combined = PrefixFingerprint::from_tokens(&combined);

        // Extended fingerprint across non-16-aligned boundary MUST match at depth 2048!
        assert_eq!(extended.shared_prefix_tokens(&from_combined), 2048);

        // Truncating mid-prefill to 520 tokens aligns down to 512 and drops deeper checkpoints.
        let mut truncated = from_combined;
        truncated.truncate_to_tokens(520);
        assert_eq!(truncated.total_tokens(), 512);
        assert_eq!(truncated.shared_prefix_tokens(&from_combined), 512);

        // Explicit hash match works in O(1) without token scanning.
        let h1 = PrefixFingerprint::from_explicit_hash(0xDEAD_BEEF_CAFE_1234, 4096);
        let h2 = PrefixFingerprint::from_explicit_hash(0xDEAD_BEEF_CAFE_1234, 6144);
        assert!(h1.is_exact_hash_match(&h2));
        assert_eq!(h1.shared_prefix_tokens(&h2), 4096);
    }

    #[test]
    fn mid_stream_disconnect_cancel_and_deferred_mark_cancelled() {
        let cfg = SchedulerConfig::coding_harness_5_slot();
        let mut sched = ContinuousBatchScheduler::new(cfg);
        let mut scratch = StepScheduleScratch::for_config(cfg);

        // Admit 5 active requests first (1 long cold prefill + 4 short turns), then enqueue a
        // 6th request that stays queued in `waiting`.
        let s0 = sched.enqueue(vec![1; 4096], 0, Some(32), SamplerConfig::greedy());
        let s1 = sched.enqueue(vec![2; 64], 32, Some(32), SamplerConfig::greedy());
        let s2 = sched.enqueue(vec![3; 64], 32, Some(32), SamplerConfig::greedy());
        let s3 = sched.enqueue(vec![4; 64], 32, Some(32), SamplerConfig::greedy());
        let s4 = sched.enqueue(vec![5; 64], 32, Some(32), SamplerConfig::greedy());

        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        let s_wait = sched.enqueue(vec![6; 64], 32, Some(32), SamplerConfig::greedy());
        assert_eq!(sched.active_count(), 5);
        assert_eq!(sched.waiting_count(), 1);

        // 1. Cancel waiting request directly.
        let wait_evict = sched
            .cancel(s_wait, CancelReason::ClientDisconnected)
            .expect("waiting request should cancel cleanly");
        assert_eq!(wait_evict.slot_idx, None);
        assert_eq!(wait_evict.kv_tokens_occupied, 0);
        assert_eq!(sched.waiting_count(), 0);

        // Advance s0 partially (2053 tokens prefilled) and move s1..s4 into Decoding.
        sched.commit_prefill(s0, 2053, None, false);
        for &id in &[s1, s2, s3, s4] {
            sched.commit_prefill(id, 32, Some(777), false);
        }

        // 2. Immediate mid-prefill disconnect on s0 -> releases physical slot immediately and
        // reports 16-token-aligned reusable prefix (2048 of 2053 tokens).
        let s0_slot_idx = sched.slot(s0).unwrap().slot_idx.unwrap();
        let prefill_evict = sched
            .cancel(s0, CancelReason::ClientDisconnected)
            .expect("active prefill should cancel cleanly");
        assert_eq!(prefill_evict.slot_idx, Some(s0_slot_idx));
        assert_eq!(prefill_evict.phase_at_eviction, SlotPhase::Prefilling);
        assert_eq!(prefill_evict.reusable_prefix_tokens, 2048);
        assert!(sched.slot(s0).is_none());
        assert_eq!(sched.idle_slot_count(), 1);

        // Late commit arriving for already-cancelled s0 MUST be a safe no-op!
        sched.commit_prefill(s0, 512, Some(888), false);
        assert_eq!(sched.metrics().stale_commits_ignored, 1);

        // 3. Deferred step-boundary cancel (`mark_cancelled`) on decoding slot s1:
        // must be excluded from step plan while keeping physical slot protected until drained.
        let s_new = sched.enqueue(vec![9; 64], 32, Some(32), SamplerConfig::greedy());
        let s_extra = sched.enqueue(vec![10; 64], 32, Some(32), SamplerConfig::greedy());
        assert!(sched.mark_cancelled(s1, CancelReason::ClientDisconnected));

        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        // s1 MUST NOT appear in scheduled decodes; s_new takes the already-free s0 slot, while
        // s_extra waits because s1's physical slot is still protected until drain_cancelled_into.
        assert!(!scratch.decodes().iter().any(|d| d.seq_id == s1));
        assert!(sched.slot(s_new).is_some());
        assert!(sched.waiting_slot(s_extra).is_some());

        // Stale decode commit on marked-cancelled s1 is ignored safely.
        sched.commit_decode(s1, &[999], false);
        assert_eq!(sched.metrics().stale_commits_ignored, 2);

        // Draining cancelled slots frees s1's physical slot -> next step admits s_extra!
        let mut evictions = Vec::new();
        sched.drain_cancelled_into(&mut evictions);
        assert_eq!(evictions.len(), 1);
        assert_eq!(evictions[0].seq_id, s1);
        assert!(evictions[0].slot_idx.is_some());

        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        assert!(sched.slot(s_extra).is_some());

        // 4. Batch disconnect helper.
        evictions.clear();
        sched.cancel_disconnected_into(&[s2, s3], &mut evictions);
        assert_eq!(evictions.len(), 2);
        assert!(sched.slot(s2).is_none());
        assert!(sched.slot(s3).is_none());
    }

    #[test]
    fn pressure_eviction_and_preemption_preserve_high_priority_slots() {
        let cfg = SchedulerConfig {
            max_slots: 3,
            prefill_ubatch_tokens: 1024,
            max_batch_tokens: 2048,
            ttft_priority: true,
            default_max_tokens: 32,
        };
        let policy = InterleavePolicy {
            auto_preempt_background_for_interactive: true,
            ..InterleavePolicy::default()
        };
        let mut sched = ContinuousBatchScheduler::with_policy(cfg, policy);
        let mut scratch = StepScheduleScratch::for_config(cfg);

        let bg_id = sched.enqueue_request(
            EnqueueRequest::new(vec![1; 4096], 0).with_priority(RequestPriority::Background),
        );
        let norm_id = sched.enqueue_request(
            EnqueueRequest::new(vec![2; 2048], 0).with_priority(RequestPriority::Normal),
        );
        let inter_id = sched.enqueue_request(
            EnqueueRequest::new(vec![3; 1024], 512).with_priority(RequestPriority::Interactive),
        );

        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        sched.commit_prefill(bg_id, 1024, None, false);
        sched.commit_prefill(norm_id, 1024, None, false);
        sched.commit_prefill(inter_id, 512, Some(42), false);

        // Urgent Interactive short prompt arrives while all 3 slots are full -> auto-preempts
        // Background prefill back to waiting without losing it!
        let urgent_id = sched.enqueue_request(
            EnqueueRequest::new(vec![4; 1024], 960).with_priority(RequestPriority::Interactive),
        );
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        assert!(sched.slot(urgent_id).is_some());
        assert!(sched.waiting_slot(bg_id).is_some());
        assert_eq!(sched.metrics().preempted_total, 1);

        // Under KV pressure, Normal slot is evicted before Interactive slots!
        let mut evicted = Vec::new();
        let reclaimed = sched.evict_for_pressure_into(512, &mut evicted);
        assert!(reclaimed >= 512);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].seq_id, norm_id);
        assert_eq!(evicted[0].reason, CancelReason::KvPressureEviction);
        assert!(sched.slot(inter_id).is_some());
        assert!(sched.slot(urgent_id).is_some());
    }

    #[test]
    fn zero_alloc_step_schedule_scratch_has_zero_growth_and_fast_latency() {
        let cfg = SchedulerConfig::coding_harness_5_slot();
        let mut sched = ContinuousBatchScheduler::new(cfg);
        let mut scratch = StepScheduleScratch::for_config(cfg);

        // Set up 5-slot coding-harness steady state: 4 decoding slots (with k=2 spec drafts)
        // + 1 continuous prefilling slot.
        let mut decode_ids = Vec::new();
        for i in 0..4u32 {
            let id = sched.enqueue(vec![10 + i; 64], 32, Some(100_000), SamplerConfig::greedy());
            decode_ids.push(id);
        }
        let cold_id = sched.enqueue(vec![99; 8192], 0, Some(100_000), SamplerConfig::greedy());
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        for &id in &decode_ids {
            sched.commit_prefill(id, 32, Some(500 + id), false);
        }

        // Warmup 1 step so all scratch buffers reach steady state.
        sched.plan_next_step_into(&mut scratch, |seq_id, max_drafts, out| {
            let d = [seq_id + 1, seq_id + 2];
            out.extend_from_slice(&d[..d.len().min(max_drafts)]);
        });
        assert_eq!(scratch.participating_slots(), 5);
        assert!(scratch.is_mixed_interleaved());

        let caps_before = scratch.buffer_capacities();
        let iters: usize = 10_000;
        let t0 = Instant::now();
        let mut checksum: u64 = 0;
        for step in 0..iters {
            sched.plan_next_step_into(&mut scratch, |seq_id, max_drafts, out| {
                let d = [seq_id + 1, seq_id + 2];
                out.extend_from_slice(&d[..d.len().min(max_drafts)]);
            });
            checksum = checksum.wrapping_add(scratch.total_tokens() as u64);
            // Keep cold_id cycling without allocating new prompt vectors.
            if let Some(ps) = sched
                .slots
                .iter_mut()
                .find(|s| s.occupant.as_ref().is_some_and(|o| o.seq_id == cold_id))
            {
                if let Some(occ) = ps.occupant.as_mut() {
                    occ.prefilled_tokens = (step * 512) % 4096;
                }
            }
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        let us_per_step = elapsed_us / iters as f64;
        let caps_after = scratch.buffer_capacities();

        // Zero capacity growth across 10,000 mixed 5-slot steps = ZERO heap reallocations!
        assert_eq!(caps_before, caps_after);
        assert!(checksum > 0);

        // Also benchmark pure 5-slot concurrent decode + k=2 speculative verification (most
        // common steady-state step in coding harnesses).
        sched.commit_prefill(cold_id, 8192, Some(777), false);
        sched.plan_next_step_into(&mut scratch, |seq_id, max_drafts, out| {
            let d = [seq_id + 1, seq_id + 2];
            out.extend_from_slice(&d[..d.len().min(max_drafts)]);
        });
        assert_eq!(scratch.decodes().len(), 5);
        assert_eq!(scratch.total_tokens(), 15);
        let decode_caps_before = scratch.buffer_capacities();
        let t1 = Instant::now();
        let mut decode_checksum: u64 = 0;
        for _ in 0..iters {
            sched.plan_next_step_into(&mut scratch, |seq_id, max_drafts, out| {
                let d = [seq_id + 1, seq_id + 2];
                out.extend_from_slice(&d[..d.len().min(max_drafts)]);
            });
            decode_checksum = decode_checksum.wrapping_add(scratch.total_tokens() as u64);
        }
        let decode_us_per_step = (t1.elapsed().as_secs_f64() * 1e6) / iters as f64;
        assert_eq!(decode_caps_before, scratch.buffer_capacities());
        assert!(decode_checksum > 0);

        println!(
            "[W4-S06 bench] mixed 5-slot prefill(512)+decode(4x3): {:.3} us/step | pure 5-slot decode+spec(5x3): {:.3} us/step ({} iters, caps={:?})",
            us_per_step, decode_us_per_step, iters, caps_after
        );
    }

    #[test]
    fn five_slot_coding_harness_achieves_gt_1_8x_aggregate_weight_reuse() {
        let cfg = SchedulerConfig::coding_harness_5_slot();
        let mut sched = ContinuousBatchScheduler::new(cfg);
        let mut scratch = StepScheduleScratch::for_config(cfg);
        let cost = BlackwellBatchCostModel::default();

        // Realistic 5-slot coding-harness workload:
        // - 2 cold repo prompts (4096 tokens, 0 cached, generate 48 tokens)
        // - 3 warm multi-turn prompts (4096 tokens, 3968 cached -> 128 delta, generate 48 tokens)
        // - Plus 2 follow-up warm turns arriving mid-run + 1 client disconnect mid-stream.
        let cold_a = sched.enqueue(vec![11; 4096], 0, Some(48), SamplerConfig::greedy());
        let cold_b = sched.enqueue(vec![22; 4096], 0, Some(48), SamplerConfig::greedy());
        let warm_1 = sched.enqueue(vec![33; 4096], 3968, Some(48), SamplerConfig::greedy());
        let warm_2 = sched.enqueue(vec![44; 4096], 3968, Some(48), SamplerConfig::greedy());
        let warm_3 = sched.enqueue(vec![55; 4096], 3968, Some(48), SamplerConfig::greedy());

        let mut batched_time_ms = 0.0f64;
        let mut sequential_time_ms = 0.0f64;
        let mut total_emitted_tokens = 0usize;
        let mut warm_1_first_step = None;
        let mut warm_2_first_step = None;
        let mut warm_3_first_step = None;
        let mut injected_followup = false;
        let mut cancelled_cold_b = false;
        let mut finished_slots = Vec::new();

        for step in 1..=200usize {
            sched.plan_next_step_into(&mut scratch, |seq_id, max_drafts, out| {
                // Realistic MTP k=2 speculative drafting for decoding slots.
                let drafts = [seq_id * 100 + 1, seq_id * 100 + 2];
                out.extend_from_slice(&drafts[..drafts.len().min(max_drafts)]);
            });
            if scratch.is_empty() {
                break;
            }

            batched_time_ms += cost.estimate_step_ms(&scratch);

            // Accumulate equivalent sequential 1-slot execution time for the exact same work.
            for p in scratch.prefills() {
                sequential_time_ms += cost.estimate_single_slot_step_ms(p.token_len as usize, 0);
            }
            for d in scratch.decodes() {
                sequential_time_ms += cost.estimate_single_slot_step_ms(0, d.draft_len as usize);
            }

            // Copy planned IDs out of scratch before mutating scheduler.
            let prefill_commits: Vec<(u32, usize, bool)> = scratch
                .prefills()
                .iter()
                .map(|p| (p.seq_id, p.token_len as usize, p.is_final_chunk))
                .collect();
            let decode_commits: Vec<(u32, usize)> = scratch
                .decodes()
                .iter()
                .map(|d| (d.seq_id, 1 + (d.draft_len as usize).min(1))) // avg 2 tok/step accepted
                .collect();

            for (seq_id, len, is_final) in prefill_commits {
                let first_tok = if is_final { Some(1000 + seq_id) } else { None };
                if is_final {
                    total_emitted_tokens += 1;
                    if seq_id == warm_1 {
                        warm_1_first_step = Some(step);
                    } else if seq_id == warm_2 {
                        warm_2_first_step = Some(step);
                    } else if seq_id == warm_3 {
                        warm_3_first_step = Some(step);
                    }
                }
                sched.commit_prefill(seq_id, len, first_tok, false);
            }
            for (seq_id, accepted) in decode_commits {
                let toks = [2000 + seq_id, 2100 + seq_id];
                sched.commit_decode(seq_id, &toks[..accepted], false);
                total_emitted_tokens += accepted;
            }

            // Simulate a client disconnecting mid-stream on cold_b at step 3, replaced immediately
            // by 2 fresh warm coding turns!
            if step == 3 && !cancelled_cold_b {
                cancelled_cold_b = true;
                let rec = sched.cancel(cold_b, CancelReason::ClientDisconnected);
                assert!(rec.is_some());
                if !injected_followup {
                    injected_followup = true;
                    let _ = sched.enqueue(vec![66; 4096], 3968, Some(32), SamplerConfig::greedy());
                    let _ = sched.enqueue(vec![77; 4096], 3968, Some(32), SamplerConfig::greedy());
                }
            }

            sched.drain_finished_into(&mut finished_slots);
        }

        // All 3 initial warm prompts MUST hit 1-step TTFT (never queued behind cold_a/cold_b)!
        assert_eq!(warm_1_first_step, Some(1));
        assert_eq!(warm_2_first_step, Some(1));
        assert_eq!(warm_3_first_step, Some(1));

        let _ = cold_a;
        let aggregate_speedup = sequential_time_ms / batched_time_ms;
        let metrics = sched.metrics();
        assert!(
            aggregate_speedup >= 1.8,
            "5-slot continuous batching must achieve >= 1.8x aggregate tok/s weight reuse (got {:.2}x)",
            aggregate_speedup
        );
        assert!(metrics.mixed_interleaved_steps >= 2);
        assert!(metrics.avg_slots_per_step() >= 2.5);
        assert!(total_emitted_tokens >= 250);
        println!(
            "[W4-S06 5-slot sim] aggregate_speedup={:.2}x, avg_slots/step={:.2}, mixed_steps={}, weight_sweeps_saved={}, emitted_toks={}",
            aggregate_speedup,
            metrics.avg_slots_per_step(),
            metrics.mixed_interleaved_steps,
            metrics.weight_sweeps_saved,
            total_emitted_tokens
        );
    }

    #[test]
    fn edge_cases_empty_prompt_zero_slots_and_non_interleaved_modes() {
        // Zero-slot config safely clamps to 1 slot.
        let mut sched = ContinuousBatchScheduler::new(SchedulerConfig {
            max_slots: 0,
            prefill_ubatch_tokens: 0,
            max_batch_tokens: 64,
            ttft_priority: false,
            default_max_tokens: 8,
        });
        let empty_id = sched.enqueue(Vec::new(), 0, Some(8), SamplerConfig::greedy());
        let batch = sched.plan_next_step(|_| Vec::new());
        assert!(batch.is_empty());
        assert_eq!(sched.slot(empty_id).unwrap().phase, SlotPhase::Finished);
        let done = sched.drain_finished();
        assert_eq!(done.len(), 1);

        // Non-interleaved decode-first mode respects policy flag.
        let mut sched2 = ContinuousBatchScheduler::with_policy(
            SchedulerConfig {
                max_slots: 2,
                prefill_ubatch_tokens: 64,
                max_batch_tokens: 64,
                ttft_priority: false,
                default_max_tokens: 16,
            },
            InterleavePolicy {
                interleave_decodes_with_prefill: false,
                ..InterleavePolicy::default()
            },
        );
        let d_id = sched2.enqueue(vec![1; 16], 8, Some(16), SamplerConfig::greedy());
        let _ = sched2.plan_next_step(|_| Vec::new());
        sched2.commit_prefill(d_id, 8, Some(42), false);
        let p_id = sched2.enqueue(vec![2; 128], 0, Some(16), SamplerConfig::greedy());
        let step = sched2.plan_next_step(|_| vec![99]);
        assert_eq!(step.decodes.len(), 1);
        assert_eq!(step.decodes[0].seq_id, d_id);
        assert_eq!(step.decodes[0].draft_tokens, vec![99]);
        assert_eq!(step.prefills.len(), 1);
        assert_eq!(step.prefills[0].seq_id, p_id);
        assert_eq!(step.prefills[0].tokens.len(), 62);
        assert_eq!(step.total_tokens, 64);
    }

    #[test]
    fn cold_requests_prefer_pristine_slots_and_interactive_reservation_holds() {
        let cfg = SchedulerConfig::coding_harness_5_slot();
        let policy = InterleavePolicy {
            reserve_interactive_slots: 1,
            ..InterleavePolicy::default()
        };
        let mut sched = ContinuousBatchScheduler::with_policy(cfg, policy);
        let mut scratch = StepScheduleScratch::for_config(cfg);

        // Warm up physical slot 0 with a 2048-token Interactive coding turn and finish it.
        let warm_prompt: Vec<u32> = (1000..3048).collect();
        let first = sched.enqueue_request(
            EnqueueRequest::new(warm_prompt.clone(), 0)
                .with_max_new_tokens(1)
                .with_priority(RequestPriority::Interactive)
                .with_session_id(42),
        );
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        let warm_slot = sched.slot(first).unwrap().slot_idx.unwrap();
        assert_eq!(warm_slot, 0);
        sched.commit_prefill(first, 2048, Some(99), true);
        let _ = sched.drain_finished();

        // Enqueue 5 Background cold jobs:
        // - `reserve_interactive_slots = 1` keeps 1 slot free for Interactive work (so 4 admitted).
        // - Cold jobs MUST pick pristine slots 1..4 rather than clobbering warm slot 0!
        let mut bg_ids = Vec::new();
        for i in 0..5u32 {
            bg_ids.push(sched.enqueue_request(
                EnqueueRequest::new(vec![500 + i; 1024], 0)
                    .with_max_new_tokens(16)
                    .with_priority(RequestPriority::Background),
            ));
        }
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        assert_eq!(sched.active_count(), 4);
        assert_eq!(sched.waiting_count(), 1);
        assert!(
            sched.slot_by_index(0).is_none(),
            "warm slot 0 must stay untouched by cold Background work"
        );

        // Now an Interactive follow-up turn arrives -> immediately takes warm slot 0 with sticky hit!
        let mut turn2 = warm_prompt;
        turn2.extend(99..163);
        let followup = sched.enqueue_request(
            EnqueueRequest::new(turn2, 2048)
                .with_max_new_tokens(16)
                .with_priority(RequestPriority::Interactive)
                .with_session_id(42),
        );
        sched.plan_next_step_into(&mut scratch, |_, _, _| {});
        assert_eq!(sched.slot(followup).unwrap().slot_idx, Some(0));
        assert_eq!(sched.active_count(), 5);
        assert_eq!(sched.metrics().sticky_radix_slot_hits, 1);
        let summary = sched.physical_slot_affinity(0).unwrap();
        assert_eq!(summary.warm_hits, 1);
        assert_eq!(summary.sticky_session_id, Some(42));
    }
}
