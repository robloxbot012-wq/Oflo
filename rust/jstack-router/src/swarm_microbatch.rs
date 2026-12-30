//! Concurrent Swarm Micro-Batch Coalescing (`U_eff(m)` expert-union batching scheduler)
//! for `jstack-router` across 1..=5 concurrent local agents.
//!
//! When a single interactive user is active (`active_agents <= 1`), decode steps flush
//! immediately with `0 us` coalescing wait (`FlushReason::SoloImmediate`). When 2..=5 local
//! swarm agents are active concurrently, decode steps lock-step into a single coalesced
//! micro-batch within `coalesce_window_us` (default `600 us`), amortizing MoE expert weight
//! fetches from `m * e_act` down to `U_eff(m)` without ever resetting the earliest arrival's
//! deadline (zero starvation).

use oflo_core::strata::{u_eff, u_uniform, DEFAULT_LOCALITY_ETA};
use oflo_engine::OfloEngine;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;
use tokio::sync::{oneshot, Notify};
use tokio::task::JoinHandle;
use tokio::time::Instant;

/// Default maximum concurrent local agents coalesced into a single micro-batch.
pub const DEFAULT_MAX_BATCH_AGENTS: usize = 5;

/// Default coalescing window in microseconds for staggered swarm arrivals.
pub const DEFAULT_COALESCE_WINDOW_US: u64 = 600;

/// Default minimum shared prefix token length for prefix-locality grouping.
pub const DEFAULT_MIN_SHARED_PREFIX_TOKENS: usize = 64;

/// Default MoE total expert count (Qwen4-397B: 256 experts).
pub const DEFAULT_EXPERT_COUNT: u32 = 256;

/// Default MoE active experts per token (Qwen4-397B: top-8).
pub const DEFAULT_EXPERT_USED_COUNT: u32 = 8;

/// Configuration for concurrent swarm micro-batch coalescing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SwarmBatchConfig {
    /// Maximum number of concurrent agents merged into one decode micro-batch (default `5`).
    pub max_batch_agents: usize,
    /// Maximum wait window in microseconds from the first queued step before flushing (default `600`).
    pub coalesce_window_us: u64,
    /// Minimum shared prefix length in tokens to qualify steps for shared-prefix grouping (default `64`).
    pub min_shared_prefix_tokens: usize,
    /// Total routed MoE experts per layer (`E`, e.g. `256` for Qwen4, `384` for DeepSeek).
    pub expert_count: u32,
    /// Active routed experts selected per token (`e_act`, e.g. `8` for Qwen4, `6` for DeepSeek).
    pub expert_used_count: u32,
    /// Routing locality factor `eta_loc` in `[0.0, 1.0]` (default `0.55`, matching `oflo-core`).
    pub locality_eta: f64,
}

impl Default for SwarmBatchConfig {
    fn default() -> Self {
        Self {
            max_batch_agents: DEFAULT_MAX_BATCH_AGENTS,
            coalesce_window_us: DEFAULT_COALESCE_WINDOW_US,
            min_shared_prefix_tokens: DEFAULT_MIN_SHARED_PREFIX_TOKENS,
            expert_count: DEFAULT_EXPERT_COUNT,
            expert_used_count: DEFAULT_EXPERT_USED_COUNT,
            locality_eta: DEFAULT_LOCALITY_ETA,
        }
    }
}

impl SwarmBatchConfig {
    /// Constructs a config aligned with an active `OfloEngine`'s compiled MoE geometry.
    pub fn from_engine(engine: &OfloEngine) -> Self {
        Self {
            expert_count: engine.plan.hyper.expert_count as u32,
            expert_used_count: engine.plan.hyper.expert_used_count as u32,
            ..Self::default()
        }
    }

    /// Qwen4 MoE preset (`256E`, `top-8`, `eta_loc = 0.55`).
    pub fn qwen4_default() -> Self {
        Self {
            expert_count: 256,
            expert_used_count: 8,
            ..Self::default()
        }
    }

    /// DeepSeek MoE preset (`384E`, `top-6`, `eta_loc = 0.55`).
    pub fn deepseek_default() -> Self {
        Self {
            expert_count: 384,
            expert_used_count: 6,
            ..Self::default()
        }
    }

    /// Returns a sanitized copy with valid domain bounds enforced at the boundary.
    pub fn normalized(&self) -> Self {
        let max_batch_agents = self.max_batch_agents.max(1);
        let locality_eta = if self.locality_eta.is_finite() {
            self.locality_eta.clamp(0.0, 1.0)
        } else {
            DEFAULT_LOCALITY_ETA
        };
        let expert_used_count = if self.expert_count > 0 {
            self.expert_used_count.min(self.expert_count)
        } else {
            self.expert_used_count
        };
        Self {
            max_batch_agents,
            coalesce_window_us: self.coalesce_window_us,
            min_shared_prefix_tokens: self.min_shared_prefix_tokens,
            expert_count: self.expert_count,
            expert_used_count,
            locality_eta,
        }
    }
}

/// Expert-union `U_eff(m)` bandwidth amortization metrics for a coalesced batch of `m` agents.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchAmortizationMetrics {
    /// Number of concurrent agent decode steps coalesced into this batch (`m`).
    pub batch_m: usize,
    /// Total routed experts per MoE layer (`E`).
    pub expert_count: u32,
    /// Active routed experts per token (`e_act`).
    pub expert_used_count: u32,
    /// Clamped routing locality factor `eta_loc` in `[0.0, 1.0]`.
    pub locality_eta: f64,
    /// Uniform independent-routing union size `U_unif(m) = E * (1 - (1 - e_act / E)^m)`.
    pub u_uniform: f64,
    /// Effective unique experts loaded per layer `U_eff(m) = e_act + (U_unif(m) - e_act) * (1 - eta_loc)`.
    pub u_eff: f64,
    /// Ratio `U_eff(m) / e_act` (`1.0` for `m <= 1` or dense models).
    pub u_eff_ratio: f64,
    /// Uncoalesced serial expert loads across `m` agents (`m * e_act`, or `m` for dense).
    pub naive_expert_loads: f64,
    /// Amortized unique experts loaded per agent (`U_eff(m) / m`).
    pub experts_per_agent: f64,
    /// Fraction of expert weight bandwidth saved vs serial execution (`1 - U_eff(m) / (m * e_act)`).
    pub expert_bandwidth_savings_fraction: f64,
    /// Effective MoE weight-bandwidth throughput multiplier (`(m * e_act) / U_eff(m)`).
    pub throughput_speedup_factor: f64,
}

/// Estimates MoE expert-union amortization for `batch_m` concurrent agents using `oflo-core`'s
/// exact `U_eff(m)` roofline formula:
///
/// - `U_unif(m) = E * (1 - (1 - e_act / E)^m)`
/// - `U_eff(m) = e_act + (U_unif(m) - e_act) * (1 - eta_loc)`
pub fn estimate_batch_u_eff_savings(
    batch_m: usize,
    expert_count: u32,
    expert_used: u32,
    eta_loc: f64,
) -> BatchAmortizationMetrics {
    let eta = if eta_loc.is_finite() {
        eta_loc.clamp(0.0, 1.0)
    } else {
        DEFAULT_LOCALITY_ETA
    };

    if batch_m == 0 {
        return BatchAmortizationMetrics {
            batch_m: 0,
            expert_count,
            expert_used_count: expert_used,
            locality_eta: eta,
            u_uniform: 0.0,
            u_eff: 0.0,
            u_eff_ratio: 1.0,
            naive_expert_loads: 0.0,
            experts_per_agent: 0.0,
            expert_bandwidth_savings_fraction: 0.0,
            throughput_speedup_factor: 1.0,
        };
    }

    let is_dense = expert_count <= 1 || expert_used == 0;
    let e_act = if is_dense {
        1.0
    } else {
        expert_used.min(expert_count) as f64
    };

    let u_unif = u_uniform(expert_count, expert_used, batch_m);
    let u_effective = u_eff(expert_count, expert_used, batch_m, eta);
    let naive_loads = batch_m as f64 * e_act;
    let u_ratio = if e_act > 0.0 {
        u_effective / e_act
    } else {
        1.0
    };
    let experts_per_agent = u_effective / batch_m as f64;
    let speedup = if u_effective > 0.0 {
        naive_loads / u_effective
    } else {
        1.0
    };
    let savings = if naive_loads > 0.0 {
        (1.0 - (u_effective / naive_loads)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    BatchAmortizationMetrics {
        batch_m,
        expert_count,
        expert_used_count: if is_dense {
            expert_used
        } else {
            expert_used.min(expert_count)
        },
        locality_eta: eta,
        u_uniform: u_unif,
        u_eff: u_effective,
        u_eff_ratio: u_ratio,
        naive_expert_loads: naive_loads,
        experts_per_agent,
        expert_bandwidth_savings_fraction: savings,
        throughput_speedup_factor: speedup,
    }
}

/// Reason a micro-batch was sealed and dispatched to the decode executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlushReason {
    /// Solo active agent (`active_agents <= 1`): flushed immediately with `0 us` coalesce wait.
    SoloImmediate,
    /// Reached `config.max_batch_agents` (e.g. 5 concurrent agents).
    FullBatch,
    /// All currently registered active agents (`2..=max_batch_agents`) arrived in lock-step.
    ActiveQuorum,
    /// Coalescing window (`coalesce_window_us`) elapsed before quorum; flushed without starvation.
    WindowTimeout,
    /// Batcher shutting down; drained queued steps cleanly.
    ShutdownDrain,
}

/// Lock-free atomic telemetry counters for concurrent swarm micro-batch coalescing.
#[derive(Debug, Default)]
pub struct BatchCoalesceStats {
    pub total_batches: AtomicU64,
    pub total_steps: AtomicU64,
    pub solo_immediate_flushes: AtomicU64,
    pub full_batch_flushes: AtomicU64,
    pub active_quorum_flushes: AtomicU64,
    pub timeout_flushes: AtomicU64,
    pub shutdown_drain_flushes: AtomicU64,
    pub total_wait_us: AtomicU64,
    pub max_wait_us: AtomicU64,
    pub max_batch_size_seen: AtomicU64,
    pub shared_prefix_batches: AtomicU64,
    pub total_naive_expert_loads_milli: AtomicU64,
    pub total_u_eff_expert_loads_milli: AtomicU64,
    pub failed_batches: AtomicU64,
}

/// Serializable point-in-time snapshot of [`BatchCoalesceStats`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchCoalesceStatsSnapshot {
    pub total_batches: u64,
    pub total_steps: u64,
    pub solo_immediate_flushes: u64,
    pub full_batch_flushes: u64,
    pub active_quorum_flushes: u64,
    pub timeout_flushes: u64,
    pub shutdown_drain_flushes: u64,
    pub total_wait_us: u64,
    pub max_wait_us: u64,
    pub max_batch_size_seen: u64,
    pub shared_prefix_batches: u64,
    pub failed_batches: u64,
    pub mean_batch_size: f64,
    pub mean_wait_us: f64,
    pub cumulative_naive_expert_loads: f64,
    pub cumulative_u_eff_expert_loads: f64,
    pub cumulative_bandwidth_savings_fraction: f64,
    pub cumulative_speedup_factor: f64,
}

impl BatchCoalesceStats {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a completed or failed coalesced micro-batch using lock-free atomics.
    pub fn record_batch(
        &self,
        batch_size: usize,
        wait_us: u64,
        reason: FlushReason,
        has_shared_prefix_reuse: bool,
        amortization: &BatchAmortizationMetrics,
        succeeded: bool,
    ) {
        let size_u64 = batch_size as u64;
        self.total_batches.fetch_add(1, Ordering::Relaxed);
        self.total_steps.fetch_add(size_u64, Ordering::Relaxed);
        match reason {
            FlushReason::SoloImmediate => {
                self.solo_immediate_flushes.fetch_add(1, Ordering::Relaxed);
            }
            FlushReason::FullBatch => {
                self.full_batch_flushes.fetch_add(1, Ordering::Relaxed);
            }
            FlushReason::ActiveQuorum => {
                self.active_quorum_flushes.fetch_add(1, Ordering::Relaxed);
            }
            FlushReason::WindowTimeout => {
                self.timeout_flushes.fetch_add(1, Ordering::Relaxed);
            }
            FlushReason::ShutdownDrain => {
                self.shutdown_drain_flushes.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.total_wait_us.fetch_add(wait_us, Ordering::Relaxed);
        self.max_wait_us.fetch_max(wait_us, Ordering::Relaxed);
        self.max_batch_size_seen
            .fetch_max(size_u64, Ordering::Relaxed);
        if has_shared_prefix_reuse {
            self.shared_prefix_batches.fetch_add(1, Ordering::Relaxed);
        }
        let naive_milli = (amortization.naive_expert_loads * 1000.0).round().max(0.0) as u64;
        let u_eff_milli = (amortization.u_eff * 1000.0).round().max(0.0) as u64;
        self.total_naive_expert_loads_milli
            .fetch_add(naive_milli, Ordering::Relaxed);
        self.total_u_eff_expert_loads_milli
            .fetch_add(u_eff_milli, Ordering::Relaxed);
        if !succeeded {
            self.failed_batches.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Captures a consistent telemetry snapshot for metrics / observability endpoints.
    pub fn snapshot(&self) -> BatchCoalesceStatsSnapshot {
        let total_batches = self.total_batches.load(Ordering::Relaxed);
        let total_steps = self.total_steps.load(Ordering::Relaxed);
        let total_wait_us = self.total_wait_us.load(Ordering::Relaxed);
        let naive_loads = self.total_naive_expert_loads_milli.load(Ordering::Relaxed) as f64 / 1000.0;
        let u_eff_loads = self.total_u_eff_expert_loads_milli.load(Ordering::Relaxed) as f64 / 1000.0;

        let mean_batch_size = if total_batches > 0 {
            total_steps as f64 / total_batches as f64
        } else {
            0.0
        };
        let mean_wait_us = if total_batches > 0 {
            total_wait_us as f64 / total_batches as f64
        } else {
            0.0
        };
        let cumulative_bandwidth_savings_fraction = if naive_loads > 0.0 {
            (1.0 - (u_eff_loads / naive_loads)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cumulative_speedup_factor = if u_eff_loads > 0.0 {
            naive_loads / u_eff_loads
        } else {
            1.0
        };

        BatchCoalesceStatsSnapshot {
            total_batches,
            total_steps,
            solo_immediate_flushes: self.solo_immediate_flushes.load(Ordering::Relaxed),
            full_batch_flushes: self.full_batch_flushes.load(Ordering::Relaxed),
            active_quorum_flushes: self.active_quorum_flushes.load(Ordering::Relaxed),
            timeout_flushes: self.timeout_flushes.load(Ordering::Relaxed),
            shutdown_drain_flushes: self.shutdown_drain_flushes.load(Ordering::Relaxed),
            total_wait_us,
            max_wait_us: self.max_wait_us.load(Ordering::Relaxed),
            max_batch_size_seen: self.max_batch_size_seen.load(Ordering::Relaxed),
            shared_prefix_batches: self.shared_prefix_batches.load(Ordering::Relaxed),
            failed_batches: self.failed_batches.load(Ordering::Relaxed),
            mean_batch_size,
            mean_wait_us,
            cumulative_naive_expert_loads: naive_loads,
            cumulative_u_eff_expert_loads: u_eff_loads,
            cumulative_bandwidth_savings_fraction,
            cumulative_speedup_factor,
        }
    }

    /// Resets all counters to zero.
    pub fn reset(&self) {
        self.total_batches.store(0, Ordering::Relaxed);
        self.total_steps.store(0, Ordering::Relaxed);
        self.solo_immediate_flushes.store(0, Ordering::Relaxed);
        self.full_batch_flushes.store(0, Ordering::Relaxed);
        self.active_quorum_flushes.store(0, Ordering::Relaxed);
        self.timeout_flushes.store(0, Ordering::Relaxed);
        self.shutdown_drain_flushes.store(0, Ordering::Relaxed);
        self.total_wait_us.store(0, Ordering::Relaxed);
        self.max_wait_us.store(0, Ordering::Relaxed);
        self.max_batch_size_seen.store(0, Ordering::Relaxed);
        self.shared_prefix_batches.store(0, Ordering::Relaxed);
        self.total_naive_expert_loads_milli.store(0, Ordering::Relaxed);
        self.total_u_eff_expert_loads_milli.store(0, Ordering::Relaxed);
        self.failed_batches.store(0, Ordering::Relaxed);
    }
}

/// One local agent's incremental decode (or speculative verify) step submitted to [`SwarmMicroBatcher`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentDecodeStep {
    /// Stable caller/agent identifier (e.g. `"agent-0"`).
    pub agent_id: String,
    /// Physical sequence slot id in `OfloEngine` (`KV` + `DeltaNet SSM` state owner).
    pub seq_id: u32,
    /// Starting KV position for `tokens[0]`.
    pub kv_pos: usize,
    /// Token id(s) to evaluate in this step (typically 1 decode token, or `1 + k` verify tokens).
    pub tokens: Vec<u32>,
    /// Optional prefix fingerprint hash (aligned with `X-Aide-Prefix-Hash` / `PrefixFingerprint`).
    pub shared_prefix_hash: Option<u64>,
    /// Number of tokens in the agent's shared prefix.
    pub shared_prefix_tokens: usize,
}

impl AgentDecodeStep {
    /// Creates a standard 1-token incremental decode step.
    pub fn single_token(agent_id: impl Into<String>, seq_id: u32, kv_pos: usize, token: u32) -> Self {
        Self {
            agent_id: agent_id.into(),
            seq_id,
            kv_pos,
            tokens: vec![token],
            shared_prefix_hash: None,
            shared_prefix_tokens: 0,
        }
    }

    /// Creates a multi-token step (e.g. chunked prefill tail or speculative verification).
    pub fn with_tokens(
        agent_id: impl Into<String>,
        seq_id: u32,
        kv_pos: usize,
        tokens: Vec<u32>,
    ) -> Self {
        Self {
            agent_id: agent_id.into(),
            seq_id,
            kv_pos,
            tokens,
            shared_prefix_hash: None,
            shared_prefix_tokens: 0,
        }
    }

    /// Attaches a shared-prefix fingerprint and token length for prefix-locality batch grouping.
    pub fn with_shared_prefix(mut self, prefix_hash: u64, prefix_tokens: usize) -> Self {
        self.shared_prefix_hash = Some(prefix_hash);
        self.shared_prefix_tokens = prefix_tokens;
        self
    }
}

/// Sealed micro-batch of `1..=max_batch_agents` agent decode steps executed together in one
/// expert-union sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CoalescedDecodeBatch {
    /// Monotonically increasing batch sequence number (`1, 2, ...`).
    pub batch_id: u64,
    /// Ordered decode steps in this batch (shared-prefix groups clustered contiguously).
    pub steps: Vec<AgentDecodeStep>,
    /// Why the batcher flushed this batch.
    pub flush_reason: FlushReason,
    /// Time elapsed from the oldest queued step to flush (`0` for [`FlushReason::SoloImmediate`]).
    pub wait_us: u64,
    /// Number of steps belonging to a qualifying shared-prefix group (`>= 2` agents sharing a
    /// prefix of at least `min_shared_prefix_tokens`).
    pub shared_prefix_agents: usize,
    /// `U_eff(m)` expert-union amortization metrics for this batch.
    pub amortization: BatchAmortizationMetrics,
}

impl CoalescedDecodeBatch {
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn has_shared_prefix_reuse(&self) -> bool {
        self.shared_prefix_agents >= 2
    }
}

/// Result returned to each individual agent once its coalesced micro-batch completes.
#[derive(Debug, Clone, PartialEq)]
pub struct StepDecodeOutput {
    pub agent_id: String,
    pub seq_id: u32,
    /// Final-token logits produced for this agent's step.
    pub logits: Vec<f32>,
    /// Batch identifier in which this step executed.
    pub batch_id: u64,
    /// Effective batch size `m` (`1..=max_batch_agents`).
    pub batch_size: usize,
    /// Microseconds the batch waited before flushing (`0` on solo immediate flush).
    pub wait_us: u64,
    /// Flush trigger for the enclosing micro-batch.
    pub flush_reason: FlushReason,
    /// `U_eff(m)` amortization metrics for the enclosing micro-batch.
    pub amortization: BatchAmortizationMetrics,
}

/// Synchronous compute executor invoked on a Tokio blocking worker thread for each coalesced
/// micro-batch so GPU/CPU forward passes never stall the async coalescing reactor.
pub trait BatchDecodeExecutor: Send + Sync + 'static {
    /// Executes every step in `batch.steps` and returns one logits vector per step in exact
    /// `batch.steps` order (`output.len() == batch.steps.len()`).
    fn execute_batch(&self, batch: &CoalescedDecodeBatch) -> Result<Vec<Vec<f32>>, String>;
}

/// Concrete [`BatchDecodeExecutor`] wired directly to an in-process `Arc<OfloEngine>`.
#[derive(Clone)]
pub struct OfloEngineBatchExecutor(pub Arc<OfloEngine>);

impl OfloEngineBatchExecutor {
    pub fn new(engine: Arc<OfloEngine>) -> Self {
        Self(engine)
    }

    pub fn engine(&self) -> &Arc<OfloEngine> {
        &self.0
    }
}

impl BatchDecodeExecutor for OfloEngineBatchExecutor {
    fn execute_batch(&self, batch: &CoalescedDecodeBatch) -> Result<Vec<Vec<f32>>, String> {
        let mut outputs = Vec::with_capacity(batch.steps.len());
        for step in &batch.steps {
            if step.tokens.is_empty() {
                return Err(format!(
                    "agent '{}' (seq_id={}) submitted empty token slice in batch {}",
                    step.agent_id, step.seq_id, batch.batch_id
                ));
            }
            let logits = self.0.forward_tokens_last_logits_local(
                step.seq_id,
                step.kv_pos,
                &step.tokens,
            )?;
            outputs.push(logits);
        }
        Ok(outputs)
    }
}

struct ActiveAgentTracker {
    active_agents: AtomicUsize,
    notify: Arc<Notify>,
}

impl ActiveAgentTracker {
    fn new(notify: Arc<Notify>) -> Self {
        Self {
            active_agents: AtomicUsize::new(0),
            notify,
        }
    }

    fn active_agents(&self) -> usize {
        self.active_agents.load(Ordering::Acquire)
    }

    fn increment(&self) -> usize {
        let prev = self.active_agents.fetch_add(1, Ordering::AcqRel);
        self.notify.notify_one();
        prev + 1
    }

    fn decrement(&self) {
        let mut cur = self.active_agents.load(Ordering::Acquire);
        while cur > 0 {
            match self.active_agents.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
        self.notify.notify_one();
    }

    fn set(&self, count: usize) {
        self.active_agents.store(count, Ordering::Release);
        self.notify.notify_one();
    }
}

/// RAII lease tracking one live local agent inside [`SwarmMicroBatcher`].
///
/// Dropping the guard decrements `active_agents` and immediately wakes the coalescing loop so
/// remaining peers flush at the reduced quorum without waiting for `coalesce_window_us`.
pub struct ActiveAgentGuard {
    tracker: Arc<ActiveAgentTracker>,
}

impl Drop for ActiveAgentGuard {
    fn drop(&mut self) {
        self.tracker.decrement();
    }
}

struct PendingEntry {
    step: AgentDecodeStep,
    enqueued_at: Instant,
    reply_tx: oneshot::Sender<Result<StepDecodeOutput, String>>,
}

struct QueueState {
    pending: VecDeque<PendingEntry>,
    next_batch_id: u64,
}

struct BatcherInner<E: BatchDecodeExecutor> {
    config: SwarmBatchConfig,
    executor: Arc<E>,
    tracker: Arc<ActiveAgentTracker>,
    stats: Arc<BatchCoalesceStats>,
    notify: Arc<Notify>,
    closed: AtomicBool,
    queue: Mutex<QueueState>,
}

fn lock_unpoison<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Async concurrent swarm micro-batch coalescing scheduler (`1..=5` local agents).
///
/// - Solo agent (`active_agents <= 1`): flushes immediately with `0 us` coalesce wait.
/// - Active swarm (`2..=max_batch_agents`): coalesces concurrent decode arrivals in lock-step
///   up to `min(active_agents, max_batch_agents)`.
/// - Staggered arrivals: flushes cleanly at `first_arrival + coalesce_window_us` (never extending
///   the deadline on subsequent arrivals), guaranteeing zero starvation.
pub struct SwarmMicroBatcher<E: BatchDecodeExecutor> {
    inner: Arc<BatcherInner<E>>,
    dispatcher: Mutex<Option<JoinHandle<()>>>,
}

impl<E: BatchDecodeExecutor> SwarmMicroBatcher<E> {
    /// Creates a new [`SwarmMicroBatcher`] and spawns its background coalescing task on the
    /// active Tokio runtime.
    pub fn new(config: SwarmBatchConfig, executor: E) -> Self {
        Self::with_shared_executor(config, Arc::new(executor))
    }

    /// Creates a new [`SwarmMicroBatcher`] backed by a shared `Arc<E>`.
    pub fn with_shared_executor(config: SwarmBatchConfig, executor: Arc<E>) -> Self {
        let config = config.normalized();
        let notify = Arc::new(Notify::new());
        let tracker = Arc::new(ActiveAgentTracker::new(Arc::clone(&notify)));
        let inner = Arc::new(BatcherInner {
            config,
            executor,
            tracker,
            stats: Arc::new(BatchCoalesceStats::new()),
            notify,
            closed: AtomicBool::new(false),
            queue: Mutex::new(QueueState {
                pending: VecDeque::new(),
                next_batch_id: 0,
            }),
        });
        let handle = tokio::spawn(run_dispatcher(Arc::clone(&inner)));
        Self {
            inner,
            dispatcher: Mutex::new(Some(handle)),
        }
    }

    /// Returns the active sanitized batching configuration.
    pub fn config(&self) -> &SwarmBatchConfig {
        &self.inner.config
    }

    /// Returns the underlying shared executor.
    pub fn executor(&self) -> &Arc<E> {
        &self.inner.executor
    }

    /// Returns the live atomic coalescing statistics handle.
    pub fn stats(&self) -> &Arc<BatchCoalesceStats> {
        &self.inner.stats
    }

    /// Captures a point-in-time snapshot of coalescing and `U_eff(m)` amortization statistics.
    pub fn stats_snapshot(&self) -> BatchCoalesceStatsSnapshot {
        self.inner.stats.snapshot()
    }

    /// Registers one active local agent, returning an RAII [`ActiveAgentGuard`] that decrements
    /// the count and wakes any waiting peers on drop.
    pub fn register_agent(&self) -> ActiveAgentGuard {
        self.inner.tracker.increment();
        ActiveAgentGuard {
            tracker: Arc::clone(&self.inner.tracker),
        }
    }

    /// Directly overrides `active_agents` (useful when driven by an external slot pool counter).
    pub fn set_active_agents(&self, count: usize) {
        self.inner.tracker.set(count);
    }

    /// Returns the current active agent count.
    pub fn active_agents(&self) -> usize {
        self.inner.tracker.active_agents()
    }

    /// Submits one agent's decode step and asynchronously awaits its coalesced execution result.
    pub async fn submit_step(&self, step: AgentDecodeStep) -> Result<StepDecodeOutput, String> {
        if step.tokens.is_empty() {
            return Err(format!(
                "agent '{}' (seq_id={}) cannot submit empty decode step",
                step.agent_id, step.seq_id
            ));
        }
        if self.inner.closed.load(Ordering::Acquire) {
            return Err("swarm micro-batcher is shut down".to_string());
        }

        let (reply_tx, reply_rx) = oneshot::channel();
        {
            let mut q = lock_unpoison(&self.inner.queue);
            if self.inner.closed.load(Ordering::Acquire) {
                return Err("swarm micro-batcher is shut down".to_string());
            }
            q.pending.push_back(PendingEntry {
                step,
                enqueued_at: Instant::now(),
                reply_tx,
            });
        }
        self.inner.notify.notify_one();

        reply_rx
            .await
            .map_err(|_| "swarm micro-batcher dropped response channel before flush".to_string())?
    }

    /// Gracefully drains any remaining queued steps and awaits background dispatcher exit.
    pub async fn shutdown(&self) {
        self.inner.closed.store(true, Ordering::Release);
        self.inner.notify.notify_one();
        let handle = lock_unpoison(&self.dispatcher).take();
        if let Some(h) = handle {
            let _ = h.await;
        }
    }
}

impl<E: BatchDecodeExecutor> Drop for SwarmMicroBatcher<E> {
    fn drop(&mut self) {
        self.inner.closed.store(true, Ordering::Release);
        self.inner.notify.notify_one();
    }
}

/// Clusters steps that share a qualifying prefix (`shared_prefix_tokens >= min_shared_prefix_tokens`)
/// contiguously in order of first appearance, preserving exact FIFO order within each group and
/// among ungrouped steps.
fn cluster_by_shared_prefix(
    entries: Vec<PendingEntry>,
    min_shared_prefix_tokens: usize,
) -> (Vec<PendingEntry>, usize) {
    if entries.len() <= 1 {
        return (entries, 0);
    }

    // Small linear table avoids HashMap allocations for micro-batches (typically <= 5 agents).
    let mut hash_counts: Vec<(u64, usize)> = Vec::with_capacity(entries.len());
    for entry in &entries {
        if let Some(h) = qualifying_prefix_hash(&entry.step, min_shared_prefix_tokens) {
            if let Some((_, count)) = hash_counts.iter_mut().find(|(k, _)| *k == h) {
                *count += 1;
            } else {
                hash_counts.push((h, 1));
            }
        }
    }

    let shared_hashes: Vec<u64> = hash_counts
        .iter()
        .filter_map(|&(h, count)| (count >= 2).then_some(h))
        .collect();
    if shared_hashes.is_empty() {
        return (entries, 0);
    }

    let shared_prefix_agents: usize = hash_counts
        .iter()
        .filter(|&&(_, count)| count >= 2)
        .map(|&(_, count)| count)
        .sum();

    let mut grouped = Vec::with_capacity(entries.len());
    let mut buckets: Vec<Vec<PendingEntry>> = shared_hashes.iter().map(|_| Vec::new()).collect();
    let mut ungrouped = Vec::new();

    for entry in entries {
        if let Some(h) = qualifying_prefix_hash(&entry.step, min_shared_prefix_tokens) {
            if let Some(idx) = shared_hashes.iter().position(|&sh| sh == h) {
                buckets[idx].push(entry);
                continue;
            }
        }
        ungrouped.push(entry);
    }

    for bucket in buckets {
        grouped.extend(bucket);
    }
    grouped.extend(ungrouped);

    (grouped, shared_prefix_agents)
}

#[inline]
fn qualifying_prefix_hash(step: &AgentDecodeStep, min_shared_prefix_tokens: usize) -> Option<u64> {
    if step.shared_prefix_tokens >= min_shared_prefix_tokens {
        step.shared_prefix_hash
    } else {
        None
    }
}

enum DispatchAction {
    IdleWait,
    WaitUntil(Instant),
    Flush {
        entries: Vec<PendingEntry>,
        reason: FlushReason,
        batch_id: u64,
        wait_us: u64,
    },
    Exit,
}

async fn run_dispatcher<E: BatchDecodeExecutor>(inner: Arc<BatcherInner<E>>) {
    loop {
        // Register waiter BEFORE inspecting queue state to guarantee zero missed wakeups.
        let notified = inner.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        let action = {
            let mut q = lock_unpoison(&inner.queue);
            q.pending.retain(|e| !e.reply_tx.is_closed());

            let closed = inner.closed.load(Ordering::Acquire);
            if q.pending.is_empty() {
                if closed {
                    DispatchAction::Exit
                } else {
                    DispatchAction::IdleWait
                }
            } else {
                let active = inner.tracker.active_agents();
                let max_m = inner.config.max_batch_agents;
                let target_m = active.clamp(1, max_m);
                let now = Instant::now();
                let first_at = q.pending.front().expect("checked non-empty").enqueued_at;
                let deadline = first_at + Duration::from_micros(inner.config.coalesce_window_us);

                let flush_reason = if q.pending.len() >= max_m {
                    Some(FlushReason::FullBatch)
                } else if active <= 1 && q.pending.len() == 1 {
                    Some(FlushReason::SoloImmediate)
                } else if q.pending.len() >= target_m {
                    Some(FlushReason::ActiveQuorum)
                } else if closed {
                    Some(FlushReason::ShutdownDrain)
                } else if inner.config.coalesce_window_us == 0 || now >= deadline {
                    Some(FlushReason::WindowTimeout)
                } else {
                    None
                };

                if let Some(reason) = flush_reason {
                    let take_n = q.pending.len().min(max_m);
                    let mut entries = Vec::with_capacity(take_n);
                    for _ in 0..take_n {
                        if let Some(entry) = q.pending.pop_front() {
                            entries.push(entry);
                        }
                    }
                    q.next_batch_id += 1;
                    let batch_id = q.next_batch_id;
                    let wait_us = if reason == FlushReason::SoloImmediate {
                        0
                    } else {
                        now.saturating_duration_since(first_at).as_micros() as u64
                    };
                    DispatchAction::Flush {
                        entries,
                        reason,
                        batch_id,
                        wait_us,
                    }
                } else {
                    DispatchAction::WaitUntil(deadline)
                }
            }
        };

        match action {
            DispatchAction::Exit => break,
            DispatchAction::IdleWait => {
                notified.await;
            }
            DispatchAction::WaitUntil(deadline) => {
                tokio::select! {
                    biased;
                    _ = notified => {}
                    _ = tokio::time::sleep_until(deadline) => {}
                }
            }
            DispatchAction::Flush {
                entries,
                reason,
                batch_id,
                wait_us,
            } => {
                execute_and_dispatch(&inner, entries, reason, batch_id, wait_us).await;
            }
        }
    }
}

async fn execute_and_dispatch<E: BatchDecodeExecutor>(
    inner: &Arc<BatcherInner<E>>,
    entries: Vec<PendingEntry>,
    reason: FlushReason,
    batch_id: u64,
    wait_us: u64,
) {
    let (grouped, shared_prefix_agents) =
        cluster_by_shared_prefix(entries, inner.config.min_shared_prefix_tokens);
    let batch_size = grouped.len();
    if batch_size == 0 {
        return;
    }

    let amortization = estimate_batch_u_eff_savings(
        batch_size,
        inner.config.expert_count,
        inner.config.expert_used_count,
        inner.config.locality_eta,
    );

    let mut steps = Vec::with_capacity(batch_size);
    let mut replies = Vec::with_capacity(batch_size);
    for entry in grouped {
        steps.push(entry.step);
        replies.push(entry.reply_tx);
    }

    let batch = CoalescedDecodeBatch {
        batch_id,
        steps,
        flush_reason: reason,
        wait_us,
        shared_prefix_agents,
        amortization,
    };
    let has_shared_prefix = batch.has_shared_prefix_reuse();

    let executor = Arc::clone(&inner.executor);
    let batch_for_worker = batch.clone();
    let exec_result = tokio::task::spawn_blocking(move || executor.execute_batch(&batch_for_worker))
        .await
        .map_err(|e| format!("swarm micro-batch worker join error: {e}"))
        .and_then(|res| res);

    match exec_result {
        Ok(outputs) if outputs.len() == batch_size => {
            inner.stats.record_batch(
                batch_size,
                wait_us,
                reason,
                has_shared_prefix,
                &amortization,
                true,
            );
            for ((step, logits), reply_tx) in batch
                .steps
                .into_iter()
                .zip(outputs)
                .zip(replies)
            {
                let _ = reply_tx.send(Ok(StepDecodeOutput {
                    agent_id: step.agent_id,
                    seq_id: step.seq_id,
                    logits,
                    batch_id,
                    batch_size,
                    wait_us,
                    flush_reason: reason,
                    amortization,
                }));
            }
        }
        Ok(outputs) => {
            let err = format!(
                "batch {} executor returned {} logit vectors for {} steps",
                batch_id,
                outputs.len(),
                batch_size
            );
            inner.stats.record_batch(
                batch_size,
                wait_us,
                reason,
                has_shared_prefix,
                &amortization,
                false,
            );
            for reply_tx in replies {
                let _ = reply_tx.send(Err(err.clone()));
            }
        }
        Err(err) => {
            inner.stats.record_batch(
                batch_size,
                wait_us,
                reason,
                has_shared_prefix,
                &amortization,
                false,
            );
            for reply_tx in replies {
                let _ = reply_tx.send(Err(err.clone()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oflo_engine::{
        arch::{ModelArchKind, ModelHyperParams},
        compile_execution_plan, HardwareBudgetSpec, LoadPhase, ReferenceCpuBackend, StartupProgress,
    };
    use tokio::sync::Barrier;

    /// Recording test executor that captures every coalesced batch and returns deterministic
    /// per-step logits tagged with `(seq_id, token0, batch_size)`.
    #[derive(Default)]
    struct RecordingExecutor {
        batches: Mutex<Vec<CoalescedDecodeBatch>>,
        fail_message: Mutex<Option<String>>,
    }

    impl RecordingExecutor {
        fn recorded_batches(&self) -> Vec<CoalescedDecodeBatch> {
            lock_unpoison(&self.batches).clone()
        }

        fn set_failure(&self, msg: Option<String>) {
            *lock_unpoison(&self.fail_message) = msg;
        }
    }

    impl BatchDecodeExecutor for RecordingExecutor {
        fn execute_batch(&self, batch: &CoalescedDecodeBatch) -> Result<Vec<Vec<f32>>, String> {
            lock_unpoison(&self.batches).push(batch.clone());
            if let Some(err) = lock_unpoison(&self.fail_message).clone() {
                return Err(err);
            }
            Ok(batch
                .steps
                .iter()
                .map(|s| vec![s.seq_id as f32, s.tokens[0] as f32, batch.len() as f32])
                .collect())
        }
    }

    fn synthetic_oflo_engine() -> Arc<OfloEngine> {
        let hyper = ModelHyperParams {
            arch: ModelArchKind::Qwen4Exp,
            raw_arch_name: "qwen4exp".to_string(),
            model_name: "qwen4-swarm-test".to_string(),
            vocab_size: 32,
            block_count: 2,
            backbone_blocks: 2,
            nextn_predict_layers: 0,
            context_length: 256,
            embedding_length: 32,
            head_count: 4,
            head_count_kv: 2,
            key_length: 8,
            value_length: 8,
            feed_forward_length: 64,
            expert_count: 4,
            expert_used_count: 2,
            expert_ffn_length: 32,
            shared_ffn_length: 32,
            rope_dim: 8,
            rope_freq_base: 10_000.0,
            rope_sections: [2, 2, 2, 2],
            rms_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 8,
            ssm_group_count: 2,
            ssm_time_step_rank: 2,
            ssm_inner_size: 16,
            recurrent_layers: vec![true, false],
            full_attention_interval: 2,
            indexer_head_count: 0,
            indexer_key_length: 0,
            indexer_top_k: 0,
            compress_ratios: Vec::new(),
            kv_lora_rank: 0,
            q_lora_rank: 0,
            leading_dense_blocks: 0,
            hyper_connection: None,
            ple: None,
            engram: None,
        };
        let budget = HardwareBudgetSpec::default();
        let plan = compile_execution_plan(hyper, &budget, &[]);
        let backend = Arc::new(ReferenceCpuBackend::from_plan(&plan));
        let vocab: Vec<String> = (0..32).map(|i| format!("tok{i}")).collect();
        let startup = Arc::new(StartupProgress::new());
        startup.set(LoadPhase::Ready);
        Arc::new(OfloEngine::with_backend(
            plan, backend, vocab, 0, 1, startup,
        ))
    }

    #[test]
    fn exact_u_eff_5_math_for_qwen4_and_deepseek() {
        // 1. Qwen4: E = 256, e_act = 8, m = 5, eta_loc = 0.55
        // U_unif(5) = 256 * (1 - (31/32)^5) = 4_925_281 / 131_072 = 37.57691192626953
        // U_eff(5)  = 8 + (U_unif(5) - 8) * 0.45 = 21.30961036682129
        let qwen4 = estimate_batch_u_eff_savings(5, 256, 8, DEFAULT_LOCALITY_ETA);
        let expected_qwen4_unif = 256.0 * (1.0 - (1.0_f64 - 8.0 / 256.0).powi(5));
        let expected_qwen4_eff = 8.0 + (expected_qwen4_unif - 8.0) * (1.0 - 0.55);

        assert_eq!(qwen4.batch_m, 5);
        assert_eq!(qwen4.expert_count, 256);
        assert_eq!(qwen4.expert_used_count, 8);
        assert!((qwen4.u_uniform - expected_qwen4_unif).abs() < 1e-12);
        assert!((qwen4.u_eff - expected_qwen4_eff).abs() < 1e-12);
        assert!((qwen4.u_eff - u_eff(256, 8, 5, 0.55)).abs() < 1e-12);
        assert!((qwen4.u_eff - 21.309_610_366_821_29).abs() < 1e-9);
        assert!((qwen4.naive_expert_loads - 40.0).abs() < 1e-12);
        assert!((qwen4.u_eff_ratio - (expected_qwen4_eff / 8.0)).abs() < 1e-12);
        assert!((qwen4.experts_per_agent - (expected_qwen4_eff / 5.0)).abs() < 1e-12);
        assert!(
            (qwen4.expert_bandwidth_savings_fraction - (1.0 - expected_qwen4_eff / 40.0)).abs()
                < 1e-12
        );
        assert!((qwen4.throughput_speedup_factor - (40.0 / expected_qwen4_eff)).abs() < 1e-12);
        assert!(qwen4.throughput_speedup_factor > 1.87 && qwen4.throughput_speedup_factor < 1.88);

        // 2. DeepSeek: E = 384, e_act = 6, m = 5, eta_loc = 0.55
        // U_unif(5) = 384 * (1 - (63/64)^5) = 243_915_843 / 8_388_608 = 29.0770343542099
        // U_eff(5)  = 6 + (U_unif(5) - 6) * 0.45 = 16.384665459394455
        let deepseek = estimate_batch_u_eff_savings(5, 384, 6, DEFAULT_LOCALITY_ETA);
        let expected_ds_unif = 384.0 * (1.0 - (1.0_f64 - 6.0 / 384.0).powi(5));
        let expected_ds_eff = 6.0 + (expected_ds_unif - 6.0) * (1.0 - 0.55);

        assert_eq!(deepseek.batch_m, 5);
        assert_eq!(deepseek.expert_count, 384);
        assert_eq!(deepseek.expert_used_count, 6);
        assert!((deepseek.u_uniform - expected_ds_unif).abs() < 1e-12);
        assert!((deepseek.u_eff - expected_ds_eff).abs() < 1e-12);
        assert!((deepseek.u_eff - u_eff(384, 6, 5, 0.55)).abs() < 1e-12);
        assert!((deepseek.u_eff - 16.384_665_459_394_455).abs() < 1e-9);
        assert!((deepseek.naive_expert_loads - 30.0).abs() < 1e-12);
        assert!((deepseek.u_eff_ratio - (expected_ds_eff / 6.0)).abs() < 1e-12);
        assert!(
            (deepseek.expert_bandwidth_savings_fraction - (1.0 - expected_ds_eff / 30.0)).abs()
                < 1e-12
        );
        assert!((deepseek.throughput_speedup_factor - (30.0 / expected_ds_eff)).abs() < 1e-12);
        assert!(
            deepseek.throughput_speedup_factor > 1.83 && deepseek.throughput_speedup_factor < 1.84
        );

        // 3. Solo (m = 1) has zero amortization overhead / 1.0x speedup
        let solo = estimate_batch_u_eff_savings(1, 256, 8, DEFAULT_LOCALITY_ETA);
        assert!((solo.u_eff - 8.0).abs() < 1e-12);
        assert!((solo.expert_bandwidth_savings_fraction - 0.0).abs() < 1e-12);
        assert!((solo.throughput_speedup_factor - 1.0).abs() < 1e-12);

        // 4. Dense model (E = 1, e_act = 0) shares weights 100% across batch_m = 5
        let dense = estimate_batch_u_eff_savings(5, 1, 0, DEFAULT_LOCALITY_ETA);
        assert!((dense.u_eff - 1.0).abs() < 1e-12);
        assert!((dense.throughput_speedup_factor - 5.0).abs() < 1e-12);
        assert!((dense.expert_bandwidth_savings_fraction - 0.8).abs() < 1e-12);
    }

    #[tokio::test]
    async fn solo_agent_flushes_immediately_with_zero_us_wait() {
        // Use an intentionally huge coalesce window (5 seconds) to prove solo bypasses the timer.
        let cfg = SwarmBatchConfig {
            coalesce_window_us: 5_000_000,
            ..SwarmBatchConfig::qwen4_default()
        };
        let exec = Arc::new(RecordingExecutor::default());
        let batcher = SwarmMicroBatcher::with_shared_executor(cfg, Arc::clone(&exec));

        let _solo_guard = batcher.register_agent();
        assert_eq!(batcher.active_agents(), 1);

        let started = std::time::Instant::now();
        let out = batcher
            .submit_step(AgentDecodeStep::single_token("solo-agent", 7, 12, 42))
            .await
            .expect("solo step should succeed");
        let elapsed = started.elapsed();

        assert_eq!(out.flush_reason, FlushReason::SoloImmediate);
        assert_eq!(out.wait_us, 0);
        assert_eq!(out.batch_size, 1);
        assert_eq!(out.logits, vec![7.0, 42.0, 1.0]);
        assert!(
            elapsed < Duration::from_millis(500),
            "solo flush must not wait for 5s coalesce window, took {elapsed:?}"
        );

        let snap = batcher.stats_snapshot();
        assert_eq!(snap.total_batches, 1);
        assert_eq!(snap.total_steps, 1);
        assert_eq!(snap.solo_immediate_flushes, 1);
        assert_eq!(snap.total_wait_us, 0);
        assert_eq!(snap.max_wait_us, 0);

        batcher.shutdown().await;
    }

    #[tokio::test]
    async fn five_concurrent_agents_coalesce_into_single_u_eff_batch() {
        let cfg = SwarmBatchConfig {
            coalesce_window_us: 200_000, // large window so only quorum triggers flush
            ..SwarmBatchConfig::qwen4_default()
        };
        let exec = Arc::new(RecordingExecutor::default());
        let batcher = Arc::new(SwarmMicroBatcher::with_shared_executor(
            cfg,
            Arc::clone(&exec),
        ));

        let guards: Vec<ActiveAgentGuard> = (0..5).map(|_| batcher.register_agent()).collect();
        assert_eq!(batcher.active_agents(), 5);

        let barrier = Arc::new(Barrier::new(5));
        let mut handles = Vec::with_capacity(5);
        for idx in 0..5u32 {
            let b = Arc::clone(&batcher);
            let bar = Arc::clone(&barrier);
            handles.push(tokio::spawn(async move {
                bar.wait().await;
                let step = AgentDecodeStep::single_token(
                    format!("agent-{idx}"),
                    idx + 1,
                    100 + idx as usize,
                    1000 + idx,
                )
                .with_shared_prefix(0xDEAD_BEEF, 128);
                b.submit_step(step).await
            }));
        }

        let mut outputs = Vec::with_capacity(5);
        for h in handles {
            outputs.push(h.await.expect("task join").expect("step ok"));
        }
        drop(guards);
        assert_eq!(batcher.active_agents(), 0);

        // All 5 agents must have been coalesced into ONE single batch!
        let batches = exec.recorded_batches();
        assert_eq!(batches.len(), 1, "expected 1 coalesced batch for 5 agents");
        assert_eq!(batches[0].len(), 5);
        assert_eq!(batches[0].flush_reason, FlushReason::FullBatch);
        assert_eq!(batches[0].shared_prefix_agents, 5);
        assert!((batches[0].amortization.u_eff - u_eff(256, 8, 5, 0.55)).abs() < 1e-12);

        let batch_id = outputs[0].batch_id;
        for (idx, out) in outputs.iter().enumerate() {
            assert_eq!(out.batch_id, batch_id);
            assert_eq!(out.batch_size, 5);
            assert_eq!(out.flush_reason, FlushReason::FullBatch);
            assert_eq!(out.agent_id, format!("agent-{idx}"));
            assert_eq!(out.seq_id, idx as u32 + 1);
            assert_eq!(out.logits, vec![(idx + 1) as f32, (1000 + idx) as f32, 5.0]);
        }

        let snap = batcher.stats_snapshot();
        assert_eq!(snap.total_batches, 1);
        assert_eq!(snap.total_steps, 5);
        assert_eq!(snap.full_batch_flushes, 1);
        assert_eq!(snap.shared_prefix_batches, 1);
        assert_eq!(snap.max_batch_size_seen, 5);
        assert!((snap.mean_batch_size - 5.0).abs() < 1e-12);
        assert!(snap.cumulative_bandwidth_savings_fraction > 0.46);
        assert!(snap.cumulative_speedup_factor > 1.87);

        batcher.shutdown().await;
    }

    #[tokio::test]
    async fn staggered_arrivals_flush_at_coalesce_window_without_starvation() {
        // 1. Verify exact default 600 us window flushes partial arrivals cleanly with zero starvation.
        let default_cfg = SwarmBatchConfig::deepseek_default();
        assert_eq!(default_cfg.coalesce_window_us, 600);
        let default_exec = Arc::new(RecordingExecutor::default());
        let default_batcher = Arc::new(SwarmMicroBatcher::with_shared_executor(
            default_cfg,
            Arc::clone(&default_exec),
        ));
        let _default_guards: Vec<ActiveAgentGuard> =
            (0..5).map(|_| default_batcher.register_agent()).collect();

        let started_600 = std::time::Instant::now();
        let db0 = Arc::clone(&default_batcher);
        let db1 = Arc::clone(&default_batcher);
        let (r0, r1) = tokio::join!(
            db0.submit_step(AgentDecodeStep::single_token("d0", 1, 0, 10)),
            db1.submit_step(AgentDecodeStep::single_token("d1", 2, 0, 20)),
        );
        let o_d0 = r0.expect("d0 ok");
        let o_d1 = r1.expect("d1 ok");
        assert!(
            started_600.elapsed() < Duration::from_millis(250),
            "600us partial batch must flush promptly without starvation"
        );
        assert_eq!(o_d0.flush_reason, FlushReason::WindowTimeout);
        assert_eq!(o_d1.flush_reason, FlushReason::WindowTimeout);
        assert!(o_d0.wait_us >= 600, "expected wait_us >= 600, got {}", o_d0.wait_us);
        default_batcher.shutdown().await;

        // 2. Verify staggered arrivals coalesce within window without extending the first arrival's
        //    deadline, and later arrivals flush cleanly in a subsequent batch (zero starvation).
        let cfg = SwarmBatchConfig {
            coalesce_window_us: 35_000, // 35 ms window clear of OS timer granularity
            ..SwarmBatchConfig::deepseek_default()
        };
        let exec = Arc::new(RecordingExecutor::default());
        let batcher = Arc::new(SwarmMicroBatcher::with_shared_executor(
            cfg,
            Arc::clone(&exec),
        ));
        let _guards: Vec<ActiveAgentGuard> = (0..5).map(|_| batcher.register_agent()).collect();

        let b0 = Arc::clone(&batcher);
        let h0 = tokio::spawn(async move {
            b0.submit_step(AgentDecodeStep::single_token("a0", 1, 0, 10))
                .await
        });

        // Staggered Agent 1 arrives 5 ms later (inside the 35 ms window; must not reset deadline).
        tokio::time::sleep(Duration::from_millis(5)).await;
        let b1 = Arc::clone(&batcher);
        let h1 = tokio::spawn(async move {
            b1.submit_step(AgentDecodeStep::single_token("a1", 2, 0, 20))
                .await
        });

        let o0 = h0.await.expect("join 0").expect("ok 0");
        let o1 = h1.await.expect("join 1").expect("ok 1");

        assert_eq!(o0.batch_id, o1.batch_id);
        assert_eq!(o0.batch_size, 2);
        assert_eq!(o0.flush_reason, FlushReason::WindowTimeout);
        assert!(
            o0.wait_us >= 35_000,
            "expected timeout flush >= 35_000 us, got {} us",
            o0.wait_us
        );

        // Latecomers (Agents 2 & 3) arrive after batch 1 flushed and complete cleanly in batch 2.
        let b2 = Arc::clone(&batcher);
        let b3 = Arc::clone(&batcher);
        let (r2, r3) = tokio::join!(
            b2.submit_step(AgentDecodeStep::single_token("a2", 3, 0, 30)),
            b3.submit_step(AgentDecodeStep::single_token("a3", 4, 0, 40)),
        );
        let o2 = r2.expect("ok 2");
        let o3 = r3.expect("ok 3");
        assert_eq!(o2.batch_id, o3.batch_id);
        assert_ne!(o2.batch_id, o0.batch_id);
        assert_eq!(o2.batch_size, 2);
        assert_eq!(o2.flush_reason, FlushReason::WindowTimeout);

        let snap = batcher.stats_snapshot();
        assert_eq!(snap.total_batches, 2);
        assert_eq!(snap.total_steps, 4);
        assert_eq!(snap.timeout_flushes, 2);

        batcher.shutdown().await;
    }

    #[tokio::test]
    async fn active_quorum_drop_wakes_waiting_peers_immediately() {
        let cfg = SwarmBatchConfig {
            coalesce_window_us: 5_000_000, // 5s window proves guard drop wakes immediately
            ..SwarmBatchConfig::qwen4_default()
        };
        let exec = Arc::new(RecordingExecutor::default());
        let batcher = Arc::new(SwarmMicroBatcher::with_shared_executor(
            cfg,
            Arc::clone(&exec),
        ));

        let _g1 = batcher.register_agent();
        let _g2 = batcher.register_agent();
        let g3 = batcher.register_agent();
        assert_eq!(batcher.active_agents(), 3);

        let b1 = Arc::clone(&batcher);
        let b2 = Arc::clone(&batcher);
        let h1 = tokio::spawn(async move {
            b1.submit_step(AgentDecodeStep::single_token("a1", 1, 0, 11))
                .await
        });
        let h2 = tokio::spawn(async move {
            b2.submit_step(AgentDecodeStep::single_token("a2", 2, 0, 22))
                .await
        });

        // Give both tasks a moment to enqueue while 3rd agent is still registered.
        tokio::time::sleep(Duration::from_millis(5)).await;
        assert_eq!(exec.recorded_batches().len(), 0);

        // Agent 3 disconnects -> active_agents drops from 3 to 2 -> immediate ActiveQuorum flush!
        let dropped_at = std::time::Instant::now();
        drop(g3);

        let o1 = h1.await.expect("join 1").expect("ok 1");
        let o2 = h2.await.expect("join 2").expect("ok 2");
        assert!(dropped_at.elapsed() < Duration::from_millis(500));
        assert_eq!(o1.batch_id, o2.batch_id);
        assert_eq!(o1.batch_size, 2);
        assert_eq!(o1.flush_reason, FlushReason::ActiveQuorum);

        let snap = batcher.stats_snapshot();
        assert_eq!(snap.active_quorum_flushes, 1);

        batcher.shutdown().await;
    }

    #[tokio::test]
    async fn shared_prefix_clustering_respects_min_shared_prefix_tokens() {
        let cfg = SwarmBatchConfig {
            max_batch_agents: 4,
            coalesce_window_us: 200_000,
            min_shared_prefix_tokens: 64,
            ..SwarmBatchConfig::qwen4_default()
        };
        let exec = Arc::new(RecordingExecutor::default());
        let batcher = Arc::new(SwarmMicroBatcher::with_shared_executor(
            cfg,
            Arc::clone(&exec),
        ));
        let _guards: Vec<ActiveAgentGuard> = (0..4).map(|_| batcher.register_agent()).collect();

        // Interleave two agents sharing prefix 0xAA (>= 64 tokens), one below threshold (32 tokens),
        // and one distinct prefix 0xBB.
        let steps = vec![
            AgentDecodeStep::single_token("short-prefix", 1, 0, 1).with_shared_prefix(0xAA, 32),
            AgentDecodeStep::single_token("shared-a1", 2, 0, 2).with_shared_prefix(0xAA, 128),
            AgentDecodeStep::single_token("unique-b", 3, 0, 3).with_shared_prefix(0xBB, 128),
            AgentDecodeStep::single_token("shared-a2", 4, 0, 4).with_shared_prefix(0xAA, 96),
        ];

        let mut handles = Vec::new();
        for step in steps {
            let b = Arc::clone(&batcher);
            handles.push(tokio::spawn(async move { b.submit_step(step).await }));
        }

        let mut results = Vec::new();
        for h in handles {
            results.push(h.await.expect("join").expect("ok"));
        }

        // Verify each caller still got its own exact logits despite internal prefix clustering.
        assert_eq!(results[0].agent_id, "short-prefix");
        assert_eq!(results[0].logits, vec![1.0, 1.0, 4.0]);
        assert_eq!(results[1].agent_id, "shared-a1");
        assert_eq!(results[1].logits, vec![2.0, 2.0, 4.0]);
        assert_eq!(results[2].agent_id, "unique-b");
        assert_eq!(results[2].logits, vec![3.0, 3.0, 4.0]);
        assert_eq!(results[3].agent_id, "shared-a2");
        assert_eq!(results[3].logits, vec![4.0, 4.0, 4.0]);

        let batches = exec.recorded_batches();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].shared_prefix_agents, 2);
        // The two qualifying 0xAA steps must be clustered contiguously at the front of the batch.
        let order: Vec<&str> = batches[0]
            .steps
            .iter()
            .map(|s| s.agent_id.as_str())
            .collect();
        assert_eq!(
            order,
            vec!["shared-a1", "shared-a2", "short-prefix", "unique-b"]
        );

        batcher.shutdown().await;
    }

    #[tokio::test]
    async fn oflo_engine_batch_executor_runs_five_concurrent_agents_end_to_end() {
        let engine = synthetic_oflo_engine();
        let cfg = SwarmBatchConfig::from_engine(&engine);
        let executor = OfloEngineBatchExecutor(Arc::clone(&engine));
        let batcher = Arc::new(SwarmMicroBatcher::new(cfg, executor));

        let _guards: Vec<ActiveAgentGuard> = (0..5).map(|_| batcher.register_agent()).collect();
        let barrier = Arc::new(Barrier::new(5));

        let mut handles = Vec::with_capacity(5);
        for idx in 0..5u32 {
            let b = Arc::clone(&batcher);
            let bar = Arc::clone(&barrier);
            handles.push(tokio::spawn(async move {
                bar.wait().await;
                b.submit_step(AgentDecodeStep::single_token(
                    format!("oflo-agent-{idx}"),
                    idx + 1,
                    0,
                    2 + idx,
                ))
                .await
            }));
        }

        let mut outputs = Vec::with_capacity(5);
        for h in handles {
            outputs.push(h.await.expect("join").expect("oflo batch step ok"));
        }

        let batch_id = outputs[0].batch_id;
        for out in &outputs {
            assert_eq!(out.batch_id, batch_id);
            assert_eq!(out.batch_size, 5);
            assert_eq!(out.flush_reason, FlushReason::FullBatch);
            assert_eq!(out.logits.len(), engine.plan.hyper.vocab_size);
            assert!(out.logits.iter().all(|v| v.is_finite()));
        }

        let snap = batcher.stats_snapshot();
        assert_eq!(snap.total_batches, 1);
        assert_eq!(snap.total_steps, 5);
        assert_eq!(snap.failed_batches, 0);

        batcher.shutdown().await;
    }

    #[tokio::test]
    async fn executor_error_propagates_cleanly_and_increments_failed_batches() {
        let exec = Arc::new(RecordingExecutor::default());
        exec.set_failure(Some("synthetic gpu error".to_string()));
        let batcher = SwarmMicroBatcher::with_shared_executor(
            SwarmBatchConfig::qwen4_default(),
            Arc::clone(&exec),
        );
        let _g = batcher.register_agent();

        let err = batcher
            .submit_step(AgentDecodeStep::single_token("a0", 1, 0, 5))
            .await
            .expect_err("expected error propagation");
        assert!(err.contains("synthetic gpu error"));

        let snap = batcher.stats_snapshot();
        assert_eq!(snap.total_batches, 1);
        assert_eq!(snap.failed_batches, 1);

        batcher.shutdown().await;
    }
}
