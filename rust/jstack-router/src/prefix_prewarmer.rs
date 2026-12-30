//! Idle-time Graphify prefix pre-warming with instant (`< 1 ms`) foreground preemption.
//!
//! When `jstack-router` has no active foreground inference requests for `idle_delay_ms`,
//! [`GraphifyPrefixPrewarmer`] reads the active workspace's `graphify-out/cues.gidx`
//! (read-only, strictly byte-bounded) plus an optional system prompt template, computes a
//! deterministic SHA-256 `prefix_hash` to deduplicate unchanged workspaces, and streams
//! chunked pre-prefill (`chunk_tokens` per slice) into a dedicated background sequence slot
//! (`seq_id >= 10_000`, disjoint from foreground slots `1..=900`).
//!
//! Calling [`ForegroundActivityGuard::enter_foreground`] sets the atomic preempt flag and
//! increments the active foreground counter immediately, aborting background pre-warming
//! between chunks in `< 1 ms` and releasing the background sequence slot so GPU/CPU
//! throughput yields 100% to real user/agent requests.

use oflo_core::graph_cues::{CueTier, GraphCueReader, GCUE_MAGIC};
use oflo_engine::OfloEngine;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Notify;

/// Reserved background sequence ID range, strictly disjoint from foreground `1..=900`.
pub const PREWARM_SEQ_ID_BASE: u32 = 10_000;
const PREWARM_SEQ_ID_SPAN: u32 = 1_000;

/// Maximum bytes read from `graphify-out/cues.gidx` when hashing/inspecting on disk.
pub const DEFAULT_MAX_GIDX_READ_BYTES: usize = 2 * 1024 * 1024;

/// Maximum rendered cue text bytes included in a pre-warmed prefix.
pub const DEFAULT_MAX_RENDERED_CUE_BYTES: usize = 32 * 1024;

/// Maximum top-centrality hub cards extracted from a binary GCUE v1 index.
const DEFAULT_MAX_HUB_RECORDS: usize = 24;

fn default_idle_delay_ms() -> u64 {
    1500
}

fn default_chunk_tokens() -> usize {
    128
}

fn default_max_prefix_tokens() -> usize {
    4096
}

fn default_max_cached_prefixes() -> usize {
    8
}

fn default_enabled() -> bool {
    true
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Configuration for idle-time Graphify prefix pre-warming.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrewarmConfig {
    /// Minimum continuous foreground idle time before starting a background pre-warm.
    #[serde(default = "default_idle_delay_ms")]
    pub idle_delay_ms: u64,
    /// Number of tokens prefilled per background slice between preemption checks.
    #[serde(default = "default_chunk_tokens")]
    pub chunk_tokens: usize,
    /// Maximum tokens pre-warmed for a single workspace prefix.
    #[serde(default = "default_max_prefix_tokens")]
    pub max_prefix_tokens: usize,
    /// Maximum warmed prefixes retained in the deduplication/LRU map.
    #[serde(default = "default_max_cached_prefixes")]
    pub max_cached_prefixes: usize,
    /// Master enable flag.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

impl Default for PrewarmConfig {
    fn default() -> Self {
        Self {
            idle_delay_ms: default_idle_delay_ms(),
            chunk_tokens: default_chunk_tokens(),
            max_prefix_tokens: default_max_prefix_tokens(),
            max_cached_prefixes: default_max_cached_prefixes(),
            enabled: default_enabled(),
        }
    }
}

/// Serializable snapshot of prefix pre-warming telemetry for `/router/status`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrewarmStatsSnapshot {
    pub prefixes_warmed: u64,
    pub tokens_prewarmed: u64,
    pub preemptions: u64,
    pub dedup_skips: u64,
    pub last_warm_ms: u64,
}

#[derive(Debug, Default)]
struct AtomicPrewarmStats {
    prefixes_warmed: AtomicU64,
    tokens_prewarmed: AtomicU64,
    preemptions: AtomicU64,
    dedup_skips: AtomicU64,
    last_warm_ms: AtomicU64,
}

impl AtomicPrewarmStats {
    fn snapshot(&self) -> PrewarmStatsSnapshot {
        PrewarmStatsSnapshot {
            prefixes_warmed: self.prefixes_warmed.load(Ordering::Relaxed),
            tokens_prewarmed: self.tokens_prewarmed.load(Ordering::Relaxed),
            preemptions: self.preemptions.load(Ordering::Relaxed),
            dedup_skips: self.dedup_skips.load(Ordering::Relaxed),
            last_warm_ms: self.last_warm_ms.load(Ordering::Relaxed),
        }
    }
}

/// Metadata for a committed warmed prefix entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WarmedPrefixEntry {
    pub prefix_hash: String,
    pub workspace_root: String,
    pub seq_id: u32,
    pub token_count: usize,
    pub warmed_epoch_ms: u64,
    pub last_accessed_epoch_ms: u64,
}

/// Result of a single background pre-warming attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrewarmOutcome {
    /// Pre-warming is disabled via [`PrewarmConfig::enabled`].
    Disabled,
    /// Workspace `graphify-out/cues.gidx` was missing, unreadable as cues, or empty.
    MissingCues,
    /// Another pre-warm pass is already in flight on this prewarmer instance.
    AlreadyRunning,
    /// Content hash matched an already-warmed prefix; zero prefill performed.
    DedupSkipped {
        prefix_hash: String,
        seq_id: u32,
        token_count: usize,
    },
    /// Foreground request entered mid-prefill; background slot cleanly aborted.
    Preempted {
        prefix_hash: String,
        completed_tokens: usize,
        total_tokens: usize,
    },
    /// Prefix chunks were fully prefilled and committed to the radix cache.
    Warmed {
        prefix_hash: String,
        seq_id: u32,
        token_count: usize,
        elapsed_ms: u64,
    },
}

struct ForegroundActivityInner {
    active_requests: AtomicUsize,
    preempt_flag: AtomicBool,
    idle_notify: Notify,
    preempt_notify: Notify,
    last_activity_epoch_ms: AtomicU64,
}

/// Coordinates lock-free foreground activity tracking and instant (`< 1 ms`) preemption
/// of background idle pre-warming.
#[derive(Clone)]
pub struct ForegroundActivityGuard {
    inner: Arc<ForegroundActivityInner>,
}

impl Default for ForegroundActivityGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl ForegroundActivityGuard {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(ForegroundActivityInner {
                active_requests: AtomicUsize::new(0),
                preempt_flag: AtomicBool::new(false),
                idle_notify: Notify::new(),
                preempt_notify: Notify::new(),
                last_activity_epoch_ms: AtomicU64::new(now_epoch_ms()),
            }),
        }
    }

    /// Marks a foreground inference request active, immediately raising the preempt flag
    /// and waking any background idle waiters. Dropping the returned [`ForegroundPermit`]
    /// decrements the active counter and restores idle eligibility when it reaches zero.
    pub fn enter_foreground(&self) -> ForegroundPermit {
        self.inner.active_requests.fetch_add(1, Ordering::SeqCst);
        self.inner.preempt_flag.store(true, Ordering::SeqCst);
        self.inner
            .last_activity_epoch_ms
            .store(now_epoch_ms(), Ordering::Relaxed);
        self.inner.preempt_notify.notify_waiters();
        ForegroundPermit {
            inner: Arc::clone(&self.inner),
            released: false,
        }
    }

    /// Returns `true` if any foreground request is active or preemption has been signaled.
    #[inline]
    pub fn is_preempted(&self) -> bool {
        self.inner.preempt_flag.load(Ordering::Acquire)
            || self.inner.active_requests.load(Ordering::Acquire) > 0
    }

    /// Returns `true` when zero foreground requests are active and preemption is clear.
    #[inline]
    pub fn is_idle(&self) -> bool {
        !self.is_preempted()
    }

    /// Returns the number of currently active foreground requests.
    #[inline]
    pub fn active_foreground_requests(&self) -> usize {
        self.inner.active_requests.load(Ordering::Acquire)
    }

    /// Returns the last foreground entry/exit timestamp in epoch milliseconds.
    #[inline]
    pub fn last_activity_epoch_ms(&self) -> u64 {
        self.inner.last_activity_epoch_ms.load(Ordering::Relaxed)
    }

    /// Manually raises the preempt flag without holding a [`ForegroundPermit`].
    pub fn signal_preempt(&self) {
        self.inner.preempt_flag.store(true, Ordering::SeqCst);
        self.inner.preempt_notify.notify_waiters();
    }

    /// Clears a manual preempt flag if no foreground requests are active.
    pub fn clear_manual_preempt(&self) {
        if self.inner.active_requests.load(Ordering::SeqCst) == 0 {
            self.inner.preempt_flag.store(false, Ordering::SeqCst);
            if self.inner.active_requests.load(Ordering::SeqCst) > 0 {
                self.inner.preempt_flag.store(true, Ordering::SeqCst);
            } else {
                self.inner.idle_notify.notify_waiters();
            }
        }
    }

    /// Waits asynchronously until the router remains continuously idle for `idle_delay`.
    /// If a foreground request enters during the countdown, the wait immediately resets.
    pub async fn wait_until_idle(&self, idle_delay: Duration) {
        loop {
            if self.is_preempted() {
                let notified = self.inner.idle_notify.notified();
                if self.is_preempted() {
                    notified.await;
                    continue;
                }
            }

            if idle_delay.is_zero() {
                if !self.is_preempted() {
                    return;
                }
                continue;
            }

            let preempted = self.inner.preempt_notify.notified();
            if self.is_preempted() {
                continue;
            }

            tokio::select! {
                biased;
                _ = preempted => {
                    continue;
                }
                _ = tokio::time::sleep(idle_delay) => {
                    if !self.is_preempted() {
                        return;
                    }
                }
            }
        }
    }
}

/// RAII guard for an active foreground request. Automatically releases foreground activity
/// on drop and notifies idle background pre-warmers when active count drops to zero.
pub struct ForegroundPermit {
    inner: Arc<ForegroundActivityInner>,
    released: bool,
}

impl ForegroundPermit {
    fn release_inner(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        self.inner
            .last_activity_epoch_ms
            .store(now_epoch_ms(), Ordering::Relaxed);
        let prev = self.inner.active_requests.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 {
            self.inner.preempt_flag.store(false, Ordering::SeqCst);
            // Re-check to prevent a race with a concurrent `enter_foreground()` call.
            if self.inner.active_requests.load(Ordering::SeqCst) > 0 {
                self.inner.preempt_flag.store(true, Ordering::SeqCst);
            } else {
                self.inner.idle_notify.notify_waiters();
            }
        }
    }
}

impl Drop for ForegroundPermit {
    fn drop(&mut self) {
        self.release_inner();
    }
}

/// Backend execution interface used by [`GraphifyPrefixPrewarmer`] to tokenize, stream
/// chunked prefill slices, commit finished prefixes to the radix KV cache, and clean up
/// preempted or evicted sequences.
pub trait PrewarmExecutor: Send + Sync {
    /// Tokenizes `text` into model token IDs.
    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String>;

    /// Prefills one chunk of tokens for `seq_id` starting at KV position `start_pos`.
    fn prefill_chunk(
        &self,
        seq_id: u32,
        start_pos: usize,
        chunk_tokens: &[u32],
    ) -> Result<(), String>;

    /// Commits the fully prefilled `seq_id` (`0..token_count`) under `prefix_hash` in the
    /// radix prefix cache.
    fn commit_prefix_to_radix(
        &self,
        prefix_hash: &str,
        seq_id: u32,
        token_count: usize,
    ) -> Result<(), String>;

    /// Releases/rolls back an aborted or evicted background sequence slot so it never
    /// retains stale KV/SSM state or collides with foreground slots.
    fn abort_sequence(&self, _seq_id: u32) -> Result<(), String> {
        Ok(())
    }
}

/// Concrete [`PrewarmExecutor`] backed by an in-process `Arc<oflo_engine::OfloEngine>`.
pub struct OfloEnginePrewarmExecutor(pub Arc<OfloEngine>);

impl OfloEnginePrewarmExecutor {
    pub fn new(engine: Arc<OfloEngine>) -> Self {
        Self(engine)
    }

    pub fn engine(&self) -> &Arc<OfloEngine> {
        &self.0
    }
}

impl PrewarmExecutor for OfloEnginePrewarmExecutor {
    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.0.tokenize_text(text, true))
    }

    fn prefill_chunk(
        &self,
        seq_id: u32,
        start_pos: usize,
        chunk_tokens: &[u32],
    ) -> Result<(), String> {
        if chunk_tokens.is_empty() {
            return Ok(());
        }
        if start_pos == 0 {
            self.0.rollback_sequence(seq_id, 0, None)?;
        }
        let _ = self
            .0
            .forward_tokens_last_logits_local(seq_id, start_pos, chunk_tokens)?;
        Ok(())
    }

    fn commit_prefix_to_radix(
        &self,
        _prefix_hash: &str,
        seq_id: u32,
        _token_count: usize,
    ) -> Result<(), String> {
        let _checkpoint_slot = self.0.backend.checkpoint_seq(seq_id)?;
        Ok(())
    }

    fn abort_sequence(&self, seq_id: u32) -> Result<(), String> {
        self.0.rollback_sequence(seq_id, 0, None)
    }
}

struct LoadedPrefixPayload {
    prefix_hash: String,
    prompt_text: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Computes a deterministic SHA-256 content hash over the system prompt, bounded raw
/// `cues.gidx` bytes, file size, and rendered prompt payload.
pub fn compute_prefix_hash(
    system_prompt: Option<&str>,
    cues_raw_bytes: &[u8],
    cues_file_len: u64,
    rendered_prompt: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"oflo-graphify-prefix-v1\0");
    let sp = system_prompt.unwrap_or("");
    hasher.update((sp.len() as u64).to_le_bytes());
    hasher.update(sp.as_bytes());
    hasher.update(cues_file_len.to_le_bytes());
    hasher.update((cues_raw_bytes.len() as u64).to_le_bytes());
    hasher.update(cues_raw_bytes);
    hasher.update((rendered_prompt.len() as u64).to_le_bytes());
    hasher.update(rendered_prompt.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn render_cues_text(workspace_root: &Path, raw_bytes: &[u8], max_rendered_bytes: usize) -> Option<String> {
    if raw_bytes.is_empty() || max_rendered_bytes == 0 {
        return None;
    }

    if raw_bytes.len() >= GCUE_MAGIC.len() && raw_bytes[..GCUE_MAGIC.len()] == GCUE_MAGIC {
        let reader = GraphCueReader::open_file_dir_only(workspace_root, true).ok()?;
        let stats = reader.stats();
        let hubs = reader.top_hub_records(DEFAULT_MAX_HUB_RECORDS);
        let mut out = format!(
            "[Graphify Workspace Cues: {} files, rev={}]",
            stats.file_count, stats.revision
        );
        for rec in &hubs {
            let card = GraphCueReader::format_cue_card(rec, CueTier::EmitCompact);
            if card.is_empty() {
                continue;
            }
            if out.len() + 1 + card.len() > max_rendered_bytes {
                break;
            }
            out.push('\n');
            out.push_str(&card);
        }
        return Some(out);
    }

    // Fallback for plain-text or JSON cue fixtures (strictly byte-bounded).
    let bounded = &raw_bytes[..raw_bytes.len().min(max_rendered_bytes)];
    let text = String::from_utf8_lossy(bounded);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let body = truncate_utf8_bytes(trimmed, max_rendered_bytes);
    Some(format!("[Graphify Workspace Cues]\n{body}"))
}

/// Reads `<workspace_root>/graphify-out/cues.gidx` read-only with a strict byte cap,
/// combines it with an optional system prompt template, and computes its deterministic
/// SHA-256 `prefix_hash`. Missing or empty `cues.gidx` returns `Ok(None)` cleanly.
fn load_workspace_prefix_payload(
    workspace_root: &Path,
    system_prompt: Option<&str>,
    max_gidx_bytes: usize,
    max_rendered_bytes: usize,
) -> Result<Option<LoadedPrefixPayload>, String> {
    let gidx_path = workspace_root.join("graphify-out").join("cues.gidx");
    let file = match File::open(&gidx_path) {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(format!(
                "failed to open {} read-only: {e}",
                gidx_path.display()
            ))
        }
    };

    let file_len = file
        .metadata()
        .map_err(|e| format!("failed to stat {}: {e}", gidx_path.display()))?
        .len();
    if file_len == 0 {
        return Ok(None);
    }

    let read_cap = max_gidx_bytes.max(64);
    let mut raw_bytes = Vec::with_capacity((file_len as usize).min(read_cap));
    file.take(read_cap as u64)
        .read_to_end(&mut raw_bytes)
        .map_err(|e| format!("failed to read {}: {e}", gidx_path.display()))?;

    let Some(cues_text) = render_cues_text(workspace_root, &raw_bytes, max_rendered_bytes) else {
        return Ok(None);
    };

    let prompt_text = match system_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sp) => format!("{sp}\n\n{cues_text}"),
        None => cues_text,
    };

    let prefix_hash = compute_prefix_hash(system_prompt, &raw_bytes, file_len, &prompt_text);
    Ok(Some(LoadedPrefixPayload {
        prefix_hash,
        prompt_text,
    }))
}

/// Idle-time Graphify workspace prefix pre-warmer with content-hash deduplication,
/// bounded LRU prefix retention, and instant (`< 1 ms`) foreground preemption.
pub struct GraphifyPrefixPrewarmer {
    config: PrewarmConfig,
    guard: ForegroundActivityGuard,
    executor: Arc<dyn PrewarmExecutor>,
    warmed_prefixes: Mutex<HashMap<String, WarmedPrefixEntry>>,
    stats: AtomicPrewarmStats,
    next_seq_offset: AtomicU32,
    run_lock: tokio::sync::Mutex<()>,
    max_gidx_read_bytes: usize,
    max_rendered_cue_bytes: usize,
}

impl GraphifyPrefixPrewarmer {
    pub fn new(
        config: PrewarmConfig,
        guard: ForegroundActivityGuard,
        executor: Arc<dyn PrewarmExecutor>,
    ) -> Self {
        Self {
            config,
            guard,
            executor,
            warmed_prefixes: Mutex::new(HashMap::new()),
            stats: AtomicPrewarmStats::default(),
            next_seq_offset: AtomicU32::new(0),
            run_lock: tokio::sync::Mutex::new(()),
            max_gidx_read_bytes: DEFAULT_MAX_GIDX_READ_BYTES,
            max_rendered_cue_bytes: DEFAULT_MAX_RENDERED_CUE_BYTES,
        }
    }

    /// Convenience constructor wiring directly to an in-process `Arc<OfloEngine>`.
    pub fn for_oflo_engine(
        config: PrewarmConfig,
        guard: ForegroundActivityGuard,
        engine: Arc<OfloEngine>,
    ) -> Self {
        Self::new(config, guard, Arc::new(OfloEnginePrewarmExecutor(engine)))
    }

    /// Overrides the bounded byte caps for `cues.gidx` reads and rendered cue text.
    pub fn with_read_caps(mut self, max_gidx_read_bytes: usize, max_rendered_cue_bytes: usize) -> Self {
        self.max_gidx_read_bytes = max_gidx_read_bytes.max(64);
        self.max_rendered_cue_bytes = max_rendered_cue_bytes.max(64);
        self
    }

    pub fn config(&self) -> &PrewarmConfig {
        &self.config
    }

    pub fn guard(&self) -> &ForegroundActivityGuard {
        &self.guard
    }

    pub fn stats_snapshot(&self) -> PrewarmStatsSnapshot {
        self.stats.snapshot()
    }

    /// Looks up a previously warmed prefix by its SHA-256 `prefix_hash` and refreshes
    /// its LRU timestamp on hit.
    pub fn lookup_warmed_prefix(&self, prefix_hash: &str) -> Option<WarmedPrefixEntry> {
        let mut map = self
            .warmed_prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = map.get_mut(prefix_hash)?;
        entry.last_accessed_epoch_ms = now_epoch_ms();
        Some(entry.clone())
    }

    /// Returns a snapshot of all currently tracked warmed prefix entries.
    pub fn warmed_prefixes(&self) -> Vec<WarmedPrefixEntry> {
        let map = self
            .warmed_prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.values().cloned().collect()
    }

    /// Clears all tracked warmed prefixes and releases their background sequence slots.
    pub fn clear_warmed_prefixes(&self) {
        let drained: Vec<WarmedPrefixEntry> = {
            let mut map = self
                .warmed_prefixes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.drain().map(|(_, v)| v).collect()
        };
        for entry in drained {
            let _ = self.executor.abort_sequence(entry.seq_id);
        }
    }

    fn alloc_background_seq_id(&self) -> u32 {
        let off = self.next_seq_offset.fetch_add(1, Ordering::Relaxed) % PREWARM_SEQ_ID_SPAN;
        PREWARM_SEQ_ID_BASE + off
    }

    fn record_warmed_entry(&self, entry: WarmedPrefixEntry) {
        let evicted = {
            let mut map = self
                .warmed_prefixes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.insert(entry.prefix_hash.clone(), entry);

            let cap = self.config.max_cached_prefixes;
            let mut to_evict = Vec::new();
            while map.len() > cap {
                let oldest_key = map
                    .iter()
                    .min_by_key(|(k, v)| (v.last_accessed_epoch_ms, v.warmed_epoch_ms, (*k).clone()))
                    .map(|(k, _)| k.clone());
                let Some(key) = oldest_key else {
                    break;
                };
                if let Some(removed) = map.remove(&key) {
                    to_evict.push(removed);
                }
            }
            to_evict
        };

        for old in evicted {
            let _ = self.executor.abort_sequence(old.seq_id);
        }
    }

    fn handle_preempted(
        &self,
        prefix_hash: String,
        seq_id: Option<u32>,
        completed_tokens: usize,
        total_tokens: usize,
    ) -> PrewarmOutcome {
        self.stats.preemptions.fetch_add(1, Ordering::Relaxed);
        if let Some(sid) = seq_id {
            let _ = self.executor.abort_sequence(sid);
        }
        PrewarmOutcome::Preempted {
            prefix_hash,
            completed_tokens,
            total_tokens,
        }
    }

    /// Executes a single idle pre-warm pass for `workspace_root` + optional `system_prompt`.
    ///
    /// - Missing or empty `graphify-out/cues.gidx` returns `Ok(PrewarmOutcome::MissingCues)`.
    /// - Identical SHA-256 `prefix_hash` already cached increments `dedup_skips` and skips prefill.
    /// - Checks `guard.is_preempted()` before and after every chunk; if preempted, immediately
    ///   aborts the background sequence slot without touching `warmed_prefixes` or foreground slots.
    pub async fn prewarm_workspace_once(
        &self,
        workspace_root: &Path,
        system_prompt: Option<&str>,
    ) -> Result<PrewarmOutcome, String> {
        if !self.config.enabled {
            return Ok(PrewarmOutcome::Disabled);
        }

        let Ok(_run_guard) = self.run_lock.try_lock() else {
            return Ok(PrewarmOutcome::AlreadyRunning);
        };

        if self.guard.is_preempted() {
            return Ok(self.handle_preempted(String::new(), None, 0, 0));
        }

        let payload = load_workspace_prefix_payload(
            workspace_root,
            system_prompt,
            self.max_gidx_read_bytes,
            self.max_rendered_cue_bytes,
        )?;
        let Some(payload) = payload else {
            return Ok(PrewarmOutcome::MissingCues);
        };

        // Deduplicate unchanged workspace cues + system prompt before touching tokenizer/GPU.
        if let Some(existing) = self.lookup_warmed_prefix(&payload.prefix_hash) {
            self.stats.dedup_skips.fetch_add(1, Ordering::Relaxed);
            return Ok(PrewarmOutcome::DedupSkipped {
                prefix_hash: existing.prefix_hash,
                seq_id: existing.seq_id,
                token_count: existing.token_count,
            });
        }

        if self.guard.is_preempted() {
            return Ok(self.handle_preempted(payload.prefix_hash, None, 0, 0));
        }

        let mut tokens = self.executor.tokenize(&payload.prompt_text)?;
        if tokens.is_empty() || self.config.max_prefix_tokens == 0 {
            return Ok(PrewarmOutcome::MissingCues);
        }
        if tokens.len() > self.config.max_prefix_tokens {
            tokens.truncate(self.config.max_prefix_tokens);
        }

        let total_tokens = tokens.len();
        let chunk_len = self.config.chunk_tokens.max(1);
        let seq_id = self.alloc_background_seq_id();
        let started = Instant::now();
        let mut pos = 0usize;

        for chunk in tokens.chunks(chunk_len) {
            if self.guard.is_preempted() {
                return Ok(self.handle_preempted(
                    payload.prefix_hash,
                    Some(seq_id),
                    pos,
                    total_tokens,
                ));
            }

            let exec = Arc::clone(&self.executor);
            let chunk_owned = chunk.to_vec();
            let chunk_actual = chunk_owned.len();
            let prefill_res = tokio::task::spawn_blocking(move || {
                exec.prefill_chunk(seq_id, pos, &chunk_owned)
            })
            .await
            .map_err(|e| format!("prewarm prefill chunk task failed: {e}"))?;

            if let Err(err) = prefill_res {
                let _ = self.executor.abort_sequence(seq_id);
                return Err(err);
            }
            pos += chunk_actual;

            // Check preemption immediately before yielding so in-flight foreground entry
            // aborts within microseconds.
            if self.guard.is_preempted() {
                return Ok(self.handle_preempted(
                    payload.prefix_hash,
                    Some(seq_id),
                    pos,
                    total_tokens,
                ));
            }

            // Yield to allow newly arrived foreground requests to preempt before next chunk.
            tokio::task::yield_now().await;

            if self.guard.is_preempted() {
                return Ok(self.handle_preempted(
                    payload.prefix_hash,
                    Some(seq_id),
                    pos,
                    total_tokens,
                ));
            }
        }

        // Final preemption check before committing into the radix prefix cache.
        if self.guard.is_preempted() {
            return Ok(self.handle_preempted(
                payload.prefix_hash,
                Some(seq_id),
                pos,
                total_tokens,
            ));
        }

        let exec = Arc::clone(&self.executor);
        let commit_hash = payload.prefix_hash.clone();
        let commit_res = tokio::task::spawn_blocking(move || {
            exec.commit_prefix_to_radix(&commit_hash, seq_id, total_tokens)
        })
        .await
        .map_err(|e| format!("prewarm radix commit task failed: {e}"))?;

        if let Err(err) = commit_res {
            let _ = self.executor.abort_sequence(seq_id);
            return Err(err);
        }

        let elapsed_ms = started.elapsed().as_millis() as u64;
        let now_ms = now_epoch_ms();
        self.record_warmed_entry(WarmedPrefixEntry {
            prefix_hash: payload.prefix_hash.clone(),
            workspace_root: workspace_root.display().to_string(),
            seq_id,
            token_count: total_tokens,
            warmed_epoch_ms: now_ms,
            last_accessed_epoch_ms: now_ms,
        });

        self.stats.prefixes_warmed.fetch_add(1, Ordering::Relaxed);
        self.stats
            .tokens_prewarmed
            .fetch_add(total_tokens as u64, Ordering::Relaxed);
        self.stats.last_warm_ms.store(elapsed_ms, Ordering::Relaxed);

        Ok(PrewarmOutcome::Warmed {
            prefix_hash: payload.prefix_hash,
            seq_id,
            token_count: total_tokens,
            elapsed_ms,
        })
    }

    /// Waits for a continuous idle window of `config.idle_delay_ms`, then runs a single
    /// pre-warm pass.
    pub async fn prewarm_workspace_after_idle(
        &self,
        workspace_root: &Path,
        system_prompt: Option<&str>,
    ) -> Result<PrewarmOutcome, String> {
        if !self.config.enabled {
            return Ok(PrewarmOutcome::Disabled);
        }
        self.guard
            .wait_until_idle(Duration::from_millis(self.config.idle_delay_ms))
            .await;
        self.prewarm_workspace_once(workspace_root, system_prompt)
            .await
    }

    /// Spawns a low-priority background loop that waits for idle windows, pre-warms
    /// `workspace_root`, automatically resumes on the next idle window after any
    /// preemption, and stops cleanly when `shutdown` is notified.
    pub fn spawn_idle_worker(
        self: Arc<Self>,
        workspace_root: PathBuf,
        system_prompt: Option<String>,
        recheck_interval: Duration,
        shutdown: Arc<Notify>,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let idle_delay = Duration::from_millis(self.config.idle_delay_ms);
            let poll_wait = recheck_interval.max(Duration::from_millis(50));
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown.notified() => break,
                    _ = self.guard.wait_until_idle(idle_delay) => {}
                }

                let outcome = self
                    .prewarm_workspace_once(&workspace_root, system_prompt.as_deref())
                    .await;

                // If preempted, loop right back to wait for the next idle window so it
                // resumes promptly once foreground work completes.
                if matches!(outcome, Ok(PrewarmOutcome::Preempted { .. })) {
                    continue;
                }

                tokio::select! {
                    biased;
                    _ = shutdown.notified() => break,
                    _ = tokio::time::sleep(poll_wait) => {}
                }
            }
        })
    }

    /// Helper returning the deterministic SHA-256 digest of arbitrary text (useful for
    /// callers correlating prompt prefixes with `WarmedPrefixEntry::prefix_hash`).
    pub fn hash_bytes_hex(bytes: &[u8]) -> String {
        sha256_hex(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oflo_core::graph_cues::{CueLink, CueSymbol, FileCueRecord};
    use oflo_engine::{
        arch::{ModelArchKind, ModelHyperParams},
        compile_execution_plan, HardwareBudgetSpec, LoadPhase, ReferenceCpuBackend, StartupProgress,
    };
    use std::fs;
    use std::sync::atomic::AtomicUsize;

    struct TempWorkspace {
        root: PathBuf,
    }

    impl TempWorkspace {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let root = std::env::temp_dir().join(format!(
                "oflo_prewarm_{tag}_{}_{}",
                std::process::id(),
                nanos
            ));
            fs::create_dir_all(&root).expect("create temp workspace");
            Self { root }
        }

        fn write_gcue_v1(&self, revision: u64, summary: &str) {
            let out_dir = self.root.join("graphify-out");
            fs::create_dir_all(&out_dir).expect("create graphify-out");
            let gidx_path = out_dir.join("cues.gidx");
            let records = vec![
                FileCueRecord {
                    rel_path: "rust/jstack-router/src/main.rs".to_string(),
                    sig_hash: format!("sig-{revision}"),
                    lines: 3340,
                    bytes: 120_000,
                    raw_tokens: 28000,
                    community_id: 1,
                    in_degree: 14,
                    out_degree: 22,
                    affected_files_est: 12,
                    summary: summary.to_string(),
                    summary_source: "ast".to_string(),
                    symbols: vec![CueSymbol {
                        label: "handle_router_status".to_string(),
                        kind: "fn".to_string(),
                        line: 1200,
                        degree: 8,
                    }],
                    cues: vec![CueLink {
                        file: "rust/jstack-router/src/embedded_engine.rs".to_string(),
                        label: "EmbeddedOfloEngine".to_string(),
                        line: 232,
                        rel: "importer".to_string(),
                        score: 0.95,
                    }],
                },
                FileCueRecord {
                    rel_path: "rust/oflo-engine/src/forward.rs".to_string(),
                    sig_hash: format!("sig-fwd-{revision}"),
                    lines: 19148,
                    bytes: 750_000,
                    raw_tokens: 208000,
                    community_id: 2,
                    in_degree: 39,
                    out_degree: 40,
                    affected_files_est: 17,
                    summary: "Unified Oflo v8 static-graph forward execution runtime.".to_string(),
                    summary_source: "ast".to_string(),
                    symbols: vec![CueSymbol {
                        label: "OfloEngine".to_string(),
                        kind: "struct".to_string(),
                        line: 16990,
                        degree: 42,
                    }],
                    cues: Vec::new(),
                },
            ];
            GraphCueReader::write_gidx_for_test(&gidx_path, revision, 1_700_000_000, 4096, 0, &records)
                .expect("write synthetic GCUE v1 cues.gidx");
        }
    }

    impl Drop for TempWorkspace {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RecordedChunk {
        seq_id: u32,
        start_pos: usize,
        len: usize,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct CommittedPrefix {
        prefix_hash: String,
        seq_id: u32,
        token_count: usize,
    }

    type ChunkHook = Arc<dyn Fn(usize, u32, usize) + Send + Sync>;

    struct MockPrewarmExecutor {
        tokens_per_call: usize,
        chunks: Mutex<Vec<RecordedChunk>>,
        commits: Mutex<Vec<CommittedPrefix>>,
        aborts: Mutex<Vec<u32>>,
        chunk_counter: AtomicUsize,
        on_chunk: Option<ChunkHook>,
    }

    impl MockPrewarmExecutor {
        fn new(tokens_per_call: usize) -> Self {
            Self {
                tokens_per_call,
                chunks: Mutex::new(Vec::new()),
                commits: Mutex::new(Vec::new()),
                aborts: Mutex::new(Vec::new()),
                chunk_counter: AtomicUsize::new(0),
                on_chunk: None,
            }
        }

        fn with_chunk_hook(
            mut self,
            hook: impl Fn(usize, u32, usize) + Send + Sync + 'static,
        ) -> Self {
            self.on_chunk = Some(Arc::new(hook));
            self
        }

        fn recorded_chunks(&self) -> Vec<RecordedChunk> {
            self.chunks.lock().unwrap().clone()
        }

        fn recorded_commits(&self) -> Vec<CommittedPrefix> {
            self.commits.lock().unwrap().clone()
        }

        fn recorded_aborts(&self) -> Vec<u32> {
            self.aborts.lock().unwrap().clone()
        }
    }

    impl PrewarmExecutor for MockPrewarmExecutor {
        fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
            if text.is_empty() {
                return Ok(Vec::new());
            }
            Ok((0..self.tokens_per_call as u32).map(|i| (i % 50) + 2).collect())
        }

        fn prefill_chunk(
            &self,
            seq_id: u32,
            start_pos: usize,
            chunk_tokens: &[u32],
        ) -> Result<(), String> {
            let idx = self.chunk_counter.fetch_add(1, Ordering::SeqCst);
            self.chunks.lock().unwrap().push(RecordedChunk {
                seq_id,
                start_pos,
                len: chunk_tokens.len(),
            });
            if let Some(hook) = &self.on_chunk {
                hook(idx, seq_id, start_pos);
            }
            Ok(())
        }

        fn commit_prefix_to_radix(
            &self,
            prefix_hash: &str,
            seq_id: u32,
            token_count: usize,
        ) -> Result<(), String> {
            self.commits.lock().unwrap().push(CommittedPrefix {
                prefix_hash: prefix_hash.to_string(),
                seq_id,
                token_count,
            });
            Ok(())
        }

        fn abort_sequence(&self, seq_id: u32) -> Result<(), String> {
            self.aborts.lock().unwrap().push(seq_id);
            Ok(())
        }
    }

    fn synthetic_oflo_engine() -> Arc<OfloEngine> {
        let hyper = ModelHyperParams {
            arch: ModelArchKind::Qwen4Exp,
            raw_arch_name: "qwen4exp".to_string(),
            model_name: "qwen4-prewarm-test".to_string(),
            vocab_size: 64,
            block_count: 2,
            backbone_blocks: 2,
            nextn_predict_layers: 0,
            context_length: 512,
            embedding_length: 64,
            head_count: 4,
            head_count_kv: 2,
            key_length: 16,
            value_length: 16,
            feed_forward_length: 128,
            expert_count: 4,
            expert_used_count: 2,
            expert_ffn_length: 64,
            shared_ffn_length: 64,
            rope_dim: 16,
            rope_freq_base: 10_000.0,
            rope_sections: [4, 4, 4, 4],
            rms_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 16,
            ssm_group_count: 2,
            ssm_time_step_rank: 2,
            ssm_inner_size: 32,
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
        let vocab: Vec<String> = (0..64)
            .map(|i| match i {
                0 => "<bos>".to_string(),
                1 => "<eos>".to_string(),
                2 => "Graphify".to_string(),
                3 => " workspace".to_string(),
                _ => format!(" t{i}"),
            })
            .collect();
        let startup = Arc::new(StartupProgress::new());
        startup.set(LoadPhase::Ready);
        Arc::new(OfloEngine::with_backend(plan, backend, vocab, 0, 1, startup))
    }

    #[tokio::test]
    async fn idle_prewarm_runs_chunked_prefill_and_populates_warmed_prefix_map() {
        let ws = TempWorkspace::new("chunked");
        ws.write_gcue_v1(1, "Primary HTTP router for Oflo v8.");

        let guard = ForegroundActivityGuard::new();
        let exec = Arc::new(MockPrewarmExecutor::new(300));
        let cfg = PrewarmConfig {
            idle_delay_ms: 10,
            chunk_tokens: 128,
            max_prefix_tokens: 4096,
            max_cached_prefixes: 8,
            enabled: true,
        };
        let prewarmer = GraphifyPrefixPrewarmer::new(cfg, guard, exec.clone());

        let outcome = prewarmer
            .prewarm_workspace_after_idle(&ws.root, Some("You are a Rust coding assistant."))
            .await
            .expect("idle prewarm succeeds");

        let (prefix_hash, seq_id, token_count) = match outcome {
            PrewarmOutcome::Warmed {
                prefix_hash,
                seq_id,
                token_count,
                ..
            } => (prefix_hash, seq_id, token_count),
            other => panic!("expected Warmed outcome, got {other:?}"),
        };

        assert_eq!(prefix_hash.len(), 64);
        assert!(seq_id >= PREWARM_SEQ_ID_BASE);
        assert_eq!(token_count, 300);

        let chunks = exec.recorded_chunks();
        assert_eq!(
            chunks,
            vec![
                RecordedChunk {
                    seq_id,
                    start_pos: 0,
                    len: 128
                },
                RecordedChunk {
                    seq_id,
                    start_pos: 128,
                    len: 128
                },
                RecordedChunk {
                    seq_id,
                    start_pos: 256,
                    len: 44
                },
            ]
        );

        let commits = exec.recorded_commits();
        assert_eq!(commits.len(), 1);
        assert_eq!(commits[0].prefix_hash, prefix_hash);
        assert_eq!(commits[0].seq_id, seq_id);
        assert_eq!(commits[0].token_count, 300);

        let warmed = prewarmer
            .lookup_warmed_prefix(&prefix_hash)
            .expect("prefix present in warmed map");
        assert_eq!(warmed.seq_id, seq_id);
        assert_eq!(warmed.token_count, 300);

        let stats = prewarmer.stats_snapshot();
        assert_eq!(stats.prefixes_warmed, 1);
        assert_eq!(stats.tokens_prewarmed, 300);
        assert_eq!(stats.preemptions, 0);
        assert_eq!(stats.dedup_skips, 0);

        // Verify PrewarmStatsSnapshot serializes cleanly for /router/status.
        let json_val = serde_json::to_value(stats).expect("serialize stats snapshot");
        assert_eq!(json_val["prefixesWarmed"], 1);
        assert_eq!(json_val["tokensPrewarmed"], 300);
        assert_eq!(json_val["preemptions"], 0);
        assert_eq!(json_val["dedupSkips"], 0);
        assert!(json_val.get("lastWarmMs").is_some());
    }

    #[tokio::test]
    async fn content_hash_dedup_skips_unchanged_cues_and_rewarms_on_change() {
        let ws = TempWorkspace::new("dedup");
        ws.write_gcue_v1(1, "Router version 1");

        let guard = ForegroundActivityGuard::new();
        let exec = Arc::new(MockPrewarmExecutor::new(160));
        let prewarmer = GraphifyPrefixPrewarmer::new(
            PrewarmConfig {
                idle_delay_ms: 0,
                chunk_tokens: 80,
                ..PrewarmConfig::default()
            },
            guard,
            exec.clone(),
        );

        let first = prewarmer
            .prewarm_workspace_once(&ws.root, Some("System v1"))
            .await
            .expect("first warm");
        let first_hash = match first {
            PrewarmOutcome::Warmed { prefix_hash, .. } => prefix_hash,
            other => panic!("expected Warmed, got {other:?}"),
        };
        assert_eq!(exec.recorded_chunks().len(), 2);

        // Second run with identical cues.gidx + system prompt MUST skip prefill.
        let second = prewarmer
            .prewarm_workspace_once(&ws.root, Some("System v1"))
            .await
            .expect("dedup skip");
        match second {
            PrewarmOutcome::DedupSkipped {
                prefix_hash,
                token_count,
                ..
            } => {
                assert_eq!(prefix_hash, first_hash);
                assert_eq!(token_count, 160);
            }
            other => panic!("expected DedupSkipped, got {other:?}"),
        }
        assert_eq!(exec.recorded_chunks().len(), 2, "must not re-prefill");
        assert_eq!(prewarmer.stats_snapshot().dedup_skips, 1);
        assert_eq!(prewarmer.stats_snapshot().prefixes_warmed, 1);

        // Changing system prompt produces a new SHA-256 hash and warms cleanly.
        let third = prewarmer
            .prewarm_workspace_once(&ws.root, Some("System v2"))
            .await
            .expect("warm new system prompt");
        let third_hash = match third {
            PrewarmOutcome::Warmed { prefix_hash, .. } => prefix_hash,
            other => panic!("expected Warmed for changed prompt, got {other:?}"),
        };
        assert_ne!(third_hash, first_hash);
        assert_eq!(prewarmer.stats_snapshot().prefixes_warmed, 2);

        // Updating cues.gidx on disk produces a third distinct SHA-256 hash.
        ws.write_gcue_v1(2, "Router version 2 with new cues");
        let fourth = prewarmer
            .prewarm_workspace_once(&ws.root, Some("System v1"))
            .await
            .expect("warm updated cues.gidx");
        let fourth_hash = match fourth {
            PrewarmOutcome::Warmed { prefix_hash, .. } => prefix_hash,
            other => panic!("expected Warmed for changed cues.gidx, got {other:?}"),
        };
        assert_ne!(fourth_hash, first_hash);
        assert_ne!(fourth_hash, third_hash);
        assert_eq!(prewarmer.stats_snapshot().prefixes_warmed, 3);
    }

    #[tokio::test]
    async fn entering_foreground_mid_prewarm_preempts_under_1ms_and_resumes_cleanly() {
        let ws = TempWorkspace::new("preempt");
        ws.write_gcue_v1(7, "Preemption test workspace");

        let guard = ForegroundActivityGuard::new();
        let guard_in_hook = guard.clone();
        let preempt_triggered_at = Arc::new(Mutex::new(None::<Instant>));
        let preempt_at_hook = Arc::clone(&preempt_triggered_at);
        let held_permit = Arc::new(Mutex::new(None::<ForegroundPermit>));
        let held_permit_hook = Arc::clone(&held_permit);

        // Trigger real foreground entry right as chunk 0 completes so chunk 1 must never run.
        let exec = Arc::new(MockPrewarmExecutor::new(512).with_chunk_hook(
            move |chunk_idx, _seq_id, _start_pos| {
                if chunk_idx == 0 {
                    let permit = guard_in_hook.enter_foreground();
                    *preempt_at_hook.lock().unwrap() = Some(Instant::now());
                    *held_permit_hook.lock().unwrap() = Some(permit);
                }
            },
        ));

        let prewarmer = GraphifyPrefixPrewarmer::new(
            PrewarmConfig {
                idle_delay_ms: 5,
                chunk_tokens: 128,
                max_prefix_tokens: 4096,
                max_cached_prefixes: 4,
                enabled: true,
            },
            guard.clone(),
            exec.clone(),
        );

        let outcome = prewarmer
            .prewarm_workspace_once(&ws.root, Some("System"))
            .await
            .expect("preempted cleanly");
        let elapsed_since_preempt = preempt_triggered_at
            .lock()
            .unwrap()
            .expect("foreground preemption fired")
            .elapsed();

        match outcome {
            PrewarmOutcome::Preempted {
                completed_tokens,
                total_tokens,
                ..
            } => {
                assert_eq!(completed_tokens, 128);
                assert_eq!(total_tokens, 512);
            }
            other => panic!("expected Preempted outcome, got {other:?}"),
        }

        // Instant preemption check (< 1 ms from enter_foreground to prewarmer abort).
        assert!(
            elapsed_since_preempt < Duration::from_millis(1),
            "preemption took {:?}, expected < 1 ms",
            elapsed_since_preempt
        );
        assert_eq!(
            exec.recorded_chunks().len(),
            1,
            "chunk 1 must never start once foreground entered"
        );
        assert!(
            exec.recorded_commits().is_empty(),
            "preempted prefix must not be committed to radix"
        );
        assert_eq!(
            exec.recorded_aborts().len(),
            1,
            "aborted background seq_id must be rolled back cleanly"
        );
        assert!(
            prewarmer.warmed_prefixes().is_empty(),
            "warmed prefix map must remain clean after preemption"
        );
        assert_eq!(prewarmer.stats_snapshot().preemptions, 1);
        assert_eq!(guard.active_foreground_requests(), 1);
        assert!(guard.is_preempted());

        // Release foreground request -> next idle window resumes and completes full warm.
        drop(held_permit.lock().unwrap().take());
        assert_eq!(guard.active_foreground_requests(), 0);
        assert!(guard.is_idle());

        let resumed = prewarmer
            .prewarm_workspace_after_idle(&ws.root, Some("System"))
            .await
            .expect("resume on next idle window");
        match resumed {
            PrewarmOutcome::Warmed { token_count, .. } => assert_eq!(token_count, 512),
            other => panic!("expected Warmed on idle resume, got {other:?}"),
        }
        assert_eq!(prewarmer.stats_snapshot().prefixes_warmed, 1);
        assert_eq!(prewarmer.stats_snapshot().preemptions, 1);
        assert_eq!(exec.recorded_commits().len(), 1);
    }

    #[tokio::test]
    async fn missing_cues_gidx_degrades_cleanly_without_error_or_panic() {
        let ws = TempWorkspace::new("missing");
        let guard = ForegroundActivityGuard::new();
        let exec = Arc::new(MockPrewarmExecutor::new(128));
        let prewarmer = GraphifyPrefixPrewarmer::new(
            PrewarmConfig {
                idle_delay_ms: 0,
                ..PrewarmConfig::default()
            },
            guard,
            exec.clone(),
        );

        let outcome = prewarmer
            .prewarm_workspace_once(&ws.root, Some("System prompt"))
            .await
            .expect("missing cues.gidx must not error");
        assert_eq!(outcome, PrewarmOutcome::MissingCues);
        assert!(exec.recorded_chunks().is_empty());
        assert!(exec.recorded_commits().is_empty());
        assert!(prewarmer.warmed_prefixes().is_empty());
        assert_eq!(prewarmer.stats_snapshot(), PrewarmStatsSnapshot::default());
    }

    #[tokio::test]
    async fn oflo_engine_prewarm_executor_warms_real_synthetic_engine() {
        let ws = TempWorkspace::new("real_engine");
        ws.write_gcue_v1(42, "Graphify workspace real engine test");

        let engine = synthetic_oflo_engine();
        let guard = ForegroundActivityGuard::new();
        let prewarmer = GraphifyPrefixPrewarmer::for_oflo_engine(
            PrewarmConfig {
                idle_delay_ms: 0,
                chunk_tokens: 4,
                max_prefix_tokens: 32,
                max_cached_prefixes: 2,
                enabled: true,
            },
            guard,
            engine,
        );

        let outcome = prewarmer
            .prewarm_workspace_once(&ws.root, Some("Graphify workspace"))
            .await
            .expect("OfloEnginePrewarmExecutor prewarm succeeds");

        match outcome {
            PrewarmOutcome::Warmed {
                prefix_hash,
                seq_id,
                token_count,
                ..
            } => {
                assert_eq!(prefix_hash.len(), 64);
                assert!(seq_id >= PREWARM_SEQ_ID_BASE);
                assert!(token_count > 0 && token_count <= 32);
            }
            other => panic!("expected Warmed from real OfloEngine, got {other:?}"),
        }
        assert_eq!(prewarmer.stats_snapshot().prefixes_warmed, 1);
    }

    #[tokio::test]
    async fn lru_eviction_respects_max_cached_prefixes_and_aborts_evicted_slot() {
        let ws = TempWorkspace::new("lru");
        ws.write_gcue_v1(1, "LRU eviction workspace");

        let guard = ForegroundActivityGuard::new();
        let exec = Arc::new(MockPrewarmExecutor::new(64));
        let prewarmer = GraphifyPrefixPrewarmer::new(
            PrewarmConfig {
                idle_delay_ms: 0,
                chunk_tokens: 64,
                max_prefix_tokens: 4096,
                max_cached_prefixes: 2,
                enabled: true,
            },
            guard,
            exec.clone(),
        );

        let h1 = match prewarmer
            .prewarm_workspace_once(&ws.root, Some("Prompt A"))
            .await
            .unwrap()
        {
            PrewarmOutcome::Warmed { prefix_hash, .. } => prefix_hash,
            other => panic!("expected Warmed, got {other:?}"),
        };
        let _h2 = match prewarmer
            .prewarm_workspace_once(&ws.root, Some("Prompt B"))
            .await
            .unwrap()
        {
            PrewarmOutcome::Warmed { prefix_hash, .. } => prefix_hash,
            other => panic!("expected Warmed, got {other:?}"),
        };
        let _h3 = match prewarmer
            .prewarm_workspace_once(&ws.root, Some("Prompt C"))
            .await
            .unwrap()
        {
            PrewarmOutcome::Warmed { prefix_hash, .. } => prefix_hash,
            other => panic!("expected Warmed, got {other:?}"),
        };

        assert_eq!(prewarmer.warmed_prefixes().len(), 2);
        assert_eq!(exec.recorded_aborts().len(), 1);
        let _ = h1;
    }
}
