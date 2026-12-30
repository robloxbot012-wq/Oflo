use crate::config::with_file_lock;
use crate::models::{RoutingConfig, RoutingMode};
use crate::resilience::{read_json_or_restore_backup, CachedJsonFile};
use crate::routing_calibration::{
    CalibrationStore, OscillationHistory, OscillationReason, OscillationSample, DEFAULT_LCB_Z,
    DEFAULT_OSCILLATION_WINDOW_SECS,
};
use crate::routing_profile::{
    has_frontier_math_or_reasoning_keywords, is_destructive_or_force_git, is_git_zero_llm_only,
    is_routine_git_push_or_commit, ModelCapabilityProfile, TaskClass,
};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const DEFAULT_ESCALATION_TTL_SECS: i64 = 600;
const ESCALATION_FILE_NAME: &str = "routing-escalations.json";
const ESCALATION_LOCK_NAME: &str = "routing-escalations.lock";

/// Task complexity tier produced by the deterministic 0-LLM classifier (<0.5 ms).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskTier {
    /// 0-LLM deterministic: read slices, search, diff, skeleton, repomap, exact-patch, git-status, graphify.
    Trivial,
    /// Tiny local summary, log compaction, simple formatting, docstrings, small single-file Q&A.
    Easy,
    /// Routine single-file boilerplate, unit tests, docs, large file analysis, log triage, code review, 1-3 local subagents.
    Routine,
    /// Multi-file (>=2 files) non-hard refactors, feature scaffolding, broad test-fix loops, full local swarm.
    Complex,
    /// Architecture design, subtle concurrency/race-condition debugging, security/auth/crypto/migrations, ambiguous design, or escalated after local failure.
    Hard,
}

impl TaskTier {
    pub fn as_str(self) -> &'static str {
        match self {
            TaskTier::Trivial => "trivial",
            TaskTier::Easy => "easy",
            TaskTier::Routine => "routine",
            TaskTier::Complex => "complex",
            TaskTier::Hard => "hard",
        }
    }
}

impl std::fmt::Display for TaskTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution target chosen by the 3-mode routing policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteTarget {
    /// Deterministic local parser/macro/search requiring zero LLM tokens and zero GPU.
    LocalZeroLlm,
    /// Local GPU LLM inference via `:11434` router / `oflo-mcp`.
    LocalGpu,
    /// Paid cloud frontier model (Claude/GPT/Gemini).
    Cloud,
}

/// Enforcement action for hook integrations (`jstack-fast` / `oflo-mcp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookAction {
    /// Pass straight through with zero interruption.
    Allow,
    /// Non-blocking advisory hint suggesting a cheaper local tool.
    SoftHint,
    /// Redirect/intercept call to the recommended local zero-LLM or local GPU tool.
    RedirectLocal,
}

fn default_true_health() -> bool {
    true
}

/// Live local inference health snapshot used for automatic fail-open safety.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeHealth {
    pub gpu_online: bool,
    pub training_active: bool,
    pub free_slots: usize,
    pub circuit_open: bool,
    #[serde(default)]
    pub live_slot_ctx_cap: Option<u32>,
    #[serde(default = "default_true_health")]
    pub backend_ready: bool,
}

impl Default for RuntimeHealth {
    fn default() -> Self {
        Self {
            gpu_online: true,
            training_active: false,
            free_slots: 4,
            circuit_open: false,
            live_slot_ctx_cap: None,
            backend_ready: true,
        }
    }
}

impl RuntimeHealth {
    pub fn gpu_available(&self) -> bool {
        self.gpu_online
            && self.backend_ready
            && !self.training_active
            && !self.circuit_open
            && self.free_slots > 0
    }

    pub fn unavailable_reason(&self) -> Option<&'static str> {
        if self.training_active {
            Some("local GPU busy with active LoRA training")
        } else if self.circuit_open {
            Some("local inference circuit breaker is open")
        } else if !self.gpu_online {
            Some("local GPU inference endpoint is offline")
        } else if !self.backend_ready {
            Some("local inference backend is not ready")
        } else if self.free_slots == 0 {
            Some("local inference slots are saturated (0 free slots)")
        } else {
            None
        }
    }
}

/// Signals extracted from an incoming tool call or agent action for 0-LLM classification.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCallContext {
    pub tool_name: String,
    #[serde(default)]
    pub file_path: Option<String>,
    #[serde(default)]
    pub file_lines: Option<usize>,
    #[serde(default)]
    pub file_bytes: Option<u64>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub prompt_hint: Option<String>,
    #[serde(default)]
    pub affected_files: usize,
    #[serde(default)]
    pub chat_id: Option<String>,
    #[serde(default)]
    pub is_retry_or_escalated: bool,
    #[serde(default)]
    pub is_small_targeted_read: bool,
}

/// Extracted deterministic task features consumed by `decide_route_v2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskFeatureVector {
    pub task_class: TaskClass,
    pub legacy_tier: TaskTier,
    pub estimated_input_tokens: u32,
    pub estimated_output_tokens: u32,
    pub effective_kv_tokens: u32,
    pub kv_utilization: f64,
    pub affected_files: usize,
    pub graph_degree: u32,
    pub is_verifiable: bool,
    pub is_routine_git: bool,
    pub is_hard_locked: bool,
}

/// Transparent mathematical breakdown attached to `decide_route_v2` decisions for `route --explain`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouteExplanation {
    pub task_class: TaskClass,
    pub prior_p: f64,
    pub posterior_mu: f64,
    pub posterior_lcb: f64,
    pub calibration_observations: u64,
    pub kv_utilization: f64,
    pub kv_penalty: f64,
    pub blast_penalty: f64,
    pub verifier_uplift: f64,
    pub effective_p: f64,
    pub lambda: f64,
    pub tau_star: f64,
    pub expected_utility: f64,
    pub effective_kv_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oscillation_reason: Option<OscillationReason>,
    pub hard_safety_locked: bool,
    pub routine_git_local: bool,
}

/// Structured routing outcome consumed by `jstack-fast`, `oflo-mcp`, and diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouteDecision {
    pub mode: RoutingMode,
    pub tier: TaskTier,
    pub target: RouteTarget,
    pub hook_action: HookAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_tool: Option<String>,
    pub reason: String,
    pub escalated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explain: Option<RouteExplanation>,
}

// ============================================================================
// File-Backed EscalationTracker (<stateDir>/routing-escalations.json, 10m TTL)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EscalationEntry {
    failures: u32,
    last_failure_utc: DateTime<Utc>,
    expires_at_utc: DateTime<Utc>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EscalationStoreFile {
    #[serde(default)]
    entries: BTreeMap<String, EscalationEntry>,
    #[serde(default)]
    oscillations: BTreeMap<String, OscillationHistory>,
}

/// File-backed failure escalation & 3-rule oscillation tracker (`<stateDir>/routing-escalations.json`)
/// with 10-minute default TTL and cross-process advisory lockfile so repeated local failures or
/// edit oscillations automatically pass straight to `Cloud` with zero retry loops.
pub struct EscalationTracker {
    gate: Mutex<()>,
    file_path: PathBuf,
    lock_path: PathBuf,
    cache: CachedJsonFile<EscalationStoreFile>,
    ttl_secs: i64,
    max_local_retries: u8,
    oscillation_window_secs: i64,
}

impl EscalationTracker {
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        let dir = state_dir.into();
        let file_path = dir.join(ESCALATION_FILE_NAME);
        let cache = CachedJsonFile::new(&file_path);
        Self {
            gate: Mutex::new(()),
            file_path,
            lock_path: dir.join(ESCALATION_LOCK_NAME),
            cache,
            ttl_secs: DEFAULT_ESCALATION_TTL_SECS,
            max_local_retries: 1,
            oscillation_window_secs: DEFAULT_OSCILLATION_WINDOW_SECS,
        }
    }

    pub fn with_ttl_secs(mut self, ttl_secs: i64) -> Self {
        self.ttl_secs = ttl_secs.max(1);
        self
    }

    pub fn with_max_local_retries(mut self, max_local_retries: u8) -> Self {
        self.max_local_retries = max_local_retries.max(1);
        self
    }

    pub fn with_oscillation_window_secs(mut self, window_secs: i64) -> Self {
        self.oscillation_window_secs = window_secs.max(1);
        self
    }

    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    pub fn record_local_failure(&self, chat_id: &str, key: &str) -> u32 {
        self.record_local_failure_at(chat_id, key, Utc::now())
    }

    /// Records an early `< 50 ms` logit-confidence abort from `oflo-engine` so subsequent
    /// retries of `(chat_id, key)` immediately bypass local inference and route to cloud.
    pub fn record_low_confidence_escalation(
        &self,
        chat_id: &str,
        key: &str,
        entropy_bits: f32,
    ) -> u32 {
        self.record_low_confidence_escalation_at(chat_id, key, entropy_bits, Utc::now())
    }

    pub fn record_low_confidence_escalation_at(
        &self,
        chat_id: &str,
        key: &str,
        _entropy_bits: f32,
        now: DateTime<Utc>,
    ) -> u32 {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        with_file_lock(&self.lock_path, || {
            let mut store = self.load_fresh_under_lock();
            prune_entries(&mut store, now, self.oscillation_window_secs);

            let composite = make_escalation_composite_key(chat_id, key);
            let expires = now + Duration::seconds(self.ttl_secs);
            let min_escalate = u32::from(self.max_local_retries).max(1);
            let entry = store
                .entries
                .entry(composite)
                .and_modify(|e| {
                    e.failures = e.failures.saturating_add(1).max(min_escalate);
                    e.last_failure_utc = now;
                    e.expires_at_utc = expires;
                })
                .or_insert(EscalationEntry {
                    failures: min_escalate,
                    last_failure_utc: now,
                    expires_at_utc: expires,
                });
            let count = entry.failures;
            self.save_unlocked(&store);
            count
        })
    }

    pub fn record_local_failure_at(&self, chat_id: &str, key: &str, now: DateTime<Utc>) -> u32 {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        with_file_lock(&self.lock_path, || {
            let mut store = self.load_fresh_under_lock();
            prune_entries(&mut store, now, self.oscillation_window_secs);

            let composite = make_escalation_composite_key(chat_id, key);
            let expires = now + Duration::seconds(self.ttl_secs);
            let entry = store
                .entries
                .entry(composite)
                .and_modify(|e| {
                    e.failures = e.failures.saturating_add(1);
                    e.last_failure_utc = now;
                    e.expires_at_utc = expires;
                })
                .or_insert(EscalationEntry {
                    failures: 1,
                    last_failure_utc: now,
                    expires_at_utc: expires,
                });
            let count = entry.failures;
            self.save_unlocked(&store);
            count
        })
    }

    pub fn record_oscillation_step(
        &self,
        chat_id: &str,
        key: &str,
        state_hash: &str,
        error_signature: Option<&str>,
        lines_changed: usize,
    ) -> Option<OscillationReason> {
        self.record_oscillation_step_at(
            chat_id,
            key,
            state_hash,
            error_signature,
            lines_changed,
            Utc::now(),
        )
    }

    pub fn record_oscillation_step_at(
        &self,
        chat_id: &str,
        key: &str,
        state_hash: &str,
        error_signature: Option<&str>,
        lines_changed: usize,
        now: DateTime<Utc>,
    ) -> Option<OscillationReason> {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        with_file_lock(&self.lock_path, || {
            let mut store = self.load_fresh_under_lock();
            prune_entries(&mut store, now, self.oscillation_window_secs);

            let composite = make_escalation_composite_key(chat_id, key);
            let hist = store.oscillations.entry(composite).or_default();
            let sample = OscillationSample {
                ts_utc: now,
                state_hash: state_hash.trim().to_string(),
                error_signature: error_signature
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                lines_changed,
            };
            let reason = hist.push_and_evaluate(sample, now, self.oscillation_window_secs);
            self.save_unlocked(&store);
            reason
        })
    }

    pub fn oscillation_reason(&self, chat_id: &str, key: &str) -> Option<OscillationReason> {
        self.oscillation_reason_at(chat_id, key, Utc::now())
    }

    pub fn oscillation_reason_at(
        &self,
        chat_id: &str,
        key: &str,
        now: DateTime<Utc>,
    ) -> Option<OscillationReason> {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let store = self.load_unlocked();
        let composite = make_escalation_composite_key(chat_id, key);
        store
            .oscillations
            .get(&composite)
            .and_then(|h| h.active_reason(now, self.oscillation_window_secs))
    }

    pub fn is_escalated(&self, chat_id: &str, key: &str) -> bool {
        self.is_escalated_with_threshold(chat_id, key, self.max_local_retries, Utc::now())
    }

    pub fn is_escalated_at(&self, chat_id: &str, key: &str, now: DateTime<Utc>) -> bool {
        self.is_escalated_with_threshold(chat_id, key, self.max_local_retries, now)
    }

    /// Read-only escalation check (never overwrites disk with an unlocked pre-lock snapshot).
    /// Expired entries are ignored in memory and pruned on the next locked mutation or `prune_expired`.
    pub fn is_escalated_with_threshold(
        &self,
        chat_id: &str,
        key: &str,
        max_local_retries: u8,
        now: DateTime<Utc>,
    ) -> bool {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let store = self.load_unlocked();
        let composite = make_escalation_composite_key(chat_id, key);
        let threshold = u32::from(max_local_retries.max(1));
        store
            .entries
            .get(&composite)
            .is_some_and(|e| e.expires_at_utc > now && e.failures >= threshold)
    }

    /// Single cached read evaluating BOTH failure escalation and oscillation guard in one lookup.
    pub fn check_escalation_and_oscillation_at(
        &self,
        chat_id: &str,
        key: &str,
        max_local_retries: u8,
        now: DateTime<Utc>,
    ) -> (bool, Option<OscillationReason>) {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let store = self.load_unlocked();
        let composite = make_escalation_composite_key(chat_id, key);
        let threshold = u32::from(max_local_retries.max(1));
        let escalated = store
            .entries
            .get(&composite)
            .is_some_and(|e| e.expires_at_utc > now && e.failures >= threshold);
        let osc = store
            .oscillations
            .get(&composite)
            .and_then(|h| h.active_reason(now, self.oscillation_window_secs));
        (escalated, osc)
    }

    pub fn clear(&self, chat_id: &str, key: &str) {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        with_file_lock(&self.lock_path, || {
            let mut store = self.load_fresh_under_lock();
            let composite = make_escalation_composite_key(chat_id, key);
            let removed_esc = store.entries.remove(&composite).is_some();
            let removed_osc = store.oscillations.remove(&composite).is_some();
            if removed_esc || removed_osc {
                self.save_unlocked(&store);
            }
        });
    }

    pub fn prune_expired(&self, now: DateTime<Utc>) -> usize {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        with_file_lock(&self.lock_path, || {
            let mut store = self.load_fresh_under_lock();
            let before = store.entries.len();
            prune_entries(&mut store, now, self.oscillation_window_secs);
            let removed = before.saturating_sub(store.entries.len());
            if removed > 0 {
                self.save_unlocked(&store);
            }
            removed
        })
    }

    fn load_unlocked(&self) -> EscalationStoreFile {
        self.cache.load_or_restore().unwrap_or_default()
    }

    fn load_fresh_under_lock(&self) -> EscalationStoreFile {
        read_json_or_restore_backup(&self.file_path).unwrap_or_default()
    }

    fn save_unlocked(&self, store: &EscalationStoreFile) {
        let _ = self.cache.save_with_backup(store);
    }
}

fn prune_entries(store: &mut EscalationStoreFile, now: DateTime<Utc>, osc_window_secs: i64) {
    store.entries.retain(|_, v| v.expires_at_utc > now);
    for h in store.oscillations.values_mut() {
        h.prune(now, osc_window_secs);
    }
    store.oscillations.retain(|_, h| !h.samples.is_empty());
}

fn make_escalation_composite_key(chat_id: &str, key: &str) -> String {
    let norm_chat = {
        let c = chat_id.trim().to_ascii_lowercase();
        if c.is_empty() {
            "global".to_string()
        } else {
            c
        }
    };
    let norm_key = key.trim().replace('\\', "/").to_ascii_lowercase();
    format!("{norm_chat}::{norm_key}")
}

/// Derives a stable key for `EscalationTracker` from a `ToolCallContext`.
pub fn derive_escalation_key(ctx: &ToolCallContext) -> String {
    if let Some(ref p) = ctx.file_path {
        let t = p.trim();
        if !t.is_empty() {
            return t.replace('\\', "/").to_ascii_lowercase();
        }
    }
    if let Some(ref cmd) = ctx.command {
        let t = cmd.trim();
        if !t.is_empty() {
            return t.chars().take(160).collect::<String>().to_ascii_lowercase();
        }
    }
    ctx.tool_name.trim().to_ascii_lowercase()
}

// ============================================================================
// Deterministic Multi-Signal Classifiers (0 LLM Tokens, <0.5 ms)
// ============================================================================

/// Returns `true` when `path` targets high-risk security, auth, crypto, migration, payment,
/// billing, kernel, or concurrency lock/mutex code that MUST stay on Cloud frontier models.
pub fn is_high_risk_path(path: &str) -> bool {
    let norm = path.trim().replace('\\', "/");
    if norm.is_empty() {
        return false;
    }
    let lower = norm.to_ascii_lowercase();
    if lower.ends_with("/.env")
        || lower == ".env"
        || lower.contains("/.env.")
        || lower.ends_with(".pem")
        || lower.ends_with(".key")
    {
        return true;
    }

    for token in split_identifier_tokens(&norm) {
        if matches!(
            token.as_str(),
            "auth"
                | "authn"
                | "authz"
                | "oauth"
                | "oauth2"
                | "jwt"
                | "rbac"
                | "acl"
                | "crypto"
                | "cryptography"
                | "cipher"
                | "security"
                | "secret"
                | "secrets"
                | "credential"
                | "credentials"
                | "vault"
                | "migration"
                | "migrations"
                | "payment"
                | "payments"
                | "billing"
                | "checkout"
                | "stripe"
                | "kernel"
                | "lock"
                | "locks"
                | "rwlock"
                | "spinlock"
                | "deadlock"
                | "mutex"
                | "mutexes"
                | "dpapi"
                | "privkey"
                | "tls"
                | "ssl"
        ) || token.starts_with("cryptograph")
            || token.starts_with("authenticat")
            || token.starts_with("authoriz")
            || token.starts_with("migrat")
            || token.starts_with("secur")
        {
            return true;
        }
    }
    false
}

/// Returns `true` when `text` contains hard-reasoning keywords (architecture, subtle concurrency,
/// security/crypto/auth, ambiguous tradeoffs, or schema/database migrations).
pub fn has_hard_reasoning_keywords(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }

    const HARD_PHRASES: &[&str] = &[
        "architecture",
        "architectural",
        "system design",
        "product design",
        "api design",
        "rfc design",
        "race condition",
        "data race",
        "deadlock",
        "livelock",
        "concurrency bug",
        "thread safety",
        "memory ordering",
        "atomic ordering",
        "lock-free",
        "lock free",
        "mutex",
        "security audit",
        "security review",
        "vulnerability",
        "privilege escalation",
        "threat model",
        "penetration test",
        "sql injection",
        "cryptograph",
        "encryption",
        "decryption",
        "key rotation",
        "authentication",
        "authorization",
        "oauth",
        "payment",
        "billing",
        "schema migration",
        "database migration",
        "data migration",
        "breaking migration",
        "kernel",
        "ambiguous",
        "tradeoff",
        "trade-off",
        "distributed consensus",
        "distributed transaction",
    ];
    if HARD_PHRASES.iter().any(|p| lower.contains(p)) {
        return true;
    }
    if has_frontier_math_or_reasoning_keywords(&lower) {
        return true;
    }

    for token in split_identifier_tokens(text) {
        if matches!(
            token.as_str(),
            "deadlock" | "mutex" | "cryptography" | "crypto" | "oauth" | "rbac" | "cve" | "xss" | "csrf"
        ) {
            return true;
        }
    }
    false
}

/// Deterministic 0-LLM prompt classifier (`<0.5 ms`).
pub fn classify_task_prompt(prompt: &str, affected_files: usize) -> TaskTier {
    let lower = prompt.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return if affected_files >= 2 {
            TaskTier::Complex
        } else {
            TaskTier::Trivial
        };
    }

    // 1. Hard reasoning / high-risk keywords ALWAYS win
    if has_hard_reasoning_keywords(&lower) {
        return TaskTier::Hard;
    }

    // Check if prompt mentions a high-risk file path directly (e.g. "edit src/auth/token.rs")
    for word in prompt.split_whitespace() {
        let trimmed = word.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ',' | ';' | '(' | ')'));
        if (trimmed.contains('/') || trimmed.contains('\\')) && is_high_risk_path(trimmed) {
            return TaskTier::Hard;
        }
    }

    // 2. Complex multi-file / broad feature / broad debug / full swarm work
    const COMPLEX_PHRASES: &[&str] = &[
        "multi-file",
        "multifile",
        "across files",
        "across modules",
        "across the codebase",
        "broad refactor",
        "refactor across",
        "feature scaffolding",
        "scaffold feature",
        "scaffold a new",
        "new feature",
        "broad test-fix",
        "test-fix loop",
        "fix all failing tests",
        "full swarm",
        "full local swarm",
        "multi-agent",
        "fan-out",
        "fan out",
        "parallel agents",
        "moderate debug",
        "root cause",
        "end-to-end",
        "rewrite module",
        "migrate module",
    ];
    if affected_files >= 2 || COMPLEX_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskTier::Complex;
    }

    // 3. Trivial deterministic read/search/diff/skeleton/repomap/exact-patch/git-status/graphify
    const TRIVIAL_PHRASES: &[&str] = &[
        "git status",
        "git diff",
        "git log",
        "file skeleton",
        "skeleton",
        "repomap",
        "repo map",
        "symbol outline",
        "exact patch",
        "exact-patch",
        "graphify",
        "list files",
        "find files",
        "search for",
        "grep for",
        "ripgrep",
        "line count",
        "directory tree",
    ];
    let has_edit_or_gen_intent = [
        "implement",
        "refactor",
        "write unit test",
        "add test",
        "code review",
        "debug",
        "summarize",
        "docstring",
        "boilerplate",
    ]
    .iter()
    .any(|k| lower.contains(k));
    if !has_edit_or_gen_intent && TRIVIAL_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskTier::Trivial;
    }

    // 4. Easy: small summaries, log compression, simple formatting, docstrings, small single-file Q&A
    const EASY_PHRASES: &[&str] = &[
        "summarize",
        "summary",
        "tl;dr",
        "tldr",
        "compress log",
        "log compression",
        "compact",
        "condense",
        "format ",
        "formatting",
        "reformat",
        "prettier",
        "rustfmt",
        "docstring",
        "docstrings",
        "doc comment",
        "jsdoc",
        "xmldoc",
        "add comments",
        "fix typo",
        "typo",
        "rename variable",
        "sort imports",
        "commit message",
        "changelog entry",
        "quick q&a",
        "small q&a",
        "what does this function",
        "explain this function",
        "explain this snippet",
    ];
    if EASY_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskTier::Easy;
    }

    // 5. Routine: single-file boilerplate, tests, docs, large reads, log triage, code review, 1-3 local subagents
    const ROUTINE_PHRASES: &[&str] = &[
        "unit test",
        "unit tests",
        "write test",
        "add test",
        "boilerplate",
        "code review",
        "review diff",
        "review pr",
        "review changes",
        "log triage",
        "triage",
        "build output",
        "test output",
        "compile error",
        "documentation",
        "update docs",
        "update readme",
        "lint fix",
        "clippy",
        "single-file",
        "helper function",
        "subagent",
        "local agent",
        "analyze file",
        "large read",
    ];
    if ROUTINE_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskTier::Routine;
    }

    // Short direct question about a single file -> Easy; otherwise Routine
    if lower.len() <= 90
        && (lower.ends_with('?')
            || lower.starts_with("what ")
            || lower.starts_with("where ")
            || lower.starts_with("how ")
            || lower.starts_with("which "))
    {
        return TaskTier::Easy;
    }

    TaskTier::Routine
}

/// Deterministic 0-LLM tool-call classifier (`<0.5 ms`).
pub fn classify_tool_call(ctx: &ToolCallContext, mode: RoutingMode) -> TaskTier {
    // 1. High-risk paths & hard reasoning keywords ALWAYS classify as Hard!
    if ctx
        .file_path
        .as_deref()
        .is_some_and(is_high_risk_path)
    {
        return TaskTier::Hard;
    }
    if ctx
        .prompt_hint
        .as_deref()
        .is_some_and(has_hard_reasoning_keywords)
    {
        return TaskTier::Hard;
    }
    if let Some(ref cmd) = ctx.command {
        if is_high_risk_command(cmd) {
            return TaskTier::Hard;
        }
    }

    let tool = ctx.tool_name.trim().to_ascii_lowercase();
    let lines = effective_line_count(ctx);
    let hint = ctx.prompt_hint.as_deref().unwrap_or("");
    let has_hint = !hint.trim().is_empty();

    // 2. Explicit 0-LLM deterministic tools
    if is_zero_llm_tool(&tool) {
        return TaskTier::Trivial;
    }

    // 3. Search / listing / diff tools
    if is_search_or_list_tool(&tool) {
        if has_hint {
            let pt = classify_task_prompt(hint, ctx.affected_files);
            if pt == TaskTier::Hard {
                return TaskTier::Hard;
            }
        }
        return TaskTier::Trivial;
    }

    // 4. File read tools
    if is_read_tool(&tool) {
        if ctx.is_small_targeted_read {
            return TaskTier::Trivial;
        }
        if has_hint {
            let pt = classify_task_prompt(hint, ctx.affected_files.max(1));
            if matches!(pt, TaskTier::Hard | TaskTier::Complex) {
                return pt;
            }
            if is_large_read_for_mode(lines, ctx.file_bytes.unwrap_or(0), mode) {
                return TaskTier::Routine;
            }
            return pt;
        }
        // Plain file read without semantic prompt:
        // Small/medium targeted reads are Trivial (0-LLM); blind large reads in Medium (>180)
        // or Aggressive (>100) are still served by 0-LLM skeleton when no semantic LLM analysis is
        // requested, so keep pure file reads Trivial (0-LLM works offline!) UNLESS tool is
        // an explicit semantic file-analysis call.
        return TaskTier::Trivial;
    }

    // 5. Explicit semantic file analysis / summary / review tools
    if matches!(
        tool.as_str(),
        "analyze_file" | "local_analyze_file" | "inspect_file" | "read_and_analyze"
    ) {
        if ctx.affected_files >= 2 {
            return TaskTier::Complex;
        }
        let threshold = match mode {
            RoutingMode::Low => 500,
            RoutingMode::Medium => 180,
            RoutingMode::Aggressive => 100,
        };
        if lines > threshold {
            return TaskTier::Routine;
        }
        return if has_hint {
            classify_task_prompt(hint, ctx.affected_files.max(1))
        } else {
            TaskTier::Easy
        };
    }

    if matches!(
        tool.as_str(),
        "summarize" | "local_summarize" | "compact" | "compress_log" | "format" | "docstring" | "local_ask"
    ) {
        if ctx.affected_files >= 2 {
            return TaskTier::Complex;
        }
        return if has_hint {
            let pt = classify_task_prompt(hint, ctx.affected_files.max(1));
            if matches!(pt, TaskTier::Hard | TaskTier::Complex | TaskTier::Routine) {
                pt
            } else {
                TaskTier::Easy
            }
        } else {
            TaskTier::Easy
        };
    }

    // 6. Shell / command execution
    if is_command_tool(&tool) {
        let cmd = ctx.command.as_deref().unwrap_or("");
        if is_deterministic_trivial_command(cmd) {
            return TaskTier::Trivial;
        }
        if is_easy_command(cmd) {
            return TaskTier::Easy;
        }
        if is_verbose_build_or_test_command(cmd) {
            if ctx.affected_files >= 2
                && has_hint
                && classify_task_prompt(hint, ctx.affected_files) == TaskTier::Complex
            {
                return TaskTier::Complex;
            }
            return TaskTier::Routine;
        }
        if has_hint {
            return classify_task_prompt(hint, ctx.affected_files);
        }
        return if ctx.affected_files >= 2 {
            TaskTier::Complex
        } else {
            TaskTier::Routine
        };
    }

    // 7. Subagent / Swarm fan-out tools
    if is_swarm_or_subagent_tool(&tool) {
        if ctx.affected_files >= 2 {
            return TaskTier::Complex;
        }
        if has_hint {
            let pt = classify_task_prompt(hint, ctx.affected_files);
            return match pt {
                TaskTier::Trivial => TaskTier::Routine,
                other => other,
            };
        }
        return TaskTier::Routine;
    }

    // 8. Edit / Write / Patch tools
    if is_write_or_edit_tool(&tool) {
        if ctx.affected_files >= 2 {
            return TaskTier::Complex;
        }
        if has_hint {
            let pt = classify_task_prompt(hint, ctx.affected_files.max(1));
            if matches!(pt, TaskTier::Hard | TaskTier::Complex | TaskTier::Easy) {
                return pt;
            }
        }
        return TaskTier::Routine;
    }

    // 9. Fallback: prompt classifier
    if has_hint {
        classify_task_prompt(hint, ctx.affected_files)
    } else if ctx.affected_files >= 2 {
        TaskTier::Complex
    } else {
        TaskTier::Routine
    }
}

// ============================================================================
// Exact 3-Mode Policy Matrix + Fail-Open Safety Engine
// ============================================================================

/// Evaluates the full routing policy for a `ToolCallContext`:
/// 1. Classifies the call deterministically into `TaskTier` (0 LLM tokens, <0.5 ms).
/// 2. Checks automatic retry / `EscalationTracker` cloud escalation.
/// 3. Applies the exact `Low` / `Medium` / `Aggressive` 3-mode policy matrix.
/// 4. Applies fail-open safety if GPU is offline, training is active, or circuit breaker is open
///    (while keeping `LocalZeroLlm` operational offline!).
pub fn decide_route(
    cfg: &RoutingConfig,
    ctx: &ToolCallContext,
    health: &RuntimeHealth,
    tracker: Option<&EscalationTracker>,
) -> RouteDecision {
    if ctx
        .command
        .as_deref()
        .is_some_and(is_routine_git_push_or_commit)
    {
        return decide_route_v2(
            cfg,
            ctx,
            &ModelCapabilityProfile::default_healthy_32k(),
            health,
            tracker,
            None,
            None,
        );
    }
    let tier = classify_tool_call(ctx, cfg.mode);
    decide_route_for_tier(cfg, tier, ctx, health, tracker)
}

/// Evaluates the exact 3-mode policy matrix for an explicit `TaskTier` + `ToolCallContext`.
pub fn decide_route_for_tier(
    cfg: &RoutingConfig,
    tier: TaskTier,
    ctx: &ToolCallContext,
    health: &RuntimeHealth,
    tracker: Option<&EscalationTracker>,
) -> RouteDecision {
    let mode = cfg.mode;

    // 1. Automatic Escalation Override: retry flag OR EscalationTracker threshold reached -> Cloud!
    if ctx.is_retry_or_escalated {
        return RouteDecision {
            mode,
            tier,
            target: RouteTarget::Cloud,
            hook_action: HookAction::Allow,
            recommended_tool: None,
            reason: "Auto-escalated to Cloud (retry or previously escalated call).".to_string(),
            escalated: true,
            explain: None,
        };
    }

    if cfg.auto_escalate_on_failure {
        if let Some(t) = tracker {
            let chat = ctx.chat_id.as_deref().unwrap_or("global");
            let key = derive_escalation_key(ctx);
            if t.is_escalated_with_threshold(chat, &key, cfg.max_local_retries, Utc::now()) {
                return RouteDecision {
                    mode,
                    tier,
                    target: RouteTarget::Cloud,
                    hook_action: HookAction::Allow,
                    recommended_tool: None,
                    reason: format!(
                        "Auto-escalated to Cloud after >= {} local failure(s) for '{key}'.",
                        cfg.max_local_retries.max(1)
                    ),
                    escalated: true,
                    explain: None,
                };
            }
        }
    }

    // 2. Hard tier ALWAYS stays on Cloud in EVERY mode!
    if tier == TaskTier::Hard {
        return RouteDecision {
            mode,
            tier,
            target: RouteTarget::Cloud,
            hook_action: HookAction::Allow,
            recommended_tool: None,
            reason: "Hard/high-risk task routed directly to Cloud frontier model.".to_string(),
            escalated: false,
            explain: None,
        };
    }

    // 3. Base target from exact 3-mode × 5-tier matrix
    let base_target = match (mode, tier) {
        (_, TaskTier::Trivial) => {
            if cfg.zero_llm_always_on {
                RouteTarget::LocalZeroLlm
            } else {
                RouteTarget::Cloud
            }
        }
        (RoutingMode::Low, TaskTier::Easy) => RouteTarget::LocalGpu,
        (RoutingMode::Low, TaskTier::Routine | TaskTier::Complex | TaskTier::Hard) => {
            RouteTarget::Cloud
        }
        (RoutingMode::Medium, TaskTier::Easy | TaskTier::Routine) => RouteTarget::LocalGpu,
        (RoutingMode::Medium, TaskTier::Complex | TaskTier::Hard) => RouteTarget::Cloud,
        (RoutingMode::Aggressive, TaskTier::Easy | TaskTier::Routine | TaskTier::Complex) => {
            RouteTarget::LocalGpu
        }
        (RoutingMode::Aggressive, TaskTier::Hard) => RouteTarget::Cloud,
    };

    // 4. Automatic Fail-Open Safety for LocalGpu when GPU offline / training active / circuit open
    //    (LocalZeroLlm STILL works offline because it needs zero GPU!)
    if base_target == RouteTarget::LocalGpu && !health.gpu_available() {
        let why = health
            .unavailable_reason()
            .unwrap_or("local GPU unavailable");
        return RouteDecision {
            mode,
            tier,
            target: RouteTarget::Cloud,
            hook_action: HookAction::Allow,
            recommended_tool: None,
            reason: format!("Fail-open to Cloud: {why}."),
            escalated: false,
            explain: None,
        };
    }

    if base_target == RouteTarget::Cloud {
        return RouteDecision {
            mode,
            tier,
            target: RouteTarget::Cloud,
            hook_action: HookAction::Allow,
            recommended_tool: None,
            reason: format!("Mode '{mode}' keeps '{tier}' tier work on Cloud."),
            escalated: false,
            explain: None,
        };
    }

    // 5. Determine HookAction + recommended local tool cleanly per mode & tier
    let (hook_action, recommended_tool, reason) = match (mode, tier, base_target) {
        // --- Trivial -> LocalZeroLlm ---
        (RoutingMode::Low, TaskTier::Trivial, RouteTarget::LocalZeroLlm) => {
            let lines = effective_line_count(ctx);
            let bytes = ctx.file_bytes.unwrap_or(0);
            let is_blind_giant_read = is_read_tool_ctx(ctx)
                && !ctx.is_small_targeted_read
                && (lines > 500 || bytes > 262_144);
            if is_blind_giant_read {
                (
                    HookAction::SoftHint,
                    Some("local_analyze(mode=\"skeleton\")".to_string()),
                    format!(
                        "Low mode soft-hint: blind giant read ({lines} lines > 500); consider 0-LLM local_analyze(mode=\"skeleton\")."
                    ),
                )
            } else {
                (
                    HookAction::Allow,
                    recommend_zero_llm_tool(ctx),
                    "Low mode allows deterministic trivial operation cleanly (0-LLM ready)."
                        .to_string(),
                )
            }
        }
        (RoutingMode::Medium, TaskTier::Trivial, RouteTarget::LocalZeroLlm) => {
            let lines = effective_line_count(ctx);
            let bytes = ctx.file_bytes.unwrap_or(0);
            if is_read_tool_ctx(ctx) {
                if ctx.is_small_targeted_read || (lines <= 120 && bytes <= 32_768) {
                    (
                        HookAction::Allow,
                        Some("local_analyze(mode=\"skeleton\")".to_string()),
                        "Medium mode allows narrow targeted read slice (<=120 lines).".to_string(),
                    )
                } else if lines > 200 || bytes > 131_072 {
                    (
                        HookAction::RedirectLocal,
                        Some("local_analyze(mode=\"skeleton\")".to_string()),
                        format!(
                            "Medium mode redirects blind large read ({lines} lines > 200) to 0-LLM local_analyze(mode=\"skeleton\")."
                        ),
                    )
                } else {
                    (
                        HookAction::SoftHint,
                        Some("local_analyze(mode=\"skeleton\")".to_string()),
                        format!(
                            "Medium mode soft-hint: read ({lines} lines) can use 0-LLM local_analyze(mode=\"skeleton\") first."
                        ),
                    )
                }
            } else if is_raw_grep_dump(ctx) {
                (
                    HookAction::RedirectLocal,
                    Some("local_analyze(mode=\"search\")".to_string()),
                    "Medium mode redirects raw grep dump to 0-LLM local_analyze(mode=\"search\")."
                        .to_string(),
                )
            } else {
                (
                    HookAction::Allow,
                    recommend_zero_llm_tool(ctx),
                    "Medium mode allows deterministic trivial operation (0-LLM).".to_string(),
                )
            }
        }
        (RoutingMode::Aggressive, TaskTier::Trivial, RouteTarget::LocalZeroLlm) => {
            let lines = effective_line_count(ctx);
            let bytes = ctx.file_bytes.unwrap_or(0);
            if is_read_tool_ctx(ctx) {
                if ctx.is_small_targeted_read || (lines <= 100 && bytes <= 24_576) {
                    (
                        HookAction::Allow,
                        Some("local_analyze(mode=\"skeleton\")".to_string()),
                        "Aggressive mode allows narrow targeted read slice (<=100 lines)."
                            .to_string(),
                    )
                } else {
                    (
                        HookAction::RedirectLocal,
                        Some("local_analyze(mode=\"skeleton\")".to_string()),
                        format!(
                            "Aggressive mode redirects blind read ({lines} lines > 100) to 0-LLM local_analyze(mode=\"skeleton\")."
                        ),
                    )
                }
            } else if is_raw_grep_dump(ctx) {
                (
                    HookAction::RedirectLocal,
                    Some("local_analyze(mode=\"search\")".to_string()),
                    "Aggressive mode redirects raw grep dump to 0-LLM local_analyze(mode=\"search\")."
                        .to_string(),
                )
            } else {
                (
                    HookAction::Allow,
                    recommend_zero_llm_tool(ctx),
                    "Aggressive mode allows deterministic trivial operation (0-LLM).".to_string(),
                )
            }
        }

        // --- Low: Easy -> LocalGpu (SoftHint ONLY, NEVER hard-blocks!) ---
        (RoutingMode::Low, TaskTier::Easy, RouteTarget::LocalGpu) => (
            HookAction::SoftHint,
            recommend_local_gpu_tool(ctx, TaskTier::Easy),
            "Low mode soft-hint: easy task can be offloaded to Local GPU without blocking."
                .to_string(),
        ),

        // --- Medium: Easy & Routine -> LocalGpu ---
        (RoutingMode::Medium, TaskTier::Easy | TaskTier::Routine, RouteTarget::LocalGpu) => {
            let rec = recommend_local_gpu_tool(ctx, tier);
            if is_narrow_surgical_edit(ctx) {
                (
                    HookAction::SoftHint,
                    rec,
                    "Medium mode never blocks narrow surgical edits; soft-hint only.".to_string(),
                )
            } else if is_wasteful_medium_redirect(ctx) {
                (
                    HookAction::RedirectLocal,
                    rec,
                    format!(
                        "Medium mode redirects wasteful {tier} operation to Local GPU."
                    ),
                )
            } else {
                (
                    HookAction::SoftHint,
                    rec,
                    format!(
                        "Medium mode soft-hint: moderate single-file {tier} work fits Local GPU."
                    ),
                )
            }
        }

        // --- Aggressive: Easy, Routine, Complex -> LocalGpu ---
        (
            RoutingMode::Aggressive,
            TaskTier::Easy | TaskTier::Routine | TaskTier::Complex,
            RouteTarget::LocalGpu,
        ) => {
            let rec = recommend_local_gpu_tool(ctx, tier);
            if is_tiny_surgical_edit(ctx) {
                (
                    HookAction::SoftHint,
                    rec,
                    "Aggressive mode soft-hint on tiny surgical edit; broad ops redirect locally."
                        .to_string(),
                )
            } else {
                (
                    HookAction::RedirectLocal,
                    rec,
                    format!(
                        "Aggressive mode offloads {tier} work to Local GPU (auto-escalates to Cloud after 1 failure)."
                    ),
                )
            }
        }

        // Exhaustive fallback
        _ => (
            HookAction::Allow,
            None,
            format!("Allowed by policy ({mode} / {tier})."),
        ),
    };

    RouteDecision {
        mode,
        tier,
        target: base_target,
        hook_action,
        recommended_tool,
        reason,
        escalated: false,
        explain: None,
    }
}

// ============================================================================
// Adaptive 3-Layer Cascade Router v2 (UniRoute + RouteLLM + AutoMix)
// ============================================================================

/// Returns the RouteLLM cost-quality trade-off multiplier `lambda` for `cfg`.
pub fn resolve_lambda(cfg: &RoutingConfig) -> f64 {
    if let Some(bps) = cfg.lambda_override_bps {
        return (f64::from(bps.max(1)) / 100.0).clamp(0.05, 50.0);
    }
    match cfg.mode {
        RoutingMode::Low => 3.20,
        RoutingMode::Medium => 1.35,
        RoutingMode::Aggressive => 0.55,
    }
}

/// Classifies a free-text prompt into the 13-class multi-domain taxonomy (`<0.5 ms`, 0 LLM).
pub fn classify_prompt_class(prompt: &str, affected_files: usize) -> TaskClass {
    let lower = prompt.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return if affected_files >= 2 {
            TaskClass::MultiFileRefactor
        } else {
            TaskClass::DeterministicZeroLlm
        };
    }

    // 1. Hard frontier math & PhD/graduate reasoning
    if has_frontier_math_or_reasoning_keywords(&lower) {
        return TaskClass::FrontierMathAndReasoning;
    }

    // 2. Hard security / concurrency / migrations / crypto / high-risk paths
    const SECURITY_CONCURRENCY_PHRASES: &[&str] = &[
        "race condition",
        "data race",
        "deadlock",
        "livelock",
        "concurrency bug",
        "thread safety",
        "memory ordering",
        "atomic ordering",
        "lock-free",
        "lock free",
        "mutex",
        "security audit",
        "security review",
        "vulnerability",
        "privilege escalation",
        "threat model",
        "penetration test",
        "sql injection",
        "cryptograph",
        "encryption",
        "decryption",
        "key rotation",
        "authentication",
        "authorization",
        "oauth",
        "payment",
        "billing",
        "schema migration",
        "database migration",
        "data migration",
        "breaking migration",
        "kernel",
    ];
    if SECURITY_CONCURRENCY_PHRASES
        .iter()
        .any(|p| lower.contains(p))
    {
        return TaskClass::ConcurrencyAndSecurity;
    }
    for word in prompt.split_whitespace() {
        let trimmed =
            word.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ',' | ';' | '(' | ')'));
        if (trimmed.contains('/') || trimmed.contains('\\')) && is_high_risk_path(trimmed) {
            return TaskClass::ConcurrencyAndSecurity;
        }
    }

    // 3. Hard architecture & design tradeoffs
    const ARCH_PHRASES: &[&str] = &[
        "architecture",
        "architectural",
        "system design",
        "product design",
        "api design",
        "rfc design",
        "distributed consensus",
        "distributed transaction",
        "tradeoff",
        "trade-off",
        "ambiguous",
    ];
    if ARCH_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskClass::ArchitectureAndDesign;
    }

    if has_hard_reasoning_keywords(&lower) {
        return TaskClass::ConcurrencyAndSecurity;
    }

    // 4. Ambiguous / cross-subsystem root-cause debugging
    const AMBIGUOUS_DEBUG_PHRASES: &[&str] = &[
        "heisenbug",
        "intermittent failure",
        "flaky production",
        "memory leak",
        "ambiguous bug",
        "mysterious crash",
        "root cause unknown",
        "subtle bug",
    ];
    if AMBIGUOUS_DEBUG_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskClass::AmbiguousDebugging;
    }

    // 5. Multi-file refactor / broad feature work
    const MULTI_FILE_PHRASES: &[&str] = &[
        "multi-file",
        "multifile",
        "across files",
        "across modules",
        "across the codebase",
        "broad refactor",
        "refactor across",
        "feature scaffolding",
        "scaffold feature",
        "full swarm",
        "parallel agents",
        "rewrite module",
    ];
    if affected_files >= 2 || MULTI_FILE_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskClass::MultiFileRefactor;
    }

    // 6. Routine math / GSM8K / factual Q&A / BFCL tool-call schema
    const ROUTINE_MATH_QA_PHRASES: &[&str] = &[
        "gsm8k",
        "calculate",
        "compute the sum",
        "arithmetic",
        "percentage",
        "convert units",
        "word problem",
        "function call",
        "tool call",
        "json schema",
        "bfcl",
        "solve for x",
    ];
    if ROUTINE_MATH_QA_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskClass::RoutineMathAndQa;
    }

    // 7. Test & lint loops
    const TEST_LINT_PHRASES: &[&str] = &[
        "unit test",
        "unit tests",
        "write test",
        "add test",
        "cargo test",
        "pytest",
        "jest",
        "vitest",
        "clippy",
        "lint fix",
        "compile error",
        "test output",
        "build output",
        "triage",
    ];
    if TEST_LINT_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskClass::TestAndLintLoop;
    }

    // 8. Single-file code review
    const REVIEW_PHRASES: &[&str] = &[
        "code review",
        "review diff",
        "review pr",
        "review changes",
        "review this file",
    ];
    if REVIEW_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskClass::SingleFileReview;
    }

    // 9. Context compression & quick summaries
    const COMPRESS_PHRASES: &[&str] = &[
        "summarize",
        "summary",
        "tl;dr",
        "tldr",
        "compress log",
        "log compression",
        "compact",
        "condense",
        "commit message",
        "changelog entry",
    ];
    if COMPRESS_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskClass::ContextCompression;
    }

    // 10. Boilerplate, formatting, docs, docstrings
    const BOILERPLATE_PHRASES: &[&str] = &[
        "boilerplate",
        "docstring",
        "docstrings",
        "doc comment",
        "jsdoc",
        "xmldoc",
        "documentation",
        "update docs",
        "update readme",
        "add comments",
        "reformat",
        "formatting",
        "rustfmt",
        "prettier",
    ];
    if BOILERPLATE_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskClass::BoilerplateAndDocs;
    }

    // 11. Scoped code read / explanation
    const READ_EXPLAIN_PHRASES: &[&str] = &[
        "explain this function",
        "explain this snippet",
        "what does this function",
        "analyze file",
        "inspect file",
        "read smart",
    ];
    if READ_EXPLAIN_PHRASES.iter().any(|p| lower.contains(p)) {
        return TaskClass::ScopedCodeRead;
    }

    // 12. Deterministic 0-LLM queries
    let legacy = classify_task_prompt(prompt, affected_files);
    match legacy {
        TaskTier::Trivial => TaskClass::DeterministicZeroLlm,
        TaskTier::Easy => TaskClass::ContextCompression,
        TaskTier::Routine => TaskClass::LocalizedVerifiedEdit,
        TaskTier::Complex => TaskClass::MultiFileRefactor,
        TaskTier::Hard => TaskClass::ArchitectureAndDesign,
    }
}

/// Classifies an incoming `ToolCallContext` into the 13-class multi-domain taxonomy (`<0.5 ms`).
pub fn classify_task_class(ctx: &ToolCallContext, mode: RoutingMode) -> TaskClass {
    if ctx.file_path.as_deref().is_some_and(is_high_risk_path) {
        return TaskClass::ConcurrencyAndSecurity;
    }
    if let Some(ref cmd) = ctx.command {
        if is_destructive_or_force_git(cmd) || is_high_risk_command(cmd) {
            return TaskClass::ConcurrencyAndSecurity;
        }
    }
    if let Some(ref hint) = ctx.prompt_hint {
        let pc = classify_prompt_class(hint, ctx.affected_files);
        if pc.is_hard_cloud_only() || pc == TaskClass::AmbiguousDebugging {
            return pc;
        }
    }

    let tool = ctx.tool_name.trim().to_ascii_lowercase();
    let lines = effective_line_count(ctx);
    let hint = ctx.prompt_hint.as_deref().unwrap_or("");
    let has_hint = !hint.trim().is_empty();

    if is_zero_llm_tool(&tool) || is_search_or_list_tool(&tool) {
        return TaskClass::DeterministicZeroLlm;
    }
    if is_read_tool(&tool) {
        if ctx.is_small_targeted_read || !has_hint {
            return TaskClass::DeterministicZeroLlm;
        }
        let pc = classify_prompt_class(hint, ctx.affected_files.max(1));
        if pc == TaskClass::DeterministicZeroLlm
            && is_large_read_for_mode(lines, ctx.file_bytes.unwrap_or(0), mode)
        {
            return TaskClass::ScopedCodeRead;
        }
        return pc;
    }
    if matches!(
        tool.as_str(),
        "analyze_file" | "local_analyze_file" | "inspect_file" | "read_and_analyze" | "read_smart"
    ) {
        return if ctx.affected_files >= 2 {
            TaskClass::MultiFileRefactor
        } else if has_hint {
            classify_prompt_class(hint, 1)
        } else {
            TaskClass::ScopedCodeRead
        };
    }
    if matches!(
        tool.as_str(),
        "summarize" | "local_summarize" | "compact" | "compress_log"
    ) {
        return TaskClass::ContextCompression;
    }
    if matches!(tool.as_str(), "format" | "docstring") {
        return TaskClass::BoilerplateAndDocs;
    }
    if matches!(tool.as_str(), "local_ask" | "prompt" | "qa" | "math") {
        return if has_hint {
            classify_prompt_class(hint, ctx.affected_files)
        } else {
            TaskClass::RoutineMathAndQa
        };
    }
    if is_command_tool(&tool) {
        let cmd = ctx.command.as_deref().unwrap_or("");
        if is_deterministic_trivial_command(cmd) {
            return TaskClass::DeterministicZeroLlm;
        }
        if is_easy_command(cmd) {
            return TaskClass::BoilerplateAndDocs;
        }
        if is_verbose_build_or_test_command(cmd) {
            return TaskClass::TestAndLintLoop;
        }
        if has_hint {
            return classify_prompt_class(hint, ctx.affected_files);
        }
        return TaskClass::TestAndLintLoop;
    }
    if is_swarm_or_subagent_tool(&tool) {
        if has_hint {
            let pc = classify_prompt_class(hint, ctx.affected_files.max(1));
            if pc != TaskClass::DeterministicZeroLlm {
                return pc;
            }
        }
        return if ctx.affected_files >= 2 {
            TaskClass::MultiFileRefactor
        } else {
            TaskClass::LocalizedVerifiedEdit
        };
    }
    if is_write_or_edit_tool(&tool) {
        if ctx.affected_files >= 2 {
            return TaskClass::MultiFileRefactor;
        }
        if has_hint {
            let pc = classify_prompt_class(hint, 1);
            if matches!(
                pc,
                TaskClass::BoilerplateAndDocs
                    | TaskClass::TestAndLintLoop
                    | TaskClass::SingleFileReview
                    | TaskClass::MultiFileRefactor
            ) {
                return pc;
            }
        }
        return TaskClass::LocalizedVerifiedEdit;
    }

    if has_hint {
        classify_prompt_class(hint, ctx.affected_files)
    } else if ctx.affected_files >= 2 {
        TaskClass::MultiFileRefactor
    } else {
        TaskClass::LocalizedVerifiedEdit
    }
}

/// Estimates prompt and completion token demand for KV-cap & 4x output-weighting math.
fn estimate_token_demand(ctx: &ToolCallContext, class: TaskClass) -> (u32, u32) {
    let file_tokens = if let Some(b) = ctx.file_bytes {
        ((b as f64) / 3.6).ceil() as u32
    } else if let Some(lines) = ctx.file_lines {
        (lines as u32).saturating_mul(12)
    } else {
        0
    };
    let hint_tokens = ctx
        .prompt_hint
        .as_deref()
        .map(|s| ((s.len() as f64) / 3.6).ceil() as u32)
        .unwrap_or(0);
    let cmd_tokens = ctx
        .command
        .as_deref()
        .map(|s| ((s.len() as f64) / 3.6).ceil() as u32)
        .unwrap_or(0);

    let base_prompt: u32 = match class {
        TaskClass::DeterministicZeroLlm => 64,
        TaskClass::ContextCompression => 320,
        TaskClass::ScopedCodeRead => 400,
        TaskClass::BoilerplateAndDocs => 360,
        TaskClass::TestAndLintLoop => 480,
        TaskClass::LocalizedVerifiedEdit => 420,
        TaskClass::SingleFileReview => 500,
        TaskClass::RoutineMathAndQa => 240,
        TaskClass::MultiFileRefactor => 900,
        TaskClass::AmbiguousDebugging => 1000,
        TaskClass::ArchitectureAndDesign => 1100,
        TaskClass::ConcurrencyAndSecurity => 1000,
        TaskClass::FrontierMathAndReasoning => 600,
    };
    let multi_file_extra = (ctx.affected_files.saturating_sub(1) as u32).saturating_mul(280);
    let input_tokens = base_prompt
        .saturating_add(file_tokens)
        .saturating_add(hint_tokens)
        .saturating_add(cmd_tokens)
        .saturating_add(multi_file_extra);

    let output_tokens: u32 = match class {
        TaskClass::DeterministicZeroLlm => 32,
        TaskClass::ContextCompression => 220,
        TaskClass::ScopedCodeRead => 240,
        TaskClass::BoilerplateAndDocs => 450,
        TaskClass::TestAndLintLoop => 420,
        TaskClass::LocalizedVerifiedEdit => 360,
        TaskClass::SingleFileReview => 320,
        TaskClass::RoutineMathAndQa => 260,
        TaskClass::MultiFileRefactor => 750,
        TaskClass::AmbiguousDebugging => 700,
        TaskClass::ArchitectureAndDesign => 900,
        TaskClass::ConcurrencyAndSecurity => 800,
        TaskClass::FrontierMathAndReasoning => 900,
    };
    (input_tokens, output_tokens)
}

/// Extracts a `TaskFeatureVector` for diagnostic inspection or `decide_route_v2`.
pub fn extract_task_features(
    ctx: &ToolCallContext,
    mode: RoutingMode,
    profile: &ModelCapabilityProfile,
    health: &RuntimeHealth,
    graph_degree: Option<u32>,
) -> TaskFeatureVector {
    let task_class = classify_task_class(ctx, mode);
    let (estimated_input_tokens, estimated_output_tokens) = estimate_token_demand(ctx, task_class);
    let effective_kv_tokens = profile
        .effective_kv_tokens
        .min(health.live_slot_ctx_cap.filter(|&c| c > 0).unwrap_or(u32::MAX))
        .max(512);
    let kv_utilization = (f64::from(estimated_input_tokens) + f64::from(estimated_output_tokens))
        / f64::from(effective_kv_tokens);

    let is_routine_git = ctx
        .command
        .as_deref()
        .is_some_and(is_routine_git_push_or_commit);
    let is_hard_locked = task_class.is_hard_cloud_only()
        || ctx.file_path.as_deref().is_some_and(is_high_risk_path)
        || ctx
            .command
            .as_deref()
            .is_some_and(|c| is_high_risk_command(c) || is_destructive_or_force_git(c))
        || ctx
            .prompt_hint
            .as_deref()
            .is_some_and(has_hard_reasoning_keywords);

    TaskFeatureVector {
        task_class,
        legacy_tier: task_class.to_legacy_tier(),
        estimated_input_tokens,
        estimated_output_tokens,
        effective_kv_tokens,
        kv_utilization,
        affected_files: ctx.affected_files,
        graph_degree: graph_degree.unwrap_or(0),
        is_verifiable: task_class.is_verifiable(),
        is_routine_git,
        is_hard_locked,
    }
}

/// Adaptive 3-layer cascade router (`UniRoute` profile + `RouteLLM` closed-form `tau*(x, lambda)`
/// with 4x output weighting + `AutoMix` verifier uplift + KV cliff + blast-radius centrality +
/// 1-fail / 3-rule oscillation escalation + automatic local routine git push/commit).
pub fn decide_route_v2(
    cfg: &RoutingConfig,
    ctx: &ToolCallContext,
    profile: &ModelCapabilityProfile,
    health: &RuntimeHealth,
    tracker: Option<&EscalationTracker>,
    calibration: Option<&CalibrationStore>,
    graph_degree: Option<u32>,
) -> RouteDecision {
    let mode = cfg.mode;
    let feat = extract_task_features(ctx, mode, profile, health, graph_degree);
    let class = feat.task_class;
    let tier = class.to_legacy_tier();
    let lambda = resolve_lambda(cfg);
    let prior_p = profile.prior(class);

    // 1. Hard Safety Lock (Architecture, Security/Concurrency, Frontier Math/PhD Reasoning,
    //    High-Risk Paths, Destructive/Force Git) -> Cloud + Allow unconditionally.
    if feat.is_hard_locked {
        return RouteDecision {
            mode,
            tier: TaskTier::Hard,
            target: RouteTarget::Cloud,
            hook_action: HookAction::Allow,
            recommended_tool: None,
            reason: format!(
                "Hard safety lock: '{}' must execute on Cloud frontier model.",
                class.as_str()
            ),
            escalated: false,
            explain: Some(RouteExplanation {
                task_class: class,
                prior_p,
                posterior_mu: prior_p,
                posterior_lcb: prior_p,
                calibration_observations: 0,
                kv_utilization: feat.kv_utilization,
                kv_penalty: 0.0,
                blast_penalty: 0.0,
                verifier_uplift: 0.0,
                effective_p: 0.0,
                lambda,
                tau_star: 1.0,
                expected_utility: -1.0,
                effective_kv_tokens: feat.effective_kv_tokens,
                oscillation_reason: None,
                hard_safety_locked: true,
                routine_git_local: false,
            }),
        };
    }

    // 2. 1-Fail Escalation & 3-Rule Oscillation Lock -> Cloud + Allow (`escalated: true`)
    if ctx.is_retry_or_escalated {
        return RouteDecision {
            mode,
            tier,
            target: RouteTarget::Cloud,
            hook_action: HookAction::Allow,
            recommended_tool: None,
            reason: "Auto-escalated to Cloud (retry or previously escalated call).".to_string(),
            escalated: true,
            explain: Some(RouteExplanation {
                task_class: class,
                prior_p,
                posterior_mu: prior_p,
                posterior_lcb: prior_p,
                calibration_observations: 0,
                kv_utilization: feat.kv_utilization,
                kv_penalty: 0.0,
                blast_penalty: 0.0,
                verifier_uplift: 0.0,
                effective_p: 0.0,
                lambda,
                tau_star: 1.0,
                expected_utility: -1.0,
                effective_kv_tokens: feat.effective_kv_tokens,
                oscillation_reason: None,
                hard_safety_locked: false,
                routine_git_local: false,
            }),
        };
    }

    if let Some(t) = tracker {
        if cfg.auto_escalate_on_failure || cfg.oscillation_guard_enabled {
            let chat = ctx.chat_id.as_deref().unwrap_or("global");
            let key = derive_escalation_key(ctx);
            let now = Utc::now();
            let (is_escalated, osc_reason_opt) =
                t.check_escalation_and_oscillation_at(chat, &key, cfg.max_local_retries, now);
            if cfg.auto_escalate_on_failure && is_escalated {
                return RouteDecision {
                    mode,
                    tier,
                    target: RouteTarget::Cloud,
                    hook_action: HookAction::Allow,
                    recommended_tool: None,
                    reason: format!(
                        "Auto-escalated to Cloud after >= {} local failure(s) for '{key}'.",
                        cfg.max_local_retries.max(1)
                    ),
                    escalated: true,
                    explain: Some(RouteExplanation {
                        task_class: class,
                        prior_p,
                        posterior_mu: prior_p,
                        posterior_lcb: prior_p,
                        calibration_observations: 0,
                        kv_utilization: feat.kv_utilization,
                        kv_penalty: 0.0,
                        blast_penalty: 0.0,
                        verifier_uplift: 0.0,
                        effective_p: 0.0,
                        lambda,
                        tau_star: 1.0,
                        expected_utility: -1.0,
                        effective_kv_tokens: feat.effective_kv_tokens,
                        oscillation_reason: None,
                        hard_safety_locked: false,
                        routine_git_local: false,
                    }),
                };
            }
            if cfg.oscillation_guard_enabled {
                if let Some(osc_reason) = osc_reason_opt {
                    return RouteDecision {
                        mode,
                        tier,
                        target: RouteTarget::Cloud,
                        hook_action: HookAction::Allow,
                        recommended_tool: None,
                        reason: format!(
                            "Oscillation guard ({osc_reason}) escalated '{key}' to Cloud."
                        ),
                        escalated: true,
                        explain: Some(RouteExplanation {
                            task_class: class,
                            prior_p,
                            posterior_mu: prior_p,
                            posterior_lcb: prior_p,
                            calibration_observations: 0,
                            kv_utilization: feat.kv_utilization,
                            kv_penalty: 0.0,
                            blast_penalty: 0.0,
                            verifier_uplift: 0.0,
                            effective_p: 0.0,
                            lambda,
                            tau_star: 1.0,
                            expected_utility: -1.0,
                            effective_kv_tokens: feat.effective_kv_tokens,
                            oscillation_reason: Some(osc_reason),
                            hard_safety_locked: false,
                            routine_git_local: false,
                        }),
                    };
                }
            }
        }
    }

    // 3. Automatic Routine Non-Force Git Local Rule (ALL modes: Low, Medium, Aggressive)
    if feat.is_routine_git {
        let cmd = ctx.command.as_deref().unwrap_or("");
        let zero_llm_git = is_git_zero_llm_only(cmd);
        let target = if zero_llm_git || !health.gpu_available() {
            RouteTarget::LocalZeroLlm
        } else {
            RouteTarget::LocalGpu
        };
        let hook_action = match mode {
            RoutingMode::Low => HookAction::SoftHint,
            RoutingMode::Medium | RoutingMode::Aggressive => HookAction::RedirectLocal,
        };
        return RouteDecision {
            mode,
            tier: if zero_llm_git {
                TaskTier::Trivial
            } else {
                TaskTier::Easy
            },
            target,
            hook_action,
            recommended_tool: Some("local_execute(mode=\"git\")".to_string()),
            reason: format!(
                "Routine non-force git command routed automatically to Local ({target:?}) across all modes."
            ),
            escalated: false,
            explain: Some(RouteExplanation {
                task_class: TaskClass::DeterministicZeroLlm,
                prior_p: 0.99,
                posterior_mu: 0.99,
                posterior_lcb: 0.99,
                calibration_observations: 0,
                kv_utilization: feat.kv_utilization,
                kv_penalty: 0.0,
                blast_penalty: 0.0,
                verifier_uplift: 0.0,
                effective_p: 0.99,
                lambda,
                tau_star: 0.0,
                expected_utility: 1.0,
                effective_kv_tokens: feat.effective_kv_tokens,
                oscillation_reason: None,
                hard_safety_locked: false,
                routine_git_local: true,
            }),
        };
    }

    // 4. Deterministic 0-LLM Bypass (works 100% offline!)
    if class == TaskClass::DeterministicZeroLlm {
        if !cfg.zero_llm_always_on {
            return RouteDecision {
                mode,
                tier: TaskTier::Trivial,
                target: RouteTarget::Cloud,
                hook_action: HookAction::Allow,
                recommended_tool: None,
                reason: "Zero-LLM local routing disabled by config.".to_string(),
                escalated: false,
                explain: Some(RouteExplanation {
                    task_class: class,
                    prior_p: 0.99,
                    posterior_mu: 0.99,
                    posterior_lcb: 0.99,
                    calibration_observations: 0,
                    kv_utilization: feat.kv_utilization,
                    kv_penalty: 0.0,
                    blast_penalty: 0.0,
                    verifier_uplift: 0.0,
                    effective_p: 0.99,
                    lambda,
                    tau_star: 0.0,
                    expected_utility: 0.0,
                    effective_kv_tokens: feat.effective_kv_tokens,
                    oscillation_reason: None,
                    hard_safety_locked: false,
                    routine_git_local: false,
                }),
            };
        }
        let mut dec = decide_route_for_tier(cfg, TaskTier::Trivial, ctx, health, None);
        dec.explain = Some(RouteExplanation {
            task_class: class,
            prior_p: 0.99,
            posterior_mu: 0.99,
            posterior_lcb: 0.99,
            calibration_observations: 0,
            kv_utilization: feat.kv_utilization,
            kv_penalty: 0.0,
            blast_penalty: 0.0,
            verifier_uplift: 0.0,
            effective_p: 0.99,
            lambda,
            tau_star: 0.0,
            expected_utility: 1.0,
            effective_kv_tokens: feat.effective_kv_tokens,
            oscillation_reason: None,
            hard_safety_locked: false,
            routine_git_local: false,
        });
        return dec;
    }

    // 5. Calibration Posterior + Smooth Quadratic KV Penalty + Graph Blast-Radius Penalty + AutoMix Uplift
    let (posterior_mu, posterior_lcb, calibration_observations) = if cfg.calibration_enabled {
        if let Some(cal) = calibration {
            cal.posterior_mean_and_lcb(&profile.model_fingerprint, class, prior_p, DEFAULT_LCB_Z)
        } else {
            (prior_p, prior_p, 0)
        }
    } else {
        (prior_p, prior_p, 0)
    };
    let base_p = if calibration_observations >= 3 {
        0.5 * posterior_mu + 0.5 * posterior_lcb
    } else {
        posterior_mu
    };

    let safe_kv_fraction = f64::from(cfg.safe_kv_percent.clamp(50, 95)) / 100.0;
    let u = feat.kv_utilization;

    // 4x output-to-input cloud token weighting (omega_out = 4.0)
    const OMEGA_OUT: f64 = 4.0;
    let cloud_equiv =
        f64::from(feat.estimated_input_tokens) + OMEGA_OUT * f64::from(feat.estimated_output_tokens);
    let output_share =
        (OMEGA_OUT * f64::from(feat.estimated_output_tokens)) / cloud_equiv.max(1.0);
    let s_save = 0.65 + 0.20 * output_share;
    let q_pen = 1.35;
    let tau_star = (lambda * q_pen) / (lambda * q_pen + s_save);

    // Hard fail-open when GPU unavailable OR KV utilization > safe_kv_fraction
    if !health.gpu_available() {
        let why = health
            .unavailable_reason()
            .unwrap_or("local GPU unavailable");
        return RouteDecision {
            mode,
            tier,
            target: RouteTarget::Cloud,
            hook_action: HookAction::Allow,
            recommended_tool: None,
            reason: format!("Fail-open to Cloud: {why}."),
            escalated: false,
            explain: Some(RouteExplanation {
                task_class: class,
                prior_p,
                posterior_mu,
                posterior_lcb,
                calibration_observations,
                kv_utilization: u,
                kv_penalty: 0.0,
                blast_penalty: 0.0,
                verifier_uplift: 0.0,
                effective_p: 0.0,
                lambda,
                tau_star,
                expected_utility: -1.0,
                effective_kv_tokens: feat.effective_kv_tokens,
                oscillation_reason: None,
                hard_safety_locked: false,
                routine_git_local: false,
            }),
        };
    }

    if u > safe_kv_fraction {
        return RouteDecision {
            mode,
            tier,
            target: RouteTarget::Cloud,
            hook_action: HookAction::Allow,
            recommended_tool: None,
            reason: format!(
                "Fail-open to Cloud: KV utilization {:.0}% exceeds safe cap {:.0}% (slot={} tok).",
                u * 100.0,
                safe_kv_fraction * 100.0,
                feat.effective_kv_tokens
            ),
            escalated: false,
            explain: Some(RouteExplanation {
                task_class: class,
                prior_p,
                posterior_mu,
                posterior_lcb,
                calibration_observations,
                kv_utilization: u,
                kv_penalty: 1.0,
                blast_penalty: 0.0,
                verifier_uplift: 0.0,
                effective_p: 0.0,
                lambda,
                tau_star,
                expected_utility: -1.0,
                effective_kv_tokens: feat.effective_kv_tokens,
                oscillation_reason: None,
                hard_safety_locked: false,
                routine_git_local: false,
            }),
        };
    }

    let kv_penalty = if u <= 0.50 {
        0.0
    } else {
        let r = ((u - 0.50) / (safe_kv_fraction - 0.50).max(0.05)).clamp(0.0, 1.0);
        0.25 * r * r
    };

    let f_files = feat.affected_files.max(1) as f64;
    let d_g = f64::from(feat.graph_degree);
    let blast_penalty = (0.04 * (f_files - 1.0).max(0.0).ln_1p() + 0.03 * (d_g / 10.0).ln_1p())
        .min(0.28);

    let verifier_uplift = if feat.is_verifiable {
        0.06 * (1.0 - base_p)
    } else {
        0.0
    };

    let effective_p = (base_p + verifier_uplift - kv_penalty - blast_penalty).clamp(0.01, 0.99);
    let expected_utility = effective_p * s_save - (1.0 - effective_p) * lambda * q_pen;
    let route_local = effective_p >= tau_star && expected_utility >= 0.0;

    let explain = RouteExplanation {
        task_class: class,
        prior_p,
        posterior_mu,
        posterior_lcb,
        calibration_observations,
        kv_utilization: u,
        kv_penalty,
        blast_penalty,
        verifier_uplift,
        effective_p,
        lambda,
        tau_star,
        expected_utility,
        effective_kv_tokens: feat.effective_kv_tokens,
        oscillation_reason: None,
        hard_safety_locked: false,
        routine_git_local: false,
    };

    if !route_local {
        return RouteDecision {
            mode,
            tier,
            target: RouteTarget::Cloud,
            hook_action: HookAction::Allow,
            recommended_tool: None,
            reason: format!(
                "RouteLLM v2 keeps '{}' on Cloud (p_eff={:.3} < tau*={:.3}, lambda={:.2}).",
                class.as_str(),
                effective_p,
                tau_star,
                lambda
            ),
            escalated: false,
            explain: Some(explain),
        };
    }

    let rec = recommend_local_gpu_tool(ctx, tier);
    let hook_action = match mode {
        RoutingMode::Low => HookAction::SoftHint,
        RoutingMode::Medium => {
            if is_narrow_surgical_edit(ctx) {
                HookAction::SoftHint
            } else if is_wasteful_medium_redirect(ctx) {
                HookAction::RedirectLocal
            } else {
                HookAction::SoftHint
            }
        }
        RoutingMode::Aggressive => {
            if is_tiny_surgical_edit(ctx) {
                HookAction::SoftHint
            } else {
                HookAction::RedirectLocal
            }
        }
    };

    RouteDecision {
        mode,
        tier,
        target: RouteTarget::LocalGpu,
        hook_action,
        recommended_tool: rec,
        reason: format!(
            "RouteLLM v2 routes '{}' to Local GPU (p_eff={:.3} >= tau*={:.3}, lambda={:.2}).",
            class.as_str(),
            effective_p,
            tau_star,
            lambda
        ),
        escalated: false,
        explain: Some(explain),
    }
}

// ============================================================================
// Internal Signal Helpers
// ============================================================================

fn split_identifier_tokens(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut prev_is_lower = false;

    for ch in input.chars() {
        if !ch.is_ascii_alphanumeric() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            prev_is_lower = false;
            continue;
        }
        if prev_is_lower && ch.is_ascii_uppercase() && !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
        prev_is_lower = ch.is_ascii_lowercase();
        cur.push(ch.to_ascii_lowercase());
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn effective_line_count(ctx: &ToolCallContext) -> usize {
    if let Some(lines) = ctx.file_lines {
        return lines;
    }
    if let Some(bytes) = ctx.file_bytes {
        return (bytes / 45) as usize;
    }
    0
}

fn is_large_read_for_mode(lines: usize, bytes: u64, mode: RoutingMode) -> bool {
    match mode {
        RoutingMode::Low => lines > 500 || bytes > 262_144,
        RoutingMode::Medium => lines > 180 || bytes > 98_304,
        RoutingMode::Aggressive => lines > 100 || bytes > 49_152,
    }
}

fn is_zero_llm_tool(tool: &str) -> bool {
    matches!(
        tool,
        "local_file_skeleton"
            | "local_repomap"
            | "local_search"
            | "local_patch_file"
            | "local_git_context"
            | "local_diff_summary"
            | "graphify"
            | "graphify_query"
            | "graphify_explain"
            | "graphify_path"
            | "skeleton"
            | "repomap"
            | "view_file_outline"
            | "view_code_item"
    )
}

fn is_search_or_list_tool(tool: &str) -> bool {
    matches!(
        tool,
        "grep_search"
            | "grep"
            | "ripgrep"
            | "rg"
            | "search_files"
            | "find_by_name"
            | "glob"
            | "list_dir"
            | "ls"
            | "git_status"
            | "git_diff"
    )
}

fn is_read_tool(tool: &str) -> bool {
    matches!(
        tool,
        "read_file" | "view_file" | "read" | "file_read" | "cat" | "get_file_contents"
    )
}

fn is_read_tool_ctx(ctx: &ToolCallContext) -> bool {
    let tool = ctx.tool_name.trim().to_ascii_lowercase();
    if is_read_tool(&tool) {
        return true;
    }
    if is_command_tool(&tool) {
        if let Some(ref cmd) = ctx.command {
            let c = cmd.trim().to_ascii_lowercase();
            return c.starts_with("cat ")
                || c.starts_with("type ")
                || c.starts_with("get-content ");
        }
    }
    false
}

fn is_command_tool(tool: &str) -> bool {
    matches!(
        tool,
        "run_command" | "bash" | "powershell" | "terminal" | "exec" | "shell" | "command"
    )
}

fn is_write_or_edit_tool(tool: &str) -> bool {
    matches!(
        tool,
        "write_file"
            | "write_to_file"
            | "write"
            | "create_file"
            | "edit_file"
            | "edit"
            | "replace_file_content"
            | "multi_replace_file_content"
            | "apply_patch"
    )
}

fn is_swarm_or_subagent_tool(tool: &str) -> bool {
    matches!(
        tool,
        "agent" | "task" | "invoke_subagent" | "spawn_agent" | "swarm" | "local_swarm" | "subagent"
    )
}

fn is_high_risk_command(cmd: &str) -> bool {
    let lower = cmd.trim().to_ascii_lowercase();
    if is_destructive_or_force_git(&lower) || has_hard_reasoning_keywords(&lower) {
        return true;
    }
    const HIGH_RISK_CMD_PATTERNS: &[&str] = &[
        "prisma migrate",
        "diesel migration",
        "sqlx migrate",
        "alembic upgrade",
        "alembic downgrade",
        "ef migrations",
        "openssl ",
        "ssh-keygen",
        "gpg ",
        "certutil",
        "iptables",
        "vault ",
    ];
    if HIGH_RISK_CMD_PATTERNS.iter().any(|p| lower.contains(p)) {
        return true;
    }
    for word in cmd.split_whitespace() {
        let trimmed = word.trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
        if (trimmed.contains('/') || trimmed.contains('\\')) && is_high_risk_path(trimmed) {
            return true;
        }
    }
    false
}

fn is_deterministic_trivial_command(cmd: &str) -> bool {
    let lower = cmd.trim().to_ascii_lowercase();
    lower.starts_with("git status")
        || lower.starts_with("git diff")
        || lower.starts_with("git log")
        || lower.starts_with("git branch")
        || lower.starts_with("git rev-parse")
        || lower.starts_with("ls")
        || lower.starts_with("dir ")
        || lower == "dir"
        || lower.starts_with("get-childitem")
        || lower.starts_with("pwd")
        || lower.starts_with("which ")
        || lower.starts_with("where ")
        || lower.starts_with("wc ")
        || lower.starts_with("grep ")
        || lower.starts_with("rg ")
        || lower.starts_with("select-string ")
        || lower.starts_with("cat ")
        || lower.starts_with("get-content ")
}

fn is_easy_command(cmd: &str) -> bool {
    let lower = cmd.trim().to_ascii_lowercase();
    lower.starts_with("rustfmt")
        || lower.starts_with("cargo fmt")
        || lower.starts_with("prettier")
        || lower.starts_with("npx prettier")
        || lower.starts_with("black ")
        || lower.starts_with("gofmt")
        || lower.starts_with("jq ")
}

fn is_verbose_build_or_test_command(cmd: &str) -> bool {
    let lower = cmd.trim().to_ascii_lowercase();
    const VERBOSE_PREFIXES: &[&str] = &[
        "cargo test",
        "cargo build",
        "cargo check",
        "cargo clippy",
        "dotnet test",
        "dotnet build",
        "npm test",
        "npm run build",
        "npm run test",
        "pnpm test",
        "pnpm build",
        "yarn test",
        "pytest",
        "go test",
        "go build",
        "jest",
        "vitest",
        "mvn test",
        "gradle test",
        "make",
        "tsc",
        "eslint",
        "ruff",
        "node --test",
    ];
    VERBOSE_PREFIXES
        .iter()
        .any(|p| lower.starts_with(p) || lower.contains(&format!("; {p}")))
}

fn is_raw_grep_dump(ctx: &ToolCallContext) -> bool {
    let tool = ctx.tool_name.trim().to_ascii_lowercase();
    if matches!(tool.as_str(), "grep_search" | "grep" | "ripgrep" | "rg" | "search_files") {
        return !ctx.is_small_targeted_read;
    }
    if is_command_tool(&tool) {
        if let Some(ref cmd) = ctx.command {
            let c = cmd.trim().to_ascii_lowercase();
            return c.starts_with("grep ")
                || c.starts_with("rg ")
                || c.starts_with("select-string ");
        }
    }
    false
}

fn is_narrow_surgical_edit(ctx: &ToolCallContext) -> bool {
    let tool = ctx.tool_name.trim().to_ascii_lowercase();
    if !matches!(
        tool.as_str(),
        "edit_file" | "edit" | "replace_file_content" | "multi_replace_file_content" | "apply_patch"
    ) {
        return false;
    }
    let lines = effective_line_count(ctx);
    let bytes = ctx.file_bytes.unwrap_or(0);
    ctx.affected_files <= 1 && lines <= 80 && bytes <= 4096
}

fn is_tiny_surgical_edit(ctx: &ToolCallContext) -> bool {
    let tool = ctx.tool_name.trim().to_ascii_lowercase();
    if !matches!(
        tool.as_str(),
        "edit_file" | "edit" | "replace_file_content" | "apply_patch"
    ) {
        return false;
    }
    let lines = effective_line_count(ctx);
    let bytes = ctx.file_bytes.unwrap_or(0);
    ctx.affected_files <= 1 && lines <= 30 && bytes <= 1536
}

fn is_wasteful_medium_redirect(ctx: &ToolCallContext) -> bool {
    let tool = ctx.tool_name.trim().to_ascii_lowercase();
    let lines = effective_line_count(ctx);
    let bytes = ctx.file_bytes.unwrap_or(0);

    // 1. Raw verbose build/test/log command dumps
    if is_command_tool(&tool) {
        if let Some(ref cmd) = ctx.command {
            if is_verbose_build_or_test_command(cmd) {
                return true;
            }
        }
    }
    // 2. Subagent / swarm fan-outs
    if is_swarm_or_subagent_tool(&tool) {
        return true;
    }
    // 3. Oversized writes (>80 lines or >4KB)
    if matches!(tool.as_str(), "write_file" | "write_to_file" | "write" | "create_file")
        && (lines > 80 || bytes > 4096)
    {
        return true;
    }
    // 4. Large file analysis (>180 lines)
    if (is_read_tool(&tool) || matches!(tool.as_str(), "analyze_file" | "inspect_file"))
        && (lines > 180 || bytes > 98_304)
    {
        return true;
    }
    false
}

fn recommend_zero_llm_tool(ctx: &ToolCallContext) -> Option<String> {
    let tool = ctx.tool_name.trim().to_ascii_lowercase();
    if is_zero_llm_tool(&tool) {
        return Some(canonicalize_tool_name(&tool));
    }
    if is_read_tool_ctx(ctx) {
        return Some("local_analyze(mode=\"skeleton\")".to_string());
    }
    if is_search_or_list_tool(&tool) || is_raw_grep_dump(ctx) {
        if tool == "git_diff" {
            return Some("local_analyze(mode=\"diff\")".to_string());
        }
        return Some("local_analyze(mode=\"search\")".to_string());
    }
    if is_command_tool(&tool) {
        if let Some(ref cmd) = ctx.command {
            let c = cmd.trim().to_ascii_lowercase();
            if c.starts_with("git diff") {
                return Some("local_analyze(mode=\"diff\")".to_string());
            }
            if c.starts_with("git ") {
                return Some("local_execute(mode=\"git\")".to_string());
            }
        }
    }
    Some("local_analyze(mode=\"repomap\")".to_string())
}

fn canonicalize_tool_name(tool: &str) -> String {
    match tool {
        "local_file_skeleton" | "skeleton" => "local_analyze(mode=\"skeleton\")".to_string(),
        "local_analyze_file" => "local_analyze(mode=\"read_smart\")".to_string(),
        "local_write_file" => "local_execute(mode=\"write_file\")".to_string(),
        "local_edit_file" => "local_execute(mode=\"edit_file\")".to_string(),
        "local_triage" | "local_exec" => "local_execute(mode=\"run_triage\")".to_string(),
        "local_ask" => "local_analyze(mode=\"prompt\")".to_string(),
        "local_search" => "local_analyze(mode=\"search\")".to_string(),
        "local_diff" | "local_diff_summary" => "local_analyze(mode=\"diff\")".to_string(),
        "local_repomap" | "repomap" => "local_analyze(mode=\"repomap\")".to_string(),
        "local_git_context" => "local_execute(mode=\"git\")".to_string(),
        "local_patch_file" => "local_execute(mode=\"apply_patch\")".to_string(),
        "local_swarm" => "local_agent(action=\"start\")".to_string(),
        other => other.to_string(),
    }
}

fn recommend_local_gpu_tool(ctx: &ToolCallContext, tier: TaskTier) -> Option<String> {
    let tool = ctx.tool_name.trim().to_ascii_lowercase();
    if is_command_tool(&tool) {
        if ctx
            .command
            .as_deref()
            .is_some_and(is_routine_git_push_or_commit)
        {
            return Some("local_execute(mode=\"git\")".to_string());
        }
        return Some("local_execute(mode=\"run_triage\")".to_string());
    }
    if is_swarm_or_subagent_tool(&tool) || tier == TaskTier::Complex {
        return Some("local_agent(action=\"start\")".to_string());
    }
    if matches!(
        tool.as_str(),
        "edit_file" | "edit" | "replace_file_content" | "multi_replace_file_content" | "apply_patch"
    ) {
        return Some("local_execute(mode=\"edit_file\")".to_string());
    }
    if is_write_or_edit_tool(&tool) {
        return Some("local_execute(mode=\"write_file\")".to_string());
    }
    if is_read_tool(&tool) || matches!(tool.as_str(), "analyze_file" | "inspect_file") {
        return Some("local_analyze(mode=\"read_smart\")".to_string());
    }
    Some(match tier {
        TaskTier::Easy => "local_analyze(mode=\"prompt\")".to_string(),
        TaskTier::Routine => "local_execute(mode=\"run_triage\")".to_string(),
        TaskTier::Complex => "local_agent(action=\"start\")".to_string(),
        _ => "local_analyze(mode=\"prompt\")".to_string(),
    })
}

#[cfg(test)]
mod a09_tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn escalation_is_escalated_is_read_only_and_never_clobbers_newer_entries() {
        let tmp = TempDir::new().unwrap();
        let tracker = EscalationTracker::new(tmp.path());
        let t0 = Utc::now();

        tracker.record_local_failure_at("chat-1", "a.rs", t0);
        // Simulate an expiry read in the future: MUST NOT delete or overwrite entries on disk
        let expired_time = t0 + Duration::seconds(DEFAULT_ESCALATION_TTL_SECS + 10);
        assert!(!tracker.is_escalated_with_threshold("chat-1", "a.rs", 1, expired_time));

        // Reading at t0 + 10s still observes the un-clobbered entry
        assert!(tracker.is_escalated_with_threshold("chat-1", "a.rs", 1, t0 + Duration::seconds(10)));

        // Single-lookup check_escalation_and_oscillation_at checks both
        let (esc, osc) = tracker.check_escalation_and_oscillation_at(
            "chat-1",
            "a.rs",
            1,
            t0 + Duration::seconds(10),
        );
        assert!(esc);
        assert!(osc.is_none());
    }
}
