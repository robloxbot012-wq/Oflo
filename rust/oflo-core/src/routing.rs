use crate::config::write_atomic;
use crate::models::{RoutingConfig, RoutingMode};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const DEFAULT_ESCALATION_TTL_SECS: i64 = 600;
const ESCALATION_FILE_NAME: &str = "routing-escalations.json";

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

/// Live local inference health snapshot used for automatic fail-open safety.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeHealth {
    pub gpu_online: bool,
    pub training_active: bool,
    pub free_slots: usize,
    pub circuit_open: bool,
}

impl Default for RuntimeHealth {
    fn default() -> Self {
        Self {
            gpu_online: true,
            training_active: false,
            free_slots: 4,
            circuit_open: false,
        }
    }
}

impl RuntimeHealth {
    pub fn gpu_available(&self) -> bool {
        self.gpu_online && !self.training_active && !self.circuit_open
    }

    pub fn unavailable_reason(&self) -> Option<&'static str> {
        if self.training_active {
            Some("local GPU busy with active LoRA training")
        } else if self.circuit_open {
            Some("local inference circuit breaker is open")
        } else if !self.gpu_online {
            Some("local GPU inference endpoint is offline")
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

/// Structured routing outcome consumed by `jstack-fast`, `oflo-mcp`, and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
}

/// File-backed failure escalation tracker (`<stateDir>/routing-escalations.json`) with 10-minute
/// default TTL so repeated local failures automatically pass straight to `Cloud` with zero retry loops.
pub struct EscalationTracker {
    gate: Mutex<()>,
    file_path: PathBuf,
    ttl_secs: i64,
    max_local_retries: u8,
}

impl EscalationTracker {
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        let dir = state_dir.into();
        Self {
            gate: Mutex::new(()),
            file_path: dir.join(ESCALATION_FILE_NAME),
            ttl_secs: DEFAULT_ESCALATION_TTL_SECS,
            max_local_retries: 1,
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

    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    pub fn record_local_failure(&self, chat_id: &str, key: &str) -> u32 {
        self.record_local_failure_at(chat_id, key, Utc::now())
    }

    pub fn record_local_failure_at(&self, chat_id: &str, key: &str, now: DateTime<Utc>) -> u32 {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let mut store = self.load_unlocked();
        prune_entries(&mut store, now);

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
    }

    pub fn is_escalated(&self, chat_id: &str, key: &str) -> bool {
        self.is_escalated_with_threshold(chat_id, key, self.max_local_retries, Utc::now())
    }

    pub fn is_escalated_at(&self, chat_id: &str, key: &str, now: DateTime<Utc>) -> bool {
        self.is_escalated_with_threshold(chat_id, key, self.max_local_retries, now)
    }

    pub fn is_escalated_with_threshold(
        &self,
        chat_id: &str,
        key: &str,
        max_local_retries: u8,
        now: DateTime<Utc>,
    ) -> bool {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let mut store = self.load_unlocked();
        let before = store.entries.len();
        prune_entries(&mut store, now);
        if store.entries.len() != before {
            self.save_unlocked(&store);
        }

        let composite = make_escalation_composite_key(chat_id, key);
        let threshold = u32::from(max_local_retries.max(1));
        store
            .entries
            .get(&composite)
            .is_some_and(|e| e.expires_at_utc > now && e.failures >= threshold)
    }

    pub fn clear(&self, chat_id: &str, key: &str) {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let mut store = self.load_unlocked();
        let composite = make_escalation_composite_key(chat_id, key);
        if store.entries.remove(&composite).is_some() {
            self.save_unlocked(&store);
        }
    }

    pub fn prune_expired(&self, now: DateTime<Utc>) -> usize {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let mut store = self.load_unlocked();
        let before = store.entries.len();
        prune_entries(&mut store, now);
        let removed = before.saturating_sub(store.entries.len());
        if removed > 0 {
            self.save_unlocked(&store);
        }
        removed
    }

    fn load_unlocked(&self) -> EscalationStoreFile {
        fs::read_to_string(&self.file_path)
            .ok()
            .and_then(|raw| serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok())
            .unwrap_or_default()
    }

    fn save_unlocked(&self, store: &EscalationStoreFile) {
        if let Ok(json) = serde_json::to_string_pretty(store) {
            let _ = write_atomic(&self.file_path, &(json + "\n"));
        }
    }
}

fn prune_entries(store: &mut EscalationStoreFile, now: DateTime<Utc>) {
    store.entries.retain(|_, v| v.expires_at_utc > now);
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
                    Some("local_file_skeleton".to_string()),
                    format!(
                        "Low mode soft-hint: blind giant read ({lines} lines > 500); consider 0-LLM local_file_skeleton."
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
                        Some("local_file_skeleton".to_string()),
                        "Medium mode allows narrow targeted read slice (<=120 lines).".to_string(),
                    )
                } else if lines > 200 || bytes > 131_072 {
                    (
                        HookAction::RedirectLocal,
                        Some("local_file_skeleton".to_string()),
                        format!(
                            "Medium mode redirects blind large read ({lines} lines > 200) to 0-LLM local_file_skeleton."
                        ),
                    )
                } else {
                    (
                        HookAction::SoftHint,
                        Some("local_file_skeleton".to_string()),
                        format!(
                            "Medium mode soft-hint: read ({lines} lines) can use 0-LLM local_file_skeleton first."
                        ),
                    )
                }
            } else if is_raw_grep_dump(ctx) {
                (
                    HookAction::RedirectLocal,
                    Some("local_search".to_string()),
                    "Medium mode redirects raw grep dump to 0-LLM local_search.".to_string(),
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
                        Some("local_file_skeleton".to_string()),
                        "Aggressive mode allows narrow targeted read slice (<=100 lines)."
                            .to_string(),
                    )
                } else {
                    (
                        HookAction::RedirectLocal,
                        Some("local_file_skeleton".to_string()),
                        format!(
                            "Aggressive mode redirects blind read ({lines} lines > 100) to 0-LLM local_file_skeleton."
                        ),
                    )
                }
            } else if is_raw_grep_dump(ctx) {
                (
                    HookAction::RedirectLocal,
                    Some("local_search".to_string()),
                    "Aggressive mode redirects raw grep dump to 0-LLM local_search.".to_string(),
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
    if has_hard_reasoning_keywords(&lower) {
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
        return Some(tool);
    }
    if is_read_tool_ctx(ctx) {
        return Some("local_file_skeleton".to_string());
    }
    if is_search_or_list_tool(&tool) || is_raw_grep_dump(ctx) {
        return Some("local_search".to_string());
    }
    if is_command_tool(&tool) {
        if let Some(ref cmd) = ctx.command {
            let c = cmd.trim().to_ascii_lowercase();
            if c.starts_with("git ") {
                return Some("local_git_context".to_string());
            }
        }
    }
    Some("local_repomap".to_string())
}

fn recommend_local_gpu_tool(ctx: &ToolCallContext, tier: TaskTier) -> Option<String> {
    let tool = ctx.tool_name.trim().to_ascii_lowercase();
    if is_command_tool(&tool) {
        return Some("local_exec".to_string());
    }
    if is_swarm_or_subagent_tool(&tool) || tier == TaskTier::Complex {
        return Some("local_swarm".to_string());
    }
    if is_write_or_edit_tool(&tool) {
        return Some("local_write_file".to_string());
    }
    if is_read_tool(&tool) || matches!(tool.as_str(), "analyze_file" | "inspect_file") {
        return Some("local_analyze_file".to_string());
    }
    Some(match tier {
        TaskTier::Easy => "local_ask".to_string(),
        TaskTier::Routine => "local_triage".to_string(),
        TaskTier::Complex => "local_swarm".to_string(),
        _ => "local_ask".to_string(),
    })
}
