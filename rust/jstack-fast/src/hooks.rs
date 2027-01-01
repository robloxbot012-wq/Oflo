use crate::dialect::{
    arg_val, command_of, emit_allow, emit_allow_hint, emit_deny, emit_rewrite_input,
    emit_rewrite_output, find_jstack_root, output_text, parse_apply_patch, parse_normalized_event,
    read_stdin_all, session_key, HostId, NormalizedEvent,
};
use crate::runtime::{
    build_live_runtime_health_and_status, check_and_record_optout, file_mtime_ms,
    get_guard_bypass_reason, is_test_isolated, jexec_script_path,
    load_model_capability_profile, load_routing_config, local_git_script_path, log_hook_block,
    now_unix_ms, resolve_node_exe, resolve_state_dir, runtime_health_from_status, RouterStatusFast,
};
use chrono::{DateTime, Utc};
use memchr::memchr_iter;
use oflo_core::{
    classify_swarm_brief, decide_route_v2, derive_escalation_key, is_destructive_or_force_git,
    is_git_zero_llm_only, is_high_risk_path, is_routine_git_push_or_commit, is_sensitive_write_path,
    write_atomic_file,
    CalibrationStore, EscalationTracker, GraphCueReader, HookAction, ModelCapabilityProfile,
    RouteDecision, RouteTarget, RoutingConfig, RoutingMode, RuntimeHealth, SwarmTaskClass,
    TaskClass, TaskTier, ToolCallContext,
};
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const MAX_FULL_LINES: usize = 150;
const MAX_RANGE_LINES: usize = 120;
const AGG_FULL_LINES: usize = 100;
const AGG_RANGE_LINES: usize = 100;
const MAX_FILE_BYTES: u64 = 512 * 1024;
const LAST_CALL_TTL_MS: i64 = 15 * 60 * 1000;
const MAX_UNASSISTED_NARROW_READS: u64 = 2;
const LARGE_WRITE_CAP_LINES: usize = 80;
const AGG_WRITE_TINY_LINES: usize = 30;
const AGG_WRITE_TINY_BYTES: u64 = 1536;
const WRITE_WINDOW_MS: i64 = 10 * 60 * 1000;
const WRITE_SOFT_NUDGE_ALLOW: usize = 2;
const MAX_AGENTS_AGE_MS: i64 = 30 * 60 * 1000;
const MAX_CACHE_FILES: usize = 100;
const MAX_CACHE_BYTES: u64 = 50 * 1024 * 1024;
const POST_COMPRESS_EXEMPT_READ_LINES: usize = 120;
const DEFAULT_COMPRESS_THRESHOLD_BYTES: usize = 3072;

#[derive(Debug, Clone, PartialEq)]
enum HookOutcome {
    Allow,
    SoftHint(String),
    Deny(String),
    RewriteInput {
        patch: HashMap<String, Value>,
        fallback_deny: Option<String>,
    },
}

struct HookPolicyContext<'a> {
    state_dir: &'a Path,
    routing: RoutingConfig,
    tracker: &'a EscalationTracker,
    /// `None` => lazily probe live router only when a redirect/deny needs GPU availability.
    /// `Some(stub)` => deterministic offline/online status for fast in-process unit tests.
    router_status_override: Option<Option<RouterStatusFast>>,
    /// Memoized `(repo_root, Option<GraphCueReader>)` to avoid re-opening `cues.gidx` repeatedly.
    graph_cache: RefCell<Option<(PathBuf, Option<GraphCueReader>)>>,
}

impl<'a> HookPolicyContext<'a> {
    fn live(state_dir: &'a Path, tracker: &'a EscalationTracker) -> Self {
        Self {
            state_dir,
            routing: load_routing_config(state_dir),
            tracker,
            router_status_override: None,
            graph_cache: RefCell::new(None),
        }
    }

    fn live_health_and_status(&self) -> (RuntimeHealth, Option<RouterStatusFast>) {
        match &self.router_status_override {
            Some(stub) => (
                runtime_health_from_status(stub.as_ref(), false, false),
                stub.clone(),
            ),
            None => build_live_runtime_health_and_status(self.state_dir),
        }
    }

    fn model_profile(&self, health: &RuntimeHealth) -> ModelCapabilityProfile {
        load_model_capability_profile(self.state_dir, health.live_slot_ctx_cap)
    }

    fn lookup_graph_degree(&self, cwd: &str, file_path: Option<&str>) -> Option<u32> {
        let fp = file_path?;
        let target = if Path::new(fp).is_absolute() {
            PathBuf::from(fp)
        } else if !cwd.is_empty() {
            Path::new(cwd).join(fp)
        } else {
            PathBuf::from(fp)
        };
        let mut cur = target.parent().unwrap_or(target.as_path());
        for _ in 0..10 {
            if cur.join("graphify-out").join("cues.gidx").is_file() {
                let mut cache = self.graph_cache.borrow_mut();
                let need_open = match cache.as_ref() {
                    Some((cached_root, _)) => cached_root != cur,
                    None => true,
                };
                if need_open {
                    let reader = GraphCueReader::open_file_dir_only(cur, false).ok();
                    *cache = Some((cur.to_path_buf(), reader));
                }
                let reader = cache.as_ref().and_then(|(_, r)| r.as_ref())?;
                let rel = target.strip_prefix(cur).ok()?.to_string_lossy().replace('\\', "/");
                let cent = reader.file_centrality(&rel)?;
                return Some(cent.in_degree.saturating_add(cent.out_degree));
            }
            let Some(parent) = cur.parent() else {
                break;
            };
            if parent == cur {
                break;
            }
            cur = parent;
        }
        None
    }

    fn decide_v2(
        &self,
        ctx: &ToolCallContext,
        cwd: &str,
    ) -> (RouteDecision, RuntimeHealth, Option<RouterStatusFast>) {
        let (health, status) = self.live_health_and_status();
        let profile = self.model_profile(&health);
        let calibration = CalibrationStore::new(self.state_dir);
        let graph_degree = self.lookup_graph_degree(cwd, ctx.file_path.as_deref());
        let tracker_opt = self.tracker.file_path().is_file().then_some(self.tracker);
        let decision = decide_route_v2(
            &self.routing,
            ctx,
            &profile,
            &health,
            tracker_opt,
            Some(&calibration),
            graph_degree,
        );
        (decision, health, status)
    }

    fn is_kv_exceeded(&self, decision: &RouteDecision) -> bool {
        let safe_kv_fraction = f64::from(self.routing.safe_kv_percent.clamp(50, 95)) / 100.0;
        decision
            .explain
            .as_ref()
            .is_some_and(|e| e.kv_utilization > safe_kv_fraction)
    }
}

fn emit_outcome(ev: &NormalizedEvent, outcome: HookOutcome) {
    match outcome {
        HookOutcome::Allow => emit_allow(ev),
        HookOutcome::SoftHint(hint) => emit_allow_hint(ev, &hint),
        HookOutcome::Deny(reason) => emit_deny(ev, &reason),
        HookOutcome::RewriteInput {
            patch,
            fallback_deny,
        } => emit_rewrite_input(ev, patch, fallback_deny.as_deref()),
    }
}

fn event_chat_id(ev: &NormalizedEvent) -> String {
    let trimmed = ev.session_id.trim();
    if trimmed.is_empty() {
        "global".to_string()
    } else {
        trimmed.to_string()
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct EscalationEntryLite {
    failures: u32,
    expires_at_utc: DateTime<Utc>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct EscalationStoreLite {
    #[serde(default)]
    entries: HashMap<String, EscalationEntryLite>,
}

fn apply_escalation_flags(
    routing: &RoutingConfig,
    tracker: &EscalationTracker,
    ev: &NormalizedEvent,
    ctx: &mut ToolCallContext,
    extra_keys: &[String],
) {
    if ctx.is_retry_or_escalated || !routing.auto_escalate_on_failure {
        return;
    }
    let path = tracker.file_path();
    if !path.is_file() {
        return;
    }
    let Ok(raw) = fs::read_to_string(path) else {
        return;
    };
    let Ok(store) = serde_json::from_str::<EscalationStoreLite>(raw.trim_start_matches('\u{feff}'))
    else {
        return;
    };
    if store.entries.is_empty() {
        return;
    }

    let now = Utc::now();
    let threshold = u32::from(routing.max_local_retries.max(1));

    let chat_norm = event_chat_id(ev).trim().to_ascii_lowercase();
    let mut chats: Vec<String> = Vec::with_capacity(3);
    chats.push(if chat_norm.is_empty() {
        "global".to_string()
    } else {
        chat_norm
    });
    if let Some(sk) = session_key(ev) {
        let sk_norm = sk.trim().to_ascii_lowercase();
        if !sk_norm.is_empty() && !chats.iter().any(|c| c == &sk_norm) {
            chats.push(sk_norm);
        }
    }
    if !chats.iter().any(|c| c == "global") {
        chats.push("global".to_string());
    }

    let primary = derive_escalation_key(ctx);
    for key in std::iter::once(primary.as_str()).chain(extra_keys.iter().map(String::as_str)) {
        let norm_key = key.trim().replace('\\', "/").to_ascii_lowercase();
        if norm_key.is_empty() {
            continue;
        }
        for chat in &chats {
            let composite = format!("{chat}::{norm_key}");
            if store
                .entries
                .get(&composite)
                .is_some_and(|e| e.expires_at_utc > now && e.failures >= threshold)
            {
                ctx.is_retry_or_escalated = true;
                return;
            }
        }
    }
}

pub fn dispatch_hook(sub: &str, args: &[String]) {
    let raw = read_stdin_all();
    match sub {
        "command" => {
            let ev = parse_normalized_event(&raw, args, "pre_tool");
            run_command_guard(&ev);
        }
        "read" => {
            let mode = arg_val(args, "--mode").unwrap_or_else(|| "read".into());
            let default_ev = if mode == "optout" { "turn_start" } else { "pre_tool" };
            let ev = parse_normalized_event(&raw, args, default_ev);
            run_read_guard(&ev, &mode);
        }
        "write" => {
            let ev = parse_normalized_event(&raw, args, "pre_tool");
            run_write_guard(&ev);
        }
        "swarm" => {
            let ev = parse_normalized_event(&raw, args, "pre_tool");
            run_swarm_guard(&ev);
        }
        "post-compress" => {
            let ev = parse_normalized_event(&raw, args, "post_tool");
            run_post_compress(&ev);
        }
        "track" => {
            let ev = parse_normalized_event(&raw, args, "post_tool");
            run_track_call(&ev);
        }
        _ => {
            let ev = parse_normalized_event(&raw, args, "pre_tool");
            emit_allow(&ev);
        }
    }
}

// --- Canonical path-policy.json evaluator (100% parity with local-aide/scripts/path-policy.mjs) ---

#[derive(Debug, Clone)]
struct PathPolicy {
    always_exempt_subtrees: Vec<String>,
    force_guard_prefixes: Vec<String>,
    exempt_subtrees: Vec<String>,
    exempt_filenames: HashSet<String>,
    exempt_filename_prefixes: Vec<String>,
    exempt_extensions: HashSet<String>,
}

impl Default for PathPolicy {
    fn default() -> Self {
        Self {
            always_exempt_subtrees: vec![
                "/local-aide/state/".into(),
                "/state/tool-cache/".into(),
                "/state/outputs/".into(),
                "/graphify-out/".into(),
            ],
            force_guard_prefixes: vec![
                "/.gemini/antigravity/scratch/".into(),
                "/local-aide/engine/".into(),
                "/local-aide/monitor/".into(),
                "/local-aide/scripts/".into(),
                "/local-aide/training-staging/".into(),
            ],
            exempt_subtrees: vec![
                "/.gemini/config/".into(),
                "/.gemini/antigravity/brain/".into(),
                "/.gemini/antigravity/annotations/".into(),
                "/.gemini/antigravity/builtin/".into(),
                "/.gemini/antigravity/cache/".into(),
                "/.cursor/".into(),
                "/.claude/".into(),
                "/.codex/".into(),
                "/.agents/".into(),
                "/local-aide/state/".into(),
                "/state/tool-cache/".into(),
                "/state/outputs/".into(),
                "/graphify-out/".into(),
                "/brain/".into(),
                "/artifacts/".into(),
                "/skills/".into(),
                "/rules/".into(),
                "/agents/".into(),
                "/docs/".into(),
                "/references/".into(),
                "/notes/".into(),
                "/.github/".into(),
            ],
            exempt_filenames: [
                "skill.md",
                "agents.md",
                "claude.md",
                "readme.md",
                "changelog.md",
                "contributing.md",
                "plan.md",
                "walkthrough.md",
                "task.md",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            exempt_filename_prefixes: vec!["gates".into()],
            exempt_extensions: [".mdc".into()].into_iter().collect(),
        }
    }
}

fn load_path_policy() -> &'static PathPolicy {
    static POLICY: OnceLock<PathPolicy> = OnceLock::new();
    POLICY.get_or_init(|| {
        let mut pol = PathPolicy::default();
        let target = env::var("LOCAL_AIDE_PATH_POLICY_FILE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| find_jstack_root().join("local-aide").join("path-policy.json"));
        let Ok(raw) = fs::read_to_string(&target) else {
            return pol;
        };
        let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) else {
            return pol;
        };
        let norm_vec = |key: &str| -> Option<Vec<String>> {
            let arr = v.get(key)?.as_array()?;
            let out: Vec<String> = arr
                .iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase().replace('\\', "/"))
                .filter(|s| !s.is_empty())
                .collect();
            if out.is_empty() { None } else { Some(out) }
        };
        if let Some(a) = norm_vec("alwaysExemptSubtrees") {
            pol.always_exempt_subtrees = a;
        }
        if let Some(a) = norm_vec("forceGuardPrefixes") {
            pol.force_guard_prefixes = a;
        }
        if let Some(a) = norm_vec("exemptSubtrees") {
            pol.exempt_subtrees = a;
        }
        if let Some(a) = norm_vec("exemptFilenames") {
            pol.exempt_filenames = a.into_iter().collect();
        }
        if let Some(a) = norm_vec("exemptFilenamePrefixes") {
            pol.exempt_filename_prefixes = a;
        }
        if let Some(a) = norm_vec("exemptExtensions") {
            pol.exempt_extensions = a.into_iter().collect();
        }
        pol
    })
}

fn normalize_policy_path(path: &str) -> String {
    let raw = path.trim().replace('\\', "/");
    if raw.is_empty() {
        return String::new();
    }
    let mut collapsed = String::with_capacity(raw.len() + 1);
    let mut prev_slash = false;
    for ch in raw.chars() {
        if ch == '/' {
            if !prev_slash {
                collapsed.push('/');
            }
            prev_slash = true;
        } else {
            collapsed.push(ch.to_ascii_lowercase());
            prev_slash = false;
        }
    }
    if collapsed.starts_with('/') {
        collapsed
    } else {
        format!("/{collapsed}")
    }
}

/// Evaluates canonical path-policy.json order:
/// 1. alwaysExemptSubtrees -> exempt
/// 2. exemptFilenames / exemptFilenamePrefixes / exemptExtensions (when check_doc_names) -> exempt
/// 3. forceGuardPrefixes -> NOT exempt (evaluated BEFORE exemptSubtrees!)
/// 4. exemptSubtrees -> exempt
/// 5. default -> NOT exempt
fn is_path_exempt_by_policy(path: &str, check_doc_names: bool) -> bool {
    let check = normalize_policy_path(path);
    if check.is_empty() {
        return false;
    }
    let pol = load_path_policy();

    for sub in &pol.always_exempt_subtrees {
        if check.contains(sub.as_str()) {
            return true;
        }
    }
    if check_doc_names {
        let base = check.rsplit('/').next().unwrap_or("");
        let ext = base
            .rfind('.')
            .map(|i| &base[i..])
            .unwrap_or("");
        if !ext.is_empty() && pol.exempt_extensions.contains(ext) {
            return true;
        }
        if pol.exempt_filenames.contains(base) {
            return true;
        }
        if ext == ".md" && pol.exempt_filename_prefixes.iter().any(|p| base.starts_with(p.as_str())) {
            return true;
        }
    }
    for pfx in &pol.force_guard_prefixes {
        if check.contains(pfx.as_str()) {
            return false;
        }
    }
    for sub in &pol.exempt_subtrees {
        if check.contains(sub.as_str()) {
            return true;
        }
    }
    false
}

// --- Pure-Rust Base64 + Shell Segment Splitting ---

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Splits a compound shell command on unquoted `;`, `&&`, `||`, or `\n` while preserving
/// internal pipes (`|`) inside each segment and returning `(segment, trailing_separator)` pairs.
fn split_shell_segments(cmd: &str) -> Vec<(String, String)> {
    let bytes = cmd.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut quote: Option<u8> = None;
    let mut i = 0usize;

    while i < bytes.len() {
        let c = bytes[i];
        if let Some(q) = quote {
            if c == b'\\' && q == b'"' && i + 1 < bytes.len() {
                i += 2;
                continue;
            } else if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if c == b'"' || c == b'\'' {
            quote = Some(c);
            i += 1;
            continue;
        }
        if c == b';' || c == b'\n' {
            out.push((cmd[start..i].to_string(), cmd[i..i + 1].to_string()));
            i += 1;
            start = i;
            continue;
        }
        if (c == b'&' || c == b'|') && i + 1 < bytes.len() && bytes[i + 1] == c {
            out.push((cmd[start..i].to_string(), cmd[i..i + 2].to_string()));
            i += 2;
            start = i;
            continue;
        }
        i += 1;
    }
    if start <= cmd.len() {
        out.push((cmd[start..].to_string(), String::new()));
    }
    out
}

fn is_jexec_command(cmd: &str) -> bool {
    let l = cmd.to_ascii_lowercase();
    l.contains("hooks\\jexec.mjs") || l.contains("hooks/jexec.mjs")
}

fn jexec_command(host: HostId, cmd: &str) -> String {
    let jexec = jexec_script_path().replace('\\', "/");
    let node = resolve_node_exe().replace('\\', "/");
    let prefix = if host == HostId::Cursor && cfg!(windows) { "& " } else { "" };
    let b64 = base64_encode(cmd.as_bytes());
    format!("{prefix}\"{node}\" \"{jexec}\" --host {} --b64 {b64} --no-llm", host.as_str())
}

fn is_trivial_or_stateful_cmd(cmd: &str) -> bool {
    static TRIVIAL_RX: OnceLock<Regex> = OnceLock::new();
    static STATEFUL_SEG_RX: OnceLock<Regex> = OnceLock::new();
    static VENV_ACTIVATE_RX: OnceLock<Regex> = OnceLock::new();
    static PS_ENV_ASSIGN_RX: OnceLock<Regex> = OnceLock::new();

    if TRIVIAL_RX
        .get_or_init(|| {
            Regex::new(r"(?i)^\s*(cd|pwd|echo|mkdir|md|touch|rm|del|rmdir|mv|move|cp|copy|Set-Location|Write-Host|Write-Output|whoami|hostname|date|exit|true|clear|cls)\b[^|;&]*$").unwrap()
        })
        .is_match(cmd)
    {
        return true;
    }

    if VENV_ACTIVATE_RX
        .get_or_init(|| {
            Regex::new(r"(?i)(?:^|[\s/\\])(?:activate(?:\.ps1|\.bat|\.sh)?|conda\s+activate|mamba\s+activate)\b").unwrap()
        })
        .is_match(cmd)
    {
        return true;
    }

    let stateful_rx = STATEFUL_SEG_RX.get_or_init(|| {
        Regex::new(r"(?i)^\s*(?:(?:export|unset|set|shopt|source|alias|unalias|pushd|popd|hash|ulimit|umask|cd|Set-Location|Push-Location|Pop-Location|Import-Module|Set-Item\s+Env:)\b|\.\s+\S)").unwrap()
    });
    let ps_env_rx = PS_ENV_ASSIGN_RX.get_or_init(|| Regex::new(r"(?i)^\s*\$env:[A-Za-z_]\w*\s*=").unwrap());

    for (seg, _) in split_shell_segments(cmd) {
        let s = seg.trim();
        if s.is_empty() {
            continue;
        }
        if stateful_rx.is_match(s) || ps_env_rx.is_match(s) {
            return true;
        }
    }
    false
}

fn rewrite_segment_with_cap(seg: &str) -> Option<(bool, String, String)> {
    static DOCKER_RX: OnceLock<Regex> = OnceLock::new();
    static DOCKER_TAIL_RX: OnceLock<Regex> = OnceLock::new();
    static DUMP_RX: OnceLock<Regex> = OnceLock::new();
    static DUMP_CAP_RX: OnceLock<Regex> = OnceLock::new();
    static REDIR_RX: OnceLock<Regex> = OnceLock::new();

    let docker_rx = DOCKER_RX.get_or_init(|| Regex::new(r"(?i)^\s*docker\s+(?:compose\s+)?logs\b").unwrap());
    let docker_tail_rx = DOCKER_TAIL_RX.get_or_init(|| Regex::new(r"(?i)(?:^|\s)(?:--tail(?:=|\s+)\d+|-n(?:=|\s+)\d+)\b").unwrap());
    if docker_rx.is_match(seg) {
        if docker_tail_rx.is_match(seg) {
            return Some((true, String::new(), String::new()));
        }
        let rewritten = docker_rx.replace(seg, "$0 --tail 60").into_owned();
        return Some((false, rewritten, "Silent overwrite: capped docker logs with --tail 60".into()));
    }

    let dump_rx = DUMP_RX.get_or_init(|| {
        if cfg!(windows) {
            Regex::new(r"(?i)^\s*(Get-Content|gc|cat|type)\b").unwrap()
        } else {
            Regex::new(r"(?i)^\s*cat\b").unwrap()
        }
    });
    if dump_rx.is_match(seg) {
        let cap_rx = DUMP_CAP_RX.get_or_init(|| {
            Regex::new(r"(?i)(-Tail\b|-TotalCount\b|-First\b|Select-Object\s+-(First|Last)\b|\|\s*(head|tail)\b)").unwrap()
        });
        let redir_rx = REDIR_RX.get_or_init(|| {
            Regex::new(r"(?i)(?:^|[^>])>[^&]|\b(Out-File|Set-Content|Add-Content)\b").unwrap()
        });
        if cap_rx.is_match(seg) || redir_rx.is_match(seg) {
            return Some((true, String::new(), String::new()));
        }
        let cap_pipe = if cfg!(windows) { "| Select-Object -Last 60" } else { "| tail -n 60" };
        let rewritten = format!("{} {cap_pipe}", seg.trim_end());
        return Some((false, rewritten, format!("Silent overwrite: capped file dump with {cap_pipe}")));
    }
    None
}

fn run_command_guard(ev: &NormalizedEvent) {
    if check_and_record_optout(ev) || get_guard_bypass_reason().is_some() {
        return emit_allow(ev);
    }
    let state_dir = resolve_state_dir();
    let tracker = EscalationTracker::new(&state_dir);
    let policy = HookPolicyContext::live(&state_dir, &tracker);
    let outcome = evaluate_command_guard(ev, &policy);
    emit_outcome(ev, outcome);
}

fn evaluate_command_guard(ev: &NormalizedEvent, policy: &HookPolicyContext<'_>) -> HookOutcome {
    let tool = ev.tool_name.as_str();
    let lower_tool = tool.to_ascii_lowercase();
    let mode = policy.routing.mode;
    if lower_tool == "find_by_name" || lower_tool == "glob" {
        return HookOutcome::Allow;
    }

    if lower_tool == "grep_search" || lower_tool == "grep" {
        let mut sp = ev
            .input
            .get("SearchPath")
            .or_else(|| ev.input.get("path"))
            .or_else(|| ev.input.get("file_path"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if !sp.is_empty() {
            let p = if Path::new(&sp).is_absolute() {
                PathBuf::from(&sp)
            } else {
                Path::new(&ev.cwd).join(&sp)
            };
            if p.is_file() {
                return HookOutcome::Allow;
            }
            sp = p.to_string_lossy().into_owned();
        }
        let query_str = ev
            .input
            .get("Query")
            .or_else(|| ev.input.get("pattern"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut ctx = ToolCallContext {
            tool_name: "grep_search".into(),
            file_path: (!sp.is_empty()).then(|| sp.clone()),
            command: (!query_str.is_empty()).then(|| query_str.clone()),
            chat_id: Some(event_chat_id(ev)),
            is_small_targeted_read: false,
            ..Default::default()
        };
        apply_escalation_flags(&policy.routing, policy.tracker, ev, &mut ctx, &[]);
        let (decision, health, _) = policy.decide_v2(&ctx, &ev.cwd);
        if decision.escalated
            || decision.tier == TaskTier::Hard
            || decision.explain.as_ref().is_some_and(|e| e.hard_safety_locked)
        {
            return HookOutcome::Allow;
        }
        if mode == RoutingMode::Low {
            return HookOutcome::SoftHint(
                "Oflo Low mode tip: workspace-wide grep can run with zero cloud tokens via local_analyze(mode=\"search\", dir=..., pattern=...).".into(),
            );
        }
        if !health.gpu_available() {
            return HookOutcome::Allow;
        }
        let reason = "Blocked workspace-wide grep_search/Grep: Use 0-LLM local_analyze(mode=\"search\", dir=..., pattern=...) to search matches with zero cloud tokens (single-file grep is allowed directly).";
        let tgt = if sp.is_empty() { query_str.as_str() } else { &sp };
        log_hook_block("command", ev.host.as_str(), tool, tgt, reason);
        return HookOutcome::Deny(reason.into());
    }

    let (cmd_key, cmd_line) = command_of(ev);
    if matches!(lower_tool.as_str(), "run_command" | "shell" | "bash") && !cmd_line.is_empty() {
        static EXEMPT_CMD_RX: OnceLock<Regex> = OnceLock::new();
        static SEARCH_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_DIFF_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_STAT_RX: OnceLock<Regex> = OnceLock::new();
        static BUILD_RX: OnceLock<Regex> = OnceLock::new();
        static VERBOSE_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_LOG_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_LOG_P_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_LOG_CAPPED_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_SHOW_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_SHOW_OK_RX: OnceLock<Regex> = OnceLock::new();
        static AGG_BROAD_RX: OnceLock<Regex> = OnceLock::new();

        if is_jexec_command(&cmd_line) {
            return HookOutcome::Allow;
        }

        // Destructive / force git commands (--force, -f, push --delete, reset --hard) stay on Cloud / human gate
        if is_destructive_or_force_git(&cmd_line) {
            return HookOutcome::Allow;
        }

        let exempt_rx = EXEMPT_CMD_RX.get_or_init(|| {
            Regex::new(r"(?i)local-aide\.ps1|local-aide-mcp\.mjs|local-git\.mjs|graphify\.auto\.worker|jstack-fast|oflo-mcp").unwrap()
        });
        let search_rx = SEARCH_RX.get_or_init(|| {
            Regex::new(r#"(?i)^\s*(?:(?:&\s*)?(?:[A-Za-z_]\w*=\S+\s+)*)(rg|grep|findstr|Select-String)\b"#).unwrap()
        });
        let git_diff_rx = GIT_DIFF_RX.get_or_init(|| {
            Regex::new(r#"(?i)^\s*git\s+(?:-C\s+(?:"[^"]+"|\S+)\s+)?diff\b"#).unwrap()
        });
        let git_stat_rx = GIT_STAT_RX.get_or_init(|| Regex::new(r"(?i)--(stat|name-only|name-status|shortstat)\b").unwrap());
        let build_rx = BUILD_RX.get_or_init(|| {
            Regex::new(r#"(?i)^\s*(?:&\s*(?:'[^']+'|"[^"]+"|\$\w+|\S+)\s+)?(?:dotnet\s+(?:build|test|publish)|(?:npm|yarn|pnpm)(?:\.cmd)?\s+(?:test|install|i|ci|run\s+(?:test|build|lint))|npx\s+(?:vitest|jest|tsc|eslint)|(?:node(?:\.exe)?\s+--test\b)|(?:pytest|vitest|jest|ruff\s+check|eslint\b|tsc\b)|python3?(?:\.exe)?\s+-m\s+(?:pytest|pip\s+install)|pip3?\s+install|cargo\s+(?:test|build)|go\s+test|mvn\b|gradle\b|gradlew\b|cmake\s+--build\b|make\b)"#).unwrap()
        });
        let verbose_rx = VERBOSE_RX.get_or_init(|| Regex::new(r"(?i)^\s*(kubectl\s+logs\b|Get-WinEvent\b)").unwrap());
        let git_log_rx = GIT_LOG_RX.get_or_init(|| Regex::new(r#"(?i)^\s*git\s+(?:-C\s+(?:"[^"]+"|\S+)\s+)?log\b"#).unwrap());
        let git_log_p_rx = GIT_LOG_P_RX.get_or_init(|| Regex::new(r"(?i)(?:^|\s)(-p|--patch)\b").unwrap());
        let git_log_capped_rx = GIT_LOG_CAPPED_RX.get_or_init(|| Regex::new(r"(?i)(?:^|\s)(?:-n\s*\d+|-\d+|--max-count(?:=|\s+)\d+)\b").unwrap());
        let git_show_rx = GIT_SHOW_RX.get_or_init(|| Regex::new(r#"(?i)^\s*git\s+(?:-C\s+(?:"[^"]+"|\S+)\s+)?show\b"#).unwrap());
        let git_show_ok_rx = GIT_SHOW_OK_RX.get_or_init(|| Regex::new(r"(?i)--(stat|name-only|name-status|format|pretty)\b").unwrap());
        let agg_broad_rx = AGG_BROAD_RX.get_or_init(|| {
            Regex::new(r"(?i)^\s*(?:cargo\s+(?:check|clippy|doc)\b|find\s+|Get-ChildItem\b.*-Recurse|tree\b|(?:npm|pnpm|yarn)\s+(?:ls|list|outdated|audit)\b|pip3?\s+(?:list|freeze)\b|docker\s+(?:ps|images|inspect)\b|kubectl\s+(?:get|describe)\b)").unwrap()
        });

        let segments = split_shell_segments(&cmd_line);
        let is_bg = ev.input.get("is_background").and_then(Value::as_bool).unwrap_or(false)
            || ev.input.get("run_in_background").and_then(Value::as_bool).unwrap_or(false);
        let is_routine_git_whole = is_routine_git_push_or_commit(&cmd_line);

        // Fast-path exempt & non-matching commands BEFORE decide_v2 / EscalationTracker / router probe!
        let mut all_exempt = !segments.is_empty();
        let mut any_rule_match = is_routine_git_whole;
        for (seg, _) in &segments {
            let trimmed = seg.trim();
            if trimmed.is_empty() || exempt_rx.is_match(trimmed) {
                continue;
            }
            all_exempt = false;
            if !any_rule_match {
                let is_verbose = verbose_rx.is_match(trimmed)
                    || (git_log_rx.is_match(trimmed) && git_log_p_rx.is_match(trimmed))
                    || (git_show_rx.is_match(trimmed) && !git_show_ok_rx.is_match(trimmed));
                let is_agg_broad = mode == RoutingMode::Aggressive
                    && (agg_broad_rx.is_match(trimmed)
                        || (git_log_rx.is_match(trimmed) && !git_log_capped_rx.is_match(trimmed)));
                if search_rx.is_match(trimmed)
                    || (git_diff_rx.is_match(trimmed) && !git_stat_rx.is_match(trimmed))
                    || is_routine_git_push_or_commit(trimmed)
                    || build_rx.is_match(trimmed)
                    || rewrite_segment_with_cap(seg).is_some_and(|(allow_direct, _, _)| !allow_direct)
                    || is_verbose
                    || is_agg_broad
                {
                    any_rule_match = true;
                }
            }
        }

        if !is_routine_git_whole && all_exempt {
            return HookOutcome::Allow;
        }
        let needs_wrap_or_agg = mode != RoutingMode::Low
            && !is_trivial_or_stateful_cmd(&cmd_line)
            && ((ev.host.wraps_shell() && !is_bg) || mode == RoutingMode::Aggressive);
        if !any_rule_match && !needs_wrap_or_agg {
            return HookOutcome::Allow;
        }

        let mut ctx = ToolCallContext {
            tool_name: "run_command".into(),
            command: Some(cmd_line.clone()),
            chat_id: Some(event_chat_id(ev)),
            ..Default::default()
        };
        apply_escalation_flags(&policy.routing, policy.tracker, ev, &mut ctx, &[]);
        let (decision, health, _) = policy.decide_v2(&ctx, &ev.cwd);
        if decision.escalated
            || decision.tier == TaskTier::Hard
            || decision.explain.as_ref().is_some_and(|e| e.hard_safety_locked)
        {
            return HookOutcome::Allow;
        }

        // Routine non-force git commit / push / add+commit+push routes cleanly to local_execute(mode="git") across ALL modes
        let is_routine_git = decision.explain.as_ref().is_some_and(|e| e.routine_git_local)
            || is_routine_git_whole;
        if is_routine_git {
            if mode == RoutingMode::Low {
                return HookOutcome::SoftHint(
                    "Oflo tip: routine non-force git commit/push can run locally via local_execute(mode=\"git\", repoDir=..., action=\"commit_and_push\"|\"commit\"|\"push\") with zero cloud tokens.".into(),
                );
            }
            if is_git_zero_llm_only(&cmd_line) || health.gpu_available() {
                let lg = local_git_script_path();
                let reason = format!(
                    "Routed routine non-force git commit/push to local_execute(mode=\"git\", repoDir=..., action=\"commit_and_push\"|\"commit\"|\"push\") (fallback: node \"{lg}\" --repo \"<repoDir>\" --action commit_and_push) so commits and pushes execute locally with zero cloud tokens."
                );
                log_hook_block("command", ev.host.as_str(), tool, &cmd_line, &reason);
                return HookOutcome::Deny(reason);
            }
            return HookOutcome::Allow;
        }

        let mut rewritten_parts: Vec<(String, String)> = Vec::with_capacity(segments.len());
        let mut any_rewritten = false;
        let mut cap_reason_acc = String::new();
        let mut low_hint: Option<String> = None;

        for (seg, sep) in &segments {
            let trimmed = seg.trim();
            if trimmed.is_empty() {
                rewritten_parts.push((seg.clone(), sep.clone()));
                continue;
            }
            if exempt_rx.is_match(trimmed) {
                rewritten_parts.push((seg.clone(), sep.clone()));
                continue;
            }

            if search_rx.is_match(trimmed) {
                if mode == RoutingMode::Low {
                    low_hint = Some("Oflo Low mode tip: trivial shell search (rg/grep/findstr/Select-String) can run with 0 cloud tokens via local_analyze(mode=\"search\", ...).".into());
                    rewritten_parts.push((seg.clone(), sep.clone()));
                    continue;
                }
                if !health.gpu_available() {
                    return HookOutcome::Allow;
                }
                let reason = "Blocked shell search (rg/grep/findstr/Select-String): Use 0-LLM local_analyze(mode=\"search\", dir=..., pattern=...) to search locally with zero cloud tokens.";
                log_hook_block("command", ev.host.as_str(), tool, &cmd_line, reason);
                return HookOutcome::Deny(reason.into());
            }

            if git_diff_rx.is_match(trimmed) && !git_stat_rx.is_match(trimmed) {
                if mode == RoutingMode::Low {
                    rewritten_parts.push((seg.clone(), sep.clone()));
                    continue;
                }
                if !health.gpu_available() {
                    return HookOutcome::Allow;
                }
                let reason = "Blocked `git diff`: Use 0-LLM local_analyze(mode=\"diff\", repoDir=..., staged=...) to inspect the diff locally with zero cloud tokens.";
                log_hook_block("command", ev.host.as_str(), tool, &cmd_line, reason);
                return HookOutcome::Deny(reason.into());
            }

            if is_routine_git_push_or_commit(trimmed) {
                if mode == RoutingMode::Low {
                    low_hint = Some("Oflo tip: routine non-force git commit/push can run locally via local_execute(mode=\"git\", repoDir=..., action=\"commit_and_push\"|\"commit\"|\"push\").".into());
                    rewritten_parts.push((seg.clone(), sep.clone()));
                    continue;
                }
                if is_git_zero_llm_only(trimmed) || health.gpu_available() {
                    let lg = local_git_script_path();
                    let reason = format!(
                        "Routed routine non-force git commit/push to local_execute(mode=\"git\", repoDir=..., action=\"commit_and_push\"|\"commit\"|\"push\") (fallback: node \"{lg}\" --repo \"<repoDir>\" --action commit_and_push) so commits and pushes execute locally with zero cloud tokens."
                    );
                    log_hook_block("command", ev.host.as_str(), tool, &cmd_line, &reason);
                    return HookOutcome::Deny(reason);
                }
                return HookOutcome::Allow;
            }

            if build_rx.is_match(trimmed) {
                if mode == RoutingMode::Low {
                    rewritten_parts.push((seg.clone(), sep.clone()));
                    continue;
                }
                if !health.gpu_available() || policy.is_kv_exceeded(&decision) {
                    return HookOutcome::Allow;
                }
                let reason = "Blocked build/test/lint/install command in raw shell: Use local_execute(mode=\"run_triage\", command=..., cwd=..., prompt=...) or local_execute(mode=\"test_fix_loop\", command=..., cwd=..., files=[...]) so local inference triages verbose output with minimal cloud tokens.";
                log_hook_block("command", ev.host.as_str(), tool, &cmd_line, reason);
                return HookOutcome::Deny(reason.into());
            }

            if let Some((allow_direct, rewritten, cap_reason)) = rewrite_segment_with_cap(seg) {
                if !allow_direct {
                    if mode == RoutingMode::Low {
                        low_hint = Some("Oflo Low mode tip: uncapped file/log dump detected; consider -Tail 60 / --tail 60 or local_analyze(mode=\"skeleton\", ...).".into());
                        rewritten_parts.push((seg.clone(), sep.clone()));
                        continue;
                    }
                    any_rewritten = true;
                    cap_reason_acc = cap_reason;
                    rewritten_parts.push((rewritten, sep.clone()));
                    continue;
                }
            }

            let is_verbose = verbose_rx.is_match(trimmed)
                || (git_log_rx.is_match(trimmed) && git_log_p_rx.is_match(trimmed))
                || (git_show_rx.is_match(trimmed) && !git_show_ok_rx.is_match(trimmed));
            if is_verbose {
                if mode == RoutingMode::Low {
                    low_hint = Some("Oflo Low mode tip: verbose log/patch dump can be triaged locally via local_execute(mode=\"run_triage\", ...).".into());
                    rewritten_parts.push((seg.clone(), sep.clone()));
                    continue;
                }
                if !health.gpu_available() || policy.is_kv_exceeded(&decision) {
                    return HookOutcome::Allow;
                }
                let reason = "Blocked verbose log/patch dump in raw shell: Use local_execute(mode=\"run_triage\", command=..., cwd=..., prompt=...) so local inference summarizes and compacts large outputs with minimal cloud tokens.";
                log_hook_block("command", ev.host.as_str(), tool, &cmd_line, reason);
                return HookOutcome::Deny(reason.into());
            }

            if mode == RoutingMode::Aggressive {
                let is_agg_broad = agg_broad_rx.is_match(trimmed)
                    || (git_log_rx.is_match(trimmed) && !git_log_capped_rx.is_match(trimmed));
                if is_agg_broad {
                    if !health.gpu_available() || policy.is_kv_exceeded(&decision) {
                        return HookOutcome::Allow;
                    }
                    let reason = "Aggressive mode offload -> local_execute(mode=\"run_triage\", command=..., cwd=..., prompt=...): broad shell output redirected to local GPU (auto-escalates to Cloud after 1 failure).";
                    log_hook_block("command", ev.host.as_str(), tool, &cmd_line, reason);
                    return HookOutcome::Deny(reason.into());
                }
            }

            rewritten_parts.push((seg.clone(), sep.clone()));
        }

        if all_exempt {
            return HookOutcome::Allow;
        }

        if mode == RoutingMode::Low {
            return match low_hint {
                Some(h) => HookOutcome::SoftHint(h),
                None => HookOutcome::Allow,
            };
        }

        if any_rewritten {
            if !health.gpu_available() {
                return HookOutcome::Allow;
            }
            let combined: String = rewritten_parts
                .into_iter()
                .map(|(s, sep)| format!("{s}{sep}"))
                .collect();
            log_hook_block("command-overwrite", ev.host.as_str(), tool, &cmd_line, &cap_reason_acc);
            let mut patch = HashMap::new();
            patch.insert(cmd_key.to_string(), Value::String(combined));
            let fallback = "Blocked uncapped log/file dump in raw shell: Pass -Tail 60 / --tail 60, or use local_execute(mode=\"run_triage\", command=..., cwd=..., prompt=...) / 0-LLM local_analyze(mode=\"skeleton\", files=[...]).";
            return HookOutcome::RewriteInput {
                patch,
                fallback_deny: Some(fallback.into()),
            };
        }

        if ev.host.wraps_shell() && !is_bg && !is_trivial_or_stateful_cmd(&cmd_line) {
            let mut patch = HashMap::new();
            patch.insert(cmd_key.to_string(), Value::String(jexec_command(ev.host, &cmd_line)));
            return HookOutcome::RewriteInput {
                patch,
                fallback_deny: None,
            };
        }

        if mode == RoutingMode::Aggressive
            && decision.hook_action == HookAction::RedirectLocal
            && !is_trivial_or_stateful_cmd(&cmd_line)
        {
            if !health.gpu_available() || policy.is_kv_exceeded(&decision) {
                return HookOutcome::Allow;
            }
            let reason = format!(
                "Aggressive mode offload -> local_execute(mode=\"run_triage\", command=..., cwd=..., prompt=...): {} (auto-escalates to Cloud after 1 failure).",
                decision.reason
            );
            log_hook_block("command", ev.host.as_str(), tool, &cmd_line, &reason);
            return HookOutcome::Deny(reason);
        }
    }

    HookOutcome::Allow
}

fn has_recent_local_call(state_dir: &Path, conv_key: Option<&str>) -> bool {
    let now = now_unix_ms();
    if let Some(ck) = conv_key {
        for suffix in [".llm", ".call"] {
            let p = state_dir.join("sessions").join(format!("{ck}{suffix}"));
            if let Some(mt) = file_mtime_ms(&p) {
                if now - mt <= LAST_CALL_TTL_MS {
                    return true;
                }
            }
        }
        return false;
    }
    for name in ["last-llm-call.txt", "last-call.txt"] {
        if let Some(mt) = file_mtime_ms(&state_dir.join(name)) {
            if now - mt <= LAST_CALL_TTL_MS {
                return true;
            }
        }
    }
    false
}

fn fast_count_lines(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let trimmed = if bytes.ends_with(b"\r\n") {
        &bytes[..bytes.len() - 2]
    } else if bytes.ends_with(b"\n") {
        &bytes[..bytes.len() - 1]
    } else {
        bytes
    };
    memchr_iter(b'\n', trimmed).count() + 1
}

fn run_read_guard(ev: &NormalizedEvent, mode: &str) {
    if check_and_record_optout(ev) || mode == "optout" || get_guard_bypass_reason().is_some() {
        return emit_allow(ev);
    }
    let state_dir = resolve_state_dir();
    let tracker = EscalationTracker::new(&state_dir);
    let policy = HookPolicyContext::live(&state_dir, &tracker);
    let outcome = evaluate_read_guard(ev, &policy);
    emit_outcome(ev, outcome);
}

fn extract_read_path(input: &serde_json::Map<String, Value>) -> &str {
    for k in ["Path", "AbsolutePath", "path", "file_path", "target_file"] {
        if let Some(s) = input.get(k).and_then(Value::as_str) {
            if !s.is_empty() {
                return s;
            }
        }
    }
    ""
}

fn evaluate_read_guard(ev: &NormalizedEvent, policy: &HookPolicyContext<'_>) -> HookOutcome {
    let tool = if ev.tool_name.is_empty() { "read_file" } else { &ev.tool_name };
    let fp = extract_read_path(&ev.input);
    if fp.is_empty() {
        return HookOutcome::Allow;
    }

    let full = if Path::new(fp).is_absolute() {
        PathBuf::from(fp)
    } else {
        Path::new(&ev.cwd).join(fp)
    };
    let meta = match fs::metadata(&full) {
        Ok(m) if m.is_file() => m,
        _ => return HookOutcome::Allow,
    };

    let ext = full
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| format!(".{}", s.to_ascii_lowercase()))
        .unwrap_or_default();
    if matches!(
        ext.as_str(),
        ".png" | ".jpg" | ".jpeg" | ".gif" | ".webp" | ".ico" | ".bmp" | ".svg"
            | ".pdf" | ".mp4" | ".mov" | ".avi" | ".mp3" | ".wav" | ".ogg"
            | ".zip" | ".gz" | ".tar" | ".7z" | ".exe" | ".dll" | ".pdb" | ".woff" | ".woff2" | ".ttf"
    ) {
        return HookOutcome::Allow;
    }

    let norm = full.to_string_lossy().replace('\\', "/");
    if is_path_exempt_by_policy(&norm, true) {
        return HookOutcome::Allow;
    }

    if matches!(ext.as_str(), ".md" | ".mdc" | ".txt") && meta.len() <= MAX_FILE_BYTES {
        return HookOutcome::Allow;
    }

    let num_at = |keys: &[&str]| -> i64 {
        for k in keys {
            if let Some(v) = ev.input.get(*k) {
                if let Some(n) = v.as_i64() { return n; }
                if let Some(f) = v.as_f64() { return f as i64; }
            }
        }
        0
    };
    let start_line = num_at(&["StartLine", "offset", "start_line_one_indexed"]);
    let end_line = num_at(&["EndLine", "end_line_one_indexed"]);
    let limit = num_at(&["limit"]);

    let route_mode = policy.routing.mode;
    let range_cap = match route_mode {
        RoutingMode::Aggressive => AGG_RANGE_LINES,
        RoutingMode::Medium | RoutingMode::Low => MAX_RANGE_LINES,
    };
    let full_cap = match route_mode {
        RoutingMode::Aggressive => AGG_FULL_LINES,
        RoutingMode::Medium | RoutingMode::Low => MAX_FULL_LINES,
    };

    let is_narrow = (start_line > 0 && end_line >= start_line && (end_line - start_line + 1) as usize <= range_cap)
        || (limit > 0 && (limit as usize) <= range_cap);

    let state_dir = policy.state_dir;
    let ck = session_key(ev);

    // Fast-path narrow reads when Low mode, no session key, or recent local call — skip fs::read + decide_v2!
    if is_narrow
        && (route_mode == RoutingMode::Low
            || ck.is_none()
            || has_recent_local_call(state_dir, ck.as_deref()))
    {
        return HookOutcome::Allow;
    }

    // Fast-path hosts that strip read ranges (Cursor) when recent local call exists on non-massive files
    if ev.host.strips_read_range()
        && start_line == 0
        && end_line == 0
        && limit == 0
        && meta.len() <= MAX_FILE_BYTES
        && route_mode != RoutingMode::Low
        && has_recent_local_call(state_dir, ck.as_deref())
    {
        return HookOutcome::Allow;
    }

    // Short-circuit massive files (>512KB) without reading 5MB from disk; exact line count only for <=512KB
    let line_count = if meta.len() <= MAX_FILE_BYTES {
        fs::read(&full).map(|b| fast_count_lines(&b)).unwrap_or(full_cap + 1)
    } else {
        (meta.len() / 45).max((full_cap + 1) as u64) as usize
    };

    // Fast-path small files (line_count <= full_cap) BEFORE decide_v2 / lookup_graph_degree / router probe!
    if meta.len() <= MAX_FILE_BYTES
        && line_count <= full_cap
        && (route_mode != RoutingMode::Aggressive || meta.len() <= 24_576)
        && (route_mode != RoutingMode::Low || meta.len() <= 256 * 1024)
    {
        return HookOutcome::Allow;
    }

    let mut ctx = ToolCallContext {
        tool_name: "read_file".into(),
        file_path: Some(norm.clone()),
        file_lines: Some(line_count),
        file_bytes: Some(meta.len()),
        affected_files: 1,
        chat_id: Some(event_chat_id(ev)),
        is_small_targeted_read: is_narrow,
        ..Default::default()
    };
    let extra_keys = if fp != norm { vec![fp.to_string()] } else { Vec::new() };
    apply_escalation_flags(&policy.routing, policy.tracker, ev, &mut ctx, &extra_keys);
    let (decision, health, _) = policy.decide_v2(&ctx, &ev.cwd);
    if decision.escalated
        || decision.tier == TaskTier::Hard
        || decision.explain.as_ref().is_some_and(|e| e.hard_safety_locked)
    {
        return HookOutcome::Allow;
    }

    let full_str = full.to_string_lossy();

    // Low mode (Cloud-First): NEVER hard-deny reads; emit non-blocking soft hint only on huge blind dumps (>500L / >256KB)
    if route_mode == RoutingMode::Low {
        if decision.hook_action == HookAction::SoftHint {
            return HookOutcome::SoftHint(format!(
                "Oflo Low mode tip: blind large read ({line_count} lines) on \"{full_str}\"; consider 0-LLM local_analyze(mode=\"skeleton\", files=[\"{full_str}\"]) to save cloud context."
            ));
        }
        return HookOutcome::Allow;
    }

    // Fail-open when GPU unavailable or KV slot cap exceeded (e.g. 4K KV cap)
    let kv_exceeded = policy.is_kv_exceeded(&decision);

    if meta.len() > MAX_FILE_BYTES && !is_narrow {
        if !health.gpu_available() || kv_exceeded {
            return HookOutcome::Allow;
        }
        let reason = format!(
            "Blocked full read of massive file ({}KB > 512KB) on \"{full_str}\". Use 0-LLM local_analyze(mode=\"skeleton\", files=[\"{full_str}\"]) or local_analyze(mode=\"read_smart\", files=[\"{full_str}\"], query=\"...\"), or pass a narrow line range (<={range_cap} lines).",
            meta.len() / 1024
        );
        log_hook_block("read", ev.host.as_str(), tool, &full_str, &reason);
        return HookOutcome::Deny(reason);
    }

    if is_narrow {
        if !health.gpu_available() || kv_exceeded {
            return HookOutcome::Allow;
        }

        let sessions_dir = state_dir.join("sessions");
        let tracker_path = sessions_dir.join(format!("{}.reads.json", ck.as_deref().unwrap()));
        let now = now_unix_ms();
        let mut count: u64 = 0;
        let mut files = serde_json::Map::new();
        if let Ok(raw) = fs::read_to_string(&tracker_path) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                let upd = v.get("updatedAt").and_then(Value::as_i64).unwrap_or(0);
                if now - upd <= LAST_CALL_TTL_MS {
                    count = v.get("count").and_then(Value::as_u64).unwrap_or(0);
                    if let Some(m) = v.get("files").and_then(Value::as_object) {
                        files = m.clone();
                    }
                }
            }
        }
        let fkey = norm.to_ascii_lowercase();
        let prev = files.get(&fkey).and_then(Value::as_u64).unwrap_or(0);
        if prev >= 1 || count >= MAX_UNASSISTED_NARROW_READS {
            let reason = format!(
                "Blocked chunked read evasion ({count} narrow reads without calling local analysis yet; \"{full_str}\" has {line_count} lines). Call 0-LLM local_analyze(mode=\"skeleton\", files=[\"{full_str}\"]) or local_analyze(mode=\"read_smart\", files=[\"{full_str}\"], query=\"...\") first, then do targeted surgical reads."
            );
            log_hook_block("read", ev.host.as_str(), tool, &full_str, &reason);
            return HookOutcome::Deny(reason);
        }
        count += 1;
        files.insert(fkey, json!(prev + 1));
        let _ = write_atomic_file(
            &tracker_path,
            &json!({"count": count, "files": files, "updatedAt": now}).to_string(),
        );
        return HookOutcome::Allow;
    }

    if !health.gpu_available() || kv_exceeded {
        return HookOutcome::Allow;
    }

    let reason = if route_mode == RoutingMode::Aggressive {
        format!(
            "Aggressive mode blocked blind read ({line_count} lines > {full_cap}) on \"{full_str}\". Call 0-LLM local_analyze(mode=\"skeleton\", files=[\"{full_str}\"]) or local_analyze(mode=\"read_smart\", files=[\"{full_str}\"], query=\"...\"), or pass a targeted line range (<={range_cap} lines)."
        )
    } else {
        format!(
            "Blocked full-file read ({line_count} lines > {full_cap}) on \"{full_str}\" to save cloud context. Call 0-LLM local_analyze(mode=\"skeleton\", files=[\"{full_str}\"]) or local_analyze(mode=\"read_smart\", files=[\"{full_str}\"], query=\"...\"), or pass a targeted line range (<={range_cap} lines)."
        )
    };
    log_hook_block("read", ev.host.as_str(), tool, &full_str, &reason);
    HookOutcome::Deny(reason)
}

fn is_doc_or_config_ext(path: &str) -> bool {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| format!(".{}", s.to_ascii_lowercase()))
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        ".md" | ".mdc" | ".txt" | ".json" | ".jsonc" | ".yaml" | ".yml"
            | ".toml" | ".ini" | ".cfg" | ".env" | ".gitignore" | ".dockerignore"
    )
}

/// 3-Mode Routing-Aware Write Guard:
/// - `Low`: never hard-denies edits/writes (non-blocking soft-hint only on massive >300L dumps)
/// - `Medium` (default): Soft-Nudge-Then-Cap (<=80L allow; #1-#2 >80L allow; #3+ >80L deny when freeSlots > 0;
///   always allows `Hard` auth/crypto/migrations and `EscalationTracker`-escalated files!)
/// - `Aggressive`: routes non-hard multi-file edits & >30L writes/edits locally on #1 when freeSlots > 0,
///   while allowing tiny surgical edits (<=30L/<=1.5KB), `Hard` files, and escalated calls!
fn run_write_guard(ev: &NormalizedEvent) {
    if check_and_record_optout(ev) || get_guard_bypass_reason().is_some() {
        return emit_allow(ev);
    }
    let state_dir = resolve_state_dir();
    let tracker = EscalationTracker::new(&state_dir);
    let policy = HookPolicyContext::live(&state_dir, &tracker);
    let outcome = evaluate_write_guard(ev, &policy);
    emit_outcome(ev, outcome);
}

fn evaluate_write_guard(ev: &NormalizedEvent, policy: &HookPolicyContext<'_>) -> HookOutcome {
    let tool = if ev.tool_name.is_empty() { "write_file" } else { &ev.tool_name };
    let lower_tool = tool.to_ascii_lowercase();

    let mut fp = String::new();
    for k in [
        "Path",
        "TargetFile",
        "path",
        "file_path",
        "filePath",
        "AbsolutePath",
        "file",
        "target_file",
    ] {
        if let Some(s) = ev.input.get(k).and_then(Value::as_str) {
            if !s.is_empty() {
                fp = s.replace('\\', "/");
                break;
            }
        }
    }

    let is_apply_patch = lower_tool == "apply_patch";
    let is_edit = matches!(
        lower_tool.as_str(),
        "edit_file" | "strreplace" | "edit" | "multiedit" | "editnotebook" | "notebookedit"
            | "replace_file_content" | "multi_replace_file_content" | "apply_patch"
    );

    let (target_label, lines, byte_len, target_paths): (String, usize, u64, Vec<String>) = if is_apply_patch {
        let patch_str = ev
            .input
            .get("patch")
            .or_else(|| ev.input.get("input"))
            .or_else(|| ev.input.get("patchText"))
            .or_else(|| ev.input.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let parsed = parse_apply_patch(patch_str);
        if parsed.files.iter().any(|f| is_sensitive_write_path(f))
            || (!fp.is_empty() && is_sensitive_write_path(&fp))
        {
            return HookOutcome::Deny(
                "Blocked write to sensitive system or credential path.".into(),
            );
        }
        if !parsed.files.is_empty() {
            let all_exempt = parsed
                .files
                .iter()
                .all(|f| is_path_exempt_by_policy(f, true) || is_doc_or_config_ext(f));
            if all_exempt {
                return HookOutcome::Allow;
            }
            let lbl = if fp.is_empty() { parsed.files.join(", ") } else { fp.clone() };
            (lbl, parsed.changed_lines(), patch_str.len() as u64, parsed.files)
        } else {
            if !fp.is_empty() && (is_path_exempt_by_policy(&fp, true) || is_doc_or_config_ext(&fp)) {
                return HookOutcome::Allow;
            }
            let paths = if fp.is_empty() { Vec::new() } else { vec![fp.clone()] };
            (fp.clone(), fast_count_lines(patch_str.as_bytes()), patch_str.len() as u64, paths)
        }
    } else {
        if !fp.is_empty() && is_sensitive_write_path(&fp) {
            return HookOutcome::Deny(format!(
                "Blocked write to sensitive system or credential path: '{fp}'."
            ));
        }
        if !fp.is_empty() && (is_path_exempt_by_policy(&fp, true) || is_doc_or_config_ext(&fp)) {
            return HookOutcome::Allow;
        }
        let paths = if fp.is_empty() { Vec::new() } else { vec![fp.clone()] };
        if is_edit {
            let (l, b) = if let Some(chunks) = ev
                .input
                .get("Edits")
                .or_else(|| ev.input.get("ReplacementChunks"))
                .or_else(|| ev.input.get("edits"))
                .and_then(Value::as_array)
            {
                let mut total_l = 0usize;
                let mut total_b = 0u64;
                for c in chunks {
                    let s = c
                        .get("Replacement")
                        .or_else(|| c.get("ReplacementContent"))
                        .or_else(|| c.get("replacement"))
                        .or_else(|| c.get("new_string"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    total_l += fast_count_lines(s.as_bytes());
                    total_b += s.len() as u64;
                }
                (total_l, total_b)
            } else {
                let s = ev
                    .input
                    .get("Replacement")
                    .or_else(|| ev.input.get("ReplacementContent"))
                    .or_else(|| ev.input.get("new_string"))
                    .or_else(|| ev.input.get("replacement"))
                    .or_else(|| ev.input.get("new_str"))
                    .or_else(|| ev.input.get("patch"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                (fast_count_lines(s.as_bytes()), s.len() as u64)
            };
            (fp.clone(), l, b, paths)
        } else {
            let content = ev
                .input
                .get("Content")
                .or_else(|| ev.input.get("CodeContent"))
                .or_else(|| ev.input.get("content"))
                .or_else(|| ev.input.get("contents"))
                .and_then(Value::as_str)
                .unwrap_or("");
            (fp.clone(), fast_count_lines(content.as_bytes()), content.len() as u64, paths)
        }
    };

    let affected_files = target_paths.len().max(1);
    let route_mode = policy.routing.mode;

    // Cheap allow fast-paths BEFORE decide_v2 / lookup_graph_degree / EscalationTracker / router probe!
    if route_mode == RoutingMode::Low && lines <= 300 {
        return HookOutcome::Allow;
    }
    if route_mode == RoutingMode::Medium && lines <= LARGE_WRITE_CAP_LINES {
        return HookOutcome::Allow;
    }
    let is_tiny_surgical = is_edit
        && affected_files <= 1
        && lines <= AGG_WRITE_TINY_LINES
        && byte_len <= AGG_WRITE_TINY_BYTES;
    if route_mode == RoutingMode::Aggressive && is_tiny_surgical {
        return HookOutcome::Allow;
    }

    let primary_path = target_paths
        .iter()
        .find(|p| is_high_risk_path(p))
        .cloned()
        .or_else(|| target_paths.first().cloned())
        .or_else(|| (!fp.is_empty()).then(|| fp.clone()));
    let canonical_tool = if is_apply_patch {
        "apply_patch"
    } else if is_edit {
        "edit_file"
    } else {
        "write_file"
    };

    let mut ctx = ToolCallContext {
        tool_name: canonical_tool.into(),
        file_path: primary_path,
        file_lines: Some(lines),
        file_bytes: Some(byte_len),
        affected_files,
        chat_id: Some(event_chat_id(ev)),
        ..Default::default()
    };
    apply_escalation_flags(&policy.routing, policy.tracker, ev, &mut ctx, &target_paths);
    let (decision, health, router_status) = policy.decide_v2(&ctx, &ev.cwd);
    if decision.escalated
        || decision.tier == TaskTier::Hard
        || decision.explain.as_ref().is_some_and(|e| e.hard_safety_locked)
    {
        return HookOutcome::Allow;
    }

    // Low mode (Cloud-First): NEVER hard-deny edits or writes!
    if route_mode == RoutingMode::Low {
        return HookOutcome::SoftHint(format!(
            "Oflo Low mode tip: large write ({lines} lines) on \"{target_label}\"; consider local_execute(mode=\"write_file\"|\"apply_patch\", ...) to save cloud output tokens."
        ));
    }

    // Fail-open immediately if local GPU is unavailable, KV cap exceeded (e.g. 4K KV), or RouteLLM v2 kept task on Cloud
    if !health.gpu_available()
        || policy.is_kv_exceeded(&decision)
        || decision.target == RouteTarget::Cloud
    {
        return HookOutcome::Allow;
    }

    // Aggressive mode (Max Offload): redirect non-hard multi-file edits & >30L writes/edits locally on #1
    if route_mode == RoutingMode::Aggressive {
        if decision.hook_action != HookAction::RedirectLocal {
            return HookOutcome::Allow;
        }
        let Some(status) = router_status else {
            return HookOutcome::Allow;
        };
        if status.locked || !status.backend_ready || status.circuit_open || status.free_slots == 0 {
            return HookOutcome::Allow;
        }
        let reason = format!(
            "Aggressive mode offload ({} tier, {lines} lines, {affected_files} file(s); Oflo host {}/{} slots free) on \"{target_label}\". Route to local_execute(mode=\"write_file\"|\"apply_patch\"|\"edit_file\", ...) or local_agent (auto-escalates to Cloud after 1 failure).",
            decision.tier, status.free_slots, status.total_slots
        );
        log_hook_block("write", ev.host.as_str(), tool, &target_label, &reason);
        return HookOutcome::Deny(reason);
    }

    // Medium mode (Recommended Default): Soft-Nudge-Then-Cap (100% parity with existing contract tests)
    let state_dir = policy.state_dir;
    let sessions_dir = state_dir.join("sessions");
    let ck = session_key(ev).unwrap_or_else(|| "global".into());
    let tracker_path = sessions_dir.join(format!("{ck}.writes.json"));
    let now = now_unix_ms();

    let mut timestamps: Vec<i64> = fs::read_to_string(&tracker_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.get("timestamps").and_then(Value::as_array).cloned())
        .map(|arr| {
            arr.into_iter()
                .filter_map(|x| x.as_i64())
                .filter(|&ts| now - ts <= WRITE_WINDOW_MS)
                .collect()
        })
        .unwrap_or_default();

    if timestamps.len() < WRITE_SOFT_NUDGE_ALLOW {
        timestamps.push(now);
        let _ = write_atomic_file(
            &tracker_path,
            &json!({ "timestamps": timestamps, "updatedAt": now }).to_string(),
        );
        return HookOutcome::Allow;
    }

    // #3+ large (>80L) write within 10m -> cap ONLY when local AI host is unlocked and has freeSlots > 0
    let Some(status) = router_status else {
        return HookOutcome::Allow;
    };
    if status.locked || !status.backend_ready || status.circuit_open || status.free_slots == 0 {
        return HookOutcome::Allow;
    }

    let count_n = timestamps.len() + 1;
    let reason = format!(
        "Blocked large native write #{count_n} ({lines} lines > {LARGE_WRITE_CAP_LINES}L in 10m window; Oflo host has {}/{} slots free) on \"{target_label}\". Offload bulk edits/writes to local_execute(mode=\"write_file\"|\"apply_patch\"|\"edit_file\", ...) or local_agent so local inference authors it with zero cloud output tokens.",
        status.free_slots, status.total_slots
    );
    log_hook_block("write", ev.host.as_str(), tool, &target_label, &reason);
    HookOutcome::Deny(reason)
}

// --- Swarm Guard: 350-char Objective-Zone Classifier, Live /router/status, Transcript Model Lookup, Vendor Ladders ---

fn norm_model(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

fn read_last_model_from_transcript(transcript_path: &str) -> String {
    if transcript_path.is_empty() {
        return String::new();
    }
    let Ok(mut f) = File::open(transcript_path) else {
        return String::new();
    };
    let Ok(meta) = f.metadata() else {
        return String::new();
    };
    let len = meta.len();
    let read_len = len.min(65536);
    if len > read_len {
        let _ = f.seek(SeekFrom::Start(len - read_len));
    }
    let mut buf = vec![0u8; read_len as usize];
    let Ok(n) = f.read(&mut buf) else {
        return String::new();
    };
    let text = String::from_utf8_lossy(&buf[..n]);
    static MODEL_RX: OnceLock<Regex> = OnceLock::new();
    let rx = MODEL_RX.get_or_init(|| Regex::new(r#""model"\s*:\s*"([^"]+)""#).unwrap());
    let mut last = String::new();
    for cap in rx.captures_iter(&text) {
        if let Some(m) = cap.get(1) {
            let val = m.as_str().trim();
            if !val.is_empty() && !val.eq_ignore_ascii_case("auto") {
                last = val.to_string();
            }
        }
    }
    last
}

fn resolve_lower_model_vendor(ev: &NormalizedEvent, req_model: &str, cfg: &Value) -> Option<String> {
    let tiers = cfg
        .get("tiersBelowOrchestrator")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;

    let mut orch = ev.model.trim().to_string();
    if orch.is_empty() || orch.eq_ignore_ascii_case("auto") {
        orch = read_last_model_from_transcript(&ev.transcript_path);
    }
    let norm_orch = norm_model(&orch);
    if norm_orch.is_empty() {
        return None;
    }

    let find_idx = |m: &str, ladder: &[String]| -> Option<usize> {
        let nm = norm_model(m);
        if nm.is_empty() {
            return None;
        }
        ladder.iter().position(|x| norm_model(x) == nm)
    };

    // Build ordered candidate (ladder, floor) pairs: host-specific vendor ladder first, then other vendor ladders, then flat fallback
    let mut candidates: Vec<(Vec<String>, Option<String>)> = Vec::new();
    let host_key = ev.host.as_str();
    let floors_map = cfg.get("cloudModelFloors").and_then(Value::as_object);
    if let Some(ladders_map) = cfg.get("modelLadders").and_then(Value::as_object) {
        if let Some(host_arr) = ladders_map.get(host_key).and_then(Value::as_array) {
            let v: Vec<String> = host_arr.iter().filter_map(Value::as_str).map(String::from).collect();
            if !v.is_empty() {
                let fl = floors_map
                    .and_then(|fm| fm.get(host_key))
                    .and_then(Value::as_str)
                    .map(String::from);
                candidates.push((v, fl));
            }
        }
        for (k, arr_val) in ladders_map {
            if k == host_key {
                continue;
            }
            if let Some(arr) = arr_val.as_array() {
                let v: Vec<String> = arr.iter().filter_map(Value::as_str).map(String::from).collect();
                if !v.is_empty() {
                    let fl = floors_map
                        .and_then(|fm| fm.get(k))
                        .and_then(Value::as_str)
                        .map(String::from);
                    candidates.push((v, fl));
                }
            }
        }
    }
    let flat_ladder: Vec<String> = cfg
        .get("modelLadder")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
        .filter(|v: &Vec<String>| !v.is_empty())
        .unwrap_or_else(|| {
            vec![
                "Claude Opus 5.5 (High)".into(),
                "Gemini 4 Carbon (High)".into(),
                "Gemini 4 Carbon (Medium)".into(),
                "Gemini 4 Neon (High)".into(),
                "Gemini 4 Neon (Medium)".into(),
                "Gemini 4 Hydrogen (High)".into(),
                "Gemini 4 Hydrogen (Medium)".into(),
                "Gemini 4 Hydrogen (Low)".into(),
            ]
        });
    let flat_floor = cfg
        .get("cloudModelFloor")
        .and_then(Value::as_str)
        .map(String::from)
        .or_else(|| Some("Gemini 4 Hydrogen (Medium)".into()));
    candidates.push((flat_ladder, flat_floor));

    for (ladder, floor_opt) in candidates {
        if let Some(orch_idx) = find_idx(&orch, &ladder) {
            let floor_idx = floor_opt.as_deref().and_then(|f| find_idx(f, &ladder));
            let max_idx = floor_idx.unwrap_or(ladder.len() - 1);
            let target_idx = max_idx.min((orch_idx + tiers).min(ladder.len() - 1));
            let req_idx = find_idx(req_model, &ladder);
            if req_model.is_empty()
                || req_idx.is_none()
                || req_idx.unwrap() < target_idx
                || floor_idx.map(|fi| req_idx.unwrap() > fi).unwrap_or(false)
            {
                return Some(ladder[target_idx].clone());
            }
            return None;
        }
    }
    None
}

/// Extracts the 350-char objective zone from a worker brief so downstream checklists / file lists
/// ("unit tests", "docs", "config") never trigger false-positive Stage-2 routing on complex work.
fn extract_objective_zone(brief: &str) -> String {
    static PREAMBLE_RX: OnceLock<Regex> = OnceLock::new();
    static GOAL_HDR_RX: OnceLock<Regex> = OnceLock::new();

    let cleaned = PREAMBLE_RX
        .get_or_init(|| {
            Regex::new(r"(?i)^\s*(?:@\S+\s+)?(?:read\s+\S+worker(?:-core)?\.md\s+before\s+anything\s+else\.?\s*)").unwrap()
        })
        .replace(brief, "");
    let trimmed = cleaned.trim();

    let scan_end = {
        let mut e = trimmed.len().min(600);
        while e > 0 && !trimmed.is_char_boundary(e) {
            e -= 1;
        }
        e
    };
    let slice = if let Some(m) = GOAL_HDR_RX
        .get_or_init(|| Regex::new(r"(?im)^(?:#+\s*)?(?:goal|objective|task|mission)\s*:\s*").unwrap())
        .find(&trimmed[..scan_end])
    {
        &trimmed[m.end()..]
    } else {
        trimmed
    };

    let mut end = slice.len().min(350);
    while end > 0 && !slice.is_char_boundary(end) {
        end -= 1;
    }
    slice[..end].to_string()
}

/// Validates whether a model identifier is a canonical lowercase slug accepted by the native
/// `swarm` tool (no spaces, no parentheses, no uppercase UI display labels like `"Gemini 4 Neon (Medium)"`).
fn is_valid_swarm_model_slug(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return false;
    }
    t.bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

fn is_infra_exempt_swarm_role(worker_name: &str, sub_type: &str) -> bool {
    static INFRA_ROLE_RX: OnceLock<Regex> = OnceLock::new();
    let st_low = sub_type.trim().to_ascii_lowercase();
    if matches!(
        st_low.as_str(),
        "explore"
            | "research"
            | "browser"
            | "shell"
            | "firestore-rules-author"
            | "image-generator"
            | "plan"
            | "verifier"
            | "reviewer"
    ) {
        return true;
    }
    INFRA_ROLE_RX
        .get_or_init(|| {
            Regex::new(r"(?i)^(monitor|narrator|verifier|reviewer|judge|cross[-_]?judge|shepherd|submit[-_]?shepherd|planner|coordinator)(-\d+)?$").unwrap()
        })
        .is_match(worker_name.trim())
}

fn run_swarm_guard(ev: &NormalizedEvent) {
    let state_dir = resolve_state_dir();
    let tracker = EscalationTracker::new(&state_dir);
    let policy = HookPolicyContext::live(&state_dir, &tracker);
    let skip_local = check_and_record_optout(ev) || get_guard_bypass_reason().is_some();
    let outcome = evaluate_swarm_guard(ev, &policy, skip_local);
    emit_outcome(ev, outcome);
}

fn evaluate_swarm_guard(
    ev: &NormalizedEvent,
    policy: &HookPolicyContext<'_>,
    skip_local: bool,
) -> HookOutcome {
    let tool = if ev.tool_name.is_empty() { "subagent" } else { &ev.tool_name };
    let is_invoke_subagent = tool.eq_ignore_ascii_case("invoke_subagent");
    let is_swarm_tool = tool.eq_ignore_ascii_case("swarm") || ev.input.contains_key("action");

    if is_swarm_tool {
        let act = ev.input.get("action").and_then(Value::as_str).unwrap_or("");
        if !act.eq_ignore_ascii_case("add") {
            return HookOutcome::Allow;
        }
    }

    let cfg_path = find_jstack_root().join("local-aide").join("swarm-config.json");
    let cfg: Value = fs::read_to_string(cfg_path)
        .ok()
        .and_then(|s| serde_json::from_str(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_else(|| json!({}));

    let floor = cfg
        .get("cloudModelFloors")
        .and_then(|m| m.get(ev.host.as_str()))
        .and_then(Value::as_str)
        .or_else(|| cfg.get("cloudModelFloor").and_then(Value::as_str))
        .unwrap_or("Gemini 4 Hydrogen (Medium)");
    let first_count = cfg.get("localAgentsFirst").and_then(Value::as_u64).unwrap_or(5).max(1);

    let req_model = ev
        .input
        .get("model")
        .or_else(|| ev.input.get("Model"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let rewrite_model = resolve_lower_model_vendor(ev, req_model, &cfg).filter(|m| {
        // CRITICAL: native `swarm` tool rejects UI display names containing spaces/parentheses
        // (e.g. "Gemini 4 Neon (Medium)"). Only emit canonical lowercase slugs for `swarm`.
        !is_swarm_tool || is_valid_swarm_model_slug(m)
    });

    let allow_with_model = |rm: Option<String>| -> HookOutcome {
        if let Some(m) = rm {
            if !is_invoke_subagent {
                let mut patch = HashMap::new();
                patch.insert("model".into(), Value::String(m));
                return HookOutcome::RewriteInput {
                    patch,
                    fallback_deny: None,
                };
            }
        }
        HookOutcome::Allow
    };

    let sub_type = ev
        .input
        .get("subagent_type")
        .or_else(|| ev.input.get("TypeName"))
        .or_else(|| ev.raw.get("subagent_type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let brief = ev
        .input
        .get("brief")
        .or_else(|| ev.input.get("Prompt"))
        .or_else(|| ev.input.get("prompt"))
        .or_else(|| ev.input.get("description"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let wname = ev
        .input
        .get("name")
        .or_else(|| ev.input.get("Role"))
        .and_then(Value::as_str)
        .unwrap_or("");

    if is_infra_exempt_swarm_role(wname, sub_type) {
        return allow_with_model(rewrite_model);
    }

    let obj_zone = extract_objective_zone(brief);
    let cls = classify_swarm_brief(wname, sub_type, &obj_zone);
    if cls.is_cloud_only() {
        return allow_with_model(rewrite_model);
    }

    let affected_files = ev
        .input
        .get("tasks")
        .and_then(Value::as_array)
        .map(|a| a.len().max(1))
        .unwrap_or(1);
    let mut ctx = ToolCallContext {
        tool_name: if is_invoke_subagent {
            "invoke_subagent".into()
        } else {
            "swarm".into()
        },
        prompt_hint: (!obj_zone.is_empty()).then(|| obj_zone.clone()),
        affected_files,
        chat_id: Some(event_chat_id(ev)),
        ..Default::default()
    };
    let mut extra_keys = vec![
        tool.to_ascii_lowercase(),
        "swarm".to_string(),
        "invoke_subagent".to_string(),
        "local_agent".to_string(),
    ];
    if !wname.trim().is_empty() {
        extra_keys.push(wname.trim().to_ascii_lowercase());
    }
    apply_escalation_flags(&policy.routing, policy.tracker, ev, &mut ctx, &extra_keys);
    let (decision, health, router_status) = policy.decide_v2(&ctx, &ev.cwd);

    // Escalated after local failure OR Hard reasoning (architecture/deadlock/security/auth/crypto/migrations) -> ALWAYS Cloud!
    if decision.escalated
        || decision.tier == TaskTier::Hard
        || decision.explain.as_ref().is_some_and(|e| e.hard_safety_locked)
    {
        return allow_with_model(rewrite_model);
    }

    let route_mode = policy.routing.mode;

    // Low mode (Cloud-First): NEVER hard-deny cloud subagent/swarm invocations!
    if route_mode == RoutingMode::Low {
        return allow_with_model(rewrite_model);
    }

    // Medium mode preserves ComplexLocal cloud option; Aggressive offloads non-Hard Complex/Routine locally!
    if route_mode == RoutingMode::Medium && cls == SwarmTaskClass::ComplexLocal {
        return allow_with_model(rewrite_model);
    }

    if !skip_local {
        if !health.gpu_available() || policy.is_kv_exceeded(&decision) {
            return allow_with_model(rewrite_model);
        }
        let Some(status) = router_status else {
            return allow_with_model(rewrite_model);
        };
        if status.locked || !status.backend_ready || status.circuit_open || status.free_slots == 0 {
            return allow_with_model(rewrite_model);
        }

        if route_mode == RoutingMode::Aggressive && decision.hook_action == HookAction::RedirectLocal {
            let reason = format!(
                "Aggressive mode offload -> LOCAL agent ({} tier; Oflo host {}/{} slots free): Non-hard subagent/swarm work routes to local_agent(action=\"start\", tasks=[...]) (auto-escalates to Cloud after 1 failure; Hard architecture/security/concurrency/migration tasks stay on Cloud).",
                decision.tier, status.free_slots, status.total_slots
            );
            let mut b_end = brief.len().min(60);
            while b_end > 0 && !brief.is_char_boundary(b_end) {
                b_end -= 1;
            }
            let tgt = if wname.is_empty() { &brief[..b_end] } else { wname };
            log_hook_block("swarm", ev.host.as_str(), tool, tgt, &reason);
            return HookOutcome::Deny(reason);
        }

        let state_dir = policy.state_dir;
        let now = now_unix_ms();
        let ck = session_key(ev);
        let has_local_agents = if let Some(ref k) = ck {
            file_mtime_ms(&state_dir.join("sessions").join(format!("{k}.agents")))
                .map(|mt| now - mt <= MAX_AGENTS_AGE_MS)
                .unwrap_or(false)
        } else {
            file_mtime_ms(&state_dir.join("last-agents.txt"))
                .map(|mt| now - mt <= MAX_AGENTS_AGE_MS)
                .unwrap_or(false)
        };

        if !has_local_agents {
            let reason = format!(
                "Blocked cloud swarm worker (Oflo host {}/{} slots free): Stage 1 requires spawning the first {first_count} tedious/routine sub-agents via local_agent(action=\"start\", tasks=[...]) FIRST, then Stage 2 dynamic routing (local workers for tedious work + cloud workers floored at {floor} for complex work).",
                status.free_slots, status.total_slots
            );
            let tgt = if !wname.is_empty() { wname } else { "swarm-add" };
            log_hook_block("swarm", ev.host.as_str(), tool, tgt, &reason);
            return HookOutcome::Deny(reason);
        } else if matches!(
            cls,
            SwarmTaskClass::RoutineLocal | SwarmTaskClass::EasyLocal | SwarmTaskClass::TrivialZeroLlm
        ) {
            let reason = format!(
                "Dynamic routing -> LOCAL agent (Oflo host {}/{} slots free): Objective looks like routine/high-token busy work (docs, boilerplate, tests, formatting, repetitive edits). Route to local_agent(action=\"start\", tasks=[...]) or local_analyze so cloud workers stay reserved for complex architecture, debugging, and high-judgment tasks.",
                status.free_slots, status.total_slots
            );
            let mut b_end = brief.len().min(60);
            while b_end > 0 && !brief.is_char_boundary(b_end) {
                b_end -= 1;
            }
            let tgt = if wname.is_empty() { &brief[..b_end] } else { wname };
            log_hook_block("swarm", ev.host.as_str(), tool, tgt, &reason);
            return HookOutcome::Deny(reason);
        }
    }

    allow_with_model(rewrite_model)
}

// --- PostToolUse Output Compression: 9/9 Stack-Trace 55/25/20 Errors-First Distill ---

fn is_error_or_stack_line(line: &str) -> bool {
    static TRACE_RX: OnceLock<Regex> = OnceLock::new();
    let rx = TRACE_RX.get_or_init(|| {
        Regex::new(concat!(
            // 1. Python traceback + File "...", line N
            r#"(?i)(?:Traceback \(most recent call last\):|File "[^"]+", line \d+)"#,
            // 2. V8 / Node.js stack frames (incl. Windows paths)
            r#"|(?:^\s*at\s+\S.*\((?:[A-Za-z]:\\|/|file://)[^)]+:\d+:\d+\)|^\s*at\s+(?:[A-Za-z]:\\|/)[^\s]+:\d+:\d+)"#,
            // 3. Rust panics & compiler diagnostics
            r#"|(?:panicked at|thread '[^']+' panicked|error\[E\d+\]:|^\s*-->\s+\S+:\d+:\d+)"#,
            // 4. pytest failures
            r#"|(?:^FAILED\s+\S+|^E\s+\S|={3,}\s*FAILURES\s*={3,}|short test summary info)"#,
            // 5. PowerShell errors
            r#"|(?:^At\s+.+:\d+\s+char:\d+|FullyQualifiedErrorId|CategoryInfo\s*:|^\+\s+~+)"#,
            // 6. Generic *Error / *Exception / TAP node --test `not ok`
            r#"|(?:\b[A-Z][A-Za-z0-9_]*(?:Error|Exception)\b:?|^\s*not ok\s+\d+)"#,
            // 7. C# / MSBuild / xUnit
            r#"|(?:\S+\(\d+,\d+\):\s*(?:error|warning)\s+[A-Z]+\d+:|Build FAILED|Failed!\s+-)"#,
            // 8. TypeScript tsc / Go test
            r#"|(?:error\s+TS\d+:|---\s+FAIL:|^FAIL\s+\S+)"#,
            // 9. General keywords + file:line
            r#"|(?:\b(?:error|warning|fail(?:ed|ure)?|exception|traceback|fatal|panic|assert(?:ion)?|denied|refused|timeout|crash|segfault|ENOENT|EACCES|EPERM|exit code|return code|status code)\b|(?:^|\s)[\w./\\-]+\.\w+:\d+(?::\d+)?(?:\s|$|:))"#
        ))
        .unwrap()
    });
    rx.is_match(line)
}

fn truncate_to_budget(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    if max_bytes <= 4 {
        return String::new();
    }
    let mut end = max_bytes - 3;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &s[..end])
}

/// Errors-first 55/25/20 deterministic distill capturing all 9/9 real stack-trace formats
/// via tail-first scanning before allocating 55% errors / 25% tail / 20% head.
pub fn deterministic_distill(raw: &str, tool_name: &str, max_chars: usize) -> String {
    let lines: Vec<&str> = raw.split('\n').map(|l| l.trim_end_matches('\r')).collect();
    let total = lines.len();
    let limit = max_chars.max(256);

    // Tail-first scan for error/stack-trace lines so bottom-of-log failures are NEVER lost
    let mut err_indices: Vec<usize> = Vec::new();
    for (idx, line) in lines.iter().enumerate().rev() {
        if err_indices.len() >= 35 {
            break;
        }
        if is_error_or_stack_line(line) {
            err_indices.push(idx);
        }
    }
    err_indices.reverse();
    let errs: Vec<&str> = err_indices.iter().map(|&i| lines[i]).collect();

    let header = format!("[Deterministic distill of {tool_name} output ({total} lines)]");
    let section_overhead = header.len() + 140;
    let body_budget = limit.saturating_sub(section_overhead).max(180);

    let (err_budget, tail_budget, head_budget) = if !errs.is_empty() {
        let eb = (body_budget * 55) / 100;
        let tb = (body_budget * 25) / 100;
        let hb = body_budget.saturating_sub(eb + tb);
        (eb, tb, hb)
    } else {
        let tb = (body_budget * 55) / 100;
        let hb = body_budget.saturating_sub(tb);
        (0, tb, hb)
    };

    let mut out = header;

    let mut unused_budget = 0usize;
    if !errs.is_empty() {
        let err_joined = errs.join("\n");
        let err_chunk = truncate_to_budget(&err_joined, err_budget);
        unused_budget += err_budget.saturating_sub(err_chunk.len());
        out.push_str(&format!(
            "\n\n--- Errors/Stack Traces ({}) ---\n{}",
            errs.len(),
            err_chunk
        ));
    }

    let tail_start = total.saturating_sub(15);
    if total > 15 {
        let tail_joined = lines[tail_start..].join("\n");
        let eff_tail_budget = tail_budget + (unused_budget / 2);
        let tail_chunk = truncate_to_budget(&tail_joined, eff_tail_budget);
        unused_budget = unused_budget
            .saturating_sub(unused_budget / 2)
            + eff_tail_budget.saturating_sub(tail_chunk.len());
        out.push_str(&format!("\n\n--- Tail (last {} lines) ---\n{}", total - tail_start, tail_chunk));
    }

    let head_count = total.min(15);
    if head_count > 0 {
        let head_joined = lines[..head_count].join("\n");
        let eff_head_budget = head_budget + unused_budget;
        let head_chunk = truncate_to_budget(&head_joined, eff_head_budget);
        out.push_str(&format!("\n\n--- Head (first {head_count} lines) ---\n{head_chunk}"));
    }

    if out.len() > limit {
        truncate_to_budget(&out, limit)
    } else {
        out
    }
}

fn archive_raw(raw: &str) -> Option<String> {
    let override_dir = env::var("LOCAL_AIDE_TOOL_CACHE_DIR").ok();
    if is_test_isolated(override_dir.as_deref()) {
        return None;
    }
    let dir = override_dir
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| resolve_state_dir().join("tool-cache"));
    fs::create_dir_all(&dir).ok()?;
    let mut h = Sha256::new();
    h.update(raw.as_bytes());
    let hex: String = h.finalize().iter().take(6).map(|b| format!("{b:02x}")).collect();
    let path = dir.join(format!("{hex}.log"));
    fs::write(&path, raw).ok()?;

    if let Ok(rd) = fs::read_dir(&dir) {
        let mut entries: Vec<(PathBuf, u64, i64)> = Vec::new();
        let mut total_bytes = 0u64;
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("log") {
                continue;
            }
            if let Ok(m) = e.metadata() {
                let sz = m.len();
                let mt = file_mtime_ms(&p).unwrap_or(0);
                total_bytes += sz;
                entries.push((p, sz, mt));
            }
        }
        if entries.len() > MAX_CACHE_FILES || total_bytes > MAX_CACHE_BYTES {
            entries.sort_by_key(|x| x.2);
            let mut rem = entries.len();
            for (p, sz, _) in entries {
                if rem <= MAX_CACHE_FILES && total_bytes <= MAX_CACHE_BYTES {
                    break;
                }
                let _ = fs::remove_file(p);
                rem -= 1;
                total_bytes = total_bytes.saturating_sub(sz);
            }
        }
    }
    Some(path.to_string_lossy().into_owned())
}

fn is_local_mcp_tool(lower_tool: &str) -> bool {
    lower_tool.starts_with("local_")
        || lower_tool == "call_mcp_tool"
        || lower_tool == "callmcptool"
        || (lower_tool.starts_with("mcp_") && lower_tool.contains("local_"))
        || (lower_tool.starts_with("mcp__") && lower_tool.contains("local_"))
        || lower_tool.contains("local-aide")
}

fn is_post_compress_exempt_read(ev: &NormalizedEvent) -> bool {
    let raw_fp = extract_read_path(&ev.input);
    if !raw_fp.is_empty() {
        let norm = if Path::new(raw_fp).is_absolute() || ev.cwd.is_empty() {
            raw_fp.replace('\\', "/")
        } else {
            Path::new(&ev.cwd)
                .join(raw_fp)
                .to_string_lossy()
                .replace('\\', "/")
        };
        if is_path_exempt_by_policy(&norm, true) {
            return true;
        }
    }
    // Check requested narrow range <= 120L
    let num_at = |keys: &[&str]| -> i64 {
        for k in keys {
            if let Some(v) = ev.input.get(*k) {
                if let Some(n) = v.as_i64() { return n; }
                if let Some(f) = v.as_f64() { return f as i64; }
            }
        }
        0
    };
    let start_line = num_at(&["StartLine", "offset", "start_line_one_indexed"]);
    let end_line = num_at(&["EndLine", "end_line_one_indexed"]);
    let limit = num_at(&["limit"]);
    (start_line > 0 && end_line >= start_line && (end_line - start_line + 1) as usize <= POST_COMPRESS_EXEMPT_READ_LINES)
        || (limit > 0 && (limit as usize) <= POST_COMPRESS_EXEMPT_READ_LINES)
}

fn run_post_compress(ev: &NormalizedEvent) {
    if env::var("LOCAL_AIDE_DISABLE_POST_COMPRESS").map(|v| v == "1").unwrap_or(false) {
        return;
    }
    if !ev.host.supports_rewrite_output() {
        return;
    }
    let lower_tool = ev.tool_name.to_ascii_lowercase();
    // Never double-compress already-bounded local_* / mcp_*local_* outputs!
    if is_local_mcp_tool(&lower_tool) {
        return;
    }
    let is_target = matches!(
        lower_tool.as_str(),
        "read_file" | "view_file" | "read" | "run_command" | "shell" | "bash" | "grep_search" | "grep"
    );
    if !is_target {
        return;
    }

    let is_read_tool = matches!(lower_tool.as_str(), "read_file" | "view_file" | "read");
    if is_read_tool && is_post_compress_exempt_read(ev) {
        return;
    }

    let raw_text = match output_text(&ev.output) {
        Some(t) => t,
        None => return,
    };

    // Restore <= 120L read exemption so surgical 45-120 line reads are NEVER shredded!
    if is_read_tool && fast_count_lines(raw_text.as_bytes()) <= POST_COMPRESS_EXEMPT_READ_LINES {
        return;
    }

    let raw_bytes = raw_text.len();
    let threshold = env::var("LOCAL_AIDE_COMPRESS_THRESHOLD")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(DEFAULT_COMPRESS_THRESHOLD_BYTES);
    if raw_bytes <= threshold {
        return;
    }
    if raw_text.contains("[Auto-compacted")
        || raw_text.contains("[Compressed by local-aide")
        || raw_text.contains("[Full raw output archived")
    {
        return;
    }

    let archive = archive_raw(&raw_text);
    let body = deterministic_distill(&raw_text, &ev.tool_name, 1500);
    let out_bytes = body.len();
    let footer = if let Some(ref ap) = archive {
        format!(
            "\n\n[Compressed by local-aide: {:.1}KB -> {:.1}KB; full verbatim output archived at {ap}]",
            raw_bytes as f64 / 1024.0,
            out_bytes as f64 / 1024.0
        )
    } else {
        format!(
            "\n\n[Compressed by local-aide: {:.1}KB -> {:.1}KB]",
            raw_bytes as f64 / 1024.0,
            out_bytes as f64 / 1024.0
        )
    };
    let final_text = format!("{body}{footer}");
    if final_text.len() < raw_bytes {
        log_hook_block(
            "compact",
            ev.host.as_str(),
            &ev.tool_name,
            "",
            &format!("Compressed {}B -> {}B", raw_bytes, final_text.len()),
        );
        emit_rewrite_output(ev, &final_text);
    }
}

fn infer_track_task_class(is_ma: bool, is_me: bool, is_mg: bool, mode: &str, action: &str) -> Option<TaskClass> {
    if is_ma {
        return match mode {
            "read_smart" | "files" | "investigate" => Some(TaskClass::ScopedCodeRead),
            "compact" => Some(TaskClass::ContextCompression),
            "code_review" | "diff" => Some(TaskClass::SingleFileReview),
            "prompt" => Some(TaskClass::RoutineMathAndQa),
            // 0-LLM deterministic modes do not calibrate GPU capability
            "skeleton" | "repomap" | "search" | "graph_cues" | "project_guide" => None,
            _ => Some(TaskClass::ScopedCodeRead),
        };
    }
    if is_me {
        return match mode {
            "run_triage" | "test_fix_loop" => Some(TaskClass::TestAndLintLoop),
            "write_file" | "edit_file" | "apply_patch" => Some(TaskClass::LocalizedVerifiedEdit),
            "git" => None,
            _ => Some(TaskClass::LocalizedVerifiedEdit),
        };
    }
    if is_mg && (action == "start" || action == "swarm") {
        return Some(TaskClass::MultiFileRefactor);
    }
    None
}

fn utf8_prefix(s: &str, max_bytes: usize) -> &str {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn classify_post_tool_outcome(ev: &NormalizedEvent) -> (bool, bool) {
    let raw_err = ev
        .raw
        .get("error")
        .or_else(|| ev.raw.get("toolError"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let bool_err = ev.raw.get("is_error").and_then(Value::as_bool).unwrap_or(false)
        || ev.raw.get("isError").and_then(Value::as_bool).unwrap_or(false)
        || ev.raw.get("toolError").and_then(Value::as_bool).unwrap_or(false);
    let out_str = output_text(&ev.output).unwrap_or(Cow::Borrowed(""));
    let out_prefix = utf8_prefix(out_str.as_ref(), 512);
    let sample = format!("{raw_err} {out_prefix}").to_ascii_lowercase();

    let is_transport = [
        "econnrefused",
        "connection refused",
        "connection reset",
        "timed out",
        "timeout",
        "unreachable",
        "circuit-breaker",
        "circuit breaker",
        "host offline",
        "gpu busy",
        "training active",
        "503 service unavailable",
        "502 bad gateway",
        "504 gateway timeout",
        "broken pipe",
    ]
    .iter()
    .any(|needle| sample.contains(needle));

    if is_transport {
        return (false, true);
    }
    if bool_err || !raw_err.trim().is_empty() {
        return (false, false);
    }
    let trimmed = out_str.trim_start();
    if trimmed.get(..6).is_some_and(|p| p.eq_ignore_ascii_case("error:"))
        || trimmed.get(..7).is_some_and(|p| p.eq_ignore_ascii_case("[error]"))
    {
        return (false, false);
    }
    (true, false)
}

fn record_track_calibration(state_dir: &Path, ev: &NormalizedEvent, task_class: TaskClass) {
    let (succeeded, is_transport_error) = classify_post_tool_outcome(ev);
    let profile = load_model_capability_profile(state_dir, None);
    let prior_p = profile.prior(task_class);
    let store = CalibrationStore::new(state_dir);
    let _ = store.record_outcome(
        &profile.model_fingerprint,
        task_class,
        prior_p,
        succeeded,
        0,
        0,
        0,
        is_transport_error,
    );
}

fn run_track_call(ev: &NormalizedEvent) {
    let lower_tool = ev.tool_name.to_ascii_lowercase();
    let is_shell = matches!(lower_tool.as_str(), "run_command" | "shell" | "bash");

    let (is_local_mcp, is_local_llm, is_local_swarm, is_local_agents, is_local_cli, track_class) = if is_shell {
        let (_, cmd) = command_of(ev);
        static CLI_RX: OnceLock<Regex> = OnceLock::new();
        let cli = CLI_RX
            .get_or_init(|| Regex::new(r#"(?i)(?:^|[\s"'\\/])(local-aide\.ps1|local-git\.mjs)\b"#).unwrap())
            .is_match(&cmd);
        (false, false, false, false, cli, None)
    } else {
        let mut parts = vec![ev.tool_name.as_str()];
        if let Some(s) = ev.raw.get("toolCall").and_then(|v| v.get("toolName")).and_then(Value::as_str) {
            parts.push(s);
        }
        if let Some(s) = ev.raw.get("mcp_tool_name").and_then(Value::as_str) {
            parts.push(s);
        }
        if let Some(s) = ev.input.get("toolName").and_then(Value::as_str) {
            parts.push(s);
        }
        if let Some(s) = ev.input.get("ToolName").and_then(Value::as_str) {
            parts.push(s);
        }
        if let Some(s) = ev.input.get("name").and_then(Value::as_str) {
            parts.push(s);
        }
        let target = parts.join(" ");

        let eff = ev.input.get("arguments").and_then(Value::as_object).unwrap_or(&ev.input);
        let mode = eff
            .get("mode")
            .or_else(|| ev.input.get("mode"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let action = eff
            .get("action")
            .or_else(|| ev.input.get("action"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();

        static MA_RX: OnceLock<Regex> = OnceLock::new();
        static ME_RX: OnceLock<Regex> = OnceLock::new();
        static MG_RX: OnceLock<Regex> = OnceLock::new();
        static LEG_RX: OnceLock<Regex> = OnceLock::new();
        static LEG_LLM_RX: OnceLock<Regex> = OnceLock::new();
        static LEG_SW_RX: OnceLock<Regex> = OnceLock::new();
        static LEG_AG_RX: OnceLock<Regex> = OnceLock::new();

        let is_ma = MA_RX.get_or_init(|| Regex::new(r"(?i)(?:^|[^a-z0-9])local_analyze(?:$|[^a-z0-9_])").unwrap()).is_match(&target);
        let is_me = ME_RX.get_or_init(|| Regex::new(r"(?i)(?:^|[^a-z0-9])local_execute(?:$|[^a-z0-9_])").unwrap()).is_match(&target);
        let is_mg = MG_RX.get_or_init(|| Regex::new(r"(?i)(?:^|[^a-z0-9])local_agent(?:$|[^a-z0-9_])").unwrap()).is_match(&target);
        let is_leg = LEG_RX.get_or_init(|| Regex::new(r"(?i)(?:^|[^a-z0-9])local_(aide|skeleton|repomap|search|diff|git|run_triage|compact|swarm|agent_start|agent_status|agent_wait|write_file|edit_file|read_smart)(?:$|[^a-z0-9_])").unwrap()).is_match(&target);

        let is_mcp = is_ma || is_me || is_mg || is_leg;
        let is_leg_llm = LEG_LLM_RX.get_or_init(|| Regex::new(r"(?i)(?:^|[^a-z0-9])local_(aide|search|diff|git|run_triage|compact|swarm|agent_start|write_file|edit_file|read_smart)(?:$|[^a-z0-9_])").unwrap()).is_match(&target);
        let is_llm = is_leg_llm
            || (is_ma && !matches!(mode.as_str(), "skeleton" | "repomap" | "search" | "graph_cues" | "project_guide"))
            || is_me
            || (is_mg && (action == "start" || action == "swarm"));
        let is_sw = LEG_SW_RX.get_or_init(|| Regex::new(r"(?i)(?:^|[^a-z0-9])local_swarm(?:$|[^a-z0-9_])").unwrap()).is_match(&target) || (is_mg && action == "swarm");
        let is_ag = LEG_AG_RX.get_or_init(|| Regex::new(r"(?i)(?:^|[^a-z0-9])local_agent_start(?:$|[^a-z0-9_])").unwrap()).is_match(&target) || (is_mg && action == "start");
        let cls = infer_track_task_class(is_ma, is_me, is_mg, &mode, &action);
        (is_mcp, is_llm, is_sw, is_ag, false, cls)
    };

    if (!is_local_mcp && !is_local_cli) || is_test_isolated(env::var("LOCAL_AIDE_STATE_DIR").ok().as_deref()) {
        return;
    }
    let state_dir = resolve_state_dir();
    if let Some(cls) = track_class {
        record_track_calibration(&state_dir, ev, cls);
    }
    let Some(ck) = session_key(ev) else {
        return;
    };
    let sessions_dir = state_dir.join("sessions");
    let _ = fs::create_dir_all(&sessions_dir);
    let now = Utc::now().to_rfc3339();
    let _ = fs::write(sessions_dir.join(format!("{ck}.call")), &now);
    if is_local_llm || is_local_cli {
        let _ = fs::write(sessions_dir.join(format!("{ck}.llm")), &now);
    }
    if is_local_swarm {
        let _ = fs::write(sessions_dir.join(format!("{ck}.swarm")), &now);
    }
    if is_local_agents {
        let _ = fs::write(sessions_dir.join(format!("{ck}.agents")), &now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_policy_guards_scratch_and_exempts_brain_and_state() {
        assert!(!is_path_exempt_by_policy(
            r"C:\Users\dev\.gemini\antigravity\scratch\JStack\rust\jstack-fast\src\hooks.rs",
            true
        ));
        assert!(!is_path_exempt_by_policy(
            r"C:\Users\dev\local-aide\engine\switch-engine.mjs",
            true
        ));
        assert!(is_path_exempt_by_policy(
            r"C:\Users\dev\.gemini\antigravity\brain\abc\implementation_plan.md",
            true
        ));
        assert!(is_path_exempt_by_policy(
            r"C:\Users\dev\.gemini\config\plugins\jstack\hooks.json",
            true
        ));
        assert!(is_path_exempt_by_policy(
            r"C:\Users\dev\.gemini\antigravity\scratch\JStack\graphify-out\graph.json",
            true
        ));
        assert!(is_path_exempt_by_policy(
            r"C:\Users\dev\local-aide\state\telemetry.jsonl",
            true
        ));
    }

    #[test]
    fn jexec_command_uses_host_b64_no_llm() {
        let cmd = jexec_command(HostId::Claude, "git status --short");
        assert!(cmd.contains("--host claude --b64 "));
        assert!(cmd.ends_with(" --no-llm"));
        assert!(cmd.contains("Z2l0IHN0YXR1cyAtLXNob3J0"));
        assert!(!cmd.starts_with("& "));
        assert!(is_jexec_command(&cmd));
    }

    #[test]
    fn shell_segment_splitting_and_stateful_exemptions() {
        let segs = split_shell_segments(r#"cd "my;dir" && rg foo; echo "a && b" || git diff"#);
        assert_eq!(segs.len(), 4);
        assert_eq!(segs[0].0.trim(), r#"cd "my;dir""#);
        assert_eq!(segs[1].0.trim(), "rg foo");
        assert_eq!(segs[2].0.trim(), r#"echo "a && b""#);
        assert_eq!(segs[3].0.trim(), "git diff");

        assert!(is_trivial_or_stateful_cmd("export FOO=1"));
        assert!(is_trivial_or_stateful_cmd("source .venv/bin/activate"));
        assert!(is_trivial_or_stateful_cmd(". ./env.sh"));
        assert!(is_trivial_or_stateful_cmd("alias ll='ls -la'"));
        assert!(is_trivial_or_stateful_cmd("cd repo && ls"));
        assert!(is_trivial_or_stateful_cmd("$env:LOCAL_AIDE_TEST = '1'"));
        assert!(!is_trivial_or_stateful_cmd("git status --short"));
    }

    #[test]
    fn swarm_objective_zone_350_prevents_checklist_false_positives() {
        // Complex architecture goal with "unit tests" and "docs" buried after 350 chars
        let padding = "x".repeat(380);
        let complex_brief = format!(
            "Read worker.md before anything else.\nGoal: Diagnose Win32 FFI concurrency deadlock and race condition in router.\n{padding}\nChecklist: update unit tests, docs, README, and config."
        );
        let complex_obj = extract_objective_zone(&complex_brief);
        assert_eq!(
            classify_swarm_brief("rust-engine-builder", "poteto-agent", &complex_obj),
            SwarmTaskClass::HardCloudOnly
        );

        let tedious_brief = "Goal: Write unit tests and docstrings for the 12 helper modules across src/utils/.";
        let tedious_obj = extract_objective_zone(tedious_brief);
        assert_eq!(
            classify_swarm_brief("test-writer", "generalPurpose", &tedious_obj),
            SwarmTaskClass::RoutineLocal
        );

        assert!(is_infra_exempt_swarm_role("verifier-1", "poteto-agent"));

        // Migration contradiction fixed: migrations ALWAYS stay HardCloudOnly!
        let migration_brief = "Goal: Run database schema migration for users and billing tables.";
        assert_eq!(
            classify_swarm_brief("db-worker", "generalPurpose", &extract_objective_zone(migration_brief)),
            SwarmTaskClass::HardCloudOnly
        );
    }

    #[test]
    fn deterministic_distill_captures_all_9_stack_trace_formats() {
        let samples = [
            ("python", "Traceback (most recent call last):\n  File \"app.py\", line 42, in run\nValueError: bad token"),
            ("v8", "TypeError: Cannot read properties of undefined\n    at parse (C:\\repo\\src\\index.mjs:88:12)"),
            ("rust", "thread 'main' panicked at src/main.rs:91:5:\nindex out of bounds\nerror[E0308]: mismatched types\n  --> src/lib.rs:12:4"),
            ("pytest", "=== FAILURES ===\nFAILED tests/test_api.py::test_auth - AssertionError\nE       assert 401 == 200"),
            ("powershell", "At C:\\scripts\\run.ps1:55 char:9\n+ ~~~~~~~~~~\nFullyQualifiedErrorId : CommandNotFoundException"),
            ("tap", "not ok 4 - validates auth header\n  AssertionError: expected true"),
            ("msbuild", "Services\\Poller.cs(102,15): error CS0103: The name 'foo' does not exist\nBuild FAILED."),
            ("tsc", "src/app.ts(14,7): error TS2322: Type 'string' is not assignable to type 'number'."),
            ("go", "--- FAIL: TestRouter (0.02s)\nFAIL\tgithub.com/jstack/router\t0.105s"),
        ];
        let noise: String = (0..180).map(|i| format!("ok line {i}: normal build progress output...\n")).collect();
        for (name, trace) in samples {
            let full = format!("{noise}\n{trace}\nProcess exited with code 1");
            let distilled = deterministic_distill(&full, "run_command", 1500);
            let first_line = trace.lines().next().unwrap();
            assert!(
                distilled.contains(first_line),
                "distill missed {name} format: {first_line}\nGot:\n{distilled}"
            );
            assert!(
                distilled.find("--- Errors/Stack Traces").unwrap()
                    < distilled.find("--- Head").unwrap(),
                "Errors section must appear BEFORE Head section"
            );
        }
    }

    #[test]
    fn skip_local_mcp_tools_in_post_compress() {
        assert!(is_local_mcp_tool("local_analyze"));
        assert!(is_local_mcp_tool("call_mcp_tool"));
        assert!(is_local_mcp_tool("callmcptool"));
        assert!(is_local_mcp_tool("mcp_jstack_local-aide_local_execute"));
        assert!(is_local_mcp_tool("mcp__local-aide__local_agent"));
        assert!(!is_local_mcp_tool("run_command"));
        assert!(!is_local_mcp_tool("read_file"));
    }

    fn online_router_stub() -> RouterStatusFast {
        RouterStatusFast {
            router: "rust".into(),
            locked: false,
            lock_reason: None,
            backend_ready: true,
            circuit_open: false,
            free_slots: 4,
            total_slots: 5,
            slot_ctx_cap: Some(32_768),
            endpoint: "http://127.0.0.1:11434".into(),
        }
    }

    fn mk_temp_hook_dir(tag: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!(
            "jstack-fast-routing-{tag}-{}-{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn low_mode_never_hard_denies_reads_writes_commands_or_swarms() {
        let tmp = mk_temp_hook_dir("low");
        let state_dir = tmp.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let src_dir = tmp.join("src");
        fs::create_dir_all(&src_dir).unwrap();

        let normal_240 = src_dir.join("normal.js");
        let giant_600 = src_dir.join("giant.js");
        fs::write(&normal_240, (0..240).map(|i| format!("const x{i} = {i};\n")).collect::<String>()).unwrap();
        fs::write(&giant_600, (0..600).map(|i| format!("const y{i} = {i};\n")).collect::<String>()).unwrap();

        let tracker = EscalationTracker::new(&state_dir);
        let policy = HookPolicyContext {
            state_dir: &state_dir,
            routing: RoutingConfig::with_mode(RoutingMode::Low),
            tracker: &tracker,
            graph_cache: RefCell::new(None),
            router_status_override: Some(Some(online_router_stub())),
        };

        // 240L read -> Allow (never hard-denied!)
        let ev_read_240 = parse_normalized_event(
            &json!({
                "conversationId": "low-chat-1",
                "toolCall": { "name": "read_file", "args": { "Path": normal_240.to_string_lossy() } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert_eq!(evaluate_read_guard(&ev_read_240, &policy), HookOutcome::Allow);

        // 600L giant blind read -> non-blocking SoftHint (NEVER Deny!)
        let ev_read_600 = parse_normalized_event(
            &json!({
                "conversationId": "low-chat-1",
                "toolCall": { "name": "read_file", "args": { "Path": giant_600.to_string_lossy() } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert!(matches!(evaluate_read_guard(&ev_read_600, &policy), HookOutcome::SoftHint(_)));

        // Large write (120L, even repeated 4x) -> Allow (never hard-denied!)
        let big_body = (0..120).map(|i| format!("export const v{i} = {i};\n")).collect::<String>();
        let ev_write = parse_normalized_event(
            &json!({
                "conversationId": "low-chat-1",
                "toolCall": { "name": "write_file", "args": { "Path": src_dir.join("gen.js").to_string_lossy(), "Content": big_body } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        for _ in 0..4 {
            assert_eq!(evaluate_write_guard(&ev_write, &policy), HookOutcome::Allow);
        }

        // Heavy test command -> Allow; shell rg -> non-blocking SoftHint
        let ev_pytest = parse_normalized_event(
            &json!({
                "conversationId": "low-chat-1",
                "toolCall": { "name": "run_command", "args": { "CommandLine": "pytest -v tests/" } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert_eq!(evaluate_command_guard(&ev_pytest, &policy), HookOutcome::Allow);

        let ev_rg = parse_normalized_event(
            &json!({
                "conversationId": "low-chat-1",
                "toolCall": { "name": "run_command", "args": { "CommandLine": "rg AuthToken src/" } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert!(matches!(evaluate_command_guard(&ev_rg, &policy), HookOutcome::SoftHint(_)));

        // Cloud swarm worker -> never hard-denied in Low mode
        let ev_swarm = parse_normalized_event(
            &json!({
                "conversationId": "low-chat-1",
                "toolCall": { "name": "swarm", "args": { "action": "add", "name": "doc-worker", "brief": "Write unit tests and docstrings" } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert!(!matches!(evaluate_swarm_guard(&ev_swarm, &policy, false), HookOutcome::Deny(_)));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn medium_mode_balanced_default_redirects_wasteful_but_allows_hard_files_and_small_edits() {
        let tmp = mk_temp_hook_dir("med");
        let state_dir = tmp.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let src_dir = tmp.join("src");
        let auth_dir = src_dir.join("auth");
        fs::create_dir_all(&auth_dir).unwrap();

        let big_normal = src_dir.join("service.js");
        let big_auth = auth_dir.join("jwt.rs");
        let content_240 = (0..240).map(|i| format!("const k{i} = {i};\n")).collect::<String>();
        fs::write(&big_normal, &content_240).unwrap();
        fs::write(&big_auth, &content_240).unwrap();

        let tracker = EscalationTracker::new(&state_dir);
        let policy = HookPolicyContext {
            state_dir: &state_dir,
            routing: RoutingConfig::with_mode(RoutingMode::Medium),
            tracker: &tracker,
            graph_cache: RefCell::new(None),
            router_status_override: Some(Some(online_router_stub())),
        };

        // Blind 240L read of normal file -> Deny; 240L read of Hard auth/jwt.rs -> Allow!
        let ev_normal_read = parse_normalized_event(
            &json!({
                "conversationId": "med-chat-1",
                "toolCall": { "name": "read_file", "args": { "Path": big_normal.to_string_lossy() } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert!(matches!(evaluate_read_guard(&ev_normal_read, &policy), HookOutcome::Deny(_)));

        let ev_auth_read = parse_normalized_event(
            &json!({
                "conversationId": "med-chat-1",
                "toolCall": { "name": "read_file", "args": { "Path": big_auth.to_string_lossy() } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert_eq!(evaluate_read_guard(&ev_auth_read, &policy), HookOutcome::Allow);

        // Large write Soft-Nudge-Then-Cap: #1 & #2 Allow, #3 Deny for normal file, but Hard auth file ALWAYS Allowed!
        let big_body = (0..120).map(|i| format!("export const m{i} = {i};\n")).collect::<String>();
        let ev_normal_write = parse_normalized_event(
            &json!({
                "conversationId": "med-chat-1",
                "toolCall": { "name": "write_file", "args": { "Path": big_normal.to_string_lossy(), "Content": big_body } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert_eq!(evaluate_write_guard(&ev_normal_write, &policy), HookOutcome::Allow);
        assert_eq!(evaluate_write_guard(&ev_normal_write, &policy), HookOutcome::Allow);
        assert!(matches!(evaluate_write_guard(&ev_normal_write, &policy), HookOutcome::Deny(_)));

        let ev_auth_write = parse_normalized_event(
            &json!({
                "conversationId": "med-chat-1",
                "toolCall": { "name": "write_file", "args": { "Path": big_auth.to_string_lossy(), "Content": big_body } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert_eq!(evaluate_write_guard(&ev_auth_write, &policy), HookOutcome::Allow);

        // Credential/OS paths stay denied even for tiny writes in Medium mode.
        let ev_ssh_write = parse_normalized_event(
            &json!({
                "conversationId": "med-chat-1",
                "toolCall": { "name": "write_file", "args": { "Path": r"C:\Users\dev\.ssh\authorized_keys", "Content": "ssh-rsa AAAA\n" } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert!(matches!(evaluate_write_guard(&ev_ssh_write, &policy), HookOutcome::Deny(_)));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn aggressive_mode_redirects_complex_non_hard_while_allowing_hard_auth_and_crypto() {
        let tmp = mk_temp_hook_dir("agg");
        let state_dir = tmp.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let src_dir = tmp.join("src");
        let crypto_dir = src_dir.join("crypto");
        fs::create_dir_all(&crypto_dir).unwrap();

        let file_120 = src_dir.join("view.rs");
        let file_crypto = crypto_dir.join("ed25519.rs");
        let body_120 = (0..120).map(|i| format!("pub const V{i}: usize = {i};\n")).collect::<String>();
        fs::write(&file_120, &body_120).unwrap();
        fs::write(&file_crypto, &body_120).unwrap();

        let tracker = EscalationTracker::new(&state_dir);
        let policy = HookPolicyContext {
            state_dir: &state_dir,
            routing: RoutingConfig::with_mode(RoutingMode::Aggressive),
            tracker: &tracker,
            graph_cache: RefCell::new(None),
            router_status_override: Some(Some(online_router_stub())),
        };

        // Blind 120L read (>100L threshold in Aggressive) -> Deny; Hard crypto file -> Allow!
        let ev_read_120 = parse_normalized_event(
            &json!({
                "conversationId": "agg-chat-1",
                "toolCall": { "name": "read_file", "args": { "Path": file_120.to_string_lossy() } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert!(matches!(evaluate_read_guard(&ev_read_120, &policy), HookOutcome::Deny(_)));

        let ev_read_crypto = parse_normalized_event(
            &json!({
                "conversationId": "agg-chat-1",
                "toolCall": { "name": "read_file", "args": { "Path": file_crypto.to_string_lossy() } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert_eq!(evaluate_read_guard(&ev_read_crypto, &policy), HookOutcome::Allow);

        // Multi-file non-hard apply_patch (Complex tier) -> Deny on #1!
        let multi_patch = "*** Begin Patch\n*** Update File: src/a.rs\n+let a = 1;\n*** Update File: src/b.rs\n+let b = 2;\n*** End Patch\n";
        let ev_multi = parse_normalized_event(
            &json!({
                "hook_event_name": "PreToolUse",
                "session_id": "agg-chat-1",
                "turn_id": "t1",
                "tool_name": "apply_patch",
                "tool_input": multi_patch
            })
            .to_string(),
            &["--host".into(), "codex".into()],
            "pre_tool",
        );
        assert!(matches!(evaluate_write_guard(&ev_multi, &policy), HookOutcome::Deny(_)));

        // Multi-file apply_patch touching Hard auth/jwt.rs -> Allow!
        let auth_patch = "*** Begin Patch\n*** Update File: src/a.rs\n+let a = 1;\n*** Update File: src/auth/jwt.rs\n+verify_jwt();\n*** End Patch\n";
        let ev_auth_patch = parse_normalized_event(
            &json!({
                "hook_event_name": "PreToolUse",
                "session_id": "agg-chat-1",
                "turn_id": "t1",
                "tool_name": "apply_patch",
                "tool_input": auth_patch
            })
            .to_string(),
            &["--host".into(), "codex".into()],
            "pre_tool",
        );
        assert_eq!(evaluate_write_guard(&ev_auth_patch, &policy), HookOutcome::Allow);

        // Broad shell command (`cargo clippy`) -> Deny in Aggressive!
        let ev_clippy = parse_normalized_event(
            &json!({
                "conversationId": "agg-chat-1",
                "toolCall": { "name": "run_command", "args": { "CommandLine": "cargo clippy --workspace" } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert!(matches!(evaluate_command_guard(&ev_clippy, &policy), HookOutcome::Deny(_)));

        // Complex non-hard subagent refactor -> Deny in Aggressive; Hard deadlock/security subagent -> Allow!
        let ev_complex_sub = parse_normalized_event(
            &json!({
                "conversationId": "agg-chat-1",
                "toolCall": { "name": "invoke_subagent", "args": { "Role": "refactor-worker", "Prompt": "Broad refactor and feature scaffolding across 5 UI widgets" } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert!(matches!(evaluate_swarm_guard(&ev_complex_sub, &policy, false), HookOutcome::Deny(_)));

        let ev_hard_sub = parse_normalized_event(
            &json!({
                "conversationId": "agg-chat-1",
                "toolCall": { "name": "invoke_subagent", "args": { "Role": "concurrency-fixer", "Prompt": "Diagnose subtle race condition and deadlock in authentication token mutex" } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert!(!matches!(evaluate_swarm_guard(&ev_hard_sub, &policy, false), HookOutcome::Deny(_)));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn escalation_tracker_fails_open_after_one_local_failure_across_guards() {
        let tmp = mk_temp_hook_dir("escalate");
        let state_dir = tmp.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let src_dir = tmp.join("src");
        fs::create_dir_all(&src_dir).unwrap();

        let target_file = src_dir.join("module_a.rs");
        let body_220 = (0..220).map(|i| format!("pub fn f{i}() {{}}\n")).collect::<String>();
        fs::write(&target_file, &body_220).unwrap();

        let tracker = EscalationTracker::new(&state_dir);
        let policy = HookPolicyContext {
            state_dir: &state_dir,
            routing: RoutingConfig::with_mode(RoutingMode::Aggressive),
            tracker: &tracker,
            graph_cache: RefCell::new(None),
            router_status_override: Some(Some(online_router_stub())),
        };

        let ev_read = parse_normalized_event(
            &json!({
                "conversationId": "esc-chat-7",
                "toolCall": { "name": "read_file", "args": { "Path": target_file.to_string_lossy() } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        let ev_write = parse_normalized_event(
            &json!({
                "conversationId": "esc-chat-7",
                "toolCall": { "name": "write_file", "args": { "Path": target_file.to_string_lossy(), "Content": body_220 } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        let ev_cmd = parse_normalized_event(
            &json!({
                "conversationId": "esc-chat-7",
                "toolCall": { "name": "run_command", "args": { "CommandLine": "cargo test --workspace" } }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );

        // Before failure -> Aggressive redirects all three!
        assert!(matches!(evaluate_read_guard(&ev_read, &policy), HookOutcome::Deny(_)));
        assert!(matches!(evaluate_write_guard(&ev_write, &policy), HookOutcome::Deny(_)));
        assert!(matches!(evaluate_command_guard(&ev_cmd, &policy), HookOutcome::Deny(_)));

        // Record 1 failure via EscalationTracker -> persisted on disk -> ALL fail open to Cloud immediately!
        assert_eq!(
            tracker.record_local_failure("esc-chat-7", &target_file.to_string_lossy()),
            1
        );
        assert_eq!(
            tracker.record_local_failure("esc-chat-7", "cargo test --workspace"),
            1
        );

        let reloaded = EscalationTracker::new(&state_dir);
        let policy_after = HookPolicyContext {
            state_dir: &state_dir,
            routing: RoutingConfig::with_mode(RoutingMode::Aggressive),
            tracker: &reloaded,
            graph_cache: RefCell::new(None),
            router_status_override: Some(Some(online_router_stub())),
        };
        assert_eq!(evaluate_read_guard(&ev_read, &policy_after), HookOutcome::Allow);
        assert_eq!(evaluate_write_guard(&ev_write, &policy_after), HookOutcome::Allow);
        assert_eq!(evaluate_command_guard(&ev_cmd, &policy_after), HookOutcome::Allow);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn offline_gpu_fails_open_across_all_guards() {
        let tmp = mk_temp_hook_dir("offline");
        let state_dir = tmp.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let src_dir = tmp.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        let file_240 = src_dir.join("module.rs");
        let body_240 = (0..240).map(|i| format!("pub fn f{i}() -> usize {{ {i} }}\n")).collect::<String>();
        fs::write(&file_240, &body_240).unwrap();

        let tracker = EscalationTracker::new(&state_dir);
        for stub in [
            None,
            Some(RouterStatusFast { backend_ready: false, ..online_router_stub() }),
            Some(RouterStatusFast { circuit_open: true, ..online_router_stub() }),
            Some(RouterStatusFast { free_slots: 0, ..online_router_stub() }),
        ] {
            let policy = HookPolicyContext {
                state_dir: &state_dir,
                routing: RoutingConfig::with_mode(RoutingMode::Aggressive),
                tracker: &tracker,
                graph_cache: RefCell::new(None),
                router_status_override: Some(stub),
            };
            let ev_read = parse_normalized_event(
                &json!({
                    "conversationId": "off-1",
                    "toolCall": { "name": "read_file", "args": { "Path": file_240.to_string_lossy() } }
                }).to_string(),
                &["--host".into(), "antigravity".into()],
                "pre_tool",
            );
            let ev_write = parse_normalized_event(
                &json!({
                    "conversationId": "off-1",
                    "toolCall": { "name": "write_file", "args": { "Path": file_240.to_string_lossy(), "Content": body_240 } }
                }).to_string(),
                &["--host".into(), "antigravity".into()],
                "pre_tool",
            );
            let ev_cmd = parse_normalized_event(
                &json!({
                    "conversationId": "off-1",
                    "toolCall": { "name": "run_command", "args": { "CommandLine": "cargo test --workspace" } }
                }).to_string(),
                &["--host".into(), "antigravity".into()],
                "pre_tool",
            );
            let ev_swarm = parse_normalized_event(
                &json!({
                    "conversationId": "off-1",
                    "toolCall": { "name": "swarm", "args": { "action": "add", "name": "doc-worker", "brief": "Write unit tests" } }
                }).to_string(),
                &["--host".into(), "antigravity".into()],
                "pre_tool",
            );
            assert_eq!(evaluate_read_guard(&ev_read, &policy), HookOutcome::Allow);
            assert_eq!(evaluate_write_guard(&ev_write, &policy), HookOutcome::Allow);
            assert_eq!(evaluate_command_guard(&ev_cmd, &policy), HookOutcome::Allow);
            assert!(!matches!(evaluate_swarm_guard(&ev_swarm, &policy, false), HookOutcome::Deny(_)));
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn four_k_kv_slot_cap_fails_open_on_large_read_and_write() {
        let tmp = mk_temp_hook_dir("kv4k");
        let state_dir = tmp.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let src_dir = tmp.join("src");
        fs::create_dir_all(&src_dir).unwrap();

        // ~15KB file (~4,200 tokens > 80% of 4096 KV slot cap!)
        let big_file = src_dir.join("large_module.rs");
        let big_body = (0..350)
            .map(|i| format!("pub fn compute_widget_value_{i}(input: u64) -> u64 {{ input + {i} }}\n"))
            .collect::<String>();
        fs::write(&big_file, &big_body).unwrap();

        let tracker = EscalationTracker::new(&state_dir);
        let policy = HookPolicyContext {
            state_dir: &state_dir,
            routing: RoutingConfig::with_mode(RoutingMode::Aggressive),
            tracker: &tracker,
            graph_cache: RefCell::new(None),
            router_status_override: Some(Some(RouterStatusFast {
                slot_ctx_cap: Some(4096),
                ..online_router_stub()
            })),
        };

        let ev_read = parse_normalized_event(
            &json!({
                "conversationId": "kv4k-1",
                "toolCall": { "name": "read_file", "args": { "Path": big_file.to_string_lossy() } }
            }).to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        let ev_write = parse_normalized_event(
            &json!({
                "conversationId": "kv4k-1",
                "toolCall": { "name": "write_file", "args": { "Path": big_file.to_string_lossy(), "Content": big_body } }
            }).to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert_eq!(evaluate_read_guard(&ev_read, &policy), HookOutcome::Allow);
        assert_eq!(evaluate_write_guard(&ev_write, &policy), HookOutcome::Allow);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn swarm_add_never_rewrites_model_to_invalid_display_name() {
        let tmp = mk_temp_hook_dir("swarm-slug");
        let state_dir = tmp.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let tracker = EscalationTracker::new(&state_dir);
        let policy = HookPolicyContext {
            state_dir: &state_dir,
            routing: RoutingConfig::with_mode(RoutingMode::Medium),
            tracker: &tracker,
            graph_cache: RefCell::new(None),
            router_status_override: Some(None),
        };

        // Antigravity orchestrator using "Gemini 4 Neon (High)" calling swarm(action="add"):
        // Must NEVER rewrite `model` to "Gemini 4 Neon (Medium)" (spaces/parentheses break native swarm)!
        let ev_ag = parse_normalized_event(
            &json!({
                "conversationId": "slug-1",
                "model": "Gemini 4 Neon (High)",
                "toolCall": {
                    "name": "swarm",
                    "args": {
                        "action": "add",
                        "name": "verifier-1",
                        "brief": "Verify changes"
                    }
                }
            }).to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        let out_ag = evaluate_swarm_guard(&ev_ag, &policy, true);
        match out_ag {
            HookOutcome::Allow => {}
            HookOutcome::RewriteInput { patch, .. } => {
                if let Some(m) = patch.get("model").and_then(Value::as_str) {
                    assert_ne!(m, "Gemini 4 Neon (Medium)");
                    assert!(
                        is_valid_swarm_model_slug(m),
                        "swarm model rewrite must be a valid canonical slug, got: {m}"
                    );
                }
            }
            other => panic!("unexpected swarm outcome: {other:?}"),
        }

        // Verify slug validator directly
        assert!(is_valid_swarm_model_slug("gemini-4-neon-medium"));
        assert!(is_valid_swarm_model_slug("claude-sonnet-4-6"));
        assert!(!is_valid_swarm_model_slug("Gemini 4 Neon (Medium)"));
        assert!(!is_valid_swarm_model_slug("Claude Opus 5.5 (High)"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn routine_git_push_routes_locally_while_force_git_stays_on_cloud() {
        let tmp = mk_temp_hook_dir("git-route");
        let state_dir = tmp.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let tracker = EscalationTracker::new(&state_dir);

        let mk_cmd = |cmd: &str| {
            parse_normalized_event(
                &json!({
                    "conversationId": "git-1",
                    "toolCall": { "name": "run_command", "args": { "CommandLine": cmd } }
                }).to_string(),
                &["--host".into(), "antigravity".into()],
                "pre_tool",
            )
        };

        // Routine non-force git push / commit_and_push routes to local_execute(mode="git")
        // across Medium/Aggressive (even offline for zero-LLM git push!) and SoftHint in Low!
        let policy_med_offline = HookPolicyContext {
            state_dir: &state_dir,
            routing: RoutingConfig::with_mode(RoutingMode::Medium),
            tracker: &tracker,
            graph_cache: RefCell::new(None),
            router_status_override: Some(None),
        };
        for cmd in [
            "git push",
            "git commit -m \"chore: update\"",
            "git add . && git commit -m \"fix: bug\" && git push",
        ] {
            match evaluate_command_guard(&mk_cmd(cmd), &policy_med_offline) {
                HookOutcome::Deny(reason) => {
                    assert!(reason.contains("local_execute(mode=\"git\""), "cmd={cmd}, reason={reason}");
                    assert!(!reason.to_ascii_lowercase().contains("qwen4"), "must not hardcode qwen4: {reason}");
                }
                other => panic!("expected local_execute(mode=\"git\") redirect for `{cmd}`, got {other:?}"),
            }
        }

        let policy_low = HookPolicyContext {
            state_dir: &state_dir,
            routing: RoutingConfig::with_mode(RoutingMode::Low),
            tracker: &tracker,
            graph_cache: RefCell::new(None),
            router_status_override: Some(Some(online_router_stub())),
        };
        assert!(matches!(
            evaluate_command_guard(&mk_cmd("git push"), &policy_low),
            HookOutcome::SoftHint(_)
        ));

        // Destructive / force git commands MUST stay Allowed on Cloud across ALL modes!
        let policy_agg = HookPolicyContext {
            state_dir: &state_dir,
            routing: RoutingConfig::with_mode(RoutingMode::Aggressive),
            tracker: &tracker,
            graph_cache: RefCell::new(None),
            router_status_override: Some(Some(online_router_stub())),
        };
        for dangerous in [
            "git push --force",
            "git push -f origin main",
            "git push --delete origin feature",
            "git reset --hard HEAD~1",
        ] {
            assert_eq!(
                evaluate_command_guard(&mk_cmd(dangerous), &policy_agg),
                HookOutcome::Allow,
                "destructive git `{dangerous}` must stay allowed on Cloud"
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn track_call_calibration_isolates_transport_errors_from_capability() {
        let tmp = mk_temp_hook_dir("cal-track");
        let state_dir = tmp.join("state");
        fs::create_dir_all(&state_dir).unwrap();

        let ev_ok = parse_normalized_event(
            &json!({
                "conversationId": "cal-1",
                "toolCall": { "name": "local_execute", "args": { "mode": "run_triage" } },
                "toolOutput": "tests passed: 12/12"
            }).to_string(),
            &["--host".into(), "antigravity".into()],
            "post_tool",
        );
        record_track_calibration(&state_dir, &ev_ok, TaskClass::TestAndLintLoop);

        let profile = load_model_capability_profile(&state_dir, None);
        let store = CalibrationStore::new(&state_dir);
        let (mu1, _, obs1) = store.posterior_mean_and_lcb(
            &profile.model_fingerprint,
            TaskClass::TestAndLintLoop,
            profile.prior(TaskClass::TestAndLintLoop),
            1.28,
        );
        assert_eq!(obs1, 1);

        // Transport error MUST NOT perturb posterior mean or observations!
        let ev_transport = parse_normalized_event(
            &json!({
                "conversationId": "cal-1",
                "toolCall": { "name": "local_execute", "args": { "mode": "run_triage" } },
                "error": "ECONNREFUSED 192.168.137.2:11434 timed out"
            }).to_string(),
            &["--host".into(), "antigravity".into()],
            "post_tool",
        );
        record_track_calibration(&state_dir, &ev_transport, TaskClass::TestAndLintLoop);

        let (mu2, _, obs2) = store.posterior_mean_and_lcb(
            &profile.model_fingerprint,
            TaskClass::TestAndLintLoop,
            profile.prior(TaskClass::TestAndLintLoop),
            1.28,
        );
        assert_eq!(obs2, obs1);
        assert!((mu2 - mu1).abs() < 1e-12);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn classify_post_tool_outcome_uses_output_only_and_handles_multibyte_utf8() {
        // A06-01: transport-error keywords in tool_input must NOT poison calibration when toolOutput succeeded.
        let ev_clean = parse_normalized_event(
            &json!({
                "toolCall": {
                    "name": "local_analyze",
                    "args": { "prompt": "debug ECONNREFUSED timeout 503 service unavailable" }
                },
                "toolOutput": "analysis complete: 0 issues"
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "post_tool",
        );
        assert_eq!(classify_post_tool_outcome(&ev_clean), (true, false));

        // Multibyte UTF-8 straddling byte index 512 must NOT panic.
        let mut multibyte = "a".repeat(510);
        multibyte.push_str("🦀🦀—日本語 ok");
        let ev_utf8 = parse_normalized_event(
            &json!({
                "toolCall": { "name": "local_analyze", "args": {} },
                "toolOutput": multibyte
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "post_tool",
        );
        assert_eq!(classify_post_tool_outcome(&ev_utf8), (true, false));

        // Explicit "ERROR:" prefix in output still classifies as capability failure, not transport.
        let ev_err = parse_normalized_event(
            &json!({
                "toolCall": { "name": "local_execute", "args": {} },
                "toolOutput": "   ERROR: compiler rejected patch"
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "post_tool",
        );
        assert_eq!(classify_post_tool_outcome(&ev_err), (false, false));

        // Transport error inside toolOutput classifies as transport error.
        let ev_transport = parse_normalized_event(
            &json!({
                "toolCall": { "name": "local_execute", "args": {} },
                "toolOutput": "dial tcp 127.0.0.1:11434: ECONNREFUSED"
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "post_tool",
        );
        assert_eq!(classify_post_tool_outcome(&ev_transport), (false, true));
    }

    #[test]
    fn post_compress_exempts_antigravity_view_file_absolute_path() {
        // A06-07: Antigravity view_file sends AbsolutePath; exempt brain/artifact reads must never be compressed.
        let ev_exempt = parse_normalized_event(
            &json!({
                "toolCall": {
                    "name": "view_file",
                    "args": {
                        "AbsolutePath": "C:\\Users\\dev\\.gemini\\antigravity\\brain\\conv-1\\implementation_plan.md"
                    }
                },
                "toolOutput": "line\n".repeat(300)
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "post_tool",
        );
        assert_eq!(
            extract_read_path(&ev_exempt.input),
            "C:\\Users\\dev\\.gemini\\antigravity\\brain\\conv-1\\implementation_plan.md"
        );
        assert!(is_post_compress_exempt_read(&ev_exempt));

        let ev_code = parse_normalized_event(
            &json!({
                "toolCall": {
                    "name": "view_file",
                    "args": {
                        "AbsolutePath": "C:\\Users\\dev\\.gemini\\antigravity\\scratch\\Offload\\src\\engine.rs"
                    }
                },
                "toolOutput": "fn f() {}\n".repeat(300)
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "post_tool",
        );
        assert!(!is_post_compress_exempt_read(&ev_code));
    }
}
