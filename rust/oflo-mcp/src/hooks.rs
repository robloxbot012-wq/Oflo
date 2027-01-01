//! Pure-Rust hook guard engine for `oflo-mcp hook <command|read|write|swarm|post-compress|track>`.
//! Replaces all legacy `local-aide/scripts/*.mjs` Node.js runtime shims with zero-dependency,
//! sub-millisecond Rust guards backed directly by `oflo_core::routing`.

use crate::llm_client::resolve_lan_endpoints;
use crate::zero_llm::{is_sensitive_write_path, write_file_atomic};
use oflo_core::{
    classify_swarm_brief, decide_route_v2, is_destructive_or_force_git, is_high_risk_path,
    ModelCapabilityProfile, OfloConfigStore, RoutingMode, RuntimeHealth, SwarmTaskClass,
    TaskTier, ToolCallContext,
};
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_UNASSISTED_READ_LINES: usize = 150;
const LARGE_WRITE_LINES_THRESHOLD: usize = 80;
const DEFAULT_POST_COMPRESS_BYTES: usize = 3072;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookHost {
    Claude,
    Cursor,
    Antigravity,
    Codex,
}

impl HookHost {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cursor" => Self::Cursor,
            "antigravity" | "ag" => Self::Antigravity,
            "codex" => Self::Codex,
            _ => Self::Claude,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HookEvent {
    pub host: HookHost,
    pub tool_name: String,
    pub tool_input: Value,
    pub tool_output: String,
    pub cwd: String,
    pub session_id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HookDecision {
    Allow,
    AllowWithHint(String),
    Deny(String),
    RewriteCommand { command: String, reason: String },
    RewriteOutput { output: String, saved_path: Option<PathBuf> },
}

fn clean_hook_stdin(raw: &str) -> &str {
    raw.trim_start_matches('\u{feff}').trim().trim_start_matches('\u{feff}')
}

fn sniff_hook_host(val: &Value) -> HookHost {
    if val.get("toolCall").is_some()
        || val.get("conversationId").is_some()
        || val.get("lastUserInput").is_some()
    {
        return HookHost::Antigravity;
    }
    if val.get("cursor_version").is_some()
        || val.get("conversation_id").is_some()
        || val.get("workspace_roots").is_some()
    {
        return HookHost::Cursor;
    }
    if val.get("turn_id").is_some()
        || val.get("tool_response").map(|v| v.is_string()).unwrap_or(false)
    {
        return HookHost::Codex;
    }
    HookHost::Claude
}

fn extract_tool_input(val: &Value) -> Value {
    let raw = val
        .get("tool_input")
        .or_else(|| val.get("toolInput"))
        .or_else(|| {
            val.get("toolCall")
                .and_then(|tc| tc.get("args").or_else(|| tc.get("arguments")))
        })
        .or_else(|| val.get("input"))
        .or_else(|| val.get("args"));
    match raw {
        Some(Value::Object(_)) => raw.cloned().unwrap_or_else(|| json!({})),
        Some(Value::String(s)) => {
            if let Ok(obj) = serde_json::from_str::<Value>(s) {
                if obj.is_object() {
                    return obj;
                }
            }
            json!({ "patch": s })
        }
        Some(other) if !other.is_null() => other.clone(),
        _ => json!({}),
    }
}

fn extract_tool_output_text(val: &Value) -> String {
    let raw = val
        .get("tool_response")
        .or_else(|| val.get("toolOutput"))
        .or_else(|| val.get("tool_output"))
        .or_else(|| val.get("output"));
    match raw {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(map)) => {
            if let Some(s) = map.get("stdout").and_then(Value::as_str) {
                let err = map.get("stderr").and_then(Value::as_str).unwrap_or("");
                if err.is_empty() {
                    return s.to_string();
                }
                if s.is_empty() {
                    return err.to_string();
                }
                return format!("{s}\n{err}");
            }
            for k in ["content", "output", "result", "text"] {
                if let Some(s) = map.get(k).and_then(Value::as_str) {
                    return s.to_string();
                }
            }
            raw.unwrap().to_string()
        }
        Some(other) if !other.is_null() => other.to_string(),
        _ => String::new(),
    }
}

pub fn parse_hook_event(raw_stdin: &str, args: &[String]) -> HookEvent {
    let val: Value = serde_json::from_str(clean_hook_stdin(raw_stdin)).unwrap_or_else(|_| json!({}));

    let host = flag_val(args, "--host")
        .or_else(|| val.get("host").and_then(Value::as_str).map(ToOwned::to_owned))
        .map(|s| HookHost::parse(&s))
        .unwrap_or_else(|| sniff_hook_host(&val));

    let tool_call = val.get("toolCall").and_then(Value::as_object);
    let tool_name = val
        .get("tool_name")
        .or_else(|| val.get("toolName"))
        .or_else(|| val.get("tool"))
        .and_then(Value::as_str)
        .or_else(|| {
            tool_call.and_then(|tc| {
                tc.get("name")
                    .or_else(|| tc.get("toolName"))
                    .and_then(Value::as_str)
            })
        })
        .unwrap_or("")
        .trim()
        .to_string();

    let tool_input = extract_tool_input(&val);
    let tool_output = extract_tool_output_text(&val);

    let cwd = val
        .get("cwd")
        .or_else(|| val.get("workspace"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| {
            val.get("workspacePaths")
                .or_else(|| val.get("workspace_roots"))
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        })
        .unwrap_or_else(|| {
            env::current_dir()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
        });

    let session_id = [
        "conversationId",
        "conversation_id",
        "session_id",
        "sessionId",
        "generation_id",
    ]
    .into_iter()
    .find_map(|k| val.get(k).and_then(Value::as_str))
    .unwrap_or("global")
    .trim()
    .to_string();

    HookEvent {
        host,
        tool_name,
        tool_input,
        tool_output,
        cwd,
        session_id,
    }
}

fn flag_val(args: &[String], key: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == key {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{key}=")) {
            return Some(rest.to_string());
        }
        i += 1;
    }
    None
}

fn is_guard_bypassed() -> bool {
    matches!(
        env::var("LOCAL_AIDE_BYPASS_GUARDS").ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE")
    ) || matches!(
        env::var("LOCAL_AIDE_OFFLINE").ok().as_deref(),
        Some("1") | Some("true")
    )
}

fn is_exempt_doc_or_state_path(path: &str) -> bool {
    let norm = path.trim().replace('\\', "/").to_ascii_lowercase();
    if norm.is_empty() {
        return true;
    }
    for sub in [
        "/local-aide/state/",
        "/state/outputs/",
        "/graphify-out/",
        "/.gemini/antigravity/brain/",
        "/.gemini/config/",
        "/.claude/",
        "/.cursor/",
        "/.codex/",
    ] {
        if norm.contains(sub) {
            return true;
        }
    }
    let base = norm.rsplit('/').next().unwrap_or("");
    matches!(
        base,
        "skill.md" | "agents.md" | "claude.md" | "readme.md" | "changelog.md" | "plan.md" | "task.md"
    )
}

fn extract_command(input: &Value) -> String {
    for key in ["CommandLine", "command", "cmd", "script"] {
        if let Some(s) = input.get(key).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
    }
    String::new()
}

fn extract_file_path(input: &Value) -> String {
    for key in [
        "AbsolutePath",
        "TargetFile",
        "Path",
        "file_path",
        "filePath",
        "path",
        "SearchPath",
    ] {
        if let Some(s) = input.get(key).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
    }
    String::new()
}

/// Command Guard: blocks destructive/workspace-wide grep when local router is healthy,
/// caps unbounded log/file dumps (`docker logs`, `cat`/`Get-Content`), and leaves force/destructive
/// git operations on the cloud/human approval path.
pub fn evaluate_command_guard(
    ev: &HookEvent,
    store: &OfloConfigStore,
    health: &RuntimeHealth,
) -> HookDecision {
    if is_guard_bypassed() {
        return HookDecision::Allow;
    }
    let cfg = store.load();
    let lower_tool = ev.tool_name.to_ascii_lowercase();

    // Workspace-wide grep -> redirect to 0-LLM local_analyze(mode="search")
    if lower_tool == "grep_search" || lower_tool == "grep" {
        let sp = extract_file_path(&ev.tool_input);
        if !sp.is_empty() {
            let resolved = if Path::new(&sp).is_absolute() {
                PathBuf::from(&sp)
            } else {
                Path::new(&ev.cwd).join(&sp)
            };
            if resolved.is_file() {
                return HookDecision::Allow;
            }
        }
        if cfg.routing.mode == RoutingMode::Low {
            return HookDecision::AllowWithHint(
                "Oflo Low mode tip: workspace-wide grep can run with zero cloud tokens via local_analyze(mode=\"search\").".into(),
            );
        }
        if !health.gpu_available() {
            return HookDecision::Allow;
        }
        return HookDecision::Deny(
            "Blocked workspace-wide grep: use 0-LLM local_analyze(mode=\"search\", dir=..., pattern=...) instead (single-file grep is allowed directly).".into(),
        );
    }

    let cmd = extract_command(&ev.tool_input);
    if cmd.is_empty() {
        return HookDecision::Allow;
    }

    // Destructive/force git stays on cloud/human gate (never silently wrapped)
    if is_destructive_or_force_git(&cmd) {
        return HookDecision::Allow;
    }

    let lower_cmd = cmd.to_ascii_lowercase();
    // Exempt oflo-mcp / jstack-fast self-invocations
    if lower_cmd.contains("oflo-mcp") || lower_cmd.contains("jstack-fast") {
        return HookDecision::Allow;
    }

    // Cap unbounded docker logs
    if (lower_cmd.starts_with("docker logs ") || lower_cmd.starts_with("docker compose logs "))
        && !lower_cmd.contains("--tail")
        && !lower_cmd.contains(" -n ")
    {
        return HookDecision::RewriteCommand {
            command: format!("{cmd} --tail 60"),
            reason: "Capped unbounded docker logs with --tail 60 to preserve context window.".into(),
        };
    }

    // Cap unbounded file dumps (`cat` / `Get-Content` without head/tail/First/Last or redirect)
    let is_dump = lower_cmd.starts_with("cat ")
        || lower_cmd.starts_with("get-content ")
        || lower_cmd.starts_with("gc ");
    if is_dump
        && !lower_cmd.contains("| tail")
        && !lower_cmd.contains("| head")
        && !lower_cmd.contains("-tail")
        && !lower_cmd.contains("-first")
        && !lower_cmd.contains("-last")
        && !lower_cmd.contains("-totalcount")
        && !lower_cmd.contains('>')
    {
        let cap = if cfg!(windows) {
            "| Select-Object -Last 60"
        } else {
            "| tail -n 60"
        };
        return HookDecision::RewriteCommand {
            command: format!("{cmd} {cap}"),
            reason: format!("Capped unbounded file dump with {cap}."),
        };
    }

    HookDecision::Allow
}

/// Read Guard: allows small targeted reads & exempt docs/state paths; redirects large full-file
/// reads (> 150 lines) to 0-LLM `local_analyze(mode="skeleton"|"search")` when local inference is online.
pub fn evaluate_read_guard(
    ev: &HookEvent,
    store: &OfloConfigStore,
    health: &RuntimeHealth,
) -> HookDecision {
    if is_guard_bypassed() {
        return HookDecision::Allow;
    }
    let fp = extract_file_path(&ev.tool_input);
    if fp.is_empty() || is_exempt_doc_or_state_path(&fp) {
        return HookDecision::Allow;
    }

    let start_line = ev
        .tool_input
        .get("StartLine")
        .or_else(|| ev.tool_input.get("offset"))
        .or_else(|| ev.tool_input.get("start_line_one_indexed"))
        .and_then(Value::as_u64);
    let end_line = ev
        .tool_input
        .get("EndLine")
        .or_else(|| ev.tool_input.get("end_line_one_indexed"))
        .and_then(Value::as_u64);
    let limit = ev.tool_input.get("limit").and_then(Value::as_u64);
    // `limit` is a line count (Claude/Cursor Read). `EndLine` is an inclusive end line.
    let explicit_span = match (start_line, end_line, limit) {
        (_, _, Some(lim)) if lim > 0 => Some(lim as usize),
        (Some(s), Some(e), _) if e >= s => Some((e - s + 1) as usize),
        (None, Some(e), _) => Some(e as usize),
        _ => None,
    };

    if let Some(span) = explicit_span {
        if span <= MAX_UNASSISTED_READ_LINES {
            return HookDecision::Allow;
        }
    }

    let resolved_path = if Path::new(&fp).is_absolute() {
        PathBuf::from(&fp)
    } else {
        Path::new(&ev.cwd).join(&fp)
    };
    let file_lines = fs::read_to_string(&resolved_path)
        .map(|s| s.lines().count())
        .unwrap_or(0);
    if file_lines <= MAX_UNASSISTED_READ_LINES {
        return HookDecision::Allow;
    }

    let cfg = store.load();
    if cfg.routing.mode == RoutingMode::Low {
        return HookDecision::AllowWithHint(format!(
            "Oflo Low mode tip: '{fp}' has {file_lines} lines; consider local_analyze(mode=\"skeleton\") or a bounded line range."
        ));
    }
    if !health.gpu_available() {
        return HookDecision::Allow;
    }
    HookDecision::Deny(format!(
        "Blocked unbounded read of '{fp}' ({file_lines} lines > {MAX_UNASSISTED_READ_LINES}): use local_analyze(mode=\"skeleton\"|\"search\") or read a bounded <= {MAX_UNASSISTED_READ_LINES}-line slice."
    ))
}

/// Write Guard: blocks sensitive OS/credential path writes, keeps security/auth high-risk paths
/// on Cloud review, and redirects large routine writes (>= 80 lines) according to `RoutingMode`.
pub fn evaluate_write_guard(
    ev: &HookEvent,
    store: &OfloConfigStore,
    health: &RuntimeHealth,
) -> HookDecision {
    if is_guard_bypassed() {
        return HookDecision::Allow;
    }
    let mut fp = extract_file_path(&ev.tool_input);
    if fp.is_empty() {
        if let Some(patch) = ev.tool_input.get("patch").and_then(Value::as_str) {
            fp = patch
                .lines()
                .find_map(|line| {
                    line.strip_prefix("*** Update File:")
                        .or_else(|| line.strip_prefix("*** Add File:"))
                        .or_else(|| line.strip_prefix("*** Delete File:"))
                        .map(|rest| rest.trim().to_string())
                })
                .unwrap_or_default();
        }
    }
    if fp.is_empty() {
        return HookDecision::Allow;
    }

    // Always block OS/credential/git-hook sensitive writes regardless of routing mode!
    if is_sensitive_write_path(&fp) {
        return HookDecision::Deny(format!(
            "Blocked write to sensitive system or credential path: '{fp}'."
        ));
    }

    if is_exempt_doc_or_state_path(&fp) || is_high_risk_path(&fp) {
        return HookDecision::Allow;
    }

    let content = ev
        .tool_input
        .get("CodeContent")
        .or_else(|| ev.tool_input.get("Content"))
        .or_else(|| ev.tool_input.get("content"))
        .or_else(|| ev.tool_input.get("Replacement"))
        .or_else(|| ev.tool_input.get("new_string"))
        .or_else(|| ev.tool_input.get("patch"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let line_count = content.lines().count();
    if line_count < LARGE_WRITE_LINES_THRESHOLD {
        return HookDecision::Allow;
    }

    let cfg = store.load();
    let profile = ModelCapabilityProfile::from_config(
        &cfg.active_model,
        &cfg.slots,
        health.live_slot_ctx_cap,
    );
    let ctx = ToolCallContext {
        tool_name: ev.tool_name.clone(),
        file_path: Some(fp.clone()),
        file_lines: Some(line_count),
        affected_files: 1,
        chat_id: Some(ev.session_id.clone()),
        ..Default::default()
    };
    let decision = decide_route_v2(&cfg.routing, &ctx, &profile, health, None, None, None);
    if decision.tier == TaskTier::Hard || !health.gpu_available() {
        return HookDecision::Allow;
    }
    match cfg.routing.mode {
        RoutingMode::Low => HookDecision::AllowWithHint(format!(
            "Oflo Low mode tip: large write ({line_count} lines) to '{fp}' can be offloaded via local_execute(mode=\"write_file\")."
        )),
        RoutingMode::Medium | RoutingMode::Aggressive => HookDecision::Deny(format!(
            "Blocked large direct write ({line_count} lines) to '{fp}': use local_execute(mode=\"write_file\"|\"apply_patch\") to offload boilerplate locally."
        )),
    }
}

/// Swarm Guard: classifies subagent/swarm task briefs; allows hard architectural tasks on Cloud,
/// redirects mechanical/routine exploration/doc/test briefs to local tools when local GPU is healthy.
pub fn evaluate_swarm_guard(
    ev: &HookEvent,
    store: &OfloConfigStore,
    health: &RuntimeHealth,
) -> HookDecision {
    if is_guard_bypassed() {
        return HookDecision::Allow;
    }
    let brief = ev
        .tool_input
        .get("prompt")
        .or_else(|| ev.tool_input.get("brief"))
        .or_else(|| ev.tool_input.get("Prompt"))
        .or_else(|| ev.tool_input.get("description"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if brief.is_empty() {
        return HookDecision::Allow;
    }
    let worker_name = ev
        .tool_input
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("");
    let sub_type = ev
        .tool_input
        .get("subagent_type")
        .or_else(|| ev.tool_input.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let cfg = store.load();
    let cls = classify_swarm_brief(worker_name, sub_type, brief);
    match cls {
        SwarmTaskClass::HardCloudOnly => HookDecision::Allow,
        SwarmTaskClass::ComplexLocal if cfg.routing.mode != RoutingMode::Aggressive => {
            HookDecision::Allow
        }
        _ => {
            if cfg.routing.mode == RoutingMode::Low || !health.gpu_available() {
                HookDecision::AllowWithHint(
                    "Oflo tip: mechanical swarm task can run locally via local_analyze / local_execute."
                        .into(),
                )
            } else {
                HookDecision::Deny(
                    "Blocked mechanical cloud subagent: use local_analyze / local_execute to run routine search/summary/edit tasks locally with zero cloud tokens.".into(),
                )
            }
        }
    }
}

/// Post-Compress Guard: deterministic error-first output compression for verbose tool responses
/// (> 3072 bytes). Extracts error/failure/stack lines + concise head/tail and archives full output
/// to `<stateDir>/outputs/`.
pub fn evaluate_post_compress(
    ev: &HookEvent,
    store: &OfloConfigStore,
    threshold_bytes: usize,
) -> HookDecision {
    if is_guard_bypassed() || ev.tool_output.len() <= threshold_bytes {
        return HookDecision::Allow;
    }

    let lines: Vec<&str> = ev.tool_output.lines().collect();
    let mut error_lines: Vec<String> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let low = line.to_ascii_lowercase();
        if low.contains("error")
            || low.contains("failed")
            || low.contains("panic")
            || low.contains("exception")
            || low.contains("fatal")
            || low.contains("assertion")
        {
            error_lines.push(format!("L{}: {}", idx + 1, line.trim()));
            if error_lines.len() >= 25 {
                break;
            }
        }
    }

    let saved_path = {
        let out_dir = store.state_dir().join("outputs");
        let _ = fs::create_dir_all(&out_dir);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let p = out_dir.join(format!("hook-output-{ts}.txt"));
        if write_file_atomic(&p, &ev.tool_output).is_ok() {
            Some(p)
        } else {
            None
        }
    };

    let mut summary = String::new();
    summary.push_str(&format!(
        "[Oflo compressed {} bytes ({} lines)]\n",
        ev.tool_output.len(),
        lines.len()
    ));
    if !error_lines.is_empty() {
        summary.push_str("Key diagnostics:\n");
        for el in &error_lines {
            summary.push_str("  ");
            summary.push_str(el);
            summary.push('\n');
        }
    }
    let head_count = lines.len().min(8);
    if head_count > 0 {
        summary.push_str("Head:\n");
        for l in &lines[..head_count] {
            summary.push_str(l);
            summary.push('\n');
        }
    }
    if lines.len() > 16 {
        summary.push_str("Tail:\n");
        for l in &lines[lines.len() - 8..] {
            summary.push_str(l);
            summary.push('\n');
        }
    }
    if let Some(ref p) = saved_path {
        summary.push_str(&format!("Full raw output archived: {}\n", p.display()));
    }

    HookDecision::RewriteOutput {
        output: summary,
        saved_path,
    }
}

/// Post-tool call tracker: persists `<stateDir>/last-local-call.json`.
pub fn record_hook_track(ev: &HookEvent, store: &OfloConfigStore) {
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    let payload = json!({
        "tsMs": ts_ms,
        "tool": ev.tool_name,
        "sessionId": ev.session_id,
        "filePath": extract_file_path(&ev.tool_input),
    });
    let path = store.state_dir().join("last-local-call.json");
    if let Ok(text) = serde_json::to_string_pretty(&payload) {
        let _ = write_file_atomic(&path, &format!("{text}\n"));
    }
}

fn format_hook_stdout(ev: &HookEvent, decision: &HookDecision) -> Value {
    let host = ev.host;
    match decision {
        HookDecision::Allow => match host {
            HookHost::Antigravity => json!({ "decision": "allow" }),
            HookHost::Cursor => json!({ "permission": "allow" }),
            HookHost::Claude | HookHost::Codex => json!({}),
        },
        HookDecision::AllowWithHint(hint) => match host {
            HookHost::Antigravity => json!({
                "decision": "allow",
                "injectSteps": [{ "systemMessage": { "systemMessage": hint } }]
            }),
            HookHost::Cursor => json!({
                "permission": "allow",
                "additional_context": hint
            }),
            HookHost::Claude | HookHost::Codex => json!({
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "additionalContext": hint
                }
            }),
        },
        HookDecision::Deny(reason) => match host {
            HookHost::Antigravity => json!({ "decision": "deny", "reason": reason }),
            HookHost::Cursor => json!({
                "permission": "deny",
                "agent_message": reason,
                "user_message": reason
            }),
            HookHost::Claude | HookHost::Codex => json!({
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason
                }
            }),
        },
        HookDecision::RewriteCommand { command, reason } => match host {
            HookHost::Codex => json!({
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason
                }
            }),
            HookHost::Antigravity => json!({
                "decision": "allow",
                "overwrite": { "CommandLine": command },
                "reason": reason
            }),
            HookHost::Cursor => json!({
                "permission": "allow",
                "updated_input": { "command": command }
            }),
            HookHost::Claude => json!({
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "updatedInput": { "command": command }
                }
            }),
        },
        HookDecision::RewriteOutput { output, saved_path: _ } => match host {
            HookHost::Antigravity => json!({ "overwriteResult": output }),
            HookHost::Cursor => {
                let tool = ev.tool_name.to_ascii_lowercase();
                if tool.starts_with("mcp") || tool.contains("local_") {
                    json!({ "updated_mcp_tool_output": output })
                } else {
                    json!({})
                }
            }
            HookHost::Claude => json!({
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "updatedToolOutput": output
                }
            }),
            HookHost::Codex => json!({}),
        },
    }
}

fn probe_fast_hook_health(store: &OfloConfigStore) -> RuntimeHealth {
    let eps = resolve_lan_endpoints(store);
    if eps.is_empty() {
        return RuntimeHealth {
            gpu_online: false,
            backend_ready: false,
            ..Default::default()
        };
    }
    let (health, _) = crate::cli::probe_or_load_runtime_health(store);
    health
}

/// CLI entrypoint for `oflo-mcp hook <command|read|write|swarm|post-compress|track> [--host ...]`.
pub fn run_hook_cli(args: &[String]) -> i32 {
    let sub = args.first().map(String::as_str).unwrap_or("").trim();
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    if sub.is_empty() || matches!(sub, "--help" | "-h" | "help") {
        eprintln!("Usage: oflo-mcp hook <command|read|write|swarm|post-compress|track> [--host claude|cursor|antigravity|codex]");
        return if sub.is_empty() { 2 } else { 0 };
    }

    let mut raw_stdin = String::new();
    let _ = io::stdin().read_to_string(&mut raw_stdin);
    let ev = parse_hook_event(&raw_stdin, rest);
    let store = OfloConfigStore::new(OfloConfigStore::default_state_dir(), None);

    let decision = match sub {
        "command" => {
            let health = probe_fast_hook_health(&store);
            evaluate_command_guard(&ev, &store, &health)
        }
        "read" => {
            let health = probe_fast_hook_health(&store);
            evaluate_read_guard(&ev, &store, &health)
        }
        "write" => {
            let health = probe_fast_hook_health(&store);
            evaluate_write_guard(&ev, &store, &health)
        }
        "swarm" => {
            let health = probe_fast_hook_health(&store);
            evaluate_swarm_guard(&ev, &store, &health)
        }
        "post-compress" => evaluate_post_compress(&ev, &store, DEFAULT_POST_COMPRESS_BYTES),
        "track" => {
            record_hook_track(&ev, &store);
            HookDecision::Allow
        }
        other => {
            eprintln!("Unknown hook guard '{other}'");
            return 2;
        }
    };

    let out = format_hook_stdout(&ev, &decision);
    println!("{}", serde_json::to_string(&out).unwrap_or_else(|_| "{}".into()));
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use oflo_core::{ActiveModelSelection, ModelCapabilityFlags, OfloConfig, SlotConfig, VramFitStatus};
    use tempfile::TempDir;

    fn make_store(tmp: &TempDir, mode: RoutingMode) -> OfloConfigStore {
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = OfloConfigStore::new(&state_dir, None);
        let mut cfg = OfloConfig {
            active_model: ActiveModelSelection {
                tag: "test-coder-14b:q4".into(),
                param_size: "14B".into(),
                quant: "Q4_K_M".into(),
                native_context_length: 32_768,
                capabilities: ModelCapabilityFlags {
                    is_instruct: true,
                    is_base_model: false,
                    ..Default::default()
                },
                ..Default::default()
            },
            slots: SlotConfig {
                kv_per_slot_tokens: 32_768,
                fit_status: VramFitStatus::FitsVram,
                ..Default::default()
            },
            ..Default::default()
        };
        cfg.routing.mode = mode;
        store.save(cfg, false).unwrap();
        store
    }

    fn online_health() -> RuntimeHealth {
        RuntimeHealth {
            gpu_online: true,
            training_active: false,
            free_slots: 4,
            circuit_open: false,
            live_slot_ctx_cap: Some(32_768),
            backend_ready: true,
        }
    }

    #[test]
    fn guard_1_command_blocks_workspace_grep_and_caps_docker_logs() {
        let tmp = TempDir::new().unwrap();
        let store = make_store(&tmp, RoutingMode::Medium);
        let health = online_health();

        // Workspace grep blocked
        let ev_grep = parse_hook_event(
            r#"{"tool_name":"grep_search","tool_input":{"Query":"foo","SearchPath":"."}}"#,
            &[],
        );
        assert!(matches!(
            evaluate_command_guard(&ev_grep, &store, &health),
            HookDecision::Deny(_)
        ));

        // Unbounded docker logs rewritten with --tail 60
        let ev_docker = parse_hook_event(
            r#"{"tool_name":"run_command","tool_input":{"command":"docker logs my-app"}}"#,
            &[],
        );
        match evaluate_command_guard(&ev_docker, &store, &health) {
            HookDecision::RewriteCommand { command, .. } => {
                assert!(command.contains("--tail 60"));
            }
            other => panic!("expected RewriteCommand, got {other:?}"),
        }

        // Destructive git force push stays allowed on cloud/human gate
        let ev_git = parse_hook_event(
            r#"{"tool_name":"run_command","tool_input":{"command":"git push --force origin main"}}"#,
            &[],
        );
        assert_eq!(
            evaluate_command_guard(&ev_git, &store, &health),
            HookDecision::Allow
        );
    }

    #[test]
    fn guard_2_read_blocks_large_file_allows_small_slice_and_docs() {
        let tmp = TempDir::new().unwrap();
        let store = make_store(&tmp, RoutingMode::Medium);
        let health = online_health();

        let big_file = tmp.path().join("big.rs");
        let big_src = (0..300)
            .map(|i| format!("pub fn f_{i}() {{}}\n"))
            .collect::<String>();
        fs::write(&big_file, big_src).unwrap();

        let ev_full = parse_hook_event(
            &json!({"tool_name":"view_file","tool_input":{"AbsolutePath": big_file.to_string_lossy()}}).to_string(),
            &[],
        );
        assert!(matches!(
            evaluate_read_guard(&ev_full, &store, &health),
            HookDecision::Deny(_)
        ));

        // Bounded small slice allowed
        let ev_slice = parse_hook_event(
            &json!({"tool_name":"view_file","tool_input":{"AbsolutePath": big_file.to_string_lossy(), "StartLine": 1, "EndLine": 40}}).to_string(),
            &[],
        );
        assert_eq!(
            evaluate_read_guard(&ev_slice, &store, &health),
            HookDecision::Allow
        );

        // SKILL.md exempt
        let skill_file = tmp.path().join("SKILL.md");
        fs::write(&skill_file, "line\n".repeat(400)).unwrap();
        let ev_doc = parse_hook_event(
            &json!({"tool_name":"view_file","tool_input":{"AbsolutePath": skill_file.to_string_lossy()}}).to_string(),
            &[],
        );
        assert_eq!(
            evaluate_read_guard(&ev_doc, &store, &health),
            HookDecision::Allow
        );
    }

    #[test]
    fn guard_3_write_blocks_sensitive_paths_and_large_routine_writes() {
        let tmp = TempDir::new().unwrap();
        let store = make_store(&tmp, RoutingMode::Medium);
        let health = online_health();

        // Sensitive path always denied
        let ev_sens = parse_hook_event(
            &json!({"tool_name":"write_file","tool_input":{"path": r"C:\Users\dev\.ssh\authorized_keys", "content":"ssh-rsa ..."}}).to_string(),
            &[],
        );
        assert!(matches!(
            evaluate_write_guard(&ev_sens, &store, &health),
            HookDecision::Deny(_)
        ));

        // Large routine write denied in Medium mode
        let big_body = "let x = 1;\n".repeat(120);
        let ev_big = parse_hook_event(
            &json!({"tool_name":"write_file","tool_input":{"path": "src/util.rs", "content": big_body}}).to_string(),
            &[],
        );
        assert!(matches!(
            evaluate_write_guard(&ev_big, &store, &health),
            HookDecision::Deny(_)
        ));

        // High-risk auth path allowed on cloud
        let ev_auth = parse_hook_event(
            &json!({"tool_name":"write_file","tool_input":{"path": "src/auth/jwt.rs", "content": big_body}}).to_string(),
            &[],
        );
        assert_eq!(
            evaluate_write_guard(&ev_auth, &store, &health),
            HookDecision::Allow
        );
    }

    #[test]
    fn guard_4_swarm_redirects_routine_briefs_and_allows_hard_architecture() {
        let tmp = TempDir::new().unwrap();
        let store = make_store(&tmp, RoutingMode::Medium);
        let health = online_health();

        let ev_routine = parse_hook_event(
            r#"{"tool_name":"Agent","tool_input":{"prompt":"Search all files in src/ for TODO comments and list their file paths"}}"#,
            &[],
        );
        assert!(matches!(
            evaluate_swarm_guard(&ev_routine, &store, &health),
            HookDecision::Deny(_)
        ));

        let ev_hard = parse_hook_event(
            r#"{"tool_name":"Agent","tool_input":{"prompt":"Design a new distributed consensus protocol with Byzantine security audit across auth cryptography"}}"#,
            &[],
        );
        assert_eq!(
            evaluate_swarm_guard(&ev_hard, &store, &health),
            HookDecision::Allow
        );
    }

    #[test]
    fn guard_5_post_compress_extracts_errors_and_archives_full_output() {
        let tmp = TempDir::new().unwrap();
        let store = make_store(&tmp, RoutingMode::Medium);

        let mut noisy = "ok line passing test\n".repeat(300);
        noisy.push_str("error[E0308]: mismatched types in src/main.rs:42\n");
        noisy.push_str(&"more verbose log output\n".repeat(100));

        let ev = parse_hook_event(
            &json!({"tool_name":"run_command","tool_response": noisy}).to_string(),
            &[],
        );
        match evaluate_post_compress(&ev, &store, 1024) {
            HookDecision::RewriteOutput { output, saved_path } => {
                assert!(output.contains("error[E0308]"));
                assert!(output.len() < noisy.len());
                let p = saved_path.expect("archived path");
                assert!(p.is_file());
                assert_eq!(fs::read_to_string(p).unwrap(), noisy);
            }
            other => panic!("expected RewriteOutput, got {other:?}"),
        }

        // Track records last-local-call.json
        record_hook_track(&ev, &store);
        assert!(store.state_dir().join("last-local-call.json").is_file());
    }

    #[test]
    fn parse_reads_antigravity_toolcall_and_utf8_bom() {
        let ev = parse_hook_event(
            "\u{feff}{\"conversationId\":\"ag-1\",\"toolCall\":{\"name\":\"view_file\",\"args\":{\"AbsolutePath\":\"src/lib.rs\"}}}",
            &[],
        );
        assert_eq!(ev.host, HookHost::Antigravity);
        assert_eq!(ev.tool_name, "view_file");
        assert_eq!(
            ev.tool_input.get("AbsolutePath").and_then(Value::as_str),
            Some("src/lib.rs")
        );
        assert_eq!(ev.session_id, "ag-1");
    }

    #[test]
    fn read_guard_treats_limit_as_line_count_not_end_line() {
        let tmp = TempDir::new().unwrap();
        let store = make_store(&tmp, RoutingMode::Medium);
        let health = online_health();
        let big_file = tmp.path().join("big.rs");
        fs::write(&big_file, "pub fn f() {}\n".repeat(300)).unwrap();

        let ev = parse_hook_event(
            &json!({
                "tool_name": "Read",
                "cwd": tmp.path().to_string_lossy(),
                "tool_input": {
                    "file_path": big_file.to_string_lossy(),
                    "offset": 200,
                    "limit": 40
                }
            })
            .to_string(),
            &["--host".into(), "claude".into()],
        );
        assert_eq!(
            evaluate_read_guard(&ev, &store, &health),
            HookDecision::Allow
        );
    }

    #[test]
    fn grep_guard_allows_relative_single_file_against_cwd() {
        let tmp = TempDir::new().unwrap();
        let store = make_store(&tmp, RoutingMode::Medium);
        let health = online_health();
        let src = tmp.path().join("lib.rs");
        fs::write(&src, "fn main() {}\n").unwrap();

        let ev = parse_hook_event(
            &json!({
                "tool_name": "Grep",
                "cwd": tmp.path().to_string_lossy(),
                "tool_input": { "pattern": "main", "path": "lib.rs" }
            })
            .to_string(),
            &["--host".into(), "cursor".into()],
        );
        assert_eq!(
            evaluate_command_guard(&ev, &store, &health),
            HookDecision::Allow
        );
    }

    #[test]
    fn cursor_deny_and_rewrite_use_cursor_hook_fields() {
        let ev = parse_hook_event(
            r#"{"tool_name":"Shell","tool_input":{"command":"docker logs app"},"conversation_id":"c1"}"#,
            &["--host".into(), "cursor".into()],
        );
        let deny = format_hook_stdout(&ev, &HookDecision::Deny("nope".into()));
        assert_eq!(deny["permission"], "deny");
        let rewrite = format_hook_stdout(
            &ev,
            &HookDecision::RewriteCommand {
                command: "docker logs app --tail 60".into(),
                reason: "cap".into(),
            },
        );
        assert_eq!(rewrite["permission"], "allow");
        assert_eq!(rewrite["updated_input"]["command"], "docker logs app --tail 60");
    }
}
