use regex::Regex;
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::collections::HashMap;
use std::env;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostId {
    Antigravity,
    Cursor,
    Claude,
    Codex,
}

impl HostId {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "antigravity" => Some(Self::Antigravity),
            "cursor" => Some(Self::Cursor),
            "claude" | "claude-code" => Some(Self::Claude),
            "codex" => Some(Self::Codex),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::Cursor => "cursor",
            Self::Claude => "claude",
            Self::Codex => "codex",
        }
    }

    pub fn wraps_shell(&self) -> bool {
        matches!(self, Self::Cursor | Self::Claude)
    }

    pub fn strips_read_range(&self) -> bool {
        matches!(self, Self::Cursor)
    }

    pub fn supports_rewrite_input(&self) -> bool {
        !matches!(self, Self::Codex)
    }

    pub fn supports_rewrite_output(&self) -> bool {
        !matches!(self, Self::Codex)
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct NormalizedEvent {
    pub host: HostId,
    pub event: String,
    pub tool_name: String,
    pub input: Map<String, Value>,
    pub output: Value,
    pub session_id: String,
    pub prompt: String,
    pub cwd: String,
    pub model: String,
    pub transcript_path: String,
    pub tool_use_id: String,
    pub raw: Value,
}

pub fn arg_val(args: &[String], flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    for (i, a) in args.iter().enumerate() {
        if a == flag {
            if let Some(next) = args.get(i + 1) {
                if !next.starts_with("--") && !next.trim().is_empty() {
                    return Some(next.trim().to_string());
                }
            }
        } else if let Some(rest) = a.strip_prefix(&prefix) {
            if !rest.trim().is_empty() {
                return Some(rest.trim().to_string());
            }
        }
    }
    None
}

pub fn read_stdin_all() -> String {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    s
}

fn sniff_host(raw: &Value) -> HostId {
    if raw.get("toolCall").is_some()
        || raw.get("conversationId").is_some()
        || raw.get("lastUserInput").is_some()
    {
        return HostId::Antigravity;
    }
    if raw.get("cursor_version").is_some()
        || raw.get("conversation_id").is_some()
        || raw.get("workspace_roots").is_some()
    {
        return HostId::Cursor;
    }
    if raw.get("turn_id").is_some() || raw.get("tool_response").map(|v| v.is_string()).unwrap_or(false) {
        return HostId::Codex;
    }
    if raw.get("hook_event_name").is_some() && raw.get("session_id").is_some() {
        return HostId::Claude;
    }
    HostId::Antigravity
}

fn normalize_event_name(raw_name: &str, default_ev: &str) -> String {
    match raw_name.trim().to_ascii_lowercase().as_str() {
        "pretooluse" | "pre_tool" => "pre_tool".into(),
        "posttooluse" | "post_tool" => "post_tool".into(),
        "userpromptsubmit" | "beforesubmitprompt" | "preinvocation" | "turn_start" => "turn_start".into(),
        "sessionstart" | "session_start" => "session_start".into(),
        "subagentstart" | "subagent_start" => "subagent_start".into(),
        _ => default_ev.into(),
    }
}

fn str_at<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

pub fn parse_normalized_event(raw_stdin: &str, args: &[String], default_event: &str) -> NormalizedEvent {
    let mut raw: Value =
        serde_json::from_str(raw_stdin.trim()).unwrap_or_else(|_| Value::Object(Map::new()));

    let host = arg_val(args, "--host")
        .or_else(|| arg_val(args, "--platform"))
        .or_else(|| env::var("LOCAL_AIDE_PLATFORM").ok())
        .and_then(|s| HostId::parse(&s))
        .unwrap_or_else(|| sniff_host(&raw));

    let raw_event = str_at(&raw, "hook_event_name");
    let raw_event = if raw_event.is_empty() { str_at(&raw, "event") } else { raw_event };
    let event = normalize_event_name(raw_event, default_event);

    let tool_name = {
        let tool_call = raw.get("toolCall").and_then(Value::as_object);
        let mut t = str_at(&raw, "tool_name");
        if t.is_empty() { t = str_at(&raw, "toolName"); }
        if t.is_empty() { t = str_at(&raw, "ToolName"); }
        if t.is_empty() {
            if let Some(tc) = tool_call {
                t = tc.get("toolName")
                    .or_else(|| tc.get("name"))
                    .or_else(|| tc.get("ToolName"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
            }
        }
        if t.is_empty() { t = str_at(&raw, "tool"); }
        t.to_string()
    };

    let session_id = [
        str_at(&raw, "conversationId"),
        str_at(&raw, "conversation_id"),
        str_at(&raw, "session_id"),
        str_at(&raw, "sessionId"),
        str_at(&raw, "generation_id"),
    ]
    .into_iter()
    .find(|s| !s.is_empty())
    .unwrap_or("")
    .to_string();

    let prompt = [
        str_at(&raw, "lastUserInput"),
        str_at(&raw, "prompt"),
        str_at(&raw, "user_prompt"),
        str_at(&raw, "message"),
    ]
    .into_iter()
    .find(|s| !s.is_empty())
    .unwrap_or("")
    .to_string();

    let cwd = {
        let mut c = str_at(&raw, "cwd").to_string();
        if c.is_empty() {
            if let Some(ws) = raw.get("workspacePaths").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str) {
                c = ws.to_string();
            } else if let Some(ws) = raw.get("workspace_roots").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str) {
                c = ws.to_string();
            }
        }
        if c.is_empty() {
            c = env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
        }
        c
    };

    let model = [
        str_at(&raw, "modelName"),
        str_at(&raw, "model"),
    ]
    .into_iter()
    .find(|s| !s.is_empty())
    .unwrap_or("")
    .to_string();

    let transcript_path = [
        str_at(&raw, "transcript_path"),
        str_at(&raw, "transcriptPath"),
    ]
    .into_iter()
    .find(|s| !s.is_empty())
    .unwrap_or("")
    .to_string();

    let tool_use_id = [
        str_at(&raw, "tool_use_id"),
        str_at(&raw, "toolCallId"),
        raw.get("toolCall")
            .and_then(Value::as_object)
            .and_then(|tc| tc.get("id").and_then(Value::as_str))
            .unwrap_or(""),
    ]
    .into_iter()
    .find(|s| !s.is_empty())
    .unwrap_or("")
    .to_string();

    // Move `input` and `output` out of `raw` via `Map::remove()` to avoid deep-cloning multi-MB payloads.
    let input: Map<String, Value> = if let Some(raw_map) = raw.as_object_mut() {
        if raw_map.get("tool_input").is_some_and(Value::is_object) {
            match raw_map.remove("tool_input") {
                Some(Value::Object(m)) => m,
                _ => Map::new(),
            }
        } else if raw_map
            .get("toolCall")
            .and_then(Value::as_object)
            .and_then(|tc| tc.get("args"))
            .is_some_and(Value::is_object)
        {
            match raw_map
                .get_mut("toolCall")
                .and_then(Value::as_object_mut)
                .and_then(|tc| tc.remove("args"))
            {
                Some(Value::Object(m)) => m,
                _ => Map::new(),
            }
        } else if raw_map.get("input").is_some_and(Value::is_object) {
            match raw_map.remove("input") {
                Some(Value::Object(m)) => m,
                _ => Map::new(),
            }
        } else if raw_map.get("args").is_some_and(Value::is_object) {
            match raw_map.remove("args") {
                Some(Value::Object(m)) => m,
                _ => Map::new(),
            }
        } else if let Some(Value::String(s)) = raw_map
            .get("tool_input")
            .is_some_and(Value::is_string)
            .then(|| raw_map.remove("tool_input"))
            .flatten()
            .or_else(|| {
                raw_map
                    .get("input")
                    .is_some_and(Value::is_string)
                    .then(|| raw_map.remove("input"))
                    .flatten()
            })
        {
            if let Ok(obj) = serde_json::from_str::<Map<String, Value>>(&s) {
                obj
            } else {
                let mut m = Map::new();
                m.insert("patch".to_string(), Value::String(s));
                m
            }
        } else {
            Map::new()
        }
    } else {
        Map::new()
    };

    let (tool_name, input) = unwrap_mcp_proxy_tool(&tool_name, input);

    let output = if let Some(raw_map) = raw.as_object_mut() {
        [
            "tool_output",
            "tool_response",
            "toolOutput",
            "toolResult",
            "result",
            "output",
        ]
        .into_iter()
        .find_map(|k| raw_map.remove(k))
        .unwrap_or(Value::Null)
    } else {
        Value::Null
    };

    NormalizedEvent {
        host,
        event,
        tool_name,
        input,
        output,
        session_id,
        prompt,
        cwd,
        model,
        transcript_path,
        tool_use_id,
        raw,
    }
}

pub fn command_of(ev: &NormalizedEvent) -> (&'static str, String) {
    for key in ["CommandLine", "command", "cmd", "command_line"] {
        if let Some(s) = ev.input.get(key).and_then(Value::as_str) {
            if !s.is_empty() {
                return (key, s.to_string());
            }
        }
    }
    let default_key = if ev.host == HostId::Antigravity { "CommandLine" } else { "command" };
    (default_key, String::new())
}

pub fn output_text(v: &Value) -> Option<Cow<'_, str>> {
    match v {
        Value::Null => None,
        Value::String(s) => Some(Cow::Borrowed(s.as_str())),
        Value::Array(arr) => {
            let mut parts: Vec<&str> = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    parts.push(s);
                } else if let Some(t) = item.get("text").and_then(Value::as_str) {
                    parts.push(t);
                } else if let Some(t) = item.get("content").and_then(Value::as_str) {
                    parts.push(t);
                }
            }
            if parts.is_empty() {
                None
            } else if parts.len() == 1 {
                Some(Cow::Borrowed(parts[0]))
            } else {
                Some(Cow::Owned(parts.join("\n")))
            }
        }
        Value::Object(map) => {
            if let Some(file_obj) = map.get("file").and_then(Value::as_object) {
                if let Some(c) = file_obj.get("content").and_then(Value::as_str) {
                    return Some(Cow::Borrowed(c));
                }
            }
            if let Some(content) = map.get("content") {
                if let Some(t) = output_text(content) {
                    return Some(t);
                }
            }
            let stdout = map.get("stdout").and_then(Value::as_str).unwrap_or("");
            let stderr = map.get("stderr").and_then(Value::as_str).unwrap_or("");
            if !stdout.is_empty() || !stderr.is_empty() {
                return Some(if stderr.is_empty() {
                    Cow::Borrowed(stdout)
                } else if stdout.is_empty() {
                    Cow::Borrowed(stderr)
                } else {
                    Cow::Owned(format!("{stdout}\n{stderr}"))
                });
            }
            for k in ["output", "result", "text", "data"] {
                if let Some(sub) = map.get(k) {
                    if let Some(t) = output_text(sub) {
                        return Some(t);
                    }
                }
            }
            serde_json::to_string(v).ok().map(Cow::Owned)
        }
        _ => Some(Cow::Owned(v.to_string())),
    }
}

fn mcp_tool_rx() -> &'static Regex {
    static RX: OnceLock<Regex> = OnceLock::new();
    RX.get_or_init(|| {
        Regex::new(r"(?i)^(mcp_|mcp__|MCP[:_]|call_mcp_tool$|callmcptool$|local_)").unwrap()
    })
}

fn json_object_or_parse(v: &Value) -> Option<Map<String, Value>> {
    match v {
        Value::Object(m) => Some(m.clone()),
        Value::String(s) => serde_json::from_str::<Map<String, Value>>(s.trim()).ok().or_else(|| {
            serde_json::from_str::<Value>(s.trim())
                .ok()
                .and_then(|parsed| parsed.as_object().cloned())
        }),
        _ => None,
    }
}

/// Antigravity lazy MCP tools arrive as `call_mcp_tool` with PascalCase
/// `ServerName` / `ToolName` / `Arguments`. Unwrap to the inner Oflo tool.
fn unwrap_mcp_proxy_tool(tool_name: &str, input: Map<String, Value>) -> (String, Map<String, Value>) {
    let lower = tool_name.to_ascii_lowercase();
    let is_proxy = matches!(
        lower.as_str(),
        "call_mcp_tool" | "callmcptool" | "mcp_call_tool"
    );
    if !is_proxy {
        return (tool_name.to_string(), input);
    }
    let inner_name = ["ToolName", "toolName", "tool_name", "name"]
        .iter()
        .find_map(|k| input.get(*k).and_then(Value::as_str))
        .map(str::to_string);
    let inner_args = ["Arguments", "arguments", "args", "input"]
        .iter()
        .find_map(|k| input.get(*k).and_then(json_object_or_parse));
    match (inner_name, inner_args) {
        (Some(n), Some(a)) => (n, a),
        (Some(n), None) => (n, input),
        _ => (tool_name.to_string(), input),
    }
}

fn native_event_name(ev: &str) -> &'static str {
    match ev {
        "pre_tool" => "PreToolUse",
        "post_tool" => "PostToolUse",
        "turn_start" => "UserPromptSubmit",
        "session_start" => "SessionStart",
        _ => "PreToolUse",
    }
}

pub fn emit_allow(ev: &NormalizedEvent) {
    if ev.event == "post_tool" {
        return;
    }
    let out: &'static str = match ev.host {
        HostId::Antigravity => {
            if ev.event == "turn_start" {
                r#"{"continue":true}"#
            } else if ev.event == "pre_tool" || ev.event == "subagent_start" {
                r#"{"decision":"allow"}"#
            } else {
                "{}"
            }
        }
        HostId::Cursor => {
            if ev.event == "turn_start" {
                r#"{"continue":true}"#
            } else if ev.event == "pre_tool" || ev.event == "subagent_start" {
                r#"{"permission":"allow"}"#
            } else {
                "{}"
            }
        }
        HostId::Claude | HostId::Codex => "{}",
    };
    println!("{out}");
}

pub fn emit_deny(ev: &NormalizedEvent, reason: &str) {
    let out = match ev.host {
        HostId::Antigravity => json!({"decision": "deny", "reason": reason}),
        HostId::Cursor => json!({"permission": "deny", "agent_message": reason, "user_message": reason}),
        HostId::Claude | HostId::Codex => {
            if ev.event == "pre_tool" {
                json!({
                    "hookSpecificOutput": {
                        "hookEventName": native_event_name(&ev.event),
                        "permissionDecision": "deny",
                        "permissionDecisionReason": reason
                    }
                })
            } else {
                json!({"decision": "block", "reason": reason})
            }
        }
    };
    println!("{out}");
}

pub fn emit_rewrite_input(ev: &NormalizedEvent, patch: HashMap<String, Value>, fallback_deny: Option<&str>) {
    if !ev.host.supports_rewrite_input() {
        if let Some(reason) = fallback_deny {
            emit_deny(ev, reason);
        } else {
            emit_allow(ev);
        }
        return;
    }

    let mut patch_map = Map::new();
    for (k, v) in patch {
        patch_map.insert(k, v);
    }

    let out = match ev.host {
        HostId::Antigravity => json!({"decision": "allow", "overwrite": Value::Object(patch_map)}),
        HostId::Cursor => {
            let mut merged = ev.input.clone();
            for (k, v) in patch_map {
                merged.insert(k, v);
            }
            json!({"permission": "allow", "updated_input": Value::Object(merged)})
        }
        HostId::Claude => {
            let mut merged = ev.input.clone();
            for (k, v) in patch_map {
                merged.insert(k, v);
            }
            json!({
                "hookSpecificOutput": {
                    "hookEventName": native_event_name(&ev.event),
                    "permissionDecision": "allow",
                    "updatedInput": Value::Object(merged)
                }
            })
        }
        HostId::Codex => unreachable!(),
    };
    println!("{out}");
}

pub fn emit_rewrite_output(ev: &NormalizedEvent, text: &str) {
    if !ev.host.supports_rewrite_output() {
        return;
    }
    let out = match ev.host {
        HostId::Antigravity => Some(json!({"overwriteResult": text})),
        HostId::Cursor => {
            if mcp_tool_rx().is_match(&ev.tool_name) {
                Some(json!({"updated_mcp_tool_output": text}))
            } else {
                None
            }
        }
        HostId::Claude => {
            let key = if mcp_tool_rx().is_match(&ev.tool_name) {
                "updatedMCPToolOutput"
            } else {
                "updatedToolOutput"
            };
            Some(json!({
                "hookSpecificOutput": {
                    "hookEventName": native_event_name(&ev.event),
                    (key): text
                }
            }))
        }
        HostId::Codex => None,
    };
    if let Some(val) = out {
        println!("{val}");
    }
}

#[allow(dead_code)]
pub fn emit_context(ev: &NormalizedEvent, text: &str) {
    let out = match ev.host {
        HostId::Antigravity => json!({
            "injectSteps": [{
                "systemMessage": {
                    "systemMessage": text
                }
            }]
        }),
        HostId::Cursor => {
            if ev.event == "turn_start" {
                json!({"continue": true, "additional_context": text})
            } else {
                json!({"additional_context": text})
            }
        }
        HostId::Claude | HostId::Codex => json!({
            "hookSpecificOutput": {
                "hookEventName": native_event_name(&ev.event),
                "additionalContext": text
            }
        }),
    };
    println!("{out}");
}

/// Emits a non-blocking allow response with an advisory soft hint (used in `Low` routing mode
/// for huge blind dumps / trivial searches without ever hard-denying the tool call).
pub fn emit_allow_hint(ev: &NormalizedEvent, hint: &str) {
    if ev.event == "post_tool" {
        return;
    }
    let out = match ev.host {
        HostId::Antigravity => json!({
            "decision": "allow",
            "injectSteps": [{
                "systemMessage": {
                    "systemMessage": hint
                }
            }]
        }),
        HostId::Cursor => json!({
            "permission": "allow",
            "additional_context": hint
        }),
        HostId::Claude | HostId::Codex => json!({
            "hookSpecificOutput": {
                "hookEventName": native_event_name(&ev.event),
                "permissionDecision": "allow",
                "additionalContext": hint
            }
        }),
    };
    println!("{out}");
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedPatch {
    pub files: Vec<String>,
    pub hunks: usize,
    pub added_lines: usize,
    pub removed_lines: usize,
}

impl ParsedPatch {
    pub fn changed_lines(&self) -> usize {
        self.added_lines.max(self.removed_lines)
    }
}

/// Parses Codex `apply_patch` (`*** Begin Patch` / `*** Update File:` / `*** Add File:`)
/// as well as standard unified diffs (`diff --git`, `+++ b/...`, `@@ ... @@`).
pub fn parse_apply_patch(patch_text: &str) -> ParsedPatch {
    let mut out = ParsedPatch::default();
    let mut in_file_body = false;

    let mut push_file = |raw: &str| {
        let p = raw
            .trim()
            .trim_matches('"')
            .trim_start_matches("a/")
            .trim_start_matches("b/")
            .replace('\\', "/");
        if !p.is_empty() && p != "/dev/null" && !out.files.iter().any(|x| x == &p) {
            out.files.push(p);
        }
    };

    for raw_line in patch_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix("*** Add File:") {
            push_file(rest);
            in_file_body = true;
            continue;
        }
        if let Some(rest) = line.strip_prefix("*** Update File:") {
            push_file(rest);
            in_file_body = true;
            continue;
        }
        if let Some(rest) = line.strip_prefix("*** Delete File:") {
            push_file(rest);
            in_file_body = true;
            continue;
        }
        if let Some(rest) = line.strip_prefix("*** Move to:") {
            push_file(rest);
            continue;
        }
        if line.starts_with("*** End Patch") || line.starts_with("*** Begin Patch") || line.starts_with("*** End of File") {
            continue;
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            if let Some(b_part) = rest.split_whitespace().last() {
                push_file(b_part);
                in_file_body = true;
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("+++ ") {
            let clean = rest.split('\t').next().unwrap_or(rest);
            push_file(clean);
            in_file_body = true;
            continue;
        }
        if line.starts_with("--- ") {
            continue;
        }
        if line.starts_with("@@") {
            out.hunks += 1;
            in_file_body = true;
            continue;
        }
        if in_file_body {
            if line.starts_with('+') {
                out.added_lines += 1;
            } else if line.starts_with('-') {
                out.removed_lines += 1;
            }
        }
    }

    if out.hunks == 0 && (out.added_lines > 0 || out.removed_lines > 0) {
        out.hunks = out.files.len().max(1);
    }
    out
}

pub fn session_key(ev: &NormalizedEvent) -> Option<String> {
    if ev.session_id.is_empty() {
        return None;
    }
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(ev.session_id.as_bytes());
    let hex: String = h.finalize().iter().take(10).map(|b| format!("{b:02x}")).collect();
    Some(hex)
}

pub fn find_jstack_root() -> PathBuf {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        if let Ok(p) = env::var("JSTACK_ROOT") {
            let pb = PathBuf::from(p);
            if pb.is_dir() {
                return pb;
            }
        }
        if let Ok(exe) = env::current_exe() {
            // Expect .../JStack/rust/bin/jstack-fast.exe or .../JStack/rust/target/release/jstack-fast.exe
            let mut cur = exe.parent();
            for _ in 0..5 {
                if let Some(d) = cur {
                    if d.join("hosts.json").is_file() && d.join("local-aide").is_dir() {
                        return d.to_path_buf();
                    }
                    cur = d.parent();
                }
            }
        }
        if let Ok(home) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
            let p = Path::new(&home).join(".gemini").join("antigravity").join("scratch").join("JStack");
            if p.is_dir() {
                return p;
            }
        }
        env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    })
    .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_key_is_20_hex_sha256() {
        let ev = parse_normalized_event(r#"{"conversationId":"conv-abc-123"}"#, &[], "pre_tool");
        let k = session_key(&ev).unwrap();
        assert_eq!(k.len(), 20);
        assert!(k.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn parses_codex_apply_patch_and_unified_diff() {
        let codex_patch = "*** Begin Patch\n\
*** Update File: src/app.ts\n\
@@ -1,3 +1,5 @@\n\
 const a = 1;\n\
-const b = 2;\n\
+const b = 20;\n\
+const c = 30;\n\
@@ -10,2 +12,3 @@\n\
+const d = 40;\n\
*** Add File: src/new_mod.ts\n\
+export const x = 1;\n\
+export const y = 2;\n\
*** End Patch\n";
        let parsed = parse_apply_patch(codex_patch);
        assert_eq!(parsed.files, vec!["src/app.ts", "src/new_mod.ts"]);
        assert_eq!(parsed.hunks, 2);
        assert_eq!(parsed.added_lines, 5);
        assert_eq!(parsed.removed_lines, 1);
        assert_eq!(parsed.changed_lines(), 5);

        let raw_ev = parse_normalized_event(
            &json!({
                "hook_event_name": "PreToolUse",
                "tool_name": "apply_patch",
                "tool_input": codex_patch,
                "turn_id": "t1"
            })
            .to_string(),
            &["--host".into(), "codex".into()],
            "pre_tool",
        );
        assert_eq!(raw_ev.host, HostId::Codex);
        assert_eq!(raw_ev.input.get("patch").and_then(Value::as_str), Some(codex_patch));
    }

    #[test]
    fn unwraps_antigravity_lazy_call_mcp_tool() {
        let ev = parse_normalized_event(
            &json!({
                "conversationId": "c1",
                "cwd": "C:/repo",
                "toolCall": {
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "local-aide",
                        "ToolName": "local_execute",
                        "Arguments": {"mode": "edit_file", "path": "src/a.py"}
                    }
                }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert_eq!(ev.host, HostId::Antigravity);
        assert_eq!(ev.tool_name, "local_execute");
        assert_eq!(ev.input.get("mode").and_then(Value::as_str), Some("edit_file"));
        assert_eq!(ev.input.get("path").and_then(Value::as_str), Some("src/a.py"));
        assert!(mcp_tool_rx().is_match("call_mcp_tool"));
        assert!(mcp_tool_rx().is_match("CallMcpTool"));
        assert!(mcp_tool_rx().is_match("local_analyze"));
    }

    #[test]
    fn unwraps_antigravity_call_mcp_tool_string_arguments() {
        let ev = parse_normalized_event(
            &json!({
                "conversationId": "c1",
                "toolCall": {
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "local-aide",
                        "ToolName": "local_analyze",
                        "Arguments": "{\"mode\":\"search\",\"pattern\":\"foo\"}"
                    }
                }
            })
            .to_string(),
            &["--host".into(), "antigravity".into()],
            "pre_tool",
        );
        assert_eq!(ev.tool_name, "local_analyze");
        assert_eq!(ev.input.get("mode").and_then(Value::as_str), Some("search"));
        assert_eq!(ev.input.get("pattern").and_then(Value::as_str), Some("foo"));
    }
}
