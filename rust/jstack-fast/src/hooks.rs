use crate::dialect::{
    arg_val, command_of, emit_allow, emit_deny, emit_rewrite_input, emit_rewrite_output,
    find_jstack_root, output_text, parse_apply_patch, parse_normalized_event, read_stdin_all,
    session_key, HostId, NormalizedEvent,
};
use crate::runtime::{
    check_and_record_optout, fetch_router_status_fast, file_mtime_ms, get_guard_bypass_reason,
    is_ollama_reachable, is_test_isolated, jexec_script_path, local_git_script_path,
    log_hook_block, now_unix_ms, resolve_node_exe, resolve_state_dir,
};
use chrono::Utc;
use memchr::memchr_iter;
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const MAX_FULL_LINES: usize = 150;
const MAX_RANGE_LINES: usize = 120;
const MAX_FILE_BYTES: u64 = 512 * 1024;
const LAST_CALL_TTL_MS: i64 = 15 * 60 * 1000;
const MAX_UNASSISTED_NARROW_READS: u64 = 2;
const LARGE_WRITE_CAP_LINES: usize = 80;
const WRITE_WINDOW_MS: i64 = 10 * 60 * 1000;
const WRITE_SOFT_NUDGE_ALLOW: usize = 2;
const MAX_AGENTS_AGE_MS: i64 = 30 * 60 * 1000;
const MAX_CACHE_FILES: usize = 100;
const MAX_CACHE_BYTES: u64 = 50 * 1024 * 1024;
const POST_COMPRESS_EXEMPT_READ_LINES: usize = 120;
const DEFAULT_COMPRESS_THRESHOLD_BYTES: usize = 3072;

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

fn load_path_policy() -> PathPolicy {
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
    let mut out = String::with_capacity(((input.len() + 2) / 3) * 4);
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

    let tool = ev.tool_name.as_str();
    let lower_tool = tool.to_ascii_lowercase();
    if lower_tool == "find_by_name" || lower_tool == "glob" {
        return emit_allow(ev);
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
                return emit_allow(ev);
            }
            sp = p.to_string_lossy().into_owned();
        }
        if !is_ollama_reachable() {
            return emit_allow(ev);
        }
        let reason = "Blocked workspace-wide grep_search/Grep: Use local_analyze(mode=\"search\", dir=..., pattern=..., prompt=...) so qwen4-35b-a3b:iq4xs searches and summarizes matches with zero cloud tokens (single-file grep is allowed directly).";
        let tgt = if sp.is_empty() {
            ev.input
                .get("Query")
                .or_else(|| ev.input.get("pattern"))
                .and_then(Value::as_str)
                .unwrap_or("")
        } else {
            &sp
        };
        log_hook_block("command", ev.host.as_str(), tool, tgt, reason);
        return emit_deny(ev, reason);
    }

    let (cmd_key, cmd_line) = command_of(ev);
    if matches!(lower_tool.as_str(), "run_command" | "shell" | "bash") && !cmd_line.is_empty() {
        static EXEMPT_CMD_RX: OnceLock<Regex> = OnceLock::new();
        static SEARCH_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_DIFF_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_STAT_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_CP_RX: OnceLock<Regex> = OnceLock::new();
        static BUILD_RX: OnceLock<Regex> = OnceLock::new();
        static VERBOSE_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_LOG_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_LOG_P_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_SHOW_RX: OnceLock<Regex> = OnceLock::new();
        static GIT_SHOW_OK_RX: OnceLock<Regex> = OnceLock::new();

        if is_jexec_command(&cmd_line) {
            return emit_allow(ev);
        }

        let exempt_rx = EXEMPT_CMD_RX.get_or_init(|| {
            Regex::new(r"(?i)local-aide\.ps1|local-aide-mcp\.mjs|local-git\.mjs|graphify\.auto\.worker|jstack-fast").unwrap()
        });
        let search_rx = SEARCH_RX.get_or_init(|| {
            Regex::new(r#"(?i)^\s*(?:(?:&\s*)?(?:[A-Za-z_]\w*=\S+\s+)*)(rg|grep|findstr|Select-String)\b"#).unwrap()
        });
        let git_diff_rx = GIT_DIFF_RX.get_or_init(|| {
            Regex::new(r#"(?i)^\s*git\s+(?:-C\s+(?:"[^"]+"|\S+)\s+)?diff\b"#).unwrap()
        });
        let git_stat_rx = GIT_STAT_RX.get_or_init(|| Regex::new(r"(?i)--(stat|name-only|name-status|shortstat)\b").unwrap());
        let git_cp_rx = GIT_CP_RX.get_or_init(|| {
            Regex::new(r#"(?i)^\s*git\s+(?:-C\s+(?:"[^"]+"|\S+)\s+)?(commit|push)\b"#).unwrap()
        });
        let build_rx = BUILD_RX.get_or_init(|| {
            Regex::new(r#"(?i)^\s*(?:&\s*(?:'[^']+'|"[^"]+"|\$\w+|\S+)\s+)?(?:dotnet\s+(?:build|test|publish)|(?:npm|yarn|pnpm)(?:\.cmd)?\s+(?:test|install|i|ci|run\s+(?:test|build|lint))|npx\s+(?:vitest|jest|tsc|eslint)|(?:node(?:\.exe)?\s+--test\b)|(?:pytest|vitest|jest|ruff\s+check|eslint\b|tsc\b)|python3?(?:\.exe)?\s+-m\s+(?:pytest|pip\s+install)|pip3?\s+install|cargo\s+(?:test|build)|go\s+test|mvn\b|gradle\b|gradlew\b|cmake\s+--build\b|make\b)"#).unwrap()
        });
        let verbose_rx = VERBOSE_RX.get_or_init(|| Regex::new(r"(?i)^\s*(kubectl\s+logs\b|Get-WinEvent\b)").unwrap());
        let git_log_rx = GIT_LOG_RX.get_or_init(|| Regex::new(r#"(?i)^\s*git\s+(?:-C\s+(?:"[^"]+"|\S+)\s+)?log\b"#).unwrap());
        let git_log_p_rx = GIT_LOG_P_RX.get_or_init(|| Regex::new(r"(?i)(?:^|\s)(-p|--patch)\b").unwrap());
        let git_show_rx = GIT_SHOW_RX.get_or_init(|| Regex::new(r#"(?i)^\s*git\s+(?:-C\s+(?:"[^"]+"|\S+)\s+)?show\b"#).unwrap());
        let git_show_ok_rx = GIT_SHOW_OK_RX.get_or_init(|| Regex::new(r"(?i)--(stat|name-only|name-status|format|pretty)\b").unwrap());

        let segments = split_shell_segments(&cmd_line);
        let mut all_exempt = !segments.is_empty();
        let mut rewritten_parts: Vec<(String, String)> = Vec::with_capacity(segments.len());
        let mut any_rewritten = false;
        let mut cap_reason_acc = String::new();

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
            all_exempt = false;

            if search_rx.is_match(trimmed) {
                if !is_ollama_reachable() {
                    return emit_allow(ev);
                }
                let reason = "Blocked shell search (rg/grep/findstr/Select-String): Use local_analyze(mode=\"search\", dir=..., pattern=..., prompt=...) to search locally and summarize with qwen4-35b-a3b:iq4xs.";
                log_hook_block("command", ev.host.as_str(), tool, &cmd_line, reason);
                return emit_deny(ev, reason);
            }

            if git_diff_rx.is_match(trimmed) && !git_stat_rx.is_match(trimmed) {
                if !is_ollama_reachable() {
                    return emit_allow(ev);
                }
                let reason = "Blocked `git diff`: Use local_analyze(mode=\"diff\", repoDir=..., staged=..., prompt=...) to summarize/review the diff with qwen4-35b-a3b:iq4xs.";
                log_hook_block("command", ev.host.as_str(), tool, &cmd_line, reason);
                return emit_deny(ev, reason);
            }

            if git_cp_rx.is_match(trimmed) {
                if !is_ollama_reachable() {
                    return emit_allow(ev);
                }
                let lg = local_git_script_path();
                let reason = format!("Blocked raw `git commit`/`git push` in shell: Use local_execute(mode=\"git\", repoDir=..., action=\"commit_and_push\"|\"commit\"|\"push\") MCP tool—or if unavailable, run: node \"{lg}\" --repo \"<repoDir>\" --action commit_and_push (qwen4-35b-a3b:iq4xs drafts the commit message, commits, and pushes with zero cloud tokens).");
                log_hook_block("command", ev.host.as_str(), tool, &cmd_line, &reason);
                return emit_deny(ev, &reason);
            }

            if build_rx.is_match(trimmed) {
                if !is_ollama_reachable() {
                    return emit_allow(ev);
                }
                let reason = "Blocked build/test/lint/install command in raw shell: Use local_execute(mode=\"run_triage\", command=..., cwd=..., prompt=...) or local_execute(mode=\"test_fix_loop\", command=..., cwd=..., files=[...]) so qwen4-35b-a3b:iq4xs runs it and triages/fixes verbose output with minimal cloud tokens.";
                log_hook_block("command", ev.host.as_str(), tool, &cmd_line, reason);
                return emit_deny(ev, reason);
            }

            if let Some((allow_direct, rewritten, cap_reason)) = rewrite_segment_with_cap(seg) {
                if !allow_direct {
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
                if !is_ollama_reachable() {
                    return emit_allow(ev);
                }
                let reason = "Blocked verbose log/patch dump in raw shell: Use local_execute(mode=\"run_triage\", command=..., cwd=..., prompt=...) or local_analyze(mode=\"read_smart\", files=[...], query=\"...\") so qwen4-35b-a3b:iq4xs summarizes and auto-compacts large outputs with minimal cloud tokens.";
                log_hook_block("command", ev.host.as_str(), tool, &cmd_line, reason);
                return emit_deny(ev, reason);
            }

            rewritten_parts.push((seg.clone(), sep.clone()));
        }

        if all_exempt {
            return emit_allow(ev);
        }

        if any_rewritten {
            if !is_ollama_reachable() {
                return emit_allow(ev);
            }
            let combined: String = rewritten_parts
                .into_iter()
                .map(|(s, sep)| format!("{s}{sep}"))
                .collect();
            log_hook_block("command-overwrite", ev.host.as_str(), tool, &cmd_line, &cap_reason_acc);
            let mut patch = HashMap::new();
            patch.insert(cmd_key.to_string(), Value::String(combined));
            let fallback = "Blocked uncapped log/file dump in raw shell: Pass -Tail 60 / --tail 60, or use local_execute(mode=\"run_triage\", command=..., cwd=..., prompt=...) / local_analyze(mode=\"read_smart\", files=[...], query=\"...\").";
            return emit_rewrite_input(ev, patch, Some(fallback));
        }

        let is_bg = ev.input.get("is_background").and_then(Value::as_bool).unwrap_or(false)
            || ev.input.get("run_in_background").and_then(Value::as_bool).unwrap_or(false);
        if ev.host.wraps_shell() && !is_bg && !is_trivial_or_stateful_cmd(&cmd_line) {
            let mut patch = HashMap::new();
            patch.insert(cmd_key.to_string(), Value::String(jexec_command(ev.host, &cmd_line)));
            return emit_rewrite_input(ev, patch, None);
        }
    }

    emit_allow(ev);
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

    let tool = if ev.tool_name.is_empty() { "read_file" } else { &ev.tool_name };
    let mut fp = String::new();
    for k in ["Path", "AbsolutePath", "path", "file_path", "target_file"] {
        if let Some(s) = ev.input.get(k).and_then(Value::as_str) {
            if !s.is_empty() {
                fp = s.to_string();
                break;
            }
        }
    }
    if fp.is_empty() {
        return emit_allow(ev);
    }

    let full = if Path::new(&fp).is_absolute() {
        PathBuf::from(&fp)
    } else {
        Path::new(&ev.cwd).join(&fp)
    };
    let meta = match fs::metadata(&full) {
        Ok(m) if m.is_file() => m,
        _ => return emit_allow(ev),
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
        return emit_allow(ev);
    }

    let norm = full.to_string_lossy().replace('\\', "/");
    if is_path_exempt_by_policy(&norm, true) {
        return emit_allow(ev);
    }

    if matches!(ext.as_str(), ".md" | ".mdc" | ".txt") && meta.len() <= MAX_FILE_BYTES {
        return emit_allow(ev);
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

    let is_narrow = (start_line > 0 && end_line >= start_line && (end_line - start_line + 1) as usize <= MAX_RANGE_LINES)
        || (limit > 0 && (limit as usize) <= MAX_RANGE_LINES);

    let full_str = full.to_string_lossy();
    if meta.len() > MAX_FILE_BYTES && !is_narrow {
        if !is_ollama_reachable() {
            return emit_allow(ev);
        }
        let reason = format!(
            "Blocked full read of massive file ({}KB > 512KB) on \"{full_str}\". Use local_analyze(mode=\"read_smart\", files=[\"{full_str}\"], query=\"...\") or local_analyze(mode=\"skeleton\", files=[\"{full_str}\"]), or pass a narrow line range (<={MAX_RANGE_LINES} lines).",
            meta.len() / 1024
        );
        log_hook_block("read", ev.host.as_str(), tool, &full_str, &reason);
        return emit_deny(ev, &reason);
    }

    let line_count = if meta.len() <= 5 * 1024 * 1024 {
        fs::read(&full).map(|b| fast_count_lines(&b)).unwrap_or(MAX_FULL_LINES + 1)
    } else {
        MAX_FULL_LINES + 1
    };
    if line_count <= MAX_FULL_LINES {
        return emit_allow(ev);
    }

    let state_dir = resolve_state_dir();
    let ck = session_key(ev);

    if is_narrow {
        if ck.is_none() || has_recent_local_call(&state_dir, ck.as_deref()) {
            return emit_allow(ev);
        }
        if !is_ollama_reachable() {
            return emit_allow(ev);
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
                "Blocked chunked read evasion ({count} narrow reads without calling local qwen4 yet; \"{full_str}\" has {line_count} lines). Call local_analyze(mode=\"read_smart\"|\"skeleton\"|\"files\", files=[\"{full_str}\"], query=\"...\") first to analyze locally with zero cloud tokens, then do targeted surgical reads."
            );
            log_hook_block("read", ev.host.as_str(), tool, &full_str, &reason);
            return emit_deny(ev, &reason);
        }
        count += 1;
        files.insert(fkey, json!(prev + 1));
        let _ = fs::create_dir_all(&sessions_dir);
        let _ = fs::write(&tracker_path, json!({"count": count, "files": files, "updatedAt": now}).to_string());
        return emit_allow(ev);
    }

    if ev.host.strips_read_range() && start_line == 0 && end_line == 0 && limit == 0 {
        if has_recent_local_call(&state_dir, ck.as_deref()) {
            return emit_allow(ev);
        }
    }

    if !is_ollama_reachable() {
        return emit_allow(ev);
    }

    let reason = format!(
        "Blocked full-file read ({line_count} lines > {MAX_FULL_LINES}) on \"{full_str}\" to offload busy work to local qwen4 and save cloud tokens. Call local_analyze(mode=\"read_smart\", files=[\"{full_str}\"], query=\"...\") or local_analyze(mode=\"skeleton\", files=[\"{full_str}\"]), or pass a targeted line range (<={MAX_RANGE_LINES} lines)."
    );
    log_hook_block("read", ev.host.as_str(), tool, &full_str, &reason);
    emit_deny(ev, &reason);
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

/// Soft-Nudge-Then-Cap write guard:
/// - Writes/edits <= 80 lines: always allowed immediately
/// - #1 and #2 large (>80L) writes within a 10-minute rolling window: allowed (eliminates 172K-token retry loops)
/// - #3+ large (>80L) writes within 10 minutes: denied ONLY when local AI host is unlocked and has freeSlots > 0
fn run_write_guard(ev: &NormalizedEvent) {
    if check_and_record_optout(ev) || get_guard_bypass_reason().is_some() {
        return emit_allow(ev);
    }
    let tool = if ev.tool_name.is_empty() { "write_file" } else { &ev.tool_name };
    let lower_tool = tool.to_ascii_lowercase();

    let mut fp = String::new();
    for k in ["Path", "TargetFile", "path", "file_path", "target_file"] {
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

    let (target_label, lines) = if is_apply_patch {
        let patch_str = ev
            .input
            .get("patch")
            .or_else(|| ev.input.get("input"))
            .or_else(|| ev.input.get("patchText"))
            .or_else(|| ev.input.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let parsed = parse_apply_patch(patch_str);
        if !parsed.files.is_empty() {
            let all_exempt = parsed
                .files
                .iter()
                .all(|f| is_path_exempt_by_policy(f, true) || is_doc_or_config_ext(f));
            if all_exempt {
                return emit_allow(ev);
            }
            let lbl = if fp.is_empty() { parsed.files.join(", ") } else { fp.clone() };
            (lbl, parsed.changed_lines())
        } else {
            if !fp.is_empty() && (is_path_exempt_by_policy(&fp, true) || is_doc_or_config_ext(&fp)) {
                return emit_allow(ev);
            }
            (fp.clone(), fast_count_lines(patch_str.as_bytes()))
        }
    } else {
        if !fp.is_empty() && (is_path_exempt_by_policy(&fp, true) || is_doc_or_config_ext(&fp)) {
            return emit_allow(ev);
        }
        if is_edit {
            let l = if let Some(chunks) = ev
                .input
                .get("Edits")
                .or_else(|| ev.input.get("ReplacementChunks"))
                .or_else(|| ev.input.get("edits"))
                .and_then(Value::as_array)
            {
                let mut total = 0usize;
                for c in chunks {
                    let s = c
                        .get("Replacement")
                        .or_else(|| c.get("ReplacementContent"))
                        .or_else(|| c.get("replacement"))
                        .or_else(|| c.get("new_string"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    total += fast_count_lines(s.as_bytes());
                }
                total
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
                fast_count_lines(s.as_bytes())
            };
            (fp.clone(), l)
        } else {
            let content = ev
                .input
                .get("Content")
                .or_else(|| ev.input.get("CodeContent"))
                .or_else(|| ev.input.get("content"))
                .or_else(|| ev.input.get("contents"))
                .and_then(Value::as_str)
                .unwrap_or("");
            (fp.clone(), fast_count_lines(content.as_bytes()))
        }
    };

    if lines <= LARGE_WRITE_CAP_LINES {
        return emit_allow(ev);
    }

    let state_dir = resolve_state_dir();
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
        let _ = fs::create_dir_all(&sessions_dir);
        let _ = fs::write(
            &tracker_path,
            json!({ "timestamps": timestamps, "updatedAt": now }).to_string(),
        );
        return emit_allow(ev);
    }

    // #3+ large (>80L) write within 10m -> cap ONLY when local AI host is unlocked and has freeSlots > 0
    let Some(status) = fetch_router_status_fast() else {
        return emit_allow(ev);
    };
    if status.locked || status.free_slots == 0 {
        return emit_allow(ev);
    }

    let count_n = timestamps.len() + 1;
    let reason = format!(
        "Blocked large native write #{count_n} ({lines} lines > {LARGE_WRITE_CAP_LINES}L in 10m window; Oflo host has {}/{} slots free) on \"{target_label}\". Offload bulk edits/writes to local_execute(mode=\"write_file\"|\"apply_patch\"|\"edit_file\", ...) or local_agent so local qwen4 authors it with zero cloud output tokens.",
        status.free_slots, status.total_slots
    );
    log_hook_block("write", ev.host.as_str(), tool, &target_label, &reason);
    emit_deny(ev, &reason);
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SwarmClass {
    InfraExempt,
    ComplexCloud,
    TediousLocal,
    Neutral,
}

fn classify_swarm_task(worker_name: &str, sub_type: &str, brief: &str) -> SwarmClass {
    static INFRA_ROLE_RX: OnceLock<Regex> = OnceLock::new();
    static COMPLEX_RX: OnceLock<Regex> = OnceLock::new();
    static TEDIOUS_RX: OnceLock<Regex> = OnceLock::new();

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
        return SwarmClass::InfraExempt;
    }
    if INFRA_ROLE_RX
        .get_or_init(|| {
            Regex::new(r"(?i)^(monitor|narrator|verifier|reviewer|judge|cross[-_]?judge|shepherd|submit[-_]?shepherd|planner|coordinator)(-\d+)?$").unwrap()
        })
        .is_match(worker_name.trim())
    {
        return SwarmClass::InfraExempt;
    }

    let obj = extract_objective_zone(brief);
    let combined = format!("{} {}", worker_name.trim(), obj);

    let complex_rx = COMPLEX_RX.get_or_init(|| {
        Regex::new(r"(?i)\b(architect\w*|system[\s-]design|race[\s-]?condition|concurren\w+|deadlock|oom|kernel|win32|ffi|ssh|live[\s-]?debug|security[\s-]?audit|vulnerab\w+|compil\w*|gpu[\s-]?driver|vram|cuda|deploy\w*|tunnel|investigat\w*|root[\s-]?cause|diagnos\w*|forensic|overhaul|protocol|state[\s-]?machine|cross[-_]?system|rubric|arena|synthesi[sz]\w*|adversarial|threat[\s-]?model|bottleneck|memory[\s-]?leak|perf(?:ormance)?[\s-]?profil\w*)\b").unwrap()
    });
    if complex_rx.is_match(&combined) {
        return SwarmClass::ComplexCloud;
    }

    let tedious_rx = TEDIOUS_RX.get_or_init(|| {
        Regex::new(r"(?i)\b(docs?|documentation|readme|unit[\s-]?tests?|test[\s-]?fixtures?|test[\s-]?cases?|boilerplate|crud|scaffold\w*|bulk[\s-]?rename|comments?|docstrings?|jsdoc|formatting|lint[\s-]?cleanup|migrat(?:e|ion)|config(?:uration)?[\s-]?update|schema[\s-]?update|type[\s-]?definitions?|repetitive|changelog|batch[\s-]?edit|summarize[\s-]?files?|inventory|catalog|grep[\s-]?all|search[\s-]?all)\b").unwrap()
    });
    if !obj.is_empty() && tedious_rx.is_match(&obj) {
        return SwarmClass::TediousLocal;
    }

    SwarmClass::Neutral
}

fn run_swarm_guard(ev: &NormalizedEvent) {
    let tool = if ev.tool_name.is_empty() { "subagent" } else { &ev.tool_name };
    let is_invoke_subagent = tool.eq_ignore_ascii_case("invoke_subagent");

    if tool == "swarm" || ev.input.contains_key("action") {
        let act = ev.input.get("action").and_then(Value::as_str).unwrap_or("");
        if !act.eq_ignore_ascii_case("add") {
            return emit_allow(ev);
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
    let rewrite_model = resolve_lower_model_vendor(ev, req_model, &cfg);

    let allow_with_model = |rm: Option<String>| {
        if let Some(m) = rm {
            if !is_invoke_subagent {
                let mut patch = HashMap::new();
                patch.insert("model".into(), Value::String(m));
                return emit_rewrite_input(ev, patch, None);
            }
        }
        emit_allow(ev);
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

    let cls = classify_swarm_task(wname, sub_type, brief);
    // Stage 1 & Stage 2 infra and complex-reasoning exemptions
    if matches!(cls, SwarmClass::InfraExempt | SwarmClass::ComplexCloud) {
        return allow_with_model(rewrite_model);
    }

    let skip_local = check_and_record_optout(ev) || get_guard_bypass_reason().is_some();
    if !skip_local {
        let Some(status) = fetch_router_status_fast() else {
            return allow_with_model(rewrite_model);
        };
        if status.locked || status.free_slots == 0 {
            return allow_with_model(rewrite_model);
        }

        let state_dir = resolve_state_dir();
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
                "Blocked cloud swarm worker (Oflo host {}/{} slots free): Stage 1 requires spawning the first {first_count} tedious/routine sub-agents via local_agent(action=\"start\", tasks=[...]) FIRST, then Stage 2 dynamic routing (local qwen4 for tedious work + cloud workers floored at {floor} for complex work).",
                status.free_slots, status.total_slots
            );
            let tgt = if !wname.is_empty() { wname } else { "swarm-add" };
            log_hook_block("swarm", ev.host.as_str(), tool, tgt, &reason);
            return emit_deny(ev, &reason);
        } else if cls == SwarmClass::TediousLocal {
            let reason = format!(
                "Dynamic routing -> LOCAL qwen4 (Oflo host {}/{} slots free): Objective looks like tedious/high-token busy work (docs, boilerplate, tests, formatting, config/schema, repetitive edits). Route to local_agent(action=\"start\", tasks=[...]) or local_analyze so cloud workers stay reserved for complex architecture, debugging, and high-judgment tasks.",
                status.free_slots, status.total_slots
            );
            let mut b_end = brief.len().min(60);
            while b_end > 0 && !brief.is_char_boundary(b_end) {
                b_end -= 1;
            }
            let tgt = if wname.is_empty() { &brief[..b_end] } else { wname };
            log_hook_block("swarm", ev.host.as_str(), tool, tgt, &reason);
            return emit_deny(ev, &reason);
        }
    }

    allow_with_model(rewrite_model);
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
        || (lower_tool.starts_with("mcp_") && lower_tool.contains("local_"))
        || (lower_tool.starts_with("mcp__") && lower_tool.contains("local_"))
        || lower_tool.contains("local-aide")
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
    if is_read_tool {
        let fp = ev
            .input
            .get("Path")
            .or_else(|| ev.input.get("path"))
            .or_else(|| ev.input.get("file_path"))
            .or_else(|| ev.input.get("target_file"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .replace('\\', "/");
        if is_path_exempt_by_policy(&fp, true) {
            return;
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
        if (start_line > 0 && end_line >= start_line && (end_line - start_line + 1) as usize <= POST_COMPRESS_EXEMPT_READ_LINES)
            || (limit > 0 && (limit as usize) <= POST_COMPRESS_EXEMPT_READ_LINES)
        {
            return;
        }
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

fn run_track_call(ev: &NormalizedEvent) {
    let lower_tool = ev.tool_name.to_ascii_lowercase();
    let is_shell = matches!(lower_tool.as_str(), "run_command" | "shell" | "bash");

    let (is_local_mcp, is_local_llm, is_local_swarm, is_local_agents, is_local_cli) = if is_shell {
        let (_, cmd) = command_of(ev);
        static CLI_RX: OnceLock<Regex> = OnceLock::new();
        let cli = CLI_RX
            .get_or_init(|| Regex::new(r#"(?i)(?:^|[\s"'\\/])(local-aide\.ps1|local-git\.mjs)\b"#).unwrap())
            .is_match(&cmd);
        (false, false, false, false, cli)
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
        let is_llm = is_leg_llm || (is_ma && mode != "skeleton" && mode != "repomap") || is_me || (is_mg && (action == "start" || action == "swarm"));
        let is_sw = LEG_SW_RX.get_or_init(|| Regex::new(r"(?i)(?:^|[^a-z0-9])local_swarm(?:$|[^a-z0-9_])").unwrap()).is_match(&target) || (is_mg && action == "swarm");
        let is_ag = LEG_AG_RX.get_or_init(|| Regex::new(r"(?i)(?:^|[^a-z0-9])local_agent_start(?:$|[^a-z0-9_])").unwrap()).is_match(&target) || (is_mg && action == "start");
        (is_mcp, is_llm, is_sw, is_ag, false)
    };

    if (!is_local_mcp && !is_local_cli) || is_test_isolated(env::var("LOCAL_AIDE_STATE_DIR").ok().as_deref()) {
        return;
    }
    let Some(ck) = session_key(ev) else {
        return;
    };
    let sessions_dir = resolve_state_dir().join("sessions");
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
        assert_eq!(
            classify_swarm_task("rust-engine-builder", "poteto-agent", &complex_brief),
            SwarmClass::ComplexCloud
        );

        let tedious_brief = "Goal: Write unit tests and docstrings for the 12 helper modules across src/utils/.";
        assert_eq!(
            classify_swarm_task("test-writer", "generalPurpose", tedious_brief),
            SwarmClass::TediousLocal
        );

        assert_eq!(
            classify_swarm_task("verifier-1", "poteto-agent", tedious_brief),
            SwarmClass::InfraExempt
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
        assert!(is_local_mcp_tool("mcp_jstack_local-aide_local_execute"));
        assert!(is_local_mcp_tool("mcp__local-aide__local_agent"));
        assert!(!is_local_mcp_tool("run_command"));
        assert!(!is_local_mcp_tool("read_file"));
    }
}
