use oflo_core::{
    estimate_code_tokens, normalize_rel_path, CueSurface, CueTier, FileCueRecord, GraphCueReader,
    NetTokenGate,
};
use regex::{Regex, RegexBuilder};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use walkdir::WalkDir;

pub const MAX_SKELETON_BYTES: u64 = 2 * 1024 * 1024;
pub const CAP_REPOMAP: usize = 6144;
pub const CAP_SKELETON: usize = 6144;
pub const CAP_READ_SMART: usize = 6144;
pub const CAP_DEFAULT: usize = 4096;
pub const CAP_AGENT: usize = 8192;

pub fn cap_for_op(op: &str) -> usize {
    if op.starts_with("agent:") {
        return CAP_AGENT;
    }
    let sub = op.split_once(':').map(|(_, s)| s).unwrap_or(op);
    match sub {
        "repomap" => CAP_REPOMAP,
        "skeleton" => CAP_SKELETON,
        "read_smart" | "graph_cues" | "project_guide" => CAP_READ_SMART,
        _ => CAP_DEFAULT,
    }
}

pub fn is_skip_dir(name: &str) -> bool {
    matches!(
        name,
        "node_modules"
            | ".git"
            | "dist"
            | "dist-stage"
            | "build"
            | "out"
            | ".next"
            | ".venv"
            | "venv"
            | "__pycache__"
            | "target"
            | "bin"
            | "obj"
            | ".idea"
            | ".vscode"
            | ".cursor"
            | "coverage"
            | "graphify-out"
            | ".pytest_cache"
            | ".cache"
            | ".turbo"
    )
}

pub fn is_code_ext(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "js" | "mjs"
            | "cjs"
            | "ts"
            | "tsx"
            | "jsx"
            | "py"
            | "ps1"
            | "psm1"
            | "go"
            | "rs"
            | "cs"
            | "java"
            | "kt"
            | "cpp"
            | "c"
            | "h"
            | "hpp"
            | "md"
    )
}

pub fn is_source_ext(path: &Path) -> bool {
    if is_code_ext(path) {
        return true;
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "rb" | "php"
            | "swift"
            | "scala"
            | "sh"
            | "psd1"
            | "bat"
            | "cmd"
            | "json"
            | "yaml"
            | "yml"
            | "toml"
            | "xml"
            | "html"
            | "css"
            | "scss"
            | "txt"
            | "sql"
            | "graphql"
            | "proto"
    )
}

fn symbol_regexes() -> &'static [Regex] {
    static RXS: OnceLock<Vec<Regex>> = OnceLock::new();
    RXS.get_or_init(|| {
        vec![
            Regex::new(r"^\s*(export\s+)?(async\s+)?function\s+([A-Za-z0-9_$]+)\s*\([^)]*\)").unwrap(),
            Regex::new(r"^\s*(export\s+)?(default\s+)?(abstract\s+)?(class|interface|type|enum|struct|trait)\s+([A-Za-z0-9_$]+)").unwrap(),
            Regex::new(r"^\s*(export\s+)?const\s+([A-Za-z0-9_$]+)\s*(?::[^=]+)?=\s*(async\s+)?(\([^)]*\)|[A-Za-z0-9_$]+)(?:\s*:\s*[^=>{]+)?\s*=>").unwrap(),
            Regex::new(r"^\s*(async\s+)?def\s+([A-Za-z0-9_]+)\s*\([^)]*\)").unwrap(),
            Regex::new(r"^\s*function\s+([A-Za-z0-9_-]+)\s*(\([^)]*\))?").unwrap(),
            Regex::new(r"(?i)^\s*param\s*\(").unwrap(),
            Regex::new(r"^\s*(pub(?:\([^)]*\))?\s+)?(async\s+)?fn\s+([A-Za-z0-9_]+)").unwrap(),
            Regex::new(r"^\s*func\s+(\([^)]+\)\s*)?([A-Za-z0-9_]+)\s*\(").unwrap(),
            Regex::new(r"^\s*(public|private|protected|internal)\s+(static\s+)?(async\s+)?[A-Za-z0-9_<>\[\]\?]+\s+([A-Za-z0-9_]+)\s*\(").unwrap(),
            Regex::new(r"^\s*#{1,3}\s+.+").unwrap(),
        ]
    })
}

pub fn matches_symbol(line: &str) -> bool {
    symbol_regexes().iter().any(|re| re.is_match(line))
}

pub fn slice_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

pub fn cap_output_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let note = format!("\n... (truncated from {}B to {}B cap)", s.len(), max_bytes);
    let budget = max_bytes.saturating_sub(note.len());
    let mut kept = String::with_capacity(max_bytes);
    for line in s.split('\n') {
        let add = line.len() + if kept.is_empty() { 0 } else { 1 };
        if kept.len() + add > budget {
            break;
        }
        if !kept.is_empty() {
            kept.push('\n');
        }
        kept.push_str(line);
    }
    if kept.is_empty() {
        let mut end = budget.min(s.len());
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        kept.push_str(&s[..end]);
    }
    kept.push_str(&note);
    kept
}

pub fn extract_skeleton(path: &Path, max_lines: usize, cap_bytes: usize) -> String {
    let meta = match fs::metadata(path) {
        Ok(m) if m.is_file() => m,
        Ok(_) => return format!("=== {} (not a file) ===", path.display()),
        Err(_) => return format!("=== {} (not found) ===", path.display()),
    };
    if meta.len() > MAX_SKELETON_BYTES {
        return format!(
            "=== {} (skipped: {:.1}MB > 2MB) ===",
            path.display(),
            meta.len() as f64 / 1_048_576.0
        );
    }
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => return format!("=== {} (read error: {e}) ===", path.display()),
    };
    let lines: Vec<&str> = text.split('\n').map(|l| l.trim_end_matches('\r')).collect();
    let mut out = vec![format!(
        "=== SKELETON: {} ({} lines) ===",
        path.display(),
        lines.len()
    )];
    let mut count = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        if matches_symbol(line) {
            out.push(format!("L{}: {}", idx + 1, slice_chars(line.trim_end(), 100)));
            count += 1;
            if count >= max_lines {
                out.push(format!("... (truncated at {max_lines} symbols)"));
                break;
            }
        }
    }
    if count == 0 {
        out.push("(no top-level symbols matched; preview first 15 lines)".into());
        for (idx, line) in lines.iter().take(15).enumerate() {
            out.push(format!("L{}: {}", idx + 1, slice_chars(line.trim_end(), 100)));
        }
    }
    cap_output_bytes(&out.join("\n"), cap_bytes)
}

pub fn extract_skeletons_batch(files: &[String], max_lines: usize, cap_bytes: usize) -> String {
    let parts: Vec<String> = files
        .iter()
        .map(|f| extract_skeleton(Path::new(f), max_lines, cap_bytes))
        .collect();
    cap_output_bytes(&parts.join("\n\n"), cap_bytes)
}

pub fn build_repo_map(root_dir: &Path, max_files: usize, cap_bytes: usize) -> String {
    if !root_dir.exists() {
        return format!("Directory not found: {}", root_dir.display());
    }
    let files: Vec<PathBuf> = WalkDir::new(root_dir)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            if e.file_type().is_dir() {
                return !is_skip_dir(&e.file_name().to_string_lossy());
            }
            true
        })
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file() && is_code_ext(e.path()))
        .take(max_files)
        .map(|e| e.into_path())
        .collect();

    let mut blocks = Vec::with_capacity(files.len() + 1);
    blocks.push(format!(
        "=== REPOMAP: {} ({} files) ===",
        root_dir.display(),
        files.len()
    ));
    for f in &files {
        let Ok(meta) = fs::metadata(f) else {
            continue;
        };
        if meta.len() > 512 * 1024 {
            continue;
        }
        let Ok(text) = fs::read_to_string(f) else {
            continue;
        };
        let lines: Vec<&str> = text.split('\n').map(|l| l.trim_end_matches('\r')).collect();
        let mut syms = Vec::new();
        for (idx, l) in lines.iter().enumerate() {
            if syms.len() >= 6 {
                break;
            }
            if matches_symbol(l) {
                syms.push(format!("L{}:{}", idx + 1, slice_chars(l.trim(), 60)));
            }
        }
        let rel = f
            .strip_prefix(root_dir)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| f.to_string_lossy().replace('\\', "/"));
        if syms.is_empty() {
            blocks.push(format!("{rel} ({}L)", lines.len()));
        } else {
            blocks.push(format!("{rel} ({}L) -> {}", lines.len(), syms.join(" | ")));
        }
    }
    cap_output_bytes(&blocks.join("\n"), cap_bytes)
}

pub fn search_directory(root_dir: &Path, pattern: &str, max_matches: usize) -> Result<String, String> {
    if !root_dir.exists() {
        return Err(format!("Directory not found: {}", root_dir.display()));
    }
    let rx = RegexBuilder::new(pattern)
        .case_insensitive(true)
        .build()
        .ok();
    let needle_lower = pattern.to_ascii_lowercase();

    let mut matches = Vec::new();
    for entry in WalkDir::new(root_dir)
        .max_depth(10)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            if e.file_type().is_dir() {
                return !is_skip_dir(&e.file_name().to_string_lossy());
            }
            true
        })
        .filter_map(Result::ok)
    {
        if matches.len() >= max_matches {
            break;
        }
        if !entry.file_type().is_file() {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.len() > 2 * 1024 * 1024 {
            continue;
        }
        let path = entry.path();
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        if bytes.iter().take(512).any(|&b| b == 0) {
            continue; // binary file
        }
        let text = String::from_utf8_lossy(&bytes);
        let rel = path
            .strip_prefix(root_dir)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| path.to_string_lossy().replace('\\', "/"));
        let mut per_file = 0usize;
        for (idx, line) in text.split('\n').enumerate() {
            if matches.len() >= max_matches || per_file >= 20 {
                break;
            }
            let clean = line.trim_end_matches('\r');
            let hit = match &rx {
                Some(r) => r.is_match(clean),
                None => clean.to_ascii_lowercase().contains(&needle_lower),
            };
            if hit {
                matches.push(format!("{rel}:{}:{}", idx + 1, slice_chars(clean.trim(), 160)));
                per_file += 1;
            }
        }
    }

    if matches.is_empty() {
        return Ok("(no matches)".into());
    }
    matches.sort();
    Ok(matches.join("\n"))
}

pub fn read_file_bounded(path: &Path, max_bytes: usize) -> std::io::Result<String> {
    let meta = fs::metadata(path)?;
    if (meta.len() as usize) <= max_bytes {
        return fs::read_to_string(path);
    }
    let mut f = File::open(path)?;
    let mut buf = vec![0u8; max_bytes];
    let n = f.read(&mut buf)?;
    let body = String::from_utf8_lossy(&buf[..n]).into_owned();
    Ok(format!(
        "{body}\n...(truncated from {}KB to {}KB)",
        meta.len() / 1024,
        max_bytes / 1024
    ))
}

// ============================================================================
// Pure LF-normalized exact-patch engine (exact parity with patch-utils.mjs)
// ============================================================================

#[derive(Debug, Clone)]
pub struct TextPatch {
    pub target: String,
    pub replacement: String,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PatchOutcome {
    pub ok: bool,
    pub content: String,
    pub applied: usize,
    pub errors: Vec<String>,
}

pub fn detect_eol(text: &str) -> &'static str {
    if text.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    }
}

pub fn normalize_lf(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

pub fn restore_eol(lf_text: &str, eol: &str) -> String {
    let norm = normalize_lf(lf_text);
    if eol == "\r\n" {
        norm.replace('\n', "\r\n")
    } else {
        norm
    }
}

pub fn apply_text_patches(
    original: &str,
    edits: &[TextPatch],
    require_unique: bool,
) -> PatchOutcome {
    let eol = detect_eol(original);
    if edits.is_empty() {
        return PatchOutcome {
            ok: false,
            content: original.to_string(),
            applied: 0,
            errors: vec!["No edits provided".into()],
        };
    }

    let mut working = normalize_lf(original);
    let mut errors = Vec::new();
    let mut applied = 0usize;

    for (idx, edit) in edits.iter().enumerate() {
        if edit.target.is_empty() {
            errors.push(format!("edit[{idx}]: missing or empty target"));
            continue;
        }
        let target = normalize_lf(&edit.target);
        let replacement = normalize_lf(&edit.replacement);
        let Some(first_idx) = working.find(&target) else {
            errors.push(format!(
                "edit[{idx}]: target not found in file: \"{}\"",
                slice_chars(&target, 80)
            ));
            continue;
        };
        if require_unique {
            let after = first_idx + target.len();
            if working[after..].contains(&target) {
                errors.push(format!(
                    "edit[{idx}]: target matched multiple times (provide more surrounding context): \"{}\"",
                    slice_chars(&target, 80)
                ));
                continue;
            }
        }
        let mut next = String::with_capacity(working.len() + replacement.len());
        next.push_str(&working[..first_idx]);
        next.push_str(&replacement);
        next.push_str(&working[first_idx + target.len()..]);
        working = next;
        applied += 1;
    }

    if !errors.is_empty() {
        return PatchOutcome {
            ok: false,
            content: original.to_string(),
            applied: 0,
            errors,
        };
    }

    PatchOutcome {
        ok: true,
        content: restore_eol(&working, eol),
        applied,
        errors: Vec::new(),
    }
}

pub fn write_file_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        path.extension().and_then(|e| e.to_str()).unwrap_or("oflo"),
        std::process::id()
    ));
    fs::write(&tmp, content.as_bytes())?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn is_sensitive_write_path(target_path: &str) -> bool {
    static SENSITIVE_RX: OnceLock<Regex> = OnceLock::new();
    let rx = SENSITIVE_RX.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[\\/])(?:\.ssh|\.gnupg|\.aws|\.git[\\/]hooks)(?:[\\/]|$)|^[a-z]:[\\/]windows(?:[\\/]|$)|^/(?:etc|bin|sbin|usr|boot|sys|proc)(?:/|$)").unwrap()
    });
    let abs = if Path::new(target_path).is_absolute() {
        PathBuf::from(target_path)
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(target_path)
    };
    rx.is_match(&abs.to_string_lossy())
}

pub fn assert_safe_git_ref(name: &str, label: &str) -> Result<String, String> {
    let val = name.trim();
    if val.is_empty()
        || val.starts_with('-')
        || val.chars().any(|c| c.is_whitespace() || c == '\0')
    {
        return Err(format!("Invalid git {label}: \"{name}\""));
    }
    Ok(val.to_string())
}

pub fn strip_outer_code_fence(raw: &str) -> String {
    let s = raw.trim();
    static FENCE_RX: OnceLock<Regex> = OnceLock::new();
    let rx = FENCE_RX.get_or_init(|| {
        Regex::new(r"(?s)^```[a-zA-Z0-9_+-]*\r?\n(.*?)\r?\n```\s*$").unwrap()
    });
    if let Some(caps) = rx.captures(s) {
        if let Some(m) = caps.get(1) {
            return m.as_str().to_string();
        }
    }
    s.to_string()
}

pub fn parse_json_object_loose(raw: &str) -> Option<Value> {
    let cleaned = strip_outer_code_fence(raw);
    if let Ok(v) = serde_json::from_str::<Value>(&cleaned) {
        if v.is_object() {
            return Some(v);
        }
    }
    let first = cleaned.find('{')?;
    let last = cleaned.rfind('}')?;
    if last > first {
        if let Ok(v) = serde_json::from_str::<Value>(&cleaned[first..=last]) {
            if v.is_object() {
                return Some(v);
            }
        }
    }
    None
}

pub struct CompactDiffSummary {
    pub added_count: usize,
    pub removed_count: usize,
    pub start_line: usize,
    pub preview: String,
}

pub fn build_compact_diff_summary(before: &str, after: &str, max_lines: usize) -> CompactDiffSummary {
    let old_lines: Vec<&str> = before.split('\n').map(|l| l.trim_end_matches('\r')).collect();
    let new_lines: Vec<&str> = after.split('\n').map(|l| l.trim_end_matches('\r')).collect();
    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }
    let mut old_end = old_lines.len();
    let mut new_end = new_lines.len();
    while old_end > prefix && new_end > prefix && old_lines[old_end - 1] == new_lines[new_end - 1] {
        old_end -= 1;
        new_end -= 1;
    }
    let removed = &old_lines[prefix..old_end];
    let added = &new_lines[prefix..new_end];
    let half = (max_lines / 2).max(1);
    let mut preview = Vec::new();
    for l in removed.iter().take(half) {
        preview.push(format!("- {l}"));
    }
    for l in added.iter().take(half) {
        preview.push(format!("+ {l}"));
    }
    let more = (removed.len() + added.len()).saturating_sub(preview.len());
    if more > 0 {
        preview.push(format!("... ({more} more changed line(s))"));
    }
    CompactDiffSummary {
        added_count: added.len(),
        removed_count: removed.len(),
        start_line: prefix + 1,
        preview: preview.join("\n"),
    }
}

pub fn run_syntax_check(path: &Path) -> (bool, String) {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "json" {
        match fs::read_to_string(path) {
            Ok(raw) => match serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
                Ok(_) => (true, String::new()),
                Err(e) => (false, format!("JSON syntax error: {e}")),
            },
            Err(e) => (false, format!("Read error: {e}")),
        }
    } else if matches!(ext.as_str(), "js" | "mjs" | "cjs") {
        let mut cmd = Command::new("node");
        cmd.arg("--check").arg(path);
        hide_window(&mut cmd);
        match cmd.output() {
            Ok(o) => {
                if o.status.success() {
                    (true, String::new())
                } else {
                    let msg = String::from_utf8_lossy(&o.stderr).trim().to_string();
                    (false, msg)
                }
            }
            Err(_) => (true, String::new()),
        }
    } else if ext == "py" {
        for py in ["python", "python3"] {
            let mut cmd = Command::new(py);
            cmd.args(["-m", "py_compile"]).arg(path);
            hide_window(&mut cmd);
            if let Ok(o) = cmd.output() {
                if o.status.success() {
                    return (true, String::new());
                }
                let msg = String::from_utf8_lossy(&o.stderr).trim().to_string();
                return (false, msg);
            }
        }
        (true, String::new())
    } else {
        (true, String::new())
    }
}

#[cfg(windows)]
pub fn hide_window(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
pub fn hide_window(_cmd: &mut Command) {}

pub fn deterministic_distill(raw: &str, tool_name: &str, max_chars: usize) -> String {
    static ERR_RX: OnceLock<Regex> = OnceLock::new();
    let rx = ERR_RX.get_or_init(|| {
        Regex::new(r"(?i)(?:Traceback \(most recent call last\):|panicked at|error\[E\d+\]:|^FAILED\s+|error\s+TS\d+:|error\s+CS\d+:|Build FAILED|\b[A-Z][A-Za-z0-9_]*(?:Error|Exception)\b|^\s*not ok\s+\d+|\b(?:error|fail(?:ed|ure)?|fatal|panic|assert(?:ion)?|denied|refused|timeout|exit code)\b)").unwrap()
    });
    let lines: Vec<&str> = raw.split('\n').map(|l| l.trim_end_matches('\r')).collect();
    let total = lines.len();
    let limit = max_chars.max(256);

    let mut err_indices = Vec::new();
    for (i, l) in lines.iter().enumerate().rev() {
        if err_indices.len() >= 30 {
            break;
        }
        if rx.is_match(l) {
            err_indices.push(i);
        }
    }
    err_indices.reverse();
    let errs: Vec<&str> = err_indices.iter().map(|&i| lines[i]).collect();

    let mut out = format!("[Deterministic distill of {tool_name} ({total} lines)]");
    if !errs.is_empty() {
        out.push_str(&format!("\n\n--- Errors ({}) ---\n{}", errs.len(), errs.join("\n")));
    }
    if total > 15 {
        let tail = &lines[total.saturating_sub(15)..];
        out.push_str(&format!("\n\n--- Tail ---\n{}", tail.join("\n")));
    }
    let head_n = total.min(12);
    if head_n > 0 {
        out.push_str(&format!("\n\n--- Head ---\n{}", lines[..head_n].join("\n")));
    }
    cap_output_bytes(&out, limit)
}

// ============================================================================
// 0-LLM Graphify Index & File Scoring for `local_analyze(mode="investigate")`
// ============================================================================

pub fn extract_keywords(query: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for part in query
        .to_ascii_lowercase()
        .split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')))
    {
        if part.len() >= 3 && seen.insert(part.to_string()) {
            out.push(part.to_string());
        }
    }
    out
}

#[allow(dead_code)]
pub struct GraphifyLookupResult {
    pub used_graphify: bool,
    pub graph_files: HashSet<PathBuf>,
    pub hints_text: String,
}

pub fn cap_text_to_token_budget(text: &str, max_tokens: usize) -> String {
    if text.trim().is_empty() || max_tokens == 0 {
        return String::new();
    }
    if (estimate_code_tokens(text) as usize) <= max_tokens {
        return text.to_string();
    }
    let mut out = String::new();
    for line in text.lines() {
        let candidate = if out.is_empty() {
            line.to_string()
        } else {
            format!("{out}\n{line}")
        };
        if (estimate_code_tokens(&candidate) as usize) > max_tokens {
            break;
        }
        out = candidate;
    }
    if out.is_empty() {
        let max_chars = max_tokens.saturating_mul(3);
        let mut s = slice_chars(text, max_chars).to_string();
        while !s.is_empty() && (estimate_code_tokens(&s) as usize) > max_tokens {
            let next_len = s.chars().count().saturating_sub(16);
            s = slice_chars(&s, next_len).to_string();
        }
        return s;
    }
    out
}

pub fn find_graphify_root(start: &Path) -> PathBuf {
    let mut cur = if start.is_file() {
        start.parent().unwrap_or(start)
    } else {
        start
    };
    for _ in 0..=5 {
        if cur.join("graphify-out").join("cues.gidx").is_file()
            || cur
                .join("graphify-out")
                .join(".auto_symbol_index.json")
                .is_file()
        {
            return cur.to_path_buf();
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    start.to_path_buf()
}

pub fn to_repo_rel_path(repo_root: &Path, path_str: &str) -> String {
    let p = Path::new(path_str);
    if let Ok(rel) = p.strip_prefix(repo_root) {
        return normalize_rel_path(&rel.to_string_lossy());
    }
    if let (Ok(canon_root), Ok(canon_p)) = (fs::canonicalize(repo_root), fs::canonicalize(p)) {
        if let Ok(rel) = canon_p.strip_prefix(&canon_root) {
            return normalize_rel_path(&rel.to_string_lossy());
        }
    }
    normalize_rel_path(path_str)
}

pub fn query_graphify_index(root_dir: &Path, query: &str, max_hints: usize) -> GraphifyLookupResult {
    let effective_root = find_graphify_root(root_dir);
    let trimmed_q = query.trim();
    if trimmed_q.is_empty() {
        return GraphifyLookupResult {
            used_graphify: false,
            graph_files: HashSet::new(),
            hints_text: String::new(),
        };
    }

    // 1. Primary pure-Rust hot path: GCUE v1 binary index (`graphify-out/cues.gidx`).
    //    Zero Python spawn, zero 48 MB `graph.json` DOM parse, strictly NetTokenGate-checked.
    if let Ok(reader) = GraphCueReader::open(&effective_root) {
        let mut records: Vec<FileCueRecord> = Vec::new();
        let mut seen_paths: HashSet<String> = HashSet::new();
        let limit = max_hints.clamp(1, 12);

        let norm_q = to_repo_rel_path(&effective_root, trimmed_q);
        if let Some(rec) = reader.lookup_file(&norm_q) {
            if seen_paths.insert(rec.rel_path.clone()) {
                records.push(rec);
            }
        }
        for tok in trimmed_q.split_whitespace() {
            if tok.contains('/') || tok.contains('\\') || tok.contains('.') {
                let rel = to_repo_rel_path(
                    &effective_root,
                    tok.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ':' | '(' | ')')),
                );
                if let Some(rec) = reader.lookup_file(&rel) {
                    if seen_paths.insert(rec.rel_path.clone()) {
                        records.push(rec);
                    }
                }
            }
        }

        if records.len() < limit {
            for hit in reader.query_tokens(trimmed_q, limit) {
                if seen_paths.insert(hit.record.rel_path.clone()) {
                    records.push(hit.record);
                    if records.len() >= limit {
                        break;
                    }
                }
            }
        }

        if records.is_empty() {
            return GraphifyLookupResult {
                used_graphify: false,
                graph_files: HashSet::new(),
                hints_text: String::new(),
            };
        }

        let mut graph_files = HashSet::new();
        let mut projected_saved: u32 = 0;
        let mut full_cards = Vec::new();
        let mut compact_cards = Vec::new();
        let mut minimal_cards = Vec::new();

        for rec in &records {
            graph_files.insert(effective_root.join(&rec.rel_path));
            for cue in rec.cues.iter().take(5) {
                if !cue.file.is_empty() {
                    graph_files.insert(effective_root.join(&cue.file));
                }
            }
            let file_toks = rec.raw_tokens.max(120);
            projected_saved = projected_saved.saturating_add((file_toks as f64 * 0.55) as u32);
            full_cards.push(GraphCueReader::format_cue_card(rec, CueTier::EmitFull));
            compact_cards.push(GraphCueReader::format_cue_card(rec, CueTier::EmitCompact));
            minimal_cards.push(GraphCueReader::format_cue_card(rec, CueTier::EmitMinimal));
        }

        let gate = NetTokenGate::default();
        let decision = gate.evaluate_tiers(
            CueSurface::McpInvestigate,
            projected_saved.min(6000),
            &full_cards.join("\n"),
            &compact_cards.join("\n"),
            &minimal_cards.join("\n"),
        );

        let hints_text = if decision.action != CueTier::Suppress && !decision.payload.is_empty() {
            format!(
                "\n\n=== GRAPHIFY CUES (GCUE v1, zero-LLM) ===\n{}\n",
                decision.payload
            )
        } else {
            String::new()
        };

        return GraphifyLookupResult {
            used_graphify: true,
            graph_files,
            hints_text,
        };
    }

    // 2. Fallback ONLY when `cues.gidx` does not exist yet: `.auto_symbol_index.json` only.
    //    NEVER loads the multi-megabyte `graph.json` DOM!
    let keywords = extract_keywords(trimmed_q);
    if keywords.is_empty() {
        return GraphifyLookupResult {
            used_graphify: false,
            graph_files: HashSet::new(),
            hints_text: String::new(),
        };
    }

    let mut hints: Vec<(i32, String, String, u64, String)> = Vec::new();
    let mut graph_files = HashSet::new();
    let mut seen = HashSet::new();

    let sym_idx_path = effective_root
        .join("graphify-out")
        .join(".auto_symbol_index.json");
    if let Ok(raw) = fs::read_to_string(&sym_idx_path) {
        if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
            if let Some(files_obj) = v.get("files").and_then(Value::as_object) {
                for (rel_file, syms) in files_obj {
                    let Some(sym_map) = syms.as_object() else {
                        continue;
                    };
                    let file_lower = rel_file.to_ascii_lowercase();
                    for (node_id, sym) in sym_map {
                        let label = sym
                            .get("label")
                            .and_then(Value::as_str)
                            .unwrap_or(node_id);
                        let kind = sym.get("kind").and_then(Value::as_str).unwrap_or("symbol");
                        if matches!(
                            kind.to_ascii_lowercase().as_str(),
                            "document" | "rationale" | "concept"
                        ) {
                            continue;
                        }
                        let label_lower = label.to_ascii_lowercase();
                        let line = sym.get("line").and_then(Value::as_u64).unwrap_or(0);
                        let mut score = 0i32;
                        for kw in &keywords {
                            if label_lower == *kw {
                                score += 12;
                            } else if label_lower.contains(kw.as_str()) {
                                score += 6;
                            } else if file_lower.contains(kw.as_str()) {
                                score += 3;
                            }
                        }
                        if score > 0 {
                            let key = format!("{label}:{rel_file}:{line}");
                            if seen.insert(key) {
                                graph_files.insert(effective_root.join(rel_file));
                                hints.push((
                                    score,
                                    label.to_string(),
                                    rel_file.clone(),
                                    line,
                                    kind.to_string(),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    hints.sort_by_key(|b| std::cmp::Reverse(b.0));
    hints.truncate(max_hints);

    let used_graphify = !hints.is_empty();
    let mut hints_text = String::new();
    if !hints.is_empty() {
        hints_text.push_str("\n\n=== GRAPHIFY HINTS (zero-LLM) ===\n");
        for (_, label, file, line, kind) in &hints {
            let loc = if *line > 0 {
                format!(":L{line}")
            } else {
                String::new()
            };
            hints_text.push_str(&format!("- {label} ({kind}) in {file}{loc}\n"));
        }
    }

    GraphifyLookupResult {
        used_graphify,
        graph_files,
        hints_text,
    }
}

/// Builds a strictly KV-bounded Graphify cue block (`<= max_tokens`) from `cues.gidx`
/// for injection into local model prompts (`investigate`, `edit_file`, `write_file`, `code_review`, `agent_worker`).
pub fn build_kv_bounded_cue_hints(
    root_dir: &Path,
    files: &[String],
    query: &str,
    max_tokens: usize,
) -> String {
    if max_tokens < 24 {
        return String::new();
    }
    let effective_root = find_graphify_root(root_dir);
    let Ok(reader) = GraphCueReader::open(&effective_root) else {
        return String::new();
    };

    let mut records: Vec<FileCueRecord> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for f in files.iter().take(8) {
        let rel = to_repo_rel_path(&effective_root, f);
        if let Some(rec) = reader.lookup_file(&rel) {
            if seen.insert(rec.rel_path.clone()) {
                records.push(rec);
            }
        }
    }
    if !query.trim().is_empty() && records.len() < 6 {
        for hit in reader.query_tokens(query, 6) {
            if seen.insert(hit.record.rel_path.clone()) {
                records.push(hit.record);
                if records.len() >= 6 {
                    break;
                }
            }
        }
    }
    if records.is_empty() {
        return String::new();
    }

    let header = "=== GRAPHIFY ASSOCIATIVE CUES (zero-LLM, KV-bounded) ===";
    let mut body = String::from(header);
    let mut added = 0usize;

    for rec in &records {
        let compact = GraphCueReader::format_cue_card(rec, CueTier::EmitCompact);
        let candidate = format!("{body}\n{compact}");
        if (estimate_code_tokens(&candidate) as usize) <= max_tokens {
            body = candidate;
            added += 1;
            continue;
        }
        let minimal = GraphCueReader::format_cue_card(rec, CueTier::EmitMinimal);
        let candidate_min = format!("{body}\n{minimal}");
        if (estimate_code_tokens(&candidate_min) as usize) <= max_tokens {
            body = candidate_min;
            added += 1;
        } else {
            break;
        }
    }

    if added == 0 {
        return String::new();
    }
    cap_text_to_token_budget(&body, max_tokens)
}

fn find_project_guide_path(repo_root: &Path) -> Option<PathBuf> {
    let mut cur = if repo_root.is_file() {
        repo_root.parent().unwrap_or(repo_root)
    } else {
        repo_root
    };
    for _ in 0..=4 {
        let cand = cur.join("docs").join("PROJECT_GUIDE.md");
        if cand.is_file() {
            return Some(cand);
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    None
}

/// Pure 0-LLM helper reading exact `## <topic>` sections (or topic index for `""` / `"index"`
/// and full guide for `"all"`) from `docs/PROJECT_GUIDE.md` in `<1 ms`.
pub fn read_project_guide_topic(repo_root: &Path, topic: &str) -> String {
    let Some(guide_path) = find_project_guide_path(repo_root) else {
        return format!(
            "PROJECT_GUIDE.md not found under {}/docs/PROJECT_GUIDE.md",
            repo_root.display()
        );
    };
    let Ok(raw) = fs::read_to_string(&guide_path) else {
        return format!("Failed to read {}", guide_path.display());
    };
    let normalized = normalize_lf(raw.trim_start_matches('\u{feff}'));

    let mut title = String::from("# Project Guide");
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut current_name: Option<String> = None;
    let mut current_lines: Vec<String> = Vec::new();

    for line in normalized.lines() {
        if let Some(rest) = line.strip_prefix("# ") {
            if current_name.is_none() {
                title = format!("# {}", rest.trim());
            }
            continue;
        }
        if let Some(heading) = line.strip_prefix("## ") {
            if let Some(prev) = current_name.take() {
                sections.push((prev, current_lines.join("\n").trim().to_string()));
                current_lines.clear();
            }
            current_name = Some(heading.trim().to_string());
        } else if current_name.is_some() {
            current_lines.push(line.to_string());
        }
    }
    if let Some(prev) = current_name.take() {
        sections.push((prev, current_lines.join("\n").trim().to_string()));
    }

    let req = topic.trim().to_ascii_lowercase();
    if req.is_empty() || req == "index" || req == "topics" || req == "list" {
        let mut out = format!(
            "{title}\nSource: {}\nAvailable topics:\n",
            guide_path.display()
        );
        for (name, body) in &sections {
            let preview = body
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && !l.starts_with("```"))
                .unwrap_or("(details)");
            out.push_str(&format!("- `{name}`: {}\n", slice_chars(preview, 120)));
        }
        out.push_str(
            "\nCall local_analyze(mode=\"project_guide\", topic=\"<topic>\") or topic=\"all\".",
        );
        return out;
    }

    if req == "all" {
        return format!("Source: {}\n\n{}", guide_path.display(), normalized.trim());
    }

    if let Some((name, body)) = sections
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(&req))
        .or_else(|| {
            sections
                .iter()
                .find(|(n, _)| n.to_ascii_lowercase().starts_with(&req))
        })
    {
        return format!("## {name}\n\n{body}");
    }

    let valid: Vec<&str> = sections.iter().map(|(n, _)| n.as_str()).collect();
    format!(
        "Unknown project_guide topic '{}'. Valid topics: {}, all.",
        topic.trim(),
        valid.join(", ")
    )
}

pub fn select_files_for_investigation(
    root_dir: &Path,
    query: &str,
    max_files: usize,
) -> (Vec<String>, GraphifyLookupResult) {
    let keywords = extract_keywords(query);
    let graph = query_graphify_index(root_dir, query, 20);
    let mut scores: HashMap<PathBuf, i32> = HashMap::new();

    for entry in WalkDir::new(root_dir)
        .max_depth(10)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            if e.file_type().is_dir() {
                return !is_skip_dir(&e.file_name().to_string_lossy());
            }
            true
        })
        .filter_map(Result::ok)
        .take(500)
    {
        if !entry.file_type().is_file() || !is_source_ext(entry.path()) {
            continue;
        }
        let path = entry.into_path();
        let rel = path
            .strip_prefix(root_dir)
            .map(|p| p.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut sc = 0i32;
        for kw in &keywords {
            if name.contains(kw.as_str()) {
                sc += 10;
            }
            if rel.contains(kw.as_str()) {
                sc += 5;
            }
        }
        if let Ok(meta) = fs::metadata(&path) {
            if meta.len() <= 512 * 1024 {
                if let Ok(text) = fs::read_to_string(&path) {
                    let lower = text.to_ascii_lowercase();
                    let mut hits = 0i32;
                    for kw in &keywords {
                        hits += lower.matches(kw.as_str()).count().min(20) as i32;
                        if hits >= 50 {
                            break;
                        }
                    }
                    sc += hits;
                }
            }
        }
        if graph.graph_files.contains(&path) {
            sc += 20;
        }
        if sc > 0 {
            scores.insert(path, sc);
        }
    }

    for gf in &graph.graph_files {
        if gf.is_file() {
            scores.entry(gf.clone()).or_insert(25);
        }
    }

    let mut ranked: Vec<(PathBuf, i32)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let selected: Vec<String> = ranked
        .into_iter()
        .take(max_files.max(1))
        .map(|(p, _)| p.to_string_lossy().into_owned())
        .collect();
    (selected, graph)
}

pub fn extract_str_arg(args: &Map<String, Value>, keys: &[&str]) -> String {
    for k in keys {
        if let Some(s) = args.get(*k).and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    String::new()
}
