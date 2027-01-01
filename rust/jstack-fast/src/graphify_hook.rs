use crate::dialect::{arg_val, find_jstack_root, read_stdin_all};
use crate::runtime::{now_unix_ms, user_home};
use oflo_core::{
    evaluate_warm_pre_grep, evaluate_warm_pre_read, evaluate_warm_session_seed,
    evaluate_warm_turn_delta, with_file_lock, write_atomic_file, CueTier, GraphCueReader,
    SessionRoiLedger,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_NET_TOKEN_MARGIN: u32 = 16;
const WARM_NARROW_READ_CAP: i64 = 120;
const TURN_STATE_TTL_SECS: f64 = 30.0 * 60.0;
static PENDING_DROP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Python-compatible `SessionCursor` persisted at
/// `<auto_home_dir>/sessions/<host>/<project_id>/<conv_hash_16>.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionCursor {
    #[serde(default = "default_cursor_schema_version")]
    pub schema_version: u32,
    pub host: String,
    pub conversation_id: String,
    pub project_id: String,
    pub repo_root: String,
    #[serde(default)]
    pub epoch_id: String,
    #[serde(default)]
    pub seed_injected: bool,
    #[serde(default)]
    pub last_seen_revision: u64,
    #[serde(default)]
    pub last_structural_hash: String,
    #[serde(default)]
    pub turn_full_code_reads: u32,
    #[serde(default)]
    pub turn_graph_queried: bool,
    #[serde(default)]
    pub last_denied_key: String,
    #[serde(default)]
    pub updated_at: f64,
}

fn default_cursor_schema_version() -> u32 {
    1
}

fn now_unix_secs_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn sha256_hex_16(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn auto_home_dir() -> PathBuf {
    for key in ["GRAPHIFY_AUTO_HOME", "GRAPHIFY_AUTO_STATE_DIR"] {
        if let Ok(v) = env::var(key) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
    }
    user_home().join(".graphify")
}

/// Zero-syscall lexical POSIX path normalization (avoids costly Win32 `fs::canonicalize`
/// `CreateFileW` handles on every ancestor walk in the `<2 ms` warm hook hot path).
fn normalize_path_posix(p: &Path) -> String {
    let mut s = p.to_string_lossy().replace('\\', "/");
    if let Some(stripped) = s.strip_prefix("//?/") {
        s = stripped.to_string();
    }
    // Collapse redundant "." and ".." segments lexically without hitting disk
    let mut prefix = String::new();
    let rest = if s.len() >= 2 && s.as_bytes()[1] == b':' {
        prefix.push_str(&s[..2]);
        &s[2..]
    } else if let Some(stripped) = s.strip_prefix('/') {
        prefix.push('/');
        stripped
    } else {
        s.as_str()
    };
    let mut parts: Vec<&str> = Vec::new();
    for seg in rest.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    if prefix.is_empty() {
        parts.join("/")
    } else if prefix == "/" {
        format!("/{}", parts.join("/"))
    } else {
        format!("{prefix}/{}", parts.join("/"))
    }
}

fn normalize_for_compare(p: &Path) -> String {
    let norm = normalize_path_posix(p);
    let trimmed = norm.trim_end_matches('/');
    if cfg!(windows) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

pub fn project_id_for(repo_root: &Path) -> String {
    sha256_hex_16(&normalize_for_compare(repo_root))
}

pub fn graphify_out_dir(repo_root: &Path) -> PathBuf {
    if let Ok(out_name) = env::var("GRAPHIFY_OUT") {
        let trimmed = out_name.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            return if p.is_absolute() {
                p
            } else {
                repo_root.join(p)
            };
        }
    }
    repo_root.join("graphify-out")
}

pub fn cursor_file_path_in(
    auto_home: &Path,
    host: &str,
    project_id: &str,
    conversation_id: &str,
) -> PathBuf {
    let conv = conversation_id.trim();
    let effective = if conv.is_empty() { "default" } else { conv };
    let conv_hash = sha256_hex_16(effective);
    auto_home
        .join("sessions")
        .join(host)
        .join(project_id)
        .join(format!("{conv_hash}.json"))
}

pub fn load_session_cursor_in(
    auto_home: &Path,
    host: &str,
    project_id: &str,
    conversation_id: &str,
    repo_root: &str,
) -> SessionCursor {
    let path = cursor_file_path_in(auto_home, host, project_id, conversation_id);
    if let Ok(raw) = fs::read_to_string(&path) {
        if let Ok(mut c) = serde_json::from_str::<SessionCursor>(raw.trim_start_matches('\u{feff}'))
        {
            if c.schema_version == 0 {
                c.schema_version = 1;
            }
            let now = now_unix_secs_f64();
            if c.updated_at <= 0.0 || (now - c.updated_at) > TURN_STATE_TTL_SECS {
                c.turn_graph_queried = false;
                c.last_denied_key.clear();
                c.turn_full_code_reads = 0;
            }
            return c;
        }
    }
    SessionCursor {
        schema_version: 1,
        host: host.to_string(),
        conversation_id: if conversation_id.trim().is_empty() {
            "default".to_string()
        } else {
            conversation_id.trim().to_string()
        },
        project_id: project_id.to_string(),
        repo_root: repo_root.to_string(),
        epoch_id: String::new(),
        seed_injected: false,
        last_seen_revision: 0,
        last_structural_hash: String::new(),
        turn_full_code_reads: 0,
        turn_graph_queried: false,
        last_denied_key: String::new(),
        updated_at: now_unix_secs_f64(),
    }
}

pub fn save_session_cursor_in(auto_home: &Path, cursor: &SessionCursor) {
    let mut copy = cursor.clone();
    copy.updated_at = now_unix_secs_f64();
    let path = cursor_file_path_in(
        auto_home,
        &copy.host,
        &copy.project_id,
        &copy.conversation_id,
    );
    if let Ok(text) = serde_json::to_string(&copy) {
        let _ = write_atomic_file(&path, &text);
    }
}

fn cursor_lock_path_in(
    auto_home: &Path,
    host: &str,
    project_id: &str,
    conversation_id: &str,
) -> PathBuf {
    let mut path = cursor_file_path_in(auto_home, host, project_id, conversation_id);
    path.set_extension("json.lock");
    path
}

fn with_session_cursor_lock<T>(
    auto_home: &Path,
    host: &str,
    project_id: &str,
    conversation_id: &str,
    f: impl FnOnce() -> T,
) -> T {
    let lock_path = cursor_lock_path_in(auto_home, host, project_id, conversation_id);
    with_file_lock(&lock_path, f)
}

fn resolve_python() -> String {
    let repo = find_jstack_root();
    if let Some((path, _)) = oflo_core::python_env::resolve_graphify_python(&repo, None) {
        return path.to_string_lossy().into_owned();
    }
    String::new()
}

/// Synced 1:1 with all 105 CODE_EXTENSIONS in graphify/graphify/auto/guardrails.py.
pub fn is_code_ext(path: &str) -> bool {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "f" | "f03"
            | "f08"
            | "f90"
            | "f95"
            | "asd"
            | "astro"
            | "bash"
            | "c"
            | "cbl"
            | "cc"
            | "cjs"
            | "cl"
            | "cls"
            | "cob"
            | "cobol"
            | "cpp"
            | "cpy"
            | "cs"
            | "cshtml"
            | "csproj"
            | "css"
            | "cts"
            | "cu"
            | "cuh"
            | "cxx"
            | "dart"
            | "dfm"
            | "dm"
            | "dme"
            | "dmf"
            | "dmi"
            | "dmm"
            | "dpk"
            | "dpr"
            | "ejs"
            | "erl"
            | "escript"
            | "ets"
            | "ex"
            | "exs"
            | "fsproj"
            | "go"
            | "gradle"
            | "groovy"
            | "h"
            | "hcl"
            | "hpp"
            | "hrl"
            | "inc"
            | "java"
            | "jl"
            | "js"
            | "json"
            | "jsx"
            | "kt"
            | "kts"
            | "lfm"
            | "liquid"
            | "lisp"
            | "lpk"
            | "lpr"
            | "lsp"
            | "lua"
            | "luau"
            | "m"
            | "metal"
            | "mjs"
            | "ml"
            | "mli"
            | "mm"
            | "mts"
            | "pas"
            | "php"
            | "pp"
            | "ps1"
            | "psd1"
            | "psm1"
            | "py"
            | "r"
            | "rake"
            | "razor"
            | "rb"
            | "resource"
            | "robot"
            | "rs"
            | "scala"
            | "sh"
            | "sln"
            | "slnx"
            | "sol"
            | "sql"
            | "sv"
            | "svelte"
            | "svh"
            | "swift"
            | "tf"
            | "tfvars"
            | "toc"
            | "trigger"
            | "ts"
            | "tsx"
            | "v"
            | "vb"
            | "vbproj"
            | "vh"
            | "vue"
            | "xaml"
            | "yaml"
            | "yml"
            | "zig"
    )
}

fn is_definitely_non_code_ext(path: &str) -> bool {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "md" | "mdx"
            | "mdc"
            | "txt"
            | "rst"
            | "adoc"
            | "log"
            | "lock"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "ico"
            | "bmp"
            | "svg"
            | "pdf"
            | "mp4"
            | "mov"
            | "avi"
            | "mp3"
            | "wav"
            | "ogg"
            | "zip"
            | "gz"
            | "tar"
            | "7z"
            | "exe"
            | "dll"
            | "pdb"
            | "so"
            | "dylib"
            | "woff"
            | "woff2"
            | "ttf"
            | "eot"
            | "map"
            | "pyc"
            | "pyo"
            | "class"
            | "o"
            | "obj"
            | "lib"
            | "a"
    )
}

fn is_truthy_error_value(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::String(s) => !s.trim().is_empty(),
        Value::Object(m) => !m.is_empty(),
        Value::Array(a) => !a.is_empty(),
        _ => false,
    }
}

/// Checks Antigravity `"error"` string alongside `toolError` / `is_error` / `isError`.
#[allow(dead_code)]
pub fn has_tool_error(parsed: &Value) -> bool {
    parsed
        .get("toolError")
        .map(is_truthy_error_value)
        .unwrap_or(false)
        || parsed
            .get("error")
            .map(is_truthy_error_value)
            .unwrap_or(false)
        || parsed
            .get("is_error")
            .map(is_truthy_error_value)
            .unwrap_or(false)
        || parsed
            .get("isError")
            .map(is_truthy_error_value)
            .unwrap_or(false)
}

pub fn fail_open_json(host: &str, event: &str) -> &'static str {
    let is_pre_tool = matches!(event, "pretooluse" | "pre_tool");
    match host {
        "antigravity" => {
            if is_pre_tool {
                r#"{"decision":"allow"}"#
            } else {
                "{}"
            }
        }
        "cursor" => {
            if is_pre_tool {
                r#"{"permission":"allow"}"#
            } else {
                r#"{"continue":true}"#
            }
        }
        _ => "{}",
    }
}

/// Typed hook stdin envelope so serde skips unknown multi-MB `tool_output`/`tool_response`
/// fields in-stream without building a full JSON DOM.
#[derive(Debug, Default, Deserialize)]
struct HookToolCall {
    #[serde(default)]
    name: Option<String>,
    #[serde(default, rename = "toolName")]
    tool_name: Option<String>,
    #[serde(default)]
    args: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
struct HookEnvelope {
    #[serde(default, rename = "invocationNum")]
    invocation_num: Option<i64>,
    #[serde(default, rename = "toolError")]
    tool_error: Option<Value>,
    #[serde(default)]
    error: Option<Value>,
    #[serde(default)]
    is_error: Option<Value>,
    #[serde(default, rename = "isError")]
    is_error_camel: Option<Value>,
    #[serde(default, rename = "conversationId")]
    conversation_id_camel: Option<String>,
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default, rename = "sessionId")]
    session_id_camel: Option<String>,
    #[serde(default)]
    chat_id: Option<String>,
    #[serde(default, rename = "chatId")]
    chat_id_camel: Option<String>,
    #[serde(default, rename = "toolCall")]
    tool_call: Option<HookToolCall>,
    #[serde(default)]
    tool_name: Option<String>,
    #[serde(default, rename = "toolName")]
    tool_name_camel: Option<String>,
    #[serde(default)]
    tool_input: Option<Value>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    workspace_roots: Option<Vec<Value>>,
    #[serde(default, rename = "workspaceRoots")]
    workspace_roots_camel: Option<Vec<Value>>,
    #[serde(default, rename = "workspacePaths")]
    workspace_paths: Option<Vec<Value>>,
    #[serde(default)]
    workspace_root: Option<String>,
    #[serde(default, rename = "workspaceRoot")]
    workspace_root_camel: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    directory: Option<String>,
    #[serde(default, rename = "projectRoot")]
    project_root_camel: Option<String>,
    #[serde(default)]
    project_root: Option<String>,
    #[serde(default)]
    file_path: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    target_file: Option<String>,
}

impl HookEnvelope {
    fn has_tool_error(&self) -> bool {
        self.tool_error
            .as_ref()
            .map(is_truthy_error_value)
            .unwrap_or(false)
            || self
                .error
                .as_ref()
                .map(is_truthy_error_value)
                .unwrap_or(false)
            || self
                .is_error
                .as_ref()
                .map(is_truthy_error_value)
                .unwrap_or(false)
            || self
                .is_error_camel
                .as_ref()
                .map(is_truthy_error_value)
                .unwrap_or(false)
    }

    fn conversation_id(&self) -> String {
        for s in [
            self.conversation_id_camel.as_deref(),
            self.conversation_id.as_deref(),
            self.session_id.as_deref(),
            self.session_id_camel.as_deref(),
            self.chat_id.as_deref(),
            self.chat_id_camel.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            let t = s.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
        "default".to_string()
    }

    fn tool_name_and_args(&self) -> (&str, Option<&serde_json::Map<String, Value>>) {
        let tool_name = self
            .tool_call
            .as_ref()
            .and_then(|tc| {
                tc.name
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or_else(|| tc.tool_name.as_deref().filter(|s| !s.is_empty()))
            })
            .or_else(|| self.tool_name.as_deref().filter(|s| !s.is_empty()))
            .or_else(|| self.tool_name_camel.as_deref().filter(|s| !s.is_empty()))
            .unwrap_or("");
        let args = self
            .tool_call
            .as_ref()
            .and_then(|tc| tc.args.as_ref())
            .and_then(Value::as_object)
            .or_else(|| self.tool_input.as_ref().and_then(Value::as_object))
            .or_else(|| self.input.as_ref().and_then(Value::as_object));
        (tool_name, args)
    }

    fn workspace_hint(&self) -> Option<String> {
        for arr in [
            self.workspace_roots.as_deref(),
            self.workspace_roots_camel.as_deref(),
            self.workspace_paths.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            for item in arr {
                if let Some(s) = item.as_str() {
                    let t = s.trim();
                    if !t.is_empty() {
                        return Some(t.to_string());
                    }
                }
            }
        }
        for s in [
            self.workspace_root.as_deref(),
            self.workspace_root_camel.as_deref(),
            self.cwd.as_deref(),
            self.directory.as_deref(),
            self.project_root_camel.as_deref(),
            self.project_root.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            let t = s.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
        None
    }

    fn target_paths(&self, base_dir: Option<&Path>) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut push_raw = |raw: &str| {
            let t = raw.trim();
            if t.is_empty() {
                return;
            }
            let p = PathBuf::from(t);
            let full = if p.is_absolute() {
                p
            } else if let Some(b) = base_dir {
                b.join(p)
            } else {
                p
            };
            if !out.iter().any(|x| x == &full) {
                out.push(full);
            }
        };

        let (_, args_opt) = self.tool_name_and_args();
        if let Some(obj) = args_opt {
            for k in [
                "Path",
                "TargetFile",
                "AbsolutePath",
                "SearchPath",
                "path",
                "file_path",
                "target_file",
                "notebook_path",
                "dir",
            ] {
                if let Some(s) = obj.get(k).and_then(Value::as_str) {
                    push_raw(s);
                }
            }
            if let Some(arr) = obj.get("files").and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        push_raw(s);
                    }
                }
            }
        }
        for s in [
            self.file_path.as_deref(),
            self.path.as_deref(),
            self.target_file.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            push_raw(s);
        }
        out
    }

    fn resolve_warm_repo_root(&self) -> Option<PathBuf> {
        let ws = self.workspace_hint().map(PathBuf::from);
        let target_paths = self.target_paths(ws.as_deref());
        // Prefer the repo containing the actual target path (supports cross-repo / no-workspace sessions)
        for tp in &target_paths {
            if let Some(root) = find_repo_root_from_path(tp) {
                return Some(root);
            }
        }
        if let Some(ref w) = ws {
            if let Some(root) = find_repo_root_from_path(w) {
                return Some(root);
            }
        }
        if let Ok(cwd) = env::current_dir() {
            if let Some(root) = find_repo_root_from_path(&cwd) {
                return Some(root);
            }
        }
        None
    }
}

fn find_repo_root_from_path(anchor: &Path) -> Option<PathBuf> {
    let start = if anchor.is_file() {
        anchor.parent()?
    } else if anchor.is_dir() {
        anchor
    } else {
        anchor.parent()?
    };
    let home_cmp = normalize_for_compare(&user_home());
    let scratch_cmp = format!("{home_cmp}/.gemini/antigravity/scratch");

    let mut cur = start;
    for _ in 0..16 {
        let cmp = normalize_for_compare(cur);
        if cmp == home_cmp
            || cmp == scratch_cmp
            || cmp == "/"
            || (cmp.len() <= 3 && cmp.ends_with(':'))
        {
            break;
        }
        if cur.join("graphify-out").join("cues.gidx").is_file() || cur.join(".git").exists() {
            return Some(cur.to_path_buf());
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

fn to_repo_rel_posix(path: &Path, repo_root: &Path) -> Option<String> {
    let abs_p = normalize_path_posix(path);
    let abs_root = normalize_path_posix(repo_root);
    let root_trim = abs_root.trim_end_matches('/');
    let rel = if cfg!(windows) {
        let p_low = abs_p.to_ascii_lowercase();
        let r_low = root_trim.to_ascii_lowercase();
        let prefix = format!("{r_low}/");
        if p_low.starts_with(&prefix) {
            &abs_p[prefix.len()..]
        } else {
            return None;
        }
    } else {
        let prefix = format!("{root_trim}/");
        abs_p.strip_prefix(&prefix)?
    };
    let clean = rel.trim_start_matches('/');
    if clean.is_empty() || clean.starts_with("../") || clean == ".." {
        return None;
    }
    Some(clean.to_string())
}

fn is_narrow_read_args(args: &serde_json::Map<String, Value>) -> bool {
    let num_at = |keys: &[&str]| -> i64 {
        for k in keys {
            if let Some(v) = args.get(*k) {
                if let Some(n) = v.as_i64() {
                    return n;
                }
                if let Some(f) = v.as_f64() {
                    return f as i64;
                }
            }
        }
        0
    };
    let start_line = num_at(&["StartLine", "offset", "start_line_one_indexed"]);
    let end_line = num_at(&["EndLine", "end_line_one_indexed"]);
    let limit = num_at(&["limit"]);
    (start_line > 0
        && end_line >= start_line
        && (end_line - start_line + 1) <= WARM_NARROW_READ_CAP)
        || (limit > 0 && limit <= WARM_NARROW_READ_CAP)
}

fn is_read_tool_name(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "read_file" | "view_file" | "read" | "open_file" | "get_file_content"
    )
}

fn is_grep_tool_name(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "grep_search" | "grep" | "ripgrep" | "search_files" | "code_search"
    )
}

fn is_edit_tool_name(name: &str, args: &[String]) -> bool {
    args.iter().any(|a| a == "--mode=edit" || a == "edit")
        || matches!(
            name.trim().to_ascii_lowercase().as_str(),
            "write_file"
                | "edit_file"
                | "replace_file_content"
                | "multi_replace_file_content"
                | "write_to_file"
                | "write"
                | "strreplace"
                | "edit"
                | "multiedit"
                | "editnotebook"
                | "notebookedit"
                | "apply_patch"
        )
}

fn encode_inject_output(host: &str, event_kind: &str, text: &str) -> String {
    if text.trim().is_empty() {
        return match (host, event_kind) {
            ("cursor", "turn_start") => r#"{"continue":true}"#.to_string(),
            _ => "{}".to_string(),
        };
    }
    match host {
        "antigravity" => json!({
            "injectSteps": [
                { "systemMessage": { "systemMessage": text } }
            ]
        })
        .to_string(),
        "cursor" => {
            if event_kind == "session_start" {
                json!({ "additional_context": text }).to_string()
            } else {
                json!({ "continue": true, "additional_context": text }).to_string()
            }
        }
        "claude" | "codex" => {
            let ev_name = if event_kind == "session_start" {
                "SessionStart"
            } else {
                "UserPromptSubmit"
            };
            json!({
                "hookSpecificOutput": {
                    "hookEventName": ev_name,
                    "additionalContext": text
                }
            })
            .to_string()
        }
        _ => "{}".to_string(),
    }
}

fn encode_guard_deny_output(host: &str, reason: &str) -> String {
    match host {
        "antigravity" => json!({ "decision": "deny", "reason": reason }).to_string(),
        "cursor" => json!({
            "permission": "deny",
            "agent_message": reason,
            "user_message": reason
        })
        .to_string(),
        "claude" | "codex" => json!({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason
            }
        })
        .to_string(),
        _ => "{}".to_string(),
    }
}

fn read_auto_state_meta(out_dir: &Path) -> (u64, String, String, Value) {
    let path = out_dir.join("auto_state.json");
    let v = fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_else(|| json!({}));
    let rev = v.get("revision").and_then(Value::as_u64).unwrap_or(0);
    let epoch = v
        .get("epoch_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let shash = v
        .get("structural_hash")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    (rev, epoch, shash, v)
}

fn collect_changed_paths_since(auto_state: &Value, last_seen_rev: u64) -> Vec<String> {
    let mut out = Vec::new();
    let Some(revs) = auto_state.get("revisions").and_then(Value::as_array) else {
        return out;
    };
    for entry in revs {
        let rev = entry
            .get("revision")
            .or_else(|| entry.get("rev"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if rev <= last_seen_rev {
            continue;
        }
        for key in [
            "changed_files",
            "modified_files",
            "added_files",
            "files",
            "paths",
        ] {
            if let Some(arr) = entry.get(key).and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        let t = s.trim().replace('\\', "/");
                        if !t.is_empty() && !out.iter().any(|x| x == &t) {
                            out.push(t);
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn enqueue_pending_drop_rust(
    out_dir: &Path,
    rel_paths: &[String],
    reason: &str,
    origin_conv: &str,
) -> Option<PathBuf> {
    let pdir = out_dir.join(".auto_pending");
    let _ = fs::create_dir_all(&pdir);
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = PENDING_DROP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = format!("{ns}_{}_{}.json", std::process::id(), seq);
    let drop_path = pdir.join(fname);
    let payload = json!({
        "paths": rel_paths,
        "reason": reason,
        "origin_conv": origin_conv,
        "ts": now_unix_secs_f64(),
    });
    let text = serde_json::to_string(&payload).ok()?;
    write_atomic_file(&drop_path, &text).ok()?;
    Some(drop_path)
}

fn quarantine_corrupt_file(path: &Path) {
    if !path.is_file() {
        return;
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("bin");
    let quarantine = path.with_extension(format!("{ext}.corrupt"));
    let _ = fs::remove_file(&quarantine);
    if fs::rename(path, &quarantine).is_err() {
        let _ = fs::remove_file(path);
    }
}

fn open_gidx_or_self_heal(
    out_dir: &Path,
    gidx_path: &Path,
    repo_root: &Path,
    allow_worker_spawn: bool,
) -> Option<GraphCueReader> {
    let sidecar_path = out_dir.join("cues-sidecar.json");
    let sidecar_opt = sidecar_path.is_file().then_some(sidecar_path.as_path());
    match GraphCueReader::open_gidx(gidx_path, sidecar_opt) {
        Ok(reader) => Some(reader),
        Err(_) => {
            quarantine_corrupt_file(gidx_path);
            if sidecar_path.is_file() {
                let sidecar_corrupt = fs::read_to_string(&sidecar_path)
                    .ok()
                    .and_then(|raw| {
                        serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')).ok()
                    })
                    .is_none();
                if sidecar_corrupt {
                    quarantine_corrupt_file(&sidecar_path);
                }
            }
            if allow_worker_spawn {
                spawn_detached_graphify_worker(repo_root, "corrupt_gidx");
            }
            None
        }
    }
}

fn spawn_detached_graphify_worker(repo_root: &Path, reason: &str) {
    if env::var("GRAPHIFY_DISABLE_WORKER_SPAWN")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        return;
    }
    let out_dir = graphify_out_dir(repo_root);
    let _ = fs::create_dir_all(&out_dir);
    let spawn_lock = out_dir.join(".worker_spawn.lock");
    let should_spawn = with_file_lock(&spawn_lock, || {
        // Avoid redundant worker spawns if a rebuild lock or spawn stamp was touched within the last 2s
        for stamp_name in [".rebuild.lock", ".worker_spawn.stamp"] {
            let stamp_path = out_dir.join(stamp_name);
            if let Ok(meta) = fs::metadata(&stamp_path) {
                if let Ok(modified) = meta.modified() {
                    if let Ok(elapsed) = SystemTime::now().duration_since(modified) {
                        if elapsed.as_secs() < 2 {
                            return false;
                        }
                    }
                }
            }
        }
        fs::write(out_dir.join(".worker_spawn.stamp"), reason).is_ok()
    });
    if !should_spawn {
        return;
    }

    let py = resolve_python();
    let jstack_root = find_jstack_root();
    let graphify_pkg_root = jstack_root.join("graphify");
    let mut cmd = Command::new(&py);
    cmd.args([
        "-m",
        "graphify.auto.worker",
        "--root",
        &repo_root.to_string_lossy(),
        "--reason",
        reason,
    ]);
    let existing_pp = env::var("PYTHONPATH").unwrap_or_default();
    let sep = if cfg!(windows) { ";" } else { ":" };
    let new_pp = if existing_pp.is_empty() {
        graphify_pkg_root.to_string_lossy().into_owned()
    } else {
        format!("{}{sep}{existing_pp}", graphify_pkg_root.to_string_lossy())
    };
    cmd.env("PYTHONPATH", new_pp);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
    }

    let _ = cmd.spawn();
}

/// Pure-Rust warm Auto-Graphify hook evaluator (`<2 ms` in-process, zero Python spawn on warm repos).
/// Returns `Some(json_output)` when handled in pure Rust, or `None` ONLY when `graphify-out/cues.gidx`
/// is missing (cold repo) so `dispatch_graphify_hook` falls back to `python -S hook_fastpath.py`.
pub fn evaluate_warm_graphify_event(
    host: &str,
    event: &str,
    raw_stdin: &str,
    args: &[String],
) -> Option<String> {
    let home = auto_home_dir();
    evaluate_warm_graphify_event_with_home(host, event, raw_stdin, args, &home, true)
}

pub fn evaluate_warm_graphify_event_with_home(
    host: &str,
    event: &str,
    raw_stdin: &str,
    args: &[String],
    auto_home: &Path,
    allow_worker_spawn: bool,
) -> Option<String> {
    if args
        .first()
        .map(|s| s.eq_ignore_ascii_case("delta") || s == "--self-check-imports")
        .unwrap_or(false)
    {
        return None;
    }

    let parsed: HookEnvelope = serde_json::from_str(raw_stdin.trim()).unwrap_or_default();

    // Ultra-fast mid-turn exit for Antigravity PreInvocation(invocationNum > 0)
    if host == "antigravity" && matches!(event, "preinvocation" | "turn_start") {
        let inv = parsed.invocation_num.unwrap_or(0);
        if inv > 0 {
            return Some("{}".to_string());
        }
    }

    // Ultra-fast exit for errored PostToolUse or known non-code edits
    let is_post = matches!(
        event,
        "posttooluse" | "post_tool" | "afterfileedit" | "file_edit"
    );
    if is_post {
        if parsed.has_tool_error() {
            return Some("{}".to_string());
        }
        let (tool_name, args_opt) = parsed.tool_name_and_args();
        if is_edit_tool_name(tool_name, args) {
            if let Some(obj) = args_opt {
                let p = obj
                    .get("Path")
                    .or_else(|| obj.get("TargetFile"))
                    .or_else(|| obj.get("path"))
                    .or_else(|| obj.get("file_path"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if !p.is_empty() && !is_code_ext(p) && is_definitely_non_code_ext(p) {
                    return Some("{}".to_string());
                }
            }
        }
    }

    let repo_root = parsed.resolve_warm_repo_root()?;
    if repo_root.join(".graphifyignore-auto").exists() {
        return Some(fail_open_json(host, event).to_string());
    }

    let out_dir = graphify_out_dir(&repo_root);
    let gidx_path = out_dir.join("cues.gidx");
    if !gidx_path.is_file() {
        // Cold repo: fall back to python -S hook_fastpath.py
        return None;
    }

    let conv_id = parsed.conversation_id();
    let project_id = project_id_for(&repo_root);
    let repo_root_str = normalize_path_posix(&repo_root);
    let roi_dir = auto_home.join("roi");
    let ledger = SessionRoiLedger::new(&roi_dir, &format!("{host}-{project_id}-{conv_id}"));

    // 1. PostToolUse (write .auto_pending drop + detached worker spawn, OR observe graph query)
    if is_post {
        let (tool_name, args_opt) = parsed.tool_name_and_args();
        let is_edit = event == "afterfileedit"
            || event == "file_edit"
            || is_edit_tool_name(tool_name, args)
            || tool_name.to_ascii_lowercase().contains("local_execute")
            || tool_name.to_ascii_lowercase().contains("local_agent");
        if is_edit {
            let ws = parsed.workspace_hint().map(PathBuf::from);
            let target_paths = parsed.target_paths(ws.as_deref().or(Some(&repo_root)));
            let mut rel_code_paths = Vec::new();
            for tp in &target_paths {
                let s = tp.to_string_lossy();
                if !is_code_ext(&s) {
                    continue;
                }
                if let Some(rel) = to_repo_rel_posix(tp, &repo_root) {
                    if !rel.starts_with("graphify-out/")
                        && !rel.starts_with(".git/")
                        && !rel_code_paths.iter().any(|x| x == &rel)
                    {
                        rel_code_paths.push(rel);
                    }
                }
            }
            if !rel_code_paths.is_empty() {
                let _ =
                    enqueue_pending_drop_rust(&out_dir, &rel_code_paths, "post_tool_use", &conv_id);
                if allow_worker_spawn {
                    spawn_detached_graphify_worker(&repo_root, "post_tool_use");
                }
            }
            return Some("{}".to_string());
        }

        // Observe tool usage: mark turn_graph_queried when agent queries graphify/local_analyze
        let tlow = tool_name.to_ascii_lowercase();
        let queried = if tlow.contains("local_analyze") {
            let m = args_opt
                .and_then(|o| o.get("mode"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            matches!(m.as_str(), "investigate" | "graph_cues")
        } else if matches!(tlow.as_str(), "run_command" | "shell" | "bash") {
            let cmd = args_opt
                .and_then(|o| o.get("CommandLine").or_else(|| o.get("command")))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            cmd.contains("graphify")
        } else {
            false
        };
        if queried {
            with_session_cursor_lock(auto_home, host, &project_id, &conv_id, || {
                let mut cursor =
                    load_session_cursor_in(auto_home, host, &project_id, &conv_id, &repo_root_str);
                if !cursor.turn_graph_queried {
                    cursor.turn_graph_queried = true;
                    save_session_cursor_in(auto_home, &cursor);
                }
            });
        }
        return Some("{}".to_string());
    }

    // 4. PreToolUse (warm read & grep cue guard via evaluate_warm_pre_read / evaluate_warm_pre_grep)
    if matches!(event, "pretooluse" | "pre_tool" | "tool_guard") {
        let (tool_name, args_opt) = parsed.tool_name_and_args();
        let Some(obj) = args_opt else {
            return Some(fail_open_json(host, event).to_string());
        };
        let is_read = is_read_tool_name(tool_name);
        let is_grep = !is_read && is_grep_tool_name(tool_name);
        if !is_read && !is_grep {
            return Some(fail_open_json(host, event).to_string());
        }
        if is_read && is_narrow_read_args(obj) {
            return Some(fail_open_json(host, event).to_string());
        }
        return with_session_cursor_lock(auto_home, host, &project_id, &conv_id, || {
            let mut cursor =
                load_session_cursor_in(auto_home, host, &project_id, &conv_id, &repo_root_str);
            if cursor.turn_graph_queried {
                return Some(fail_open_json(host, event).to_string());
            }

            if is_read {
                let ws = parsed.workspace_hint().map(PathBuf::from);
                let target_paths = parsed.target_paths(ws.as_deref().or(Some(&repo_root)));
                let Some(target) = target_paths.first() else {
                    return Some(fail_open_json(host, event).to_string());
                };
                let target_str = target.to_string_lossy();
                if !is_code_ext(&target_str) {
                    return Some(fail_open_json(host, event).to_string());
                }
                let Some(rel) = to_repo_rel_posix(target, &repo_root) else {
                    return Some(fail_open_json(host, event).to_string());
                };
                if rel.starts_with("graphify-out/") || rel.starts_with(".git/") {
                    return Some(fail_open_json(host, event).to_string());
                }

                let deny_key = format!("read:{rel}");
                if cursor.last_denied_key == deny_key {
                    cursor.last_denied_key.clear();
                    save_session_cursor_in(auto_home, &cursor);
                    return Some(fail_open_json(host, event).to_string());
                }

                let Some(reader) =
                    open_gidx_or_self_heal(&out_dir, &gidx_path, &repo_root, allow_worker_spawn)
                else {
                    return Some(fail_open_json(host, event).to_string());
                };
                if reader.stats().file_count < 15 {
                    return Some(fail_open_json(host, event).to_string());
                }

                let dec =
                    evaluate_warm_pre_read(&reader, &rel, DEFAULT_NET_TOKEN_MARGIN, Some(&ledger));
                cursor.turn_full_code_reads = cursor.turn_full_code_reads.saturating_add(1);
                if dec.action == CueTier::Suppress || dec.payload.is_empty() {
                    if !cursor.last_denied_key.is_empty() {
                        cursor.last_denied_key.clear();
                        save_session_cursor_in(auto_home, &cursor);
                    }
                    return Some(fail_open_json(host, event).to_string());
                }

                cursor.last_denied_key = deny_key;
                save_session_cursor_in(auto_home, &cursor);
                let reason = format!(
                "Graphify warm cues ({}):\n{}\nPass StartLine/EndLine (<=120 lines) to read only the section you need.",
                now_unix_ms() % 1000,
                dec.payload
            );
                return Some(encode_guard_deny_output(host, &reason));
            }

            let query = obj
                .get("Query")
                .or_else(|| obj.get("pattern"))
                .or_else(|| obj.get("query"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if query.is_empty() {
                return Some(fail_open_json(host, event).to_string());
            }
            let deny_key = format!("grep:{query}");
            if cursor.last_denied_key == deny_key {
                cursor.last_denied_key.clear();
                save_session_cursor_in(auto_home, &cursor);
                return Some(fail_open_json(host, event).to_string());
            }
            let Some(reader) =
                open_gidx_or_self_heal(&out_dir, &gidx_path, &repo_root, allow_worker_spawn)
            else {
                return Some(fail_open_json(host, event).to_string());
            };
            if reader.stats().file_count < 15 {
                return Some(fail_open_json(host, event).to_string());
            }
            let dec =
                evaluate_warm_pre_grep(&reader, query, 5, DEFAULT_NET_TOKEN_MARGIN, Some(&ledger));
            if dec.action == CueTier::Suppress || dec.payload.is_empty() {
                return Some(fail_open_json(host, event).to_string());
            }
            cursor.last_denied_key = deny_key;
            save_session_cursor_in(auto_home, &cursor);
            let reason = format!(
            "Graphify warm grep cues for '{query}':\n{}\nRead the exact file:line range directly instead of broad grep.",
            dec.payload
        );
            Some(encode_guard_deny_output(host, &reason))
        });
    }

    let Some(reader) = open_gidx_or_self_heal(&out_dir, &gidx_path, &repo_root, allow_worker_spawn)
    else {
        return Some(fail_open_json(host, event).to_string());
    };

    // 2. SessionStart (warm seed via evaluate_warm_session_seed)
    if matches!(event, "sessionstart" | "session_start") {
        let (state_rev, epoch_id, struct_hash, _) = read_auto_state_meta(&out_dir);
        let rev = if state_rev > 0 {
            state_rev
        } else {
            reader.stats().revision
        };
        let dec = evaluate_warm_session_seed(&reader, DEFAULT_NET_TOKEN_MARGIN, Some(&ledger));
        return with_session_cursor_lock(auto_home, host, &project_id, &conv_id, || {
            let mut cursor =
                load_session_cursor_in(auto_home, host, &project_id, &conv_id, &repo_root_str);
            cursor.epoch_id = epoch_id;
            cursor.seed_injected = true;
            cursor.last_seen_revision = rev;
            cursor.last_structural_hash = struct_hash;
            cursor.turn_full_code_reads = 0;
            cursor.turn_graph_queried = false;
            cursor.last_denied_key.clear();
            save_session_cursor_in(auto_home, &cursor);
            let text = if dec.action != CueTier::Suppress {
                dec.payload.as_str()
            } else {
                ""
            };
            Some(encode_inject_output(host, "session_start", text))
        });
    }

    // 3. PreInvocation / TurnStart (late seed or warm turn delta via evaluate_warm_turn_delta)
    if matches!(
        event,
        "preinvocation" | "turn_start" | "beforesubmitprompt" | "userpromptsubmit"
    ) {
        let (state_rev, epoch_id, struct_hash, auto_state) = read_auto_state_meta(&out_dir);
        let rev = if state_rev > 0 {
            state_rev
        } else {
            reader.stats().revision
        };
        return with_session_cursor_lock(auto_home, host, &project_id, &conv_id, || {
            let mut cursor =
                load_session_cursor_in(auto_home, host, &project_id, &conv_id, &repo_root_str);
            let counters_dirty = cursor.turn_full_code_reads != 0
                || cursor.turn_graph_queried
                || !cursor.last_denied_key.is_empty();
            cursor.turn_full_code_reads = 0;
            cursor.turn_graph_queried = false;
            cursor.last_denied_key.clear();

            let epoch_mismatch =
                !cursor.epoch_id.is_empty() && !epoch_id.is_empty() && cursor.epoch_id != epoch_id;
            let rev_regressed = rev < cursor.last_seen_revision;

            if !cursor.seed_injected || epoch_mismatch || rev_regressed {
                let dec =
                    evaluate_warm_session_seed(&reader, DEFAULT_NET_TOKEN_MARGIN, Some(&ledger));
                cursor.epoch_id = epoch_id;
                cursor.seed_injected = true;
                cursor.last_seen_revision = rev;
                cursor.last_structural_hash = struct_hash;
                save_session_cursor_in(auto_home, &cursor);
                let text = if dec.action != CueTier::Suppress {
                    dec.payload.as_str()
                } else {
                    ""
                };
                return Some(encode_inject_output(host, "turn_start", text));
            }

            if cursor.last_seen_revision == rev {
                if counters_dirty {
                    save_session_cursor_in(auto_home, &cursor);
                }
                return Some(encode_inject_output(host, "turn_start", ""));
            }

            let changed = collect_changed_paths_since(&auto_state, cursor.last_seen_revision);
            cursor.epoch_id = epoch_id;
            cursor.last_seen_revision = rev;
            cursor.last_structural_hash = struct_hash;
            save_session_cursor_in(auto_home, &cursor);

            if changed.is_empty() {
                return Some(encode_inject_output(host, "turn_start", ""));
            }
            let dec = evaluate_warm_turn_delta(
                &reader,
                &changed,
                DEFAULT_NET_TOKEN_MARGIN,
                Some(&ledger),
            );
            let text = if dec.action != CueTier::Suppress {
                dec.payload.as_str()
            } else {
                ""
            };
            Some(encode_inject_output(host, "turn_start", text))
        });
    }

    Some(fail_open_json(host, event).to_string())
}

pub fn dispatch_graphify_hook(args: &[String]) {
    let raw = read_stdin_all();
    let host = arg_val(args, "--host")
        .unwrap_or_else(|| "antigravity".into())
        .to_ascii_lowercase();
    let event = arg_val(args, "--event")
        .unwrap_or_default()
        .to_ascii_lowercase();

    // Pure-Rust warm path (<2 ms, zero Python spawn when graphify-out/cues.gidx exists!)
    if let Some(out_json) = evaluate_warm_graphify_event(&host, &event, &raw, args) {
        println!("{out_json}");
        return;
    }

    // Cold repo fallback ONLY (when graphify-out/cues.gidx is missing) -> python -S hook_fastpath.py
    let repo = find_jstack_root();
    let script = repo
        .join("graphify")
        .join("graphify")
        .join("auto")
        .join("hook_fastpath.py");
    let py = resolve_python();
    let mut cmd = Command::new(&py);
    cmd.arg("-S").arg(&script).args(args);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());

    let output_res = cmd.spawn().and_then(|mut child| {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(raw.as_bytes());
        }
        child.wait_with_output()
    });

    match output_res {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            let trimmed = text.trim();
            if trimmed.is_empty() && matches!(event.as_str(), "pretooluse" | "pre_tool") {
                println!("{}", fail_open_json(&host, &event));
            } else if !trimmed.is_empty() {
                print!("{text}");
                if !text.ends_with('\n') {
                    println!();
                }
            }
        }
        _ => {
            println!("{}", fail_open_json(&host, &event));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn code_ext_covers_previously_dropped_extensions() {
        for p in [
            "MainWindow.xaml",
            "App.csproj",
            "deploy.yml",
            "config.yaml",
            "package.json",
            "App.vue",
            "Page.svelte",
            "main.tf",
            "index.astro",
            "view.cshtml",
            "shader.metal",
            "mod.F90",
            "script.ps1",
        ] {
            assert!(is_code_ext(p), "expected {p} to be a code extension");
        }
        assert!(!is_code_ext("README.md"));
        assert!(is_definitely_non_code_ext("README.md"));
        assert!(!is_definitely_non_code_ext("custom.xyzlang"));
    }

    #[test]
    fn detects_antigravity_error_string_and_tool_error() {
        assert!(has_tool_error(&json!({ "error": "permission denied" })));
        assert!(has_tool_error(&json!({ "toolError": true })));
        assert!(has_tool_error(&json!({ "toolError": "failed" })));
        assert!(has_tool_error(&json!({ "is_error": true })));
        assert!(!has_tool_error(&json!({ "error": "", "toolError": false })));
        assert!(!has_tool_error(
            &json!({ "toolCall": { "name": "write_file" } })
        ));
    }

    #[test]
    fn fail_open_emits_allow_on_pre_tool_errors() {
        assert_eq!(
            fail_open_json("antigravity", "pretooluse"),
            r#"{"decision":"allow"}"#
        );
        assert_eq!(
            fail_open_json("cursor", "pre_tool"),
            r#"{"permission":"allow"}"#
        );
        assert_eq!(fail_open_json("claude", "pretooluse"), "{}");
        assert_eq!(fail_open_json("antigravity", "posttooluse"), "{}");
    }

    #[test]
    fn warm_rust_graphify_hook_handles_all_four_events_and_cold_fallback() {
        use oflo_core::{CueLink, CueSymbol, FileCueRecord};

        let tmp = env::temp_dir().join(format!(
            "jstack-fast-graphify-warm-{}-{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let repo = tmp.join("repo");
        let auto_home = tmp.join("graphify-home");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(repo.join("src")).unwrap();
        fs::create_dir_all(&auto_home).unwrap();

        let big_file = repo.join("src").join("router.rs");
        let small_file = repo.join("src").join("tiny.rs");
        fs::write(&big_file, "pub fn decide_route_v2() {}\n").unwrap();
        fs::write(&small_file, "pub const X: u32 = 1;\n").unwrap();

        // Cold repo (no cues.gidx) -> returns None so dispatch falls back to Python
        let stdin_start = json!({
            "conversationId": "warm-conv-1",
            "workspaceRoots": [repo.to_string_lossy()]
        })
        .to_string();
        assert!(evaluate_warm_graphify_event_with_home(
            "antigravity",
            "sessionstart",
            &stdin_start,
            &[],
            &auto_home,
            false
        )
        .is_none());

        // Write a warm cues.gidx with 20 files (>=15 threshold)
        let mut records = Vec::new();
        records.push(FileCueRecord {
            rel_path: "src/router.rs".into(),
            sig_hash: "abc12345".into(),
            lines: 420,
            bytes: 14_400,
            raw_tokens: 3600,
            community_id: 1,
            in_degree: 14,
            out_degree: 8,
            affected_files_est: 9,
            summary: "Adaptive RouteLLM v2 cascade router and KV cliff gate.".into(),
            summary_source: "deterministic".into(),
            symbols: vec![CueSymbol {
                label: "decide_route_v2".into(),
                line: 180,
                kind: "fn".into(),
                degree: 12,
            }],
            cues: vec![CueLink {
                label: "ModelCapabilityProfile".into(),
                file: "src/profile.rs".into(),
                line: 42,
                rel: "calls".into(),
                score: 0.85,
            }],
        });
        records.push(FileCueRecord {
            rel_path: "src/tiny.rs".into(),
            sig_hash: "tiny1234".into(),
            lines: 20,
            bytes: 320,
            raw_tokens: 80,
            community_id: 1,
            in_degree: 1,
            out_degree: 0,
            affected_files_est: 1,
            summary: "Tiny constant file.".into(),
            summary_source: "deterministic".into(),
            symbols: vec![],
            cues: vec![],
        });
        for i in 0..18 {
            records.push(FileCueRecord {
                rel_path: format!("src/mod_{i}.rs"),
                sig_hash: format!("sig{i:05}"),
                lines: 180,
                bytes: 5600,
                raw_tokens: 1400,
                community_id: 1,
                in_degree: 3,
                out_degree: 2,
                affected_files_est: 2,
                summary: format!("Module {i} helper routines."),
                summary_source: "deterministic".into(),
                symbols: vec![],
                cues: vec![],
            });
        }

        let out_dir = repo.join("graphify-out");
        fs::create_dir_all(&out_dir).unwrap();
        GraphCueReader::write_gidx_for_test(&out_dir.join("cues.gidx"), 7, 1, 1024, 0, &records)
            .unwrap();
        fs::write(
            out_dir.join("auto_state.json"),
            json!({
                "revision": 7,
                "epoch_id": "ep-1",
                "structural_hash": "sh-7",
                "revisions": [
                    { "revision": 8, "changed_files": ["src/router.rs"] }
                ]
            })
            .to_string(),
        )
        .unwrap();

        // 1. Warm SessionStart -> injects seed and persists Python-compatible SessionCursor
        let seed_out = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "sessionstart",
            &stdin_start,
            &[],
            &auto_home,
            false,
        )
        .expect("warm SessionStart must run purely in Rust");
        let seed_val: Value = serde_json::from_str(&seed_out).unwrap();
        assert!(
            seed_val.get("injectSteps").is_some(),
            "expected injectSteps: {seed_out}"
        );

        let pid = project_id_for(&repo);
        let cursor = load_session_cursor_in(&auto_home, "antigravity", &pid, "warm-conv-1", "");
        assert_eq!(cursor.schema_version, 1);
        assert!(cursor.seed_injected);
        assert_eq!(cursor.last_seen_revision, 7);
        assert_eq!(cursor.epoch_id, "ep-1");

        // 2. Warm PreInvocation (mid-turn invocationNum=1 -> instant {})
        let mid_turn = json!({
            "conversationId": "warm-conv-1",
            "workspaceRoots": [repo.to_string_lossy()],
            "invocationNum": 1
        })
        .to_string();
        assert_eq!(
            evaluate_warm_graphify_event_with_home(
                "antigravity",
                "preinvocation",
                &mid_turn,
                &[],
                &auto_home,
                false
            )
            .as_deref(),
            Some("{}")
        );

        // Bump revision to 8 and verify PreInvocation(invocationNum=0) emits warm turn delta!
        fs::write(
            out_dir.join("auto_state.json"),
            json!({
                "revision": 8,
                "epoch_id": "ep-1",
                "structural_hash": "sh-8",
                "revisions": [
                    { "revision": 8, "changed_files": ["src/router.rs"] }
                ]
            })
            .to_string(),
        )
        .unwrap();
        let turn_start = json!({
            "conversationId": "warm-conv-1",
            "workspaceRoots": [repo.to_string_lossy()],
            "invocationNum": 0
        })
        .to_string();
        let delta_out = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "preinvocation",
            &turn_start,
            &[],
            &auto_home,
            false,
        )
        .unwrap();
        assert!(
            delta_out.contains("src/router.rs"),
            "expected turn delta for src/router.rs: {delta_out}"
        );

        // 3. Warm PreToolUse read: large file emits cue card, 2nd consecutive read anti-loops to allow, small file suppressed!
        let read_big = json!({
            "conversationId": "warm-conv-1",
            "workspaceRoots": [repo.to_string_lossy()],
            "toolCall": { "name": "read_file", "args": { "Path": big_file.to_string_lossy() } }
        })
        .to_string();
        let out_read_1 = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "pretooluse",
            &read_big,
            &[],
            &auto_home,
            false,
        )
        .unwrap();
        assert!(
            out_read_1.contains("\"decision\":\"deny\""),
            "expected cue card on big read: {out_read_1}"
        );
        assert!(
            out_read_1.contains("decide_route_v2"),
            "expected symbol anchor: {out_read_1}"
        );

        // Anti-loop on immediate retry -> allow!
        let out_read_2 = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "pretooluse",
            &read_big,
            &[],
            &auto_home,
            false,
        )
        .unwrap();
        assert_eq!(out_read_2, r#"{"decision":"allow"}"#);

        // Small file (<=100L) -> 100% suppressed (allow)!
        let read_small = json!({
            "conversationId": "warm-conv-1",
            "workspaceRoots": [repo.to_string_lossy()],
            "toolCall": { "name": "read_file", "args": { "Path": small_file.to_string_lossy() } }
        })
        .to_string();
        let out_small = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "pretooluse",
            &read_small,
            &[],
            &auto_home,
            false,
        )
        .unwrap();
        assert_eq!(out_small, r#"{"decision":"allow"}"#);

        // Warm PreToolUse grep -> returns cue hits from cues.gidx!
        let grep_call = json!({
            "conversationId": "warm-conv-1",
            "workspaceRoots": [repo.to_string_lossy()],
            "toolCall": { "name": "grep_search", "args": { "Query": "decide_route_v2" } }
        })
        .to_string();
        let out_grep = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "pretooluse",
            &grep_call,
            &[],
            &auto_home,
            false,
        )
        .unwrap();
        assert!(
            out_grep.contains("src/router.rs"),
            "expected grep cue hit: {out_grep}"
        );

        // 4. Warm PostToolUse edit -> writes .auto_pending/*.json drop purely in Rust!
        let post_edit = json!({
            "conversationId": "warm-conv-1",
            "workspaceRoots": [repo.to_string_lossy()],
            "toolCall": { "name": "edit_file", "args": { "Path": big_file.to_string_lossy() } }
        })
        .to_string();
        let out_post = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "posttooluse",
            &post_edit,
            &[],
            &auto_home,
            false,
        )
        .unwrap();
        assert_eq!(out_post, "{}");
        let drops: Vec<_> = fs::read_dir(out_dir.join(".auto_pending"))
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(drops.len(), 1);
        let drop_json: Value =
            serde_json::from_str(&fs::read_to_string(drops[0].path()).unwrap()).unwrap();
        assert_eq!(drop_json["paths"][0], "src/router.rs");
        assert_eq!(drop_json["origin_conv"], "warm-conv-1");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn warm_graphify_hook_real_offload_gidx_latency_under_2ms() {
        let offload_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .map(PathBuf::from)
            .unwrap();
        let gidx = offload_root.join("graphify-out").join("cues.gidx");
        if !gidx.is_file() {
            return;
        }
        let tmp_home = env::temp_dir().join(format!(
            "jstack-fast-real-gidx-{}-{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::create_dir_all(&tmp_home);

        let target_file = offload_root
            .join("rust")
            .join("oflo-core")
            .join("src")
            .join("routing.rs");
        let stdin_read = json!({
            "conversationId": "bench-real-gidx",
            "workspaceRoots": [offload_root.to_string_lossy()],
            "toolCall": { "name": "read_file", "args": { "Path": target_file.to_string_lossy() } }
        })
        .to_string();

        // 1. Verify full end-to-end warm hook execution on real Offload/graphify-out/cues.gidx
        let full_out = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "pretooluse",
            &stdin_read,
            &[],
            &tmp_home,
            false,
        )
        .expect("real Offload/graphify-out/cues.gidx must execute on pure-Rust warm path");
        assert!(
            full_out.contains("routing.rs") || full_out == r#"{"decision":"allow"}"#,
            "unexpected warm output: {full_out}"
        );

        // 2. Measure warm in-process lookup + NetTokenGate evaluation latency (<2.0 ms even in debug!)
        let mut total_us: u128 = 0;
        let iters = 20u128;
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let reader = GraphCueReader::open_gidx(&gidx, None).unwrap();
            let dec = evaluate_warm_pre_read(
                &reader,
                "rust/oflo-core/src/routing.rs",
                DEFAULT_NET_TOKEN_MARGIN,
                None,
            );
            total_us += t0.elapsed().as_micros();
            assert_ne!(dec.action, CueTier::Suppress);
        }
        let avg_ms = (total_us as f64) / (iters as f64) / 1000.0;
        assert!(
            avg_ms < 2.0,
            "expected warm pure-Rust cues.gidx in-process latency <2.0 ms on real Offload/graphify-out/cues.gidx, measured {avg_ms:.3} ms"
        );

        let _ = fs::remove_dir_all(&tmp_home);
    }

    fn write_test_warm_gidx(repo: &Path, revision: u64) {
        use oflo_core::{CueLink, CueSymbol, FileCueRecord};

        let out_dir = repo.join("graphify-out");
        fs::create_dir_all(&out_dir).unwrap();
        let mut records = Vec::new();
        records.push(FileCueRecord {
            rel_path: "src/router.rs".into(),
            sig_hash: "abc12345".into(),
            lines: 420,
            bytes: 14_400,
            raw_tokens: 3600,
            community_id: 1,
            in_degree: 14,
            out_degree: 8,
            affected_files_est: 9,
            summary: "Adaptive RouteLLM v2 cascade router and KV cliff gate.".into(),
            summary_source: "deterministic".into(),
            symbols: vec![CueSymbol {
                label: "decide_route_v2".into(),
                line: 180,
                kind: "fn".into(),
                degree: 12,
            }],
            cues: vec![CueLink {
                label: "ModelCapabilityProfile".into(),
                file: "src/profile.rs".into(),
                line: 42,
                rel: "calls".into(),
                score: 0.85,
            }],
        });
        for i in 1..20 {
            records.push(FileCueRecord {
                rel_path: format!("src/mod_{i}.rs"),
                sig_hash: format!("sig{i:04}"),
                lines: 180,
                bytes: 5_000,
                raw_tokens: 1250,
                community_id: i % 3,
                in_degree: 3,
                out_degree: 2,
                affected_files_est: 4,
                summary: format!("Module {i} helper routines."),
                summary_source: "deterministic".into(),
                symbols: vec![CueSymbol {
                    label: format!("helper_{i}"),
                    line: 10,
                    kind: "fn".into(),
                    degree: 3,
                }],
                cues: vec![],
            });
        }
        GraphCueReader::write_gidx_for_test(
            &out_dir.join("cues.gidx"),
            revision,
            1,
            1024,
            0,
            &records,
        )
        .unwrap();
    }

    #[test]
    fn corrupt_gidx_self_heals_and_fails_open_without_cold_python_fallback() {
        // A06-02: Corrupt cues.gidx + corrupt cues-sidecar.json must quarantine/unlink and return Some(fail_open)
        let tmp = env::temp_dir().join(format!(
            "jstack-fast-corrupt-gidx-{}-{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let repo = tmp.join("repo");
        let auto_home = tmp.join("graphify-home");
        let out_dir = repo.join("graphify-out");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(repo.join("src")).unwrap();
        fs::create_dir_all(&out_dir).unwrap();
        fs::create_dir_all(&auto_home).unwrap();

        let src_file = repo.join("src").join("router.rs");
        fs::write(&src_file, "pub fn router() {}\n").unwrap();
        fs::write(out_dir.join("cues.gidx"), b"CORRUPT_HEADER_BYTES").unwrap();
        fs::write(out_dir.join("cues-sidecar.json"), "{invalid json").unwrap();

        let pre_read = json!({
            "conversationId": "corrupt-1",
            "workspaceRoots": [repo.to_string_lossy()],
            "toolCall": { "name": "read_file", "args": { "Path": src_file.to_string_lossy() } }
        })
        .to_string();

        let res = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "pretooluse",
            &pre_read,
            &[],
            &auto_home,
            false,
        );
        assert_eq!(
            res.as_deref(),
            Some(r#"{"decision":"allow"}"#),
            "corrupt gidx must fail-open in Rust instead of returning None for cold Python"
        );
        assert!(
            !out_dir.join("cues.gidx").exists(),
            "corrupt cues.gidx must be quarantined/unlinked"
        );
        assert!(
            out_dir.join("cues.gidx.corrupt").is_file(),
            "corrupt cues.gidx should be quarantined"
        );
        assert!(
            !out_dir.join("cues-sidecar.json").exists(),
            "corrupt cues-sidecar.json must be quarantined/unlinked"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn envelope_supports_toolcall_toolname_workspace_paths_and_skips_huge_output() {
        // A06-06 + A06-08: Typed HookEnvelope supports toolCall.toolName, workspacePaths, and skips huge tool_output
        let tmp = env::temp_dir().join(format!(
            "jstack-fast-a06-08-{}-{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let repo = tmp.join("repo");
        let auto_home = tmp.join("graphify-home");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(repo.join("src")).unwrap();
        fs::create_dir_all(&auto_home).unwrap();
        let router_rs = repo.join("src").join("router.rs");
        fs::write(&router_rs, "pub fn decide_route_v2() {}\n").unwrap();
        write_test_warm_gidx(&repo, 1);

        let huge_output = "x".repeat(512 * 1024);
        let stdin = json!({
            "conversationId": "ag-toolname-1",
            "workspacePaths": [repo.to_string_lossy()],
            "toolCall": {
                "toolName": "read_file",
                "args": { "AbsolutePath": router_rs.to_string_lossy() }
            },
            "tool_output": huge_output,
            "tool_response": { "content": "ignored" }
        })
        .to_string();

        let out = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "pretooluse",
            &stdin,
            &[],
            &auto_home,
            false,
        )
        .expect("must run pure-Rust warm path via workspacePaths and toolCall.toolName");
        assert!(
            out.contains("deny"),
            "expected warm cue deny for src/router.rs: {out}"
        );
        assert!(
            out.contains("decide_route_v2"),
            "expected router symbol cues: {out}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn session_cursor_reseeds_on_epoch_mismatch_or_rev_regression_and_expires_turn_state_after_30m()
    {
        // A06-09: epoch_mismatch or rev < last_seen_revision re-seeds; turn_graph_queried/last_denied_key expire after 30m
        let tmp = env::temp_dir().join(format!(
            "jstack-fast-a06-09-{}-{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let repo = tmp.join("repo");
        let auto_home = tmp.join("graphify-home");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(repo.join("src")).unwrap();
        fs::create_dir_all(&auto_home).unwrap();
        fs::write(
            repo.join("src").join("router.rs"),
            "pub fn decide_route_v2() {}\n",
        )
        .unwrap();
        write_test_warm_gidx(&repo, 10);

        let out_dir = repo.join("graphify-out");
        fs::write(
            out_dir.join("auto_state.json"),
            json!({
                "revision": 10,
                "epoch_id": "epoch-A",
                "structural_hash": "h10",
                "changed_since": []
            })
            .to_string(),
        )
        .unwrap();

        let conv = "a06-09-conv";
        let stdin_turn = json!({
            "conversationId": conv,
            "workspacePaths": [repo.to_string_lossy()]
        })
        .to_string();

        // Initial SessionStart seeds at epoch-A / rev 10
        let _ = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "sessionstart",
            &stdin_turn,
            &[],
            &auto_home,
            false,
        )
        .unwrap();
        let pid = project_id_for(&repo);
        let repo_norm = normalize_path_posix(&repo);
        let c1 = load_session_cursor_in(&auto_home, "antigravity", &pid, conv, &repo_norm);
        assert_eq!(c1.epoch_id, "epoch-A");
        assert_eq!(c1.last_seen_revision, 10);

        // 1. Epoch mismatch (epoch-B, same rev 10, empty changed_since) -> MUST re-seed!
        fs::write(
            out_dir.join("auto_state.json"),
            json!({
                "revision": 10,
                "epoch_id": "epoch-B",
                "structural_hash": "h10b",
                "changed_since": []
            })
            .to_string(),
        )
        .unwrap();
        let out_epoch = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "preinvocation",
            &stdin_turn,
            &[],
            &auto_home,
            false,
        )
        .unwrap();
        assert!(
            out_epoch.contains("Graphify") || out_epoch.contains("router.rs"),
            "expected re-seed on epoch mismatch: {out_epoch}"
        );
        let c2 = load_session_cursor_in(&auto_home, "antigravity", &pid, conv, &repo_norm);
        assert_eq!(c2.epoch_id, "epoch-B");
        assert_eq!(c2.last_seen_revision, 10);

        // 2. Revision regression (rev 3 < last_seen_revision 10) -> MUST re-seed and reset revision to 3!
        write_test_warm_gidx(&repo, 3);
        fs::write(
            out_dir.join("auto_state.json"),
            json!({
                "revision": 3,
                "epoch_id": "epoch-B",
                "structural_hash": "h3",
                "changed_since": []
            })
            .to_string(),
        )
        .unwrap();
        let out_reg = evaluate_warm_graphify_event_with_home(
            "antigravity",
            "preinvocation",
            &stdin_turn,
            &[],
            &auto_home,
            false,
        )
        .unwrap();
        assert!(
            out_reg.contains("Graphify") || out_reg.contains("router.rs"),
            "expected re-seed on revision regression: {out_reg}"
        );
        let c3 = load_session_cursor_in(&auto_home, "antigravity", &pid, conv, &repo_norm);
        assert_eq!(c3.last_seen_revision, 3);

        // 3. Stale cursor (>30 min old) must expire turn_graph_queried and last_denied_key!
        let mut stale = c3.clone();
        stale.turn_graph_queried = true;
        stale.last_denied_key = "read:src/router.rs".into();
        stale.turn_full_code_reads = 4;
        stale.updated_at = now_unix_secs_f64() - 1860.0;
        let cpath = cursor_file_path_in(&auto_home, "antigravity", &pid, conv);
        write_atomic_file(&cpath, &serde_json::to_string(&stale).unwrap()).unwrap();

        let reloaded_stale =
            load_session_cursor_in(&auto_home, "antigravity", &pid, conv, &repo_norm);
        assert!(!reloaded_stale.turn_graph_queried);
        assert!(reloaded_stale.last_denied_key.is_empty());
        assert_eq!(reloaded_stale.turn_full_code_reads, 0);

        // Fresh cursor (<30 min old) preserves turn_graph_queried and last_denied_key.
        let mut fresh = c3;
        fresh.turn_graph_queried = true;
        fresh.last_denied_key = "read:src/router.rs".into();
        fresh.updated_at = now_unix_secs_f64() - 60.0;
        write_atomic_file(&cpath, &serde_json::to_string(&fresh).unwrap()).unwrap();
        let reloaded_fresh =
            load_session_cursor_in(&auto_home, "antigravity", &pid, conv, &repo_norm);
        assert!(reloaded_fresh.turn_graph_queried);
        assert_eq!(reloaded_fresh.last_denied_key, "read:src/router.rs");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn concurrent_session_cursor_updates_do_not_lose_increments() {
        let tmp = std::env::temp_dir().join(format!(
            "jgf_cursor_race_{}_{}",
            std::process::id(),
            now_unix_ms()
        ));
        let auto_home = tmp.join("auto_home");
        fs::create_dir_all(&auto_home).unwrap();
        let host = "antigravity";
        let pid = "proj-race";
        let conv = "conv-race";
        let repo = tmp.to_string_lossy().to_string();
        save_session_cursor_in(
            &auto_home,
            &SessionCursor {
                schema_version: 1,
                host: host.into(),
                conversation_id: conv.into(),
                project_id: pid.into(),
                repo_root: repo.clone(),
                epoch_id: String::new(),
                seed_injected: true,
                last_seen_revision: 0,
                last_structural_hash: String::new(),
                turn_full_code_reads: 0,
                turn_graph_queried: false,
                last_denied_key: String::new(),
                updated_at: now_unix_secs_f64(),
            },
        );

        let threads: Vec<_> = (0..8)
            .map(|_| {
                let auto_home = auto_home.clone();
                let repo = repo.clone();
                std::thread::spawn(move || {
                    for _ in 0..25 {
                        with_session_cursor_lock(&auto_home, host, pid, conv, || {
                            let mut cursor =
                                load_session_cursor_in(&auto_home, host, pid, conv, &repo);
                            cursor.turn_full_code_reads =
                                cursor.turn_full_code_reads.saturating_add(1);
                            save_session_cursor_in(&auto_home, &cursor);
                        });
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let final_cursor = load_session_cursor_in(&auto_home, host, pid, conv, &repo);
        assert_eq!(final_cursor.turn_full_code_reads, 200);
        let _ = fs::remove_dir_all(&tmp);
    }
}
