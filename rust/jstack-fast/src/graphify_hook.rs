use crate::dialect::{arg_val, find_jstack_root, read_stdin_all};
use serde_json::Value;
use std::env;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn resolve_python() -> String {
    if let Ok(p) = env::var("JSTACK_PYTHON_EXE") {
        if !p.trim().is_empty() {
            return p;
        }
    }
    let repo = find_jstack_root();
    if let Ok(raw) = std::fs::read_to_string(repo.join("jstack.local.json")) {
        if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
            if let Some(p) = v.get("python").and_then(Value::as_str) {
                if std::path::Path::new(p).is_file() {
                    return p.to_string();
                }
            }
        }
    }
    if let Ok(home) = env::var("USERPROFILE") {
        let py314 = PathBuf::from(home)
            .join("AppData")
            .join("Local")
            .join("Python")
            .join("pythoncore-3.14-64")
            .join("python.exe");
        if py314.is_file() {
            return py314.to_string_lossy().into_owned();
        }
    }
    "python".into()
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
        "f" | "f03" | "f08" | "f90" | "f95"
            | "asd" | "astro" | "bash" | "c" | "cbl" | "cc" | "cjs" | "cl" | "cls"
            | "cob" | "cobol" | "cpp" | "cpy" | "cs" | "cshtml" | "csproj" | "css"
            | "cts" | "cu" | "cuh" | "cxx" | "dart" | "dfm" | "dm" | "dme" | "dmf"
            | "dmi" | "dmm" | "dpk" | "dpr" | "ejs" | "erl" | "escript" | "ets"
            | "ex" | "exs" | "fsproj" | "go"
            | "gradle" | "groovy" | "h" | "hcl" | "hpp" | "hrl" | "inc" | "java"
            | "jl" | "js" | "json" | "jsx" | "kt" | "kts" | "lfm" | "liquid" | "lisp"
            | "lpk" | "lpr" | "lsp" | "lua" | "luau" | "m" | "metal" | "mjs" | "ml"
            | "mli" | "mm" | "mts" | "pas" | "php" | "pp" | "ps1" | "psd1" | "psm1"
            | "py" | "r" | "rake" | "razor" | "rb" | "resource" | "robot" | "rs"
            | "scala" | "sh" | "sln" | "slnx" | "sol" | "sql" | "sv" | "svelte"
            | "svh" | "swift" | "tf" | "tfvars" | "toc" | "trigger" | "ts" | "tsx"
            | "v" | "vb" | "vbproj" | "vh" | "vue" | "xaml" | "yaml" | "yml" | "zig"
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
        "md" | "mdx" | "mdc" | "txt" | "rst" | "adoc" | "log" | "lock"
            | "png" | "jpg" | "jpeg" | "gif" | "webp" | "ico" | "bmp" | "svg"
            | "pdf" | "mp4" | "mov" | "avi" | "mp3" | "wav" | "ogg"
            | "zip" | "gz" | "tar" | "7z" | "exe" | "dll" | "pdb" | "so" | "dylib"
            | "woff" | "woff2" | "ttf" | "eot" | "map" | "pyc" | "pyo" | "class"
            | "o" | "obj" | "lib" | "a"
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
pub fn has_tool_error(parsed: &Value) -> bool {
    parsed.get("toolError").map(is_truthy_error_value).unwrap_or(false)
        || parsed.get("error").map(is_truthy_error_value).unwrap_or(false)
        || parsed.get("is_error").map(is_truthy_error_value).unwrap_or(false)
        || parsed.get("isError").map(is_truthy_error_value).unwrap_or(false)
}

pub fn fail_open_json(host: &str, event: &str) -> &'static str {
    let is_pre_tool = matches!(event, "pretooluse" | "pre_tool");
    let is_turn_start = matches!(event, "preinvocation" | "turn_start" | "beforesubmitprompt" | "userpromptsubmit");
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
            } else if is_turn_start {
                r#"{"continue":true}"#
            } else {
                r#"{"continue":true}"#
            }
        }
        _ => "{}",
    }
}

pub fn dispatch_graphify_hook(args: &[String]) {
    let raw = read_stdin_all();
    let host = arg_val(args, "--host")
        .unwrap_or_else(|| "antigravity".into())
        .to_ascii_lowercase();
    let event = arg_val(args, "--event").unwrap_or_default().to_ascii_lowercase();

    let parsed: Value =
        serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::Object(Default::default()));

    // Ultra-fast ~2ms Rust exit for Antigravity mid-turn PreInvocation(invocationNum > 0)
    if host == "antigravity" && (event == "preinvocation" || event == "turn_start") {
        let inv = parsed.get("invocationNum").and_then(Value::as_i64).unwrap_or(0);
        if inv > 0 {
            println!("{{}}");
            return;
        }
    }

    // Ultra-fast ~2ms Rust exit for PostToolUse file edits on non-code files or errored tool calls
    if event == "posttooluse" || event == "post_tool" || event == "afterfileedit" {
        if has_tool_error(&parsed) {
            println!("{{}}");
            return;
        }
        let tool_name = parsed
            .get("toolCall")
            .and_then(|v| v.get("name"))
            .or_else(|| parsed.get("tool_name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let is_edit_tool = args.iter().any(|a| a == "--mode=edit" || a == "edit")
            || matches!(
                tool_name,
                "write_file"
                    | "edit_file"
                    | "replace_file_content"
                    | "multi_replace_file_content"
                    | "write_to_file"
                    | "Write"
                    | "StrReplace"
                    | "Edit"
                    | "EditNotebook"
            );
        if is_edit_tool {
            let tc = parsed
                .get("toolCall")
                .and_then(|v| v.get("args"))
                .or_else(|| parsed.get("tool_input"));
            if let Some(obj) = tc.and_then(Value::as_object) {
                let p = obj
                    .get("Path")
                    .or_else(|| obj.get("TargetFile"))
                    .or_else(|| obj.get("path"))
                    .or_else(|| obj.get("file_path"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                // Fast-exit ONLY for known non-code extensions; pass through all 105 code exts AND unknown exts!
                if !p.is_empty() && !is_code_ext(p) && is_definitely_non_code_ext(p) {
                    println!("{{}}");
                    return;
                }
            }
        }
    }

    // Delegate full graphify state/guard/delta/worker orchestration to python -S hook_fastpath.py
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
        assert!(!has_tool_error(&json!({ "toolCall": { "name": "write_file" } })));
    }

    #[test]
    fn fail_open_emits_allow_on_pre_tool_errors() {
        assert_eq!(fail_open_json("antigravity", "pretooluse"), r#"{"decision":"allow"}"#);
        assert_eq!(fail_open_json("cursor", "pre_tool"), r#"{"permission":"allow"}"#);
        assert_eq!(fail_open_json("claude", "pretooluse"), "{}");
        assert_eq!(fail_open_json("antigravity", "posttooluse"), "{}");
    }
}
