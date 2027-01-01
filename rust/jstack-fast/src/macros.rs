use crate::dialect::arg_val;
use rayon::prelude::*;
use regex::{RegexBuilder, RegexSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use walkdir::WalkDir;

const MAX_SKELETON_BYTES: u64 = 2 * 1024 * 1024;
const MAX_LOCAL_OUTPUT_BYTES: usize = 3072;

fn is_skip_dir(name: &str) -> bool {
    matches!(
        name,
        "node_modules" | ".git" | "dist" | "dist-stage" | "build" | "out" | ".next"
            | ".venv" | "venv" | "__pycache__" | "target" | "bin" | "obj" | ".idea"
            | ".vscode" | ".cursor" | "coverage" | "graphify-out" | ".pytest_cache"
    )
}

fn is_code_ext(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" | "py" | "ps1" | "psm1"
            | "go" | "rs" | "cs" | "java" | "kt" | "cpp" | "c" | "h" | "hpp" | "md"
    )
}

fn symbol_regex_set() -> &'static RegexSet {
    static RXS: OnceLock<RegexSet> = OnceLock::new();
    RXS.get_or_init(|| {
        RegexSet::new([
            r"^\s*(export\s+)?(async\s+)?function\s+([A-Za-z0-9_$]+)\s*\([^)]*\)",
            r"^\s*(export\s+)?(default\s+)?(abstract\s+)?(class|interface|type|enum|struct|trait)\s+([A-Za-z0-9_$]+)",
            r"^\s*(export\s+)?const\s+([A-Za-z0-9_$]+)\s*(?::[^=]+)?=\s*(async\s+)?(\([^)]*\)|[A-Za-z0-9_$]+)(?:\s*:\s*[^=>{]+)?\s*=>",
            r"^\s*(async\s+)?def\s+([A-Za-z0-9_]+)\s*\([^)]*\)",
            r"^\s*function\s+([A-Za-z0-9_-]+)\s*(\([^)]*\))?",
            r"(?i)^\s*param\s*\(",
            r"^\s*(pub(?:\([^)]*\))?\s+)?(async\s+)?fn\s+([A-Za-z0-9_]+)",
            r"^\s*func\s+(\([^)]+\)\s*)?([A-Za-z0-9_]+)\s*\(",
            r"^\s*(public|private|protected|internal)\s+(static\s+)?(async\s+)?[A-Za-z0-9_<>\[\]\?]+\s+([A-Za-z0-9_]+)\s*\(",
            r"^\s*#{1,3}\s+.+",
        ])
        .unwrap()
    })
}

fn matches_symbol(line: &str) -> bool {
    symbol_regex_set().is_match(line)
}

fn cap_output_bytes(s: &str, max_bytes: usize) -> String {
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

fn slice_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

pub fn extract_skeleton(path: &Path, max_lines: usize, max_bytes: usize) -> String {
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
    let line_count = text.lines().count();
    let mut out = vec![format!("=== SKELETON: {} ({} lines) ===", path.display(), line_count)];
    let mut count = 0usize;
    for (idx, line) in text.lines().enumerate() {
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
        for (idx, line) in text.lines().take(15).enumerate() {
            out.push(format!("L{}: {}", idx + 1, slice_chars(line.trim_end(), 100)));
        }
    }
    cap_output_bytes(&out.join("\n"), max_bytes)
}

pub fn build_repo_map(root_dir: &Path, max_files: usize, max_bytes: usize) -> String {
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

    let rows: Vec<String> = files
        .par_iter()
        .filter_map(|f| {
            let meta = fs::metadata(f).ok()?;
            if meta.len() > 512 * 1024 {
                return None;
            }
            let text = fs::read_to_string(f).ok()?;
            let line_count = text.lines().count();
            let mut syms = Vec::with_capacity(6);
            for (idx, l) in text.lines().enumerate() {
                if syms.len() >= 6 {
                    break;
                }
                if matches_symbol(l) {
                    syms.push(format!("L{}:{}", idx + 1, slice_chars(l.trim(), 60)));
                }
            }
            let rel = f
                .strip_prefix(root_dir)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| f.to_string_lossy().into_owned());
            if syms.is_empty() {
                Some(format!("{rel} ({line_count}L)"))
            } else {
                Some(format!("{rel} ({line_count}L) -> {}", syms.join(" | ")))
            }
        })
        .collect();

    let mut blocks = Vec::with_capacity(rows.len() + 1);
    blocks.push(format!("=== REPOMAP: {} ({} files) ===", root_dir.display(), files.len()));
    blocks.extend(rows);
    cap_output_bytes(&blocks.join("\n"), max_bytes)
}

pub fn parallel_search(root_dir: &Path, pattern: &str, max_matches: usize, max_bytes: usize) -> String {
    if !root_dir.exists() {
        return format!("Directory not found: {}", root_dir.display());
    }
    let rx = match RegexBuilder::new(pattern).case_insensitive(true).build() {
        Ok(r) => r,
        Err(e) => return format!("Invalid regex pattern: {e}"),
    };
    let whole_bytes_rx = if !pattern.contains('$') {
        regex::bytes::RegexBuilder::new(pattern)
            .case_insensitive(true)
            .multi_line(true)
            .unicode(false)
            .build()
            .ok()
    } else {
        None
    };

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
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect();

    let mut matches: Vec<String> = files
        .par_iter()
        .flat_map_iter(|f| {
            let mut local = Vec::new();
            let Ok(meta) = fs::metadata(f) else { return local; };
            if meta.len() > 2 * 1024 * 1024 {
                return local;
            }
            let Ok(bytes) = fs::read(f) else { return local; };
            if bytes[..bytes.len().min(512)].contains(&0) {
                return local; // binary file
            }
            if let Some(ref brx) = whole_bytes_rx {
                if !brx.is_match(&bytes) {
                    return local;
                }
            }
            let text = String::from_utf8_lossy(&bytes);
            if whole_bytes_rx.is_none() && !rx.is_match(&text) && !pattern.contains('^') && !pattern.contains('$') {
                return local;
            }
            let rel = f
                .strip_prefix(root_dir)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| f.to_string_lossy().replace('\\', "/"));
            for (idx, clean) in text.lines().enumerate() {
                if rx.is_match(clean) {
                    local.push(format!("{rel}:{}: {}", idx + 1, slice_chars(clean.trim(), 140)));
                    if local.len() >= 15 {
                        break;
                    }
                }
            }
            local
        })
        .collect();

    matches.sort();
    let total = matches.len();
    matches.truncate(max_matches);
    if matches.is_empty() {
        return "(no matches)".into();
    }
    let header = format!("=== SEARCH \"{pattern}\" in {} ({total} match(es), showing {}) ===", root_dir.display(), matches.len());
    let mut out = Vec::with_capacity(matches.len() + 1);
    out.push(header);
    out.extend(matches);
    cap_output_bytes(&out.join("\n"), max_bytes)
}

fn positional_args(args: &[String], value_flags: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if value_flags.iter().any(|f| a == f) {
            skip_next = true;
            continue;
        }
        if a.starts_with("--") {
            continue;
        }
        out.push(a.clone());
    }
    out
}

pub fn dispatch_macro(sub: &str, args: &[String]) {
    let max_bytes = arg_val(args, "--max-bytes")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(MAX_LOCAL_OUTPUT_BYTES);
    match sub {
        "skeleton" => {
            let max_lines = arg_val(args, "--max-lines")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(60);
            let mut files = Vec::new();
            if let Some(f) = arg_val(args, "--file") {
                files.push(f);
            }
            files.extend(positional_args(args, &["--file", "--max-lines", "--max-bytes"]));
            if files.len() <= 1 {
                let file = files.into_iter().next().unwrap_or_default();
                println!("{}", extract_skeleton(Path::new(&file), max_lines, max_bytes));
            } else {
                let parts: Vec<String> = files
                    .par_iter()
                    .map(|f| extract_skeleton(Path::new(f), max_lines, max_bytes))
                    .collect();
                println!("{}", cap_output_bytes(&parts.join("\n\n"), max_bytes));
            }
        }
        "repomap" => {
            let dir = arg_val(args, "--dir")
                .or_else(|| positional_args(args, &["--dir", "--max-files", "--max-bytes"]).into_iter().next())
                .unwrap_or_else(|| ".".into());
            let max_files = arg_val(args, "--max-files")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(40);
            println!("{}", build_repo_map(Path::new(&dir), max_files, max_bytes));
        }
        "search" => {
            let dir = arg_val(args, "--dir").unwrap_or_else(|| ".".into());
            let pattern = arg_val(args, "--pattern").unwrap_or_default();
            let max_matches = arg_val(args, "--max-matches")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(60);
            println!("{}", parallel_search(Path::new(&dir), &pattern, max_matches, max_bytes));
        }
        _ => {
            eprintln!("Usage: jstack-fast macro <skeleton|repomap|search> [options]");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn skeleton_line_count_ignores_trailing_newline() {
        let dir = std::env::temp_dir().join(format!(
            "jstack-fast-skel-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.rs");
        {
            let mut f = fs::File::create(&path).unwrap();
            writeln!(f, "fn alpha() {{}}").unwrap();
            writeln!(f, "fn beta() {{}}").unwrap();
        }
        let skel = extract_skeleton(&path, 40, 4096);
        let _ = fs::remove_dir_all(&dir);
        assert!(
            skel.contains("(2 lines)"),
            "trailing newline must not inflate line count: {skel}"
        );
    }
}
