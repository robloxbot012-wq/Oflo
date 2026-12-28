use crate::graph_engine::engine::normalize_rel_path;
use crate::graph_engine::models::{
    GraphifySessionDto, PerChatTelemetryDto, TerminalLogDto, TouchedFileInput,
};
use crate::graph_engine::tailer::IncrementalTailer;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::collections::VecDeque;
use std::path::Path;

const MAX_TOUCHED_FILES: usize = 512;
const MAX_JOB_IDS: usize = 128;

#[derive(Debug, Default)]
pub struct ChatTranscriptState {
    pub model_id: String,
    pub current_focus: String,
    pub current_step_title: String,
    pub steps_done: u32,
    pub steps_total: u32,
    pub input_tokens: u64,
    pub cache_read_tokens: u64,
    pub output_tokens: u64,
    pub turns: u32,
    pub local_aide_calls: u32,
    pub cloud_subagent_calls: u32,
    pub compressed_outputs: u32,
    pub last_activity_utc: String,
    pub touched_files: FxHashMap<String, &'static str>,
    pub referenced_job_ids: FxHashSet<String>,
    pub logs: VecDeque<TerminalLogDto>,
    dirty: bool,
    cached_touched_files: Vec<TouchedFileInput>,
    cached_job_ids: Vec<String>,
    cached_session_logs: Vec<TerminalLogDto>,
}

impl ChatTranscriptState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn ingest_transcript_file(
        &mut self,
        tailer: &mut IncrementalTailer,
        path: &Path,
        chat_id: &str,
        host: &str,
        max_logs: usize,
    ) {
        let (lines, was_reset) = tailer.read_new_lines(path, 2 * 1024 * 1024);
        if was_reset {
            self.reset();
            self.dirty = true;
        }
        if !lines.is_empty() {
            for line in lines {
                let Ok(v) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                self.ingest_entry(&v, chat_id, host, max_logs);
            }
            self.dirty = true;
        }
        if self.dirty {
            self.rebuild_caches();
            self.dirty = false;
        }
    }

    fn rebuild_caches(&mut self) {
        let mut touched_files: Vec<TouchedFileInput> = self
            .touched_files
            .iter()
            .map(|(p, k)| TouchedFileInput {
                path: p.clone(),
                kind: (*k).to_string(),
            })
            .collect();
        touched_files.sort_by(|a, b| a.path.cmp(&b.path));
        self.cached_touched_files = touched_files;

        let mut job_ids: Vec<String> = self.referenced_job_ids.iter().cloned().collect();
        job_ids.sort();
        self.cached_job_ids = job_ids;

        self.cached_session_logs = self.logs.iter().cloned().collect();
    }

    fn ingest_entry(&mut self, v: &Value, chat_id: &str, host: &str, max_logs: usize) {
        let kind = v.get("type").and_then(Value::as_str).unwrap_or("");
        let ts = v
            .get("created_at")
            .or_else(|| v.get("timestamp"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !ts.is_empty() {
            self.last_activity_utc = ts.to_string();
        }
        let hhmmss = extract_hhmmss(ts);

        match kind {
            "PLANNER_RESPONSE" => {
                self.turns = self.turns.saturating_add(1);
                if let Some(m) = v.get("model").and_then(Value::as_str) {
                    if !m.is_empty() {
                        self.model_id = m.to_string();
                    }
                }
                let in_tok = v.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                let cache_tok = v
                    .get("cache_read_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let out_tok = v.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
                self.input_tokens = self.input_tokens.saturating_add(in_tok);
                self.cache_read_tokens = self.cache_read_tokens.saturating_add(cache_tok);
                self.output_tokens = self.output_tokens.saturating_add(out_tok);

                if let Some(calls) = v.get("tool_calls").and_then(Value::as_array) {
                    for tc in calls {
                        self.ingest_tool_call(tc, ts, &hhmmss, chat_id, host, max_logs);
                    }
                } else if out_tok > 0 {
                    push_bounded_log(
                        &mut self.logs,
                        TerminalLogDto {
                            ts_utc: ts.to_string(),
                            hhmmss,
                            tier: "CLOUD".to_string(),
                            actor: short_model(&self.model_id),
                            action: "response".to_string(),
                            target: short_id(chat_id),
                            detail: format!("in:{in_tok} cache:{cache_tok} out:{out_tok}"),
                            severity: "normal".to_string(),
                            host: host.to_string(),
                            chat_id: chat_id.to_string(),
                            caller_model: self.model_id.clone(),
                        },
                        max_logs,
                    );
                }
            }
            "GENERIC" => {
                if let Some(content) = v.get("content").and_then(Value::as_str) {
                    if content.contains("[Compressed by local-aide")
                        || content.contains("[Deterministic distill")
                    {
                        self.compressed_outputs = self.compressed_outputs.saturating_add(1);
                        push_bounded_log(
                            &mut self.logs,
                            TerminalLogDto {
                                ts_utc: ts.to_string(),
                                hhmmss,
                                tier: "0-LLM".to_string(),
                                actor: "distill".to_string(),
                                action: "compress".to_string(),
                                target: short_id(chat_id),
                                detail: first_bracket_note(content),
                                severity: "normal".to_string(),
                                host: host.to_string(),
                                chat_id: chat_id.to_string(),
                                caller_model: self.model_id.clone(),
                            },
                            max_logs,
                        );
                    }
                    extract_job_ids(content, &mut self.referenced_job_ids);
                }
            }
            _ => {}
        }
    }

    fn ingest_tool_call(
        &mut self,
        tc: &Value,
        ts: &str,
        hhmmss: &str,
        chat_id: &str,
        host: &str,
        max_logs: usize,
    ) {
        let name = tc.get("name").and_then(Value::as_str).unwrap_or("");
        if name.is_empty() {
            return;
        }
        let args = tc.get("args");

        if name == "update_focus" {
            if let Some(f) = args
                .and_then(|a| a.get("focus"))
                .and_then(extract_unquoted_string)
            {
                if !f.is_empty() {
                    self.current_focus = f.clone();
                    push_bounded_log(
                        &mut self.logs,
                        TerminalLogDto {
                            ts_utc: ts.to_string(),
                            hhmmss: hhmmss.to_string(),
                            tier: "CLOUD".to_string(),
                            actor: short_model(&self.model_id),
                            action: "focus".to_string(),
                            target: short_id(chat_id),
                            detail: truncate_str(&f, 72),
                            severity: "accent".to_string(),
                            host: host.to_string(),
                            chat_id: chat_id.to_string(),
                            caller_model: self.model_id.clone(),
                        },
                        max_logs,
                    );
                }
            }
            return;
        }

        if name == "update_steps" {
            if let Some(steps_val) = args.and_then(|a| a.get("steps")) {
                let parsed_steps = parse_steps_value(steps_val);
                if !parsed_steps.is_empty() {
                    self.steps_total = parsed_steps.len() as u32;
                    self.steps_done = parsed_steps
                        .iter()
                        .filter(|(_, st)| st == "done" || st == "skipped")
                        .count() as u32;
                    if let Some((title, _)) =
                        parsed_steps.iter().find(|(_, st)| st == "in_progress")
                    {
                        self.current_step_title = title.clone();
                    }
                }
            }
            return;
        }

        if name == "invoke_subagent" || name == "swarm" {
            self.cloud_subagent_calls = self.cloud_subagent_calls.saturating_add(1);
            let role = args
                .and_then(|a| a.get("Role").or_else(|| a.get("name")))
                .and_then(extract_unquoted_string)
                .unwrap_or_else(|| name.to_string());
            push_bounded_log(
                &mut self.logs,
                TerminalLogDto {
                    ts_utc: ts.to_string(),
                    hhmmss: hhmmss.to_string(),
                    tier: "CLOUD".to_string(),
                    actor: short_model(&self.model_id),
                    action: name.to_string(),
                    target: truncate_str(&role, 36),
                    detail: "spawned subagent".to_string(),
                    severity: "accent".to_string(),
                    host: host.to_string(),
                    chat_id: chat_id.to_string(),
                    caller_model: self.model_id.clone(),
                },
                max_logs,
            );
            return;
        }

        let name_lower = name.to_ascii_lowercase();
        if name_lower.contains("local_analyze")
            || name_lower.contains("local_execute")
            || name_lower.contains("local_agent")
        {
            self.local_aide_calls = self.local_aide_calls.saturating_add(1);
            let mode = args
                .and_then(|a| a.get("mode").or_else(|| a.get("action")))
                .and_then(extract_unquoted_string)
                .unwrap_or_default();
            if let Some(args_obj) = args {
                let touch_kind = if name_lower.contains("local_execute")
                    && matches!(mode.as_str(), "write_file" | "edit_file" | "apply_patch")
                {
                    "edit"
                } else {
                    "read"
                };
                extract_paths_from_args(args_obj, touch_kind, &mut self.touched_files);
                extract_job_ids_from_value(args_obj, &mut self.referenced_job_ids);
            }
            let tier = if matches!(mode.as_str(), "repomap" | "skeleton") {
                "0-LLM"
            } else {
                "LOCAL"
            };
            push_bounded_log(
                &mut self.logs,
                TerminalLogDto {
                    ts_utc: ts.to_string(),
                    hhmmss: hhmmss.to_string(),
                    tier: tier.to_string(),
                    actor: "local-aide".to_string(),
                    action: if mode.is_empty() {
                        name.to_string()
                    } else {
                        mode
                    },
                    target: short_id(chat_id),
                    detail: name.to_string(),
                    severity: "normal".to_string(),
                    host: host.to_string(),
                    chat_id: chat_id.to_string(),
                    caller_model: self.model_id.clone(),
                },
                max_logs,
            );
            return;
        }

        let touch_kind = match name_lower.as_str() {
            "write_file" | "edit_file" | "replace_file_content" | "multi_replace_file_content" => {
                Some("edit")
            }
            "read_file" | "view_file" => Some("read"),
            "grep_search" | "find_by_name" => Some("search"),
            _ => None,
        };
        if let (Some(tk), Some(args_obj)) = (touch_kind, args) {
            extract_paths_from_args(args_obj, tk, &mut self.touched_files);
        }
    }

    pub fn to_dto(
        &self,
        chat_id: &str,
        host: &str,
        graphify_session: Option<GraphifySessionDto>,
    ) -> PerChatTelemetryDto {
        PerChatTelemetryDto {
            chat_id: chat_id.to_string(),
            host: host.to_string(),
            model_id: self.model_id.clone(),
            current_focus: self.current_focus.clone(),
            current_step_title: self.current_step_title.clone(),
            steps_done: self.steps_done,
            steps_total: self.steps_total,
            input_tokens: self.input_tokens,
            cache_read_tokens: self.cache_read_tokens,
            output_tokens: self.output_tokens,
            turns: self.turns,
            local_aide_calls: self.local_aide_calls,
            cloud_subagent_calls: self.cloud_subagent_calls,
            compressed_outputs: self.compressed_outputs,
            last_activity_utc: self.last_activity_utc.clone(),
            touched_files: self.cached_touched_files.clone(),
            graphify_session,
            referenced_job_ids: self.cached_job_ids.clone(),
            session_logs: self.cached_session_logs.clone(),
        }
    }
}

fn extract_paths_from_args(
    args: &Value,
    kind: &'static str,
    out: &mut FxHashMap<String, &'static str>,
) {
    let keys = ["Path", "path", "AbsolutePath", "file_path", "target_file", "dir"];
    for k in keys {
        if let Some(p) = args.get(k).and_then(extract_unquoted_string) {
            record_touched(out, &p, kind);
        }
    }
    if let Some(files_val) = args.get("files") {
        if let Some(arr) = files_val.as_array() {
            for item in arr {
                if let Some(p) = extract_unquoted_string(item) {
                    record_touched(out, &p, kind);
                }
            }
        } else if let Some(s) = files_val.as_str() {
            if let Ok(arr) = serde_json::from_str::<Vec<String>>(s) {
                for p in arr {
                    record_touched(out, &p, kind);
                }
            }
        }
    }
}

fn record_touched(out: &mut FxHashMap<String, &'static str>, raw: &str, kind: &'static str) {
    let norm = normalize_rel_path(raw);
    if norm.is_empty() || norm.len() > 360 {
        return;
    }
    if let Some(cur) = out.get_mut(&norm) {
        if touch_rank(kind) > touch_rank(cur) {
            *cur = kind;
        }
    } else if out.len() < MAX_TOUCHED_FILES {
        out.insert(norm, kind);
    }
}

fn touch_rank(k: &str) -> u8 {
    match k {
        "blocked" => 4,
        "edit" => 3,
        "read" => 2,
        "search" => 1,
        _ => 0,
    }
}

fn extract_unquoted_string(val: &Value) -> Option<String> {
    let raw = val.as_str()?;
    let trimmed = raw.trim();
    if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
        if let Ok(inner) = serde_json::from_str::<String>(trimmed) {
            return Some(inner);
        }
        return Some(trimmed.trim_matches('"').to_string());
    }
    Some(trimmed.to_string())
}

fn parse_steps_value(val: &Value) -> Vec<(String, String)> {
    let owned;
    let arr = if let Some(a) = val.as_array() {
        a
    } else if let Some(s) = val.as_str() {
        match serde_json::from_str::<Vec<Value>>(s) {
            Ok(v) => {
                owned = v;
                &owned
            }
            Err(_) => return Vec::new(),
        }
    } else {
        return Vec::new();
    };

    arr.iter()
        .filter_map(|item| {
            let title = item.get("title")?.as_str()?.to_string();
            let status = item.get("status")?.as_str()?.to_string();
            Some((title, status))
        })
        .collect()
}

fn extract_job_ids_from_value(val: &Value, out: &mut FxHashSet<String>) {
    if out.len() >= MAX_JOB_IDS {
        return;
    }
    match val {
        Value::String(s) => extract_job_ids(s, out),
        Value::Array(arr) => {
            for item in arr {
                if out.len() >= MAX_JOB_IDS {
                    break;
                }
                extract_job_ids_from_value(item, out);
            }
        }
        Value::Object(map) => {
            for v in map.values() {
                if out.len() >= MAX_JOB_IDS {
                    break;
                }
                extract_job_ids_from_value(v, out);
            }
        }
        _ => {}
    }
}

fn extract_job_ids(text: &str, out: &mut FxHashSet<String>) {
    if out.len() >= MAX_JOB_IDS {
        return;
    }
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 6 < bytes.len() {
        if &bytes[i..i + 3] == b"la-" {
            let mut j = i + 3;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'-' || bytes[j] == b'_')
            {
                j += 1;
            }
            if j - i >= 10 && j - i <= 40 {
                if let Ok(s) = std::str::from_utf8(&bytes[i..j]) {
                    if !out.contains(s) && out.len() >= MAX_JOB_IDS {
                        return;
                    }
                    out.insert(s.to_string());
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
}

pub fn extract_hhmmss(ts: &str) -> String {
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(ts.trim()) {
        return dt
            .with_timezone(&chrono::Local)
            .format("%H:%M:%S")
            .to_string();
    }
    if let Some(t_idx) = ts.find('T') {
        if let Some(hhmmss) = ts
            .get(t_idx + 1..)
            .and_then(|rest| rest.get(..8))
            .filter(|s| s.is_ascii())
        {
            return hhmmss.to_string();
        }
    }
    if let Some(hhmmss) = ts.get(11..19).filter(|s| s.is_ascii()) {
        return hhmmss.to_string();
    }
    "--:--:--".to_string()
}

pub fn push_bounded_log(buf: &mut VecDeque<TerminalLogDto>, item: TerminalLogDto, cap: usize) {
    let limit = cap.max(16);
    while buf.len() >= limit {
        buf.pop_front();
    }
    buf.push_back(item);
}

fn short_id(id: &str) -> String {
    id.chars().take(8).collect()
}

fn short_model(model: &str) -> String {
    if model.is_empty() {
        "cloud".to_string()
    } else {
        model.chars().take(18).collect()
    }
}

fn first_bracket_note(content: &str) -> String {
    for pat in ["[Compressed by local-aide", "[Deterministic distill"] {
        if let Some(idx) = content.find(pat) {
            let tail = &content[idx..];
            if let Some(end) = tail.find(']') {
                return truncate_str(&tail[..=end], 84);
            }
        }
    }
    "compressed tool output".to_string()
}

pub fn truncate_str(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_ascii_strings_never_panic_in_slicers() {
        assert_eq!(extract_hhmmss("2026-01-01T12345🚀"), "--:--:--");
        assert_eq!(extract_hhmmss("2026-01-01T🚀12345"), "--:--:--");
        assert_eq!(extract_hhmmss("🚀🚀🚀🚀🚀🚀"), "--:--:--");
        assert_eq!(short_id("🚀🚀🚀abcdefghi"), "🚀🚀🚀abcde");
        assert_eq!(
            short_model("模型名稱測試超級長的字符串超過十八個字元"),
            "模型名稱測試超級長的字符串超過十八個"
        );
    }

    #[test]
    fn touched_files_and_job_ids_enforce_caps_and_recursive_visitor() {
        let mut files = FxHashMap::default();
        for i in 0..(MAX_TOUCHED_FILES + 50) {
            record_touched(&mut files, &format!("src/file_{i}.rs"), "read");
        }
        assert_eq!(files.len(), MAX_TOUCHED_FILES);
        record_touched(&mut files, "src/file_0.rs", "edit");
        assert_eq!(files.get("src/file_0.rs"), Some(&"edit"));

        let mut jobs = FxHashSet::default();
        let nested = serde_json::json!({
            "a": "la-1234567890",
            "b": ["nested la-abcdefghij", {"c": "la-9999999999"}]
        });
        extract_job_ids_from_value(&nested, &mut jobs);
        assert_eq!(jobs.len(), 3);

        for i in 0..(MAX_JOB_IDS + 40) {
            extract_job_ids(&format!("la-jobid_{i:06}"), &mut jobs);
        }
        assert_eq!(jobs.len(), MAX_JOB_IDS);
    }
}
