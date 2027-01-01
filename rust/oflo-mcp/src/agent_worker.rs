use crate::llm_client::{normalize_reasoning_effort, LlmRequest, LocalLlmClient};
use crate::telemetry_emit::TelemetryEmitter;
use crate::zero_llm::{
    apply_text_patches, build_kv_bounded_cue_hints, canonicalize_deepest_ancestor,
    cap_text_to_token_budget, find_graphify_root, is_sensitive_write_path, parse_json_object_loose,
    to_repo_rel_path, write_file_atomic, TextPatch,
};
use chrono::Utc;
use oflo_core::{
    CueTier, GraphCueReader, ModelCapabilityProfile, ModelPricingService, OfloConfigStore,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

const MAX_INPROCESS_HOPS: usize = 3;
const MAX_READ_SLICE_LINES: usize = 120;
const MAX_READ_SLICE_BYTES: usize = 8192;

/// Computes the worker Graphify cue token cap: `<= min(600, (0.12 * effective_kv_tokens) as usize)`.
pub(crate) fn agent_kv_cue_budget(effective_kv_tokens: usize) -> usize {
    600usize.min(((effective_kv_tokens as f64) * 0.12) as usize)
}

/// Builds a KV-bounded Graphify cue header covering `owns[]` and optional `prompt` keywords.
pub(crate) fn build_agent_graph_header(
    workspace: &Path,
    owns: &[String],
    prompt: &str,
    effective_kv_tokens: usize,
) -> String {
    let budget = agent_kv_cue_budget(effective_kv_tokens);
    build_kv_bounded_cue_hints(workspace, owns, prompt, budget)
}

fn resolve_safe_read_path(workspace: &Path, read_roots: &[String], raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || is_sensitive_write_path(trimmed) {
        return None;
    }
    let p = PathBuf::from(trimmed);
    if p.components().any(|c| matches!(c, Component::ParentDir)) {
        return None;
    }
    let candidate = if p.is_absolute() {
        p
    } else {
        workspace.join(p)
    };
    if is_sensitive_write_path(&candidate.to_string_lossy()) || !candidate.is_file() {
        return None;
    }
    let canon_file = fs::canonicalize(&candidate).ok()?;
    if let Ok(canon_ws) = fs::canonicalize(workspace) {
        if canon_file.starts_with(&canon_ws) {
            return Some(canon_file);
        }
    }
    for root in read_roots {
        if let Ok(canon_root) = fs::canonicalize(root) {
            if canon_file.starts_with(&canon_root) {
                return Some(canon_file);
            }
        }
    }
    None
}

/// Serves an in-process Graphify / bounded file-slice tool request emitted by a local agent
/// (`graph_lookup`, `graph_query`, `read_slice`) in `<1 ms` with zero cloud tokens.
pub(crate) fn execute_inprocess_tool(
    workspace: &Path,
    read_roots: &[String],
    tool_obj: &Value,
    max_result_tokens: usize,
) -> Option<(String, String)> {
    let tool = tool_obj
        .get("tool")
        .and_then(Value::as_str)?
        .trim()
        .to_ascii_lowercase();
    let graph_root = find_graphify_root(workspace);

    match tool.as_str() {
        "graph_lookup" => {
            let target = tool_obj
                .get("target")
                .or_else(|| tool_obj.get("file"))
                .or_else(|| tool_obj.get("path"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if target.is_empty() {
                return Some((tool, "graph_lookup: missing 'target'".into()));
            }
            let Ok(reader) = GraphCueReader::open(&graph_root) else {
                return Some((tool, "graph_lookup: cues.gidx unavailable in workspace.".into()));
            };
            let rel = to_repo_rel_path(&graph_root, target);
            let out = if let Some(rec) = reader.lookup_file(&rel) {
                GraphCueReader::format_cue_card(&rec, CueTier::EmitFull)
            } else {
                let hits = reader.query_tokens(target, 3);
                if hits.is_empty() {
                    format!("graph_lookup: no entry matching '{target}'.")
                } else {
                    hits.iter()
                        .map(|h| GraphCueReader::format_cue_card(&h.record, CueTier::EmitCompact))
                        .collect::<Vec<_>>()
                        .join("\n")
                }
            };
            Some((tool, cap_text_to_token_budget(&out, max_result_tokens)))
        }
        "graph_query" => {
            let query = tool_obj
                .get("query")
                .or_else(|| tool_obj.get("target"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if query.is_empty() {
                return Some((tool, "graph_query: missing 'query'".into()));
            }
            let Ok(reader) = GraphCueReader::open(&graph_root) else {
                return Some((tool, "graph_query: cues.gidx unavailable in workspace.".into()));
            };
            let hits = reader.query_tokens(query, 5);
            let out = if hits.is_empty() {
                format!("graph_query: no matches for '{query}'.")
            } else {
                hits.iter()
                    .map(|h| GraphCueReader::format_cue_card(&h.record, CueTier::EmitCompact))
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            Some((tool, cap_text_to_token_budget(&out, max_result_tokens)))
        }
        "read_slice" => {
            let file = tool_obj
                .get("file")
                .or_else(|| tool_obj.get("path"))
                .or_else(|| tool_obj.get("target"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let start = tool_obj
                .get("start")
                .or_else(|| tool_obj.get("startLine"))
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .max(1) as usize;
            let end_req = tool_obj
                .get("end")
                .or_else(|| tool_obj.get("endLine"))
                .and_then(Value::as_u64)
                .unwrap_or((start + 60) as u64) as usize;
            let end = end_req
                .max(start)
                .min(start.saturating_add(MAX_READ_SLICE_LINES - 1));
            let Some(abs_path) = resolve_safe_read_path(workspace, read_roots, file) else {
                return Some((
                    tool,
                    format!("read_slice: file not found or outside workspace/readRoots: {file}"),
                ));
            };
            let Ok(raw) = fs::read_to_string(&abs_path) else {
                return Some((tool, format!("read_slice: failed reading {file}")));
            };
            let lines: Vec<&str> = raw.lines().collect();
            if lines.is_empty() {
                return Some((tool, format!("=== {file} (empty file) ===")));
            }
            let s = start.min(lines.len());
            let e = end.min(lines.len());
            let mut body = format!("=== {file} L{s}-L{e} of {} ===\n", lines.len());
            for (idx, line) in lines[s - 1..e].iter().enumerate() {
                let row = format!("{}: {line}\n", s + idx);
                if body.len() + row.len() > MAX_READ_SLICE_BYTES {
                    body.push_str("...(slice byte cap reached)\n");
                    break;
                }
                body.push_str(&row);
            }
            Some((tool, cap_text_to_token_budget(&body, max_result_tokens)))
        }
        _ => None,
    }
}

fn normalized_rel_within_workspace(canon_ws: &Path, canon_path: &Path) -> Option<String> {
    let rel = canon_path.strip_prefix(canon_ws).ok()?;
    let norm = rel
        .to_string_lossy()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .trim_end_matches('/')
        .to_ascii_lowercase();
    Some(norm)
}

fn path_is_within_owns(workspace: &Path, owns: &[String], candidate: &Path) -> bool {
    let Ok(canon_ws) = fs::canonicalize(workspace) else {
        return false;
    };
    let Some(canon_cand) = canonicalize_deepest_ancestor(candidate) else {
        return false;
    };
    if !canon_cand.starts_with(&canon_ws) {
        return false;
    }
    if owns.is_empty() {
        return true;
    }
    let Some(norm_cand) = normalized_rel_within_workspace(&canon_ws, &canon_cand) else {
        return false;
    };
    for own in owns {
        let own_clean = own
            .trim()
            .trim_end_matches('*')
            .trim_end_matches(['/', '\\']);
        if own_clean.is_empty() {
            continue;
        }
        let own_p = Path::new(own_clean);
        if own_p.components().any(|c| matches!(c, Component::ParentDir)) {
            continue;
        }
        let own_full = if own_p.is_absolute() {
            own_p.to_path_buf()
        } else {
            canon_ws.join(own_p)
        };
        let Some(canon_own) = canonicalize_deepest_ancestor(&own_full) else {
            continue;
        };
        if !canon_own.starts_with(&canon_ws) {
            continue;
        }
        let Some(norm_own) = normalized_rel_within_workspace(&canon_ws, &canon_own) else {
            continue;
        };
        if norm_own.is_empty()
            || norm_cand == norm_own
            || norm_cand.starts_with(&format!("{norm_own}/"))
        {
            return true;
        }
    }
    false
}

/// Applies edits returned by the local agent, supporting both exact text patches on existing files
/// AND clean new-file creation (when file does not exist yet or `target` is empty / `"entire file"`).
pub(crate) fn apply_agent_edits(
    workspace: &Path,
    owns: &[String],
    parsed: &Value,
) -> Vec<String> {
    let mut files_changed = Vec::new();
    let Some(edits) = parsed.get("edits").and_then(Value::as_array) else {
        return files_changed;
    };
    let Ok(canon_ws) = fs::canonicalize(workspace) else {
        return files_changed;
    };
    for e in edits {
        let Some(ep) = e.get("path").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if ep.is_empty() {
            continue;
        }
        let tgt = e.get("target").and_then(Value::as_str).unwrap_or("");
        let Some(rep) = e.get("replacement").and_then(Value::as_str) else {
            continue;
        };
        let p = PathBuf::from(ep);
        if p.components().any(|c| matches!(c, Component::ParentDir)) {
            continue;
        }
        let full = if p.is_absolute() {
            p
        } else {
            canon_ws.join(p)
        };
        if is_sensitive_write_path(&full.to_string_lossy()) {
            continue;
        }
        let Some(resolved_full) = canonicalize_deepest_ancestor(&full) else {
            continue;
        };
        if !resolved_full.starts_with(&canon_ws)
            || is_sensitive_write_path(&resolved_full.to_string_lossy())
        {
            continue;
        }
        if !path_is_within_owns(&canon_ws, owns, &resolved_full) {
            continue;
        }
        let trimmed_tgt = tgt.trim();
        let is_full_write = !resolved_full.is_file()
            || trimmed_tgt.is_empty()
            || trimmed_tgt.eq_ignore_ascii_case("entire file")
            || trimmed_tgt.eq_ignore_ascii_case("__new_file__");

        if is_full_write {
            if let Some(parent) = resolved_full.parent() {
                if fs::create_dir_all(parent).is_err() {
                    continue;
                }
            }
            if write_file_atomic(&resolved_full, rep).is_ok() {
                files_changed.push(ep.to_string());
            }
        } else if let Ok(orig) = fs::read_to_string(&resolved_full) {
            let applied = apply_text_patches(
                &orig,
                &[TextPatch {
                    target: tgt.to_string(),
                    replacement: rep.to_string(),
                }],
                false,
            );
            if applied.ok && write_file_atomic(&resolved_full, &applied.content).is_ok() {
                files_changed.push(ep.to_string());
            }
        }
    }
    files_changed
}

/// Selects the `reasoning_effort` hint for a local agent hop, distinguishing routine extraction
/// tasks (`"low"`) from deeper multi-file research/debugging (`"medium"` / `"high"`).
pub(crate) fn select_agent_reasoning_effort(
    prompt: &str,
    owns: &[String],
    hop: usize,
    explicit: Option<&str>,
) -> &'static str {
    if let Some(eff) = explicit.and_then(normalize_reasoning_effort) {
        return eff;
    }
    let lower = prompt.to_ascii_lowercase();
    const DEEP_RESEARCH_CUES: &[&str] = &[
        "root cause",
        "root-cause",
        "investigate",
        "diagnose",
        "debug",
        "deadlock",
        "race condition",
        "architect",
        "refactor",
        "security audit",
        "research",
        "deep dive",
        "regression",
        "benchmark",
        "optimize",
        "compare",
        "verify",
    ];
    const ROUTINE_EXTRACTION_CUES: &[&str] = &[
        "extract",
        "list all",
        "list the",
        "summarize",
        "summary",
        "find symbol",
        "grep",
        "locate",
        "one short line",
        "briefly",
        "just the answer",
        "no explanation",
    ];

    let is_deep = DEEP_RESEARCH_CUES.iter().any(|c| lower.contains(c));
    let is_routine = ROUTINE_EXTRACTION_CUES.iter().any(|c| lower.contains(c));

    if is_deep {
        if hop >= 1 || owns.len() >= 3 {
            "high"
        } else {
            "medium"
        }
    } else if is_routine && owns.len() <= 2 && hop == 0 {
        "low"
    } else if hop >= 1 || owns.len() >= 3 {
        "medium"
    } else {
        "low"
    }
}

/// Computes a bounded `num_predict` token budget matching the selected reasoning effort tier.
pub(crate) fn select_agent_num_predict(effort: &str, explicit_max: Option<u64>) -> u64 {
    if let Some(m) = explicit_max.filter(|&v| v >= 256) {
        return m.min(16_384);
    }
    match effort {
        "off" | "low" => 2048,
        "high" => 6144,
        _ => 4096,
    }
}

/// Lightweight native Rust worker invoked by `oflo-mcp agent-worker --job-file <path>`.
/// Injects KV-bounded Graphify associative cues, supports a bounded 3-hop in-process tool loop
/// (`graph_lookup`, `graph_query`, `read_slice`), applies patches or creates new files inside
/// owned workspace paths, and updates `<jobId>.json` atomically.
pub async fn run_worker(args: &[String]) -> i32 {
    let mut job_file: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--job-file" && i + 1 < args.len() {
            job_file = Some(PathBuf::from(&args[i + 1]));
            break;
        } else if let Some(rest) = args[i].strip_prefix("--job-file=") {
            job_file = Some(PathBuf::from(rest));
            break;
        }
        i += 1;
    }
    let Some(path) = job_file else {
        eprintln!("agent-worker: --job-file <path> is required");
        return 2;
    };
    let Ok(raw) = fs::read_to_string(&path) else {
        eprintln!("agent-worker: failed to read {}", path.display());
        return 1;
    };
    let Ok(mut state) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) else {
        eprintln!("agent-worker: invalid JSON in {}", path.display());
        return 1;
    };

    let prompt = state
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let workspace = state
        .get("workspace")
        .and_then(Value::as_str)
        .unwrap_or(".")
        .to_string();
    let name = state
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("local-agent")
        .to_string();
    let owns: Vec<String> = state
        .get("owns")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    let read_roots: Vec<String> = state
        .get("readRoots")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    let explicit_effort: Option<String> = state
        .get("reasoningEffort")
        .or_else(|| state.get("reasoning_effort"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let explicit_max_tokens: Option<u64> = state
        .get("maxTokens")
        .or_else(|| state.get("max_tokens"))
        .and_then(Value::as_u64);

    update_job_state(&path, &mut state, "running", 1, "running local LLM", "", "");

    let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
    let pricing = Arc::new(ModelPricingService::new(store.state_dir()));
    let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing));
    let llm = LocalLlmClient::new(Arc::clone(&store), telemetry);

    let cfg = store.load();
    let profile = ModelCapabilityProfile::from_config(&cfg.active_model, &cfg.slots, None);
    let effective_kv = profile.effective_kv_tokens as usize;
    let ws_path = PathBuf::from(&workspace);

    let graph_header = build_agent_graph_header(&ws_path, &owns, &prompt, effective_kv);
    let graph_section = if graph_header.is_empty() {
        String::new()
    } else {
        format!("\n\n{graph_header}")
    };

    let context_files: Vec<String> = owns
        .iter()
        .map(|o| {
            let p = PathBuf::from(o);
            if p.is_absolute() {
                p
            } else {
                ws_path.join(p)
            }
        })
        .filter(|p| p.is_file())
        .map(|p| p.to_string_lossy().into_owned())
        .collect();

    let sys_prompt = "You are an autonomous local engineering agent with in-process Graphify graph tools.\n\
Before your final answer, you may optionally request up to 3 fast local tool lookups by outputting ONLY a single JSON object:\n\
- {\"tool\":\"graph_lookup\",\"target\":\"relative/path_or_symbol\"}\n\
- {\"tool\":\"graph_query\",\"query\":\"keywords\"}\n\
- {\"tool\":\"read_slice\",\"file\":\"relative/path\",\"start\":1,\"end\":80}\n\
When ready to finish, output ONLY a compact, verified answer or strict JSON edits (no scratchpad or filler): \
{\"edits\":[{\"path\":\"...\",\"target\":\"exact verbatim text or 'entire file' for new files\",\"replacement\":\"...\"}]}.";

    let mut conversation = format!(
        "Workspace: {workspace}\nRole: {name}\nOwns: {:?}{graph_section}\n\nTask:\n{prompt}",
        owns
    );

    let hop_result_budget = agent_kv_cue_budget(effective_kv).max(200);
    let mut final_text = String::new();
    let mut step = 1usize;

    for hop in 0..=MAX_INPROCESS_HOPS {
        step = hop + 1;
        let hop_effort = select_agent_reasoning_effort(
            &prompt,
            &owns,
            hop,
            explicit_effort.as_deref(),
        );
        let hop_num_predict = select_agent_num_predict(hop_effort, explicit_max_tokens);
        if let Some(m) = state.as_object_mut() {
            m.insert("reasoningEffort".into(), json!(hop_effort));
        }
        let res = llm
            .run_with_reasoning_effort(
                LlmRequest {
                    mode: "local-agent".into(),
                    prompt: conversation.clone(),
                    system_prompt: sys_prompt.into(),
                    files: if hop == 0 {
                        context_files.clone()
                    } else {
                        Vec::new()
                    },
                    summary: format!("Agent: {name} (step {step})"),
                    workspace_hint: workspace.clone(),
                    num_predict: hop_num_predict,
                    timeout_ms: 60_000,
                },
                Some(hop_effort),
            )
            .await;

        if res.is_error {
            update_job_state(&path, &mut state, "error", step, "llm_error", "", &res.text);
            return 1;
        }

        if hop < MAX_INPROCESS_HOPS {
            if let Some(parsed) = parse_json_object_loose(&res.text) {
                if parsed.get("edits").is_none() {
                    if let Some((tool_name, tool_output)) =
                        execute_inprocess_tool(&ws_path, &read_roots, &parsed, hop_result_budget)
                    {
                        update_job_state(
                            &path,
                            &mut state,
                            "running",
                            step,
                            &format!("in-process tool: {tool_name}"),
                            "",
                            "",
                        );
                        conversation.push_str(&format!(
                            "\n\n=== TOOL RESULT ({tool_name}, 0-LLM) ===\n{tool_output}\n\nContinue with the next tool lookup or return your final answer/edits JSON."
                        ));
                        continue;
                    }
                }
            }
        }

        final_text = res.text;
        break;
    }

    let files_changed = if let Some(parsed) = parse_json_object_loose(&final_text) {
        apply_agent_edits(&ws_path, &owns, &parsed)
    } else {
        Vec::new()
    };

    if let Some(m) = state.as_object_mut() {
        m.insert("filesChanged".into(), json!(files_changed));
    }
    update_job_state(&path, &mut state, "done", step, "completed", &final_text, "");
    0
}

fn update_job_state(
    path: &Path,
    state: &mut Value,
    status: &str,
    step: usize,
    last_action: &str,
    summary: &str,
    error: &str,
) {
    if let Some(m) = state.as_object_mut() {
        m.insert("status".into(), json!(status));
        m.insert("step".into(), json!(step));
        m.insert("lastAction".into(), json!(last_action));
        if !summary.is_empty() {
            m.insert(
                "summary".into(),
                json!(summary.chars().take(1500).collect::<String>()),
            );
        }
        if !error.is_empty() {
            m.insert("error".into(), json!(error));
        }
        m.insert(
            "updatedAt".into(),
            json!(Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)),
        );
    }
    let _ = write_file_atomic(
        path,
        &(serde_json::to_string_pretty(state).unwrap_or_default() + "\n"),
    );
}

#[cfg(test)]
mod reasoning_effort_tests {
    use super::*;

    #[test]
    fn selects_low_for_routine_extraction_and_scales_up_for_deep_research() {
        let single_own = vec!["src/lib.rs".to_string()];
        let multi_owns = vec![
            "src/a.rs".to_string(),
            "src/b.rs".to_string(),
            "src/c.rs".to_string(),
        ];

        assert_eq!(
            select_agent_reasoning_effort("Extract all public structs", &single_own, 0, None),
            "low"
        );
        assert_eq!(
            select_agent_reasoning_effort("Summarize this file briefly", &single_own, 0, None),
            "low"
        );
        assert_eq!(
            select_agent_reasoning_effort(
                "Investigate the root cause of the scheduler deadlock",
                &single_own,
                0,
                None
            ),
            "medium"
        );
        assert_eq!(
            select_agent_reasoning_effort(
                "Investigate the root cause of the scheduler deadlock",
                &single_own,
                1,
                None
            ),
            "high"
        );
        assert_eq!(
            select_agent_reasoning_effort(
                "Refactor cross-module caching",
                &multi_owns,
                0,
                None
            ),
            "high"
        );
        assert_eq!(
            select_agent_reasoning_effort("Extract all structs", &single_own, 0, Some("high")),
            "high"
        );
    }

    #[test]
    fn num_predict_scales_cleanly_with_effort_and_explicit_cap() {
        assert_eq!(select_agent_num_predict("low", None), 2048);
        assert_eq!(select_agent_num_predict("medium", None), 4096);
        assert_eq!(select_agent_num_predict("high", None), 6144);
        assert_eq!(select_agent_num_predict("low", Some(1024)), 1024);
        assert_eq!(select_agent_num_predict("high", Some(50_000)), 16_384);
    }
}
