use crate::llm_client::{LlmRequest, LocalLlmClient};
use crate::telemetry_emit::TelemetryEmitter;
use crate::zero_llm::{
    apply_text_patches, is_sensitive_write_path, parse_json_object_loose, write_file_atomic,
    TextPatch,
};
use chrono::Utc;
use oflo_core::{ModelPricingService, OfloConfigStore};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Lightweight native Rust worker invoked by `oflo-mcp agent-worker --job-file <path>`.
/// Executes a bounded local LLM task, applies optional file edits inside owned workspace paths,
/// and updates `<jobId>.json` atomically.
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

    update_job_state(&path, &mut state, "running", 1, "running local LLM", "", "");

    let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
    let pricing = Arc::new(ModelPricingService::new(store.state_dir()));
    let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing));
    let llm = LocalLlmClient::new(Arc::clone(&store), telemetry);

    let context_files: Vec<String> = owns
        .iter()
        .map(|o| {
            let p = PathBuf::from(o);
            if p.is_absolute() {
                p
            } else {
                Path::new(&workspace).join(p)
            }
        })
        .filter(|p| p.is_file())
        .map(|p| p.to_string_lossy().into_owned())
        .collect();

    let res = llm
        .run(LlmRequest {
            mode: "local-agent".into(),
            prompt: format!(
                "Workspace: {workspace}\nRole: {name}\nTask:\n{prompt}\n\nIf edits are needed, you may include JSON {{\"edits\":[{{\"path\":\"...\",\"target\":\"...\",\"replacement\":\"...\"}}]}}; otherwise provide a concise summary."
            ),
            system_prompt: "You are an autonomous local engineering agent. Execute the task concisely and accurately.".into(),
            files: context_files,
            summary: format!("Agent: {name}"),
            workspace_hint: workspace.clone(),
            num_predict: 4096,
            timeout_ms: 60_000,
        })
        .await;

    if res.is_error {
        update_job_state(&path, &mut state, "error", 1, "llm_error", "", &res.text);
        return 1;
    }

    let mut files_changed = Vec::new();
    if let Some(parsed) = parse_json_object_loose(&res.text) {
        if let Some(edits) = parsed.get("edits").and_then(Value::as_array) {
            for e in edits {
                let Some(ep) = e.get("path").and_then(Value::as_str) else { continue };
                let Some(tgt) = e.get("target").and_then(Value::as_str) else { continue };
                let Some(rep) = e.get("replacement").and_then(Value::as_str) else { continue };
                let full = if Path::new(ep).is_absolute() {
                    PathBuf::from(ep)
                } else {
                    Path::new(&workspace).join(ep)
                };
                if is_sensitive_write_path(&full.to_string_lossy()) || !full.is_file() {
                    continue;
                }
                if let Ok(orig) = fs::read_to_string(&full) {
                    let applied = apply_text_patches(
                        &orig,
                        &[TextPatch {
                            target: tgt.to_string(),
                            replacement: rep.to_string(),
                        }],
                        false,
                    );
                    if applied.ok && write_file_atomic(&full, &applied.content).is_ok() {
                        files_changed.push(ep.to_string());
                    }
                }
            }
        }
    }

    if let Some(m) = state.as_object_mut() {
        m.insert("filesChanged".into(), json!(files_changed));
    }
    update_job_state(&path, &mut state, "done", 1, "completed", &res.text, "");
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
