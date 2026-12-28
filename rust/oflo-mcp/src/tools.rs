use crate::llm_client::{check_training_disabled_reason, LlmRequest, LlmResponse, LocalLlmClient};
use crate::telemetry_emit::{
    detect_caller_chat_id, detect_caller_model, detect_caller_platform, estimate_bpe_tokens,
    new_job_id, TelemetryEmitter, TelemetryParams,
};
use crate::zero_llm::{
    apply_text_patches, assert_safe_git_ref, build_compact_diff_summary, build_kv_bounded_cue_hints,
    build_repo_map, cap_for_op, cap_output_bytes, cap_text_to_token_budget, deterministic_distill,
    extract_skeleton, extract_skeletons_batch, extract_str_arg, find_graphify_root, hide_window,
    is_sensitive_write_path, parse_json_object_loose, read_file_bounded, read_project_guide_topic,
    run_syntax_check, search_directory, select_files_for_investigation, strip_outer_code_fence,
    to_repo_rel_path, write_file_atomic, TextPatch, CAP_READ_SMART, CAP_REPOMAP, CAP_SKELETON,
};
use chrono::Utc;
use oflo_core::{
    classify_task_class, is_destructive_or_force_git, CalibrationStore, CueSurface, CueTier,
    EscalationTracker, FileCueRecord, GraphCueReader, ModelCapabilityProfile, NetTokenGate,
    OfloConfigStore, OscillationDetector, SessionRoiLedger, TaskClass, ToolCallContext,
};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ToolCallOutput {
    pub is_error: bool,
    pub text: String,
    pub op: String,
}

pub fn mcp_tools_schema() -> Value {
    json!([
        {
            "name": "local_analyze",
            "description": "Read-only local qwen4/0-LLM analysis (0 cloud tokens). Modes: prompt|files, read_smart, skeleton, repomap, search, diff, compact, investigate (graphify+files), code_review, graph_cues (alias graph_lookup), project_guide.",
            "annotations": { "readOnlyHint": true },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["prompt", "files", "read_smart", "skeleton", "repomap", "search", "diff", "compact", "investigate", "code_review", "graph_cues", "graph_lookup", "project_guide"],
                        "description": "Analysis mode."
                    },
                    "prompt": { "type": "string", "description": "Question/instruction." },
                    "files": { "type": "array", "items": { "type": "string" }, "description": "File paths." },
                    "dir": { "type": "string", "description": "Target directory." },
                    "pattern": { "type": "string", "description": "Search pattern." },
                    "repoDir": { "type": "string", "description": "Git repo directory." },
                    "staged": { "type": "boolean", "description": "Diff/review staged only." },
                    "text": { "type": "string", "description": "Text to compact." },
                    "goal": { "type": "string", "description": "Goal for compact/investigate." },
                    "query": { "type": "string", "description": "Query for read_smart/investigate/graph_cues." },
                    "topic": { "type": "string", "description": "Topic for project_guide (build|architecture|routing|graphify|safety|evals|all)." },
                    "startLine": { "type": "number", "description": "1-based start line." },
                    "endLine": { "type": "number", "description": "1-based end line." },
                    "maxLines": { "type": "number", "description": "Line cap." },
                    "maxFiles": { "type": "number", "description": "File cap." },
                    "focus": { "type": "string", "description": "Code review focus." },
                    "systemPrompt": { "type": "string", "description": "Extra system instructions." }
                },
                "required": ["mode"]
            }
        },
        {
            "name": "local_execute",
            "description": "Local execution & file edits (0-LLM parsers + exact apply_patch + qwen4). Modes: run_triage, write_file, edit_file, apply_patch, test_fix_loop, git.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["run_triage", "write_file", "edit_file", "apply_patch", "test_fix_loop", "git"],
                        "description": "Execution mode."
                    },
                    "command": { "type": "string", "description": "Shell command." },
                    "cwd": { "type": "string", "description": "Working directory." },
                    "prompt": { "type": "string", "description": "Triage goal." },
                    "path": { "type": "string", "description": "Target file path." },
                    "instruction": { "type": "string", "description": "File write/edit brief." },
                    "contextFiles": { "type": "array", "items": { "type": "string" }, "description": "Reference files." },
                    "overwrite": { "type": "boolean", "description": "Allow overwriting existing file." },
                    "startLine": { "type": "number", "description": "Edit slice start." },
                    "endLine": { "type": "number", "description": "Edit slice end." },
                    "edits": {
                        "type": "array",
                        "description": "Patch specs: {path,target,replacement} (0-LLM) or {path,instruction}.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": { "type": "string" },
                                "target": { "type": "string" },
                                "replacement": { "type": "string" },
                                "instruction": { "type": "string" },
                                "startLine": { "type": "number" },
                                "endLine": { "type": "number" }
                            },
                            "required": ["path"]
                        }
                    },
                    "files": { "type": "array", "items": { "type": "string" }, "description": "Allowed files." },
                    "maxIters": { "type": "number", "description": "Max fix iterations." },
                    "syntaxCheck": { "type": "boolean", "description": "Verify syntax & rollback on error." },
                    "repoDir": { "type": "string", "description": "Git repo path." },
                    "action": { "type": "string", "enum": ["commit_and_push", "commit", "push", "status"], "description": "Git action." },
                    "message": { "type": "string", "description": "Explicit commit message." },
                    "remote": { "type": "string", "description": "Git remote." },
                    "branch": { "type": "string", "description": "Git branch." }
                },
                "required": ["mode"]
            }
        },
        {
            "name": "local_agent",
            "description": "Manage parallel local agents scaled dynamically to live healthy GPU/cluster slots (0 cloud tokens). Actions: start, status, wait (waitMode='any'|'all', <=120s), swarm.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["start", "status", "wait", "swarm"], "description": "Agent action." },
                    "tasks": {
                        "type": "array",
                        "description": "start: parallel agent tasks (dynamically capped by live pooled slots). swarm: one-shot prompts.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string", "description": "Role name." },
                                "prompt": { "type": "string", "description": "Task brief." },
                                "tier": { "type": "string", "enum": ["auto", "fast", "heavy"], "description": "Optional routing tier (auto|fast|heavy)." },
                                "owns": { "type": "array", "items": { "type": "string" }, "description": "Editable paths/globs." },
                                "workspace": { "type": "string", "description": "Workspace root." },
                                "readRoots": { "type": "array", "items": { "type": "string" }, "description": "Extra read-only roots." },
                                "outputPath": { "type": "string", "description": "Path for full deliverable." },
                                "verifyCommand": { "type": "string", "description": "Verify command before finish." },
                                "files": { "type": "array", "items": { "type": "string" }, "description": "swarm files." },
                                "maxSteps": { "type": "number", "description": "Step cap (default 60, max 100)." }
                            },
                            "required": ["prompt"]
                        }
                    },
                    "jobIds": { "type": "array", "items": { "type": "string" }, "description": "Target job IDs." },
                    "timeoutSec": { "type": "number", "description": "Wait seconds (<=120)." },
                    "waitMode": { "type": "string", "enum": ["any", "all"], "description": "Wait for any or all jobs." },
                    "systemPrompt": { "type": "string", "description": "Swarm system prompt." }
                },
                "required": ["action"]
            }
        }
    ])
}

pub enum ResolvedOp {
    Op(String),
    ValidationError(String),
    UnknownTool,
}

pub fn resolve_operation(tool_name: &str, args: &Map<String, Value>) -> ResolvedOp {
    match tool_name {
        "local_analyze" => {
            let mode = args
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if mode.is_empty() {
                return ResolvedOp::ValidationError("local_analyze: mode is required".into());
            }
            match mode.as_str() {
                "prompt" | "files" => ResolvedOp::Op("analyze:prompt".into()),
                "graph_cues" | "graph_lookup" => ResolvedOp::Op("analyze:graph_cues".into()),
                "project_guide" => ResolvedOp::Op("analyze:project_guide".into()),
                "read_smart" | "skeleton" | "repomap" | "search" | "diff" | "compact"
                | "investigate" | "code_review" => ResolvedOp::Op(format!("analyze:{mode}")),
                _ => ResolvedOp::ValidationError(format!("local_analyze: unknown mode '{mode}'")),
            }
        }
        "local_execute" => {
            let mode = args
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if mode.is_empty() {
                return ResolvedOp::ValidationError("local_execute: mode is required".into());
            }
            match mode.as_str() {
                "run_triage" | "write_file" | "edit_file" | "apply_patch" | "test_fix_loop"
                | "git" => ResolvedOp::Op(format!("execute:{mode}")),
                _ => ResolvedOp::ValidationError(format!("local_execute: unknown mode '{mode}'")),
            }
        }
        "local_agent" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if action.is_empty() {
                return ResolvedOp::ValidationError("local_agent: action is required".into());
            }
            match action.as_str() {
                "start" | "status" | "wait" | "swarm" => ResolvedOp::Op(format!("agent:{action}")),
                _ => ResolvedOp::ValidationError(format!("local_agent: unknown action '{action}'")),
            }
        }
        // Legacy aliases
        "local_aide" => ResolvedOp::Op("analyze:prompt".into()),
        "local_skeleton" => ResolvedOp::Op("analyze:skeleton".into()),
        "local_repomap" => ResolvedOp::Op("analyze:repomap".into()),
        "local_search" => ResolvedOp::Op("analyze:search".into()),
        "local_diff" => ResolvedOp::Op("analyze:diff".into()),
        "local_compact" => ResolvedOp::Op("analyze:compact".into()),
        "local_read_smart" => ResolvedOp::Op("analyze:read_smart".into()),
        "local_run_triage" => ResolvedOp::Op("execute:run_triage".into()),
        "local_write_file" => ResolvedOp::Op("execute:write_file".into()),
        "local_edit_file" => ResolvedOp::Op("execute:edit_file".into()),
        "local_git" => ResolvedOp::Op("execute:git".into()),
        "local_swarm" => ResolvedOp::Op("agent:swarm".into()),
        "local_agent_start" => ResolvedOp::Op("agent:start".into()),
        "local_agent_status" => ResolvedOp::Op("agent:status".into()),
        "local_agent_wait" => ResolvedOp::Op("agent:wait".into()),
        _ => ResolvedOp::UnknownTool,
    }
}

pub struct ToolDispatcher {
    store: Arc<OfloConfigStore>,
    telemetry: Arc<TelemetryEmitter>,
    llm: Arc<LocalLlmClient>,
    escalation: EscalationTracker,
    calibration: CalibrationStore,
    oscillation: OscillationDetector,
}

impl ToolDispatcher {
    pub fn new(
        store: Arc<OfloConfigStore>,
        telemetry: Arc<TelemetryEmitter>,
        llm: Arc<LocalLlmClient>,
    ) -> Self {
        let escalation = EscalationTracker::new(store.state_dir());
        let calibration = CalibrationStore::new(store.state_dir());
        let oscillation = OscillationDetector::new(store.state_dir());
        Self {
            store,
            telemetry,
            llm,
            escalation,
            calibration,
            oscillation,
        }
    }

    fn effective_kv_tokens(&self) -> usize {
        let cfg = self.store.load();
        let profile = ModelCapabilityProfile::from_config(&cfg.active_model, &cfg.slots, None);
        profile.effective_kv_tokens as usize
    }

    /// Strictly bounds injected Graphify cue hints to `<= min(900, (0.15 * effective_kv_tokens) as usize)`.
    fn kv_cue_budget(&self) -> usize {
        let kv = self.effective_kv_tokens();
        900usize.min(((kv as f64) * 0.15) as usize)
    }

    fn task_class_for_op(&self, op: &str, args: &Map<String, Value>) -> TaskClass {
        let cfg = self.store.load();
        match op {
            "analyze:read_smart" | "analyze:investigate" | "analyze:search" | "analyze:diff" => {
                TaskClass::ScopedCodeRead
            }
            "analyze:compact" => TaskClass::ContextCompression,
            "analyze:code_review" => TaskClass::SingleFileReview,
            "execute:write_file" | "execute:edit_file" | "execute:apply_patch" => {
                TaskClass::LocalizedVerifiedEdit
            }
            "execute:test_fix_loop" | "execute:run_triage" => TaskClass::TestAndLintLoop,
            "agent:swarm" | "agent:start" => TaskClass::MultiFileRefactor,
            _ => {
                let ctx = ToolCallContext {
                    tool_name: op.to_string(),
                    file_path: {
                        let p = extract_str_arg(args, &["path", "filePath", "file"]);
                        (!p.is_empty()).then_some(p)
                    },
                    command: {
                        let c = extract_str_arg(args, &["command"]);
                        (!c.is_empty()).then_some(c)
                    },
                    prompt_hint: {
                        let q = extract_str_arg(args, &["prompt", "query", "instruction", "goal"]);
                        (!q.is_empty()).then_some(q)
                    },
                    ..Default::default()
                };
                classify_task_class(&ctx, cfg.routing.mode)
            }
        }
    }

    /// Feeds local LLM execution outcomes into `CalibrationStore`, strictly separating
    /// 0-token transport errors (`prompt_tokens == 0 && completion_tokens == 0` or `is_transport_error`)
    /// from genuine model capability failures.
    fn record_calibration_outcome(
        &self,
        op: &str,
        args: &Map<String, Value>,
        res: &LlmResponse,
        succeeded: bool,
    ) {
        let cfg = self.store.load();
        if !cfg.routing.calibration_enabled {
            return;
        }
        let profile = ModelCapabilityProfile::from_config(&cfg.active_model, &cfg.slots, None);
        let class = self.task_class_for_op(op, args);
        let prior_p = profile.prior(class);
        let is_transport =
            res.is_transport_error || (!succeeded && res.prompt_tokens == 0 && res.completion_tokens == 0);
        let realized_saved = if succeeded && !is_transport {
            (res.prompt_tokens as i64 - res.completion_tokens as i64).max(0)
        } else {
            0
        };
        self.calibration.record_outcome(
            &profile.model_fingerprint,
            class,
            prior_p,
            succeeded,
            realized_saved,
            res.prompt_tokens,
            res.completion_tokens,
            is_transport,
        );
    }

    fn record_oscillation_step(
        &self,
        op: &str,
        args: &Map<String, Value>,
        state_content: &str,
        error_signature: Option<&str>,
        lines_changed: usize,
    ) {
        let cfg = self.store.load();
        if !cfg.routing.oscillation_guard_enabled {
            return;
        }
        let caller_harness = detect_caller_platform("");
        let chat_id = detect_caller_chat_id("", &caller_harness);
        let key = {
            let p = extract_str_arg(args, &["path", "filePath", "file", "command"]);
            if p.is_empty() {
                op.to_string()
            } else {
                p.chars().take(160).collect()
            }
        };
        let mut h = Sha256::new();
        h.update(state_content.as_bytes());
        let state_hash = hex::encode(&h.finalize()[..8]);
        let err_sig_trunc = error_signature.map(|s| s.chars().take(160).collect::<String>());
        if self
            .oscillation
            .record_step(
                &chat_id,
                &key,
                &state_hash,
                err_sig_trunc.as_deref(),
                lines_changed,
            )
            .is_some()
            && cfg.routing.auto_escalate_on_failure
        {
            self.escalation.record_local_failure(&chat_id, &key);
        }
    }

    /// Records a local LLM or local agent failure into `EscalationTracker`
    /// (`<stateDir>/routing-escalations.json`) when `config.routing.auto_escalate_on_failure`
    /// is enabled so hooks fail open to Cloud immediately without retry loops.
    fn record_local_failure(&self, op: &str, args: &Map<String, Value>) {
        let cfg = self.store.load();
        if !cfg.routing.auto_escalate_on_failure {
            return;
        }
        let caller_harness = detect_caller_platform("");
        let chat_id = detect_caller_chat_id("", &caller_harness);

        let mut keys: Vec<String> = Vec::new();
        let single_path = extract_str_arg(args, &["path", "filePath", "file"]);
        if !single_path.is_empty() {
            keys.push(single_path);
        }
        for f in str_array(args.get("files")) {
            if !keys.iter().any(|k| k.eq_ignore_ascii_case(&f)) {
                keys.push(f);
            }
        }
        if let Some(edits) = args.get("edits").and_then(Value::as_array) {
            for e in edits {
                if let Some(obj) = e.as_object() {
                    let ep = extract_str_arg(obj, &["path", "filePath", "file"]);
                    if !ep.is_empty() && !keys.iter().any(|k| k.eq_ignore_ascii_case(&ep)) {
                        keys.push(ep);
                    }
                }
            }
        }
        let cmd = extract_str_arg(args, &["command"]);
        if !cmd.is_empty() {
            let truncated: String = cmd.chars().take(160).collect();
            keys.push(truncated);
        }
        if op.starts_with("agent:") {
            if let Some(tasks) = args.get("tasks").and_then(Value::as_array) {
                for t in tasks {
                    if let Some(obj) = t.as_object() {
                        let name = extract_str_arg(obj, &["name"]);
                        if !name.is_empty() {
                            keys.push(name);
                        }
                        for own in str_array(obj.get("owns")) {
                            keys.push(own);
                        }
                    }
                }
            }
            for swarm_key in ["swarm", "invoke_subagent", "local_agent"] {
                keys.push(swarm_key.to_string());
            }
        }
        if keys.is_empty() {
            let dir = extract_str_arg(args, &["repoDir", "dir", "cwd"]);
            if !dir.is_empty() {
                keys.push(dir);
            }
            keys.push(op.to_string());
        }

        for k in keys {
            self.escalation.record_local_failure(&chat_id, &k);
        }
    }

    fn default_workspace() -> String {
        for k in ["WORKSPACE_FOLDER", "CURSOR_WORKSPACE", "CLAUDE_PROJECT_DIR"] {
            if let Ok(v) = env::var(k) {
                if !v.trim().is_empty() {
                    return v.trim().to_string();
                }
            }
        }
        env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| ".".into())
    }

    fn query_live_army_capacity(&self) -> (usize, usize, usize, bool, bool) {
        use std::io::{Read, Write};
        use std::net::{SocketAddr, TcpStream};

        let cfg = self.store.load();
        let cap = cfg.army.sanitized().hard_upper_cap;
        let fallback = (cfg.slots.resolved_count.max(1) as usize).clamp(1, cap);
        let addr: SocketAddr = "127.0.0.1:11434".parse().unwrap();
        if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(120)) {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(150)));
            let _ = stream.set_write_timeout(Some(Duration::from_millis(100)));
            let req = b"GET /internal/cluster/pool-stats HTTP/1.1\r\nHost: 127.0.0.1:11434\r\nConnection: close\r\n\r\n";
            if stream.write_all(req).is_ok() {
                let mut buf = String::new();
                if stream.read_to_string(&mut buf).is_ok() {
                    if let Some((_, body)) = buf.split_once("\r\n\r\n") {
                        if let Ok(v) = serde_json::from_str::<Value>(body.trim()) {
                            let eff = v
                                .get("effectiveMaxParallelAgents")
                                .and_then(Value::as_u64)
                                .map(|n| n as usize);
                            let fast = v
                                .get("fastTierHealthySlots")
                                .and_then(Value::as_u64)
                                .map(|n| n as usize)
                                .unwrap_or(0);
                            let heavy = v
                                .get("heavyTierHealthySlots")
                                .and_then(Value::as_u64)
                                .map(|n| n as usize)
                                .unwrap_or(0);
                            let bp = v
                                .get("anyBackpressure")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let all_shed = v
                                .get("allShed")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            if let Some(n) = eff {
                                return (n.clamp(0, cap), fast, heavy, bp, all_shed);
                            }
                        }
                    }
                }
            }
        }
        (fallback, fallback, fallback, false, false)
    }

    fn max_local_slots(&self) -> usize {
        let (live, _, _, _, all_shed) = self.query_live_army_capacity();
        if all_shed {
            0
        } else {
            live.max(1)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_zero_llm(
        &self,
        mode: &str,
        raw_tokens: i64,
        returned_tokens: i64,
        written_tokens: i64,
        duration_ms: i64,
        in_bytes: usize,
        out_bytes: usize,
        summary: &str,
        workspace_hint: &str,
    ) {
        self.record_zero_llm_with_overhead(
            mode,
            raw_tokens,
            returned_tokens,
            written_tokens,
            duration_ms,
            in_bytes,
            out_bytes,
            summary,
            workspace_hint,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_zero_llm_with_overhead(
        &self,
        mode: &str,
        raw_tokens: i64,
        returned_tokens: i64,
        written_tokens: i64,
        duration_ms: i64,
        in_bytes: usize,
        out_bytes: usize,
        summary: &str,
        workspace_hint: &str,
        plugin_overhead: bool,
    ) {
        self.record_zero_llm_with_status(
            mode,
            raw_tokens,
            returned_tokens,
            written_tokens,
            duration_ms,
            in_bytes,
            out_bytes,
            summary,
            workspace_hint,
            plugin_overhead,
            "done",
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_zero_llm_with_status(
        &self,
        mode: &str,
        raw_tokens: i64,
        returned_tokens: i64,
        written_tokens: i64,
        duration_ms: i64,
        in_bytes: usize,
        out_bytes: usize,
        summary: &str,
        workspace_hint: &str,
        plugin_overhead: bool,
        status: &str,
    ) {
        let ev = self.telemetry.build_event(TelemetryParams {
            job_id: new_job_id(),
            slot: 0,
            target_host: "in-process".into(),
            model: "zero-llm-parser".into(),
            mode: mode.to_string(),
            tier: "zero-llm".into(),
            summary: summary.to_string(),
            prompt_tokens: raw_tokens.max(0),
            completion_tokens: 0,
            raw_prompt_tokens: raw_tokens.max(0),
            cached_kv_tokens: 0,
            unique_context_tokens: raw_tokens.max(0),
            returned_cloud_tokens: returned_tokens.max(0),
            written_tokens: written_tokens.max(0),
            tokens_per_sec: 0.0,
            duration_ms: duration_ms.max(1),
            cache_hit: false,
            status: status.to_string(),
            workspace_hint: workspace_hint.to_string(),
            plugin_overhead,
        });
        self.telemetry
            .persist_finish_event(&ev, &format!("zero-llm:{mode}"), in_bytes, out_bytes);
        if let Some((mon_url, tok)) = self.llm.primary_monitor_endpoint() {
            self.telemetry
                .post_ingest_nonblocking(Some(mon_url), tok, "/ingest/finish", ev);
        }
    }

    pub async fn dispatch(&self, op: &str, args: &Map<String, Value>) -> ToolCallOutput {
        let raw_out = match op {
            "analyze:skeleton" => self.handle_skeleton(args),
            "analyze:repomap" => self.handle_repomap(args),
            "analyze:graph_cues" => self.handle_graph_cues(args),
            "analyze:project_guide" => self.handle_project_guide(args),
            "analyze:read_smart" => self.handle_read_smart(args).await,
            "analyze:search" => self.handle_search(args).await,
            "analyze:diff" => self.handle_diff(args).await,
            "analyze:prompt" => self.handle_prompt(args).await,
            "analyze:compact" => self.handle_compact(args).await,
            "analyze:investigate" => self.handle_investigate(args).await,
            "analyze:code_review" => self.handle_code_review(args).await,
            "execute:apply_patch" => self.handle_apply_patch(args).await,
            "execute:git" => self.handle_git(args).await,
            "execute:run_triage" => self.handle_run_triage(args).await,
            "execute:write_file" => self.handle_write_file(args).await,
            "execute:edit_file" => self.handle_edit_file(args).await,
            "execute:test_fix_loop" => self.handle_test_fix_loop(args).await,
            "agent:start" => self.handle_agent_start(args),
            "agent:status" => self.handle_agent_status(args),
            "agent:wait" => self.handle_agent_wait(args).await,
            "agent:swarm" => self.handle_agent_swarm(args).await,
            _ => ToolCallOutput {
                is_error: true,
                text: format!("Unsupported operation: {op}"),
                op: op.into(),
            },
        };

        let cap = cap_for_op(op);
        let final_text = if !raw_out.is_error
            && env::var("LOCAL_AIDE_DISABLE_POST_COMPRESS").ok().as_deref() != Some("1")
            && raw_out.text.len() > cap
        {
            cap_output_bytes(&raw_out.text, cap)
        } else {
            raw_out.text
        };

        ToolCallOutput {
            is_error: raw_out.is_error,
            text: final_text,
            op: raw_out.op,
        }
    }

    fn handle_graph_cues(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let t0 = Instant::now();
        let mut files = str_array(args.get("files"));
        let single_file = extract_str_arg(args, &["file", "filePath", "path"]);
        if !single_file.is_empty() && !files.iter().any(|f| f == &single_file) {
            files.push(single_file);
        }
        let query = extract_str_arg(args, &["query", "prompt", "goal", "pattern"]);
        let raw_dir = {
            let d = extract_str_arg(args, &["dir", "repoDir"]);
            if !d.is_empty() {
                d
            } else if let Some(first) = files.first() {
                Path::new(first)
                    .parent()
                    .map(|p| p.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(Self::default_workspace)
            } else {
                Self::default_workspace()
            }
        };
        let repo_root = find_graphify_root(Path::new(&raw_dir));
        let max_files = num_usize(args.get("maxFiles"), 5).clamp(1, 10);

        let reader = match GraphCueReader::open(&repo_root) {
            Ok(r) => r,
            Err(e) => {
                return ToolCallOutput {
                    is_error: false,
                    text: format!(
                        "graph_cues: cues.gidx not available under {} ({e}). Run auto-graphify index first.",
                        repo_root.display()
                    ),
                    op: "analyze:graph_cues".into(),
                };
            }
        };

        let mut records: Vec<FileCueRecord> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        for f in &files {
            let rel = to_repo_rel_path(&repo_root, f);
            if let Some(rec) = reader.lookup_file(&rel) {
                if seen.insert(rec.rel_path.clone()) {
                    records.push(rec);
                }
            }
        }
        if records.is_empty() && !query.is_empty() {
            for hit in reader.query_tokens(&query, max_files) {
                if seen.insert(hit.record.rel_path.clone()) {
                    records.push(hit.record);
                }
            }
        } else if records.is_empty() {
            for rec in reader.top_hub_records(max_files) {
                if seen.insert(rec.rel_path.clone()) {
                    records.push(rec);
                }
            }
        }

        if records.is_empty() {
            return ToolCallOutput {
                is_error: false,
                text: format!(
                    "graph_cues: no matching entries in {} for files={:?} query=\"{}\".",
                    repo_root.display(),
                    files,
                    query
                ),
                op: "analyze:graph_cues".into(),
            };
        }

        let mut full_cards = Vec::new();
        let mut compact_cards = Vec::new();
        let mut minimal_cards = Vec::new();
        let mut raw_tokens_total: u32 = 0;

        for rec in &records {
            raw_tokens_total = raw_tokens_total.saturating_add(rec.raw_tokens.max(120));
            full_cards.push(GraphCueReader::format_cue_card(rec, CueTier::EmitFull));
            compact_cards.push(GraphCueReader::format_cue_card(rec, CueTier::EmitCompact));
            minimal_cards.push(GraphCueReader::format_cue_card(rec, CueTier::EmitMinimal));
        }

        let cfg = self.store.load();
        let caller_harness = detect_caller_platform("");
        let chat_id = detect_caller_chat_id("", &caller_harness);
        let ledger = SessionRoiLedger::new(self.store.state_dir(), &chat_id);
        let gate = NetTokenGate::new(cfg.routing.net_token_margin, ledger.current_beta());
        let projected_saved = ((raw_tokens_total as f64) * 0.65) as u32;
        let decision = gate.evaluate_tiers(
            CueSurface::McpInvestigate,
            projected_saved.min(8000),
            &full_cards.join("\n\n"),
            &compact_cards.join("\n"),
            &minimal_cards.join("\n"),
        );
        let _ = ledger.record_decision(&decision);

        let dur_ms = t0.elapsed().as_millis().max(1) as i64;
        let text = if decision.action == CueTier::Suppress {
            format!(
                "graph_cues: suppressed by NetTokenGate ({}) for {} candidate(s).",
                decision.reason,
                records.len()
            )
        } else {
            format!(
                "=== GRAPHIFY CUES (0-LLM, tier={:?}, E[net]=+{} tok) ===\n{}",
                decision.action, decision.expected_net_tokens, decision.payload
            )
        };
        let returned_tok = estimate_bpe_tokens(&text);
        let raw_tok_for_tel = if decision.action == CueTier::Suppress {
            returned_tok
        } else {
            raw_tokens_total as i64
        };
        self.record_zero_llm(
            "graph_cues",
            raw_tok_for_tel,
            returned_tok,
            0,
            dur_ms,
            0,
            text.len(),
            &format!("Graph cues ({} files)", records.len()),
            &repo_root.to_string_lossy(),
        );
        ToolCallOutput {
            is_error: false,
            text,
            op: "analyze:graph_cues".into(),
        }
    }

    fn handle_project_guide(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let t0 = Instant::now();
        let topic = extract_str_arg(args, &["topic", "query", "prompt"]);
        let dir = {
            let d = extract_str_arg(args, &["dir", "repoDir"]);
            if !d.is_empty() {
                PathBuf::from(d)
            } else {
                let ws = PathBuf::from(Self::default_workspace());
                if ws.join("docs").join("PROJECT_GUIDE.md").is_file() {
                    ws
                } else {
                    self.store.resolve_repo_root()
                }
            }
        };
        let text = read_project_guide_topic(&dir, &topic);
        let out_tok = estimate_bpe_tokens(&text);
        // Strictly stamped plugin_overhead = true -> net_cloud_tokens_saved = 0!
        self.record_zero_llm_with_overhead(
            "project_guide",
            out_tok,
            out_tok,
            0,
            t0.elapsed().as_millis().max(1) as i64,
            0,
            text.len(),
            &format!(
                "Project guide ({})",
                if topic.is_empty() { "index" } else { &topic }
            ),
            &dir.to_string_lossy(),
            true,
        );
        ToolCallOutput {
            is_error: false,
            text,
            op: "analyze:project_guide".into(),
        }
    }

    fn handle_skeleton(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let t0 = Instant::now();
        let mut files = str_array(args.get("files"));
        if files.is_empty() {
            let single = extract_str_arg(args, &["filePath", "path"]);
            if !single.is_empty() {
                files.push(single);
            }
        }
        let max_lines = num_usize(args.get("maxLines"), 60).clamp(5, 300);
        let (text, in_bytes, raw_tokens) = extract_skeletons_batch(&files, max_lines, CAP_SKELETON);
        let out_tokens = estimate_bpe_tokens(&text);
        let label = if files.len() == 1 {
            let bn = Path::new(&files[0])
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&files[0]);
            format!("Outlined {bn}")
        } else {
            format!("Outlined {} files", files.len())
        };
        let ws = files
            .first()
            .and_then(|f| Path::new(f).parent())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(Self::default_workspace);
        self.record_zero_llm(
            "skeleton",
            raw_tokens,
            out_tokens,
            0,
            t0.elapsed().as_millis() as i64,
            in_bytes,
            text.len(),
            &label,
            &ws,
        );
        ToolCallOutput {
            is_error: false,
            text,
            op: "analyze:skeleton".into(),
        }
    }

    fn handle_repomap(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let t0 = Instant::now();
        let dir = {
            let d = extract_str_arg(args, &["dir", "repoDir", "path"]);
            if d.is_empty() {
                Self::default_workspace()
            } else {
                d
            }
        };
        let dir_path = Path::new(&dir);
        let label = format!(
            "Mapped {}",
            dir_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&dir)
        );
        if !dir_path.is_dir() {
            let err_text = format!("Directory not found: {}", dir_path.display());
            self.record_zero_llm_with_status(
                "repomap",
                0,
                0,
                0,
                t0.elapsed().as_millis() as i64,
                dir.len(),
                err_text.len(),
                &label,
                &dir,
                false,
                "error",
            );
            return ToolCallOutput {
                is_error: true,
                text: err_text,
                op: "analyze:repomap".into(),
            };
        }
        let max_files = num_usize(args.get("maxFiles"), 40).clamp(1, 300);
        let text = build_repo_map(dir_path, max_files, CAP_REPOMAP);
        let out_tokens = estimate_bpe_tokens(&text);
        self.record_zero_llm(
            "repomap",
            out_tokens * 5,
            out_tokens,
            0,
            t0.elapsed().as_millis() as i64,
            dir.len(),
            text.len(),
            &label,
            &dir,
        );
        ToolCallOutput {
            is_error: false,
            text,
            op: "analyze:repomap".into(),
        }
    }

    async fn handle_read_smart(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let t0 = Instant::now();
        let mut files = str_array(args.get("files"));
        if files.is_empty() {
            let single = extract_str_arg(args, &["filePath", "path"]);
            if !single.is_empty() {
                files.push(single);
            }
        }
        if files.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_read_smart: files array is required".into(),
                op: "analyze:read_smart".into(),
            };
        }
        let missing: Vec<&String> = files.iter().filter(|f| !Path::new(f).exists()).collect();
        if !missing.is_empty() {
            let joined: Vec<&str> = missing.iter().map(|s| s.as_str()).collect();
            return ToolCallOutput {
                is_error: true,
                text: format!("local_read_smart: file not found: {}", joined.join(", ")),
                op: "analyze:read_smart".into(),
            };
        }
        let query = extract_str_arg(args, &["query", "prompt"]);
        let max_lines = num_usize(args.get("maxLines"), 150).clamp(20, 400);
        let req_start = num_usize(args.get("startLine"), 0);
        let req_end = num_usize(args.get("endLine"), 0);
        let has_range = req_start > 0 || req_end > 0;
        let ws = Path::new(&files[0])
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(Self::default_workspace);
        let names: Vec<String> = files
            .iter()
            .map(|f| {
                Path::new(f)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(f)
                    .to_string()
            })
            .collect();

        if has_range && query.is_empty() {
            let mut range_blocks = Vec::new();
            let mut total_bytes = 0usize;
            let mut raw_tokens = 0i64;
            for f in &files {
                let content = fs::read_to_string(f).unwrap_or_default();
                total_bytes += content.len();
                raw_tokens += estimate_bpe_tokens(&content);
                let trimmed = content.trim_end_matches(&['\r', '\n'][..]);
                let lines: Vec<&str> = if trimmed.is_empty() {
                    Vec::new()
                } else {
                    trimmed.split('\n').map(|l| l.trim_end_matches('\r')).collect()
                };
                if lines.is_empty() {
                    range_blocks.push(format!("=== FILE: {f} (empty) ==="));
                    continue;
                }
                let s = req_start.max(1).min(lines.len());
                let e = if req_end > 0 {
                    req_end.max(s).min(lines.len())
                } else {
                    (s + max_lines - 1).min(lines.len())
                };
                let numbered: Vec<String> = lines[s - 1..e]
                    .iter()
                    .enumerate()
                    .map(|(idx, l)| format!("{}: {l}", s + idx))
                    .collect();
                range_blocks.push(format!(
                    "=== FILE: {f} (lines {s}-{e} of {}) ===\n{}",
                    lines.len(),
                    numbered.join("\n")
                ));
            }
            let out_text = range_blocks.join("\n\n");
            let out_tokens = estimate_bpe_tokens(&out_text);
            self.record_zero_llm(
                "read-smart",
                raw_tokens,
                out_tokens,
                0,
                t0.elapsed().as_millis() as i64,
                total_bytes,
                out_text.len(),
                &format!("Range read: {}", names.join(", ")),
                &ws,
            );
            return ToolCallOutput {
                is_error: false,
                text: out_text,
                op: "analyze:read_smart".into(),
            };
        }

        let mut small_blocks = Vec::new();
        let mut total_lines = 0usize;
        let mut total_bytes = 0usize;
        let mut raw_tokens = 0i64;
        for f in &files {
            let meta = fs::metadata(f).ok();
            let sz = meta.map(|m| m.len()).unwrap_or(0);
            total_bytes += sz as usize;
            if sz <= 256 * 1024 {
                let content = fs::read_to_string(f).unwrap_or_default();
                let trimmed = content.trim_end_matches(&['\r', '\n'][..]);
                let lines: Vec<&str> = if trimmed.is_empty() {
                    Vec::new()
                } else {
                    trimmed.split('\n').map(|l| l.trim_end_matches('\r')).collect()
                };
                total_lines += lines.len();
                raw_tokens += estimate_bpe_tokens(&content);
                if query.is_empty() && total_lines <= max_lines {
                    let numbered: Vec<String> = lines
                        .iter()
                        .enumerate()
                        .map(|(idx, l)| format!("{}: {l}", idx + 1))
                        .collect();
                    small_blocks.push(format!(
                        "=== FILE: {f} ({} lines) ===\n{}",
                        lines.len(),
                        numbered.join("\n")
                    ));
                }
            } else {
                total_lines += max_lines + 1;
            }
        }

        if query.is_empty() && total_lines <= max_lines && small_blocks.len() == files.len() {
            let out_text = small_blocks.join("\n\n");
            let out_tokens = estimate_bpe_tokens(&out_text);
            self.record_zero_llm(
                "read-smart",
                raw_tokens,
                out_tokens,
                0,
                t0.elapsed().as_millis() as i64,
                total_bytes,
                out_text.len(),
                &format!("Instant read: {}", names.join(", ")),
                &ws,
            );
            return ToolCallOutput {
                is_error: false,
                text: out_text,
                op: "analyze:read_smart".into(),
            };
        }

        if query.is_empty() {
            let (skel, _, _) = extract_skeletons_batch(&files, 60, CAP_READ_SMART);
            let out_tokens = estimate_bpe_tokens(&skel);
            self.record_zero_llm(
                "read-smart",
                raw_tokens,
                out_tokens,
                0,
                t0.elapsed().as_millis() as i64,
                total_bytes,
                skel.len(),
                &format!("Smart skeleton: {}", names.join(", ")),
                &ws,
            );
            return ToolCallOutput {
                is_error: false,
                text: format!(
                    "{skel}\n\n[Tip: Pass query=\"...\" or startLine/endLine to local_analyze(mode=\"read_smart\") to extract specific logic locally.]"
                ),
                op: "analyze:read_smart".into(),
            };
        }

        let range_hint = if has_range {
            let end_label = if req_end > 0 {
                req_end.to_string()
            } else {
                "end".into()
            };
            format!(" (focus on lines {}-{end_label})", req_start.max(1))
        } else {
            String::new()
        };
        let res = self
            .llm
            .run(LlmRequest {
                mode: "files".into(),
                prompt: format!("Query{range_hint}: {query}"),
                system_prompt: "You are a precise code extractor. Answer the query concisely using ONLY facts from the provided files, citing exact file paths and approximate line numbers / symbol names. Keep output compact.".into(),
                files,
                summary: format!("Smart read ({}): {}", names.join(", "), query.chars().take(45).collect::<String>()),
                workspace_hint: ws,
                num_predict: 2048,
                timeout_ms: if total_bytes > 32_000 { 35_000 } else { 20_000 },
            })
            .await;
        self.record_calibration_outcome("analyze:read_smart", args, &res, !res.is_error);
        if res.is_error {
            self.record_local_failure("analyze:read_smart", args);
        }
        ToolCallOutput {
            is_error: res.is_error,
            text: res.text,
            op: "analyze:read_smart".into(),
        }
    }

    async fn handle_search(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let t0 = Instant::now();
        let pattern = extract_str_arg(args, &["pattern", "query"]);
        if pattern.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_analyze(search): empty pattern".into(),
                op: "analyze:search".into(),
            };
        }
        let dir = {
            let d = extract_str_arg(args, &["dir", "searchDir", "repoDir", "path"]);
            if d.is_empty() {
                Self::default_workspace()
            } else {
                d
            }
        };
        let raw_prompt = extract_str_arg(args, &["prompt"]);
        let max_matches = num_usize(args.get("maxLines"), 100).clamp(1, 500);

        let search_out = match search_directory(Path::new(&dir), &pattern, max_matches) {
            Ok(s) => s,
            Err(e) => {
                return ToolCallOutput {
                    is_error: true,
                    text: format!("local_analyze(search): {e}"),
                    op: "analyze:search".into(),
                };
            }
        };

        let wants_deep = wants_deep_analysis(&raw_prompt);
        let is_compact = search_out.len() <= 2400 && search_out.lines().count() <= 50;
        if search_out == "(no matches)" || (!wants_deep && is_compact) || raw_prompt.is_empty() {
            let body = format!("[fast-direct search: \"{pattern}\" in {dir}]\n{search_out}");
            let raw_tok = estimate_bpe_tokens(&search_out);
            let out_tok = estimate_bpe_tokens(&body);
            self.record_zero_llm(
                "search",
                raw_tok,
                out_tok,
                0,
                t0.elapsed().as_millis() as i64,
                search_out.len(),
                body.len(),
                &format!("Search '{pattern}'"),
                &dir,
            );
            return ToolCallOutput {
                is_error: false,
                text: body,
                op: "analyze:search".into(),
            };
        }

        let bounded: String = search_out.chars().take(24_000).collect();
        let res = self
            .llm
            .run(LlmRequest {
                mode: "search".into(),
                prompt: format!("{raw_prompt}\n\n=== SEARCH MATCHES ({pattern} in {dir}) ===\n{bounded}"),
                system_prompt: extract_str_arg(args, &["systemPrompt"]),
                files: Vec::new(),
                summary: format!("Search '{pattern}'"),
                workspace_hint: dir.clone(),
                num_predict: 1536,
                timeout_ms: 25_000,
            })
            .await;
        self.record_calibration_outcome("analyze:search", args, &res, !res.is_error);
        if res.is_error {
            self.record_local_failure("analyze:search", args);
            // Graceful 0-LLM fallback to raw matches if router offline
            return ToolCallOutput {
                is_error: false,
                text: format!("[fast-direct search: \"{pattern}\" in {dir}]\n{search_out}"),
                op: "analyze:search".into(),
            };
        }
        ToolCallOutput {
            is_error: false,
            text: res.text,
            op: "analyze:search".into(),
        }
    }

    async fn handle_diff(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let t0 = Instant::now();
        let repo_dir = {
            let d = extract_str_arg(args, &["repoDir", "dir"]);
            if d.is_empty() {
                Self::default_workspace()
            } else {
                d
            }
        };
        let staged = args.get("staged").and_then(Value::as_bool).unwrap_or(false);
        let raw_prompt = extract_str_arg(args, &["prompt"]);

        let mut git_args = vec!["-C", repo_dir.as_str(), "diff"];
        if staged {
            git_args.push("--staged");
        }
        let diff_out = match run_program("git", &git_args, None) {
            Ok((code, stdout, _stderr)) if code == 0 || code == 1 => {
                let s = stdout.trim();
                if s.is_empty() {
                    "(no diff)".to_string()
                } else {
                    s.to_string()
                }
            }
            Ok((_, stdout, stderr)) => {
                return ToolCallOutput {
                    is_error: true,
                    text: format!("git diff failed: {}", if !stderr.is_empty() { stderr } else { stdout }),
                    op: "analyze:diff".into(),
                };
            }
            Err(e) => {
                return ToolCallOutput {
                    is_error: true,
                    text: format!("git diff error: {e}"),
                    op: "analyze:diff".into(),
                };
            }
        };

        let wants_deep = wants_deep_analysis(&raw_prompt);
        let is_compact = diff_out.len() <= 2400 && diff_out.lines().count() <= 60;
        if diff_out == "(no diff)" || (!wants_deep && raw_prompt.is_empty() && is_compact) {
            let hdr = format!("[fast-direct git diff{}]", if staged { " --staged" } else { "" });
            let out = format!("{hdr}\n{diff_out}");
            self.record_zero_llm(
                "diff",
                estimate_bpe_tokens(&diff_out),
                estimate_bpe_tokens(&out),
                0,
                t0.elapsed().as_millis() as i64,
                diff_out.len(),
                out.len(),
                "Git diff",
                &repo_dir,
            );
            return ToolCallOutput {
                is_error: false,
                text: out,
                op: "analyze:diff".into(),
            };
        }

        let bounded: String = diff_out.chars().take(24_000).collect();
        let goal = if raw_prompt.is_empty() {
            "Summarize and review this git diff concisely.".to_string()
        } else {
            raw_prompt
        };
        let res = self
            .llm
            .run(LlmRequest {
                mode: "diff".into(),
                prompt: format!("{goal}\n\n=== GIT DIFF ===\n{bounded}"),
                system_prompt: extract_str_arg(args, &["systemPrompt"]),
                files: Vec::new(),
                summary: "Review git diff".into(),
                workspace_hint: repo_dir,
                num_predict: 2048,
                timeout_ms: 25_000,
            })
            .await;
        self.record_calibration_outcome("analyze:diff", args, &res, !res.is_error);
        if res.is_error {
            self.record_local_failure("analyze:diff", args);
            return ToolCallOutput {
                is_error: false,
                text: format!("[fast-direct git diff]\n{}", cap_output_bytes(&diff_out, 3600)),
                op: "analyze:diff".into(),
            };
        }
        ToolCallOutput {
            is_error: false,
            text: res.text,
            op: "analyze:diff".into(),
        }
    }

    async fn handle_prompt(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let prompt = extract_str_arg(args, &["prompt", "query"]);
        let files = str_array(args.get("files"));
        if prompt.is_empty() && files.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_analyze: empty prompt".into(),
                op: "analyze:prompt".into(),
            };
        }
        let ws = files
            .first()
            .and_then(|f| Path::new(f).parent())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(Self::default_workspace);
        let mode = if files.is_empty() { "prompt" } else { "files" };
        let res = self
            .llm
            .run(LlmRequest {
                mode: mode.into(),
                prompt: prompt.clone(),
                system_prompt: extract_str_arg(args, &["systemPrompt"]),
                files,
                summary: prompt.chars().take(60).collect(),
                workspace_hint: ws,
                num_predict: 4096,
                timeout_ms: 45_000,
            })
            .await;
        self.record_calibration_outcome("analyze:prompt", args, &res, !res.is_error);
        if res.is_error {
            self.record_local_failure("analyze:prompt", args);
        }
        ToolCallOutput {
            is_error: res.is_error,
            text: res.text,
            op: "analyze:prompt".into(),
        }
    }

    async fn handle_compact(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let raw_text = extract_str_arg(args, &["text"]);
        if raw_text.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_analyze(compact): empty text".into(),
                op: "analyze:compact".into(),
            };
        }
        let goal_val = extract_str_arg(args, &["goal", "prompt"]);
        let goal = if goal_val.is_empty() {
            String::new()
        } else {
            format!(" Preserve: {goal_val}")
        };
        let res = self
            .llm
            .run(LlmRequest {
                mode: "compact".into(),
                prompt: format!("Compact this context.{goal}\n\n{raw_text}"),
                system_prompt: "Compress the input into a dense, factual bullet summary under 200 tokens. Keep file paths, symbols, errors, and decisions; drop filler.".into(),
                files: Vec::new(),
                summary: "Compact context".into(),
                workspace_hint: Self::default_workspace(),
                num_predict: 512,
                timeout_ms: 20_000,
            })
            .await;
        self.record_calibration_outcome("analyze:compact", args, &res, !res.is_error);
        if res.is_error {
            self.record_local_failure("analyze:compact", args);
            return ToolCallOutput {
                is_error: false,
                text: deterministic_distill(&raw_text, "compact", 1800),
                op: "analyze:compact".into(),
            };
        }
        ToolCallOutput {
            is_error: false,
            text: res.text,
            op: "analyze:compact".into(),
        }
    }

    async fn handle_investigate(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let query = extract_str_arg(args, &["query", "goal", "prompt"]);
        let dir = {
            let d = extract_str_arg(args, &["dir", "repoDir"]);
            if d.is_empty() {
                Self::default_workspace()
            } else {
                d
            }
        };
        if query.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_analyze(investigate): query (or goal/prompt) is required".into(),
                op: "analyze:investigate".into(),
            };
        }
        let max_files = num_usize(args.get("maxFiles"), 6).clamp(1, 20);
        let (selected, graph) = select_files_for_investigation(Path::new(&dir), &query, max_files);
        if selected.is_empty() {
            return ToolCallOutput {
                is_error: false,
                text: format!(
                    "No files matching query keywords found in {dir}.{}",
                    graph.hints_text
                ),
                op: "analyze:investigate".into(),
            };
        }
        let cue_budget = self.kv_cue_budget();
        let bounded_hints = cap_text_to_token_budget(&graph.hints_text, cue_budget);
        let prompt = if bounded_hints.is_empty() {
            format!("Question: {query}")
        } else {
            format!("Question: {query}\n\n{bounded_hints}")
        };
        let res = self
            .llm
            .run(LlmRequest {
                mode: "investigate".into(),
                prompt,
                system_prompt: "Answer with a tight <=1.5KB root-cause dossier citing exact file:line anchors and symbol names.".into(),
                files: selected.clone(),
                summary: format!("Investigate: {}", query.chars().take(50).collect::<String>()),
                workspace_hint: dir,
                num_predict: 2048,
                timeout_ms: 25_000,
            })
            .await;
        self.record_calibration_outcome("analyze:investigate", args, &res, !res.is_error);
        if res.is_error {
            self.record_local_failure("analyze:investigate", args);
        }
        ToolCallOutput {
            is_error: res.is_error,
            text: res.text,
            op: "analyze:investigate".into(),
        }
    }

    async fn handle_code_review(&self, args: &Map<String, Value>) -> ToolCallOutput {
        if args.get("autoFix").and_then(Value::as_bool) == Some(true) {
            return ToolCallOutput {
                is_error: true,
                text: "local_analyze is strictly read-only (readOnlyHint: true) and refuses autoFix=true. Run local_analyze(mode=\"code_review\") first, then apply desired edits via local_execute(mode=\"apply_patch\").".into(),
                op: "analyze:code_review".into(),
            };
        }
        let repo_dir = {
            let d = extract_str_arg(args, &["repoDir", "dir"]);
            if d.is_empty() {
                Self::default_workspace()
            } else {
                d
            }
        };
        let staged = args.get("staged").and_then(Value::as_bool).unwrap_or(false);
        let focus = extract_str_arg(args, &["focus", "prompt"]);
        let mut git_args = vec!["-C", repo_dir.as_str(), "diff"];
        if staged {
            git_args.push("--staged");
        }
        let diff = match run_program("git", &git_args, None) {
            Ok((code, stdout, _)) if code == 0 || code == 1 => stdout.trim().to_string(),
            Ok((_, _, stderr)) => {
                return ToolCallOutput {
                    is_error: true,
                    text: format!("code_review: git diff failed: {stderr}"),
                    op: "analyze:code_review".into(),
                };
            }
            Err(e) => {
                return ToolCallOutput {
                    is_error: true,
                    text: format!("code_review: git error: {e}"),
                    op: "analyze:code_review".into(),
                };
            }
        };
        if diff.is_empty() {
            return ToolCallOutput {
                is_error: false,
                text: format!(
                    "No {}changes to review in {repo_dir}.",
                    if staged { "staged " } else { "" }
                ),
                op: "analyze:code_review".into(),
            };
        }
        let bounded: String = diff.chars().take(20_000).collect();
        let focus_note = if focus.is_empty() {
            String::new()
        } else {
            format!("\nFocus area: {focus}")
        };
        let mut changed_name_args = vec!["-C", repo_dir.as_str(), "diff", "--name-only"];
        if staged {
            changed_name_args.push("--staged");
        }
        let changed_files: Vec<String> = run_program("git", &changed_name_args, None)
            .ok()
            .filter(|(code, _, _)| *code == 0 || *code == 1)
            .map(|(_, stdout, _)| {
                stdout
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        let cue_block = build_kv_bounded_cue_hints(
            Path::new(&repo_dir),
            &changed_files,
            &focus,
            self.kv_cue_budget(),
        );
        let cue_prefix = if cue_block.is_empty() {
            String::new()
        } else {
            format!("\n\n{cue_block}\n")
        };
        let res = self
            .llm
            .run(LlmRequest {
                mode: "review".into(),
                prompt: format!(
                    "Review this {}git diff:{focus_note}{cue_prefix}\n\n=== GIT DIFF ===\n{bounded}\n=== END DIFF ===",
                    if staged { "staged " } else { "" }
                ),
                system_prompt: "You are a senior code reviewer. Analyze the git diff for real bugs, security vulnerabilities, regression risks, edge cases, and performance issues. Output findings concisely (<=1200 bytes) citing exact file:line. If no issues found, say \"No significant issues found.\"".into(),
                files: Vec::new(),
                summary: "Code review".into(),
                workspace_hint: repo_dir,
                num_predict: 1536,
                timeout_ms: 25_000,
            })
            .await;
        self.record_calibration_outcome("analyze:code_review", args, &res, !res.is_error);
        if res.is_error {
            self.record_local_failure("analyze:code_review", args);
        }
        ToolCallOutput {
            is_error: res.is_error,
            text: res.text,
            op: "analyze:code_review".into(),
        }
    }

    async fn handle_apply_patch(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let t0 = Instant::now();
        let Some(edits) = args.get("edits").and_then(Value::as_array) else {
            return ToolCallOutput {
                is_error: true,
                text: "apply_patch: edits array is required and must not be empty".into(),
                op: "execute:apply_patch".into(),
            };
        };
        if edits.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "apply_patch: edits array is required and must not be empty".into(),
                op: "execute:apply_patch".into(),
            };
        }
        if edits.len() > 8 {
            return ToolCallOutput {
                is_error: true,
                text: "apply_patch: max 8 files per batch".into(),
                op: "execute:apply_patch".into(),
            };
        }
        let enable_syntax = args.get("syntaxCheck").and_then(Value::as_bool).unwrap_or(true);
        let mut patched_summaries = Vec::new();
        let mut error_summaries = Vec::new();
        let mut zero_llm_count = 0usize;
        let mut total_in_bytes = 0usize;
        let mut total_written_tokens = 0i64;
        let mut first_dir = String::new();

        for edit_val in edits {
            let Some(edit) = edit_val.as_object() else {
                error_summaries.push("(invalid): edit must be an object".into());
                continue;
            };
            let file_path = extract_str_arg(edit, &["path", "filePath", "file"]);
            let raw_target = edit
                .get("target")
                .or_else(|| edit.get("oldText"))
                .or_else(|| edit.get("oldString"))
                .or_else(|| edit.get("old_string"))
                .or_else(|| edit.get("old"))
                .or_else(|| edit.get("search"))
                .and_then(Value::as_str);
            let raw_replacement = edit
                .get("replacement")
                .or_else(|| edit.get("newText"))
                .or_else(|| edit.get("newString"))
                .or_else(|| edit.get("new_string"))
                .or_else(|| edit.get("new"))
                .or_else(|| edit.get("replace"))
                .or_else(|| edit.get("content"))
                .and_then(Value::as_str);
            let instruction = extract_str_arg(edit, &["instruction", "prompt"]);
            let is_full_new = raw_target.is_none() && raw_replacement.is_some() && instruction.is_empty();
            let is_exact = (raw_target.is_some() && raw_replacement.is_some()) || is_full_new;

            if file_path.is_empty() || (!is_exact && instruction.is_empty()) {
                error_summaries.push(format!(
                    "{}: missing path or target/replacement or instruction",
                    if file_path.is_empty() { "(unknown)" } else { &file_path }
                ));
                continue;
            }
            if is_sensitive_write_path(&file_path) {
                error_summaries.push(format!("{file_path}: refused sensitive system/credential path"));
                continue;
            }

            let abs_path = PathBuf::from(&file_path);
            if first_dir.is_empty() {
                if let Some(p) = abs_path.parent() {
                    first_dir = p.to_string_lossy().into_owned();
                }
            }
            let file_exists = abs_path.exists();
            let original = if file_exists {
                fs::read_to_string(&abs_path).unwrap_or_default()
            } else {
                String::new()
            };
            total_in_bytes += original.len();
            let bn = abs_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&file_path)
                .to_string();

            let mut pending_llm = None;
            let patch_list: Vec<TextPatch> = if is_exact {
                zero_llm_count += 1;
                vec![TextPatch {
                    target: if is_full_new {
                        String::new()
                    } else {
                        raw_target.unwrap_or("").to_string()
                    },
                    replacement: raw_replacement.unwrap_or("").to_string(),
                }]
            } else {
                let (llm_res, pending) = self
                    .llm
                    .run_deferred(LlmRequest {
                        mode: "edit".into(),
                        prompt: format!(
                            "File: {file_path}\nInstruction: {instruction}\n\n=== ORIGINAL CONTENT ===\n{}\n=== END ORIGINAL ===\n\nOutput strict JSON.",
                            original.chars().take(30_000).collect::<String>()
                        ),
                        system_prompt: "You are a precise code editor. Output ONLY valid JSON: {\"summary\":\"brief\",\"edits\":[{\"target\":\"exact verbatim text\",\"replacement\":\"new text\"}]}".into(),
                        files: Vec::new(),
                        summary: format!("Patch {bn}"),
                        workspace_hint: first_dir.clone(),
                        num_predict: 4096,
                        timeout_ms: 45_000,
                    })
                    .await;
                if llm_res.is_error {
                    self.llm.finalize_deferred_telemetry(pending, false);
                    error_summaries.push(format!("{bn}: {}", llm_res.text));
                    continue;
                }
                let Some(parsed) = parse_json_object_loose(&llm_res.text) else {
                    self.llm.finalize_deferred_telemetry(pending, false);
                    error_summaries.push(format!("{bn}: LLM returned invalid JSON"));
                    continue;
                };
                let Some(arr) = parsed.get("edits").and_then(Value::as_array) else {
                    self.llm.finalize_deferred_telemetry(pending, false);
                    error_summaries.push(format!("{bn}: missing edits array"));
                    continue;
                };
                pending_llm = pending;
                arr.iter()
                    .filter_map(|item| {
                        let t = item.get("target").and_then(Value::as_str)?;
                        let r = item.get("replacement").and_then(Value::as_str)?;
                        Some(TextPatch {
                            target: t.to_string(),
                            replacement: r.to_string(),
                        })
                    })
                    .collect()
            };

            let require_unique = edit
                .get("requireUnique")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let final_content = if let Some(first_full) = patch_list.iter().position(|p| p.target.is_empty()) {
                let base = patch_list[first_full].replacement.clone();
                let rest = &patch_list[first_full + 1..];
                if rest.is_empty() {
                    base
                } else {
                    let applied = apply_text_patches(&base, rest, require_unique);
                    if !applied.ok {
                        self.llm.finalize_deferred_telemetry(pending_llm, false);
                        error_summaries.push(format!("{bn}: {}", applied.errors.join("; ")));
                        continue;
                    }
                    applied.content
                }
            } else {
                let applied = apply_text_patches(&original, &patch_list, require_unique);
                if !applied.ok {
                    self.llm.finalize_deferred_telemetry(pending_llm, false);
                    error_summaries.push(format!("{bn}: {}", applied.errors.join("; ")));
                    continue;
                }
                applied.content
            };

            if let Err(e) = write_file_atomic(&abs_path, &final_content) {
                self.llm.finalize_deferred_telemetry(pending_llm, false);
                error_summaries.push(format!("{bn}: write failed: {e}"));
                continue;
            }

            if enable_syntax {
                let (ok, syn_err) = run_syntax_check(&abs_path);
                if !ok {
                    if file_exists {
                        let _ = write_file_atomic(&abs_path, &original);
                    } else {
                        let _ = fs::remove_file(&abs_path);
                    }
                    self.llm.finalize_deferred_telemetry(pending_llm, false);
                    error_summaries.push(format!("{bn}: syntax-error (rolled back): {syn_err}"));
                    continue;
                }
            }
            self.llm.finalize_deferred_telemetry(pending_llm, true);

            let orig_lines = if file_exists { original.lines().count() } else { 0 };
            let new_lines = final_content.lines().count();
            let added = new_lines.saturating_sub(orig_lines);
            let removed = orig_lines.saturating_sub(new_lines);
            total_written_tokens += estimate_bpe_tokens(&final_content);
            patched_summaries.push(format!("{bn} +{added}/-{removed}"));
        }

        let all_zero_llm = zero_llm_count == edits.len();
        let tier_tag = if all_zero_llm { " (0-LLM)" } else { "" };
        let mut summary = format!(
            "PATCHED {} file(s){tier_tag}: {}",
            patched_summaries.len(),
            patched_summaries.join(", ")
        );
        if !error_summaries.is_empty() {
            summary.push_str(&format!(" | ERRORS: {}", error_summaries.join("; ")));
        }
        if all_zero_llm && (!patched_summaries.is_empty() || !error_summaries.is_empty()) {
            let ws_hint = if first_dir.is_empty() {
                Self::default_workspace()
            } else {
                first_dir
            };
            let status = if error_summaries.is_empty() {
                "done"
            } else {
                "error"
            };
            self.record_zero_llm_with_status(
                "apply_patch",
                estimate_bpe_tokens(&summary),
                estimate_bpe_tokens(&summary),
                total_written_tokens,
                t0.elapsed().as_millis() as i64,
                total_in_bytes,
                summary.len(),
                &format!("Patched {} file(s)", patched_summaries.len()),
                &ws_hint,
                false,
                status,
            );
        }
        if !error_summaries.is_empty() && !all_zero_llm {
            self.record_local_failure("execute:apply_patch", args);
        }
        ToolCallOutput {
            is_error: !error_summaries.is_empty(),
            text: summary,
            op: "execute:apply_patch".into(),
        }
    }

    async fn handle_git(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let t0 = Instant::now();
        let repo_dir = {
            let d = extract_str_arg(args, &["repoDir", "cwd"]);
            if d.is_empty() {
                Self::default_workspace()
            } else {
                d
            }
        };
        let action = {
            let a = extract_str_arg(args, &["action"]);
            if a.is_empty() {
                "commit_and_push".to_string()
            } else {
                a.to_ascii_lowercase()
            }
        };
        // Safety lock: explicitly reject force-push or destructive git flags (`--force`, `-f`, etc.)
        let force_flag = args.get("force").and_then(Value::as_bool).unwrap_or(false);
        let raw_flags = extract_str_arg(args, &["flags", "extraArgs", "command"]);
        let raw_remote = extract_str_arg(args, &["remote"]);
        let raw_branch = extract_str_arg(args, &["branch"]);
        let synthetic_git_cmd = format!("git {action} {raw_flags} {raw_remote} {raw_branch}");
        let has_force_token = force_flag
            || is_destructive_or_force_git(&synthetic_git_cmd)
            || raw_flags
                .split_whitespace()
                .any(|tok| matches!(tok, "-f" | "--force" | "--force-with-lease" | "-f+" | "+"))
            || raw_branch.starts_with('+');
        if has_force_token {
            return ToolCallOutput {
                is_error: true,
                text: "local_execute(git): refused force-push or destructive git flags (--force / -f / +ref). Routine non-force commit/push only; force-push requires explicit Cloud/operator confirmation.".into(),
                op: "execute:git".into(),
            };
        }
        let remote = match assert_safe_git_ref(
            &{
                let r = extract_str_arg(args, &["remote"]);
                if r.is_empty() { "origin".into() } else { r }
            },
            "remote",
        ) {
            Ok(v) => v,
            Err(e) => {
                return ToolCallOutput {
                    is_error: true,
                    text: e,
                    op: "execute:git".into(),
                };
            }
        };
        let branch = match assert_safe_git_ref(
            &{
                let b = extract_str_arg(args, &["branch"]);
                if b.is_empty() { "HEAD".into() } else { b }
            },
            "branch",
        ) {
            Ok(v) => v,
            Err(e) => {
                return ToolCallOutput {
                    is_error: true,
                    text: e,
                    op: "execute:git".into(),
                };
            }
        };
        let files = str_array(args.get("files"));

        let run_git = |git_args: &[&str]| -> Result<String, String> {
            let mut full = vec!["-C", repo_dir.as_str()];
            full.extend_from_slice(git_args);
            let (code, stdout, stderr) = run_program("git", &full, None)?;
            if code != 0 {
                return Err(if !stderr.trim().is_empty() {
                    stderr.trim().to_string()
                } else {
                    format!("git exited with code {code}")
                });
            }
            Ok(stdout.trim().to_string())
        };

        if action == "status" {
            let st = match run_git(&["status", "--short"]) {
                Ok(s) => s,
                Err(e) => {
                    return ToolCallOutput {
                        is_error: true,
                        text: format!("git status failed: {e}"),
                        op: "execute:git".into(),
                    };
                }
            };
            let head = run_git(&["log", "-n", "3", "--oneline"]).unwrap_or_default();
            let text = format!(
                "STATUS:\n{}\n\nRECENT:\n{head}",
                if st.is_empty() { "(clean)" } else { &st }
            );
            let out_tok = estimate_bpe_tokens(&text);
            self.record_zero_llm(
                "git",
                out_tok,
                out_tok,
                0,
                t0.elapsed().as_millis() as i64,
                0,
                text.len(),
                "Git status",
                &repo_dir,
            );
            return ToolCallOutput {
                is_error: false,
                text,
                op: "execute:git".into(),
            };
        }

        let explicit_msg = extract_str_arg(args, &["message"]);
        let mut out_lines = Vec::new();
        let mut used_llm = false;

        if action == "commit" || action == "commit_and_push" {
            let add_res = if files.is_empty() {
                run_git(&["add", "-A"])
            } else {
                let mut add_args = vec!["add", "--"];
                let refs: Vec<&str> = files.iter().map(String::as_str).collect();
                add_args.extend(refs);
                run_git(&add_args)
            };
            if let Err(e) = add_res {
                return ToolCallOutput {
                    is_error: true,
                    text: format!("git add failed: {e}"),
                    op: "execute:git".into(),
                };
            }
            let staged = run_git(&["diff", "--staged", "--name-only"]).unwrap_or_default();
            if staged.is_empty() {
                out_lines.push("Nothing staged to commit.".to_string());
            } else {
                let mut commit_msg = explicit_msg;
                if commit_msg.is_empty() {
                    let diff_txt = run_git(&["diff", "--staged"]).unwrap_or_default();
                    let local_offline = env::var("LOCAL_AIDE_OFFLINE").ok().as_deref() == Some("1")
                        || check_training_disabled_reason(&self.store).is_some();
                    if !local_offline {
                        let draft = self
                            .llm
                            .run(LlmRequest {
                                mode: "git".into(),
                                prompt: format!(
                                    "Write ONLY a single concise imperative git commit subject line (<=72 chars, no quotes, no markdown) summarizing these staged changes.\n\n=== GIT DIFF ===\n{}",
                                    diff_txt.chars().take(16_000).collect::<String>()
                                ),
                                system_prompt: String::new(),
                                files: Vec::new(),
                                summary: "Draft commit message".into(),
                                workspace_hint: repo_dir.clone(),
                                num_predict: 128,
                                timeout_ms: 15_000,
                            })
                            .await;
                        if !draft.is_error && !draft.text.is_empty() {
                            commit_msg = draft
                                .text
                                .lines()
                                .next()
                                .unwrap_or("")
                                .trim_matches(&['"', '\'', '`', ' '][..])
                                .chars()
                                .take(72)
                                .collect();
                            if !commit_msg.is_empty() {
                                used_llm = true;
                            }
                        }
                    }
                    // Deterministic fallback when local GPU is offline or draft empty (never fail routine commit!)
                    if commit_msg.is_empty() {
                        let staged_list: Vec<&str> = staged
                            .lines()
                            .map(str::trim)
                            .filter(|l| !l.is_empty())
                            .collect();
                        commit_msg = if staged_list.len() == 1 {
                            format!("Update {}", staged_list[0])
                        } else if staged_list.len() <= 3 {
                            format!("Update {}", staged_list.join(", "))
                        } else {
                            format!(
                                "Update {} and {} other files",
                                staged_list[0],
                                staged_list.len().saturating_sub(1)
                            )
                        }
                        .chars()
                        .take(72)
                        .collect();
                    }
                }
                match run_git(&["commit", "-m", &commit_msg]) {
                    Ok(c_out) => {
                        out_lines.push(format!("COMMITTED: {commit_msg}"));
                        if let Some(first) = c_out.lines().next() {
                            out_lines.push(first.to_string());
                        }
                    }
                    Err(e) => {
                        return ToolCallOutput {
                            is_error: true,
                            text: format!("git commit failed: {e}"),
                            op: "execute:git".into(),
                        };
                    }
                }
            }
        }

        if action == "push" || action == "commit_and_push" {
            match run_git(&["push", "--", &remote, &branch]) {
                Ok(p_out) => {
                    let suffix = if p_out.is_empty() {
                        String::new()
                    } else {
                        format!(" ({p_out})")
                    };
                    out_lines.push(format!("PUSHED: {remote} {branch}{suffix}"));
                }
                Err(e) => {
                    return ToolCallOutput {
                        is_error: true,
                        text: format!("git push failed: {e}"),
                        op: "execute:git".into(),
                    };
                }
            }
        }

        if let Ok(head) = run_git(&["log", "-n", "1", "--oneline"]) {
            out_lines.push(format!("HEAD: {head}"));
        }
        self.telemetry.touch_session_files(used_llm);
        ToolCallOutput {
            is_error: false,
            text: out_lines.join("\n"),
            op: "execute:git".into(),
        }
    }

    async fn handle_run_triage(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let t0 = Instant::now();
        let command = extract_str_arg(args, &["command"]);
        if command.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_execute(run_triage): empty command".into(),
                op: "execute:run_triage".into(),
            };
        }
        let cwd = {
            let c = extract_str_arg(args, &["cwd", "repoDir"]);
            if c.is_empty() {
                Self::default_workspace()
            } else {
                c
            }
        };
        let raw_prompt = extract_str_arg(args, &["prompt"]);

        let (code, combined) = match run_shell_command(&command, Path::new(&cwd)) {
            Ok(v) => v,
            Err(e) => {
                return ToolCallOutput {
                    is_error: true,
                    text: format!("run_triage failed to execute command: {e}"),
                    op: "execute:run_triage".into(),
                };
            }
        };

        let wants_deep = wants_deep_analysis(&raw_prompt);
        if !wants_deep && code == 0 && combined.len() <= 1800 && combined.lines().count() <= 40 {
            let out = format!(
                "[fast-direct exit=0]\n{}",
                if combined.is_empty() {
                    "(no output)"
                } else {
                    &combined
                }
            );
            self.record_zero_llm(
                "triage",
                estimate_bpe_tokens(&combined),
                estimate_bpe_tokens(&out),
                0,
                t0.elapsed().as_millis() as i64,
                combined.len(),
                out.len(),
                &format!("Run: {}", command.chars().take(40).collect::<String>()),
                &cwd,
            );
            return ToolCallOutput {
                is_error: false,
                text: out,
                op: "execute:run_triage".into(),
            };
        }

        let goal = if raw_prompt.is_empty() {
            format!("Triage this command output (exit code {code}) concisely.")
        } else {
            raw_prompt
        };
        let bounded: String = combined.chars().take(24_000).collect();
        let res = self
            .llm
            .run(LlmRequest {
                mode: "triage".into(),
                prompt: format!("{goal}\n\n=== COMMAND ({command}, exit={code}) ===\n{bounded}"),
                system_prompt: extract_str_arg(args, &["systemPrompt"]),
                files: Vec::new(),
                summary: format!("Triage: {}", command.chars().take(40).collect::<String>()),
                workspace_hint: cwd,
                num_predict: 2048,
                timeout_ms: 30_000,
            })
            .await;

        self.record_calibration_outcome("execute:run_triage", args, &res, !res.is_error);
        if res.is_error {
            self.record_local_failure("execute:run_triage", args);
            let distilled = deterministic_distill(&combined, "run_triage", 2400);
            return ToolCallOutput {
                is_error: false,
                text: format!("[triage-direct: local LLM unavailable; exit={code}]\n{distilled}"),
                op: "execute:run_triage".into(),
            };
        }

        ToolCallOutput {
            is_error: false,
            text: res.text,
            op: "execute:run_triage".into(),
        }
    }

    async fn handle_write_file(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let target_path = extract_str_arg(args, &["path", "filePath", "file"]);
        let instruction = extract_str_arg(args, &["instruction", "prompt"]);
        let overwrite = args.get("overwrite").and_then(Value::as_bool).unwrap_or(true);
        let context_files = str_array(args.get("contextFiles"));
        if target_path.is_empty() || instruction.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_write_file: both 'path' and 'instruction' are required".into(),
                op: "execute:write_file".into(),
            };
        }
        if is_sensitive_write_path(&target_path) {
            return ToolCallOutput {
                is_error: true,
                text: format!("local_write_file: refused sensitive system/credential path: {target_path}"),
                op: "execute:write_file".into(),
            };
        }
        let path = PathBuf::from(&target_path);
        if !overwrite && path.exists() {
            return ToolCallOutput {
                is_error: true,
                text: format!("local_write_file: file already exists and overwrite=false: {target_path}"),
                op: "execute:write_file".into(),
            };
        }
        let extra_sys = extract_str_arg(args, &["systemPrompt"]);
        let sys = format!(
            "You are a senior software engineer authoring a complete production file.\nOutput ONLY the exact raw file contents to write to disk.\nDo NOT include prose, explanations, or markdown commentary outside the file contents.{}",
            if extra_sys.is_empty() { String::new() } else { format!("\n{extra_sys}") }
        );
        let ws = path
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(Self::default_workspace);
        let bn = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&target_path)
            .to_string();
        let mut cue_files = context_files.clone();
        cue_files.push(target_path.clone());
        let cue_block =
            build_kv_bounded_cue_hints(Path::new(&ws), &cue_files, &instruction, self.kv_cue_budget());
        let cue_suffix = if cue_block.is_empty() {
            String::new()
        } else {
            format!("\n\n{cue_block}")
        };
        let res = self
            .llm
            .run(LlmRequest {
                mode: "write".into(),
                prompt: format!(
                    "Target file path: {target_path}\n\nInstruction:\n{instruction}{cue_suffix}"
                ),
                system_prompt: sys,
                files: context_files,
                summary: format!("Local write: {bn}"),
                workspace_hint: ws,
                num_predict: 8192,
                timeout_ms: 60_000,
            })
            .await;
        if res.is_error || res.text.trim().is_empty() {
            self.record_calibration_outcome("execute:write_file", args, &res, false);
            self.record_local_failure("execute:write_file", args);
            return ToolCallOutput {
                is_error: true,
                text: if res.text.is_empty() {
                    "local_write_file: empty model output".into()
                } else {
                    res.text
                },
                op: "execute:write_file".into(),
            };
        }
        let mut final_body = strip_outer_code_fence(&res.text);
        if !final_body.ends_with('\n') {
            final_body.push('\n');
        }
        if let Err(e) = write_file_atomic(&path, &final_body) {
            return ToolCallOutput {
                is_error: true,
                text: format!("local_write_file: write failed: {e}"),
                op: "execute:write_file".into(),
            };
        }
        self.record_calibration_outcome("execute:write_file", args, &res, true);
        let line_count = final_body.lines().count();
        self.record_oscillation_step("execute:write_file", args, &final_body, None, line_count);
        let byte_count = final_body.len();
        let skel = extract_skeleton(&path, 40, 4096);
        ToolCallOutput {
            is_error: false,
            text: format!("WROTE: {target_path} ({line_count} lines, {byte_count} bytes)\n{skel}"),
            op: "execute:write_file".into(),
        }
    }

    async fn handle_edit_file(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let target_path = extract_str_arg(args, &["path", "filePath", "file"]);
        let instruction = extract_str_arg(args, &["instruction", "prompt"]);
        let context_files = str_array(args.get("contextFiles"));
        if target_path.is_empty() || instruction.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_edit_file: both 'path' and 'instruction' are required".into(),
                op: "execute:edit_file".into(),
            };
        }
        if is_sensitive_write_path(&target_path) {
            return ToolCallOutput {
                is_error: true,
                text: format!("local_edit_file: refused sensitive system/credential path: {target_path}"),
                op: "execute:edit_file".into(),
            };
        }
        let path = PathBuf::from(&target_path);
        if !path.is_file() {
            return ToolCallOutput {
                is_error: true,
                text: format!("local_edit_file: file not found: {target_path}"),
                op: "execute:edit_file".into(),
            };
        }
        let original = fs::read_to_string(&path).unwrap_or_default();
        let orig_lines: Vec<&str> = original.split('\n').map(|l| l.trim_end_matches('\r')).collect();
        let start_line = num_usize(args.get("startLine"), 1).max(1).min(orig_lines.len().max(1));
        let end_line = num_usize(args.get("endLine"), orig_lines.len())
            .max(start_line)
            .min(orig_lines.len());
        let snippet = if orig_lines.is_empty() {
            String::new()
        } else {
            orig_lines[start_line - 1..end_line].join("\n")
        };
        let ws = path
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(Self::default_workspace);
        let bn = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&target_path)
            .to_string();
        let mut cue_files = vec![target_path.clone()];
        cue_files.extend(context_files.iter().cloned());
        let cue_block =
            build_kv_bounded_cue_hints(Path::new(&ws), &cue_files, &instruction, self.kv_cue_budget());
        let cue_section = if cue_block.is_empty() {
            String::new()
        } else {
            format!("\n\n{cue_block}")
        };
        let enable_syntax = args.get("syntaxCheck").and_then(Value::as_bool).unwrap_or(false);
        let (res, pending_telemetry) = self
            .llm
            .run_deferred(LlmRequest {
                mode: "edit".into(),
                prompt: format!(
                    "Target file: {target_path} (lines {start_line}-{end_line} of {})\nInstruction: {instruction}{cue_section}\n\n=== TARGET FILE SNIPPET ===\n{snippet}",
                    orig_lines.len()
                ),
                system_prompt: "You are a precise code editor. Return ONLY a valid JSON object (no prose) of the form:\n{\"summary\":\"one concise sentence\",\"edits\":[{\"target\":\"exact verbatim substring from the file\",\"replacement\":\"replacement text\"}]}\nRules: Every 'target' MUST appear verbatim and uniquely in the target file snippet.".into(),
                files: context_files,
                summary: format!("Local edit: {bn}"),
                workspace_hint: ws,
                num_predict: 6144,
                timeout_ms: 45_000,
            })
            .await;
        if res.is_error || res.text.trim().is_empty() {
            self.llm.finalize_deferred_telemetry(pending_telemetry, false);
            self.record_calibration_outcome("execute:edit_file", args, &res, false);
            self.record_local_failure("execute:edit_file", args);
            return ToolCallOutput {
                is_error: true,
                text: if res.text.is_empty() {
                    "local_edit_file: empty model output".into()
                } else {
                    res.text
                },
                op: "execute:edit_file".into(),
            };
        }
        let Some(parsed) = parse_json_object_loose(&res.text) else {
            self.llm.finalize_deferred_telemetry(pending_telemetry, false);
            self.record_calibration_outcome("execute:edit_file", args, &res, false);
            self.record_oscillation_step("execute:edit_file", args, &original, Some("invalid_json"), 0);
            self.record_local_failure("execute:edit_file", args);
            return ToolCallOutput {
                is_error: true,
                text: format!(
                    "local_edit_file: model returned invalid JSON. Snippet: {}",
                    res.text.chars().take(240).collect::<String>()
                ),
                op: "execute:edit_file".into(),
            };
        };
        let edits: Vec<TextPatch> = parsed
            .get("edits")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|e| {
                        Some(TextPatch {
                            target: e.get("target").and_then(Value::as_str)?.to_string(),
                            replacement: e.get("replacement").and_then(Value::as_str)?.to_string(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        if edits.is_empty() {
            self.llm.finalize_deferred_telemetry(pending_telemetry, false);
            self.record_calibration_outcome("execute:edit_file", args, &res, false);
            self.record_oscillation_step("execute:edit_file", args, &original, Some("empty_edits"), 0);
            self.record_local_failure("execute:edit_file", args);
            return ToolCallOutput {
                is_error: true,
                text: "local_edit_file: model returned empty edits array".into(),
                op: "execute:edit_file".into(),
            };
        }
        let applied = apply_text_patches(&original, &edits, false);
        if !applied.ok {
            self.llm.finalize_deferred_telemetry(pending_telemetry, false);
            self.record_calibration_outcome("execute:edit_file", args, &res, false);
            self.record_oscillation_step(
                "execute:edit_file",
                args,
                &original,
                Some(&applied.errors.join("; ")),
                0,
            );
            self.record_local_failure("execute:edit_file", args);
            return ToolCallOutput {
                is_error: true,
                text: format!(
                    "local_edit_file: {} (file unchanged)",
                    applied.errors.join("; ")
                ),
                op: "execute:edit_file".into(),
            };
        }
        if let Err(e) = write_file_atomic(&path, &applied.content) {
            self.llm.finalize_deferred_telemetry(pending_telemetry, false);
            return ToolCallOutput {
                is_error: true,
                text: format!("local_edit_file: write failed: {e}"),
                op: "execute:edit_file".into(),
            };
        }
        if enable_syntax {
            let (syn_ok, syn_err) = run_syntax_check(&path);
            if !syn_ok {
                let _ = write_file_atomic(&path, &original);
                self.llm.finalize_deferred_telemetry(pending_telemetry, false);
                self.record_calibration_outcome("execute:edit_file", args, &res, false);
                self.record_oscillation_step("execute:edit_file", args, &original, Some("syntax_error"), 0);
                self.record_local_failure("execute:edit_file", args);
                return ToolCallOutput {
                    is_error: true,
                    text: format!("local_edit_file: syntax-error (rolled back): {syn_err}"),
                    op: "execute:edit_file".into(),
                };
            }
        }
        self.llm.finalize_deferred_telemetry(pending_telemetry, true);
        self.record_calibration_outcome("execute:edit_file", args, &res, true);
        let diff = build_compact_diff_summary(&original, &applied.content, 24);
        self.record_oscillation_step(
            "execute:edit_file",
            args,
            &applied.content,
            None,
            diff.added_count + diff.removed_count,
        );
        let summary_line = parsed
            .get("summary")
            .and_then(Value::as_str)
            .unwrap_or("Applied edits");
        ToolCallOutput {
            is_error: false,
            text: format!(
                "EDITED: {target_path} ({} edit(s), +{}/-{} lines near L{})\nSummary: {summary_line}\n{}",
                edits.len(),
                diff.added_count,
                diff.removed_count,
                diff.start_line,
                diff.preview
            ),
            op: "execute:edit_file".into(),
        }
    }

    async fn handle_test_fix_loop(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let command = extract_str_arg(args, &["command"]);
        let cwd = {
            let c = extract_str_arg(args, &["cwd", "repoDir"]);
            if c.is_empty() {
                Self::default_workspace()
            } else {
                c
            }
        };
        if command.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "test_fix_loop: command is required".into(),
                op: "execute:test_fix_loop".into(),
            };
        }
        let files = str_array(args.get("files"));
        let max_iters = num_usize(args.get("maxIters"), 4).clamp(1, 8);
        let work_dir = PathBuf::from(&cwd);
        let Ok(canon_work_dir) = fs::canonicalize(&work_dir) else {
            return ToolCallOutput {
                is_error: true,
                text: format!("test_fix_loop: invalid working directory: {cwd}"),
                op: "execute:test_fix_loop".into(),
            };
        };
        let resolve_confined_file = |raw: &str| -> Option<PathBuf> {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            let rel = Path::new(trimmed);
            if rel.is_absolute() || rel.components().any(|c| matches!(c, Component::ParentDir)) {
                return None;
            }
            let joined = canon_work_dir.join(rel);
            let canon = fs::canonicalize(&joined).ok()?;
            if !canon.starts_with(&canon_work_dir) || !canon.is_file() {
                return None;
            }
            if is_sensitive_write_path(&canon.to_string_lossy()) {
                return None;
            }
            Some(canon)
        };
        let allowed: HashSet<String> = files
            .iter()
            .filter_map(|f| resolve_confined_file(f))
            .map(|p| p.to_string_lossy().to_ascii_lowercase())
            .collect();

        let (mut code, mut last_err) = match run_shell_command(&command, &canon_work_dir) {
            Ok(v) => v,
            Err(e) => {
                return ToolCallOutput {
                    is_error: true,
                    text: format!("test_fix_loop: failed to run command: {e}"),
                    op: "execute:test_fix_loop".into(),
                };
            }
        };

        if code == 0 {
            return ToolCallOutput {
                is_error: false,
                text: format!("PASS on iter 1 (0 edits needed). Command: {command}"),
                op: "execute:test_fix_loop".into(),
            };
        }

        let mut changed = Vec::new();
        let mut iter = 0usize;
        while iter < max_iters && code != 0 {
            iter += 1;
            let mut file_blocks = Vec::new();
            for f in &files {
                if let Some(abs) = resolve_confined_file(f) {
                    if let Ok(content) = read_file_bounded(&abs, 8000) {
                        file_blocks.push(format!("=== FILE: {f} ===\n{content}"));
                    }
                }
            }
            let err_tail: String = if last_err.len() > 6000 {
                let start = last_err.len() - 6000;
                let mut s = start;
                while s < last_err.len() && !last_err.is_char_boundary(s) {
                    s += 1;
                }
                format!("...(truncated)\n{}", &last_err[s..])
            } else {
                last_err.clone()
            };
            let (llm_res, pending_telemetry) = self
                .llm
                .run_deferred(LlmRequest {
                    mode: "test-fix".into(),
                    prompt: format!(
                        "Test command: {command}\nExit code: {code}\nError output:\n{err_tail}\n\n{}\n\nProvide minimal fix. Output strict JSON.",
                        file_blocks.join("\n\n")
                    ),
                    system_prompt: "You are a test-fix assistant. Output ONLY valid JSON:\n{\"summary\":\"brief\",\"fileEdits\":[{\"path\":\"relative/path\",\"target\":\"exact text\",\"replacement\":\"new text\"}]}".into(),
                    files: Vec::new(),
                    summary: format!("Test-fix iter {iter}"),
                    workspace_hint: cwd.clone(),
                    num_predict: 4096,
                    timeout_ms: 45_000,
                })
                .await;
            if llm_res.is_error {
                self.llm.finalize_deferred_telemetry(pending_telemetry, false);
                self.record_calibration_outcome("execute:test_fix_loop", args, &llm_res, false);
                self.record_local_failure("execute:test_fix_loop", args);
                return ToolCallOutput {
                    is_error: true,
                    text: format!("FAIL after {iter} iteration(s): LLM error: {}", llm_res.text),
                    op: "execute:test_fix_loop".into(),
                };
            }
            let Some(parsed) = parse_json_object_loose(&llm_res.text) else {
                self.llm.finalize_deferred_telemetry(pending_telemetry, false);
                self.record_calibration_outcome("execute:test_fix_loop", args, &llm_res, false);
                self.record_oscillation_step("execute:test_fix_loop", args, &last_err, Some("invalid_json"), 0);
                self.record_local_failure("execute:test_fix_loop", args);
                return ToolCallOutput {
                    is_error: true,
                    text: format!("FAIL after {iter} iteration(s): LLM returned invalid JSON"),
                    op: "execute:test_fix_loop".into(),
                };
            };
            let Some(file_edits) = parsed.get("fileEdits").and_then(Value::as_array) else {
                self.llm.finalize_deferred_telemetry(pending_telemetry, false);
                self.record_calibration_outcome("execute:test_fix_loop", args, &llm_res, false);
                self.record_oscillation_step("execute:test_fix_loop", args, &last_err, Some("missing_file_edits"), 0);
                self.record_local_failure("execute:test_fix_loop", args);
                return ToolCallOutput {
                    is_error: true,
                    text: format!("FAIL after {iter} iteration(s): missing fileEdits array"),
                    op: "execute:test_fix_loop".into(),
                };
            };
            let mut applied_count = 0usize;
            for fe in file_edits {
                let Some(ep) = fe.get("path").and_then(Value::as_str).map(str::trim) else {
                    continue;
                };
                let Some(tgt) = fe.get("target").and_then(Value::as_str) else { continue };
                let Some(rep) = fe.get("replacement").and_then(Value::as_str) else { continue };
                let Some(abs_edit) = resolve_confined_file(ep) else {
                    continue;
                };
                let key = abs_edit.to_string_lossy().to_ascii_lowercase();
                if !allowed.is_empty() && !allowed.contains(&key) {
                    continue;
                }
                let orig = fs::read_to_string(&abs_edit).unwrap_or_default();
                let patched = apply_text_patches(
                    &orig,
                    &[TextPatch {
                        target: tgt.to_string(),
                        replacement: rep.to_string(),
                    }],
                    false,
                );
                if !patched.ok {
                    continue;
                }
                if write_file_atomic(&abs_edit, &patched.content).is_err() {
                    continue;
                }
                let (syn_ok, _) = run_syntax_check(&abs_edit);
                if !syn_ok {
                    let _ = write_file_atomic(&abs_edit, &orig);
                    continue;
                }
                if !changed.iter().any(|c| c == ep) {
                    changed.push(ep.to_string());
                }
                applied_count += 1;
            }
            if applied_count == 0 {
                self.llm.finalize_deferred_telemetry(pending_telemetry, false);
                self.record_calibration_outcome("execute:test_fix_loop", args, &llm_res, false);
                self.record_local_failure("execute:test_fix_loop", args);
                return ToolCallOutput {
                    is_error: true,
                    text: format!(
                        "FAIL after {iter} iteration(s): no valid edits could be applied. Last error:\n{}",
                        err_tail.chars().take(500).collect::<String>()
                    ),
                    op: "execute:test_fix_loop".into(),
                };
            }
            self.llm.finalize_deferred_telemetry(pending_telemetry, true);
            if let Ok((next_code, next_out)) = run_shell_command(&command, &canon_work_dir) {
                self.record_calibration_outcome(
                    "execute:test_fix_loop",
                    args,
                    &llm_res,
                    next_code == 0,
                );
                let err_sig = (next_code != 0).then(|| next_out.lines().next().unwrap_or("test_failed"));
                self.record_oscillation_step(
                    "execute:test_fix_loop",
                    args,
                    &next_out,
                    err_sig,
                    applied_count.saturating_mul(4),
                );
                code = next_code;
                last_err = next_out;
            } else {
                break;
            }
        }

        if code == 0 {
            ToolCallOutput {
                is_error: false,
                text: format!(
                    "PASS after {iter} iteration(s). Files changed: {}. Command: {command}",
                    changed.join(", ")
                ),
                op: "execute:test_fix_loop".into(),
            }
        } else {
            self.record_local_failure("execute:test_fix_loop", args);
            ToolCallOutput {
                is_error: true,
                text: format!(
                    "FAIL after {iter} iteration(s) (max {max_iters}). Files changed: {}. Last error:\n{}",
                    if changed.is_empty() {
                        "(none)".into()
                    } else {
                        changed.join(", ")
                    },
                    last_err.chars().take(800).collect::<String>()
                ),
                op: "execute:test_fix_loop".into(),
            }
        }
    }

    fn handle_agent_start(&self, args: &Map<String, Value>) -> ToolCallOutput {
        if let Some(disabled) = check_training_disabled_reason(&self.store) {
            self.record_local_failure("agent:start", args);
            return ToolCallOutput {
                is_error: true,
                text: format!(
                    "Local AI disabled ({disabled}). Local models cannot be used right now—proceed directly on the cloud model."
                ),
                op: "agent:start".into(),
            };
        }
        let (max_slots_raw, fast_slots, heavy_slots, backpressure_active, all_shed) =
            self.query_live_army_capacity();
        if all_shed || (max_slots_raw == 0 && backpressure_active) {
            self.record_local_failure("agent:start", args);
            return ToolCallOutput {
                is_error: true,
                text: "Local GPU/cluster pool is shedding under KV/VRAM backpressure (0 slots available); retry shortly or escalate to cloud.".into(),
                op: "agent:start".into(),
            };
        }
        let max_slots = max_slots_raw.max(1);
        let Some(tasks_arr) = args.get("tasks").and_then(Value::as_array) else {
            return ToolCallOutput {
                is_error: true,
                text: "local_agent(start): empty tasks array".into(),
                op: "agent:start".into(),
            };
        };
        if tasks_arr.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_agent(start): empty tasks array".into(),
                op: "agent:start".into(),
            };
        }

        let agents_dir = self.store.state_dir().join("agents");
        let _ = fs::create_dir_all(&agents_dir);
        let caller_harness = detect_caller_platform("");
        let caller_model = detect_caller_model("", &caller_harness);
        let caller_chat_id = detect_caller_chat_id("", &caller_harness);
        let runner_js = self
            .store
            .resolve_repo_root()
            .join("local-aide")
            .join("scripts")
            .join("local-agent-runner.mjs");
        let self_exe = env::current_exe().ok();

        let mut launched = Vec::new();
        for (i, task_val) in tasks_arr.iter().take(max_slots).enumerate() {
            let empty_map = Map::new();
            let t = task_val.as_object().unwrap_or(&empty_map);
            let job_id = format!("la-{}-{}", i + 1, new_job_id());
            let label = format!("local-{}", i + 1);
            let name = {
                let n = extract_str_arg(t, &["name"]);
                if n.is_empty() { label.clone() } else { n }
            };
            let ws = {
                let w = extract_str_arg(t, &["workspace"]);
                if w.is_empty() { Self::default_workspace() } else { w }
            };
            let owns = str_array(t.get("owns"));
            let read_roots = str_array(t.get("readRoots"));
            let output_path = extract_str_arg(t, &["outputPath"]);
            let verify_cmd = extract_str_arg(t, &["verifyCommand"]);
            let max_steps = num_usize(t.get("maxSteps"), 60).clamp(1, 100);
            let prompt = extract_str_arg(t, &["prompt"]);
            let explicit_tier = oflo_core::ModelTier::parse_loose(&extract_str_arg(t, &["tier"]));
            let resolved_tier = if explicit_tier == oflo_core::ModelTier::Auto {
                match oflo_core::classify_swarm_brief(&name, "", &prompt) {
                    oflo_core::SwarmTaskClass::HardCloudOnly => oflo_core::ModelTier::Heavy,
                    _ => oflo_core::ModelTier::Auto,
                }
            } else {
                explicit_tier
            };
            let now = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);

            let mut state_obj = json!({
                "jobId": job_id,
                "label": label,
                "name": name,
                "prompt": prompt,
                "tier": resolved_tier.as_str(),
                "owns": owns,
                "workspace": ws,
                "callerHarness": caller_harness,
                "callerModel": caller_model,
                "callerChatId": caller_chat_id,
                "maxSteps": max_steps,
                "status": "queued",
                "step": 0,
                "lastAction": "queued",
                "recentActions": [],
                "filesChanged": [],
                "summary": "",
                "error": "",
                "lastToolError": "",
                "createdAt": now,
                "updatedAt": now,
            });
            if let Some(m) = state_obj.as_object_mut() {
                if !read_roots.is_empty() {
                    m.insert("readRoots".into(), json!(read_roots));
                }
                if !output_path.is_empty() {
                    m.insert("outputPath".into(), json!(output_path));
                }
                if !verify_cmd.is_empty() {
                    m.insert("verifyCommand".into(), json!(verify_cmd));
                }
            }

            let job_file = agents_dir.join(format!("{job_id}.json"));
            let _ = write_file_atomic(
                &job_file,
                &(serde_json::to_string_pretty(&state_obj).unwrap_or_default() + "\n"),
            );

            // Spawn detached worker (prefer native oflo-mcp agent-worker, or fallback runner script)
            let mut spawned = false;
            if let Some(ref exe) = self_exe {
                let mut cmd = Command::new(exe);
                cmd.args(["agent-worker", "--job-file"])
                    .arg(&job_file)
                    .env("LOCAL_AIDE_STATE_DIR", self.store.state_dir())
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                hide_window(&mut cmd);
                if cmd.spawn().is_ok() {
                    spawned = true;
                }
            }
            if !spawned && runner_js.is_file() {
                let mut cmd = Command::new("node");
                cmd.arg(&runner_js)
                    .arg("--job-file")
                    .arg(&job_file)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                hide_window(&mut cmd);
                let _ = cmd.spawn();
            }

            launched.push(json!({
                "jobId": job_id,
                "label": label,
                "name": name,
                "owns": owns,
                "workspace": ws,
                "maxSteps": max_steps
            }));
        }

        self.telemetry.touch_session_files(false);
        let _ = fs::write(
            self.store.state_dir().join("last-agents.txt"),
            Utc::now().to_rfc3339(),
        );

        let free_slots = max_slots.saturating_sub(launched.len());
        let deferred_count = tasks_arr.len().saturating_sub(launched.len());
        let job_ids: Vec<Value> = launched
            .iter()
            .filter_map(|x| x.get("jobId").cloned())
            .collect();
        let payload = json!({
            "jobIds": job_ids,
            "maxSlots": max_slots,
            "effectiveMaxParallelAgents": max_slots,
            "fastTierHealthySlots": fast_slots,
            "heavyTierHealthySlots": heavy_slots,
            "freeSlots": free_slots,
            "deferredCount": deferred_count,
            "backpressureActive": backpressure_active,
            "agents": launched,
        });
        ToolCallOutput {
            is_error: false,
            text: serde_json::to_string_pretty(&payload).unwrap_or_default(),
            op: "agent:start".into(),
        }
    }

    fn handle_agent_status(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let max_slots = self.max_local_slots();
        let agents_dir = self.store.state_dir().join("agents");
        let _ = fs::create_dir_all(&agents_dir);
        let mut ids = str_array(args.get("jobIds"));
        if ids.is_empty() {
            let mut entries: Vec<(String, std::time::SystemTime)> = fs::read_dir(&agents_dir)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    if p.extension().and_then(|s| s.to_str()) != Some("json") {
                        return None;
                    }
                    let stem = p.file_stem()?.to_str()?.to_string();
                    let mt = e.metadata().ok()?.modified().ok()?;
                    Some((stem, mt))
                })
                .collect();
            entries.sort_by_key(|b| std::cmp::Reverse(b.1));
            ids = entries.into_iter().take(max_slots.max(8)).map(|(id, _)| id).collect();
        }
        let statuses: Vec<Value> = ids
            .iter()
            .map(|jid| read_agent_status_formatted(&agents_dir, jid))
            .collect();
        let active_count = statuses.iter().filter(|s| is_agent_active(s)).count();
        let completed: Vec<Value> = statuses
            .iter()
            .filter(|s| {
                matches!(
                    s.get("status").and_then(Value::as_str),
                    Some("done" | "error" | "stopped")
                )
            })
            .filter_map(|s| s.get("jobId").cloned())
            .collect();
        let free_slots = max_slots.saturating_sub(active_count);
        let payload = json!({
            "activeCount": active_count,
            "maxSlots": max_slots,
            "freeSlots": free_slots,
            "completedJobIds": completed,
            "slotAvailableNotice": if free_slots > 0 {
                format!("{free_slots} of {max_slots} local slots are free for the next tedious task.")
            } else {
                String::new()
            },
            "agents": statuses,
        });
        ToolCallOutput {
            is_error: false,
            text: serde_json::to_string_pretty(&payload).unwrap_or_default(),
            op: "agent:status".into(),
        }
    }

    async fn handle_agent_wait(&self, args: &Map<String, Value>) -> ToolCallOutput {
        let max_slots = self.max_local_slots();
        let agents_dir = self.store.state_dir().join("agents");
        let ids = str_array(args.get("jobIds"));
        if ids.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_agent(wait): empty jobIds".into(),
                op: "agent:wait".into(),
            };
        }
        let default_mode = if ids.len() > 1 { "any" } else { "all" };
        let wait_mode = match args
            .get("waitMode")
            .and_then(Value::as_str)
            .unwrap_or(default_mode)
            .to_ascii_lowercase()
            .as_str()
        {
            "all" => "all",
            _ => "any",
        };
        let timeout_sec = num_usize(args.get("timeoutSec"), 45).clamp(1, 120);
        let deadline = Instant::now() + Duration::from_secs(timeout_sec as u64);

        let mut cur: Vec<Value> = ids
            .iter()
            .map(|jid| read_agent_status_formatted(&agents_dir, jid))
            .collect();
        loop {
            let should_continue = if wait_mode == "any" {
                cur.iter().all(is_agent_active)
            } else {
                cur.iter().any(is_agent_active)
            };
            if !should_continue || Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
            cur = ids
                .iter()
                .map(|jid| read_agent_status_formatted(&agents_dir, jid))
                .collect();
        }

        let active_count = cur.iter().filter(|s| is_agent_active(s)).count();
        let newly_completed: Vec<Value> = cur
            .iter()
            .filter(|s| !is_agent_active(s))
            .filter_map(|s| s.get("jobId").cloned())
            .collect();
        let free_slots = max_slots.saturating_sub(active_count);
        let payload = json!({
            "waitMode": wait_mode,
            "newlyCompleted": newly_completed,
            "activeCount": active_count,
            "maxSlots": max_slots,
            "freeSlots": free_slots,
            "slotAvailableNotice": if free_slots > 0 {
                format!("{free_slots} of {max_slots} local slots are free.")
            } else {
                String::new()
            },
            "agents": cur,
        });
        ToolCallOutput {
            is_error: false,
            text: serde_json::to_string_pretty(&payload).unwrap_or_default(),
            op: "agent:wait".into(),
        }
    }

    async fn handle_agent_swarm(&self, args: &Map<String, Value>) -> ToolCallOutput {
        if let Some(disabled) = check_training_disabled_reason(&self.store) {
            self.record_local_failure("agent:swarm", args);
            return ToolCallOutput {
                is_error: true,
                text: format!(
                    "Local AI disabled ({disabled}). Proceed directly on the cloud model."
                ),
                op: "agent:swarm".into(),
            };
        }
        let Some(tasks) = args.get("tasks").and_then(Value::as_array) else {
            return ToolCallOutput {
                is_error: true,
                text: "local_agent(swarm): empty tasks array".into(),
                op: "agent:swarm".into(),
            };
        };
        if tasks.is_empty() {
            return ToolCallOutput {
                is_error: true,
                text: "local_agent(swarm): empty tasks array".into(),
                op: "agent:swarm".into(),
            };
        }
        let sys_prompt = extract_str_arg(args, &["systemPrompt"]);
        let swarm_chunk_size = self.max_local_slots().max(1);
        let mut results = Vec::new();
        let mut had_llm_error = false;
        for (chunk_idx, chunk) in tasks.chunks(swarm_chunk_size).enumerate() {
            let mut futs = Vec::new();
            for (idx, tval) in chunk.iter().enumerate() {
                let empty = Map::new();
                let t = tval.as_object().unwrap_or(&empty);
                let label = {
                    let n = extract_str_arg(t, &["name"]);
                    if n.is_empty() {
                        format!("local-worker-{}", chunk_idx * swarm_chunk_size + idx + 1)
                    } else {
                        n
                    }
                };
                let prompt = extract_str_arg(t, &["prompt"]);
                let files = str_array(t.get("files"));
                let llm = Arc::clone(&self.llm);
                let sp = sys_prompt.clone();
                futs.push(async move {
                    if prompt.is_empty() && files.is_empty() {
                        return (None, format!("### {label}\n[error] empty prompt"));
                    }
                    let res = llm
                        .run(LlmRequest {
                            mode: "swarm".into(),
                            prompt,
                            system_prompt: sp,
                            files,
                            summary: format!("Swarm: {label}"),
                            workspace_hint: Self::default_workspace(),
                            num_predict: 2048,
                            timeout_ms: 45_000,
                        })
                        .await;
                    let formatted = format!(
                        "### {label}{}\n{}",
                        if res.is_error { " [error]" } else { "" },
                        res.text
                    );
                    (Some(res), formatted)
                });
            }
            let batch_out = futures_util::future::join_all(futs).await;
            for (res_opt, txt) in batch_out {
                if let Some(res) = res_opt {
                    self.record_calibration_outcome("agent:swarm", args, &res, !res.is_error);
                    if res.is_error {
                        had_llm_error = true;
                    }
                }
                results.push(txt);
            }
        }
        if had_llm_error {
            self.record_local_failure("agent:swarm", args);
        }
        self.telemetry.touch_session_files(true);
        let _ = fs::write(
            self.store.state_dir().join("last-swarm.txt"),
            Utc::now().to_rfc3339(),
        );
        ToolCallOutput {
            is_error: false,
            text: results.join("\n\n"),
            op: "agent:swarm".into(),
        }
    }
}

fn read_agent_status_formatted(agents_dir: &Path, job_id: &str) -> Value {
    let fp = agents_dir.join(format!("{job_id}.json"));
    if !fp.is_file() {
        return json!({ "jobId": job_id, "status": "not_found" });
    }
    let Ok(raw) = fs::read_to_string(&fp) else {
        return json!({ "jobId": job_id, "status": "read_error" });
    };
    let Ok(st) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) else {
        return json!({ "jobId": job_id, "status": "read_error" });
    };
    let mut out = json!({
        "jobId": st.get("jobId").cloned().unwrap_or_else(|| json!(job_id)),
        "label": st.get("label").cloned().unwrap_or(json!("")),
        "name": st.get("name").cloned().unwrap_or(json!("")),
        "status": st.get("status").cloned().unwrap_or(json!("unknown")),
        "step": st.get("step").cloned().unwrap_or(json!(0)),
        "maxSteps": st.get("maxSteps").cloned().unwrap_or(json!(60)),
        "lastAction": st.get("lastAction").cloned().unwrap_or(json!("")),
        "filesChanged": st.get("filesChanged").cloned().unwrap_or_else(|| json!([])),
        "tokensPerSec": st.get("tokensPerSec").cloned().unwrap_or(json!(0)),
        "summary": st.get("summary").cloned().unwrap_or(json!("")),
        "error": st.get("error").cloned().unwrap_or(json!("")),
    });
    if let Some(m) = out.as_object_mut() {
        if let Some(dp) = st.get("deliverablePath").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            m.insert("deliverablePath".into(), json!(dp));
        }
        if let Some(le) = st.get("lastToolError").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            m.insert("lastToolError".into(), json!(le));
        }
        if let Some(arr) = st.get("recentActions").and_then(Value::as_array) {
            if !arr.is_empty() {
                let start = arr.len().saturating_sub(6);
                m.insert("recentActions".into(), Value::Array(arr[start..].to_vec()));
            }
        }
    }
    out
}

fn is_agent_active(st: &Value) -> bool {
    matches!(
        st.get("status").and_then(Value::as_str),
        Some("queued" | "running")
    )
}

fn str_array(val: Option<&Value>) -> Vec<String> {
    val.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

fn num_usize(val: Option<&Value>, fallback: usize) -> usize {
    val.and_then(|v| {
        v.as_u64()
            .map(|n| n as usize)
            .or_else(|| v.as_f64().filter(|f| *f >= 0.0).map(|f| f as usize))
    })
    .unwrap_or(fallback)
}

fn wants_deep_analysis(prompt: &str) -> bool {
    let low = prompt.to_ascii_lowercase();
    [
        "explain",
        "analyze",
        "why",
        "fix",
        "diagnose",
        "compare",
        "bug",
        "review",
        "audit",
        "refactor",
        "root cause",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

fn run_program(exe: &str, args: &[&str], cwd: Option<&Path>) -> Result<(i32, String, String), String> {
    let mut cmd = Command::new(exe);
    cmd.args(args);
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    hide_window(&mut cmd);
    let out = cmd.output().map_err(|e| e.to_string())?;
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    Ok((code, stdout, stderr))
}

fn run_shell_command(command: &str, cwd: &Path) -> Result<(i32, String), String> {
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("powershell.exe");
        c.args(["-NoProfile", "-NonInteractive", "-Command", command]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", command]);
        c
    };
    cmd.current_dir(cwd);
    hide_window(&mut cmd);
    let out = cmd.output().map_err(|e| e.to_string())?;
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let combined = if stderr.trim().is_empty() {
        stdout.trim().to_string()
    } else if stdout.trim().is_empty() {
        stderr.trim().to_string()
    } else {
        format!("{}\n{}", stdout.trim(), stderr.trim())
    };
    Ok((code, combined))
}
