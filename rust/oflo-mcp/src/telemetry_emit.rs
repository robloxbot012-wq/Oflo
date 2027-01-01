use chrono::Utc;
use oflo_core::{ModelPricingService, OfloConfigStore, TelemetryEvent};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Duration;

static DETECTED_MCP_CLIENT: OnceLock<RwLock<String>> = OnceLock::new();

fn mcp_client_cell() -> &'static RwLock<String> {
    DETECTED_MCP_CLIENT.get_or_init(|| RwLock::new(String::new()))
}

pub fn set_detected_mcp_client_name(name: &str) {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(mut guard) = mcp_client_cell().write() {
        *guard = trimmed.to_string();
    }
}

pub fn get_detected_mcp_client_name() -> String {
    mcp_client_cell()
        .read()
        .map(|g| g.clone())
        .unwrap_or_default()
}

pub const KNOWN_HARNESS_IDS: &[&str] = &[
    "antigravity",
    "cursor",
    "claude",
    "codex",
    "vscode",
    "windsurf",
    "cline",
    "opencode",
    "roocode",
    "continue",
    "aider",
    "zed",
    "gemini-cli",
    "kilocode",
];

pub fn classify_client_hint(raw: &str) -> &'static str {
    let v = raw.trim().to_ascii_lowercase();
    if v.is_empty() {
        return "";
    }
    if v == "gemini-cli"
        || v == "gemini_cli"
        || v == "geminicli"
        || v.contains("gemini-cli")
        || v.contains("gemini_cli")
        || v.contains("gemini cli")
    {
        return "gemini-cli";
    }
    if v == "roocode"
        || v == "roo-code"
        || v == "roo_code"
        || v == "roo"
        || v.contains("roocode")
        || v.contains("roo-code")
        || v.contains("roo_code")
        || v.contains("roo-cline")
        || v.contains("roo code")
    {
        return "roocode";
    }
    if v == "kilocode"
        || v == "kilo-code"
        || v == "kilo_code"
        || v == "kilo"
        || v.contains("kilocode")
        || v.contains("kilo-code")
        || v.contains("kilo_code")
        || v.contains("kilo code")
    {
        return "kilocode";
    }
    if v == "opencode"
        || v == "open-code"
        || v == "open_code"
        || v.contains("opencode")
        || v.contains("open-code")
    {
        return "opencode";
    }
    if v == "cline" || v.contains("cline") || v.contains("claude-dev") {
        return "cline";
    }
    if v == "antigravity"
        || v == "agy"
        || v == "gemini"
        || v.contains("antigravity")
        || v.contains("gemini")
    {
        return "antigravity";
    }
    if v == "grok"
        || v == "grok-build"
        || v == "grok_build"
        || v == "grokbuild"
        || v.contains("grok")
        || v.contains("xai")
    {
        return "grok";
    }
    if v == "cursor" || v.contains("cursor") {
        return "cursor";
    }
    if v == "claude"
        || v == "claude-code"
        || v == "claude_code"
        || v == "claudecode"
        || v.contains("claude")
    {
        return "claude";
    }
    if v == "codex" || v == "codex-cli" || v == "codex_cli" || v.contains("codex") {
        return "codex";
    }
    if v == "windsurf" || v == "codeium" || v.contains("windsurf") || v.contains("codeium") {
        return "windsurf";
    }
    if v == "continue"
        || v == "continue-dev"
        || v == "continue.dev"
        || v.contains("continue.dev")
        || v.contains("continue-dev")
    {
        return "continue";
    }
    if v == "aider" || v.contains("aider") {
        return "aider";
    }
    if v == "zed"
        || v == "zed-editor"
        || v == "zed_editor"
        || v.contains("zed-editor")
        || v.contains("zed.dev")
        || v.starts_with("zed ")
        || v.starts_with("zed/")
    {
        return "zed";
    }
    if v == "vscode"
        || v == "vs-code"
        || v == "vs_code"
        || v == "copilot"
        || v == "visual studio code"
        || v.contains("vscode")
        || v.contains("vs-code")
        || v.contains("copilot")
    {
        return "vscode";
    }
    if v == "cli" || v == "terminal" || v == "shell" {
        return "cli";
    }
    ""
}

fn env_non_empty(key: &str) -> Option<String> {
    env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn detect_caller_platform(explicit: &str) -> String {
    let direct = if !explicit.trim().is_empty() {
        classify_client_hint(explicit)
    } else if let Some(p) = env_non_empty("LOCAL_AIDE_PLATFORM") {
        classify_client_hint(&p)
    } else {
        ""
    };
    if !direct.is_empty() {
        return direct.to_string();
    }

    let mcp_name = get_detected_mcp_client_name();
    let mcp_hint = if !mcp_name.is_empty() {
        classify_client_hint(&mcp_name)
    } else if let Some(p) = env_non_empty("LOCAL_AIDE_MCP_CLIENT") {
        classify_client_hint(&p)
    } else {
        ""
    };
    if !mcp_hint.is_empty() {
        return mcp_hint.to_string();
    }

    if env_non_empty("GEMINI_CLI").is_some() || env_non_empty("GEMINI_CLI_SESSION_ID").is_some() {
        return "gemini-cli".into();
    }
    for k in [
        "ANTIGRAVITY_CONVERSATION_ID",
        "ANTIGRAVITY_AGENT",
        "ANTIGRAVITY_SESSION_ID",
        "ANTIGRAVITY_WORKSPACE",
        "AGY_CONVERSATION_ID",
        "AGY_AGENT_ID",
    ] {
        if env_non_empty(k).is_some() {
            return "antigravity".into();
        }
    }
    let term_prog = env_non_empty("TERM_PROGRAM")
        .unwrap_or_default()
        .to_ascii_lowercase();
    for k in ["GROK_SESSION_ID", "GROK_AGENT_ID", "GROK_CLI", "GROK_BUILD", "XAI_AGENT"] {
        if env_non_empty(k).is_some() {
            return "grok".into();
        }
    }
    if term_prog.contains("grok") {
        return "grok".into();
    }
    for k in [
        "CURSOR_WORKSPACE",
        "CURSOR_TRACE_ID",
        "CURSOR_AGENT",
        "CURSOR_SESSION_ID",
        "CURSOR_VERSION",
    ] {
        if env_non_empty(k).is_some() {
            return "cursor".into();
        }
    }
    if term_prog == "cursor"
        || env_non_empty("VSCODE_GIT_ASKPASS_NODE")
            .is_some_and(|v| v.to_ascii_lowercase().contains("cursor"))
        || env_non_empty("VSCODE_IPC_HOOK_CLI")
            .is_some_and(|v| v.to_ascii_lowercase().contains("cursor"))
    {
        return "cursor".into();
    }
    if env_non_empty("WINDSURF_SESSION_ID").is_some()
        || env_non_empty("WINDSURF_WORKSPACE").is_some()
        || term_prog == "windsurf"
    {
        return "windsurf".into();
    }
    if env_non_empty("ROOCODE_TASK_ID").is_some()
        || env_non_empty("ROOCODE_SESSION_ID").is_some()
        || env_non_empty("ROO_CODE_SESSION_ID").is_some()
    {
        return "roocode".into();
    }
    if env_non_empty("KILOCODE_TASK_ID").is_some()
        || env_non_empty("KILOCODE_SESSION_ID").is_some()
        || env_non_empty("KILO_CODE_SESSION_ID").is_some()
    {
        return "kilocode".into();
    }
    if env_non_empty("CLINE_TASK_ID").is_some() || env_non_empty("CLINE_SESSION_ID").is_some() {
        return "cline".into();
    }
    if env_non_empty("OPENCODE_SESSION_ID").is_some() || env_non_empty("OPENCODE").is_some() {
        return "opencode".into();
    }
    if env_non_empty("CONTINUE_SESSION_ID").is_some()
        || env_non_empty("CONTINUE_GLOBAL_DIR").is_some()
    {
        return "continue".into();
    }
    if env_non_empty("AIDER_CHAT_HISTORY_FILE").is_some() || env_non_empty("AIDER_MODEL").is_some()
    {
        return "aider".into();
    }
    if env_non_empty("ZED_TERM").is_some()
        || env_non_empty("ZED_SESSION_ID").is_some()
        || env_non_empty("ZED_THREAD_ID").is_some()
        || term_prog == "zed"
    {
        return "zed".into();
    }
    for k in [
        "CLAUDECODE",
        "CLAUDE_PROJECT_DIR",
        "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_SESSION_ID",
    ] {
        if env_non_empty(k).is_some() {
            return "claude".into();
        }
    }
    if env_non_empty("CODEX_HOME").is_some()
        || env_non_empty("CODEX_THREAD_ID").is_some()
        || env_non_empty("CODEX_CI").is_some()
    {
        return "codex".into();
    }
    if env_non_empty("VSCODE_COPILOT_SESSION_ID").is_some()
        || env_non_empty("GITHUB_COPILOT_CHAT_ID").is_some()
        || term_prog == "vscode"
    {
        return "vscode".into();
    }

    "cli".into()
}

pub fn get_caller_tag(harness: &str) -> String {
    let p = detect_caller_platform(harness);
    if p == "antigravity" {
        return "gemini".into();
    }
    if p == "grok" {
        return "grok".into();
    }
    if KNOWN_HARNESS_IDS.contains(&p.as_str()) {
        return p;
    }
    "cli".into()
}

pub fn detect_caller_model(explicit: &str, caller_harness: &str) -> String {
    if !explicit.trim().is_empty() {
        return explicit.trim().to_string();
    }
    for k in ["LOCAL_AIDE_CALLER_MODEL", "OFLO_CALLER_MODEL"] {
        if let Some(v) = env_non_empty(k) {
            return v;
        }
    }
    let harness_keys: &[&str] = match classify_client_hint(caller_harness) {
        "antigravity" => &["ANTIGRAVITY_MODEL", "GEMINI_MODEL"],
        "cursor" => &["CURSOR_MODEL"],
        "claude" => &["ANTHROPIC_MODEL", "CLAUDE_MODEL"],
        "codex" => &["CODEX_MODEL", "OPENAI_MODEL"],
        "gemini-cli" => &["GEMINI_MODEL"],
        "aider" => &["AIDER_MODEL"],
        "opencode" => &["OPENCODE_MODEL"],
        "continue" => &["CONTINUE_MODEL"],
        "zed" => &["ZED_MODEL"],
        _ => &[],
    };
    for k in harness_keys {
        if let Some(v) = env_non_empty(k) {
            return v;
        }
    }
    for k in [
        "ANTIGRAVITY_MODEL",
        "CURSOR_MODEL",
        "ANTHROPIC_MODEL",
        "CLAUDE_MODEL",
        "OPENAI_MODEL",
        "CODEX_MODEL",
        "GEMINI_MODEL",
        "AIDER_MODEL",
        "OPENCODE_MODEL",
        "CONTINUE_MODEL",
        "ZED_MODEL",
        "LLM_MODEL",
    ] {
        if let Some(v) = env_non_empty(k) {
            return v;
        }
    }
    String::new()
}

pub fn detect_caller_chat_id(explicit: &str, caller_harness: &str) -> String {
    if !explicit.trim().is_empty() {
        return explicit.trim().to_string();
    }
    for k in ["LOCAL_AIDE_CALLER_CHAT_ID", "OFLO_CALLER_CHAT_ID"] {
        if let Some(v) = env_non_empty(k) {
            return v;
        }
    }
    let harness_keys: &[&str] = match classify_client_hint(caller_harness) {
        "antigravity" => &[
            "ANTIGRAVITY_CONVERSATION_ID",
            "AGY_CONVERSATION_ID",
            "ANTIGRAVITY_SESSION_ID",
        ],
        "cursor" => &["CURSOR_SESSION_ID", "CURSOR_TRACE_ID"],
        "claude" => &["CLAUDE_SESSION_ID"],
        "codex" => &["CODEX_THREAD_ID", "CODEX_SESSION_ID"],
        "windsurf" => &["WINDSURF_SESSION_ID"],
        "cline" => &["CLINE_TASK_ID", "CLINE_SESSION_ID"],
        "roocode" => &["ROOCODE_TASK_ID", "ROOCODE_SESSION_ID", "ROO_CODE_SESSION_ID"],
        "kilocode" => &[
            "KILOCODE_TASK_ID",
            "KILOCODE_SESSION_ID",
            "KILO_CODE_SESSION_ID",
        ],
        "opencode" => &["OPENCODE_SESSION_ID"],
        "continue" => &["CONTINUE_SESSION_ID"],
        "zed" => &["ZED_THREAD_ID", "ZED_SESSION_ID"],
        "gemini-cli" => &["GEMINI_CLI_SESSION_ID"],
        "vscode" => &["VSCODE_COPILOT_SESSION_ID", "GITHUB_COPILOT_CHAT_ID"],
        "grok" => &["GROK_SESSION_ID"],
        _ => &[],
    };
    for k in harness_keys {
        if let Some(v) = env_non_empty(k) {
            return v;
        }
    }
    for k in [
        "ANTIGRAVITY_CONVERSATION_ID",
        "AGY_CONVERSATION_ID",
        "ANTIGRAVITY_SESSION_ID",
        "CURSOR_SESSION_ID",
        "CURSOR_TRACE_ID",
        "CLAUDE_SESSION_ID",
        "CODEX_THREAD_ID",
        "CODEX_SESSION_ID",
        "WINDSURF_SESSION_ID",
        "CLINE_TASK_ID",
        "CLINE_SESSION_ID",
        "ROOCODE_TASK_ID",
        "ROOCODE_SESSION_ID",
        "ROO_CODE_SESSION_ID",
        "KILOCODE_TASK_ID",
        "KILOCODE_SESSION_ID",
        "KILO_CODE_SESSION_ID",
        "OPENCODE_SESSION_ID",
        "CONTINUE_SESSION_ID",
        "ZED_THREAD_ID",
        "ZED_SESSION_ID",
        "GEMINI_CLI_SESSION_ID",
        "VSCODE_COPILOT_SESSION_ID",
        "GITHUB_COPILOT_CHAT_ID",
        "GROK_SESSION_ID",
    ] {
        if let Some(v) = env_non_empty(k) {
            return v;
        }
    }
    String::new()
}

pub fn detect_workspace_root(explicit: &str) -> String {
    let candidates = [
        (!explicit.trim().is_empty()).then(|| explicit.trim().to_string()),
        env_non_empty("LOCAL_AIDE_WORKSPACE_ROOT"),
        env_non_empty("WORKSPACE_FOLDER"),
        env_non_empty("ANTIGRAVITY_WORKSPACE"),
        env_non_empty("CURSOR_WORKSPACE"),
        env_non_empty("CLAUDE_PROJECT_DIR"),
        env_non_empty("WINDSURF_WORKSPACE"),
        env::current_dir()
            .ok()
            .map(|p| p.to_string_lossy().into_owned()),
    ];
    if let Some(c) = candidates.into_iter().flatten().next() {
        let pb = PathBuf::from(&c);
        if pb.is_absolute() {
            return pb.to_string_lossy().into_owned();
        }
        if let Ok(cwd) = env::current_dir() {
            return cwd.join(pb).to_string_lossy().into_owned();
        }
        return c;
    }
    String::new()
}

pub fn get_machine_name() -> String {
    env_non_empty("COMPUTERNAME")
        .or_else(|| env_non_empty("HOSTNAME"))
        .unwrap_or_else(|| "oflo-pc".into())
}

pub fn is_local_aide_test_mode() -> bool {
    env::var("LOCAL_AIDE_TEST").ok().as_deref() == Some("1")
}

/// Fast BPE token count approximation matching `local-aide-client.mjs:estimateBpeTokens`.
pub fn estimate_bpe_tokens(text: &str) -> i64 {
    if text.is_empty() {
        return 0;
    }
    if text.len() > 200_000 {
        return ((text.len() as f64) / 3.8).ceil() as i64;
    }
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut count = 0i64;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() {
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            count += 1;
        } else if b.is_ascii_digit() {
            let mut n = 0;
            while i < bytes.len() && bytes[i].is_ascii_digit() && n < 3 {
                i += 1;
                n += 1;
            }
            count += 1;
        } else if b == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
            i += 2;
            count += 1;
        } else if b == b'\n' {
            i += 1;
            count += 1;
        } else if b.is_ascii_whitespace() {
            i += 1;
        } else {
            let ch_len = text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            i += ch_len;
            count += 1;
        }
    }
    count
}

pub fn new_job_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..12].to_string()
}

#[derive(Debug, Clone)]
pub struct TelemetryParams {
    pub job_id: String,
    pub slot: i32,
    pub target_host: String,
    pub model: String,
    pub mode: String,
    pub tier: String,
    pub summary: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub raw_prompt_tokens: i64,
    pub cached_kv_tokens: i64,
    pub unique_context_tokens: i64,
    pub returned_cloud_tokens: i64,
    pub written_tokens: i64,
    pub tokens_per_sec: f64,
    pub duration_ms: i64,
    pub cache_hit: bool,
    pub status: String,
    pub workspace_hint: String,
    pub plugin_overhead: bool,
}

pub fn is_plugin_overhead_mode(mode: &str, model: &str) -> bool {
    if model.trim().eq_ignore_ascii_case("triage-direct") {
        return true;
    }
    matches!(
        mode.trim().to_ascii_lowercase().as_str(),
        "routing"
            | "route"
            | "triage"
            | "triage-direct"
            | "triage_direct"
            | "triage-decision"
            | "triage_decision"
            | "hook-triage"
            | "hook_triage"
            | "classify"
            | "calibration"
            | "health-probe"
            | "health_probe"
            | "auto-route"
            | "auto_route"
            | "project_guide"
            | "project-guide"
            | "graphify-enrich"
            | "graphify_enrich"
            | "graphify-index"
            | "graphify_index"
            | "cues-sidecar"
            | "cues_sidecar"
            | "cues-enrich"
            | "cues_enrich"
            | "prompt-translator"
            | "prompt_translator"
            | "self-test"
            | "self_test"
            | "bench"
            | "eval-ab"
            | "eval_ab"
            | "session-track"
            | "session_track"
    )
}

fn is_non_done_or_failed_status(status: &str) -> bool {
    let s = status.trim().to_ascii_lowercase();
    if s.is_empty() {
        return false;
    }
    if s != "done" {
        return true;
    }
    false
}

pub struct TelemetryEmitter {
    store: Arc<OfloConfigStore>,
    pricing: Arc<ModelPricingService>,
    http: OnceLock<reqwest::Client>,
    isolate_writes: bool,
}

impl TelemetryEmitter {
    pub fn new(store: Arc<OfloConfigStore>, pricing: Arc<ModelPricingService>) -> Self {
        let default_state = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("local-aide")
            .join("state");
        let is_default_prod = store
            .state_dir()
            .to_string_lossy()
            .eq_ignore_ascii_case(&default_state.to_string_lossy());
        let isolate_writes = is_local_aide_test_mode() && is_default_prod;
        Self {
            store,
            pricing,
            http: OnceLock::new(),
            isolate_writes,
        }
    }

    pub fn with_force_persist(mut self, persist: bool) -> Self {
        self.isolate_writes = !persist;
        self
    }

    #[allow(dead_code)]
    pub fn state_dir(&self) -> &Path {
        self.store.state_dir()
    }

    fn client(&self) -> &reqwest::Client {
        self.http.get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(Duration::from_millis(800))
                .timeout(Duration::from_millis(1500))
                .http1_only()
                .tcp_nodelay(true)
                .no_proxy()
                .build()
                .unwrap_or_else(|_| reqwest::Client::new())
        })
    }

    pub fn build_event(&self, params: TelemetryParams) -> TelemetryEvent {
        let caller_harness = detect_caller_platform("");
        let caller = get_caller_tag(&caller_harness);
        let caller_model = detect_caller_model("", &caller_harness);
        let caller_chat_id = detect_caller_chat_id("", &caller_harness);
        let workspace_root = detect_workspace_root(&params.workspace_hint);
        let synthetic = is_local_aide_test_mode() && self.isolate_writes;

        let norm_mode = params.mode.trim().to_ascii_lowercase();
        let norm_status = params.status.trim().to_ascii_lowercase();
        let plugin_overhead =
            params.plugin_overhead || is_plugin_overhead_mode(&norm_mode, &params.model);
        let excluded = synthetic
            || plugin_overhead
            || is_non_done_or_failed_status(&norm_status)
            || params.model.eq_ignore_ascii_case("triage-direct");

        let net_saved = if excluded {
            0
        } else if matches!(norm_mode.as_str(), "write" | "edit" | "apply_patch") {
            let written = if params.written_tokens > 0 {
                params.written_tokens
            } else {
                params.completion_tokens
            };
            (params.unique_context_tokens + written - params.returned_cloud_tokens).max(0)
        } else if params.tier == "agent" || norm_mode == "local-agent" {
            (params.unique_context_tokens + params.written_tokens - params.returned_cloud_tokens)
                .max(0)
        } else {
            (params.unique_context_tokens - params.returned_cloud_tokens).max(0)
        };

        let summary_trunc: String = params.summary.chars().take(90).collect();

        let mut ev = TelemetryEvent {
            ts: Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            job_id: if params.job_id.trim().is_empty() {
                new_job_id()
            } else {
                params.job_id
            },
            slot: params.slot,
            source_host: get_machine_name(),
            caller,
            caller_harness,
            caller_model,
            caller_chat_id,
            workspace_root,
            target_host: params.target_host,
            model: params.model,
            mode: if norm_mode.is_empty() {
                "prompt".into()
            } else {
                norm_mode
            },
            summary: summary_trunc,
            prompt_tokens: params.prompt_tokens.max(0),
            completion_tokens: params.completion_tokens.max(0),
            tokens_per_sec: params.tokens_per_sec.max(0.0),
            duration_ms: params.duration_ms.max(1),
            cache_hit: params.cache_hit,
            status: if norm_status.is_empty() {
                "done".into()
            } else {
                norm_status
            },
            schema_version: 3,
            tier: params.tier,
            raw_prompt_tokens: Some(params.raw_prompt_tokens.max(0)),
            cached_kv_tokens: Some(params.cached_kv_tokens.max(0)),
            unique_context_tokens: Some(params.unique_context_tokens.max(0)),
            returned_cloud_tokens: Some(params.returned_cloud_tokens.max(0)),
            net_cloud_tokens_saved: Some(net_saved),
            resolved_input_per_1m: None,
            resolved_output_per_1m: None,
            resolved_cache_read_per_1m: None,
            pricing_source: None,
            pricing_match_kind: None,
            avoided_cloud_usd: None,
            synthetic,
            plugin_overhead,
        };

        self.pricing.stamp_telemetry_event(&mut ev);
        if excluded || !oflo_core::is_countable_for_savings(&ev) {
            ev.net_cloud_tokens_saved = Some(0);
            ev.avoided_cloud_usd = Some(0.0);
        }
        ev
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_running_event(
        &self,
        job_id: &str,
        slot: i32,
        target_host: &str,
        model: &str,
        mode: &str,
        summary: &str,
        live_tps: f64,
        workspace_hint: &str,
    ) -> TelemetryEvent {
        let caller_harness = detect_caller_platform("");
        let caller = get_caller_tag(&caller_harness);
        let caller_model = detect_caller_model("", &caller_harness);
        let caller_chat_id = detect_caller_chat_id("", &caller_harness);
        let workspace_root = detect_workspace_root(workspace_hint);
        TelemetryEvent {
            ts: Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            job_id: job_id.to_string(),
            slot,
            source_host: get_machine_name(),
            caller,
            caller_harness,
            caller_model,
            caller_chat_id,
            workspace_root,
            target_host: target_host.to_string(),
            model: model.to_string(),
            mode: mode.to_ascii_lowercase(),
            summary: summary.chars().take(90).collect(),
            tokens_per_sec: live_tps.max(0.0),
            status: "running".into(),
            schema_version: 3,
            tier: "local-llm".into(),
            ..TelemetryEvent::default()
        }
    }

    pub fn touch_session_files(&self, include_llm: bool) {
        if self.isolate_writes {
            return;
        }
        let sd = self.store.state_dir();
        if fs::create_dir_all(sd).is_err() {
            return;
        }
        let now = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
        let _ = fs::write(sd.join("last-call.txt"), &now);
        if include_llm {
            let _ = fs::write(sd.join("last-llm-call.txt"), &now);
        }
    }

    pub fn persist_finish_event(
        &self,
        ev: &TelemetryEvent,
        usage_mode: &str,
        in_bytes: usize,
        out_bytes: usize,
    ) {
        if self.isolate_writes {
            return;
        }
        let sd = self.store.state_dir();
        if fs::create_dir_all(sd).is_err() {
            return;
        }
        let routing_mode = self.store.load().routing.mode.as_str().to_string();
        if let Ok(mut val) = serde_json::to_value(ev) {
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "routingMode".into(),
                    serde_json::Value::String(routing_mode),
                );
            }
            if let Ok(line) = serde_json::to_string(&val) {
                if let Ok(mut f) = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(sd.join("telemetry.jsonl"))
                {
                    let _ = writeln!(f, "{line}");
                }
            }
        }
        let usage_line = format!(
            "{}\t{}\t{}\t{}\t{}\t{}\n",
            ev.ts, ev.source_host, ev.target_host, usage_mode, in_bytes, out_bytes
        );
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(sd.join("usage.log"))
        {
            let _ = f.write_all(usage_line.as_bytes());
        }
        let is_llm = matches!(ev.tier.as_str(), "local-llm" | "cache-hit");
        self.touch_session_files(is_llm);
    }

    pub fn post_ingest_nonblocking(
        &self,
        monitor_base_url: Option<String>,
        bearer_token: Option<String>,
        path_suffix: &'static str,
        ev: TelemetryEvent,
    ) {
        if self.isolate_writes {
            return;
        }
        let Some(base) = monitor_base_url else {
            return;
        };
        let url = format!("{}{}", base.trim_end_matches('/'), path_suffix);
        let client = self.client().clone();
        let routing_mode = self.store.load().routing.mode.as_str().to_string();
        let mut payload = serde_json::to_value(&ev).unwrap_or(serde_json::Value::Null);
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "routingMode".into(),
                serde_json::Value::String(routing_mode),
            );
        }
        tokio::spawn(async move {
            let mut req = client.post(&url).json(&payload);
            if let Some(tok) = bearer_token.filter(|t| !t.trim().is_empty()) {
                req = req.bearer_auth(tok);
            }
            let _ = req.send().await;
        });
    }
}
