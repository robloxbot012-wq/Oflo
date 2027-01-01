use crate::models::{
    CircuitBreakerDto, GraphifySessionDto, HookBlockSummaryDto, LocalAgentFileDto,
    PerChatTelemetryDto, SupervisorRollupDto, TelemetryConfig, TelemetryPollRequest,
    TelemetryRollupDto, TerminalLogDto, ZeroLlmRollupDto,
};
use crate::tailer::IncrementalTailer;
use crate::transcript::{extract_hhmmss, push_bounded_log, truncate_str, ChatTranscriptState};
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

type MetaKey = (SystemTime, u64);

#[derive(Clone)]
struct CachedCircuit {
    key: MetaKey,
    valid_json: bool,
    open_until_ms: i64,
    consecutive_failures: u32,
    last_error: String,
}

#[derive(Clone)]
struct CachedActiveModel {
    key: MetaKey,
    value: (String, String, String),
}

pub struct TelemetryEngine {
    cfg: TelemetryConfig,
    tailer: IncrementalTailer,
    blocks_by_hook: BTreeMap<String, u64>,
    total_hook_blocks: u64,
    last_hook_block: Option<HookBlockSummaryDto>,
    last_hook_unix_ms: i64,
    zero_llm: ZeroLlmRollupDto,
    fleet_logs: VecDeque<TerminalLogDto>,
    fleet_logs_dirty: bool,
    cached_fleet_logs: Vec<TerminalLogDto>,
    cached_fleet_logs_cap: usize,
    chat_transcripts: FxHashMap<String, ChatTranscriptState>,
    circuit_cache: Option<CachedCircuit>,
    active_model_cache: Option<CachedActiveModel>,
    tool_cache_mtime: Option<SystemTime>,
    tool_cache_stats: (u64, u64),
    agent_cache: FxHashMap<PathBuf, (MetaKey, LocalAgentFileDto)>,
    graphify_session_cache: FxHashMap<PathBuf, (MetaKey, GraphifySessionDto)>,
}

impl TelemetryEngine {
    pub fn new(cfg: TelemetryConfig) -> Self {
        Self {
            cfg,
            tailer: IncrementalTailer::new(),
            blocks_by_hook: BTreeMap::new(),
            total_hook_blocks: 0,
            last_hook_block: None,
            last_hook_unix_ms: 0,
            zero_llm: ZeroLlmRollupDto::default(),
            fleet_logs: VecDeque::new(),
            fleet_logs_dirty: false,
            cached_fleet_logs: Vec::new(),
            cached_fleet_logs_cap: 0,
            chat_transcripts: FxHashMap::default(),
            circuit_cache: None,
            active_model_cache: None,
            tool_cache_mtime: None,
            tool_cache_stats: (0, 0),
            agent_cache: FxHashMap::default(),
            graphify_session_cache: FxHashMap::default(),
        }
    }

    pub fn poll(&mut self, req: &TelemetryPollRequest) -> TelemetryRollupDto {
        let now_ms = if req.now_unix_ms > 0 {
            req.now_unix_ms
        } else {
            now_unix_ms()
        };
        let max_logs = self.cfg.max_log_lines.clamp(24, 300);

        self.poll_hook_blocks(max_logs);
        self.poll_local_telemetry(max_logs);

        let local_aide_circuit = self.read_local_aide_circuit(now_ms);
        let (active_model_version, active_model_name, active_model_digest) =
            self.read_active_model();
        let (tool_cache_files, tool_cache_bytes) = self.scan_tool_cache();
        let slot_locks_active = self.scan_slot_locks();
        let local_agents = self.scan_local_agents();
        let graphify_sessions = self.scan_graphify_sessions();

        let queried_count = graphify_sessions
            .iter()
            .filter(|s| s.turn_graph_queried)
            .count() as u64;
        let full_reads_sum: u64 = graphify_sessions
            .iter()
            .map(|s| s.turn_full_code_reads)
            .sum();

        let mut zero_llm_out = self.zero_llm.clone();
        zero_llm_out.graphify_queried_sessions = queried_count;
        zero_llm_out.graphify_full_reads = full_reads_sum;
        zero_llm_out.hook_offloads = self.total_hook_blocks;

        let mut sessions_by_conv: FxHashMap<&str, &GraphifySessionDto> = FxHashMap::default();
        for s in &graphify_sessions {
            if !s.conversation_id.is_empty() {
                sessions_by_conv
                    .entry(s.conversation_id.as_str())
                    .and_modify(|cur| {
                        if s.updated_at > cur.updated_at {
                            *cur = s;
                        }
                    })
                    .or_insert(s);
            }
        }

        let mut per_chat: Vec<PerChatTelemetryDto> = Vec::with_capacity(req.chats.len());
        let mut active_chat_ids: FxHashSet<&str> = FxHashSet::default();
        let mut active_tailer_paths: FxHashSet<PathBuf> = FxHashSet::default();
        if !self.cfg.local_aide_state_dir.is_empty() {
            let state_dir = Path::new(&self.cfg.local_aide_state_dir);
            active_tailer_paths.insert(state_dir.join("hook-blocks.jsonl"));
            active_tailer_paths.insert(state_dir.join("telemetry.jsonl"));
        }

        for chat in &req.chats {
            active_chat_ids.insert(chat.chat_id.as_str());
            let state = if let Some(existing) = self.chat_transcripts.get_mut(chat.chat_id.as_str())
            {
                existing
            } else {
                self.chat_transcripts
                    .entry(chat.chat_id.clone())
                    .or_default()
            };

            let transcript_path = if !chat.transcript_path.trim().is_empty() {
                PathBuf::from(chat.transcript_path.trim())
            } else if chat.host.eq_ignore_ascii_case("antigravity")
                && !self.cfg.antigravity_brain_dir.is_empty()
            {
                Path::new(&self.cfg.antigravity_brain_dir)
                    .join(&chat.chat_id)
                    .join(".system_generated")
                    .join("logs")
                    .join("transcript.jsonl")
            } else {
                PathBuf::new()
            };

            if !transcript_path.as_os_str().is_empty() {
                if transcript_path.is_file() {
                    state.ingest_transcript_file(
                        &mut self.tailer,
                        &transcript_path,
                        &chat.chat_id,
                        &chat.host,
                        max_logs,
                    );
                }
                active_tailer_paths.insert(transcript_path);
            }

            let gf_session = sessions_by_conv.get(chat.chat_id.as_str()).copied().cloned();
            per_chat.push(state.to_dto(&chat.chat_id, &chat.host, gf_session));
        }

        // Immediately drop transcript and tailer state for archived chats removed from discovery.
        self.chat_transcripts
            .retain(|k, _| active_chat_ids.contains(k.as_str()));
        self.tailer.retain_paths(&active_tailer_paths);

        let last_hook_age_sec = if self.last_hook_unix_ms > 0 && now_ms >= self.last_hook_unix_ms {
            (now_ms - self.last_hook_unix_ms) / 1000
        } else {
            -1
        };

        let supervisor = SupervisorRollupDto {
            total_hook_blocks: self.total_hook_blocks,
            blocks_by_hook: self.blocks_by_hook.clone(),
            last_hook_block: self.last_hook_block.clone(),
            last_hook_age_sec,
            local_aide_circuit,
            active_model_version,
            active_model_name,
            active_model_digest,
            tool_cache_files,
            tool_cache_bytes,
            slot_locks_active,
        };

        if self.fleet_logs_dirty || self.cached_fleet_logs_cap != max_logs {
            let mut merged_logs: Vec<TerminalLogDto> = self.fleet_logs.iter().cloned().collect();
            merged_logs.sort_by(|a, b| b.ts_utc.cmp(&a.ts_utc));
            merged_logs.truncate(max_logs);
            self.cached_fleet_logs = merged_logs;
            self.cached_fleet_logs_cap = max_logs;
            self.fleet_logs_dirty = false;
        }

        TelemetryRollupDto {
            ok: true,
            polled_at_unix_ms: now_ms,
            supervisor,
            zero_llm: zero_llm_out,
            local_agents,
            graphify_sessions,
            per_chat,
            fleet_logs: self.cached_fleet_logs.clone(),
        }
    }

    fn poll_hook_blocks(&mut self, max_logs: usize) {
        if self.cfg.local_aide_state_dir.is_empty() {
            return;
        }
        let path = Path::new(&self.cfg.local_aide_state_dir).join("hook-blocks.jsonl");
        let (lines, was_reset) = self.tailer.read_new_lines(&path, 512 * 1024);
        if was_reset {
            self.blocks_by_hook.clear();
            self.total_hook_blocks = 0;
            self.last_hook_block = None;
            self.last_hook_unix_ms = 0;
            self.fleet_logs_dirty = true;
        }
        if !lines.is_empty() {
            self.fleet_logs_dirty = true;
        }
        for line in lines {
            let Ok(v) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let ts = str_field(&v, "ts");
            let hook_raw = str_field(&v, "hook").to_ascii_lowercase();
            let hook = if hook_raw.is_empty() {
                "other".to_string()
            } else {
                hook_raw
            };
            let platform = str_field(&v, "platform").to_ascii_lowercase();
            let tool = str_field(&v, "tool");
            let target = str_field(&v, "target");
            let reason = str_field(&v, "reason");

            self.total_hook_blocks = self.total_hook_blocks.saturating_add(1);
            *self.blocks_by_hook.entry(hook.clone()).or_insert(0) += 1;
            if let Some(parsed_ms) = parse_iso8601_utc_ms(&ts) {
                self.last_hook_unix_ms = parsed_ms;
            }
            self.last_hook_block = Some(HookBlockSummaryDto {
                ts: ts.clone(),
                hook: hook.clone(),
                platform: platform.clone(),
                tool: tool.clone(),
                target: target.clone(),
                reason: reason.clone(),
            });

            push_bounded_log(
                &mut self.fleet_logs,
                TerminalLogDto {
                    ts_utc: ts.clone(),
                    hhmmss: extract_hhmmss(&ts),
                    tier: "HOOK".to_string(),
                    actor: format!("guard:{hook}"),
                    action: if tool.is_empty() {
                        "block".to_string()
                    } else {
                        tool
                    },
                    target: truncate_str(&short_path_tail(&target), 36),
                    detail: truncate_str(&reason, 64),
                    severity: "warning".to_string(),
                    host: platform,
                    chat_id: String::new(),
                },
                max_logs,
            );
        }
    }

    fn poll_local_telemetry(&mut self, max_logs: usize) {
        if self.cfg.local_aide_state_dir.is_empty() {
            return;
        }
        let path = Path::new(&self.cfg.local_aide_state_dir).join("telemetry.jsonl");
        let (lines, was_reset) = self.tailer.read_new_lines(&path, 1024 * 1024);
        if was_reset {
            self.zero_llm = ZeroLlmRollupDto::default();
            self.fleet_logs_dirty = true;
        }
        if !lines.is_empty() {
            self.fleet_logs_dirty = true;
        }
        for line in lines {
            let trimmed = line.trim_start_matches('\u{feff}').trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if v.get("synthetic").and_then(Value::as_bool).unwrap_or(false) {
                continue;
            }
            let ts = str_field(&v, "ts");
            let model = str_field(&v, "model").to_ascii_lowercase();
            let mode = str_field(&v, "mode").to_ascii_lowercase();
            let tier_field = str_field(&v, "tier").to_ascii_lowercase();
            let summary = str_field(&v, "summary");
            let status = str_field(&v, "status");
            let caller = str_field(&v, "caller").to_ascii_lowercase();
            let slot = v.get("slot").and_then(Value::as_u64).unwrap_or(0);
            let net_saved_tok = honest_net_cloud_tokens_saved(&v);
            let dur_ms = v.get("durationMs").and_then(Value::as_u64).unwrap_or(0);
            let tps = v
                .get("tokensPerSec")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let cache_hit = v.get("cacheHit").and_then(Value::as_bool).unwrap_or(false);

            self.zero_llm.total_local_calls = self.zero_llm.total_local_calls.saturating_add(1);
            if cache_hit {
                self.zero_llm.cache_hits = self.zero_llm.cache_hits.saturating_add(1);
            }

            let is_zero_llm = tier_field == "zero-llm"
                || model == "zero-llm-parser"
                || model == "fast-direct"
                || model == "triage-direct"
                || slot == 0;
            if model == "fast-direct" {
                self.zero_llm.fast_direct_calls =
                    self.zero_llm.fast_direct_calls.saturating_add(1);
            } else if model == "triage-direct"
                || (is_zero_llm && mode == "triage")
            {
                self.zero_llm.triage_direct_calls =
                    self.zero_llm.triage_direct_calls.saturating_add(1);
            } else if model == "zero-llm-parser" || tier_field == "zero-llm" {
                self.zero_llm.parser_calls = self.zero_llm.parser_calls.saturating_add(1);
                self.zero_llm.parser_tokens_saved = self
                    .zero_llm
                    .parser_tokens_saved
                    .saturating_add(net_saved_tok);
                match mode.as_str() {
                    "skeleton" => {
                        self.zero_llm.skeleton_calls =
                            self.zero_llm.skeleton_calls.saturating_add(1)
                    }
                    "repomap" => {
                        self.zero_llm.repomap_calls = self.zero_llm.repomap_calls.saturating_add(1)
                    }
                    "read_smart" => {
                        self.zero_llm.read_smart_zero_llm_calls =
                            self.zero_llm.read_smart_zero_llm_calls.saturating_add(1)
                    }
                    _ => {}
                }
            }
            if mode == "post-compress" || mode == "compress" {
                self.zero_llm.post_compress_calls =
                    self.zero_llm.post_compress_calls.saturating_add(1);
            }

            let severity = if status.eq_ignore_ascii_case("error")
                || status.eq_ignore_ascii_case("failed")
            {
                "danger"
            } else if cache_hit || is_zero_llm {
                "normal"
            } else {
                "accent"
            };
            let detail = if is_zero_llm {
                format!("{dur_ms}ms {model}")
            } else {
                format!("{tps:.1} t/s {dur_ms}ms")
            };

            push_bounded_log(
                &mut self.fleet_logs,
                TerminalLogDto {
                    ts_utc: ts.clone(),
                    hhmmss: extract_hhmmss(&ts),
                    tier: if is_zero_llm {
                        "0-LLM".to_string()
                    } else {
                        "LOCAL".to_string()
                    },
                    actor: if slot > 0 {
                        format!("local-{slot}")
                    } else {
                        "0-llm".to_string()
                    },
                    action: if mode.is_empty() {
                        "call".to_string()
                    } else {
                        mode
                    },
                    target: truncate_str(&summary, 42),
                    detail,
                    severity: severity.to_string(),
                    host: caller_to_host(&caller),
                    chat_id: String::new(),
                },
                max_logs,
            );
        }
    }

    fn read_local_aide_circuit(&mut self, now_ms: i64) -> CircuitBreakerDto {
        let path = Path::new(&self.cfg.local_aide_state_dir).join("circuit-breaker.json");
        let Ok(meta) = std::fs::metadata(&path) else {
            self.circuit_cache = None;
            return CircuitBreakerDto {
                state: "closed".to_string(),
                ..Default::default()
            };
        };
        let key = file_meta_key(&meta);
        if let (Some(k), Some(cached)) = (key, self.circuit_cache.as_ref()) {
            if cached.key == k {
                return build_circuit_dto(cached, now_ms);
            }
        }
        let Ok(bytes) = std::fs::read(&path) else {
            self.circuit_cache = None;
            return CircuitBreakerDto {
                state: "closed".to_string(),
                ..Default::default()
            };
        };
        let parsed = match serde_json::from_slice::<Value>(&bytes) {
            Ok(v) => CachedCircuit {
                key: key.unwrap_or((SystemTime::UNIX_EPOCH, 0)),
                valid_json: true,
                open_until_ms: v.get("openUntilMs").and_then(Value::as_i64).unwrap_or(0),
                consecutive_failures: v
                    .get("consecutiveFailures")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32,
                last_error: str_field(&v, "lastError"),
            },
            Err(_) => CachedCircuit {
                key: key.unwrap_or((SystemTime::UNIX_EPOCH, 0)),
                valid_json: false,
                open_until_ms: 0,
                consecutive_failures: 0,
                last_error: String::new(),
            },
        };
        let dto = build_circuit_dto(&parsed, now_ms);
        self.circuit_cache = if key.is_some() { Some(parsed) } else { None };
        dto
    }

    fn read_active_model(&mut self) -> (String, String, String) {
        let path = Path::new(&self.cfg.local_aide_state_dir).join("active-model.json");
        let Ok(meta) = std::fs::metadata(&path) else {
            self.active_model_cache = None;
            return (String::new(), String::new(), String::new());
        };
        let key = file_meta_key(&meta);
        if let (Some(k), Some(cached)) = (key, self.active_model_cache.as_ref()) {
            if cached.key == k {
                return cached.value.clone();
            }
        }
        let Ok(bytes) = std::fs::read(&path) else {
            self.active_model_cache = None;
            return (String::new(), String::new(), String::new());
        };
        let value = match serde_json::from_slice::<Value>(&bytes) {
            Ok(v) => (
                str_field(&v, "version"),
                str_field(&v, "model"),
                str_field(&v, "digest"),
            ),
            Err(_) => (String::new(), String::new(), String::new()),
        };
        if let Some(k) = key {
            self.active_model_cache = Some(CachedActiveModel {
                key: k,
                value: value.clone(),
            });
        } else {
            self.active_model_cache = None;
        }
        value
    }

    fn scan_tool_cache(&mut self) -> (u64, u64) {
        let dir = Path::new(&self.cfg.local_aide_state_dir).join("tool-cache");
        let Ok(dir_meta) = std::fs::metadata(&dir) else {
            self.tool_cache_mtime = None;
            self.tool_cache_stats = (0, 0);
            return (0, 0);
        };
        let dir_mtime = dir_meta.modified().ok();
        if dir_mtime.is_some() && dir_mtime == self.tool_cache_mtime {
            return self.tool_cache_stats;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            self.tool_cache_mtime = None;
            self.tool_cache_stats = (0, 0);
            return (0, 0);
        };
        let mut count = 0u64;
        let mut bytes = 0u64;
        for entry in entries.flatten() {
            if let Ok(m) = entry.metadata() {
                if m.is_file() {
                    count += 1;
                    bytes += m.len();
                }
            }
        }
        self.tool_cache_mtime = dir_mtime;
        self.tool_cache_stats = (count, bytes);
        (count, bytes)
    }

    fn scan_slot_locks(&self) -> Vec<u8> {
        let dir = Path::new(&self.cfg.local_aide_state_dir).join("slots");
        let mut out = Vec::new();
        for slot in 1u8..=5 {
            if dir.join(format!("slot-{slot}.lock")).is_file() {
                out.push(slot);
            }
        }
        out
    }

    fn scan_local_agents(&mut self) -> Vec<LocalAgentFileDto> {
        let dir = Path::new(&self.cfg.local_aide_state_dir).join("agents");
        let Ok(entries) = std::fs::read_dir(&dir) else {
            self.agent_cache.clear();
            return Vec::new();
        };
        let mut files: Vec<(SystemTime, Option<MetaKey>, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let meta = entry.metadata().ok();
            let key = meta.as_ref().and_then(file_meta_key);
            let mtime = key.map(|(t, _)| t).unwrap_or(SystemTime::UNIX_EPOCH);
            files.push((mtime, key, p));
        }
        files.sort_by_key(|f| std::cmp::Reverse(f.0));
        files.truncate(24);

        let mut agents = Vec::with_capacity(files.len());
        for (_, key, path) in &files {
            if let Some(k) = *key {
                if let Some((cached_key, cached_dto)) = self.agent_cache.get(path) {
                    if *cached_key == k {
                        agents.push(cached_dto.clone());
                        continue;
                    }
                }
            }
            let Ok(bytes) = std::fs::read(path) else {
                self.agent_cache.remove(path);
                continue;
            };
            let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
                self.agent_cache.remove(path);
                continue;
            };
            let recent_actions = v
                .get("recentActions")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let files_changed = v
                .get("filesChanged")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let dto = LocalAgentFileDto {
                job_id: str_field(&v, "jobId"),
                label: str_field(&v, "label"),
                name: str_field(&v, "name"),
                status: str_field(&v, "status"),
                slot: v.get("slot").and_then(Value::as_u64).unwrap_or(0) as u8,
                step: v.get("step").and_then(Value::as_u64).unwrap_or(0) as u32,
                max_steps: v.get("maxSteps").and_then(Value::as_u64).unwrap_or(0) as u32,
                last_action: str_field(&v, "lastAction"),
                recent_actions,
                files_changed,
                workspace: str_field(&v, "workspace"),
                tokens_per_sec: v
                    .get("tokensPerSec")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                duration_ms: v.get("durationMs").and_then(Value::as_u64).unwrap_or(0),
                error: str_field(&v, "error"),
                created_at: str_field(&v, "createdAt"),
                updated_at: str_field(&v, "updatedAt"),
            };
            if let Some(k) = *key {
                self.agent_cache.insert(path.clone(), (k, dto.clone()));
            }
            agents.push(dto);
        }
        self.agent_cache
            .retain(|p, _| files.iter().any(|(_, _, fp)| fp == p));
        agents
    }

    fn scan_graphify_sessions(&mut self) -> Vec<GraphifySessionDto> {
        if self.cfg.graphify_home_dir.is_empty() {
            self.graphify_session_cache.clear();
            return Vec::new();
        }
        let sessions_root = Path::new(&self.cfg.graphify_home_dir).join("sessions");
        let Ok(entries) = std::fs::read_dir(&sessions_root) else {
            self.graphify_session_cache.clear();
            return Vec::new();
        };

        let mut candidates: Vec<(PathBuf, String, Option<MetaKey>)> = Vec::new();
        for top_ent in entries.flatten() {
            let top_path = top_ent.path();
            if top_path.is_file() {
                if top_path.extension().and_then(|e| e.to_str()) == Some("json") {
                    let key = top_ent.metadata().ok().as_ref().and_then(file_meta_key);
                    candidates.push((top_path, String::new(), key));
                }
                continue;
            }
            if !top_path.is_dir() {
                continue;
            }
            let host_name = top_ent.file_name().to_string_lossy().to_ascii_lowercase();
            let Ok(projs) = std::fs::read_dir(&top_path) else {
                continue;
            };
            for proj_ent in projs.flatten() {
                let proj_path = proj_ent.path();
                if !proj_path.is_dir() {
                    continue;
                }
                let Ok(files) = std::fs::read_dir(&proj_path) else {
                    continue;
                };
                for file_ent in files.flatten() {
                    let fp = file_ent.path();
                    if fp.extension().and_then(|e| e.to_str()) != Some("json") {
                        continue;
                    }
                    let key = file_ent.metadata().ok().as_ref().and_then(file_meta_key);
                    candidates.push((fp, host_name.clone(), key));
                }
            }
        }

        let mut out = Vec::with_capacity(candidates.len());
        let mut seen: FxHashSet<PathBuf> = FxHashSet::default();
        for (fp, fallback_host, key) in candidates {
            seen.insert(fp.clone());
            if let Some(k) = key {
                if let Some((cached_key, cached_dto)) = self.graphify_session_cache.get(&fp) {
                    if *cached_key == k {
                        out.push(cached_dto.clone());
                        continue;
                    }
                }
            }
            let Ok(bytes) = std::fs::read(&fp) else {
                self.graphify_session_cache.remove(&fp);
                continue;
            };
            let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
                self.graphify_session_cache.remove(&fp);
                continue;
            };
            let turn_graph_queried = match v.get("turn_graph_queried") {
                Some(Value::Bool(b)) => *b,
                Some(Value::Number(n)) => n.as_u64().unwrap_or(0) > 0,
                _ => false,
            };
            let dto = GraphifySessionDto {
                host: {
                    let h = str_field(&v, "host");
                    if h.is_empty() {
                        fallback_host
                    } else {
                        h.to_ascii_lowercase()
                    }
                },
                conversation_id: str_field(&v, "conversation_id"),
                repo_root: str_field(&v, "repo_root"),
                seed_injected: v
                    .get("seed_injected")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                last_seen_revision: v
                    .get("last_seen_revision")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                turn_full_code_reads: v
                    .get("turn_full_code_reads")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                turn_graph_queried,
                updated_at: v.get("updated_at").and_then(Value::as_f64).unwrap_or(0.0),
            };
            if let Some(k) = key {
                self.graphify_session_cache.insert(fp, (k, dto.clone()));
            }
            out.push(dto);
        }
        self.graphify_session_cache.retain(|p, _| seen.contains(p));
        out.sort_by(|a, b| {
            b.updated_at
                .partial_cmp(&a.updated_at)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out
    }
}

fn file_meta_key(meta: &std::fs::Metadata) -> Option<MetaKey> {
    Some((meta.modified().ok()?, meta.len()))
}

fn build_circuit_dto(c: &CachedCircuit, now_ms: i64) -> CircuitBreakerDto {
    if !c.valid_json {
        return CircuitBreakerDto {
            state: "unknown".to_string(),
            ..Default::default()
        };
    }
    let is_open = c.open_until_ms > now_ms;
    CircuitBreakerDto {
        state: if is_open {
            "open".to_string()
        } else {
            "closed".to_string()
        },
        consecutive_failures: c.consecutive_failures,
        remaining_sec: if is_open {
            (c.open_until_ms - now_ms) / 1000
        } else {
            0
        },
        last_error: c.last_error.clone(),
    }
}

fn str_field(v: &Value, key: &str) -> String {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string()
}

const NON_COUNTABLE_SAVINGS_MODES: &[&str] = &[
    "prompt-translator",
    "prompt_translator",
    "route",
    "routing",
    "triage",
    "triage-direct",
    "triage_direct",
    "triage-decision",
    "triage_decision",
    "hook-triage",
    "hook_triage",
    "classify",
    "calibration",
    "health-probe",
    "health_probe",
    "auto-route",
    "auto_route",
    "project_guide",
    "project-guide",
    "graphify-enrich",
    "graphify_enrich",
    "cues-enrich",
    "cues_enrich",
    "cues-sidecar",
    "cues_sidecar",
    "graphify-index",
    "graphify_index",
    "session-track",
    "session_track",
    "self-test",
    "self_test",
    "bench",
    "eval-ab",
    "eval_ab",
];

const NON_COUNTABLE_STATUS_PATTERNS: &[&str] = &[
    "error", "fail", "fallback", "timeout", "cancel", "escalat", "oscillat", "stopped", "bypass",
    "skipped",
];

fn json_i64(v: &Value, key: &str) -> Option<i64> {
    v.get(key).and_then(|n| {
        n.as_i64()
            .or_else(|| n.as_u64().map(|u| u as i64))
            .or_else(|| n.as_f64().map(|f| f as i64))
    })
}

fn is_countable_telemetry_savings(v: &Value) -> bool {
    if v.get("pluginOverhead").and_then(Value::as_bool).unwrap_or(false)
        || v.get("synthetic").and_then(Value::as_bool).unwrap_or(false)
    {
        return false;
    }
    if str_field(v, "model").eq_ignore_ascii_case("triage-direct") {
        return false;
    }
    let mode = str_field(v, "mode").to_ascii_lowercase();
    if NON_COUNTABLE_SAVINGS_MODES.contains(&mode.as_str()) {
        return false;
    }
    let status = str_field(v, "status").to_ascii_lowercase();
    if status.is_empty() {
        return true;
    }
    !NON_COUNTABLE_STATUS_PATTERNS
        .iter()
        .any(|pat| status.contains(pat))
}

fn honest_net_cloud_tokens_saved(v: &Value) -> u64 {
    if !is_countable_telemetry_savings(v) {
        return 0;
    }
    if let Some(net) = json_i64(v, "netCloudTokensSaved") {
        return net.max(0) as u64;
    }
    let prompt_tok = json_i64(v, "promptTokens").unwrap_or(0).max(0);
    let comp_tok = json_i64(v, "completionTokens").unwrap_or(0).max(0);
    let cached_kv = json_i64(v, "cachedKvTokens").unwrap_or(0).max(0);
    let schema = json_i64(v, "schemaVersion").unwrap_or(1);
    let has_v2 = schema >= 2
        || v.get("uniqueContextTokens").is_some()
        || v.get("returnedCloudTokens").is_some()
        || v.get("rawPromptTokens").is_some()
        || v.get("cachedKvTokens").is_some();
    if has_v2 {
        let unique_ctx = if let Some(u) = json_i64(v, "uniqueContextTokens") {
            u.max(0)
        } else if let Some(raw_p) = json_i64(v, "rawPromptTokens") {
            (raw_p.max(0) - cached_kv).max(0)
        } else {
            (prompt_tok - cached_kv).max(0)
        };
        let returned = json_i64(v, "returnedCloudTokens")
            .unwrap_or(comp_tok)
            .max(0);
        return (unique_ctx - returned).max(0) as u64;
    }
    (prompt_tok - comp_tok).max(0) as u64
}

fn short_path_tail(raw: &str) -> String {
    let clean = raw.replace('\\', "/");
    clean
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(raw)
        .to_string()
}

fn caller_to_host(caller: &str) -> String {
    match caller {
        "gemini" | "antigravity" => "antigravity".to_string(),
        "cursor" => "cursor".to_string(),
        "claude" | "claude-code" => "claude".to_string(),
        "codex" => "codex".to_string(),
        other => other.to_string(),
    }
}

fn now_unix_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Minimal ISO-8601 UTC parser (`YYYY-MM-DDTHH:MM:SS(.fff)Z`) with zero external chrono dep.
fn parse_iso8601_utc_ms(s: &str) -> Option<i64> {
    if !s.is_ascii() || s.len() < 19 {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: i64 = s.get(5..7)?.parse().ok()?;
    let day: i64 = s.get(8..10)?.parse().ok()?;
    let hour: i64 = s.get(11..13)?.parse().ok()?;
    let min: i64 = s.get(14..16)?.parse().ok()?;
    let sec: i64 = s.get(17..19)?.parse().ok()?;
    let days = days_from_civil(year, month, day);
    let secs = days * 86_400 + hour * 3_600 + min * 60 + sec;
    Some(secs * 1000)
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ActiveChatInput;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_root() -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "jstack_correlator_test_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    fn test_cfg(state_dir: String, gf_home: String) -> TelemetryConfig {
        TelemetryConfig {
            local_aide_state_dir: state_dir,
            graphify_home_dir: gf_home,
            antigravity_brain_dir: String::new(),
            max_log_lines: 64,
            window_minutes: 60,
        }
    }

    #[test]
    fn parse_iso8601_rejects_non_ascii_without_panic() {
        assert!(parse_iso8601_utc_ms("2026-01-01T00:00:00Z").is_some());
        assert_eq!(parse_iso8601_utc_ms("🚀🚀🚀🚀🚀🚀🚀🚀"), None);
        assert_eq!(parse_iso8601_utc_ms("2026-01-01T🚀0:00:00Z"), None);
        assert_eq!(parse_iso8601_utc_ms("short"), None);
    }

    #[test]
    fn graphify_sessions_flat_and_nested_numeric_truthy_and_sorted() {
        let root = temp_root();
        let gf_home = root.join("gf");
        let sessions = gf_home.join("sessions");
        let nested = sessions.join("Claude").join("proj-a");
        std::fs::create_dir_all(&nested).unwrap();

        std::fs::write(
            sessions.join("flat.json"),
            r#"{"host":"Cursor","conversation_id":"c-flat","turn_graph_queried":true,"updated_at":100.0}"#,
        )
        .unwrap();
        std::fs::write(
            nested.join("nested.json"),
            r#"{"conversation_id":"c-nested","turn_graph_queried":2,"updated_at":250.5}"#,
        )
        .unwrap();

        let mut engine = TelemetryEngine::new(test_cfg(
            String::new(),
            gf_home.to_string_lossy().to_string(),
        ));
        let res = engine.poll(&TelemetryPollRequest {
            now_unix_ms: 1_700_000_000_000,
            chats: Vec::new(),
        });
        assert_eq!(res.graphify_sessions.len(), 2);
        assert_eq!(res.graphify_sessions[0].conversation_id, "c-nested");
        assert_eq!(res.graphify_sessions[0].host, "claude");
        assert!(res.graphify_sessions[0].turn_graph_queried);
        assert_eq!(res.graphify_sessions[1].conversation_id, "c-flat");
        assert_eq!(res.graphify_sessions[1].host, "cursor");
        assert_eq!(engine.graphify_session_cache.len(), 2);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn circuit_cache_updates_remaining_sec_and_evicts_archived_chat_tailer() {
        let root = temp_root();
        let state_dir = root.join("state");
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::write(
            state_dir.join("circuit-breaker.json"),
            r#"{"openUntilMs":10000,"consecutiveFailures":3,"lastError":"boom"}"#,
        )
        .unwrap();
        let tr_path = root.join("chat1.jsonl");
        std::fs::write(
            &tr_path,
            "{\"type\":\"PLANNER_RESPONSE\",\"created_at\":\"2026-01-01T00:00:00Z\",\"output_tokens\":5}\n",
        )
        .unwrap();

        let mut engine = TelemetryEngine::new(test_cfg(
            state_dir.to_string_lossy().to_string(),
            String::new(),
        ));

        let r1 = engine.poll(&TelemetryPollRequest {
            now_unix_ms: 5_000,
            chats: vec![ActiveChatInput {
                chat_id: "chat1".to_string(),
                host: "antigravity".to_string(),
                title: String::new(),
                workspace_root: String::new(),
                transcript_path: tr_path.to_string_lossy().to_string(),
                is_active: true,
                last_modified_ms: 0,
            }],
        });
        assert_eq!(r1.supervisor.local_aide_circuit.state, "open");
        assert_eq!(r1.supervisor.local_aide_circuit.remaining_sec, 5);
        assert!(engine.circuit_cache.is_some());
        assert_eq!(engine.chat_transcripts.len(), 1);

        // Clean tick with later now_ms recomputes remaining_sec from cached circuit & transitions closed
        let r2 = engine.poll(&TelemetryPollRequest {
            now_unix_ms: 12_000,
            chats: Vec::new(),
        });
        assert_eq!(r2.supervisor.local_aide_circuit.state, "closed");
        assert_eq!(r2.supervisor.local_aide_circuit.remaining_sec, 0);
        assert_eq!(engine.chat_transcripts.len(), 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn honest_parser_savings_exclude_overhead_failures_and_prompt_plus_completion() {
        let overhead = serde_json::json!({
            "mode": "project_guide",
            "model": "zero-llm-parser",
            "status": "done",
            "pluginOverhead": true,
            "promptTokens": 2000,
            "completionTokens": 200,
            "netCloudTokensSaved": 1800
        });
        assert_eq!(honest_net_cloud_tokens_saved(&overhead), 0);

        let failed = serde_json::json!({
            "mode": "repomap",
            "model": "zero-llm-parser",
            "status": "error",
            "promptTokens": 500,
            "completionTokens": 100,
            "netCloudTokensSaved": 400
        });
        assert_eq!(honest_net_cloud_tokens_saved(&failed), 0);

        let missing_net = serde_json::json!({
            "mode": "repomap",
            "model": "zero-llm-parser",
            "status": "ok",
            "promptTokens": 500,
            "completionTokens": 100
        });
        // Legacy fallback is prompt-completion, never prompt+completion.
        assert_eq!(honest_net_cloud_tokens_saved(&missing_net), 400);

        let genuine = serde_json::json!({
            "mode": "repomap",
            "model": "zero-llm-parser",
            "status": "done",
            "schemaVersion": 2,
            "uniqueContextTokens": 4000,
            "returnedCloudTokens": 400,
            "netCloudTokensSaved": 3600
        });
        assert_eq!(honest_net_cloud_tokens_saved(&genuine), 3600);
    }
}
