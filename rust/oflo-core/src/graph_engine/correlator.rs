use crate::graph_engine::models::{
    CircuitBreakerDto, GraphifySessionDto, HookBlockSummaryDto, LocalAgentFileDto,
    PerChatTelemetryDto, SupervisorRollupDto, TelemetryConfig, TelemetryPollRequest,
    TelemetryRollupDto, TerminalLogDto, ZeroLlmRollupDto,
};
use crate::graph_engine::tailer::IncrementalTailer;
use crate::graph_engine::transcript::{
    extract_hhmmss, push_bounded_log, truncate_str, ChatTranscriptState,
};
use crate::harnesses::{embedded_registry, harness_accent_map};
use crate::models::{
    ChatSession, CloudLeadNode, CorrelationConfidence, DataProvenance, HarnessRegistryDocument,
    LocalSlotCardState, ReturnVerifyState, StatsSnapshot, SupervisorRailState,
    WorkflowChatSnapshot, WorkflowFleetSnapshot, ZeroLlmToolsState,
};
use chrono::{DateTime, Utc};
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
            Utc::now().timestamp_millis()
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
            let chat_id = str_field(&v, "callerChatId");

            self.total_hook_blocks = self.total_hook_blocks.saturating_add(1);
            *self.blocks_by_hook.entry(hook.clone()).or_insert(0) += 1;
            if let Ok(dt) = DateTime::parse_from_rfc3339(&ts) {
                self.last_hook_unix_ms = dt.timestamp_millis();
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
                    chat_id,
                    caller_model: String::new(),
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
            let caller_harness = {
                let ch = str_field(&v, "callerHarness");
                if ch.is_empty() {
                    caller_to_host(&str_field(&v, "caller"))
                } else {
                    ch.to_ascii_lowercase()
                }
            };
            let caller_model = str_field(&v, "callerModel");
            let caller_chat_id = str_field(&v, "callerChatId");
            let slot = v.get("slot").and_then(Value::as_u64).unwrap_or(0);
            let prompt_tok = v.get("promptTokens").and_then(Value::as_u64).unwrap_or(0);
            let comp_tok = v
                .get("completionTokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let net_saved_tok = v
                .get("netCloudTokensSaved")
                .and_then(Value::as_u64)
                .unwrap_or_else(|| prompt_tok.saturating_add(comp_tok));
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
            if model == "zero-llm-parser" || tier_field == "zero-llm" {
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
                        self.zero_llm.repomap_calls =
                            self.zero_llm.repomap_calls.saturating_add(1)
                    }
                    "read_smart" => {
                        self.zero_llm.read_smart_zero_llm_calls =
                            self.zero_llm.read_smart_zero_llm_calls.saturating_add(1)
                    }
                    _ => {}
                }
            } else if model == "fast-direct" {
                self.zero_llm.fast_direct_calls =
                    self.zero_llm.fast_direct_calls.saturating_add(1);
            } else if model == "triage-direct" {
                self.zero_llm.triage_direct_calls =
                    self.zero_llm.triage_direct_calls.saturating_add(1);
            }
            if mode == "post-compress" {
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
                    host: caller_harness,
                    chat_id: caller_chat_id,
                    caller_model,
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
        for slot in 1u8..=8 {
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
        files.sort_by_key(|a| std::cmp::Reverse(a.0));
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
            let caller_harness = {
                let ch = str_field(&v, "callerHarness");
                if ch.is_empty() {
                    caller_to_host(&str_field(&v, "caller"))
                } else {
                    ch
                }
            };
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
                caller_harness,
                caller_model: str_field(&v, "callerModel"),
                caller_chat_id: str_field(&v, "callerChatId"),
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

/// Correlates discovered 14-harness `ChatSession`s, `TelemetryRollupDto`, and live `StatsSnapshot`
/// into a `WorkflowFleetSnapshot` with split 1..4 Tier-1 `CloudLeadNode`s and exact slot attribution
/// via `caller_chat_id` -> `(harness_id, workspace_root)` -> shared standby.
pub fn build_workflow_fleet_snapshot(
    revision: u64,
    sessions: &[ChatSession],
    rollup: &TelemetryRollupDto,
    stats: &StatsSnapshot,
    registry: Option<&HarnessRegistryDocument>,
) -> WorkflowFleetSnapshot {
    let default_reg;
    let reg = match registry {
        Some(r) => r,
        None => {
            default_reg = embedded_registry();
            &default_reg
        }
    };
    let accents = harness_accent_map(reg);
    let max_slots = stats.max_slots.clamp(1, 8) as usize;

    let per_chat_map: FxHashMap<&str, &PerChatTelemetryDto> = rollup
        .per_chat
        .iter()
        .map(|pc| (pc.chat_id.as_str(), pc))
        .collect();

    let supervisor = SupervisorRailState {
        total_hook_blocks: rollup.supervisor.total_hook_blocks,
        blocks_by_hook: rollup.supervisor.blocks_by_hook.clone(),
        last_hook_age_sec: rollup.supervisor.last_hook_age_sec,
        local_aide_circuit_state: rollup.supervisor.local_aide_circuit.state.clone(),
        training_lockout: stats.active_locked,
        server_online: stats.server_online,
        server_host: stats.server_host.clone(),
        active_lora_version: stats.training_status.active_version.clone(),
        training_state: stats.training_status.state.clone(),
        rejection_streak: format!(
            "{}/{}",
            stats.training_status.consecutive_rejections,
            stats.training_status.max_consecutive_rejections.max(1)
        ),
        gpu_summary: if stats.gpu.available {
            format!(
                "{} {}% ({}/{} MB)",
                stats.gpu.name,
                stats.gpu.utilization_pct,
                stats.gpu.vram_used_mb,
                stats.gpu.vram_total_mb
            )
        } else {
            "GPU unavailable".to_string()
        },
        router_queue_depth: stats
            .router_status
            .as_ref()
            .map(|r| r.queue_depth)
            .unwrap_or(0),
        tool_cache_files: rollup.supervisor.tool_cache_files,
        active_alert: None,
    };

    let cache_hit_pct = if rollup.zero_llm.total_local_calls > 0 {
        ((rollup.zero_llm.cache_hits as f64 / rollup.zero_llm.total_local_calls as f64) * 1000.0)
            .round()
            / 10.0
    } else {
        0.0
    };
    let zero_llm = ZeroLlmToolsState {
        parser_calls: rollup.zero_llm.parser_calls,
        parser_tokens_saved: rollup.zero_llm.parser_tokens_saved,
        skeleton_calls: rollup.zero_llm.skeleton_calls,
        repomap_calls: rollup.zero_llm.repomap_calls,
        read_smart_zero_llm_calls: rollup.zero_llm.read_smart_zero_llm_calls,
        fast_direct_calls: rollup.zero_llm.fast_direct_calls,
        triage_direct_calls: rollup.zero_llm.triage_direct_calls,
        post_compress_calls: rollup.zero_llm.post_compress_calls,
        tool_cache_files: rollup.supervisor.tool_cache_files,
        cache_hits: rollup.zero_llm.cache_hits,
        cache_hit_pct,
        graphify_queried_sessions: rollup.zero_llm.graphify_queried_sessions,
        graphify_full_reads: rollup.zero_llm.graphify_full_reads,
        hook_offloads: rollup.zero_llm.hook_offloads,
    };

    // Determine active leads (up to 4 split cards in Tier 1)
    let mut active_sessions: Vec<&ChatSession> = sessions
        .iter()
        .filter(|s| !s.is_fleet() && s.is_active)
        .take(4)
        .collect();
    if active_sessions.is_empty() {
        if let Some(first) = sessions.iter().find(|s| !s.is_fleet()) {
            active_sessions.push(first);
        }
    }

    // Build slot cards and attribute each slot to owning CloudLeadNode
    let mut local_slots = Vec::with_capacity(max_slots);
    let mut slots_by_chat: FxHashMap<String, Vec<usize>> = FxHashMap::default();

    for slot_num in 1..=max_slots {
        let active_job = stats
            .active_jobs
            .iter()
            .find(|j| j.slot as usize == slot_num);
        let agent_file = rollup
            .local_agents
            .iter()
            .find(|a| a.slot as usize == slot_num && a.status.eq_ignore_ascii_case("running"));

        let (owner_chat_id, owner_harness_id, confidence) = if let Some(job) = active_job {
            if !job.caller_chat_id.trim().is_empty() {
                (
                    job.caller_chat_id.clone(),
                    caller_to_host(&job.caller),
                    CorrelationConfidence::ExactId,
                )
            } else {
                let h = caller_to_host(&job.caller);
                let matched_chat = active_sessions
                    .iter()
                    .find(|s| s.harness_id.eq_ignore_ascii_case(&h))
                    .map(|s| s.chat_id.clone())
                    .unwrap_or_default();
                (
                    matched_chat,
                    h,
                    CorrelationConfidence::RepoWindow,
                )
            }
        } else if let Some(af) = agent_file {
            if !af.caller_chat_id.trim().is_empty() {
                (
                    af.caller_chat_id.clone(),
                    af.caller_harness.clone(),
                    CorrelationConfidence::ExactId,
                )
            } else {
                let matched_chat = active_sessions
                    .iter()
                    .find(|s| {
                        s.harness_id.eq_ignore_ascii_case(&af.caller_harness)
                            && !af.workspace.is_empty()
                            && s.workspace_root.eq_ignore_ascii_case(&af.workspace)
                    })
                    .map(|s| s.chat_id.clone())
                    .unwrap_or_default();
                (
                    matched_chat,
                    af.caller_harness.clone(),
                    CorrelationConfidence::RepoWindow,
                )
            }
        } else {
            (String::new(), String::new(), CorrelationConfidence::FleetOnly)
        };

        if !owner_chat_id.is_empty() {
            slots_by_chat
                .entry(owner_chat_id.clone())
                .or_default()
                .push(slot_num);
        }

        let (_, _, acc_dark, acc_light) = accents
            .get(&owner_harness_id)
            .cloned()
            .unwrap_or_else(|| {
                (
                    String::new(),
                    String::new(),
                    "#4DA6FF".to_string(),
                    "#0057B8".to_string(),
                )
            });

        let is_active = active_job.is_some() || agent_file.is_some();
        let is_locked = stats.active_locked
            || rollup
                .supervisor
                .slot_locks_active
                .contains(&(slot_num as u8));

        local_slots.push(LocalSlotCardState {
            slot_number: slot_num,
            label: format!("S{slot_num}"),
            status: if is_active {
                "RUNNING".to_string()
            } else if is_locked {
                "LOCKED".to_string()
            } else {
                "IDLE".to_string()
            },
            is_active,
            is_locked,
            lock_reason: if stats.active_locked {
                "LoRA training active".to_string()
            } else {
                String::new()
            },
            lane: active_job
                .map(|j| j.mode.clone())
                .unwrap_or_else(|| "general".to_string()),
            has_prefix_cache: stats
                .router_status
                .as_ref()
                .and_then(|r| r.slots.iter().find(|s| s.id as usize == slot_num))
                .is_some_and(|s| s.has_prefix),
            agent_or_mode_name: active_job
                .map(|j| j.mode.clone())
                .or_else(|| agent_file.map(|a| a.name.clone()))
                .unwrap_or_else(|| "standby".to_string()),
            action_summary: active_job
                .map(|j| j.summary.clone())
                .or_else(|| agent_file.map(|a| a.last_action.clone()))
                .unwrap_or_default(),
            step: agent_file.map(|a| a.step).unwrap_or(0),
            max_steps: agent_file.map(|a| a.max_steps).unwrap_or(0),
            progress_pct: agent_file
                .filter(|a| a.max_steps > 0)
                .map(|a| (a.step as f64 / a.max_steps as f64) * 100.0)
                .unwrap_or(0.0),
            live_tps: active_job
                .map(|j| j.live_tps)
                .or_else(|| agent_file.map(|a| a.tokens_per_sec))
                .unwrap_or(0.0),
            elapsed_sec: active_job.map(|j| j.elapsed_sec).unwrap_or(0),
            owner_harness_id,
            owner_chat_id,
            owner_accent_dark: acc_dark,
            owner_accent_light: acc_light,
            confidence,
            confidence_badge: match confidence {
                CorrelationConfidence::ExactId => "EXACT".to_string(),
                CorrelationConfidence::RepoWindow => "REPO".to_string(),
                CorrelationConfidence::RepoShared => "SHARED".to_string(),
                CorrelationConfidence::FleetOnly => "IDLE".to_string(),
            },
            recent_actions: agent_file
                .map(|a| a.recent_actions.clone())
                .unwrap_or_default(),
            files_changed: agent_file
                .map(|a| a.files_changed.clone())
                .unwrap_or_default(),
            job_id: active_job
                .map(|j| j.job_id.clone())
                .or_else(|| agent_file.map(|a| a.job_id.clone()))
                .unwrap_or_default(),
        });
    }

    let fleet_leads: Vec<CloudLeadNode> = active_sessions
        .iter()
        .map(|s| {
            let pc = per_chat_map.get(s.chat_id.as_str()).copied();
            let (disp_name, badge, acc_dark, acc_light) = accents
                .get(&s.harness_id)
                .cloned()
                .unwrap_or_else(|| {
                    (
                        s.harness_id.clone(),
                        s.short_badge.clone(),
                        "#4DA6FF".to_string(),
                        "#0057B8".to_string(),
                    )
                });
            let model_raw = pc
                .map(|p| p.model_id.as_str())
                .filter(|m| !m.is_empty())
                .unwrap_or(s.model_id.as_str())
                .to_string();
            let repo_label = Path::new(&s.workspace_root)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            CloudLeadNode {
                chat_id: s.chat_id.clone(),
                harness_id: s.harness_id.clone(),
                harness_display_name: disp_name,
                short_badge: badge,
                accent_color_dark: acc_dark,
                accent_color_light: acc_light,
                title: s.title.clone(),
                model_display: if model_raw.is_empty() {
                    "Cloud Lead".to_string()
                } else {
                    model_raw.clone()
                },
                raw_model_id: model_raw,
                current_focus: pc.map(|p| p.current_focus.clone()).unwrap_or_default(),
                current_step_title: pc
                    .map(|p| p.current_step_title.clone())
                    .unwrap_or_default(),
                steps_done: pc.map(|p| p.steps_done).unwrap_or(0),
                steps_total: pc.map(|p| p.steps_total).unwrap_or(s.step_count.max(0) as u32),
                input_tokens: pc.map(|p| p.input_tokens).unwrap_or(0),
                cache_read_tokens: pc.map(|p| p.cache_read_tokens).unwrap_or(0),
                output_tokens: pc.map(|p| p.output_tokens).unwrap_or(0),
                turns: pc.map(|p| p.turns).unwrap_or(0),
                repo_label,
                is_running: s.is_active,
                assigned_slot_numbers: slots_by_chat
                    .get(&s.chat_id)
                    .cloned()
                    .unwrap_or_default(),
                child_subagents: s.child_subagents.clone(),
            }
        })
        .collect();

    let active_count = sessions.iter().filter(|s| !s.is_fleet() && s.is_active).count();
    let fleet_tab = ChatSession {
        chat_id: ChatSession::FLEET_CHAT_ID.to_string(),
        harness_id: "fleet".to_string(),
        short_badge: "ALL".to_string(),
        title: format!("ALL CHATS ({})", sessions.len()),
        preview: format!("{active_count} active across connected harnesses"),
        workspace_root: active_sessions
            .first()
            .map(|s| s.workspace_root.clone())
            .unwrap_or_default(),
        transcript_path: String::new(),
        model_id: String::new(),
        step_count: sessions.iter().map(|s| s.step_count).sum(),
        is_active: active_count > 0,
        is_pinned: true,
        last_modified_utc: sessions
            .first()
            .map(|s| s.last_modified_utc)
            .unwrap_or_else(Utc::now),
        provenance: DataProvenance::Exact,
        provenance_note: String::new(),
        child_subagents: Vec::new(),
    };

    let mut tabs = Vec::with_capacity(sessions.len() + 1);
    tabs.push(fleet_tab.clone());
    tabs.extend(sessions.iter().cloned());

    let mut by_chat_id = BTreeMap::new();
    let fleet_touched: Vec<crate::graph_engine::models::TouchedFileInput> = rollup
        .per_chat
        .iter()
        .flat_map(|p| p.touched_files.iter().cloned())
        .collect();

    by_chat_id.insert(
        ChatSession::FLEET_CHAT_ID.to_string(),
        WorkflowChatSnapshot {
            tab: fleet_tab,
            supervisor: supervisor.clone(),
            active_cloud_leads: fleet_leads.clone(),
            local_slots: local_slots.clone(),
            zero_llm_tools: zero_llm.clone(),
            verify_footer: ReturnVerifyState {
                status_text: if stats.server_online {
                    "ONLINE — ready to return distilled context".to_string()
                } else {
                    "STANDBY".to_string()
                },
                files_touched_count: fleet_touched.len(),
                local_tokens_saved: stats.today_tokens_saved,
                repo_root: active_sessions
                    .first()
                    .map(|s| s.workspace_root.clone())
                    .unwrap_or_default(),
                has_graphify_graph: active_sessions.first().is_some_and(|s| {
                    !s.workspace_root.is_empty()
                        && Path::new(&s.workspace_root)
                            .join("graphify-out")
                            .join("graph.json")
                            .is_file()
                }),
            },
            touched_files: fleet_touched,
            session_logs: rollup.fleet_logs.clone(),
        },
    );

    for s in sessions {
        let pc = per_chat_map.get(s.chat_id.as_str()).copied();
        let lead = fleet_leads
            .iter()
            .find(|l| l.chat_id == s.chat_id)
            .cloned()
            .unwrap_or_else(|| {
                let (disp_name, badge, acc_dark, acc_light) = accents
                    .get(&s.harness_id)
                    .cloned()
                    .unwrap_or_else(|| {
                        (
                            s.harness_id.clone(),
                            s.short_badge.clone(),
                            "#4DA6FF".to_string(),
                            "#0057B8".to_string(),
                        )
                    });
                CloudLeadNode {
                    chat_id: s.chat_id.clone(),
                    harness_id: s.harness_id.clone(),
                    harness_display_name: disp_name,
                    short_badge: badge,
                    accent_color_dark: acc_dark,
                    accent_color_light: acc_light,
                    title: s.title.clone(),
                    model_display: if s.model_id.is_empty() {
                        "Cloud Lead".to_string()
                    } else {
                        s.model_id.clone()
                    },
                    raw_model_id: s.model_id.clone(),
                    current_focus: pc.map(|p| p.current_focus.clone()).unwrap_or_default(),
                    current_step_title: pc
                        .map(|p| p.current_step_title.clone())
                        .unwrap_or_default(),
                    steps_done: pc.map(|p| p.steps_done).unwrap_or(0),
                    steps_total: pc.map(|p| p.steps_total).unwrap_or(s.step_count.max(0) as u32),
                    input_tokens: pc.map(|p| p.input_tokens).unwrap_or(0),
                    cache_read_tokens: pc.map(|p| p.cache_read_tokens).unwrap_or(0),
                    output_tokens: pc.map(|p| p.output_tokens).unwrap_or(0),
                    turns: pc.map(|p| p.turns).unwrap_or(0),
                    repo_label: Path::new(&s.workspace_root)
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default(),
                    is_running: s.is_active,
                    assigned_slot_numbers: slots_by_chat
                        .get(&s.chat_id)
                        .cloned()
                        .unwrap_or_default(),
                    child_subagents: s.child_subagents.clone(),
                }
            });

        let touched = pc.map(|p| p.touched_files.clone()).unwrap_or_default();
        let logs = pc.map(|p| p.session_logs.clone()).unwrap_or_default();
        by_chat_id.insert(
            s.chat_id.clone(),
            WorkflowChatSnapshot {
                tab: s.clone(),
                supervisor: supervisor.clone(),
                active_cloud_leads: vec![lead],
                local_slots: local_slots.clone(),
                zero_llm_tools: zero_llm.clone(),
                verify_footer: ReturnVerifyState {
                    status_text: if s.is_active {
                        "ACTIVE".to_string()
                    } else {
                        "IDLE".to_string()
                    },
                    files_touched_count: touched.len(),
                    local_tokens_saved: stats.today_tokens_saved,
                    repo_root: s.workspace_root.clone(),
                    has_graphify_graph: !s.workspace_root.is_empty()
                        && Path::new(&s.workspace_root)
                            .join("graphify-out")
                            .join("graph.json")
                            .is_file(),
                },
                touched_files: touched,
                session_logs: logs,
            },
        );
    }

    WorkflowFleetSnapshot {
        revision,
        generated_utc: Utc::now(),
        engine_available: true,
        engine_error: String::new(),
        supervisor,
        tabs,
        by_chat_id,
    }
}

fn str_field(v: &Value, key: &str) -> String {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string()
}

fn short_path_tail(raw: &str) -> String {
    let norm = raw.replace('\\', "/");
    let parts: Vec<&str> = norm.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() <= 2 {
        norm
    } else {
        format!("{}/{}", parts[parts.len() - 2], parts[parts.len() - 1])
    }
}

pub fn caller_to_host(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    for id in [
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
    ] {
        if lower.contains(id) {
            return id.to_string();
        }
    }
    if lower.contains("roo") {
        "roocode".to_string()
    } else if lower.contains("kilo") {
        "kilocode".to_string()
    } else if lower.contains("gemini") {
        "gemini-cli".to_string()
    } else if lower.contains("code") {
        "vscode".to_string()
    } else if lower.is_empty() {
        "universal".to_string()
    } else {
        lower
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph_engine::models::ActiveChatInput;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_root() -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "oflo_correlator_test_{}_{}",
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
    fn graphify_sessions_parity_flat_nested_numeric_truthy_and_empty_home() {
        let mut empty_engine = TelemetryEngine::new(test_cfg(String::new(), String::new()));
        let empty_res = empty_engine.poll(&TelemetryPollRequest {
            now_unix_ms: 1_700_000_000_000,
            chats: Vec::new(),
        });
        assert!(empty_res.graphify_sessions.is_empty());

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
    fn circuit_cache_and_chat_tailer_eviction() {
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

        let r2 = engine.poll(&TelemetryPollRequest {
            now_unix_ms: 12_000,
            chats: Vec::new(),
        });
        assert_eq!(r2.supervisor.local_aide_circuit.state, "closed");
        assert_eq!(r2.supervisor.local_aide_circuit.remaining_sec, 0);
        assert_eq!(engine.chat_transcripts.len(), 0);

        let _ = std::fs::remove_dir_all(&root);
    }
}
