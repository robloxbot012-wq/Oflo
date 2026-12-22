use crate::models::{
    CircuitBreakerDto, GraphifySessionDto, HookBlockSummaryDto, LocalAgentFileDto,
    PerChatTelemetryDto, SupervisorRollupDto, TelemetryConfig, TelemetryPollRequest,
    TelemetryRollupDto, TerminalLogDto, ZeroLlmRollupDto,
};
use crate::tailer::IncrementalTailer;
use crate::transcript::{extract_hhmmss, push_bounded_log, truncate_str, ChatTranscriptState};
use rustc_hash::FxHashMap;
use serde_json::Value;
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};

pub struct TelemetryEngine {
    cfg: TelemetryConfig,
    tailer: IncrementalTailer,
    blocks_by_hook: BTreeMap<String, u64>,
    total_hook_blocks: u64,
    last_hook_block: Option<HookBlockSummaryDto>,
    last_hook_unix_ms: i64,
    zero_llm: ZeroLlmRollupDto,
    fleet_logs: VecDeque<TerminalLogDto>,
    chat_transcripts: FxHashMap<String, ChatTranscriptState>,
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
            chat_transcripts: FxHashMap::default(),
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

        let mut sessions_by_conv: FxHashMap<String, GraphifySessionDto> = FxHashMap::default();
        for s in &graphify_sessions {
            if !s.conversation_id.is_empty() {
                sessions_by_conv
                    .entry(s.conversation_id.clone())
                    .and_modify(|cur| {
                        if s.updated_at > cur.updated_at {
                            *cur = s.clone();
                        }
                    })
                    .or_insert_with(|| s.clone());
            }
        }

        let mut per_chat: Vec<PerChatTelemetryDto> = Vec::with_capacity(req.chats.len());
        let mut active_chat_ids: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();

        for chat in &req.chats {
            active_chat_ids.insert(chat.chat_id.clone());
            let state = self
                .chat_transcripts
                .entry(chat.chat_id.clone())
                .or_default();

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

            if !transcript_path.as_os_str().is_empty() && transcript_path.is_file() {
                state.ingest_transcript_file(
                    &mut self.tailer,
                    &transcript_path,
                    &chat.chat_id,
                    &chat.host,
                    max_logs,
                );
            }

            let gf_session = sessions_by_conv.get(&chat.chat_id).cloned();
            per_chat.push(state.to_dto(&chat.chat_id, &chat.host, gf_session));
        }

        // Immediately drop transcript state for archived chats removed from discovery.
        self.chat_transcripts
            .retain(|k, _| active_chat_ids.contains(k));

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

        let mut merged_logs: Vec<TerminalLogDto> = self.fleet_logs.iter().cloned().collect();
        merged_logs.sort_by(|a, b| b.ts_utc.cmp(&a.ts_utc));
        merged_logs.truncate(max_logs);

        TelemetryRollupDto {
            ok: true,
            polled_at_unix_ms: now_ms,
            supervisor,
            zero_llm: zero_llm_out,
            local_agents,
            graphify_sessions,
            per_chat,
            fleet_logs: merged_logs,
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
                        self.zero_llm.repomap_calls = self.zero_llm.repomap_calls.saturating_add(1)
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
                    host: caller_to_host(&caller),
                    chat_id: String::new(),
                },
                max_logs,
            );
        }
    }

    fn read_local_aide_circuit(&self, now_ms: i64) -> CircuitBreakerDto {
        let path = Path::new(&self.cfg.local_aide_state_dir).join("circuit-breaker.json");
        let Ok(bytes) = std::fs::read(&path) else {
            return CircuitBreakerDto {
                state: "closed".to_string(),
                ..Default::default()
            };
        };
        let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
            return CircuitBreakerDto {
                state: "unknown".to_string(),
                ..Default::default()
            };
        };
        let open_until = v.get("openUntilMs").and_then(Value::as_i64).unwrap_or(0);
        let failures = v
            .get("consecutiveFailures")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let last_err = str_field(&v, "lastError");
        let is_open = open_until > now_ms;
        CircuitBreakerDto {
            state: if is_open {
                "open".to_string()
            } else {
                "closed".to_string()
            },
            consecutive_failures: failures,
            remaining_sec: if is_open {
                (open_until - now_ms) / 1000
            } else {
                0
            },
            last_error: last_err,
        }
    }

    fn read_active_model(&self) -> (String, String, String) {
        let path = Path::new(&self.cfg.local_aide_state_dir).join("active-model.json");
        let Ok(bytes) = std::fs::read(&path) else {
            return (String::new(), String::new(), String::new());
        };
        let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
            return (String::new(), String::new(), String::new());
        };
        (
            str_field(&v, "version"),
            str_field(&v, "model"),
            str_field(&v, "digest"),
        )
    }

    fn scan_tool_cache(&self) -> (u64, u64) {
        let dir = Path::new(&self.cfg.local_aide_state_dir).join("tool-cache");
        let Ok(entries) = std::fs::read_dir(&dir) else {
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

    fn scan_local_agents(&self) -> Vec<LocalAgentFileDto> {
        let dir = Path::new(&self.cfg.local_aide_state_dir).join("agents");
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return Vec::new();
        };
        let mut files: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let mtime = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            files.push((mtime, p));
        }
        files.sort_by(|a, b| b.0.cmp(&a.0));
        files.truncate(24);

        let mut agents = Vec::with_capacity(files.len());
        for (_, path) in files {
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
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
            agents.push(LocalAgentFileDto {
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
            });
        }
        agents
    }

    fn scan_graphify_sessions(&self) -> Vec<GraphifySessionDto> {
        if self.cfg.graphify_home_dir.is_empty() {
            return Vec::new();
        }
        let sessions_root = Path::new(&self.cfg.graphify_home_dir).join("sessions");
        let Ok(hosts) = std::fs::read_dir(&sessions_root) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for host_ent in hosts.flatten() {
            let host_path = host_ent.path();
            if !host_path.is_dir() {
                continue;
            }
            let host_name = host_ent.file_name().to_string_lossy().to_ascii_lowercase();
            let Ok(projs) = std::fs::read_dir(&host_path) else {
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
                    let Ok(bytes) = std::fs::read(&fp) else {
                        continue;
                    };
                    let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
                        continue;
                    };
                    let turn_graph_queried = match v.get("turn_graph_queried") {
                        Some(Value::Bool(b)) => *b,
                        Some(Value::Number(n)) => n.as_u64().unwrap_or(0) > 0,
                        _ => false,
                    };
                    out.push(GraphifySessionDto {
                        host: {
                            let h = str_field(&v, "host");
                            if h.is_empty() {
                                host_name.clone()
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
                    });
                }
            }
        }
        out.sort_by(|a, b| {
            b.updated_at
                .partial_cmp(&a.updated_at)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out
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
    if s.len() < 19 {
        return None;
    }
    let year: i64 = s[0..4].parse().ok()?;
    let month: i64 = s[5..7].parse().ok()?;
    let day: i64 = s[8..10].parse().ok()?;
    let hour: i64 = s[11..13].parse().ok()?;
    let min: i64 = s[14..16].parse().ok()?;
    let sec: i64 = s[17..19].parse().ok()?;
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
