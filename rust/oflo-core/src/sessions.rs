use crate::harnesses::{embedded_registry, EnvPathOverrides};
use crate::models::{
    ChatSession, ChildSubagentNode, DataProvenance, HarnessDescriptor, HarnessRegistryDocument,
    ModelFamily, PricingMatchKind, TelemetryEvent, UsageRecord,
};
use crate::pricing::{infer_model_family, ModelPricingService};
use crate::telemetry::compute_net_cloud_tokens_saved;
use chrono::{DateTime, TimeZone, Utc};
use rusqlite::{Connection, OpenFlags};
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, UNIX_EPOCH};

/// Copies a SQLite database together with its `-wal` and `-shm` sidecars into a unique temporary
/// directory, opens it read-only with `PRAGMA query_only = ON`, and removes the temp dir on drop.
pub struct SafeSqliteSnapshot {
    temp_dir: PathBuf,
    conn: Connection,
}

impl SafeSqliteSnapshot {
    pub fn open(db_path: &Path, max_bytes: u64) -> Option<Self> {
        let meta = fs::metadata(db_path).ok()?;
        if meta.len() == 0 || meta.len() > max_bytes {
            return None;
        }
        let temp_dir = std::env::temp_dir()
            .join("oflo-db-snap")
            .join(uuid::Uuid::new_v4().simple().to_string());
        fs::create_dir_all(&temp_dir).ok()?;

        let file_name = db_path.file_name()?;
        let snap_db = temp_dir.join(file_name);
        if fs::copy(db_path, &snap_db).is_err() {
            let _ = fs::remove_dir_all(&temp_dir);
            return None;
        }
        let wal = PathBuf::from(format!("{}-wal", db_path.display()));
        if wal.is_file() {
            let _ = fs::copy(&wal, PathBuf::from(format!("{}-wal", snap_db.display())));
        }
        let shm = PathBuf::from(format!("{}-shm", db_path.display()));
        if shm.is_file() {
            let _ = fs::copy(&shm, PathBuf::from(format!("{}-shm", snap_db.display())));
        }

        let conn = Connection::open_with_flags(
            &snap_db,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .ok()?;
        let _ = conn.execute_batch("PRAGMA query_only = ON;");
        Some(Self { temp_dir, conn })
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }
}

impl Drop for SafeSqliteSnapshot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.temp_dir);
    }
}

#[derive(Debug, Clone, Default)]
pub struct ScanSnapshot {
    pub sessions: Vec<ChatSession>,
    pub usage_records: Vec<UsageRecord>,
    pub warnings: Vec<String>,
    pub scan_duration_ms: u64,
    pub revision: u64,
}

#[derive(Debug, Clone)]
struct CachedFileScan {
    mtime_ns: u128,
    size: u64,
    pricing_generation: u64,
    sessions: Vec<ChatSession>,
    records: Vec<UsageRecord>,
}

/// Coalesced refresh coordinator (**Bug 5 fix**):
/// Guarantees that a `force_refresh: true` `[ SYNC ]` request arriving while a background scan is
/// already running is NEVER silently dropped — it marks a pending forced rerun and executes once
/// more immediately when the in-flight pass completes!
#[derive(Debug, Default)]
struct CoalesceState {
    in_flight: bool,
    pending_refresh: bool,
    pending_force: bool,
}

pub struct SessionUsageScanner {
    env_paths: EnvPathOverrides,
    state_dir: PathBuf,
    pricing: Arc<ModelPricingService>,
    registry: HarnessRegistryDocument,
    file_cache: Mutex<FxHashMap<PathBuf, CachedFileScan>>,
    coalesce: Mutex<CoalesceState>,
    latest: Mutex<ScanSnapshot>,
}

impl SessionUsageScanner {
    pub fn new(
        state_dir: impl Into<PathBuf>,
        pricing: Arc<ModelPricingService>,
        registry: Option<HarnessRegistryDocument>,
    ) -> Self {
        Self {
            env_paths: EnvPathOverrides::from_system(),
            state_dir: state_dir.into(),
            pricing,
            registry: registry.unwrap_or_else(embedded_registry),
            file_cache: Mutex::new(FxHashMap::default()),
            coalesce: Mutex::new(CoalesceState::default()),
            latest: Mutex::new(ScanSnapshot::default()),
        }
    }

    pub fn with_env_overrides(mut self, env_paths: EnvPathOverrides) -> Self {
        self.env_paths = env_paths;
        self
    }

    pub fn latest_snapshot(&self) -> ScanSnapshot {
        self.latest.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn invalidate_cache(&self) {
        if let Ok(mut guard) = self.file_cache.lock() {
            guard.clear();
        }
    }

    /// Runs a coalesced scan across all 14 harnesses + local-aide `telemetry.jsonl`.
    /// Returns `(snapshot, runs_executed)`.
    pub fn refresh_coalesced(&self, force_refresh: bool) -> (ScanSnapshot, usize) {
        {
            let mut st = self.coalesce.lock().unwrap_or_else(|e| e.into_inner());
            if st.in_flight {
                st.pending_refresh = true;
                if force_refresh {
                    st.pending_force = true;
                }
                let snap = self.latest_snapshot();
                return (snap, 0);
            }
            st.in_flight = true;
        }

        let mut runs = 0usize;
        let mut cur_force = force_refresh;

        loop {
            if cur_force {
                self.invalidate_cache();
            }
            let snap = self.scan_once();
            runs += 1;
            {
                let mut lat = self.latest.lock().unwrap_or_else(|e| e.into_inner());
                let next_rev = lat.revision.saturating_add(1);
                let mut updated = snap;
                updated.revision = next_rev;
                *lat = updated;
            }

            let mut st = self.coalesce.lock().unwrap_or_else(|e| e.into_inner());
            if st.pending_refresh {
                cur_force = st.pending_force;
                st.pending_refresh = false;
                st.pending_force = false;
                continue;
            }
            st.in_flight = false;
            break;
        }

        (self.latest_snapshot(), runs)
    }

    /// Test helper allowing an external caller to simulate an in-flight scan lock while another
    /// thread submits `force_refresh: true`.
    pub fn mark_in_flight_for_test(&self, in_flight: bool) -> (bool, bool) {
        let mut st = self.coalesce.lock().unwrap_or_else(|e| e.into_inner());
        let prev = (st.pending_refresh, st.pending_force);
        st.in_flight = in_flight;
        if !in_flight {
            st.pending_refresh = false;
            st.pending_force = false;
        }
        prev
    }

    pub fn scan_once(&self) -> ScanSnapshot {
        let started = Instant::now();
        let mut sessions = Vec::new();
        let mut records = Vec::new();
        let mut warnings = Vec::new();

        for h in &self.registry.harnesses {
            self.scan_harness(h, &mut sessions, &mut records, &mut warnings);
        }

        // Scan local-aide telemetry.jsonl for local usage + delegated USD savings
        self.scan_local_telemetry(&mut records, &mut warnings);

        // Sort sessions deterministically: active -> pinned -> newest modified
        sessions.sort_by(|a, b| {
            b.is_active
                .cmp(&a.is_active)
                .then_with(|| b.is_pinned.cmp(&a.is_pinned))
                .then_with(|| b.last_modified_utc.cmp(&a.last_modified_utc))
                .then_with(|| a.chat_id.cmp(&b.chat_id))
        });

        ScanSnapshot {
            sessions,
            usage_records: records,
            warnings,
            scan_duration_ms: started.elapsed().as_millis() as u64,
            revision: 0,
        }
    }

    fn detect_dir_for_harness(&self, h: &HarnessDescriptor) -> String {
        for raw in &h.detect_paths {
            let exp = self.env_paths.expand_template(raw, "");
            if Path::new(&exp).is_dir() {
                return exp;
            }
        }
        h.detect_paths
            .first()
            .map(|p| self.env_paths.expand_template(p, ""))
            .unwrap_or_default()
    }

    fn scan_harness(
        &self,
        h: &HarnessDescriptor,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
        warnings: &mut Vec<String>,
    ) {
        let detected_dir = self.detect_dir_for_harness(h);
        let mut seen_session_ids: FxHashSet<String> = FxHashSet::default();
        let mut seen_paths: FxHashSet<PathBuf> = FxHashSet::default();

        for src in &h.session_sources {
            let expanded = PathBuf::from(self.env_paths.expand_template(&src.path, &detected_dir));
            let aux = src
                .aux_path
                .as_ref()
                .map(|a| PathBuf::from(self.env_paths.expand_template(a, &detected_dir)));
            if !seen_paths.insert(expanded.clone()) {
                continue;
            }
            match src.kind.as_str() {
                "antigravity-sqlite" => {
                    self.scan_antigravity(h, &expanded, aux.as_deref(), sessions, records);
                }
                "cursor-sqlite" => {
                    self.scan_cursor_sqlite(h, &expanded, sessions);
                }
                "cursor-vscdb" => {
                    self.scan_cursor_vscdb(h, &expanded, sessions, records);
                }
                "claude-jsonl" => {
                    self.scan_claude_jsonl(h, &expanded, sessions, records);
                }
                "codex-jsonl" => {
                    self.scan_codex_jsonl(h, &expanded, sessions, records);
                }
                "vscode-chat-sessions" => {
                    self.scan_vscode_chats(h, &expanded, sessions, records);
                }
                "windsurf-metadata" => {
                    self.scan_windsurf_metadata(h, &expanded, sessions, warnings);
                }
                "cline-tasks" => {
                    self.scan_cline_like_tasks(h, &expanded, sessions, records);
                }
                "opencode-json" => {
                    self.scan_opencode(h, &expanded, sessions, records);
                }
                "continue-sessions" => {
                    self.scan_continue_sessions(h, &expanded, sessions, records);
                }
                "aider-history" => {
                    self.scan_aider_history(h, &expanded, sessions);
                }
                "zed-sqlite" => {
                    self.scan_zed_sqlite(h, &expanded, sessions, records);
                }
                "gemini-cli-json" => {
                    self.scan_gemini_cli(h, &expanded, sessions, records);
                }
                _ => {}
            }
        }

        // Also scan usage-only sources (e.g., Aider analytics JSONL or OpenCode message store)
        for usrc in &h.usage_sources {
            let expanded = PathBuf::from(self.env_paths.expand_template(&usrc.path, &detected_dir));
            if seen_paths.contains(&expanded) {
                continue;
            }
            match usrc.kind.as_str() {
                "aider-analytics" => {
                    self.scan_aider_analytics(h, &expanded, records);
                }
                "opencode-json" => {
                    self.scan_opencode(h, &expanded, sessions, records);
                }
                _ => {}
            }
        }

        // Deduplicate sessions for this harness
        sessions.retain(|s| {
            if s.harness_id != h.id {
                return true;
            }
            seen_session_ids.insert(format!("{}:{}", s.harness_id, s.chat_id))
        });
    }

    fn scan_antigravity(
        &self,
        h: &HarnessDescriptor,
        db_path: &Path,
        brain_dir: Option<&Path>,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) {
        let mut project_by_conv: FxHashMap<String, String> = FxHashMap::default();

        // 1. Scan ~/.gemini/antigravity/annotations/*.pbtxt for archived chats & title fallbacks
        let annotations_dir = brain_dir
            .and_then(|b| b.parent())
            .or_else(|| db_path.parent())
            .map(|p| p.join("annotations"));
        let (archived_ids, annotation_titles) = annotations_dir
            .as_deref()
            .map(scan_antigravity_annotations)
            .unwrap_or_default();

        // 2. Fast streaming scan of brain/<id>/.system_generated/logs/transcript.jsonl for
        //    subagent links (`invoke_subagent` / `swarm` conversationId + subagent markers)
        let (transcript_subagent_ids, transcript_child_to_parent) = brain_dir
            .map(scan_brain_subagent_links)
            .unwrap_or_default();

        #[derive(Clone)]
        struct RawAgRow {
            id: String,
            title: String,
            preview: String,
            steps: i32,
            last_mod: DateTime<Utc>,
            ws: String,
            status: String,
            agent_name: String,
            parent_id: String,
            not_fully_idle: bool,
        }

        let mut raw_rows: Vec<RawAgRow> = Vec::new();
        if db_path.is_file() {
            if let Some(snap) = SafeSqliteSnapshot::open(db_path, 128 * 1024 * 1024) {
                let mut col_names: FxHashSet<String> = FxHashSet::default();
                if let Ok(mut info) = snap
                    .conn()
                    .prepare("PRAGMA table_info(conversation_summaries)")
                {
                    if let Ok(cols) = info.query_map([], |r| r.get::<_, String>(1)) {
                        for c in cols.flatten() {
                            col_names.insert(c.to_ascii_lowercase());
                        }
                    }
                }
                let has_agent = col_names.contains("agent_name");
                let has_parent = col_names.contains("parent_conversation_id");
                let has_nfi = col_names.contains("not_fully_idle");
                let sql = format!(
                    "SELECT conversation_id, title, preview, step_count, last_modified_time, \
                     workspace_uris, status, {}, {}, {} \
                     FROM conversation_summaries ORDER BY last_modified_time DESC LIMIT 80",
                    if has_agent { "agent_name" } else { "''" },
                    if has_parent { "parent_conversation_id" } else { "''" },
                    if has_nfi { "not_fully_idle" } else { "0" },
                );
                if let Ok(mut stmt) = snap.conn().prepare(&sql) {
                    if let Ok(rows) = stmt.query_map([], |row| {
                        Ok((
                            row.get::<_, String>(0).unwrap_or_default(),
                            row.get::<_, String>(1).unwrap_or_default(),
                            row.get::<_, String>(2).unwrap_or_default(),
                            row.get::<_, i32>(3).unwrap_or(0),
                            row.get::<_, ValueOrText>(4).ok(),
                            row.get::<_, String>(5).unwrap_or_default(),
                            row.get::<_, String>(6).unwrap_or_default(),
                            row.get::<_, String>(7).unwrap_or_default(),
                            row.get::<_, String>(8).unwrap_or_default(),
                            row.get::<_, i64>(9).unwrap_or(0),
                        ))
                    }) {
                        for (
                            id,
                            title,
                            preview,
                            steps,
                            mod_val,
                            ws_uris,
                            status,
                            agent_name,
                            parent_id,
                            nfi,
                        ) in rows.flatten()
                        {
                            if id.trim().is_empty() {
                                continue;
                            }
                            let ws = parse_workspace_uri_field(&ws_uris);
                            if !ws.is_empty() {
                                project_by_conv.insert(id.clone(), leaf_name(&ws));
                            }
                            let last_mod = mod_val
                                .as_ref()
                                .and_then(parse_sqlite_ts)
                                .unwrap_or_else(Utc::now);
                            raw_rows.push(RawAgRow {
                                id,
                                title,
                                preview,
                                steps,
                                last_mod,
                                ws,
                                status,
                                agent_name,
                                parent_id: parent_id.trim().to_string(),
                                not_fully_idle: nfi != 0,
                            });
                        }
                    }
                }
            }
        }

        // 3. Separate child subagents from root conversations (both SQLite parent_conversation_id
        //    AND transcript invoke_subagent / swarm conversationId links!)
        let mut children_by_parent: FxHashMap<String, Vec<ChildSubagentNode>> =
            FxHashMap::default();
        let mut attached_child_ids: FxHashSet<String> = FxHashSet::default();
        let mut root_rows: Vec<RawAgRow> = Vec::new();

        for r in raw_rows {
            let id_lower = r.id.to_ascii_lowercase();
            let resolved_parent = if !r.parent_id.is_empty() {
                Some(r.parent_id.to_ascii_lowercase())
            } else {
                transcript_child_to_parent.get(&id_lower).cloned()
            };
            let is_subagent = resolved_parent.is_some()
                || transcript_subagent_ids.contains(&id_lower);

            if is_subagent {
                if let Some(parent_key) = resolved_parent {
                    let is_active =
                        r.status.to_ascii_uppercase().contains("RUNNING") || r.not_fully_idle;
                    let node = ChildSubagentNode {
                        conversation_id: r.id.clone(),
                        agent_name: if r.agent_name.trim().is_empty() {
                            "subagent".to_string()
                        } else {
                            r.agent_name.clone()
                        },
                        title: if r.title.trim().is_empty() {
                            short_id(&r.id)
                        } else {
                            r.title.clone()
                        },
                        model_id: String::new(),
                        is_active,
                        step_count: r.steps,
                        focus: r.preview.clone(),
                    };
                    attached_child_ids.insert(id_lower);
                    children_by_parent.entry(parent_key).or_default().push(node);
                }
            } else {
                root_rows.push(r);
            }
        }

        // Attach any transcript-discovered child subagent that had no SQLite row yet
        for (child_lower, parent_lower) in &transcript_child_to_parent {
            if attached_child_ids.contains(child_lower) {
                continue;
            }
            children_by_parent
                .entry(parent_lower.clone())
                .or_default()
                .push(ChildSubagentNode {
                    conversation_id: child_lower.clone(),
                    agent_name: "subagent".to_string(),
                    title: short_id(child_lower),
                    model_id: String::new(),
                    is_active: false,
                    step_count: 0,
                    focus: String::new(),
                });
        }

        // 4. Emit ONLY non-archived root conversations as top-level chat tabs
        for r in root_rows {
            let id_lower = r.id.to_ascii_lowercase();
            if archived_ids.contains(&id_lower) {
                continue;
            }
            let transcript_path = brain_dir
                .map(|b| {
                    b.join(&r.id)
                        .join(".system_generated")
                        .join("logs")
                        .join("transcript.jsonl")
                })
                .filter(|p| p.is_file())
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default();

            let title = if !r.title.trim().is_empty() {
                r.title.trim().to_string()
            } else if let Some(ann_title) = annotation_titles.get(&id_lower) {
                ann_title.clone()
            } else {
                short_id(&r.id)
            };

            let child_subagents = children_by_parent.remove(&id_lower).unwrap_or_default();
            let is_active =
                r.status.to_ascii_uppercase().contains("RUNNING") || r.not_fully_idle;

            sessions.push(ChatSession {
                chat_id: r.id.clone(),
                harness_id: h.id.clone(),
                short_badge: h.short_badge.clone(),
                title,
                preview: r.preview,
                workspace_root: r.ws,
                transcript_path,
                model_id: String::new(),
                step_count: r.steps,
                is_active,
                is_pinned: false,
                last_modified_utc: r.last_mod,
                provenance: DataProvenance::Exact,
                provenance_note: "Antigravity SQLite + transcript".to_string(),
                child_subagents,
            });
        }

        // 5. Parse all brain transcripts for historical token usage accuracy
        if let Some(brain) = brain_dir {
            if let Ok(entries) = fs::read_dir(brain) {
                for entry in entries.flatten() {
                    let conv_dir = entry.path();
                    if !conv_dir.is_dir() {
                        continue;
                    }
                    let conv_id = entry.file_name().to_string_lossy().to_string();
                    let transcript = conv_dir
                        .join(".system_generated")
                        .join("logs")
                        .join("transcript.jsonl");
                    if !transcript.is_file() {
                        continue;
                    }
                    let project = project_by_conv
                        .get(&conv_id)
                        .cloned()
                        .unwrap_or_else(|| "Antigravity".to_string());
                    self.cached_file_scan(&transcript, |path| {
                        let parsed = parse_antigravity_transcript(
                            path,
                            &conv_id,
                            &project,
                            &self.pricing,
                        );
                        (Vec::new(), parsed)
                    }, sessions, records);
                }
            }
        }
    }

    fn scan_cursor_sqlite(
        &self,
        h: &HarnessDescriptor,
        db_path: &Path,
        sessions: &mut Vec<ChatSession>,
    ) {
        if !db_path.is_file() {
            return;
        }
        let Some(snap) = SafeSqliteSnapshot::open(db_path, 256 * 1024 * 1024) else {
            return;
        };
        if let Ok(mut stmt) = snap.conn().prepare(
            "SELECT id, title, scope, updated_at FROM conversations WHERE COALESCE(is_archived, 0) = 0 ORDER BY updated_at DESC LIMIT 30",
        ) {
            if let Ok(rows) = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0).unwrap_or_default(),
                    row.get::<_, String>(1).unwrap_or_default(),
                    row.get::<_, String>(2).unwrap_or_default(),
                    row.get::<_, ValueOrText>(3).ok(),
                ))
            }) {
                let now = Utc::now();
                for (id, title, scope, upd) in rows.flatten() {
                    if id.trim().is_empty() {
                        continue;
                    }
                    let ts = upd.as_ref().and_then(parse_sqlite_ts).unwrap_or(now);
                    let is_active = now.signed_duration_since(ts).num_minutes() < 15;
                    sessions.push(ChatSession {
                        chat_id: id.clone(),
                        harness_id: h.id.clone(),
                        short_badge: h.short_badge.clone(),
                        title: if title.trim().is_empty() {
                            short_id(&id)
                        } else {
                            title
                        },
                        preview: String::new(),
                        workspace_root: parse_workspace_uri_field(&scope),
                        transcript_path: String::new(),
                        model_id: String::new(),
                        step_count: 0,
                        is_active,
                        is_pinned: false,
                        last_modified_utc: ts,
                        provenance: DataProvenance::Exact,
                        provenance_note: "Cursor conversation-search.db".to_string(),
                        child_subagents: Vec::new(),
                    });
                }
            }
        };
    }

    fn scan_cursor_vscdb(
        &self,
        h: &HarnessDescriptor,
        db_path: &Path,
        _sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) {
        if !db_path.is_file() {
            return;
        }
        let Some(snap) = SafeSqliteSnapshot::open(db_path, 256 * 1024 * 1024) else {
            return;
        };
        if let Ok(mut stmt) = snap.conn().prepare(
            "SELECT key, value FROM cursorDiskKV WHERE key LIKE 'bubbleId:%' LIMIT 500",
        ) {
            if let Ok(rows) = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0).unwrap_or_default(),
                    row.get::<_, String>(1).unwrap_or_default(),
                ))
            }) {
                for (key, val_str) in rows.flatten() {
                    let Ok(v) = serde_json::from_str::<Value>(&val_str) else {
                        continue;
                    };
                    let token_count = v.get("tokenCount").or_else(|| v.get("usage"));
                    let Some(tc) = token_count else {
                        continue;
                    };
                    let in_tok = json_i64(tc, &["inputTokens", "input_tokens", "promptTokens"]);
                    let out_tok = json_i64(tc, &["outputTokens", "output_tokens", "completionTokens"]);
                    let cache_tok = json_i64(tc, &["cacheReadTokens", "cache_read_tokens"]);
                    if in_tok == 0 && out_tok == 0 && cache_tok == 0 {
                        continue;
                    }
                    let model = v
                        .get("modelInfo")
                        .and_then(|m| m.get("modelName"))
                        .or_else(|| v.get("model"))
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let ts = v
                        .get("createdAt")
                        .and_then(parse_json_timestamp)
                        .unwrap_or_else(Utc::now);
                    records.push(build_usage_record(
                        ts,
                        &h.id,
                        model,
                        "Cursor",
                        in_tok,
                        cache_tok,
                        out_tok,
                        1,
                        None,
                        DataProvenance::Exact,
                        format!("cursor:{key}"),
                        &self.pricing,
                    ));
                }
            }
        };
    }

    fn scan_claude_jsonl(
        &self,
        h: &HarnessDescriptor,
        root: &Path,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) {
        let mut files = Vec::new();
        collect_files_with_ext(root, "jsonl", 3, 200, &mut files);
        for f in files {
            self.cached_file_scan(
                &f,
                |path| parse_claude_jsonl_file(path, h, &self.pricing),
                sessions,
                records,
            );
        }
    }

    fn scan_codex_jsonl(
        &self,
        h: &HarnessDescriptor,
        root: &Path,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) {
        let mut files = Vec::new();
        collect_files_with_ext(root, "jsonl", 4, 200, &mut files);
        for f in files {
            self.cached_file_scan(
                &f,
                |path| parse_codex_jsonl_file(path, h, &self.pricing),
                sessions,
                records,
            );
        }
    }

    fn scan_vscode_chats(
        &self,
        h: &HarnessDescriptor,
        root: &Path,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) {
        let mut files = Vec::new();
        collect_files_matching_parent(root, "chatSessions", "json", 3, 120, &mut files);
        for f in files {
            self.cached_file_scan(
                &f,
                |path| parse_vscode_chat_file(path, h, &self.pricing),
                sessions,
                records,
            );
        }
    }

    /// Windsurf Cascade transcripts are encrypted `.pb` files. We NEVER fabricate tokens or text;
    /// we emit honest file-activity metadata sessions (`DataProvenance::Unavailable`).
    fn scan_windsurf_metadata(
        &self,
        h: &HarnessDescriptor,
        cascade_dir: &Path,
        sessions: &mut Vec<ChatSession>,
        warnings: &mut Vec<String>,
    ) {
        if !cascade_dir.is_dir() {
            return;
        }
        let Ok(entries) = fs::read_dir(cascade_dir) else {
            return;
        };
        let now = Utc::now();
        let mut pb_count = 0usize;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("pb") {
                continue;
            }
            pb_count += 1;
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            let mtime = system_time_to_utc(meta.modified().ok());
            let is_active = now.signed_duration_since(mtime).num_minutes() < 15;
            let id = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("cascade")
                .to_string();
            sessions.push(ChatSession {
                chat_id: id.clone(),
                harness_id: h.id.clone(),
                short_badge: h.short_badge.clone(),
                title: format!("Windsurf Cascade ({})", short_id(&id)),
                preview: format!(
                    "Encrypted Cascade session ({} KB) — cloud token counts unavailable",
                    (meta.len() / 1024).max(1)
                ),
                workspace_root: String::new(),
                transcript_path: String::new(),
                model_id: String::new(),
                step_count: 0,
                is_active,
                is_pinned: false,
                last_modified_utc: mtime,
                provenance: DataProvenance::Unavailable,
                provenance_note:
                    "Windsurf Cascade .pb transcripts are encrypted; honest metadata only (no fabricated tokens)."
                        .to_string(),
                child_subagents: Vec::new(),
            });
        }
        if pb_count > 0 {
            warnings.push(format!(
                "Windsurf: detected {pb_count} encrypted Cascade .pb session(s); cloud token counts marked Unavailable (local offload savings tracked accurately)."
            ));
        }
    }

    fn scan_cline_like_tasks(
        &self,
        h: &HarnessDescriptor,
        tasks_dir: &Path,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) {
        let Ok(entries) = fs::read_dir(tasks_dir) else {
            return;
        };
        for entry in entries.flatten() {
            let task_dir = entry.path();
            if !task_dir.is_dir() {
                continue;
            }
            let ui_msg = task_dir.join("ui_messages.json");
            if ui_msg.is_file() {
                let task_id = entry.file_name().to_string_lossy().to_string();
                self.cached_file_scan(
                    &ui_msg,
                    |path| parse_cline_ui_messages(path, &task_id, h, &self.pricing),
                    sessions,
                    records,
                );
            }
        }
    }

    fn scan_opencode(
        &self,
        h: &HarnessDescriptor,
        root: &Path,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) {
        let mut files = Vec::new();
        collect_files_with_ext(root, "json", 3, 200, &mut files);
        for f in files {
            self.cached_file_scan(
                &f,
                |path| parse_opencode_json_file(path, h, &self.pricing),
                sessions,
                records,
            );
        }
    }

    fn scan_continue_sessions(
        &self,
        h: &HarnessDescriptor,
        root: &Path,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) {
        let mut files = Vec::new();
        collect_files_with_ext(root, "json", 2, 100, &mut files);
        for f in files {
            self.cached_file_scan(
                &f,
                |path| parse_continue_session_file(path, h, &self.pricing),
                sessions,
                records,
            );
        }
    }

    fn scan_aider_history(
        &self,
        h: &HarnessDescriptor,
        history_path: &Path,
        sessions: &mut Vec<ChatSession>,
    ) {
        if !history_path.is_file() {
            return;
        }
        let mut dummy = Vec::new();
        self.cached_file_scan(
            history_path,
            |path| (parse_aider_history_file(path, h), Vec::new()),
            sessions,
            &mut dummy,
        );
    }

    fn scan_aider_analytics(
        &self,
        h: &HarnessDescriptor,
        analytics_path: &Path,
        records: &mut Vec<UsageRecord>,
    ) {
        if !analytics_path.is_file() {
            return;
        }
        let mut dummy = Vec::new();
        self.cached_file_scan(
            analytics_path,
            |path| (Vec::new(), parse_aider_analytics_jsonl(path, h, &self.pricing)),
            &mut dummy,
            records,
        );
    }

    /// Scans Zed SQLite threads database (supports BOTH `%LOCALAPPDATA%/Zed/threads/threads.db`
    /// AND `%LOCALAPPDATA%/Zed/db/0-stable/threads.db` via WAL-safe snapshot!).
    fn scan_zed_sqlite(
        &self,
        h: &HarnessDescriptor,
        db_path: &Path,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) {
        if !db_path.is_file() {
            return;
        }
        let Some(snap) = SafeSqliteSnapshot::open(db_path, 128 * 1024 * 1024) else {
            return;
        };

        // Tolerate both `threads(id, summary, updated_at, data)` and minimal schemas
        let queries = [
            "SELECT id, summary, updated_at FROM threads ORDER BY updated_at DESC LIMIT 40",
            "SELECT id, title, updated_at FROM threads ORDER BY updated_at DESC LIMIT 40",
        ];

        for sql in queries {
            if let Ok(mut stmt) = snap.conn().prepare(sql) {
                if let Ok(rows) = stmt.query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0).unwrap_or_default(),
                        row.get::<_, String>(1).unwrap_or_default(),
                        row.get::<_, ValueOrText>(2).ok(),
                    ))
                }) {
                    let now = Utc::now();
                    for (id, summary, upd) in rows.flatten() {
                        if id.trim().is_empty() {
                            continue;
                        }
                        let ts = upd.as_ref().and_then(parse_sqlite_ts).unwrap_or(now);
                        let active = now.signed_duration_since(ts).num_minutes() < 15;
                        sessions.push(ChatSession {
                            chat_id: id.clone(),
                            harness_id: h.id.clone(),
                            short_badge: h.short_badge.clone(),
                            title: if summary.trim().is_empty() {
                                format!("Zed Thread ({})", short_id(&id))
                            } else {
                                summary
                            },
                            preview: db_path
                                .file_name()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_default(),
                            workspace_root: String::new(),
                            transcript_path: String::new(),
                            model_id: String::new(),
                            step_count: 0,
                            is_active: active,
                            is_pinned: false,
                            last_modified_utc: ts,
                            provenance: DataProvenance::Estimated,
                            provenance_note: format!("Zed SQLite ({})", db_path.display()),
                            child_subagents: Vec::new(),
                        });
                    }
                    break;
                }
            }
        }

        // Optional token usage column if present in newer Zed schemas
        if let Ok(mut stmt) = snap.conn().prepare(
            "SELECT id, model, input_tokens, output_tokens, updated_at FROM thread_usage LIMIT 200",
        ) {
            if let Ok(rows) = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0).unwrap_or_default(),
                    row.get::<_, String>(1).unwrap_or_default(),
                    row.get::<_, i64>(2).unwrap_or(0),
                    row.get::<_, i64>(3).unwrap_or(0),
                    row.get::<_, ValueOrText>(4).ok(),
                ))
            }) {
                for (id, model, in_tok, out_tok, upd) in rows.flatten() {
                    if in_tok <= 0 && out_tok <= 0 {
                        continue;
                    }
                    let ts = upd.as_ref().and_then(parse_sqlite_ts).unwrap_or_else(Utc::now);
                    records.push(build_usage_record(
                        ts,
                        &h.id,
                        &model,
                        "Zed",
                        in_tok,
                        0,
                        out_tok,
                        1,
                        None,
                        DataProvenance::Estimated,
                        format!("zed:{id}"),
                        &self.pricing,
                    ));
                }
            }
        };
    }

    fn scan_gemini_cli(
        &self,
        h: &HarnessDescriptor,
        root: &Path,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) {
        let mut files = Vec::new();
        collect_files_with_ext(root, "json", 4, 150, &mut files);
        for f in files {
            self.cached_file_scan(
                &f,
                |path| parse_gemini_cli_file(path, h, &self.pricing),
                sessions,
                records,
            );
        }
    }

    fn scan_local_telemetry(&self, records: &mut Vec<UsageRecord>, warnings: &mut Vec<String>) {
        let path = self.state_dir.join("telemetry.jsonl");
        if !path.is_file() {
            return;
        }
        let mut dummy_sessions = Vec::new();
        self.cached_file_scan(
            &path,
            |p| {
                let mut out = Vec::new();
                let Ok(file) = File::open(p) else {
                    return (Vec::new(), out);
                };
                for line in BufReader::new(file).lines().map_while(Result::ok) {
                    let clean = line.trim_start_matches('\u{feff}').trim();
                    if clean.is_empty() {
                        continue;
                    }
                    let Ok(mut ev) = serde_json::from_str::<TelemetryEvent>(clean) else {
                        continue;
                    };
                    if ev.synthetic {
                        continue;
                    }
                    self.pricing.stamp_telemetry_event(&mut ev);
                    let ts = DateTime::parse_from_rfc3339(&ev.ts)
                        .map(|d| d.with_timezone(&Utc))
                        .unwrap_or_else(|_| Utc::now());
                    let saved_tok = compute_net_cloud_tokens_saved(&ev);
                    let avoided_usd = ev.avoided_cloud_usd.unwrap_or(0.0);
                    let project = if !ev.workspace_root.trim().is_empty() {
                        leaf_name(&ev.workspace_root)
                    } else if !ev.caller_harness.trim().is_empty() {
                        ev.caller_harness.clone()
                    } else if !ev.caller.trim().is_empty() {
                        ev.caller.clone()
                    } else {
                        "Local Offload".to_string()
                    };
                    out.push(UsageRecord {
                        timestamp_utc: ts,
                        harness_id: "local-aide".to_string(),
                        family: ModelFamily::Local,
                        raw_model_id: if ev.model.trim().is_empty() {
                            "local-model".to_string()
                        } else {
                            ev.model.clone()
                        },
                        canonical_model_name: if ev.model.trim().is_empty() {
                            "Local Model".to_string()
                        } else {
                            ev.model.clone()
                        },
                        project_name: project,
                        uncached_input_tokens: saved_tok.max(ev.prompt_tokens),
                        cache_read_tokens: ev.cached_kv_tokens.unwrap_or(0).max(0),
                        output_tokens: ev.completion_tokens.max(0),
                        request_count: 1,
                        exact_cost_usd: Some(0.0),
                        estimated_cost_usd: 0.0,
                        avoided_cloud_usd: avoided_usd,
                        provenance: DataProvenance::Exact,
                        pricing_match_kind: ev
                            .pricing_match_kind
                            .unwrap_or(PricingMatchKind::Unavailable),
                        source_id: format!("local:{}:{}", ev.job_id, ev.ts),
                    });
                }
                (Vec::new(), out)
            },
            &mut dummy_sessions,
            records,
        );
        let _ = warnings;
    }

    fn cached_file_scan<F>(
        &self,
        path: &Path,
        parse_fn: F,
        sessions: &mut Vec<ChatSession>,
        records: &mut Vec<UsageRecord>,
    ) where
        F: FnOnce(&Path) -> (Vec<ChatSession>, Vec<UsageRecord>),
    {
        let Ok(meta) = fs::metadata(path) else {
            return;
        };
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let size = meta.len();
        let pricing_generation = self.pricing.cache_generation();

        {
            let guard = self.file_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cached) = guard.get(path) {
                if cached.mtime_ns == mtime_ns
                    && cached.size == size
                    && cached.pricing_generation == pricing_generation
                {
                    sessions.extend(cached.sessions.iter().cloned());
                    records.extend(cached.records.iter().cloned());
                    return;
                }
            }
        }

        let (s, r) = parse_fn(path);
        sessions.extend(s.iter().cloned());
        records.extend(r.iter().cloned());

        if let Ok(mut guard) = self.file_cache.lock() {
            guard.insert(
                path.to_path_buf(),
                CachedFileScan {
                    mtime_ns,
                    size,
                    pricing_generation,
                    sessions: s,
                    records: r,
                },
            );
        }
    }
}

// ============================================================================
// Per-Harness File Parsers
// ============================================================================

fn parse_antigravity_transcript(
    path: &Path,
    conv_id: &str,
    project: &str,
    pricing: &ModelPricingService,
) -> Vec<UsageRecord> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let mut records = Vec::new();
    let mut last_model = String::new();
    for (idx, line) in BufReader::new(file).lines().map_while(Result::ok).enumerate() {
        if !line.contains("input_tokens")
            && !line.contains("output_tokens")
            && !line.contains("cache_read_tokens")
        {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let in_tok = json_i64(&v, &["input_tokens"]);
        let cache_tok = json_i64(&v, &["cache_read_tokens"]);
        let out_tok = json_i64(&v, &["output_tokens"]);
        if in_tok == 0 && cache_tok == 0 && out_tok == 0 {
            continue;
        }
        if let Some(m) = v.get("model").and_then(Value::as_str) {
            if !m.trim().is_empty() {
                last_model = m.trim().to_string();
            }
        }
        let model = if last_model.is_empty() {
            "unknown"
        } else {
            last_model.as_str()
        };
        let ts = v
            .get("created_at")
            .or_else(|| v.get("timestamp"))
            .and_then(parse_json_timestamp)
            .unwrap_or_else(Utc::now);
        records.push(build_usage_record(
            ts,
            "antigravity",
            model,
            project,
            in_tok,
            cache_tok,
            out_tok,
            1,
            None,
            DataProvenance::Exact,
            format!("ag:{conv_id}:{idx}"),
            pricing,
        ));
    }
    records
}

fn parse_claude_jsonl_file(
    path: &Path,
    h: &HarnessDescriptor,
    pricing: &ModelPricingService,
) -> (Vec<ChatSession>, Vec<UsageRecord>) {
    let Ok(file) = File::open(path) else {
        return (Vec::new(), Vec::new());
    };
    let mut records = Vec::new();
    let mut session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("claude")
        .to_string();
    let mut cwd = String::new();
    let mut last_model = String::new();
    let mut last_ts = file_mtime_utc(path);
    let mut steps = 0i32;

    for (idx, line) in BufReader::new(file).lines().map_while(Result::ok).enumerate() {
        let Ok(v) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if let Some(sid) = v.get("sessionId").and_then(Value::as_str) {
            if !sid.trim().is_empty() {
                session_id = sid.to_string();
            }
        }
        if let Some(c) = v.get("cwd").and_then(Value::as_str) {
            if !c.trim().is_empty() {
                cwd = c.to_string();
            }
        }
        if let Some(ts) = v.get("timestamp").and_then(parse_json_timestamp) {
            last_ts = ts;
        }
        let msg = v.get("message").unwrap_or(&v);
        if let Some(m) = msg.get("model").and_then(Value::as_str) {
            if !m.trim().is_empty() {
                last_model = m.to_string();
            }
        }
        if let Some(usage) = msg.get("usage") {
            let in_tok = json_i64(usage, &["input_tokens", "inputTokens"]);
            let cache_tok = json_i64(
                usage,
                &["cache_read_input_tokens", "cache_read_tokens", "cacheReadTokens"],
            );
            let out_tok = json_i64(usage, &["output_tokens", "outputTokens"]);
            if in_tok > 0 || cache_tok > 0 || out_tok > 0 {
                steps += 1;
                let proj = if cwd.is_empty() {
                    "Claude Code".to_string()
                } else {
                    leaf_name(&cwd)
                };
                records.push(build_usage_record(
                    last_ts,
                    &h.id,
                    if last_model.is_empty() {
                        "claude-sonnet-4-5"
                    } else {
                        &last_model
                    },
                    &proj,
                    in_tok,
                    cache_tok,
                    out_tok,
                    1,
                    None,
                    DataProvenance::Exact,
                    format!("claude:{session_id}:{idx}"),
                    pricing,
                ));
            }
        }
    }

    let now = Utc::now();
    let title = if cwd.is_empty() {
        format!("Claude Code ({})", short_id(&session_id))
    } else {
        format!("{} ({})", leaf_name(&cwd), short_id(&session_id))
    };
    let session = ChatSession {
        chat_id: session_id,
        harness_id: h.id.clone(),
        short_badge: h.short_badge.clone(),
        title,
        preview: last_model.clone(),
        workspace_root: cwd,
        transcript_path: path.to_string_lossy().to_string(),
        model_id: last_model,
        step_count: steps,
        is_active: now.signed_duration_since(last_ts).num_minutes() < 15,
        is_pinned: false,
        last_modified_utc: last_ts,
        provenance: DataProvenance::Exact,
        provenance_note: "Claude Code JSONL transcript".to_string(),
        child_subagents: Vec::new(),
    };
    (vec![session], records)
}

fn parse_codex_jsonl_file(
    path: &Path,
    h: &HarnessDescriptor,
    pricing: &ModelPricingService,
) -> (Vec<ChatSession>, Vec<UsageRecord>) {
    let Ok(file) = File::open(path) else {
        return (Vec::new(), Vec::new());
    };
    let mut records = Vec::new();
    let mut session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("codex")
        .to_string();
    let mut cwd = String::new();
    let mut model = String::from("gpt-5-codex");
    let mut last_ts = file_mtime_utc(path);
    let mut steps = 0i32;

    for (idx, line) in BufReader::new(file).lines().map_while(Result::ok).enumerate() {
        let Ok(v) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if let Some(ts) = v.get("timestamp").and_then(parse_json_timestamp) {
            last_ts = ts;
        }
        let payload = v.get("payload").unwrap_or(&v);
        if let Some(id) = payload.get("id").and_then(Value::as_str) {
            if v.get("type").and_then(Value::as_str) == Some("session_meta") {
                session_id = id.to_string();
            }
        }
        if let Some(c) = payload.get("cwd").and_then(Value::as_str) {
            if !c.trim().is_empty() {
                cwd = c.to_string();
            }
        }
        if let Some(m) = payload
            .get("model")
            .or_else(|| v.get("model"))
            .and_then(Value::as_str)
        {
            if !m.trim().is_empty() {
                model = m.to_string();
            }
        }
        let usage_obj = payload
            .get("info")
            .and_then(|i| i.get("last_token_usage"))
            .or_else(|| payload.get("usage"))
            .or_else(|| v.get("usage"));
        if let Some(u) = usage_obj {
            let in_tok = json_i64(u, &["input_tokens", "prompt_tokens"]);
            let cache_tok = json_i64(u, &["cached_input_tokens", "cache_read_tokens"]);
            let out_tok = json_i64(u, &["output_tokens", "completion_tokens"]);
            if in_tok > 0 || cache_tok > 0 || out_tok > 0 {
                steps += 1;
                let proj = if cwd.is_empty() {
                    "Codex CLI".to_string()
                } else {
                    leaf_name(&cwd)
                };
                records.push(build_usage_record(
                    last_ts,
                    &h.id,
                    &model,
                    &proj,
                    in_tok,
                    cache_tok,
                    out_tok,
                    1,
                    None,
                    DataProvenance::Exact,
                    format!("codex:{session_id}:{idx}"),
                    pricing,
                ));
            }
        }
    }

    let now = Utc::now();
    let session = ChatSession {
        chat_id: session_id.clone(),
        harness_id: h.id.clone(),
        short_badge: h.short_badge.clone(),
        title: if cwd.is_empty() {
            format!("Codex ({})", short_id(&session_id))
        } else {
            format!("{} ({})", leaf_name(&cwd), short_id(&session_id))
        },
        preview: model.clone(),
        workspace_root: cwd,
        transcript_path: path.to_string_lossy().to_string(),
        model_id: model,
        step_count: steps,
        is_active: now.signed_duration_since(last_ts).num_minutes() < 15,
        is_pinned: false,
        last_modified_utc: last_ts,
        provenance: DataProvenance::Exact,
        provenance_note: "Codex CLI JSONL session".to_string(),
        child_subagents: Vec::new(),
    };
    (vec![session], records)
}

fn parse_vscode_chat_file(
    path: &Path,
    h: &HarnessDescriptor,
    pricing: &ModelPricingService,
) -> (Vec<ChatSession>, Vec<UsageRecord>) {
    let Ok(raw) = fs::read_to_string(path) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return (Vec::new(), Vec::new());
    };
    let id = v
        .get("sessionId")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("vscode")
                .to_string()
        });
    let title = v
        .get("customTitle")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("VS Code Chat ({})", short_id(&id)));
    let ts = v
        .get("lastMessageDate")
        .or_else(|| v.get("creationDate"))
        .and_then(parse_json_timestamp)
        .unwrap_or_else(|| file_mtime_utc(path));
    let mut records = Vec::new();
    let mut req_count = 0i32;
    let mut model = String::new();
    if let Some(reqs) = v.get("requests").and_then(Value::as_array) {
        req_count = reqs.len() as i32;
        for (i, r) in reqs.iter().enumerate() {
            if let Some(m) = r.get("modelId").and_then(Value::as_str) {
                model = m.to_string();
            }
            if let Some(usage) = r
                .get("result")
                .and_then(|res| res.get("metadata"))
                .and_then(|m| m.get("usage"))
            {
                let in_tok = json_i64(usage, &["promptTokens", "inputTokens"]);
                let out_tok = json_i64(usage, &["completionTokens", "outputTokens"]);
                if in_tok > 0 || out_tok > 0 {
                    records.push(build_usage_record(
                        ts,
                        &h.id,
                        if model.is_empty() { "gpt-4o" } else { &model },
                        "VS Code",
                        in_tok,
                        0,
                        out_tok,
                        1,
                        None,
                        DataProvenance::Estimated,
                        format!("vscode:{id}:{i}"),
                        pricing,
                    ));
                }
            }
        }
    }

    let now = Utc::now();
    let session = ChatSession {
        chat_id: id,
        harness_id: h.id.clone(),
        short_badge: h.short_badge.clone(),
        title,
        preview: model.clone(),
        workspace_root: String::new(),
        transcript_path: path.to_string_lossy().to_string(),
        model_id: model,
        step_count: req_count,
        is_active: now.signed_duration_since(ts).num_minutes() < 15,
        is_pinned: false,
        last_modified_utc: ts,
        provenance: DataProvenance::Estimated,
        provenance_note: "VS Code chatSessions JSON".to_string(),
        child_subagents: Vec::new(),
    };
    (vec![session], records)
}

fn parse_cline_ui_messages(
    path: &Path,
    task_id: &str,
    h: &HarnessDescriptor,
    pricing: &ModelPricingService,
) -> (Vec<ChatSession>, Vec<UsageRecord>) {
    let Ok(raw) = fs::read_to_string(path) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(arr) = serde_json::from_str::<Vec<Value>>(&raw) else {
        return (Vec::new(), Vec::new());
    };
    let mut records = Vec::new();
    let mut title = format!("{} Task ({})", h.display_name, short_id(task_id));
    let mut last_ts = file_mtime_utc(path);
    let mut model = String::new();
    let mut steps = 0i32;

    for (idx, item) in arr.iter().enumerate() {
        if let Some(ts) = item.get("ts").and_then(parse_json_timestamp) {
            last_ts = ts;
        }
        let say = item.get("say").and_then(Value::as_str).unwrap_or("");
        if say == "task" {
            if let Some(t) = item.get("text").and_then(Value::as_str) {
                let first_line = t.lines().next().unwrap_or("").trim();
                if !first_line.is_empty() {
                    title = truncate_chars(first_line, 64);
                }
            }
        }
        if say == "api_req_started" {
            if let Some(text) = item.get("text").and_then(Value::as_str) {
                if let Ok(req_v) = serde_json::from_str::<Value>(text) {
                    let in_tok = json_i64(&req_v, &["tokensIn", "inputTokens"]);
                    let out_tok = json_i64(&req_v, &["tokensOut", "outputTokens"]);
                    let cache_tok = json_i64(&req_v, &["cacheReads", "cacheReadTokens"]);
                    let exact_cost = req_v.get("cost").and_then(Value::as_f64);
                    if let Some(m) = req_v.get("model").and_then(Value::as_str) {
                        model = m.to_string();
                    }
                    if in_tok > 0 || out_tok > 0 || cache_tok > 0 {
                        steps += 1;
                        records.push(build_usage_record(
                            last_ts,
                            &h.id,
                            if model.is_empty() {
                                "claude-sonnet-4-5"
                            } else {
                                &model
                            },
                            &h.display_name,
                            in_tok,
                            cache_tok,
                            out_tok,
                            1,
                            exact_cost,
                            DataProvenance::Exact,
                            format!("{}:{task_id}:{idx}", h.id),
                            pricing,
                        ));
                    }
                }
            }
        }
    }

    let now = Utc::now();
    let session = ChatSession {
        chat_id: task_id.to_string(),
        harness_id: h.id.clone(),
        short_badge: h.short_badge.clone(),
        title,
        preview: model.clone(),
        workspace_root: String::new(),
        transcript_path: path.to_string_lossy().to_string(),
        model_id: model,
        step_count: steps,
        is_active: now.signed_duration_since(last_ts).num_minutes() < 15,
        is_pinned: false,
        last_modified_utc: last_ts,
        provenance: DataProvenance::Exact,
        provenance_note: format!("{} task telemetry", h.display_name),
        child_subagents: Vec::new(),
    };
    (vec![session], records)
}

fn parse_opencode_json_file(
    path: &Path,
    h: &HarnessDescriptor,
    pricing: &ModelPricingService,
) -> (Vec<ChatSession>, Vec<UsageRecord>) {
    let Ok(raw) = fs::read_to_string(path) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return (Vec::new(), Vec::new());
    };
    let mut sessions = Vec::new();
    let mut records = Vec::new();
    let ts = v
        .get("time")
        .and_then(|t| t.get("updated").or_else(|| t.get("created")))
        .or_else(|| v.get("updatedAt"))
        .and_then(parse_json_timestamp)
        .unwrap_or_else(|| file_mtime_utc(path));

    if let Some(tokens) = v.get("tokens") {
        let in_tok = json_i64(tokens, &["input", "inputTokens"]);
        let out_tok = json_i64(tokens, &["output", "outputTokens"]);
        let cache_tok = tokens
            .get("cache")
            .map(|c| json_i64(c, &["read"]))
            .unwrap_or(0);
        if in_tok > 0 || out_tok > 0 || cache_tok > 0 {
            let model = v
                .get("modelID")
                .or_else(|| v.get("model"))
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let exact_cost = v.get("cost").and_then(Value::as_f64);
            let id = v
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("msg")
                .to_string();
            records.push(build_usage_record(
                ts,
                &h.id,
                model,
                "OpenCode",
                in_tok,
                cache_tok,
                out_tok,
                1,
                exact_cost,
                DataProvenance::Exact,
                format!("opencode:{id}"),
                pricing,
            ));
        }
    } else if let Some(id) = v.get("id").and_then(Value::as_str) {
        let title = v
            .get("title")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("OpenCode ({})", short_id(id)));
        let ws = v
            .get("directory")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let now = Utc::now();
        sessions.push(ChatSession {
            chat_id: id.to_string(),
            harness_id: h.id.clone(),
            short_badge: h.short_badge.clone(),
            title,
            preview: String::new(),
            workspace_root: ws,
            transcript_path: path.to_string_lossy().to_string(),
            model_id: String::new(),
            step_count: 0,
            is_active: now.signed_duration_since(ts).num_minutes() < 15,
            is_pinned: false,
            last_modified_utc: ts,
            provenance: DataProvenance::Exact,
            provenance_note: "OpenCode session storage".to_string(),
            child_subagents: Vec::new(),
        });
    }
    (sessions, records)
}

fn parse_continue_session_file(
    path: &Path,
    h: &HarnessDescriptor,
    pricing: &ModelPricingService,
) -> (Vec<ChatSession>, Vec<UsageRecord>) {
    let Ok(raw) = fs::read_to_string(path) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return (Vec::new(), Vec::new());
    };
    let id = v
        .get("sessionId")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("continue")
                .to_string()
        });
    let title = v
        .get("title")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("Continue ({})", short_id(&id)));
    let ws = v
        .get("workspaceDirectory")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let ts = file_mtime_utc(path);
    let mut records = Vec::new();
    let mut steps = 0i32;
    let mut model = String::new();
    if let Some(hist) = v.get("history").and_then(Value::as_array) {
        steps = hist.len() as i32;
        for (i, item) in hist.iter().enumerate() {
            if let Some(m) = item.get("model").and_then(Value::as_str) {
                model = m.to_string();
            }
            if let Some(usage) = item.get("usage") {
                let in_tok = json_i64(usage, &["promptTokens", "inputTokens"]);
                let out_tok = json_i64(usage, &["completionTokens", "outputTokens"]);
                if in_tok > 0 || out_tok > 0 {
                    let project = if ws.is_empty() {
                        "Continue".to_string()
                    } else {
                        leaf_name(&ws)
                    };
                    records.push(build_usage_record(
                        ts,
                        &h.id,
                        if model.is_empty() { "unknown" } else { &model },
                        &project,
                        in_tok,
                        0,
                        out_tok,
                        1,
                        None,
                        DataProvenance::Estimated,
                        format!("continue:{id}:{i}"),
                        pricing,
                    ));
                }
            }
        }
    }
    let now = Utc::now();
    let session = ChatSession {
        chat_id: id,
        harness_id: h.id.clone(),
        short_badge: h.short_badge.clone(),
        title,
        preview: model.clone(),
        workspace_root: ws,
        transcript_path: path.to_string_lossy().to_string(),
        model_id: model,
        step_count: steps,
        is_active: now.signed_duration_since(ts).num_minutes() < 15,
        is_pinned: false,
        last_modified_utc: ts,
        provenance: DataProvenance::Estimated,
        provenance_note: "Continue session JSON".to_string(),
        child_subagents: Vec::new(),
    };
    (vec![session], records)
}

fn parse_aider_history_file(path: &Path, h: &HarnessDescriptor) -> Vec<ChatSession> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let ts = file_mtime_utc(path);
    let now = Utc::now();
    let mut header_count = 0i32;
    for line in raw.lines() {
        if line.starts_with("# aider chat started at ") {
            header_count += 1;
        }
    }
    if header_count == 0 && raw.trim().is_empty() {
        return Vec::new();
    }
    vec![ChatSession {
        chat_id: format!("aider-{}", header_count.max(1)),
        harness_id: h.id.clone(),
        short_badge: h.short_badge.clone(),
        title: format!("Aider ({} session(s))", header_count.max(1)),
        preview: String::new(),
        workspace_root: path
            .parent()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default(),
        transcript_path: path.to_string_lossy().to_string(),
        model_id: String::new(),
        step_count: header_count,
        is_active: now.signed_duration_since(ts).num_minutes() < 15,
        is_pinned: false,
        last_modified_utc: ts,
        provenance: DataProvenance::Estimated,
        provenance_note: "Aider chat history markdown".to_string(),
        child_subagents: Vec::new(),
    }]
}

fn parse_aider_analytics_jsonl(
    path: &Path,
    h: &HarnessDescriptor,
    pricing: &ModelPricingService,
) -> Vec<UsageRecord> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let mut records = Vec::new();
    for (idx, line) in BufReader::new(file).lines().map_while(Result::ok).enumerate() {
        let Ok(v) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let props = v.get("properties").unwrap_or(&v);
        let in_tok = json_i64(props, &["prompt_tokens", "input_tokens"]);
        let out_tok = json_i64(props, &["completion_tokens", "output_tokens"]);
        if in_tok == 0 && out_tok == 0 {
            continue;
        }
        let model = props
            .get("main_model")
            .or_else(|| props.get("model"))
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let exact_cost = props.get("total_cost").and_then(Value::as_f64);
        let ts = v
            .get("time")
            .and_then(parse_json_timestamp)
            .unwrap_or_else(|| file_mtime_utc(path));
        records.push(build_usage_record(
            ts,
            &h.id,
            model,
            "Aider",
            in_tok,
            0,
            out_tok,
            1,
            exact_cost,
            DataProvenance::Exact,
            format!("aider:{idx}"),
            pricing,
        ));
    }
    records
}

fn parse_gemini_cli_file(
    path: &Path,
    h: &HarnessDescriptor,
    pricing: &ModelPricingService,
) -> (Vec<ChatSession>, Vec<UsageRecord>) {
    let Ok(raw) = fs::read_to_string(path) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return (Vec::new(), Vec::new());
    };
    let Some(messages) = v.get("messages").and_then(Value::as_array) else {
        return (Vec::new(), Vec::new());
    };
    let id = v
        .get("sessionId")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("gemini")
                .to_string()
        });
    let mut records = Vec::new();
    let mut model = String::from("gemini-2.5-pro");
    let mut last_ts = file_mtime_utc(path);

    for (idx, msg) in messages.iter().enumerate() {
        if let Some(m) = msg.get("model").and_then(Value::as_str) {
            model = m.to_string();
        }
        if let Some(ts) = msg.get("timestamp").and_then(parse_json_timestamp) {
            last_ts = ts;
        }
        if let Some(toks) = msg.get("tokens") {
            let in_tok = json_i64(toks, &["input", "promptTokenCount"]);
            let cache_tok = json_i64(toks, &["cached", "cachedContentTokenCount"]);
            let out_tok = json_i64(toks, &["output", "candidatesTokenCount"]);
            if in_tok > 0 || cache_tok > 0 || out_tok > 0 {
                records.push(build_usage_record(
                    last_ts,
                    &h.id,
                    &model,
                    "Gemini CLI",
                    in_tok,
                    cache_tok,
                    out_tok,
                    1,
                    None,
                    DataProvenance::Exact,
                    format!("gemini-cli:{id}:{idx}"),
                    pricing,
                ));
            }
        }
    }

    let now = Utc::now();
    let session = ChatSession {
        chat_id: id.clone(),
        harness_id: h.id.clone(),
        short_badge: h.short_badge.clone(),
        title: format!("Gemini CLI ({})", short_id(&id)),
        preview: model.clone(),
        workspace_root: String::new(),
        transcript_path: path.to_string_lossy().to_string(),
        model_id: model,
        step_count: messages.len() as i32,
        is_active: now.signed_duration_since(last_ts).num_minutes() < 15,
        is_pinned: false,
        last_modified_utc: last_ts,
        provenance: DataProvenance::Exact,
        provenance_note: "Gemini CLI chat JSON".to_string(),
        child_subagents: Vec::new(),
    };
    (vec![session], records)
}

// ============================================================================
// Helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn build_usage_record(
    timestamp_utc: DateTime<Utc>,
    harness_id: &str,
    raw_model: &str,
    project_name: &str,
    uncached_input_tokens: i64,
    cache_read_tokens: i64,
    output_tokens: i64,
    request_count: i32,
    exact_cost_usd: Option<f64>,
    provenance: DataProvenance,
    source_id: String,
    pricing: &ModelPricingService,
) -> UsageRecord {
    let (family, canonical) = infer_model_family(raw_model, harness_id);
    let res = pricing.resolve(raw_model);
    let est = ModelPricingService::estimate_cost_usd(
        &res.rate,
        uncached_input_tokens,
        cache_read_tokens,
        output_tokens,
    );
    UsageRecord {
        timestamp_utc,
        harness_id: harness_id.to_string(),
        family,
        raw_model_id: raw_model.to_string(),
        canonical_model_name: canonical,
        project_name: project_name.to_string(),
        uncached_input_tokens: uncached_input_tokens.max(0),
        cache_read_tokens: cache_read_tokens.max(0),
        output_tokens: output_tokens.max(0),
        request_count: request_count.max(1),
        exact_cost_usd,
        estimated_cost_usd: est,
        avoided_cloud_usd: 0.0,
        provenance,
        pricing_match_kind: res.match_kind,
        source_id,
    }
}

enum ValueOrText {
    Int(i64),
    Float(f64),
    Text(String),
}

impl rusqlite::types::FromSql for ValueOrText {
    fn column_result(value: rusqlite::types::ValueRef<'_>) -> rusqlite::types::FromSqlResult<Self> {
        match value {
            rusqlite::types::ValueRef::Integer(i) => Ok(ValueOrText::Int(i)),
            rusqlite::types::ValueRef::Real(f) => Ok(ValueOrText::Float(f)),
            rusqlite::types::ValueRef::Text(bytes) => {
                Ok(ValueOrText::Text(String::from_utf8_lossy(bytes).into_owned()))
            }
            _ => Ok(ValueOrText::Text(String::new())),
        }
    }
}

fn parse_sqlite_ts(v: &ValueOrText) -> Option<DateTime<Utc>> {
    match v {
        ValueOrText::Int(i) => unix_to_utc(*i),
        ValueOrText::Float(f) => unix_to_utc(*f as i64),
        ValueOrText::Text(s) => {
            if let Ok(dt) = DateTime::parse_from_rfc3339(s.trim()) {
                return Some(dt.with_timezone(&Utc));
            }
            if let Ok(i) = s.trim().parse::<i64>() {
                return unix_to_utc(i);
            }
            None
        }
    }
}

fn parse_json_timestamp(v: &Value) -> Option<DateTime<Utc>> {
    if let Some(s) = v.as_str() {
        if let Ok(dt) = DateTime::parse_from_rfc3339(s.trim()) {
            return Some(dt.with_timezone(&Utc));
        }
        if let Ok(i) = s.trim().parse::<i64>() {
            return unix_to_utc(i);
        }
    }
    if let Some(i) = v.as_i64() {
        return unix_to_utc(i);
    }
    if let Some(f) = v.as_f64() {
        return unix_to_utc(f as i64);
    }
    None
}

fn unix_to_utc(raw: i64) -> Option<DateTime<Utc>> {
    if raw <= 0 {
        return None;
    }
    if raw > 100_000_000_000 {
        // milliseconds
        Utc.timestamp_millis_opt(raw).single()
    } else {
        Utc.timestamp_opt(raw, 0).single()
    }
}

fn json_i64(obj: &Value, keys: &[&str]) -> i64 {
    for k in keys {
        if let Some(v) = obj.get(*k).and_then(Value::as_i64) {
            return v.max(0);
        }
    }
    0
}

fn file_mtime_utc(path: &Path) -> DateTime<Utc> {
    let st = fs::metadata(path).and_then(|m| m.modified()).ok();
    system_time_to_utc(st)
}

fn system_time_to_utc(st: Option<std::time::SystemTime>) -> DateTime<Utc> {
    st.and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .and_then(|d| Utc.timestamp_opt(d.as_secs() as i64, d.subsec_nanos()).single())
        .unwrap_or_else(Utc::now)
}

fn parse_workspace_uri_field(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let candidate = if trimmed.starts_with('[') {
        serde_json::from_str::<Vec<String>>(trimmed)
            .ok()
            .and_then(|v| v.into_iter().find(|s| !s.trim().is_empty()))
            .unwrap_or_default()
    } else {
        trimmed.to_string()
    };
    candidate
        .trim_start_matches("file:///")
        .trim_start_matches("file://")
        .replace("%3A", ":")
        .replace("%20", " ")
        .trim_end_matches(['/', '\\'])
        .to_string()
}

fn leaf_name(path: &str) -> String {
    let clean = path.trim().trim_end_matches(['/', '\\']);
    clean
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("workspace")
        .to_string()
}

fn short_id(id: &str) -> String {
    id.chars().take(8).collect()
}

fn truncate_chars(s: &str, max: usize) -> String {
    let mut chars = s.chars();
    let out: String = chars.by_ref().take(max).collect();
    if chars.next().is_some() {
        format!("{out}...")
    } else {
        out
    }
}

fn collect_files_with_ext(
    dir: &Path,
    ext: &str,
    max_depth: usize,
    max_files: usize,
    out: &mut Vec<PathBuf>,
) {
    if out.len() >= max_files || !dir.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= max_files {
            break;
        }
        let p = entry.path();
        if p.is_dir() && max_depth > 0 {
            collect_files_with_ext(&p, ext, max_depth - 1, max_files, out);
        } else if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(ext))
        {
            out.push(p);
        }
    }
}

fn collect_files_matching_parent(
    dir: &Path,
    parent_name: &str,
    ext: &str,
    max_depth: usize,
    max_files: usize,
    out: &mut Vec<PathBuf>,
) {
    if out.len() >= max_files || !dir.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= max_files {
            break;
        }
        let p = entry.path();
        if p.is_dir() {
            if entry
                .file_name()
                .to_string_lossy()
                .eq_ignore_ascii_case(parent_name)
            {
                collect_files_with_ext(&p, ext, 0, max_files, out);
            } else if max_depth > 0 {
                collect_files_matching_parent(&p, parent_name, ext, max_depth - 1, max_files, out);
            }
        }
    }
}

// ============================================================================
// Antigravity Annotations & Subagent Filtering Helpers
// ============================================================================

/// Scans `<antigravity>/annotations/*.pbtxt` for `archived: true` flags and optional `title:"..."` strings.
fn scan_antigravity_annotations(
    annotations_dir: &Path,
) -> (FxHashSet<String>, FxHashMap<String, String>) {
    let mut archived = FxHashSet::default();
    let mut titles = FxHashMap::default();
    let Ok(entries) = fs::read_dir(annotations_dir) else {
        return (archived, titles);
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file()
            || !p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("pbtxt"))
        {
            continue;
        }
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let id_lower = stem.trim().to_ascii_lowercase();
        if id_lower.is_empty() {
            continue;
        }
        let Ok(content) = fs::read_to_string(&p) else {
            continue;
        };
        if is_pbtxt_archived(&content) {
            archived.insert(id_lower.clone());
        }
        if let Some(t) = extract_pbtxt_title(&content) {
            titles.insert(id_lower, t);
        }
    }
    (archived, titles)
}

fn is_pbtxt_archived(content: &str) -> bool {
    let lower = content.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let needle = b"archived";
    let mut pos = 0;
    while pos + needle.len() <= bytes.len() {
        let Some(rel) = lower[pos..].find("archived") else {
            break;
        };
        let idx = pos + rel;
        let before_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric() && bytes[idx - 1] != b'_';
        if before_ok {
            let mut j = idx + needle.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b':' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if lower[j..].starts_with("true") {
                    let after = j + 4;
                    if after >= bytes.len()
                        || (!bytes[after].is_ascii_alphanumeric() && bytes[after] != b'_')
                    {
                        return true;
                    }
                }
            }
        }
        pos = idx + needle.len();
    }
    false
}

fn extract_pbtxt_title(content: &str) -> Option<String> {
    let bytes = content.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        let rel = content[pos..].find("title")?;
        let idx = pos + rel;
        let before_ok = idx == 0 || (!bytes[idx - 1].is_ascii_alphanumeric() && bytes[idx - 1] != b'_');
        if before_ok {
            let mut j = idx + 5;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b':' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    j += 1;
                    let mut out = String::new();
                    while j < bytes.len() {
                        if bytes[j] == b'\\' && j + 1 < bytes.len() {
                            out.push(bytes[j + 1] as char);
                            j += 2;
                        } else if bytes[j] == b'"' {
                            let trimmed = out.trim();
                            if !trimmed.is_empty() {
                                return Some(trimmed.to_string());
                            }
                            break;
                        } else {
                            let ch = content[j..].chars().next()?;
                            out.push(ch);
                            j += ch.len_utf8();
                        }
                    }
                }
            }
        }
        pos = idx + 5;
    }
    None
}

/// Fast streaming scan of `brain/<id>/.system_generated/logs/transcript.jsonl` to detect child
/// subagents referenced by parent `invoke_subagent`/`swarm` results or subagent self-markers.
fn scan_brain_subagent_links(
    brain_dir: &Path,
) -> (FxHashSet<String>, FxHashMap<String, String>) {
    let mut subagent_ids = FxHashSet::default();
    let mut child_to_parent = FxHashMap::default();
    let Ok(entries) = fs::read_dir(brain_dir) else {
        return (subagent_ids, child_to_parent);
    };
    for entry in entries.flatten() {
        let conv_dir = entry.path();
        if !conv_dir.is_dir() {
            continue;
        }
        let conv_id = entry.file_name().to_string_lossy().to_string();
        let conv_lower = conv_id.to_ascii_lowercase();
        let transcript = conv_dir
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        if !transcript.is_file() {
            continue;
        }
        let Ok(file) = File::open(&transcript) else {
            continue;
        };
        for (line_idx, line) in BufReader::new(file).lines().map_while(Result::ok).enumerate() {
            // Check opening lines for subagent self-reminder marker
            if line_idx < 10
                && (line.contains("running as a subagent") || line.contains("subagent_reminder"))
            {
                subagent_ids.insert(conv_lower.clone());
                for pid in extract_prefixed_ids(&line, "id:") {
                    let p_low = pid.to_ascii_lowercase();
                    if p_low != conv_lower {
                        child_to_parent.entry(conv_lower.clone()).or_insert(p_low);
                        break;
                    }
                }
            }
            // Fast pre-filter: only scan lines that contain a conversationId/conversation_id
            // together with subagent or swarm spawn markers
            let has_conv_key =
                line.contains("conversationId") || line.contains("conversation_id");
            if !has_conv_key {
                continue;
            }
            let is_spawn_line = line.contains("invoke_subagent")
                || line.contains("Created the following subagent")
                || line.contains("swarm")
                || line.contains("\\\"status\\\":\\\"added\\\"")
                || line.contains("\"status\":\"added\"")
                || line.contains("open_board")
                || line.contains("logAbsoluteUri");
            if !is_spawn_line {
                continue;
            }
            for key in ["conversationId", "conversation_id"] {
                for child_id in extract_json_string_values_for_key(&line, key) {
                    let c_low = child_id.to_ascii_lowercase();
                    if c_low != conv_lower && is_valid_conv_id(&c_low) {
                        subagent_ids.insert(c_low.clone());
                        child_to_parent.entry(c_low).or_insert_with(|| conv_lower.clone());
                    }
                }
            }
        }
    }
    (subagent_ids, child_to_parent)
}

fn is_valid_conv_id(s: &str) -> bool {
    s.len() >= 8
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        && s.bytes().any(|b| b.is_ascii_digit())
}

fn extract_json_string_values_for_key(line: &str, key: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut pos = 0;
    while pos + key.len() < bytes.len() {
        let Some(rel) = line[pos..].find(key) else {
            break;
        };
        let mut i = pos + rel + key.len();
        pos = i;
        // Expect optional escaped quote `\"` or `"` then `:`
        if i < bytes.len() && bytes[i] == b'\\' {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
        } else {
            continue;
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b':' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'\\' {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'"' {
            continue;
        }
        i += 1;
        let start = i;
        while i < bytes.len()
            && bytes[i] != b'"'
            && bytes[i] != b'\\'
            && !bytes[i].is_ascii_whitespace()
        {
            i += 1;
        }
        if i > start {
            out.push(line[start..i].to_string());
        }
    }
    out
}

fn extract_prefixed_ids(line: &str, prefix: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut pos = 0;
    while pos + prefix.len() < bytes.len() {
        let Some(rel) = line[pos..].find(prefix) else {
            break;
        };
        let mut i = pos + rel + prefix.len();
        pos = i;
        while i < bytes.len()
            && (bytes[i].is_ascii_whitespace() || bytes[i] == b'\\' || bytes[i] == b'"')
        {
            i += 1;
        }
        let start = i;
        while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-' || bytes[i] == b'_')
        {
            i += 1;
        }
        if i > start && is_valid_conv_id(&line[start..i]) {
            out.push(line[start..i].to_string());
        }
    }
    out
}

#[cfg(test)]
mod antigravity_filter_tests {
    use super::*;
    use crate::pricing::ModelPricingService;
    use tempfile::TempDir;

    fn seed_antigravity_fixture(root: &Path) -> (SessionUsageScanner, PathBuf, PathBuf) {
        let ag_dir = root.join("home").join(".gemini").join("antigravity");
        let brain_dir = ag_dir.join("brain");
        let ann_dir = ag_dir.join("annotations");
        let state_dir = root.join("state");
        fs::create_dir_all(&brain_dir).unwrap();
        fs::create_dir_all(&ann_dir).unwrap();
        fs::create_dir_all(&state_dir).unwrap();

        let db_path = ag_dir.join("conversation_summaries.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE conversation_summaries (
                conversation_id TEXT,
                title TEXT NOT NULL DEFAULT '',
                preview TEXT NOT NULL DEFAULT '',
                step_count INTEGER NOT NULL DEFAULT 0,
                last_modified_time INTEGER NOT NULL,
                workspace_uris TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT '',
                agent_name TEXT NOT NULL DEFAULT '',
                parent_conversation_id TEXT NOT NULL DEFAULT '',
                not_fully_idle INTEGER NOT NULL DEFAULT 0
            );",
        )
        .unwrap();

        // 1. Live root chat (no workspace URI -> must leave workspace_root empty!)
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?1, ?2, ?3, 12, 1797927700, '', 'CASCADE_RUN_STATUS_IDLE', '', '', 1)",
            ("722677be-61c3-4e7e-ab75-5c6bc1a48eef", "dashboard ui", "working on polish"),
        )
        .unwrap();
        // 2. Archived root chat (annotations/<id>.pbtxt has archived:true -> MUST be excluded!)
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?1, ?2, ?3, 8, 1797927600, '', 'CASCADE_RUN_STATUS_IDLE', '', '', 0)",
            ("2e82752c-ff91-4319-b7cb-fa8c2d0f2fee", "Old Archived Chat", "done"),
        )
        .unwrap();
        // 3. Child subagent with SQLite parent_conversation_id -> MUST NOT be top-level!
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?1, '', 'subagent task', 4, 1797927690, '', 'CASCADE_RUN_STATUS_IDLE', 'rust-gui', ?2, 0)",
            (
                "476f9bba-ac2a-4e6a-aba8-9fb07bc4ed36",
                "722677be-61c3-4e7e-ab75-5c6bc1a48eef",
            ),
        )
        .unwrap();
        // 4. Child subagent with EMPTY parent_conversation_id in SQLite, referenced ONLY by
        //    parent's transcript.jsonl invoke_subagent / swarm conversationId -> MUST NOT be top-level!
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?1, '', 'delegated', 3, 1797927695, '', 'CASCADE_RUN_STATUS_IDLE', 'self', '', 0)",
            ("fbf9a37a-4144-4b47-a23a-b6a7485b6db2",),
        )
        .unwrap();
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?1, '', 'swarm worker', 2, 1797927694, '', 'CASCADE_RUN_STATUS_IDLE', '', '', 0)",
            ("e4c2a0a5-4673-4a10-8529-33f263706385",),
        )
        .unwrap();
        drop(conn);

        // Write archived annotation with both compact `archived:true` and spaced `archived : true`
        fs::write(
            ann_dir.join("2e82752c-ff91-4319-b7cb-fa8c2d0f2fee.pbtxt"),
            r#"title:"Old Archived Chat" archived: true last_user_view_time:{seconds:1797509188}"#,
        )
        .unwrap();

        // Write parent transcript referencing invoke_subagent + swarm child conversationIds
        let parent_logs = brain_dir
            .join("722677be-61c3-4e7e-ab75-5c6bc1a48eef")
            .join(".system_generated")
            .join("logs");
        fs::create_dir_all(&parent_logs).unwrap();
        fs::write(
            parent_logs.join("transcript.jsonl"),
            concat!(
                r#"{"step_index":1,"content":"Created the following subagent:\n{\n  \"conversationId\": \"fbf9a37a-4144-4b47-a23a-b6a7485b6db2\"\n}"}"#,
                "\n",
                r#"{"step_index":2,"content":"{\"status\":\"added\",\"name\":\"lan-sync\",\"conversation_id\":\"e4c2a0a5-4673-4a10-8529-33f263706385\",\"open_board\":\"x\"}"}"#,
                "\n",
            ),
        )
        .unwrap();

        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let scanner = SessionUsageScanner::new(&state_dir, pricing, None)
            .with_env_overrides(EnvPathOverrides::isolated(root));
        (scanner, db_path, brain_dir)
    }

    #[test]
    fn antigravity_excludes_archived_and_subagent_chats_from_top_level() {
        let tmp = TempDir::new().unwrap();
        let (scanner, _, _) = seed_antigravity_fixture(tmp.path());
        let snap = scanner.scan_once();

        let ag_tabs: Vec<&ChatSession> = snap
            .sessions
            .iter()
            .filter(|s| s.harness_id == "antigravity")
            .collect();

        assert_eq!(
            ag_tabs.len(),
            1,
            "Only the single non-archived root chat should be top-level, got: {:?}",
            ag_tabs.iter().map(|t| (&t.chat_id, &t.title)).collect::<Vec<_>>()
        );
        let root = ag_tabs[0];
        assert_eq!(root.chat_id, "722677be-61c3-4e7e-ab75-5c6bc1a48eef");
        assert_eq!(root.title, "dashboard ui");
        assert!(root.is_active, "not_fully_idle=1 should mark root chat active");
        assert!(
            root.workspace_root.is_empty(),
            "Empty workspace_uris must remain empty workspace_root"
        );

        let child_ids: FxHashSet<String> = root
            .child_subagents
            .iter()
            .map(|c| c.conversation_id.clone())
            .collect();
        assert!(child_ids.contains("476f9bba-ac2a-4e6a-aba8-9fb07bc4ed36"));
        assert!(child_ids.contains("fbf9a37a-4144-4b47-a23a-b6a7485b6db2"));
        assert!(child_ids.contains("e4c2a0a5-4673-4a10-8529-33f263706385"));
    }

    #[test]
    fn pbtxt_archived_parser_handles_case_and_spacing() {
        assert!(is_pbtxt_archived("archived:true"));
        assert!(is_pbtxt_archived("title:\"Foo\" ARCHIVED : TRUE"));
        assert!(!is_pbtxt_archived("archived:false"));
        assert!(!is_pbtxt_archived("unarchived:true"));
        assert_eq!(
            extract_pbtxt_title(r#"title:"Monitor RGB" archived:true"#).as_deref(),
            Some("Monitor RGB")
        );
    }

    #[test]
    fn session_scan_cache_invalidates_when_pricing_generation_changes() {
        let tmp = TempDir::new().unwrap();
        let home = tmp.path().join("home");
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let claude_proj = home.join(".claude").join("projects").join("jstack");
        fs::create_dir_all(&claude_proj).unwrap();
        fs::write(
            claude_proj.join("s1.jsonl"),
            r#"{"sessionId":"cc-1","cwd":"C:\\repo\\JStack","timestamp":"2026-12-22T10:30:00Z","message":{"model":"claude-opus-4-6","usage":{"input_tokens":10000,"cache_read_input_tokens":0,"output_tokens":2000}}}"#,
        )
        .unwrap();

        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let scanner = SessionUsageScanner::new(&state_dir, Arc::clone(&pricing), None)
            .with_env_overrides(EnvPathOverrides::isolated(tmp.path()));
        let first = scanner.scan_once();
        let first_cost = first
            .usage_records
            .iter()
            .find(|r| r.harness_id == "claude")
            .map(|r| r.estimated_cost_usd)
            .expect("claude usage record");

        crate::pricing::write_pricing_override(
            &state_dir,
            "claude-opus-4-6",
            crate::models::ModelRate {
                input_per_1m_usd: 1000.0,
                output_per_1m_usd: 1000.0,
                cache_read_per_1m_usd: 1000.0,
            },
        )
        .unwrap();
        pricing.reload_disk_caches();

        let second = scanner.scan_once();
        let second_cost = second
            .usage_records
            .iter()
            .find(|r| r.harness_id == "claude")
            .map(|r| r.estimated_cost_usd)
            .expect("claude usage record after pricing reload");
        assert!(
            (second_cost - first_cost).abs() > 0.01,
            "unchanged transcript files must be re-priced after a catalog reload; first={first_cost} second={second_cost}"
        );
    }
}
